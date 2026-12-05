// tests/cuda/mk_moe_bench.cu - standalone benchmark of the MoE half of one decode layer (Qwen3.8-Flash-Next q4_lite geometry, sm_86,
// T=2 verify window, device hits, doorbell graph) on the engine's real kernels, for kernel-fusion experiments.
//
// The reference variant ("ref") enqueues exactly what Verifier::record_window's pre() tail + post() enqueue per layer on the
// device-hits path (src/core/verify.cpp 2693-3010), with the same launcher functions and arguments, the shared expert forked onto
// a second stream after the doorbell and joined before the combine:
//   1 router proj  bf16_gemv_fp32_mmvf_cols      (moe_route_window's two calls, inlined: no WeightTable here)
//   2 top-k        router_top10
//   3 plan         resident_hits_plan
//   4 doorbell     doorbell_publish_res_skip
//   5 shared       shared_expert_multi           (side stream in the graph, inline in the per-step run)
//   6 quant        quantize_q8_1_rows
//   7 experts      native_expert_grouped         (gu_fused + down_lds)
//   8 wait         wait_flag_ge (layer 0) / wait_flag_ge_or
//   9 copy rows    copy_rows_from_mapped
//  10 add hits     moe_hit_add
//  12 combine      native_moe_combine_multi
//
// Synthetic model: 40 layers with distinct weights, fixed seed.  Modes:
//   (default)           graph timing (40 layers and 1 layer), per-step breakdown, bytes/bandwidth
//   --save <file>       write the reference outputs (per layer: ids[2][8], weights[2][8], bo[2][2048])
//   --check <file>      compare this run's outputs with a saved file
//   --variant <name>    ref (default), front (fused steps 1-4+6), tail (fused 8-10+12), fused1 (both), fused2 (fused1 + mk_moe_experts: the expert stage as
//                       two rebuilt kernels), fused1e / fused2e (shared expert forked at the layer start instead of after the doorbell), fused3e (fused1e + mk_dn_kernel for the down), fused4e (fused3e + mk_gu2_kernel for the gate/up); add more in kVariants
//   --front-v1          mk_moe_front's first protocol (arrival tickets) instead of the low-latency one (the default; STRATA_MK_FRONT2=0 in the engine)
//   --skip <mask>       leave step i out of the timed graphs (bit i, i = step index: 16 = shared expert), timing experiments only
//   --no-timing         outputs only (save / check)
//   --stress <n>        n random corner-case trials: the fused front vs the engine's separate kernels, byte for byte
//   --no-ablate         skip the leave-one-out graphs
//   --step-iters 0      skip the per-step breakdown
// Exit 0 ok, 1 error / check failed.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata/core/nv_defaults.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/mk_moe_experts.hpp"
#include "strata/kernels/mk_moe_fused.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

namespace k = strata::kernels;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        const cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error: %s -> %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

bool g_front_ll = true;   // --front-v1: mk_moe_front's first protocol (arrival tickets) instead of the low-latency one

// ---------------------------------------------------------------------------------------------------- geometry (q4_lite)
constexpr int N = 2048, NE = 256, K = 8, FF = 512, T = 2;
constexpr int GGML_Q8_0 = 8, GGML_Q4_K = 12, GGML_IQ4_XS = 23;
constexpr int TK = T * K;

// ---------------------------------------------------------------------------------------------------- rng
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uni() { return (float) ((next() >> 40) + 1) * (1.0f / 16777217.0f); }   // (0, 1)
    float gauss() {
        const float u1 = uni(), u2 = uni();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
    }
};

uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }
uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);   // round to nearest even (no inf/nan here)
    return (uint16_t) (u >> 16);
}

// Q8_0: 34 bytes per 32 values {half d; int8 q[32]}
void quant_q8_0(const std::vector<float>& src, uint8_t* dst) {
    for (size_t b = 0; b < src.size() / 32; ++b) {
        const float* x = &src[b * 32];
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 127.0f, id = d != 0 ? 1.0f / d : 0.0f;
        uint8_t* o = dst + b * 34;
        const uint16_t dh = f2h(d);
        std::memcpy(o, &dh, 2);
        for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) std::lround(x[i] * id);
    }
}

// ---------------------------------------------------------------------------------------------------- context
struct LayerW {
    const uint16_t* router;   // bf16 [NE][N]
    const uint8_t *sh_gate, *sh_up, *sh_down;   // Q8_0 [FF][N], [FF][N], [N][FF]
    const uint16_t* sh_gi;    // bf16 [N]
};

struct Ctx {
    int L = 40;
    std::vector<LayerW> lw;
    // routed expert arena: L * 32 slots of `blob` bytes; d_res[l][e] = l*32 + e%32
    uint8_t* cache_base = nullptr;
    unsigned long long* slot_off_d = nullptr;
    int32_t* d_res = nullptr;
    k::NativeExpertLayout lay;
    long long blob = 0;
    // per layer inputs / outputs
    float* x = nullptr;        // [L][T][N]
    int32_t* ids = nullptr;    // [L][T][K]
    float* w = nullptr;        // [L][T][K]
    float* bo = nullptr;       // [L][T][N]
    // scratch shared by all layers (as in the Verifier)
    float *logits = nullptr, *shared = nullptr, *parts = nullptr, *hit_out = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_g = nullptr;
    uint16_t* sh_bf16 = nullptr;
    int32_t* plan = nullptr;
    long long plan_cap = TK;
    uint8_t *nat_xq = nullptr, *sh_xq = nullptr, *hit_scratch = nullptr;
    // doorbell / mapped buffers (cudaHostAlloc mapped; device aliases)
    float *m_x = nullptr, *m_ymiss = nullptr;
    int32_t* m_ids = nullptr;
    uint32_t *m_seq = nullptr, *m_flag = nullptr, *h_flag = nullptr;
    uint32_t* skip_hit = nullptr;   // plain device memory
    void* front_ws = nullptr;       // mk_moe_front's workspace (zeroed once; the kernel resets its counters)
    void* exp_hq = nullptr;         // mk_moe_experts' h scratch
    int64_t ids_stride = TK;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    uint32_t skip = 0;   // --ablate: bit i = leave step i out (outputs are then meaningless; timing only)
};

// the plan's sub-arrays (verify.cpp post())
struct PlanView {
    int32_t *counts, *start, *dst, *tok;
    unsigned long long* ptr;
    explicit PlanView(int32_t* pl, long long capx) {
        counts = pl;
        start = pl + 4;
        dst = start + capx + 1;
        tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        ptr = (unsigned long long*) (pl + ptr_off);
    }
};

// ---------------------------------------------------------------------------------------------------- step probe
enum Step { S_PROJ, S_TOPK, S_PLAN, S_BELL, S_SHARED, S_QUANT, S_EXPERTS, S_WAIT, S_COPY, S_ADD, S_COMBINE, NSTEPS };
const char* kStepName[NSTEPS] = {"1 router proj", "2 router top-k", "3 hits plan", "4 doorbell", "5 shared expert (inline)", "6 quantize q8_1",
                                 "7 grouped experts", "8 wait flag", "9 copy rows", "10 add hits", "12 combine"};

// events ev[0..NSTEPS]: ev[0] the layer's start, ev[i+1] after step i
struct Probe {
    cudaEvent_t* ev = nullptr;
    bool external = false;   // record as a graph event node (captured)
    void mark(int idx, cudaStream_t s) const {
        if (!ev) return;
        if (external) CK(cudaEventRecordWithFlags(ev[idx], s, cudaEventRecordExternal));
        else CK(cudaEventRecord(ev[idx], s));
    }
    void begin(cudaStream_t s) const { mark(0, s); }
    void done(int step, cudaStream_t s) const { mark(step + 1, s); }
};

// ---------------------------------------------------------------------------------------------------- variants
// One function enqueues one layer.  `sh` non-null: the shared expert goes to that stream (fork after the doorbell, join before the
// combine, as the graph does); null: inline on `cs`.
using LayerFn = void (*)(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr);

// FUSE_F: steps 1-4 and 6 in ONE launch (mk_moe_front); FUSE_T: steps 8-10 and 12 in ONE launch (mk_moe_tail).  Fused steps report 0 us after the
// first of their step marks (the fused kernel's time lands on S_PROJ / S_WAIT); the skip bits of the other fused steps are ignored.
template <bool FUSE_F, bool FUSE_T, bool FUSE_E = false, bool EARLY_SH = false, bool DN_ONLY = false, bool GU2 = false>
void layer_impl(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr) {
    const LayerW& w = c.lw[(size_t) l];
    const float* x = c.x + (size_t) l * T * N;
    int32_t* ids = c.ids + (size_t) l * TK;
    float* wt = c.w + (size_t) l * TK;
    float* bo = c.bo + (size_t) l * T * N;
    const int32_t* res = c.d_res + (size_t) l * NE;
    const uint32_t ring = (uint32_t) (l + 1);
    PlanView pv(c.plan, c.plan_cap);
    const int64_t cap = (int64_t) T * K;
    pr.begin(cs);
    auto sk = [&](int step) { return (c.skip >> step) & 1u; };
    // 5: the shared expert (sh_fork_late: forked after the doorbell; EARLY_SH: forked at the layer's start, so it runs while the front is latency-bound)
    const bool no_sh = sk(S_SHARED);
    auto shared_stage = [&]() {
        if (sh && !no_sh) {
            CK(cudaEventRecord(c.ev_fork, cs));
            CK(cudaStreamWaitEvent(sh, c.ev_fork, 0));
        }
        if (!no_sh) {
            k::NativeSharedWeights nsw;
            nsw.gate_type = GGML_Q8_0; nsw.gate_data = w.sh_gate;
            nsw.up_type = GGML_Q8_0; nsw.up_data = w.sh_up;
            nsw.down_type = GGML_Q8_0; nsw.down_data = w.sh_down;
            nsw.q8_1 = c.sh_xq;      // sh_fork: sh_xq_, no interleaved scratch (also used inline here, so the kernels are the graph's)
            nsw.q8_1_il = nullptr;
            cudaStream_t ss = sh ? sh : cs;
            k::shared_expert_multi(T, x, c.sh_bf16, nsw, w.sh_gi, c.sh_gate, c.sh_up, c.sh_g, c.shared, N, FF, ss, nullptr, 0);
            if (sh) CK(cudaEventRecord(c.ev_join, sh));
        }
    };
    if (EARLY_SH) shared_stage();
    if (FUSE_F) {
        if (!sk(S_PROJ))
            k::mk_moe_front(x, w.router, T, c.front_ws, ids, wt, res, c.cache_base, c.slot_off_d, c.blob, c.plan, c.plan_cap, c.m_x,
                            c.m_ids + (size_t) (ring - 1) * (size_t) c.ids_stride, c.m_seq, c.skip_hit, ring, c.nat_xq, cs, g_front_ll);
        pr.done(S_PROJ, cs); pr.done(S_TOPK, cs); pr.done(S_PLAN, cs); pr.done(S_BELL, cs);
    } else {
    // 1-2: the window's routing (moe_route_window, batched branch)
        if (!sk(S_PROJ)) k::bf16_gemv_fp32_mmvf_cols(x, w.router, c.logits, N, NE, T, cs);
        pr.done(S_PROJ, cs);
        if (!sk(S_TOPK)) k::router_top10(c.logits, T, NE, K, ids, wt, cs);
        pr.done(S_TOPK, cs);
        // 3: the device hit plan
        if (!sk(S_PLAN)) k::resident_hits_plan(ids, T * K, K, res, NE, c.cache_base, c.slot_off_d, c.blob, c.plan, c.plan_cap, cs);
        pr.done(S_PLAN, cs);
        // 4: doorbell + skip word (the step's own ids slot)
        if (!sk(S_BELL))
            k::doorbell_publish_res_skip(x, ids, res, NE, (int64_t) T * N, (int64_t) T * K, c.m_x, c.m_ids + (size_t) (ring - 1) * (size_t) c.ids_stride,
                                         c.m_seq, c.skip_hit, ring, cs);
        pr.done(S_BELL, cs);
    }
    if (!EARLY_SH) shared_stage();
    pr.done(S_SHARED, cs);
    // 6: the experts' q8_1 image of the input
    if (!FUSE_F && !sk(S_QUANT)) k::quantize_q8_1_rows(x, T, N, c.nat_xq, cs);
    pr.done(S_QUANT, cs);
    // 7: the grouped experts (VRAM hits)
    if (sk(S_EXPERTS)) {}
    else if (DN_ONLY) {   // native gate/up + SwiGLU + q8_1, then mk_dn_kernel
        void* hq = nullptr;
        if (GU2) {
            hq = c.exp_hq;
            k::mk_moe_gu(c.nat_xq, T, c.plan, c.plan_cap, cap, hq, c.lay.gu_row, c.lay.up_off, cs);
        } else {
            hq = k::native_expert_grouped_gu(c.lay, pv.ptr, pv.start, pv.counts, pv.dst, pv.tok, cap, cap, c.nat_xq, c.hit_scratch, cs);
        }
        k::mk_moe_down(hq, T, c.plan, c.plan_cap, c.plan_cap, c.hit_out, c.lay.down_off, c.lay.d_row, cs);
    }
    else if (FUSE_E) k::mk_moe_experts(c.nat_xq, T, c.plan, c.plan_cap, c.exp_hq, c.hit_out, c.lay.gu_row, c.lay.up_off, c.lay.down_off, c.lay.d_row, cs);
    else k::native_expert_grouped(c.lay, pv.ptr, pv.start, pv.counts, pv.dst, pv.tok, cap, cap, c.nat_xq, c.hit_scratch, c.hit_out, cs, 0);
    pr.done(S_EXPERTS, cs);
    if (FUSE_T) {
        // 11: join the shared expert, then 8-10 + 12 in one launch
        if (sh && !no_sh) CK(cudaStreamWaitEvent(cs, c.ev_join, 0));
        if (!sk(S_WAIT))
            k::mk_moe_tail(c.hit_out, wt, c.shared, bo, c.m_ymiss, c.plan, c.plan_cap, T, c.m_flag, ring, ring > 1 ? c.skip_hit : nullptr, cs);
        pr.done(S_WAIT, cs); pr.done(S_COPY, cs); pr.done(S_ADD, cs);
    } else {
    // 8: layer 0 always waits on the host flag, later layers return at once on the skip word
        if (sk(S_WAIT)) {}
        else if (ring > 1) k::wait_flag_ge_or(c.m_flag, ring, c.skip_hit, cs);
        else k::wait_flag_ge(c.m_flag, ring, cs);
        pr.done(S_WAIT, cs);
        // 9-10: miss rows from the mapped buffer (all rows are hits: zeroed), hit rows added
        if (!sk(S_COPY)) k::copy_rows_from_mapped(c.parts, c.m_ymiss, (int64_t) T * K, N, pv.dst, pv.counts + 1, cs);
        pr.done(S_COPY, cs);
        if (!sk(S_ADD)) k::moe_hit_add(c.parts, c.hit_out, pv.dst, pv.counts + 1, cap, N, cs);
        pr.done(S_ADD, cs);
        // 11-12: join the shared expert, combine
        if (sh && !no_sh) CK(cudaStreamWaitEvent(cs, c.ev_join, 0));
        if (!sk(S_COMBINE)) k::native_moe_combine_multi(c.parts, wt, c.shared, bo, N, K, T, cs);
    }
    pr.done(S_COMBINE, cs);
}

void layer_ref(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr) { layer_impl<false, false>(c, l, cs, sh, pr); }
void layer_front(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr) { layer_impl<true, false>(c, l, cs, sh, pr); }
void layer_tail(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr) { layer_impl<false, true>(c, l, cs, sh, pr); }
void layer_fused1(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr) { layer_impl<true, true>(c, l, cs, sh, pr); }
void layer_fused2(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr) { layer_impl<true, true, true>(c, l, cs, sh, pr); }
void layer_fused2e(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr) { layer_impl<true, true, true, true>(c, l, cs, sh, pr); }
void layer_fused1e(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr) { layer_impl<true, true, false, true>(c, l, cs, sh, pr); }
void layer_fused3e(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr) { layer_impl<true, true, false, true, true>(c, l, cs, sh, pr); }

void layer_fused4e(Ctx& c, int l, cudaStream_t cs, cudaStream_t sh, const Probe& pr) { layer_impl<true, true, false, true, true, true>(c, l, cs, sh, pr); }

struct Variant {
    const char* name;
    LayerFn fn;
};
const Variant kVariants[] = {
    {"ref", layer_ref},
    {"front", layer_front},
    {"tail", layer_tail},
    {"fused1", layer_fused1},
    {"fused2", layer_fused2},
    {"fused2e", layer_fused2e},   // fused2 with the shared expert forked at the layer start
    {"fused1e", layer_fused1e},   // fused1 with the shared expert forked at the layer start
    {"fused3e", layer_fused3e},   // fused1e with the routed down on mk_dn_kernel (native gate/up)
    {"fused4e", layer_fused4e},   // fused3e with the routed gate/up on mk_gu2_kernel (row-pipelined through shared memory)
};

// ---------------------------------------------------------------------------------------------------- setup
double gb(double bytes) { return bytes / 1e9; }

void set_env(const char* k_, const char* v) {
#if defined(_WIN32)
    _putenv_s(k_, v);
#else
    setenv(k_, v, 1);
#endif
}

void* dmalloc(size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    CK(cudaMemset(p, 0, bytes));
    return p;
}
template <class P>
P* dup(const void* host, size_t bytes) {
    void* d = dmalloc(bytes);
    CK(cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice));
    return (P*) d;
}
void* mapped_alloc(size_t bytes, void** dev) {
    void* h = nullptr;
    CK(cudaHostAlloc(&h, bytes, cudaHostAllocMapped));
    std::memset(h, 0, bytes);
    CK(cudaHostGetDevicePointer(dev, h, 0));
    return h;
}

struct Opts {
    std::string variant = "ref", save, check;
    int layers = 40, warmup = 20, replays = 200, step_iters = 50, stress = 0;
    uint64_t seed = 20240611;
    float xstd = 0.333f, noise = 0.9f;   // token 1 = token 0 + (noise * xstd = 0.3) * N(0,1); xstd tuned for ~13 distinct experts / 16 picks
    bool timing = true, ablate = true;
    uint32_t skip = 0;   // --skip <mask>: bit i = leave step i out of every graph (timing experiments; outputs meaningless)
};

void build_model(Ctx& c, const Opts& o) {
    c.L = o.layers;
    c.lay = k::native_expert_layout(GGML_IQ4_XS, GGML_Q4_K, N, FF);
    if (!k::native_expert_supported(GGML_IQ4_XS, GGML_Q4_K, N, FF)) { std::fprintf(stderr, "native experts IQ4_XS/Q4_K not supported\n"); std::exit(1); }
    c.blob = (long long) c.lay.bytes;
    const size_t gu_rows = (size_t) FF * c.lay.gu_row, d_rows = (size_t) N * c.lay.d_row;
    if (c.lay.up_off != gu_rows || c.lay.down_off != 2 * gu_rows || c.lay.bytes != 2 * gu_rows + d_rows) {
        std::fprintf(stderr, "unexpected expert layout: up_off %zu down_off %zu bytes %zu\n", c.lay.up_off, c.lay.down_off, c.lay.bytes);
        std::exit(1);
    }
    const size_t slots = (size_t) c.L * 32;
    CK(cudaMalloc((void**) &c.cache_base, slots * (size_t) c.blob));
    std::vector<unsigned long long> so(slots);
    for (size_t s = 0; s < slots; ++s) so[s] = (unsigned long long) s * (unsigned long long) c.blob;
    c.slot_off_d = dup<unsigned long long>(so.data(), so.size() * 8);
    std::vector<int32_t> res((size_t) c.L * NE);
    for (int l = 0; l < c.L; ++l)
        for (int e = 0; e < NE; ++e) res[(size_t) l * NE + e] = l * 32 + (e % 32);
    c.d_res = dup<int32_t>(res.data(), res.size() * 4);

    // inputs: token 1 = token 0 + noise
    std::vector<float> hx((size_t) c.L * T * N);
    {
        Rng r(o.seed ^ 0x1234567ull);
        for (int l = 0; l < c.L; ++l) {
            float* x = &hx[(size_t) l * T * N];
            for (int i = 0; i < N; ++i) x[i] = o.xstd * r.gauss();
            for (int i = 0; i < N; ++i) x[N + i] = x[i] + o.noise * o.xstd * r.gauss();
        }
    }
    c.x = dup<float>(hx.data(), hx.size() * 4);

    // weights, one layer at a time through host staging
    const size_t blob = (size_t) c.blob;
    std::vector<uint8_t> hb(32 * blob);
    std::vector<uint16_t> hr((size_t) NE * N), hgi(N);
    std::vector<float> wf((size_t) FF * N);
    std::vector<uint8_t> q8((size_t) FF * N / 32 * 34);
    c.lw.resize((size_t) c.L);
    for (int l = 0; l < c.L; ++l) {
        Rng r(o.seed + 7919ull * (uint64_t) (l + 1));
        // router + shared gate: bf16 N(0, 0.02)
        for (auto& v : hr) v = f2bf(0.02f * r.gauss());
        for (auto& v : hgi) v = f2bf(0.02f * r.gauss());
        LayerW& w = c.lw[(size_t) l];
        w.router = dup<uint16_t>(hr.data(), hr.size() * 2);
        w.sh_gi = dup<uint16_t>(hgi.data(), hgi.size() * 2);
        // shared expert Q8_0 (gate, up: [FF][N]; down: [N][FF])
        for (int m = 0; m < 3; ++m) {
            for (auto& v : wf) v = 0.02f * r.gauss();
            quant_q8_0(wf, q8.data());
            const uint8_t* d = dup<uint8_t>(q8.data(), q8.size());
            (m == 0 ? w.sh_gate : m == 1 ? w.sh_up : w.sh_down) = d;
        }
        // 32 expert slots: random bytes, valid small fp16 scale fields
        for (size_t i = 0; i < hb.size(); i += 8) {
            const uint64_t v = r.next();
            std::memcpy(&hb[i], &v, 8);
        }
        for (int s = 0; s < 32; ++s) {
            uint8_t* b = &hb[(size_t) s * blob];
            for (int part = 0; part < 2; ++part) {   // gate, up: IQ4_XS, 136 B blocks {half d; ...}
                uint8_t* rows = b + (size_t) part * gu_rows;
                for (size_t blk = 0; blk < gu_rows / 136; ++blk) {
                    const uint16_t d = f2h(1.5e-5f * (0.5f + r.uni()));
                    std::memcpy(rows + blk * 136, &d, 2);
                }
            }
            uint8_t* dn = b + 2 * gu_rows;   // down: Q4_K, 144 B blocks {half d, dmin; ...}
            for (size_t blk = 0; blk < d_rows / 144; ++blk) {
                const float d = 6e-5f * (0.5f + r.uni());
                const uint16_t dh = f2h(d), mh = f2h(d * 7.5f * (0.8f + 0.4f * r.uni()));
                std::memcpy(dn + blk * 144, &dh, 2);
                std::memcpy(dn + blk * 144 + 2, &mh, 2);
            }
        }
        CK(cudaMemcpy(c.cache_base + (size_t) l * 32 * blob, hb.data(), hb.size(), cudaMemcpyHostToDevice));
    }

    // outputs and scratch
    c.ids = (int32_t*) dmalloc((size_t) c.L * TK * 4);
    c.w = (float*) dmalloc((size_t) c.L * TK * 4);
    c.bo = (float*) dmalloc((size_t) c.L * T * N * 4);
    c.logits = (float*) dmalloc((size_t) T * NE * 4);
    c.shared = (float*) dmalloc((size_t) T * N * 4);
    c.parts = (float*) dmalloc((size_t) T * K * N * 4);
    c.hit_out = (float*) dmalloc((size_t) T * K * N * 4);
    c.sh_gate = (float*) dmalloc((size_t) T * FF * 4);
    c.sh_up = (float*) dmalloc((size_t) T * FF * 4);
    c.sh_g = (float*) dmalloc((size_t) (T + 4) * 4);
    c.sh_bf16 = (uint16_t*) dmalloc((size_t) T * N * 2);
    {
        const long long cap = c.plan_cap;
        const long long ptr_off = ((4 + (cap + 1) + 2 * cap) + 1) & ~1ll;
        const long long i32 = ptr_off + 4 * cap + (cap + 1) + 64;
        c.plan = (int32_t*) dmalloc((size_t) i32 * 4);
    }
    c.nat_xq = (uint8_t*) dmalloc((size_t) T * (N / 32) * 36);
    c.sh_xq = (uint8_t*) dmalloc(k::native_q8_1_bytes(N, T));
    c.hit_scratch = (uint8_t*) dmalloc(k::native_expert_scratch_bytes((int64_t) TK, FF));

    // doorbell / mapped buffers as verify.cpp allocates them
    void* d = nullptr;
    mapped_alloc((size_t) T * N * 4, &d); c.m_x = (float*) d;
    mapped_alloc((size_t) T * K * 4 * (size_t) (2 * c.L), &d); c.m_ids = (int32_t*) d;
    mapped_alloc(64, &d); c.m_seq = (uint32_t*) d;
    c.h_flag = (uint32_t*) mapped_alloc(64, &d); c.m_flag = (uint32_t*) d;
    mapped_alloc((size_t) T * K * N * 4, &d); c.m_ymiss = (float*) d;
    *(volatile uint32_t*) c.h_flag = 0x7fffffffu;   // wait_flag_ge never blocks
    c.skip_hit = (uint32_t*) dmalloc(64);
    c.front_ws = dmalloc(k::mk_moe_front_ws_bytes());
    c.exp_hq = dmalloc(k::mk_moe_experts_hq_bytes(c.plan_cap));
    CK(cudaEventCreateWithFlags(&c.ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&c.ev_join, cudaEventDisableTiming));
}

// ---------------------------------------------------------------------------------------------------- graph / run helpers
cudaGraphExec_t capture(Ctx& c, LayerFn fn, int nl, cudaStream_t cs, cudaStream_t sh, const Probe* probes /*[nl] or null*/, bool use_fork) {
    CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < nl; ++l) fn(c, l, cs, use_fork ? sh : nullptr, probes ? probes[l] : Probe());
    cudaGraph_t g = nullptr;
    CK(cudaStreamEndCapture(cs, &g));
    cudaGraphExec_t ge = nullptr;
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphDestroy(g));
    return ge;
}

struct Outputs {
    std::vector<int32_t> ids;
    std::vector<float> w, bo;
};
Outputs fetch(const Ctx& c) {
    Outputs o;
    o.ids.resize((size_t) c.L * TK);
    o.w.resize((size_t) c.L * TK);
    o.bo.resize((size_t) c.L * T * N);
    CK(cudaMemcpy(o.ids.data(), c.ids, o.ids.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.w.data(), c.w, o.w.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.bo.data(), c.bo, o.bo.size() * 4, cudaMemcpyDeviceToHost));
    return o;
}
void clear_outputs(Ctx& c) {
    CK(cudaMemset(c.ids, 0xff, (size_t) c.L * TK * 4));
    CK(cudaMemset(c.w, 0, (size_t) c.L * TK * 4));
    CK(cudaMemset(c.bo, 0, (size_t) c.L * T * N * 4));
}

constexpr uint32_t kMagic = 0x4f4d4b4du;   // "MKMO"
bool save_outputs(const char* path, const Outputs& o, int L) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    const uint32_t hdr[6] = {kMagic, 1, (uint32_t) L, T, K, N};
    std::fwrite(hdr, 4, 6, f);
    for (int l = 0; l < L; ++l) {
        std::fwrite(&o.ids[(size_t) l * TK], 4, TK, f);
        std::fwrite(&o.w[(size_t) l * TK], 4, TK, f);
        std::fwrite(&o.bo[(size_t) l * T * N], 4, (size_t) T * N, f);
    }
    std::fclose(f);
    return true;
}
bool load_outputs(const char* path, Outputs& o, int& L) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    uint32_t hdr[6];
    if (std::fread(hdr, 4, 6, f) != 6 || hdr[0] != kMagic || hdr[3] != T || hdr[4] != K || hdr[5] != N) { std::fclose(f); return false; }
    L = (int) hdr[2];
    o.ids.resize((size_t) L * TK);
    o.w.resize((size_t) L * TK);
    o.bo.resize((size_t) L * T * N);
    bool ok = true;
    for (int l = 0; l < L && ok; ++l)
        ok = std::fread(&o.ids[(size_t) l * TK], 4, TK, f) == (size_t) TK && std::fread(&o.w[(size_t) l * TK], 4, TK, f) == (size_t) TK &&
             std::fread(&o.bo[(size_t) l * T * N], 4, (size_t) T * N, f) == (size_t) T * N;
    std::fclose(f);
    return ok;
}

// compares a run (a) against the saved reference (r)
bool compare(const Outputs& a, const Outputs& r, int L, const char* label) {
    size_t id_bad = 0, w_bad = 0, bo_eq = 0, nonfinite = 0;
    int layers_bad = 0;
    double max_abs = 0, max_rel = 0, ref_max = 0;
    for (float v : r.bo) ref_max = std::max(ref_max, (double) std::fabs(v));
    const double floor_ = 1e-3 * ref_max;
    for (int l = 0; l < L; ++l) {
        bool bad = false;
        for (int i = 0; i < TK; ++i) {
            if (a.ids[(size_t) l * TK + i] != r.ids[(size_t) l * TK + i]) { ++id_bad; bad = true; }
            if (std::memcmp(&a.w[(size_t) l * TK + i], &r.w[(size_t) l * TK + i], 4) != 0) { ++w_bad; bad = true; }
        }
        layers_bad += bad;
    }
    for (size_t i = 0; i < r.bo.size(); ++i) {
        const float x = a.bo[i], y = r.bo[i];
        if (!std::isfinite(x)) ++nonfinite;
        if (std::memcmp(&x, &y, 4) == 0) ++bo_eq;
        const double d = std::fabs((double) x - (double) y);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max((double) std::fabs(y), floor_));
    }
    std::printf("check %s: ids mismatches %zu / %zu, weights bitwise mismatches %zu / %zu (layers affected %d)\n", label, id_bad, r.ids.size(), w_bad,
                r.w.size(), layers_bad);
    std::printf("check %s: bo max abs diff %.3e, max rel diff %.3e (denominator max(|ref|, 1e-3*max|ref|=%.3e)), bitwise equal %zu / %zu, non-finite %zu\n",
                label, max_abs, max_rel, floor_, bo_eq, r.bo.size(), nonfinite);
    return id_bad == 0 && w_bad == 0 && nonfinite == 0 && max_abs == 0;
}

double mean(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += x;
    return v.empty() ? 0 : s / (double) v.size();
}

// time `nrep` replays of a graph, one event pair each: returns ms per replay
std::vector<float> time_graph(cudaGraphExec_t ge, cudaStream_t ls, int warm, int nrep) {
    for (int i = 0; i < warm; ++i) CK(cudaGraphLaunch(ge, ls));
    CK(cudaStreamSynchronize(ls));
    std::vector<cudaEvent_t> a((size_t) nrep), b((size_t) nrep);
    for (int i = 0; i < nrep; ++i) { CK(cudaEventCreate(&a[(size_t) i])); CK(cudaEventCreate(&b[(size_t) i])); }
    for (int i = 0; i < nrep; ++i) {
        CK(cudaEventRecord(a[(size_t) i], ls));
        CK(cudaGraphLaunch(ge, ls));
        CK(cudaEventRecord(b[(size_t) i], ls));
    }
    CK(cudaStreamSynchronize(ls));
    std::vector<float> ms((size_t) nrep);
    for (int i = 0; i < nrep; ++i) {
        CK(cudaEventElapsedTime(&ms[(size_t) i], a[(size_t) i], b[(size_t) i]));
        CK(cudaEventDestroy(a[(size_t) i])); CK(cudaEventDestroy(b[(size_t) i]));
    }
    return ms;
}

struct StepStats {
    double sum[NSTEPS] = {};
    double total = 0;
    long n = 0;   // layers measured
};

// per-step run: uncaptured (graph == false) or captured with external event nodes, shared expert inline on the one stream
bool run_steps(Ctx& c, LayerFn fn, cudaStream_t cs, cudaStream_t ls, int iters, bool graph, StepStats& st) {
    const int L = c.L;
    std::vector<cudaEvent_t> evs((size_t) L * (NSTEPS + 1));
    for (auto& e : evs) CK(cudaEventCreate(&e));
    std::vector<Probe> pr((size_t) L);
    for (int l = 0; l < L; ++l) { pr[(size_t) l].ev = &evs[(size_t) l * (NSTEPS + 1)]; pr[(size_t) l].external = graph; }
    cudaGraphExec_t ge = nullptr;
    if (graph) {
        CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < L; ++l) fn(c, l, cs, nullptr, pr[(size_t) l]);
        cudaGraph_t g = nullptr;
        CK(cudaStreamEndCapture(cs, &g));
        const cudaError_t e = cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { std::fprintf(stderr, "step graph: %s\n", cudaGetErrorString(e)); cudaGetLastError(); return false; }
    }
    auto once = [&]() {
        if (graph) CK(cudaGraphLaunch(ge, ls));
        else for (int l = 0; l < L; ++l) fn(c, l, cs, nullptr, pr[(size_t) l]);
    };
    cudaStream_t ws = graph ? ls : cs;
    for (int i = 0; i < 5; ++i) once();
    CK(cudaStreamSynchronize(ws));
    for (int it = 0; it < iters; ++it) {
        once();
        CK(cudaStreamSynchronize(ws));
        for (int l = 0; l < L; ++l) {
            cudaEvent_t* e = pr[(size_t) l].ev;
            for (int s = 0; s < NSTEPS; ++s) {
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e[s], e[s + 1]));
                st.sum[s] += ms * 1000.0;
            }
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e[0], e[NSTEPS]));
            st.total += ms * 1000.0;
            ++st.n;
        }
    }
    if (ge) cudaGraphExecDestroy(ge);
    for (auto e : evs) cudaEventDestroy(e);
    return true;
}


// --stress N: the fused front against the engine's four kernels (router proj, top-k, plan, doorbell, q8_1) on random inputs built to hit the
// corner cases (ties, duplicate router rows, near-ties, underflowing exponentials, NaN logits, missing experts, 1..4 tokens): every output byte
// (ids, weights, plan buffer, q8_1 image, mapped ids / x / seq, skip word) must be identical.
struct FrontOut {
    int32_t *ids = nullptr, *plan = nullptr, *m_ids = nullptr;
    float *w = nullptr, *m_x = nullptr;
    uint8_t* xq = nullptr;
    uint32_t *m_seq = nullptr, *skip = nullptr;
    static constexpr size_t kPlanInts = 1024, kXq = 4 * (N / 32) * 36;
    // host views of the mapped buffers are needed for the prefill: keep both pointers
    float* h_x = nullptr; int32_t* h_ids = nullptr; uint32_t* h_seq = nullptr;
    void alloc_all() {
        void* d = nullptr;
        ids = (int32_t*) dmalloc(32 * 4); w = (float*) dmalloc(32 * 4); plan = (int32_t*) dmalloc(kPlanInts * 4);
        xq = (uint8_t*) dmalloc(kXq); skip = (uint32_t*) dmalloc(64);
        h_x = (float*) mapped_alloc((size_t) 4 * N * 4, &d); m_x = (float*) d;
        h_ids = (int32_t*) mapped_alloc(32 * 4, &d); m_ids = (int32_t*) d;
        h_seq = (uint32_t*) mapped_alloc(64, &d); m_seq = (uint32_t*) d;
    }
    void prefill() {
        CK(cudaMemset(ids, 0xA5, 32 * 4)); CK(cudaMemset(w, 0xA5, 32 * 4)); CK(cudaMemset(plan, 0x5A, kPlanInts * 4));
        CK(cudaMemset(xq, 0x77, kXq)); CK(cudaMemset(skip, 0xFF, 64));
        std::memset(h_x, 0x33, (size_t) 4 * N * 4); std::memset(h_ids, 0x44, 32 * 4); std::memset(h_seq, 0, 64); h_seq[0] = 7;
    }
};

bool stress(Ctx& c, cudaStream_t cs, int trials, uint64_t seed) {
    FrontOut A, B;
    A.alloc_all(); B.alloc_all();
    float* d_x = (float*) dmalloc((size_t) 4 * N * 4);
    uint16_t* d_w = (uint16_t*) dmalloc((size_t) NE * N * 2);
    int32_t* d_res = (int32_t*) dmalloc((size_t) NE * 4);
    float* d_logits = (float*) dmalloc((size_t) 4 * NE * 4);
    Rng r(seed);
    const char* mode_name[8] = {"gauss", "ties", "dup rows", "peaked", "all zero", "NaN token", "large", "near-ties"};
    long bad[8] = {}, n_mode[8] = {}, with_miss = 0, ranks_tie_p = 0;
    long bad_field[9] = {};
    const char* field_name[9] = {"ids", "weights", "plan", "q8_1", "m_ids", "m_x", "m_seq", "skip", "-"};
    std::vector<float> hx((size_t) 4 * N);
    std::vector<uint16_t> hw((size_t) NE * N);
    std::vector<int32_t> hres(NE);
    for (int t = 0; t < trials; ++t) {
        const int mode = t % 8, nt = 1 + (t / 8) % 4;
        ++n_mode[mode];
        if (t % 500 == 0) { std::fprintf(stderr, "stress trial %d\n", t); }
        for (auto& v : hx) v = 0.33f * r.gauss();
        for (auto& v : hw) v = f2bf(0.02f * r.gauss());
        if (mode == 1) {
            for (auto& v : hx) v = (float) ((int) (r.next() % 33) - 16) / 16.0f;
            for (auto& v : hw) { const uint64_t u = r.next() % 4; v = u == 0 ? f2bf(-0.0625f) : u == 3 ? f2bf(0.0625f) : (uint16_t) 0; }
        } else if (mode == 2 || mode == 7) {
            const int pairs = 3 + (int) (r.next() % 8);
            for (int p = 0; p < pairs; ++p) {
                const int i = (int) (r.next() % NE), j = (int) (r.next() % NE);
                std::memcpy(&hw[(size_t) j * N], &hw[(size_t) i * N], (size_t) N * 2);
                if (mode == 7) hw[(size_t) j * N + (r.next() % N)] ^= (uint16_t) (1u << (r.next() % 3));   // a tiny change of one weight
            }
        } else if (mode == 3) {
            for (auto& v : hx) v *= 60.0f;
        } else if (mode == 4) {
            for (auto& v : hw) v = 0;
        } else if (mode == 5) {
            hx[0] = std::nanf("");
        } else if (mode == 6) {
            for (auto& v : hw) v = f2bf(0.5f * r.gauss());
            for (auto& v : hx) v = r.gauss();
        }
        const bool miss = (t % 3) == 1;
        with_miss += miss;
        for (int e = 0; e < NE; ++e) hres[(size_t) e] = (miss && r.next() % 10 == 0) ? -1 : (int32_t) (e % 32);
        CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_res, hres.data(), hres.size() * 4, cudaMemcpyHostToDevice));
        A.prefill(); B.prefill();
        CK(cudaDeviceSynchronize());
        const long long cap = (long long) nt * K;
        const uint32_t ring = 5;
        k::bf16_gemv_fp32_mmvf_cols(d_x, d_w, d_logits, N, NE, nt, cs);
        k::router_top10(d_logits, nt, NE, K, A.ids, A.w, cs);
        k::resident_hits_plan(A.ids, (int) cap, K, d_res, NE, c.cache_base, c.slot_off_d, c.blob, A.plan, cap, cs);
        k::doorbell_publish_res_skip(d_x, A.ids, d_res, NE, (int64_t) nt * N, cap, A.m_x, A.m_ids, A.m_seq, A.skip, ring, cs);
        k::quantize_q8_1_rows(d_x, nt, N, A.xq, cs);
        k::mk_moe_front(d_x, d_w, nt, c.front_ws, B.ids, B.w, d_res, c.cache_base, c.slot_off_d, c.blob, B.plan, cap, B.m_x, B.m_ids, B.m_seq, B.skip, ring, B.xq, cs, g_front_ll);
        CK(cudaStreamSynchronize(cs));
        std::vector<uint8_t> a(FrontOut::kXq + 4096), b(FrontOut::kXq + 4096);
        bool any_bad = false;
        auto cmp_dev = [&](int f, const void* pa, const void* pb, size_t n) {
            CK(cudaMemcpy(a.data(), pa, n, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), pb, n, cudaMemcpyDeviceToHost));
            if (std::memcmp(a.data(), b.data(), n) != 0) { ++bad_field[f]; any_bad = true; }
        };
        cmp_dev(0, A.ids, B.ids, 32 * 4);
        cmp_dev(1, A.w, B.w, 32 * 4);
        cmp_dev(2, A.plan, B.plan, FrontOut::kPlanInts * 4);
        cmp_dev(3, A.xq, B.xq, FrontOut::kXq);
        cmp_dev(7, A.skip, B.skip, 64);
        if (std::memcmp(A.h_ids, B.h_ids, 32 * 4) != 0) { ++bad_field[4]; any_bad = true; }
        if (std::memcmp(A.h_x, B.h_x, (size_t) 4 * N * 4) != 0) { ++bad_field[5]; any_bad = true; }
        if (std::memcmp(A.h_seq, B.h_seq, 64) != 0 || B.h_seq[0] != 8) { ++bad_field[6]; any_bad = true; }
        if (any_bad) {
            ++bad[mode];
            if (bad[mode] <= 2) std::printf("  trial %d (mode %s, %d tokens, misses %d): MISMATCH\n", t, mode_name[mode], nt, (int) miss);
        }
        // how many selected ranks sit in a probability tie (diagnostic of the corner coverage)
        std::vector<float> hwt(32);
        CK(cudaMemcpy(hwt.data(), B.w, 32 * 4, cudaMemcpyDeviceToHost));
        for (int q = 0; q < nt; ++q) for (int i = 1; i < K; ++i) ranks_tie_p += hwt[(size_t) (q * K + i)] == hwt[(size_t) (q * K + i - 1)];
    }
    long total_bad = 0;
    std::printf("stress: %d trials (front vs router proj + top-k + plan + doorbell + q8_1), %ld with missing experts, %ld adjacent equal weights\n", trials, with_miss, ranks_tie_p);
    for (int m = 0; m < 8; ++m) { std::printf("  %-10s %5ld trials, %ld mismatching\n", mode_name[m], n_mode[m], bad[m]); total_bad += bad[m]; }
    for (int f = 0; f < 8; ++f) if (bad_field[f]) std::printf("  field %s differs in %ld trials\n", field_name[f], bad_field[f]);
    std::printf("stress result: %s\n", total_bad == 0 ? "BITWISE IDENTICAL" : "DIFFERENT");
    return total_bad == 0;
}

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(1); } return argv[++i]; };
        if (a == "--variant") o.variant = next();
        else if (a == "--save") o.save = next();
        else if (a == "--check") o.check = next();
        else if (a == "--layers") o.layers = std::atoi(next());
        else if (a == "--warmup") o.warmup = std::atoi(next());
        else if (a == "--replays") o.replays = std::atoi(next());
        else if (a == "--step-iters") o.step_iters = std::atoi(next());
        else if (a == "--seed") o.seed = (uint64_t) std::strtoull(next(), nullptr, 10);
        else if (a == "--xstd") o.xstd = (float) std::atof(next());
        else if (a == "--noise") o.noise = (float) std::atof(next());
        else if (a == "--stress") o.stress = std::atoi(next());
        else if (a == "--no-timing") o.timing = false;
        else if (a == "--no-ablate") o.ablate = false;
        else if (a == "--front-v1") g_front_ll = false;
        else if (a == "--skip") o.skip = (uint32_t) std::strtoul(next(), nullptr, 0);
        else if (a == "--list") { for (const auto& v : kVariants) std::printf("%s\n", v.name); return 0; }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    const Variant* var = nullptr;
    for (const auto& v : kVariants) if (o.variant == v.name) var = &v;
    if (!var) { std::fprintf(stderr, "unknown variant %s (--list)\n", o.variant.c_str()); return 1; }

    // ---- environment: before the first engine call (the engine caches getenv in statics)
    set_env("STRATA_EXP_MODE", "8");
    set_env("STRATA_Q80_ROWS1", "1");
    set_env("STRATA_GU_SWIGLU", "1");
    set_env("STRATA_ROUTE_WIN", "1");
    CK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s (sm_%d%d), %.1f GiB\n", prop.name, prop.major, prop.minor, (double) prop.totalGlobalMem / (1ull << 30));
    const std::vector<std::string> applied = strata::core::apply_nv_defaults(prop.major * 10 + prop.minor == 86 ? 8 : prop.major, prop.major * 10 + prop.minor == 86 ? 6 : prop.minor, prop.totalGlobalMem);
    {
        std::printf("env set by the bench: STRATA_EXP_MODE=8 STRATA_Q80_ROWS1=1 STRATA_GU_SWIGLU=1 STRATA_ROUTE_WIN=1\n");
        std::printf("env set by nv_defaults (sm_86 table, apply_nv_defaults):");
        for (const auto& n : applied) std::printf(" %s=%s", n.c_str(), std::getenv(n.c_str()));
        std::printf("\n");
    }
    // the engine's native-path switches (generate.cpp, --native): these decide the shared expert's gate / the combine kernels
    k::shared_expert_set_native_bf16(true);
    k::native_moe_combine_set_enabled(true);
    k::native_router_set_enabled(true);

    Ctx c;
    build_model(c, o);
    CK(cudaDeviceSynchronize());
    cudaStream_t cs, sh, ls;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&sh, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&ls, cudaStreamNonBlocking));
    std::printf("model: %d layers, expert blob %lld B (gate/up %zu B/row, down %zu B/row), arena %.2f GiB; variant %s\n", c.L, c.blob, c.lay.gu_row, c.lay.d_row,
                (double) c.L * 32 * (double) c.blob / (1ull << 30), var->name);

    if (o.stress > 0) return stress(c, cs, o.stress, o.seed) ? 0 : 1;

    // ---- outputs: uncaptured inline run, then the graph run (the one that is saved / checked)
    clear_outputs(c);
    for (int l = 0; l < c.L; ++l) var->fn(c, l, cs, nullptr, Probe());
    CK(cudaStreamSynchronize(cs));
    const Outputs inline_out = fetch(c);

    clear_outputs(c);
    cudaGraphExec_t g_full = capture(c, var->fn, c.L, cs, sh, nullptr, true);
    CK(cudaGraphLaunch(g_full, ls));
    CK(cudaStreamSynchronize(ls));
    const Outputs out = fetch(c);

    // sanity: graph vs uncaptured, finite, distinct experts
    {
        size_t nf = 0;
        for (float v : out.bo) nf += !std::isfinite(v);
        double amax = 0, asum = 0;
        for (float v : out.bo) { amax = std::max(amax, (double) std::fabs(v)); asum += std::fabs(v); }
        std::printf("outputs: non-finite %zu, |bo| max %.3f mean %.4f\n", nf, amax, asum / (double) out.bo.size());
        compare(inline_out, out, c.L, "uncaptured-inline vs graph");
    }
    std::vector<int> distinct((size_t) c.L);
    double dsum = 0;
    int dmin = 99, dmax = 0;
    for (int l = 0; l < c.L; ++l) {
        std::vector<int32_t> v(out.ids.begin() + (size_t) l * TK, out.ids.begin() + (size_t) (l + 1) * TK);
        std::sort(v.begin(), v.end());
        distinct[(size_t) l] = (int) (std::unique(v.begin(), v.end()) - v.begin());
        dsum += distinct[(size_t) l];
        dmin = std::min(dmin, distinct[(size_t) l]);
        dmax = std::max(dmax, distinct[(size_t) l]);
    }
    std::printf("distinct experts per layer (of %d picks): mean %.2f, min %d, max %d (xstd %.2f, noise %.2f)\n", TK, dsum / c.L, dmin, dmax, o.xstd, o.noise);

    int rc = 0;
    if (!o.save.empty()) {
        if (save_outputs(o.save.c_str(), out, c.L)) std::printf("saved reference outputs: %s\n", o.save.c_str());
        else { std::fprintf(stderr, "cannot write %s\n", o.save.c_str()); rc = 1; }
    }
    if (!o.check.empty()) {
        Outputs ref;
        int rl = 0;
        if (!load_outputs(o.check.c_str(), ref, rl)) { std::fprintf(stderr, "cannot read %s (or geometry mismatch)\n", o.check.c_str()); return 1; }
        if (rl != c.L) { std::fprintf(stderr, "layer count differs: file %d, run %d\n", rl, c.L); return 1; }
        const bool same = compare(out, ref, c.L, o.check.c_str());
        std::printf("check result: %s\n", same ? "BITWISE IDENTICAL" : "DIFFERENT");
        if (!same) rc = 1;
    }
    if (!o.timing) return rc;
    if (o.skip) { c.skip = o.skip; g_full = capture(c, var->fn, c.L, cs, sh, nullptr, true); }

    // ---- 1. graph timing
    std::printf("\n== graph replays (%d warm-up, %d timed), GPU time per replay ==\n", o.warmup, o.replays);
    const auto ms40 = time_graph(g_full, ls, o.warmup, o.replays);
    const double m40 = mean(ms40), min40 = *std::min_element(ms40.begin(), ms40.end());
    // the same graph must still give the reference outputs after the replays
    {
        const Outputs again = fetch(c);
        const bool same = again.bo == out.bo && again.ids == out.ids && again.w == out.w;
        std::printf("outputs after %d replays identical to the first: %s\n", o.warmup + o.replays, same ? "yes" : "NO");
    }
    cudaGraphExec_t g_one = capture(c, var->fn, 1, cs, sh, nullptr, true);
    const auto ms1 = time_graph(g_one, ls, o.warmup, o.replays);
    const double m1 = mean(ms1), min1 = *std::min_element(ms1.begin(), ms1.end());
    std::printf("%-26s %12s %12s %14s %14s\n", "graph", "mean us", "min us", "mean us/layer", "min us/layer");
    std::printf("%-26s %12.1f %12.1f %14.2f %14.2f\n", "40-layer window", m40 * 1000, min40 * 1000, m40 * 1000 / c.L, min40 * 1000 / c.L);
    std::printf("%-26s %12.1f %12.1f %14.2f %14.2f\n", "1-layer graph (layer 0)", m1 * 1000, min1 * 1000, m1 * 1000, min1 * 1000);
    std::printf("(1-layer replays reuse one layer's weights, so L2 holds part of them)\n");

    // ---- 2. per-step breakdown
    std::printf("\n== per-step breakdown, one stream, shared expert inline, averaged over %d layers x %d iterations ==\n", c.L, o.step_iters);
    StepStats su, sg;
    const bool have_g = o.step_iters > 0 && run_steps(c, var->fn, cs, ls, o.step_iters, true, sg);
    if (o.step_iters > 0) run_steps(c, var->fn, cs, ls, o.step_iters, false, su);
    if (o.step_iters > 0) {
    std::printf("%-26s %14s %s\n", "step", "uncaptured us", have_g ? "   in-graph us (event nodes, no launch gaps)" : "");
    double tu = 0, tg = 0;
    for (int s = 0; s < NSTEPS; ++s) {
        const double u = su.sum[s] / (double) su.n, g = have_g ? sg.sum[s] / (double) sg.n : 0;
        tu += u; tg += g;
        if (have_g) std::printf("%-26s %14.2f %14.2f\n", kStepName[s], u, g);
        else std::printf("%-26s %14.2f\n", kStepName[s], u);
    }
    if (have_g) std::printf("%-26s %14.2f %14.2f\n", "sum of steps / layer", tu, tg);
    else std::printf("%-26s %14.2f\n", "sum of steps / layer", tu);
    std::printf("(uncaptured includes CPU launch gaps; the graph window above is the production figure)\n");
    }

    // ---- 2b. leave-one-out: the 40-layer graph without one step (marginal cost on the production critical path, events add nothing)
    if (o.ablate) {
        std::printf("\n== leave-one-out: 40-layer graph (shared expert forked) with one step left out, mean of %d replays ==\n", o.replays);
        std::printf("%-26s %12s %14s %14s\n", "step left out", "window us", "saved us", "saved us/layer");
        for (int s = 0; s < NSTEPS; ++s) {
            c.skip = 1u << s;
            cudaGraphExec_t ga = capture(c, var->fn, c.L, cs, sh, nullptr, true);
            const auto ms = time_graph(ga, ls, o.warmup, o.replays);
            cudaGraphExecDestroy(ga);
            const double m = mean(ms) * 1000;
            std::printf("%-26s %12.1f %14.1f %14.2f\n", s == S_SHARED ? "5 shared expert (+fork/join)" : kStepName[s], m, m40 * 1000 - m, (m40 * 1000 - m) / c.L);
        }
        c.skip = 0;
    }

    // ---- 3. bytes per window
    {
        const double router = (double) NE * N * 2, shared = 3.0 * (double) FF * N / 32 * 34 + (double) N * 2;
        double bytes = 0;
        for (int l = 0; l < c.L; ++l) bytes += router + shared + (double) distinct[(size_t) l] * (double) c.blob;
        std::printf("\n== weight bytes read per %d-layer window ==\n", c.L);
        std::printf("router %.0f B + shared %.0f B per layer (%.2f MiB), experts %.2f distinct x %.3f MiB = %.2f MiB per layer\n", router, shared,
                    (router + shared) / (1 << 20), dsum / c.L, (double) c.blob / (1 << 20), dsum / c.L * (double) c.blob / (1 << 20));
        std::printf("window total %.1f MiB (%.1f MiB per layer): at mean %.1f us -> %.1f GB/s, at min %.1f us -> %.1f GB/s (peak 936)\n",
                    bytes / (1 << 20), bytes / (1 << 20) / c.L, m40 * 1000, gb(bytes) / (m40 * 1e-3), min40 * 1000, gb(bytes) / (min40 * 1e-3));
    }
    return rc;
}
