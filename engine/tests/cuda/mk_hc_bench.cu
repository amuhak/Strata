// tests/cuda/mk_hc_bench.cu - standalone benchmark of the hyper-connection ("hc") read of one decode step (q4_lite geometry: n_embd 2048, hc 4,
// low rank 256; sm_86; T = 2 verify window; STRATA_HC_Q8=1, the Q8_0 projections) on the engine's real kernel launcher, for speed-up experiments.
//
// The reference variant ("ref") calls exactly what Verifier::pre()'s gr_read_group calls: strata::kernels::fused_gr_read_multi with the
// production FusedGrArgs (Q8_0 down / up, BF16 inject rows, apply = the previous block's folded write, in-place R), which on sm_86 with the default
// environment runs gr_down_q8_fast_kernel<T,4,true> then gr_up_q8_tc_kernel<T>.  A window is 40 layers x 2 reads (attention side "hc0", FFN side "hc1"),
// each of the 40 layers with its own synthetic weights (fixed seed), so the weights stream from DRAM as in a decode step.
//
//   (default)           graph timing: 40-layer window (80 reads), --runs times
//   --save <file>       write the outputs (per read: mixed, inject, rs, and R after the read)
//   --check <file>      compare this run's outputs with a saved file (bitwise)
//   --variant <name>    ref (default), others in kVariants (--list)
//   --T <n>             tokens (default 2)
//   --q8-inject         the inject rows as Q8_0 (q8_inject; the engine's weights) instead of BF16
//   --no-timing         outputs only
//   --trace <read>      per-CTA phase times (SM clock stamps) of that read's kernels, for the variants that stamp
//   HC_HOTNORM=1 / HC_ABL=n  timing experiments only (shared w_norm; leave work out of v1 kernels)
//   --spacer <MiB>      between reads, a kernel that streams that many MiB (evicts L2: production has attention / MoE there); its graph alone is subtracted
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
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "s26_tsum.cuh"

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

// ------------------------------------------------------------------------------------------------ geometry (q4_lite)
constexpr int N = 2048, HC = 4, D = N * HC, LR = 256, PR = LR + HC;
constexpr int NL = 40, NREADS = 2 * NL;
constexpr float EPS = 1e-6f;
constexpr int Q8B = 34;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uni() { return (float) ((next() >> 40) + 1) * (1.0f / 16777217.0f); }
    float gauss() {
        const float u1 = uni(), u2 = uni();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
    }
};
uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }
uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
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

// ------------------------------------------------------------------------------------------------ context
struct HalfW {
    const float* norm;        // f32 [D]
    const uint8_t* down;      // Q8_0 [LR][D]
    const uint8_t* up;        // Q8_0 [D][LR]
    const uint16_t* inject;   // bf16 [HC][D]
    const uint8_t* inject_q8; // Q8_0 [HC][D] (--q8-inject: the engine's Q8_0 inject rows)
};

struct Ctx {
    int T = 2;
    bool q8_inject = false;
    HalfW w[NL][2];
    float* R0 = nullptr;      // [T][D] the window's starting residual
    float* R = nullptr;       // [T][D] updated in place
    float* bo = nullptr;      // [2][T][N] the previous block's output folded into read r (attention side / FFN side)
    float* inj = nullptr;     // [NREADS + 1][T][HC]: inj[r] = read r's inj_prev, inj[r + 1] = its inject output
    float* mixed = nullptr;   // [NREADS][T][N]
    float* rs = nullptr;      // [NREADS][T][HC]
    float* lo = nullptr;      // [NREADS][T][LR] (workspace of the plain reads; unused on the Q8 TC path)
    float* snap = nullptr;    // [NREADS][T][D] R after read r (the correctness graph only)
    float* scratch = nullptr; // xn_scratch of fused_gr_read_multi: kFusedGrMaxT * D floats
    void* spacer = nullptr;
    size_t spacer_bytes = 0;
    unsigned* spacer_sink = nullptr;
    float* extra = nullptr;   // variants' workspace
    int trace_read = -1;      // --trace: the read whose kernels stamp globaltimer values
    unsigned long long* trace_buf = nullptr;   // [2][320][8]
};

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

// ------------------------------------------------------------------------------------------------ the reference read
// What gr_read_group does for one read of the window: r = 2 * layer + half.
void fill_args(const Ctx& c, int r, k::FusedGrArgs* fa) {
    static const bool hotw = std::getenv("HC_HOTW") != nullptr;   // timing experiment: every read uses layer 0's first read weights (L2-resident, no spacer)
    const int l = hotw ? 0 : (r >> 1), h = hotw ? 0 : (r & 1);
    const bool apply = r > 0;   // the first read of the window has no pending write
    const HalfW& w = c.w[l][h];
    for (int t = 0; t < c.T; ++t) {
        k::FusedGrArgs& a = fa[t];
        a = k::FusedGrArgs();
        a.R = c.R + (size_t) t * D;
        a.R_out = c.R + (size_t) t * D;
        a.apply = apply;
        a.bo_prev = c.bo + ((size_t) (r & 1) * c.T + t) * N;   // two buffers reused (production: the previous block's output, L2-hot)
        a.inj_prev = c.inj + ((size_t) r * c.T + t) * HC;
        a.w_norm = w.norm;
        a.w_down = nullptr;
        a.w_up = nullptr;
        a.w_inject = w.inject;
        a.q8_down = w.down;
        a.q8_up = w.up;
        a.q8_inject = c.q8_inject ? w.inject_q8 : nullptr;
        a.s_down = nullptr;
        a.s_up = nullptr;
        a.eps = EPS;
        a.lo = c.lo + ((size_t) r * c.T + t) * LR;
        a.rs = c.rs + ((size_t) r * c.T + t) * HC;
        a.inject_out = c.inj + ((size_t) (r + 1) * c.T + t) * HC;
        a.mixed = c.mixed + ((size_t) r * c.T + t) * N;
    }
}

void read_ref(Ctx& c, int r, cudaStream_t cs) {
    k::FusedGrArgs fa[k::kFusedGrMaxT];
    fill_args(c, r, fa);
    k::fused_gr_read_multi(fa, c.T, c.scratch, (void*) cs, nullptr, 0);
}

// perf-3090 STRATA_HC_QONE: the production read with the one-launch kernel also writing mixed's q8_1 image (and, with `g_qone_il`, the interleaved copy).
uint8_t* g_qone_xq = nullptr;   // [T][N/32] x 36 bytes
uint8_t* g_qone_il = nullptr;   // native_q8_1_il_bytes(N, T)
bool g_qone_with_il = true;
void read_qone(Ctx& c, int r, cudaStream_t cs) {
    k::FusedGrArgs fa[k::kFusedGrMaxT];
    fill_args(c, r, fa);
    if (r & 1) { k::fused_gr_read_multi(fa, c.T, c.scratch, (void*) cs, nullptr, 0); return; }   // (the mixer-side reads only)
    int *bm = nullptr, *pm = nullptr; float* dl = nullptr; int cp = 0;
    if (g_qone_with_il && c.T >= 2) k::native_q8_1_il_export(g_qone_il, N, c.T, &bm, &pm, &dl, &cp);
    for (int t = 0; t < c.T; ++t) {
        fa[t].q8_one = g_qone_xq + (size_t) t * (N / 32) * 36;
        fa[t].q8_il_bm = bm; fa[t].q8_il_pm = pm; fa[t].q8_il_dl = dl; fa[t].q8_il_cp = cp;
    }
    const bool q = k::fused_gr_read_multi(fa, c.T, c.scratch, (void*) cs, nullptr, 0);
    if (!q) { std::fprintf(stderr, "qone: the read declined the q8_1 image\n"); std::exit(1); }
}

// ------------------------------------------------------------------------------------------------ variant kernels
// Copies of gr_down_q8_fast_kernel<T,4,true> / gr_up_q8_tc_kernel<T> (src/kernels/cuda/fused_gr.cu) with the same per-element arithmetic and
// reduction orders; only the staging / scheduling changes.  q4_lite geometry: chunk 1024 columns, 8 chunks, 2 per stream, low rank 256.
constexpr int KC = 1024, NKC = D / KC, CPS = N / KC, SPB = KC / 128, NB_UP = LR / 32, UP8_COLS = 8, UP8_BLOCKS = N / UP8_COLS;
constexpr int WARPS = 8, THREADS = 256, RPW = 4, RG_ = LR / (WARPS * RPW);   // 8 row groups (+1: the inject rows)
constexpr int ROWSEG = KC / 32 * Q8B;                                        // 1088 B: one row's chunk of Q8_0 blocks (16-byte aligned)
static_assert(ROWSEG % 16 == 0 && (D / 32 * Q8B) % 16 == 0, "16-byte aligned Q8_0 row segments");

struct GrM {
    k::FusedGrArgs a[k::kFusedGrMaxT];
    float* xn;
    int T;
    int abl;   // timing experiments only: leave work out (outputs meaningless)
    unsigned long long* trace;   // --trace: [CTA][8] globaltimer stamps of thread 0 (null: off)
};

__device__ __forceinline__ unsigned long long gtime() {
    unsigned long long v;
    v = (unsigned long long) clock64();
    return v;
}
#define TRACE(i) do { if (m.trace != nullptr && threadIdx.x == 0) m.trace[(size_t) cta_id * 8 + (i)] = gtime(); } while (0)
// x*x + y*y + z*z + w*w with the contraction written out.  The plain expression is contracted by the compiler, and which of the first two products stays a
// separate multiply differs between kernel instantiations: the production kernel keeps x*x for T = 1 and y*y for T >= 2 (found by bitwise comparison at
// T = 1..4), so every variant states it.
template <int T>
__device__ __forceinline__ float sumsq4(const float4 r) {
    float t;
    if (T == 1) {
        t = r.x * r.x;
        t = fmaf(r.y, r.y, t);
    } else {
        t = r.y * r.y;
        t = fmaf(r.x, r.x, t);
    }
    t = fmaf(r.z, r.z, t);
    return fmaf(r.w, r.w, t);
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint32_t ld16g(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
__device__ __forceinline__ uint32_t ld16s(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float4 q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
}
// d * (float) (int8_t) byte, exactly, without the I2F instruction (16 / clk / SM on GA10x): the offset-binary byte is OR-ed into the mantissa of 2^23, and
// 2^23 + 128 is subtracted (all steps exact)
__device__ __forceinline__ float4 q8_four_fast(uint32_t q, float d) {
    const uint32_t qx = q ^ 0x80808080u;
    constexpr float M = 8388736.0f;   // 2^23 + 128
    const float f0 = __uint_as_float(__byte_perm(qx, 0x4B000000u, 0x7440)) - M;
    const float f1 = __uint_as_float(__byte_perm(qx, 0x4B000000u, 0x7441)) - M;
    const float f2 = __uint_as_float(__byte_perm(qx, 0x4B000000u, 0x7442)) - M;
    const float f3 = __uint_as_float(__byte_perm(qx, 0x4B000000u, 0x7443)) - M;
    return make_float4(d * f0, d * f1, d * f2, d * f3);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t) __cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
__device__ __forceinline__ void mma_s8(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// DOWN, v1: the CTA's 32 rows x 1024 columns of Q8_0 weights arrive by 16-byte cp.async into shared memory (the plain kernel issues 96 two-byte loads a
// thread), the inject CTAs' BF16 rows the same way (the plain kernel loads them after the barrier).  PFX: also prefetch the up projection's Q8_0 bytes to
// L2 (one line a thread) for the up kernel.
template <int T, int PFX>
__global__ void __launch_bounds__(THREADS) down_v1(GrM m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = k::s26ts::pow2_ceil(T);
    extern __shared__ __align__(16) uint8_t dsm[];
    uint8_t* const wq = dsm;                                        // 32 * ROWSEG bytes
    float* const xs = reinterpret_cast<float*>(dsm + 32 * ROWSEG);  // [T][KC]
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int cta_id = blockIdx.y * gridDim.x + blockIdx.x;
    TRACE(0);
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / CPS;
    const bool inj = rg == RG_;
    const int nrows = inj ? (warp < HC ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = k::s26ts::tsum_token<P>(lane);
    const bool owner = lane == k::s26ts::tsum_lane<P>(tk) && tk < T;
    // weights -> shared memory
    if (!inj) {
        const uint8_t* src = m.a[0].q8_down + (size_t) (rg * 32) * (D / 32) * Q8B + (size_t) kc * ROWSEG;
        for (int j = t; j < 32 * (ROWSEG / 16); j += THREADS) {
            const int row = j / (ROWSEG / 16), off = j - row * (ROWSEG / 16);
            cp_async16(wq + (size_t) row * ROWSEG + off * 16, src + (size_t) row * (D / 32) * Q8B + off * 16);
        }
    } else {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(m.a[0].w_inject) + (size_t) kc * KC * 2;
        for (int j = t; j < HC * (KC * 2 / 16); j += THREADS) {
            const int row = j / (KC * 2 / 16), off = j - row * (KC * 2 / 16);
            cp_async16(wq + (size_t) row * (KC * 2) + off * 16, src + (size_t) row * D * 2 + off * 16);
        }
    }
    cp_async_commit();
    if constexpr (PFX == 1) {
        const size_t line = (size_t) (blockIdx.y * gridDim.x + blockIdx.x) * THREADS + t;
        if (line < (size_t) D * NB_UP * Q8B / 128) prefetch_l2(m.a[0].q8_up + line * 128);
    }
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    {   // the staging, as the PFS path of the plain kernel (KC / 4 == THREADS)
        const int col = kc * KC + 4 * t;
        float4 rr[T], bb[T], gn[T];
        float gwk[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const k::FusedGrArgs& a = m.a[k];
            rr[k] = *reinterpret_cast<const float4*>(a.R + col);
            gn[k] = *reinterpret_cast<const float4*>(a.w_norm + col);
            gwk[k] = 0.0f;
            if (a.apply) {
                bb[k] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                gwk[k] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float4 r = rr[k];
            if (m.a[k].apply) {
                const float4 b = bb[k];
                r.x = fmaf(b.x, gwk[k], r.x); r.y = fmaf(b.y, gwk[k], r.y);
                r.z = fmaf(b.z, gwk[k], r.z); r.w = fmaf(b.w, gwk[k], r.w);
            }
            const float4 g = gn[k];
            ssp[k] += sumsq4<T>(r);
            *reinterpret_cast<float4*>(&xs[k * KC + 4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    {
        const float v = k::s26ts::tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    TRACE(1);
    cp_async_wait_all();
    __syncthreads();
    TRACE(2);
    if constexpr (PFX == 2) {
        const size_t line = (size_t) (blockIdx.y * gridDim.x + blockIdx.x) * THREADS + t;
        if (line < (size_t) D * NB_UP * Q8B / 128) prefetch_l2(m.a[0].q8_up + line * 128);
    }
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * NKC + kc] = s;
    }
    if (nrows == 0 || m.abl == 2) return;
    TRACE(3);
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        const uint8_t* rowp = wq + (size_t) (inj ? warp : warp * RPW + r) * (inj ? KC * 2 : ROWSEG);
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj) {
                const uint2 b = *reinterpret_cast<const uint2*>(rowp + v * 2);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                const uint8_t* blk = rowp + (4 * s + bl) * Q8B;
                w = q8_four(ld16s(blk + 2 + 4 * sub) | ld16s(blk + 4 + 4 * sub) << 16, q8_half(ld16s(blk)));
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k * KC + v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = k::s26ts::tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * NKC + kc) * PR + prow] = v;
    }
    TRACE(4);
}

// DOWN, v2: v1 with warp-private cp.async groups, one per Q8_0 row (a warp loads the rows it multiplies): the staging barrier no longer waits for the
// weights, and a warp starts its row r as soon as that row's bytes landed (wait_group) while the later rows are still in flight.
template <int N_> __device__ __forceinline__ void cp_async_wait_n() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N_)); }
template <int T, int PFX>
__global__ void __launch_bounds__(THREADS) down_v2(GrM m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = k::s26ts::pow2_ceil(T);
    extern __shared__ __align__(16) uint8_t dsm[];
    uint8_t* const wq = dsm;
    float* const xs = reinterpret_cast<float*>(dsm + 32 * ROWSEG);
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int cta_id = blockIdx.y * gridDim.x + blockIdx.x;
    TRACE(0);
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / CPS;
    const bool inj = rg == RG_;
    const int nrows = inj ? (warp < HC ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = k::s26ts::tsum_token<P>(lane);
    const bool owner = lane == k::s26ts::tsum_lane<P>(tk) && tk < T;
    if (!inj) {
        const uint8_t* src = m.a[0].q8_down + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * ROWSEG;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            for (int j = lane; j < ROWSEG / 16; j += 32)
                cp_async16(wq + (size_t) (warp * RPW + r) * ROWSEG + j * 16, src + (size_t) r * (D / 32) * Q8B + j * 16);
            cp_async_commit();
        }
    } else if (warp < HC) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(m.a[0].w_inject) + (size_t) warp * D * 2 + (size_t) kc * KC * 2;
        for (int j = lane; j < KC * 2 / 16; j += 32) cp_async16(wq + (size_t) warp * (KC * 2) + j * 16, src + j * 16);
        cp_async_commit();
    }
    if constexpr (PFX == 1) {
        const size_t line = (size_t) cta_id * THREADS + t;
        if (line < (size_t) D * NB_UP * Q8B / 128) prefetch_l2(m.a[0].q8_up + line * 128);
    }
    float ssp[P];
#pragma unroll
    for (int k_ = 0; k_ < P; ++k_) ssp[k_] = 0.0f;
    {
        const int col = kc * KC + 4 * t;
        float4 rr[T], bb[T], gn[T];
        float gwk[T];
#pragma unroll
        for (int k_ = 0; k_ < T; ++k_) {
            const k::FusedGrArgs& a = m.a[k_];
            rr[k_] = *reinterpret_cast<const float4*>(a.R + col);
            gn[k_] = *reinterpret_cast<const float4*>(a.w_norm + col);
            gwk[k_] = 0.0f;
            if (a.apply) {
                bb[k_] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                gwk[k_] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            }
        }
#pragma unroll
        for (int k_ = 0; k_ < T; ++k_) {
            float4 r = rr[k_];
            if (m.a[k_].apply) {
                const float4 b = bb[k_];
                r.x = fmaf(b.x, gwk[k_], r.x); r.y = fmaf(b.y, gwk[k_], r.y);
                r.z = fmaf(b.z, gwk[k_], r.z); r.w = fmaf(b.w, gwk[k_], r.w);
            }
            const float4 g = gn[k_];
            ssp[k_] += sumsq4<T>(r);
            *reinterpret_cast<float4*>(&xs[k_ * KC + 4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    {
        const float v = k::s26ts::tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    TRACE(1);
    __syncthreads();
    TRACE(2);
    if constexpr (PFX == 2) {
        const size_t line = (size_t) cta_id * THREADS + t;
        if (line < (size_t) D * NB_UP * Q8B / 128) prefetch_l2(m.a[0].q8_up + line * 128);
    }
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        if (inj) cp_async_wait_n<0>();
        else if (r == 0) cp_async_wait_n<RPW - 1>();
        else if (r == 1) cp_async_wait_n<RPW - 2>();
        else if (r == 2) cp_async_wait_n<RPW - 3>();
        else cp_async_wait_n<0>();
        __syncwarp();
        if (r == 0) TRACE(3);
        float acc[P];
#pragma unroll
        for (int k_ = 0; k_ < P; ++k_) acc[k_] = 0.0f;
        const uint8_t* rowp = wq + (size_t) (inj ? warp : warp * RPW + r) * (inj ? KC * 2 : ROWSEG);
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj) {
                const uint2 b = *reinterpret_cast<const uint2*>(rowp + v * 2);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                const uint8_t* blk = rowp + (4 * s + bl) * Q8B;
                w = q8_four(ld16s(blk + 2 + 4 * sub) | ld16s(blk + 4 + 4 * sub) << 16, q8_half(ld16s(blk)));
            }
#pragma unroll
            for (int k_ = 0; k_ < T; ++k_) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k_ * KC + v]);
                acc[k_] = fmaf(w.x, x.x, acc[k_]); acc[k_] = fmaf(w.y, x.y, acc[k_]);
                acc[k_] = fmaf(w.z, x.z, acc[k_]); acc[k_] = fmaf(w.w, x.w, acc[k_]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = k::s26ts::tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * NKC + kc) * PR + prow] = v;
    }
    TRACE(4);
}

// UP, v1: the weights arrive by cp.async first; the residual fold (R <- R + bo * gw, in place) and the epilogue operands are loaded / computed ahead of the
// dependent chain (R, bo_prev, inj_prev, w_norm are not written by the down kernel); the partial sums of every task are loaded together and the
// per-(token, stream) rsqrt comes from the sums of squares in registers, so there is no barrier before the chain.
template <int T>
__global__ void __launch_bounds__(THREADS) up_v1(GrM m, const float* __restrict__ part, const float* __restrict__ ssg) {
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;
    constexpr int STREAM_U4 = STREAM_BYTES / 16;
    __shared__ alignas(16) int8_t lo_q[8][LR];
    __shared__ float lo_d[8][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float g_out[T][HC][UP8_COLS];
    __shared__ float p_acc[4][HC][8][UP8_COLS];
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];
    static_assert(NB_UP == 8, "one task per warp and token");

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;
    const int cta_id = blockIdx.x;
    TRACE(0);
    {
        const int lc = warp & 3, lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) cp_async16(&s_w[lc][u], src4 + u);
        cp_async_commit();
    }
    // epilogue operands + the residual fold
    float rv = 0.0f, wn = 0.0f;
    int ep_tk = 0, ep_sc = 0, ep_dd = 0;
    const bool ep = t < T * HC * UP8_COLS;
    if (ep) {
        ep_tk = t >> 5; ep_sc = (t >> 3) & 3; ep_dd = t & 7;
        const int r_idx = ep_sc * N + d0 + ep_dd;
        const k::FusedGrArgs& a = m.a[ep_tk];
        rv = a.R[r_idx];
        wn = a.w_norm[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[ep_sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + ep_dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
    }
    TRACE(1);
    // rs[k][c] from the sums of squares
    float rsv[T][HC];
#pragma unroll
    for (int kk = 0; kk < T; ++kk)
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) ss += ssg[kk * NKC + c * CPS + j];
            rsv[kk][c] = rsqrtf(ss / (float) N + m.a[kk].eps);
        }
    TRACE(2);
    // the partial sums of every task of this warp
    constexpr int NIT = (T * NB_UP + WARPS - 1) / WARPS;
    float pv[NIT][HC][CPS];
#pragma unroll
    for (int i = 0; i < NIT; ++i) {
        const int kb = warp + WARPS * i;
        if (kb < T * NB_UP) {
            const int kk = kb / NB_UP, b = kb - kk * NB_UP, r = b * 32 + lane;
#pragma unroll
            for (int c = 0; c < HC; ++c)
#pragma unroll
                for (int j = 0; j < CPS; ++j) pv[i][c][j] = part[((size_t) kk * NKC + c * CPS + j) * PR + r];
        }
    }
    float injp[HC];
    const bool inj_blk = blockIdx.x == 0 && m.a[0].w_inject != nullptr && t < T * HC;
    int ik = 0, ir = 0;
    if (inj_blk) {
        ik = t / HC; ir = t - ik * HC;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) p += part[((size_t) ik * NKC + c * CPS + j) * PR + LR + ir];
            injp[c] = p;
        }
    }
#pragma unroll
    for (int i = 0; i < NIT; ++i) {
        const int kb = warp + WARPS * i;
        if (kb < T * NB_UP) {
            const int kk = kb / NB_UP, b = kb - kk * NB_UP, r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < CPS; ++j) p += pv[i][c][j];
                sum = fmaf(rsv[kk][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[kk][r] = (int8_t) qv;
            if (lane == 0) lo_d[kk][b] = dx;
        }
    }
    if (t < T * HC) {
        const int kk = t / HC, c = t - kk * HC;
        rsS[kk][c] = rsv[kk][c];
        if (blockIdx.x == 0) m.a[kk].rs[c] = rsv[kk][c];
    }
    if (inj_blk) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum = fmaf(rsv[ik][c], injp[c], sum);
        m.a[ik].inject_out[ir] = sum;
    }
    TRACE(3);
    cp_async_wait_all();
    __syncthreads();
    TRACE(4);
    if (m.abl == 3) return;

    const int pair = warp & 1, kh = warp >> 1, c0 = pair * 2, c1 = c0 + 1;
    const int g = lane >> 2, tig = lane & 3, t0 = 2 * tig, t1 = t0 + 1;
    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b_start = (kh * NB_UP) / 4, b_end = ((kh + 1) * NB_UP) / 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(ld16s(blk0));
        const float dw1 = q8_half(ld16s(blk1));
        const uint32_t a0 = ld16s(blk0 + 2 + tig * 4) | (ld16s(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = ld16s(blk0 + 18 + tig * 4) | (ld16s(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = ld16s(blk1 + 2 + tig * 4) | (ld16s(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = ld16s(blk1 + 18 + tig * 4) | (ld16s(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        mma_s8(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();
    TRACE(5);
    if (ep) {
        const float dot = (p_acc[0][ep_sc][ep_tk][ep_dd] + p_acc[1][ep_sc][ep_tk][ep_dd]) +
                          (p_acc[2][ep_sc][ep_tk][ep_dd] + p_acc[3][ep_sc][ep_tk][ep_dd]);
        g_out[ep_tk][ep_sc][ep_dd] = (rv * wn * rsS[ep_tk][ep_sc]) * sigmoidf_(dot);
    }
    __syncthreads();
    if (t < T * UP8_COLS) {
        const int kk = t >> 3, col = t & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[kk][sc][col];
        m.a[kk].mixed[d0 + col] = sum / (float) HC;
    }
    TRACE(6);
}

// ---- v3: the down kernel does the reduction of its row group (last CTA of the 8 chunks of a row group, counter hand-off), the up kernel only reads the
// 2.6 KB result.  The plain up kernel has every one of its 256 CTAs read all of `part` (4 MB of L2 traffic) and redo the same arithmetic.
//  down_v3: 1024 threads (a warp a row), the staging loads issued before the weights' cp.async (they queue behind them otherwise), per-row-group ssg copies,
//           last CTA of a row group: rs, lo = SiLU(...) quantized per 32 rows (= this row group) -> lo_q_g / lo_d_g, rs; the inject group's last CTA: inject_out.
//  up_v3  : lo_q / lo_d / rs / the R-fold operands loaded first, then the weights; one barrier; mma; epilogue (as v1).
struct V3Ws {   // in c.extra
    static constexpr int kCnt = 16;
};
template <int T, int PFX>
__global__ void __launch_bounds__(1024) down_v3(GrM m, float* __restrict__ part, float* __restrict__ ssg9, unsigned* __restrict__ cnt,
                                                int8_t* __restrict__ lo_q_g, float* __restrict__ lo_d_g) {
    constexpr int P = k::s26ts::pow2_ceil(T);
    extern __shared__ __align__(16) uint8_t dsm[];
    uint8_t* const wq = dsm;
    float* const xs = reinterpret_cast<float*>(dsm + 32 * ROWSEG);
    __shared__ float red[8][T];
    __shared__ int s_last;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int cta_id = blockIdx.y * gridDim.x + blockIdx.x;
    TRACE(0);
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / CPS;
    const bool inj = rg == RG_;
    const bool has_row = inj ? warp < HC : true;
    const int row0 = inj ? warp : rg * 32 + warp;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = k::s26ts::tsum_token<P>(lane);
    const bool owner = lane == k::s26ts::tsum_lane<P>(tk) && tk < T;
    float ssp[P];
#pragma unroll
    for (int k_ = 0; k_ < P; ++k_) ssp[k_] = 0.0f;
    // 1. staging loads (warps 0..7: one float4 column group a thread), issued first and all together (no branch between them: ptxas does not hoist
    //    loads across the `apply` branch, which made the plain kernel's staging a chain of three memory latencies)
    float4 rr[T], bb[T], gn[T];
    float igv[T];
    const bool stager = t < KC / 4;
    if (stager) {
        const int col = kc * KC + 4 * t;
#pragma unroll
        for (int k_ = 0; k_ < T; ++k_) {
            const k::FusedGrArgs& a = m.a[k_];
            igv[k_] = a.apply ? a.inj_prev[c] : 0.0f;
            rr[k_] = *reinterpret_cast<const float4*>(a.R + col);
            gn[k_] = *reinterpret_cast<const float4*>(a.w_norm + col);
            bb[k_] = a.apply ? *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    // 2. the weights: this warp's row
    if (has_row) {
        if (!inj) {
            const uint8_t* src = m.a[0].q8_down + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * ROWSEG;
            for (int j = lane; j < ROWSEG / 16; j += 32) cp_async16(wq + (size_t) warp * ROWSEG + j * 16, src + j * 16);
        } else {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(m.a[0].w_inject) + (size_t) warp * D * 2 + (size_t) kc * KC * 2;
            for (int j = lane; j < KC * 2 / 16; j += 32) cp_async16(wq + (size_t) warp * (KC * 2) + j * 16, src + j * 16);
        }
    }
    cp_async_commit();
    TRACE(7);
    if constexpr (PFX == 1) {
        const size_t line = (size_t) cta_id * 1024 + t;
        if (line < (size_t) D * NB_UP * Q8B / 128) prefetch_l2(m.a[0].q8_up + line * 128);
    }
    if (stager) {
#pragma unroll
        for (int k_ = 0; k_ < T; ++k_) {
            float4 r = rr[k_];
            if (m.a[k_].apply) {
                const float gw = 2.0f * sigmoidf_(igv[k_] / (float) HC);
                const float4 b = bb[k_];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = gn[k_];
            ssp[k_] += sumsq4<T>(r);
            *reinterpret_cast<float4*>(&xs[k_ * KC + 4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
        TRACE(6);
        const float v = k::s26ts::tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    TRACE(1);
    __syncthreads();
    TRACE(2);
    if (t < T) {
        float sq = 0.0f;
        for (int w = 0; w < 8; ++w) sq += red[w][t];
        ssg9[(rg * T + t) * NKC + kc] = sq;
    }
    if (has_row) {
        cp_async_wait_n<0>();
        __syncwarp();
        float acc[P];
#pragma unroll
        for (int k_ = 0; k_ < P; ++k_) acc[k_] = 0.0f;
        const uint8_t* rowp = wq + (size_t) warp * (inj ? KC * 2 : ROWSEG);
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj) {
                const uint2 b = *reinterpret_cast<const uint2*>(rowp + v * 2);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                const uint8_t* blk = rowp + (4 * s + bl) * Q8B;
                w = q8_four_fast(ld16s(blk + 2 + 4 * sub) | ld16s(blk + 4 + 4 * sub) << 16, q8_half(ld16s(blk)));
            }
#pragma unroll
            for (int k_ = 0; k_ < T; ++k_) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k_ * KC + v]);
                acc[k_] = fmaf(w.x, x.x, acc[k_]); acc[k_] = fmaf(w.y, x.y, acc[k_]);
                acc[k_] = fmaf(w.z, x.z, acc[k_]); acc[k_] = fmaf(w.w, x.w, acc[k_]);
            }
        }
        const int prow = inj ? LR + warp : row0;
        const float v = k::s26ts::tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * NKC + kc) * PR + prow] = v;
    }
    TRACE(3);
    // 3. hand-off: the last of the NKC chunk CTAs of this row group reduces the group's rows
    __syncthreads();   // (cta-scope: thread 0 now observes every thread's part writes; its release below is cumulative)
    if (t == 0) {
        unsigned prev;
        asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(cnt + rg) : "memory");
        const int last = prev == (unsigned) (NKC - 1);
        if (last) {
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
            atomicExch(cnt + rg, 0u);
        }
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    TRACE(4);
    if (!inj) {
        if (warp < T) {
            const int kk = warp;
            float rsk[HC];
#pragma unroll
            for (int c_ = 0; c_ < HC; ++c_) {
                float ss = 0.0f;
#pragma unroll
                for (int j = 0; j < CPS; ++j) ss += __ldcg(ssg9 + (rg * T + kk) * NKC + c_ * CPS + j);
                rsk[c_] = rsqrtf(ss / (float) N + m.a[kk].eps);
            }
            const int r = rg * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c_ = 0; c_ < HC; ++c_) {
                float pp = 0.0f;
#pragma unroll
                for (int j = 0; j < CPS; ++j) pp += __ldcg(part + ((size_t) kk * NKC + c_ * CPS + j) * PR + r);
                sum = fmaf(rsk[c_], pp, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q_g[kk * LR + r] = (int8_t) qv;
            if (lane == 0) lo_d_g[kk * NB_UP + rg] = dx;
            if (rg == 0 && lane == 0) {
#pragma unroll
                for (int c_ = 0; c_ < HC; ++c_) m.a[kk].rs[c_] = rsk[c_];
            }
        }
    } else if (t < T * HC) {
        const int ik = t / HC, ir = t - ik * HC;
        float sum = 0.0f;
#pragma unroll
        for (int c_ = 0; c_ < HC; ++c_) {
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) ss += __ldcg(ssg9 + (rg * T + ik) * NKC + c_ * CPS + j);
            const float rsc = rsqrtf(ss / (float) N + m.a[ik].eps);
            float pp = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) pp += __ldcg(part + ((size_t) ik * NKC + c_ * CPS + j) * PR + LR + ir);
            sum = fmaf(rsc, pp, sum);
        }
        m.a[ik].inject_out[ir] = sum;
    }
    TRACE(5);
}

template <int T>
__global__ void __launch_bounds__(THREADS) up_v3(GrM m, const int8_t* __restrict__ lo_q_g, const float* __restrict__ lo_d_g) {
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;
    constexpr int STREAM_U4 = STREAM_BYTES / 16;
    __shared__ alignas(16) int8_t lo_q[8][LR];
    __shared__ float lo_d[8][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float g_out[T][HC][UP8_COLS];
    __shared__ float p_acc[4][HC][8][UP8_COLS];
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;
    const int cta_id = blockIdx.x;
    TRACE(0);
    // small loads first
    uint4 lq = make_uint4(0, 0, 0, 0);
    float ld = 0.0f, rsl = 0.0f;
    const bool lq_t = t < T * (LR / 16), ld_t = t >= 64 && t < 64 + T * NB_UP, rs_t = t >= 128 && t < 128 + T * HC;
    if (lq_t) lq = __ldcg(reinterpret_cast<const uint4*>(lo_q_g) + t);
    if (ld_t) ld = __ldcg(lo_d_g + (t - 64));
    if (rs_t) rsl = __ldcg(m.a[(t - 128) / HC].rs + ((t - 128) % HC));
    float rv = 0.0f, wn = 0.0f;
    int ep_tk = 0, ep_sc = 0, ep_dd = 0;
    const bool ep = t < T * HC * UP8_COLS;
    if (ep) {
        ep_tk = t >> 5; ep_sc = (t >> 3) & 3; ep_dd = t & 7;
        const int r_idx = ep_sc * N + d0 + ep_dd;
        const k::FusedGrArgs& a = m.a[ep_tk];
        rv = a.R[r_idx];
        wn = a.w_norm[r_idx];
        const float ig = a.apply ? a.inj_prev[ep_sc] : 0.0f;
        const float bov = a.apply ? a.bo_prev[d0 + ep_dd] : 0.0f;
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(ig / (float) HC);
            rv = fmaf(bov, gw, rv);
            a.R_out[r_idx] = rv;
        }
    }
    {
        const int lc = warp & 3, lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) cp_async16(&s_w[lc][u], src4 + u);
        cp_async_commit();
    }
    TRACE(1);
    if (lq_t) *reinterpret_cast<uint4*>(&lo_q[t / (LR / 16)][(t % (LR / 16)) * 16]) = lq;
    if (ld_t) lo_d[(t - 64) / NB_UP][(t - 64) % NB_UP] = ld;
    if (rs_t) rsS[(t - 128) / HC][(t - 128) % HC] = rsl;
    TRACE(2);
    cp_async_wait_all();
    __syncthreads();
    TRACE(3);

    const int pair = warp & 1, kh = warp >> 1, c0 = pair * 2, c1 = c0 + 1;
    const int g = lane >> 2, tig = lane & 3, t0 = 2 * tig, t1 = t0 + 1;
    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b_start = (kh * NB_UP) / 4, b_end = ((kh + 1) * NB_UP) / 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(ld16s(blk0));
        const float dw1 = q8_half(ld16s(blk1));
        const uint32_t a0 = ld16s(blk0 + 2 + tig * 4) | (ld16s(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = ld16s(blk0 + 18 + tig * 4) | (ld16s(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = ld16s(blk1 + 2 + tig * 4) | (ld16s(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = ld16s(blk1 + 18 + tig * 4) | (ld16s(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        mma_s8(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();
    TRACE(4);
    if (ep) {
        const float dot = (p_acc[0][ep_sc][ep_tk][ep_dd] + p_acc[1][ep_sc][ep_tk][ep_dd]) +
                          (p_acc[2][ep_sc][ep_tk][ep_dd] + p_acc[3][ep_sc][ep_tk][ep_dd]);
        g_out[ep_tk][ep_sc][ep_dd] = (rv * wn * rsS[ep_tk][ep_sc]) * sigmoidf_(dot);
    }
    __syncthreads();
    if (t < T * UP8_COLS) {
        const int kk = t >> 3, col = t & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[kk][sc][col];
        m.a[kk].mixed[d0 + col] = sum / (float) HC;
    }
    TRACE(5);
}

// ---- v4: the whole read in ONE launch of one CTA per multiprocessor (1024 threads): down units (72 CTAs), last-CTA reduction per row group (as v3), then a
// spin on the counter of published row groups, then the up units (4 per CTA, a warp group of 8 warps each).  Every CTA issues its down weights AND its up
// weights as cp.async at the start, so the up projection's 2.2 MB streams while the down projection computes.  Needs all CTAs resident (grid <= SM count,
// 1 CTA / SM): the down units are the CTAs 0..71, the spinning CTAs wait only on them.
template <int T>
__global__ void __launch_bounds__(1024, 1) hc_fused(GrM m, float* __restrict__ part, float* __restrict__ ssg9, unsigned* __restrict__ cnt,
                                                    int8_t* __restrict__ lo_q_g, float* __restrict__ lo_d_g) {
    constexpr int P = k::s26ts::pow2_ceil(T);
    constexpr int US = UP8_COLS * NB_UP * Q8B;   // 2176 B: one (up unit, stream)
    constexpr int U4 = US / 16;
    constexpr int NDN = (RG_ + 1) * NKC;         // 72 down units
    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* const wq = sm;
    float* const xs = reinterpret_cast<float*>(sm + 32 * ROWSEG);
    uint8_t* const upw = sm + 32 * ROWSEG + T * KC * 4;
    int8_t* const lo_q = reinterpret_cast<int8_t*>(upw + 4 * 4 * US);
    float* const lo_d = reinterpret_cast<float*>(lo_q + 8 * LR);
    float* const rsS = lo_d + 8 * NB_UP;
    __shared__ float red[8][T];
    __shared__ int s_last;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int cta_id = blockIdx.x;
    const int G = gridDim.x;
    TRACE(0);
    const bool has_dn = blockIdx.x < NDN;
    const int rg = blockIdx.x % (RG_ + 1), kc = blockIdx.x / (RG_ + 1), c = kc / CPS;
    const bool inj = rg == RG_;
    const bool has_row = has_dn && (inj ? warp < HC : true);
    const int row0 = inj ? warp : rg * 32 + warp;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = k::s26ts::tsum_token<P>(lane);
    const bool owner = lane == k::s26ts::tsum_lane<P>(tk) && tk < T;
    // this thread's up unit (warp group g)
    const int g = warp >> 3, tg = t & 255, wg = warp & 7;
    const int u_unit = blockIdx.x + G * g;
    const bool has_up = u_unit < UP8_BLOCKS;
    const int d0 = u_unit * UP8_COLS;
    // 1. loads: staging, the up epilogue operands
    float4 rr[T], bb[T], gn[T];
    float igv[T];
    const bool stager = has_dn && t < KC / 4;
    if (stager) {
        const int col = kc * KC + 4 * t;
#pragma unroll
        for (int k_ = 0; k_ < T; ++k_) {
            const k::FusedGrArgs& a = m.a[k_];
            igv[k_] = a.apply ? a.inj_prev[c] : 0.0f;
            rr[k_] = *reinterpret_cast<const float4*>(a.R + col);
            gn[k_] = *reinterpret_cast<const float4*>(a.w_norm + col);
            bb[k_] = a.apply ? *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    float rv = 0.0f, wn = 0.0f;
    int ep_tk = 0, ep_sc = 0, ep_dd = 0, ep_ridx = 0;
    const bool ep = has_up && tg < T * HC * UP8_COLS;
    if (ep) {
        ep_tk = tg >> 5; ep_sc = (tg >> 3) & 3; ep_dd = tg & 7;
        ep_ridx = ep_sc * N + d0 + ep_dd;
        const k::FusedGrArgs& a = m.a[ep_tk];
        rv = a.R[ep_ridx];
        wn = a.w_norm[ep_ridx];
        const float ig = a.apply ? a.inj_prev[ep_sc] : 0.0f;
        const float bov = a.apply ? a.bo_prev[d0 + ep_dd] : 0.0f;
        if (a.apply) rv = fmaf(bov, 2.0f * sigmoidf_(ig / (float) HC), rv);
    }

    // the up weights are issued once this thread's down weights have landed (issued together, DRAM interleaves the two and the down rows wait for both)
    auto issue_up = [&]() {
        if (has_up) {
            for (int idx = tg; idx < 4 * U4; idx += 256) {
                const int st = idx / U4, off = idx - st * U4;
                cp_async16(upw + (size_t) (g * 4 + st) * US + off * 16,
                           m.a[0].q8_up + (size_t) (st * N + d0) * NB_UP * Q8B + off * 16);
            }
        }
        cp_async_commit();
    };
    // 2. weights
    if (has_row) {
        if (!inj) {
            const uint8_t* src = m.a[0].q8_down + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * ROWSEG;
            for (int j = lane; j < ROWSEG / 16; j += 32) cp_async16(wq + (size_t) warp * ROWSEG + j * 16, src + j * 16);
        } else {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(m.a[0].w_inject) + (size_t) warp * D * 2 + (size_t) kc * KC * 2;
            for (int j = lane; j < KC * 2 / 16; j += 32) cp_async16(wq + (size_t) warp * (KC * 2) + j * 16, src + j * 16);
        }
    }
    cp_async_commit();
    TRACE(7);
    TRACE(7);
    // 3. staging math
    float ssp[P];
#pragma unroll
    for (int k_ = 0; k_ < P; ++k_) ssp[k_] = 0.0f;
    if (stager) {
#pragma unroll
        for (int k_ = 0; k_ < T; ++k_) {
            float4 r = rr[k_];
            if (m.a[k_].apply) {
                const float gw = 2.0f * sigmoidf_(igv[k_] / (float) HC);
                const float4 b = bb[k_];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 gg = gn[k_];
            ssp[k_] += sumsq4<T>(r);
            *reinterpret_cast<float4*>(&xs[k_ * KC + 4 * t]) = make_float4(r.x * gg.x, r.y * gg.y, r.z * gg.z, r.w * gg.w);
        }
        const float v = k::s26ts::tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    TRACE(1);
    __syncthreads();
    if (has_dn && t < T) {
        float sq = 0.0f;
        for (int w = 0; w < 8; ++w) sq += red[w][t];
        ssg9[(rg * T + t) * NKC + kc] = sq;
    }
    // 4. down rows
    if (!has_row) issue_up();
    if (has_row) {
        cp_async_wait_n<0>();
        __syncwarp();
        issue_up();
        float acc[P];
#pragma unroll
        for (int k_ = 0; k_ < P; ++k_) acc[k_] = 0.0f;
        const uint8_t* rowp = wq + (size_t) warp * (inj ? KC * 2 : ROWSEG);
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj) {
                const uint2 b = *reinterpret_cast<const uint2*>(rowp + v * 2);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                const uint8_t* blk = rowp + (4 * s + bl) * Q8B;
                w = q8_four_fast(ld16s(blk + 2 + 4 * sub) | ld16s(blk + 4 + 4 * sub) << 16, q8_half(ld16s(blk)));
            }
#pragma unroll
            for (int k_ = 0; k_ < T; ++k_) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k_ * KC + v]);
                acc[k_] = fmaf(w.x, x.x, acc[k_]); acc[k_] = fmaf(w.y, x.y, acc[k_]);
                acc[k_] = fmaf(w.z, x.z, acc[k_]); acc[k_] = fmaf(w.w, x.w, acc[k_]);
            }
        }
        const int prow = inj ? LR + warp : row0;
        const float v = k::s26ts::tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * NKC + kc) * PR + prow] = v;
    }
    TRACE(2);
    // 5. hand-off per row group
    if (has_dn) {
        __syncthreads();
        if (t == 0) {
            unsigned prev;
            asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(cnt + rg) : "memory");
            const int last = prev == (unsigned) (NKC - 1);
            if (last) {
                asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
                atomicExch(cnt + rg, 0u);
            }
            s_last = last;
        }
        __syncthreads();
        if (s_last) {
            if (!inj) {
                if (warp < T) {
                    const int kk = warp;
                    float rsk[HC];
#pragma unroll
                    for (int c_ = 0; c_ < HC; ++c_) {
                        float ss = 0.0f;
#pragma unroll
                        for (int j = 0; j < CPS; ++j) ss += __ldcg(ssg9 + (rg * T + kk) * NKC + c_ * CPS + j);
                        rsk[c_] = rsqrtf(ss / (float) N + m.a[kk].eps);
                    }
                    const int r = rg * 32 + lane;
                    float sum = 0.0f;
#pragma unroll
                    for (int c_ = 0; c_ < HC; ++c_) {
                        float pp = 0.0f;
#pragma unroll
                        for (int j = 0; j < CPS; ++j) pp += __ldcg(part + ((size_t) kk * NKC + c_ * CPS + j) * PR + r);
                        sum = fmaf(rsk[c_], pp, sum);
                    }
                    const float x = sum / (float) HC;
                    const float xv = x / (1.0f + __expf(-x));
                    float amax = fabsf(xv);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const float dx = amax * (1.0f / 127.0f);
                    const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
                    int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
                    qv = max(-127, min(127, qv));
                    lo_q_g[kk * LR + r] = (int8_t) qv;
                    if (lane == 0) lo_d_g[kk * NB_UP + rg] = dx;
                    if (rg == 0 && lane == 0) {
#pragma unroll
                        for (int c_ = 0; c_ < HC; ++c_) m.a[kk].rs[c_] = rsk[c_];
                    }
                }
            } else if (t < T * HC) {
                const int ik = t / HC, ir = t - ik * HC;
                float sum = 0.0f;
#pragma unroll
                for (int c_ = 0; c_ < HC; ++c_) {
                    float ss = 0.0f;
#pragma unroll
                    for (int j = 0; j < CPS; ++j) ss += __ldcg(ssg9 + (rg * T + ik) * NKC + c_ * CPS + j);
                    const float rsc = rsqrtf(ss / (float) N + m.a[ik].eps);
                    float pp = 0.0f;
#pragma unroll
                    for (int j = 0; j < CPS; ++j) pp += __ldcg(part + ((size_t) ik * NKC + c_ * CPS + j) * PR + LR + ir);
                    sum = fmaf(rsc, pp, sum);
                }
                m.a[ik].inject_out[ir] = sum;
            }
            __syncthreads();
            if (t == 0) {
                unsigned dummy;
                asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;\n" : "=r"(dummy) : "l"(cnt + 16) : "memory");
            }
        }
    }
    TRACE(3);
    // 6. wait for the 9 row groups' lo
    if (t == 0) {
        unsigned v;
        for (unsigned spins = 0;; ++spins) {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 16) : "memory");
            if (v >= (unsigned) (RG_ + 1)) break;
            __nanosleep(20);
            if (spins == 20000000u) __trap();   // ~0.4 s: a down CTA is not resident
        }
    }
    __syncthreads();
    TRACE(4);
    // 7. up units
    {
        const bool lq_t = t < T * (LR / 16), ld_t = t >= 64 && t < 64 + T * NB_UP, rs_t = t >= 128 && t < 128 + T * HC;
        if (lq_t) *reinterpret_cast<uint4*>(&lo_q[t / (LR / 16) * LR + (t % (LR / 16)) * 16]) = __ldcg(reinterpret_cast<const uint4*>(lo_q_g) + t);
        if (ld_t) lo_d[(t - 64) / NB_UP * NB_UP + (t - 64) % NB_UP] = __ldcg(lo_d_g + (t - 64));
        if (rs_t) rsS[t - 128] = __ldcg(m.a[(t - 128) / HC].rs + ((t - 128) % HC));
    }
    if (ep && m.a[ep_tk].apply) m.a[ep_tk].R_out[ep_ridx] = rv;
    cp_async_wait_n<0>();
    __syncthreads();
    float* const p_acc = reinterpret_cast<float*>(wq) + g * (4 * HC * 8 * UP8_COLS);   // [4][HC][8][8] a group (aliases the down tile)
    float* const g_out = reinterpret_cast<float*>(wq) + 4 * (4 * HC * 8 * UP8_COLS) + g * (T * HC * UP8_COLS);
    if (has_up) {
        const int pair = wg & 1, kh = wg >> 1, c0 = pair * 2, c1 = c0 + 1;
        const int gq = lane >> 2, tig = lane & 3, t0 = 2 * tig, t1 = t0 + 1;
        const uint8_t* w0 = upw + (size_t) (g * 4 + c0) * US + (size_t) gq * NB_UP * Q8B;
        const uint8_t* w1 = upw + (size_t) (g * 4 + c1) * US + (size_t) gq * NB_UP * Q8B;
        const int b_start = (kh * NB_UP) / 4, b_end = ((kh + 1) * NB_UP) / 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blk0 = w0 + b * Q8B;
            const uint8_t* blk1 = w1 + b * Q8B;
            const float dw0 = q8_half(ld16s(blk0));
            const float dw1 = q8_half(ld16s(blk1));
            const uint32_t a0 = ld16s(blk0 + 2 + tig * 4) | (ld16s(blk0 + 4 + tig * 4) << 16);
            const uint32_t a2 = ld16s(blk0 + 18 + tig * 4) | (ld16s(blk0 + 20 + tig * 4) << 16);
            const uint32_t a1 = ld16s(blk1 + 2 + tig * 4) | (ld16s(blk1 + 4 + tig * 4) << 16);
            const uint32_t a3 = ld16s(blk1 + 18 + tig * 4) | (ld16s(blk1 + 20 + tig * 4) << 16);
            const uint32_t b0 = (gq < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[gq * LR + b * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (gq < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[gq * LR + b * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8(d, a0, a1, a2, a3, b0, b1);
            if (t0 < T) {
                const float dx0 = lo_d[t0 * NB_UP + b];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < T) {
                const float dx1 = lo_d[t1 * NB_UP + b];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        // p_acc[kh][c][tok][col]
        if (t0 < T) { p_acc[((kh * HC + c0) * 8 + t0) * UP8_COLS + gq] = acc[0]; p_acc[((kh * HC + c1) * 8 + t0) * UP8_COLS + gq] = acc[2]; }
        if (t1 < T) { p_acc[((kh * HC + c0) * 8 + t1) * UP8_COLS + gq] = acc[1]; p_acc[((kh * HC + c1) * 8 + t1) * UP8_COLS + gq] = acc[3]; }
    }
    __syncthreads();
    TRACE(5);
    if (ep) {
        const int o = (ep_tk) * UP8_COLS + ep_dd;
        auto PA = [&](int kh, int sc) { return p_acc[((kh * HC + sc) * 8 + ep_tk) * UP8_COLS + ep_dd]; };
        const float dot = (PA(0, ep_sc) + PA(1, ep_sc)) + (PA(2, ep_sc) + PA(3, ep_sc));
        (void) o;
        g_out[(ep_tk * HC + ep_sc) * UP8_COLS + ep_dd] = (rv * wn * rsS[ep_tk * HC + ep_sc]) * sigmoidf_(dot);
    }
    __syncthreads();
    if (has_up && tg < T * UP8_COLS) {
        const int kk = tg >> 3, col = tg & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[(kk * HC + sc) * UP8_COLS + col];
        m.a[kk].mixed[d0 + col] = sum / (float) HC;
    }
    // 8. reset the counters for the next launch (the last CTA out)
    if (t == 0) {
        const unsigned prev = atomicAdd(cnt + 17, 1u);
        if (prev == (unsigned) (G - 1)) {
            atomicExch(cnt + 16, 0u);
            atomicExch(cnt + 17, 0u);
        }
    }
    TRACE(6);
}

// v5: v4 without the last-CTA hand-off: every CTA reduces `part` itself after a counter shows the 72 down CTAs done
template <int T>
__global__ void __launch_bounds__(1024, 1) hc_fused5(GrM m, float* __restrict__ part, float* __restrict__ ssg9, unsigned* __restrict__ cnt,
                                                    int8_t* __restrict__ lo_q_g, float* __restrict__ lo_d_g) {
    constexpr int P = k::s26ts::pow2_ceil(T);
    constexpr int US = UP8_COLS * NB_UP * Q8B;   // 2176 B: one (up unit, stream)
    constexpr int U4 = US / 16;
    constexpr int NDN = (RG_ + 1) * NKC;         // 72 down units
    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* const wq = sm;
    float* const xs = reinterpret_cast<float*>(sm + 32 * ROWSEG);
    uint8_t* const upw = sm + 32 * ROWSEG + T * KC * 4;
    int8_t* const lo_q = reinterpret_cast<int8_t*>(upw + 4 * 4 * US);
    float* const lo_d = reinterpret_cast<float*>(lo_q + 8 * LR);
    float* const rsS = lo_d + 8 * NB_UP;
    __shared__ float red[8][T];
    __shared__ int s_last;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int cta_id = blockIdx.x;
    const int G = gridDim.x;
    TRACE(0);
    const bool has_dn = blockIdx.x < NDN;
    const int rg = blockIdx.x % (RG_ + 1), kc = blockIdx.x / (RG_ + 1), c = kc / CPS;
    const bool inj = rg == RG_;
    const bool has_row = has_dn && (inj ? warp < HC : true);
    const int row0 = inj ? warp : rg * 32 + warp;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = k::s26ts::tsum_token<P>(lane);
    const bool owner = lane == k::s26ts::tsum_lane<P>(tk) && tk < T;
    // this thread's up unit (warp group g)
    const int g = warp >> 3, tg = t & 255, wg = warp & 7;
    const int u_unit = blockIdx.x + G * g;
    const bool has_up = u_unit < UP8_BLOCKS;
    const int d0 = u_unit * UP8_COLS;
    // 1. loads: staging, the up epilogue operands
    float4 rr[T], bb[T], gn[T];
    float igv[T];
    const bool stager = has_dn && t < KC / 4;
    if (stager) {
        const int col = kc * KC + 4 * t;
#pragma unroll
        for (int k_ = 0; k_ < T; ++k_) {
            const k::FusedGrArgs& a = m.a[k_];
            igv[k_] = a.apply ? a.inj_prev[c] : 0.0f;
            rr[k_] = *reinterpret_cast<const float4*>(a.R + col);
            gn[k_] = *reinterpret_cast<const float4*>(a.w_norm + col);
            bb[k_] = a.apply ? *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    float rv = 0.0f, wn = 0.0f;
    int ep_tk = 0, ep_sc = 0, ep_dd = 0, ep_ridx = 0;
    const bool ep = has_up && tg < T * HC * UP8_COLS;
    if (ep) {
        ep_tk = tg >> 5; ep_sc = (tg >> 3) & 3; ep_dd = tg & 7;
        ep_ridx = ep_sc * N + d0 + ep_dd;
        const k::FusedGrArgs& a = m.a[ep_tk];
        rv = a.R[ep_ridx];
        wn = a.w_norm[ep_ridx];
        const float ig = a.apply ? a.inj_prev[ep_sc] : 0.0f;
        const float bov = a.apply ? a.bo_prev[d0 + ep_dd] : 0.0f;
        if (a.apply) rv = fmaf(bov, 2.0f * sigmoidf_(ig / (float) HC), rv);
    }

    // the up weights are issued once this thread's down weights have landed (issued together, DRAM interleaves the two and the down rows wait for both)
    auto issue_up = [&]() {
        if (has_up) {
            for (int idx = tg; idx < 4 * U4; idx += 256) {
                const int st = idx / U4, off = idx - st * U4;
                cp_async16(upw + (size_t) (g * 4 + st) * US + off * 16,
                           m.a[0].q8_up + (size_t) (st * N + d0) * NB_UP * Q8B + off * 16);
            }
        }
        cp_async_commit();
    };
    // 2. weights
    if (has_row) {
        if (!inj) {
            const uint8_t* src = m.a[0].q8_down + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * ROWSEG;
            for (int j = lane; j < ROWSEG / 16; j += 32) cp_async16(wq + (size_t) warp * ROWSEG + j * 16, src + j * 16);
        } else {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(m.a[0].w_inject) + (size_t) warp * D * 2 + (size_t) kc * KC * 2;
            for (int j = lane; j < KC * 2 / 16; j += 32) cp_async16(wq + (size_t) warp * (KC * 2) + j * 16, src + j * 16);
        }
    }
    cp_async_commit();
    TRACE(7);
    TRACE(7);
    // 3. staging math
    float ssp[P];
#pragma unroll
    for (int k_ = 0; k_ < P; ++k_) ssp[k_] = 0.0f;
    if (stager) {
#pragma unroll
        for (int k_ = 0; k_ < T; ++k_) {
            float4 r = rr[k_];
            if (m.a[k_].apply) {
                const float gw = 2.0f * sigmoidf_(igv[k_] / (float) HC);
                const float4 b = bb[k_];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 gg = gn[k_];
            ssp[k_] += sumsq4<T>(r);
            *reinterpret_cast<float4*>(&xs[k_ * KC + 4 * t]) = make_float4(r.x * gg.x, r.y * gg.y, r.z * gg.z, r.w * gg.w);
        }
        const float v = k::s26ts::tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    TRACE(1);
    __syncthreads();
    if (has_dn && t < T) {
        float sq = 0.0f;
        for (int w = 0; w < 8; ++w) sq += red[w][t];
        ssg9[(rg * T + t) * NKC + kc] = sq;
    }
    // 4. down rows
    if (!has_row) issue_up();
    if (has_row) {
        cp_async_wait_n<0>();
        __syncwarp();
        issue_up();
        float acc[P];
#pragma unroll
        for (int k_ = 0; k_ < P; ++k_) acc[k_] = 0.0f;
        const uint8_t* rowp = wq + (size_t) warp * (inj ? KC * 2 : ROWSEG);
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj) {
                const uint2 b = *reinterpret_cast<const uint2*>(rowp + v * 2);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                const uint8_t* blk = rowp + (4 * s + bl) * Q8B;
                w = q8_four_fast(ld16s(blk + 2 + 4 * sub) | ld16s(blk + 4 + 4 * sub) << 16, q8_half(ld16s(blk)));
            }
#pragma unroll
            for (int k_ = 0; k_ < T; ++k_) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k_ * KC + v]);
                acc[k_] = fmaf(w.x, x.x, acc[k_]); acc[k_] = fmaf(w.y, x.y, acc[k_]);
                acc[k_] = fmaf(w.z, x.z, acc[k_]); acc[k_] = fmaf(w.w, x.w, acc[k_]);
            }
        }
        const int prow = inj ? LR + warp : row0;
        const float v = k::s26ts::tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * NKC + kc) * PR + prow] = v;
    }
    TRACE(2);
    // 5. publish: this CTA's part / ssg are written
    if (has_dn) {
        __syncthreads();
        if (t == 0) {
            unsigned dummy;
            asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;\n" : "=r"(dummy) : "l"(cnt + 16) : "memory");
        }
    }
    // 6. wait for the 72 down CTAs
    if (t == 0) {
        unsigned v;
        for (unsigned spins = 0;; ++spins) {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 16) : "memory");
            if (v >= (unsigned) NDN) break;
            __nanosleep(20);
            if (spins == 20000000u) __trap();   // ~0.4 s: a down CTA is not resident
        }
    }
    __syncthreads();
    TRACE(4);
    // 7. every CTA reduces the 16 KB of partial sums itself (a warp a (token, 32-row group)): rs, lo = SiLU(...) quantized per 32 rows -> shared memory
    if (warp < T * NB_UP) {
        const int kk = warp / NB_UP, bq = warp - kk * NB_UP;
        float rsk[HC];
#pragma unroll
        for (int c_ = 0; c_ < HC; ++c_) {
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) ss += __ldcg(ssg9 + (0 * T + kk) * NKC + c_ * CPS + j);
            rsk[c_] = rsqrtf(ss / (float) N + m.a[kk].eps);
        }
        const int r = bq * 32 + lane;
        float pv2[HC][CPS];
#pragma unroll
        for (int c_ = 0; c_ < HC; ++c_)
#pragma unroll
            for (int j = 0; j < CPS; ++j) pv2[c_][j] = __ldcg(part + ((size_t) kk * NKC + c_ * CPS + j) * PR + r);
        float sum = 0.0f;
#pragma unroll
        for (int c_ = 0; c_ < HC; ++c_) {
            float pp = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) pp += pv2[c_][j];
            sum = fmaf(rsk[c_], pp, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        lo_q[kk * LR + r] = (int8_t) qv;
        if (lane == 0) lo_d[kk * NB_UP + bq] = dx;
        if (bq == 0 && lane < HC) {
            float rl = rsk[0];
#pragma unroll
            for (int c_ = 1; c_ < HC; ++c_) rl = lane == c_ ? rsk[c_] : rl;
            rsS[kk * HC + lane] = rl;
            if (blockIdx.x == 0) m.a[kk].rs[lane] = rl;
        }
        if (blockIdx.x == 0 && bq == 1 && lane < HC) {   // the inject rows (lane = stream-row ir): inject_out[kk][ir]
            const int ir = lane;
            float s2 = 0.0f;
#pragma unroll
            for (int c_ = 0; c_ < HC; ++c_) {
                float pp = 0.0f;
#pragma unroll
                for (int j = 0; j < CPS; ++j) pp += __ldcg(part + ((size_t) kk * NKC + c_ * CPS + j) * PR + LR + ir);
                s2 = fmaf(rsk[c_], pp, s2);
            }
            m.a[kk].inject_out[ir] = s2;
        }
    }
    if (ep && m.a[ep_tk].apply) m.a[ep_tk].R_out[ep_ridx] = rv;
    TRACE(3);
    cp_async_wait_n<0>();
    TRACE(1);
    __syncthreads();
    TRACE(2);
    float* const p_acc = reinterpret_cast<float*>(wq) + g * (4 * HC * 8 * UP8_COLS);   // [4][HC][8][8] a group (aliases the down tile)
    float* const g_out = reinterpret_cast<float*>(wq) + 4 * (4 * HC * 8 * UP8_COLS) + g * (T * HC * UP8_COLS);
    if (has_up) {
        const int pair = wg & 1, kh = wg >> 1, c0 = pair * 2, c1 = c0 + 1;
        const int gq = lane >> 2, tig = lane & 3, t0 = 2 * tig, t1 = t0 + 1;
        const uint8_t* w0 = upw + (size_t) (g * 4 + c0) * US + (size_t) gq * NB_UP * Q8B;
        const uint8_t* w1 = upw + (size_t) (g * 4 + c1) * US + (size_t) gq * NB_UP * Q8B;
        const int b_start = (kh * NB_UP) / 4, b_end = ((kh + 1) * NB_UP) / 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blk0 = w0 + b * Q8B;
            const uint8_t* blk1 = w1 + b * Q8B;
            const float dw0 = q8_half(ld16s(blk0));
            const float dw1 = q8_half(ld16s(blk1));
            const uint32_t a0 = ld16s(blk0 + 2 + tig * 4) | (ld16s(blk0 + 4 + tig * 4) << 16);
            const uint32_t a2 = ld16s(blk0 + 18 + tig * 4) | (ld16s(blk0 + 20 + tig * 4) << 16);
            const uint32_t a1 = ld16s(blk1 + 2 + tig * 4) | (ld16s(blk1 + 4 + tig * 4) << 16);
            const uint32_t a3 = ld16s(blk1 + 18 + tig * 4) | (ld16s(blk1 + 20 + tig * 4) << 16);
            const uint32_t b0 = (gq < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[gq * LR + b * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (gq < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[gq * LR + b * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8(d, a0, a1, a2, a3, b0, b1);
            if (t0 < T) {
                const float dx0 = lo_d[t0 * NB_UP + b];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < T) {
                const float dx1 = lo_d[t1 * NB_UP + b];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        // p_acc[kh][c][tok][col]
        if (t0 < T) { p_acc[((kh * HC + c0) * 8 + t0) * UP8_COLS + gq] = acc[0]; p_acc[((kh * HC + c1) * 8 + t0) * UP8_COLS + gq] = acc[2]; }
        if (t1 < T) { p_acc[((kh * HC + c0) * 8 + t1) * UP8_COLS + gq] = acc[1]; p_acc[((kh * HC + c1) * 8 + t1) * UP8_COLS + gq] = acc[3]; }
    }
    __syncthreads();
    TRACE(5);
    if (ep) {
        const int o = (ep_tk) * UP8_COLS + ep_dd;
        auto PA = [&](int kh, int sc) { return p_acc[((kh * HC + sc) * 8 + ep_tk) * UP8_COLS + ep_dd]; };
        const float dot = (PA(0, ep_sc) + PA(1, ep_sc)) + (PA(2, ep_sc) + PA(3, ep_sc));
        (void) o;
        g_out[(ep_tk * HC + ep_sc) * UP8_COLS + ep_dd] = (rv * wn * rsS[ep_tk * HC + ep_sc]) * sigmoidf_(dot);
    }
    __syncthreads();
    if (has_up && tg < T * UP8_COLS) {
        const int kk = tg >> 3, col = tg & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[(kk * HC + sc) * UP8_COLS + col];
        m.a[kk].mixed[d0 + col] = sum / (float) HC;
    }
    // 8. reset the counters for the next launch (the last CTA out)
    if (t == 0) {
        const unsigned prev = atomicAdd(cnt + 17, 1u);
        if (prev == (unsigned) (G - 1)) {
            atomicExch(cnt + 16, 0u);
            atomicExch(cnt + 17, 0u);
        }
    }
    TRACE(6);
}

// v6: v5 with the up weights prefetched to L2 (not cp.async'd) while the down projection runs, and cp.async'd from L2 once the barrier is passed
template <int T>
__global__ void __launch_bounds__(1024, 1) hc_fused6(GrM m, float* __restrict__ part, float* __restrict__ ssg9, unsigned* __restrict__ cnt,
                                                    int8_t* __restrict__ lo_q_g, float* __restrict__ lo_d_g) {
    constexpr int P = k::s26ts::pow2_ceil(T);
    constexpr int US = UP8_COLS * NB_UP * Q8B;   // 2176 B: one (up unit, stream)
    constexpr int U4 = US / 16;
    constexpr int NDN = (RG_ + 1) * NKC;         // 72 down units
    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* const wq = sm;
    float* const xs = reinterpret_cast<float*>(sm + 32 * ROWSEG);
    uint8_t* const upw = sm + 32 * ROWSEG + T * KC * 4;
    int8_t* const lo_q = reinterpret_cast<int8_t*>(upw + 4 * 4 * US);
    float* const lo_d = reinterpret_cast<float*>(lo_q + 8 * LR);
    float* const rsS = lo_d + 8 * NB_UP;
    __shared__ float red[8][T];
    __shared__ int s_last;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int cta_id = blockIdx.x;
    const int G = gridDim.x;
    TRACE(0);
    const bool has_dn = blockIdx.x < NDN;
    const int rg = blockIdx.x % (RG_ + 1), kc = blockIdx.x / (RG_ + 1), c = kc / CPS;
    const bool inj = rg == RG_;
    const bool has_row = has_dn && (inj ? warp < HC : true);
    const int row0 = inj ? warp : rg * 32 + warp;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = k::s26ts::tsum_token<P>(lane);
    const bool owner = lane == k::s26ts::tsum_lane<P>(tk) && tk < T;
    // this thread's up unit (warp group g)
    const int g = warp >> 3, tg = t & 255, wg = warp & 7;
    const int u_unit = blockIdx.x + G * g;
    const bool has_up = u_unit < UP8_BLOCKS;
    const int d0 = u_unit * UP8_COLS;
    // 1. loads: staging, the up epilogue operands
    float4 rr[T], bb[T], gn[T];
    float igv[T];
    const bool stager = has_dn && t < KC / 4;
    if (stager) {
        const int col = kc * KC + 4 * t;
#pragma unroll
        for (int k_ = 0; k_ < T; ++k_) {
            const k::FusedGrArgs& a = m.a[k_];
            igv[k_] = a.apply ? a.inj_prev[c] : 0.0f;
            rr[k_] = *reinterpret_cast<const float4*>(a.R + col);
            gn[k_] = *reinterpret_cast<const float4*>(a.w_norm + col);
            bb[k_] = a.apply ? *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    float rv = 0.0f, wn = 0.0f;
    int ep_tk = 0, ep_sc = 0, ep_dd = 0, ep_ridx = 0;
    const bool ep = has_up && tg < T * HC * UP8_COLS;
    if (ep) {
        ep_tk = tg >> 5; ep_sc = (tg >> 3) & 3; ep_dd = tg & 7;
        ep_ridx = ep_sc * N + d0 + ep_dd;
        const k::FusedGrArgs& a = m.a[ep_tk];
        rv = a.R[ep_ridx];
        wn = a.w_norm[ep_ridx];
        const float ig = a.apply ? a.inj_prev[ep_sc] : 0.0f;
        const float bov = a.apply ? a.bo_prev[d0 + ep_dd] : 0.0f;
        if (a.apply) rv = fmaf(bov, 2.0f * sigmoidf_(ig / (float) HC), rv);
    }

    // the up weights are issued once this thread's down weights have landed (issued together, DRAM interleaves the two and the down rows wait for both)
    // the up weights: first a fire-and-forget L2 prefetch (no L1 miss-queue entries: loads issued after it do not wait behind it) once this thread's
    // down weights have landed, then, after the barrier, the cp.async from L2
    auto issue_up = [&]() {
        if (has_up && tg < 4 * (US / 128)) {
            const int st = tg / (US / 128), ln = tg - st * (US / 128);
            prefetch_l2(m.a[0].q8_up + (size_t) (st * N + d0) * NB_UP * Q8B + (size_t) ln * 128);
        }
    };
    auto fetch_up = [&]() {
        if (has_up) {
            for (int idx = tg; idx < 4 * U4; idx += 256) {
                const int st = idx / U4, off = idx - st * U4;
                cp_async16(upw + (size_t) (g * 4 + st) * US + off * 16,
                           m.a[0].q8_up + (size_t) (st * N + d0) * NB_UP * Q8B + off * 16);
            }
        }
        cp_async_commit();
    };
    // 2. weights
    if (has_row) {
        if (!inj) {
            const uint8_t* src = m.a[0].q8_down + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * ROWSEG;
            for (int j = lane; j < ROWSEG / 16; j += 32) cp_async16(wq + (size_t) warp * ROWSEG + j * 16, src + j * 16);
        } else {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(m.a[0].w_inject) + (size_t) warp * D * 2 + (size_t) kc * KC * 2;
            for (int j = lane; j < KC * 2 / 16; j += 32) cp_async16(wq + (size_t) warp * (KC * 2) + j * 16, src + j * 16);
        }
    }
    cp_async_commit();
    TRACE(7);
    TRACE(7);
    // 3. staging math
    float ssp[P];
#pragma unroll
    for (int k_ = 0; k_ < P; ++k_) ssp[k_] = 0.0f;
    if (stager) {
#pragma unroll
        for (int k_ = 0; k_ < T; ++k_) {
            float4 r = rr[k_];
            if (m.a[k_].apply) {
                const float gw = 2.0f * sigmoidf_(igv[k_] / (float) HC);
                const float4 b = bb[k_];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 gg = gn[k_];
            ssp[k_] += sumsq4<T>(r);
            *reinterpret_cast<float4*>(&xs[k_ * KC + 4 * t]) = make_float4(r.x * gg.x, r.y * gg.y, r.z * gg.z, r.w * gg.w);
        }
        const float v = k::s26ts::tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    TRACE(1);
    __syncthreads();
    if (has_dn && t < T) {
        float sq = 0.0f;
        for (int w = 0; w < 8; ++w) sq += red[w][t];
        ssg9[(rg * T + t) * NKC + kc] = sq;
    }
    // 4. down rows
    if (!has_row) issue_up();
    if (has_row) {
        cp_async_wait_n<0>();
        __syncwarp();
        issue_up();
        float acc[P];
#pragma unroll
        for (int k_ = 0; k_ < P; ++k_) acc[k_] = 0.0f;
        const uint8_t* rowp = wq + (size_t) warp * (inj ? KC * 2 : ROWSEG);
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj) {
                const uint2 b = *reinterpret_cast<const uint2*>(rowp + v * 2);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                const uint8_t* blk = rowp + (4 * s + bl) * Q8B;
                w = q8_four_fast(ld16s(blk + 2 + 4 * sub) | ld16s(blk + 4 + 4 * sub) << 16, q8_half(ld16s(blk)));
            }
#pragma unroll
            for (int k_ = 0; k_ < T; ++k_) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k_ * KC + v]);
                acc[k_] = fmaf(w.x, x.x, acc[k_]); acc[k_] = fmaf(w.y, x.y, acc[k_]);
                acc[k_] = fmaf(w.z, x.z, acc[k_]); acc[k_] = fmaf(w.w, x.w, acc[k_]);
            }
        }
        const int prow = inj ? LR + warp : row0;
        const float v = k::s26ts::tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * NKC + kc) * PR + prow] = v;
    }
    TRACE(2);
    // 5. publish: this CTA's part / ssg are written
    if (has_dn) {
        __syncthreads();
        if (t == 0) {
            unsigned dummy;
            asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;\n" : "=r"(dummy) : "l"(cnt + 16) : "memory");
        }
    }
    // 6. wait for the 72 down CTAs
    if (t == 0) {
        unsigned v;
        for (unsigned spins = 0;; ++spins) {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 16) : "memory");
            if (v >= (unsigned) NDN) break;
            __nanosleep(20);
            if (spins == 20000000u) __trap();   // ~0.4 s: a down CTA is not resident
        }
    }
    __syncthreads();
    TRACE(4);
    // 7. every CTA reduces the 16 KB of partial sums itself (a warp a (token, 32-row group)): rs, lo = SiLU(...) quantized per 32 rows -> shared memory
    if (warp < T * NB_UP) {
        const int kk = warp / NB_UP, bq = warp - kk * NB_UP;
        float rsk[HC];
#pragma unroll
        for (int c_ = 0; c_ < HC; ++c_) {
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) ss += __ldcg(ssg9 + (0 * T + kk) * NKC + c_ * CPS + j);
            rsk[c_] = rsqrtf(ss / (float) N + m.a[kk].eps);
        }
        const int r = bq * 32 + lane;
        float pv2[HC][CPS];
#pragma unroll
        for (int c_ = 0; c_ < HC; ++c_)
#pragma unroll
            for (int j = 0; j < CPS; ++j) pv2[c_][j] = __ldcg(part + ((size_t) kk * NKC + c_ * CPS + j) * PR + r);
        float sum = 0.0f;
#pragma unroll
        for (int c_ = 0; c_ < HC; ++c_) {
            float pp = 0.0f;
#pragma unroll
            for (int j = 0; j < CPS; ++j) pp += pv2[c_][j];
            sum = fmaf(rsk[c_], pp, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        lo_q[kk * LR + r] = (int8_t) qv;
        if (lane == 0) lo_d[kk * NB_UP + bq] = dx;
        if (bq == 0 && lane < HC) {
            float rl = rsk[0];
#pragma unroll
            for (int c_ = 1; c_ < HC; ++c_) rl = lane == c_ ? rsk[c_] : rl;
            rsS[kk * HC + lane] = rl;
            if (blockIdx.x == 0) m.a[kk].rs[lane] = rl;
        }
        if (blockIdx.x == 0 && bq == 1 && lane < HC) {   // the inject rows (lane = stream-row ir): inject_out[kk][ir]
            const int ir = lane;
            float s2 = 0.0f;
#pragma unroll
            for (int c_ = 0; c_ < HC; ++c_) {
                float pp = 0.0f;
#pragma unroll
                for (int j = 0; j < CPS; ++j) pp += __ldcg(part + ((size_t) kk * NKC + c_ * CPS + j) * PR + LR + ir);
                s2 = fmaf(rsk[c_], pp, s2);
            }
            m.a[kk].inject_out[ir] = s2;
        }
    }
    fetch_up();
    if (ep && m.a[ep_tk].apply) m.a[ep_tk].R_out[ep_ridx] = rv;
    TRACE(3);
    cp_async_wait_n<0>();
    TRACE(1);
    __syncthreads();
    TRACE(2);
    float* const p_acc = reinterpret_cast<float*>(wq) + g * (4 * HC * 8 * UP8_COLS);   // [4][HC][8][8] a group (aliases the down tile)
    float* const g_out = reinterpret_cast<float*>(wq) + 4 * (4 * HC * 8 * UP8_COLS) + g * (T * HC * UP8_COLS);
    if (has_up) {
        const int pair = wg & 1, kh = wg >> 1, c0 = pair * 2, c1 = c0 + 1;
        const int gq = lane >> 2, tig = lane & 3, t0 = 2 * tig, t1 = t0 + 1;
        const uint8_t* w0 = upw + (size_t) (g * 4 + c0) * US + (size_t) gq * NB_UP * Q8B;
        const uint8_t* w1 = upw + (size_t) (g * 4 + c1) * US + (size_t) gq * NB_UP * Q8B;
        const int b_start = (kh * NB_UP) / 4, b_end = ((kh + 1) * NB_UP) / 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blk0 = w0 + b * Q8B;
            const uint8_t* blk1 = w1 + b * Q8B;
            const float dw0 = q8_half(ld16s(blk0));
            const float dw1 = q8_half(ld16s(blk1));
            const uint32_t a0 = ld16s(blk0 + 2 + tig * 4) | (ld16s(blk0 + 4 + tig * 4) << 16);
            const uint32_t a2 = ld16s(blk0 + 18 + tig * 4) | (ld16s(blk0 + 20 + tig * 4) << 16);
            const uint32_t a1 = ld16s(blk1 + 2 + tig * 4) | (ld16s(blk1 + 4 + tig * 4) << 16);
            const uint32_t a3 = ld16s(blk1 + 18 + tig * 4) | (ld16s(blk1 + 20 + tig * 4) << 16);
            const uint32_t b0 = (gq < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[gq * LR + b * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (gq < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[gq * LR + b * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8(d, a0, a1, a2, a3, b0, b1);
            if (t0 < T) {
                const float dx0 = lo_d[t0 * NB_UP + b];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < T) {
                const float dx1 = lo_d[t1 * NB_UP + b];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        // p_acc[kh][c][tok][col]
        if (t0 < T) { p_acc[((kh * HC + c0) * 8 + t0) * UP8_COLS + gq] = acc[0]; p_acc[((kh * HC + c1) * 8 + t0) * UP8_COLS + gq] = acc[2]; }
        if (t1 < T) { p_acc[((kh * HC + c0) * 8 + t1) * UP8_COLS + gq] = acc[1]; p_acc[((kh * HC + c1) * 8 + t1) * UP8_COLS + gq] = acc[3]; }
    }
    __syncthreads();
    TRACE(5);
    if (ep) {
        const int o = (ep_tk) * UP8_COLS + ep_dd;
        auto PA = [&](int kh, int sc) { return p_acc[((kh * HC + sc) * 8 + ep_tk) * UP8_COLS + ep_dd]; };
        const float dot = (PA(0, ep_sc) + PA(1, ep_sc)) + (PA(2, ep_sc) + PA(3, ep_sc));
        (void) o;
        g_out[(ep_tk * HC + ep_sc) * UP8_COLS + ep_dd] = (rv * wn * rsS[ep_tk * HC + ep_sc]) * sigmoidf_(dot);
    }
    __syncthreads();
    if (has_up && tg < T * UP8_COLS) {
        const int kk = tg >> 3, col = tg & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[(kk * HC + sc) * UP8_COLS + col];
        m.a[kk].mixed[d0 + col] = sum / (float) HC;
    }
    // 8. reset the counters for the next launch (the last CTA out)
    if (t == 0) {
        const unsigned prev = atomicAdd(cnt + 17, 1u);
        if (prev == (unsigned) (G - 1)) {
            atomicExch(cnt + 16, 0u);
            atomicExch(cnt + 17, 0u);
        }
    }
    TRACE(6);
}

template <int T>
void launch_v4(GrM m, cudaStream_t cs, Ctx& c, unsigned long long* tr) {
    static bool init = false;
    static int sms = 0;
    constexpr size_t US = UP8_COLS * NB_UP * Q8B;
    constexpr size_t dsm = 32 * ROWSEG + (size_t) T * KC * 4 + 4 * 4 * US + 8 * LR + 8 * NB_UP * 4 + 4 * T * HC * 4 + 256;
    static_assert(dsm <= 99 * 1024, "smem");
    if (!init) {
        CK(cudaFuncSetAttribute(hc_fused<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dsm));
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        int occ = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hc_fused<T>, 1024, dsm));
        if (occ < 1 || sms < (RG_ + 1) * NKC) { std::fprintf(stderr, "v4: needs one resident CTA per SM and >= %d SMs (occupancy %d, SMs %d)\n", (RG_ + 1) * NKC, occ, sms); std::exit(1); }
        init = true;
    }
    float* part = c.scratch;
    float* ssg9 = c.extra;
    unsigned* cnt = reinterpret_cast<unsigned*>(c.extra + 1024);
    int8_t* lo_q_g = reinterpret_cast<int8_t*>(c.extra + 2048);
    float* lo_d_g = c.extra + 4096;
    m.trace = tr;
    hc_fused<T><<<sms, 1024, dsm, cs>>>(m, part, ssg9, cnt, lo_q_g, lo_d_g);
}
void read_v4(Ctx& c, int r, cudaStream_t cs) {
    GrM m;
    fill_args(c, r, m.a);
    m.xn = c.scratch;
    m.T = c.T;
    m.abl = 0;
    m.trace = nullptr;
    unsigned long long* tr = c.trace_read == r ? c.trace_buf : nullptr;
    switch (c.T) {
        case 1: launch_v4<1>(m, cs, c, tr); break;
        case 2: launch_v4<2>(m, cs, c, tr); break;
        case 3: launch_v4<3>(m, cs, c, tr); break;
        case 4: launch_v4<4>(m, cs, c, tr); break;
        default: std::fprintf(stderr, "variant supports T 1..4\n"); std::exit(1);
    }
}

template <int T>
void launch_v5(GrM m, cudaStream_t cs, Ctx& c, unsigned long long* tr) {
    static bool init = false;
    static int sms = 0;
    constexpr size_t US = UP8_COLS * NB_UP * Q8B;
    constexpr size_t dsm = 32 * ROWSEG + (size_t) T * KC * 4 + 4 * 4 * US + 8 * LR + 8 * NB_UP * 4 + 4 * T * HC * 4 + 256;
    if (!init) {
        CK(cudaFuncSetAttribute(hc_fused5<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dsm));
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        int occ = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hc_fused5<T>, 1024, dsm));
        if (occ < 1 || sms < (RG_ + 1) * NKC) { std::fprintf(stderr, "v5: needs one resident CTA per SM and >= %d SMs\n", (RG_ + 1) * NKC); std::exit(1); }
        init = true;
    }
    float* part = c.scratch;
    float* ssg9 = c.extra;
    unsigned* cnt = reinterpret_cast<unsigned*>(c.extra + 1024);
    m.trace = tr;
    hc_fused5<T><<<sms, 1024, dsm, cs>>>(m, part, ssg9, cnt, nullptr, nullptr);
}
void read_v5(Ctx& c, int r, cudaStream_t cs) {
    GrM m;
    fill_args(c, r, m.a);
    m.xn = c.scratch;
    m.T = c.T;
    m.abl = 0;
    m.trace = nullptr;
    unsigned long long* tr = c.trace_read == r ? c.trace_buf : nullptr;
    switch (c.T) {
        case 1: launch_v5<1>(m, cs, c, tr); break;
        case 2: launch_v5<2>(m, cs, c, tr); break;
        case 3: launch_v5<3>(m, cs, c, tr); break;
        case 4: launch_v5<4>(m, cs, c, tr); break;
        default: std::fprintf(stderr, "variant supports T 1..4\n"); std::exit(1);
    }
}

template <int T>
void launch_v6(GrM m, cudaStream_t cs, Ctx& c, unsigned long long* tr) {
    static bool init = false;
    static int sms = 0;
    constexpr size_t US = UP8_COLS * NB_UP * Q8B;
    constexpr size_t dsm = 32 * ROWSEG + (size_t) T * KC * 4 + 4 * 4 * US + 8 * LR + 8 * NB_UP * 4 + 4 * T * HC * 4 + 256;
    if (!init) {
        CK(cudaFuncSetAttribute(hc_fused6<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dsm));
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        int occ = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hc_fused6<T>, 1024, dsm));
        if (occ < 1 || sms < (RG_ + 1) * NKC) { std::fprintf(stderr, "v6: needs one resident CTA per SM and >= %d SMs\n", (RG_ + 1) * NKC); std::exit(1); }
        init = true;
    }
    float* part = c.scratch;
    float* ssg9 = c.extra;
    unsigned* cnt = reinterpret_cast<unsigned*>(c.extra + 1024);
    m.trace = tr;
    hc_fused6<T><<<sms, 1024, dsm, cs>>>(m, part, ssg9, cnt, nullptr, nullptr);
}
void read_v6(Ctx& c, int r, cudaStream_t cs) {
    GrM m;
    fill_args(c, r, m.a);
    m.xn = c.scratch;
    m.T = c.T;
    m.abl = 0;
    m.trace = nullptr;
    unsigned long long* tr = c.trace_read == r ? c.trace_buf : nullptr;
    switch (c.T) {
        case 1: launch_v6<1>(m, cs, c, tr); break;
        case 2: launch_v6<2>(m, cs, c, tr); break;
        case 3: launch_v6<3>(m, cs, c, tr); break;
        case 4: launch_v6<4>(m, cs, c, tr); break;
        default: std::fprintf(stderr, "variant supports T 1..4\n"); std::exit(1);
    }
}

template <int T, int PFX>
void launch_v3(GrM m, cudaStream_t cs, Ctx& c, unsigned long long* tr) {
    static bool init = false;
    constexpr size_t dsm = 32 * ROWSEG + (size_t) T * KC * 4;
    if (!init) {
        CK(cudaFuncSetAttribute(down_v3<T, PFX>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dsm));
        init = true;
    }
    float* part = c.scratch;
    float* ssg9 = c.extra;                                   // [9][T][8]
    unsigned* cnt = reinterpret_cast<unsigned*>(c.extra + 1024);   // [16] (zero at start, reset by the last CTA of each row group)
    int8_t* lo_q_g = reinterpret_cast<int8_t*>(c.extra + 2048);   // [T][LR]
    float* lo_d_g = c.extra + 4096;                          // [T][8]
    m.trace = tr;
    down_v3<T, PFX><<<dim3(RG_ + 1, NKC), 1024, dsm, cs>>>(m, part, ssg9, cnt, lo_q_g, lo_d_g);
    m.trace = tr ? tr + 320 * 8 : nullptr;
    up_v3<T><<<UP8_BLOCKS, THREADS, 0, cs>>>(m, lo_q_g, lo_d_g);
}

template <int PFX>
void read_v3_impl(Ctx& c, int r, cudaStream_t cs) {
    GrM m;
    fill_args(c, r, m.a);
    m.xn = c.scratch;
    m.T = c.T;
    m.abl = 0;
    m.trace = nullptr;
    unsigned long long* tr = c.trace_read == r ? c.trace_buf : nullptr;
    switch (c.T) {
        case 1: launch_v3<1, PFX>(m, cs, c, tr); break;
        case 2: launch_v3<2, PFX>(m, cs, c, tr); break;
        case 3: launch_v3<3, PFX>(m, cs, c, tr); break;
        case 4: launch_v3<4, PFX>(m, cs, c, tr); break;
        default: std::fprintf(stderr, "variant supports T 1..4\n"); std::exit(1);
    }
}
void read_v3(Ctx& c, int r, cudaStream_t cs) { read_v3_impl<0>(c, r, cs); }
void read_v3a(Ctx& c, int r, cudaStream_t cs) { read_v3_impl<1>(c, r, cs); }

// ------------------------------------------------------------------------------------------------ variant launchers
template <int T, int PFX, int KV>
void launch_v1(GrM m, cudaStream_t cs, float* part, float* ssg, unsigned long long* tr) {
    static bool init = false;
    constexpr size_t dsm = 32 * ROWSEG + (size_t) T * KC * 4;
    if (!init) {
        CK(cudaFuncSetAttribute(down_v1<T, PFX>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dsm));
        CK(cudaFuncSetAttribute(down_v2<T, PFX>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dsm));
        init = true;
    }
    m.trace = tr;
    if (KV == 2) down_v2<T, PFX><<<dim3(RG_ + 1, NKC), THREADS, dsm, cs>>>(m, part, ssg);
    else down_v1<T, PFX><<<dim3(RG_ + 1, NKC), THREADS, dsm, cs>>>(m, part, ssg);
    m.trace = tr ? tr + 320 * 8 : nullptr;
    up_v1<T><<<UP8_BLOCKS, THREADS, 0, cs>>>(m, part, ssg);
}

template <int PFX, int KV = 1>
void read_v1_impl(Ctx& c, int r, cudaStream_t cs) {
    GrM m;
    fill_args(c, r, m.a);
    m.xn = c.scratch;
    m.T = c.T;
    static const int abl = [] { const char* v = std::getenv("HC_ABL"); return v ? std::atoi(v) : 0; }();
    m.abl = abl;
    m.trace = nullptr;
    float* part = c.scratch;
    float* ssg = c.scratch + (size_t) c.T * NKC * PR;
    unsigned long long* tr = c.trace_read == r ? c.trace_buf : nullptr;
    switch (c.T) {
        case 1: launch_v1<1, PFX, KV>(m, cs, part, ssg, tr); break;
        case 2: launch_v1<2, PFX, KV>(m, cs, part, ssg, tr); break;
        case 3: launch_v1<3, PFX, KV>(m, cs, part, ssg, tr); break;
        case 4: launch_v1<4, PFX, KV>(m, cs, part, ssg, tr); break;
        default: std::fprintf(stderr, "variant supports T 1..4\n"); std::exit(1);
    }
}
void read_v1(Ctx& c, int r, cudaStream_t cs) { read_v1_impl<0>(c, r, cs); }
void read_v1p(Ctx& c, int r, cudaStream_t cs) { read_v1_impl<1>(c, r, cs); }
void read_v1q(Ctx& c, int r, cudaStream_t cs) { read_v1_impl<2>(c, r, cs); }
void read_v2(Ctx& c, int r, cudaStream_t cs) { read_v1_impl<0, 2>(c, r, cs); }
void read_v2a(Ctx& c, int r, cudaStream_t cs) { read_v1_impl<1, 2>(c, r, cs); }
void read_v2b(Ctx& c, int r, cudaStream_t cs) { read_v1_impl<2, 2>(c, r, cs); }


// ---- floors (timing only; outputs meaningless): an empty kernel, and plain streaming reads of the same bytes
__global__ void floor_empty_kernel(unsigned* sink) { if (threadIdx.x == 1023) *sink = 1; }
__global__ void floor_bw_kernel(const uint4* __restrict__ a, size_t na, const uint4* __restrict__ b, size_t nb, unsigned* sink) {
    unsigned acc = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < na; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldcg(a + i);
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (b)
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += (size_t) gridDim.x * blockDim.x) {
            const uint4 v = __ldcg(b + i);
            acc += v.x ^ v.y ^ v.z ^ v.w;
        }
    if (acc == 0x12345678u) *sink = acc;
}
void read_floor_empty(Ctx& c, int r, cudaStream_t cs) {
    floor_empty_kernel<<<72, 256, 0, cs>>>((unsigned*) c.extra);
    floor_empty_kernel<<<256, 256, 0, cs>>>((unsigned*) c.extra);
}
void read_floor_bw1(Ctx& c, int r, cudaStream_t cs) {   // one launch, both projections, 4 CTAs a multiprocessor
    const HalfW& w = c.w[r >> 1][r & 1];
    const size_t nb = (size_t) LR * D / 32 * Q8B / 16;
    floor_bw_kernel<<<328, 256, 0, cs>>>((const uint4*) w.down, nb, (const uint4*) w.up, nb, (unsigned*) c.extra);
}
void read_floor_bw2(Ctx& c, int r, cudaStream_t cs) {   // two dependent launches, one projection each
    const HalfW& w = c.w[r >> 1][r & 1];
    const size_t nb = (size_t) LR * D / 32 * Q8B / 16;
    floor_bw_kernel<<<72, 256, 0, cs>>>((const uint4*) w.down, nb, nullptr, 0, (unsigned*) c.extra);
    floor_bw_kernel<<<256, 256, 0, cs>>>((const uint4*) w.up, nb, nullptr, 0, (unsigned*) c.extra);
}
void read_floor_bw3(Ctx& c, int r, cudaStream_t cs) {   // as bw2 with the grids of the real kernels but all SMs' worth of threads
    const HalfW& w = c.w[r >> 1][r & 1];
    const size_t nb = (size_t) LR * D / 32 * Q8B / 16;
    floor_bw_kernel<<<164, 256, 0, cs>>>((const uint4*) w.down, nb, nullptr, 0, (unsigned*) c.extra);
    floor_bw_kernel<<<164, 256, 0, cs>>>((const uint4*) w.up, nb, nullptr, 0, (unsigned*) c.extra);
}

// cp.async streaming of the down matrix in three shapes (what the down kernels do, with no compute): R rows x one 1024-column chunk a CTA (SEG), or a
// contiguous span a CTA (LIN)
template <int MODE>
__global__ void floor_async_kernel(const uint8_t* __restrict__ w, unsigned* sink, int rows_per_cta) {
    extern __shared__ __align__(16) uint8_t fsm[];
    const int kc = blockIdx.y;
    const int tid = threadIdx.x, nt = blockDim.x;
    if (MODE == 0) {   // rows_per_cta rows x ROWSEG at chunk kc
        const uint8_t* src = w + (size_t) (blockIdx.x * rows_per_cta) * (D / 32) * Q8B + (size_t) kc * ROWSEG;
        for (int j = tid; j < rows_per_cta * (ROWSEG / 16); j += nt) {
            const int row = j / (ROWSEG / 16), off = j - row * (ROWSEG / 16);
            cp_async16(fsm + (size_t) row * ROWSEG + off * 16, src + (size_t) row * (D / 32) * Q8B + off * 16);
        }
    } else {           // a contiguous span of rows_per_cta * ROWSEG bytes
        const size_t span = (size_t) rows_per_cta * ROWSEG;
        const uint8_t* src = w + ((size_t) blockIdx.y * gridDim.x + blockIdx.x) * span;
        for (int j = tid; j < (int) (span / 16); j += nt) cp_async16(fsm + (size_t) j * 16, src + (size_t) j * 16);
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
    if (fsm[tid] == 0x5a && fsm[tid + 16] == 0x7b) *sink = 1;
}
template <int MODE>
void floor_async(Ctx& c, int r, cudaStream_t cs, dim3 grid, int threads, int rows) {
    static bool init = false;
    const size_t dsm = (size_t) rows * ROWSEG;
    if (!init) { CK(cudaFuncSetAttribute(floor_async_kernel<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dsm)); init = true; }
    const HalfW& w = c.w[r >> 1][r & 1];
    floor_async_kernel<MODE><<<grid, threads, dsm, cs>>>(w.down, (unsigned*) c.extra, rows);
}
void read_floor_a0(Ctx& c, int r, cudaStream_t cs) { floor_async<0>(c, r, cs, dim3(8, 8), 1024, 32); }     // 64 CTAs, 32 rows x chunk (like down_v3)
void read_floor_a1(Ctx& c, int r, cudaStream_t cs) { floor_async<0>(c, r, cs, dim3(16, 8), 512, 16); }    // 128 CTAs, 16 rows x chunk
void read_floor_a2(Ctx& c, int r, cudaStream_t cs) { floor_async<0>(c, r, cs, dim3(32, 8), 256, 8); }     // 256 CTAs, 8 rows x chunk
void read_floor_a3(Ctx& c, int r, cudaStream_t cs) { floor_async<1>(c, r, cs, dim3(8, 8), 1024, 32); }    // 64 CTAs, contiguous 34 KB
void read_floor_a4(Ctx& c, int r, cudaStream_t cs) { floor_async<1>(c, r, cs, dim3(16, 8), 512, 16); }    // 128 CTAs, contiguous 17 KB
void read_floor_a5(Ctx& c, int r, cudaStream_t cs) { floor_async<1>(c, r, cs, dim3(32, 8), 256, 8); }     // 256 CTAs, contiguous 8.7 KB

// the up matrix in the up kernels' pattern: a CTA = 8 columns x 4 streams, 2176 B each, 4 segments 557056 B apart
__global__ void floor_up_kernel(const uint8_t* __restrict__ up, unsigned* sink) {
    __shared__ __align__(16) uint8_t sm_[4 * 2176];
    const int d0 = blockIdx.x * 8;
    for (int idx = threadIdx.x; idx < 4 * 136; idx += blockDim.x) {
        const int st = idx / 136, off = idx - st * 136;
        cp_async16(sm_ + st * 2176 + off * 16, up + (size_t) (st * N + d0) * NB_UP * Q8B + off * 16);
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
    if (sm_[threadIdx.x] == 0x5a && sm_[threadIdx.x + 7] == 0x6b) *sink = 1;
}
void read_floor_up(Ctx& c, int r, cudaStream_t cs) {
    floor_up_kernel<<<256, 256, 0, cs>>>(c.w[r >> 1][r & 1].up, (unsigned*) c.extra);
}
void read_floor_upl(Ctx& c, int r, cudaStream_t cs) {   // the same bytes, linear
    const size_t nb = (size_t) LR * D / 32 * Q8B / 16;
    floor_bw_kernel<<<256, 256, 0, cs>>>((const uint4*) c.w[r >> 1][r & 1].up, nb, nullptr, 0, (unsigned*) c.extra);
}

using ReadFn = void (*)(Ctx& c, int r, cudaStream_t cs);

struct Variant {
    const char* name;
    ReadFn fn;
    const char* what;
};
const Variant kVariants[] = {
    {"ref", read_ref, "fused_gr_read_multi (production)"},
    {"qone", read_qone, "production + the one-launch read writes the q8_1 image and its interleaved copy"},
    {"v1", read_v1, "two kernels: down with cp.async weights, up with hoisted loads (no gain: 8.4 + 9.6 us)"},
    {"v1p", read_v1p, "v1 + the down kernel L2-prefetches the up weights at its start (slower)"},
    {"v1q", read_v1q, "v1 + L2 prefetch of the up weights after the down weights landed (no gain)"},
    {"v2", read_v2, "v1 up + down with per-row cp.async groups (no gain)"},
    {"v2a", read_v2a, "v2 + L2 prefetch at the start of the down kernel (slower)"},
    {"v2b", read_v2b, "v2 + L2 prefetch after the staging barrier (no gain)"},
    {"v3", read_v3, "TWO KERNELS, bitwise: 1024-thread down + last-CTA reduction (lo, rs, inject) per row group, light up (-7%)"},
    {"v3a", read_v3a, "v3 + L2 prefetch of the up weights from the down kernel (-8%)"},
    {"v4", read_v4, "ONE LAUNCH, bitwise: 82 CTAs, down + last-CTA reduce + counter spin + up, up weights cp.async while the down rows compute (-13%; needs co-resident CTAs)"},
    {"floor_a0", read_floor_a0, "cp.async the down matrix: 64 CTAs x 32 rows x chunk"},
    {"floor_a1", read_floor_a1, "128 CTAs x 16 rows x chunk"},
    {"floor_a2", read_floor_a2, "256 CTAs x 8 rows x chunk"},
    {"floor_a3", read_floor_a3, "64 CTAs, contiguous spans"},
    {"floor_a4", read_floor_a4, "128 CTAs, contiguous spans"},
    {"floor_a5", read_floor_a5, "256 CTAs, contiguous spans"},
    {"v5", read_v5, "v4 with every CTA reducing `part` itself (bitwise, but 20 us: loads after the up weights flood stall)"},
    {"v6", read_v6, "v5 with the up weights L2-prefetched, cp.async'd after the barrier (bitwise, 20 us)"},
    {"floor_up", read_floor_up, "cp.async the up matrix in the up kernels' pattern"},
    {"floor_upl", read_floor_upl, "the up matrix linearly, 256 CTAs"},
    {"floor_empty", read_floor_empty, "two empty kernels (launch floor)"},
    {"floor_bw1", read_floor_bw1, "one kernel streaming down + up weights"},
    {"floor_bw2", read_floor_bw2, "two kernels, one projection each"},
    {"floor_bw3", read_floor_bw3, "two kernels, 164 CTAs each"},
};

// ------------------------------------------------------------------------------------------------ spacer
__global__ void spacer_kernel(const uint4* __restrict__ p, size_t n, unsigned* sink) {
    unsigned acc = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldcg(p + i);
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) *sink = acc;
}
void spacer(Ctx& c, cudaStream_t cs) {
    if (!c.spacer_bytes) return;
    spacer_kernel<<<82 * 4, 256, 0, cs>>>((const uint4*) c.spacer, c.spacer_bytes / 16, c.spacer_sink);
}

// ------------------------------------------------------------------------------------------------ model
struct Opts {
    std::string variant = "ref", save, check;
    int T = 2, warmup = 30, replays = 200, runs = 3, spacer_mib = 0;
    bool q8_inject = false;
    bool q8one_check = false;
    uint64_t seed = 20240611;
    bool timing = true;
    int trace = -1;
};

void build(Ctx& c, const Opts& o) {
    c.T = o.T;
    c.q8_inject = o.q8_inject;
    std::vector<float> wf;
    std::vector<uint8_t> q8;
    std::vector<uint16_t> hinj((size_t) HC * D);
    std::vector<float> hnorm(D);
    for (int l = 0; l < NL; ++l)
        for (int h = 0; h < 2; ++h) {
            Rng r(o.seed + 7919ull * (uint64_t) (2 * l + h + 1));
            HalfW& w = c.w[l][h];
            for (auto& v : hnorm) v = 1.0f + 0.1f * r.gauss();
            static const bool hot = std::getenv("HC_HOTNORM") != nullptr;   // timing experiment: one w_norm for every read (L2-resident)
            static const float* shared_norm = nullptr;
            if (hot && shared_norm) w.norm = shared_norm;
            else { w.norm = dup<float>(hnorm.data(), hnorm.size() * 4); if (hot) shared_norm = w.norm; }
            wf.resize((size_t) LR * D);
            q8.resize((size_t) LR * D / 32 * Q8B);
            for (auto& v : wf) v = 0.02f * r.gauss();   // down [LR][D]
            quant_q8_0(wf, q8.data());
            w.down = dup<uint8_t>(q8.data(), q8.size());
            for (auto& v : wf) v = 0.08f * r.gauss();   // up [D][LR]
            quant_q8_0(wf, q8.data());
            w.up = dup<uint8_t>(q8.data(), q8.size());
            for (auto& v : hinj) v = f2bf(0.02f * r.gauss());
            w.inject = dup<uint16_t>(hinj.data(), hinj.size() * 2);
            {
                std::vector<float> fi(hinj.size());
                for (size_t i = 0; i < fi.size(); ++i) { const uint32_t u = (uint32_t) hinj[i] << 16; std::memcpy(&fi[i], &u, 4); }
                std::vector<uint8_t> qi(fi.size() / 32 * Q8B);
                quant_q8_0(fi, qi.data());
                w.inject_q8 = dup<uint8_t>(qi.data(), qi.size());
            }
        }
    const int T = c.T;
    Rng r(o.seed ^ 0xabcdefull);
    std::vector<float> h0((size_t) T * D);
    for (auto& v : h0) v = r.gauss();
    c.R0 = dup<float>(h0.data(), h0.size() * 4);
    c.R = dup<float>(h0.data(), h0.size() * 4);
    std::vector<float> hbo((size_t) NREADS * T * N);
    for (auto& v : hbo) v = 0.5f * r.gauss();
    c.bo = dup<float>(hbo.data(), hbo.size() * 4);
    c.inj = (float*) dmalloc((size_t) (NREADS + 1) * T * HC * 4);
    c.mixed = (float*) dmalloc((size_t) NREADS * T * N * 4);
    c.rs = (float*) dmalloc((size_t) NREADS * T * HC * 4);
    c.lo = (float*) dmalloc((size_t) NREADS * T * LR * 4);
    c.snap = (float*) dmalloc((size_t) NREADS * T * D * 4);
    c.scratch = (float*) dmalloc((size_t) k::kFusedGrMaxT * D * 4 + (1 << 20));
    c.extra = (float*) dmalloc((size_t) 4 << 20);
    if (o.spacer_mib > 0) {
        c.spacer_bytes = (size_t) o.spacer_mib << 20;
        c.spacer = dmalloc(c.spacer_bytes);
        c.spacer_sink = (unsigned*) dmalloc(64);
    }
}

// ------------------------------------------------------------------------------------------------ graphs
// kind 0: the timing window; 1: the correctness window (reset R first, snapshot R after every read); 2: only the spacers (timing baseline)
cudaGraphExec_t capture(Ctx& c, ReadFn fn, int kind, int nreads, cudaStream_t cs) {
    CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    if (kind == 1) CK(cudaMemcpyAsync(c.R, c.R0, (size_t) c.T * D * 4, cudaMemcpyDeviceToDevice, cs));
    for (int r = 0; r < nreads; ++r) {
        spacer(c, cs);
        if (kind != 2) fn(c, r, cs);
        if (kind == 1) CK(cudaMemcpyAsync(c.snap + (size_t) r * c.T * D, c.R, (size_t) c.T * D * 4, cudaMemcpyDeviceToDevice, cs));
    }
    cudaGraph_t g = nullptr;
    CK(cudaStreamEndCapture(cs, &g));
    cudaGraphExec_t ge = nullptr;
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphDestroy(g));
    return ge;
}

struct Outputs {
    std::vector<float> mixed, inj, rs, snap;
};
Outputs fetch(const Ctx& c) {
    Outputs o;
    const size_t T = (size_t) c.T;
    o.mixed.resize(NREADS * T * N);
    o.inj.resize((NREADS + 1) * T * HC);
    o.rs.resize(NREADS * T * HC);
    o.snap.resize(NREADS * T * D);
    CK(cudaMemcpy(o.mixed.data(), c.mixed, o.mixed.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.inj.data(), c.inj, o.inj.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.rs.data(), c.rs, o.rs.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.snap.data(), c.snap, o.snap.size() * 4, cudaMemcpyDeviceToHost));
    return o;
}
void clear_outputs(Ctx& c) {
    const size_t T = (size_t) c.T;
    CK(cudaMemset(c.inj, 0, (NREADS + 1) * T * HC * 4));
    CK(cudaMemset(c.mixed, 0xff, NREADS * T * N * 4));
    CK(cudaMemset(c.rs, 0xff, NREADS * T * HC * 4));
    CK(cudaMemset(c.snap, 0xff, NREADS * T * D * 4));
}

constexpr uint32_t kMagic = 0x4348484bu;
bool save_outputs(const char* path, const Outputs& o, int T) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    const uint32_t hdr[4] = {kMagic, 1, (uint32_t) T, (uint32_t) NREADS};
    std::fwrite(hdr, 4, 4, f);
    for (const auto* v : {&o.mixed, &o.inj, &o.rs, &o.snap}) std::fwrite(v->data(), 4, v->size(), f);
    std::fclose(f);
    return true;
}
bool load_outputs(const char* path, Outputs& o, int T) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    uint32_t hdr[4];
    if (std::fread(hdr, 4, 4, f) != 4 || hdr[0] != kMagic || hdr[2] != (uint32_t) T || hdr[3] != (uint32_t) NREADS) { std::fclose(f); return false; }
    const size_t Ts = (size_t) T;
    o.mixed.resize(NREADS * Ts * N); o.inj.resize((NREADS + 1) * Ts * HC); o.rs.resize(NREADS * Ts * HC); o.snap.resize(NREADS * Ts * D);
    bool ok = true;
    for (auto* v : {&o.mixed, &o.inj, &o.rs, &o.snap}) ok = ok && std::fread(v->data(), 4, v->size(), f) == v->size();
    std::fclose(f);
    return ok;
}
bool cmp_vec(const char* what, const std::vector<float>& a, const std::vector<float>& r) {
    size_t eq = 0, nonfinite = 0, first_bad = (size_t) -1;
    double maxd = 0, refmax = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        if (std::memcmp(&a[i], &r[i], 4) == 0) ++eq;
        else if (first_bad == (size_t) -1) first_bad = i;
        if (!std::isfinite(a[i])) ++nonfinite;
        maxd = std::max(maxd, std::fabs((double) a[i] - (double) r[i]));
        refmax = std::max(refmax, (double) std::fabs(r[i]));
    }
    std::printf("  %-6s bitwise equal %zu / %zu, max |diff| %.3e (max |ref| %.3e), non-finite %zu", what, eq, r.size(), maxd, refmax, nonfinite);
    if (first_bad != (size_t) -1) std::printf(", first mismatch at %zu", first_bad);
    std::printf("\n");
    return eq == r.size() && nonfinite == 0;
}
bool compare(const Outputs& a, const Outputs& r, const char* label) {
    std::printf("check %s:\n", label);
    bool ok = cmp_vec("mixed", a.mixed, r.mixed);
    ok = cmp_vec("inject", a.inj, r.inj) && ok;
    ok = cmp_vec("rs", a.rs, r.rs) && ok;
    ok = cmp_vec("R", a.snap, r.snap) && ok;
    return ok;
}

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
double mean(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += x;
    return v.empty() ? 0 : s / (double) v.size();
}

void set_env(const char* k_, const char* v) {
#if defined(_WIN32)
    _putenv_s(k_, v);
#else
    setenv(k_, v, 1);
#endif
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
        else if (a == "--T") o.T = std::atoi(next());
        else if (a == "--warmup") o.warmup = std::atoi(next());
        else if (a == "--replays") o.replays = std::atoi(next());
        else if (a == "--runs") o.runs = std::atoi(next());
        else if (a == "--seed") o.seed = (uint64_t) std::strtoull(next(), nullptr, 10);
        else if (a == "--spacer") o.spacer_mib = std::atoi(next());
        else if (a == "--no-timing") o.timing = false;
        else if (a == "--q8-inject") o.q8_inject = true;
        else if (a == "--q8one-check") o.q8one_check = true;
        else if (a == "--trace") o.trace = std::atoi(next());
        else if (a == "--list") { for (const auto& v : kVariants) std::printf("%-10s %s\n", v.name, v.what); return 0; }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    const Variant* var = nullptr;
    for (const auto& v : kVariants) if (o.variant == v.name) var = &v;
    if (!var) { std::fprintf(stderr, "unknown variant %s (--list)\n", o.variant.c_str()); return 1; }
    if (o.T < 1 || o.T > 8) { std::fprintf(stderr, "--T 1..8\n"); return 1; }

    // the environment the verifier runs with on this card (before the first engine call: the engine caches getenv in statics)
    set_env("STRATA_HC_Q8", "1");
    CK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    const std::vector<std::string> applied = strata::core::apply_nv_defaults(prop.major * 10 + prop.minor == 86 ? 8 : prop.major, prop.major * 10 + prop.minor == 86 ? 6 : prop.minor, prop.totalGlobalMem);
    std::printf("env: STRATA_HC_Q8=1 + nv_defaults:");
    for (const auto& n : applied) std::printf(" %s=%s", n.c_str(), std::getenv(n.c_str()));
    std::printf("\n");

    Ctx c;
    build(c, o);
    CK(cudaDeviceSynchronize());
    cudaStream_t cs, ls;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&ls, cudaStreamNonBlocking));
    std::printf("model: %d layers x 2 reads, T=%d, hc weights %.1f MiB / layer; variant %s (%s)\n", NL, c.T,
                2.0 * (2.0 * LR * D / 32 * Q8B + HC * D * 2.0 + D * 4.0) / (1 << 20), var->name, var->what);


    {   // perf-3090: the q8_1 image / interleaved copy buffers of the qone variant
        g_qone_xq = (uint8_t*) dmalloc((size_t) c.T * (N / 32) * 36);
        g_qone_il = (uint8_t*) dmalloc(k::native_q8_1_il_bytes(N, c.T < 2 ? 2 : c.T) + 64);
    }
    if (o.q8one_check) {
        const size_t ilb = k::native_q8_1_il_bytes(N, c.T < 2 ? 2 : c.T), xb = (size_t) c.T * (N / 32) * 36;
        uint8_t* rx = (uint8_t*) dmalloc(xb);
        uint8_t* ri = (uint8_t*) dmalloc(ilb + 64);
        CK(cudaMemcpy(c.R, c.R0, (size_t) c.T * D * 4, cudaMemcpyDeviceToDevice));
        size_t bad = 0, checked = 0;
        std::vector<uint8_t> a1(xb), a2(xb), b1(ilb), b2(ilb);
        for (int r = 0; r < NREADS; ++r) {
            CK(cudaMemset(g_qone_xq, 0, xb)); CK(cudaMemset(g_qone_il, 0, ilb)); CK(cudaMemset(rx, 0, xb)); CK(cudaMemset(ri, 0, ilb));
            read_qone(c, r, cs);
            CK(cudaStreamSynchronize(cs));
            if (r & 1) continue;
            if (c.T >= 2) k::native_quantize_q8_1_il(c.mixed + (size_t) r * c.T * N, rx, ri, N, c.T, (void*) cs);
            else k::native_quantize_q8_1(c.mixed + (size_t) r * c.T * N, rx, N, c.T, (void*) cs);
            CK(cudaStreamSynchronize(cs));
            CK(cudaMemcpy(a1.data(), g_qone_xq, xb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(a2.data(), rx, xb, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b1.data(), g_qone_il, ilb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b2.data(), ri, ilb, cudaMemcpyDeviceToHost));
            ++checked;
            if (a1 != a2) { ++bad; std::printf("read %d: q8_1 image differs\n", r); }
            if (c.T >= 2 && b1 != b2) { ++bad; std::printf("read %d: interleaved copy differs\n", r); }
        }
        std::printf("q8one check (T=%d): %zu mixer-side reads, %zu mismatches -> %s\n", c.T, checked, bad, bad ? "FAIL" : "BITWISE IDENTICAL");
        return bad ? 1 : 0;
    }
    if (o.trace >= 0) {   // per-CTA phase times of read `trace`'s two kernels (the variants that stamp; uncaptured, reads 0..trace in order)
        c.trace_read = o.trace;
        c.trace_buf = (unsigned long long*) dmalloc((size_t) 2 * 320 * 8 * 8);
        CK(cudaMemcpy(c.R, c.R0, (size_t) c.T * D * 4, cudaMemcpyDeviceToDevice));
        for (int rep = 0; rep < 3; ++rep) {
            CK(cudaMemset(c.trace_buf, 0, (size_t) 2 * 320 * 8 * 8));
            for (int r = 0; r <= o.trace; ++r) var->fn(c, r, cs);
            CK(cudaStreamSynchronize(cs));
        }
        std::vector<unsigned long long> h((size_t) 2 * 320 * 8);
        CK(cudaMemcpy(h.data(), c.trace_buf, h.size() * 8, cudaMemcpyDeviceToHost));
        const int nct[2] = {82, 256}, nst[2] = {8, 8};
        // stamps (the variants that stamp): v1/v2 down 0 entry, 1 staged, 2 synced, 3 compute start, 4 end; up 0 entry, 1 wt issued+R fold, 2 rsq/part loads issued,
        // 3 part consumed, 4 synced, 5 mma done, 6 end.  v3 down 0 entry, 1 staged, 2 synced, 3 row done, 4 last CTA start, 5 reduce done; up 0 entry, 1 loads issued,
        // 2 smem filled, 3 weights landed, 4 mma done, 5 end.
        const char* names[2][8] = {{"s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"}, {"s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"}};
        for (int kn = 0; kn < 2; ++kn) {
            std::printf("%s kernel (SM-clock us after the CTA's entry at 1.5 GHz; min / median / max over %d CTAs):\n", kn ? "up" : "down", nct[kn]);
            for (int st = 0; st < nst[kn]; ++st) {
                std::vector<double> v;
                for (int i = 0; i < nct[kn]; ++i)
                    if (h[((size_t) kn * 320 + i) * 8 + st] != 0) v.push_back((double) ((long long) h[((size_t) kn * 320 + i) * 8 + st] - (long long) h[((size_t) kn * 320 + i) * 8]) / 1500.0);
                if (v.empty()) continue;
                std::sort(v.begin(), v.end());
                std::printf("  %-26s %7.2f %7.2f %7.2f\n", names[kn][st], v.front(), v[v.size() / 2], v.back());
            }
        }
        return 0;
    }

    // outputs: an uncaptured run (also warms the launchers' statics), then the correctness graph twice (replay determinism)
    clear_outputs(c);
    CK(cudaMemcpy(c.R, c.R0, (size_t) c.T * D * 4, cudaMemcpyDeviceToDevice));
    for (int r = 0; r < NREADS; ++r) { var->fn(c, r, cs); CK(cudaMemcpyAsync(c.snap + (size_t) r * c.T * D, c.R, (size_t) c.T * D * 4, cudaMemcpyDeviceToDevice, cs)); }
    CK(cudaStreamSynchronize(cs));
    const Outputs inline_out = fetch(c);
    clear_outputs(c);
    cudaGraphExec_t g_chk = capture(c, var->fn, 1, NREADS, cs);
    CK(cudaGraphLaunch(g_chk, ls));
    CK(cudaStreamSynchronize(ls));
    const Outputs out = fetch(c);
    clear_outputs(c);
    CK(cudaGraphLaunch(g_chk, ls));
    CK(cudaStreamSynchronize(ls));
    const Outputs out2 = fetch(c);
    {
        size_t nf = 0;
        double amax = 0;
        for (float v : out.mixed) { nf += !std::isfinite(v); amax = std::max(amax, (double) std::fabs(v)); }
        std::printf("outputs: non-finite %zu, |mixed| max %.3f\n", nf, amax);
        bool same = compare(inline_out, out, "uncaptured vs graph");
        same = compare(out2, out, "graph replay 2 vs 1") && same;
        std::printf("self-consistency: %s\n", same ? "ok" : "DIFFERENT");
    }
    int rc = 0;
    if (!o.save.empty()) {
        if (save_outputs(o.save.c_str(), out, c.T)) std::printf("saved reference outputs: %s\n", o.save.c_str());
        else { std::fprintf(stderr, "cannot write %s\n", o.save.c_str()); rc = 1; }
    }
    if (!o.check.empty()) {
        Outputs ref;
        if (!load_outputs(o.check.c_str(), ref, c.T)) { std::fprintf(stderr, "cannot read %s (or T / reads mismatch)\n", o.check.c_str()); return 1; }
        const bool same = compare(out, ref, o.check.c_str());
        std::printf("check result: %s\n", same ? "BITWISE IDENTICAL" : "DIFFERENT");
        if (!same) rc = 1;
    }
    cudaGraphExecDestroy(g_chk);
    if (!o.timing) return rc;

    // timing: the kernels only (R drifts across replays: no reset node), spacers subtracted
    cudaGraphExec_t g_win = capture(c, var->fn, 0, NREADS, cs);
    cudaGraphExec_t g_sp = o.spacer_mib > 0 ? capture(c, var->fn, 2, NREADS, cs) : nullptr;
    std::printf("\n== graph replays (%d warm-up, %d timed per run), GPU time, %s ==\n", o.warmup, o.replays, o.spacer_mib > 0 ? "spacer graph subtracted" : "no spacer");
    std::printf("%-6s %12s %12s %12s %12s\n", "run", "mean us/win", "min us/win", "mean us/read", "min us/read");
    double sm = 0, smin = 1e30;
    for (int run = 0; run < o.runs; ++run) {
        const auto ms = time_graph(g_win, ls, o.warmup, o.replays);
        double m = mean(ms) * 1000, mn = *std::min_element(ms.begin(), ms.end()) * 1000.0;
        if (g_sp) {
            const auto sp = time_graph(g_sp, ls, o.warmup, o.replays);
            m -= mean(sp) * 1000;
            mn -= *std::min_element(sp.begin(), sp.end()) * 1000.0;
        }
        std::printf("%-6d %12.1f %12.1f %12.2f %12.2f\n", run + 1, m, mn, m / NREADS, mn / NREADS);
        sm += m;
        smin = std::min(smin, mn);
    }
    std::printf("%-6s %12.1f %12.1f %12.2f %12.2f   (mean of runs, min of mins)\n", "all", sm / o.runs, smin, sm / o.runs / NREADS, smin / NREADS);
    return rc;
}
