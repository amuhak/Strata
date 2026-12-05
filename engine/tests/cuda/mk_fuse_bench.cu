// tests/cuda/mk_fuse_bench.cu - bitwise check and timing of the perf-3090 small-kernel fusions on the engine's real launchers
// (q4_lite geometry, sm_86, T = 2 window):
//   gdn:   gdn_conv_l2_multi + gdn_step_norm_multi (+ native_quantize_q8_1 [+ native_q8_1_interleave]) vs gdn_conv_step_norm_multi
//          (+ xq_out); h, y and the q8_1 image compared bytewise, for T = 1..8, random but realistic inputs.
//   attn:  qsa_decode_attn_merge_only(v2) + native_qsa_gate_apply + native_quantize_q8_1 vs qsa_decode_attn_merge_tail_only, T = 1..4, random partials.
//   --layers N  graph timing over N distinct layers' buffers (default 30), --runs R
// Exit 0 ok, 1 mismatch / error.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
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
constexpr int S = 128, HK = 16, HV = 32, C = S * (2 * HK + HV), ZV = S * HV;
constexpr float EPS = 1e-6f;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return (uint32_t) ((z ^ (z >> 31)) >> 32);
    }
    float uni() { return (float) next() * (1.0f / 4294967296.0f); }
    float sym(float a) { return (2.0f * uni() - 1.0f) * a; }
};

struct Layer {
    float *state, *hist, *qkv, *w, *h, *h2, *gate, *beta, *z, *gamma, *y, *y2;
    uint8_t *xq, *xq2, *xil;
};
template <class T> T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> void fill(T* d, size_t n, Rng& r, float a, float off = 0.0f) {
    std::vector<T> h(n);
    for (auto& v : h) v = r.sym(a) + off;
    CK(cudaMemcpy(d, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
}
Layer make_layer(Rng& r) {
    Layer l;
    l.state = dalloc<float>((size_t) HV * S * S);       fill(l.state, (size_t) HV * S * S, r, 0.3f);
    l.hist = dalloc<float>((size_t) C * 3);             fill(l.hist, (size_t) C * 3, r, 2.0f);
    l.qkv = dalloc<float>((size_t) 8 * C);              fill(l.qkv, (size_t) 8 * C, r, 3.0f);
    l.w = dalloc<float>((size_t) C * 4);                fill(l.w, (size_t) C * 4, r, 0.6f);
    l.h = dalloc<float>((size_t) 8 * C);                l.h2 = dalloc<float>((size_t) 8 * C);
    l.gate = dalloc<float>((size_t) 8 * HV);            fill(l.gate, (size_t) 8 * HV, r, 0.5f, -0.5f);
    l.beta = dalloc<float>((size_t) 8 * HV);            fill(l.beta, (size_t) 8 * HV, r, 0.5f, 0.5f);
    l.z = dalloc<float>((size_t) 8 * ZV);               fill(l.z, (size_t) 8 * ZV, r, 3.0f);
    l.gamma = dalloc<float>(S);                         fill(l.gamma, S, r, 0.5f, 1.0f);
    l.y = dalloc<float>((size_t) 8 * ZV);               l.y2 = dalloc<float>((size_t) 8 * ZV);
    const size_t xqb = (size_t) 8 * (ZV / 32) * 36;
    l.xq = dalloc<uint8_t>(xqb); l.xq2 = dalloc<uint8_t>(xqb);
    l.xil = dalloc<uint8_t>(xqb);
    return l;
}
void ref_chain(const Layer& l, int T, bool q, cudaStream_t st) {
    k::gdn_conv_l2_multi(l.hist, l.qkv, l.w, l.h, C, 2 * HK, EPS, T, st, 0, false);
    k::gdn_step_norm_multi(l.state, l.h, C, l.gate, l.beta, l.z, l.gamma, EPS, l.y, HK, HV, T, nullptr, st, 0, nullptr);
    if (q) k::native_quantize_q8_1(l.y, l.xq, ZV, T, st);
}
bool fused_chain(const Layer& l, int T, bool q, cudaStream_t st) {
    return k::gdn_conv_step_norm_multi(l.state, l.hist, l.qkv, l.w, l.h2, C, l.gate, l.beta, l.z, l.gamma, EPS, EPS, l.y2, HK, HV, T,
                                       q ? (void*) l.xq2 : nullptr, st);
}
template <class T> bool same(const T* a, const T* b, size_t n, const char* what, int Tn) {
    std::vector<T> ha(n), hb(n);
    CK(cudaMemcpy(ha.data(), a, n * sizeof(T), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, n * sizeof(T), cudaMemcpyDeviceToHost));
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(&ha[i], &hb[i], sizeof(T)) != 0) { if (!bad) first = i; ++bad; }
    if (bad) std::printf("  MISMATCH %s (T=%d): %zu of %zu, first at %zu\n", what, Tn, bad, n, first);
    return bad == 0;
}
}  // namespace

int main(int argc, char** argv) {
    int layers = 30, runs = 30;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--layers") && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--runs") && i + 1 < argc) runs = std::atoi(argv[++i]);
    }
#ifdef _WIN32
    _putenv_s("STRATA_ATTN_MERGE_V2", "1");   // the engine's choice on sm_86 (STRATA_ATTN_DAILY): the v2 merge
#else
    setenv("STRATA_ATTN_MERGE_V2", "1", 0);
#endif
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    Rng rng(20260206);
    bool ok = true;
    {   // bitwise, several seeds, T = 1..8, with and without the q8_1 image
        for (int seed = 0; seed < 4; ++seed) {
            Layer l = make_layer(rng);
            for (int T = 1; T <= 8; ++T)
                for (int q = 0; q < 2; ++q) {
                    CK(cudaMemset(l.h, 0, (size_t) 8 * C * 4)); CK(cudaMemset(l.h2, 0, (size_t) 8 * C * 4));
                    CK(cudaMemset(l.y, 0, (size_t) 8 * ZV * 4)); CK(cudaMemset(l.y2, 0, (size_t) 8 * ZV * 4));
                    const size_t xqb = (size_t) 8 * (ZV / 32) * 36;
                    CK(cudaMemset(l.xq, 0, xqb)); CK(cudaMemset(l.xq2, 0, xqb));
                    ref_chain(l, T, q, st);
                    if (!fused_chain(l, T, q, st)) { std::printf("fused declined T=%d\n", T); return 1; }
                    CK(cudaStreamSynchronize(st));
                    bool g = same(l.h, l.h2, (size_t) T * C, "h", T);
                    g &= same(l.y, l.y2, (size_t) T * ZV, "y", T);
                    if (q) g &= same(l.xq, l.xq2, (size_t) T * (ZV / 32) * 36, "xq", T);
                    ok &= g;
                    if (!g) std::printf("seed %d T=%d q=%d FAIL\n", seed, T, q);
                }
        }
        std::printf("gdn conv+step_norm(+q8_1) bitwise: %s\n", ok ? "OK" : "FAIL");
    }

    if (k::qsa_attn_tail_supported()) {   // merge + gate + q8_1
        const k::QsaShapes sh = k::qsa_real_shapes();
        const int NH = (int) sh.n_head, HD = (int) sh.head_dim;
        const int64_t cap = 2112;
        const int nchunk = (int) ((cap + 63) / 64);
        const size_t stride = (size_t) k::qsa_decode_attn_scratch_floats(cap, sh);
        bool ag = true;
        for (int seed = 0; seed < 4; ++seed)
            for (int nq = 1; nq <= 4; ++nq) {
                float* scratch = dalloc<float>(stride * nq);
                std::vector<float> hs(stride * nq);
                for (int q = 0; q < nq; ++q) {
                    float* base = hs.data() + q * stride;
                    const size_t nacc = (size_t) nchunk * NH * HD, nml = (size_t) nchunk * NH;
                    for (size_t i = 0; i < nacc; ++i) base[i] = rng.sym(2.0f);
                    for (size_t i = 0; i < nml; ++i) base[nacc + i] = rng.sym(6.0f);
                    for (size_t i = 0; i < nml; ++i) base[nacc + nml + i] = 0.2f + rng.uni() * 30.0f;
                }
                CK(cudaMemcpy(scratch, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
                std::vector<int32_t> hst((size_t) nq * k::kStepCount, 0);
                for (int q = 0; q < nq; ++q) hst[(size_t) q * k::kStepCount + k::kStepWidth] = seed == 0 ? (int) cap : 1 + (int) (rng.next() % cap);
                int32_t* steps = dalloc<int32_t>(hst.size());
                CK(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
                const size_t rows = (size_t) nq * NH, n = rows * HD;
                float* qf = dalloc<float>(rows * 2 * HD);
                fill(qf, rows * 2 * HD, rng, seed == 3 ? 40.0f : 6.0f);
                float *attn = dalloc<float>(n), *attn2 = dalloc<float>(n), *o1 = dalloc<float>(n), *o2 = dalloc<float>(n);
                const size_t xqb = rows * (HD / 32) * 36 * 2;
                uint8_t *x1 = dalloc<uint8_t>(xqb), *x2 = dalloc<uint8_t>(xqb);
                CK(cudaMemset(x1, 0, xqb)); CK(cudaMemset(x2, 0, xqb));
                k::qsa_decode_attn_merge_only(steps, cap, sh, scratch, attn, nq, 1, st);
                k::native_qsa_gate_apply(attn, qf, o1, (int) rows, HD, st);
                k::native_quantize_q8_1(o1, x1, NH * HD, nq, st);
                k::qsa_decode_attn_merge_tail_only(steps, cap, sh, scratch, attn2, nq, qf, o2, x2, st);
                CK(cudaStreamSynchronize(st));
                bool g = same(attn, attn2, n, "attn", nq);
                g &= same(o1, o2, n, "gated", nq);
                g &= same(x1, x2, rows * (HD / 32) * 36, "xq", nq);
                if (!g) std::printf("attn tail seed %d nq=%d FAIL\n", seed, nq);
                ag &= g;
            }
        ok &= ag;
        std::printf("attn merge+gate+q8_1 bitwise: %s\n", ag ? "OK" : "FAIL");
    }
    // timing: `layers` layers' buffers in one graph (the state streams from DRAM), reference chain vs fused
    {
        std::vector<Layer> ls;
        for (int i = 0; i < layers; ++i) ls.push_back(make_layer(rng));
        const int T = 2;
        cudaGraph_t g[2]; cudaGraphExec_t ex[2];
        const char* names[3] = {"ref  conv+step_norm+quant", "fused conv+step_norm+q8", "ref conv+step_norm (no quant)"};
        float ms[3] = {};
        for (int v = 0; v < 3; ++v) {
            cudaGraph_t gr; cudaGraphExec_t e;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < layers; ++i) {
                if (v == 1) fused_chain(ls[i], T, true, st);
                else ref_chain(ls[i], T, v == 0, st);
            }
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&e, gr, 0));
            for (int w = 0; w < 5; ++w) CK(cudaGraphLaunch(e, st));
            CK(cudaStreamSynchronize(st));
            cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            std::vector<float> t;
            for (int r = 0; r < runs; ++r) {
                CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(e, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
                float m; CK(cudaEventElapsedTime(&m, a, b)); t.push_back(m);
            }
            std::sort(t.begin(), t.end());
            ms[v] = t[t.size() / 2];
            std::printf("%-32s %d layers: %8.1f us  (%.2f us/layer)\n", names[v], layers, ms[v] * 1000.f, ms[v] * 1000.f / layers);
        }
        std::printf("fused saves %.2f us per layer vs ref+quant\n", (ms[0] - ms[1]) * 1000.f / layers);
        (void) g; (void) ex;
    }
    return ok ? 0 : 1;
}
