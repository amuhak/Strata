// tests/cuda/mk_dense_bench.cu - standalone benchmark of the dense mat-vecs of one decode (verify) window, Qwen4-35B-A3B geometry
// (n_embd 2048; sm_86, T = 2 window, T = 1..4 checked), for speed-up experiments that keep every output bit-identical.
//
// Cases (the shapes of the profile; calls / window in parentheses):
//   qkv      Q5_K 2048 -> 8192  GDN qkv (30)         native_mmvq_il, IlQ5K          (interleaved activation copy)
//   gate     Q5_K 2048 -> 4096  GDN gate/z (30)      native_mmvq_il, IlQ5K
//   small    Q8_0 2048 ->  512  shared-expert gate/up, attn k/v (100)   native_mmvq_multi_kernel, 2 rows / block
//   sh_dn    Q8_0  512 -> 2048  shared-expert down (40)                 native_mmvq_multi_kernel, 2 rows / block
//   out      Q8_0 4096 -> 2048  GDN ssm_out, attn out (40)              native_mmvq_multi_kernel, 1 row / block
//   attn_q   Q8_0 2048 -> 8192  attn q (10)                             native_mmvq_multi_kernel, 1 row / block
//   head     Q6_K 2048 -> 248320 output head (1)     b6_mmvq_rows_kernel<Q6KTraits, T, 2>
//   shexp    the shared expert chain: gate, up (Q8_0 2048 -> 512), swiglu + q8_1, down (Q8_0 512 -> 2048) (40)
//
// The reference variant ("ref") is what verify.cpp's `mm` lambda / shared_expert_multi / the head call: native_mmvq_il where
// native_mmvq_il_supported, else native_mmvq, with the engine's sm_86 environment (nv_defaults).  native_mmvq.cu is #included
// below (its kernels are file-local), so `ref` is the production source compiled in this object with the same flags.
// Weights are random bytes with valid fp16 scales (fixed seed), one distinct copy per call of the window, so they stream from DRAM
// as in a decode step.
//
//   (default)           all cases, T = 2, all variants: bitwise check against ref, then graph timing
//   --list              cases and variants
//   --case a,b          cases      --variant a,b   variants (ref is always included)     --T 1,2,3,4   tokens (default 2)
//   --save <file>       write per-(case, T, copy) output hashes of the (single) variant   --check <file>  compare with a saved file
//   --no-timing / --no-check
//   --runs N            repeat each timing N times (default 3; min and median printed)     --replays N  graph replays per run (default 100)
//   --spacer <MiB>      between calls, a kernel that streams that many MiB (evicts L2); its graph alone is subtracted
// Exit 0 ok, 1 error / check failed.
#include "../../src/kernels/cuda/native_mmvq.cu"

#include "strata/core/nv_defaults.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        const cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error: %s -> %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace strata::kernels {
namespace mkd {

// ------------------------------------------------------------------------------------------------ synthetic data
__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__global__ void k_fill(uint8_t* p, size_t n8, uint64_t seed) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += size_t(gridDim.x) * blockDim.x)
        reinterpret_cast<uint64_t*>(p)[i] = mix64(seed ^ (i * 0xD1B54A32D192ED03ull));
}
// block scales rewritten as normal fp16 values, so every output is finite
__global__ void k_fix(uint8_t* w, size_t nblk, int bytes, int off0, int off1, uint64_t seed) {
    for (size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x; b < nblk; b += size_t(gridDim.x) * blockDim.x) {
        const uint64_t h = mix64(seed + b);
        const float d = 0.002f + 0.0005f * float(h & 15);
        const half hd = __float2half(d);
        *reinterpret_cast<half*>(w + b * bytes + off0) = hd;
        if (off1 >= 0) *reinterpret_cast<half*>(w + b * bytes + off1) = __float2half(0.001f + 0.0004f * float((h >> 8) & 15));
    }
}

struct Case {
    const char* name;
    int type, n_in, n_out;   // type: ggml (13 Q5_K, 8 Q8_0, 14 Q6_K); shexp: gate / up shape (down is n_out x n_in swapped)
    int ncopy;               // distinct weight copies cycled through by the window graph
    int calls;               // calls per decode window (for the ms / window column)
    int kind;                // 0 il, 1 q8, 2 head, 3 shexp
};
const Case kCases[] = {
    {"qkv", 13, 2048, 8192, 40, 30, 0},
    {"gate", 13, 2048, 4096, 40, 30, 0},
    {"small", 8, 2048, 512, 40, 100, 1},
    {"sh_dn", 8, 512, 2048, 40, 40, 1},
    {"out", 8, 4096, 2048, 40, 40, 1},
    {"attn_q", 8, 2048, 8192, 20, 10, 1},
    {"head", 14, 2048, 248320, 1, 1, 2},
    {"shexp", 8, 2048, 512, 40, 40, 3},
};
constexpr int kNCases = int(sizeof(kCases) / sizeof(kCases[0]));
constexpr int kMaxT = 4;

size_t bytes_of(int type, int n_in, int n_out) {
    switch (type) {
    case 13: return size_t(n_in / 256) * 176 * n_out;
    case 14: return size_t(n_in / 256) * 210 * n_out;
    case 8: return size_t(n_in / 32) * 34 * n_out;
    }
    return 0;
}

struct Data {
    const Case* c = nullptr;
    std::vector<uint8_t*> w, w2, w3;   // [ncopy] (w2: up, w3: down for the shared-expert chain)
    float* x = nullptr;                // [kMaxT][n_in] f32
    void* xq[kMaxT + 1] = {};          // xq[T]: q8_1 of the first T columns
    void* xil[kMaxT + 1] = {};         // interleaved copy (T >= 2)
    float* y = nullptr;                // [ncopy][kMaxT * n_out] outputs of the variant under test (shexp: out [kMaxT][2048])
    float* y2 = nullptr;               // second output / scratch (pair: up; shexp: up scratch)
    float* y3 = nullptr;               // shexp: gate scratch
    void* xq2 = nullptr;               // shexp: q8_1 of swiglu(gate, up)
    void* xil2 = nullptr;
    unsigned* cnt = nullptr;           // shexp: arrival counters of the fused gate/up/swiglu kernel, 64 a copy (zero, self-resetting)
    size_t wbytes = 0;                 // bytes of one copy's weights (all matrices of the call)
    size_t out_floats = 0;             // floats per copy and column
};

struct Call {
    const Data* d;
    int T, i;   // token count, copy index
    cudaStream_t s;
    const uint8_t* w() const { return d->w[i]; }
    const uint8_t* w2() const { return d->w2.empty() ? nullptr : d->w2[i]; }
    const uint8_t* w3() const { return d->w3.empty() ? nullptr : d->w3[i]; }
    float* y() const { return d->y + size_t(i) * kMaxT * d->out_floats; }
    float* y2() const { return d->y2 + size_t(i) * kMaxT * d->c->n_out; }
    float* y3() const { return d->y3 + size_t(i) * kMaxT * d->c->n_out; }
    const void* xq() const { return d->xq[T]; }
    const void* xil() const { return d->xil[T]; }
    int n_in() const { return d->c->n_in; }
    int n_out() const { return d->c->n_out; }
    int type() const { return d->c->type; }
};

struct Var {
    const char* name;
    unsigned kinds;   // bit mask of case kinds the variant runs on
    void (*fn)(const Call&);
    const char* what;
};

// ------------------------------------------------------------------------------------------------ reference calls
void ref_mm(int type, const void* w, const void* xq, const void* xil, float* y, int n_in, int n_out, int T, cudaStream_t s) {
    if (native_mmvq_il_supported(type, T, n_out)) native_mmvq_il(type, w, xq, xil, y, n_in, n_out, T, s);
    else native_mmvq(type, w, xq, y, n_in, n_out, T, s);
}
// shared_expert_multi's gate / up / swiglu+quantize / down on the production calls (no interleaved scratch: sh_fork on the engine's path)
void ref_shexp(const Call& c) {
    const Data& d = *c.d;
    const int n_ff = d.c->n_out, N = d.c->n_in;
    native_mmvq(8, c.w(), c.xq(), c.y3(), N, n_ff, c.T, c.s);
    native_mmvq(8, c.w2(), c.xq(), c.y2(), N, n_ff, c.T, c.s);
    native_swiglu_quantize_q8_1(c.y3(), c.y2(), d.xq2, n_ff, c.T, c.s);
    native_mmvq(8, c.w3(), d.xq2, c.y(), n_ff, N, c.T, c.s);
}
void ref_fn(const Call& c) {
    if (c.d->c->kind == 3) { ref_shexp(c); return; }
    ref_mm(c.type(), c.w(), c.xq(), c.xil(), c.y(), c.n_in(), c.n_out(), c.T, c.s);
}
template <int PF>
void il_pf_fn(const Call& c) {
    native_mmvq_il_pf(PF);
    ref_fn(c);
    native_mmvq_il_pf(-1);
}

// ------------------------------------------------------------------------------------------------ variants (kernels below)
// ---- VARIANTS-BEGIN
// Staged-row kernels.  One warp takes RPW rows: the row bytes are copied to shared memory with 16-byte cp.async (one wave of wide,
// coalesced requests, all rows of the warp in flight at once), then every lane computes the SAME per-lane partial sums as the
// production kernel (the block / fragment a thread owns, the accumulation order, ((s0 + s1) + s2) + s3, the same xor butterfly;
// lane 0 stores - every lane of a butterfly ends with the same bits).  The arithmetic is the production traits' own load / dot code
// reading the staged copy, so contraction and rounding are the production kernels'.
__device__ __forceinline__ void cp16(void* sm, const void* g) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(sm);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_wait_all() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}
template <int ROWB, int RPW>
__device__ __forceinline__ void stage_rows(uint8_t (&sm)[RPW][ROWB], const uint8_t* w, int row0, int n_out, int lane) {
    static_assert(ROWB % 16 == 0, "rows are copied in 16-byte pieces");
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const uint8_t* g = w + std::size_t(min(row0 + r, n_out - 1)) * ROWB;
#pragma unroll
        for (int c = lane; c < ROWB / 16 + 31; c += 32)
            if (c < ROWB / 16) cp16(&sm[r][c * 16], g + c * 16);
    }
}
template <int NC, int RPW>
__device__ __forceinline__ void finish_rows(float (&acc)[4][RPW][NC], float* y, int row0, int n_out, int lane) {
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            float t = acc[0][r][j];
            t += acc[1][r][j];
            t += acc[2][r][j];
            t += acc[3][r][j];
            t = warp_sum(t);
            if (lane == 0 && row0 + r < n_out) y[std::size_t(j) * n_out + row0 + r] = t;
        }
}

// ---- Q8_0 (SmallTraits<Q80Block, 8>): thread tid = 32 w + lane owns blocks 8 w + lane / 4 + 32 i, ints 2 (lane % 4), +1
template <int NC, int BPR, int WPB, int RPW, bool PAIR>
__launch_bounds__(WPB * 32)
__global__ void q8w_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* y, int n_out, const uint8_t* __restrict__ w2, float* y2) {
    using F = SmallTraits<Q80Block, 8>;
    constexpr int ROWB = BPR * 34, IT = (BPR + 31) / 32;
    constexpr bool PRE = BPR <= 64;   // the activation fragments are loaded while the row copy is in flight
    __shared__ __align__(16) uint8_t sm[WPB][RPW][ROWB];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    int bx = int(blockIdx.x);
    if constexpr (PAIR) {
        const int nbl = (n_out + WPB * RPW - 1) / (WPB * RPW);
        if (bx >= nbl) { bx -= nbl; w = w2; y = y2; }
    }
    const int row0 = (bx * WPB + warp) * RPW;
    stage_rows<ROWB, RPW>(sm[warp], w, row0, n_out, lane);
    asm volatile("cp.async.commit_group;" ::: "memory");
    const int kqs = 2 * (lane & 3), bl = lane >> 2;
    struct XF { int u0, u1; float d1; };
    XF xs[PRE ? 4 : 1][PRE ? IT : 1][NC];
    if constexpr (PRE) {
#pragma unroll
        for (int v = 0; v < 4; ++v)
#pragma unroll
            for (int i = 0; i < IT; ++i) {
                const int b = 8 * v + bl + 32 * i;
                if (b < BPR) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const Q81Block* xb = x + std::size_t(j) * BPR + b;
                        xs[v][i][j].u0 = reinterpret_cast<const int*>(xb->qs)[kqs];
                        xs[v][i][j].u1 = reinterpret_cast<const int*>(xb->qs)[kqs + 1];
                        xs[v][i][j].d1 = __low2float(xb->ds);
                    }
                }
            }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    float acc[4][RPW][NC] = {};
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int i = 0; i < IT; ++i) {
            const int b = 8 * v + bl + 32 * i;
            if (b < BPR) {
                XF xf[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if constexpr (PRE) xf[j] = xs[v][i][j];
                    else {
                        const Q81Block* xb = x + std::size_t(j) * BPR + b;
                        xf[j].u0 = reinterpret_cast<const int*>(xb->qs)[kqs];
                        xf[j].u1 = reinterpret_cast<const int*>(xb->qs)[kqs + 1];
                        xf[j].d1 = __low2float(xb->ds);
                    }
                }
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const F::W wv = F::load(reinterpret_cast<const Q80Block*>(&sm[warp][r][0]) + b, kqs);
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        int sumi = 0;
                        sumi = STRATA_DP4A(wv.v[0], xf[j].u0, sumi);
                        sumi = STRATA_DP4A(wv.v[1], xf[j].u1, sumi);
                        acc[v][r][j] += wv.d0 * xf[j].d1 * float(sumi);
                    }
                }
            }
        }
    finish_rows<NC, RPW>(acc, y, row0, n_out, lane);
}
template <int NC, int BPR, int WPB, int RPW>
void q8w_launch_nc(const uint8_t* w, const void* x, float* y, int n_out, const uint8_t* w2, float* y2, cudaStream_t s) {
    const unsigned nb = unsigned((n_out + WPB * RPW - 1) / (WPB * RPW));
    if (w2) q8w_kernel<NC, BPR, WPB, RPW, true><<<2 * nb, WPB * 32, 0, s>>>(w, (const Q81Block*) x, y, n_out, w2, y2);
    else q8w_kernel<NC, BPR, WPB, RPW, false><<<nb, WPB * 32, 0, s>>>(w, (const Q81Block*) x, y, n_out, nullptr, nullptr);
}
template <int BPR, int WPB, int RPW>
void q8w_launch_bpr(int T, const uint8_t* w, const void* x, float* y, int n_out, const uint8_t* w2, float* y2, cudaStream_t s) {
    switch (T) {
    case 1: q8w_launch_nc<1, BPR, WPB, RPW>(w, x, y, n_out, w2, y2, s); break;
    case 2: q8w_launch_nc<2, BPR, WPB, RPW>(w, x, y, n_out, w2, y2, s); break;
    case 3: q8w_launch_nc<3, BPR, WPB, RPW>(w, x, y, n_out, w2, y2, s); break;
    case 4: q8w_launch_nc<4, BPR, WPB, RPW>(w, x, y, n_out, w2, y2, s); break;
    default: throw std::invalid_argument("q8w: T");
    }
}
template <int WPB, int RPW>
void q8w_run(int T, const uint8_t* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s, const uint8_t* w2 = nullptr, float* y2 = nullptr) {
    switch (n_in / 32) {
    case 16: q8w_launch_bpr<16, WPB, RPW>(T, w, x, y, n_out, w2, y2, s); break;
    case 64: q8w_launch_bpr<64, WPB, RPW>(T, w, x, y, n_out, w2, y2, s); break;
    case 128: q8w_launch_bpr<128, WPB, RPW>(T, w, x, y, n_out, w2, y2, s); break;
    default: throw std::invalid_argument("q8w: n_in");
    }
}
template <int WPB, int RPW>
void q8w_fn(const Call& c) { q8w_run<WPB, RPW>(c.T, c.w(), c.xq(), c.y(), c.n_in(), c.n_out(), c.s); }

// shared expert chain: gate + up in ONE launch (same per-output code), then production swiglu + q8_1, then the staged down
template <int WPB, int RPW>
void shexp_pair_fn(const Call& c) {
    const Data& d = *c.d;
    const int n_ff = d.c->n_out, N = d.c->n_in;
    q8w_run<WPB, RPW>(c.T, c.w(), c.xq(), c.y3(), N, n_ff, c.s, c.w2(), c.y2());
    native_swiglu_quantize_q8_1(c.y3(), c.y2(), d.xq2, n_ff, c.T, c.s);
    native_mmvq(8, c.w3(), d.xq2, c.y(), n_ff, N, c.T, c.s);
}
template <int WPB, int RPW>
void shexp_all_fn(const Call& c) {   // pair + staged down
    const Data& d = *c.d;
    const int n_ff = d.c->n_out, N = d.c->n_in;
    q8w_run<WPB, RPW>(c.T, c.w(), c.xq(), c.y3(), N, n_ff, c.s, c.w2(), c.y2());
    native_swiglu_quantize_q8_1(c.y3(), c.y2(), d.xq2, n_ff, c.T, c.s);
    q8w_run<WPB, RPW>(c.T, c.w3(), d.xq2, c.y(), n_ff, N, c.s);
}

// ---- the production block layout (4 warps, ROWS rows a block, thread tid owns blocks tid / 4 + 32 i, the smem cross-warp sum), with the
// trip count known at compile time: every weight load of the thread (all rows, all i) is issued before the first dot
template <int NC, int BPR, int ROWS, bool PAIR>
__launch_bounds__(128, (ROWS <= 2 ? 4 : 1))
__global__ void q8u_kernel(const Q80Block* __restrict__ w, const Q81Block* x, float* y, int n_out, const Q80Block* __restrict__ w2, float* y2) {
    using F = SmallTraits<Q80Block, 8>;
    constexpr int IT = (BPR + 31) / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    int bx = int(blockIdx.x);
    if constexpr (PAIR) {
        const int nbl = (n_out + ROWS - 1) / ROWS;
        if (bx >= nbl) { bx -= nbl; w = w2; y = y2; }
    }
    const int row0 = ROWS * bx;
    const int kqs = F::kqs(tid), kb0 = tid / F::T;
    typename F::W wv[ROWS][IT];
#pragma unroll
    for (int i = 0; i < IT; ++i)
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
            if (kb0 + 32 * i < BPR && row0 + r < n_out) wv[r][i] = F::load(w + std::size_t(row0 + r) * BPR + kb0 + 32 * i, kqs);
    float tmp[NC][ROWS] = {};
#pragma unroll
    for (int i = 0; i < IT; ++i) {
        const int kbx = kb0 + 32 * i;
        if (kbx < BPR) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
                if (row0 + r < n_out) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) tmp[j][r] += F::apply(wv[r][i], x + std::size_t(j) * BPR + kbx, kqs);
                }
        }
    }
    __shared__ float partial[WARPS - 1][NC][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int r = 0; r < ROWS; ++r) partial[threadIdx.y - 1][j][r][threadIdx.x] = tmp[j][r];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][r] += partial[l][j][r][threadIdx.x];
            tmp[j][r] = warp_sum(tmp[j][r]);
            if (threadIdx.x == r && row0 + r < n_out) y[std::size_t(j) * n_out + row0 + r] = tmp[j][r];
        }
}
template <int NC, int BPR, int ROWS>
void q8u_launch_nc(const uint8_t* w, const void* x, float* y, int n_out, const uint8_t* w2, float* y2, cudaStream_t s) {
    const unsigned nb = unsigned((n_out + ROWS - 1) / ROWS);
    if (w2) q8u_kernel<NC, BPR, ROWS, true><<<2 * nb, dim3(WARP, WARPS), 0, s>>>((const Q80Block*) w, (const Q81Block*) x, y, n_out, (const Q80Block*) w2, y2);
    else q8u_kernel<NC, BPR, ROWS, false><<<nb, dim3(WARP, WARPS), 0, s>>>((const Q80Block*) w, (const Q81Block*) x, y, n_out, nullptr, nullptr);
}
template <int BPR, int ROWS>
void q8u_launch_bpr(int T, const uint8_t* w, const void* x, float* y, int n_out, const uint8_t* w2, float* y2, cudaStream_t s) {
    switch (T) {
    case 1: q8u_launch_nc<1, BPR, ROWS>(w, x, y, n_out, w2, y2, s); break;
    case 2: q8u_launch_nc<2, BPR, ROWS>(w, x, y, n_out, w2, y2, s); break;
    case 3: q8u_launch_nc<3, BPR, ROWS>(w, x, y, n_out, w2, y2, s); break;
    case 4: q8u_launch_nc<4, BPR, ROWS>(w, x, y, n_out, w2, y2, s); break;
    default: throw std::invalid_argument("q8u: T");
    }
}
template <int ROWS>
void q8u_run(int T, const uint8_t* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s, const uint8_t* w2 = nullptr, float* y2 = nullptr) {
    switch (n_in / 32) {
    case 16: q8u_launch_bpr<16, ROWS>(T, w, x, y, n_out, w2, y2, s); break;
    case 64: q8u_launch_bpr<64, ROWS>(T, w, x, y, n_out, w2, y2, s); break;
    case 128: q8u_launch_bpr<128, ROWS>(T, w, x, y, n_out, w2, y2, s); break;
    default: throw std::invalid_argument("q8u: n_in");
    }
}
template <int ROWS>
void q8u_fn(const Call& c) { q8u_run<ROWS>(c.T, c.w(), c.xq(), c.y(), c.n_in(), c.n_out(), c.s); }
template <int ROWS>
void shexp_pair_u_fn(const Call& c) {   // gate + up in one launch, unrolled kernel; production swiglu / down
    const Data& d = *c.d;
    const int n_ff = d.c->n_out, N = d.c->n_in;
    q8u_run<ROWS>(c.T, c.w(), c.xq(), c.y3(), N, n_ff, c.s, c.w2(), c.y2());
    native_swiglu_quantize_q8_1(c.y3(), c.y2(), d.xq2, n_ff, c.T, c.s);
    native_mmvq(8, c.w3(), d.xq2, c.y(), n_ff, N, c.T, c.s);
}
template <int ROWS, int WPB, int RPW>
void shexp_u_fn(const Call& c) {   // unrolled pair + staged down
    const Data& d = *c.d;
    const int n_ff = d.c->n_out, N = d.c->n_in;
    q8u_run<ROWS>(c.T, c.w(), c.xq(), c.y3(), N, n_ff, c.s, c.w2(), c.y2());
    native_swiglu_quantize_q8_1(c.y3(), c.y2(), d.xq2, n_ff, c.T, c.s);
    q8w_run<WPB, RPW>(c.T, c.w3(), d.xq2, c.y(), n_ff, N, c.s);
}

// ---- shared expert gate + up + swiglu + q8_1 in ONE launch: the staged pair kernel (q8w, RPW = 1) whose last-arriving block of each 32-row
// group (an arrival counter per group, reset by that block) runs native_swiglu_quantize_q8_1_kernel's body on the group's gate / up values.
template <int NC, int WPB>
__launch_bounds__(WPB * 32)
__global__ void shf_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* gate, const uint8_t* __restrict__ w2, float* up,
                           Q81Block* xq2, unsigned* cnt, int n_ff) {
    using F = SmallTraits<Q80Block, 8>;
    constexpr int BPR = 64, ROWB = BPR * 34, IT = 2;
    __shared__ __align__(16) uint8_t sm[WPB][1][ROWB];
    __shared__ unsigned s_last;
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    int bx = int(blockIdx.x);
    const int nbl = n_ff / WPB;
    float* y = gate;
    if (bx >= nbl) { bx -= nbl; w = w2; y = up; }
    const int row0 = bx * WPB + warp;
    stage_rows<ROWB, 1>(sm[warp], w, row0, n_ff, lane);
    asm volatile("cp.async.commit_group;" ::: "memory");
    const int kqs = 2 * (lane & 3), bl = lane >> 2;
    struct XF { int u0, u1; float d1; };
    XF xs[4][IT][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int i = 0; i < IT; ++i) {
            const int b = 8 * v + bl + 32 * i;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const Q81Block* xb = x + std::size_t(j) * BPR + b;
                xs[v][i][j].u0 = reinterpret_cast<const int*>(xb->qs)[kqs];
                xs[v][i][j].u1 = reinterpret_cast<const int*>(xb->qs)[kqs + 1];
                xs[v][i][j].d1 = __low2float(xb->ds);
            }
        }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    float acc[4][1][NC] = {};
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int i = 0; i < IT; ++i) {
            const int b = 8 * v + bl + 32 * i;
            const F::W wv = F::load(reinterpret_cast<const Q80Block*>(&sm[warp][0][0]) + b, kqs);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                int sumi = 0;
                sumi = STRATA_DP4A(wv.v[0], xs[v][i][j].u0, sumi);
                sumi = STRATA_DP4A(wv.v[1], xs[v][i][j].u1, sumi);
                acc[v][0][j] += wv.d0 * xs[v][i][j].d1 * float(sumi);
            }
        }
    finish_rows<NC, 1>(acc, y, row0, n_ff, lane);
    __threadfence();
    __syncthreads();
    const int g = (bx * WPB) / 32;   // the 32-row group of this block (both matrices count into it)
    if (threadIdx.x == 0) {
        const unsigned old = atomicAdd(&cnt[g], 1u);
        s_last = (old == unsigned(2 * (32 / WPB)) - 1u);
        if (s_last) cnt[g] = 0;
    }
    __syncthreads();
    if (!s_last || warp != 0) return;
    __threadfence();
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const int i = j * n_ff + 32 * g + lane;
        const float gi = __ldcg(gate + i);
        const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), __ldcg(up + i));
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t q = q8_1_quant(xi, d, amax);
        xq2[i / Q8K].qs[i % Q8K] = q;
        if (i % Q8K == 0) xq2[i / Q8K].ds = q8_1_ds(d, sum);
    }
}
template <int WPB, int DWPB, int DRPW>
void shexp_fuse_fn(const Call& c) {
    const Data& d = *c.d;
    const int n_ff = d.c->n_out, N = d.c->n_in;
    if (N != 2048 || n_ff % 32 != 0 || c.T > 4) { ref_fn(c); return; }
    unsigned* cnt = d.cnt + size_t(c.i) * 64;
    const unsigned nb = unsigned(2 * n_ff / WPB);
    switch (c.T) {
    case 1: shf_kernel<1, WPB><<<nb, WPB * 32, 0, c.s>>>(c.w(), (const Q81Block*) c.xq(), c.y3(), c.w2(), c.y2(), (Q81Block*) d.xq2, cnt, n_ff); break;
    case 2: shf_kernel<2, WPB><<<nb, WPB * 32, 0, c.s>>>(c.w(), (const Q81Block*) c.xq(), c.y3(), c.w2(), c.y2(), (Q81Block*) d.xq2, cnt, n_ff); break;
    case 3: shf_kernel<3, WPB><<<nb, WPB * 32, 0, c.s>>>(c.w(), (const Q81Block*) c.xq(), c.y3(), c.w2(), c.y2(), (Q81Block*) d.xq2, cnt, n_ff); break;
    default: shf_kernel<4, WPB><<<nb, WPB * 32, 0, c.s>>>(c.w(), (const Q81Block*) c.xq(), c.y3(), c.w2(), c.y2(), (Q81Block*) d.xq2, cnt, n_ff); break;
    }
    q8w_run<DWPB, DRPW>(c.T, c.w3(), d.xq2, c.y(), n_ff, N, c.s);
}

// ---- Q5_K interleaved (IlQ5K): thread lane owns section v's block 2 v + lane / 16, ints from kqs = 2 (lane % 16); 8 blocks a row
template <int NC, int WPB, int RPW>
__launch_bounds__(WPB * 32)
__global__ void il5w_kernel(const uint8_t* __restrict__ w, const int* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y,
                            int n_in, int n_out) {
    using I = IlQ5K;
    using F = I::F;
    constexpr int ROWB = 8 * 176;
    __shared__ __align__(16) uint8_t sm[WPB][RPW][ROWB];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * WPB + warp) * RPW;
    stage_rows<ROWB, RPW>(sm[warp], w, row0, n_out, lane);
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    cp_wait_all();
    __syncwarp();
    const int kqs = F::kqs(lane), sub = lane / F::T;
    float acc[4][RPW][NC] = {};
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int kbx = 2 * v + sub;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const F::W wv = F::load(reinterpret_cast<const F::Block*>(&sm[warp][r][0]) + kbx, kqs);
            float o[NC];
            I::template apply<NC>(wv, x, kbx * F::KBY, kqs, o);
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[v][r][j] += o[j];
        }
    }
    finish_rows<NC, RPW>(acc, y, row0, n_out, lane);
}
template <int WPB, int RPW>
void il5w_fn(const Call& c) {
    if (c.T < 2 || c.T > 4 || c.n_in() != 2048) { ref_fn(c); return; }
    const Q81IlParts parts = q8_1_il_parts(c.xil(), c.n_in(), c.T);
    const unsigned nb = unsigned((c.n_out() + WPB * RPW - 1) / (WPB * RPW));
    const uint8_t* w = c.w();
    switch (c.T) {
    case 2: il5w_kernel<2, WPB, RPW><<<nb, WPB * 32, 0, c.s>>>(w, parts.bm, parts.d, c.y(), c.n_in(), c.n_out()); break;
    case 3: il5w_kernel<3, WPB, RPW><<<nb, WPB * 32, 0, c.s>>>(w, parts.bm, parts.d, c.y(), c.n_in(), c.n_out()); break;
    default: il5w_kernel<4, WPB, RPW><<<nb, WPB * 32, 0, c.s>>>(w, parts.bm, parts.d, c.y(), c.n_in(), c.n_out()); break;
    }
}

// ---- as il5w, with the activation fragments loaded once per section (not once per row), the min-dot (dot2, which depends on the
// activation only) done once per fragment and column, and the exact integer forms of P2 (i2f_small instead of I2F)
template <int NC, int WPB, int RPW, int MINB, bool PRE>
__launch_bounds__(WPB * 32, MINB)
__global__ void il5x_kernel(const uint8_t* __restrict__ w, const int* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y,
                            int n_in, int n_out) {
    using I = IlQ5K;
    using F = I::F;
    constexpr int ROWB = 8 * 176;
    __shared__ __align__(16) uint8_t sm[WPB][RPW][ROWB];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * WPB + warp) * RPW;
    stage_rows<ROWB, RPW>(sm[warp], w, row0, n_out, lane);
    asm volatile("cp.async.commit_group;" ::: "memory");
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    const int kqs = F::kqs(lane), sub = lane / F::T;
    const int bq8 = 2 * ((kqs / 2) / 4), xp = (kqs / 2) % 4;
    int u[PRE ? 4 : 1][4][NC];
    float d8[PRE ? 4 : 1][2][NC];
    if constexpr (PRE) {
#pragma unroll
        for (int v = 0; v < 4; ++v)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int b = (2 * v + sub) * F::KBY + bq8 + i;
                x.u(b, xp, u[v][2 * i]);
                x.u(b, xp + 4, u[v][2 * i + 1]);
                x.scales(b, d8[v][i]);
            }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    float acc[4][RPW][NC] = {};
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int kbx = 2 * v + sub;
        int uu[4][NC];
        float dd[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if constexpr (PRE) {
#pragma unroll
                for (int c = 0; c < NC; ++c) { uu[2 * i][c] = u[v][2 * i][c]; uu[2 * i + 1][c] = u[v][2 * i + 1][c]; dd[i][c] = d8[v][i][c]; }
            } else {
                const int b = kbx * F::KBY + bq8 + i;
                x.u(b, xp, uu[2 * i]);
                x.u(b, xp + 4, uu[2 * i + 1]);
                x.scales(b, dd[i]);
            }
        }
        int dot2[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c)
                dot2[i][c] = STRATA_DP4A(0x01010101, uu[2 * i][c], STRATA_DP4A(0x01010101, uu[2 * i + 1][c], 0));
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const F::W wv = F::load(reinterpret_cast<const F::Block*>(&sm[warp][r][0]) + kbx, kqs);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(wv.aux);
            const uint8_t* m = sc + 2;
            const float2 dm5f = __half22float2(wv.dm);
            int v0i[2], v1i[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int vl0i = (wv.vl[0] >> (4 * i)) & 0x0f0f0f0f;
                const int vl1i = (wv.vl[1] >> (4 * i)) & 0x0f0f0f0f;
                const int vh0i = ((wv.vh[0] >> i) << 4) & 0x10101010;
                const int vh1i = ((wv.vh[1] >> i) << 4) & 0x10101010;
                v0i[i] = vl0i | vh0i;
                v1i[i] = vl1i | vh1i;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int dot1 = STRATA_DP4A(v0i[i], uu[2 * i][c], STRATA_DP4A(v1i[i], uu[2 * i + 1][c], 0));
                    sumf_d += dd[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += dd[i][c] * i2f_small(dot2[i][c] * m[i] + kI2fMagic);
                }
                acc[v][r][c] += dm5f.x * sumf_d - dm5f.y * sumf_m;
            }
        }
    }
    finish_rows<NC, RPW>(acc, y, row0, n_out, lane);
}
template <int WPB, int RPW, int MINB, bool PRE>
void il5x_fn(const Call& c) {
    if (c.T < 2 || c.T > 4 || c.n_in() != 2048) { ref_fn(c); return; }
    const Q81IlParts parts = q8_1_il_parts(c.xil(), c.n_in(), c.T);
    const unsigned nb = unsigned((c.n_out() + WPB * RPW - 1) / (WPB * RPW));
    const uint8_t* w = c.w();
    switch (c.T) {
    case 2: il5x_kernel<2, WPB, RPW, MINB, PRE><<<nb, WPB * 32, 0, c.s>>>(w, parts.bm, parts.d, c.y(), c.n_in(), c.n_out()); break;
    case 3: il5x_kernel<3, WPB, RPW, MINB, PRE><<<nb, WPB * 32, 0, c.s>>>(w, parts.bm, parts.d, c.y(), c.n_in(), c.n_out()); break;
    default: il5x_kernel<4, WPB, RPW, MINB, PRE><<<nb, WPB * 32, 0, c.s>>>(w, parts.bm, parts.d, c.y(), c.n_in(), c.n_out()); break;
    }
}

// ---- persistent, software-pipelined il5x: a warp keeps NBUF - 1 rows of the next iterations' bytes in flight while it computes the
// current row; the activation fragments, their scales and the min-dots are loaded / computed once per warp.  Rows go to warps in
// a stride of the grid's warp count (every row is still one warp's, with il5x's arithmetic).
template <int NC, int WPB, int NBUF, int MINB>
__launch_bounds__(WPB * 32, MINB)
__global__ void il5p_kernel(const uint8_t* __restrict__ w, const int* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y,
                            int n_in, int n_out, int nwarps) {
    using I = IlQ5K;
    using F = I::F;
    constexpr int ROWB = 8 * 176;
    __shared__ __align__(16) uint8_t sm[WPB][NBUF][ROWB];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int gw = int(blockIdx.x) * WPB + warp;
    auto stage = [&](int buf, int row) {
        const uint8_t* g = w + std::size_t(row) * ROWB;
#pragma unroll
        for (int c = lane; c < ROWB / 16 + 31; c += 32)
            if (c < ROWB / 16) cp16(&sm[warp][buf][c * 16], g + c * 16);
    };
#pragma unroll
    for (int b = 0; b < NBUF - 1; ++b) {
        const int row = gw + b * nwarps;
        if (row < n_out) stage(b, row);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    const int kqs = F::kqs(lane), sub = lane / F::T;
    const int bq8 = 2 * ((kqs / 2) / 4), xp = (kqs / 2) % 4;
    int u[4][4][NC];
    float d8[4][2][NC];
    int dot2[4][2][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = (2 * v + sub) * F::KBY + bq8 + i;
            x.u(b, xp, u[v][2 * i]);
            x.u(b, xp + 4, u[v][2 * i + 1]);
            x.scales(b, d8[v][i]);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                dot2[v][i][c] = STRATA_DP4A(0x01010101, u[v][2 * i][c], STRATA_DP4A(0x01010101, u[v][2 * i + 1][c], 0));
        }
    for (int k = 0;; ++k) {
        const int row = gw + k * nwarps;
        if (row >= n_out) break;
        const int nr = gw + (k + NBUF - 1) * nwarps;
        if (nr < n_out) stage((k + NBUF - 1) % NBUF, nr);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group %0;" ::"n"(NBUF - 1) : "memory");
        __syncwarp();
        const uint8_t* srow = &sm[warp][k % NBUF][0];
        float acc[4][1][NC];
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kbx = 2 * v + sub;
            const F::W wv = F::load(reinterpret_cast<const F::Block*>(srow) + kbx, kqs);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(wv.aux);
            const uint8_t* m = sc + 2;
            const float2 dm5f = __half22float2(wv.dm);
            int v0i[2], v1i[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int vl0i = (wv.vl[0] >> (4 * i)) & 0x0f0f0f0f;
                const int vl1i = (wv.vl[1] >> (4 * i)) & 0x0f0f0f0f;
                const int vh0i = ((wv.vh[0] >> i) << 4) & 0x10101010;
                const int vh1i = ((wv.vh[1] >> i) << 4) & 0x10101010;
                v0i[i] = vl0i | vh0i;
                v1i[i] = vl1i | vh1i;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int dot1 = STRATA_DP4A(v0i[i], u[v][2 * i][c], STRATA_DP4A(v1i[i], u[v][2 * i + 1][c], 0));
                    sumf_d += d8[v][i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[v][i][c] * i2f_small(dot2[v][i][c] * m[i] + kI2fMagic);
                }
                float a = 0.0f;
                a += dm5f.x * sumf_d - dm5f.y * sumf_m;
                acc[v][0][c] = a;
            }
        }
        __syncwarp();   // every lane has read the buffer the next stage overwrites
        finish_rows<NC, 1>(acc, y, row, n_out, lane);
    }
}
template <int WPB, int NBUF, int BPS, int MINB>
void il5p_fn(const Call& c) {
    if (c.T < 2 || c.T > 4 || c.n_in() != 2048) { ref_fn(c); return; }
    const Q81IlParts parts = q8_1_il_parts(c.xil(), c.n_in(), c.T);
    const int nwarps = 82 * BPS * WPB;
    const unsigned nb = unsigned(82 * BPS);
    const uint8_t* w = c.w();
    switch (c.T) {
    case 2: il5p_kernel<2, WPB, NBUF, MINB><<<nb, WPB * 32, 0, c.s>>>(w, parts.bm, parts.d, c.y(), c.n_in(), c.n_out(), nwarps); break;
    case 3: il5p_kernel<3, WPB, NBUF, MINB><<<nb, WPB * 32, 0, c.s>>>(w, parts.bm, parts.d, c.y(), c.n_in(), c.n_out(), nwarps); break;
    default: il5p_kernel<4, WPB, NBUF, MINB><<<nb, WPB * 32, 0, c.s>>>(w, parts.bm, parts.d, c.y(), c.n_in(), c.n_out(), nwarps); break;
    }
}

// ---- Q6_K head (b6_mmvq_rows_kernel layout): thread lane of virtual warp v owns blocks v and v + 4, int lane; 8 blocks a row
template <int NC, int WPB, int RPW>
__launch_bounds__(WPB * 32)
__global__ void q6w_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* y, int n_out) {
    using XB = B6X<Q6KTraits>;
    constexpr int ROWB = 8 * 210, XS = 2048 / Q8K;
    __shared__ __align__(16) uint8_t sm[WPB][RPW][ROWB];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * WPB + warp) * RPW;
    stage_rows<ROWB, RPW>(sm[warp], w, row0, n_out, lane);
    cp_wait_all();
    __syncwarp();
    float acc[4][RPW][NC] = {};
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = v + 4 * i;
            XB::X xv[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) xv[j] = XB::xload(x + std::size_t(j) * XS + b * Q6KTraits::KBY, lane);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const XB::W wv = XB::wload(reinterpret_cast<const Q6KBlock*>(&sm[warp][r][0]) + b, lane);
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[v][r][j] += XB::dot(wv, xv[j]);
            }
        }
    finish_rows<NC, RPW>(acc, y, row0, n_out, lane);
}
template <int WPB, int RPW>
void q6w_fn(const Call& c) {
    if (c.n_in() != 2048) { ref_fn(c); return; }
    const unsigned nb = unsigned((c.n_out() + WPB * RPW - 1) / (WPB * RPW));
    const Q81Block* x = (const Q81Block*) c.xq();
    switch (c.T) {
    case 1: q6w_kernel<1, WPB, RPW><<<nb, WPB * 32, 0, c.s>>>(c.w(), x, c.y(), c.n_out()); break;
    case 2: q6w_kernel<2, WPB, RPW><<<nb, WPB * 32, 0, c.s>>>(c.w(), x, c.y(), c.n_out()); break;
    case 3: q6w_kernel<3, WPB, RPW><<<nb, WPB * 32, 0, c.s>>>(c.w(), x, c.y(), c.n_out()); break;
    default: q6w_kernel<4, WPB, RPW><<<nb, WPB * 32, 0, c.s>>>(c.w(), x, c.y(), c.n_out()); break;
    }
}


// bandwidth probe: streams the copy's weight bytes with 16-byte loads (4 independent loads a thread), no arithmetic; the ceiling for this size
template <int UNR>
__global__ void bwprobe_kernel(const uint4* __restrict__ p, size_t n16, unsigned* sink) {
    unsigned a = 0;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n16; i += stride * UNR) {
        uint4 v[UNR];
#pragma unroll
        for (int u = 0; u < UNR; ++u) v[u] = (i + u * stride < n16) ? __ldg(p + i + u * stride) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < UNR; ++u) a += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (a == 0x12345678u) *sink = a;
}
template <int GRID_PER_SM, int UNR>
void bwprobe_fn(const Call& c) {
    unsigned* sink = reinterpret_cast<unsigned*>(c.y3());
    bwprobe_kernel<UNR><<<82 * GRID_PER_SM, 256, 0, c.s>>>((const uint4*) c.w(), (c.d->wbytes / (c.d->c->kind == 3 ? 3 : 1)) / 16, sink);
}

const Var kVars[] = {
    {"bwprobe_4", 0x7, bwprobe_fn<4, 4>, "streaming-read ceiling, 82x4 blocks, 4 loads / thread"},
    {"bwprobe_8", 0x7, bwprobe_fn<8, 4>, "streaming-read ceiling, 82x8 blocks"},
    {"bwprobe_8u8", 0x7, bwprobe_fn<8, 8>, "streaming-read ceiling, 82x8 blocks, 8 loads / thread"},
    {"ref", 0xF, ref_fn, "production calls"},
    {"lib-pf3", 0x1, il_pf_fn<3>, "STRATA_MMVQ_IL_PF=3 (hoisted group loads, exact int forms)"},
    {"lib-pf4", 0x1, il_pf_fn<4>, "STRATA_MMVQ_IL_PF=4 (as 3, 5 blocks/SM)"},
    {"il5w_2x1", 0x1, il5w_fn<2, 1>, "Q5_K IL: staged rows, 2 warps x 1 row"},
    {"il5x_2x1", 0x1, il5x_fn<2, 1, 1, false>, "Q5_K IL: staged, shared x/min-dot, exact int forms; 2 warps x 1 row"},
    {"il5x_2x2", 0x1, il5x_fn<2, 2, 1, false>, "... 2 warps x 2 rows"},
    {"il5x_4x2", 0x1, il5x_fn<4, 2, 1, false>, "... 4 warps x 2 rows"},
    {"il5x_4x4", 0x1, il5x_fn<4, 4, 1, false>, "... 4 warps x 4 rows"},
    {"il5x_4x2p", 0x1, il5x_fn<4, 2, 1, true>, "... 4 warps x 2 rows, activation fragments preloaded"},
    {"il5p_2_3_3", 0x1, il5p_fn<2, 3, 3, 1>, "... 2 warps, 3 buffers, 3 blocks / SM"},
    {"il5p_2_3_4", 0x1, il5p_fn<2, 3, 4, 1>, "... 2 warps, 3 buffers, 4 blocks / SM"},
    {"il5p_2_4_4", 0x1, il5p_fn<2, 4, 4, 1>, "... 2 warps, 4 buffers, 4 blocks / SM"},
    {"il5p_4_3_2", 0x1, il5p_fn<4, 3, 2, 1>, "... 4 warps, 3 buffers, 2 blocks / SM"},
    {"il5p_2_2_8", 0x1, il5p_fn<2, 2, 8, 1>, "... 2 warps, 2 buffers, 8 blocks / SM"},
    {"il5p_1_3_8", 0x1, il5p_fn<1, 3, 8, 1>, "... 1 warp, 3 buffers, 8 blocks / SM"},
    {"il5p_1_3_12", 0x1, il5p_fn<1, 3, 12, 1>, "... 1 warp, 3 buffers, 12 blocks / SM"},
    {"il5p_4_2_3", 0x1, il5p_fn<4, 2, 3, 1>, "Q5_K IL persistent pipelined: 4 warps, 2 buffers, 3 blocks / SM"},
    {"il5p_4_2_4", 0x1, il5p_fn<4, 2, 4, 1>, "... 4 warps, 2 buffers, 4 blocks / SM"},
    {"il5p_4_3_3", 0x1, il5p_fn<4, 3, 3, 1>, "... 4 warps, 3 buffers, 3 blocks / SM"},
    {"il5p_2_2_6", 0x1, il5p_fn<2, 2, 6, 1>, "... 2 warps, 2 buffers, 6 blocks / SM"},
    {"il5p_2_3_6", 0x1, il5p_fn<2, 3, 6, 1>, "... 2 warps, 3 buffers, 6 blocks / SM"},
    {"il5p_4_3_4", 0x1, il5p_fn<4, 3, 4, 1>, "... 4 warps, 3 buffers, 4 blocks / SM"},
    {"il5x_2x2b6", 0x1, il5x_fn<2, 2, 6, false>, "... 2 warps x 2 rows, >= 6 blocks / SM"},
    {"il5x_4x1b4", 0x1, il5x_fn<4, 1, 4, false>, "... 4 warps x 1 row, >= 4 blocks / SM"},
    {"q8w_1x1", 0x2, q8w_fn<1, 1>, "Q8_0 staged rows, 1 warp x 1 row"},
    {"q8w_2x1", 0x2, q8w_fn<2, 1>, "Q8_0 staged rows, 2 warps x 1 row"},
    {"q8w_4x1", 0x2, q8w_fn<4, 1>, "Q8_0 staged rows, 4 warps x 1 row"},
    {"q8w_2x2", 0x2, q8w_fn<2, 2>, "Q8_0 staged rows, 2 warps x 2 rows"},
    {"q8w_4x2", 0x2, q8w_fn<4, 2>, "Q8_0 staged rows, 4 warps x 2 rows"},
    {"q8u_r1", 0x2, q8u_fn<1>, "Q8_0 production layout, unrolled hoisted loads, 1 row / block"},
    {"q8u_r2", 0x2, q8u_fn<2>, "Q8_0 production layout, unrolled hoisted loads, 2 rows / block"},
    {"shpair_u2", 0x8, shexp_pair_u_fn<2>, "shared expert: unrolled pair (2 rows), production swiglu / down"},
    {"shall_u2_2x1", 0x8, shexp_u_fn<2, 2, 1>, "shared expert: unrolled pair + staged down 2x1"},
    {"q6w_4x1", 0x4, q6w_fn<4, 1>, "Q6_K head: staged rows, 4 warps x 1 row"},
    {"q6w_4x2", 0x4, q6w_fn<4, 2>, "Q6_K head: staged rows, 4 warps x 2 rows"},
    {"q6w_8x1", 0x4, q6w_fn<8, 1>, "Q6_K head: staged rows, 8 warps x 1 row"},
    {"q6w_4x3", 0x4, q6w_fn<4, 3>, "Q6_K head: staged rows, 4 warps x 3 rows"},
    {"shpair_ref", 0x8, shexp_pair_fn<2, 1>, "shared expert: gate+up in one staged launch (2x1), production swiglu / down"},
    {"shall_2x1", 0x8, shexp_all_fn<2, 1>, "shared expert: staged pair + staged down, 2 warps x 1 row"},
    {"shall_4x1", 0x8, shexp_all_fn<4, 1>, "shared expert: staged pair + staged down, 4 warps x 1 row"},
    {"shfuse_2_2x1", 0x8, shexp_fuse_fn<2, 2, 1>, "shared expert: gate+up+swiglu+q8_1 in one launch (2 warps / block), staged down 2x1"},
    {"shfuse_1_2x1", 0x8, shexp_fuse_fn<1, 2, 1>, "... 1 warp / block"},
    {"shfuse_4_2x1", 0x8, shexp_fuse_fn<4, 2, 1>, "... 4 warps / block"},
    {"shall_1x1", 0x8, shexp_all_fn<1, 1>, "shared expert: staged pair + staged down, 1 warp x 1 row"},
};
// ---- VARIANTS-END


uint64_t hash_bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> r;
    size_t p = 0;
    while (p <= s.size()) {
        const size_t q = s.find(',', p);
        r.push_back(s.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return r;
}

void* dmalloc(size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    CK(cudaMemset(p, 0, bytes));
    CK(cudaDeviceSynchronize());   // the memset is on the legacy stream: finish it before a kernel on another stream fills p
    return p;
}

struct Opts {
    std::vector<std::string> cases, variants;
    std::vector<int> Ts{2};
    const char* save = nullptr;
    const char* check = nullptr;
    bool timing = true, verify = true, list = false;
    int runs = 3, replays = 100;
    double spacer_mib = 0;
};

void build_data(Data& d, const Case& c, cudaStream_t s) {
    d.c = &c;
    const int copies = c.ncopy;
    auto fill = [&](size_t bytes, int type, uint64_t seed) {
        uint8_t* p = (uint8_t*) dmalloc(bytes);
        k_fill<<<4096, 256, 0, s>>>(p, bytes / 8, seed);
        const int blk = type == 13 ? 176 : type == 14 ? 210 : 34;
        const int off0 = type == 14 ? 208 : 0, off1 = type == 13 ? 2 : -1;
        k_fix<<<2048, 256, 0, s>>>(p, bytes / blk, blk, off0, off1, seed * 31 + 7);
        return p;
    };
    const size_t b0 = bytes_of(c.type, c.n_in, c.n_out);
    d.wbytes = b0;
    for (int i = 0; i < copies; ++i) {
        d.w.push_back(fill(b0, c.type, 1000 + 17 * i));
        if (c.kind == 3) {
            d.w2.push_back(fill(b0, c.type, 5000 + 17 * i));
            d.w3.push_back(fill(bytes_of(8, c.n_out, c.n_in), 8, 9000 + 17 * i));
        }
    }
    if (c.kind == 3) d.wbytes = 2 * b0 + bytes_of(8, c.n_out, c.n_in);
    d.out_floats = c.kind == 3 ? c.n_in : c.n_out;
    // activations: gaussian-ish floats
    std::vector<float> hx(size_t(kMaxT) * c.n_in);
    uint64_t st = 12345;
    for (auto& v : hx) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        const float u1 = float((st >> 40) + 1) / 16777217.0f;
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        const float u2 = float((st >> 40) + 1) / 16777217.0f;
        v = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
    }
    CK(cudaMalloc((void**) &d.x, hx.size() * 4));
    CK(cudaMemcpy(d.x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    for (int T = 1; T <= kMaxT; ++T) {
        d.xq[T] = dmalloc(native_q8_1_bytes(c.n_in, T));
        native_quantize_q8_1(d.x, d.xq[T], c.n_in, T, s);
        if (T >= 2) {
            d.xil[T] = dmalloc(native_q8_1_il_bytes(c.n_in, T));
            native_q8_1_interleave(d.xq[T], d.xil[T], c.n_in, T, s);
        }
    }
    d.y = (float*) dmalloc(size_t(copies) * kMaxT * d.out_floats * 4);
    d.y2 = (float*) dmalloc(size_t(copies) * kMaxT * c.n_out * 4);
    d.y3 = (float*) dmalloc(size_t(copies) * kMaxT * c.n_out * 4);
    if (c.kind == 3) {
        d.xq2 = dmalloc(native_q8_1_bytes(c.n_out, kMaxT));
        d.xil2 = dmalloc(native_q8_1_il_bytes(c.n_out, kMaxT));
        d.cnt = (unsigned*) dmalloc(size_t(copies) * 64 * 4);
    }
    CK(cudaStreamSynchronize(s));
}

__global__ void k_empty() {}
__global__ void k_spacer(const uint4* p, size_t n, unsigned* sink) {
    unsigned a = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        a += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) *sink = a;
}

struct Timer {
    cudaStream_t s;
    cudaEvent_t e0, e1;
    Timer() {
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
    }
    template <class F>
    cudaGraphExec_t capture(F&& body) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        body();
        CK(cudaStreamEndCapture(s, &g));
        cudaGraphExec_t ge;
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));
        return ge;
    }
    // ms per replay
    double replay(cudaGraphExec_t ge, int replays) {
        for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        CK(cudaEventRecord(e0, s));
        for (int i = 0; i < replays; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / replays;
    }
};

int run(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--list") o.list = true;
        else if (a == "--case") o.cases = split(next());
        else if (a == "--variant") o.variants = split(next());
        else if (a == "--T") { o.Ts.clear(); for (auto& t : split(next())) o.Ts.push_back(std::atoi(t.c_str())); }
        else if (a == "--save") o.save = next();
        else if (a == "--check") o.check = next();
        else if (a == "--no-timing") o.timing = false;
        else if (a == "--no-check") o.verify = false;
        else if (a == "--runs") o.runs = std::atoi(next());
        else if (a == "--replays") o.replays = std::atoi(next());
        else if (a == "--spacer") o.spacer_mib = std::atof(next());
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    if (o.list) {
        std::printf("cases:\n");
        for (const Case& c : kCases)
            std::printf("  %-8s type %2d  %5d -> %6d  copies %2d  calls/window %3d  kind %d\n", c.name, c.type, c.n_in, c.n_out, c.ncopy, c.calls, c.kind);
        std::printf("variants:\n");
        for (const Var& v : kVars) std::printf("  %-14s kinds 0x%x  %s\n", v.name, v.kinds, v.what);
        return 0;
    }
    CK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    const std::vector<std::string> applied = strata::core::apply_nv_defaults(
        prop.major * 10 + prop.minor == 86 ? 8 : prop.major, prop.major * 10 + prop.minor == 86 ? 6 : prop.minor, prop.totalGlobalMem);
    std::printf("env: nv_defaults:");
    for (const auto& n : applied) std::printf(" %s=%s", n.c_str(), std::getenv(n.c_str()));
    std::printf("\n");

    auto wanted = [](const std::vector<std::string>& l, const char* n) {
        if (l.empty()) return true;
        for (auto& s : l) if (s == n) return true;
        return false;
    };
    std::vector<const Var*> vars;   // ref first
    for (const Var& v : kVars) if (std::string(v.name) == "ref") vars.push_back(&v);
    for (const Var& v : kVars) if (std::string(v.name) != "ref" && wanted(o.variants, v.name)) vars.push_back(&v);

    cudaStream_t cs;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    Timer tm;
    std::map<std::string, std::string> saved;
    if (o.check) {
        FILE* f = std::fopen(o.check, "r");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", o.check); return 1; }
        char key[256], val[64];
        while (std::fscanf(f, "%255s %63s", key, val) == 2) saved[key] = val;
        std::fclose(f);
    }
    FILE* sf = o.save ? std::fopen(o.save, "w") : nullptr;
    int fails = 0;
    unsigned* sink = (unsigned*) dmalloc(16);
    void* spacer = nullptr;
    const size_t spacer_bytes = size_t(o.spacer_mib * 1048576.0) & ~size_t(15);
    if (spacer_bytes) spacer = dmalloc(spacer_bytes);

    // per-node overhead of this graph shape: N empty kernels
    double empty_us = 0;
    {
        cudaGraphExec_t ge = tm.capture([&] { for (int i = 0; i < 40; ++i) k_empty<<<1, 32, 0, tm.s>>>(); });
        empty_us = 1000.0 * tm.replay(ge, 200) / 40;
        CK(cudaGraphExecDestroy(ge));
    }
    std::printf("empty kernel node in a graph chain: %.2f us\n", empty_us);
    std::printf("%-8s %2s %-14s %9s %8s %7s %9s  %s\n", "case", "T", "variant", "us/call", "GB/s", "%floor", "ms/window", "bitwise");

    for (const Case& c : kCases) {
        if (!wanted(o.cases, c.name)) continue;
        Data d;
        build_data(d, c, cs);
        std::vector<float> ref_out, var_out;
        for (int T : o.Ts) {
            // ---- outputs of every variant against ref (all copies)
            const size_t per_copy = size_t(kMaxT) * d.out_floats;
            const size_t n_cmp = size_t(c.ncopy) * per_copy;
            std::vector<std::vector<float>> outs(vars.size());
            for (size_t vi = 0; vi < vars.size(); ++vi) {
                const Var& v = *vars[vi];
                if (!(v.kinds & (1u << c.kind))) continue;
                CK(cudaMemsetAsync(d.y, 0xFF, n_cmp * 4, cs));
                CK(cudaMemsetAsync(d.y2, 0, size_t(c.ncopy) * kMaxT * c.n_out * 4, cs));
                CK(cudaMemsetAsync(d.y3, 0, size_t(c.ncopy) * kMaxT * c.n_out * 4, cs));
                try {
                    for (int i = 0; i < c.ncopy; ++i) v.fn(Call{&d, T, i, cs});
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "%s/%s T=%d: %s\n", c.name, v.name, T, e.what());
                    outs[vi].clear();
                    continue;
                }
                CK(cudaGetLastError());
                CK(cudaStreamSynchronize(cs));
                outs[vi].resize(n_cmp);
                CK(cudaMemcpy(outs[vi].data(), d.y, n_cmp * 4, cudaMemcpyDeviceToHost));
            }
            for (size_t vi = 0; vi < vars.size(); ++vi) {
                const Var& v = *vars[vi];
                if (!(v.kinds & (1u << c.kind)) || outs[vi].empty()) continue;
                // bitwise: only the first T columns of each copy are written
                std::string status = "ref";
                size_t bad = 0, nonfinite = 0;
                for (int i = 0; i < c.ncopy; ++i)
                    for (int t = 0; t < T; ++t)
                        for (size_t j = 0; j < d.out_floats; ++j) {
                            const size_t k = size_t(i) * per_copy + size_t(t) * d.out_floats + j;
                            if (!std::isfinite(outs[vi][k])) {
                                if (nonfinite++ < 3 && std::getenv("MKD_DEBUG"))
                                    std::printf("  nonfinite %s/%s copy %d tok %d row %zu = %08x\n", c.name, v.name, i, t, j, *(unsigned*) &outs[vi][k]);
                            }
                            if (vi != 0 && std::memcmp(&outs[vi][k], &outs[0][k], 4) != 0) ++bad;
                        }
                if (vi != 0) status = bad ? "DIFF(" + std::to_string(bad) + ")" : "ok";
                if (std::strncmp(v.name, "bwprobe", 7) == 0) { status = "probe"; bad = 0; }
                if (nonfinite) status += " nonfinite(" + std::to_string(nonfinite) + ")";
                if (bad) ++fails;
                // file hashes (per copy)
                for (int i = 0; i < c.ncopy; ++i) {
                    uint64_t h = 1469598103934665603ull;
                    for (int t = 0; t < T; ++t)
                        h ^= hash_bytes(&outs[vi][size_t(i) * per_copy + size_t(t) * d.out_floats], d.out_floats * 4) + 0x9E37 * (t + 1);
                    char key[128], val[32];
                    std::snprintf(key, sizeof key, "%s/T%d/%d", c.name, T, i);
                    std::snprintf(val, sizeof val, "%016llx", (unsigned long long) h);
                    if (sf && vars.size() == 1 + 0) std::fprintf(sf, "%s %s\n", key, val);
                    if (sf && vars.size() >= 2 && vi == vars.size() - 1) std::fprintf(sf, "%s %s\n", key, val);
                    if (o.check && (vi == vars.size() - 1)) {
                        auto it = saved.find(key);
                        if (it == saved.end()) { std::printf("check: no entry %s\n", key); ++fails; }
                        else if (it->second != val) { std::printf("check: %s differs from the file\n", key); ++fails; }
                    }
                }
                if (!o.verify && vi != 0) status = "unchecked";
                // ---- timing
                if (o.timing) {
                    std::vector<double> us;
                    for (int r = 0; r < o.runs; ++r) {
                        cudaGraphExec_t ge = tm.capture([&] {
                            for (int i = 0; i < c.ncopy; ++i) {
                                v.fn(Call{&d, T, i, tm.s});
                                if (spacer) k_spacer<<<82 * 4, 256, 0, tm.s>>>((const uint4*) spacer, spacer_bytes / 16, sink);
                            }
                        });
                        double ms = tm.replay(ge, o.replays);
                        CK(cudaGraphExecDestroy(ge));
                        if (spacer) {
                            cudaGraphExec_t g2 = tm.capture([&] {
                                for (int i = 0; i < c.ncopy; ++i) k_spacer<<<82 * 4, 256, 0, tm.s>>>((const uint4*) spacer, spacer_bytes / 16, sink);
                            });
                            ms -= tm.replay(g2, o.replays);
                            CK(cudaGraphExecDestroy(g2));
                        }
                        us.push_back(1000.0 * ms / c.ncopy);
                    }
                    std::sort(us.begin(), us.end());
                    const double best = us.front(), med = us[us.size() / 2];
                    const double gbs = double(d.wbytes) / (best * 1e3);
                    const double floor_us = double(d.wbytes) / 936e3;
                    std::printf("%-8s %2d %-14s %9.2f %8.0f %6.0f%% %9.3f  %s   (med %.2f, floor %.2f us)\n", c.name, T, v.name, best, gbs,
                                100.0 * floor_us / best, best * c.calls / 1000.0, status.c_str(), med, floor_us);
                } else {
                    std::printf("%-8s %2d %-14s %9s %8s %7s %9s  %s\n", c.name, T, v.name, "-", "-", "-", "-", status.c_str());
                }
                std::fflush(stdout);
            }
        }
        // free
        for (auto* p : d.w) cudaFree(p);
        for (auto* p : d.w2) cudaFree(p);
        for (auto* p : d.w3) cudaFree(p);
        cudaFree(d.x); cudaFree(d.y); cudaFree(d.y2); cudaFree(d.y3);
        for (int T = 1; T <= kMaxT; ++T) { cudaFree(d.xq[T]); cudaFree(d.xil[T]); }
        cudaFree(d.xq2); cudaFree(d.xil2); cudaFree(d.cnt);
    }
    if (sf) std::fclose(sf);
    std::printf(fails ? "FAILED (%d)\n" : "ok\n", fails);
    return fails ? 1 : 0;
}
}  // namespace mkd
}  // namespace strata::kernels

int main(int argc, char** argv) { return strata::kernels::mkd::run(argc, argv); }
