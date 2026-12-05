// src/kernels/cuda/fused_gr_one.cu - see fused_gr_read_one in include/strata/kernels/fused_gr.hpp.
//
// The Q8_0 hyper-connection read (gr_down_q8_fast_kernel<T, 4, true> + gr_up_q8_tc_kernel<T> in fused_gr.cu) as ONE launch with one CTA per
// multiprocessor: tests/cuda/mk_hc_bench.cu's variant v4, bitwise those two kernels' outputs (16.8 -> 14.6 us per read at T = 2 on an RTX 3090).
// Compiled geometry n_embd 2048, hc 4, hc_lr 256 (q4_lite), 1..4 tokens, CUDA only.
#include "strata/core/geometry.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // the q8_1 store below divides as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/fused_gr.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>

#if !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "s26_tsum.cuh"
#include "strata/kernels/q8_1_finite.hpp"

namespace strata::kernels {
namespace {

constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;
constexpr int HC = (int) strata::core::kCompiledGeometry.hc;
constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;
constexpr bool kGeomOk = N == 2048 && HC == 4 && LR == 256;
constexpr int D = N * HC, PR = LR + HC;
constexpr int Q8B = 34;
constexpr int kMaxT = 4;
constexpr int kSets = 16;   // counter sets, one per scratch buffer (reads on one buffer are serialized, so they share a set)
constexpr int KC = 1024, NKC = D / KC, CPS = N / KC, SPB = KC / 128, NB_UP = LR / 32, UP8_COLS = 8, UP8_BLOCKS = N / UP8_COLS;
constexpr int RG_ = LR / 32;                // 8 row groups of 32 down rows (+1: the inject rows)
constexpr int ROWSEG = KC / 32 * Q8B;       // 1088 B: one row's chunk of Q8_0 blocks (16-byte aligned)
static_assert(ROWSEG % 16 == 0 && (D / 32 * Q8B) % 16 == 0, "16-byte aligned Q8_0 row segments");

struct GrOne {
    FusedGrArgs a[kMaxT];
};

// Cross-CTA counters, one set of 32: [0, 9) the row groups' arrivals, 16 = row groups published, 17 = CTAs done.  Zero at load; the kernel leaves them zero.
__device__ unsigned g_hc_one_cnt[kSets * 32];

// x*x + y*y + z*z + w*w with the contraction written out.  The plain expression is contracted by the compiler, and which of the first two products stays a
// separate multiply differs between kernel instantiations: gr_down_q8_fast_kernel keeps x*x for T = 1 and y*y for T >= 2 (found by bitwise comparison at
// T = 1..4).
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
__device__ __forceinline__ uint32_t ld16s(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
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
template <int N_> __device__ __forceinline__ void cp_async_wait_n() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N_)); }
__device__ __forceinline__ void mma_s8(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// The whole read in ONE launch of one CTA per multiprocessor (1024 threads): down units (72 CTAs), last-CTA reduction per row group (as v3), then a
// spin on the counter of published row groups, then the up units (4 per CTA, a warp group of 8 warps each).  Every CTA issues its down weights AND its up
// weights as cp.async at the start, so the up projection's 2.2 MB streams while the down projection computes.  Needs all CTAs resident (grid <= SM count,
// 1 CTA / SM): the down units are the CTAs 0..71, the spinning CTAs wait only on them.
struct OneQ81 { half2 ds; int8_t qs[32]; };

// Q (perf-3090 STRATA_HC_QONE): the up units are dealt four consecutive ones to a CTA (units 4 b .. 4 b + 3 of CTA b < 64, the 32 columns of one
// q8_1 block), and the CTA quantizes its block after the up epilogue - native_quantize_q8_1_kernel's arithmetic - writing the interleaved
// copy too when asked.  Each unit's own arithmetic is unchanged.
template <int T, bool Q>
__global__ void __launch_bounds__(1024, 1) hc_one_kernel(GrOne m, float* __restrict__ part, float* __restrict__ ssg9, int cset,
                                                         int8_t* __restrict__ lo_q_g, float* __restrict__ lo_d_g) {
    unsigned* const cnt = g_hc_one_cnt + cset * 32;
    constexpr int P = s26ts::pow2_ceil(T);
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
    __shared__ float qv[Q ? T : 1][Q ? 32 : 1];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int G = gridDim.x;
    const bool has_dn = blockIdx.x < NDN;
    const int rg = blockIdx.x % (RG_ + 1), kc = blockIdx.x / (RG_ + 1), c = kc / CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;   // else the inject rows are Q8_0 like the down rows
    const bool has_row = has_dn && (inj ? warp < HC : true);
    const int row0 = inj ? warp : rg * 32 + warp;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = s26ts::tsum_token<P>(lane);
    const bool owner = lane == s26ts::tsum_lane<P>(tk) && tk < T;
    // this thread's up unit (warp group g)
    const int g = warp >> 3, tg = t & 255, wg = warp & 7;
    const int u_unit = Q ? (int) blockIdx.x * 4 + g : blockIdx.x + G * g;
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
            const FusedGrArgs& a = m.a[k_];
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
        const FusedGrArgs& a = m.a[ep_tk];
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
        if (!inj_bf16) {
            const uint8_t* src = (inj ? m.a[0].q8_inject : m.a[0].q8_down) + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * ROWSEG;
            for (int j = lane; j < ROWSEG / 16; j += 32) cp_async16(wq + (size_t) warp * ROWSEG + j * 16, src + j * 16);
        } else {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(m.a[0].w_inject) + (size_t) warp * D * 2 + (size_t) kc * KC * 2;
            for (int j = lane; j < KC * 2 / 16; j += 32) cp_async16(wq + (size_t) warp * (KC * 2) + j * 16, src + j * 16);
        }
    }
    cp_async_commit();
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
        const float v = s26ts::tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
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
        const uint8_t* rowp = wq + (size_t) warp * (inj_bf16 ? KC * 2 : ROWSEG);
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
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
        const float v = s26ts::tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * NKC + kc) * PR + prow] = v;
    }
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
        const float mv = sum / (float) HC;
        m.a[kk].mixed[d0 + col] = mv;
        if constexpr (Q) qv[kk][g * UP8_COLS + col] = mv;
    }
    if constexpr (Q) {
        __syncthreads();
        if (warp < T && blockIdx.x < UP8_BLOCKS / 4) {
            const float xi = qv[warp][lane];
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float dq = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, dq, amax);
            OneQ81* y = reinterpret_cast<OneQ81*>(m.a[warp].q8_one) + blockIdx.x;
            y->qs[lane] = q;
            const half2 ds = q8_1_ds(dq, sum);
            if (lane == 0) y->ds = ds;
            if (m.a[0].q8_il_bm != nullptr) {   // native_quantize_q8_1_il_kernel's copy: b = block, c = column (token)
                unsigned v = unsigned(uint8_t(q)) << (8 * (lane & 3));
                v |= __shfl_xor_sync(0xffffffffu, v, 1);
                v |= __shfl_xor_sync(0xffffffffu, v, 2);
                const int cp = m.a[0].q8_il_cp, b = blockIdx.x, pp = lane >> 2;
                if ((lane & 3) == 0) {
                    m.a[0].q8_il_bm[(size_t(b) * 8 + pp) * cp + warp] = int(v);
                    m.a[0].q8_il_pm[(size_t(pp) * (N / 32) + b) * cp + warp] = int(v);
                }
                if (lane == 0) m.a[0].q8_il_dl[size_t(b) * cp + warp] = __low2float(ds);
            }
        }
    }
    // 8. reset the counters for the next launch (the last CTA out)
    if (t == 0) {
        const unsigned prev = atomicAdd(cnt + 17, 1u);
        if (prev == (unsigned) (G - 1)) {
            atomicExch(cnt + 16, 0u);
            atomicExch(cnt + 17, 0u);
        }
    }
}

template <int T>
constexpr size_t smem_bytes() {
    constexpr size_t US = UP8_COLS * NB_UP * Q8B;
    return 32 * ROWSEG + (size_t) T * KC * 4 + 4 * 4 * US + 8 * LR + 8 * NB_UP * 4 + 4 * T * HC * 4 + 256;
}

// Once per device and token count: the shared memory opt-in, and one resident CTA per multiprocessor on enough multiprocessors for the down units.
template <int T, bool Q>
bool one_ready(int dev, int* sms) {
    static_assert(smem_bytes<T>() <= 99 * 1024, "smem");
    static int state[64] = {};
    static int sm_n[64] = {};
    if (dev < 0 || dev >= 64) return false;
    if (state[dev] == 0) {
        int occ = 0;
        const bool ok = cudaFuncSetAttribute(hc_one_kernel<T, Q>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes<T>()) == cudaSuccess &&
                        cudaDeviceGetAttribute(&sm_n[dev], cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hc_one_kernel<T, Q>, 1024, smem_bytes<T>()) == cudaSuccess && occ >= 1 &&
                        sm_n[dev] >= (RG_ + 1) * NKC;
        if (!ok) (void) cudaGetLastError();
        state[dev] = ok ? 1 : -1;
    }
    *sms = sm_n[dev];
    return state[dev] > 0;
}

template <int T, bool Q>
bool launch_one(const FusedGrArgs* a, float* scratch, int cset, cudaStream_t st) {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (!one_ready<T, Q>(dev, &sms)) return false;
    GrOne m;
    for (int t = 0; t < T; ++t) m.a[t] = a[t];
    // the scratch (T * hc * n_embd floats, as the two-kernel read's): part [T][NKC][PR], the row groups' sums of squares, the low-rank codes and scales
    float* part = scratch;
    float* ssg9 = part + (size_t) T * NKC * PR;
    int8_t* lo_q_g = reinterpret_cast<int8_t*>(ssg9 + (size_t) (RG_ + 1) * T * NKC);
    float* lo_d_g = reinterpret_cast<float*>(lo_q_g + (size_t) T * LR);
    hc_one_kernel<T, Q><<<sms, 1024, smem_bytes<T>(), st>>>(m, part, ssg9, cset, lo_q_g, lo_d_g);
    return true;
}

}  // namespace

bool fused_gr_read_one(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream) {
    if constexpr (!kGeomOk) {
        (void) a; (void) n_tok; (void) xn_scratch; (void) stream;
        return false;
    } else {
        static const bool on = [] { const char* e = std::getenv("STRATA_HC_ONE"); return e == nullptr || e[0] != '0'; }();
        if (!on || n_tok < 1 || n_tok > kMaxT || xn_scratch == nullptr) return false;
        const bool q1 = a[0].q8_one != nullptr;   // STRATA_HC_QONE: every token has its image destination or none does
        for (int t = 0; t < n_tok; ++t)
            if ((a[t].q8_one != nullptr) != q1) return false;
        for (int t = 0; t < n_tok; ++t)   // the case the kernel is built for: BF16 or Q8_0 inject rows, Q8_0 down / up, no q8_1 image
            if ((a[t].w_inject == nullptr && a[t].q8_inject == nullptr) || a[t].inject_out == nullptr || a[t].q8_down == nullptr || a[t].q8_up == nullptr ||
                a[t].q8_mixed != nullptr)
                return false;
        static std::mutex mu;
        static const float* keys[kSets] = {};
        int cset = -1;
        {
            std::lock_guard<std::mutex> lock(mu);
            for (int i = 0; i < kSets && cset < 0; ++i)
                if (keys[i] == xn_scratch) cset = i;
            for (int i = 0; i < kSets && cset < 0; ++i)
                if (keys[i] == nullptr) { keys[i] = xn_scratch; cset = i; }
        }
        if (cset < 0) return false;
        cudaStream_t st = (cudaStream_t) stream;
        if (q1) {
            switch (n_tok) {
                case 1: return launch_one<1, true>(a, xn_scratch, cset, st);
                case 2: return launch_one<2, true>(a, xn_scratch, cset, st);
                case 3: return launch_one<3, true>(a, xn_scratch, cset, st);
                default: return launch_one<4, true>(a, xn_scratch, cset, st);
            }
        }
        switch (n_tok) {
            case 1: return launch_one<1, false>(a, xn_scratch, cset, st);
            case 2: return launch_one<2, false>(a, xn_scratch, cset, st);
            case 3: return launch_one<3, false>(a, xn_scratch, cset, st);
            default: return launch_one<4, false>(a, xn_scratch, cset, st);
        }
    }
}

}  // namespace strata::kernels
#else
namespace strata::kernels {
bool fused_gr_read_one(const FusedGrArgs*, int, float*, void*) { return false; }
}  // namespace strata::kernels
#endif
