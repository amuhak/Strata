// src/kernels/cuda/mk_moe_fused.cu - see include/strata/kernels/mk_moe_fused.hpp.
//
// This file is compiled WITHOUT --use_fast_math (router_top10.cu, iq_kernels.cu, elementwise.cu, verify_kernels.cu and s2_expert_grouped.cu are
// too), but the kernels it replaces in native_bf16.cu (router dot) and native_moe.cu (combine) are compiled WITH it: their float adds, multiplies
// and FMAs are the FTZ forms.  Those operations are spelled as inline PTX (*_ftz) below so every value is bit for bit the replaced kernel's.
#include "strata/kernels/mk_moe_fused.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

#if !defined(__HIPCC__)
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace strata::kernels {

#if !defined(__HIPCC__)
#ifndef MK_FRONT_ROWS
#define MK_FRONT_ROWS 2
#endif

namespace {

constexpr int kN = (int) core::kCompiledGeometry.n_embd;
constexpr int kNE = (int) core::kCompiledGeometry.n_expert;
constexpr int kK = (int) core::kCompiledGeometry.n_expert_used;
constexpr bool kGeomOk = kNE == 256 && kN % 512 == 0 && kK >= 1 && kK <= 8;
constexpr int kMaxT = (32 / kK) < 4 ? (32 / kK) : 4;   // plan entries fit one warp, at most 4 tokens
constexpr int kTailMaxT = 8;                                                                // mk_tail scans plan dst[] in 32-lane chunks up to 8 tokens
constexpr int kRows = MK_FRONT_ROWS;                                                        // router rows per logits block
constexpr int kHelpers = 16;                                                                // the last arrivals of the logits blocks, who do the rest
constexpr uint32_t kFull = 0xffffffffu;

// ---- FTZ arithmetic of the --use_fast_math translation units (FFMA.FTZ / FADD.FTZ / FMUL.FTZ)
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
    float r;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
    float r;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float mul_ftz(float a, float b) {
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
// mmvf_warp_sum (native_bf16.cu)
__device__ __forceinline__ float warp_sum_ftz(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = add_ftz(v, __shfl_xor_sync(kFull, v, off, 32));
    return v;
}

__device__ __forceinline__ uint32_t ld_vol_u32(const uint32_t* p) { return *(const volatile uint32_t*) p; }

// STRATA_MK_FRONT2 (default on; the kernels' template flag LL): the logits reach the helpers without a fence / atomic / counter between them.
// A logit travels as one 64-bit word {launch flag, float bits}: a single-copy-atomic store, so the reader that sees the flag has the value, with no
// fence, atomic or counter between the writer and the reader (the flag is the launch number + 1; the last helper bumps cnt[2] when it is done).
__device__ __forceinline__ void st_pk(unsigned long long* p, float v, uint32_t flag) {
    const unsigned long long x = ((unsigned long long) flag << 32) | __float_as_uint(v);
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(x) : "memory");
}
__device__ __forceinline__ unsigned long long ld_pk(const unsigned long long* p) {
    unsigned long long x;
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(x) : "l"(p) : "memory");
    return x;
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(kFull, v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(kFull, v, off));
    return v;
#endif
}
__device__ __forceinline__ uint32_t warp_min_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(kFull, v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = min(v, __shfl_xor_sync(kFull, v, off));
    return v;
#endif
}

struct Q81 {   // block_q8_1 (ggml-common.h): 36 bytes per 32 values
    __half2 ds;
    int8_t qs[32];
};

struct FrontArgs {
    const float* x;
    const uint16_t* w;
    unsigned char* xq;
    void* logits;       // workspace: [4][NE]: LL: 64-bit packets {flag, logit}; else floats
    double* ex;         // workspace: [4][NE]
    double* part;       // workspace: [4][kHelpers] partial sums of the helpers' exponentials
    uint32_t* cnt;      // workspace: [0] logits blocks done (not LL), [1] helpers done, [2] launch number (the logits flag, LL)
    int32_t* ids;
    float* wts;
    const int32_t* res;
    const unsigned char* cache_base;
    const unsigned long long* slot_off;
    long long blob;
    int32_t* plan;
    long long capx;
    float* x_out;
    int32_t* ids_out;
    uint32_t* seq;
    uint32_t* skip;
    uint32_t skip_value;
    int fence_after;
};

// inv = (float) (1.0 / S) for S the serial ascending double sum of the exponentials, when `tot` (the same terms summed in any order, relative
// difference below 2^-43) pins it: q ~ 1/tot to 2^-45 (a float reciprocal and one Newton step), and the whole real interval q (1 +- 2^-39) lies
// inside the float rounding cell of (float) q, which then is (float) (1.0 / S) as the double division would round it.  Otherwise false: the
// caller sums serially (router_top10_fast_kernel's own bracket test takes the same two roads, with the same results).
__device__ __forceinline__ bool inv_from_tot(const double tot, float& inv) {
    if (!(tot >= 1.0 && tot < 1e30)) return false;   // also NaN
    const double x0 = (double) __frcp_rn((float) tot);
    const double e = __fma_rn(-tot, x0, 1.0);
    const double q = __fma_rn(x0, e, x0);
    const float f = (float) q;
    const double d = q - (double) f;
    const uint32_t fb = __float_as_uint(f);
    const double hu = __longlong_as_double((long long) (((fb >> 23) & 0xffu) + (1023u - 127u - 24u)) << 52);   // half an ulp of f
    const double dist = d >= 0.0 ? hu - d : ((fb & 0x7fffffu) == 0u ? 0.5 * hu : hu) + d;                         // to the nearer cell boundary
    if (!(dist > q * 0x1p-39)) return false;
    inv = f;
    return true;
}

// router_top10_fast_kernel's selection loop as written there (one warp, 8 probabilities per lane): the path for any row holding a NaN
// (or negative) probability, which the integer-key selection below does not cover.
template <int NE, int K>
__device__ __forceinline__ void select_original(const float (&pv)[NE / 32], int lane, int& nsel, float& my_w, int& my_id) {
    constexpr int PER = NE / 32;
    unsigned live = (1u << PER) - 1u;
    my_w = 0.0f;
    my_id = 0;
    nsel = 0;
    for (int i = 0; i < K; ++i) {
        float bv = -INFINITY;
        int bi = NE;
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (((live >> j) & 1u) && pv[j] > bv) { bv = pv[j]; bi = lane + 32 * j; }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(kFull, bv, off);
            const int oi = __shfl_xor_sync(kFull, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi >= NE) break;
        if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
        if (lane == i) { my_w = bv; my_id = bi; }
        nsel = i + 1;
    }
}

template <int NT, int N, int NE, int K, int ROWS, bool LL>
__global__ void __launch_bounds__(256) mk_front_kernel(const FrontArgs a) {
    static_assert(NE == 256, "one expert per thread of a 256-thread block");
    static_assert(N % 512 == 0, "the router row is read in whole passes of 256 bf16 pairs");
    static_assert(NT >= 1 && NT * K <= 32 && NT <= 4 && K >= 1, "the plan's entries are one warp");
    static_assert(NT * (N / 32) <= 6 * (NE / ROWS - kHelpers), "the early blocks (a warp each) quantize x");
    constexpr int NB = NE / ROWS;         // logits blocks: ROWS router rows each
    constexpr int M = kHelpers;
    constexpr int PER = NE / M;           // experts per helper and token
    constexpr int PASSES = N / 512;
    constexpr int LPL = NE / 32;          // probabilities per lane
    static_assert(NT * PER <= 256 && PER == 16, "");

    __shared__ float s_part[ROWS][NT][8];
    __shared__ uint32_t s_ticket, s_ticket2;
    __shared__ int32_t s_res[NE];
    __shared__ unsigned long long s_ptr[NE];
    __shared__ float s_l[NT][NE];
    __shared__ float s_red[NT][8];
    __shared__ float s_mx[NT];
    __shared__ double s_ex[NT][NE];
    __shared__ int32_t s_ids[NT * K];
    __shared__ int s_any;
    __shared__ uint32_t s_seq;

    static_assert(NE % ROWS == 0 && NE / ROWS >= kHelpers + 1, "");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.x;
    uint32_t flag = 0u;
    if constexpr (LL) flag = ld_vol_u32(a.cnt + 2) + 1u;   // this launch's logits flag (read before this block publishes anything)

    // ======== phase A: ROWS logits of every token per block (bf16_f32_mmvf_multi_kernel<256, NT>: thread t takes pairs t, t + 256, ..., two ordered
    // FMAs per pair, warp tree, then the 8 warp sums through the same tree with zeros in lanes 8..31)
    uint32_t wv[ROWS][PASSES];
    float2 xv[NT][PASSES];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(a.w + (size_t) (b * ROWS + r) * N);
#pragma unroll
        for (int q = 0; q < PASSES; ++q) wv[r][q] = __ldg(w2 + tid + q * 256);
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
#pragma unroll
        for (int q = 0; q < PASSES; ++q) xv[k][q] = __ldg(reinterpret_cast<const float2*>(a.x + (size_t) k * N) + (tid + q * 256));
    float acc[ROWS][NT];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
#pragma unroll
    for (int q = 0; q < PASSES; ++q) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float w0 = __uint_as_float(wv[r][q] << 16), w1 = __uint_as_float(wv[r][q] & 0xffff0000u);
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r][k] = fma_ftz(w0, xv[k][q].x, acc[r][k]);
                acc[r][k] = fma_ftz(w1, xv[k][q].y, acc[r][k]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = warp_sum_ftz(acc[r][k]);
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int k = 0; k < NT; ++k) s_part[r][k][warp] = acc[r][k];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[r][k] = warp_sum_ftz(lane < 8 ? s_part[r][k][lane] : 0.0f);
        if constexpr (LL) {
            float mine = 0.0f;   // every lane of the warp holds the same sums: lane r * NT + k publishes logit (row r, token k)
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (lane == r * NT + k) mine = acc[r][k];
            if (lane < ROWS * NT) st_pk(static_cast<unsigned long long*>(a.logits) + (lane % NT) * NE + b * ROWS + lane / NT, mine, flag);
        } else if (lane == 0) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) __stcg(static_cast<float*>(a.logits) + k * NE + b * ROWS + r, acc[r][k]);
            __threadfence();
            s_ticket = atomicAdd(a.cnt, 1u);
        }
    }
    if constexpr (!LL) __syncthreads();
    // LL: the roles are the block indices (the hardware starts the last blocks last, so every block a helper waits for is already running);
    // else: the last M arrivals by ticket
    const uint32_t ticket = LL ? (uint32_t) b : s_ticket;
    if (ticket < (uint32_t) (NB - M)) {
        // the first blocks quantize x (quantize_q8_1_kernel: a warp is one block of 32 consecutive values): block ticket + i * (NB - M) by warp i
        constexpr int NQ = NT * (N / 32), E = NB - M;
        const int qb = (int) ticket + warp * E;
        if (qb < NQ) {
            const float xi = a.x[qb * 32 + lane];
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, o));
                sum += __shfl_xor_sync(kFull, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            Q81* y = reinterpret_cast<Q81*>(a.xq) + qb;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
        return;
    }

    // ======== helpers (the last M logits blocks): exponentials spread over M blocks, then the last of them does the rest
    const int h = (int) ticket - (NB - M);
    const int32_t res_s = a.res[tid];   // the plan's lookups (expert -> slot -> blob pointer): issued now, consumed after the exponentials
    if constexpr (!LL) {
        if (tid == 0) {
            while (ld_vol_u32(a.cnt) < (uint32_t) NB) {}
            __threadfence();
        }
        __syncthreads();
    }
    {
        float lv[NT];
        unsigned long long xs[NT];
        if constexpr (LL) {
            bool ok;
            do {   // thread t waits for expert t's logit of every token (published by block t / ROWS)
                ok = true;
#pragma unroll
                for (int k = 0; k < NT; ++k) xs[k] = ld_pk(static_cast<const unsigned long long*>(a.logits) + k * NE + tid);
#pragma unroll
                for (int k = 0; k < NT; ++k) ok = ok && (uint32_t) (xs[k] >> 32) == flag;
            } while (!ok);
        }
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if constexpr (LL) lv[k] = __uint_as_float((uint32_t) xs[k]);
            else lv[k] = __ldcg(static_cast<const float*>(a.logits) + k * NE + tid);
            s_l[k][tid] = lv[k];
            float v = fmaxf(-INFINITY, lv[k]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, off));
            if (lane == 0) s_red[k][warp] = v;
        }
    }
    __syncthreads();
    if (tid < NT) {
        float v = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w) v = fmaxf(v, s_red[tid][w]);
        s_mx[tid] = v;
    }
    __syncthreads();
    if (warp < (NT * PER + 31) / 32) {   // thread = (token, expert) pair, 16 consecutive experts of a token per half-warp
        const bool act = tid < NT * PER;
        const int k = act ? tid / PER : 0, e = h * PER + tid % PER;
        double v = 0.0;
        if (act) {
            v = exp((double) s_l[k][e] - (double) s_mx[k]);
            __stcg(a.ex + k * NE + e, v);
        }
        double part = v;   // this helper's share of the sum: the order is free (see inv_from_tot), the exponentials are what must be exact
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) part += __shfl_xor_sync(kFull, part, off);
        if (act && (tid % PER) == 0) __stcg(a.part + k * M + h, part);
        __threadfence();
    }
    __syncthreads();
    s_res[tid] = res_s;
    s_ptr[tid] = res_s >= 0 ? (unsigned long long) (a.cache_base + (a.slot_off ? (size_t) a.slot_off[res_s] : (size_t) res_s * (size_t) a.blob)) : 0ull;
    if (tid == 0) s_ticket2 = atomicAdd(a.cnt + 1, 1u);
    __syncthreads();
    if (s_ticket2 != (uint32_t) (M - 1)) return;

    // ======== last helper: top-k (router_top10_fast_kernel's arithmetic), plan, doorbell
    if (tid == 224) s_seq = *(volatile uint32_t*) a.seq;   // the host-memory read of the ring, started now by an idle warp, used at the end
    if (tid == 0) {
        if constexpr (LL) {
            a.cnt[2] = flag;                     // every other block has read the flag (its logits reached us)
        } else {
            a.cnt[0] = 0u;                       // every other block is past its last use of both counters
        }
        a.cnt[1] = 0u;
    }
    if (warp < NT) {
        const int k = warp;
        double exv[LPL];   // expert lane + 32 j of token k
#pragma unroll
        for (int j = 0; j < LPL; ++j) exv[j] = __ldcg(a.ex + k * NE + lane + 32 * j);
        double pt = lane < M ? __ldcg(a.part + k * M + lane) : 0.0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) pt += __shfl_xor_sync(kFull, pt, off);
        const double tot = __shfl_sync(kFull, pt, 0);
        float inv;
        if (!inv_from_tot(tot, inv)) {   // the serial ascending sum, exactly as router_top10_kernel
#pragma unroll
            for (int j = 0; j < LPL; ++j) s_ex[k][lane + 32 * j] = exv[j];
            __syncwarp();
            float iv = 0.0f;
            if (lane == 0) {
                double sum = 0.0;
                for (int e = 0; e < NE; ++e) sum += s_ex[k][e];
                iv = (float) (1.0 / sum);
            }
            inv = __shfl_sync(kFull, iv, 0);
        }
        float pv[LPL];
        uint32_t bad = 0;
#pragma unroll
        for (int j = 0; j < LPL; ++j) {
            pv[j] = (float) (exv[j] * inv);
            bad |= (__float_as_uint(pv[j]) > 0x7f800000u) ? 1u : 0u;   // NaN or negative: not an integer-ordered key
        }
        float wsel[K];
        int isel[K];
        int nsel = 0;
        float my_w = 0.0f;
        int my_id = 0;
        const bool slow = __any_sync(kFull, bad != 0u);
        if (slow) {
            select_original<NE, K>(pv, lane, nsel, my_w, my_id);
#pragma unroll
            for (int i = 0; i < K; ++i) { wsel[i] = __shfl_sync(kFull, my_w, i); isel[i] = __shfl_sync(kFull, my_id, i); }
        } else {
            // p >= 0 and not NaN: float order = unsigned order of the bits.  Key = bits + 1 (0: taken).  The largest p with the lowest index.
            uint32_t key[LPL];
#pragma unroll
            for (int j = 0; j < LPL; ++j) key[j] = __float_as_uint(pv[j]) + 1u;
#pragma unroll
            for (int i = 0; i < K; ++i) {
                uint32_t m = 0u;
#pragma unroll
                for (int j = 0; j < LPL; ++j) m = max(m, key[j]);
                const uint32_t gm = warp_max_u32(m);
                uint32_t cand = 0xffffffffu;
#pragma unroll
                for (int j = LPL - 1; j >= 0; --j) cand = key[j] == gm ? (uint32_t) (lane + 32 * j) : cand;
                const uint32_t bi = warp_min_u32(cand);
#pragma unroll
                for (int j = 0; j < LPL; ++j)
                    if ((uint32_t) (lane + 32 * j) == bi) key[j] = 0u;
                wsel[i] = __uint_as_float(gm - 1u);
                isel[i] = (int) bi;
            }
            nsel = K;
        }
        if (nsel == K) {   // all K ranks found: renormalise in rank order
            double s = 0.0;
#pragma unroll
            for (int i = 0; i < K; ++i) s += (double) wsel[i];
            const double sc = fmax(s, 6.103515625e-05);   // 2**-14
            float mw = 0.0f;
            int mi = 0;
#pragma unroll
            for (int i = 0; i < K; ++i)
                if (lane == i) { mw = wsel[i]; mi = isel[i]; }
            if constexpr (!LL)
                if (lane < K) a.ids_out[k * K + lane] = mi;   // doorbell_publish_res_kernel's ids copy, started before the renormalisation
            if (lane < K) {
                a.ids[k * K + lane] = mi;
                a.wts[k * K + lane] = (float) ((double) mw / sc);
                s_ids[k * K + lane] = mi;
                if constexpr (!LL) __threadfence_system();   // the doorbell's ids_out stores (above) are acknowledged by now, the renormalisation hid their latency
            }
        } else {   // router_top10_fast_kernel's tail: unwritten ranks keep what the buffers held and are renormalised too
            if (lane < nsel) { a.ids[k * K + lane] = my_id; a.wts[k * K + lane] = my_w; }
            __threadfence();
            if (lane == 0) {
                double s = 0.0;
                for (int i = 0; i < K; ++i) s += (double) a.wts[k * K + i];
                const double sc = fmax(s, 6.103515625e-05);
                for (int i = 0; i < K; ++i) a.wts[k * K + i] = (float) ((double) a.wts[k * K + i] / sc);
            }
            __syncwarp();
            if (lane < K) {
                const int32_t id = *(volatile const int32_t*) (a.ids + k * K + lane);
                s_ids[k * K + lane] = id;
                if constexpr (!LL) {
                    a.ids_out[k * K + lane] = id;
                    __threadfence_system();
                }
            }
        }
    }
    __syncthreads();
    if constexpr (LL) {
        if (warp == 7) {   // doorbell_publish_res_kernel's ids copy to the host ring slot, by a warp that has nothing else to do: the fence's round trip
            if (lane < NT * K) a.ids_out[lane] = s_ids[lane];   // over PCIe (a fixed ~1.5 us) runs beside the plan below; the seq bump waits at the last barrier
            __threadfence_system();
        }
    }

    // plan (resident_hits_plan_kernel, one warp: the entries are t * K + rank < 32) and the doorbell (doorbell_publish_res_kernel)
    if (warp == 0) {
        constexpr int n = NT * K;
        int32_t eid = -1, slot = -1;
        if (lane < n) {
            eid = s_ids[lane];
            slot = (eid >= 0 && eid < NE) ? s_res[eid] : -1;
        }
        const bool hit = lane < n && slot >= 0;
        const bool any = __any_sync(kFull, lane < n && slot < 0) != 0;
        if (lane == 0 && a.skip != nullptr) *a.skip = any ? 0u : a.skip_value;
        const unsigned peers = __match_any_sync(kFull, hit ? eid : -1);
        int first_j = lane, rank = 0, count_same = 0;
        if (hit) {
            first_j = __ffs(peers) - 1;
            rank = __popc(peers & ((1u << lane) - 1u));
            count_same = __popc(peers);
        }
        const bool is_first = hit && first_j == lane;
        const int my_pack = ((is_first ? count_same : 0) << 16) | (is_first ? 1 : 0);
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(kFull, pref, d);
            if (lane >= d) pref += up;
        }
        const int excl = pref - my_pack;
        const int total = __shfl_sync(kFull, pref, 31);
        const int fj_excl = __shfl_sync(kFull, excl, first_j);
        const long long capx = a.capx;
        int32_t* counts = a.plan;
        int32_t* start = a.plan + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*) (a.plan + ptr_off);
        int32_t* start2 = a.plan + ptr_off + 4 * capx;
        if (is_first) {
            ptr[excl & 0xffff] = s_ptr[eid];
            start[excl & 0xffff] = excl >> 16;
        }
        if (hit) {
            const int out_idx = (fj_excl >> 16) + rank;
            dst[out_idx] = lane;
            tok[out_idx] = lane / K;
        }
        if (lane == 0) {
            const int groups = total & 0xffff, entries = total >> 16;
            start[groups] = entries;
            start2[0] = entries;
            counts[0] = groups;
            counts[1] = entries;
            counts[2] = 0;
            s_any = any ? 1 : 0;
        }
    }
    __syncthreads();
    if (s_any) {   // a miss: the CPU needs the input row too
        for (int i = tid; i < NT * N; i += 256) a.x_out[i] = a.x[i];
        __threadfence_system();
        __syncthreads();
    }
    if (tid == 0) {
        *(volatile uint32_t*) a.seq = s_seq + 1u;
        if (a.fence_after) __threadfence_system();
    }
}

// ------------------------------------------------------------------------------------------------------------------------------- tail
struct TailArgs {
    const float* hits;
    const float* weights;
    const float* shared;
    float* out;
    const float* ymiss;
    const int32_t* plan;
    long long capx;
    const uint32_t* flag;
    uint32_t ring;
    const uint32_t* skip;
};

template <int K, int N, int BS>
__global__ void __launch_bounds__(BS) mk_tail_kernel(const TailArgs a) {
    constexpr int N4 = N / 4;
    static_assert(N4 % BS == 0 && K >= 1 && K <= 16 && BS % 32 == 0, "");
    const int tk = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const int c4 = blockIdx.x * BS + tid;
    // everything that does not depend on the host's rows is read before the wait
    const bool need_wait = a.skip == nullptr || *(const volatile uint32_t*) a.skip != a.ring;
    float4 hv[K];
    float wt[K];
    const float4* hits4 = reinterpret_cast<const float4*>(a.hits) + (size_t) tk * K * N4;
#pragma unroll
    for (int r = 0; r < K; ++r) {
        hv[r] = hits4[(size_t) r * N4 + c4];
        wt[r] = __ldg(a.weights + tk * K + r);
    }
    const float4 sh = reinterpret_cast<const float4*>(a.shared)[(size_t) tk * N4 + c4];
    const int32_t* dstp = a.plan + 4 + a.capx + 1;
    const int nh = a.plan[1];
    unsigned hitmask = 0;
    for (int base = 0; base < nh; base += 32) {
        const int idx = base + lane;
        const int row = idx < nh ? dstp[idx] : -1;
#pragma unroll
        for (int r = 0; r < K; ++r)
            if (__any_sync(kFull, row == tk * K + r)) hitmask |= 1u << r;
    }
    if (need_wait) {
        if (tid == 0) {
            while (*(const volatile uint32_t*) a.flag < a.ring) strata_spin_pause();
            __threadfence_system();
        }
        __syncthreads();
    }
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < K; ++r) {
        float4 p;
        if ((hitmask >> r) & 1u) {   // a zeroed part row plus the hit (moe_hit_add): 0.0f + hit, so -0.0 becomes +0.0
            p = make_float4(0.0f + hv[r].x, 0.0f + hv[r].y, 0.0f + hv[r].z, 0.0f + hv[r].w);
        } else {                      // the host's row, copied by copy_rows_from_mapped
            const float* src = a.ymiss + ((size_t) tk * K + r) * N + (size_t) c4 * 4;
            asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(p.x), "=f"(p.y), "=f"(p.z), "=f"(p.w) : "l"(src));
        }
        if (r == 0) {
            sum = make_float4(mul_ftz(p.x, wt[0]), mul_ftz(p.y, wt[0]), mul_ftz(p.z, wt[0]), mul_ftz(p.w, wt[0]));
        } else {
            sum.x = fma_ftz(p.x, wt[r], sum.x);
            sum.y = fma_ftz(p.y, wt[r], sum.y);
            sum.z = fma_ftz(p.z, wt[r], sum.z);
            sum.w = fma_ftz(p.w, wt[r], sum.w);
        }
    }
    sum.x = add_ftz(sum.x, sh.x);
    sum.y = add_ftz(sum.y, sh.y);
    sum.z = add_ftz(sum.z, sh.z);
    sum.w = add_ftz(sum.w, sh.w);
    reinterpret_cast<float4*>(a.out)[(size_t) tk * N4 + c4] = sum;
}

constexpr size_t kWsCnt = 64, kWsLogits = 4 * (size_t) kNE * 8, kWsEx = 4 * (size_t) kNE * 8, kWsPart = 4 * (size_t) kHelpers * 8;

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + " launch: " + cudaGetErrorString(e));
}
int doorbell_fence() {
    static const int v = [] { const char* e = std::getenv("STRATA_PEER_AUTONOMOUS"); return (e != nullptr && std::atoi(e) != 0) ? 1 : 0; }();
    return v;
}

}  // namespace
#endif  // !__HIPCC__

size_t mk_moe_front_ws_bytes() {
#if !defined(__HIPCC__)
    return kWsCnt + kWsLogits + kWsEx + kWsPart;
#else
    return 0;
#endif
}

bool mk_moe_front_supported(int n_tok) {
#if !defined(__HIPCC__)
    return kGeomOk && n_tok >= 1 && n_tok <= kMaxT;
#else
    (void) n_tok;
    return false;
#endif
}

void mk_moe_front(const float* x, const uint16_t* w_router, int n_tok, void* ws, int32_t* ids, float* weights, const int32_t* res_layer,
                  const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan, long long plan_cap, float* m_x,
                  int32_t* m_ids, uint32_t* m_seq, uint32_t* skip, uint32_t ring, void* xq, void* stream, bool low_latency) {
#if !defined(__HIPCC__)
    if (!mk_moe_front_supported(n_tok) || x == nullptr || w_router == nullptr || ws == nullptr || res_layer == nullptr || plan_cap < (long long) n_tok * kK ||
        ((uintptr_t) x & 15u) != 0 || ((uintptr_t) w_router & 3u) != 0)
        throw std::invalid_argument("mk_moe_front: unsupported geometry / token count / pointers");
    FrontArgs a;
    a.x = x;
    a.w = w_router;
    a.xq = static_cast<unsigned char*>(xq);
    unsigned char* wsb = static_cast<unsigned char*>(ws);
    a.cnt = reinterpret_cast<uint32_t*>(wsb);
    a.logits = wsb + kWsCnt;
    a.ex = reinterpret_cast<double*>(wsb + kWsCnt + kWsLogits);
    a.part = reinterpret_cast<double*>(wsb + kWsCnt + kWsLogits + kWsEx);
    a.ids = ids;
    a.wts = weights;
    a.res = res_layer;
    a.cache_base = cache_base;
    a.slot_off = slot_off;
    a.blob = blob;
    a.plan = plan;
    a.capx = plan_cap;
    a.x_out = m_x;
    a.ids_out = m_ids;
    a.seq = m_seq;
    a.skip = skip;
    a.skip_value = ring;
    a.fence_after = doorbell_fence();
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if constexpr (kGeomOk) {
        const auto launch = [&](auto ll) {
            constexpr bool LL = decltype(ll)::value;
            switch (n_tok) {
                case 1: mk_front_kernel<1, kN, kNE, kK, kRows, LL><<<kNE / kRows, 256, 0, st>>>(a); break;
                case 2: mk_front_kernel<2, kN, kNE, kK, kRows, LL><<<kNE / kRows, 256, 0, st>>>(a); break;
                case 3:
                    if constexpr (kMaxT >= 3) mk_front_kernel<3, kN, kNE, kK, kRows, LL><<<kNE / kRows, 256, 0, st>>>(a);
                    break;
                default:
                    if constexpr (kMaxT >= 4) mk_front_kernel<4, kN, kNE, kK, kRows, LL><<<kNE / kRows, 256, 0, st>>>(a);
                    break;
            }
        };
        if (low_latency) launch(std::true_type{});
        else launch(std::false_type{});
        check_launch("mk_moe_front");
    }
#else
    (void) x; (void) w_router; (void) n_tok; (void) ws; (void) ids; (void) weights; (void) res_layer; (void) cache_base; (void) slot_off; (void) blob;
    (void) plan; (void) plan_cap; (void) m_x; (void) m_ids; (void) m_seq; (void) skip; (void) ring; (void) xq; (void) stream; (void) low_latency;
    throw std::invalid_argument("mk_moe_front: CUDA only");
#endif
}

bool mk_moe_tail_supported(int n_tok) {
#if !defined(__HIPCC__)
    static const bool wide = [] { const char* e = std::getenv("STRATA_MK_TAIL_WIDE"); return e == nullptr || e[0] != '0'; }();
    const int max_t = wide ? kTailMaxT : kMaxT;
    return kGeomOk && (kN % 4) == 0 && (kN / 4) % 128 == 0 && n_tok >= 1 && n_tok <= max_t;
#else
    (void) n_tok;
    return false;
#endif
}

void mk_moe_tail(const float* hits, const float* weights, const float* shared, float* output, const float* m_ymiss, const int32_t* plan,
                 long long plan_cap, int n_tok, const uint32_t* m_flag, uint32_t ring, const uint32_t* skip, void* stream) {
#if !defined(__HIPCC__)
    if (!mk_moe_tail_supported(n_tok) || hits == nullptr || weights == nullptr || shared == nullptr || output == nullptr || plan == nullptr || m_flag == nullptr ||
        plan_cap < (long long) n_tok * kK || (((uintptr_t) hits | (uintptr_t) shared | (uintptr_t) output | (uintptr_t) m_ymiss) & 15u) != 0)
        throw std::invalid_argument("mk_moe_tail: unsupported geometry / token count / pointers");
    TailArgs a;
    a.hits = hits;
    a.weights = weights;
    a.shared = shared;
    a.out = output;
    a.ymiss = m_ymiss;
    a.plan = plan;
    a.capx = plan_cap;
    a.flag = m_flag;
    a.ring = ring;
    a.skip = skip;
    if constexpr (kGeomOk) {
        mk_tail_kernel<kK, kN, 128><<<dim3((unsigned) (kN / 4 / 128), (unsigned) n_tok), 128, 0, static_cast<cudaStream_t>(stream)>>>(a);
        check_launch("mk_moe_tail");
    }
#else
    (void) hits; (void) weights; (void) shared; (void) output; (void) m_ymiss; (void) plan; (void) plan_cap; (void) n_tok; (void) m_flag; (void) ring;
    (void) skip; (void) stream;
    throw std::invalid_argument("mk_moe_tail: CUDA only");
#endif
}

}  // namespace strata::kernels
