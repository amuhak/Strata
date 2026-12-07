// src/kernels/cuda/mk_moe_experts.cu - see include/strata/kernels/mk_moe_experts.hpp.
//
// The routed experts' gate/up (+SwiGLU +q8_1 h) and down as two launches, rebuilt around what the memory system rewards:
//  - gate/up block (chunk c, group g): 32 gate + 32 up rows, 8 warps x 4 row pairs.  The first pair's weights are requested before the x staging;
//    weights are loaded as 8-byte pieces (a 1088-byte row is 3 requests per call, not 7); x sits in shared memory as 48-byte records (16-byte
//    loads, no bank conflicts) with the scale already a float.
//  - down block (chunk ch, group g): 64 rows, 4 warps x 16 rows; every row's weights are requested first, then h is read once per warp and
//    reused for all the warp's rows.  One wave of 128-thread blocks (6 per SM) for ~13 groups.
// Same per-(row, entry) arithmetic as native_gu_fused_kernel<23> / native_down_lds_kernel<12> (iq_kernels.cu, compiled without --use_fast_math like
// this file): per lane the same items in the same order (accumulator starts at 0.0f), then the xor butterfly: bitwise their output.
#include "strata/kernels/mk_moe_experts.hpp"

#include <cstdio>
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
#ifndef MK_EXP_MINB
#define MK_EXP_MINB 2
#endif
#ifndef MK_DN_MINB
#define MK_DN_MINB 4
#endif

namespace {

constexpr int kN = (int) core::kCompiledGeometry.n_embd;
constexpr int kFF = (int) core::kCompiledGeometry.n_ff;
constexpr bool kGeomOk = kN == 2048 && kFF == 512;
constexpr int kMaxT = 8;
constexpr int kChunk = 2;              // entries per pass over a row (groups > 2 entries loop in chunks of 2, reusing weights from L2)
constexpr int kBS = 256;
constexpr int kXB = kN / 32;           // q8_1 blocks per activation row
constexpr int kHB = kFF / 32;          // q8_1 blocks per h row
constexpr int kGuCh = kFF / 32;        // gate/up blocks per group (32 h rows each)
constexpr int kDnRows = 32;            // down rows per block
constexpr int kDnCh = kN / kDnRows;    // down blocks per group
constexpr int kMaxG = 80;
constexpr uint32_t kFull = 0xffffffffu;

struct Q81 {   // block_q8_1: 36 bytes per 32 values
    __half2 ds;
    int8_t qs[32];
};
struct BlockIQ4XS {   // 136 B
    __half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct BlockQ4K {     // 144 B
    __half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
__device__ __constant__ int8_t kKvaluesIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}

// iq_kernels.cu get_int_from_table_16 (CUDA form)
__device__ __forceinline__ int2 get_int_from_table_16(const int q4) {
    const uint32_t* table32 = (const uint32_t*) kKvaluesIq4nl;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// ---- Q4_K (S27<12>)
struct W4K {
    int v[2];
    uint32_t aux;   // the two 16-bit k_scale_min words: bytes sc0, sc1, m0, m1
    uint32_t dm;    // half2 bits
};
__device__ __forceinline__ uint32_t k_scale_min(const uint8_t* scales8, int bq8_offset) {
    const uint16_t* scales = (const uint16_t*) scales8;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    const uint32_t a0 = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    const uint32_t a1 = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    return a0 | (a1 << 16);
}
__device__ __forceinline__ W4K load4k(const unsigned char* row, int kbx, int iqs) {
    const BlockQ4K* b = (const BlockQ4K*) row + kbx;
    W4K r;
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* q4 = (const int*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    r.v[0] = q4[0];
    r.v[1] = q4[4];
    r.aux = k_scale_min(b->scales, bq8_offset);
    r.dm = *(const uint32_t*) &b->dm;
    return r;
}
__device__ __forceinline__ float dot4k(const W4K& r, const int (&u)[4], const float (&d8)[2]) {   // vec_dot_q4_K_q8_1_impl_vmmq
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc_i = (int) ((r.aux >> (8 * i)) & 0xFFu), m_i = (int) ((r.aux >> (16 + 8 * i)) & 0xFFu);
        const int v0i = (r.v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (r.v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i + 0], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc_i);
        sumf_m += d8[i] * (dot2 * m_i);
    }
    const __half2 dm = *reinterpret_cast<const __half2*>(&r.dm);
    const float2 dm4f = __half22float2(dm);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

struct ExpArgs {
    const unsigned char* xq;
    const int32_t* plan;
    long long capx;
    Q81* hq;        // scratch: [capx][kHB] h rows as q8_1
    float* out;
    size_t gu_row, up_off, down_off, d_row;
    int n_tok;
};

struct PlanView {
    const int32_t* counts;
    const int32_t* start;
    const int32_t* dst;
    const int32_t* tok;
    const unsigned long long* ptr;
    __device__ explicit PlanView(const ExpArgs& a) {
        counts = a.plan;
        start = a.plan + 4;
        dst = start + a.capx + 1;
        tok = dst + a.capx;
        const long long ptr_off = ((4 + (a.capx + 1) + 2 * a.capx) + 1) & ~1ll;
        ptr = (const unsigned long long*) (a.plan + ptr_off);
    }
};

// ---- IQ4_XS call (block kbx, iqs) of one row: raw loads (8-byte aligned pieces) and the Split<23> decode / apply
struct R23 {
    uint2 hd, q0, q1;
};
__device__ __forceinline__ R23 ld23(const unsigned char* row, int kbx, int iqs) {
    const unsigned char* b = row + (size_t) kbx * sizeof(BlockIQ4XS);
    R23 r;
    r.hd = *(const uint2*) b;
    const uint2* qp = (const uint2*) (b + 8) + (iqs >> 1);
    r.q0 = qp[0];
    r.q1 = qp[1];
    return r;
}
struct W23 {
    int2 v[4];
    int ls;
    float dw;
};
__device__ __forceinline__ W23 dec23(const R23& r, int iqs) {
    W23 w;
    w.v[0] = get_int_from_table_16((int) r.q0.x);
    w.v[1] = get_int_from_table_16((int) r.q0.y);
    w.v[2] = get_int_from_table_16((int) r.q1.x);
    w.v[3] = get_int_from_table_16((int) r.q1.y);
    const uint32_t scales_h = r.hd.x >> 16;
    const uint32_t sl = (r.hd.y >> (8 * (iqs / 8))) & 0xFFu;
    w.ls = (int) (((sl >> (iqs & 0x04)) & 0x0F) | (((scales_h >> (iqs / 2)) & 0x03) << 4));
    w.dw = __half2float(__ushort_as_half((unsigned short) (r.hd.x & 0xFFFFu)));
    return w;
}
// the call's q8_1 block from smem: xb[0] = qs words 0..3, xb[1] = words 4..7, xb[2].x = d8
__device__ __forceinline__ float app23(const W23& r, const int4* __restrict__ xb) {
    const int4 a = xb[0], b = xb[1];
    int sumi = 0;
    sumi = STRATA_DP4A(r.v[0].x, a.x, sumi);
    sumi = STRATA_DP4A(r.v[0].y, b.x, sumi);
    sumi = STRATA_DP4A(r.v[1].x, a.y, sumi);
    sumi = STRATA_DP4A(r.v[1].y, b.y, sumi);
    sumi = STRATA_DP4A(r.v[2].x, a.z, sumi);
    sumi = STRATA_DP4A(r.v[2].y, b.z, sumi);
    sumi = STRATA_DP4A(r.v[3].x, a.w, sumi);
    sumi = STRATA_DP4A(r.v[3].y, b.w, sumi);
    sumi *= r.ls - 32;
    const float d = r.dw * __int_as_float(xb[2].x);
    return d * sumi;
}

// ---- gate/up block (c, g): 32 gate rows + the same 32 up rows of group g; warp w takes rows 4w..4w+3 of both
struct GuSmem {
    int4 x[kMaxT * kXB * 3];
    float res[kChunk][64];
};

__global__ void __launch_bounds__(kBS, MK_EXP_MINB) mk_gu_kernel(const ExpArgs a) {
    __shared__ GuSmem s;
    const int g = blockIdx.y, c = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const PlanView pv(a);
    if (g >= pv.counts[0]) return;
    const unsigned char* blob = (const unsigned char*) pv.ptr[g];
    const int e0 = pv.start[g], e1 = pv.start[g + 1];
    const int kb0 = lane >> 3, iqs = 4 * (lane & 7);
    const unsigned char* wg0 = blob + (size_t) (c * 32 + 4 * warp) * a.gu_row;
    R23 rg0 = ld23(wg0, kb0, iqs), rg1 = ld23(wg0, kb0 + 4, iqs);
    R23 ru0 = ld23(wg0 + a.up_off, kb0, iqs), ru1 = ld23(wg0 + a.up_off, kb0 + 4, iqs);
    for (int i = tid; i < a.n_tok * kXB; i += kBS) {
        const int* src = (const int*) (a.xq + (size_t) i * sizeof(Q81));
        int v[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) v[k] = src[k];
        const __half2 ds = *reinterpret_cast<const __half2*>(&v[0]);
        s.x[i * 3 + 0] = make_int4(v[1], v[2], v[3], v[4]);
        s.x[i * 3 + 1] = make_int4(v[5], v[6], v[7], v[8]);
        s.x[i * 3 + 2] = make_int4(__float_as_int(__low2float(ds)), 0, 0, 0);
    }
    __syncthreads();
    for (int c0 = e0; c0 < e1; c0 += kChunk) {
        const int cn = min(kChunk, e1 - c0);
        const int4* xe0 = s.x + (size_t) pv.tok[c0] * (kXB * 3);
        const int4* xe1 = s.x + (size_t) pv.tok[c0 + (cn > 1 ? 1 : 0)] * (kXB * 3);
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            if (q > 0 || c0 > e0) {
                const unsigned char* wg = blob + (size_t) (c * 32 + 4 * warp + q) * a.gu_row;
                rg0 = ld23(wg, kb0, iqs);
                rg1 = ld23(wg, kb0 + 4, iqs);
                ru0 = ld23(wg + a.up_off, kb0, iqs);
                ru1 = ld23(wg + a.up_off, kb0 + 4, iqs);
            }
            const W23 g0 = dec23(rg0, iqs), g1 = dec23(rg1, iqs), u0 = dec23(ru0, iqs), u1 = dec23(ru1, iqs);
            float sg0 = 0.0f, su0 = 0.0f, sg1 = 0.0f, su1 = 0.0f;
            sg0 += app23(g0, xe0 + lane * 3);
            su0 += app23(u0, xe0 + lane * 3);
            sg0 += app23(g1, xe0 + (lane + 32) * 3);
            su0 += app23(u1, xe0 + (lane + 32) * 3);
            if (cn > 1) {
                sg1 += app23(g0, xe1 + lane * 3);
                su1 += app23(u0, xe1 + lane * 3);
                sg1 += app23(g1, xe1 + (lane + 32) * 3);
                su1 += app23(u1, xe1 + (lane + 32) * 3);
            }
            sg0 = warp_sum(sg0);
            su0 = warp_sum(su0);
            sg1 = warp_sum(sg1);
            su1 = warp_sum(su1);
            if (lane == 0) {
                s.res[0][4 * warp + q] = sg0;
                s.res[0][32 + 4 * warp + q] = su0;
                s.res[1][4 * warp + q] = sg1;
                s.res[1][32 + 4 * warp + q] = su1;
            }
        }
        __syncthreads();
        if (warp < cn) {   // swiglu_entries_kernel + quantize_q8_1_kernel, one block of 32 h values per entry
            const float gg = s.res[warp][lane], uu = s.res[warp][32 + lane];
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, o));
                sum += __shfl_xor_sync(kFull, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            Q81* y = a.hq + (size_t) (c0 + warp) * kHB + c;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
        __syncthreads();
    }
}

// ---- gate/up, row-pipelined (mk_gu2_kernel).  A block is still a chunk of 32 gate + 32 up rows of group g (one q8_1 block of h per entry), but each
// warp streams its rows through shared memory: 16-byte cp.async into a ring of NB row buffers (the next row's bytes in flight while it computes the
// current one); the activation fragments (the two q8_1 blocks a lane owns per entry) are loaded once per warp into registers, and the IQ4_XS
// table lookup is spelled with raw PRMTs (selector masks once per word).  Per lane the same calls in the same order (accumulator 0.0f, + call
// lane, + call lane + 32) and the same xor butterfly as mk_gu_kernel / native_gu_fused_kernel<23>, so h is bitwise theirs.
// MK_GU2_DNPF: when a warp is done with its rows it requests a share (every 4th warp: 36 lines of its group's down rows) into L2 - the DRAM is idle
// in this kernel's tail, and mk_dn_kernel, which reads those rows next, is latency-bound at its start (measured -0.9 us per layer).
#ifndef MK_GU2_DNPF
#define MK_GU2_DNPF 4
#endif
#ifndef MK_GU2_WPB
#define MK_GU2_WPB 8
#endif
#ifndef MK_GU2_NB
#define MK_GU2_NB 2
#endif
#ifndef MK_GU2_MINB
#define MK_GU2_MINB 3
#endif
struct XF {   // one q8_1 block of x: qs words 0..3, 4..7 and the scale as a float
    int4 a, b;
    float d;
};
__device__ __forceinline__ XF ld_xf(const unsigned char* xq, int rec) {
    const int* src = (const int*) (xq + (size_t) rec * sizeof(Q81));
    int v[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) v[k] = src[k];
    XF r;
    r.a = make_int4(v[1], v[2], v[3], v[4]);
    r.b = make_int4(v[5], v[6], v[7], v[8]);
    r.d = __low2float(*reinterpret_cast<const __half2*>(&v[0]));
    return r;
}
__device__ __forceinline__ float app23x(const W23& r, const XF& x) {   // app23 with the activation block in registers
    int sumi = 0;
    sumi = STRATA_DP4A(r.v[0].x, x.a.x, sumi);
    sumi = STRATA_DP4A(r.v[0].y, x.b.x, sumi);
    sumi = STRATA_DP4A(r.v[1].x, x.a.y, sumi);
    sumi = STRATA_DP4A(r.v[1].y, x.b.y, sumi);
    sumi = STRATA_DP4A(r.v[2].x, x.a.z, sumi);
    sumi = STRATA_DP4A(r.v[2].y, x.b.z, sumi);
    sumi = STRATA_DP4A(r.v[3].x, x.a.w, sumi);
    sumi = STRATA_DP4A(r.v[3].y, x.b.w, sumi);
    sumi *= r.ls - 32;
    const float d = r.dw * x.d;
    return d * sumi;
}
// get_int_from_table_16 without the masks the compiler adds to __byte_perm (selector bit 3 is a sign-replicate flag in the hardware PRMT): the
// selectors are masked once per word (m: the nibbles' low three bits; sel: which table half), the same bytes come out.
__device__ __forceinline__ uint32_t prmt32(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
struct Tab16 {
    uint32_t t0, t1, t2, t3;
};
__device__ __forceinline__ Tab16 load_tab16() {   // kKvaluesIq4nl as four little-endian words
    auto pk = [](int a, int b, int c, int d) { return (uint32_t) (uint8_t) a | ((uint32_t) (uint8_t) b << 8) | ((uint32_t) (uint8_t) c << 16) | ((uint32_t) (uint8_t) d << 24); };
    return Tab16{pk(-127, -104, -83, -65), pk(-49, -35, -22, -10), pk(1, 13, 25, 38), pk(53, 69, 89, 113)};
}
__device__ __forceinline__ int2 lut16(const Tab16& T, uint32_t q4) {
    const uint32_t m = q4 & 0x77777777u;
    const uint32_t sel = ((q4 >> 1) & 0x44444444u) | 0x32103210u;
    const uint32_t tmp0 = prmt32(prmt32(T.t0, T.t1, m), prmt32(T.t2, T.t3, m), sel);
    const uint32_t m1 = m >> 16, s1 = sel >> 16;
    const uint32_t tmp1 = prmt32(prmt32(T.t0, T.t1, m1), prmt32(T.t2, T.t3, m1), s1);
    return make_int2((int) prmt32(tmp0, tmp1, 0x6420), (int) prmt32(tmp0, tmp1, 0x7531));
}
__device__ __forceinline__ W23 dec23t(const Tab16& T, const R23& r, int iqs) {   // dec23 with lut16
    W23 w;
    w.v[0] = lut16(T, r.q0.x);
    w.v[1] = lut16(T, r.q0.y);
    w.v[2] = lut16(T, r.q1.x);
    w.v[3] = lut16(T, r.q1.y);
    const uint32_t scales_h = r.hd.x >> 16;
    const uint32_t sl = (r.hd.y >> (8 * (iqs / 8))) & 0xFFu;
    w.ls = (int) (((sl >> (iqs & 0x04)) & 0x0F) | (((scales_h >> (iqs / 2)) & 0x03) << 4));
    w.dw = __half2float(__ushort_as_half((unsigned short) (r.hd.x & 0xFFFFu)));
    return w;
}
__device__ __forceinline__ void cp16(void* sm, const void* g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned s = (unsigned) __cvta_generic_to_shared(sm);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(g) : "memory");
#else
    *static_cast<uint4*>(sm) = *static_cast<const uint4*>(g);
#endif
}
__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}

template <int WPB, int NB, int MINB>
__global__ void __launch_bounds__(WPB * 32, MINB) mk_gu2_kernel(const ExpArgs a) {
    constexpr int PPW = 32 / WPB;          // gate/up row pairs per warp
    constexpr int NR = 2 * PPW;            // rows per warp: gate 0, up 0, gate 1, ...
    constexpr int ROWB = 8 * (int) sizeof(BlockIQ4XS);   // 1088 (the launcher checks gu_row and up_off)
    constexpr size_t UPOFF = (size_t) kFF * ROWB;
    static_assert(32 % WPB == 0 && WPB >= 2 && NB >= 2 && ROWB % 16 == 0, "");
    __shared__ __align__(16) unsigned char sm[WPB][NB][ROWB];
    __shared__ float res[2][64];
    const int g = blockIdx.y, c = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const PlanView pv(a);
    if (g >= pv.counts[0]) return;
    const unsigned char* blob = (const unsigned char*) pv.ptr[g];
    const int e0 = pv.start[g], e1 = pv.start[g + 1];
    const unsigned char* wbase = blob + (size_t) (c * 32 + warp * PPW) * ROWB + lane * 16;
    auto stage = [&](int buf, int i) {
        const unsigned char* src = wbase + (size_t) (i >> 1) * ROWB + ((i & 1) ? UPOFF : (size_t) 0);
#pragma unroll
        for (int cc = 0; cc < ROWB / 16 + 31; cc += 32)
            if (cc + lane < ROWB / 16) cp16(&sm[warp][buf][(cc + lane) * 16], src + cc * 16);
    };
#pragma unroll
    for (int b = 0; b < NB - 1; ++b) {
        if (b < NR) stage(b, b);
        cp_commit();
    }
    const int cn = min(kChunk, e1 - e0);   // entries of the group: at most 2 for n_tok <= 2
    const int tok0 = pv.tok[e0], tok1 = pv.tok[e0 + (cn > 1 ? 1 : 0)];
    const int kb0 = lane >> 3, iqs = 4 * (lane & 7);
    XF x0[2], x1[2];
    x0[0] = ld_xf(a.xq, tok0 * kXB + lane);
    x0[1] = ld_xf(a.xq, tok0 * kXB + lane + 32);
    x1[0] = x0[0];
    x1[1] = x0[1];
    if (cn > 1) {
        x1[0] = ld_xf(a.xq, tok1 * kXB + lane);
        x1[1] = ld_xf(a.xq, tok1 * kXB + lane + 32);
    }
    const Tab16 T = load_tab16();
#pragma unroll
    for (int i = 0; i < NR; ++i) {
        if (i + NB - 1 < NR) stage((i + NB - 1) % NB, i + NB - 1);
        cp_commit();
        cp_wait<NB - 1>();
        __syncwarp();
        const unsigned char* srow = &sm[warp][i % NB][0];
        const R23 r0 = ld23(srow, kb0, iqs), r1 = ld23(srow, kb0 + 4, iqs);
        const W23 w0 = dec23t(T, r0, iqs), w1 = dec23t(T, r1, iqs);
        float s0 = 0.0f, s1 = 0.0f;
        s0 += app23x(w0, x0[0]);
        s0 += app23x(w1, x0[1]);
        if (cn > 1) {
            s1 += app23x(w0, x1[0]);
            s1 += app23x(w1, x1[1]);
        }
        __syncwarp();   // every lane has read the buffer a later stage overwrites
        // xor butterfly over 32 lanes of both sums at once: lanes below 16 keep s0 and trade s1 for the partner's s0 (the others the reverse), then each
        // sum finishes alone.  Every add is the one the plain butterfly makes (a + b = b + a): s0 ends in lanes 0..15 and s1 in lanes 16..31.
        {
            const bool hi = (lane & 16) != 0;
            const float keep = hi ? s1 : s0, send = hi ? s0 : s1;
            float v = keep + __shfl_xor_sync(kFull, send, 16);
            v += __shfl_xor_sync(kFull, v, 8);
            v += __shfl_xor_sync(kFull, v, 4);
            v += __shfl_xor_sync(kFull, v, 2);
            v += __shfl_xor_sync(kFull, v, 1);
            if ((lane & 15) == 0) res[hi ? 1 : 0][(i & 1) * 32 + warp * PPW + (i >> 1)] = v;
        }
    }
#if MK_GU2_DNPF > 0
    {
        const int gwi = c * WPB + warp;   // 0..127 within the group; its 36 lines (4608 lines of down rows per group)
        if ((gwi % MK_GU2_DNPF) == 0) {
            const unsigned char* dn = blob + 2 * UPOFF + (size_t) gwi * 36 * 128;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(dn + lane * 128) : "memory");
            if (lane < 4) asm volatile("prefetch.global.L2 [%0];" ::"l"(dn + (32 + lane) * 128) : "memory");
        }
    }
#endif
    __syncthreads();
    if (warp < cn) {   // swiglu_entries_kernel + quantize_q8_1_kernel, one block of 32 h values per entry
        const float gg = res[warp][lane], uu = res[warp][32 + lane];
        const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, o));
            sum += __shfl_xor_sync(kFull, sum, o);
        }
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t q = q8_1_quant(xi, d, amax);
        Q81* y = a.hq + (size_t) (e0 + warp) * kHB + c;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

// ---- down block (ch, g): 64 rows of group g, each of the 4 warps takes 16 rows as two batches of 8; all 16 rows' weights are requested up front
constexpr int kDnBS = 128;
constexpr int kDnWarpRows = kDnRows / (kDnBS / 32);   // 16

__global__ void __launch_bounds__(kDnBS, MK_DN_MINB) mk_dn_kernel(const ExpArgs a) {
    const int g = blockIdx.y, ch = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const PlanView pv(a);
    if (g >= pv.counts[0]) return;
    const unsigned char* blob = (const unsigned char*) pv.ptr[g] + a.down_off;
    const int e0 = pv.start[g], e1 = pv.start[g + 1];
    const int kbx = lane >> 4, iqs = 2 * (lane & 15);
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int row0 = ch * kDnRows + warp * kDnWarpRows;
    W4K rw[kDnWarpRows];
#pragma unroll
    for (int q = 0; q < kDnWarpRows; ++q) rw[q] = load4k(blob + (size_t) (row0 + q) * a.d_row, kbx, iqs);
    for (int c0 = e0; c0 < e1; c0 += kChunk) {
        const int cn = min(kChunk, e1 - c0);
        const int d0 = pv.dst[c0], d1 = pv.dst[c0 + (cn > 1 ? 1 : 0)];
        int u[2][4];
        float d8[2][2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const Q81* h = a.hq + (size_t) (c0 + (j < cn ? j : 0)) * kHB + kbx * 8 + bq8_offset;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const Q81* b = h + i;
                d8[j][i] = __low2float(b->ds);
                const int* q8 = (const int*) b->qs + ((iqs / 2) % 4);
                u[j][2 * i + 0] = q8[0];
                u[j][2 * i + 1] = q8[4];
            }
        }
#pragma unroll
        for (int b8 = 0; b8 < kDnWarpRows / 8; ++b8) {
            float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                float s0 = 0.0f, s1 = 0.0f;
                s0 += dot4k(rw[b8 * 8 + q], u[0], d8[0]);
                if (cn > 1) s1 += dot4k(rw[b8 * 8 + q], u[1], d8[1]);
                s0 = warp_sum(s0);
                s1 = warp_sum(s1);
                if (lane == q) { m0 = s0; m1 = s1; }
            }
            if (lane < 8) {
                const int r = row0 + b8 * 8 + lane;
                a.out[(size_t) d0 * kN + r] = m0;
                if (cn > 1) a.out[(size_t) d1 * kN + r] = m1;
            }
        }
    }
}

bool mk_dn_wide_env() {
    static const bool on = [] { const char* e = std::getenv("STRATA_MK_DN_WIDE"); return e == nullptr || e[0] != '0'; }();
    return on;
}
bool mk_gu_sm80_ok() {
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return maj >= 8;
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + " launch: " + cudaGetErrorString(e));
}

}  // namespace
#endif  // !__HIPCC__

bool mk_moe_experts_supported(int n_tok) {
#if !defined(__HIPCC__)
    return kGeomOk && n_tok >= 1 && n_tok <= kMaxT;
#else
    (void) n_tok;
    return false;
#endif
}

size_t mk_moe_experts_hq_bytes(long long plan_cap) {
#if !defined(__HIPCC__)
    return (size_t) plan_cap * kHB * sizeof(Q81);
#else
    (void) plan_cap;
    return 0;
#endif
}

bool mk_moe_down_supported(int n_tok, long long plan_cap, long long grid_groups, size_t down_off, size_t d_row) {
#if !defined(__HIPCC__)
    const int max_t = mk_dn_wide_env() ? kMaxT : 4;
    const int max_g = mk_dn_wide_env() ? kMaxG : 32;
    return kGeomOk && n_tok >= 1 && n_tok <= max_t && grid_groups >= 1 && grid_groups <= max_g && grid_groups <= plan_cap &&
           d_row == (size_t) kFF / 256 * sizeof(BlockQ4K) && down_off == 2 * (size_t) kFF * ((size_t) kN / 256 * sizeof(BlockIQ4XS));
#else
    (void) n_tok; (void) plan_cap; (void) grid_groups; (void) down_off; (void) d_row;
    return false;
#endif
}

void mk_moe_down(const void* hq, int n_tok, const int32_t* plan, long long plan_cap, long long grid_groups, float* out, size_t down_off, size_t d_row,
                 void* stream) {
#if !defined(__HIPCC__)
    if (!mk_moe_down_supported(n_tok, plan_cap, grid_groups, down_off, d_row) || hq == nullptr || plan == nullptr || out == nullptr ||
        (((uintptr_t) hq | (uintptr_t) out) & 15u) != 0)
        throw std::invalid_argument("mk_moe_down: unsupported geometry / token count / pointers");
    ExpArgs a;
    a.xq = nullptr;
    a.plan = plan;
    a.capx = plan_cap;
    a.hq = const_cast<Q81*>(static_cast<const Q81*>(hq));
    a.out = out;
    a.gu_row = 0;
    a.up_off = 0;
    a.down_off = down_off;
    a.d_row = d_row;
    a.n_tok = n_tok;
    if constexpr (kGeomOk) {
        mk_dn_kernel<<<dim3(kDnCh, (unsigned) grid_groups), kDnBS, 0, static_cast<cudaStream_t>(stream)>>>(a);
        check_launch("mk_moe_down");
    }
#else
    (void) hq; (void) n_tok; (void) plan; (void) plan_cap; (void) grid_groups; (void) out; (void) down_off; (void) d_row; (void) stream;
    throw std::invalid_argument("mk_moe_down: CUDA only");
#endif
}

bool mk_moe_gu_supported(int n_tok, long long plan_cap, long long grid_groups, size_t gu_row, size_t up_off) {
#if !defined(__HIPCC__)
    return kGeomOk && n_tok == 2 && grid_groups >= 1 && grid_groups <= plan_cap && grid_groups <= 32 &&
           gu_row == (size_t) kN / 256 * sizeof(BlockIQ4XS) && up_off == (size_t) kFF * gu_row && mk_gu_sm80_ok();
#else
    (void) n_tok; (void) plan_cap; (void) grid_groups; (void) gu_row; (void) up_off;
    return false;
#endif
}

void mk_moe_gu(const void* x_q8_1, int n_tok, const int32_t* plan, long long plan_cap, long long grid_groups, void* hq, size_t gu_row, size_t up_off,
               void* stream) {
#if !defined(__HIPCC__)
    if (!mk_moe_gu_supported(n_tok, plan_cap, grid_groups, gu_row, up_off) || x_q8_1 == nullptr || plan == nullptr || hq == nullptr ||
        (((uintptr_t) x_q8_1 | (uintptr_t) hq) & 15u) != 0)
        throw std::invalid_argument("mk_moe_gu: unsupported geometry / token count / pointers");
    ExpArgs a;
    a.xq = static_cast<const unsigned char*>(x_q8_1);
    a.plan = plan;
    a.capx = plan_cap;
    a.hq = static_cast<Q81*>(hq);
    a.out = nullptr;
    a.gu_row = gu_row;
    a.up_off = up_off;
    a.down_off = 0;
    a.d_row = 0;
    a.n_tok = n_tok;
    if constexpr (kGeomOk) {
        mk_gu2_kernel<MK_GU2_WPB, MK_GU2_NB, MK_GU2_MINB><<<dim3(kGuCh, (unsigned) grid_groups), MK_GU2_WPB * 32, 0, static_cast<cudaStream_t>(stream)>>>(a);
        check_launch("mk_moe_gu");
    }
#else
    (void) x_q8_1; (void) n_tok; (void) plan; (void) plan_cap; (void) grid_groups; (void) hq; (void) gu_row; (void) up_off; (void) stream;
    throw std::invalid_argument("mk_moe_gu: CUDA only");
#endif
}

void mk_moe_experts(const void* x_q8_1, int n_tok, const int32_t* plan, long long plan_cap, void* hq, float* out, size_t gu_row, size_t up_off,
                    size_t down_off, size_t d_row, void* stream) {
#if !defined(__HIPCC__)
    if (!mk_moe_experts_supported(n_tok) || x_q8_1 == nullptr || plan == nullptr || hq == nullptr || out == nullptr || plan_cap < 1 || plan_cap > kMaxG ||
        gu_row != (size_t) kN / 256 * sizeof(BlockIQ4XS) || d_row != (size_t) kFF / 256 * sizeof(BlockQ4K) || up_off != (size_t) kFF * gu_row ||
        down_off != 2 * up_off || (((uintptr_t) x_q8_1 | (uintptr_t) hq | (uintptr_t) out) & 15u) != 0)
        throw std::invalid_argument("mk_moe_experts: unsupported geometry / token count / pointers");
    ExpArgs a;
    a.xq = static_cast<const unsigned char*>(x_q8_1);
    a.plan = plan;
    a.capx = plan_cap;
    a.hq = static_cast<Q81*>(hq);
    a.out = out;
    a.gu_row = gu_row;
    a.up_off = up_off;
    a.down_off = down_off;
    a.d_row = d_row;
    a.n_tok = n_tok;
    if constexpr (kGeomOk) {
        const cudaStream_t st = static_cast<cudaStream_t>(stream);
        mk_gu_kernel<<<dim3(kGuCh, (unsigned) plan_cap), kBS, 0, st>>>(a);
        mk_dn_kernel<<<dim3(kDnCh, (unsigned) plan_cap), kDnBS, 0, st>>>(a);
        check_launch("mk_moe_experts");
    }
#else
    (void) x_q8_1; (void) n_tok; (void) plan; (void) plan_cap; (void) hq; (void) out; (void) gu_row; (void) up_off; (void) down_off;
    (void) d_row; (void) stream;
    throw std::invalid_argument("mk_moe_experts: CUDA only");
#endif
}

}  // namespace strata::kernels
