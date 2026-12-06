// src/core/dflash2_attn_g_test.cpp - the 2 K/V head x 8 query head attention (the Qwen4-35B-A3B drafter, df2_attention_g) against the 8 x 4 one (Flash-Next, df2_attention).
//
// Qwen4's K/V head j serves query heads 8j .. 8j + 7: the same as two Flash-Next K/V heads 2j, 2j + 1 that hold copies of it.  So the two kernels get the same problem and
// must agree on every output row (up to the planar int8 quantization's rounding: the 2 x 8 kernel splits the keys in chunks of 64, the 8 x 4 one in chunks of 128, so the
// softmax partials are combined in another order).  Also checks a context that wraps the ring, a short context, and a stale-tag slot.
//
//     dflash2_attn_g_test        (CUDA sm_80+)
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::kernels;

namespace {

float frand(uint32_t& st) {
    st = st * 1664525u + 1013904223u;
    return (float) ((st >> 8) & 0xffff) / 32768.0f - 1.0f;
}

template <typename T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc((void**) &d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

bool run(int32_t s, int window, bool stale) {
    const int ring = 2064, HD = 128, R = 8;
    uint32_t st = 12345u + (uint32_t) s;
    // Qwen4: q [8][16][128], K/V rings [2][ring][128], the block's keys [8][2][128]
    std::vector<float> q((size_t) R * 16 * HD), kr((size_t) 2 * ring * HD), vr(kr.size()), kb((size_t) R * 2 * HD), vb(kb.size());
    for (float* v : {q.data(), kr.data(), vr.data(), kb.data(), vb.data()}) (void) v;
    for (auto& x : q) x = frand(st) * 2.0f;
    for (auto& x : kr) x = frand(st) * 2.0f;
    for (auto& x : vr) x = frand(st);
    for (auto& x : kb) x = frand(st) * 2.0f;
    for (auto& x : vb) x = frand(st);
    // the same problem as Flash-Next's 8 K/V heads (heads 4..7 and query heads 16..31 unused: zeros)
    std::vector<float> qf((size_t) R * 32 * HD, 0.0f), krf((size_t) 8 * ring * HD, 0.0f), vrf(krf.size(), 0.0f), kbf((size_t) R * 8 * HD, 0.0f), vbf(kbf.size(), 0.0f);
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < 16; ++h)
            for (int d = 0; d < HD; ++d) qf[((size_t) r * 32 + h) * HD + d] = q[((size_t) r * 16 + h) * HD + d];
    for (int kf = 0; kf < 4; ++kf) {
        const int j = kf / 2;
        for (size_t i = 0; i < (size_t) ring * HD; ++i) { krf[(size_t) kf * ring * HD + i] = kr[(size_t) j * ring * HD + i]; vrf[(size_t) kf * ring * HD + i] = vr[(size_t) j * ring * HD + i]; }
        for (int r = 0; r < R; ++r)
            for (int d = 0; d < HD; ++d) { kbf[((size_t) r * 8 + kf) * HD + d] = kb[((size_t) r * 2 + j) * HD + d]; vbf[((size_t) r * 8 + kf) * HD + d] = vb[((size_t) r * 2 + j) * HD + d]; }
    }
    // tags: every slot holds the position the attention expects (epoch 3), except (stale) one slot
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    std::vector<int64_t> tag((size_t) ring, -1);
    for (int p = lo; p < s; ++p) tag[(size_t) (p % ring)] = ((int64_t) 3 << 32) | p;
    if (stale && s - lo > 10) tag[(size_t) ((s - 7) % ring)] = ((int64_t) 2 << 32) | (s - 7);
    const int32_t epoch = 3;
    float *dq = upload(q), *dkr = upload(kr), *dvr = upload(vr), *dkb = upload(kb), *dvb = upload(vb);
    float *dqf = upload(qf), *dkrf = upload(krf), *dvrf = upload(vrf), *dkbf = upload(kbf), *dvbf = upload(vbf);
    int64_t* dtag = upload(tag);
    int32_t* dep = upload(std::vector<int32_t>{epoch});
    int32_t* dpos = upload(std::vector<int32_t>{s});
    float *part4 = nullptr, *partf = nullptr, *xd4 = nullptr, *xdf = nullptr;
    int8_t *xq4 = nullptr, *xqf = nullptr;
    cudaMalloc((void**) &part4, (size_t) df2_attn_max_chunks(2, 8) * 2 * 64 * 130 * 4);
    cudaMalloc((void**) &partf, (size_t) kDf2MaxChunks * 8 * 32 * 130 * 4);
    cudaMalloc((void**) &xq4, (size_t) R * 2048);
    cudaMalloc((void**) &xd4, (size_t) R * 64 * 4);
    cudaMalloc((void**) &xqf, (size_t) R * 4096);
    cudaMalloc((void**) &xdf, (size_t) R * 128 * 4);
    df2_attention_g(dq, dkr, dvr, dkb, dvb, dpos, ring, window, part4, xq4, xd4, nullptr, dtag, dep, 2, 8);
    // the Flash-Next kernel reads its own tag array: the same stamps for the copies (the ring is shared by slot, not by head)
    df2_attention(dqf, dkrf, dvrf, dkbf, dvbf, dpos, ring, window, partf, xqf, xdf, nullptr, dtag, dep);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error: %s\n", cudaGetErrorString(cudaGetLastError())); return false; }
    std::vector<int8_t> q4((size_t) R * 2048), qF((size_t) R * 4096);
    std::vector<float> d4((size_t) R * 64), dF((size_t) R * 128);
    cudaMemcpy(q4.data(), xq4, q4.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(d4.data(), xd4, d4.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(qF.data(), xqf, qF.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(dF.data(), xdf, dF.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0.0, amax_all = 0.0;
    size_t bad = 0;
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < 64; ++b) {
            for (int i = 0; i < 32; ++i) {
                const float a = (float) q4[(size_t) r * 2048 + b * 32 + i] * d4[(size_t) r * 64 + b];
                const float f = (float) qF[(size_t) r * 4096 + b * 32 + i] * dF[(size_t) r * 128 + b];
                amax_all = std::fmax(amax_all, std::fabs(f));
                const double e = std::fabs((double) a - f);
                worst = std::fmax(worst, e);
                if (e > 0.02 * (double) std::fmax(d4[(size_t) r * 64 + b] * 127.0f, 1e-6f) + 1e-6) ++bad;
            }
        }
    std::printf("s=%d window=%d%s: max |dequant diff| %.5f (output amax %.4f), %zu of %d values outside 2%% of the block max\n", s, window, stale ? " stale-tag" : "", worst, amax_all, bad,
                R * 2048);
    for (void* p : {(void*) dq, (void*) dkr, (void*) dvr, (void*) dkb, (void*) dvb, (void*) dqf, (void*) dkrf, (void*) dvrf, (void*) dkbf, (void*) dvbf, (void*) dtag, (void*) dep,
                    (void*) dpos, (void*) part4, (void*) partf, (void*) xq4, (void*) xd4, (void*) xqf, (void*) xdf})
        cudaFree(p);
    return bad == 0;
}

}  // namespace

int main() {
    if (!df2_attention_geometry_ok(2, 8)) { std::printf("the 2 x 8 attention is not available on this build / card\n"); return 2; }
    bool ok = true;
    ok = run(5000, 2048, false) && ok;    // a full window, the ring wrapped (5000 % 2064)
    ok = run(2047, 2048, false) && ok;    // the context just under the window
    ok = run(300, 2048, false) && ok;     // short
    ok = run(0, 2048, false) && ok;       // no context: the block's own keys only
    ok = run(9000, 2048, true) && ok;     // a slot whose stamp is stale
    ok = run(9000, 512, false) && ok;     // a window shorter than the ring
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
