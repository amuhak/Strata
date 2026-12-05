// include/strata/kernels/mk_moe_fused.hpp - fused front and tail of the MoE decode block (device hits, doorbell graph).
//
// Bitwise what the kernels they replace produce (the replaced launches are named per function); geometry-bound: the compiled geometry must be
// 256 experts, n_embd a multiple of 512, k <= 8 (the q4_lite shape), 1..min(4, 32/k) tokens, CUDA only (the bf16 router dot keeps the FTZ
// arithmetic of native_bf16.cu, which is compiled with --use_fast_math, through inline PTX).  `mk_moe_*_supported` says whether a call is covered.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Bytes of the front's workspace (counters, logits, exponentials).  Zero it once (cudaMemset) before the first launch; the kernel leaves
/// it zeroed for the next one.  One workspace per concurrently running front.
size_t mk_moe_front_ws_bytes();
bool mk_moe_front_supported(int n_tok);

/// ONE launch for: bf16_gemv_fp32_mmvf_cols (router logits, internal) + router_top10 (ids, weights) + resident_hits_plan (plan) +
/// doorbell_publish_res_skip (m_ids slot, m_x if any expert misses, m_seq bump, skip word = ring when all resident) +
/// quantize_q8_1_rows (xq = block_q8_1 rows of x, 36 B / 32 values).
/// x [n_tok][n_embd] f32, w_router bf16 [n_expert][n_embd], ids [n_tok][k], weights [n_tok][k], res_layer [n_expert] (expert -> slot or -1),
/// plan sized as resident_hits_plan's with capacity plan_cap (>= n_tok * k), m_ids the step's own ids slot.  `skip` may be null.
/// The kernel's last blocks wait for the first ones: needs one block per SM free.  `low_latency` (STRATA_MK_FRONT2, default on): the router logits reach
/// the helper blocks as flagged 64-bit words (no fence, atomic or counter on the path; the last M blocks of the grid are the helpers and the ids' host
/// copy is fenced by a spare warp beside the plan); false: the first version (arrival tickets).  Same bytes either way; the workspace is shared.
void mk_moe_front(const float* x, const uint16_t* w_router, int n_tok, void* ws, int32_t* ids, float* weights, const int32_t* res_layer,
                  const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan, long long plan_cap, float* m_x,
                  int32_t* m_ids, uint32_t* m_seq, uint32_t* skip, uint32_t ring, void* xq, void* stream, bool low_latency = true);

bool mk_moe_tail_supported(int n_tok);
/// ONE launch for: wait_flag_ge_or / wait_flag_ge (skip == nullptr: wait unconditionally) + copy_rows_from_mapped + moe_hit_add +
/// native_moe_combine_multi (the k-wide vec4 combine): output[t] = sum over ranks of part * weight (first product rounded, then FMAs in rank
/// order) + shared, a part being 0.0f + hits[row] for the plan's hit rows and the mapped m_ymiss row otherwise.  `parts` is not materialised.
void mk_moe_tail(const float* hits, const float* weights, const float* shared, float* output, const float* m_ymiss, const int32_t* plan,
                 long long plan_cap, int n_tok, const uint32_t* m_flag, uint32_t ring, const uint32_t* skip, void* stream);

}  // namespace strata::kernels
