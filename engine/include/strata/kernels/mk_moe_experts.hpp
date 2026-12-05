// include/strata/kernels/mk_moe_experts.hpp - the expert stage of the MoE decode block, two launches (mk_moe_bench's fused2).
//
// Replaces native_expert_grouped's native_gu_fused_kernel<23> + native_down_lds_kernel<12> (IQ4_XS gate/up + SwiGLU + q8_1 h, Q4_K down)
// with the same per-(row, entry) arithmetic in the same order, so `out` is bitwise theirs.  Geometry-bound: compiled n_embd 2048, expert ff
// 512, blob = [gate rows | up rows | down rows] with gate/up 1088 B and down 288 B per row, 1..4 tokens, CUDA only.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

bool mk_moe_experts_supported(int n_tok);
/// Bytes of the h scratch (the q8_1 rows of h = silu(gate) * up, one per entry).
size_t mk_moe_experts_hq_bytes(long long plan_cap);

/// x_q8_1: block_q8_1 rows [n_tok][n_embd / 32] (the front's output); plan: resident_hits_plan's plan with capacity plan_cap;
/// out [plan_cap][n_embd] f32: row dst[e] of entry e (native_expert_grouped's `out`).
void mk_moe_experts(const void* x_q8_1, int n_tok, const int32_t* plan, long long plan_cap, void* hq, float* out, size_t gu_row, size_t up_off,
                    size_t down_off, size_t d_row, void* stream);

/// The gate/up launch alone (mk_gu2_kernel: row-pipelined through shared memory), for the same h image native_expert_grouped_gu makes ([entry][n_ff / 32]
/// block_q8_1 rows in `hq`): IQ4_XS gate/up of the compiled geometry, 1 or 2 tokens (a group then holds at most 2 entries), bitwise native_gu_fused_kernel<23>.
bool mk_moe_gu_supported(int n_tok, long long plan_cap, long long grid_groups, size_t gu_row, size_t up_off);
void mk_moe_gu(const void* x_q8_1, int n_tok, const int32_t* plan, long long plan_cap, long long grid_groups, void* hq, size_t gu_row, size_t up_off,
               void* stream);

/// The down launch alone (mk_dn_kernel), for an h image made by native_expert_grouped_gu (the same [entry][n_ff / 32] block_q8_1 rows).
/// `plan_cap` is the plan's capacity (its layout), `grid_groups` (<= plan_cap, <= 32) the launch's groups (native_expert_grouped's cap_groups: n_tok * K); the bytes
/// of `out` are native_down_lds_kernel<12>'s.
bool mk_moe_down_supported(int n_tok, long long plan_cap, long long grid_groups, size_t down_off, size_t d_row);
void mk_moe_down(const void* hq, int n_tok, const int32_t* plan, long long plan_cap, long long grid_groups, float* out, size_t down_off, size_t d_row,
                 void* stream);

}  // namespace strata::kernels
