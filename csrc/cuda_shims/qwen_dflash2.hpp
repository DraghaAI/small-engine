#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Vendor-free Phase 5 DFlash 2 block speculative drafter CUDA shims
// (RadixArk/Qwen4-35B-A3B-Dflash2: hidden=2048, inter=6144, layers=5,
// 16Q/2KV head_dim=128, block_size=8, sliding_window=2048, standard Qwen3
// RMSNorm x*rstd*w, NeoX RoPE theta=1e7, grouped conv taps=2 group=16,
// selector rank=256 top_k=16).
// Public BF16 tensors use uint16_t wire representation for C/Rust ABI stability.

int32_t qwen_dflash2_init(int32_t device);
const char* qwen_dflash2_last_error(void);

// Standard Qwen3 RMSNorm (NOT 1+w): out[r, c] = bf16(x[r, c] * rstd * weight[c]).
// In-place (out == x) is supported.
int32_t qwen_dflash2_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int32_t rows,
    int32_t hidden,
    float epsilon,
    cudaStream_t stream);

// Fused residual add + standard Qwen3 RMSNorm:
//   res_out[r, c]  = bf16(bf16_to_f32(residual[r, c]) + bf16_to_f32(x[r, c]))
//   norm_out[r, c] = bf16(bf16_to_f32(res_out[r, c]) * rstd * bf16_to_f32(weight[c]))
// In-place (res_out == residual) is supported. If norm_out == nullptr and
// weight == nullptr, performs residual add only.
int32_t qwen_dflash2_add_rmsnorm_bf16(
    const uint16_t* residual,
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* res_out,
    uint16_t* norm_out,
    int32_t rows,
    int32_t hidden,
    float epsilon,
    cudaStream_t stream);

// SwiGLU activation: gate_up [rows, 2 * intermediate_size] BF16 ([gate | up] per row)
// -> out [rows, intermediate_size] BF16 = bf16(silu(gate) * up).
int32_t qwen_dflash2_swiglu_bf16(
    const uint16_t* gate_up,
    uint16_t* out,
    int32_t rows,
    int32_t intermediate_size,
    cudaStream_t stream);

// DFlashGroupedConv prepare (side 0):
//   x:           [tokens, hidden] BF16
//   proj:        [tokens, 2 * taps * num_groups] BF16, laid out as [side, tap, group]
//   base_kernel: [2, taps, hidden] BF16 (side 0 at +0, side 1 at +taps*hidden)
//   out:         [tokens, hidden] BF16 (must not alias x when taps > 1)
// For token t (pos = t % block_size), channel c = g * group_size + off:
//   out[t, c] = bf16(sum_{j=0..taps-1, j<=pos} (base[0, j, c] + delta(t, 0, j, g)) * x[t - j, c]).
int32_t qwen_dflash2_grouped_conv_prepare(
    const uint16_t* x,
    const uint16_t* proj,
    const uint16_t* base_kernel,
    uint16_t* out,
    int32_t tokens,
    int32_t hidden,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    cudaStream_t stream);

// DFlashGroupedConv finish (side 1) + residual add + standard Qwen3 RMSNorm:
//   conv_out[t, c] = bf16(sum_{j=0..taps-1, j<=pos} (base[1, j, c] + delta(t, 1, j, g)) * x[t - j, c])
//   res_out[t, c]  = bf16(bf16_to_f32(residual[t, c]) + bf16_to_f32(conv_out[t, c]))
//   norm_out[t, c] = bf16(bf16_to_f32(res_out[t, c]) * rstd * bf16_to_f32(norm_weight[c]))
// In-place (res_out == residual) is supported. If norm_out == nullptr and
// norm_weight == nullptr, skips RMSNorm and writes res_out only.
int32_t qwen_dflash2_grouped_conv_finish_add_rmsnorm(
    const uint16_t* x,
    const uint16_t* proj,
    const uint16_t* base_kernel,
    const uint16_t* residual,
    const uint16_t* norm_weight,
    uint16_t* res_out,
    uint16_t* norm_out,
    int32_t tokens,
    int32_t hidden,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    float epsilon,
    cudaStream_t stream);

// Fused BF16 conv_proj GEMM + DFlashGroupedConv prepare (side 0):
//   out_proj[tokens, 2*taps*num_groups] = x @ proj_w_bf16^T
//   out_conv[tokens, hidden] = grouped_conv_prepare(x, out_proj, base_kernel)
// Falls back cleanly to separate GEMM + prepare for non-standard shapes.
int32_t qwen_dflash2_conv_proj_prepare_bf16(
    const uint16_t* x,
    const uint16_t* proj_w_bf16,
    const uint16_t* base_kernel,
    uint16_t* out_proj,
    uint16_t* out_conv,
    int32_t tokens,
    int32_t hidden,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    cudaStream_t stream);

// Fused NVFP4 conv_proj GEMM + DFlashGroupedConv prepare (side 0):
//   out_proj[tokens, 2*taps*num_groups] = x @ dequant(proj_w)^T
//   out_conv[tokens, hidden] = grouped_conv_prepare(x, out_proj, base_kernel)
// Falls back cleanly to separate NVFP4 GEMM + prepare for non-standard shapes.
int32_t qwen_dflash2_conv_proj_prepare_nvfp4(
    const uint16_t* x,
    const uint8_t* proj_w_fp4,
    const uint8_t* proj_w_bs,
    const float* proj_w_gs,
    const uint16_t* base_kernel,
    uint16_t* out_proj,
    uint16_t* out_conv,
    int32_t tokens,
    int32_t hidden,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    cudaStream_t stream);

// Standard per-head QK RMSNorm (x*rstd*w) + half-split NeoX RoPE on [0..rotary_dim).
//   q_in/q_out: [tokens, q_heads, head_dim] BF16 (both may be null to skip Q)
//   k_in/k_out: [tokens, kv_heads, head_dim] BF16 (both may be null to skip K)
//   q_norm_w/k_norm_w: [head_dim] BF16 (null skips RMSNorm on that tensor, RoPE only)
//   positions:  [tokens] int32 device pointer
// In-place (q_out == q_in, k_out == k_in) is supported.
int32_t qwen_dflash2_qk_norm_rope_bf16(
    const uint16_t* q_in,
    const uint16_t* k_in,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    uint16_t* q_out,
    uint16_t* k_out,
    int32_t tokens,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    float epsilon,
    cudaStream_t stream);

// Strided QK RMSNorm + half-split NeoX RoPE + optional V unpack into contiguous buffers.
// Supports both fused QKV ([tokens, q_dim + 2*kv_dim]) and separate Q + fused KV ([tokens, 2*kv_dim]).
//   q_in:  token t at q_in + t * q_row_stride (nullable with q_out to skip Q)
//   k_in:  token t at k_in + t * k_row_stride (nullable with k_out to skip K)
//   v_in:  token t at v_in + t * v_row_stride (nullable with v_out to skip V)
//   q_out: [tokens, q_heads, head_dim] contiguous BF16 (in-place allowed when q_row_stride == q_heads*head_dim)
//   k_out: [tokens, kv_heads, head_dim] contiguous BF16
//   v_out: [tokens, kv_heads, head_dim] contiguous BF16
int32_t qwen_dflash2_qkv_norm_rope_split_bf16(
    const uint16_t* q_in,
    int32_t q_row_stride,
    const uint16_t* k_in,
    int32_t k_row_stride,
    const uint16_t* v_in,
    int32_t v_row_stride,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    uint16_t* q_out,
    uint16_t* k_out,
    uint16_t* v_out,
    int32_t tokens,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    float epsilon,
    cudaStream_t stream);

// Append context KV tokens into per-slot ring KV cache [num_slots, ring_cap, kv_heads, head_dim] BF16.
// For token t:
//   s = seq_ids ? seq_ids[t] : 0;  slot = slot_ids ? slot_ids[s] : s;
//   p = positions[t];  ring_idx = p % ring_cap (skipped if p < 0).
// If k_norm_w != nullptr, fuses per-head standard RMSNorm + half-split NeoX RoPE on k_in
// before writing to k_ring; otherwise copies k_in directly. Always copies v_in to v_ring.
int32_t qwen_dflash2_kv_ring_append_bf16(
    const uint16_t* k_in,
    const uint16_t* v_in,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    const int32_t* seq_ids,
    const int32_t* slot_ids,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t tokens,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t ring_cap,
    float rope_theta,
    float epsilon,
    cudaStream_t stream);

// Strided variant of qwen_dflash2_kv_ring_append_bf16 for fused [k_proj; v_proj] output
// where token t's K starts at k_in + t * k_row_stride and V starts at v_in + t * v_row_stride.
int32_t qwen_dflash2_kv_ring_append_strided_bf16(
    const uint16_t* k_in,
    int32_t k_row_stride,
    const uint16_t* v_in,
    int32_t v_row_stride,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    const int32_t* seq_ids,
    const int32_t* slot_ids,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t tokens,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t ring_cap,
    float rope_theta,
    float epsilon,
    cudaStream_t stream);

// Query required scratch workspace bytes for qwen_dflash2_block_attn_splitkv_bf16.
int32_t qwen_dflash2_block_attn_workspace_bytes(
    int32_t batch_size,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t ring_cap,
    int64_t* out_bytes);

// DFlash 2 Sliding-Window Ring-KV + Block Split-KV Attention (BF16).
//   q_blk:        [batch_size, block_size, q_heads, head_dim] BF16
//   k_blk/v_blk:  [batch_size, block_size, kv_heads, head_dim] BF16
//   k_ring/v_ring: [num_slots, ring_cap, kv_heads, head_dim] BF16 (nullable if all prefix_lens==0)
//   prefix_lens:  [batch_size] int32 device pointer
//   valid_starts: optional [batch_size] int32 device pointer (null => 0; <0 or >=prefix_len skips ring)
//   slot_ids:     optional [batch_size] int32 device pointer (null => slot s = seq s)
//   out:          [batch_size, block_size, q_heads, head_dim] BF16
// Each query row qr in [0..block_size) at logical position prefix_len + qr attends to:
//   1. Prefix ring positions pos in [max(0, prefix_len - ring_cap, valid_start)..prefix_len - 1]
//      (skipped when valid_start < 0 || valid_start >= prefix_len)
//      satisfying (window_size <= 0 || prefix_len + qr <= pos + window_size),
//   2. Block tokens kb in [0..block_size) of k_blk/v_blk, with causal masking (kb <= qr)
//      when is_causal != 0, or bidirectional when is_causal == 0.
// If scale <= 0.0f, defaults to 1.0f / sqrtf(head_dim).
// Pass workspace=nullptr, workspace_bytes=0 to use a cached per-device buffer
// (CUDA-graph safe after warmup).
int32_t qwen_dflash2_block_attn_splitkv_bf16(
    const uint16_t* q_blk,
    const uint16_t* k_blk,
    const uint16_t* v_blk,
    const uint16_t* k_ring,
    const uint16_t* v_ring,
    const int32_t* prefix_lens,
    const int32_t* valid_starts,
    const int32_t* slot_ids,
    uint16_t* out,
    int32_t batch_size,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t ring_cap,
    int32_t window_size,
    int32_t is_causal,
    float scale,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

// CandidateSelector greedy lattice walk:
//   candidate_ids: [batch_size, num_slots, top_k] int32
//   unary_logits:  [batch_size, num_slots, top_k] float32
//   h_proj:        [batch_size, num_slots, rank] BF16
//   pred_codebook: [vocab_size, rank] BF16
//   succ_codebook: [vocab_size, rank] BF16
//   anchor_ids:    [batch_size] int32
//   draft_out:     [batch_size, num_slots] int32
//   draft_scores:  optional [batch_size, num_slots] float32 (nullable)
// Ties break in favor of smaller candidate index c in [0..top_k).
int32_t qwen_dflash2_selector_walk(
    const int32_t* candidate_ids,
    const float* unary_logits,
    const uint16_t* h_proj,
    const uint16_t* pred_codebook,
    const uint16_t* succ_codebook,
    const int32_t* anchor_ids,
    int32_t* draft_out,
    float* draft_scores,
    int32_t batch_size,
    int32_t num_slots,
    int32_t top_k,
    int32_t rank,
    int32_t vocab_size,
    cudaStream_t stream);

// Query required scratch workspace bytes for qwen_dflash2_lm_head_*_topk16.
int32_t qwen_dflash2_lm_head_topk16_workspace_bytes(
    int32_t num_rows,
    int32_t vocab_size,
    int64_t* out_bytes);

// Fused NVFP4 lm_head GEMM + exact sorted descending top-16 per row (ZERO full-vocab HBM write).
//   x_bf16:     [num_rows, hidden_size] BF16
//   w_fp4:      [vocab_size, hidden_size / 2] uint8 packed E2M1 nibbles
//   w_block_sc: [vocab_size, hidden_size / 16] uint8 E4M3 block scales
//   row_gs:     [vocab_size] float32 per-row global scales
//   out_ids:    [num_rows, 16] int32 (descending logit order; ties break to smaller token ID)
//   out_vals:   [num_rows, 16] float32
// Pass workspace=nullptr, workspace_bytes=0 to use a cached per-device scratch buffer
// (CUDA-graph safe after warmup).
int32_t qwen_dflash2_lm_head_nvfp4_topk16(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    int32_t* out_ids,
    float* out_vals,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

// Fused NVFP4 lm_head GEMM + exact Top-1 argmax per row (SM120a FP16 Tensor Core fast path).
//   x_bf16:     [num_rows, hidden_size] BF16
//   w_fp4:      [vocab_size, hidden_size / 2] uint8 packed E2M1 nibbles
//   w_block_sc: [vocab_size, hidden_size / 16] uint8 E4M3 block scales
//   row_gs:     [vocab_size] float32 per-row global scales
//   out_ids:    [num_rows] int32 (argmax token ID per row; ties break to smaller token ID)
// Pass workspace=nullptr, workspace_bytes=0 to use a cached per-device scratch buffer
// (CUDA-graph safe after warmup).
int32_t qwen_dflash2_lm_head_nvfp4_argmax(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    int32_t* out_ids,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

// Fused FP8 (E4M3 rowwise) lm_head GEMM + exact sorted descending top-16 fallback.
int32_t qwen_dflash2_lm_head_fp8_topk16(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* row_scales,
    int32_t* out_ids,
    float* out_vals,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

// Fused FP8 (E4M3 block-128) lm_head GEMM + exact sorted descending top-16.
// Same ABI and workspace contract as qwen_dflash2_lm_head_fp8_topk16, except
// the scale argument is a block-scale table instead of per-row scales:
//   w_fp8:        [vocab_size, hidden_size] uint8 E4M3, row-major
//   block_scales: [ceil(vocab_size / 128), ceil(hidden_size / 128)] float32,
//                 indexed [n / 128, k / 128]
// Optional export: callers must probe for the symbol and fall back when absent.
int32_t qwen_dflash2_lm_head_fp8_block128_topk16(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* block_scales,
    int32_t* out_ids,
    float* out_vals,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

// Fused BF16 lm_head GEMM + exact sorted descending top-16 fallback.
int32_t qwen_dflash2_lm_head_bf16_topk16(
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    int32_t* out_ids,
    float* out_vals,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

// Vendor-free BF16 GEMM: out[M, N] = x[M, K] @ w[N, K]^T (+ optional bias[N]).
//   M <= 16: warp-per-row pad72 SMEM decode GEMM with uint4 16B loads & dual FFMA2.
//   M >  16: tiled 64x64x32 double-buffered cp.async mma.sync.aligned.m16n8k16 Tensor Core GEMM.
int32_t qwen_dflash2_gemm_bf16_nt(
    const uint16_t* x,
    const uint16_t* w,
    const uint16_t* bias,
    uint16_t* out,
    int32_t m,
    int32_t n,
    int32_t k,
    cudaStream_t stream);

// Load-time BF16 -> NVFP4 weight quantizer (cols % 16 == 0):
//   src_bf16:     [rows, cols] BF16
//   dst_fp4:      [rows, cols / 2] uint8 packed E2M1 nibbles (even | (odd << 4))
//   dst_block_sc: [rows, cols / 16] uint8 E4M3 block scales
//   dst_row_gs:   [rows] float32 per-row global scales
int32_t qwen_dflash2_quantize_bf16_to_nvfp4(
    const uint16_t* src_bf16,
    uint8_t* dst_fp4,
    uint8_t* dst_block_sc,
    float* dst_row_gs,
    int32_t rows,
    int32_t cols,
    cudaStream_t stream);

// NVFP4 weight-only / FP16 Tensor Core GEMM: out[M, N] = x[M, K] @ dequant(w[N, K])^T (BF16).
//   x_bf16:     [m, k] BF16
//   w_fp4:      [n, k / 2] uint8 packed E2M1 nibbles
//   w_block_sc: [n, k / 16] uint8 E4M3 block scales
//   row_gs:     [n] float32 per-row global scales
//   out_bf16:   [m, n] BF16
int32_t qwen_dflash2_gemm_nvfp4_nt(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    uint16_t* out_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    cudaStream_t stream);

// Copy target hidden states into an auxiliary capture slot:
//   src_hidden: [tokens, hidden] BF16
//   dst_aux:    [tokens, num_slots * hidden] BF16
// Copies src_hidden[t, d] -> dst_aux[t, slot_idx * hidden + d].
int32_t qwen_dflash2_copy_aux_slot_bf16(
    const uint16_t* src_hidden,
    uint16_t* dst_aux,
    int32_t tokens,
    int32_t hidden,
    int32_t num_slots,
    int32_t slot_idx,
    cudaStream_t stream);

// Batched multi-token causal depthwise conv1d + SiLU verification with per-step
// state checkpoints. Bit-exact match to sequential qwen_gdn_conv1d_decode_indexed:
//   x, output:         [batch * block_size, channels] BF16 (seq s at rows s*block_size + t)
//   weight:            [channels, kernel_size] BF16 (kernel_size=4 for Qwen4 GDN)
//   conv_state_pool:   [num_slots, kernel_size - 1, channels] FP32 (matching qwen_gdn.cu)
//   state_indices:     optional [batch] int32 (null => slot = seq)
//   state_checkpoints: optional [batch * block_size, kernel_size - 1, channels] FP32
// Leaves conv_state_pool[slot] at the post-step (t = block_size - 1) state.
int32_t qwen_dflash2_conv1d_verify_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    float* conv_state_pool,
    const int32_t* state_indices,
    uint16_t* output,
    float* state_checkpoints,
    int32_t batch,
    int32_t block_size,
    int32_t channels,
    int32_t kernel_size,
    cudaStream_t stream);

// Batched multi-token Split-8 GDN recurrent verification with per-step state
// checkpoints. Bit-exact match to sequential qwen_gdn_recurrent_decode_indexed{_bf16}:
//   q, k:              [batch * block_size, qk_heads, key_dim] BF16
//   v, z, output:      [batch * block_size, v_heads, value_dim] BF16
//   a, b:              [batch * block_size, v_heads] BF16
//   a_log, dt_bias:    [v_heads] BF16; norm_weight: [value_dim] BF16
//   state_pool:        [num_slots, v_heads, key_dim, value_dim] (BF16 if state_is_bf16 != 0 else FP32)
//   state_indices:     optional [batch] int32 (null => slot = seq)
//   state_checkpoints: optional [batch * block_size, v_heads, key_dim, value_dim] (same dtype as state_pool)
// Leaves state_pool[slot] at the post-step (t = block_size - 1) state.
int32_t qwen_dflash2_gdn_verify_split8(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* z,
    const uint16_t* a,
    const uint16_t* b,
    const uint16_t* a_log,
    const uint16_t* dt_bias,
    const uint16_t* norm_weight,
    void* state_pool,
    const int32_t* state_indices,
    uint16_t* output,
    void* state_checkpoints,
    int32_t state_is_bf16,
    int32_t batch,
    int32_t block_size,
    int32_t qk_heads,
    int32_t v_heads,
    int32_t key_dim,
    int32_t value_dim,
    float epsilon,
    cudaStream_t stream);

// Lean verification uses an FP32 replay log in place of full recurrent-state
// checkpoints. It requires key_dim == value_dim == 128 and leaves state_pool
// at the pre-verify state until qwen_dflash2_commit_lean_multi is called.
int64_t qwen_dflash2_gdn_lean_log_bytes(int32_t num_tokens, int32_t v_heads);

int32_t qwen_dflash2_gdn_verify_lean(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* z,
    const uint16_t* a,
    const uint16_t* b,
    const uint16_t* a_log,
    const uint16_t* dt_bias,
    const uint16_t* norm_weight,
    void* state_pool,
    const int32_t* state_indices,
    uint16_t* output,
    void* replay_log,
    int32_t state_is_bf16,
    int32_t batch,
    int32_t block_size,
    int32_t qk_heads,
    int32_t v_heads,
    int32_t key_dim,
    int32_t value_dim,
    float epsilon,
    cudaStream_t stream);

struct QwenDflash2LeanGdnLayer {
    const float* replay_log;
    void* ssm_pool;
    const uint8_t* conv_checkpoints;
    uint8_t* conv_pool;
};

// layers is a host array of device pointers, copied at launch. Replays the
// anchor plus the accepted draft prefix, and restores the matching conv state
// when verification did not accept the entire block.
int32_t qwen_dflash2_commit_lean_multi(
    const QwenDflash2LeanGdnLayer* layers,
    int32_t num_layers,
    const int32_t* state_indices,
    const int32_t* accepted_idx,
    int32_t state_is_bf16,
    int32_t batch,
    int32_t block_size,
    int32_t v_heads,
    int64_t conv_bytes_per_slot,
    cudaStream_t stream);

// Generic vectorized D2D rollback/commit of indexed state checkpoints:
// For each s in [0..batch), slot = state_indices ? state_indices[s] : s,
// acc = accepted_idx[s]. If 0 <= acc < block_size - 1, copies bytes_per_slot from
// checkpoints + (s * block_size + acc) * bytes_per_slot -> state_pool + slot * bytes_per_slot.
int32_t qwen_dflash2_commit_indexed_state(
    const void* checkpoints,
    void* state_pool,
    const int32_t* state_indices,
    const int32_t* accepted_idx,
    int32_t batch,
    int32_t block_size,
    int64_t bytes_per_slot,
    cudaStream_t stream);

// Vectorized BF16 embedding row gather:
//   table:     [vocab_size, hidden] BF16
//   token_ids: [num_tokens] int32
//   out:       [num_tokens, hidden] BF16
int32_t qwen_dflash2_gather_bf16_rows(
    const uint16_t* table,
    const int32_t* token_ids,
    uint16_t* out,
    int32_t num_tokens,
    int32_t hidden,
    int32_t vocab_size,
    cudaStream_t stream);

// Self-test against exact CPU references. Writes 4 floats to `trace` (device or host ptr):
//   trace[0]: max(DFlashGroupedConv, QK-norm + NeoX RoPE, copy_aux_slot, gather_bf16_rows)
//   trace[1]: max(Ring KV + block attention, conv1d_verify_bf16 + commit_indexed_state)
//   trace[2]: max(BF16 GEMM, gdn_verify_split8 FP32/BF16 + commit_indexed_state)
//   trace[3]: max(NVFP4 lm_head top-16 error, CandidateSelector walk mismatch count)
int32_t qwen_dflash2_self_test(float* trace, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
