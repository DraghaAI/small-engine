#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#ifdef __cplusplus
extern "C" {
#endif

int32_t qwen_attn_qsa_init(int32_t device);
const char* qwen_attn_qsa_last_error(void);

// General packed QSA tail FP32 [sequences,ratio-1,3,head_dim]: each pending
// token has raw k, cos, sin; row zero carries the group-start rotary values.
// A separate tail_len per sequence [0,ratio-1]. k_raw [tokens,head_dim].
// cos/sin cover all dims, identity/zeros outside the leading rotary region.
// k_comp is dense [group_count,head_dim], written in causal group order.
// output_counts [sequences,2]: produced group count, then starting group base.
// group_base is caller-defined cumulative pagination across chunks.
// A zero-copy variant attaches any leftover keys to the existing caller tables.
int32_t qwen_qsa_prepare_compressed_tail_with_base(
    const uint16_t* k_raw, const float* cos, const float* sin,
    const uint16_t* k_norm_weight, float* tail_state,
    int32_t* tail_len, const int32_t* cu_seqlens,
    uint16_t* k_comp, int32_t* output_counts,
    int32_t sequences, int32_t tokens, int32_t head_dim,
    int32_t compress_ratio, int32_t max_groups, float epsilon,
    int32_t group_base, cudaStream_t stream);
int32_t qwen_qsa_prepare_compressed_tail(
    const uint16_t* k_raw, const float* cos, const float* sin,
    const uint16_t* k_norm_weight, float* tail_state,
    int32_t* tail_len, const int32_t* cu_seqlens,
    uint16_t* k_comp, int32_t* output_counts,
    int32_t sequences, int32_t tokens, int32_t head_dim,
    int32_t compress_ratio, int32_t max_groups, float epsilon,
    cudaStream_t stream);

// scores are optional; groups = floor(causal_len/compress_ratio).
// Top groups are descending score (ties lowest index first), in selected_groups.
// token_indices includes all selected whole groups plus always all tail positions;
// output length is min(top_groups, groups)*ratio + causal_len%ratio.
int32_t qwen_qsa_indexer_topk(
    const uint16_t* q_idx, const uint16_t* k_comp, float* scores,
    int32_t* selected_groups, int32_t* token_indices,
    int32_t heads, int32_t head_dim, int32_t groups,
    int32_t compress_ratio, int32_t causal_len, int32_t top_groups,
    cudaStream_t stream);

int32_t qwen_qsa_indexer_topk_int8idx(
    const uint16_t* q_idx, const uint16_t* k_comp, float* scores,
    int32_t* selected_groups, int32_t* token_indices,
    int32_t heads, int32_t head_dim, int32_t groups,
    int32_t compress_ratio, int32_t causal_len, int32_t top_groups,
    cudaStream_t stream);

// Correctness-first dense causal GQA for arbitrary head count/head_dim.
// q [q_heads,head_dim], k/v [kv_len,kv_heads,head_dim], out [q_heads,head_dim].
// Positions start at causal_len - q_len. Optional gate [q_heads,head_dim].
int32_t qwen_qsa_gqa_causal(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, uint16_t* out,
    int32_t q_heads, int32_t kv_heads, int32_t q_len, int32_t kv_len,
    int32_t head_dim, float scale, cudaStream_t stream);

// Fused QSA prep & paged KV + compressed indexer-K store:
// - Splits per-head interleaved (Q, gate) [tokens, q_heads, 2 * head_dim]
// - Applies zero-centered (1+w) q_norm / k_norm / q_idx_norm_w
// - Applies leading partial MRoPE (0..rotary_dim)
// - Scatters normalized/rotary K & raw V to paged k_cache/v_cache via slot_mapping
// - Runs per-seq group-4 k_idx compression into idx_k_cache (always updating cache even when context_len <= 2048)
int32_t qwen_qsa_prep_kv_store(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint16_t* k_cache, uint16_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream);

int32_t qwen_qsa_prep_kv_store_int8idx(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint16_t* k_cache, uint16_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream);

// Batched QSA indexer with dense short-context bypass:
// Skips scoring/selection when context_len[s] <= dense_bypass_len (default 2048).
// When context_len[s] > dense_bypass_len, runs <= 32 KiB SMEM qsa_indexer_topk.
int32_t qwen_qsa_indexer_topk_batched(
    const uint16_t* q_idx, const uint16_t* k_comp,
    const int32_t* k_comp_seq_offsets, const int32_t* context_lens,
    float* scores_scratch, int32_t* selected_groups, int32_t* token_indices,
    int32_t* num_selected_tokens,
    int32_t sequences, int32_t idx_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t top_groups, int32_t sparse_stride,
    int32_t dense_bypass_len, cudaStream_t stream);

int32_t qwen_qsa_indexer_topk_batched_int8idx(
    const uint16_t* q_idx, const uint16_t* k_comp,
    const int32_t* k_comp_seq_offsets, const int32_t* context_lens,
    float* scores_scratch, int32_t* selected_groups, int32_t* token_indices,
    int32_t* num_selected_tokens,
    int32_t sequences, int32_t idx_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t top_groups, int32_t sparse_stride,
    int32_t dense_bypass_len, cudaStream_t stream);

// Paged QSA indexer supporting arbitrary context lengths (e.g. 32K+) across
// non-contiguous KV blocks via block_tables and caller-sized score_stride.
int32_t qwen_qsa_indexer_topk_paged(
    const uint16_t* q_idx, const uint16_t* k_comp,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t idx_rows_per_block,
    const int32_t* req_indices, const int32_t* context_lens,
    float* scores_scratch, int32_t* selected_groups, int32_t* token_indices,
    int32_t* num_selected_tokens,
    int32_t num_queries, int32_t idx_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t top_groups, int32_t sparse_stride,
    int32_t score_stride, int32_t dense_bypass_len, cudaStream_t stream);

int32_t qwen_qsa_indexer_topk_paged_int8idx(
    const uint16_t* q_idx, const uint16_t* k_comp,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t idx_rows_per_block,
    const int32_t* req_indices, const int32_t* context_lens,
    float* scores_scratch, int32_t* selected_groups, int32_t* token_indices,
    int32_t* num_selected_tokens,
    int32_t num_queries, int32_t idx_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t top_groups, int32_t sparse_stride,
    int32_t score_stride, int32_t dense_bypass_len, cudaStream_t stream);

// FA4 Tensor-Core GQA Prefill (D=256 primary, also supports D=64/128):
// Uses mma.sync.aligned.m16n8k16 + double-buffered cp.async + fa4_poly_exp2f (0 SFU) +
// conditional online softmax rescaling (rescale_threshold_log2=8.0) + 0 inter-warp barriers +
// cached ensure_smem_attribute + fused * sigmoid(gate) epilogue.
// Supports dense causal (context_len <= dense_bypass_len) and sparse top-512 4-token gather.
int32_t qwen_qsa_prefill_fa4(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_kv,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv,
    int32_t sparse_stride, int32_t sparse_per_query,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, float rescale_threshold_log2, int32_t dense_bypass_len,
    cudaStream_t stream);

// Query required scratch workspace bytes for qwen_qsa_split_kv_decode.
int32_t qwen_qsa_split_kv_workspace_bytes(
    int32_t batch_size, int32_t q_heads, int32_t head_dim,
    int32_t max_context_len, int64_t* out_bytes);

// GQA 16Q / 2KV Split-KV FlashDecoding:
// 1 CTA per (seq, kv_head, kv_split), holding 8 Q heads per CTA (8x KV bandwidth amp),
// fused * sigmoid(gate) in reduction epilogue. Supports dense bypass (<= 2048) & sparse.
int32_t qwen_qsa_split_kv_decode(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

int32_t qwen_qsa_prep_kv_store_fp4(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream);

int32_t qwen_qsa_prefill_fa4_fp4(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_kv,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv,
    int32_t sparse_stride, int32_t sparse_per_query,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, float rescale_threshold_log2, int32_t dense_bypass_len,
    cudaStream_t stream);

int32_t qwen_qsa_split_kv_decode_fp4(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

// FP8 E4M3 KV (Sprint 35.2): k/v are byte pointers; q/gate/out stay BF16 and
// the indexer (q_idx_out / idx_k_cache) is unchanged BF16. head_dim in {64, 128, 256}.
int32_t qwen_qsa_prep_kv_store_fp8(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream);

int32_t qwen_qsa_prep_kv_store_fp8_int8idx(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream);

int32_t qwen_qsa_prep_kv_store_fp4_int8idx(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream);

int32_t qwen_qsa_prefill_fa4_fp8(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_kv,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv,
    int32_t sparse_stride, int32_t sparse_per_query,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, float rescale_threshold_log2, int32_t dense_bypass_len,
    cudaStream_t stream);

int32_t qwen_qsa_split_kv_decode_fp8(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

// ModelOpt A2: Enable/disable register-only Walsh-Hadamard H_16 rotation on post-RoPE Q & K
// inside qwen_qsa_prep_kv_store_fp4* (default 0; honors DRAGHAENGINE_KV_FP4_ROTATE at init).
int32_t qwen_qsa_set_kv_fp4_rotate(int32_t enable);

// ModelOpt A4: Set online FlashSkipSoftmax threshold in [0.0, 0.1] (0.0 disables, bit-exact
// baseline; honors DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH at init).
int32_t qwen_qsa_set_skip_softmax_threshold(float threshold);

// ModelOpt A3: Asymmetric mixed FP8-K / NVFP4-V KV cache (k_cache = 272 B/head at D=256,
// v_cache = 144 B/head at D=256).
int32_t qwen_qsa_prep_kv_store_fp8k_fp4v(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream);

int32_t qwen_qsa_prep_kv_store_fp8k_fp4v_int8idx(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream);

int32_t qwen_qsa_prefill_fa4_fp8k_fp4v(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_kv,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv,
    int32_t sparse_stride, int32_t sparse_per_query,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, float rescale_threshold_log2, int32_t dense_bypass_len,
    cudaStream_t stream);

int32_t qwen_qsa_split_kv_decode_fp8k_fp4v(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

// Appends new_positions[r] to shared sparse token_indices[r] when context_lens[r] > dense_bypass_len.
// Supports in-place dst == src. Handles dense->sparse boundary crossings cleanly.
// Caller guarantees sparse_stride >= indexer_budget + compress_ratio - 1 + num_spec.
int32_t qwen_qsa_mtp_append_self_index(
    const int32_t* src_token_indices, const int32_t* src_num_selected,
    const int32_t* new_positions, const int32_t* context_lens,
    int32_t* dst_token_indices, int32_t* dst_num_selected,
    int32_t batch, int32_t sparse_stride, int32_t dense_bypass_len,
    cudaStream_t stream);

// trace [compression max abs error, score max abs error, top-k/index error, GQA error].
int32_t qwen_attn_qsa_self_test(float* self_test_trace, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
