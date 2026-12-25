#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#ifdef __cplusplus
extern "C" {
#endif

int32_t qwen_gdn_init(int32_t device);
const char* qwen_gdn_last_error(void);

// Depthwise causal conv + SiLU over packed BF16 [tokens, channels].
// state [sequences, 3, channels], weights [channels, 4] oldest -> newest.
// cu_seqlens has sequences+1 entries, device memory. State is updated with
// last 3 raw inputs, padded with zeros. Conv state is prior numeric history;
// EOS/padding reset is represented by (sequence start + zero-filled state).
int32_t qwen_gdn_conv1d_prefill(
    const uint16_t* input, const uint16_t* weights, float* conv_state,
    uint16_t* output, const int32_t* cu_seqlens, int32_t sequences,
    int32_t tokens, int32_t channels, cudaStream_t stream);

int32_t qwen_gdn_conv1d_prefill_indexed(
    const uint16_t* input, const uint16_t* weights, float* conv_state,
    uint16_t* output, const int32_t* cu_seqlens, int32_t sequences,
    int32_t tokens, int32_t channels, const int32_t* state_indices,
    cudaStream_t stream);

// Decode one token per sequence; state_history = -3, -2, -1 (no dilation).
int32_t qwen_gdn_conv1d_decode(
    const uint16_t* input, const uint16_t* weights, float* conv_state,
    uint16_t* output, int32_t batch, int32_t channels, cudaStream_t stream);

int32_t qwen_gdn_conv1d_decode_indexed(
    const uint16_t* input, const uint16_t* weights, float* conv_state,
    uint16_t* output, int32_t batch, int32_t channels,
    const int32_t* state_indices, cudaStream_t stream);

// Fused recurrence, one kernel launch for all tokens/heads. General key/value
// head dims are supported. q,k [tokens,qk_heads,head_dim], v,z [tokens,vheads,vdim].
// a,b,A_log,dt_bias are BF16 for compact layer I/O. state [batch,vheads,kdim,vdim] FP32.
// Every token performs state *= exp(g), retrieves kv_mem, updates state using
// normalized q/k, then retrieves output and sigmoid-gated RMSNormGated.
// Optional checkpoints [tokens+1,batch,vheads,kdim,vdim] includes initial state.
int32_t qwen_gdn_recurrent_step(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    float* state, uint16_t* output, float* intermediate_states,
    int32_t batch, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon, cudaStream_t stream);

// FP32 direct-entry recurrence. Shapes/layouts match the BF16 API above;
// norm weights are FP32. Outputs follow BF16 weighting/sigmoid then FP32 storage.
// Intended for numerical validation too.
int32_t qwen_gdn_recurrent_step_f32(
    const float* q, const float* k, const float* v, const float* z,
    const float* a, const float* b, const float* a_log, const float* dt_bias,
    const float* norm_weight, float* state, float* output,
    float* intermediate_states, int32_t batch, int32_t tokens,
    int32_t qk_heads, int32_t v_heads, int32_t key_dim, int32_t value_dim,
    float epsilon, cudaStream_t stream);

// Fused 1-launch decode kernel (Grid (batch, v_heads), 4 warps = 128 threads):
// per-head FP32 L2-norm + 1/sqrt(key_dim), beta/decay, 256-bit/Hopper state streaming
// + in-place update + Qwen4RMSNormGated(sigmoid) with IEEE _rn + PDL.
int32_t qwen_gdn_recurrent_decode(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    float* state, uint16_t* output,
    int32_t batch, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon, cudaStream_t stream);

int32_t qwen_gdn_recurrent_decode_indexed(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    float* state, uint16_t* output,
    int32_t batch, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream);

// BF16 SSM state variant (`DRAGHAENGINE_SSM_DTYPE=bf16`): FP32 recurrence math with
// compact BF16 global state [slots, v_heads, key_dim, value_dim] (16B L2-persistent loads).
int32_t qwen_gdn_recurrent_decode_indexed_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    uint16_t* state, uint16_t* output,
    int32_t batch, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream);

// Dynamic per-[K, 64] tile FP8 E4M3 SSM state decode (`DRAGHAENGINE_SSM_DTYPE=fp8`, ModelOpt A1):
// state_fp8: [slots, v_heads, key_dim, value_dim] uint8_t E4M3FN,
// state_scales: [slots, v_heads, ceil(value_dim / 64)] float (scale = amax / 448).
int32_t qwen_gdn_recurrent_decode_indexed_fp8(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    uint8_t* state_fp8, float* state_scales, uint16_t* output,
    int32_t batch, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream);

// Fused recurrence with explicit save_intermediate_states toggle.
// When save_intermediate_states != 0, writes [tokens+1, batch, v_heads, key_dim, value_dim].
int32_t qwen_gdn_recurrent_step_with_checkpoints(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    float* state, uint16_t* output, float* intermediate_states,
    int32_t save_intermediate_states,
    int32_t batch, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon, cudaStream_t stream);

// 4-stage FLA chunkwise prefill (chunk_size = 64) over packed varlen sequences:
// Stage 1: cumsum/l2norm; Stage 2: (I+A)^{-1} forward-sub WY solve in SMEM;
// Stage 3: chunk state recurrence; Stage 4: chunk output + Qwen4RMSNormGated(sigmoid).
// q,k: [tokens, qk_heads, key_dim], v,z,output: [tokens, v_heads, value_dim],
// a,b: [tokens, v_heads], state: [sequences, v_heads, key_dim, value_dim].
int32_t qwen_gdn_chunkwise_prefill(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    const int32_t* cu_seqlens,
    float* state, uint16_t* output,
    int32_t sequences, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon, cudaStream_t stream);

int32_t qwen_gdn_chunkwise_prefill_indexed(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    const int32_t* cu_seqlens,
    float* state, uint16_t* output,
    int32_t sequences, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream);

int32_t qwen_gdn_chunkwise_prefill_indexed_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    const int32_t* cu_seqlens,
    uint16_t* state, uint16_t* output,
    int32_t sequences, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream);

// Dynamic per-[K, 64] tile FP8 E4M3 SSM state chunkwise prefill (`DRAGHAENGINE_SSM_DTYPE=fp8`, ModelOpt A1).
int32_t qwen_gdn_chunkwise_prefill_indexed_fp8(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    const int32_t* cu_seqlens,
    uint8_t* state_fp8, float* state_scales, uint16_t* output,
    int32_t sequences, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream);

// Single-launch vectorized D2D scatter/gather batch copy for Pool B GPU snapshots.
// Host pointer arrays dst_ptrs/src_ptrs/byte_lens (length num_ranges) are copied into
// by-value kernel parameters (chunked at 128 ranges/launch): zero device malloc, zero sync,
// CUDA-graph safe, 128-bit coalesced uint4 bandwidth.
int32_t qwen_batch_copy_d2d(
    const uint64_t* dst_ptrs, const uint64_t* src_ptrs, const uint64_t* byte_lens,
    int32_t num_ranges, cudaStream_t stream);

// self_test_trace: max errors [decode_conv, recurrent_state, gated_norm], metadata.
int32_t qwen_gdn_self_test(float* self_test_trace, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
