#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#ifdef __cplusplus
extern "C" {
#endif

int32_t qwen_ops_init(int32_t device);
const char* qwen_ops_last_error(void);

// BF16 zero-centered grouped RMS norm (group_size = 0 means use width).
int32_t qwen_rmsnorm_bf16(
    const uint16_t* x, const uint16_t* weight, uint16_t* out,
    int32_t rows, int32_t width, int32_t group_size, float epsilon,
    cudaStream_t stream);

// Gated norm: round normalized x to BF16, multiply by BF16 w without +1,
// then multiply by sigmoid(z) with BF16 output. Width = one RMS group.
int32_t qwen_rmsnorm_gated_bf16(
    const uint16_t* x, const uint16_t* z, const uint16_t* weight,
    uint16_t* out, int32_t rows, int32_t width, float epsilon,
    cudaStream_t stream);

// One CTA per row and stream. h [rows,streams,width], block_out [rows,width].
// h_out and h_normed correspond to updated h and grouped norm, respectively.
// inject [rows,streams] may be nullptr for unit broadcast add (inj = 1.0f).
int32_t qwen_hc_inject_and_norm(
    const uint16_t* h, const uint16_t* block_out, const float* inject,
    const uint16_t* norm_weight, uint16_t* h_out, uint16_t* h_normed,
    int32_t rows, int32_t streams, int32_t width, int32_t group_size,
    float epsilon, cudaStream_t stream);

// FP32 [sequences, (kernel_size-1)*dilation, channels] state, BF16 input
// [tokens, channels], BF16 tap weights [channels,kernel_size]. Dilation=3,
// initial state is already numeric history (not ring indexing); zero means zero.
// output = input + causal_depthwise_conv_silu(normalized_or_input).
int32_t qwen_ple_dilated_conv1d_silu(
    const uint16_t* input, const uint16_t* weights, float* state,
    uint16_t* output, const int32_t* cu_seqlens,
    int32_t sequences, int32_t tokens, int32_t channels,
    int32_t kernel_size, int32_t dilation, cudaStream_t stream);

// Same dilated depthwise conv1d + SiLU, adding (gv_out + silu(conv)) residual
// directly into `hidden_hc_inout [tokens, channels]` in BF16.
int32_t qwen_ple_dilated_conv1d_silu_add(
    const uint16_t* gv_norm, const uint16_t* gv_out, const uint16_t* weights,
    float* state, uint16_t* hidden_hc_inout, const int32_t* cu_seqlens,
    int32_t sequences, int32_t tokens, int32_t channels,
    int32_t kernel_size, int32_t dilation, cudaStream_t stream);

// Same as above, indexing Pool B `state` via `state_indices[seq]` when non-null.
int32_t qwen_ple_dilated_conv1d_silu_add_indexed(
    const uint16_t* gv_norm, const uint16_t* gv_out, const uint16_t* weights,
    float* state, uint16_t* hidden_hc_inout, const int32_t* cu_seqlens,
    int32_t sequences, int32_t tokens, int32_t channels,
    int32_t kernel_size, int32_t dilation, const int32_t* state_indices,
    cudaStream_t stream);

// Split up to 4 column slices from a contiguous [rows, src_stride] BF16 matrix
// into contiguous [rows, w_k] destination buffers (null dst skips that slice).
int32_t qwen_split4_bf16_rows(
    const uint16_t* src, int32_t rows, int32_t src_stride,
    uint16_t* dst0, int32_t w0,
    uint16_t* dst1, int32_t w1,
    uint16_t* dst2, int32_t w2,
    uint16_t* dst3, int32_t w3,
    cudaStream_t stream);

// signed sqrt of dot(K,Q)/sqrt(width), then sigmoid*V -> gv, grouped norm,
// with K/Q [tokens,streams,width] and V [tokens,width], output [tokens,streams,width].
int32_t qwen_ple_gate_and_norm(
    const uint16_t* k, const uint16_t* q, const uint16_t* v,
    const uint16_t* norm_weight, uint16_t* gv_out, uint16_t* gv_norm,
    int32_t rows, int32_t streams, int32_t width, float epsilon,
    cudaStream_t stream);

// EOS-stopped ngram shifts and wrapping int64 Euclidean hash. All pointers device.
// history [tokens+context_len], sequence_id [tokens+context_len] packed IDs,
// and indices [tokens,head_count], one head after ngram 2 then ngram 3.
int32_t qwen_ple_ngram_hash(
    const int64_t* token_history, const int32_t* sequence_id,
    int32_t token_count, int32_t context_len,
    int64_t eos_token_id, const int64_t* multipliers,
    const int64_t* offsets, const int64_t* vocab_sizes,
    int32_t ngram_size, int32_t heads_per_ngram, int32_t head_count,
    int64_t* indices, cudaStream_t stream);

// trace [norm max abs error, HC max abs error, PLE conv error, ngram index error].
int32_t qwen_ops_self_test(float* self_test_trace, cudaStream_t stream);

// Decode-optimized HC bottleneck mix (T <= 16, [T, lowrank=256] staged in SMEM).
// h_normed [rows, streams * dim_per_stream] BF16, w_down [lowrank, dim] BF16,
// w_up [dim, lowrank] BF16, optional w_inj [streams, dim] BF16 (null if use_combine=false),
// x_in_out [rows, dim_per_stream] BF16, optional inj_out [rows, streams] FP32.
int32_t qwen_hc_mix_decode(
    const uint16_t* h_normed, const uint16_t* w_down, const uint16_t* w_up,
    const uint16_t* w_inj, uint16_t* x_in_out, float* inj_out,
    int32_t rows, int32_t streams, int32_t dim_per_stream, int32_t lowrank,
    cudaStream_t stream);

// Rowwise FP8 E4M3 HC bottleneck mix (w_inj stays BF16 when present).
int32_t qwen_hc_mix_decode_fp8(
    const uint16_t* h_normed,
    const uint8_t* w_down_fp8, const float* w_down_scales,
    const uint8_t* w_up_fp8, const float* w_up_scales,
    const uint16_t* w_inj_bf16, uint16_t* x_in_out, float* inj_out,
    int32_t rows, int32_t streams, int32_t dim_per_stream, int32_t lowrank,
    cudaStream_t stream);

// NVFP4 HC bottleneck mix: w_down/w_up packed E2M1 + block-16 E4M3 scales +
// per-row FP32 global scale; w_inj stays BF16. Mirrors qwen_hc_mix_decode_fp8.
int32_t qwen_hc_mix_decode_nvfp4(
    const uint16_t* h_normed,
    const uint8_t* w_down_fp4, const uint8_t* w_down_bs, const float* w_down_gs,
    const uint8_t* w_up_fp4, const uint8_t* w_up_bs, const float* w_up_gs,
    const uint16_t* w_inj_bf16, uint16_t* x_in_out, float* inj_out,
    int32_t rows, int32_t streams, int32_t dim_per_stream, int32_t lowrank,
    cudaStream_t stream);

// Prefill TC-assisted HC mix helpers (rows > 16).
int32_t qwen_hc_prefill_act(
    uint16_t* hidden_bf16, int64_t hidden_elems,
    float* inj_f32, int64_t inj_elems, cudaStream_t stream);

int32_t qwen_hc_prefill_up_reduce(
    const uint16_t* h_normed, const uint16_t* up_logits, uint16_t* x_in_out,
    int32_t rows, int32_t streams, int32_t dim_per_stream, cudaStream_t stream);

// Device-only graph helpers: embed gather -> replicate across HC streams, and leading RoPE cos/sin.
int32_t qwen_embed_to_hc_streams_i32(
    const uint16_t* embedding, const int32_t* token_ids, uint16_t* hc_hidden_out,
    int32_t batch_size, int32_t hc_count, int32_t hidden_size, int32_t vocab_size,
    cudaStream_t stream);

int32_t qwen_build_leading_rope_i32(
    const int32_t* positions, float* cos_out, float* sin_out,
    int32_t batch_size, int32_t rotary_dim, float rope_theta,
    cudaStream_t stream);

// Vectorized PLE FP8 E4M3 dequantization: bf16_out[i] = fp8_in[i] * (*weight_scale_bf16).
int32_t qwen_ple_dequant_scale(
    const uint8_t* fp8_in, const uint16_t* weight_scale_bf16,
    uint16_t* bf16_out, int64_t num_elems, cudaStream_t stream);

// PLE NF4 LUT dequantization (standalone primitive; Sprint 35.4 wires the
// runtime path): bf16_out[r, c] = nf4_codebook[nibble(r, c)] *
// block_scales_f16[r, c / 32] * channel_scales_f16[c] in FP32, rounded to BF16.
// Nibbles are packed low-first with row stride ceil(cols / 2) U8; block scales
// are per-row F16 with row stride ceil(cols / 32); channel scales are [cols] F16.
// Stream-ordered, CUDA-graph safe, no scratch or host synchronization.
int32_t qwen_ple_dequant_nf4(
    const uint8_t* packed_nf4, const uint16_t* block_scales_f16,
    const uint16_t* channel_scales_f16, uint16_t* bf16_out,
    int32_t rows, int32_t cols, cudaStream_t stream);

// Interleaved PLE NF4 LUT dequantization (Sprint 35.4 runtime path):
// Each row in `interleaved_rows` has stride `scale_off + 2 * ceil(cols / 32)` bytes,
// where `scale_off = (ceil(cols / 2) + 1) & ~1`:
//   bytes [0 .. ceil(cols / 2))         : packed nibbles (low = even col, high = odd col)
//   bytes [scale_off .. row_stride)     : F16 block scales [ceil(cols / 32)]
// `channel_scales_f16` has shape [cols] F16.
// `codebook_f32` is optional (nullptr => standard NF4 codebook; non-null => 16 F32 entries).
// bf16_out[r, c] = f32_to_bf16((codebook[nibble(r, c)] * block_scale) * channel_scale).
// Stream-ordered, CUDA-graph safe, no scratch or host synchronization.
int32_t qwen_ple_dequant_nf4_interleaved(
    const uint8_t* interleaved_rows, const uint16_t* channel_scales_f16,
    const float* codebook_f32, uint16_t* bf16_out,
    int32_t rows, int32_t cols, cudaStream_t stream);

// Leading partial NeoX MRoPE on dims [0..rotary_dim) (default rotary_dim = 64),
// leaving [rotary_dim..head_dim) untouched. in == out is supported.
// cos, sin are [rows, rotary_dim / 2] FP32.
int32_t qwen_apply_leading_mrope_bf16(
    const uint16_t* in, uint16_t* out, const float* cos, const float* sin,
    int32_t rows, int32_t heads, int32_t head_dim, int32_t rotary_dim,
    cudaStream_t stream);

// Wave 5 zero-D2H serving helpers: row gather (BF16) and greedy argmax (FP32 -> I32).
int32_t qwen_gather_rows_bf16(
    const uint16_t* src, const int64_t* indices, uint16_t* dst,
    int32_t out_rows, int32_t cols, int32_t src_rows, cudaStream_t stream);

int32_t qwen_greedy_argmax(
    const float* logits, int32_t* out_ids,
    int32_t num_rows, int32_t vocab_size, cudaStream_t stream);

// Device-resident exact top-k / top-p / temperature sampler over [num_rows, vocab_size] FP32 logits.
// Eliminates [num_rows, vocab_size] D2H transfer and CPU full-vocab sorting on non-greedy decode.
// Per-row device arrays: temperatures [num_rows] (<= 1e-6 => greedy), top_ps [num_rows] in (0, 1],
// top_ks [num_rows] (<= 0 => full vocab; else >= 1), suppress_eos [num_rows] (< 0 => none),
// uniforms [num_rows] in [0, 1). Sets *out_overflow = 1 if any row's candidate set exceeded 512
// so the caller can fall back to host Sampler with zero approximation.
int32_t qwen_sample_top_k_top_p(
    const float* logits,
    const float* temperatures,
    const float* top_ps,
    const int32_t* top_ks,
    const int32_t* suppress_eos,
    const float* uniforms,
    int32_t* out_ids,
    int32_t* out_overflow,
    int32_t num_rows,
    int32_t vocab_size,
    cudaStream_t stream);

// Fused FP8 rowwise lm_head GEMM + greedy argmax (any num_rows >= 1; single 2-stage launch for <= 16).
// x_bf16: [num_rows, hidden_size] BF16, w_fp8: [vocab_size, hidden_size] u8,
// row_scales: [vocab_size] f32, out_ids: [num_rows] i32.
// Pass workspace=nullptr, workspace_bytes=0 to use cached per-device 64 KiB scratch
// (CUDA-graph safe after warmup), or >= min(num_rows,16)*256*8 bytes.
int32_t qwen_lm_head_fp8_argmax(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* row_scales,
    int32_t* out_ids,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

// Fused FP8 block-128 lm_head GEMM + greedy argmax (same ABI/workspace rules as
// qwen_lm_head_fp8_argmax): w_fp8 is [vocab_size, hidden_size] E4M3 and
// block_scales is F32 [ceil(vocab_size/128), ceil(hidden_size/128)] indexed
// [vocab/128, hidden/128]. Ragged vocab/hidden tails are supported.
int32_t qwen_lm_head_fp8_block128_argmax(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* block_scales,
    int32_t* out_ids,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

int32_t qwen_lm_head_nvfp4_argmax(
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

// Fused BF16 lm_head GEMM + greedy argmax (any num_rows >= 1; single 2-stage launch for <= 16).
// Eliminates writing/reading M * vocab_size * 4 B logits_fp32 through HBM on greedy decode.
int32_t qwen_lm_head_bf16_argmax(
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    int32_t* out_ids,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

// Fused 1-launch pre-FC split GemmaRMSNorm (1+w) in FP32 -> BF16.
// e_in/e_out: [rows, emb_dim] (width emb_dim = 2048);
// h_in/h_out: [rows, hc_dim] (SINGLE RMS across full hc_dim = 8192, NOT grouped).
// Aliasing e_out == e_in and/or h_out == h_in is supported.
int32_t qwen_mtp_pre_fc_norms_split_bf16(
    const uint16_t* e_in, const uint16_t* h_in,
    const uint16_t* w_emb, const uint16_t* w_hid,
    uint16_t* e_out, uint16_t* h_out,
    int32_t rows, int32_t emb_dim, int32_t hc_dim,
    float epsilon, cudaStream_t stream);

// Expand [batch, cols] -> [batch * repeat, cols] in 1 launch (e.g. verify block_tables).
int32_t qwen_expand_rows_i32(
    const int32_t* src, int32_t* dst,
    int32_t batch, int32_t repeat, int32_t cols, cudaStream_t stream);

// GPU MTP draft sampler (T > 0 stochastic Case B or T <= 1e-6 greedy Dirac).
// Uses 1-pass exact warp-ballot top-32 for 1 <= top_k <= 32, exact 3-pass histogram otherwise.
// out_cand_ids [batch, max_cands], out_cand_probs [batch, max_cands] (sum = 1.0),
// out_cand_lens [batch] (0 => greedy Dirac or > max_cands overflow -> Case A fallback).
int32_t qwen_mtp_draft_sample_top_k_top_p(
    const float* logits, const float* temperatures, const float* top_ps,
    const int32_t* top_ks, const int32_t* suppress_eos, const float* uniforms,
    int32_t* out_token_ids, int32_t* out_cand_ids, float* out_cand_probs,
    int32_t* out_cand_lens, int32_t batch, int32_t vocab_size,
    int32_t max_cands, cudaStream_t stream);

// 1-launch GPU greedy verifier:
//   target_argmax_ids: [batch, num_spec + 1] (batch-major: s * (num_spec + 1) + j)
//   draft_ids:         [num_spec, batch]     (step-major:  j * batch + s)
// -> out_accepted_cnt [batch] in 0..=num_spec, out_bonus_token [batch].
int32_t qwen_mtp_verify_greedy(
    const int32_t* target_argmax_ids, const int32_t* draft_ids,
    int32_t* out_accepted_cnt, int32_t* out_bonus_token,
    int32_t batch, int32_t num_spec, cudaStream_t stream);

// 2-stage parallel exact lossless speculative rejection verifier (T > 0 & mixed T == 0 / T > 0):
//   logits:           [batch, num_spec + 1, vocab_size] (batch-major)
//   draft_ids:        [num_spec, batch]                 (step-major: j * batch + s)
//   draft_cand_ids:   optional [num_spec, batch, max_cands] (step-major)
//   draft_cand_probs: optional [num_spec, batch, max_cands] (step-major)
//   draft_cand_lens:  optional [num_spec, batch]            (step-major; 0 => Case A Dirac)
//   temperatures/top_ps/top_ks/eos_ids/min_toks_rem: [batch]
//   u_accept:         [batch, num_spec]                 (batch-major: s * num_spec + j)
//   u_bonus:          [batch, num_spec + 1]             (batch-major: s * (num_spec + 1) + j)
// workspace == nullptr uses cached per-device scratch (CUDA-graph safe after warmup).
int32_t qwen_mtp_verify_sample_top_k_top_p(
    const float* logits, const int32_t* draft_ids,
    const int32_t* draft_cand_ids, const float* draft_cand_probs,
    const int32_t* draft_cand_lens, const float* temperatures,
    const float* top_ps, const int32_t* top_ks,
    const int32_t* eos_ids, const int32_t* min_toks_rem,
    const float* u_accept, const float* u_bonus,
    int32_t* out_accepted_cnt, int32_t* out_bonus_token, int32_t* out_overflow,
    int32_t batch, int32_t num_spec, int32_t vocab_size, int32_t max_cands,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

// Sparse O(total_unique) GPU presence/frequency/repetition penalty application (ModelOpt A5).
// Avoids scanning [batch, vocab_size] when penalties are active.
// row_offsets: [batch + 1], unique_token_ids/unique_token_counts: [total_unique].
// presence/frequency/repetition_penalties: optional [batch] (nullptr => 0.0 / 0.0 / 1.0).
int32_t qwen_apply_penalties_sparse(
    float* logits,
    const int32_t* unique_token_ids,
    const int32_t* unique_token_counts,
    const int32_t* row_offsets,
    const float* presence_penalties,
    const float* frequency_penalties,
    const float* repetition_penalties,
    int32_t batch,
    int32_t vocab_size,
    cudaStream_t stream);

// In-place hot-vocab draft->target token ID remap (ModelOpt C4):
// For each i in [0, count): if ids[i] >= 0, ids[i] = d2t[ids[i]].
int32_t qwen_remap_ids_i32(
    int32_t* ids,
    const int32_t* d2t,
    int32_t count,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif
