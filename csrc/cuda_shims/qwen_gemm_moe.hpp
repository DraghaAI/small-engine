#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#ifdef __cplusplus
extern "C" {
#endif

int32_t qwen_gemm_moe_init(int32_t device);
const char* qwen_gemm_moe_last_error(void);

// Router logits->indices/weights. Rows are [token, expert], logits are FP32.
// top_k <= 256, weights are normalized over selected experts.
int32_t qwen_moe_gate_topk(
    const float* logits, int32_t* topk_indices, float* topk_weights,
    int32_t tokens, int32_t experts, int32_t top_k, cudaStream_t stream);

// Fused BF16 router matmul + softmax + top-k + renormalization.
// activations: [tokens, hidden_size] BF16, router_weight: [experts, hidden_size] BF16.
int32_t qwen_moe_router_topk(
    const uint16_t* activations,
    const uint16_t* router_weight,
    int32_t* topk_indices,
    float* topk_weights,
    int32_t tokens,
    int32_t hidden_size,
    int32_t experts,
    int32_t top_k,
    cudaStream_t stream);

// Row-major BF16 activation [tokens, K], row-major E4M3 expert weights
// [N, K] and FP32 scale_inv [ceil(N/128), ceil(K/128)]. A single expert
// is selected per call. out = activations * weights^T with no activation
// quantization; accumulation and per-128x128 scale promotion use FP32.
int32_t qwen_moe_fp8_expert_matvec(
    const uint16_t* activations, const uint8_t* weights_fp8,
    const float* weight_scale_inv, float* output,
    int32_t tokens, int32_t n, int32_t k, cudaStream_t stream);

// indices [tokens, top_k] selects an expert. Base pointers advance by expert
// count * weight_stride/scale_stride. FP32 accumulation includes only selected
// weights; non-selected outputs must be zero initialized before launch.
int32_t qwen_moe_fp8_selected_matvec(
    const uint16_t* activations, const uint8_t* expert_weights,
    const float* expert_scale_inv, int32_t expert_count,
    const int32_t* indices, const float* selected_weights,
    float* output,
    int32_t tokens, int32_t n, int32_t k, int32_t top_k,
    int64_t weight_stride, int64_t scale_stride, cudaStream_t stream);

// Query required scratch workspace bytes for qwen_moe_fp8_forward.
int32_t qwen_moe_fp8_workspace_bytes(
    int32_t tokens, int32_t hidden, int32_t inter,
    int32_t num_experts, int32_t top_k, int64_t* out_bytes);

// GPU-native MoE routing tile emission (count -> scan_and_tiles -> emit_tiles -> scatter_indices).
// work_tiles must hold at least (tokens * top_k + num_experts) * 16 bytes.
int32_t qwen_moe_route_tiles(
    const int32_t* topk_indices, const float* topk_weights,
    int32_t tokens, int32_t num_experts, int32_t top_k, int32_t m_tile,
    int32_t* expert_counts, int32_t* expert_offsets, int32_t* expert_cursors,
    int32_t* expert_tile_offsets, void* work_tiles, int32_t* d_num_tiles,
    int32_t* grouped_tok, float* grouped_rw, int32_t* slot_to_grouped,
    cudaStream_t stream);

// Unified persistent FP8 E4M3 [128,128] MegaMoE forward pass.
// Dispatches Regime A (Decode, tokens <= 64) or Regime B (Prefill, tokens > 64).
// w13_fp8: [num_experts, 2 * inter, hidden], w13_scale_inv: [num_experts, ceil(2*inter/128), ceil(hidden/128)].
// w2_fp8: [num_experts, hidden, inter], w2_scale_inv: [num_experts, ceil(hidden/128), ceil(inter/128)].
// If workspace is nullptr, uses a cached per-device internal workspace.
int32_t qwen_moe_fp8_forward(
    const void* activations, const uint8_t* w13_fp8, const float* w13_scale_inv,
    const uint8_t* w2_fp8, const float* w2_scale_inv,
    const int32_t* topk_indices, const float* topk_weights, void* output,
    int32_t tokens, int32_t hidden, int32_t inter, int32_t num_experts, int32_t top_k,
    int32_t act_is_fp32, int32_t out_is_fp32,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

// Pointer-table variant of qwen_moe_fp8_forward for hybrid VRAM + mapped-host experts.
// Each pointer table has num_experts entries in device-accessible memory.
int32_t qwen_moe_fp8_forward_ptrs(
    const void* activations,
    const uint8_t* const* w13_ptrs, const float* const* w13_sf_ptrs,
    const uint8_t* const* w2_ptrs, const float* const* w2_sf_ptrs,
    const int32_t* topk_indices, const float* topk_weights, void* output,
    int32_t tokens, int32_t hidden, int32_t inter, int32_t num_experts, int32_t top_k,
    int32_t act_is_fp32, int32_t out_is_fp32,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

// Load-time GPU quantizer: converts routed MoE FP8 E4M3 [128,128] weights -> NVFP4 E2M1
// packed uint8 [num_experts, n, k/2], block-16 E4M3 scales [num_experts, n, k/16],
// and per-expert (or gate/up when num_halves==2) FP32 global scales [num_experts * num_halves].
int32_t qwen_quantize_moe_fp8_to_nvfp4(
    const uint8_t* w_fp8, const float* w_scale_inv,
    uint8_t* w_fp4, uint8_t* w_block_scales, float* global_scales,
    int32_t num_experts, int32_t n, int32_t k, int32_t num_halves,
    cudaStream_t stream);

// Routed NVFP4 E2M1 MoE forward pass (direct split-N decode for T <= 8, 2-stage tiled for T > 8).
// w13_fp4: [E, 2*inter, hidden/2], w13_block_scales: [E, 2*inter, hidden/16], w13_global_scales: [E*2].
// w2_fp4:  [E, hidden, inter/2],    w2_block_scales:  [E, hidden, inter/16],    w2_global_scales:  [E].
int32_t qwen_moe_nvfp4_forward(
    const void* activations,
    const uint8_t* w13_fp4, const uint8_t* w13_block_scales, const float* w13_global_scales,
    const uint8_t* w2_fp4, const uint8_t* w2_block_scales, const float* w2_global_scales,
    const int32_t* topk_indices, const float* topk_weights, void* output,
    int32_t tokens, int32_t hidden, int32_t inter, int32_t num_experts, int32_t top_k,
    int32_t act_is_fp32, int32_t out_is_fp32,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

// Pointer-table variant of qwen_moe_nvfp4_forward for hybrid VRAM + mapped-host experts.
// Each pointer table has num_experts entries in device-accessible memory:
//   w13_ptrs[e]: [2*inter, hidden/2], w13_bs_ptrs[e]: [2*inter, hidden/16], w13_gs_ptrs[e]: [2]
//   w2_ptrs[e]:  [hidden, inter/2],   w2_bs_ptrs[e]:  [hidden, inter/16],   w2_gs_ptrs[e]:  [1]
int32_t qwen_moe_nvfp4_forward_ptrs(
    const void* activations,
    const uint8_t* const* w13_ptrs, const uint8_t* const* w13_bs_ptrs, const float* const* w13_gs_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* w2_bs_ptrs, const float* const* w2_gs_ptrs,
    const int32_t* topk_indices, const float* topk_weights, void* output,
    int32_t tokens, int32_t hidden, int32_t inter, int32_t num_experts, int32_t top_k,
    int32_t act_is_fp32, int32_t out_is_fp32,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

// BF16 shared expert forward with optional secondary-stream overlap:
// y_shared = sigmoid(x @ shared_gate_weight^T) * (silu(x @ gate^T) * (x @ up^T)) @ down^T.
// Uses cuBLASLt (16-tactic Split-K + cluster heuristic) when available, with CUDA fallback.
// If add_to_output != 0, adds y_shared into output on primary_stream after overlap sync.
int32_t qwen_moe_shared_expert_forward(
    const uint16_t* activations, const uint16_t* gate_up_weight,
    const uint16_t* down_weight, const uint16_t* shared_gate_weight,
    uint16_t* output, int32_t tokens, int32_t hidden, int32_t inter,
    int32_t add_to_output, cudaStream_t primary_stream, cudaStream_t shared_stream);

// Load-time GPU BF16 -> rowwise FP8 E4M3 quantization and dequantization / decode GEMM.
int32_t qwen_quantize_bf16_to_fp8_rowwise(
    const uint16_t* w_bf16, uint8_t* w_fp8, float* row_scales,
    int32_t n, int32_t k, cudaStream_t stream);

int32_t qwen_dequant_fp8_rowwise_to_bf16(
    const uint8_t* w_fp8, const float* row_scales, uint16_t* out_bf16,
    int32_t row_offset, int32_t num_rows, int32_t k, cudaStream_t stream);

int32_t qwen_gemm_fp8_rowwise_nt(
    const uint16_t* x_bf16, const uint8_t* w_fp8, const float* row_scales,
    void* output, int32_t m, int32_t n, int32_t k,
    int32_t out_is_fp32, cudaStream_t stream);

// Native SM120 MXFP8 (E4M3 + VEC32_UE8M0 128x4 swizzled scales) prefill dense GEMM.
// w_sf must have size ceil(rows/128) * ceil((k/32)/4) * 512 bytes; requires k % 128 == 0.
int32_t qwen_quantize_bf16_to_mxfp8_vec32(
    const uint16_t* w_bf16, uint8_t* w_fp8, uint8_t* w_sf,
    int32_t rows, int32_t k, cudaStream_t stream);

// Quantizes x_bf16 [m, k] online to MXFP8 and computes output [m, n] = x @ w^T via cuBLASLt.
// Returns QWEN_CUDA_UNSUPPORTED on non-SM120 GPUs or unsupported shapes so callers fall back to BF16.
int32_t qwen_gemm_mxfp8_prefill_nt(
    const uint16_t* x_bf16, const uint8_t* w_fp8, const uint8_t* w_sf,
    void* output, int32_t m, int32_t n, int32_t k,
    int32_t out_is_fp32, cudaStream_t stream);

// FP8 block-128 GEMM (same ABI as qwen_gemm_fp8_rowwise_nt): w_fp8 is [n, k] E4M3
// row-major and block_scales is F32 [ceil(n/128), ceil(k/128)] indexed [n/128, k/128].
// Odd m/n/k (including ragged 128 tails) are supported; no cuBLASLt path is used.
int32_t qwen_gemm_fp8_block128_nt(
    const uint16_t* x_bf16, const uint8_t* w_fp8, const float* block_scales,
    void* output, int32_t m, int32_t n, int32_t k,
    int32_t out_is_fp32, cudaStream_t stream);

// Fast BF16 decode GEMV/small-batch GEMM (m <= 4, k % 8 == 0, 16-byte aligned).
// Returns QWEN_CUDA_UNSUPPORTED outside that regime so callers fall back to cuBLASLt.
int32_t qwen_gemm_bf16_decode_nt(
    const uint16_t* x_bf16, const uint16_t* w_bf16, void* output,
    int32_t m, int32_t n, int32_t k, int32_t out_is_fp32, cudaStream_t stream);

// Set load-time NVFP4 quantization mode (ModelOpt B2):
//   0 = rtn (E4M3_MAX=448, default for data-free load-time quantization),
//   1 = 4o6 (Four-Over-Six, E4M3_MAX_46=256, opt-in / AWQ-calibrated),
//   2 = mse_sweep (per-16-block E4M3 scale MSE sweep, opt-in).
// Also honors DRAGHAENGINE_NVFP4_QUANT_MODE ("rtn"|"4o6"|"mse_sweep") on first use.
int32_t qwen_nvfp4_set_quant_mode(int32_t mode);

// Load-time GPU BF16 -> NVFP4 dense quantization (block-16 E4M3 scales + per-row FP32 global scale).
int32_t qwen_quantize_bf16_to_nvfp4_dense(
    const uint16_t* w_bf16, uint8_t* w_fp4, uint8_t* w_block_sc, float* row_gs,
    int32_t n, int32_t k, cudaStream_t stream);

int32_t qwen_dequant_nvfp4_dense_to_bf16(
    const uint8_t* w_fp4, const uint8_t* w_block_sc, const float* row_gs,
    uint16_t* out_bf16, int32_t row_offset, int32_t num_rows, int32_t k, cudaStream_t stream);

// NVFP4 dense decode GEMM (m <= 16); returns UNSUPPORTED for prefill.
int32_t qwen_gemm_nvfp4_dense_nt(
    const uint16_t* x_bf16, const uint8_t* w_fp4, const uint8_t* w_block_sc,
    const float* row_gs, void* output, int32_t m, int32_t n, int32_t k,
    int32_t out_is_fp32, cudaStream_t stream);

int32_t qwen_moe_shared_expert_fp8_forward(
    const uint16_t* activations,
    const uint8_t* gate_up_fp8, const float* gate_up_scales,
    const uint8_t* down_fp8, const float* down_scales,
    const uint16_t* shared_gate_weight,
    uint16_t* output, int32_t tokens, int32_t hidden, int32_t inter,
    int32_t add_to_output, cudaStream_t primary_stream, cudaStream_t shared_stream);

// NVFP4 shared expert: gate_up/down packed as dense NVFP4 (fp4+block_sc+row_gs);
// shared_gate_weight stays BF16. Composed path over qwen_gemm_nvfp4_dense_nt.
int32_t qwen_moe_shared_expert_nvfp4_forward(
    const uint16_t* activations,
    const uint8_t* gate_up_fp4, const uint8_t* gate_up_bs, const float* gate_up_gs,
    const uint8_t* down_fp4, const uint8_t* down_bs, const float* down_gs,
    const uint16_t* shared_gate_weight,
    uint16_t* output, int32_t tokens, int32_t hidden, int32_t inter,
    int32_t add_to_output, cudaStream_t primary_stream, cudaStream_t shared_stream);

// Runs real GPU work, writes four FP32 comparison errors and one status.
// self_test_trace[0] max FP8 matvec error, [1] max router index error,
// [2] max router weight error, [3] decomposition special-value error.
int32_t qwen_gemm_moe_self_test(float* self_test_trace, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
