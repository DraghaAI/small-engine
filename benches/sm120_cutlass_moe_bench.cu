// Microbenchmark: NVIDIA CUTLASS SM120 FP8 Groupwise Grouped GEMM (128x128x128 TMA Cooperative)
// vs DraghaEngine bk128<3> / tma2d on exact Qwen4-35B-A3B MoE FC1 & FC2 shapes.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" int32_t qwen_cutlass_sm120_fp8_grouped_gemm_bf16(
    const uint8_t* a_fp8, const uint8_t* b_fp8, const float* sfa, const float* sfb,
    uint16_t* d_bf16, const int32_t* m_indptr, int32_t max_m, int32_t n, int32_t k,
    int32_t num_groups, cudaStream_t stream);

extern "C" int32_t qwen_cutlass_sm120_fp8_grouped_gemm_f32(
    const uint8_t* a_fp8, const uint8_t* b_fp8, const float* sfa, const float* sfb,
    float* d_f32, const int32_t* m_indptr, int32_t max_m, int32_t n, int32_t k,
    int32_t num_groups, cudaStream_t stream);

extern "C" int32_t qwen_cutlass_sm120_fc1_swiglu_quant_bf16(
    const uint16_t* fc1_bf16, const int32_t* d_total_valid, uint8_t* mid_fp8,
    float* mid_sf, int32_t total_pairs, int32_t inter, cudaStream_t stream);

static void check(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(e));
        exit(1);
    }
}

int main() {
    const int E = 256, TOPK = 8, H = 2048, INTER = 512, N_FC1 = 2 * INTER;
    const int max_tokens = 16384;
    const int max_pairs = max_tokens * TOPK;

    uint8_t *d_x, *d_w13, *d_w2, *d_mid_fp8;
    float *d_xsf, *d_w13sf, *d_w2sf, *d_midsf, *d_y_f32;
    uint16_t *d_fc1_bf16, *d_y_bf16;
    int32_t *d_indptr, *d_total_valid;

    check(cudaMalloc(&d_x, (size_t)max_pairs * H), "x");
    check(cudaMalloc(&d_xsf, (size_t)max_pairs * (H / 128) * sizeof(float)), "xsf");
    check(cudaMalloc(&d_w13, (size_t)E * N_FC1 * H), "w13");
    check(cudaMalloc(&d_w13sf, (size_t)E * (N_FC1 / 128) * (H / 128) * sizeof(float)), "w13sf");
    check(cudaMalloc(&d_w2, (size_t)E * H * INTER), "w2");
    check(cudaMalloc(&d_w2sf, (size_t)E * (H / 128) * (INTER / 128) * sizeof(float)), "w2sf");
    check(cudaMalloc(&d_fc1_bf16, (size_t)max_pairs * N_FC1 * sizeof(uint16_t)), "fc1_bf16");
    check(cudaMalloc(&d_mid_fp8, (size_t)max_pairs * INTER), "mid_fp8");
    check(cudaMalloc(&d_midsf, (size_t)max_pairs * (INTER / 128) * sizeof(float)), "midsf");
    check(cudaMalloc(&d_y_f32, (size_t)max_pairs * H * sizeof(float)), "y_f32");
    check(cudaMalloc(&d_y_bf16, (size_t)max_pairs * H * sizeof(uint16_t)), "y_bf16");
    check(cudaMalloc(&d_indptr, (E + 1) * sizeof(int32_t)), "indptr");
    check(cudaMalloc(&d_total_valid, sizeof(int32_t)), "total_valid");

    // Fill with non-zero valid FP8/FP32 values
    check(cudaMemset(d_x, 0x38, (size_t)max_pairs * H), "set_x");
    check(cudaMemset(d_w13, 0x38, (size_t)E * N_FC1 * H), "set_w13");
    check(cudaMemset(d_w2, 0x38, (size_t)E * H * INTER), "set_w2");
    std::vector<float> ones((size_t)max_pairs * (H / 128), 1.0f);
    check(cudaMemcpy(d_xsf, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice), "cp_xsf");
    check(cudaMemcpy(d_w13sf, ones.data(), (size_t)E * (N_FC1 / 128) * (H / 128) * sizeof(float), cudaMemcpyHostToDevice), "cp_w13sf");
    check(cudaMemcpy(d_w2sf, ones.data(), (size_t)E * (H / 128) * (INTER / 128) * sizeof(float), cudaMemcpyHostToDevice), "cp_w2sf");

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    printf("Qwen4-35B-A3B CUTLASS SM120 FP8 Grouped GEMM Bench (E=256, top8, H=2048, I=512)\n");
    printf("%-8s %-8s | %-18s | %-18s | %-18s | %-18s\n",
           "Tokens", "Pairs/E", "FC1_bf16+SwiQ", "FC2_f32", "FC2_bf16", "Total(bf16+f32)");

    int test_ms[] = {128, 256, 512, 1024, 2048, 4096, 8192, 16384};
    for (int M : test_ms) {
        int pairs = M * TOPK;
        int per_e = pairs / E;
        std::vector<int32_t> ind(E + 1);
        for (int e = 0; e <= E; ++e) ind[e] = e * per_e;
        check(cudaMemcpy(d_indptr, ind.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), "ind");
        check(cudaMemcpy(d_total_valid, &pairs, sizeof(int32_t), cudaMemcpyHostToDevice), "tv");

        // Warmup
        int rc1 = qwen_cutlass_sm120_fp8_grouped_gemm_bf16(d_x, d_w13, d_xsf, d_w13sf, d_fc1_bf16, d_indptr, pairs, N_FC1, H, E, 0);
        int rc2 = qwen_cutlass_sm120_fc1_swiglu_quant_bf16(d_fc1_bf16, d_total_valid, d_mid_fp8, d_midsf, pairs, INTER, 0);
        int rc3 = qwen_cutlass_sm120_fp8_grouped_gemm_f32(d_mid_fp8, d_w2, d_midsf, d_w2sf, d_y_f32, d_indptr, pairs, H, INTER, E, 0);
        int rc4 = qwen_cutlass_sm120_fp8_grouped_gemm_bf16(d_mid_fp8, d_w2, d_midsf, d_w2sf, d_y_bf16, d_indptr, pairs, H, INTER, E, 0);
        check(cudaDeviceSynchronize(), "warmup");
        if (rc1 || rc2 || rc3 || rc4) {
            printf("M=%d FAILED rc=(%d,%d,%d,%d)\n", M, rc1, rc2, rc3, rc4);
            continue;
        }

        const int iters = (M <= 1024) ? 50 : 20;
        cudaEventRecord(ev0);
        for (int i = 0; i < iters; ++i) {
            qwen_cutlass_sm120_fp8_grouped_gemm_bf16(d_x, d_w13, d_xsf, d_w13sf, d_fc1_bf16, d_indptr, pairs, N_FC1, H, E, 0);
            qwen_cutlass_sm120_fc1_swiglu_quant_bf16(d_fc1_bf16, d_total_valid, d_mid_fp8, d_midsf, pairs, INTER, 0);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms_fc1 = 0;
        cudaEventElapsedTime(&ms_fc1, ev0, ev1);
        ms_fc1 /= iters;

        cudaEventRecord(ev0);
        for (int i = 0; i < iters; ++i) {
            qwen_cutlass_sm120_fp8_grouped_gemm_f32(d_mid_fp8, d_w2, d_midsf, d_w2sf, d_y_f32, d_indptr, pairs, H, INTER, E, 0);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms_fc2_f32 = 0;
        cudaEventElapsedTime(&ms_fc2_f32, ev0, ev1);
        ms_fc2_f32 /= iters;

        cudaEventRecord(ev0);
        for (int i = 0; i < iters; ++i) {
            qwen_cutlass_sm120_fp8_grouped_gemm_bf16(d_mid_fp8, d_w2, d_midsf, d_w2sf, d_y_bf16, d_indptr, pairs, H, INTER, E, 0);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms_fc2_bf16 = 0;
        cudaEventElapsedTime(&ms_fc2_bf16, ev0, ev1);
        ms_fc2_bf16 /= iters;

        double flops_fc1 = 2.0 * (double)pairs * N_FC1 * H;
        double flops_fc2 = 2.0 * (double)pairs * H * INTER;
        printf("%-8d %-8d | %6.3f ms (%5.1f TF) | %6.3f ms (%5.1f TF) | %6.3f ms (%5.1f TF) | %6.3f ms\n",
               M, per_e,
               ms_fc1, flops_fc1 / (ms_fc1 * 1e9),
               ms_fc2_f32, flops_fc2 / (ms_fc2_f32 * 1e9),
               ms_fc2_bf16, flops_fc2 / (ms_fc2_bf16 * 1e9),
               ms_fc1 + ms_fc2_f32);
    }
    return 0;
}
