// Isolated SM120a microbenchmarks for:
//   D4: Low-M (M=1,3,8,16) FP8 MoE FC1 (256 experts, top-8, hidden=2048, inter=512)
//       measuring DRAM-bandwidth floor vs actual Regime A/B kernel latency.
//   P5a: Dense BF16 vs FP8 (cuBLASLt / m16n8k32) on Qwen4 prefill shape (M=8192, K=2048, N=4096 & 8192).
#include "qwen_moe_fp8.cuh"
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cstdint>
#include <cstdio>
#include <vector>

static float bench_ms(auto&& fn, int w = 5, int it = 20) {
    for (int i = 0; i < w; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s); for (int i = 0; i < it; ++i) fn(); cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0.f; cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / float(it);
}

static void bench_cublaslt_bf16_vs_fp8(cublasLtHandle_t lt, int M, int N, int K, void* ws, size_t ws_sz) {
    void *da, *db, *dc;
    cudaMalloc(&da, size_t(M) * K * 2);
    cudaMalloc(&db, size_t(N) * K * 2);
    cudaMalloc(&dc, size_t(M) * N * 2);
    cudaMemset(da, 0, size_t(M) * K * 2);
    cudaMemset(db, 0, size_t(N) * K * 2);
    const double flops = 2.0 * double(M) * double(N) * double(K);
    const float alpha = 1.f, beta = 0.f;

    // BF16
    cublasLtMatmulDesc_t d_bf16; cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatmulDescCreate(&d_bf16, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(d_bf16, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(d_bf16, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N);
    cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
    cublasLtMatmulHeuristicResult_t hr{}; int ret = 0;
    float ms_bf16 = -1.f;
    if (cublasLtMatmulAlgoGetHeuristic(lt, d_bf16, la, lb, lc, lc, pref, 1, &hr, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
        ms_bf16 = bench_ms([&]{
            cublasLtMatmul(lt, d_bf16, &alpha, db, la, da, lb, &beta, dc, lc, dc, lc, &hr.algo, ws, ws_sz, nullptr);
        });
    }
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(d_bf16);

    // FP8 E4M3 (row-major TN)
    cublasLtMatmulDesc_t d_fp8;
    cublasLtMatmulDescCreate(&d_fp8, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(d_fp8, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(d_fp8, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N);
    float* d_sc; cudaMalloc(&d_sc, 4); float one = 1.f; cudaMemcpy(d_sc, &one, 4, cudaMemcpyHostToDevice);
    cublasLtMatmulDescSetAttribute(d_fp8, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sc, sizeof(d_sc));
    cublasLtMatmulDescSetAttribute(d_fp8, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sc, sizeof(d_sc));
    ret = 0;
    float ms_fp8 = -1.f;
    if (cublasLtMatmulAlgoGetHeuristic(lt, d_fp8, la, lb, lc, lc, pref, 1, &hr, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
        ms_fp8 = bench_ms([&]{
            cublasLtMatmul(lt, d_fp8, &alpha, db, la, da, lb, &beta, dc, lc, dc, lc, &hr.algo, ws, ws_sz, nullptr);
        });
    }
    std::printf("P5a cuBLASLt (M=%4d, N=%4d, K=%4d): BF16=%.3fms (%.1f TF/s) | FP8=%.3fms (%.1f TF/s) [%.2fx]\n",
        M, N, K, ms_bf16, ms_bf16 > 0 ? flops/(ms_bf16*1e9) : 0,
        ms_fp8, ms_fp8 > 0 ? flops/(ms_fp8*1e9) : 0,
        (ms_bf16 > 0 && ms_fp8 > 0) ? ms_bf16/ms_fp8 : 0);
    cudaFree(d_sc);
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(d_fp8); cublasLtMatmulPreferenceDestroy(pref);
    cudaFree(da); cudaFree(db); cudaFree(dc);
}

int main() {
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    void* ws; size_t ws_sz = 32ull * 1024 * 1024; cudaMalloc(&ws, ws_sz);
    bench_cublaslt_bf16_vs_fp8(lt, 8192, 4096, 2048, ws, ws_sz);
    bench_cublaslt_bf16_vs_fp8(lt, 8192, 8192, 2048, ws, ws_sz);
    bench_cublaslt_bf16_vs_fp8(lt, 16, 4096, 2048, ws, ws_sz);
    bench_cublaslt_bf16_vs_fp8(lt, 1, 4096, 2048, ws, ws_sz);
    cudaFree(ws); cublasLtDestroy(lt);
    return 0;
}