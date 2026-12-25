// Exact Qwen4-35B-A3B MoE Prefill Shape Benchmark (SM120a):
//   P4a: bk128<2> and bk128<3> (cp.async + XOR swizzle, 2 CTAs/SM)
//   P4d: bk128_fc1_fused_quant (fuses SwiGLU + 1x128 FP8 quant)
//   P4c: bk128_tma_ws (bulk TMA .shared::cta + setmaxnreg warp-spec + evict_first)
// Build:
//   nvcc -std=c++20 -O3 -gencode=arch=compute_120a,code=sm_120a \
//        -I csrc/cuda_shims -o build/sm120_bk128_tma_bench benches/sm120_bk128_tma_bench.cu

#include "qwen_moe_fp8_bk128_tma.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static float bench_ms(auto&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    return ms / static_cast<float>(iters);
}

int main() {
    // Qwen4-35B-A3B routed MoE prefill geometry at batched M=8192, top-8 over 256 experts:
    //   65,536 routed token-expert pairs -> ~256 tokens/expert = 4 BM=64 tiles/expert -> 1024 tiles.
    constexpr int32_t kNumExperts = 256;
    constexpr int32_t kTilesPerExp = 4; // 256 tokens / 64 = 4
    constexpr int32_t kNumTiles = kNumExperts * kTilesPerExp; // 1024
    constexpr int32_t kTotalRows = kNumTiles * 64; // 65,536
    constexpr int32_t kHidden = 2048;
    constexpr int32_t kInter = 512;

    std::vector<qwen::moe::QwenMoeWorkTile> h_tiles(kNumTiles);
    for (int32_t e = 0; e < kNumExperts; ++e) {
        for (int32_t t = 0; t < kTilesPerExp; ++t) {
            const int32_t idx = e * kTilesPerExp + t;
            h_tiles[idx] = {e, idx * 64, 64, 0};
        }
    }

    qwen::moe::QwenMoeWorkTile* d_tiles = nullptr;
    int32_t* d_nt = nullptr;
    cudaMalloc(&d_tiles, h_tiles.size() * sizeof(qwen::moe::QwenMoeWorkTile));
    cudaMalloc(&d_nt, sizeof(int32_t));
    cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(qwen::moe::QwenMoeWorkTile), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nt, &kNumTiles, sizeof(int32_t), cudaMemcpyHostToDevice);

    int dev = 0;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    const int32_t sm_count = prop.multiProcessorCount;
    std::printf("Device: %s (%d SMs), M=8192 top-8, %d experts, %d tiles (%d rows)\n\n",
                prop.name, sm_count, kNumExperts, kNumTiles, kTotalRows);

    // ===== FC1: K=2048, N=512 (gate+up -> [rows, 512]) =====
    {
        constexpr int32_t K = kHidden, N = kInter;
        constexpr int32_t kb = K / 128;
        constexpr int32_t w_rows = 2 * N;
        uint8_t *d_a = nullptr, *d_w = nullptr, *d_aq = nullptr;
        float *d_sfa = nullptr, *d_sfw = nullptr, *d_out = nullptr, *d_sfaq = nullptr;
        cudaMalloc(&d_a, size_t(kTotalRows) * K);
        cudaMalloc(&d_sfa, size_t(kTotalRows) * kb * sizeof(float));
        cudaMalloc(&d_w, size_t(kNumExperts) * w_rows * K);
        cudaMalloc(&d_sfw, size_t(kNumExperts) * (w_rows / 128) * kb * sizeof(float));
        cudaMalloc(&d_out, size_t(kTotalRows) * N * sizeof(float));
        cudaMalloc(&d_aq, size_t(kTotalRows) * N);
        cudaMalloc(&d_sfaq, size_t(kTotalRows) * (N / 128) * sizeof(float));
        cudaMemset(d_a, 0x38, size_t(kTotalRows) * K);
        cudaMemset(d_w, 0x38, size_t(kNumExperts) * w_rows * K);
        cudaMemset(d_sfa, 0, size_t(kTotalRows) * kb * sizeof(float));
        cudaMemset(d_sfw, 0, size_t(kNumExperts) * (w_rows / 128) * kb * sizeof(float));

        qwen::moe::ContiguousFp8Weights wv{d_w, d_sfw, int64_t(w_rows) * K, int64_t(w_rows / 128) * kb};
        const double flops = 2.0 * double(kTotalRows) * double(w_rows) * double(K);
        const int grid_2cta = sm_count * 2;
        const int grid_1cta = sm_count;

        float ms_s2 = bench_ms([&] {
            qwen::moe::bk128::launch_fc1<2>(d_a, d_sfa, d_tiles, d_nt, wv, d_out, N, K, nullptr, true, 0);
        });
        float ms_s3 = bench_ms([&] {
            qwen::moe::bk128::launch_fc1<3>(d_a, d_sfa, d_tiles, d_nt, wv, d_out, N, K, nullptr, true, 0);
        });
        uint8_t* d_aq_s3 = nullptr; float* d_sfaq_s3 = nullptr;
        cudaMalloc(&d_aq_s3, size_t(kTotalRows) * N);
        cudaMalloc(&d_sfaq_s3, size_t(kTotalRows) * (N / 128) * sizeof(float));
        float ms_fq = bench_ms([&] {
            qwen::moe::bk128::launch_fc1_fused_quant(d_a, d_sfa, d_tiles, d_nt, wv, d_aq, d_sfaq, N, K, nullptr, true, 0);
        });
        float ms_fq_s3 = bench_ms([&] {
            qwen::moe::bk128::launch_fc1_fused_quant_s3(d_a, d_sfa, d_tiles, d_nt, wv, d_aq_s3, d_sfaq_s3, N, K, nullptr, true, 0);
        });
        // Bit-exact check on first 64*512 bytes
        std::vector<uint8_t> h1(64 * N), h2(64 * N);
        cudaMemcpy(h1.data(), d_aq, h1.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(h2.data(), d_aq_s3, h2.size(), cudaMemcpyDeviceToHost);
        int diffs = 0;
        for (size_t i = 0; i < h1.size(); ++i) if (h1[i] != h2[i]) ++diffs;
        cudaFree(d_aq_s3); cudaFree(d_sfaq_s3);
        int32_t* d_nrows = nullptr;
        cudaMalloc(&d_nrows, sizeof(int32_t));
        cudaMemcpy(d_nrows, &kTotalRows, sizeof(int32_t), cudaMemcpyHostToDevice);
        float ms_s3_plus_q = bench_ms([&] {
            qwen::moe::bk128::launch_fc1<3>(d_a, d_sfa, d_tiles, d_nt, wv, d_out, N, K, nullptr, true, 0);
            int32_t total_blocks = kTotalRows * (N / 128);
            int32_t g = (total_blocks + 3) / 4;
            qwen::moe::moe_quant_1x128_fp8_kernel<<<g, 128>>>(d_out, d_nrows, d_aq, d_sfaq, N);
        });
        cudaFree(d_nrows);
        (void)grid_2cta;
        constexpr size_t tma_smem = qwen::moe::bk128_tma::smem_bytes<32, true>();
        float ms_tma = bench_ms([&] {
            qwen::moe::bk128_tma::moe_bm64_bk128_tma_ws_kernel<32, true, qwen::moe::ContiguousFp8Weights>
                <<<grid_1cta, qwen::moe::bk128_tma::kTotalThreads, tma_smem>>>(
                    d_a, d_sfa, d_tiles, d_nt, wv, d_out, N, K);
        });
        float ms_tma_g = bench_ms([&] {
            qwen::moe::bk128_tma::moe_bm64_bk128_tma_ws_kernel<32, true, qwen::moe::ContiguousFp8Weights>
                <<<grid_2cta, qwen::moe::bk128_tma::kTotalThreads, tma_smem>>>(
                    d_a, d_sfa, d_tiles, d_nt, wv, d_out, N, K);
        });
        // Check FC1 TMA launched cleanly
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) std::printf("FC1 TMA error: %s\n", cudaGetErrorString(err));
        std::printf("FC1 (rows=%d, N=%d x2, K=%d, %.1f GFLOP):\n", kTotalRows, N, K, flops / 1e9);
        std::printf("  P4a bk128<2>             : %6.3f ms (%6.1f TFLOP/s)\n", ms_s2, flops / (ms_s2 * 1e9));
        std::printf("  P4a bk128<3>             : %6.3f ms (%6.1f TFLOP/s)\n", ms_s3, flops / (ms_s3 * 1e9));
        std::printf("  P4d fq-2stage            : %6.3f ms (%6.1f TFLOP/s)\n", ms_fq, flops / (ms_fq * 1e9));
        std::printf("  P4d fq-3stage (s3)       : %6.3f ms (%6.1f TFLOP/s)  [diffs=%d vs 2stage]\n", ms_fq_s3, flops / (ms_fq_s3 * 1e9), diffs);
        std::printf("  P4c bk128_tma_ws (188)   : %6.3f ms (%6.1f TFLOP/s)\n", ms_tma, flops / (ms_tma * 1e9));
        std::printf("  P4a bk128<3> + quant     : %6.3f ms (%6.1f TFLOP/s)\n", ms_s3_plus_q, flops / (ms_s3_plus_q * 1e9));
        std::printf("  P4c bk128_tma_ws (376)   : %6.3f ms (%6.1f TFLOP/s)\n\n", ms_tma_g, flops / (ms_tma_g * 1e9));

        cudaFree(d_a); cudaFree(d_sfa); cudaFree(d_w); cudaFree(d_sfw);
        cudaFree(d_out); cudaFree(d_aq); cudaFree(d_sfaq);
    }

    // ===== FC2: K=512, N=2048 (down -> [rows, 2048]) =====
    {
        constexpr int32_t K = kInter, N = kHidden;
        constexpr int32_t kb = K / 128;
        uint8_t *d_a = nullptr, *d_w = nullptr;
        float *d_sfa = nullptr, *d_sfw = nullptr, *d_out = nullptr;
        cudaMalloc(&d_a, size_t(kTotalRows) * K);
        cudaMalloc(&d_sfa, size_t(kTotalRows) * kb * sizeof(float));
        cudaMalloc(&d_w, size_t(kNumExperts) * N * K);
        cudaMalloc(&d_sfw, size_t(kNumExperts) * (N / 128) * kb * sizeof(float));
        cudaMalloc(&d_out, size_t(kTotalRows) * N * sizeof(float));
        cudaMemset(d_a, 0x38, size_t(kTotalRows) * K);
        cudaMemset(d_w, 0x38, size_t(kNumExperts) * N * K);
        cudaMemset(d_sfa, 0, size_t(kTotalRows) * kb * sizeof(float));
        cudaMemset(d_sfw, 0, size_t(kNumExperts) * (N / 128) * kb * sizeof(float));

        qwen::moe::ContiguousFp8Weights wv{d_w, d_sfw, int64_t(N) * K, int64_t(N / 128) * kb};
        const double flops = 2.0 * double(kTotalRows) * double(N) * double(K);
        const int grid_1cta = sm_count;

        float ms_s2 = bench_ms([&] {
            qwen::moe::bk128::launch_fc2<2>(d_a, d_sfa, d_tiles, d_nt, wv, d_out, N, K, nullptr, true, 0);
        });
        float ms_s3 = bench_ms([&] {
            qwen::moe::bk128::launch_fc2<3>(d_a, d_sfa, d_tiles, d_nt, wv, d_out, N, K, nullptr, true, 0);
        });
        constexpr size_t tma_smem = qwen::moe::bk128_tma::smem_bytes<64, false>();
        float ms_tma = bench_ms([&] {
            qwen::moe::bk128_tma::moe_bm64_bk128_tma_ws_kernel<64, false, qwen::moe::ContiguousFp8Weights>
                <<<grid_1cta, qwen::moe::bk128_tma::kTotalThreads, tma_smem>>>(
                    d_a, d_sfa, d_tiles, d_nt, wv, d_out, N, K);
        });
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) std::printf("FC2 TMA error: %s\n", cudaGetErrorString(err));
        std::printf("FC2 (rows=%d, N=%d, K=%d, %.1f GFLOP):\n", kTotalRows, N, K, flops / 1e9);
        std::printf("  P4a bk128<2>             : %6.3f ms (%6.1f TFLOP/s)\n", ms_s2, flops / (ms_s2 * 1e9));
        std::printf("  P4a bk128<3>             : %6.3f ms (%6.1f TFLOP/s)\n", ms_s3, flops / (ms_s3 * 1e9));
        std::printf("  P4c bk128_tma_ws (188)   : %6.3f ms (%6.1f TFLOP/s)\n", ms_tma, flops / (ms_tma * 1e9));

        cudaFree(d_a); cudaFree(d_sfa); cudaFree(d_w); cudaFree(d_sfw); cudaFree(d_out);
    }

    cudaFree(d_tiles); cudaFree(d_nt);
    return 0;
}