// Standalone SM120a correctness & ptxas check for P4c:
//   qwen::moe::bk128_tma::moe_bm64_bk128_tma_ws_kernel (FC1 & FC2)
// Build:
//   nvcc -std=c++20 -O3 -Xptxas=-v -gencode=arch=compute_120a,code=sm_120a \
//        -I csrc/cuda_shims -o build/sm120_bk128_tma_test benches/sm120_bk128_tma_test.cu

#include "qwen_moe_fp8_bk128_tma.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static float e4m3_to_f32(uint8_t b) {
    const float s = (b & 0x80u) ? -1.0f : 1.0f;
    const int e = (b >> 3) & 0x0Fu;
    const int m = b & 0x07u;
    if (e == 0) return s * std::ldexp(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return s * std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
}

static float silu_host(float x) { return x / (1.0f + std::exp(-x)); }

static bool test_case(bool is_fc1) {
    constexpr int32_t M = 64;
    constexpr int32_t K = 256;
    const int32_t N = is_fc1 ? 128 : 128;
    const int32_t kBN = is_fc1 ? 32 : 64;
    const int32_t kb = K / 128;
    const int32_t nb = N / 128;
    const int32_t w_rows = is_fc1 ? 2 * N : N;

    std::vector<uint8_t> h_a(M * K), h_w(w_rows * K);
    std::vector<float> h_sfa(M * kb), h_sfw((w_rows / 128) * kb);
    for (size_t i = 0; i < h_a.size(); ++i) h_a[i] = static_cast<uint8_t>((i * 13 + 7) % 55);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = static_cast<uint8_t>((i * 17 + 3) % 55);
    for (size_t i = 0; i < h_sfa.size(); ++i) h_sfa[i] = 0.25f + 0.125f * static_cast<float>(i % 4);
    for (size_t i = 0; i < h_sfw.size(); ++i) h_sfw[i] = 0.5f + 0.25f * static_cast<float>(i % 3);

    std::vector<float> h_ref(M * N, 0.0f), h_out(M * N, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < N; ++n) {
            double g = 0.0, u = 0.0;
            for (int32_t k = 0; k < kb; ++k) {
                double bg = 0.0, bu = 0.0;
                for (int32_t j = 0; j < 128; ++j) {
                    const double av = e4m3_to_f32(h_a[m * K + k * 128 + j]);
                    bg += av * e4m3_to_f32(h_w[n * K + k * 128 + j]);
                    if (is_fc1) bu += av * e4m3_to_f32(h_w[(N + n) * K + k * 128 + j]);
                }
                const double sa = h_sfa[m * kb + k];
                g += bg * sa * h_sfw[(n / 128) * kb + k];
                if (is_fc1) u += bu * sa * h_sfw[((N + n) / 128) * kb + k];
            }
            h_ref[m * N + n] = is_fc1 ? static_cast<float>(silu_host(static_cast<float>(g)) * u)
                                      : static_cast<float>(g);
        }
    }

    qwen::moe::QwenMoeWorkTile tile{0, 0, M, 0};
    int32_t num_tiles = 1;
    uint8_t *d_a = nullptr, *d_w = nullptr;
    float *d_sfa = nullptr, *d_sfw = nullptr, *d_out = nullptr;
    qwen::moe::QwenMoeWorkTile* d_tile = nullptr;
    int32_t* d_nt = nullptr;
    cudaMalloc(&d_a, h_a.size());
    cudaMalloc(&d_w, h_w.size());
    cudaMalloc(&d_sfa, h_sfa.size() * sizeof(float));
    cudaMalloc(&d_sfw, h_sfw.size() * sizeof(float));
    cudaMalloc(&d_out, h_out.size() * sizeof(float));
    cudaMalloc(&d_tile, sizeof(tile));
    cudaMalloc(&d_nt, sizeof(num_tiles));
    cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sfa, h_sfa.data(), h_sfa.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sfw, h_sfw.data(), h_sfw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tile, &tile, sizeof(tile), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nt, &num_tiles, sizeof(num_tiles), cudaMemcpyHostToDevice);

    qwen::moe::ContiguousFp8Weights wv{d_w, d_sfw, w_rows * K, (w_rows / 128) * kb};
    const int32_t grid = N / kBN;
    if (is_fc1) {
        constexpr size_t smem = qwen::moe::bk128_tma::smem_bytes<32, true>();
        qwen::moe::bk128_tma::moe_bm64_bk128_tma_ws_kernel<32, true, qwen::moe::ContiguousFp8Weights>
            <<<grid, qwen::moe::bk128_tma::kTotalThreads, smem>>>(
                d_a, d_sfa, d_tile, d_nt, wv, d_out, N, K);
    } else {
        constexpr size_t smem = qwen::moe::bk128_tma::smem_bytes<64, false>();
        qwen::moe::bk128_tma::moe_bm64_bk128_tma_ws_kernel<64, false, qwen::moe::ContiguousFp8Weights>
            <<<grid, qwen::moe::bk128_tma::kTotalThreads, smem>>>(
                d_a, d_sfa, d_tile, d_nt, wv, d_out, N, K);
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "TMA %s kernel failed: %s\n", is_fc1 ? "FC1" : "FC2", cudaGetErrorString(err));
        return false;
    }
    cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float max_rel = 0.0f;
    for (size_t i = 0; i < h_out.size(); ++i) {
        const float denom = std::fmax(1e-3f, std::fabs(h_ref[i]));
        max_rel = std::fmax(max_rel, std::fabs(h_out[i] - h_ref[i]) / denom);
    }
    std::printf("[BK128 TMA WS %s] max_rel=%.3e %s\n",
                is_fc1 ? "FC1" : "FC2", max_rel, max_rel < 2e-2f ? "PASS" : "FAIL");
    cudaFree(d_a); cudaFree(d_w); cudaFree(d_sfa); cudaFree(d_sfw);
    cudaFree(d_out); cudaFree(d_tile); cudaFree(d_nt);
    return max_rel < 2e-2f;
}

int main() {
    bool ok1 = test_case(true);
    bool ok2 = test_case(false);
    return (ok1 && ok2) ? 0 : 1;
}