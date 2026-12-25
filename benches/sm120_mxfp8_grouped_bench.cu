// P4e: Grouped MXFP8 MoE SM120a benchmark & real-weight parity check
// Compares moe_mxfp8_sm120_tc_gemm_kernel (native kind::mxf8f6f4 e4m3 x e4m3 ue8m0)
// against bk128<3> (FP8 block-128) on exact Qwen4-35B-A3B shapes (M=8192 top-8, 256 experts).
#include "qwen_moe_fp8_bk128.cuh"
#include "qwen_moe_mxfp8.cuh"
#include <cmath>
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

static float e4m3_h(uint8_t b) {
    const float s = (b & 0x80u) ? -1.f : 1.f;
    const int e = (b >> 3) & 0x0Fu, m = b & 0x07u;
    if (e == 0) return s * std::ldexp(float(m), -9);
    if (e == 15 && m == 7) return 0.f;
    return s * std::ldexp(1.f + float(m) / 8.f, e - 7);
}
static float ue8m0_h(uint8_t b) { return std::ldexp(1.f, int(b) - 127); }
static float silu_h(float x) { return x / (1.f + std::exp(-x)); }

int main() {
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    const int grid = prop.multiProcessorCount * 2;
    constexpr int32_t E = 256, T = 4, NT = E * T, R = NT * 64;

    std::vector<qwen::moe::QwenMoeWorkTile> h_tiles(NT);
    for (int e = 0; e < E; ++e)
        for (int t = 0; t < T; ++t)
            h_tiles[e * T + t] = {e, (e * T + t) * 64, 64, 0};
    qwen::moe::QwenMoeWorkTile* d_tiles; int32_t* d_nt;
    cudaMalloc(&d_tiles, h_tiles.size() * sizeof(qwen::moe::QwenMoeWorkTile));
    cudaMalloc(&d_nt, 4);
    cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(qwen::moe::QwenMoeWorkTile), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nt, &NT, 4, cudaMemcpyHostToDevice);

    // 1) Correctness check on 1 tile (FC1: M=64, N=128, K=128)
    {
        constexpr int32_t M = 64, N = 128, K = 128, kb = K / 32;
        std::vector<uint8_t> ha(M * K), hsa(M * kb, 127), hw(2 * N * K), hsw(2 * N * kb, 127);
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = uint8_t((i * 11 + 3) % 48);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = uint8_t((i * 13 + 7) % 48);
        for (size_t i = 0; i < hsa.size(); ++i) hsa[i] = uint8_t(126 + (i % 3));
        for (size_t i = 0; i < hsw.size(); ++i) hsw[i] = uint8_t(126 + (i % 3));

        std::vector<float> href(M * N, 0.f), hout(M * N, 0.f);
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            double g = 0.0, u = 0.0;
            for (int k = 0; k < K; ++k) {
                double av = e4m3_h(ha[m * K + k]) * ue8m0_h(hsa[m * kb + k / 32]);
                g += av * e4m3_h(hw[n * K + k]) * ue8m0_h(hsw[n * kb + k / 32]);
                u += av * e4m3_h(hw[(N + n) * K + k]) * ue8m0_h(hsw[(N + n) * kb + k / 32]);
            }
            href[m * N + n] = float(silu_h(float(g)) * u);
        }

        uint8_t *da, *dsa, *dw, *dsw; float* dout;
        qwen::moe::QwenMoeWorkTile tile{0, 0, M, 0};
        qwen::moe::QwenMoeWorkTile* dt; int32_t* dn; int32_t one = 1;
        cudaMalloc(&da, ha.size()); cudaMalloc(&dsa, hsa.size());
        cudaMalloc(&dw, hw.size()); cudaMalloc(&dsw, hsw.size());
        cudaMalloc(&dout, M * N * 4); cudaMalloc(&dt, sizeof(tile)); cudaMalloc(&dn, 4);
        cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsa, hsa.data(), hsa.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsw, hsw.data(), hsw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dt, &tile, sizeof(tile), cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice);

        qwen_moe_mxfp8::ContiguousMxfp8Weights wv{dw, dsw, int64_t(2 * N * K), int64_t(2 * N * kb)};
        constexpr size_t smem = qwen_moe_mxfp8::Mxfp8SmemLayout<64, 32, 64, true>::kTotalBytes;
        qwen_moe_mxfp8::moe_mxfp8_sm120_tc_gemm_kernel<64, 32, 64, true, qwen_moe_mxfp8::ContiguousMxfp8Weights>
            <<<4, 256, smem>>>(da, dsa, dt, dn, wv, dout, N, K);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { std::fprintf(stderr, "mxfp8 kernel err: %s\n", cudaGetErrorString(err)); return 1; }
        cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost);
        float max_rel = 0.f;
        for (size_t i = 0; i < hout.size(); ++i)
            max_rel = std::fmax(max_rel, std::fabs(hout[i] - href[i]) / std::fmax(1e-3f, std::fabs(href[i])));
        std::printf("[P4e grouped MXFP8 FC1 verify] smem=%zu B, max_rel=%.3e %s\n", smem, max_rel, max_rel < 1e-3f ? "PASS" : "FAIL");
        cudaFree(da); cudaFree(dsa); cudaFree(dw); cudaFree(dsw); cudaFree(dout); cudaFree(dt); cudaFree(dn);
    }

    // 2) Full Qwen4-35B-A3B grouped benchmark (FC1: N=512x2, K=2048; FC2: N=2048, K=512)
    for (int mode = 0; mode < 2; ++mode) {
        const bool is_fc1 = (mode == 0);
        const int32_t K = is_fc1 ? 2048 : 512;
        const int32_t N = is_fc1 ? 512 : 2048;
        const int32_t wr = is_fc1 ? (2 * N) : N;
        const int32_t kb32 = K / 32, kb128 = K / 128;

        uint8_t *da, *dw, *dsa8, *dsw8; float *dsa32, *dsw32, *dout;
        cudaMalloc(&da, size_t(R) * K);
        cudaMalloc(&dw, size_t(E) * wr * K);
        cudaMalloc(&dsa8, size_t(R) * kb32);
        cudaMalloc(&dsw8, size_t(E) * wr * kb32);
        cudaMalloc(&dsa32, size_t(R) * kb128 * 4);
        cudaMalloc(&dsw32, size_t(E) * (wr / 128) * kb128 * 4);
        cudaMalloc(&dout, size_t(R) * N * 4);
        cudaMemset(da, 0x38, size_t(R) * K);
        cudaMemset(dw, 0x38, size_t(E) * wr * K);
        cudaMemset(dsa8, 127, size_t(R) * kb32);
        cudaMemset(dsw8, 127, size_t(E) * wr * kb32);
        cudaMemset(dsa32, 0x3f, size_t(R) * kb128 * 4);
        cudaMemset(dsw32, 0x3f, size_t(E) * (wr / 128) * kb128 * 4);

        qwen::moe::ContiguousFp8Weights wv_fp8{dw, dsw32, int64_t(wr) * K, int64_t(wr / 128) * kb128};
        qwen_moe_mxfp8::ContiguousMxfp8Weights wv_mx{dw, dsw8, int64_t(wr) * K, int64_t(wr) * kb32};
        const double fl = 2.0 * double(R) * double(wr) * double(K);

        if (is_fc1) {
            constexpr size_t sm = qwen_moe_mxfp8::Mxfp8SmemLayout<64, 32, 64, true>::kTotalBytes;
            cudaFuncSetAttribute(qwen_moe_mxfp8::moe_mxfp8_sm120_tc_gemm_kernel<64, 32, 64, true, qwen_moe_mxfp8::ContiguousMxfp8Weights>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
            float m_fp8 = bench_ms([&]{ qwen::moe::bk128::launch_fc1<3>(da, dsa32, d_tiles, d_nt, wv_fp8, dout, N, K, nullptr, true, 0); });
            float m_mx = bench_ms([&]{
                qwen_moe_mxfp8::moe_mxfp8_sm120_tc_gemm_kernel<64, 32, 64, true, qwen_moe_mxfp8::ContiguousMxfp8Weights>
                    <<<grid, 256, sm>>>(da, dsa8, d_tiles, d_nt, wv_mx, dout, N, K);
            });
            std::printf("FC1 (rows=%d, N=%dx2, K=%d): bk128<3>=%.3fms (%.1f TF/s) | mxfp8_64x32x64=%.3fms (%.1f TF/s) [smem=%zu B]\n",
                R, N, K, m_fp8, fl/(m_fp8*1e9), m_mx, fl/(m_mx*1e9), sm);
        } else {
            constexpr size_t sm = qwen_moe_mxfp8::Mxfp8SmemLayout<64, 64, 64, false>::kTotalBytes;
            cudaFuncSetAttribute(qwen_moe_mxfp8::moe_mxfp8_sm120_tc_gemm_kernel<64, 64, 64, false, qwen_moe_mxfp8::ContiguousMxfp8Weights>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
            float m_fp8 = bench_ms([&]{ qwen::moe::bk128::launch_fc2<3>(da, dsa32, d_tiles, d_nt, wv_fp8, dout, N, K, nullptr, true, 0); });
            float m_mx = bench_ms([&]{
                qwen_moe_mxfp8::moe_mxfp8_sm120_tc_gemm_kernel<64, 64, 64, false, qwen_moe_mxfp8::ContiguousMxfp8Weights>
                    <<<grid, 256, sm>>>(da, dsa8, d_tiles, d_nt, wv_mx, dout, N, K);
            });
            std::printf("FC2 (rows=%d, N=%d, K=%d): bk128<3>=%.3fms (%.1f TF/s) | mxfp8_64x64x64=%.3fms (%.1f TF/s) [smem=%zu B]\n",
                R, N, K, m_fp8, fl/(m_fp8*1e9), m_mx, fl/(m_mx*1e9), sm);
        }
        cudaFree(da); cudaFree(dw); cudaFree(dsa8); cudaFree(dsw8); cudaFree(dsa32); cudaFree(dsw32); cudaFree(dout);
    }
    return 0;
}