// Standalone SM120a correctness & ptxas check for P3 helper:
//   qwen::qsa_mxf8::qk_dot_m16n8k32_e4m3_e2m1 (kind::mxf8f6f4 e4m3 x e2m1 ue8m0)
// Build:
//   nvcc -std=c++20 -O3 -Xptxas=-v -gencode=arch=compute_120a,code=sm_120a \
//        -I csrc/cuda_shims -o build/sm120_qsa_mxf8_test benches/sm120_qsa_mxf8_test.cu

#include "qwen_attn_qsa_mxf8.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static float e4m3_host(uint8_t b) {
    const float s = (b & 0x80u) ? -1.0f : 1.0f;
    const int e = (b >> 3) & 0x0Fu;
    const int m = b & 0x07u;
    if (e == 0) return s * std::ldexp(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return s * std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
}

static float e2m1_host(uint8_t n) {
    static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = lut[n & 7u];
    return (n & 8u) ? -v : v;
}

__global__ void test_qsa_mxf8_qk_kernel(
    const uint8_t* __restrict__ q_e4m3,   // [16, 32] row-major
    const uint8_t* __restrict__ k_e2m1,   // [8, 32] low 4 bits per byte
    uint8_t sfa_byte,
    uint8_t sfb_byte,
    float* __restrict__ out               // [16, 8]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const int lane = static_cast<int>(threadIdx.x);
    const int gid = lane >> 2;
    const int tig = lane & 3;

    uint32_t a[4] = {};
    // m16n8k32 A layout: row0=gid, row1=gid+8, col chunks [tig*4..+3] and [16+tig*4..+3]
    for (int r = 0; r < 2; ++r) {
        const int row = gid + r * 8;
        uint32_t w0 = 0u, w1 = 0u;
        for (int j = 0; j < 4; ++j) {
            w0 |= static_cast<uint32_t>(q_e4m3[row * 32 + tig * 4 + j]) << (j * 8);
            w1 |= static_cast<uint32_t>(q_e4m3[row * 32 + 16 + tig * 4 + j]) << (j * 8);
        }
        a[r] = w0;
        a[r + 2] = w1;
    }

    uint32_t b_raw[2] = {};
    // m16n8k32 B layout (col-major K^T): col=gid, k chunks [tig*4..+3] and [16+tig*4..+3]
    for (int j = 0; j < 4; ++j) {
        b_raw[0] |= static_cast<uint32_t>(k_e2m1[gid * 32 + tig * 4 + j] & 0x0Fu) << (j * 8);
        b_raw[1] |= static_cast<uint32_t>(k_e2m1[gid * 32 + 16 + tig * 4 + j] & 0x0Fu) << (j * 8);
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    qwen::qsa_mxf8::qk_dot_m16n8k32_e4m3_e2m1(
        acc, a, b_raw, static_cast<uint32_t>(sfa_byte), static_cast<uint32_t>(sfb_byte));

    out[gid * 8 + tig * 2 + 0] = acc[0];
    out[gid * 8 + tig * 2 + 1] = acc[1];
    out[(gid + 8) * 8 + tig * 2 + 0] = acc[2];
    out[(gid + 8) * 8 + tig * 2 + 1] = acc[3];
#else
    (void)q_e4m3; (void)k_e2m1; (void)sfa_byte; (void)sfb_byte; (void)out;
#endif
}

int main() {
    std::vector<uint8_t> hq(16 * 32), hk(8 * 32);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = static_cast<uint8_t>(0x30u + (i % 16)); // small positive e4m3
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = static_cast<uint8_t>((i * 3 + 1) & 0x0Fu);
    const uint8_t sfa = 127; // 2^0 = 1.0
    const uint8_t sfb = 128; // 2^1 = 2.0

    std::vector<float> href(16 * 8, 0.0f), hout(16 * 8, 0.0f);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
            float s = 0.0f;
            for (int k = 0; k < 32; ++k) s += e4m3_host(hq[m * 32 + k]) * e2m1_host(hk[n * 32 + k]);
            href[m * 8 + n] = s * 1.0f * 2.0f;
        }
    }

    uint8_t *dq = nullptr, *dk = nullptr;
    float* dout = nullptr;
    cudaMalloc(&dq, hq.size());
    cudaMalloc(&dk, hk.size());
    cudaMalloc(&dout, hout.size() * sizeof(float));
    cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice);

    test_qsa_mxf8_qk_kernel<<<1, 32>>>(dq, dk, sfa, sfb, dout);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "qsa_mxf8 test launch error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_rel = 0.0f;
    for (size_t i = 0; i < hout.size(); ++i) {
        const float denom = std::fmax(1e-5f, std::fabs(href[i]));
        max_rel = std::fmax(max_rel, std::fabs(hout[i] - href[i]) / denom);
    }
    std::printf("[P3 QSA mxf8f6f4 QK^T] max_rel=%.3e %s\n", max_rel, max_rel < 1e-5f ? "PASS" : "FAIL");
    cudaFree(dq); cudaFree(dk); cudaFree(dout);
    return (max_rel < 1e-5f) ? 0 : 1;
}