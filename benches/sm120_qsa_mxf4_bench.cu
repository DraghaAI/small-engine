// P3: SM120a Native NVFP4 (kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.e2m1.e2m1.f32.ue4m3)
// Exact hardware match for QSA's NVFP4 KV cache (VS=16 UE4M3 scales, 4x peak FLOPS over FP16 m16n8k16!).
// Build:
//   nvcc -std=c++20 -O3 -Xptxas=-v -gencode=arch=compute_120a,code=sm_120a \
//        -o build/sm120_qsa_mxf4_bench benches/sm120_qsa_mxf4_bench.cu

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

__device__ __forceinline__ void mma_m16n8k64_e2m1_e2m1_ue4m3_4x(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4],
    uint32_t sfa,
    uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
        " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {%15,%16}, {%17}, {%18,%19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
          "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
#else
    (void)a; (void)b; (void)sfa; (void)sfb;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

static float e2m1_host(uint8_t n) {
    static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = lut[n & 7u];
    return (n & 8u) ? -v : v;
}

static float ue4m3_host(uint8_t b) {
    const int e = (b >> 3) & 0x0Fu;
    const int m = b & 0x07u;
    if (e == 0) return std::ldexp(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
}

// Each register holds 8 packed E2M1 nibbles (k0 in bits [3:0], k1 in [7:4], ..., k7 in [31:28]).
__global__ void test_mxf4nvf4_4x_kernel(
    const uint8_t* __restrict__ q_nib,   // [16, 64] values 0..15
    const uint8_t* __restrict__ k_nib,   // [8, 64] values 0..15
    const uint8_t* __restrict__ q_sf,    // [16, 4] UE4M3 (VS=16 -> 4 scales per K=64!)
    const uint8_t* __restrict__ k_sf,    // [8, 4] UE4M3
    float* __restrict__ out              // [16, 8]
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int gid = lane >> 2;
    const int tig = lane & 3;
    auto pack8 = [](const uint8_t* row, int k0) -> uint32_t {
        uint32_t w = 0u;
        for (int j = 0; j < 8; ++j) w |= static_cast<uint32_t>(row[k0 + j] & 0x0Fu) << (j * 4);
        return w;
    };
    uint32_t a[4] = {
        pack8(q_nib + gid * 64, tig * 8),
        pack8(q_nib + (gid + 8) * 64, tig * 8),
        pack8(q_nib + gid * 64, 32 + tig * 8),
        pack8(q_nib + (gid + 8) * 64, 32 + tig * 8),
    };
    uint32_t b[2] = {
        pack8(k_nib + gid * 64, tig * 8),
        pack8(k_nib + gid * 64, 32 + tig * 8),
    };
    // scale_vec::4X: byte i holds scale for k-block i (0..3); tid%4 selects which row/col lane!
    // Per PTX ISA 8.7+ for m16n8k64 scale_vec::4X:
    //   A row = gid + (tig & 1) * 8? Actually: for sfa, each thread supplies 4 bytes of row (gid + (tig>>1)*8?):
    //   Verify against exact host reference!
    auto pack_sf4 = [](const uint8_t* r) -> uint32_t {
        return uint32_t(r[0]) | (uint32_t(r[1]) << 8) | (uint32_t(r[2]) << 16) | (uint32_t(r[3]) << 24);
    };
    // Standard 4X mapping: threads with tig==0..1 supply row gid, tig==2..3 supply row gid+8
    const uint32_t sfa = pack_sf4(q_sf + ((tig & 1) ? (gid + 8) : gid) * 4);
    const uint32_t sfb = pack_sf4(k_sf + gid * 4);

    float c[4] = {0.f, 0.f, 0.f, 0.f}, d[4];
    mma_m16n8k64_e2m1_e2m1_ue4m3_4x(d, a, b, c, sfa, sfb);
    out[gid * 8 + tig * 2 + 0] = d[0];
    out[gid * 8 + tig * 2 + 1] = d[1];
    out[(gid + 8) * 8 + tig * 2 + 0] = d[2];
    out[(gid + 8) * 8 + tig * 2 + 1] = d[3];
}

__global__ void bench_mxf4nvf4_issue_kernel(float* out, int iters) {
    uint32_t a[4] = {0x12345678u, 0x23456789u, 0x3456789Au, 0x456789ABu};
    uint32_t b[2] = {0x11223344u, 0x55667788u};
    uint32_t sfa = 0x38383838u, sfb = 0x38383838u;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < iters; ++i) {
        mma_m16n8k64_e2m1_e2m1_ue4m3_4x(acc, a, b, acc, sfa, sfb);
        a[0] ^= uint32_t(i);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = acc[0] + acc[1] + acc[2] + acc[3];
}

int main() {
    std::vector<uint8_t> hq(16 * 64), hk(8 * 64), hsq(16 * 4, 0x38), hsk(8 * 4, 0x38);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = uint8_t((i * 5 + 1) & 0x0Fu);
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = uint8_t((i * 7 + 3) & 0x0Fu);
    // Distinct scales per row and per 16-elem K-block to catch any layout bug!
    for (int m = 0; m < 16; ++m) for (int b = 0; b < 4; ++b) hsq[m * 4 + b] = uint8_t(0x30 + ((m + b) & 7));
    for (int n = 0; n < 8; ++n)  for (int b = 0; b < 4; ++b) hsk[n * 4 + b] = uint8_t(0x34 + ((n + b) & 7));

    std::vector<float> href(16 * 8, 0.f), hout(16 * 8, 0.f);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
            float s = 0.f;
            for (int k = 0; k < 64; ++k) {
                const float sq = ue4m3_host(hsq[m * 4 + (k >> 4)]);
                const float sk = ue4m3_host(hsk[n * 4 + (k >> 4)]);
                s += (e2m1_host(hq[m * 64 + k]) * sq) * (e2m1_host(hk[n * 64 + k]) * sk);
            }
            href[m * 8 + n] = s;
        }
    }

    uint8_t *dq, *dk, *dsq, *dsk; float* dout;
    cudaMalloc(&dq, hq.size()); cudaMalloc(&dk, hk.size());
    cudaMalloc(&dsq, hsq.size()); cudaMalloc(&dsk, hsk.size());
    cudaMalloc(&dout, 16 * 8 * sizeof(float));
    cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsq, hsq.data(), hsq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsk, hsk.data(), hsk.size(), cudaMemcpyHostToDevice);

    test_mxf4nvf4_4x_kernel<<<1, 32>>>(dq, dk, dsq, dsk, dout);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { std::fprintf(stderr, "err: %s\n", cudaGetErrorString(err)); return 1; }
    cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost);

    float max_rel = 0.f;
    for (size_t i = 0; i < hout.size(); ++i) {
        float rel = std::fabs(hout[i] - href[i]) / std::fmax(1e-4f, std::fabs(href[i]));
        max_rel = std::fmax(max_rel, rel);
    }
    std::printf("[P3 mxf4nvf4 scale_vec::4X UE4M3] max_rel=%.3e %s\n", max_rel, max_rel < 1e-4f ? "PASS" : "FAIL");
    if (max_rel >= 1e-4f) {
        for (int m = 0; m < 4; ++m) std::printf("  m=%d ref=%.4f got=%.4f\n", m, href[m * 8], hout[m * 8]);
    }

    // Issue rate benchmark
    constexpr int kBlocks = 376, kThreads = 256, kIters = 20000;
    bench_mxf4nvf4_issue_kernel<<<kBlocks, kThreads>>>(dout, 100);
    cudaDeviceSynchronize();
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    bench_mxf4nvf4_issue_kernel<<<kBlocks, kThreads>>>(dout, kIters);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms = 0.f; cudaEventElapsedTime(&ms, s, e);
    const double flops = double(kBlocks) * (kThreads / 32) * double(kIters) * (2.0 * 16.0 * 8.0 * 64.0);
    std::printf("[P3 mxf4nvf4 issue] %.3f ms -> %.1f TFLOP/s\n", ms, flops / (ms * 1e9));
    return (max_rel < 1e-4f) ? 0 : 1;
}