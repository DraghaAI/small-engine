// Standalone SM120a hardware verification for roadmap features:
//   1. .shared::cta-ONLY TMA (cp.async.bulk + mbarrier + evict_first) +
//      warp-specialized setmaxnreg (verifies zero stack/local-mem fallback!).
//   2. Native kind::mxf8f6f4 mixed e4m3 x e2m1 m16n8k32 MMA with ue8m0 scales
//      and [5:2] E2M1 bit-packing against exact FP64 CPU reference.
//   3. 128x4 swizzled UE8M0 scale-factor bijection check.
//
// Build (SM120a, CUDA 12.8+):
//   nvcc -std=c++20 -O3 -Xptxas=-v -gencode=arch=compute_120a,code=sm_120a \
//        -I csrc/cuda_shims -o build/sm120_roadmap_selftest benches/sm120_roadmap_selftest.cu

#include "qwen_sm120_tma.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static float e4m3_to_f32_host(uint8_t b) {
    const float s = (b & 0x80u) ? -1.0f : 1.0f;
    const int e = (b >> 3) & 0x0Fu;
    const int m = b & 0x07u;
    if (e == 0) return s * std::ldexp(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return s * std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
}

static uint8_t f32_to_e4m3_host(float v) {
    uint8_t best = 0;
    float best_err = 1e30f;
    for (int i = 0; i < 256; ++i) {
        if ((i & 0x7F) == 0x7F) continue;
        float dv = e4m3_to_f32_host(static_cast<uint8_t>(i));
        float err = std::fabs(dv - v);
        if (err < best_err) { best_err = err; best = static_cast<uint8_t>(i); }
    }
    return best;
}

static float e2m1_to_f32_host(uint8_t nibble) {
    static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float s = (nibble & 0x8u) ? -1.0f : 1.0f;
    return s * lut[nibble & 0x7u];
}

static float ue8m0_to_f32_host(uint8_t b) {
    return std::ldexp(1.0f, static_cast<int>(b) - 127);
}

// Kernel 1: TMA (.shared::cta ONLY!) bulk copy + warp-specialized setmaxnreg
__global__ void __launch_bounds__(128, 2) test_tma_cta_ws_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int32_t num_tiles,
    int32_t tile_bytes
) {
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(8) uint64_t bar_full;
    __shared__ __align__(8) uint64_t bar_empty;

    const int32_t tid = threadIdx.x;
    const int32_t warp = tid >> 5;
    const uint32_t bar_full_addr = qwen::sm120::to_cta_saddr(&bar_full);
    const uint32_t bar_empty_addr = qwen::sm120::to_cta_saddr(&bar_empty);
    const uint32_t smem_addr = qwen::sm120::to_cta_saddr(smem);

    if (tid == 0) {
        qwen::sm120::mbarrier_init_cta(bar_full_addr, 1);
        qwen::sm120::mbarrier_init_cta(bar_empty_addr, 96);
    }
    qwen::sm120::fence_proxy_async_cta();
    __syncthreads();

    if (warp == 0) {
        qwen::sm120::setmaxnreg_dec<40>();
        uint32_t empty_phase = 0;
        for (int32_t t = 0; t < num_tiles; ++t) {
            if (t > 0) {
                qwen::sm120::mbarrier_wait_parity_cta(bar_empty_addr, empty_phase);
                empty_phase ^= 1u;
            }
            if (tid == 0) {
                qwen::sm120::mbarrier_expect_tx_cta(bar_full_addr, static_cast<uint32_t>(tile_bytes));
                qwen::sm120::cp_async_bulk_g2s_cta_evict_first(
                    smem_addr, src + static_cast<size_t>(t) * tile_bytes,
                    static_cast<uint32_t>(tile_bytes), bar_full_addr);
            }
        }
    } else {
        qwen::sm120::setmaxnreg_inc<128>();
        const int32_t cid = tid - 32;
        uint32_t full_phase = 0;
        for (int32_t t = 0; t < num_tiles; ++t) {
            qwen::sm120::mbarrier_wait_parity_cta(bar_full_addr, full_phase);
            full_phase ^= 1u;
            for (int32_t i = cid; i < tile_bytes; i += 96) {
                dst[static_cast<size_t>(t) * tile_bytes + i] = static_cast<uint8_t>(smem[i] ^ 0x5Au);
            }
            qwen::sm120::mbarrier_arrive_cta(bar_empty_addr);
        }
    }
}

// Kernel 2: Native SM120a kind::mxf8f6f4 mixed e4m3 x e2m1 m16n8k32 test
__global__ void test_mxf8f6f4_e4m3_e2m1_kernel(
    const uint8_t* __restrict__ a_e4m3,   // [16, 32] row-major
    const uint8_t* __restrict__ b_e2m1_b, // [8, 32] row-major bytes containing 0b00ABCD00
    const uint8_t* __restrict__ sfa_ue8,  // [16]
    const uint8_t* __restrict__ sfb_ue8,  // [8]
    float* __restrict__ out_d             // [16, 8]
) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t gid = lane >> 2;
    const int32_t tig = lane & 3;

    auto pack4 = [](const uint8_t* p) -> uint32_t {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    };

    uint32_t a[4];
    a[0] = pack4(a_e4m3 + (gid + 0) * 32 + tig * 4);
    a[1] = pack4(a_e4m3 + (gid + 8) * 32 + tig * 4);
    a[2] = pack4(a_e4m3 + (gid + 0) * 32 + 16 + tig * 4);
    a[3] = pack4(a_e4m3 + (gid + 8) * 32 + 16 + tig * 4);

    // PTX kind::mxf8f6f4 .e2m1 layout: each byte holds 1 e2m1 nibble in bits [5:2].
    uint32_t b[2];
    b[0] = qwen::sm120::e2m1_p64_to_mxf8f6f4_reg(pack4(b_e2m1_b + gid * 32 + tig * 4));
    b[1] = qwen::sm120::e2m1_p64_to_mxf8f6f4_reg(pack4(b_e2m1_b + gid * 32 + 16 + tig * 4));

    // Scale register layout for tidA=0, tidB=0 (matching qwen_moe_mxfp8.cuh):
    //   SFA: row = ((lane & 1) << 3) | (lane >> 2)
    //   SFB: col = lane >> 2
    const uint32_t sfa = static_cast<uint32_t>(sfa_ue8[((lane & 1) << 3) | (lane >> 2)]);
    const uint32_t sfb = static_cast<uint32_t>(sfb_ue8[lane >> 2]);

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    qwen::sm120::mma_m16n8k32_e4m3_e2m1_ue8m0(d, a, b, c, sfa, sfb, 0, 0, 0, 0);

    out_d[(gid + 0) * 8 + tig * 2 + 0] = d[0];
    out_d[(gid + 0) * 8 + tig * 2 + 1] = d[1];
    out_d[(gid + 8) * 8 + tig * 2 + 0] = d[2];
    out_d[(gid + 8) * 8 + tig * 2 + 1] = d[3];
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "No CUDA device\n");
        return 2;
    }
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // 1. Test TMA (.shared::cta ONLY) + setmaxnreg
    constexpr int32_t kTiles = 64;
    constexpr int32_t kTileBytes = 4096;
    const size_t total = static_cast<size_t>(kTiles) * kTileBytes;
    std::vector<uint8_t> h_src(total), h_dst(total, 0);
    for (size_t i = 0; i < total; ++i) h_src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    uint8_t *d_src = nullptr, *d_dst = nullptr;
    cudaMalloc(&d_src, total);
    cudaMalloc(&d_dst, total);
    cudaMemcpy(d_src, h_src.data(), total, cudaMemcpyHostToDevice);
    test_tma_cta_ws_kernel<<<1, 128, kTileBytes>>>(d_src, d_dst, kTiles, kTileBytes);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "TMA kernel failed: %s\n", cudaGetErrorString(err));
        return 4;
    }
    cudaMemcpy(h_dst.data(), d_dst, total, cudaMemcpyDeviceToHost);
    size_t tma_bad = 0;
    for (size_t i = 0; i < total; ++i) if (h_dst[i] != static_cast<uint8_t>(h_src[i] ^ 0x5Au)) ++tma_bad;
    cudaFree(d_src);
    cudaFree(d_dst);
    std::printf("[TMA .shared::cta + setmaxnreg] mismatches=%zu/%zu %s\n", tma_bad, total, tma_bad == 0 ? "PASS" : "FAIL");
    if (tma_bad != 0) return 1;

    // 2. Test kind::mxf8f6f4 mixed e4m3 x e2m1 m16n8k32
    std::vector<uint8_t> h_a(16 * 32), h_b(8 * 32), h_sfa(16), h_sfb(8);
    for (int i = 0; i < 16 * 32; ++i) h_a[i] = f32_to_e4m3_host(static_cast<float>((i * 7) % 13 - 6) * 0.25f);
    for (int i = 0; i < 8 * 32; ++i) h_b[i] = static_cast<uint8_t>((i * 5 + 3) & 0x0Fu);
    for (int i = 0; i < 16; ++i) h_sfa[i] = static_cast<uint8_t>(125 + (i % 5));
    for (int i = 0; i < 8; ++i) h_sfb[i] = static_cast<uint8_t>(126 + (i % 4));
    std::vector<float> h_ref(16 * 8, 0.0f), h_out(16 * 8, 0.0f);
    for (int m = 0; m < 16; ++m) {
        const double sa = ue8m0_to_f32_host(h_sfa[m]);
        for (int n = 0; n < 8; ++n) {
            const double sb = ue8m0_to_f32_host(h_sfb[n]);
            double acc = 0.0;
            for (int k = 0; k < 32; ++k) {
                acc += static_cast<double>(e4m3_to_f32_host(h_a[m * 32 + k])) *
                       static_cast<double>(e2m1_to_f32_host(h_b[n * 32 + k]));
            }
            h_ref[m * 8 + n] = static_cast<float>(acc * sa * sb);
        }
    }
    uint8_t *d_a = nullptr, *d_b = nullptr, *d_sfa = nullptr, *d_sfb = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_a, h_a.size());
    cudaMalloc(&d_b, h_b.size());
    cudaMalloc(&d_sfa, h_sfa.size());
    cudaMalloc(&d_sfb, h_sfb.size());
    cudaMalloc(&d_out, h_out.size() * sizeof(float));
    cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sfa, h_sfa.data(), h_sfa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sfb, h_sfb.data(), h_sfb.size(), cudaMemcpyHostToDevice);
    test_mxf8f6f4_e4m3_e2m1_kernel<<<1, 32>>>(d_a, d_b, d_sfa, d_sfb, d_out);
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "mxf8f6f4 kernel failed: %s\n", cudaGetErrorString(err));
        return 4;
    }
    cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float max_rel = 0.0f;
    for (size_t i = 0; i < h_out.size(); ++i) {
        const float denom = std::fmax(1e-6f, std::fabs(h_ref[i]));
        max_rel = std::fmax(max_rel, std::fabs(h_out[i] - h_ref[i]) / denom);
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_sfa); cudaFree(d_sfb); cudaFree(d_out);
    std::printf("[kind::mxf8f6f4 e4m3 x e2m1 ue8m0] max_rel=%.3e %s\n", max_rel, max_rel < 1e-5f ? "PASS" : "FAIL");
    if (max_rel >= 1e-5f) return 1;

    // 3. Test 128x4 swizzled UE8M0 bijection (256 rows x 16 k-blocks = 4096 bytes)
    std::vector<uint8_t> seen(256 * 16, 0);
    size_t swiz_bad = 0;
    for (int r = 0; r < 256; ++r) {
        for (int kb = 0; kb < 16; ++kb) {
            size_t off = qwen::sm120::swizzle_ue8m0_128x4_offset(r, kb, 16);
            if (off >= seen.size() || seen[off]) ++swiz_bad;
            else seen[off] = 1;
        }
    }
    std::printf("[128x4 UE8M0 swizzle bijection] collisions=%zu %s\n", swiz_bad, swiz_bad == 0 ? "PASS" : "FAIL");
    return swiz_bad == 0 ? 0 : 1;
}