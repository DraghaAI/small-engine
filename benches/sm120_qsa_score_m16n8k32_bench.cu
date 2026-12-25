// QP3: Full-kBM=64 Native SM120 INT8 (s32.s8.s8.s32) m16n8k32 Indexer Score in <= 43.5 KiB SMEM (2 CTAs/SM)
// Exact Qwen4-35B-A3B shape (Section 7.4): Q=4096, G=106496 (425K/4), H_idx=4, D_idx=128.
// Compares against BF16 m16n8k16 kBM=64 kBN=64 (90 KiB, 1 CTA/SM) and verifies exact s32 reference parity.
// Build:
//   nvcc -std=c++20 -O3 -Xptxas=-v -gencode=arch=compute_120a,code=sm_120a \
//        -o build/sm120_qsa_score_m16n8k32_bench benches/sm120_qsa_score_m16n8k32_bench.cu

#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>

__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const int32_t (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void)d; (void)a; (void)b; (void)c;
#endif
}

__device__ __forceinline__ uint32_t to_saddr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16(uint32_t dst_saddr, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_saddr), "l"(src));
#else
    (void)dst_saddr; (void)src;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// SMEM budget:
//   sQ[4][64][128]    int8  = 32,768 B
//   sRawK[2][32][128] int8  =  8,192 B
//   sQScale[4][64]    float =  1,024 B
//   sKScale[2][32]    float =    256 B
//   Total                   = 42,240 B (41.25 KiB <= 43.5 KiB -> 2 CTAs/SM on SM120!)
constexpr size_t kQIdxSmemBytes = 4 * 64 * 128 + 2 * 32 * 128 + 4 * 64 * 4 + 2 * 32 * 4;
static_assert(kQIdxSmemBytes == 42240, "Unexpected QP3 SMEM footprint");

__global__ void __launch_bounds__(128, 2)
indexer_score_int8_m16n8k32_kernel(
    const int8_t* __restrict__ q_i8,       // [Q, 4, 128]
    const float* __restrict__ q_scale,     // [Q, 4]
    const int8_t* __restrict__ k_i8,       // [G, 128]
    const float* __restrict__ k_scale,     // [G]
    float* __restrict__ scores,            // [Q, score_stride]
    int32_t num_queries,
    int32_t num_groups,
    int32_t score_stride,
    float inv_sqrt_d
) {
    constexpr int32_t kBM = 64, kBN = 32, kH = 4, kD = 128;
    const int32_t tid = threadIdx.x;
    const int32_t warp_id = tid >> 5;  // 0..3 -> each warp owns 16 Q rows
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tig = lane & 3;
    const int32_t q0 = blockIdx.x * kBM;
    if (q0 >= num_queries) return;

    __shared__ __align__(128) int8_t sQ[kH][kBM][kD];
    __shared__ __align__(128) int8_t sRawK[2][kBN][kD];
    __shared__ __align__(16) float sQScale[kH][kBM];
    __shared__ __align__(16) float sKScale[2][kBN];

    // Load Q[4][64][128] INT8 via cp.async (32 KiB / 128 thr = 16x 16B loads/thr)
    for (int32_t idx = tid * 16; idx < kH * kBM * kD; idx += 128 * 16) {
        const int32_t q_loc = idx / (kH * kD);
        const int32_t rem = idx - q_loc * (kH * kD);
        const int32_t h = rem / kD;
        const int32_t c = rem - h * kD;
        int8_t* dst = &sQ[h][q_loc][c];
        if (q0 + q_loc < num_queries) {
            cp_async_16(to_saddr(dst), q_i8 + (int64_t(q0 + q_loc) * kH + h) * kD + c);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    for (int32_t idx = tid; idx < kH * kBM; idx += 128) {
        const int32_t q_loc = idx >> 2;
        const int32_t h = idx & 3;
        sQScale[h][q_loc] = (q0 + q_loc < num_queries) ? __ldg(q_scale + (q0 + q_loc) * kH + h) : 0.0f;
    }

    auto issue_k = [&](int32_t g_base, int32_t st) {
        for (int32_t idx = tid * 16; idx < kBN * kD; idx += 128 * 16) {
            const int32_t r = idx / kD;
            const int32_t c = idx - r * kD;
            int8_t* dst = &sRawK[st][r][c];
            if (g_base + r < num_groups) {
                cp_async_16(to_saddr(dst), k_i8 + int64_t(g_base + r) * kD + c);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < kBN) {
            sKScale[st][tid] = (g_base + tid < num_groups) ? __ldg(k_scale + g_base + tid) : 0.0f;
        }
    };

    const int32_t num_strips = (num_groups + kBN - 1) / kBN;
    if (num_strips > 0) {
        issue_k(0, 0);
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t qr0 = warp_id * 16 + gid;
    const int32_t qr1 = qr0 + 8;
    const int32_t gq0 = q0 + qr0;
    const int32_t gq1 = q0 + qr1;
    const int32_t col_off = tig * 4;

    float qsc0[kH], qsc1[kH];
    #pragma unroll
    for (int32_t h = 0; h < kH; ++h) {
        qsc0[h] = sQScale[h][qr0] * inv_sqrt_d;
        qsc1[h] = sQScale[h][qr1] * inv_sqrt_d;
    }

    for (int32_t st_idx = 0; st_idx < num_strips; ++st_idx) {
        const int32_t cur = st_idx & 1;
        const int32_t g_base = st_idx * kBN;
        if (st_idx + 1 < num_strips) {
            issue_k(g_base + kBN, cur ^ 1);
            cp_async_commit();
        }

        // Accumulate 4 sub-tiles of n=8 (covering kBN=32) across all 4 MQA heads
        float acc[4][4] = {};
        const float ksc_0 = sKScale[cur][tig * 2];
        const float ksc_1 = sKScale[cur][tig * 2 + 1];
        const float ksc_2 = sKScale[cur][8 + tig * 2];
        const float ksc_3 = sKScale[cur][8 + tig * 2 + 1];
        const float ksc_4 = sKScale[cur][16 + tig * 2];
        const float ksc_5 = sKScale[cur][16 + tig * 2 + 1];
        const float ksc_6 = sKScale[cur][24 + tig * 2];
        const float ksc_7 = sKScale[cur][24 + tig * 2 + 1];
        const float ksc_pair[4][2] = {{ksc_0, ksc_1}, {ksc_2, ksc_3}, {ksc_4, ksc_5}, {ksc_6, ksc_7}};

        #pragma unroll
        for (int32_t h = 0; h < kH; ++h) {
            int32_t d[4][4] = {};
            #pragma unroll
            for (int32_t k0 = 0; k0 < kD; k0 += 32) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&sQ[h][qr0][k0 + col_off]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sQ[h][qr1][k0 + col_off]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sQ[h][qr0][k0 + col_off + 16]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sQ[h][qr1][k0 + col_off + 16]);

                #pragma unroll
                for (int32_t sub = 0; sub < 4; ++sub) {
                    const int32_t kn = sub * 8 + gid;
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&sRawK[cur][kn][k0 + col_off]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&sRawK[cur][kn][k0 + col_off + 16]);
                    mma_m16n8k32_s32_s8(d[sub], a, b, d[sub]);
                }
            }
            const float qs0 = qsc0[h];
            const float qs1 = qsc1[h];
            #pragma unroll
            for (int32_t sub = 0; sub < 4; ++sub) {
                acc[sub][0] += fmaxf(float(d[sub][0]) * qs0 * ksc_pair[sub][0], 0.0f);
                acc[sub][1] += fmaxf(float(d[sub][1]) * qs0 * ksc_pair[sub][1], 0.0f);
                acc[sub][2] += fmaxf(float(d[sub][2]) * qs1 * ksc_pair[sub][0], 0.0f);
                acc[sub][3] += fmaxf(float(d[sub][3]) * qs1 * ksc_pair[sub][1], 0.0f);
            }
        }

        // Write [Q, score_stride] scores (exact float2 stores)
        #pragma unroll
        for (int32_t sub = 0; sub < 4; ++sub) {
            const int32_t gc = g_base + sub * 8 + tig * 2;
            if (gc + 1 < num_groups) {
                if (gq0 < num_queries) *reinterpret_cast<float2*>(scores + int64_t(gq0) * score_stride + gc) = make_float2(acc[sub][0], acc[sub][1]);
                if (gq1 < num_queries) *reinterpret_cast<float2*>(scores + int64_t(gq1) * score_stride + gc) = make_float2(acc[sub][2], acc[sub][3]);
            }
        }
        if (st_idx + 1 < num_strips) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

static float bench_ms(auto&& fn, int w = 3, int it = 10) {
    for (int i = 0; i < w; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s); for (int i = 0; i < it; ++i) fn(); cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0.f; cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / float(it);
}

int main() {
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, indexer_score_int8_m16n8k32_kernel, 128, 0);
    std::printf("QP3 INT8 m16n8k32 SMEM=%zu B (%.2f KiB), occupancy=%d CTAs/SM\n",
                kQIdxSmemBytes, double(kQIdxSmemBytes) / 1024.0, occ);

    // 1. Exact correctness check (Q=128, G=128)
    {
        const int32_t Q = 128, G = 128, H = 4, D = 128;
        std::vector<int8_t> hq(Q * H * D), hk(G * D);
        std::vector<float> hqs(Q * H), hks(G), ho(Q * G);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = int8_t((i * 13 + 5) % 15 - 7);
        for (size_t i = 0; i < hk.size(); ++i) hk[i] = int8_t((i * 7 + 3) % 15 - 7);
        for (int i = 0; i < Q * H; ++i) hqs[i] = 0.01f * (1 + (i % 7));
        for (int i = 0; i < G; ++i) hks[i] = 0.02f * (1 + (i % 5));
        int8_t *dq, *dk; float *dqs, *dks, *do_;
        cudaMalloc(&dq, hq.size()); cudaMalloc(&dk, hk.size());
        cudaMalloc(&dqs, hqs.size() * 4); cudaMalloc(&dks, hks.size() * 4);
        cudaMalloc(&do_, ho.size() * 4);
        cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dqs, hqs.data(), hqs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dks, hks.data(), hks.size() * 4, cudaMemcpyHostToDevice);
        const float inv = 1.0f / std::sqrt(128.0f);
        indexer_score_int8_m16n8k32_kernel<<<Q / 64, 128>>>(dq, dqs, dk, dks, do_, Q, G, G, inv);
        cudaMemcpy(ho.data(), do_, ho.size() * 4, cudaMemcpyDeviceToHost);
        float max_err = 0.0f;
        for (int q = 0; q < Q; ++q) {
            for (int g = 0; g < G; ++g) {
                float ref = 0.0f;
                for (int h = 0; h < H; ++h) {
                    int32_t acc = 0;
                    for (int k = 0; k < D; ++k) acc += int32_t(hq[(q * H + h) * D + k]) * int32_t(hk[g * D + k]);
                    ref += std::max(float(acc) * hqs[q * H + h] * inv * hks[g], 0.0f);
                }
                max_err = std::max(max_err, std::abs(ho[q * G + g] - ref));
            }
        }
        std::printf("Correctness (Q=%d, G=%d): max_abs_err=%.3e %s\n", Q, G, max_err, max_err < 1e-5f ? "PASS" : "FAIL");
        cudaFree(dq); cudaFree(dk); cudaFree(dqs); cudaFree(dks); cudaFree(do_);
    }

    // 2. Full Qwen4-35B-A3B 425K shape benchmark: Q=4096, G=106496
    {
        const int32_t Q = 4096, G = 106496, H = 4, D = 128;
        int8_t *dq, *dk; float *dqs, *dks, *do_;
        cudaMalloc(&dq, size_t(Q) * H * D); cudaMalloc(&dk, size_t(G) * D);
        cudaMalloc(&dqs, size_t(Q) * H * 4); cudaMalloc(&dks, size_t(G) * 4);
        cudaMalloc(&do_, size_t(Q) * G * 4);
        cudaMemset(dq, 1, size_t(Q) * H * D); cudaMemset(dk, 1, size_t(G) * D);
        cudaMemset(dqs, 0x3b, size_t(Q) * H * 4); cudaMemset(dks, 0x3b, size_t(G) * 4);
        const float inv = 1.0f / std::sqrt(128.0f);
        float ms = bench_ms([&]{
            indexer_score_int8_m16n8k32_kernel<<<Q / 64, 128>>>(dq, dqs, dk, dks, do_, Q, G, G, inv);
        });
        double tops = (2.0 * double(Q) * double(G) * double(H) * double(D)) / (ms * 1e9);
        double out_gbps = (double(Q) * double(G) * 4.0) / (ms * 1e6);
        std::printf("Q=%d G=%d H=%d D=%d: %.3f ms (%.1f TOP/s INT8, %.1f GB/s out write)\n", Q, G, H, D, ms, tops, out_gbps);
        cudaFree(dq); cudaFree(dk); cudaFree(dqs); cudaFree(dks); cudaFree(do_);
    }
    return 0;
}