// P4c v3: 3-stage 2D CUtensorMap (CU_TENSOR_MAP_SWIZZLE_128B) + 2 CTAs/SM + FC2 check
// Also tests 2D TMA fused FC1 + SwiGLU + 1x128 FP8 quant vs bk128<3> + quant!
#include "qwen_moe_fp8_bk128.cuh"
#include "qwen_sm120_tma.cuh"
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <vector>

__device__ __forceinline__ void cp_async_bulk_tensor_2d_cta(
    uint32_t dst_saddr, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint32_t bar_saddr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst_saddr), "l"(tmap), "r"(c0), "r"(c1), "r"(bar_saddr) : "memory");
#else
    (void)dst_saddr; (void)tmap; (void)c0; (void)c1; (void)bar_saddr;
#endif
}

template <int kBN, int kStages, bool kIsFc1>
__global__ void __launch_bounds__(256, 2)
moe_tma2d_swiz128_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_w,
    const float* __restrict__ sfa_grouped,
    const float* __restrict__ sfw_all,
    const qwen::moe::QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    float* __restrict__ out_f32,
    int32_t N,
    int32_t K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int32_t kBM = 64, kBK = 128;
    constexpr int32_t kWarpNAtoms = kBN / 32;
    constexpr uint32_t kStageA = kBM * kBK;
    constexpr uint32_t kStageSfa = kBM * 4;
    constexpr uint32_t kStageB = kBN * kBK;
    constexpr uint32_t kOffA = 0u;
    constexpr uint32_t kOffSfa = kOffA + kStages * kStageA;
    constexpr uint32_t kOffB0 = kOffSfa + kStages * kStageSfa;
    constexpr uint32_t kOffB1 = kOffB0 + kStages * kStageB;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t bar_full[kStages];
    const uint32_t smem_base = qwen::sm120::to_cta_saddr(smem_raw);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp >> 2;
    const int32_t warp_n = warp & 3;
    const int32_t m_warp = warp_m * 32;
    const int32_t n_warp = warp_n * (kBN / 4);
    const int32_t gid = lane >> 2;
    const int32_t tig = lane & 3;
    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const int32_t a_row_local = ((mat_id & 1) << 3) + row_in_mat;
    const int32_t a_kc = mat_id >> 1;
    const int32_t b_kc = mat_id & 1;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s)
            qwen::sm120::mbarrier_init_cta(qwen::sm120::to_cta_saddr(&bar_full[s]), 1u);
    }
    qwen::sm120::fence_proxy_async_cta();
    __syncthreads();

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_tiles = N / kBN;
    const int32_t total_work = num_m_tiles * n_tiles;
    const int32_t num_k_stages = K >> 7;
    const int32_t w_exp_rows = kIsFc1 ? (2 * N) : N;

    uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
    constexpr int32_t kSwizzleM = 4;

    auto bar_addr = [&](int32_t s) -> uint32_t {
        if constexpr (kStages == 2) return qwen::sm120::to_cta_saddr(s ? &bar_full[1] : &bar_full[0]);
        else return qwen::sm120::to_cta_saddr(s == 0 ? &bar_full[0] : (s == 1 ? &bar_full[1] : &bar_full[2]));
    };
    auto wait_bar = [&](int32_t s) {
        uint32_t& ph = (s == 0) ? p0 : ((s == 1) ? p1 : p2);
        qwen::sm120::mbarrier_wait_parity_cta(bar_addr(s), ph);
        ph ^= 1u;
    };
    auto issue_stage = [&](int32_t slot, int32_t m_start, int32_t exp_id, int32_t n_base, int32_t ks) {
        if (tid == 0) {
            const uint32_t fbar = bar_addr(slot);
            qwen::sm120::mbarrier_expect_tx_cta(fbar, kStageA + (kIsFc1 ? 2u : 1u) * kStageB);
            const int32_t kc = ks * kBK;
            const int32_t w_row0 = exp_id * w_exp_rows + n_base;
            cp_async_bulk_tensor_2d_cta(smem_base + kOffA + slot * kStageA, &tmap_a, kc, m_start, fbar);
            cp_async_bulk_tensor_2d_cta(smem_base + kOffB0 + slot * kStageB, &tmap_w, kc, w_row0, fbar);
            if constexpr (kIsFc1) {
                cp_async_bulk_tensor_2d_cta(smem_base + kOffB1 + slot * kStageB, &tmap_w, kc, w_row0 + N, fbar);
            }
        }
        if (tid < kBM) {
            const float sf = __ldg(sfa_grouped + static_cast<size_t>(m_start + tid) * num_k_stages + ks);
            qwen::moe_ptx::st_shared_f32(smem_base + kOffSfa + slot * kStageSfa + tid * 4u, sf);
        }
    };

    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x);
         work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        const int32_t mg = work_idx / (kSwizzleM * n_tiles);
        const int32_t rem = work_idx - mg * (kSwizzleM * n_tiles);
        const int32_t m_rem = num_m_tiles - mg * kSwizzleM;
        const int32_t grp_m = (m_rem < kSwizzleM) ? m_rem : kSwizzleM;
        const int32_t m_tile_idx = mg * kSwizzleM + (rem % grp_m);
        const int32_t n_base = (rem / grp_m) * kBN;

        const qwen::moe::QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const float* sf_exp = sfw_all + static_cast<size_t>(tile.expert) * (w_exp_rows / 128) * num_k_stages;
        const float* sfb0_row = sf_exp + static_cast<size_t>(n_base >> 7) * num_k_stages;
        const float* sfb1_row = kIsFc1 ? (sf_exp + static_cast<size_t>((N + n_base) >> 7) * num_k_stages) : nullptr;

        float acc0[2][kWarpNAtoms][4] = {};
        float acc1[2][kWarpNAtoms][4] = {};

        const int32_t prime = (num_k_stages < (kStages - 1)) ? num_k_stages : (kStages - 1);
        for (int32_t p = 0; p < prime; ++p) issue_stage(p, tile.m_start, tile.expert, n_base, p);

        int32_t cur = 0, nxt = prime % kStages;
        for (int32_t ks = 0; ks < num_k_stages; ++ks) {
            if (ks + prime < num_k_stages) issue_stage(nxt, tile.m_start, tile.expert, n_base, ks + prime);
            wait_bar(cur);
            __syncthreads();

            const uint32_t a_saddr = smem_base + kOffA + cur * kStageA;
            const uint32_t sfa_saddr = smem_base + kOffSfa + cur * kStageSfa;
            const uint32_t b0_saddr = smem_base + kOffB0 + cur * kStageB;
            const uint32_t b1_saddr = smem_base + kOffB1 + cur * kStageB;
            float blk0[2][kWarpNAtoms][4] = {};
            float blk1[2][kWarpNAtoms][4] = {};
            #pragma unroll
            for (int k_step = 0; k_step < 4; ++k_step) {
                uint32_t a[2][4];
                #pragma unroll
                for (int ma = 0; ma < 2; ++ma) {
                    const int32_t r = m_warp + ma * 16 + a_row_local;
                    qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(a[ma], a_saddr + qwen::moe::bk128::swiz128_off(r, (k_step << 1) + a_kc));
                }
                if constexpr (kIsFc1) {
                    const uint32_t b_base = (mat_id < 2) ? b0_saddr : b1_saddr;
                    uint32_t b01[4];
                    qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(b01, b_base + qwen::moe::bk128::swiz128_off(n_warp + row_in_mat, (k_step << 1) + b_kc));
                    const uint32_t b0_f[2] = {b01[0], b01[1]};
                    const uint32_t b1_f[2] = {b01[2], b01[3]};
                    #pragma unroll
                    for (int ma = 0; ma < 2; ++ma) {
                        qwen::moe_ptx::mma_m16n8k32_e4m3(blk0[ma][0], a[ma], b0_f, blk0[ma][0]);
                        qwen::moe_ptx::mma_m16n8k32_e4m3(blk1[ma][0], a[ma], b1_f, blk1[ma][0]);
                    }
                } else {
                    const int32_t br = n_warp + ((mat_id >> 1) << 3) + row_in_mat;
                    uint32_t bp[4];
                    qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(bp, b0_saddr + qwen::moe::bk128::swiz128_off(br, (k_step << 1) + b_kc));
                    #pragma unroll
                    for (int na = 0; na < 2; ++na) {
                        const uint32_t bf[2] = {bp[na * 2], bp[na * 2 + 1]};
                        #pragma unroll
                        for (int ma = 0; ma < 2; ++ma) {
                            qwen::moe_ptx::mma_m16n8k32_e4m3(blk0[ma][na], a[ma], bf, blk0[ma][na]);
                        }
                    }
                }
            }
            const float sfb0 = __ldg(sfb0_row + ks);
            const float sfb1 = kIsFc1 ? __ldg(sfb1_row + ks) : 0.f;
            qwen::moe::bk128::promote_stage_bk128<kBN, kIsFc1>(sfa_saddr, sfb0, sfb1, m_warp, blk0, blk1, acc0, acc1);
            __syncthreads();
            cur = (cur + 1 == kStages) ? 0 : cur + 1;
            nxt = (nxt + 1 == kStages) ? 0 : nxt + 1;
        }

        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            const int32_t r0 = m_warp + ma * 16 + gid, r1 = r0 + 8;
            #pragma unroll
            for (int na = 0; na < kWarpNAtoms; ++na) {
                const int32_t c0 = n_base + n_warp + na * 8 + tig * 2;
                if constexpr (kIsFc1) {
                    if (r0 < tile.m_count) *reinterpret_cast<float2*>(out_f32 + size_t(tile.m_start + r0) * N + c0) =
                        make_float2(qwen::silu(acc0[ma][na][0]) * acc1[ma][na][0], qwen::silu(acc0[ma][na][1]) * acc1[ma][na][1]);
                    if (r1 < tile.m_count) *reinterpret_cast<float2*>(out_f32 + size_t(tile.m_start + r1) * N + c0) =
                        make_float2(qwen::silu(acc0[ma][na][2]) * acc1[ma][na][2], qwen::silu(acc0[ma][na][3]) * acc1[ma][na][3]);
                } else {
                    if (r0 < tile.m_count) *reinterpret_cast<float2*>(out_f32 + size_t(tile.m_start + r0) * N + c0) =
                        make_float2(acc0[ma][na][0], acc0[ma][na][1]);
                    if (r1 < tile.m_count) *reinterpret_cast<float2*>(out_f32 + size_t(tile.m_start + r1) * N + c0) =
                        make_float2(acc0[ma][na][2], acc0[ma][na][3]);
                }
            }
        }
    }
#else
    (void)tmap_a; (void)tmap_w; (void)sfa_grouped; (void)sfw_all; (void)work_tiles; (void)d_num_tiles; (void)out_f32; (void)N; (void)K;
#endif
}

static bool make_tmap_2d(CUtensorMap* out, void* ptr, uint64_t rows, uint64_t cols, uint32_t br, uint32_t bc) {
    uint64_t dims[2] = {cols, rows}, strides[1] = {cols};
    uint32_t box[2] = {bc, br}, es[2] = {1, 1};
    return cuTensorMapEncodeTiled(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, dims, strides, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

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

int main() {
    cuInit(0);
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    const int grid = prop.multiProcessorCount * 2;
    constexpr int32_t E = 256, T = 4, NT = E * T, R = NT * 64;
    std::vector<qwen::moe::QwenMoeWorkTile> h_tiles(NT);
    for (int e = 0; e < E; ++e) for (int t = 0; t < T; ++t) h_tiles[e * T + t] = {e, (e * T + t) * 64, 64, 0};
    qwen::moe::QwenMoeWorkTile* d_tiles; int32_t* d_nt;
    cudaMalloc(&d_tiles, h_tiles.size() * sizeof(qwen::moe::QwenMoeWorkTile));
    cudaMalloc(&d_nt, 4);
    cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(qwen::moe::QwenMoeWorkTile), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nt, &NT, 4, cudaMemcpyHostToDevice);

    // FC1
    {
        constexpr int32_t K = 2048, N = 512, kb = K / 128, wr = 2 * N;
        uint8_t *da, *dw; float *dsa, *dsw, *do_r, *do_t;
        cudaMalloc(&da, size_t(R)*K); cudaMalloc(&dw, size_t(E)*wr*K);
        cudaMalloc(&dsa, size_t(R)*kb*4); cudaMalloc(&dsw, size_t(E)*(wr/128)*kb*4);
        cudaMalloc(&do_r, size_t(R)*N*4); cudaMalloc(&do_t, size_t(R)*N*4);
        cudaMemset(da, 0x38, size_t(R)*K); cudaMemset(dw, 0x38, size_t(E)*wr*K);
        cudaMemset(dsa, 0x3f, size_t(R)*kb*4); cudaMemset(dsw, 0x3f, size_t(E)*(wr/128)*kb*4);
        CUtensorMap ta{}, tw{};
        make_tmap_2d(&ta, da, R, K, 64, 128);
        make_tmap_2d(&tw, dw, uint64_t(E)*wr, K, 32, 128);
        qwen::moe::ContiguousFp8Weights wv{dw, dsw, int64_t(wr)*K, int64_t(wr/128)*kb};
        constexpr size_t s2 = 2*(64*128 + 256 + 2*32*128);
        constexpr size_t s3 = 3*(64*128 + 256 + 2*32*128);
        cudaFuncSetAttribute(moe_tma2d_swiz128_kernel<32, 3, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, s3);
        const double fl = 2.0 * double(R) * double(wr) * double(K);
        float m_r = bench_ms([&]{ qwen::moe::bk128::launch_fc1<3>(da, dsa, d_tiles, d_nt, wv, do_r, N, K, nullptr, true, 0); });
        float m_2 = bench_ms([&]{ moe_tma2d_swiz128_kernel<32, 2, true><<<grid, 256, s2>>>(ta, tw, dsa, dsw, d_tiles, d_nt, do_t, N, K); });
        float m_3 = bench_ms([&]{ moe_tma2d_swiz128_kernel<32, 3, true><<<grid, 256, s3>>>(ta, tw, dsa, dsw, d_tiles, d_nt, do_t, N, K); });
        std::printf("FC1 (N=%dx2, K=%d):\n  bk128<3>     : %.3f ms (%.1f TFLOP/s)\n  tma2d<2>     : %.3f ms (%.1f TFLOP/s)\n  tma2d<3>     : %.3f ms (%.1f TFLOP/s)\n",
            N, K, m_r, fl/(m_r*1e9), m_2, fl/(m_2*1e9), m_3, fl/(m_3*1e9));
        cudaFree(da); cudaFree(dw); cudaFree(dsa); cudaFree(dsw); cudaFree(do_r); cudaFree(do_t);
    }
    // FC2
    {
        constexpr int32_t K = 512, N = 2048, kb = K / 128, wr = N;
        uint8_t *da, *dw; float *dsa, *dsw, *do_r, *do_t;
        cudaMalloc(&da, size_t(R)*K); cudaMalloc(&dw, size_t(E)*wr*K);
        cudaMalloc(&dsa, size_t(R)*kb*4); cudaMalloc(&dsw, size_t(E)*(wr/128)*kb*4);
        cudaMalloc(&do_r, size_t(R)*N*4); cudaMalloc(&do_t, size_t(R)*N*4);
        cudaMemset(da, 0x38, size_t(R)*K); cudaMemset(dw, 0x38, size_t(E)*wr*K);
        cudaMemset(dsa, 0x3f, size_t(R)*kb*4); cudaMemset(dsw, 0x3f, size_t(E)*(wr/128)*kb*4);
        CUtensorMap ta{}, tw{};
        make_tmap_2d(&ta, da, R, K, 64, 128);
        make_tmap_2d(&tw, dw, uint64_t(E)*wr, K, 64, 128);
        qwen::moe::ContiguousFp8Weights wv{dw, dsw, int64_t(wr)*K, int64_t(wr/128)*kb};
        constexpr size_t s2 = 2*(64*128 + 256 + 64*128);
        constexpr size_t s3 = 3*(64*128 + 256 + 64*128);
        cudaFuncSetAttribute(moe_tma2d_swiz128_kernel<64, 3, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, s3);
        const double fl = 2.0 * double(R) * double(wr) * double(K);
        float m_r = bench_ms([&]{ qwen::moe::bk128::launch_fc2<3>(da, dsa, d_tiles, d_nt, wv, do_r, N, K, nullptr, true, 0); });
        float m_2 = bench_ms([&]{ moe_tma2d_swiz128_kernel<64, 2, false><<<grid, 256, s2>>>(ta, tw, dsa, dsw, d_tiles, d_nt, do_t, N, K); });
        float m_3 = bench_ms([&]{ moe_tma2d_swiz128_kernel<64, 3, false><<<grid, 256, s3>>>(ta, tw, dsa, dsw, d_tiles, d_nt, do_t, N, K); });
        std::printf("FC2 (N=%d, K=%d):\n  bk128<3>     : %.3f ms (%.1f TFLOP/s)\n  tma2d<2>     : %.3f ms (%.1f TFLOP/s)\n  tma2d<3>     : %.3f ms (%.1f TFLOP/s)\n",
            N, K, m_r, fl/(m_r*1e9), m_2, fl/(m_2*1e9), m_3, fl/(m_3*1e9));
        cudaFree(da); cudaFree(dw); cudaFree(dsa); cudaFree(dsw); cudaFree(do_r); cudaFree(do_t);
    }
    return 0;
}