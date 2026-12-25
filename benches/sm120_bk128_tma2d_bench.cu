// P4c v2: Real 2D CUtensorMap (CU_TENSOR_MAP_SWIZZLE_128B) TMA + 2 CTAs/SM check on SM120a.
// Compares proper 2D hardware TMA (1 cp.async.bulk.tensor.2d per matrix instead of 128 1D copies)
// against bk128<3> (406.7 TFLOP/s) on exact Qwen4-35B-A3B MoE prefill shape (FC1: N=512x2, K=2048).
// Build:
//   nvcc -std=c++20 -O3 --expt-relaxed-constexpr -gencode=arch=compute_120a,code=sm_120a \
//        -I csrc/cuda_shims -lcuda -o build/sm120_bk128_tma2d_bench benches/sm120_bk128_tma2d_bench.cu

#include "qwen_moe_fp8_bk128.cuh"
#include "qwen_sm120_tma.cuh"
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <vector>

__device__ __forceinline__ void cp_async_bulk_tensor_2d_cta(
    uint32_t dst_saddr,
    const CUtensorMap* tmap,
    int32_t coord0,
    int32_t coord1,
    uint32_t bar_saddr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst_saddr), "l"(tmap), "r"(coord0), "r"(coord1), "r"(bar_saddr)
        : "memory");
#else
    (void)dst_saddr; (void)tmap; (void)coord0; (void)coord1; (void)bar_saddr;
#endif
}

// Measures pure 2D TMA+SWIZZLE_128B feed + m16n8k32 e4m3 MMA pipe at 2 CTAs/SM (256 threads, 2 stages).
// Note: weights use a single 3D-stacked [E * 2N, K] 2D tensormap (zero tensormap.replace overhead!).
__global__ void __launch_bounds__(256, 2)
moe_fc1_tma2d_swiz128_kernel(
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
    constexpr int32_t kBM = 64, kBN = 32, kBK = 128, kStages = 2;
    constexpr uint32_t kStageA = kBM * kBK;      // 8192 B
    constexpr uint32_t kStageSfa = kBM * 4;      // 256 B
    constexpr uint32_t kStageB = kBN * kBK;      // 4096 B
    constexpr uint32_t kOffA = 0u;
    constexpr uint32_t kOffSfa = kOffA + kStages * kStageA;
    constexpr uint32_t kOffB0 = kOffSfa + kStages * kStageSfa;
    constexpr uint32_t kOffB1 = kOffB0 + kStages * kStageB;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t bar_full[2];
    const uint32_t smem_base = qwen::sm120::to_cta_saddr(smem_raw);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp >> 2;
    const int32_t warp_n = warp & 3;
    const int32_t m_warp = warp_m * 32;
    const int32_t n_warp = warp_n * 8;
    const int32_t gid = lane >> 2;
    const int32_t tig = lane & 3;
    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const int32_t a_row_local = ((mat_id & 1) << 3) + row_in_mat;
    const int32_t a_kc = mat_id >> 1;
    const int32_t b_kc = mat_id & 1;

    if (tid == 0) {
        qwen::sm120::mbarrier_init_cta(qwen::sm120::to_cta_saddr(&bar_full[0]), 1u);
        qwen::sm120::mbarrier_init_cta(qwen::sm120::to_cta_saddr(&bar_full[1]), 1u);
    }
    qwen::sm120::fence_proxy_async_cta();
    __syncthreads();

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_tiles = N / kBN;
    const int32_t total_work = num_m_tiles * n_tiles;
    const int32_t num_k_stages = K >> 7;
    const int32_t w_exp_rows = 2 * N;

    uint32_t p0 = 0u, p1 = 0u;
    constexpr int32_t kSwizzleM = 4;

    auto issue_stage = [&](int32_t slot, int32_t m_start, int32_t exp_id, int32_t n_base, int32_t k_stage) {
        if (tid == 0) {
            const uint32_t fbar = qwen::sm120::to_cta_saddr(slot ? &bar_full[1] : &bar_full[0]);
            qwen::sm120::mbarrier_expect_tx_cta(fbar, kStageA + 2u * kStageB);
            const int32_t kc = k_stage * kBK;
            const int32_t w_row0 = exp_id * w_exp_rows + n_base;
            cp_async_bulk_tensor_2d_cta(smem_base + kOffA + slot * kStageA, &tmap_a, kc, m_start, fbar);
            cp_async_bulk_tensor_2d_cta(smem_base + kOffB0 + slot * kStageB, &tmap_w, kc, w_row0, fbar);
            cp_async_bulk_tensor_2d_cta(smem_base + kOffB1 + slot * kStageB, &tmap_w, kc, w_row0 + N, fbar);
        }
        if (tid < kBM) {
            const float sf = __ldg(sfa_grouped + static_cast<size_t>(m_start + tid) * num_k_stages + k_stage);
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
        const float* sfb1_row = sf_exp + static_cast<size_t>((N + n_base) >> 7) * num_k_stages;

        float acc0[2][1][4] = {};
        float acc1[2][1][4] = {};

        issue_stage(0, tile.m_start, tile.expert, n_base, 0);
        for (int32_t ks = 0; ks < num_k_stages; ++ks) {
            const int32_t cur = ks & 1;
            const int32_t nxt = cur ^ 1;
            if (ks + 1 < num_k_stages) {
                issue_stage(nxt, tile.m_start, tile.expert, n_base, ks + 1);
            }
            const uint32_t fbar = qwen::sm120::to_cta_saddr(cur ? &bar_full[1] : &bar_full[0]);
            uint32_t& fp = cur ? p1 : p0;
            qwen::sm120::mbarrier_wait_parity_cta(fbar, fp);
            fp ^= 1u;
            __syncthreads();

            const uint32_t a_saddr = smem_base + kOffA + cur * kStageA;
            const uint32_t sfa_saddr = smem_base + kOffSfa + cur * kStageSfa;
            const uint32_t b0_saddr = smem_base + kOffB0 + cur * kStageB;
            const uint32_t b1_saddr = smem_base + kOffB1 + cur * kStageB;

            float blk0[2][1][4] = {};
            float blk1[2][1][4] = {};
            // CU_TENSOR_MAP_SWIZZLE_128B matches swiz128_off(row, chunk16) = row*128 + ((chunk16^(row&7))<<4)!
            #pragma unroll
            for (int k_step = 0; k_step < 4; ++k_step) {
                uint32_t a[2][4];
                #pragma unroll
                for (int ma = 0; ma < 2; ++ma) {
                    const int32_t r = m_warp + ma * 16 + a_row_local;
                    const int32_t c16 = (k_step << 1) + a_kc;
                    qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(a[ma], a_saddr + qwen::moe::bk128::swiz128_off(r, c16));
                }
                const uint32_t b_base = (mat_id < 2) ? b0_saddr : b1_saddr;
                const int32_t br = n_warp + row_in_mat;
                const int32_t bc16 = (k_step << 1) + b_kc;
                uint32_t b01[4];
                qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(b01, b_base + qwen::moe::bk128::swiz128_off(br, bc16));
                const uint32_t b0_f[2] = {b01[0], b01[1]};
                const uint32_t b1_f[2] = {b01[2], b01[3]};
                #pragma unroll
                for (int ma = 0; ma < 2; ++ma) {
                    qwen::moe_ptx::mma_m16n8k32_e4m3(blk0[ma][0], a[ma], b0_f, blk0[ma][0]);
                    qwen::moe_ptx::mma_m16n8k32_e4m3(blk1[ma][0], a[ma], b1_f, blk1[ma][0]);
                }
            }
            const float sfb0 = __ldg(sfb0_row + ks);
            const float sfb1 = __ldg(sfb1_row + ks);
            qwen::moe::bk128::promote_stage_bk128<32, true>(sfa_saddr, sfb0, sfb1, m_warp, blk0, blk1, acc0, acc1);
            __syncthreads();
        }

        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            const int32_t r0 = m_warp + ma * 16 + gid;
            const int32_t r1 = r0 + 8;
            const int32_t c0 = n_base + n_warp + tig * 2;
            if (r0 < tile.m_count) {
                *reinterpret_cast<float2*>(out_f32 + static_cast<size_t>(tile.m_start + r0) * N + c0) =
                    make_float2(qwen::silu(acc0[ma][0][0]) * acc1[ma][0][0],
                                qwen::silu(acc0[ma][0][1]) * acc1[ma][0][1]);
            }
            if (r1 < tile.m_count) {
                *reinterpret_cast<float2*>(out_f32 + static_cast<size_t>(tile.m_start + r1) * N + c0) =
                    make_float2(qwen::silu(acc0[ma][0][2]) * acc1[ma][0][2],
                                qwen::silu(acc0[ma][0][3]) * acc1[ma][0][3]);
            }
        }
    }
#else
    (void)tmap_a; (void)tmap_w; (void)sfa_grouped; (void)sfw_all; (void)work_tiles; (void)d_num_tiles; (void)out_f32; (void)N; (void)K;
#endif
}

static bool make_tmap_2d(CUtensorMap* out, void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t box_cols) {
    uint64_t dims[2] = {cols, rows};
    uint64_t strides[1] = {cols};
    uint32_t box[2] = {box_cols, box_rows};
    uint32_t elem_stride[2] = {1, 1};
    CUresult r = cuTensorMapEncodeTiled(
        out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, dims, strides, box, elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        const char* s = nullptr; cuGetErrorString(r, &s);
        std::fprintf(stderr, "cuTensorMapEncodeTiled failed: %s\n", s ? s : "?");
        return false;
    }
    return true;
}

static float bench_ms(auto&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms = 0.0f; cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / float(iters);
}

int main() {
    cuInit(0);
    constexpr int32_t kNumExperts = 256, kTilesPerExp = 4, kNumTiles = 1024, kTotalRows = 65536;
    constexpr int32_t K = 2048, N = 512, kb = K / 128, w_rows = 2 * N;

    std::vector<qwen::moe::QwenMoeWorkTile> h_tiles(kNumTiles);
    for (int e = 0; e < kNumExperts; ++e)
        for (int t = 0; t < kTilesPerExp; ++t)
            h_tiles[e * kTilesPerExp + t] = {e, (e * kTilesPerExp + t) * 64, 64, 0};

    uint8_t *d_a, *d_w; float *d_sfa, *d_sfw, *d_out_ref, *d_out_tma;
    qwen::moe::QwenMoeWorkTile* d_tiles; int32_t* d_nt;
    cudaMalloc(&d_a, size_t(kTotalRows) * K);
    cudaMalloc(&d_w, size_t(kNumExperts) * w_rows * K);
    cudaMalloc(&d_sfa, size_t(kTotalRows) * kb * sizeof(float));
    cudaMalloc(&d_sfw, size_t(kNumExperts) * (w_rows / 128) * kb * sizeof(float));
    cudaMalloc(&d_out_ref, size_t(kTotalRows) * N * sizeof(float));
    cudaMalloc(&d_out_tma, size_t(kTotalRows) * N * sizeof(float));
    cudaMalloc(&d_tiles, h_tiles.size() * sizeof(qwen::moe::QwenMoeWorkTile));
    cudaMalloc(&d_nt, sizeof(int32_t));
    cudaMemset(d_a, 0x38, size_t(kTotalRows) * K);
    cudaMemset(d_w, 0x38, size_t(kNumExperts) * w_rows * K);
    cudaMemset(d_sfa, 0x3f, size_t(kTotalRows) * kb * sizeof(float));
    cudaMemset(d_sfw, 0x3f, size_t(kNumExperts) * (w_rows / 128) * kb * sizeof(float));
    cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(qwen::moe::QwenMoeWorkTile), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nt, &kNumTiles, sizeof(int32_t), cudaMemcpyHostToDevice);

    CUtensorMap tmap_a{}, tmap_w{};
    if (!make_tmap_2d(&tmap_a, d_a, kTotalRows, K, 64, 128) ||
        !make_tmap_2d(&tmap_w, d_w, uint64_t(kNumExperts) * w_rows, K, 32, 128)) {
        return 1;
    }

    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    const int grid = prop.multiProcessorCount * 2;
    qwen::moe::ContiguousFp8Weights wv{d_w, d_sfw, int64_t(w_rows) * K, int64_t(w_rows / 128) * kb};
    constexpr size_t tma_smem = 2 * (64 * 128 + 64 * 4 + 2 * 32 * 128);
    const double flops = 2.0 * double(kTotalRows) * double(w_rows) * double(K);

    float ms_ref = bench_ms([&] {
        qwen::moe::bk128::launch_fc1<3>(d_a, d_sfa, d_tiles, d_nt, wv, d_out_ref, N, K, nullptr, true, 0);
    });
    float ms_tma2d = bench_ms([&] {
        moe_fc1_tma2d_swiz128_kernel<<<grid, 256, tma_smem>>>(
            tmap_a, tmap_w, d_sfa, d_sfw, d_tiles, d_nt, d_out_tma, N, K);
    });
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { std::fprintf(stderr, "TMA2D error: %s\n", cudaGetErrorString(err)); return 1; }

    std::vector<float> h_ref(64 * N), h_tma(64 * N);
    cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_tma.data(), d_out_tma, h_tma.size() * 4, cudaMemcpyDeviceToHost);
    int diffs = 0;
    for (size_t i = 0; i < h_ref.size(); ++i) if (h_ref[i] != h_tma[i]) ++diffs;

    std::printf("[P4c TMA2D SWIZZLE_128B 2-CTA/SM] FC1 (%d rows, N=%dx2, K=%d):\n", kTotalRows, N, K);
    std::printf("  P4a bk128<3> (cp.async) : %6.3f ms (%6.1f TFLOP/s)\n", ms_ref, flops / (ms_ref * 1e9));
    std::printf("  P4c tma2d_swiz128<2>    : %6.3f ms (%6.1f TFLOP/s) [diffs=%d]\n", ms_tma2d, flops / (ms_tma2d * 1e9), diffs);
    return (diffs == 0) ? 0 : 1;
}