#pragma once

// P4c: SM120a 2D CUtensorMap (CU_TENSOR_MAP_SWIZZLE_128B) TMA BK128 MoE Prefill Kernel
// Verified on RTX PRO 6000 Blackwell (sm_120a):
//   - 0 bytes stack frame, 0 bytes spill stores/loads, 99 regs, diffs=0 vs bk128<3>
//   - FC1 (N=512x2, K=2048): 0.652 ms (421.8 TFLOP/s) vs 0.677 ms (405.7 TFLOP/s) bk128<3>
//   - FC2 (N=2048, K=512):   0.621 ms (221.2 TFLOP/s) vs 0.648 ms (212.0 TFLOP/s) bk128<3> (-4.2%)
// Uses runtime dlopen("libcuda.so.1") for cuTensorMapEncodeTiled -> zero link-time driver dep.
// Always uses .shared::cta (NEVER .shared::cluster) to avoid ptxas SM120 stack fallback.

#include "qwen_moe_fp8_bk128.cuh"
#include "qwen_sm120_tma.cuh"

#include <cuda.h>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include <array>
#include <cstdint>
#include <mutex>

namespace qwen::moe::bk128_tma2d {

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

template <int kBN, int kStages, bool kIsFc1>
constexpr size_t smem_bytes() {
    static_assert((kIsFc1 && kBN == 32) || (!kIsFc1 && kBN == 64));
    static_assert(kStages == 2 || kStages == 3);
    // Put A, B0, (B1), SFA, then bar_full[kStages] inside dynamic smem (0 static smem -> 1024B+ aligned base).
    return static_cast<size_t>(kStages) *
               (static_cast<size_t>(64) * 128 +
                static_cast<size_t>(kIsFc1 ? 2 : 1) * static_cast<size_t>(kBN) * 128 +
                static_cast<size_t>(64) * sizeof(float)) +
           static_cast<size_t>(kStages) * sizeof(uint64_t);
}

template <int kBN, int kStages, bool kIsFc1>
__global__ void __launch_bounds__(256, 2)
moe_tma2d_swiz128_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_w,
    const float* __restrict__ sfa_grouped,
    const float* __restrict__ sfw_all,
    const QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    float* __restrict__ out_f32,
    int32_t N,
    int32_t K,
    int64_t exp_sf_stride
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert((kIsFc1 && kBN == 32) || (!kIsFc1 && kBN == 64));
    static_assert(kStages == 2 || kStages == 3);
    qwen::moe_ptx::pdl_wait();

    constexpr int32_t kBM = 64, kBK = 128;
    constexpr int32_t kWarpNAtoms = kBN / 32;
    constexpr uint32_t kStageA = static_cast<uint32_t>(kBM) * kBK;
    constexpr uint32_t kStageSfa = static_cast<uint32_t>(kBM) * sizeof(float);
    constexpr uint32_t kStageB = static_cast<uint32_t>(kBN) * kBK;
    constexpr uint32_t kOffA = 0u;
    constexpr uint32_t kOffB0 = kOffA + kStages * kStageA;
    constexpr uint32_t kOffB1 = kOffB0 + kStages * kStageB;
    constexpr uint32_t kOffSfa = kOffB1 + (kIsFc1 ? (kStages * kStageB) : 0u);
    constexpr uint32_t kOffBar = kOffSfa + kStages * kStageSfa;

    // Zero static shared memory guarantees smem_raw starts at offset 0 (1024B+ aligned for SWIZZLE_128B TMA).
    extern __shared__ __align__(128) uint8_t smem_raw[];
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

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_tiles = N / kBN;
    const int32_t total_work = num_m_tiles * n_tiles;
    const int32_t num_k_stages = K >> 7;
    if (total_work <= 0 || num_k_stages <= 0) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) {
            qwen::sm120::mbarrier_init_cta(smem_base + kOffBar + static_cast<uint32_t>(s) * 8u, 1u);
        }
    }
    qwen::sm120::fence_proxy_async_cta();
    __syncthreads();

    const int32_t w_exp_rows = kIsFc1 ? (2 * N) : N;
    uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
    constexpr int32_t kSwizzleM = 4;

    auto bar_addr = [&](int32_t s) -> uint32_t {
        return smem_base + kOffBar + static_cast<uint32_t>(s) * 8u;
    };
    auto wait_bar = [&](int32_t s) {
        uint32_t& ph = (s == 0) ? p0 : ((s == 1) ? p1 : p2);
        qwen::sm120::mbarrier_wait_parity_cta(bar_addr(s), ph);
        ph ^= 1u;
    };
    auto issue_stage = [&](int32_t slot, int32_t m_start, int32_t m_count, int32_t exp_id, int32_t n_base, int32_t ks) {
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
            const float sf = (tid < m_count)
                ? __ldg(sfa_grouped + static_cast<size_t>(m_start + tid) * num_k_stages + ks)
                : 0.0f;
            qwen::moe_ptx::st_shared_f32(smem_base + kOffSfa + slot * kStageSfa + static_cast<uint32_t>(tid) * 4u, sf);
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

        const QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const float* sf_exp = sfw_all + static_cast<int64_t>(tile.expert) * exp_sf_stride;
        const float* sfb0_row = sf_exp + static_cast<size_t>(n_base >> 7) * num_k_stages;
        const float* sfb1_row = kIsFc1 ? (sf_exp + static_cast<size_t>((N + n_base) >> 7) * num_k_stages) : nullptr;

        float acc0[2][kWarpNAtoms][4] = {};
        float acc1[2][kWarpNAtoms][4] = {};

        const int32_t prime = (num_k_stages < (kStages - 1)) ? num_k_stages : (kStages - 1);
        for (int32_t p = 0; p < prime; ++p) issue_stage(p, tile.m_start, tile.m_count, tile.expert, n_base, p);

        int32_t cur = 0, nxt = prime % kStages;
        for (int32_t ks = 0; ks < num_k_stages; ++ks) {
            if (ks + prime < num_k_stages) issue_stage(nxt, tile.m_start, tile.m_count, tile.expert, n_base, ks + prime);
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
                    qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                        a[ma], a_saddr + qwen::moe::bk128::swiz128_off(r, (k_step << 1) + a_kc));
                }
                if constexpr (kIsFc1) {
                    const uint32_t b_base = (mat_id < 2) ? b0_saddr : b1_saddr;
                    uint32_t b01[4];
                    qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                        b01, b_base + qwen::moe::bk128::swiz128_off(n_warp + row_in_mat, (k_step << 1) + b_kc));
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
                    qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                        bp, b0_saddr + qwen::moe::bk128::swiz128_off(br, (k_step << 1) + b_kc));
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
            const float sfb1 = kIsFc1 ? __ldg(sfb1_row + ks) : 0.0f;
            qwen::moe::bk128::promote_stage_bk128<kBN, kIsFc1>(sfa_saddr, sfb0, sfb1, m_warp, blk0, blk1, acc0, acc1);
            __syncthreads();
            cur = (cur + 1 == kStages) ? 0 : (cur + 1);
            nxt = (nxt + 1 == kStages) ? 0 : (nxt + 1);
        }

        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            const int32_t r0 = m_warp + ma * 16 + gid;
            const int32_t r1 = r0 + 8;
            #pragma unroll
            for (int na = 0; na < kWarpNAtoms; ++na) {
                const int32_t c0 = n_base + n_warp + na * 8 + tig * 2;
                if constexpr (kIsFc1) {
                    if (r0 < tile.m_count) {
                        *reinterpret_cast<float2*>(out_f32 + static_cast<size_t>(tile.m_start + r0) * N + c0) =
                            make_float2(qwen::silu(acc0[ma][na][0]) * acc1[ma][na][0],
                                        qwen::silu(acc0[ma][na][1]) * acc1[ma][na][1]);
                    }
                    if (r1 < tile.m_count) {
                        *reinterpret_cast<float2*>(out_f32 + static_cast<size_t>(tile.m_start + r1) * N + c0) =
                            make_float2(qwen::silu(acc0[ma][na][2]) * acc1[ma][na][2],
                                        qwen::silu(acc0[ma][na][3]) * acc1[ma][na][3]);
                    }
                } else {
                    if (r0 < tile.m_count) {
                        *reinterpret_cast<float2*>(out_f32 + static_cast<size_t>(tile.m_start + r0) * N + c0) =
                            make_float2(acc0[ma][na][0], acc0[ma][na][1]);
                    }
                    if (r1 < tile.m_count) {
                        *reinterpret_cast<float2*>(out_f32 + static_cast<size_t>(tile.m_start + r1) * N + c0) =
                            make_float2(acc0[ma][na][2], acc0[ma][na][3]);
                    }
                }
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
#else
    (void)tmap_a; (void)tmap_w; (void)sfa_grouped; (void)sfw_all;
    (void)work_tiles; (void)d_num_tiles; (void)out_f32; (void)N; (void)K; (void)exp_sf_stride;
#endif
}

using EncodeTiledFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline EncodeTiledFn load_encode_tiled() {
    static EncodeTiledFn fn = []() -> EncodeTiledFn {
#if !defined(_WIN32)
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return nullptr;
        return reinterpret_cast<EncodeTiledFn>(dlsym(h, "cuTensorMapEncodeTiled"));
#else
        return nullptr;
#endif
    }();
    return fn;
}

inline bool encode_2d_swiz128(
    CUtensorMap* out, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t box_cols
) {
    EncodeTiledFn fn = load_encode_tiled();
    if (!fn || !ptr || ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u) || ((cols & 15u) != 0u)) {
        return false;
    }
    uint64_t dims[2] = {cols, rows};
    uint64_t strides[1] = {cols};
    uint32_t box[2] = {box_cols, box_rows};
    uint32_t elem_stride[2] = {1, 1};
    return fn(
        out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, strides, box, elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// Small lock-guarded cache for weight CUtensorMaps (unchanged across forward passes).
inline bool get_cached_weight_tmap(
    const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t box_cols, CUtensorMap* out
) {
    struct Entry { const void* ptr; uint64_t rows, cols; uint32_t br, bc; CUtensorMap map; };
    static std::mutex mu;
    static std::array<Entry, 256> cache{};
    static size_t next = 0;
    std::lock_guard<std::mutex> lk(mu);
    for (const auto& e : cache) {
        if (e.ptr == ptr && e.rows == rows && e.cols == cols && e.br == box_rows && e.bc == box_cols) {
            *out = e.map;
            return true;
        }
    }
    CUtensorMap m{};
    if (!encode_2d_swiz128(&m, ptr, rows, cols, box_rows, box_cols)) return false;
    cache[next] = Entry{ptr, rows, cols, box_rows, box_cols, m};
    next = (next + 1) & 255u;
    *out = m;
    return true;
}

template <int kBN, int kStages, bool kIsFc1>
inline cudaError_t launch_tma2d(
    const uint8_t* a_grouped,
    const float* sfa_grouped,
    const QwenMoeWorkTile* work_tiles,
    const int32_t* d_num_tiles,
    const ContiguousFp8Weights& w_view,
    float* out_f32,
    int32_t num_experts,
    int32_t a_rows_cap,
    int32_t N,
    int32_t K,
    cudaStream_t stream,
    bool enable_pdl
) {
    const int64_t w_exp_rows = kIsFc1 ? (2LL * N) : int64_t(N);
    if (w_view.exp_w_stride != w_exp_rows * K) return cudaErrorInvalidValue;
    if (N <= 0 || K <= 0 || (N & 127) != 0 || (K & 127) != 0 || a_rows_cap <= 0 || num_experts <= 0) {
        return cudaErrorInvalidValue;
    }
    CUtensorMap tmap_a{}, tmap_w{};
    // Activation rows padded up to >= 64 so 2D TMA box [64, 128] is always valid (OOB filled with 0).
    const uint64_t a_rows = static_cast<uint64_t>(a_rows_cap);
    if (!encode_2d_swiz128(&tmap_a, a_grouped, a_rows, static_cast<uint64_t>(K), 64u, 128u)) {
        return cudaErrorNotSupported;
    }
    if (!get_cached_weight_tmap(
            w_view.fp8, static_cast<uint64_t>(num_experts) * static_cast<uint64_t>(w_exp_rows),
            static_cast<uint64_t>(K), static_cast<uint32_t>(kBN), 128u, &tmap_w)) {
        return cudaErrorNotSupported;
    }
    constexpr size_t kSmem = smem_bytes<kBN, kStages, kIsFc1>();
    const void* fn = reinterpret_cast<const void*>(moe_tma2d_swiz128_kernel<kBN, kStages, kIsFc1>);
    cudaError_t err = bk128::ensure_kernel_attributes(fn, kSmem);
    if (err != cudaSuccess) return err;
    int dev = 0, sm_count = 0;
    if ((err = cudaGetDevice(&dev)) != cudaSuccess) return err;
    if ((err = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev)) != cudaSuccess) return err;
    const int32_t ctas = std::max<int32_t>(1, sm_count * 2);
    return bk128::launch_pdl_kernel(
        moe_tma2d_swiz128_kernel<kBN, kStages, kIsFc1>,
        dim3(static_cast<unsigned int>(ctas)), dim3(256), kSmem, stream, enable_pdl,
        tmap_a, tmap_w, sfa_grouped, w_view.sf, work_tiles, d_num_tiles,
        out_f32, N, K, w_view.exp_sf_stride);
}

}  // namespace qwen::moe::bk128_tma2d