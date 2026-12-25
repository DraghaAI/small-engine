#pragma once

// SM120a opt-in routed FP8 E4M3 MoE prefill kernels with BK = 128.
// Include after "qwen_moe_fp8.cuh" (this header includes it defensively).
//
// Design summary
// - One 128-K stage == one 128-element FP8 activation/weight scale block.
// - Shared memory is 128-byte row XOR-swizzled in 16-byte chunks:
//     swiz128_off(row, chunk16) = row * 128 + ((chunk16 ^ (row & 7)) << 4)
// - kBM = 64, 256 threads (8 warps: kWarpsM = 2, kWarpsN = 4).
// - FC1 candidate: kBN = 32 (gate + up), 2 or 3 pipeline stages.
// - FC2 candidate: kBN = 64 (down), 2 or 3 pipeline stages.
// - Persistent CTA grid, PDL wait/trigger, ascending K accumulation.
// - FP32 scale semantics match moe_regime_b_gemm_kernel / bm16 BK128:
//     per 128-K stage raw FP8 MMA accumulates into blk_acc, then
//     acc = fmaf(blk_acc, sfa * sfb, acc).
//   FC1 epilogue computes silu(gate_acc) * up_acc once.
//
// Tensor orientation and offsets (identical to moe_regime_b_gemm_kernel)
// - a_grouped: uint8 FP8 E4M3 [total_grouped_rows, K], row-major contiguous.
// - sfa_grouped: float [total_grouped_rows, K/128], row-major:
//     sfa_grouped[row * (K/128) + k_block].
// - work_tiles: QwenMoeWorkTile { expert, m_start, m_count, _pad }.
//     Output rows are grouped rows [m_start, m_start + m_count);
//     m_count <= 64 (kBM). Inputs are a_grouped[m_start + r, :].
// - d_num_tiles: device pointer to the number of work tiles, read after
//     pdl_wait(). If <= 0 the kernel triggers PDL and returns.
// - w_view.expert_fp8(e) / w_view.expert_sf(e):
//     FC1: fp8 is [2*N, K] row-major where rows [0, N) are gate and
//          rows [N, 2*N) are up (N = inter, K = hidden).
//          b1_base = weight + (N + n_base) * K.
//     FC2: fp8 is [N, K] row-major (N = hidden, K = inter).
//     Scales are block scales for every 128 output rows x 128 K elements:
//          sfb_exp[(out_row >> 7) * (K/128) + k_block].
//     A kBN = 32 or 64 tile at n_base (multiple of kBN) never straddles a
//     128 output-row scale block when N % 128 == 0, so one scalar sfb per
//     stage covers the whole CTA tile.
// - out_f32: float [total_grouped_rows, N], row-major; row index is
//     tile.m_start + local_row. FC1 writes silu(gate) * up; FC2 writes down.
//     Caller passes N = inter, K = hidden for FC1 and N = hidden, K = inter
//     for FC2, matching moe_regime_b_gemm_kernel.
//
// Preconditions (launch helpers validate the host-checkable subset)
// - N > 0, K > 0, N % 128 == 0, K % 128 == 0.
// - m_count <= 64 for every work tile (routing m_tile <= 64).
// - a_grouped 16-byte aligned, sfa_grouped 4-byte aligned, out_f32 8-byte
//   aligned, work_tiles / d_num_tiles at least 4-byte aligned.
// - Contiguous weights: fp8 base 16-byte aligned, sf base 4-byte aligned,
//   exp_w_stride multiple of 16 bytes. K % 128 == 0 keeps every row aligned.
// - Ptr-table weights: every expert fp8 pointer must be 16-byte aligned and
//   every expert sf pointer 4-byte aligned (not host-verifiable here).
// - Intended callers gate on SM89+ (sm120a for the intended opt-in) and pass
//   enable_pdl computed as in the existing path:
//     (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled().
// - blockDim must be 256; launch helpers enforce this.
//
// Shared memory (dynamic):
// - Per stage: A 64*128 = 8192 B, SFA 64*4 = 256 B, B 8192 B
//   (FC1: two 32*128 tiles; FC2: one 64*128 tile) = 16640 B.
// - 2 stages: 33280 B (fits default 48 KiB dynamic limit).
// - 3 stages: 49920 B (needs cudaFuncAttributeMaxDynamicSharedMemorySize,
//   configured automatically by the launch helpers).
// - Both are <= 101376 B SM120 opt-in limit and are static_asserted.

#include "qwen_moe_fp8.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace qwen::moe::bk128 {

constexpr int32_t kBM = 64;
constexpr int32_t kBK = 128;
constexpr int32_t kThreads = 256;
constexpr size_t kSm120MaxOptinSmemBytes = 101376u;
constexpr size_t kDefaultSmemLimitBytes = 49152u;

// Shared memory bytes for the BM64 BK128 pipeline.
// FC1 requires kBN == 32; FC2 requires kBN == 64. Both have the same
// per-stage footprint (16640 B) because FC1 stores gate and up B tiles while
// FC2 stores one 64-row B tile.
template <int kBN, int kStages, bool kIsFc1>
constexpr size_t moe_regime_b_bm64_bk128_smem_bytes() {
    static_assert((kIsFc1 && kBN == 32) || (!kIsFc1 && kBN == 64),
                  "BK128 BM64 expects kBN=32 for FC1 and kBN=64 for FC2");
    static_assert(kStages == 2 || kStages == 3,
                  "BK128 BM64 supports 2 or 3 pipeline stages");
    constexpr size_t stage_a = static_cast<size_t>(kBM) * kBK;
    constexpr size_t stage_sfa = static_cast<size_t>(kBM) * sizeof(float);
    constexpr size_t stage_b = static_cast<size_t>(kBN) * kBK;
    constexpr size_t stage_total =
        stage_a + stage_sfa + stage_b + (kIsFc1 ? stage_b : 0u);
    return static_cast<size_t>(kStages) * stage_total;
}

// 128-byte row XOR swizzle over 16-byte chunks (same layout as the existing
// BM16 BK128 kernel: 16-byte chunks c in a 128-byte row XOR with row & 7).
__device__ __forceinline__ uint32_t swiz128_off(int32_t row, int32_t chunk16) {
    return static_cast<uint32_t>((row << 7) + ((chunk16 ^ (row & 7)) << 4));
}

// Load one 128-K stage into SMEM:
// - A [64, 128] FP8 from a_gmem (row count m_count; rows >= m_count zeroed)
// - SFA [64] float from sfa_gmem
// - B0 [kBN, 128] FP8 from b0_gmem, and for FC1 B1 [kBN, 128] from b1_gmem
// b0_gmem / b1_gmem already include the 128-output-row tile offset (n_base).
// Contiguous weights use cp.async; ptr-table weights use evict-first uint4
// loads plus st.shared.v4. Requires 256 threads.
template <int kBN, bool kIsFc1, bool kUseCpAsyncB>
__device__ __forceinline__ void load_stage_bk128(
    uint32_t a_saddr,
    uint32_t sfa_saddr,
    uint32_t b0_saddr,
    uint32_t b1_saddr,
    const uint8_t* __restrict__ a_gmem,
    const float* __restrict__ sfa_gmem,
    const uint8_t* __restrict__ b0_gmem,
    const uint8_t* __restrict__ b1_gmem,
    int32_t m_count,
    int32_t stage_idx,
    int32_t K,
    int32_t k_blocks_128
) {
    static_assert((kIsFc1 && kBN == 32) || (!kIsFc1 && kBN == 64),
                  "BK128 BM64 expects kBN=32 for FC1 and kBN=64 for FC2");
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t k_base = stage_idx << 7;

    // A: 64 rows * 8 chunks = 512 chunks, 2 per thread at 256 threads.
    #pragma unroll
    for (int32_t idx = tid; idx < kBM * 8; idx += kThreads) {
        const int32_t row = idx >> 3;
        const int32_t c8 = idx & 7;
        const uint32_t dst = a_saddr + swiz128_off(row, c8);
        if (row < m_count) {
            qwen::moe_ptx::cp_async_16_l2_256b_saddr(
                dst, a_gmem + static_cast<size_t>(row) * K + k_base + (c8 << 4));
        } else {
            qwen::moe_ptx::st_shared_v4_u32(dst, 0u, 0u, 0u, 0u);
        }
    }

    // SFA: one FP32 scale per row for this 128-K block.
    if (tid < kBM) {
        const float sf = (tid < m_count)
            ? __ldg(sfa_gmem + static_cast<size_t>(tid) * k_blocks_128 + stage_idx)
            : 0.0f;
        qwen::moe_ptx::st_shared_f32(
            sfa_saddr + static_cast<uint32_t>(tid) * 4u, sf);
    }

    // B0 (FC1: gate, FC2: down), plus B1 (FC1: up).
    // FC1 kBN=32: 256 chunks per matrix, 1 chunk/thread for B0 and B1.
    // FC2 kBN=64: 512 chunks, 2 chunks/thread for B0.
    #pragma unroll
    for (int32_t idx = tid; idx < kBN * 8; idx += kThreads) {
        const int32_t row = idx >> 3;
        const int32_t c8 = idx & 7;
        const uint32_t dst_off = swiz128_off(row, c8);
        const size_t g_off =
            static_cast<size_t>(row) * K + k_base + (c8 << 4);
        if constexpr (kUseCpAsyncB) {
            qwen::moe_ptx::cp_async_16_l2_256b_saddr(
                b0_saddr + dst_off, b0_gmem + g_off);
            if constexpr (kIsFc1) {
                qwen::moe_ptx::cp_async_16_l2_256b_saddr(
                    b1_saddr + dst_off, b1_gmem + g_off);
            }
        } else {
            const uint4 v0 = qwen::ld_global_evict_first_uint4(b0_gmem + g_off);
            qwen::moe_ptx::st_shared_v4_u32(
                b0_saddr + dst_off, v0.x, v0.y, v0.z, v0.w);
            if constexpr (kIsFc1) {
                const uint4 v1 = qwen::ld_global_evict_first_uint4(b1_gmem + g_off);
                qwen::moe_ptx::st_shared_v4_u32(
                    b1_saddr + dst_off, v1.x, v1.y, v1.z, v1.w);
            }
        }
    }
}

// One 128-K stage of MMA. Warp layout: 8 warps (256 threads), 2 warps in M
// (each covering 32 rows = 2 m16 atoms) and 4 warps in N (kBN/4 cols each:
// 8 cols for FC1 => 1 n8 atom, 16 cols for FC2 => 2 n8 atoms).
// Accumulates the raw (unscaled) FP8 dot for the stage into blk0 / blk1
// (both must be zero before the call).
template <int kBN, bool kIsFc1>
__device__ __forceinline__ void compute_stage_mma_bk128(
    uint32_t a_saddr,
    uint32_t b0_saddr,
    uint32_t b1_saddr,
    int32_t m_warp,
    int32_t n_warp,
    float (&blk0)[2][kBN / 32][4],
    float (&blk1)[2][kBN / 32][4]
) {
    static_assert((kIsFc1 && kBN == 32) || (!kIsFc1 && kBN == 64),
                  "BK128 BM64 expects kBN=32 for FC1 and kBN=64 for FC2");
    constexpr int32_t kWarpNAtoms = kBN / 32;

    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const int32_t a_row_local = ((mat_id & 1) << 3) + row_in_mat;
    const int32_t a_kc = mat_id >> 1;  // 0 or 1: 16-byte chunk within 32 bytes
    const int32_t b_kc = mat_id & 1;   // 0 or 1

    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
        uint32_t a[2][4];
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            const int32_t row = m_warp + ma * 16 + a_row_local;
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                a[ma],
                a_saddr + swiz128_off(row, (k_step << 1) + a_kc));
        }

        if constexpr (kIsFc1) {
            static_assert(kWarpNAtoms == 1, "FC1 BK128 BM64 expects one n8 atom per warp");
            // mat_id 0,1 read gate (b0) chunks 0,1; mat_id 2,3 read up (b1).
            const uint32_t b_base = (mat_id < 2) ? b0_saddr : b1_saddr;
            uint32_t b01[4];
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                b01,
                b_base + swiz128_off(
                    n_warp + row_in_mat, (k_step << 1) + b_kc));
            const uint32_t b0_frag[2] = {b01[0], b01[1]};
            const uint32_t b1_frag[2] = {b01[2], b01[3]};
            #pragma unroll
            for (int ma = 0; ma < 2; ++ma) {
                qwen::moe_ptx::mma_m16n8k32_e4m3(
                    blk0[ma][0], a[ma], b0_frag, blk0[ma][0]);
                qwen::moe_ptx::mma_m16n8k32_e4m3(
                    blk1[ma][0], a[ma], b1_frag, blk1[ma][0]);
            }
        } else {
            static_assert(kWarpNAtoms == 2, "FC2 BK128 BM64 expects two n8 atoms per warp");
            // mat_id 0,1 load n8 atom na=0; mat_id 2,3 load atom na=1.
            const int32_t b_row =
                n_warp + ((mat_id >> 1) << 3) + row_in_mat;
            uint32_t b_pair[4];
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                b_pair,
                b0_saddr + swiz128_off(
                    b_row, (k_step << 1) + b_kc));
            #pragma unroll
            for (int na = 0; na < 2; ++na) {
                const uint32_t b_frag[2] = {b_pair[na * 2], b_pair[na * 2 + 1]};
                #pragma unroll
                for (int ma = 0; ma < 2; ++ma) {
                    qwen::moe_ptx::mma_m16n8k32_e4m3(
                        blk0[ma][na], a[ma], b_frag, blk0[ma][na]);
                }
            }
        }
    }
#else
    // Software fallback for targets below SM89. Preserves indexing and FP32
    // arithmetic so the header compiles and is functionally meaningful on
    // older archs; the dispatcher is expected to use the BK128 kernel on
    // SM89+/SM120a only.
    const int32_t group_id = lane >> 2;
    const int32_t tid_in_grp = lane & 3;
    auto ld_u8_swiz = [](uint32_t base_saddr, int32_t row, int32_t col) -> uint8_t {
        const uint32_t addr = base_saddr + swiz128_off(row, col >> 4) +
                              static_cast<uint32_t>(col & 12);
        const uint32_t word = qwen::moe_ptx::ld_shared_u32(addr);
        return static_cast<uint8_t>((word >> ((col & 3) * 8)) & 0xFFu);
    };
    #pragma unroll
    for (int ma = 0; ma < 2; ++ma) {
        const int32_t r0 = m_warp + ma * 16 + group_id;
        const int32_t r1 = r0 + 8;
        #pragma unroll
        for (int na = 0; na < kWarpNAtoms; ++na) {
            const int32_t c0 = n_warp + na * 8 + tid_in_grp * 2;
            const int32_t c1 = c0 + 1;
            float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
            float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
            for (int k = 0; k < 128; ++k) {
                const float a0 = qwen::moe_ptx::fp8_e4m3_to_f32_reg(
                    ld_u8_swiz(a_saddr, r0, k));
                const float a1 = qwen::moe_ptx::fp8_e4m3_to_f32_reg(
                    ld_u8_swiz(a_saddr, r1, k));
                const float w0 = qwen::moe_ptx::fp8_e4m3_to_f32_reg(
                    ld_u8_swiz(b0_saddr, c0, k));
                const float w1 = qwen::moe_ptx::fp8_e4m3_to_f32_reg(
                    ld_u8_swiz(b0_saddr, c1, k));
                d00 = fmaf(a0, w0, d00);
                d01 = fmaf(a0, w1, d01);
                d10 = fmaf(a1, w0, d10);
                d11 = fmaf(a1, w1, d11);
                if constexpr (kIsFc1) {
                    const float v0 = qwen::moe_ptx::fp8_e4m3_to_f32_reg(
                        ld_u8_swiz(b1_saddr, c0, k));
                    const float v1 = qwen::moe_ptx::fp8_e4m3_to_f32_reg(
                        ld_u8_swiz(b1_saddr, c1, k));
                    u00 = fmaf(a0, v0, u00);
                    u01 = fmaf(a0, v1, u01);
                    u10 = fmaf(a1, v0, u10);
                    u11 = fmaf(a1, v1, u11);
                }
            }
            blk0[ma][na][0] += d00;
            blk0[ma][na][1] += d01;
            blk0[ma][na][2] += d10;
            blk0[ma][na][3] += d11;
            if constexpr (kIsFc1) {
                blk1[ma][na][0] += u00;
                blk1[ma][na][1] += u01;
                blk1[ma][na][2] += u10;
                blk1[ma][na][3] += u11;
            }
        }
    }
#endif
}

// Promote one 128-K block from raw blk accumulators into FP32 scaled
// accumulators in ascending K order:
//   acc = fmaf(blk, sfa * sfb, acc)
// Row r0 uses lane group_id; r1 = r0 + 8 uses the second half of the m16
// MMA output fragment. sfb is a single scalar for the whole tile because the
// 128-row weight scale block contains every kBN=32/64 tile column.
template <int kBN, bool kIsFc1>
__device__ __forceinline__ void promote_stage_bk128(
    uint32_t sfa_saddr,
    float sfb0,
    float sfb1,
    int32_t m_warp,
    const float (&blk0)[2][kBN / 32][4],
    const float (&blk1)[2][kBN / 32][4],
    float (&acc0)[2][kBN / 32][4],
    float (&acc1)[2][kBN / 32][4]
) {
    static_assert((kIsFc1 && kBN == 32) || (!kIsFc1 && kBN == 64),
                  "BK128 BM64 expects kBN=32 for FC1 and kBN=64 for FC2");
    constexpr int32_t kWarpNAtoms = kBN / 32;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t group_id = lane >> 2;

    #pragma unroll
    for (int ma = 0; ma < 2; ++ma) {
        const int32_t r0 = m_warp + ma * 16 + group_id;
        const int32_t r1 = r0 + 8;
        const float sfa0 = qwen::moe_ptx::ld_shared_f32(
            sfa_saddr + static_cast<uint32_t>(r0) * 4u);
        const float sfa1 = qwen::moe_ptx::ld_shared_f32(
            sfa_saddr + static_cast<uint32_t>(r1) * 4u);
        const float sc0_r0 = sfa0 * sfb0;
        const float sc0_r1 = sfa1 * sfb0;
        #pragma unroll
        for (int na = 0; na < kWarpNAtoms; ++na) {
            acc0[ma][na][0] = fmaf(blk0[ma][na][0], sc0_r0, acc0[ma][na][0]);
            acc0[ma][na][1] = fmaf(blk0[ma][na][1], sc0_r0, acc0[ma][na][1]);
            acc0[ma][na][2] = fmaf(blk0[ma][na][2], sc0_r1, acc0[ma][na][2]);
            acc0[ma][na][3] = fmaf(blk0[ma][na][3], sc0_r1, acc0[ma][na][3]);
            if constexpr (kIsFc1) {
                const float sc1_r0 = sfa0 * sfb1;
                const float sc1_r1 = sfa1 * sfb1;
                acc1[ma][na][0] = fmaf(blk1[ma][na][0], sc1_r0, acc1[ma][na][0]);
                acc1[ma][na][1] = fmaf(blk1[ma][na][1], sc1_r0, acc1[ma][na][1]);
                acc1[ma][na][2] = fmaf(blk1[ma][na][2], sc1_r1, acc1[ma][na][2]);
                acc1[ma][na][3] = fmaf(blk1[ma][na][3], sc1_r1, acc1[ma][na][3]);
            }
        }
    }
}

// Persistent routed FP8 MoE GEMM for BM=64, BK=128.
// - kIsFc1=true, kBN=32: FC1 (gate + up + SiLU multiply), out_f32 [rows, N].
// - kIsFc1=false, kBN=64: FC2 (down), out_f32 [rows, N].
// - kStages in {2, 3}. 3-stage uses slot = stage % 3 and prefetches stage + 2;
//   2-stage uses slot = stage % 2 and prefetches stage + 1.
// - Work tiles are scheduled in M-swizzled groups of 4 (n_tile outer inside a
//   group, m_tile inner), matching moe_regime_b_gemm_kernel for weight reuse.
template <int kBN, int kStages, bool kIsFc1, typename WeightView>
__global__ void __launch_bounds__(kThreads, 2) moe_regime_b_bm64_bk128_kernel(
    const uint8_t* __restrict__ a_grouped,
    const float* __restrict__ sfa_grouped,
    const QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    WeightView w_view,
    float* __restrict__ out_f32,
    int32_t N,
    int32_t K
) {
    static_assert((kIsFc1 && kBN == 32) || (!kIsFc1 && kBN == 64),
                  "BK128 BM64 expects kBN=32 for FC1 and kBN=64 for FC2");
    static_assert(kStages == 2 || kStages == 3,
                  "BK128 BM64 supports 2 or 3 pipeline stages");
    constexpr size_t kSmemBytes =
        moe_regime_b_bm64_bk128_smem_bytes<kBN, kStages, kIsFc1>();
    static_assert(kSmemBytes <= kSm120MaxOptinSmemBytes,
                  "BK128 BM64 SMEM exceeds the 101,376-byte SM120 opt-in limit");

    qwen::moe_ptx::pdl_wait();

    constexpr int32_t kWarpMAtoms = 2;
    constexpr int32_t kWarpsM = 2;
    constexpr int32_t kWarpsN = 4;
    constexpr int32_t kWarpCols = kBN / kWarpsN;       // 8 FC1, 16 FC2
    constexpr int32_t kWarpNAtoms = kWarpCols / 8;     // 1 FC1, 2 FC2
    static_assert(kWarpNAtoms == kBN / 32, "warp N atom count mismatch");
    static_assert(kBM == 16 * kWarpMAtoms * kWarpsM, "warp M tiling mismatch");
    static_assert(kThreads == 32 * kWarpsM * kWarpsN, "warp count mismatch");
    constexpr bool kUseCpAsyncB =
        std::is_same_v<WeightView, ContiguousFp8Weights>;

    extern __shared__ __align__(16) uint8_t smem_raw[];

    constexpr uint32_t kStageABytes = static_cast<uint32_t>(kBM) * kBK;
    constexpr uint32_t kStageSfaBytes =
        static_cast<uint32_t>(kBM) * static_cast<uint32_t>(sizeof(float));
    constexpr uint32_t kStageBBytes = static_cast<uint32_t>(kBN) * kBK;
    constexpr uint32_t kOffA0 = 0u;
    constexpr uint32_t kOffSfa0 =
        kOffA0 + static_cast<uint32_t>(kStages) * kStageABytes;
    constexpr uint32_t kOffB0_0 =
        kOffSfa0 + static_cast<uint32_t>(kStages) * kStageSfaBytes;
    constexpr uint32_t kOffB1_0 =
        kOffB0_0 + static_cast<uint32_t>(kStages) * kStageBBytes;

    const uint32_t smem_base = qwen::moe_ptx::to_saddr(smem_raw);

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_tiles = N / kBN;
    const int32_t total_work = num_m_tiles * n_tiles;
    if (total_work <= 0) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t warp_m = warp / kWarpsN;
    const int32_t warp_n = warp - warp_m * kWarpsN;
    const int32_t m_warp = warp_m * (16 * kWarpMAtoms);
    const int32_t n_warp = warp_n * kWarpCols;
    const int32_t group_id = lane >> 2;
    const int32_t tid_in_grp = lane & 3;
    const int32_t num_k_stages = K >> 7;

    constexpr int32_t kSwizzleM = 4;
    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x);
         work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        const int32_t mg = work_idx / (kSwizzleM * n_tiles);
        const int32_t rem = work_idx - mg * (kSwizzleM * n_tiles);
        const int32_t m_rem = num_m_tiles - mg * kSwizzleM;
        const int32_t m_group_len = (m_rem < kSwizzleM) ? m_rem : kSwizzleM;
        const int32_t n_tile_idx = rem / m_group_len;
        const int32_t m_tile_idx = mg * kSwizzleM + (rem - n_tile_idx * m_group_len);
        const QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t n_base = n_tile_idx * kBN;

        const uint8_t* a_base =
            a_grouped + static_cast<size_t>(tile.m_start) * K;
        const float* sfa_base =
            sfa_grouped + static_cast<size_t>(tile.m_start) * num_k_stages;
        const uint8_t* b_exp = w_view.expert_fp8(tile.expert);
        const float* sfb_exp = w_view.expert_sf(tile.expert);
        const uint8_t* b0_base = b_exp + static_cast<size_t>(n_base) * K;
        const uint8_t* b1_base = kIsFc1
            ? (b_exp + static_cast<size_t>(N + n_base) * K)
            : nullptr;
        const float* sfb0_row =
            sfb_exp + static_cast<size_t>(n_base >> 7) * num_k_stages;
        const float* sfb1_row = kIsFc1
            ? (sfb_exp + static_cast<size_t>((N + n_base) >> 7) * num_k_stages)
            : nullptr;

        float acc0[kWarpMAtoms][kWarpNAtoms][4] = {};
        float acc1[kWarpMAtoms][kWarpNAtoms][4] = {};

        // Prologue: stage 0 into slot 0; for 3-stage also stage 1 into slot 1.
        load_stage_bk128<kBN, kIsFc1, kUseCpAsyncB>(
            smem_base + kOffA0,
            smem_base + kOffSfa0,
            smem_base + kOffB0_0,
            kIsFc1 ? (smem_base + kOffB1_0) : 0u,
            a_base, sfa_base, b0_base, b1_base,
            tile.m_count, 0, K, num_k_stages);
        qwen::moe_ptx::cp_async_commit();

        if constexpr (kStages == 3) {
            if (num_k_stages > 1) {
                load_stage_bk128<kBN, kIsFc1, kUseCpAsyncB>(
                    smem_base + kOffA0 + kStageABytes,
                    smem_base + kOffSfa0 + kStageSfaBytes,
                    smem_base + kOffB0_0 + kStageBBytes,
                    kIsFc1 ? (smem_base + kOffB1_0 + kStageBBytes) : 0u,
                    a_base, sfa_base, b0_base, b1_base,
                    tile.m_count, 1, K, num_k_stages);
                qwen::moe_ptx::cp_async_commit();
                qwen::moe_ptx::cp_async_wait<1>();
            } else {
                qwen::moe_ptx::cp_async_wait<0>();
            }
        } else {
            qwen::moe_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            const int32_t cur_slot = stage % kStages;

            // Issue the next prefetch into the slot that is free for the
            // current stage: stage+2 for 3-stage, stage+1 for 2-stage.
            if constexpr (kStages == 3) {
                if (stage + 2 < num_k_stages) {
                    const int32_t pf_stage = stage + 2;
                    const int32_t pf_slot = pf_stage % kStages;
                    load_stage_bk128<kBN, kIsFc1, kUseCpAsyncB>(
                        smem_base + kOffA0 +
                            static_cast<uint32_t>(pf_slot) * kStageABytes,
                        smem_base + kOffSfa0 +
                            static_cast<uint32_t>(pf_slot) * kStageSfaBytes,
                        smem_base + kOffB0_0 +
                            static_cast<uint32_t>(pf_slot) * kStageBBytes,
                        kIsFc1
                            ? (smem_base + kOffB1_0 +
                               static_cast<uint32_t>(pf_slot) * kStageBBytes)
                            : 0u,
                        a_base, sfa_base, b0_base, b1_base,
                        tile.m_count, pf_stage, K, num_k_stages);
                    qwen::moe_ptx::cp_async_commit();
                }
            } else {
                if (stage + 1 < num_k_stages) {
                    const int32_t pf_stage = stage + 1;
                    const int32_t pf_slot = pf_stage % kStages;
                    load_stage_bk128<kBN, kIsFc1, kUseCpAsyncB>(
                        smem_base + kOffA0 +
                            static_cast<uint32_t>(pf_slot) * kStageABytes,
                        smem_base + kOffSfa0 +
                            static_cast<uint32_t>(pf_slot) * kStageSfaBytes,
                        smem_base + kOffB0_0 +
                            static_cast<uint32_t>(pf_slot) * kStageBBytes,
                        kIsFc1
                            ? (smem_base + kOffB1_0 +
                               static_cast<uint32_t>(pf_slot) * kStageBBytes)
                            : 0u,
                        a_base, sfa_base, b0_base, b1_base,
                        tile.m_count, pf_stage, K, num_k_stages);
                    qwen::moe_ptx::cp_async_commit();
                }
            }

            const uint32_t cur_a = smem_base + kOffA0 +
                static_cast<uint32_t>(cur_slot) * kStageABytes;
            const uint32_t cur_sfa = smem_base + kOffSfa0 +
                static_cast<uint32_t>(cur_slot) * kStageSfaBytes;
            const uint32_t cur_b0 = smem_base + kOffB0_0 +
                static_cast<uint32_t>(cur_slot) * kStageBBytes;
            const uint32_t cur_b1 = kIsFc1
                ? (smem_base + kOffB1_0 +
                   static_cast<uint32_t>(cur_slot) * kStageBBytes)
                : 0u;

            float blk0[kWarpMAtoms][kWarpNAtoms][4] = {};
            float blk1[kWarpMAtoms][kWarpNAtoms][4] = {};
            compute_stage_mma_bk128<kBN, kIsFc1>(
                cur_a, cur_b0, cur_b1, m_warp, n_warp, blk0, blk1);

            const float sfb0 = __ldg(sfb0_row + stage);
            float sfb1 = 0.0f;
            if constexpr (kIsFc1) {
                sfb1 = __ldg(sfb1_row + stage);
            }
            promote_stage_bk128<kBN, kIsFc1>(
                cur_sfa, sfb0, sfb1, m_warp, blk0, blk1, acc0, acc1);

            if (stage + 1 < num_k_stages) {
                if constexpr (kStages == 3) {
                    if (stage + 2 < num_k_stages) {
                        qwen::moe_ptx::cp_async_wait<1>();
                    } else {
                        qwen::moe_ptx::cp_async_wait<0>();
                    }
                } else {
                    qwen::moe_ptx::cp_async_wait<0>();
                }
                __syncthreads();
            }
        }

        // Vectorized float2 epilogue. N % 128 == 0 keeps c0/c1 in range and
        // c0 even; out_f32 8-byte alignment and N % 128 make every store
        // 8-byte aligned.
        #pragma unroll
        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t r0 = m_warp + ma * 16 + group_id;
            const int32_t r1 = r0 + 8;
            #pragma unroll
            for (int na = 0; na < kWarpNAtoms; ++na) {
                const int32_t c0 = n_base + n_warp + na * 8 + tid_in_grp * 2;
                if constexpr (kIsFc1) {
                    if (r0 < tile.m_count) {
                        const size_t row_off =
                            static_cast<size_t>(tile.m_start + r0) * N;
                        *reinterpret_cast<float2*>(out_f32 + row_off + c0) =
                            make_float2(
                                qwen::silu(acc0[ma][na][0]) * acc1[ma][na][0],
                                qwen::silu(acc0[ma][na][1]) * acc1[ma][na][1]);
                    }
                    if (r1 < tile.m_count) {
                        const size_t row_off =
                            static_cast<size_t>(tile.m_start + r1) * N;
                        *reinterpret_cast<float2*>(out_f32 + row_off + c0) =
                            make_float2(
                                qwen::silu(acc0[ma][na][2]) * acc1[ma][na][2],
                                qwen::silu(acc0[ma][na][3]) * acc1[ma][na][3]);
                    }
                } else {
                    if (r0 < tile.m_count) {
                        const size_t row_off =
                            static_cast<size_t>(tile.m_start + r0) * N;
                        *reinterpret_cast<float2*>(out_f32 + row_off + c0) =
                            make_float2(acc0[ma][na][0], acc0[ma][na][1]);
                    }
                    if (r1 < tile.m_count) {
                        const size_t row_off =
                            static_cast<size_t>(tile.m_start + r1) * N;
                        *reinterpret_cast<float2*>(out_f32 + row_off + c0) =
                            make_float2(acc0[ma][na][2], acc0[ma][na][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    qwen::moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// P4d: Fused FC1 (gate + up + SwiGLU) + 1x128 FP8 quant epilogue (BM=64, BK=128)
// ---------------------------------------------------------------------------
// Eliminates the intermediate [total_pairs, inter] FP32 DRAM write (128 MiB at
// 8K tokens, top_k=8, inter=512), the standalone moe_quant_1x128_fp8_kernel
// launch, and its 128 MiB FP32 DRAM read — replacing all of them with a single
// direct write of mid_fp8 (1 B/elem) + mid_sf (1 float/128 elems).
//
// SMEM layout (dynamic, 49,664 B <= 50,688 B -> 2 CTAs/SM on SM120):
//   - 2-stage pipeline: 2 * 16,640 B = 33,280 B (A, SFA, B_gate, B_up)
//   - s_epi_bf16[64][128]: 16,384 B (holds 4 consecutive kBN=32 SwiGLU tiles
//     forming one exact 1x128 scale group per row)
// Total = 49,664 B.
constexpr size_t moe_regime_b_bm64_bk128_fc1_fused_quant_smem_bytes() {
    return moe_regime_b_bm64_bk128_smem_bytes<32, 2, true>() +
           static_cast<size_t>(kBM) * 128u * sizeof(uint16_t);
}

template <typename WeightView>
__global__ void __launch_bounds__(kThreads, 2)
moe_regime_b_bm64_bk128_fc1_fused_quant_kernel(
    const uint8_t* __restrict__ a_grouped,
    const float* __restrict__ sfa_grouped,
    const QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    WeightView w_view,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sf,
    int32_t N,
    int32_t K
) {
    constexpr int32_t kBN = 32;
    constexpr int32_t kStages = 2;
    constexpr size_t kPipeBytes =
        moe_regime_b_bm64_bk128_smem_bytes<kBN, kStages, true>();
    constexpr size_t kTotalBytes =
        moe_regime_b_bm64_bk128_fc1_fused_quant_smem_bytes();
    static_assert(kTotalBytes <= kSm120MaxOptinSmemBytes,
                  "BK128 fused-quant SMEM exceeds SM120 opt-in limit");

    qwen::moe_ptx::pdl_wait();

    constexpr int32_t kWarpMAtoms = 2;
    constexpr int32_t kWarpsN = 4;
    constexpr int32_t kWarpCols = kBN / kWarpsN;   // 8
    constexpr int32_t kWarpNAtoms = 1;
    constexpr bool kUseCpAsyncB =
        std::is_same_v<WeightView, ContiguousFp8Weights>;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr uint32_t kStageABytes = static_cast<uint32_t>(kBM) * kBK;
    constexpr uint32_t kStageSfaBytes =
        static_cast<uint32_t>(kBM) * static_cast<uint32_t>(sizeof(float));
    constexpr uint32_t kStageBBytes = static_cast<uint32_t>(kBN) * kBK;
    constexpr uint32_t kOffA0 = 0u;
    constexpr uint32_t kOffSfa0 =
        kOffA0 + static_cast<uint32_t>(kStages) * kStageABytes;
    constexpr uint32_t kOffB0_0 =
        kOffSfa0 + static_cast<uint32_t>(kStages) * kStageSfaBytes;
    constexpr uint32_t kOffB1_0 =
        kOffB0_0 + static_cast<uint32_t>(kStages) * kStageBBytes;

    const uint32_t smem_base = qwen::moe_ptx::to_saddr(smem_raw);
    uint16_t* s_epi_bf16 = reinterpret_cast<uint16_t*>(smem_raw + kPipeBytes);

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_blocks_128 = N >> 7;
    const int32_t total_work = num_m_tiles * n_blocks_128;
    if (total_work <= 0) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp / kWarpsN;
    const int32_t warp_n = warp - warp_m * kWarpsN;
    const int32_t m_warp = warp_m * (16 * kWarpMAtoms);
    const int32_t n_warp = warp_n * kWarpCols;
    const int32_t group_id = lane >> 2;
    const int32_t tid_in_grp = lane & 3;
    const int32_t num_k_stages = K >> 7;

    constexpr int32_t kSwizzleM = 4;
    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x);
         work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        const int32_t mg = work_idx / (kSwizzleM * n_blocks_128);
        const int32_t rem = work_idx - mg * (kSwizzleM * n_blocks_128);
        const int32_t m_rem = num_m_tiles - mg * kSwizzleM;
        const int32_t grp_m = (m_rem < kSwizzleM) ? m_rem : kSwizzleM;
        const int32_t m_tile_idx = mg * kSwizzleM + (rem % grp_m);
        const int32_t n_blk_idx = rem / grp_m;
        const int32_t n_base_128 = n_blk_idx << 7;

        const QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const uint8_t* a_base =
            a_grouped + static_cast<size_t>(tile.m_start) * K;
        const float* sfa_base =
            sfa_grouped + static_cast<size_t>(tile.m_start) * num_k_stages;
        const uint8_t* w_exp = w_view.expert_fp8(tile.expert);
        const float* sf_exp = w_view.expert_sf(tile.expert);

        // Process 4 consecutive kBN=32 sub-tiles covering [n_base_128, n_base_128 + 128).
        #pragma unroll 1
        for (int32_t sub = 0; sub < 4; ++sub) {
            const int32_t n_base = n_base_128 + (sub << 5);
            const uint8_t* b0_base = w_exp + static_cast<size_t>(n_base) * K;
            const uint8_t* b1_base =
                w_exp + static_cast<size_t>(N + n_base) * K;
            const float* sfb0_row =
                sf_exp + static_cast<size_t>(n_base >> 7) * num_k_stages;
            const float* sfb1_row =
                sf_exp + static_cast<size_t>((N + n_base) >> 7) * num_k_stages;

            float acc0[kWarpMAtoms][kWarpNAtoms][4] = {};
            float acc1[kWarpMAtoms][kWarpNAtoms][4] = {};

            load_stage_bk128<kBN, true, kUseCpAsyncB>(
                smem_base + kOffA0,
                smem_base + kOffSfa0,
                smem_base + kOffB0_0,
                smem_base + kOffB1_0,
                a_base, sfa_base, b0_base, b1_base,
                tile.m_count, 0, K, num_k_stages);
            qwen::moe_ptx::cp_async_commit();
            qwen::moe_ptx::cp_async_wait<0>();
            __syncthreads();

            for (int32_t stage = 0; stage < num_k_stages; ++stage) {
                const int32_t cur_slot = stage & 1;
                if (stage + 1 < num_k_stages) {
                    const int32_t nxt_slot = cur_slot ^ 1;
                    load_stage_bk128<kBN, true, kUseCpAsyncB>(
                        smem_base + kOffA0 + static_cast<uint32_t>(nxt_slot) * kStageABytes,
                        smem_base + kOffSfa0 + static_cast<uint32_t>(nxt_slot) * kStageSfaBytes,
                        smem_base + kOffB0_0 + static_cast<uint32_t>(nxt_slot) * kStageBBytes,
                        smem_base + kOffB1_0 + static_cast<uint32_t>(nxt_slot) * kStageBBytes,
                        a_base, sfa_base, b0_base, b1_base,
                        tile.m_count, stage + 1, K, num_k_stages);
                    qwen::moe_ptx::cp_async_commit();
                }

                float blk0[kWarpMAtoms][kWarpNAtoms][4] = {};
                float blk1[kWarpMAtoms][kWarpNAtoms][4] = {};
                compute_stage_mma_bk128<kBN, true>(
                    smem_base + kOffA0 + static_cast<uint32_t>(cur_slot) * kStageABytes,
                    smem_base + kOffB0_0 + static_cast<uint32_t>(cur_slot) * kStageBBytes,
                    smem_base + kOffB1_0 + static_cast<uint32_t>(cur_slot) * kStageBBytes,
                    m_warp, n_warp, blk0, blk1);
                const float sfb0 = __ldg(sfb0_row + stage);
                const float sfb1 = __ldg(sfb1_row + stage);
                promote_stage_bk128<kBN, true>(
                    smem_base + kOffSfa0 + static_cast<uint32_t>(cur_slot) * kStageSfaBytes,
                    sfb0, sfb1, m_warp, blk0, blk1, acc0, acc1);

                if (stage + 1 < num_k_stages) {
                    qwen::moe_ptx::cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Write SwiGLU result into this sub-tile's disjoint [sub*32 .. sub*32+31] columns of s_epi_bf16.
            const int32_t c_sub = (sub << 5) + n_warp + tid_in_grp * 2;
            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                const int32_t r0 = m_warp + ma * 16 + group_id;
                const int32_t r1 = r0 + 8;
                if (r0 < tile.m_count) {
                    const uint16_t b0 = qwen::f32_to_bf16(qwen::silu(acc0[ma][0][0]) * acc1[ma][0][0]);
                    const uint16_t b1 = qwen::f32_to_bf16(qwen::silu(acc0[ma][0][1]) * acc1[ma][0][1]);
                    *reinterpret_cast<uint32_t*>(s_epi_bf16 + r0 * 128 + c_sub) =
                        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                }
                if (r1 < tile.m_count) {
                    const uint16_t b0 = qwen::f32_to_bf16(qwen::silu(acc0[ma][0][2]) * acc1[ma][0][2]);
                    const uint16_t b1 = qwen::f32_to_bf16(qwen::silu(acc0[ma][0][3]) * acc1[ma][0][3]);
                    *reinterpret_cast<uint32_t*>(s_epi_bf16 + r1 * 128 + c_sub) =
                        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                }
            }
            __syncthreads();
        }

        // Exact 1x128 FP8 E4M3 quantization matching moe_quant_1x128_fp8_kernel.
        for (int32_t r = warp; r < tile.m_count; r += 8) {
            const uint2 raw4 = *reinterpret_cast<const uint2*>(s_epi_bf16 + r * 128 + lane * 4);
            float vals[4];
            vals[0] = qwen::bf16_to_f32(static_cast<uint16_t>(raw4.x & 0xFFFFu));
            vals[1] = qwen::bf16_to_f32(static_cast<uint16_t>(raw4.x >> 16));
            vals[2] = qwen::bf16_to_f32(static_cast<uint16_t>(raw4.y & 0xFFFFu));
            vals[3] = qwen::bf16_to_f32(static_cast<uint16_t>(raw4.y >> 16));
            float local_amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])),
                                     fmaxf(fabsf(vals[2]), fabsf(vals[3])));
            const float amax = qwen::moe_ptx::warp_max(local_amax);
            const float scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
            const float inv_scale = 1.0f / scale;
            const int64_t g_row = static_cast<int64_t>(tile.m_start + r);
            if (lane == 0) {
                out_sf[g_row * n_blocks_128 + n_blk_idx] = scale;
            }
            const uint32_t packed =
                static_cast<uint32_t>(qwen::moe_ptx::f32_to_fp8_e4m3(vals[0] * inv_scale)) |
                (static_cast<uint32_t>(qwen::moe_ptx::f32_to_fp8_e4m3(vals[1] * inv_scale)) << 8) |
                (static_cast<uint32_t>(qwen::moe_ptx::f32_to_fp8_e4m3(vals[2] * inv_scale)) << 16) |
                (static_cast<uint32_t>(qwen::moe_ptx::f32_to_fp8_e4m3(vals[3] * inv_scale)) << 24);
            *reinterpret_cast<uint32_t*>(out_fp8 + g_row * N + n_base_128 + lane * 4) = packed;
        }
        __syncthreads();
    }
    qwen::moe_ptx::pdl_trigger();
}



// ---------------------------------------------------------------------------
// Host launch helpers
// ---------------------------------------------------------------------------

// Configure the kernel for >48 KiB dynamic shared memory once per device and
// request maximum shared-memory carveout. smem <= 48 KiB needs no attribute.
inline cudaError_t ensure_kernel_attributes(const void* fn, size_t smem_bytes) {
    if (smem_bytes <= kDefaultSmemLimitBytes) return cudaSuccess;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    struct Entry {
        int dev;
        const void* fn;
        size_t bytes;
    };
    static std::mutex mu;
    static std::array<Entry, 64> entries{};
    static size_t count = 0;
    {
        std::lock_guard<std::mutex> lock(mu);
        for (size_t i = 0; i < count; ++i) {
            if (entries[i].dev == dev && entries[i].fn == fn &&
                entries[i].bytes >= smem_bytes) {
                return cudaSuccess;
            }
        }
        err = cudaFuncSetAttribute(
            fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        if (err != cudaSuccess) return err;
        err = cudaFuncSetAttribute(
            fn, cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (err != cudaSuccess) return err;
        if (count < entries.size()) {
            entries[count++] = Entry{dev, fn, smem_bytes};
        }
    }
    return cudaSuccess;
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_pdl_kernel(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    Args... args
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (enable_pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem_bytes;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, kernel, args...);
    }
#else
    (void)enable_pdl;
#endif
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
}

template <typename WeightView>
inline cudaError_t validate_launch_args(
    const uint8_t* a_grouped,
    const float* sfa_grouped,
    const QwenMoeWorkTile* work_tiles,
    const int32_t* d_num_tiles,
    WeightView w_view,
    const float* out_f32,
    int32_t N,
    int32_t K
) {
    if (!a_grouped || !sfa_grouped || !work_tiles || !d_num_tiles || !out_f32) {
        return cudaErrorInvalidValue;
    }
    if (N <= 0 || K <= 0 || (N & 127) != 0 || (K & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(a_grouped) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(sfa_grouped) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_f32) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(work_tiles) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_num_tiles) & 3u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if constexpr (std::is_same_v<WeightView, ContiguousFp8Weights>) {
        if (!w_view.fp8 || !w_view.sf) return cudaErrorInvalidValue;
        if ((reinterpret_cast<uintptr_t>(w_view.fp8) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(w_view.sf) & 3u) != 0u ||
            (static_cast<uint64_t>(w_view.exp_w_stride) & 15ull) != 0ull) {
            return cudaErrorInvalidValue;
        }
    } else if constexpr (std::is_same_v<WeightView, PtrTableFp8Weights>) {
        if (!w_view.fp8_ptrs || !w_view.sf_ptrs) return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

inline cudaError_t sm_count_current_device(int32_t* out_sm_count) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    int count = 0;
    err = cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev);
    if (err != cudaSuccess) return err;
    *out_sm_count = (count > 0) ? static_cast<int32_t>(count) : 1;
    return cudaSuccess;
}

// Shared launcher for both FC1 and FC2 BM64 BK128 kernels.
// grid_cap > 0 caps the persistent CTA count (for example to
// min(persistent_ctas, max_tiles * n_tiles) as existing callers do); 0 derives
// an occupancy-based persistent grid from the active device.
template <int kBN, int kStages, bool kIsFc1, typename WeightView>
inline cudaError_t launch_bm64_bk128(
    const uint8_t* a_grouped,
    const float* sfa_grouped,
    const QwenMoeWorkTile* work_tiles,
    const int32_t* d_num_tiles,
    WeightView w_view,
    float* out_f32,
    int32_t N,
    int32_t K,
    cudaStream_t stream,
    bool enable_pdl,
    int32_t grid_cap
) {
    constexpr size_t kSmemBytes =
        moe_regime_b_bm64_bk128_smem_bytes<kBN, kStages, kIsFc1>();
    static_assert(kSmemBytes <= kSm120MaxOptinSmemBytes,
                  "BK128 BM64 SMEM exceeds the 101,376-byte SM120 opt-in limit");
    cudaError_t err = validate_launch_args(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_view, out_f32, N, K);
    if (err != cudaSuccess) return err;

    auto kernel =
        &moe_regime_b_bm64_bk128_kernel<kBN, kStages, kIsFc1, WeightView>;
    err = ensure_kernel_attributes(
        reinterpret_cast<const void*>(kernel), kSmemBytes);
    if (err != cudaSuccess) return err;

    int32_t sm_count = 1;
    err = sm_count_current_device(&sm_count);
    if (err != cudaSuccess) return err;

    int blocks_per_sm = 1;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, kernel, kThreads, kSmemBytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        blocks_per_sm = 1;
    }
    if (blocks_per_sm < 1) blocks_per_sm = 1;

    int32_t grid = sm_count * static_cast<int32_t>(blocks_per_sm);
    if (grid_cap > 0 && grid > grid_cap) grid = grid_cap;
    if (grid < 1) grid = 1;

    return launch_pdl_kernel(
        kernel,
        dim3(static_cast<unsigned int>(grid)),
        dim3(static_cast<unsigned int>(kThreads)),
        kSmemBytes,
        stream,
        enable_pdl,
        a_grouped, sfa_grouped, work_tiles, d_num_tiles,
        w_view, out_f32, N, K);
}

// FC1 (gate + up + SiLU multiply). Weight rows [0, N) are gate, [N, 2N) are
// up. Launch with N = inter, K = hidden, out_f32 = mid_f32 [rows, inter].
//
// Usage from the integrator (same arguments as the existing regime B launch):
//   cudaError_t lerr = qwen::moe::bk128::launch_fc1(
//       x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view, mid_f32,
//       inter, hidden, stream, enable_pdl);
//   // 2-stage alternative: qwen::moe::bk128::launch_fc1<2>(...);
// Default kStages = 3 (49,920 B dynamic SMEM, attribute auto-configured).
template <int kStages = 3, typename WeightView>
inline cudaError_t launch_fc1(
    const uint8_t* a_grouped,
    const float* sfa_grouped,
    const QwenMoeWorkTile* work_tiles,
    const int32_t* d_num_tiles,
    WeightView w_view,
    float* out_f32,
    int32_t N,
    int32_t K,
    cudaStream_t stream,
    bool enable_pdl,
    int32_t grid_cap = 0
) {
    static_assert(kStages == 2 || kStages == 3,
                  "BK128 BM64 supports 2 or 3 pipeline stages");
    return launch_bm64_bk128<32, kStages, true, WeightView>(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_view, out_f32,
        N, K, stream, enable_pdl, grid_cap);
}

// FC2 (down projection). Weight rows [0, N) are down outputs.
// Launch with N = hidden, K = inter, out_f32 = y_grouped_f32 [rows, hidden].
//
// Usage:
//   cudaError_t lerr = qwen::moe::bk128::launch_fc2(
//       mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32,
//       hidden, inter, stream, enable_pdl);
//   // 2-stage alternative: qwen::moe::bk128::launch_fc2<2>(...);
template <int kStages = 3, typename WeightView>
inline cudaError_t launch_fc2(
    const uint8_t* a_grouped,
    const float* sfa_grouped,
    const QwenMoeWorkTile* work_tiles,
    const int32_t* d_num_tiles,
    WeightView w_view,
    float* out_f32,
    int32_t N,
    int32_t K,
    cudaStream_t stream,
    bool enable_pdl,
    int32_t grid_cap = 0
) {
    static_assert(kStages == 2 || kStages == 3,
                  "BK128 BM64 supports 2 or 3 pipeline stages");
    return launch_bm64_bk128<64, kStages, false, WeightView>(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_view, out_f32,
        N, K, stream, enable_pdl, grid_cap);
}

// P4d-3stage: Exact bit-identical fused FC1 + SwiGLU + 1x128 FP8 quant using
// 3-stage cp.async pipeline (49,920 B SMEM, full 2 CTAs/SM).
// Holds all 4 sub-tiles' SwiGLU BF16x2 outputs in 16 uint32_t registers across
// sub=0..3, then reuses smem_raw as s_epi_bf16[64][128] (16 KiB << 49.9 KiB)
// for the exact warp-reduced 1x128 FP8 E4M3 quantization epilogue.
// Eliminates the 16 KiB epilogue SMEM overhead, unlocks kStages=3 overlap
// (cp_async_wait<1>), and removes 3 intra-tile __syncthreads() barriers.
template <typename WeightView>
__global__ void __launch_bounds__(kThreads, 2)
moe_regime_b_bm64_bk128_fc1_fused_quant_s3_kernel(
    const uint8_t* __restrict__ a_grouped,
    const float* __restrict__ sfa_grouped,
    const QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    WeightView w_view,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sf,
    int32_t N,
    int32_t K
) {
    constexpr int32_t kBN = 32;
    constexpr int32_t kStages = 3;
    constexpr size_t kPipeBytes =
        moe_regime_b_bm64_bk128_smem_bytes<kBN, kStages, true>();
    static_assert(kPipeBytes <= kSm120MaxOptinSmemBytes,
                  "BK128 fused-quant s3 SMEM exceeds SM120 opt-in limit");
    static_assert(kPipeBytes >= static_cast<size_t>(kBM) * 128u * sizeof(uint16_t),
                  "Pipeline SMEM must fit s_epi_bf16[64][128] on reuse");

    qwen::moe_ptx::pdl_wait();

    constexpr int32_t kWarpMAtoms = 2;
    constexpr int32_t kWarpsN = 4;
    constexpr int32_t kWarpCols = kBN / kWarpsN;   // 8
    constexpr int32_t kWarpNAtoms = 1;
    constexpr bool kUseCpAsyncB =
        std::is_same_v<WeightView, ContiguousFp8Weights>;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr uint32_t kStageABytes = static_cast<uint32_t>(kBM) * kBK;
    constexpr uint32_t kStageSfaBytes =
        static_cast<uint32_t>(kBM) * static_cast<uint32_t>(sizeof(float));
    constexpr uint32_t kStageBBytes = static_cast<uint32_t>(kBN) * kBK;
    constexpr uint32_t kOffA0 = 0u;
    constexpr uint32_t kOffSfa0 =
        kOffA0 + static_cast<uint32_t>(kStages) * kStageABytes;
    constexpr uint32_t kOffB0_0 =
        kOffSfa0 + static_cast<uint32_t>(kStages) * kStageSfaBytes;
    constexpr uint32_t kOffB1_0 =
        kOffB0_0 + static_cast<uint32_t>(kStages) * kStageBBytes;

    const uint32_t smem_base = qwen::moe_ptx::to_saddr(smem_raw);
    uint16_t* s_epi_bf16 = reinterpret_cast<uint16_t*>(smem_raw);

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_blocks_128 = N >> 7;
    const int32_t total_work = num_m_tiles * n_blocks_128;
    if (total_work <= 0) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp / kWarpsN;
    const int32_t warp_n = warp - warp_m * kWarpsN;
    const int32_t m_warp = warp_m * (16 * kWarpMAtoms);
    const int32_t n_warp = warp_n * kWarpCols;
    const int32_t group_id = lane >> 2;
    const int32_t tid_in_grp = lane & 3;
    const int32_t num_k_stages = K >> 7;

    constexpr int32_t kSwizzleM = 4;
    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x);
         work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        const int32_t mg = work_idx / (kSwizzleM * n_blocks_128);
        const int32_t rem = work_idx - mg * (kSwizzleM * n_blocks_128);
        const int32_t m_rem = num_m_tiles - mg * kSwizzleM;
        const int32_t grp_m = (m_rem < kSwizzleM) ? m_rem : kSwizzleM;
        const int32_t m_tile_idx = mg * kSwizzleM + (rem % grp_m);
        const int32_t n_blk_idx = rem / grp_m;
        const int32_t n_base_128 = n_blk_idx << 7;

        const QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const uint8_t* a_base =
            a_grouped + static_cast<size_t>(tile.m_start) * K;
        const float* sfa_base =
            sfa_grouped + static_cast<size_t>(tile.m_start) * num_k_stages;
        const uint8_t* w_exp = w_view.expert_fp8(tile.expert);
        const float* sf_exp = w_view.expert_sf(tile.expert);

        // Store all 4 sub-tiles' SwiGLU outputs in scalar regs (0 B stack frame!).
        uint32_t e0_00 = 0, e0_01 = 0, e0_10 = 0, e0_11 = 0;
        uint32_t e1_00 = 0, e1_01 = 0, e1_10 = 0, e1_11 = 0;
        uint32_t e2_00 = 0, e2_01 = 0, e2_10 = 0, e2_11 = 0;
        uint32_t e3_00 = 0, e3_01 = 0, e3_10 = 0, e3_11 = 0;

        #pragma unroll 1
        for (int32_t sub = 0; sub < 4; ++sub) {
            const int32_t n_base = n_base_128 + (sub << 5);
            const uint8_t* b0_base = w_exp + static_cast<size_t>(n_base) * K;
            const uint8_t* b1_base =
                w_exp + static_cast<size_t>(N + n_base) * K;
            const float* sfb0_row =
                sf_exp + static_cast<size_t>(n_base >> 7) * num_k_stages;
            const float* sfb1_row =
                sf_exp + static_cast<size_t>((N + n_base) >> 7) * num_k_stages;

            float acc0[kWarpMAtoms][kWarpNAtoms][4] = {};
            float acc1[kWarpMAtoms][kWarpNAtoms][4] = {};

            // Prime up to kStages - 1 = 2 stages before entering loop.
            const int32_t prime = (num_k_stages < (kStages - 1)) ? num_k_stages : (kStages - 1);
            for (int32_t p = 0; p < prime; ++p) {
                load_stage_bk128<kBN, true, kUseCpAsyncB>(
                    smem_base + kOffA0 + static_cast<uint32_t>(p) * kStageABytes,
                    smem_base + kOffSfa0 + static_cast<uint32_t>(p) * kStageSfaBytes,
                    smem_base + kOffB0_0 + static_cast<uint32_t>(p) * kStageBBytes,
                    smem_base + kOffB1_0 + static_cast<uint32_t>(p) * kStageBBytes,
                    a_base, sfa_base, b0_base, b1_base,
                    tile.m_count, p, K, num_k_stages);
                qwen::moe_ptx::cp_async_commit();
            }

            int32_t cur_slot = 0;
            int32_t nxt_slot = prime % kStages;
            for (int32_t stage = 0; stage < num_k_stages; ++stage) {
                const int32_t prefetch_stage = stage + prime;
                const bool do_prefetch = (prefetch_stage < num_k_stages);
                if (do_prefetch) {
                    load_stage_bk128<kBN, true, kUseCpAsyncB>(
                        smem_base + kOffA0 + static_cast<uint32_t>(nxt_slot) * kStageABytes,
                        smem_base + kOffSfa0 + static_cast<uint32_t>(nxt_slot) * kStageSfaBytes,
                        smem_base + kOffB0_0 + static_cast<uint32_t>(nxt_slot) * kStageBBytes,
                        smem_base + kOffB1_0 + static_cast<uint32_t>(nxt_slot) * kStageBBytes,
                        a_base, sfa_base, b0_base, b1_base,
                        tile.m_count, prefetch_stage, K, num_k_stages);
                    qwen::moe_ptx::cp_async_commit();
                }

                // Wait for the oldest in-flight stage to finish.
                if (do_prefetch) {
                    if (prime == 2) qwen::moe_ptx::cp_async_wait<2>();
                    else qwen::moe_ptx::cp_async_wait<1>();
                } else {
                    const int32_t rem_after = num_k_stages - 1 - stage;
                    if (rem_after <= 0) qwen::moe_ptx::cp_async_wait<0>();
                    else if (rem_after == 1) qwen::moe_ptx::cp_async_wait<1>();
                    else qwen::moe_ptx::cp_async_wait<2>();
                }
                __syncthreads();

                float blk0[kWarpMAtoms][kWarpNAtoms][4] = {};
                float blk1[kWarpMAtoms][kWarpNAtoms][4] = {};
                compute_stage_mma_bk128<kBN, true>(
                    smem_base + kOffA0 + static_cast<uint32_t>(cur_slot) * kStageABytes,
                    smem_base + kOffB0_0 + static_cast<uint32_t>(cur_slot) * kStageBBytes,
                    smem_base + kOffB1_0 + static_cast<uint32_t>(cur_slot) * kStageBBytes,
                    m_warp, n_warp, blk0, blk1);
                const float sfb0 = __ldg(sfb0_row + stage);
                const float sfb1 = __ldg(sfb1_row + stage);
                promote_stage_bk128<kBN, true>(
                    smem_base + kOffSfa0 + static_cast<uint32_t>(cur_slot) * kStageSfaBytes,
                    sfb0, sfb1, m_warp, blk0, blk1, acc0, acc1);

                __syncthreads();
                cur_slot = (cur_slot + 1 == kStages) ? 0 : (cur_slot + 1);
                nxt_slot = (nxt_slot + 1 == kStages) ? 0 : (nxt_slot + 1);
            }

            const uint32_t p00 = static_cast<uint32_t>(qwen::f32_to_bf16(qwen::silu(acc0[0][0][0]) * acc1[0][0][0])) |
                                 (static_cast<uint32_t>(qwen::f32_to_bf16(qwen::silu(acc0[0][0][1]) * acc1[0][0][1])) << 16);
            const uint32_t p01 = static_cast<uint32_t>(qwen::f32_to_bf16(qwen::silu(acc0[0][0][2]) * acc1[0][0][2])) |
                                 (static_cast<uint32_t>(qwen::f32_to_bf16(qwen::silu(acc0[0][0][3]) * acc1[0][0][3])) << 16);
            const uint32_t p10 = static_cast<uint32_t>(qwen::f32_to_bf16(qwen::silu(acc0[1][0][0]) * acc1[1][0][0])) |
                                 (static_cast<uint32_t>(qwen::f32_to_bf16(qwen::silu(acc0[1][0][1]) * acc1[1][0][1])) << 16);
            const uint32_t p11 = static_cast<uint32_t>(qwen::f32_to_bf16(qwen::silu(acc0[1][0][2]) * acc1[1][0][2])) |
                                 (static_cast<uint32_t>(qwen::f32_to_bf16(qwen::silu(acc0[1][0][3]) * acc1[1][0][3])) << 16);
            if (sub == 0) { e0_00 = p00; e0_01 = p01; e0_10 = p10; e0_11 = p11; }
            else if (sub == 1) { e1_00 = p00; e1_01 = p01; e1_10 = p10; e1_11 = p11; }
            else if (sub == 2) { e2_00 = p00; e2_01 = p01; e2_10 = p10; e2_11 = p11; }
            else { e3_00 = p00; e3_01 = p01; e3_10 = p10; e3_11 = p11; }
        }

        // All 4 sub-tiles finished and synced -> safe to reuse smem_raw as s_epi_bf16[64][128].
        {
            const int32_t c0 = n_warp + tid_in_grp * 2;
            const int32_t r0a = m_warp + group_id, r1a = r0a + 8;
            const int32_t r0b = m_warp + 16 + group_id, r1b = r0b + 8;
            if (r0a < tile.m_count) {
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r0a * 128 + c0)       = e0_00;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r0a * 128 + c0 + 32)  = e1_00;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r0a * 128 + c0 + 64)  = e2_00;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r0a * 128 + c0 + 96)  = e3_00;
            }
            if (r1a < tile.m_count) {
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r1a * 128 + c0)       = e0_01;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r1a * 128 + c0 + 32)  = e1_01;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r1a * 128 + c0 + 64)  = e2_01;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r1a * 128 + c0 + 96)  = e3_01;
            }
            if (r0b < tile.m_count) {
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r0b * 128 + c0)       = e0_10;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r0b * 128 + c0 + 32)  = e1_10;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r0b * 128 + c0 + 64)  = e2_10;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r0b * 128 + c0 + 96)  = e3_10;
            }
            if (r1b < tile.m_count) {
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r1b * 128 + c0)       = e0_11;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r1b * 128 + c0 + 32)  = e1_11;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r1b * 128 + c0 + 64)  = e2_11;
                *reinterpret_cast<uint32_t*>(s_epi_bf16 + r1b * 128 + c0 + 96)  = e3_11;
            }
        }
        __syncthreads();

        // Exact 1x128 FP8 E4M3 quantization matching moe_quant_1x128_fp8_kernel.
        for (int32_t r = warp; r < tile.m_count; r += 8) {
            const uint2 raw4 = *reinterpret_cast<const uint2*>(s_epi_bf16 + r * 128 + lane * 4);
            float vals[4];
            vals[0] = qwen::bf16_to_f32(static_cast<uint16_t>(raw4.x & 0xFFFFu));
            vals[1] = qwen::bf16_to_f32(static_cast<uint16_t>(raw4.x >> 16));
            vals[2] = qwen::bf16_to_f32(static_cast<uint16_t>(raw4.y & 0xFFFFu));
            vals[3] = qwen::bf16_to_f32(static_cast<uint16_t>(raw4.y >> 16));
            float local_amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])),
                                     fmaxf(fabsf(vals[2]), fabsf(vals[3])));
            const float amax = qwen::moe_ptx::warp_max(local_amax);
            const float scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
            const float inv_scale = 1.0f / scale;
            const int64_t g_row = static_cast<int64_t>(tile.m_start + r);
            if (lane == 0) {
                out_sf[g_row * n_blocks_128 + n_blk_idx] = scale;
            }
            const uint32_t packed =
                static_cast<uint32_t>(qwen::moe_ptx::f32_to_fp8_e4m3(vals[0] * inv_scale)) |
                (static_cast<uint32_t>(qwen::moe_ptx::f32_to_fp8_e4m3(vals[1] * inv_scale)) << 8) |
                (static_cast<uint32_t>(qwen::moe_ptx::f32_to_fp8_e4m3(vals[2] * inv_scale)) << 16) |
                (static_cast<uint32_t>(qwen::moe_ptx::f32_to_fp8_e4m3(vals[3] * inv_scale)) << 24);
            *reinterpret_cast<uint32_t*>(out_fp8 + g_row * N + n_base_128 + lane * 4) = packed;
        }
        __syncthreads();
    }
    qwen::moe_ptx::pdl_trigger();
}

template <typename WeightView>
inline cudaError_t launch_fc1_fused_quant_s3(
    const uint8_t* a_grouped,
    const float* sfa_grouped,
    const QwenMoeWorkTile* work_tiles,
    const int32_t* d_num_tiles,
    WeightView w_view,
    uint8_t* out_fp8,
    float* out_sf,
    int32_t N,
    int32_t K,
    cudaStream_t stream,
    bool enable_pdl,
    int32_t grid_cap = 0
) {
    if (!a_grouped || !sfa_grouped || !work_tiles || !d_num_tiles || !out_fp8 || !out_sf) {
        return cudaErrorInvalidValue;
    }
    if (N <= 0 || K <= 0 || (N & 127) != 0 || (K & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    constexpr size_t kSmem = moe_regime_b_bm64_bk128_smem_bytes<32, 3, true>();
    const void* fn = reinterpret_cast<const void*>(
        moe_regime_b_bm64_bk128_fc1_fused_quant_s3_kernel<WeightView>);
    cudaError_t err = ensure_kernel_attributes(fn, kSmem);
    if (err != cudaSuccess) return err;
    int dev = 0;
    int sm_count = 0;
    err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    if (err != cudaSuccess) return err;
    int32_t ctas = std::max<int32_t>(1, sm_count * 2);
    if (grid_cap > 0) ctas = std::min<int32_t>(ctas, grid_cap);
    return launch_pdl_kernel(
        moe_regime_b_bm64_bk128_fc1_fused_quant_s3_kernel<WeightView>,
        dim3(static_cast<unsigned int>(ctas)), dim3(kThreads), kSmem,
        stream, enable_pdl,
        a_grouped, sfa_grouped, work_tiles, d_num_tiles,
        w_view, out_fp8, out_sf, N, K);
}

template <typename WeightView>
inline cudaError_t launch_fc1_fused_quant(
    const uint8_t* a_grouped,
    const float* sfa_grouped,
    const QwenMoeWorkTile* work_tiles,
    const int32_t* d_num_tiles,
    WeightView w_view,
    uint8_t* out_fp8,
    float* out_sf,
    int32_t N,
    int32_t K,
    cudaStream_t stream,
    bool enable_pdl,
    int32_t grid_cap = 0
) {
    if (!a_grouped || !sfa_grouped || !work_tiles || !d_num_tiles || !out_fp8 || !out_sf) {
        return cudaErrorInvalidValue;
    }
    if (N <= 0 || K <= 0 || (N & 127) != 0 || (K & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    constexpr size_t kSmem = moe_regime_b_bm64_bk128_fc1_fused_quant_smem_bytes();
    const void* fn = reinterpret_cast<const void*>(
        moe_regime_b_bm64_bk128_fc1_fused_quant_kernel<WeightView>);
    cudaError_t err = ensure_kernel_attributes(fn, kSmem);
    if (err != cudaSuccess) return err;
    int dev = 0;
    int sm_count = 0;
    err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    if (err != cudaSuccess) return err;
    int32_t ctas = std::max<int32_t>(1, sm_count * 2);
    if (grid_cap > 0) ctas = std::min<int32_t>(ctas, grid_cap);
    return launch_pdl_kernel(
        moe_regime_b_bm64_bk128_fc1_fused_quant_kernel<WeightView>,
        dim3(static_cast<unsigned int>(ctas)), dim3(kThreads), kSmem,
        stream, enable_pdl,
        a_grouped, sfa_grouped, work_tiles, d_num_tiles,
        w_view, out_fp8, out_sf, N, K);
}
}  // namespace qwen::moe::bk128
