#pragma once

// ============================================================================
// Qwen4 opt-in research prototype: native SM120a MXFP8 grouped routed MoE GEMM
// ============================================================================
//
// STATUS: research header only. Nothing in this file is wired into production
// dispatch. It exists to pin down the MXFP8 tensor-core ABI, scale layout and
// a clean grouped-MoE kernel template before any runtime integration.
//
// Requires:
//   * NVIDIA Blackwell SM120a (RTX 50xx / SM120a), CUDA >= 12.8 (PTX 8.7+).
//   * Compile with explicit arch-specific target, e.g.
//       nvcc -std=c++17 -O3 -gencode=arch=compute_120a,code=sm_120a ...
//     (-arch=sm_120a alone has been observed to fail in ptxas for block-scaled
//     MMA; use -gencode or an explicit ptxas -arch=sm_120a pass.)
//
// Data format (MXFP8, OCP MX):
//   * weights / activations: E4M3 (uint8 bytes), row-major [rows, K].
//   * scale factors: UE8M0, 1 byte per 32 K elements (block K = 32):
//       scale_value(byte b) = 2^(b - 127), b in [0, 254] finite.
//       b == 255 (NaN/Inf) is never produced by scripts/convert_mxfp8.py and
//       must be rejected when loading scales.
//   * weight scale storage: row-major [rows, K/32] uint8 UE8M0, i.e.
//       sf[row][k_block], k_block = k / 32, contiguous along K.
//   * K must be a positive multiple of 32 (the MMA and scale blocks are 32).
//   * Routed-expert FC1 weights stack gate then up in one matrix:
//       E4M3 [2*I, H], scales [2*I, H/32] (rows 0..I-1 = gate, I..2I-1 = up).
//     FC2 weights are E4M3 [H, I], scales [H, I/32].
//
// PTX instruction (from NVIDIA CUTLASS cute/arch/mma_sm120.hpp
// SM120::BLOCKSCALED::SM120_16x8x32_TN_VS<float_e4m3_t, float_e4m3_t, float,
// float_ue8m0_t, 32> and PTX ISA 9.7.16.3 / 9.7.16.5.14):
//
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col
//       .f32.e4m3.e4m3.f32.ue8m0
//     {d0,d1,d2,d3},          // 4 x f32 accumulator/output
//     {a0,a1,a2,a3},          // 4 x u32: A fragment, 16 row-major E4M3 bytes/thread
//     {b0,b1},                // 2 x u32: B fragment, 8 E4M3 bytes/thread
//     {c0,c1,c2,c3},          // 4 x f32 accumulator/input
//     {sfa}, {bidA, tidA},    // 1 x u32 SFA scale register + 2 x u16 selectors
//     {sfb}, {bidB, tidB};    // 1 x u32 SFB scale register + 2 x u16 selectors
//
// Fragment / scale layout (m16n8k32.row.col, lane = threadIdx.x & 31,
// group = lane >> 2 in [0,7], tid_in_grp = lane & 3 in [0,3]):
//   A (M16 x K32 row-major, 4 E4M3 bytes per reg):
//     a0 = A[group+0, tid_in_grp*4 + 0..3]      (K bytes  0..15)
//     a1 = A[group+8, tid_in_grp*4 + 0..3]
//     a2 = A[group+0, 16 + tid_in_grp*4 + 0..3] (K bytes 16..31)
//     a3 = A[group+8, 16 + tid_in_grp*4 + 0..3]
//   B (K32 x N8 col-major, stored row-major as weights [N, K]):
//     b0 = B[k=tid_in_grp*4 + 0..3, n=group]    (weights[n=group, K bytes 0..15])
//     b1 = B[k=16+tid_in_grp*4 + 0..3, n=group] (weights[n=group, K bytes 16..31])
//   C/D (row-major M16 x N8, 4 f32 per thread):
//     d0 = D[group+0, tid_in_grp*2 + 0]
//     d1 = D[group+0, tid_in_grp*2 + 1]
//     d2 = D[group+8, tid_in_grp*2 + 0]
//     d3 = D[group+8, tid_in_grp*2 + 1]
//
// Scale-factor register layout with tidA = 0, tidB = 0 (PTX 9.7.16.3 +
// CUTLASS mma_traits_sm120.hpp SFALayout / SFBLayout):
//   * SFA: lanes with lane % 4 == 0 provide SF for row = lane >> 2 (rows 0..7)
//          and lanes with lane % 4 == 1 provide SF for row = 8 + (lane >> 2)
//          (rows 8..15). Lanes lane % 4 in {2,3} are ignored (duplicates are
//          harmless). For a lane, the row it should hold is:
//            sfa_row(lane) = ((lane & 1) << 3) | (lane >> 2).
//   * SFB: lanes with lane % 4 == 0 provide SF for col = lane >> 2 (cols 0..7);
//          other lanes in the quad are ignored. For a lane:
//            sfb_col(lane) = lane >> 2.
//   * scale_vec::1X consumes exactly ONE byte from the selected lane's u32
//     scale register: byte index = byte-id (bidA / bidB in 0..3). Only threads
//     selected by tidA / tidB and lane%4 contribute.
//   * Packing trick used below: a single u32 per (row, K-stage) holds the four
//     UE8M0 scale bytes for four consecutive 32-K blocks (byte t = scale for
//     K block t). Issue four m16n8k32 MMAs for a 128-K stage using the same
//     sfa/sfb registers and bidA = bidB = t for t = 0..3. This needs zero
//     extra scale loads/shuffles per 128-K stage. Runtime bid values are
//     allowed: PTX accepts .u16 registers in the {bidA, tidA} tuple (the
//     generated PTX uses "h" operands for all four selectors).
//
// Shared-memory tile layout (kBK in {32,64,128} bytes = K elements per stage):
//   * A / B data rows use stride kBK + 16 bytes (16-byte aligned). The +16B
//     pad rotates each row by 4 banks (4 words), making ldmatrix.x4 A loads
//     and direct ld.shared.u32 B loads bank-conflict-free for kBK=128 (144 B).
//   * SFA/SFB scales use [row] -> one u32 (4 UE8M0 bytes) per row per stage:
//     [kBK/32 stage scale bytes in LE byte order, unused high bytes 0].
//     The u32 row layout is naturally broadcast/conflict-free for the lane
//     mapping above.
//   * Two-stage cp.async pipeline (kMxfp8PipelineStages = 2). Dynamic shared
//     memory bytes = mxfp8_smem_bytes<kBM,kBN,kBK,kIsFc1>(); callers must
//     call cudaFuncSetAttribute(MaxDynamicSharedMemorySize, ...) when > 48 KiB.
//
// Grouped work-tile conventions (reused from qwen_moe_fp8.cuh):
//   * qwen::moe::QwenMoeWorkTile{expert, m_start, m_count, _pad} describes one
//     contiguous M-tile of already grouped activation rows (A rows
//     [m_start, m_start + m_count)).
//   * Persistent grid-stride over work tiles * N tiles with the same 4-row
//     M-swizzle, and PDL wait/trigger helpers (qwen::moe_ptx::pdl_wait /
//     pdl_trigger).
//   * FC1 epilogue computes silu(gate) * up and writes [total_pairs, I] FP32.
//     FC2 writes [total_pairs, H] FP32. Scatter/combine into token outputs is
//     intentionally left to the existing MoE epilogue kernels.
//   * Requirement: K > 0, K % 32 == 0, K/32 scale columns. The kernel also
//     tolerates K not divisible by kBK (zero-filled tail K chunks and zero
//     scale bytes), and N not divisible by kBN (bounds-checked B loads and
//     epilogue stores).
// ============================================================================

#include "qwen_common.cuh"
#include "qwen_moe_fp8.cuh"

#include <cstdint>
#include <type_traits>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__))
#  define QWEN_MXFP8_SM120A_HW 1
#else
#  define QWEN_MXFP8_SM120A_HW 0
#endif

namespace qwen_moe_mxfp8 {

using qwen::moe::QwenMoeWorkTile;

constexpr int32_t kMxfp8MmaM = 16;
constexpr int32_t kMxfp8MmaN = 8;
constexpr int32_t kMxfp8MmaK = 32;
constexpr int32_t kMxfp8BlockK = 32;
constexpr int32_t kMxfp8BlocksPerU32 = 4;
constexpr int32_t kMxfp8PipelineStages = 2;
constexpr int32_t kMxfp8SmemPad = 16;
constexpr size_t kMxfp8Sm120MaxSmemBytes = 101376u;

// ---------------------------------------------------------------------------
// Native SM120a block-scaled MMA: MXFP8 (E4M3 x E4M3, UE8M0 per 32 K)
// ---------------------------------------------------------------------------
// d = a * sfa * b * sfb + c, one 16x8x32 tile. Operand order matches CUTLASS
// SM120::BLOCKSCALED::SM120_16x8x32_TN_VS<float_e4m3_t, float_e4m3_t, float,
// float_ue8m0_t, 32>::fma (20 PTX operands).
__device__ __forceinline__ void mma_m16n8k32_mxfp8(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4],
    uint32_t sfa,
    uint32_t sfb,
    uint16_t bid_a = 0,
    uint16_t tid_a = 0,
    uint16_t bid_b = 0,
    uint16_t tid_b = 0
) {
#if QWEN_MXFP8_SM120A_HW
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(bid_a), "h"(tid_a),
          "r"(sfb), "h"(bid_b), "h"(tid_b));
#else
    (void)a; (void)b; (void)sfa; (void)sfb;
    (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

// Single 32-K MMA using byte k_byte of the packed 4-K-block scale registers.
__device__ __forceinline__ void mxfp8_mma_k32(
    float (&acc)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sfa4,
    uint32_t sfb4,
    uint16_t k_block_in_stage
) {
    mma_m16n8k32_mxfp8(
        acc, a, b, acc, sfa4, sfb4,
        k_block_in_stage, 0, k_block_in_stage, 0);
}

// Lane -> row / column mapping for tidA = tidB = 0 (see layout comment above).
__device__ __forceinline__ int32_t mxfp8_sfa_row(int32_t lane) {
    return ((lane & 1) << 3) | (lane >> 2);
}

__device__ __forceinline__ int32_t mxfp8_sfb_col(int32_t lane) {
    return lane >> 2;
}

// Load one row's four UE8M0 scale bytes for the 4 K-blocks starting at kb0.
// Out-of-range blocks (and rows handled by the caller) are zero-filled; byte 0
// means 2^-127 (finite) and pairs with zero-filled data.
__device__ __forceinline__ uint32_t mxfp8_load_scale4(
    const uint8_t* __restrict__ sf_row,
    int32_t kb0,
    int32_t k_blocks
) {
    uint32_t packed = 0u;
    #pragma unroll
    for (int32_t t = 0; t < kMxfp8BlocksPerU32; ++t) {
        const int32_t kb = kb0 + t;
        const uint32_t byte = (kb < k_blocks) ? static_cast<uint32_t>(__ldg(sf_row + kb)) : 0u;
        packed |= byte << (t * 8);
    }
    return packed;
}

// Weight views mirror ContiguousFp8Weights / PtrTableFp8Weights in
// qwen_moe_fp8.cuh. Per expert:
//   e4m3: [N, K] row-major E4M3 (FC1: [2N, K] gate rows then up rows)
//   sf:   [N, K/32] row-major UE8M0 (FC1: [2N, K/32])
struct ContiguousMxfp8Weights {
    const uint8_t* e4m3;
    const uint8_t* sf;
    int64_t exp_w_stride;   // bytes per expert = N*K (FC1: 2*N*K)
    int64_t exp_sf_stride;  // bytes per expert = N*(K/32) (FC1: 2*N*(K/32))
    int32_t sf_k_blocks;    // K/32

    __device__ __forceinline__ const uint8_t* expert_e4m3(int32_t e) const {
        return e4m3 + static_cast<int64_t>(e) * exp_w_stride;
    }
    __device__ __forceinline__ const uint8_t* expert_sf(int32_t e) const {
        return sf + static_cast<int64_t>(e) * exp_sf_stride;
    }
};

struct PtrTableMxfp8Weights {
    const uint8_t* const* e4m3_ptrs;
    const uint8_t* const* sf_ptrs;
    int32_t sf_k_blocks;    // K/32

    __device__ __forceinline__ const uint8_t* expert_e4m3(int32_t e) const {
        return qwen::moe_ptx::ldg_ptr(e4m3_ptrs, e);
    }
    __device__ __forceinline__ const uint8_t* expert_sf(int32_t e) const {
        return qwen::moe_ptx::ldg_ptr(sf_ptrs, e);
    }
};

// ---------------------------------------------------------------------------
// Shared-memory layout (two cp.async stages, dynamic SMEM)
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kBK, bool kIsFc1>
struct Mxfp8SmemLayout {
    static_assert(kBM == 32 || kBM == 64 || kBM == 128, "kBM must be 32, 64, or 128");
    static_assert(kBN == 32 || kBN == 64 || kBN == 128, "kBN must be 32, 64, or 128");
    static_assert(kBK == 32 || kBK == 64 || kBK == 128, "kBK must be 32, 64, or 128");

    static constexpr int32_t kDataStride = kBK + kMxfp8SmemPad;  // 16B pad = 4-bank row rotation
    static constexpr size_t kABytes = static_cast<size_t>(kBM) * kDataStride;
    static constexpr size_t kSfaBytes = static_cast<size_t>(kBM) * sizeof(uint32_t);
    static constexpr size_t kBBytes = static_cast<size_t>(kBN) * kDataStride;
    static constexpr size_t kSfbBytes = static_cast<size_t>(kBN) * sizeof(uint32_t);

    static constexpr size_t kOffA = 0u;
    static constexpr size_t kOffSfa = kOffA + kABytes;
    static constexpr size_t kOffB0 = kOffSfa + kSfaBytes;
    static constexpr size_t kOffSfb0 = kOffB0 + kBBytes;
    static constexpr size_t kOffB1 = kOffSfb0 + kSfbBytes;
    static constexpr size_t kOffSfb1 = kOffB1 + (kIsFc1 ? kBBytes : 0u);
    static constexpr size_t kStageBytes = kOffSfb1 + (kIsFc1 ? kSfbBytes : 0u);
    static constexpr size_t kTotalBytes = kMxfp8PipelineStages * kStageBytes;
};

template <int kBM, int kBN, int kBK, bool kIsFc1>
constexpr size_t mxfp8_smem_bytes() {
    static_assert(
        Mxfp8SmemLayout<kBM, kBN, kBK, kIsFc1>::kTotalBytes <= kMxfp8Sm120MaxSmemBytes,
        "MXFP8 MoE tile SMEM exceeds SM120 101,376 B ceiling");
    return Mxfp8SmemLayout<kBM, kBN, kBK, kIsFc1>::kTotalBytes;
}

// Compile-time sanity checks for representative tile configurations.
static_assert(mxfp8_smem_bytes<32, 64, 128, true>() <= kMxfp8Sm120MaxSmemBytes, "bad SMEM");
static_assert(mxfp8_smem_bytes<64, 64, 128, true>() <= kMxfp8Sm120MaxSmemBytes, "bad SMEM");
static_assert(mxfp8_smem_bytes<128, 128, 64, true>() <= kMxfp8Sm120MaxSmemBytes, "bad SMEM");

// ---------------------------------------------------------------------------
// SMEM fragment loads (m16n8k32.row.col fragment layout)
// ---------------------------------------------------------------------------
// Loads a 16x32-byte A tile starting at (m_atom_row, k_byte_off) with
// ldmatrix.x4 -> registers {a0,a1,a2,a3} in the layout documented above.
template <int kAStride>
__device__ __forceinline__ void mxfp8_load_a_frag(
    const uint8_t* smem_a,
    int32_t m_atom_row,
    int32_t k_byte_off,
    uint32_t (&a)[4]
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const int32_t row = m_atom_row + ((mat_id & 1) << 3) + row_in_mat;
    const int32_t col = k_byte_off + ((mat_id >> 1) << 4);
    const uint32_t saddr = qwen::moe_ptx::to_saddr(smem_a + row * kAStride + col);
    qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(a, saddr);
}

// Loads the B fragment for one 8-column x 32-K block from row-major weights
// SMEM [N, stride]: b0 = K bytes 0..15, b1 = K bytes 16..31.
template <int kBStride>
__device__ __forceinline__ void mxfp8_load_b_frag(
    const uint8_t* smem_b,
    int32_t n_atom_col,
    int32_t k_byte_off,
    uint32_t (&b)[2]
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t group_id = lane >> 2;
    const int32_t tid_in_grp = lane & 3;
    const int32_t row = n_atom_col + group_id;
    const uint32_t saddr = qwen::moe_ptx::to_saddr(
        smem_b + row * kBStride + k_byte_off + (tid_in_grp << 2));
    b[0] = qwen::moe_ptx::ld_shared_u32(saddr);
    b[1] = qwen::moe_ptx::ld_shared_u32(saddr + 16u);
}

// ---------------------------------------------------------------------------
// Stage loader: cp.async A/B tiles + packed UE8M0 scales (4 blocks/row)
// ---------------------------------------------------------------------------
// A and B 16-byte chunks are copied when in-range; out-of-range rows/columns/K
// tails are zero-filled. Scale rows out of range or past K/32 are zero-filled.
template <int kBM, int kBN, int kBK, bool kIsFc1, int kDataStride>
__device__ __forceinline__ void mxfp8_load_stage_async(
    uint32_t sA,
    uint32_t sSfa,
    uint32_t sB0,
    uint32_t sSfb0,
    uint32_t sB1,
    uint32_t sSfb1,
    const uint8_t* __restrict__ a_base,
    const uint8_t* __restrict__ a_sf_base,
    const uint8_t* __restrict__ b0_base,
    const uint8_t* __restrict__ b0_sf_base,
    const uint8_t* __restrict__ b1_base,
    const uint8_t* __restrict__ b1_sf_base,
    int32_t m_cnt,
    int32_t n_base,
    int32_t N,
    int32_t k_stage,
    int32_t K,
    int32_t k_blocks
) {
    static_assert(kBK == 32 || kBK == 64 || kBK == 128, "kBK must be 32, 64, or 128");
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    constexpr int32_t kChunksPerRow = kBK / 16;
    const int32_t k_base = k_stage * kBK;
    const int32_t kb0 = k_stage * (kBK / 32);

    constexpr int32_t kAChunks = kBM * kChunksPerRow;
    for (int32_t idx = tid; idx < kAChunks; idx += 256) {
        const int32_t r = idx / kChunksPerRow;
        const int32_t c16 = (idx - r * kChunksPerRow) * 16;
        const int32_t k_abs = k_base + c16;
        const uint32_t dst = sA + static_cast<uint32_t>(r * kDataStride + c16);
        if (r < m_cnt && k_abs < K) {
            qwen::moe_ptx::cp_async_16_l2_256b_saddr(
                dst, a_base + static_cast<int64_t>(r) * K + k_abs);
        } else {
            #pragma unroll
            for (int32_t q = 0; q < 4; ++q) {
                qwen::moe_ptx::st_shared_u32(dst + static_cast<uint32_t>(q * 4), 0u);
            }
        }
    }

    constexpr int32_t kBChunks = kBN * kChunksPerRow;
    for (int32_t idx = tid; idx < kBChunks; idx += 256) {
        const int32_t r = idx / kChunksPerRow;
        const int32_t c16 = (idx - r * kChunksPerRow) * 16;
        const int32_t k_abs = k_base + c16;
        const bool in_n = (n_base + r) < N;
        const uint32_t dst0 = sB0 + static_cast<uint32_t>(r * kDataStride + c16);
        if (in_n && k_abs < K) {
            qwen::moe_ptx::cp_async_16_l2_256b_saddr(
                dst0, b0_base + static_cast<int64_t>(r) * K + k_abs);
        } else {
            #pragma unroll
            for (int32_t q = 0; q < 4; ++q) {
                qwen::moe_ptx::st_shared_u32(dst0 + static_cast<uint32_t>(q * 4), 0u);
            }
        }
        if constexpr (kIsFc1) {
            const uint32_t dst1 = sB1 + static_cast<uint32_t>(r * kDataStride + c16);
            if (in_n && k_abs < K) {
                qwen::moe_ptx::cp_async_16_l2_256b_saddr(
                    dst1, b1_base + static_cast<int64_t>(r) * K + k_abs);
            } else {
                #pragma unroll
                for (int32_t q = 0; q < 4; ++q) {
                    qwen::moe_ptx::st_shared_u32(dst1 + static_cast<uint32_t>(q * 4), 0u);
                }
            }
        }
    }

    // SFA rows [0, kBM), SFB0 rows [kBM, kBM+kBN), SFB1 rows [.., +kBN).
    constexpr int32_t kScaleTasks = kBM + kBN + (kIsFc1 ? kBN : 0);
    for (int32_t task = tid; task < kScaleTasks; task += 256) {
        if (task < kBM) {
            const int32_t r = task;
            const uint32_t packed = (r < m_cnt)
                ? mxfp8_load_scale4(a_sf_base + static_cast<int64_t>(r) * k_blocks, kb0, k_blocks)
                : 0u;
            qwen::moe_ptx::st_shared_u32(sSfa + static_cast<uint32_t>(r * 4), packed);
        } else if (task < kBM + kBN) {
            const int32_t r = task - kBM;
            const uint32_t packed = ((n_base + r) < N)
                ? mxfp8_load_scale4(b0_sf_base + static_cast<int64_t>(r) * k_blocks, kb0, k_blocks)
                : 0u;
            qwen::moe_ptx::st_shared_u32(sSfb0 + static_cast<uint32_t>(r * 4), packed);
        } else if constexpr (kIsFc1) {
            const int32_t r = task - kBM - kBN;
            const uint32_t packed = ((n_base + r) < N)
                ? mxfp8_load_scale4(b1_sf_base + static_cast<int64_t>(r) * k_blocks, kb0, k_blocks)
                : 0u;
            qwen::moe_ptx::st_shared_u32(sSfb1 + static_cast<uint32_t>(r * 4), packed);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage compute: kBK/32 native block-scaled MMAs per warp tile
// ---------------------------------------------------------------------------
template <int kWarpMAtoms, int kWarpNAtoms, int kBK, bool kIsFc1, int kDataStride>
__device__ __forceinline__ void mxfp8_compute_stage(
    const uint8_t* smem_a,
    const uint8_t* smem_sfa,
    const uint8_t* smem_b0,
    const uint8_t* smem_sfb0,
    const uint8_t* smem_b1,
    const uint8_t* smem_sfb1,
    int32_t m_warp,
    int32_t n_warp,
    float (&acc0)[kWarpMAtoms][kWarpNAtoms][4],
    float (&acc1)[kWarpMAtoms][kWarpNAtoms][4]
) {
    static_assert(kBK == 32 || kBK == 64 || kBK == 128, "kBK must be 32, 64, or 128");
    constexpr int32_t kKTiles = kBK / 32;
    static_assert(kKTiles <= kMxfp8BlocksPerU32, "one scale u32 holds at most 4 K-blocks");
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t sfa_row = mxfp8_sfa_row(lane);
    const int32_t sfb_col = mxfp8_sfb_col(lane);

    const uint32_t sfa_base_addr = qwen::moe_ptx::to_saddr(smem_sfa);
    const uint32_t sfb0_base_addr = qwen::moe_ptx::to_saddr(smem_sfb0);
    const uint32_t sfb1_base_addr = kIsFc1 ? qwen::moe_ptx::to_saddr(smem_sfb1) : 0u;

    #pragma unroll
    for (int32_t ma = 0; ma < kWarpMAtoms; ++ma) {
        const int32_t m_atom = m_warp + ma * 16;
        uint32_t a_frag[kKTiles][4];
        #pragma unroll
        for (int32_t t = 0; t < kKTiles; ++t) {
            mxfp8_load_a_frag<kDataStride>(smem_a, m_atom, t * 32, a_frag[t]);
        }
        const uint32_t sfa4 = qwen::moe_ptx::ld_shared_u32(
            sfa_base_addr + static_cast<uint32_t>((m_atom + sfa_row) * 4));

        #pragma unroll
        for (int32_t na = 0; na < kWarpNAtoms; ++na) {
            const int32_t n_atom = n_warp + na * 8;
            const uint32_t sfb0 = qwen::moe_ptx::ld_shared_u32(
                sfb0_base_addr + static_cast<uint32_t>((n_atom + sfb_col) * 4));
            uint32_t sfb1 = 0u;
            if constexpr (kIsFc1) {
                sfb1 = qwen::moe_ptx::ld_shared_u32(
                    sfb1_base_addr + static_cast<uint32_t>((n_atom + sfb_col) * 4));
            }
            #pragma unroll
            for (int32_t t = 0; t < kKTiles; ++t) {
                uint32_t b0[2];
                mxfp8_load_b_frag<kDataStride>(smem_b0, n_atom, t * 32, b0);
                mxfp8_mma_k32(
                    acc0[ma][na], a_frag[t], b0, sfa4, sfb0, static_cast<uint16_t>(t));
                if constexpr (kIsFc1) {
                    uint32_t b1[2];
                    mxfp8_load_b_frag<kDataStride>(smem_b1, n_atom, t * 32, b1);
                    mxfp8_mma_k32(
                        acc1[ma][na], a_frag[t], b1, sfa4, sfb1, static_cast<uint16_t>(t));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Grouped routed-MoE MXFP8 GEMM template (research prototype, not dispatched)
// ---------------------------------------------------------------------------
// 256 threads (8 warps), 2-stage cp.async pipeline, persistent grid over all
// (m_tile, n_tile) pairs with the local 4-row M-swizzle.
//
// A:   [total_pairs, K] E4M3 row-major, already grouped by work-tile order.
//      [total_pairs, K/32] UE8M0 row-major scale companion.
// B:   WeightView per expert: E4M3 [N,K] (FC1: [2N,K], gate then up) and
//      UE8M0 [N,K/32] (FC1: [2N,K/32]).
// Out: FC1 -> [total_pairs, N] FP32 silu(gate)*up; FC2 -> [total_pairs, N] FP32.
//
// Host must pass dynamic SMEM = mxfp8_smem_bytes<kBM,kBN,kBK,kIsFc1>() and call
// cudaFuncSetAttribute when that exceeds 48 KiB.
template <int kBM, int kBN, int kBK, bool kIsFc1, typename WeightView>
__global__ void __launch_bounds__(256, 2) moe_mxfp8_sm120_tc_gemm_kernel(
    const uint8_t* __restrict__ a_grouped,
    const uint8_t* __restrict__ a_sf_grouped,
    const qwen::moe::QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    WeightView w_view,
    float* __restrict__ out_f32,
    int32_t N,
    int32_t K
) {
    static_assert(kBM == 32 || kBM == 64 || kBM == 128, "kBM must be 32, 64, or 128");
    static_assert(kBN == 32 || kBN == 64 || kBN == 128, "kBN must be 32, 64, or 128");
    static_assert(kBK == 32 || kBK == 64 || kBK == 128, "kBK must be 32, 64, or 128");
    using Layout = Mxfp8SmemLayout<kBM, kBN, kBK, kIsFc1>;
    static_assert(Layout::kTotalBytes <= kMxfp8Sm120MaxSmemBytes,
                  "SMEM exceeds SM120 101,376 B ceiling");

    constexpr int32_t kWarpMAtoms = (kBM == 32) ? 1 : 2;
    constexpr int32_t kWarpsM = kBM / (16 * kWarpMAtoms);
    constexpr int32_t kWarpsN = 8 / kWarpsM;
    constexpr int32_t kWarpCols = kBN / kWarpsN;
    constexpr int32_t kWarpNAtoms = kWarpCols / 8;
    static_assert(kWarpsM * kWarpsN == 8, "8 warps must cover the tile");
    static_assert(kWarpCols >= 8 && (kWarpCols % 8) == 0, "kBN must be divisible by 8*kWarpsN");
    static_assert(kWarpNAtoms >= 1, "at least one N atom per warp");

    qwen::moe_ptx::pdl_wait();
    if (K <= 0 || (K & 31) != 0 || N <= 0) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_tiles = (N + kBN - 1) / kBN;
    const int32_t total_work = num_m_tiles * n_tiles;
    if (total_work <= 0) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    extern __shared__ __align__(16) uint8_t smem_raw[];
    const uint32_t smem_base = qwen::moe_ptx::to_saddr(smem_raw);

    uint32_t sA[kMxfp8PipelineStages], sSfa[kMxfp8PipelineStages];
    uint32_t sB0[kMxfp8PipelineStages], sSfb0[kMxfp8PipelineStages];
    uint32_t sB1[kMxfp8PipelineStages], sSfb1[kMxfp8PipelineStages];
    const uint8_t* pA[kMxfp8PipelineStages];
    const uint8_t* pSfa[kMxfp8PipelineStages];
    const uint8_t* pB0[kMxfp8PipelineStages];
    const uint8_t* pSfb0[kMxfp8PipelineStages];
    const uint8_t* pB1[kMxfp8PipelineStages];
    const uint8_t* pSfb1[kMxfp8PipelineStages];
    #pragma unroll
    for (int32_t s = 0; s < kMxfp8PipelineStages; ++s) {
        const size_t base = static_cast<size_t>(s) * Layout::kStageBytes;
        sA[s] = smem_base + static_cast<uint32_t>(base + Layout::kOffA);
        sSfa[s] = smem_base + static_cast<uint32_t>(base + Layout::kOffSfa);
        sB0[s] = smem_base + static_cast<uint32_t>(base + Layout::kOffB0);
        sSfb0[s] = smem_base + static_cast<uint32_t>(base + Layout::kOffSfb0);
        sB1[s] = smem_base + static_cast<uint32_t>(base + Layout::kOffB1);
        sSfb1[s] = smem_base + static_cast<uint32_t>(base + Layout::kOffSfb1);
        pA[s] = smem_raw + base + Layout::kOffA;
        pSfa[s] = smem_raw + base + Layout::kOffSfa;
        pB0[s] = smem_raw + base + Layout::kOffB0;
        pSfb0[s] = smem_raw + base + Layout::kOffSfb0;
        pB1[s] = smem_raw + base + Layout::kOffB1;
        pSfb1[s] = smem_raw + base + Layout::kOffSfb1;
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
    const int32_t num_k_stages = (K + kBK - 1) / kBK;
    const int32_t k_blocks = K / 32;

    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x); work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        constexpr int32_t kSwizzleM = 4;
        const int32_t mg = work_idx / (kSwizzleM * n_tiles);
        const int32_t rem = work_idx - mg * (kSwizzleM * n_tiles);
        const int32_t m_group_rem = num_m_tiles - mg * kSwizzleM;
        const int32_t m_group_len = (kSwizzleM < m_group_rem) ? kSwizzleM : m_group_rem;
        const int32_t n_tile_idx = rem / m_group_len;
        const int32_t m_tile_idx = mg * kSwizzleM + (rem - n_tile_idx * m_group_len);
        const qwen::moe::QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t n_base = n_tile_idx * kBN;

        const uint8_t* a_base = a_grouped + static_cast<int64_t>(tile.m_start) * K;
        const uint8_t* a_sf_base = a_sf_grouped + static_cast<int64_t>(tile.m_start) * k_blocks;
        const uint8_t* w_exp = w_view.expert_e4m3(tile.expert);
        const uint8_t* sf_exp = w_view.expert_sf(tile.expert);
        const uint8_t* b0_base = w_exp + static_cast<int64_t>(n_base) * K;
        const uint8_t* b0_sf_base = sf_exp + static_cast<int64_t>(n_base) * k_blocks;
        const uint8_t* b1_base = kIsFc1
            ? (w_exp + static_cast<int64_t>(N + n_base) * K) : nullptr;
        const uint8_t* b1_sf_base = kIsFc1
            ? (sf_exp + static_cast<int64_t>(N + n_base) * k_blocks) : nullptr;

        float acc0[kWarpMAtoms][kWarpNAtoms][4] = {};
        float acc1[kWarpMAtoms][kWarpNAtoms][4] = {};

        mxfp8_load_stage_async<kBM, kBN, kBK, kIsFc1, Layout::kDataStride>(
            sA[0], sSfa[0], sB0[0], sSfb0[0], sB1[0], sSfb1[0],
            a_base, a_sf_base, b0_base, b0_sf_base, b1_base, b1_sf_base,
            tile.m_count, n_base, N, 0, K, k_blocks);
        qwen::moe_ptx::cp_async_commit();
        if (num_k_stages > 1) {
            mxfp8_load_stage_async<kBM, kBN, kBK, kIsFc1, Layout::kDataStride>(
                sA[1], sSfa[1], sB0[1], sSfb0[1], sB1[1], sSfb1[1],
                a_base, a_sf_base, b0_base, b0_sf_base, b1_base, b1_sf_base,
                tile.m_count, n_base, N, 1, K, k_blocks);
            qwen::moe_ptx::cp_async_commit();
            qwen::moe_ptx::cp_async_wait<1>();
        } else {
            qwen::moe_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            const int32_t cur = stage & 1;
            mxfp8_compute_stage<kWarpMAtoms, kWarpNAtoms, kBK, kIsFc1, Layout::kDataStride>(
                pA[cur], pSfa[cur], pB0[cur], pSfb0[cur], pB1[cur], pSfb1[cur],
                m_warp, n_warp, acc0, acc1);

            if (stage + 2 < num_k_stages) {
                __syncthreads();
                mxfp8_load_stage_async<kBM, kBN, kBK, kIsFc1, Layout::kDataStride>(
                    sA[cur], sSfa[cur], sB0[cur], sSfb0[cur], sB1[cur], sSfb1[cur],
                    a_base, a_sf_base, b0_base, b0_sf_base, b1_base, b1_sf_base,
                    tile.m_count, n_base, N, stage + 2, K, k_blocks);
                qwen::moe_ptx::cp_async_commit();
                qwen::moe_ptx::cp_async_wait<1>();
                __syncthreads();
            } else if (stage + 1 < num_k_stages) {
                qwen::moe_ptx::cp_async_wait<0>();
                __syncthreads();
            }
        }

        #pragma unroll
        for (int32_t ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t r0 = m_warp + ma * 16 + group_id;
            const int32_t r1 = r0 + 8;
            #pragma unroll
            for (int32_t na = 0; na < kWarpNAtoms; ++na) {
                const int32_t c0 = n_base + n_warp + na * 8 + tid_in_grp * 2;
                const int32_t c1 = c0 + 1;
                if constexpr (kIsFc1) {
                    if (r0 < tile.m_count) {
                        const int64_t ro = static_cast<int64_t>(tile.m_start + r0) * N;
                        if (c0 < N) out_f32[ro + c0] = qwen::silu(acc0[ma][na][0]) * acc1[ma][na][0];
                        if (c1 < N) out_f32[ro + c1] = qwen::silu(acc0[ma][na][1]) * acc1[ma][na][1];
                    }
                    if (r1 < tile.m_count) {
                        const int64_t ro = static_cast<int64_t>(tile.m_start + r1) * N;
                        if (c0 < N) out_f32[ro + c0] = qwen::silu(acc0[ma][na][2]) * acc1[ma][na][2];
                        if (c1 < N) out_f32[ro + c1] = qwen::silu(acc0[ma][na][3]) * acc1[ma][na][3];
                    }
                } else {
                    if (r0 < tile.m_count) {
                        const int64_t ro = static_cast<int64_t>(tile.m_start + r0) * N;
                        if (c0 < N) out_f32[ro + c0] = acc0[ma][na][0];
                        if (c1 < N) out_f32[ro + c1] = acc0[ma][na][1];
                    }
                    if (r1 < tile.m_count) {
                        const int64_t ro = static_cast<int64_t>(tile.m_start + r1) * N;
                        if (c0 < N) out_f32[ro + c0] = acc0[ma][na][2];
                        if (c1 < N) out_f32[ro + c1] = acc0[ma][na][3];
                    }
                }
            }
        }
        __syncthreads();
    }
    qwen::moe_ptx::pdl_trigger();
}

}  // namespace qwen_moe_mxfp8
