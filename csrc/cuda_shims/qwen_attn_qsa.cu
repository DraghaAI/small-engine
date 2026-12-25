#include "qwen_attn_qsa.hpp"
#include "qsa_indexer.cuh"
#include "qsa_qp_kernels.cuh"
#include "qsa_qd_kernels.cuh"
#include "qwen_test_utils.cuh"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <type_traits>
#include <vector>

QWEN_LAST_ERROR(attn_qsa)

namespace qwen::qsa_opt {

__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

__device__ __forceinline__ uint32_t pack_f16x2(float x, float y) {
    const __half2 val = __floats2half2_rn(x, y);
    uint32_t out;
    std::memcpy(&out, &val, sizeof(out));
    return out;
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t bf2) {
    const float f0 = fmaxf(-65504.0f, fminf(65504.0f, __uint_as_float((bf2 & 0xFFFFu) << 16)));
    const float f1 = fmaxf(-65504.0f, fminf(65504.0f, __uint_as_float(bf2 & 0xFFFF0000u)));
    return pack_f16x2(f0, f1);
}

// Branchless NaN-safe paired FP8 E4M3 -> two replicated __half2 scales (1 CVT per 2 scale blocks on SM89+).
__device__ __forceinline__ void decode_fp4_scale_pair_f16(
    uint16_t sc_pair,
    __half2& sc0_h2,
    __half2& sc1_h2
) {
    const uint32_t b0 = static_cast<uint32_t>(sc_pair & 0xFFu);
    const uint32_t b1 = static_cast<uint32_t>((sc_pair >> 8) & 0xFFu);
    const uint16_t clean = static_cast<uint16_t>(
        (((b0 & 0x7Fu) == 0x7Fu) ? 0u : b0) |
        ((((b1 & 0x7Fu) == 0x7Fu) ? 0u : b1) << 8));
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(clean, __NV_E4M3);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&raw);
    sc0_h2 = __low2half2(h2);
    sc1_h2 = __high2half2(h2);
#else
    sc0_h2 = __float2half2_rn(qwen::qsa::qsa_fp8_e4m3_to_f32(static_cast<uint8_t>(clean & 0xFFu)));
    sc1_h2 = __float2half2_rn(qwen::qsa::qsa_fp8_e4m3_to_f32(static_cast<uint8_t>(clean >> 8)));
#endif
}

// Decode 4 packed FP4 E2M1 bytes (2 rows x 2 bytes = 8 elements) scaled by 2 E4M3 scales -> 4 FP16x2 words.
// On SM120a, cvt.rn.f16x2.e2m1x2 + __hmul2 is 100% bit-exact in FP16 with zero F2F / BF16 conversion ops.
__device__ __forceinline__ void e2m1_4bytes_2rows_to_f16x2(
    uint8_t r0_b0,
    uint8_t r0_b1,
    uint8_t r1_b0,
    uint8_t r1_b1,
    __half2 sc0_h2,
    __half2 sc1_h2,
    uint32_t& out0_0,
    uint32_t& out0_1,
    uint32_t& out1_0,
    uint32_t& out1_1
) {
#if QSA_NVFP4_SM120A_HW
    const uint32_t packed4 =
        static_cast<uint32_t>(r0_b0) |
        (static_cast<uint32_t>(r0_b1) << 8) |
        (static_cast<uint32_t>(r1_b0) << 16) |
        (static_cast<uint32_t>(r1_b1) << 24);
    uint32_t h0, h1, h2, h3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(packed4));
    const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc0_h2);
    const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc0_h2);
    const __half2 v2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sc1_h2);
    const __half2 v3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), sc1_h2);
    std::memcpy(&out0_0, &v0, 4);
    std::memcpy(&out0_1, &v1, 4);
    std::memcpy(&out1_0, &v2, 4);
    std::memcpy(&out1_1, &v3, 4);
#else
    float f0[2], f1[2], f2[2], f3[2];
    qwen::qsa::qsa_e2m1_x2_to_f32x2(r0_b0, f0);
    qwen::qsa::qsa_e2m1_x2_to_f32x2(r0_b1, f1);
    qwen::qsa::qsa_e2m1_x2_to_f32x2(r1_b0, f2);
    qwen::qsa::qsa_e2m1_x2_to_f32x2(r1_b1, f3);
    const __half2 v0 = __hmul2(__floats2half2_rn(f0[0], f0[1]), sc0_h2);
    const __half2 v1 = __hmul2(__floats2half2_rn(f1[0], f1[1]), sc0_h2);
    const __half2 v2 = __hmul2(__floats2half2_rn(f2[0], f2[1]), sc1_h2);
    const __half2 v3 = __hmul2(__floats2half2_rn(f3[0], f3[1]), sc1_h2);
    std::memcpy(&out0_0, &v0, 4);
    std::memcpy(&out0_1, &v1, 4);
    std::memcpy(&out1_0, &v2, 4);
    std::memcpy(&out1_1, &v3, 4);
#endif
}

// Decode 4 packed FP4 E2M1 bytes (8 contiguous elements within one 16-elem scale block) -> uint4 (8 FP16).
__device__ __forceinline__ uint4 e2m1_4bytes_u32_to_f16x8(
    uint32_t packed4,
    __half2 sc_h2
) {
#if QSA_NVFP4_SM120A_HW
    uint32_t h0, h1, h2, h3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(packed4));
    const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc_h2);
    const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc_h2);
    const __half2 v2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sc_h2);
    const __half2 v3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), sc_h2);
    uint4 out;
    std::memcpy(&out.x, &v0, 4);
    std::memcpy(&out.y, &v1, 4);
    std::memcpy(&out.z, &v2, 4);
    std::memcpy(&out.w, &v3, 4);
    return out;
#else
    float f0[2], f1[2], f2[2], f3[2];
    qwen::qsa::qsa_e2m1_x2_to_f32x2(static_cast<uint8_t>(packed4 & 0xFFu), f0);
    qwen::qsa::qsa_e2m1_x2_to_f32x2(static_cast<uint8_t>((packed4 >> 8) & 0xFFu), f1);
    qwen::qsa::qsa_e2m1_x2_to_f32x2(static_cast<uint8_t>((packed4 >> 16) & 0xFFu), f2);
    qwen::qsa::qsa_e2m1_x2_to_f32x2(static_cast<uint8_t>((packed4 >> 24) & 0xFFu), f3);
    const __half2 v0 = __hmul2(__floats2half2_rn(f0[0], f0[1]), sc_h2);
    const __half2 v1 = __hmul2(__floats2half2_rn(f1[0], f1[1]), sc_h2);
    const __half2 v2 = __hmul2(__floats2half2_rn(f2[0], f2[1]), sc_h2);
    const __half2 v3 = __hmul2(__floats2half2_rn(f3[0], f3[1]), sc_h2);
    uint4 out;
    std::memcpy(&out.x, &v0, 4);
    std::memcpy(&out.y, &v1, 4);
    std::memcpy(&out.z, &v2, 4);
    std::memcpy(&out.w, &v3, 4);
    return out;
#endif
}

// Decode pre-packed 4 FP4 E2M1 bytes (byte0,byte1 = row0; byte2,byte3 = row1) -> 4 FP16x2 words.
__device__ __forceinline__ void e2m1_packed4_to_f16x2(
    uint32_t packed4,
    __half2 sc0_h2,
    __half2 sc1_h2,
    uint32_t& out0_0,
    uint32_t& out0_1,
    uint32_t& out1_0,
    uint32_t& out1_1
) {
#if QSA_NVFP4_SM120A_HW
    uint32_t h0, h1, h2, h3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(packed4));
    const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc0_h2);
    const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc0_h2);
    const __half2 v2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sc1_h2);
    const __half2 v3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), sc1_h2);
    std::memcpy(&out0_0, &v0, 4);
    std::memcpy(&out0_1, &v1, 4);
    std::memcpy(&out1_0, &v2, 4);
    std::memcpy(&out1_1, &v3, 4);
#else
    e2m1_4bytes_2rows_to_f16x2(
        static_cast<uint8_t>(packed4 & 0xFFu),
        static_cast<uint8_t>((packed4 >> 8) & 0xFFu),
        static_cast<uint8_t>((packed4 >> 16) & 0xFFu),
        static_cast<uint8_t>((packed4 >> 24) & 0xFFu),
        sc0_h2, sc1_h2, out0_0, out0_1, out1_0, out1_1);
#endif
}

template <int32_t D_HEAD, bool IsFp4Kv>
constexpr int32_t split_kv_tc_num_warps() {
    return (IsFp4Kv || D_HEAD <= 128) ? 4 : 2;
}

template <int32_t D_HEAD, bool IsFp4Kv>
constexpr int32_t split_kv_tc_threads() {
    return split_kv_tc_num_warps<D_HEAD, IsFp4Kv>() * 32;
}

// High-throughput Tensor-Core Split-KV FlashDecoding Kernel (SM80+ / SM120a Blackwell):
// - 1 warp processes ALL gqa_ratio (<= 8 or <= 16) Q heads simultaneously across 16 KV tokens via
//   mma.sync.aligned.m16n8k16, eliminating 8x redundant FP4 KV dequantization, 8x SIMT dot-products,
//   and 32x redundant per-lane softmax exp2f in the legacy SIMT decode kernel.
// - For FP4 KV: stages raw NVFP4 rows via cp.async (23.1 KiB static SMEM for D=256, GqaLe8 ->
//   4 CTAs/SM = 16 warps/SM on SM120!), converts Q once to FP16 SMEM, and decodes K/V directly
//   into FP16 MMA B-fragments via SM120a cvt.rn.f16x2.e2m1x2 + paired __nv_cvt_fp8x2_to_halfraw2 +
//   __hmul2 (ZERO F2F / BF16 conversions!).
// - Active-row cp.async pruning + inactive-warp early skip keeps M=1 / short-split decode fast.
template <int32_t D_HEAD, bool IsFp4Kv, bool GqaLe8>
__global__ void __launch_bounds__((IsFp4Kv || D_HEAD <= 128) ? 128 : 64) qsa_split_kv_decode_tc_kernel(
    const uint16_t* __restrict__ q,
    const void* __restrict__ k_raw,
    const void* __restrict__ v_raw,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    const int32_t* __restrict__ token_indices,
    const int32_t* __restrict__ num_selected_kv,
    int32_t sparse_stride,
    float* __restrict__ partial_out,   // [batch, num_splits, q_heads, D_HEAD]
    float* __restrict__ partial_lse,   // [batch, num_splits, q_heads]
    int32_t num_splits,
    int32_t q_heads,
    int32_t kv_heads,
    float scale,
    int32_t dense_bypass_len,
    float skip_log2_thresh = -INFINITY
) {
    static_assert(D_HEAD == 64 || D_HEAD == 128 || D_HEAD == 256, "D_HEAD must be 64, 128, or 256");
    qwen::qsa_ptx::pdl_wait();

    constexpr int32_t kNumWarps = split_kv_tc_num_warps<D_HEAD, IsFp4Kv>();
    constexpr int32_t kThreads = kNumWarps * 32;
    constexpr int32_t kBKV = kNumWarps * 16; // 64 for FP4 & D<=128 BF16; 32 for D=256 BF16
    constexpr int32_t kQRows = GqaLe8 ? 8 : 16;
    constexpr int32_t kVoTiles = D_HEAD / 8;
    constexpr int32_t kOElems = GqaLe8 ? 2 : 4;
    constexpr int32_t kRowBytesFp4 = (D_HEAD >> 1) + (D_HEAD >> 4); // 144, 72, 36
    constexpr int32_t kFp4ChunksPerRow = 9;
    constexpr int32_t kFp4ChunkBytes = kRowBytesFp4 / kFp4ChunksPerRow; // 16, 8, 4
    constexpr int32_t kNumScales = D_HEAD / 16; // 16, 8, 4
    constexpr int32_t kScWords = kNumScales / 4; // 4, 2, 1
    constexpr int32_t kDataBytes = D_HEAD / 2; // 128, 64, 32
    constexpr int32_t kChunkCols = GqaLe8
        ? (D_HEAD == 256 ? 128 : (D_HEAD == 128 ? 64 : 32))
        : (D_HEAD == 256 ? 64 : (D_HEAD == 128 ? 32 : 16));
    constexpr int32_t kChunkTiles = kChunkCols / 8;

    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;
    const int32_t gqa_ratio = q_heads / kv_heads;
    const int32_t qh_base = kv_head * gqa_ratio;
    const int32_t warp_kv_base = warp_id * 16;

    const int32_t ctx_len = context_lens[seq_idx];
    const bool use_sparse = (token_indices != nullptr && num_selected_kv != nullptr &&
                             ctx_len > dense_bypass_len && num_selected_kv[seq_idx] < ctx_len);
    const int32_t total_kv = use_sparse ? num_selected_kv[seq_idx] : ctx_len;
    const int32_t* seq_tok_idx = use_sparse ? (token_indices + static_cast<int64_t>(seq_idx) * sparse_stride) : nullptr;

    const int32_t kv_per_split = (total_kv + num_splits - 1) / num_splits;
    const int32_t split_start = split_idx * kv_per_split;
    const int32_t split_end = min(total_kv, split_start + kv_per_split);

    if (split_start >= split_end || total_kv <= 0) {
        if (tid < gqa_ratio) {
            const int64_t lse_off = (static_cast<int64_t>(seq_idx) * num_splits + split_idx) * q_heads + qh_base + tid;
            partial_lse[lse_off] = -INFINITY;
        }
        qwen::qsa_ptx::pdl_trigger();
        return;
    }

    __shared__ alignas(16) uint16_t sQ[kQRows * D_HEAD];
    struct MergeScratch {
        float m[kNumWarps][kQRows];
        float l[kNumWarps][kQRows];
        float o[kNumWarps][kQRows * kChunkCols];
    };
    struct Fp4KvSmem {
        uint8_t sK_fp4[IsFp4Kv ? (kBKV * kRowBytesFp4) : 16];
        uint8_t sV_fp4[IsFp4Kv ? (kBKV * kRowBytesFp4) : 16];
    };
    struct Bf16KvSmem {
        uint16_t sK_bf16[IsFp4Kv ? 8 : (kBKV * D_HEAD)];
        uint16_t sV_bf16[IsFp4Kv ? 8 : (kBKV * D_HEAD)];
    };
    static_assert((kBKV * kRowBytesFp4) % 16 == 0, "FP4 KV buffer must be 16-byte aligned");
    static_assert((kBKV * D_HEAD * sizeof(uint16_t)) % 16 == 0, "BF16 KV buffer must be 16-byte aligned");
    static_assert(sizeof(MergeScratch) <= (IsFp4Kv ? sizeof(Fp4KvSmem) : sizeof(Bf16KvSmem)),
                  "MergeScratch must fit inside KV SMEM union");
    union alignas(16) KvOrMergeSmem {
        Fp4KvSmem fp4;
        Bf16KvSmem bf16;
        MergeScratch merge;
    };
    __shared__ KvOrMergeSmem u_kv;
    __shared__ int64_t s_hs[2][kBKV];
    __shared__ uint8_t s_valid[2][kBKV];

    int32_t contig_k_base = 0;
    if (block_tables == nullptr) {
        for (int32_t s = 0; s < seq_idx; ++s) contig_k_base += context_lens[s];
    }
    const bool pow2_blk = (block_size > 0) && ((block_size & (block_size - 1)) == 0);
    const int32_t blk_shift = pow2_blk ? (__ffs(block_size) - 1) : 0;
    const int32_t blk_mask = block_size - 1;
    const int32_t* req_blk_tbl = block_tables ? (block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq) : nullptr;
    const bool q_aligned16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
    const bool kv_aligned = IsFp4Kv
        ? (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) &
            static_cast<uintptr_t>(kFp4ChunkBytes - 1)) == 0u)
        : (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) & 15u) == 0u);
    const float scale_log2 = scale * qwen::qsa_ptx::kLog2E;

    auto resolve_tile = [&](int32_t p0, int32_t buf) {
        if (tid < kBKV) {
            const int32_t p = p0 + tid;
            const int32_t k_loc = (p < split_end) ? (use_sparse ? __ldg(seq_tok_idx + p) : p) : -1;
            const bool valid = (p < split_end && k_loc >= 0 && k_loc < ctx_len);
            s_valid[buf][tid] = valid ? 1u : 0u;
            if (valid) {
                int64_t phys_tok = 0;
                if (req_blk_tbl && block_size > 0) {
                    const int32_t blk_idx = pow2_blk ? (k_loc >> blk_shift) : (k_loc / block_size);
                    const int32_t blk_off = pow2_blk ? (k_loc & blk_mask) : (k_loc - blk_idx * block_size);
                    phys_tok = static_cast<int64_t>(__ldg(req_blk_tbl + blk_idx)) * block_size + blk_off;
                } else {
                    phys_tok = static_cast<int64_t>(contig_k_base) + k_loc;
                }
                s_hs[buf][tid] = phys_tok * kv_heads + kv_head;
            } else {
                s_hs[buf][tid] = -1;
            }
        }
    };

    auto load_kv_buf = [&](const void* src_raw, void* dst_smem, int32_t buf, int32_t active_rows) {
        if constexpr (IsFp4Kv) {
            const uint8_t* src_base = static_cast<const uint8_t*>(src_raw);
            uint8_t* dst_base = static_cast<uint8_t*>(dst_smem);
            const int32_t total_chunks = active_rows * kFp4ChunksPerRow;
            for (int32_t ci = tid; ci < total_chunks; ci += kThreads) {
                const int32_t r = ci / kFp4ChunksPerRow;
                const int32_t ch = ci - r * kFp4ChunksPerRow;
                const int64_t hs = s_hs[buf][r];
                uint8_t* dst = dst_base + r * kRowBytesFp4 + ch * kFp4ChunkBytes;
                if (hs >= 0) {
                    const uint8_t* src = src_base + hs * kRowBytesFp4 + ch * kFp4ChunkBytes;
                    if (kv_aligned) {
                        if constexpr (kFp4ChunkBytes == 16) {
                            qwen::qsa_ptx::cp_async_16_saddr(qwen::qsa_ptx::to_saddr(dst), src, 16);
                        } else if constexpr (kFp4ChunkBytes == 8) {
                            qwen::qsa_ptx::cp_async_8_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                        } else {
                            qwen::qsa_ptx::cp_async_4_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                        }
                    } else {
                        #pragma unroll
                        for (int32_t j = 0; j < kFp4ChunkBytes; ++j) dst[j] = __ldg(src + j);
                    }
                } else {
                    if constexpr (kFp4ChunkBytes == 16) {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    } else if constexpr (kFp4ChunkBytes == 8) {
                        *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
                    } else {
                        *reinterpret_cast<uint32_t*>(dst) = 0u;
                    }
                }
            }
        } else {
            const uint16_t* src_base = static_cast<const uint16_t*>(src_raw);
            uint16_t* dst_base = static_cast<uint16_t*>(dst_smem);
            const int32_t total_elems = active_rows * D_HEAD;
            for (int32_t idx = tid * 8; idx < total_elems; idx += kThreads * 8) {
                const int32_t r = idx / D_HEAD;
                const int32_t c = idx - r * D_HEAD;
                uint16_t* dst = dst_base + qwen::qsa_ptx::swizzle_off<D_HEAD>(r, c);
                const int64_t hs = s_hs[buf][r];
                if (hs >= 0) {
                    const uint16_t* src = src_base + hs * D_HEAD + c;
                    if (kv_aligned) {
                        qwen::qsa_ptx::cp_async_16_saddr(qwen::qsa_ptx::to_saddr(dst), src, 16);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dst[j] = __ldg(src + j);
                    }
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    // Stage Q[gqa_ratio, D_HEAD] into swizzled sQ (FP16 for FP4 KV, BF16 for BF16 KV)
    // and resolve tile 0 addresses in the same wave before the first barrier.
    for (int32_t idx = tid * 8; idx < kQRows * D_HEAD; idx += kThreads * 8) {
        const int32_t r = idx / D_HEAD;
        const int32_t c = idx - r * D_HEAD;
        uint16_t* dst = sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(r, c);
        if (r < gqa_ratio) {
            const uint16_t* src = q + (static_cast<int64_t>(seq_idx) * q_heads + qh_base + r) * D_HEAD + c;
            if constexpr (IsFp4Kv) {
                if (q_aligned16) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
                    *reinterpret_cast<uint4*>(dst) = make_uint4(
                        bf16x2_to_f16x2_clamped(raw.x),
                        bf16x2_to_f16x2_clamped(raw.y),
                        bf16x2_to_f16x2_clamped(raw.z),
                        bf16x2_to_f16x2_clamped(raw.w));
                } else {
                    uint32_t conv[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float f0 = fmaxf(-65504.0f, fminf(65504.0f, qwen::bf16_to_f32(__ldg(src + j * 2 + 0))));
                        const float f1 = fmaxf(-65504.0f, fminf(65504.0f, qwen::bf16_to_f32(__ldg(src + j * 2 + 1))));
                        conv[j] = pack_f16x2(f0, f1);
                    }
                    *reinterpret_cast<uint4*>(dst) = make_uint4(conv[0], conv[1], conv[2], conv[3]);
                }
            } else {
                if (q_aligned16) {
                    qwen::qsa_ptx::cp_async_16_saddr(qwen::qsa_ptx::to_saddr(dst), src, 16);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = __ldg(src + j);
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    resolve_tile(split_start, 0);
    if constexpr (!IsFp4Kv) {
        if (q_aligned16) {
            qwen::qsa_ptx::cp_async_commit();
            qwen::qsa_ptx::cp_async_wait<0>();
        }
    }
    __syncthreads();

    float o_acc[kVoTiles][kOElems] = {};
    float m_eff_r0 = qwen::qsa_ptx::kNegInf;
    float l_r0 = 0.0f;
    float m_eff_r1 = qwen::qsa_ptx::kNegInf;
    float l_r1 = 0.0f;

    const int32_t first_rows = (min(kBKV, split_end - split_start) + 15) & ~15;
    if constexpr (IsFp4Kv) {
        load_kv_buf(k_raw, u_kv.fp4.sK_fp4, 0, first_rows);
    } else {
        load_kv_buf(k_raw, u_kv.bf16.sK_bf16, 0, first_rows);
    }
    if (kv_aligned) {
        qwen::qsa_ptx::cp_async_commit();
        qwen::qsa_ptx::cp_async_wait<0>();
    }
    __syncthreads();

    auto load_sc_words = [&](const uint8_t* row_ptr, uint32_t (&w)[kScWords]) {
        const uint8_t* sc_ptr = row_ptr + kDataBytes;
        if constexpr (kScWords == 4) {
            const uint4 v = *reinterpret_cast<const uint4*>(sc_ptr);
            w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        } else if constexpr (kScWords == 2) {
            const uint2 v = *reinterpret_cast<const uint2*>(sc_ptr);
            w[0] = v.x; w[1] = v.y;
        } else {
            w[0] = *reinterpret_cast<const uint32_t*>(sc_ptr);
        }
    };

    auto mma_o = [&](int32_t tile_idx, const uint32_t (&pa)[4], const uint32_t (&vb)[2]) {
        if constexpr (GqaLe8) {
            float c[4] = {o_acc[tile_idx][0], o_acc[tile_idx][1], 0.0f, 0.0f};
            if constexpr (IsFp4Kv) {
                mma_m16n8k16_f16(c, pa, vb, c);
            } else {
                qwen::qsa_ptx::mma_m16n8k16_bf16(c, pa, vb, c);
            }
            o_acc[tile_idx][0] = c[0];
            o_acc[tile_idx][1] = c[1];
        } else {
            if constexpr (IsFp4Kv) {
                mma_m16n8k16_f16(o_acc[tile_idx], pa, vb, o_acc[tile_idx]);
            } else {
                qwen::qsa_ptx::mma_m16n8k16_bf16(o_acc[tile_idx], pa, vb, o_acc[tile_idx]);
            }
        }
    };

    for (int32_t tile_idx = 0, p0 = split_start; p0 < split_end; ++tile_idx, p0 += kBKV) {
        const int32_t cur_buf = tile_idx & 1;
        const int32_t nxt_buf = cur_buf ^ 1;
        const int32_t tile_cnt = min(kBKV, split_end - p0);
        const int32_t cur_rows = (tile_cnt + 15) & ~15;
        const int32_t next_p0 = p0 + kBKV;
        const bool has_next = (next_p0 < split_end);
        const bool warp_active = (warp_kv_base < tile_cnt);

        // Step A: Async prefetch sV(cur) while computing QK^T(cur) + resolve next tile metadata.
        if constexpr (IsFp4Kv) {
            load_kv_buf(v_raw, u_kv.fp4.sV_fp4, cur_buf, cur_rows);
        } else {
            load_kv_buf(v_raw, u_kv.bf16.sV_bf16, cur_buf, cur_rows);
        }
        if (kv_aligned) {
            qwen::qsa_ptx::cp_async_commit();
        }
        if (has_next) {
            resolve_tile(next_p0, nxt_buf);
        }

        // Step B: Warp-local Q[kQRows, D_HEAD] @ K_warp[16, D_HEAD]^T + online softmax.
        float alpha0 = 1.0f;
        float alpha1 = 1.0f;
        uint32_t pa[4] = {0u, 0u, 0u, 0u};
        bool skip_tile = false;

        if (warp_active) {
            float s0[4] = {}, s1[4] = {};
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if constexpr (IsFp4Kv) {
                const uint8_t* k_row0 = u_kv.fp4.sK_fp4 + (warp_kv_base + gid) * kRowBytesFp4;
                const uint8_t* k_row1 = u_kv.fp4.sK_fp4 + (warp_kv_base + 8 + gid) * kRowBytesFp4;
                uint32_t sc_k0[kScWords];
                uint32_t sc_k1[kScWords];
                load_sc_words(k_row0, sc_k0);
                load_sc_words(k_row1, sc_k1);

                const int32_t qr = GqaLe8 ? (lane & 7) : (lane & 15);
                const int32_t qc_lane = (lane >> 4) * 8;

                #pragma unroll
                for (int32_t sb_pair = 0; sb_pair < kNumScales; sb_pair += 2) {
                    const uint16_t p_sc0 = static_cast<uint16_t>(
                        (sc_k0[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                    const uint16_t p_sc1 = static_cast<uint16_t>(
                        (sc_k1[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                    __half2 sc0_a, sc0_b, sc1_a, sc1_b;
                    decode_fp4_scale_pair_f16(p_sc0, sc0_a, sc0_b);
                    decode_fp4_scale_pair_f16(p_sc1, sc1_a, sc1_b);

                    {
                        const int32_t sb = sb_pair;
                        uint32_t a[4];
                        qwen::qsa_ptx::ldmatrix_x4_saddr(
                            a, qwen::qsa_ptx::to_saddr(sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(qr, sb * 16 + qc_lane)));
                        uint32_t b0[2], b1[2];
                        const int32_t byte_off = sb * 8 + t_in_g;
                        e2m1_4bytes_2rows_to_f16x2(
                            k_row0[byte_off], k_row0[byte_off + 4],
                            k_row1[byte_off], k_row1[byte_off + 4],
                            sc0_a, sc1_a, b0[0], b0[1], b1[0], b1[1]);
                        mma_m16n8k16_f16(s0, a, b0, s0);
                        mma_m16n8k16_f16(s1, a, b1, s1);
                    }
                    {
                        const int32_t sb = sb_pair + 1;
                        uint32_t a[4];
                        qwen::qsa_ptx::ldmatrix_x4_saddr(
                            a, qwen::qsa_ptx::to_saddr(sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(qr, sb * 16 + qc_lane)));
                        uint32_t b0[2], b1[2];
                        const int32_t byte_off = sb * 8 + t_in_g;
                        e2m1_4bytes_2rows_to_f16x2(
                            k_row0[byte_off], k_row0[byte_off + 4],
                            k_row1[byte_off], k_row1[byte_off + 4],
                            sc0_b, sc1_b, b0[0], b0[1], b1[0], b1[1]);
                        mma_m16n8k16_f16(s0, a, b0, s0);
                        mma_m16n8k16_f16(s1, a, b1, s1);
                    }
                }
            } else {
                const uint16_t* sK = u_kv.bf16.sK_bf16;
                const int32_t qr = GqaLe8 ? (lane & 7) : (lane & 15);
                const int32_t kr = warp_kv_base + (lane & 7) + ((lane >> 4) * 8);
                #pragma unroll
                for (int32_t k0 = 0; k0 < D_HEAD; k0 += 16) {
                    uint32_t a[4];
                    const int32_t qc = k0 + ((lane >> 4) * 8);
                    qwen::qsa_ptx::ldmatrix_x4_saddr(
                        a, qwen::qsa_ptx::to_saddr(sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(qr, qc)));

                    uint32_t b[4];
                    const int32_t kc = k0 + (((lane >> 3) & 1) * 8);
                    qwen::qsa_ptx::ldmatrix_x4_saddr(
                        b, qwen::qsa_ptx::to_saddr(sK + qwen::qsa_ptx::swizzle_off<D_HEAD>(kr, kc)));

                    const uint32_t b0[2] = {b[0], b[1]};
                    const uint32_t b1[2] = {b[2], b[3]};
                    qwen::qsa_ptx::mma_m16n8k16_bf16(s0, a, b0, s0);
                    qwen::qsa_ptx::mma_m16n8k16_bf16(s1, a, b1, s1);
                }
            }
            #endif

            const uint8_t* sv_w = s_valid[cur_buf] + warp_kv_base;
            const bool v0 = (sv_w[t_in_g * 2] != 0u);
            const bool v1 = (sv_w[t_in_g * 2 + 1] != 0u);
            const bool v2 = (sv_w[8 + t_in_g * 2] != 0u);
            const bool v3 = (sv_w[8 + t_in_g * 2 + 1] != 0u);

            const bool r0_ok = (gid < gqa_ratio);
            s0[0] = (r0_ok && v0) ? (s0[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
            s0[1] = (r0_ok && v1) ? (s0[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
            s1[0] = (r0_ok && v2) ? (s1[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
            s1[1] = (r0_ok && v3) ? (s1[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
            const float tile_m0 = qwen::qsa_ptx::quad_max(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));

            float tile_m1 = qwen::qsa_ptx::kNegInf;
            if constexpr (!GqaLe8) {
                const bool r1_ok = ((gid + 8) < gqa_ratio);
                s0[2] = (r1_ok && v0) ? (s0[2] * scale_log2) : qwen::qsa_ptx::kNegInf;
                s0[3] = (r1_ok && v1) ? (s0[3] * scale_log2) : qwen::qsa_ptx::kNegInf;
                s1[2] = (r1_ok && v2) ? (s1[2] * scale_log2) : qwen::qsa_ptx::kNegInf;
                s1[3] = (r1_ok && v3) ? (s1[3] * scale_log2) : qwen::qsa_ptx::kNegInf;
                tile_m1 = qwen::qsa_ptx::quad_max(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));
            }

            if (skip_log2_thresh > -1e30f) {
                const bool skip_r0 = (!(tile_m0 > qwen::qsa_ptx::kNegInfGuard)) ||
                                     (m_eff_r0 > qwen::qsa_ptx::kNegInfGuard && (tile_m0 - m_eff_r0) < skip_log2_thresh);
                bool skip_r1 = true;
                if constexpr (!GqaLe8) {
                    skip_r1 = (!(tile_m1 > qwen::qsa_ptx::kNegInfGuard)) ||
                              (m_eff_r1 > qwen::qsa_ptx::kNegInfGuard && (tile_m1 - m_eff_r1) < skip_log2_thresh);
                }
                skip_tile = (__all_sync(0xFFFFFFFFu, skip_r0 && skip_r1) != 0);
            }

            if (!skip_tile) {
                constexpr float kTauLog2 = 8.0f;
                if (tile_m0 > qwen::qsa_ptx::kNegInfGuard) {
                    if (!(m_eff_r0 > qwen::qsa_ptx::kNegInfGuard)) {
                        m_eff_r0 = tile_m0;
                    } else if ((tile_m0 - m_eff_r0) > kTauLog2) {
                        alpha0 = qwen::qsa_ptx::fa4_poly_exp2f(m_eff_r0 - tile_m0);
                        m_eff_r0 = tile_m0;
                        l_r0 *= alpha0;
                    }
                }

                const float p0_0 = (s0[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[0] - m_eff_r0) : 0.0f;
                const float p0_1 = (s0[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[1] - m_eff_r0) : 0.0f;
                const float p1_0 = (s1[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[0] - m_eff_r0) : 0.0f;
                const float p1_1 = (s1[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[1] - m_eff_r0) : 0.0f;
                l_r0 += qwen::qsa_ptx::quad_sum((p0_0 + p0_1) + (p1_0 + p1_1));

                uint32_t pa1 = 0u, pa3 = 0u;
                if constexpr (!GqaLe8) {
                    if (tile_m1 > qwen::qsa_ptx::kNegInfGuard) {
                        if (!(m_eff_r1 > qwen::qsa_ptx::kNegInfGuard)) {
                            m_eff_r1 = tile_m1;
                        } else if ((tile_m1 - m_eff_r1) > kTauLog2) {
                            alpha1 = qwen::qsa_ptx::fa4_poly_exp2f(m_eff_r1 - tile_m1);
                            m_eff_r1 = tile_m1;
                            l_r1 *= alpha1;
                        }
                    }
                    const float p0_2 = (s0[2] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[2] - m_eff_r1) : 0.0f;
                    const float p0_3 = (s0[3] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[3] - m_eff_r1) : 0.0f;
                    const float p1_2 = (s1[2] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[2] - m_eff_r1) : 0.0f;
                    const float p1_3 = (s1[3] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[3] - m_eff_r1) : 0.0f;
                    l_r1 += qwen::qsa_ptx::quad_sum((p0_2 + p0_3) + (p1_2 + p1_3));
                    if constexpr (IsFp4Kv) {
                        pa1 = pack_f16x2(p0_2, p0_3);
                        pa3 = pack_f16x2(p1_2, p1_3);
                    } else {
                        pa1 = qwen::qsa_ptx::pack_bf16x2(p0_2, p0_3);
                        pa3 = qwen::qsa_ptx::pack_bf16x2(p1_2, p1_3);
                    }
                }

                if constexpr (IsFp4Kv) {
                    pa[0] = pack_f16x2(p0_0, p0_1);
                    pa[1] = pa1;
                    pa[2] = pack_f16x2(p1_0, p1_1);
                    pa[3] = pa3;
                } else {
                    pa[0] = qwen::qsa_ptx::pack_bf16x2(p0_0, p0_1);
                    pa[1] = pa1;
                    pa[2] = qwen::qsa_ptx::pack_bf16x2(p1_0, p1_1);
                    pa[3] = pa3;
                }
            }
        }

        // Wait for sV(cur) and next tile metadata before launching sK(next) & PV(cur).
        if (kv_aligned) {
            qwen::qsa_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        // Step C: Async prefetch sK(next) while computing PV(cur)!
        if (has_next) {
            const int32_t nxt_rows = (min(kBKV, split_end - next_p0) + 15) & ~15;
            if constexpr (IsFp4Kv) {
                load_kv_buf(k_raw, u_kv.fp4.sK_fp4, nxt_buf, nxt_rows);
            } else {
                load_kv_buf(k_raw, u_kv.bf16.sK_bf16, nxt_buf, nxt_rows);
            }
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_commit();
            }
        }

        // Step D: Warp-local PV accumulation across all D_HEAD columns.
        if (warp_active && !skip_tile) {
            const bool rescale0 = (alpha0 != 1.0f);
            const bool rescale1 = (!GqaLe8) && (alpha1 != 1.0f);

            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if constexpr (IsFp4Kv) {
                const bool is_odd = ((gid & 1) != 0);
                const int32_t pair_m = gid >> 1; // 0..3
                const int32_t row_a = warp_kv_base + (is_odd ? (8 + t_in_g * 2) : (t_in_g * 2));
                const int32_t row_b = row_a + 1;
                const uint8_t* v_row_a = u_kv.fp4.sV_fp4 + row_a * kRowBytesFp4;
                const uint8_t* v_row_b = u_kv.fp4.sV_fp4 + row_b * kRowBytesFp4;
                uint32_t sc_va[kScWords];
                uint32_t sc_vb[kScWords];
                load_sc_words(v_row_a, sc_va);
                load_sc_words(v_row_b, sc_vb);

                auto run_pv_sb = [&](int32_t sb, __half2 sca_h2, __half2 scb_h2) {
                    const int32_t t0 = sb * 2;
                    const int32_t t1 = t0 + 1;
                    if (rescale0) {
                        o_acc[t0][0] *= alpha0; o_acc[t0][1] *= alpha0;
                        o_acc[t1][0] *= alpha0; o_acc[t1][1] *= alpha0;
                    }
                    if constexpr (!GqaLe8) {
                        if (rescale1) {
                            o_acc[t0][2] *= alpha1; o_acc[t0][3] *= alpha1;
                            o_acc[t1][2] *= alpha1; o_acc[t1][3] *= alpha1;
                        }
                    }
                    const int32_t boff = sb * 8 + pair_m;
                    uint32_t pa0, pa1_w, pb0, pb1_w;
                    e2m1_4bytes_2rows_to_f16x2(
                        v_row_a[boff], v_row_a[boff + 4],
                        v_row_b[boff], v_row_b[boff + 4],
                        sca_h2, scb_h2, pa0, pa1_w, pb0, pb1_w);

                    const uint32_t ce0 = __byte_perm(pa0, pb0, 0x5410u);
                    const uint32_t co0 = __byte_perm(pa0, pb0, 0x7632u);
                    const uint32_t rv0 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce0 : co0, 4);
                    const uint32_t vb0[2] = {is_odd ? rv0 : ce0, is_odd ? co0 : rv0};
                    mma_o(t0, pa, vb0);

                    const uint32_t ce1 = __byte_perm(pa1_w, pb1_w, 0x5410u);
                    const uint32_t co1 = __byte_perm(pa1_w, pb1_w, 0x7632u);
                    const uint32_t rv1 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce1 : co1, 4);
                    const uint32_t vb1[2] = {is_odd ? rv1 : ce1, is_odd ? co1 : rv1};
                    mma_o(t1, pa, vb1);
                };

                #pragma unroll
                for (int32_t sb_pair = 0; sb_pair < kNumScales; sb_pair += 2) {
                    const uint16_t p_sca = static_cast<uint16_t>(
                        (sc_va[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                    const uint16_t p_scb = static_cast<uint16_t>(
                        (sc_vb[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                    __half2 sca_0, sca_1, scb_0, scb_1;
                    decode_fp4_scale_pair_f16(p_sca, sca_0, sca_1);
                    decode_fp4_scale_pair_f16(p_scb, scb_0, scb_1);
                    run_pv_sb(sb_pair, sca_0, scb_0);
                    run_pv_sb(sb_pair + 1, sca_1, scb_1);
                }
            } else {
                const uint16_t* sV = u_kv.bf16.sV_bf16;
                const int32_t vr = warp_kv_base + (lane & 15);
                #pragma unroll
                for (int32_t t = 0; t < kVoTiles / 2; ++t) {
                    const int32_t t0 = t * 2;
                    const int32_t t1 = t0 + 1;
                    if (rescale0) {
                        o_acc[t0][0] *= alpha0; o_acc[t0][1] *= alpha0;
                        o_acc[t1][0] *= alpha0; o_acc[t1][1] *= alpha0;
                    }
                    if constexpr (!GqaLe8) {
                        if (rescale1) {
                            o_acc[t0][2] *= alpha1; o_acc[t0][3] *= alpha1;
                            o_acc[t1][2] *= alpha1; o_acc[t1][3] *= alpha1;
                        }
                    }
                    uint32_t vb[4];
                    const int32_t vc = t * 16 + ((lane >> 4) * 8);
                    qwen::qsa_ptx::ldmatrix_x4_trans_saddr(
                        vb, qwen::qsa_ptx::to_saddr(sV + qwen::qsa_ptx::swizzle_off<D_HEAD>(vr, vc)));
                    const uint32_t vb0[2] = {vb[0], vb[1]};
                    const uint32_t vb1[2] = {vb[2], vb[3]};
                    mma_o(t0, pa, vb0);
                    mma_o(t1, pa, vb1);
                }
            }
            #endif
        }

        if (has_next) {
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    // Ensure all warps finish reading sV before aliasing u_kv.merge.
    __syncthreads();

    if (t_in_g == 0) {
        u_kv.merge.m[warp_id][gid] = m_eff_r0;
        u_kv.merge.l[warp_id][gid] = l_r0;
        if constexpr (!GqaLe8) {
            u_kv.merge.m[warp_id][gid + 8] = m_eff_r1;
            u_kv.merge.l[warp_id][gid + 8] = l_r1;
        }
    }
    __syncthreads();

    // Write split partial_lse once per Q head in this KV group.
    if (tid < gqa_ratio) {
        float m_max = qwen::qsa_ptx::kNegInf;
        #pragma unroll
        for (int32_t w = 0; w < kNumWarps; ++w) {
            if (u_kv.merge.l[w][tid] > 0.0f) {
                m_max = fmaxf(m_max, u_kv.merge.m[w][tid]);
            }
        }
        float lse_out = -INFINITY;
        if (m_max > qwen::qsa_ptx::kNegInfGuard) {
            float l_tot = 0.0f;
            #pragma unroll
            for (int32_t w = 0; w < kNumWarps; ++w) {
                const float lw = u_kv.merge.l[w][tid];
                if (lw > 0.0f) {
                    l_tot += lw * exp2f(u_kv.merge.m[w][tid] - m_max);
                }
            }
            if (l_tot > 0.0f) {
                lse_out = (m_max + log2f(l_tot)) * qwen::qsa_ptx::kLn2;
            }
        }
        const int64_t lse_off = (static_cast<int64_t>(seq_idx) * num_splits + split_idx) * q_heads + qh_base + tid;
        partial_lse[lse_off] = lse_out;
    }

    auto compute_warp_norm_scale = [&](int32_t row) -> float {
        float m_max = qwen::qsa_ptx::kNegInf;
        #pragma unroll
        for (int32_t w = 0; w < kNumWarps; ++w) {
            if (u_kv.merge.l[w][row] > 0.0f) {
                m_max = fmaxf(m_max, u_kv.merge.m[w][row]);
            }
        }
        if (!(m_max > qwen::qsa_ptx::kNegInfGuard)) return 0.0f;
        float l_tot = 0.0f;
        float my_w = 0.0f;
        #pragma unroll
        for (int32_t w = 0; w < kNumWarps; ++w) {
            const float lw = u_kv.merge.l[w][row];
            if (lw > 0.0f) {
                const float fac = exp2f(u_kv.merge.m[w][row] - m_max);
                l_tot += lw * fac;
                if (w == warp_id) my_w = fac;
            }
        }
        return (l_tot > 0.0f) ? (my_w / l_tot) : 0.0f;
    };

    const float norm_r0 = compute_warp_norm_scale(gid);
    const float norm_r1 = (!GqaLe8) ? compute_warp_norm_scale(gid + 8) : 0.0f;

    // 2-chunk vectorized float4 merge into partial_out[seq_idx, split_idx, qh, D_HEAD].
    for (int32_t chunk = 0; chunk < D_HEAD; chunk += kChunkCols) {
        const int32_t t_base = chunk >> 3;
        #pragma unroll
        for (int32_t ti = 0; ti < kChunkTiles; ++ti) {
            const int32_t c_loc = ti * 8 + t_in_g * 2;
            u_kv.merge.o[warp_id][gid * kChunkCols + c_loc]     = o_acc[t_base + ti][0] * norm_r0;
            u_kv.merge.o[warp_id][gid * kChunkCols + c_loc + 1] = o_acc[t_base + ti][1] * norm_r0;
            if constexpr (!GqaLe8) {
                u_kv.merge.o[warp_id][(gid + 8) * kChunkCols + c_loc]     = o_acc[t_base + ti][2] * norm_r1;
                u_kv.merge.o[warp_id][(gid + 8) * kChunkCols + c_loc + 1] = o_acc[t_base + ti][3] * norm_r1;
            }
        }
        __syncthreads();

        constexpr int32_t kVec4PerRow = kChunkCols / 4;
        constexpr int32_t kTotalVec4 = kQRows * kVec4PerRow;
        for (int32_t vi = tid; vi < kTotalVec4; vi += kThreads) {
            const int32_t row = vi / kVec4PerRow;
            const int32_t c_loc = (vi - row * kVec4PerRow) * 4;
            if (row < gqa_ratio) {
                float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int32_t w = 0; w < kNumWarps; ++w) {
                    const float4 v = *reinterpret_cast<const float4*>(
                        u_kv.merge.o[w] + row * kChunkCols + c_loc);
                    tot.x += v.x;
                    tot.y += v.y;
                    tot.z += v.z;
                    tot.w += v.w;
                }
                const int64_t out_off =
                    ((static_cast<int64_t>(seq_idx) * num_splits + split_idx) * q_heads + qh_base + row) * D_HEAD +
                    chunk + c_loc;
                *reinterpret_cast<float4*>(partial_out + out_off) = tot;
            }
        }
        if (chunk + kChunkCols < D_HEAD) {
            __syncthreads();
        }
    }

    qwen::qsa_ptx::pdl_trigger();
}

// Upgraded FP4 Per-Query Sparse Prefill Tensor-Core Kernel (SM80+ / SM120a Blackwell):
// Replaces BF16 MMA + per-byte scalar E4M3 scale + F2F/pack_bf16x2 roundtrips in
// qsa_sparse_per_query_gqa_tc_kernel<D, true, ...> with direct FP16 MMA + paired
// __nv_cvt_fp8x2_to_halfraw2 + SM120a cvt.rn.f16x2.e2m1x2 + __hmul2 (3.6x fewer CVT ops!).
template <int32_t D_HEAD, bool SkipDensePrefix = true, bool GqaLe8 = true>
__global__ void __launch_bounds__(128) qsa_sparse_per_query_gqa_tc_fp4_kernel(
    const uint16_t* __restrict__ q,
    const void* __restrict__ k_raw,
    const void* __restrict__ v_raw,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_kv,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    const int32_t* __restrict__ token_indices,
    const int32_t* __restrict__ num_selected_kv,
    int32_t sparse_stride,
    int32_t batch_size,
    int32_t q_heads,
    int32_t kv_heads,
    float scale,
    int32_t dense_bypass_len
) {
    static_assert(D_HEAD == 64 || D_HEAD == 128 || D_HEAD == 256, "D_HEAD must be 64, 128, or 256");
    qwen::qsa_ptx::pdl_wait();

    constexpr int32_t kNumWarps = 4;
    constexpr int32_t kThreads = kNumWarps * 32;
    constexpr int32_t kBKV = kNumWarps * 16; // 64
    constexpr int32_t kQRows = GqaLe8 ? 8 : 16;
    constexpr int32_t kVoTiles = D_HEAD / 8;
    constexpr int32_t kOElems = GqaLe8 ? 2 : 4;
    constexpr int32_t kRowBytesFp4 = (D_HEAD >> 1) + (D_HEAD >> 4); // 144, 72, 36
    constexpr int32_t kFp4ChunksPerRow = 9;
    constexpr int32_t kFp4ChunkBytes = kRowBytesFp4 / kFp4ChunksPerRow; // 16, 8, 4
    constexpr int32_t kNumScales = D_HEAD / 16; // 16, 8, 4
    constexpr int32_t kScWords = kNumScales / 4; // 4, 2, 1
    constexpr int32_t kDataBytes = D_HEAD / 2; // 128, 64, 32
    constexpr int32_t kChunkCols = GqaLe8
        ? (D_HEAD == 256 ? 128 : (D_HEAD == 128 ? 64 : 32))
        : (D_HEAD == 256 ? 64 : (D_HEAD == 128 ? 32 : 16));
    constexpr int32_t kChunkTiles = kChunkCols / 8;

    const int32_t total_q = cu_seqlens_q[batch_size];
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    if (total_q <= 0 || h_kv >= kv_heads || static_cast<int32_t>(blockIdx.x) >= total_q) {
        qwen::qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;
    const int32_t gqa_ratio = q_heads / kv_heads;
    const int32_t q_head0 = h_kv * gqa_ratio;
    const int32_t warp_kv_base = warp_id * 16;

    __shared__ alignas(16) uint16_t sQ[kQRows * D_HEAD];
    struct MergeScratch {
        float m[kNumWarps][kQRows];
        float l[kNumWarps][kQRows];
        float o[kNumWarps][kQRows * kChunkCols];
    };
    struct Fp4KvSmem {
        uint8_t sK_fp4[kBKV * kRowBytesFp4];
        uint8_t sV_fp4[kBKV * kRowBytesFp4];
    };
    static_assert((kBKV * kRowBytesFp4) % 16 == 0, "FP4 KV buffer must be 16-byte aligned");
    static_assert(sizeof(MergeScratch) <= sizeof(Fp4KvSmem), "MergeScratch must fit inside Fp4KvSmem");
    union alignas(16) KvOrMergeSmem {
        Fp4KvSmem fp4;
        MergeScratch merge;
    };
    __shared__ KvOrMergeSmem u_kv;
    __shared__ int64_t s_hs[2][kBKV];
    __shared__ uint8_t s_valid[2][kBKV];

    const bool q_aligned16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
    const bool kv_aligned = (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) &
                              static_cast<uintptr_t>(kFp4ChunkBytes - 1)) == 0u);
    const float scale_log2 = scale * qwen::qsa_ptx::kLog2E;
    const bool pow2_blk = (block_size > 0) && ((block_size & (block_size - 1)) == 0);
    const int32_t blk_shift = pow2_blk ? (__ffs(block_size) - 1) : 0;
    const int32_t blk_mask = block_size - 1;

    int32_t b_hint = 0;
    for (int32_t q_glob = static_cast<int32_t>(blockIdx.x); q_glob < total_q; q_glob += static_cast<int32_t>(gridDim.x)) {
        while (b_hint + 1 < batch_size && cu_seqlens_q[b_hint + 1] <= q_glob) {
            ++b_hint;
        }
        const int32_t b_idx = b_hint;
        const int32_t q_start = cu_seqlens_q[b_idx];
        const int32_t seqlen_q = cu_seqlens_q[b_idx + 1] - q_start;
        const int32_t q_loc = q_glob - q_start;
        if (q_loc < 0 || q_loc >= seqlen_q) continue;

        const int32_t k_start = block_tables ? 0 : cu_seqlens_kv[b_idx];
        const int32_t seqlen_kv = block_tables ? cu_seqlens_kv[b_idx] : (cu_seqlens_kv[b_idx + 1] - k_start);
        const int32_t q_align = q_loc + (seqlen_kv - seqlen_q);
        const int32_t causal_len = min(seqlen_kv, q_align + 1);
        if constexpr (SkipDensePrefix) {
            if (seqlen_q <= 1 || causal_len <= dense_bypass_len) {
                continue;
            }
        }

        const bool use_sparse = (token_indices != nullptr && num_selected_kv != nullptr &&
                                 causal_len > dense_bypass_len && num_selected_kv[q_glob] < causal_len);
        const int32_t n_iters = use_sparse ? num_selected_kv[q_glob] : causal_len;
        const int32_t* q_tok_idx = use_sparse ? (token_indices + static_cast<int64_t>(q_glob) * sparse_stride) : nullptr;
        const int32_t* req_blk_tbl = block_tables ? (block_tables + static_cast<int64_t>(b_idx) * max_blocks_per_seq) : nullptr;

        auto resolve_tile = [&](int32_t p0, int32_t buf) {
            if (tid < kBKV) {
                const int32_t p = p0 + tid;
                const int32_t k_loc = (p < n_iters) ? (use_sparse ? __ldg(q_tok_idx + p) : p) : -1;
                const bool valid = (p < n_iters && k_loc >= 0 && k_loc < seqlen_kv && k_loc <= q_align);
                s_valid[buf][tid] = valid ? 1u : 0u;
                if (valid) {
                    int64_t phys_tok = 0;
                    if (req_blk_tbl && block_size > 0) {
                        const int32_t blk_idx = pow2_blk ? (k_loc >> blk_shift) : (k_loc / block_size);
                        const int32_t blk_off = pow2_blk ? (k_loc & blk_mask) : (k_loc - blk_idx * block_size);
                        phys_tok = static_cast<int64_t>(__ldg(req_blk_tbl + blk_idx)) * block_size + blk_off;
                    } else {
                        phys_tok = static_cast<int64_t>(k_start) + k_loc;
                    }
                    s_hs[buf][tid] = phys_tok * kv_heads + h_kv;
                } else {
                    s_hs[buf][tid] = -1;
                }
            }
        };

        auto load_kv_buf = [&](const void* src_raw, void* dst_smem, int32_t buf, int32_t active_rows) {
            const uint8_t* src_base = static_cast<const uint8_t*>(src_raw);
            uint8_t* dst_base = static_cast<uint8_t*>(dst_smem);
            const int32_t total_chunks = active_rows * kFp4ChunksPerRow;
            for (int32_t ci = tid; ci < total_chunks; ci += kThreads) {
                const int32_t r = ci / kFp4ChunksPerRow;
                const int32_t ch = ci - r * kFp4ChunksPerRow;
                const int64_t hs = s_hs[buf][r];
                uint8_t* dst = dst_base + r * kRowBytesFp4 + ch * kFp4ChunkBytes;
                if (hs >= 0) {
                    const uint8_t* src = src_base + hs * kRowBytesFp4 + ch * kFp4ChunkBytes;
                    if (kv_aligned) {
                        if constexpr (kFp4ChunkBytes == 16) {
                            qwen::qsa_ptx::cp_async_16_saddr(qwen::qsa_ptx::to_saddr(dst), src, 16);
                        } else if constexpr (kFp4ChunkBytes == 8) {
                            qwen::qsa_ptx::cp_async_8_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                        } else {
                            qwen::qsa_ptx::cp_async_4_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                        }
                    } else {
                        #pragma unroll
                        for (int32_t j = 0; j < kFp4ChunkBytes; ++j) dst[j] = __ldg(src + j);
                    }
                } else {
                    if constexpr (kFp4ChunkBytes == 16) {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    } else if constexpr (kFp4ChunkBytes == 8) {
                        *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
                    } else {
                        *reinterpret_cast<uint32_t*>(dst) = 0u;
                    }
                }
            }
        };

        // Load Q[gqa_ratio, D_HEAD] into swizzled FP16 sQ and resolve tile 0 together.
        for (int32_t idx = tid * 8; idx < kQRows * D_HEAD; idx += kThreads * 8) {
            const int32_t r = idx / D_HEAD;
            const int32_t c = idx - r * D_HEAD;
            uint16_t* dst = sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(r, c);
            if (r < gqa_ratio) {
                const uint16_t* src = q + (static_cast<int64_t>(q_glob) * q_heads + q_head0 + r) * D_HEAD + c;
                if (q_aligned16) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
                    *reinterpret_cast<uint4*>(dst) = make_uint4(
                        bf16x2_to_f16x2_clamped(raw.x),
                        bf16x2_to_f16x2_clamped(raw.y),
                        bf16x2_to_f16x2_clamped(raw.z),
                        bf16x2_to_f16x2_clamped(raw.w));
                } else {
                    uint32_t conv[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float f0 = fmaxf(-65504.0f, fminf(65504.0f, qwen::bf16_to_f32(__ldg(src + j * 2 + 0))));
                        const float f1 = fmaxf(-65504.0f, fminf(65504.0f, qwen::bf16_to_f32(__ldg(src + j * 2 + 1))));
                        conv[j] = pack_f16x2(f0, f1);
                    }
                    *reinterpret_cast<uint4*>(dst) = make_uint4(conv[0], conv[1], conv[2], conv[3]);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (n_iters > 0) {
            resolve_tile(0, 0);
        }
        __syncthreads();

        float o_acc[kVoTiles][kOElems] = {};
        float m_eff_r0 = qwen::qsa_ptx::kNegInf;
        float l_r0 = 0.0f;
        float m_eff_r1 = qwen::qsa_ptx::kNegInf;
        float l_r1 = 0.0f;

        if (n_iters > 0) {
            const int32_t first_rows = (min(kBKV, n_iters) + 15) & ~15;
            load_kv_buf(k_raw, u_kv.fp4.sK_fp4, 0, first_rows);
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_commit();
                qwen::qsa_ptx::cp_async_wait<0>();
            }
            __syncthreads();
        }

        auto load_sc_words = [&](const uint8_t* row_ptr, uint32_t (&w)[kScWords]) {
            const uint8_t* sc_ptr = row_ptr + kDataBytes;
            if constexpr (kScWords == 4) {
                const uint4 v = *reinterpret_cast<const uint4*>(sc_ptr);
                w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
            } else if constexpr (kScWords == 2) {
                const uint2 v = *reinterpret_cast<const uint2*>(sc_ptr);
                w[0] = v.x; w[1] = v.y;
            } else {
                w[0] = *reinterpret_cast<const uint32_t*>(sc_ptr);
            }
        };

        auto mma_o = [&](int32_t tile_idx, const uint32_t (&pa)[4], const uint32_t (&vb)[2]) {
            if constexpr (GqaLe8) {
                float c[4] = {o_acc[tile_idx][0], o_acc[tile_idx][1], 0.0f, 0.0f};
                mma_m16n8k16_f16(c, pa, vb, c);
                o_acc[tile_idx][0] = c[0];
                o_acc[tile_idx][1] = c[1];
            } else {
                mma_m16n8k16_f16(o_acc[tile_idx], pa, vb, o_acc[tile_idx]);
            }
        };

        for (int32_t tile_idx = 0, p0 = 0; p0 < n_iters; ++tile_idx, p0 += kBKV) {
            const int32_t cur_buf = tile_idx & 1;
            const int32_t nxt_buf = cur_buf ^ 1;
            const int32_t tile_cnt = min(kBKV, n_iters - p0);
            const int32_t cur_rows = (tile_cnt + 15) & ~15;
            const int32_t next_p0 = p0 + kBKV;
            const bool has_next = (next_p0 < n_iters);
            const bool warp_active = (warp_kv_base < tile_cnt);

            load_kv_buf(v_raw, u_kv.fp4.sV_fp4, cur_buf, cur_rows);
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_commit();
            }
            if (has_next) {
                resolve_tile(next_p0, nxt_buf);
            }

            float alpha0 = 1.0f;
            float alpha1 = 1.0f;
            uint32_t pa[4] = {0u, 0u, 0u, 0u};

            if (warp_active) {
                float s0[4] = {}, s1[4] = {};
                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const uint8_t* k_row0 = u_kv.fp4.sK_fp4 + (warp_kv_base + gid) * kRowBytesFp4;
                const uint8_t* k_row1 = u_kv.fp4.sK_fp4 + (warp_kv_base + 8 + gid) * kRowBytesFp4;
                uint32_t sc_k0[kScWords];
                uint32_t sc_k1[kScWords];
                load_sc_words(k_row0, sc_k0);
                load_sc_words(k_row1, sc_k1);

                const int32_t qr = GqaLe8 ? (lane & 7) : (lane & 15);
                const int32_t qc_lane = (lane >> 4) * 8;

                #pragma unroll
                for (int32_t sb_pair = 0; sb_pair < kNumScales; sb_pair += 2) {
                    const uint16_t p_sc0 = static_cast<uint16_t>(
                        (sc_k0[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                    const uint16_t p_sc1 = static_cast<uint16_t>(
                        (sc_k1[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                    __half2 sc0_a, sc0_b, sc1_a, sc1_b;
                    decode_fp4_scale_pair_f16(p_sc0, sc0_a, sc0_b);
                    decode_fp4_scale_pair_f16(p_sc1, sc1_a, sc1_b);

                    {
                        const int32_t sb = sb_pair;
                        uint32_t a[4];
                        qwen::qsa_ptx::ldmatrix_x4_saddr(
                            a, qwen::qsa_ptx::to_saddr(sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(qr, sb * 16 + qc_lane)));
                        uint32_t b0[2], b1[2];
                        const int32_t byte_off = sb * 8 + t_in_g;
                        e2m1_4bytes_2rows_to_f16x2(
                            k_row0[byte_off], k_row0[byte_off + 4],
                            k_row1[byte_off], k_row1[byte_off + 4],
                            sc0_a, sc1_a, b0[0], b0[1], b1[0], b1[1]);
                        mma_m16n8k16_f16(s0, a, b0, s0);
                        mma_m16n8k16_f16(s1, a, b1, s1);
                    }
                    {
                        const int32_t sb = sb_pair + 1;
                        uint32_t a[4];
                        qwen::qsa_ptx::ldmatrix_x4_saddr(
                            a, qwen::qsa_ptx::to_saddr(sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(qr, sb * 16 + qc_lane)));
                        uint32_t b0[2], b1[2];
                        const int32_t byte_off = sb * 8 + t_in_g;
                        e2m1_4bytes_2rows_to_f16x2(
                            k_row0[byte_off], k_row0[byte_off + 4],
                            k_row1[byte_off], k_row1[byte_off + 4],
                            sc0_b, sc1_b, b0[0], b0[1], b1[0], b1[1]);
                        mma_m16n8k16_f16(s0, a, b0, s0);
                        mma_m16n8k16_f16(s1, a, b1, s1);
                    }
                }
                #endif

                const uint8_t* sv_w = s_valid[cur_buf] + warp_kv_base;
                const bool v0 = (sv_w[t_in_g * 2] != 0u);
                const bool v1 = (sv_w[t_in_g * 2 + 1] != 0u);
                const bool v2 = (sv_w[8 + t_in_g * 2] != 0u);
                const bool v3 = (sv_w[8 + t_in_g * 2 + 1] != 0u);

                const bool r0_ok = (gid < gqa_ratio);
                s0[0] = (r0_ok && v0) ? (s0[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
                s0[1] = (r0_ok && v1) ? (s0[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
                s1[0] = (r0_ok && v2) ? (s1[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
                s1[1] = (r0_ok && v3) ? (s1[1] * scale_log2) : qwen::qsa_ptx::kNegInf;

                const float tile_m0 = qwen::qsa_ptx::quad_max(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
                constexpr float kTauLog2 = 8.0f;
                if (tile_m0 > qwen::qsa_ptx::kNegInfGuard) {
                    if (!(m_eff_r0 > qwen::qsa_ptx::kNegInfGuard)) {
                        m_eff_r0 = tile_m0;
                    } else if ((tile_m0 - m_eff_r0) > kTauLog2) {
                        alpha0 = qwen::qsa_ptx::fa4_poly_exp2f(m_eff_r0 - tile_m0);
                        m_eff_r0 = tile_m0;
                        l_r0 *= alpha0;
                    }
                }

                const float p0_0 = (s0[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[0] - m_eff_r0) : 0.0f;
                const float p0_1 = (s0[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[1] - m_eff_r0) : 0.0f;
                const float p1_0 = (s1[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[0] - m_eff_r0) : 0.0f;
                const float p1_1 = (s1[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[1] - m_eff_r0) : 0.0f;
                l_r0 += qwen::qsa_ptx::quad_sum((p0_0 + p0_1) + (p1_0 + p1_1));

                uint32_t pa1 = 0u, pa3 = 0u;
                if constexpr (!GqaLe8) {
                    const bool r1_ok = ((gid + 8) < gqa_ratio);
                    s0[2] = (r1_ok && v0) ? (s0[2] * scale_log2) : qwen::qsa_ptx::kNegInf;
                    s0[3] = (r1_ok && v1) ? (s0[3] * scale_log2) : qwen::qsa_ptx::kNegInf;
                    s1[2] = (r1_ok && v2) ? (s1[2] * scale_log2) : qwen::qsa_ptx::kNegInf;
                    s1[3] = (r1_ok && v3) ? (s1[3] * scale_log2) : qwen::qsa_ptx::kNegInf;

                    const float tile_m1 = qwen::qsa_ptx::quad_max(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));
                    if (tile_m1 > qwen::qsa_ptx::kNegInfGuard) {
                        if (!(m_eff_r1 > qwen::qsa_ptx::kNegInfGuard)) {
                            m_eff_r1 = tile_m1;
                        } else if ((tile_m1 - m_eff_r1) > kTauLog2) {
                            alpha1 = qwen::qsa_ptx::fa4_poly_exp2f(m_eff_r1 - tile_m1);
                            m_eff_r1 = tile_m1;
                            l_r1 *= alpha1;
                        }
                    }
                    const float p0_2 = (s0[2] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[2] - m_eff_r1) : 0.0f;
                    const float p0_3 = (s0[3] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[3] - m_eff_r1) : 0.0f;
                    const float p1_2 = (s1[2] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[2] - m_eff_r1) : 0.0f;
                    const float p1_3 = (s1[3] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[3] - m_eff_r1) : 0.0f;
                    l_r1 += qwen::qsa_ptx::quad_sum((p0_2 + p0_3) + (p1_2 + p1_3));
                    pa1 = pack_f16x2(p0_2, p0_3);
                    pa3 = pack_f16x2(p1_2, p1_3);
                }

                pa[0] = pack_f16x2(p0_0, p0_1);
                pa[1] = pa1;
                pa[2] = pack_f16x2(p1_0, p1_1);
                pa[3] = pa3;
            }

            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_wait<0>();
            }
            __syncthreads();

            if (has_next) {
                const int32_t nxt_rows = (min(kBKV, n_iters - next_p0) + 15) & ~15;
                load_kv_buf(k_raw, u_kv.fp4.sK_fp4, nxt_buf, nxt_rows);
                if (kv_aligned) {
                    qwen::qsa_ptx::cp_async_commit();
                }
            }

            if (warp_active) {
                const bool rescale0 = (alpha0 != 1.0f);
                const bool rescale1 = (!GqaLe8) && (alpha1 != 1.0f);

                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const bool is_odd = ((gid & 1) != 0);
                const int32_t pair_m = gid >> 1; // 0..3
                const int32_t row_a = warp_kv_base + (is_odd ? (8 + t_in_g * 2) : (t_in_g * 2));
                const int32_t row_b = row_a + 1;
                const uint8_t* v_row_a = u_kv.fp4.sV_fp4 + row_a * kRowBytesFp4;
                const uint8_t* v_row_b = u_kv.fp4.sV_fp4 + row_b * kRowBytesFp4;
                uint32_t sc_va[kScWords];
                uint32_t sc_vb[kScWords];
                load_sc_words(v_row_a, sc_va);
                load_sc_words(v_row_b, sc_vb);

                auto run_pv_sb = [&](int32_t sb, __half2 sca_h2, __half2 scb_h2) {
                    const int32_t t0 = sb * 2;
                    const int32_t t1 = t0 + 1;
                    if (rescale0) {
                        o_acc[t0][0] *= alpha0; o_acc[t0][1] *= alpha0;
                        o_acc[t1][0] *= alpha0; o_acc[t1][1] *= alpha0;
                    }
                    if constexpr (!GqaLe8) {
                        if (rescale1) {
                            o_acc[t0][2] *= alpha1; o_acc[t0][3] *= alpha1;
                            o_acc[t1][2] *= alpha1; o_acc[t1][3] *= alpha1;
                        }
                    }
                    const int32_t boff = sb * 8 + pair_m;
                    uint32_t pa0, pa1_w, pb0, pb1_w;
                    e2m1_4bytes_2rows_to_f16x2(
                        v_row_a[boff], v_row_a[boff + 4],
                        v_row_b[boff], v_row_b[boff + 4],
                        sca_h2, scb_h2, pa0, pa1_w, pb0, pb1_w);

                    const uint32_t ce0 = __byte_perm(pa0, pb0, 0x5410u);
                    const uint32_t co0 = __byte_perm(pa0, pb0, 0x7632u);
                    const uint32_t rv0 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce0 : co0, 4);
                    const uint32_t vb0[2] = {is_odd ? rv0 : ce0, is_odd ? co0 : rv0};
                    mma_o(t0, pa, vb0);

                    const uint32_t ce1 = __byte_perm(pa1_w, pb1_w, 0x5410u);
                    const uint32_t co1 = __byte_perm(pa1_w, pb1_w, 0x7632u);
                    const uint32_t rv1 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce1 : co1, 4);
                    const uint32_t vb1[2] = {is_odd ? rv1 : ce1, is_odd ? co1 : rv1};
                    mma_o(t1, pa, vb1);
                };

                #pragma unroll
                for (int32_t sb_pair = 0; sb_pair < kNumScales; sb_pair += 2) {
                    const uint16_t p_sca = static_cast<uint16_t>(
                        (sc_va[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                    const uint16_t p_scb = static_cast<uint16_t>(
                        (sc_vb[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                    __half2 sca_0, sca_1, scb_0, scb_1;
                    decode_fp4_scale_pair_f16(p_sca, sca_0, sca_1);
                    decode_fp4_scale_pair_f16(p_scb, scb_0, scb_1);
                    run_pv_sb(sb_pair, sca_0, scb_0);
                    run_pv_sb(sb_pair + 1, sca_1, scb_1);
                }
                #endif
            }

            if (has_next) {
                if (kv_aligned) {
                    qwen::qsa_ptx::cp_async_wait<0>();
                }
                __syncthreads();
            }
        }

        __syncthreads();

        if (t_in_g == 0) {
            u_kv.merge.m[warp_id][gid] = m_eff_r0;
            u_kv.merge.l[warp_id][gid] = l_r0;
            if constexpr (!GqaLe8) {
                u_kv.merge.m[warp_id][gid + 8] = m_eff_r1;
                u_kv.merge.l[warp_id][gid + 8] = l_r1;
            }
        }
        __syncthreads();

        auto compute_warp_norm_scale = [&](int32_t row) -> float {
            float m_max = qwen::qsa_ptx::kNegInf;
            #pragma unroll
            for (int32_t w = 0; w < kNumWarps; ++w) {
                if (u_kv.merge.l[w][row] > 0.0f) {
                    m_max = fmaxf(m_max, u_kv.merge.m[w][row]);
                }
            }
            if (!(m_max > qwen::qsa_ptx::kNegInfGuard)) return 0.0f;
            float l_tot = 0.0f;
            float my_w = 0.0f;
            #pragma unroll
            for (int32_t w = 0; w < kNumWarps; ++w) {
                const float lw = u_kv.merge.l[w][row];
                if (lw > 0.0f) {
                    const float fac = exp2f(u_kv.merge.m[w][row] - m_max);
                    l_tot += lw * fac;
                    if (w == warp_id) my_w = fac;
                }
            }
            return (l_tot > 0.0f) ? (my_w / l_tot) : 0.0f;
        };

        const float norm_r0 = compute_warp_norm_scale(gid);
        const float norm_r1 = (!GqaLe8) ? compute_warp_norm_scale(gid + 8) : 0.0f;

        for (int32_t chunk = 0; chunk < D_HEAD; chunk += kChunkCols) {
            const int32_t t_base = chunk >> 3;
            #pragma unroll
            for (int32_t ti = 0; ti < kChunkTiles; ++ti) {
                const int32_t c_loc = ti * 8 + t_in_g * 2;
                u_kv.merge.o[warp_id][gid * kChunkCols + c_loc]     = o_acc[t_base + ti][0] * norm_r0;
                u_kv.merge.o[warp_id][gid * kChunkCols + c_loc + 1] = o_acc[t_base + ti][1] * norm_r0;
                if constexpr (!GqaLe8) {
                    u_kv.merge.o[warp_id][(gid + 8) * kChunkCols + c_loc]     = o_acc[t_base + ti][2] * norm_r1;
                    u_kv.merge.o[warp_id][(gid + 8) * kChunkCols + c_loc + 1] = o_acc[t_base + ti][3] * norm_r1;
                }
            }
            __syncthreads();

            constexpr int32_t kPairsTotal = kQRows * (kChunkCols / 2);
            for (int32_t p = tid; p < kPairsTotal; p += kThreads) {
                const int32_t row = p / (kChunkCols / 2);
                const int32_t c_loc = (p - row * (kChunkCols / 2)) * 2;
                if (row < gqa_ratio) {
                    float v0 = 0.0f, v1 = 0.0f;
                    #pragma unroll
                    for (int32_t w = 0; w < kNumWarps; ++w) {
                        v0 += u_kv.merge.o[w][row * kChunkCols + c_loc];
                        v1 += u_kv.merge.o[w][row * kChunkCols + c_loc + 1];
                    }
                    const int64_t row_off = (static_cast<int64_t>(q_glob) * q_heads + q_head0 + row) * D_HEAD;
                    const int32_t c = chunk + c_loc;
                    if (gate != nullptr) {
                        const uint16_t* g_row = gate + row_off;
                        v0 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c)));
                        v1 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c + 1)));
                    }
                    *reinterpret_cast<uint32_t*>(out + row_off + c) = qwen::qsa_ptx::pack_bf16x2(v0, v1);
                }
            }
            if (chunk + kChunkCols < D_HEAD) {
                __syncthreads();
            }
        }

        if (q_glob + static_cast<int32_t>(gridDim.x) < total_q) {
            __syncthreads();
        }
    }
    qwen::qsa_ptx::pdl_trigger();
}

// Optimized 1-Query-per-CTA FP4 Sparse Prefill Tensor-Core Kernel (SM80+ / SM120a Blackwell):
// - L2-aware grid=(kv_heads, num_q_ctas): schedules both KV heads of the SAME query side-by-side
//   (sharing token_indices, block_tables, and 288B KV cache-line pairs) and gives each CTA a
//   CONTIGUOUS strip of adjacent queries (q_cta_begin..q_cta_end) so neighboring queries reuse
//   overlapping KV rows hot in L2 cache (vs striding by 2048 tokens).
// - 3-buffer circular cp.async.L2::256B pipeline (sKV[3][64*144] = 27 KiB, total SMEM = 32.1 KiB
//   <= 33.3 KiB -> 3 CTAs/SM = 12 warps/SM on SM120!) keeping TWO full 9.2 KiB tiles in flight
//   simultaneously via cp.async.wait_group 1 (hiding K(t+1) across QK^T(t)+PV(t) and V(t+1)
//   across PV(t)+QK^T(t+1)).
// - Vectorized LDS.64 + PRMT FP4 loads in QK^T and PV (halving SMEM load instructions vs LDS.U8).
template <int32_t D_HEAD, bool SkipDensePrefix = true, bool GqaLe8 = true>
__global__ void __launch_bounds__(128) qsa_sparse_per_query_gqa_tc_fp4_opt_kernel(
    const uint16_t* __restrict__ q,
    const void* __restrict__ k_raw,
    const void* __restrict__ v_raw,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_kv,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    const int32_t* __restrict__ token_indices,
    const int32_t* __restrict__ num_selected_kv,
    int32_t sparse_stride,
    int32_t batch_size,
    int32_t q_heads,
    int32_t kv_heads,
    float scale,
    int32_t dense_bypass_len
) {
    static_assert(D_HEAD == 64 || D_HEAD == 128 || D_HEAD == 256, "D_HEAD must be 64, 128, or 256");
    qwen::qsa_ptx::pdl_wait();

    constexpr int32_t kNumWarps = 4;
    constexpr int32_t kThreads = kNumWarps * 32;
    constexpr int32_t kBKV = kNumWarps * 16; // 64
    constexpr int32_t kQRows = GqaLe8 ? 8 : 16;
    constexpr int32_t kVoTiles = D_HEAD / 8;
    constexpr int32_t kOElems = GqaLe8 ? 2 : 4;
    constexpr int32_t kRowBytesFp4 = (D_HEAD >> 1) + (D_HEAD >> 4); // 144, 72, 36
    constexpr int32_t kFp4ChunksPerRow = 9;
    constexpr int32_t kFp4ChunkBytes = kRowBytesFp4 / kFp4ChunksPerRow; // 16, 8, 4
    constexpr int32_t kNumScales = D_HEAD / 16; // 16, 8, 4
    constexpr int32_t kScWords = kNumScales / 4; // 4, 2, 1
    constexpr int32_t kDataBytes = D_HEAD / 2; // 128, 64, 32
    constexpr int32_t kChunkCols = GqaLe8
        ? (D_HEAD == 256 ? 128 : (D_HEAD == 128 ? 64 : 32))
        : (D_HEAD == 256 ? 64 : (D_HEAD == 128 ? 32 : 16));
    constexpr int32_t kChunkTiles = kChunkCols / 8;

    const int32_t total_q = cu_seqlens_q[batch_size];
    const int32_t h_kv = static_cast<int32_t>(blockIdx.x);
    const int32_t q_cta = static_cast<int32_t>(blockIdx.y);
    const int32_t num_q_ctas = static_cast<int32_t>(gridDim.y);
    if (total_q <= 0 || h_kv >= kv_heads) {
        qwen::qsa_ptx::pdl_trigger();
        return;
    }
    const int32_t q_per_cta = (total_q + num_q_ctas - 1) / num_q_ctas;
    const int32_t q_cta_begin = q_cta * q_per_cta;
    const int32_t q_cta_end = min(total_q, q_cta_begin + q_per_cta);
    if (q_cta_begin >= q_cta_end) {
        qwen::qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;
    const int32_t gqa_ratio = q_heads / kv_heads;
    const int32_t q_head0 = h_kv * gqa_ratio;
    const int32_t warp_kv_base = warp_id * 16;

    __shared__ alignas(16) uint16_t sQ[kQRows * D_HEAD];
    struct MergeScratch {
        float m[kNumWarps][kQRows];
        float l[kNumWarps][kQRows];
        float o[kNumWarps][kQRows * kChunkCols];
    };
    struct Fp4KvRingSmem {
        alignas(16) uint8_t sKV[3][kBKV * kRowBytesFp4];
    };
    static_assert((kBKV * kRowBytesFp4) % 16 == 0, "FP4 KV buffer must be 16-byte aligned");
    static_assert(sizeof(MergeScratch) <= sizeof(Fp4KvRingSmem), "MergeScratch must fit inside Fp4KvRingSmem");
    union alignas(16) KvOrMergeSmem {
        Fp4KvRingSmem fp4;
        MergeScratch merge;
    };
    __shared__ KvOrMergeSmem u_kv;
    __shared__ int64_t s_hs[2][kBKV];
    __shared__ uint8_t s_valid[2][kBKV];

    static_assert(
        sizeof(sQ) + sizeof(u_kv) + sizeof(s_hs) + sizeof(s_valid) <= 49152,
        "3-buffer FP4 per-query kernel static SMEM must stay <= 48 KiB");

    const bool q_aligned16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
    const bool kv_aligned = (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) &
                              static_cast<uintptr_t>(kFp4ChunkBytes - 1)) == 0u);
    const float scale_log2 = scale * qwen::qsa_ptx::kLog2E;
    const bool pow2_blk = (block_size > 0) && ((block_size & (block_size - 1)) == 0);
    const int32_t blk_shift = pow2_blk ? (__ffs(block_size) - 1) : 0;
    const int32_t blk_mask = block_size - 1;

    const uint32_t perm_k = static_cast<uint32_t>(t_in_g) | (static_cast<uint32_t>(t_in_g + 4) << 4);
    const bool is_odd = ((gid & 1) != 0);
    const int32_t pair_m = gid >> 1; // 0..3
    const uint32_t perm_v = static_cast<uint32_t>(pair_m) | (static_cast<uint32_t>(pair_m + 4) << 4);

    auto load_2rows_packed4 = [&](const uint8_t* r0, const uint8_t* r1, int32_t sb, uint32_t perm_sel) -> uint32_t {
        uint32_t a0, a1, b0, b1;
        if constexpr (D_HEAD >= 128) {
            const uint2 v0 = *reinterpret_cast<const uint2*>(r0 + sb * 8);
            const uint2 v1 = *reinterpret_cast<const uint2*>(r1 + sb * 8);
            a0 = v0.x; a1 = v0.y; b0 = v1.x; b1 = v1.y;
        } else {
            a0 = *reinterpret_cast<const uint32_t*>(r0 + sb * 8);
            a1 = *reinterpret_cast<const uint32_t*>(r0 + sb * 8 + 4);
            b0 = *reinterpret_cast<const uint32_t*>(r1 + sb * 8);
            b1 = *reinterpret_cast<const uint32_t*>(r1 + sb * 8 + 4);
        }
        const uint32_t p0 = __byte_perm(a0, a1, perm_sel);
        const uint32_t p1 = __byte_perm(b0, b1, perm_sel);
        return __byte_perm(p0, p1, 0x5410u);
    };

    auto load_sc_words = [&](const uint8_t* row_ptr, uint32_t (&w)[kScWords]) {
        const uint8_t* sc_ptr = row_ptr + kDataBytes;
        if constexpr (kScWords == 4) {
            const uint4 v = *reinterpret_cast<const uint4*>(sc_ptr);
            w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        } else if constexpr (kScWords == 2) {
            const uint2 v = *reinterpret_cast<const uint2*>(sc_ptr);
            w[0] = v.x; w[1] = v.y;
        } else {
            w[0] = *reinterpret_cast<const uint32_t*>(sc_ptr);
        }
    };

    // Binary search initial sequence index for q_cta_begin.
    int32_t b_hint = 0;
    {
        int32_t lo = 0, hi = batch_size;
        while (lo + 1 < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (cu_seqlens_q[mid] <= q_cta_begin) lo = mid;
            else hi = mid;
        }
        b_hint = lo;
    }

    for (int32_t q_glob = q_cta_begin; q_glob < q_cta_end; ++q_glob) {
        if (q_glob != q_cta_begin) {
            __syncthreads();
        }
        while (b_hint + 1 < batch_size && cu_seqlens_q[b_hint + 1] <= q_glob) {
            ++b_hint;
        }
        const int32_t b_idx = b_hint;
        const int32_t q_start = cu_seqlens_q[b_idx];
        const int32_t seqlen_q = cu_seqlens_q[b_idx + 1] - q_start;
        const int32_t q_loc = q_glob - q_start;
        if (q_loc < 0 || q_loc >= seqlen_q) continue;

        const int32_t k_start = block_tables ? 0 : cu_seqlens_kv[b_idx];
        const int32_t seqlen_kv = block_tables ? cu_seqlens_kv[b_idx] : (cu_seqlens_kv[b_idx + 1] - k_start);
        const int32_t q_align = q_loc + (seqlen_kv - seqlen_q);
        const int32_t causal_len = min(seqlen_kv, q_align + 1);
        if constexpr (SkipDensePrefix) {
            if (seqlen_q <= 1 || causal_len <= dense_bypass_len) {
                continue;
            }
        }

        const bool use_sparse = (token_indices != nullptr && num_selected_kv != nullptr &&
                                 causal_len > dense_bypass_len && num_selected_kv[q_glob] < causal_len);
        const int32_t n_iters = use_sparse ? num_selected_kv[q_glob] : causal_len;
        const int32_t* q_tok_idx = use_sparse ? (token_indices + static_cast<int64_t>(q_glob) * sparse_stride) : nullptr;
        const int32_t* req_blk_tbl = block_tables ? (block_tables + static_cast<int64_t>(b_idx) * max_blocks_per_seq) : nullptr;

        auto resolve_tile = [&](int32_t p0, int32_t buf) {
            if (tid < kBKV) {
                const int32_t p = p0 + tid;
                const int32_t k_loc = (p < n_iters) ? (use_sparse ? __ldg(q_tok_idx + p) : p) : -1;
                const bool valid = (p < n_iters && k_loc >= 0 && k_loc < seqlen_kv && k_loc <= q_align);
                s_valid[buf][tid] = valid ? 1u : 0u;
                if (valid) {
                    int64_t phys_tok = 0;
                    if (req_blk_tbl && block_size > 0) {
                        const int32_t blk_idx = pow2_blk ? (k_loc >> blk_shift) : (k_loc / block_size);
                        const int32_t blk_off = pow2_blk ? (k_loc & blk_mask) : (k_loc - blk_idx * block_size);
                        phys_tok = static_cast<int64_t>(__ldg(req_blk_tbl + blk_idx)) * block_size + blk_off;
                    } else {
                        phys_tok = static_cast<int64_t>(k_start) + k_loc;
                    }
                    s_hs[buf][tid] = phys_tok * kv_heads + h_kv;
                } else {
                    s_hs[buf][tid] = -1;
                }
            }
        };

        auto load_kv_buf = [&](const void* src_raw, void* dst_smem, int32_t buf, int32_t active_rows) {
            const uint8_t* src_base = static_cast<const uint8_t*>(src_raw);
            uint8_t* dst_base = static_cast<uint8_t*>(dst_smem);
            const int32_t total_chunks = active_rows * kFp4ChunksPerRow;
            for (int32_t ci = tid; ci < total_chunks; ci += kThreads) {
                const int32_t r = ci / kFp4ChunksPerRow;
                const int32_t ch = ci - r * kFp4ChunksPerRow;
                const int64_t hs = s_hs[buf][r];
                uint8_t* dst = dst_base + r * kRowBytesFp4 + ch * kFp4ChunkBytes;
                if (hs >= 0) {
                    const uint8_t* src = src_base + hs * kRowBytesFp4 + ch * kFp4ChunkBytes;
                    if (kv_aligned) {
                        if constexpr (kFp4ChunkBytes == 16) {
                            qwen::qsa_ptx::cp_async_16_l2_256b_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                        } else if constexpr (kFp4ChunkBytes == 8) {
                            qwen::qsa_ptx::cp_async_8_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                        } else {
                            qwen::qsa_ptx::cp_async_4_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                        }
                    } else {
                        #pragma unroll
                        for (int32_t j = 0; j < kFp4ChunkBytes; ++j) dst[j] = __ldg(src + j);
                    }
                } else {
                    if constexpr (kFp4ChunkBytes == 16) {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    } else if constexpr (kFp4ChunkBytes == 8) {
                        *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
                    } else {
                        *reinterpret_cast<uint32_t*>(dst) = 0u;
                    }
                }
            }
        };

        // Load Q[gqa_ratio, D_HEAD] into swizzled FP16 sQ and resolve tile 0 together.
        for (int32_t idx = tid * 8; idx < kQRows * D_HEAD; idx += kThreads * 8) {
            const int32_t r = idx / D_HEAD;
            const int32_t c = idx - r * D_HEAD;
            uint16_t* dst = sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(r, c);
            if (r < gqa_ratio) {
                const uint16_t* src = q + (static_cast<int64_t>(q_glob) * q_heads + q_head0 + r) * D_HEAD + c;
                if (q_aligned16) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
                    *reinterpret_cast<uint4*>(dst) = make_uint4(
                        bf16x2_to_f16x2_clamped(raw.x),
                        bf16x2_to_f16x2_clamped(raw.y),
                        bf16x2_to_f16x2_clamped(raw.z),
                        bf16x2_to_f16x2_clamped(raw.w));
                } else {
                    uint32_t conv[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float f0 = fmaxf(-65504.0f, fminf(65504.0f, qwen::bf16_to_f32(__ldg(src + j * 2 + 0))));
                        const float f1 = fmaxf(-65504.0f, fminf(65504.0f, qwen::bf16_to_f32(__ldg(src + j * 2 + 1))));
                        conv[j] = pack_f16x2(f0, f1);
                    }
                    *reinterpret_cast<uint4*>(dst) = make_uint4(conv[0], conv[1], conv[2], conv[3]);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (n_iters > 0) {
            resolve_tile(0, 0);
        }
        __syncthreads();

        float o_acc[kVoTiles][kOElems] = {};
        float m_eff_r0 = qwen::qsa_ptx::kNegInf;
        float l_r0 = 0.0f;
        float m_eff_r1 = qwen::qsa_ptx::kNegInf;
        float l_r1 = 0.0f;

        auto mma_o = [&](int32_t tile_idx, const uint32_t (&pa)[4], const uint32_t (&vb)[2]) {
            if constexpr (GqaLe8) {
                float c[4] = {o_acc[tile_idx][0], o_acc[tile_idx][1], 0.0f, 0.0f};
                mma_m16n8k16_f16(c, pa, vb, c);
                o_acc[tile_idx][0] = c[0];
                o_acc[tile_idx][1] = c[1];
            } else {
                mma_m16n8k16_f16(o_acc[tile_idx], pa, vb, o_acc[tile_idx]);
            }
        };

        if (n_iters > 0) {
            // 3-buffer ring prologue: launch BOTH K(0) -> slot 0 and V(0) -> slot 1,
            // resolve tile 1 metadata, and wait<1>() so K(0) is ready while V(0) stays in flight!
            const int32_t first_rows = (min(kBKV, n_iters) + 15) & ~15;
            load_kv_buf(k_raw, u_kv.fp4.sKV[0], 0, first_rows);
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_commit();
            }
            load_kv_buf(v_raw, u_kv.fp4.sKV[1], 0, first_rows);
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_commit();
            }
            if (kBKV < n_iters) {
                resolve_tile(kBKV, 1);
            }
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_wait<1>();
            }
            __syncthreads();

            int32_t k_slot = 0;
            int32_t v_slot = 1;
            int32_t nk_slot = 2;

            for (int32_t tile_idx = 0, p0 = 0; p0 < n_iters; ++tile_idx, p0 += kBKV) {
                const int32_t cur_buf = tile_idx & 1;
                const int32_t nxt_buf = cur_buf ^ 1;
                const int32_t tile_cnt = min(kBKV, n_iters - p0);
                const int32_t next_p0 = p0 + kBKV;
                const bool has_next = (next_p0 < n_iters);
                const int32_t next2_p0 = next_p0 + kBKV;
                const bool has_next2 = (next2_p0 < n_iters);
                const bool warp_active = (warp_kv_base < tile_cnt);
                const int32_t nxt_rows = has_next ? ((min(kBKV, n_iters - next_p0) + 15) & ~15) : 0;

                // Phase A: Issue K(t+1) -> nk_slot (2 groups in flight: V(t) + K(t+1)) while running QK^T(t)!
                if (has_next) {
                    load_kv_buf(k_raw, u_kv.fp4.sKV[nk_slot], nxt_buf, nxt_rows);
                    if (kv_aligned) {
                        qwen::qsa_ptx::cp_async_commit();
                    }
                }

                float alpha0 = 1.0f;
                float alpha1 = 1.0f;
                uint32_t pa[4] = {0u, 0u, 0u, 0u};

                if (warp_active) {
                    float s0[4] = {}, s1[4] = {};
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    const uint8_t* k_row0 = u_kv.fp4.sKV[k_slot] + (warp_kv_base + gid) * kRowBytesFp4;
                    const uint8_t* k_row1 = u_kv.fp4.sKV[k_slot] + (warp_kv_base + 8 + gid) * kRowBytesFp4;
                    uint32_t sc_k0[kScWords];
                    uint32_t sc_k1[kScWords];
                    load_sc_words(k_row0, sc_k0);
                    load_sc_words(k_row1, sc_k1);

                    const int32_t qr = GqaLe8 ? (lane & 7) : (lane & 15);
                    const int32_t qc_lane = (lane >> 4) * 8;

                    #pragma unroll
                    for (int32_t sb_pair = 0; sb_pair < kNumScales; sb_pair += 2) {
                        const uint16_t p_sc0 = static_cast<uint16_t>(
                            (sc_k0[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                        const uint16_t p_sc1 = static_cast<uint16_t>(
                            (sc_k1[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                        __half2 sc0_a, sc0_b, sc1_a, sc1_b;
                        decode_fp4_scale_pair_f16(p_sc0, sc0_a, sc0_b);
                        decode_fp4_scale_pair_f16(p_sc1, sc1_a, sc1_b);

                        {
                            const int32_t sb = sb_pair;
                            uint32_t a[4];
                            qwen::qsa_ptx::ldmatrix_x4_saddr(
                                a, qwen::qsa_ptx::to_saddr(sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(qr, sb * 16 + qc_lane)));
                            uint32_t b0[2], b1[2];
                            const uint32_t pk = load_2rows_packed4(k_row0, k_row1, sb, perm_k);
                            e2m1_packed4_to_f16x2(pk, sc0_a, sc1_a, b0[0], b0[1], b1[0], b1[1]);
                            mma_m16n8k16_f16(s0, a, b0, s0);
                            mma_m16n8k16_f16(s1, a, b1, s1);
                        }
                        {
                            const int32_t sb = sb_pair + 1;
                            uint32_t a[4];
                            qwen::qsa_ptx::ldmatrix_x4_saddr(
                                a, qwen::qsa_ptx::to_saddr(sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(qr, sb * 16 + qc_lane)));
                            uint32_t b0[2], b1[2];
                            const uint32_t pk = load_2rows_packed4(k_row0, k_row1, sb, perm_k);
                            e2m1_packed4_to_f16x2(pk, sc0_b, sc1_b, b0[0], b0[1], b1[0], b1[1]);
                            mma_m16n8k16_f16(s0, a, b0, s0);
                            mma_m16n8k16_f16(s1, a, b1, s1);
                        }
                    }
                    #endif

                    const uint8_t* sv_w = s_valid[cur_buf] + warp_kv_base;
                    const bool v0 = (sv_w[t_in_g * 2] != 0u);
                    const bool v1 = (sv_w[t_in_g * 2 + 1] != 0u);
                    const bool v2 = (sv_w[8 + t_in_g * 2] != 0u);
                    const bool v3 = (sv_w[8 + t_in_g * 2 + 1] != 0u);

                    const bool r0_ok = (gid < gqa_ratio);
                    s0[0] = (r0_ok && v0) ? (s0[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
                    s0[1] = (r0_ok && v1) ? (s0[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
                    s1[0] = (r0_ok && v2) ? (s1[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
                    s1[1] = (r0_ok && v3) ? (s1[1] * scale_log2) : qwen::qsa_ptx::kNegInf;

                    const float tile_m0 = qwen::qsa_ptx::quad_max(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
                    constexpr float kTauLog2 = 8.0f;
                    if (tile_m0 > qwen::qsa_ptx::kNegInfGuard) {
                        if (!(m_eff_r0 > qwen::qsa_ptx::kNegInfGuard)) {
                            m_eff_r0 = tile_m0;
                        } else if ((tile_m0 - m_eff_r0) > kTauLog2) {
                            alpha0 = qwen::qsa_ptx::fa4_poly_exp2f(m_eff_r0 - tile_m0);
                            m_eff_r0 = tile_m0;
                            l_r0 *= alpha0;
                        }
                    }

                    const float p0_0 = (s0[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[0] - m_eff_r0) : 0.0f;
                    const float p0_1 = (s0[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[1] - m_eff_r0) : 0.0f;
                    const float p1_0 = (s1[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[0] - m_eff_r0) : 0.0f;
                    const float p1_1 = (s1[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[1] - m_eff_r0) : 0.0f;
                    l_r0 += qwen::qsa_ptx::quad_sum((p0_0 + p0_1) + (p1_0 + p1_1));

                    uint32_t pa1 = 0u, pa3 = 0u;
                    if constexpr (!GqaLe8) {
                        const bool r1_ok = ((gid + 8) < gqa_ratio);
                        s0[2] = (r1_ok && v0) ? (s0[2] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s0[3] = (r1_ok && v1) ? (s0[3] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s1[2] = (r1_ok && v2) ? (s1[2] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s1[3] = (r1_ok && v3) ? (s1[3] * scale_log2) : qwen::qsa_ptx::kNegInf;

                        const float tile_m1 = qwen::qsa_ptx::quad_max(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));
                        if (tile_m1 > qwen::qsa_ptx::kNegInfGuard) {
                            if (!(m_eff_r1 > qwen::qsa_ptx::kNegInfGuard)) {
                                m_eff_r1 = tile_m1;
                            } else if ((tile_m1 - m_eff_r1) > kTauLog2) {
                                alpha1 = qwen::qsa_ptx::fa4_poly_exp2f(m_eff_r1 - tile_m1);
                                m_eff_r1 = tile_m1;
                                l_r1 *= alpha1;
                            }
                        }
                        const float p0_2 = (s0[2] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[2] - m_eff_r1) : 0.0f;
                        const float p0_3 = (s0[3] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[3] - m_eff_r1) : 0.0f;
                        const float p1_2 = (s1[2] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[2] - m_eff_r1) : 0.0f;
                        const float p1_3 = (s1[3] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[3] - m_eff_r1) : 0.0f;
                        l_r1 += qwen::qsa_ptx::quad_sum((p0_2 + p0_3) + (p1_2 + p1_3));
                        pa1 = pack_f16x2(p0_2, p0_3);
                        pa3 = pack_f16x2(p1_2, p1_3);
                    }

                    pa[0] = pack_f16x2(p0_0, p0_1);
                    pa[1] = pa1;
                    pa[2] = pack_f16x2(p1_0, p1_1);
                    pa[3] = pa3;
                }

                // Wait for V(t) (keeping K(t+1) in flight when has_next).
                if (kv_aligned) {
                    if (has_next) {
                        qwen::qsa_ptx::cp_async_wait<1>();
                    } else {
                        qwen::qsa_ptx::cp_async_wait<0>();
                    }
                }
                __syncthreads();

                // Phase B: Issue V(t+1) -> k_slot (2 groups in flight: K(t+1) + V(t+1)) + resolve(t+2) while running PV(t)!
                if (has_next) {
                    load_kv_buf(v_raw, u_kv.fp4.sKV[k_slot], nxt_buf, nxt_rows);
                    if (kv_aligned) {
                        qwen::qsa_ptx::cp_async_commit();
                    }
                    if (has_next2) {
                        resolve_tile(next2_p0, cur_buf);
                    }
                }

                if (warp_active) {
                    const bool rescale0 = (alpha0 != 1.0f);
                    const bool rescale1 = (!GqaLe8) && (alpha1 != 1.0f);

                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    const int32_t row_a = warp_kv_base + (is_odd ? (8 + t_in_g * 2) : (t_in_g * 2));
                    const int32_t row_b = row_a + 1;
                    const uint8_t* v_row_a = u_kv.fp4.sKV[v_slot] + row_a * kRowBytesFp4;
                    const uint8_t* v_row_b = u_kv.fp4.sKV[v_slot] + row_b * kRowBytesFp4;
                    uint32_t sc_va[kScWords];
                    uint32_t sc_vb[kScWords];
                    load_sc_words(v_row_a, sc_va);
                    load_sc_words(v_row_b, sc_vb);

                    auto run_pv_sb = [&](int32_t sb, __half2 sca_h2, __half2 scb_h2) {
                        const int32_t t0 = sb * 2;
                        const int32_t t1 = t0 + 1;
                        if (rescale0) {
                            o_acc[t0][0] *= alpha0; o_acc[t0][1] *= alpha0;
                            o_acc[t1][0] *= alpha0; o_acc[t1][1] *= alpha0;
                        }
                        if constexpr (!GqaLe8) {
                            if (rescale1) {
                                o_acc[t0][2] *= alpha1; o_acc[t0][3] *= alpha1;
                                o_acc[t1][2] *= alpha1; o_acc[t1][3] *= alpha1;
                            }
                        }
                        uint32_t pa0, pa1_w, pb0, pb1_w;
                        const uint32_t pk = load_2rows_packed4(v_row_a, v_row_b, sb, perm_v);
                        e2m1_packed4_to_f16x2(pk, sca_h2, scb_h2, pa0, pa1_w, pb0, pb1_w);

                        const uint32_t ce0 = __byte_perm(pa0, pb0, 0x5410u);
                        const uint32_t co0 = __byte_perm(pa0, pb0, 0x7632u);
                        const uint32_t rv0 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce0 : co0, 4);
                        const uint32_t vb0[2] = {is_odd ? rv0 : ce0, is_odd ? co0 : rv0};
                        mma_o(t0, pa, vb0);

                        const uint32_t ce1 = __byte_perm(pa1_w, pb1_w, 0x5410u);
                        const uint32_t co1 = __byte_perm(pa1_w, pb1_w, 0x7632u);
                        const uint32_t rv1 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce1 : co1, 4);
                        const uint32_t vb1[2] = {is_odd ? rv1 : ce1, is_odd ? co1 : rv1};
                        mma_o(t1, pa, vb1);
                    };

                    #pragma unroll
                    for (int32_t sb_pair = 0; sb_pair < kNumScales; sb_pair += 2) {
                        const uint16_t p_sca = static_cast<uint16_t>(
                            (sc_va[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                        const uint16_t p_scb = static_cast<uint16_t>(
                            (sc_vb[sb_pair >> 2] >> ((sb_pair & 2) * 8)) & 0xFFFFu);
                        __half2 sca_0, sca_1, scb_0, scb_1;
                        decode_fp4_scale_pair_f16(p_sca, sca_0, sca_1);
                        decode_fp4_scale_pair_f16(p_scb, scb_0, scb_1);
                        run_pv_sb(sb_pair, sca_0, scb_0);
                        run_pv_sb(sb_pair + 1, sca_1, scb_1);
                    }
                    #endif
                }

                if (has_next) {
                    if (kv_aligned) {
                        qwen::qsa_ptx::cp_async_wait<1>();
                    }
                    __syncthreads();
                }

                const int32_t old_k = k_slot;
                const int32_t old_v = v_slot;
                k_slot = nk_slot;
                v_slot = old_k;
                nk_slot = old_v;
            }
        }

        __syncthreads();

        if (t_in_g == 0) {
            u_kv.merge.m[warp_id][gid] = m_eff_r0;
            u_kv.merge.l[warp_id][gid] = l_r0;
            if constexpr (!GqaLe8) {
                u_kv.merge.m[warp_id][gid + 8] = m_eff_r1;
                u_kv.merge.l[warp_id][gid + 8] = l_r1;
            }
        }
        __syncthreads();

        auto compute_warp_norm_scale = [&](int32_t row) -> float {
            float m_max = qwen::qsa_ptx::kNegInf;
            #pragma unroll
            for (int32_t w = 0; w < kNumWarps; ++w) {
                if (u_kv.merge.l[w][row] > 0.0f) {
                    m_max = fmaxf(m_max, u_kv.merge.m[w][row]);
                }
            }
            if (!(m_max > qwen::qsa_ptx::kNegInfGuard)) return 0.0f;
            float l_tot = 0.0f;
            float my_w = 0.0f;
            #pragma unroll
            for (int32_t w = 0; w < kNumWarps; ++w) {
                const float lw = u_kv.merge.l[w][row];
                if (lw > 0.0f) {
                    const float fac = exp2f(u_kv.merge.m[w][row] - m_max);
                    l_tot += lw * fac;
                    if (w == warp_id) my_w = fac;
                }
            }
            return (l_tot > 0.0f) ? (my_w / l_tot) : 0.0f;
        };

        const float norm_r0 = compute_warp_norm_scale(gid);
        const float norm_r1 = (!GqaLe8) ? compute_warp_norm_scale(gid + 8) : 0.0f;

        for (int32_t chunk = 0; chunk < D_HEAD; chunk += kChunkCols) {
            const int32_t t_base = chunk >> 3;
            #pragma unroll
            for (int32_t ti = 0; ti < kChunkTiles; ++ti) {
                const int32_t c_loc = ti * 8 + t_in_g * 2;
                u_kv.merge.o[warp_id][gid * kChunkCols + c_loc]     = o_acc[t_base + ti][0] * norm_r0;
                u_kv.merge.o[warp_id][gid * kChunkCols + c_loc + 1] = o_acc[t_base + ti][1] * norm_r0;
                if constexpr (!GqaLe8) {
                    u_kv.merge.o[warp_id][(gid + 8) * kChunkCols + c_loc]     = o_acc[t_base + ti][2] * norm_r1;
                    u_kv.merge.o[warp_id][(gid + 8) * kChunkCols + c_loc + 1] = o_acc[t_base + ti][3] * norm_r1;
                }
            }
            __syncthreads();

            constexpr int32_t kPairsTotal = kQRows * (kChunkCols / 2);
            for (int32_t p = tid; p < kPairsTotal; p += kThreads) {
                const int32_t row = p / (kChunkCols / 2);
                const int32_t c_loc = (p - row * (kChunkCols / 2)) * 2;
                if (row < gqa_ratio) {
                    float v0 = 0.0f, v1 = 0.0f;
                    #pragma unroll
                    for (int32_t w = 0; w < kNumWarps; ++w) {
                        v0 += u_kv.merge.o[w][row * kChunkCols + c_loc];
                        v1 += u_kv.merge.o[w][row * kChunkCols + c_loc + 1];
                    }
                    const int64_t row_off = (static_cast<int64_t>(q_glob) * q_heads + q_head0 + row) * D_HEAD;
                    const int32_t c = chunk + c_loc;
                    if (gate != nullptr) {
                        const uint16_t* g_row = gate + row_off;
                        v0 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c)));
                        v1 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c + 1)));
                    }
                    *reinterpret_cast<uint32_t*>(out + row_off + c) = qwen::qsa_ptx::pack_bf16x2(v0, v1);
                }
            }
            if (chunk + kChunkCols < D_HEAD) {
                __syncthreads();
            }
        }
    }
    qwen::qsa_ptx::pdl_trigger();
}

// Sprint 33 Split-D 3-Buffer FP4 Per-Query Sparse Prefill Tensor-Core Kernel (SM80+ / SM120a Blackwell):
// Root-cause fixes over baseline qsa_sparse_per_query_gqa_tc_fp4_kernel (29% peak BW, 4,543 us/call)
// and Sprint 32 opt_kernel (+220 ms regression from 32.1 KiB SMEM dropping 4->3 CTAs/SM + persistent tail):
// 1. Split-D 4-warp decomposition (2 kv_warps x 2 d_warps, kBKV = 32):
//    - Cuts o_acc register footprint IN HALF (64 -> 32 regs/thread for D=256, GqaLe8) and scale regs
//      IN HALF (8 -> 4 regs), guaranteeing ZERO register spills at 4 CTAs/SM (__launch_bounds__(128, 4)).
//    - Shrinks 3-buffer ring sKV[3][32*144] to 13.8 KiB -> total static SMEM = 20.0 KiB (<= 24 KiB!),
//      preserving full 4 CTAs/SM (16 warps/SM) on SM120 (vs 32.1 KiB / 3 CTAs/SM in Sprint 32 opt_kernel).
// 2. Full 2-group-in-flight 3-buffer cp.async.cg pipeline (ZERO wait<0> drain inside the tile loop!):
//    - K(t+1) overlaps with QK^T(t) + Softmax(t) + PV(t); V(t+1) overlaps with Softmax(t) + PV(t) + QK^T(t+1).
//    - Uses 3-operand cp.async.cg (no dynamic src-size operand, no L2::256B group-boundary overfetch).
//    - Precomputes chunk (r, ch_byte_off) ONCE outside the loop (eliminating /9 & *144 per chunk),
//      stores byte-scaled s_byte_off[2][32] in resolve_tile (warp 0), and packs 32 valid flags into a
//      single uint32_t __ballot_sync bitmask s_valid_mask[2] (8 B).
// 3. L2-aware 1-query-per-CTA grid=(kv_heads, 8192):
//    - Co-schedules both KV heads of the SAME query q side-by-side (sharing token_indices, block_tables,
//      and interleaved 288 B K/V 128 B L2 cache lines), keeps adjacent queries in the same wave for
//      cross-query L2 reuse, and eliminates the 4-query persistent-loop wave tail (16,384 CTAs = 21.8 waves).
// 4. Vectorized LDS.64 + PRMT FP4 loads in QK^T & PV (halving SMEM load instructions) and 2-way (vs 4-way)
//    epilogue warp reduction.
template <int32_t D_HEAD, bool SkipDensePrefix = true, bool GqaLe8 = true>
__global__ void __launch_bounds__(128, GqaLe8 ? 4 : 3) qsa_sparse_per_query_gqa_tc_fp4_s33_kernel(
    const uint16_t* __restrict__ q,
    const void* __restrict__ k_raw,
    const void* __restrict__ v_raw,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_kv,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    const int32_t* __restrict__ token_indices,
    const int32_t* __restrict__ num_selected_kv,
    int32_t sparse_stride,
    int32_t batch_size,
    int32_t q_heads,
    int32_t kv_heads,
    float scale,
    int32_t dense_bypass_len
) {
    static_assert(D_HEAD == 64 || D_HEAD == 128 || D_HEAD == 256, "D_HEAD must be 64, 128, or 256");
    qwen::qsa_ptx::pdl_wait();

    constexpr int32_t kNumWarps = 4;
    constexpr int32_t kThreads = kNumWarps * 32;
    constexpr int32_t kNumKvWarps = 2;
    constexpr int32_t kBKV = kNumKvWarps * 16; // 32
    constexpr int32_t kQRows = GqaLe8 ? 8 : 16;
    constexpr int32_t kHalfD = D_HEAD / 2; // 128, 64, 32
    constexpr int32_t kVoTiles = D_HEAD / 8;
    constexpr int32_t kHalfVoTiles = kVoTiles / 2; // 16, 8, 4
    constexpr int32_t kOElems = GqaLe8 ? 2 : 4;
    constexpr int32_t kRowBytesFp4 = (D_HEAD >> 1) + (D_HEAD >> 4); // 144, 72, 36
    constexpr int32_t kFp4ChunksPerRow = 9;
    constexpr int32_t kFp4ChunkBytes = kRowBytesFp4 / kFp4ChunksPerRow; // 16, 8, 4
    constexpr int32_t kNumScales = D_HEAD / 16; // 16, 8, 4
    constexpr int32_t kHalfScales = kNumScales / 2; // 8, 4, 2
    constexpr int32_t kHalfScWords = (kHalfScales >= 4) ? (kHalfScales / 4) : 1; // 2, 1, 1
    constexpr int32_t kDataBytes = D_HEAD / 2; // 128, 64, 32
    constexpr int32_t kChunkColsPerD = GqaLe8 ? (kHalfD / 2) : (kHalfD / 4); // 64/32/16 or 32/16/8
    constexpr int32_t kChunkTiles = kChunkColsPerD / 8;

    const int32_t total_q = cu_seqlens_q[batch_size];
    const int32_t h_kv = static_cast<int32_t>(blockIdx.x);
    const int32_t q_cta = static_cast<int32_t>(blockIdx.y);
    const int32_t num_q_ctas = static_cast<int32_t>(gridDim.y);
    if (total_q <= 0 || h_kv >= kv_heads) {
        qwen::qsa_ptx::pdl_trigger();
        return;
    }

    int32_t q_cta_begin, q_cta_end;
    if (total_q <= num_q_ctas) {
        if (q_cta >= total_q) {
            qwen::qsa_ptx::pdl_trigger();
            return;
        }
        q_cta_begin = q_cta;
        q_cta_end = q_cta + 1;
    } else {
        const int32_t q_per_cta = (total_q + num_q_ctas - 1) / num_q_ctas;
        q_cta_begin = q_cta * q_per_cta;
        q_cta_end = min(total_q, q_cta_begin + q_per_cta);
        if (q_cta_begin >= q_cta_end) {
            qwen::qsa_ptx::pdl_trigger();
            return;
        }
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t kv_warp = warp_id >> 1; // 0..1
    const int32_t d_warp = warp_id & 1;   // 0..1
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;
    const int32_t gqa_ratio = q_heads / kv_heads;
    const int32_t q_head0 = h_kv * gqa_ratio;
    const int32_t warp_kv_base = kv_warp * 16;
    const int32_t sb_start = d_warp * kHalfScales;

    __shared__ alignas(16) uint16_t sQ[kQRows * D_HEAD];
    struct MergeScratch {
        float m[kNumKvWarps][kQRows];
        float l[kNumKvWarps][kQRows];
        float o[kNumKvWarps][2][kQRows * kChunkColsPerD];
    };
    struct Fp4KvRingSmem {
        alignas(16) uint8_t sKV[3][kBKV * kRowBytesFp4];
    };
    static_assert((kBKV * kRowBytesFp4) % 16 == 0, "FP4 KV ring buffer must be 16-byte aligned");
    static_assert(sizeof(MergeScratch) <= sizeof(Fp4KvRingSmem), "MergeScratch must fit inside Fp4KvRingSmem");
    union alignas(16) KvOrMergeSmem {
        Fp4KvRingSmem fp4;
        MergeScratch merge;
    };
    __shared__ KvOrMergeSmem u_kv;
    __shared__ alignas(16) float4 s_qk[kNumKvWarps][2][GqaLe8 ? 32 : 64];
    __shared__ int64_t s_byte_off[2][kBKV];
    __shared__ uint32_t s_valid_mask[2];

    static_assert(
        !GqaLe8 || (sizeof(sQ) + sizeof(u_kv) + sizeof(s_qk) + sizeof(s_byte_off) + sizeof(s_valid_mask) <= 24576),
        "S33 FP4 per-query kernel static SMEM for GqaLe8 must stay <= 24 KiB (4 CTAs/SM on SM120)");
    static_assert(
        sizeof(sQ) + sizeof(u_kv) + sizeof(s_qk) + sizeof(s_byte_off) + sizeof(s_valid_mask) <= 32768,
        "S33 FP4 per-query kernel static SMEM must stay <= 32 KiB");

    const bool q_aligned16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
    const bool kv_aligned = (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) &
                              static_cast<uintptr_t>(kFp4ChunkBytes - 1)) == 0u);
    const bool gate_aligned4 = (gate != nullptr) && ((reinterpret_cast<uintptr_t>(gate) & 3u) == 0u);
    const float scale_log2 = scale * qwen::qsa_ptx::kLog2E;
    const bool pow2_blk = (block_size > 0) && ((block_size & (block_size - 1)) == 0);
    const int32_t blk_shift = pow2_blk ? (__ffs(block_size) - 1) : 0;
    const int32_t blk_mask = block_size - 1;

    // Precompute the 3 chunk coordinates for kBKV=32 (288 chunks / 128 threads -> 2 or 3 chunks/thread),
    // eliminating all integer division (/9) and *144 multiplies from the inner tile loop.
    const int32_t r0_c = tid / kFp4ChunksPerRow;
    const int32_t ch0_b = (tid - r0_c * kFp4ChunksPerRow) * kFp4ChunkBytes;
    const int32_t ci1 = tid + kThreads;
    const int32_t r1_c = ci1 / kFp4ChunksPerRow;
    const int32_t ch1_b = (ci1 - r1_c * kFp4ChunksPerRow) * kFp4ChunkBytes;
    const int32_t ci2 = tid + 2 * kThreads;
    const int32_t r2_c = (tid < 32) ? (ci2 / kFp4ChunksPerRow) : 0;
    const int32_t ch2_b = (tid < 32) ? ((ci2 - r2_c * kFp4ChunksPerRow) * kFp4ChunkBytes) : 0;

    const uint32_t perm_k = static_cast<uint32_t>(t_in_g) | (static_cast<uint32_t>(t_in_g + 4) << 4);
    const bool is_odd = ((gid & 1) != 0);
    const int32_t pair_m = gid >> 1; // 0..3
    const uint32_t perm_v = static_cast<uint32_t>(pair_m) | (static_cast<uint32_t>(pair_m + 4) << 4);

    auto load_2rows_packed4 = [&](const uint8_t* r0, const uint8_t* r1, int32_t sb, uint32_t perm_sel) -> uint32_t {
        uint32_t a0, a1, b0, b1;
        if constexpr (D_HEAD >= 128) {
            const uint2 v0 = *reinterpret_cast<const uint2*>(r0 + sb * 8);
            const uint2 v1 = *reinterpret_cast<const uint2*>(r1 + sb * 8);
            a0 = v0.x; a1 = v0.y; b0 = v1.x; b1 = v1.y;
        } else {
            a0 = *reinterpret_cast<const uint32_t*>(r0 + sb * 8);
            a1 = *reinterpret_cast<const uint32_t*>(r0 + sb * 8 + 4);
            b0 = *reinterpret_cast<const uint32_t*>(r1 + sb * 8);
            b1 = *reinterpret_cast<const uint32_t*>(r1 + sb * 8 + 4);
        }
        const uint32_t p0 = __byte_perm(a0, a1, perm_sel);
        const uint32_t p1 = __byte_perm(b0, b1, perm_sel);
        return __byte_perm(p0, p1, 0x5410u);
    };

    auto load_half_sc_words = [&](const uint8_t* row_ptr, uint32_t (&w)[kHalfScWords]) {
        const uint8_t* sc_ptr = row_ptr + kDataBytes + d_warp * kHalfScales;
        if constexpr (kHalfScales == 8) {
            const uint2 v = *reinterpret_cast<const uint2*>(sc_ptr);
            w[0] = v.x; w[1] = v.y;
        } else if constexpr (kHalfScales == 4) {
            w[0] = *reinterpret_cast<const uint32_t*>(sc_ptr);
        } else {
            w[0] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sc_ptr));
        }
    };

    auto issue_chunk = [&](const uint8_t* src_base, uint8_t* dst_base, int32_t buf,
                           int32_t ci, int32_t r, int32_t ch_b) {
        const int64_t boff = s_byte_off[buf][r];
        uint8_t* dst = dst_base + ci * kFp4ChunkBytes;
        if (boff >= 0) {
            const uint8_t* src = src_base + boff + ch_b;
            if (kv_aligned) {
                if constexpr (kFp4ChunkBytes == 16) {
                    qwen::qsa_ptx::cp_async_16_cg_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                } else if constexpr (kFp4ChunkBytes == 8) {
                    qwen::qsa_ptx::cp_async_8_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                } else {
                    qwen::qsa_ptx::cp_async_4_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                }
            } else {
                #pragma unroll
                for (int32_t j = 0; j < kFp4ChunkBytes; ++j) dst[j] = __ldg(src + j);
            }
        } else {
            if constexpr (kFp4ChunkBytes == 16) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            } else if constexpr (kFp4ChunkBytes == 8) {
                *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
            } else {
                *reinterpret_cast<uint32_t*>(dst) = 0u;
            }
        }
    };

    auto load_kv_buf = [&](const void* src_raw, void* dst_smem, int32_t buf, int32_t active_rows) {
        const uint8_t* src_base = static_cast<const uint8_t*>(src_raw);
        uint8_t* dst_base = static_cast<uint8_t*>(dst_smem);
        const int32_t total_chunks = active_rows * kFp4ChunksPerRow;
        issue_chunk(src_base, dst_base, buf, tid, r0_c, ch0_b);
        if (ci1 < total_chunks) {
            issue_chunk(src_base, dst_base, buf, ci1, r1_c, ch1_b);
        }
        if (tid < 32 && ci2 < total_chunks) {
            issue_chunk(src_base, dst_base, buf, ci2, r2_c, ch2_b);
        }
    };

    int32_t b_hint = 0;
    if (batch_size > 1) {
        int32_t lo = 0, hi = batch_size;
        while (lo + 1 < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (cu_seqlens_q[mid] <= q_cta_begin) lo = mid;
            else hi = mid;
        }
        b_hint = lo;
    }

    for (int32_t q_glob = q_cta_begin; q_glob < q_cta_end; ++q_glob) {
        if (q_glob != q_cta_begin) {
            __syncthreads();
        }
        while (b_hint + 1 < batch_size && cu_seqlens_q[b_hint + 1] <= q_glob) {
            ++b_hint;
        }
        const int32_t b_idx = b_hint;
        const int32_t q_start = cu_seqlens_q[b_idx];
        const int32_t seqlen_q = cu_seqlens_q[b_idx + 1] - q_start;
        const int32_t q_loc = q_glob - q_start;
        if (q_loc < 0 || q_loc >= seqlen_q) continue;

        const int32_t k_start = block_tables ? 0 : cu_seqlens_kv[b_idx];
        const int32_t seqlen_kv = block_tables ? cu_seqlens_kv[b_idx] : (cu_seqlens_kv[b_idx + 1] - k_start);
        const int32_t q_align = q_loc + (seqlen_kv - seqlen_q);
        const int32_t causal_len = min(seqlen_kv, q_align + 1);
        if constexpr (SkipDensePrefix) {
            if (seqlen_q <= 1 || causal_len <= dense_bypass_len) {
                continue;
            }
        }

        const bool use_sparse = (token_indices != nullptr && num_selected_kv != nullptr &&
                                 causal_len > dense_bypass_len && num_selected_kv[q_glob] < causal_len);
        const int32_t n_iters = use_sparse ? num_selected_kv[q_glob] : causal_len;
        const int32_t* q_tok_idx = use_sparse ? (token_indices + static_cast<int64_t>(q_glob) * sparse_stride) : nullptr;
        const int32_t* req_blk_tbl = block_tables ? (block_tables + static_cast<int64_t>(b_idx) * max_blocks_per_seq) : nullptr;

        auto resolve_tile = [&](int32_t p0, int32_t buf) {
            if (tid < kBKV) {
                const int32_t p = p0 + tid;
                const int32_t k_loc = (p < n_iters) ? (use_sparse ? __ldg(q_tok_idx + p) : p) : -1;
                const bool valid = (p < n_iters && k_loc >= 0 && k_loc < seqlen_kv && k_loc <= q_align);
                const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, valid);
                if (tid == 0) {
                    s_valid_mask[buf] = vmask;
                }
                if (valid) {
                    int64_t phys_tok = 0;
                    if (req_blk_tbl && block_size > 0) {
                        const int32_t blk_idx = pow2_blk ? (k_loc >> blk_shift) : (k_loc / block_size);
                        const int32_t blk_off = pow2_blk ? (k_loc & blk_mask) : (k_loc - blk_idx * block_size);
                        phys_tok = static_cast<int64_t>(__ldg(req_blk_tbl + blk_idx)) * block_size + blk_off;
                    } else {
                        phys_tok = static_cast<int64_t>(k_start) + k_loc;
                    }
                    s_byte_off[buf][tid] = (phys_tok * kv_heads + h_kv) * kRowBytesFp4;
                } else {
                    s_byte_off[buf][tid] = -1;
                }
            }
        };

        // Load Q[gqa_ratio, D_HEAD] into swizzled FP16 sQ and resolve tile 0 in parallel.
        for (int32_t idx = tid * 8; idx < kQRows * D_HEAD; idx += kThreads * 8) {
            const int32_t r = idx / D_HEAD;
            const int32_t c = idx - r * D_HEAD;
            uint16_t* dst = sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(r, c);
            if (r < gqa_ratio) {
                const uint16_t* src = q + (static_cast<int64_t>(q_glob) * q_heads + q_head0 + r) * D_HEAD + c;
                if (q_aligned16) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
                    *reinterpret_cast<uint4*>(dst) = make_uint4(
                        bf16x2_to_f16x2_clamped(raw.x),
                        bf16x2_to_f16x2_clamped(raw.y),
                        bf16x2_to_f16x2_clamped(raw.z),
                        bf16x2_to_f16x2_clamped(raw.w));
                } else {
                    uint32_t conv[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float f0 = fmaxf(-65504.0f, fminf(65504.0f, qwen::bf16_to_f32(__ldg(src + j * 2 + 0))));
                        const float f1 = fmaxf(-65504.0f, fminf(65504.0f, qwen::bf16_to_f32(__ldg(src + j * 2 + 1))));
                        conv[j] = pack_f16x2(f0, f1);
                    }
                    *reinterpret_cast<uint4*>(dst) = make_uint4(conv[0], conv[1], conv[2], conv[3]);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (n_iters > 0) {
            resolve_tile(0, 0);
        }
        __syncthreads();

        float o_acc[kHalfVoTiles][kOElems] = {};
        float m_eff_r0 = qwen::qsa_ptx::kNegInf;
        float l_r0 = 0.0f;
        float m_eff_r1 = qwen::qsa_ptx::kNegInf;
        float l_r1 = 0.0f;

        auto mma_o = [&](int32_t tile_idx, const uint32_t (&pa)[4], const uint32_t (&vb)[2]) {
            if constexpr (GqaLe8) {
                float c[4] = {o_acc[tile_idx][0], o_acc[tile_idx][1], 0.0f, 0.0f};
                mma_m16n8k16_f16(c, pa, vb, c);
                o_acc[tile_idx][0] = c[0];
                o_acc[tile_idx][1] = c[1];
            } else {
                mma_m16n8k16_f16(o_acc[tile_idx], pa, vb, o_acc[tile_idx]);
            }
        };

        if (n_iters > 0) {
            // 3-buffer ring prologue: launch BOTH K(0) -> slot 0 and V(0) -> slot 1,
            // resolve tile 1 metadata, and wait<1>() so K(0) is ready while V(0) stays in flight.
            const int32_t first_rows = (min(kBKV, n_iters) + 15) & ~15;
            load_kv_buf(k_raw, u_kv.fp4.sKV[0], 0, first_rows);
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_commit();
            }
            load_kv_buf(v_raw, u_kv.fp4.sKV[1], 0, first_rows);
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_commit();
            }
            if (kBKV < n_iters) {
                resolve_tile(kBKV, 1);
            }
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_wait<1>();
            }
            __syncthreads();

            int32_t k_slot = 0;
            int32_t v_slot = 1;
            int32_t nk_slot = 2;

            for (int32_t tile_idx = 0, p0 = 0; p0 < n_iters; ++tile_idx, p0 += kBKV) {
                const int32_t cur_buf = tile_idx & 1;
                const int32_t nxt_buf = cur_buf ^ 1;
                const int32_t tile_cnt = min(kBKV, n_iters - p0);
                const int32_t next_p0 = p0 + kBKV;
                const bool has_next = (next_p0 < n_iters);
                const int32_t next2_p0 = next_p0 + kBKV;
                const bool has_next2 = (next2_p0 < n_iters);
                const bool warp_active = (warp_kv_base < tile_cnt);
                const int32_t nxt_rows = has_next ? ((min(kBKV, n_iters - next_p0) + 15) & ~15) : 0;

                // Snapshot cur_vmask into a register BEFORE Phase B's resolve_tile(t+2, cur_buf) overwrites it.
                const uint32_t cur_vmask = s_valid_mask[cur_buf];

                // Phase A: Issue K(t+1) -> nk_slot (2 groups in flight: V(t) + K(t+1)) while running partial QK^T(t).
                if (has_next) {
                    load_kv_buf(k_raw, u_kv.fp4.sKV[nk_slot], nxt_buf, nxt_rows);
                    if (kv_aligned) {
                        qwen::qsa_ptx::cp_async_commit();
                    }
                }

                float s0[4] = {}, s1[4] = {};
                if (warp_active) {
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    const uint8_t* k_row0 = u_kv.fp4.sKV[k_slot] + (warp_kv_base + gid) * kRowBytesFp4;
                    const uint8_t* k_row1 = u_kv.fp4.sKV[k_slot] + (warp_kv_base + 8 + gid) * kRowBytesFp4;
                    uint32_t sc_k0[kHalfScWords];
                    uint32_t sc_k1[kHalfScWords];
                    load_half_sc_words(k_row0, sc_k0);
                    load_half_sc_words(k_row1, sc_k1);

                    const int32_t qr = GqaLe8 ? (lane & 7) : (lane & 15);
                    const int32_t qc_lane = (lane >> 4) * 8;

                    #pragma unroll
                    for (int32_t sb_loc = 0; sb_loc < kHalfScales; sb_loc += 2) {
                        const uint16_t p_sc0 = static_cast<uint16_t>(
                            (sc_k0[sb_loc >> 2] >> ((sb_loc & 2) * 8)) & 0xFFFFu);
                        const uint16_t p_sc1 = static_cast<uint16_t>(
                            (sc_k1[sb_loc >> 2] >> ((sb_loc & 2) * 8)) & 0xFFFFu);
                        __half2 sc0_a, sc0_b, sc1_a, sc1_b;
                        decode_fp4_scale_pair_f16(p_sc0, sc0_a, sc0_b);
                        decode_fp4_scale_pair_f16(p_sc1, sc1_a, sc1_b);

                        {
                            const int32_t sb = sb_start + sb_loc;
                            uint32_t a[4];
                            qwen::qsa_ptx::ldmatrix_x4_saddr(
                                a, qwen::qsa_ptx::to_saddr(sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(qr, sb * 16 + qc_lane)));
                            uint32_t b0[2], b1[2];
                            const uint32_t pk = load_2rows_packed4(k_row0, k_row1, sb, perm_k);
                            e2m1_packed4_to_f16x2(pk, sc0_a, sc1_a, b0[0], b0[1], b1[0], b1[1]);
                            mma_m16n8k16_f16(s0, a, b0, s0);
                            mma_m16n8k16_f16(s1, a, b1, s1);
                        }
                        {
                            const int32_t sb = sb_start + sb_loc + 1;
                            uint32_t a[4];
                            qwen::qsa_ptx::ldmatrix_x4_saddr(
                                a, qwen::qsa_ptx::to_saddr(sQ + qwen::qsa_ptx::swizzle_off<D_HEAD>(qr, sb * 16 + qc_lane)));
                            uint32_t b0[2], b1[2];
                            const uint32_t pk = load_2rows_packed4(k_row0, k_row1, sb, perm_k);
                            e2m1_packed4_to_f16x2(pk, sc0_b, sc1_b, b0[0], b0[1], b1[0], b1[1]);
                            mma_m16n8k16_f16(s0, a, b0, s0);
                            mma_m16n8k16_f16(s1, a, b1, s1);
                        }
                    }
                    #endif

                    // Publish this d_warp's partial QK^T scores before the shared V(t) barrier.
                    s_qk[kv_warp][d_warp][lane] = make_float4(s0[0], s0[1], s1[0], s1[1]);
                    if constexpr (!GqaLe8) {
                        s_qk[kv_warp][d_warp][lane + 32] = make_float4(s0[2], s0[3], s1[2], s1[3]);
                    }
                }

                // Wait for V(t) (keeping K(t+1) in flight when has_next) and synchronize s_qk partials.
                if (kv_aligned) {
                    if (has_next) {
                        qwen::qsa_ptx::cp_async_wait<1>();
                    } else {
                        qwen::qsa_ptx::cp_async_wait<0>();
                    }
                }
                __syncthreads();

                // Phase B: Issue V(t+1) -> k_slot (2 groups in flight: K(t+1) + V(t+1)) + resolve(t+2)
                // while running Softmax(t) + PV(t).
                if (has_next) {
                    load_kv_buf(v_raw, u_kv.fp4.sKV[k_slot], nxt_buf, nxt_rows);
                    if (kv_aligned) {
                        qwen::qsa_ptx::cp_async_commit();
                    }
                    if (has_next2) {
                        resolve_tile(next2_p0, cur_buf);
                    }
                }

                if (warp_active) {
                    // Combine partial QK^T scores from peer d_warp (commutative FP32 add -> bit-identical on both d_warps).
                    const float4 peer0 = s_qk[kv_warp][d_warp ^ 1][lane];
                    s0[0] += peer0.x;
                    s0[1] += peer0.y;
                    s1[0] += peer0.z;
                    s1[1] += peer0.w;

                    const uint32_t vm = cur_vmask >> warp_kv_base;
                    const bool v0 = ((vm >> (t_in_g * 2)) & 1u) != 0u;
                    const bool v1 = ((vm >> (t_in_g * 2 + 1)) & 1u) != 0u;
                    const bool v2 = ((vm >> (8 + t_in_g * 2)) & 1u) != 0u;
                    const bool v3 = ((vm >> (8 + t_in_g * 2 + 1)) & 1u) != 0u;

                    float alpha0 = 1.0f;
                    float alpha1 = 1.0f;
                    const bool r0_ok = (gid < gqa_ratio);
                    s0[0] = (r0_ok && v0) ? (s0[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
                    s0[1] = (r0_ok && v1) ? (s0[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
                    s1[0] = (r0_ok && v2) ? (s1[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
                    s1[1] = (r0_ok && v3) ? (s1[1] * scale_log2) : qwen::qsa_ptx::kNegInf;

                    const float tile_m0 = qwen::qsa_ptx::quad_max(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
                    constexpr float kTauLog2 = 8.0f;
                    if (tile_m0 > qwen::qsa_ptx::kNegInfGuard) {
                        if (!(m_eff_r0 > qwen::qsa_ptx::kNegInfGuard)) {
                            m_eff_r0 = tile_m0;
                        } else if ((tile_m0 - m_eff_r0) > kTauLog2) {
                            alpha0 = qwen::qsa_ptx::fa4_poly_exp2f(m_eff_r0 - tile_m0);
                            m_eff_r0 = tile_m0;
                            l_r0 *= alpha0;
                        }
                    }

                    const float p0_0 = (s0[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[0] - m_eff_r0) : 0.0f;
                    const float p0_1 = (s0[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[1] - m_eff_r0) : 0.0f;
                    const float p1_0 = (s1[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[0] - m_eff_r0) : 0.0f;
                    const float p1_1 = (s1[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[1] - m_eff_r0) : 0.0f;
                    l_r0 += qwen::qsa_ptx::quad_sum((p0_0 + p0_1) + (p1_0 + p1_1));

                    uint32_t pa1 = 0u, pa3 = 0u;
                    if constexpr (!GqaLe8) {
                        const float4 peer1 = s_qk[kv_warp][d_warp ^ 1][lane + 32];
                        s0[2] += peer1.x;
                        s0[3] += peer1.y;
                        s1[2] += peer1.z;
                        s1[3] += peer1.w;

                        const bool r1_ok = ((gid + 8) < gqa_ratio);
                        s0[2] = (r1_ok && v0) ? (s0[2] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s0[3] = (r1_ok && v1) ? (s0[3] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s1[2] = (r1_ok && v2) ? (s1[2] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s1[3] = (r1_ok && v3) ? (s1[3] * scale_log2) : qwen::qsa_ptx::kNegInf;

                        const float tile_m1 = qwen::qsa_ptx::quad_max(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));
                        if (tile_m1 > qwen::qsa_ptx::kNegInfGuard) {
                            if (!(m_eff_r1 > qwen::qsa_ptx::kNegInfGuard)) {
                                m_eff_r1 = tile_m1;
                            } else if ((tile_m1 - m_eff_r1) > kTauLog2) {
                                alpha1 = qwen::qsa_ptx::fa4_poly_exp2f(m_eff_r1 - tile_m1);
                                m_eff_r1 = tile_m1;
                                l_r1 *= alpha1;
                            }
                        }
                        const float p0_2 = (s0[2] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[2] - m_eff_r1) : 0.0f;
                        const float p0_3 = (s0[3] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0[3] - m_eff_r1) : 0.0f;
                        const float p1_2 = (s1[2] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[2] - m_eff_r1) : 0.0f;
                        const float p1_3 = (s1[3] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1[3] - m_eff_r1) : 0.0f;
                        l_r1 += qwen::qsa_ptx::quad_sum((p0_2 + p0_3) + (p1_2 + p1_3));
                        pa1 = pack_f16x2(p0_2, p0_3);
                        pa3 = pack_f16x2(p1_2, p1_3);
                    }

                    uint32_t pa[4];
                    pa[0] = pack_f16x2(p0_0, p0_1);
                    pa[1] = pa1;
                    pa[2] = pack_f16x2(p1_0, p1_1);
                    pa[3] = pa3;

                    const bool rescale0 = (alpha0 != 1.0f);
                    const bool rescale1 = (!GqaLe8) && (alpha1 != 1.0f);

                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    const int32_t row_a = warp_kv_base + (is_odd ? (8 + t_in_g * 2) : (t_in_g * 2));
                    const int32_t row_b = row_a + 1;
                    const uint8_t* v_row_a = u_kv.fp4.sKV[v_slot] + row_a * kRowBytesFp4;
                    const uint8_t* v_row_b = u_kv.fp4.sKV[v_slot] + row_b * kRowBytesFp4;
                    uint32_t sc_va[kHalfScWords];
                    uint32_t sc_vb[kHalfScWords];
                    load_half_sc_words(v_row_a, sc_va);
                    load_half_sc_words(v_row_b, sc_vb);

                    auto run_pv_sb = [&](int32_t sb_loc_i, __half2 sca_h2, __half2 scb_h2) {
                        const int32_t sb = sb_start + sb_loc_i;
                        const int32_t t0 = sb_loc_i * 2;
                        const int32_t t1 = t0 + 1;
                        if (rescale0) {
                            o_acc[t0][0] *= alpha0; o_acc[t0][1] *= alpha0;
                            o_acc[t1][0] *= alpha0; o_acc[t1][1] *= alpha0;
                        }
                        if constexpr (!GqaLe8) {
                            if (rescale1) {
                                o_acc[t0][2] *= alpha1; o_acc[t0][3] *= alpha1;
                                o_acc[t1][2] *= alpha1; o_acc[t1][3] *= alpha1;
                            }
                        }
                        uint32_t pa0, pa1_w, pb0, pb1_w;
                        const uint32_t pk = load_2rows_packed4(v_row_a, v_row_b, sb, perm_v);
                        e2m1_packed4_to_f16x2(pk, sca_h2, scb_h2, pa0, pa1_w, pb0, pb1_w);

                        const uint32_t ce0 = __byte_perm(pa0, pb0, 0x5410u);
                        const uint32_t co0 = __byte_perm(pa0, pb0, 0x7632u);
                        const uint32_t rv0 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce0 : co0, 4);
                        const uint32_t vb0[2] = {is_odd ? rv0 : ce0, is_odd ? co0 : rv0};
                        mma_o(t0, pa, vb0);

                        const uint32_t ce1 = __byte_perm(pa1_w, pb1_w, 0x5410u);
                        const uint32_t co1 = __byte_perm(pa1_w, pb1_w, 0x7632u);
                        const uint32_t rv1 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce1 : co1, 4);
                        const uint32_t vb1[2] = {is_odd ? rv1 : ce1, is_odd ? co1 : rv1};
                        mma_o(t1, pa, vb1);
                    };

                    #pragma unroll
                    for (int32_t sb_loc = 0; sb_loc < kHalfScales; sb_loc += 2) {
                        const uint16_t p_sca = static_cast<uint16_t>(
                            (sc_va[sb_loc >> 2] >> ((sb_loc & 2) * 8)) & 0xFFFFu);
                        const uint16_t p_scb = static_cast<uint16_t>(
                            (sc_vb[sb_loc >> 2] >> ((sb_loc & 2) * 8)) & 0xFFFFu);
                        __half2 sca_0, sca_1, scb_0, scb_1;
                        decode_fp4_scale_pair_f16(p_sca, sca_0, sca_1);
                        decode_fp4_scale_pair_f16(p_scb, scb_0, scb_1);
                        run_pv_sb(sb_loc, sca_0, scb_0);
                        run_pv_sb(sb_loc + 1, sca_1, scb_1);
                    }
                    #endif
                }

                if (has_next) {
                    if (kv_aligned) {
                        qwen::qsa_ptx::cp_async_wait<1>();
                    }
                    __syncthreads();
                }

                const int32_t old_k = k_slot;
                const int32_t old_v = v_slot;
                k_slot = nk_slot;
                v_slot = old_k;
                nk_slot = old_v;
            }
        }

        __syncthreads();

        if (d_warp == 0 && t_in_g == 0) {
            u_kv.merge.m[kv_warp][gid] = m_eff_r0;
            u_kv.merge.l[kv_warp][gid] = l_r0;
            if constexpr (!GqaLe8) {
                u_kv.merge.m[kv_warp][gid + 8] = m_eff_r1;
                u_kv.merge.l[kv_warp][gid + 8] = l_r1;
            }
        }
        __syncthreads();

        auto compute_warp_norm_scale = [&](int32_t row) -> float {
            const float l0 = u_kv.merge.l[0][row];
            const float l1 = u_kv.merge.l[1][row];
            float m_max = qwen::qsa_ptx::kNegInf;
            if (l0 > 0.0f) m_max = fmaxf(m_max, u_kv.merge.m[0][row]);
            if (l1 > 0.0f) m_max = fmaxf(m_max, u_kv.merge.m[1][row]);
            if (!(m_max > qwen::qsa_ptx::kNegInfGuard)) return 0.0f;
            float l_tot = 0.0f;
            float my_w = 0.0f;
            if (l0 > 0.0f) {
                const float fac = exp2f(u_kv.merge.m[0][row] - m_max);
                l_tot += l0 * fac;
                if (kv_warp == 0) my_w = fac;
            }
            if (l1 > 0.0f) {
                const float fac = exp2f(u_kv.merge.m[1][row] - m_max);
                l_tot += l1 * fac;
                if (kv_warp == 1) my_w = fac;
            }
            return (l_tot > 0.0f) ? (my_w / l_tot) : 0.0f;
        };

        const float norm_r0 = compute_warp_norm_scale(gid);
        const float norm_r1 = (!GqaLe8) ? compute_warp_norm_scale(gid + 8) : 0.0f;

        for (int32_t chunk = 0; chunk < kHalfD; chunk += kChunkColsPerD) {
            const int32_t t_base = chunk >> 3;
            #pragma unroll
            for (int32_t ti = 0; ti < kChunkTiles; ++ti) {
                const int32_t c_loc = ti * 8 + t_in_g * 2;
                u_kv.merge.o[kv_warp][d_warp][gid * kChunkColsPerD + c_loc]     = o_acc[t_base + ti][0] * norm_r0;
                u_kv.merge.o[kv_warp][d_warp][gid * kChunkColsPerD + c_loc + 1] = o_acc[t_base + ti][1] * norm_r0;
                if constexpr (!GqaLe8) {
                    u_kv.merge.o[kv_warp][d_warp][(gid + 8) * kChunkColsPerD + c_loc]     = o_acc[t_base + ti][2] * norm_r1;
                    u_kv.merge.o[kv_warp][d_warp][(gid + 8) * kChunkColsPerD + c_loc + 1] = o_acc[t_base + ti][3] * norm_r1;
                }
            }
            __syncthreads();

            constexpr int32_t kPairsPerD = kQRows * (kChunkColsPerD / 2);
            constexpr int32_t kPairsTotal = 2 * kPairsPerD;
            for (int32_t p = tid; p < kPairsTotal; p += kThreads) {
                const int32_t dw = (p >= kPairsPerD) ? 1 : 0;
                const int32_t p_loc = p - dw * kPairsPerD;
                const int32_t row = p_loc / (kChunkColsPerD / 2);
                const int32_t c_loc = (p_loc - row * (kChunkColsPerD / 2)) * 2;
                if (row < gqa_ratio) {
                    float v0 = u_kv.merge.o[0][dw][row * kChunkColsPerD + c_loc]
                             + u_kv.merge.o[1][dw][row * kChunkColsPerD + c_loc];
                    float v1 = u_kv.merge.o[0][dw][row * kChunkColsPerD + c_loc + 1]
                             + u_kv.merge.o[1][dw][row * kChunkColsPerD + c_loc + 1];
                    const int64_t row_off = (static_cast<int64_t>(q_glob) * q_heads + q_head0 + row) * D_HEAD;
                    const int32_t c = dw * kHalfD + chunk + c_loc;
                    if (gate != nullptr) {
                        const uint16_t* g_row = gate + row_off;
                        if (gate_aligned4) {
                            const uint32_t g2 = __ldg(reinterpret_cast<const uint32_t*>(g_row + c));
                            v0 *= qwen::sigmoid(qwen::bf16_to_f32(static_cast<uint16_t>(g2 & 0xFFFFu)));
                            v1 *= qwen::sigmoid(qwen::bf16_to_f32(static_cast<uint16_t>(g2 >> 16)));
                        } else {
                            v0 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c)));
                            v1 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c + 1)));
                        }
                    }
                    *reinterpret_cast<uint32_t*>(out + row_off + c) = qwen::qsa_ptx::pack_bf16x2(v0, v1);
                }
            }
            if (chunk + kChunkColsPerD < kHalfD) {
                __syncthreads();
            }
        }
    }
    qwen::qsa_ptx::pdl_trigger();
}

// Query-Blocked (Q_BLK = 4) FP4 Sparse Prefill Tensor-Core Kernel (SM80+ / SM120a Blackwell):
// - Each CTA owns 4 adjacent queries (1 warp per query, GqaLe8 -> 8 Q heads/warp, ZERO register spill
//   and ZERO cross-warp MergeScratch SMEM!).
// - Fast Group-4 Union Path: verifies compress_ratio=4 group alignment across the 4 queries and
//   deduplicates/unions their <= 2048 groups in a lock-free 4096-slot SMEM hash table (unioned with
//   the KV tile buffer -> ~45.3 KiB static SMEM <= 48 KiB, 2 CTAs/SM on SM120!).
// - Each unique KV row is fetched via cp.async and FP4-dequantized into swizzled FP16 SMEM ONCE,
//   reused across all masked queries via ldmatrix_x4 / ldmatrix_x4_trans + mma_m16n8k16_f16, with
//   per-warp 16-row sub-tile skipping when a query has no active tokens in that sub-tile.
// - Exact fallback path inside the same kernel handles sequence boundaries, <4 queries, non-group-4
//   unsorted indices, duplicates, or dense rows cleanly.
template <int32_t D_HEAD, bool SkipDensePrefix = true>
__global__ void __launch_bounds__(128) qsa_sparse_qblk4_gqa_tc_fp4_kernel(
    const uint16_t* __restrict__ q,
    const void* __restrict__ k_raw,
    const void* __restrict__ v_raw,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_kv,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    const int32_t* __restrict__ token_indices,
    const int32_t* __restrict__ num_selected_kv,
    int32_t sparse_stride,
    int32_t batch_size,
    int32_t q_heads,
    int32_t kv_heads,
    float scale,
    int32_t dense_bypass_len
) {
    static_assert(D_HEAD == 64 || D_HEAD == 128 || D_HEAD == 256, "D_HEAD must be 64, 128, or 256");
    qwen::qsa_ptx::pdl_wait();

    constexpr int32_t kQBlk = 4;
    constexpr int32_t kNumWarps = 4;
    constexpr int32_t kThreads = kNumWarps * 32; // 128
    constexpr int32_t kBKV = 32;                 // 2 x 16-row sub-tiles
    constexpr int32_t kQRows = 8;                // GqaLe8
    constexpr int32_t kVoTiles = D_HEAD / 8;
    constexpr int32_t kRowBytesFp4 = (D_HEAD >> 1) + (D_HEAD >> 4); // 144, 72, 36
    constexpr int32_t kFp4ChunksPerRow = 9;
    constexpr int32_t kFp4ChunkBytes = kRowBytesFp4 / kFp4ChunksPerRow; // 16, 8, 4
    constexpr int32_t kNumScales = D_HEAD / 16; // 16, 8, 4
    constexpr int32_t kDataBytes = D_HEAD / 2;  // 128, 64, 32
    constexpr int32_t kHashSize = 4096;
    constexpr uint32_t kHashMask = static_cast<uint32_t>(kHashSize - 1);
    constexpr uint32_t kHtEmpty = 0xFFFFFFFFu;
    constexpr int32_t kMaxUniqGroups = 2048;

    const int32_t total_q = cu_seqlens_q[batch_size];
    const int32_t total_blks = (total_q + kQBlk - 1) >> 2;
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    if (total_q <= 0 || h_kv >= kv_heads || static_cast<int32_t>(blockIdx.x) >= total_blks) {
        qwen::qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;
    const int32_t gqa_ratio = q_heads / kv_heads;
    const int32_t q_head0 = h_kv * gqa_ratio;

    __shared__ alignas(16) uint16_t sQ[kQBlk * kQRows * D_HEAD];
    struct KvPipeSmem {
        alignas(16) uint16_t sKV_f16[kBKV * D_HEAD];
        alignas(16) uint8_t sKV_fp4[kBKV * kRowBytesFp4];
    };
    union alignas(16) KvOrHashSmem {
        KvPipeSmem kv;
        uint32_t ht[kHashSize];
    };
    static_assert((kBKV * kRowBytesFp4) % 16 == 0, "FP4 KV buffer must be 16-byte aligned");
    __shared__ KvOrHashSmem u_kv;
    __shared__ alignas(16) uint32_t s_uniq_grp[kMaxUniqGroups];
    __shared__ int64_t s_hs[2][kBKV];
    __shared__ uint8_t s_qmask[2][kBKV];
    __shared__ int32_t s_tail_tok[16];
    __shared__ uint8_t s_tail_mask[16];
    __shared__ int32_t s_b_idx[kQBlk];
    __shared__ int32_t s_k_start[kQBlk];
    __shared__ int32_t s_seqlen_kv[kQBlk];
    __shared__ int32_t s_q_align[kQBlk];
    __shared__ int32_t s_n_iters[kQBlk];
    __shared__ uint8_t s_active[kQBlk];
    __shared__ uint8_t s_use_sparse[kQBlk];
    __shared__ int32_t s_group4_ok;
    __shared__ int32_t s_num_uniq_grp;
    __shared__ int32_t s_num_tail;

    static_assert(
        sizeof(sQ) + sizeof(u_kv) + sizeof(s_uniq_grp) + sizeof(s_hs) + sizeof(s_qmask) + 512 <= 49152,
        "Q-blocked FP4 kernel static SMEM must stay <= 48 KiB");

    const bool q_aligned16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
    const bool kv_aligned = (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) &
                              static_cast<uintptr_t>(kFp4ChunkBytes - 1)) == 0u);
    const float scale_log2 = scale * qwen::qsa_ptx::kLog2E;
    const bool pow2_blk = (block_size > 0) && ((block_size & (block_size - 1)) == 0);
    const int32_t blk_shift = pow2_blk ? (__ffs(block_size) - 1) : 0;
    const int32_t blk_mask = block_size - 1;

    auto load_kv_buf = [&](const void* src_raw, void* dst_smem, int32_t buf, int32_t active_rows) {
        const uint8_t* src_base = static_cast<const uint8_t*>(src_raw);
        uint8_t* dst_base = static_cast<uint8_t*>(dst_smem);
        const int32_t total_chunks = active_rows * kFp4ChunksPerRow;
        for (int32_t ci = tid; ci < total_chunks; ci += kThreads) {
            const int32_t r = ci / kFp4ChunksPerRow;
            const int32_t ch = ci - r * kFp4ChunksPerRow;
            const int64_t hs = s_hs[buf][r];
            uint8_t* dst = dst_base + r * kRowBytesFp4 + ch * kFp4ChunkBytes;
            if (hs >= 0) {
                const uint8_t* src = src_base + hs * kRowBytesFp4 + ch * kFp4ChunkBytes;
                if (kv_aligned) {
                    if constexpr (kFp4ChunkBytes == 16) {
                        qwen::qsa_ptx::cp_async_16_saddr(qwen::qsa_ptx::to_saddr(dst), src, 16);
                    } else if constexpr (kFp4ChunkBytes == 8) {
                        qwen::qsa_ptx::cp_async_8_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                    } else {
                        qwen::qsa_ptx::cp_async_4_saddr(qwen::qsa_ptx::to_saddr(dst), src);
                    }
                } else {
                    #pragma unroll
                    for (int32_t j = 0; j < kFp4ChunkBytes; ++j) dst[j] = __ldg(src + j);
                }
            } else {
                if constexpr (kFp4ChunkBytes == 16) {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                } else if constexpr (kFp4ChunkBytes == 8) {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
                } else {
                    *reinterpret_cast<uint32_t*>(dst) = 0u;
                }
            }
        }
    };

    auto dequant_fp4_to_f16 = [&](int32_t active_rows) {
        constexpr int32_t kScalePairs = kNumScales >> 1; // 8, 4, 2
        const int32_t total_pairs = active_rows * kScalePairs;
        for (int32_t pi = tid; pi < total_pairs; pi += kThreads) {
            const int32_t r = pi / kScalePairs;
            const int32_t sb_pair = (pi - r * kScalePairs) << 1;
            const uint8_t* row = u_kv.kv.sKV_fp4 + r * kRowBytesFp4;
            const uint16_t p_sc = *reinterpret_cast<const uint16_t*>(row + kDataBytes + sb_pair);
            __half2 sc0_h2, sc1_h2;
            decode_fp4_scale_pair_f16(p_sc, sc0_h2, sc1_h2);

            {
                const int32_t sb = sb_pair;
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(row + sb * 8);
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(row + sb * 8 + 4);
                *reinterpret_cast<uint4*>(u_kv.kv.sKV_f16 + qwen::qsa_ptx::swizzle_off<D_HEAD>(r, sb * 16)) =
                    e2m1_4bytes_u32_to_f16x8(w0, sc0_h2);
                *reinterpret_cast<uint4*>(u_kv.kv.sKV_f16 + qwen::qsa_ptx::swizzle_off<D_HEAD>(r, sb * 16 + 8)) =
                    e2m1_4bytes_u32_to_f16x8(w1, sc0_h2);
            }
            {
                const int32_t sb = sb_pair + 1;
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(row + sb * 8);
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(row + sb * 8 + 4);
                *reinterpret_cast<uint4*>(u_kv.kv.sKV_f16 + qwen::qsa_ptx::swizzle_off<D_HEAD>(r, sb * 16)) =
                    e2m1_4bytes_u32_to_f16x8(w0, sc1_h2);
                *reinterpret_cast<uint4*>(u_kv.kv.sKV_f16 + qwen::qsa_ptx::swizzle_off<D_HEAD>(r, sb * 16 + 8)) =
                    e2m1_4bytes_u32_to_f16x8(w1, sc1_h2);
            }
        }
    };

    int32_t b_hint = 0;
    for (int32_t blk_id = static_cast<int32_t>(blockIdx.x); blk_id < total_blks; blk_id += static_cast<int32_t>(gridDim.x)) {
        if (blk_id != static_cast<int32_t>(blockIdx.x)) {
            __syncthreads();
        }
        const int32_t q_base = blk_id * kQBlk;

        if (tid < kQBlk) {
            const int32_t q_glob = q_base + tid;
            if (q_glob < total_q) {
                while (b_hint + 1 < batch_size && cu_seqlens_q[b_hint + 1] <= q_glob) {
                    ++b_hint;
                }
                const int32_t b_idx = b_hint;
                const int32_t q_start = cu_seqlens_q[b_idx];
                const int32_t seqlen_q = cu_seqlens_q[b_idx + 1] - q_start;
                const int32_t q_loc = q_glob - q_start;
                const int32_t k_start = block_tables ? 0 : cu_seqlens_kv[b_idx];
                const int32_t seqlen_kv = block_tables ? cu_seqlens_kv[b_idx] : (cu_seqlens_kv[b_idx + 1] - k_start);
                const int32_t q_align = q_loc + (seqlen_kv - seqlen_q);
                const int32_t causal_len = min(seqlen_kv, q_align + 1);
                bool act = (q_loc >= 0 && q_loc < seqlen_q);
                if constexpr (SkipDensePrefix) {
                    if (seqlen_q <= 1 || causal_len <= dense_bypass_len) {
                        act = false;
                    }
                }
                const bool use_sp = act && (token_indices != nullptr && num_selected_kv != nullptr &&
                                            causal_len > dense_bypass_len && num_selected_kv[q_glob] < causal_len);
                const int32_t n_it = act ? (use_sp ? num_selected_kv[q_glob] : causal_len) : 0;
                s_active[tid] = act ? 1u : 0u;
                s_b_idx[tid] = b_idx;
                s_k_start[tid] = k_start;
                s_seqlen_kv[tid] = seqlen_kv;
                s_q_align[tid] = q_align;
                s_use_sparse[tid] = use_sp ? 1u : 0u;
                s_n_iters[tid] = n_it;
            } else {
                s_active[tid] = 0u;
                s_b_idx[tid] = -1;
                s_k_start[tid] = 0;
                s_seqlen_kv[tid] = 0;
                s_q_align[tid] = -1;
                s_use_sparse[tid] = 0u;
                s_n_iters[tid] = 0;
            }
        }
        __syncthreads();

        int32_t active_cnt = 0;
        int32_t shared_b = -1;
        bool same_seq = true;
        bool all_sparse_fit = (sparse_stride > 0);
        int32_t total_groups_raw = 0;
        #pragma unroll
        for (int32_t qi = 0; qi < kQBlk; ++qi) {
            if (s_active[qi]) {
                ++active_cnt;
                if (shared_b < 0) shared_b = s_b_idx[qi];
                else if (s_b_idx[qi] != shared_b) same_seq = false;
                if (!s_use_sparse[qi] || s_n_iters[qi] <= 0) {
                    all_sparse_fit = false;
                } else {
                    total_groups_raw += (s_n_iters[qi] >> 2);
                }
            }
        }
        if (active_cnt == 0) {
            continue;
        }
        if (total_groups_raw > kMaxUniqGroups) {
            all_sparse_fit = false;
        }

        // Load Q[qi][gqa_ratio, D_HEAD] into swizzled FP16 sQ for all active queries in this block.
        #pragma unroll
        for (int32_t qi = 0; qi < kQBlk; ++qi) {
            if (!s_active[qi]) continue;
            uint16_t* sQ_qi = sQ + qi * kQRows * D_HEAD;
            const int32_t q_glob = q_base + qi;
            for (int32_t idx = tid * 8; idx < kQRows * D_HEAD; idx += kThreads * 8) {
                const int32_t r = idx / D_HEAD;
                const int32_t c = idx - r * D_HEAD;
                uint16_t* dst = sQ_qi + qwen::qsa_ptx::swizzle_off<D_HEAD>(r, c);
                if (r < gqa_ratio) {
                    const uint16_t* src = q + (static_cast<int64_t>(q_glob) * q_heads + q_head0 + r) * D_HEAD + c;
                    if (q_aligned16) {
                        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
                        *reinterpret_cast<uint4*>(dst) = make_uint4(
                            bf16x2_to_f16x2_clamped(raw.x),
                            bf16x2_to_f16x2_clamped(raw.y),
                            bf16x2_to_f16x2_clamped(raw.z),
                            bf16x2_to_f16x2_clamped(raw.w));
                    } else {
                        uint32_t conv[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float f0 = fmaxf(-65504.0f, fminf(65504.0f, qwen::bf16_to_f32(__ldg(src + j * 2 + 0))));
                            const float f1 = fmaxf(-65504.0f, fminf(65504.0f, qwen::bf16_to_f32(__ldg(src + j * 2 + 1))));
                            conv[j] = pack_f16x2(f0, f1);
                        }
                        *reinterpret_cast<uint4*>(dst) = make_uint4(conv[0], conv[1], conv[2], conv[3]);
                    }
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        const bool can_try_union = (active_cnt >= 2 && same_seq && all_sparse_fit);
        bool use_union = false;
        int32_t union_seqlen_kv = 0;
        int32_t union_k_start = 0;

        if (can_try_union) {
            #pragma unroll
            for (int32_t qi = 0; qi < kQBlk; ++qi) {
                if (s_active[qi]) {
                    union_seqlen_kv = s_seqlen_kv[qi];
                    union_k_start = s_k_start[qi];
                    break;
                }
            }
            // Clear 4096-entry SMEM hash table (unioned with KV buffer, 0 extra SMEM).
            uint4* ht4 = reinterpret_cast<uint4*>(u_kv.ht);
            #pragma unroll
            for (int32_t k = 0; k < (kHashSize / (kThreads * 4)); ++k) {
                ht4[tid + k * kThreads] = make_uint4(kHtEmpty, kHtEmpty, kHtEmpty, kHtEmpty);
            }
            if (tid == 0) {
                s_group4_ok = 1;
                s_num_uniq_grp = 0;
                s_num_tail = 0;
            }
            __syncthreads();

            // Verify group-4 alignment & insert (group_id, qbit) into lock-free SMEM hash table.
            #pragma unroll
            for (int32_t qi = 0; qi < kQBlk; ++qi) {
                if (!s_active[qi]) continue;
                const int32_t n_grp = s_n_iters[qi] >> 2;
                const int32_t q_al = s_q_align[qi];
                const uint32_t qbit = 1u << qi;
                const int32_t* tok_row = token_indices + static_cast<int64_t>(q_base + qi) * sparse_stride;
                const bool tok_aligned16 = ((reinterpret_cast<uintptr_t>(tok_row) & 15u) == 0u);

                for (int32_t j = tid; j < n_grp; j += kThreads) {
                    int32_t t0, t1, t2, t3;
                    if (tok_aligned16) {
                        const int4 v = __ldg(reinterpret_cast<const int4*>(tok_row) + j);
                        t0 = v.x; t1 = v.y; t2 = v.z; t3 = v.w;
                    } else {
                        const int32_t p = j << 2;
                        t0 = __ldg(tok_row + p + 0);
                        t1 = __ldg(tok_row + p + 1);
                        t2 = __ldg(tok_row + p + 2);
                        t3 = __ldg(tok_row + p + 3);
                    }
                    const int32_t g = t0 >> 2;
                    const bool g_ok =
                        (t0 >= 0) && ((t0 & 3) == 0) &&
                        (t1 == t0 + 1) && (t2 == t0 + 2) && (t3 == t0 + 3) &&
                        (t3 <= q_al) && (t3 < union_seqlen_kv) && (g < (1 << 27));
                    if (!g_ok) {
                        atomicExch(&s_group4_ok, 0);
                    } else {
                        const uint32_t key_hi = static_cast<uint32_t>(g) << 4;
                        uint32_t slot = ((static_cast<uint32_t>(g) * 2654435761u) >> 20) & kHashMask;
                        for (int32_t probe = 0; probe < kHashSize; ++probe) {
                            const uint32_t old = atomicCAS(&u_kv.ht[slot], kHtEmpty, key_hi | qbit);
                            if (old == kHtEmpty) {
                                break;
                            }
                            if ((old & 0xFFFFFFF0u) == key_hi) {
                                if ((old & qbit) != 0u) {
                                    atomicExch(&s_group4_ok, 0);
                                } else {
                                    const uint32_t prev = atomicOr(&u_kv.ht[slot], qbit);
                                    if ((prev & qbit) != 0u) {
                                        atomicExch(&s_group4_ok, 0);
                                    }
                                }
                                break;
                            }
                            slot = (slot + 1u) & kHashMask;
                        }
                    }
                }
            }

            // Collect & deduplicate <= 12 tail tokens (0..3 per query) across the 4 queries.
            if (tid == 0) {
                int32_t n_tail = 0;
                #pragma unroll
                for (int32_t qi = 0; qi < kQBlk; ++qi) {
                    if (!s_active[qi]) continue;
                    const int32_t ni = s_n_iters[qi];
                    const int32_t t_start = ni & ~3;
                    const int32_t q_al = s_q_align[qi];
                    const uint8_t qbit = static_cast<uint8_t>(1u << qi);
                    const int32_t* tok_row = token_indices + static_cast<int64_t>(q_base + qi) * sparse_stride;
                    for (int32_t p = t_start; p < ni; ++p) {
                        const int32_t k_loc = __ldg(tok_row + p);
                        if (k_loc < 0 || k_loc >= union_seqlen_kv || k_loc > q_al) continue;
                        int32_t found = -1;
                        for (int32_t ti = 0; ti < n_tail; ++ti) {
                            if (s_tail_tok[ti] == k_loc) {
                                found = ti;
                                break;
                            }
                        }
                        if (found >= 0) {
                            if ((s_tail_mask[found] & qbit) != 0u) {
                                atomicExch(&s_group4_ok, 0);
                            } else {
                                s_tail_mask[found] |= qbit;
                            }
                        } else if (n_tail < 16) {
                            s_tail_tok[n_tail] = k_loc;
                            s_tail_mask[n_tail] = qbit;
                            ++n_tail;
                        } else {
                            atomicExch(&s_group4_ok, 0);
                        }
                    }
                }
                s_num_tail = n_tail;
            }
            __syncthreads();

            if (s_group4_ok != 0) {
                for (int32_t base = 0; base < kHashSize; base += kThreads) {
                    const uint32_t val = u_kv.ht[base + tid];
                    const bool valid = (val != kHtEmpty);
                    const uint32_t m = __ballot_sync(0xFFFFFFFFu, valid);
                    if (m != 0u) {
                        const int32_t leader = __ffs(static_cast<int>(m)) - 1;
                        int32_t pos_base = 0;
                        if (lane == leader) {
                            pos_base = atomicAdd(&s_num_uniq_grp, __popc(m));
                        }
                        pos_base = __shfl_sync(0xFFFFFFFFu, pos_base, leader);
                        if (valid) {
                            const uint32_t lmask = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
                            const int32_t slot = pos_base + __popc(m & lmask);
                            if (slot < kMaxUniqGroups) {
                                s_uniq_grp[slot] = val;
                            }
                        }
                    }
                }
                __syncthreads();
                use_union = (s_num_uniq_grp <= kMaxUniqGroups);
            }
        } else {
            __syncthreads();
        }

        // Per-warp online softmax state for query `q_base + warp_id` (0 cross-warp merge!).
        const bool active_w = (s_active[warp_id] != 0u);
        const uint8_t my_qbit = static_cast<uint8_t>(1u << warp_id);
        const uint16_t* sQ_w = sQ + warp_id * kQRows * D_HEAD;
        const bool r0_ok = (gid < gqa_ratio);

        float o_acc[kVoTiles][2] = {};
        float m_eff_r0 = qwen::qsa_ptx::kNegInf;
        float l_r0 = 0.0f;

        auto mma_o = [&](int32_t tile_idx, const uint32_t (&pa)[4], const uint32_t (&vb)[2]) {
            float c[4] = {o_acc[tile_idx][0], o_acc[tile_idx][1], 0.0f, 0.0f};
            mma_m16n8k16_f16(c, pa, vb, c);
            o_acc[tile_idx][0] = c[0];
            o_acc[tile_idx][1] = c[1];
        };

        auto run_kv_stream = [&](int32_t total_toks,
                                 bool is_union_mode,
                                 int32_t n_grp_toks,
                                 const int32_t* req_blk_tbl,
                                 int32_t k_base,
                                 const int32_t* q_tok_idx,
                                 bool use_sp,
                                 int32_t q_al,
                                 int32_t skv,
                                 uint8_t single_qbit) {
            if (total_toks <= 0) return;

            auto resolve_tile_impl = [&](int32_t p0, int32_t buf) {
                if (tid < kBKV) {
                    const int32_t p = p0 + tid;
                    int32_t k_loc = -1;
                    uint8_t qm = 0u;
                    if (is_union_mode) {
                        if (p < n_grp_toks) {
                            const uint32_t entry = s_uniq_grp[p >> 2];
                            k_loc = static_cast<int32_t>((entry >> 4) << 2) + (p & 3);
                            qm = static_cast<uint8_t>(entry & 0xFu);
                        } else if (p < total_toks) {
                            const int32_t ti = p - n_grp_toks;
                            k_loc = s_tail_tok[ti];
                            qm = s_tail_mask[ti];
                        }
                    } else {
                        const int32_t raw_k = (p < total_toks) ? (use_sp ? __ldg(q_tok_idx + p) : p) : -1;
                        if (p < total_toks && raw_k >= 0 && raw_k < skv && raw_k <= q_al) {
                            k_loc = raw_k;
                            qm = single_qbit;
                        }
                    }
                    s_qmask[buf][tid] = qm;
                    if (qm != 0u && k_loc >= 0) {
                        int64_t phys_tok = 0;
                        if (req_blk_tbl && block_size > 0) {
                            const int32_t blk_idx = pow2_blk ? (k_loc >> blk_shift) : (k_loc / block_size);
                            const int32_t blk_off = pow2_blk ? (k_loc & blk_mask) : (k_loc - blk_idx * block_size);
                            phys_tok = static_cast<int64_t>(__ldg(req_blk_tbl + blk_idx)) * block_size + blk_off;
                        } else {
                            phys_tok = static_cast<int64_t>(k_base) + k_loc;
                        }
                        s_hs[buf][tid] = phys_tok * kv_heads + h_kv;
                    } else {
                        s_hs[buf][tid] = -1;
                    }
                }
            };

            resolve_tile_impl(0, 0);
            __syncthreads();

            const int32_t first_rows = (min(kBKV, total_toks) + 15) & ~15;
            load_kv_buf(k_raw, u_kv.kv.sKV_fp4, 0, first_rows);
            if (kv_aligned) {
                qwen::qsa_ptx::cp_async_commit();
                qwen::qsa_ptx::cp_async_wait<0>();
            }
            __syncthreads();

            for (int32_t tile_idx = 0, p0 = 0; p0 < total_toks; ++tile_idx, p0 += kBKV) {
                const int32_t cur_buf = tile_idx & 1;
                const int32_t nxt_buf = cur_buf ^ 1;
                const int32_t tile_cnt = min(kBKV, total_toks - p0);
                const int32_t cur_rows = (tile_cnt + 15) & ~15;
                const int32_t next_p0 = p0 + kBKV;
                const bool has_next = (next_p0 < total_toks);

                // Step 1: Cooperatively dequantize K(cur) ONCE for all 4 queries into swizzled FP16 SMEM.
                dequant_fp4_to_f16(cur_rows);
                __syncthreads();

                // Step 2: Overlap cp.async V(cur) + resolve(next) with warp-local QK^T(cur) + online softmax.
                load_kv_buf(v_raw, u_kv.kv.sKV_fp4, cur_buf, cur_rows);
                if (kv_aligned) {
                    qwen::qsa_ptx::cp_async_commit();
                }
                if (has_next) {
                    resolve_tile_impl(next_p0, nxt_buf);
                }

                const uint32_t tile_q_ballot = __ballot_sync(
                    0xFFFFFFFFu, (s_qmask[cur_buf][lane] & my_qbit) != 0u);
                const bool sub0_active = active_w && ((tile_q_ballot & 0x0000FFFFu) != 0u);
                const bool sub1_active = active_w && ((tile_q_ballot & 0xFFFF0000u) != 0u);

                float alpha0 = 1.0f;
                uint32_t pa0[4] = {0u, 0u, 0u, 0u};
                uint32_t pa1[4] = {0u, 0u, 0u, 0u};

                if (sub0_active || sub1_active) {
                    float s0_a[4] = {}, s1_a[4] = {};
                    float s0_b[4] = {}, s1_b[4] = {};
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    const uint16_t* sK = u_kv.kv.sKV_f16;
                    const int32_t qr = lane & 7;
                    const int32_t kr_rel = (lane & 7) + ((lane >> 4) * 8);
                    const int32_t qc_lane = (lane >> 4) * 8;
                    const int32_t kc_lane = ((lane >> 3) & 1) * 8;
                    #pragma unroll
                    for (int32_t k0 = 0; k0 < D_HEAD; k0 += 16) {
                        uint32_t a[4];
                        qwen::qsa_ptx::ldmatrix_x4_saddr(
                            a, qwen::qsa_ptx::to_saddr(sQ_w + qwen::qsa_ptx::swizzle_off<D_HEAD>(qr, k0 + qc_lane)));
                        if (sub0_active) {
                            uint32_t b[4];
                            qwen::qsa_ptx::ldmatrix_x4_saddr(
                                b, qwen::qsa_ptx::to_saddr(sK + qwen::qsa_ptx::swizzle_off<D_HEAD>(kr_rel, k0 + kc_lane)));
                            const uint32_t b0[2] = {b[0], b[1]};
                            const uint32_t b1[2] = {b[2], b[3]};
                            mma_m16n8k16_f16(s0_a, a, b0, s0_a);
                            mma_m16n8k16_f16(s1_a, a, b1, s1_a);
                        }
                        if (sub1_active) {
                            uint32_t b[4];
                            qwen::qsa_ptx::ldmatrix_x4_saddr(
                                b, qwen::qsa_ptx::to_saddr(sK + qwen::qsa_ptx::swizzle_off<D_HEAD>(16 + kr_rel, k0 + kc_lane)));
                            const uint32_t b0[2] = {b[0], b[1]};
                            const uint32_t b1[2] = {b[2], b[3]};
                            mma_m16n8k16_f16(s0_b, a, b0, s0_b);
                            mma_m16n8k16_f16(s1_b, a, b1, s1_b);
                        }
                    }
                    #endif

                    float local_max = qwen::qsa_ptx::kNegInf;
                    if (sub0_active) {
                        const bool v0 = ((tile_q_ballot >> (t_in_g * 2)) & 1u) != 0u;
                        const bool v1 = ((tile_q_ballot >> (t_in_g * 2 + 1)) & 1u) != 0u;
                        const bool v2 = ((tile_q_ballot >> (8 + t_in_g * 2)) & 1u) != 0u;
                        const bool v3 = ((tile_q_ballot >> (8 + t_in_g * 2 + 1)) & 1u) != 0u;
                        s0_a[0] = (r0_ok && v0) ? (s0_a[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s0_a[1] = (r0_ok && v1) ? (s0_a[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s1_a[0] = (r0_ok && v2) ? (s1_a[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s1_a[1] = (r0_ok && v3) ? (s1_a[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        local_max = fmaxf(local_max, fmaxf(fmaxf(s0_a[0], s0_a[1]), fmaxf(s1_a[0], s1_a[1])));
                    }
                    if (sub1_active) {
                        const bool v0 = ((tile_q_ballot >> (16 + t_in_g * 2)) & 1u) != 0u;
                        const bool v1 = ((tile_q_ballot >> (16 + t_in_g * 2 + 1)) & 1u) != 0u;
                        const bool v2 = ((tile_q_ballot >> (24 + t_in_g * 2)) & 1u) != 0u;
                        const bool v3 = ((tile_q_ballot >> (24 + t_in_g * 2 + 1)) & 1u) != 0u;
                        s0_b[0] = (r0_ok && v0) ? (s0_b[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s0_b[1] = (r0_ok && v1) ? (s0_b[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s1_b[0] = (r0_ok && v2) ? (s1_b[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        s1_b[1] = (r0_ok && v3) ? (s1_b[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
                        local_max = fmaxf(local_max, fmaxf(fmaxf(s0_b[0], s0_b[1]), fmaxf(s1_b[0], s1_b[1])));
                    }

                    const float tile_m0 = qwen::qsa_ptx::quad_max(local_max);
                    constexpr float kTauLog2 = 8.0f;
                    if (tile_m0 > qwen::qsa_ptx::kNegInfGuard) {
                        if (!(m_eff_r0 > qwen::qsa_ptx::kNegInfGuard)) {
                            m_eff_r0 = tile_m0;
                        } else if ((tile_m0 - m_eff_r0) > kTauLog2) {
                            alpha0 = qwen::qsa_ptx::fa4_poly_exp2f(m_eff_r0 - tile_m0);
                            m_eff_r0 = tile_m0;
                            l_r0 *= alpha0;
                        }
                    }

                    float p_sum = 0.0f;
                    if (sub0_active) {
                        const float p0_0 = (s0_a[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0_a[0] - m_eff_r0) : 0.0f;
                        const float p0_1 = (s0_a[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0_a[1] - m_eff_r0) : 0.0f;
                        const float p1_0 = (s1_a[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1_a[0] - m_eff_r0) : 0.0f;
                        const float p1_1 = (s1_a[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1_a[1] - m_eff_r0) : 0.0f;
                        p_sum += (p0_0 + p0_1) + (p1_0 + p1_1);
                        pa0[0] = pack_f16x2(p0_0, p0_1);
                        pa0[2] = pack_f16x2(p1_0, p1_1);
                    }
                    if (sub1_active) {
                        const float p0_0 = (s0_b[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0_b[0] - m_eff_r0) : 0.0f;
                        const float p0_1 = (s0_b[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s0_b[1] - m_eff_r0) : 0.0f;
                        const float p1_0 = (s1_b[0] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1_b[0] - m_eff_r0) : 0.0f;
                        const float p1_1 = (s1_b[1] > qwen::qsa_ptx::kNegInfGuard) ? qwen::qsa_ptx::fa4_poly_exp2f(s1_b[1] - m_eff_r0) : 0.0f;
                        p_sum += (p0_0 + p0_1) + (p1_0 + p1_1);
                        pa1[0] = pack_f16x2(p0_0, p0_1);
                        pa1[2] = pack_f16x2(p1_0, p1_1);
                    }
                    l_r0 += qwen::qsa_ptx::quad_sum(p_sum);
                }

                // Step 3: Wait for V(cur) cp.async & all warps' QK^T reads of sKV_f16.
                if (kv_aligned) {
                    qwen::qsa_ptx::cp_async_wait<0>();
                }
                __syncthreads();

                // Step 4: Cooperatively dequantize V(cur) ONCE for all 4 queries into swizzled FP16 SMEM.
                dequant_fp4_to_f16(cur_rows);
                __syncthreads();

                // Step 5: Overlap cp.async K(next) with warp-local PV(cur) via hardware ldmatrix_x4_trans!
                if (has_next) {
                    const int32_t nxt_rows = (min(kBKV, total_toks - next_p0) + 15) & ~15;
                    load_kv_buf(k_raw, u_kv.kv.sKV_fp4, nxt_buf, nxt_rows);
                    if (kv_aligned) {
                        qwen::qsa_ptx::cp_async_commit();
                    }
                }

                if (sub0_active || sub1_active) {
                    if (alpha0 != 1.0f) {
                        #pragma unroll
                        for (int32_t ti = 0; ti < kVoTiles; ++ti) {
                            o_acc[ti][0] *= alpha0;
                            o_acc[ti][1] *= alpha0;
                        }
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    const uint16_t* sV = u_kv.kv.sKV_f16;
                    const int32_t vr_rel = lane & 15;
                    const int32_t vc_lane = (lane >> 4) * 8;
                    if (sub0_active) {
                        #pragma unroll
                        for (int32_t t = 0; t < kVoTiles / 2; ++t) {
                            const int32_t t0 = t * 2;
                            const int32_t t1 = t0 + 1;
                            uint32_t vb[4];
                            qwen::qsa_ptx::ldmatrix_x4_trans_saddr(
                                vb, qwen::qsa_ptx::to_saddr(sV + qwen::qsa_ptx::swizzle_off<D_HEAD>(vr_rel, t * 16 + vc_lane)));
                            const uint32_t vb0[2] = {vb[0], vb[1]};
                            const uint32_t vb1[2] = {vb[2], vb[3]};
                            mma_o(t0, pa0, vb0);
                            mma_o(t1, pa0, vb1);
                        }
                    }
                    if (sub1_active) {
                        #pragma unroll
                        for (int32_t t = 0; t < kVoTiles / 2; ++t) {
                            const int32_t t0 = t * 2;
                            const int32_t t1 = t0 + 1;
                            uint32_t vb[4];
                            qwen::qsa_ptx::ldmatrix_x4_trans_saddr(
                                vb, qwen::qsa_ptx::to_saddr(sV + qwen::qsa_ptx::swizzle_off<D_HEAD>(16 + vr_rel, t * 16 + vc_lane)));
                            const uint32_t vb0[2] = {vb[0], vb[1]};
                            const uint32_t vb1[2] = {vb[2], vb[3]};
                            mma_o(t0, pa1, vb0);
                            mma_o(t1, pa1, vb1);
                        }
                    }
                    #endif
                }

                // Step 6: Wait for K(next) cp.async & all warps' PV reads of sKV_f16.
                if (has_next) {
                    if (kv_aligned) {
                        qwen::qsa_ptx::cp_async_wait<0>();
                    }
                    __syncthreads();
                }
            }
        };

        if (use_union) {
            const int32_t n_grp_toks = s_num_uniq_grp << 2;
            const int32_t total_toks = n_grp_toks + s_num_tail;
            const int32_t* req_blk_tbl = block_tables
                ? (block_tables + static_cast<int64_t>(shared_b) * max_blocks_per_seq)
                : nullptr;
            run_kv_stream(
                total_toks, true, n_grp_toks, req_blk_tbl, union_k_start,
                nullptr, true, 0, union_seqlen_kv, 0u);
        } else {
            // Exact fallback path: handles <2 active queries, sequence boundaries, non-group-4 indices,
            // duplicates, or dense rows using the exact same cooperative tile pipeline.
            for (int32_t qi = 0; qi < kQBlk; ++qi) {
                if (!s_active[qi]) continue;
                const int32_t ni = s_n_iters[qi];
                const bool use_sp = (s_use_sparse[qi] != 0u);
                const int32_t q_al = s_q_align[qi];
                const int32_t skv = s_seqlen_kv[qi];
                const int32_t kst = s_k_start[qi];
                const uint8_t qbit = static_cast<uint8_t>(1u << qi);
                const int32_t* q_tok_idx = use_sp
                    ? (token_indices + static_cast<int64_t>(q_base + qi) * sparse_stride)
                    : nullptr;
                const int32_t* req_blk_tbl = block_tables
                    ? (block_tables + static_cast<int64_t>(s_b_idx[qi]) * max_blocks_per_seq)
                    : nullptr;
                run_kv_stream(
                    ni, false, 0, req_blk_tbl, kst,
                    q_tok_idx, use_sp, q_al, skv, qbit);
                __syncthreads();
            }
        }

        // Direct register -> global epilogue (zero SMEM merge!).
        if (active_w && r0_ok) {
            const float inv_l = (l_r0 > 0.0f) ? qwen::qsa_ptx::fa4_rcpf(l_r0) : 0.0f;
            const int64_t row_off = (static_cast<int64_t>(q_base + warp_id) * q_heads + q_head0 + gid) * D_HEAD;
            const uint16_t* g_row = gate ? (gate + row_off) : nullptr;
            uint16_t* out_row = out + row_off;
            #pragma unroll
            for (int32_t ti = 0; ti < kVoTiles; ++ti) {
                const int32_t c = ti * 8 + t_in_g * 2;
                float v0 = o_acc[ti][0] * inv_l;
                float v1 = o_acc[ti][1] * inv_l;
                if (g_row != nullptr) {
                    v0 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c)));
                    v1 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c + 1)));
                }
                *reinterpret_cast<uint32_t*>(out_row + c) = qwen::qsa_ptx::pack_bf16x2(v0, v1);
            }
        }
    }
    qwen::qsa_ptx::pdl_trigger();
}

} // namespace qwen::qsa_opt

namespace {

int shape_valid(const void* a, const void* b, const void* c, int h, int hd, int ratio) {
    if (!a || !b || !c) return qwen::set_error(attn_qsa, "QSA pointers must be non-null");
    if (h <= 0 || hd <= 0 || ratio <= 0 || h > 32 || hd > 4096)
        return qwen::set_error(attn_qsa, "QSA requires heads 1..32 and head_dim 1..4096");
    return 0;
}

inline size_t align_up_256(size_t n) {
    return (n + 255ull) & ~255ull;
}

inline bool qsa_pdl_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_SM100_PDL");
        if (!env || !env[0]) return true;
        return std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

inline bool qsa_select_12bit_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_QSA_SELECT_12BIT");
        if (!env || !env[0]) return true;
        return std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

inline bool qsa_fp4_qblk_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_QSA_FP4_QBLK");
        if (!env || !env[0]) return false;
        return std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

inline bool qsa_fp4_opt_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_QSA_FP4_OPT");
        if (!env || !env[0]) return false;
        return std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

inline bool qsa_fp4_s33_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_QSA_FP4_S33");
        if (!env || !env[0]) return true;
        return std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

inline bool qsa_score_opt_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_QSA_SCORE_OPT");
        if (!env || !env[0]) return true;
        return std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

inline bool qsa_score_async_k_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_QSA_SCORE_ASYNC_K");
        if (!env || !env[0]) return true;
        return std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

inline bool qsa_score_smem48_enabled() {
    const char* env = std::getenv("DRAGHAENGINE_QSA_SCORE_SMEM48");
    return env && env[0] && std::strcmp(env, "0") != 0;
}

inline bool qsa_select_1pass_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_QSA_SELECT_1PASS");
        if (!env || !env[0]) return true;
        return std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

// QP4: PackGQA (grid.y = kv_heads, 8 Q_pos x 8 GQA heads per BM=64 tile -> 8x less KV load/dequant)
// 0 = off, 1 = SingleBuf 48 KiB (2 CTAs/SM on SM120), 2 = DoubleBuf 64 KiB (1 CTA/SM)
inline int qsa_fa4_packgqa_mode() {
    // Promoted default-ON (sb=1, 48 KiB, 2 CTAs/SM, diffs=0, 1.50x bench, Wave 9 ABBA Delta-NLL=0.0). Set =0 to disable.
    const char* env = std::getenv("DRAGHAENGINE_QSA_FA4_PACKGQA");
    if (!env || !env[0]) return 1;
    if (std::strcmp(env, "0") == 0) return 0;
    if (std::strcmp(env, "2") == 0) return 2;
    return 1;
}

// QP2: Epilogue-fused in-score strip partial top-k (Delta-NLL = 0.0)
inline bool qsa_score_fused_strip_enabled() {
    const char* e = std::getenv("DRAGHAENGINE_QSA_SCORE_FUSED_STRIP");
    return e && e[0] && std::strcmp(e, "0") != 0;
}
// QP3: Full-kBM=64 INT8 s32.s8.s8.s32 m16n8k32 paged indexer score (<= 42.5 KiB SMEM, 2 CTAs/SM)
inline bool qsa_score_int8_tc_enabled() {
    const char* e = std::getenv("DRAGHAENGINE_QSA_SCORE_INT8_TC");
    return e && e[0] && std::strcmp(e, "0") != 0;
}
// QP5a: Native SM120a kind::mxf4nvf4.scale_vec::4X.m16n8k64.e2m1.e2m1.f32.ue4m3 sparse QK^T
inline bool qsa_fp4_mxf4_enabled() {
    const char* e = std::getenv("DRAGHAENGINE_QSA_FP4_MXF4");
    return e && e[0] && std::strcmp(e, "0") != 0;
}
// QP6: Single-kernel fused QSA prep + KV scatter + group-4 k_idx compress
inline bool qsa_prep_fused_enabled() {
    // Promoted default-ON (Wave 7-9 ABBA Delta-NLL=0.0). Set =0 to disable.
    const char* e = std::getenv("DRAGHAENGINE_QSA_PREP_FUSED");
    if (!e || !e[0]) return true;
    return std::strcmp(e, "0") != 0;
}
// QD2: Tunable direct 1pass limit (default keeps kMultiCtaSmallDirectLimit=4096) & single-launch coop top-k
inline int32_t qsa_mc_direct_limit() {
    const char* e = std::getenv("DRAGHAENGINE_QSA_MC_DIRECT_LIMIT");
    if (!e || !e[0]) return qwen::qsa::kMultiCtaSmallDirectLimit;
    const long v = std::strtol(e, nullptr, 10);
    return (v >= 512 && v <= 131072) ? static_cast<int32_t>(v) : qwen::qsa::kMultiCtaSmallDirectLimit;
}
inline bool qsa_select_coop_enabled() {
    const char* e = std::getenv("DRAGHAENGINE_QSA_SELECT_COOP");
    return e && e[0] && std::strcmp(e, "0") != 0;
}
// QD3: Native SM120a FP8 m16n8k32 TC split-KV decode for IsFp8Kv / IsFp8K_Fp4V
inline bool qsa_decode_fp8_tc_enabled() {
    const char* e = std::getenv("DRAGHAENGINE_QSA_DECODE_FP8_TC");
    return e && e[0] && std::strcmp(e, "0") != 0;
}
// QD4: Streaming L1::evict_first.L2::evict_first verify indexer score
inline bool qsa_score_evict_first_enabled() {
    // Promoted default-ON (Wave 7-9 ABBA Delta-NLL=0.0, W4 dec +1.9%). Set =0 to disable.
    const char* e = std::getenv("DRAGHAENGINE_QSA_SCORE_EVICT_FIRST");
    if (!e || !e[0]) return true;
    return std::strcmp(e, "0") != 0;
}

inline bool qsa_select_strip_topk_enabled() {
    const char* env = std::getenv("DRAGHAENGINE_QSA_SELECT_STRIP_TOPK");
    return env && env[0] && std::strcmp(env, "0") != 0;
}

inline qwen::qsa::StripCand* acquire_strip_cand_buf(int dev, size_t need_bytes) {
    static std::mutex mu;
    static std::array<qwen::qsa::StripCand*, 16> ptrs{};
    static std::array<size_t, 16> caps{};
    std::lock_guard<std::mutex> lock(mu);
    const int slot = (dev >= 0 && dev < 16) ? dev : 0;
    if (caps[slot] < need_bytes) {
        if (ptrs[slot]) cudaFree(ptrs[slot]);
        ptrs[slot] = nullptr;
        caps[slot] = 0;
        void* p = nullptr;
        if (cudaMalloc(&p, need_bytes) == cudaSuccess) {
            ptrs[slot] = static_cast<qwen::qsa::StripCand*>(p);
            caps[slot] = need_bytes;
        }
    }
    return ptrs[slot];
}

constexpr int32_t kSplitKvMaxSplits = 64; // shared upper bound for choose_split_kv_count & workspace sizing

int get_arch_major(int dev) {
    static std::mutex mu;
    static std::array<int, 16> majors{};
    static std::array<bool, 16> valid{};
    if (dev >= 0 && dev < 16) {
        std::lock_guard<std::mutex> lock(mu);
        if (valid[dev]) return majors[dev];
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            majors[dev] = prop.major;
            valid[dev] = true;
            return prop.major;
        }
    }
    return 8;
}

int32_t get_device_sm_count(int dev) {
    static std::mutex mu;
    static std::array<int32_t, 16> sm_counts{};
    static std::array<bool, 16> valid{};
    if (dev >= 0 && dev < 16) {
        std::lock_guard<std::mutex> lock(mu);
        if (valid[dev]) return sm_counts[dev];
        int sm = 0;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
            sm_counts[dev] = static_cast<int32_t>(sm);
            valid[dev] = true;
            return sm_counts[dev];
        }
    }
    return 128;
}

template <typename KernelFn, typename... Args>
cudaError_t launch_qsa_pdl_aware(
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

struct CachedQsaWorkspace {
    void* ptr = nullptr;
    size_t capacity = 0;
    void* retired[64]{};
    int32_t retired_count = 0;
    ~CachedQsaWorkspace() {
        if (ptr) cudaFree(ptr);
        for (int32_t i = 0; i < retired_count; ++i) {
            if (retired[i]) cudaFree(retired[i]);
        }
    }
};

cudaError_t acquire_qsa_workspace(int dev, size_t needed, void** out_ptr) {
    static std::mutex mu;
    static std::array<CachedQsaWorkspace, 16> arenas{};
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(mu);
    if (arenas[dev].capacity < needed) {
        const size_t alloc_bytes = std::max(needed, size_t{256 * 1024});
        void* next_ptr = nullptr;
        cudaError_t err = cudaMalloc(&next_ptr, alloc_bytes);
        if (err != cudaSuccess) {
            return err;
        }
        if (arenas[dev].ptr && arenas[dev].retired_count < 64) {
            arenas[dev].retired[arenas[dev].retired_count++] = arenas[dev].ptr;
        }
        arenas[dev].ptr = next_ptr;
        arenas[dev].capacity = alloc_bytes;
    }
    *out_ptr = arenas[dev].ptr;
    return cudaSuccess;
}

inline int32_t choose_split_kv_count(
    int32_t max_ctx_len,
    int32_t batch_size,
    int32_t kv_heads,
    int32_t sm_count,
    bool is_fp4_kv
) {
    const int32_t min_splits = 1;
    const int32_t max_splits = kSplitKvMaxSplits; // bounded by qwen_qsa_split_kv_workspace_bytes
    // On high-SM GPUs (e.g. RTX PRO 6000 Blackwell, 188 SMs; 4 CTAs/SM occupancy for FP4 TC),
    // target 512 CTAs for FP4 KV (at M=8, kv_heads=2 -> 32 splits = 512 CTAs, exact 64 KV tokens/CTA
    // = 1 full 4-warp tile, 10.9 warps/SM, zero 4th-CTA wave tail) and <= 2*sm_count (368) for BF16 KV.
    const int32_t target_ctas = (sm_count >= 128)
        ? (is_fp4_kv ? 512 : std::min(368, sm_count * 2))
        : std::max(128, sm_count * 2);
    const int32_t cur_ctas = std::max(1, batch_size * kv_heads);
    const int32_t wanted = (target_ctas + cur_ctas - 1) / cur_ctas;
    return std::min(max_splits, std::max(min_splits, std::min(wanted, std::max(1, max_ctx_len / 32))));
}

struct MultiCtaSelectArena {
    void* ptr = nullptr;
    qwen::qsa::MultiCtaWorkspacePtrs view{};
    std::atomic<bool> ready{false};
    ~MultiCtaSelectArena() {
        if (ptr) cudaFree(ptr);
    }
};

inline size_t multi_cta_workspace_bytes() {
    size_t off = 0;
    off += align_up_256(static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * qwen::qsa::kMultiCtaHistBins * sizeof(uint32_t));
    off += align_up_256(static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * qwen::qsa::kMultiCtaMaxCand * sizeof(uint32_t));
    off += align_up_256(static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * qwen::qsa::kMultiCtaMaxCand * sizeof(int32_t));
    off += align_up_256(static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * qwen::qsa::kMultiCtaMaxSplits * sizeof(int32_t));
    off += align_up_256(static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * sizeof(uint32_t));
    off += align_up_256(static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * sizeof(uint32_t));
    off += align_up_256(static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * sizeof(qwen::qsa::MultiCtaMeta));
    return off;
}

inline qwen::qsa::MultiCtaWorkspacePtrs make_multi_cta_view(void* base) {
    auto* p = static_cast<uint8_t*>(base);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        void* out = p + off;
        off += align_up_256(bytes);
        return out;
    };
    qwen::qsa::MultiCtaWorkspacePtrs v{};
    v.g_hist = static_cast<uint32_t*>(take(
        static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * qwen::qsa::kMultiCtaHistBins * sizeof(uint32_t)));
    v.g_cand_keys = static_cast<uint32_t*>(take(
        static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * qwen::qsa::kMultiCtaMaxCand * sizeof(uint32_t)));
    v.g_cand_idx = static_cast<int32_t*>(take(
        static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * qwen::qsa::kMultiCtaMaxCand * sizeof(int32_t)));
    v.g_slice_eq_cnt = static_cast<int32_t*>(take(
        static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * qwen::qsa::kMultiCtaMaxSplits * sizeof(int32_t)));
    v.g_done = static_cast<uint32_t*>(take(
        static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * sizeof(uint32_t)));
    v.g_cand_cnt = static_cast<uint32_t*>(take(
        static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * sizeof(uint32_t)));
    v.g_meta = static_cast<qwen::qsa::MultiCtaMeta*>(take(
        static_cast<size_t>(qwen::qsa::kMultiCtaMaxQueries) * sizeof(qwen::qsa::MultiCtaMeta)));
    return v;
}

bool acquire_multi_cta_select_workspace(
    int dev, cudaStream_t stream, bool check_capture, qwen::qsa::MultiCtaWorkspacePtrs* out_view
) {
    static std::mutex mu;
    static std::array<MultiCtaSelectArena, 16> arenas{};
    if (dev < 0 || dev >= 16) return false;
    if (arenas[dev].ready.load(std::memory_order_acquire)) {
        *out_view = arenas[dev].view;
        return true;
    }
    if (check_capture) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
            cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(mu);
    if (!arenas[dev].ready.load(std::memory_order_relaxed)) {
        int prev_dev = -1;
        const bool switched = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev);
        if (switched && cudaSetDevice(dev) != cudaSuccess) {
            return false;
        }
        const size_t bytes = multi_cta_workspace_bytes();
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            if (switched) cudaSetDevice(prev_dev);
            return false;
        }
        cudaError_t zerr = cudaSuccess;
        if (check_capture && stream != nullptr) {
            zerr = cudaMemsetAsync(p, 0, bytes, stream);
        } else {
            zerr = cudaMemset(p, 0, bytes);
            if (zerr == cudaSuccess) {
                zerr = cudaStreamSynchronize(nullptr);
            }
        }
        if (zerr != cudaSuccess) {
            cudaFree(p);
            if (switched) cudaSetDevice(prev_dev);
            return false;
        }
        if (switched) cudaSetDevice(prev_dev);
        arenas[dev].ptr = p;
        arenas[dev].view = make_multi_cta_view(p);
        arenas[dev].ready.store(true, std::memory_order_release);
    }
    *out_view = arenas[dev].view;
    return true;
}

inline int32_t choose_multi_cta_splits(int32_t num_queries, int32_t score_stride) {
    const int32_t q = std::max<int32_t>(1, num_queries);
    const int32_t target = (q == 1) ? 64 : std::max<int32_t>(8, 128 / q);
    const int32_t by_stride = std::max<int32_t>(1, (score_stride + 511) / 512);
    return std::max<int32_t>(1, std::min<int32_t>(qwen::qsa::kMultiCtaMaxSplits, std::min<int32_t>(target, by_stride)));
}

} // namespace

extern "C" int32_t qwen_attn_qsa_init(int32_t device) {
    try {
        const int32_t rc = qwen::cuda_init(device, attn_qsa, "libdragha_engine_attn_qsa");
        if (rc == QWEN_CUDA_OK && device >= 0 && device < 16) {
            qwen::qsa::MultiCtaWorkspacePtrs unused{};
            (void)acquire_multi_cta_select_workspace(device, nullptr, false, &unused);
        }
        return rc;
    } catch (const std::exception& e) {
        return qwen::set_error(attn_qsa, e.what(), QWEN_CUDA_INTERNAL);
    }
}

extern "C" int32_t qwen_qsa_prepare_compressed_tail_with_base(
    const uint16_t* k_raw, const float* cos, const float* sin,
    const uint16_t* k_norm_weight, float* tail_state,
    int32_t* tail_len, const int32_t* cu_seqlens, uint16_t* k_comp,
    int32_t* output_counts, int32_t sequences, int32_t tokens, int32_t head_dim,
    int32_t compress_ratio, int32_t max_groups, float epsilon,
    int32_t group_base, cudaStream_t stream) {
    if (!k_raw || !cos || !sin || !k_norm_weight || !tail_state || !tail_len ||
        !cu_seqlens || !k_comp || !output_counts) {
        return qwen::set_error(attn_qsa, "compression pointers must be non-null");
    }
    if (sequences <= 0 || tokens <= 0 || head_dim < 64 || head_dim > 4096 ||
        head_dim % 2 || compress_ratio < 2 || compress_ratio > 128) {
        return qwen::set_error(attn_qsa, "compression config: hd>=64 even, ratio 2..128");
    }
    if (!(epsilon > 0.0f) || max_groups <= 0 || group_base < 0) {
        return qwen::set_error(attn_qsa, "compression max_groups/base/epsilon invalid");
    }
    qwen::qsa::compute_compressed_bases_kernel<<<1, 1, 0, stream>>>(
        tail_len, cu_seqlens, output_counts, sequences, compress_ratio, group_base);
    if (int rc = qwen::check_launch(attn_qsa, "qwen_qsa_compute_compressed_bases")) return rc;
    qwen::qsa::prepare_compressed_with_base_kernel<<<sequences, 256, 0, stream>>>(
        k_raw, cos, sin, k_norm_weight, tail_state, tail_len, cu_seqlens, k_comp,
        output_counts, sequences, head_dim, compress_ratio, max_groups, epsilon);
    return qwen::check_launch(attn_qsa, "qwen_qsa_prepare_compressed_tail");
}

extern "C" int32_t qwen_qsa_prepare_compressed_tail(
    const uint16_t* k_raw, const float* cos, const float* sin,
    const uint16_t* k_norm_weight, float* tail_state,
    int32_t* tail_len, const int32_t* cu_seqlens,
    uint16_t* k_comp, int32_t* output_counts,
    int32_t sequences, int32_t tokens, int32_t head_dim,
    int32_t compress_ratio, int32_t max_groups, float epsilon,
    cudaStream_t stream) {
    return qwen_qsa_prepare_compressed_tail_with_base(
        k_raw, cos, sin, k_norm_weight, tail_state, tail_len, cu_seqlens,
        k_comp, output_counts, sequences, tokens, head_dim,
        compress_ratio, max_groups, epsilon, 0, stream);
}

extern "C" int32_t qwen_qsa_indexer_topk(
    const uint16_t* q_idx, const uint16_t* k_comp, float* scores,
    int32_t* selected_groups, int32_t* token_indices,
    int32_t heads, int32_t head_dim, int32_t groups,
    int32_t compress_ratio, int32_t causal_len, int32_t top_groups,
    cudaStream_t stream) {
    if (int rc = shape_valid(q_idx, k_comp, token_indices, heads, head_dim, compress_ratio)) return rc;
    if (!selected_groups) return qwen::set_error(attn_qsa, "selected_groups must be non-null");
    if (groups < 0 || top_groups < 0 || top_groups > groups || top_groups > 512 ||
        groups > causal_len / compress_ratio || causal_len < 0) {
        return qwen::set_error(attn_qsa, "group/topk shape invalid (top_groups <= 512)");
    }
    if (groups > 0) {
        if (!scores) return qwen::set_error(attn_qsa, "scores required for nonempty groups");
        qwen::qsa::indexer_score_kernel<<<groups, 256, 0, stream>>>(
            q_idx, k_comp, scores, heads, head_dim, groups);
        if (int rc = qwen::check_launch(attn_qsa, "qwen_qsa_indexer_scores")) return rc;
    }
    if (qsa_select_12bit_enabled()) {
        qwen::qsa::indexer_select_kernel<true><<<1, 256, 0, stream>>>(
            scores, selected_groups, token_indices, groups, compress_ratio, causal_len, top_groups);
    } else {
        qwen::qsa::indexer_select_kernel<false><<<1, 256, 0, stream>>>(
            scores, selected_groups, token_indices, groups, compress_ratio, causal_len, top_groups);
    }
    return qwen::check_launch(attn_qsa, "qwen_qsa_indexer_topk");
}

extern "C" int32_t qwen_qsa_indexer_topk_int8idx(
    const uint16_t* q_idx, const uint16_t* k_comp, float* scores,
    int32_t* selected_groups, int32_t* token_indices,
    int32_t heads, int32_t head_dim, int32_t groups,
    int32_t compress_ratio, int32_t causal_len, int32_t top_groups,
    cudaStream_t stream) {
    if (int rc = shape_valid(q_idx, k_comp, token_indices, heads, head_dim, compress_ratio)) return rc;
    if (!selected_groups) return qwen::set_error(attn_qsa, "selected_groups must be non-null");
    if (groups < 0 || top_groups < 0 || top_groups > groups || top_groups > 512 ||
        groups > causal_len / compress_ratio || causal_len < 0) {
        return qwen::set_error(attn_qsa, "group/topk shape invalid (top_groups <= 512)");
    }
    if (groups > 0) {
        if (!scores) return qwen::set_error(attn_qsa, "scores required for nonempty groups");
        qwen::qsa::indexer_score_kernel<true><<<groups, 256, 0, stream>>>(
            q_idx, k_comp, scores, heads, head_dim, groups);
        if (int rc = qwen::check_launch(attn_qsa, "qwen_qsa_indexer_scores")) return rc;
    }
    if (qsa_select_12bit_enabled()) {
        qwen::qsa::indexer_select_kernel<true><<<1, 256, 0, stream>>>(
            scores, selected_groups, token_indices, groups, compress_ratio, causal_len, top_groups);
    } else {
        qwen::qsa::indexer_select_kernel<false><<<1, 256, 0, stream>>>(
            scores, selected_groups, token_indices, groups, compress_ratio, causal_len, top_groups);
    }
    return qwen::check_launch(attn_qsa, "qwen_qsa_indexer_topk");
}

extern "C" int32_t qwen_qsa_gqa_causal(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, uint16_t* out,
    int32_t q_heads, int32_t kv_heads, int32_t q_len, int32_t kv_len,
    int32_t head_dim, float scale, cudaStream_t stream) {
    if (!q || !k || !v || !out) return qwen::set_error(attn_qsa, "GQA pointers must be non-null");
    if (q_heads <= 0 || kv_heads <= 0 || q_len <= 0 || kv_len < q_len ||
        head_dim <= 0 || q_heads % kv_heads != 0 || !(scale > 0.0f)) {
        return qwen::set_error(attn_qsa, "GQA shapes must be causal, positive and q_heads divisible by kv_heads");
    }
    const size_t smem = static_cast<size_t>(kv_len) * sizeof(float);
    int rc = qwen::check_cuda(
        qwen::qsa_ptx::ensure_smem_attribute(reinterpret_cast<const void*>(qwen::qsa::gqa_causal_kernel), smem),
        attn_qsa, "GQA shared memory");
    if (rc) return rc;
    dim3 grid(q_len, q_heads);
    qwen::qsa::gqa_causal_kernel<<<grid, 256, smem, stream>>>(
        q, k, v, gate, out, q_heads, kv_heads, q_len, kv_len, head_dim, scale);
    return qwen::check_launch(attn_qsa, "qwen_qsa_gqa_causal");
}

namespace {

inline std::atomic<int32_t>& qsa_kv_fp4_rotate_storage() {
    static std::atomic<int32_t> enabled{[]() -> int32_t {
        const char* e = std::getenv("DRAGHAENGINE_KV_FP4_ROTATE");
        if (!e || !e[0]) return 0;
        if (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
            std::strcmp(e, "TRUE") == 0 || std::strcmp(e, "yes") == 0 ||
            std::strcmp(e, "on") == 0) {
            return 1;
        }
        return 0;
    }()};
    return enabled;
}

inline int32_t qsa_kv_fp4_rotate_enabled() {
    return qsa_kv_fp4_rotate_storage().load(std::memory_order_relaxed);
}

inline std::atomic<float>& qsa_skip_softmax_thresh_storage() {
    static std::atomic<float> thresh{[]() -> float {
        const char* e = std::getenv("DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH");
        if (!e || !e[0]) return 0.0f;
        char* end = nullptr;
        const float v = std::strtof(e, &end);
        if (end == e || !std::isfinite(v) || v <= 0.0f) return 0.0f;
        return std::min(v, 0.1f);
    }()};
    return thresh;
}

inline float qsa_skip_softmax_log2_thresh() {
    const float t = qsa_skip_softmax_thresh_storage().load(std::memory_order_relaxed);
    return (t > 0.0f) ? std::log2(t) : -INFINITY;
}

template <bool IsFp4Kv, bool IsFp8Kv = false, bool IsInt8Idx = false, bool IsFp8K_Fp4V = false>
int32_t qsa_prep_kv_store_impl(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    void* k_cache, void* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream) {
    static_assert((IsFp4Kv ? 1 : 0) + (IsFp8Kv ? 1 : 0) + (IsFp8K_Fp4V ? 1 : 0) <= 1,
                  "KV storage modes are mutually exclusive");
    const bool kv_only = (qg_proj == nullptr && q_out == nullptr && gate_out == nullptr && q_norm_w == nullptr);
    const bool has_q = (qg_proj != nullptr && q_out != nullptr && gate_out != nullptr && q_norm_w != nullptr);
    if ((!kv_only && !has_q) || !k_proj || !v_proj || !k_norm_w ||
        !cos || !sin || !slot_mapping || !k_cache || !v_cache) {
        return qwen::set_error(attn_qsa, "qwen_qsa_prep_kv_store pointers must be non-null");
    }
    if (sequences <= 0 || tokens <= 0 || (!kv_only && q_heads <= 0) || q_heads < 0 || kv_heads <= 0 ||
        head_dim < 64 || head_dim > 4096 || (head_dim & 1) != 0 ||
        (IsFp4Kv && (head_dim & 31) != 0) ||
        ((IsFp8Kv || IsFp8K_Fp4V) && !(head_dim == 64 || head_dim == 128 || head_dim == 256)) ||
        rotary_dim < 2 || rotary_dim > head_dim || (rotary_dim & 1) != 0 ||
        rope_stride < (rotary_dim >> 1) || !(epsilon > 0.0f)) {
        return qwen::set_error(attn_qsa, "qwen_qsa_prep_kv_store invalid dimensions");
    }
    const bool has_idx = (qk_idx_proj != nullptr);
    const bool has_q_idx = has_idx && (q_idx_out != nullptr);
    if (has_idx) {
        if (!cu_seqlens || !k_idx_norm_w || (has_q_idx && !q_idx_norm_w) ||
            !tail_state || !tail_len || !idx_k_cache || !output_counts) {
            return qwen::set_error(attn_qsa, "qwen_qsa_prep_kv_store indexer pointers must be non-null");
        }
        if (idx_heads <= 0 || idx_head_dim < rotary_dim || idx_head_dim > 4096 ||
            compress_ratio < 2 || compress_ratio > 128 || max_groups <= 0 || group_base < 0) {
            return qwen::set_error(attn_qsa, "qwen_qsa_prep_kv_store invalid indexer parameters");
        }
    }

    const int32_t rotate_qk = IsFp4Kv ? qsa_kv_fp4_rotate_enabled() : 0;
    int rc = 0;
    // QP6: Single-kernel fused QSA prep + KV scatter + group-4 k_idx compress + tail (BF16 KV path, 33-44 -> 11 launches)
    if constexpr (!IsFp4Kv && !IsFp8Kv && !IsFp8K_Fp4V) {
        if (has_idx && qsa_prep_fused_enabled() && idx_head_dim <= 256 && compress_ratio >= 2) {
            const dim3 fused_grid(static_cast<unsigned int>(tokens + sequences));
            cudaError_t ferr = launch_qsa_pdl_aware(
                qwen::qsa_qp::qsa_prep_and_compress_fused_kernel<false, false, false, IsInt8Idx>,
                fused_grid, dim3(256), 0, stream, (get_arch_major(0) >= 9) && qsa_pdl_enabled(),
                qg_proj, k_proj, v_proj, qk_idx_proj,
                q_norm_w, k_norm_w, q_idx_norm_w, k_idx_norm_w,
                cos, sin, slot_mapping, cu_seqlens, state_indices,
                tail_state, tail_len,
                has_q ? q_out : nullptr, gate_out, static_cast<uint16_t*>(k_cache), static_cast<uint16_t*>(v_cache),
                has_q_idx ? q_idx_out : nullptr, idx_k_cache, idx_k_slots, output_counts,
                tokens, sequences, q_heads, kv_heads, head_dim,
                idx_heads, idx_head_dim, rotary_dim, rope_stride,
                compress_ratio, max_groups, epsilon, rotate_qk);
            return qwen::check_cuda(ferr, attn_qsa, "qsa_prep_and_compress_fused_kernel");
        }
    }
    if (tokens <= 16) {
        const int32_t eff_q_heads = has_q ? q_heads : 0;
        const int32_t head_jobs = eff_q_heads + kv_heads + (has_q_idx ? idx_heads : 0);
        const size_t head_smem = static_cast<size_t>(std::max(head_dim, has_q_idx ? idx_head_dim : 0)) * sizeof(float);
        rc = qwen::check_cuda(
            qwen::qsa_ptx::ensure_smem_attribute(
                reinterpret_cast<const void*>(qwen::qsa::qsa_prep_qkv_scatter_head_kernel<IsFp4Kv, IsFp8Kv, IsFp8K_Fp4V>), head_smem),
            attn_qsa, "qsa_prep_qkv_scatter_head_kernel smem");
        if (rc) return rc;

        const dim3 prep_grid(static_cast<unsigned int>(head_jobs), static_cast<unsigned int>(tokens));
        qwen::qsa::qsa_prep_qkv_scatter_head_kernel<IsFp4Kv, IsFp8Kv, IsFp8K_Fp4V><<<prep_grid, 32, head_smem, stream>>>(
            qg_proj, k_proj, v_proj, qk_idx_proj, q_norm_w, k_norm_w, q_idx_norm_w,
            cos, sin, slot_mapping, q_out, gate_out, k_cache, v_cache, q_idx_out,
            tokens, eff_q_heads, kv_heads, head_dim, idx_heads, idx_head_dim,
            rotary_dim, rope_stride, epsilon, rotate_qk);
        if ((rc = qwen::check_launch(attn_qsa, "qsa_prep_qkv_scatter_head_kernel"))) return rc;
    } else {
        const size_t smem = 8ull * static_cast<size_t>(std::max(head_dim, has_q_idx ? idx_head_dim : 0)) * sizeof(float);
        rc = qwen::check_cuda(
            qwen::qsa_ptx::ensure_smem_attribute(
                reinterpret_cast<const void*>(qwen::qsa::qsa_prep_qkv_scatter_kernel<IsFp4Kv, IsFp8Kv, IsFp8K_Fp4V>), smem),
            attn_qsa, "qsa_prep_qkv_scatter_kernel smem");
        if (rc) return rc;

        qwen::qsa::qsa_prep_qkv_scatter_kernel<IsFp4Kv, IsFp8Kv, IsFp8K_Fp4V><<<tokens, 256, smem, stream>>>(
            qg_proj, k_proj, v_proj, qk_idx_proj, q_norm_w, k_norm_w, q_idx_norm_w,
            cos, sin, slot_mapping, q_out, gate_out, k_cache, v_cache, q_idx_out,
            tokens, has_q ? q_heads : 0, kv_heads, head_dim, idx_heads, idx_head_dim,
            rotary_dim, rope_stride, epsilon, rotate_qk);
        if ((rc = qwen::check_launch(attn_qsa, "qsa_prep_qkv_scatter_kernel"))) return rc;
    }

    if (has_idx) {
        qwen::qsa::compute_compressed_bases_indexed_kernel<<<1, 1, 0, stream>>>(
            tail_len, cu_seqlens, state_indices, output_counts, sequences, compress_ratio, group_base);
        if ((rc = qwen::check_launch(attn_qsa, "compute_compressed_bases_indexed_kernel"))) return rc;

        if (tokens >= 32 && idx_head_dim <= 256) {
            const int32_t est_groups = std::max(1, (tokens + compress_ratio - 1) / compress_ratio);
            const int32_t group_ctas = std::min(2048, std::max(sequences, (est_groups + 3) / 4));
            qwen::qsa::qsa_compress_k_idx_groups_parallel_kernel<IsInt8Idx><<<group_ctas, 128, 0, stream>>>(
                qk_idx_proj, cos, sin, k_idx_norm_w, cu_seqlens, state_indices,
                tail_state, tail_len, idx_k_cache, idx_k_slots, slot_mapping, output_counts,
                sequences, idx_heads, idx_head_dim, rotary_dim, rope_stride,
                compress_ratio, max_groups, epsilon);
            if ((rc = qwen::check_launch(attn_qsa, "qsa_compress_k_idx_groups_parallel_kernel"))) return rc;

            qwen::qsa::qsa_compress_k_idx_tail_parallel_kernel<<<sequences, 128, 0, stream>>>(
                qk_idx_proj, cos, sin, cu_seqlens, state_indices,
                tail_state, tail_len, idx_k_slots, slot_mapping, output_counts,
                sequences, idx_heads, idx_head_dim, rotary_dim, rope_stride,
                compress_ratio, max_groups);
            if ((rc = qwen::check_launch(attn_qsa, "qsa_compress_k_idx_tail_parallel_kernel"))) return rc;
        } else {
            qwen::qsa::qsa_compress_k_idx_strided_kernel<IsInt8Idx><<<sequences, 256, 0, stream>>>(
                qk_idx_proj, cos, sin, k_idx_norm_w, cu_seqlens, state_indices,
                tail_state, tail_len, idx_k_cache, idx_k_slots, slot_mapping, output_counts,
                sequences, idx_heads, idx_head_dim, rotary_dim, rope_stride,
                compress_ratio, max_groups, epsilon);
            if ((rc = qwen::check_launch(attn_qsa, "qsa_compress_k_idx_strided_kernel"))) return rc;
        }
    }
    return QWEN_CUDA_OK;
}

template <bool IsFp4Kv, bool IsFp8Kv = false, bool IsFp8K_Fp4V = false>
int32_t qsa_prefill_fa4_impl(
    const uint16_t* q, const void* k, const void* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_kv,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv,
    int32_t sparse_stride, int32_t sparse_per_query,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, float rescale_threshold_log2, int32_t dense_bypass_len,
    cudaStream_t stream) {
    static_assert((IsFp4Kv ? 1 : 0) + (IsFp8Kv ? 1 : 0) + (IsFp8K_Fp4V ? 1 : 0) <= 1,
                  "KV storage modes are mutually exclusive");
    if (!q || !k || !v || !out || !cu_seqlens_q || !cu_seqlens_kv) {
        return qwen::set_error(attn_qsa, "qwen_qsa_prefill_fa4 pointers must be non-null");
    }
    if (batch_size <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0 ||
        head_dim <= 0 || !(scale > 0.0f)) {
        return qwen::set_error(attn_qsa, "qwen_qsa_prefill_fa4 invalid shapes");
    }
    if (IsFp4Kv && !(head_dim == 64 || head_dim == 128 || head_dim == 256)) {
        return qwen::set_error(attn_qsa, "qwen_qsa_prefill_fa4_fp4 requires head_dim in {64, 128, 256}");
    }
    if ((IsFp8Kv || IsFp8K_Fp4V) && !(head_dim == 64 || head_dim == 128 || head_dim == 256)) {
        return qwen::set_error(attn_qsa, "qwen_qsa_prefill_fa4_fp8 requires head_dim in {64, 128, 256}");
    }
    if (block_tables != nullptr && (max_blocks_per_seq <= 0 || block_size <= 0)) {
        return qwen::set_error(attn_qsa, "qwen_qsa_prefill_fa4 invalid paged KV parameters");
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const bool enable_pdl = (get_arch_major(dev) >= 9) && qsa_pdl_enabled();
    const float tau = (rescale_threshold_log2 > 0.0f) ? rescale_threshold_log2 : 8.0f;
    const int32_t bypass_len = (dense_bypass_len > 0) ? dense_bypass_len : 2048;
    const float skip_log2_thresh = qsa_skip_softmax_log2_thresh();

    const bool has_per_query_sparse = (token_indices != nullptr && num_selected_kv != nullptr && sparse_per_query != 0);
    const bool tc_supported_dim = (head_dim == 64 || head_dim == 128 || head_dim == 256);
    const int32_t gqa_ratio = q_heads / kv_heads;
    int rc = QWEN_CUDA_OK;

    // WS3: DRAGHAENGINE_PREFILL_ATTN_TILE=auto|64|128. Br is hardcoded 64 in
    // qsa_fa4_prefill_kernel (qsa_indexer.cuh:2000; warp_q_base=warp_id*16 at
    // :2047 assumes 4 warps x 16 rows). Br=128 needs warp-row generalization
    // (2 row-pairs/thread or 8 warps) = kernel work, follow-up. Clamp to 64.
    static const int32_t attn_tile = []() {
        const char* e = std::getenv("DRAGHAENGINE_PREFILL_ATTN_TILE");
        if (!e || !e[0] || std::strcmp(e, "auto") == 0) return 64;
        const long n = std::strtol(e, nullptr, 10);
        return (n == 128) ? 128 : 64;
    }();
    (void)attn_tile; // resolved but clamped: all launches below use Br=64 kernel

    auto launch_fa4_prefill = [&](bool dense_prefix_only, int32_t grid_x) -> int32_t {
        const int packgqa_mode = (gqa_ratio == 8 && (dense_prefix_only || !has_per_query_sparse))
            ? qsa_fa4_packgqa_mode() : 0;
        if (packgqa_mode > 0 && (head_dim == 256 || head_dim == 128 || head_dim == 64)) {
            // Each PackGQA CTA handles 8 Q positions x 8 GQA heads sharing 1 KV head (8x fewer KV loads/dequants).
            const int32_t pg_grid_x = dense_prefix_only
                ? std::max(1, std::min(512, (bypass_len + 7) / 8))
                : std::max(1, std::min(1024, grid_x * 8));
            const dim3 pg_grid(pg_grid_x, kv_heads, batch_size);
            const dim3 pg_block(128);
            cudaError_t lerr = cudaSuccess;
            auto launch_pg = [&](auto dim_tag, auto sb_tag) -> int32_t {
                constexpr int32_t kD = decltype(dim_tag)::value;
                constexpr bool kSB = decltype(sb_tag)::value;
                constexpr size_t smem = qwen::qsa::qsa_fa4_packgqa_smem_bytes<kD, kSB>();
                auto fn = dense_prefix_only
                    ? qwen::qsa::qsa_fa4_prefill_packgqa_kernel<kD, IsFp4Kv, true, IsFp8Kv, IsFp8K_Fp4V, kSB>
                    : qwen::qsa::qsa_fa4_prefill_packgqa_kernel<kD, IsFp4Kv, false, IsFp8Kv, IsFp8K_Fp4V, kSB>;
                if ((rc = qwen::check_cuda(
                         qwen::qsa_ptx::ensure_smem_attribute(reinterpret_cast<const void*>(fn), smem),
                         attn_qsa, "FA4 PackGQA smem"))) {
                    return rc;
                }
                lerr = launch_qsa_pdl_aware(
                    fn, pg_grid, pg_block, smem, stream, enable_pdl,
                    q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
                    block_tables, max_blocks_per_seq, block_size,
                    token_indices, num_selected_kv, sparse_stride, sparse_per_query,
                    batch_size, q_heads, kv_heads, scale, tau, bypass_len, skip_log2_thresh);
                return qwen::check_cuda(lerr, attn_qsa, "qwen_qsa_prefill_fa4_packgqa");
            };
            const bool sb = (packgqa_mode == 1);
            if (head_dim == 256) return sb ? launch_pg(std::integral_constant<int32_t, 256>{}, std::true_type{}) : launch_pg(std::integral_constant<int32_t, 256>{}, std::false_type{});
            if (head_dim == 128) return sb ? launch_pg(std::integral_constant<int32_t, 128>{}, std::true_type{}) : launch_pg(std::integral_constant<int32_t, 128>{}, std::false_type{});
            return sb ? launch_pg(std::integral_constant<int32_t, 64>{}, std::true_type{}) : launch_pg(std::integral_constant<int32_t, 64>{}, std::false_type{});
        }
        const dim3 grid(grid_x, q_heads, batch_size);
        const dim3 block(128);
        cudaError_t lerr = cudaSuccess;
        if (head_dim == 256) {
            constexpr size_t smem = qwen::qsa::qsa_fa4_prefill_smem_bytes<256>();
            auto fn = dense_prefix_only
                ? qwen::qsa::qsa_fa4_prefill_kernel<256, IsFp4Kv, true, IsFp8Kv, IsFp8K_Fp4V>
                : qwen::qsa::qsa_fa4_prefill_kernel<256, IsFp4Kv, false, IsFp8Kv, IsFp8K_Fp4V>;
            if ((rc = qwen::check_cuda(
                     qwen::qsa_ptx::ensure_smem_attribute(reinterpret_cast<const void*>(fn), smem),
                     attn_qsa, "FA4 D=256 smem"))) {
                return rc;
            }
            lerr = launch_qsa_pdl_aware(
                fn, grid, block, smem, stream, enable_pdl,
                q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
                block_tables, max_blocks_per_seq, block_size,
                token_indices, num_selected_kv, sparse_stride, sparse_per_query,
                batch_size, q_heads, kv_heads, scale, tau, bypass_len, skip_log2_thresh);
        } else if (head_dim == 128) {
            constexpr size_t smem = qwen::qsa::qsa_fa4_prefill_smem_bytes<128>();
            auto fn = dense_prefix_only
                ? qwen::qsa::qsa_fa4_prefill_kernel<128, IsFp4Kv, true, IsFp8Kv, IsFp8K_Fp4V>
                : qwen::qsa::qsa_fa4_prefill_kernel<128, IsFp4Kv, false, IsFp8Kv, IsFp8K_Fp4V>;
            if ((rc = qwen::check_cuda(
                     qwen::qsa_ptx::ensure_smem_attribute(reinterpret_cast<const void*>(fn), smem),
                     attn_qsa, "FA4 D=128 smem"))) {
                return rc;
            }
            lerr = launch_qsa_pdl_aware(
                fn, grid, block, smem, stream, enable_pdl,
                q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
                block_tables, max_blocks_per_seq, block_size,
                token_indices, num_selected_kv, sparse_stride, sparse_per_query,
                batch_size, q_heads, kv_heads, scale, tau, bypass_len, skip_log2_thresh);
        } else {
            constexpr size_t smem = qwen::qsa::qsa_fa4_prefill_smem_bytes<64>();
            auto fn = dense_prefix_only
                ? qwen::qsa::qsa_fa4_prefill_kernel<64, IsFp4Kv, true, IsFp8Kv, IsFp8K_Fp4V>
                : qwen::qsa::qsa_fa4_prefill_kernel<64, IsFp4Kv, false, IsFp8Kv, IsFp8K_Fp4V>;
            lerr = launch_qsa_pdl_aware(
                fn, grid, block, smem, stream, enable_pdl,
                q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
                block_tables, max_blocks_per_seq, block_size,
                token_indices, num_selected_kv, sparse_stride, sparse_per_query,
                batch_size, q_heads, kv_heads, scale, tau, bypass_len, skip_log2_thresh);
        }
        return qwen::check_cuda(lerr, attn_qsa, "qwen_qsa_prefill_fa4");
    };

    // qsa_fa4_prefill_kernel's inner loops are SM80+ only (mma/cp.async under
    // __CUDA_ARCH__ >= 800). On sm70-sm75 fall through to the scalar
    // qsa_sparse_per_query_kernel fallback below instead of silently writing zeros.
    if (!has_per_query_sparse && tc_supported_dim && get_arch_major(dev) >= 8) {
        const int32_t grid_x = std::max(1, 256 / std::min(batch_size, 64));
        return launch_fa4_prefill(false, grid_x);
    }

    if (head_dim > 256) {
        return qwen::set_error(attn_qsa, "qwen_qsa_prefill_fa4 fallback requires head_dim <= 256");
    }

    if (has_per_query_sparse && tc_supported_dim && gqa_ratio <= 16 && get_arch_major(dev) >= 8) {
        const int32_t prefix_grid_x = std::max(1, std::min(256, (bypass_len + 63) / 64));
        if ((rc = launch_fa4_prefill(true, prefix_grid_x)) != QWEN_CUDA_OK) {
            return rc;
        }
        const dim3 grid(2048, kv_heads);
        const bool gqa_le8 = (gqa_ratio <= 8);
        cudaError_t lerr = cudaSuccess;
        auto launch_sparse_tc = [&](auto dim_tag, auto gqa_tag) {
            constexpr int32_t kD = decltype(dim_tag)::value;
            constexpr bool kGqaLe8 = decltype(gqa_tag)::value;
            if constexpr (IsFp4Kv) {
                const dim3 block(128);
                if (skip_log2_thresh > -1e30f) {
                    return launch_qsa_pdl_aware(
                        qwen::qsa::qsa_sparse_per_query_gqa_tc_kernel<kD, true, true, kGqaLe8, false, false>,
                        grid, block, 0, stream, enable_pdl,
                        q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
                        block_tables, max_blocks_per_seq, block_size,
                        token_indices, num_selected_kv, sparse_stride,
                        batch_size, q_heads, kv_heads, scale, bypass_len, skip_log2_thresh);
                }
                if constexpr (kGqaLe8) {
                    if (qsa_fp4_qblk_enabled()) {
                        return launch_qsa_pdl_aware(
                            qwen::qsa_opt::qsa_sparse_qblk4_gqa_tc_fp4_kernel<kD, true>,
                            grid, block, 0, stream, enable_pdl,
                            q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
                            block_tables, max_blocks_per_seq, block_size,
                            token_indices, num_selected_kv, sparse_stride,
                            batch_size, q_heads, kv_heads, scale, bypass_len);
                    }
                }
                if (qsa_fp4_opt_enabled()) {
                    const dim3 opt_grid(static_cast<unsigned int>(kv_heads), 2048u);
                    return launch_qsa_pdl_aware(
                        qwen::qsa_opt::qsa_sparse_per_query_gqa_tc_fp4_opt_kernel<kD, true, kGqaLe8>,
                        opt_grid, block, 0, stream, enable_pdl,
                        q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
                        block_tables, max_blocks_per_seq, block_size,
                        token_indices, num_selected_kv, sparse_stride,
                        batch_size, q_heads, kv_heads, scale, bypass_len);
                }
                if constexpr (kD == 256 && kGqaLe8) {
                    if (qsa_fp4_mxf4_enabled() && gqa_ratio == 8 && get_arch_major(dev) >= 12) {
                        const int32_t total_q_est = std::min<int32_t>(65535, std::max<int32_t>(1, batch_size * 8192));
                        const dim3 mx_grid(static_cast<unsigned int>(kv_heads), static_cast<unsigned int>(total_q_est));
                        qwen::qsa_qp::qsa_sparse_per_query_mxf4_d256_kernel<<<mx_grid, 128, 0, stream>>>(
                            q, static_cast<const uint8_t*>(k), static_cast<const uint8_t*>(v), gate, out,
                            cu_seqlens_q, cu_seqlens_kv, block_tables, max_blocks_per_seq, block_size,
                            token_indices, num_selected_kv, sparse_stride, batch_size, q_heads, kv_heads, scale, bypass_len);
                        return cudaGetLastError();
                    }
                }
                if (qsa_fp4_s33_enabled()) {
                    const dim3 s33_grid(static_cast<unsigned int>(kv_heads), 8192u);
                    return launch_qsa_pdl_aware(
                        qwen::qsa_opt::qsa_sparse_per_query_gqa_tc_fp4_s33_kernel<kD, true, kGqaLe8>,
                        s33_grid, block, 0, stream, enable_pdl,
                        q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
                        block_tables, max_blocks_per_seq, block_size,
                        token_indices, num_selected_kv, sparse_stride,
                        batch_size, q_heads, kv_heads, scale, bypass_len);
                }
                return launch_qsa_pdl_aware(
                    qwen::qsa_opt::qsa_sparse_per_query_gqa_tc_fp4_kernel<kD, true, kGqaLe8>,
                    grid, block, 0, stream, enable_pdl,
                    q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
                    block_tables, max_blocks_per_seq, block_size,
                    token_indices, num_selected_kv, sparse_stride,
                    batch_size, q_heads, kv_heads, scale, bypass_len);
            } else {
                // BF16, FP8, and mixed FP8-K/FP4-V use the indexer TC kernel (never FP4-only opt kernels).
                const dim3 block(static_cast<unsigned int>(
                    qwen::qsa::qsa_sparse_gqa_tc_threads<kD, false, IsFp8Kv, IsFp8K_Fp4V>()));
                return launch_qsa_pdl_aware(
                    qwen::qsa::qsa_sparse_per_query_gqa_tc_kernel<kD, false, true, kGqaLe8, IsFp8Kv, IsFp8K_Fp4V>,
                    grid, block, 0, stream, enable_pdl,
                    q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
                    block_tables, max_blocks_per_seq, block_size,
                    token_indices, num_selected_kv, sparse_stride,
                    batch_size, q_heads, kv_heads, scale, bypass_len, skip_log2_thresh);
            }
        };
        if (head_dim == 256) {
            lerr = gqa_le8
                ? launch_sparse_tc(std::integral_constant<int32_t, 256>{}, std::true_type{})
                : launch_sparse_tc(std::integral_constant<int32_t, 256>{}, std::false_type{});
        } else if (head_dim == 128) {
            lerr = gqa_le8
                ? launch_sparse_tc(std::integral_constant<int32_t, 128>{}, std::true_type{})
                : launch_sparse_tc(std::integral_constant<int32_t, 128>{}, std::false_type{});
        } else {
            lerr = gqa_le8
                ? launch_sparse_tc(std::integral_constant<int32_t, 64>{}, std::true_type{})
                : launch_sparse_tc(std::integral_constant<int32_t, 64>{}, std::false_type{});
        }
        return qwen::check_cuda(lerr, attn_qsa, "qsa_sparse_per_query_gqa_tc_kernel");
    }

    std::vector<int32_t> h_cu_q(static_cast<size_t>(batch_size) + 1);
    rc = qwen::check_cuda(
        cudaMemcpyAsync(h_cu_q.data(), cu_seqlens_q, (static_cast<size_t>(batch_size) + 1) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream),
        attn_qsa, "copy cu_seqlens_q");
    if (rc) return rc;
    if ((rc = qwen::check_cuda(cudaStreamSynchronize(stream), attn_qsa, "sync cu_seqlens_q"))) return rc;

    int32_t max_q_len = 0;
    for (int32_t b = 0; b < batch_size; ++b) {
        max_q_len = std::max(max_q_len, h_cu_q[b + 1] - h_cu_q[b]);
    }
    const int32_t total_q = h_cu_q[batch_size];
    if (total_q <= 0 || max_q_len <= 0) return QWEN_CUDA_OK;

    if (tc_supported_dim && max_q_len <= 1 && get_arch_major(dev) >= 8) {
        return launch_fa4_prefill(false, 1);
    }

    const size_t smem = static_cast<size_t>(head_dim + 8) * sizeof(float);
    dim3 grid(total_q, q_heads);
    qwen::qsa::qsa_sparse_per_query_kernel<IsFp4Kv, IsFp8Kv, IsFp8K_Fp4V><<<grid, 256, smem, stream>>>(
        q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
        block_tables, max_blocks_per_seq, block_size,
        token_indices, num_selected_kv, sparse_stride,
        batch_size, q_heads, kv_heads, head_dim, scale, bypass_len);
    return qwen::check_launch(attn_qsa, "qsa_sparse_per_query_kernel");
}

template <bool IsFp4Kv, bool IsFp8Kv = false, bool IsFp8K_Fp4V = false>
int32_t qsa_split_kv_decode_impl(
    const uint16_t* q, const void* k, const void* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    static_assert((IsFp4Kv ? 1 : 0) + (IsFp8Kv ? 1 : 0) + (IsFp8K_Fp4V ? 1 : 0) <= 1,
                  "KV storage modes are mutually exclusive");
    if (!q || !k || !v || !out || !context_lens) {
        return qwen::set_error(attn_qsa, "qwen_qsa_split_kv_decode pointers must be non-null");
    }
    if ((IsFp8Kv || IsFp8K_Fp4V) && !(head_dim == 64 || head_dim == 128 || head_dim == 256)) {
        return qwen::set_error(attn_qsa, "qwen_qsa_split_kv_decode_fp8 requires head_dim in {64, 128, 256}");
    }
    if (batch_size <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0 ||
        !(head_dim == 64 || head_dim == 128 || head_dim == 256) || !(scale > 0.0f)) {
        return qwen::set_error(attn_qsa, "qwen_qsa_split_kv_decode requires head_dim in {64, 128, 256}");
    }
    if (block_tables != nullptr && (max_blocks_per_seq <= 0 || block_size <= 0)) {
        return qwen::set_error(attn_qsa, "qwen_qsa_split_kv_decode invalid paged KV parameters");
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int arch_major = get_arch_major(dev);
    const int32_t sm_count = get_device_sm_count(dev);
    const bool enable_pdl = (arch_major >= 9) && qsa_pdl_enabled();
    const int32_t bypass_len = (dense_bypass_len > 0) ? dense_bypass_len : 2048;
    const float skip_log2_thresh = qsa_skip_softmax_log2_thresh();

    const int32_t num_splits = choose_split_kv_count(
        4096, batch_size, kv_heads, sm_count, IsFp4Kv || IsFp8Kv || IsFp8K_Fp4V);
    const size_t part_out_bytes = align_up_256(
        static_cast<size_t>(batch_size) * num_splits * q_heads * head_dim * sizeof(float));
    const size_t part_lse_bytes = align_up_256(
        static_cast<size_t>(batch_size) * num_splits * q_heads * sizeof(float));
    const size_t req_bytes = part_out_bytes + part_lse_bytes;

    void* ws = workspace;
    int rc = QWEN_CUDA_OK;
    if (!ws) {
        if ((rc = qwen::check_cuda(acquire_qsa_workspace(dev, req_bytes, &ws), attn_qsa, "acquire split-kv ws"))) {
            return rc;
        }
    } else if (workspace_bytes < req_bytes) {
        return qwen::set_error(attn_qsa, "split-kv workspace_bytes smaller than required");
    }

    auto* partial_out = static_cast<float*>(ws);
    auto* partial_lse = reinterpret_cast<float*>(static_cast<uint8_t*>(ws) + part_out_bytes);

    const dim3 split_grid(num_splits, kv_heads, batch_size);
    const int32_t gqa_ratio = q_heads / kv_heads;
    cudaError_t lerr = cudaSuccess;
    // FP8 and mixed FP8-K/FP4-V bypass the qsa_opt TC kernel (FP4/BF16 only)
    // and use the warp-per-Q-head split-KV decode kernel below.
    if constexpr (IsFp8Kv || IsFp8K_Fp4V) {
        if (qsa_decode_fp8_tc_enabled() && head_dim == 256 && gqa_ratio == 8 && arch_major >= 9) {
            qwen::qsa_qd::qsa_split_kv_decode_fp8_tc_kernel<256, IsFp8K_Fp4V><<<split_grid, dim3(128), 0, stream>>>(
                q, static_cast<const uint8_t*>(k), static_cast<const uint8_t*>(v),
                context_lens, block_tables, max_blocks_per_seq, block_size,
                token_indices, num_selected_kv, sparse_stride,
                partial_out, partial_lse, num_splits, q_heads, kv_heads, scale, bypass_len);
            lerr = cudaGetLastError();
            if ((rc = qwen::check_cuda(lerr, attn_qsa, "qsa_split_kv_decode_fp8_tc_kernel"))) return rc;
            const bool fast_red = ((head_dim & 63) == 0 && num_splits <= kSplitKvMaxSplits);
            const int32_t d_chunks = fast_red ? (head_dim / 64) : 0;
            const dim3 red_grid(static_cast<unsigned int>(q_heads * (fast_red ? d_chunks : 1)),
                                static_cast<unsigned int>(batch_size));
            lerr = launch_qsa_pdl_aware(
                qwen::qsa::qsa_split_kv_reduce_kernel, red_grid, dim3(256), 0, stream, enable_pdl,
                partial_out, partial_lse, gate, out, num_splits, q_heads, head_dim, d_chunks);
            return qwen::check_cuda(lerr, attn_qsa, "qsa_split_kv_reduce_kernel(fp8_tc)");
        }
    }
    if (!IsFp8Kv && !IsFp8K_Fp4V && gqa_ratio <= 16 && arch_major >= 8) {
        const bool gqa_le8 = (gqa_ratio <= 8);
        auto launch_split_tc = [&](auto dim_tag, auto gqa_tag) {
            constexpr int32_t kD = decltype(dim_tag)::value;
            constexpr bool kGqaLe8 = decltype(gqa_tag)::value;
            const dim3 split_block(static_cast<unsigned int>(qwen::qsa_opt::split_kv_tc_threads<kD, IsFp4Kv>()));
            return launch_qsa_pdl_aware(
                qwen::qsa_opt::qsa_split_kv_decode_tc_kernel<kD, IsFp4Kv, kGqaLe8>,
                split_grid, split_block, 0, stream, enable_pdl,
                q, k, v, context_lens, block_tables, max_blocks_per_seq, block_size,
                token_indices, num_selected_kv, sparse_stride,
                partial_out, partial_lse, num_splits, q_heads, kv_heads, scale, bypass_len, skip_log2_thresh);
        };
        if (head_dim == 256) {
            lerr = gqa_le8
                ? launch_split_tc(std::integral_constant<int32_t, 256>{}, std::true_type{})
                : launch_split_tc(std::integral_constant<int32_t, 256>{}, std::false_type{});
        } else if (head_dim == 128) {
            lerr = gqa_le8
                ? launch_split_tc(std::integral_constant<int32_t, 128>{}, std::true_type{})
                : launch_split_tc(std::integral_constant<int32_t, 128>{}, std::false_type{});
        } else {
            lerr = gqa_le8
                ? launch_split_tc(std::integral_constant<int32_t, 64>{}, std::true_type{})
                : launch_split_tc(std::integral_constant<int32_t, 64>{}, std::false_type{});
        }
    } else {
        const dim3 split_block(256);
        if (head_dim == 256) {
            lerr = launch_qsa_pdl_aware(
                qwen::qsa::qsa_split_kv_decode_kernel<256, IsFp4Kv, IsFp8Kv, IsFp8K_Fp4V>,
                split_grid, split_block, 0, stream, enable_pdl,
                q, k, v, context_lens, block_tables, max_blocks_per_seq, block_size,
                token_indices, num_selected_kv, sparse_stride,
                partial_out, partial_lse, num_splits, q_heads, kv_heads, scale, bypass_len, skip_log2_thresh);
        } else if (head_dim == 128) {
            lerr = launch_qsa_pdl_aware(
                qwen::qsa::qsa_split_kv_decode_kernel<128, IsFp4Kv, IsFp8Kv, IsFp8K_Fp4V>,
                split_grid, split_block, 0, stream, enable_pdl,
                q, k, v, context_lens, block_tables, max_blocks_per_seq, block_size,
                token_indices, num_selected_kv, sparse_stride,
                partial_out, partial_lse, num_splits, q_heads, kv_heads, scale, bypass_len, skip_log2_thresh);
        } else {
            lerr = launch_qsa_pdl_aware(
                qwen::qsa::qsa_split_kv_decode_kernel<64, IsFp4Kv, IsFp8Kv, IsFp8K_Fp4V>,
                split_grid, split_block, 0, stream, enable_pdl,
                q, k, v, context_lens, block_tables, max_blocks_per_seq, block_size,
                token_indices, num_selected_kv, sparse_stride,
                partial_out, partial_lse, num_splits, q_heads, kv_heads, scale, bypass_len, skip_log2_thresh);
        }
    }
    if ((rc = qwen::check_cuda(lerr, attn_qsa, "qsa_split_kv_decode_kernel"))) return rc;

    const bool fast_red = ((head_dim & 63) == 0 && num_splits <= kSplitKvMaxSplits);
    const int32_t d_chunks = fast_red ? (head_dim / 64) : 0;
    const dim3 red_grid(static_cast<unsigned int>(q_heads * (fast_red ? d_chunks : 1)),
                        static_cast<unsigned int>(batch_size));
    lerr = launch_qsa_pdl_aware(
        qwen::qsa::qsa_split_kv_reduce_kernel, red_grid, dim3(256), 0, stream, enable_pdl,
        partial_out, partial_lse, gate, out, num_splits, q_heads, head_dim, d_chunks);
    return qwen::check_cuda(lerr, attn_qsa, "qsa_split_kv_reduce_kernel");
}

} // namespace

extern "C" int32_t qwen_qsa_prep_kv_store(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint16_t* k_cache, uint16_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream) {
    return qsa_prep_kv_store_impl<false>(
        qg_proj, k_proj, v_proj, qk_idx_proj, q_norm_w, k_norm_w, q_idx_norm_w, k_idx_norm_w,
        cos, sin, slot_mapping, cu_seqlens, state_indices, q_out, gate_out, k_cache, v_cache,
        q_idx_out, tail_state, tail_len, idx_k_cache, idx_k_slots, output_counts,
        sequences, tokens, q_heads, kv_heads, head_dim, idx_heads, idx_head_dim,
        rotary_dim, rope_stride, compress_ratio, max_groups, group_base, epsilon, stream);
}

extern "C" int32_t qwen_qsa_prep_kv_store_int8idx(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint16_t* k_cache, uint16_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream) {
    return qsa_prep_kv_store_impl<false, false, true>(qg_proj, k_proj, v_proj, qk_idx_proj, q_norm_w, k_norm_w, q_idx_norm_w, k_idx_norm_w, cos, sin, slot_mapping, cu_seqlens, state_indices, q_out, gate_out, k_cache, v_cache, q_idx_out, tail_state, tail_len, idx_k_cache, idx_k_slots, output_counts, sequences, tokens, q_heads, kv_heads, head_dim, idx_heads, idx_head_dim, rotary_dim, rope_stride, compress_ratio, max_groups, group_base, epsilon, stream);
}

extern "C" int32_t qwen_qsa_prep_kv_store_fp4(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream) {
    return qsa_prep_kv_store_impl<true>(
        qg_proj, k_proj, v_proj, qk_idx_proj, q_norm_w, k_norm_w, q_idx_norm_w, k_idx_norm_w,
        cos, sin, slot_mapping, cu_seqlens, state_indices, q_out, gate_out, k_cache, v_cache,
        q_idx_out, tail_state, tail_len, idx_k_cache, idx_k_slots, output_counts,
        sequences, tokens, q_heads, kv_heads, head_dim, idx_heads, idx_head_dim,
        rotary_dim, rope_stride, compress_ratio, max_groups, group_base, epsilon, stream);
}

template <bool IsInt8Idx>
static int32_t qwen_qsa_indexer_topk_batched_impl(
    const uint16_t* q_idx, const uint16_t* k_comp,
    const int32_t* k_comp_seq_offsets, const int32_t* context_lens,
    float* scores_scratch, int32_t* selected_groups, int32_t* token_indices,
    int32_t* num_selected_tokens,
    int32_t sequences, int32_t idx_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t top_groups, int32_t sparse_stride,
    int32_t dense_bypass_len, cudaStream_t stream) {
    if (!q_idx || !k_comp || !context_lens || !scores_scratch || !token_indices || !num_selected_tokens) {
        return qwen::set_error(attn_qsa, "qwen_qsa_indexer_topk_batched pointers must be non-null");
    }
    if (sequences <= 0 || idx_heads <= 0 || idx_heads > 32 || idx_head_dim <= 0 ||
        compress_ratio < 2 || top_groups <= 0 || top_groups > 512 || sparse_stride < top_groups * compress_ratio) {
        return qwen::set_error(attn_qsa, "qwen_qsa_indexer_topk_batched invalid parameters");
    }
    const int32_t bypass_len = (dense_bypass_len > 0) ? dense_bypass_len : 2048;
    const int32_t max_groups_per_seq = std::max(1, (sparse_stride * 4) / compress_ratio);
    // Launch score grid sized to max_groups_per_seq? Wait: callers allocate scores_scratch;
    // compute max groups conservatively from sparse_stride (or pass k_comp_seq_offsets).
    // Even safer: use max_groups_per_seq = (sparse_stride + compress_ratio - 1) / compress_ratio if
    // sparse_stride covers full context, OR launch enough blocks if context_lens can be larger.
    // Since scores_scratch is caller-sized [sequences, max_groups], use max_groups = max(512, sparse_stride).
    const int32_t score_stride = std::max(512, sparse_stride);
    dim3 score_grid(score_stride, sequences);
    qwen::qsa::indexer_score_batched_kernel<IsInt8Idx><<<score_grid, 256, 0, stream>>>(
        q_idx, k_comp, k_comp_seq_offsets, context_lens, scores_scratch,
        score_stride, idx_heads, idx_head_dim, compress_ratio, top_groups, bypass_len);
    if (int rc = qwen::check_launch(attn_qsa, "indexer_score_batched_kernel")) return rc;

    if (qsa_select_1pass_enabled()) {
        qwen::qsa::indexer_select_batched_1pass_kernel<<<sequences, 256, 0, stream>>>(
            scores_scratch, context_lens, selected_groups, token_indices, num_selected_tokens,
            score_stride, compress_ratio, top_groups, sparse_stride, bypass_len);
        return qwen::check_launch(attn_qsa, "indexer_select_batched_1pass_kernel");
    }
    if (qsa_select_12bit_enabled()) {
        qwen::qsa::indexer_select_batched_kernel<true><<<sequences, 256, 0, stream>>>(
            scores_scratch, context_lens, selected_groups, token_indices, num_selected_tokens,
            score_stride, compress_ratio, top_groups, sparse_stride, bypass_len);
    } else {
        qwen::qsa::indexer_select_batched_kernel<false><<<sequences, 256, 0, stream>>>(
            scores_scratch, context_lens, selected_groups, token_indices, num_selected_tokens,
            score_stride, compress_ratio, top_groups, sparse_stride, bypass_len);
    }
    return qwen::check_launch(attn_qsa, "indexer_select_batched_kernel");
}

extern "C" int32_t qwen_qsa_indexer_topk_batched(
    const uint16_t* q_idx, const uint16_t* k_comp,
    const int32_t* k_comp_seq_offsets, const int32_t* context_lens,
    float* scores_scratch, int32_t* selected_groups, int32_t* token_indices,
    int32_t* num_selected_tokens,
    int32_t sequences, int32_t idx_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t top_groups, int32_t sparse_stride,
    int32_t dense_bypass_len, cudaStream_t stream) {
    return qwen_qsa_indexer_topk_batched_impl<false>(q_idx, k_comp, k_comp_seq_offsets, context_lens, scores_scratch, selected_groups, token_indices, num_selected_tokens, sequences, idx_heads, idx_head_dim, compress_ratio, top_groups, sparse_stride, dense_bypass_len, stream);
}

extern "C" int32_t qwen_qsa_indexer_topk_batched_int8idx(
    const uint16_t* q_idx, const uint16_t* k_comp,
    const int32_t* k_comp_seq_offsets, const int32_t* context_lens,
    float* scores_scratch, int32_t* selected_groups, int32_t* token_indices,
    int32_t* num_selected_tokens,
    int32_t sequences, int32_t idx_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t top_groups, int32_t sparse_stride,
    int32_t dense_bypass_len, cudaStream_t stream) {
    return qwen_qsa_indexer_topk_batched_impl<true>(q_idx, k_comp, k_comp_seq_offsets, context_lens, scores_scratch, selected_groups, token_indices, num_selected_tokens, sequences, idx_heads, idx_head_dim, compress_ratio, top_groups, sparse_stride, dense_bypass_len, stream);
}

template <bool IsInt8Idx>
static int32_t qwen_qsa_indexer_topk_paged_impl(
    const uint16_t* q_idx, const uint16_t* k_comp,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t idx_rows_per_block,
    const int32_t* req_indices, const int32_t* context_lens,
    float* scores_scratch, int32_t* selected_groups, int32_t* token_indices,
    int32_t* num_selected_tokens,
    int32_t num_queries, int32_t idx_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t top_groups, int32_t sparse_stride,
    int32_t score_stride, int32_t dense_bypass_len, cudaStream_t stream) {
    if (!q_idx || !k_comp || !block_tables || !context_lens || !scores_scratch || !token_indices || !num_selected_tokens) {
        return qwen::set_error(attn_qsa, "qwen_qsa_indexer_topk_paged pointers must be non-null");
    }
    if (num_queries <= 0 || idx_heads <= 0 || idx_heads > 32 || idx_head_dim <= 0 ||
        max_blocks_per_seq <= 0 || idx_rows_per_block <= 0 ||
        compress_ratio < 2 || top_groups <= 0 || top_groups > 512 ||
        sparse_stride < top_groups * compress_ratio || score_stride < 512) {
        return qwen::set_error(attn_qsa, "qwen_qsa_indexer_topk_paged invalid parameters");
    }
    const int32_t bypass_len = (dense_bypass_len > 0) ? dense_bypass_len : 2048;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const bool enable_pdl = (get_arch_major(dev) >= 9) && qsa_pdl_enabled();

    // Only dispatch the Tensor-Core 64x64 tiled kernel for large prefill (num_queries > 256)
    // where tiles share the same request & k_comp tiles. Multi-request decode and small
    // multi-token verify (B=1..64, K+1=3 -> num_queries <= 256) have mixed requests per 64-query
    // tile and would otherwise hit the unvectorized !same_req scalar fallback.
    // QP2: Epilogue-fused in-score strip partial top-k (Delta-NLL = 0.0, zero scores_scratch DRAM traffic!)
    cudaStreamCaptureStatus qp_cap = cudaStreamCaptureStatusNone;
    const bool qp_not_capturing = (cudaStreamIsCapturing(stream, &qp_cap) == cudaSuccess &&
                                   qp_cap == cudaStreamCaptureStatusNone);
    if (qp_not_capturing && qsa_score_fused_strip_enabled() && idx_heads == 4 && idx_head_dim == 128 &&
        top_groups > 0 && top_groups <= 512 && score_stride > qwen::qsa_qp::kFusedStripWidth) {
        const int32_t num_strips = (score_stride + qwen::qsa_qp::kFusedStripWidth - 1) / qwen::qsa_qp::kFusedStripWidth;
        const size_t cand_bytes = static_cast<size_t>(num_queries) * static_cast<size_t>(num_strips) *
                                  static_cast<size_t>(top_groups) * sizeof(qwen::qsa::StripCand);
        if (cand_bytes <= (256ull * 1024ull * 1024ull)) {
            if (auto* cbuf = acquire_strip_cand_buf(dev, cand_bytes)) {
                const dim3 sgrid(static_cast<unsigned int>(num_queries), static_cast<unsigned int>(num_strips));
                qwen::qsa_qp::indexer_score_fused_strip_topk_kernel<IsInt8Idx><<<sgrid, 256, 0, stream>>>(
                    q_idx, reinterpret_cast<const uint8_t*>(k_comp),
                    block_tables, max_blocks_per_seq, idx_rows_per_block,
                    req_indices, context_lens, cbuf, num_queries, num_strips,
                    compress_ratio, top_groups, bypass_len, qsa_score_evict_first_enabled());
                if (int rc = qwen::check_launch(attn_qsa, "indexer_score_fused_strip_topk_kernel")) return rc;
                qwen::qsa::indexer_strip_topk_merge_kernel<<<static_cast<unsigned int>(num_queries), 256, 0, stream>>>(
                    cbuf, context_lens, selected_groups, token_indices, num_selected_tokens,
                    compress_ratio, top_groups, sparse_stride, bypass_len, num_strips);
                return qwen::check_launch(attn_qsa, "indexer_strip_topk_merge_kernel(fused)");
            }
        }
    }
    if (req_indices != nullptr && num_queries > 256 && idx_head_dim <= 256 && get_arch_major(dev) >= 8) {
        bool launched_opt = false;
        if (qsa_score_opt_enabled() && idx_heads == 4 && idx_head_dim == 128) {
            const int32_t sm_count = get_device_sm_count(dev);
            if (qsa_score_smem48_enabled()) {
                const int32_t num_q_tiles = (num_queries + 31) / 32;
                const int32_t total_k_tiles = (score_stride + 31) / 32;
                const int32_t min_ctas = std::max<int32_t>(512, sm_count * 4);
                const int32_t min_k_strips = std::max<int32_t>(1, (min_ctas + num_q_tiles - 1) / num_q_tiles);
                const int32_t k_strip_tiles = std::max<int32_t>(1, std::min<int32_t>(64, total_k_tiles / min_k_strips));
                const int32_t num_k_strips = (total_k_tiles + k_strip_tiles - 1) / k_strip_tiles;
                const dim3 s48_grid(static_cast<unsigned int>(num_q_tiles), static_cast<unsigned int>(num_k_strips));
                constexpr size_t s48_smem = qwen::qsa::qsa_indexer_score_opt_s48_smem_bytes();
                if (qwen::qsa_ptx::ensure_smem_attribute(
                        reinterpret_cast<const void*>(qwen::qsa::indexer_score_paged_tiled_opt_s48_kernel<IsInt8Idx>), s48_smem) == cudaSuccess) {
                    qwen::qsa::indexer_score_paged_tiled_opt_s48_kernel<IsInt8Idx><<<s48_grid, 128, s48_smem, stream>>>(
                        q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
                        req_indices, context_lens, scores_scratch, num_queries, score_stride,
                        compress_ratio, top_groups, bypass_len, k_strip_tiles);
                    if (int rc = qwen::check_launch(attn_qsa, "indexer_score_paged_tiled_opt_s48_kernel")) return rc;
                    launched_opt = true;
                }
            }
            const int32_t num_q_tiles = (num_queries + 63) / 64;
            const int32_t total_k_tiles = (score_stride + 63) / 64;
            const int32_t min_ctas = std::max<int32_t>(512, sm_count * 4);
            const int32_t min_k_strips = std::max<int32_t>(1, (min_ctas + num_q_tiles - 1) / num_q_tiles);
            const int32_t k_strip_tiles = std::max<int32_t>(1, std::min<int32_t>(32, total_k_tiles / min_k_strips));
            const int32_t num_k_strips = (total_k_tiles + k_strip_tiles - 1) / k_strip_tiles;
            const dim3 opt_grid(static_cast<unsigned int>(num_q_tiles), static_cast<unsigned int>(num_k_strips));
            if constexpr (IsInt8Idx) {
                const bool aligned16 = ((reinterpret_cast<uintptr_t>(k_comp) & 15u) == 0u);
                if (!launched_opt && qp_not_capturing && qsa_score_int8_tc_enabled() && aligned16 && get_arch_major(dev) >= 8) {
                    struct Qp3Buf { int8_t* qi8 = nullptr; float* qsc = nullptr; int32_t cap = 0; };
                    static std::mutex qp3_mu;
                    static std::array<Qp3Buf, 16> qp3_bufs{};
                    const int slot = (dev >= 0 && dev < 16) ? dev : 0;
                    int8_t* d_qi8 = nullptr;
                    float* d_qsc = nullptr;
                    {
                        std::lock_guard<std::mutex> lk(qp3_mu);
                        Qp3Buf& b = qp3_bufs[slot];
                        if (b.cap < num_queries) {
                            if (b.qi8) cudaFree(b.qi8);
                            if (b.qsc) cudaFree(b.qsc);
                            b.qi8 = nullptr; b.qsc = nullptr; b.cap = 0;
                            if (cudaMalloc(&b.qi8, static_cast<size_t>(num_queries) * 4 * 128) == cudaSuccess &&
                                cudaMalloc(&b.qsc, static_cast<size_t>(num_queries) * 4 * sizeof(float)) == cudaSuccess) {
                                b.cap = num_queries;
                            }
                        }
                        d_qi8 = b.qi8;
                        d_qsc = b.qsc;
                    }
                    if (!d_qi8 || !d_qsc) { /* fall through to async BF16 score */ } else {
                    const int32_t q_blocks = (num_queries * 4 + 7) / 8;
                    qwen::qsa_qp::qsa_quant_q_idx_int8_kernel<<<q_blocks, 256, 0, stream>>>(q_idx, d_qi8, d_qsc, num_queries);
                    const int32_t tot_k32 = (score_stride + 31) / 32;
                    const int32_t min_c = std::max<int32_t>(512, sm_count * 4);
                    const int32_t min_s = std::max<int32_t>(1, (min_c + num_q_tiles - 1) / num_q_tiles);
                    const int32_t kst32 = std::max<int32_t>(1, std::min<int32_t>(64, tot_k32 / min_s));
                    const int32_t ns32 = (tot_k32 + kst32 - 1) / kst32;
                    const dim3 g32(static_cast<unsigned int>(num_q_tiles), static_cast<unsigned int>(ns32));
                    qwen::qsa_qp::indexer_score_paged_int8_m16n8k32_kernel<<<g32, 128, 0, stream>>>(
                        d_qi8, d_qsc, reinterpret_cast<const uint8_t*>(k_comp),
                        block_tables, max_blocks_per_seq, idx_rows_per_block,
                        req_indices, context_lens, scores_scratch, num_queries, score_stride,
                        compress_ratio, top_groups, bypass_len, kst32);
                    if (int rc = qwen::check_launch(attn_qsa, "indexer_score_paged_int8_m16n8k32_kernel")) return rc;
                    launched_opt = true;
                    }
                }
                if (!launched_opt && qsa_score_async_k_enabled() && aligned16) {
                    constexpr size_t async_smem = qwen::qsa::qsa_indexer_score_opt_int8_async_smem_bytes();
                    if (qwen::qsa_ptx::ensure_smem_attribute(
                            reinterpret_cast<const void*>(qwen::qsa::indexer_score_paged_tiled_opt_int8_async_kernel), async_smem) == cudaSuccess) {
                        qwen::qsa::indexer_score_paged_tiled_opt_int8_async_kernel<<<opt_grid, 256, async_smem, stream>>>(
                            q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
                            req_indices, context_lens, scores_scratch, num_queries, score_stride,
                            compress_ratio, top_groups, bypass_len, k_strip_tiles);
                        if (int rc = qwen::check_launch(attn_qsa, "indexer_score_paged_tiled_opt_int8_async_kernel")) return rc;
                        launched_opt = true;
                    }
                }
            }
            if (!launched_opt) {
                constexpr size_t opt_smem = qwen::qsa::qsa_indexer_score_opt_smem_bytes();
                if (qwen::qsa_ptx::ensure_smem_attribute(
                        reinterpret_cast<const void*>(qwen::qsa::indexer_score_paged_tiled_opt_kernel<IsInt8Idx>), opt_smem) == cudaSuccess) {
                    qwen::qsa::indexer_score_paged_tiled_opt_kernel<IsInt8Idx><<<opt_grid, 256, opt_smem, stream>>>(
                        q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
                        req_indices, context_lens, scores_scratch, num_queries, score_stride,
                        compress_ratio, top_groups, bypass_len, k_strip_tiles);
                    if (int rc = qwen::check_launch(attn_qsa, "indexer_score_paged_tiled_opt_kernel")) return rc;
                    launched_opt = true;
                }
            }
        }
        if (!launched_opt) {
            const dim3 tiled_grid(
                static_cast<unsigned int>((score_stride + ((idx_head_dim <= 128) ? 127 : 63)) / ((idx_head_dim <= 128) ? 128 : 64)),
                static_cast<unsigned int>((num_queries + 31) / 32));
            if (idx_head_dim <= 64) {
                qwen::qsa_ptx::ensure_smem_attribute(
                    reinterpret_cast<const void*>(qwen::qsa::indexer_score_paged_tiled_kernel<64, IsInt8Idx>), (32 * 64 * sizeof(uint16_t) + 256 + 128 * 64 * sizeof(uint16_t)));
                qwen::qsa::indexer_score_paged_tiled_kernel<64, IsInt8Idx><<<tiled_grid, 128, (128 * 64 * sizeof(uint16_t)), stream>>>(
                    q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
                    req_indices, context_lens, scores_scratch, num_queries, score_stride,
                    idx_heads, idx_head_dim, compress_ratio, top_groups, bypass_len);
            } else if (idx_head_dim <= 128) {
                qwen::qsa_ptx::ensure_smem_attribute(
                    reinterpret_cast<const void*>(qwen::qsa::indexer_score_paged_tiled_kernel<128, IsInt8Idx>), (32 * 128 * sizeof(uint16_t) + 256 + 128 * 128 * sizeof(uint16_t)));
                qwen::qsa::indexer_score_paged_tiled_kernel<128, IsInt8Idx><<<tiled_grid, 128, (128 * 128 * sizeof(uint16_t)), stream>>>(
                    q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
                    req_indices, context_lens, scores_scratch, num_queries, score_stride,
                    idx_heads, idx_head_dim, compress_ratio, top_groups, bypass_len);
            } else if (idx_head_dim <= 192) {
                qwen::qsa_ptx::ensure_smem_attribute(
                    reinterpret_cast<const void*>(qwen::qsa::indexer_score_paged_tiled_kernel<192, IsInt8Idx>), (32 * 192 * sizeof(uint16_t) + 256 + 64 * 192 * sizeof(uint16_t)));
                qwen::qsa::indexer_score_paged_tiled_kernel<192, IsInt8Idx><<<tiled_grid, 128, (64 * 192 * sizeof(uint16_t)), stream>>>(
                    q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
                    req_indices, context_lens, scores_scratch, num_queries, score_stride,
                    idx_heads, idx_head_dim, compress_ratio, top_groups, bypass_len);
            } else {
                qwen::qsa_ptx::ensure_smem_attribute(
                    reinterpret_cast<const void*>(qwen::qsa::indexer_score_paged_tiled_kernel<256, IsInt8Idx>), (32 * 256 * sizeof(uint16_t) + 256 + 64 * 256 * sizeof(uint16_t)));
                qwen::qsa::indexer_score_paged_tiled_kernel<256, IsInt8Idx><<<tiled_grid, 128, (64 * 256 * sizeof(uint16_t)), stream>>>(
                    q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
                    req_indices, context_lens, scores_scratch, num_queries, score_stride,
                    idx_heads, idx_head_dim, compress_ratio, top_groups, bypass_len);
            }
            if (int rc = qwen::check_launch(attn_qsa, "indexer_score_paged_tiled_kernel")) return rc;
        }
    } else if (idx_head_dim <= 256) {
        const bool fast_4h_128d =
            (idx_heads == 4 && idx_head_dim == 128 &&
             (((reinterpret_cast<uintptr_t>(q_idx) | reinterpret_cast<uintptr_t>(k_comp)) & 15u) == 0u));
        const bool use_grouped3 = fast_4h_128d && (req_indices != nullptr) && (num_queries >= 3);
        const int32_t grid_y = use_grouped3
            ? std::min((num_queries + 2) / 3, 65535)
            : std::min(num_queries, 65535);
        const int32_t groups_per_cta = fast_4h_128d ? 8 : 4;
        const int32_t max_tiles = (score_stride + groups_per_cta - 1) / groups_per_cta;
        const int32_t cap_x = (grid_y == 1)
            ? 512
            : std::max<int32_t>(32, std::min<int32_t>(256, 1536 / grid_y));
        const int32_t grid_x = std::max<int32_t>(1, std::min<int32_t>(max_tiles, cap_x));
        const dim3 score_grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
        cudaError_t lerr = cudaSuccess;
        if (IsInt8Idx && idx_heads == 4 && idx_head_dim == 128 && qsa_score_evict_first_enabled()) {
            const int32_t gx = std::max(1, std::min(128, (score_stride + 127) / 128));
            const dim3 ef_grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(num_queries));
            qwen::qsa_qd::indexer_score_paged_verify_evict_first_kernel<<<ef_grid, 128, 0, stream>>>(
                q_idx, reinterpret_cast<const uint8_t*>(k_comp),
                block_tables, max_blocks_per_seq, idx_rows_per_block,
                req_indices, context_lens, scores_scratch, num_queries, score_stride,
                compress_ratio, top_groups, bypass_len);
            lerr = cudaGetLastError();
        } else if (use_grouped3) {
            lerr = launch_qsa_pdl_aware(
                qwen::qsa::indexer_score_paged_warp_grouped3_kernel<IsInt8Idx>, score_grid, dim3(128), 0, stream, enable_pdl,
                q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
                req_indices, context_lens, scores_scratch, num_queries, score_stride,
                compress_ratio, top_groups, bypass_len);
        } else if (fast_4h_128d) {
            lerr = launch_qsa_pdl_aware(
                qwen::qsa::indexer_score_paged_warp_kernel<true, IsInt8Idx>, score_grid, dim3(128), 0, stream, enable_pdl,
                q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
                req_indices, context_lens, scores_scratch, num_queries, score_stride,
                idx_heads, idx_head_dim, compress_ratio, top_groups, bypass_len);
        } else {
            lerr = launch_qsa_pdl_aware(
                qwen::qsa::indexer_score_paged_warp_kernel<false, IsInt8Idx>, score_grid, dim3(128), 0, stream, enable_pdl,
                q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
                req_indices, context_lens, scores_scratch, num_queries, score_stride,
                idx_heads, idx_head_dim, compress_ratio, top_groups, bypass_len);
        }
        if (int rc = qwen::check_cuda(lerr, attn_qsa, "indexer_score_paged_warp_kernel")) return rc;
    } else {
        const int32_t grid_y = std::min(num_queries, 65535);
        dim3 score_grid(static_cast<unsigned int>(score_stride), static_cast<unsigned int>(grid_y));
        qwen::qsa::indexer_score_paged_kernel<IsInt8Idx><<<score_grid, 256, 0, stream>>>(
            q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block,
            req_indices, context_lens, scores_scratch, num_queries, score_stride,
            idx_heads, idx_head_dim, compress_ratio, top_groups, bypass_len);
        if (int rc = qwen::check_launch(attn_qsa, "indexer_score_paged_kernel")) return rc;
    }

    qwen::qsa::MultiCtaWorkspacePtrs mc_ws{};
    // QD2: Opt-in single-launch cooperative radix top-k (55 -> 11 launches/step)
    if (qp_not_capturing && qsa_select_coop_enabled() && num_queries <= qwen::qsa::kMultiCtaMaxQueries &&
        score_stride > qsa_mc_direct_limit() && top_groups > 0 && top_groups <= 512) {
        struct Qd2Buf { uint32_t *hist = nullptr, *ctr = nullptr, *sense = nullptr, *thr = nullptr, *pfx = nullptr, *rem = nullptr; int32_t qcap = 0; };
        static std::mutex qd2_mu;
        static std::array<Qd2Buf, 16> qd2_bufs{};
        const int slot = (dev >= 0 && dev < 16) ? dev : 0;
        Qd2Buf b{};
        {
            std::lock_guard<std::mutex> lk(qd2_mu);
            Qd2Buf& st = qd2_bufs[slot];
            if (st.qcap < num_queries) {
                if (st.hist) cudaFree(st.hist); if (st.ctr) cudaFree(st.ctr); if (st.sense) cudaFree(st.sense);
                if (st.thr) cudaFree(st.thr); if (st.pfx) cudaFree(st.pfx); if (st.rem) cudaFree(st.rem);
                st = {};
                if (cudaMalloc(&st.hist, static_cast<size_t>(num_queries) * 256 * sizeof(uint32_t)) == cudaSuccess &&
                    cudaMalloc(&st.ctr, sizeof(uint32_t)) == cudaSuccess &&
                    cudaMalloc(&st.sense, sizeof(uint32_t)) == cudaSuccess &&
                    cudaMalloc(&st.thr, static_cast<size_t>(num_queries) * sizeof(uint32_t)) == cudaSuccess &&
                    cudaMalloc(&st.pfx, static_cast<size_t>(num_queries) * sizeof(uint32_t)) == cudaSuccess &&
                    cudaMalloc(&st.rem, static_cast<size_t>(num_queries) * sizeof(uint32_t)) == cudaSuccess) {
                    cudaMemset(st.ctr, 0, sizeof(uint32_t));
                    cudaMemset(st.sense, 0, sizeof(uint32_t));
                    st.qcap = num_queries;
                }
            }
            b = st;
        }
        if (b.qcap >= num_queries) {
            const int32_t sm_c = get_device_sm_count(dev);
            const int32_t splits_per_q = std::max(1, std::min(16, sm_c / std::max(1, num_queries)));
            const dim3 cgrid(static_cast<unsigned int>(splits_per_q), static_cast<unsigned int>(num_queries));
            const dim3 cblk(256);
            int32_t bypass_arg = bypass_len;
            int32_t splits_arg = splits_per_q;
            void* args[] = {
                &scores_scratch, &context_lens, &b.hist, &b.ctr, &b.sense,
                &b.thr, &b.pfx, &b.rem, &selected_groups, &token_indices, &num_selected_tokens,
                &num_queries, &score_stride, &compress_ratio, &top_groups, &sparse_stride,
                &bypass_arg, &splits_arg
            };
            cudaError_t cerr = cudaLaunchCooperativeKernel(
                reinterpret_cast<void*>(qwen::qsa_qd::indexer_select_coop_single_launch_kernel),
                cgrid, cblk, args, 0, stream);
            if (cerr == cudaSuccess) return QWEN_CUDA_OK;
        }
    }
    if (num_queries <= qwen::qsa::kMultiCtaMaxQueries &&
        score_stride > qsa_mc_direct_limit() &&
        acquire_multi_cta_select_workspace(dev, stream, true, &mc_ws)) {
        const int32_t num_splits = choose_multi_cta_splits(num_queries, score_stride);
        const dim3 split_grid(static_cast<unsigned int>(num_splits), static_cast<unsigned int>(num_queries));
        const dim3 final_grid(static_cast<unsigned int>(num_queries));
        const dim3 block(256);

        cudaError_t lerr = launch_qsa_pdl_aware(
            qwen::qsa::indexer_select_mc_hist0_kernel, split_grid, block, 0, stream, enable_pdl,
            scores_scratch, context_lens, mc_ws, score_stride, compress_ratio, top_groups, bypass_len);
        if (int rc = qwen::check_cuda(lerr, attn_qsa, "indexer_select_mc_hist0_kernel")) return rc;

        lerr = launch_qsa_pdl_aware(
            qwen::qsa::indexer_select_mc_hist_refine_kernel<1>, split_grid, block, 0, stream, enable_pdl,
            scores_scratch, mc_ws, score_stride);
        if (int rc = qwen::check_cuda(lerr, attn_qsa, "indexer_select_mc_hist_refine_kernel<1>")) return rc;

        lerr = launch_qsa_pdl_aware(
            qwen::qsa::indexer_select_mc_hist_refine_kernel<2>, split_grid, block, 0, stream, enable_pdl,
            scores_scratch, mc_ws, score_stride);
        if (int rc = qwen::check_cuda(lerr, attn_qsa, "indexer_select_mc_hist_refine_kernel<2>")) return rc;

        lerr = launch_qsa_pdl_aware(
            qwen::qsa::indexer_select_mc_gather_kernel, split_grid, block, 0, stream, enable_pdl,
            scores_scratch, mc_ws, score_stride);
        if (int rc = qwen::check_cuda(lerr, attn_qsa, "indexer_select_mc_gather_kernel")) return rc;

        lerr = launch_qsa_pdl_aware(
            qwen::qsa::indexer_select_mc_final_kernel, final_grid, block, 0, stream, enable_pdl,
            scores_scratch, context_lens, mc_ws, selected_groups, token_indices, num_selected_tokens,
            score_stride, compress_ratio, top_groups, sparse_stride, num_splits);
        return qwen::check_cuda(lerr, attn_qsa, "indexer_select_mc_final_kernel");
    }

    const int32_t max_groups_est = score_stride;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool not_capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                                cap_status == cudaStreamCaptureStatusNone);
    if (not_capturing && qsa_select_strip_topk_enabled() &&
        top_groups > 0 && top_groups <= 2048 &&
        max_groups_est > qwen::qsa::kStripTopKSize) {
        const int32_t num_strips = (max_groups_est + qwen::qsa::kStripTopKSize - 1) / qwen::qsa::kStripTopKSize;
        const size_t cand_bytes = static_cast<size_t>(num_queries) * static_cast<size_t>(num_strips) *
                                  static_cast<size_t>(top_groups) * sizeof(qwen::qsa::StripCand);
        constexpr size_t kMaxStripCandBytes = 64ull * 1024ull * 1024ull;
        qwen::qsa::StripCand* cand_buf = (cand_bytes <= kMaxStripCandBytes)
            ? acquire_strip_cand_buf(dev, cand_bytes)
            : nullptr;
        if (cand_buf != nullptr) {
            const dim3 partial_grid(static_cast<unsigned int>(num_queries), static_cast<unsigned int>(num_strips));
            qwen::qsa::indexer_strip_topk_partial_kernel<<<partial_grid, 256, 0, stream>>>(
                scores_scratch, context_lens, cand_buf,
                score_stride, compress_ratio, top_groups, bypass_len, num_strips);
            if (int rc = qwen::check_launch(attn_qsa, "indexer_strip_topk_partial_kernel")) return rc;
            qwen::qsa::indexer_strip_topk_merge_kernel<<<num_queries, 256, 0, stream>>>(
                cand_buf, context_lens, selected_groups, token_indices, num_selected_tokens,
                compress_ratio, top_groups, sparse_stride, bypass_len, num_strips);
            return qwen::check_launch(attn_qsa, "indexer_strip_topk_merge_kernel");
        }
    }
    if (qsa_select_1pass_enabled()) {
        qwen::qsa::indexer_select_batched_1pass_kernel<<<num_queries, 256, 0, stream>>>(
            scores_scratch, context_lens, selected_groups, token_indices, num_selected_tokens,
            score_stride, compress_ratio, top_groups, sparse_stride, bypass_len);
        return qwen::check_launch(attn_qsa, "indexer_select_batched_1pass_kernel(paged)");
    }
    if (qsa_select_12bit_enabled()) {
        qwen::qsa::indexer_select_batched_kernel<true><<<num_queries, 256, 0, stream>>>(
            scores_scratch, context_lens, selected_groups, token_indices, num_selected_tokens,
            score_stride, compress_ratio, top_groups, sparse_stride, bypass_len);
    } else {
        qwen::qsa::indexer_select_batched_kernel<false><<<num_queries, 256, 0, stream>>>(
            scores_scratch, context_lens, selected_groups, token_indices, num_selected_tokens,
            score_stride, compress_ratio, top_groups, sparse_stride, bypass_len);
    }
    return qwen::check_launch(attn_qsa, "indexer_select_batched_kernel(paged)");
}

extern "C" int32_t qwen_qsa_indexer_topk_paged(
    const uint16_t* q_idx, const uint16_t* k_comp,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t idx_rows_per_block,
    const int32_t* req_indices, const int32_t* context_lens,
    float* scores_scratch, int32_t* selected_groups, int32_t* token_indices,
    int32_t* num_selected_tokens,
    int32_t num_queries, int32_t idx_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t top_groups, int32_t sparse_stride,
    int32_t score_stride, int32_t dense_bypass_len, cudaStream_t stream) {
    return qwen_qsa_indexer_topk_paged_impl<false>(q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block, req_indices, context_lens, scores_scratch, selected_groups, token_indices, num_selected_tokens, num_queries, idx_heads, idx_head_dim, compress_ratio, top_groups, sparse_stride, score_stride, dense_bypass_len, stream);
}

extern "C" int32_t qwen_qsa_indexer_topk_paged_int8idx(
    const uint16_t* q_idx, const uint16_t* k_comp,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t idx_rows_per_block,
    const int32_t* req_indices, const int32_t* context_lens,
    float* scores_scratch, int32_t* selected_groups, int32_t* token_indices,
    int32_t* num_selected_tokens,
    int32_t num_queries, int32_t idx_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t top_groups, int32_t sparse_stride,
    int32_t score_stride, int32_t dense_bypass_len, cudaStream_t stream) {
    return qwen_qsa_indexer_topk_paged_impl<true>(q_idx, k_comp, block_tables, max_blocks_per_seq, idx_rows_per_block, req_indices, context_lens, scores_scratch, selected_groups, token_indices, num_selected_tokens, num_queries, idx_heads, idx_head_dim, compress_ratio, top_groups, sparse_stride, score_stride, dense_bypass_len, stream);
}

extern "C" int32_t qwen_qsa_prefill_fa4(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_kv,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv,
    int32_t sparse_stride, int32_t sparse_per_query,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, float rescale_threshold_log2, int32_t dense_bypass_len,
    cudaStream_t stream) {
    return qsa_prefill_fa4_impl<false>(
        q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
        block_tables, max_blocks_per_seq, block_size,
        token_indices, num_selected_kv, sparse_stride, sparse_per_query,
        batch_size, q_heads, kv_heads, head_dim, scale, rescale_threshold_log2, dense_bypass_len, stream);
}

extern "C" int32_t qwen_qsa_prefill_fa4_fp4(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_kv,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv,
    int32_t sparse_stride, int32_t sparse_per_query,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, float rescale_threshold_log2, int32_t dense_bypass_len,
    cudaStream_t stream) {
    return qsa_prefill_fa4_impl<true>(
        q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
        block_tables, max_blocks_per_seq, block_size,
        token_indices, num_selected_kv, sparse_stride, sparse_per_query,
        batch_size, q_heads, kv_heads, head_dim, scale, rescale_threshold_log2, dense_bypass_len, stream);
}

extern "C" int32_t qwen_qsa_split_kv_workspace_bytes(
    int32_t batch_size, int32_t q_heads, int32_t head_dim,
    int32_t max_context_len, int64_t* out_bytes) {
    if (!out_bytes) return qwen::set_error(attn_qsa, "out_bytes must be non-null");
    if (batch_size <= 0 || q_heads <= 0 || head_dim <= 0 || max_context_len <= 0) {
        return qwen::set_error(attn_qsa, "invalid split-kv workspace parameters");
    }
    const int32_t num_splits = kSplitKvMaxSplits; // upper bound covering choose_split_kv_count
    const size_t out_part = align_up_256(
        static_cast<size_t>(batch_size) * num_splits * q_heads * head_dim * sizeof(float));
    const size_t lse_part = align_up_256(
        static_cast<size_t>(batch_size) * num_splits * q_heads * sizeof(float));
    *out_bytes = static_cast<int64_t>(out_part + lse_part);
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_qsa_split_kv_decode(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    return qsa_split_kv_decode_impl<false>(
        q, k, v, gate, out, context_lens, block_tables, max_blocks_per_seq, block_size,
        token_indices, num_selected_kv, sparse_stride, batch_size, q_heads, kv_heads, head_dim,
        scale, dense_bypass_len, workspace, workspace_bytes, stream);
}

extern "C" int32_t qwen_qsa_split_kv_decode_fp4(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    return qsa_split_kv_decode_impl<true>(
        q, k, v, gate, out, context_lens, block_tables, max_blocks_per_seq, block_size,
        token_indices, num_selected_kv, sparse_stride, batch_size, q_heads, kv_heads, head_dim,
        scale, dense_bypass_len, workspace, workspace_bytes, stream);
}

extern "C" int32_t qwen_qsa_prep_kv_store_fp8(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream) {
    return qsa_prep_kv_store_impl<false, true>(
        qg_proj, k_proj, v_proj, qk_idx_proj, q_norm_w, k_norm_w, q_idx_norm_w, k_idx_norm_w,
        cos, sin, slot_mapping, cu_seqlens, state_indices, q_out, gate_out, k_cache, v_cache,
        q_idx_out, tail_state, tail_len, idx_k_cache, idx_k_slots, output_counts,
        sequences, tokens, q_heads, kv_heads, head_dim, idx_heads, idx_head_dim,
        rotary_dim, rope_stride, compress_ratio, max_groups, group_base, epsilon, stream);
}

extern "C" int32_t qwen_qsa_prep_kv_store_fp8_int8idx(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream) {
    return qsa_prep_kv_store_impl<false, true, true>(qg_proj, k_proj, v_proj, qk_idx_proj, q_norm_w, k_norm_w, q_idx_norm_w, k_idx_norm_w, cos, sin, slot_mapping, cu_seqlens, state_indices, q_out, gate_out, k_cache, v_cache, q_idx_out, tail_state, tail_len, idx_k_cache, idx_k_slots, output_counts, sequences, tokens, q_heads, kv_heads, head_dim, idx_heads, idx_head_dim, rotary_dim, rope_stride, compress_ratio, max_groups, group_base, epsilon, stream);
}

extern "C" int32_t qwen_qsa_prep_kv_store_fp4_int8idx(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream) {
    return qsa_prep_kv_store_impl<true, false, true>(qg_proj, k_proj, v_proj, qk_idx_proj, q_norm_w, k_norm_w, q_idx_norm_w, k_idx_norm_w, cos, sin, slot_mapping, cu_seqlens, state_indices, q_out, gate_out, k_cache, v_cache, q_idx_out, tail_state, tail_len, idx_k_cache, idx_k_slots, output_counts, sequences, tokens, q_heads, kv_heads, head_dim, idx_heads, idx_head_dim, rotary_dim, rope_stride, compress_ratio, max_groups, group_base, epsilon, stream);
}

extern "C" int32_t qwen_qsa_prefill_fa4_fp8(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_kv,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv,
    int32_t sparse_stride, int32_t sparse_per_query,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, float rescale_threshold_log2, int32_t dense_bypass_len,
    cudaStream_t stream) {
    return qsa_prefill_fa4_impl<false, true>(
        q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
        block_tables, max_blocks_per_seq, block_size,
        token_indices, num_selected_kv, sparse_stride, sparse_per_query,
        batch_size, q_heads, kv_heads, head_dim, scale, rescale_threshold_log2, dense_bypass_len, stream);
}

extern "C" int32_t qwen_qsa_split_kv_decode_fp8(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    return qsa_split_kv_decode_impl<false, true>(
        q, k, v, gate, out, context_lens, block_tables, max_blocks_per_seq, block_size,
        token_indices, num_selected_kv, sparse_stride, batch_size, q_heads, kv_heads, head_dim,
        scale, dense_bypass_len, workspace, workspace_bytes, stream);
}

extern "C" int32_t qwen_qsa_set_kv_fp4_rotate(int32_t enable) {
    qsa_kv_fp4_rotate_storage().store(enable != 0 ? 1 : 0, std::memory_order_relaxed);
    attn_qsa[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_qsa_set_skip_softmax_threshold(float threshold) {
    if (!std::isfinite(threshold) || threshold < 0.0f || threshold > 0.1f) {
        return qwen::set_error(
            attn_qsa,
            "qwen_qsa_set_skip_softmax_threshold requires finite threshold in [0.0, 0.1]");
    }
    qsa_skip_softmax_thresh_storage().store(threshold, std::memory_order_relaxed);
    attn_qsa[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_qsa_prep_kv_store_fp8k_fp4v(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream) {
    return qsa_prep_kv_store_impl<false, false, false, true>(
        qg_proj, k_proj, v_proj, qk_idx_proj, q_norm_w, k_norm_w, q_idx_norm_w, k_idx_norm_w,
        cos, sin, slot_mapping, cu_seqlens, state_indices, q_out, gate_out, k_cache, v_cache,
        q_idx_out, tail_state, tail_len, idx_k_cache, idx_k_slots, output_counts,
        sequences, tokens, q_heads, kv_heads, head_dim, idx_heads, idx_head_dim,
        rotary_dim, rope_stride, compress_ratio, max_groups, group_base, epsilon, stream);
}

extern "C" int32_t qwen_qsa_prep_kv_store_fp8k_fp4v_int8idx(
    const uint16_t* qg_proj, const uint16_t* k_proj, const uint16_t* v_proj,
    const uint16_t* qk_idx_proj,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const uint16_t* q_idx_norm_w, const uint16_t* k_idx_norm_w,
    const float* cos, const float* sin,
    const int32_t* slot_mapping, const int32_t* cu_seqlens, const int32_t* state_indices,
    uint16_t* q_out, uint16_t* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* q_idx_out, float* tail_state, int32_t* tail_len,
    uint16_t* idx_k_cache, const int32_t* idx_k_slots, int32_t* output_counts,
    int32_t sequences, int32_t tokens,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t idx_heads, int32_t idx_head_dim,
    int32_t rotary_dim, int32_t rope_stride,
    int32_t compress_ratio, int32_t max_groups, int32_t group_base,
    float epsilon, cudaStream_t stream) {
    return qsa_prep_kv_store_impl<false, false, true, true>(
        qg_proj, k_proj, v_proj, qk_idx_proj, q_norm_w, k_norm_w, q_idx_norm_w, k_idx_norm_w,
        cos, sin, slot_mapping, cu_seqlens, state_indices, q_out, gate_out, k_cache, v_cache,
        q_idx_out, tail_state, tail_len, idx_k_cache, idx_k_slots, output_counts,
        sequences, tokens, q_heads, kv_heads, head_dim, idx_heads, idx_head_dim,
        rotary_dim, rope_stride, compress_ratio, max_groups, group_base, epsilon, stream);
}

extern "C" int32_t qwen_qsa_prefill_fa4_fp8k_fp4v(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_kv,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv,
    int32_t sparse_stride, int32_t sparse_per_query,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, float rescale_threshold_log2, int32_t dense_bypass_len,
    cudaStream_t stream) {
    return qsa_prefill_fa4_impl<false, false, true>(
        q, k, v, gate, out, cu_seqlens_q, cu_seqlens_kv,
        block_tables, max_blocks_per_seq, block_size,
        token_indices, num_selected_kv, sparse_stride, sparse_per_query,
        batch_size, q_heads, kv_heads, head_dim, scale, rescale_threshold_log2, dense_bypass_len, stream);
}

extern "C" int32_t qwen_qsa_split_kv_decode_fp8k_fp4v(
    const uint16_t* q, const uint8_t* k, const uint8_t* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    return qsa_split_kv_decode_impl<false, false, true>(
        q, k, v, gate, out, context_lens, block_tables, max_blocks_per_seq, block_size,
        token_indices, num_selected_kv, sparse_stride, batch_size, q_heads, kv_heads, head_dim,
        scale, dense_bypass_len, workspace, workspace_bytes, stream);
}

extern "C" int32_t qwen_qsa_mtp_append_self_index(
    const int32_t* src_token_indices, const int32_t* src_num_selected,
    const int32_t* new_positions, const int32_t* context_lens,
    int32_t* dst_token_indices, int32_t* dst_num_selected,
    int32_t batch, int32_t sparse_stride, int32_t dense_bypass_len,
    cudaStream_t stream) {
    if (batch == 0) {
        attn_qsa[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!src_token_indices || !src_num_selected || !new_positions || !context_lens ||
        !dst_token_indices || !dst_num_selected) {
        return qwen::set_error(attn_qsa, "qwen_qsa_mtp_append_self_index pointers must be non-null");
    }
    if (batch < 0 || sparse_stride <= 0) {
        return qwen::set_error(attn_qsa, "qwen_qsa_mtp_append_self_index invalid parameters");
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const bool enable_pdl = (get_arch_major(dev) >= 9) && qsa_pdl_enabled();
    const cudaError_t lerr = launch_qsa_pdl_aware(
        qwen::qsa::qsa_mtp_append_self_index_kernel,
        dim3(static_cast<unsigned int>(batch)), dim3(256), 0, stream, enable_pdl,
        src_token_indices, src_num_selected, new_positions, context_lens,
        dst_token_indices, dst_num_selected, sparse_stride, dense_bypass_len);
    return qwen::check_cuda(lerr, attn_qsa, "qwen_qsa_mtp_append_self_index");
}

extern "C" int32_t qwen_attn_qsa_self_test(float* self_test_trace, cudaStream_t stream) try {
    if (!self_test_trace) return qwen::set_error(attn_qsa, "self_test_trace must be non-null");
    using qwen_test::Buffer;
    constexpr int hd = 64, heads = 3, groups = 5, ratio = 4, top = 3;
    std::vector<uint16_t> q(heads * hd), k(groups * hd);
    for (size_t i = 0; i < q.size(); ++i) q[i] = qwen_test::bf16(((static_cast<int>(i) * 7) % 23 - 11) * .07f);
    for (size_t i = 0; i < k.size(); ++i) k[i] = qwen_test::bf16(((static_cast<int>(i) * 13) % 29 - 14) * .05f);
    Buffer<uint16_t> qd(q.size()), kd(k.size()), cd((ratio + 1) * hd), cn(ratio * hd), normd(hd);
    Buffer<float> scores(groups), cos((ratio + 1) * hd), sin((ratio + 1) * hd), tails((ratio - 1) * 3 * hd);
    Buffer<int32_t> selected(top), tokens_d(top * ratio + 3), tail_len_d(1), cu(2), counts(2);
    std::vector<float> scores_host(groups), trace(4);
#define QSA_U(dst, src) if (int rc = qwen::check_cuda(qwen_test::fill(dst, src), attn_qsa, "QSA test upload")) return rc
    QSA_U(qd, q); QSA_U(kd, k);
    if (int rc = qwen_qsa_indexer_topk(qd.ptr, kd.ptr, scores.ptr, selected.ptr, tokens_d.ptr,
            heads, hd, groups, ratio, groups * ratio + 3, top, stream)) return rc;
    if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), attn_qsa, "QSA selection sync")) return rc;
    if (int rc = qwen::check_cuda(qwen_test::get(scores, scores_host), attn_qsa, "QSA score download")) return rc;
    std::vector<int32_t> sel, tok;
    if (int rc = qwen::check_cuda(qwen_test::get(selected, sel), attn_qsa, "QSA selected download")) return rc;
    if (int rc = qwen::check_cuda(qwen_test::get(tokens_d, tok), attn_qsa, "QSA token download")) return rc;
    std::vector<bool> used(groups);
    for (int j = 0; j < top; ++j) {
        int best = -1;
        for (int g = 0; g < groups; ++g) {
            float expected = 0;
            for (int h = 0; h < heads; ++h) {
                float dot = 0;
                for (int d = 0; d < hd; ++d) dot += qwen_test::from_bf16(q[h * hd + d]) * qwen_test::from_bf16(k[g * hd + d]);
                expected += std::max(dot, 0.f);
            }
            expected /= std::sqrt(static_cast<float>(hd));
            if (j == 0) trace[1] = std::max(trace[1], std::fabs(expected - scores_host[g]));
            if (!used[g] && (best < 0 || scores_host[g] > scores_host[best])) best = g;
        }
        used[best] = true;
        trace[2] = std::max(trace[2], static_cast<float>(std::abs(sel[j] - best)));
        for (int r = 0; r < ratio; ++r)
            trace[2] = std::max(trace[2], static_cast<float>(std::abs(tok[j * ratio + r] - (best * ratio + r))));
    }
    for (size_t i = top * ratio; i < tok.size(); ++i)
        trace[2] = std::max(trace[2], static_cast<float>(std::abs(tok[i] - static_cast<int32_t>(groups * ratio + (i - top * ratio)))));

    std::vector<uint16_t> raw((ratio + 1) * hd), nw(hd);
    std::vector<float> cs((ratio + 1) * hd), sn((ratio + 1) * hd);
    for (size_t i = 0; i < (ratio + 1) * hd; ++i) {
        raw[i] = qwen_test::bf16(((static_cast<int>(i) * 5) % 11 - 5) * .125f);
        cs[i] = std::cos((i % hd) * .013f);
        sn[i] = (i % hd) < 32 ? std::sin((i % hd) * .013f) : 0.0f;
    }
    for (int j = 0; j < hd; ++j) nw[j] = qwen_test::bf16((j - 32) * .001f);
    std::vector<int32_t> lens = {0}, cus = {0, ratio + 1};
    QSA_U(cd, raw); QSA_U(cn, std::vector<uint16_t>(ratio * hd)); QSA_U(normd, nw);
    QSA_U(cos, cs); QSA_U(sin, sn); QSA_U(tails, std::vector<float>(3 * (ratio - 1) * hd));
    QSA_U(tail_len_d, lens); QSA_U(cu, cus);
    if (int rc = qwen_qsa_prepare_compressed_tail(cd.ptr, cos.ptr, sin.ptr, normd.ptr,
            tails.ptr, tail_len_d.ptr, cu.ptr, cn.ptr, counts.ptr, 1, ratio + 1, hd, ratio, 1, 1e-6f, stream)) return rc;
    if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), attn_qsa, "QSA compression sync")) return rc;
    std::vector<uint16_t> compressed;
    if (int rc = qwen::check_cuda(qwen_test::get(cn, compressed), attn_qsa, "compressed key download")) return rc;
    std::vector<int32_t> lengths, produced;
    if (int rc = qwen::check_cuda(qwen_test::get(tail_len_d, lengths), attn_qsa, "QSA tail length download")) return rc;
    if (int rc = qwen::check_cuda(qwen_test::get(counts, produced), attn_qsa, "QSA group count download")) return rc;
    if (lengths[0] != 1 || produced[0] != 1) trace[2] = 100.0f;
#undef QSA_U
    std::vector<float> expected(hd);
    float ss = 0;
    for (int j = 0; j < hd; ++j) {
        float mean = 0;
        for (int p = 0; p < ratio; ++p) mean += qwen_test::from_bf16(raw[p * hd + j]);
        expected[j] = qwen_test::from_bf16(qwen_test::bf16(mean / ratio));
        ss += expected[j] * expected[j];
    }
    const float rr = 1.0f / std::sqrt(ss / hd + 1e-6f);
    for (int j = 0; j < hd; ++j) {
        float v = qwen_test::from_bf16(qwen_test::bf16(expected[j] * rr * (1 + qwen_test::from_bf16(nw[j]))));
        if (j < 64) {
            const int m = (j + 32) % 64;
            const float p = qwen_test::from_bf16(qwen_test::bf16(expected[m] * rr * (1 + qwen_test::from_bf16(nw[m]))));
            v = j < 32 ? v * cs[j] - p * sn[j] : v * cs[j] + p * sn[j];
        }
        expected[j] = qwen_test::from_bf16(qwen_test::bf16(v));
    }
    for (int j = 0; j < hd; ++j)
        trace[0] = std::max(trace[0], std::fabs(expected[j] - qwen_test::from_bf16(compressed[j])));
    trace[3] = 0.0f;
    if (int rc = qwen::check_cuda(cudaMemcpyAsync(self_test_trace, trace.data(), 4 * sizeof(float),
            cudaMemcpyHostToDevice, stream), attn_qsa, "QSA error upload")) return rc;
    return qwen::check_cuda(cudaStreamSynchronize(stream), attn_qsa, "QSA self test completion");
} catch (const std::exception& e) {
    return qwen::set_error(attn_qsa, e.what(), QWEN_CUDA_INTERNAL);
}

// QD1a: Multi-query (K_VERIFY=3 for MTP-2) shared-KV split-KV target verify (Delta-NLL = 0.0)
// QD1a/QD1b: Strided + exact-union / shared-index variant (blk_row_stride=k_verify for Rust expanded verify_qsa_blk_ptr).
extern "C" int32_t qwen_qsa_split_kv_verify_multiq_fp4_strided(
    const uint16_t* q, const void* k, const void* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t num_seqs, int32_t k_verify, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len, int32_t blk_row_stride, int32_t shared_indices,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    if (!q || !k || !v || !out || !context_lens) {
        return qwen::set_error(attn_qsa, "qwen_qsa_split_kv_verify_multiq_fp4 pointers must be non-null");
    }
    if (num_seqs <= 0 || k_verify < 2 || k_verify > 4 || head_dim != 256 || kv_heads <= 0 || q_heads != kv_heads * 8) {
        return qwen::set_error(attn_qsa, "qwen_qsa_split_kv_verify_multiq_fp4 requires D=256, GQA=8, k_verify in [2,4]");
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int32_t sm_count = get_device_sm_count(dev);
    const int32_t total_q = num_seqs * k_verify;
    const int32_t num_splits = choose_split_kv_count(4096, num_seqs, kv_heads, sm_count, true);
    const size_t part_out_bytes = align_up_256(static_cast<size_t>(total_q) * num_splits * q_heads * head_dim * sizeof(float));
    const size_t part_lse_bytes = align_up_256(static_cast<size_t>(total_q) * num_splits * q_heads * sizeof(float));
    const size_t req_bytes = part_out_bytes + part_lse_bytes;
    void* ws = workspace;
    if (!ws) {
        if (int rc = qwen::check_cuda(acquire_qsa_workspace(dev, req_bytes, &ws), attn_qsa, "acquire multiq ws")) return rc;
    } else if (workspace_bytes < req_bytes) {
        return qwen::set_error(attn_qsa, "multiq workspace_bytes smaller than required");
    }
    auto* partial_out = static_cast<float*>(ws);
    auto* partial_lse = reinterpret_cast<float*>(static_cast<uint8_t*>(ws) + part_out_bytes);
    const int32_t bypass_len = (dense_bypass_len > 0) ? dense_bypass_len : 2048;
    const dim3 grid(static_cast<unsigned int>(num_splits), static_cast<unsigned int>(kv_heads), static_cast<unsigned int>(num_seqs));
    const int32_t row_stride = (blk_row_stride > 0) ? blk_row_stride : 1;
    const bool use_shared = (shared_indices != 0) || (token_indices == nullptr) || (num_selected_kv == nullptr);
    constexpr size_t kUnionSmemBytes = 8192ull * 2ull * sizeof(uint32_t); // 64 KiB
    auto launch_kv = [&](auto kv_tag) -> cudaError_t {
        constexpr int32_t kV = decltype(kv_tag)::value;
        if (use_shared) {
            qwen::qsa_qd::qsa_split_kv_verify_multiq_kernel<256, kV, true, true><<<grid, 128, 0, stream>>>(
                q, static_cast<const uint8_t*>(k), static_cast<const uint8_t*>(v),
                context_lens, block_tables, max_blocks_per_seq, block_size,
                token_indices, num_selected_kv, sparse_stride,
                partial_out, partial_lse, num_splits, q_heads, kv_heads, scale, bypass_len, row_stride);
        } else {
            cudaError_t ae = qwen::qsa_ptx::ensure_smem_attribute(
                reinterpret_cast<const void*>(qwen::qsa_qd::qsa_split_kv_verify_multiq_kernel<256, kV, true, false>),
                kUnionSmemBytes);
            if (ae != cudaSuccess) return ae;
            qwen::qsa_qd::qsa_split_kv_verify_multiq_kernel<256, kV, true, false><<<grid, 128, kUnionSmemBytes, stream>>>(
                q, static_cast<const uint8_t*>(k), static_cast<const uint8_t*>(v),
                context_lens, block_tables, max_blocks_per_seq, block_size,
                token_indices, num_selected_kv, sparse_stride,
                partial_out, partial_lse, num_splits, q_heads, kv_heads, scale, bypass_len, row_stride);
        }
        return cudaGetLastError();
    };
    cudaError_t kerr = cudaSuccess;
    if (k_verify == 2) kerr = launch_kv(std::integral_constant<int32_t, 2>{});
    else if (k_verify == 3) kerr = launch_kv(std::integral_constant<int32_t, 3>{});
    else kerr = launch_kv(std::integral_constant<int32_t, 4>{});
    if (int rc = qwen::check_cuda(kerr, attn_qsa, "qsa_split_kv_verify_multiq_kernel")) return rc;
    const bool fast_red = ((head_dim & 63) == 0 && num_splits <= kSplitKvMaxSplits);
    const int32_t d_chunks = fast_red ? (head_dim / 64) : 0;
    const dim3 red_grid(static_cast<unsigned int>(q_heads * (fast_red ? d_chunks : 1)),
                        static_cast<unsigned int>(total_q));
    const bool enable_pdl = (get_arch_major(dev) >= 9) && qsa_pdl_enabled();
    cudaError_t lerr = launch_qsa_pdl_aware(
        qwen::qsa::qsa_split_kv_reduce_kernel, red_grid, dim3(256), 0, stream, enable_pdl,
        partial_out, partial_lse, gate, out, num_splits, q_heads, head_dim, d_chunks);
    return qwen::check_cuda(lerr, attn_qsa, "qsa_split_kv_reduce_kernel(multiq)");
}

// Backwards-compatible ABI wrapper (per-seq block_tables, shared anchor indices).
extern "C" int32_t qwen_qsa_split_kv_verify_multiq_fp4(
    const uint16_t* q, const void* k, const void* v,
    const uint16_t* gate, uint16_t* out,
    const int32_t* context_lens,
    const int32_t* block_tables, int32_t max_blocks_per_seq, int32_t block_size,
    const int32_t* token_indices, const int32_t* num_selected_kv, int32_t sparse_stride,
    int32_t num_seqs, int32_t k_verify, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    float scale, int32_t dense_bypass_len,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    return qwen_qsa_split_kv_verify_multiq_fp4_strided(
        q, k, v, gate, out, context_lens, block_tables, max_blocks_per_seq, block_size,
        token_indices, num_selected_kv, sparse_stride,
        num_seqs, k_verify, q_heads, kv_heads, head_dim,
        scale, dense_bypass_len, 1, 1, workspace, workspace_bytes, stream);
}
