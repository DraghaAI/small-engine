#pragma once

// NVFP4 dense linear weights for Qwen4: BF16 -> E2M1 nibbles (4-bit) with
// block-16 E4M3 scales + per-row FP32 global scale. Mirrors the MoE NVFP4
// scheme (qwen_moe_nvfp4.cuh) so quality matches Basalt's NVFP4 pack while
// halving dense weight memory vs FP8-row.
//
// Decode / lm_head argmax use bank-conflict-free pad72 FP16 (x/32) SMEM staging,
// 16-byte uint4 weight loads (32 E2M1 elems/lane), paired e4m3x2_to_f32x2 scales,
// 2-stage software-pipelined loads, and SM120a cvt.rn.f16x2.e2m1x2 + dual __hfma2.
// Prefill (M > 16, K % 64 == 0) uses native SM120a block-scaled FP4 Tensor Cores
// (128x128x128 2-stage / 64x128x128 3-stage XOR-swizzled SMEM with cp.async for
// both operands and scales + ldmatrix.x4 for A and B).

#include "qwen_common.cuh"
#include "qwen_moe_nvfp4.cuh"
#include "qwen_dense_fp8.cuh"
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace qwen::dense_nvfp4 {

inline bool dense_s33_decode_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_DENSE_S33_DECODE");
        if (!env || env[0] == '\0') return true;
        return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' ||
                 env[0] == 'n' || env[0] == 'N');
    }();
    return enabled;
}

inline bool dense_s33_prefill_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_DENSE_S33_PREFILL");
        if (!env || env[0] == '\0') return true;
        return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' ||
                 env[0] == 'n' || env[0] == 'N');
    }();
    return enabled;
}

template <bool kEvictFirst>
__device__ __forceinline__ uint16_t ld_nvfp4_u16_pol(const void* p, uint64_t pol) {
    if constexpr (kEvictFirst) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        uint16_t v;
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u16 %0, [%1], %2;\n"
            : "=h"(v)
            : "l"(p), "l"(pol));
        return v;
#else
        (void)pol;
        return __ldg(reinterpret_cast<const uint16_t*>(p));
#endif
    } else {
        (void)pol;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        uint16_t v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.u16 %0, [%1];\n"
            : "=h"(v)
            : "l"(p));
        return v;
#else
        return __ldg(reinterpret_cast<const uint16_t*>(p));
#endif
    }
}

__device__ __forceinline__ float2 ld_f2_cg(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float2 v;
    asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(v.x), "=f"(v.y) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float2*>(ptr);
#endif
}

__device__ __forceinline__ uint2 ld_shared_v2_u32(uint32_t saddr) {
#if defined(__CUDA_ARCH__)
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y) : "r"(saddr));
    return v;
#else
    (void)saddr;
    return make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_l2_256b_saddr(
    uint32_t dst_saddr,
    const void* gmem_src
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(dst_saddr), "l"(gmem_src) : "memory");
#else
    (void)dst_saddr; (void)gmem_src;
#endif
}

__device__ __forceinline__ void mma_m16n8k64_mxf4nvf4_sched(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4],
    uint32_t sfa,
    uint32_t sfb
) {
#if QWEN_NVFP4_SM120A_HW
    const uint16_t zero16 = 0u;
    asm(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
        "{%14}, {%15,%16}, {%17}, {%18,%19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(zero16), "h"(zero16),
          "r"(sfb), "h"(zero16), "h"(zero16));
#else
    (void)a; (void)b; (void)sfa; (void)sfb;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

// ---------------------------------------------------------------------------
// Load-time BF16 -> NVFP4 quantizer.
// One block (256 threads) per row: computes row amax, derives the global
// scale (gs = amax / (6*448), matching the MoE convention), then packs each
// 16-element block with its own E4M3 block scale.
//   w_fp4:        [N, K/2] packed E2M1 nibbles (uint64 per 16 elems)
//   w_block_sc:   [N, K/16] E4M3 block scales (uint8)
//   row_gs:       [N] FP32 global scales
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) quantize_bf16_to_nvfp4_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ w_fp4,
    uint8_t* __restrict__ w_block_sc,
    float* __restrict__ row_gs,
    int32_t N,
    int32_t K,
    int32_t quant_mode = 0
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= N) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const uint16_t* src = w_bf16 + static_cast<int64_t>(row) * K;
    uint8_t* dst_row = w_fp4 + static_cast<int64_t>(row) * (K >> 1);
    uint8_t* bsc_row = w_block_sc + static_cast<int64_t>(row) * (K >> 4);

    // Row amax over BF16 values.
    float local_amax = 0.0f;
    for (int32_t k = tid; k < K; k += 256) {
        local_amax = fmaxf(local_amax, fabsf(qwen::bf16_to_f32(__ldg(src + k))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, off));
    }
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = local_amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        if (lane == 0) s_max[0] = fmaxf(m, 1e-12f);
    }
    __syncthreads();

    const float amax = s_max[0];
    const float e4m3_max = (quant_mode == 0) ? 448.0f : 256.0f;
    const float gs = fmaxf(amax / (6.0f * e4m3_max), 1e-12f);
    if (tid == 0) row_gs[row] = gs;

    const int32_t k_blocks = K >> 4;
    for (int32_t kb = tid; kb < k_blocks; kb += 256) {
        const int32_t k_col = kb << 4;
        float vals[16];
        float block_amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = qwen::bf16_to_f32(__ldg(src + k_col + j));
            vals[j] = v;
            block_amax = fmaxf(block_amax, fabsf(v));
        }
        const uint8_t s_fp8 = qwen_moe_nvfp4::nvfp4_pick_block16_scale(vals, block_amax, gs, quant_mode);
        const float s_q = qwen_moe_nvfp4::e4m3_to_f32(s_fp8) * gs;
        const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;

        uint64_t packed8 = 0ull;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint8_t byte = qwen_moe_nvfp4::f32x2_to_e2m1x2_hw(
                vals[b * 2] * inv_s, vals[b * 2 + 1] * inv_s);
            packed8 |= static_cast<uint64_t>(byte) << (b * 8);
        }
        reinterpret_cast<uint64_t*>(dst_row)[kb] = packed8;
        bsc_row[kb] = s_fp8;
    }
}

// ---------------------------------------------------------------------------
// NVFP4 -> BF16 dequantizer (for prefill fallback + host round-trip tests).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    uint16_t* __restrict__ out_bf16,
    int32_t row_offset,
    int32_t num_rows,
    int32_t K
) {
    const int32_t k_blocks = K >> 4;
    const int64_t total = static_cast<int64_t>(num_rows) * k_blocks;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t idx = tid; idx < total; idx += stride) {
        const int32_t kb = static_cast<int32_t>(idx % k_blocks);
        const int64_t r_local = idx / k_blocks;
        const int32_t row = row_offset + static_cast<int32_t>(r_local);
        const float gs = __ldg(row_gs + row);
        const uint8_t* fp4_row = w_fp4 + static_cast<int64_t>(row) * (K >> 1);
        const uint8_t* bsc_row = w_block_sc + static_cast<int64_t>(row) * k_blocks;
        const uint64_t packed = reinterpret_cast<const uint64_t*>(fp4_row)[kb];
        const float sf = qwen_moe_nvfp4::e4m3_to_f32(bsc_row[kb]) * gs;

        float w0[8], w1[8];
        qwen_moe_nvfp4::e2m1_x8_to_f32x8(static_cast<uint32_t>(packed), w0);
        qwen_moe_nvfp4::e2m1_x8_to_f32x8(static_cast<uint32_t>(packed >> 32), w1);

        uint16_t* dst = out_bf16 + r_local * K + (kb << 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[j] = qwen::f32_to_bf16(w0[j] * sf);
            dst[j + 8] = qwen::f32_to_bf16(w1[j] * sf);
        }
    }
}

// ---------------------------------------------------------------------------
// Decode Activation Staging (pad72 FP16 x/32 layout — 0 bank conflicts on
// both 16-elem and 32-elem/lane LDS.128 accesses) + inner dot helpers.
// ---------------------------------------------------------------------------
template <int32_t kThreads>
__device__ __forceinline__ void stage_x_nvfp4_pad72(
    const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__ s_x_row,
    int32_t t,
    int32_t k_base,
    int32_t k_rem,
    int32_t K,
    int32_t tid
) {
    const uint16_t* x_row = x_bf16 + static_cast<int64_t>(t) * K + k_base;
    if (((k_rem & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u)) {
        const int32_t n8 = k_rem >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(x_row);
        for (int32_t v = tid; v < n8; v += kThreads) {
            const uint4 raw = __ldg(src4 + v);
            uint32_t d[4];
            qwen_moe_nvfp4::bf16_u4_to_h2x4_div32(raw, d);
            *reinterpret_cast<uint4*>(s_x_row + qwen_moe_nvfp4::nvfp4_pad72_idx(v << 3)) =
                make_uint4(d[0], d[1], d[2], d[3]);
        }
    } else {
        for (int32_t j = tid; j < k_rem; j += kThreads) {
            const __half h = __float2half_rn(qwen::bf16_to_f32(__ldg(x_row + j)) * 0.03125f);
            uint16_t bits;
            std::memcpy(&bits, &h, 2);
            s_x_row[qwen_moe_nvfp4::nvfp4_pad72_idx(j)] = bits;
        }
    }
}

__device__ __forceinline__ void nvfp4_dot16_smem(
    uint64_t packed_w,
    uint8_t block_scale_fp8,
    const uint16_t* __restrict__ s_x_16,
    float& acc
) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t x_h2[8];
    qwen_moe_nvfp4::load_x16_h2_smem(s_x_16, x_h2);
    qwen_moe_nvfp4::nvfp4_dot16_hfma2_regs(
        static_cast<uint32_t>(packed_w),
        static_cast<uint32_t>(packed_w >> 32),
        qwen_moe_nvfp4::e4m3_to_f32(block_scale_fp8) * 32.0f,
        x_h2,
        acc);
#else
    float w0[8], w1[8];
    qwen_moe_nvfp4::e2m1_x8_to_f32x8(static_cast<uint32_t>(packed_w), w0);
    qwen_moe_nvfp4::e2m1_x8_to_f32x8(static_cast<uint32_t>(packed_w >> 32), w1);
    const uint4 x_lo = *reinterpret_cast<const uint4*>(s_x_16);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(s_x_16 + 8);
    float x_lo_f[8], x_hi_f[8];
    const uint32_t xw_lo[4] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w};
    const uint32_t xw_hi[4] = {x_hi.x, x_hi.y, x_hi.z, x_hi.w};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        x_lo_f[q * 2 + 0] = qwen::dense_fp8::decode_smem_x_to_f32(static_cast<uint16_t>(xw_lo[q] & 0xFFFFu));
        x_lo_f[q * 2 + 1] = qwen::dense_fp8::decode_smem_x_to_f32(static_cast<uint16_t>(xw_lo[q] >> 16));
        x_hi_f[q * 2 + 0] = qwen::dense_fp8::decode_smem_x_to_f32(static_cast<uint16_t>(xw_hi[q] & 0xFFFFu));
        x_hi_f[q * 2 + 1] = qwen::dense_fp8::decode_smem_x_to_f32(static_cast<uint16_t>(xw_hi[q] >> 16));
    }
    float psum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        psum = fmaf(w0[j], x_lo_f[j], psum);
        psum = fmaf(w1[j], x_hi_f[j], psum);
    }
    acc = fmaf(psum, qwen_moe_nvfp4::e4m3_to_f32(block_scale_fp8), acc);
#endif
}

// Unpack 16 E2M1 nibbles (w_lo = elems 0..7, w_hi = elems 8..15) into 8 packed
// FP16x2 registers ONCE so multi-token decode (M > 1) reuses the dequantized
// weights across all M tokens instead of repeating cvt.rn.f16x2.e2m1x2 M times.
__device__ __forceinline__ void nvfp4_unpack16_to_h2(
    uint32_t w_lo,
    uint32_t w_hi,
    uint32_t (&hw)[8]
) {
#if QWEN_NVFP4_SM120A_HW
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(hw[0]), "=r"(hw[1]), "=r"(hw[2]), "=r"(hw[3])
        : "r"(w_lo));
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(hw[4]), "=r"(hw[5]), "=r"(hw[6]), "=r"(hw[7])
        : "r"(w_hi));
#else
    float w0[8], w1[8];
    qwen_moe_nvfp4::e2m1_x8_to_f32x8(w_lo, w0);
    qwen_moe_nvfp4::e2m1_x8_to_f32x8(w_hi, w1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 h0 = __floats2half2_rn(w0[2 * j], w0[2 * j + 1]);
        const __half2 h1 = __floats2half2_rn(w1[2 * j], w1[2 * j + 1]);
        hw[j] = *reinterpret_cast<const uint32_t*>(&h0);
        hw[4 + j] = *reinterpret_cast<const uint32_t*>(&h1);
    }
#endif
}

// Dot pre-unpacked 16 FP16 weights (hw[0..7]) against 16 FP16 activations
// pre-scaled by 1/32 (x_h2[0..7]). Bit-identical to nvfp4_dot16_hfma2_regs on SM120a.
__device__ __forceinline__ void nvfp4_dot16_unpacked_hfma2(
    const uint32_t (&hw)[8],
    float scale_x32,
    const uint32_t (&x_h2)[8],
    float& acc
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    __half2 h_acc0 = __hmul2(*reinterpret_cast<const __half2*>(&hw[0]), *reinterpret_cast<const __half2*>(&x_h2[0]));
    __half2 h_acc1 = __hmul2(*reinterpret_cast<const __half2*>(&hw[4]), *reinterpret_cast<const __half2*>(&x_h2[4]));
    h_acc0 = __hfma2(*reinterpret_cast<const __half2*>(&hw[1]), *reinterpret_cast<const __half2*>(&x_h2[1]), h_acc0);
    h_acc1 = __hfma2(*reinterpret_cast<const __half2*>(&hw[5]), *reinterpret_cast<const __half2*>(&x_h2[5]), h_acc1);
    h_acc0 = __hfma2(*reinterpret_cast<const __half2*>(&hw[2]), *reinterpret_cast<const __half2*>(&x_h2[2]), h_acc0);
    h_acc1 = __hfma2(*reinterpret_cast<const __half2*>(&hw[6]), *reinterpret_cast<const __half2*>(&x_h2[6]), h_acc1);
    h_acc0 = __hfma2(*reinterpret_cast<const __half2*>(&hw[3]), *reinterpret_cast<const __half2*>(&x_h2[3]), h_acc0);
    h_acc1 = __hfma2(*reinterpret_cast<const __half2*>(&hw[7]), *reinterpret_cast<const __half2*>(&x_h2[7]), h_acc1);
    const __half2 h_sum = __hadd2(h_acc0, h_acc1);
    const float2 f2 = __half22float2(h_sum);
    acc = fmaf(f2.x + f2.y, scale_x32, acc);
#else
    float psum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&hw[j]));
        const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&x_h2[j]));
        psum = fmaf(w2.x, x2.x, psum);
        psum = fmaf(w2.y, x2.y, psum);
    }
    acc = fmaf(psum, scale_x32, acc);
#endif
}

// ---------------------------------------------------------------------------
// Decode GEMM (M <= 16): warp-per-row-group with bank-conflict-free pad72
// FP16 (x/32) SMEM staging, 16B uint4 weight loads (32 NVFP4 elems/lane),
// paired e4m3x2_to_f32x2 scales, 2-stage software-pipelined loads at M=1,
// and SM120a native cvt.rn.f16x2.e2m1x2 + dual __hfma2 chains.
// ---------------------------------------------------------------------------
template <int MaxM, int RowsPerWarp, bool OutIsFp32, int kChunkOverride = 0>
__global__ void __launch_bounds__(128) gemm_nvfp4_decode_mr_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kChunk = (kChunkOverride > 0)
        ? kChunkOverride
        : ((MaxM == 1) ? 2048 : ((MaxM <= 8) ? 1024 : 512));
    constexpr int32_t kSmemRowStride = qwen_moe_nvfp4::nvfp4_pad72_elems(kChunk);
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) <= 49152,
        "gemm_nvfp4_decode_mr_kernel SMEM exceeds 48 KiB");
    __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n_base = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * RowsPerWarp;
    const int32_t k_half = K >> 1;    // packed bytes per row
    const int32_t k_blocks = K >> 4;  // 16-elem blocks per row
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    const uint8_t* w_rows[RowsPerWarp];
    const uint8_t* bs_rows[RowsPerWarp];
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int32_t nr = n_base + r;
        w_rows[r] = (nr < N) ? (w_fp4 + static_cast<int64_t>(nr) * k_half) : nullptr;
        bs_rows[r] = (nr < N) ? (w_block_sc + static_cast<int64_t>(nr) * k_blocks) : nullptr;
    }

    const bool vec16 = (kChunk >= 1024) &&
                       ((K & 31) == 0) &&
                       ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u);

    float acc[MaxM][RowsPerWarp];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) {
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) acc[t][r] = 0.0f;
    }

    for (int32_t k_base = 0; k_base < K; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, K - k_base);
        const int32_t k_rem_blocks_32 = k_rem >> 5;
        const int32_t kb2_base = k_base >> 5;

        // Overlap first 16B HBM weight load with activation SMEM staging + barrier
        // when register pressure is low (MaxM > 1 && RowsPerWarp <= 2).
        uint4 w_pre[RowsPerWarp];
        uint16_t bs_pre[RowsPerWarp];
        if constexpr (MaxM > 1 && RowsPerWarp <= 2) {
            if (vec16 && n_base < N && lane < k_rem_blocks_32) {
                const int32_t kb2_0 = kb2_base + lane;
                #pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    if (w_rows[r] != nullptr) {
                        w_pre[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (kb2_0 << 4), pol);
                        bs_pre[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (kb2_0 << 1)));
                    } else {
                        w_pre[r] = make_uint4(0u, 0u, 0u, 0u);
                        bs_pre[r] = 0u;
                    }
                }
            }
        } else {
            (void)w_pre;
            (void)bs_pre;
        }

        for (int32_t t = 0; t < M; ++t) {
            stage_x_nvfp4_pad72<128>(x_bf16, s_x[t], t, k_base, k_rem, K, tid);
        }
        __syncthreads();

        if (n_base < N) {
            if (vec16) {
                if (lane < k_rem_blocks_32) {
                    if constexpr (MaxM == 1) {
                        // 2-stage software-pipelined 16B uint4 + paired E4M3 loads.
                        uint4 w_cur[RowsPerWarp];
                        uint16_t bs_cur[RowsPerWarp];
                        const int32_t kb2_0 = kb2_base + lane;
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            if (w_rows[r] != nullptr) {
                                w_cur[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (kb2_0 << 4), pol);
                                bs_cur[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (kb2_0 << 1)));
                            } else {
                                w_cur[r] = make_uint4(0u, 0u, 0u, 0u);
                                bs_cur[r] = 0u;
                            }
                        }

                        for (int32_t kb2_loc = lane; kb2_loc < k_rem_blocks_32; kb2_loc += 32) {
                            const int32_t kb2_loc_nxt = kb2_loc + 32;
                            const bool has_nxt = (kb2_loc_nxt < k_rem_blocks_32);
                            uint4 w_nxt[RowsPerWarp];
                            uint16_t bs_nxt[RowsPerWarp];
                            if (has_nxt) {
                                const int32_t kb2_nxt = kb2_base + kb2_loc_nxt;
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        w_nxt[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (kb2_nxt << 4), pol);
                                        bs_nxt[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (kb2_nxt << 1)));
                                    } else {
                                        w_nxt[r] = make_uint4(0u, 0u, 0u, 0u);
                                        bs_nxt[r] = 0u;
                                    }
                                }
                            }

                            float2 sf[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                sf[r] = (w_rows[r] != nullptr)
                                    ? qwen_moe_nvfp4::e4m3x2_to_f32x2(bs_cur[r])
                                    : make_float2(0.0f, 0.0f);
                            }

                            const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(kb2_loc << 5);
                            uint32_t x_h2[8];
                            qwen_moe_nvfp4::load_x16_h2_smem(&s_x[0][s_off], x_h2);
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    qwen_moe_nvfp4::nvfp4_dot16_hfma2_regs(
                                        w_cur[r].x, w_cur[r].y, sf[r].x * 32.0f, x_h2, acc[0][r]);
                                }
                            }

                            qwen_moe_nvfp4::load_x16_h2_smem(&s_x[0][s_off + 16], x_h2);
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    qwen_moe_nvfp4::nvfp4_dot16_hfma2_regs(
                                        w_cur[r].z, w_cur[r].w, sf[r].y * 32.0f, x_h2, acc[0][r]);
                                }
                            }

                            if (has_nxt) {
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    w_cur[r] = w_nxt[r];
                                    bs_cur[r] = bs_nxt[r];
                                }
                            }
                        }
                    } else if constexpr (RowsPerWarp <= 2) {
                        // 2-stage software-pipelined 16B uint4 + unpack-once per 16-elem half.
                        uint4 w_cur[RowsPerWarp];
                        uint16_t bs_cur[RowsPerWarp];
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            w_cur[r] = w_pre[r];
                            bs_cur[r] = bs_pre[r];
                        }
                        for (int32_t kb2_loc = lane; kb2_loc < k_rem_blocks_32; kb2_loc += 32) {
                            const int32_t kb2_loc_nxt = kb2_loc + 32;
                            const bool has_nxt = (kb2_loc_nxt < k_rem_blocks_32);
                            uint4 w_nxt[RowsPerWarp];
                            uint16_t bs_nxt[RowsPerWarp];
                            if (has_nxt) {
                                const int32_t kb2_nxt = kb2_base + kb2_loc_nxt;
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        w_nxt[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (kb2_nxt << 4), pol);
                                        bs_nxt[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (kb2_nxt << 1)));
                                    } else {
                                        w_nxt[r] = make_uint4(0u, 0u, 0u, 0u);
                                        bs_nxt[r] = 0u;
                                    }
                                }
                            }
                            float2 sf[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    const float2 s2 = qwen_moe_nvfp4::e4m3x2_to_f32x2(bs_cur[r]);
                                    sf[r] = make_float2(s2.x * 32.0f, s2.y * 32.0f);
                                } else {
                                    sf[r] = make_float2(0.0f, 0.0f);
                                }
                            }
                            const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(kb2_loc << 5);

                            uint32_t hw[RowsPerWarp][8];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    nvfp4_unpack16_to_h2(w_cur[r].x, w_cur[r].y, hw[r]);
                                }
                            }
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                uint32_t x_h2[8];
                                qwen_moe_nvfp4::load_x16_h2_smem(&s_x[t][s_off], x_h2);
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        nvfp4_dot16_unpacked_hfma2(hw[r], sf[r].x, x_h2, acc[t][r]);
                                    }
                                }
                            }

                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    nvfp4_unpack16_to_h2(w_cur[r].z, w_cur[r].w, hw[r]);
                                }
                            }
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                uint32_t x_h2[8];
                                qwen_moe_nvfp4::load_x16_h2_smem(&s_x[t][s_off + 16], x_h2);
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        nvfp4_dot16_unpacked_hfma2(hw[r], sf[r].y, x_h2, acc[t][r]);
                                    }
                                }
                            }

                            if (has_nxt) {
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    w_cur[r] = w_nxt[r];
                                    bs_cur[r] = bs_nxt[r];
                                }
                            }
                        }
                    } else {
                        for (int32_t kb2_loc = lane; kb2_loc < k_rem_blocks_32; kb2_loc += 32) {
                            const int32_t kb2 = kb2_base + kb2_loc;
                            uint4 raw_w[RowsPerWarp];
                            uint16_t raw_bs[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    raw_w[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (kb2 << 4), pol);
                                    raw_bs[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (kb2 << 1)));
                                } else {
                                    raw_w[r] = make_uint4(0u, 0u, 0u, 0u);
                                    raw_bs[r] = 0u;
                                }
                            }
                            float2 sf[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    const float2 s2 = qwen_moe_nvfp4::e4m3x2_to_f32x2(raw_bs[r]);
                                    sf[r] = make_float2(s2.x * 32.0f, s2.y * 32.0f);
                                } else {
                                    sf[r] = make_float2(0.0f, 0.0f);
                                }
                            }
                            const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(kb2_loc << 5);
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] == nullptr) continue;
                                uint32_t hw[8];
                                nvfp4_unpack16_to_h2(raw_w[r].x, raw_w[r].y, hw);
                                #pragma unroll
                                for (int t = 0; t < MaxM; ++t) {
                                    if (t >= M) break;
                                    uint32_t x_h2[8];
                                    qwen_moe_nvfp4::load_x16_h2_smem(&s_x[t][s_off], x_h2);
                                    nvfp4_dot16_unpacked_hfma2(hw, sf[r].x, x_h2, acc[t][r]);
                                }
                                nvfp4_unpack16_to_h2(raw_w[r].z, raw_w[r].w, hw);
                                #pragma unroll
                                for (int t = 0; t < MaxM; ++t) {
                                    if (t >= M) break;
                                    uint32_t x_h2[8];
                                    qwen_moe_nvfp4::load_x16_h2_smem(&s_x[t][s_off + 16], x_h2);
                                    nvfp4_dot16_unpacked_hfma2(hw, sf[r].y, x_h2, acc[t][r]);
                                }
                            }
                        }
                    }
                }
            } else {
                // Safe 8B uint64 fallback (MaxM==16 kChunk==512, K%32!=0, or unaligned ptrs).
                for (int32_t step_off = 0; step_off < k_rem; step_off += 512) {
                    const int32_t k_local = step_off + lane * 16;
                    if (k_local >= k_rem) break;
                    const int32_t k_off = k_base + k_local;
                    const int32_t kb = k_off >> 4;
                    const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_local);

                    uint64_t packed_rows[RowsPerWarp];
                    uint8_t bs_vals[RowsPerWarp];
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        if (w_rows[r] != nullptr && k_off + 16 <= K) {
                            packed_rows[r] = qwen_moe_nvfp4::ld_nvfp4_u64_pol<true>(w_rows[r] + (kb << 3), pol);
                            bs_vals[r] = __ldg(bs_rows[r] + kb);
                        } else {
                            packed_rows[r] = 0ull;
                            bs_vals[r] = 0u;
                        }
                    }
                    float sf_vals[RowsPerWarp];
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        sf_vals[r] = (w_rows[r] != nullptr && k_off + 16 <= K)
                            ? (qwen_moe_nvfp4::e4m3_to_f32(bs_vals[r]) * 32.0f)
                            : 0.0f;
                    }
                    #pragma unroll
                    for (int t = 0; t < MaxM; ++t) {
                        if (t >= M) break;
                        uint32_t x_h2[8];
                        qwen_moe_nvfp4::load_x16_h2_smem(&s_x[t][s_off], x_h2);
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            if (w_rows[r] == nullptr || k_off + 16 > K) continue;
                            qwen_moe_nvfp4::nvfp4_dot16_hfma2_regs(
                                static_cast<uint32_t>(packed_rows[r]),
                                static_cast<uint32_t>(packed_rows[r] >> 32),
                                sf_vals[r], x_h2, acc[t][r]);
                        }
                    }
                }
            }
        }
        if (k_base + kChunk < K) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int32_t nr = n_base + r;
        if (nr >= N) break;
        const float rgs = (lane == 0) ? __ldg(row_gs + nr) : 0.0f;
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t >= M) break;
            const float sum = qwen::warp_sum(acc[t][r]);
            if (lane == 0) {
                const float val = sum * rgs;
                const int64_t out_off = static_cast<int64_t>(t) * N + nr;
                if constexpr (OutIsFp32) {
                    static_cast<float*>(output)[out_off] = val;
                } else {
                    static_cast<uint16_t*>(output)[out_off] = qwen::f32_to_bf16(val);
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Small-M (5 <= M <= 16) FP16 Tensor-Core NVFP4 GEMM & shared helpers.
// Zero activation quantization, zero B-SMEM: BF16 activations are clamped and
// staged to FP16 SMEM once (row stride = kBK + 8 -> 4 banks/row -> zero bank
// conflicts on ldmatrix.x4), while NVFP4 E2M1 weights are loaded via coalesced
// 16B uint4 streams (64B/row = 128 elems per warp-quad) and dequantized in
// registers (SM120a cvt.rn.f16x2.e2m1x2 + __hmul2(E4M3 sf)) directly into
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 B fragments.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t bf16x2_to_fp16x2_clamped(uint32_t bf2) {
    const float f0 = fmaxf(-65504.0f, fminf(65504.0f, __uint_as_float((bf2 & 0xFFFFu) << 16)));
    const float f1 = fmaxf(-65504.0f, fminf(65504.0f, __uint_as_float(bf2 & 0xFFFF0000u)));
    const __half2 h2 = __floats2half2_rn(f0, f1);
    uint32_t out;
    std::memcpy(&out, &h2, sizeof(out));
    return out;
}

template <int32_t kThreads, int32_t kRowStride>
__device__ __forceinline__ void stage_x_bf16_to_f16_smem(
    const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__ sA_base,
    int32_t M,
    int32_t k_base,
    int32_t k_rem,
    int32_t K,
    int32_t tid
) {
    const int32_t n8 = k_rem >> 3;
    const int32_t total_u4 = M * n8;
    for (int32_t idx = tid; idx < total_u4; idx += kThreads) {
        const int32_t t = idx / n8;
        const int32_t c8 = idx - t * n8;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<int64_t>(t) * K + k_base + (c8 << 3)));
        const uint4 conv = make_uint4(
            bf16x2_to_fp16x2_clamped(raw.x),
            bf16x2_to_fp16x2_clamped(raw.y),
            bf16x2_to_fp16x2_clamped(raw.z),
            bf16x2_to_fp16x2_clamped(raw.w));
        *reinterpret_cast<uint4*>(sA_base + t * kRowStride + (c8 << 3)) = conv;
    }
}

__device__ __forceinline__ void nvfp4_f16tc_decode_2blocks(
    uint4 ws,
    uint32_t bss,
    int32_t tg,
    uint32_t (&b0_frag)[2],
    uint32_t (&b1_frag)[2]
) {
    __half2 sf0_h2, sf1_h2;
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw sf_raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(bss), __NV_E4M3);
    const __half2 sf_h2 = *reinterpret_cast<const __half2*>(&sf_raw);
    sf0_h2 = __low2half2(sf_h2);
    sf1_h2 = __high2half2(sf_h2);
#else
    const float2 sf_f2 = qwen_moe_nvfp4::e4m3x2_to_f32x2(static_cast<uint16_t>(bss));
    sf0_h2 = __float2half2_rn(sf_f2.x);
    sf1_h2 = __float2half2_rn(sf_f2.y);
#endif
    const uint32_t shift_bits = static_cast<uint32_t>(tg << 3);
    const uint32_t p0 = (ws.x >> shift_bits) & 0xFFu;
    const uint32_t p1 = (ws.y >> shift_bits) & 0xFFu;
    const uint32_t p2 = (ws.z >> shift_bits) & 0xFFu;
    const uint32_t p3 = (ws.w >> shift_bits) & 0xFFu;
#if QWEN_NVFP4_SM120A_HW
    const uint32_t packed4 = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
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
    const __half2 s0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sf0_h2);
    const __half2 s1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sf0_h2);
    const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sf1_h2);
    const __half2 s3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), sf1_h2);
    std::memcpy(&b0_frag[0], &s0, 4);
    std::memcpy(&b0_frag[1], &s1, 4);
    std::memcpy(&b1_frag[0], &s2, 4);
    std::memcpy(&b1_frag[1], &s3, 4);
#else
    const float2 f0 = qwen_moe_nvfp4::e2m1_decode_pair(static_cast<uint8_t>(p0));
    const float2 f1 = qwen_moe_nvfp4::e2m1_decode_pair(static_cast<uint8_t>(p1));
    const float2 f2 = qwen_moe_nvfp4::e2m1_decode_pair(static_cast<uint8_t>(p2));
    const float2 f3 = qwen_moe_nvfp4::e2m1_decode_pair(static_cast<uint8_t>(p3));
    const __half2 s0 = __hmul2(__floats2half2_rn(f0.x, f0.y), sf0_h2);
    const __half2 s1 = __hmul2(__floats2half2_rn(f1.x, f1.y), sf0_h2);
    const __half2 s2 = __hmul2(__floats2half2_rn(f2.x, f2.y), sf1_h2);
    const __half2 s3 = __hmul2(__floats2half2_rn(f3.x, f3.y), sf1_h2);
    std::memcpy(&b0_frag[0], &s0, 4);
    std::memcpy(&b0_frag[1], &s1, 4);
    std::memcpy(&b1_frag[0], &s2, 4);
    std::memcpy(&b1_frag[1], &s3, 4);
#endif
}

template <int32_t MaxM, int32_t kNAtoms, int32_t kRowStride>
__device__ __forceinline__ void nvfp4_f16tc_mma_chunk128(
    const uint16_t* __restrict__ sA_base,
    const uint16_t* __restrict__ sZero,
    int32_t M,
    int32_t s_k_base,
    const uint4 (&wq)[kNAtoms],
    const uint16_t (&bsq)[kNAtoms],
    int32_t lane,
    float (&acc)[kNAtoms][4]
) {
    static_assert((MaxM & (MaxM - 1)) == 0 && MaxM <= 16, "MaxM must be power of 2 <= 16");
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t ar = lane & 15;
    const int32_t a_col_lane = (lane >> 4) * 8;
    const bool a_valid = (ar < M);
    const int32_t a_row_off = a_valid ? ((ar & (MaxM - 1)) * kRowStride) : 0;

    #pragma unroll
    for (int32_t src = 0; src < 4; ++src) {
        const int32_t k0 = s_k_base + (src << 5) + a_col_lane;
        uint32_t a_frag0[4];
        sm120_attn::ldmatrix_x4(a_valid ? (sA_base + a_row_off + k0) : sZero, a_frag0);

        const int32_t lane_src = (gid << 2) | src;
        uint32_t b0_frag[kNAtoms][2];
        uint32_t b1_frag[kNAtoms][2];
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            uint4 ws;
            ws.x = __shfl_sync(0xFFFFFFFFu, wq[a].x, lane_src);
            ws.y = __shfl_sync(0xFFFFFFFFu, wq[a].y, lane_src);
            ws.z = __shfl_sync(0xFFFFFFFFu, wq[a].z, lane_src);
            ws.w = __shfl_sync(0xFFFFFFFFu, wq[a].w, lane_src);
            const uint32_t bss = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(bsq[a]), lane_src);
            nvfp4_f16tc_decode_2blocks(ws, bss, tg, b0_frag[a], b1_frag[a]);
        }

        const int32_t k1 = k0 + 16;
        uint32_t a_frag1[4];
        sm120_attn::ldmatrix_x4(a_valid ? (sA_base + a_row_off + k1) : sZero, a_frag1);

        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            sm120_attn::mma_m16n8k16(a_frag0, b0_frag[a], acc[a], static_cast<__half*>(nullptr));
        }
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            sm120_attn::mma_m16n8k16(a_frag1, b1_frag[a], acc[a], static_cast<__half*>(nullptr));
        }
    }
}

// Division-free BF16->FP16 SMEM staging for power-of-2 kBK (kBK in {128,256,512,1024,2048}).
template <int32_t kThreads, int32_t kRowStride, int32_t kBK>
__device__ __forceinline__ void stage_x_bf16_to_f16_smem_pow2(
    const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__ sA_base,
    int32_t M,
    int32_t k_base,
    int32_t K,
    int32_t tid
) {
    static_assert((kBK & (kBK - 1)) == 0 && kBK >= 128, "kBK must be power-of-2 >= 128");
    constexpr int32_t kN8 = kBK >> 3;
    constexpr int32_t kLog2N8 = (kN8 == 16) ? 4 : (kN8 == 32) ? 5 : (kN8 == 64) ? 6 : (kN8 == 128) ? 7 : 8;
    const int32_t total_u4 = M << kLog2N8;
    for (int32_t idx = tid; idx < total_u4; idx += kThreads) {
        const int32_t t = idx >> kLog2N8;
        const int32_t c8 = idx & (kN8 - 1);
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<int64_t>(t) * K + k_base + (c8 << 3)));
        const uint4 conv = make_uint4(
            bf16x2_to_fp16x2_clamped(raw.x),
            bf16x2_to_fp16x2_clamped(raw.y),
            bf16x2_to_fp16x2_clamped(raw.z),
            bf16x2_to_fp16x2_clamped(raw.w));
        *reinterpret_cast<uint4*>(sA_base + t * kRowStride + (c8 << 3)) = conv;
    }
}

// Decode 4 pre-transposed E2M1 bytes (packed4 = {b0, b1, b2, b3}) and paired E4M3 scales
// into mma.m16n8k16 B fragments. Bit-identical to nvfp4_f16tc_decode_2blocks.
__device__ __forceinline__ void nvfp4_f16tc_decode_packed4(
    uint32_t packed4,
    uint16_t bss,
    uint32_t (&b0_frag)[2],
    uint32_t (&b1_frag)[2]
) {
    __half2 sf0_h2, sf1_h2;
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw sf_raw = __nv_cvt_fp8x2_to_halfraw2(bss, __NV_E4M3);
    const __half2 sf_h2 = *reinterpret_cast<const __half2*>(&sf_raw);
    sf0_h2 = __low2half2(sf_h2);
    sf1_h2 = __high2half2(sf_h2);
#else
    const float2 sf_f2 = qwen_moe_nvfp4::e4m3x2_to_f32x2(bss);
    sf0_h2 = __float2half2_rn(sf_f2.x);
    sf1_h2 = __float2half2_rn(sf_f2.y);
#endif
#if QWEN_NVFP4_SM120A_HW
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
    const __half2 s0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sf0_h2);
    const __half2 s1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sf0_h2);
    const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sf1_h2);
    const __half2 s3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), sf1_h2);
    std::memcpy(&b0_frag[0], &s0, 4);
    std::memcpy(&b0_frag[1], &s1, 4);
    std::memcpy(&b1_frag[0], &s2, 4);
    std::memcpy(&b1_frag[1], &s3, 4);
#else
    const float2 f0 = qwen_moe_nvfp4::e2m1_decode_pair(static_cast<uint8_t>(packed4 & 0xFFu));
    const float2 f1 = qwen_moe_nvfp4::e2m1_decode_pair(static_cast<uint8_t>((packed4 >> 8) & 0xFFu));
    const float2 f2 = qwen_moe_nvfp4::e2m1_decode_pair(static_cast<uint8_t>((packed4 >> 16) & 0xFFu));
    const float2 f3 = qwen_moe_nvfp4::e2m1_decode_pair(static_cast<uint8_t>((packed4 >> 24) & 0xFFu));
    const __half2 s0 = __hmul2(__floats2half2_rn(f0.x, f0.y), sf0_h2);
    const __half2 s1 = __hmul2(__floats2half2_rn(f1.x, f1.y), sf0_h2);
    const __half2 s2 = __hmul2(__floats2half2_rn(f2.x, f2.y), sf1_h2);
    const __half2 s3 = __hmul2(__floats2half2_rn(f3.x, f3.y), sf1_h2);
    std::memcpy(&b0_frag[0], &s0, 4);
    std::memcpy(&b0_frag[1], &s1, 4);
    std::memcpy(&b1_frag[0], &s2, 4);
    std::memcpy(&b1_frag[1], &s3, 4);
#endif
}

// Optimized Sprint 33 chunk-128 FP16-TC MMA: replaces 20 MIO SHFL.IDX + 44 shift/mask/OR ops
// per atom with a bit-exact 4x4 __byte_perm + 3-SHFL.BFLY weight transpose + 2-SHFL scale
// broadcast (5 SHFLs vs 20 SHFLs = 4x MIO pipe reduction), freeing LSU/MIO for ldmatrix.
template <int32_t MaxM, int32_t kNAtoms, int32_t kRowStride>
__device__ __forceinline__ void nvfp4_f16tc_mma_chunk128_opt(
    const uint16_t* __restrict__ sA_base,
    const uint16_t* __restrict__ sZero,
    int32_t M,
    int32_t s_k_base,
    const uint4 (&wq)[kNAtoms],
    const uint16_t (&bsq)[kNAtoms],
    int32_t lane,
    float (&acc)[kNAtoms][4]
) {
    static_assert((MaxM & (MaxM - 1)) == 0 && MaxM <= 16, "MaxM must be power of 2 <= 16");
    const int32_t tg = lane & 3;
    const int32_t b0 = tg & 1;
    const int32_t b1 = tg >> 1;
    const int32_t ar = lane & 15;
    const int32_t a_col_lane = (lane >> 4) * 8;
    const bool a_valid = (ar < M);
    const int32_t a_row_off = a_valid ? ((ar & (MaxM - 1)) * kRowStride) : 0;

    uint32_t p[kNAtoms][4];
    uint32_t bs01[kNAtoms];
    uint32_t bs23[kNAtoms];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        // Local 4x4 byte transpose of 16B weight vector via 8 PRMT instructions.
        const uint32_t ab0 = __byte_perm(wq[a].x, wq[a].y, 0x5140u);
        const uint32_t ab2 = __byte_perm(wq[a].x, wq[a].y, 0x7362u);
        const uint32_t cd0 = __byte_perm(wq[a].z, wq[a].w, 0x5140u);
        const uint32_t cd2 = __byte_perm(wq[a].z, wq[a].w, 0x7362u);
        const uint32_t t0 = __byte_perm(ab0, cd0, 0x5410u);
        const uint32_t t1 = __byte_perm(ab0, cd0, 0x7632u);
        const uint32_t t2 = __byte_perm(ab2, cd2, 0x5410u);
        const uint32_t t3 = __byte_perm(ab2, cd2, 0x7632u);

        // Pre-butterfly route s_k = t_{k ^ tg} so XOR-shuffle delivers t_{tg} from src = k ^ tg.
        const uint32_t u0 = b0 ? t1 : t0;
        const uint32_t u1 = b0 ? t0 : t1;
        const uint32_t u2 = b0 ? t3 : t2;
        const uint32_t u3 = b0 ? t2 : t3;
        const uint32_t s0 = b1 ? u2 : u0;
        const uint32_t s1 = b1 ? u3 : u1;
        const uint32_t s2 = b1 ? u0 : u2;
        const uint32_t s3 = b1 ? u1 : u3;

        const uint32_t r0 = s0;
        const uint32_t r1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
        const uint32_t r2 = __shfl_xor_sync(0xFFFFFFFFu, s2, 2);
        const uint32_t r3 = __shfl_xor_sync(0xFFFFFFFFu, s3, 3);

        // Post-butterfly order p[src] = data from lane src (0..3).
        const uint32_t v0 = b0 ? r1 : r0;
        const uint32_t v1 = b0 ? r0 : r1;
        const uint32_t v2 = b0 ? r3 : r2;
        const uint32_t v3 = b0 ? r2 : r3;
        p[a][0] = b1 ? v2 : v0;
        p[a][1] = b1 ? v3 : v1;
        p[a][2] = b1 ? v0 : v2;
        p[a][3] = b1 ? v1 : v3;

        // Gather all 4 quad lanes' uint16_t E4M3x2 block scales in 2 XOR-shuffles.
        const uint32_t bs_self = static_cast<uint32_t>(bsq[a]);
        const uint32_t bs_x1 = __shfl_xor_sync(0xFFFFFFFFu, bs_self, 1);
        const uint32_t bs_lo = b0 ? bs_x1 : bs_self;
        const uint32_t bs_hi = b0 ? bs_self : bs_x1;
        const uint32_t bs_pair_self = bs_lo | (bs_hi << 16);
        const uint32_t bs_pair_other = __shfl_xor_sync(0xFFFFFFFFu, bs_pair_self, 2);
        bs01[a] = b1 ? bs_pair_other : bs_pair_self;
        bs23[a] = b1 ? bs_pair_self : bs_pair_other;
    }

    #pragma unroll
    for (int32_t src = 0; src < 4; ++src) {
        const int32_t k0 = s_k_base + (src << 5) + a_col_lane;
        uint32_t a_frag0[4];
        sm120_attn::ldmatrix_x4(a_valid ? (sA_base + a_row_off + k0) : sZero, a_frag0);

        uint32_t b0_frag[kNAtoms][2];
        uint32_t b1_frag[kNAtoms][2];
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            const uint16_t bss = (src == 0)
                ? static_cast<uint16_t>(bs01[a] & 0xFFFFu)
                : ((src == 1)
                    ? static_cast<uint16_t>(bs01[a] >> 16)
                    : ((src == 2)
                        ? static_cast<uint16_t>(bs23[a] & 0xFFFFu)
                        : static_cast<uint16_t>(bs23[a] >> 16)));
            nvfp4_f16tc_decode_packed4(p[a][src], bss, b0_frag[a], b1_frag[a]);
        }

        const int32_t k1 = k0 + 16;
        uint32_t a_frag1[4];
        sm120_attn::ldmatrix_x4(a_valid ? (sA_base + a_row_off + k1) : sZero, a_frag1);

        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            sm120_attn::mma_m16n8k16(a_frag0, b0_frag[a], acc[a], static_cast<__half*>(nullptr));
        }
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            sm120_attn::mma_m16n8k16(a_frag1, b1_frag[a], acc[a], static_cast<__half*>(nullptr));
        }
    }
}

// Persistent-X FullK <= 2048 specialization for 5 <= M <= 8:
// Stages all M x K (<= 8 x 2048) FP16 activations ONCE into static SMEM
// (sA[8][2056] = 32,896 B + sZero[8] = 32,912 B <= 48 KiB), eliminating all
// double-buffering and all in-loop __syncthreads() across the entire K loop.
template <int32_t MaxM, int32_t kWarpN, int32_t kWarpK, int32_t kNAtoms, bool OutIsFp32>
__global__ void __launch_bounds__(128) gemm_nvfp4_smallm_f16tc_fullk_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    static_assert(MaxM == 8, "gemm_nvfp4_smallm_f16tc_fullk_kernel requires MaxM == 8");
    static_assert(kWarpN * kWarpK == 4, "gemm_nvfp4_smallm_f16tc_fullk_kernel uses 4 warps (128 threads)");
    constexpr int32_t kMaxK = 2048;
    constexpr int32_t kRowStride = kMaxK + 8; // 2056 halfs -> 16B aligned, 4-bank row offset (0 bank conflicts)
    constexpr int32_t kBN = kWarpN * kNAtoms * 8;
    constexpr int32_t kStepK = kWarpK * 128;
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");

    union alignas(16) SharedBuf {
        struct {
            uint16_t sA[MaxM][kRowStride];
            uint16_t sZero[8];
        } a;
        float s_red[kWarpN][kWarpK][MaxM][kNAtoms * 8];
    };
    static_assert(sizeof(SharedBuf) <= 49152, "gemm_nvfp4_smallm_f16tc_fullk_kernel SMEM exceeds 48 KiB");
    __shared__ SharedBuf smem;

    qwen::qwen_pdl_wait();

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_n = warp / kWarpK;
    const int32_t warp_k = warp - warp_n * kWarpK;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;

    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * MaxM;
    const int32_t m_tile = min(MaxM, M - m_base);
    if (m_tile <= 0) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const uint16_t* x_tile = x_bf16 + static_cast<int64_t>(m_base) * K;

    const int32_t n_warp = static_cast<int32_t>(blockIdx.x) * kBN + warp_n * (kNAtoms * 8);
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const bool evict_w = (gridDim.y == 1);
    const uint64_t pol = evict_w ? qwen::moe_ptx::l2_evict_first_policy() : 0ull;

    const uint8_t* w_row_ptr[kNAtoms];
    const uint8_t* bs_row_ptr[kNAtoms];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t nr = n_warp + a * 8 + gid;
        if (nr < N) {
            w_row_ptr[a] = w_fp4 + static_cast<int64_t>(nr) * k_half + (tg << 4);
            bs_row_ptr[a] = w_block_sc + static_cast<int64_t>(nr) * k_blocks + (tg << 1);
        } else {
            w_row_ptr[a] = nullptr;
            bs_row_ptr[a] = nullptr;
        }
    }

    auto prefetch_weights = [&](int32_t k_abs, uint4 (&wq)[kNAtoms], uint16_t (&bsq)[kNAtoms]) {
        const bool in_k = (k_abs < K);
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            if (in_k && w_row_ptr[a] != nullptr) {
                if (evict_w) {
                    wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_row_ptr[a] + (k_abs >> 1), pol);
                } else {
                    wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<false>(w_row_ptr[a] + (k_abs >> 1), 0ull);
                }
                bsq[a] = __ldg(reinterpret_cast<const uint16_t*>(bs_row_ptr[a] + (k_abs >> 4)));
            } else {
                wq[a] = make_uint4(0u, 0u, 0u, 0u);
                bsq[a] = 0u;
            }
        }
    };

    if (tid < 8) {
        smem.a.sZero[tid] = 0u;
    }

    // Stage all M x K activations ONCE (division-free fast path for K == 2048).
    if (K == kMaxK) {
        const int32_t total_u4 = m_tile << 8;
        for (int32_t idx = tid; idx < total_u4; idx += 128) {
            const int32_t t = idx >> 8;
            const int32_t c8 = idx & 255;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                x_tile + static_cast<int64_t>(t) * kMaxK + (c8 << 3)));
            const uint4 conv = make_uint4(
                bf16x2_to_fp16x2_clamped(raw.x),
                bf16x2_to_fp16x2_clamped(raw.y),
                bf16x2_to_fp16x2_clamped(raw.z),
                bf16x2_to_fp16x2_clamped(raw.w));
            *reinterpret_cast<uint4*>(&smem.a.sA[t][c8 << 3]) = conv;
        }
    } else {
        stage_x_bf16_to_f16_smem<128, kRowStride>(x_tile, &smem.a.sA[0][0], m_tile, 0, K, K, tid);
    }

    uint4 wq_cur[kNAtoms];
    uint16_t bsq_cur[kNAtoms];
    prefetch_weights(warp_k * 128, wq_cur, bsq_cur);
    __syncthreads();

    float acc[kNAtoms][4];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        acc[a][0] = 0.0f;
        acc[a][1] = 0.0f;
        acc[a][2] = 0.0f;
        acc[a][3] = 0.0f;
    }

    // Zero in-loop __syncthreads(): software-pipeline uint4 weight loads across all K/128 chunks.
    for (int32_t k_abs = warp_k * 128; k_abs < K; k_abs += kStepK) {
        const int32_t k_next = k_abs + kStepK;
        const bool has_next = (k_next < K);

        uint4 wq_nxt[kNAtoms];
        uint16_t bsq_nxt[kNAtoms];
        if (has_next) {
            prefetch_weights(k_next, wq_nxt, bsq_nxt);
        }

        nvfp4_f16tc_mma_chunk128<MaxM, kNAtoms, kRowStride>(
            &smem.a.sA[0][0], smem.a.sZero, m_tile, k_abs, wq_cur, bsq_cur, lane, acc);

        if (has_next) {
            #pragma unroll
            for (int32_t a = 0; a < kNAtoms; ++a) {
                wq_cur[a] = wq_nxt[a];
                bsq_cur[a] = bsq_nxt[a];
            }
        }
    }

    auto store_out = [&](int32_t r, int32_t c, float v) {
        const int64_t out_off = static_cast<int64_t>(m_base + r) * N + c;
        if constexpr (OutIsFp32) {
            static_cast<float*>(output)[out_off] = v;
        } else {
            static_cast<uint16_t*>(output)[out_off] = qwen::f32_to_bf16(v);
        }
    };

    if constexpr (kWarpK == 1) {
        const int32_t r0 = gid;
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            const int32_t c0 = n_warp + a * 8 + (tg << 1);
            const int32_t c1 = c0 + 1;
            const float gs0 = (c0 < N) ? __ldg(row_gs + c0) : 0.0f;
            const float gs1 = (c1 < N) ? __ldg(row_gs + c1) : 0.0f;
            if (r0 < m_tile) {
                if (c0 < N) store_out(r0, c0, acc[a][0] * gs0);
                if (c1 < N) store_out(r0, c1, acc[a][1] * gs1);
            }
        }
    } else {
        __syncthreads();
        const int32_t r0 = gid;
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            const int32_t lc0 = a * 8 + (tg << 1);
            const int32_t lc1 = lc0 + 1;
            if (r0 < MaxM) {
                smem.s_red[warp_n][warp_k][r0][lc0] = acc[a][0];
                smem.s_red[warp_n][warp_k][r0][lc1] = acc[a][1];
            }
        }
        __syncthreads();
        if (warp_k == 0) {
            #pragma unroll
            for (int32_t a = 0; a < kNAtoms; ++a) {
                const int32_t lc0 = a * 8 + (tg << 1);
                const int32_t lc1 = lc0 + 1;
                const int32_t c0 = n_warp + lc0;
                const int32_t c1 = c0 + 1;
                const float gs0 = (c0 < N) ? __ldg(row_gs + c0) : 0.0f;
                const float gs1 = (c1 < N) ? __ldg(row_gs + c1) : 0.0f;
                if (r0 < m_tile) {
                    float s0 = smem.s_red[warp_n][0][r0][lc0];
                    float s1 = smem.s_red[warp_n][0][r0][lc1];
                    #pragma unroll
                    for (int32_t wk = 1; wk < kWarpK; ++wk) {
                        s0 += smem.s_red[warp_n][wk][r0][lc0];
                        s1 += smem.s_red[warp_n][wk][r0][lc1];
                    }
                    if (c0 < N) store_out(r0, c0, s0 * gs0);
                    if (c1 < N) store_out(r0, c1, s1 * gs1);
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

template <int32_t MaxM, int32_t kWarpN, int32_t kWarpK, int32_t kNAtoms, bool OutIsFp32, int32_t kChunksPerWarp = 1>
__global__ void __launch_bounds__(128) gemm_nvfp4_smallm_f16tc_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    static_assert(kWarpN * kWarpK == 4, "gemm_nvfp4_smallm_f16tc_kernel uses 4 warps (128 threads)");
    static_assert(kChunksPerWarp >= 1, "gemm_nvfp4_smallm_f16tc_kernel requires kChunksPerWarp >= 1");
    constexpr int32_t kBK = kWarpK * kChunksPerWarp * 128;
    constexpr int32_t kRowStride = kBK + 8;
    constexpr int32_t kBN = kWarpN * kNAtoms * 8;
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");

    union alignas(16) SharedBuf {
        struct {
            uint16_t sA[2][MaxM][kRowStride];
            uint16_t sZero[8];
        } a;
        float s_red[kWarpN][kWarpK][MaxM][kNAtoms * 8];
    };
    static_assert(sizeof(SharedBuf) <= 49152, "gemm_nvfp4_smallm_f16tc_kernel SMEM exceeds 48 KiB");
    __shared__ SharedBuf smem;

    qwen::qwen_pdl_wait();

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_n = warp / kWarpK;
    const int32_t warp_k = warp - warp_n * kWarpK;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;

    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * MaxM;
    const int32_t m_tile = min(MaxM, M - m_base);
    if (m_tile <= 0) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const uint16_t* x_tile = x_bf16 + static_cast<int64_t>(m_base) * K;

    const int32_t n_warp = static_cast<int32_t>(blockIdx.x) * kBN + warp_n * (kNAtoms * 8);
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const bool evict_w = (gridDim.y == 1);
    const uint64_t pol = evict_w ? qwen::moe_ptx::l2_evict_first_policy() : 0ull;

    const uint8_t* w_row_ptr[kNAtoms];
    const uint8_t* bs_row_ptr[kNAtoms];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t nr = n_warp + a * 8 + gid;
        if (nr < N) {
            w_row_ptr[a] = w_fp4 + static_cast<int64_t>(nr) * k_half + (tg << 4);
            bs_row_ptr[a] = w_block_sc + static_cast<int64_t>(nr) * k_blocks + (tg << 1);
        } else {
            w_row_ptr[a] = nullptr;
            bs_row_ptr[a] = nullptr;
        }
    }

    auto prefetch_weights = [&](int32_t k_abs, uint4 (&wq)[kNAtoms], uint16_t (&bsq)[kNAtoms]) {
        const bool in_k = (k_abs < K);
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            if (in_k && w_row_ptr[a] != nullptr) {
                if (evict_w) {
                    wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_row_ptr[a] + (k_abs >> 1), pol);
                } else {
                    wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<false>(w_row_ptr[a] + (k_abs >> 1), 0ull);
                }
                bsq[a] = __ldg(reinterpret_cast<const uint16_t*>(bs_row_ptr[a] + (k_abs >> 4)));
            } else {
                wq[a] = make_uint4(0u, 0u, 0u, 0u);
                bsq[a] = 0u;
            }
        }
    };

    if (tid < 8) {
        smem.a.sZero[tid] = 0u;
    }

    const int32_t num_steps = (K + kBK - 1) / kBK;
    uint4 wq_cur[kNAtoms];
    uint16_t bsq_cur[kNAtoms];
    stage_x_bf16_to_f16_smem<128, kRowStride>(x_tile, &smem.a.sA[0][0][0], m_tile, 0, min(kBK, K), K, tid);
    prefetch_weights(warp_k * 128, wq_cur, bsq_cur);
    __syncthreads();

    float acc[kNAtoms][4];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        acc[a][0] = 0.0f;
        acc[a][1] = 0.0f;
        acc[a][2] = 0.0f;
        acc[a][3] = 0.0f;
    }

    for (int32_t step = 0; step < num_steps; ++step) {
        const int32_t cur = step & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t k_base = step * kBK;
        const int32_t k_next = k_base + kBK;
        const bool has_next = (k_next < K);

        #pragma unroll
        for (int32_t c = 0; c < kChunksPerWarp; ++c) {
            const int32_t s_k_off = (c * kWarpK + warp_k) * 128;
            const int32_t k_cur = k_base + s_k_off;
            int32_t k_nxt_w = K;
            if constexpr (kChunksPerWarp > 1) {
                if (c + 1 < kChunksPerWarp) {
                    k_nxt_w = k_base + ((c + 1) * kWarpK + warp_k) * 128;
                } else if (has_next) {
                    k_nxt_w = k_next + warp_k * 128;
                }
            } else {
                if (has_next) {
                    k_nxt_w = k_next + warp_k * 128;
                }
            }
            const bool has_next_w = (k_nxt_w < K);

            uint4 wq_nxt[kNAtoms];
            uint16_t bsq_nxt[kNAtoms];
            if (has_next_w) {
                prefetch_weights(k_nxt_w, wq_nxt, bsq_nxt);
            }
            if (c == 0 && has_next) {
                stage_x_bf16_to_f16_smem<128, kRowStride>(
                    x_tile, &smem.a.sA[nxt][0][0], m_tile, k_next, min(kBK, K - k_next), K, tid);
            }

            if (k_cur < K) {
                nvfp4_f16tc_mma_chunk128<MaxM, kNAtoms, kRowStride>(
                    &smem.a.sA[cur][0][0], smem.a.sZero, m_tile, s_k_off, wq_cur, bsq_cur, lane, acc);
            }

            if (has_next_w) {
                #pragma unroll
                for (int32_t a = 0; a < kNAtoms; ++a) {
                    wq_cur[a] = wq_nxt[a];
                    bsq_cur[a] = bsq_nxt[a];
                }
            }
        }

        if (has_next) {
            __syncthreads();
        }
    }

    auto store_out = [&](int32_t r, int32_t c, float v) {
        const int64_t out_off = static_cast<int64_t>(m_base + r) * N + c;
        if constexpr (OutIsFp32) {
            static_cast<float*>(output)[out_off] = v;
        } else {
            static_cast<uint16_t*>(output)[out_off] = qwen::f32_to_bf16(v);
        }
    };

    if constexpr (kWarpK == 1) {
        const int32_t r0 = gid;
        const int32_t r1 = gid + 8;
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            const int32_t c0 = n_warp + a * 8 + (tg << 1);
            const int32_t c1 = c0 + 1;
            const float gs0 = (c0 < N) ? __ldg(row_gs + c0) : 0.0f;
            const float gs1 = (c1 < N) ? __ldg(row_gs + c1) : 0.0f;
            if (r0 < m_tile) {
                if (c0 < N) store_out(r0, c0, acc[a][0] * gs0);
                if (c1 < N) store_out(r0, c1, acc[a][1] * gs1);
            }
            if constexpr (MaxM > 8) {
                if (r1 < m_tile) {
                    if (c0 < N) store_out(r1, c0, acc[a][2] * gs0);
                    if (c1 < N) store_out(r1, c1, acc[a][3] * gs1);
                }
            }
        }
    } else {
        __syncthreads();
        const int32_t r0 = gid;
        const int32_t r1 = gid + 8;
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            const int32_t lc0 = a * 8 + (tg << 1);
            const int32_t lc1 = lc0 + 1;
            if (r0 < MaxM) {
                smem.s_red[warp_n][warp_k][r0][lc0] = acc[a][0];
                smem.s_red[warp_n][warp_k][r0][lc1] = acc[a][1];
            }
            if constexpr (MaxM > 8) {
                if (r1 < MaxM) {
                    smem.s_red[warp_n][warp_k][r1][lc0] = acc[a][2];
                    smem.s_red[warp_n][warp_k][r1][lc1] = acc[a][3];
                }
            }
        }
        __syncthreads();
        if (warp_k == 0) {
            #pragma unroll
            for (int32_t a = 0; a < kNAtoms; ++a) {
                const int32_t lc0 = a * 8 + (tg << 1);
                const int32_t lc1 = lc0 + 1;
                const int32_t c0 = n_warp + lc0;
                const int32_t c1 = c0 + 1;
                const float gs0 = (c0 < N) ? __ldg(row_gs + c0) : 0.0f;
                const float gs1 = (c1 < N) ? __ldg(row_gs + c1) : 0.0f;
                if (r0 < m_tile) {
                    float s0 = smem.s_red[warp_n][0][r0][lc0];
                    float s1 = smem.s_red[warp_n][0][r0][lc1];
                    #pragma unroll
                    for (int32_t wk = 1; wk < kWarpK; ++wk) {
                        s0 += smem.s_red[warp_n][wk][r0][lc0];
                        s1 += smem.s_red[warp_n][wk][r0][lc1];
                    }
                    if (c0 < N) store_out(r0, c0, s0 * gs0);
                    if (c1 < N) store_out(r0, c1, s1 * gs1);
                }
                if constexpr (MaxM > 8) {
                    if (r1 < m_tile) {
                        float s2 = smem.s_red[warp_n][0][r1][lc0];
                        float s3 = smem.s_red[warp_n][0][r1][lc1];
                        #pragma unroll
                        for (int32_t wk = 1; wk < kWarpK; ++wk) {
                            s2 += smem.s_red[warp_n][wk][r1][lc0];
                            s3 += smem.s_red[warp_n][wk][r1][lc1];
                        }
                        if (c0 < N) store_out(r1, c0, s2 * gs0);
                        if (c1 < N) store_out(r1, c1, s3 * gs1);
                    }
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Per-(device, stream) cached workspace for self-resetting Split-K turnstile
// small-M decode GEMM. Pre-allocates 1 MiB partials + 2048 counters on the
// first eager call so subsequent CUDA graph captures hit the cache with zero
// cudaMalloc/cudaMemset calls and zero race across concurrent streams.
inline bool acquire_dense_turnstile_ws(
    cudaStream_t stream,
    size_t req_part_bytes,
    size_t req_cnt_elems,
    float** out_part,
    int32_t** out_cnt
) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) return false;

    struct Slot {
        bool used = false;
        int dev = -1;
        cudaStream_t stream = nullptr;
        float* part_buf = nullptr;
        size_t part_bytes = 0;
        int32_t* done_cnt = nullptr;
        size_t cnt_elems = 0;
    };
    constexpr int kMaxSlots = 16;
    static std::mutex mu;
    static Slot slots[kMaxSlots];

    std::lock_guard<std::mutex> lock(mu);
    int idx = -1;
    int free_idx = -1;
    for (int i = 0; i < kMaxSlots; ++i) {
        if (slots[i].used && slots[i].dev == dev && slots[i].stream == stream) {
            idx = i;
            break;
        }
        if (!slots[i].used && free_idx < 0) free_idx = i;
    }

    if (idx >= 0 &&
        slots[idx].part_bytes >= req_part_bytes &&
        slots[idx].cnt_elems >= req_cnt_elems) {
        *out_part = slots[idx].part_buf;
        *out_cnt = slots[idx].done_cnt;
        return true;
    }

    // Never allocate or memset during CUDA graph capture.
    if (cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (idx < 0) {
        if (free_idx < 0) return false;
        idx = free_idx;
    }

    Slot& s = slots[idx];
    const size_t alloc_part = std::max<size_t>(req_part_bytes, 1024ull * 1024ull);
    const size_t alloc_cnt = std::max<size_t>(req_cnt_elems, 2048ull);

    if (s.used && (s.part_bytes < req_part_bytes || s.cnt_elems < req_cnt_elems)) {
        cudaStreamSynchronize(stream);
    }

    if (!s.part_buf || s.part_bytes < req_part_bytes) {
        float* new_part = nullptr;
        if (cudaMalloc(&new_part, alloc_part) != cudaSuccess) return false;
        if (s.part_buf) cudaFree(s.part_buf);
        s.part_buf = new_part;
        s.part_bytes = alloc_part;
    }
    if (!s.done_cnt || s.cnt_elems < req_cnt_elems) {
        int32_t* new_cnt = nullptr;
        if (cudaMalloc(&new_cnt, alloc_cnt * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMemsetAsync(new_cnt, 0, alloc_cnt * sizeof(int32_t), stream) != cudaSuccess) {
            cudaFree(new_cnt);
            return false;
        }
        if (s.done_cnt) cudaFree(s.done_cnt);
        s.done_cnt = new_cnt;
        s.cnt_elems = alloc_cnt;
    }

    s.used = true;
    s.dev = dev;
    s.stream = stream;
    *out_part = s.part_buf;
    *out_cnt = s.done_cnt;
    return true;
}

// Sprint 33B Decode Turnstile Split-K FP16-TC NVFP4 GEMM (for N <= 4096, K % 2048 == 0, M <= 8):
// Targets o_proj / out_proj (N=2048, K=4096, 40 launches/step):
// - kNAtoms=2 (16 cols/CTA -> 128 N-tiles) x SplitK=4 = 512 CTAs (2.72 CTAs/SM, 1.10x max/avg)
// - Single-buffered sA[8][1032] (16.16 KiB SMEM -> all 512 CTAs resident in 1 wave, 0 in-loop
//   __syncthreads() at K=4096 where k_per_split=1024!)
// - Pre-PDL step-0 weight prefetch (2.0 MB in flight across GPU vs 512 KB baseline = 4x MLP)
// - Streaming L1::no_allocate.L2::evict_first.L2::256B on BOTH w_fp4 and w_block_sc
// - 4x fewer MIO SHFLs via nvfp4_f16tc_mma_chunk128_opt
// - Self-resetting per-n_tile turnstile reduction in L2 (256 KiB part_buf, 100% CUDA-graph safe).
template <int32_t MaxM, int32_t kNAtoms, int32_t SplitK, bool OutIsFp32>
__global__ void __launch_bounds__(128) gemm_nvfp4_smallm_f16tc_turnstile_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    float* __restrict__ part_buf,
    int32_t* __restrict__ done_cnt,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t n_tiles
) {
    static_assert(MaxM == 8, "gemm_nvfp4_smallm_f16tc_turnstile_kernel requires MaxM == 8");
    static_assert(kNAtoms == 2, "gemm_nvfp4_smallm_f16tc_turnstile_kernel requires kNAtoms == 2");
    static_assert(SplitK == 4, "gemm_nvfp4_smallm_f16tc_turnstile_kernel requires SplitK == 4");
    constexpr int32_t kColsPerCta = kNAtoms * 8;  // 16
    constexpr int32_t kStageK = 1024;
    constexpr int32_t kRowStride = kStageK + 8;   // 1032 halfs -> 16B aligned, 0 bank conflicts
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");

    union alignas(16) SharedBuf {
        struct {
            uint16_t sA[MaxM][kRowStride];
            uint16_t sZero[8];
        } a;
        float s_red[4][MaxM][kColsPerCta];
    };
    static_assert(sizeof(SharedBuf) + sizeof(int32_t) <= 49152,
                  "gemm_nvfp4_smallm_f16tc_turnstile_kernel SMEM exceeds 48 KiB");
    __shared__ SharedBuf smem;
    __shared__ int32_t s_is_last;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t n_tile = static_cast<int32_t>(blockIdx.x);
    const int32_t split = static_cast<int32_t>(blockIdx.y);
    const int32_t n_base = n_tile * kColsPerCta;
    const int32_t k_per_split = K / SplitK;
    const int32_t k_start = split * k_per_split;
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    const uint8_t* w_row_ptr[kNAtoms];
    const uint8_t* bs_row_ptr[kNAtoms];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t nr = n_base + a * 8 + gid;
        if (nr < N) {
            w_row_ptr[a] = w_fp4 + static_cast<int64_t>(nr) * k_half + (tg << 4);
            bs_row_ptr[a] = w_block_sc + static_cast<int64_t>(nr) * k_blocks + (tg << 1);
        } else {
            w_row_ptr[a] = nullptr;
            bs_row_ptr[a] = nullptr;
        }
    }

    auto prefetch_w = [&](int32_t k_abs, uint4 (&wq)[kNAtoms], uint16_t (&bsq)[kNAtoms]) {
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            if (w_row_ptr[a] != nullptr) {
                wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_row_ptr[a] + (k_abs >> 1), pol);
                bsq[a] = ld_nvfp4_u16_pol<true>(bs_row_ptr[a] + (k_abs >> 4), pol);
            } else {
                wq[a] = make_uint4(0u, 0u, 0u, 0u);
                bsq[a] = 0u;
            }
        }
    };

    if (tid < 8) {
        smem.a.sZero[tid] = 0u;
    }

    // Prefetch read-only step-0 weights BEFORE qwen_pdl_wait() for PDL overlap.
    uint4 wq_cur[kNAtoms];
    uint16_t bsq_cur[kNAtoms];
    prefetch_w(k_start + warp * 128, wq_cur, bsq_cur);

    qwen::qwen_pdl_wait();

    float acc[kNAtoms][4];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        acc[a][0] = 0.0f;
        acc[a][1] = 0.0f;
        acc[a][2] = 0.0f;
        acc[a][3] = 0.0f;
    }

    // k_per_split is guaranteed a positive multiple of 512 (1024 at K=4096 -> 1 iter, 0 in-loop barriers).
    for (int32_t k_off = 0; k_off < k_per_split; k_off += kStageK) {
        const int32_t k_rem = min(kStageK, k_per_split - k_off);
        const bool has_next_stage = (k_off + kStageK < k_per_split);
        if (k_rem == kStageK) {
            stage_x_bf16_to_f16_smem_pow2<128, kRowStride, kStageK>(
                x_bf16, &smem.a.sA[0][0], M, k_start + k_off, K, tid);
        } else {
            stage_x_bf16_to_f16_smem_pow2<128, kRowStride, 512>(
                x_bf16, &smem.a.sA[0][0], M, k_start + k_off, K, tid);
        }
        __syncthreads();

        if (k_rem == kStageK) {
            uint4 wq_nxt[kNAtoms];
            uint16_t bsq_nxt[kNAtoms];
            prefetch_w(k_start + k_off + 512 + warp * 128, wq_nxt, bsq_nxt);
            nvfp4_f16tc_mma_chunk128_opt<MaxM, kNAtoms, kRowStride>(
                &smem.a.sA[0][0], smem.a.sZero, M, warp * 128, wq_cur, bsq_cur, lane, acc);
            if (has_next_stage) {
                prefetch_w(k_start + k_off + kStageK + warp * 128, wq_cur, bsq_cur);
            }
            nvfp4_f16tc_mma_chunk128_opt<MaxM, kNAtoms, kRowStride>(
                &smem.a.sA[0][0], smem.a.sZero, M, 512 + warp * 128, wq_nxt, bsq_nxt, lane, acc);
        } else {
            nvfp4_f16tc_mma_chunk128_opt<MaxM, kNAtoms, kRowStride>(
                &smem.a.sA[0][0], smem.a.sZero, M, warp * 128, wq_cur, bsq_cur, lane, acc);
        }

        if (has_next_stage) {
            __syncthreads();
        }
    }

    // Intra-CTA warp-K reduction into unioned SMEM.
    __syncthreads();
    const int32_t r0 = gid;
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t lc0 = a * 8 + (tg << 1);
        smem.s_red[warp][r0][lc0 + 0] = acc[a][0];
        smem.s_red[warp][r0][lc0 + 1] = acc[a][1];
    }
    __syncthreads();

    // Coalesced float4 write of this split's 16-col partial tile into L2-resident part_buf.
    // Layout: part_buf[((split * M + t) * n_tiles + n_tile) * 16 + c]
    const int32_t total_f4 = M * 4;
    if (tid < total_f4) {
        const int32_t t = tid >> 2;
        const int32_t c4 = (tid & 3) << 2;
        float4 v;
        v.x = (smem.s_red[0][t][c4 + 0] + smem.s_red[1][t][c4 + 0]) +
              (smem.s_red[2][t][c4 + 0] + smem.s_red[3][t][c4 + 0]);
        v.y = (smem.s_red[0][t][c4 + 1] + smem.s_red[1][t][c4 + 1]) +
              (smem.s_red[2][t][c4 + 1] + smem.s_red[3][t][c4 + 1]);
        v.z = (smem.s_red[0][t][c4 + 2] + smem.s_red[1][t][c4 + 2]) +
              (smem.s_red[2][t][c4 + 2] + smem.s_red[3][t][c4 + 2]);
        v.w = (smem.s_red[0][t][c4 + 3] + smem.s_red[1][t][c4 + 3]) +
              (smem.s_red[2][t][c4 + 3] + smem.s_red[3][t][c4 + 3]);
        const int64_t p_off = (static_cast<int64_t>(split * M + t) * n_tiles + n_tile) * kColsPerCta + c4;
        *reinterpret_cast<float4*>(part_buf + p_off) = v;
        __threadfence();
    }
    __syncthreads();

    // Self-resetting turnstile: last arriving split CTA reduces from L2 and writes final output.
    if (tid == 0) {
        const int32_t arrived = atomicAdd(&done_cnt[n_tile], 1) + 1;
        s_is_last = (arrived == SplitK) ? 1 : 0;
        if (arrived == SplitK) {
            done_cnt[n_tile] = 0;
        }
    }
    __syncthreads();

    if (s_is_last != 0) {
        __threadfence();
        const int32_t total_pairs = M * 8;
        if (tid < total_pairs) {
            const int32_t t = tid >> 3;
            const int32_t c_loc = (tid & 7) << 1;
            const int32_t c_abs = n_base + c_loc;
            if (c_abs < N) {
                float s0 = 0.0f;
                float s1 = 0.0f;
                #pragma unroll
                for (int32_t sp = 0; sp < SplitK; ++sp) {
                    const int64_t p_off = (static_cast<int64_t>(sp * M + t) * n_tiles + n_tile) * kColsPerCta + c_loc;
                    const float2 p = ld_f2_cg(part_buf + p_off);
                    s0 += p.x;
                    s1 += p.y;
                }
                const float gs0 = __ldg(row_gs + c_abs);
                const bool has_c1 = (c_abs + 1 < N);
                const float gs1 = has_c1 ? __ldg(row_gs + c_abs + 1) : 0.0f;
                const float v0 = s0 * gs0;
                const float v1 = s1 * gs1;
                const int64_t out_off = static_cast<int64_t>(t) * N + c_abs;
                if constexpr (OutIsFp32) {
                    float* g_out = static_cast<float*>(output);
                    if (has_c1 && ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(g_out) & 7u) == 0u)) {
                        *reinterpret_cast<float2*>(g_out + out_off) = make_float2(v0, v1);
                    } else {
                        g_out[out_off] = v0;
                        if (has_c1) g_out[out_off + 1] = v1;
                    }
                } else {
                    uint16_t* g_out = static_cast<uint16_t*>(output);
                    if (has_c1 && ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(g_out) & 3u) == 0u)) {
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(g_out + out_off) = *reinterpret_cast<const uint32_t*>(&b2);
                    } else {
                        g_out[out_off] = qwen::f32_to_bf16(v0);
                        if (has_c1) g_out[out_off + 1] = qwen::f32_to_bf16(v1);
                    }
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Sprint 33B High-MLP Small-M FP16-TC NVFP4 GEMM (for N >= 6144, M <= 8):
// Targets in_proj_qkvzab (N=12352, K=2048 -> 772 CTAs) & qkv_idx_proj (N=9856, K=2048 -> 616 CTAs):
// - kWarpN=1, kWarpK=4, kNAtoms=2 (kBN=16, kBK=512): eliminates 386-CTA (1.46x) tail wave,
//   doubles per-warp HBM MLP (1024 B/warp -> 3.0 MB in flight across GPU), halves K-loop barriers
//   (8 -> 4 at K=2048), and shares ldmatrix A fragments across 2 N-atoms.
// - Non-overlapping s_red (2 KiB; total SMEM 18.27 KiB -> 5 CTAs/SM on 100 KiB SM120) drops 1 epilogue barrier.
// - Pre-PDL step-0 weight prefetch, streaming L1::no_allocate.L2::evict_first.L2::256B on w_fp4 & w_block_sc,
//   division-free pow2 stage_x, 4x fewer MIO SHFLs, and vectorized BF16x2/float2 epilogue stores.
template <int32_t MaxM, int32_t kWarpN, int32_t kWarpK, int32_t kNAtoms, bool OutIsFp32>
__global__ void __launch_bounds__(128) gemm_nvfp4_smallm_f16tc_s33_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    static_assert(MaxM == 8, "gemm_nvfp4_smallm_f16tc_s33_kernel requires MaxM == 8");
    static_assert(kWarpN == 1 && kWarpK == 4 && kNAtoms == 2,
                  "gemm_nvfp4_smallm_f16tc_s33_kernel expects <8, 1, 4, 2>");
    constexpr int32_t kBK = kWarpK * 128;        // 512
    constexpr int32_t kRowStride = kBK + 8;      // 520 halfs (16B aligned, 0 bank conflicts)
    constexpr int32_t kBN = kNAtoms * 8;         // 16
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");

    struct alignas(16) SharedBuf {
        uint16_t sA[2][MaxM][kRowStride];
        uint16_t sZero[8];
        float s_red[kWarpK][MaxM][kBN];
    };
    static_assert(sizeof(SharedBuf) <= 49152, "gemm_nvfp4_smallm_f16tc_s33_kernel SMEM exceeds 48 KiB");
    __shared__ SharedBuf smem;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;

    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * MaxM;
    const int32_t m_tile = min(MaxM, M - m_base);
    if (m_tile <= 0) {
        qwen::qwen_pdl_wait();
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const bool evict_w = (gridDim.y == 1);
    const uint64_t pol = evict_w ? qwen::moe_ptx::l2_evict_first_policy() : 0ull;

    const uint8_t* w_row_ptr[kNAtoms];
    const uint8_t* bs_row_ptr[kNAtoms];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t nr = n_base + a * 8 + gid;
        if (nr < N) {
            w_row_ptr[a] = w_fp4 + static_cast<int64_t>(nr) * k_half + (tg << 4);
            bs_row_ptr[a] = w_block_sc + static_cast<int64_t>(nr) * k_blocks + (tg << 1);
        } else {
            w_row_ptr[a] = nullptr;
            bs_row_ptr[a] = nullptr;
        }
    }

    auto prefetch_weights = [&](int32_t k_abs, uint4 (&wq)[kNAtoms], uint16_t (&bsq)[kNAtoms]) {
        const bool in_k = (k_abs < K);
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            if (in_k && w_row_ptr[a] != nullptr) {
                if (evict_w) {
                    wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_row_ptr[a] + (k_abs >> 1), pol);
                    bsq[a] = ld_nvfp4_u16_pol<true>(bs_row_ptr[a] + (k_abs >> 4), pol);
                } else {
                    wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<false>(w_row_ptr[a] + (k_abs >> 1), 0ull);
                    bsq[a] = ld_nvfp4_u16_pol<false>(bs_row_ptr[a] + (k_abs >> 4), 0ull);
                }
            } else {
                wq[a] = make_uint4(0u, 0u, 0u, 0u);
                bsq[a] = 0u;
            }
        }
    };

    if (tid < 8) {
        smem.sZero[tid] = 0u;
    }

    // Issue read-only step-0 weight loads BEFORE qwen_pdl_wait() for PDL overlap.
    uint4 wq_cur[kNAtoms];
    uint16_t bsq_cur[kNAtoms];
    prefetch_weights(warp * 128, wq_cur, bsq_cur);

    qwen::qwen_pdl_wait();

    const uint16_t* x_tile = x_bf16 + static_cast<int64_t>(m_base) * K;
    const int32_t num_steps = (K + kBK - 1) / kBK;
    const int32_t k_rem0 = min(kBK, K);
    if (k_rem0 == kBK) {
        stage_x_bf16_to_f16_smem_pow2<128, kRowStride, kBK>(x_tile, &smem.sA[0][0][0], m_tile, 0, K, tid);
    } else {
        stage_x_bf16_to_f16_smem<128, kRowStride>(x_tile, &smem.sA[0][0][0], m_tile, 0, k_rem0, K, tid);
    }
    __syncthreads();

    float acc[kNAtoms][4];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        acc[a][0] = 0.0f;
        acc[a][1] = 0.0f;
        acc[a][2] = 0.0f;
        acc[a][3] = 0.0f;
    }

    for (int32_t step = 0; step < num_steps; ++step) {
        const int32_t cur = step & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t k_base = step * kBK;
        const int32_t k_next = k_base + kBK;
        const bool has_next = (k_next < K);
        const int32_t s_k_off = warp * 128;
        const int32_t k_cur = k_base + s_k_off;

        uint4 wq_nxt[kNAtoms];
        uint16_t bsq_nxt[kNAtoms];
        if (has_next) {
            prefetch_weights(k_next + s_k_off, wq_nxt, bsq_nxt);
            const int32_t k_rem_nxt = min(kBK, K - k_next);
            if (k_rem_nxt == kBK) {
                stage_x_bf16_to_f16_smem_pow2<128, kRowStride, kBK>(
                    x_tile, &smem.sA[nxt][0][0], m_tile, k_next, K, tid);
            } else {
                stage_x_bf16_to_f16_smem<128, kRowStride>(
                    x_tile, &smem.sA[nxt][0][0], m_tile, k_next, k_rem_nxt, K, tid);
            }
        }

        if (k_cur < K) {
            nvfp4_f16tc_mma_chunk128_opt<MaxM, kNAtoms, kRowStride>(
                &smem.sA[cur][0][0], smem.sZero, m_tile, s_k_off, wq_cur, bsq_cur, lane, acc);
        }

        if (has_next) {
            #pragma unroll
            for (int32_t a = 0; a < kNAtoms; ++a) {
                wq_cur[a] = wq_nxt[a];
                bsq_cur[a] = bsq_nxt[a];
            }
            __syncthreads();
        }
    }

    // Non-overlapping s_red: warps write immediately without an extra pre-write barrier.
    const int32_t r0 = gid;
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t lc0 = a * 8 + (tg << 1);
        smem.s_red[warp][r0][lc0 + 0] = acc[a][0];
        smem.s_red[warp][r0][lc0 + 1] = acc[a][1];
    }
    __syncthreads();

    if (warp == 0 && r0 < m_tile) {
        const bool out_even_n = ((N & 1) == 0);
        const int64_t row_off = static_cast<int64_t>(m_base + r0) * N;
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            const int32_t lc0 = a * 8 + (tg << 1);
            const int32_t c0 = n_base + lc0;
            const int32_t c1 = c0 + 1;
            if (c0 < N) {
                const float s0 = (smem.s_red[0][r0][lc0 + 0] + smem.s_red[1][r0][lc0 + 0]) +
                                 (smem.s_red[2][r0][lc0 + 0] + smem.s_red[3][r0][lc0 + 0]);
                const float s1 = (smem.s_red[0][r0][lc0 + 1] + smem.s_red[1][r0][lc0 + 1]) +
                                 (smem.s_red[2][r0][lc0 + 1] + smem.s_red[3][r0][lc0 + 1]);
                const float gs0 = __ldg(row_gs + c0);
                const bool has_c1 = (c1 < N);
                const float gs1 = has_c1 ? __ldg(row_gs + c1) : 0.0f;
                const float v0 = s0 * gs0;
                const float v1 = s1 * gs1;
                if constexpr (OutIsFp32) {
                    float* g_out = static_cast<float*>(output);
                    if (has_c1 && out_even_n && ((reinterpret_cast<uintptr_t>(g_out) & 7u) == 0u)) {
                        *reinterpret_cast<float2*>(g_out + row_off + c0) = make_float2(v0, v1);
                    } else {
                        g_out[row_off + c0] = v0;
                        if (has_c1) g_out[row_off + c1] = v1;
                    }
                } else {
                    uint16_t* g_out = static_cast<uint16_t*>(output);
                    if (has_c1 && out_even_n && ((reinterpret_cast<uintptr_t>(g_out) & 3u) == 0u)) {
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(g_out + row_off + c0) = *reinterpret_cast<const uint32_t*>(&b2);
                    } else {
                        g_out[row_off + c0] = qwen::f32_to_bf16(v0);
                        if (has_c1) g_out[row_off + c1] = qwen::f32_to_bf16(v1);
                    }
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

template <int32_t MaxM>
inline cudaError_t dispatch_nvfp4_smallm_f16tc_m(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    void* output,
    int32_t m,
    int32_t n,
    int32_t k,
    bool out_is_fp32,
    bool enable_pdl,
    cudaStream_t stream
) {
    const dim3 block(128);
    const unsigned int grid_y = static_cast<unsigned int>((m + MaxM - 1) / MaxM);
    if constexpr (MaxM == 8) {
        if (dense_s33_decode_enabled()) {
            // Sprint 33B Decode Path 1: N >= 6144 (in_proj_qkvzab N=12352, qkv_idx_proj N=9856, K=2048).
            // kBN=16 (<8,1,4,2>) eliminates 386-CTA tail wave (772/616 CTAs), doubles per-warp MLP,
            // halves K-loop barriers, uses pre-PDL weight prefetch + 4x fewer MIO SHFLs.
            if (n >= 6144 && k >= 512) {
                const dim3 grid(static_cast<unsigned int>((n + 15) / 16), grid_y);
                return out_is_fp32
                    ? qwen::dense_fp8::launch_dense_pdl_aware(
                          gemm_nvfp4_smallm_f16tc_s33_kernel<8, 1, 4, 2, true>, grid, block, 0, stream, enable_pdl,
                          x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
                    : qwen::dense_fp8::launch_dense_pdl_aware(
                          gemm_nvfp4_smallm_f16tc_s33_kernel<8, 1, 4, 2, false>, grid, block, 0, stream, enable_pdl,
                          x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
            }
            // Sprint 33B Decode Path 2: N <= 4096 && K >= 2048 && K % 2048 == 0 (o_proj/out_proj N=2048, K=4096).
            // Split-K=4 self-resetting turnstile (512 CTAs, single-buffered sA[8][1032], 0 in-loop barriers,
            // 2.0 MB in-flight HBM MLP, pre-PDL weight prefetch, 100% CUDA-graph safe).
            if (grid_y == 1 && n <= 4096 && k >= 2048 && (k % 2048) == 0) {
                constexpr int32_t kSplitK = 4;
                const int32_t n_tiles = (n + 15) / 16;
                const size_t req_part_bytes =
                    static_cast<size_t>(kSplitK) * static_cast<size_t>(m) *
                    static_cast<size_t>(n_tiles) * 16ull * sizeof(float);
                float* part_buf = nullptr;
                int32_t* done_cnt = nullptr;
                if (acquire_dense_turnstile_ws(
                        stream, req_part_bytes, static_cast<size_t>(n_tiles), &part_buf, &done_cnt)) {
                    const dim3 grid(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(kSplitK));
                    return out_is_fp32
                        ? qwen::dense_fp8::launch_dense_pdl_aware(
                              gemm_nvfp4_smallm_f16tc_turnstile_kernel<8, 2, kSplitK, true>, grid, block, 0, stream, enable_pdl,
                              x_bf16, w_fp4, w_block_sc, row_gs, part_buf, done_cnt, output, m, n, k, n_tiles)
                        : qwen::dense_fp8::launch_dense_pdl_aware(
                              gemm_nvfp4_smallm_f16tc_turnstile_kernel<8, 2, kSplitK, false>, grid, block, 0, stream, enable_pdl,
                              x_bf16, w_fp4, w_block_sc, row_gs, part_buf, done_cnt, output, m, n, k, n_tiles);
                }
            }
        }
        // For N >= 6144 (N = 12288, 6144, any K): 2-stage BK = 128 (4.3 KiB SMEM, ~51 regs ->
        // 6-8 CTAs/SM), kBN = 32 -> 384 CTAs at N = 12288 (2.04 CTAs/SM, all resident in 1 wave,
        // zero SMEM K-reduce). Avoids fullk's 32.9 KiB SMEM / 2-CTA-per-SM 192-CTA tail wave (188 + 4).
        if (n >= 6144) {
            const dim3 grid(static_cast<unsigned int>((n + 31) / 32), grid_y);
            return out_is_fp32
                ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<8, 4, 1, 1, true, 2>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
                : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<8, 4, 1, 1, false, 2>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
        }
        // Persistent-X FullK <= 2048 path ONLY for N < 6144 where CTA count <= 128 <= 188 SMs (0 tail wave).
        if (m >= 5 && m <= 8 && k <= 2048 && (k & 127) == 0) {
            if (n >= 3072) {
                const dim3 grid(static_cast<unsigned int>((n + 31) / 32), grid_y);
                return out_is_fp32
                    ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_fullk_kernel<8, 4, 1, 1, true>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
                    : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_fullk_kernel<8, 4, 1, 1, false>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
            }
            const dim3 grid(static_cast<unsigned int>((n + 15) / 16), grid_y);
            return out_is_fp32
                ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_fullk_kernel<8, 2, 2, 1, true>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
                : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_fullk_kernel<8, 2, 2, 1, false>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
        }
        // For N < 3072 && K > 2048 (N = 2048, K = 4096 o_proj / K = 6144 down_proj):
        // kBN = 8 -> 256 CTAs (1.36 CTAs/SM at 4+ CTAs/SM), kBK = 512 (8 K-stages at K = 4096).
        if (n < 3072 && k > 2048) {
            const dim3 grid(static_cast<unsigned int>((n + 7) / 8), grid_y);
            return out_is_fp32
                ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<8, 1, 4, 1, true, 1>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
                : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<8, 1, 4, 1, false, 1>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
        }
    }
    // For K > 2048 at MaxM == 8 (and for kWarpK == 1 configs), kChunks1 = 2 gives kBK = 256
    // (sA[2][8][264] = 8.4 KiB SMEM), halving K-loop barriers (32 -> 16 at K = 4096).
    constexpr int32_t kChunks1 = (MaxM == 8) ? 2 : 1;
    if (n >= 6144) {
        const dim3 grid(static_cast<unsigned int>((n + 63) / 64), grid_y);
        return out_is_fp32
            ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<MaxM, 4, 1, 2, true, kChunks1>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
            : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<MaxM, 4, 1, 2, false, kChunks1>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
    }
    if (n >= 3072) {
        const dim3 grid(static_cast<unsigned int>((n + 31) / 32), grid_y);
        return out_is_fp32
            ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<MaxM, 4, 1, 1, true, kChunks1>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
            : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<MaxM, 4, 1, 1, false, kChunks1>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
    }
    // For 1024 <= N < 3072 with K >= 512 (notably N=2048 o_proj/out_proj), kBN=16 (<MaxM,2,2,1>)
    // launches 128 CTAs = 1 single wave on 188-SM Blackwell with kBK=256 (sA[2][8][264] = 8.4 KiB).
    if (n >= 1024 && k >= 512) {
        const dim3 grid(static_cast<unsigned int>((n + 15) / 16), grid_y);
        return out_is_fp32
            ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<MaxM, 2, 2, 1, true>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
            : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<MaxM, 2, 2, 1, false>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
    }
    if (k >= 512) {
        const dim3 grid(static_cast<unsigned int>((n + 7) / 8), grid_y);
        return out_is_fp32
            ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<MaxM, 1, 4, 1, true>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
            : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<MaxM, 1, 4, 1, false>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
    }
    const dim3 grid(static_cast<unsigned int>((n + 31) / 32), grid_y);
    return out_is_fp32
        ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<MaxM, 4, 1, 1, true>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
        : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_smallm_f16tc_kernel<MaxM, 4, 1, 1, false>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
}

inline cudaError_t dispatch_nvfp4_smallm_f16tc(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    void* output,
    int32_t m,
    int32_t n,
    int32_t k,
    bool out_is_fp32,
    bool enable_pdl,
    cudaStream_t stream
) {
    if (m <= 8) {
        return dispatch_nvfp4_smallm_f16tc_m<8>(
            x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
    }
    return dispatch_nvfp4_smallm_f16tc_m<16>(
        x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
}

// Launch helpers reuse qwen::dense_fp8::launch_dense_pdl_aware.

template <int32_t RowsPerWarp>
inline cudaError_t dispatch_nvfp4_decode_mr_impl(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    void* output,
    int32_t m,
    int32_t n,
    int32_t k,
    bool out_is_fp32,
    bool enable_pdl,
    cudaStream_t stream
) {
    const dim3 block(128);
    const dim3 grid(static_cast<unsigned int>((n + 4 * RowsPerWarp - 1) / (4 * RowsPerWarp)));
    if (m == 1) {
        if (k <= 2048) {
            return out_is_fp32
                ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<1, RowsPerWarp, true, 2048>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
                : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<1, RowsPerWarp, false, 2048>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
        }
        return out_is_fp32
            ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<1, RowsPerWarp, true, 4096>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
            : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<1, RowsPerWarp, false, 4096>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
    } else if (m <= 4) {
        if (k > 1024 && k <= 2048) {
            return out_is_fp32
                ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<4, RowsPerWarp, true, 2048>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
                : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<4, RowsPerWarp, false, 2048>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
        }
        return out_is_fp32
            ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<4, RowsPerWarp, true>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
            : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<4, RowsPerWarp, false>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
    } else if (m <= 8) {
        // Stage full K=2048 in 1 chunk (8 * pad72(2048) * 2 = 36,864 B <= 48 KiB SMEM)
        // to eliminate the K-loop barrier; for K=4096 keep kChunk=1024 (18,432 B SMEM).
        if (k > 1024 && k <= 2048) {
            return out_is_fp32
                ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<8, RowsPerWarp, true, 2048>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
                : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<8, RowsPerWarp, false, 2048>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
        }
        return out_is_fp32
            ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<8, RowsPerWarp, true>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
            : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<8, RowsPerWarp, false>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
    } else {
        return out_is_fp32
            ? qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<16, RowsPerWarp, true>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k)
            : qwen::dense_fp8::launch_dense_pdl_aware(gemm_nvfp4_decode_mr_kernel<16, RowsPerWarp, false>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k);
    }
}

template <int32_t RowsPerWarp>
inline cudaError_t dispatch_nvfp4_decode_mr_rows(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    void* output,
    int32_t m,
    int32_t n,
    int32_t k,
    bool out_is_fp32,
    bool enable_pdl,
    cudaStream_t stream
) {
    // At M <= 4, qwen_gemm_moe.cpp dispatches RowsPerWarp=1 for N < 16384.
    // For M == 1 on 188-SM Blackwell, promote RowsPerWarp=1 to 2 for N >= 4096
    // (1,536 CTAs at N=12288 with half the register pressure of RowsPerWarp=4 ->
    // 2x occupancy + 2 concurrent uint4 streams per warp + 2x less SMEM staging
    // than RowsPerWarp=1) while keeping RowsPerWarp=1 for N < 4096 (e.g. N=2048).
    // For 2 <= M <= 4, promote to 4 for N >= 6144 and 2 for N >= 3072.
    // For 5 <= M <= 8 (MaxM=8), RowsPerWarp >= 4 holds >=32 FP32 accumulators +
    // >=4 uint4 weight regs and spills to local memory; demote to RowsPerWarp=2
    // for N >= 6144 (1,536 CTAs at N=12288, 768 CTAs at N=6144, 16 accs, 0 spills)
    // and RowsPerWarp=1 for N < 6144 (1,024 CTAs at N=4096, 512 CTAs at N=2048,
    // 8 accs, 0 spills).
    if (m >= 5 && m <= 32 &&
        (k & 127) == 0 &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u)) {
        return dispatch_nvfp4_smallm_f16tc(
            x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
    }
    if constexpr (RowsPerWarp == 1) {
        if (m == 1) {
            if (n >= 4096) {
                return dispatch_nvfp4_decode_mr_impl<2>(
                    x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
            }
        } else if (m <= 4) {
            if (n >= 6144) {
                return dispatch_nvfp4_decode_mr_impl<4>(
                    x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
            } else if (n >= 3072) {
                return dispatch_nvfp4_decode_mr_impl<2>(
                    x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
            }
        }
    } else if constexpr (RowsPerWarp == 4) {
        if (m > 4 && m <= 8) {
            if (n >= 6144) {
                return dispatch_nvfp4_decode_mr_impl<2>(
                    x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
            }
            return dispatch_nvfp4_decode_mr_impl<1>(
                x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
        } else if (m > 8) {
            return dispatch_nvfp4_decode_mr_impl<2>(
                x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
        }
    } else if constexpr (RowsPerWarp == 8) {
        if (m <= 4) {
            return dispatch_nvfp4_decode_mr_impl<4>(
                x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
        }
        return dispatch_nvfp4_decode_mr_impl<2>(
            x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
    }
    return dispatch_nvfp4_decode_mr_impl<RowsPerWarp>(
        x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32, enable_pdl, stream);
}

// ---------------------------------------------------------------------------
// NVFP4 Tensor-Core Prefill (M > 16) on SM120a.
// Helper PTX primitives for async operand/scale staging and conflict-free
// 64B-row XOR swizzling (BK=128).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cp_async_cg_16_saddr(
    uint32_t dst_saddr,
    const void* gmem_src
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(dst_saddr), "l"(gmem_src) : "memory");
#else
    (void)dst_saddr; (void)gmem_src;
#endif
}

__device__ __forceinline__ void cp_async_ca_8_saddr(
    uint32_t dst_saddr,
    const void* gmem_src
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(dst_saddr), "l"(gmem_src) : "memory");
#else
    (void)dst_saddr; (void)gmem_src;
#endif
}

__device__ __forceinline__ void cp_async_ca_4_saddr(
    uint32_t dst_saddr,
    const void* gmem_src
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :: "r"(dst_saddr), "l"(gmem_src) : "memory");
#else
    (void)dst_saddr; (void)gmem_src;
#endif
}

__device__ __forceinline__ void load_unaligned_16b_to_smem(
    uint32_t dst_saddr,
    const uint8_t* src
) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t w =
            static_cast<uint32_t>(__ldg(src + q * 4 + 0)) |
            (static_cast<uint32_t>(__ldg(src + q * 4 + 1)) << 8) |
            (static_cast<uint32_t>(__ldg(src + q * 4 + 2)) << 16) |
            (static_cast<uint32_t>(__ldg(src + q * 4 + 3)) << 24);
        qwen::moe_ptx::st_shared_u32(dst_saddr + static_cast<uint32_t>(q * 4), w);
    }
}

__device__ __forceinline__ void load_unaligned_8b_to_smem(
    uint32_t dst_saddr,
    const uint8_t* src
) {
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint32_t w =
            static_cast<uint32_t>(__ldg(src + q * 4 + 0)) |
            (static_cast<uint32_t>(__ldg(src + q * 4 + 1)) << 8) |
            (static_cast<uint32_t>(__ldg(src + q * 4 + 2)) << 16) |
            (static_cast<uint32_t>(__ldg(src + q * 4 + 3)) << 24);
        qwen::moe_ptx::st_shared_u32(dst_saddr + static_cast<uint32_t>(q * 4), w);
    }
}

__device__ __forceinline__ uint32_t load_unaligned_4b(const uint8_t* src) {
    return static_cast<uint32_t>(__ldg(src + 0)) |
           (static_cast<uint32_t>(__ldg(src + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(src + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(src + 3)) << 24);
}

// 16B chunk XOR swizzle for 64B rows (BK=128 FP4):
// Row stride = 64B (16 banks); XORing chunk index c in {0..3} with ((row >> 1) & 3)
// maps any 8 consecutive rows (m8n8 ldmatrix wavefront) onto all 32 distinct banks
// with zero padding bytes and zero bank conflicts.
__device__ __forceinline__ uint32_t tc_swiz64_off(int32_t row, int32_t c16_idx) {
    const int32_t swiz_c = c16_idx ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row << 6) + (swiz_c << 4));
}


// ---------------------------------------------------------------------------
// High-throughput SM120a NVFP4 Tensor-Core Prefill (BK = 128, K % 128 == 0).
// - Config (128, 128, 2): 36.5 KiB SMEM, 2 CTAs/SM, 4x2 warps (32x64/warp),
//   32 MMAs/warp/stage, 2-stage cp.async pipeline (zero blocking scale loads).
// - Config (64, 128, 3): 40.75 KiB SMEM, 2 CTAs/SM, 2x4 warps (32x32/warp),
//   16 MMAs/warp/stage, 3-stage cp.async pipeline for smaller M*N tile counts.
// - Both A and B loaded via ldmatrix.m8n8.x4; scales loaded asynchronously
//   via cp.async.ca.8; non-persistent grid eliminates tail wave imbalance.
// ---------------------------------------------------------------------------
template <bool OutIsFp32, int32_t kBM, int32_t kBN, int32_t kStages>
__global__ void __launch_bounds__(256, 2) gemm_nvfp4_tc_prefill_bk128_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_bs,
    const float* __restrict__ a_gs,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ w_gs,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    static_assert(kBM == 64 || kBM == 128, "kBM must be 64 or 128");
    static_assert(kBN == 128, "kBN must be 128");
    static_assert(kStages == 2 || kStages == 3, "kStages must be 2 or 3");

    constexpr int32_t kBK = 128;
    constexpr int32_t kRowBytes = 64;   // 128 E2M1 elems = 64 bytes
    constexpr int32_t kSfBytes = 8;     // 8 E4M3 block scales (2 x uint32)
    constexpr int32_t kWarpMAtoms = 2;
    constexpr int32_t kWarpsM = kBM / (16 * kWarpMAtoms);  // 128->4, 64->2
    constexpr int32_t kWarpsN = 8 / kWarpsM;               // 128->2, 64->4
    constexpr int32_t kWarpCols = kBN / kWarpsN;           // 128->64, 64->32
    constexpr int32_t kWarpNAtoms = kWarpCols / 8;         // 128->8, 64->4
    static_assert((kWarpNAtoms & 1) == 0, "kWarpNAtoms must be even for paired ldmatrix B");

    constexpr size_t kStageA = static_cast<size_t>(kBM) * kRowBytes;
    constexpr size_t kStageSfa = static_cast<size_t>(kBM) * kSfBytes;
    constexpr size_t kStageB = static_cast<size_t>(kBN) * kRowBytes;
    constexpr size_t kStageSfb = static_cast<size_t>(kBN) * kSfBytes;
    constexpr size_t kSmemBytes =
        static_cast<size_t>(kStages) * (kStageA + kStageSfa + kStageB + kStageSfb) +
        static_cast<size_t>(kBM) * sizeof(float);
    static_assert(kSmemBytes <= 49152, "gemm_nvfp4_tc_prefill_bk128 SMEM exceeds 48 KiB");

    qwen::moe_ptx::pdl_wait();

    __shared__ __align__(16) uint8_t smem_raw[kSmemBytes];

    constexpr uint32_t kOffA = 0u;
    constexpr uint32_t kOffSfa = static_cast<uint32_t>(kStages) * static_cast<uint32_t>(kStageA);
    constexpr uint32_t kOffB = kOffSfa + static_cast<uint32_t>(kStages) * static_cast<uint32_t>(kStageSfa);
    constexpr uint32_t kOffSfb = kOffB + static_cast<uint32_t>(kStages) * static_cast<uint32_t>(kStageB);
    constexpr uint32_t kOffMeta = kOffSfb + static_cast<uint32_t>(kStages) * static_cast<uint32_t>(kStageSfb);

    const uint32_t smem_base = qwen::moe_ptx::to_saddr(smem_raw);
    uint32_t a_saddr[kStages];
    uint32_t sfa_saddr[kStages];
    uint32_t b_saddr[kStages];
    uint32_t sfb_saddr[kStages];
    #pragma unroll
    for (int s = 0; s < kStages; ++s) {
        a_saddr[s] = smem_base + kOffA + static_cast<uint32_t>(s) * static_cast<uint32_t>(kStageA);
        sfa_saddr[s] = smem_base + kOffSfa + static_cast<uint32_t>(s) * static_cast<uint32_t>(kStageSfa);
        b_saddr[s] = smem_base + kOffB + static_cast<uint32_t>(s) * static_cast<uint32_t>(kStageB);
        sfb_saddr[s] = smem_base + kOffSfb + static_cast<uint32_t>(s) * static_cast<uint32_t>(kStageSfb);
    }
    float* s_act_gs = reinterpret_cast<float*>(smem_raw + kOffMeta);

    const int32_t m_tiles = (M + kBM - 1) / kBM;
    const int32_t n_tiles = (N + kBN - 1) / kBN;
    const int32_t tile_idx = static_cast<int32_t>(blockIdx.x);
    if (tile_idx >= m_tiles * n_tiles) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    constexpr int32_t kSwizzleM = 8;
    const int32_t mg = tile_idx / (kSwizzleM * n_tiles);
    const int32_t rem = tile_idx - mg * (kSwizzleM * n_tiles);
    const int32_t m_group_len = min(kSwizzleM, m_tiles - mg * kSwizzleM);
    const int32_t n_tile = rem / m_group_len;
    const int32_t m_tile = mg * kSwizzleM + (rem - n_tile * m_group_len);
    const int32_t m_base = m_tile * kBM;
    const int32_t n_base = n_tile * kBN;
    const int32_t m_cnt = min(kBM, M - m_base);
    const bool full_m = (m_cnt == kBM);
    const bool full_n = (n_base + kBN <= N);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp / kWarpsN;
    const int32_t warp_n = warp - warp_m * kWarpsN;
    const int32_t m_warp = warp_m * (16 * kWarpMAtoms);
    const int32_t n_warp = warp_n * kWarpCols;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t num_k_stages = K / kBK;
    const int32_t k_bytes = K >> 1;
    const int32_t k_blocks_16 = K >> 4;

    const uint8_t* a_gmem = a_fp4 + static_cast<int64_t>(m_base) * k_bytes;
    const uint8_t* sfa_gmem = a_bs + static_cast<int64_t>(m_base) * k_blocks_16;
    const uint8_t* b_gmem = w_fp4 + static_cast<int64_t>(n_base) * k_bytes;
    const uint8_t* sfb_gmem = w_block_sc + static_cast<int64_t>(n_base) * k_blocks_16;

    const bool a_vec16 = ((reinterpret_cast<uintptr_t>(a_fp4) & 15u) == 0u);
    const bool b_vec16 = ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u);
    const bool sfa_vec8 = ((reinterpret_cast<uintptr_t>(a_bs) & 7u) == 0u);
    const bool sfb_vec8 = ((reinterpret_cast<uintptr_t>(w_block_sc) & 7u) == 0u);

    float acc[kWarpMAtoms][kWarpNAtoms][4] = {};

    auto load_stage = [&](int stage, int32_t k_stage) {
        const int32_t k_byte_off = k_stage * kRowBytes;
        const int32_t k_sf_byte_off = k_stage * kSfBytes;

        // A operand: kBM * 4 chunks of 16B (exact 1 or 2 chunks/thread, 0 divergence).
        constexpr int32_t kAChunks = kBM * 4;
        #pragma unroll
        for (int32_t iter = 0; iter < kAChunks / 256; ++iter) {
            const int32_t idx = tid + iter * 256;
            const int32_t r = idx >> 2;
            const int32_t c = idx & 3;
            const uint32_t dst_s = a_saddr[stage] + tc_swiz64_off(r, c);
            if (full_m || r < m_cnt) {
                const uint8_t* src = a_gmem + static_cast<int64_t>(r) * k_bytes + k_byte_off + (c << 4);
                if (a_vec16) {
                    cp_async_cg_16_saddr(dst_s, src);
                } else {
                    load_unaligned_16b_to_smem(dst_s, src);
                }
            } else {
                #pragma unroll
                for (int q = 0; q < 4; ++q) qwen::moe_ptx::st_shared_u32(dst_s + static_cast<uint32_t>(q * 4), 0u);
            }
        }

        // B operand: kBN * 4 = 512 chunks of 16B (exact 2 chunks/thread, 0 divergence).
        constexpr int32_t kBChunks = kBN * 4;
        #pragma unroll
        for (int32_t iter = 0; iter < kBChunks / 256; ++iter) {
            const int32_t idx = tid + iter * 256;
            const int32_t r = idx >> 2;
            const int32_t c = idx & 3;
            const uint32_t dst_s = b_saddr[stage] + tc_swiz64_off(r, c);
            if (full_n || (n_base + r) < N) {
                const uint8_t* src = b_gmem + static_cast<int64_t>(r) * k_bytes + k_byte_off + (c << 4);
                if (b_vec16) {
                    cp_async_cg_16_saddr(dst_s, src);
                } else {
                    load_unaligned_16b_to_smem(dst_s, src);
                }
            } else {
                #pragma unroll
                for (int q = 0; q < 4; ++q) qwen::moe_ptx::st_shared_u32(dst_s + static_cast<uint32_t>(q * 4), 0u);
            }
        }

        // Scales sfa (kBM x 8B) + sfb (kBN x 8B) via cp.async.ca.8 in parallel!
        // For 128x128: tid 0..127 -> sfa[0..127], tid 128..255 -> sfb[0..127].
        // For 64x128:  tid 0..63  -> sfa[0..63],  tid 64..191  -> sfb[0..127].
        if (tid < kBM) {
            const int32_t r = tid;
            const uint32_t dst_s = sfa_saddr[stage] + static_cast<uint32_t>(r << 3);
            if (full_m || r < m_cnt) {
                const uint8_t* src = sfa_gmem + static_cast<int64_t>(r) * k_blocks_16 + k_sf_byte_off;
                if (sfa_vec8) {
                    cp_async_ca_8_saddr(dst_s, src);
                } else {
                    load_unaligned_8b_to_smem(dst_s, src);
                }
            } else {
                qwen::moe_ptx::st_shared_u32(dst_s + 0u, 0u);
                qwen::moe_ptx::st_shared_u32(dst_s + 4u, 0u);
            }
        } else if (tid < kBM + kBN) {
            const int32_t r = tid - kBM;
            const uint32_t dst_s = sfb_saddr[stage] + static_cast<uint32_t>(r << 3);
            if (full_n || (n_base + r) < N) {
                const uint8_t* src = sfb_gmem + static_cast<int64_t>(r) * k_blocks_16 + k_sf_byte_off;
                if (sfb_vec8) {
                    cp_async_ca_8_saddr(dst_s, src);
                } else {
                    load_unaligned_8b_to_smem(dst_s, src);
                }
            } else {
                qwen::moe_ptx::st_shared_u32(dst_s + 0u, 0u);
                qwen::moe_ptx::st_shared_u32(dst_s + 4u, 0u);
            }
        }
    };

    auto compute_stage = [&](int stage) {
        const int32_t mat_id = lane >> 3;
        const int32_t row_in_mat = lane & 7;
        const int32_t mat_m = (mat_id & 1) << 3;
        const int32_t mat_k_c = (mat_id >> 1);  // 0 or 1
        const int32_t sfa_row_off = gid + ((lane & 1) << 3);

        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int32_t c_chunk = (k_sub << 1) + mat_k_c;
            uint32_t a_frag[kWarpMAtoms][4];
            uint32_t sfa[kWarpMAtoms];
            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                const int32_t m_atom = m_warp + ma * 16;
                const int32_t a_row = m_atom + mat_m + row_in_mat;
                qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                    a_frag[ma],
                    a_saddr[stage] + tc_swiz64_off(a_row, c_chunk));
                sfa[ma] = qwen::moe_ptx::ld_shared_u32(
                    sfa_saddr[stage] + static_cast<uint32_t>((m_atom + sfa_row_off) * 8 + k_sub * 4));
            }
            #pragma unroll
            for (int na = 0; na < kWarpNAtoms; na += 2) {
                const int32_t n_atom = n_warp + na * 8;
                const int32_t b_row = n_atom + mat_m + row_in_mat;
                uint32_t b_quad[4];
                qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                    b_quad,
                    b_saddr[stage] + tc_swiz64_off(b_row, c_chunk));
                const uint32_t b0[2] = {b_quad[0], b_quad[2]};
                const uint32_t b1[2] = {b_quad[1], b_quad[3]};
                const uint32_t sfb0 = qwen::moe_ptx::ld_shared_u32(
                    sfb_saddr[stage] + static_cast<uint32_t>((n_atom + gid) * 8 + k_sub * 4));
                const uint32_t sfb1 = qwen::moe_ptx::ld_shared_u32(
                    sfb_saddr[stage] + static_cast<uint32_t>((n_atom + 8 + gid) * 8 + k_sub * 4));
                #pragma unroll
                for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                    qwen_moe_nvfp4::mma_m16n8k64_mxf4nvf4(acc[ma][na], a_frag[ma], b0, acc[ma][na], sfa[ma], sfb0);
                    qwen_moe_nvfp4::mma_m16n8k64_mxf4nvf4(acc[ma][na + 1], a_frag[ma], b1, acc[ma][na + 1], sfa[ma], sfb1);
                }
            }
        }
    };

    if constexpr (kStages == 2) {
        if (num_k_stages > 0) {
            load_stage(0, 0);
            qwen::moe_ptx::cp_async_commit();
        }
        // Hide a_gs global load behind the first cp.async stage; synced before epilogue.
        if (tid < m_cnt) {
            s_act_gs[tid] = __ldg(a_gs + m_base + tid);
        }
        if (num_k_stages > 0) {
            qwen::moe_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            const int cur = stage & 1;
            const int nxt = cur ^ 1;
            const bool has_nxt = (stage + 1 < num_k_stages);
            if (has_nxt) {
                load_stage(nxt, stage + 1);
                qwen::moe_ptx::cp_async_commit();
            }
            compute_stage(cur);
            if (has_nxt) {
                qwen::moe_ptx::cp_async_wait<0>();
                __syncthreads();
            }
        }
    } else {
        if (num_k_stages > 0) {
            load_stage(0, 0);
            qwen::moe_ptx::cp_async_commit();
            if (num_k_stages > 1) {
                load_stage(1, 1);
                qwen::moe_ptx::cp_async_commit();
            }
        }
        if (tid < m_cnt) {
            s_act_gs[tid] = __ldg(a_gs + m_base + tid);
        }
        if (num_k_stages > 1) {
            qwen::moe_ptx::cp_async_wait<1>();
        } else if (num_k_stages == 1) {
            qwen::moe_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            const int cur = stage % 3;
            const int32_t pf_stage = stage + 2;
            const bool has_pf = (pf_stage < num_k_stages);
            if (has_pf) {
                load_stage(pf_stage % 3, pf_stage);
                qwen::moe_ptx::cp_async_commit();
            }
            compute_stage(cur);
            if (has_pf) {
                qwen::moe_ptx::cp_async_wait<1>();
                __syncthreads();
            } else if (stage + 1 < num_k_stages) {
                qwen::moe_ptx::cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    // Epilogue: out = acc * act_gs[row] * w_gs[col].
    // Hoist act_gs (4 floats) and iterate na outer so w_gs is loaded once per na.
    float ags0[kWarpMAtoms];
    float ags1[kWarpMAtoms];
    int32_t r0_arr[kWarpMAtoms];
    int32_t r1_arr[kWarpMAtoms];
    #pragma unroll
    for (int ma = 0; ma < kWarpMAtoms; ++ma) {
        r0_arr[ma] = m_warp + ma * 16 + gid;
        r1_arr[ma] = r0_arr[ma] + 8;
        ags0[ma] = (r0_arr[ma] < m_cnt) ? s_act_gs[r0_arr[ma]] : 0.0f;
        ags1[ma] = (r1_arr[ma] < m_cnt) ? s_act_gs[r1_arr[ma]] : 0.0f;
    }

    const bool out_even_n = ((N & 1) == 0);
    #pragma unroll
    for (int na = 0; na < kWarpNAtoms; ++na) {
        const int32_t c0 = n_base + n_warp + na * 8 + tg * 2;
        const int32_t c1 = c0 + 1;
        if (c0 >= N) continue;
        const float wgs0 = __ldg(w_gs + c0);
        const float wgs1 = (c1 < N) ? __ldg(w_gs + c1) : 0.0f;
        const bool vec2 = (c1 < N) && out_even_n;
        #pragma unroll
        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t r0 = r0_arr[ma];
            const int32_t r1 = r1_arr[ma];
            if constexpr (OutIsFp32) {
                float* g_out = static_cast<float*>(output);
                if (r0 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r0) * N;
                    const float v0 = acc[ma][na][0] * ags0[ma] * wgs0;
                    if (vec2) {
                        const float v1 = acc[ma][na][1] * ags0[ma] * wgs1;
                        *reinterpret_cast<float2*>(g_out + ro + c0) = make_float2(v0, v1);
                    } else {
                        g_out[ro + c0] = v0;
                        if (c1 < N) g_out[ro + c1] = acc[ma][na][1] * ags0[ma] * wgs1;
                    }
                }
                if (r1 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r1) * N;
                    const float v0 = acc[ma][na][2] * ags1[ma] * wgs0;
                    if (vec2) {
                        const float v1 = acc[ma][na][3] * ags1[ma] * wgs1;
                        *reinterpret_cast<float2*>(g_out + ro + c0) = make_float2(v0, v1);
                    } else {
                        g_out[ro + c0] = v0;
                        if (c1 < N) g_out[ro + c1] = acc[ma][na][3] * ags1[ma] * wgs1;
                    }
                }
            } else {
                uint16_t* g_out = static_cast<uint16_t*>(output);
                if (r0 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r0) * N;
                    const float v0 = acc[ma][na][0] * ags0[ma] * wgs0;
                    if (vec2) {
                        const float v1 = acc[ma][na][1] * ags0[ma] * wgs1;
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(g_out + ro + c0) = *reinterpret_cast<const uint32_t*>(&b2);
                    } else {
                        g_out[ro + c0] = qwen::f32_to_bf16(v0);
                        if (c1 < N) g_out[ro + c1] = qwen::f32_to_bf16(acc[ma][na][1] * ags0[ma] * wgs1);
                    }
                }
                if (r1 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r1) * N;
                    const float v0 = acc[ma][na][2] * ags1[ma] * wgs0;
                    if (vec2) {
                        const float v1 = acc[ma][na][3] * ags1[ma] * wgs1;
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(g_out + ro + c0) = *reinterpret_cast<const uint32_t*>(&b2);
                    } else {
                        g_out[ro + c0] = qwen::f32_to_bf16(v0);
                        if (c1 < N) g_out[ro + c1] = qwen::f32_to_bf16(acc[ma][na][3] * ags1[ma] * wgs1);
                    }
                }
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// NVFP4 Tensor-Core Prefill fallback for K % 64 == 0 && K % 128 != 0.
// BM=64, BN=128, BK=64, 3-stage cp.async (including cp.async.ca.4 for scales)
// + paired ldmatrix.m8n8.x4 for B + non-persistent grid.
// ---------------------------------------------------------------------------
template <bool OutIsFp32>
__global__ void __launch_bounds__(256, 2) gemm_nvfp4_tc_prefill_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_bs,
    const float* __restrict__ a_gs,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ w_gs,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    constexpr int32_t BM = 64;
    constexpr int32_t BN = 128;
    constexpr int32_t kWarpMAtoms = 2;
    constexpr int32_t kWarpsM = 2;
    (void)kWarpsM;
    constexpr int32_t kWarpsN = 4;
    constexpr int32_t kWarpCols = BN / kWarpsN;       // 32
    constexpr int32_t kWarpNAtoms = kWarpCols / 8;    // 4

    qwen::moe_ptx::pdl_wait();

    constexpr size_t kStageA = static_cast<size_t>(BM) * qwen_moe_nvfp4::kSm120Fp4TcStrideB;
    constexpr size_t kStageSfa = static_cast<size_t>(BM) * sizeof(uint32_t);
    constexpr size_t kStageB = static_cast<size_t>(BN) * qwen_moe_nvfp4::kSm120Fp4TcStrideB;
    constexpr size_t kStageSfb = static_cast<size_t>(BN) * sizeof(uint32_t);
    constexpr size_t kSmemBytes = 3 * (kStageA + kStageSfa + kStageB + kStageSfb) +
                                  static_cast<size_t>(BM) * sizeof(float);
    static_assert(kSmemBytes <= 49152, "gemm_nvfp4_tc_prefill_kernel SMEM exceeds 48 KiB");
    __shared__ __align__(16) uint8_t smem_raw[kSmemBytes];

    constexpr uint32_t kOffA = 0u;
    constexpr uint32_t kOffSfa = 3u * static_cast<uint32_t>(kStageA);
    constexpr uint32_t kOffB = kOffSfa + 3u * static_cast<uint32_t>(kStageSfa);
    constexpr uint32_t kOffSfb = kOffB + 3u * static_cast<uint32_t>(kStageB);
    constexpr uint32_t kOffMeta = kOffSfb + 3u * static_cast<uint32_t>(kStageSfb);

    const uint32_t smem_base = qwen::moe_ptx::to_saddr(smem_raw);
    const uint32_t a_saddr[3] = {smem_base + kOffA,
                                 smem_base + kOffA + static_cast<uint32_t>(kStageA),
                                 smem_base + kOffA + 2u * static_cast<uint32_t>(kStageA)};
    const uint32_t sfa_saddr[3] = {smem_base + kOffSfa,
                                   smem_base + kOffSfa + static_cast<uint32_t>(kStageSfa),
                                   smem_base + kOffSfa + 2u * static_cast<uint32_t>(kStageSfa)};
    const uint32_t b_saddr[3] = {smem_base + kOffB,
                                 smem_base + kOffB + static_cast<uint32_t>(kStageB),
                                 smem_base + kOffB + 2u * static_cast<uint32_t>(kStageB)};
    const uint32_t sfb_saddr[3] = {smem_base + kOffSfb,
                                   smem_base + kOffSfb + static_cast<uint32_t>(kStageSfb),
                                   smem_base + kOffSfb + 2u * static_cast<uint32_t>(kStageSfb)};
    float* s_act_gs = reinterpret_cast<float*>(smem_raw + kOffMeta);

    const int32_t m_tiles = (M + BM - 1) / BM;
    const int32_t n_tiles = (N + BN - 1) / BN;
    const int32_t tile_idx = static_cast<int32_t>(blockIdx.x);
    if (tile_idx >= m_tiles * n_tiles) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    constexpr int32_t kSwizzleM = 8;
    const int32_t mg = tile_idx / (kSwizzleM * n_tiles);
    const int32_t rem = tile_idx - mg * (kSwizzleM * n_tiles);
    const int32_t m_group_len = min(kSwizzleM, m_tiles - mg * kSwizzleM);
    const int32_t n_tile = rem / m_group_len;
    const int32_t m_tile = mg * kSwizzleM + (rem - n_tile * m_group_len);
    const int32_t m_base = m_tile * BM;
    const int32_t n_base = n_tile * BN;
    const int32_t m_cnt = min(BM, M - m_base);
    const bool full_m = (m_cnt == BM);
    const bool full_n = (n_base + BN <= N);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp / kWarpsN;
    const int32_t warp_n = warp - warp_m * kWarpsN;
    const int32_t m_warp = warp_m * (16 * kWarpMAtoms);
    const int32_t n_warp = warp_n * kWarpCols;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t num_k_stages = K / qwen_moe_nvfp4::kSm120Fp4TcBK;
    const int32_t k_bytes = K >> 1;
    const int32_t k_blocks_16 = K >> 4;

    const uint8_t* a_gmem = a_fp4 + static_cast<int64_t>(m_base) * k_bytes;
    const uint8_t* sfa_gmem = a_bs + static_cast<int64_t>(m_base) * k_blocks_16;
    const uint8_t* b_gmem = w_fp4 + static_cast<int64_t>(n_base) * k_bytes;
    const uint8_t* sfb_gmem = w_block_sc + static_cast<int64_t>(n_base) * k_blocks_16;

    const bool a_vec16 = ((k_bytes & 15) == 0) && ((reinterpret_cast<uintptr_t>(a_fp4) & 15u) == 0u);
    const bool b_vec16 = ((k_bytes & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u);
    const bool sfa_vec4 = ((reinterpret_cast<uintptr_t>(a_bs) & 3u) == 0u);
    const bool sfb_vec4 = ((reinterpret_cast<uintptr_t>(w_block_sc) & 3u) == 0u);

    float acc[kWarpMAtoms][kWarpNAtoms][4] = {};

    auto load_stage = [&](int stage, int32_t k_stage) {
        const int32_t k_byte_off = k_stage * qwen_moe_nvfp4::kSm120Fp4TcRowBytes;
        const int32_t k_sf_byte_off = k_stage * 4;

        // A rows (128 chunks of 16B).
        if (tid < BM * 2) {
            const int32_t r = tid >> 1;
            const int32_t c16 = (tid & 1) << 4;
            const uint32_t dst_s = a_saddr[stage] + static_cast<uint32_t>(r * qwen_moe_nvfp4::kSm120Fp4TcStrideB + c16);
            if (full_m || r < m_cnt) {
                const uint8_t* src = a_gmem + static_cast<int64_t>(r) * k_bytes + k_byte_off + c16;
                if (a_vec16) {
                    cp_async_cg_16_saddr(dst_s, src);
                } else {
                    load_unaligned_16b_to_smem(dst_s, src);
                }
            } else {
                #pragma unroll
                for (int q = 0; q < 4; ++q) qwen::moe_ptx::st_shared_u32(dst_s + static_cast<uint32_t>(q * 4), 0u);
            }
        }
        // B rows (256 chunks of 16B = 1 per thread).
        {
            const int32_t r = tid >> 1;
            const int32_t c16 = (tid & 1) << 4;
            const uint32_t dst_s = b_saddr[stage] + static_cast<uint32_t>(r * qwen_moe_nvfp4::kSm120Fp4TcStrideB + c16);
            if (full_n || (n_base + r) < N) {
                const uint8_t* src = b_gmem + static_cast<int64_t>(r) * k_bytes + k_byte_off + c16;
                if (b_vec16) {
                    cp_async_cg_16_saddr(dst_s, src);
                } else {
                    load_unaligned_16b_to_smem(dst_s, src);
                }
            } else {
                #pragma unroll
                for (int q = 0; q < 4; ++q) qwen::moe_ptx::st_shared_u32(dst_s + static_cast<uint32_t>(q * 4), 0u);
            }
        }
        // Scales via cp.async.ca.4 in parallel: tid 0..63 -> sfa, tid 64..191 -> sfb.
        if (tid < BM) {
            const int32_t r = tid;
            const uint32_t dst_s = sfa_saddr[stage] + static_cast<uint32_t>(r * 4);
            if (full_m || r < m_cnt) {
                const uint8_t* src = sfa_gmem + static_cast<int64_t>(r) * k_blocks_16 + k_sf_byte_off;
                if (sfa_vec4) {
                    cp_async_ca_4_saddr(dst_s, src);
                } else {
                    qwen::moe_ptx::st_shared_u32(dst_s, load_unaligned_4b(src));
                }
            } else {
                qwen::moe_ptx::st_shared_u32(dst_s, 0u);
            }
        } else if (tid < BM + BN) {
            const int32_t r = tid - BM;
            const uint32_t dst_s = sfb_saddr[stage] + static_cast<uint32_t>(r * 4);
            if (full_n || (n_base + r) < N) {
                const uint8_t* src = sfb_gmem + static_cast<int64_t>(r) * k_blocks_16 + k_sf_byte_off;
                if (sfb_vec4) {
                    cp_async_ca_4_saddr(dst_s, src);
                } else {
                    qwen::moe_ptx::st_shared_u32(dst_s, load_unaligned_4b(src));
                }
            } else {
                qwen::moe_ptx::st_shared_u32(dst_s, 0u);
            }
        }
    };

    auto compute_stage = [&](int stage) {
        const int32_t mat_id = lane >> 3;
        const int32_t row_in_mat = lane & 7;
        const int32_t mat_m = (mat_id & 1) << 3;
        const int32_t mat_k_bytes = (mat_id >> 1) << 4;
        const int32_t sfa_row_off = gid + ((lane & 1) << 3);
        uint32_t a_frag[kWarpMAtoms][4];
        uint32_t sfa[kWarpMAtoms];
        #pragma unroll
        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t m_atom = m_warp + ma * 16;
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                a_frag[ma],
                a_saddr[stage] + static_cast<uint32_t>((m_atom + mat_m + row_in_mat) * qwen_moe_nvfp4::kSm120Fp4TcStrideB + mat_k_bytes));
            sfa[ma] = qwen::moe_ptx::ld_shared_u32(sfa_saddr[stage] + static_cast<uint32_t>((m_atom + sfa_row_off) * 4));
        }
        #pragma unroll
        for (int na = 0; na < kWarpNAtoms; na += 2) {
            const int32_t n_atom = n_warp + na * 8;
            uint32_t b_quad[4];
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                b_quad,
                b_saddr[stage] + static_cast<uint32_t>((n_atom + mat_m + row_in_mat) * qwen_moe_nvfp4::kSm120Fp4TcStrideB + mat_k_bytes));
            const uint32_t b0[2] = {b_quad[0], b_quad[2]};
            const uint32_t b1[2] = {b_quad[1], b_quad[3]};
            const uint32_t sfb0 = qwen::moe_ptx::ld_shared_u32(sfb_saddr[stage] + static_cast<uint32_t>((n_atom + gid) * 4));
            const uint32_t sfb1 = qwen::moe_ptx::ld_shared_u32(sfb_saddr[stage] + static_cast<uint32_t>((n_atom + 8 + gid) * 4));
            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                qwen_moe_nvfp4::mma_m16n8k64_mxf4nvf4(acc[ma][na], a_frag[ma], b0, acc[ma][na], sfa[ma], sfb0);
                qwen_moe_nvfp4::mma_m16n8k64_mxf4nvf4(acc[ma][na + 1], a_frag[ma], b1, acc[ma][na + 1], sfa[ma], sfb1);
            }
        }
    };

    if (num_k_stages > 0) {
        load_stage(0, 0);
        qwen::moe_ptx::cp_async_commit();
        if (num_k_stages > 1) {
            load_stage(1, 1);
            qwen::moe_ptx::cp_async_commit();
        }
    }
    if (tid < m_cnt) {
        s_act_gs[tid] = __ldg(a_gs + m_base + tid);
    }
    if (num_k_stages > 1) {
        qwen::moe_ptx::cp_async_wait<1>();
    } else if (num_k_stages == 1) {
        qwen::moe_ptx::cp_async_wait<0>();
    }
    __syncthreads();

    for (int32_t stage = 0; stage < num_k_stages; ++stage) {
        const int cur = stage % 3;
        const int32_t pf_stage = stage + 2;
        const bool has_pf = (pf_stage < num_k_stages);
        if (has_pf) {
            load_stage(pf_stage % 3, pf_stage);
            qwen::moe_ptx::cp_async_commit();
        }
        compute_stage(cur);
        if (has_pf) {
            qwen::moe_ptx::cp_async_wait<1>();
            __syncthreads();
        } else if (stage + 1 < num_k_stages) {
            qwen::moe_ptx::cp_async_wait<0>();
            __syncthreads();
        }
    }

    float ags0[kWarpMAtoms];
    float ags1[kWarpMAtoms];
    int32_t r0_arr[kWarpMAtoms];
    int32_t r1_arr[kWarpMAtoms];
    #pragma unroll
    for (int ma = 0; ma < kWarpMAtoms; ++ma) {
        r0_arr[ma] = m_warp + ma * 16 + gid;
        r1_arr[ma] = r0_arr[ma] + 8;
        ags0[ma] = (r0_arr[ma] < m_cnt) ? s_act_gs[r0_arr[ma]] : 0.0f;
        ags1[ma] = (r1_arr[ma] < m_cnt) ? s_act_gs[r1_arr[ma]] : 0.0f;
    }

    const bool out_even_n = ((N & 1) == 0);
    #pragma unroll
    for (int na = 0; na < kWarpNAtoms; ++na) {
        const int32_t c0 = n_base + n_warp + na * 8 + tg * 2;
        const int32_t c1 = c0 + 1;
        if (c0 >= N) continue;
        const float wgs0 = __ldg(w_gs + c0);
        const float wgs1 = (c1 < N) ? __ldg(w_gs + c1) : 0.0f;
        const bool vec2 = (c1 < N) && out_even_n;
        #pragma unroll
        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t r0 = r0_arr[ma];
            const int32_t r1 = r1_arr[ma];
            if constexpr (OutIsFp32) {
                float* g_out = static_cast<float*>(output);
                if (r0 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r0) * N;
                    const float v0 = acc[ma][na][0] * ags0[ma] * wgs0;
                    if (vec2) {
                        const float v1 = acc[ma][na][1] * ags0[ma] * wgs1;
                        *reinterpret_cast<float2*>(g_out + ro + c0) = make_float2(v0, v1);
                    } else {
                        g_out[ro + c0] = v0;
                        if (c1 < N) g_out[ro + c1] = acc[ma][na][1] * ags0[ma] * wgs1;
                    }
                }
                if (r1 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r1) * N;
                    const float v0 = acc[ma][na][2] * ags1[ma] * wgs0;
                    if (vec2) {
                        const float v1 = acc[ma][na][3] * ags1[ma] * wgs1;
                        *reinterpret_cast<float2*>(g_out + ro + c0) = make_float2(v0, v1);
                    } else {
                        g_out[ro + c0] = v0;
                        if (c1 < N) g_out[ro + c1] = acc[ma][na][3] * ags1[ma] * wgs1;
                    }
                }
            } else {
                uint16_t* g_out = static_cast<uint16_t*>(output);
                if (r0 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r0) * N;
                    const float v0 = acc[ma][na][0] * ags0[ma] * wgs0;
                    if (vec2) {
                        const float v1 = acc[ma][na][1] * ags0[ma] * wgs1;
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(g_out + ro + c0) = *reinterpret_cast<const uint32_t*>(&b2);
                    } else {
                        g_out[ro + c0] = qwen::f32_to_bf16(v0);
                        if (c1 < N) g_out[ro + c1] = qwen::f32_to_bf16(acc[ma][na][1] * ags0[ma] * wgs1);
                    }
                }
                if (r1 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r1) * N;
                    const float v0 = acc[ma][na][2] * ags1[ma] * wgs0;
                    if (vec2) {
                        const float v1 = acc[ma][na][3] * ags1[ma] * wgs1;
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(g_out + ro + c0) = *reinterpret_cast<const uint32_t*>(&b2);
                    } else {
                        g_out[ro + c0] = qwen::f32_to_bf16(v0);
                        if (c1 < N) g_out[ro + c1] = qwen::f32_to_bf16(acc[ma][na][3] * ags1[ma] * wgs1);
                    }
                }
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// Sprint 33B Dedicated Streaming Dense Activation Quantizer (BF16 -> NVFP4 1x16).
// - WarpsPerRow == 1 (K <= 2048): 1-pass in registers, 8 rows/CTA, streaming
//   L1::no_allocate.L2::evict_first.L2::256B on dead BF16 input so quantized
//   out_fp4 + out_bs stay hot in Blackwell's 96 MiB L2 for the following GEMM.
// - WarpsPerRow == 2 (2048 < K <= 4096, notably K=4096 o_proj/out_proj):
//   2 warps (64 threads) per row -> 4 rows/CTA, 100% SINGLE-PASS in registers
//   (eliminates the 2nd 64 MB HBM read pass in moe_quant_1x16_nvfp4_kernel!).
// Bit-identical to qwen_moe_nvfp4::moe_quant_1x16_nvfp4_kernel<false>.
// ---------------------------------------------------------------------------
template <int32_t WarpsPerRow>
__global__ void __launch_bounds__(256, 4) quantize_dense_act_1x16_nvfp4_kernel(
    const uint16_t* __restrict__ x_bf16,
    int32_t M,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_bs,
    float* __restrict__ out_gs,
    int32_t K
) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2,
                  "quantize_dense_act_1x16_nvfp4_kernel supports WarpsPerRow in {1, 2}");
    qwen::moe_ptx::pdl_wait();
    if (M <= 0) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t k_bytes = K >> 1;
    const int32_t k_blocks_16 = K >> 4;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    if constexpr (WarpsPerRow == 1) {
        const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) << 3) + warp;
        const int32_t total_warps = static_cast<int32_t>(gridDim.x) << 3;
        const int32_t num_chunks = (K + 511) >> 9;

        for (int32_t row = warp_id; row < M; row += total_warps) {
            const uint16_t* xp = x_bf16 + static_cast<int64_t>(row) * K;
            uint8_t* dst_fp4 = out_fp4 + static_cast<int64_t>(row) * k_bytes;
            uint8_t* dst_bs = out_bs + static_cast<int64_t>(row) * k_blocks_16;

            uint4 reg_x[4][2];
            float reg_amax[4];
            float local_amax = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < num_chunks) {
                    const int32_t k_off = (c << 9) + (lane << 4);
                    if (k_off < K) {
                        reg_x[c][0] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(xp + k_off, pol);
                        reg_x[c][1] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(xp + k_off + 8, pol);
                        const float ba = qwen_moe_nvfp4::bf16_u4x2_amax(reg_x[c][0], reg_x[c][1]);
                        reg_amax[c] = ba;
                        local_amax = fmaxf(local_amax, ba);
                    }
                }
            }
            const float row_amax = qwen::moe_ptx::warp_max(local_amax);
            const float row_gs = fmaxf(row_amax / (6.0f * 448.0f), 1e-12f);
            const float inv_6_row_gs = 1.0f / (6.0f * row_gs);
            if (lane == 0) out_gs[row] = row_gs;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < num_chunks) {
                    const int32_t kb = (c << 5) + lane;
                    if (kb < k_blocks_16) {
                        qwen_moe_nvfp4::nvfp4_quant16_u4x2_store(
                            reg_x[c][0], reg_x[c][1], reg_amax[c],
                            row_gs, inv_6_row_gs, dst_fp4, dst_bs, kb);
                    }
                }
            }
        }
    } else {
        __shared__ float s_amax[4][2];
        const int32_t row_in_cta = warp >> 1;
        const int32_t warp_sub = warp & 1;
        const int32_t half_base = warp_sub << 11;  // 0 or 2048
        const int32_t total_tiles = (M + 3) >> 2;
        const int32_t grid_stride = static_cast<int32_t>(gridDim.x);

        for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += grid_stride) {
            const int32_t row = (tile << 2) + row_in_cta;
            const bool valid_row = (row < M);
            uint4 reg_x[4][2];
            float reg_amax[4];
            float local_amax = 0.0f;

            if (valid_row) {
                const uint16_t* xp = x_bf16 + static_cast<int64_t>(row) * K;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int32_t k_off = half_base + (c << 9) + (lane << 4);
                    if (k_off < K) {
                        reg_x[c][0] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(xp + k_off, pol);
                        reg_x[c][1] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(xp + k_off + 8, pol);
                        const float ba = qwen_moe_nvfp4::bf16_u4x2_amax(reg_x[c][0], reg_x[c][1]);
                        reg_amax[c] = ba;
                        local_amax = fmaxf(local_amax, ba);
                    }
                }
            }
            const float w_amax = qwen::moe_ptx::warp_max(local_amax);
            if (lane == 0) {
                s_amax[row_in_cta][warp_sub] = w_amax;
            }
            __syncthreads();

            if (valid_row) {
                const float row_amax = fmaxf(s_amax[row_in_cta][0], s_amax[row_in_cta][1]);
                const float row_gs = fmaxf(row_amax / (6.0f * 448.0f), 1e-12f);
                const float inv_6_row_gs = 1.0f / (6.0f * row_gs);
                if (warp_sub == 0 && lane == 0) {
                    out_gs[row] = row_gs;
                }
                uint8_t* dst_fp4 = out_fp4 + static_cast<int64_t>(row) * k_bytes;
                uint8_t* dst_bs = out_bs + static_cast<int64_t>(row) * k_blocks_16;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int32_t k_off = half_base + (c << 9) + (lane << 4);
                    if (k_off < K) {
                        qwen_moe_nvfp4::nvfp4_quant16_u4x2_store(
                            reg_x[c][0], reg_x[c][1], reg_amax[c],
                            row_gs, inv_6_row_gs, dst_fp4, dst_bs, k_off >> 4);
                    }
                }
            }
            if (tile + grid_stride < total_tiles) {
                __syncthreads();
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// Sprint 33B Optimized SM120a NVFP4 Tensor-Core Prefill (BK=128, K % 128 == 0).
// Keeps exact <128,128,2> (36.5 KiB, 2 CTAs/SM) & <64,128,3> (40.75 KiB, 2 CTAs/SM)
// tile/stage envelopes while fixing the 5 throughput bottlenecks:
// 1. Square L2 CTA swizzle (kSwizzleM=16 + serpentine N) -> 27% less L2/HBM per wave.
// 2. cp.async.cg.L2::256B + hoisted loop-invariant base ptrs/swizzles (0 64b muls/branches).
// 3. 2x4 warp layout (64x32/warp at BM=128, 32x32/warp at BM=64): vectorized ld.shared.v2.u32
//    loads ALL B-scales ONCE per 128-K stage (4 LDS.64 vs 16 LDS.32), explicit software-pipelined
//    ldmatrix(a_nxt) + ld_shared(sfa_nxt) hidden behind 4 schedulable MMAs (0 WAITBAR stalls).
// 4. Coalesced SMEM-staged 128-bit uint4 BF16 epilogue reusing dead smem_raw (0 extra SMEM,
//    8x fewer global write transactions, 50% -> 100% cache-sector write efficiency).
// ---------------------------------------------------------------------------
template <bool OutIsFp32, int32_t kBM, int32_t kBN, int32_t kStages>
__global__ void __launch_bounds__(256, 2) gemm_nvfp4_tc_prefill_bk128_s33_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_bs,
    const float* __restrict__ a_gs,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ w_gs,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    static_assert(kBM == 64 || kBM == 128, "kBM must be 64 or 128");
    static_assert(kBN == 128, "kBN must be 128");
    static_assert(kStages == 2 || kStages == 3, "kStages must be 2 or 3");

    constexpr int32_t kBK = 128;
    constexpr int32_t kRowBytes = 64;
    constexpr int32_t kSfBytes = 8;
    constexpr int32_t kWarpsM = 2;
    constexpr int32_t kWarpsN = 4;
    constexpr int32_t kWarpCols = kBN / kWarpsN;           // 32
    constexpr int32_t kWarpNAtoms = kWarpCols / 8;         // 4
    constexpr int32_t kWarpMAtoms = kBM / (16 * kWarpsM);  // 128->4, 64->2
    static_assert(kWarpNAtoms == 4, "s33 prefill expects kWarpNAtoms == 4");

    constexpr size_t kStageA = static_cast<size_t>(kBM) * kRowBytes;
    constexpr size_t kStageSfa = static_cast<size_t>(kBM) * kSfBytes;
    constexpr size_t kStageB = static_cast<size_t>(kBN) * kRowBytes;
    constexpr size_t kStageSfb = static_cast<size_t>(kBN) * kSfBytes;
    constexpr size_t kSmemBytes =
        static_cast<size_t>(kStages) * (kStageA + kStageSfa + kStageB + kStageSfb) +
        static_cast<size_t>(kBM) * sizeof(float);
    constexpr int32_t kOutStride = 136; // 128 + 8 BF16s = 272B (16B aligned, 0 bank conflicts)
    static_assert(kSmemBytes <= 49152, "gemm_nvfp4_tc_prefill_bk128_s33 SMEM exceeds 48 KiB");
    static_assert(static_cast<size_t>(kBM) * kOutStride * sizeof(uint16_t) <= kSmemBytes,
                  "BF16 epilogue staging exceeds smem_raw");

    qwen::moe_ptx::pdl_wait();

    __shared__ __align__(16) uint8_t smem_raw[kSmemBytes];

    constexpr uint32_t kOffA = 0u;
    constexpr uint32_t kOffSfa = static_cast<uint32_t>(kStages) * static_cast<uint32_t>(kStageA);
    constexpr uint32_t kOffB = kOffSfa + static_cast<uint32_t>(kStages) * static_cast<uint32_t>(kStageSfa);
    constexpr uint32_t kOffSfb = kOffB + static_cast<uint32_t>(kStages) * static_cast<uint32_t>(kStageB);
    constexpr uint32_t kOffMeta = kOffSfb + static_cast<uint32_t>(kStages) * static_cast<uint32_t>(kStageSfb);

    const uint32_t smem_base = qwen::moe_ptx::to_saddr(smem_raw);
    uint32_t a_saddr[kStages];
    uint32_t sfa_saddr[kStages];
    uint32_t b_saddr[kStages];
    uint32_t sfb_saddr[kStages];
    #pragma unroll
    for (int s = 0; s < kStages; ++s) {
        a_saddr[s] = smem_base + kOffA + static_cast<uint32_t>(s) * static_cast<uint32_t>(kStageA);
        sfa_saddr[s] = smem_base + kOffSfa + static_cast<uint32_t>(s) * static_cast<uint32_t>(kStageSfa);
        b_saddr[s] = smem_base + kOffB + static_cast<uint32_t>(s) * static_cast<uint32_t>(kStageB);
        sfb_saddr[s] = smem_base + kOffSfb + static_cast<uint32_t>(s) * static_cast<uint32_t>(kStageSfb);
    }
    float* s_act_gs = reinterpret_cast<float*>(smem_raw + kOffMeta);

    const int32_t m_tiles = (M + kBM - 1) / kBM;
    const int32_t n_tiles = (N + kBN - 1) / kBN;
    const int32_t tile_idx = static_cast<int32_t>(blockIdx.x);
    if (tile_idx >= m_tiles * n_tiles) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    // Square L2 CTA swizzle (kSwizzleM=16) with serpentine N-order on odd M-groups.
    constexpr int32_t kSwizzleM = 16;
    const int32_t mg = tile_idx / (kSwizzleM * n_tiles);
    const int32_t rem = tile_idx - mg * (kSwizzleM * n_tiles);
    const int32_t m_group_len = min(kSwizzleM, m_tiles - mg * kSwizzleM);
    int32_t n_tile = rem / m_group_len;
    const int32_t m_tile = mg * kSwizzleM + (rem - n_tile * m_group_len);
    if ((mg & 1) != 0) {
        n_tile = n_tiles - 1 - n_tile;
    }
    const int32_t m_base = m_tile * kBM;
    const int32_t n_base = n_tile * kBN;
    const int32_t m_cnt = min(kBM, M - m_base);
    const bool full_m = (m_cnt == kBM);
    const bool full_n = (n_base + kBN <= N);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp >> 2;
    const int32_t warp_n = warp & 3;
    const int32_t m_warp = warp_m * (16 * kWarpMAtoms);
    const int32_t n_warp = warp_n * kWarpCols;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t num_k_stages = K / kBK;
    const int32_t k_bytes = K >> 1;
    const int32_t k_blocks_16 = K >> 4;

    const uint8_t* a_gmem = a_fp4 + static_cast<int64_t>(m_base) * k_bytes;
    const uint8_t* sfa_gmem = a_bs + static_cast<int64_t>(m_base) * k_blocks_16;
    const uint8_t* b_gmem = w_fp4 + static_cast<int64_t>(n_base) * k_bytes;
    const uint8_t* sfb_gmem = w_block_sc + static_cast<int64_t>(n_base) * k_blocks_16;

    const bool a_vec16 = ((reinterpret_cast<uintptr_t>(a_fp4) & 15u) == 0u);
    const bool b_vec16 = ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u);
    const bool sfa_vec8 = ((reinterpret_cast<uintptr_t>(a_bs) & 7u) == 0u);
    const bool sfb_vec8 = ((reinterpret_cast<uintptr_t>(w_block_sc) & 7u) == 0u);
    const bool fast_aligned = full_m && full_n && a_vec16 && b_vec16 && sfa_vec8 && sfb_vec8;

    // Hoist all loop-invariant global base pointers and SMEM swizzle offsets out of the K-loop.
    constexpr int32_t kAIters = (kBM * 4) / 256; // 128->2, 64->1
    constexpr int32_t kBIters = (kBN * 4) / 256; // 2
    const uint8_t* a_src_base[kAIters];
    uint32_t a_swiz_off[kAIters];
    bool a_in_bounds[kAIters];
    #pragma unroll
    for (int32_t iter = 0; iter < kAIters; ++iter) {
        const int32_t idx = tid + iter * 256;
        const int32_t r = idx >> 2;
        const int32_t c = idx & 3;
        a_swiz_off[iter] = tc_swiz64_off(r, c);
        a_in_bounds[iter] = full_m || (r < m_cnt);
        a_src_base[iter] = a_gmem + static_cast<int64_t>(r) * k_bytes + (c << 4);
    }

    const uint8_t* b_src_base[kBIters];
    uint32_t b_swiz_off[kBIters];
    bool b_in_bounds[kBIters];
    #pragma unroll
    for (int32_t iter = 0; iter < kBIters; ++iter) {
        const int32_t idx = tid + iter * 256;
        const int32_t r = idx >> 2;
        const int32_t c = idx & 3;
        b_swiz_off[iter] = tc_swiz64_off(r, c);
        b_in_bounds[iter] = full_n || ((n_base + r) < N);
        b_src_base[iter] = b_gmem + static_cast<int64_t>(r) * k_bytes + (c << 4);
    }

    const bool is_sfa_tid = (tid < kBM);
    const bool is_sfb_tid = (!is_sfa_tid && tid < kBM + kBN);
    const int32_t sf_r = is_sfa_tid ? tid : (tid - kBM);
    const uint32_t sf_dst_off = static_cast<uint32_t>(sf_r << 3);
    const bool sf_in_bounds = is_sfa_tid ? (full_m || sf_r < m_cnt) : (is_sfb_tid && (full_n || (n_base + sf_r) < N));
    const uint8_t* sf_src_base = is_sfa_tid
        ? (sfa_gmem + static_cast<int64_t>(sf_r) * k_blocks_16)
        : (sfb_gmem + static_cast<int64_t>(sf_r) * k_blocks_16);

    float acc[kWarpMAtoms][kWarpNAtoms][4] = {};

    auto load_stage_fast = [&](int stage, int32_t k_stage) {
        const int32_t k_byte_off = k_stage * kRowBytes;
        const int32_t k_sf_byte_off = k_stage * kSfBytes;
        #pragma unroll
        for (int32_t iter = 0; iter < kAIters; ++iter) {
            cp_async_cg_16_l2_256b_saddr(a_saddr[stage] + a_swiz_off[iter], a_src_base[iter] + k_byte_off);
        }
        #pragma unroll
        for (int32_t iter = 0; iter < kBIters; ++iter) {
            cp_async_cg_16_l2_256b_saddr(b_saddr[stage] + b_swiz_off[iter], b_src_base[iter] + k_byte_off);
        }
        if (is_sfa_tid) {
            cp_async_ca_8_saddr(sfa_saddr[stage] + sf_dst_off, sf_src_base + k_sf_byte_off);
        } else if (is_sfb_tid) {
            cp_async_ca_8_saddr(sfb_saddr[stage] + sf_dst_off, sf_src_base + k_sf_byte_off);
        }
    };

    auto load_stage_general = [&](int stage, int32_t k_stage) {
        const int32_t k_byte_off = k_stage * kRowBytes;
        const int32_t k_sf_byte_off = k_stage * kSfBytes;
        #pragma unroll
        for (int32_t iter = 0; iter < kAIters; ++iter) {
            const uint32_t dst_s = a_saddr[stage] + a_swiz_off[iter];
            if (a_in_bounds[iter]) {
                const uint8_t* src = a_src_base[iter] + k_byte_off;
                if (a_vec16) {
                    cp_async_cg_16_l2_256b_saddr(dst_s, src);
                } else {
                    load_unaligned_16b_to_smem(dst_s, src);
                }
            } else {
                #pragma unroll
                for (int q = 0; q < 4; ++q) qwen::moe_ptx::st_shared_u32(dst_s + static_cast<uint32_t>(q * 4), 0u);
            }
        }
        #pragma unroll
        for (int32_t iter = 0; iter < kBIters; ++iter) {
            const uint32_t dst_s = b_saddr[stage] + b_swiz_off[iter];
            if (b_in_bounds[iter]) {
                const uint8_t* src = b_src_base[iter] + k_byte_off;
                if (b_vec16) {
                    cp_async_cg_16_l2_256b_saddr(dst_s, src);
                } else {
                    load_unaligned_16b_to_smem(dst_s, src);
                }
            } else {
                #pragma unroll
                for (int q = 0; q < 4; ++q) qwen::moe_ptx::st_shared_u32(dst_s + static_cast<uint32_t>(q * 4), 0u);
            }
        }
        if (is_sfa_tid) {
            const uint32_t dst_s = sfa_saddr[stage] + sf_dst_off;
            if (sf_in_bounds) {
                const uint8_t* src = sf_src_base + k_sf_byte_off;
                if (sfa_vec8) {
                    cp_async_ca_8_saddr(dst_s, src);
                } else {
                    load_unaligned_8b_to_smem(dst_s, src);
                }
            } else {
                qwen::moe_ptx::st_shared_u32(dst_s + 0u, 0u);
                qwen::moe_ptx::st_shared_u32(dst_s + 4u, 0u);
            }
        } else if (is_sfb_tid) {
            const uint32_t dst_s = sfb_saddr[stage] + sf_dst_off;
            if (sf_in_bounds) {
                const uint8_t* src = sf_src_base + k_sf_byte_off;
                if (sfb_vec8) {
                    cp_async_ca_8_saddr(dst_s, src);
                } else {
                    load_unaligned_8b_to_smem(dst_s, src);
                }
            } else {
                qwen::moe_ptx::st_shared_u32(dst_s + 0u, 0u);
                qwen::moe_ptx::st_shared_u32(dst_s + 4u, 0u);
            }
        }
    };

    auto load_stage = [&](int stage, int32_t k_stage) {
        if (fast_aligned) {
            load_stage_fast(stage, k_stage);
        } else {
            load_stage_general(stage, k_stage);
        }
    };

    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const int32_t mat_m = (mat_id & 1) << 3;
    const int32_t mat_k_c = (mat_id >> 1);
    const int32_t sfa_row_off = gid + ((lane & 1) << 3);

    auto compute_stage = [&](int stage) {
        // Load all 4 B-scales for BOTH k_sub=0,1 once via 4 vectorized LDS.64 (0 bank conflicts).
        uint2 sfb_both[4];
        #pragma unroll
        for (int na = 0; na < 4; ++na) {
            sfb_both[na] = ld_shared_v2_u32(
                sfb_saddr[stage] + static_cast<uint32_t>((n_warp + na * 8 + gid) << 3));
        }

        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int32_t c_chunk = (k_sub << 1) + mat_k_c;
            uint32_t b_quad0[4];
            uint32_t b_quad1[4];
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                b_quad0, b_saddr[stage] + tc_swiz64_off(n_warp + mat_m + row_in_mat, c_chunk));
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                b_quad1, b_saddr[stage] + tc_swiz64_off(n_warp + 16 + mat_m + row_in_mat, c_chunk));

            // Preload ma=0 A-fragment + sfa concurrently with B ldmatrix loads.
            uint32_t a_cur[4];
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                a_cur, a_saddr[stage] + tc_swiz64_off(m_warp + mat_m + row_in_mat, c_chunk));
            uint32_t sfa_cur = qwen::moe_ptx::ld_shared_u32(
                sfa_saddr[stage] + static_cast<uint32_t>((m_warp + sfa_row_off) * 8 + k_sub * 4));

            const uint32_t b0[2] = {b_quad0[0], b_quad0[2]};
            const uint32_t b1[2] = {b_quad0[1], b_quad0[3]};
            const uint32_t b2[2] = {b_quad1[0], b_quad1[2]};
            const uint32_t b3[2] = {b_quad1[1], b_quad1[3]};
            const uint32_t sfb0 = (k_sub == 0) ? sfb_both[0].x : sfb_both[0].y;
            const uint32_t sfb1 = (k_sub == 0) ? sfb_both[1].x : sfb_both[1].y;
            const uint32_t sfb2 = (k_sub == 0) ? sfb_both[2].x : sfb_both[2].y;
            const uint32_t sfb3 = (k_sub == 0) ? sfb_both[3].x : sfb_both[3].y;

            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                uint32_t a_nxt[4];
                uint32_t sfa_nxt = 0u;
                if (ma + 1 < kWarpMAtoms) {
                    const int32_t m_atom_nxt = m_warp + (ma + 1) * 16;
                    qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                        a_nxt, a_saddr[stage] + tc_swiz64_off(m_atom_nxt + mat_m + row_in_mat, c_chunk));
                    sfa_nxt = qwen::moe_ptx::ld_shared_u32(
                        sfa_saddr[stage] + static_cast<uint32_t>((m_atom_nxt + sfa_row_off) * 8 + k_sub * 4));
                }

                mma_m16n8k64_mxf4nvf4_sched(acc[ma][0], a_cur, b0, acc[ma][0], sfa_cur, sfb0);
                mma_m16n8k64_mxf4nvf4_sched(acc[ma][1], a_cur, b1, acc[ma][1], sfa_cur, sfb1);
                mma_m16n8k64_mxf4nvf4_sched(acc[ma][2], a_cur, b2, acc[ma][2], sfa_cur, sfb2);
                mma_m16n8k64_mxf4nvf4_sched(acc[ma][3], a_cur, b3, acc[ma][3], sfa_cur, sfb3);

                if (ma + 1 < kWarpMAtoms) {
                    a_cur[0] = a_nxt[0];
                    a_cur[1] = a_nxt[1];
                    a_cur[2] = a_nxt[2];
                    a_cur[3] = a_nxt[3];
                    sfa_cur = sfa_nxt;
                }
            }
        }
    };

    if constexpr (kStages == 2) {
        if (num_k_stages > 0) {
            load_stage(0, 0);
            qwen::moe_ptx::cp_async_commit();
        }
        if (tid < m_cnt) {
            s_act_gs[tid] = __ldg(a_gs + m_base + tid);
        }
        if (num_k_stages > 0) {
            qwen::moe_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            const int cur = stage & 1;
            const int nxt = cur ^ 1;
            const bool has_nxt = (stage + 1 < num_k_stages);
            if (has_nxt) {
                load_stage(nxt, stage + 1);
                qwen::moe_ptx::cp_async_commit();
            }
            compute_stage(cur);
            if (has_nxt) {
                qwen::moe_ptx::cp_async_wait<0>();
                __syncthreads();
            }
        }
    } else {
        if (num_k_stages > 0) {
            load_stage(0, 0);
            qwen::moe_ptx::cp_async_commit();
            if (num_k_stages > 1) {
                load_stage(1, 1);
                qwen::moe_ptx::cp_async_commit();
            }
        }
        if (tid < m_cnt) {
            s_act_gs[tid] = __ldg(a_gs + m_base + tid);
        }
        if (num_k_stages > 1) {
            qwen::moe_ptx::cp_async_wait<1>();
        } else if (num_k_stages == 1) {
            qwen::moe_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            const int cur = stage % 3;
            const int32_t pf_stage = stage + 2;
            const bool has_pf = (pf_stage < num_k_stages);
            if (has_pf) {
                load_stage(pf_stage % 3, pf_stage);
                qwen::moe_ptx::cp_async_commit();
            }
            compute_stage(cur);
            if (has_pf) {
                qwen::moe_ptx::cp_async_wait<1>();
                __syncthreads();
            } else if (stage + 1 < num_k_stages) {
                qwen::moe_ptx::cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    // Hoist act_gs & w_gs into registers BEFORE reusing dead smem_raw for epilogue staging.
    float ags0[kWarpMAtoms];
    float ags1[kWarpMAtoms];
    int32_t r0_arr[kWarpMAtoms];
    int32_t r1_arr[kWarpMAtoms];
    #pragma unroll
    for (int ma = 0; ma < kWarpMAtoms; ++ma) {
        r0_arr[ma] = m_warp + ma * 16 + gid;
        r1_arr[ma] = r0_arr[ma] + 8;
        ags0[ma] = (r0_arr[ma] < m_cnt) ? s_act_gs[r0_arr[ma]] : 0.0f;
        ags1[ma] = (r1_arr[ma] < m_cnt) ? s_act_gs[r1_arr[ma]] : 0.0f;
    }

    float wgs0[4];
    float wgs1[4];
    const bool wgs_aligned8 = ((reinterpret_cast<uintptr_t>(w_gs) & 7u) == 0u);
    #pragma unroll
    for (int na = 0; na < 4; ++na) {
        const int32_t c0 = n_base + n_warp + na * 8 + tg * 2;
        const int32_t c1 = c0 + 1;
        if (c1 < N && wgs_aligned8) {
            const float2 wg2 = __ldg(reinterpret_cast<const float2*>(w_gs + c0));
            wgs0[na] = wg2.x;
            wgs1[na] = wg2.y;
        } else {
            wgs0[na] = (c0 < N) ? __ldg(w_gs + c0) : 0.0f;
            wgs1[na] = (c1 < N) ? __ldg(w_gs + c1) : 0.0f;
        }
    }

    // Fast coalesced SMEM-staged 128-bit uint4 BF16 epilogue for full aligned tiles.
    if constexpr (!OutIsFp32) {
        const bool can_vec_epilogue =
            full_m && full_n && ((N & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);
        if (can_vec_epilogue) {
            __syncthreads();
            uint16_t* s_out = reinterpret_cast<uint16_t*>(smem_raw);
            #pragma unroll
            for (int na = 0; na < 4; ++na) {
                const int32_t lc0 = n_warp + na * 8 + tg * 2;
                #pragma unroll
                for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                    const __nv_bfloat162 b2_0 = __floats2bfloat162_rn(
                        acc[ma][na][0] * ags0[ma] * wgs0[na],
                        acc[ma][na][1] * ags0[ma] * wgs1[na]);
                    const __nv_bfloat162 b2_1 = __floats2bfloat162_rn(
                        acc[ma][na][2] * ags1[ma] * wgs0[na],
                        acc[ma][na][3] * ags1[ma] * wgs1[na]);
                    *reinterpret_cast<uint32_t*>(s_out + r0_arr[ma] * kOutStride + lc0) =
                        *reinterpret_cast<const uint32_t*>(&b2_0);
                    *reinterpret_cast<uint32_t*>(s_out + r1_arr[ma] * kOutStride + lc0) =
                        *reinterpret_cast<const uint32_t*>(&b2_1);
                }
            }
            __syncthreads();
            uint16_t* g_out = static_cast<uint16_t*>(output) + static_cast<int64_t>(m_base) * N + n_base;
            constexpr int32_t kOutU4Iters = (kBM * 16) / 256; // 128->8, 64->4
            #pragma unroll
            for (int32_t iter = 0; iter < kOutU4Iters; ++iter) {
                const int32_t idx = tid + iter * 256;
                const int32_t r = idx >> 4;
                const int32_t c8 = (idx & 15) << 3;
                const uint4 v = *reinterpret_cast<const uint4*>(s_out + r * kOutStride + c8);
                *reinterpret_cast<uint4*>(g_out + static_cast<int64_t>(r) * N + c8) = v;
            }
            qwen::moe_ptx::pdl_trigger();
            return;
        }
    }

    // Direct epilogue for OutIsFp32, partial edge tiles, or unaligned outputs.
    const bool out_even_n = ((N & 1) == 0);
    #pragma unroll
    for (int na = 0; na < 4; ++na) {
        const int32_t c0 = n_base + n_warp + na * 8 + tg * 2;
        const int32_t c1 = c0 + 1;
        if (c0 >= N) continue;
        const bool vec2 = (c1 < N) && out_even_n;
        #pragma unroll
        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t r0 = r0_arr[ma];
            const int32_t r1 = r1_arr[ma];
            if constexpr (OutIsFp32) {
                float* g_out = static_cast<float*>(output);
                if (r0 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r0) * N;
                    const float v0 = acc[ma][na][0] * ags0[ma] * wgs0[na];
                    if (vec2 && ((reinterpret_cast<uintptr_t>(g_out) & 7u) == 0u)) {
                        const float v1 = acc[ma][na][1] * ags0[ma] * wgs1[na];
                        *reinterpret_cast<float2*>(g_out + ro + c0) = make_float2(v0, v1);
                    } else {
                        g_out[ro + c0] = v0;
                        if (c1 < N) g_out[ro + c1] = acc[ma][na][1] * ags0[ma] * wgs1[na];
                    }
                }
                if (r1 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r1) * N;
                    const float v0 = acc[ma][na][2] * ags1[ma] * wgs0[na];
                    if (vec2 && ((reinterpret_cast<uintptr_t>(g_out) & 7u) == 0u)) {
                        const float v1 = acc[ma][na][3] * ags1[ma] * wgs1[na];
                        *reinterpret_cast<float2*>(g_out + ro + c0) = make_float2(v0, v1);
                    } else {
                        g_out[ro + c0] = v0;
                        if (c1 < N) g_out[ro + c1] = acc[ma][na][3] * ags1[ma] * wgs1[na];
                    }
                }
            } else {
                uint16_t* g_out = static_cast<uint16_t*>(output);
                if (r0 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r0) * N;
                    const float v0 = acc[ma][na][0] * ags0[ma] * wgs0[na];
                    if (vec2 && ((reinterpret_cast<uintptr_t>(g_out) & 3u) == 0u)) {
                        const float v1 = acc[ma][na][1] * ags0[ma] * wgs1[na];
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(g_out + ro + c0) = *reinterpret_cast<const uint32_t*>(&b2);
                    } else {
                        g_out[ro + c0] = qwen::f32_to_bf16(v0);
                        if (c1 < N) g_out[ro + c1] = qwen::f32_to_bf16(acc[ma][na][1] * ags0[ma] * wgs1[na]);
                    }
                }
                if (r1 < m_cnt) {
                    const int64_t ro = static_cast<int64_t>(m_base + r1) * N;
                    const float v0 = acc[ma][na][2] * ags1[ma] * wgs0[na];
                    if (vec2 && ((reinterpret_cast<uintptr_t>(g_out) & 3u) == 0u)) {
                        const float v1 = acc[ma][na][3] * ags1[ma] * wgs1[na];
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(g_out + ro + c0) = *reinterpret_cast<const uint32_t*>(&b2);
                    } else {
                        g_out[ro + c0] = qwen::f32_to_bf16(v0);
                        if (c1 < N) g_out[ro + c1] = qwen::f32_to_bf16(acc[ma][na][3] * ags1[ma] * wgs1[na]);
                    }
                }
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

inline cudaError_t launch_gemm_nvfp4_tc_prefill(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* w_gs,
    uint8_t** a_fp4_scratch,
    uint8_t** a_bs_scratch,
    float** a_gs_scratch,
    void* output,
    int32_t m,
    int32_t n,
    int32_t k,
    bool out_is_fp32,
    bool enable_pdl,
    cudaStream_t stream
) {
    // Scratch must be provided by caller (cached workspace). Quantize A here.
    const bool use_s33_prefill = dense_s33_prefill_enabled();
    const int32_t q_ctas = 1024;
    cudaError_t lerr = cudaSuccess;
    const bool s33_quant_ok =
        use_s33_prefill && ((k & 63) == 0) && (k <= 4096) &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u);
    if (s33_quant_ok) {
        if (k <= 2048) {
            lerr = qwen::dense_fp8::launch_dense_pdl_aware(
                quantize_dense_act_1x16_nvfp4_kernel<1>,
                dim3(std::max(1, std::min(q_ctas, (m + 7) / 8))), dim3(256), 0, stream, enable_pdl,
                x_bf16, m, *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch, k);
        } else {
            lerr = qwen::dense_fp8::launch_dense_pdl_aware(
                quantize_dense_act_1x16_nvfp4_kernel<2>,
                dim3(std::max(1, std::min(q_ctas, (m + 3) / 4))), dim3(256), 0, stream, enable_pdl,
                x_bf16, m, *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch, k);
        }
    } else {
        lerr = qwen::dense_fp8::launch_dense_pdl_aware(
            qwen_moe_nvfp4::moe_quant_1x16_nvfp4_kernel<false>,
            dim3(std::max(1, std::min(q_ctas, (m + 7) / 8))), dim3(256), 0, stream, enable_pdl,
            x_bf16, static_cast<const int32_t*>(nullptr), m,
            *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch, k);
    }
    if (lerr != cudaSuccess) return lerr;

    if ((k & 127) == 0) {
        const int32_t m_tiles_128 = (m + 127) >> 7;
        const int32_t n_tiles_128 = (n + 127) >> 7;
        const int32_t total_tiles_128 = m_tiles_128 * n_tiles_128;
        if (total_tiles_128 >= 376) {
            const dim3 grid(static_cast<unsigned int>(total_tiles_128));
            if (use_s33_prefill) {
                return out_is_fp32
                    ? qwen::dense_fp8::launch_dense_pdl_aware(
                          gemm_nvfp4_tc_prefill_bk128_s33_kernel<true, 128, 128, 2>,
                          grid, dim3(256), 0, stream, enable_pdl,
                          *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch,
                          w_fp4, w_block_sc, w_gs, output, m, n, k)
                    : qwen::dense_fp8::launch_dense_pdl_aware(
                          gemm_nvfp4_tc_prefill_bk128_s33_kernel<false, 128, 128, 2>,
                          grid, dim3(256), 0, stream, enable_pdl,
                          *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch,
                          w_fp4, w_block_sc, w_gs, output, m, n, k);
            }
            return out_is_fp32
                ? qwen::dense_fp8::launch_dense_pdl_aware(
                      gemm_nvfp4_tc_prefill_bk128_kernel<true, 128, 128, 2>,
                      grid, dim3(256), 0, stream, enable_pdl,
                      *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch,
                      w_fp4, w_block_sc, w_gs, output, m, n, k)
                : qwen::dense_fp8::launch_dense_pdl_aware(
                      gemm_nvfp4_tc_prefill_bk128_kernel<false, 128, 128, 2>,
                      grid, dim3(256), 0, stream, enable_pdl,
                      *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch,
                      w_fp4, w_block_sc, w_gs, output, m, n, k);
        }
        const int32_t m_tiles_64 = (m + 63) >> 6;
        const int32_t total_tiles_64 = m_tiles_64 * n_tiles_128;
        const dim3 grid(static_cast<unsigned int>(std::max(1, total_tiles_64)));
        if (use_s33_prefill) {
            return out_is_fp32
                ? qwen::dense_fp8::launch_dense_pdl_aware(
                      gemm_nvfp4_tc_prefill_bk128_s33_kernel<true, 64, 128, 3>,
                      grid, dim3(256), 0, stream, enable_pdl,
                      *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch,
                      w_fp4, w_block_sc, w_gs, output, m, n, k)
                : qwen::dense_fp8::launch_dense_pdl_aware(
                      gemm_nvfp4_tc_prefill_bk128_s33_kernel<false, 64, 128, 3>,
                      grid, dim3(256), 0, stream, enable_pdl,
                      *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch,
                      w_fp4, w_block_sc, w_gs, output, m, n, k);
        }
        return out_is_fp32
            ? qwen::dense_fp8::launch_dense_pdl_aware(
                  gemm_nvfp4_tc_prefill_bk128_kernel<true, 64, 128, 3>,
                  grid, dim3(256), 0, stream, enable_pdl,
                  *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch,
                  w_fp4, w_block_sc, w_gs, output, m, n, k)
            : qwen::dense_fp8::launch_dense_pdl_aware(
                  gemm_nvfp4_tc_prefill_bk128_kernel<false, 64, 128, 3>,
                  grid, dim3(256), 0, stream, enable_pdl,
                  *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch,
                  w_fp4, w_block_sc, w_gs, output, m, n, k);
    }

    const int32_t m_tiles = (m + 63) >> 6;
    const int32_t n_tiles = (n + 127) >> 7;
    const int32_t total_tiles = m_tiles * n_tiles;
    const dim3 grid(static_cast<unsigned int>(std::max(1, total_tiles)));
    return out_is_fp32
        ? qwen::dense_fp8::launch_dense_pdl_aware(
              gemm_nvfp4_tc_prefill_kernel<true>,
              grid, dim3(256), 0, stream, enable_pdl,
              *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch,
              w_fp4, w_block_sc, w_gs, output, m, n, k)
        : qwen::dense_fp8::launch_dense_pdl_aware(
              gemm_nvfp4_tc_prefill_kernel<false>,
              grid, dim3(256), 0, stream, enable_pdl,
              *a_fp4_scratch, *a_bs_scratch, *a_gs_scratch,
              w_fp4, w_block_sc, w_gs, output, m, n, k);
}

// ---------------------------------------------------------------------------
// Fused NVFP4 lm_head GEMM + greedy argmax.
// Uses RowsPerWarp=4 (16 rows/CTA -> high SM occupancy with up to 752 blocks =
// 4 CTAs/SM on 188 SMs), bank-conflict-free pad72 FP16 (x/32) persistent SMEM,
// 16-byte uint4 weight loads (32 NVFP4 elems/lane) with 2-stage software
// prefetch, paired e4m3x2_to_f32x2 scales, and SM120a cvt.rn.f16x2.e2m1x2 +
// dual __hfma2 chains.
// ---------------------------------------------------------------------------
template <int MaxM, int RowsPerWarp, int FullK = 0>
__global__ void __launch_bounds__(128) lm_head_nvfp4_block_argmax_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t num_blocks
) {
    qwen::qwen_pdl_wait();
    constexpr bool kPersistentX = (FullK > 0);
    constexpr int32_t kStageElems = kPersistentX ? FullK : ((MaxM <= 8) ? 1024 : 512);
    constexpr int32_t kSmemRowStride = qwen_moe_nvfp4::nvfp4_pad72_elems(kStageElems);
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) +
        static_cast<size_t>(MaxM) * 4 * (sizeof(float) + sizeof(int32_t)) <= 49152,
        "lm_head_nvfp4_block_argmax_kernel SMEM exceeds 48 KiB");
    __shared__ __align__(16) uint16_t s_x_raw[MaxM * kSmemRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const int32_t tile_rows = 4 * RowsPerWarp;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();
    const bool vec16 = (kStageElems >= 1024) &&
                       ((K & 31) == 0) &&
                       ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u);

    if constexpr (kPersistentX) {
        for (int32_t t = 0; t < M; ++t) {
            stage_x_nvfp4_pad72<128>(x_bf16, s_x_raw + t * kSmemRowStride, t, 0, K, K, tid);
        }
        __syncthreads();
    }

    float best_v[MaxM];
    int32_t best_i[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) {
        best_v[t] = -INFINITY;
        best_i[t] = V;
    }

    auto consider = [&](int t, float v, int32_t idx) {
        if (idx < V && (best_i[t] >= V || v > best_v[t] || (v == best_v[t] && idx < best_i[t]))) {
            best_v[t] = v;
            best_i[t] = idx;
        }
    };

    const int32_t total_tiles = (V + tile_rows - 1) / tile_rows;
    for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += num_blocks) {
        const int32_t n_base = tile * tile_rows + warp * RowsPerWarp;
        const uint8_t* w_rows[RowsPerWarp];
        const uint8_t* bs_rows[RowsPerWarp];
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int32_t nr = n_base + r;
            w_rows[r] = (nr < V) ? (w_fp4 + static_cast<int64_t>(nr) * k_half) : nullptr;
            bs_rows[r] = (nr < V) ? (w_block_sc + static_cast<int64_t>(nr) * k_blocks) : nullptr;
        }

        float acc[MaxM][RowsPerWarp];
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            #pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) acc[t][r] = 0.0f;
        }

        if constexpr (kPersistentX) {
            if (n_base < V) {
                if (vec16) {
                    const int32_t k_blocks_32 = K >> 5;
                    if (lane < k_blocks_32) {
                        if constexpr (MaxM == 1) {
                            // 2-stage software-pipelined 16B uint4 + paired E4M3 loads.
                            uint4 w_cur[RowsPerWarp];
                            uint16_t bs_cur[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    w_cur[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (lane << 4), pol);
                                    bs_cur[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (lane << 1)));
                                } else {
                                    w_cur[r] = make_uint4(0u, 0u, 0u, 0u);
                                    bs_cur[r] = 0u;
                                }
                            }
                            for (int32_t kb2 = lane; kb2 < k_blocks_32; kb2 += 32) {
                                const int32_t kb2_nxt = kb2 + 32;
                                const bool has_nxt = (kb2_nxt < k_blocks_32);
                                uint4 w_nxt[RowsPerWarp];
                                uint16_t bs_nxt[RowsPerWarp];
                                if (has_nxt) {
                                    #pragma unroll
                                    for (int r = 0; r < RowsPerWarp; ++r) {
                                        if (w_rows[r] != nullptr) {
                                            w_nxt[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (kb2_nxt << 4), pol);
                                            bs_nxt[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (kb2_nxt << 1)));
                                        } else {
                                            w_nxt[r] = make_uint4(0u, 0u, 0u, 0u);
                                            bs_nxt[r] = 0u;
                                        }
                                    }
                                }
                                float2 sf[RowsPerWarp];
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    sf[r] = (w_rows[r] != nullptr)
                                        ? qwen_moe_nvfp4::e4m3x2_to_f32x2(bs_cur[r])
                                        : make_float2(0.0f, 0.0f);
                                }
                                const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(kb2 << 5);
                                uint32_t x_h2[8];
                                qwen_moe_nvfp4::load_x16_h2_smem(s_x_raw + s_off, x_h2);
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        qwen_moe_nvfp4::nvfp4_dot16_hfma2_regs(
                                            w_cur[r].x, w_cur[r].y, sf[r].x * 32.0f, x_h2, acc[0][r]);
                                    }
                                }
                                qwen_moe_nvfp4::load_x16_h2_smem(s_x_raw + s_off + 16, x_h2);
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        qwen_moe_nvfp4::nvfp4_dot16_hfma2_regs(
                                            w_cur[r].z, w_cur[r].w, sf[r].y * 32.0f, x_h2, acc[0][r]);
                                    }
                                }
                                if (has_nxt) {
                                    #pragma unroll
                                    for (int r = 0; r < RowsPerWarp; ++r) {
                                        w_cur[r] = w_nxt[r];
                                        bs_cur[r] = bs_nxt[r];
                                    }
                                }
                            }
                        } else if constexpr (RowsPerWarp <= 2) {
                            // 2-stage software-pipelined 16B uint4 + unpack-once per 16-elem half.
                            uint4 w_cur[RowsPerWarp];
                            uint16_t bs_cur[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    w_cur[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (lane << 4), pol);
                                    bs_cur[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (lane << 1)));
                                } else {
                                    w_cur[r] = make_uint4(0u, 0u, 0u, 0u);
                                    bs_cur[r] = 0u;
                                }
                            }
                            for (int32_t kb2 = lane; kb2 < k_blocks_32; kb2 += 32) {
                                const int32_t kb2_nxt = kb2 + 32;
                                const bool has_nxt = (kb2_nxt < k_blocks_32);
                                uint4 w_nxt[RowsPerWarp];
                                uint16_t bs_nxt[RowsPerWarp];
                                if (has_nxt) {
                                    #pragma unroll
                                    for (int r = 0; r < RowsPerWarp; ++r) {
                                        if (w_rows[r] != nullptr) {
                                            w_nxt[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (kb2_nxt << 4), pol);
                                            bs_nxt[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (kb2_nxt << 1)));
                                        } else {
                                            w_nxt[r] = make_uint4(0u, 0u, 0u, 0u);
                                            bs_nxt[r] = 0u;
                                        }
                                    }
                                }
                                float2 sf[RowsPerWarp];
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        const float2 s2 = qwen_moe_nvfp4::e4m3x2_to_f32x2(bs_cur[r]);
                                        sf[r] = make_float2(s2.x * 32.0f, s2.y * 32.0f);
                                    } else {
                                        sf[r] = make_float2(0.0f, 0.0f);
                                    }
                                }
                                const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(kb2 << 5);
                                uint32_t hw[RowsPerWarp][8];
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        nvfp4_unpack16_to_h2(w_cur[r].x, w_cur[r].y, hw[r]);
                                    }
                                }
                                #pragma unroll
                                for (int t = 0; t < MaxM; ++t) {
                                    if (t >= M) break;
                                    const uint16_t* sx = s_x_raw + t * kSmemRowStride + s_off;
                                    uint32_t x_h2[8];
                                    qwen_moe_nvfp4::load_x16_h2_smem(sx, x_h2);
                                    #pragma unroll
                                    for (int r = 0; r < RowsPerWarp; ++r) {
                                        if (w_rows[r] != nullptr) {
                                            nvfp4_dot16_unpacked_hfma2(hw[r], sf[r].x, x_h2, acc[t][r]);
                                        }
                                    }
                                }
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        nvfp4_unpack16_to_h2(w_cur[r].z, w_cur[r].w, hw[r]);
                                    }
                                }
                                #pragma unroll
                                for (int t = 0; t < MaxM; ++t) {
                                    if (t >= M) break;
                                    const uint16_t* sx = s_x_raw + t * kSmemRowStride + s_off + 16;
                                    uint32_t x_h2[8];
                                    qwen_moe_nvfp4::load_x16_h2_smem(sx, x_h2);
                                    #pragma unroll
                                    for (int r = 0; r < RowsPerWarp; ++r) {
                                        if (w_rows[r] != nullptr) {
                                            nvfp4_dot16_unpacked_hfma2(hw[r], sf[r].y, x_h2, acc[t][r]);
                                        }
                                    }
                                }
                                if (has_nxt) {
                                    #pragma unroll
                                    for (int r = 0; r < RowsPerWarp; ++r) {
                                        w_cur[r] = w_nxt[r];
                                        bs_cur[r] = bs_nxt[r];
                                    }
                                }
                            }
                        } else {
                            for (int32_t kb2 = lane; kb2 < k_blocks_32; kb2 += 32) {
                                uint4 raw_w[RowsPerWarp];
                                uint16_t raw_bs[RowsPerWarp];
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        raw_w[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (kb2 << 4), pol);
                                        raw_bs[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (kb2 << 1)));
                                    } else {
                                        raw_w[r] = make_uint4(0u, 0u, 0u, 0u);
                                        raw_bs[r] = 0u;
                                    }
                                }
                                float2 sf[RowsPerWarp];
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        const float2 s2 = qwen_moe_nvfp4::e4m3x2_to_f32x2(raw_bs[r]);
                                        sf[r] = make_float2(s2.x * 32.0f, s2.y * 32.0f);
                                    } else {
                                        sf[r] = make_float2(0.0f, 0.0f);
                                    }
                                }
                                const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(kb2 << 5);
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] == nullptr) continue;
                                    uint32_t hw[8];
                                    nvfp4_unpack16_to_h2(raw_w[r].x, raw_w[r].y, hw);
                                    #pragma unroll
                                    for (int t = 0; t < MaxM; ++t) {
                                        if (t >= M) break;
                                        const uint16_t* sx = s_x_raw + t * kSmemRowStride + s_off;
                                        uint32_t x_h2[8];
                                        qwen_moe_nvfp4::load_x16_h2_smem(sx, x_h2);
                                        nvfp4_dot16_unpacked_hfma2(hw, sf[r].x, x_h2, acc[t][r]);
                                    }
                                    nvfp4_unpack16_to_h2(raw_w[r].z, raw_w[r].w, hw);
                                    #pragma unroll
                                    for (int t = 0; t < MaxM; ++t) {
                                        if (t >= M) break;
                                        const uint16_t* sx = s_x_raw + t * kSmemRowStride + s_off + 16;
                                        uint32_t x_h2[8];
                                        qwen_moe_nvfp4::load_x16_h2_smem(sx, x_h2);
                                        nvfp4_dot16_unpacked_hfma2(hw, sf[r].y, x_h2, acc[t][r]);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (int32_t step_off = 0; step_off < K; step_off += 512) {
                        const int32_t k_off = step_off + lane * 16;
                        if (k_off >= K) break;
                        const int32_t kb = k_off >> 4;
                        const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_off);
                        uint64_t raw_w[RowsPerWarp];
                        uint8_t raw_bs[RowsPerWarp];
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            if (w_rows[r] != nullptr) {
                                raw_w[r] = qwen_moe_nvfp4::ld_nvfp4_u64_pol<true>(w_rows[r] + (kb << 3), pol);
                                raw_bs[r] = __ldg(bs_rows[r] + kb);
                            } else {
                                raw_w[r] = 0ull;
                                raw_bs[r] = 0u;
                            }
                        }
                        float sf_vals[RowsPerWarp];
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            sf_vals[r] = (w_rows[r] != nullptr)
                                ? (qwen_moe_nvfp4::e4m3_to_f32(raw_bs[r]) * 32.0f)
                                : 0.0f;
                        }
                        #pragma unroll
                        for (int t = 0; t < MaxM; ++t) {
                            if (t >= M) break;
                            uint32_t x_h2[8];
                            qwen_moe_nvfp4::load_x16_h2_smem(s_x_raw + t * kSmemRowStride + s_off, x_h2);
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] == nullptr) continue;
                                qwen_moe_nvfp4::nvfp4_dot16_hfma2_regs(
                                    static_cast<uint32_t>(raw_w[r]),
                                    static_cast<uint32_t>(raw_w[r] >> 32),
                                    sf_vals[r], x_h2, acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else {
            for (int32_t k_base = 0; k_base < K; k_base += kStageElems) {
                const int32_t k_rem = min(kStageElems, K - k_base);
                for (int32_t t = 0; t < M; ++t) {
                    stage_x_nvfp4_pad72<128>(
                        x_bf16, s_x_raw + t * kSmemRowStride, t, k_base, k_rem, K, tid);
                }
                __syncthreads();
                if (n_base < V) {
                    if (vec16) {
                        const int32_t k_local = lane * 32;
                        if (k_local < k_rem) {
                            const int32_t kb2 = (k_base + k_local) >> 5;
                            const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_local);
                            uint4 raw_w[RowsPerWarp];
                            uint16_t raw_bs[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    raw_w[r] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_rows[r] + (kb2 << 4), pol);
                                    raw_bs[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + (kb2 << 1)));
                                } else {
                                    raw_w[r] = make_uint4(0u, 0u, 0u, 0u);
                                    raw_bs[r] = 0u;
                                }
                            }
                            float2 sf[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                sf[r] = (w_rows[r] != nullptr)
                                    ? qwen_moe_nvfp4::e4m3x2_to_f32x2(raw_bs[r])
                                    : make_float2(0.0f, 0.0f);
                            }
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                const uint16_t* sx = s_x_raw + t * kSmemRowStride + s_off;
                                uint32_t x_h2[8];
                                qwen_moe_nvfp4::load_x16_h2_smem(sx, x_h2);
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        qwen_moe_nvfp4::nvfp4_dot16_hfma2_regs(
                                            raw_w[r].x, raw_w[r].y, sf[r].x * 32.0f, x_h2, acc[t][r]);
                                    }
                                }
                                qwen_moe_nvfp4::load_x16_h2_smem(sx + 16, x_h2);
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] != nullptr) {
                                        qwen_moe_nvfp4::nvfp4_dot16_hfma2_regs(
                                            raw_w[r].z, raw_w[r].w, sf[r].y * 32.0f, x_h2, acc[t][r]);
                                    }
                                }
                            }
                        }
                    } else {
                        for (int32_t step_off = 0; step_off < k_rem; step_off += 512) {
                            const int32_t k_local = step_off + lane * 16;
                            if (k_local >= k_rem) break;
                            const int32_t k_off = k_base + k_local;
                            const int32_t kb = k_off >> 4;
                            const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_local);
                            uint64_t raw_w[RowsPerWarp];
                            uint8_t raw_bs[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] != nullptr) {
                                    raw_w[r] = qwen_moe_nvfp4::ld_nvfp4_u64_pol<true>(w_rows[r] + (kb << 3), pol);
                                    raw_bs[r] = __ldg(bs_rows[r] + kb);
                                } else {
                                    raw_w[r] = 0ull;
                                    raw_bs[r] = 0u;
                                }
                            }
                            float sf_vals[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                sf_vals[r] = (w_rows[r] != nullptr)
                                    ? (qwen_moe_nvfp4::e4m3_to_f32(raw_bs[r]) * 32.0f)
                                    : 0.0f;
                            }
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                uint32_t x_h2[8];
                                qwen_moe_nvfp4::load_x16_h2_smem(s_x_raw + t * kSmemRowStride + s_off, x_h2);
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    if (w_rows[r] == nullptr) continue;
                                    qwen_moe_nvfp4::nvfp4_dot16_hfma2_regs(
                                        static_cast<uint32_t>(raw_w[r]),
                                        static_cast<uint32_t>(raw_w[r] >> 32),
                                        sf_vals[r], x_h2, acc[t][r]);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int32_t nr = n_base + r;
            if (nr >= V) break;
            const float scale = (lane == 0) ? __ldg(row_gs + nr) : 0.0f;
            #pragma unroll
            for (int t = 0; t < MaxM; ++t) {
                if (t >= M) break;
                const float sum = qwen::warp_sum(acc[t][r]);
                if (lane == 0) {
                    consider(t, sum * scale, nr);
                }
            }
        }
    }

    __shared__ float s_bval[MaxM][4];
    __shared__ int32_t s_bidx[MaxM][4];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            s_bval[t][warp] = best_v[t];
            s_bidx[t][warp] = best_i[t];
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        const int32_t t = lane;
        float bv = -INFINITY;
        int32_t bi = V;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float v = s_bval[t][w];
            const int32_t idx = s_bidx[t][w];
            if (idx < V && (bi >= V || v > bv || (v == bv && idx < bi))) {
                bv = v;
                bi = idx;
            }
        }
        const int64_t out_slot = static_cast<int64_t>(t) * num_blocks + static_cast<int32_t>(blockIdx.x);
        block_vals[out_slot] = bv;
        block_idxs[out_slot] = bi;
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Persistent FP16 Tensor-Core NVFP4 LM-head argmax kernel for 5 <= M <= 8.
// Stages all M x K activations once into bank-conflict-free SMEM (row stride
// FullK + 8 -> 4 banks/row -> 0 conflicts on ldmatrix.x4, 33.2 KiB <= 48 KiB ->
// 2 CTAs/SM = 376 CTAs on 188-SM Blackwell), zero in-loop __syncthreads(),
// 4 warps x 2 m16n8 atoms = 64 vocab rows/tile, 1 (best_v, best_i) pair/thread.
// ---------------------------------------------------------------------------
template <int32_t MaxM, int32_t kBN, int32_t FullK>
__global__ void __launch_bounds__(128) lm_head_nvfp4_tc_argmax_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t num_blocks
) {
    static_assert(MaxM == 8, "lm_head_nvfp4_tc_argmax_kernel expects MaxM == 8");
    static_assert(kBN == 64, "lm_head_nvfp4_tc_argmax_kernel expects kBN == 64 (4 warps x 2 atoms)");
    static_assert((FullK & 63) == 0, "FullK must be a multiple of 64");
    constexpr int32_t kRowStride = FullK + 8;
    constexpr int32_t kNAtoms = 2;
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kRowStride) * sizeof(uint16_t) +
        8 * sizeof(uint16_t) +
        static_cast<size_t>(MaxM) * 4 * (sizeof(float) + sizeof(int32_t)) <= 49152,
        "lm_head_nvfp4_tc_argmax_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t sA[MaxM][kRowStride];
    __shared__ __align__(16) uint16_t sZero[8];
    __shared__ float s_bval[MaxM][4];
    __shared__ int32_t s_bidx[MaxM][4];

    qwen::qwen_pdl_wait();

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const int32_t num_chunks = K >> 7;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    if (tid < 8) {
        sZero[tid] = 0u;
    }
    stage_x_bf16_to_f16_smem<128, kRowStride>(x_bf16, &sA[0][0], M, 0, K, K, tid);
    __syncthreads();

    float best_v = -INFINITY;
    int32_t best_i = V;
    auto consider = [&](float v, int32_t idx) {
        if (idx < V && (best_i >= V || v > best_v || (v == best_v && idx < best_i))) {
            best_v = v;
            best_i = idx;
        }
    };

    const int32_t total_tiles = (V + kBN - 1) / kBN;
    for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += num_blocks) {
        const int32_t n_warp = tile * kBN + warp * (kNAtoms * 8);
        if (n_warp >= V) break;

        const uint8_t* w_row_ptr[kNAtoms];
        const uint8_t* bs_row_ptr[kNAtoms];
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            const int32_t nr = n_warp + a * 8 + gid;
            if (nr < V) {
                w_row_ptr[a] = w_fp4 + static_cast<int64_t>(nr) * k_half + (tg << 4);
                bs_row_ptr[a] = w_block_sc + static_cast<int64_t>(nr) * k_blocks + (tg << 1);
            } else {
                w_row_ptr[a] = nullptr;
                bs_row_ptr[a] = nullptr;
            }
        }

        auto load_chunk_w = [&](int32_t chunk, uint4 (&wq)[kNAtoms], uint16_t (&bsq)[kNAtoms]) {
            const int32_t k_off = chunk << 7;
            #pragma unroll
            for (int32_t a = 0; a < kNAtoms; ++a) {
                if (w_row_ptr[a] != nullptr) {
                    wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_row_ptr[a] + (k_off >> 1), pol);
                    bsq[a] = __ldg(reinterpret_cast<const uint16_t*>(bs_row_ptr[a] + (k_off >> 4)));
                } else {
                    wq[a] = make_uint4(0u, 0u, 0u, 0u);
                    bsq[a] = 0u;
                }
            }
        };

        float acc[kNAtoms][4];
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            acc[a][0] = 0.0f;
            acc[a][1] = 0.0f;
            acc[a][2] = 0.0f;
            acc[a][3] = 0.0f;
        }

        uint4 wq_cur[kNAtoms];
        uint16_t bsq_cur[kNAtoms];
        load_chunk_w(0, wq_cur, bsq_cur);

        for (int32_t c = 0; c < num_chunks; ++c) {
            const int32_t c_nxt = c + 1;
            uint4 wq_nxt[kNAtoms];
            uint16_t bsq_nxt[kNAtoms];
            if (c_nxt < num_chunks) {
                load_chunk_w(c_nxt, wq_nxt, bsq_nxt);
            }
            nvfp4_f16tc_mma_chunk128<MaxM, kNAtoms, kRowStride>(
                &sA[0][0], sZero, M, c << 7, wq_cur, bsq_cur, lane, acc);
            if (c_nxt < num_chunks) {
                #pragma unroll
                for (int32_t a = 0; a < kNAtoms; ++a) {
                    wq_cur[a] = wq_nxt[a];
                    bsq_cur[a] = bsq_nxt[a];
                }
            }
        }

        if (gid < M) {
            const int32_t c0 = n_warp + (tg << 1);
            const int32_t c1 = c0 + 1;
            const int32_t c2 = n_warp + 8 + (tg << 1);
            const int32_t c3 = c2 + 1;
            if (c0 < V) consider(acc[0][0] * __ldg(row_gs + c0), c0);
            if (c1 < V) consider(acc[0][1] * __ldg(row_gs + c1), c1);
            if (c2 < V) consider(acc[1][0] * __ldg(row_gs + c2), c2);
            if (c3 < V) consider(acc[1][1] * __ldg(row_gs + c3), c3);
        }
    }

    // Reduce (best_v, best_i) across the 4 lanes of each token quad (tg = 0..3).
    #pragma unroll
    for (int offset = 2; offset >= 1; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
        consider(ov, oi);
    }

    if (tg == 0 && gid < M) {
        s_bval[gid][warp] = best_v;
        s_bidx[gid][warp] = best_i;
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        const int32_t t = lane;
        float bv = -INFINITY;
        int32_t bi = V;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float v = s_bval[t][w];
            const int32_t idx = s_bidx[t][w];
            if (idx < V && (bi >= V || v > bv || (v == bv && idx < bi))) {
                bv = v;
                bi = idx;
            }
        }
        const int64_t out_slot = static_cast<int64_t>(t) * num_blocks + static_cast<int32_t>(blockIdx.x);
        block_vals[out_slot] = bv;
        block_idxs[out_slot] = bi;
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Sprint 33B Optimized Persistent FP16-TC NVFP4 LM-head argmax (5 <= M <= 8).
// Keeps exact 376 CTAs (2 CTAs/SM, kBN=64, 32.4 KiB SMEM — per S26) while:
// 1. 2-ahead cross-tile software prefetch (wq0, wq1, wq2): doubles HBM MLP
//    from 1.54 MB -> 3.08 MB across GPU (zero occupancy loss at 2 CTAs/SM)
//    and eliminates all ~11 cold tile-boundary HBM latency stalls per CTA.
// 2. Pre-PDL prefetch of tile-0 chunks 0 & 1 before qwen_pdl_wait().
// 3. 4x fewer MIO SHFLs via nvfp4_f16tc_mma_chunk128_opt (10 vs 40 SHFLs/chunk).
// 4. Streaming L1::no_allocate.L2::evict_first.L2::256B on BOTH w_fp4 & w_block_sc.
// 5. Division-free K=2048 stage_x + vectorized float2 row_gs epilogue.
// Requires num_chunks = K / 128 >= 2 (dispatched when 256 <= K <= 2048).
// ---------------------------------------------------------------------------
template <int32_t MaxM, int32_t kBN, int32_t FullK>
__global__ void __launch_bounds__(128) lm_head_nvfp4_tc_argmax_s33_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t num_blocks
) {
    static_assert(MaxM == 8, "lm_head_nvfp4_tc_argmax_s33_kernel expects MaxM == 8");
    static_assert(kBN == 64, "lm_head_nvfp4_tc_argmax_s33_kernel expects kBN == 64");
    static_assert(FullK == 2048, "lm_head_nvfp4_tc_argmax_s33_kernel expects FullK == 2048");
    constexpr int32_t kRowStride = FullK + 8;
    constexpr int32_t kNAtoms = 2;
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kRowStride) * sizeof(uint16_t) +
        8 * sizeof(uint16_t) +
        static_cast<size_t>(MaxM) * 4 * (sizeof(float) + sizeof(int32_t)) <= 49152,
        "lm_head_nvfp4_tc_argmax_s33_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t sA[MaxM][kRowStride];
    __shared__ __align__(16) uint16_t sZero[8];
    __shared__ float s_bval[MaxM][4];
    __shared__ int32_t s_bidx[MaxM][4];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const int32_t num_chunks = K >> 7;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();
    const int32_t total_tiles = (V + kBN - 1) / kBN;

    auto init_tile_ptrs = [&](int32_t tile, const uint8_t* (&wp)[kNAtoms], const uint8_t* (&bsp)[kNAtoms]) {
        const int32_t n_warp = tile * kBN + warp * (kNAtoms * 8);
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            const int32_t nr = n_warp + a * 8 + gid;
            if (nr < V) {
                wp[a] = w_fp4 + static_cast<int64_t>(nr) * k_half + (tg << 4);
                bsp[a] = w_block_sc + static_cast<int64_t>(nr) * k_blocks + (tg << 1);
            } else {
                wp[a] = nullptr;
                bsp[a] = nullptr;
            }
        }
    };

    auto load_chunk_w = [&](const uint8_t* const (&wp)[kNAtoms],
                            const uint8_t* const (&bsp)[kNAtoms],
                            int32_t chunk,
                            uint4 (&wq)[kNAtoms],
                            uint16_t (&bsq)[kNAtoms]) {
        const int32_t k_off = chunk << 7;
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            if (wp[a] != nullptr) {
                wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(wp[a] + (k_off >> 1), pol);
                bsq[a] = ld_nvfp4_u16_pol<true>(bsp[a] + (k_off >> 4), pol);
            } else {
                wq[a] = make_uint4(0u, 0u, 0u, 0u);
                bsq[a] = 0u;
            }
        }
    };

    // Pre-PDL 2-ahead prefetch of tile-0 chunks 0 & 1 (hides cold HBM latency behind PDL + stage_x).
    const int32_t first_tile = static_cast<int32_t>(blockIdx.x);
    const uint8_t* wp_cur[kNAtoms] = {nullptr, nullptr};
    const uint8_t* bsp_cur[kNAtoms] = {nullptr, nullptr};
    uint4 wq0[kNAtoms];
    uint16_t bsq0[kNAtoms];
    uint4 wq1[kNAtoms];
    uint16_t bsq1[kNAtoms];
    if (first_tile < total_tiles) {
        init_tile_ptrs(first_tile, wp_cur, bsp_cur);
        load_chunk_w(wp_cur, bsp_cur, 0, wq0, bsq0);
        load_chunk_w(wp_cur, bsp_cur, 1, wq1, bsq1);
    }

    if (tid < 8) {
        sZero[tid] = 0u;
    }

    qwen::qwen_pdl_wait();

    if (K == FullK) {
        stage_x_bf16_to_f16_smem_pow2<128, kRowStride, FullK>(x_bf16, &sA[0][0], M, 0, K, tid);
    } else {
        stage_x_bf16_to_f16_smem<128, kRowStride>(x_bf16, &sA[0][0], M, 0, K, K, tid);
    }
    __syncthreads();

    float best_v = -INFINITY;
    int32_t best_i = V;
    auto consider = [&](float v, int32_t idx) {
        if (idx < V && (best_i >= V || v > best_v || (v == best_v && idx < best_i))) {
            best_v = v;
            best_i = idx;
        }
    };
    const bool rgs_aligned8 = ((reinterpret_cast<uintptr_t>(row_gs) & 7u) == 0u);

    for (int32_t tile = first_tile; tile < total_tiles; tile += num_blocks) {
        const int32_t n_warp = tile * kBN + warp * (kNAtoms * 8);
        if (n_warp >= V) break;

        const int32_t next_tile = tile + num_blocks;
        const bool has_next_tile = (next_tile < total_tiles);
        const uint8_t* wp_nxt[kNAtoms] = {nullptr, nullptr};
        const uint8_t* bsp_nxt[kNAtoms] = {nullptr, nullptr};
        if (has_next_tile) {
            init_tile_ptrs(next_tile, wp_nxt, bsp_nxt);
        }

        float acc[kNAtoms][4];
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            acc[a][0] = 0.0f;
            acc[a][1] = 0.0f;
            acc[a][2] = 0.0f;
            acc[a][3] = 0.0f;
        }

        for (int32_t c = 0; c < num_chunks; ++c) {
            uint4 wq2[kNAtoms];
            uint16_t bsq2[kNAtoms];
            const int32_t c_pf = c + 2;
            if (c_pf < num_chunks) {
                load_chunk_w(wp_cur, bsp_cur, c_pf, wq2, bsq2);
            } else if (has_next_tile) {
                load_chunk_w(wp_nxt, bsp_nxt, c_pf - num_chunks, wq2, bsq2);
            }

            nvfp4_f16tc_mma_chunk128_opt<MaxM, kNAtoms, kRowStride>(
                &sA[0][0], sZero, M, c << 7, wq0, bsq0, lane, acc);

            #pragma unroll
            for (int32_t a = 0; a < kNAtoms; ++a) {
                wq0[a] = wq1[a];
                bsq0[a] = bsq1[a];
            }
            if (c_pf < num_chunks || has_next_tile) {
                #pragma unroll
                for (int32_t a = 0; a < kNAtoms; ++a) {
                    wq1[a] = wq2[a];
                    bsq1[a] = bsq2[a];
                }
            }
        }

        if (has_next_tile) {
            #pragma unroll
            for (int32_t a = 0; a < kNAtoms; ++a) {
                wp_cur[a] = wp_nxt[a];
                bsp_cur[a] = bsp_nxt[a];
            }
        }

        if (gid < M) {
            const int32_t c0 = n_warp + (tg << 1);
            const int32_t c1 = c0 + 1;
            const int32_t c2 = n_warp + 8 + (tg << 1);
            const int32_t c3 = c2 + 1;
            if (c1 < V && rgs_aligned8) {
                const float2 g01 = __ldg(reinterpret_cast<const float2*>(row_gs + c0));
                consider(acc[0][0] * g01.x, c0);
                consider(acc[0][1] * g01.y, c1);
            } else {
                if (c0 < V) consider(acc[0][0] * __ldg(row_gs + c0), c0);
                if (c1 < V) consider(acc[0][1] * __ldg(row_gs + c1), c1);
            }
            if (c3 < V && rgs_aligned8) {
                const float2 g23 = __ldg(reinterpret_cast<const float2*>(row_gs + c2));
                consider(acc[1][0] * g23.x, c2);
                consider(acc[1][1] * g23.y, c3);
            } else {
                if (c2 < V) consider(acc[1][0] * __ldg(row_gs + c2), c2);
                if (c3 < V) consider(acc[1][1] * __ldg(row_gs + c3), c3);
            }
        }
    }

    #pragma unroll
    for (int offset = 2; offset >= 1; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, offset);
        consider(ov, oi);
    }

    if (tg == 0 && gid < M) {
        s_bval[gid][warp] = best_v;
        s_bidx[gid][warp] = best_i;
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        const int32_t t = lane;
        float bv = -INFINITY;
        int32_t bi = V;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float v = s_bval[t][w];
            const int32_t idx = s_bidx[t][w];
            if (idx < V && (bi >= V || v > bv || (v == bv && idx < bi))) {
                bv = v;
                bi = idx;
            }
        }
        const int64_t out_slot = static_cast<int64_t>(t) * num_blocks + static_cast<int32_t>(blockIdx.x);
        block_vals[out_slot] = bv;
        block_idxs[out_slot] = bi;
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Persistent FP16 Tensor-Core NVFP4 LM-head argmax kernel for 9 <= M <= 16.
// Streams BK = 128 in 2-stage double-buffered SMEM (sA[2][16][136] = 8.7 KiB,
// total static SMEM = 9.2 KiB <= 48 KiB, zero bank conflicts on ldmatrix.x4),
// 4 warps x 2 m16n8 atoms = 64 vocab rows/tile, persistent 376 CTAs, tracking
// (best_v0, best_i0) for r0 = gid (0..7) and (best_v1, best_i1) for r1 = gid + 8
// (8..15) in 4 regs/thread (zero spills, 1 weight pass for all 16 tokens).
// Works for any K divisible by 128 and any V >= 1 (no per-warp early break).
// ---------------------------------------------------------------------------
template <int32_t kBN = 64>
__global__ void __launch_bounds__(128) lm_head_nvfp4_tc_argmax_m16_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t num_blocks
) {
    constexpr int32_t MaxM = 16;
    constexpr int32_t kBK = 128;
    constexpr int32_t kRowStride = kBK + 8;  // 136 halfs -> 16B aligned, 4 banks/row -> 0 bank conflicts
    constexpr int32_t kNAtoms = 2;
    static_assert(kBN == 64, "lm_head_nvfp4_tc_argmax_m16_kernel expects kBN == 64 (4 warps x 2 atoms)");
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");
    static_assert(
        static_cast<size_t>(2) * static_cast<size_t>(MaxM) * static_cast<size_t>(kRowStride) * sizeof(uint16_t) +
        8 * sizeof(uint16_t) +
        static_cast<size_t>(MaxM) * 4 * (sizeof(float) + sizeof(int32_t)) <= 49152,
        "lm_head_nvfp4_tc_argmax_m16_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t sA[2][MaxM][kRowStride];
    __shared__ __align__(16) uint16_t sZero[8];
    __shared__ float s_bval[MaxM][4];
    __shared__ int32_t s_bidx[MaxM][4];

    qwen::qwen_pdl_wait();

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t r0 = gid;
    const int32_t r1 = gid + 8;
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const int32_t num_chunks = K >> 7;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    if (tid < 8) {
        sZero[tid] = 0u;
    }

    float best_v0 = -INFINITY;
    int32_t best_i0 = V;
    float best_v1 = -INFINITY;
    int32_t best_i1 = V;
    auto consider0 = [&](float v, int32_t idx) {
        if (idx < V && (best_i0 >= V || v > best_v0 || (v == best_v0 && idx < best_i0))) {
            best_v0 = v;
            best_i0 = idx;
        }
    };
    auto consider1 = [&](float v, int32_t idx) {
        if (idx < V && (best_i1 >= V || v > best_v1 || (v == best_v1 && idx < best_i1))) {
            best_v1 = v;
            best_i1 = idx;
        }
    };

    const int32_t total_tiles = (V + kBN - 1) / kBN;
    int32_t buf = 0;
    if (static_cast<int32_t>(blockIdx.x) < total_tiles && num_chunks > 0) {
        stage_x_bf16_to_f16_smem<128, kRowStride>(x_bf16, &sA[0][0][0], M, 0, kBK, K, tid);
        __syncthreads();
    }

    for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += num_blocks) {
        const int32_t n_warp = tile * kBN + warp * (kNAtoms * 8);
        const bool has_next_tile = (tile + num_blocks < total_tiles);

        const uint8_t* w_row_ptr[kNAtoms];
        const uint8_t* bs_row_ptr[kNAtoms];
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            const int32_t nr = n_warp + a * 8 + gid;
            if (nr < V) {
                w_row_ptr[a] = w_fp4 + static_cast<int64_t>(nr) * k_half + (tg << 4);
                bs_row_ptr[a] = w_block_sc + static_cast<int64_t>(nr) * k_blocks + (tg << 1);
            } else {
                w_row_ptr[a] = nullptr;
                bs_row_ptr[a] = nullptr;
            }
        }

        auto load_chunk_w = [&](int32_t chunk, uint4 (&wq)[kNAtoms], uint16_t (&bsq)[kNAtoms]) {
            const int32_t k_off = chunk << 7;
            #pragma unroll
            for (int32_t a = 0; a < kNAtoms; ++a) {
                if (w_row_ptr[a] != nullptr) {
                    wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_row_ptr[a] + (k_off >> 1), pol);
                    bsq[a] = __ldg(reinterpret_cast<const uint16_t*>(bs_row_ptr[a] + (k_off >> 4)));
                } else {
                    wq[a] = make_uint4(0u, 0u, 0u, 0u);
                    bsq[a] = 0u;
                }
            }
        };

        float acc[kNAtoms][4];
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            acc[a][0] = 0.0f;
            acc[a][1] = 0.0f;
            acc[a][2] = 0.0f;
            acc[a][3] = 0.0f;
        }

        uint4 wq_cur[kNAtoms];
        uint16_t bsq_cur[kNAtoms];
        if (num_chunks > 0) {
            load_chunk_w(0, wq_cur, bsq_cur);
        }

        for (int32_t c = 0; c < num_chunks; ++c) {
            const int32_t nxt = buf ^ 1;
            const bool has_next_chunk = (c + 1 < num_chunks);
            uint4 wq_nxt[kNAtoms];
            uint16_t bsq_nxt[kNAtoms];
            if (has_next_chunk) {
                load_chunk_w(c + 1, wq_nxt, bsq_nxt);
                stage_x_bf16_to_f16_smem<128, kRowStride>(
                    x_bf16, &sA[nxt][0][0], M, (c + 1) << 7, kBK, K, tid);
            } else if (has_next_tile) {
                stage_x_bf16_to_f16_smem<128, kRowStride>(
                    x_bf16, &sA[nxt][0][0], M, 0, kBK, K, tid);
            }

            nvfp4_f16tc_mma_chunk128<MaxM, kNAtoms, kRowStride>(
                &sA[buf][0][0], sZero, M, 0, wq_cur, bsq_cur, lane, acc);

            if (has_next_chunk) {
                #pragma unroll
                for (int32_t a = 0; a < kNAtoms; ++a) {
                    wq_cur[a] = wq_nxt[a];
                    bsq_cur[a] = bsq_nxt[a];
                }
                buf = nxt;
                __syncthreads();
            } else if (has_next_tile) {
                buf = nxt;
                __syncthreads();
            }
        }

        const int32_t c0 = n_warp + (tg << 1);
        const int32_t c1 = c0 + 1;
        const int32_t c2 = n_warp + 8 + (tg << 1);
        const int32_t c3 = c2 + 1;
        const float gs0 = (c0 < V) ? __ldg(row_gs + c0) : 0.0f;
        const float gs1 = (c1 < V) ? __ldg(row_gs + c1) : 0.0f;
        const float gs2 = (c2 < V) ? __ldg(row_gs + c2) : 0.0f;
        const float gs3 = (c3 < V) ? __ldg(row_gs + c3) : 0.0f;
        if (r0 < M) {
            if (c0 < V) consider0(acc[0][0] * gs0, c0);
            if (c1 < V) consider0(acc[0][1] * gs1, c1);
            if (c2 < V) consider0(acc[1][0] * gs2, c2);
            if (c3 < V) consider0(acc[1][1] * gs3, c3);
        }
        if (r1 < M) {
            if (c0 < V) consider1(acc[0][2] * gs0, c0);
            if (c1 < V) consider1(acc[0][3] * gs1, c1);
            if (c2 < V) consider1(acc[1][2] * gs2, c2);
            if (c3 < V) consider1(acc[1][3] * gs3, c3);
        }
    }

    // Reduce (best_v0, best_i0) and (best_v1, best_i1) across the 4 lanes of each quad (tg = 0..3).
    #pragma unroll
    for (int offset = 2; offset >= 1; offset >>= 1) {
        const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, best_v0, offset);
        const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, best_i0, offset);
        consider0(ov0, oi0);
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, best_v1, offset);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, best_i1, offset);
        consider1(ov1, oi1);
    }

    if (tg == 0) {
        if (r0 < M) {
            s_bval[r0][warp] = best_v0;
            s_bidx[r0][warp] = best_i0;
        }
        if (r1 < M) {
            s_bval[r1][warp] = best_v1;
            s_bidx[r1][warp] = best_i1;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        const int32_t t = lane;
        float bv = -INFINITY;
        int32_t bi = V;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float v = s_bval[t][w];
            const int32_t idx = s_bidx[t][w];
            if (idx < V && (bi >= V || v > bv || (v == bv && idx < bi))) {
                bv = v;
                bi = idx;
            }
        }
        const int64_t out_slot = static_cast<int64_t>(t) * num_blocks + static_cast<int32_t>(blockIdx.x);
        block_vals[out_slot] = bv;
        block_idxs[out_slot] = bi;
    }
    qwen::qwen_pdl_trigger();
}

inline cudaError_t launch_lm_head_nvfp4_argmax_tile(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    int32_t* out_ids,
    float* block_vals,
    int32_t* block_idxs,
    int32_t m,
    int32_t vocab_size,
    int32_t hidden_size,
    int32_t num_blocks,
    bool enable_pdl,
    cudaStream_t stream
) {
    constexpr int32_t kRowsPerWarp = 4;
    const dim3 grid1(static_cast<unsigned int>(num_blocks));
    const dim3 block1(128);
    cudaError_t err = cudaSuccess;
    if (m == 1) {
        if (hidden_size <= 2048) {
            err = qwen::dense_fp8::launch_dense_pdl_aware(
                lm_head_nvfp4_block_argmax_kernel<1, kRowsPerWarp, 2048>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else if (hidden_size <= 4096) {
            err = qwen::dense_fp8::launch_dense_pdl_aware(
                lm_head_nvfp4_block_argmax_kernel<1, kRowsPerWarp, 4096>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else {
            err = qwen::dense_fp8::launch_dense_pdl_aware(
                lm_head_nvfp4_block_argmax_kernel<1, kRowsPerWarp, 0>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        }
    } else if (m <= 4) {
        if (hidden_size <= 2048) {
            err = qwen::dense_fp8::launch_dense_pdl_aware(
                lm_head_nvfp4_block_argmax_kernel<4, kRowsPerWarp, 2048>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else {
            err = qwen::dense_fp8::launch_dense_pdl_aware(
                lm_head_nvfp4_block_argmax_kernel<4, kRowsPerWarp, 0>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        }
    } else if (m <= 8) {
        // For 5 <= M <= 8 with K <= 2048 (K % 128 == 0) and aligned weights,
        // use the persistent FP16 Tensor-Core argmax kernel (64 vocab rows/tile,
        // 33.2 KiB SMEM -> 2 CTAs/SM = 376 CTAs, zero in-loop barriers).
        const bool use_tc_argmax = (hidden_size <= 2048) && ((hidden_size & 127) == 0) &&
            ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u);
        if (use_tc_argmax) {
            if (dense_s33_decode_enabled() && hidden_size >= 256) {
                err = qwen::dense_fp8::launch_dense_pdl_aware(
                    lm_head_nvfp4_tc_argmax_s33_kernel<8, 64, 2048>, grid1, block1, 0, stream, enable_pdl,
                    x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            } else {
                err = qwen::dense_fp8::launch_dense_pdl_aware(
                    lm_head_nvfp4_tc_argmax_kernel<8, 64, 2048>, grid1, block1, 0, stream, enable_pdl,
                    x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            }
        } else if (hidden_size <= 2048) {
            err = qwen::dense_fp8::launch_dense_pdl_aware(
                lm_head_nvfp4_block_argmax_kernel<8, 2, 2048>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else {
            err = qwen::dense_fp8::launch_dense_pdl_aware(
                lm_head_nvfp4_block_argmax_kernel<8, 2, 0>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        }
    } else {
        // For 9 <= M <= 16 (and tiled 17..32) with K % 128 == 0 and aligned weights,
        // use the persistent streaming FP16 Tensor-Core argmax kernel (64 vocab rows/tile,
        // 9.2 KiB SMEM, 376 CTAs, 1 weight pass for all 16 tokens).
        const bool use_tc_argmax_m16 = ((hidden_size & 127) == 0) &&
            ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u);
        if (use_tc_argmax_m16) {
            err = qwen::dense_fp8::launch_dense_pdl_aware(
                lm_head_nvfp4_tc_argmax_m16_kernel<64>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else {
            err = qwen::dense_fp8::launch_dense_pdl_aware(
                lm_head_nvfp4_block_argmax_kernel<16, kRowsPerWarp, 0>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        }
    }
    if (err != cudaSuccess) return err;
    return qwen::dense_fp8::launch_dense_pdl_aware(
        qwen::dense_fp8::lm_head_argmax_reduce_kernel,
        dim3(static_cast<unsigned int>(m)), dim3(256), 0, stream, enable_pdl,
        block_vals, block_idxs, out_ids, m, num_blocks, vocab_size);
}

}  // namespace qwen::dense_nvfp4
