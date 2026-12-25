#pragma once
#include "qwen_common.cuh"
#include "qwen_moe_fp8.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__has_include)
#  if __has_include(<cuda_fp4.h>)
#    include <cuda_fp4.h>
#    define QWEN_MOE_HAS_CUDA_FP4 1
#  endif
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__))
#  define QWEN_NVFP4_SM120A_HW 1
#else
#  define QWEN_NVFP4_SM120A_HW 0
#endif

namespace qwen_moe_nvfp4 {

constexpr int32_t kNvfp4MTile = 16;
constexpr int32_t kNvfp4XStride = 32 * 17; // 512 elements per chunk (32 blocks of 16) with bank-conflict padding

// Weight-view policies allowing zero-overhead contiguous arrays or per-expert device pointer tables.
struct ContiguousNvfp4Weights {
    const uint8_t* fp4;
    const uint8_t* bs;
    const float* gs;
    int64_t exp_w_stride;
    int64_t exp_sf_stride;
    int32_t gs_per_expert;

    __device__ __forceinline__ const uint8_t* expert_fp4(int32_t e) const {
        return fp4 + static_cast<int64_t>(e) * exp_w_stride;
    }
    __device__ __forceinline__ const uint8_t* expert_bs(int32_t e) const {
        return bs + static_cast<int64_t>(e) * exp_sf_stride;
    }
    __device__ __forceinline__ const float* expert_gs(int32_t e) const {
        return gs + static_cast<int64_t>(e) * gs_per_expert;
    }
};

struct PtrTableNvfp4Weights {
    const uint8_t* const* fp4_ptrs;
    const uint8_t* const* bs_ptrs;
    const float* const* gs_ptrs;

    __device__ __forceinline__ const uint8_t* expert_fp4(int32_t e) const {
        return qwen::moe_ptx::ldg_ptr(fp4_ptrs, e);
    }
    __device__ __forceinline__ const uint8_t* expert_bs(int32_t e) const {
        return qwen::moe_ptx::ldg_ptr(bs_ptrs, e);
    }
    __device__ __forceinline__ const float* expert_gs(int32_t e) const {
        return qwen::moe_ptx::ldg_ptr(gs_ptrs, e);
    }
};

// Bit-parallel E2M1 pair decode -> packed BF16x2 (lo nibble in [15:0], hi nibble in [31:16]).
// Input v_pair has lo_nib in bits [3:0] and hi_nib in bits [19:16], all other bits zero.
__device__ __forceinline__ uint32_t e2m1_nibbles_to_bf16x2(uint32_t v_pair) {
    const uint32_t sign = (v_pair & 0x00080008u) << 12;
    const uint32_t m3 = v_pair & 0x00070007u;
    const uint32_t nz8 = (m3 + 0x00070007u) & 0x00080008u;
    const uint32_t ge2_8 = ((m3 & 0x00060006u) + 0x00060006u) & 0x00080008u;
    const uint32_t base = (nz8 << 11) - (nz8 << 5); // 0x3F00 per non-zero lane
    const uint32_t mant = (m3 & (0x00060006u | (ge2_8 >> 3))) << 6;
    return sign | (base + mant);
}

// Bit-parallel register-only E2M1 nibble decode -> float (zero branches, zero LUT).
__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nib) {
    const uint32_t bf2 = e2m1_nibbles_to_bf16x2(nib & 0xFu);
    return __uint_as_float(bf2 << 16);
}

__device__ __forceinline__ float2 e2m1_decode_pair(uint8_t packed) {
#if QWEN_NVFP4_SM120A_HW
    uint32_t h;
    const uint16_t p16 = static_cast<uint16_t>(packed);
    asm("{\n"
        "  .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}\n"
        : "=r"(h)
        : "h"(p16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
#else
    const uint32_t vp = (static_cast<uint32_t>(packed) & 0x0Fu) |
                        ((static_cast<uint32_t>(packed) & 0xF0u) << 12);
    const uint32_t bf2 = e2m1_nibbles_to_bf16x2(vp);
    return make_float2(__uint_as_float(bf2 << 16), __uint_as_float(bf2 & 0xFFFF0000u));
#endif
}

// Bit-parallel decode of 4 packed bytes (8 E2M1 nibbles) -> 8 floats.
// On SM120a (Blackwell), uses native cvt.rn.f16x2.e2m1x2 hardware instructions.
__device__ __forceinline__ void e2m1_x8_to_f32x8(uint32_t word4, float (&out)[8]) {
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
        : "r"(word4));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
#else
    const uint32_t p0 = (word4 & 0x0000000Fu) | ((word4 & 0x000000F0u) << 12);
    const uint32_t p1 = ((word4 >> 8) & 0x0000000Fu) | ((word4 & 0x0000F000u) << 4);
    const uint32_t p2 = ((word4 >> 16) & 0x0000000Fu) | ((word4 & 0x00F00000u) >> 4);
    const uint32_t p3 = ((word4 >> 24) & 0x0000000Fu) | ((word4 & 0xF0000000u) >> 12);
    const uint32_t b0 = e2m1_nibbles_to_bf16x2(p0);
    const uint32_t b1 = e2m1_nibbles_to_bf16x2(p1);
    const uint32_t b2 = e2m1_nibbles_to_bf16x2(p2);
    const uint32_t b3 = e2m1_nibbles_to_bf16x2(p3);
    out[0] = __uint_as_float(b0 << 16);
    out[1] = __uint_as_float(b0 & 0xFFFF0000u);
    out[2] = __uint_as_float(b1 << 16);
    out[3] = __uint_as_float(b1 & 0xFFFF0000u);
    out[4] = __uint_as_float(b2 << 16);
    out[5] = __uint_as_float(b2 & 0xFFFF0000u);
    out[6] = __uint_as_float(b3 << 16);
    out[7] = __uint_as_float(b3 & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_hw(float lo, float hi);

// Round-to-nearest-even encoding to 4-bit E2M1 nibble:
// representable magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float v) {
    const uint8_t sign = signbit(v) ? 0x8u : 0u;
    const float a = fminf(fabsf(v), 6.0f);
    uint8_t q;
    if (a <= 0.25f) {
        q = 0u; // 0.25 midpoint -> 0.0 (even)
    } else if (a < 0.75f) {
        q = 1u; // 0.5 (odd)
    } else if (a <= 1.25f) {
        q = 2u; // 0.75..1.25 -> 1.0 (even)
    } else if (a < 1.75f) {
        q = 3u; // 1.5 (odd)
    } else if (a <= 2.5f) {
        q = 4u; // 1.75..2.5 -> 2.0 (even)
    } else if (a < 3.5f) {
        q = 5u; // 3.0 (odd)
    } else if (a <= 5.0f) {
        q = 6u; // 3.5..5.0 -> 4.0 (even)
    } else {
        q = 7u; // > 5.0 -> 6.0
    }
    return static_cast<uint8_t>(sign | q);
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_hw(float lo, float hi) {
#if QWEN_NVFP4_SM120A_HW && defined(QWEN_MOE_HAS_CUDA_FP4)
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest));
#else
    return static_cast<uint8_t>((f32_to_e2m1_nibble(hi) << 4) | (f32_to_e2m1_nibble(lo) & 0x0Fu));
#endif
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t bits) {
    return qwen::moe_ptx::fp8_e4m3_to_f32_reg(bits);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_pos(float v) {
    const float clamped = fminf(fmaxf(v, 0.0f), 448.0f);
    uint8_t enc = qwen::moe_ptx::f32_to_fp8_e4m3(clamped);
    // Guarantee non-negative finite E4M3 code.
    enc &= 0x7Fu;
    if (enc == 0x7Fu) enc = 0x7Eu;
    return enc;
}

// Magnitude-only round-to-nearest-even for E2M1 (matches f32_to_e2m1_nibble exactly).
__device__ __forceinline__ float e2m1_round_mag(float a) {
    if (a <= 0.25f) return 0.0f;
    if (a < 0.75f) return 0.5f;
    if (a <= 1.25f) return 1.0f;
    if (a < 1.75f) return 1.5f;
    if (a <= 2.5f) return 2.0f;
    if (a < 3.5f) return 3.0f;
    if (a <= 5.0f) return 4.0f;
    return 6.0f;
}

__device__ __forceinline__ float nvfp4_block16_mse(const float (&abs_vals)[16], float s_q) {
    if (s_q <= 0.0f) {
        float err = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) err = fmaf(abs_vals[j], abs_vals[j], err);
        return err;
    }
    const float inv_s = 1.0f / s_q;
    float err = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float d = abs_vals[j] - e2m1_round_mag(abs_vals[j] * inv_s) * s_q;
        err = fmaf(d, d, err);
    }
    return err;
}

// ModelOpt B2 load-time block-16 scale selector:
//   mode 0 (rtn):       direct block_amax / (6 * gs)
//   mode 1 (4o6):       Four-Over-Six — compare M=6 vs M=4 candidate MSE (with E4M3_MAX_46 = 256)
//   mode 2 (mse_sweep): sweep E4M3 codes around c6 (including c4) for exact min-MSE
__device__ __forceinline__ uint8_t nvfp4_pick_block16_scale(
    const float (&vals)[16],
    float block_amax,
    float gs,
    int32_t quant_mode
) {
    if (!(block_amax > 0.0f) || !(gs > 0.0f)) return 0u;
    const uint8_t c6 = f32_to_e4m3_pos(block_amax / (6.0f * gs));
    if (quant_mode <= 0) return c6;

    float abs_vals[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) abs_vals[j] = fabsf(vals[j]);

    const uint8_t c4 = f32_to_e4m3_pos(block_amax / (4.0f * gs));
    float best_err = nvfp4_block16_mse(abs_vals, e4m3_to_f32(c6) * gs);
    uint8_t best_code = c6;
    if (c4 != c6) {
        const float err4 = nvfp4_block16_mse(abs_vals, e4m3_to_f32(c4) * gs);
        if (err4 < best_err) {
            best_err = err4;
            best_code = c4;
        }
    }
    if (quant_mode == 1) return best_code;

    // mode >= 2: local E4M3 code sweep covering [0.25x .. 2.83x] around c6 (strict superset of 4o6).
    const int32_t lo = max(1, static_cast<int32_t>(c6) - 16);
    const int32_t hi = min(0x7E, static_cast<int32_t>(c6) + 12);
    for (int32_t code = lo; code <= hi; ++code) {
        const uint8_t cu = static_cast<uint8_t>(code);
        if (cu == c6 || cu == c4) continue;
        const float err = nvfp4_block16_mse(abs_vals, e4m3_to_f32(cu) * gs);
        if (err < best_err) {
            best_err = err;
            best_code = cu;
        }
    }
    return best_code;
}

// Compute per-expert (and per-half for w13: gate vs up) global scales from FP8 [128,128] weights.
// global_scales shape: [num_experts * num_halves]
__global__ void __launch_bounds__(256) moe_fp8_expert_amax_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale_inv,
    float* __restrict__ global_scales,
    int32_t num_experts,
    int32_t n,
    int32_t k,
    int32_t num_halves,
    int32_t quant_mode = 0
) {
    __shared__ float smem_max[8];
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    const int32_t total_tasks = num_experts * num_halves;
    if (task >= total_tasks) return;

    const int32_t expert = task / num_halves;
    const int32_t half_idx = task - expert * num_halves;
    const int32_t half_rows = n / num_halves;
    const int32_t row_start = half_idx * half_rows;
    const int32_t row_end = row_start + half_rows;

    const int32_t k_blocks_128 = (k + 127) >> 7;
    const int32_t n_blocks_128 = (n + 127) >> 7;
    const int64_t exp_w_stride = static_cast<int64_t>(n) * k;
    const int64_t exp_sf_stride = static_cast<int64_t>(n_blocks_128) * k_blocks_128;

    const uint8_t* w_exp = w_fp8 + static_cast<int64_t>(expert) * exp_w_stride;
    const float* sf_exp = w_scale_inv + static_cast<int64_t>(expert) * exp_sf_stride;

    float local_max = 0.0f;
    const int64_t total_elems = static_cast<int64_t>(half_rows) * k;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    // Vectorized 4-byte reads when K is a multiple of 4 (which all Qwen4 layers satisfy since K % 16 == 0).
    const int64_t total_u32 = total_elems >> 2;
    const int32_t k_u32 = k >> 2;
    for (int64_t idx = tid; idx < total_u32; idx += 256) {
        const int32_t r_local = static_cast<int32_t>(idx / k_u32);
        const int32_t col4 = static_cast<int32_t>(idx - static_cast<int64_t>(r_local) * k_u32);
        const int32_t row = row_start + r_local;
        const int32_t col = col4 << 2;
        if (row >= row_end) continue;

        const float sc = __ldg(sf_exp + static_cast<int64_t>(row >> 7) * k_blocks_128 + (col >> 7));
        const uint32_t packed4 = __ldg(reinterpret_cast<const uint32_t*>(w_exp + static_cast<int64_t>(row) * k + col));
        float vals[4];
        qwen::moe_ptx::fp8x4_to_f32x4(packed4, vals);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            local_max = fmaxf(local_max, fabsf(vals[i] * sc));
        }
    }

    float wmax = qwen::moe_ptx::warp_max(local_max);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    if (lane == 0) smem_max[warp] = wmax;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? smem_max[lane] : 0.0f;
        v = qwen::moe_ptx::warp_max(v);
        if (lane == 0) {
            // ModelOpt NVFP4 convention: E4M3_MAX=448 for RTN, E4M3_MAX_46=256 for 4o6 / mse_sweep.
            const float e4m3_max = (quant_mode == 0) ? 448.0f : 256.0f;
            global_scales[task] = fmaxf(v / (6.0f * e4m3_max), 1e-12f);
        }
    }
}

// Quantize FP8 [128,128] weights -> NVFP4 block-16 packed uint8 [E, N, K/2] + E4M3 scales [E, N, K/16].
__global__ void __launch_bounds__(256) moe_fp8_to_nvfp4_pack_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale_inv,
    const float* __restrict__ global_scales,
    uint8_t* __restrict__ w_fp4,
    uint8_t* __restrict__ w_block_scales,
    int32_t num_experts,
    int32_t n,
    int32_t k,
    int32_t num_halves,
    int32_t quant_mode = 0
) {
    const int32_t k_blocks_16 = k >> 4;
    const int64_t total_blocks = static_cast<int64_t>(num_experts) * n * k_blocks_16;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const int32_t kb = static_cast<int32_t>(idx % k_blocks_16);
    const int64_t row_global = idx / k_blocks_16;
    const int32_t row = static_cast<int32_t>(row_global % n);
    const int32_t expert = static_cast<int32_t>(row_global / n);

    const int32_t half_rows = n / num_halves;
    const int32_t half_idx = row / half_rows;
    const float gs = __ldg(global_scales + expert * num_halves + half_idx);

    const int32_t k_blocks_128 = (k + 127) >> 7;
    const int32_t n_blocks_128 = (n + 127) >> 7;
    const int32_t k_col = kb << 4;
    const float sf128 = __ldg(
        w_scale_inv
        + static_cast<int64_t>(expert) * n_blocks_128 * k_blocks_128
        + static_cast<int64_t>(row >> 7) * k_blocks_128
        + (k_col >> 7));

    const uint8_t* src = w_fp8 + (static_cast<int64_t>(expert) * n + row) * k + k_col;
    const uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(src));
    const uint32_t words[4] = {raw16.x, raw16.y, raw16.z, raw16.w};

    float vals[16];
    float block_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float tmp[4];
        qwen::moe_ptx::fp8x4_to_f32x4(words[i], tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = tmp[j] * sf128;
            vals[i * 4 + j] = v;
            block_amax = fmaxf(block_amax, fabsf(v));
        }
    }

    const uint8_t s_fp8 = nvfp4_pick_block16_scale(vals, block_amax, gs, quant_mode);
    const float s_q = e4m3_to_f32(s_fp8) * gs;
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;

    uint64_t packed8 = 0ull;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const uint8_t byte = f32x2_to_e2m1x2_hw(vals[b * 2] * inv_s, vals[b * 2 + 1] * inv_s);
        packed8 |= static_cast<uint64_t>(byte) << (b * 8);
    }

    reinterpret_cast<uint64_t*>(w_fp4)[idx] = packed8;
    w_block_scales[idx] = s_fp8;
}

// Helper: dot one 16-element NVFP4 chunk (two uint32_t words) against 16 float activations.
__device__ __forceinline__ float nvfp4_dot16_u32x2(
    uint32_t w_lo,
    uint32_t w_hi,
    uint8_t block_scale_fp8,
    const float* __restrict__ x16
) {
    float w0[8], w1[8];
    e2m1_x8_to_f32x8(w_lo, w0);
    e2m1_x8_to_f32x8(w_hi, w1);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc = fmaf(w0[j], x16[j], acc);
        acc = fmaf(w1[j], x16[8 + j], acc);
    }
    return acc * e4m3_to_f32(block_scale_fp8);
}

__device__ __forceinline__ float nvfp4_dot16(
    uint64_t packed8,
    uint8_t block_scale_fp8,
    const float* __restrict__ x16
) {
    return nvfp4_dot16_u32x2(
        static_cast<uint32_t>(packed8),
        static_cast<uint32_t>(packed8 >> 32),
        block_scale_fp8,
        x16);
}

template <bool kEvictFirst>
__device__ __forceinline__ uint4 ld_nvfp4_uint4(const void* p) {
    if constexpr (kEvictFirst) {
        return qwen::ld_global_evict_first_uint4(p);
    } else {
        return __ldg(reinterpret_cast<const uint4*>(p));
    }
}

template <bool kEvictFirst>
__device__ __forceinline__ uint64_t ld_nvfp4_u64(const void* p) {
    if constexpr (kEvictFirst) {
        return qwen::ld_global_evict_first_u64(p);
    } else {
        return __ldg(reinterpret_cast<const uint64_t*>(p));
    }
}

// 16-byte aligned, 0-bank-conflict SMEM layout for uint16_t (FP16x2):
// Every 64 elements (128B = 4 blocks of 16) is padded by +8 elements (+16B) -> stride 72 (144B).
// Every 8-elem (16B) and 16-elem (32B) block is 16B aligned for STS.128 / LDS.128,
// and consecutive lanes accessing block=L, block=2*L, or block=2*L+1 hit 8 distinct bank-quads.
constexpr __host__ __device__ int32_t nvfp4_pad72_elems(int32_t k) {
    return ((k + 63) >> 6) * 72;
}

__device__ __forceinline__ int32_t nvfp4_pad72_idx(int32_t k) {
    return (k >> 6) * 72 + (k & 63);
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t sf2) {
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(sf2, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(
        e4m3_to_f32(static_cast<uint8_t>(sf2 & 0xFFu)),
        e4m3_to_f32(static_cast<uint8_t>(sf2 >> 8)));
#endif
}

template <bool kEvictFirst>
__device__ __forceinline__ uint4 ld_nvfp4_uint4_pol(const void* p, uint64_t pol) {
    if constexpr (kEvictFirst) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p), "l"(pol));
        return v;
#else
        (void)pol;
        return __ldg(reinterpret_cast<const uint4*>(p));
#endif
    } else {
        (void)pol;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p));
        return v;
#else
        return __ldg(reinterpret_cast<const uint4*>(p));
#endif
    }
}

template <bool kEvictFirst>
__device__ __forceinline__ uint64_t ld_nvfp4_u64_pol(const void* p, uint64_t pol) {
    if constexpr (kEvictFirst) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        uint64_t v;
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u64 %0, [%1], %2;\n"
            : "=l"(v)
            : "l"(p), "l"(pol));
        return v;
#else
        (void)pol;
        return __ldg(reinterpret_cast<const uint64_t*>(p));
#endif
    } else {
        (void)pol;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        uint64_t v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.u64 %0, [%1];\n"
            : "=l"(v)
            : "l"(p));
        return v;
#else
        return __ldg(reinterpret_cast<const uint64_t*>(p));
#endif
    }
}

__device__ __forceinline__ void bf16_u4_to_h2x4_div32(uint4 raw, uint32_t (&dst)[4]) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float f0 = __uint_as_float((w[j] & 0xFFFFu) << 16) * 0.03125f;
        const float f1 = __uint_as_float(w[j] & 0xFFFF0000u) * 0.03125f;
        const __half2 h2 = __floats2half2_rn(f0, f1);
        std::memcpy(&dst[j], &h2, 4);
    }
}

__device__ __forceinline__ void load_bf16_16_as_h2_div32(
    const uint16_t* __restrict__ x_row_16,
    uint32_t (&x_h2)[8]
) {
    const uint4 lo = __ldg(reinterpret_cast<const uint4*>(x_row_16));
    const uint4 hi = __ldg(reinterpret_cast<const uint4*>(x_row_16 + 8));
    uint32_t d0[4], d1[4];
    bf16_u4_to_h2x4_div32(lo, d0);
    bf16_u4_to_h2x4_div32(hi, d1);
    x_h2[0] = d0[0]; x_h2[1] = d0[1]; x_h2[2] = d0[2]; x_h2[3] = d0[3];
    x_h2[4] = d1[0]; x_h2[5] = d1[1]; x_h2[6] = d1[2]; x_h2[7] = d1[3];
}

__device__ __forceinline__ uint2 f32x4_to_h2x2_div32(float4 v) {
    const __half2 h0 = __floats2half2_rn(v.x * 0.03125f, v.y * 0.03125f);
    const __half2 h1 = __floats2half2_rn(v.z * 0.03125f, v.w * 0.03125f);
    uint2 out;
    std::memcpy(&out.x, &h0, 4);
    std::memcpy(&out.y, &h1, 4);
    return out;
}

__device__ __forceinline__ void load_x16_h2_smem(
    const uint16_t* __restrict__ s_x_16,
    uint32_t (&x_h2)[8]
) {
    const uint4 lo = *reinterpret_cast<const uint4*>(s_x_16);
    const uint4 hi = *reinterpret_cast<const uint4*>(s_x_16 + 8);
    x_h2[0] = lo.x; x_h2[1] = lo.y; x_h2[2] = lo.z; x_h2[3] = lo.w;
    x_h2[4] = hi.x; x_h2[5] = hi.y; x_h2[6] = hi.z; x_h2[7] = hi.w;
}

template <int kThreads>
__device__ __forceinline__ void stage_bf16_x_chunk_h2_div32(
    const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__ s_x_row,
    int32_t tok,
    int32_t k_base,
    int32_t k_rem,
    int32_t K,
    int32_t tid
) {
    const int32_t n8 = k_rem >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<int64_t>(tok) * K + k_base);
    for (int32_t v = tid; v < n8; v += kThreads) {
        const uint4 raw = __ldg(src4 + v);
        uint32_t d[4];
        bf16_u4_to_h2x4_div32(raw, d);
        *reinterpret_cast<uint4*>(s_x_row + nvfp4_pad72_idx(v << 3)) =
            make_uint4(d[0], d[1], d[2], d[3]);
    }
}

// Dot 16 E2M1 nibbles (w_lo = elems 0..7, w_hi = elems 8..15) against 16 FP16
// activations pre-scaled by 1/32 (packed in 8 uint32_t half2 registers).
// Accumulates: acc += scale_x32 * dot(w_e2m1, x / 32) where scale_x32 = 32 * bs.
__device__ __forceinline__ void nvfp4_dot16_hfma2_regs(
    uint32_t w_lo,
    uint32_t w_hi,
    float scale_x32,
    const uint32_t (&x_h2)[8],
    float& acc
) {
#if QWEN_NVFP4_SM120A_HW
    uint32_t hw0, hw1, hw2, hw3, hw4, hw5, hw6, hw7;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(hw0), "=r"(hw1), "=r"(hw2), "=r"(hw3)
        : "r"(w_lo));
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(hw4), "=r"(hw5), "=r"(hw6), "=r"(hw7)
        : "r"(w_hi));
    __half2 h_acc0 = __hmul2(*reinterpret_cast<const __half2*>(&hw0), *reinterpret_cast<const __half2*>(&x_h2[0]));
    __half2 h_acc1 = __hmul2(*reinterpret_cast<const __half2*>(&hw4), *reinterpret_cast<const __half2*>(&x_h2[4]));
    h_acc0 = __hfma2(*reinterpret_cast<const __half2*>(&hw1), *reinterpret_cast<const __half2*>(&x_h2[1]), h_acc0);
    h_acc1 = __hfma2(*reinterpret_cast<const __half2*>(&hw5), *reinterpret_cast<const __half2*>(&x_h2[5]), h_acc1);
    h_acc0 = __hfma2(*reinterpret_cast<const __half2*>(&hw2), *reinterpret_cast<const __half2*>(&x_h2[2]), h_acc0);
    h_acc1 = __hfma2(*reinterpret_cast<const __half2*>(&hw6), *reinterpret_cast<const __half2*>(&x_h2[6]), h_acc1);
    h_acc0 = __hfma2(*reinterpret_cast<const __half2*>(&hw3), *reinterpret_cast<const __half2*>(&x_h2[3]), h_acc0);
    h_acc1 = __hfma2(*reinterpret_cast<const __half2*>(&hw7), *reinterpret_cast<const __half2*>(&x_h2[7]), h_acc1);
    const __half2 h_sum = __hadd2(h_acc0, h_acc1);
    const float2 f2 = __half22float2(h_sum);
    acc = fmaf(f2.x + f2.y, scale_x32, acc);
#else
    float w0[8], w1[8];
    e2m1_x8_to_f32x8(w_lo, w0);
    e2m1_x8_to_f32x8(w_hi, w1);
    float psum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&x_h2[j]));
        const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&x_h2[4 + j]));
        psum = fmaf(w0[2 * j + 0], x0.x, psum);
        psum = fmaf(w0[2 * j + 1], x0.y, psum);
        psum = fmaf(w1[2 * j + 0], x1.x, psum);
        psum = fmaf(w1[2 * j + 1], x1.y, psum);
    }
    acc = fmaf(psum, scale_x32, acc);
#endif
}

// Decode 16 E2M1 nibbles (w_lo = elems 0..7, w_hi = elems 8..15) into 8 packed
// FP16x2 registers once so batched decode kernels (MaxM > 1) can reuse them
// across all tokens without repeating cvt.rn.f16x2.e2m1x2.
__device__ __forceinline__ void nvfp4_decode16_to_h2(
    uint32_t w_lo,
    uint32_t w_hi,
    uint32_t (&w_h2)[8]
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
        : "=r"(w_h2[0]), "=r"(w_h2[1]), "=r"(w_h2[2]), "=r"(w_h2[3])
        : "r"(w_lo));
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(w_h2[4]), "=r"(w_h2[5]), "=r"(w_h2[6]), "=r"(w_h2[7])
        : "r"(w_hi));
#else
    float w0[8], w1[8];
    e2m1_x8_to_f32x8(w_lo, w0);
    e2m1_x8_to_f32x8(w_hi, w1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 h0 = __floats2half2_rn(w0[2 * j + 0], w0[2 * j + 1]);
        const __half2 h1 = __floats2half2_rn(w1[2 * j + 0], w1[2 * j + 1]);
        std::memcpy(&w_h2[j], &h0, 4);
        std::memcpy(&w_h2[4 + j], &h1, 4);
    }
#endif
}

__device__ __forceinline__ void nvfp4_h2_dot16_regs(
    const uint32_t (&w_h2)[8],
    float scale_x32,
    const uint32_t (&x_h2)[8],
    float& acc
) {
#if QWEN_NVFP4_SM120A_HW
    __half2 h_acc0 = __hmul2(*reinterpret_cast<const __half2*>(&w_h2[0]), *reinterpret_cast<const __half2*>(&x_h2[0]));
    __half2 h_acc1 = __hmul2(*reinterpret_cast<const __half2*>(&w_h2[4]), *reinterpret_cast<const __half2*>(&x_h2[4]));
    h_acc0 = __hfma2(*reinterpret_cast<const __half2*>(&w_h2[1]), *reinterpret_cast<const __half2*>(&x_h2[1]), h_acc0);
    h_acc1 = __hfma2(*reinterpret_cast<const __half2*>(&w_h2[5]), *reinterpret_cast<const __half2*>(&x_h2[5]), h_acc1);
    h_acc0 = __hfma2(*reinterpret_cast<const __half2*>(&w_h2[2]), *reinterpret_cast<const __half2*>(&x_h2[2]), h_acc0);
    h_acc1 = __hfma2(*reinterpret_cast<const __half2*>(&w_h2[6]), *reinterpret_cast<const __half2*>(&x_h2[6]), h_acc1);
    h_acc0 = __hfma2(*reinterpret_cast<const __half2*>(&w_h2[3]), *reinterpret_cast<const __half2*>(&x_h2[3]), h_acc0);
    h_acc1 = __hfma2(*reinterpret_cast<const __half2*>(&w_h2[7]), *reinterpret_cast<const __half2*>(&x_h2[7]), h_acc1);
    const __half2 h_sum = __hadd2(h_acc0, h_acc1);
    const float2 f2 = __half22float2(h_sum);
    acc = fmaf(f2.x + f2.y, scale_x32, acc);
#else
    float psum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&w_h2[j]));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&w_h2[4 + j]));
        const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&x_h2[j]));
        const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&x_h2[4 + j]));
        psum = fmaf(w0.x, x0.x, psum);
        psum = fmaf(w0.y, x0.y, psum);
        psum = fmaf(w1.x, x1.x, psum);
        psum = fmaf(w1.y, x1.y, psum);
    }
    acc = fmaf(psum, scale_x32, acc);
#endif
}

__device__ __forceinline__ float half_warp_sum(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 2);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 1);
    return x;
}

__device__ __forceinline__ uint32_t nvfp4_pack_bf16x2(float x, float y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 val = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&val);
#else
    return static_cast<uint32_t>(qwen::f32_to_bf16(x)) |
           (static_cast<uint32_t>(qwen::f32_to_bf16(y)) << 16);
#endif
}

// Round positive finite float x to 3-bit mantissa (nearest-to-even), matching E4M3 normal precision.
// Since only the top 3 mantissa bits are non-zero, the result is also losslessly storable in BF16.
__device__ __forceinline__ float round_f32_to_3mant(float x) {
    if (!(x > 1e-30f)) return 0.0f;
    x = fminf(x, 1.0e35f);
    uint32_t u = __float_as_uint(x);
    u = (u + 0x0007FFFFu + ((u >> 20) & 1u)) & 0xFFF00000u;
    return __uint_as_float(u);
}

// Derive exact power-of-2 row global scale (row_gs) and its exact reciprocal (inv_row_gs)
// from max_sq = max_kb(round_f32_to_3mant(blk_amax / 6.0f)) so that every normal UE4M3
// block scale satisfies e4m3(sq * inv_row_gs) * row_gs == sq bit-for-bit.
__device__ __forceinline__ void nvfp4_compute_row_gs_pow2(
    float max_sq,
    float& row_gs,
    float& inv_row_gs
) {
    if (!(max_sq > 0.0f)) {
        row_gs = 1e-12f;
        inv_row_gs = 0.0f;
        return;
    }
    const uint32_t mu = __float_as_uint(max_sq);
    const int32_t exp_biased = static_cast<int32_t>((mu >> 23) & 0xFFu);
    const uint32_t mant3 = (mu >> 20) & 7u;
    const int32_t shift = (mant3 <= 6u) ? 8 : 7;
    const int32_t gs_exp_biased = max(exp_biased - shift, 87);
    row_gs = __uint_as_float(static_cast<uint32_t>(gs_exp_biased) << 23);
    inv_row_gs = __uint_as_float(static_cast<uint32_t>(254 - gs_exp_biased) << 23);
}

constexpr int32_t kNvfp4DecodeFc2Chunk = 512;
constexpr int32_t kNvfp4DecodeFc2Stride = 32 * 17; // Legacy float stride (retained for reference)
constexpr int32_t kNvfp4DecodeFc2StrideH = nvfp4_pad72_elems(kNvfp4DecodeFc2Chunk); // 576 uint16_t = 1152 B (16B aligned, 0 bank conflicts)
constexpr int32_t kNvfp4DecodeFc2ExpBatch = 16;

// Direct Split-N FC1 kernel for small-batch decode (tokens <= 8 && top_k <= 32).
// Grid: ((inter + 4*kRowsPerWarp - 1) / (4*kRowsPerWarp), tokens * top_k), Block: 128 threads (4 warps).
// Uses FP16x2 (x/32) pad72 SMEM for 16B-aligned bank-conflict-free LDS.128 and SM120a cvt.rn.f16x2.e2m1x2 + __hfma2.
template <bool ActIsFp32, typename WeightView, int kRowsPerWarp = 2, bool kEvictFirst = true>
__global__ void __launch_bounds__(128) moe_nvfp4_decode_fc1_direct_kernel(
    const void* __restrict__ x_ptr,
    WeightView w_view,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    float* __restrict__ mid_f32,
    int32_t tokens,
    int32_t hidden,
    int32_t inter,
    int32_t num_experts,
    int32_t top_k
) {
    qwen::moe_ptx::pdl_wait();
    extern __shared__ uint16_t s_x[];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t slot = static_cast<int32_t>(blockIdx.y);
    if (slot >= tokens * top_k) { qwen::moe_ptx::pdl_trigger(); return; }
    const int32_t tok = slot / top_k;
    const int32_t expert = topk_indices[slot];
    const float rw = topk_weights[slot];

    const int32_t col0 = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * kRowsPerWarp;
    if (expert < 0 || expert >= num_experts || rw == 0.0f) {
        if (lane == 0) {
            const int64_t row_off = static_cast<int64_t>(slot) * inter;
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                if (col0 + r < inter) mid_f32[row_off + col0 + r] = 0.0f;
            }
        }
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    const int64_t x_off = static_cast<int64_t>(tok) * hidden;
    if constexpr (ActIsFp32) {
        const float* xp_g = static_cast<const float*>(x_ptr) + x_off;
        if (((reinterpret_cast<uintptr_t>(xp_g) & 15u) == 0u) && ((hidden & 3) == 0)) {
            const int32_t n4 = hidden >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(xp_g);
            for (int32_t idx = tid; idx < n4; idx += 128) {
                const float4 v = __ldg(x4 + idx);
                *reinterpret_cast<uint2*>(s_x + nvfp4_pad72_idx(idx << 2)) = f32x4_to_h2x2_div32(v);
            }
        } else {
            for (int32_t i = tid; i < hidden; i += 128) {
                const __half h = __float2half_rn(__ldg(xp_g + i) * 0.03125f);
                uint16_t bits;
                std::memcpy(&bits, &h, 2);
                s_x[nvfp4_pad72_idx(i)] = bits;
            }
        }
    } else {
        const uint16_t* xp_g = static_cast<const uint16_t*>(x_ptr) + x_off;
        if (((reinterpret_cast<uintptr_t>(xp_g) & 15u) == 0u) && ((hidden & 7) == 0)) {
            const uint4* x8_g = reinterpret_cast<const uint4*>(xp_g);
            const int32_t n8 = hidden >> 3;
            for (int32_t idx = tid; idx < n8; idx += 128) {
                const uint4 raw = __ldg(x8_g + idx);
                uint32_t d[4];
                bf16_u4_to_h2x4_div32(raw, d);
                *reinterpret_cast<uint4*>(s_x + nvfp4_pad72_idx(idx << 3)) =
                    make_uint4(d[0], d[1], d[2], d[3]);
            }
        } else {
            for (int32_t i = tid; i < hidden; i += 128) {
                const __half h = __float2half_rn(qwen::bf16_to_f32(__ldg(xp_g + i)) * 0.03125f);
                uint16_t bits;
                std::memcpy(&bits, &h, 2);
                s_x[nvfp4_pad72_idx(i)] = bits;
            }
        }
    }
    __syncthreads();

    const int32_t k_blocks_16 = hidden >> 4;
    const int32_t hidden_bytes = hidden >> 1;
    const uint8_t* w_exp = w_view.expert_fp4(expert);
    const uint8_t* sf_exp = w_view.expert_bs(expert);
    const float* gs_exp = w_view.expert_gs(expert);

    const float gs_gate = __ldg(gs_exp);
    const float gs_up = __ldg(gs_exp + 1);
    const uint64_t pol = kEvictFirst ? qwen::moe_ptx::l2_evict_first_policy() : 0ull;

    float g_acc[kRowsPerWarp];
    float u_acc[kRowsPerWarp];
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    const bool vec16 = ((k_blocks_16 & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_exp) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sf_exp) & 1u) == 0u);

    if constexpr (kRowsPerWarp <= 2) {
        const uint8_t* gw_rows[kRowsPerWarp];
        const uint8_t* uw_rows[kRowsPerWarp];
        const uint8_t* gbs_rows[kRowsPerWarp];
        const uint8_t* ubs_rows[kRowsPerWarp];
        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int32_t col = col0 + r;
            if (col < inter) {
                const int64_t g_row = static_cast<int64_t>(col);
                const int64_t u_row = static_cast<int64_t>(inter + col);
                gw_rows[r] = w_exp + g_row * hidden_bytes;
                uw_rows[r] = w_exp + u_row * hidden_bytes;
                gbs_rows[r] = sf_exp + g_row * k_blocks_16;
                ubs_rows[r] = sf_exp + u_row * k_blocks_16;
            } else {
                gw_rows[r] = nullptr;
                uw_rows[r] = nullptr;
                gbs_rows[r] = nullptr;
                ubs_rows[r] = nullptr;
            }
        }

        if (vec16) {
            const int32_t k_blocks_32 = k_blocks_16 >> 1;
            if (lane < k_blocks_32) {
                uint4 gp16_cur[kRowsPerWarp], up16_cur[kRowsPerWarp];
                uint16_t gsf2_cur[kRowsPerWarp], usf2_cur[kRowsPerWarp];
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    if (gw_rows[r]) {
                        gp16_cur[r] = ld_nvfp4_uint4_pol<kEvictFirst>(gw_rows[r] + (lane << 4), pol);
                        up16_cur[r] = ld_nvfp4_uint4_pol<kEvictFirst>(uw_rows[r] + (lane << 4), pol);
                        gsf2_cur[r] = __ldg(reinterpret_cast<const uint16_t*>(gbs_rows[r] + (lane << 1)));
                        usf2_cur[r] = __ldg(reinterpret_cast<const uint16_t*>(ubs_rows[r] + (lane << 1)));
                    }
                }

                for (int32_t kb2 = lane; kb2 < k_blocks_32; kb2 += 32) {
                    const int32_t kb2_nxt = kb2 + 32;
                    const bool has_nxt = (kb2_nxt < k_blocks_32);
                    uint4 gp16_nxt[kRowsPerWarp], up16_nxt[kRowsPerWarp];
                    uint16_t gsf2_nxt[kRowsPerWarp], usf2_nxt[kRowsPerWarp];
                    if (has_nxt) {
                        #pragma unroll
                        for (int r = 0; r < kRowsPerWarp; ++r) {
                            if (gw_rows[r]) {
                                gp16_nxt[r] = ld_nvfp4_uint4_pol<kEvictFirst>(gw_rows[r] + (kb2_nxt << 4), pol);
                                up16_nxt[r] = ld_nvfp4_uint4_pol<kEvictFirst>(uw_rows[r] + (kb2_nxt << 4), pol);
                                gsf2_nxt[r] = __ldg(reinterpret_cast<const uint16_t*>(gbs_rows[r] + (kb2_nxt << 1)));
                                usf2_nxt[r] = __ldg(reinterpret_cast<const uint16_t*>(ubs_rows[r] + (kb2_nxt << 1)));
                            }
                        }
                    }

                    float2 gs_f[kRowsPerWarp], us_f[kRowsPerWarp];
                    #pragma unroll
                    for (int r = 0; r < kRowsPerWarp; ++r) {
                        if (gw_rows[r]) {
                            gs_f[r] = e4m3x2_to_f32x2(gsf2_cur[r]);
                            us_f[r] = e4m3x2_to_f32x2(usf2_cur[r]);
                        }
                    }

                    const int32_t smem_off0 = nvfp4_pad72_idx(kb2 << 5);
                    uint32_t x_h2[8];
                    load_x16_h2_smem(s_x + smem_off0, x_h2);
                    #pragma unroll
                    for (int r = 0; r < kRowsPerWarp; ++r) {
                        if (gw_rows[r]) {
                            nvfp4_dot16_hfma2_regs(gp16_cur[r].x, gp16_cur[r].y, gs_f[r].x * 32.0f, x_h2, g_acc[r]);
                            nvfp4_dot16_hfma2_regs(up16_cur[r].x, up16_cur[r].y, us_f[r].x * 32.0f, x_h2, u_acc[r]);
                        }
                    }

                    load_x16_h2_smem(s_x + smem_off0 + 16, x_h2);
                    #pragma unroll
                    for (int r = 0; r < kRowsPerWarp; ++r) {
                        if (gw_rows[r]) {
                            nvfp4_dot16_hfma2_regs(gp16_cur[r].z, gp16_cur[r].w, gs_f[r].y * 32.0f, x_h2, g_acc[r]);
                            nvfp4_dot16_hfma2_regs(up16_cur[r].z, up16_cur[r].w, us_f[r].y * 32.0f, x_h2, u_acc[r]);
                        }
                    }

                    if (has_nxt) {
                        #pragma unroll
                        for (int r = 0; r < kRowsPerWarp; ++r) {
                            gp16_cur[r] = gp16_nxt[r];
                            up16_cur[r] = up16_nxt[r];
                            gsf2_cur[r] = gsf2_nxt[r];
                            usf2_cur[r] = usf2_nxt[r];
                        }
                    }
                }
            }
        } else {
            for (int32_t kb = lane; kb < k_blocks_16; kb += 32) {
                uint32_t x_h2[8];
                load_x16_h2_smem(s_x + nvfp4_pad72_idx(kb << 4), x_h2);
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    if (gw_rows[r]) {
                        const uint64_t gp8 = ld_nvfp4_u64_pol<kEvictFirst>(gw_rows[r] + (kb << 3), pol);
                        const uint64_t up8 = ld_nvfp4_u64_pol<kEvictFirst>(uw_rows[r] + (kb << 3), pol);
                        const float gsf = e4m3_to_f32(__ldg(gbs_rows[r] + kb)) * 32.0f;
                        const float usf = e4m3_to_f32(__ldg(ubs_rows[r] + kb)) * 32.0f;
                        nvfp4_dot16_hfma2_regs(static_cast<uint32_t>(gp8), static_cast<uint32_t>(gp8 >> 32), gsf, x_h2, g_acc[r]);
                        nvfp4_dot16_hfma2_regs(static_cast<uint32_t>(up8), static_cast<uint32_t>(up8 >> 32), usf, x_h2, u_acc[r]);
                    }
                }
            }
        }
    } else if (col0 < inter) {
        // High-row-count decode (kRowsPerWarp == 4 for tokens 4..8):
        // Use 4 base pointers + constant row strides (avoids 4*kRows pointer-array regs)
        // and issue 2*kRows concurrent 16B loads per kb2 without nxt double-buffer spills.
        const uint8_t* gw_base = w_exp + static_cast<int64_t>(col0) * hidden_bytes;
        const uint8_t* uw_base = w_exp + static_cast<int64_t>(inter + col0) * hidden_bytes;
        const uint8_t* gbs_base = sf_exp + static_cast<int64_t>(col0) * k_blocks_16;
        const uint8_t* ubs_base = sf_exp + static_cast<int64_t>(inter + col0) * k_blocks_16;

        if (vec16) {
            const int32_t k_blocks_32 = k_blocks_16 >> 1;
            for (int32_t kb2 = lane; kb2 < k_blocks_32; kb2 += 32) {
                uint4 gp16[kRowsPerWarp], up16[kRowsPerWarp];
                uint16_t gsf2[kRowsPerWarp], usf2[kRowsPerWarp];
                const int64_t w_off = static_cast<int64_t>(kb2) << 4;
                const int64_t s_off = static_cast<int64_t>(kb2) << 1;
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    if (col0 + r < inter) {
                        const int64_t rw = static_cast<int64_t>(r) * hidden_bytes + w_off;
                        const int64_t rs = static_cast<int64_t>(r) * k_blocks_16 + s_off;
                        gp16[r] = ld_nvfp4_uint4_pol<kEvictFirst>(gw_base + rw, pol);
                        up16[r] = ld_nvfp4_uint4_pol<kEvictFirst>(uw_base + rw, pol);
                        gsf2[r] = __ldg(reinterpret_cast<const uint16_t*>(gbs_base + rs));
                        usf2[r] = __ldg(reinterpret_cast<const uint16_t*>(ubs_base + rs));
                    }
                }

                float2 gs_f[kRowsPerWarp], us_f[kRowsPerWarp];
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    if (col0 + r < inter) {
                        gs_f[r] = e4m3x2_to_f32x2(gsf2[r]);
                        us_f[r] = e4m3x2_to_f32x2(usf2[r]);
                    }
                }

                const int32_t smem_off0 = nvfp4_pad72_idx(kb2 << 5);
                uint32_t x_h2[8];
                load_x16_h2_smem(s_x + smem_off0, x_h2);
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    if (col0 + r < inter) {
                        nvfp4_dot16_hfma2_regs(gp16[r].x, gp16[r].y, gs_f[r].x * 32.0f, x_h2, g_acc[r]);
                        nvfp4_dot16_hfma2_regs(up16[r].x, up16[r].y, us_f[r].x * 32.0f, x_h2, u_acc[r]);
                    }
                }

                load_x16_h2_smem(s_x + smem_off0 + 16, x_h2);
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    if (col0 + r < inter) {
                        nvfp4_dot16_hfma2_regs(gp16[r].z, gp16[r].w, gs_f[r].y * 32.0f, x_h2, g_acc[r]);
                        nvfp4_dot16_hfma2_regs(up16[r].z, up16[r].w, us_f[r].y * 32.0f, x_h2, u_acc[r]);
                    }
                }
            }
        } else {
            for (int32_t kb = lane; kb < k_blocks_16; kb += 32) {
                uint32_t x_h2[8];
                load_x16_h2_smem(s_x + nvfp4_pad72_idx(kb << 4), x_h2);
                const int64_t w_off = static_cast<int64_t>(kb) << 3;
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    if (col0 + r < inter) {
                        const int64_t rw = static_cast<int64_t>(r) * hidden_bytes + w_off;
                        const int64_t rs = static_cast<int64_t>(r) * k_blocks_16 + kb;
                        const uint64_t gp8 = ld_nvfp4_u64_pol<kEvictFirst>(gw_base + rw, pol);
                        const uint64_t up8 = ld_nvfp4_u64_pol<kEvictFirst>(uw_base + rw, pol);
                        const float gsf = e4m3_to_f32(__ldg(gbs_base + rs)) * 32.0f;
                        const float usf = e4m3_to_f32(__ldg(ubs_base + rs)) * 32.0f;
                        nvfp4_dot16_hfma2_regs(static_cast<uint32_t>(gp8), static_cast<uint32_t>(gp8 >> 32), gsf, x_h2, g_acc[r]);
                        nvfp4_dot16_hfma2_regs(static_cast<uint32_t>(up8), static_cast<uint32_t>(up8 >> 32), usf, x_h2, u_acc[r]);
                    }
                }
            }
        }
    }

    float res[kRowsPerWarp];
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float vg = qwen::moe_ptx::warp_sum(g_acc[r]) * gs_gate;
        const float vu = qwen::moe_ptx::warp_sum(u_acc[r]) * gs_up;
        res[r] = qwen::silu(vg) * vu;
    }
    if (lane == 0) {
        float* dst = mid_f32 + static_cast<int64_t>(slot) * inter + col0;
        if constexpr (kRowsPerWarp == 2) {
            if (col0 + 2 <= inter && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                *reinterpret_cast<float2*>(dst) = make_float2(res[0], res[1]);
            } else {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (col0 + r < inter) dst[r] = res[r];
                }
            }
        } else if constexpr (kRowsPerWarp == 4) {
            if (col0 + 4 <= inter && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                *reinterpret_cast<float4*>(dst) = make_float4(res[0], res[1], res[2], res[3]);
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (col0 + r < inter) dst[r] = res[r];
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                if (col0 + r < inter) dst[r] = res[r];
            }
        }
    }

    qwen::moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// Expert-grouped small-batch routed NVFP4 MoE FC1 & FC2 (4 <= tokens <= 32,
// num_experts <= 256, tokens * top_k <= 256).
//
// Kernel 1 (moe_nvfp4_small_group_plan_kernel): 1 CTA, 256 threads (< 1.5 us).
//   Groups valid (token, slot) pairs sharing the same expert into compact
//   chunks of up to kMaxGrp = 8 pairs with zero host sync.
// Kernel 2 (moe_nvfp4_grouped_decode_fc1_kernel): fixed grid
//   ((inter + 4*kRows - 1) / (4*kRows), tokens * top_k). CTAs with
//   blockIdx.y >= d_num_groups[0] exit immediately (< 50 ns). Active CTAs load
//   each expert's gate & up NVFP4 weights ONCE and reuse the decoded FP16x2
//   registers across all c in [1..8] tokens, writing bit-exact mid_f32.
// Kernel 3 (moe_nvfp4_grouped_decode_fc2_kernel): fixed grid
//   ((hidden + kWarps*2*kColsPerHalfWarp - 1) / (kWarps*2*kColsPerHalfWarp),
//    tokens * top_k). Reuses the same (grp_expert, grp_count, grp_pairs) plan,
//   stages cnt <= 8 rows of mid_f32 (<= 9.1 KiB SMEM for inter=512), loads
//   each expert's w2 NVFP4 weights ONCE across all cnt pairs, and atomically
//   accumulates rw * gs weighted results into FP32 output.
// ---------------------------------------------------------------------------
constexpr int32_t kNvfp4SmallGrpMax = 8;

__global__ void __launch_bounds__(256) moe_nvfp4_zero_f32_kernel(
    float* __restrict__ dst,
    int64_t n
) {
    qwen::moe_ptx::pdl_wait();
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if (((n & 3) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
        const int64_t n4 = n >> 2;
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int64_t i = tid; i < n4; i += stride) {
            dst4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            dst[i] = 0.0f;
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

__global__ void __launch_bounds__(256) moe_nvfp4_f32_to_bf16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n
) {
    qwen::moe_ptx::pdl_wait();
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if (((n & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
        const int64_t n8 = n >> 3;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < n8; i += stride) {
            const float4 v0 = __ldg(src4 + (i << 1));
            const float4 v1 = __ldg(src4 + (i << 1) + 1);
            dst4[i] = make_uint4(
                nvfp4_pack_bf16x2(v0.x, v0.y),
                nvfp4_pack_bf16x2(v0.z, v0.w),
                nvfp4_pack_bf16x2(v1.x, v1.y),
                nvfp4_pack_bf16x2(v1.z, v1.w));
        }
    } else if (((n & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
        const int64_t n4 = n >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        uint2* dst2 = reinterpret_cast<uint2*>(dst);
        for (int64_t i = tid; i < n4; i += stride) {
            const float4 v = __ldg(src4 + i);
            dst2[i] = make_uint2(nvfp4_pack_bf16x2(v.x, v.y), nvfp4_pack_bf16x2(v.z, v.w));
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            dst[i] = qwen::f32_to_bf16(__ldg(src + i));
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// Sprint 33 fused group-plan + parallel out_f32 zeroing kernel:
// - blockIdx.x == 0: builds compact expert groups of up to kMaxGrp pairs (4 or 8).
// - blockIdx.x >= 1: zeroes out_f32 in parallel on idle SMs (100% hidden behind CTA 0),
//   eliminating the separate moe_nvfp4_zero_f32_kernel launch and barrier.
template <int32_t kMaxGrp = kNvfp4SmallGrpMax>
__global__ void __launch_bounds__(256) moe_nvfp4_small_group_plan_zero_kernel(
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ grp_expert,
    int32_t* __restrict__ grp_count,
    int32_t* __restrict__ grp_pairs,
    int32_t* __restrict__ d_num_groups,
    int32_t total_pairs,
    int32_t num_experts,
    float* __restrict__ zero_dst,
    int64_t zero_n
) {
    qwen::moe_ptx::pdl_wait();

    if (blockIdx.x > 0) {
        if (zero_dst != nullptr && zero_n > 0) {
            const int64_t z_tid = static_cast<int64_t>(blockIdx.x - 1) * blockDim.x + threadIdx.x;
            const int64_t z_stride = static_cast<int64_t>(gridDim.x - 1) * blockDim.x;
            if (((zero_n & 3) == 0) && ((reinterpret_cast<uintptr_t>(zero_dst) & 15u) == 0u)) {
                const int64_t n4 = zero_n >> 2;
                float4* dst4 = reinterpret_cast<float4*>(zero_dst);
                for (int64_t i = z_tid; i < n4; i += z_stride) {
                    dst4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
                for (int64_t i = z_tid; i < zero_n; i += z_stride) {
                    zero_dst[i] = 0.0f;
                }
            }
        }
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_pair_off[256];
    __shared__ int32_t s_cursor[256];
    __shared__ int32_t s_grp_off[256];
    __shared__ int32_t s_sorted_pairs[256];
    __shared__ int32_t s_warp_c[8];
    __shared__ int32_t s_warp_ng[8];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    s_cnt[tid] = 0;
    int32_t my_e = -1;
    if (tid < total_pairs) {
        const int32_t e = topk_indices[tid];
        const float w = topk_weights[tid];
        if (e >= 0 && e < num_experts && w != 0.0f) {
            my_e = e;
        }
    }
    __syncthreads();

    if (my_e >= 0) {
        atomicAdd(&s_cnt[my_e], 1);
    }
    __syncthreads();

    const int32_t c = (tid < num_experts) ? s_cnt[tid] : 0;
    const int32_t ng = (c + (kMaxGrp - 1)) / kMaxGrp;

    int32_t c_inc = c;
    int32_t ng_inc = ng;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t vc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
        const int32_t vng = __shfl_up_sync(0xFFFFFFFFu, ng_inc, off);
        if (lane >= off) {
            c_inc += vc;
            ng_inc += vng;
        }
    }
    if (lane == 31) {
        s_warp_c[warp] = c_inc;
        s_warp_ng[warp] = ng_inc;
    }
    __syncthreads();

    if (warp == 0) {
        const int32_t orig_wc = (lane < 8) ? s_warp_c[lane] : 0;
        const int32_t orig_wng = (lane < 8) ? s_warp_ng[lane] : 0;
        int32_t wc = orig_wc;
        int32_t wng = orig_wng;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t pc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            const int32_t png = __shfl_up_sync(0xFFFFFFFFu, wng, off);
            if (lane >= off) {
                wc += pc;
                wng += png;
            }
        }
        if (lane < 8) {
            s_warp_c[lane] = wc - orig_wc;
            s_warp_ng[lane] = wng - orig_wng;
        }
        if (lane == 7) {
            d_num_groups[0] = wng;
        }
    }
    __syncthreads();

    const int32_t pair_exc = s_warp_c[warp] + (c_inc - c);
    const int32_t grp_exc = s_warp_ng[warp] + (ng_inc - ng);
    s_pair_off[tid] = pair_exc;
    s_cursor[tid] = pair_exc;
    s_grp_off[tid] = grp_exc;
    __syncthreads();

    if (my_e >= 0) {
        const int32_t pos = atomicAdd(&s_cursor[my_e], 1);
        s_sorted_pairs[pos] = tid;
    }
    __syncthreads();

    if (tid < num_experts && c > 0) {
        const int32_t base_p = s_pair_off[tid];
        const int32_t base_g = s_grp_off[tid];
        for (int32_t k = 0; k < ng; ++k) {
            const int32_t g = base_g + k;
            const int32_t start = k * kMaxGrp;
            const int32_t gc = min(kMaxGrp, c - start);
            grp_expert[g] = tid;
            grp_count[g] = gc;
            int32_t* dst = grp_pairs + g * kMaxGrp;
            #pragma unroll
            for (int32_t i = 0; i < kMaxGrp; ++i) {
                dst[i] = (i < gc) ? s_sorted_pairs[base_p + start + i] : 0;
            }
        }
    }

    qwen::moe_ptx::pdl_trigger();
}

__global__ void __launch_bounds__(256) moe_nvfp4_small_group_plan_kernel(
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ grp_expert,
    int32_t* __restrict__ grp_count,
    int32_t* __restrict__ grp_pairs,
    int32_t* __restrict__ d_num_groups,
    int32_t total_pairs,
    int32_t num_experts
) {
    qwen::moe_ptx::pdl_wait();

    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_pair_off[256];
    __shared__ int32_t s_cursor[256];
    __shared__ int32_t s_grp_off[256];
    __shared__ int32_t s_sorted_pairs[256];
    __shared__ int32_t s_warp_c[8];
    __shared__ int32_t s_warp_ng[8];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    s_cnt[tid] = 0;
    int32_t my_e = -1;
    if (tid < total_pairs) {
        const int32_t e = topk_indices[tid];
        const float w = topk_weights[tid];
        if (e >= 0 && e < num_experts && w != 0.0f) {
            my_e = e;
        }
    }
    __syncthreads();

    if (my_e >= 0) {
        atomicAdd(&s_cnt[my_e], 1);
    }
    __syncthreads();

    const int32_t c = (tid < num_experts) ? s_cnt[tid] : 0;
    const int32_t ng = (c + (kNvfp4SmallGrpMax - 1)) / kNvfp4SmallGrpMax;

    int32_t c_inc = c;
    int32_t ng_inc = ng;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t vc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
        const int32_t vng = __shfl_up_sync(0xFFFFFFFFu, ng_inc, off);
        if (lane >= off) {
            c_inc += vc;
            ng_inc += vng;
        }
    }
    if (lane == 31) {
        s_warp_c[warp] = c_inc;
        s_warp_ng[warp] = ng_inc;
    }
    __syncthreads();

    if (warp == 0) {
        const int32_t orig_wc = (lane < 8) ? s_warp_c[lane] : 0;
        const int32_t orig_wng = (lane < 8) ? s_warp_ng[lane] : 0;
        int32_t wc = orig_wc;
        int32_t wng = orig_wng;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t pc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            const int32_t png = __shfl_up_sync(0xFFFFFFFFu, wng, off);
            if (lane >= off) {
                wc += pc;
                wng += png;
            }
        }
        if (lane < 8) {
            s_warp_c[lane] = wc - orig_wc;
            s_warp_ng[lane] = wng - orig_wng;
        }
        if (lane == 7) {
            d_num_groups[0] = wng;
        }
    }
    __syncthreads();

    const int32_t pair_exc = s_warp_c[warp] + (c_inc - c);
    const int32_t grp_exc = s_warp_ng[warp] + (ng_inc - ng);
    s_pair_off[tid] = pair_exc;
    s_cursor[tid] = pair_exc;
    s_grp_off[tid] = grp_exc;
    __syncthreads();

    if (my_e >= 0) {
        const int32_t pos = atomicAdd(&s_cursor[my_e], 1);
        s_sorted_pairs[pos] = tid;
    }
    __syncthreads();

    if (tid < num_experts && c > 0) {
        const int32_t base_p = s_pair_off[tid];
        const int32_t base_g = s_grp_off[tid];
        for (int32_t k = 0; k < ng; ++k) {
            const int32_t g = base_g + k;
            const int32_t start = k * kNvfp4SmallGrpMax;
            const int32_t gc = min(kNvfp4SmallGrpMax, c - start);
            grp_expert[g] = tid;
            grp_count[g] = gc;
            int32_t* dst = grp_pairs + g * kNvfp4SmallGrpMax;
            #pragma unroll
            for (int32_t i = 0; i < kNvfp4SmallGrpMax; ++i) {
                dst[i] = (i < gc) ? s_sorted_pairs[base_p + start + i] : 0;
            }
        }
    }

    qwen::moe_ptx::pdl_trigger();
}

template <bool ActIsFp32, typename WeightView, int kRowsPerWarp = 2>
__global__ void __launch_bounds__(128) moe_nvfp4_grouped_decode_fc1_kernel(
    const void* __restrict__ x_ptr,
    WeightView w_view,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_pairs,
    const int32_t* __restrict__ d_num_groups,
    float* __restrict__ mid_f32,
    int32_t hidden,
    int32_t inter,
    int32_t top_k
) {
    qwen::moe_ptx::pdl_wait();

    const int32_t g = static_cast<int32_t>(blockIdx.y);
    const int32_t num_groups = d_num_groups[0];
    if (g >= num_groups) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    constexpr int32_t kMaxGrp = kNvfp4SmallGrpMax;
    constexpr int32_t kChunk = 2048;
    constexpr int32_t kSmemRowStride = nvfp4_pad72_elems(kChunk);
    static_assert(
        static_cast<size_t>(kMaxGrp) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) +
            2u * static_cast<size_t>(kMaxGrp) * sizeof(int32_t) <= 49152,
        "moe_nvfp4_grouped_decode_fc1_kernel static SMEM exceeds 48 KiB");
    __shared__ __align__(16) uint16_t s_x[kMaxGrp][kSmemRowStride];
    __shared__ int32_t s_pair_id[kMaxGrp];
    __shared__ int32_t s_tok_id[kMaxGrp];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t expert = grp_expert[g];
    const int32_t cnt = grp_count[g];
    if (tid < kMaxGrp) {
        if (tid < cnt) {
            const int32_t p = grp_pairs[g * kMaxGrp + tid];
            s_pair_id[tid] = p;
            s_tok_id[tid] = p / top_k;
        } else {
            s_pair_id[tid] = 0;
            s_tok_id[tid] = 0;
        }
    }
    __syncthreads();

    const int32_t col0 = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * kRowsPerWarp;
    const int32_t k_blocks_16 = hidden >> 4;
    const int32_t hidden_bytes = hidden >> 1;
    const uint8_t* w_exp = w_view.expert_fp4(expert);
    const uint8_t* sf_exp = w_view.expert_bs(expert);
    const float* gs_exp = w_view.expert_gs(expert);

    const float gs_gate = __ldg(gs_exp);
    const float gs_up = __ldg(gs_exp + 1);

    const uint8_t* gw_rows[kRowsPerWarp];
    const uint8_t* uw_rows[kRowsPerWarp];
    const uint8_t* gbs_rows[kRowsPerWarp];
    const uint8_t* ubs_rows[kRowsPerWarp];
    float g_acc[kRowsPerWarp][kMaxGrp];
    float u_acc[kRowsPerWarp][kMaxGrp];
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int32_t col = col0 + r;
        if (col < inter) {
            const int64_t g_row = static_cast<int64_t>(col);
            const int64_t u_row = static_cast<int64_t>(inter + col);
            gw_rows[r] = w_exp + g_row * hidden_bytes;
            uw_rows[r] = w_exp + u_row * hidden_bytes;
            gbs_rows[r] = sf_exp + g_row * k_blocks_16;
            ubs_rows[r] = sf_exp + u_row * k_blocks_16;
        } else {
            gw_rows[r] = nullptr;
            uw_rows[r] = nullptr;
            gbs_rows[r] = nullptr;
            ubs_rows[r] = nullptr;
        }
        #pragma unroll
        for (int i = 0; i < kMaxGrp; ++i) {
            g_acc[r][i] = 0.0f;
            u_acc[r][i] = 0.0f;
        }
    }

    const bool vec16 = ((k_blocks_16 & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_exp) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sf_exp) & 1u) == 0u);

    for (int32_t k_base = 0; k_base < hidden; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, hidden - k_base);
        if constexpr (ActIsFp32) {
            const float* xp_base = static_cast<const float*>(x_ptr);
            if (((reinterpret_cast<uintptr_t>(xp_base) & 15u) == 0u) &&
                ((hidden & 3) == 0) && ((k_rem & 3) == 0)) {
                const int32_t n4 = k_rem >> 2;
                const int32_t total_v = cnt * n4;
                if (n4 == 512) {
                    for (int32_t idx = tid; idx < total_v; idx += 128) {
                        const int32_t i = idx >> 9;
                        const int32_t v = idx & 511;
                        const float4* x4 = reinterpret_cast<const float4*>(
                            xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base);
                        *reinterpret_cast<uint2*>(s_x[i] + nvfp4_pad72_idx(v << 2)) =
                            f32x4_to_h2x2_div32(__ldg(x4 + v));
                    }
                } else {
                    for (int32_t idx = tid; idx < total_v; idx += 128) {
                        const int32_t i = idx / n4;
                        const int32_t v = idx - i * n4;
                        const float4* x4 = reinterpret_cast<const float4*>(
                            xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base);
                        *reinterpret_cast<uint2*>(s_x[i] + nvfp4_pad72_idx(v << 2)) =
                            f32x4_to_h2x2_div32(__ldg(x4 + v));
                    }
                }
            } else {
                const int32_t total_e = cnt * k_rem;
                for (int32_t idx = tid; idx < total_e; idx += 128) {
                    const int32_t i = idx / k_rem;
                    const int32_t c = idx - i * k_rem;
                    const __half h = __float2half_rn(
                        __ldg(xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base + c) * 0.03125f);
                    uint16_t bits;
                    std::memcpy(&bits, &h, 2);
                    s_x[i][nvfp4_pad72_idx(c)] = bits;
                }
            }
        } else {
            const uint16_t* xp_base = static_cast<const uint16_t*>(x_ptr);
            if (((reinterpret_cast<uintptr_t>(xp_base) & 15u) == 0u) &&
                ((hidden & 7) == 0) && ((k_rem & 7) == 0)) {
                const int32_t n8 = k_rem >> 3;
                const int32_t total_v = cnt * n8;
                if (n8 == 256) {
                    for (int32_t idx = tid; idx < total_v; idx += 128) {
                        const int32_t i = idx >> 8;
                        const int32_t v = idx & 255;
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base);
                        const uint4 raw = __ldg(src4 + v);
                        uint32_t d[4];
                        bf16_u4_to_h2x4_div32(raw, d);
                        *reinterpret_cast<uint4*>(s_x[i] + nvfp4_pad72_idx(v << 3)) =
                            make_uint4(d[0], d[1], d[2], d[3]);
                    }
                } else {
                    for (int32_t idx = tid; idx < total_v; idx += 128) {
                        const int32_t i = idx / n8;
                        const int32_t v = idx - i * n8;
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base);
                        const uint4 raw = __ldg(src4 + v);
                        uint32_t d[4];
                        bf16_u4_to_h2x4_div32(raw, d);
                        *reinterpret_cast<uint4*>(s_x[i] + nvfp4_pad72_idx(v << 3)) =
                            make_uint4(d[0], d[1], d[2], d[3]);
                    }
                }
            } else {
                const int32_t total_e = cnt * k_rem;
                for (int32_t idx = tid; idx < total_e; idx += 128) {
                    const int32_t i = idx / k_rem;
                    const int32_t c = idx - i * k_rem;
                    const __half h = __float2half_rn(
                        qwen::bf16_to_f32(__ldg(xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base + c)) * 0.03125f);
                    uint16_t bits;
                    std::memcpy(&bits, &h, 2);
                    s_x[i][nvfp4_pad72_idx(c)] = bits;
                }
            }
        }
        __syncthreads();

        if (col0 < inter) {
            const int64_t w_kb_off = static_cast<int64_t>(k_base >> 1);
            const int64_t bs_kb_off = static_cast<int64_t>(k_base >> 4);
            if (vec16 && ((k_rem & 31) == 0)) {
                const int32_t k_rem_blocks32 = k_rem >> 5;
                if (lane < k_rem_blocks32) {
                    uint4 gp16_cur[kRowsPerWarp], up16_cur[kRowsPerWarp];
                    uint16_t gsf2_cur[kRowsPerWarp], usf2_cur[kRowsPerWarp];
                    #pragma unroll
                    for (int r = 0; r < kRowsPerWarp; ++r) {
                        if (gw_rows[r]) {
                            gp16_cur[r] = ld_nvfp4_uint4_pol<false>(gw_rows[r] + w_kb_off + (lane << 4), 0ull);
                            up16_cur[r] = ld_nvfp4_uint4_pol<false>(uw_rows[r] + w_kb_off + (lane << 4), 0ull);
                            gsf2_cur[r] = __ldg(reinterpret_cast<const uint16_t*>(gbs_rows[r] + bs_kb_off + (lane << 1)));
                            usf2_cur[r] = __ldg(reinterpret_cast<const uint16_t*>(ubs_rows[r] + bs_kb_off + (lane << 1)));
                        }
                    }

                    for (int32_t kb2 = lane; kb2 < k_rem_blocks32; kb2 += 32) {
                        const int32_t kb2_nxt = kb2 + 32;
                        const bool has_nxt = (kb2_nxt < k_rem_blocks32);
                        uint4 gp16_nxt[kRowsPerWarp], up16_nxt[kRowsPerWarp];
                        uint16_t gsf2_nxt[kRowsPerWarp], usf2_nxt[kRowsPerWarp];
                        if (has_nxt) {
                            #pragma unroll
                            for (int r = 0; r < kRowsPerWarp; ++r) {
                                if (gw_rows[r]) {
                                    gp16_nxt[r] = ld_nvfp4_uint4_pol<false>(gw_rows[r] + w_kb_off + (kb2_nxt << 4), 0ull);
                                    up16_nxt[r] = ld_nvfp4_uint4_pol<false>(uw_rows[r] + w_kb_off + (kb2_nxt << 4), 0ull);
                                    gsf2_nxt[r] = __ldg(reinterpret_cast<const uint16_t*>(gbs_rows[r] + bs_kb_off + (kb2_nxt << 1)));
                                    usf2_nxt[r] = __ldg(reinterpret_cast<const uint16_t*>(ubs_rows[r] + bs_kb_off + (kb2_nxt << 1)));
                                }
                            }
                        }

                        const int32_t smem_off0 = nvfp4_pad72_idx(kb2 << 5);
                        #pragma unroll
                        for (int r = 0; r < kRowsPerWarp; ++r) {
                            if (gw_rows[r]) {
                                const float2 gs_f = e4m3x2_to_f32x2(gsf2_cur[r]);
                                const float2 us_f = e4m3x2_to_f32x2(usf2_cur[r]);
                                uint32_t gw_h2[8], uw_h2[8];

                                nvfp4_decode16_to_h2(gp16_cur[r].x, gp16_cur[r].y, gw_h2);
                                nvfp4_decode16_to_h2(up16_cur[r].x, up16_cur[r].y, uw_h2);
                                const float gsx = gs_f.x * 32.0f;
                                const float usx = us_f.x * 32.0f;
                                #pragma unroll
                                for (int i = 0; i < kMaxGrp; ++i) {
                                    if (i < cnt) {
                                        uint32_t x_h2[8];
                                        load_x16_h2_smem(s_x[i] + smem_off0, x_h2);
                                        nvfp4_h2_dot16_regs(gw_h2, gsx, x_h2, g_acc[r][i]);
                                        nvfp4_h2_dot16_regs(uw_h2, usx, x_h2, u_acc[r][i]);
                                    }
                                }

                                nvfp4_decode16_to_h2(gp16_cur[r].z, gp16_cur[r].w, gw_h2);
                                nvfp4_decode16_to_h2(up16_cur[r].z, up16_cur[r].w, uw_h2);
                                const float gsy = gs_f.y * 32.0f;
                                const float usy = us_f.y * 32.0f;
                                #pragma unroll
                                for (int i = 0; i < kMaxGrp; ++i) {
                                    if (i < cnt) {
                                        uint32_t x_h2[8];
                                        load_x16_h2_smem(s_x[i] + smem_off0 + 16, x_h2);
                                        nvfp4_h2_dot16_regs(gw_h2, gsy, x_h2, g_acc[r][i]);
                                        nvfp4_h2_dot16_regs(uw_h2, usy, x_h2, u_acc[r][i]);
                                    }
                                }
                            }
                        }

                        if (has_nxt) {
                            #pragma unroll
                            for (int r = 0; r < kRowsPerWarp; ++r) {
                                gp16_cur[r] = gp16_nxt[r];
                                up16_cur[r] = up16_nxt[r];
                                gsf2_cur[r] = gsf2_nxt[r];
                                usf2_cur[r] = usf2_nxt[r];
                            }
                        }
                    }
                }
            } else {
                const int32_t k_rem_blocks16 = k_rem >> 4;
                for (int32_t kb = lane; kb < k_rem_blocks16; kb += 32) {
                    const int32_t smem_off = nvfp4_pad72_idx(kb << 4);
                    #pragma unroll
                    for (int r = 0; r < kRowsPerWarp; ++r) {
                        if (gw_rows[r]) {
                            const uint64_t gp8 = ld_nvfp4_u64_pol<false>(gw_rows[r] + w_kb_off + (kb << 3), 0ull);
                            const uint64_t up8 = ld_nvfp4_u64_pol<false>(uw_rows[r] + w_kb_off + (kb << 3), 0ull);
                            const float gsf = e4m3_to_f32(__ldg(gbs_rows[r] + bs_kb_off + kb)) * 32.0f;
                            const float usf = e4m3_to_f32(__ldg(ubs_rows[r] + bs_kb_off + kb)) * 32.0f;
                            uint32_t gw_h2[8], uw_h2[8];
                            nvfp4_decode16_to_h2(static_cast<uint32_t>(gp8), static_cast<uint32_t>(gp8 >> 32), gw_h2);
                            nvfp4_decode16_to_h2(static_cast<uint32_t>(up8), static_cast<uint32_t>(up8 >> 32), uw_h2);
                            #pragma unroll
                            for (int i = 0; i < kMaxGrp; ++i) {
                                if (i < cnt) {
                                    uint32_t x_h2[8];
                                    load_x16_h2_smem(s_x[i] + smem_off, x_h2);
                                    nvfp4_h2_dot16_regs(gw_h2, gsf, x_h2, g_acc[r][i]);
                                    nvfp4_h2_dot16_regs(uw_h2, usf, x_h2, u_acc[r][i]);
                                }
                            }
                        }
                    }
                }
            }
        }
        if ((k_base + kChunk) < hidden) __syncthreads();
    }

    if (col0 < inter) {
        #pragma unroll
        for (int i = 0; i < kMaxGrp; ++i) {
            if (i < cnt) {
                float res[kRowsPerWarp];
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    const float vg = qwen::moe_ptx::warp_sum(g_acc[r][i]) * gs_gate;
                    const float vu = qwen::moe_ptx::warp_sum(u_acc[r][i]) * gs_up;
                    res[r] = qwen::silu(vg) * vu;
                }
                if (lane == 0) {
                    float* dst = mid_f32 + static_cast<int64_t>(s_pair_id[i]) * inter + col0;
                    if constexpr (kRowsPerWarp == 2) {
                        if (col0 + 2 <= inter && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                            *reinterpret_cast<float2*>(dst) = make_float2(res[0], res[1]);
                        } else {
                            #pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                if (col0 + r < inter) dst[r] = res[r];
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < kRowsPerWarp; ++r) {
                            if (col0 + r < inter) dst[r] = res[r];
                        }
                    }
                }
            }
        }
    }

    qwen::moe_ptx::pdl_trigger();
}

// Sprint 33 high-occupancy half-warp grouped decode FC1 kernel (SM120a):
// - 4 warps = 8 half-warps (128 threads), 1 output col/half-warp = 8 cols/CTA (same grid).
// - Dual kMaxGrp (4 for tokens <= 12, 8 for tokens > 12) + kChunk = 1024:
//   * kMaxGrp=4: 9.03 KiB static SMEM, 8 acc regs/thread (~56-64 regs -> 6-8 CTAs/SM = 24-32 warps/SM!).
//   * kMaxGrp=8: 18.06 KiB static SMEM, 16 acc regs/thread (~68-76 regs -> 5 CTAs/SM = 20 warps/SM!).
//   (vs Sprint 32's 36.1 KiB SMEM / ~124 regs -> only 2 CTAs/SM = 8 warps/SM).
// - Coalesced 256B L2::256B half-warp weight streaming (matching grouped FC2's winning pattern),
//   no cur/nxt double-buffer register bloat, dedicated cnt==1 fast path, and parallel silu epilogue.
template <bool ActIsFp32, typename WeightView, int kMaxGrp, int kChunk = 1024, bool kEvictFirst = false>
__global__ void __launch_bounds__(128, (kMaxGrp <= 4) ? 6 : 5) moe_nvfp4_grouped_decode_fc1_s33_kernel(
    const void* __restrict__ x_ptr,
    WeightView w_view,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_pairs,
    const int32_t* __restrict__ d_num_groups,
    float* __restrict__ mid_f32,
    int32_t hidden,
    int32_t inter,
    int32_t top_k
) {
    static_assert(kMaxGrp <= 16, "moe_nvfp4_grouped_decode_fc1_s33_kernel lane16 epilogue requires kMaxGrp <= 16");
    constexpr int32_t kSmemRowStride = nvfp4_pad72_elems(kChunk);
    static_assert(
        static_cast<size_t>(kMaxGrp) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) +
            2u * static_cast<size_t>(kMaxGrp) * sizeof(int32_t) <= 49152,
        "moe_nvfp4_grouped_decode_fc1_s33_kernel static SMEM exceeds 48 KiB");

    qwen::moe_ptx::pdl_wait();

    const int32_t g = static_cast<int32_t>(blockIdx.y);
    const int32_t num_groups = d_num_groups[0];
    if (g >= num_groups) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    __shared__ __align__(16) uint16_t s_x[kMaxGrp][kSmemRowStride];
    __shared__ int32_t s_pair_id[kMaxGrp];
    __shared__ int32_t s_tok_id[kMaxGrp];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t hw_id = tid >> 4;
    const int32_t lane16 = tid & 15;

    const int32_t expert = grp_expert[g];
    const int32_t cnt = grp_count[g];
    if (tid < kMaxGrp) {
        if (tid < cnt) {
            const int32_t p = grp_pairs[g * kMaxGrp + tid];
            s_pair_id[tid] = p;
            s_tok_id[tid] = p / top_k;
        } else {
            s_pair_id[tid] = 0;
            s_tok_id[tid] = 0;
        }
    }
    __syncthreads();

    const int32_t col = static_cast<int32_t>(blockIdx.x) * 8 + hw_id;
    const bool col_ok = (col < inter);
    const int32_t k_blocks_16 = hidden >> 4;
    const int32_t hidden_bytes = hidden >> 1;
    const uint8_t* w_exp = w_view.expert_fp4(expert);
    const uint8_t* sf_exp = w_view.expert_bs(expert);
    const float* gs_exp = w_view.expert_gs(expert);

    const float gs_gate = __ldg(gs_exp);
    const float gs_up = __ldg(gs_exp + 1);
    const uint64_t pol = kEvictFirst ? qwen::moe_ptx::l2_evict_first_policy() : 0ull;

    const int64_t g_row = static_cast<int64_t>(col);
    const int64_t u_row = static_cast<int64_t>(inter + col);
    const uint8_t* gw_row = col_ok ? (w_exp + g_row * hidden_bytes) : nullptr;
    const uint8_t* uw_row = col_ok ? (w_exp + u_row * hidden_bytes) : nullptr;
    const uint8_t* gbs_row = col_ok ? (sf_exp + g_row * k_blocks_16) : nullptr;
    const uint8_t* ubs_row = col_ok ? (sf_exp + u_row * k_blocks_16) : nullptr;

    float g_acc[kMaxGrp];
    float u_acc[kMaxGrp];
    #pragma unroll
    for (int i = 0; i < kMaxGrp; ++i) {
        g_acc[i] = 0.0f;
        u_acc[i] = 0.0f;
    }

    const bool vec16 = ((k_blocks_16 & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_exp) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sf_exp) & 1u) == 0u);

    for (int32_t k_base = 0; k_base < hidden; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, hidden - k_base);
        if constexpr (ActIsFp32) {
            const float* xp_base = static_cast<const float*>(x_ptr);
            if (((reinterpret_cast<uintptr_t>(xp_base) & 15u) == 0u) &&
                ((hidden & 3) == 0) && ((k_rem & 3) == 0)) {
                const int32_t n4 = k_rem >> 2;
                if (n4 == 256) {
                    const int32_t s_off0 = nvfp4_pad72_idx(tid << 2);
                    const int32_t s_off1 = nvfp4_pad72_idx((tid + 128) << 2);
                    for (int32_t i = 0; i < cnt; ++i) {
                        const float4* x4 = reinterpret_cast<const float4*>(
                            xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base);
                        *reinterpret_cast<uint2*>(s_x[i] + s_off0) = f32x4_to_h2x2_div32(__ldg(x4 + tid));
                        *reinterpret_cast<uint2*>(s_x[i] + s_off1) = f32x4_to_h2x2_div32(__ldg(x4 + tid + 128));
                    }
                } else {
                    const int32_t total_v = cnt * n4;
                    for (int32_t idx = tid; idx < total_v; idx += 128) {
                        const int32_t i = idx / n4;
                        const int32_t v = idx - i * n4;
                        const float4* x4 = reinterpret_cast<const float4*>(
                            xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base);
                        *reinterpret_cast<uint2*>(s_x[i] + nvfp4_pad72_idx(v << 2)) =
                            f32x4_to_h2x2_div32(__ldg(x4 + v));
                    }
                }
            } else {
                const int32_t total_e = cnt * k_rem;
                for (int32_t idx = tid; idx < total_e; idx += 128) {
                    const int32_t i = idx / k_rem;
                    const int32_t c = idx - i * k_rem;
                    const __half h = __float2half_rn(
                        __ldg(xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base + c) * 0.03125f);
                    uint16_t bits;
                    std::memcpy(&bits, &h, 2);
                    s_x[i][nvfp4_pad72_idx(c)] = bits;
                }
            }
        } else {
            const uint16_t* xp_base = static_cast<const uint16_t*>(x_ptr);
            if (((reinterpret_cast<uintptr_t>(xp_base) & 15u) == 0u) &&
                ((hidden & 7) == 0) && ((k_rem & 7) == 0)) {
                const int32_t n8 = k_rem >> 3;
                if (n8 == 128) {
                    // Exact 1 uint4 (8 BF16) per thread per row -> 0 div/mod, 100% coalesced!
                    const int32_t s_off = nvfp4_pad72_idx(tid << 3);
                    for (int32_t i = 0; i < cnt; ++i) {
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base);
                        uint32_t d[4];
                        bf16_u4_to_h2x4_div32(__ldg(src4 + tid), d);
                        *reinterpret_cast<uint4*>(s_x[i] + s_off) = make_uint4(d[0], d[1], d[2], d[3]);
                    }
                } else {
                    const int32_t total_v = cnt * n8;
                    for (int32_t idx = tid; idx < total_v; idx += 128) {
                        const int32_t i = idx / n8;
                        const int32_t v = idx - i * n8;
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base);
                        uint32_t d[4];
                        bf16_u4_to_h2x4_div32(__ldg(src4 + v), d);
                        *reinterpret_cast<uint4*>(s_x[i] + nvfp4_pad72_idx(v << 3)) =
                            make_uint4(d[0], d[1], d[2], d[3]);
                    }
                }
            } else {
                const int32_t total_e = cnt * k_rem;
                for (int32_t idx = tid; idx < total_e; idx += 128) {
                    const int32_t i = idx / k_rem;
                    const int32_t c = idx - i * k_rem;
                    const __half h = __float2half_rn(
                        qwen::bf16_to_f32(__ldg(xp_base + static_cast<int64_t>(s_tok_id[i]) * hidden + k_base + c)) * 0.03125f);
                    uint16_t bits;
                    std::memcpy(&bits, &h, 2);
                    s_x[i][nvfp4_pad72_idx(c)] = bits;
                }
            }
        }
        __syncthreads();

        if (col_ok) {
            const int64_t w_kb_off = static_cast<int64_t>(k_base >> 1);
            const int64_t bs_kb_off = static_cast<int64_t>(k_base >> 4);
            if (vec16 && ((k_rem & 31) == 0)) {
                const int32_t k_rem_blocks32 = k_rem >> 5;
                if (cnt == 1) {
                    for (int32_t kb2 = lane16; kb2 < k_rem_blocks32; kb2 += 16) {
                        const uint4 gp16 = ld_nvfp4_uint4_pol<kEvictFirst>(gw_row + w_kb_off + (kb2 << 4), pol);
                        const uint4 up16 = ld_nvfp4_uint4_pol<kEvictFirst>(uw_row + w_kb_off + (kb2 << 4), pol);
                        const uint16_t gsf2 = __ldg(reinterpret_cast<const uint16_t*>(gbs_row + bs_kb_off + (kb2 << 1)));
                        const uint16_t usf2 = __ldg(reinterpret_cast<const uint16_t*>(ubs_row + bs_kb_off + (kb2 << 1)));
                        const float2 gs_f = e4m3x2_to_f32x2(gsf2);
                        const float2 us_f = e4m3x2_to_f32x2(usf2);
                        const int32_t smem_off0 = nvfp4_pad72_idx(kb2 << 5);
                        uint32_t x_h2[8];
                        load_x16_h2_smem(s_x[0] + smem_off0, x_h2);
                        nvfp4_dot16_hfma2_regs(gp16.x, gp16.y, gs_f.x * 32.0f, x_h2, g_acc[0]);
                        nvfp4_dot16_hfma2_regs(up16.x, up16.y, us_f.x * 32.0f, x_h2, u_acc[0]);
                        load_x16_h2_smem(s_x[0] + smem_off0 + 16, x_h2);
                        nvfp4_dot16_hfma2_regs(gp16.z, gp16.w, gs_f.y * 32.0f, x_h2, g_acc[0]);
                        nvfp4_dot16_hfma2_regs(up16.z, up16.w, us_f.y * 32.0f, x_h2, u_acc[0]);
                    }
                } else {
                    for (int32_t kb2 = lane16; kb2 < k_rem_blocks32; kb2 += 16) {
                        const uint4 gp16 = ld_nvfp4_uint4_pol<kEvictFirst>(gw_row + w_kb_off + (kb2 << 4), pol);
                        const uint4 up16 = ld_nvfp4_uint4_pol<kEvictFirst>(uw_row + w_kb_off + (kb2 << 4), pol);
                        const uint16_t gsf2 = __ldg(reinterpret_cast<const uint16_t*>(gbs_row + bs_kb_off + (kb2 << 1)));
                        const uint16_t usf2 = __ldg(reinterpret_cast<const uint16_t*>(ubs_row + bs_kb_off + (kb2 << 1)));
                        const float2 gs_f = e4m3x2_to_f32x2(gsf2);
                        const float2 us_f = e4m3x2_to_f32x2(usf2);
                        const int32_t smem_off0 = nvfp4_pad72_idx(kb2 << 5);

                        uint32_t gw_h2[8], uw_h2[8];
                        nvfp4_decode16_to_h2(gp16.x, gp16.y, gw_h2);
                        nvfp4_decode16_to_h2(up16.x, up16.y, uw_h2);
                        const float gsx = gs_f.x * 32.0f;
                        const float usx = us_f.x * 32.0f;
                        #pragma unroll
                        for (int i = 0; i < kMaxGrp; ++i) {
                            if (i < cnt) {
                                uint32_t x_h2[8];
                                load_x16_h2_smem(s_x[i] + smem_off0, x_h2);
                                nvfp4_h2_dot16_regs(gw_h2, gsx, x_h2, g_acc[i]);
                                nvfp4_h2_dot16_regs(uw_h2, usx, x_h2, u_acc[i]);
                            }
                        }

                        nvfp4_decode16_to_h2(gp16.z, gp16.w, gw_h2);
                        nvfp4_decode16_to_h2(up16.z, up16.w, uw_h2);
                        const float gsy = gs_f.y * 32.0f;
                        const float usy = us_f.y * 32.0f;
                        #pragma unroll
                        for (int i = 0; i < kMaxGrp; ++i) {
                            if (i < cnt) {
                                uint32_t x_h2[8];
                                load_x16_h2_smem(s_x[i] + smem_off0 + 16, x_h2);
                                nvfp4_h2_dot16_regs(gw_h2, gsy, x_h2, g_acc[i]);
                                nvfp4_h2_dot16_regs(uw_h2, usy, x_h2, u_acc[i]);
                            }
                        }
                    }
                }
            } else {
                const int32_t k_rem_blocks16 = k_rem >> 4;
                for (int32_t kb = lane16; kb < k_rem_blocks16; kb += 16) {
                    const uint64_t gp8 = ld_nvfp4_u64_pol<kEvictFirst>(gw_row + w_kb_off + (kb << 3), pol);
                    const uint64_t up8 = ld_nvfp4_u64_pol<kEvictFirst>(uw_row + w_kb_off + (kb << 3), pol);
                    const float gsf = e4m3_to_f32(__ldg(gbs_row + bs_kb_off + kb)) * 32.0f;
                    const float usf = e4m3_to_f32(__ldg(ubs_row + bs_kb_off + kb)) * 32.0f;
                    const int32_t smem_off = nvfp4_pad72_idx(kb << 4);
                    uint32_t gw_h2[8], uw_h2[8];
                    nvfp4_decode16_to_h2(static_cast<uint32_t>(gp8), static_cast<uint32_t>(gp8 >> 32), gw_h2);
                    nvfp4_decode16_to_h2(static_cast<uint32_t>(up8), static_cast<uint32_t>(up8 >> 32), uw_h2);
                    #pragma unroll
                    for (int i = 0; i < kMaxGrp; ++i) {
                        if (i < cnt) {
                            uint32_t x_h2[8];
                            load_x16_h2_smem(s_x[i] + smem_off, x_h2);
                            nvfp4_h2_dot16_regs(gw_h2, gsf, x_h2, g_acc[i]);
                            nvfp4_h2_dot16_regs(uw_h2, usf, x_h2, u_acc[i]);
                        }
                    }
                }
            }
        }
        if ((k_base + kChunk) < hidden) __syncthreads();
    }

    // Uniform half-warp reduction across all active lanes; lane16 == i computes silu*up in parallel
    // across all cnt pairs and writes coalesced 32B sectors across the CTA's 8 half-warps.
    if (cnt == 1) {
        const float vg = half_warp_sum(g_acc[0]) * gs_gate;
        const float vu = half_warp_sum(u_acc[0]) * gs_up;
        if (col_ok && lane16 == 0) {
            mid_f32[static_cast<int64_t>(s_pair_id[0]) * inter + col] = qwen::silu(vg) * vu;
        }
    } else {
        float my_g = 0.0f;
        float my_u = 0.0f;
        #pragma unroll
        for (int i = 0; i < kMaxGrp; ++i) {
            if (i < cnt) {
                const float vg = half_warp_sum(g_acc[i]);
                const float vu = half_warp_sum(u_acc[i]);
                if (lane16 == i) {
                    my_g = vg;
                    my_u = vu;
                }
            }
        }
        if (col_ok && lane16 < cnt) {
            mid_f32[static_cast<int64_t>(s_pair_id[lane16]) * inter + col] =
                qwen::silu(my_g * gs_gate) * (my_u * gs_up);
        }
    }

    qwen::moe_ptx::pdl_trigger();
}

// Expert-grouped small-batch routed NVFP4 MoE FC2 (4 <= tokens <= 32,
// num_experts <= 256, tokens * top_k <= 256).
// Reuses (grp_expert, grp_count, grp_pairs, d_num_groups) from small_group_plan.
// Grid: ((hidden + kWarps*2*kColsPerHalfWarp - 1) / (kWarps*2*kColsPerHalfWarp), total_pairs).
// Block: kWarps * 32 (4 warps = 8 half-warps; each half-warp covers inter=512 in 1 coalesced
// 256B pass per column, decoding each expert's w2 ONCE across all cnt <= kMaxGrp pairs in the group).
template <typename WeightView, int kWarps = 4, int kColsPerHalfWarp = 2, bool kEvictFirst = false, int kMaxGrp = kNvfp4SmallGrpMax>
__global__ void __launch_bounds__(kWarps * 32) moe_nvfp4_grouped_decode_fc2_kernel(
    const float* __restrict__ mid_f32,
    WeightView w_view,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_pairs,
    const int32_t* __restrict__ d_num_groups,
    float* __restrict__ out_f32,
    int32_t hidden,
    int32_t inter,
    int32_t top_k
) {
    constexpr int32_t kThreads = kWarps * 32;
    constexpr int32_t kChunk = 512;
    constexpr int32_t kSmemRowStride = nvfp4_pad72_elems(kChunk);
    static_assert(kMaxGrp <= 16, "moe_nvfp4_grouped_decode_fc2_kernel lane16 epilogue requires kMaxGrp <= 16");
    static_assert(
        static_cast<size_t>(kMaxGrp) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) +
            static_cast<size_t>(kMaxGrp) * (2u * sizeof(int32_t) + sizeof(float)) <= 49152,
        "moe_nvfp4_grouped_decode_fc2_kernel static SMEM exceeds 48 KiB");

    const int32_t g = static_cast<int32_t>(blockIdx.y);
    const int32_t num_groups = d_num_groups[0];
    if (g >= num_groups) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    __shared__ __align__(16) uint16_t s_mid[kMaxGrp][kSmemRowStride];
    __shared__ int32_t s_pair_id[kMaxGrp];
    __shared__ int32_t s_tok_id[kMaxGrp];
    __shared__ float s_rw_gs[kMaxGrp];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t hw_id = tid >> 4;
    const int32_t lane16 = tid & 15;

    // Overlap group metadata, topk_weights, and w2 global-scale fetches with FC1 tail via PDL.
    const int32_t expert = grp_expert[g];
    const int32_t cnt = grp_count[g];
    const uint8_t* w_exp = w_view.expert_fp4(expert);
    const uint8_t* sf_exp = w_view.expert_bs(expert);
    const float gs_exp = __ldg(w_view.expert_gs(expert));

    if (tid < kMaxGrp) {
        if (tid < cnt) {
            const int32_t p = grp_pairs[g * kMaxGrp + tid];
            s_pair_id[tid] = p;
            s_tok_id[tid] = p / top_k;
            s_rw_gs[tid] = __ldg(topk_weights + p) * gs_exp;
        } else {
            s_pair_id[tid] = 0;
            s_tok_id[tid] = 0;
            s_rw_gs[tid] = 0.0f;
        }
    }
    __syncthreads();
    qwen::moe_ptx::pdl_wait();

    constexpr int32_t kColsPerCta = kWarps * 2 * kColsPerHalfWarp;
    const int32_t col0 = static_cast<int32_t>(blockIdx.x) * kColsPerCta + hw_id * kColsPerHalfWarp;
    const int32_t k_blocks_16 = inter >> 4;
    const int32_t inter_bytes = inter >> 1;
    const uint64_t pol = kEvictFirst ? qwen::moe_ptx::l2_evict_first_policy() : 0ull;

    const uint8_t* w_rows[kColsPerHalfWarp];
    const uint8_t* bs_rows[kColsPerHalfWarp];
    float acc[kColsPerHalfWarp][kMaxGrp];
    #pragma unroll
    for (int c = 0; c < kColsPerHalfWarp; ++c) {
        const int32_t col = col0 + c;
        if (col < hidden) {
            w_rows[c] = w_exp + static_cast<int64_t>(col) * inter_bytes;
            bs_rows[c] = sf_exp + static_cast<int64_t>(col) * k_blocks_16;
        } else {
            w_rows[c] = nullptr;
            bs_rows[c] = nullptr;
        }
        #pragma unroll
        for (int i = 0; i < kMaxGrp; ++i) {
            acc[c][i] = 0.0f;
        }
    }

    const bool vec16 = ((inter & 31) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_exp) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sf_exp) & 1u) == 0u);
    const bool mid_vec4_base = ((reinterpret_cast<uintptr_t>(mid_f32) & 15u) == 0u) && ((inter & 3) == 0);

    for (int32_t k_base = 0; k_base < inter; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, inter - k_base);
        if (mid_vec4_base && ((k_rem & 3) == 0)) {
            const int32_t n4 = k_rem >> 2;
            const int32_t total_v = cnt * n4;
            if (n4 == 128) {
                const int32_t s_off = nvfp4_pad72_idx(tid << 2);
                for (int32_t i = 0; i < cnt; ++i) {
                    const float4* src4 = reinterpret_cast<const float4*>(
                        mid_f32 + static_cast<int64_t>(s_pair_id[i]) * inter + k_base);
                    *reinterpret_cast<uint2*>(s_mid[i] + s_off) =
                        f32x4_to_h2x2_div32(__ldg(src4 + tid));
                }
            } else {
                for (int32_t idx = tid; idx < total_v; idx += kThreads) {
                    const int32_t i = idx / n4;
                    const int32_t v = idx - i * n4;
                    const float4* src4 = reinterpret_cast<const float4*>(
                        mid_f32 + static_cast<int64_t>(s_pair_id[i]) * inter + k_base);
                    *reinterpret_cast<uint2*>(s_mid[i] + nvfp4_pad72_idx(v << 2)) =
                        f32x4_to_h2x2_div32(__ldg(src4 + v));
                }
            }
        } else {
            const int32_t total_e = cnt * k_rem;
            for (int32_t idx = tid; idx < total_e; idx += kThreads) {
                const int32_t i = idx / k_rem;
                const int32_t k_loc = idx - i * k_rem;
                const __half h = __float2half_rn(
                    __ldg(mid_f32 + static_cast<int64_t>(s_pair_id[i]) * inter + k_base + k_loc) * 0.03125f);
                uint16_t bits;
                std::memcpy(&bits, &h, 2);
                s_mid[i][nvfp4_pad72_idx(k_loc)] = bits;
            }
        }
        __syncthreads();

        if (col0 < hidden) {
            const int64_t w_kb_off = static_cast<int64_t>(k_base >> 1);
            const int64_t bs_kb_off = static_cast<int64_t>(k_base >> 4);
            if (vec16 && ((k_rem & 31) == 0)) {
                const int32_t k_rem_blocks32 = k_rem >> 5;
                for (int32_t kb2 = lane16; kb2 < k_rem_blocks32; kb2 += 16) {
                    uint4 w_v[kColsPerHalfWarp];
                    uint16_t sf2[kColsPerHalfWarp];
                    #pragma unroll
                    for (int c = 0; c < kColsPerHalfWarp; ++c) {
                        if (w_rows[c]) {
                            w_v[c] = ld_nvfp4_uint4_pol<kEvictFirst>(w_rows[c] + w_kb_off + (kb2 << 4), pol);
                            sf2[c] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[c] + bs_kb_off + (kb2 << 1)));
                        } else {
                            w_v[c] = make_uint4(0u, 0u, 0u, 0u);
                            sf2[c] = 0u;
                        }
                    }

                    float2 sf[kColsPerHalfWarp];
                    #pragma unroll
                    for (int c = 0; c < kColsPerHalfWarp; ++c) {
                        sf[c] = w_rows[c] ? e4m3x2_to_f32x2(sf2[c]) : make_float2(0.0f, 0.0f);
                    }

                    const int32_t smem_off0 = nvfp4_pad72_idx(kb2 << 5);
                    if (cnt == 1) {
                        uint32_t x_h2[8];
                        load_x16_h2_smem(s_mid[0] + smem_off0, x_h2);
                        #pragma unroll
                        for (int c = 0; c < kColsPerHalfWarp; ++c) {
                            if (w_rows[c]) nvfp4_dot16_hfma2_regs(w_v[c].x, w_v[c].y, sf[c].x * 32.0f, x_h2, acc[c][0]);
                        }
                        load_x16_h2_smem(s_mid[0] + smem_off0 + 16, x_h2);
                        #pragma unroll
                        for (int c = 0; c < kColsPerHalfWarp; ++c) {
                            if (w_rows[c]) nvfp4_dot16_hfma2_regs(w_v[c].z, w_v[c].w, sf[c].y * 32.0f, x_h2, acc[c][0]);
                        }
                    } else {
                        uint32_t w_h2[kColsPerHalfWarp][8];

                        #pragma unroll
                        for (int c = 0; c < kColsPerHalfWarp; ++c) {
                            if (w_rows[c]) nvfp4_decode16_to_h2(w_v[c].x, w_v[c].y, w_h2[c]);
                        }
                        #pragma unroll
                        for (int i = 0; i < kMaxGrp; ++i) {
                            if (i < cnt) {
                                uint32_t x_h2[8];
                                load_x16_h2_smem(s_mid[i] + smem_off0, x_h2);
                                #pragma unroll
                                for (int c = 0; c < kColsPerHalfWarp; ++c) {
                                    if (w_rows[c]) nvfp4_h2_dot16_regs(w_h2[c], sf[c].x * 32.0f, x_h2, acc[c][i]);
                                }
                            }
                        }

                        #pragma unroll
                        for (int c = 0; c < kColsPerHalfWarp; ++c) {
                            if (w_rows[c]) nvfp4_decode16_to_h2(w_v[c].z, w_v[c].w, w_h2[c]);
                        }
                        #pragma unroll
                        for (int i = 0; i < kMaxGrp; ++i) {
                            if (i < cnt) {
                                uint32_t x_h2[8];
                                load_x16_h2_smem(s_mid[i] + smem_off0 + 16, x_h2);
                                #pragma unroll
                                for (int c = 0; c < kColsPerHalfWarp; ++c) {
                                    if (w_rows[c]) nvfp4_h2_dot16_regs(w_h2[c], sf[c].y * 32.0f, x_h2, acc[c][i]);
                                }
                            }
                        }
                    }
                }
            } else {
                const int32_t k_rem_blocks16 = k_rem >> 4;
                for (int32_t kb = lane16; kb < k_rem_blocks16; kb += 16) {
                    uint32_t w_h2[kColsPerHalfWarp][8];
                    float sf[kColsPerHalfWarp];
                    #pragma unroll
                    for (int c = 0; c < kColsPerHalfWarp; ++c) {
                        if (w_rows[c]) {
                            const uint64_t w8 = ld_nvfp4_u64_pol<kEvictFirst>(w_rows[c] + w_kb_off + (kb << 3), pol);
                            sf[c] = e4m3_to_f32(__ldg(bs_rows[c] + bs_kb_off + kb)) * 32.0f;
                            nvfp4_decode16_to_h2(static_cast<uint32_t>(w8), static_cast<uint32_t>(w8 >> 32), w_h2[c]);
                        } else {
                            sf[c] = 0.0f;
                        }
                    }
                    const int32_t smem_off = nvfp4_pad72_idx(kb << 4);
                    #pragma unroll
                    for (int i = 0; i < kMaxGrp; ++i) {
                        if (i < cnt) {
                            uint32_t x_h2[8];
                            load_x16_h2_smem(s_mid[i] + smem_off, x_h2);
                            #pragma unroll
                            for (int c = 0; c < kColsPerHalfWarp; ++c) {
                                if (w_rows[c]) nvfp4_h2_dot16_regs(w_h2[c], sf[c], x_h2, acc[c][i]);
                            }
                        }
                    }
                }
            }
        }

        if ((k_base + kChunk) < inter) __syncthreads();
    }

    // Uniform half-warp reduction across all active lanes; each lane16 == i captures pair i's
    // final dot products so all cnt pairs issue atomicAdd in parallel.
    float my_val[kColsPerHalfWarp];
    #pragma unroll
    for (int c = 0; c < kColsPerHalfWarp; ++c) my_val[c] = 0.0f;

    if (cnt == 1) {
        #pragma unroll
        for (int c = 0; c < kColsPerHalfWarp; ++c) {
            const float v = half_warp_sum(acc[c][0]);
            if (lane16 == 0) my_val[c] = v;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kMaxGrp; ++i) {
            if (i < cnt) {
                #pragma unroll
                for (int c = 0; c < kColsPerHalfWarp; ++c) {
                    const float v = half_warp_sum(acc[c][i]);
                    if (lane16 == i) my_val[c] = v;
                }
            }
        }
    }

    if (lane16 < cnt) {
        const float sc = s_rw_gs[lane16];
        const int32_t tok = s_tok_id[lane16];
        float* dst_row = out_f32 + static_cast<int64_t>(tok) * hidden + col0;
        #pragma unroll
        for (int c = 0; c < kColsPerHalfWarp; ++c) {
            if (col0 + c < hidden) {
                atomicAdd(dst_row + c, my_val[c] * sc);
            }
        }
    }

    qwen::moe_ptx::pdl_trigger();
}

// Direct Split-N FC2 combine kernel for small-batch decode (tokens <= 8 && top_k <= 32).
// Grid: ((hidden + kWarps*kColsPerWarp - 1) / (kWarps*kColsPerWarp), tokens), Block: kWarps * 32 threads.
// Uses FP16x2 (mid/32) pad72 SMEM (half footprint, 0 bank conflicts, LDS.128), hoisted expert pointers,
// hoisted L2 evict-first policy, and SM120a cvt.rn.f16x2.e2m1x2 + __hfma2.
template <bool OutIsFp32, typename WeightView, int kWarps = 4, int kColsPerWarp = 2, bool kEvictFirst = true>
__global__ void __launch_bounds__(kWarps * 32) moe_nvfp4_decode_fc2_combine_kernel(
    const float* __restrict__ mid_f32,
    WeightView w_view,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    void* __restrict__ output,
    int32_t tokens,
    int32_t hidden,
    int32_t inter,
    int32_t num_experts,
    int32_t top_k
) {
    if constexpr (kColsPerWarp == 1) {
        qwen::moe_ptx::pdl_wait();
    }
    extern __shared__ uint8_t smem_raw[];

    constexpr int32_t kThreads = kWarps * 32;
    const int32_t exp_batch = min(top_k, kNvfp4DecodeFc2ExpBatch);
    auto* s_mid = reinterpret_cast<uint16_t*>(smem_raw);
    auto* s_exp = reinterpret_cast<int32_t*>(s_mid + exp_batch * kNvfp4DecodeFc2StrideH);
    auto* s_rw_gs = reinterpret_cast<float*>(s_exp + exp_batch);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t hw = lane >> 4;
    const int32_t lane16 = lane & 15;

    const int32_t tok = static_cast<int32_t>(blockIdx.y);
    if (tok >= tokens) {
        if constexpr (kColsPerWarp > 1) {
            qwen::moe_ptx::pdl_wait();
        }
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    const int32_t col0 = (static_cast<int32_t>(blockIdx.x) * kWarps + warp) * kColsPerWarp;
    const int32_t k_blocks_16 = inter >> 4;
    const int32_t inter_bytes = inter >> 1;
    const uint64_t pol = kEvictFirst ? qwen::moe_ptx::l2_evict_first_policy() : 0ull;
    const int32_t smem_off0_fast = nvfp4_pad72_idx(lane16 << 5);

    float sum[kColsPerWarp];
    #pragma unroll
    for (int c = 0; c < kColsPerWarp; ++c) sum[c] = 0.0f;

    for (int32_t exp_base = 0; exp_base < top_k; exp_base += exp_batch) {
        const int32_t e_cnt = min(exp_batch, top_k - exp_base);
        if (tid < e_cnt) {
            const int32_t slot = tok * top_k + exp_base + tid;
            const int32_t expert = topk_indices[slot];
            const float rw = topk_weights[slot];
            if (expert >= 0 && expert < num_experts && rw != 0.0f) {
                s_exp[tid] = expert;
                s_rw_gs[tid] = rw * __ldg(w_view.expert_gs(expert));
            } else {
                s_exp[tid] = -1;
                s_rw_gs[tid] = 0.0f;
            }
        }
        __syncthreads();
        if constexpr (kColsPerWarp > 1) {
            // Overlap independent topk_indices/topk_weights/w2_gs loads with FC1 tail.
            if (exp_base == 0) qwen::moe_ptx::pdl_wait();
        }

        for (int32_t k_base = 0; k_base < inter; k_base += kNvfp4DecodeFc2Chunk) {
            const int32_t k_rem = min(kNvfp4DecodeFc2Chunk, inter - k_base);
            const int32_t k_rem4 = k_rem >> 2;
            const int32_t k_rem_blocks16 = k_rem >> 4;
            const bool full_chunk = (k_rem == kNvfp4DecodeFc2Chunk);
            const bool mid_vec4 = ((k_rem & 3) == 0) && ((k_base & 3) == 0) && ((inter & 3) == 0);

            for (int32_t e_loc = 0; e_loc < e_cnt; ++e_loc) {
                if (s_exp[e_loc] < 0) continue;
                const int32_t slot = tok * top_k + exp_base + e_loc;
                const float* src = mid_f32 + static_cast<int64_t>(slot) * inter + k_base;
                uint16_t* dst = s_mid + e_loc * kNvfp4DecodeFc2StrideH;
                if (mid_vec4 && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
                    const float4* src4 = reinterpret_cast<const float4*>(src);
                    for (int32_t idx = tid; idx < k_rem4; idx += kThreads) {
                        const float4 v = __ldg(src4 + idx);
                        *reinterpret_cast<uint2*>(dst + nvfp4_pad72_idx(idx << 2)) = f32x4_to_h2x2_div32(v);
                    }
                } else {
                    for (int32_t j = tid; j < k_rem; j += kThreads) {
                        const __half h = __float2half_rn(__ldg(src + j) * 0.03125f);
                        uint16_t bits;
                        std::memcpy(&bits, &h, 2);
                        dst[nvfp4_pad72_idx(j)] = bits;
                    }
                }
            }
            __syncthreads();

            if (full_chunk && e_cnt <= 8 && ((k_rem_blocks16 & 1) == 0)) {
                if constexpr (kColsPerWarp == 1) {
                    const uint8_t* exp_w_base[4];
                    const uint8_t* exp_s_base[4];
                    float exp_rw_gs[4];
                    #pragma unroll
                    for (int idx = 0; idx < 4; ++idx) {
                        const int32_t e_loc = hw + (idx << 1);
                        const int32_t expert = (e_loc < e_cnt) ? s_exp[e_loc] : -1;
                        if (expert >= 0) {
                            exp_w_base[idx] = w_view.expert_fp4(expert) + (k_base >> 1);
                            exp_s_base[idx] = w_view.expert_bs(expert) + (k_base >> 4);
                            exp_rw_gs[idx] = s_rw_gs[e_loc];
                        } else {
                            exp_w_base[idx] = nullptr;
                            exp_s_base[idx] = nullptr;
                            exp_rw_gs[idx] = 0.0f;
                        }
                    }

                    #pragma unroll
                    for (int c = 0; c < kColsPerWarp; ++c) {
                        const int32_t col = col0 + c;
                        if (col >= hidden) continue;
                        const int64_t col_w_off = static_cast<int64_t>(col) * inter_bytes;
                        const int64_t col_s_off = static_cast<int64_t>(col) * k_blocks_16;
                        uint4 p16_arr[4];
                        uint16_t sf2_arr[4];
                        bool fast_ok[4] = {false, false, false, false};
                        bool any_fallback = false;
                        #pragma unroll
                        for (int idx = 0; idx < 4; ++idx) {
                            if (exp_w_base[idx]) {
                                const uint8_t* w_row = exp_w_base[idx] + col_w_off;
                                const uint8_t* s_row = exp_s_base[idx] + col_s_off;
                                if (((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) &&
                                    ((reinterpret_cast<uintptr_t>(s_row) & 1u) == 0u)) {
                                    p16_arr[idx] = ld_nvfp4_uint4_pol<kEvictFirst>(w_row + (lane16 << 4), pol);
                                    sf2_arr[idx] = __ldg(reinterpret_cast<const uint16_t*>(s_row + (lane16 << 1)));
                                    fast_ok[idx] = true;
                                } else {
                                    any_fallback = true;
                                }
                            }
                        }
                        #pragma unroll
                        for (int idx = 0; idx < 4; ++idx) {
                            if (fast_ok[idx]) {
                                const int32_t e_loc = hw + (idx << 1);
                                const uint16_t* sm = s_mid + e_loc * kNvfp4DecodeFc2StrideH;
                                const float2 sf = e4m3x2_to_f32x2(sf2_arr[idx]);
                                uint32_t x_h2[8];
                                float e_acc = 0.0f;
                                load_x16_h2_smem(sm + smem_off0_fast, x_h2);
                                nvfp4_dot16_hfma2_regs(p16_arr[idx].x, p16_arr[idx].y, sf.x * 32.0f, x_h2, e_acc);
                                load_x16_h2_smem(sm + smem_off0_fast + 16, x_h2);
                                nvfp4_dot16_hfma2_regs(p16_arr[idx].z, p16_arr[idx].w, sf.y * 32.0f, x_h2, e_acc);
                                sum[c] = fmaf(e_acc, exp_rw_gs[idx], sum[c]);
                            }
                        }
                        if (any_fallback) {
                            for (int idx = 0; idx < 4; ++idx) {
                                if (!exp_w_base[idx] || fast_ok[idx]) continue;
                                const int32_t e_loc = hw + (idx << 1);
                                const uint8_t* w_row = exp_w_base[idx] + col_w_off;
                                const uint8_t* s_row = exp_s_base[idx] + col_s_off;
                                const uint16_t* sm = s_mid + e_loc * kNvfp4DecodeFc2StrideH;
                                float e_acc = 0.0f;
                                for (int32_t kb = lane16; kb < k_rem_blocks16; kb += 16) {
                                    const uint64_t p8 = ld_nvfp4_u64_pol<kEvictFirst>(w_row + (kb << 3), pol);
                                    uint32_t x_h2[8];
                                    load_x16_h2_smem(sm + nvfp4_pad72_idx(kb << 4), x_h2);
                                    nvfp4_dot16_hfma2_regs(
                                        static_cast<uint32_t>(p8), static_cast<uint32_t>(p8 >> 32),
                                        e4m3_to_f32(__ldg(s_row + kb)) * 32.0f, x_h2, e_acc);
                                }
                                sum[c] = fmaf(e_acc, exp_rw_gs[idx], sum[c]);
                            }
                        }
                    }
                } else if (col0 < hidden) {
                    // Batched decode (kColsPerWarp >= 2): expert-outer, column-inner 2-stage
                    // software-pipelined loop. Loads kColsPerWarp contiguous weight rows per
                    // expert (L2::256B sequential), prefetches expert idx+1 during compute of idx,
                    // and loads s_mid[e_loc] ONCE from SMEM for all kColsPerWarp columns.
                    const bool stride_vec16 = ((inter_bytes & 15) == 0) && ((k_blocks_16 & 1) == 0);
                    const uint8_t* exp_w_base[4];
                    const uint8_t* exp_s_base[4];
                    float exp_rw_gs[4];
                    bool exp_fast[4];
                    bool any_fallback = false;
                    #pragma unroll
                    for (int idx = 0; idx < 4; ++idx) {
                        const int32_t e_loc = hw + (idx << 1);
                        const int32_t expert = (e_loc < e_cnt) ? s_exp[e_loc] : -1;
                        if (expert >= 0) {
                            const uint8_t* wb = w_view.expert_fp4(expert) + (k_base >> 1);
                            const uint8_t* sb = w_view.expert_bs(expert) + (k_base >> 4);
                            exp_w_base[idx] = wb;
                            exp_s_base[idx] = sb;
                            exp_rw_gs[idx] = s_rw_gs[e_loc];
                            const bool ok = stride_vec16 &&
                                ((reinterpret_cast<uintptr_t>(wb) & 15u) == 0u) &&
                                ((reinterpret_cast<uintptr_t>(sb) & 1u) == 0u);
                            exp_fast[idx] = ok;
                            if (!ok) any_fallback = true;
                        } else {
                            exp_w_base[idx] = nullptr;
                            exp_s_base[idx] = nullptr;
                            exp_rw_gs[idx] = 0.0f;
                            exp_fast[idx] = false;
                        }
                    }

                    const int64_t base_w_off = static_cast<int64_t>(col0) * inter_bytes + (lane16 << 4);
                    const int64_t base_s_off = static_cast<int64_t>(col0) * k_blocks_16 + (lane16 << 1);

                    uint4 p16_cur[kColsPerWarp];
                    uint16_t sf2_cur[kColsPerWarp];
                    if (exp_fast[0]) {
                        const uint8_t* w_base = exp_w_base[0] + base_w_off;
                        const uint8_t* s_base = exp_s_base[0] + base_s_off;
                        #pragma unroll
                        for (int c = 0; c < kColsPerWarp; ++c) {
                            if (col0 + c < hidden) {
                                p16_cur[c] = ld_nvfp4_uint4_pol<kEvictFirst>(
                                    w_base + static_cast<int64_t>(c) * inter_bytes, pol);
                                sf2_cur[c] = __ldg(reinterpret_cast<const uint16_t*>(
                                    s_base + static_cast<int64_t>(c) * k_blocks_16));
                            } else {
                                p16_cur[c] = make_uint4(0u, 0u, 0u, 0u);
                                sf2_cur[c] = 0u;
                            }
                        }
                    }

                    #pragma unroll
                    for (int idx = 0; idx < 4; ++idx) {
                        uint4 p16_nxt[kColsPerWarp];
                        uint16_t sf2_nxt[kColsPerWarp];
                        const int next_idx = (idx < 3) ? (idx + 1) : 3;
                        if (idx < 3 && exp_fast[next_idx]) {
                            const uint8_t* w_base = exp_w_base[next_idx] + base_w_off;
                            const uint8_t* s_base = exp_s_base[next_idx] + base_s_off;
                            #pragma unroll
                            for (int c = 0; c < kColsPerWarp; ++c) {
                                if (col0 + c < hidden) {
                                    p16_nxt[c] = ld_nvfp4_uint4_pol<kEvictFirst>(
                                        w_base + static_cast<int64_t>(c) * inter_bytes, pol);
                                    sf2_nxt[c] = __ldg(reinterpret_cast<const uint16_t*>(
                                        s_base + static_cast<int64_t>(c) * k_blocks_16));
                                } else {
                                    p16_nxt[c] = make_uint4(0u, 0u, 0u, 0u);
                                    sf2_nxt[c] = 0u;
                                }
                            }
                        }

                        if (exp_fast[idx]) {
                            const int32_t e_loc = hw + (idx << 1);
                            const uint16_t* sm = s_mid + e_loc * kNvfp4DecodeFc2StrideH;
                            const float scale_rw32 = exp_rw_gs[idx] * 32.0f;
                            float2 sf[kColsPerWarp];
                            #pragma unroll
                            for (int c = 0; c < kColsPerWarp; ++c) {
                                sf[c] = e4m3x2_to_f32x2(sf2_cur[c]);
                            }

                            uint32_t x_h2[8];
                            load_x16_h2_smem(sm + smem_off0_fast, x_h2);
                            #pragma unroll
                            for (int c = 0; c < kColsPerWarp; ++c) {
                                if (col0 + c < hidden) {
                                    nvfp4_dot16_hfma2_regs(
                                        p16_cur[c].x, p16_cur[c].y, sf[c].x * scale_rw32, x_h2, sum[c]);
                                }
                            }

                            load_x16_h2_smem(sm + smem_off0_fast + 16, x_h2);
                            #pragma unroll
                            for (int c = 0; c < kColsPerWarp; ++c) {
                                if (col0 + c < hidden) {
                                    nvfp4_dot16_hfma2_regs(
                                        p16_cur[c].z, p16_cur[c].w, sf[c].y * scale_rw32, x_h2, sum[c]);
                                }
                            }
                        }

                        if (idx < 3) {
                            #pragma unroll
                            for (int c = 0; c < kColsPerWarp; ++c) {
                                p16_cur[c] = p16_nxt[c];
                                sf2_cur[c] = sf2_nxt[c];
                            }
                        }
                    }

                    if (any_fallback) {
                        for (int idx = 0; idx < 4; ++idx) {
                            if (!exp_w_base[idx] || exp_fast[idx]) continue;
                            const int32_t e_loc = hw + (idx << 1);
                            const uint16_t* sm = s_mid + e_loc * kNvfp4DecodeFc2StrideH;
                            #pragma unroll
                            for (int c = 0; c < kColsPerWarp; ++c) {
                                const int32_t col = col0 + c;
                                if (col >= hidden) continue;
                                const uint8_t* w_row = exp_w_base[idx] + static_cast<int64_t>(col) * inter_bytes;
                                const uint8_t* s_row = exp_s_base[idx] + static_cast<int64_t>(col) * k_blocks_16;
                                float e_acc = 0.0f;
                                for (int32_t kb = lane16; kb < k_rem_blocks16; kb += 16) {
                                    const uint64_t p8 = ld_nvfp4_u64_pol<kEvictFirst>(w_row + (kb << 3), pol);
                                    uint32_t x_h2[8];
                                    load_x16_h2_smem(sm + nvfp4_pad72_idx(kb << 4), x_h2);
                                    nvfp4_dot16_hfma2_regs(
                                        static_cast<uint32_t>(p8), static_cast<uint32_t>(p8 >> 32),
                                        e4m3_to_f32(__ldg(s_row + kb)) * 32.0f, x_h2, e_acc);
                                }
                                sum[c] = fmaf(e_acc, exp_rw_gs[idx], sum[c]);
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int c = 0; c < kColsPerWarp; ++c) {
                    const int32_t col = col0 + c;
                    if (col >= hidden) continue;
                    for (int32_t e_loc = hw; e_loc < e_cnt; e_loc += 2) {
                        const int32_t expert = s_exp[e_loc];
                        if (expert < 0) continue;
                        const uint8_t* w_row = w_view.expert_fp4(expert) + static_cast<int64_t>(col) * inter_bytes + (k_base >> 1);
                        const uint8_t* s_row = w_view.expert_bs(expert) + static_cast<int64_t>(col) * k_blocks_16 + (k_base >> 4);
                        const uint16_t* sm = s_mid + e_loc * kNvfp4DecodeFc2StrideH;
                        const float scale_rw = s_rw_gs[e_loc];

                        float e_acc = 0.0f;
                        const bool vec16 = ((k_rem_blocks16 & 1) == 0) &&
                            ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(s_row) & 1u) == 0u);
                        if (full_chunk && vec16) {
                            const uint4 p16 = ld_nvfp4_uint4_pol<kEvictFirst>(w_row + (lane16 << 4), pol);
                            const uint16_t sf2 = __ldg(reinterpret_cast<const uint16_t*>(s_row + (lane16 << 1)));
                            const float2 sf = e4m3x2_to_f32x2(sf2);
                            uint32_t x_h2[8];
                            load_x16_h2_smem(sm + smem_off0_fast, x_h2);
                            nvfp4_dot16_hfma2_regs(p16.x, p16.y, sf.x * 32.0f, x_h2, e_acc);
                            load_x16_h2_smem(sm + smem_off0_fast + 16, x_h2);
                            nvfp4_dot16_hfma2_regs(p16.z, p16.w, sf.y * 32.0f, x_h2, e_acc);
                        } else if (vec16) {
                            const int32_t k_rem_blocks32 = k_rem_blocks16 >> 1;
                            for (int32_t kb2 = lane16; kb2 < k_rem_blocks32; kb2 += 16) {
                                const uint4 p16 = ld_nvfp4_uint4_pol<kEvictFirst>(w_row + (kb2 << 4), pol);
                                const uint16_t sf2 = __ldg(reinterpret_cast<const uint16_t*>(s_row + (kb2 << 1)));
                                const float2 sf = e4m3x2_to_f32x2(sf2);
                                const int32_t s_off0 = nvfp4_pad72_idx(kb2 << 5);
                                uint32_t x_h2[8];
                                load_x16_h2_smem(sm + s_off0, x_h2);
                                nvfp4_dot16_hfma2_regs(p16.x, p16.y, sf.x * 32.0f, x_h2, e_acc);
                                load_x16_h2_smem(sm + s_off0 + 16, x_h2);
                                nvfp4_dot16_hfma2_regs(p16.z, p16.w, sf.y * 32.0f, x_h2, e_acc);
                            }
                        } else {
                            for (int32_t kb = lane16; kb < k_rem_blocks16; kb += 16) {
                                const uint64_t p8 = ld_nvfp4_u64_pol<kEvictFirst>(w_row + (kb << 3), pol);
                                uint32_t x_h2[8];
                                load_x16_h2_smem(sm + nvfp4_pad72_idx(kb << 4), x_h2);
                                nvfp4_dot16_hfma2_regs(
                                    static_cast<uint32_t>(p8), static_cast<uint32_t>(p8 >> 32),
                                    e4m3_to_f32(__ldg(s_row + kb)) * 32.0f, x_h2, e_acc);
                            }
                        }
                        sum[c] = fmaf(e_acc, scale_rw, sum[c]);
                    }
                }
            }

            if ((k_base + kNvfp4DecodeFc2Chunk) < inter || (exp_base + exp_batch) < top_k) {
                __syncthreads();
            }
        }
    }

    float out_v[kColsPerWarp];
    #pragma unroll
    for (int c = 0; c < kColsPerWarp; ++c) {
        out_v[c] = (col0 + c < hidden) ? qwen::moe_ptx::warp_sum(sum[c]) : 0.0f;
    }
    if (lane == 0 && col0 < hidden) {
        const int64_t off = static_cast<int64_t>(tok) * hidden + col0;
        if constexpr (kColsPerWarp == 2) {
            if constexpr (OutIsFp32) {
                if (col0 + 1 < hidden && ((reinterpret_cast<uintptr_t>(static_cast<float*>(output) + off) & 7u) == 0u)) {
                    *reinterpret_cast<float2*>(static_cast<float*>(output) + off) = make_float2(out_v[0], out_v[1]);
                } else {
                    static_cast<float*>(output)[off] = out_v[0];
                    if (col0 + 1 < hidden) static_cast<float*>(output)[off + 1] = out_v[1];
                }
            } else {
                const uint16_t b0 = qwen::f32_to_bf16(out_v[0]);
                if (col0 + 1 < hidden) {
                    const uint16_t b1 = qwen::f32_to_bf16(out_v[1]);
                    if ((reinterpret_cast<uintptr_t>(static_cast<uint16_t*>(output) + off) & 3u) == 0u) {
                        *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(output) + off) =
                            static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                    } else {
                        static_cast<uint16_t*>(output)[off] = b0;
                        static_cast<uint16_t*>(output)[off + 1] = b1;
                    }
                } else {
                    static_cast<uint16_t*>(output)[off] = b0;
                }
            }
        } else if constexpr (kColsPerWarp == 4) {
            if constexpr (OutIsFp32) {
                float* dst = static_cast<float*>(output) + off;
                if (col0 + 4 <= hidden && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    *reinterpret_cast<float4*>(dst) = make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (col0 + c < hidden) dst[c] = out_v[c];
                    }
                }
            } else {
                uint16_t* dst = static_cast<uint16_t*>(output) + off;
                if (col0 + 4 <= hidden && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                    const uint32_t b0 = static_cast<uint32_t>(qwen::f32_to_bf16(out_v[0]));
                    const uint32_t b1 = static_cast<uint32_t>(qwen::f32_to_bf16(out_v[1]));
                    const uint32_t b2 = static_cast<uint32_t>(qwen::f32_to_bf16(out_v[2]));
                    const uint32_t b3 = static_cast<uint32_t>(qwen::f32_to_bf16(out_v[3]));
                    *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (col0 + c < hidden) dst[c] = qwen::f32_to_bf16(out_v[c]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < kColsPerWarp; ++c) {
                if (col0 + c < hidden) {
                    if constexpr (OutIsFp32) static_cast<float*>(output)[off + c] = out_v[c];
                    else static_cast<uint16_t*>(output)[off + c] = qwen::f32_to_bf16(out_v[c]);
                }
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// 2-Stage Route-Tiled NVFP4 FC1 for tokens > 8 (c=16..64 decode and prefill).
// Loads NVFP4 weights once per expert M-tile (<= 16 tokens) for high HBM reuse.
// Grid: 1D persistent grid up to persistent_ctas; Block: 256 threads (8 warps, 1 row/warp).
template <bool ActIsFp32, typename WeightView>
__global__ void __launch_bounds__(256) moe_nvfp4_2stage_fc1_kernel(
    const void* __restrict__ x_ptr,
    WeightView w_view,
    const int32_t* __restrict__ grouped_tok,
    const qwen::moe::QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    float* __restrict__ mid_grouped,
    int32_t hidden,
    int32_t inter
) {
    qwen::moe_ptx::pdl_wait();
    __shared__ float s_x[kNvfp4MTile * kNvfp4XStride];
    __shared__ int32_t s_tok[kNvfp4MTile];

    const int32_t num_tiles = *d_num_tiles;
    const int32_t n_tiles = (inter + 7) >> 3;
    const int32_t total_work = num_tiles * n_tiles;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t k_blocks_16 = hidden >> 4;
    const int32_t hidden_bytes = hidden >> 1;
    const int32_t chunk_elems = 512; // 32 NVFP4 blocks of 16 -> 100% warp lane utilization

    for (int32_t work = static_cast<int32_t>(blockIdx.x); work < total_work;
         work += static_cast<int32_t>(gridDim.x)) {
        const int32_t m_tile_idx = work / n_tiles;
        const int32_t n_tile_idx = work - m_tile_idx * n_tiles;
        const qwen::moe::QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t col = n_tile_idx * 8 + warp;
        const bool has_col = col < inter;
        const int32_t m_cnt = min(tile.m_count, kNvfp4MTile);
        if (tid < m_cnt) s_tok[tid] = grouped_tok[tile.m_start + tid];
        __syncthreads();

        float g_acc[kNvfp4MTile] = {};
        float u_acc[kNvfp4MTile] = {};
        const uint8_t* w_exp = w_view.expert_fp4(tile.expert);
        const uint8_t* sf_exp = w_view.expert_bs(tile.expert);
        const float* gs_exp = w_view.expert_gs(tile.expert);
        const float gs_gate = __ldg(gs_exp);
        const float gs_up = __ldg(gs_exp + 1);

        const uint8_t* gw_row = has_col ? (w_exp + static_cast<int64_t>(col) * hidden_bytes) : nullptr;
        const uint8_t* gs_row = has_col ? (sf_exp + static_cast<int64_t>(col) * k_blocks_16) : nullptr;
        const uint8_t* uw_row = has_col ? (w_exp + static_cast<int64_t>(inter + col) * hidden_bytes) : nullptr;
        const uint8_t* us_row = has_col ? (sf_exp + static_cast<int64_t>(inter + col) * k_blocks_16) : nullptr;

        for (int32_t k_base = 0; k_base < hidden; k_base += chunk_elems) {
            const int32_t k_rem = min(chunk_elems, hidden - k_base);
            for (int32_t m = 0; m < m_cnt; ++m) {
                const int64_t off = static_cast<int64_t>(s_tok[m]) * hidden + k_base;
                float* xm = s_x + m * kNvfp4XStride;
                for (int32_t j = tid; j < k_rem; j += 256) {
                    const float val = ActIsFp32
                        ? __ldg(static_cast<const float*>(x_ptr) + off + j)
                        : qwen::bf16_to_f32(__ldg(static_cast<const uint16_t*>(x_ptr) + off + j));
                    xm[(j >> 4) * 17 + (j & 15)] = val;
                }
            }
            __syncthreads();

            if (has_col) {
                const int32_t kb = (k_base >> 4) + lane;
                if ((kb << 4) < hidden) {
                    const uint64_t gp8 = qwen::ld_global_evict_first_u64(gw_row + (kb << 3));
                    const uint64_t up8 = qwen::ld_global_evict_first_u64(uw_row + (kb << 3));
                    const float gsf = e4m3_to_f32(__ldg(gs_row + kb));
                    const float usf = e4m3_to_f32(__ldg(us_row + kb));
                    float gw_lo[8], gw_hi[8], uw_lo[8], uw_hi[8];
                    e2m1_x8_to_f32x8(static_cast<uint32_t>(gp8), gw_lo);
                    e2m1_x8_to_f32x8(static_cast<uint32_t>(gp8 >> 32), gw_hi);
                    e2m1_x8_to_f32x8(static_cast<uint32_t>(up8), uw_lo);
                    e2m1_x8_to_f32x8(static_cast<uint32_t>(up8 >> 32), uw_hi);
                    const int32_t x_off = lane * 17;
                    for (int32_t m = 0; m < m_cnt; ++m) {
                        const float* xp = s_x + m * kNvfp4XStride + x_off;
                        float dg = 0.0f, du = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float xv0 = xp[j];
                            const float xv1 = xp[8 + j];
                            dg = fmaf(gw_lo[j], xv0, dg);
                            dg = fmaf(gw_hi[j], xv1, dg);
                            du = fmaf(uw_lo[j], xv0, du);
                            du = fmaf(uw_hi[j], xv1, du);
                        }
                        g_acc[m] = fmaf(dg, gsf, g_acc[m]);
                        u_acc[m] = fmaf(du, usf, u_acc[m]);
                    }
                }
            }
            __syncthreads();
        }

        if (has_col) {
            for (int32_t m = 0; m < m_cnt; ++m) {
                const float vg = qwen::moe_ptx::warp_sum(g_acc[m]) * gs_gate;
                const float vu = qwen::moe_ptx::warp_sum(u_acc[m]) * gs_up;
                if (lane == 0) {
                    mid_grouped[static_cast<int64_t>(tile.m_start + m) * inter + col] = qwen::silu(vg) * vu;
                }
            }
        }
        __syncthreads();
    }
    qwen::moe_ptx::pdl_trigger();
}

// 2-Stage Route-Tiled NVFP4 FC2 for tokens > 8 (c=16..64 decode and prefill).
template <typename WeightView>
__global__ void __launch_bounds__(256) moe_nvfp4_2stage_fc2_kernel(
    const float* __restrict__ mid_grouped,
    const float* __restrict__ grouped_rw,
    const qwen::moe::QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    WeightView w_view,
    const int32_t* __restrict__ grouped_tok,
    float* __restrict__ out_f32,
    int32_t hidden,
    int32_t inter
) {
    qwen::moe_ptx::pdl_wait();
    __shared__ float s_x[kNvfp4MTile * kNvfp4XStride];
    __shared__ int32_t s_tok[kNvfp4MTile];
    __shared__ float s_rw[kNvfp4MTile];

    const int32_t num_tiles = *d_num_tiles;
    const int32_t n_tiles = (hidden + 7) >> 3;
    const int32_t total_work = num_tiles * n_tiles;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t k_blocks_16 = inter >> 4;
    const int32_t inter_bytes = inter >> 1;
    const int32_t chunk_elems = 512;

    for (int32_t work = static_cast<int32_t>(blockIdx.x); work < total_work;
         work += static_cast<int32_t>(gridDim.x)) {
        const int32_t m_tile_idx = work / n_tiles;
        const int32_t n_tile_idx = work - m_tile_idx * n_tiles;
        const qwen::moe::QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t col = n_tile_idx * 8 + warp;
        const bool has_col = col < hidden;
        const int32_t m_cnt = min(tile.m_count, kNvfp4MTile);
        if (tid < m_cnt) {
            s_tok[tid] = grouped_tok[tile.m_start + tid];
            s_rw[tid] = grouped_rw[tile.m_start + tid];
        }
        __syncthreads();

        float acc[kNvfp4MTile] = {};
        const uint8_t* w_exp = w_view.expert_fp4(tile.expert);
        const uint8_t* sf_exp = w_view.expert_bs(tile.expert);
        const float gs = __ldg(w_view.expert_gs(tile.expert));
        const uint8_t* w_row = has_col ? (w_exp + static_cast<int64_t>(col) * inter_bytes) : nullptr;
        const uint8_t* s_row = has_col ? (sf_exp + static_cast<int64_t>(col) * k_blocks_16) : nullptr;

        for (int32_t k_base = 0; k_base < inter; k_base += chunk_elems) {
            const int32_t k_rem = min(chunk_elems, inter - k_base);
            for (int32_t m = 0; m < m_cnt; ++m) {
                const int64_t off = static_cast<int64_t>(tile.m_start + m) * inter + k_base;
                float* xm = s_x + m * kNvfp4XStride;
                for (int32_t j = tid; j < k_rem; j += 256) {
                    xm[(j >> 4) * 17 + (j & 15)] = __ldg(mid_grouped + off + j);
                }
            }
            __syncthreads();

            if (has_col) {
                const int32_t kb = (k_base >> 4) + lane;
                if ((kb << 4) < inter) {
                    const uint64_t p8 = qwen::ld_global_evict_first_u64(w_row + (kb << 3));
                    const float sf = e4m3_to_f32(__ldg(s_row + kb));
                    float w_lo[8], w_hi[8];
                    e2m1_x8_to_f32x8(static_cast<uint32_t>(p8), w_lo);
                    e2m1_x8_to_f32x8(static_cast<uint32_t>(p8 >> 32), w_hi);
                    const int32_t x_off = lane * 17;
                    for (int32_t m = 0; m < m_cnt; ++m) {
                        const float* xp = s_x + m * kNvfp4XStride + x_off;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dot = fmaf(w_lo[j], xp[j], dot);
                            dot = fmaf(w_hi[j], xp[8 + j], dot);
                        }
                        acc[m] = fmaf(dot, sf, acc[m]);
                    }
                }
            }
            __syncthreads();
        }

        if (has_col) {
            for (int32_t m = 0; m < m_cnt; ++m) {
                const float v = qwen::moe_ptx::warp_sum(acc[m]) * gs * s_rw[m];
                if (lane == 0) {
                    atomicAdd(out_f32 + static_cast<int64_t>(s_tok[m]) * hidden + col, v);
                }
            }
        }
        __syncthreads();
    }
    qwen::moe_ptx::pdl_trigger();
}


// ---------------------------------------------------------------------------
// Coalesced-Weight Adaptive-M Tensor-Core NVFP4 MoE Prefill (tokens > 96, SM >= 8.0)
// - Loads 256 E2M1 weights/row (128 contiguous bytes = 1 full PCIe/L2 cache line)
//   via 8 consecutive threads/row into compressed FP4 SMEM (9 KiB/matrix).
// - Adaptive M-tile (32 / 64 / 128) keeps cold/hot weight reuse to 1 pass at T>=1536.
// - 2-stage cp.async BF16 A staging + register weight prefetch overlapped with
//   16 K=16 Tensor Core MMA steps (unpacking only 4 nibbles/thread per MMA step).
// ---------------------------------------------------------------------------

constexpr int32_t kBf16TcBN = 64;
constexpr int32_t kBf16TcBKA = 32;
constexpr int32_t kBf16TcAStride = 40;      // 32 + 8 BF16 padding (80 B/row, 0 ldmatrix bank conflicts)
constexpr int32_t kBf16TcBKW = 256;         // 128 bytes/row per weight chunk
constexpr int32_t kBf16TcWStrideB = 144;    // 128 + 16 B padding (0 bank conflicts)

template <int kBM, bool kIsFc1>
constexpr size_t moe_nvfp4_bf16tc_smem_bytes() {
    constexpr size_t a_bytes = 2 * static_cast<size_t>(kBM) * kBf16TcAStride * sizeof(uint16_t);
    constexpr size_t w0_bytes = static_cast<size_t>(kBf16TcBN) * kBf16TcWStrideB;
    constexpr size_t sf0_bytes = static_cast<size_t>(kBf16TcBN) * 16;
    constexpr size_t w1_bytes = kIsFc1 ? w0_bytes : 0;
    constexpr size_t sf1_bytes = kIsFc1 ? sf0_bytes : 0;
    constexpr size_t meta_bytes = static_cast<size_t>(kBM) * (sizeof(int32_t) + (kIsFc1 ? 0 : sizeof(float)));
    return a_bytes + w0_bytes + sf0_bytes + w1_bytes + sf1_bytes + meta_bytes;
}

template <bool kIsFc1>
__device__ __forceinline__ void bf16tc_prefetch_w256(
    const uint8_t* __restrict__ w_exp,
    const uint8_t* __restrict__ sf_exp,
    int32_t n0,
    int32_t N,
    int32_t k0_w,
    int32_t K,
    bool w_vec16,
    bool sf_vec16,
    uint4 (&pf_w0)[2],
    uint4 (&pf_w1)[2],
    uint4& pf_sf
) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t k_bytes = K >> 1;
    const int32_t k_blocks_16 = K >> 4;
    const int32_t k_byte_base = k0_w >> 1;
    const int32_t kb0 = k0_w >> 4;

    auto ld_w16 = [&](const uint8_t* row_ptr, int32_t k_byte_pos) -> uint4 {
        if (w_vec16 && (k_byte_pos + 16 <= k_bytes)) {
            return qwen::ld_global_evict_first_uint4(row_ptr + k_byte_pos);
        }
        uint8_t tmp[16] = {};
        const int32_t rem = min(16, k_bytes - k_byte_pos);
        for (int32_t j = 0; j < rem; ++j) tmp[j] = __ldg(row_ptr + k_byte_pos + j);
        uint4 out;
        std::memcpy(&out, tmp, 16);
        return out;
    };

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int32_t idx = tid + p * 256;
        const int32_t r = idx >> 3;           // 0..63
        const int32_t c16 = (idx & 7) << 4;   // 0, 16, ..., 112
        const int32_t col = n0 + r;
        const int32_t k_byte_pos = k_byte_base + c16;
        if (col < N && k_byte_pos < k_bytes) {
            pf_w0[p] = ld_w16(w_exp + static_cast<int64_t>(col) * k_bytes, k_byte_pos);
            if constexpr (kIsFc1) {
                pf_w1[p] = ld_w16(w_exp + static_cast<int64_t>(N + col) * k_bytes, k_byte_pos);
            }
        } else {
            pf_w0[p] = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (kIsFc1) pf_w1[p] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    pf_sf = make_uint4(0u, 0u, 0u, 0u);
    auto ld_sf16 = [&](const uint8_t* row_ptr) -> uint4 {
        if (sf_vec16 && (kb0 + 16 <= k_blocks_16)) {
            return __ldg(reinterpret_cast<const uint4*>(row_ptr + kb0));
        }
        uint8_t tmp[16] = {};
        const int32_t rem = min(16, k_blocks_16 - kb0);
        for (int32_t j = 0; j < rem; ++j) tmp[j] = __ldg(row_ptr + kb0 + j);
        uint4 out;
        std::memcpy(&out, tmp, 16);
        return out;
    };
    if (tid < 64) {
        const int32_t col = n0 + tid;
        if (col < N && kb0 < k_blocks_16) {
            pf_sf = ld_sf16(sf_exp + static_cast<int64_t>(col) * k_blocks_16);
        }
    } else if constexpr (kIsFc1) {
        if (tid < 128) {
            const int32_t col = n0 + (tid - 64);
            if (col < N && kb0 < k_blocks_16) {
                pf_sf = ld_sf16(sf_exp + static_cast<int64_t>(N + col) * k_blocks_16);
            }
        }
    }
}

template <bool kIsFc1>
__device__ __forceinline__ void bf16tc_store_w256(
    const uint4 (&pf_w0)[2],
    const uint4 (&pf_w1)[2],
    const uint4& pf_sf,
    uint8_t* __restrict__ sW0,
    uint8_t* __restrict__ sSF0,
    uint8_t* __restrict__ sW1,
    uint8_t* __restrict__ sSF1
) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int32_t idx = tid + p * 256;
        const int32_t r = idx >> 3;
        const int32_t c16 = (idx & 7) << 4;
        const int32_t off = r * kBf16TcWStrideB + c16;
        *reinterpret_cast<uint4*>(sW0 + off) = pf_w0[p];
        if constexpr (kIsFc1) {
            *reinterpret_cast<uint4*>(sW1 + off) = pf_w1[p];
        }
    }
    if (tid < 64) {
        *reinterpret_cast<uint4*>(sSF0 + tid * 16) = pf_sf;
    } else if constexpr (kIsFc1) {
        if (tid < 128) {
            *reinterpret_cast<uint4*>(sSF1 + (tid - 64) * 16) = pf_sf;
        }
    }
}

template <int kBM, bool kIsFc1, bool ActIsFp32, typename WeightView>
__global__ void __launch_bounds__(256, 2) moe_nvfp4_bf16tc_gemm_kernel(
    const void* __restrict__ a_ptr,
    WeightView w_view,
    const float* __restrict__ grouped_rw,
    const int32_t* __restrict__ grouped_tok,
    const qwen::moe::QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_ptr,
    int32_t N,
    int32_t K
) {
    static_assert(kBM == 32 || kBM == 64 || kBM == 128, "kBM must be 32, 64, or 128");
    static_assert(moe_nvfp4_bf16tc_smem_bytes<kBM, kIsFc1>() <= 49152, "SMEM fits static 48 KiB limit");

    qwen::moe_ptx::pdl_wait();

    constexpr int32_t kWarpMAtoms = (kBM == 32) ? 1 : 2;
    constexpr int32_t kWarpsM = kBM / (16 * kWarpMAtoms); // 32->2, 64->2, 128->4
    constexpr int32_t kWarpsN = 8 / kWarpsM;               // 32->4, 64->4, 128->2
    constexpr int32_t kWarpCols = kBf16TcBN / kWarpsN;     // 16 or 32
    constexpr int32_t kWarpNAtoms = kWarpCols / 8;         // 2 or 4

    __shared__ __align__(16) uint8_t smem_raw[moe_nvfp4_bf16tc_smem_bytes<kBM, kIsFc1>()];
    constexpr size_t kStageABytes = static_cast<size_t>(kBM) * kBf16TcAStride * sizeof(uint16_t);
    constexpr size_t kWBytes = static_cast<size_t>(kBf16TcBN) * kBf16TcWStrideB;
    constexpr size_t kSFBytes = static_cast<size_t>(kBf16TcBN) * 16;

    uint16_t* sA[2] = {
        reinterpret_cast<uint16_t*>(smem_raw),
        reinterpret_cast<uint16_t*>(smem_raw + kStageABytes)
    };
    uint8_t* sW0 = smem_raw + 2 * kStageABytes;
    uint8_t* sSF0 = sW0 + kWBytes;
    uint8_t* sW1 = kIsFc1 ? (sSF0 + kSFBytes) : nullptr;
    uint8_t* sSF1 = kIsFc1 ? (sW1 + kWBytes) : nullptr;
    uint8_t* meta_base = kIsFc1 ? (sSF1 + kSFBytes) : (sSF0 + kSFBytes);
    int32_t* s_tok = reinterpret_cast<int32_t*>(meta_base);
    float* s_rw = kIsFc1 ? nullptr : reinterpret_cast<float*>(meta_base + static_cast<size_t>(kBM) * sizeof(int32_t));

    const int32_t num_tiles = *d_num_tiles;
    const int32_t n_tiles = (N + kBf16TcBN - 1) / kBf16TcBN;
    const int32_t total_work = num_tiles * n_tiles;
    if (total_work <= 0) { qwen::moe_ptx::pdl_trigger(); return; }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t wm = warp / kWarpsN;
    const int32_t wn = warp - wm * kWarpsN;
    const int32_t m_warp = wm * (16 * kWarpMAtoms);
    const int32_t n_warp = wn * kWarpCols;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t k_blocks_16 = K >> 4;
    const int32_t k_bytes = K >> 1;
    const bool x_aligned16 = !ActIsFp32 && ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0u) && ((K & 7) == 0);

    for (int32_t work = static_cast<int32_t>(blockIdx.x); work < total_work;
         work += static_cast<int32_t>(gridDim.x)) {
        constexpr int32_t kSwizzleM = 4;
        const int32_t mg = work / (kSwizzleM * n_tiles);
        const int32_t rem = work - mg * (kSwizzleM * n_tiles);
        const int32_t m_group_len = min(kSwizzleM, num_tiles - mg * kSwizzleM);
        const int32_t n_tile_idx = rem / m_group_len;
        const int32_t m_tile_idx = mg * kSwizzleM + (rem - n_tile_idx * m_group_len);

        const qwen::moe::QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t m_cnt = min(tile.m_count, kBM);
        const int32_t n0 = n_tile_idx * kBf16TcBN;

        if (tid < m_cnt) {
            s_tok[tid] = grouped_tok[tile.m_start + tid];
            if constexpr (!kIsFc1) s_rw[tid] = grouped_rw[tile.m_start + tid];
        }
        __syncthreads();

        const uint8_t* w_exp = w_view.expert_fp4(tile.expert);
        const uint8_t* sf_exp = w_view.expert_bs(tile.expert);
        const float* gs_exp = w_view.expert_gs(tile.expert);
        const float gs0 = __ldg(gs_exp);
        const float gs1 = kIsFc1 ? __ldg(gs_exp + 1) : 0.0f;

        const bool w_vec16 = ((k_bytes & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_exp) & 15u) == 0u);
        const bool sf_vec16 = ((k_blocks_16 & 15) == 0) && ((reinterpret_cast<uintptr_t>(sf_exp) & 15u) == 0u);

        auto issue_a = [&](uint16_t* sA_dst, int32_t k0_a) {
            constexpr int32_t kAChunks = kBM * 4; // kBM x 32 BF16 = kBM * 4 chunks of 8 BF16 (16B)
            for (int32_t idx = tid; idx < kAChunks; idx += 256) {
                const int32_t ar = idx >> 2;
                const int32_t ac = (idx & 3) << 3;
                uint16_t* dstA = sA_dst + ar * kBf16TcAStride + ac;
                if (ar < m_cnt && (k0_a + ac) < K) {
                    const int32_t src_row = kIsFc1 ? s_tok[ar] : (tile.m_start + ar);
                    const int64_t off = static_cast<int64_t>(src_row) * K + k0_a + ac;
                    if constexpr (ActIsFp32) {
                        const float* xp = static_cast<const float*>(a_ptr) + off;
                        uint32_t da[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int32_t rem_k = K - (k0_a + ac + j * 2);
                            const float v0 = (rem_k > 0) ? __ldg(xp + j * 2) : 0.0f;
                            const float v1 = (rem_k > 1) ? __ldg(xp + j * 2 + 1) : 0.0f;
                            da[j] = nvfp4_pack_bf16x2(v0, v1);
                        }
                        *reinterpret_cast<uint4*>(dstA) = make_uint4(da[0], da[1], da[2], da[3]);
                    } else {
                        const uint16_t* xp = static_cast<const uint16_t*>(a_ptr) + off;
                        if (x_aligned16 && ((k0_a + ac + 8) <= K)) {
                            qwen::moe_ptx::cp_async_16_zfill_saddr(qwen::moe_ptx::to_saddr(dstA), xp, 16);
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                dstA[j] = ((k0_a + ac + j) < K) ? __ldg(xp + j) : 0u;
                            }
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(dstA) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        float acc0[kWarpMAtoms][kWarpNAtoms][4] = {};
        float acc1[kWarpMAtoms][kWarpNAtoms][4] = {};

        uint4 pf_w0[2], pf_w1[2], pf_sf;
        bf16tc_prefetch_w256<kIsFc1>(w_exp, sf_exp, n0, N, 0, K, w_vec16, sf_vec16, pf_w0, pf_w1, pf_sf);
        issue_a(sA[0], 0);
        if constexpr (!ActIsFp32) {
            if (x_aligned16) qwen::moe_ptx::cp_async_commit();
        }
        bf16tc_store_w256<kIsFc1>(pf_w0, pf_w1, pf_sf, sW0, sSF0, sW1, sSF1);
        if constexpr (!ActIsFp32) {
            if (x_aligned16) qwen::moe_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        for (int32_t k0_w = 0; k0_w < K; k0_w += kBf16TcBKW) {
            const bool has_next_w = (k0_w + kBf16TcBKW) < K;

            for (int32_t sub = 0; sub < 8; ++sub) {
                const int32_t k0_a = k0_w + (sub << 5);
                if (k0_a >= K) break;
                const int32_t cur_a = sub & 1;
                const int32_t nxt_a = cur_a ^ 1;
                const int32_t k_next_a = k0_a + kBf16TcBKA;
                const bool has_next_a = (sub < 7) && (k_next_a < K);

                if (has_next_a) {
                    issue_a(sA[nxt_a], k_next_a);
                    if constexpr (!ActIsFp32) {
                        if (x_aligned16) qwen::moe_ptx::cp_async_commit();
                    }
                }
                if (sub == 0 && has_next_w) {
                    bf16tc_prefetch_w256<kIsFc1>(
                        w_exp, sf_exp, n0, N, k0_w + kBf16TcBKW, K, w_vec16, sf_vec16,
                        pf_w0, pf_w1, pf_sf);
                }

                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                #pragma unroll
                for (int32_t kk = 0; kk < kBf16TcBKA; kk += 16) {
                    if (k0_a + kk >= K) break;
                    uint32_t a[kWarpMAtoms][4];
                    const int32_t ar_lane = lane & 15;
                    const int32_t ac_lane = kk + ((lane >> 4) * 8);
                    #pragma unroll
                    for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                        sm120_attn::ldmatrix_x4(
                            &sA[cur_a][(m_warp + ma * 16 + ar_lane) * kBf16TcAStride + ac_lane],
                            a[ma]);
                    }

                    const int32_t kb_local = (sub << 1) + (kk >> 4);
                    const int32_t kb_byte = kb_local << 3;
                    #pragma unroll
                    for (int na = 0; na < kWarpNAtoms; ++na) {
                        const int32_t n_row = n_warp + na * 8 + gid;
                        const int32_t w_off = n_row * kBf16TcWStrideB + kb_byte + tg;
                        const float sf0 = e4m3_to_f32(sSF0[n_row * 16 + kb_local]);
                        const float2 d0_lo = e2m1_decode_pair(sW0[w_off]);
                        const float2 d0_hi = e2m1_decode_pair(sW0[w_off + 4]);
                        const uint32_t b0[2] = {
                            nvfp4_pack_bf16x2(d0_lo.x * sf0, d0_lo.y * sf0),
                            nvfp4_pack_bf16x2(d0_hi.x * sf0, d0_hi.y * sf0)
                        };
                        #pragma unroll
                        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                            sm120_attn::mma_m16n8k16(a[ma], b0, acc0[ma][na], static_cast<__nv_bfloat16*>(nullptr));
                        }
                        if constexpr (kIsFc1) {
                            const float sf1 = e4m3_to_f32(sSF1[n_row * 16 + kb_local]);
                            const float2 d1_lo = e2m1_decode_pair(sW1[w_off]);
                            const float2 d1_hi = e2m1_decode_pair(sW1[w_off + 4]);
                            const uint32_t b1[2] = {
                                nvfp4_pack_bf16x2(d1_lo.x * sf1, d1_lo.y * sf1),
                                nvfp4_pack_bf16x2(d1_hi.x * sf1, d1_hi.y * sf1)
                            };
                            #pragma unroll
                            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                                sm120_attn::mma_m16n8k16(a[ma], b1, acc1[ma][na], static_cast<__nv_bfloat16*>(nullptr));
                            }
                        }
                    }
                }
                #endif

                if (has_next_a) {
                    if constexpr (!ActIsFp32) {
                        if (x_aligned16) qwen::moe_ptx::cp_async_wait<0>();
                    }
                    __syncthreads();
                }
            }

            if (has_next_w) {
                __syncthreads();
                bf16tc_store_w256<kIsFc1>(pf_w0, pf_w1, pf_sf, sW0, sSF0, sW1, sSF1);
                issue_a(sA[0], k0_w + kBf16TcBKW);
                if constexpr (!ActIsFp32) {
                    if (x_aligned16) {
                        qwen::moe_ptx::cp_async_commit();
                        qwen::moe_ptx::cp_async_wait<0>();
                    }
                }
                __syncthreads();
            }
        }

        // Epilogue
        #pragma unroll
        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t r0 = m_warp + ma * 16 + gid;
            const int32_t r1 = r0 + 8;
            #pragma unroll
            for (int na = 0; na < kWarpNAtoms; ++na) {
                const int32_t c0 = n0 + n_warp + na * 8 + tg * 2;
                const int32_t c1 = c0 + 1;
                if constexpr (kIsFc1) {
                    uint16_t* mid_bf16 = static_cast<uint16_t*>(out_ptr);
                    if (r0 < m_cnt && c0 < N) {
                        const int64_t row_out = static_cast<int64_t>(tile.m_start + r0) * N;
                        const float v0 = qwen::silu(acc0[ma][na][0] * gs0) * (acc1[ma][na][0] * gs1);
                        const float v1 = qwen::silu(acc0[ma][na][1] * gs0) * (acc1[ma][na][1] * gs1);
                        uint16_t* dst_p = mid_bf16 + row_out + c0;
                        if (c1 < N && ((reinterpret_cast<uintptr_t>(dst_p) & 3u) == 0u)) {
                            *reinterpret_cast<uint32_t*>(dst_p) = nvfp4_pack_bf16x2(v0, v1);
                        } else {
                            mid_bf16[row_out + c0] = qwen::f32_to_bf16(v0);
                            if (c1 < N) mid_bf16[row_out + c1] = qwen::f32_to_bf16(v1);
                        }
                    }
                    if (r1 < m_cnt && c0 < N) {
                        const int64_t row_out = static_cast<int64_t>(tile.m_start + r1) * N;
                        const float v2 = qwen::silu(acc0[ma][na][2] * gs0) * (acc1[ma][na][2] * gs1);
                        const float v3 = qwen::silu(acc0[ma][na][3] * gs0) * (acc1[ma][na][3] * gs1);
                        uint16_t* dst_p = mid_bf16 + row_out + c0;
                        if (c1 < N && ((reinterpret_cast<uintptr_t>(dst_p) & 3u) == 0u)) {
                            *reinterpret_cast<uint32_t*>(dst_p) = nvfp4_pack_bf16x2(v2, v3);
                        } else {
                            mid_bf16[row_out + c0] = qwen::f32_to_bf16(v2);
                            if (c1 < N) mid_bf16[row_out + c1] = qwen::f32_to_bf16(v3);
                        }
                    }
                } else {
                    float* out_f32 = static_cast<float*>(out_ptr);
                    const float rw0 = (r0 < m_cnt) ? (gs0 * s_rw[r0]) : 0.0f;
                    const float rw1 = (r1 < m_cnt) ? (gs0 * s_rw[r1]) : 0.0f;
                    if (r0 < m_cnt) {
                        float* o_ptr = out_f32 + static_cast<int64_t>(s_tok[r0]) * N;
                        if (c0 < N) atomicAdd(o_ptr + c0, acc0[ma][na][0] * rw0);
                        if (c1 < N) atomicAdd(o_ptr + c1, acc0[ma][na][1] * rw0);
                    }
                    if (r1 < m_cnt) {
                        float* o_ptr = out_f32 + static_cast<int64_t>(s_tok[r1]) * N;
                        if (c0 < N) atomicAdd(o_ptr + c0, acc0[ma][na][2] * rw1);
                        if (c1 < N) atomicAdd(o_ptr + c1, acc0[ma][na][3] * rw1);
                    }
                }
            }
        }
        __syncthreads();
    }
    qwen::moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// SM120a (Blackwell) Native Block-Scaled FP4xFP4 Tensor Core Prefill (T >= 128)
// Uses: mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
// K=64 per stage with 16-element UE4M3 block scales (4 scale bytes per stage).
// ---------------------------------------------------------------------------

constexpr int32_t kSm120Fp4TcBK = 64;
constexpr int32_t kSm120Fp4TcRowBytes = 32;   // 64 E2M1 elements = 32 bytes
constexpr int32_t kSm120Fp4TcStrideB = 48;    // 32 + 16 B padding: 0 bank conflicts on ldmatrix.x4 & lds.u32

__device__ __forceinline__ void mma_m16n8k64_mxf4nvf4(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4],
    uint32_t sfa,
    uint32_t sfb
) {
#if QWEN_NVFP4_SM120A_HW
    const uint16_t zero16 = 0u;
    asm volatile(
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

template <int kBM, int kBN, bool kIsFc1>
constexpr size_t moe_nvfp4_sm120_smem_bytes() {
    constexpr size_t a_bytes = 3 * static_cast<size_t>(kBM) * kSm120Fp4TcStrideB;
    constexpr size_t sfa_bytes = 3 * static_cast<size_t>(kBM) * sizeof(uint32_t);
    constexpr size_t b0_bytes = 3 * static_cast<size_t>(kBN) * kSm120Fp4TcStrideB;
    constexpr size_t sfb0_bytes = 3 * static_cast<size_t>(kBN) * sizeof(uint32_t);
    constexpr size_t b1_bytes = kIsFc1 ? b0_bytes : 0;
    constexpr size_t sfb1_bytes = kIsFc1 ? sfb0_bytes : 0;
    constexpr size_t meta_bytes = static_cast<size_t>(kBM) * (sizeof(int32_t) + sizeof(float));
    return a_bytes + sfa_bytes + b0_bytes + sfb0_bytes + b1_bytes + sfb1_bytes + meta_bytes;
}

__device__ __forceinline__ void cp_async_4_saddr(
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

__device__ __forceinline__ void cp_async_8_saddr(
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

__device__ __forceinline__ void cp_async_16_l2_256b_saddr(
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

__device__ __forceinline__ uint32_t moe_tc_swiz64_off(int32_t row, int32_t c16_idx) {
    const int32_t swiz_c = c16_idx ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row << 6) + (swiz_c << 4));
}

__device__ __forceinline__ void moe_load_unaligned_16b_to_smem(
    uint32_t dst_saddr,
    const uint8_t* src
) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint8_t* pq = src + q * 4;
        const uint32_t w = static_cast<uint32_t>(__ldg(pq)) |
                           (static_cast<uint32_t>(__ldg(pq + 1)) << 8) |
                           (static_cast<uint32_t>(__ldg(pq + 2)) << 16) |
                           (static_cast<uint32_t>(__ldg(pq + 3)) << 24);
        qwen::moe_ptx::st_shared_u32(dst_saddr + static_cast<uint32_t>(q * 4), w);
    }
}

__device__ __forceinline__ void moe_load_unaligned_8b_to_smem(
    uint32_t dst_saddr,
    const uint8_t* src
) {
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint8_t* pq = src + q * 4;
        const uint32_t w = static_cast<uint32_t>(__ldg(pq)) |
                           (static_cast<uint32_t>(__ldg(pq + 1)) << 8) |
                           (static_cast<uint32_t>(__ldg(pq + 2)) << 16) |
                           (static_cast<uint32_t>(__ldg(pq + 3)) << 24);
        qwen::moe_ptx::st_shared_u32(dst_saddr + static_cast<uint32_t>(q * 4), w);
    }
}

__device__ __forceinline__ void load_bf16_16_l1ef(
    const uint16_t* __restrict__ xp,
    bool aligned32,
    uint4& x0,
    uint4& x1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    if (aligned32) {
        uint64_t a, b, c, d;
        asm volatile(
            "ld.global.L1::evict_first.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];\n"
            : "=l"(a), "=l"(b), "=l"(c), "=l"(d)
            : "l"(xp));
        x0 = make_uint4(
            static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32),
            static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
        x1 = make_uint4(
            static_cast<uint32_t>(c), static_cast<uint32_t>(c >> 32),
            static_cast<uint32_t>(d), static_cast<uint32_t>(d >> 32));
        return;
    }
#else
    (void)aligned32;
#endif
    x0 = __ldg(reinterpret_cast<const uint4*>(xp));
    x1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
}

__device__ __forceinline__ float bf16_u4x2_amax(uint4 x0, uint4 x1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    auto to_bf2 = [](uint32_t u) -> __nv_bfloat162 {
        return *reinterpret_cast<const __nv_bfloat162*>(&u);
    };
    __nv_bfloat162 m0 = __hmax2(__habs2(to_bf2(x0.x)), __habs2(to_bf2(x0.y)));
    __nv_bfloat162 m1 = __hmax2(__habs2(to_bf2(x0.z)), __habs2(to_bf2(x0.w)));
    __nv_bfloat162 m2 = __hmax2(__habs2(to_bf2(x1.x)), __habs2(to_bf2(x1.y)));
    __nv_bfloat162 m3 = __hmax2(__habs2(to_bf2(x1.z)), __habs2(to_bf2(x1.w)));
    m0 = __hmax2(m0, m1);
    m2 = __hmax2(m2, m3);
    m0 = __hmax2(m0, m2);
    const float2 mf = __bfloat1622float2(m0);
    return fmaxf(mf.x, mf.y);
#else
    const uint32_t w[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float m = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m = fmaxf(m, fabsf(__uint_as_float(w[i] << 16)));
        m = fmaxf(m, fabsf(__uint_as_float(w[i] & 0xFFFF0000u)));
    }
    return m;
#endif
}

__device__ __forceinline__ void nvfp4_quant16_u4x2_store(
    uint4 x0,
    uint4 x1,
    float blk_amax,
    float row_gs,
    float inv_6_row_gs,
    uint8_t* __restrict__ out_fp4_row,
    uint8_t* __restrict__ out_bs_row,
    int32_t kb
) {
    const float sf_f = blk_amax * inv_6_row_gs;
    const uint8_t s_ue4m3 = f32_to_e4m3_pos(sf_f);
    const float s_q = e4m3_to_f32(s_ue4m3) * row_gs;
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;

    auto q_pair = [&](uint32_t w) -> uint32_t {
        const float lo = __uint_as_float(w << 16) * inv_s;
        const float hi = __uint_as_float(w & 0xFFFF0000u) * inv_s;
        return static_cast<uint32_t>(f32x2_to_e2m1x2_hw(lo, hi));
    };
    const uint32_t lo32 = q_pair(x0.x) | (q_pair(x0.y) << 8) | (q_pair(x0.z) << 16) | (q_pair(x0.w) << 24);
    const uint32_t hi32 = q_pair(x1.x) | (q_pair(x1.y) << 8) | (q_pair(x1.z) << 16) | (q_pair(x1.w) << 24);
    reinterpret_cast<uint2*>(out_fp4_row)[kb] = make_uint2(lo32, hi32);
    out_bs_row[kb] = s_ue4m3;
}

// Single-pass 16-element BF16 -> NVFP4 quantizer returning the exact 3-bit-mantissa
// block scale s_q. Paired with nvfp4_compute_row_gs_pow2, eliminates holding 32B/block
// in registers or re-reading DRAM for K > 2048.
__device__ __forceinline__ float nvfp4_quant16_u4x2_single_pass_store(
    uint4 x0,
    uint4 x1,
    uint8_t* __restrict__ out_fp4_row,
    int32_t kb
) {
    const float blk_amax = bf16_u4x2_amax(x0, x1);
    const float s_q = round_f32_to_3mant(blk_amax * (1.0f / 6.0f));
    const float inv_s = (s_q > 0.0f) ? qwen::fa4_rcpf(s_q) : 0.0f;

    auto q_pair = [&](uint32_t w) -> uint32_t {
        const float lo = __uint_as_float(w << 16) * inv_s;
        const float hi = __uint_as_float(w & 0xFFFF0000u) * inv_s;
        return static_cast<uint32_t>(f32x2_to_e2m1x2_hw(lo, hi));
    };
    const uint32_t lo32 = q_pair(x0.x) | (q_pair(x0.y) << 8) | (q_pair(x0.z) << 16) | (q_pair(x0.w) << 24);
    const uint32_t hi32 = q_pair(x1.x) | (q_pair(x1.y) << 8) | (q_pair(x1.z) << 16) | (q_pair(x1.w) << 24);
    reinterpret_cast<uint2*>(out_fp4_row)[kb] = make_uint2(lo32, hi32);
    return s_q;
}

__device__ __forceinline__ float nvfp4_quant16_f32_single_pass_store(
    const float (&v)[16],
    uint8_t* __restrict__ out_fp4_row,
    int32_t kb
) {
    float blk_amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) blk_amax = fmaxf(blk_amax, fabsf(v[j]));
    const float s_q = round_f32_to_3mant(blk_amax * (1.0f / 6.0f));
    const float inv_s = (s_q > 0.0f) ? qwen::fa4_rcpf(s_q) : 0.0f;

    uint32_t lo32 = 0u, hi32 = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        lo32 |= static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[b * 2] * inv_s, v[b * 2 + 1] * inv_s)) << (b * 8);
        hi32 |= static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[(b + 4) * 2] * inv_s, v[(b + 4) * 2 + 1] * inv_s)) << (b * 8);
    }
    reinterpret_cast<uint2*>(out_fp4_row)[kb] = make_uint2(lo32, hi32);
    return s_q;
}

__device__ __forceinline__ void nvfp4_quant16_store(
    const float (&v)[16],
    float row_gs,
    uint8_t* __restrict__ out_fp4_row,
    uint8_t* __restrict__ out_bs_row,
    int32_t kb
) {
    float blk_amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) blk_amax = fmaxf(blk_amax, fabsf(v[j]));
    const float sf_f = (row_gs > 0.0f) ? (blk_amax / (6.0f * row_gs)) : 0.0f;
    const uint8_t s_ue4m3 = f32_to_e4m3_pos(sf_f);
    const float s_q = e4m3_to_f32(s_ue4m3) * row_gs;
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;

    uint32_t lo32 = 0u, hi32 = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        lo32 |= static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[b * 2] * inv_s, v[b * 2 + 1] * inv_s)) << (b * 8);
        hi32 |= static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[(b + 4) * 2] * inv_s, v[(b + 4) * 2 + 1] * inv_s)) << (b * 8);
    }
    reinterpret_cast<uint2*>(out_fp4_row)[kb] = make_uint2(lo32, hi32);
    out_bs_row[kb] = s_ue4m3;
}

__device__ __forceinline__ void unpack_u4_bf16_to_f32x8(uint4 raw, float (&out)[8]) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i * 2 + 0] = __uint_as_float(words[i] << 16);
        out[i * 2 + 1] = __uint_as_float(words[i] & 0xFFFF0000u);
    }
}

// High-occupancy scale finalization kernel paired with fused FC1 NVFP4 epilogue quantization.
// Reads lossless 3-bit-mantissa per-block scales stored in BF16 [total_rows, K/16] (16x smaller
// than mid_bf16), derives an exact power-of-2 row global scale (out_gs) so every normal UE4M3
// block scale satisfies e4m3(out_bs) * out_gs == s_q bit-for-bit, and writes out_bs + out_gs.
// Requires K % 64 == 0.
__global__ void __launch_bounds__(256, 6) moe_nvfp4_finalize_scales_kernel(
    const uint16_t* __restrict__ mid_sq_bf16,
    const int32_t* __restrict__ d_num_rows,
    int32_t num_rows_fixed,
    uint8_t* __restrict__ out_bs,
    float* __restrict__ out_gs,
    int32_t K
) {
    qwen::moe_ptx::pdl_wait();
    const int32_t total_rows = (d_num_rows != nullptr) ? *d_num_rows : num_rows_fixed;
    if (total_rows <= 0) { qwen::moe_ptx::pdl_trigger(); return; }

    const int32_t warp_id = static_cast<int32_t>(
        (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x)) >> 5);
    const int32_t total_warps = static_cast<int32_t>(
        (static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x)) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t k_blocks_16 = K >> 4;

    if (k_blocks_16 <= 32) {
        const bool lane_active = (lane < k_blocks_16);
        for (int32_t row = warp_id; row < total_rows; row += total_warps) {
            const int64_t row_off = static_cast<int64_t>(row) * k_blocks_16;
            float sq = 0.0f;
            if (lane_active) {
                const uint16_t raw = __ldg(mid_sq_bf16 + row_off + lane);
                sq = __uint_as_float(static_cast<uint32_t>(raw) << 16);
            }
            const float max_sq = qwen::moe_ptx::warp_max(sq);
            float row_gs, inv_row_gs;
            nvfp4_compute_row_gs_pow2(max_sq, row_gs, inv_row_gs);
            if (lane == 0) out_gs[row] = row_gs;
            if (lane_active) {
                out_bs[row_off + lane] = f32_to_e4m3_pos(sq * inv_row_gs);
            }
        }
    } else {
        for (int32_t row = warp_id; row < total_rows; row += total_warps) {
            const int64_t row_off = static_cast<int64_t>(row) * k_blocks_16;
            float local_max = 0.0f;
            for (int32_t kb = lane; kb < k_blocks_16; kb += 32) {
                const uint16_t raw = __ldg(mid_sq_bf16 + row_off + kb);
                const float sq = __uint_as_float(static_cast<uint32_t>(raw) << 16);
                local_max = fmaxf(local_max, sq);
            }
            const float max_sq = qwen::moe_ptx::warp_max(local_max);
            float row_gs, inv_row_gs;
            nvfp4_compute_row_gs_pow2(max_sq, row_gs, inv_row_gs);
            if (lane == 0) out_gs[row] = row_gs;
            for (int32_t kb = lane; kb < k_blocks_16; kb += 32) {
                const uint16_t raw = __ldg(mid_sq_bf16 + row_off + kb);
                const float sq = __uint_as_float(static_cast<uint32_t>(raw) << 16);
                out_bs[row_off + kb] = f32_to_e4m3_pos(sq * inv_row_gs);
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// High-occupancy specialized 1x16 BF16 -> NVFP4 quantizer for K <= 512 (e.g. MoE FC2 inter=512).
// Keeps only 2 uint4 registers per lane (100% SM occupancy, single global read pass).
// Requires 16-byte aligned BF16 input and K <= 512, K % 64 == 0.
__global__ void __launch_bounds__(256, 6) moe_quant_1x16_nvfp4_smallk_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ d_num_rows,
    int32_t num_rows_fixed,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_bs,
    float* __restrict__ out_gs,
    int32_t K
) {
    qwen::moe_ptx::pdl_wait();
    const int32_t total_rows = (d_num_rows != nullptr) ? *d_num_rows : num_rows_fixed;
    if (total_rows <= 0) { qwen::moe_ptx::pdl_trigger(); return; }

    const int32_t warp_id = static_cast<int32_t>(
        (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x)) >> 5);
    const int32_t total_warps = static_cast<int32_t>(
        (static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x)) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t k_blocks_16 = K >> 4;
    const int32_t k_bytes = K >> 1;
    const int32_t k_off = lane << 4;
    const bool lane_active = (lane < k_blocks_16);
    const uint16_t* x_bf16 = static_cast<const uint16_t*>(x_ptr);

    for (int32_t row = warp_id; row < total_rows; row += total_warps) {
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
        float blk_amax = 0.0f;
        if (lane_active) {
            const uint16_t* xp = x_bf16 + static_cast<int64_t>(row) * K + k_off;
            x0 = __ldg(reinterpret_cast<const uint4*>(xp));
            x1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
            blk_amax = bf16_u4x2_amax(x0, x1);
        }
        const float row_amax = qwen::moe_ptx::warp_max(blk_amax);
        const float row_gs = fmaxf(row_amax / (6.0f * 448.0f), 1e-12f);
        const float inv_6_row_gs = 1.0f / (6.0f * row_gs);
        if (lane == 0) out_gs[row] = row_gs;

        if (lane_active) {
            uint8_t* dst_fp4 = out_fp4 + static_cast<int64_t>(row) * k_bytes;
            uint8_t* dst_bs = out_bs + static_cast<int64_t>(row) * k_blocks_16;
            nvfp4_quant16_u4x2_store(x0, x1, blk_amax, row_gs, inv_6_row_gs, dst_fp4, dst_bs, lane);
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// Sprint 33 Single-Pass Scale-Exact 1x16 NVFP4 Quantizer (1 warp per row, 100% SM120 occupancy).
// - Uses 256-bit ld.global.L1::evict_first.L2::256B.v4.u64 (1024B/warp contiguous, zero stride gaps)
//   on SM100+ when 32B aligned, falling back to uint4 when 16B aligned.
// - Quantizes each 16-elem block in 1 pass using exact 3-bit-mantissa s_q + fa4_rcpf and stores
//   out_fp4 immediately, keeping only 4-8 regs of s_q across the warp_max reduction (down from 36+ regs
//   of cached BF16) -> __launch_bounds__(256, 6) = 48 warps/SM (100% occupancy) and 1-pass DRAM reads
//   for ALL K <= 8192 (eliminating the 2nd DRAM read pass on K = 3072/4096/6144/8192!).
// Requires K % 64 == 0.
template <bool ActIsFp32>
__global__ void __launch_bounds__(256, 6) moe_quant_1x16_nvfp4_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ d_num_rows,
    int32_t num_rows_fixed,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_bs,
    float* __restrict__ out_gs,
    int32_t K
) {
    qwen::moe_ptx::pdl_wait();
    const int32_t total_rows = (d_num_rows != nullptr) ? *d_num_rows : num_rows_fixed;
    if (total_rows <= 0) { qwen::moe_ptx::pdl_trigger(); return; }

    const int32_t warp_id = static_cast<int32_t>(
        (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x)) >> 5);
    const int32_t total_warps = static_cast<int32_t>(
        (static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x)) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t k_blocks_16 = K >> 4;
    const int32_t k_bytes = K >> 1;
    const int32_t num_chunks = (K + 511) >> 9;
    const uintptr_t x_addr = reinterpret_cast<uintptr_t>(x_ptr);
    const bool x_aligned16 = ((x_addr & 15u) == 0u);
    const bool x_aligned32 = ((x_addr & 31u) == 0u);

    for (int32_t row = warp_id; row < total_rows; row += total_warps) {
        const int64_t row_off = static_cast<int64_t>(row) * K;
        uint8_t* dst_fp4 = out_fp4 + static_cast<int64_t>(row) * k_bytes;
        uint8_t* dst_bs = out_bs + static_cast<int64_t>(row) * k_blocks_16;

        if constexpr (!ActIsFp32) {
            if (x_aligned16) {
                const uint16_t* xp = static_cast<const uint16_t*>(x_ptr) + row_off;
                if (K <= 2048) {
                    float reg_sq[4];
                    float local_max_sq = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        reg_sq[c] = 0.0f;
                        if (c < num_chunks) {
                            const int32_t kb = (c << 5) + lane;
                            if (kb < k_blocks_16) {
                                uint4 x0, x1;
                                load_bf16_16_l1ef(xp + (kb << 4), x_aligned32, x0, x1);
                                const float sq = nvfp4_quant16_u4x2_single_pass_store(x0, x1, dst_fp4, kb);
                                reg_sq[c] = sq;
                                local_max_sq = fmaxf(local_max_sq, sq);
                            }
                        }
                    }
                    const float max_sq = qwen::moe_ptx::warp_max(local_max_sq);
                    float row_gs, inv_row_gs;
                    nvfp4_compute_row_gs_pow2(max_sq, row_gs, inv_row_gs);
                    if (lane == 0) out_gs[row] = row_gs;

                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < num_chunks) {
                            const int32_t kb = (c << 5) + lane;
                            if (kb < k_blocks_16) {
                                dst_bs[kb] = f32_to_e4m3_pos(reg_sq[c] * inv_row_gs);
                            }
                        }
                    }
                    continue;
                }

                if (K <= 8192) {
                    // Single-pass for 2048 < K <= 8192 (O-proj, GDN out_proj, shared FC2):
                    // Packs 2 lossless BF16 3-bit-mantissa scales per uint32_t (8 regs total for up to 16 chunks).
                    uint32_t reg_sq_p[8];
                    float local_max_sq = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int32_t c0 = p << 1;
                        const int32_t c1 = c0 + 1;
                        float sq0 = 0.0f;
                        float sq1 = 0.0f;
                        if (c0 < num_chunks) {
                            const int32_t kb0 = (c0 << 5) + lane;
                            if (kb0 < k_blocks_16) {
                                uint4 x0, x1;
                                load_bf16_16_l1ef(xp + (kb0 << 4), x_aligned32, x0, x1);
                                sq0 = nvfp4_quant16_u4x2_single_pass_store(x0, x1, dst_fp4, kb0);
                                local_max_sq = fmaxf(local_max_sq, sq0);
                            }
                        }
                        if (c1 < num_chunks) {
                            const int32_t kb1 = (c1 << 5) + lane;
                            if (kb1 < k_blocks_16) {
                                uint4 x0, x1;
                                load_bf16_16_l1ef(xp + (kb1 << 4), x_aligned32, x0, x1);
                                sq1 = nvfp4_quant16_u4x2_single_pass_store(x0, x1, dst_fp4, kb1);
                                local_max_sq = fmaxf(local_max_sq, sq1);
                            }
                        }
                        reg_sq_p[p] = (__float_as_uint(sq0) >> 16) | (__float_as_uint(sq1) & 0xFFFF0000u);
                    }
                    const float max_sq = qwen::moe_ptx::warp_max(local_max_sq);
                    float row_gs, inv_row_gs;
                    nvfp4_compute_row_gs_pow2(max_sq, row_gs, inv_row_gs);
                    if (lane == 0) out_gs[row] = row_gs;

                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int32_t c0 = p << 1;
                        const int32_t c1 = c0 + 1;
                        if (c0 < num_chunks) {
                            const int32_t kb0 = (c0 << 5) + lane;
                            if (kb0 < k_blocks_16) {
                                const float sq0 = __uint_as_float(reg_sq_p[p] << 16);
                                dst_bs[kb0] = f32_to_e4m3_pos(sq0 * inv_row_gs);
                            }
                        }
                        if (c1 < num_chunks) {
                            const int32_t kb1 = (c1 << 5) + lane;
                            if (kb1 < k_blocks_16) {
                                const float sq1 = __uint_as_float(reg_sq_p[p] & 0xFFFF0000u);
                                dst_bs[kb1] = f32_to_e4m3_pos(sq1 * inv_row_gs);
                            }
                        }
                    }
                    continue;
                }

                // Fallback 2-pass vectorized path for K > 8192.
                float local_amax = 0.0f;
                for (int32_t c = 0; c < num_chunks; ++c) {
                    const int32_t k_off = (c << 9) + (lane << 4);
                    if (k_off < K) {
                        uint4 x0, x1;
                        load_bf16_16_l1ef(xp + k_off, x_aligned32, x0, x1);
                        local_amax = fmaxf(local_amax, bf16_u4x2_amax(x0, x1));
                    }
                }
                const float row_amax = qwen::moe_ptx::warp_max(local_amax);
                const float row_gs = fmaxf(row_amax / (6.0f * 448.0f), 1e-12f);
                const float inv_6_row_gs = qwen::fa4_rcpf(6.0f * row_gs);
                if (lane == 0) out_gs[row] = row_gs;

                for (int32_t c = 0; c < num_chunks; ++c) {
                    const int32_t kb = (c << 5) + lane;
                    if (kb < k_blocks_16) {
                        uint4 x0, x1;
                        load_bf16_16_l1ef(xp + (kb << 4), x_aligned32, x0, x1);
                        const float ba = bf16_u4x2_amax(x0, x1);
                        nvfp4_quant16_u4x2_store(x0, x1, ba, row_gs, inv_6_row_gs, dst_fp4, dst_bs, kb);
                    }
                }
                continue;
            }
        } else if (x_aligned16) {
            const float* xp = static_cast<const float*>(x_ptr) + row_off;
            if (K <= 4096) {
                float reg_sq[8];
                float local_max_sq = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    reg_sq[c] = 0.0f;
                    if (c < num_chunks) {
                        const int32_t kb = (c << 5) + lane;
                        if (kb < k_blocks_16) {
                            const float4* fp4 = reinterpret_cast<const float4*>(xp + (kb << 4));
                            float v[16];
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float4 v4 = __ldg(fp4 + q);
                                v[q * 4 + 0] = v4.x;
                                v[q * 4 + 1] = v4.y;
                                v[q * 4 + 2] = v4.z;
                                v[q * 4 + 3] = v4.w;
                            }
                            const float sq = nvfp4_quant16_f32_single_pass_store(v, dst_fp4, kb);
                            reg_sq[c] = sq;
                            local_max_sq = fmaxf(local_max_sq, sq);
                        }
                    }
                }
                const float max_sq = qwen::moe_ptx::warp_max(local_max_sq);
                float row_gs, inv_row_gs;
                nvfp4_compute_row_gs_pow2(max_sq, row_gs, inv_row_gs);
                if (lane == 0) out_gs[row] = row_gs;

                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if (c < num_chunks) {
                        const int32_t kb = (c << 5) + lane;
                        if (kb < k_blocks_16) {
                            dst_bs[kb] = f32_to_e4m3_pos(reg_sq[c] * inv_row_gs);
                        }
                    }
                }
                continue;
            }
            float local_amax = 0.0f;
            for (int32_t c = 0; c < num_chunks; ++c) {
                const int32_t k_off = (c << 9) + (lane << 4);
                if (k_off < K) {
                    const float4* fp4 = reinterpret_cast<const float4*>(xp + k_off);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 v4 = __ldg(fp4 + q);
                        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w))));
                    }
                }
            }
            const float row_amax = qwen::moe_ptx::warp_max(local_amax);
            const float row_gs = fmaxf(row_amax / (6.0f * 448.0f), 1e-12f);
            if (lane == 0) out_gs[row] = row_gs;

            for (int32_t c = 0; c < num_chunks; ++c) {
                const int32_t kb = (c << 5) + lane;
                if (kb < k_blocks_16) {
                    const float4* fp4 = reinterpret_cast<const float4*>(xp + (kb << 4));
                    float v[16];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 v4 = __ldg(fp4 + q);
                        v[q * 4 + 0] = v4.x;
                        v[q * 4 + 1] = v4.y;
                        v[q * 4 + 2] = v4.z;
                        v[q * 4 + 3] = v4.w;
                    }
                    nvfp4_quant16_store(v, row_gs, dst_fp4, dst_bs, kb);
                }
            }
            continue;
        }

        float local_amax = 0.0f;
        for (int32_t c = 0; c < num_chunks; ++c) {
            const int32_t k_off = (c << 9) + (lane << 4);
            if (k_off < K) {
                if constexpr (ActIsFp32) {
                    const float* xp = static_cast<const float*>(x_ptr) + row_off + k_off;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) local_amax = fmaxf(local_amax, fabsf(__ldg(xp + j)));
                } else {
                    const uint16_t* xp = static_cast<const uint16_t*>(x_ptr) + row_off + k_off;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) local_amax = fmaxf(local_amax, fabsf(qwen::bf16_to_f32(__ldg(xp + j))));
                }
            }
        }
        const float row_amax = qwen::moe_ptx::warp_max(local_amax);
        const float row_gs = fmaxf(row_amax / (6.0f * 448.0f), 1e-12f);
        if (lane == 0) out_gs[row] = row_gs;

        for (int32_t c = 0; c < num_chunks; ++c) {
            const int32_t kb = (c << 5) + lane;
            if (kb < k_blocks_16) {
                const int32_t k_off = kb << 4;
                float v[16];
                if constexpr (ActIsFp32) {
                    const float* xp = static_cast<const float*>(x_ptr) + row_off + k_off;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] = __ldg(xp + j);
                } else {
                    const uint16_t* xp = static_cast<const uint16_t*>(x_ptr) + row_off + k_off;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] = qwen::bf16_to_f32(__ldg(xp + j));
                }
                nvfp4_quant16_store(v, row_gs, dst_fp4, dst_bs, kb);
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// Legacy Sprint 32 quantizer retained for DRAGHAENGINE_MOE_S33_PREFILL=0 A/B comparison.
template <bool ActIsFp32>
__global__ void __launch_bounds__(256, 4) moe_quant_1x16_nvfp4_legacy_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ d_num_rows,
    int32_t num_rows_fixed,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_bs,
    float* __restrict__ out_gs,
    int32_t K
) {
    qwen::moe_ptx::pdl_wait();
    const int32_t total_rows = (d_num_rows != nullptr) ? *d_num_rows : num_rows_fixed;
    if (total_rows <= 0) { qwen::moe_ptx::pdl_trigger(); return; }

    const int32_t warp_id = static_cast<int32_t>(
        (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x)) >> 5);
    const int32_t total_warps = static_cast<int32_t>(
        (static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x)) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t k_blocks_16 = K >> 4;
    const int32_t k_bytes = K >> 1;
    const int32_t num_chunks = (K + 511) >> 9;
    const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u);

    for (int32_t row = warp_id; row < total_rows; row += total_warps) {
        const int64_t row_off = static_cast<int64_t>(row) * K;
        uint8_t* dst_fp4 = out_fp4 + static_cast<int64_t>(row) * k_bytes;
        uint8_t* dst_bs = out_bs + static_cast<int64_t>(row) * k_blocks_16;

        if constexpr (!ActIsFp32) {
            if (x_aligned16) {
                const uint16_t* xp = static_cast<const uint16_t*>(x_ptr) + row_off;
                if (K <= 2048) {
                    uint4 reg_x[4][2];
                    float reg_amax[4];
                    float local_amax = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < num_chunks) {
                            const int32_t k_off = (c << 9) + (lane << 4);
                            if (k_off < K) {
                                reg_x[c][0] = __ldg(reinterpret_cast<const uint4*>(xp + k_off));
                                reg_x[c][1] = __ldg(reinterpret_cast<const uint4*>(xp + k_off + 8));
                                const float ba = bf16_u4x2_amax(reg_x[c][0], reg_x[c][1]);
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
                                nvfp4_quant16_u4x2_store(
                                    reg_x[c][0], reg_x[c][1], reg_amax[c],
                                    row_gs, inv_6_row_gs, dst_fp4, dst_bs, kb);
                            }
                        }
                    }
                    continue;
                }

                float local_amax = 0.0f;
                for (int32_t c = 0; c < num_chunks; ++c) {
                    const int32_t k_off = (c << 9) + (lane << 4);
                    if (k_off < K) {
                        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xp + k_off));
                        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xp + k_off + 8));
                        local_amax = fmaxf(local_amax, bf16_u4x2_amax(x0, x1));
                    }
                }
                const float row_amax = qwen::moe_ptx::warp_max(local_amax);
                const float row_gs = fmaxf(row_amax / (6.0f * 448.0f), 1e-12f);
                const float inv_6_row_gs = 1.0f / (6.0f * row_gs);
                if (lane == 0) out_gs[row] = row_gs;

                for (int32_t c = 0; c < num_chunks; ++c) {
                    const int32_t kb = (c << 5) + lane;
                    if (kb < k_blocks_16) {
                        const int32_t k_off = kb << 4;
                        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xp + k_off));
                        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xp + k_off + 8));
                        const float ba = bf16_u4x2_amax(x0, x1);
                        nvfp4_quant16_u4x2_store(x0, x1, ba, row_gs, inv_6_row_gs, dst_fp4, dst_bs, kb);
                    }
                }
                continue;
            }
        } else if (x_aligned16) {
            const float* xp = static_cast<const float*>(x_ptr) + row_off;
            float local_amax = 0.0f;
            for (int32_t c = 0; c < num_chunks; ++c) {
                const int32_t k_off = (c << 9) + (lane << 4);
                if (k_off < K) {
                    const float4* fp4 = reinterpret_cast<const float4*>(xp + k_off);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 v4 = __ldg(fp4 + q);
                        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w))));
                    }
                }
            }
            const float row_amax = qwen::moe_ptx::warp_max(local_amax);
            const float row_gs = fmaxf(row_amax / (6.0f * 448.0f), 1e-12f);
            if (lane == 0) out_gs[row] = row_gs;

            for (int32_t c = 0; c < num_chunks; ++c) {
                const int32_t kb = (c << 5) + lane;
                if (kb < k_blocks_16) {
                    const float4* fp4 = reinterpret_cast<const float4*>(xp + (kb << 4));
                    float v[16];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 v4 = __ldg(fp4 + q);
                        v[q * 4 + 0] = v4.x;
                        v[q * 4 + 1] = v4.y;
                        v[q * 4 + 2] = v4.z;
                        v[q * 4 + 3] = v4.w;
                    }
                    nvfp4_quant16_store(v, row_gs, dst_fp4, dst_bs, kb);
                }
            }
            continue;
        }

        float local_amax = 0.0f;
        for (int32_t c = 0; c < num_chunks; ++c) {
            const int32_t k_off = (c << 9) + (lane << 4);
            if (k_off < K) {
                if constexpr (ActIsFp32) {
                    const float* xp = static_cast<const float*>(x_ptr) + row_off + k_off;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) local_amax = fmaxf(local_amax, fabsf(__ldg(xp + j)));
                } else {
                    const uint16_t* xp = static_cast<const uint16_t*>(x_ptr) + row_off + k_off;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) local_amax = fmaxf(local_amax, fabsf(qwen::bf16_to_f32(__ldg(xp + j))));
                }
            }
        }
        const float row_amax = qwen::moe_ptx::warp_max(local_amax);
        const float row_gs = fmaxf(row_amax / (6.0f * 448.0f), 1e-12f);
        if (lane == 0) out_gs[row] = row_gs;

        for (int32_t c = 0; c < num_chunks; ++c) {
            const int32_t kb = (c << 5) + lane;
            if (kb < k_blocks_16) {
                const int32_t k_off = kb << 4;
                float v[16];
                if constexpr (ActIsFp32) {
                    const float* xp = static_cast<const float*>(x_ptr) + row_off + k_off;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] = __ldg(xp + j);
                } else {
                    const uint16_t* xp = static_cast<const uint16_t*>(x_ptr) + row_off + k_off;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] = qwen::bf16_to_f32(__ldg(xp + j));
                }
                nvfp4_quant16_store(v, row_gs, dst_fp4, dst_bs, kb);
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

template <int kBM, bool kIsFc1>
__device__ __forceinline__ void sm120_nvfp4_load_a_stage(
    uint32_t a_saddr,
    uint32_t sfa_saddr,
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_bs,
    const int32_t* __restrict__ s_tok,
    int32_t m_start,
    int32_t m_cnt,
    int32_t k_stage,
    int32_t K
) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t k_bytes = K >> 1;
    const int32_t k_blocks_16 = K >> 4;
    const int32_t k_byte_off = k_stage * kSm120Fp4TcRowBytes;
    const int32_t k_sf_u32_off = k_stage;

    constexpr int32_t kAChunks = kBM * 2;
    for (int32_t idx = tid; idx < kAChunks; idx += 256) {
        const int32_t r = idx >> 1;
        const int32_t c16 = (idx & 1) << 4;
        const uint32_t dst_s = a_saddr + static_cast<uint32_t>(r * kSm120Fp4TcStrideB + c16);
        if (r < m_cnt) {
            const int32_t src_row = kIsFc1 ? s_tok[r] : (m_start + r);
            const uint8_t* src = a_fp4 + static_cast<int64_t>(src_row) * k_bytes + k_byte_off + c16;
            qwen::moe_ptx::cp_async_16_zfill_saddr(dst_s, src, 16);
        } else {
            #pragma unroll
            for (int q = 0; q < 4; ++q) qwen::moe_ptx::st_shared_u32(dst_s + q * 4u, 0u);
        }
    }

    for (int32_t r = tid; r < kBM; r += 256) {
        uint32_t sf4 = 0u;
        if (r < m_cnt) {
            const int32_t src_row = kIsFc1 ? s_tok[r] : (m_start + r);
            const uint8_t* sf_row = a_bs + static_cast<int64_t>(src_row) * k_blocks_16;
            sf4 = __ldg(reinterpret_cast<const uint32_t*>(sf_row) + k_sf_u32_off);
        }
        qwen::moe_ptx::st_shared_u32(sfa_saddr + static_cast<uint32_t>(r * 4), sf4);
    }
}

template <int kBN, bool kIsFc1>
__device__ __forceinline__ void sm120_nvfp4_prefetch_b_regs(
    const uint8_t* __restrict__ b0_gmem,
    const uint8_t* __restrict__ sfb0_gmem,
    const uint8_t* __restrict__ b1_gmem,
    const uint8_t* __restrict__ sfb1_gmem,
    int32_t n_base,
    int32_t N,
    int32_t k_stage,
    int32_t K,
    bool b_vec16,
    bool sf_vec4,
    uint4& b0_pf,
    uint4& b1_pf,
    uint32_t& sfb0_pf,
    uint32_t& sfb1_pf
) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t k_bytes = K >> 1;
    const int32_t k_blocks_16 = K >> 4;
    const int32_t k_byte_off = k_stage * kSm120Fp4TcRowBytes;
    const int32_t k_sf_u32_off = k_stage;

    constexpr int32_t kBChunks = kBN * 2; // <= 256
    b0_pf = make_uint4(0u, 0u, 0u, 0u);
    b1_pf = make_uint4(0u, 0u, 0u, 0u);
    if (tid < kBChunks) {
        const int32_t r = tid >> 1;
        const int32_t c16 = (tid & 1) << 4;
        if ((n_base + r) < N) {
            const int64_t g_off = static_cast<int64_t>(r) * k_bytes + k_byte_off + c16;
            if (b_vec16) {
                b0_pf = qwen::ld_global_evict_first_uint4(b0_gmem + g_off);
                if constexpr (kIsFc1) {
                    b1_pf = qwen::ld_global_evict_first_uint4(b1_gmem + g_off);
                }
            } else {
                auto ld4 = [](const uint8_t* p) -> uint4 {
                    uint32_t w[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint8_t* pq = p + q * 4;
                        w[q] = static_cast<uint32_t>(__ldg(pq)) |
                               (static_cast<uint32_t>(__ldg(pq + 1)) << 8) |
                               (static_cast<uint32_t>(__ldg(pq + 2)) << 16) |
                               (static_cast<uint32_t>(__ldg(pq + 3)) << 24);
                    }
                    return make_uint4(w[0], w[1], w[2], w[3]);
                };
                b0_pf = ld4(b0_gmem + g_off);
                if constexpr (kIsFc1) {
                    b1_pf = ld4(b1_gmem + g_off);
                }
            }
        }
    }

    sfb0_pf = 0u;
    sfb1_pf = 0u;
    if (tid < kBN && (n_base + tid) < N) {
        auto ld_sf = [&](const uint8_t* p) -> uint32_t {
            if (sf_vec4) return __ldg(reinterpret_cast<const uint32_t*>(p));
            return static_cast<uint32_t>(__ldg(p)) |
                   (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
                   (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
                   (static_cast<uint32_t>(__ldg(p + 3)) << 24);
        };
        const int64_t sf_off = static_cast<int64_t>(tid) * k_blocks_16 + k_sf_u32_off * 4;
        sfb0_pf = ld_sf(sfb0_gmem + sf_off);
        if constexpr (kIsFc1) {
            sfb1_pf = ld_sf(sfb1_gmem + sf_off);
        }
    }
}

template <int kBN, bool kIsFc1>
__device__ __forceinline__ void sm120_nvfp4_store_b_regs(
    uint32_t b0_saddr,
    uint32_t sfb0_saddr,
    uint32_t b1_saddr,
    uint32_t sfb1_saddr,
    uint4 b0_pf,
    uint4 b1_pf,
    uint32_t sfb0_pf,
    uint32_t sfb1_pf
) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    constexpr int32_t kBChunks = kBN * 2;
    if (tid < kBChunks) {
        const int32_t r = tid >> 1;
        const int32_t c16 = (tid & 1) << 4;
        const uint32_t off_s = static_cast<uint32_t>(r * kSm120Fp4TcStrideB + c16);
        qwen::moe_ptx::st_shared_u32(b0_saddr + off_s + 0u, b0_pf.x);
        qwen::moe_ptx::st_shared_u32(b0_saddr + off_s + 4u, b0_pf.y);
        qwen::moe_ptx::st_shared_u32(b0_saddr + off_s + 8u, b0_pf.z);
        qwen::moe_ptx::st_shared_u32(b0_saddr + off_s + 12u, b0_pf.w);
        if constexpr (kIsFc1) {
            qwen::moe_ptx::st_shared_u32(b1_saddr + off_s + 0u, b1_pf.x);
            qwen::moe_ptx::st_shared_u32(b1_saddr + off_s + 4u, b1_pf.y);
            qwen::moe_ptx::st_shared_u32(b1_saddr + off_s + 8u, b1_pf.z);
            qwen::moe_ptx::st_shared_u32(b1_saddr + off_s + 12u, b1_pf.w);
        }
    }
    if (tid < kBN) {
        qwen::moe_ptx::st_shared_u32(sfb0_saddr + static_cast<uint32_t>(tid * 4), sfb0_pf);
        if constexpr (kIsFc1) {
            qwen::moe_ptx::st_shared_u32(sfb1_saddr + static_cast<uint32_t>(tid * 4), sfb1_pf);
        }
    }
}

template <int kBM, int kBN, bool kIsFc1, bool kUseCpAsyncB>
__device__ __forceinline__ void sm120_nvfp4_load_stage(
    uint32_t a_saddr,
    uint32_t sfa_saddr,
    uint32_t b0_saddr,
    uint32_t sfb0_saddr,
    uint32_t b1_saddr,
    uint32_t sfb1_saddr,
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_bs,
    const int32_t* __restrict__ s_tok,
    int32_t m_start,
    int32_t m_cnt,
    const uint8_t* __restrict__ b0_gmem,
    const uint8_t* __restrict__ sfb0_gmem,
    const uint8_t* __restrict__ b1_gmem,
    const uint8_t* __restrict__ sfb1_gmem,
    int32_t n_base,
    int32_t N,
    int32_t k_stage,
    int32_t K,
    bool b_vec16,
    bool sf_vec4
) {
    sm120_nvfp4_load_a_stage<kBM, kIsFc1>(
        a_saddr, sfa_saddr, a_fp4, a_bs, s_tok, m_start, m_cnt, k_stage, K);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t k_bytes = K >> 1;
    const int32_t k_blocks_16 = K >> 4;
    const int32_t k_byte_off = k_stage * kSm120Fp4TcRowBytes;
    const int32_t k_sf_u32_off = k_stage;

    if constexpr (kUseCpAsyncB) {
        constexpr int32_t kBChunks = kBN * 2;
        if (tid < kBChunks) {
            const int32_t r = tid >> 1;
            const int32_t c16 = (tid & 1) << 4;
            const uint32_t off_s = static_cast<uint32_t>(r * kSm120Fp4TcStrideB + c16);
            if ((n_base + r) < N && b_vec16) {
                const int64_t g_off = static_cast<int64_t>(r) * k_bytes + k_byte_off + c16;
                qwen::moe_ptx::cp_async_16_zfill_saddr(b0_saddr + off_s, b0_gmem + g_off, 16);
                if constexpr (kIsFc1) {
                    qwen::moe_ptx::cp_async_16_zfill_saddr(b1_saddr + off_s, b1_gmem + g_off, 16);
                }
            } else {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    qwen::moe_ptx::st_shared_u32(b0_saddr + off_s + q * 4u, 0u);
                    if constexpr (kIsFc1) qwen::moe_ptx::st_shared_u32(b1_saddr + off_s + q * 4u, 0u);
                }
            }
        }
        if (tid < kBN) {
            uint32_t sf0 = 0u, sf1 = 0u;
            if ((n_base + tid) < N) {
                const int64_t sf_off = static_cast<int64_t>(tid) * k_blocks_16 + k_sf_u32_off * 4;
                sf0 = sf_vec4
                    ? __ldg(reinterpret_cast<const uint32_t*>(sfb0_gmem + sf_off))
                    : (static_cast<uint32_t>(__ldg(sfb0_gmem + sf_off)) |
                       (static_cast<uint32_t>(__ldg(sfb0_gmem + sf_off + 1)) << 8) |
                       (static_cast<uint32_t>(__ldg(sfb0_gmem + sf_off + 2)) << 16) |
                       (static_cast<uint32_t>(__ldg(sfb0_gmem + sf_off + 3)) << 24));
                if constexpr (kIsFc1) {
                    sf1 = sf_vec4
                        ? __ldg(reinterpret_cast<const uint32_t*>(sfb1_gmem + sf_off))
                        : (static_cast<uint32_t>(__ldg(sfb1_gmem + sf_off)) |
                           (static_cast<uint32_t>(__ldg(sfb1_gmem + sf_off + 1)) << 8) |
                           (static_cast<uint32_t>(__ldg(sfb1_gmem + sf_off + 2)) << 16) |
                           (static_cast<uint32_t>(__ldg(sfb1_gmem + sf_off + 3)) << 24));
                }
            }
            qwen::moe_ptx::st_shared_u32(sfb0_saddr + static_cast<uint32_t>(tid * 4), sf0);
            if constexpr (kIsFc1) {
                qwen::moe_ptx::st_shared_u32(sfb1_saddr + static_cast<uint32_t>(tid * 4), sf1);
            }
        }
        if (b_vec16) return;
    }

    uint4 b0_pf, b1_pf;
    uint32_t sfb0_pf, sfb1_pf;
    sm120_nvfp4_prefetch_b_regs<kBN, kIsFc1>(
        b0_gmem, sfb0_gmem, b1_gmem, sfb1_gmem,
        n_base, N, k_stage, K, b_vec16, sf_vec4,
        b0_pf, b1_pf, sfb0_pf, sfb1_pf);
    sm120_nvfp4_store_b_regs<kBN, kIsFc1>(
        b0_saddr, sfb0_saddr, b1_saddr, sfb1_saddr,
        b0_pf, b1_pf, sfb0_pf, sfb1_pf);
}

template <int kWarpMAtoms, int kWarpNAtoms, bool kIsFc1>
__device__ __forceinline__ void sm120_nvfp4_compute_stage(
    uint32_t a_saddr,
    uint32_t sfa_saddr,
    uint32_t b0_saddr,
    uint32_t sfb0_saddr,
    uint32_t b1_saddr,
    uint32_t sfb1_saddr,
    int32_t m_warp,
    int32_t n_warp,
    float (&acc0)[kWarpMAtoms][kWarpNAtoms][4],
    float (&acc1)[kWarpMAtoms][kWarpNAtoms][4]
) {
    static_assert((kWarpNAtoms & 1) == 0, "kWarpNAtoms must be even for ldmatrix.x4 B loads");
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const int32_t mat_m = (mat_id & 1) << 3;
    const int32_t mat_k_bytes = (mat_id >> 1) << 4;
    const int32_t sfa_row_off = gid + ((lane & 1) << 3);

    uint32_t a[kWarpMAtoms][4];
    uint32_t sfa[kWarpMAtoms];
    #pragma unroll
    for (int ma = 0; ma < kWarpMAtoms; ++ma) {
        const int32_t m_atom = m_warp + ma * 16;
        const uint32_t a_ptr_saddr =
            a_saddr + static_cast<uint32_t>((m_atom + mat_m + row_in_mat) * kSm120Fp4TcStrideB + mat_k_bytes);
        qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(a[ma], a_ptr_saddr);
        sfa[ma] = qwen::moe_ptx::ld_shared_u32(sfa_saddr + static_cast<uint32_t>((m_atom + sfa_row_off) * 4));
    }

    const uint32_t b_col = static_cast<uint32_t>((mat_id & 1) << 4);
    if constexpr (kIsFc1) {
        const uint32_t b_base = (mat_id < 2) ? b0_saddr : b1_saddr;
        #pragma unroll
        for (int na = 0; na < kWarpNAtoms; ++na) {
            const int32_t n_ldm_row = n_warp + na * 8 + row_in_mat;
            const uint32_t b_ptr_saddr =
                b_base + static_cast<uint32_t>(n_ldm_row * kSm120Fp4TcStrideB) + b_col;
            uint32_t b01[4];
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(b01, b_ptr_saddr);
            const uint32_t n_sf_off = static_cast<uint32_t>((n_warp + na * 8 + gid) * 4);
            const uint32_t sfb0 = qwen::moe_ptx::ld_shared_u32(sfb0_saddr + n_sf_off);
            const uint32_t sfb1 = qwen::moe_ptx::ld_shared_u32(sfb1_saddr + n_sf_off);
            const uint32_t b0[2] = {b01[0], b01[1]};
            const uint32_t b1[2] = {b01[2], b01[3]};
            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                mma_m16n8k64_mxf4nvf4(acc0[ma][na], a[ma], b0, acc0[ma][na], sfa[ma], sfb0);
            }
            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                mma_m16n8k64_mxf4nvf4(acc1[ma][na], a[ma], b1, acc1[ma][na], sfa[ma], sfb1);
            }
        }
    } else {
        const int32_t b_mat_n = (mat_id >> 1) << 3;
        #pragma unroll
        for (int na = 0; na < kWarpNAtoms; na += 2) {
            const int32_t n_ldm_row = n_warp + na * 8 + b_mat_n + row_in_mat;
            const uint32_t b_ptr_saddr =
                b0_saddr + static_cast<uint32_t>(n_ldm_row * kSm120Fp4TcStrideB) + b_col;
            uint32_t bpair[4];
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(bpair, b_ptr_saddr);
            const uint32_t n_sf_off0 = static_cast<uint32_t>((n_warp + na * 8 + gid) * 4);
            const uint32_t n_sf_off1 = static_cast<uint32_t>((n_warp + (na + 1) * 8 + gid) * 4);
            const uint32_t sfb0 = qwen::moe_ptx::ld_shared_u32(sfb0_saddr + n_sf_off0);
            const uint32_t sfb1 = qwen::moe_ptx::ld_shared_u32(sfb0_saddr + n_sf_off1);
            const uint32_t b_even[2] = {bpair[0], bpair[1]};
            const uint32_t b_odd[2] = {bpair[2], bpair[3]};
            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                mma_m16n8k64_mxf4nvf4(acc0[ma][na], a[ma], b_even, acc0[ma][na], sfa[ma], sfb0);
            }
            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                mma_m16n8k64_mxf4nvf4(acc0[ma][na + 1], a[ma], b_odd, acc0[ma][na + 1], sfa[ma], sfb1);
            }
        }
    }
}

template <int kBM, int kBN, bool kIsFc1, typename WeightView, bool OutIsFp32 = false, bool kFuseQuantFc1 = false>
__global__ void __launch_bounds__(256, 2) moe_nvfp4_sm120_tc_gemm_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_bs,
    const float* __restrict__ a_gs,
    const float* __restrict__ grouped_rw,
    const int32_t* __restrict__ grouped_tok,
    const qwen::moe::QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    WeightView w_view,
    void* __restrict__ out_ptr,
    uint16_t* __restrict__ out_sq_bf16,
    int32_t N,
    int32_t K
) {
    static_assert(kBM == 32 || kBM == 64 || kBM == 128, "kBM must be 32, 64, or 128");
    static_assert(kBN == 64 || kBN == 128, "kBN must be 64 or 128");
    static_assert(!kIsFc1 || kBN == 64, "FC1 requires kBN == 64");
    static_assert(!kFuseQuantFc1 || kIsFc1, "kFuseQuantFc1 requires kIsFc1 == true");
    static_assert(moe_nvfp4_sm120_smem_bytes<kBM, kBN, kIsFc1>() <= 49152, "SMEM fits static 48 KiB limit");

    qwen::moe_ptx::pdl_wait();

    constexpr int32_t kWarpMAtoms = (kBM == 32) ? 1 : 2;
    constexpr int32_t kWarpsM = kBM / (16 * kWarpMAtoms); // 32->2, 64->2, 128->4
    constexpr int32_t kWarpsN = 8 / kWarpsM;               // 32->4, 64->4, 128->2
    constexpr int32_t kWarpCols = kBN / kWarpsN;
    constexpr int32_t kWarpNAtoms = kWarpCols / 8;

    __shared__ __align__(16) uint8_t smem_raw[moe_nvfp4_sm120_smem_bytes<kBM, kBN, kIsFc1>()];
    constexpr uint32_t kStageABytes = static_cast<uint32_t>(kBM) * kSm120Fp4TcStrideB;
    constexpr uint32_t kStageSfaBytes = static_cast<uint32_t>(kBM) * sizeof(uint32_t);
    constexpr uint32_t kStageBBytes = static_cast<uint32_t>(kBN) * kSm120Fp4TcStrideB;
    constexpr uint32_t kStageSfbBytes = static_cast<uint32_t>(kBN) * sizeof(uint32_t);

    constexpr uint32_t kOffA0 = 0u;
    constexpr uint32_t kOffSfa0 = 3u * kStageABytes;
    constexpr uint32_t kOffB0_0 = kOffSfa0 + 3u * kStageSfaBytes;
    constexpr uint32_t kOffSfb0_0 = kOffB0_0 + 3u * kStageBBytes;
    constexpr uint32_t kOffB1_0 = kOffSfb0_0 + 3u * kStageSfbBytes;
    constexpr uint32_t kOffSfb1_0 = kOffB1_0 + 3u * kStageBBytes;
    constexpr uint32_t kOffMeta = kIsFc1 ? (kOffSfb1_0 + 3u * kStageSfbBytes) : kOffB1_0;

    const uint32_t smem_base = qwen::moe_ptx::to_saddr(smem_raw);
    int32_t* s_tok = reinterpret_cast<int32_t*>(smem_raw + kOffMeta);
    float* s_row_gs = reinterpret_cast<float*>(smem_raw + kOffMeta + static_cast<size_t>(kBM) * sizeof(int32_t));

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_tiles = (N + kBN - 1) / kBN;
    const int32_t total_work = num_m_tiles * n_tiles;
    if (total_work <= 0) { qwen::moe_ptx::pdl_trigger(); return; }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp / kWarpsN;
    const int32_t warp_n = warp - warp_m * kWarpsN;
    const int32_t m_warp = warp_m * (16 * kWarpMAtoms);
    const int32_t n_warp = warp_n * kWarpCols;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t num_k_stages = K / kSm120Fp4TcBK;
    const int32_t k_bytes = K >> 1;
    const int32_t k_blocks_16 = K >> 4;
    const bool sfa_vec4 = ((k_blocks_16 & 3) == 0) && ((reinterpret_cast<uintptr_t>(a_bs) & 3u) == 0u);
    constexpr bool kUseCpAsyncB = std::is_same_v<WeightView, ContiguousNvfp4Weights>;

    // Thread-to-SMEM-slot mapping (disjoint across all 8 warps for A, B0/B1, and SFA/SFB0/SFB1):
    //   A:    tid < kBM*2          -> row = tid>>1, c16 = (tid&1)*16
    //   B0:   tid < kBN*2          -> row = tid>>1, c16 = (tid&1)*16
    //   B1:   kIsFc1 && tid >= 128 -> row = (tid-128)>>1, c16 = (tid&1)*16
    //   SFA:  tid < kBM            -> row = tid
    //   SFB0: 128 <= tid < 128+kBN -> row = tid - 128
    //   SFB1: kIsFc1 && tid >= 192 -> row = tid - 192
    const int32_t a_r = tid >> 1;
    const int32_t a_c16 = (tid & 1) << 4;
    const uint32_t a_s_off = static_cast<uint32_t>(a_r * kSm120Fp4TcStrideB + a_c16);
    const bool a_in_tile = (tid < kBM * 2);

    const bool b_is_b1 = kIsFc1 && (tid >= 128);
    const int32_t b_local_tid = b_is_b1 ? (tid - 128) : tid;
    const int32_t b_r = b_local_tid >> 1;
    const int32_t b_c16 = (b_local_tid & 1) << 4;
    const bool b_in_tile = kIsFc1 ? true : (tid < kBN * 2);
    const uint32_t b_smem_off = (b_is_b1 ? kOffB1_0 : kOffB0_0) +
                                static_cast<uint32_t>(b_r * kSm120Fp4TcStrideB + b_c16);

    const bool sf_is_a = (tid < kBM);
    const bool sf_is_b0 = (tid >= 128) && (tid < 128 + kBN);
    const bool sf_is_b1 = kIsFc1 && (tid >= 192);
    const int32_t sf_r = sf_is_a ? tid : (sf_is_b1 ? (tid - 192) : (tid - 128));
    const uint32_t sf_smem_off = (sf_is_a ? kOffSfa0 : (sf_is_b1 ? kOffSfb1_0 : kOffSfb0_0)) +
                                 static_cast<uint32_t>(sf_r * 4);
    const uint32_t sf_stage_stride = sf_is_a ? kStageSfaBytes : kStageSfbBytes;

    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x); work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        constexpr int32_t kSwizzleM = 4;
        const int32_t mg = work_idx / (kSwizzleM * n_tiles);
        const int32_t rem = work_idx - mg * (kSwizzleM * n_tiles);
        const int32_t m_group_len = min(kSwizzleM, num_m_tiles - mg * kSwizzleM);
        const int32_t n_tile_idx = rem / m_group_len;
        const int32_t m_tile_idx = mg * kSwizzleM + (rem - n_tile_idx * m_group_len);

        const qwen::moe::QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t m_cnt = min(tile.m_count, kBM);
        const int32_t n_base = n_tile_idx * kBN;

        const uint8_t* w_exp = w_view.expert_fp4(tile.expert);
        const uint8_t* sf_exp = w_view.expert_bs(tile.expert);
        const float* gs_exp = w_view.expert_gs(tile.expert);
        const float gs0 = __ldg(gs_exp);
        const float gs1 = kIsFc1 ? __ldg(gs_exp + 1) : 0.0f;

        if (tid < m_cnt) {
            const int32_t tok = grouped_tok[tile.m_start + tid];
            s_tok[tid] = tok;
            if constexpr (kIsFc1) {
                s_row_gs[tid] = __ldg(a_gs + tok);
            } else {
                s_row_gs[tid] = __ldg(a_gs + tile.m_start + tid) * __ldg(grouped_rw + tile.m_start + tid) * gs0;
            }
        }

        // Pre-zero any padded SMEM rows once per tile (avoids per-K-stage zero-fill overhead).
        const bool a_valid = a_in_tile && (a_r < m_cnt);
        const bool b_valid = b_in_tile && ((n_base + b_r) < N);
        const bool sfa_valid = sf_is_a && (tid < m_cnt);
        const bool sf_valid = kUseCpAsyncB
            ? (sfa_valid || ((sf_is_b0 || sf_is_b1) && ((n_base + sf_r) < N)))
            : sfa_valid;
        if (a_in_tile && !a_valid) {
            #pragma unroll
            for (uint32_t s = 0; s < 3u; ++s) {
                const uint32_t dst = smem_base + kOffA0 + s * kStageABytes + a_s_off;
                #pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) qwen::moe_ptx::st_shared_u32(dst + q * 4u, 0u);
            }
        }
        if (sf_is_a && !sfa_valid) {
            #pragma unroll
            for (uint32_t s = 0; s < 3u; ++s) {
                qwen::moe_ptx::st_shared_u32(smem_base + sf_smem_off + s * kStageSfaBytes, 0u);
            }
        }
        if constexpr (kUseCpAsyncB) {
            if (b_in_tile && !b_valid) {
                #pragma unroll
                for (uint32_t s = 0; s < 3u; ++s) {
                    const uint32_t dst = smem_base + b_smem_off + s * kStageBBytes;
                    #pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) qwen::moe_ptx::st_shared_u32(dst + q * 4u, 0u);
                }
            }
            if ((sf_is_b0 || sf_is_b1) && !sf_valid) {
                #pragma unroll
                for (uint32_t s = 0; s < 3u; ++s) {
                    qwen::moe_ptx::st_shared_u32(smem_base + sf_smem_off + s * kStageSfbBytes, 0u);
                }
            }
        }
        __syncthreads();

        const uint8_t* b0_gmem = w_exp + static_cast<int64_t>(n_base) * k_bytes;
        const uint8_t* sfb0_gmem = sf_exp + static_cast<int64_t>(n_base) * k_blocks_16;
        const uint8_t* b1_gmem = kIsFc1 ? (w_exp + static_cast<int64_t>(N + n_base) * k_bytes) : nullptr;
        const uint8_t* sfb1_gmem = kIsFc1 ? (sf_exp + static_cast<int64_t>(N + n_base) * k_blocks_16) : nullptr;
        const bool b_vec16 = ((k_bytes & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_exp) & 15u) == 0u);
        const bool sf_vec4 = ((k_blocks_16 & 3) == 0) &&
                             ((reinterpret_cast<uintptr_t>(sfb0_gmem) & 3u) == 0u) &&
                             (!kIsFc1 || ((reinterpret_cast<uintptr_t>(sfb1_gmem) & 3u) == 0u));

        // Precompute per-thread global row bases once per tile (1 A ptr, 1 B ptr, 1 SF ptr per thread).
        const uint8_t* a_src_base = nullptr;
        if (a_valid) {
            const int32_t src_row = kIsFc1 ? s_tok[a_r] : (tile.m_start + a_r);
            a_src_base = a_fp4 + static_cast<int64_t>(src_row) * k_bytes + a_c16;
        }
        const uint8_t* b_src_base = nullptr;
        if constexpr (kUseCpAsyncB) {
            if (b_valid) {
                const uint8_t* b_g = b_is_b1 ? b1_gmem : b0_gmem;
                b_src_base = b_g + static_cast<int64_t>(b_r) * k_bytes + b_c16;
            }
        }
        const uint8_t* sf_src_base = nullptr;
        const bool sf_is_vec4 = sf_is_a ? sfa_vec4 : sf_vec4;
        if (sf_valid) {
            if (sf_is_a) {
                const int32_t src_row = kIsFc1 ? s_tok[tid] : (tile.m_start + tid);
                sf_src_base = a_bs + static_cast<int64_t>(src_row) * k_blocks_16;
            } else if constexpr (kUseCpAsyncB) {
                const uint8_t* sfb_g = sf_is_b1 ? sfb1_gmem : sfb0_gmem;
                sf_src_base = sfb_g + static_cast<int64_t>(sf_r) * k_blocks_16;
            }
        }

        auto issue_stage_async = [&](uint32_t slot, int32_t k_stage) {
            const int32_t k_byte_off = k_stage * kSm120Fp4TcRowBytes;
            const int32_t k_sf_off = k_stage * 4;
            if (a_valid) {
                cp_async_16_l2_256b_saddr(
                    smem_base + kOffA0 + slot * kStageABytes + a_s_off,
                    a_src_base + k_byte_off);
            }
            if constexpr (kUseCpAsyncB) {
                if (b_valid) {
                    const uint32_t dst_b = smem_base + b_smem_off + slot * kStageBBytes;
                    if (b_vec16) {
                        cp_async_16_l2_256b_saddr(dst_b, b_src_base + k_byte_off);
                    } else {
                        const uint8_t* p = b_src_base + k_byte_off;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint8_t* pq = p + q * 4;
                            const uint32_t w = static_cast<uint32_t>(__ldg(pq)) |
                                               (static_cast<uint32_t>(__ldg(pq + 1)) << 8) |
                                               (static_cast<uint32_t>(__ldg(pq + 2)) << 16) |
                                               (static_cast<uint32_t>(__ldg(pq + 3)) << 24);
                            qwen::moe_ptx::st_shared_u32(dst_b + static_cast<uint32_t>(q * 4), w);
                        }
                    }
                }
            }
            if (sf_valid) {
                const uint32_t dst_sf = smem_base + sf_smem_off + slot * sf_stage_stride;
                if (sf_is_vec4) {
                    cp_async_4_saddr(dst_sf, sf_src_base + k_sf_off);
                } else {
                    const uint8_t* p = sf_src_base + k_sf_off;
                    const uint32_t sf4 = static_cast<uint32_t>(__ldg(p)) |
                                         (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
                                         (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
                                         (static_cast<uint32_t>(__ldg(p + 3)) << 24);
                    qwen::moe_ptx::st_shared_u32(dst_sf, sf4);
                }
            }
        };

        float acc0[kWarpMAtoms][kWarpNAtoms][4] = {};
        float acc1[kWarpMAtoms][kWarpNAtoms][4] = {};

        // Prologue: stage 0 and (if present) stage 1 into 3-stage ring buffer.
        issue_stage_async(0u, 0);
        if constexpr (!kUseCpAsyncB) {
            uint4 b0_p, b1_p;
            uint32_t sfb0_p = 0u, sfb1_p = 0u;
            sm120_nvfp4_prefetch_b_regs<kBN, kIsFc1>(
                b0_gmem, sfb0_gmem, b1_gmem, sfb1_gmem,
                n_base, N, 0, K, b_vec16, sf_vec4,
                b0_p, b1_p, sfb0_p, sfb1_p);
            sm120_nvfp4_store_b_regs<kBN, kIsFc1>(
                smem_base + kOffB0_0, smem_base + kOffSfb0_0,
                kIsFc1 ? (smem_base + kOffB1_0) : 0u, kIsFc1 ? (smem_base + kOffSfb1_0) : 0u,
                b0_p, b1_p, sfb0_p, sfb1_p);
        }
        qwen::moe_ptx::cp_async_commit();

        if (num_k_stages > 1) {
            issue_stage_async(1u, 1);
            if constexpr (!kUseCpAsyncB) {
                uint4 b0_p, b1_p;
                uint32_t sfb0_p = 0u, sfb1_p = 0u;
                sm120_nvfp4_prefetch_b_regs<kBN, kIsFc1>(
                    b0_gmem, sfb0_gmem, b1_gmem, sfb1_gmem,
                    n_base, N, 1, K, b_vec16, sf_vec4,
                    b0_p, b1_p, sfb0_p, sfb1_p);
                sm120_nvfp4_store_b_regs<kBN, kIsFc1>(
                    smem_base + kOffB0_0 + kStageBBytes, smem_base + kOffSfb0_0 + kStageSfbBytes,
                    kIsFc1 ? (smem_base + kOffB1_0 + kStageBBytes) : 0u,
                    kIsFc1 ? (smem_base + kOffSfb1_0 + kStageSfbBytes) : 0u,
                    b0_p, b1_p, sfb0_p, sfb1_p);
            }
            qwen::moe_ptx::cp_async_commit();
            qwen::moe_ptx::cp_async_wait<1>();
        } else {
            qwen::moe_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t cur = 0u;
        uint32_t pf = 2u;
        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            const int32_t pf_stage = stage + 2;
            const bool has_pf = (pf_stage < num_k_stages);

            uint4 b0_pf, b1_pf;
            uint32_t sfb0_pf = 0u, sfb1_pf = 0u;
            if (has_pf) {
                issue_stage_async(pf, pf_stage);
                if constexpr (!kUseCpAsyncB) {
                    sm120_nvfp4_prefetch_b_regs<kBN, kIsFc1>(
                        b0_gmem, sfb0_gmem, b1_gmem, sfb1_gmem,
                        n_base, N, pf_stage, K, b_vec16, sf_vec4,
                        b0_pf, b1_pf, sfb0_pf, sfb1_pf);
                }
                qwen::moe_ptx::cp_async_commit();
            }

            sm120_nvfp4_compute_stage<kWarpMAtoms, kWarpNAtoms, kIsFc1>(
                smem_base + kOffA0 + cur * kStageABytes,
                smem_base + kOffSfa0 + cur * kStageSfaBytes,
                smem_base + kOffB0_0 + cur * kStageBBytes,
                smem_base + kOffSfb0_0 + cur * kStageSfbBytes,
                kIsFc1 ? (smem_base + kOffB1_0 + cur * kStageBBytes) : 0u,
                kIsFc1 ? (smem_base + kOffSfb1_0 + cur * kStageSfbBytes) : 0u,
                m_warp, n_warp, acc0, acc1);

            if (has_pf) {
                if constexpr (!kUseCpAsyncB) {
                    sm120_nvfp4_store_b_regs<kBN, kIsFc1>(
                        smem_base + kOffB0_0 + pf * kStageBBytes,
                        smem_base + kOffSfb0_0 + pf * kStageSfbBytes,
                        kIsFc1 ? (smem_base + kOffB1_0 + pf * kStageBBytes) : 0u,
                        kIsFc1 ? (smem_base + kOffSfb1_0 + pf * kStageSfbBytes) : 0u,
                        b0_pf, b1_pf, sfb0_pf, sfb1_pf);
                }
                qwen::moe_ptx::cp_async_wait<1>();
                __syncthreads();
            } else if (stage + 1 < num_k_stages) {
                qwen::moe_ptx::cp_async_wait<0>();
                __syncthreads();
            }

            if (++cur == 3u) cur = 0u;
            if (++pf == 3u) pf = 0u;
        }

        // Epilogue
        if constexpr (kIsFc1 && kFuseQuantFc1) {
            static_assert((kWarpNAtoms & 1) == 0, "kFuseQuantFc1 requires even kWarpNAtoms (16-col blocks)");
            uint8_t* mid_fp4 = static_cast<uint8_t*>(out_ptr);
            const int32_t n_bytes = N >> 1;
            const int32_t n_blocks_16 = N >> 4;
            auto quant_and_store_16 = [&](int32_t r, int32_t kb, bool valid_col,
                                          float v0, float v1, float v2, float v3) {
                float blk_amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                blk_amax = fmaxf(blk_amax, __shfl_xor_sync(0xFFFFFFFFu, blk_amax, 1));
                blk_amax = fmaxf(blk_amax, __shfl_xor_sync(0xFFFFFFFFu, blk_amax, 2));

                const float s_q = round_f32_to_3mant(blk_amax * (1.0f / 6.0f));
                const float inv_s = (s_q > 0.0f) ? qwen::fa4_rcpf(s_q) : 0.0f;

                const uint32_t b_lo = static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v0 * inv_s, v1 * inv_s));
                const uint32_t b_hi = static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v2 * inv_s, v3 * inv_s));

                const uint32_t lo1 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 1);
                const uint32_t lo2 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 2);
                const uint32_t lo3 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 3);
                const uint32_t hi1 = __shfl_down_sync(0xFFFFFFFFu, b_hi, 1);
                const uint32_t hi2 = __shfl_down_sync(0xFFFFFFFFu, b_hi, 2);
                const uint32_t hi3 = __shfl_down_sync(0xFFFFFFFFu, b_hi, 3);

                if (tg == 0 && r < m_cnt && valid_col) {
                    const int64_t row_idx = static_cast<int64_t>(tile.m_start + r);
                    const uint32_t lo32 = b_lo | (lo1 << 8) | (lo2 << 16) | (lo3 << 24);
                    const uint32_t hi32 = b_hi | (hi1 << 8) | (hi2 << 16) | (hi3 << 24);
                    reinterpret_cast<uint2*>(mid_fp4 + row_idx * n_bytes)[kb] = make_uint2(lo32, hi32);
                    out_sq_bf16[row_idx * n_blocks_16 + kb] =
                        static_cast<uint16_t>(__float_as_uint(s_q) >> 16);
                }
            };

            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                const int32_t r0 = m_warp + ma * 16 + gid;
                const int32_t r1 = r0 + 8;
                const float rw0 = (r0 < m_cnt) ? s_row_gs[r0] : 0.0f;
                const float rw1 = (r1 < m_cnt) ? s_row_gs[r1] : 0.0f;
                const float g_sc0 = rw0 * gs0;
                const float u_sc0 = rw0 * gs1;
                const float g_sc1 = rw1 * gs0;
                const float u_sc1 = rw1 * gs1;
                #pragma unroll
                for (int na = 0; na < kWarpNAtoms; na += 2) {
                    const int32_t c_blk = n_base + n_warp + na * 8;
                    const int32_t kb = c_blk >> 4;
                    const bool valid_col = (c_blk < N);
                    const bool r0_ok = (r0 < m_cnt) && valid_col;
                    const bool r1_ok = (r1 < m_cnt) && valid_col;

                    quant_and_store_16(
                        r0, kb, valid_col,
                        r0_ok ? (qwen::silu(acc0[ma][na][0] * g_sc0) * (acc1[ma][na][0] * u_sc0)) : 0.0f,
                        r0_ok ? (qwen::silu(acc0[ma][na][1] * g_sc0) * (acc1[ma][na][1] * u_sc0)) : 0.0f,
                        r0_ok ? (qwen::silu(acc0[ma][na + 1][0] * g_sc0) * (acc1[ma][na + 1][0] * u_sc0)) : 0.0f,
                        r0_ok ? (qwen::silu(acc0[ma][na + 1][1] * g_sc0) * (acc1[ma][na + 1][1] * u_sc0)) : 0.0f);

                    quant_and_store_16(
                        r1, kb, valid_col,
                        r1_ok ? (qwen::silu(acc0[ma][na][2] * g_sc1) * (acc1[ma][na][2] * u_sc1)) : 0.0f,
                        r1_ok ? (qwen::silu(acc0[ma][na][3] * g_sc1) * (acc1[ma][na][3] * u_sc1)) : 0.0f,
                        r1_ok ? (qwen::silu(acc0[ma][na + 1][2] * g_sc1) * (acc1[ma][na + 1][2] * u_sc1)) : 0.0f,
                        r1_ok ? (qwen::silu(acc0[ma][na + 1][3] * g_sc1) * (acc1[ma][na + 1][3] * u_sc1)) : 0.0f);
                }
            }
        } else {
        (void)out_sq_bf16;
        #pragma unroll
        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t r0 = m_warp + ma * 16 + gid;
            const int32_t r1 = r0 + 8;
            const float rw0 = (r0 < m_cnt) ? s_row_gs[r0] : 0.0f;
            const float rw1 = (r1 < m_cnt) ? s_row_gs[r1] : 0.0f;
            #pragma unroll
            for (int na = 0; na < kWarpNAtoms; ++na) {
                const int32_t c0 = n_base + n_warp + na * 8 + tg * 2;
                const int32_t c1 = c0 + 1;
                if constexpr (kIsFc1) {
                    uint16_t* mid_bf16 = static_cast<uint16_t*>(out_ptr);
                    const float g_sc0 = rw0 * gs0;
                    const float u_sc0 = rw0 * gs1;
                    const float g_sc1 = rw1 * gs0;
                    const float u_sc1 = rw1 * gs1;
                    if (r0 < m_cnt && c0 < N) {
                        const int64_t row_off = static_cast<int64_t>(tile.m_start + r0) * N;
                        const float v0 = qwen::silu(acc0[ma][na][0] * g_sc0) * (acc1[ma][na][0] * u_sc0);
                        if (c1 < N) {
                            const float v1 = qwen::silu(acc0[ma][na][1] * g_sc0) * (acc1[ma][na][1] * u_sc0);
                            *reinterpret_cast<uint32_t*>(mid_bf16 + row_off + c0) = nvfp4_pack_bf16x2(v0, v1);
                        } else {
                            mid_bf16[row_off + c0] = qwen::f32_to_bf16(v0);
                        }
                    }
                    if (r1 < m_cnt && c0 < N) {
                        const int64_t row_off = static_cast<int64_t>(tile.m_start + r1) * N;
                        const float v0 = qwen::silu(acc0[ma][na][2] * g_sc1) * (acc1[ma][na][2] * u_sc1);
                        if (c1 < N) {
                            const float v1 = qwen::silu(acc0[ma][na][3] * g_sc1) * (acc1[ma][na][3] * u_sc1);
                            *reinterpret_cast<uint32_t*>(mid_bf16 + row_off + c0) = nvfp4_pack_bf16x2(v0, v1);
                        } else {
                            mid_bf16[row_off + c0] = qwen::f32_to_bf16(v0);
                        }
                    }
                } else {
                    const int64_t row_off0 = static_cast<int64_t>(tile.m_start + r0) * N;
                    const int64_t row_off1 = static_cast<int64_t>(tile.m_start + r1) * N;
                    if constexpr (OutIsFp32) {
                        float* g_out = static_cast<float*>(out_ptr);
                        if (r0 < m_cnt && c0 < N) {
                            const float v0 = acc0[ma][na][0] * rw0;
                            if (c1 < N) {
                                *reinterpret_cast<float2*>(g_out + row_off0 + c0) = make_float2(v0, acc0[ma][na][1] * rw0);
                            } else {
                                g_out[row_off0 + c0] = v0;
                            }
                        }
                        if (r1 < m_cnt && c0 < N) {
                            const float v0 = acc0[ma][na][2] * rw1;
                            if (c1 < N) {
                                *reinterpret_cast<float2*>(g_out + row_off1 + c0) = make_float2(v0, acc0[ma][na][3] * rw1);
                            } else {
                                g_out[row_off1 + c0] = v0;
                            }
                        }
                    } else {
                        uint16_t* g_out = static_cast<uint16_t*>(out_ptr);
                        if (r0 < m_cnt && c0 < N) {
                            const float v0 = acc0[ma][na][0] * rw0;
                            if (c1 < N) {
                                *reinterpret_cast<uint32_t*>(g_out + row_off0 + c0) =
                                    nvfp4_pack_bf16x2(v0, acc0[ma][na][1] * rw0);
                            } else {
                                g_out[row_off0 + c0] = qwen::f32_to_bf16(v0);
                            }
                        }
                        if (r1 < m_cnt && c0 < N) {
                            const float v0 = acc0[ma][na][2] * rw1;
                            if (c1 < N) {
                                *reinterpret_cast<uint32_t*>(g_out + row_off1 + c0) =
                                    nvfp4_pack_bf16x2(v0, acc0[ma][na][3] * rw1);
                            } else {
                                g_out[row_off1 + c0] = qwen::f32_to_bf16(v0);
                            }
                        }
                    }
                }
            }
        }
        }
        __syncthreads();
    }
    qwen::moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// Sprint 33 SM120a Native Block-Scaled FP4xFP4 Tensor-Core MoE Prefill (BK = 128)
// - Requires K % 128 == 0 (all Qwen4 layers: hidden=2048, inter=512, tests 256/128).
// - Zero-padding 64B-stride XOR-swizzled SMEM (moe_tc_swiz64_off) with 0 bank conflicts.
// - 2x fewer __syncthreads() & cp.async barriers (16 stages for K=2048, 4 for K=512),
//   2x more MMAs per barrier (32 MMAs/warp/stage on BM=128), cp.async.cg.16.L2::256B
//   for A/B0/B1, and cp.async.ca.8 for UE4M3 block scales.
// - Static SMEM <= 41.0 KiB across all configs (2 CTAs/SM on SM120a).
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kStages, bool kIsFc1>
constexpr size_t moe_nvfp4_sm120_bk128_smem_bytes() {
    constexpr size_t a_bytes = static_cast<size_t>(kStages) * static_cast<size_t>(kBM) * 64u;
    constexpr size_t sfa_bytes = static_cast<size_t>(kStages) * static_cast<size_t>(kBM) * 8u;
    constexpr size_t b0_bytes = static_cast<size_t>(kStages) * static_cast<size_t>(kBN) * 64u;
    constexpr size_t sfb0_bytes = static_cast<size_t>(kStages) * static_cast<size_t>(kBN) * 8u;
    constexpr size_t b1_bytes = kIsFc1 ? b0_bytes : 0u;
    constexpr size_t sfb1_bytes = kIsFc1 ? sfb0_bytes : 0u;
    constexpr size_t meta_bytes = static_cast<size_t>(kBM) * (sizeof(int32_t) + sizeof(float));
    return a_bytes + sfa_bytes + b0_bytes + sfb0_bytes + b1_bytes + sfb1_bytes + meta_bytes;
}

template <int kWarpMAtoms, int kWarpNAtoms, bool kIsFc1>
__device__ __forceinline__ void sm120_nvfp4_bk128_compute_stage(
    uint32_t a_saddr,
    uint32_t sfa_saddr,
    uint32_t b0_saddr,
    uint32_t sfb0_saddr,
    uint32_t b1_saddr,
    uint32_t sfb1_saddr,
    int32_t m_warp,
    int32_t n_warp,
    float (&acc0)[kWarpMAtoms][kWarpNAtoms][4],
    float (&acc1)[kWarpMAtoms][kWarpNAtoms][4]
) {
    static_assert((kWarpNAtoms & 1) == 0, "kWarpNAtoms must be even for ldmatrix.x4 B loads");
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const int32_t mat_m = (mat_id & 1) << 3;
    const int32_t mat_k_c = mat_id >> 1; // 0 or 1
    const int32_t sfa_row_off = gid + ((lane & 1) << 3);

    #pragma unroll
    for (int k_sub = 0; k_sub < 2; ++k_sub) {
        const int32_t c_chunk = (k_sub << 1) + mat_k_c;
        uint32_t a[kWarpMAtoms][4];
        uint32_t sfa[kWarpMAtoms];
        #pragma unroll
        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t m_atom = m_warp + ma * 16;
            const int32_t a_row = m_atom + mat_m + row_in_mat;
            qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                a[ma], a_saddr + moe_tc_swiz64_off(a_row, c_chunk));
            sfa[ma] = qwen::moe_ptx::ld_shared_u32(
                sfa_saddr + static_cast<uint32_t>((m_atom + sfa_row_off) * 8 + k_sub * 4));
        }

        if constexpr (kIsFc1) {
            const int32_t b_c_chunk = (k_sub << 1) + (mat_id & 1);
            const uint32_t b_base = (mat_id < 2) ? b0_saddr : b1_saddr;
            #pragma unroll
            for (int na = 0; na < kWarpNAtoms; ++na) {
                const int32_t n_ldm_row = n_warp + na * 8 + row_in_mat;
                uint32_t b01[4];
                qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                    b01, b_base + moe_tc_swiz64_off(n_ldm_row, b_c_chunk));
                const uint32_t n_sf_off = static_cast<uint32_t>((n_warp + na * 8 + gid) * 8 + k_sub * 4);
                const uint32_t sfb0 = qwen::moe_ptx::ld_shared_u32(sfb0_saddr + n_sf_off);
                const uint32_t sfb1 = qwen::moe_ptx::ld_shared_u32(sfb1_saddr + n_sf_off);
                const uint32_t b0[2] = {b01[0], b01[1]};
                const uint32_t b1[2] = {b01[2], b01[3]};
                #pragma unroll
                for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                    mma_m16n8k64_mxf4nvf4(acc0[ma][na], a[ma], b0, acc0[ma][na], sfa[ma], sfb0);
                }
                #pragma unroll
                for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                    mma_m16n8k64_mxf4nvf4(acc1[ma][na], a[ma], b1, acc1[ma][na], sfa[ma], sfb1);
                }
            }
        } else {
            #pragma unroll
            for (int na = 0; na < kWarpNAtoms; na += 2) {
                const int32_t n_atom = n_warp + na * 8;
                const int32_t b_row = n_atom + mat_m + row_in_mat;
                uint32_t b_quad[4];
                qwen::moe_ptx::ldmatrix_m8n8_x4_saddr(
                    b_quad, b0_saddr + moe_tc_swiz64_off(b_row, c_chunk));
                const uint32_t b_even[2] = {b_quad[0], b_quad[2]};
                const uint32_t b_odd[2] = {b_quad[1], b_quad[3]};
                const uint32_t sfb0 = qwen::moe_ptx::ld_shared_u32(
                    sfb0_saddr + static_cast<uint32_t>((n_atom + gid) * 8 + k_sub * 4));
                const uint32_t sfb1 = qwen::moe_ptx::ld_shared_u32(
                    sfb0_saddr + static_cast<uint32_t>((n_atom + 8 + gid) * 8 + k_sub * 4));
                #pragma unroll
                for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                    mma_m16n8k64_mxf4nvf4(acc0[ma][na], a[ma], b_even, acc0[ma][na], sfa[ma], sfb0);
                    mma_m16n8k64_mxf4nvf4(acc0[ma][na + 1], a[ma], b_odd, acc0[ma][na + 1], sfa[ma], sfb1);
                }
            }
        }
    }
}

template <int kBM, int kBN, int kStages, bool kIsFc1, typename WeightView, bool OutIsFp32 = false, bool kFuseQuantFc1 = false>
__global__ void __launch_bounds__(256, 2) moe_nvfp4_sm120_tc_gemm_bk128_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_bs,
    const float* __restrict__ a_gs,
    const float* __restrict__ grouped_rw,
    const int32_t* __restrict__ grouped_tok,
    const qwen::moe::QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    WeightView w_view,
    void* __restrict__ out_ptr,
    uint16_t* __restrict__ out_sq_bf16,
    int32_t N,
    int32_t K
) {
    static_assert(kBM == 32 || kBM == 64 || kBM == 128, "kBM must be 32, 64, or 128");
    static_assert(kBN == 64 || kBN == 128, "kBN must be 64 or 128");
    static_assert(kStages == 2 || kStages == 3, "kStages must be 2 or 3");
    static_assert(!kIsFc1 || kBN == 64, "FC1 requires kBN == 64");
    static_assert(!kFuseQuantFc1 || kIsFc1, "kFuseQuantFc1 requires kIsFc1 == true");
    static_assert(
        moe_nvfp4_sm120_bk128_smem_bytes<kBM, kBN, kStages, kIsFc1>() <= 49152,
        "moe_nvfp4_sm120_tc_gemm_bk128 SMEM exceeds static 48 KiB limit");

    qwen::moe_ptx::pdl_wait();

    constexpr int32_t kBK = 128;
    constexpr int32_t kRowBytes = 64;
    constexpr int32_t kSfBytes = 8;
    constexpr int32_t kWarpMAtoms = (kBM == 32) ? 1 : 2;
    constexpr int32_t kWarpsM = kBM / (16 * kWarpMAtoms);
    constexpr int32_t kWarpsN = 8 / kWarpsM;
    constexpr int32_t kWarpCols = kBN / kWarpsN;
    constexpr int32_t kWarpNAtoms = kWarpCols / 8;

    __shared__ __align__(16) uint8_t smem_raw[moe_nvfp4_sm120_bk128_smem_bytes<kBM, kBN, kStages, kIsFc1>()];
    constexpr uint32_t kStageABytes = static_cast<uint32_t>(kBM) * kRowBytes;
    constexpr uint32_t kStageSfaBytes = static_cast<uint32_t>(kBM) * kSfBytes;
    constexpr uint32_t kStageBBytes = static_cast<uint32_t>(kBN) * kRowBytes;
    constexpr uint32_t kStageSfbBytes = static_cast<uint32_t>(kBN) * kSfBytes;

    constexpr uint32_t kOffA0 = 0u;
    constexpr uint32_t kOffSfa0 = static_cast<uint32_t>(kStages) * kStageABytes;
    constexpr uint32_t kOffB0_0 = kOffSfa0 + static_cast<uint32_t>(kStages) * kStageSfaBytes;
    constexpr uint32_t kOffSfb0_0 = kOffB0_0 + static_cast<uint32_t>(kStages) * kStageBBytes;
    constexpr uint32_t kOffB1_0 = kOffSfb0_0 + static_cast<uint32_t>(kStages) * kStageSfbBytes;
    constexpr uint32_t kOffSfb1_0 = kOffB1_0 + static_cast<uint32_t>(kStages) * kStageBBytes;
    constexpr uint32_t kOffMeta = kIsFc1 ? (kOffSfb1_0 + static_cast<uint32_t>(kStages) * kStageSfbBytes) : kOffB1_0;

    const uint32_t smem_base = qwen::moe_ptx::to_saddr(smem_raw);
    int32_t* s_tok = reinterpret_cast<int32_t*>(smem_raw + kOffMeta);
    float* s_row_gs = reinterpret_cast<float*>(smem_raw + kOffMeta + static_cast<size_t>(kBM) * sizeof(int32_t));

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_tiles = (N + kBN - 1) / kBN;
    const int32_t total_work = num_m_tiles * n_tiles;
    if (total_work <= 0) { qwen::moe_ptx::pdl_trigger(); return; }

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
    const bool a_vec16 = ((k_bytes & 15) == 0) && ((reinterpret_cast<uintptr_t>(a_fp4) & 15u) == 0u);
    const bool sfa_vec8 = ((k_blocks_16 & 7) == 0) && ((reinterpret_cast<uintptr_t>(a_bs) & 7u) == 0u);
    constexpr bool kUseCpAsyncB = std::is_same_v<WeightView, ContiguousNvfp4Weights>;

    constexpr int32_t kAChunks = kBM * 4;
    constexpr int32_t kAIters = (kAChunks + 255) / 256; // 32->1, 64->1, 128->2
    constexpr int32_t kBChunks = kBN * 4;
    constexpr int32_t kBIters = (kBChunks + 255) / 256; // 64->1, 128->2

    const bool sf_is_a = (tid < kBM);
    const bool sf_is_b0 = (tid >= 128) && (tid < 128 + kBN);
    const bool sf_is_b1 = kIsFc1 && (tid >= 192);
    const int32_t sf_r = sf_is_a ? tid : (sf_is_b1 ? (tid - 192) : (tid - 128));
    const uint32_t sf_smem_off = (sf_is_a ? kOffSfa0 : (sf_is_b1 ? kOffSfb1_0 : kOffSfb0_0)) +
                                 static_cast<uint32_t>(sf_r * kSfBytes);
    const uint32_t sf_stage_stride = sf_is_a ? kStageSfaBytes : kStageSfbBytes;

    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x); work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        // MoE L2 tile swizzle: 2 M-tiles share weights when an expert spans >1 tile,
        // while keeping A hot across all n_tiles of each M-tile.
        constexpr int32_t kSwizzleM = 2;
        const int32_t mg = work_idx / (kSwizzleM * n_tiles);
        const int32_t rem = work_idx - mg * (kSwizzleM * n_tiles);
        const int32_t m_group_len = min(kSwizzleM, num_m_tiles - mg * kSwizzleM);
        const int32_t n_tile_idx = rem / m_group_len;
        const int32_t m_tile_idx = mg * kSwizzleM + (rem - n_tile_idx * m_group_len);

        const qwen::moe::QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t m_cnt = min(tile.m_count, kBM);
        const int32_t n_base = n_tile_idx * kBN;

        const uint8_t* w_exp = w_view.expert_fp4(tile.expert);
        const uint8_t* sf_exp = w_view.expert_bs(tile.expert);
        const float* gs_exp = w_view.expert_gs(tile.expert);
        const float gs0 = __ldg(gs_exp);
        const float gs1 = kIsFc1 ? __ldg(gs_exp + 1) : 0.0f;

        if (tid < m_cnt) {
            const int32_t tok = grouped_tok[tile.m_start + tid];
            s_tok[tid] = tok;
            if constexpr (kIsFc1) {
                s_row_gs[tid] = __ldg(a_gs + tok);
            } else {
                s_row_gs[tid] = __ldg(a_gs + tile.m_start + tid) * __ldg(grouped_rw + tile.m_start + tid) * gs0;
            }
        }

        uint32_t a_s_off[kAIters];
        bool a_valid[kAIters];
        #pragma unroll
        for (int iter = 0; iter < kAIters; ++iter) {
            const int32_t idx = tid + iter * 256;
            const bool in_tile = (kAChunks >= 256) || (idx < kAChunks);
            const int32_t r = idx >> 2;
            const int32_t c = idx & 3;
            a_s_off[iter] = in_tile ? moe_tc_swiz64_off(r, c) : 0u;
            a_valid[iter] = in_tile && (r < m_cnt);
            if (in_tile && !a_valid[iter]) {
                #pragma unroll
                for (uint32_t s = 0; s < static_cast<uint32_t>(kStages); ++s) {
                    const uint32_t dst = smem_base + kOffA0 + s * kStageABytes + a_s_off[iter];
                    #pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) qwen::moe_ptx::st_shared_u32(dst + q * 4u, 0u);
                }
            }
        }

        uint32_t b_s_off[kBIters];
        bool b_valid[kBIters];
        #pragma unroll
        for (int iter = 0; iter < kBIters; ++iter) {
            const int32_t idx = tid + iter * 256;
            const int32_t r = idx >> 2;
            const int32_t c = idx & 3;
            b_s_off[iter] = moe_tc_swiz64_off(r, c);
            b_valid[iter] = (n_base + r) < N;
            if (!b_valid[iter]) {
                #pragma unroll
                for (uint32_t s = 0; s < static_cast<uint32_t>(kStages); ++s) {
                    const uint32_t dst0 = smem_base + kOffB0_0 + s * kStageBBytes + b_s_off[iter];
                    #pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) qwen::moe_ptx::st_shared_u32(dst0 + q * 4u, 0u);
                    if constexpr (kIsFc1) {
                        const uint32_t dst1 = smem_base + kOffB1_0 + s * kStageBBytes + b_s_off[iter];
                        #pragma unroll
                        for (uint32_t q = 0; q < 4u; ++q) qwen::moe_ptx::st_shared_u32(dst1 + q * 4u, 0u);
                    }
                }
            }
        }

        const bool sfa_valid = sf_is_a && (tid < m_cnt);
        const bool sfb_valid = (sf_is_b0 || sf_is_b1) && ((n_base + sf_r) < N);
        if (sf_is_a && !sfa_valid) {
            #pragma unroll
            for (uint32_t s = 0; s < static_cast<uint32_t>(kStages); ++s) {
                const uint32_t dst = smem_base + sf_smem_off + s * kStageSfaBytes;
                qwen::moe_ptx::st_shared_u32(dst + 0u, 0u);
                qwen::moe_ptx::st_shared_u32(dst + 4u, 0u);
            }
        }
        if ((sf_is_b0 || sf_is_b1) && !sfb_valid) {
            #pragma unroll
            for (uint32_t s = 0; s < static_cast<uint32_t>(kStages); ++s) {
                const uint32_t dst = smem_base + sf_smem_off + s * kStageSfbBytes;
                qwen::moe_ptx::st_shared_u32(dst + 0u, 0u);
                qwen::moe_ptx::st_shared_u32(dst + 4u, 0u);
            }
        }
        __syncthreads();

        const uint8_t* b0_gmem = w_exp + static_cast<int64_t>(n_base) * k_bytes;
        const uint8_t* sfb0_gmem = sf_exp + static_cast<int64_t>(n_base) * k_blocks_16;
        const uint8_t* b1_gmem = kIsFc1 ? (w_exp + static_cast<int64_t>(N + n_base) * k_bytes) : nullptr;
        const uint8_t* sfb1_gmem = kIsFc1 ? (sf_exp + static_cast<int64_t>(N + n_base) * k_blocks_16) : nullptr;
        const bool b_vec16 = ((k_bytes & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_exp) & 15u) == 0u);
        const bool sfb_vec8 = ((k_blocks_16 & 7) == 0) &&
                              ((reinterpret_cast<uintptr_t>(sfb0_gmem) & 7u) == 0u) &&
                              (!kIsFc1 || ((reinterpret_cast<uintptr_t>(sfb1_gmem) & 7u) == 0u));

        const uint8_t* a_src_base[kAIters];
        #pragma unroll
        for (int iter = 0; iter < kAIters; ++iter) {
            a_src_base[iter] = nullptr;
            if (a_valid[iter]) {
                const int32_t idx = tid + iter * 256;
                const int32_t r = idx >> 2;
                const int32_t c = idx & 3;
                const int32_t src_row = kIsFc1 ? s_tok[r] : (tile.m_start + r);
                a_src_base[iter] = a_fp4 + static_cast<int64_t>(src_row) * k_bytes + (c << 4);
            }
        }

        const uint8_t* b0_src_base[kBIters];
        const uint8_t* b1_src_base[kIsFc1 ? kBIters : 1];
        #pragma unroll
        for (int iter = 0; iter < kBIters; ++iter) {
            b0_src_base[iter] = nullptr;
            if constexpr (kIsFc1) b1_src_base[iter] = nullptr;
            if (b_valid[iter]) {
                const int32_t idx = tid + iter * 256;
                const int32_t r = idx >> 2;
                const int32_t c = idx & 3;
                const int64_t row_off = static_cast<int64_t>(r) * k_bytes + (c << 4);
                b0_src_base[iter] = b0_gmem + row_off;
                if constexpr (kIsFc1) b1_src_base[iter] = b1_gmem + row_off;
            }
        }

        const uint8_t* sf_src_base = nullptr;
        const bool sf_valid = kUseCpAsyncB ? (sfa_valid || sfb_valid) : sfa_valid;
        const bool sf_is_vec8 = sf_is_a ? sfa_vec8 : sfb_vec8;
        if (sfa_valid) {
            const int32_t src_row = kIsFc1 ? s_tok[tid] : (tile.m_start + tid);
            sf_src_base = a_bs + static_cast<int64_t>(src_row) * k_blocks_16;
        } else if (sfb_valid) {
            const uint8_t* sfb_g = sf_is_b1 ? sfb1_gmem : sfb0_gmem;
            sf_src_base = sfb_g + static_cast<int64_t>(sf_r) * k_blocks_16;
        }

        auto issue_stage_async = [&](uint32_t slot, int32_t k_stage) {
            const int32_t k_byte_off = k_stage * kRowBytes;
            const int32_t k_sf_off = k_stage * kSfBytes;
            #pragma unroll
            for (int iter = 0; iter < kAIters; ++iter) {
                if (a_valid[iter]) {
                    const uint32_t dst_a = smem_base + kOffA0 + slot * kStageABytes + a_s_off[iter];
                    if (a_vec16) {
                        cp_async_16_l2_256b_saddr(dst_a, a_src_base[iter] + k_byte_off);
                    } else {
                        moe_load_unaligned_16b_to_smem(dst_a, a_src_base[iter] + k_byte_off);
                    }
                }
            }
            if constexpr (kUseCpAsyncB) {
                #pragma unroll
                for (int iter = 0; iter < kBIters; ++iter) {
                    if (b_valid[iter]) {
                        const uint32_t dst_b0 = smem_base + kOffB0_0 + slot * kStageBBytes + b_s_off[iter];
                        if (b_vec16) {
                            cp_async_16_l2_256b_saddr(dst_b0, b0_src_base[iter] + k_byte_off);
                            if constexpr (kIsFc1) {
                                const uint32_t dst_b1 = smem_base + kOffB1_0 + slot * kStageBBytes + b_s_off[iter];
                                cp_async_16_l2_256b_saddr(dst_b1, b1_src_base[iter] + k_byte_off);
                            }
                        } else {
                            moe_load_unaligned_16b_to_smem(dst_b0, b0_src_base[iter] + k_byte_off);
                            if constexpr (kIsFc1) {
                                const uint32_t dst_b1 = smem_base + kOffB1_0 + slot * kStageBBytes + b_s_off[iter];
                                moe_load_unaligned_16b_to_smem(dst_b1, b1_src_base[iter] + k_byte_off);
                            }
                        }
                    }
                }
            }
            if (sf_valid) {
                const uint32_t dst_sf = smem_base + sf_smem_off + slot * sf_stage_stride;
                if (sf_is_vec8) {
                    cp_async_8_saddr(dst_sf, sf_src_base + k_sf_off);
                } else {
                    moe_load_unaligned_8b_to_smem(dst_sf, sf_src_base + k_sf_off);
                }
            }
        };

        auto prefetch_b_regs = [&](int32_t k_stage,
                                   uint4 (&b0_pf)[kBIters],
                                   uint4 (&b1_pf)[kIsFc1 ? kBIters : 1],
                                   uint2& sfb_pf) {
            const int32_t k_byte_off = k_stage * kRowBytes;
            const int32_t k_sf_off = k_stage * kSfBytes;
            auto ld_u4 = [&](const uint8_t* p) -> uint4 {
                if (b_vec16) return qwen::ld_global_evict_first_uint4(p);
                uint32_t w[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint8_t* pq = p + q * 4;
                    w[q] = static_cast<uint32_t>(__ldg(pq)) |
                           (static_cast<uint32_t>(__ldg(pq + 1)) << 8) |
                           (static_cast<uint32_t>(__ldg(pq + 2)) << 16) |
                           (static_cast<uint32_t>(__ldg(pq + 3)) << 24);
                }
                return make_uint4(w[0], w[1], w[2], w[3]);
            };
            #pragma unroll
            for (int iter = 0; iter < kBIters; ++iter) {
                if (b_valid[iter]) {
                    b0_pf[iter] = ld_u4(b0_src_base[iter] + k_byte_off);
                    if constexpr (kIsFc1) b1_pf[iter] = ld_u4(b1_src_base[iter] + k_byte_off);
                }
            }
            if (sfb_valid) {
                const uint8_t* p = sf_src_base + k_sf_off;
                if (sfb_vec8) {
                    sfb_pf = __ldg(reinterpret_cast<const uint2*>(p));
                } else {
                    const uint32_t w0 = static_cast<uint32_t>(__ldg(p + 0)) |
                                        (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
                                        (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
                                        (static_cast<uint32_t>(__ldg(p + 3)) << 24);
                    const uint32_t w1 = static_cast<uint32_t>(__ldg(p + 4)) |
                                        (static_cast<uint32_t>(__ldg(p + 5)) << 8) |
                                        (static_cast<uint32_t>(__ldg(p + 6)) << 16) |
                                        (static_cast<uint32_t>(__ldg(p + 7)) << 24);
                    sfb_pf = make_uint2(w0, w1);
                }
            }
        };

        auto store_b_regs = [&](uint32_t slot,
                                const uint4 (&b0_pf)[kBIters],
                                const uint4 (&b1_pf)[kIsFc1 ? kBIters : 1],
                                uint2 sfb_pf) {
            #pragma unroll
            for (int iter = 0; iter < kBIters; ++iter) {
                if (b_valid[iter]) {
                    const uint32_t dst_b0 = smem_base + kOffB0_0 + slot * kStageBBytes + b_s_off[iter];
                    qwen::moe_ptx::st_shared_u32(dst_b0 + 0u, b0_pf[iter].x);
                    qwen::moe_ptx::st_shared_u32(dst_b0 + 4u, b0_pf[iter].y);
                    qwen::moe_ptx::st_shared_u32(dst_b0 + 8u, b0_pf[iter].z);
                    qwen::moe_ptx::st_shared_u32(dst_b0 + 12u, b0_pf[iter].w);
                    if constexpr (kIsFc1) {
                        const uint32_t dst_b1 = smem_base + kOffB1_0 + slot * kStageBBytes + b_s_off[iter];
                        qwen::moe_ptx::st_shared_u32(dst_b1 + 0u, b1_pf[iter].x);
                        qwen::moe_ptx::st_shared_u32(dst_b1 + 4u, b1_pf[iter].y);
                        qwen::moe_ptx::st_shared_u32(dst_b1 + 8u, b1_pf[iter].z);
                        qwen::moe_ptx::st_shared_u32(dst_b1 + 12u, b1_pf[iter].w);
                    }
                }
            }
            if (sfb_valid) {
                const uint32_t dst_sf = smem_base + sf_smem_off + slot * kStageSfbBytes;
                qwen::moe_ptx::st_shared_u32(dst_sf + 0u, sfb_pf.x);
                qwen::moe_ptx::st_shared_u32(dst_sf + 4u, sfb_pf.y);
            }
        };

        float acc0[kWarpMAtoms][kWarpNAtoms][4] = {};
        float acc1[kWarpMAtoms][kWarpNAtoms][4] = {};

        if constexpr (kStages == 2) {
            issue_stage_async(0u, 0);
            if constexpr (!kUseCpAsyncB) {
                uint4 b0_p[kBIters], b1_p[kIsFc1 ? kBIters : 1];
                uint2 sfb_p = make_uint2(0u, 0u);
                prefetch_b_regs(0, b0_p, b1_p, sfb_p);
                store_b_regs(0u, b0_p, b1_p, sfb_p);
            }
            qwen::moe_ptx::cp_async_commit();
            qwen::moe_ptx::cp_async_wait<0>();
            __syncthreads();

            uint32_t cur = 0u;
            for (int32_t stage = 0; stage < num_k_stages; ++stage) {
                const int32_t nxt_stage = stage + 1;
                const bool has_nxt = (nxt_stage < num_k_stages);
                const uint32_t nxt = cur ^ 1u;

                uint4 b0_pf[kBIters], b1_pf[kIsFc1 ? kBIters : 1];
                uint2 sfb_pf = make_uint2(0u, 0u);
                if (has_nxt) {
                    issue_stage_async(nxt, nxt_stage);
                    if constexpr (!kUseCpAsyncB) {
                        prefetch_b_regs(nxt_stage, b0_pf, b1_pf, sfb_pf);
                    }
                    qwen::moe_ptx::cp_async_commit();
                }

                sm120_nvfp4_bk128_compute_stage<kWarpMAtoms, kWarpNAtoms, kIsFc1>(
                    smem_base + kOffA0 + cur * kStageABytes,
                    smem_base + kOffSfa0 + cur * kStageSfaBytes,
                    smem_base + kOffB0_0 + cur * kStageBBytes,
                    smem_base + kOffSfb0_0 + cur * kStageSfbBytes,
                    kIsFc1 ? (smem_base + kOffB1_0 + cur * kStageBBytes) : 0u,
                    kIsFc1 ? (smem_base + kOffSfb1_0 + cur * kStageSfbBytes) : 0u,
                    m_warp, n_warp, acc0, acc1);

                if (has_nxt) {
                    if constexpr (!kUseCpAsyncB) {
                        store_b_regs(nxt, b0_pf, b1_pf, sfb_pf);
                    }
                    qwen::moe_ptx::cp_async_wait<0>();
                    __syncthreads();
                }
                cur = nxt;
            }
        } else {
            // 3-stage ring buffer
            issue_stage_async(0u, 0);
            if constexpr (!kUseCpAsyncB) {
                uint4 b0_p[kBIters], b1_p[kIsFc1 ? kBIters : 1];
                uint2 sfb_p = make_uint2(0u, 0u);
                prefetch_b_regs(0, b0_p, b1_p, sfb_p);
                store_b_regs(0u, b0_p, b1_p, sfb_p);
            }
            qwen::moe_ptx::cp_async_commit();

            if (num_k_stages > 1) {
                issue_stage_async(1u, 1);
                if constexpr (!kUseCpAsyncB) {
                    uint4 b0_p[kBIters], b1_p[kIsFc1 ? kBIters : 1];
                    uint2 sfb_p = make_uint2(0u, 0u);
                    prefetch_b_regs(1, b0_p, b1_p, sfb_p);
                    store_b_regs(1u, b0_p, b1_p, sfb_p);
                }
                qwen::moe_ptx::cp_async_commit();
                qwen::moe_ptx::cp_async_wait<1>();
            } else {
                qwen::moe_ptx::cp_async_wait<0>();
            }
            __syncthreads();

            uint32_t cur = 0u;
            uint32_t pf = 2u;
            for (int32_t stage = 0; stage < num_k_stages; ++stage) {
                const int32_t pf_stage = stage + 2;
                const bool has_pf = (pf_stage < num_k_stages);

                uint4 b0_pf[kBIters], b1_pf[kIsFc1 ? kBIters : 1];
                uint2 sfb_pf = make_uint2(0u, 0u);
                if (has_pf) {
                    issue_stage_async(pf, pf_stage);
                    if constexpr (!kUseCpAsyncB) {
                        prefetch_b_regs(pf_stage, b0_pf, b1_pf, sfb_pf);
                    }
                    qwen::moe_ptx::cp_async_commit();
                }

                sm120_nvfp4_bk128_compute_stage<kWarpMAtoms, kWarpNAtoms, kIsFc1>(
                    smem_base + kOffA0 + cur * kStageABytes,
                    smem_base + kOffSfa0 + cur * kStageSfaBytes,
                    smem_base + kOffB0_0 + cur * kStageBBytes,
                    smem_base + kOffSfb0_0 + cur * kStageSfbBytes,
                    kIsFc1 ? (smem_base + kOffB1_0 + cur * kStageBBytes) : 0u,
                    kIsFc1 ? (smem_base + kOffSfb1_0 + cur * kStageSfbBytes) : 0u,
                    m_warp, n_warp, acc0, acc1);

                if (has_pf) {
                    if constexpr (!kUseCpAsyncB) {
                        store_b_regs(pf, b0_pf, b1_pf, sfb_pf);
                    }
                    qwen::moe_ptx::cp_async_wait<1>();
                    __syncthreads();
                } else if (stage + 1 < num_k_stages) {
                    qwen::moe_ptx::cp_async_wait<0>();
                    __syncthreads();
                }

                if (++cur == 3u) cur = 0u;
                if (++pf == 3u) pf = 0u;
            }
        }

        // Epilogue
        if constexpr (kIsFc1 && kFuseQuantFc1) {
            static_assert((kWarpNAtoms & 1) == 0, "kFuseQuantFc1 requires even kWarpNAtoms (16-col blocks)");
            uint8_t* mid_fp4 = static_cast<uint8_t*>(out_ptr);
            const int32_t n_bytes = N >> 1;
            const int32_t n_blocks_16 = N >> 4;
            auto quant_and_store_16 = [&](int32_t r, int32_t kb, bool valid_col,
                                          float v0, float v1, float v2, float v3) {
                float blk_amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                blk_amax = fmaxf(blk_amax, __shfl_xor_sync(0xFFFFFFFFu, blk_amax, 1));
                blk_amax = fmaxf(blk_amax, __shfl_xor_sync(0xFFFFFFFFu, blk_amax, 2));

                const float s_q = round_f32_to_3mant(blk_amax * (1.0f / 6.0f));
                const float inv_s = (s_q > 0.0f) ? qwen::fa4_rcpf(s_q) : 0.0f;

                const uint32_t b_lo = static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v0 * inv_s, v1 * inv_s));
                const uint32_t b_hi = static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v2 * inv_s, v3 * inv_s));

                const uint32_t lo1 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 1);
                const uint32_t lo2 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 2);
                const uint32_t lo3 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 3);
                const uint32_t hi1 = __shfl_down_sync(0xFFFFFFFFu, b_hi, 1);
                const uint32_t hi2 = __shfl_down_sync(0xFFFFFFFFu, b_hi, 2);
                const uint32_t hi3 = __shfl_down_sync(0xFFFFFFFFu, b_hi, 3);

                if (tg == 0 && r < m_cnt && valid_col) {
                    const int64_t row_idx = static_cast<int64_t>(tile.m_start + r);
                    const uint32_t lo32 = b_lo | (lo1 << 8) | (lo2 << 16) | (lo3 << 24);
                    const uint32_t hi32 = b_hi | (hi1 << 8) | (hi2 << 16) | (hi3 << 24);
                    reinterpret_cast<uint2*>(mid_fp4 + row_idx * n_bytes)[kb] = make_uint2(lo32, hi32);
                    out_sq_bf16[row_idx * n_blocks_16 + kb] =
                        static_cast<uint16_t>(__float_as_uint(s_q) >> 16);
                }
            };

            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                const int32_t r0 = m_warp + ma * 16 + gid;
                const int32_t r1 = r0 + 8;
                const float rw0 = (r0 < m_cnt) ? s_row_gs[r0] : 0.0f;
                const float rw1 = (r1 < m_cnt) ? s_row_gs[r1] : 0.0f;
                const float g_sc0 = rw0 * gs0;
                const float u_sc0 = rw0 * gs1;
                const float g_sc1 = rw1 * gs0;
                const float u_sc1 = rw1 * gs1;
                #pragma unroll
                for (int na = 0; na < kWarpNAtoms; na += 2) {
                    const int32_t c_blk = n_base + n_warp + na * 8;
                    const int32_t kb = c_blk >> 4;
                    const bool valid_col = (c_blk < N);
                    const bool r0_ok = (r0 < m_cnt) && valid_col;
                    const bool r1_ok = (r1 < m_cnt) && valid_col;

                    quant_and_store_16(
                        r0, kb, valid_col,
                        r0_ok ? (qwen::silu(acc0[ma][na][0] * g_sc0) * (acc1[ma][na][0] * u_sc0)) : 0.0f,
                        r0_ok ? (qwen::silu(acc0[ma][na][1] * g_sc0) * (acc1[ma][na][1] * u_sc0)) : 0.0f,
                        r0_ok ? (qwen::silu(acc0[ma][na + 1][0] * g_sc0) * (acc1[ma][na + 1][0] * u_sc0)) : 0.0f,
                        r0_ok ? (qwen::silu(acc0[ma][na + 1][1] * g_sc0) * (acc1[ma][na + 1][1] * u_sc0)) : 0.0f);

                    quant_and_store_16(
                        r1, kb, valid_col,
                        r1_ok ? (qwen::silu(acc0[ma][na][2] * g_sc1) * (acc1[ma][na][2] * u_sc1)) : 0.0f,
                        r1_ok ? (qwen::silu(acc0[ma][na][3] * g_sc1) * (acc1[ma][na][3] * u_sc1)) : 0.0f,
                        r1_ok ? (qwen::silu(acc0[ma][na + 1][2] * g_sc1) * (acc1[ma][na + 1][2] * u_sc1)) : 0.0f,
                        r1_ok ? (qwen::silu(acc0[ma][na + 1][3] * g_sc1) * (acc1[ma][na + 1][3] * u_sc1)) : 0.0f);
                }
            }
        } else {
            (void)out_sq_bf16;
            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                const int32_t r0 = m_warp + ma * 16 + gid;
                const int32_t r1 = r0 + 8;
                const float rw0 = (r0 < m_cnt) ? s_row_gs[r0] : 0.0f;
                const float rw1 = (r1 < m_cnt) ? s_row_gs[r1] : 0.0f;
                #pragma unroll
                for (int na = 0; na < kWarpNAtoms; ++na) {
                    const int32_t c0 = n_base + n_warp + na * 8 + tg * 2;
                    const int32_t c1 = c0 + 1;
                    if constexpr (kIsFc1) {
                        uint16_t* mid_bf16 = static_cast<uint16_t*>(out_ptr);
                        const float g_sc0 = rw0 * gs0;
                        const float u_sc0 = rw0 * gs1;
                        const float g_sc1 = rw1 * gs0;
                        const float u_sc1 = rw1 * gs1;
                        if (r0 < m_cnt && c0 < N) {
                            const int64_t row_off = static_cast<int64_t>(tile.m_start + r0) * N;
                            const float v0 = qwen::silu(acc0[ma][na][0] * g_sc0) * (acc1[ma][na][0] * u_sc0);
                            if (c1 < N) {
                                const float v1 = qwen::silu(acc0[ma][na][1] * g_sc0) * (acc1[ma][na][1] * u_sc0);
                                *reinterpret_cast<uint32_t*>(mid_bf16 + row_off + c0) = nvfp4_pack_bf16x2(v0, v1);
                            } else {
                                mid_bf16[row_off + c0] = qwen::f32_to_bf16(v0);
                            }
                        }
                        if (r1 < m_cnt && c0 < N) {
                            const int64_t row_off = static_cast<int64_t>(tile.m_start + r1) * N;
                            const float v0 = qwen::silu(acc0[ma][na][2] * g_sc1) * (acc1[ma][na][2] * u_sc1);
                            if (c1 < N) {
                                const float v1 = qwen::silu(acc0[ma][na][3] * g_sc1) * (acc1[ma][na][3] * u_sc1);
                                *reinterpret_cast<uint32_t*>(mid_bf16 + row_off + c0) = nvfp4_pack_bf16x2(v0, v1);
                            } else {
                                mid_bf16[row_off + c0] = qwen::f32_to_bf16(v0);
                            }
                        }
                    } else {
                        const int64_t row_off0 = static_cast<int64_t>(tile.m_start + r0) * N;
                        const int64_t row_off1 = static_cast<int64_t>(tile.m_start + r1) * N;
                        if constexpr (OutIsFp32) {
                            float* g_out = static_cast<float*>(out_ptr);
                            if (r0 < m_cnt && c0 < N) {
                                const float v0 = acc0[ma][na][0] * rw0;
                                if (c1 < N) {
                                    *reinterpret_cast<float2*>(g_out + row_off0 + c0) = make_float2(v0, acc0[ma][na][1] * rw0);
                                } else {
                                    g_out[row_off0 + c0] = v0;
                                }
                            }
                            if (r1 < m_cnt && c0 < N) {
                                const float v0 = acc0[ma][na][2] * rw1;
                                if (c1 < N) {
                                    *reinterpret_cast<float2*>(g_out + row_off1 + c0) = make_float2(v0, acc0[ma][na][3] * rw1);
                                } else {
                                    g_out[row_off1 + c0] = v0;
                                }
                            }
                        } else {
                            uint16_t* g_out = static_cast<uint16_t*>(out_ptr);
                            if (r0 < m_cnt && c0 < N) {
                                const float v0 = acc0[ma][na][0] * rw0;
                                if (c1 < N) {
                                    *reinterpret_cast<uint32_t*>(g_out + row_off0 + c0) =
                                        nvfp4_pack_bf16x2(v0, acc0[ma][na][1] * rw0);
                                } else {
                                    g_out[row_off0 + c0] = qwen::f32_to_bf16(v0);
                                }
                            }
                            if (r1 < m_cnt && c0 < N) {
                                const float v0 = acc0[ma][na][2] * rw1;
                                if (c1 < N) {
                                    *reinterpret_cast<uint32_t*>(g_out + row_off1 + c0) =
                                        nvfp4_pack_bf16x2(v0, acc0[ma][na][3] * rw1);
                                } else {
                                    g_out[row_off1 + c0] = qwen::f32_to_bf16(v0);
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    qwen::moe_ptx::pdl_trigger();
}

// Coalesced scatter-combine reducing [total_pairs, hidden] grouped FC2 outputs -> [tokens, hidden].
// Eliminates scattered global atomicAdds and out_f32 memset + bf16 cast pass on sm_120a prefill.
// Grid: dim3(tokens), Block: dim3(256).
template <bool OutIsFp32>
__global__ void __launch_bounds__(256, 4) moe_nvfp4_scatter_combine_kernel(
    const void* __restrict__ grouped_out,
    const int32_t* __restrict__ slot_to_grouped,
    void* __restrict__ output,
    int32_t tokens,
    int32_t hidden,
    int32_t top_k
) {
    qwen::moe_ptx::pdl_wait();
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    if (tok >= tokens) { qwen::moe_ptx::pdl_trigger(); return; }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t* tok_slots = slot_to_grouped + static_cast<int64_t>(tok) * top_k;

    __shared__ int32_t s_gslot[32];
    if (top_k <= 32) {
        if (tid < top_k) s_gslot[tid] = tok_slots[tid];
        __syncthreads();
    }

    if constexpr (!OutIsFp32) {
        const uint16_t* g_bf16 = static_cast<const uint16_t*>(grouped_out);
        uint16_t* out_bf16 = static_cast<uint16_t*>(output) + static_cast<int64_t>(tok) * hidden;
        const bool vec8 = ((hidden & 7) == 0) &&
            (((reinterpret_cast<uintptr_t>(g_bf16) | reinterpret_cast<uintptr_t>(out_bf16)) & 15u) == 0u);
        if (vec8 && top_k <= 32) {
            const int32_t hidden8 = hidden >> 3;
            const uint4* g4 = reinterpret_cast<const uint4*>(g_bf16);
            uint4* out4 = reinterpret_cast<uint4*>(out_bf16);
            auto accum_u4 = [](float (&acc)[8], uint4 v) {
                acc[0] += __uint_as_float(v.x << 16);
                acc[1] += __uint_as_float(v.x & 0xFFFF0000u);
                acc[2] += __uint_as_float(v.y << 16);
                acc[3] += __uint_as_float(v.y & 0xFFFF0000u);
                acc[4] += __uint_as_float(v.z << 16);
                acc[5] += __uint_as_float(v.z & 0xFFFF0000u);
                acc[6] += __uint_as_float(v.w << 16);
                acc[7] += __uint_as_float(v.w & 0xFFFF0000u);
            };
            if (top_k == 8) {
                int64_t off[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int32_t gs = s_gslot[k];
                    off[k] = (gs >= 0) ? (static_cast<int64_t>(gs) * hidden8) : -1ll;
                }
                for (int32_t c8 = tid; c8 < hidden8; c8 += 256) {
                    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (off[k] >= 0) {
                            const uint4 v = qwen::ld_global_evict_first_uint4(g4 + off[k] + c8);
                            accum_u4(acc, v);
                        }
                    }
                    out4[c8] = make_uint4(
                        nvfp4_pack_bf16x2(acc[0], acc[1]),
                        nvfp4_pack_bf16x2(acc[2], acc[3]),
                        nvfp4_pack_bf16x2(acc[4], acc[5]),
                        nvfp4_pack_bf16x2(acc[6], acc[7]));
                }
                qwen::moe_ptx::pdl_trigger();
                return;
            }
            for (int32_t c8 = tid; c8 < hidden8; c8 += 256) {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int32_t k = 0; k < top_k; ++k) {
                    const int32_t gs = s_gslot[k];
                    if (gs < 0) continue;
                    const uint4 v = qwen::ld_global_evict_first_uint4(g4 + static_cast<int64_t>(gs) * hidden8 + c8);
                    accum_u4(acc, v);
                }
                out4[c8] = make_uint4(
                    nvfp4_pack_bf16x2(acc[0], acc[1]),
                    nvfp4_pack_bf16x2(acc[2], acc[3]),
                    nvfp4_pack_bf16x2(acc[4], acc[5]),
                    nvfp4_pack_bf16x2(acc[6], acc[7]));
            }
            qwen::moe_ptx::pdl_trigger();
            return;
        }
        for (int32_t col = tid; col < hidden; col += 256) {
            float acc = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t gs = (top_k <= 32) ? s_gslot[k] : tok_slots[k];
                if (gs >= 0) acc += qwen::bf16_to_f32(__ldg(g_bf16 + static_cast<int64_t>(gs) * hidden + col));
            }
            out_bf16[col] = qwen::f32_to_bf16(acc);
        }
    } else {
        const float* g_f32 = static_cast<const float*>(grouped_out);
        float* out_f32 = static_cast<float*>(output) + static_cast<int64_t>(tok) * hidden;
        const bool vec4 = ((hidden & 3) == 0) &&
            (((reinterpret_cast<uintptr_t>(g_f32) | reinterpret_cast<uintptr_t>(out_f32)) & 15u) == 0u);
        if (vec4 && top_k <= 32) {
            const int32_t hidden4 = hidden >> 2;
            const float4* g4 = reinterpret_cast<const float4*>(g_f32);
            float4* out4 = reinterpret_cast<float4*>(out_f32);
            for (int32_t c4 = tid; c4 < hidden4; c4 += 256) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int32_t k = 0; k < top_k; ++k) {
                    const int32_t gs = s_gslot[k];
                    if (gs < 0) continue;
                    const float4 v = __ldg(g4 + static_cast<int64_t>(gs) * hidden4 + c4);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
                out4[c4] = acc;
            }
            qwen::moe_ptx::pdl_trigger();
            return;
        }
        for (int32_t col = tid; col < hidden; col += 256) {
            float acc = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t gs = (top_k <= 32) ? s_gslot[k] : tok_slots[k];
                if (gs >= 0) acc += __ldg(g_f32 + static_cast<int64_t>(gs) * hidden + col);
            }
            out_f32[col] = acc;
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// Fused 2-Kernel NVFP4 Shared Expert Decode (tokens <= 16, hidden/inter % 16 == 0)
// ---------------------------------------------------------------------------

// Kernel 1: Fused NVFP4 gate_proj + up_proj + SiLU(gate)*up + shared_gate_scale.
//   - Block (gridDim.x - 1) computes gate_scales[m] = sigmoid(dot(x[m], shared_gate_weight)).
//   - MaxM == 1: Grid (inter + 1), Block 64 (2 warps), 1 col/CTA, loads x via __ldg (zero activation SMEM).
//   - MaxM > 1: Grid ((inter + kWarps - 1) / kWarps + 1), Block kWarps * 32 (4 warps = 128 threads),
//     1 col/warp (4 cols/CTA -> 129 CTAs = 1 wave on 188 SMs, 4x less SMEM staging, 100% active warps,
//     kChunk=2048 for MaxM<=8 -> 36 KiB static SMEM & single __syncthreads(), 2-stage pipelined weights,
//     hoisted E2M1 decode reused across all tokens, zero inter-warp SMEM reduction).
template <int MaxM, int kWarps = (MaxM == 1 ? 2 : 4)>
__global__ void __launch_bounds__(kWarps * 32) shared_expert_nvfp4_decode_fc1_swiglu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ gate_up_fp4,
    const uint8_t* __restrict__ gate_up_bs,
    const float* __restrict__ gate_up_gs,
    const uint16_t* __restrict__ shared_gate_weight,
    uint16_t* __restrict__ mid_bf16,
    float* __restrict__ gate_scales,
    int32_t tokens,
    int32_t hidden,
    int32_t inter
) {
    qwen::moe_ptx::pdl_wait();
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    if (static_cast<int32_t>(blockIdx.x) == static_cast<int32_t>(gridDim.x) - 1) {
        for (int32_t m = warp; m < tokens; m += kWarps) {
            const uint16_t* x_row = x_bf16 + static_cast<int64_t>(m) * hidden;
            float dot = 0.0f;
            for (int32_t k = lane * 8; k < hidden; k += 256) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + k));
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(shared_gate_weight + k));
                uint16_t xa[8], wa[8];
                std::memcpy(xa, &xv, 16);
                std::memcpy(wa, &wv, 16);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(qwen::bf16_to_f32(xa[j]), qwen::bf16_to_f32(wa[j]), dot);
                }
            }
            dot = qwen::moe_ptx::warp_sum(dot);
            if (lane == 0) gate_scales[m] = qwen::sigmoid(dot);
        }
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    const int32_t hidden_bytes = hidden >> 1;
    const int32_t k_blocks_16 = hidden >> 4;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();
    const bool base_vec16 = ((hidden & 31) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate_up_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gate_up_bs) & 1u) == 0u);

    if constexpr (MaxM == 1) {
        const int32_t col = static_cast<int32_t>(blockIdx.x);
        if (col >= inter) { qwen::moe_ptx::pdl_trigger(); return; }

        const uint8_t* gw_row = gate_up_fp4 + static_cast<int64_t>(col) * hidden_bytes;
        const uint8_t* uw_row = gate_up_fp4 + static_cast<int64_t>(inter + col) * hidden_bytes;
        const uint8_t* gbs_row = gate_up_bs + static_cast<int64_t>(col) * k_blocks_16;
        const uint8_t* ubs_row = gate_up_bs + static_cast<int64_t>(inter + col) * k_blocks_16;
        const float g_gs = __ldg(gate_up_gs + col);
        const float u_gs = __ldg(gate_up_gs + inter + col);

        __shared__ float s_red[2][2];
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        if (base_vec16) {
            const int32_t k_blocks_32 = hidden >> 5;
            for (int32_t kb2 = tid; kb2 < k_blocks_32; kb2 += 64) {
                const uint4 gw_v = ld_nvfp4_uint4_pol<true>(gw_row + (kb2 << 4), pol);
                const uint4 uw_v = ld_nvfp4_uint4_pol<true>(uw_row + (kb2 << 4), pol);
                const uint16_t gsf2 = __ldg(reinterpret_cast<const uint16_t*>(gbs_row + (kb2 << 1)));
                const uint16_t usf2 = __ldg(reinterpret_cast<const uint16_t*>(ubs_row + (kb2 << 1)));
                const float2 gs_f = e4m3x2_to_f32x2(gsf2);
                const float2 us_f = e4m3x2_to_f32x2(usf2);

                uint32_t x_h2[8];
                load_bf16_16_as_h2_div32(x_bf16 + (kb2 << 5), x_h2);
                nvfp4_dot16_hfma2_regs(gw_v.x, gw_v.y, gs_f.x * 32.0f, x_h2, g_acc);
                nvfp4_dot16_hfma2_regs(uw_v.x, uw_v.y, us_f.x * 32.0f, x_h2, u_acc);

                load_bf16_16_as_h2_div32(x_bf16 + (kb2 << 5) + 16, x_h2);
                nvfp4_dot16_hfma2_regs(gw_v.z, gw_v.w, gs_f.y * 32.0f, x_h2, g_acc);
                nvfp4_dot16_hfma2_regs(uw_v.z, uw_v.w, us_f.y * 32.0f, x_h2, u_acc);
            }
        } else {
            for (int32_t kb = tid; kb < k_blocks_16; kb += 64) {
                const uint64_t gw8 = ld_nvfp4_u64_pol<true>(gw_row + (kb << 3), pol);
                const uint64_t uw8 = ld_nvfp4_u64_pol<true>(uw_row + (kb << 3), pol);
                const float gsf = e4m3_to_f32(__ldg(gbs_row + kb)) * 32.0f;
                const float usf = e4m3_to_f32(__ldg(ubs_row + kb)) * 32.0f;
                uint32_t x_h2[8];
                load_bf16_16_as_h2_div32(x_bf16 + (kb << 4), x_h2);
                nvfp4_dot16_hfma2_regs(static_cast<uint32_t>(gw8), static_cast<uint32_t>(gw8 >> 32), gsf, x_h2, g_acc);
                nvfp4_dot16_hfma2_regs(static_cast<uint32_t>(uw8), static_cast<uint32_t>(uw8 >> 32), usf, x_h2, u_acc);
            }
        }
        g_acc = qwen::moe_ptx::warp_sum(g_acc);
        u_acc = qwen::moe_ptx::warp_sum(u_acc);
        if (lane == 0) {
            s_red[0][warp] = g_acc;
            s_red[1][warp] = u_acc;
        }
        __syncthreads();
        if (tid == 0) {
            const float g = (s_red[0][0] + s_red[0][1]) * g_gs;
            const float u = (s_red[1][0] + s_red[1][1]) * u_gs;
            mid_bf16[col] = qwen::f32_to_bf16(qwen::silu(g) * u);
        }
    } else {
        constexpr int32_t kThreads = kWarps * 32;
        constexpr int32_t kChunk = (MaxM <= 8) ? 2048 : 1024;
        constexpr int32_t kSmemRowStride = nvfp4_pad72_elems(kChunk);
        static_assert(
            static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) <= 49152,
            "shared_expert_nvfp4_decode_fc1_swiglu_kernel static SMEM exceeds 48 KiB");
        __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];

        const int32_t col = static_cast<int32_t>(blockIdx.x) * kWarps + warp;
        const bool valid_col = (col < inter);
        const uint8_t* gw_row = valid_col ? (gate_up_fp4 + static_cast<int64_t>(col) * hidden_bytes) : nullptr;
        const uint8_t* uw_row = valid_col ? (gate_up_fp4 + static_cast<int64_t>(inter + col) * hidden_bytes) : nullptr;
        const uint8_t* gbs_row = valid_col ? (gate_up_bs + static_cast<int64_t>(col) * k_blocks_16) : nullptr;
        const uint8_t* ubs_row = valid_col ? (gate_up_bs + static_cast<int64_t>(inter + col) * k_blocks_16) : nullptr;

        float g_acc[MaxM];
        float u_acc[MaxM];
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            g_acc[m] = 0.0f;
            u_acc[m] = 0.0f;
        }

        for (int32_t k_base = 0; k_base < hidden; k_base += kChunk) {
            const int32_t k_rem = min(kChunk, hidden - k_base);
            const int32_t n8 = k_rem >> 3;
            const int32_t total_v = tokens * n8;
            if (n8 == 256) {
                for (int32_t idx = tid; idx < total_v; idx += kThreads) {
                    const int32_t m = idx >> 8;
                    const int32_t v = idx & 255;
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        x_bf16 + static_cast<int64_t>(m) * hidden + k_base);
                    const uint4 raw = __ldg(src4 + v);
                    uint32_t d[4];
                    bf16_u4_to_h2x4_div32(raw, d);
                    *reinterpret_cast<uint4*>(s_x[m] + nvfp4_pad72_idx(v << 3)) =
                        make_uint4(d[0], d[1], d[2], d[3]);
                }
            } else if (n8 == 128) {
                for (int32_t idx = tid; idx < total_v; idx += kThreads) {
                    const int32_t m = idx >> 7;
                    const int32_t v = idx & 127;
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        x_bf16 + static_cast<int64_t>(m) * hidden + k_base);
                    const uint4 raw = __ldg(src4 + v);
                    uint32_t d[4];
                    bf16_u4_to_h2x4_div32(raw, d);
                    *reinterpret_cast<uint4*>(s_x[m] + nvfp4_pad72_idx(v << 3)) =
                        make_uint4(d[0], d[1], d[2], d[3]);
                }
            } else {
                for (int32_t idx = tid; idx < total_v; idx += kThreads) {
                    const int32_t m = idx / n8;
                    const int32_t v = idx - m * n8;
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        x_bf16 + static_cast<int64_t>(m) * hidden + k_base);
                    const uint4 raw = __ldg(src4 + v);
                    uint32_t d[4];
                    bf16_u4_to_h2x4_div32(raw, d);
                    *reinterpret_cast<uint4*>(s_x[m] + nvfp4_pad72_idx(v << 3)) =
                        make_uint4(d[0], d[1], d[2], d[3]);
                }
            }
            __syncthreads();

            if (valid_col) {
                const uint8_t* gw_c = gw_row + (k_base >> 1);
                const uint8_t* uw_c = uw_row + (k_base >> 1);
                const uint8_t* gbs_c = gbs_row + (k_base >> 4);
                const uint8_t* ubs_c = ubs_row + (k_base >> 4);
                if (base_vec16 && ((k_rem & 31) == 0)) {
                    const int32_t k_rem_blocks32 = k_rem >> 5;
                    if (lane < k_rem_blocks32) {
                        uint4 gw_cur = ld_nvfp4_uint4_pol<true>(gw_c + (lane << 4), pol);
                        uint4 uw_cur = ld_nvfp4_uint4_pol<true>(uw_c + (lane << 4), pol);
                        uint16_t gsf2_cur = __ldg(reinterpret_cast<const uint16_t*>(gbs_c + (lane << 1)));
                        uint16_t usf2_cur = __ldg(reinterpret_cast<const uint16_t*>(ubs_c + (lane << 1)));

                        for (int32_t kb2 = lane; kb2 < k_rem_blocks32; kb2 += 32) {
                            const int32_t kb2_nxt = kb2 + 32;
                            const bool has_nxt = (kb2_nxt < k_rem_blocks32);
                            uint4 gw_nxt = make_uint4(0u, 0u, 0u, 0u);
                            uint4 uw_nxt = make_uint4(0u, 0u, 0u, 0u);
                            uint16_t gsf2_nxt = 0u, usf2_nxt = 0u;
                            if (has_nxt) {
                                gw_nxt = ld_nvfp4_uint4_pol<true>(gw_c + (kb2_nxt << 4), pol);
                                uw_nxt = ld_nvfp4_uint4_pol<true>(uw_c + (kb2_nxt << 4), pol);
                                gsf2_nxt = __ldg(reinterpret_cast<const uint16_t*>(gbs_c + (kb2_nxt << 1)));
                                usf2_nxt = __ldg(reinterpret_cast<const uint16_t*>(ubs_c + (kb2_nxt << 1)));
                            }

                            const float2 gs_f = e4m3x2_to_f32x2(gsf2_cur);
                            const float2 us_f = e4m3x2_to_f32x2(usf2_cur);
                            const int32_t smem_off0 = nvfp4_pad72_idx(kb2 << 5);

                            uint32_t gw_h2[8], uw_h2[8];
                            nvfp4_decode16_to_h2(gw_cur.x, gw_cur.y, gw_h2);
                            nvfp4_decode16_to_h2(uw_cur.x, uw_cur.y, uw_h2);
                            const float gsx = gs_f.x * 32.0f;
                            const float usx = us_f.x * 32.0f;
                            #pragma unroll
                            for (int m = 0; m < MaxM; ++m) {
                                if (m < tokens) {
                                    uint32_t x_h2[8];
                                    load_x16_h2_smem(s_x[m] + smem_off0, x_h2);
                                    nvfp4_h2_dot16_regs(gw_h2, gsx, x_h2, g_acc[m]);
                                    nvfp4_h2_dot16_regs(uw_h2, usx, x_h2, u_acc[m]);
                                }
                            }

                            nvfp4_decode16_to_h2(gw_cur.z, gw_cur.w, gw_h2);
                            nvfp4_decode16_to_h2(uw_cur.z, uw_cur.w, uw_h2);
                            const float gsy = gs_f.y * 32.0f;
                            const float usy = us_f.y * 32.0f;
                            #pragma unroll
                            for (int m = 0; m < MaxM; ++m) {
                                if (m < tokens) {
                                    uint32_t x_h2[8];
                                    load_x16_h2_smem(s_x[m] + smem_off0 + 16, x_h2);
                                    nvfp4_h2_dot16_regs(gw_h2, gsy, x_h2, g_acc[m]);
                                    nvfp4_h2_dot16_regs(uw_h2, usy, x_h2, u_acc[m]);
                                }
                            }

                            if (has_nxt) {
                                gw_cur = gw_nxt;
                                uw_cur = uw_nxt;
                                gsf2_cur = gsf2_nxt;
                                usf2_cur = usf2_nxt;
                            }
                        }
                    }
                } else {
                    const int32_t k_rem_blocks16 = k_rem >> 4;
                    for (int32_t kb = lane; kb < k_rem_blocks16; kb += 32) {
                        const uint64_t gw8 = ld_nvfp4_u64_pol<true>(gw_c + (kb << 3), pol);
                        const uint64_t uw8 = ld_nvfp4_u64_pol<true>(uw_c + (kb << 3), pol);
                        const float gsf = e4m3_to_f32(__ldg(gbs_c + kb)) * 32.0f;
                        const float usf = e4m3_to_f32(__ldg(ubs_c + kb)) * 32.0f;
                        const int32_t smem_off = nvfp4_pad72_idx(kb << 4);
                        uint32_t gw_h2[8], uw_h2[8];
                        nvfp4_decode16_to_h2(static_cast<uint32_t>(gw8), static_cast<uint32_t>(gw8 >> 32), gw_h2);
                        nvfp4_decode16_to_h2(static_cast<uint32_t>(uw8), static_cast<uint32_t>(uw8 >> 32), uw_h2);
                        #pragma unroll
                        for (int m = 0; m < MaxM; ++m) {
                            if (m < tokens) {
                                uint32_t x_h2[8];
                                load_x16_h2_smem(s_x[m] + smem_off, x_h2);
                                nvfp4_h2_dot16_regs(gw_h2, gsf, x_h2, g_acc[m]);
                                nvfp4_h2_dot16_regs(uw_h2, usf, x_h2, u_acc[m]);
                            }
                        }
                    }
                }
            }
            if ((k_base + kChunk) < hidden) __syncthreads();
        }

        if (valid_col) {
            const float g_gs = __ldg(gate_up_gs + col);
            const float u_gs = __ldg(gate_up_gs + inter + col);
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < tokens) {
                    const float g = qwen::moe_ptx::warp_sum(g_acc[m]) * g_gs;
                    const float u = qwen::moe_ptx::warp_sum(u_acc[m]) * u_gs;
                    if (lane == 0) {
                        mid_bf16[static_cast<int64_t>(m) * inter + col] = qwen::f32_to_bf16(qwen::silu(g) * u);
                    }
                }
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// Kernel 2: Fused NVFP4 down_proj + gate_scale + optional output accumulate.
// Grid: ((hidden + kWarps*2*kRowsPerHalfWarp - 1) / (kWarps*2*kRowsPerHalfWarp)) blocks, Block: kWarps * 32.
//   - MaxM == 1 (kWarps=2, kRowsPerHalfWarp=1): 4 rows/CTA -> 512 CTAs, zero SMEM, zero __syncthreads.
//   - MaxM > 1 (kWarps=4, kRowsPerHalfWarp=2): 16 rows/CTA -> 128 CTAs (1 wave on 188 SMs),
//     flattened 128-thread SMEM staging (4x less staging), hoisted E2M1 decode + 2x x_h2 reuse across rows,
//     epilogue-loaded scales, and 32-bit packed BF16x2 stores.
template <int kWarps, int MaxM, bool AddToOutput, int kRowsPerHalfWarp = 1>
__global__ void __launch_bounds__(kWarps * 32) shared_expert_nvfp4_decode_down_kernel(
    const uint16_t* __restrict__ mid_bf16,
    const uint8_t* __restrict__ down_fp4,
    const uint8_t* __restrict__ down_bs,
    const float* __restrict__ down_gs,
    const float* __restrict__ gate_scales,
    uint16_t* __restrict__ out_bf16,
    int32_t tokens,
    int32_t hidden,
    int32_t inter
) {
    qwen::moe_ptx::pdl_wait();
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t hw_id = tid >> 4;
    const int32_t lane16 = tid & 15;

    const int32_t inter_bytes = inter >> 1;
    const int32_t k_blocks_16 = inter >> 4;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();
    const bool base_vec16 = ((inter & 31) == 0) &&
        ((reinterpret_cast<uintptr_t>(down_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(down_bs) & 1u) == 0u);

    if constexpr (MaxM == 1) {
        const int32_t row = static_cast<int32_t>(blockIdx.x) * (kWarps * 2) + hw_id;
        float acc = 0.0f;
        float scale_out = 0.0f;
        if (row < hidden) {
            scale_out = __ldg(down_gs + row) * __ldg(gate_scales);
            const uint8_t* w_row = down_fp4 + static_cast<int64_t>(row) * inter_bytes;
            const uint8_t* bs_row = down_bs + static_cast<int64_t>(row) * k_blocks_16;
            if (base_vec16) {
                const int32_t k_blocks_32 = inter >> 5;
                for (int32_t kb2 = lane16; kb2 < k_blocks_32; kb2 += 16) {
                    const uint4 w_v = ld_nvfp4_uint4_pol<true>(w_row + (kb2 << 4), pol);
                    const uint16_t sf2 = __ldg(reinterpret_cast<const uint16_t*>(bs_row + (kb2 << 1)));
                    const float2 sf = e4m3x2_to_f32x2(sf2);

                    uint32_t x_h2[8];
                    load_bf16_16_as_h2_div32(mid_bf16 + (kb2 << 5), x_h2);
                    nvfp4_dot16_hfma2_regs(w_v.x, w_v.y, sf.x * 32.0f, x_h2, acc);

                    load_bf16_16_as_h2_div32(mid_bf16 + (kb2 << 5) + 16, x_h2);
                    nvfp4_dot16_hfma2_regs(w_v.z, w_v.w, sf.y * 32.0f, x_h2, acc);
                }
            } else {
                for (int32_t kb = lane16; kb < k_blocks_16; kb += 16) {
                    const uint64_t w8 = ld_nvfp4_u64_pol<true>(w_row + (kb << 3), pol);
                    const float sf = e4m3_to_f32(__ldg(bs_row + kb)) * 32.0f;
                    uint32_t x_h2[8];
                    load_bf16_16_as_h2_div32(mid_bf16 + (kb << 4), x_h2);
                    nvfp4_dot16_hfma2_regs(static_cast<uint32_t>(w8), static_cast<uint32_t>(w8 >> 32), sf, x_h2, acc);
                }
            }
        }
        acc = half_warp_sum(acc);
        if (row < hidden && lane16 == 0) {
            const float val = acc * scale_out;
            if constexpr (AddToOutput) {
                out_bf16[row] = qwen::f32_to_bf16(qwen::bf16_to_f32(out_bf16[row]) + val);
            } else {
                out_bf16[row] = qwen::f32_to_bf16(val);
            }
        }
    } else {
        constexpr int32_t kThreads = kWarps * 32;
        constexpr int32_t kChunk = 512;
        constexpr int32_t kSmemRowStride = nvfp4_pad72_elems(kChunk);
        static_assert(
            static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) <= 49152,
            "shared_expert_nvfp4_decode_down_kernel static SMEM exceeds 48 KiB");
        __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];

        constexpr int32_t kRowsPerCta = kWarps * 2 * kRowsPerHalfWarp;
        const int32_t row0 = static_cast<int32_t>(blockIdx.x) * kRowsPerCta + hw_id * kRowsPerHalfWarp;
        const uint8_t* w_rows[kRowsPerHalfWarp];
        const uint8_t* bs_rows[kRowsPerHalfWarp];
        float acc[kRowsPerHalfWarp][MaxM];
        #pragma unroll
        for (int r = 0; r < kRowsPerHalfWarp; ++r) {
            const int32_t row = row0 + r;
            w_rows[r] = (row < hidden) ? (down_fp4 + static_cast<int64_t>(row) * inter_bytes) : nullptr;
            bs_rows[r] = (row < hidden) ? (down_bs + static_cast<int64_t>(row) * k_blocks_16) : nullptr;
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) acc[r][m] = 0.0f;
        }

        for (int32_t k_base = 0; k_base < inter; k_base += kChunk) {
            const int32_t k_rem = min(kChunk, inter - k_base);
            const int32_t n8 = k_rem >> 3;
            const int32_t total_v = tokens * n8;
            if (n8 == 64) {
                for (int32_t idx = tid; idx < total_v; idx += kThreads) {
                    const int32_t m = idx >> 6;
                    const int32_t v = idx & 63;
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        mid_bf16 + static_cast<int64_t>(m) * inter + k_base);
                    const uint4 raw = __ldg(src4 + v);
                    uint32_t d[4];
                    bf16_u4_to_h2x4_div32(raw, d);
                    *reinterpret_cast<uint4*>(s_x[m] + nvfp4_pad72_idx(v << 3)) =
                        make_uint4(d[0], d[1], d[2], d[3]);
                }
            } else {
                for (int32_t idx = tid; idx < total_v; idx += kThreads) {
                    const int32_t m = idx / n8;
                    const int32_t v = idx - m * n8;
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        mid_bf16 + static_cast<int64_t>(m) * inter + k_base);
                    const uint4 raw = __ldg(src4 + v);
                    uint32_t d[4];
                    bf16_u4_to_h2x4_div32(raw, d);
                    *reinterpret_cast<uint4*>(s_x[m] + nvfp4_pad72_idx(v << 3)) =
                        make_uint4(d[0], d[1], d[2], d[3]);
                }
            }
            __syncthreads();

            if (row0 < hidden) {
                const int64_t w_kb_off = static_cast<int64_t>(k_base >> 1);
                const int64_t bs_kb_off = static_cast<int64_t>(k_base >> 4);
                if (base_vec16 && ((k_rem & 31) == 0)) {
                    const int32_t k_rem_blocks32 = k_rem >> 5;
                    for (int32_t kb2 = lane16; kb2 < k_rem_blocks32; kb2 += 16) {
                        uint4 w_v[kRowsPerHalfWarp];
                        uint16_t sf2[kRowsPerHalfWarp];
                        #pragma unroll
                        for (int r = 0; r < kRowsPerHalfWarp; ++r) {
                            if (w_rows[r]) {
                                w_v[r] = ld_nvfp4_uint4_pol<true>(w_rows[r] + w_kb_off + (kb2 << 4), pol);
                                sf2[r] = __ldg(reinterpret_cast<const uint16_t*>(bs_rows[r] + bs_kb_off + (kb2 << 1)));
                            } else {
                                w_v[r] = make_uint4(0u, 0u, 0u, 0u);
                                sf2[r] = 0u;
                            }
                        }

                        float2 sf[kRowsPerHalfWarp];
                        #pragma unroll
                        for (int r = 0; r < kRowsPerHalfWarp; ++r) {
                            sf[r] = w_rows[r] ? e4m3x2_to_f32x2(sf2[r]) : make_float2(0.0f, 0.0f);
                        }

                        const int32_t smem_off0 = nvfp4_pad72_idx(kb2 << 5);
                        uint32_t w_h2[kRowsPerHalfWarp][8];
                        #pragma unroll
                        for (int r = 0; r < kRowsPerHalfWarp; ++r) {
                            if (w_rows[r]) nvfp4_decode16_to_h2(w_v[r].x, w_v[r].y, w_h2[r]);
                        }
                        #pragma unroll
                        for (int m = 0; m < MaxM; ++m) {
                            if (m < tokens) {
                                uint32_t x_h2[8];
                                load_x16_h2_smem(s_x[m] + smem_off0, x_h2);
                                #pragma unroll
                                for (int r = 0; r < kRowsPerHalfWarp; ++r) {
                                    if (w_rows[r]) nvfp4_h2_dot16_regs(w_h2[r], sf[r].x * 32.0f, x_h2, acc[r][m]);
                                }
                            }
                        }

                        #pragma unroll
                        for (int r = 0; r < kRowsPerHalfWarp; ++r) {
                            if (w_rows[r]) nvfp4_decode16_to_h2(w_v[r].z, w_v[r].w, w_h2[r]);
                        }
                        #pragma unroll
                        for (int m = 0; m < MaxM; ++m) {
                            if (m < tokens) {
                                uint32_t x_h2[8];
                                load_x16_h2_smem(s_x[m] + smem_off0 + 16, x_h2);
                                #pragma unroll
                                for (int r = 0; r < kRowsPerHalfWarp; ++r) {
                                    if (w_rows[r]) nvfp4_h2_dot16_regs(w_h2[r], sf[r].y * 32.0f, x_h2, acc[r][m]);
                                }
                            }
                        }
                    }
                } else {
                    const int32_t k_rem_blocks16 = k_rem >> 4;
                    for (int32_t kb = lane16; kb < k_rem_blocks16; kb += 16) {
                        uint32_t w_h2[kRowsPerHalfWarp][8];
                        float sf[kRowsPerHalfWarp];
                        #pragma unroll
                        for (int r = 0; r < kRowsPerHalfWarp; ++r) {
                            if (w_rows[r]) {
                                const uint64_t w8 = ld_nvfp4_u64_pol<true>(w_rows[r] + w_kb_off + (kb << 3), pol);
                                sf[r] = e4m3_to_f32(__ldg(bs_rows[r] + bs_kb_off + kb)) * 32.0f;
                                nvfp4_decode16_to_h2(static_cast<uint32_t>(w8), static_cast<uint32_t>(w8 >> 32), w_h2[r]);
                            } else {
                                sf[r] = 0.0f;
                            }
                        }
                        const int32_t smem_off = nvfp4_pad72_idx(kb << 4);
                        #pragma unroll
                        for (int m = 0; m < MaxM; ++m) {
                            if (m < tokens) {
                                uint32_t x_h2[8];
                                load_x16_h2_smem(s_x[m] + smem_off, x_h2);
                                #pragma unroll
                                for (int r = 0; r < kRowsPerHalfWarp; ++r) {
                                    if (w_rows[r]) nvfp4_h2_dot16_regs(w_h2[r], sf[r], x_h2, acc[r][m]);
                                }
                            }
                        }
                    }
                }
            }
            if ((k_base + kChunk) < inter) __syncthreads();
        }

        float row_gs[kRowsPerHalfWarp];
        #pragma unroll
        for (int r = 0; r < kRowsPerHalfWarp; ++r) {
            row_gs[r] = (lane16 == 0 && row0 + r < hidden) ? __ldg(down_gs + row0 + r) : 0.0f;
        }
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < tokens) {
                float v[kRowsPerHalfWarp];
                #pragma unroll
                for (int r = 0; r < kRowsPerHalfWarp; ++r) {
                    v[r] = half_warp_sum(acc[r][m]);
                }
                if (lane16 == 0 && row0 < hidden) {
                    const float g_sc = __ldg(gate_scales + m);
                    uint16_t* dst = out_bf16 + static_cast<int64_t>(m) * hidden + row0;
                    if constexpr (kRowsPerHalfWarp == 2) {
                        if (row0 + 1 < hidden && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u)) {
                            const float val0 = v[0] * (g_sc * row_gs[0]);
                            const float val1 = v[1] * (g_sc * row_gs[1]);
                            if constexpr (AddToOutput) {
                                const uint32_t old2 = *reinterpret_cast<const uint32_t*>(dst);
                                const uint16_t b0 = qwen::f32_to_bf16(
                                    qwen::bf16_to_f32(static_cast<uint16_t>(old2 & 0xFFFFu)) + val0);
                                const uint16_t b1 = qwen::f32_to_bf16(
                                    qwen::bf16_to_f32(static_cast<uint16_t>(old2 >> 16)) + val1);
                                *reinterpret_cast<uint32_t*>(dst) =
                                    static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                            } else {
                                const uint16_t b0 = qwen::f32_to_bf16(val0);
                                const uint16_t b1 = qwen::f32_to_bf16(val1);
                                *reinterpret_cast<uint32_t*>(dst) =
                                    static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                            }
                        } else {
                            #pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                if (row0 + r < hidden) {
                                    const float val = v[r] * (g_sc * row_gs[r]);
                                    if constexpr (AddToOutput) {
                                        dst[r] = qwen::f32_to_bf16(qwen::bf16_to_f32(dst[r]) + val);
                                    } else {
                                        dst[r] = qwen::f32_to_bf16(val);
                                    }
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < kRowsPerHalfWarp; ++r) {
                            if (row0 + r < hidden) {
                                const float val = v[r] * (g_sc * row_gs[r]);
                                if constexpr (AddToOutput) {
                                    dst[r] = qwen::f32_to_bf16(qwen::bf16_to_f32(dst[r]) + val);
                                } else {
                                    dst[r] = qwen::f32_to_bf16(val);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// SM120a FP16 Tensor-Core shared expert NVFP4 kernels (5 <= tokens <= 32,
// hidden % 128 == 0, inter % 128 == 0, 16B-aligned weights).
// Self-contained helpers (qwen_moe_nvfp4.cuh is included before
// qwen_dense_nvfp4.cuh in qwen_gemm_moe.cpp).
//
// - shared_expert_nvfp4_f16tc_fc1_swiglu_kernel:
//     MaxM=8, hidden<=2048 stages persistent sA[8][2056] (32.1 KiB <= 48 KiB)
//     ONCE with zero in-loop __syncthreads(); MaxM=16 or hidden>2048 uses
//     2-stage streaming sA[2][MaxM][kBK+8]. Computes gate (8 cols) + up
//     (8 cols) on the SAME sA + fused SwiGLU -> mid_bf16, plus 1 CTA/m-tile
//     for scalar gate_proj sigmoid(dot(x, shared_gate_weight)) -> gate_scales.
// - shared_expert_nvfp4_f16tc_down_kernel:
//     inter<=512 stages persistent sA[MaxM][520] (8.3 / 16.6 KiB <= 48 KiB)
//     ONCE with zero in-loop __syncthreads(), overlaps chunk-0 weight fetch
//     with FC1 tail via PDL, multiplies by down_gs[c] * gate_scales[t], and
//     optionally accumulates into BF16 output via 32-bit packed stores.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t nvfp4_bf16x2_to_fp16x2_clamped(uint32_t bf2) {
    const float f0 = fmaxf(-65504.0f, fminf(65504.0f, __uint_as_float((bf2 & 0xFFFFu) << 16)));
    const float f1 = fmaxf(-65504.0f, fminf(65504.0f, __uint_as_float(bf2 & 0xFFFF0000u)));
    const __half2 h2 = __floats2half2_rn(f0, f1);
    uint32_t out;
    std::memcpy(&out, &h2, sizeof(out));
    return out;
}

template <int32_t kThreads, int32_t kRowStride, bool UseLdg = true>
__device__ __forceinline__ void nvfp4_stage_bf16_to_f16_smem(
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
    auto load_u4 = [&](const uint4* p) -> uint4 {
        if constexpr (UseLdg) {
            return __ldg(p);
        } else {
            return *p;
        }
    };
    if (n8 == 256) {
        for (int32_t idx = tid; idx < total_u4; idx += kThreads) {
            const int32_t t = idx >> 8;
            const int32_t c8 = idx & 255;
            const uint4 raw = load_u4(reinterpret_cast<const uint4*>(
                x_bf16 + static_cast<int64_t>(t) * K + k_base + (c8 << 3)));
            const uint4 conv = make_uint4(
                nvfp4_bf16x2_to_fp16x2_clamped(raw.x),
                nvfp4_bf16x2_to_fp16x2_clamped(raw.y),
                nvfp4_bf16x2_to_fp16x2_clamped(raw.z),
                nvfp4_bf16x2_to_fp16x2_clamped(raw.w));
            *reinterpret_cast<uint4*>(sA_base + t * kRowStride + (c8 << 3)) = conv;
        }
    } else if (n8 == 64) {
        for (int32_t idx = tid; idx < total_u4; idx += kThreads) {
            const int32_t t = idx >> 6;
            const int32_t c8 = idx & 63;
            const uint4 raw = load_u4(reinterpret_cast<const uint4*>(
                x_bf16 + static_cast<int64_t>(t) * K + k_base + (c8 << 3)));
            const uint4 conv = make_uint4(
                nvfp4_bf16x2_to_fp16x2_clamped(raw.x),
                nvfp4_bf16x2_to_fp16x2_clamped(raw.y),
                nvfp4_bf16x2_to_fp16x2_clamped(raw.z),
                nvfp4_bf16x2_to_fp16x2_clamped(raw.w));
            *reinterpret_cast<uint4*>(sA_base + t * kRowStride + (c8 << 3)) = conv;
        }
    } else {
        for (int32_t idx = tid; idx < total_u4; idx += kThreads) {
            const int32_t t = idx / n8;
            const int32_t c8 = idx - t * n8;
            const uint4 raw = load_u4(reinterpret_cast<const uint4*>(
                x_bf16 + static_cast<int64_t>(t) * K + k_base + (c8 << 3)));
            const uint4 conv = make_uint4(
                nvfp4_bf16x2_to_fp16x2_clamped(raw.x),
                nvfp4_bf16x2_to_fp16x2_clamped(raw.y),
                nvfp4_bf16x2_to_fp16x2_clamped(raw.z),
                nvfp4_bf16x2_to_fp16x2_clamped(raw.w));
            *reinterpret_cast<uint4*>(sA_base + t * kRowStride + (c8 << 3)) = conv;
        }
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
    const float2 sf_f2 = e4m3x2_to_f32x2(static_cast<uint16_t>(bss));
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
    const float2 f0 = e2m1_decode_pair(static_cast<uint8_t>(p0));
    const float2 f1 = e2m1_decode_pair(static_cast<uint8_t>(p1));
    const float2 f2 = e2m1_decode_pair(static_cast<uint8_t>(p2));
    const float2 f3 = e2m1_decode_pair(static_cast<uint8_t>(p3));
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

template <int32_t MaxM, int32_t kWarpN, int32_t kWarpK, bool PersistentA>
__global__ void __launch_bounds__(128) shared_expert_nvfp4_f16tc_fc1_swiglu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ gate_up_fp4,
    const uint8_t* __restrict__ gate_up_bs,
    const float* __restrict__ gate_up_gs,
    const uint16_t* __restrict__ shared_gate_weight,
    uint16_t* __restrict__ mid_bf16,
    float* __restrict__ gate_scales,
    int32_t tokens,
    int32_t hidden,
    int32_t inter
) {
    static_assert(kWarpN * kWarpK == 4, "shared_expert_nvfp4_f16tc_fc1_swiglu_kernel uses 4 warps");
    static_assert(MaxM == 8 || MaxM == 16, "MaxM must be 8 or 16");
    constexpr int32_t kBK = kWarpK * 128;
    constexpr int32_t kMaxPersistK = 2048;
    constexpr int32_t kRowStride = PersistentA ? (kMaxPersistK + 8) : (kBK + 8);
    constexpr int32_t kBN = kWarpN * 8;
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");

    struct PersistA {
        uint16_t sA[MaxM][kRowStride];
        alignas(16) uint16_t sZero[8];
    };
    struct StreamA {
        uint16_t sA[2][MaxM][kRowStride];
        alignas(16) uint16_t sZero[8];
    };
    union alignas(16) SharedBuf {
        std::conditional_t<PersistentA, PersistA, StreamA> a;
        float s_red[kWarpN][kWarpK][2][MaxM][8];
    };
    static_assert(sizeof(SharedBuf) <= 49152, "shared_expert_nvfp4_f16tc_fc1_swiglu_kernel SMEM exceeds 48 KiB");
    __shared__ SharedBuf smem;

    qwen::moe_ptx::pdl_wait();

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * MaxM;
    const int32_t m_tile = min(MaxM, tokens - m_base);
    if (m_tile <= 0) {
        qwen::moe_ptx::pdl_trigger();
        return;
    }
    const uint16_t* x_tile = x_bf16 + static_cast<int64_t>(m_base) * hidden;

    if (static_cast<int32_t>(blockIdx.x) == static_cast<int32_t>(gridDim.x) - 1) {
        for (int32_t m = warp; m < m_tile; m += 4) {
            const uint16_t* x_row = x_tile + static_cast<int64_t>(m) * hidden;
            float dot = 0.0f;
            for (int32_t k = lane * 8; k < hidden; k += 256) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + k));
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(shared_gate_weight + k));
                uint16_t xa[8], wa[8];
                std::memcpy(xa, &xv, 16);
                std::memcpy(wa, &wv, 16);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(qwen::bf16_to_f32(xa[j]), qwen::bf16_to_f32(wa[j]), dot);
                }
            }
            dot = qwen::moe_ptx::warp_sum(dot);
            if (lane == 0) gate_scales[m_base + m] = qwen::sigmoid(dot);
        }
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    const int32_t warp_n = warp / kWarpK;
    const int32_t warp_k = warp - warp_n * kWarpK;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;

    const int32_t n_warp = static_cast<int32_t>(blockIdx.x) * kBN + warp_n * 8;
    const int32_t k_half = hidden >> 1;
    const int32_t k_blocks = hidden >> 4;
    const bool evict_w = (gridDim.y == 1);
    const uint64_t pol = evict_w ? qwen::moe_ptx::l2_evict_first_policy() : 0ull;

    const int32_t nr_g = n_warp + gid;
    const uint8_t* w_row_ptr[2];
    const uint8_t* bs_row_ptr[2];
    if (nr_g < inter) {
        w_row_ptr[0] = gate_up_fp4 + static_cast<int64_t>(nr_g) * k_half + (tg << 4);
        w_row_ptr[1] = gate_up_fp4 + static_cast<int64_t>(inter + nr_g) * k_half + (tg << 4);
        bs_row_ptr[0] = gate_up_bs + static_cast<int64_t>(nr_g) * k_blocks + (tg << 1);
        bs_row_ptr[1] = gate_up_bs + static_cast<int64_t>(inter + nr_g) * k_blocks + (tg << 1);
    } else {
        w_row_ptr[0] = nullptr;
        w_row_ptr[1] = nullptr;
        bs_row_ptr[0] = nullptr;
        bs_row_ptr[1] = nullptr;
    }

    auto prefetch_weights = [&](int32_t k_abs, uint4 (&wq)[2], uint16_t (&bsq)[2]) {
        const bool in_k = (k_abs < hidden);
        #pragma unroll
        for (int32_t a = 0; a < 2; ++a) {
            if (in_k && w_row_ptr[a] != nullptr) {
                if (evict_w) {
                    wq[a] = ld_nvfp4_uint4_pol<true>(w_row_ptr[a] + (k_abs >> 1), pol);
                } else {
                    wq[a] = ld_nvfp4_uint4_pol<false>(w_row_ptr[a] + (k_abs >> 1), 0ull);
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

    const int32_t num_steps = (hidden + kBK - 1) / kBK;
    uint4 wq_cur[2];
    uint16_t bsq_cur[2];
    float acc[2][4];
    #pragma unroll
    for (int32_t a = 0; a < 2; ++a) {
        acc[a][0] = 0.0f;
        acc[a][1] = 0.0f;
        acc[a][2] = 0.0f;
        acc[a][3] = 0.0f;
    }

    if constexpr (PersistentA) {
        nvfp4_stage_bf16_to_f16_smem<128, kRowStride, true>(
            x_tile, &smem.a.sA[0][0], m_tile, 0, hidden, hidden, tid);
        prefetch_weights(warp_k * 128, wq_cur, bsq_cur);
        __syncthreads();

        for (int32_t step = 0; step < num_steps; ++step) {
            const int32_t k_abs = step * kBK + warp_k * 128;
            const int32_t k_abs_nxt = k_abs + kBK;
            const bool has_nxt = (k_abs_nxt < hidden);
            uint4 wq_nxt[2];
            uint16_t bsq_nxt[2];
            if (has_nxt) {
                prefetch_weights(k_abs_nxt, wq_nxt, bsq_nxt);
            }
            if (k_abs < hidden) {
                nvfp4_f16tc_mma_chunk128<MaxM, 2, kRowStride>(
                    &smem.a.sA[0][0], smem.a.sZero, m_tile, k_abs, wq_cur, bsq_cur, lane, acc);
            }
            if (has_nxt) {
                wq_cur[0] = wq_nxt[0];
                wq_cur[1] = wq_nxt[1];
                bsq_cur[0] = bsq_nxt[0];
                bsq_cur[1] = bsq_nxt[1];
            }
        }
    } else {
        nvfp4_stage_bf16_to_f16_smem<128, kRowStride, true>(
            x_tile, &smem.a.sA[0][0][0], m_tile, 0, min(kBK, hidden), hidden, tid);
        prefetch_weights(warp_k * 128, wq_cur, bsq_cur);
        __syncthreads();

        for (int32_t step = 0; step < num_steps; ++step) {
            const int32_t cur = step & 1;
            const int32_t nxt = cur ^ 1;
            const int32_t k_base = step * kBK;
            const int32_t k_next = k_base + kBK;
            const bool has_next = (k_next < hidden);

            uint4 wq_nxt[2];
            uint16_t bsq_nxt[2];
            if (has_next) {
                prefetch_weights(k_next + warp_k * 128, wq_nxt, bsq_nxt);
                nvfp4_stage_bf16_to_f16_smem<128, kRowStride, true>(
                    x_tile, &smem.a.sA[nxt][0][0], m_tile, k_next, min(kBK, hidden - k_next), hidden, tid);
            }
            if (k_base + warp_k * 128 < hidden) {
                nvfp4_f16tc_mma_chunk128<MaxM, 2, kRowStride>(
                    &smem.a.sA[cur][0][0], smem.a.sZero, m_tile, warp_k * 128, wq_cur, bsq_cur, lane, acc);
            }
            if (has_next) {
                wq_cur[0] = wq_nxt[0];
                wq_cur[1] = wq_nxt[1];
                bsq_cur[0] = bsq_nxt[0];
                bsq_cur[1] = bsq_nxt[1];
                __syncthreads();
            }
        }
    }

    auto store_swiglu_pair = [&](int32_t r, int32_t c0, float g0, float u0, float g1, float u1,
                                 float g_gs0, float u_gs0, float g_gs1, float u_gs1) {
        const float v0 = qwen::silu(g0 * g_gs0) * (u0 * u_gs0);
        const float v1 = qwen::silu(g1 * g_gs1) * (u1 * u_gs1);
        uint16_t* dst = mid_bf16 + static_cast<int64_t>(m_base + r) * inter + c0;
        if (c0 + 1 < inter && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u)) {
            const uint32_t b0 = qwen::f32_to_bf16(v0);
            const uint32_t b1 = qwen::f32_to_bf16(v1);
            *reinterpret_cast<uint32_t*>(dst) = b0 | (b1 << 16);
        } else {
            if (c0 < inter) dst[0] = qwen::f32_to_bf16(v0);
            if (c0 + 1 < inter) dst[1] = qwen::f32_to_bf16(v1);
        }
    };

    const int32_t r0 = gid;
    const int32_t r1 = gid + 8;
    const int32_t lc0 = tg << 1;
    const int32_t lc1 = lc0 + 1;
    if constexpr (kWarpK == 1) {
        const int32_t c0 = n_warp + lc0;
        const int32_t c1 = c0 + 1;
        const float g_gs0 = (c0 < inter) ? __ldg(gate_up_gs + c0) : 0.0f;
        const float g_gs1 = (c1 < inter) ? __ldg(gate_up_gs + c1) : 0.0f;
        const float u_gs0 = (c0 < inter) ? __ldg(gate_up_gs + inter + c0) : 0.0f;
        const float u_gs1 = (c1 < inter) ? __ldg(gate_up_gs + inter + c1) : 0.0f;
        if (r0 < m_tile && c0 < inter) {
            store_swiglu_pair(r0, c0, acc[0][0], acc[1][0], acc[0][1], acc[1][1], g_gs0, u_gs0, g_gs1, u_gs1);
        }
        if constexpr (MaxM > 8) {
            if (r1 < m_tile && c0 < inter) {
                store_swiglu_pair(r1, c0, acc[0][2], acc[1][2], acc[0][3], acc[1][3], g_gs0, u_gs0, g_gs1, u_gs1);
            }
        }
    } else {
        __syncthreads();
        if (r0 < MaxM) {
            smem.s_red[warp_n][warp_k][0][r0][lc0] = acc[0][0];
            smem.s_red[warp_n][warp_k][0][r0][lc1] = acc[0][1];
            smem.s_red[warp_n][warp_k][1][r0][lc0] = acc[1][0];
            smem.s_red[warp_n][warp_k][1][r0][lc1] = acc[1][1];
        }
        if constexpr (MaxM > 8) {
            if (r1 < MaxM) {
                smem.s_red[warp_n][warp_k][0][r1][lc0] = acc[0][2];
                smem.s_red[warp_n][warp_k][0][r1][lc1] = acc[0][3];
                smem.s_red[warp_n][warp_k][1][r1][lc0] = acc[1][2];
                smem.s_red[warp_n][warp_k][1][r1][lc1] = acc[1][3];
            }
        }
        __syncthreads();
        if (warp_k == 0) {
            const int32_t c0 = n_warp + lc0;
            const int32_t c1 = c0 + 1;
            const float g_gs0 = (c0 < inter) ? __ldg(gate_up_gs + c0) : 0.0f;
            const float g_gs1 = (c1 < inter) ? __ldg(gate_up_gs + c1) : 0.0f;
            const float u_gs0 = (c0 < inter) ? __ldg(gate_up_gs + inter + c0) : 0.0f;
            const float u_gs1 = (c1 < inter) ? __ldg(gate_up_gs + inter + c1) : 0.0f;
            if (r0 < m_tile && c0 < inter) {
                float g0 = smem.s_red[warp_n][0][0][r0][lc0];
                float g1 = smem.s_red[warp_n][0][0][r0][lc1];
                float u0 = smem.s_red[warp_n][0][1][r0][lc0];
                float u1 = smem.s_red[warp_n][0][1][r0][lc1];
                #pragma unroll
                for (int32_t wk = 1; wk < kWarpK; ++wk) {
                    g0 += smem.s_red[warp_n][wk][0][r0][lc0];
                    g1 += smem.s_red[warp_n][wk][0][r0][lc1];
                    u0 += smem.s_red[warp_n][wk][1][r0][lc0];
                    u1 += smem.s_red[warp_n][wk][1][r0][lc1];
                }
                store_swiglu_pair(r0, c0, g0, u0, g1, u1, g_gs0, u_gs0, g_gs1, u_gs1);
            }
            if constexpr (MaxM > 8) {
                if (r1 < m_tile && c0 < inter) {
                    float g0 = smem.s_red[warp_n][0][0][r1][lc0];
                    float g1 = smem.s_red[warp_n][0][0][r1][lc1];
                    float u0 = smem.s_red[warp_n][0][1][r1][lc0];
                    float u1 = smem.s_red[warp_n][0][1][r1][lc1];
                    #pragma unroll
                    for (int32_t wk = 1; wk < kWarpK; ++wk) {
                        g0 += smem.s_red[warp_n][wk][0][r1][lc0];
                        g1 += smem.s_red[warp_n][wk][0][r1][lc1];
                        u0 += smem.s_red[warp_n][wk][1][r1][lc0];
                        u1 += smem.s_red[warp_n][wk][1][r1][lc1];
                    }
                    store_swiglu_pair(r1, c0, g0, u0, g1, u1, g_gs0, u_gs0, g_gs1, u_gs1);
                }
            }
        }
    }

    qwen::moe_ptx::pdl_trigger();
}

template <int32_t MaxM, int32_t kWarpN, int32_t kWarpK, bool PersistentA, bool AddToOutput>
__global__ void __launch_bounds__(128) shared_expert_nvfp4_f16tc_down_kernel(
    const uint16_t* __restrict__ mid_bf16,
    const uint8_t* __restrict__ down_fp4,
    const uint8_t* __restrict__ down_bs,
    const float* __restrict__ down_gs,
    const float* __restrict__ gate_scales,
    uint16_t* __restrict__ out_bf16,
    int32_t tokens,
    int32_t hidden,
    int32_t inter
) {
    static_assert(kWarpN * kWarpK == 4, "shared_expert_nvfp4_f16tc_down_kernel uses 4 warps");
    static_assert(MaxM == 8 || MaxM == 16, "MaxM must be 8 or 16");
    constexpr int32_t kBK = kWarpK * 128;
    constexpr int32_t kMaxPersistK = 512;
    constexpr int32_t kRowStride = PersistentA ? (kMaxPersistK + 8) : (kBK + 8);
    constexpr int32_t kBN = kWarpN * 8;
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");

    struct PersistA {
        uint16_t sA[MaxM][kRowStride];
        alignas(16) uint16_t sZero[8];
    };
    struct StreamA {
        uint16_t sA[2][MaxM][kRowStride];
        alignas(16) uint16_t sZero[8];
    };
    union alignas(16) SharedBuf {
        std::conditional_t<PersistentA, PersistA, StreamA> a;
        float s_red[kWarpN][kWarpK][MaxM][8];
    };
    static_assert(sizeof(SharedBuf) <= 49152, "shared_expert_nvfp4_f16tc_down_kernel SMEM exceeds 48 KiB");
    __shared__ SharedBuf smem;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_n = warp / kWarpK;
    const int32_t warp_k = warp - warp_n * kWarpK;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;

    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * MaxM;
    const int32_t m_tile = min(MaxM, tokens - m_base);
    if (m_tile <= 0) {
        qwen::moe_ptx::pdl_wait();
        qwen::moe_ptx::pdl_trigger();
        return;
    }

    const int32_t n_warp = static_cast<int32_t>(blockIdx.x) * kBN + warp_n * 8;
    const int32_t k_half = inter >> 1;
    const int32_t k_blocks = inter >> 4;
    const bool evict_w = (gridDim.y == 1);
    const uint64_t pol = evict_w ? qwen::moe_ptx::l2_evict_first_policy() : 0ull;

    const int32_t nr = n_warp + gid;
    const uint8_t* w_row_ptr = (nr < hidden) ? (down_fp4 + static_cast<int64_t>(nr) * k_half + (tg << 4)) : nullptr;
    const uint8_t* bs_row_ptr = (nr < hidden) ? (down_bs + static_cast<int64_t>(nr) * k_blocks + (tg << 1)) : nullptr;

    auto prefetch_weights = [&](int32_t k_abs, uint4 (&wq)[1], uint16_t (&bsq)[1]) {
        if (k_abs < inter && w_row_ptr != nullptr) {
            if (evict_w) {
                wq[0] = ld_nvfp4_uint4_pol<true>(w_row_ptr + (k_abs >> 1), pol);
            } else {
                wq[0] = ld_nvfp4_uint4_pol<false>(w_row_ptr + (k_abs >> 1), 0ull);
            }
            bsq[0] = __ldg(reinterpret_cast<const uint16_t*>(bs_row_ptr + (k_abs >> 4)));
        } else {
            wq[0] = make_uint4(0u, 0u, 0u, 0u);
            bsq[0] = 0u;
        }
    };

    // Overlap static down_proj weight prefetch & sZero init with FC1 tail via PDL.
    if (tid < 8) {
        smem.a.sZero[tid] = 0u;
    }
    uint4 wq_cur[1];
    uint16_t bsq_cur[1];
    prefetch_weights(warp_k * 128, wq_cur, bsq_cur);

    qwen::moe_ptx::pdl_wait();

    const uint16_t* mid_tile = mid_bf16 + static_cast<int64_t>(m_base) * inter;
    const int32_t num_steps = (inter + kBK - 1) / kBK;
    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    if constexpr (PersistentA) {
        nvfp4_stage_bf16_to_f16_smem<128, kRowStride, false>(
            mid_tile, &smem.a.sA[0][0], m_tile, 0, inter, inter, tid);
        __syncthreads();

        for (int32_t step = 0; step < num_steps; ++step) {
            const int32_t k_abs = step * kBK + warp_k * 128;
            const int32_t k_abs_nxt = k_abs + kBK;
            const bool has_nxt = (k_abs_nxt < inter);
            uint4 wq_nxt[1];
            uint16_t bsq_nxt[1];
            if (has_nxt) {
                prefetch_weights(k_abs_nxt, wq_nxt, bsq_nxt);
            }
            if (k_abs < inter) {
                nvfp4_f16tc_mma_chunk128<MaxM, 1, kRowStride>(
                    &smem.a.sA[0][0], smem.a.sZero, m_tile, k_abs, wq_cur, bsq_cur, lane, acc);
            }
            if (has_nxt) {
                wq_cur[0] = wq_nxt[0];
                bsq_cur[0] = bsq_nxt[0];
            }
        }
    } else {
        nvfp4_stage_bf16_to_f16_smem<128, kRowStride, false>(
            mid_tile, &smem.a.sA[0][0][0], m_tile, 0, min(kBK, inter), inter, tid);
        __syncthreads();

        for (int32_t step = 0; step < num_steps; ++step) {
            const int32_t cur = step & 1;
            const int32_t nxt = cur ^ 1;
            const int32_t k_base = step * kBK;
            const int32_t k_next = k_base + kBK;
            const bool has_next = (k_next < inter);

            uint4 wq_nxt[1];
            uint16_t bsq_nxt[1];
            if (has_next) {
                prefetch_weights(k_next + warp_k * 128, wq_nxt, bsq_nxt);
                nvfp4_stage_bf16_to_f16_smem<128, kRowStride, false>(
                    mid_tile, &smem.a.sA[nxt][0][0], m_tile, k_next, min(kBK, inter - k_next), inter, tid);
            }
            if (k_base + warp_k * 128 < inter) {
                nvfp4_f16tc_mma_chunk128<MaxM, 1, kRowStride>(
                    &smem.a.sA[cur][0][0], smem.a.sZero, m_tile, warp_k * 128, wq_cur, bsq_cur, lane, acc);
            }
            if (has_next) {
                wq_cur[0] = wq_nxt[0];
                bsq_cur[0] = bsq_nxt[0];
                __syncthreads();
            }
        }
    }

    auto store_out_pair = [&](int32_t r, int32_t c0, float s0, float s1, float gs0, float gs1) {
        const float g_sc = gate_scales[m_base + r];
        const float val0 = s0 * (g_sc * gs0);
        const float val1 = s1 * (g_sc * gs1);
        uint16_t* dst = out_bf16 + static_cast<int64_t>(m_base + r) * hidden + c0;
        if (c0 + 1 < hidden && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u)) {
            if constexpr (AddToOutput) {
                const uint32_t old2 = *reinterpret_cast<const uint32_t*>(dst);
                const uint32_t b0 = qwen::f32_to_bf16(
                    qwen::bf16_to_f32(static_cast<uint16_t>(old2 & 0xFFFFu)) + val0);
                const uint32_t b1 = qwen::f32_to_bf16(
                    qwen::bf16_to_f32(static_cast<uint16_t>(old2 >> 16)) + val1);
                *reinterpret_cast<uint32_t*>(dst) = b0 | (b1 << 16);
            } else {
                const uint32_t b0 = qwen::f32_to_bf16(val0);
                const uint32_t b1 = qwen::f32_to_bf16(val1);
                *reinterpret_cast<uint32_t*>(dst) = b0 | (b1 << 16);
            }
        } else {
            if (c0 < hidden) {
                if constexpr (AddToOutput) {
                    dst[0] = qwen::f32_to_bf16(qwen::bf16_to_f32(dst[0]) + val0);
                } else {
                    dst[0] = qwen::f32_to_bf16(val0);
                }
            }
            if (c0 + 1 < hidden) {
                if constexpr (AddToOutput) {
                    dst[1] = qwen::f32_to_bf16(qwen::bf16_to_f32(dst[1]) + val1);
                } else {
                    dst[1] = qwen::f32_to_bf16(val1);
                }
            }
        }
    };

    const int32_t r0 = gid;
    const int32_t r1 = gid + 8;
    const int32_t lc0 = tg << 1;
    const int32_t lc1 = lc0 + 1;
    if constexpr (kWarpK == 1) {
        const int32_t c0 = n_warp + lc0;
        const int32_t c1 = c0 + 1;
        const float gs0 = (c0 < hidden) ? __ldg(down_gs + c0) : 0.0f;
        const float gs1 = (c1 < hidden) ? __ldg(down_gs + c1) : 0.0f;
        if (r0 < m_tile && c0 < hidden) {
            store_out_pair(r0, c0, acc[0][0], acc[0][1], gs0, gs1);
        }
        if constexpr (MaxM > 8) {
            if (r1 < m_tile && c0 < hidden) {
                store_out_pair(r1, c0, acc[0][2], acc[0][3], gs0, gs1);
            }
        }
    } else {
        __syncthreads();
        if (r0 < MaxM) {
            smem.s_red[warp_n][warp_k][r0][lc0] = acc[0][0];
            smem.s_red[warp_n][warp_k][r0][lc1] = acc[0][1];
        }
        if constexpr (MaxM > 8) {
            if (r1 < MaxM) {
                smem.s_red[warp_n][warp_k][r1][lc0] = acc[0][2];
                smem.s_red[warp_n][warp_k][r1][lc1] = acc[0][3];
            }
        }
        __syncthreads();
        if (warp_k == 0) {
            const int32_t c0 = n_warp + lc0;
            const int32_t c1 = c0 + 1;
            const float gs0 = (c0 < hidden) ? __ldg(down_gs + c0) : 0.0f;
            const float gs1 = (c1 < hidden) ? __ldg(down_gs + c1) : 0.0f;
            if (r0 < m_tile && c0 < hidden) {
                float s0 = smem.s_red[warp_n][0][r0][lc0];
                float s1 = smem.s_red[warp_n][0][r0][lc1];
                #pragma unroll
                for (int32_t wk = 1; wk < kWarpK; ++wk) {
                    s0 += smem.s_red[warp_n][wk][r0][lc0];
                    s1 += smem.s_red[warp_n][wk][r0][lc1];
                }
                store_out_pair(r0, c0, s0, s1, gs0, gs1);
            }
            if constexpr (MaxM > 8) {
                if (r1 < m_tile && c0 < hidden) {
                    float s0 = smem.s_red[warp_n][0][r1][lc0];
                    float s1 = smem.s_red[warp_n][0][r1][lc1];
                    #pragma unroll
                    for (int32_t wk = 1; wk < kWarpK; ++wk) {
                        s0 += smem.s_red[warp_n][wk][r1][lc0];
                        s1 += smem.s_red[warp_n][wk][r1][lc1];
                    }
                    store_out_pair(r1, c0, s0, s1, gs0, gs1);
                }
            }
        }
    }

    qwen::moe_ptx::pdl_trigger();
}

} // namespace qwen_moe_nvfp4
