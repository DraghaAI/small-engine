#pragma once

#include "qwen_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#if defined(__has_include) && __has_include(<cublasLt.h>)
#include <cublasLt.h>
#define QWEN_HAS_CUBLASLT_HEADER 1
#else
#define QWEN_HAS_CUBLASLT_HEADER 0
#endif

namespace qwen::dense_fp8 {

// ---------------------------------------------------------------------------
// Fast FP8 E4M3 <-> F32 / BF16x2 Conversions (SM89+ HW & SM80 Branchless ALU)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fp8_e4m3_to_f32_fast(uint8_t b) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if ((b & 0x7Fu) == 0x7Fu) return __uint_as_float(((b & 0x80u) << 24) | 0x7FC00000u);
    const __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
#elif defined(__CUDA_ARCH__)
    const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t em = static_cast<uint32_t>(b & 0x7Fu);
    if (em == 0x7Fu) return __uint_as_float(s | 0x7FC00000u);
    const bool is_sub = (em < 8u);
    const uint32_t adj = is_sub ? (em + 0x3C8u) : (em + 0x3C0u);
    float v = __uint_as_float(s | (adj << 20));
    if (is_sub) v -= __uint_as_float(s | 0x3C800000u);
    return v;
#else
    return qwen::fp8_e4m3_to_f32(b);
#endif
}

__device__ __forceinline__ void fp8x4_to_f32x4(uint32_t packed4, float (&out)[4]) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const uint16_t p0 = static_cast<uint16_t>(packed4 & 0xFFFFu);
    const uint16_t p1 = static_cast<uint16_t>(packed4 >> 16);
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(p0, __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(p1, __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    out[0] = ((p0 & 0x007Fu) == 0x007Fu) ? 0.0f : f0.x;
    out[1] = ((p0 & 0x7F00u) == 0x7F00u) ? 0.0f : f0.y;
    out[2] = ((p1 & 0x007Fu) == 0x007Fu) ? 0.0f : f1.x;
    out[3] = ((p1 & 0x7F00u) == 0x7F00u) ? 0.0f : f1.y;
#elif defined(__CUDA_ARCH__)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b = static_cast<uint8_t>((packed4 >> (i * 8)) & 0xFFu);
        const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
        const uint32_t em = static_cast<uint32_t>(b & 0x7Fu);
        const bool is_sub = (em < 8u);
        const uint32_t adj = is_sub ? (em + 0x3C8u) : (em + 0x3C0u);
        float v = __uint_as_float(s | (adj << 20));
        if (is_sub) v -= __uint_as_float(s | 0x3C800000u);
        out[i] = (em == 0x7Fu) ? 0.0f : v;
    }
#else
    out[0] = qwen::fp8_e4m3_to_f32(static_cast<uint8_t>(packed4 & 0xFFu));
    out[1] = qwen::fp8_e4m3_to_f32(static_cast<uint8_t>((packed4 >> 8) & 0xFFu));
    out[2] = qwen::fp8_e4m3_to_f32(static_cast<uint8_t>((packed4 >> 16) & 0xFFu));
    out[3] = qwen::fp8_e4m3_to_f32(static_cast<uint8_t>((packed4 >> 24) & 0xFFu));
#endif
}

// Convert 2 packed FP8 E4M3 bytes (lo=elem0, hi=elem1) into packed BF16x2 wire bits.
__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_packed(uint16_t p) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(p, __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const float f0 = ((p & 0x007Fu) == 0x007Fu) ? 0.0f : f.x;
    const float f1 = ((p & 0x7F00u) == 0x7F00u) ? 0.0f : f.y;
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&b2);
#elif defined(__CUDA_ARCH__)
    auto cvt1 = [](uint8_t b) -> uint32_t {
        const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
        const uint32_t em = static_cast<uint32_t>(b & 0x7Fu);
        const bool is_sub = (em < 8u);
        const uint32_t adj = is_sub ? (em + 0x3C8u) : (em + 0x3C0u);
        float v = __uint_as_float(s | (adj << 20));
        if (is_sub) v -= __uint_as_float(s | 0x3C800000u);
        if (em == 0x7Fu) v = 0.0f;
        return __float_as_uint(v) >> 16;
    };
    const uint32_t b0 = cvt1(static_cast<uint8_t>(p & 0xFFu));
    const uint32_t b1 = cvt1(static_cast<uint8_t>(p >> 8));
    return b0 | (b1 << 16);
#else
    const float f0 = qwen::fp8_e4m3_to_f32(static_cast<uint8_t>(p & 0xFFu));
    const float f1 = qwen::fp8_e4m3_to_f32(static_cast<uint8_t>(p >> 8));
    return static_cast<uint32_t>(qwen::f32_to_bf16(f0)) |
           (static_cast<uint32_t>(qwen::f32_to_bf16(f1)) << 16);
#endif
}

// Scaled variant: BF16 RN of (fp8_value * scale) per element (block-128 B dequant for mma.bf16).
__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_packed_scaled(uint16_t p, float scale) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(p, __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const float f0 = ((p & 0x007Fu) == 0x007Fu) ? 0.0f : f.x;
    const float f1 = ((p & 0x7F00u) == 0x7F00u) ? 0.0f : f.y;
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f0 * scale, f1 * scale);
    return *reinterpret_cast<const uint32_t*>(&b2);
#elif defined(__CUDA_ARCH__)
    float f4[4];
    fp8x4_to_f32x4(static_cast<uint32_t>(p), f4);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f4[0] * scale, f4[1] * scale);
    return *reinterpret_cast<const uint32_t*>(&b2);
#else
    const float f0 = qwen::fp8_e4m3_to_f32(static_cast<uint8_t>(p & 0xFFu)) * scale;
    const float f1 = qwen::fp8_e4m3_to_f32(static_cast<uint8_t>(p >> 8)) * scale;
    return static_cast<uint32_t>(qwen::f32_to_bf16(f0)) |
           (static_cast<uint32_t>(qwen::f32_to_bf16(f1)) << 16);
#endif
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_fast(float v) {
#if defined(SM120_ATTN_HAS_CUDA_FP8)
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
    if (isnan(v)) return 0x7Fu;
    const uint8_t sign = signbit(v) ? 0x80u : 0u;
    const float a = fminf(fabsf(v), 448.0f);
    if (a == 0.0f) return sign;
    if (a < 0.015625f) {
        int m = __float2int_rn(a * 512.0f);
        m = max(0, min(7, m));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    int exp_unbiased = static_cast<int>(floorf(log2f(a)));
    exp_unbiased = max(-6, min(8, exp_unbiased));
    const int exp_field = exp_unbiased + 7;
    const float pow2 = ldexpf(1.0f, exp_unbiased);
    int mant = __float2int_rn((a / pow2 - 1.0f) * 8.0f);
    int e = exp_field;
    if (mant >= 8) {
        mant = 0;
        ++e;
    }
    if (e > 15 || (e == 15 && mant >= 7)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>((e << 3) | mant));
#endif
}

__device__ __forceinline__ uint4 ld_global_stream_uint4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return qwen::ld_global_evict_first_uint4(ptr);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ uint2 ld_global_evict_first_uint2(const void* ptr) {
    uint2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;\n"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(pol));
#else
    v = __ldg(reinterpret_cast<const uint2*>(ptr));
#endif
    return v;
}

__device__ __forceinline__ void dequant_fp8x16_to_bf16x16_fast(
    uint4 packed_fp8,
    float scale,
    uint4& out_lo,
    uint4& out_hi
) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    sm120_attn::dequant_fp8x16_to_bf16x16(packed_fp8, scale, out_lo, out_hi);
#else
    const uint32_t words[4] = {packed_fp8.x, packed_fp8.y, packed_fp8.z, packed_fp8.w};
    uint32_t dst[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float f4[4];
        fp8x4_to_f32x4(words[i], f4);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f4[0] * scale, f4[1] * scale);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f4[2] * scale, f4[3] * scale);
        dst[2 * i + 0] = *reinterpret_cast<const uint32_t*>(&b0);
        dst[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b1);
    }
    out_lo = make_uint4(dst[0], dst[1], dst[2], dst[3]);
    out_hi = make_uint4(dst[4], dst[5], dst[6], dst[7]);
#endif
}

// ---------------------------------------------------------------------------
// Load-time Rowwise BF16 <-> FP8 Quantization & Dequantization
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) quantize_bf16_to_fp8_rowwise_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ w_fp8,
    float* __restrict__ row_scales,
    int32_t N,
    int32_t K
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= N) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const uint16_t* src = w_bf16 + static_cast<int64_t>(row) * K;
    uint8_t* dst = w_fp8 + static_cast<int64_t>(row) * K;
    const bool vec8 = ((K & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);

    float local_amax = 0.0f;
    if (vec8) {
        const int32_t n8 = K >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int32_t v = tid; v < n8; v += 256) {
            const uint4 raw = src4[v];
            uint16_t arr[8];
            std::memcpy(arr, &raw, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                local_amax = fmaxf(local_amax, fabsf(qwen::bf16_to_f32(arr[j])));
            }
        }
    } else {
        for (int32_t k = tid; k < K; k += 256) {
            local_amax = fmaxf(local_amax, fabsf(qwen::bf16_to_f32(src[k])));
        }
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
        if (lane == 0) s_max[0] = fmaxf(m / 448.0f, 1e-12f);
    }
    __syncthreads();

    const float scale = s_max[0];
    const float inv_scale = 1.0f / scale;
    if (tid == 0) row_scales[row] = scale;

    if (vec8) {
        const int32_t n8 = K >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint2* dst2 = reinterpret_cast<uint2*>(dst);
        for (int32_t v = tid; v < n8; v += 256) {
            const uint4 raw = src4[v];
            uint16_t arr[8];
            std::memcpy(arr, &raw, 16);
            uint32_t p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                p0 |= static_cast<uint32_t>(f32_to_fp8_e4m3_fast(qwen::bf16_to_f32(arr[j]) * inv_scale)) << (j * 8);
                p1 |= static_cast<uint32_t>(f32_to_fp8_e4m3_fast(qwen::bf16_to_f32(arr[j + 4]) * inv_scale)) << (j * 8);
            }
            dst2[v] = make_uint2(p0, p1);
        }
    } else {
        for (int32_t k = tid; k < K; k += 256) {
            dst[k] = f32_to_fp8_e4m3_fast(qwen::bf16_to_f32(src[k]) * inv_scale);
        }
    }
}

__global__ void __launch_bounds__(256) dequant_fp8_rowwise_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    int32_t row_offset,
    int32_t num_rows,
    int32_t K
) {
    const int64_t total = static_cast<int64_t>(num_rows) * K;
    const uint8_t* src = w_fp8 + static_cast<int64_t>(row_offset) * K;
    const float* scales = row_scales + row_offset;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool aligned16 = ((K & 15) == 0) &&
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(out_bf16)) & 15u) == 0u);

    if (aligned16) {
        const int64_t n16 = total >> 4;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(out_bf16);
        for (int64_t v = tid; v < n16; v += stride) {
            const int32_t r = static_cast<int32_t>((v << 4) / K);
            const float scale = __ldg(scales + r);
            const uint4 packed = src4[v];
            uint4 out_lo, out_hi;
            dequant_fp8x16_to_bf16x16_fast(packed, scale, out_lo, out_hi);
            dst4[v * 2 + 0] = out_lo;
            dst4[v * 2 + 1] = out_hi;
        }
    } else {
        for (int64_t idx = tid; idx < total; idx += stride) {
            const int32_t r = static_cast<int32_t>(idx / K);
            out_bf16[idx] = qwen::f32_to_bf16(
                fp8_e4m3_to_f32_fast(__ldg(src + idx)) * __ldg(scales + r));
        }
    }
}

// ---------------------------------------------------------------------------
// SMEM Activation Staging Helpers (Conflict-Free BF16 136/128-stride Layout)
// ---------------------------------------------------------------------------

// Maps linear k in [0..kChunk) to padded BF16 index: 136 BF16s per 128 elements.
// 136 BF16s = 272 B = 68 words -> 0 bank conflicts on uint4 (8 BF16s) per lane!
__device__ __forceinline__ int32_t pad136_idx(int32_t k) {
    return (k >> 7) * 136 + (k & 127);
}

__device__ __forceinline__ void unpack_u4_bf16_to_f32x8(uint4 v, float (&out)[8]) {
    out[0] = qwen::bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
    out[1] = qwen::bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
    out[2] = qwen::bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
    out[3] = qwen::bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
    out[4] = qwen::bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
    out[5] = qwen::bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
    out[6] = qwen::bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
    out[7] = qwen::bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
}

template <int32_t kChunk>
__device__ __forceinline__ void stage_x_bf16_chunk(
    const uint16_t* __restrict__ x_bf16,
    uint16_t* s_x_row,
    int32_t t,
    int32_t k_base,
    int32_t k_rem,
    int32_t K,
    int32_t tid,
    int32_t threads
) {
    const uint16_t* x_row = x_bf16 + static_cast<int64_t>(t) * K + k_base;
    if (((k_rem & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u)) {
        const int32_t n8 = k_rem >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(x_row);
        for (int32_t v = tid; v < n8; v += threads) {
            const int32_t k_loc = v << 3;
            *reinterpret_cast<uint4*>(s_x_row + pad136_idx(k_loc)) = __ldg(src4 + v);
        }
    } else {
        for (int32_t j = tid; j < k_rem; j += threads) {
            s_x_row[pad136_idx(j)] = __ldg(x_row + j);
        }
    }
}

// On SM89+, stage x scaled by 1/32 as FP16 in s_x so decode loops run native cvt.rn.f16x2.e4m3x2 + __hfma2
// with zero overflow (safe up to |x| <= 292 per 16-elem step). On SM80, keep raw BF16.
__device__ __forceinline__ uint16_t encode_decode_smem_x(uint16_t bf16_bits) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half h = __float2half_rn(qwen::bf16_to_f32(bf16_bits) * (1.0f / 32.0f));
    return *reinterpret_cast<const uint16_t*>(&h);
#else
    return bf16_bits;
#endif
}

__device__ __forceinline__ float decode_smem_x_to_f32(uint16_t smem_bits) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return __half2float(*reinterpret_cast<const __half*>(&smem_bits)) * 32.0f;
#else
    return qwen::bf16_to_f32(smem_bits);
#endif
}

template <int32_t kChunk>
__device__ __forceinline__ void stage_x_decode_chunk(
    const uint16_t* __restrict__ x_bf16,
    uint16_t* s_x_row,
    int32_t t,
    int32_t k_base,
    int32_t k_rem,
    int32_t K,
    int32_t tid,
    int32_t threads
) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const uint16_t* x_row = x_bf16 + static_cast<int64_t>(t) * K + k_base;
    if (((k_rem & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u)) {
        const int32_t n8 = k_rem >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(x_row);
        for (int32_t v = tid; v < n8; v += threads) {
            const uint4 raw = __ldg(src4 + v);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            uint32_t out_w[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float f0 = qwen::bf16_to_f32(static_cast<uint16_t>(words[q] & 0xFFFFu)) * (1.0f / 32.0f);
                const float f1 = qwen::bf16_to_f32(static_cast<uint16_t>(words[q] >> 16)) * (1.0f / 32.0f);
                const __half2 h2 = __floats2half2_rn(f0, f1);
                out_w[q] = *reinterpret_cast<const uint32_t*>(&h2);
            }
            *reinterpret_cast<uint4*>(s_x_row + pad136_idx(v << 3)) =
                make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
    } else {
        for (int32_t j = tid; j < k_rem; j += threads) {
            s_x_row[pad136_idx(j)] = encode_decode_smem_x(__ldg(x_row + j));
        }
    }
#else
    stage_x_bf16_chunk<kChunk>(x_bf16, s_x_row, t, k_base, k_rem, K, tid, threads);
#endif
}

__device__ __forceinline__ void fp8_dot16_accum(
    uint4 raw_w,
    const uint16_t* s_x_16,
    float& acc,
    float out_scale = 1.0f
) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const uint4 x_lo = *reinterpret_cast<const uint4*>(s_x_16);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(s_x_16 + 8);
    const uint32_t xw[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
    const uint32_t ww[4] = {raw_w.x, raw_w.y, raw_w.z, raw_w.w};
    __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
        const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
        h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw0), *reinterpret_cast<const __half2*>(&xw[2 * q + 0]), h_acc);
        h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw1), *reinterpret_cast<const __half2*>(&xw[2 * q + 1]), h_acc);
    }
    const float2 f2 = __half22float2(h_acc);
    acc = fmaf(f2.x + f2.y, 32.0f * out_scale, acc);
#else
    const uint4 x_lo = *reinterpret_cast<const uint4*>(s_x_16);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(s_x_16 + 8);
    float x_lo_f[8], x_hi_f[8];
    unpack_u4_bf16_to_f32x8(x_lo, x_lo_f);
    unpack_u4_bf16_to_f32x8(x_hi, x_hi_f);
    const uint32_t words[4] = {raw_w.x, raw_w.y, raw_w.z, raw_w.w};
    float psum = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float f4[4];
        fp8x4_to_f32x4(words[q], f4);
        if (q < 2) {
            const int base = q * 4;
            psum = fmaf(f4[0], x_lo_f[base + 0], psum);
            psum = fmaf(f4[1], x_lo_f[base + 1], psum);
            psum = fmaf(f4[2], x_lo_f[base + 2], psum);
            psum = fmaf(f4[3], x_lo_f[base + 3], psum);
        } else {
            const int base = (q - 2) * 4;
            psum = fmaf(f4[0], x_hi_f[base + 0], psum);
            psum = fmaf(f4[1], x_hi_f[base + 1], psum);
            psum = fmaf(f4[2], x_hi_f[base + 2], psum);
            psum = fmaf(f4[3], x_hi_f[base + 3], psum);
        }
    }
    acc = fmaf(psum, out_scale, acc);
#endif
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

__device__ __forceinline__ uint16_t f32x2_to_fp8x2_sat(float v0, float v1) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3));
#else
    return static_cast<uint16_t>(f32_to_fp8_e4m3_fast(v0)) |
           (static_cast<uint16_t>(f32_to_fp8_e4m3_fast(v1)) << 8);
#endif
}

// Block-128 FP8 weight scales are F32 [ceil(N/128), ceil(K/128)] indexed [n/128, k/128].
// Rowwise mode returns 1.0f: callers apply the per-row scale once after the warp/K reduction.
template <bool Block128>
__device__ __forceinline__ float fp8_block_scale_or_one(
    const float* __restrict__ scales, int32_t n, int32_t k, int32_t scale_stride_k) {
    if constexpr (Block128) {
        return __ldg(scales + static_cast<int64_t>(n >> 7) * scale_stride_k + (k >> 7));
    } else {
        (void)scales; (void)n; (void)k; (void)scale_stride_k;
        return 1.0f;
    }
}

// ---------------------------------------------------------------------------
// Multi-Row-Per-Warp Decode GEMM Kernel (M <= 16)
// 4 warps/CTA (128 threads), RowsPerWarp in {1, 4, 8} -> 4, 16, or 32 rows/CTA.
// Uses BF16 SMEM staging, register activation reuse across RowsPerWarp rows,
// pipelined uint4 evict-first FP8 weight loads, and fast SM80/SM89 unpack.
// ---------------------------------------------------------------------------

template <int MaxM, int RowsPerWarp, bool OutIsFp32, int kChunkOverride = 0, bool Block128 = false>
__global__ void __launch_bounds__(128) gemm_fp8_rowwise_decode_mr_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kChunk = (kChunkOverride > 0)
        ? kChunkOverride
        : ((MaxM == 1) ? 2048 : ((MaxM <= 8) ? 1024 : 512));
    constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
    __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n_base = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * RowsPerWarp;
    const int32_t scale_stride_k = (K + 127) >> 7; // block128 scale row stride; unused (1.0f) rowwise

    const uint8_t* w_rows[RowsPerWarp];
    bool w_aligned16[RowsPerWarp];
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int32_t nr = n_base + r;
        w_rows[r] = (nr < N) ? (w_fp8 + static_cast<int64_t>(nr) * K) : nullptr;
        w_aligned16[r] = (w_rows[r] != nullptr) && ((reinterpret_cast<uintptr_t>(w_rows[r]) & 15u) == 0u);
    }

    float acc[MaxM][RowsPerWarp];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) {
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            acc[t][r] = 0.0f;
        }
    }

    for (int32_t k_base = 0; k_base < K; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, K - k_base);
        for (int32_t t = 0; t < M; ++t) {
            stage_x_decode_chunk<kChunk>(x_bf16, s_x[t], t, k_base, k_rem, K, tid, 128);
        }
        __syncthreads();

        if (n_base < N) {
            const bool all_valid_aligned = (n_base + RowsPerWarp <= N) && w_aligned16[0] && ((K & 15) == 0);
            for (int32_t step_off = 0; step_off < k_rem; step_off += 512) {
                const int32_t k_local = step_off + lane * 16;
                if (k_local >= k_rem) break;
                const int32_t k_off = k_base + k_local;
                const int32_t s_off = pad136_idx(k_local);

                if (k_off + 16 <= K && all_valid_aligned) {
                    // Issue all RowsPerWarp 16B FP8 loads up front to hide HBM latency
                    uint4 raw_w[RowsPerWarp];
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        raw_w[r] = ld_global_stream_uint4(w_rows[r] + k_off);
                    }

#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                    if constexpr (MaxM == 1) {
                        const uint4 x_lo = *reinterpret_cast<const uint4*>(&s_x[0][s_off]);
                        const uint4 x_hi = *reinterpret_cast<const uint4*>(&s_x[0][s_off + 8]);
                        const uint32_t xw[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            const uint32_t ww[4] = {raw_w[r].x, raw_w[r].y, raw_w[r].z, raw_w[r].w};
                            __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                                const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                                h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw0), *reinterpret_cast<const __half2*>(&xw[2 * q + 0]), h_acc);
                                h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw1), *reinterpret_cast<const __half2*>(&xw[2 * q + 1]), h_acc);
                            }
                            const float2 f2 = __half22float2(h_acc);
                            acc[0][r] = fmaf(f2.x + f2.y, 32.0f * fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k), acc[0][r]);
                        }
                    } else if constexpr (MaxM <= 4) {
                        // Preload all M activations once into registers across RowsPerWarp rows.
                        uint32_t xw[MaxM][8];
                        #pragma unroll
                        for (int t = 0; t < MaxM; ++t) {
                            if (t < M) {
                                const uint4 x_lo = *reinterpret_cast<const uint4*>(&s_x[t][s_off]);
                                const uint4 x_hi = *reinterpret_cast<const uint4*>(&s_x[t][s_off + 8]);
                                xw[t][0] = x_lo.x; xw[t][1] = x_lo.y; xw[t][2] = x_lo.z; xw[t][3] = x_lo.w;
                                xw[t][4] = x_hi.x; xw[t][5] = x_hi.y; xw[t][6] = x_hi.z; xw[t][7] = x_hi.w;
                            }
                        }
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            const uint32_t ww[4] = {raw_w[r].x, raw_w[r].y, raw_w[r].z, raw_w[r].w};
                            __half2 w_h2[8];
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                                const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                                w_h2[2 * q + 0] = *reinterpret_cast<const __half2*>(&hw0);
                                w_h2[2 * q + 1] = *reinterpret_cast<const __half2*>(&hw1);
                            }
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    h_acc = __hfma2(w_h2[j], *reinterpret_cast<const __half2*>(&xw[t][j]), h_acc);
                                }
                                const float2 f2 = __half22float2(h_acc);
                                acc[t][r] = fmaf(f2.x + f2.y, 32.0f * fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k), acc[t][r]);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            const uint32_t ww[4] = {raw_w[r].x, raw_w[r].y, raw_w[r].z, raw_w[r].w};
                            __half2 w_h2[8];
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                                const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                                w_h2[2 * q + 0] = *reinterpret_cast<const __half2*>(&hw0);
                                w_h2[2 * q + 1] = *reinterpret_cast<const __half2*>(&hw1);
                            }
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                const uint4 x_lo = *reinterpret_cast<const uint4*>(&s_x[t][s_off]);
                                const uint4 x_hi = *reinterpret_cast<const uint4*>(&s_x[t][s_off + 8]);
                                const uint32_t xw[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
                                __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    h_acc = __hfma2(w_h2[j], *reinterpret_cast<const __half2*>(&xw[j]), h_acc);
                                }
                                const float2 f2 = __half22float2(h_acc);
                                acc[t][r] = fmaf(f2.x + f2.y, 32.0f * fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k), acc[t][r]);
                            }
                        }
                    }
#else
                    if constexpr (MaxM == 1) {
                        const uint4 x_lo = *reinterpret_cast<const uint4*>(&s_x[0][s_off]);
                        const uint4 x_hi = *reinterpret_cast<const uint4*>(&s_x[0][s_off + 8]);
                        float x_f[16];
                        unpack_u4_bf16_to_f32x8(x_lo, *reinterpret_cast<float (*)[8]>(&x_f[0]));
                        unpack_u4_bf16_to_f32x8(x_hi, *reinterpret_cast<float (*)[8]>(&x_f[8]));

                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            const uint32_t words[4] = {raw_w[r].x, raw_w[r].y, raw_w[r].z, raw_w[r].w};
                            float psum = 0.0f;
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                float f4[4];
                                fp8x4_to_f32x4(words[q], f4);
                                psum = fmaf(f4[0], x_f[q * 4 + 0], psum);
                                psum = fmaf(f4[1], x_f[q * 4 + 1], psum);
                                psum = fmaf(f4[2], x_f[q * 4 + 2], psum);
                                psum = fmaf(f4[3], x_f[q * 4 + 3], psum);
                            }
                            acc[0][r] = fmaf(psum, fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k), acc[0][r]);
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            const uint32_t words[4] = {raw_w[r].x, raw_w[r].y, raw_w[r].z, raw_w[r].w};
                            float w_f[16];
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                float f4[4];
                                fp8x4_to_f32x4(words[q], f4);
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) w_f[q * 4 + j] = f4[j];
                            }
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                const uint4 x_lo = *reinterpret_cast<const uint4*>(&s_x[t][s_off]);
                                const uint4 x_hi = *reinterpret_cast<const uint4*>(&s_x[t][s_off + 8]);
                                float x_lo_f[8], x_hi_f[8];
                                unpack_u4_bf16_to_f32x8(x_lo, x_lo_f);
                                unpack_u4_bf16_to_f32x8(x_hi, x_hi_f);
                                float psum = 0.0f;
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    psum = fmaf(w_f[j], x_lo_f[j], psum);
                                    psum = fmaf(w_f[j + 8], x_hi_f[j], psum);
                                }
                                acc[t][r] = fmaf(psum, fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k), acc[t][r]);
                            }
                        }
                    }
#endif
                } else {
                    const int32_t rem = min(16, K - k_off);
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        if (w_rows[r] == nullptr) continue;
                        if (rem == 16 && w_aligned16[r]) {
                            const uint4 raw = qwen::ld_global_evict_first_uint4(w_rows[r] + k_off);
                            for (int t = 0; t < M; ++t) {
                                fp8_dot16_accum(raw, &s_x[t][s_off], acc[t][r], fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k));
                            }
                        } else {
                            // Per-element scale keyed by k_off + j; rowwise the helper
                            // is if-constexpr 1.0f, so no scale load is added.
                            for (int32_t j = 0; j < rem; ++j) {
                                const float wv = fp8_e4m3_to_f32_fast(__ldg(w_rows[r] + k_off + j)) *
                                    fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off + j, scale_stride_k);
                                for (int t = 0; t < M; ++t) {
                                    acc[t][r] = fmaf(wv, decode_smem_x_to_f32(s_x[t][s_off + j]), acc[t][r]);
                                }
                            }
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
        const float scale = Block128 ? 1.0f : __ldg(row_scales + nr);
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t >= M) break;
            const float sum = qwen::warp_sum(acc[t][r]);
            if (lane == 0) {
                const float scaled = sum * scale;
                const int64_t out_off = static_cast<int64_t>(t) * N + nr;
                if constexpr (OutIsFp32) {
                    static_cast<float*>(output)[out_off] = scaled;
                } else {
                    static_cast<uint16_t*>(output)[out_off] = qwen::f32_to_bf16(scaled);
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Backward-compatible 1-row-per-warp alias (grid = (N+3)/4, block = 128).
template <int MaxM, bool OutIsFp32, bool Block128 = false>
__global__ void __launch_bounds__(128) gemm_fp8_rowwise_decode_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kChunk = (MaxM == 1) ? 4096 : ((MaxM <= 4) ? 2048 : ((MaxM <= 8) ? 1024 : 512));
    constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
    __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const bool has_n = n < N;
    const uint8_t* w_row = has_n ? (w_fp8 + static_cast<int64_t>(n) * K) : nullptr;
    const bool w_aligned16 = has_n && ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u);
    const int32_t scale_stride_k = (K + 127) >> 7; // block128 scale row stride; unused (1.0f) rowwise

    float acc[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) acc[t] = 0.0f;

    for (int32_t k_base = 0; k_base < K; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, K - k_base);
        for (int32_t t = 0; t < M; ++t) {
            stage_x_bf16_chunk<kChunk>(x_bf16, s_x[t], t, k_base, k_rem, K, tid, 128);
        }
        __syncthreads();

        if (has_n) {
            for (int32_t step_off = 0; step_off < k_rem; step_off += 512) {
                const int32_t k_local = step_off + lane * 16;
                if (k_local >= k_rem) break;
                const int32_t k_off = k_base + k_local;
                const int32_t s_off = pad136_idx(k_local);

                if (k_off + 16 <= K && w_aligned16) {
                    const uint4 raw = qwen::ld_global_evict_first_uint4(w_row + k_off);
                    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                    float w_f[16];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float f4[4];
                        fp8x4_to_f32x4(words[q], f4);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) w_f[q * 4 + j] = f4[j];
                    }
                    #pragma unroll
                    for (int t = 0; t < MaxM; ++t) {
                        if (t >= M) break;
                        const uint4 x_lo = *reinterpret_cast<const uint4*>(&s_x[t][s_off]);
                        const uint4 x_hi = *reinterpret_cast<const uint4*>(&s_x[t][s_off + 8]);
                        float x_lo_f[8], x_hi_f[8];
                        unpack_u4_bf16_to_f32x8(x_lo, x_lo_f);
                        unpack_u4_bf16_to_f32x8(x_hi, x_hi_f);
                        float partial = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            partial = fmaf(w_f[j], x_lo_f[j], partial);
                            partial = fmaf(w_f[j + 8], x_hi_f[j], partial);
                        }
                        acc[t] = fmaf(partial, fp8_block_scale_or_one<Block128>(row_scales, n, k_off, scale_stride_k), acc[t]);
                    }
                } else {
                    const int32_t rem = min(16, K - k_off);
                    // Per-element scale keyed by k_off + j; rowwise the helper is
                    // if-constexpr 1.0f, so no scale load is added.
                    for (int32_t j = 0; j < rem; ++j) {
                        const float wv = fp8_e4m3_to_f32_fast(__ldg(w_row + k_off + j)) *
                            fp8_block_scale_or_one<Block128>(row_scales, n, k_off + j, scale_stride_k);
                        for (int t = 0; t < M; ++t) {
                            acc[t] = fmaf(wv, qwen::bf16_to_f32(s_x[t][s_off + j]), acc[t]);
                        }
                    }
                }
            }
        }
        if (k_base + kChunk < K) {
            __syncthreads();
        }
    }

    if (has_n) {
        const float scale = Block128 ? 1.0f : __ldg(row_scales + n);
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t >= M) break;
            const float sum = qwen::warp_sum(acc[t]);
            if (lane == 0) {
                const float scaled = sum * scale;
                const int64_t out_off = static_cast<int64_t>(t) * N + n;
                if constexpr (OutIsFp32) {
                    static_cast<float*>(output)[out_off] = scaled;
                } else {
                    static_cast<uint16_t*>(output)[out_off] = qwen::f32_to_bf16(scaled);
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Fused Prefill FP8 -> BF16 Tensor Core GEMM (SM80 & SM89+ mma.sync.m16n8k16)
// Zero HBM dequant round-trip: 2-stage cp.async double buffering of BF16 A and
// raw FP8 B into SMEM, on-the-fly FP8->BF16 register unpack into mma B frag.
// BM=32 (128 threads, 2x2 warps) or BM=64 (256 threads, 4x2 warps), BN=64, BK=64.
// ---------------------------------------------------------------------------

template <int32_t BM, int32_t BN, int32_t BK, bool OutIsFp32, bool Block128 = false>
__global__ void __launch_bounds__(BM == 32 ? 128 : 256) gemm_fp8_rowwise_tc_prefill_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    static_assert(BN == 32 || BN == 64 || BN == 128, "BN must be 32, 64, or 128");
    static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
    qwen::qwen_pdl_wait();
    const int32_t scale_stride_k = (K + 127) >> 7; // block128 scale row stride; unused (1.0f) rowwise

    constexpr int32_t kStages = (BK == 32) ? 1 : 2;
    constexpr int32_t kABf16Stride = (BK == 32) ? 40 : BK; // BK=32 uses 80B padded stride (16B aligned, no swizzle overflow)
    constexpr int32_t kBStride = BK + 16; // 48 or 80 B -> 16B aligned + 0 bank conflicts on ld.shared
    constexpr int32_t kThreads = (BM == 32) ? 128 : 256;
    constexpr int32_t kWarpN = BN / 2;
    constexpr int32_t kNTiles = kWarpN / 8;
    constexpr int32_t kKSteps = BK / 32;
    constexpr int32_t kGroupM = 8;

    const int32_t m_tiles = (M + BM - 1) / BM;
    const int32_t n_tiles = (N + BN - 1) / BN;
    const int32_t tile_linear = static_cast<int32_t>(blockIdx.x);
    if (tile_linear >= m_tiles * n_tiles) {
        qwen::qwen_pdl_trigger();
        return;
    }

    // 2D L2-friendly CTA swizzle
    const int32_t tiles_per_group = kGroupM * n_tiles;
    const int32_t group_id = tile_linear / tiles_per_group;
    const int32_t first_m = group_id * kGroupM;
    const int32_t cur_group_m = min(kGroupM, m_tiles - first_m);
    const int32_t in_group = tile_linear - group_id * tiles_per_group;
    const int32_t m_tile = first_m + (in_group % cur_group_m);
    const int32_t n_tile = in_group / cur_group_m;

    const int32_t m0 = m_tile * BM;
    const int32_t n0 = n_tile * BN;

    __shared__ __align__(16) uint16_t sA[kStages][BM * kABf16Stride];
    __shared__ __align__(16) uint8_t sB[kStages][BN * kBStride];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr int32_t kAStride = BK + 16;
    __shared__ __align__(16) uint8_t sA_fp8[BM * kAStride];
    __shared__ float s_scale_a[BM];
#endif

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp >> 1; // 0..1 (BM=32) or 0..3 (BM=64)
    const int32_t warp_n = warp & 1;  // 0..1 -> kWarpN cols per warp (kNTiles x n8 tiles)
    const int32_t m_warp = m0 + warp_m * 16;
    const int32_t n_warp = n0 + warp_n * kWarpN;

    const bool a_async = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u);
    const bool b_async = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_fp8) & 15u) == 0u);
    auto a_smem_off = [&](int32_t r, int32_t c) -> int32_t {
        if constexpr (BK == 32) {
            return r * kABf16Stride + c;
        } else {
            return sm120_attn::swizzle_off<BK>(r, c);
        }
    };

    auto load_stage = [&](int32_t stage, int32_t k_base) {
        // Load A[BM, BK] BF16
        for (int32_t idx = tid * 8; idx < BM * BK; idx += kThreads * 8) {
            const int32_t r = idx / BK;
            const int32_t c = idx - r * BK;
            const int32_t gm = m0 + r;
            const int32_t gk = k_base + c;
            uint16_t* dst = sA[stage] + a_smem_off(r, c);
            if (a_async) {
                const bool in_bounds = (gm < M) && (gk < K);
                const int32_t bytes = in_bounds ? min(16, (K - gk) * 2) : 0;
                const void* src = in_bounds
                    ? static_cast<const void*>(x_bf16 + static_cast<int64_t>(gm) * K + gk)
                    : static_cast<const void*>(x_bf16);
                qwen::cp_async_16_zfill_saddr(qwen::smem_u32addr(dst), src, bytes);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst[j] = (gm < M && (gk + j) < K)
                        ? __ldg(x_bf16 + static_cast<int64_t>(gm) * K + gk + j)
                        : 0u;
                }
            }
        }
        // Load B[BN, BK] FP8
        for (int32_t idx = tid * 16; idx < BN * BK; idx += kThreads * 16) {
            const int32_t r = idx / BK;
            const int32_t c = idx - r * BK;
            const int32_t gn = n0 + r;
            const int32_t gk = k_base + c;
            uint8_t* dst = sB[stage] + r * kBStride + c;
            if (b_async) {
                const bool in_bounds = (gn < N) && (gk < K);
                const int32_t bytes = in_bounds ? min(16, K - gk) : 0;
                const void* src = in_bounds
                    ? static_cast<const void*>(w_fp8 + static_cast<int64_t>(gn) * K + gk)
                    : static_cast<const void*>(w_fp8);
                qwen::cp_async_16_zfill_saddr(qwen::smem_u32addr(dst), src, bytes);
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    dst[j] = (gn < N && (gk + j) < K)
                        ? __ldg(w_fp8 + static_cast<int64_t>(gn) * K + gk + j)
                        : 0u;
                }
            }
        }
    };

    const int32_t num_k_tiles = (K + BK - 1) / BK;
    if (num_k_tiles > 0) {
        load_stage(0, 0);
        if (a_async || b_async) {
            qwen::cp_async_commit();
            qwen::cp_async_wait<0>();
        }
        __syncthreads();
    }

    float c_acc[kNTiles][4] = {};
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;

    for (int32_t kt = 0; kt < num_k_tiles; ++kt) {
        const int32_t cur_stage = (kStages == 1) ? 0 : (kt & 1);
        const int32_t next_kt = kt + 1;
        if (kStages > 1 && next_kt < num_k_tiles) {
            load_stage(cur_stage ^ 1, next_kt * BK);
            if (a_async || b_async) {
                qwen::cp_async_commit();
            }
        }

        const uint16_t* curA = sA[cur_stage];
        const uint8_t* curB = sB[cur_stage];

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        {
            constexpr int32_t kGroupsPerRow = BK / 8; // 4 (BK=32) or 8 (BK=64)
            constexpr int32_t kRowsPerStep = kThreads / kGroupsPerRow;
            const int32_t row_in_step = tid / kGroupsPerRow;
            const int32_t col_grp = tid & (kGroupsPerRow - 1);
            const int32_t col = col_grp * 8;
            for (int32_t r_base = 0; r_base < BM; r_base += kRowsPerStep) {
                const int32_t r = r_base + row_in_step;
                const uint4 a_raw = *reinterpret_cast<const uint4*>(
                    curA + a_smem_off(r, col));
                float v[8];
                unpack_u4_bf16_to_f32x8(a_raw, v);
                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                    fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                if constexpr (BK == 64) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                const float scale_a = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
                const float inv_scale_a = 1.0f / scale_a;
                const uint16_t p0 = f32x2_to_fp8x2_sat(v[0] * inv_scale_a, v[1] * inv_scale_a);
                const uint16_t p1 = f32x2_to_fp8x2_sat(v[2] * inv_scale_a, v[3] * inv_scale_a);
                const uint16_t p2 = f32x2_to_fp8x2_sat(v[4] * inv_scale_a, v[5] * inv_scale_a);
                const uint16_t p3 = f32x2_to_fp8x2_sat(v[6] * inv_scale_a, v[7] * inv_scale_a);
                uint2 q2;
                q2.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
                q2.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
                *reinterpret_cast<uint2*>(sA_fp8 + r * kAStride + col) = q2;
                if (col_grp == 0) {
                    s_scale_a[r] = scale_a;
                }
            }
            __syncthreads();
        }

        float tile_c[kNTiles][4] = {};
        const int32_t mat_id = lane >> 3;
        const int32_t row_in_mat = lane & 7;
        const int32_t mat_m = (mat_id & 1) << 3;
        const int32_t mat_k = (mat_id >> 1) << 4;
        const int32_t m_atom = warp_m * 16;
        const uint32_t b_base_saddr = qwen::smem_u32addr(curB);

        #pragma unroll
        for (int32_t k_step = 0; k_step < kKSteps; ++k_step) {
            uint32_t a[4];
            sm120_attn::ldmatrix_x4(
                sA_fp8 + (m_atom + mat_m + row_in_mat) * kAStride + k_step * 32 + mat_k, a);
            const int32_t b_k0 = k_step * 32 + t_in_g * 4;
            const int32_t b_k1 = b_k0 + 16;
            #pragma unroll
            for (int32_t nt = 0; nt < kNTiles; ++nt) {
                const int32_t n_row = warp_n * kWarpN + nt * 8 + gid;
                const uint32_t b_row_off = static_cast<uint32_t>(n_row * kBStride);
                const uint32_t b[2] = {
                    qwen::ld_shared_u32(b_base_saddr + b_row_off + b_k0),
                    qwen::ld_shared_u32(b_base_saddr + b_row_off + b_k1)
                };
                mma_m16n8k32_e4m3(tile_c[nt], a, b, tile_c[nt]);
            }
        }

        const float sa0 = s_scale_a[m_atom + gid];
        const float sa1 = s_scale_a[m_atom + gid + 8];
        #pragma unroll
        for (int32_t nt = 0; nt < kNTiles; ++nt) {
            // Fragment columns for this lane are gn/gn+1 (see epilogue); the even pair never straddles a 128 block.
            const int32_t gn = n_warp + nt * 8 + t_in_g * 2;
            const float sb = (gn < N) ? fp8_block_scale_or_one<Block128>(row_scales, gn, kt * BK, scale_stride_k) : 0.0f;
            const float s0 = sa0 * sb;
            const float s1 = sa1 * sb;
            c_acc[nt][0] = fmaf(tile_c[nt][0], s0, c_acc[nt][0]);
            c_acc[nt][1] = fmaf(tile_c[nt][1], s0, c_acc[nt][1]);
            c_acc[nt][2] = fmaf(tile_c[nt][2], s1, c_acc[nt][2]);
            c_acc[nt][3] = fmaf(tile_c[nt][3], s1, c_acc[nt][3]);
        }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int32_t b_row_local = warp_n * kWarpN + gid;
        const int32_t a_row_local = warp_m * 16 + (lane & 15);
        float tile_c[kNTiles][4] = {};
        #pragma unroll
        for (int32_t k0 = 0; k0 < BK; k0 += 16) {
            uint32_t a[4];
            const int32_t a_col = k0 + ((lane >> 4) * 8);
            sm120_attn::ldmatrix_x4(curA + a_smem_off(a_row_local, a_col), a);

            const int32_t k_lo = k0 + t_in_g * 2;
            const int32_t k_hi = k0 + 8 + t_in_g * 2;
            #pragma unroll
            for (int32_t nt = 0; nt < kNTiles; ++nt) {
                const uint8_t* brow = curB + (b_row_local + nt * 8) * kBStride;
                const uint16_t p0 = *reinterpret_cast<const uint16_t*>(brow + k_lo);
                const uint16_t p1 = *reinterpret_cast<const uint16_t*>(brow + k_hi);
                // Exact unscaled FP8->BF16 (E4M3 is exact in BF16); the block
                // scale is applied in FP32 below, after this BK tile.
                const uint32_t b[2] = {fp8x2_to_bf16x2_packed(p0), fp8x2_to_bf16x2_packed(p1)};
                sm120_attn::mma_m16n8k16(a, b, tile_c[nt], static_cast<__nv_bfloat16*>(nullptr));
            }
        }
        #pragma unroll
        for (int32_t nt = 0; nt < kNTiles; ++nt) {
            // Fragment columns for this lane are gn/gn+1 (see epilogue); the even
            // pair never straddles a 128 block, and BK (32/64) with kt*BK never
            // straddles one either, so kt*BK keys this tile's block scale.
            const int32_t gn = n_warp + nt * 8 + t_in_g * 2;
            const float sb = (gn < N) ? fp8_block_scale_or_one<Block128>(row_scales, gn, kt * BK, scale_stride_k) : 0.0f;
            c_acc[nt][0] = fmaf(tile_c[nt][0], sb, c_acc[nt][0]);
            c_acc[nt][1] = fmaf(tile_c[nt][1], sb, c_acc[nt][1]);
            c_acc[nt][2] = fmaf(tile_c[nt][2], sb, c_acc[nt][2]);
            c_acc[nt][3] = fmaf(tile_c[nt][3], sb, c_acc[nt][3]);
        }
#else
        // Host/fallback unused for < sm_80
        (void)curA; (void)curB; (void)t_in_g;
#endif

        if (kStages > 1 && next_kt < num_k_tiles) {
            if (a_async || b_async) {
                qwen::cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    const int32_t gm0 = m_warp + gid;
    const int32_t gm1 = m_warp + gid + 8;
    #pragma unroll
    for (int32_t nt = 0; nt < kNTiles; ++nt) {
        const int32_t gn0 = n_warp + nt * 8 + t_in_g * 2;
        const int32_t gn1 = gn0 + 1;
        const float sc0 = Block128 ? 1.0f : ((gn0 < N) ? __ldg(row_scales + gn0) : 0.0f);
        const float sc1 = Block128 ? 1.0f : ((gn1 < N) ? __ldg(row_scales + gn1) : 0.0f);

        if (gm0 < M) {
            const int64_t row_off = static_cast<int64_t>(gm0) * N;
            const float v0 = c_acc[nt][0] * sc0;
            const float v1 = c_acc[nt][1] * sc1;
            if constexpr (OutIsFp32) {
                if (gn0 < N) static_cast<float*>(output)[row_off + gn0] = v0;
                if (gn1 < N) static_cast<float*>(output)[row_off + gn1] = v1;
            } else {
                uint16_t* dst_ptr = static_cast<uint16_t*>(output) + row_off + gn0;
                if (gn1 < N && ((reinterpret_cast<uintptr_t>(dst_ptr) & 3u) == 0u)) {
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(dst_ptr) = *reinterpret_cast<const uint32_t*>(&b2);
                } else {
                    if (gn0 < N) dst_ptr[0] = qwen::f32_to_bf16(v0);
                    if (gn1 < N) dst_ptr[1] = qwen::f32_to_bf16(v1);
                }
            }
        }
        if (gm1 < M) {
            const int64_t row_off = static_cast<int64_t>(gm1) * N;
            const float v0 = c_acc[nt][2] * sc0;
            const float v1 = c_acc[nt][3] * sc1;
            if constexpr (OutIsFp32) {
                if (gn0 < N) static_cast<float*>(output)[row_off + gn0] = v0;
                if (gn1 < N) static_cast<float*>(output)[row_off + gn1] = v1;
            } else {
                uint16_t* dst_ptr = static_cast<uint16_t*>(output) + row_off + gn0;
                if (gn1 < N && ((reinterpret_cast<uintptr_t>(dst_ptr) & 3u) == 0u)) {
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(dst_ptr) = *reinterpret_cast<const uint32_t*>(&b2);
                } else {
                    if (gn0 < N) dst_ptr[0] = qwen::f32_to_bf16(v0);
                    if (gn1 < N) dst_ptr[1] = qwen::f32_to_bf16(v1);
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Unified Inline Launcher for Dense FP8 Rowwise GEMM (M >= 1, Decode + Prefill)
// ---------------------------------------------------------------------------

template <typename KernelFn, typename... Args>
inline cudaError_t launch_dense_pdl_aware(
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

template <int32_t RowsPerWarp, bool Block128 = false>
inline cudaError_t dispatch_decode_mr_rows(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* row_scales,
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
                ? launch_dense_pdl_aware(gemm_fp8_rowwise_decode_mr_kernel<1, RowsPerWarp, true, 2048, Block128>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k)
                : launch_dense_pdl_aware(gemm_fp8_rowwise_decode_mr_kernel<1, RowsPerWarp, false, 2048, Block128>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k);
        }
        return out_is_fp32
            ? launch_dense_pdl_aware(gemm_fp8_rowwise_decode_mr_kernel<1, RowsPerWarp, true, 4096, Block128>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k)
            : launch_dense_pdl_aware(gemm_fp8_rowwise_decode_mr_kernel<1, RowsPerWarp, false, 4096, Block128>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k);
    } else if (m <= 4) {
        return out_is_fp32
            ? launch_dense_pdl_aware(gemm_fp8_rowwise_decode_mr_kernel<4, RowsPerWarp, true, 0, Block128>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k)
            : launch_dense_pdl_aware(gemm_fp8_rowwise_decode_mr_kernel<4, RowsPerWarp, false, 0, Block128>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k);
    } else if (m <= 8) {
        return out_is_fp32
            ? launch_dense_pdl_aware(gemm_fp8_rowwise_decode_mr_kernel<8, RowsPerWarp, true, 0, Block128>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k)
            : launch_dense_pdl_aware(gemm_fp8_rowwise_decode_mr_kernel<8, RowsPerWarp, false, 0, Block128>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k);
    } else {
        return out_is_fp32
            ? launch_dense_pdl_aware(gemm_fp8_rowwise_decode_mr_kernel<16, RowsPerWarp, true, 0, Block128>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k)
            : launch_dense_pdl_aware(gemm_fp8_rowwise_decode_mr_kernel<16, RowsPerWarp, false, 0, Block128>, grid, block, 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k);
    }
}

// ---------------------------------------------------------------------------
// P5a: SM120 cuBLASLt FP8xFP8 Fast Path (runtime dlopen, zero link-time dep)
// Measured on RTX PRO 6000 Blackwell (sm_120a):
//   M=8192, N=4096, K=2048: 0.199 ms (690.8 TF/s) vs 0.365 ms BF16 (1.83x!)
//   M=8192, N=8192, K=2048: 0.372 ms (739.7 TF/s) vs 0.670 ms BF16 (1.80x!)
// Opt-in via DRAGHAENGINE_DENSE_FP8_CUBLASLT=1 (exact per-row weight scales applied
// after K-reduction, per-tensor activation scale applied inside epilogue).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float atomic_max_f32_nonneg(float* addr, float val) {
    unsigned int* u = reinterpret_cast<unsigned int*>(addr);
    return __uint_as_float(atomicMax(u, __float_as_uint(val)));
}

__global__ void __launch_bounds__(256) fp8_act_amax_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t total_elems,
    float* __restrict__ d_amax
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float mx = 0.0f;
    for (int64_t i = idx; i < total_elems; i += stride) {
        const float v = fabsf(qwen::bf16_to_f32(x_bf16[i]));
        if (v > mx) mx = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    }
    __shared__ float s_mx[8];
    if ((threadIdx.x & 31) == 0) s_mx[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) bm = fmaxf(bm, s_mx[w]);
        atomic_max_f32_nonneg(d_amax, bm);
    }
}

__global__ void __launch_bounds__(256) fp8_act_quant_pertensor_kernel(
    const uint16_t* __restrict__ x_bf16,
    uint8_t* __restrict__ x_fp8,
    int64_t total_elems,
    const float* __restrict__ d_amax,
    float* __restrict__ d_act_scale
) {
    const float amax = fmaxf(*d_amax, 1e-12f);
    const float act_scale = amax * (1.0f / 448.0f);
    const float inv_scale = 448.0f / amax;
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_act_scale = act_scale;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < total_elems; i += stride) {
        x_fp8[i] = f32_to_fp8_e4m3_fast(qwen::bf16_to_f32(x_bf16[i]) * inv_scale);
    }
}

template <bool OutIsFp32>
__global__ void __launch_bounds__(256) fp8_rowscale_epilogue_kernel(
    void* __restrict__ output,
    const float* __restrict__ row_scales,
    const float* __restrict__ d_act_scale,
    int32_t m,
    int32_t n
) {
    const float a_sc = *d_act_scale;
    const int64_t total = static_cast<int64_t>(m) * n;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        const int32_t col = static_cast<int32_t>(i % n);
        const float sc = a_sc * __ldg(row_scales + col);
        if constexpr (OutIsFp32) {
            float* o = static_cast<float*>(output);
            o[i] *= sc;
        } else {
            uint16_t* o = static_cast<uint16_t*>(output);
            o[i] = qwen::f32_to_bf16(qwen::bf16_to_f32(o[i]) * sc);
        }
    }
}

inline bool dense_fp8_cublaslt_enabled() {
    const char* e = std::getenv("DRAGHAENGINE_DENSE_FP8_CUBLASLT");
    return e && e[0] && std::strcmp(e, "0") != 0;
}

#if QWEN_HAS_CUBLASLT_HEADER && !defined(_WIN32)
struct CublasLtApi {
    void* lib = nullptr;
    cublasStatus_t (*create)(cublasLtHandle_t*) = nullptr;
    cublasStatus_t (*desc_create)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t) = nullptr;
    cublasStatus_t (*desc_destroy)(cublasLtMatmulDesc_t) = nullptr;
    cublasStatus_t (*desc_set)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t) = nullptr;
    cublasStatus_t (*layout_create)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t) = nullptr;
    cublasStatus_t (*layout_destroy)(cublasLtMatrixLayout_t) = nullptr;
    cublasStatus_t (*pref_create)(cublasLtMatmulPreference_t*) = nullptr;
    cublasStatus_t (*pref_destroy)(cublasLtMatmulPreference_t) = nullptr;
    cublasStatus_t (*pref_set)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t) = nullptr;
    cublasStatus_t (*heuristic)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                                cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*) = nullptr;
    cublasStatus_t (*matmul)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*,
                             const void*, cublasLtMatrixLayout_t,
                             const void*, cublasLtMatrixLayout_t,
                             const void*, const void*, cublasLtMatrixLayout_t,
                             void*, cublasLtMatrixLayout_t,
                             const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t) = nullptr;
    bool ok = false;
};

inline const CublasLtApi& get_cublaslt_api() {
    static CublasLtApi api = []() {
        CublasLtApi a;
        const char* names[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
        for (const char* nm : names) {
            a.lib = dlopen(nm, RTLD_LAZY | RTLD_LOCAL);
            if (a.lib) break;
        }
        if (!a.lib) return a;
        a.create = reinterpret_cast<decltype(a.create)>(dlsym(a.lib, "cublasLtCreate"));
        a.desc_create = reinterpret_cast<decltype(a.desc_create)>(dlsym(a.lib, "cublasLtMatmulDescCreate"));
        a.desc_destroy = reinterpret_cast<decltype(a.desc_destroy)>(dlsym(a.lib, "cublasLtMatmulDescDestroy"));
        a.desc_set = reinterpret_cast<decltype(a.desc_set)>(dlsym(a.lib, "cublasLtMatmulDescSetAttribute"));
        a.layout_create = reinterpret_cast<decltype(a.layout_create)>(dlsym(a.lib, "cublasLtMatrixLayoutCreate"));
        a.layout_destroy = reinterpret_cast<decltype(a.layout_destroy)>(dlsym(a.lib, "cublasLtMatrixLayoutDestroy"));
        a.pref_create = reinterpret_cast<decltype(a.pref_create)>(dlsym(a.lib, "cublasLtMatmulPreferenceCreate"));
        a.pref_destroy = reinterpret_cast<decltype(a.pref_destroy)>(dlsym(a.lib, "cublasLtMatmulPreferenceDestroy"));
        a.pref_set = reinterpret_cast<decltype(a.pref_set)>(dlsym(a.lib, "cublasLtMatmulPreferenceSetAttribute"));
        a.heuristic = reinterpret_cast<decltype(a.heuristic)>(dlsym(a.lib, "cublasLtMatmulAlgoGetHeuristic"));
        a.matmul = reinterpret_cast<decltype(a.matmul)>(dlsym(a.lib, "cublasLtMatmul"));
        a.ok = a.create && a.desc_create && a.desc_destroy && a.desc_set &&
               a.layout_create && a.layout_destroy && a.pref_create && a.pref_destroy &&
               a.pref_set && a.heuristic && a.matmul;
        return a;
    }();
    return api;
}

inline bool try_launch_gemm_fp8_rowwise_cublaslt(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* row_scales,
    void* output,
    int32_t m,
    int32_t n,
    int32_t k,
    bool out_is_fp32,
    cudaStream_t stream
) {
    if (m < 256 || (m & 15) != 0 || (n & 15) != 0 || (k & 15) != 0) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;
    const CublasLtApi& api = get_cublaslt_api();
    if (!api.ok) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    static std::mutex mu;
    struct DevState {
        cublasLtHandle_t handle = nullptr;
        void* ws = nullptr;
        size_t ws_bytes = 0;
        uint8_t* x_fp8 = nullptr;
        size_t x_cap = 0;
        float* d_meta = nullptr; // [amax, act_scale, one]
    };
    static DevState states[16];
    std::lock_guard<std::mutex> lk(mu);
    DevState& st = states[dev];
    if (!st.handle) {
        if (api.create(&st.handle) != CUBLAS_STATUS_SUCCESS) return false;
        st.ws_bytes = 32ull * 1024 * 1024;
        if (cudaMalloc(&st.ws, st.ws_bytes) != cudaSuccess) { st.ws = nullptr; st.ws_bytes = 0; return false; }
        if (cudaMalloc(&st.d_meta, 3 * sizeof(float)) != cudaSuccess) return false;
        const float init[3] = {0.0f, 1.0f, 1.0f};
        cudaMemcpy(st.d_meta, init, sizeof(init), cudaMemcpyHostToDevice);
    }
    const size_t x_need = static_cast<size_t>(m) * static_cast<size_t>(k);
    if (st.x_cap < x_need) {
        if (st.x_fp8) cudaFree(st.x_fp8);
        st.x_fp8 = nullptr; st.x_cap = 0;
        if (cudaMalloc(&st.x_fp8, x_need) != cudaSuccess) return false;
        st.x_cap = x_need;
    }

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    if (api.desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    api.desc_set(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    api.desc_set(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    float* d_one = st.d_meta + 2;
    api.desc_set(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one, sizeof(d_one));
    api.desc_set(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one, sizeof(d_one));
    const cudaDataType_t out_dt = out_is_fp32 ? CUDA_R_32F : CUDA_R_16BF;
    if (api.layout_create(&la, CUDA_R_8F_E4M3, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        api.layout_create(&lb, CUDA_R_8F_E4M3, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        api.layout_create(&lc, out_dt, n, m, n) != CUBLAS_STATUS_SUCCESS ||
        api.pref_create(&pref) != CUBLAS_STATUS_SUCCESS) {
        if (la) api.layout_destroy(la);
        if (lb) api.layout_destroy(lb);
        if (lc) api.layout_destroy(lc);
        if (pref) api.pref_destroy(pref);
        api.desc_destroy(desc);
        return false;
    }
    api.pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &st.ws_bytes, sizeof(st.ws_bytes));
    cublasLtMatmulHeuristicResult_t hr{};
    int returned = 0;
    const bool found = (api.heuristic(st.handle, desc, la, lb, lc, lc, pref, 1, &hr, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0);
    if (!found) {
        api.pref_destroy(pref); api.layout_destroy(la); api.layout_destroy(lb); api.layout_destroy(lc); api.desc_destroy(desc);
        return false;
    }

    // Step 1: per-tensor amax + BF16 -> FP8 quant
    cudaMemsetAsync(st.d_meta, 0, sizeof(float), stream);
    const int64_t total_x = static_cast<int64_t>(x_need);
    const int q_blocks = static_cast<int>(std::min<int64_t>(256, (total_x + 255) / 256));
    fp8_act_amax_kernel<<<q_blocks, 256, 0, stream>>>(x_bf16, total_x, st.d_meta);
    fp8_act_quant_pertensor_kernel<<<q_blocks, 256, 0, stream>>>(x_bf16, st.x_fp8, total_x, st.d_meta, st.d_meta + 1);

    // Step 2: cuBLASLt FP8xFP8 GEMM (~700-740 TFLOP/s on SM120!)
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t mst = api.matmul(
        st.handle, desc, &alpha, w_fp8, la, st.x_fp8, lb, &beta,
        output, lc, output, lc, &hr.algo, st.ws, st.ws_bytes, stream);

    api.pref_destroy(pref);
    api.layout_destroy(la);
    api.layout_destroy(lb);
    api.layout_destroy(lc);
    api.desc_destroy(desc);
    if (mst != CUBLAS_STATUS_SUCCESS) return false;

    // Step 3: Exact per-row weight scale * per-tensor activation scale epilogue
    const int64_t total_o = static_cast<int64_t>(m) * n;
    const int e_blocks = static_cast<int>(std::min<int64_t>(1024, (total_o + 255) / 256));
    if (out_is_fp32) {
        fp8_rowscale_epilogue_kernel<true><<<e_blocks, 256, 0, stream>>>(output, row_scales, st.d_meta + 1, m, n);
    } else {
        fp8_rowscale_epilogue_kernel<false><<<e_blocks, 256, 0, stream>>>(output, row_scales, st.d_meta + 1, m, n);
    }
    return true;
}
#endif

template <bool Block128 = false>
inline cudaError_t launch_gemm_fp8_rowwise_nt(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* row_scales,
    void* output,
    int32_t m,
    int32_t n,
    int32_t k,
    bool out_is_fp32,
    bool enable_pdl,
    cudaStream_t stream
) {
#if QWEN_HAS_CUBLASLT_HEADER && !defined(_WIN32)
    if constexpr (!Block128) {
        if (m >= 256 && dense_fp8_cublaslt_enabled()) {
            if (try_launch_gemm_fp8_rowwise_cublaslt(
                    x_bf16, w_fp8, row_scales, output, m, n, k, out_is_fp32, stream)) {
                return cudaSuccess;
            }
        }
    }
#endif
    if (m <= 16) {
        if (m <= 4) {
            if (n >= 16384) {
                return dispatch_decode_mr_rows<8, Block128>(x_bf16, w_fp8, row_scales, output, m, n, k, out_is_fp32, enable_pdl, stream);
            } else {
                return dispatch_decode_mr_rows<1, Block128>(x_bf16, w_fp8, row_scales, output, m, n, k, out_is_fp32, enable_pdl, stream);
            }
        }
        if (n >= 16384) {
            return dispatch_decode_mr_rows<8, Block128>(x_bf16, w_fp8, row_scales, output, m, n, k, out_is_fp32, enable_pdl, stream);
        } else if (n >= 4096) {
            return dispatch_decode_mr_rows<4, Block128>(x_bf16, w_fp8, row_scales, output, m, n, k, out_is_fp32, enable_pdl, stream);
        } else if (n > 2048) {
            return dispatch_decode_mr_rows<2, Block128>(x_bf16, w_fp8, row_scales, output, m, n, k, out_is_fp32, enable_pdl, stream);
        } else {
            return dispatch_decode_mr_rows<1, Block128>(x_bf16, w_fp8, row_scales, output, m, n, k, out_is_fp32, enable_pdl, stream);
        }
    }

    // Prefill (m > 16): Fused 2-stage cp.async m16n8k32/m16n8k16 Tensor Core GEMM (0 HBM dequant round-trip)
    if (m <= 32) {
        const int32_t n_tiles = (n + 63) >> 6;
        const int32_t m_tiles = (m + 31) >> 5;
        const dim3 grid(static_cast<unsigned int>(m_tiles * n_tiles));
        return out_is_fp32
            ? launch_dense_pdl_aware(gemm_fp8_rowwise_tc_prefill_kernel<32, 64, 64, true, Block128>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k)
            : launch_dense_pdl_aware(gemm_fp8_rowwise_tc_prefill_kernel<32, 64, 64, false, Block128>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k);
    } else if (m > 64 && k <= 32 && n >= 128) {
        const int32_t n_tiles = (n + 127) >> 7;
        const int32_t m_tiles = (m + 63) >> 6;
        const dim3 grid(static_cast<unsigned int>(m_tiles * n_tiles));
        return out_is_fp32
            ? launch_dense_pdl_aware(gemm_fp8_rowwise_tc_prefill_kernel<64, 128, 32, true, Block128>, grid, dim3(256), 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k)
            : launch_dense_pdl_aware(gemm_fp8_rowwise_tc_prefill_kernel<64, 128, 32, false, Block128>, grid, dim3(256), 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k);
    } else if (m > 64 && n <= 32) {
        const int32_t m_tiles = (m + 31) >> 5;
        const dim3 grid(static_cast<unsigned int>(m_tiles));
        return out_is_fp32
            ? launch_dense_pdl_aware(gemm_fp8_rowwise_tc_prefill_kernel<32, 32, 64, true, Block128>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k)
            : launch_dense_pdl_aware(gemm_fp8_rowwise_tc_prefill_kernel<32, 32, 64, false, Block128>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k);
    } else if (m > 64 && n >= 128) {
        const int32_t n_tiles = (n + 127) >> 7;
        const int32_t m_tiles = (m + 63) >> 6;
        const dim3 grid(static_cast<unsigned int>(m_tiles * n_tiles));
        return out_is_fp32
            ? launch_dense_pdl_aware(gemm_fp8_rowwise_tc_prefill_kernel<64, 128, 64, true, Block128>, grid, dim3(256), 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k)
            : launch_dense_pdl_aware(gemm_fp8_rowwise_tc_prefill_kernel<64, 128, 64, false, Block128>, grid, dim3(256), 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k);
    } else {
        const int32_t n_tiles = (n + 63) >> 6;
        const int32_t m_tiles = (m + 63) >> 6;
        const dim3 grid(static_cast<unsigned int>(m_tiles * n_tiles));
        return out_is_fp32
            ? launch_dense_pdl_aware(gemm_fp8_rowwise_tc_prefill_kernel<64, 64, 64, true, Block128>, grid, dim3(256), 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k)
            : launch_dense_pdl_aware(gemm_fp8_rowwise_tc_prefill_kernel<64, 64, 64, false, Block128>, grid, dim3(256), 0, stream, enable_pdl, x_bf16, w_fp8, row_scales, output, m, n, k);
    }
}

// ---------------------------------------------------------------------------
// P5a: SM89+/SM120 Fast Block-128 Dense FP8 Prefill Kernel (BM=64, BN=64, BK=128)
// ---------------------------------------------------------------------------
// Key improvements over gemm_fp8_rowwise_tc_prefill_kernel (BK=64):
//   1. Quantizes BF16 activations A -> FP8 E4M3 (1x128 scale) DIRECTLY from
//      registers via 8-lane sub-warp shuffle (ZERO BF16 staging SMEM, ZERO
//      extra __syncthreads() per K-tile!).
//   2. 128-byte XOR-swizzled sA_fp8 and sB_fp8 -> ldmatrix_x4 on BOTH A and B
//      (4x fewer shared-memory load ops for B vs scalar ld_shared_u32).
//   3. BK=128 == exact 1x128 scale block -> 1 barrier & 1 scale promotion per
//      128 K elements (4x fewer barriers/K vs BK=64's 2 barriers/64-K).
//   4. 2-stage pipeline SMEM = 2*(8192 + 8192 + 256) = 33,280 B (32.5 KiB ->
//      2-3 CTAs/SM on SM120) with persistent M-swizzled grid for L2 reuse.
__device__ __forceinline__ int32_t swiz128_dense_off(int32_t row, int32_t c8) {
    return (row << 7) + ((c8 ^ (row & 7)) << 4);
}

template <bool OutIsFp32>
__global__ void __launch_bounds__(256, 2) gemm_fp8_block128_sm120_bk128_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ block_scales,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    qwen::qwen_pdl_wait();
    constexpr int32_t kBM = 64;
    constexpr int32_t kBN = 64;
    constexpr int32_t kBK = 128;
    constexpr int32_t kStages = 2;
    constexpr int32_t kThreads = 256;

    __shared__ __align__(16) uint8_t sA_fp8[kStages][kBM * kBK];
    __shared__ __align__(16) uint8_t sB_fp8[kStages][kBN * kBK];
    __shared__ __align__(16) float s_scale_a[kStages][kBM];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp >> 2;      // 0..1 (32 M rows per warp)
    const int32_t warp_n = warp & 3;       // 0..3 (16 N cols per warp)
    const int32_t m_warp = warp_m * 32;
    const int32_t n_warp = warp_n * 16;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;

    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const int32_t a_row_local = ((mat_id & 1) << 3) + row_in_mat;
    const int32_t a_kc = mat_id >> 1;      // 0 or 1
    const int32_t b_kc = mat_id & 1;       // 0 or 1

    const int32_t row_grp = tid >> 3;      // 0..31 (1 row per 8 threads)
    const int32_t col_grp = tid & 7;       // 0..7  (16 elems per thread)

    const int32_t m_tiles = (M + kBM - 1) / kBM;
    const int32_t n_tiles = N / kBN;
    const int32_t num_k_stages = K >> 7;
    const int32_t total_work = m_tiles * n_tiles;
    if (total_work <= 0 || num_k_stages <= 0) {
        qwen::qwen_pdl_trigger();
        return;
    }

    auto load_b_async = [&](int32_t stage, int32_t n0, int32_t k_stage) {
        const int32_t k_base = k_stage << 7;
        uint8_t* dst_base = sB_fp8[stage];
        #pragma unroll
        for (int32_t idx = tid; idx < kBN * 8; idx += kThreads) {
            const int32_t r = idx >> 3;
            const int32_t c8 = idx & 7;
            const int32_t gn = n0 + r;
            uint8_t* dst = dst_base + swiz128_dense_off(r, c8);
            qwen::cp_async_16_zfill_saddr(
                qwen::smem_u32addr(dst),
                w_fp8 + static_cast<size_t>(gn) * K + k_base + (c8 << 4),
                16);
        }
    };

    auto load_quant_a = [&](int32_t stage, int32_t m0, int32_t k_stage) {
        const int32_t k_base = k_stage << 7;
        uint8_t* dst_base = sA_fp8[stage];
        #pragma unroll
        for (int32_t r_pass = 0; r_pass < 2; ++r_pass) {
            const int32_t r = row_grp + r_pass * 32;
            const int32_t gm = m0 + r;
            float v[16];
            if (gm < M) {
                const uint16_t* src = x_bf16 + static_cast<size_t>(gm) * K + k_base + (col_grp << 4);
                const uint4 a0 = *reinterpret_cast<const uint4*>(src);
                const uint4 a1 = *reinterpret_cast<const uint4*>(src + 8);
                unpack_u4_bf16_to_f32x8(a0, *reinterpret_cast<float (*)[8]>(&v[0]));
                unpack_u4_bf16_to_f32x8(a1, *reinterpret_cast<float (*)[8]>(&v[8]));
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) v[j] = 0.0f;
            }
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                amax = fmaxf(amax, fabsf(v[j]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            const float scale_a = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
            const float inv_sa = 1.0f / scale_a;
            uint32_t q4[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t p0 = f32x2_to_fp8x2_sat(v[j * 4 + 0] * inv_sa, v[j * 4 + 1] * inv_sa);
                const uint16_t p1 = f32x2_to_fp8x2_sat(v[j * 4 + 2] * inv_sa, v[j * 4 + 3] * inv_sa);
                q4[j] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
            }
            *reinterpret_cast<uint4*>(dst_base + swiz128_dense_off(r, col_grp)) =
                make_uint4(q4[0], q4[1], q4[2], q4[3]);
            if (col_grp == 0) {
                s_scale_a[stage][r] = scale_a;
            }
        }
    };

    constexpr int32_t kSwizzleM = 8;
    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x);
         work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        const int32_t mg = work_idx / (kSwizzleM * n_tiles);
        const int32_t rem = work_idx - mg * (kSwizzleM * n_tiles);
        const int32_t m_rem = m_tiles - mg * kSwizzleM;
        const int32_t grp_m = (m_rem < kSwizzleM) ? m_rem : kSwizzleM;
        const int32_t m_tile = mg * kSwizzleM + (rem % grp_m);
        const int32_t n_tile = rem / grp_m;
        const int32_t m0 = m_tile * kBM;
        const int32_t n0 = n_tile * kBN;

        const float* sfb_row = block_scales + static_cast<size_t>(n0 >> 7) * num_k_stages;

        // Prologue: issue async B load + register-quant A for stage 0
        load_b_async(0, n0, 0);
        qwen::cp_async_commit();
        load_quant_a(0, m0, 0);
        qwen::cp_async_wait<0>();
        __syncthreads();

        float c_acc[2][2][4] = {};

        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            const int32_t cur = stage & 1;
            const bool has_next = (stage + 1 < num_k_stages);
            if (has_next) {
                const int32_t nxt = cur ^ 1;
                load_b_async(nxt, n0, stage + 1);
                qwen::cp_async_commit();
                // Overlap A quantization with async B fetch & MMA prep? Quant A writes to nxt buffer.
                load_quant_a(nxt, m0, stage + 1);
            }

            const uint8_t* curA = sA_fp8[cur];
            const uint8_t* curB = sB_fp8[cur];
            float blk[2][2][4] = {};

            #pragma unroll
            for (int32_t k_step = 0; k_step < 4; ++k_step) {
                uint32_t a[2][4];
                #pragma unroll
                for (int ma = 0; ma < 2; ++ma) {
                    const int32_t row = m_warp + ma * 16 + a_row_local;
                    sm120_attn::ldmatrix_x4(
                        curA + swiz128_dense_off(row, (k_step << 1) + a_kc), a[ma]);
                }
                const int32_t b_row = n_warp + ((mat_id >> 1) << 3) + row_in_mat;
                uint32_t b_pair[4];
                sm120_attn::ldmatrix_x4(
                    curB + swiz128_dense_off(b_row, (k_step << 1) + b_kc), b_pair);
                const uint32_t b0[2] = {b_pair[0], b_pair[1]};
                const uint32_t b1[2] = {b_pair[2], b_pair[3]};
                #pragma unroll
                for (int ma = 0; ma < 2; ++ma) {
                    mma_m16n8k32_e4m3(blk[ma][0], a[ma], b0, blk[ma][0]);
                    mma_m16n8k32_e4m3(blk[ma][1], a[ma], b1, blk[ma][1]);
                }
            }

            const float sfb = __ldg(sfb_row + stage);
            #pragma unroll
            for (int ma = 0; ma < 2; ++ma) {
                const int32_t r0 = m_warp + ma * 16 + gid;
                const float sa0 = s_scale_a[cur][r0] * sfb;
                const float sa1 = s_scale_a[cur][r0 + 8] * sfb;
                #pragma unroll
                for (int na = 0; na < 2; ++na) {
                    c_acc[ma][na][0] = fmaf(blk[ma][na][0], sa0, c_acc[ma][na][0]);
                    c_acc[ma][na][1] = fmaf(blk[ma][na][1], sa0, c_acc[ma][na][1]);
                    c_acc[ma][na][2] = fmaf(blk[ma][na][2], sa1, c_acc[ma][na][2]);
                    c_acc[ma][na][3] = fmaf(blk[ma][na][3], sa1, c_acc[ma][na][3]);
                }
            }

            if (has_next) {
                qwen::cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Vectorized epilogue
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            const int32_t gm0 = m0 + m_warp + ma * 16 + gid;
            const int32_t gm1 = gm0 + 8;
            #pragma unroll
            for (int na = 0; na < 2; ++na) {
                const int32_t gn0 = n0 + n_warp + na * 8 + t_in_g * 2;
                if (gm0 < M) {
                    const size_t off = static_cast<size_t>(gm0) * N + gn0;
                    if constexpr (OutIsFp32) {
                        *reinterpret_cast<float2*>(static_cast<float*>(output) + off) =
                            make_float2(c_acc[ma][na][0], c_acc[ma][na][1]);
                    } else {
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(c_acc[ma][na][0], c_acc[ma][na][1]);
                        *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(output) + off) =
                            *reinterpret_cast<const uint32_t*>(&b2);
                    }
                }
                if (gm1 < M) {
                    const size_t off = static_cast<size_t>(gm1) * N + gn0;
                    if constexpr (OutIsFp32) {
                        *reinterpret_cast<float2*>(static_cast<float*>(output) + off) =
                            make_float2(c_acc[ma][na][2], c_acc[ma][na][3]);
                    } else {
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(c_acc[ma][na][2], c_acc[ma][na][3]);
                        *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(output) + off) =
                            *reinterpret_cast<const uint32_t*>(&b2);
                    }
                }
            }
        }
        __syncthreads();
    }
    qwen::qwen_pdl_trigger();
#else
    (void)x_bf16; (void)w_fp8; (void)block_scales; (void)output; (void)M; (void)N; (void)K;
#endif
}

inline bool dense_fp8_bk128_enabled() {
    const char* e = std::getenv("DRAGHAENGINE_DENSE_FP8_BK128");
    return e && e[0] && std::strcmp(e, "0") != 0;
}

inline cudaError_t launch_gemm_fp8_block128_nt(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* block_scales,
    void* output,
    int32_t m,
    int32_t n,
    int32_t k,
    bool out_is_fp32,
    bool enable_pdl,
    cudaStream_t stream
) {
    if (m >= 64 && (n & 127) == 0 && (k & 127) == 0 &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_fp8) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u) &&
        dense_fp8_bk128_enabled()) {
        int dev = 0, major = 0, sm_count = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            (major >= 9 || (major == 8 && true))) {
            int minor = 0;
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            if (major >= 9 || (major == 8 && minor >= 9)) {
                const int32_t total_work = ((m + 63) / 64) * (n / 64);
                const int32_t ctas = std::max(1, std::min(total_work, sm_count * 2));
                return out_is_fp32
                    ? launch_dense_pdl_aware(
                          gemm_fp8_block128_sm120_bk128_kernel<true>,
                          dim3(static_cast<unsigned int>(ctas)), dim3(256), 0, stream, enable_pdl,
                          x_bf16, w_fp8, block_scales, output, m, n, k)
                    : launch_dense_pdl_aware(
                          gemm_fp8_block128_sm120_bk128_kernel<false>,
                          dim3(static_cast<unsigned int>(ctas)), dim3(256), 0, stream, enable_pdl,
                          x_bf16, w_fp8, block_scales, output, m, n, k);
            }
        }
    }
    return launch_gemm_fp8_rowwise_nt<true>(x_bf16, w_fp8, block_scales, output, m, n, k, out_is_fp32, enable_pdl, stream);
}

// ---------------------------------------------------------------------------
// Fused LM Head FP8 GEMM + Two-Stage Blockwise Greedy Argmax (M <= 16)
// Eliminates writing/reading M * vocab_size * 4 B (~1 MB/tok) logits buffer.
// ---------------------------------------------------------------------------

constexpr int32_t kLmHeadArgmaxMaxBlocks = 256;

template <int MaxM, int RowsPerWarp, int kFullKOverride = 0, bool Block128 = false>
__global__ void __launch_bounds__(128) lm_head_fp8_block_argmax_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    float* __restrict__ block_vals,    // [num_blocks, MaxM] or [M, num_blocks]
    int32_t* __restrict__ block_idxs,  // [M, num_blocks]
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t num_blocks
) {
    qwen::qwen_pdl_wait();
    // Use persistent x staging in SMEM when M * padded(K) <= 32 KiB (e.g. K=2048, M <= 8).
    // For larger M/K, fallback to per-tile kChunk staging.
    constexpr int32_t kTileRows = 4 * RowsPerWarp; // 32 rows per tile
    const int32_t total_tiles = (V + kTileRows - 1) / kTileRows;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t scale_stride_k = (K + 127) >> 7; // block128 scale row stride; unused (1.0f) rowwise

    constexpr int32_t kMaxFullK = (kFullKOverride > 0)
        ? kFullKOverride
        : ((MaxM == 1) ? 4096 : ((MaxM <= 4) ? 2048 : ((MaxM <= 8) ? 2048 : 512)));
    constexpr int32_t kSmemElems = (MaxM <= 8)
        ? (MaxM * ((kMaxFullK / 128) * 136))
        : (MaxM * ((512 / 128) * 136));
    __shared__ __align__(16) uint16_t s_x_raw[kSmemElems];

    const bool full_x_in_smem = (MaxM <= 8) && (K <= kMaxFullK);
    const int32_t smem_row_stride = full_x_in_smem
        ? (((K + 127) >> 7) * 136)
        : ((512 / 128) * 136);

    if (full_x_in_smem) {
        for (int32_t t = 0; t < M; ++t) {
            stage_x_decode_chunk<kMaxFullK>(x_bf16, s_x_raw + t * smem_row_stride, t, 0, K, K, tid, 128);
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

    auto consider = [&](int32_t t, float val, int32_t idx) {
        if (idx < V && (best_i[t] >= V || val > best_v[t] || (val == best_v[t] && idx < best_i[t]))) {
            best_v[t] = val;
            best_i[t] = idx;
        }
    };

    for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += num_blocks) {
        const int32_t n_base = (tile * 4 + warp) * RowsPerWarp;
        const uint8_t* w_rows[RowsPerWarp];
        bool w_aligned16[RowsPerWarp];
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int32_t nr = n_base + r;
            w_rows[r] = (nr < V) ? (w_fp8 + static_cast<int64_t>(nr) * K) : nullptr;
            w_aligned16[r] = (w_rows[r] != nullptr) && ((reinterpret_cast<uintptr_t>(w_rows[r]) & 15u) == 0u);
        }

        float acc[MaxM][RowsPerWarp];
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            #pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) acc[t][r] = 0.0f;
        }

        if (full_x_in_smem) {
            if (n_base < V) {
                const bool all_valid_aligned = (n_base + RowsPerWarp <= V) && w_aligned16[0] && ((K & 15) == 0);
                for (int32_t step_off = 0; step_off < K; step_off += 512) {
                    const int32_t k_off = step_off + lane * 16;
                    if (k_off >= K) break;
                    const int32_t s_off = pad136_idx(k_off);

                    if (k_off + 16 <= K && all_valid_aligned) {
                        uint4 raw_w[RowsPerWarp];
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            raw_w[r] = ld_global_stream_uint4(w_rows[r] + k_off);
                        }
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                        if constexpr (MaxM == 1) {
                            const uint4 x_lo = *reinterpret_cast<const uint4*>(&s_x_raw[s_off]);
                            const uint4 x_hi = *reinterpret_cast<const uint4*>(&s_x_raw[s_off + 8]);
                            const uint32_t xw[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                const uint32_t ww[4] = {raw_w[r].x, raw_w[r].y, raw_w[r].z, raw_w[r].w};
                                __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                                #pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                                    const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                                    h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw0), *reinterpret_cast<const __half2*>(&xw[2 * q + 0]), h_acc);
                                    h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw1), *reinterpret_cast<const __half2*>(&xw[2 * q + 1]), h_acc);
                                }
                                const float2 f2 = __half22float2(h_acc);
                                acc[0][r] = fmaf(f2.x + f2.y, 32.0f * fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k), acc[0][r]);
                            }
                        } else if constexpr (MaxM <= 4) {
                            uint32_t xw[MaxM][8];
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t < M) {
                                    const uint16_t* sx = s_x_raw + t * smem_row_stride;
                                    const uint4 x_lo = *reinterpret_cast<const uint4*>(&sx[s_off]);
                                    const uint4 x_hi = *reinterpret_cast<const uint4*>(&sx[s_off + 8]);
                                    xw[t][0] = x_lo.x; xw[t][1] = x_lo.y; xw[t][2] = x_lo.z; xw[t][3] = x_lo.w;
                                    xw[t][4] = x_hi.x; xw[t][5] = x_hi.y; xw[t][6] = x_hi.z; xw[t][7] = x_hi.w;
                                }
                            }
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                const uint32_t ww[4] = {raw_w[r].x, raw_w[r].y, raw_w[r].z, raw_w[r].w};
                                __half2 w_h2[8];
                                #pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                                    const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                                    w_h2[2 * q + 0] = *reinterpret_cast<const __half2*>(&hw0);
                                    w_h2[2 * q + 1] = *reinterpret_cast<const __half2*>(&hw1);
                                }
                                #pragma unroll
                                for (int t = 0; t < MaxM; ++t) {
                                    if (t >= M) break;
                                    __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        h_acc = __hfma2(w_h2[j], *reinterpret_cast<const __half2*>(&xw[t][j]), h_acc);
                                    }
                                    const float2 f2 = __half22float2(h_acc);
                                    acc[t][r] = fmaf(f2.x + f2.y, 32.0f * fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k), acc[t][r]);
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                const uint32_t ww[4] = {raw_w[r].x, raw_w[r].y, raw_w[r].z, raw_w[r].w};
                                __half2 w_h2[8];
                                #pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                                    const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                                    w_h2[2 * q + 0] = *reinterpret_cast<const __half2*>(&hw0);
                                    w_h2[2 * q + 1] = *reinterpret_cast<const __half2*>(&hw1);
                                }
                                #pragma unroll
                                for (int t = 0; t < MaxM; ++t) {
                                    if (t >= M) break;
                                    const uint16_t* sx = s_x_raw + t * smem_row_stride;
                                    const uint4 x_lo = *reinterpret_cast<const uint4*>(&sx[s_off]);
                                    const uint4 x_hi = *reinterpret_cast<const uint4*>(&sx[s_off + 8]);
                                    const uint32_t xw[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
                                    __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        h_acc = __hfma2(w_h2[j], *reinterpret_cast<const __half2*>(&xw[j]), h_acc);
                                    }
                                    const float2 f2 = __half22float2(h_acc);
                                    acc[t][r] = fmaf(f2.x + f2.y, 32.0f * fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k), acc[t][r]);
                                }
                            }
                        }
#else
                        if constexpr (MaxM == 1) {
                            const uint4 x_lo = *reinterpret_cast<const uint4*>(&s_x_raw[s_off]);
                            const uint4 x_hi = *reinterpret_cast<const uint4*>(&s_x_raw[s_off + 8]);
                            float x_f[16];
                            unpack_u4_bf16_to_f32x8(x_lo, *reinterpret_cast<float (*)[8]>(&x_f[0]));
                            unpack_u4_bf16_to_f32x8(x_hi, *reinterpret_cast<float (*)[8]>(&x_f[8]));
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                const uint32_t words[4] = {raw_w[r].x, raw_w[r].y, raw_w[r].z, raw_w[r].w};
                                float psum = 0.0f;
                                #pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    float f4[4];
                                    fp8x4_to_f32x4(words[q], f4);
                                    psum = fmaf(f4[0], x_f[q * 4 + 0], psum);
                                    psum = fmaf(f4[1], x_f[q * 4 + 1], psum);
                                    psum = fmaf(f4[2], x_f[q * 4 + 2], psum);
                                    psum = fmaf(f4[3], x_f[q * 4 + 3], psum);
                                }
                                acc[0][r] = fmaf(psum, fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k), acc[0][r]);
                            }
                        } else {
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                const uint32_t words[4] = {raw_w[r].x, raw_w[r].y, raw_w[r].z, raw_w[r].w};
                                float w_f[16];
                                #pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    float f4[4];
                                    fp8x4_to_f32x4(words[q], f4);
                                    #pragma unroll
                                    for (int j = 0; j < 4; ++j) w_f[q * 4 + j] = f4[j];
                                }
                                #pragma unroll
                                for (int t = 0; t < MaxM; ++t) {
                                    if (t >= M) break;
                                    const uint16_t* sx = s_x_raw + t * smem_row_stride;
                                    const uint4 x_lo = *reinterpret_cast<const uint4*>(&sx[s_off]);
                                    const uint4 x_hi = *reinterpret_cast<const uint4*>(&sx[s_off + 8]);
                                    float x_lo_f[8], x_hi_f[8];
                                    unpack_u4_bf16_to_f32x8(x_lo, x_lo_f);
                                    unpack_u4_bf16_to_f32x8(x_hi, x_hi_f);
                                    float psum = 0.0f;
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        psum = fmaf(w_f[j], x_lo_f[j], psum);
                                        psum = fmaf(w_f[j + 8], x_hi_f[j], psum);
                                    }
                                    acc[t][r] = fmaf(psum, fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k), acc[t][r]);
                                }
                            }
                        }
#endif
                    } else {
                        const int32_t rem = min(16, K - k_off);
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            if (w_rows[r] == nullptr) continue;
                            // Per-element scale keyed by k_off + j; rowwise the helper
                            // is if-constexpr 1.0f, so no scale load is added.
                            for (int32_t j = 0; j < rem; ++j) {
                                const float wv = fp8_e4m3_to_f32_fast(__ldg(w_rows[r] + k_off + j)) *
                                    fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off + j, scale_stride_k);
                                for (int t = 0; t < M; ++t) {
                                    acc[t][r] = fmaf(wv, decode_smem_x_to_f32(s_x_raw[t * smem_row_stride + s_off + j]), acc[t][r]);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (int32_t k_base = 0; k_base < K; k_base += 512) {
                const int32_t k_rem = min(512, K - k_base);
                for (int32_t t = 0; t < M; ++t) {
                    stage_x_decode_chunk<512>(x_bf16, s_x_raw + t * smem_row_stride, t, k_base, k_rem, K, tid, 128);
                }
                __syncthreads();
                if (n_base < V) {
                    const int32_t k_local = lane * 16;
                    if (k_local < k_rem) {
                        const int32_t k_off = k_base + k_local;
                        const int32_t s_off = pad136_idx(k_local);
                        const bool all_valid_aligned = (n_base + RowsPerWarp <= V) && w_aligned16[0] && ((K & 15) == 0) && (k_off + 16 <= K);
                        if (all_valid_aligned) {
                            uint4 raw_w[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                raw_w[r] = qwen::ld_global_evict_first_uint4(w_rows[r] + k_off);
                            }
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                #pragma unroll
                                for (int t = 0; t < MaxM; ++t) {
                                    if (t >= M) break;
                                    fp8_dot16_accum(raw_w[r], &s_x_raw[t * smem_row_stride + s_off], acc[t][r], fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off, scale_stride_k));
                                }
                            }
                        } else {
                            const int32_t rem = min(16, K - k_off);
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] == nullptr) continue;
                                // Per-element scale keyed by k_off + j; rowwise the helper
                                // is if-constexpr 1.0f, so no scale load is added.
                                for (int32_t j = 0; j < rem; ++j) {
                                    const float wv = fp8_e4m3_to_f32_fast(__ldg(w_rows[r] + k_off + j)) *
                                        fp8_block_scale_or_one<Block128>(row_scales, n_base + r, k_off + j, scale_stride_k);
                                    for (int t = 0; t < M; ++t) {
                                        acc[t][r] = fmaf(wv, decode_smem_x_to_f32(s_x_raw[t * smem_row_stride + s_off + j]), acc[t][r]);
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Reduce each row across its warp and update lane 0's running local argmax
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int32_t nr = n_base + r;
            if (nr >= V) break;
            const float scale = Block128 ? 1.0f : __ldg(row_scales + nr);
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

    // Reduce the 4 warps' (best_v[t], best_i[t]) in SMEM and write 1 pair per (t, blockIdx.x)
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

__global__ void __launch_bounds__(256) lm_head_argmax_reduce_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t* __restrict__ out_ids,
    int32_t num_rows,
    int32_t num_blocks,
    int32_t vocab_size
) {
    qwen::qwen_pdl_wait();
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r < num_rows) {
        const int32_t tid = static_cast<int32_t>(threadIdx.x);
        const int64_t row_off = static_cast<int64_t>(r) * num_blocks;
        float best_v = -INFINITY;
        int32_t best_i = vocab_size;
        for (int32_t c = tid; c < num_blocks; c += 256) {
            const float v = block_vals[row_off + c];
            const int32_t idx = block_idxs[row_off + c];
            if (idx < vocab_size && (best_i >= vocab_size || v > best_v || (v == best_v && idx < best_i))) {
                best_v = v;
                best_i = idx;
            }
        }
        #pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (oi < vocab_size && (best_i >= vocab_size || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        __shared__ float s_val[8];
        __shared__ int32_t s_idx[8];
        const int32_t lane = tid & 31;
        const int32_t warp = tid >> 5;
        if (lane == 0) {
            s_val[warp] = best_v;
            s_idx[warp] = best_i;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_val[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? s_idx[lane] : vocab_size;
            #pragma unroll
            for (int32_t off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (oi < vocab_size && (wi >= vocab_size || ov > wv || (ov == wv && oi < wi))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) out_ids[r] = (wi < vocab_size) ? wi : 0;
        }
    }
    qwen::qwen_pdl_trigger();
}

template <bool Block128 = false>
inline cudaError_t launch_lm_head_fp8_argmax_tile(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* row_scales,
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
    constexpr int32_t kRowsPerWarp = 8;
    const dim3 grid1(static_cast<unsigned int>(num_blocks));
    const dim3 block1(128);
    cudaError_t err = cudaSuccess;
    if (m == 1) {
        if (hidden_size <= 2048) {
            err = launch_dense_pdl_aware(
                lm_head_fp8_block_argmax_kernel<1, kRowsPerWarp, 2048, Block128>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp8, row_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else {
            err = launch_dense_pdl_aware(
                lm_head_fp8_block_argmax_kernel<1, kRowsPerWarp, 4096, Block128>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_fp8, row_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        }
    } else if (m <= 4) {
        err = launch_dense_pdl_aware(
            lm_head_fp8_block_argmax_kernel<4, kRowsPerWarp, 0, Block128>, grid1, block1, 0, stream, enable_pdl,
            x_bf16, w_fp8, row_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
    } else if (m <= 8) {
        err = launch_dense_pdl_aware(
            lm_head_fp8_block_argmax_kernel<8, kRowsPerWarp, 0, Block128>, grid1, block1, 0, stream, enable_pdl,
            x_bf16, w_fp8, row_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
    } else {
        err = launch_dense_pdl_aware(
            lm_head_fp8_block_argmax_kernel<16, kRowsPerWarp, 0, Block128>, grid1, block1, 0, stream, enable_pdl,
            x_bf16, w_fp8, row_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
    }
    if (err != cudaSuccess) return err;
    return launch_dense_pdl_aware(
        lm_head_argmax_reduce_kernel, dim3(static_cast<unsigned int>(m)), dim3(256), 0, stream, enable_pdl,
        block_vals, block_idxs, out_ids, m, num_blocks, vocab_size);
}

inline cudaError_t launch_lm_head_fp8_block128_argmax_tile(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* block_scales,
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
    return launch_lm_head_fp8_argmax_tile<true>(
        x_bf16, w_fp8, block_scales, out_ids, block_vals, block_idxs,
        m, vocab_size, hidden_size, num_blocks, enable_pdl, stream);
}

// ---------------------------------------------------------------------------
// Native Blackwell SM120 MXFP8 (E4M3 + VEC32_UE8M0 128x4 swizzled scales)
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ size_t mxfp8_sf_bytes(int32_t rows, int32_t k) {
    const size_t row_tiles = static_cast<size_t>((rows + 127) >> 7);
    const size_t kblk_tiles = static_cast<size_t>(((k >> 5) + 3) >> 2);
    return row_tiles * kblk_tiles * 512ull;
}

__device__ __forceinline__ size_t mxfp8_sf_offset(int32_t row, int32_t kblk, int32_t kblk_tiles) {
    const int32_t tile_r = row >> 7;
    const int32_t tile_k = kblk >> 2;
    const int32_t r_in = row & 127;
    const int32_t k_in = kblk & 3;
    const int32_t r_blk = r_in >> 5;
    const int32_t r_lane = r_in & 31;
    return (static_cast<size_t>(tile_r) * static_cast<size_t>(kblk_tiles) + static_cast<size_t>(tile_k)) * 512ull +
           static_cast<size_t>(r_lane) * 16ull +
           static_cast<size_t>(r_blk) * 4ull +
           static_cast<size_t>(k_in);
}

__device__ __forceinline__ uint8_t amax_to_ue8m0(float amax, float* inv_scale_out) {
    if (!(amax > 0.0f) || !isfinite(amax)) {
        *inv_scale_out = 1.0f;
        return 127u;
    }
    const float raw = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(raw);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) exp += 1;
    if (exp < 1) exp = 1;
    if (exp > 253) exp = 253;
    *inv_scale_out = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
    return static_cast<uint8_t>(exp);
}

// 4 threads per 32-element MXFP8 block: each thread loads uint4 (8 BF16s) and stores uint2 (8 FP8s).
// Covers padded_rows = ceil(rows/128)*128 so padded scale-tile rows are initialized to UE8M0 127 (1.0)
// without a separate cudaMemsetAsync launch. Requires K % 128 == 0 and 16B alignment on x/q_out.
__global__ void __launch_bounds__(256) quant_bf16_to_mxfp8_vec8_kernel(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ sf_out,
    int32_t rows,
    int32_t padded_rows,
    int32_t K,
    int32_t kblk_tiles
) {
    const int32_t tid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t blk_id = tid >> 2;
    const int32_t sub = tid & 3;
    const int32_t num_kblks = K >> 5;
    const int32_t total_blks = padded_rows * num_kblks;
    if (blk_id >= total_blks) return;

    const int32_t row = blk_id / num_kblks;
    const int32_t kblk = blk_id - row * num_kblks;
    if (row >= rows) {
        if (sub == 0) {
            sf_out[mxfp8_sf_offset(row, kblk, kblk_tiles)] = 127u;
        }
        return;
    }

    const int32_t col = (kblk << 5) + (sub << 3);
    const uint4 v4 = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * K + col);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    float f[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fp = __bfloat1622float2(p2[i]);
        f[2 * i] = fp.x;
        f[2 * i + 1] = fp.y;
        amax = fmaxf(amax, fmaxf(fabsf(fp.x), fabsf(fp.y)));
    }
    const unsigned grp_mask = 0xFu << ((static_cast<unsigned>(threadIdx.x) & 31u) & ~3u);
    amax = fmaxf(amax, __shfl_xor_sync(grp_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(grp_mask, amax, 2));

    float inv_sc;
    const uint8_t ue = amax_to_ue8m0(amax, &inv_sc);
    const uint16_t p0 = f32x2_to_fp8x2_sat(f[0] * inv_sc, f[1] * inv_sc);
    const uint16_t p1 = f32x2_to_fp8x2_sat(f[2] * inv_sc, f[3] * inv_sc);
    const uint16_t p2q = f32x2_to_fp8x2_sat(f[4] * inv_sc, f[5] * inv_sc);
    const uint16_t p3 = f32x2_to_fp8x2_sat(f[6] * inv_sc, f[7] * inv_sc);
    const uint2 packed = make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2q) | (static_cast<uint32_t>(p3) << 16));
    *reinterpret_cast<uint2*>(q_out + static_cast<int64_t>(row) * K + col) = packed;
    if (sub == 0) {
        sf_out[mxfp8_sf_offset(row, kblk, kblk_tiles)] = ue;
    }
}

inline cudaError_t launch_quant_bf16_to_mxfp8_vec32(
    const uint16_t* x_bf16,
    uint8_t* q_out,
    uint8_t* sf_out,
    int32_t rows,
    int32_t k,
    cudaStream_t stream
) {
    const int32_t padded_rows = (rows + 127) & ~127;
    const int32_t num_kblks = k >> 5;
    const int32_t kblk_tiles = (num_kblks + 3) >> 2;
    const int64_t total_threads = static_cast<int64_t>(padded_rows) * static_cast<int64_t>(num_kblks) * 4ll;
    const uint32_t blocks = static_cast<uint32_t>((total_threads + 255ll) / 256ll);
    quant_bf16_to_mxfp8_vec8_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(
        x_bf16, q_out, sf_out, rows, padded_rows, k, kblk_tiles);
    return cudaGetLastError();
}

} // namespace qwen::dense_fp8
