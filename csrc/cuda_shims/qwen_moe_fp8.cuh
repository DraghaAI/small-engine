#pragma once
#include "qwen_common.cuh"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__has_include)
#  if __has_include(<cuda_fp8.h>)
#    include <cuda_fp8.h>
#    define QWEN_MOE_HAS_CUDA_FP8 1
#  endif
#endif

namespace qwen::moe_ptx {

__device__ __forceinline__ uint32_t to_saddr(const void* smem_ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#else
    (void)smem_ptr;
    return 0u;
#endif
}

__device__ __forceinline__ void cp_async_16_zfill_saddr(
    uint32_t dst_saddr,
    const void* gmem_src,
    int32_t src_bytes
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_saddr), "l"(gmem_src), "r"(src_bytes));
#else
    (void)dst_saddr; (void)gmem_src; (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_16_l2_256b_saddr(
    uint32_t dst_saddr,
    const void* gmem_src
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(dst_saddr), "l"(gmem_src));
#else
    (void)dst_saddr; (void)gmem_src;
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

__device__ __forceinline__ uint32_t ld_shared_u32(uint32_t saddr) {
#if defined(__CUDA_ARCH__)
    uint32_t val;
    asm("ld.shared.u32 %0, [%1];\n" : "=r"(val) : "r"(saddr));
    return val;
#else
    (void)saddr;
    return 0u;
#endif
}

__device__ __forceinline__ void st_shared_u32(uint32_t saddr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(saddr), "r"(val) : "memory");
#else
    (void)saddr; (void)val;
#endif
}

__device__ __forceinline__ void st_shared_v4_u32(
    uint32_t saddr, uint32_t x, uint32_t y, uint32_t z, uint32_t w
) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(saddr), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
#else
    (void)saddr; (void)x; (void)y; (void)z; (void)w;
#endif
}

__device__ __forceinline__ float ld_shared_f32(uint32_t saddr) {
#if defined(__CUDA_ARCH__)
    float val;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(val) : "r"(saddr));
    return val;
#else
    (void)saddr;
    return 0.0f;
#endif
}

__device__ __forceinline__ void st_shared_f32(uint32_t saddr, float val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(saddr), "f"(val) : "memory");
#else
    (void)saddr; (void)val;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_saddr(uint32_t (&dst)[4], uint32_t saddr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(saddr)
    );
#else
    (void)dst; (void)saddr;
#endif
}

__device__ __forceinline__ void ldg_256_u64(const void* ptr, uint64_t (&dst)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.v4.u64 {%0, %1, %2, %3}, [%4];\n"
        : "=l"(dst[0]), "=l"(dst[1]), "=l"(dst[2]), "=l"(dst[3])
        : "l"(ptr));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint64_t* p = reinterpret_cast<const uint64_t*>(ptr);
    asm volatile(
        "ld.global.L1::evict_last.L2::256B.v2.u64 {%0, %1}, [%2];\n"
        : "=l"(dst[0]), "=l"(dst[1])
        : "l"(p));
    asm volatile(
        "ld.global.L1::evict_last.L2::256B.v2.u64 {%0, %1}, [%2];\n"
        : "=l"(dst[2]), "=l"(dst[3])
        : "l"(p + 2));
#else
    const uint4* u = reinterpret_cast<const uint4*>(ptr);
    const uint4 v0 = __ldg(u);
    const uint4 v1 = __ldg(u + 1);
    dst[0] = static_cast<uint64_t>(v0.x) | (static_cast<uint64_t>(v0.y) << 32);
    dst[1] = static_cast<uint64_t>(v0.z) | (static_cast<uint64_t>(v0.w) << 32);
    dst[2] = static_cast<uint64_t>(v1.x) | (static_cast<uint64_t>(v1.y) << 32);
    dst[3] = static_cast<uint64_t>(v1.z) | (static_cast<uint64_t>(v1.w) << 32);
#endif
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void ldg_256_u64_evict_first(const void* ptr, uint64_t (&dst)[4], uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    uint4 v0, v1;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w)
        : "l"(p4), "l"(pol));
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w)
        : "l"(p4 + 1), "l"(pol));
    dst[0] = static_cast<uint64_t>(v0.x) | (static_cast<uint64_t>(v0.y) << 32);
    dst[1] = static_cast<uint64_t>(v0.z) | (static_cast<uint64_t>(v0.w) << 32);
    dst[2] = static_cast<uint64_t>(v1.x) | (static_cast<uint64_t>(v1.y) << 32);
    dst[3] = static_cast<uint64_t>(v1.z) | (static_cast<uint64_t>(v1.w) << 32);
#else
    (void)pol;
    ldg_256_u64(ptr, dst);
#endif
}

__device__ __forceinline__ float fp8_e4m3_to_f32_sm80_reg(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t mag = static_cast<uint32_t>(b & 0x7Fu);
    if (mag == 0x7Fu) return __uint_as_float(sign | 0x7FC00000u);
    const uint32_t norm_bits = (mag << 20) + 0x3C000000u;
    const float f_norm = __uint_as_float(norm_bits);
    const float f_abs = (mag < 8u) ? fmaf(f_norm, 2.0f, -0x1.0p-6f) : f_norm;
    return __uint_as_float(__float_as_uint(f_abs) | sign);
}

__device__ __forceinline__ float fp8_e4m3_to_f32_reg(uint8_t b) {
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if ((b & 0x7Fu) == 0x7Fu) return __uint_as_float(((b & 0x80u) << 24) | 0x7FC00000u);
    const __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
#else
    return fp8_e4m3_to_f32_sm80_reg(b);
#endif
}

__device__ __forceinline__ void fp8x4_to_f32x4(uint32_t packed4, float (&out)[4]) {
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const uint16_t p0 = static_cast<uint16_t>(packed4 & 0xFFFFu);
    const uint16_t p1 = static_cast<uint16_t>(packed4 >> 16);
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(p0, __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(p1, __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    out[0] = ((p0 & 0x007Fu) == 0x007Fu) ? __uint_as_float(((p0 & 0x0080u) << 24) | 0x7FC00000u) : f0.x;
    out[1] = ((p0 & 0x7F00u) == 0x7F00u) ? __uint_as_float(((p0 & 0x8000u) << 16) | 0x7FC00000u) : f0.y;
    out[2] = ((p1 & 0x007Fu) == 0x007Fu) ? __uint_as_float(((p1 & 0x0080u) << 24) | 0x7FC00000u) : f1.x;
    out[3] = ((p1 & 0x7F00u) == 0x7F00u) ? __uint_as_float(((p1 & 0x8000u) << 16) | 0x7FC00000u) : f1.y;
#else
    out[0] = fp8_e4m3_to_f32_sm80_reg(static_cast<uint8_t>(packed4 & 0xFFu));
    out[1] = fp8_e4m3_to_f32_sm80_reg(static_cast<uint8_t>((packed4 >> 8) & 0xFFu));
    out[2] = fp8_e4m3_to_f32_sm80_reg(static_cast<uint8_t>((packed4 >> 16) & 0xFFu));
    out[3] = fp8_e4m3_to_f32_sm80_reg(static_cast<uint8_t>((packed4 >> 24) & 0xFFu));
#endif
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint16_t p2) {
    const float f0 = fp8_e4m3_to_f32_reg(static_cast<uint8_t>(p2 & 0xFFu));
    const float f1 = fp8_e4m3_to_f32_reg(static_cast<uint8_t>(p2 >> 8));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 val = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&val);
#else
    return static_cast<uint32_t>(qwen::f32_to_bf16(f0)) |
           (static_cast<uint32_t>(qwen::f32_to_bf16(f1)) << 16);
#endif
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
#if defined(QWEN_MOE_HAS_CUDA_FP8)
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
    int exp_biased = max(1, min(15, exp_unbiased + 7));
    const float step = ldexpf(1.0f, exp_biased - 7);
    int mant = __float2int_rn((a / step - 1.0f) * 8.0f);
    if (mant >= 8) {
        if (exp_biased == 15) {
            mant = 6;
        } else {
            ++exp_biased;
            mant = 0;
        }
    }
    if (exp_biased == 15 && mant >= 7) mant = 6;
    return static_cast<uint8_t>(sign | (exp_biased << 3) | (mant & 7));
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
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

template <typename T>
__device__ __forceinline__ const T* ldg_ptr(const T* const* table, int32_t idx) {
    static_assert(sizeof(const T*) == sizeof(unsigned long long), "64-bit pointers required");
    return reinterpret_cast<const T*>(
        static_cast<uintptr_t>(__ldg(reinterpret_cast<const unsigned long long*>(table) + idx)));
}

inline bool pdl_env_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_SM100_PDL");
        if (!env || !env[0]) return true;
        return std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

} // namespace qwen::moe_ptx

namespace qwen::moe {

struct __align__(16) QwenMoeWorkTile {
    int32_t expert;
    int32_t m_start;
    int32_t m_count;
    int32_t _pad;
};

struct ContiguousFp8Weights {
    const uint8_t* fp8;
    const float* sf;
    int64_t exp_w_stride;
    int64_t exp_sf_stride;

    __device__ __forceinline__ const uint8_t* expert_fp8(int32_t e) const {
        return fp8 + static_cast<int64_t>(e) * exp_w_stride;
    }
    __device__ __forceinline__ const float* expert_sf(int32_t e) const {
        return sf + static_cast<int64_t>(e) * exp_sf_stride;
    }
};

struct PtrTableFp8Weights {
    const uint8_t* const* fp8_ptrs;
    const float* const* sf_ptrs;

    __device__ __forceinline__ const uint8_t* expert_fp8(int32_t e) const {
        return qwen::moe_ptx::ldg_ptr(fp8_ptrs, e);
    }
    __device__ __forceinline__ const float* expert_sf(int32_t e) const {
        return qwen::moe_ptx::ldg_ptr(sf_ptrs, e);
    }
};

// Host-side opt-in gate for the SM100+/SM120a packed FP32 (f32x2) paths.
// Default false keeps every existing scalar / float4 path unchanged.
// Enable with DRAGHAENGINE_MOE_F32X2_PACKED=1 (or true/TRUE). Dispatch wiring lives in
// qwen_gemm_moe.cpp and is left to the integrator:
//   - scatter-combine: use moe_scatter_combine_f4_packed_kernel<OutIsFp32> in place
//     of moe_scatter_combine_f4_kernel when hidden % 4 == 0, y and out are 16B aligned,
//     and the device is SM100+ (compute capability major >= 10).
//   - BK64 regime B: instantiate moe_regime_b_gemm_kernel<kBM, kBN, kIsFc1,
//     WeightView, true> instead of the default kPackedScaleFma=false instantiation.
inline bool moe_f32x2_packed_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DRAGHAENGINE_MOE_F32X2_PACKED");
        if (!env || !env[0]) return false;
        return std::strcmp(env, "1") == 0 ||
               std::strcmp(env, "true") == 0 ||
               std::strcmp(env, "TRUE") == 0;
    }();
    return enabled;
}

// ---------------------------------------------------------------------------
// Backward-Compatible Single-Expert & Selected-Expert Matvec Kernels
// ---------------------------------------------------------------------------

__global__ void fp8_expert_dot_kernel(
    const uint16_t* x, const uint8_t* w, const float* scales,
    const int32_t* token_index, float* out, int32_t k, int32_t n) {
    __shared__ float scratch[8];
    const int col = blockIdx.x;
    if (col >= n) return;
    const int token = token_index == nullptr ? blockIdx.y : token_index[blockIdx.y];
    const int32_t scale_k_blocks = (k + 127) >> 7;
    const int32_t scale_n_idx = col >> 7;
    float sum = 0.0f;
    for (int base = 0; base < k; base += 128) {
        float block = 0.0f;
        const int stop = min(128, k - base);
        for (int i = threadIdx.x; i < stop; i += blockDim.x) {
            const int j = base + i;
            block = fmaf(qwen::bf16_to_f32(x[static_cast<int64_t>(token) * k + j]),
                moe_ptx::fp8_e4m3_to_f32_reg(w[static_cast<int64_t>(col) * k + j]), block);
        }
        block = qwen::block_sum(block, scratch);
        if (threadIdx.x == 0) {
            sum += block * scales[static_cast<int64_t>(scale_n_idx) * scale_k_blocks + (base >> 7)];
        }
    }
    if (threadIdx.x == 0) out[static_cast<int64_t>(token) * n + col] = sum;
}

__global__ void fp8_multiselect_dot_kernel(
    const uint16_t* x, const uint8_t* w, const float* scales,
    const int32_t* indices, const float* selected_weights, float* out,
    int32_t k, int32_t n, int32_t top_k,
    int64_t weight_stride, int64_t scale_stride) {
    __shared__ float scratch[8];
    const int col = blockIdx.x;
    if (col >= n) return;
    const int selected_slot = blockIdx.y % top_k;
    const int token = blockIdx.y / top_k;
    const int expert = indices[token * top_k + selected_slot];
    const float weight = selected_weights[token * top_k + selected_slot];
    if (weight == 0.0f) return;
    w += static_cast<int64_t>(expert) * weight_stride;
    scales += static_cast<int64_t>(expert) * scale_stride;
    const int32_t scale_k_blocks = (k + 127) >> 7;
    const int32_t scale_n_idx = col >> 7;
    float sum = 0.0f;
    for (int base = 0; base < k; base += 128) {
        float block = 0.0f;
        const int stop = min(128, k - base);
        for (int i = threadIdx.x; i < stop; i += blockDim.x) {
            const int j = base + i;
            block = fmaf(qwen::bf16_to_f32(x[static_cast<int64_t>(token) * k + j]),
                moe_ptx::fp8_e4m3_to_f32_reg(w[static_cast<int64_t>(col) * k + j]), block);
        }
        block = qwen::block_sum(block, scratch);
        if (threadIdx.x == 0) {
            sum += block * scales[static_cast<int64_t>(scale_n_idx) * scale_k_blocks + (base >> 7)];
        }
    }
    if (threadIdx.x == 0) atomicAdd(out + static_cast<int64_t>(token) * n + col, sum * weight);
}

// ---------------------------------------------------------------------------
// Warp-Parallel FP32 Softmax + Top-K + norm_topk_prob Router
// ---------------------------------------------------------------------------

// Fast register-only 1-warp-per-token kernel for experts <= 256 and top_k <= 32.
// Eliminates all serial threadIdx.x==0 bottlenecks via warp-shuffle softmax
// and per-lane insertion sort + warp-butterfly merge selection.
template <bool kVolatileRead>
__device__ __forceinline__ void router_topk_warp_from_row(
    const float* __restrict__ row,
    int32_t* __restrict__ indices,
    float* __restrict__ weights,
    int32_t tok,
    int32_t experts,
    int32_t top_k
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    float vals[8];
    float local_max = -INFINITY;
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const int32_t e = lane + i * 32;
        if (e < experts) {
            const float v = kVolatileRead
                ? *static_cast<const volatile float*>(row + e)
                : __ldg(row + e);
            vals[i] = v;
            local_max = fmaxf(local_max, v);
        } else {
            vals[i] = -INFINITY;
        }
    }
    const float maximum = moe_ptx::warp_max(local_max);

    float local_sum = 0.0f;
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const float ev = (lane + i * 32 < experts) ? expf(vals[i] - maximum) : 0.0f;
        vals[i] = ev;
        local_sum += ev;
    }
    const float inv_sum = 1.0f / moe_ptx::warp_sum(local_sum);
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        vals[i] = (lane + i * 32 < experts) ? (vals[i] * inv_sum) : -1.0f;
    }

    int32_t my_sel_idx = 0;
    float my_sel_w = 0.0f;

    for (int32_t step = 0; step < top_k; ++step) {
        float best_p = -1.0f;
        int32_t best_i = INT_MAX;
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const float p = vals[i];
            if (p > best_p) {
                best_p = p;
                best_i = lane + i * 32;
            }
        }
        #pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            const float op = __shfl_xor_sync(0xffffffffu, best_p, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (op > best_p || (op == best_p && oi < best_i)) {
                best_p = op;
                best_i = oi;
            }
        }
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            if (lane + i * 32 == best_i) {
                vals[i] = -1.0f;
            }
        }
        if (lane == step) {
            my_sel_idx = best_i;
            my_sel_w = best_p;
        }
    }

    const float selected_sum = moe_ptx::warp_sum((lane < top_k) ? my_sel_w : 0.0f);
    if (lane < top_k) {
        const int64_t out_off = static_cast<int64_t>(tok) * top_k + lane;
        indices[out_off] = my_sel_idx;
        weights[out_off] = my_sel_w / selected_sum;
    }
}

__global__ void __launch_bounds__(256) router_topk_warp_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ indices,
    float* __restrict__ weights,
    int32_t tokens,
    int32_t experts,
    int32_t top_k
) {
    const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x)) >> 5;
    if (warp_id >= tokens) return;
    const float* row = logits + static_cast<int64_t>(warp_id) * experts;
    router_topk_warp_from_row<false>(row, indices, weights, warp_id, experts, top_k);
}

// General block-parallel kernel for experts > 256 or top_k > 32 (top_k <= 256).
__global__ void __launch_bounds__(256) router_topk_block_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ indices,
    float* __restrict__ weights,
    int32_t experts,
    int32_t top_k
) {
    const int32_t token = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const float* row = logits + static_cast<int64_t>(token) * experts;

    __shared__ float s_red[8];
    __shared__ int32_t s_idx_red[8];
    __shared__ float s_sel_w[256];
    __shared__ int32_t s_sel_i[256];

    float local_max = -INFINITY;
    for (int32_t e = tid; e < experts; e += 256) {
        local_max = fmaxf(local_max, row[e]);
    }
    local_max = moe_ptx::warp_max(local_max);
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float wmax = (lane < 8) ? s_red[lane] : -INFINITY;
        wmax = moe_ptx::warp_max(wmax);
        if (lane == 0) s_red[0] = wmax;
    }
    __syncthreads();
    const float maximum = s_red[0];

    float local_sum = 0.0f;
    for (int32_t e = tid; e < experts; e += 256) {
        local_sum += expf(row[e] - maximum);
    }
    const float exp_sum = qwen::block_sum(local_sum, s_red);
    const float inv_sum = 1.0f / exp_sum;

    for (int32_t step = 0; step < top_k; ++step) {
        float best_p = -1.0f;
        int32_t best_i = INT_MAX;
        for (int32_t e = tid; e < experts; e += 256) {
            bool already = false;
            for (int32_t p = 0; p < step; ++p) {
                if (s_sel_i[p] == e) { already = true; break; }
            }
            if (!already) {
                const float prob = expf(row[e] - maximum) * inv_sum;
                if (prob > best_p || (prob == best_p && e < best_i)) {
                    best_p = prob;
                    best_i = e;
                }
            }
        }
        #pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            const float op = __shfl_xor_sync(0xffffffffu, best_p, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (op > best_p || (op == best_p && oi < best_i)) {
                best_p = op;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_red[warp] = best_p;
            s_idx_red[warp] = best_i;
        }
        __syncthreads();
        if (warp == 0) {
            float wp = (lane < 8) ? s_red[lane] : -1.0f;
            int32_t wi = (lane < 8) ? s_idx_red[lane] : INT_MAX;
            #pragma unroll
            for (int32_t off = 4; off > 0; off >>= 1) {
                const float op = __shfl_xor_sync(0xffffffffu, wp, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (op > wp || (op == wp && oi < wi)) {
                    wp = op;
                    wi = oi;
                }
            }
            if (lane == 0) {
                s_sel_w[step] = wp;
                s_sel_i[step] = wi;
            }
        }
        __syncthreads();
    }

    float sel_sum = 0.0f;
    for (int32_t j = tid; j < top_k; j += 256) {
        sel_sum += s_sel_w[j];
    }
    sel_sum = qwen::block_sum(sel_sum, s_red);
    for (int32_t j = tid; j < top_k; j += 256) {
        const int64_t out_off = static_cast<int64_t>(token) * top_k + j;
        indices[out_off] = s_sel_i[j];
        weights[out_off] = s_sel_w[j] / sel_sum;
    }
}

// Fused BF16 router matmul + softmax + top-k + renorm in a single kernel launch.
// Grid: (blocks_per_tok, tokens), Block: kWarps * 32.
// Requires experts <= 256, top_k <= 32, and done_cnt[0..tokens-1] pre-zeroed.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32) router_fused_topk_kernel(
    const uint16_t* __restrict__ activations,
    const uint16_t* __restrict__ router_weight,
    float* __restrict__ logits_buf,
    uint32_t* __restrict__ done_cnt,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int32_t hidden_size,
    int32_t experts,
    int32_t top_k
) {
    const int32_t tok = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_in_cta = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t global_warp = static_cast<int32_t>(blockIdx.x) * kWarps + warp_in_cta;
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * kWarps;

    const uint16_t* x_row = activations + static_cast<int64_t>(tok) * hidden_size;
    float* row_logits = logits_buf + static_cast<int64_t>(tok) * experts;
    const bool vec8 = ((hidden_size & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(router_weight)) & 15u) == 0u);

    for (int32_t e = global_warp; e < experts; e += total_warps) {
        const uint16_t* w_row = router_weight + static_cast<int64_t>(e) * hidden_size;
        float dot = 0.0f;
        if (vec8) {
            for (int32_t k = lane * 8; k < hidden_size; k += 256) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + k));
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + k));
                uint16_t xa[8], wa[8];
                std::memcpy(xa, &xv, 16);
                std::memcpy(wa, &wv, 16);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(qwen::bf16_to_f32(xa[j]), qwen::bf16_to_f32(wa[j]), dot);
                }
            }
        } else {
            for (int32_t k = lane; k < hidden_size; k += 32) {
                dot = fmaf(qwen::bf16_to_f32(__ldg(x_row + k)), qwen::bf16_to_f32(__ldg(w_row + k)), dot);
            }
        }
        dot = moe_ptx::warp_sum(dot);
        if (lane == 0) {
            row_logits[e] = dot;
        }
    }

    __syncthreads();
    __shared__ int32_t s_is_last;
    if (tid == 0) {
        s_is_last = 0;
        __threadfence();
        const uint32_t old = atomicAdd(&done_cnt[tok], 1u);
        if (old == static_cast<uint32_t>(gridDim.x) - 1u) {
            done_cnt[tok] = 0u;
            s_is_last = 1;
        }
    }
    __syncthreads();

    if (s_is_last && warp_in_cta == 0) {
        router_topk_warp_from_row<true>(row_logits, topk_indices, topk_weights, tok, experts, top_k);
    }
}

__global__ void __launch_bounds__(256) router_bf16_logits_kernel(
    const uint16_t* __restrict__ activations,
    const uint16_t* __restrict__ router_weight,
    float* __restrict__ logits,
    int32_t tokens,
    int32_t hidden_size,
    int32_t experts
) {
    const int32_t warp_in_row = (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x)) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t tok = static_cast<int32_t>(blockIdx.y);
    if (tok >= tokens || warp_in_row >= experts) return;

    const uint16_t* x_row = activations + static_cast<int64_t>(tok) * hidden_size;
    const uint16_t* w_row = router_weight + static_cast<int64_t>(warp_in_row) * hidden_size;
    float dot = 0.0f;
    const bool vec8 = ((hidden_size & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(w_row)) & 15u) == 0u);
    if (vec8) {
        for (int32_t k = lane * 8; k < hidden_size; k += 256) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + k));
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + k));
            uint16_t xa[8], wa[8];
            std::memcpy(xa, &xv, 16);
            std::memcpy(wa, &wv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fmaf(qwen::bf16_to_f32(xa[j]), qwen::bf16_to_f32(wa[j]), dot);
            }
        }
    } else {
        for (int32_t k = lane; k < hidden_size; k += 32) {
            dot = fmaf(qwen::bf16_to_f32(__ldg(x_row + k)), qwen::bf16_to_f32(__ldg(w_row + k)), dot);
        }
    }
    dot = moe_ptx::warp_sum(dot);
    if (lane == 0) {
        logits[static_cast<int64_t>(tok) * experts + warp_in_row] = dot;
    }
}

// ---------------------------------------------------------------------------
// GPU Routing Tile Emission (count, scan_and_tiles, emit_tiles, scatter_indices)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) moe_count_kernel(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ expert_counts,
    int32_t total_pairs,
    int32_t num_experts,
    bool use_smem_hist
) {
    extern __shared__ int32_t s_counts[];
    if (use_smem_hist) {
        for (int32_t e = static_cast<int32_t>(threadIdx.x); e < num_experts; e += static_cast<int32_t>(blockDim.x)) {
            s_counts[e] = 0;
        }
        __syncthreads();
    }
    const int32_t step = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);
    for (int32_t p = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
         p < total_pairs; p += step) {
        const int32_t e = topk_idx[p];
        const float rw = topk_w[p];
        if (e >= 0 && e < num_experts && rw != 0.0f) {
            if (use_smem_hist) atomicAdd(&s_counts[e], 1);
            else atomicAdd(&expert_counts[e], 1);
        }
    }
    if (use_smem_hist) {
        __syncthreads();
        for (int32_t e = static_cast<int32_t>(threadIdx.x); e < num_experts; e += static_cast<int32_t>(blockDim.x)) {
            const int32_t c = s_counts[e];
            if (c > 0) atomicAdd(&expert_counts[e], c);
        }
    }
}

__device__ __forceinline__ int32_t block_scan_inclusive_sum_256(int32_t val, int32_t* s_warps) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    if (lane == 31) s_warps[warp] = val;
    __syncthreads();
    if (warp == 0) {
        int32_t wv = (lane < 8) ? s_warps[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 8) s_warps[lane] = wv;
    }
    __syncthreads();
    const int32_t warp_prefix = (warp > 0) ? s_warps[warp - 1] : 0;
    return val + warp_prefix;
}

__global__ void __launch_bounds__(256) moe_scan_and_tiles_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ expert_tile_offsets,
    int32_t* __restrict__ d_num_tiles,
    int32_t num_experts,
    int32_t m_tile
) {
    __shared__ int32_t s_warps_tok[8];
    __shared__ int32_t s_warps_tile[8];
    int32_t running_tok = 0;
    int32_t running_tile = 0;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    for (int32_t base = 0; base < num_experts; base += 256) {
        const int32_t e = base + tid;
        const int32_t cnt = (e < num_experts) ? expert_counts[e] : 0;
        const int32_t tiles = (cnt > 0) ? ((cnt + m_tile - 1) / m_tile) : 0;

        const int32_t inc_tok = block_scan_inclusive_sum_256(cnt, s_warps_tok);
        const int32_t inc_tile = block_scan_inclusive_sum_256(tiles, s_warps_tile);

        if (e < num_experts) {
            const int32_t exc_tok = running_tok + inc_tok - cnt;
            expert_offsets[e] = exc_tok;
            expert_cursors[e] = exc_tok;
            expert_tile_offsets[e] = running_tile + inc_tile - tiles;
        }
        running_tok += s_warps_tok[7];
        running_tile += s_warps_tile[7];
        __syncthreads();
    }

    if (tid == 0) {
        expert_offsets[num_experts] = running_tok;
        *d_num_tiles = running_tile;
    }
}

__global__ void __launch_bounds__(128) moe_emit_tiles_kernel(
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_tile_offsets,
    QwenMoeWorkTile* __restrict__ work_tiles,
    int32_t m_tile
) {
    const int32_t e = static_cast<int32_t>(blockIdx.x);
    const int32_t cnt = expert_counts[e];
    if (cnt <= 0) return;
    const int32_t m_off = expert_offsets[e];
    const int32_t t_off = expert_tile_offsets[e];
    const int32_t num_t = (cnt + m_tile - 1) / m_tile;
    for (int32_t t = static_cast<int32_t>(threadIdx.x); t < num_t; t += static_cast<int32_t>(blockDim.x)) {
        const int32_t start = m_off + t * m_tile;
        const int32_t mc = min(m_tile, cnt - t * m_tile);
        work_tiles[t_off + t] = QwenMoeWorkTile{e, start, mc, 0};
    }
}

__global__ void __launch_bounds__(256) moe_scatter_indices_kernel(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ grouped_tok,
    float* __restrict__ grouped_rw,
    int32_t* __restrict__ slot_to_grouped,
    int32_t total_pairs,
    int32_t num_experts,
    int32_t top_k
) {
    const int32_t step = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);
    for (int32_t p = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
         p < total_pairs; p += step) {
        const int32_t e = topk_idx[p];
        const float rw = topk_w[p];
        if (e < 0 || e >= num_experts || rw == 0.0f) {
            if (slot_to_grouped) slot_to_grouped[p] = -1;
            continue;
        }
        const int32_t pos = atomicAdd(&expert_cursors[e], 1);
        grouped_tok[pos] = p / top_k;
        grouped_rw[pos] = rw;
        if (slot_to_grouped) slot_to_grouped[p] = pos;
    }
}

// Fused 1-CTA PDL routing kernel for decode/verify batches (num_experts <= 256, total_pairs <= 4096).
// Replaces cudaMemsetAsync + count + scan + emit_tiles + scatter_indices (5 GPU ops) with 1 SMEM-only launch.
__global__ void __launch_bounds__(256) moe_route_tiles_fused_single_cta_kernel(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ expert_tile_offsets,
    QwenMoeWorkTile* __restrict__ work_tiles,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ grouped_tok,
    float* __restrict__ grouped_rw,
    int32_t* __restrict__ slot_to_grouped,
    int32_t total_pairs,
    int32_t num_experts,
    int32_t top_k,
    int32_t m_tile
) {
    moe_ptx::pdl_wait();
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_cursors[256];
    __shared__ int32_t s_warps_tok[8];
    __shared__ int32_t s_warps_tile[8];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    s_counts[tid] = 0;
    __syncthreads();

    for (int32_t p = tid; p < total_pairs; p += 256) {
        const int32_t e = __ldg(topk_idx + p);
        const float rw = __ldg(topk_w + p);
        if (e >= 0 && e < num_experts && rw != 0.0f) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    const int32_t cnt = (tid < num_experts) ? s_counts[tid] : 0;
    const int32_t tiles = (cnt > 0) ? ((cnt + m_tile - 1) / m_tile) : 0;
    const int32_t inc_tok = block_scan_inclusive_sum_256(cnt, s_warps_tok);
    const int32_t inc_tile = block_scan_inclusive_sum_256(tiles, s_warps_tile);

    if (tid < num_experts) {
        const int32_t exc_tok = inc_tok - cnt;
        const int32_t exc_tile = inc_tile - tiles;
        expert_counts[tid] = cnt;
        expert_offsets[tid] = exc_tok;
        expert_tile_offsets[tid] = exc_tile;
        s_cursors[tid] = exc_tok;
        for (int32_t t = 0; t < tiles; ++t) {
            const int32_t start = exc_tok + t * m_tile;
            const int32_t mc = min(m_tile, cnt - t * m_tile);
            work_tiles[exc_tile + t] = QwenMoeWorkTile{tid, start, mc, 0};
        }
    }
    if (tid == 0) {
        expert_offsets[num_experts] = s_warps_tok[7];
        *d_num_tiles = s_warps_tile[7];
    }
    __syncthreads();

    for (int32_t p = tid; p < total_pairs; p += 256) {
        const int32_t e = __ldg(topk_idx + p);
        const float rw = __ldg(topk_w + p);
        if (e < 0 || e >= num_experts || rw == 0.0f) {
            if (slot_to_grouped) slot_to_grouped[p] = -1;
            continue;
        }
        const int32_t pos = atomicAdd(&s_cursors[e], 1);
        grouped_tok[pos] = p / top_k;
        grouped_rw[pos] = rw;
        if (slot_to_grouped) slot_to_grouped[p] = pos;
    }
    __syncthreads();

    if (tid < num_experts) {
        expert_cursors[tid] = s_cursors[tid];
    }
    moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// Regime A (Decode, T <= 64) Persistent FP8 E4M3 [128,128] MegaMoE
// ---------------------------------------------------------------------------

constexpr int32_t kRegimeAMT = 4;
constexpr int32_t kRegimeAKChunk = 1024;
constexpr int32_t kRegimeAXStride = (kRegimeAKChunk / 32) * 33; // 1056 floats (bank-conflict-free)

// Helper: 32-lane dot over 1024-K chunk (32 FP8 weights/lane via 256-bit load)
// with per-128-K weight_scale_inv promotion.
__device__ __forceinline__ void fp8_lane32_dot_chunk(
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ w_scale_row,
    const float* __restrict__ s_x,
    int32_t m_count,
    int32_t k_base,
    int32_t K,
    int32_t lane,
    float* acc
) {
    const int32_t k_off = k_base + lane * 32;
    if (k_off >= K) return;

    const float scale = __ldg(w_scale_row + (k_off >> 7));
    float w_f[32];
    const uintptr_t addr = reinterpret_cast<uintptr_t>(w_row + k_off);
    if (k_off + 32 <= K && ((addr & 31u) == 0u)) {
        uint64_t raw[4];
        moe_ptx::ldg_256_u64_evict_first(w_row + k_off, raw, moe_ptx::l2_evict_first_policy());
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t lo = static_cast<uint32_t>(raw[q]);
            const uint32_t hi = static_cast<uint32_t>(raw[q] >> 32);
            float f_lo[4], f_hi[4];
            moe_ptx::fp8x4_to_f32x4(lo, f_lo);
            moe_ptx::fp8x4_to_f32x4(hi, f_hi);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                w_f[q * 8 + j] = f_lo[j];
                w_f[q * 8 + 4 + j] = f_hi[j];
            }
        }
    } else {
        const int32_t rem = min(32, K - k_off);
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            w_f[j] = (j < rem) ? moe_ptx::fp8_e4m3_to_f32_reg(__ldg(w_row + k_off + j)) : 0.0f;
        }
    }

    const int32_t xs_lane_off = lane * 33;
    #pragma unroll
    for (int32_t m = 0; m < kRegimeAMT; ++m) {
        if (m >= m_count) break;
        const float* xm = s_x + m * kRegimeAXStride + xs_lane_off;
        float partial = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            partial = fmaf(w_f[j], xm[j], partial);
        }
        acc[m] = fmaf(partial, scale, acc[m]);
    }
}

// Fused 1-kernel Regime A for inter <= 512:
// FC1(gate+up) -> SiLU in SMEM (512 floats/tok = 2 KB/tok) -> FC2 + weighted scatter-add.
template <bool ActIsFp32>
__global__ void __launch_bounds__(256) moe_regime_a_fused_kernel(
    const void* __restrict__ x_ptr,
    const uint8_t* __restrict__ w13_fp8,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ w2_fp8,
    const float* __restrict__ w2_scale_inv,
    const int32_t* __restrict__ grouped_tok,
    const float* __restrict__ grouped_rw,
    const QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    float* __restrict__ out_f32,
    int32_t hidden,
    int32_t inter
) {
    moe_ptx::pdl_wait();
    __shared__ float s_x[kRegimeAMT * kRegimeAXStride];
    __shared__ float s_gate[kRegimeAMT * 512]; // Reused as s_mid after SiLU
    __shared__ float s_up[kRegimeAMT * 512];
    __shared__ int32_t s_tok[kRegimeAMT];
    __shared__ float s_rw[kRegimeAMT];

    const int32_t num_tiles = *d_num_tiles;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t hw_id = tid >> 4;
    const int32_t lane16 = tid & 15;

    const int32_t w13_k_blocks = (hidden + 127) >> 7;
    const int32_t w13_n_blocks = (2 * inter + 127) >> 7;
    const int64_t w13_exp_stride = static_cast<int64_t>(2 * inter) * hidden;
    const int64_t w13_sf_exp_stride = static_cast<int64_t>(w13_n_blocks) * w13_k_blocks;

    const int32_t w2_k_blocks = (inter + 127) >> 7;
    const int32_t w2_n_blocks = (hidden + 127) >> 7;
    const int64_t w2_exp_stride = static_cast<int64_t>(hidden) * inter;
    const int64_t w2_sf_exp_stride = static_cast<int64_t>(w2_n_blocks) * w2_k_blocks;

    for (int32_t tile_idx = static_cast<int32_t>(blockIdx.x); tile_idx < num_tiles;
         tile_idx += static_cast<int32_t>(gridDim.x)) {
        const QwenMoeWorkTile tile = work_tiles[tile_idx];
        const int32_t mc = tile.m_count;
        if (tid < mc) {
            s_tok[tid] = grouped_tok[tile.m_start + tid];
            s_rw[tid] = grouped_rw[tile.m_start + tid];
        }
        for (int32_t idx = tid; idx < mc * inter; idx += 256) {
            const int32_t m = idx / inter;
            const int32_t c = idx - m * inter;
            s_gate[m * 512 + c] = 0.0f;
            s_up[m * 512 + c] = 0.0f;
        }
        __syncthreads();

        const uint8_t* w13_exp = w13_fp8 + static_cast<int64_t>(tile.expert) * w13_exp_stride;
        const float* w13_sf_exp = w13_scale_inv + static_cast<int64_t>(tile.expert) * w13_sf_exp_stride;

        // FC1: gate + up accumulation over 1024-K chunks
        for (int32_t k_base = 0; k_base < hidden; k_base += kRegimeAKChunk) {
            const int32_t k_rem = min(kRegimeAKChunk, hidden - k_base);
            for (int32_t m = 0; m < mc; ++m) {
                const int32_t tok = s_tok[m];
                float* xm = s_x + m * kRegimeAXStride;
                for (int32_t j = tid; j < k_rem; j += 256) {
                    const int64_t off = static_cast<int64_t>(tok) * hidden + k_base + j;
                    const float val = ActIsFp32
                        ? __ldg(static_cast<const float*>(x_ptr) + off)
                        : qwen::bf16_to_f32(__ldg(static_cast<const uint16_t*>(x_ptr) + off));
                    xm[(j >> 5) * 33 + (j & 31)] = val;
                }
            }
            __syncthreads();

            for (int32_t col = warp; col < inter; col += 8) {
                float g_acc[kRegimeAMT] = {};
                float u_acc[kRegimeAMT] = {};
                const uint8_t* gw = w13_exp + static_cast<int64_t>(col) * hidden;
                const float* gsf = w13_sf_exp + static_cast<int64_t>(col >> 7) * w13_k_blocks;
                const uint8_t* uw = w13_exp + static_cast<int64_t>(inter + col) * hidden;
                const float* usf = w13_sf_exp + static_cast<int64_t>((inter + col) >> 7) * w13_k_blocks;

                fp8_lane32_dot_chunk(gw, gsf, s_x, mc, k_base, hidden, lane, g_acc);
                fp8_lane32_dot_chunk(uw, usf, s_x, mc, k_base, hidden, lane, u_acc);

                #pragma unroll
                for (int32_t m = 0; m < kRegimeAMT; ++m) {
                    if (m >= mc) break;
                    const float vg = moe_ptx::warp_sum(g_acc[m]);
                    const float vu = moe_ptx::warp_sum(u_acc[m]);
                    if (lane == 0) {
                        s_gate[m * 512 + col] += vg;
                        s_up[m * 512 + col] += vu;
                    }
                }
            }
            __syncthreads();
        }

        // Fused SiLU(gate) * up in SMEM (in-place into s_gate -> s_mid)
        for (int32_t idx = tid; idx < mc * inter; idx += 256) {
            const int32_t m = idx / inter;
            const int32_t c = idx - m * inter;
            const float g = s_gate[m * 512 + c];
            const float u = s_up[m * 512 + c];
            s_gate[m * 512 + c] = qwen::silu(g) * u;
        }
        __syncthreads();

        // FC2 + weighted scatter-add: 16 half-warps of 16 lanes (16 * 32 = 512 >= inter)
        const uint8_t* w2_exp = w2_fp8 + static_cast<int64_t>(tile.expert) * w2_exp_stride;
        const float* w2_sf_exp = w2_scale_inv + static_cast<int64_t>(tile.expert) * w2_sf_exp_stride;
        const int32_t k_off = lane16 * 32;

        for (int32_t col = hw_id; col < hidden; col += 16) {
            float acc[kRegimeAMT] = {};
            if (k_off < inter) {
                const uint8_t* w2_row = w2_exp + static_cast<int64_t>(col) * inter;
                const float scale = __ldg(w2_sf_exp + static_cast<int64_t>(col >> 7) * w2_k_blocks + (k_off >> 7));
                float w_f[32];
                const uintptr_t addr = reinterpret_cast<uintptr_t>(w2_row + k_off);
                if (k_off + 32 <= inter && ((addr & 31u) == 0u)) {
                    uint64_t raw[4];
                    moe_ptx::ldg_256_u64(w2_row + k_off, raw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t lo = static_cast<uint32_t>(raw[q]);
                        const uint32_t hi = static_cast<uint32_t>(raw[q] >> 32);
                        float f_lo[4], f_hi[4];
                        moe_ptx::fp8x4_to_f32x4(lo, f_lo);
                        moe_ptx::fp8x4_to_f32x4(hi, f_hi);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            w_f[q * 8 + j] = f_lo[j];
                            w_f[q * 8 + 4 + j] = f_hi[j];
                        }
                    }
                } else {
                    const int32_t rem = min(32, inter - k_off);
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        w_f[j] = (j < rem) ? moe_ptx::fp8_e4m3_to_f32_reg(__ldg(w2_row + k_off + j)) : 0.0f;
                    }
                }
                #pragma unroll
                for (int32_t m = 0; m < kRegimeAMT; ++m) {
                    if (m >= mc) break;
                    const float* mid_m = s_gate + m * 512 + k_off;
                    float partial = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        partial = fmaf(w_f[j], mid_m[j], partial);
                    }
                    acc[m] = partial * scale;
                }
            }
            #pragma unroll
            for (int32_t m = 0; m < kRegimeAMT; ++m) {
                if (m >= mc) break;
                float sum = acc[m];
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
                }
                if (lane16 == 0) {
                    atomicAdd(out_f32 + static_cast<int64_t>(s_tok[m]) * hidden + col, sum * s_rw[m]);
                }
            }
        }
        __syncthreads();
    }
    moe_ptx::pdl_trigger();
}

constexpr int32_t kFp8DecodeFc1Chunk = 2048;
constexpr int32_t kFp8DecodeFc1Stride = (kFp8DecodeFc1Chunk / 32) * 33; // 2112 floats (8448 B)
constexpr int32_t kFp8DecodeFc2Chunk = 512;
constexpr int32_t kFp8DecodeFc2Stride = (kFp8DecodeFc2Chunk / 32) * 33; // 528 floats
constexpr int32_t kFp8DecodeFc2ExpBatch = 16;

// Direct Split-N Decode FC1 Kernel for tokens <= 8 (4 rows/warp, 8 rows/CTA, 64 threads/CTA).
// Reuses register activations across 4 gate + 4 up rows with 16-byte evict_first weight loads.
template <bool ActIsFp32, typename WeightView>
__global__ void __launch_bounds__(64) moe_fp8_decode_fc1_direct_kernel(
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
    moe_ptx::pdl_wait();
    __shared__ float s_x[kFp8DecodeFc1Stride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t col0 = static_cast<int32_t>(blockIdx.x) * 8 + warp * 4;
    const int32_t slot = static_cast<int32_t>(blockIdx.y);
    if (slot >= tokens * top_k) {
        moe_ptx::pdl_trigger();
        return;
    }

    const int32_t tok = slot / top_k;
    const int32_t expert = topk_indices[slot];
    const float rw = topk_weights[slot];
    if (expert < 0 || expert >= num_experts || rw == 0.0f) {
        if (lane == 0) {
            const int64_t row_off = static_cast<int64_t>(slot) * inter;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (col0 + r < inter) mid_f32[row_off + col0 + r] = 0.0f;
            }
        }
        moe_ptx::pdl_trigger();
        return;
    }

    const int32_t k_blocks = (hidden + 127) >> 7;
    const uint8_t* w_exp = w_view.expert_fp8(expert);
    const float* sf_exp = w_view.expert_sf(expert);

    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int32_t k_base = 0; k_base < hidden; k_base += kFp8DecodeFc1Chunk) {
        const int32_t k_rem = min(kFp8DecodeFc1Chunk, hidden - k_base);
        const int64_t x_base_off = static_cast<int64_t>(tok) * hidden + k_base;
        if constexpr (ActIsFp32) {
            const float* xp_g = static_cast<const float*>(x_ptr) + x_base_off;
            if (((k_rem & 3) == 0) && ((reinterpret_cast<uintptr_t>(xp_g) & 15u) == 0u)) {
                const int32_t n4 = k_rem >> 2;
                const float4* x4 = reinterpret_cast<const float4*>(xp_g);
                for (int32_t idx = tid; idx < n4; idx += 64) {
                    const float4 v = __ldg(x4 + idx);
                    const int32_t elem = idx << 2;
                    const int32_t d_off = (elem >> 5) * 33 + (elem & 31);
                    s_x[d_off + 0] = v.x;
                    s_x[d_off + 1] = v.y;
                    s_x[d_off + 2] = v.z;
                    s_x[d_off + 3] = v.w;
                }
            } else {
                for (int32_t j = tid; j < k_rem; j += 64) {
                    s_x[(j >> 5) * 33 + (j & 31)] = __ldg(xp_g + j);
                }
            }
        } else {
            const uint16_t* xp_g = static_cast<const uint16_t*>(x_ptr) + x_base_off;
            if (((k_rem & 7) == 0) && ((reinterpret_cast<uintptr_t>(xp_g) & 15u) == 0u)) {
                const int32_t n8 = k_rem >> 3;
                const uint4* x8 = reinterpret_cast<const uint4*>(xp_g);
                for (int32_t idx = tid; idx < n8; idx += 64) {
                    const uint4 raw = __ldg(x8 + idx);
                    uint16_t arr[8];
                    std::memcpy(arr, &raw, 16);
                    const int32_t elem = idx << 3;
                    const int32_t d_off = (elem >> 5) * 33 + (elem & 31);
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        s_x[d_off + q] = qwen::bf16_to_f32(arr[q]);
                    }
                }
            } else {
                for (int32_t j = tid; j < k_rem; j += 64) {
                    s_x[(j >> 5) * 33 + (j & 31)] = qwen::bf16_to_f32(__ldg(xp_g + j));
                }
            }
        }
        __syncthreads();

        for (int32_t step = 0; step < k_rem; step += 1024) {
            const int32_t k_off = k_base + step + lane * 32;
            if (k_off >= hidden) break;
            const int32_t kb = k_off >> 7;
            const float* xm_ptr = s_x + (step >> 5) * 33 + lane * 33;

            if (k_off + 32 <= hidden) {
                float xm[32];
                #pragma unroll
                for (int j = 0; j < 32; ++j) xm[j] = xm_ptr[j];

                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int32_t col = col0 + r;
                    if (col < inter) {
                        const float g_sc = __ldg(sf_exp + static_cast<int64_t>(col >> 7) * k_blocks + kb);
                        const float u_sc = __ldg(sf_exp + static_cast<int64_t>((inter + col) >> 7) * k_blocks + kb);
                        const uint8_t* gw = w_exp + static_cast<int64_t>(col) * hidden + k_off;
                        const uint8_t* uw = w_exp + static_cast<int64_t>(inter + col) * hidden + k_off;
                        float gp = 0.0f;
                        float up = 0.0f;
                        if (((reinterpret_cast<uintptr_t>(gw) | reinterpret_cast<uintptr_t>(uw)) & 15u) == 0u) {
                            const uint4 g0 = qwen::ld_global_evict_first_uint4(gw);
                            const uint4 g1 = qwen::ld_global_evict_first_uint4(gw + 16);
                            const uint4 u0 = qwen::ld_global_evict_first_uint4(uw);
                            const uint4 u1 = qwen::ld_global_evict_first_uint4(uw + 16);
                            const uint32_t gw_w[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                            const uint32_t uw_w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                            #pragma unroll
                            for (int q = 0; q < 8; ++q) {
                                float gl[4], ul[4];
                                moe_ptx::fp8x4_to_f32x4(gw_w[q], gl);
                                moe_ptx::fp8x4_to_f32x4(uw_w[q], ul);
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float xv = xm[q * 4 + j];
                                    gp = fmaf(gl[j], xv, gp);
                                    up = fmaf(ul[j], xv, up);
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) {
                                const float xv = xm[j];
                                gp = fmaf(moe_ptx::fp8_e4m3_to_f32_reg(__ldg(gw + j)), xv, gp);
                                up = fmaf(moe_ptx::fp8_e4m3_to_f32_reg(__ldg(uw + j)), xv, up);
                            }
                        }
                        g_acc[r] = fmaf(gp, g_sc, g_acc[r]);
                        u_acc[r] = fmaf(up, u_sc, u_acc[r]);
                    }
                }
            } else {
                const int32_t rem = min(32, hidden - k_off);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int32_t col = col0 + r;
                    if (col < inter) {
                        const float g_sc = __ldg(sf_exp + static_cast<int64_t>(col >> 7) * k_blocks + kb);
                        const float u_sc = __ldg(sf_exp + static_cast<int64_t>((inter + col) >> 7) * k_blocks + kb);
                        const uint8_t* gw = w_exp + static_cast<int64_t>(col) * hidden + k_off;
                        const uint8_t* uw = w_exp + static_cast<int64_t>(inter + col) * hidden + k_off;
                        float gp = 0.0f;
                        float up = 0.0f;
                        for (int32_t j = 0; j < rem; ++j) {
                            const float xv = xm_ptr[j];
                            gp = fmaf(moe_ptx::fp8_e4m3_to_f32_reg(__ldg(gw + j)), xv, gp);
                            up = fmaf(moe_ptx::fp8_e4m3_to_f32_reg(__ldg(uw + j)), xv, up);
                        }
                        g_acc[r] = fmaf(gp, g_sc, g_acc[r]);
                        u_acc[r] = fmaf(up, u_sc, u_acc[r]);
                    }
                }
            }
        }
        if (k_base + kFp8DecodeFc1Chunk < hidden) {
            __syncthreads();
        }
    }

    float res[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float vg = moe_ptx::warp_sum(g_acc[r]);
        const float vu = moe_ptx::warp_sum(u_acc[r]);
        res[r] = qwen::silu(vg) * vu;
    }
    if (lane == 0) {
        float* dst = mid_f32 + static_cast<int64_t>(slot) * inter + col0;
        if (col0 + 4 <= inter && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            *reinterpret_cast<float4*>(dst) = make_float4(res[0], res[1], res[2], res[3]);
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (col0 + r < inter) dst[r] = res[r];
            }
        }
    }
    moe_ptx::pdl_trigger();
}

// Direct Split-N Decode FC2 Combine Kernel for tokens <= 8.
// Grid: ((hidden + 3) / 4, tokens), Block: 128 threads (4 warps, 1 row/warp).
// Preloads active mid vectors into SMEM once per K-chunk (0 per-expert barriers) and
// splits experts across half-warps (16 lanes x 32 weights = 512 weights/step).
template <bool OutIsFp32, typename WeightView>
__global__ void __launch_bounds__(128) moe_fp8_decode_fc2_combine_kernel(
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
    moe_ptx::pdl_wait();
    extern __shared__ uint8_t smem_raw[];

    const int32_t exp_batch = min(top_k, kFp8DecodeFc2ExpBatch);
    auto* s_mid = reinterpret_cast<float*>(smem_raw);
    auto* s_exp = reinterpret_cast<int32_t*>(s_mid + exp_batch * kFp8DecodeFc2Stride);
    auto* s_rw = reinterpret_cast<float*>(s_exp + exp_batch);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t hw = lane >> 4;
    const int32_t lane16 = lane & 15;
    const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const int32_t tok = static_cast<int32_t>(blockIdx.y);
    if (tok >= tokens) {
        moe_ptx::pdl_trigger();
        return;
    }

    const int32_t k_blocks = (inter + 127) >> 7;
    const bool has_col = col < hidden;

    float total_acc = 0.0f;

    for (int32_t exp_base = 0; exp_base < top_k; exp_base += exp_batch) {
        const int32_t e_cnt = min(exp_batch, top_k - exp_base);
        if (tid < e_cnt) {
            const int32_t slot = tok * top_k + exp_base + tid;
            const int32_t expert = topk_indices[slot];
            const float rw = topk_weights[slot];
            if (expert >= 0 && expert < num_experts && rw != 0.0f) {
                s_exp[tid] = expert;
                s_rw[tid] = rw;
            } else {
                s_exp[tid] = -1;
                s_rw[tid] = 0.0f;
            }
        }
        __syncthreads();

        for (int32_t k_base = 0; k_base < inter; k_base += kFp8DecodeFc2Chunk) {
            const int32_t k_rem = min(kFp8DecodeFc2Chunk, inter - k_base);
            const int32_t k_rem4 = k_rem >> 2;
            const bool mid_vec4 = ((k_rem & 3) == 0) && ((k_base & 3) == 0) && ((inter & 3) == 0);

            for (int32_t e_loc = 0; e_loc < e_cnt; ++e_loc) {
                if (s_exp[e_loc] < 0) continue;
                const int32_t slot = tok * top_k + exp_base + e_loc;
                const float* src = mid_f32 + static_cast<int64_t>(slot) * inter + k_base;
                float* dst = s_mid + e_loc * kFp8DecodeFc2Stride;
                if (mid_vec4 && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
                    const float4* src4 = reinterpret_cast<const float4*>(src);
                    for (int32_t idx = tid; idx < k_rem4; idx += 128) {
                        const float4 v = __ldg(src4 + idx);
                        const int32_t elem = idx << 2;
                        const int32_t d_off = (elem >> 5) * 33 + (elem & 31);
                        dst[d_off + 0] = v.x;
                        dst[d_off + 1] = v.y;
                        dst[d_off + 2] = v.z;
                        dst[d_off + 3] = v.w;
                    }
                } else {
                    for (int32_t j = tid; j < k_rem; j += 128) {
                        dst[(j >> 5) * 33 + (j & 31)] = __ldg(src + j);
                    }
                }
            }
            __syncthreads();

            if (has_col) {
                for (int32_t e_loc = hw; e_loc < e_cnt; e_loc += 2) {
                    const int32_t expert = s_exp[e_loc];
                    if (expert < 0) continue;
                    const uint8_t* w_exp = w_view.expert_fp8(expert);
                    const float* sf_exp = w_view.expert_sf(expert);
                    const uint8_t* wr_base = w_exp + static_cast<int64_t>(col) * inter;
                    const float* sf_row = sf_exp + static_cast<int64_t>(col >> 7) * k_blocks;
                    const float rw = s_rw[e_loc];

                    const int32_t k_local = lane16 * 32;
                    if (k_local < k_rem) {
                        const int32_t k_off = k_base + k_local;
                        const float sc = __ldg(sf_row + (k_off >> 7));
                        const uint8_t* wr = wr_base + k_off;
                        const float* xm = s_mid + e_loc * kFp8DecodeFc2Stride + lane16 * 33;
                        float partial = 0.0f;
                        if (k_off + 32 <= inter && ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u)) {
                            const uint4 w0 = qwen::ld_global_evict_first_uint4(wr);
                            const uint4 w1 = qwen::ld_global_evict_first_uint4(wr + 16);
                            const uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                            #pragma unroll
                            for (int q = 0; q < 8; ++q) {
                                float f4[4];
                                moe_ptx::fp8x4_to_f32x4(words[q], f4);
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    partial = fmaf(f4[j], xm[q * 4 + j], partial);
                                }
                            }
                        } else {
                            const int32_t rem = min(32, inter - k_off);
                            for (int32_t j = 0; j < rem; ++j) {
                                partial = fmaf(moe_ptx::fp8_e4m3_to_f32_reg(__ldg(wr + j)), xm[j], partial);
                            }
                        }
                        total_acc = fmaf(partial * sc, rw, total_acc);
                    }
                }
            }
            if ((k_base + kFp8DecodeFc2Chunk) < inter || (exp_base + exp_batch) < top_k) {
                __syncthreads();
            }
        }
    }

    if (has_col) {
        const float v = moe_ptx::warp_sum(total_acc);
        if (lane == 0) {
            const int64_t out_off = static_cast<int64_t>(tok) * hidden + col;
            if constexpr (OutIsFp32) {
                static_cast<float*>(output)[out_off] = v;
            } else {
                static_cast<uint16_t*>(output)[out_off] = qwen::f32_to_bf16(v);
            }
        }
    }
    moe_ptx::pdl_trigger();
}

// 2-Stage Regime A fallback for inter > 512 (arbitrary intermediate dim).
template <bool ActIsFp32, typename WeightView>
__global__ void __launch_bounds__(256) moe_regime_a_2stage_fc1_kernel(
    const void* __restrict__ x_ptr,
    WeightView w_view,
    const int32_t* __restrict__ grouped_tok,
    const QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    float* __restrict__ mid_grouped,
    int32_t hidden,
    int32_t inter
) {
    moe_ptx::pdl_wait();
    __shared__ float s_x[kRegimeAMT * kRegimeAXStride];
    __shared__ int32_t s_tok[kRegimeAMT];

    const int32_t num_tiles = *d_num_tiles;
    const int32_t n_tiles = (inter + 7) >> 3;
    const int32_t total_work = num_tiles * n_tiles;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t k_blocks = (hidden + 127) >> 7;

    for (int32_t work = static_cast<int32_t>(blockIdx.x); work < total_work;
         work += static_cast<int32_t>(gridDim.x)) {
        const int32_t m_tile_idx = work / n_tiles;
        const int32_t n_tile_idx = work - m_tile_idx * n_tiles;
        const QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t col = n_tile_idx * 8 + warp;
        const bool has_col = col < inter;
        if (tid < tile.m_count) s_tok[tid] = grouped_tok[tile.m_start + tid];
        __syncthreads();

        float g_acc[kRegimeAMT] = {};
        float u_acc[kRegimeAMT] = {};
        const uint8_t* w_exp = w_view.expert_fp8(tile.expert);
        const float* sf_exp = w_view.expert_sf(tile.expert);

        for (int32_t k_base = 0; k_base < hidden; k_base += kRegimeAKChunk) {
            const int32_t k_rem = min(kRegimeAKChunk, hidden - k_base);
            for (int32_t m = 0; m < tile.m_count; ++m) {
                const int32_t tok = s_tok[m];
                float* xm = s_x + m * kRegimeAXStride;
                for (int32_t j = tid; j < k_rem; j += 256) {
                    const int64_t off = static_cast<int64_t>(tok) * hidden + k_base + j;
                    const float val = ActIsFp32
                        ? __ldg(static_cast<const float*>(x_ptr) + off)
                        : qwen::bf16_to_f32(__ldg(static_cast<const uint16_t*>(x_ptr) + off));
                    xm[(j >> 5) * 33 + (j & 31)] = val;
                }
            }
            __syncthreads();
            if (has_col) {
                fp8_lane32_dot_chunk(
                    w_exp + static_cast<int64_t>(col) * hidden,
                    sf_exp + static_cast<int64_t>(col >> 7) * k_blocks,
                    s_x, tile.m_count, k_base, hidden, lane, g_acc);
                fp8_lane32_dot_chunk(
                    w_exp + static_cast<int64_t>(inter + col) * hidden,
                    sf_exp + static_cast<int64_t>((inter + col) >> 7) * k_blocks,
                    s_x, tile.m_count, k_base, hidden, lane, u_acc);
            }
            __syncthreads();
        }
        if (has_col) {
            #pragma unroll
            for (int32_t m = 0; m < kRegimeAMT; ++m) {
                if (m >= tile.m_count) break;
                const float vg = moe_ptx::warp_sum(g_acc[m]);
                const float vu = moe_ptx::warp_sum(u_acc[m]);
                if (lane == 0) {
                    mid_grouped[static_cast<int64_t>(tile.m_start + m) * inter + col] = qwen::silu(vg) * vu;
                }
            }
        }
        __syncthreads();
    }
    moe_ptx::pdl_trigger();
}

template <typename WeightView>
__global__ void __launch_bounds__(256) moe_regime_a_2stage_fc2_kernel(
    const float* __restrict__ mid_grouped,
    const float* __restrict__ grouped_rw,
    const QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    WeightView w_view,
    const int32_t* __restrict__ grouped_tok,
    float* __restrict__ out_f32,
    int32_t hidden,
    int32_t inter
) {
    moe_ptx::pdl_wait();
    __shared__ float s_x[kRegimeAMT * kRegimeAXStride];
    __shared__ int32_t s_tok[kRegimeAMT];
    __shared__ float s_rw[kRegimeAMT];

    const int32_t num_tiles = *d_num_tiles;
    const int32_t n_tiles = (hidden + 7) >> 3;
    const int32_t total_work = num_tiles * n_tiles;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t k_blocks = (inter + 127) >> 7;

    for (int32_t work = static_cast<int32_t>(blockIdx.x); work < total_work;
         work += static_cast<int32_t>(gridDim.x)) {
        const int32_t m_tile_idx = work / n_tiles;
        const int32_t n_tile_idx = work - m_tile_idx * n_tiles;
        const QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t col = n_tile_idx * 8 + warp;
        const bool has_col = col < hidden;
        if (tid < tile.m_count) {
            s_tok[tid] = grouped_tok[tile.m_start + tid];
            s_rw[tid] = grouped_rw[tile.m_start + tid];
        }
        __syncthreads();

        float acc[kRegimeAMT] = {};
        const uint8_t* w_exp = w_view.expert_fp8(tile.expert);
        const float* sf_exp = w_view.expert_sf(tile.expert);

        for (int32_t k_base = 0; k_base < inter; k_base += kRegimeAKChunk) {
            const int32_t k_rem = min(kRegimeAKChunk, inter - k_base);
            for (int32_t m = 0; m < tile.m_count; ++m) {
                float* xm = s_x + m * kRegimeAXStride;
                const float* src = mid_grouped + static_cast<int64_t>(tile.m_start + m) * inter + k_base;
                for (int32_t j = tid; j < k_rem; j += 256) {
                    xm[(j >> 5) * 33 + (j & 31)] = __ldg(src + j);
                }
            }
            __syncthreads();
            if (has_col) {
                fp8_lane32_dot_chunk(
                    w_exp + static_cast<int64_t>(col) * inter,
                    sf_exp + static_cast<int64_t>(col >> 7) * k_blocks,
                    s_x, tile.m_count, k_base, inter, lane, acc);
            }
            __syncthreads();
        }
        if (has_col) {
            #pragma unroll
            for (int32_t m = 0; m < kRegimeAMT; ++m) {
                if (m >= tile.m_count) break;
                const float v = moe_ptx::warp_sum(acc[m]);
                if (lane == 0) {
                    atomicAdd(out_f32 + static_cast<int64_t>(s_tok[m]) * hidden + col, v * s_rw[m]);
                }
            }
        }
        __syncthreads();
    }
    moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// Regime B (Prefill, T > 64) Persistent FP8 E4M3 [128,128] MegaMoE
// Wave 5 SM120a <= 40,448 B SMEM (2 CTAs/SM) + uint32_t saddr PTX +
// adaptive m_tile (32/64/128) + kSwizzleM=4 + mma.sync.m16n8k32 + PDL.
// ---------------------------------------------------------------------------

constexpr int32_t kRegimeBBK = 64;
constexpr int32_t kRegimeBAStride = 80; // 64 + 16: 16-byte aligned, bank-conflict-friendly
constexpr int32_t kRegimeBBStride = 80; // 64 + 16: 0 bank conflicts for ld.shared.u32

template <int kBM, int kBN, bool kIsFc1>
constexpr size_t moe_regime_b_smem_bytes() {
    constexpr size_t a_bytes = 2 * static_cast<size_t>(kBM) * kRegimeBAStride;
    constexpr size_t sfa_bytes = 2 * static_cast<size_t>(kBM) * sizeof(float);
    constexpr size_t b0_bytes = 2 * static_cast<size_t>(kBN) * kRegimeBBStride;
    constexpr size_t sfb0_bytes = 2 * static_cast<size_t>(kBN) * sizeof(float);
    constexpr size_t b1_bytes = kIsFc1 ? b0_bytes : 0;
    constexpr size_t sfb1_bytes = kIsFc1 ? sfb0_bytes : 0;
    return a_bytes + sfa_bytes + b0_bytes + sfb0_bytes + b1_bytes + sfb1_bytes;
}

template <bool ActIsFp32>
__global__ void __launch_bounds__(256) moe_gather_quant_1x128_fp8_kernel(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ grouped_tok,
    const int32_t* __restrict__ d_total_valid,
    uint8_t* __restrict__ x_fp8_grouped,
    float* __restrict__ x_sf_grouped,
    int32_t K
) {
    moe_ptx::pdl_wait();
    const int32_t total_valid = *d_total_valid;
    const int32_t num_kb = (K + 127) >> 7;
    const int64_t total_blocks = static_cast<int64_t>(total_valid) * num_kb;
    const int64_t warp_id = static_cast<int64_t>(
        (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x)) >> 5);
    const int64_t total_warps = static_cast<int64_t>(
        (static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x)) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

    for (int64_t blk = warp_id; blk < total_blocks; blk += total_warps) {
        const int64_t pos = blk / num_kb;
        const int32_t kb = static_cast<int32_t>(blk - pos * num_kb);
        const int32_t tok = grouped_tok[pos];
        const int32_t k_start = kb * 128 + lane * 4;
        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float local_amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int32_t k = k_start + j;
            if (k < K) {
                const int64_t off = static_cast<int64_t>(tok) * K + k;
                const float v = ActIsFp32
                    ? __ldg(static_cast<const float*>(x_ptr) + off)
                    : qwen::bf16_to_f32(__ldg(static_cast<const uint16_t*>(x_ptr) + off));
                vals[j] = v;
                local_amax = fmaxf(local_amax, fabsf(v));
            }
        }
        const float amax = moe_ptx::warp_max(local_amax);
        const float scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            x_sf_grouped[pos * num_kb + kb] = scale;
        }
        uint8_t* dst = x_fp8_grouped + pos * K + k_start;
        if (k_start + 4 <= K) {
            const uint32_t packed =
                static_cast<uint32_t>(moe_ptx::f32_to_fp8_e4m3(vals[0] * inv_scale)) |
                (static_cast<uint32_t>(moe_ptx::f32_to_fp8_e4m3(vals[1] * inv_scale)) << 8) |
                (static_cast<uint32_t>(moe_ptx::f32_to_fp8_e4m3(vals[2] * inv_scale)) << 16) |
                (static_cast<uint32_t>(moe_ptx::f32_to_fp8_e4m3(vals[3] * inv_scale)) << 24);
            *reinterpret_cast<uint32_t*>(dst) = packed;
        } else {
            for (int j = 0; j < 4 && k_start + j < K; ++j) {
                dst[j] = moe_ptx::f32_to_fp8_e4m3(vals[j] * inv_scale);
            }
        }
    }
    moe_ptx::pdl_trigger();
}

__global__ void __launch_bounds__(256) moe_quant_1x128_fp8_kernel(
    const float* __restrict__ src_f32,
    const int32_t* __restrict__ d_total_valid,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_sf,
    int32_t K
) {
    moe_ptx::pdl_wait();
    const int32_t total_valid = *d_total_valid;
    const int32_t num_kb = (K + 127) >> 7;
    const int64_t total_blocks = static_cast<int64_t>(total_valid) * num_kb;
    const int64_t warp_id = static_cast<int64_t>(
        (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x)) >> 5);
    const int64_t total_warps = static_cast<int64_t>(
        (static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x)) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

    for (int64_t blk = warp_id; blk < total_blocks; blk += total_warps) {
        const int64_t pos = blk / num_kb;
        const int32_t kb = static_cast<int32_t>(blk - pos * num_kb);
        const int32_t k_start = kb * 128 + lane * 4;
        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float local_amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int32_t k = k_start + j;
            if (k < K) {
                const float v = __ldg(src_f32 + pos * K + k);
                vals[j] = v;
                local_amax = fmaxf(local_amax, fabsf(v));
            }
        }
        const float amax = moe_ptx::warp_max(local_amax);
        const float scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            dst_sf[pos * num_kb + kb] = scale;
        }
        uint8_t* dst = dst_fp8 + pos * K + k_start;
        if (k_start + 4 <= K) {
            const uint32_t packed =
                static_cast<uint32_t>(moe_ptx::f32_to_fp8_e4m3(vals[0] * inv_scale)) |
                (static_cast<uint32_t>(moe_ptx::f32_to_fp8_e4m3(vals[1] * inv_scale)) << 8) |
                (static_cast<uint32_t>(moe_ptx::f32_to_fp8_e4m3(vals[2] * inv_scale)) << 16) |
                (static_cast<uint32_t>(moe_ptx::f32_to_fp8_e4m3(vals[3] * inv_scale)) << 24);
            *reinterpret_cast<uint32_t*>(dst) = packed;
        } else {
            for (int j = 0; j < 4 && k_start + j < K; ++j) {
                dst[j] = moe_ptx::f32_to_fp8_e4m3(vals[j] * inv_scale);
            }
        }
    }
    moe_ptx::pdl_trigger();
}

template <int kBM, int kBN, int kAStride, int kBStride, bool kIsFc1, bool kUseCpAsyncB>
__device__ __forceinline__ void regime_b_load_stage_async(
    uint32_t a_saddr,
    uint32_t sfa_saddr,
    uint32_t b0_saddr,
    uint32_t sfb0_saddr,
    uint32_t b1_saddr,
    uint32_t sfb1_saddr,
    const uint8_t* __restrict__ a_gmem,
    const float* __restrict__ sfa_gmem,
    const uint8_t* __restrict__ b0_gmem,
    const float* __restrict__ sfb0_gmem,
    const uint8_t* __restrict__ b1_gmem,
    const float* __restrict__ sfb1_gmem,
    int32_t m_count,
    int32_t n_base,
    int32_t N,
    int32_t k_base,
    int32_t K,
    int32_t k_blocks_128,
    int32_t inter_offset_n
) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t kb128 = k_base >> 7;
    const bool a_aligned16 = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(a_gmem) & 15u) == 0);
    const bool b_aligned16 = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(b0_gmem) & 15u) == 0) &&
                             (!kIsFc1 || ((reinterpret_cast<uintptr_t>(b1_gmem) & 15u) == 0));

    // Load A: kBM x 64 bytes = kBM * 4 chunks of 16 bytes
    constexpr int32_t kAChunks = kBM * 4;
    for (int32_t idx = tid; idx < kAChunks; idx += 256) {
        const int32_t r = idx >> 2;
        const int32_t c16 = (idx & 3) << 4;
        const int32_t k = k_base + c16;
        const uint32_t dst_s = a_saddr + static_cast<uint32_t>(r * kAStride + c16);
        if (r < m_count && k + 16 <= K && a_aligned16) {
            moe_ptx::cp_async_16_zfill_saddr(dst_s, a_gmem + static_cast<size_t>(r) * K + k, 16);
        } else if (r < m_count && k < K) {
            uint32_t w[4] = {0u, 0u, 0u, 0u};
            const int32_t rem = min(16, K - k);
            const uint8_t* src = a_gmem + static_cast<size_t>(r) * K + k;
            for (int j = 0; j < rem; ++j) {
                w[j >> 2] |= static_cast<uint32_t>(__ldg(src + j)) << ((j & 3) * 8);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) moe_ptx::st_shared_u32(dst_s + q * 4u, w[q]);
        } else {
            #pragma unroll
            for (int q = 0; q < 4; ++q) moe_ptx::st_shared_u32(dst_s + q * 4u, 0u);
        }
    }

    // Load B0 (and B1 if FC1): kBN x 64 bytes = kBN * 4 chunks of 16 bytes
    constexpr int32_t kBChunks = kBN * 4;
    for (int32_t idx = tid; idx < kBChunks; idx += 256) {
        const int32_t r = idx >> 2;
        const int32_t c16 = (idx & 3) << 4;
        const int32_t k = k_base + c16;
        const uint32_t off_s = static_cast<uint32_t>(r * kBStride + c16);
        const bool row_ok = (n_base + r) < N;
        if (row_ok && k + 16 <= K && b_aligned16) {
            const size_t g_off = static_cast<size_t>(r) * K + k;
            if constexpr (kUseCpAsyncB) {
                moe_ptx::cp_async_16_zfill_saddr(b0_saddr + off_s, b0_gmem + g_off, 16);
                if constexpr (kIsFc1) {
                    moe_ptx::cp_async_16_zfill_saddr(b1_saddr + off_s, b1_gmem + g_off, 16);
                }
            } else {
                const uint4 v0 = qwen::ld_global_evict_first_uint4(b0_gmem + g_off);
                moe_ptx::st_shared_u32(b0_saddr + off_s + 0u, v0.x);
                moe_ptx::st_shared_u32(b0_saddr + off_s + 4u, v0.y);
                moe_ptx::st_shared_u32(b0_saddr + off_s + 8u, v0.z);
                moe_ptx::st_shared_u32(b0_saddr + off_s + 12u, v0.w);
                if constexpr (kIsFc1) {
                    const uint4 v1 = qwen::ld_global_evict_first_uint4(b1_gmem + g_off);
                    moe_ptx::st_shared_u32(b1_saddr + off_s + 0u, v1.x);
                    moe_ptx::st_shared_u32(b1_saddr + off_s + 4u, v1.y);
                    moe_ptx::st_shared_u32(b1_saddr + off_s + 8u, v1.z);
                    moe_ptx::st_shared_u32(b1_saddr + off_s + 12u, v1.w);
                }
            }
        } else if (row_ok && k < K) {
            const int32_t rem = min(16, K - k);
            const size_t g_off = static_cast<size_t>(r) * K + k;
            uint32_t w0[4] = {0u, 0u, 0u, 0u};
            for (int j = 0; j < rem; ++j) w0[j >> 2] |= static_cast<uint32_t>(__ldg(b0_gmem + g_off + j)) << ((j & 3) * 8);
            #pragma unroll
            for (int q = 0; q < 4; ++q) moe_ptx::st_shared_u32(b0_saddr + off_s + q * 4u, w0[q]);
            if constexpr (kIsFc1) {
                uint32_t w1[4] = {0u, 0u, 0u, 0u};
                for (int j = 0; j < rem; ++j) w1[j >> 2] |= static_cast<uint32_t>(__ldg(b1_gmem + g_off + j)) << ((j & 3) * 8);
                #pragma unroll
                for (int q = 0; q < 4; ++q) moe_ptx::st_shared_u32(b1_saddr + off_s + q * 4u, w1[q]);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                moe_ptx::st_shared_u32(b0_saddr + off_s + q * 4u, 0u);
                if constexpr (kIsFc1) moe_ptx::st_shared_u32(b1_saddr + off_s + q * 4u, 0u);
            }
        }
    }

    // Load SFA & SFB for current 128-K block into SMEM via st.shared.f32
    for (int32_t r = tid; r < kBM; r += 256) {
        const float sf = (r < m_count)
            ? __ldg(sfa_gmem + static_cast<size_t>(r) * k_blocks_128 + kb128)
            : 0.0f;
        moe_ptx::st_shared_f32(sfa_saddr + static_cast<uint32_t>(r * 4), sf);
    }
    for (int32_t r = tid; r < kBN; r += 256) {
        const int32_t col = n_base + r;
        float sf0 = 0.0f, sf1 = 0.0f;
        if (col < N) {
            sf0 = __ldg(sfb0_gmem + static_cast<size_t>(col >> 7) * k_blocks_128 + kb128);
            if constexpr (kIsFc1) {
                sf1 = __ldg(sfb1_gmem + static_cast<size_t>((inter_offset_n + col) >> 7) * k_blocks_128 + kb128);
            }
        }
        moe_ptx::st_shared_f32(sfb0_saddr + static_cast<uint32_t>(r * 4), sf0);
        if constexpr (kIsFc1) {
            moe_ptx::st_shared_f32(sfb1_saddr + static_cast<uint32_t>(r * 4), sf1);
        }
    }
}

template <int kWarpMAtoms, int kWarpNAtoms, int kAStride, int kBStride, bool kIsFc1>
__device__ __forceinline__ void regime_b_compute_stage_mma(
    uint32_t a_saddr,
    uint32_t b0_saddr,
    uint32_t b1_saddr,
    int32_t m_warp,
    int32_t n_warp,
    float (&blk_acc0)[kWarpMAtoms][kWarpNAtoms][4],
    float (&blk_acc1)[kWarpMAtoms][kWarpNAtoms][4]
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t group_id = lane >> 2;
    const int32_t tid_in_grp = lane & 3;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const int32_t mat_m = (mat_id & 1) << 3;
    const int32_t mat_k = (mat_id >> 1) << 4;

    #pragma unroll
    for (int k_step = 0; k_step < 2; ++k_step) {
        uint32_t a[kWarpMAtoms][4];
        #pragma unroll
        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t m_atom = m_warp + ma * 16;
            const uint32_t a_ptr_saddr =
                a_saddr + static_cast<uint32_t>((m_atom + mat_m + row_in_mat) * kAStride + k_step * 32 + mat_k);
            moe_ptx::ldmatrix_m8n8_x4_saddr(a[ma], a_ptr_saddr);
        }

        const int32_t b_k0 = k_step * 32 + tid_in_grp * 4;
        const int32_t b_k1 = b_k0 + 16;
        #pragma unroll
        for (int na = 0; na < kWarpNAtoms; ++na) {
            const int32_t n_row = n_warp + na * 8 + group_id;
            const uint32_t b0_off = static_cast<uint32_t>(n_row * kBStride);
            const uint32_t b0[2] = {
                moe_ptx::ld_shared_u32(b0_saddr + b0_off + b_k0),
                moe_ptx::ld_shared_u32(b0_saddr + b0_off + b_k1)
            };
            #pragma unroll
            for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                moe_ptx::mma_m16n8k32_e4m3(blk_acc0[ma][na], a[ma], b0, blk_acc0[ma][na]);
            }
            if constexpr (kIsFc1) {
                const uint32_t b1[2] = {
                    moe_ptx::ld_shared_u32(b1_saddr + b0_off + b_k0),
                    moe_ptx::ld_shared_u32(b1_saddr + b0_off + b_k1)
                };
                #pragma unroll
                for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                    moe_ptx::mma_m16n8k32_e4m3(blk_acc1[ma][na], a[ma], b1, blk_acc1[ma][na]);
                }
            }
        }
    }
#else
    // Clean software fallback for __CUDA_ARCH__ < 890 (e.g. SM80 Ampere)
    auto ld_u8_s = [](uint32_t base_saddr, int32_t off) -> uint8_t {
        const uint32_t u = static_cast<uint32_t>(off);
        const uint32_t word = moe_ptx::ld_shared_u32(base_saddr + (u & ~3u));
        return static_cast<uint8_t>((word >> ((u & 3u) * 8u)) & 0xFFu);
    };
    for (int ma = 0; ma < kWarpMAtoms; ++ma) {
        const int32_t r0 = m_warp + ma * 16 + group_id;
        const int32_t r1 = r0 + 8;
        for (int na = 0; na < kWarpNAtoms; ++na) {
            const int32_t c0 = n_warp + na * 8 + tid_in_grp * 2;
            const int32_t c1 = c0 + 1;
            float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
            float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
            for (int k = 0; k < kRegimeBBK; ++k) {
                const float a0 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_s(a_saddr, r0 * kAStride + k));
                const float a1 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_s(a_saddr, r1 * kAStride + k));
                const float w0 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_s(b0_saddr, c0 * kBStride + k));
                const float w1 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_s(b0_saddr, c1 * kBStride + k));
                d00 = fmaf(a0, w0, d00); d01 = fmaf(a0, w1, d01);
                d10 = fmaf(a1, w0, d10); d11 = fmaf(a1, w1, d11);
                if constexpr (kIsFc1) {
                    const float v0 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_s(b1_saddr, c0 * kBStride + k));
                    const float v1 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_s(b1_saddr, c1 * kBStride + k));
                    u00 = fmaf(a0, v0, u00); u01 = fmaf(a0, v1, u01);
                    u10 = fmaf(a1, v0, u10); u11 = fmaf(a1, v1, u11);
                }
            }
            blk_acc0[ma][na][0] += d00; blk_acc0[ma][na][1] += d01;
            blk_acc0[ma][na][2] += d10; blk_acc0[ma][na][3] += d11;
            if constexpr (kIsFc1) {
                blk_acc1[ma][na][0] += u00; blk_acc1[ma][na][1] += u01;
                blk_acc1[ma][na][2] += u10; blk_acc1[ma][na][3] += u11;
            }
        }
    }
#endif
}

// Promote four per-128-K block accumulators for one warp fragment (row scales
// sfa0/sfa1, adjacent column scales sb0/sb1) into the running accumulators.
// kPackedScaleFma=false reproduces the original scalar mul + fmaf order exactly.
// kPackedScaleFma=true pairs adjacent columns into float2 and uses
// qwen::f32x2_mul / qwen::f32x2_fma (__fmul2_rn / __ffma2_rn on
// __CUDA_ARCH__ >= 1000, scalar RN fallback on older arch). The arithmetic order is
// identical per lane: scale = sfa * sb then fma(blk, scale, acc). Bit parity across
// scalar f32 and f32x2 relies on identical RN/FTZ handling (and non-NaN operands);
// verify on Blackwell hardware before enabling it by default.
template <bool kPackedScaleFma>
__device__ __forceinline__ void regime_b_scale_promote_acc4(
    const float (&blk)[4],
    float (&acc)[4],
    float sfa0,
    float sfa1,
    float sb0,
    float sb1
) {
    if constexpr (kPackedScaleFma) {
        const float2 sb = make_float2(sb0, sb1);
        const float2 sc0 = qwen::f32x2_mul(make_float2(sfa0, sfa0), sb);
        const float2 sc1 = qwen::f32x2_mul(make_float2(sfa1, sfa1), sb);
        const float2 a01 = qwen::f32x2_fma(
            make_float2(blk[0], blk[1]), sc0, make_float2(acc[0], acc[1]));
        const float2 a23 = qwen::f32x2_fma(
            make_float2(blk[2], blk[3]), sc1, make_float2(acc[2], acc[3]));
        acc[0] = a01.x;
        acc[1] = a01.y;
        acc[2] = a23.x;
        acc[3] = a23.y;
    } else {
        acc[0] = fmaf(blk[0], sfa0 * sb0, acc[0]);
        acc[1] = fmaf(blk[1], sfa0 * sb1, acc[1]);
        acc[2] = fmaf(blk[2], sfa1 * sb0, acc[2]);
        acc[3] = fmaf(blk[3], sfa1 * sb1, acc[3]);
    }
}

// kPackedScaleFma defaults to false so all existing dispatch instantiations and
// codegen remain unchanged. Integrator opt-in: pass true as the 5th template arg
// (kernel signature and launch arguments are unchanged), e.g. gate on
// qwen::moe::moe_f32x2_packed_enabled() && device compute capability >= 10.
template <int kBM, int kBN, bool kIsFc1, typename WeightView, bool kPackedScaleFma = false>
__global__ void __launch_bounds__(256, 2) moe_regime_b_gemm_kernel(
    const uint8_t* __restrict__ a_grouped,
    const float* __restrict__ sfa_grouped,
    const QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    WeightView w_view,
    float* __restrict__ out_f32,
    int32_t N,
    int32_t K
) {
    static_assert(kBM == 32 || kBM == 64 || kBM == 128, "kBM must be 32, 64, or 128");
    static_assert(kBN == 32 || kBN == 64 || kBN == 128, "kBN must be 32, 64, or 128");
    static_assert(moe_regime_b_smem_bytes<kBM, kBN, kIsFc1>() <= 40448,
                  "SMEM exceeds 40,448 B SM120a ceiling for 2 CTAs/SM");

    moe_ptx::pdl_wait();

    constexpr int32_t kBK = kRegimeBBK;
    constexpr int32_t kAStride = kRegimeBAStride;
    constexpr int32_t kBStride = kRegimeBBStride;
    constexpr int32_t kWarpMAtoms = (kBM == 32) ? 1 : 2;
    constexpr int32_t kWarpsM = kBM / (16 * kWarpMAtoms); // 32->2, 64->2, 128->4
    constexpr int32_t kWarpsN = 8 / kWarpsM;               // 32->4, 64->4, 128->2
    constexpr int32_t kWarpCols = kBN / kWarpsN;
    constexpr int32_t kWarpNAtoms = kWarpCols / 8;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr uint32_t kStageABytes = static_cast<uint32_t>(kBM) * kAStride;
    constexpr uint32_t kStageSfaBytes = static_cast<uint32_t>(kBM) * sizeof(float);
    constexpr uint32_t kStageBBytes = static_cast<uint32_t>(kBN) * kBStride;
    constexpr uint32_t kStageSfbBytes = static_cast<uint32_t>(kBN) * sizeof(float);

    constexpr uint32_t kOffA0 = 0u;
    constexpr uint32_t kOffA1 = kStageABytes;
    constexpr uint32_t kOffSfa0 = 2u * kStageABytes;
    constexpr uint32_t kOffSfa1 = kOffSfa0 + kStageSfaBytes;
    constexpr uint32_t kOffB0_0 = kOffSfa0 + 2u * kStageSfaBytes;
    constexpr uint32_t kOffB0_1 = kOffB0_0 + kStageBBytes;
    constexpr uint32_t kOffSfb0_0 = kOffB0_0 + 2u * kStageBBytes;
    constexpr uint32_t kOffSfb0_1 = kOffSfb0_0 + kStageSfbBytes;
    constexpr uint32_t kOffB1_0 = kOffSfb0_0 + 2u * kStageSfbBytes;
    constexpr uint32_t kOffB1_1 = kOffB1_0 + kStageBBytes;
    constexpr uint32_t kOffSfb1_0 = kOffB1_0 + 2u * kStageBBytes;
    constexpr uint32_t kOffSfb1_1 = kOffSfb1_0 + kStageSfbBytes;

    const uint32_t smem_base = moe_ptx::to_saddr(smem_raw);
    const uint32_t a_saddr[2] = {smem_base + kOffA0, smem_base + kOffA1};
    const uint32_t sfa_saddr[2] = {smem_base + kOffSfa0, smem_base + kOffSfa1};
    const uint32_t b0_saddr[2] = {smem_base + kOffB0_0, smem_base + kOffB0_1};
    const uint32_t sfb0_saddr[2] = {smem_base + kOffSfb0_0, smem_base + kOffSfb0_1};
    const uint32_t b1_saddr[2] = {smem_base + kOffB1_0, smem_base + kOffB1_1};
    const uint32_t sfb1_saddr[2] = {smem_base + kOffSfb1_0, smem_base + kOffSfb1_1};

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_tiles = (N + kBN - 1) / kBN;
    const int32_t total_work = num_m_tiles * n_tiles;
    if (total_work <= 0) { moe_ptx::pdl_trigger(); return; }

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t warp_m = warp / kWarpsN;
    const int32_t warp_n = warp - warp_m * kWarpsN;
    const int32_t m_warp = warp_m * (16 * kWarpMAtoms);
    const int32_t n_warp = warp_n * kWarpCols;
    const int32_t group_id = lane >> 2;
    const int32_t tid_in_grp = lane & 3;
    const int32_t num_k_stages = (K + kBK - 1) / kBK;
    const int32_t k_blocks_128 = (K + 127) >> 7;

    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x); work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        constexpr int32_t kSwizzleM = 4;
        const int32_t mg = work_idx / (kSwizzleM * n_tiles);
        const int32_t rem = work_idx - mg * (kSwizzleM * n_tiles);
        const int32_t m_group_len = min(kSwizzleM, num_m_tiles - mg * kSwizzleM);
        const int32_t n_tile_idx = rem / m_group_len;
        const int32_t m_tile_idx = mg * kSwizzleM + (rem - n_tile_idx * m_group_len);
        const QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t n_base = n_tile_idx * kBN;

        const uint8_t* a_base = a_grouped + static_cast<size_t>(tile.m_start) * K;
        const float* sfa_base = sfa_grouped + static_cast<size_t>(tile.m_start) * k_blocks_128;
        const uint8_t* b_exp = w_view.expert_fp8(tile.expert);
        const float* sfb_exp = w_view.expert_sf(tile.expert);
        const uint8_t* b0_base = b_exp + static_cast<size_t>(n_base) * K;
        const uint8_t* b1_base = kIsFc1 ? (b_exp + static_cast<size_t>(N + n_base) * K) : nullptr;

        constexpr bool kUseCpAsyncB = std::is_same_v<WeightView, ContiguousFp8Weights>;
        float acc0[kWarpMAtoms][kWarpNAtoms][4] = {};
        float acc1[kWarpMAtoms][kWarpNAtoms][4] = {};
        float blk_acc0[kWarpMAtoms][kWarpNAtoms][4] = {};
        float blk_acc1[kWarpMAtoms][kWarpNAtoms][4] = {};

        regime_b_load_stage_async<kBM, kBN, kAStride, kBStride, kIsFc1, kUseCpAsyncB>(
            a_saddr[0], sfa_saddr[0], b0_saddr[0], sfb0_saddr[0], b1_saddr[0], sfb1_saddr[0],
            a_base, sfa_base, b0_base, sfb_exp, b1_base, sfb_exp,
            tile.m_count, n_base, N, 0, K, k_blocks_128, N);
        moe_ptx::cp_async_commit();

        if (num_k_stages > 1) {
            regime_b_load_stage_async<kBM, kBN, kAStride, kBStride, kIsFc1, kUseCpAsyncB>(
                a_saddr[1], sfa_saddr[1], b0_saddr[1], sfb0_saddr[1], b1_saddr[1], sfb1_saddr[1],
                a_base, sfa_base, b0_base, sfb_exp, b1_base, sfb_exp,
                tile.m_count, n_base, N, kBK, K, k_blocks_128, N);
            moe_ptx::cp_async_commit();
            moe_ptx::cp_async_wait<1>();
        } else {
            moe_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            const int cur = stage & 1;
            regime_b_compute_stage_mma<kWarpMAtoms, kWarpNAtoms, kAStride, kBStride, kIsFc1>(
                a_saddr[cur], b0_saddr[cur], b1_saddr[cur],
                m_warp, n_warp, blk_acc0, blk_acc1);

            // Promote per-128-K block scales every 2 stages (128 K-elements) or at final stage
            if ((stage & 1) == 1 || (stage + 1) == num_k_stages) {
                #pragma unroll
                for (int ma = 0; ma < kWarpMAtoms; ++ma) {
                    const int32_t r0 = m_warp + ma * 16 + group_id;
                    const int32_t r1 = r0 + 8;
                    const float sfa0 = moe_ptx::ld_shared_f32(sfa_saddr[cur] + static_cast<uint32_t>(r0 * 4));
                    const float sfa1 = moe_ptx::ld_shared_f32(sfa_saddr[cur] + static_cast<uint32_t>(r1 * 4));
                    #pragma unroll
                    for (int na = 0; na < kWarpNAtoms; ++na) {
                        const int32_t c0_local = n_warp + na * 8 + tid_in_grp * 2;
                        const int32_t c1_local = c0_local + 1;
                        const float sb0_0 = moe_ptx::ld_shared_f32(sfb0_saddr[cur] + static_cast<uint32_t>(c0_local * 4));
                        const float sb0_1 = moe_ptx::ld_shared_f32(sfb0_saddr[cur] + static_cast<uint32_t>(c1_local * 4));
                        regime_b_scale_promote_acc4<kPackedScaleFma>(
                            blk_acc0[ma][na], acc0[ma][na], sfa0, sfa1, sb0_0, sb0_1);
                        blk_acc0[ma][na][0] = 0.0f; blk_acc0[ma][na][1] = 0.0f;
                        blk_acc0[ma][na][2] = 0.0f; blk_acc0[ma][na][3] = 0.0f;

                        if constexpr (kIsFc1) {
                            const float sb1_0 = moe_ptx::ld_shared_f32(sfb1_saddr[cur] + static_cast<uint32_t>(c0_local * 4));
                            const float sb1_1 = moe_ptx::ld_shared_f32(sfb1_saddr[cur] + static_cast<uint32_t>(c1_local * 4));
                            regime_b_scale_promote_acc4<kPackedScaleFma>(
                                blk_acc1[ma][na], acc1[ma][na], sfa0, sfa1, sb1_0, sb1_1);
                            blk_acc1[ma][na][0] = 0.0f; blk_acc1[ma][na][1] = 0.0f;
                            blk_acc1[ma][na][2] = 0.0f; blk_acc1[ma][na][3] = 0.0f;
                        }
                    }
                }
            }

            if (stage + 2 < num_k_stages) {
                __syncthreads();
                regime_b_load_stage_async<kBM, kBN, kAStride, kBStride, kIsFc1, kUseCpAsyncB>(
                    a_saddr[cur], sfa_saddr[cur], b0_saddr[cur], sfb0_saddr[cur], b1_saddr[cur], sfb1_saddr[cur],
                    a_base, sfa_base, b0_base, sfb_exp, b1_base, sfb_exp,
                    tile.m_count, n_base, N, (stage + 2) * kBK, K, k_blocks_128, N);
                moe_ptx::cp_async_commit();
                moe_ptx::cp_async_wait<1>();
                __syncthreads();
            } else if (stage + 1 < num_k_stages) {
                moe_ptx::cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Epilogue
        #pragma unroll
        for (int ma = 0; ma < kWarpMAtoms; ++ma) {
            const int32_t r0 = m_warp + ma * 16 + group_id;
            const int32_t r1 = r0 + 8;
            #pragma unroll
            for (int na = 0; na < kWarpNAtoms; ++na) {
                const int32_t c0 = n_base + n_warp + na * 8 + tid_in_grp * 2;
                const int32_t c1 = c0 + 1;
                if constexpr (kIsFc1) {
                    if (r0 < tile.m_count) {
                        const size_t row_off = static_cast<size_t>(tile.m_start + r0) * N;
                        if (c0 < N) out_f32[row_off + c0] = qwen::silu(acc0[ma][na][0]) * acc1[ma][na][0];
                        if (c1 < N) out_f32[row_off + c1] = qwen::silu(acc0[ma][na][1]) * acc1[ma][na][1];
                    }
                    if (r1 < tile.m_count) {
                        const size_t row_off = static_cast<size_t>(tile.m_start + r1) * N;
                        if (c0 < N) out_f32[row_off + c0] = qwen::silu(acc0[ma][na][2]) * acc1[ma][na][2];
                        if (c1 < N) out_f32[row_off + c1] = qwen::silu(acc0[ma][na][3]) * acc1[ma][na][3];
                    }
                } else {
                    if (r0 < tile.m_count) {
                        const size_t row_off = static_cast<size_t>(tile.m_start + r0) * N;
                        if (c0 < N) out_f32[row_off + c0] = acc0[ma][na][0];
                        if (c1 < N) out_f32[row_off + c1] = acc0[ma][na][1];
                    }
                    if (r1 < tile.m_count) {
                        const size_t row_off = static_cast<size_t>(tile.m_start + r1) * N;
                        if (c0 < N) out_f32[row_off + c0] = acc0[ma][na][2];
                        if (c1 < N) out_f32[row_off + c1] = acc0[ma][na][3];
                    }
                }
            }
        }
        __syncthreads();
    }
    moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// Low-M (C=4..64 verify/decode) High-Occupancy SM89+/SM120a FP8 MegaMoE Kernel
// - kBM = 16 (128 threads = 4 warps, ZERO dead warp_m=1 warps!)
// - kBK = 128 (exact 128-element FP8 block-scale granularity -> 1 scale promote/stage,
//   128B full cache-line coalesced cp.async.cg.L2::256B loads, 0 sfb SMEM arrays!)
// - 3-stage circular pipeline (1 __syncthreads() per 128-K stage: 4.3x fewer barriers in FC1,
//   5.3x fewer barriers in FC2; 48 KiB/SM in flight across 3 CTAs/SM!)
// - Zero-padding 128B XOR-swizzled SMEM (30,912 B -> 3 CTAs/SM on SM89/SM120!)
// - Single ldmatrix.m8n8.x4 loads BOTH B0+B1 (FC1, kBN=32) or BOTH na0+na1 (FC2, kBN=64).
// Requires K % 128 == 0 and N % 128 == 0.
// ---------------------------------------------------------------------------

template <int kBN, bool kIsFc1>
constexpr size_t moe_regime_b_bm16_bk128_smem_bytes() {
    constexpr size_t kStages = 3u;
    constexpr size_t a_bytes = kStages * 16u * 128u;
    constexpr size_t sfa_bytes = kStages * 16u * sizeof(float);
    constexpr size_t b0_bytes = kStages * static_cast<size_t>(kBN) * 128u;
    constexpr size_t b1_bytes = kIsFc1 ? b0_bytes : 0u;
    return a_bytes + sfa_bytes + b0_bytes + b1_bytes;
}

__device__ __forceinline__ uint32_t moe_bm16_swiz128_off(int32_t row, int32_t chunk16) {
    const int32_t swiz_c = chunk16 ^ (row & 7);
    return static_cast<uint32_t>((row << 7) + (swiz_c << 4));
}

template <int kBN, bool kIsFc1, bool kUseCpAsyncB>
__device__ __forceinline__ void moe_bm16_bk128_load_stage(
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
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t r16 = tid >> 3;   // 0..15
    const int32_t c8 = tid & 7;     // 0..7 (16-byte chunk in 128B row)
    const int32_t k_off = (stage_idx << 7) + (c8 << 4);

    // Load A[16, 128] (1 chunk per thread, zero loop)
    const uint32_t a_dst = a_saddr + moe_bm16_swiz128_off(r16, c8);
    if (r16 < m_count) {
        moe_ptx::cp_async_16_l2_256b_saddr(
            a_dst, a_gmem + static_cast<size_t>(r16) * K + k_off);
    } else {
        moe_ptx::st_shared_v4_u32(a_dst, 0u, 0u, 0u, 0u);
    }

    // Load SFA[16] for this 128-K block
    if (tid < 16) {
        const float sf = (tid < m_count)
            ? __ldg(sfa_gmem + static_cast<size_t>(tid) * k_blocks_128 + stage_idx)
            : 0.0f;
        moe_ptx::st_shared_f32(sfa_saddr + static_cast<uint32_t>(tid * 4), sf);
    }

    // Load B0[kBN, 128] (and B1[kBN, 128] for FC1): 16 rows per unrolled step (8 threads = 128B full line)
    constexpr int32_t kRowSteps = kBN / 16; // 2 for FC1 (kBN=32), 4 for FC2 (kBN=64)
    #pragma unroll
    for (int step = 0; step < kRowSteps; ++step) {
        const int32_t br = r16 + (step << 4);
        const uint32_t b_off_s = moe_bm16_swiz128_off(br, c8);
        const size_t g_off = static_cast<size_t>(br) * K + k_off;
        if constexpr (kUseCpAsyncB) {
            moe_ptx::cp_async_16_l2_256b_saddr(b0_saddr + b_off_s, b0_gmem + g_off);
            if constexpr (kIsFc1) {
                moe_ptx::cp_async_16_l2_256b_saddr(b1_saddr + b_off_s, b1_gmem + g_off);
            }
        } else {
            const uint4 v0 = qwen::ld_global_evict_first_uint4(b0_gmem + g_off);
            moe_ptx::st_shared_v4_u32(b0_saddr + b_off_s, v0.x, v0.y, v0.z, v0.w);
            if constexpr (kIsFc1) {
                const uint4 v1 = qwen::ld_global_evict_first_uint4(b1_gmem + g_off);
                moe_ptx::st_shared_v4_u32(b1_saddr + b_off_s, v1.x, v1.y, v1.z, v1.w);
            }
        }
    }
}

template <int kWarpNAtoms, bool kIsFc1>
__device__ __forceinline__ void moe_bm16_bk128_compute_stage(
    uint32_t a_saddr,
    uint32_t b0_saddr,
    uint32_t b1_saddr,
    int32_t n_warp,
    float (&blk0)[kWarpNAtoms][4],
    float (&blk1)[kWarpNAtoms][4]
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const int32_t a_row = ((mat_id & 1) << 3) + row_in_mat;
    const int32_t a_kc = mat_id >> 1; // 0 or 1
    const int32_t b_kc = mat_id & 1;  // 0 or 1

    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
        uint32_t a[4];
        moe_ptx::ldmatrix_m8n8_x4_saddr(
            a, a_saddr + moe_bm16_swiz128_off(a_row, (k_step << 1) + a_kc));

        if constexpr (kIsFc1) {
            static_assert(kWarpNAtoms == 1, "FC1 BM16 BK128 expects kWarpNAtoms == 1 (kBN=32)");
            const uint32_t b_base = (mat_id < 2) ? b0_saddr : b1_saddr;
            uint32_t b01[4];
            moe_ptx::ldmatrix_m8n8_x4_saddr(
                b01, b_base + moe_bm16_swiz128_off(n_warp + row_in_mat, (k_step << 1) + b_kc));
            const uint32_t b0[2] = {b01[0], b01[1]};
            const uint32_t b1[2] = {b01[2], b01[3]};
            moe_ptx::mma_m16n8k32_e4m3(blk0[0], a, b0, blk0[0]);
            moe_ptx::mma_m16n8k32_e4m3(blk1[0], a, b1, blk1[0]);
        } else {
            static_assert(kWarpNAtoms == 2, "FC2 BM16 BK128 expects kWarpNAtoms == 2 (kBN=64)");
            const int32_t b_row = n_warp + ((mat_id >> 1) << 3) + row_in_mat;
            uint32_t b_pair[4];
            moe_ptx::ldmatrix_m8n8_x4_saddr(
                b_pair, b0_saddr + moe_bm16_swiz128_off(b_row, (k_step << 1) + b_kc));
            const uint32_t b_na0[2] = {b_pair[0], b_pair[1]};
            const uint32_t b_na1[2] = {b_pair[2], b_pair[3]};
            moe_ptx::mma_m16n8k32_e4m3(blk0[0], a, b_na0, blk0[0]);
            moe_ptx::mma_m16n8k32_e4m3(blk0[1], a, b_na1, blk0[1]);
        }
    }
#else
    const int32_t group_id = lane >> 2;
    const int32_t tid_in_grp = lane & 3;
    auto ld_u8_swiz = [](uint32_t base_saddr, int32_t row, int32_t col) -> uint8_t {
        const uint32_t addr = base_saddr + moe_bm16_swiz128_off(row, col >> 4) + static_cast<uint32_t>(col & 12);
        const uint32_t word = moe_ptx::ld_shared_u32(addr);
        return static_cast<uint8_t>((word >> ((col & 3) * 8)) & 0xFFu);
    };
    const int32_t r0 = group_id;
    const int32_t r1 = group_id + 8;
    for (int na = 0; na < kWarpNAtoms; ++na) {
        const int32_t c0 = n_warp + na * 8 + tid_in_grp * 2;
        const int32_t c1 = c0 + 1;
        float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
        float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
        for (int k = 0; k < 128; ++k) {
            const float a0 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_swiz(a_saddr, r0, k));
            const float a1 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_swiz(a_saddr, r1, k));
            const float w0 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_swiz(b0_saddr, c0, k));
            const float w1 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_swiz(b0_saddr, c1, k));
            d00 = fmaf(a0, w0, d00); d01 = fmaf(a0, w1, d01);
            d10 = fmaf(a1, w0, d10); d11 = fmaf(a1, w1, d11);
            if constexpr (kIsFc1) {
                const float v0 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_swiz(b1_saddr, c0, k));
                const float v1 = moe_ptx::fp8_e4m3_to_f32_reg(ld_u8_swiz(b1_saddr, c1, k));
                u00 = fmaf(a0, v0, u00); u01 = fmaf(a0, v1, u01);
                u10 = fmaf(a1, v0, u10); u11 = fmaf(a1, v1, u11);
            }
        }
        blk0[na][0] += d00; blk0[na][1] += d01; blk0[na][2] += d10; blk0[na][3] += d11;
        if constexpr (kIsFc1) {
            blk1[na][0] += u00; blk1[na][1] += u01; blk1[na][2] += u10; blk1[na][3] += u11;
        }
    }
#endif
}

template <int kBN, bool kIsFc1, typename WeightView>
__global__ void __launch_bounds__(128, 3) moe_regime_b_bm16_bk128_kernel(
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
                  "BM16 BK128 expects kBN=32 for FC1 and kBN=64 for FC2");
    static_assert(moe_regime_b_bm16_bk128_smem_bytes<kBN, kIsFc1>() <= 32768,
                  "SMEM exceeds 32 KiB ceiling for 3 CTAs/SM on SM89/SM120");

    moe_ptx::pdl_wait();

    constexpr int32_t kStages = 3;
    constexpr int32_t kWarpCols = kBN / 4; // 8 for FC1, 16 for FC2
    constexpr int32_t kWarpNAtoms = kWarpCols / 8; // 1 for FC1, 2 for FC2
    constexpr bool kUseCpAsyncB = std::is_same_v<WeightView, ContiguousFp8Weights>;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr uint32_t kStageABytes = 16u * 128u;
    constexpr uint32_t kStageSfaBytes = 16u * sizeof(float);
    constexpr uint32_t kStageBBytes = static_cast<uint32_t>(kBN) * 128u;

    constexpr uint32_t kOffA0 = 0u;
    constexpr uint32_t kOffSfa0 = kStages * kStageABytes;
    constexpr uint32_t kOffB0_0 = kOffSfa0 + kStages * kStageSfaBytes;
    constexpr uint32_t kOffB1_0 = kOffB0_0 + kStages * kStageBBytes;

    const uint32_t smem_base = moe_ptx::to_saddr(smem_raw);
    const uint32_t a_saddr[3] = {
        smem_base + kOffA0,
        smem_base + kOffA0 + kStageABytes,
        smem_base + kOffA0 + 2u * kStageABytes};
    const uint32_t sfa_saddr[3] = {
        smem_base + kOffSfa0,
        smem_base + kOffSfa0 + kStageSfaBytes,
        smem_base + kOffSfa0 + 2u * kStageSfaBytes};
    const uint32_t b0_saddr[3] = {
        smem_base + kOffB0_0,
        smem_base + kOffB0_0 + kStageBBytes,
        smem_base + kOffB0_0 + 2u * kStageBBytes};
    const uint32_t b1_saddr[3] = {
        smem_base + kOffB1_0,
        smem_base + kOffB1_0 + kStageBBytes,
        smem_base + kOffB1_0 + 2u * kStageBBytes};

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_tiles = N / kBN;
    const int32_t total_work = num_m_tiles * n_tiles;
    if (total_work <= 0) { moe_ptx::pdl_trigger(); return; }

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t n_warp = warp * kWarpCols;
    const int32_t group_id = lane >> 2;
    const int32_t tid_in_grp = lane & 3;
    const int32_t num_k_stages = K >> 7; // K % 128 == 0 guaranteed by dispatcher

    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x); work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        // Linear m-major order: keeps A rows hot in L2 across all n_tiles of an expert
        // and streams contiguous 128B rows across consecutive DRAM pages of W[expert].
        const int32_t m_tile_idx = work_idx / n_tiles;
        const int32_t n_tile_idx = work_idx - m_tile_idx * n_tiles;
        const QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t n_base = n_tile_idx * kBN;

        const uint8_t* a_base = a_grouped + static_cast<size_t>(tile.m_start) * K;
        const float* sfa_base = sfa_grouped + static_cast<size_t>(tile.m_start) * num_k_stages;
        const uint8_t* b_exp = w_view.expert_fp8(tile.expert);
        const float* sfb_exp = w_view.expert_sf(tile.expert);
        const uint8_t* b0_base = b_exp + static_cast<size_t>(n_base) * K;
        const uint8_t* b1_base = kIsFc1 ? (b_exp + static_cast<size_t>(N + n_base) * K) : nullptr;
        const float* sfb0_row = sfb_exp + static_cast<size_t>(n_base >> 7) * num_k_stages;
        const float* sfb1_row = kIsFc1
            ? (sfb_exp + static_cast<size_t>((N + n_base) >> 7) * num_k_stages)
            : nullptr;

        float acc0[kWarpNAtoms][4] = {};
        float acc1[kWarpNAtoms][4] = {};

        // Prologue: stage 0 -> buf 0, stage 1 -> buf 1 (up to 2 stages in flight).
        moe_bm16_bk128_load_stage<kBN, kIsFc1, kUseCpAsyncB>(
            a_saddr[0], sfa_saddr[0], b0_saddr[0], b1_saddr[0],
            a_base, sfa_base, b0_base, b1_base, tile.m_count, 0, K, num_k_stages);
        moe_ptx::cp_async_commit();

        if (num_k_stages > 1) {
            moe_bm16_bk128_load_stage<kBN, kIsFc1, kUseCpAsyncB>(
                a_saddr[1], sfa_saddr[1], b0_saddr[1], b1_saddr[1],
                a_base, sfa_base, b0_base, b1_base, tile.m_count, 1, K, num_k_stages);
            moe_ptx::cp_async_commit();
            moe_ptx::cp_async_wait<1>();
        } else {
            moe_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        int32_t cur = 0;
        int32_t nxt2 = 2;
        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            // Overlap HBM load of (stage + 2) into free buffer nxt2 with MMA on cur.
            if (stage + 2 < num_k_stages) {
                moe_bm16_bk128_load_stage<kBN, kIsFc1, kUseCpAsyncB>(
                    a_saddr[nxt2], sfa_saddr[nxt2], b0_saddr[nxt2], b1_saddr[nxt2],
                    a_base, sfa_base, b0_base, b1_base, tile.m_count, stage + 2, K, num_k_stages);
                moe_ptx::cp_async_commit();
            }

            float blk0[kWarpNAtoms][4] = {};
            float blk1[kWarpNAtoms][4] = {};
            moe_bm16_bk128_compute_stage<kWarpNAtoms, kIsFc1>(
                a_saddr[cur], b0_saddr[cur], b1_saddr[cur], n_warp, blk0, blk1);

            const float sfa0 = moe_ptx::ld_shared_f32(sfa_saddr[cur] + static_cast<uint32_t>(group_id * 4));
            const float sfa1 = moe_ptx::ld_shared_f32(sfa_saddr[cur] + static_cast<uint32_t>((group_id + 8) * 4));
            const float sfb0 = __ldg(sfb0_row + stage);
            const float sc0_r0 = sfa0 * sfb0;
            const float sc0_r1 = sfa1 * sfb0;
            #pragma unroll
            for (int na = 0; na < kWarpNAtoms; ++na) {
                acc0[na][0] = fmaf(blk0[na][0], sc0_r0, acc0[na][0]);
                acc0[na][1] = fmaf(blk0[na][1], sc0_r0, acc0[na][1]);
                acc0[na][2] = fmaf(blk0[na][2], sc0_r1, acc0[na][2]);
                acc0[na][3] = fmaf(blk0[na][3], sc0_r1, acc0[na][3]);
            }
            if constexpr (kIsFc1) {
                const float sfb1 = __ldg(sfb1_row + stage);
                const float sc1_r0 = sfa0 * sfb1;
                const float sc1_r1 = sfa1 * sfb1;
                acc1[0][0] = fmaf(blk1[0][0], sc1_r0, acc1[0][0]);
                acc1[0][1] = fmaf(blk1[0][1], sc1_r0, acc1[0][1]);
                acc1[0][2] = fmaf(blk1[0][2], sc1_r1, acc1[0][2]);
                acc1[0][3] = fmaf(blk1[0][3], sc1_r1, acc1[0][3]);
            }

            if (stage + 1 < num_k_stages) {
                if (stage + 2 < num_k_stages) {
                    moe_ptx::cp_async_wait<1>();
                } else {
                    moe_ptx::cp_async_wait<0>();
                }
                __syncthreads();
                cur = (cur == 2) ? 0 : (cur + 1);
                nxt2 = (nxt2 == 2) ? 0 : (nxt2 + 1);
            }
        }

        // Vectorized float2 epilogue (N % 128 == 0, c0 even, out_f32 256B-aligned).
        const int32_t r0 = group_id;
        const int32_t r1 = group_id + 8;
        #pragma unroll
        for (int na = 0; na < kWarpNAtoms; ++na) {
            const int32_t c0 = n_base + n_warp + na * 8 + tid_in_grp * 2;
            if constexpr (kIsFc1) {
                if (r0 < tile.m_count) {
                    const size_t row_off = static_cast<size_t>(tile.m_start + r0) * N;
                    *reinterpret_cast<float2*>(out_f32 + row_off + c0) = make_float2(
                        qwen::silu(acc0[0][0]) * acc1[0][0],
                        qwen::silu(acc0[0][1]) * acc1[0][1]);
                }
                if (r1 < tile.m_count) {
                    const size_t row_off = static_cast<size_t>(tile.m_start + r1) * N;
                    *reinterpret_cast<float2*>(out_f32 + row_off + c0) = make_float2(
                        qwen::silu(acc0[0][2]) * acc1[0][2],
                        qwen::silu(acc0[0][3]) * acc1[0][3]);
                }
            } else {
                if (r0 < tile.m_count) {
                    const size_t row_off = static_cast<size_t>(tile.m_start + r0) * N;
                    *reinterpret_cast<float2*>(out_f32 + row_off + c0) =
                        make_float2(acc0[na][0], acc0[na][1]);
                }
                if (r1 < tile.m_count) {
                    const size_t row_off = static_cast<size_t>(tile.m_start + r1) * N;
                    *reinterpret_cast<float2*>(out_f32 + row_off + c0) =
                        make_float2(acc0[na][2], acc0[na][3]);
                }
            }
        }
        __syncthreads();
    }
    moe_ptx::pdl_trigger();
}

// ---------------------------------------------------------------------------
// SM80 (A100) BF16 Tensor Core Regime B Prefill Kernel (M=32, N=64, K=64)
// 2-stage cp.async double-buffered swizzled SMEM + ldmatrix.x4 + mma.sync.m16n8k16.
// Eliminates activation FP8 quantization round-trip and unpacks FP8 weights -> BF16.
// ---------------------------------------------------------------------------

constexpr int32_t kSm80TcBM = 32;
constexpr int32_t kSm80TcBN = 64;
constexpr int32_t kSm80TcBK = 64;

__device__ __forceinline__ uint32_t fp8_pack_bf16x2(float x, float y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 val = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&val);
#else
    return static_cast<uint32_t>(qwen::f32_to_bf16(x)) |
           (static_cast<uint32_t>(qwen::f32_to_bf16(y)) << 16);
#endif
}

struct Fp8W16Prefetch {
    uint4 raw;
    bool valid;
};

__device__ __forceinline__ Fp8W16Prefetch fp8_prefetch_w16(
    const uint8_t* __restrict__ w_base,
    int32_t col,
    int32_t N,
    int32_t k_off,
    int32_t K,
    bool b_aligned16
) {
    Fp8W16Prefetch pf{};
    pf.valid = (col < N) && (k_off < K);
    if (!pf.valid) return pf;
    const uint8_t* src = w_base + static_cast<size_t>(col) * K + k_off;
    if (b_aligned16 && (k_off + 16 <= K)) {
        pf.raw = qwen::ld_global_evict_first_uint4(src);
    } else {
        uint32_t w[4] = {0u, 0u, 0u, 0u};
        const int32_t rem = min(16, K - k_off);
        for (int32_t j = 0; j < rem; ++j) {
            w[j >> 2] |= static_cast<uint32_t>(__ldg(src + j)) << ((j & 3) * 8);
        }
        pf.raw = make_uint4(w[0], w[1], w[2], w[3]);
    }
    return pf;
}

__device__ __forceinline__ void fp8_store_w16_swizzled(
    const Fp8W16Prefetch& pf,
    uint16_t* __restrict__ s_dst,
    int32_t smem_row,
    int32_t smem_col_base
) {
    uint16_t* d0 = s_dst + sm120_attn::swizzle_off<kSm80TcBK>(smem_row, smem_col_base);
    uint16_t* d1 = s_dst + sm120_attn::swizzle_off<kSm80TcBK>(smem_row, smem_col_base + 8);
    if (pf.valid) {
        const uint32_t words[4] = {pf.raw.x, pf.raw.y, pf.raw.z, pf.raw.w};
        uint32_t* o0 = reinterpret_cast<uint32_t*>(d0);
        uint32_t* o1 = reinterpret_cast<uint32_t*>(d1);
        float f4[4];
        moe_ptx::fp8x4_to_f32x4(words[0], f4);
        o0[0] = fp8_pack_bf16x2(f4[0], f4[1]);
        o0[1] = fp8_pack_bf16x2(f4[2], f4[3]);
        moe_ptx::fp8x4_to_f32x4(words[1], f4);
        o0[2] = fp8_pack_bf16x2(f4[0], f4[1]);
        o0[3] = fp8_pack_bf16x2(f4[2], f4[3]);
        moe_ptx::fp8x4_to_f32x4(words[2], f4);
        o1[0] = fp8_pack_bf16x2(f4[0], f4[1]);
        o1[1] = fp8_pack_bf16x2(f4[2], f4[3]);
        moe_ptx::fp8x4_to_f32x4(words[3], f4);
        o1[2] = fp8_pack_bf16x2(f4[0], f4[1]);
        o1[3] = fp8_pack_bf16x2(f4[2], f4[3]);
    } else {
        *reinterpret_cast<uint4*>(d0) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(d1) = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <bool kIsFc1, bool ActIsFp32, typename WeightView>
__global__ void __launch_bounds__(256, 2) moe_regime_b_sm80_bf16_gemm_kernel(
    const void* __restrict__ a_ptr,
    const QwenMoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ grouped_tok,
    WeightView w_view,
    void* __restrict__ out_ptr,
    int32_t N,
    int32_t K
) {
    moe_ptx::pdl_wait();

    __shared__ float sfb0[2][kSm80TcBN];
    __shared__ float sfb1[kIsFc1 ? 2 : 1][kSm80TcBN];
    __shared__ int32_t s_tok[kSm80TcBM];
    __shared__ uint16_t sA[2][kSm80TcBM * kSm80TcBK];
    __shared__ uint16_t sB0[2][kSm80TcBN * kSm80TcBK];
    __shared__ uint16_t sB1[kIsFc1 ? 2 : 1][kIsFc1 ? (kSm80TcBN * kSm80TcBK) : 1];

    const int32_t num_m_tiles = *d_num_tiles;
    const int32_t n_tiles = (N + kSm80TcBN - 1) / kSm80TcBN;
    const int32_t total_work = num_m_tiles * n_tiles;
    if (total_work <= 0) { moe_ptx::pdl_trigger(); return; }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t wm = warp >> 2;
    const int32_t wn = warp & 3;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;

    const int32_t a_r = tid >> 3;           // 0..31
    const int32_t a_c = (tid & 7) << 3;     // 0, 8, ..., 56
    const int32_t b_r = tid >> 2;           // 0..63
    const int32_t b_c = (tid & 3) << 4;     // 0, 16, 32, 48

    const int32_t num_k_stages = (K + kSm80TcBK - 1) / kSm80TcBK;
    const int32_t k_blocks_128 = (K + 127) >> 7;
    const bool a_aligned16 = !ActIsFp32 &&
        ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0u);

    for (int32_t work_idx = static_cast<int32_t>(blockIdx.x); work_idx < total_work;
         work_idx += static_cast<int32_t>(gridDim.x)) {
        constexpr int32_t kSwizzleM = 4;
        const int32_t mg = work_idx / (kSwizzleM * n_tiles);
        const int32_t rem = work_idx - mg * (kSwizzleM * n_tiles);
        const int32_t m_group_len = min(kSwizzleM, num_m_tiles - mg * kSwizzleM);
        const int32_t n_tile_idx = rem / m_group_len;
        const int32_t m_tile_idx = mg * kSwizzleM + (rem - n_tile_idx * m_group_len);
        const QwenMoeWorkTile tile = work_tiles[m_tile_idx];
        const int32_t m_cnt = min(tile.m_count, kSm80TcBM);
        const int32_t n_base = n_tile_idx * kSm80TcBN;

        if constexpr (kIsFc1) {
            if (tid < m_cnt) s_tok[tid] = grouped_tok[tile.m_start + tid];
            __syncthreads();
        }

        const uint8_t* b_exp = w_view.expert_fp8(tile.expert);
        const float* sfb_exp = w_view.expert_sf(tile.expert);
        const uint8_t* b0_base = b_exp;
        const uint8_t* b1_base = kIsFc1 ? (b_exp + static_cast<size_t>(N) * K) : nullptr;
        const bool b_aligned16 = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(b_exp) & 15u) == 0u);

        auto issue_a = [&](uint16_t* sA_dst, int32_t k0, uint32_t (&reg_da)[4], bool& reg_ready) {
            reg_ready = false;
            uint16_t* dstA = sA_dst + sm120_attn::swizzle_off<kSm80TcBK>(a_r, a_c);
            if (a_r < m_cnt && (k0 + a_c) < K) {
                const int64_t row_idx = kIsFc1 ? static_cast<int64_t>(s_tok[a_r])
                                               : static_cast<int64_t>(tile.m_start + a_r);
                const int64_t off = row_idx * K + k0 + a_c;
                if constexpr (ActIsFp32) {
                    const float* xp = static_cast<const float*>(a_ptr) + off;
                    const int32_t rem = min(8, K - (k0 + a_c));
                    float vals[8] = {};
                    for (int j = 0; j < rem; ++j) vals[j] = __ldg(xp + j);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) reg_da[j] = fp8_pack_bf16x2(vals[j * 2], vals[j * 2 + 1]);
                    reg_ready = true;
                } else {
                    const uint16_t* xp = static_cast<const uint16_t*>(a_ptr) + off;
                    if (a_aligned16 && (k0 + a_c + 8 <= K)) {
                        moe_ptx::cp_async_16_zfill_saddr(moe_ptx::to_saddr(dstA), xp, 16);
                    } else {
                        const int32_t rem = min(8, K - (k0 + a_c));
                        uint16_t vals[8] = {};
                        for (int j = 0; j < rem; ++j) vals[j] = __ldg(xp + j);
                        std::memcpy(reg_da, vals, 16);
                        reg_ready = true;
                    }
                }
            } else if constexpr (ActIsFp32) {
                reg_da[0] = reg_da[1] = reg_da[2] = reg_da[3] = 0u;
                reg_ready = true;
            } else {
                *reinterpret_cast<uint4*>(dstA) = make_uint4(0u, 0u, 0u, 0u);
            }
        };

        auto commit_a_reg = [&](uint16_t* sA_dst, const uint32_t (&reg_da)[4], bool reg_ready) {
            if (reg_ready) {
                uint16_t* dstA = sA_dst + sm120_attn::swizzle_off<kSm80TcBK>(a_r, a_c);
                *reinterpret_cast<uint4*>(dstA) = make_uint4(reg_da[0], reg_da[1], reg_da[2], reg_da[3]);
            }
        };

        float acc0[2][4] = {};
        float acc1[2][4] = {};
        float blk_acc0[2][4] = {};
        float blk_acc1[2][4] = {};

        // Prologue: stage 0
        {
            uint32_t a0_reg[4] = {};
            bool a0_reg_ready = false;
            issue_a(sA[0], 0, a0_reg, a0_reg_ready);
            if constexpr (!ActIsFp32) {
                if (a_aligned16) moe_ptx::cp_async_commit();
            }
            const Fp8W16Prefetch pf0 = fp8_prefetch_w16(b0_base, n_base + b_r, N, b_c, K, b_aligned16);
            Fp8W16Prefetch pf1{};
            if constexpr (kIsFc1) {
                pf1 = fp8_prefetch_w16(b1_base, n_base + b_r, N, b_c, K, b_aligned16);
            }
            if (tid < kSm80TcBN) {
                const int32_t col_sf = n_base + tid;
                sfb0[0][tid] = (col_sf < N)
                    ? __ldg(sfb_exp + static_cast<size_t>(col_sf >> 7) * k_blocks_128)
                    : 0.0f;
                if constexpr (kIsFc1) {
                    sfb1[0][tid] = (col_sf < N)
                        ? __ldg(sfb_exp + static_cast<size_t>((N + col_sf) >> 7) * k_blocks_128)
                        : 0.0f;
                }
            }
            fp8_store_w16_swizzled(pf0, sB0[0], b_r, b_c);
            if constexpr (kIsFc1) {
                fp8_store_w16_swizzled(pf1, sB1[0], b_r, b_c);
            }
            commit_a_reg(sA[0], a0_reg, a0_reg_ready);
            if constexpr (!ActIsFp32) {
                if (a_aligned16) moe_ptx::cp_async_wait<0>();
            }
            __syncthreads();
        }

        for (int32_t stage = 0; stage < num_k_stages; ++stage) {
            const int32_t cur = stage & 1;
            const int32_t nxt = cur ^ 1;
            const bool has_next = (stage + 1) < num_k_stages;
            const int32_t k_next = (stage + 1) * kSm80TcBK;

            uint32_t a_nxt_reg[4] = {};
            bool a_nxt_reg_ready = false;
            Fp8W16Prefetch pf0_nxt{}, pf1_nxt{};
            float sf0_nxt = 0.0f, sf1_nxt = 0.0f;

            if (has_next) {
                issue_a(sA[nxt], k_next, a_nxt_reg, a_nxt_reg_ready);
                if constexpr (!ActIsFp32) {
                    if (a_aligned16) moe_ptx::cp_async_commit();
                }
                pf0_nxt = fp8_prefetch_w16(b0_base, n_base + b_r, N, k_next + b_c, K, b_aligned16);
                if constexpr (kIsFc1) {
                    pf1_nxt = fp8_prefetch_w16(b1_base, n_base + b_r, N, k_next + b_c, K, b_aligned16);
                }
                if (tid < kSm80TcBN) {
                    const int32_t col_sf = n_base + tid;
                    const int32_t kb128 = k_next >> 7;
                    if (col_sf < N) {
                        sf0_nxt = __ldg(sfb_exp + static_cast<size_t>(col_sf >> 7) * k_blocks_128 + kb128);
                        if constexpr (kIsFc1) {
                            sf1_nxt = __ldg(sfb_exp + static_cast<size_t>((N + col_sf) >> 7) * k_blocks_128 + kb128);
                        }
                    }
                }
            }

            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int32_t kk = 0; kk < kSm80TcBK; kk += 16) {
                uint32_t a[4];
                const int32_t ar = wm * 16 + (lane & 15);
                const int32_t ac = kk + ((lane >> 4) * 8);
                sm120_attn::ldmatrix_x4(&sA[cur][sm120_attn::swizzle_off<kSm80TcBK>(ar, ac)], a);

                uint32_t b0[4];
                const int32_t wr = wn * 16 + (lane & 7) + ((lane >> 4) * 8);
                const int32_t wc = kk + (((lane >> 3) & 1) * 8);
                sm120_attn::ldmatrix_x4(&sB0[cur][sm120_attn::swizzle_off<kSm80TcBK>(wr, wc)], b0);

                const uint32_t b0_0[2] = {b0[0], b0[1]};
                const uint32_t b0_1[2] = {b0[2], b0[3]};
                sm120_attn::mma_m16n8k16(a, b0_0, blk_acc0[0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a, b0_1, blk_acc0[1], static_cast<__nv_bfloat16*>(nullptr));

                if constexpr (kIsFc1) {
                    uint32_t b1[4];
                    sm120_attn::ldmatrix_x4(&sB1[cur][sm120_attn::swizzle_off<kSm80TcBK>(wr, wc)], b1);
                    const uint32_t b1_0[2] = {b1[0], b1[1]};
                    const uint32_t b1_1[2] = {b1[2], b1[3]};
                    sm120_attn::mma_m16n8k16(a, b1_0, blk_acc1[0], static_cast<__nv_bfloat16*>(nullptr));
                    sm120_attn::mma_m16n8k16(a, b1_1, blk_acc1[1], static_cast<__nv_bfloat16*>(nullptr));
                }
            }
            #endif

            // Promote per-128-K block scales every 2 stages (128 K-elements) or at final stage
            if ((stage & 1) == 1 || (stage + 1) == num_k_stages) {
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int32_t c0_local = wn * 16 + nt * 8 + tg * 2;
                    const int32_t c1_local = c0_local + 1;
                    const float sb0_0 = sfb0[cur][c0_local];
                    const float sb0_1 = sfb0[cur][c1_local];
                    acc0[nt][0] = fmaf(blk_acc0[nt][0], sb0_0, acc0[nt][0]);
                    acc0[nt][1] = fmaf(blk_acc0[nt][1], sb0_1, acc0[nt][1]);
                    acc0[nt][2] = fmaf(blk_acc0[nt][2], sb0_0, acc0[nt][2]);
                    acc0[nt][3] = fmaf(blk_acc0[nt][3], sb0_1, acc0[nt][3]);
                    blk_acc0[nt][0] = blk_acc0[nt][1] = blk_acc0[nt][2] = blk_acc0[nt][3] = 0.0f;
                    if constexpr (kIsFc1) {
                        const float sb1_0 = sfb1[cur][c0_local];
                        const float sb1_1 = sfb1[cur][c1_local];
                        acc1[nt][0] = fmaf(blk_acc1[nt][0], sb1_0, acc1[nt][0]);
                        acc1[nt][1] = fmaf(blk_acc1[nt][1], sb1_1, acc1[nt][1]);
                        acc1[nt][2] = fmaf(blk_acc1[nt][2], sb1_0, acc1[nt][2]);
                        acc1[nt][3] = fmaf(blk_acc1[nt][3], sb1_1, acc1[nt][3]);
                        blk_acc1[nt][0] = blk_acc1[nt][1] = blk_acc1[nt][2] = blk_acc1[nt][3] = 0.0f;
                    }
                }
            }

            if (has_next) {
                if (tid < kSm80TcBN) {
                    sfb0[nxt][tid] = sf0_nxt;
                    if constexpr (kIsFc1) sfb1[nxt][tid] = sf1_nxt;
                }
                fp8_store_w16_swizzled(pf0_nxt, sB0[nxt], b_r, b_c);
                if constexpr (kIsFc1) {
                    fp8_store_w16_swizzled(pf1_nxt, sB1[nxt], b_r, b_c);
                }
                commit_a_reg(sA[nxt], a_nxt_reg, a_nxt_reg_ready);
                if constexpr (!ActIsFp32) {
                    if (a_aligned16) moe_ptx::cp_async_wait<0>();
                }
                __syncthreads();
            }
        }

        // Epilogue
        const int32_t r0 = wm * 16 + gid;
        const int32_t r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int32_t c0 = n_base + wn * 16 + nt * 8 + tg * 2;
            const int32_t c1 = c0 + 1;
            if constexpr (kIsFc1) {
                uint16_t* dst = static_cast<uint16_t*>(out_ptr);
                if (r0 < m_cnt) {
                    const size_t row_off = static_cast<size_t>(tile.m_start + r0) * N;
                    const float v0 = qwen::silu(acc0[nt][0]) * acc1[nt][0];
                    const float v1 = qwen::silu(acc0[nt][1]) * acc1[nt][1];
                    uint16_t* dst_p = dst + row_off + c0;
                    if (c1 < N && ((reinterpret_cast<uintptr_t>(dst_p) & 3u) == 0u)) {
                        *reinterpret_cast<uint32_t*>(dst_p) = fp8_pack_bf16x2(v0, v1);
                    } else {
                        if (c0 < N) dst[row_off + c0] = qwen::f32_to_bf16(v0);
                        if (c1 < N) dst[row_off + c1] = qwen::f32_to_bf16(v1);
                    }
                }
                if (r1 < m_cnt) {
                    const size_t row_off = static_cast<size_t>(tile.m_start + r1) * N;
                    const float v2 = qwen::silu(acc0[nt][2]) * acc1[nt][2];
                    const float v3 = qwen::silu(acc0[nt][3]) * acc1[nt][3];
                    uint16_t* dst_p = dst + row_off + c0;
                    if (c1 < N && ((reinterpret_cast<uintptr_t>(dst_p) & 3u) == 0u)) {
                        *reinterpret_cast<uint32_t*>(dst_p) = fp8_pack_bf16x2(v2, v3);
                    } else {
                        if (c0 < N) dst[row_off + c0] = qwen::f32_to_bf16(v2);
                        if (c1 < N) dst[row_off + c1] = qwen::f32_to_bf16(v3);
                    }
                }
            } else {
                float* dst = static_cast<float*>(out_ptr);
                if (r0 < m_cnt) {
                    const size_t row_off = static_cast<size_t>(tile.m_start + r0) * N;
                    if (c0 < N) dst[row_off + c0] = acc0[nt][0];
                    if (c1 < N) dst[row_off + c1] = acc0[nt][1];
                }
                if (r1 < m_cnt) {
                    const size_t row_off = static_cast<size_t>(tile.m_start + r1) * N;
                    if (c0 < N) dst[row_off + c0] = acc0[nt][2];
                    if (c1 < N) dst[row_off + c1] = acc0[nt][3];
                }
            }
        }
        __syncthreads();
    }
    moe_ptx::pdl_trigger();
}

template <bool OutIsFp32>
__global__ void __launch_bounds__(256) moe_scatter_combine_kernel(
    const float* __restrict__ y_grouped,
    const int32_t* __restrict__ slot_to_grouped,
    const float* __restrict__ grouped_rw,
    void* __restrict__ out_ptr,
    int32_t num_tokens,
    int32_t hidden,
    int32_t top_k
) {
    moe_ptx::pdl_wait();
    const size_t total = static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden);
    const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int32_t tok = static_cast<int32_t>(idx / static_cast<size_t>(hidden));
        const int32_t col = static_cast<int32_t>(idx - static_cast<size_t>(tok) * static_cast<size_t>(hidden));
        const int32_t base = tok * top_k;
        float sum = 0.0f;
        for (int32_t s = 0; s < top_k; ++s) {
            const int32_t g = slot_to_grouped[base + s];
            if (g >= 0) {
                sum = fmaf(grouped_rw[g], y_grouped[static_cast<size_t>(g) * hidden + col], sum);
            }
        }
        if constexpr (OutIsFp32) {
            static_cast<float*>(out_ptr)[idx] = sum;
        } else {
            static_cast<uint16_t*>(out_ptr)[idx] = qwen::f32_to_bf16(sum);
        }
    }
    moe_ptx::pdl_trigger();
}

// Float4 variant: hidden % 4 == 0 only (dispatch-guarded, aligned). Per-element
// FMA order over s matches the scalar kernel exactly, so results are bit-exact.
template <bool OutIsFp32>
__global__ void __launch_bounds__(256) moe_scatter_combine_f4_kernel(
    const float* __restrict__ y_grouped,
    const int32_t* __restrict__ slot_to_grouped,
    const float* __restrict__ grouped_rw,
    void* __restrict__ out_ptr,
    int32_t num_tokens,
    int32_t hidden,
    int32_t top_k
) {
    moe_ptx::pdl_wait();
    const int32_t h4 = hidden >> 2;
    const size_t total4 = static_cast<size_t>(num_tokens) * static_cast<size_t>(h4);
    const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx4 < total4; idx4 += step) {
        const int32_t tok = static_cast<int32_t>(idx4 / static_cast<size_t>(h4));
        const int32_t col = static_cast<int32_t>(idx4 - static_cast<size_t>(tok) * static_cast<size_t>(h4)) * 4;
        const int32_t base = tok * top_k;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int32_t s = 0; s < top_k; ++s) {
            const int32_t g = slot_to_grouped[base + s];
            if (g >= 0) {
                const float w = grouped_rw[g];
                const float4 y = reinterpret_cast<const float4*>(y_grouped + static_cast<size_t>(g) * hidden + col)[0];
                s0 = fmaf(w, y.x, s0);
                s1 = fmaf(w, y.y, s1);
                s2 = fmaf(w, y.z, s2);
                s3 = fmaf(w, y.w, s3);
            }
        }
        if constexpr (OutIsFp32) {
            reinterpret_cast<float4*>(out_ptr)[idx4] = make_float4(s0, s1, s2, s3);
        } else {
            const uint32_t lo = fp8_pack_bf16x2(s0, s1);
            const uint32_t hi = fp8_pack_bf16x2(s2, s3);
            reinterpret_cast<uint64_t*>(out_ptr)[idx4] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        }
    }
    moe_ptx::pdl_trigger();
}

// Packed float4 variant: hidden % 4 == 0, 16B-aligned y_grouped/out_ptr, SM100+
// dispatch-guarded. Pairs adjacent lanes into float2 and calls qwen::f32x2_fma
// (__ffma2_rn on __CUDA_ARCH__ >= 1000; scalar RN fallback otherwise) while
// preserving the exact slot order and scalar accumulation order
// s_lane = fmaf(w, y_lane, s_lane). Expected bit-identical to the scalar / f4
// kernels under matched RN/FTZ semantics; not hardware-verified here, so keep it
// opt-in via qwen::moe::moe_f32x2_packed_enabled(). No f32x2_mul is used here
// because the scalar kernel accumulates with a single fused FMA, not mul + add.
template <bool OutIsFp32>
__global__ void __launch_bounds__(256) moe_scatter_combine_f4_packed_kernel(
    const float* __restrict__ y_grouped,
    const int32_t* __restrict__ slot_to_grouped,
    const float* __restrict__ grouped_rw,
    void* __restrict__ out_ptr,
    int32_t num_tokens,
    int32_t hidden,
    int32_t top_k
) {
    moe_ptx::pdl_wait();
    const int32_t h4 = hidden >> 2;
    const size_t total4 = static_cast<size_t>(num_tokens) * static_cast<size_t>(h4);
    const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx4 < total4; idx4 += step) {
        const int32_t tok = static_cast<int32_t>(idx4 / static_cast<size_t>(h4));
        const int32_t col = static_cast<int32_t>(idx4 - static_cast<size_t>(tok) * static_cast<size_t>(h4)) * 4;
        const int32_t base = tok * top_k;
        float2 s01 = make_float2(0.0f, 0.0f);
        float2 s23 = make_float2(0.0f, 0.0f);
        for (int32_t s = 0; s < top_k; ++s) {
            const int32_t g = slot_to_grouped[base + s];
            if (g >= 0) {
                const float w = grouped_rw[g];
                const float2 w2 = make_float2(w, w);
                const float4 y = reinterpret_cast<const float4*>(y_grouped + static_cast<size_t>(g) * hidden + col)[0];
                s01 = qwen::f32x2_fma(w2, make_float2(y.x, y.y), s01);
                s23 = qwen::f32x2_fma(w2, make_float2(y.z, y.w), s23);
            }
        }
        if constexpr (OutIsFp32) {
            reinterpret_cast<float4*>(out_ptr)[idx4] = make_float4(s01.x, s01.y, s23.x, s23.y);
        } else {
            const uint32_t lo = fp8_pack_bf16x2(s01.x, s01.y);
            const uint32_t hi = fp8_pack_bf16x2(s23.x, s23.y);
            reinterpret_cast<uint64_t*>(out_ptr)[idx4] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        }
    }
    moe_ptx::pdl_trigger();
}
// Vectorized BF16-input (8 x BF16 = 128-bit uint4 load) weighted scatter-combine.
// Accumulates all top_k experts in FP32 and writes BF16 (uint4) or FP32 (2x float4).
// Cuts FC2 -> scatter-combine DRAM traffic by 2x vs FP32 y_grouped.
template <bool OutIsFp32>
__global__ void __launch_bounds__(256) moe_scatter_combine_bf16_v8_kernel(
    const uint16_t* __restrict__ y_grouped_bf16,
    const int32_t* __restrict__ slot_to_grouped,
    const float* __restrict__ grouped_rw,
    void* __restrict__ out_ptr,
    int32_t num_tokens,
    int32_t hidden,
    int32_t top_k
) {
    moe_ptx::pdl_wait();
    const int32_t h8 = hidden >> 3;
    const size_t total8 = static_cast<size_t>(num_tokens) * static_cast<size_t>(h8);
    const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx8 < total8; idx8 += step) {
        const int32_t tok = static_cast<int32_t>(idx8 / static_cast<size_t>(h8));
        const int32_t col = static_cast<int32_t>(idx8 - static_cast<size_t>(tok) * static_cast<size_t>(h8)) * 8;
        const int32_t base = tok * top_k;
        float2 s01 = make_float2(0.0f, 0.0f);
        float2 s23 = make_float2(0.0f, 0.0f);
        float2 s45 = make_float2(0.0f, 0.0f);
        float2 s67 = make_float2(0.0f, 0.0f);
        for (int32_t s = 0; s < top_k; ++s) {
            const int32_t g = slot_to_grouped[base + s];
            if (g >= 0) {
                const float w = grouped_rw[g];
                const float2 w2 = make_float2(w, w);
                const uint4 y = reinterpret_cast<const uint4*>(
                    y_grouped_bf16 + static_cast<size_t>(g) * hidden + col)[0];
                const float2 y01 = make_float2(
                    qwen::bf16_to_f32(static_cast<uint16_t>(y.x & 0xFFFFu)),
                    qwen::bf16_to_f32(static_cast<uint16_t>(y.x >> 16)));
                const float2 y23 = make_float2(
                    qwen::bf16_to_f32(static_cast<uint16_t>(y.y & 0xFFFFu)),
                    qwen::bf16_to_f32(static_cast<uint16_t>(y.y >> 16)));
                const float2 y45 = make_float2(
                    qwen::bf16_to_f32(static_cast<uint16_t>(y.z & 0xFFFFu)),
                    qwen::bf16_to_f32(static_cast<uint16_t>(y.z >> 16)));
                const float2 y67 = make_float2(
                    qwen::bf16_to_f32(static_cast<uint16_t>(y.w & 0xFFFFu)),
                    qwen::bf16_to_f32(static_cast<uint16_t>(y.w >> 16)));
                s01 = qwen::f32x2_fma(w2, y01, s01);
                s23 = qwen::f32x2_fma(w2, y23, s23);
                s45 = qwen::f32x2_fma(w2, y45, s45);
                s67 = qwen::f32x2_fma(w2, y67, s67);
            }
        }
        if constexpr (OutIsFp32) {
            float4* out4 = reinterpret_cast<float4*>(out_ptr);
            out4[idx8 * 2] = make_float4(s01.x, s01.y, s23.x, s23.y);
            out4[idx8 * 2 + 1] = make_float4(s45.x, s45.y, s67.x, s67.y);
        } else {
            uint4 out_v;
            out_v.x = fp8_pack_bf16x2(s01.x, s01.y);
            out_v.y = fp8_pack_bf16x2(s23.x, s23.y);
            out_v.z = fp8_pack_bf16x2(s45.x, s45.y);
            out_v.w = fp8_pack_bf16x2(s67.x, s67.y);
            reinterpret_cast<uint4*>(out_ptr)[idx8] = out_v;
        }
    }
    moe_ptx::pdl_trigger();
}
__global__ void __launch_bounds__(256) moe_f32_to_bf16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t total
) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        dst[idx] = qwen::f32_to_bf16(src[idx]);
    }
}

// ---------------------------------------------------------------------------
// BF16 Shared Expert Fallback Kernels (used when libcublasLt is unavailable)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) shared_expert_gate_up_silu_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gate_up_w,
    float* __restrict__ mid_f32,
    uint16_t* __restrict__ mid_bf16,
    int32_t tokens,
    int32_t hidden,
    int32_t inter
) {
    const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x)) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t total = tokens * inter;
    if (warp_id >= total) return;
    const int32_t tok = warp_id / inter;
    const int32_t col = warp_id - tok * inter;
    const uint16_t* x_row = x + static_cast<int64_t>(tok) * hidden;
    const uint16_t* gw_row = gate_up_w + static_cast<int64_t>(col) * hidden;
    const uint16_t* uw_row = gate_up_w + static_cast<int64_t>(inter + col) * hidden;
    float g = 0.0f, u = 0.0f;
    const bool vec8 = ((hidden & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(gw_row) | reinterpret_cast<uintptr_t>(uw_row)) & 15u) == 0u);
    if (vec8) {
        for (int32_t k = lane * 8; k < hidden; k += 256) {
            const uint4 xv = *reinterpret_cast<const uint4*>(x_row + k);
            const uint4 gv = qwen::ld_global_evict_first_uint4(gw_row + k);
            const uint4 uv = qwen::ld_global_evict_first_uint4(uw_row + k);
            uint16_t xa[8], ga[8], ua[8];
            memcpy(xa, &xv, 16);
            memcpy(ga, &gv, 16);
            memcpy(ua, &uv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xval = qwen::bf16_to_f32(xa[j]);
                g = fmaf(xval, qwen::bf16_to_f32(ga[j]), g);
                u = fmaf(xval, qwen::bf16_to_f32(ua[j]), u);
            }
        }
    } else {
        for (int32_t k = lane; k < hidden; k += 32) {
            const float xv = qwen::bf16_to_f32(__ldg(x_row + k));
            g = fmaf(xv, qwen::bf16_to_f32(__ldg(gw_row + k)), g);
            u = fmaf(xv, qwen::bf16_to_f32(__ldg(uw_row + k)), u);
        }
    }
    g = moe_ptx::warp_sum(g);
    u = moe_ptx::warp_sum(u);
    if (lane == 0) {
        const float val = qwen::silu(g) * u;
        if (mid_f32) mid_f32[warp_id] = val;
        if (mid_bf16) mid_bf16[warp_id] = qwen::f32_to_bf16(val);
    }
}

__global__ void __launch_bounds__(256) shared_expert_swiglu_from_gemm_kernel(
    const uint16_t* __restrict__ gate_up_out,
    uint16_t* __restrict__ mid_bf16,
    int32_t tokens,
    int32_t inter
) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool vec8 = ((inter & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(gate_up_out) | reinterpret_cast<uintptr_t>(mid_bf16)) & 15u) == 0u);
    if (vec8) {
        const int64_t inter8 = inter >> 3;
        const int64_t total8 = static_cast<int64_t>(tokens) * inter8;
        const uint4* gu4 = reinterpret_cast<const uint4*>(gate_up_out);
        uint4* mid4 = reinterpret_cast<uint4*>(mid_bf16);
        for (int64_t idx = tid; idx < total8; idx += stride) {
            const int64_t tok = idx / inter8;
            const int64_t col8 = idx - tok * inter8;
            const int64_t base8 = tok * (2 * inter8);
            const uint4 gv = gu4[base8 + col8];
            const uint4 uv = gu4[base8 + inter8 + col8];
            uint16_t ga[8], ua[8], oa[8];
            std::memcpy(ga, &gv, 16);
            std::memcpy(ua, &uv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                oa[j] = qwen::f32_to_bf16(qwen::silu(qwen::bf16_to_f32(ga[j])) * qwen::bf16_to_f32(ua[j]));
            }
            uint4 ov;
            std::memcpy(&ov, oa, 16);
            mid4[idx] = ov;
        }
        return;
    }
    const int64_t total = static_cast<int64_t>(tokens) * inter;
    for (int64_t idx = tid; idx < total; idx += stride) {
        const int64_t tok = idx / inter;
        const int64_t col = idx - tok * inter;
        const int64_t base = tok * (2 * inter);
        const float g = qwen::bf16_to_f32(gate_up_out[base + col]);
        const float u = qwen::bf16_to_f32(gate_up_out[base + inter + col]);
        mid_bf16[idx] = qwen::f32_to_bf16(qwen::silu(g) * u);
    }
}

__global__ void __launch_bounds__(256) shared_expert_gate_scale_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gate_w,
    float* __restrict__ gate_scales,
    int32_t tokens,
    int32_t hidden
) {
    const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x)) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (warp_id >= tokens) return;
    const uint16_t* x_row = x + static_cast<int64_t>(warp_id) * hidden;
    float dot = 0.0f;
    const bool vec8 = ((hidden & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(gate_w)) & 15u) == 0u);
    if (vec8) {
        for (int32_t k = lane * 8; k < hidden; k += 256) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + k));
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(gate_w + k));
            uint16_t xa[8], wa[8];
            std::memcpy(xa, &xv, 16);
            std::memcpy(wa, &wv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fmaf(qwen::bf16_to_f32(xa[j]), qwen::bf16_to_f32(wa[j]), dot);
            }
        }
    } else {
        for (int32_t k = lane; k < hidden; k += 32) {
            dot = fmaf(qwen::bf16_to_f32(__ldg(x_row + k)), qwen::bf16_to_f32(__ldg(gate_w + k)), dot);
        }
    }
    dot = moe_ptx::warp_sum(dot);
    if (lane == 0) {
        gate_scales[warp_id] = qwen::sigmoid(dot);
    }
}

__global__ void __launch_bounds__(256) shared_expert_down_fallback_kernel(
    const uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ down_w,
    const float* __restrict__ gate_scales,
    uint16_t* __restrict__ out,
    int32_t tokens,
    int32_t hidden,
    int32_t inter,
    bool add_to_output
) {
    const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x)) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t total = tokens * hidden;
    if (warp_id >= total) return;
    const int32_t tok = warp_id / hidden;
    const int32_t col = warp_id - tok * hidden;
    const uint16_t* m_row = mid_bf16 + static_cast<int64_t>(tok) * inter;
    const uint16_t* dw_row = down_w + static_cast<int64_t>(col) * inter;
    float acc = 0.0f;
    const bool vec8 = ((inter & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(m_row) | reinterpret_cast<uintptr_t>(dw_row)) & 15u) == 0u);
    if (vec8) {
        for (int32_t k = lane * 8; k < inter; k += 256) {
            const uint4 mv = *reinterpret_cast<const uint4*>(m_row + k);
            const uint4 dv = qwen::ld_global_evict_first_uint4(dw_row + k);
            uint16_t ma[8], da[8];
            memcpy(ma, &mv, 16);
            memcpy(da, &dv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(qwen::bf16_to_f32(ma[j]), qwen::bf16_to_f32(da[j]), acc);
            }
        }
    } else {
        for (int32_t k = lane; k < inter; k += 32) {
            acc = fmaf(qwen::bf16_to_f32(__ldg(m_row + k)), qwen::bf16_to_f32(__ldg(dw_row + k)), acc);
        }
    }
    acc = moe_ptx::warp_sum(acc);
    if (lane == 0) {
        const float scaled = acc * gate_scales[tok];
        const float prev = add_to_output ? qwen::bf16_to_f32(out[warp_id]) : 0.0f;
        out[warp_id] = qwen::f32_to_bf16(prev + scaled);
    }
}

__global__ void __launch_bounds__(256) shared_expert_apply_scale_add_kernel(
    const uint16_t* __restrict__ down_out,
    const float* __restrict__ gate_scales,
    uint16_t* __restrict__ out,
    int32_t tokens,
    int32_t hidden,
    bool add_to_output
) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool vec8 = ((hidden & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(down_out) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
    if (vec8) {
        const int64_t hidden8 = hidden >> 3;
        const int64_t total8 = static_cast<int64_t>(tokens) * hidden8;
        const uint4* dn4 = reinterpret_cast<const uint4*>(down_out);
        uint4* out4 = reinterpret_cast<uint4*>(out);
        for (int64_t idx = tid; idx < total8; idx += stride) {
            const int32_t tok = static_cast<int32_t>(idx / hidden8);
            const float gs = __ldg(gate_scales + tok);
            const uint4 dv = dn4[idx];
            const uint4 pv = add_to_output ? out4[idx] : make_uint4(0u, 0u, 0u, 0u);
            uint16_t da[8], pa[8], oa[8];
            std::memcpy(da, &dv, 16);
            if (add_to_output) std::memcpy(pa, &pv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float scaled = qwen::bf16_to_f32(da[j]) * gs;
                const float prev = add_to_output ? qwen::bf16_to_f32(pa[j]) : 0.0f;
                oa[j] = qwen::f32_to_bf16(prev + scaled);
            }
            uint4 ov;
            std::memcpy(&ov, oa, 16);
            out4[idx] = ov;
        }
        return;
    }
    const int64_t total = static_cast<int64_t>(tokens) * hidden;
    for (int64_t idx = tid; idx < total; idx += stride) {
        const int32_t tok = static_cast<int32_t>(idx / hidden);
        const float scaled = qwen::bf16_to_f32(down_out[idx]) * gate_scales[tok];
        const float prev = add_to_output ? qwen::bf16_to_f32(out[idx]) : 0.0f;
        out[idx] = qwen::f32_to_bf16(prev + scaled);
    }
}

__global__ void __launch_bounds__(256) bf16_add_inplace_kernel(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int64_t total
) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        const int64_t total8 = total >> 3;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int64_t idx = tid; idx < total8; idx += stride) {
            const uint4 dv = dst4[idx];
            const uint4 sv = src4[idx];
            uint16_t da[8], sa[8];
            std::memcpy(da, &dv, 16);
            std::memcpy(sa, &sv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                da[j] = qwen::f32_to_bf16(qwen::bf16_to_f32(da[j]) + qwen::bf16_to_f32(sa[j]));
            }
            uint4 ov;
            std::memcpy(&ov, da, 16);
            dst4[idx] = ov;
        }
        const int64_t tail_base = total8 << 3;
        for (int64_t idx = tail_base + tid; idx < total; idx += stride) {
            dst[idx] = qwen::f32_to_bf16(qwen::bf16_to_f32(dst[idx]) + qwen::bf16_to_f32(src[idx]));
        }
        return;
    }
    for (int64_t idx = tid; idx < total; idx += stride) {
        dst[idx] = qwen::f32_to_bf16(qwen::bf16_to_f32(dst[idx]) + qwen::bf16_to_f32(src[idx]));
    }
}

template <int kThreads>
__device__ __forceinline__ void shared_fp8_stage_x_chunk(
    const uint16_t* __restrict__ x_bf16,
    uint16_t* s_x_row,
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
        uint4 staged;
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        uint16_t arr[8];
        std::memcpy(arr, &raw, 16);
        uint32_t out_w[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 h2 = __floats2half2_rn(
                qwen::bf16_to_f32(arr[2 * j + 0]) * 0.03125f,
                qwen::bf16_to_f32(arr[2 * j + 1]) * 0.03125f);
            std::memcpy(&out_w[j], &h2, 4);
        }
        staged = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
#else
        staged = raw;
#endif
        const int32_t k_loc = v << 3;
        *reinterpret_cast<uint4*>(s_x_row + ((k_loc >> 7) * 136 + (k_loc & 127))) = staged;
    }
}

__device__ __forceinline__ void shared_fp8_load_x16_smem(
    const uint16_t* __restrict__ s_x_16,
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t (&x_out)[8]
#else
    float (&x_out)[16]
#endif
) {
    const uint4 x_lo = *reinterpret_cast<const uint4*>(s_x_16);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(s_x_16 + 8);
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    x_out[0] = x_lo.x; x_out[1] = x_lo.y; x_out[2] = x_lo.z; x_out[3] = x_lo.w;
    x_out[4] = x_hi.x; x_out[5] = x_hi.y; x_out[6] = x_hi.z; x_out[7] = x_hi.w;
#else
    const uint32_t xw[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        x_out[2 * i + 0] = qwen::bf16_to_f32(static_cast<uint16_t>(xw[i] & 0xFFFFu));
        x_out[2 * i + 1] = qwen::bf16_to_f32(static_cast<uint16_t>(xw[i] >> 16));
    }
#endif
}

__device__ __forceinline__ void shared_fp8_dot16_regs(
    uint4 raw_w,
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const uint32_t (&x_in)[8],
#else
    const float (&x_in)[16],
#endif
    float& acc
) {
    const uint32_t ww[4] = {raw_w.x, raw_w.y, raw_w.z, raw_w.w};
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
        const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
        h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw0), *reinterpret_cast<const __half2*>(&x_in[2 * q + 0]), h_acc);
        h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw1), *reinterpret_cast<const __half2*>(&x_in[2 * q + 1]), h_acc);
    }
    const float2 f2 = __half22float2(h_acc);
    acc = fmaf(f2.x + f2.y, 32.0f, acc);
#else
    float psum = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float wf[4];
        moe_ptx::fp8x4_to_f32x4(ww[q], wf);
        const int base = q * 4;
        psum = fmaf(wf[0], x_in[base + 0], psum);
        psum = fmaf(wf[1], x_in[base + 1], psum);
        psum = fmaf(wf[2], x_in[base + 2], psum);
        psum = fmaf(wf[3], x_in[base + 3], psum);
    }
    acc += psum;
#endif
}

// Fused FP8 decode gate+up+SiLU+shared_gate_scale kernel (tokens <= MaxM, aligned %16 dims).
// Grid: ((inter + kWarps * RowsPerWarp - 1) / (kWarps * RowsPerWarp)) + 1 blocks.
// Block (gridDim.x - 1) computes sigmoid(x @ shared_gate_weight) -> gate_scales[0..tokens-1].
template <int kWarps, int MaxM, int RowsPerWarp>
__global__ void __launch_bounds__(kWarps * 32) shared_expert_fp8_decode_gate_up_silu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ gate_up_fp8,
    const float* __restrict__ gate_up_scales,
    const uint16_t* __restrict__ shared_gate_weight,
    uint16_t* __restrict__ mid_bf16,
    float* __restrict__ gate_scales,
    int32_t tokens,
    int32_t hidden,
    int32_t inter
) {
    moe_ptx::pdl_wait();
    constexpr int32_t kThreads = kWarps * 32;
    constexpr int32_t kChunk = (MaxM <= 4) ? 2048 : 1024;
    constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
    __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];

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
            dot = moe_ptx::warp_sum(dot);
            if (lane == 0) {
                gate_scales[m] = qwen::sigmoid(dot);
            }
        }
        moe_ptx::pdl_trigger();
        return;
    }

    const int32_t col0 = (static_cast<int32_t>(blockIdx.x) * kWarps + warp) * RowsPerWarp;
    const uint8_t* gw_rows[RowsPerWarp];
    const uint8_t* uw_rows[RowsPerWarp];
    float g_scales[RowsPerWarp];
    float u_scales[RowsPerWarp];
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int32_t col = col0 + r;
        if (col < inter) {
            gw_rows[r] = gate_up_fp8 + static_cast<int64_t>(col) * hidden;
            uw_rows[r] = gate_up_fp8 + static_cast<int64_t>(inter + col) * hidden;
            g_scales[r] = __ldg(gate_up_scales + col);
            u_scales[r] = __ldg(gate_up_scales + inter + col);
        } else {
            gw_rows[r] = nullptr;
            uw_rows[r] = nullptr;
            g_scales[r] = 0.0f;
            u_scales[r] = 0.0f;
        }
    }

    float g_acc[RowsPerWarp][MaxM];
    float u_acc[RowsPerWarp][MaxM];
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            g_acc[r][m] = 0.0f;
            u_acc[r][m] = 0.0f;
        }
    }

    for (int32_t k_base = 0; k_base < hidden; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, hidden - k_base);
        for (int32_t m = 0; m < tokens; ++m) {
            shared_fp8_stage_x_chunk<kThreads>(x_bf16, s_x[m], m, k_base, k_rem, hidden, tid);
        }
        if constexpr (kWarps > 1) __syncthreads();
        else __syncwarp();

        const int32_t k_first = lane * 16;
        if (k_first < k_rem) {
            uint4 gw_cur[RowsPerWarp], uw_cur[RowsPerWarp];
            #pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                if (gw_rows[r]) {
                    gw_cur[r] = qwen::ld_global_evict_first_uint4(gw_rows[r] + k_base + k_first);
                    uw_cur[r] = qwen::ld_global_evict_first_uint4(uw_rows[r] + k_base + k_first);
                }
            }

            for (int32_t k_loc = k_first; k_loc < k_rem; k_loc += 512) {
                const int32_t k_nxt = k_loc + 512;
                const bool has_nxt = (k_nxt < k_rem);
                uint4 gw_nxt[RowsPerWarp], uw_nxt[RowsPerWarp];
                if (has_nxt) {
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        if (gw_rows[r]) {
                            gw_nxt[r] = qwen::ld_global_evict_first_uint4(gw_rows[r] + k_base + k_nxt);
                            uw_nxt[r] = qwen::ld_global_evict_first_uint4(uw_rows[r] + k_base + k_nxt);
                        }
                    }
                }

                const int32_t smem_off = (k_loc >> 7) * 136 + (k_loc & 127);
                #pragma unroll
                for (int m = 0; m < MaxM; ++m) {
                    if (m < tokens) {
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                        uint32_t x_in[8];
#else
                        float x_in[16];
#endif
                        shared_fp8_load_x16_smem(s_x[m] + smem_off, x_in);
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            if (gw_rows[r]) {
                                shared_fp8_dot16_regs(gw_cur[r], x_in, g_acc[r][m]);
                                shared_fp8_dot16_regs(uw_cur[r], x_in, u_acc[r][m]);
                            }
                        }
                    }
                }

                if (has_nxt) {
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        gw_cur[r] = gw_nxt[r];
                        uw_cur[r] = uw_nxt[r];
                    }
                }
            }
        }
        if ((k_base + kChunk) < hidden) {
            if constexpr (kWarps > 1) __syncthreads();
            else __syncwarp();
        }
    }

    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int32_t col = col0 + r;
        if (col < inter) {
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < tokens) {
                    const float g = moe_ptx::warp_sum(g_acc[r][m]) * g_scales[r];
                    const float u = moe_ptx::warp_sum(u_acc[r][m]) * u_scales[r];
                    if (lane == 0) {
                        mid_bf16[static_cast<int64_t>(m) * inter + col] = qwen::f32_to_bf16(qwen::silu(g) * u);
                    }
                }
            }
        }
    }
    moe_ptx::pdl_trigger();
}

// Fused FP8 decode down-projection + gate_scale + optional output accumulate kernel.
template <int kWarps, int MaxM, int RowsPerWarp, bool AddToOutput, int MaxKChunk = 2048>
__global__ void __launch_bounds__(kWarps * 32) shared_expert_fp8_decode_down_kernel(
    const uint16_t* __restrict__ mid_bf16,
    const uint8_t* __restrict__ down_fp8,
    const float* __restrict__ down_scales,
    const float* __restrict__ gate_scales,
    uint16_t* __restrict__ out_bf16,
    int32_t tokens,
    int32_t hidden,
    int32_t inter
) {
    moe_ptx::pdl_wait();
    constexpr int32_t kThreads = kWarps * 32;
    constexpr int32_t kChunk = (MaxM <= 4) ? MaxKChunk : ((MaxKChunk < 1024) ? MaxKChunk : 1024);
    constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
    __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t row0 = (static_cast<int32_t>(blockIdx.x) * kWarps + warp) * RowsPerWarp;

    const uint8_t* w_rows[RowsPerWarp];
    float r_scales[RowsPerWarp];
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int32_t row = row0 + r;
        if (row < hidden) {
            w_rows[r] = down_fp8 + static_cast<int64_t>(row) * inter;
            r_scales[r] = __ldg(down_scales + row);
        } else {
            w_rows[r] = nullptr;
            r_scales[r] = 0.0f;
        }
    }

    float gs[MaxM];
    #pragma unroll
    for (int m = 0; m < MaxM; ++m) {
        gs[m] = (m < tokens) ? __ldg(gate_scales + m) : 0.0f;
    }

    float acc[RowsPerWarp][MaxM];
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    for (int32_t k_base = 0; k_base < inter; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, inter - k_base);
        for (int32_t m = 0; m < tokens; ++m) {
            shared_fp8_stage_x_chunk<kThreads>(mid_bf16, s_x[m], m, k_base, k_rem, inter, tid);
        }
        if constexpr (kWarps > 1) __syncthreads();
        else __syncwarp();

        for (int32_t k_loc = lane * 16; k_loc < k_rem; k_loc += 512) {
            uint4 w_v[RowsPerWarp];
            #pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                if (w_rows[r]) {
                    w_v[r] = qwen::ld_global_evict_first_uint4(w_rows[r] + k_base + k_loc);
                }
            }
            const int32_t smem_off = (k_loc >> 7) * 136 + (k_loc & 127);
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < tokens) {
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                    uint32_t x_in[8];
#else
                    float x_in[16];
#endif
                    shared_fp8_load_x16_smem(s_x[m] + smem_off, x_in);
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        if (w_rows[r]) {
                            shared_fp8_dot16_regs(w_v[r], x_in, acc[r][m]);
                        }
                    }
                }
            }
        }
        if ((k_base + kChunk) < inter) {
            if constexpr (kWarps > 1) __syncthreads();
            else __syncwarp();
        }
    }

    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int32_t row = row0 + r;
        if (row < hidden) {
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < tokens) {
                    const float val = moe_ptx::warp_sum(acc[r][m]) * r_scales[r] * gs[m];
                    if (lane == 0) {
                        uint16_t* dst = out_bf16 + static_cast<int64_t>(m) * hidden + row;
                        if constexpr (AddToOutput) {
                            *dst = qwen::f32_to_bf16(qwen::bf16_to_f32(*dst) + val);
                        } else {
                            *dst = qwen::f32_to_bf16(val);
                        }
                    }
                }
            }
        }
    }
    moe_ptx::pdl_trigger();
}

// Split-K FP8 decode gate+up+SiLU+shared_gate_scale kernel for high-SM GPUs (sm_count >= 100).
// Grid: (inter + 1) blocks -> 1 output column per CTA, 4 warps (128 threads) split K in parallel.
// When MaxM == 1, loads x directly into registers (zero SMEM activation staging!).
template <int MaxM>
__global__ void __launch_bounds__(128) shared_expert_fp8_decode_gate_up_silu_splitk_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ gate_up_fp8,
    const float* __restrict__ gate_up_scales,
    const uint16_t* __restrict__ shared_gate_weight,
    uint16_t* __restrict__ mid_bf16,
    float* __restrict__ gate_scales,
    int32_t tokens,
    int32_t hidden,
    int32_t inter
) {
    moe_ptx::pdl_wait();
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    if (static_cast<int32_t>(blockIdx.x) == static_cast<int32_t>(gridDim.x) - 1) {
        for (int32_t m = warp; m < tokens; m += 4) {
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
            dot = moe_ptx::warp_sum(dot);
            if (lane == 0) gate_scales[m] = qwen::sigmoid(dot);
        }
        moe_ptx::pdl_trigger();
        return;
    }

    const int32_t col = static_cast<int32_t>(blockIdx.x);
    if (col >= inter) { moe_ptx::pdl_trigger(); return; }

    const uint8_t* gw_row = gate_up_fp8 + static_cast<int64_t>(col) * hidden;
    const uint8_t* uw_row = gate_up_fp8 + static_cast<int64_t>(inter + col) * hidden;
    const float g_scale = __ldg(gate_up_scales + col);
    const float u_scale = __ldg(gate_up_scales + inter + col);

    if constexpr (MaxM == 1) {
        __shared__ float s_red[2][4];
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (int32_t k_loc = tid * 16; k_loc < hidden; k_loc += 2048) {
            const uint4 gw_v = qwen::ld_global_evict_first_uint4(gw_row + k_loc);
            const uint4 uw_v = qwen::ld_global_evict_first_uint4(uw_row + k_loc);
            const uint4 x_lo = __ldg(reinterpret_cast<const uint4*>(x_bf16 + k_loc));
            const uint4 x_hi = __ldg(reinterpret_cast<const uint4*>(x_bf16 + k_loc + 8));
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            uint16_t a0[8], a1[8];
            std::memcpy(a0, &x_lo, 16);
            std::memcpy(a1, &x_hi, 16);
            uint32_t x_in[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 h0 = __floats2half2_rn(
                    qwen::bf16_to_f32(a0[2 * j + 0]) * 0.03125f,
                    qwen::bf16_to_f32(a0[2 * j + 1]) * 0.03125f);
                const __half2 h1 = __floats2half2_rn(
                    qwen::bf16_to_f32(a1[2 * j + 0]) * 0.03125f,
                    qwen::bf16_to_f32(a1[2 * j + 1]) * 0.03125f);
                std::memcpy(&x_in[j], &h0, 4);
                std::memcpy(&x_in[4 + j], &h1, 4);
            }
#else
            const uint32_t xw[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
            float x_in[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                x_in[2 * j + 0] = qwen::bf16_to_f32(static_cast<uint16_t>(xw[j] & 0xFFFFu));
                x_in[2 * j + 1] = qwen::bf16_to_f32(static_cast<uint16_t>(xw[j] >> 16));
            }
#endif
            shared_fp8_dot16_regs(gw_v, x_in, g_acc);
            shared_fp8_dot16_regs(uw_v, x_in, u_acc);
        }
        g_acc = moe_ptx::warp_sum(g_acc);
        u_acc = moe_ptx::warp_sum(u_acc);
        if (lane == 0) {
            s_red[0][warp] = g_acc;
            s_red[1][warp] = u_acc;
        }
        __syncthreads();
        if (warp == 0) {
            const float g = moe_ptx::warp_sum((lane < 4) ? s_red[0][lane] : 0.0f) * g_scale;
            const float u = moe_ptx::warp_sum((lane < 4) ? s_red[1][lane] : 0.0f) * u_scale;
            if (lane == 0) {
                mid_bf16[col] = qwen::f32_to_bf16(qwen::silu(g) * u);
            }
        }
    } else {
        constexpr int32_t kChunk = (MaxM <= 4) ? 2048 : 1024;
        constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
        __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];
        __shared__ float s_red[2][4][MaxM];

        float g_acc[MaxM];
        float u_acc[MaxM];
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            g_acc[m] = 0.0f;
            u_acc[m] = 0.0f;
        }
        for (int32_t k_base = 0; k_base < hidden; k_base += kChunk) {
            const int32_t k_rem = min(kChunk, hidden - k_base);
            for (int32_t m = 0; m < tokens; ++m) {
                shared_fp8_stage_x_chunk<128>(x_bf16, s_x[m], m, k_base, k_rem, hidden, tid);
            }
            __syncthreads();

            for (int32_t k_loc = tid * 16; k_loc < k_rem; k_loc += 2048) {
                const uint4 gw_v = qwen::ld_global_evict_first_uint4(gw_row + k_base + k_loc);
                const uint4 uw_v = qwen::ld_global_evict_first_uint4(uw_row + k_base + k_loc);
                const int32_t smem_off = (k_loc >> 7) * 136 + (k_loc & 127);
                #pragma unroll
                for (int m = 0; m < MaxM; ++m) {
                    if (m < tokens) {
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                        uint32_t x_in[8];
#else
                        float x_in[16];
#endif
                        shared_fp8_load_x16_smem(s_x[m] + smem_off, x_in);
                        shared_fp8_dot16_regs(gw_v, x_in, g_acc[m]);
                        shared_fp8_dot16_regs(uw_v, x_in, u_acc[m]);
                    }
                }
            }
            if ((k_base + kChunk) < hidden) __syncthreads();
        }
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < tokens) {
                const float g = moe_ptx::warp_sum(g_acc[m]);
                const float u = moe_ptx::warp_sum(u_acc[m]);
                if (lane == 0) {
                    s_red[0][warp][m] = g;
                    s_red[1][warp][m] = u;
                }
            }
        }
        __syncthreads();
        if (warp == 0 && lane < tokens) {
            const float g = (s_red[0][0][lane] + s_red[0][1][lane] + s_red[0][2][lane] + s_red[0][3][lane]) * g_scale;
            const float u = (s_red[1][0][lane] + s_red[1][1][lane] + s_red[1][2][lane] + s_red[1][3][lane]) * u_scale;
            mid_bf16[static_cast<int64_t>(lane) * inter + col] = qwen::f32_to_bf16(qwen::silu(g) * u);
        }
    }
    moe_ptx::pdl_trigger();
}

template <int32_t kThreads>
__device__ __forceinline__ void shared_bf16_stage_x_chunk(
    const uint16_t* __restrict__ x_bf16,
    uint16_t* s_x_row,
    int32_t m,
    int32_t k_base,
    int32_t k_rem,
    int32_t K,
    int32_t tid
) {
    const uint16_t* x_row = x_bf16 + static_cast<int64_t>(m) * K + k_base;
    const int32_t n8 = k_rem >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(x_row);
    for (int32_t v = tid; v < n8; v += kThreads) {
        const int32_t k_loc = v << 3;
        const int32_t smem_off = (k_loc >> 7) * 136 + (k_loc & 127);
        *reinterpret_cast<uint4*>(s_x_row + smem_off) = __ldg(src4 + v);
    }
}

template <int MaxM>
__global__ void __launch_bounds__(128) shared_expert_bf16_decode_gate_up_silu_splitk_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ gate_up_bf16,
    const uint16_t* __restrict__ shared_gate_weight,
    uint16_t* __restrict__ mid_bf16,
    float* __restrict__ gate_scales,
    int32_t tokens,
    int32_t hidden,
    int32_t inter
) {
    moe_ptx::pdl_wait();
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    if (static_cast<int32_t>(blockIdx.x) == static_cast<int32_t>(gridDim.x) - 1) {
        for (int32_t m = warp; m < tokens; m += 4) {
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
            dot = moe_ptx::warp_sum(dot);
            if (lane == 0) gate_scales[m] = qwen::sigmoid(dot);
        }
        moe_ptx::pdl_trigger();
        return;
    }

    const int32_t col = static_cast<int32_t>(blockIdx.x);
    if (col >= inter) { moe_ptx::pdl_trigger(); return; }

    const uint16_t* gw_row = gate_up_bf16 + static_cast<int64_t>(col) * hidden;
    const uint16_t* uw_row = gate_up_bf16 + static_cast<int64_t>(inter + col) * hidden;

    if constexpr (MaxM == 1) {
        __shared__ float s_red[2][4];
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (int32_t k_loc = tid * 8; k_loc < hidden; k_loc += 1024) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_bf16 + k_loc));
            const uint4 gw_v = qwen::ld_global_evict_first_uint4(gw_row + k_loc);
            const uint4 uw_v = qwen::ld_global_evict_first_uint4(uw_row + k_loc);
            uint16_t xa[8], ga[8], ua[8];
            std::memcpy(xa, &xv, 16);
            std::memcpy(ga, &gw_v, 16);
            std::memcpy(ua, &uw_v, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xval = qwen::bf16_to_f32(xa[j]);
                g_acc = fmaf(xval, qwen::bf16_to_f32(ga[j]), g_acc);
                u_acc = fmaf(xval, qwen::bf16_to_f32(ua[j]), u_acc);
            }
        }
        g_acc = moe_ptx::warp_sum(g_acc);
        u_acc = moe_ptx::warp_sum(u_acc);
        if (lane == 0) {
            s_red[0][warp] = g_acc;
            s_red[1][warp] = u_acc;
        }
        __syncthreads();
        if (warp == 0) {
            const float g = moe_ptx::warp_sum((lane < 4) ? s_red[0][lane] : 0.0f);
            const float u = moe_ptx::warp_sum((lane < 4) ? s_red[1][lane] : 0.0f);
            if (lane == 0) {
                mid_bf16[col] = qwen::f32_to_bf16(qwen::silu(g) * u);
            }
        }
    } else {
        constexpr int32_t kChunk = 2048;
        constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
        __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];
        __shared__ float s_red[2][4][MaxM];

        float g_acc[MaxM];
        float u_acc[MaxM];
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            g_acc[m] = 0.0f;
            u_acc[m] = 0.0f;
        }
        for (int32_t k_base = 0; k_base < hidden; k_base += kChunk) {
            const int32_t k_rem = min(kChunk, hidden - k_base);
            for (int32_t m = 0; m < tokens; ++m) {
                shared_bf16_stage_x_chunk<128>(x_bf16, s_x[m], m, k_base, k_rem, hidden, tid);
            }
            __syncthreads();

            for (int32_t k_loc = tid * 8; k_loc < k_rem; k_loc += 1024) {
                const uint4 gw_v = qwen::ld_global_evict_first_uint4(gw_row + k_base + k_loc);
                const uint4 uw_v = qwen::ld_global_evict_first_uint4(uw_row + k_base + k_loc);
                uint16_t ga[8], ua[8];
                std::memcpy(ga, &gw_v, 16);
                std::memcpy(ua, &uw_v, 16);
                const int32_t smem_off = (k_loc >> 7) * 136 + (k_loc & 127);
                #pragma unroll
                for (int m = 0; m < MaxM; ++m) {
                    if (m < tokens) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(s_x[m] + smem_off);
                        uint16_t xa[8];
                        std::memcpy(xa, &xv, 16);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float xval = qwen::bf16_to_f32(xa[j]);
                            g_acc[m] = fmaf(xval, qwen::bf16_to_f32(ga[j]), g_acc[m]);
                            u_acc[m] = fmaf(xval, qwen::bf16_to_f32(ua[j]), u_acc[m]);
                        }
                    }
                }
            }
            if ((k_base + kChunk) < hidden) __syncthreads();
        }
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < tokens) {
                const float g = moe_ptx::warp_sum(g_acc[m]);
                const float u = moe_ptx::warp_sum(u_acc[m]);
                if (lane == 0) {
                    s_red[0][warp][m] = g;
                    s_red[1][warp][m] = u;
                }
            }
        }
        __syncthreads();
        if (warp == 0 && lane < tokens) {
            const float g = s_red[0][0][lane] + s_red[0][1][lane] + s_red[0][2][lane] + s_red[0][3][lane];
            const float u = s_red[1][0][lane] + s_red[1][1][lane] + s_red[1][2][lane] + s_red[1][3][lane];
            mid_bf16[static_cast<int64_t>(lane) * inter + col] = qwen::f32_to_bf16(qwen::silu(g) * u);
        }
    }
    moe_ptx::pdl_trigger();
}

template <int MaxM, bool AddToOutput>
__global__ void __launch_bounds__(128) shared_expert_bf16_decode_down_splitk_kernel(
    const uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ down_bf16,
    const float* __restrict__ gate_scales,
    uint16_t* __restrict__ out_bf16,
    int32_t tokens,
    int32_t hidden,
    int32_t inter
) {
    moe_ptx::pdl_wait();
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= hidden) { moe_ptx::pdl_trigger(); return; }

    const uint16_t* dw_row = down_bf16 + static_cast<int64_t>(row) * inter;

    if constexpr (MaxM == 1) {
        __shared__ float s_red[4];
        float acc = 0.0f;
        for (int32_t k_loc = tid * 8; k_loc < inter; k_loc += 1024) {
            const uint4 mv = __ldg(reinterpret_cast<const uint4*>(mid_bf16 + k_loc));
            const uint4 dv = qwen::ld_global_evict_first_uint4(dw_row + k_loc);
            uint16_t ma[8], da[8];
            std::memcpy(ma, &mv, 16);
            std::memcpy(da, &dv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(qwen::bf16_to_f32(ma[j]), qwen::bf16_to_f32(da[j]), acc);
            }
        }
        acc = moe_ptx::warp_sum(acc);
        if (lane == 0) s_red[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            const float val = moe_ptx::warp_sum((lane < 4) ? s_red[lane] : 0.0f) * __ldg(gate_scales);
            if (lane == 0) {
                if constexpr (AddToOutput) {
                    out_bf16[row] = qwen::f32_to_bf16(qwen::bf16_to_f32(out_bf16[row]) + val);
                } else {
                    out_bf16[row] = qwen::f32_to_bf16(val);
                }
            }
        }
    } else {
        constexpr int32_t kChunk = 2048;
        constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
        __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];
        __shared__ float s_red[4][MaxM];

        float acc[MaxM];
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) acc[m] = 0.0f;

        for (int32_t k_base = 0; k_base < inter; k_base += kChunk) {
            const int32_t k_rem = min(kChunk, inter - k_base);
            for (int32_t m = 0; m < tokens; ++m) {
                shared_bf16_stage_x_chunk<128>(mid_bf16, s_x[m], m, k_base, k_rem, inter, tid);
            }
            __syncthreads();

            for (int32_t k_loc = tid * 8; k_loc < k_rem; k_loc += 1024) {
                const uint4 dv = qwen::ld_global_evict_first_uint4(dw_row + k_base + k_loc);
                uint16_t da[8];
                std::memcpy(da, &dv, 16);
                const int32_t smem_off = (k_loc >> 7) * 136 + (k_loc & 127);
                #pragma unroll
                for (int m = 0; m < MaxM; ++m) {
                    if (m < tokens) {
                        const uint4 mv = *reinterpret_cast<const uint4*>(s_x[m] + smem_off);
                        uint16_t ma[8];
                        std::memcpy(ma, &mv, 16);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[m] = fmaf(qwen::bf16_to_f32(ma[j]), qwen::bf16_to_f32(da[j]), acc[m]);
                        }
                    }
                }
            }
            if ((k_base + kChunk) < inter) __syncthreads();
        }
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < tokens) {
                const float s = moe_ptx::warp_sum(acc[m]);
                if (lane == 0) s_red[warp][m] = s;
            }
        }
        __syncthreads();
        if (warp == 0 && lane < tokens) {
            const float val = (s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]) * __ldg(gate_scales + lane);
            uint16_t* dst = out_bf16 + static_cast<int64_t>(lane) * hidden + row;
            if constexpr (AddToOutput) {
                *dst = qwen::f32_to_bf16(qwen::bf16_to_f32(*dst) + val);
            } else {
                *dst = qwen::f32_to_bf16(val);
            }
        }
    }
    moe_ptx::pdl_trigger();
}

// Fast unmodified-BF16 decode GEMV/small-batch GEMM (m <= 4, k % 8 == 0, 16-byte aligned).
// Warp-per-row (4 rows/CTA) for normal N >= 256; zero SMEM at MaxM==1, bank-conflict-free SMEM at MaxM==4.
template <int MaxM, bool OutIsFp32>
__global__ void __launch_bounds__(128) gemm_bf16_decode_warp_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    moe_ptx::pdl_wait();
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + warp;

    if constexpr (MaxM == 1) {
        if (row >= N) { moe_ptx::pdl_trigger(); return; }
        const uint16_t* w_row = w_bf16 + static_cast<int64_t>(row) * K;
        float acc = 0.0f;
        for (int32_t k_loc = lane * 8; k_loc < K; k_loc += 256) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_bf16 + k_loc));
            const uint4 wv = qwen::ld_global_evict_first_uint4(w_row + k_loc);
            uint16_t xa[8], wa[8];
            std::memcpy(xa, &xv, 16);
            std::memcpy(wa, &wv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(qwen::bf16_to_f32(xa[j]), qwen::bf16_to_f32(wa[j]), acc);
            }
        }
        acc = moe_ptx::warp_sum(acc);
        if (lane == 0) {
            if constexpr (OutIsFp32) {
                static_cast<float*>(output)[row] = acc;
            } else {
                static_cast<uint16_t*>(output)[row] = qwen::f32_to_bf16(acc);
            }
        }
    } else {
        constexpr int32_t kChunk = 2048;
        constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
        __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];
        const uint16_t* w_row = (row < N) ? (w_bf16 + static_cast<int64_t>(row) * K) : nullptr;
        float acc[MaxM];
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) acc[m] = 0.0f;

        for (int32_t k_base = 0; k_base < K; k_base += kChunk) {
            const int32_t k_rem = min(kChunk, K - k_base);
            for (int32_t m = 0; m < M; ++m) {
                shared_bf16_stage_x_chunk<128>(x_bf16, s_x[m], m, k_base, k_rem, K, tid);
            }
            __syncthreads();
            if (w_row != nullptr) {
                for (int32_t k_loc = lane * 8; k_loc < k_rem; k_loc += 256) {
                    const uint4 wv = qwen::ld_global_evict_first_uint4(w_row + k_base + k_loc);
                    uint16_t wa[8];
                    std::memcpy(wa, &wv, 16);
                    float wf[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) wf[j] = qwen::bf16_to_f32(wa[j]);
                    const int32_t smem_off = (k_loc >> 7) * 136 + (k_loc & 127);
                    #pragma unroll
                    for (int m = 0; m < MaxM; ++m) {
                        if (m < M) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(s_x[m] + smem_off);
                            uint16_t xa[8];
                            std::memcpy(xa, &xv, 16);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                acc[m] = fmaf(qwen::bf16_to_f32(xa[j]), wf[j], acc[m]);
                            }
                        }
                    }
                }
            }
            if ((k_base + kChunk) < K) __syncthreads();
        }
        if (w_row != nullptr) {
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) {
                    const float s = moe_ptx::warp_sum(acc[m]);
                    if (lane == 0) {
                        const int64_t idx = static_cast<int64_t>(m) * N + row;
                        if constexpr (OutIsFp32) {
                            static_cast<float*>(output)[idx] = s;
                        } else {
                            static_cast<uint16_t*>(output)[idx] = qwen::f32_to_bf16(s);
                        }
                    }
                }
            }
        }
    }
    moe_ptx::pdl_trigger();
}

// Split-K (1 row/CTA, 4 warps = 128 threads) for small-N BF16 decode projections (N < 256).
template <int MaxM, bool OutIsFp32>
__global__ void __launch_bounds__(128) gemm_bf16_decode_splitk_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    void* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    moe_ptx::pdl_wait();
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= N) { moe_ptx::pdl_trigger(); return; }
    const uint16_t* w_row = w_bf16 + static_cast<int64_t>(row) * K;

    if constexpr (MaxM == 1) {
        __shared__ float s_red[4];
        float acc = 0.0f;
        for (int32_t k_loc = tid * 8; k_loc < K; k_loc += 1024) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_bf16 + k_loc));
            const uint4 wv = qwen::ld_global_evict_first_uint4(w_row + k_loc);
            uint16_t xa[8], wa[8];
            std::memcpy(xa, &xv, 16);
            std::memcpy(wa, &wv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(qwen::bf16_to_f32(xa[j]), qwen::bf16_to_f32(wa[j]), acc);
            }
        }
        acc = moe_ptx::warp_sum(acc);
        if (lane == 0) s_red[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            const float s = moe_ptx::warp_sum((lane < 4) ? s_red[lane] : 0.0f);
            if (lane == 0) {
                if constexpr (OutIsFp32) {
                    static_cast<float*>(output)[row] = s;
                } else {
                    static_cast<uint16_t*>(output)[row] = qwen::f32_to_bf16(s);
                }
            }
        }
    } else {
        __shared__ float s_red[4][MaxM];
        float acc[MaxM];
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) acc[m] = 0.0f;
        for (int32_t k_loc = tid * 8; k_loc < K; k_loc += 1024) {
            const uint4 wv = qwen::ld_global_evict_first_uint4(w_row + k_loc);
            uint16_t wa[8];
            std::memcpy(wa, &wv, 16);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = qwen::bf16_to_f32(wa[j]);
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(m) * K + k_loc));
                    uint16_t xa[8];
                    std::memcpy(xa, &xv, 16);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[m] = fmaf(qwen::bf16_to_f32(xa[j]), wf[j], acc[m]);
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < M) {
                const float s = moe_ptx::warp_sum(acc[m]);
                if (lane == 0) s_red[warp][m] = s;
            }
        }
        __syncthreads();
        if (warp == 0 && lane < M) {
            const float s = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
            const int64_t idx = static_cast<int64_t>(lane) * N + row;
            if constexpr (OutIsFp32) {
                static_cast<float*>(output)[idx] = s;
            } else {
                static_cast<uint16_t*>(output)[idx] = qwen::f32_to_bf16(s);
            }
        }
    }
    moe_ptx::pdl_trigger();
}

__global__ void gemm_self_test_kernel(float* trace) {
    if (threadIdx.x != 0) return;
    uint16_t x[256];
    uint8_t w[256];
    float scales[4] = {0.25f, 0.5f, 1.0f, 2.0f};
    for (int i = 0; i < 256; ++i) {
        x[i] = qwen::f32_to_bf16((i % 13 - 6) * 0.0625f);
        w[i] = (i * 17 + 5) & 127;
        if ((w[i] & 0x7F) == 0x7F) w[i] ^= (i & 1) ? 0x80 : 0;
    }
    float y = 0.0f;
    for (int kb = 0; kb < 2; ++kb) {
        float partial = 0.0f;
        for (int j = 0; j < 128; ++j) {
            partial = fmaf(qwen::bf16_to_f32(x[kb * 128 + j]),
                moe_ptx::fp8_e4m3_to_f32_reg(w[kb * 128 + j]), partial);
        }
        y += partial * scales[kb];
    }
    trace[0] = y;
    trace[1] = moe_ptx::fp8_e4m3_to_f32_reg(0x3A);
}

} // namespace qwen::moe
