#include "qwen_ops.hpp"
#include "qwen_common.cuh"
#include "qwen_dense_fp8.cuh"
#include "qwen_dense_nvfp4.cuh"   // transitively pulls qwen_moe_nvfp4.cuh (e2m1/e4m3 helpers)
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdio>
#include <exception>
#include <mutex>
#include <type_traits>
#include "qwen_test_utils.cuh"
#include <vector>

QWEN_LAST_ERROR(ops)

namespace {

__global__ __launch_bounds__(256) void zero_centered_norm_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y,
    int rows, int width, int group_size, float eps) {
    qwen::qwen_pdl_wait();
    __shared__ float scratch[8];
    const int group = blockIdx.x;
    const int row = group / (width / group_size);
    const int col_group = group % (width / group_size);
    const int col0 = col_group * group_size;
    const uint16_t* x_ptr = x + static_cast<int64_t>(row) * width + col0;
    const uint16_t* w_ptr = w + col0;
    uint16_t* y_ptr = y + static_cast<int64_t>(row) * width + col0;

    if ((group_size & 7) == 0 && group_size <= 2048 &&
        (((reinterpret_cast<uintptr_t>(x_ptr) |
           reinterpret_cast<uintptr_t>(w_ptr) |
           reinterpret_cast<uintptr_t>(y_ptr)) & 15u) == 0u)) {
        const int n8 = group_size >> 3;
        const int tid = static_cast<int>(threadIdx.x);
        float sum = 0.0f;
        uint4 x_raw;
        float x_f[8];
        const bool has_elem = (tid < n8);
        if (has_elem) {
            x_raw = __ldg(reinterpret_cast<const uint4*>(x_ptr) + tid);
            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(x_raw, x_f);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                sum = qwen::f32_fma_rn(x_f[u], x_f[u], sum);
            }
        }
        sum = qwen::block_sum(sum, scratch);
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(sum, static_cast<float>(group_size)) + eps);
        if (has_elem) {
            const uint4 w_raw = __ldg(reinterpret_cast<const uint4*>(w_ptr) + tid);
            float w_f[8];
            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w_raw, w_f);
            uint16_t out_arr[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                out_arr[u] = qwen::f32_to_bf16((x_f[u] * rstd) * (1.0f + w_f[u]));
            }
            uint4 out_u4;
            std::memcpy(&out_u4, out_arr, 16);
            reinterpret_cast<uint4*>(y_ptr)[tid] = out_u4;
        }
        qwen::qwen_pdl_trigger();
        return;
    }

    float sum = 0.0f;
    for (int j = threadIdx.x; j < group_size; j += blockDim.x) {
        const float v = qwen::bf16_to_f32(x_ptr[j]);
        sum = qwen::f32_fma_rn(v, v, sum);
    }
    sum = qwen::block_sum(sum, scratch);
    const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(sum, static_cast<float>(group_size)) + eps);
    for (int j = threadIdx.x; j < group_size; j += blockDim.x) {
        const float value = qwen::bf16_to_f32(x_ptr[j]) * rstd;
        y_ptr[j] = qwen::f32_to_bf16(value * (1.0f + qwen::bf16_to_f32(w_ptr[j])));
    }
    qwen::qwen_pdl_trigger();
}

// 128-thread register-resident RMSNorm fast path (16 BF16 elements per thread via 2 x uint4)
// for group_size in [1024, 2048] multiple of 16; halves block_sum warps and CTA occupancy cost.
__global__ __launch_bounds__(128) void zero_centered_norm_reg_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y,
    int group_size,
    int width,
    float eps) {
    qwen::qwen_pdl_wait();
    __shared__ float scratch[4];
    const int groups_per_row = width / group_size;
    const int group = blockIdx.x;
    const int row = group / groups_per_row;
    const int col0 = (group - row * groups_per_row) * group_size;
    const int tid = static_cast<int>(threadIdx.x);
    const int n16 = group_size >> 4;
    const uint16_t* x_ptr = x + static_cast<int64_t>(row) * width + col0;
    const uint16_t* w_ptr = w + col0;
    uint16_t* y_ptr = y + static_cast<int64_t>(row) * width + col0;

    uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
    float sum = 0.0f;
    const bool active = (tid < n16);
    if (active) {
        const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
        r0 = __ldg(xv + tid * 2);
        r1 = __ldg(xv + tid * 2 + 1);
        float x_lo[8], x_hi[8];
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(r0, x_lo);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(r1, x_hi);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            sum = qwen::f32_fma_rn(x_lo[u], x_lo[u], sum);
            sum = qwen::f32_fma_rn(x_hi[u], x_hi[u], sum);
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    sum = qwen::warp_sum(sum);
    if (lane == 0) scratch[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = (lane < 4) ? scratch[lane] : 0.0f;
        sum = qwen::warp_sum(sum);
        if (lane == 0) scratch[0] = qwen::f32_rsqrt_rn(qwen::f32_div_rn(sum, static_cast<float>(group_size)) + eps);
    }
    __syncthreads();
    const float rstd = scratch[0];

    if (active) {
        const uint4* wv = reinterpret_cast<const uint4*>(w_ptr);
        const uint4 w0 = __ldg(wv + tid * 2);
        const uint4 w1 = __ldg(wv + tid * 2 + 1);
        float x_lo[8], x_hi[8], w_lo[8], w_hi[8];
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(r0, x_lo);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(r1, x_hi);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w0, w_lo);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w1, w_hi);
        uint16_t out0[8], out1[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            out0[u] = qwen::f32_to_bf16((x_lo[u] * rstd) * (1.0f + w_lo[u]));
            out1[u] = qwen::f32_to_bf16((x_hi[u] * rstd) * (1.0f + w_hi[u]));
        }
        uint4 u4_0, u4_1;
        std::memcpy(&u4_0, out0, 16);
        std::memcpy(&u4_1, out1, 16);
        uint4* yv = reinterpret_cast<uint4*>(y_ptr);
        yv[tid * 2] = u4_0;
        yv[tid * 2 + 1] = u4_1;
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void gated_norm_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y,
    int width, float eps) {
    qwen::qwen_pdl_wait();
    __shared__ float scratch[8];
    const int row = blockIdx.x;
    const uint16_t* x_ptr = x + static_cast<int64_t>(row) * width;
    const uint16_t* z_ptr = z + static_cast<int64_t>(row) * width;
    uint16_t* y_ptr = y + static_cast<int64_t>(row) * width;

    if ((width & 7) == 0 && width <= 2048 &&
        (((reinterpret_cast<uintptr_t>(x_ptr) |
           reinterpret_cast<uintptr_t>(z_ptr) |
           reinterpret_cast<uintptr_t>(w) |
           reinterpret_cast<uintptr_t>(y_ptr)) & 15u) == 0u)) {
        const int n8 = width >> 3;
        const int tid = static_cast<int>(threadIdx.x);
        float sum = 0.0f;
        float x_f[8];
        const bool has_elem = (tid < n8);
        if (has_elem) {
            const uint4 x_raw = __ldg(reinterpret_cast<const uint4*>(x_ptr) + tid);
            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(x_raw, x_f);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                sum = qwen::f32_fma_rn(x_f[u], x_f[u], sum);
            }
        }
        sum = qwen::block_sum(sum, scratch);
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(sum, static_cast<float>(width)) + eps);
        if (has_elem) {
            const uint4 w_raw = __ldg(reinterpret_cast<const uint4*>(w) + tid);
            const uint4 z_raw = __ldg(reinterpret_cast<const uint4*>(z_ptr) + tid);
            float w_f[8], z_f[8];
            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w_raw, w_f);
            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(z_raw, z_f);
            uint16_t out_arr[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint16_t normalized = qwen::f32_to_bf16(x_f[u] * rstd);
                const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normalized) * w_f[u]);
                out_arr[u] = qwen::f32_to_bf16(qwen::bf16_to_f32(weighted) * qwen::sigmoid(z_f[u]));
            }
            uint4 out_u4;
            std::memcpy(&out_u4, out_arr, 16);
            reinterpret_cast<uint4*>(y_ptr)[tid] = out_u4;
        }
        qwen::qwen_pdl_trigger();
        return;
    }

    float sum = 0.0f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float v = qwen::bf16_to_f32(x_ptr[j]);
        sum = qwen::f32_fma_rn(v, v, sum);
    }
    sum = qwen::block_sum(sum, scratch);
    const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(sum, static_cast<float>(width)) + eps);
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const uint16_t normalized = qwen::f32_to_bf16(qwen::bf16_to_f32(x_ptr[j]) * rstd);
        const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normalized) * qwen::bf16_to_f32(w[j]));
        y_ptr[j] = qwen::f32_to_bf16(qwen::bf16_to_f32(weighted) * qwen::sigmoid(qwen::bf16_to_f32(z_ptr[j])));
    }
    qwen::qwen_pdl_trigger();
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
#else
    return static_cast<uint32_t>(qwen::f32_to_bf16(lo)) |
           (static_cast<uint32_t>(qwen::f32_to_bf16(hi)) << 16);
#endif
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
#if defined(__CUDA_ARCH__)
    return qwen::fa4_rcpf(1.0f + __expf(-x));
#else
    return qwen::sigmoid(x);
#endif
}

__device__ __forceinline__ float fast_sigmoid_tanh_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
    return fmaf(0.5f, t, 0.5f);
#else
    return fast_sigmoid_f32(x);
#endif
}

inline bool ops_prefill_opt_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("DRAGHAENGINE_OPS_PREFILL_OPT");
        if (env == nullptr || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 &&
               std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 &&
               std::strcmp(env, "no") != 0 &&
               std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

inline bool ops_decode_opt_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("DRAGHAENGINE_OPS_DECODE_OPT");
        if (env == nullptr || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 &&
               std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 &&
               std::strcmp(env, "no") != 0 &&
               std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

__device__ __forceinline__ uint4 ld_u4_ef(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ qwen::U64x4 ld_global_l1ef_v4_u64(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    qwen::U64x4 out;
    asm volatile(
        "ld.global.L1::evict_first.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(out.a), "=l"(out.b), "=l"(out.c), "=l"(out.d)
        : "l"(ptr));
    return out;
#else
    return qwen::ld_global_v4_u64(ptr);
#endif
}

__device__ __forceinline__ void st_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__)
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory");
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

__device__ __forceinline__ float ld_f1_cg(const float* ptr) {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float2 ld_f2_cg(const float* ptr) {
#if defined(__CUDA_ARCH__)
    float2 v;
    asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float2*>(ptr);
#endif
}

__device__ __forceinline__ uint4 ld_u4_cg(const void* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile(
        "ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void u64x4_to_u4x2(const qwen::U64x4& v, uint4& lo, uint4& hi) {
    lo = make_uint4(
        static_cast<uint32_t>(v.a), static_cast<uint32_t>(v.a >> 32),
        static_cast<uint32_t>(v.b), static_cast<uint32_t>(v.b >> 32));
    hi = make_uint4(
        static_cast<uint32_t>(v.c), static_cast<uint32_t>(v.c >> 32),
        static_cast<uint32_t>(v.d), static_cast<uint32_t>(v.d >> 32));
}

__device__ __forceinline__ qwen::U64x4 u4x2_to_u64x4(uint4 lo, uint4 hi) {
    qwen::U64x4 v;
    v.a = static_cast<uint64_t>(lo.x) | (static_cast<uint64_t>(lo.y) << 32);
    v.b = static_cast<uint64_t>(lo.z) | (static_cast<uint64_t>(lo.w) << 32);
    v.c = static_cast<uint64_t>(hi.x) | (static_cast<uint64_t>(hi.y) << 32);
    v.d = static_cast<uint64_t>(hi.z) | (static_cast<uint64_t>(hi.w) << 32);
    return v;
}

__device__ __forceinline__ uint32_t hc_inject_pair(
    uint32_t hw, uint32_t bw, float inj, float& sum0, float& sum1) {
    const float v0 = qwen::f32_fma_rn(inj, __uint_as_float(bw << 16), __uint_as_float(hw << 16));
    const float v1 = qwen::f32_fma_rn(inj, __uint_as_float(bw & 0xFFFF0000u), __uint_as_float(hw & 0xFFFF0000u));
    const uint32_t ow = f32x2_to_bf16x2_u32(v0, v1);
    const float sf0 = __uint_as_float(ow << 16);
    const float sf1 = __uint_as_float(ow & 0xFFFF0000u);
    sum0 = qwen::f32_fma_rn(sf0, sf0, sum0);
    sum1 = qwen::f32_fma_rn(sf1, sf1, sum1);
    return ow;
}

__device__ __forceinline__ uint4 hc_inject_u4(
    uint4 hv, uint4 bv, float inj, float& sum0, float& sum1) {
    return make_uint4(
        hc_inject_pair(hv.x, bv.x, inj, sum0, sum1),
        hc_inject_pair(hv.y, bv.y, inj, sum0, sum1),
        hc_inject_pair(hv.z, bv.z, inj, sum0, sum1),
        hc_inject_pair(hv.w, bv.w, inj, sum0, sum1));
}

__device__ __forceinline__ uint32_t hc_norm_pair(uint32_t ow, uint32_t ww, float rstd) {
    const float s0 = (__uint_as_float(ow << 16) * rstd) * (1.0f + __uint_as_float(ww << 16));
    const float s1 = (__uint_as_float(ow & 0xFFFF0000u) * rstd) * (1.0f + __uint_as_float(ww & 0xFFFF0000u));
    return f32x2_to_bf16x2_u32(s0, s1);
}

__device__ __forceinline__ uint4 hc_norm_u4(uint4 ov, uint4 wv, float rstd) {
    return make_uint4(
        hc_norm_pair(ov.x, wv.x, rstd),
        hc_norm_pair(ov.y, wv.y, rstd),
        hc_norm_pair(ov.z, wv.z, rstd),
        hc_norm_pair(ov.w, wv.w, rstd));
}

__device__ __forceinline__ uint32_t hc_inject_pair_f2(
    uint32_t hw, uint32_t bw, float2 inj2, float2& sum2) {
    const float2 h2 = make_float2(__uint_as_float(hw << 16), __uint_as_float(hw & 0xFFFF0000u));
    const float2 b2 = make_float2(__uint_as_float(bw << 16), __uint_as_float(bw & 0xFFFF0000u));
    const float2 v2 = qwen::f32x2_fma(inj2, b2, h2);
    const uint32_t ow = f32x2_to_bf16x2_u32(v2.x, v2.y);
    const float2 s2 = make_float2(__uint_as_float(ow << 16), __uint_as_float(ow & 0xFFFF0000u));
    sum2 = qwen::f32x2_fma(s2, s2, sum2);
    return ow;
}

__device__ __forceinline__ uint4 hc_inject_u4_f2(
    uint4 hv, uint4 bv, float2 inj2, float2& sum2) {
    return make_uint4(
        hc_inject_pair_f2(hv.x, bv.x, inj2, sum2),
        hc_inject_pair_f2(hv.y, bv.y, inj2, sum2),
        hc_inject_pair_f2(hv.z, bv.z, inj2, sum2),
        hc_inject_pair_f2(hv.w, bv.w, inj2, sum2));
}

__device__ __forceinline__ uint32_t hc_norm_pair_f2(uint32_t ow, uint32_t ww, float2 rstd2) {
    const float2 o2 = make_float2(__uint_as_float(ow << 16), __uint_as_float(ow & 0xFFFF0000u));
    const float2 w2 = make_float2(__uint_as_float(ww << 16), __uint_as_float(ww & 0xFFFF0000u));
    const float2 ones = make_float2(1.0f, 1.0f);
    const float2 s2 = qwen::f32x2_mul(qwen::f32x2_mul(o2, rstd2), qwen::f32x2_add(ones, w2));
    return f32x2_to_bf16x2_u32(s2.x, s2.y);
}

__device__ __forceinline__ uint4 hc_norm_u4_f2(uint4 ov, uint4 wv, float2 rstd2) {
    return make_uint4(
        hc_norm_pair_f2(ov.x, wv.x, rstd2),
        hc_norm_pair_f2(ov.y, wv.y, rstd2),
        hc_norm_pair_f2(ov.z, wv.z, rstd2),
        hc_norm_pair_f2(ov.w, wv.w, rstd2));
}

// Optimized 4-stream prefill HC inject + norm (DRAGHAENGINE_OPS_PREFILL_OPT=1):
// - 1 CTA per (row, group) with PDL overlap (eliminates persistent-grid tail imbalance)
// - 2-stream batching (s=0,1 then s=2,3) halves __syncthreads() from 4 -> 2 per row and increases MLP
// - L1/L2 streaming cache hints: evict_first on dead block_out / h / h_out, L2-persist on norm,
//   write-back on h_normed so h_normed stays warm in L2 for downstream hc_mix
// - Dual-issue FP32x2 (FFMA2/FMUL2/FADD2) on SM100+/SM120 with bit-exact parity
__global__ __launch_bounds__(128, 6) void hc_inject_norm_prefill_opt_kernel(
    const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ block_out,
    const float* __restrict__ inject,
    const uint16_t* __restrict__ norm,
    uint16_t* __restrict__ h_out,
    uint16_t* __restrict__ h_normed,
    int width,
    int group_size,
    float eps) {
    static_assert(sizeof(qwen::U64x4) == 32, "U64x4 must be 32 bytes");
    __shared__ float scratch[2][2][4];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groups = width / group_size;
    const int n16 = group_size >> 4;
    const bool active = (tid < n16);
    const float gs_f = static_cast<float>(group_size);
    const int rg = static_cast<int>(blockIdx.x);
    const int row = (groups == 1) ? rg : (rg / groups);
    const int group = (groups == 1) ? 0 : (rg - row * groups);
    const int col0 = group * group_size;
    const int64_t row_width = static_cast<int64_t>(row) * width + col0;
    const int64_t row_stream_base = static_cast<int64_t>(row) * 4;
    const int64_t h_base = row_stream_base * width + col0 + tid * 16;
    const int64_t w64 = static_cast<int64_t>(width);
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    qwen::qwen_pdl_wait();

    uint4 bv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 hv0_0 = make_uint4(0u, 0u, 0u, 0u), hv0_1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 hv1_0 = make_uint4(0u, 0u, 0u, 0u), hv1_1 = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        const uint4* b4 = reinterpret_cast<const uint4*>(block_out + row_width + tid * 16);
        bv0 = ld_u4_ef(b4, pol);
        bv1 = ld_u4_ef(b4 + 1, pol);
        u64x4_to_u4x2(ld_global_l1ef_v4_u64(h + h_base), hv0_0, hv0_1);
        u64x4_to_u4x2(ld_global_l1ef_v4_u64(h + h_base + w64), hv1_0, hv1_1);
    }

    // Batch 0: streams 0 and 1
    {
        const float inj0 = inject ? __ldg(inject + row_stream_base + 0) : 1.0f;
        const float inj1 = inject ? __ldg(inject + row_stream_base + 1) : 1.0f;
        const float2 inj0_2 = make_float2(inj0, inj0);
        const float2 inj1_2 = make_float2(inj1, inj1);
        float2 sum0 = make_float2(0.0f, 0.0f);
        float2 sum1 = make_float2(0.0f, 0.0f);
        uint4 o0_0 = make_uint4(0u, 0u, 0u, 0u), o0_1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 o1_0 = make_uint4(0u, 0u, 0u, 0u), o1_1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nw0_0 = make_uint4(0u, 0u, 0u, 0u), nw0_1 = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            o0_0 = hc_inject_u4_f2(hv0_0, bv0, inj0_2, sum0);
            o0_1 = hc_inject_u4_f2(hv0_1, bv1, inj0_2, sum0);
            uint4* ho0 = reinterpret_cast<uint4*>(h_out + h_base);
            st_u4_cs(ho0, o0_0);
            st_u4_cs(ho0 + 1, o0_1);

            o1_0 = hc_inject_u4_f2(hv1_0, bv0, inj1_2, sum1);
            o1_1 = hc_inject_u4_f2(hv1_1, bv1, inj1_2, sum1);
            uint4* ho1 = reinterpret_cast<uint4*>(h_out + h_base + w64);
            st_u4_cs(ho1, o1_0);
            st_u4_cs(ho1 + 1, o1_1);

            u64x4_to_u4x2(qwen::ld_global_l2persist_v4_u64(norm + col0 + tid * 16), nw0_0, nw0_1);
        }
        const float ws0 = qwen::warp_sum(sum0.x + sum0.y);
        const float ws1 = qwen::warp_sum(sum1.x + sum1.y);
        if (lane == 0) {
            scratch[0][0][warp] = ws0;
            scratch[0][1][warp] = ws1;
        }
        __syncthreads();
        const float ts0 = (scratch[0][0][0] + scratch[0][0][2]) + (scratch[0][0][1] + scratch[0][0][3]);
        const float ts1 = (scratch[0][1][0] + scratch[0][1][2]) + (scratch[0][1][1] + scratch[0][1][3]);
        const float rstd0 = qwen::f32_rsqrt_rn(qwen::f32_div_rn(ts0, gs_f) + eps);
        const float rstd1 = qwen::f32_rsqrt_rn(qwen::f32_div_rn(ts1, gs_f) + eps);
        const float2 rstd0_2 = make_float2(rstd0, rstd0);
        const float2 rstd1_2 = make_float2(rstd1, rstd1);
        if (active) {
            const uint4 nv0_0 = hc_norm_u4_f2(o0_0, nw0_0, rstd0_2);
            const uint4 nv0_1 = hc_norm_u4_f2(o0_1, nw0_1, rstd0_2);
            qwen::st_global_v4_u64(h_normed + h_base, u4x2_to_u64x4(nv0_0, nv0_1));

            uint4 nw1_0, nw1_1;
            u64x4_to_u4x2(qwen::ld_global_l2persist_v4_u64(norm + w64 + col0 + tid * 16), nw1_0, nw1_1);
            const uint4 nv1_0 = hc_norm_u4_f2(o1_0, nw1_0, rstd1_2);
            const uint4 nv1_1 = hc_norm_u4_f2(o1_1, nw1_1, rstd1_2);
            qwen::st_global_v4_u64(h_normed + h_base + w64, u4x2_to_u64x4(nv1_0, nv1_1));
        }
    }

    // Batch 1: streams 2 and 3
    {
        if (active) {
            u64x4_to_u4x2(ld_global_l1ef_v4_u64(h + h_base + 2 * w64), hv0_0, hv0_1);
            u64x4_to_u4x2(ld_global_l1ef_v4_u64(h + h_base + 3 * w64), hv1_0, hv1_1);
        }
        const float inj2 = inject ? __ldg(inject + row_stream_base + 2) : 1.0f;
        const float inj3 = inject ? __ldg(inject + row_stream_base + 3) : 1.0f;
        const float2 inj2_2 = make_float2(inj2, inj2);
        const float2 inj3_2 = make_float2(inj3, inj3);
        float2 sum2 = make_float2(0.0f, 0.0f);
        float2 sum3 = make_float2(0.0f, 0.0f);
        uint4 o2_0 = make_uint4(0u, 0u, 0u, 0u), o2_1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 o3_0 = make_uint4(0u, 0u, 0u, 0u), o3_1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nw2_0 = make_uint4(0u, 0u, 0u, 0u), nw2_1 = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            o2_0 = hc_inject_u4_f2(hv0_0, bv0, inj2_2, sum2);
            o2_1 = hc_inject_u4_f2(hv0_1, bv1, inj2_2, sum2);
            uint4* ho2 = reinterpret_cast<uint4*>(h_out + h_base + 2 * w64);
            st_u4_cs(ho2, o2_0);
            st_u4_cs(ho2 + 1, o2_1);

            o3_0 = hc_inject_u4_f2(hv1_0, bv0, inj3_2, sum3);
            o3_1 = hc_inject_u4_f2(hv1_1, bv1, inj3_2, sum3);
            uint4* ho3 = reinterpret_cast<uint4*>(h_out + h_base + 3 * w64);
            st_u4_cs(ho3, o3_0);
            st_u4_cs(ho3 + 1, o3_1);

            u64x4_to_u4x2(qwen::ld_global_l2persist_v4_u64(norm + 2 * w64 + col0 + tid * 16), nw2_0, nw2_1);
        }
        const float ws2 = qwen::warp_sum(sum2.x + sum2.y);
        const float ws3 = qwen::warp_sum(sum3.x + sum3.y);
        if (lane == 0) {
            scratch[1][0][warp] = ws2;
            scratch[1][1][warp] = ws3;
        }
        __syncthreads();
        const float ts2 = (scratch[1][0][0] + scratch[1][0][2]) + (scratch[1][0][1] + scratch[1][0][3]);
        const float ts3 = (scratch[1][1][0] + scratch[1][1][2]) + (scratch[1][1][1] + scratch[1][1][3]);
        const float rstd2 = qwen::f32_rsqrt_rn(qwen::f32_div_rn(ts2, gs_f) + eps);
        const float rstd3 = qwen::f32_rsqrt_rn(qwen::f32_div_rn(ts3, gs_f) + eps);
        const float2 rstd2_2 = make_float2(rstd2, rstd2);
        const float2 rstd3_2 = make_float2(rstd3, rstd3);
        if (active) {
            const uint4 nv2_0 = hc_norm_u4_f2(o2_0, nw2_0, rstd2_2);
            const uint4 nv2_1 = hc_norm_u4_f2(o2_1, nw2_1, rstd2_2);
            qwen::st_global_v4_u64(h_normed + h_base + 2 * w64, u4x2_to_u64x4(nv2_0, nv2_1));

            uint4 nw3_0, nw3_1;
            u64x4_to_u4x2(qwen::ld_global_l2persist_v4_u64(norm + 3 * w64 + col0 + tid * 16), nw3_0, nw3_1);
            const uint4 nv3_0 = hc_norm_u4_f2(o3_0, nw3_0, rstd3_2);
            const uint4 nv3_1 = hc_norm_u4_f2(o3_1, nw3_1, rstd3_2);
            qwen::st_global_v4_u64(h_normed + h_base + 3 * w64, u4x2_to_u64x4(nv3_0, nv3_1));
        }
    }
    qwen::qwen_pdl_trigger();
}

// Grid-stride register-resident prefill HC inject + norm across all streams per (row, group).
// Loads block_out ONCE into registers and reuses across all HC streams (4x less block_out traffic),
// uses 256-bit v4.u64 (kVec16) or contiguous uint4 (tid / tid + n16) loads/stores,
// hardware cvt.rn.bf16x2.f32 packing, and single-barrier ping-pong SMEM warp reduction.
template <bool kVec16>
__global__ __launch_bounds__(128) void hc_inject_norm_reg_prefill_kernel(
    const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ block_out,
    const float* __restrict__ inject,
    const uint16_t* __restrict__ norm,
    uint16_t* __restrict__ h_out,
    uint16_t* __restrict__ h_normed,
    int rows,
    int streams,
    int width,
    int group_size,
    float eps) {
    static_assert(sizeof(qwen::U64x4) == 32, "U64x4 must be 32 bytes");
    __shared__ float scratch[2][4];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groups = width / group_size;
    const int n16 = group_size >> 4;
    const bool active = (tid < n16);
    const float gs_f = static_cast<float>(group_size);
    const int total_rg = rows * groups;
    int buf = 0;

    for (int rg = static_cast<int>(blockIdx.x); rg < total_rg; rg += static_cast<int>(gridDim.x)) {
        const int row = (groups == 1) ? rg : (rg / groups);
        const int group = (groups == 1) ? 0 : (rg - row * groups);
        const int col0 = group * group_size;
        const int64_t row_width = static_cast<int64_t>(row) * width + col0;

        uint4 bv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            if constexpr (kVec16) {
                u64x4_to_u4x2(qwen::ld_global_v4_u64(block_out + row_width + tid * 16), bv0, bv1);
            } else {
                const uint4* b4 = reinterpret_cast<const uint4*>(block_out + row_width);
                bv0 = __ldg(b4 + tid);
                bv1 = __ldg(b4 + tid + n16);
            }
        }

        const int64_t row_stream_base = static_cast<int64_t>(row) * streams;
        for (int s = 0; s < streams; ++s) {
            const int64_t h0 = (row_stream_base + s) * width + col0;
            const float inj = inject ? __ldg(inject + row_stream_base + s) : 1.0f;

            float sum0 = 0.0f, sum1 = 0.0f;
            uint4 o_u0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 o_u1 = make_uint4(0u, 0u, 0u, 0u);
            if (active) {
                uint4 hv0, hv1;
                if constexpr (kVec16) {
                    u64x4_to_u4x2(qwen::ld_global_v4_u64(h + h0 + tid * 16), hv0, hv1);
                } else {
                    const uint4* h4 = reinterpret_cast<const uint4*>(h + h0);
                    hv0 = h4[tid];
                    hv1 = h4[tid + n16];
                }
                o_u0 = hc_inject_u4(hv0, bv0, inj, sum0, sum1);
                o_u1 = hc_inject_u4(hv1, bv1, inj, sum0, sum1);
                if constexpr (kVec16) {
                    qwen::st_global_v4_u64(h_out + h0 + tid * 16, u4x2_to_u64x4(o_u0, o_u1));
                } else {
                    uint4* ho4 = reinterpret_cast<uint4*>(h_out + h0);
                    ho4[tid] = o_u0;
                    ho4[tid + n16] = o_u1;
                }
            }

            const float wsum = qwen::warp_sum(sum0 + sum1);
            if (lane == 0) scratch[buf][warp] = wsum;
            __syncthreads();
            const float total_sum =
                (scratch[buf][0] + scratch[buf][2]) + (scratch[buf][1] + scratch[buf][3]);
            const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(total_sum, gs_f) + eps);
            buf ^= 1;

            if (active) {
                uint4 nw0, nw1;
                const int64_t norm_off = static_cast<int64_t>(s) * width + col0;
                if constexpr (kVec16) {
                    u64x4_to_u4x2(qwen::ld_global_v4_u64(norm + norm_off + tid * 16), nw0, nw1);
                } else {
                    const uint4* nw4 = reinterpret_cast<const uint4*>(norm + norm_off);
                    nw0 = __ldg(nw4 + tid);
                    nw1 = __ldg(nw4 + tid + n16);
                }
                const uint4 nv0 = hc_norm_u4(o_u0, nw0, rstd);
                const uint4 nv1 = hc_norm_u4(o_u1, nw1, rstd);
                if constexpr (kVec16) {
                    qwen::st_global_v4_u64(h_normed + h0 + tid * 16, u4x2_to_u64x4(nv0, nv1));
                } else {
                    uint4* hn4 = reinterpret_cast<uint4*>(h_normed + h0);
                    hn4[tid] = nv0;
                    hn4[tid + n16] = nv1;
                }
            }
        }
    }
}

// Fast 0-SMEM-staging register-resident HC inject + norm for group_size <= 2048.
// 128 threads, 16 elems/thread via 128-bit uint4 loads/stores (16B alignment).
__global__ __launch_bounds__(128) void hc_inject_norm_reg_kernel(
    const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ block_out,
    const float* __restrict__ inject,
    const uint16_t* __restrict__ norm,
    uint16_t* __restrict__ h_out,
    uint16_t* __restrict__ h_normed,
    int streams, int width, int group_size, float eps) {
    qwen::qwen_pdl_wait();
    __shared__ float scratch[8];

    const int groups = width / group_size;
    const int row = blockIdx.x / (streams * groups);
    const int rem = blockIdx.x % (streams * groups);
    const int stream_idx = rem / groups;
    const int group = rem % groups;
    const int col0 = group * group_size;
    const int64_t row_width = static_cast<int64_t>(row) * width;
    const int64_t h0 = static_cast<int64_t>(row * streams + stream_idx) * width;
    const float inj = inject ? inject[row * streams + stream_idx] : 1.0f;
    const int tid = static_cast<int>(threadIdx.x);

    const uint4* h4 = reinterpret_cast<const uint4*>(h + h0 + col0);
    const uint4* b4 = reinterpret_cast<const uint4*>(block_out + row_width + col0);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm + static_cast<int64_t>(stream_idx) * width + col0);
    uint4* ho4 = reinterpret_cast<uint4*>(h_out + h0 + col0);
    uint4* hn4 = reinterpret_cast<uint4*>(h_normed + h0 + col0);

    const int n16 = group_size >> 4;
    float sum = 0.0f;
    uint4 o_u0 = make_uint4(0u, 0u, 0u, 0u), o_u1 = make_uint4(0u, 0u, 0u, 0u);
    const bool has_elem = (tid < n16);
    if (has_elem) {
        const uint4 hv0 = h4[tid * 2];
        const uint4 hv1 = h4[tid * 2 + 1];
        const uint4 bv0 = __ldg(b4 + tid * 2);
        const uint4 bv1 = __ldg(b4 + tid * 2 + 1);
        float h_lo[8], h_hi[8], b_lo[8], b_hi[8];
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(hv0, h_lo);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(hv1, h_hi);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(bv0, b_lo);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(bv1, b_hi);
        uint16_t o_lo[8], o_hi[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float v0 = qwen::f32_fma_rn(inj, b_lo[u], h_lo[u]);
            const uint16_t q0 = qwen::f32_to_bf16(v0);
            o_lo[u] = q0;
            const float sf0 = qwen::bf16_to_f32(q0);
            sum = qwen::f32_fma_rn(sf0, sf0, sum);

            const float v1 = qwen::f32_fma_rn(inj, b_hi[u], h_hi[u]);
            const uint16_t q1 = qwen::f32_to_bf16(v1);
            o_hi[u] = q1;
            const float sf1 = qwen::bf16_to_f32(q1);
            sum = qwen::f32_fma_rn(sf1, sf1, sum);
        }
        std::memcpy(&o_u0, o_lo, 16);
        std::memcpy(&o_u1, o_hi, 16);
        ho4[tid * 2] = o_u0;
        ho4[tid * 2 + 1] = o_u1;
    }
    sum = qwen::block_sum(sum, scratch);
    const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(sum, static_cast<float>(group_size)) + eps);

    if (has_elem) {
        const uint4 nw0 = __ldg(nw4 + tid * 2);
        const uint4 nw1 = __ldg(nw4 + tid * 2 + 1);
        float o_lo[8], o_hi[8], w_lo[8], w_hi[8];
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(o_u0, o_lo);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(o_u1, o_hi);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(nw0, w_lo);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(nw1, w_hi);
        uint16_t out0[8], out1[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            out0[u] = qwen::f32_to_bf16((o_lo[u] * rstd) * (1.0f + w_lo[u]));
            out1[u] = qwen::f32_to_bf16((o_hi[u] * rstd) * (1.0f + w_hi[u]));
        }
        uint4 nv0, nv1;
        std::memcpy(&nv0, out0, 16);
        std::memcpy(&nv1, out1, 16);
        hn4[tid * 2] = nv0;
        hn4[tid * 2 + 1] = nv1;
    }
    qwen::qwen_pdl_trigger();
}

// Single-pass 32 KiB SMEM staging + 256-bit/Hopper loads + IEEE _rn + PDL.
__global__ __launch_bounds__(256) void hc_inject_norm_kernel(
    const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ block_out,
    const float* __restrict__ inject,
    const uint16_t* __restrict__ norm,
    uint16_t* __restrict__ h_out,
    uint16_t* __restrict__ h_normed,
    int streams, int width, int group_size, float eps) {
    qwen::qwen_pdl_wait();
    constexpr int kMaxSmemBf16 = 16384; // 16384 * 2 B = 32 KiB
    __shared__ uint16_t s_ho[kMaxSmemBf16];
    __shared__ float scratch[8];

    const int groups = width / group_size;
    const int row = blockIdx.x / (streams * groups);
    const int rem = blockIdx.x % (streams * groups);
    const int stream_idx = rem / groups;
    const int group = rem % groups;
    const int col0 = group * group_size;
    const int64_t row_width = static_cast<int64_t>(row) * width;
    const int64_t h0 = static_cast<int64_t>(row * streams + stream_idx) * width;
    const float inj = inject ? inject[row * streams + stream_idx] : 1.0f;
    const int tid = static_cast<int>(threadIdx.x);

    if (group_size <= kMaxSmemBf16) {
        const uint16_t* h_ptr = h + h0 + col0;
        const uint16_t* bo_ptr = block_out + row_width + col0;
        const uint16_t* nw_ptr = norm + static_cast<int64_t>(stream_idx) * width + col0;
        uint16_t* ho_ptr = h_out + h0 + col0;
        uint16_t* hn_ptr = h_normed + h0 + col0;

        const bool vec16 = ((group_size & 15) == 0) &&
            (((reinterpret_cast<uintptr_t>(h_ptr) |
               reinterpret_cast<uintptr_t>(bo_ptr) |
               reinterpret_cast<uintptr_t>(nw_ptr) |
               reinterpret_cast<uintptr_t>(ho_ptr) |
               reinterpret_cast<uintptr_t>(hn_ptr)) & 15u) == 0u);

        float sum = 0.0f;
        if (vec16) {
            const int n8 = group_size >> 3;
            const uint4* h4 = reinterpret_cast<const uint4*>(h_ptr);
            const uint4* b4 = reinterpret_cast<const uint4*>(bo_ptr);
            uint4* ho4 = reinterpret_cast<uint4*>(ho_ptr);
            for (int c8 = tid; c8 < n8; c8 += 256) {
                float h_f[8], b_f[8];
                qwen::dense_fp8::unpack_u4_bf16_to_f32x8(h4[c8], h_f);
                qwen::dense_fp8::unpack_u4_bf16_to_f32x8(__ldg(b4 + c8), b_f);
                uint16_t o_arr[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float v = qwen::f32_fma_rn(inj, b_f[u], h_f[u]);
                    const uint16_t qv = qwen::f32_to_bf16(v);
                    o_arr[u] = qv;
                    s_ho[c8 * 8 + u] = qv;
                    const float sf = qwen::bf16_to_f32(qv);
                    sum = qwen::f32_fma_rn(sf, sf, sum);
                }
                uint4 ov;
                std::memcpy(&ov, o_arr, 16);
                ho4[c8] = ov;
            }
        } else {
            for (int j = tid; j < group_size; j += 256) {
                const float v = qwen::f32_fma_rn(inj, qwen::bf16_to_f32(bo_ptr[j]), qwen::bf16_to_f32(h_ptr[j]));
                const uint16_t qv = qwen::f32_to_bf16(v);
                ho_ptr[j] = qv;
                s_ho[j] = qv;
                const float sf = qwen::bf16_to_f32(qv);
                sum = qwen::f32_fma_rn(sf, sf, sum);
            }
        }
        sum = qwen::block_sum(sum, scratch);
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(sum, static_cast<float>(group_size)) + eps);

        if (vec16) {
            const int n8 = group_size >> 3;
            const uint4* nw4 = reinterpret_cast<const uint4*>(nw_ptr);
            uint4* hn4 = reinterpret_cast<uint4*>(hn_ptr);
            for (int c8 = tid; c8 < n8; c8 += 256) {
                float w_f[8];
                qwen::dense_fp8::unpack_u4_bf16_to_f32x8(__ldg(nw4 + c8), w_f);
                uint16_t out_arr[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float v = qwen::bf16_to_f32(s_ho[c8 * 8 + u]) * rstd;
                    out_arr[u] = qwen::f32_to_bf16(v * (1.0f + w_f[u]));
                }
                uint4 nv;
                std::memcpy(&nv, out_arr, 16);
                hn4[c8] = nv;
            }
        } else {
            for (int j = tid; j < group_size; j += 256) {
                const float v = qwen::bf16_to_f32(s_ho[j]) * rstd;
                hn_ptr[j] = qwen::f32_to_bf16(v * (1.0f + qwen::bf16_to_f32(nw_ptr[j])));
            }
        }
    } else {
        float sum = 0.0f;
        for (int j = tid; j < group_size; j += 256) {
            const int col = col0 + j;
            const float v = qwen::f32_fma_rn(
                inj, qwen::bf16_to_f32(block_out[row_width + col]), qwen::bf16_to_f32(h[h0 + col]));
            const uint16_t qv = qwen::f32_to_bf16(v);
            h_out[h0 + col] = qv;
            const float sf = qwen::bf16_to_f32(qv);
            sum = qwen::f32_fma_rn(sf, sf, sum);
        }
        sum = qwen::block_sum(sum, scratch);
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(sum, static_cast<float>(group_size)) + eps);
        for (int j = tid; j < group_size; j += 256) {
            const int col = col0 + j;
            const int64_t hi = h0 + col;
            const float v = qwen::bf16_to_f32(h_out[hi]) * rstd;
            h_normed[hi] = qwen::f32_to_bf16(v * (1.0f + qwen::bf16_to_f32(norm[static_cast<int64_t>(stream_idx) * width + col])));
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ void ple_conv_kernel(
    const uint16_t* input, const uint16_t* gv_out, const uint16_t* weights, float* state,
    uint16_t* out, const int32_t* cu_seqlens, const int32_t* state_indices, int sequences,
    int tokens, int channels, int kernel_size, int dilation, bool add_to_out) {
    const int global_channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_channel >= sequences * channels) return;
    const int sequence = global_channel / channels;
    const int channel = global_channel % channels;
    const int count = (kernel_size - 1) * dilation;
    const int slot = state_indices ? state_indices[sequence] : sequence;
    float* history = state + static_cast<int64_t>(slot) * count * channels + channel;
    const int start = cu_seqlens[sequence];
    const int end = cu_seqlens[sequence + 1];

    float w_reg[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        w_reg[k] = (k < kernel_size) ? qwen::bf16_to_f32(__ldg(weights + channel * kernel_size + k)) : 0.0f;
    }

    if (count > 0 && count <= 32 && (end - start) > 1) {
        float h_ring[32];
        for (int j = 0; j < count; ++j) h_ring[j] = history[j * channels];
        int head = 0;
        for (int t = start; t < end; ++t) {
            const int64_t idx = static_cast<int64_t>(t) * channels + channel;
            const float input_value = qwen::bf16_to_f32(__ldg(input + idx));
            float acc = input_value * w_reg[kernel_size - 1];
            for (int k = 1; k < kernel_size; ++k) {
                const int history_position = count - k * dilation;
                if (history_position >= 0) {
                    int r = head + history_position;
                    if (r >= count) r -= count;
                    acc = fmaf(h_ring[r], w_reg[kernel_size - 1 - k], acc);
                }
            }
            h_ring[head] = input_value;
            ++head;
            if (head == count) head = 0;
            const float base_gv = qwen::bf16_to_f32(__ldg((gv_out ? gv_out : input) + idx));
            const uint16_t ple_val = qwen::f32_to_bf16(base_gv + qwen::silu(acc));
            if (add_to_out) {
                out[idx] = qwen::f32_to_bf16(qwen::bf16_to_f32(out[idx]) + qwen::bf16_to_f32(ple_val));
            } else {
                out[idx] = ple_val;
            }
        }
        for (int j = 0; j < count; ++j) {
            int r = head + j;
            if (r >= count) r -= count;
            history[j * channels] = h_ring[r];
        }
        return;
    }

    for (int t = start; t < end; ++t) {
        const int64_t idx = static_cast<int64_t>(t) * channels + channel;
        const float input_value = qwen::bf16_to_f32(input[idx]);
        // Evaluate all taps BEFORE shifting history[0] out.
        // PyTorch Conv1d [channels, 1, kernel_size] multiplies newest input by tap (kernel_size - 1)
        // and t - k*dilation by tap (kernel_size - 1 - k).
        float acc = input_value * w_reg[kernel_size - 1];
        for (int k = 1; k < kernel_size; ++k) {
            const int history_position = count - k * dilation;
            const float v = history_position >= 0 ? history[history_position * channels] : 0.0f;
            acc = fmaf(v, w_reg[kernel_size - 1 - k], acc);
        }
        for (int j = 0; j < count - 1; ++j) history[j * channels] = history[(j + 1) * channels];
        history[(count - 1) * channels] = input_value;
        const float base_gv = qwen::bf16_to_f32((gv_out ? gv_out : input)[idx]);
        const uint16_t ple_val = qwen::f32_to_bf16(base_gv + qwen::silu(acc));
        if (add_to_out) {
            out[idx] = qwen::f32_to_bf16(qwen::bf16_to_f32(out[idx]) + qwen::bf16_to_f32(ple_val));
        } else {
            out[idx] = ple_val;
        }
    }
}

// T-parallel dilated Conv1D + SiLU output kernel (read-only on `state`; paired with state_update).
// Block (64, 4): 64 coalesced channels x 4 tokens, grid-stride over T for prefill.
__global__ void __launch_bounds__(256) ple_conv_output_parallel_kernel(
    const uint16_t* __restrict__ input,
    const uint16_t* __restrict__ gv_out,
    const uint16_t* __restrict__ weights,
    const float* __restrict__ state,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    int32_t sequences,
    int32_t total_tokens,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation,
    bool add_to_out) {
    const int32_t ch = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
    if (ch >= channels) return;

    const int32_t count = (kernel_size - 1) * dilation;
    float w_reg[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        w_reg[k] = (k < kernel_size) ? qwen::bf16_to_f32(__ldg(weights + ch * kernel_size + k)) : 0.0f;
    }

    int32_t seq_hint = 0;
    const int32_t t_stride = static_cast<int32_t>(gridDim.y) * 4;
    for (int32_t t = static_cast<int32_t>(blockIdx.y) * 4 + static_cast<int32_t>(threadIdx.y);
         t < total_tokens;
         t += t_stride) {
        while (seq_hint + 1 < sequences && cu_seqlens[seq_hint + 1] <= t) {
            ++seq_hint;
        }
        const int32_t start = cu_seqlens[seq_hint];
        const int32_t t_loc = t - start;
        const int32_t slot = state_indices ? state_indices[seq_hint] : seq_hint;
        const float* history = state + static_cast<int64_t>(slot) * count * channels + ch;

        const int64_t idx = static_cast<int64_t>(t) * channels + ch;
        const float input_value = qwen::bf16_to_f32(__ldg(input + idx));
        float acc = input_value * w_reg[kernel_size - 1];
        for (int32_t k = 1; k < kernel_size; ++k) {
            const int32_t hist_pos = t_loc - k * dilation;
            float v = 0.0f;
            if (hist_pos >= 0) {
                v = qwen::bf16_to_f32(__ldg(input + static_cast<int64_t>(start + hist_pos) * channels + ch));
            } else {
                const int32_t state_pos = count + hist_pos;
                if (state_pos >= 0) {
                    v = __ldg(history + static_cast<int64_t>(state_pos) * channels);
                }
            }
            acc = fmaf(v, w_reg[kernel_size - 1 - k], acc);
        }
        const float base_gv = qwen::bf16_to_f32(__ldg((gv_out ? gv_out : input) + idx));
        const uint16_t ple_val = qwen::f32_to_bf16(base_gv + qwen::silu(acc));
        if (add_to_out) {
            out[idx] = qwen::f32_to_bf16(qwen::bf16_to_f32(out[idx]) + qwen::bf16_to_f32(ple_val));
        } else {
            out[idx] = ple_val;
        }
    }
}

__global__ void __launch_bounds__(256) ple_conv_state_update_kernel(
    const uint16_t* __restrict__ input,
    float* __restrict__ state,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    int32_t sequences,
    int32_t channels,
    int32_t count) {
    const int32_t global_ch = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (global_ch >= sequences * channels) return;
    const int32_t seq = global_ch / channels;
    const int32_t ch = global_ch - seq * channels;
    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int32_t start = cu_seqlens[seq];
    const int32_t end = cu_seqlens[seq + 1];
    const int32_t seq_tokens = end - start;
    if (seq_tokens <= 0 || count <= 0) return;

    float* history = state + static_cast<int64_t>(slot) * count * channels + ch;
    if (seq_tokens >= count) {
        const int32_t base_t = end - count;
        for (int32_t j = 0; j < count; ++j) {
            history[static_cast<int64_t>(j) * channels] =
                qwen::bf16_to_f32(__ldg(input + static_cast<int64_t>(base_t + j) * channels + ch));
        }
    } else {
        for (int32_t j = 0; j < count; ++j) {
            const int32_t src_loc = seq_tokens - count + j;
            history[static_cast<int64_t>(j) * channels] = (src_loc >= 0)
                ? qwen::bf16_to_f32(__ldg(input + static_cast<int64_t>(start + src_loc) * channels + ch))
                : history[static_cast<int64_t>(count + src_loc) * channels];
        }
    }
}

__global__ void ple_gate_kernel(
    const uint16_t* k, const uint16_t* q, const uint16_t* v,
    const uint16_t* w, uint16_t* gv, uint16_t* normed,
    int streams, int width, int group_size, float eps) {
    __shared__ float scratch[32];
    const int groups = width / group_size;
    const int row = blockIdx.x / (streams * groups);
    const int rem = blockIdx.x % (streams * groups);
    const int stream = rem / groups;
    const int group = rem % groups;
    const int col0 = group * group_size;
    const int base = (row * streams + stream) * width;
    float dot = 0.0f;
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        dot = fmaf(qwen::bf16_to_f32(k[base + j]), qwen::bf16_to_f32(q[base + j]), dot);
    dot = qwen::block_sum(dot, scratch);
    const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(dot / sqrtf(static_cast<float>(width))), 1e-6f)), dot);
    const float gate = qwen::sigmoid(signed_sqrt);

    float sum = 0.0f;
    for (int j = threadIdx.x; j < group_size; j += blockDim.x) {
        const int col = col0 + j;
        gv[base + col] = qwen::f32_to_bf16(gate * qwen::bf16_to_f32(v[row * width + col]));
        const float val = qwen::bf16_to_f32(gv[base + col]);
        sum = fmaf(val, val, sum);
    }
    sum = qwen::block_sum(sum, scratch);
    const float rstd = rsqrtf(sum / group_size + eps);
    for (int j = threadIdx.x; j < group_size; j += blockDim.x) {
        const int col = col0 + j;
        const float val = qwen::bf16_to_f32(gv[base + col]) * rstd;
        normed[base + col] = qwen::f32_to_bf16(val * (1.0f + qwen::bf16_to_f32(w[stream * width + col])));
    }
}

__global__ __launch_bounds__(128) void ple_gate_reg_kernel(
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ gv,
    uint16_t* __restrict__ normed,
    int streams, int width, float eps) {
    __shared__ float scratch[4];
    const int row = static_cast<int>(blockIdx.x) / streams;
    const int stream = static_cast<int>(blockIdx.x) - row * streams;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n16 = width >> 4;
    const int64_t base = static_cast<int64_t>(row * streams + stream) * width;

    const uint4* k4 = reinterpret_cast<const uint4*>(k + base);
    const uint4* q4 = reinterpret_cast<const uint4*>(q + base);
    float dot = 0.0f;
    const bool active = (tid < n16);
    if (active) {
        float kf0[8], kf1[8], qf0[8], qf1[8];
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(__ldg(k4 + tid * 2), kf0);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(__ldg(k4 + tid * 2 + 1), kf1);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(__ldg(q4 + tid * 2), qf0);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(__ldg(q4 + tid * 2 + 1), qf1);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            dot = fmaf(kf0[u], qf0[u], dot);
            dot = fmaf(kf1[u], qf1[u], dot);
        }
    }
    dot = qwen::warp_sum(dot);
    if (lane == 0) scratch[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        dot = (lane < 4) ? scratch[lane] : 0.0f;
        dot = qwen::warp_sum(dot);
        if (lane == 0) {
            const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(dot * rsqrtf(static_cast<float>(width))), 1e-6f)), dot);
            scratch[0] = qwen::sigmoid(signed_sqrt);
        }
    }
    __syncthreads();
    const float gate = scratch[0];

    uint4 gv_u0 = make_uint4(0u, 0u, 0u, 0u), gv_u1 = make_uint4(0u, 0u, 0u, 0u);
    float sum = 0.0f;
    if (active) {
        const uint4* v4 = reinterpret_cast<const uint4*>(v + static_cast<int64_t>(row) * width);
        float vf0[8], vf1[8];
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(__ldg(v4 + tid * 2), vf0);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(__ldg(v4 + tid * 2 + 1), vf1);
        uint16_t g0[8], g1[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint16_t q0 = qwen::f32_to_bf16(gate * vf0[u]);
            g0[u] = q0;
            const float f0 = qwen::bf16_to_f32(q0);
            sum = fmaf(f0, f0, sum);

            const uint16_t q1 = qwen::f32_to_bf16(gate * vf1[u]);
            g1[u] = q1;
            const float f1 = qwen::bf16_to_f32(q1);
            sum = fmaf(f1, f1, sum);
        }
        std::memcpy(&gv_u0, g0, 16);
        std::memcpy(&gv_u1, g1, 16);
        uint4* gv4 = reinterpret_cast<uint4*>(gv + base);
        gv4[tid * 2] = gv_u0;
        gv4[tid * 2 + 1] = gv_u1;
    }
    sum = qwen::warp_sum(sum);
    if (lane == 0) scratch[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = (lane < 4) ? scratch[lane] : 0.0f;
        sum = qwen::warp_sum(sum);
        if (lane == 0) scratch[0] = rsqrtf(sum / static_cast<float>(width) + eps);
    }
    __syncthreads();
    const float rstd = scratch[0];

    if (active) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(stream) * width);
        float gf0[8], gf1[8], wf0[8], wf1[8];
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(gv_u0, gf0);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(gv_u1, gf1);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(__ldg(w4 + tid * 2), wf0);
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(__ldg(w4 + tid * 2 + 1), wf1);
        uint16_t out0[8], out1[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            out0[u] = qwen::f32_to_bf16((gf0[u] * rstd) * (1.0f + wf0[u]));
            out1[u] = qwen::f32_to_bf16((gf1[u] * rstd) * (1.0f + wf1[u]));
        }
        uint4 nv0, nv1;
        std::memcpy(&nv0, out0, 16);
        std::memcpy(&nv1, out1, 16);
        uint4* n4 = reinterpret_cast<uint4*>(normed + base);
        n4[tid * 2] = nv0;
        n4[tid * 2 + 1] = nv1;
    }
}

// 2D-grid zero-division split4 kernel: resolves column -> (dst_base, dst_nv, dst_c) ONCE per thread
// before PDL wait, then streams 4 rows/CTA (2x2 unrolled) via 256-bit v4.u64 (kVec16) or 128-bit uint4.
template <bool kVec16>
__global__ __launch_bounds__(256) void split4_bf16_rows_vec_kernel(
    const uint16_t* __restrict__ src,
    int32_t rows, int32_t src_nv,
    uint16_t* __restrict__ dst0, int32_t nv_0,
    uint16_t* __restrict__ dst1, int32_t nv_1,
    uint16_t* __restrict__ dst2, int32_t nv_2,
    uint16_t* __restrict__ dst3, int32_t nv_3) {
    const int32_t c = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    const int32_t b1 = nv_0 + nv_1;
    const int32_t b2 = b1 + nv_2;
    const int32_t b3 = b2 + nv_3;

    uint16_t* dst_base = nullptr;
    int32_t dst_nv = 0;
    int32_t dst_c = 0;
    if (c < nv_0) {
        dst_base = dst0;
        dst_nv = nv_0;
        dst_c = c;
    } else if (c < b1) {
        dst_base = dst1;
        dst_nv = nv_1;
        dst_c = c - nv_0;
    } else if (c < b2) {
        dst_base = dst2;
        dst_nv = nv_2;
        dst_c = c - b1;
    } else if (c < b3) {
        dst_base = dst3;
        dst_nv = nv_3;
        dst_c = c - b2;
    }

    qwen::qwen_pdl_wait();
    if (c < src_nv && dst_base != nullptr) {
        const int64_t src_step = static_cast<int64_t>(src_nv);
        const int64_t dst_step = static_cast<int64_t>(dst_nv);
        const int32_t row_stride = static_cast<int32_t>(gridDim.y) * 4;
        if constexpr (kVec16) {
            static_assert(sizeof(qwen::U64x4) == 32, "U64x4 must be 32 bytes");
            const qwen::U64x4* src_v = reinterpret_cast<const qwen::U64x4*>(src) + c;
            qwen::U64x4* dst_v = reinterpret_cast<qwen::U64x4*>(dst_base) + dst_c;
            for (int32_t r0 = static_cast<int32_t>(blockIdx.y) * 4; r0 < rows; r0 += row_stride) {
                const qwen::U64x4* sp = src_v + static_cast<int64_t>(r0) * src_step;
                qwen::U64x4* dp = dst_v + static_cast<int64_t>(r0) * dst_step;
                if (r0 + 3 < rows) {
                    const qwen::U64x4 v0 = qwen::ld_global_v4_u64(sp);
                    const qwen::U64x4 v1 = qwen::ld_global_v4_u64(sp + src_step);
                    qwen::st_global_v4_u64(dp, v0);
                    qwen::st_global_v4_u64(dp + dst_step, v1);
                    const qwen::U64x4 v2 = qwen::ld_global_v4_u64(sp + 2 * src_step);
                    const qwen::U64x4 v3 = qwen::ld_global_v4_u64(sp + 3 * src_step);
                    qwen::st_global_v4_u64(dp + 2 * dst_step, v2);
                    qwen::st_global_v4_u64(dp + 3 * dst_step, v3);
                } else {
                    const int32_t rem = rows - r0;
                    for (int32_t k = 0; k < rem; ++k) {
                        qwen::st_global_v4_u64(
                            dp + static_cast<int64_t>(k) * dst_step,
                            qwen::ld_global_v4_u64(sp + static_cast<int64_t>(k) * src_step));
                    }
                }
            }
        } else {
            const uint4* src_v = reinterpret_cast<const uint4*>(src) + c;
            uint4* dst_v = reinterpret_cast<uint4*>(dst_base) + dst_c;
            for (int32_t r0 = static_cast<int32_t>(blockIdx.y) * 4; r0 < rows; r0 += row_stride) {
                const uint4* sp = src_v + static_cast<int64_t>(r0) * src_step;
                uint4* dp = dst_v + static_cast<int64_t>(r0) * dst_step;
                if (r0 + 3 < rows) {
                    const uint4 v0 = __ldg(sp);
                    const uint4 v1 = __ldg(sp + src_step);
                    *dp = v0;
                    *(dp + dst_step) = v1;
                    const uint4 v2 = __ldg(sp + 2 * src_step);
                    const uint4 v3 = __ldg(sp + 3 * src_step);
                    *(dp + 2 * dst_step) = v2;
                    *(dp + 3 * dst_step) = v3;
                } else {
                    const int32_t rem = rows - r0;
                    for (int32_t k = 0; k < rem; ++k) {
                        *(dp + static_cast<int64_t>(k) * dst_step) =
                            __ldg(sp + static_cast<int64_t>(k) * src_step);
                    }
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Optimized zero-waste 1D-tile split4 BF16 rows kernel (DRAGHAENGINE_OPS_PREFILL_OPT=1):
// - Packs multiple rows per tail CTA so narrow trailing slices (e.g. GDN a/b with rem_n16=4)
//   achieve 100% thread utilization and 100% coalesced cache-line writes instead of 252/256 idle threads
// - Issues all 4 rows' L1::no_allocate + L2::evict_first + L2::256B loads before 256-bit write-back stores
//   so dead src never evicts live dst0..dst3 from Blackwell's 96 MiB L2 cache
__global__ __launch_bounds__(256) void split4_bf16_rows_opt_kernel(
    const uint16_t* __restrict__ src,
    int32_t rows, int32_t src_n16,
    uint16_t* __restrict__ dst0, int32_t n16_0,
    uint16_t* __restrict__ dst1, int32_t n16_1,
    uint16_t* __restrict__ dst2, int32_t n16_2,
    uint16_t* __restrict__ dst3, int32_t n16_3,
    int32_t full_x, int32_t rem_x, int32_t bulk_blocks, int32_t pack) {
    static_assert(sizeof(qwen::U64x4) == 32, "U64x4 must be 32 bytes");
    const int32_t bid = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    int32_t c = 0;
    int32_t r_base = 0;
    int32_t r_step = 1;
    bool valid = false;
    if (bid < bulk_blocks) {
        const int32_t ty = bid / full_x;
        const int32_t tx = bid - ty * full_x;
        c = (tx << 8) + tid;
        r_base = ty << 2;
        r_step = 1;
        valid = true;
    } else if (rem_x > 0) {
        const int32_t tail_bid = bid - bulk_blocks;
        const int32_t row_local = tid / rem_x;
        const int32_t col_local = tid - row_local * rem_x;
        c = (full_x << 8) + col_local;
        r_base = tail_bid * (pack << 2) + row_local;
        r_step = pack;
        valid = (row_local < pack);
    }

    const int32_t b1 = n16_0 + n16_1;
    const int32_t b2 = b1 + n16_2;
    const int32_t b3 = b2 + n16_3;

    uint16_t* dst_base = nullptr;
    int32_t dst_n16 = 0;
    int32_t dst_c = 0;
    if (valid && c < src_n16) {
        if (c < n16_0) {
            dst_base = dst0; dst_n16 = n16_0; dst_c = c;
        } else if (c < b1) {
            dst_base = dst1; dst_n16 = n16_1; dst_c = c - n16_0;
        } else if (c < b2) {
            dst_base = dst2; dst_n16 = n16_2; dst_c = c - b1;
        } else if (c < b3) {
            dst_base = dst3; dst_n16 = n16_3; dst_c = c - b2;
        }
    }

    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();
    qwen::qwen_pdl_wait();

    if (dst_base != nullptr && r_base < rows) {
        const int64_t src_step = static_cast<int64_t>(src_n16) * r_step;
        const int64_t dst_step = static_cast<int64_t>(dst_n16) * r_step;
        const qwen::U64x4* sp = reinterpret_cast<const qwen::U64x4*>(src) +
                                static_cast<int64_t>(r_base) * src_n16 + c;
        qwen::U64x4* dp = reinterpret_cast<qwen::U64x4*>(dst_base) +
                          static_cast<int64_t>(r_base) * dst_n16 + dst_c;
        if (r_base + 3 * r_step < rows) {
            const uint4* s0 = reinterpret_cast<const uint4*>(sp);
            const uint4* s1 = reinterpret_cast<const uint4*>(sp + src_step);
            const uint4* s2 = reinterpret_cast<const uint4*>(sp + 2 * src_step);
            const uint4* s3 = reinterpret_cast<const uint4*>(sp + 3 * src_step);
            const uint4 v0_lo = ld_u4_ef(s0, pol);
            const uint4 v0_hi = ld_u4_ef(s0 + 1, pol);
            const uint4 v1_lo = ld_u4_ef(s1, pol);
            const uint4 v1_hi = ld_u4_ef(s1 + 1, pol);
            const uint4 v2_lo = ld_u4_ef(s2, pol);
            const uint4 v2_hi = ld_u4_ef(s2 + 1, pol);
            const uint4 v3_lo = ld_u4_ef(s3, pol);
            const uint4 v3_hi = ld_u4_ef(s3 + 1, pol);
            qwen::st_global_v4_u64(dp, u4x2_to_u64x4(v0_lo, v0_hi));
            qwen::st_global_v4_u64(dp + dst_step, u4x2_to_u64x4(v1_lo, v1_hi));
            qwen::st_global_v4_u64(dp + 2 * dst_step, u4x2_to_u64x4(v2_lo, v2_hi));
            qwen::st_global_v4_u64(dp + 3 * dst_step, u4x2_to_u64x4(v3_lo, v3_hi));
        } else {
            #pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
                if (r_base + k * r_step < rows) {
                    const uint4* sk = reinterpret_cast<const uint4*>(sp + static_cast<int64_t>(k) * src_step);
                    const uint4 vlo = ld_u4_ef(sk, pol);
                    const uint4 vhi = ld_u4_ef(sk + 1, pol);
                    qwen::st_global_v4_u64(dp + static_cast<int64_t>(k) * dst_step, u4x2_to_u64x4(vlo, vhi));
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ void split4_bf16_rows_kernel(
    const uint16_t* __restrict__ src,
    int32_t rows, int32_t src_stride,
    uint16_t* __restrict__ dst0, int32_t w0,
    uint16_t* __restrict__ dst1, int32_t w1,
    uint16_t* __restrict__ dst2, int32_t w2,
    uint16_t* __restrict__ dst3, int32_t w3) {
    const int64_t total_elems = static_cast<int64_t>(rows) * src_stride;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t r = static_cast<int32_t>(idx / src_stride);
        const int32_t c = static_cast<int32_t>(idx % src_stride);
        const uint16_t val = src[idx];
        if (c < w0) {
            if (dst0) dst0[static_cast<int64_t>(r) * w0 + c] = val;
        } else if (c < w0 + w1) {
            if (dst1) dst1[static_cast<int64_t>(r) * w1 + (c - w0)] = val;
        } else if (c < w0 + w1 + w2) {
            if (dst2) dst2[static_cast<int64_t>(r) * w2 + (c - w0 - w1)] = val;
        } else if (c < w0 + w1 + w2 + w3) {
            if (dst3) dst3[static_cast<int64_t>(r) * w3 + (c - w0 - w1 - w2)] = val;
        }
    }
}

__device__ uint64_t wrapping_multiply(int64_t a, int64_t b) {
    return static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
}

__global__ void ngram_hash_kernel(
    const int64_t* history, const int32_t* seq, int tokens, int context,
    int64_t eos, const int64_t* multipliers, const int64_t* offsets,
    const int64_t* vocab, int ngram_size, int heads_per, int head_count,
    int64_t* indices) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;
    const int current = t + context;
    for (int n = 2; n <= ngram_size; ++n) {
        uint64_t mixed = 0;
        for (int p = 0; p < n; ++p) {
            const int source = current - p;
            int64_t token = eos;
            bool valid = source >= 0 && seq[source] == seq[current];
            for (int j = source + 1; valid && j < current; ++j) valid &= history[j] != eos;
            if (valid && (p == 0 || history[source] != eos)) token = history[source];
            mixed ^= wrapping_multiply(token, multipliers[p]);
        }
        const int64_t signed_mixed = static_cast<int64_t>(mixed);
        for (int h = 0; h < heads_per; ++h) {
            const int head = (n - 2) * heads_per + h;
            if (head >= head_count) continue;
            const int64_t size = vocab[head];
            const int64_t remainder = (signed_mixed % size + size) % size;
            indices[t * head_count + head] = remainder + offsets[head];
        }
    }
}

// ---------------------------------------------------------------------------
// HC Mix Decode (T <= 16, [T, 256] bottleneck in SMEM), PLE Dequant, Leading MRoPE,
// and Wave 5 Zero-D2H Serving Helpers
// ---------------------------------------------------------------------------

// Kernel 1: W_down [lowrank, dim] @ H_n^T -> silu(x / 4), plus optional W_inj @ H_n^T -> 2*sigmoid(x/4).
// Grid: lowrank + (w_inj ? streams : 0), Block: 256 threads.
__global__ __launch_bounds__(256) void hc_mix_down_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ hidden_out,
    float* __restrict__ inj_out,
    int32_t rows,
    int32_t streams,
    int32_t dim,
    int32_t lowrank) {
    qwen::qwen_pdl_wait();
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const bool is_inj = b >= lowrank;
    const int32_t out_row = is_inj ? (b - lowrank) : b;
    const uint16_t* w_row = is_inj
        ? (w_inj + static_cast<int64_t>(out_row) * dim)
        : (w_down + static_cast<int64_t>(out_row) * dim);

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    const bool vec16 = ((dim & 15) == 0) &&
        (((reinterpret_cast<uintptr_t>(w_row) | reinterpret_cast<uintptr_t>(h_normed)) & 31u) == 0u);

    if (vec16) {
        const int32_t n16 = dim >> 4;
        for (int32_t c16 = tid; c16 < n16; c16 += 256) {
            const qwen::U64x4 wv = is_inj
                ? qwen::ld_global_l2persist_v4_u64(w_row + c16 * 16)
                : qwen::ld_global_evict_first_v4_u64(w_row + c16 * 16);
            uint16_t w_arr[16];
            memcpy(w_arr, &wv, 32);
            for (int32_t t = 0; t < rows; ++t) {
                const qwen::U64x4 hv = qwen::ld_global_v4_u64(
                    h_normed + static_cast<int64_t>(t) * dim + c16 * 16);
                uint16_t h_arr[16];
                memcpy(h_arr, &hv, 32);
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    acc[t] = qwen::f32_fma_rn(
                        qwen::bf16_to_f32(w_arr[u]), qwen::bf16_to_f32(h_arr[u]), acc[t]);
                }
            }
        }
    } else {
        for (int32_t c = tid; c < dim; c += 256) {
            const float wv = qwen::bf16_to_f32(w_row[c]);
            for (int32_t t = 0; t < rows; ++t) {
                acc[t] = qwen::f32_fma_rn(
                    wv, qwen::bf16_to_f32(h_normed[static_cast<int64_t>(t) * dim + c]), acc[t]);
            }
        }
    }

    __shared__ float s_red[8][16];
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    for (int32_t t = 0; t < rows; ++t) {
        float v = qwen::warp_sum(acc[t]);
        if (lane == 0) s_red[warp][t] = v;
    }
    __syncthreads();

    if (warp == 0 && lane < rows) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += s_red[w][lane];
        }
        if (is_inj) {
            inj_out[lane * streams + out_row] = 2.0f * qwen::sigmoid(total * 0.25f);
        } else {
            hidden_out[lane * lowrank + out_row] = qwen::silu(total * 0.25f);
        }
    }
    qwen::qwen_pdl_trigger();
}

// Kernel 2: Stages [T <= 16, lowrank <= 256] bottleneck in 16 KiB SMEM,
// computes w_mix = sigmoid(W_up @ hidden) and x_in = mean_s(w_mix[s] * H_n[s]).
// Grid: ceil_div(dim_per_stream, 8), Block: 256 threads (1 warp per column d).
__global__ __launch_bounds__(256) void hc_mix_up_reduce_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint16_t* __restrict__ w_up,
    const float* __restrict__ hidden,
    uint16_t* __restrict__ x_in_out,
    int32_t rows,
    int32_t streams,
    int32_t dim_per_stream,
    int32_t lowrank) {
    qwen::qwen_pdl_wait();
    __shared__ float s_hidden[16][256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t total_h = rows * lowrank;
    for (int32_t idx = tid; idx < total_h; idx += 256) {
        const int32_t t = idx / lowrank;
        const int32_t r = idx % lowrank;
        s_hidden[t][r] = hidden[idx];
    }
    __syncthreads();

    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t d = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    if (d < dim_per_stream) {
        const int32_t dim = streams * dim_per_stream;
        float x_acc[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) x_acc[t] = 0.0f;

        for (int32_t s = 0; s < streams; ++s) {
            const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
            const uint16_t* w_ptr = w_up + up_row * lowrank;
            float dot[16];
            #pragma unroll
            for (int t = 0; t < 16; ++t) dot[t] = 0.0f;

            if ((lowrank & 7) == 0 && ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)) {
                for (int32_t j = lane * 8; j < lowrank; j += 256) {
                    const uint4 wv = qwen::ld_global_evict_first_uint4(w_ptr + j);
                    uint16_t w_arr[8];
                    memcpy(w_arr, &wv, 16);
                    for (int32_t t = 0; t < rows; ++t) {
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            dot[t] = qwen::f32_fma_rn(qwen::bf16_to_f32(w_arr[u]), s_hidden[t][j + u], dot[t]);
                        }
                    }
                }
            } else {
                for (int32_t j = lane; j < lowrank; j += 32) {
                    const float wv = qwen::bf16_to_f32(w_ptr[j]);
                    for (int32_t t = 0; t < rows; ++t) {
                        dot[t] = qwen::f32_fma_rn(wv, s_hidden[t][j], dot[t]);
                    }
                }
            }
            for (int32_t t = 0; t < rows; ++t) {
                float sum = dot[t];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
                }
                if (lane == 0) {
                    const float w_mix = qwen::sigmoid(sum);
                    const float hn = qwen::bf16_to_f32(
                        h_normed[static_cast<int64_t>(t) * dim + up_row]);
                    x_acc[t] = qwen::f32_fma_rn(w_mix, hn, x_acc[t]);
                }
            }
        }

        if (lane == 0) {
            const float inv_streams = qwen::f32_div_rn(1.0f, static_cast<float>(streams));
            for (int32_t t = 0; t < rows; ++t) {
                x_in_out[static_cast<int64_t>(t) * dim_per_stream + d] =
                    qwen::f32_to_bf16(x_acc[t] * inv_streams);
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Fast small-batch BF16 HC mix (rows <= 4, streams == 4, lowrank <= 256).
// The legacy decode kernels launch only (lowrank + streams) = 260 CTAs for the
// down matmul and (dim_per_stream / 8) = 256 CTAs for the up matmul, which
// leaves each SM under-occupied (~350 threads/SM) and caps HC mixing near
// 350 GB/s. Split the down matmul across SplitK CTAs per output row and give
// the up matmul one warp per stream (4 warps per output column); the up kernel
// reduces the down partials in shared memory, so the two-launch structure and
// exact per-row FMA order of the up stage are preserved.
template <int32_t MaxM>
__global__ __launch_bounds__(256) void hc_mix_down_splitk_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ part_hidden,
    float* __restrict__ part_inj,
    int32_t rows,
    int32_t streams,
    int32_t dim,
    int32_t lowrank,
    int32_t split_k) {
    qwen::qwen_pdl_wait();
    const int32_t out_row = static_cast<int32_t>(blockIdx.x);
    const int32_t split = static_cast<int32_t>(blockIdx.y);
    const bool is_inj = out_row >= lowrank;
    const int32_t r = is_inj ? (out_row - lowrank) : out_row;
    const uint16_t* w_row = is_inj
        ? (w_inj + static_cast<int64_t>(r) * dim)
        : (w_down + static_cast<int64_t>(r) * dim);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t k_per_split = dim / split_k;
    const int32_t k_start = split * k_per_split;
    const int32_t k_end = k_start + k_per_split;

    float acc[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) acc[t] = 0.0f;

    for (int32_t k_off = k_start + tid * 8; k_off < k_end; k_off += 256 * 8) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + k_off));
        uint16_t wa[8];
        memcpy(wa, &wv, 16);
        float wf[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) wf[u] = qwen::bf16_to_f32(wa[u]);
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t < rows) {
                const uint4 hv = __ldg(reinterpret_cast<const uint4*>(
                    h_normed + static_cast<int64_t>(t) * dim + k_off));
                uint16_t ha[8];
                memcpy(ha, &hv, 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    acc[t] = qwen::f32_fma_rn(wf[u], qwen::bf16_to_f32(ha[u]), acc[t]);
                }
            }
        }
    }

    __shared__ float s_red[8][MaxM];
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) {
        if (t < rows) {
            float v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) s_red[warp][t] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t < rows) {
                float total = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) total += s_red[w][t];
                if (is_inj) {
                    part_inj[(static_cast<int64_t>(t) * streams + r) * split_k + split] = total;
                } else {
                    part_hidden[(static_cast<int64_t>(t) * lowrank + r) * split_k + split] = total;
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

template <int32_t MaxM>
__global__ __launch_bounds__(256) void hc_mix_up_reduce_splitk_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint16_t* __restrict__ w_up,
    const float* __restrict__ part_hidden,
    const float* __restrict__ part_inj,
    uint16_t* __restrict__ x_in_out,
    float* __restrict__ inj_out,
    int32_t rows,
    int32_t streams,
    int32_t dim_per_stream,
    int32_t lowrank,
    int32_t split_k) {
    qwen::qwen_pdl_wait();
    // Two output columns per CTA (4 warps per column, one warp per stream) so
    // the split-K partial reduction is amortized over two columns.
    __shared__ float s_hidden[MaxM][256];
    __shared__ float s_wmix[MaxM][2][4];
    __shared__ float s_hn[MaxM][2][4];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t dl = warp >> 2;
    const int32_t s = warp & 3;
    const int32_t d_base = static_cast<int32_t>(blockIdx.x) * 2;
    const int32_t d = d_base + dl;
    const int32_t dim = streams * dim_per_stream;

    const int32_t total_h = rows * lowrank;
    for (int32_t idx = tid; idx < total_h; idx += 256) {
        const int32_t t = idx / lowrank;
        const int32_t r = idx - t * lowrank;
        const float* p = part_hidden + static_cast<int64_t>(idx) * split_k;
        float sum = 0.0f;
        if (split_k == 4) {
            const float4 v = *reinterpret_cast<const float4*>(p);
            sum = ((v.x + v.y) + v.z) + v.w;
        } else {
            for (int32_t sp = 0; sp < split_k; ++sp) sum += p[sp];
        }
        s_hidden[t][r] = qwen::silu(sum * 0.25f);
    }
    if (inj_out != nullptr && blockIdx.x == 0) {
        const int32_t total_inj = rows * streams;
        for (int32_t idx = tid; idx < total_inj; idx += 256) {
            const float* p = part_inj + static_cast<int64_t>(idx) * split_k;
            float sum = 0.0f;
            if (split_k == 4) {
                const float4 v = *reinterpret_cast<const float4*>(p);
                sum = ((v.x + v.y) + v.z) + v.w;
            } else {
                for (int32_t sp = 0; sp < split_k; ++sp) sum += p[sp];
            }
            inj_out[idx] = 2.0f * qwen::sigmoid(sum * 0.25f);
        }
    }
    __syncthreads();

    if (d < dim_per_stream) {
        const uint16_t* w_ptr =
            w_up + static_cast<int64_t>(s * dim_per_stream + d) * lowrank;
        float dot[MaxM];
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) dot[t] = 0.0f;
        for (int32_t j = lane * 8; j < lowrank; j += 32 * 8) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_ptr + j));
            uint16_t wa[8];
            memcpy(wa, &wv, 16);
            #pragma unroll
            for (int t = 0; t < MaxM; ++t) {
                if (t < rows) {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        dot[t] = qwen::f32_fma_rn(
                            qwen::bf16_to_f32(wa[u]), s_hidden[t][j + u], dot[t]);
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t < rows) {
                float sum = dot[t];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
                }
                if (lane == 0) {
                    s_wmix[t][dl][s] = qwen::sigmoid(sum);
                    s_hn[t][dl][s] = qwen::bf16_to_f32(
                        h_normed[static_cast<int64_t>(t) * dim + (s * dim_per_stream + d)]);
                }
            }
        }
    }
    __syncthreads();
    if (tid < rows * 2) {
        const int32_t out_dl = tid / rows;
        const int32_t t = tid - out_dl * rows;
        const int32_t out_d = d_base + out_dl;
        if (out_d < dim_per_stream) {
            float acc = 0.0f;
            #pragma unroll
            for (int ss = 0; ss < 4; ++ss) {
                acc = qwen::f32_fma_rn(s_wmix[t][out_dl][ss], s_hn[t][out_dl][ss], acc);
            }
            const float inv_streams = qwen::f32_div_rn(1.0f, static_cast<float>(streams));
            x_in_out[static_cast<int64_t>(t) * dim_per_stream + out_d] =
                qwen::f32_to_bf16(acc * inv_streams);
        }
    }
    qwen::qwen_pdl_trigger();
}

// Split-K (8 CTAs per 4-row tile) FP8 HC mix down kernel + SM89+ __hfma2 path.
// Outputs unactivated dot sums to part_hidden[row, lowrank, SplitK] & part_inj[row, streams, SplitK]
// so stage 2 (hc_mix_up_reduce_fp8_splitk_kernel) reduces them in SMEM with 0 extra launches.
template <int32_t MaxM, int32_t SplitK>
__global__ __launch_bounds__(128) void hc_mix_down_fp8_splitk_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint8_t* __restrict__ w_down_fp8,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ part_hidden,
    float* __restrict__ part_inj,
    int32_t rows,
    int32_t streams,
    int32_t dim,
    int32_t lowrank) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kChunk = (SplitK >= 16) ? 512 : ((MaxM == 1) ? 1024 : 512);
    constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
    __shared__ __align__(16) uint16_t s_h[MaxM][kSmemRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t split = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y) * 4 + warp;
    const int32_t total_rows = lowrank + (w_inj ? streams : 0);
    const bool valid_row = b < total_rows;
    const bool is_inj = b >= lowrank;
    const int32_t out_row = is_inj ? (b - lowrank) : b;

    const uint16_t* w_bf16_row = (valid_row && is_inj) ? (w_inj + static_cast<int64_t>(out_row) * dim) : nullptr;
    const uint8_t* w_fp8_row = (valid_row && !is_inj) ? (w_down_fp8 + static_cast<int64_t>(out_row) * dim) : nullptr;
    const bool w_aligned16 = valid_row && (is_inj
        ? (((dim & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_bf16_row) & 15u) == 0u))
        : (((dim & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_fp8_row) & 15u) == 0u)));

    const int32_t k_per_split = dim / SplitK;
    const int32_t k_start = split * k_per_split;

    float acc[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) acc[t] = 0.0f;

    for (int32_t k_off_base = 0; k_off_base < k_per_split; k_off_base += kChunk) {
        const int32_t k_rem = min(kChunk, k_per_split - k_off_base);
        const int32_t k_abs_base = k_start + k_off_base;
        for (int32_t t = 0; t < rows; ++t) {
            qwen::dense_fp8::stage_x_decode_chunk<kChunk>(h_normed, s_h[t], t, k_abs_base, k_rem, dim, tid, 128);
        }
        __syncthreads();

        if (valid_row) {
            for (int32_t step_off = 0; step_off < k_rem; step_off += 512) {
                const int32_t k_local = step_off + lane * 16;
                if (k_local >= k_rem) break;
                const int32_t k_off = k_abs_base + k_local;
                const int32_t s_off = qwen::dense_fp8::pad136_idx(k_local);

                if (k_local + 16 <= k_rem && w_aligned16) {
                    if (is_inj) {
                        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w_bf16_row + k_off));
                        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w_bf16_row + k_off + 8));
                        float w_f[16];
                        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w0, *reinterpret_cast<float (*)[8]>(&w_f[0]));
                        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w1, *reinterpret_cast<float (*)[8]>(&w_f[8]));
                        #pragma unroll
                        for (int t = 0; t < MaxM; ++t) {
                            if (t >= rows) break;
                            float psum = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 16; ++j) {
                                psum = qwen::f32_fma_rn(w_f[j], qwen::dense_fp8::decode_smem_x_to_f32(s_h[t][s_off + j]), psum);
                            }
                            acc[t] += psum;
                        }
                    } else {
                        const uint4 wraw = qwen::dense_fp8::ld_global_stream_uint4(w_fp8_row + k_off);
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                        if constexpr (MaxM > 1) {
                            const uint32_t ww[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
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
                                if (t >= rows) break;
                                const uint4 x_lo = *reinterpret_cast<const uint4*>(&s_h[t][s_off]);
                                const uint4 x_hi = *reinterpret_cast<const uint4*>(&s_h[t][s_off + 8]);
                                const uint32_t xw[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
                                __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    h_acc = __hfma2(w_h2[j], *reinterpret_cast<const __half2*>(&xw[j]), h_acc);
                                }
                                const float2 f2 = __half22float2(h_acc);
                                acc[t] = fmaf(f2.x + f2.y, 32.0f, acc[t]);
                            }
                        } else
#endif
                        {
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= rows) break;
                                qwen::dense_fp8::fp8_dot16_accum(wraw, &s_h[t][s_off], acc[t]);
                            }
                        }
                    }
                } else {
                    const int32_t rem = min(16, k_rem - k_local);
                    for (int32_t j = 0; j < rem; ++j) {
                        const float wv = is_inj
                            ? qwen::bf16_to_f32(__ldg(w_bf16_row + k_off + j))
                            : qwen::dense_fp8::fp8_e4m3_to_f32_fast(__ldg(w_fp8_row + k_off + j));
                        for (int32_t t = 0; t < rows; ++t) {
                            acc[t] = qwen::f32_fma_rn(wv, qwen::dense_fp8::decode_smem_x_to_f32(s_h[t][s_off + j]), acc[t]);
                        }
                    }
                }
            }
        }
        if (k_off_base + kChunk < k_per_split) {
            __syncthreads();
        }
    }

    if (valid_row) {
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t >= rows) break;
            const float sum = qwen::warp_sum(acc[t]);
            if (lane == 0) {
                if (is_inj) {
                    part_inj[(static_cast<int64_t>(t) * streams + out_row) * SplitK + split] = sum;
                } else {
                    part_hidden[(static_cast<int64_t>(t) * lowrank + out_row) * SplitK + split] = sum;
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

template <int32_t MaxM, int32_t SplitK, bool FastLowrank64>
__global__ __launch_bounds__((FastLowrank64 && (MaxM <= 4)) ? 32 : (FastLowrank64 ? 128 : 256)) void hc_mix_up_reduce_fp8_splitk_kernel(
    const uint16_t* __restrict__ h_normed,
    const float* __restrict__ w_down_scales,
    const uint8_t* __restrict__ w_up_fp8,
    const float* __restrict__ w_up_scales,
    const float* __restrict__ part_hidden,
    const float* __restrict__ part_inj,
    uint16_t* __restrict__ x_in_out,
    float* __restrict__ inj_out,
    int32_t rows,
    int32_t streams,
    int32_t dim_per_stream,
    int32_t lowrank) {
    qwen::qwen_pdl_wait();
    __shared__ float s_hidden[MaxM][FastLowrank64 ? 64 : 256];
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __shared__ __half2 s_hidden_h2[MaxM][FastLowrank64 ? 32 : 1];
#endif

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (blockIdx.x == 0 && inj_out != nullptr && part_inj != nullptr) {
        const int32_t total_inj = rows * streams;
        for (int32_t idx = tid; idx < total_inj; idx += blockDim.x) {
            float sum = 0.0f;
            const float* p = part_inj + static_cast<int64_t>(idx) * SplitK;
            #pragma unroll
            for (int32_t sp = 0; sp < SplitK; ++sp) sum += p[sp];
            inj_out[idx] = 2.0f * qwen::sigmoid(sum * 0.25f);
        }
    }
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if constexpr (FastLowrank64) {
        const int32_t half_lr = lowrank >> 1;
        const int32_t total_h2 = rows * half_lr;
        for (int32_t idx = tid; idx < total_h2; idx += blockDim.x) {
            const int32_t t = idx / half_lr;
            const int32_t r2 = idx - t * half_lr;
            const int32_t r = r2 * 2;
            const float* p0 = part_hidden + (static_cast<int64_t>(t) * lowrank + r + 0) * SplitK;
            const float* p1 = part_hidden + (static_cast<int64_t>(t) * lowrank + r + 1) * SplitK;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int32_t sp = 0; sp < SplitK; ++sp) {
                s0 += p0[sp];
                s1 += p1[sp];
            }
            const float h0 = qwen::silu(s0 * __ldg(w_down_scales + r + 0) * 0.25f);
            const float h1 = qwen::silu(s1 * __ldg(w_down_scales + r + 1) * 0.25f);
            s_hidden_h2[t][r2] = __floats2half2_rn(h0 * 0.03125f, h1 * 0.03125f);
            if ((lowrank & 15) != 0 || (lowrank != 64 && lowrank != 32)) {
                s_hidden[t][r + 0] = h0;
                s_hidden[t][r + 1] = h1;
            }
        }
        __syncthreads();
    } else
#endif
    {
        const int32_t total_h = rows * lowrank;
        for (int32_t idx = tid; idx < total_h; idx += blockDim.x) {
            const int32_t t = idx / lowrank;
            const int32_t r = idx % lowrank;
            float sum = 0.0f;
            const float* p = part_hidden + static_cast<int64_t>(idx) * SplitK;
            #pragma unroll
            for (int32_t sp = 0; sp < SplitK; ++sp) sum += p[sp];
            s_hidden[t][r] = qwen::silu(sum * __ldg(w_down_scales + r) * 0.25f);
        }
        __syncthreads();
    }

    const int32_t dim = streams * dim_per_stream;
    const float inv_streams = qwen::f32_div_rn(1.0f, static_cast<float>(streams));

    if constexpr (FastLowrank64) {
        // 4 lanes per d -> 8 d-cols per 32-thread CTA (256 CTAs on 188 SMs for MaxM<=4),
        // or 32 d-cols per 128-thread CTA for MaxM>=8.
        constexpr int32_t kColsPerCta = (MaxM <= 4) ? 8 : 32;
        const int32_t sub = tid >> 2;
        const int32_t sub_lane = tid & 3;
        const int32_t d = static_cast<int32_t>(blockIdx.x) * kColsPerCta + sub;
        const bool valid_d = d < dim_per_stream;
        const int32_t chunk = lowrank >> 2;
        const int32_t j0 = sub_lane * chunk;

        float x_acc[MaxM];
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) x_acc[t] = 0.0f;

#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        if (MaxM == 1 && streams == 4 && chunk == 16) {
            // Issue all 4 stream weight & scale loads concurrently to hide HBM latency.
            uint4 wraw4[4];
            float sc4[4] = {};
            uint16_t hn4[4] = {};
            const int32_t j2 = j0 >> 1;
            if (valid_d) {
                #pragma unroll
                for (int32_t s = 0; s < 4; ++s) {
                    const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
                    wraw4[s] = qwen::dense_fp8::ld_global_stream_uint4(w_up_fp8 + up_row * lowrank + j0);
                    sc4[s] = __ldg(w_up_scales + up_row);
                    if (sub_lane == 0) {
                        hn4[s] = __ldg(h_normed + up_row);
                    }
                }
            } else {
                #pragma unroll
                for (int32_t s = 0; s < 4; ++s) wraw4[s] = make_uint4(0u, 0u, 0u, 0u);
            }
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const uint32_t ww[4] = {wraw4[s].x, wraw4[s].y, wraw4[s].z, wraw4[s].w};
                __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                    const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                    h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw0), s_hidden_h2[0][j2 + 2 * q + 0], h_acc);
                    h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw1), s_hidden_h2[0][j2 + 2 * q + 1], h_acc);
                }
                const float2 f2 = __half22float2(h_acc);
                float sum = (f2.x + f2.y) * 32.0f;
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
                if (valid_d && sub_lane == 0) {
                    const float w_mix = qwen::sigmoid(sum * sc4[s]);
                    x_acc[0] = qwen::f32_fma_rn(w_mix, qwen::bf16_to_f32(hn4[s]), x_acc[0]);
                }
            }
            if (valid_d && sub_lane == 0) {
                x_in_out[d] = qwen::f32_to_bf16(x_acc[0] * inv_streams);
            }
            qwen::qwen_pdl_trigger();
            return;
        }
#endif

        for (int32_t s = 0; s < streams; ++s) {
            const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
            float dot[MaxM];
            #pragma unroll
            for (int t = 0; t < MaxM; ++t) dot[t] = 0.0f;
            float scale = 0.0f;
            if (valid_d) {
                const uint8_t* w_ptr = w_up_fp8 + up_row * lowrank + j0;
                scale = __ldg(w_up_scales + up_row);
                if (chunk == 8) {
                    const uint2 wraw = *reinterpret_cast<const uint2*>(w_ptr);
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                    const uint32_t ww[2] = {wraw.x, wraw.y};
                    __half2 w_h2[4];
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                        const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                        w_h2[2 * q + 0] = *reinterpret_cast<const __half2*>(&hw0);
                        w_h2[2 * q + 1] = *reinterpret_cast<const __half2*>(&hw1);
                    }
                    const int32_t j2 = j0 >> 1;
                    #pragma unroll
                    for (int32_t t = 0; t < MaxM; ++t) {
                        if (t >= rows) break;
                        __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            h_acc = __hfma2(w_h2[u], s_hidden_h2[t][j2 + u], h_acc);
                        }
                        const float2 f2 = __half22float2(h_acc);
                        dot[t] = (f2.x + f2.y) * 32.0f;
                    }
#else
                    float f0[4], f1[4];
                    qwen::dense_fp8::fp8x4_to_f32x4(wraw.x, f0);
                    qwen::dense_fp8::fp8x4_to_f32x4(wraw.y, f1);
                    #pragma unroll
                    for (int32_t t = 0; t < MaxM; ++t) {
                        if (t >= rows) break;
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            dot[t] = qwen::f32_fma_rn(f0[u], s_hidden[t][j0 + u], dot[t]);
                            dot[t] = qwen::f32_fma_rn(f1[u], s_hidden[t][j0 + 4 + u], dot[t]);
                        }
                    }
#endif
                } else if (chunk == 16) {
                    const uint4 wraw = qwen::dense_fp8::ld_global_stream_uint4(w_ptr);
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                    const uint32_t ww[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
                    __half2 w_h2[8];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                        const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                        w_h2[2 * q + 0] = *reinterpret_cast<const __half2*>(&hw0);
                        w_h2[2 * q + 1] = *reinterpret_cast<const __half2*>(&hw1);
                    }
                    const int32_t j2 = j0 >> 1;
                    #pragma unroll
                    for (int32_t t = 0; t < MaxM; ++t) {
                        if (t >= rows) break;
                        __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            h_acc = __hfma2(w_h2[u], s_hidden_h2[t][j2 + u], h_acc);
                        }
                        const float2 f2 = __half22float2(h_acc);
                        dot[t] = (f2.x + f2.y) * 32.0f;
                    }
#else
                    const uint32_t ws[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
                    float w_f[16];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float f4[4];
                        qwen::dense_fp8::fp8x4_to_f32x4(ws[q], f4);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) w_f[q * 4 + u] = f4[u];
                    }
                    #pragma unroll
                    for (int32_t t = 0; t < MaxM; ++t) {
                        if (t >= rows) break;
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            dot[t] = qwen::f32_fma_rn(w_f[u], s_hidden[t][j0 + u], dot[t]);
                        }
                    }
#endif
                } else {
                    for (int32_t off = 0; off < chunk; off += 4) {
                        const uint32_t w32 = *reinterpret_cast<const uint32_t*>(w_ptr + off);
                        float f4[4];
                        qwen::dense_fp8::fp8x4_to_f32x4(w32, f4);
                        #pragma unroll
                        for (int32_t t = 0; t < MaxM; ++t) {
                            if (t >= rows) break;
                            #pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                dot[t] = qwen::f32_fma_rn(f4[u], s_hidden[t][j0 + off + u], dot[t]);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int32_t t = 0; t < MaxM; ++t) {
                if (t >= rows) break;
                float sum = dot[t];
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
                if (valid_d && sub_lane == 0) {
                    const float w_mix = qwen::sigmoid(sum * scale);
                    const float hn = qwen::bf16_to_f32(
                        __ldg(h_normed + static_cast<int64_t>(t) * dim + up_row));
                    x_acc[t] = qwen::f32_fma_rn(w_mix, hn, x_acc[t]);
                }
            }
        }

        if (valid_d && sub_lane == 0) {
            #pragma unroll
            for (int32_t t = 0; t < MaxM; ++t) {
                if (t >= rows) break;
                x_in_out[static_cast<int64_t>(t) * dim_per_stream + d] =
                    qwen::f32_to_bf16(x_acc[t] * inv_streams);
            }
        }
    } else {
        const int32_t warp = tid >> 5;
        const int32_t lane = tid & 31;
        const int32_t d = static_cast<int32_t>(blockIdx.x) * 8 + warp;
        if (d < dim_per_stream) {
            float x_acc[MaxM];
            #pragma unroll
            for (int t = 0; t < MaxM; ++t) x_acc[t] = 0.0f;

            for (int32_t s = 0; s < streams; ++s) {
                const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
                const uint8_t* w_ptr = w_up_fp8 + up_row * lowrank;
                const float scale = __ldg(w_up_scales + up_row);
                float dot[MaxM];
                #pragma unroll
                for (int t = 0; t < MaxM; ++t) dot[t] = 0.0f;

                if ((lowrank & 7) == 0 && ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u)) {
                    for (int32_t j = lane * 8; j < lowrank; j += 256) {
                        const uint2 wraw = qwen::dense_fp8::ld_global_evict_first_uint2(w_ptr + j);
                        float f0[4], f1[4];
                        qwen::dense_fp8::fp8x4_to_f32x4(wraw.x, f0);
                        qwen::dense_fp8::fp8x4_to_f32x4(wraw.y, f1);
                        #pragma unroll
                        for (int32_t t = 0; t < MaxM; ++t) {
                            if (t >= rows) break;
                            #pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                dot[t] = qwen::f32_fma_rn(f0[u], s_hidden[t][j + u], dot[t]);
                                dot[t] = qwen::f32_fma_rn(f1[u], s_hidden[t][j + 4 + u], dot[t]);
                            }
                        }
                    }
                } else {
                    for (int32_t j = lane; j < lowrank; j += 32) {
                        const float wv = qwen::dense_fp8::fp8_e4m3_to_f32_fast(__ldg(w_ptr + j));
                        #pragma unroll
                        for (int32_t t = 0; t < MaxM; ++t) {
                            if (t >= rows) break;
                            dot[t] = qwen::f32_fma_rn(wv, s_hidden[t][j], dot[t]);
                        }
                    }
                }
                #pragma unroll
                for (int32_t t = 0; t < MaxM; ++t) {
                    if (t >= rows) break;
                    float sum = dot[t];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
                    }
                    if (lane == 0) {
                        const float w_mix = qwen::sigmoid(sum * scale);
                        const float hn = qwen::bf16_to_f32(
                            __ldg(h_normed + static_cast<int64_t>(t) * dim + up_row));
                        x_acc[t] = qwen::f32_fma_rn(w_mix, hn, x_acc[t]);
                    }
                }
            }

            if (lane == 0) {
                #pragma unroll
                for (int32_t t = 0; t < MaxM; ++t) {
                    if (t >= rows) break;
                    x_in_out[static_cast<int64_t>(t) * dim_per_stream + d] =
                        qwen::f32_to_bf16(x_acc[t] * inv_streams);
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Fast lowrank==256, streams==4, 16B-aligned HC mix up+reduce kernel.
// 192 threads (12 half-warps of 16 lanes -> 12 d-cols/CTA -> ceil(2048/12)=171 CTAs = 1 wave on 188 SMs).
// Reduces part_hidden directly into __half2 SMEM and issues concurrent uint4/scale loads across all 4 streams.
template <int32_t MaxM, int32_t SplitK>
__global__ __launch_bounds__(192) void hc_mix_up_reduce_fp8_fast256_kernel(
    const uint16_t* __restrict__ h_normed,
    const float* __restrict__ w_down_scales,
    const uint8_t* __restrict__ w_up_fp8,
    const float* __restrict__ w_up_scales,
    const float* __restrict__ part_hidden,
    const float* __restrict__ part_inj,
    uint16_t* __restrict__ x_in_out,
    float* __restrict__ inj_out,
    int32_t rows,
    int32_t dim_per_stream) {
    qwen::qwen_pdl_wait();
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __shared__ __half2 s_hidden_h2[MaxM][128];
#else
    __shared__ float s_hidden[MaxM][256];
#endif

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (blockIdx.x == 0 && inj_out != nullptr && part_inj != nullptr) {
        const int32_t total_inj = rows * 4;
        for (int32_t idx = tid; idx < total_inj; idx += 192) {
            float sum = 0.0f;
            const float* p = part_inj + static_cast<int64_t>(idx) * SplitK;
            #pragma unroll
            for (int32_t sp = 0; sp < SplitK; ++sp) sum += p[sp];
            inj_out[idx] = 2.0f * qwen::sigmoid(sum * 0.25f);
        }
    }

#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int32_t total_h2 = rows * 128;
    for (int32_t idx = tid; idx < total_h2; idx += 192) {
        const int32_t t = idx >> 7;
        const int32_t r2 = idx & 127;
        const int32_t r = r2 << 1;
        const float* p0 = part_hidden + (static_cast<int64_t>(t) * 256 + r + 0) * SplitK;
        const float* p1 = part_hidden + (static_cast<int64_t>(t) * 256 + r + 1) * SplitK;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int32_t sp = 0; sp < SplitK; ++sp) {
            s0 += p0[sp];
            s1 += p1[sp];
        }
        const float h0 = qwen::silu(s0 * __ldg(w_down_scales + r + 0) * 0.25f);
        const float h1 = qwen::silu(s1 * __ldg(w_down_scales + r + 1) * 0.25f);
        s_hidden_h2[t][r2] = __floats2half2_rn(h0 * 0.03125f, h1 * 0.03125f);
    }
#else
    const int32_t total_h = rows * 256;
    for (int32_t idx = tid; idx < total_h; idx += 192) {
        const int32_t t = idx >> 8;
        const int32_t r = idx & 255;
        float sum = 0.0f;
        const float* p = part_hidden + static_cast<int64_t>(idx) * SplitK;
        #pragma unroll
        for (int32_t sp = 0; sp < SplitK; ++sp) sum += p[sp];
        s_hidden[t][r] = qwen::silu(sum * __ldg(w_down_scales + r) * 0.25f);
    }
#endif
    __syncthreads();

    const int32_t hw = tid >> 4;
    const int32_t hlane = tid & 15;
    const int32_t d = static_cast<int32_t>(blockIdx.x) * 12 + hw;
    const bool valid_d = d < dim_per_stream;
    const int32_t j0 = hlane * 16;
    const int32_t dim = 4 * dim_per_stream;

#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int32_t j2 = hlane * 8;
    if constexpr (MaxM == 1) {
        uint4 wraw4[4];
        float sc4[4] = {};
        uint16_t hn4[4] = {};
        if (valid_d) {
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
                wraw4[s] = qwen::dense_fp8::ld_global_stream_uint4(w_up_fp8 + up_row * 256 + j0);
                sc4[s] = __ldg(w_up_scales + up_row);
                if (hlane == 0) {
                    hn4[s] = __ldg(h_normed + up_row);
                }
            }
        } else {
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) wraw4[s] = make_uint4(0u, 0u, 0u, 0u);
        }

        float x_acc = 0.0f;
        #pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            const uint32_t ww[4] = {wraw4[s].x, wraw4[s].y, wraw4[s].z, wraw4[s].w};
            __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw0), s_hidden_h2[0][j2 + 2 * q + 0], h_acc);
                h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw1), s_hidden_h2[0][j2 + 2 * q + 1], h_acc);
            }
            const float2 f2 = __half22float2(h_acc);
            float sum = (f2.x + f2.y) * 32.0f;
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
            if (valid_d && hlane == 0) {
                const float w_mix = qwen::sigmoid(sum * sc4[s]);
                x_acc = qwen::f32_fma_rn(w_mix, qwen::bf16_to_f32(hn4[s]), x_acc);
            }
        }
        if (valid_d && hlane == 0) {
            x_in_out[d] = qwen::f32_to_bf16(x_acc * 0.25f);
        }
    } else {
        float x_acc[MaxM];
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) x_acc[t] = 0.0f;

        #pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
            uint4 wraw = make_uint4(0u, 0u, 0u, 0u);
            float scale = 0.0f;
            if (valid_d) {
                wraw = qwen::dense_fp8::ld_global_stream_uint4(w_up_fp8 + up_row * 256 + j0);
                scale = __ldg(w_up_scales + up_row);
            }
            const uint32_t ww[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
            __half2 w_h2[8];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const __half2_raw hw0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] & 0xFFFFu), __NV_E4M3);
                const __half2_raw hw1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(ww[q] >> 16), __NV_E4M3);
                w_h2[2 * q + 0] = *reinterpret_cast<const __half2*>(&hw0);
                w_h2[2 * q + 1] = *reinterpret_cast<const __half2*>(&hw1);
            }
            #pragma unroll
            for (int32_t t = 0; t < MaxM; ++t) {
                float sum = 0.0f;
                if (t < rows) {
                    __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        h_acc = __hfma2(w_h2[u], s_hidden_h2[t][j2 + u], h_acc);
                    }
                    const float2 f2 = __half22float2(h_acc);
                    sum = (f2.x + f2.y) * 32.0f;
                }
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
                if (t < rows && valid_d && hlane == 0) {
                    const float w_mix = qwen::sigmoid(sum * scale);
                    const float hn = qwen::bf16_to_f32(__ldg(h_normed + static_cast<int64_t>(t) * dim + up_row));
                    x_acc[t] = qwen::f32_fma_rn(w_mix, hn, x_acc[t]);
                }
            }
        }
        if (valid_d && hlane == 0) {
            #pragma unroll
            for (int32_t t = 0; t < MaxM; ++t) {
                if (t >= rows) break;
                x_in_out[static_cast<int64_t>(t) * dim_per_stream + d] = qwen::f32_to_bf16(x_acc[t] * 0.25f);
            }
        }
    }
#else
    float x_acc[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) x_acc[t] = 0.0f;
    for (int32_t s = 0; s < 4; ++s) {
        const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
        uint4 wraw = make_uint4(0u, 0u, 0u, 0u);
        float scale = 0.0f;
        if (valid_d) {
            wraw = qwen::dense_fp8::ld_global_stream_uint4(w_up_fp8 + up_row * 256 + j0);
            scale = __ldg(w_up_scales + up_row);
        }
        const uint32_t ws[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
        float w_f[16];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float f4[4];
            qwen::dense_fp8::fp8x4_to_f32x4(ws[q], f4);
            #pragma unroll
            for (int u = 0; u < 4; ++u) w_f[q * 4 + u] = f4[u];
        }
        #pragma unroll
        for (int32_t t = 0; t < MaxM; ++t) {
            float sum = 0.0f;
            if (t < rows) {
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    sum = qwen::f32_fma_rn(w_f[u], s_hidden[t][j0 + u], sum);
                }
            }
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
            if (t < rows && valid_d && hlane == 0) {
                const float w_mix = qwen::sigmoid(sum * scale);
                const float hn = qwen::bf16_to_f32(__ldg(h_normed + static_cast<int64_t>(t) * dim + up_row));
                x_acc[t] = qwen::f32_fma_rn(w_mix, hn, x_acc[t]);
            }
        }
    }
    if (valid_d && hlane == 0) {
        #pragma unroll
        for (int32_t t = 0; t < MaxM; ++t) {
            if (t >= rows) break;
            x_in_out[static_cast<int64_t>(t) * dim_per_stream + d] = qwen::f32_to_bf16(x_acc[t] * 0.25f);
        }
    }
#endif
    qwen::qwen_pdl_trigger();
}

// Multi-row-per-CTA (4 rows/CTA, 1 row/warp) FP8 HC mix down kernel:
// Stages h_normed[rows, kChunk] ONCE into conflict-free BF16 SMEM shared across 4 warps (4x less HBM).
template <int32_t MaxM>
__global__ __launch_bounds__(128) void hc_mix_down_fp8_mr_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint8_t* __restrict__ w_down_fp8,
    const float* __restrict__ w_down_scales,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ hidden_out,
    float* __restrict__ inj_out,
    int32_t rows,
    int32_t streams,
    int32_t dim,
    int32_t lowrank) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kChunk = (MaxM <= 4) ? 2048 : ((MaxM <= 8) ? 1024 : 512);
    constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
    __shared__ __align__(16) uint16_t s_h[MaxM][kSmemRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t b = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const int32_t total_rows = lowrank + (w_inj ? streams : 0);
    const bool valid_row = b < total_rows;
    const bool is_inj = b >= lowrank;
    const int32_t out_row = is_inj ? (b - lowrank) : b;

    const uint16_t* w_bf16_row = (valid_row && is_inj) ? (w_inj + static_cast<int64_t>(out_row) * dim) : nullptr;
    const uint8_t* w_fp8_row = (valid_row && !is_inj) ? (w_down_fp8 + static_cast<int64_t>(out_row) * dim) : nullptr;
    const bool w_aligned16 = valid_row && (is_inj
        ? (((dim & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_bf16_row) & 15u) == 0u))
        : (((dim & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_fp8_row) & 15u) == 0u)));

    float acc[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) acc[t] = 0.0f;

    for (int32_t k_base = 0; k_base < dim; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, dim - k_base);
        for (int32_t t = 0; t < rows; ++t) {
            qwen::dense_fp8::stage_x_bf16_chunk<kChunk>(h_normed, s_h[t], t, k_base, k_rem, dim, tid, 128);
        }
        __syncthreads();

        if (valid_row) {
            for (int32_t step_off = 0; step_off < k_rem; step_off += 512) {
                const int32_t k_local = step_off + lane * 16;
                if (k_local >= k_rem) break;
                const int32_t k_off = k_base + k_local;
                const int32_t s_off = qwen::dense_fp8::pad136_idx(k_local);

                if (k_off + 16 <= dim && w_aligned16) {
                    float w_f[16];
                    if (is_inj) {
                        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w_bf16_row + k_off));
                        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w_bf16_row + k_off + 8));
                        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w0, *reinterpret_cast<float (*)[8]>(&w_f[0]));
                        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w1, *reinterpret_cast<float (*)[8]>(&w_f[8]));
                    } else {
                        const uint4 wraw = qwen::ld_global_evict_first_uint4(w_fp8_row + k_off);
                        const uint32_t words[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float f4[4];
                            qwen::dense_fp8::fp8x4_to_f32x4(words[q], f4);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) w_f[q * 4 + j] = f4[j];
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < MaxM; ++t) {
                        if (t >= rows) break;
                        const uint4 h0 = *reinterpret_cast<const uint4*>(&s_h[t][s_off]);
                        const uint4 h1 = *reinterpret_cast<const uint4*>(&s_h[t][s_off + 8]);
                        float h_lo[8], h_hi[8];
                        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(h0, h_lo);
                        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(h1, h_hi);
                        float psum = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            psum = qwen::f32_fma_rn(w_f[j], h_lo[j], psum);
                            psum = qwen::f32_fma_rn(w_f[j + 8], h_hi[j], psum);
                        }
                        acc[t] += psum;
                    }
                } else {
                    const int32_t rem = min(16, dim - k_off);
                    for (int32_t j = 0; j < rem; ++j) {
                        const float wv = is_inj
                            ? qwen::bf16_to_f32(__ldg(w_bf16_row + k_off + j))
                            : qwen::dense_fp8::fp8_e4m3_to_f32_fast(__ldg(w_fp8_row + k_off + j));
                        for (int32_t t = 0; t < rows; ++t) {
                            acc[t] = qwen::f32_fma_rn(wv, qwen::bf16_to_f32(s_h[t][s_off + j]), acc[t]);
                        }
                    }
                }
            }
        }
        if (k_base + kChunk < dim) {
            __syncthreads();
        }
    }

    if (valid_row) {
        const float scale = is_inj ? 1.0f : __ldg(w_down_scales + out_row);
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t >= rows) break;
            const float sum = qwen::warp_sum(acc[t]);
            if (lane == 0) {
                const float total = sum * scale;
                if (is_inj) {
                    inj_out[t * streams + out_row] = 2.0f * qwen::sigmoid(total * 0.25f);
                } else {
                    hidden_out[t * lowrank + out_row] = qwen::silu(total * 0.25f);
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void hc_mix_up_reduce_fp8_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint8_t* __restrict__ w_up_fp8,
    const float* __restrict__ w_up_scales,
    const float* __restrict__ hidden,
    uint16_t* __restrict__ x_in_out,
    int32_t rows,
    int32_t streams,
    int32_t dim_per_stream,
    int32_t lowrank) {
    qwen::qwen_pdl_wait();
    __shared__ float s_hidden[16][256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t total_h = rows * lowrank;
    for (int32_t idx = tid; idx < total_h; idx += 256) {
        const int32_t t = idx / lowrank;
        const int32_t r = idx % lowrank;
        s_hidden[t][r] = hidden[idx];
    }
    __syncthreads();

    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t d = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    if (d < dim_per_stream) {
        const int32_t dim = streams * dim_per_stream;
        float x_acc[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) x_acc[t] = 0.0f;

        for (int32_t s = 0; s < streams; ++s) {
            const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
            const uint8_t* w_ptr = w_up_fp8 + up_row * lowrank;
            const float scale = __ldg(w_up_scales + up_row);
            float dot[16];
            #pragma unroll
            for (int t = 0; t < 16; ++t) dot[t] = 0.0f;

            if ((lowrank & 7) == 0 && ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u)) {
                for (int32_t j = lane * 8; j < lowrank; j += 256) {
                    const uint2 wraw = qwen::dense_fp8::ld_global_evict_first_uint2(w_ptr + j);
                    float f0[4], f1[4];
                    qwen::dense_fp8::fp8x4_to_f32x4(wraw.x, f0);
                    qwen::dense_fp8::fp8x4_to_f32x4(wraw.y, f1);
                    for (int32_t t = 0; t < rows; ++t) {
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            dot[t] = qwen::f32_fma_rn(f0[u], s_hidden[t][j + u], dot[t]);
                            dot[t] = qwen::f32_fma_rn(f1[u], s_hidden[t][j + 4 + u], dot[t]);
                        }
                    }
                }
            } else {
                for (int32_t j = lane; j < lowrank; j += 32) {
                    const float wv = qwen::dense_fp8::fp8_e4m3_to_f32_fast(__ldg(w_ptr + j));
                    for (int32_t t = 0; t < rows; ++t) {
                        dot[t] = qwen::f32_fma_rn(wv, s_hidden[t][j], dot[t]);
                    }
                }
            }
            for (int32_t t = 0; t < rows; ++t) {
                float sum = dot[t];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
                }
                if (lane == 0) {
                    const float w_mix = qwen::sigmoid(sum * scale);
                    const float hn = qwen::bf16_to_f32(
                        h_normed[static_cast<int64_t>(t) * dim + up_row]);
                    x_acc[t] = qwen::f32_fma_rn(w_mix, hn, x_acc[t]);
                }
            }
        }

        if (lane == 0) {
            const float inv_streams = qwen::f32_div_rn(1.0f, static_cast<float>(streams));
            for (int32_t t = 0; t < rows; ++t) {
                x_in_out[static_cast<int64_t>(t) * dim_per_stream + d] =
                    qwen::f32_to_bf16(x_acc[t] * inv_streams);
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Fast Split-K NVFP4 HC-mix stage-1 kernel (mirrors hc_mix_down_fp8_splitk_kernel).
// Uses SM_120 hardware cvt.rn.f16x2.e2m1x2 + __hfma2 via nvfp4_dot16_accum at 1/2 FP8 weight traffic.
template <int32_t MaxM, int32_t SplitK>
__global__ __launch_bounds__(128) void hc_mix_down_nvfp4_splitk_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint8_t* __restrict__ w_down_fp4,
    const uint8_t* __restrict__ w_down_bs,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ part_hidden,
    float* __restrict__ part_inj,
    int32_t rows,
    int32_t streams,
    int32_t dim,
    int32_t lowrank) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kChunk = (SplitK >= 16) ? 512 : ((MaxM == 1) ? 1024 : 512);
    constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
    __shared__ __align__(16) uint16_t s_h[MaxM][kSmemRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t split = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y) * 4 + warp;
    const int32_t total_rows = lowrank + (w_inj ? streams : 0);
    const bool valid_row = b < total_rows;
    const bool is_inj = b >= lowrank;
    const int32_t out_row = is_inj ? (b - lowrank) : b;

    const int32_t k_half = dim >> 1;
    const int32_t k_blocks = dim >> 4;
    const uint16_t* w_bf16_row = (valid_row && is_inj) ? (w_inj + static_cast<int64_t>(out_row) * dim) : nullptr;
    const uint8_t* w_fp4_row = (valid_row && !is_inj) ? (w_down_fp4 + static_cast<int64_t>(out_row) * k_half) : nullptr;
    const uint8_t* w_bs_row = (valid_row && !is_inj) ? (w_down_bs + static_cast<int64_t>(out_row) * k_blocks) : nullptr;

    const int32_t k_per_split = dim / SplitK;
    const int32_t k_start = split * k_per_split;

    float acc[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) acc[t] = 0.0f;

    for (int32_t k_off_base = 0; k_off_base < k_per_split; k_off_base += kChunk) {
        const int32_t k_rem = min(kChunk, k_per_split - k_off_base);
        const int32_t k_abs_base = k_start + k_off_base;
        for (int32_t t = 0; t < rows; ++t) {
            qwen::dense_fp8::stage_x_decode_chunk<kChunk>(h_normed, s_h[t], t, k_abs_base, k_rem, dim, tid, 128);
        }
        __syncthreads();

        if (valid_row) {
            for (int32_t step_off = 0; step_off < k_rem; step_off += 512) {
                const int32_t k_local = step_off + lane * 16;
                if (k_local >= k_rem) break;
                const int32_t k_off = k_abs_base + k_local;
                const int32_t s_off = qwen::dense_fp8::pad136_idx(k_local);

                if (is_inj) {
                    const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w_bf16_row + k_off));
                    const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w_bf16_row + k_off + 8));
                    float w_f[16];
                    qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w0, *reinterpret_cast<float (*)[8]>(&w_f[0]));
                    qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w1, *reinterpret_cast<float (*)[8]>(&w_f[8]));
                    #pragma unroll
                    for (int t = 0; t < MaxM; ++t) {
                        if (t >= rows) break;
                        float psum = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            psum = qwen::f32_fma_rn(w_f[j], qwen::dense_fp8::decode_smem_x_to_f32(s_h[t][s_off + j]), psum);
                        }
                        acc[t] += psum;
                    }
                } else {
                    const int32_t kb = k_off >> 4;
                    const uint64_t packed = qwen::ld_global_evict_first_u64(w_fp4_row + (kb << 3));
                    const uint8_t bs = __ldg(w_bs_row + kb);
                    #pragma unroll
                    for (int t = 0; t < MaxM; ++t) {
                        if (t >= rows) break;
                        qwen::dense_nvfp4::nvfp4_dot16_smem(packed, bs, &s_h[t][s_off], acc[t]);
                    }
                }
            }
        }
        if (k_off_base + kChunk < k_per_split) {
            __syncthreads();
        }
    }

    if (valid_row) {
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t >= rows) break;
            const float sum = qwen::warp_sum(acc[t]);
            if (lane == 0) {
                if (is_inj) {
                    part_inj[(static_cast<int64_t>(t) * streams + out_row) * SplitK + split] = sum;
                } else {
                    part_hidden[(static_cast<int64_t>(t) * lowrank + out_row) * SplitK + split] = sum;
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Fast lowrank==256, streams==4 NVFP4 HC-mix up+reduce kernel (mirrors hc_mix_up_reduce_fp8_fast256_kernel).
// 192 threads = 12 half-warps of 16 lanes -> 12 d-cols/CTA -> 171 CTAs = 1 wave on 188 SMs at M=1.
// For MaxM > 1 (4, 8, 16), launches a 2D grid (up_blocks_256, ceil(rows / kTileM)) with kTileM = 2:
// keeps L2-hot weight reuse via __ldg across blockIdx.y CTAs (684 CTAs = 3.6 waves at M=8),
// 1 KiB SMEM, 2 FP32 accumulators (zero spills), and 4x fewer warp shuffles per CTA.
template <int32_t MaxM, int32_t SplitK>
__global__ __launch_bounds__(192) void hc_mix_up_reduce_nvfp4_fast256_kernel(
    const uint16_t* __restrict__ h_normed,
    const float* __restrict__ w_down_gs,
    const uint8_t* __restrict__ w_up_fp4,
    const uint8_t* __restrict__ w_up_bs,
    const float* __restrict__ w_up_gs,
    const float* __restrict__ part_hidden,
    const float* __restrict__ part_inj,
    uint16_t* __restrict__ x_in_out,
    float* __restrict__ inj_out,
    int32_t rows,
    int32_t dim_per_stream) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kTileM = (MaxM == 1) ? 1 : 2;
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __shared__ __half2 s_hidden_h2[kTileM][128];
#else
    __shared__ float s_hidden[kTileM][256];
#endif

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (blockIdx.x == 0 && blockIdx.y == 0 && inj_out != nullptr && part_inj != nullptr) {
        const int32_t total_inj = rows * 4;
        for (int32_t idx = tid; idx < total_inj; idx += 192) {
            float sum = 0.0f;
            const float* p = part_inj + static_cast<int64_t>(idx) * SplitK;
            #pragma unroll
            for (int32_t sp = 0; sp < SplitK; ++sp) sum += p[sp];
            inj_out[idx] = 2.0f * qwen::sigmoid(sum * 0.25f);
        }
    }

    const int32_t t_base = (MaxM == 1) ? 0 : (static_cast<int32_t>(blockIdx.y) * kTileM);
    const int32_t local_rows = (MaxM == 1) ? 1 : min(kTileM, rows - t_base);

#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int32_t total_h2 = local_rows * 128;
    for (int32_t idx = tid; idx < total_h2; idx += 192) {
        const int32_t lt = idx >> 7;
        const int32_t t = t_base + lt;
        const int32_t r2 = idx & 127;
        const int32_t r = r2 << 1;
        const float* p0 = part_hidden + (static_cast<int64_t>(t) * 256 + r + 0) * SplitK;
        const float* p1 = part_hidden + (static_cast<int64_t>(t) * 256 + r + 1) * SplitK;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int32_t sp = 0; sp < SplitK; ++sp) {
            s0 += p0[sp];
            s1 += p1[sp];
        }
        const float h0 = qwen::silu(s0 * __ldg(w_down_gs + r + 0) * 0.25f);
        const float h1 = qwen::silu(s1 * __ldg(w_down_gs + r + 1) * 0.25f);
        s_hidden_h2[lt][r2] = __floats2half2_rn(h0 * 0.03125f, h1 * 0.03125f);
    }
#else
    const int32_t total_h = local_rows * 256;
    for (int32_t idx = tid; idx < total_h; idx += 192) {
        const int32_t lt = idx >> 8;
        const int32_t t = t_base + lt;
        const int32_t r = idx & 255;
        float sum = 0.0f;
        const float* p = part_hidden + (static_cast<int64_t>(t) * 256 + r) * SplitK;
        #pragma unroll
        for (int32_t sp = 0; sp < SplitK; ++sp) sum += p[sp];
        s_hidden[lt][r] = qwen::silu(sum * __ldg(w_down_gs + r) * 0.25f);
    }
#endif
    __syncthreads();

    const int32_t hw = tid >> 4;
    const int32_t hlane = tid & 15;
    const int32_t d = static_cast<int32_t>(blockIdx.x) * 12 + hw;
    const bool valid_d = d < dim_per_stream;
    const int32_t dim = 4 * dim_per_stream;

#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int32_t j2 = hlane * 8;
    if constexpr (MaxM == 1) {
        uint64_t wraw4[4];
        uint8_t bs4[4] = {};
        float gs4[4] = {};
        uint16_t hn4[4] = {};
        if (valid_d) {
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
                wraw4[s] = qwen::ld_global_evict_first_u64(w_up_fp4 + up_row * 128 + (hlane << 3));
                bs4[s] = __ldg(w_up_bs + up_row * 16 + hlane);
                gs4[s] = __ldg(w_up_gs + up_row);
                if (hlane == 0) {
                    hn4[s] = __ldg(h_normed + up_row);
                }
            }
        } else {
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) wraw4[s] = 0ull;
        }

        float x_acc = 0.0f;
        #pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            const uint32_t w_lo = static_cast<uint32_t>(wraw4[s]);
            const uint32_t w_hi = static_cast<uint32_t>(wraw4[s] >> 32);
            uint32_t hw_reg[8];
#if QWEN_NVFP4_SM120A_HW
            asm("{\n"
                "  .reg .b8 b0, b1;\n"
                "  mov.b16 {b0, b1}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  mov.b16 {b0, b1}, %5;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b1;\n"
                "}\n"
                : "=r"(hw_reg[0]), "=r"(hw_reg[1]), "=r"(hw_reg[2]), "=r"(hw_reg[3])
                : "h"(static_cast<uint16_t>(w_lo & 0xFFFFu)), "h"(static_cast<uint16_t>(w_lo >> 16)));
            asm("{\n"
                "  .reg .b8 b0, b1;\n"
                "  mov.b16 {b0, b1}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  mov.b16 {b0, b1}, %5;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b1;\n"
                "}\n"
                : "=r"(hw_reg[4]), "=r"(hw_reg[5]), "=r"(hw_reg[6]), "=r"(hw_reg[7])
                : "h"(static_cast<uint16_t>(w_hi & 0xFFFFu)), "h"(static_cast<uint16_t>(w_hi >> 16)));
#else
            float wf[16];
            qwen_moe_nvfp4::e2m1_x8_to_f32x8(w_lo, reinterpret_cast<float (&)[8]>(wf[0]));
            qwen_moe_nvfp4::e2m1_x8_to_f32x8(w_hi, reinterpret_cast<float (&)[8]>(wf[8]));
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const __half2 h2 = __floats2half2_rn(wf[u * 2], wf[u * 2 + 1]);
                hw_reg[u] = *reinterpret_cast<const uint32_t*>(&h2);
            }
#endif
            __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw_reg[u]), s_hidden_h2[0][j2 + u], h_acc);
            }
            const float2 f2 = __half22float2(h_acc);
            float sum = (f2.x + f2.y) * (32.0f * qwen_moe_nvfp4::e4m3_to_f32(bs4[s]));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
            if (valid_d && hlane == 0) {
                const float w_mix = qwen::sigmoid(sum * gs4[s]);
                x_acc = qwen::f32_fma_rn(w_mix, qwen::bf16_to_f32(hn4[s]), x_acc);
            }
        }
        if (valid_d && hlane == 0) {
            x_in_out[d] = qwen::f32_to_bf16(x_acc * 0.25f);
        }
    } else {
        // Load w_up via L2-cached __ldg (shared across blockIdx.y CTAs) and prefetch
        // all 4 streams upfront to maximize MLP with only kTileM == 2 accumulators.
        uint64_t wraw4[4];
        uint8_t bs4[4] = {};
        float gs4[4] = {};
        uint16_t hn4[4][kTileM] = {};
        if (valid_d) {
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
                wraw4[s] = __ldg(reinterpret_cast<const uint64_t*>(w_up_fp4 + up_row * 128 + (hlane << 3)));
                bs4[s] = __ldg(w_up_bs + up_row * 16 + hlane);
                gs4[s] = __ldg(w_up_gs + up_row);
                if (hlane == 0) {
                    #pragma unroll
                    for (int32_t lt = 0; lt < kTileM; ++lt) {
                        if (lt < local_rows) {
                            hn4[s][lt] = __ldg(h_normed + static_cast<int64_t>(t_base + lt) * dim + up_row);
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int32_t s = 0; s < 4; ++s) wraw4[s] = 0ull;
        }

        float x_acc[kTileM];
        #pragma unroll
        for (int lt = 0; lt < kTileM; ++lt) x_acc[lt] = 0.0f;

        #pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            const uint32_t w_lo = static_cast<uint32_t>(wraw4[s]);
            const uint32_t w_hi = static_cast<uint32_t>(wraw4[s] >> 32);
            uint32_t hw_reg[8];
#if QWEN_NVFP4_SM120A_HW
            asm("{\n"
                "  .reg .b8 b0, b1;\n"
                "  mov.b16 {b0, b1}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  mov.b16 {b0, b1}, %5;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b1;\n"
                "}\n"
                : "=r"(hw_reg[0]), "=r"(hw_reg[1]), "=r"(hw_reg[2]), "=r"(hw_reg[3])
                : "h"(static_cast<uint16_t>(w_lo & 0xFFFFu)), "h"(static_cast<uint16_t>(w_lo >> 16)));
            asm("{\n"
                "  .reg .b8 b0, b1;\n"
                "  mov.b16 {b0, b1}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  mov.b16 {b0, b1}, %5;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b1;\n"
                "}\n"
                : "=r"(hw_reg[4]), "=r"(hw_reg[5]), "=r"(hw_reg[6]), "=r"(hw_reg[7])
                : "h"(static_cast<uint16_t>(w_hi & 0xFFFFu)), "h"(static_cast<uint16_t>(w_hi >> 16)));
#else
            float wf[16];
            qwen_moe_nvfp4::e2m1_x8_to_f32x8(w_lo, reinterpret_cast<float (&)[8]>(wf[0]));
            qwen_moe_nvfp4::e2m1_x8_to_f32x8(w_hi, reinterpret_cast<float (&)[8]>(wf[8]));
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const __half2 h2 = __floats2half2_rn(wf[u * 2], wf[u * 2 + 1]);
                hw_reg[u] = *reinterpret_cast<const uint32_t*>(&h2);
            }
#endif
            const float bscale = 32.0f * qwen_moe_nvfp4::e4m3_to_f32(bs4[s]);
            #pragma unroll
            for (int32_t lt = 0; lt < kTileM; ++lt) {
                float sum = 0.0f;
                if (lt < local_rows) {
                    __half2 h_acc = __floats2half2_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        h_acc = __hfma2(*reinterpret_cast<const __half2*>(&hw_reg[u]), s_hidden_h2[lt][j2 + u], h_acc);
                    }
                    const float2 f2 = __half22float2(h_acc);
                    sum = (f2.x + f2.y) * bscale;
                }
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
                if (valid_d && hlane == 0 && lt < local_rows) {
                    const float w_mix = qwen::sigmoid(sum * gs4[s]);
                    const float hn = qwen::bf16_to_f32(hn4[s][lt]);
                    x_acc[lt] = qwen::f32_fma_rn(w_mix, hn, x_acc[lt]);
                }
            }
        }
        if (valid_d && hlane == 0) {
            #pragma unroll
            for (int32_t lt = 0; lt < kTileM; ++lt) {
                if (lt < local_rows) {
                    x_in_out[static_cast<int64_t>(t_base + lt) * dim_per_stream + d] =
                        qwen::f32_to_bf16(x_acc[lt] * 0.25f);
                }
            }
        }
    }
#else
    const int32_t j0 = hlane * 16;
    float x_acc[kTileM];
    #pragma unroll
    for (int lt = 0; lt < kTileM; ++lt) x_acc[lt] = 0.0f;
    for (int32_t s = 0; s < 4; ++s) {
        const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
        uint64_t wraw = 0ull;
        if (valid_d) {
            if constexpr (MaxM == 1) {
                wraw = qwen::ld_global_evict_first_u64(w_up_fp4 + up_row * 128 + (hlane << 3));
            } else {
                wraw = __ldg(reinterpret_cast<const uint64_t*>(w_up_fp4 + up_row * 128 + (hlane << 3)));
            }
        }
        const float bscale = valid_d ? qwen_moe_nvfp4::e4m3_to_f32(__ldg(w_up_bs + up_row * 16 + hlane)) : 0.0f;
        const float gs = valid_d ? __ldg(w_up_gs + up_row) : 0.0f;
        float w_lo[8], w_hi[8];
        qwen_moe_nvfp4::e2m1_x8_to_f32x8(static_cast<uint32_t>(wraw), w_lo);
        qwen_moe_nvfp4::e2m1_x8_to_f32x8(static_cast<uint32_t>(wraw >> 32), w_hi);
        #pragma unroll
        for (int32_t lt = 0; lt < kTileM; ++lt) {
            float psum = 0.0f;
            if (lt < local_rows) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    psum = qwen::f32_fma_rn(w_lo[u], s_hidden[lt][j0 + u], psum);
                    psum = qwen::f32_fma_rn(w_hi[u], s_hidden[lt][j0 + 8 + u], psum);
                }
            }
            float sum = psum * bscale;
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
            if (valid_d && hlane == 0 && lt < local_rows) {
                const float w_mix = qwen::sigmoid(sum * gs);
                const float hn = qwen::bf16_to_f32(__ldg(h_normed + static_cast<int64_t>(t_base + lt) * dim + up_row));
                x_acc[lt] = qwen::f32_fma_rn(w_mix, hn, x_acc[lt]);
            }
        }
    }
    if (valid_d && hlane == 0) {
        #pragma unroll
        for (int32_t lt = 0; lt < kTileM; ++lt) {
            if (lt < local_rows) {
                x_in_out[static_cast<int64_t>(t_base + lt) * dim_per_stream + d] =
                    qwen::f32_to_bf16(x_acc[lt] * 0.25f);
            }
        }
    }
#endif
    qwen::qwen_pdl_trigger();
}

// FP16 Tensor-Core NVFP4 HC-mix stage-2 (up+reduce) kernel for MaxM > 1
// (2 <= rows <= 16, lowrank == 256, streams == 4).
// Grid: ceil(dim_per_stream / 8) CTAs (256 CTAs at dim_per_stream=2048 -> 1.36 waves
// on 188 SMs); 128 threads = 4 warps (warp s = 0..3 owns stream s for 8 output cols).
// Each CTA reads its 8-col slice of w_up_fp4 ONCE (2 chunks of 128 -> 16 FP16 TC MMAs
// per warp), computes sigmoid(dot * gs) * h_normed per stream, reduces across the 4
// streams in reused SMEM, and writes BF16 x_in_out.
// FP16-TC Split-K NVFP4 HC-mix stage-1 kernel for multi-token decode (2 <= rows <= 16).
// Grid: dim3((lowrank >> 3) + (w_inj != nullptr ? 1 : 0), SplitK) -> 132 CTAs at
// lowrank=256, SplitK=4, w_inj!=nullptr (1 single wave on 188-SM Blackwell).
// Block: 128 threads (4 warps, kWarpN=1, kWarpK=4 -> 8 lowrank cols/CTA, kBK=512).
// Dedicated CTA (blockIdx.x == (lowrank >> 3)) computes the 4 BF16 w_inj rows (1 stream/warp).
template <int32_t MaxM, int32_t SplitK>
__global__ __launch_bounds__(128) void hc_mix_down_nvfp4_tc_splitk_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint8_t* __restrict__ w_down_fp4,
    const uint8_t* __restrict__ w_down_bs,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ part_hidden,
    float* __restrict__ part_inj,
    int32_t rows,
    int32_t streams,
    int32_t dim,
    int32_t lowrank) {
    static_assert(MaxM == 4 || MaxM == 8 || MaxM == 16, "hc_mix_down_nvfp4_tc_splitk_kernel expects MaxM in {4, 8, 16}");
    static_assert(SplitK >= 1, "hc_mix_down_nvfp4_tc_splitk_kernel requires SplitK >= 1");
    constexpr int32_t kBK = 4 * 128;
    constexpr int32_t kRowStride = kBK + 8; // 520 halfs -> 16B aligned, 4 banks/row -> 0 bank conflicts
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");

    union alignas(16) SharedBuf {
        struct {
            uint16_t sA[2][MaxM][kRowStride];
            uint16_t sZero[8];
        } a;
        float s_red[4][MaxM][8];
    };
    static_assert(sizeof(SharedBuf) <= 49152, "hc_mix_down_nvfp4_tc_splitk_kernel SMEM exceeds 48 KiB");
    __shared__ SharedBuf smem;

    qwen::qwen_pdl_wait();

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n_tile = static_cast<int32_t>(blockIdx.x);
    const int32_t split = static_cast<int32_t>(blockIdx.y);
    const int32_t k_per_split = dim / SplitK;
    const int32_t k_start = split * k_per_split;
    const int32_t k_end = k_start + k_per_split;

    // Dedicated CTA per split for BF16 w_inj [streams, dim]: 1 warp per stream.
    if (n_tile == (lowrank >> 3)) {
        if (w_inj != nullptr && part_inj != nullptr) {
            const bool valid_s = (warp < streams);
            const uint16_t* w_inj_row = valid_s ? (w_inj + static_cast<int64_t>(warp) * dim) : nullptr;
            float acc_inj[MaxM];
            #pragma unroll
            for (int32_t t = 0; t < MaxM; ++t) acc_inj[t] = 0.0f;

            for (int32_t k_off_base = 0; k_off_base < k_per_split; k_off_base += kBK) {
                const int32_t k_rem = min(kBK, k_per_split - k_off_base);
                const int32_t k_abs_base = k_start + k_off_base;
                const int32_t n8 = k_rem >> 3;
                const int32_t total_u4 = rows * n8;
                for (int32_t idx = tid; idx < total_u4; idx += 128) {
                    const int32_t t = idx / n8;
                    const int32_t c8 = idx - t * n8;
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        h_normed + static_cast<int64_t>(t) * dim + k_abs_base + (c8 << 3)));
                    *reinterpret_cast<uint4*>(&smem.a.sA[0][t][c8 << 3]) = raw;
                }
                __syncthreads();

                if (valid_s) {
                    const int32_t k_local = lane * 16;
                    if (k_local < k_rem) {
                        const int32_t k_abs = k_abs_base + k_local;
                        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w_inj_row + k_abs));
                        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w_inj_row + k_abs + 8));
                        float w_f0[8], w_f1[8];
                        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w0, w_f0);
                        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w1, w_f1);
                        #pragma unroll
                        for (int32_t t = 0; t < MaxM; ++t) {
                            if (t >= rows) break;
                            const uint4 x0 = *reinterpret_cast<const uint4*>(&smem.a.sA[0][t][k_local]);
                            const uint4 x1 = *reinterpret_cast<const uint4*>(&smem.a.sA[0][t][k_local + 8]);
                            float x_f0[8], x_f1[8];
                            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(x0, x_f0);
                            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(x1, x_f1);
                            float psum = 0.0f;
                            #pragma unroll
                            for (int32_t j = 0; j < 8; ++j) {
                                psum = qwen::f32_fma_rn(w_f0[j], x_f0[j], psum);
                                psum = qwen::f32_fma_rn(w_f1[j], x_f1[j], psum);
                            }
                            acc_inj[t] += psum;
                        }
                    }
                }
                if (k_off_base + kBK < k_per_split) {
                    __syncthreads();
                }
            }

            if (valid_s) {
                #pragma unroll
                for (int32_t t = 0; t < MaxM; ++t) {
                    if (t >= rows) break;
                    const float sum = qwen::warp_sum(acc_inj[t]);
                    if (lane == 0) {
                        part_inj[(static_cast<int64_t>(t) * streams + warp) * SplitK + split] = sum;
                    }
                }
            }
        }
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t n_base = n_tile << 3;
    const int32_t nr = n_base + gid;
    const int32_t k_half = dim >> 1;
    const int32_t k_blocks = dim >> 4;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    const uint8_t* w_row_ptr = (nr < lowrank)
        ? (w_down_fp4 + static_cast<int64_t>(nr) * k_half + (tg << 4))
        : nullptr;
    const uint8_t* bs_row_ptr = (nr < lowrank)
        ? (w_down_bs + static_cast<int64_t>(nr) * k_blocks + (tg << 1))
        : nullptr;

    auto prefetch_w = [&](int32_t k_abs, uint4 (&wq)[1], uint16_t (&bsq)[1]) {
        if (k_abs < k_end && w_row_ptr != nullptr) {
            wq[0] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_row_ptr + (k_abs >> 1), pol);
            bsq[0] = __ldg(reinterpret_cast<const uint16_t*>(bs_row_ptr + (k_abs >> 4)));
        } else {
            wq[0] = make_uint4(0u, 0u, 0u, 0u);
            bsq[0] = 0u;
        }
    };

    if (tid < 8) {
        smem.a.sZero[tid] = 0u;
    }

    const int32_t num_steps = (k_per_split + kBK - 1) / kBK;
    uint4 wq_cur[1];
    uint16_t bsq_cur[1];
    qwen::dense_nvfp4::stage_x_bf16_to_f16_smem<128, kRowStride>(
        h_normed, &smem.a.sA[0][0][0], rows, k_start, min(kBK, k_per_split), dim, tid);
    prefetch_w(k_start + warp * 128, wq_cur, bsq_cur);
    __syncthreads();

    float acc[1][4];
    acc[0][0] = 0.0f;
    acc[0][1] = 0.0f;
    acc[0][2] = 0.0f;
    acc[0][3] = 0.0f;

    for (int32_t step = 0; step < num_steps; ++step) {
        const int32_t cur = step & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t k_base = k_start + step * kBK;
        const int32_t k_next = k_base + kBK;
        const bool has_next = (k_next < k_end);

        uint4 wq_nxt[1];
        uint16_t bsq_nxt[1];
        if (has_next) {
            prefetch_w(k_next + warp * 128, wq_nxt, bsq_nxt);
            qwen::dense_nvfp4::stage_x_bf16_to_f16_smem<128, kRowStride>(
                h_normed, &smem.a.sA[nxt][0][0], rows, k_next, min(kBK, k_end - k_next), dim, tid);
        }

        if (k_base + warp * 128 < k_end) {
            qwen::dense_nvfp4::nvfp4_f16tc_mma_chunk128<MaxM, 1, kRowStride>(
                &smem.a.sA[cur][0][0], smem.a.sZero, rows, warp * 128, wq_cur, bsq_cur, lane, acc);
        }

        if (has_next) {
            wq_cur[0] = wq_nxt[0];
            bsq_cur[0] = bsq_nxt[0];
            __syncthreads();
        }
    }

    __syncthreads();
    const int32_t r0 = gid;
    const int32_t r1 = gid + 8;
    const int32_t lc0 = tg << 1;
    const int32_t lc1 = lc0 + 1;
    if (r0 < MaxM) {
        smem.s_red[warp][r0][lc0] = acc[0][0];
        smem.s_red[warp][r0][lc1] = acc[0][1];
    }
    if constexpr (MaxM > 8) {
        if (r1 < MaxM) {
            smem.s_red[warp][r1][lc0] = acc[0][2];
            smem.s_red[warp][r1][lc1] = acc[0][3];
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int32_t c0 = n_base + lc0;
        const int32_t c1 = c0 + 1;
        if (r0 < rows) {
            const float s0 = smem.s_red[0][r0][lc0] + smem.s_red[1][r0][lc0] +
                             smem.s_red[2][r0][lc0] + smem.s_red[3][r0][lc0];
            const float s1 = smem.s_red[0][r0][lc1] + smem.s_red[1][r0][lc1] +
                             smem.s_red[2][r0][lc1] + smem.s_red[3][r0][lc1];
            if (c0 < lowrank) {
                part_hidden[(static_cast<int64_t>(r0) * lowrank + c0) * SplitK + split] = s0;
            }
            if (c1 < lowrank) {
                part_hidden[(static_cast<int64_t>(r0) * lowrank + c1) * SplitK + split] = s1;
            }
        }
        if constexpr (MaxM > 8) {
            if (r1 < rows) {
                const float s2 = smem.s_red[0][r1][lc0] + smem.s_red[1][r1][lc0] +
                                 smem.s_red[2][r1][lc0] + smem.s_red[3][r1][lc0];
                const float s3 = smem.s_red[0][r1][lc1] + smem.s_red[1][r1][lc1] +
                                 smem.s_red[2][r1][lc1] + smem.s_red[3][r1][lc1];
                if (c0 < lowrank) {
                    part_hidden[(static_cast<int64_t>(r1) * lowrank + c0) * SplitK + split] = s2;
                }
                if (c1 < lowrank) {
                    part_hidden[(static_cast<int64_t>(r1) * lowrank + c1) * SplitK + split] = s3;
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

template <int32_t MaxM, int32_t SplitK>
__global__ __launch_bounds__(128) void hc_mix_up_reduce_nvfp4_tc_kernel(
    const uint16_t* __restrict__ h_normed,
    const float* __restrict__ w_down_gs,
    const uint8_t* __restrict__ w_up_fp4,
    const uint8_t* __restrict__ w_up_bs,
    const float* __restrict__ w_up_gs,
    const float* __restrict__ part_hidden,
    const float* __restrict__ part_inj,
    uint16_t* __restrict__ x_in_out,
    float* __restrict__ inj_out,
    int32_t rows,
    int32_t dim_per_stream) {
    static_assert(MaxM == 4 || MaxM == 8 || MaxM == 16, "hc_mix_up_reduce_nvfp4_tc_kernel expects MaxM in {4, 8, 16}");
    constexpr int32_t kNAtoms = 2;
    constexpr int32_t kColsPerCta = kNAtoms * 8; // 16 cols/CTA -> 128 CTAs at dim_per_stream=2048 (1 wave on 188 SMs)
    constexpr int32_t kRowStride = 256 + 8; // 264 halfs -> 16B aligned, 4 banks/row -> 0 bank conflicts
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");

    union alignas(16) SharedBuf {
        struct {
            uint16_t sA[MaxM][kRowStride];
            uint16_t sZero[8];
        } a;
        float s_stream[4][MaxM][kColsPerCta];
    };
    static_assert(sizeof(SharedBuf) <= 49152, "hc_mix_up_reduce_nvfp4_tc_kernel SMEM exceeds 48 KiB");
    __shared__ SharedBuf smem;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 8) {
        smem.a.sZero[tid] = 0u;
    }

    // Issue read-only w_up_fp4/w_up_bs HBM loads before PDL wait and part_hidden reduction
    // to overlap weight latency with stage-1 tail (PDL) and stage-2 Split-K reduction.
    const int32_t s = tid >> 5;       // stream index 0..3
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;    // 0..7
    const int32_t tg = lane & 3;      // 0..3
    const int32_t d_base = static_cast<int32_t>(blockIdx.x) << 4;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    uint4 wq0[kNAtoms], wq1[kNAtoms];
    uint16_t bsq0[kNAtoms], bsq1[kNAtoms];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t d_row = d_base + a * 8 + gid;
        if (d_row < dim_per_stream) {
            const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d_row;
            const uint8_t* w_base = w_up_fp4 + up_row * 128 + (tg << 4);
            const uint8_t* bs_base = w_up_bs + up_row * 16 + (tg << 1);
            wq0[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_base, pol);
            bsq0[a] = __ldg(reinterpret_cast<const uint16_t*>(bs_base));
            wq1[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_base + 64, pol);
            bsq1[a] = __ldg(reinterpret_cast<const uint16_t*>(bs_base + 8));
        } else {
            wq0[a] = make_uint4(0u, 0u, 0u, 0u);
            wq1[a] = make_uint4(0u, 0u, 0u, 0u);
            bsq0[a] = 0u;
            bsq1[a] = 0u;
        }
    }

    qwen::qwen_pdl_wait();

    if (blockIdx.x == 0 && inj_out != nullptr && part_inj != nullptr) {
        const int32_t total_inj = rows * 4;
        for (int32_t idx = tid; idx < total_inj; idx += 128) {
            float sum = 0.0f;
            const float* p = part_inj + static_cast<int64_t>(idx) * SplitK;
            #pragma unroll
            for (int32_t sp = 0; sp < SplitK; ++sp) sum += p[sp];
            inj_out[idx] = 2.0f * qwen::sigmoid(sum * 0.25f);
        }
    }

    const int32_t total_h2 = rows * 128;
    for (int32_t idx = tid; idx < total_h2; idx += 128) {
        const int32_t t = idx >> 7;
        const int32_t r2 = idx & 127;
        const int32_t r = r2 << 1;
        const float* p0 = part_hidden + (static_cast<int64_t>(t) * 256 + r + 0) * SplitK;
        const float* p1 = part_hidden + (static_cast<int64_t>(t) * 256 + r + 1) * SplitK;
        float s0 = 0.0f, s1 = 0.0f;
        if constexpr ((SplitK & 3) == 0) {
            const float4* p0_4 = reinterpret_cast<const float4*>(p0);
            const float4* p1_4 = reinterpret_cast<const float4*>(p1);
            #pragma unroll
            for (int32_t j = 0; j < SplitK / 4; ++j) {
                const float4 v0 = __ldg(p0_4 + j);
                const float4 v1 = __ldg(p1_4 + j);
                s0 += (v0.x + v0.y) + (v0.z + v0.w);
                s1 += (v1.x + v1.y) + (v1.z + v1.w);
            }
        } else {
            #pragma unroll
            for (int32_t sp = 0; sp < SplitK; ++sp) {
                s0 += __ldg(p0 + sp);
                s1 += __ldg(p1 + sp);
            }
        }
        const float h0 = fmaxf(-65504.0f, fminf(65504.0f, qwen::silu(s0 * __ldg(w_down_gs + r + 0) * 0.25f)));
        const float h1 = fmaxf(-65504.0f, fminf(65504.0f, qwen::silu(s1 * __ldg(w_down_gs + r + 1) * 0.25f)));
        const __half2 h2 = __floats2half2_rn(h0, h1);
        uint32_t h2_bits;
        std::memcpy(&h2_bits, &h2, sizeof(h2_bits));
        *reinterpret_cast<uint32_t*>(&smem.a.sA[t][r]) = h2_bits;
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
    qwen::dense_nvfp4::nvfp4_f16tc_mma_chunk128<MaxM, kNAtoms, kRowStride>(
        &smem.a.sA[0][0], smem.a.sZero, rows, 0, wq0, bsq0, lane, acc);
    qwen::dense_nvfp4::nvfp4_f16tc_mma_chunk128<MaxM, kNAtoms, kRowStride>(
        &smem.a.sA[0][0], smem.a.sZero, rows, 128, wq1, bsq1, lane, acc);

    const int32_t dim = 4 * dim_per_stream;
    const int64_t s_off = static_cast<int64_t>(s) * dim_per_stream;
    const int32_t r0 = gid;
    const int32_t r1 = gid + 8;

    float v00[kNAtoms], v01[kNAtoms];
    float v10[kNAtoms], v11[kNAtoms];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t c0 = d_base + a * 8 + (tg << 1);
        const int32_t c1 = c0 + 1;
        const float gs0 = (c0 < dim_per_stream) ? __ldg(w_up_gs + s_off + c0) : 0.0f;
        const float gs1 = (c1 < dim_per_stream) ? __ldg(w_up_gs + s_off + c1) : 0.0f;
        v00[a] = 0.0f;
        v01[a] = 0.0f;
        v10[a] = 0.0f;
        v11[a] = 0.0f;
        if (r0 < rows) {
            if (c0 < dim_per_stream) {
                const float w_mix = qwen::sigmoid(acc[a][0] * gs0);
                const float hn = qwen::bf16_to_f32(__ldg(h_normed + static_cast<int64_t>(r0) * dim + s_off + c0));
                v00[a] = w_mix * hn;
            }
            if (c1 < dim_per_stream) {
                const float w_mix = qwen::sigmoid(acc[a][1] * gs1);
                const float hn = qwen::bf16_to_f32(__ldg(h_normed + static_cast<int64_t>(r0) * dim + s_off + c1));
                v01[a] = w_mix * hn;
            }
        }
        if constexpr (MaxM > 8) {
            if (r1 < rows) {
                if (c0 < dim_per_stream) {
                    const float w_mix = qwen::sigmoid(acc[a][2] * gs0);
                    const float hn = qwen::bf16_to_f32(__ldg(h_normed + static_cast<int64_t>(r1) * dim + s_off + c0));
                    v10[a] = w_mix * hn;
                }
                if (c1 < dim_per_stream) {
                    const float w_mix = qwen::sigmoid(acc[a][3] * gs1);
                    const float hn = qwen::bf16_to_f32(__ldg(h_normed + static_cast<int64_t>(r1) * dim + s_off + c1));
                    v11[a] = w_mix * hn;
                }
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t lc0 = a * 8 + (tg << 1);
        const int32_t lc1 = lc0 + 1;
        if (r0 < rows) {
            smem.s_stream[s][r0][lc0] = v00[a];
            smem.s_stream[s][r0][lc1] = v01[a];
        }
        if constexpr (MaxM > 8) {
            if (r1 < rows) {
                smem.s_stream[s][r1][lc0] = v10[a];
                smem.s_stream[s][r1][lc1] = v11[a];
            }
        }
    }
    __syncthreads();

    const int32_t total_out = rows * kColsPerCta;
    for (int32_t idx = tid; idx < total_out; idx += 128) {
        const int32_t t = idx >> 4;
        const int32_t col = idx & 15;
        const int32_t d = d_base + col;
        if (d < dim_per_stream) {
            const float x_acc =
                smem.s_stream[0][t][col] +
                smem.s_stream[1][t][col] +
                smem.s_stream[2][t][col] +
                smem.s_stream[3][t][col];
            x_in_out[static_cast<int64_t>(t) * dim_per_stream + d] = qwen::f32_to_bf16(x_acc * 0.25f);
        }
    }
    qwen::qwen_pdl_trigger();
}

// Optimized Split-K Turnstile NVFP4 TC HC-mix stage-1 kernel (DRAGHAENGINE_OPS_DECODE_OPT=1):
// - kNAtoms=2 (16 lowrank cols/CTA -> 16 N-tiles + 1 inj-tile = 17 x 16 = 272 CTAs)
// - SplitK=16 with kBK=512 -> 1 single K-step for dim=8192, single-buffered SMEM (8.1 KiB at MaxM=8)
//   so all 272 CTAs run concurrently in 1 wave on 188-SM Blackwell
// - Prefetches w_down_fp4/bs (and w_inj) BEFORE qwen_pdl_wait() for PDL overlap
// - Coalesced [SplitK, rows, 256] float4 writes + self-resetting per-n_tile turnstile counter:
//   the last arriving split CTA of each n_tile reduces ONLY its 16 cols from L2 (ld.global.cg),
//   applies w_down_gs * 0.25 + silu -> FP16 hidden_f16[rows, 256] (4 KiB at M=8), and resets
//   done_cnt[n_tile] = 0 (100% CUDA-graph safe for even/odd call counts).
template <int32_t MaxM, int32_t SplitK>
__global__ __launch_bounds__(128) void hc_mix_down_nvfp4_tc_turnstile_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint8_t* __restrict__ w_down_fp4,
    const uint8_t* __restrict__ w_down_bs,
    const float* __restrict__ w_down_gs,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ part_hidden,
    float* __restrict__ part_inj,
    uint16_t* __restrict__ hidden_f16,
    float* __restrict__ inj_out,
    int32_t* __restrict__ done_cnt,
    int32_t rows,
    int32_t dim) {
    static_assert(MaxM == 4 || MaxM == 8 || MaxM == 16, "hc_mix_down_nvfp4_tc_turnstile_kernel expects MaxM in {4, 8, 16}");
    static_assert(SplitK == 16, "hc_mix_down_nvfp4_tc_turnstile_kernel expects SplitK == 16");
    constexpr int32_t kNAtoms = 2;
    constexpr int32_t kColsPerCta = kNAtoms * 8; // 16
    constexpr int32_t kBK = 4 * 128;             // 512
    constexpr int32_t kRowStride = kBK + 8;      // 520 halfs (16B aligned, 0 bank conflicts)
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");

    union alignas(16) SharedBuf {
        struct {
            uint16_t sA[MaxM][kRowStride];
            uint16_t sZero[8];
        } a;
        float s_red[4][MaxM][kColsPerCta];
    };
    static_assert(sizeof(SharedBuf) <= 49152, "hc_mix_down_nvfp4_tc_turnstile_kernel SMEM exceeds 48 KiB");
    __shared__ SharedBuf smem;
    __shared__ int32_t s_is_last;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n_tile = static_cast<int32_t>(blockIdx.x);
    const int32_t split = static_cast<int32_t>(blockIdx.y);
    const int32_t k_per_split = dim / SplitK;
    const int32_t k_start = split * k_per_split;

    // Dedicated CTA per split for BF16 w_inj [4, dim]: 1 warp per stream.
    if (n_tile == 16) {
        if (w_inj != nullptr && part_inj != nullptr && inj_out != nullptr) {
            const uint16_t* w_inj_row = w_inj + static_cast<int64_t>(warp) * dim;
            const int32_t k_local = lane * 16;
            uint4 w0_pre = __ldg(reinterpret_cast<const uint4*>(w_inj_row + k_start + k_local));
            uint4 w1_pre = __ldg(reinterpret_cast<const uint4*>(w_inj_row + k_start + k_local + 8));

            qwen::qwen_pdl_wait();

            float acc_inj[MaxM];
            #pragma unroll
            for (int32_t t = 0; t < MaxM; ++t) acc_inj[t] = 0.0f;

            for (int32_t k_off_base = 0; k_off_base < k_per_split; k_off_base += kBK) {
                const int32_t k_abs_base = k_start + k_off_base;
                const int32_t total_u4 = rows * 64; // kBK / 8 = 64
                for (int32_t idx = tid; idx < total_u4; idx += 128) {
                    const int32_t t = idx >> 6;
                    const int32_t c8 = idx & 63;
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        h_normed + static_cast<int64_t>(t) * dim + k_abs_base + (c8 << 3)));
                    *reinterpret_cast<uint4*>(&smem.a.sA[t][c8 << 3]) = raw;
                }
                const uint4 w0 = (k_off_base == 0)
                    ? w0_pre
                    : __ldg(reinterpret_cast<const uint4*>(w_inj_row + k_abs_base + k_local));
                const uint4 w1 = (k_off_base == 0)
                    ? w1_pre
                    : __ldg(reinterpret_cast<const uint4*>(w_inj_row + k_abs_base + k_local + 8));
                __syncthreads();

                const float2 wf0 = make_float2(__uint_as_float(w0.x << 16), __uint_as_float(w0.x & 0xFFFF0000u));
                const float2 wf1 = make_float2(__uint_as_float(w0.y << 16), __uint_as_float(w0.y & 0xFFFF0000u));
                const float2 wf2 = make_float2(__uint_as_float(w0.z << 16), __uint_as_float(w0.z & 0xFFFF0000u));
                const float2 wf3 = make_float2(__uint_as_float(w0.w << 16), __uint_as_float(w0.w & 0xFFFF0000u));
                const float2 wf4 = make_float2(__uint_as_float(w1.x << 16), __uint_as_float(w1.x & 0xFFFF0000u));
                const float2 wf5 = make_float2(__uint_as_float(w1.y << 16), __uint_as_float(w1.y & 0xFFFF0000u));
                const float2 wf6 = make_float2(__uint_as_float(w1.z << 16), __uint_as_float(w1.z & 0xFFFF0000u));
                const float2 wf7 = make_float2(__uint_as_float(w1.w << 16), __uint_as_float(w1.w & 0xFFFF0000u));

                #pragma unroll
                for (int32_t t = 0; t < MaxM; ++t) {
                    if (t >= rows) break;
                    const uint4 x0 = *reinterpret_cast<const uint4*>(&smem.a.sA[t][k_local]);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(&smem.a.sA[t][k_local + 8]);
                    float2 ps = make_float2(0.0f, 0.0f);
                    ps = qwen::f32x2_fma(wf0, make_float2(__uint_as_float(x0.x << 16), __uint_as_float(x0.x & 0xFFFF0000u)), ps);
                    ps = qwen::f32x2_fma(wf1, make_float2(__uint_as_float(x0.y << 16), __uint_as_float(x0.y & 0xFFFF0000u)), ps);
                    ps = qwen::f32x2_fma(wf2, make_float2(__uint_as_float(x0.z << 16), __uint_as_float(x0.z & 0xFFFF0000u)), ps);
                    ps = qwen::f32x2_fma(wf3, make_float2(__uint_as_float(x0.w << 16), __uint_as_float(x0.w & 0xFFFF0000u)), ps);
                    ps = qwen::f32x2_fma(wf4, make_float2(__uint_as_float(x1.x << 16), __uint_as_float(x1.x & 0xFFFF0000u)), ps);
                    ps = qwen::f32x2_fma(wf5, make_float2(__uint_as_float(x1.y << 16), __uint_as_float(x1.y & 0xFFFF0000u)), ps);
                    ps = qwen::f32x2_fma(wf6, make_float2(__uint_as_float(x1.z << 16), __uint_as_float(x1.z & 0xFFFF0000u)), ps);
                    ps = qwen::f32x2_fma(wf7, make_float2(__uint_as_float(x1.w << 16), __uint_as_float(x1.w & 0xFFFF0000u)), ps);
                    acc_inj[t] += (ps.x + ps.y);
                }
                if (k_off_base + kBK < k_per_split) {
                    __syncthreads();
                }
            }

            const int32_t total_inj = rows * 4;
            #pragma unroll
            for (int32_t t = 0; t < MaxM; ++t) {
                if (t >= rows) break;
                const float sum = qwen::warp_sum(acc_inj[t]);
                if (lane == 0) {
                    part_inj[static_cast<int64_t>(split) * total_inj + t * 4 + warp] = sum;
                }
            }
            if (lane == 0) {
                __threadfence();
            }
            __syncthreads();
            if (tid == 0) {
                const int32_t arrived = atomicAdd(&done_cnt[16], 1) + 1;
                s_is_last = (arrived == SplitK) ? 1 : 0;
                if (arrived == SplitK) {
                    done_cnt[16] = 0;
                }
            }
            __syncthreads();
            if (s_is_last != 0) {
                __threadfence();
                if (tid < total_inj) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int32_t sp = 0; sp < SplitK; ++sp) {
                        sum += ld_f1_cg(part_inj + static_cast<int64_t>(sp) * total_inj + tid);
                    }
                    inj_out[tid] = 2.0f * qwen::sigmoid(sum * 0.25f);
                }
            }
        } else {
            qwen::qwen_pdl_wait();
        }
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t n_base = n_tile << 4;
    const int32_t k_half = dim >> 1;
    const int32_t k_blocks = dim >> 4;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    const uint8_t* w_row_ptr[kNAtoms];
    const uint8_t* bs_row_ptr[kNAtoms];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t nr = n_base + a * 8 + gid;
        w_row_ptr[a] = w_down_fp4 + static_cast<int64_t>(nr) * k_half + (tg << 4);
        bs_row_ptr[a] = w_down_bs + static_cast<int64_t>(nr) * k_blocks + (tg << 1);
    }

    auto prefetch_w = [&](int32_t k_abs, uint4 (&wq)[kNAtoms], uint16_t (&bsq)[kNAtoms]) {
        #pragma unroll
        for (int32_t a = 0; a < kNAtoms; ++a) {
            wq[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_row_ptr[a] + (k_abs >> 1), pol);
            bsq[a] = __ldg(reinterpret_cast<const uint16_t*>(bs_row_ptr[a] + (k_abs >> 4)));
        }
    };

    if (tid < 8) {
        smem.a.sZero[tid] = 0u;
    }

    // Issue read-only w_down_fp4/bs step-0 loads BEFORE qwen_pdl_wait() for PDL overlap!
    uint4 wq[kNAtoms];
    uint16_t bsq[kNAtoms];
    prefetch_w(k_start + warp * 128, wq, bsq);

    qwen::qwen_pdl_wait();

    float acc[kNAtoms][4];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        acc[a][0] = 0.0f;
        acc[a][1] = 0.0f;
        acc[a][2] = 0.0f;
        acc[a][3] = 0.0f;
    }

    for (int32_t k_off = 0; k_off < k_per_split; k_off += kBK) {
        if (k_off > 0) {
            __syncthreads();
            prefetch_w(k_start + k_off + warp * 128, wq, bsq);
        }
        qwen::dense_nvfp4::stage_x_bf16_to_f16_smem<128, kRowStride>(
            h_normed, &smem.a.sA[0][0], rows, k_start + k_off, kBK, dim, tid);
        __syncthreads();
        qwen::dense_nvfp4::nvfp4_f16tc_mma_chunk128<MaxM, kNAtoms, kRowStride>(
            &smem.a.sA[0][0], smem.a.sZero, rows, warp * 128, wq, bsq, lane, acc);
    }

    __syncthreads();
    const int32_t r0 = gid;
    const int32_t r1 = gid + 8;
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t lc0 = a * 8 + (tg << 1);
        const int32_t lc1 = lc0 + 1;
        if (r0 < MaxM) {
            smem.s_red[warp][r0][lc0] = acc[a][0];
            smem.s_red[warp][r0][lc1] = acc[a][1];
        }
        if constexpr (MaxM > 8) {
            if (r1 < MaxM) {
                smem.s_red[warp][r1][lc0] = acc[a][2];
                smem.s_red[warp][r1][lc1] = acc[a][3];
            }
        }
    }
    __syncthreads();

    const int32_t total_f4 = rows * 4;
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
        *reinterpret_cast<float4*>(
            part_hidden + (static_cast<int64_t>(split) * rows + t) * 256 + n_base + c4) = v;
        __threadfence();
    }
    __syncthreads();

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
        const int32_t total_h2 = rows * 8;
        if (tid < total_h2) {
            const int32_t t = tid >> 3;
            const int32_t c_loc = (tid & 7) << 1;
            const int32_t c_abs = n_base + c_loc;
            const float2 gs2 = __ldg(reinterpret_cast<const float2*>(w_down_gs + c_abs));
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int32_t sp = 0; sp < SplitK; ++sp) {
                const float2 p = ld_f2_cg(
                    part_hidden + (static_cast<int64_t>(sp) * rows + t) * 256 + c_abs);
                s0 += p.x;
                s1 += p.y;
            }
            const float h0 = fmaxf(-65504.0f, fminf(65504.0f, qwen::silu(s0 * gs2.x * 0.25f)));
            const float h1 = fmaxf(-65504.0f, fminf(65504.0f, qwen::silu(s1 * gs2.y * 0.25f)));
            const __half2 h2 = __floats2half2_rn(h0, h1);
            uint32_t h2_bits;
            std::memcpy(&h2_bits, &h2, sizeof(h2_bits));
            *reinterpret_cast<uint32_t*>(hidden_f16 + static_cast<int64_t>(t) * 256 + c_abs) = h2_bits;
        }
    }
    qwen::qwen_pdl_trigger();
}

// Slim NVFP4 TC HC-mix stage-2 kernel (paired with hc_mix_down_nvfp4_tc_turnstile_kernel):
// - Zero SplitK reduction, zero silu(), zero w_down_gs / inj_out work (all done once in stage-1 turnstile!)
// - Loads pre-reduced 4 KiB hidden_f16[rows, 256] in just 2 coalesced uint4 loads/thread (at M=8)
// - Non-overlapping SMEM (sA + s_stream = 6.1 KiB at M=8) eliminates 1 epilogue __syncthreads()
// - Vectorized float2 w_up_gs, uint32_t h_normed, single-SFU tanh sigmoid, and 128-bit uint4 x_in_out stores
template <int32_t MaxM>
__global__ __launch_bounds__(128) void hc_mix_up_reduce_nvfp4_tc_slim_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint8_t* __restrict__ w_up_fp4,
    const uint8_t* __restrict__ w_up_bs,
    const float* __restrict__ w_up_gs,
    const uint16_t* __restrict__ hidden_f16,
    uint16_t* __restrict__ x_in_out,
    int32_t rows,
    int32_t dim_per_stream) {
    static_assert(MaxM == 4 || MaxM == 8 || MaxM == 16, "hc_mix_up_reduce_nvfp4_tc_slim_kernel expects MaxM in {4, 8, 16}");
    constexpr int32_t kNAtoms = 2;
    constexpr int32_t kColsPerCta = kNAtoms * 8; // 16
    constexpr int32_t kRowStride = 256 + 8;      // 264 halfs (16B aligned, 0 bank conflicts)
    static_assert((kRowStride * sizeof(uint16_t)) % 16 == 0, "kRowStride must be 16B aligned");

    struct alignas(16) SharedBuf {
        uint16_t sA[MaxM][kRowStride];
        uint16_t sZero[8];
        float s_stream[4][MaxM][kColsPerCta];
    };
    static_assert(sizeof(SharedBuf) <= 49152, "hc_mix_up_reduce_nvfp4_tc_slim_kernel SMEM exceeds 48 KiB");
    __shared__ SharedBuf smem;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 8) {
        smem.sZero[tid] = 0u;
    }

    const int32_t s = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t d_base = static_cast<int32_t>(blockIdx.x) << 4;
    const int64_t s_off = static_cast<int64_t>(s) * dim_per_stream;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    // Prefetch all read-only weights (w_up_fp4, w_up_bs, w_up_gs) BEFORE PDL wait!
    uint4 wq0[kNAtoms], wq1[kNAtoms];
    uint16_t bsq0[kNAtoms], bsq1[kNAtoms];
    float2 gs2[kNAtoms];
    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t d_row = d_base + a * 8 + gid;
        if (d_row < dim_per_stream) {
            const int64_t up_row = s_off + d_row;
            const uint8_t* w_base = w_up_fp4 + up_row * 128 + (tg << 4);
            const uint8_t* bs_base = w_up_bs + up_row * 16 + (tg << 1);
            wq0[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_base, pol);
            bsq0[a] = __ldg(reinterpret_cast<const uint16_t*>(bs_base));
            wq1[a] = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w_base + 64, pol);
            bsq1[a] = __ldg(reinterpret_cast<const uint16_t*>(bs_base + 8));
        } else {
            wq0[a] = make_uint4(0u, 0u, 0u, 0u);
            wq1[a] = make_uint4(0u, 0u, 0u, 0u);
            bsq0[a] = 0u;
            bsq1[a] = 0u;
        }
        const int32_t c0 = d_base + a * 8 + (tg << 1);
        if (c0 + 1 < dim_per_stream) {
            gs2[a] = __ldg(reinterpret_cast<const float2*>(w_up_gs + s_off + c0));
        } else {
            gs2[a] = make_float2(
                (c0 < dim_per_stream) ? __ldg(w_up_gs + s_off + c0) : 0.0f,
                0.0f);
        }
    }

    qwen::qwen_pdl_wait();

    // Load pre-reduced hidden_f16[rows, 256] straight from L2 (2 uint4s/thread at M=8!).
    const int32_t total_u4 = rows * 32;
    for (int32_t idx = tid; idx < total_u4; idx += 128) {
        const int32_t t = idx >> 5;
        const int32_t c8 = idx & 31;
        const uint4 v = ld_u4_cg(hidden_f16 + static_cast<int64_t>(t) * 256 + (c8 << 3));
        *reinterpret_cast<uint4*>(&smem.sA[t][c8 << 3]) = v;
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
    qwen::dense_nvfp4::nvfp4_f16tc_mma_chunk128<MaxM, kNAtoms, kRowStride>(
        &smem.sA[0][0], smem.sZero, rows, 0, wq0, bsq0, lane, acc);
    qwen::dense_nvfp4::nvfp4_f16tc_mma_chunk128<MaxM, kNAtoms, kRowStride>(
        &smem.sA[0][0], smem.sZero, rows, 128, wq1, bsq1, lane, acc);

    // No __syncthreads() needed here because smem.s_stream does not overlap smem.sA!
    const int32_t dim = 4 * dim_per_stream;
    const int32_t r0 = gid;
    const int32_t r1 = gid + 8;

    #pragma unroll
    for (int32_t a = 0; a < kNAtoms; ++a) {
        const int32_t lc0 = a * 8 + (tg << 1);
        const int32_t lc1 = lc0 + 1;
        const int32_t c0 = d_base + lc0;
        const float gs0 = gs2[a].x;
        const float gs1 = gs2[a].y;
        if (r0 < rows) {
            if (c0 + 1 < dim_per_stream) {
                const uint32_t hn_p = *reinterpret_cast<const uint32_t*>(
                    h_normed + static_cast<int64_t>(r0) * dim + s_off + c0);
                smem.s_stream[s][r0][lc0] = fast_sigmoid_tanh_f32(acc[a][0] * gs0) * __uint_as_float(hn_p << 16);
                smem.s_stream[s][r0][lc1] = fast_sigmoid_tanh_f32(acc[a][1] * gs1) * __uint_as_float(hn_p & 0xFFFF0000u);
            } else {
                smem.s_stream[s][r0][lc0] = (c0 < dim_per_stream)
                    ? (fast_sigmoid_tanh_f32(acc[a][0] * gs0) *
                       qwen::bf16_to_f32(__ldg(h_normed + static_cast<int64_t>(r0) * dim + s_off + c0)))
                    : 0.0f;
                smem.s_stream[s][r0][lc1] = 0.0f;
            }
        }
        if constexpr (MaxM > 8) {
            if (r1 < rows) {
                if (c0 + 1 < dim_per_stream) {
                    const uint32_t hn_p = *reinterpret_cast<const uint32_t*>(
                        h_normed + static_cast<int64_t>(r1) * dim + s_off + c0);
                    smem.s_stream[s][r1][lc0] = fast_sigmoid_tanh_f32(acc[a][2] * gs0) * __uint_as_float(hn_p << 16);
                    smem.s_stream[s][r1][lc1] = fast_sigmoid_tanh_f32(acc[a][3] * gs1) * __uint_as_float(hn_p & 0xFFFF0000u);
                } else {
                    smem.s_stream[s][r1][lc0] = (c0 < dim_per_stream)
                        ? (fast_sigmoid_tanh_f32(acc[a][2] * gs0) *
                           qwen::bf16_to_f32(__ldg(h_normed + static_cast<int64_t>(r1) * dim + s_off + c0)))
                        : 0.0f;
                    smem.s_stream[s][r1][lc1] = 0.0f;
                }
            }
        }
    }
    __syncthreads();

    // Vectorized 128-bit uint4 stores of 8 BF16s per thread (16 threads total at M=8!).
    const int32_t total_u4_out = rows * 2;
    if (tid < total_u4_out) {
        const int32_t t = tid >> 1;
        const int32_t half8 = (tid & 1) << 3;
        const int32_t d0 = d_base + half8;
        if (d0 + 7 < dim_per_stream) {
            float v[8];
            #pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                const int32_t col = half8 + j;
                v[j] = ((smem.s_stream[0][t][col] + smem.s_stream[1][t][col]) +
                        (smem.s_stream[2][t][col] + smem.s_stream[3][t][col])) * 0.25f;
            }
            const uint4 out_u4 = make_uint4(
                f32x2_to_bf16x2_u32(v[0], v[1]),
                f32x2_to_bf16x2_u32(v[2], v[3]),
                f32x2_to_bf16x2_u32(v[4], v[5]),
                f32x2_to_bf16x2_u32(v[6], v[7]));
            *reinterpret_cast<uint4*>(x_in_out + static_cast<int64_t>(t) * dim_per_stream + d0) = out_u4;
        } else {
            for (int32_t j = 0; j < 8; ++j) {
                const int32_t d = d0 + j;
                if (d < dim_per_stream) {
                    const int32_t col = half8 + j;
                    const float x_acc =
                        (smem.s_stream[0][t][col] + smem.s_stream[1][t][col]) +
                        (smem.s_stream[2][t][col] + smem.s_stream[3][t][col]);
                    x_in_out[static_cast<int64_t>(t) * dim_per_stream + d] = qwen::f32_to_bf16(x_acc * 0.25f);
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

template <int32_t MaxM>
inline cudaError_t launch_hc_mix_nvfp4_tc_turnstile_tile(
    const uint16_t* hn_ptr,
    const uint8_t* w_down_fp4,
    const uint8_t* w_down_bs,
    const float* w_down_gs,
    const uint8_t* w_up_fp4,
    const uint8_t* w_up_bs,
    const float* w_up_gs,
    const uint16_t* w_inj_bf16,
    float* part_hidden,
    float* part_inj,
    uint16_t* hidden_f16,
    int32_t* done_cnt,
    uint16_t* xo_ptr,
    float* io_ptr,
    int32_t r_tile,
    int32_t dim,
    int32_t dim_per_stream,
    cudaStream_t stream) {
    constexpr int32_t kSplitK = 16;
    const dim3 down_grid(
        static_cast<unsigned int>(16 + (w_inj_bf16 != nullptr ? 1 : 0)),
        static_cast<unsigned int>(kSplitK));
    cudaError_t err = qwen::launch_with_pdl(
        hc_mix_down_nvfp4_tc_turnstile_kernel<MaxM, kSplitK>, down_grid, dim3(128), 0, stream,
        hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_inj_bf16,
        part_hidden, part_inj, hidden_f16, io_ptr, done_cnt, r_tile, dim);
    if (err != cudaSuccess) return err;
    const int32_t up_blocks = (dim_per_stream + 15) >> 4;
    return qwen::launch_with_pdl(
        hc_mix_up_reduce_nvfp4_tc_slim_kernel<MaxM>,
        dim3(static_cast<unsigned int>(up_blocks)), dim3(128), 0, stream,
        hn_ptr, w_up_fp4, w_up_bs, w_up_gs, hidden_f16, xo_ptr, r_tile, dim_per_stream);
}

template <int32_t MaxM, int32_t SplitK>
inline cudaError_t launch_hc_mix_nvfp4_splitk_tile(
    const uint16_t* hn_ptr,
    const uint8_t* w_down_fp4,
    const uint8_t* w_down_bs,
    const float* w_down_gs,
    const uint8_t* w_up_fp4,
    const uint8_t* w_up_bs,
    const float* w_up_gs,
    const uint16_t* w_inj_bf16,
    float* part_hidden,
    float* part_inj,
    uint16_t* xo_ptr,
    float* io_ptr,
    int32_t r_tile,
    int32_t streams,
    int32_t dim,
    int32_t dim_per_stream,
    int32_t lowrank,
    dim3 down_grid,
    cudaStream_t stream) {
    cudaError_t err = cudaSuccess;
    bool launched_down = false;
    if constexpr (MaxM > 1) {
        if (r_tile > 1 && lowrank == 256 && streams == 4 &&
            ((dim % (SplitK * 128)) == 0) &&
            ((reinterpret_cast<uintptr_t>(hn_ptr) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_down_fp4) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_down_bs) & 1u) == 0u) &&
            (w_inj_bf16 == nullptr || ((reinterpret_cast<uintptr_t>(w_inj_bf16) & 15u) == 0u))) {
            const dim3 down_tc_grid(
                static_cast<unsigned int>((lowrank >> 3) + (w_inj_bf16 != nullptr ? 1 : 0)),
                static_cast<unsigned int>(SplitK));
            err = qwen::launch_with_pdl(
                hc_mix_down_nvfp4_tc_splitk_kernel<MaxM, SplitK>, down_tc_grid, dim3(128), 0, stream,
                hn_ptr, w_down_fp4, w_down_bs, w_inj_bf16, part_hidden, part_inj, r_tile, streams, dim, lowrank);
            launched_down = true;
        }
    }
    if (!launched_down) {
        err = qwen::launch_with_pdl(
            hc_mix_down_nvfp4_splitk_kernel<MaxM, SplitK>, down_grid, dim3(128), 0, stream,
            hn_ptr, w_down_fp4, w_down_bs, w_inj_bf16, part_hidden, part_inj, r_tile, streams, dim, lowrank);
    }
    if (err != cudaSuccess) return err;
    if constexpr (MaxM > 1) {
        if (r_tile > 1 && lowrank == 256 && streams == 4 &&
            ((reinterpret_cast<uintptr_t>(w_up_fp4) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_up_bs) & 1u) == 0u)) {
            const int32_t up_blocks_tc = (dim_per_stream + 15) >> 4;
            return qwen::launch_with_pdl(
                hc_mix_up_reduce_nvfp4_tc_kernel<MaxM, SplitK>,
                dim3(static_cast<unsigned int>(up_blocks_tc)),
                dim3(128), 0, stream,
                hn_ptr, w_down_gs, w_up_fp4, w_up_bs, w_up_gs, part_hidden, part_inj,
                xo_ptr, io_ptr, r_tile, dim_per_stream);
        }
    }
    const int32_t up_blocks_256 = (dim_per_stream + 11) / 12;
    constexpr int32_t kUpTileM = (MaxM == 1) ? 1 : 2;
    const int32_t up_blocks_y = (MaxM == 1) ? 1 : ((r_tile + kUpTileM - 1) / kUpTileM);
    return qwen::launch_with_pdl(
        hc_mix_up_reduce_nvfp4_fast256_kernel<MaxM, SplitK>,
        dim3(static_cast<unsigned int>(up_blocks_256), static_cast<unsigned int>(up_blocks_y)),
        dim3(192), 0, stream,
        hn_ptr, w_down_gs, w_up_fp4, w_up_bs, w_up_gs, part_hidden, part_inj,
        xo_ptr, io_ptr, r_tile, dim_per_stream);
}

// NVFP4 HC-mix stage-1 clone of hc_mix_down_fp8_mr_kernel: weight operand is
// packed E2M1 (8B/16 elems) scaled per 16-elem block (E4M3) and per row (gs).
// Block partials accumulate block-scaled; row_gs applied once at the end
// (mirrors w_down_scales epilogue). w_inj branch byte-identical to FP8 kernel.
template <int32_t MaxM>
__global__ __launch_bounds__(128) void hc_mix_down_nvfp4_mr_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint8_t* __restrict__ w_down_fp4,
    const uint8_t* __restrict__ w_down_bs,
    const float* __restrict__ w_down_gs,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ hidden_out,
    float* __restrict__ inj_out,
    int32_t rows, int32_t streams, int32_t dim, int32_t lowrank) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kChunk = (MaxM <= 4) ? 2048 : ((MaxM <= 8) ? 1024 : 512);
    constexpr int32_t kSmemRowStride = (kChunk / 128) * 136;
    __shared__ __align__(16) uint16_t s_h[MaxM][kSmemRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t b = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const int32_t total_rows = lowrank + (w_inj ? streams : 0);
    const bool valid_row = b < total_rows;
    const bool is_inj = b >= lowrank;
    const int32_t out_row = is_inj ? (b - lowrank) : b;

    const uint16_t* w_bf16_row = (valid_row && is_inj) ? (w_inj + static_cast<int64_t>(out_row) * dim) : nullptr;
    const uint8_t* w_fp4_row = (valid_row && !is_inj) ? (w_down_fp4 + static_cast<int64_t>(out_row) * (dim >> 1)) : nullptr;
    const uint8_t* bs_row = (valid_row && !is_inj) ? (w_down_bs + static_cast<int64_t>(out_row) * (dim >> 4)) : nullptr;
    const bool w_aligned16 = valid_row && (is_inj
        ? (((dim & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_bf16_row) & 15u) == 0u))
        : (((dim & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_fp4_row) & 7u) == 0u)));

    float acc[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) acc[t] = 0.0f;

    for (int32_t k_base = 0; k_base < dim; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, dim - k_base);
        for (int32_t t = 0; t < rows; ++t) {
            qwen::dense_fp8::stage_x_bf16_chunk<kChunk>(h_normed, s_h[t], t, k_base, k_rem, dim, tid, 128);
        }
        __syncthreads();

        if (valid_row) {
            for (int32_t step_off = 0; step_off < k_rem; step_off += 512) {
                const int32_t k_local = step_off + lane * 16;
                if (k_local >= k_rem) break;
                const int32_t k_off = k_base + k_local;
                const int32_t s_off = qwen::dense_fp8::pad136_idx(k_local);

                if (k_off + 16 <= dim && w_aligned16) {
                    float w_f[16];
                    if (is_inj) {
                        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w_bf16_row + k_off));
                        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w_bf16_row + k_off + 8));
                        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w0, *reinterpret_cast<float (*)[8]>(&w_f[0]));
                        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(w1, *reinterpret_cast<float (*)[8]>(&w_f[8]));
                        #pragma unroll
                        for (int t = 0; t < MaxM; ++t) {
                            if (t >= rows) break;
                            const uint4 h0 = *reinterpret_cast<const uint4*>(&s_h[t][s_off]);
                            const uint4 h1 = *reinterpret_cast<const uint4*>(&s_h[t][s_off + 8]);
                            float h_lo[8], h_hi[8];
                            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(h0, h_lo);
                            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(h1, h_hi);
                            float psum = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                psum = qwen::f32_fma_rn(w_f[j], h_lo[j], psum);
                                psum = qwen::f32_fma_rn(w_f[j + 8], h_hi[j], psum);
                            }
                            acc[t] += psum;
                        }
                    } else {
                        const uint64_t packed = qwen::ld_global_evict_first_u64(w_fp4_row + (k_off >> 1));
                        const float sf = qwen_moe_nvfp4::e4m3_to_f32(__ldg(bs_row + (k_off >> 4)));
                        float w_lo[8], w_hi[8];
                        qwen_moe_nvfp4::e2m1_x8_to_f32x8(static_cast<uint32_t>(packed), w_lo);
                        qwen_moe_nvfp4::e2m1_x8_to_f32x8(static_cast<uint32_t>(packed >> 32), w_hi);
                        #pragma unroll
                        for (int t = 0; t < MaxM; ++t) {
                            if (t >= rows) break;
                            const uint4 h0 = *reinterpret_cast<const uint4*>(&s_h[t][s_off]);
                            const uint4 h1 = *reinterpret_cast<const uint4*>(&s_h[t][s_off + 8]);
                            float h_lo[8], h_hi[8];
                            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(h0, h_lo);
                            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(h1, h_hi);
                            float psum = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                psum = qwen::f32_fma_rn(w_lo[j], h_lo[j], psum);
                                psum = qwen::f32_fma_rn(w_hi[j], h_hi[j], psum);
                            }
                            acc[t] = qwen::f32_fma_rn(psum, sf, acc[t]);
                        }
                    }
                } else {
                    const int32_t rem = min(16, dim - k_off);
                    for (int32_t j = 0; j < rem; ++j) {
                        const int32_t kk = k_off + j;
                        float wv;
                        if (is_inj) {
                            wv = qwen::bf16_to_f32(__ldg(w_bf16_row + kk));
                        } else {
                            const uint8_t byte = __ldg(w_fp4_row + (kk >> 1));
                            const uint32_t word = static_cast<uint32_t>(byte) |
                                (static_cast<uint32_t>(byte) << 8) |
                                (static_cast<uint32_t>(byte) << 16) |
                                (static_cast<uint32_t>(byte) << 24);
                            float pair[8];
                            qwen_moe_nvfp4::e2m1_x8_to_f32x8(word, pair);
                            wv = pair[kk & 1] * qwen_moe_nvfp4::e4m3_to_f32(__ldg(bs_row + (kk >> 4)));
                        }
                        for (int32_t t = 0; t < rows; ++t) {
                            acc[t] = qwen::f32_fma_rn(wv, qwen::bf16_to_f32(s_h[t][s_off + j]), acc[t]);
                        }
                    }
                }
            }
        }
        if (k_base + kChunk < dim) __syncthreads();
    }

    if (valid_row) {
        const float scale = is_inj ? 1.0f : __ldg(w_down_gs + out_row);
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t >= rows) break;
            const float sum = qwen::warp_sum(acc[t]);
            if (lane == 0) {
                const float total = sum * scale;
                if (is_inj) inj_out[t * streams + out_row] = 2.0f * qwen::sigmoid(total * 0.25f);
                else hidden_out[t * lowrank + out_row] = qwen::silu(total * 0.25f);
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// NVFP4 HC-mix stage-2 clone of hc_mix_up_reduce_fp8_kernel. Stage-1 output
// (hidden) already carries down row_gs; here each 16-elem block contributes
// psum * block_scale and the dot is scaled by up row_gs before sigmoid.
__global__ __launch_bounds__(256) void hc_mix_up_reduce_nvfp4_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint8_t* __restrict__ w_up_fp4,
    const uint8_t* __restrict__ w_up_bs,
    const float* __restrict__ w_up_gs,
    const float* __restrict__ hidden,
    uint16_t* __restrict__ x_in_out,
    int32_t rows, int32_t streams, int32_t dim_per_stream, int32_t lowrank) {
    qwen::qwen_pdl_wait();
    __shared__ float s_hidden[16][256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t total_h = rows * lowrank;
    for (int32_t idx = tid; idx < total_h; idx += 256) {
        const int32_t t = idx / lowrank;
        const int32_t r = idx % lowrank;
        s_hidden[t][r] = hidden[idx];
    }
    __syncthreads();

    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t d = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    if (d < dim_per_stream) {
        const int32_t dim = streams * dim_per_stream;
        const int32_t k_half = lowrank >> 1;
        const int32_t k_blocks = lowrank >> 4;
        float x_acc[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) x_acc[t] = 0.0f;

        for (int32_t s = 0; s < streams; ++s) {
            const int64_t up_row = static_cast<int64_t>(s) * dim_per_stream + d;
            const uint8_t* w_ptr = w_up_fp4 + up_row * k_half;
            const uint8_t* bs_ptr = w_up_bs + up_row * k_blocks;
            const float gs = __ldg(w_up_gs + up_row);
            float dot[16];
            #pragma unroll
            for (int t = 0; t < 16; ++t) dot[t] = 0.0f;

            if (((lowrank & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u)) {
                for (int32_t j = lane * 16; j < lowrank; j += 512) {
                    const int32_t kb = j >> 4;
                    const uint64_t packed = qwen::ld_global_evict_first_u64(w_ptr + (kb << 3));
                    const float sf = qwen_moe_nvfp4::e4m3_to_f32(__ldg(bs_ptr + kb));
                    float w_lo[8], w_hi[8];
                    qwen_moe_nvfp4::e2m1_x8_to_f32x8(static_cast<uint32_t>(packed), w_lo);
                    qwen_moe_nvfp4::e2m1_x8_to_f32x8(static_cast<uint32_t>(packed >> 32), w_hi);
                    for (int32_t t = 0; t < rows; ++t) {
                        float psum = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            psum = qwen::f32_fma_rn(w_lo[u], s_hidden[t][j + u], psum);
                            psum = qwen::f32_fma_rn(w_hi[u], s_hidden[t][j + 8 + u], psum);
                        }
                        dot[t] = qwen::f32_fma_rn(psum, sf, dot[t]);
                    }
                }
            } else {
                for (int32_t j = lane; j < lowrank; j += 32) {
                    const uint8_t byte = __ldg(w_ptr + (j >> 1));
                    const uint32_t word = static_cast<uint32_t>(byte) |
                        (static_cast<uint32_t>(byte) << 8) |
                        (static_cast<uint32_t>(byte) << 16) |
                        (static_cast<uint32_t>(byte) << 24);
                    float pair[8];
                    qwen_moe_nvfp4::e2m1_x8_to_f32x8(word, pair);
                    const float wv = pair[j & 1] *
                        qwen_moe_nvfp4::e4m3_to_f32(__ldg(bs_ptr + (j >> 4)));
                    for (int32_t t = 0; t < rows; ++t) {
                        dot[t] = qwen::f32_fma_rn(wv, s_hidden[t][j], dot[t]);
                    }
                }
            }
            for (int32_t t = 0; t < rows; ++t) {
                float sum = dot[t];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
                if (lane == 0) {
                    const float w_mix = qwen::sigmoid(sum * gs);
                    const float hn = qwen::bf16_to_f32(h_normed[static_cast<int64_t>(t) * dim + up_row]);
                    x_acc[t] = qwen::f32_fma_rn(w_mix, hn, x_acc[t]);
                }
            }
        }

        if (lane == 0) {
            const float inv_streams = qwen::f32_div_rn(1.0f, static_cast<float>(streams));
            for (int32_t t = 0; t < rows; ++t) {
                x_in_out[static_cast<int64_t>(t) * dim_per_stream + d] =
                    qwen::f32_to_bf16(x_acc[t] * inv_streams);
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void embed_to_hc_streams_i32_kernel(
    const uint16_t* __restrict__ embedding,
    const int32_t* __restrict__ token_ids,
    uint16_t* __restrict__ hc_hidden_out,
    int32_t hc_count,
    int32_t hidden_size,
    int32_t vocab_size) {
    qwen::qwen_pdl_wait();
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t raw_id = token_ids[tok];
    const int32_t id = (raw_id >= 0 && raw_id < vocab_size) ? raw_id : 0;
    const uint16_t* src = embedding + static_cast<int64_t>(id) * hidden_size;
    const int64_t base_dst = static_cast<int64_t>(tok) * hc_count * hidden_size;
    const bool vec8 = ((hidden_size & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(hc_hidden_out)) & 15u) == 0u);
    if (vec8) {
        const int32_t n8 = hidden_size >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (int32_t c = tid; c < n8; c += 256) {
            const uint4 v = __ldg(s4 + c);
            for (int32_t s = 0; s < hc_count; ++s) {
                uint4* d4 = reinterpret_cast<uint4*>(hc_hidden_out + base_dst + static_cast<int64_t>(s) * hidden_size);
                d4[c] = v;
            }
        }
    } else {
        for (int32_t c = tid; c < hidden_size; c += 256) {
            const uint16_t v = __ldg(src + c);
            for (int32_t s = 0; s < hc_count; ++s) {
                hc_hidden_out[base_dst + static_cast<int64_t>(s) * hidden_size + c] = v;
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(128) void build_leading_rope_i32_kernel(
    const int32_t* __restrict__ positions,
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int32_t rotary_dim,
    float rope_theta) {
    qwen::qwen_pdl_wait();
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int32_t j = static_cast<int32_t>(threadIdx.x);
    const int32_t half = rotary_dim >> 1;
    if (j < half) {
        const float pos = static_cast<float>(positions[tok]);
        const float inv_freq = __powf(rope_theta, -2.0f * static_cast<float>(j) / static_cast<float>(rotary_dim));
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        const int64_t off = static_cast<int64_t>(tok) * half + j;
        cos_out[off] = c;
        sin_out[off] = s;
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void ple_dequant_scale_kernel(
    const uint8_t* __restrict__ fp8_in,
    const uint16_t* __restrict__ weight_scale_bf16,
    uint16_t* __restrict__ bf16_out,
    int64_t num_elems) {
    qwen::qwen_pdl_wait();
    const float scale = qwen::bf16_to_f32(weight_scale_bf16[0]);
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t vec_count = num_elems >> 4;
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(fp8_in) | reinterpret_cast<uintptr_t>(bf16_out)) & 15u) == 0u);

    if (aligned16) {
        uint4* dst4 = reinterpret_cast<uint4*>(bf16_out);
        const uint4* src4 = reinterpret_cast<const uint4*>(fp8_in);
        for (int64_t v = tid; v < vec_count; v += stride) {
            const uint4 packed = src4[v];
            uint4 out_lo, out_hi;
            sm120_attn::dequant_fp8x16_to_bf16x16(packed, scale, out_lo, out_hi);
            dst4[v * 2 + 0] = out_lo;
            dst4[v * 2 + 1] = out_hi;
        }
        if (tid < (num_elems & 15)) {
            const int64_t i = (vec_count << 4) + tid;
            bf16_out[i] = qwen::f32_to_bf16(qwen::fp8_e4m3_to_f32(fp8_in[i]) * scale);
        }
    } else {
        for (int64_t i = tid; i < num_elems; i += stride) {
            bf16_out[i] = qwen::f32_to_bf16(qwen::fp8_e4m3_to_f32(fp8_in[i]) * scale);
        }
    }
    qwen::qwen_pdl_trigger();
}

__device__ __forceinline__ float ple_nf4_codebook_f32(uint32_t code) {
    // Standard bitsandbytes NF4 codebook, ascending; zero at index 7.
    switch (code) {
        case 0: return -1.0f;
        case 1: return -0.6961928009986877f;
        case 2: return -0.5250730514526367f;
        case 3: return -0.39491748809814453f;
        case 4: return -0.28444138145358365f;
        case 5: return -0.18477343022823334f;
        case 6: return -0.09105003625154495f;
        case 7: return 0.0f;
        case 8: return 0.07958029955625534f;
        case 9: return 0.16093020141124725f;
        case 10: return 0.24611230194568634f;
        case 11: return 0.33791524171829224f;
        case 12: return 0.44070982933044434f;
        case 13: return 0.5626170039176941f;
        case 14: return 0.7229568362236023f;
        default: return 1.0f;
    }
}

__global__ __launch_bounds__(256) void ple_dequant_nf4_kernel(
    const uint8_t* __restrict__ packed_nf4,
    const uint16_t* __restrict__ block_scales_f16,
    const uint16_t* __restrict__ channel_scales_f16,
    uint16_t* __restrict__ bf16_out,
    int32_t cols) {
    qwen::qwen_pdl_wait();
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t packed_stride = (static_cast<int64_t>(cols) + 1) >> 1;
    const int64_t blocks_per_row = (static_cast<int64_t>(cols) + 31) >> 5;
    const uint8_t* packed_row = packed_nf4 + row * packed_stride;
    const uint16_t* block_row = block_scales_f16 + row * blocks_per_row;
    uint16_t* out_row = bf16_out + row * static_cast<int64_t>(cols);
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    // One thread per packed byte: cols 2p (low nibble) and 2p+1 (high nibble)
    // always share a block-32 scale, and the high element is dropped on odd tails.
    for (int64_t p = tid; p < packed_stride; p += blockDim.x) {
        const int64_t col0 = p << 1;
        const float block_scale = __half2float(
            __ushort_as_half(__ldg(block_row + (col0 >> 5))));
        const uint32_t packed = static_cast<uint32_t>(__ldg(packed_row + p));
        const float lo = ple_nf4_codebook_f32(packed & 0xFu) * block_scale *
            __half2float(__ushort_as_half(__ldg(channel_scales_f16 + col0)));
        out_row[col0] = qwen::f32_to_bf16(lo);
        const int64_t col1 = col0 + 1;
        if (col1 < cols) {
            const float hi = ple_nf4_codebook_f32(packed >> 4) * block_scale *
                __half2float(__ushort_as_half(__ldg(channel_scales_f16 + col1)));
            out_row[col1] = qwen::f32_to_bf16(hi);
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void ple_dequant_nf4_interleaved_kernel(
    const uint8_t* __restrict__ interleaved_rows,
    const uint16_t* __restrict__ channel_scales_f16,
    const float* __restrict__ codebook_f32,
    uint16_t* __restrict__ bf16_out,
    int32_t cols) {
    qwen::qwen_pdl_wait();
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) {
        s_lut[threadIdx.x] = codebook_f32
            ? __ldg(codebook_f32 + threadIdx.x)
            : ple_nf4_codebook_f32(static_cast<uint32_t>(threadIdx.x));
    }
    __syncthreads();

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t packed_stride = (static_cast<int64_t>(cols) + 1) >> 1;
    const int64_t scale_off = (packed_stride + 1) & ~static_cast<int64_t>(1);
    const int64_t blocks_per_row = (static_cast<int64_t>(cols) + 31) >> 5;
    const int64_t row_stride = scale_off + (blocks_per_row << 1);
    const uint8_t* row_ptr = interleaved_rows + row * row_stride;
    const uint16_t* block_row = reinterpret_cast<const uint16_t*>(row_ptr + scale_off);
    uint16_t* out_row = bf16_out + row * static_cast<int64_t>(cols);
    const int64_t tid = static_cast<int64_t>(threadIdx.x);

    const bool even_aligned = ((cols & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_row) & 3u) == 0u);
    if (even_aligned) {
        uint32_t* out_row2 = reinterpret_cast<uint32_t*>(out_row);
        for (int64_t p = tid; p < packed_stride; p += blockDim.x) {
            const int64_t col0 = p << 1;
            const float block_scale = __half2float(
                __ushort_as_half(__ldg(block_row + (col0 >> 5))));
            const uint32_t packed = static_cast<uint32_t>(__ldg(row_ptr + p));
            const float lo = (s_lut[packed & 0xFu] * block_scale) *
                __half2float(__ushort_as_half(__ldg(channel_scales_f16 + col0)));
            const float hi = (s_lut[packed >> 4] * block_scale) *
                __half2float(__ushort_as_half(__ldg(channel_scales_f16 + col0 + 1)));
            const uint32_t lo_b = static_cast<uint32_t>(qwen::f32_to_bf16(lo));
            const uint32_t hi_b = static_cast<uint32_t>(qwen::f32_to_bf16(hi));
            out_row2[p] = lo_b | (hi_b << 16);
        }
    } else {
        for (int64_t p = tid; p < packed_stride; p += blockDim.x) {
            const int64_t col0 = p << 1;
            const float block_scale = __half2float(
                __ushort_as_half(__ldg(block_row + (col0 >> 5))));
            const uint32_t packed = static_cast<uint32_t>(__ldg(row_ptr + p));
            const float lo = (s_lut[packed & 0xFu] * block_scale) *
                __half2float(__ushort_as_half(__ldg(channel_scales_f16 + col0)));
            out_row[col0] = qwen::f32_to_bf16(lo);
            const int64_t col1 = col0 + 1;
            if (col1 < cols) {
                const float hi = (s_lut[packed >> 4] * block_scale) *
                    __half2float(__ushort_as_half(__ldg(channel_scales_f16 + col1)));
                out_row[col1] = qwen::f32_to_bf16(hi);
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(128) void apply_leading_mrope_bf16_kernel(
    const uint16_t* __restrict__ in,
    uint16_t* __restrict__ out,
    const float* __restrict__ cos_ptr,
    const float* __restrict__ sin_ptr,
    int32_t heads,
    int32_t head_dim,
    int32_t rotary_dim) {
    qwen::qwen_pdl_wait();
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int32_t half = rotary_dim >> 1;
    const int64_t base = (static_cast<int64_t>(row) * heads + head) * head_dim;
    const float* c_row = cos_ptr + static_cast<int64_t>(row) * half;
    const float* s_row = sin_ptr + static_cast<int64_t>(row) * half;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    for (int32_t i = tid; i < half; i += 128) {
        const float a = qwen::bf16_to_f32(in[base + i]);
        const float b = qwen::bf16_to_f32(in[base + half + i]);
        const float c = c_row[i];
        const float s = s_row[i];
        out[base + i] = qwen::f32_to_bf16(qwen::f32_fma_rn(a, c, -b * s));
        out[base + half + i] = qwen::f32_to_bf16(qwen::f32_fma_rn(a, s, b * c));
    }
    if (out != in) {
        for (int32_t d = rotary_dim + tid; d < head_dim; d += 128) {
            out[base + d] = in[base + d];
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void gather_rows_bf16_kernel(
    const uint16_t* __restrict__ src,
    const int64_t* __restrict__ indices,
    uint16_t* __restrict__ dst,
    int32_t out_rows,
    int32_t cols,
    int32_t src_rows) {
    qwen::qwen_pdl_wait();
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r < out_rows) {
        __shared__ int64_t s_src_r;
        if (threadIdx.x == 0) s_src_r = indices[r];
        __syncthreads();
        const int64_t src_r = s_src_r;
        const bool valid = (src_r >= 0 && src_r < static_cast<int64_t>(src_rows));
        uint16_t* dst_row = dst + static_cast<int64_t>(r) * cols;
        const uint16_t* src_row = valid ? (src + src_r * cols) : nullptr;
        const int32_t tid = static_cast<int32_t>(threadIdx.x);

        if ((cols & 15) == 0 &&
            (((reinterpret_cast<uintptr_t>(dst_row) | reinterpret_cast<uintptr_t>(src_row)) & 31u) == 0u)) {
            const int32_t n16 = cols >> 4;
            if (valid) {
                for (int32_t c = tid; c < n16; c += 256) {
                    qwen::st_global_v4_u64(dst_row + c * 16, qwen::ld_global_v4_u64(src_row + c * 16));
                }
            } else {
                const qwen::U64x4 z{0ull, 0ull, 0ull, 0ull};
                for (int32_t c = tid; c < n16; c += 256) {
                    qwen::st_global_v4_u64(dst_row + c * 16, z);
                }
            }
        } else if ((cols & 7) == 0 &&
            (((reinterpret_cast<uintptr_t>(dst_row) | reinterpret_cast<uintptr_t>(src_row)) & 15u) == 0u)) {
            const int32_t n8 = cols >> 3;
            uint4* d4 = reinterpret_cast<uint4*>(dst_row);
            if (valid) {
                const uint4* s4 = reinterpret_cast<const uint4*>(src_row);
                for (int32_t c = tid; c < n8; c += 256) d4[c] = s4[c];
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                for (int32_t c = tid; c < n8; c += 256) d4[c] = z;
            }
        } else if (valid) {
            for (int32_t c = tid; c < cols; c += 256) dst_row[c] = src_row[c];
        } else {
            for (int32_t c = tid; c < cols; c += 256) dst_row[c] = 0u;
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void greedy_argmax_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t num_rows,
    int32_t vocab_size) {
    qwen::qwen_pdl_wait();
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r < num_rows) {
        const int32_t tid = static_cast<int32_t>(threadIdx.x);
        const float* row = logits + static_cast<int64_t>(r) * vocab_size;
        float best_v = -INFINITY;
        int32_t best_i = vocab_size;
        for (int32_t c = tid; c < vocab_size; c += 256) {
            const float v = row[c];
            if (best_i >= vocab_size || v > best_v || (v == best_v && c < best_i)) {
                best_v = v;
                best_i = c;
            }
        }
        const int32_t lane = tid & 31;
        const int32_t warp = tid >> 5;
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

__global__ __launch_bounds__(512) void sample_top_k_top_p_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ temperatures,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const int32_t* __restrict__ suppress_eos,
    const float* __restrict__ uniforms,
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ out_overflow,
    int32_t num_rows,
    int32_t vocab_size) {
    qwen::qwen_pdl_wait();
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= num_rows) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const float* row = logits + static_cast<int64_t>(r) * vocab_size;
    const float temp = temperatures[r];
    const float top_p = top_ps[r];
    const int32_t top_k = top_ks[r];
    const int32_t eos_id = suppress_eos[r];
    const float u_raw = uniforms[r];

    auto load_val = [&](int32_t c) -> float {
        if (c == eos_id) return -INFINITY;
        const float v = __ldg(row + c);
        return isnan(v) ? -INFINITY : v;
    };

    __shared__ float s_warp_max[16];
    __shared__ int32_t s_warp_idx[16];
    __shared__ float s_warp_sum[16];
    __shared__ uint32_t s_hist[2048];
    __shared__ float s_prob_hist[2048];
    __shared__ float s_cand_val[512];
    __shared__ int32_t s_cand_id[512];
    __shared__ float s_max_val;
    __shared__ int32_t s_max_idx;
    __shared__ float s_total_exp;
    __shared__ int32_t s_cutoff_bin;
    __shared__ uint32_t s_total_cand;
    __shared__ uint32_t s_cand_cnt;

    // Pass 1: exact row max + argmax
    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    for (int32_t c = tid; c < vocab_size; c += 512) {
        const float v = load_val(c);
        if (best_i >= vocab_size || v > best_v || (v == best_v && c < best_i)) {
            best_v = v;
            best_i = c;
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
    if (lane == 0) {
        s_warp_max[warp] = best_v;
        s_warp_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 16) ? s_warp_max[lane] : -INFINITY;
        int32_t wi = (lane < 16) ? s_warp_idx[lane] : vocab_size;
        #pragma unroll
        for (int32_t off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (oi < vocab_size && (wi >= vocab_size || ov > wv || (ov == wv && oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            s_max_val = wv;
            s_max_idx = (wi < vocab_size) ? wi : 0;
        }
    }
    __syncthreads();

    const float max_val = s_max_val;
    if (temp <= 1e-5f || top_k == 1 || !isfinite(max_val)) {
        if (tid == 0) out_ids[r] = s_max_idx;
        qwen::qwen_pdl_trigger();
        return;
    }
    if (top_k > 512) {
        if (tid == 0) atomicExch(out_overflow, 1);
        qwen::qwen_pdl_trigger();
        return;
    }

    // Pass 2: 2048-bin histogram of d = max_val - val (bin width = 0.03125)
    #pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
        s_hist[tid + i * 512] = 0u;
        s_prob_hist[tid + i * 512] = 0.0f;
    }
    __syncthreads();

    const float inv_temp = 1.0f / temp;
    const bool use_topk = (top_k > 0);
    float local_sum_exp = 0.0f;
    for (int32_t c = tid; c < vocab_size; c += 512) {
        const float v = load_val(c);
        if (!isfinite(v)) continue;
        const float d = max_val - v;
        const int32_t bin = (d <= 0.0f) ? 0 : min(2047, 1 + static_cast<int32_t>(d * 32.0f));
        atomicAdd(&s_hist[bin], 1u);
        if (!use_topk) {
            const float e = expf((v - max_val) * inv_temp);
            local_sum_exp += e;
            atomicAdd(&s_prob_hist[bin], e);
        }
    }
    if (!use_topk) {
        #pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            local_sum_exp += __shfl_down_sync(0xFFFFFFFFu, local_sum_exp, off);
        }
        if (lane == 0) s_warp_sum[warp] = local_sum_exp;
    }
    __syncthreads();

    if (tid == 0) {
        float total_e = 0.0f;
        if (!use_topk) {
            #pragma unroll
            for (int32_t w = 0; w < 16; ++w) total_e += s_warp_sum[w];
        }
        s_total_exp = total_e;
        if (use_topk) {
            uint32_t cnt = 0u;
            int32_t cutoff = 2047;
            for (int32_t b = 0; b < 2048; ++b) {
                cnt += s_hist[b];
                if (cnt >= static_cast<uint32_t>(top_k)) {
                    cutoff = b;
                    break;
                }
            }
            s_cutoff_bin = cutoff;
            s_total_cand = cnt;
        } else {
            const float target = fminf(fmaxf(top_p, 1e-7f), 1.0f) * total_e;
            float mass = 0.0f;
            uint32_t cnt = 0u;
            int32_t cutoff = 2047;
            for (int32_t b = 0; b < 2048; ++b) {
                mass += s_prob_hist[b];
                cnt += s_hist[b];
                if (mass >= target) {
                    cutoff = b;
                    break;
                }
            }
            s_cutoff_bin = cutoff;
            s_total_cand = cnt;
        }
        s_cand_cnt = 0u;
    }
    __syncthreads();

    const uint32_t total_cand = s_total_cand;
    if (total_cand == 0u) {
        if (tid == 0) out_ids[r] = s_max_idx;
        qwen::qwen_pdl_trigger();
        return;
    }
    if (total_cand > 512u) {
        if (tid == 0) atomicExch(out_overflow, 1);
        qwen::qwen_pdl_trigger();
        return;
    }

    // Pass 3: collect candidates with bin <= cutoff_bin into SMEM
    const int32_t cutoff_bin = s_cutoff_bin;
    for (int32_t c = tid; c < vocab_size; c += 512) {
        const float v = load_val(c);
        if (!isfinite(v)) continue;
        const float d = max_val - v;
        const int32_t bin = (d <= 0.0f) ? 0 : min(2047, 1 + static_cast<int32_t>(d * 32.0f));
        if (bin <= cutoff_bin) {
            const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
            if (pos < 512u) {
                s_cand_val[pos] = v;
                s_cand_id[pos] = c;
            }
        }
    }
    __syncthreads();

    const uint32_t n_cand = min(s_cand_cnt, 512u);
    if (tid >= static_cast<int32_t>(n_cand)) {
        s_cand_val[tid] = -INFINITY;
        s_cand_id[tid] = INT_MAX;
    }
    __syncthreads();

    // Parallel 512-element bitonic sort: descending by val, ascending by id on ties
    for (int32_t k = 2; k <= 512; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            const int32_t ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = ((tid & k) == 0);
                const float va = s_cand_val[tid];
                const int32_t ia = s_cand_id[tid];
                const float vb = s_cand_val[ixj];
                const int32_t ib = s_cand_id[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (asc ? (!a_better) : a_better) {
                    s_cand_val[tid] = vb;
                    s_cand_id[tid] = ib;
                    s_cand_val[ixj] = va;
                    s_cand_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int32_t n = use_topk ? min(static_cast<int32_t>(n_cand), top_k) : static_cast<int32_t>(n_cand);
        if (n <= 0) {
            out_ids[r] = s_max_idx;
        } else {
            const float top0 = s_cand_val[0];
            float denom = 0.0f;
            for (int32_t i = 0; i < n; ++i) {
                const float e = expf((s_cand_val[i] - top0) * inv_temp);
                s_prob_hist[i] = e;
                denom += e;
            }
            const float norm_denom = use_topk ? denom : s_total_exp;
            const float tp = fminf(fmaxf(top_p, 1e-7f), 1.0f);
            int32_t keep = 1;
            float kept_mass = s_prob_hist[0];
            float cum = (norm_denom > 0.0f) ? (s_prob_hist[0] / norm_denom) : 1.0f;
            for (int32_t i = 1; i < n; ++i) {
                if (cum >= tp) break;
                kept_mass += s_prob_hist[i];
                cum += (norm_denom > 0.0f) ? (s_prob_hist[i] / norm_denom) : 0.0f;
                keep = i + 1;
            }
            const float u = fminf(fmaxf(u_raw, 0.0f), 0.99999994f) * kept_mass;
            float acc = 0.0f;
            int32_t chosen = s_cand_id[keep - 1];
            for (int32_t i = 0; i < keep; ++i) {
                acc += s_prob_hist[i];
                if (u < acc) {
                    chosen = s_cand_id[i];
                    break;
                }
            }
            out_ids[r] = chosen;
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void hc_prefill_act_hidden_vec8_kernel(
    uint16_t* __restrict__ hidden_bf16,
    int64_t n8) {
    qwen::qwen_pdl_wait();
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n8) {
        uint4* ptr = reinterpret_cast<uint4*>(hidden_bf16) + i;
        float vals[8];
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(*ptr, vals);
        uint16_t out[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            out[u] = qwen::f32_to_bf16(qwen::silu(vals[u] * 0.25f));
        }
        uint4 res;
        std::memcpy(&res, out, 16);
        *ptr = res;
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void hc_prefill_act_hidden_kernel(
    uint16_t* __restrict__ hidden_bf16,
    int64_t hidden_elems) {
    qwen::qwen_pdl_wait();
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < hidden_elems) {
        hidden_bf16[i] = qwen::f32_to_bf16(
            qwen::silu(qwen::bf16_to_f32(hidden_bf16[i]) * 0.25f));
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void hc_prefill_act_inj_kernel(
    float* __restrict__ inj_f32,
    int64_t inj_elems) {
    qwen::qwen_pdl_wait();
    const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < inj_elems) {
        inj_f32[j] = 2.0f * qwen::sigmoid(inj_f32[j] * 0.25f);
    }
    qwen::qwen_pdl_trigger();
}

// Single-launch PDL-enabled fusion of hidden silu(x*0.25) and inj 2*sigmoid(x*0.25).
// Eliminates 1 launch boundary per HC call (81 launches/prefill forward on Qwen4-35B-A3B).
__global__ __launch_bounds__(256) void hc_prefill_act_fused_vec8_kernel(
    uint16_t* __restrict__ hidden_bf16,
    int64_t n8,
    float* __restrict__ inj_f32,
    int64_t inj_elems) {
    qwen::qwen_pdl_wait();
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n8) {
        uint4* ptr = reinterpret_cast<uint4*>(hidden_bf16) + i;
        float vals[8];
        qwen::dense_fp8::unpack_u4_bf16_to_f32x8(*ptr, vals);
        uint16_t out[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            out[u] = qwen::f32_to_bf16(qwen::silu(vals[u] * 0.25f));
        }
        uint4 res;
        std::memcpy(&res, out, 16);
        *ptr = res;
    }
    if (inj_f32 != nullptr && i < inj_elems) {
        inj_f32[i] = 2.0f * qwen::sigmoid(inj_f32[i] * 0.25f);
    }
    qwen::qwen_pdl_trigger();
}

__device__ __forceinline__ void hc_up_accum_pair(
    uint32_t uw, uint32_t hw, float& a0, float& a1) {
    a0 = qwen::f32_fma_rn(fast_sigmoid_f32(__uint_as_float(uw << 16)),
                          __uint_as_float(hw << 16), a0);
    a1 = qwen::f32_fma_rn(fast_sigmoid_f32(__uint_as_float(uw & 0xFFFF0000u)),
                          __uint_as_float(hw & 0xFFFF0000u), a1);
}

__device__ __forceinline__ void hc_up_accum_u4(
    uint4 uv, uint4 hv, float (&acc)[8]) {
    hc_up_accum_pair(uv.x, hv.x, acc[0], acc[1]);
    hc_up_accum_pair(uv.y, hv.y, acc[2], acc[3]);
    hc_up_accum_pair(uv.z, hv.z, acc[4], acc[5]);
    hc_up_accum_pair(uv.w, hv.w, acc[6], acc[7]);
}

__device__ __forceinline__ uint4 hc_up_pack_u4(const float (&acc)[8], float inv_streams) {
    return make_uint4(
        f32x2_to_bf16x2_u32(acc[0] * inv_streams, acc[1] * inv_streams),
        f32x2_to_bf16x2_u32(acc[2] * inv_streams, acc[3] * inv_streams),
        f32x2_to_bf16x2_u32(acc[4] * inv_streams, acc[5] * inv_streams),
        f32x2_to_bf16x2_u32(acc[6] * inv_streams, acc[7] * inv_streams));
}

__device__ __forceinline__ void hc_up_accum_pair_f2(uint32_t uw, uint32_t hw, float2& acc) {
    const float2 sig = make_float2(
        fast_sigmoid_tanh_f32(__uint_as_float(uw << 16)),
        fast_sigmoid_tanh_f32(__uint_as_float(uw & 0xFFFF0000u)));
    const float2 hv = make_float2(
        __uint_as_float(hw << 16),
        __uint_as_float(hw & 0xFFFF0000u));
    acc = qwen::f32x2_fma(sig, hv, acc);
}

__device__ __forceinline__ void hc_up_accum_u4_f2(uint4 uv, uint4 hv, float2 (&acc)[4]) {
    hc_up_accum_pair_f2(uv.x, hv.x, acc[0]);
    hc_up_accum_pair_f2(uv.y, hv.y, acc[1]);
    hc_up_accum_pair_f2(uv.z, hv.z, acc[2]);
    hc_up_accum_pair_f2(uv.w, hv.w, acc[3]);
}

// Optimized 4-stream prefill HC up-reduce kernel (DRAGHAENGINE_OPS_PREFILL_OPT=1):
// - 256 threads/CTA (1 CTA = 1 full row at dim_per_stream=2048, matching __launch_bounds__(256)!)
// - 8 BF16s/thread via 128-bit uint4 with 2-stream software-pipelined L1::no_allocate + L2::evict_first + L2::256B
//   loads (~38 regs/thread -> 100% SM120 occupancy, zero spilling at -O2)
// - Dead up_logits & h_normed use evict_first so live x_in_out (16-32 MiB) stays warm in Blackwell's 96 MiB L2
// - Single-SFU tanh.approx.f32 sigmoid + dual-issue FFMA2 halves SFU/ALU pressure
__global__ __launch_bounds__(256) void hc_prefill_up_reduce_opt_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint16_t* __restrict__ up_logits,
    uint16_t* __restrict__ x_in_out,
    int32_t rows,
    int32_t n8) {
    const int32_t c8 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                       static_cast<int32_t>(threadIdx.x);
    const uint4* hn4 = reinterpret_cast<const uint4*>(h_normed);
    const uint4* up4 = reinterpret_cast<const uint4*>(up_logits);
    uint4* out4 = reinterpret_cast<uint4*>(x_in_out);
    const int64_t n8_64 = static_cast<int64_t>(n8);
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    qwen::qwen_pdl_wait();
    if (c8 < n8) {
        for (int32_t t = static_cast<int32_t>(blockIdx.y);
             t < rows;
             t += static_cast<int32_t>(gridDim.y)) {
            const int64_t row_base = static_cast<int64_t>(t) * 4 * n8_64 + c8;
            const uint4 u0 = ld_u4_ef(up4 + row_base, pol);
            const uint4 h0 = ld_u4_ef(hn4 + row_base, pol);
            const uint4 u1 = ld_u4_ef(up4 + row_base + n8_64, pol);
            const uint4 h1 = ld_u4_ef(hn4 + row_base + n8_64, pol);

            float2 acc[4] = {
                make_float2(0.0f, 0.0f),
                make_float2(0.0f, 0.0f),
                make_float2(0.0f, 0.0f),
                make_float2(0.0f, 0.0f)
            };
            hc_up_accum_u4_f2(u0, h0, acc);

            const uint4 u2 = ld_u4_ef(up4 + row_base + 2 * n8_64, pol);
            const uint4 h2 = ld_u4_ef(hn4 + row_base + 2 * n8_64, pol);
            hc_up_accum_u4_f2(u1, h1, acc);

            const uint4 u3 = ld_u4_ef(up4 + row_base + 3 * n8_64, pol);
            const uint4 h3 = ld_u4_ef(hn4 + row_base + 3 * n8_64, pol);
            hc_up_accum_u4_f2(u2, h2, acc);
            hc_up_accum_u4_f2(u3, h3, acc);

            const float2 q = make_float2(0.25f, 0.25f);
            const float2 a0 = qwen::f32x2_mul(acc[0], q);
            const float2 a1 = qwen::f32x2_mul(acc[1], q);
            const float2 a2 = qwen::f32x2_mul(acc[2], q);
            const float2 a3 = qwen::f32x2_mul(acc[3], q);
            out4[static_cast<int64_t>(t) * n8_64 + c8] = make_uint4(
                f32x2_to_bf16x2_u32(a0.x, a0.y),
                f32x2_to_bf16x2_u32(a1.x, a1.y),
                f32x2_to_bf16x2_u32(a2.x, a2.y),
                f32x2_to_bf16x2_u32(a3.x, a3.y));
        }
    }
    qwen::qwen_pdl_trigger();
}

// 2D-grid zero-division 256-bit (16 BF16s/thread) HC prefill up-reduce kernel.
// Software-pipelines across streams with branchless fast_sigmoid_f32 + hardware cvt.rn.bf16x2.f32.
template <int kStreams>
__global__ __launch_bounds__(256) void hc_prefill_up_reduce_vec16_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint16_t* __restrict__ up_logits,
    uint16_t* __restrict__ x_in_out,
    int32_t rows,
    int32_t streams,
    int32_t n16) {
    static_assert(sizeof(qwen::U64x4) == 32, "U64x4 must be 32 bytes");
    const int32_t c16 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
    const int32_t eff_streams = (kStreams > 0) ? kStreams : streams;
    const float inv_streams = (kStreams > 0)
        ? (1.0f / static_cast<float>(kStreams))
        : qwen::f32_div_rn(1.0f, static_cast<float>(streams));
    const qwen::U64x4* hn16 = reinterpret_cast<const qwen::U64x4*>(h_normed);
    const qwen::U64x4* up16 = reinterpret_cast<const qwen::U64x4*>(up_logits);
    qwen::U64x4* out16 = reinterpret_cast<qwen::U64x4*>(x_in_out);
    const int64_t n16_64 = static_cast<int64_t>(n16);

    qwen::qwen_pdl_wait();
    if (c16 < n16) {
        for (int32_t t = static_cast<int32_t>(blockIdx.y);
             t < rows;
             t += static_cast<int32_t>(gridDim.y)) {
            const int64_t row_base = static_cast<int64_t>(t) * eff_streams * n16_64 + c16;
            float acc_lo[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float acc_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            if constexpr (kStreams > 0) {
                qwen::U64x4 up_cur = qwen::ld_global_v4_u64(up16 + row_base);
                qwen::U64x4 hn_cur = qwen::ld_global_v4_u64(hn16 + row_base);
                #pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    qwen::U64x4 up_nxt{}, hn_nxt{};
                    if (s + 1 < kStreams) {
                        const int64_t next_elem = row_base + static_cast<int64_t>(s + 1) * n16_64;
                        up_nxt = qwen::ld_global_v4_u64(up16 + next_elem);
                        hn_nxt = qwen::ld_global_v4_u64(hn16 + next_elem);
                    }
                    uint4 u_lo, u_hi, h_lo, h_hi;
                    u64x4_to_u4x2(up_cur, u_lo, u_hi);
                    u64x4_to_u4x2(hn_cur, h_lo, h_hi);
                    hc_up_accum_u4(u_lo, h_lo, acc_lo);
                    hc_up_accum_u4(u_hi, h_hi, acc_hi);
                    if (s + 1 < kStreams) {
                        up_cur = up_nxt;
                        hn_cur = hn_nxt;
                    }
                }
            } else {
                for (int32_t s = 0; s < streams; ++s) {
                    const int64_t elem = row_base + static_cast<int64_t>(s) * n16_64;
                    uint4 u_lo, u_hi, h_lo, h_hi;
                    u64x4_to_u4x2(qwen::ld_global_v4_u64(up16 + elem), u_lo, u_hi);
                    u64x4_to_u4x2(qwen::ld_global_v4_u64(hn16 + elem), h_lo, h_hi);
                    hc_up_accum_u4(u_lo, h_lo, acc_lo);
                    hc_up_accum_u4(u_hi, h_hi, acc_hi);
                }
            }

            const uint4 out_lo = hc_up_pack_u4(acc_lo, inv_streams);
            const uint4 out_hi = hc_up_pack_u4(acc_hi, inv_streams);
            qwen::st_global_v4_u64(
                out16 + static_cast<int64_t>(t) * n16_64 + c16,
                u4x2_to_u64x4(out_lo, out_hi));
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void hc_prefill_up_reduce_vec8_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint16_t* __restrict__ up_logits,
    uint16_t* __restrict__ x_in_out,
    int32_t rows,
    int32_t streams,
    int32_t n8) {
    const int32_t c8 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                       static_cast<int32_t>(threadIdx.x);
    const float inv_streams = qwen::f32_div_rn(1.0f, static_cast<float>(streams));
    const uint4* hn4 = reinterpret_cast<const uint4*>(h_normed);
    const uint4* up4 = reinterpret_cast<const uint4*>(up_logits);
    uint4* out4 = reinterpret_cast<uint4*>(x_in_out);
    const int64_t n8_64 = static_cast<int64_t>(n8);

    qwen::qwen_pdl_wait();
    if (c8 < n8) {
        for (int32_t t = static_cast<int32_t>(blockIdx.y);
             t < rows;
             t += static_cast<int32_t>(gridDim.y)) {
            const int64_t row_base = static_cast<int64_t>(t) * streams * n8_64 + c8;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (streams == 4) {
                const uint4 u0 = __ldg(up4 + row_base);
                const uint4 h0 = __ldg(hn4 + row_base);
                const uint4 u1 = __ldg(up4 + row_base + n8_64);
                const uint4 h1 = __ldg(hn4 + row_base + n8_64);
                const uint4 u2 = __ldg(up4 + row_base + 2 * n8_64);
                const uint4 h2 = __ldg(hn4 + row_base + 2 * n8_64);
                const uint4 u3 = __ldg(up4 + row_base + 3 * n8_64);
                const uint4 h3 = __ldg(hn4 + row_base + 3 * n8_64);
                hc_up_accum_u4(u0, h0, acc);
                hc_up_accum_u4(u1, h1, acc);
                hc_up_accum_u4(u2, h2, acc);
                hc_up_accum_u4(u3, h3, acc);
            } else {
                for (int32_t s = 0; s < streams; ++s) {
                    const int64_t elem = row_base + static_cast<int64_t>(s) * n8_64;
                    hc_up_accum_u4(__ldg(up4 + elem), __ldg(hn4 + elem), acc);
                }
            }
            out4[static_cast<int64_t>(t) * n8_64 + c8] = hc_up_pack_u4(acc, inv_streams);
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void hc_prefill_up_reduce_kernel(
    const uint16_t* __restrict__ h_normed,
    const uint16_t* __restrict__ up_logits,
    uint16_t* __restrict__ x_in_out,
    int32_t rows,
    int32_t streams,
    int32_t dim_per_stream) {
    qwen::qwen_pdl_wait();
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * dim_per_stream;
    if (idx < total) {
        const int32_t t = static_cast<int32_t>(idx / dim_per_stream);
        const int32_t d = static_cast<int32_t>(idx % dim_per_stream);
        const int64_t row_base = static_cast<int64_t>(t) * streams * dim_per_stream + d;
        float acc = 0.0f;
        for (int32_t s = 0; s < streams; ++s) {
            const int64_t elem = row_base + static_cast<int64_t>(s) * dim_per_stream;
            acc = qwen::f32_fma_rn(
                qwen::sigmoid(qwen::bf16_to_f32(up_logits[elem])),
                qwen::bf16_to_f32(h_normed[elem]),
                acc);
        }
        const float inv_streams = qwen::f32_div_rn(1.0f, static_cast<float>(streams));
        x_in_out[idx] = qwen::f32_to_bf16(acc * inv_streams);
    }
    qwen::qwen_pdl_trigger();
}

struct CachedOpsWorkspace {
    void* ptr = nullptr;
    size_t capacity = 0;
    std::array<void*, 32> retired{};
    size_t retired_count = 0;
    ~CachedOpsWorkspace() {
        if (ptr) cudaFree(ptr);
        for (size_t i = 0; i < retired_count; ++i) {
            if (retired[i]) cudaFree(retired[i]);
        }
    }
};

cudaError_t acquire_cached_ops_workspace(int dev, size_t needed, void** out_ptr) {
    static std::mutex mu;
    static std::array<CachedOpsWorkspace, 16> arenas{};
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(mu);
    if (arenas[dev].capacity < needed) {
        const size_t alloc_bytes = std::max(needed, size_t{524288});
        void* next_ptr = nullptr;
        cudaError_t err = cudaMalloc(&next_ptr, alloc_bytes);
        if (err != cudaSuccess) {
            return err;
        }
        // Retain superseded buffer so pointers captured in earlier CUDA graphs never dangle.
        if (arenas[dev].ptr && arenas[dev].retired_count < arenas[dev].retired.size()) {
            arenas[dev].retired[arenas[dev].retired_count++] = arenas[dev].ptr;
        }
        arenas[dev].ptr = next_ptr;
        arenas[dev].capacity = alloc_bytes;
    }
    *out_ptr = arenas[dev].ptr;
    return cudaSuccess;
}

struct CachedTurnstileCounters {
    int32_t* ptr = nullptr;
    ~CachedTurnstileCounters() {
        if (ptr) cudaFree(ptr);
    }
};

cudaError_t acquire_hc_mix_turnstile_counters(int dev, int32_t** out_ptr) {
    static std::mutex mu;
    static std::array<CachedTurnstileCounters, 16> arenas{};
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(mu);
    if (arenas[dev].ptr == nullptr) {
        int32_t* p = nullptr;
        cudaError_t err = cudaMalloc(&p, 64 * sizeof(int32_t));
        if (err != cudaSuccess) return err;
        err = cudaMemset(p, 0, 64 * sizeof(int32_t));
        if (err != cudaSuccess) {
            cudaFree(p);
            return err;
        }
        arenas[dev].ptr = p;
    }
    *out_ptr = arenas[dev].ptr;
    return cudaSuccess;
}

int validate_basics(const void* x, const void* w, const void* y, int rows, int width, float eps) {
    if (!x || !w || !y) return qwen::set_error(ops, "norm pointers must be non-null");
    if (rows <= 0 || width <= 0 || !(eps > 0.0f) || !std::isfinite(eps))
        return qwen::set_error(ops, "require positive rows/width and finite epsilon > 0");
    return 0;
}

template <int32_t MaxM, int32_t SplitK>
cudaError_t launch_hc_mix_splitk_tile(
    const uint16_t* hn_ptr,
    const uint8_t* w_down_fp8,
    const float* w_down_scales,
    const uint8_t* w_up_fp8,
    const float* w_up_scales,
    const uint16_t* w_inj_bf16,
    float* part_hidden,
    float* part_inj,
    uint16_t* xo_ptr,
    float* io_ptr,
    int32_t r_tile,
    int32_t streams,
    int32_t dim,
    int32_t dim_per_stream,
    int32_t lowrank,
    dim3 down_grid,
    int32_t up_blocks,
    bool fast_up64,
    bool fast_up256,
    cudaStream_t stream) {
    cudaError_t err = qwen::launch_with_pdl(
        hc_mix_down_fp8_splitk_kernel<MaxM, SplitK>, down_grid, dim3(128), 0, stream,
        hn_ptr, w_down_fp8, w_inj_bf16, part_hidden, part_inj, r_tile, streams, dim, lowrank);
    if (err != cudaSuccess) return err;
    if (fast_up256) {
        const int32_t up_blocks_256 = (dim_per_stream + 11) / 12;
        return qwen::launch_with_pdl(
            hc_mix_up_reduce_fp8_fast256_kernel<MaxM, SplitK>,
            dim3(static_cast<unsigned int>(up_blocks_256)), dim3(192), 0, stream,
            hn_ptr, w_down_scales, w_up_fp8, w_up_scales, part_hidden, part_inj,
            xo_ptr, io_ptr, r_tile, dim_per_stream);
    }
    if (fast_up64) {
        constexpr int32_t kThreads = (MaxM <= 4) ? 32 : 128;
        const int32_t up_blocks_t = (MaxM <= 4)
            ? ((dim_per_stream + 7) >> 3)
            : ((dim_per_stream + 31) >> 5);
        return qwen::launch_with_pdl(
            hc_mix_up_reduce_fp8_splitk_kernel<MaxM, SplitK, true>,
            dim3(static_cast<unsigned int>(up_blocks_t)), dim3(kThreads), 0, stream,
            hn_ptr, w_down_scales, w_up_fp8, w_up_scales, part_hidden, part_inj,
            xo_ptr, io_ptr, r_tile, streams, dim_per_stream, lowrank);
    }
    return qwen::launch_with_pdl(
        hc_mix_up_reduce_fp8_splitk_kernel<MaxM, SplitK, false>,
        dim3(static_cast<unsigned int>(up_blocks)), dim3(256), 0, stream,
        hn_ptr, w_down_scales, w_up_fp8, w_up_scales, part_hidden, part_inj,
        xo_ptr, io_ptr, r_tile, streams, dim_per_stream, lowrank);
}

} // namespace

extern "C" int32_t qwen_ops_init(int32_t device) {
    try { return qwen::cuda_init(device, ops, "libdragha_engine_ops"); }
    catch (const std::exception& e) { return qwen::set_error(ops, e.what(), QWEN_CUDA_INTERNAL); }
}

extern "C" int32_t qwen_rmsnorm_bf16(
    const uint16_t* x, const uint16_t* weight, uint16_t* out,
    int32_t rows, int32_t width, int32_t group_size, float epsilon,
    cudaStream_t stream) {
    if (int rc = validate_basics(x, weight, out, rows, width, epsilon)) return rc;
    if (group_size == 0) group_size = width;
    if (group_size <= 0 || width % group_size != 0)
        return qwen::set_error(ops, "group_size must be positive and divide width (or zero)");
    const bool use_reg16 = ((group_size & 15) == 0) && (group_size >= 1024) && (group_size <= 2048) &&
        (((reinterpret_cast<uintptr_t>(x) |
           reinterpret_cast<uintptr_t>(weight) |
           reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
    const dim3 grid(static_cast<unsigned int>(rows * (width / group_size)));
    const cudaError_t err = use_reg16
        ? qwen::launch_with_pdl(
              zero_centered_norm_reg_kernel, grid, dim3(128), 0, stream,
              x, weight, out, group_size, width, epsilon)
        : qwen::launch_with_pdl(
              zero_centered_norm_kernel, grid, dim3(256), 0, stream,
              x, weight, out, rows, width, group_size, epsilon);
    return qwen::check_cuda(err, ops, "qwen_rmsnorm_bf16");
}

extern "C" int32_t qwen_rmsnorm_gated_bf16(
    const uint16_t* x, const uint16_t* z, const uint16_t* weight,
    uint16_t* out, int32_t rows, int32_t width, float epsilon,
    cudaStream_t stream) {
    if (int rc = validate_basics(x, weight, out, rows, width, epsilon)) return rc;
    if (!z) return qwen::set_error(ops, "gated norm z must be non-null");
    const cudaError_t err = qwen::launch_with_pdl(
        gated_norm_kernel, dim3(static_cast<unsigned int>(rows)), dim3(256), 0, stream,
        x, z, weight, out, width, epsilon);
    return qwen::check_cuda(err, ops, "qwen_rmsnorm_gated_bf16");
}

extern "C" int32_t qwen_hc_inject_and_norm(
    const uint16_t* h, const uint16_t* block_out, const float* inject,
    const uint16_t* norm_weight, uint16_t* h_out, uint16_t* h_normed,
    int32_t rows, int32_t streams, int32_t width, int32_t group_size,
    float epsilon, cudaStream_t stream) {
    if (!h || !block_out || !norm_weight || !h_out || !h_normed)
        return qwen::set_error(ops, "HC pointers must be non-null");
    if (rows <= 0 || streams <= 0 || width <= 0 || !(epsilon > 0.0f))
        return qwen::set_error(ops, "invalid HC shape or epsilon");
    if (group_size == 0) group_size = width;
    if (group_size <= 0 || width % group_size)
        return qwen::set_error(ops, "HC group_size must divide width");
    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(h) |
        reinterpret_cast<uintptr_t>(block_out) |
        reinterpret_cast<uintptr_t>(norm_weight) |
        reinterpret_cast<uintptr_t>(h_out) |
        reinterpret_cast<uintptr_t>(h_normed);
    const bool aligned16 = (ptr_bits & 15u) == 0u;
    const bool aligned32 = (ptr_bits & 31u) == 0u;
    const bool use_reg_fast = ((group_size & 15) == 0) && (group_size <= 2048) && aligned16;
    const int32_t groups = width / group_size;
    const int32_t total_rg = rows * groups;
    const int32_t total_groups = total_rg * streams;
    if (total_rg >= 188 && use_reg_fast) {
        if (ops_prefill_opt_enabled() && aligned32 && streams == 4) {
            const cudaError_t err = qwen::launch_with_pdl(
                hc_inject_norm_prefill_opt_kernel,
                dim3(static_cast<unsigned int>(total_rg)), dim3(128), 0, stream,
                h, block_out, inject, norm_weight, h_out, h_normed,
                width, group_size, epsilon);
            return qwen::check_cuda(err, ops, "qwen_hc_inject_and_norm");
        }
        const unsigned int prefill_grid = static_cast<unsigned int>(std::min<int32_t>(total_rg, 2256));
        if (aligned32) {
            hc_inject_norm_reg_prefill_kernel<true><<<prefill_grid, 128, 0, stream>>>(
                h, block_out, inject, norm_weight, h_out, h_normed,
                rows, streams, width, group_size, epsilon);
        } else {
            hc_inject_norm_reg_prefill_kernel<false><<<prefill_grid, 128, 0, stream>>>(
                h, block_out, inject, norm_weight, h_out, h_normed,
                rows, streams, width, group_size, epsilon);
        }
        return qwen::check_launch(ops, "qwen_hc_inject_and_norm");
    }
    const dim3 grid(static_cast<unsigned int>(total_groups));
    const cudaError_t err = use_reg_fast
        ? qwen::launch_with_pdl(
              hc_inject_norm_reg_kernel, grid, dim3(128), 0, stream,
              h, block_out, inject, norm_weight, h_out, h_normed, streams, width, group_size, epsilon)
        : qwen::launch_with_pdl(
              hc_inject_norm_kernel, grid, dim3(256), 0, stream,
              h, block_out, inject, norm_weight, h_out, h_normed, streams, width, group_size, epsilon);
    return qwen::check_cuda(err, ops, "qwen_hc_inject_and_norm");
}

static int32_t launch_ple_conv_impl(
    const uint16_t* input, const uint16_t* gv_out, const uint16_t* weights,
    float* state, uint16_t* out, const int32_t* cu_seqlens,
    const int32_t* state_indices, int32_t sequences, int32_t tokens,
    int32_t channels, int32_t kernel_size, int32_t dilation, bool add_to_out,
    const char* op_name, cudaStream_t stream) {
    if (tokens >= 128 && sequences <= 64) {
        const unsigned int cx = static_cast<unsigned int>((channels + 63) / 64);
        const unsigned int ty = static_cast<unsigned int>(std::min(2048, (tokens + 3) / 4));
        ple_conv_output_parallel_kernel<<<dim3(cx, ty), dim3(64, 4), 0, stream>>>(
            input, gv_out, weights, state, out, cu_seqlens, state_indices,
            sequences, tokens, channels, kernel_size, dilation, add_to_out);
        if (int rc = qwen::check_launch(ops, op_name)) return rc;

        const int32_t count = (kernel_size - 1) * dilation;
        const unsigned int st_grid = static_cast<unsigned int>((static_cast<int64_t>(sequences) * channels + 255) / 256);
        ple_conv_state_update_kernel<<<st_grid, 256, 0, stream>>>(
            input, state, cu_seqlens, state_indices, sequences, channels, count);
        return qwen::check_launch(ops, op_name);
    }
    const unsigned int grid_x = static_cast<unsigned int>((static_cast<int64_t>(sequences) * channels + 255) / 256);
    ple_conv_kernel<<<grid_x, 256, 0, stream>>>(
        input, gv_out, weights, state, out, cu_seqlens, state_indices,
        sequences, tokens, channels, kernel_size, dilation, add_to_out);
    return qwen::check_launch(ops, op_name);
}

extern "C" int32_t qwen_ple_dilated_conv1d_silu(
    const uint16_t* input, const uint16_t* weights, float* state,
    uint16_t* output, const int32_t* cu_seqlens,
    int32_t sequences, int32_t tokens, int32_t channels,
    int32_t kernel_size, int32_t dilation, cudaStream_t stream) {
    if (!input || !weights || !state || !output || !cu_seqlens) return qwen::set_error(ops, "PLE conv pointers must be non-null");
    if (sequences <= 0 || tokens <= 0 || channels <= 0 || kernel_size < 2 || kernel_size > 16 || dilation <= 0)
        return qwen::set_error(ops, "invalid PLE conv shape (kernel_size 2..16)");
    return launch_ple_conv_impl(
        input, nullptr, weights, state, output, cu_seqlens, nullptr,
        sequences, tokens, channels, kernel_size, dilation, false,
        "qwen_ple_dilated_conv1d_silu", stream);
}

extern "C" int32_t qwen_ple_dilated_conv1d_silu_add_indexed(
    const uint16_t* gv_norm, const uint16_t* gv_out, const uint16_t* weights,
    float* state, uint16_t* hidden_hc_inout, const int32_t* cu_seqlens,
    int32_t sequences, int32_t tokens, int32_t channels,
    int32_t kernel_size, int32_t dilation, const int32_t* state_indices,
    cudaStream_t stream) {
    if (!gv_norm || !gv_out || !weights || !state || !hidden_hc_inout || !cu_seqlens)
        return qwen::set_error(ops, "PLE conv add pointers must be non-null");
    if (sequences <= 0 || tokens <= 0 || channels <= 0 || kernel_size < 2 || kernel_size > 16 || dilation <= 0)
        return qwen::set_error(ops, "invalid PLE conv add shape (kernel_size 2..16)");
    return launch_ple_conv_impl(
        gv_norm, gv_out, weights, state, hidden_hc_inout, cu_seqlens, state_indices,
        sequences, tokens, channels, kernel_size, dilation, true,
        "qwen_ple_dilated_conv1d_silu_add", stream);
}

extern "C" int32_t qwen_ple_dilated_conv1d_silu_add(
    const uint16_t* gv_norm, const uint16_t* gv_out, const uint16_t* weights,
    float* state, uint16_t* hidden_hc_inout, const int32_t* cu_seqlens,
    int32_t sequences, int32_t tokens, int32_t channels,
    int32_t kernel_size, int32_t dilation, cudaStream_t stream) {
    return qwen_ple_dilated_conv1d_silu_add_indexed(
        gv_norm, gv_out, weights, state, hidden_hc_inout, cu_seqlens,
        sequences, tokens, channels, kernel_size, dilation, nullptr, stream);
}

extern "C" int32_t qwen_split4_bf16_rows(
    const uint16_t* src, int32_t rows, int32_t src_stride,
    uint16_t* dst0, int32_t w0,
    uint16_t* dst1, int32_t w1,
    uint16_t* dst2, int32_t w2,
    uint16_t* dst3, int32_t w3,
    cudaStream_t stream) {
    if (!src) return qwen::set_error(ops, "qwen_split4_bf16_rows src must be non-null");
    if (rows <= 0 || src_stride <= 0 || w0 < 0 || w1 < 0 || w2 < 0 || w3 < 0 ||
        static_cast<int64_t>(w0) + w1 + w2 + w3 > src_stride)
        return qwen::set_error(ops, "qwen_split4_bf16_rows invalid shape or slice widths");
    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(src) |
        reinterpret_cast<uintptr_t>(dst0) |
        reinterpret_cast<uintptr_t>(dst1) |
        reinterpret_cast<uintptr_t>(dst2) |
        reinterpret_cast<uintptr_t>(dst3);
    const bool vec16 = ((src_stride | w0 | w1 | w2 | w3) & 15) == 0 && (ptr_bits & 31u) == 0u;
    const bool vec8 = ((src_stride | w0 | w1 | w2 | w3) & 7) == 0 && (ptr_bits & 15u) == 0u;
    if (vec16) {
        const int32_t src_n16 = src_stride >> 4;
        if (ops_prefill_opt_enabled() && rows >= 16) {
            const int32_t full_x = src_n16 >> 8;
            const int32_t rem_x = src_n16 - (full_x << 8);
            const int32_t row_tiles = (rows + 3) >> 2;
            const int32_t bulk_blocks = full_x * row_tiles;
            const int32_t pack = (rem_x > 0) ? (256 / rem_x) : 1;
            const int32_t tail_blocks = (rem_x > 0) ? ((rows + (pack << 2) - 1) / (pack << 2)) : 0;
            const int32_t total_blocks = bulk_blocks + tail_blocks;
            const cudaError_t err = qwen::launch_with_pdl(
                split4_bf16_rows_opt_kernel,
                dim3(static_cast<unsigned int>(total_blocks)), dim3(256), 0, stream,
                src, rows, src_n16, dst0, w0 >> 4, dst1, w1 >> 4, dst2, w2 >> 4, dst3, w3 >> 4,
                full_x, rem_x, bulk_blocks, pack);
            return qwen::check_cuda(err, ops, "qwen_split4_bf16_rows");
        }
        const unsigned int block_x = (src_n16 <= 64) ? 64u : ((src_n16 <= 128) ? 128u : 256u);
        const unsigned int grid_x = static_cast<unsigned int>(
            (src_n16 + static_cast<int32_t>(block_x) - 1) / static_cast<int32_t>(block_x));
        const unsigned int grid_y = static_cast<unsigned int>(
            std::min<int32_t>(65535, (rows + 3) / 4));
        const cudaError_t err = qwen::launch_with_pdl(
            split4_bf16_rows_vec_kernel<true>, dim3(grid_x, grid_y), dim3(block_x), 0, stream,
            src, rows, src_n16, dst0, w0 >> 4, dst1, w1 >> 4, dst2, w2 >> 4, dst3, w3 >> 4);
        return qwen::check_cuda(err, ops, "qwen_split4_bf16_rows");
    }
    if (vec8) {
        const int32_t src_n8 = src_stride >> 3;
        const unsigned int block_x = (src_n8 <= 64) ? 64u : ((src_n8 <= 128) ? 128u : 256u);
        const unsigned int grid_x = static_cast<unsigned int>(
            (src_n8 + static_cast<int32_t>(block_x) - 1) / static_cast<int32_t>(block_x));
        const unsigned int grid_y = static_cast<unsigned int>(
            std::min<int32_t>(65535, (rows + 3) / 4));
        const cudaError_t err = qwen::launch_with_pdl(
            split4_bf16_rows_vec_kernel<false>, dim3(grid_x, grid_y), dim3(block_x), 0, stream,
            src, rows, src_n8, dst0, w0 >> 3, dst1, w1 >> 3, dst2, w2 >> 3, dst3, w3 >> 3);
        return qwen::check_cuda(err, ops, "qwen_split4_bf16_rows");
    }
    const int64_t total_elems = static_cast<int64_t>(rows) * src_stride;
    const unsigned int grid_x = static_cast<unsigned int>(
        std::min<int64_t>(4096, (total_elems + 255) / 256));
    split4_bf16_rows_kernel<<<grid_x, 256, 0, stream>>>(
        src, rows, src_stride, dst0, w0, dst1, w1, dst2, w2, dst3, w3);
    return qwen::check_launch(ops, "qwen_split4_bf16_rows");
}

extern "C" int32_t qwen_ple_gate_and_norm(
    const uint16_t* k, const uint16_t* q, const uint16_t* v,
    const uint16_t* norm_weight, uint16_t* gv_out, uint16_t* gv_norm,
    int32_t rows, int32_t streams, int32_t width, float epsilon,
    cudaStream_t stream) {
    if (!k || !q || !v || !norm_weight || !gv_out || !gv_norm) return qwen::set_error(ops, "PLE gate pointers must be non-null");
    if (rows <= 0 || streams <= 0 || width <= 0 || !(epsilon > 0.0f)) return qwen::set_error(ops, "invalid PLE gate shape");
    if ((width & 15) == 0 && width <= 2048 &&
        (((reinterpret_cast<uintptr_t>(k) |
           reinterpret_cast<uintptr_t>(q) |
           reinterpret_cast<uintptr_t>(v) |
           reinterpret_cast<uintptr_t>(norm_weight) |
           reinterpret_cast<uintptr_t>(gv_out) |
           reinterpret_cast<uintptr_t>(gv_norm)) & 15u) == 0u)) {
        ple_gate_reg_kernel<<<rows * streams, 128, 0, stream>>>(
            k, q, v, norm_weight, gv_out, gv_norm, streams, width, epsilon);
        return qwen::check_launch(ops, "qwen_ple_gate_and_norm");
    }
    ple_gate_kernel<<<rows * streams, 256, 0, stream>>>(
        k, q, v, norm_weight, gv_out, gv_norm, streams, width, width, epsilon);
    return qwen::check_launch(ops, "qwen_ple_gate_and_norm");
}

extern "C" int32_t qwen_ple_ngram_hash(
    const int64_t* token_history, const int32_t* sequence_id,
    int32_t token_count, int32_t context_len, int64_t eos_token_id,
    const int64_t* multipliers, const int64_t* offsets,
    const int64_t* vocab_sizes, int32_t ngram_size, int32_t heads_per_ngram,
    int32_t head_count, int64_t* indices, cudaStream_t stream) {
    if (!token_history || !sequence_id || !multipliers || !offsets || !vocab_sizes || !indices)
        return qwen::set_error(ops, "PLE hash pointers must be non-null");
    if (token_count <= 0 || ngram_size < 2 || ngram_size > 3 ||
        context_len != ngram_size - 1 || heads_per_ngram <= 0 ||
        head_count != (ngram_size - 1) * heads_per_ngram)
        return qwen::set_error(ops, "PLE hash config: context=ngram-1, ngram=2/3, heads expected");
    // vocab_sizes are general model constants. Positivity is an explicit
    // caller contract; GPU self-tests exercise the Euclidean negative case.
    ngram_hash_kernel<<<(token_count + 255) / 256, 256, 0, stream>>>(
        token_history, sequence_id, token_count, context_len, eos_token_id,
        multipliers, offsets, vocab_sizes, ngram_size, heads_per_ngram, head_count, indices);
    return qwen::check_launch(ops, "qwen_ple_ngram_hash");
}

// Exercises real GPU kernels across norms, HC, PLE dilated conv, and PLE ngram hash.
// trace: [norm max abs error, HC max abs error, PLE conv error, ngram index error].
extern "C" int32_t qwen_ops_self_test(float* self_test_trace, cudaStream_t stream) try {
    if (!self_test_trace) return qwen::set_error(ops, "self_test_trace must be non-null");
    using qwen_test::Buffer;
    std::vector<float> trace(4, 0.0f);
    auto host_sigmoid = [](float x) -> float {
        return x >= 0.0f ? 1.0f / (1.0f + std::exp(-x)) : std::exp(x) / (1.0f + std::exp(x));
    };
    auto host_silu = [&](float x) -> float { return x * host_sigmoid(x); };
#define OPS_U(dst, src) if (int rc = qwen::check_cuda(qwen_test::fill(dst, src), ops, "ops self-test upload")) return rc
#define OPS_D(src, dst) if (int rc = qwen::check_cuda(qwen_test::get(src, dst), ops, "ops self-test download")) return rc

    // 1. Grouped zero-centered RMSNorm & Gated RMSNorm.
    {
        constexpr int rows = 2, width = 8, group = 4;
        std::vector<uint16_t> x(rows * width), z(rows * width), w(width);
        for (int i = 0; i < rows * width; ++i) {
            x[i] = qwen_test::bf16(((i % 11) - 5) * 0.2f);
            z[i] = qwen_test::bf16(((i % 9) - 4) * 0.15f);
        }
        for (int i = 0; i < width; ++i) w[i] = qwen_test::bf16(-0.5f + i * 0.07f);
        Buffer<uint16_t> xd(x.size()), zd(z.size()), wd(w.size()), yd(x.size());
        OPS_U(xd, x); OPS_U(zd, z); OPS_U(wd, w);
        if (int rc = qwen_rmsnorm_bf16(xd.ptr, wd.ptr, yd.ptr, rows, width, group, 1e-6f, stream)) return rc;
        if (int rc = qwen_rmsnorm_gated_bf16(xd.ptr, zd.ptr, wd.ptr, zd.ptr, rows, width, 1e-6f, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), ops, "ops norm sync")) return rc;
        std::vector<uint16_t> got_norm, got_gated;
        OPS_D(yd, got_norm); OPS_D(zd, got_gated);
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < width; g += group) {
                float ss = 0.0f;
                for (int j = 0; j < group; ++j) {
                    const float v = qwen_test::from_bf16(x[r * width + g + j]);
                    ss += v * v;
                }
                const float rstd = 1.0f / std::sqrt(ss / group + 1e-6f);
                for (int j = 0; j < group; ++j) {
                    const int idx = r * width + g + j;
                    const float exp_v = qwen_test::from_bf16(qwen_test::bf16(
                        qwen_test::from_bf16(x[idx]) * rstd * (1.0f + qwen_test::from_bf16(w[g + j]))));
                    qwen_test::max_diff(trace.data(), 0, qwen_test::from_bf16(got_norm[idx]), exp_v);
                }
            }
            float ss = 0.0f;
            for (int j = 0; j < width; ++j) {
                const float v = qwen_test::from_bf16(x[r * width + j]);
                ss += v * v;
            }
            const float rstd = 1.0f / std::sqrt(ss / width + 1e-6f);
            for (int j = 0; j < width; ++j) {
                const int idx = r * width + j;
                const float n = qwen_test::from_bf16(qwen_test::bf16(qwen_test::from_bf16(x[idx]) * rstd));
                const float wt = qwen_test::from_bf16(qwen_test::bf16(n * qwen_test::from_bf16(w[j])));
                const float exp_g = qwen_test::from_bf16(qwen_test::bf16(wt * host_sigmoid(qwen_test::from_bf16(z[idx]))));
                qwen_test::max_diff(trace.data(), 0, qwen_test::from_bf16(got_gated[idx]), exp_g);
            }
        }
    }

    // 2. Hyper-connection inject & grouped norm.
    {
        constexpr int rows = 2, streams = 4, width = 8, group = 4;
        std::vector<uint16_t> h(rows * streams * width), bo(rows * width), nw(streams * width);
        std::vector<float> inj(rows * streams);
        for (int i = 0; i < static_cast<int>(h.size()); ++i) h[i] = qwen_test::bf16(((i % 13) - 6) * 0.1f);
        for (int i = 0; i < static_cast<int>(bo.size()); ++i) bo[i] = qwen_test::bf16(((i % 7) - 3) * 0.125f);
        for (int i = 0; i < streams * width; ++i) nw[i] = qwen_test::bf16((i - 15) * 0.02f);
        for (int i = 0; i < static_cast<int>(inj.size()); ++i) inj[i] = 0.25f * (i + 1);
        Buffer<uint16_t> hd(h.size()), bod(bo.size()), nwd(nw.size()), hout(h.size()), hnorm(h.size());
        Buffer<float> injd(inj.size());
        OPS_U(hd, h); OPS_U(bod, bo); OPS_U(nwd, nw); OPS_U(injd, inj);
        if (int rc = qwen_hc_inject_and_norm(hd.ptr, bod.ptr, injd.ptr, nwd.ptr, hout.ptr, hnorm.ptr, rows, streams, width, group, 1e-6f, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), ops, "ops hc sync")) return rc;
        std::vector<uint16_t> got_out, got_norm;
        OPS_D(hout, got_out); OPS_D(hnorm, got_norm);
        for (int r = 0; r < rows; ++r) {
            for (int s = 0; s < streams; ++s) {
                for (int g = 0; g < width; g += group) {
                    float ss = 0.0f;
                    std::vector<float> ho(group);
                    for (int j = 0; j < group; ++j) {
                        const int col = g + j;
                        const int hi = (r * streams + s) * width + col;
                        const float v = qwen_test::from_bf16(qwen_test::bf16(
                            qwen_test::from_bf16(h[hi]) + inj[r * streams + s] * qwen_test::from_bf16(bo[r * width + col])));
                        ho[j] = v;
                        ss += v * v;
                        qwen_test::max_diff(trace.data(), 1, qwen_test::from_bf16(got_out[hi]), v);
                    }
                    const float rstd = 1.0f / std::sqrt(ss / group + 1e-6f);
                    for (int j = 0; j < group; ++j) {
                        const int col = g + j;
                        const int hi = (r * streams + s) * width + col;
                        const float exp_n = qwen_test::from_bf16(qwen_test::bf16(
                            ho[j] * rstd * (1.0f + qwen_test::from_bf16(nw[s * width + col]))));
                        qwen_test::max_diff(trace.data(), 1, qwen_test::from_bf16(got_norm[hi]), exp_n);
                    }
                }
            }
        }
    }

    // 3. PLE dilated conv1d (k=4, d=3, state_len=9) including tap t-9 before shift.
    {
        constexpr int seqs = 1, tokens = 11, channels = 4, ksz = 4, dil = 3, slen = (ksz - 1) * dil;
        std::vector<uint16_t> x(tokens * channels), w(channels * ksz);
        std::vector<float> st(seqs * slen * channels);
        std::vector<int32_t> cu = {0, tokens};
        for (int i = 0; i < static_cast<int>(x.size()); ++i) x[i] = qwen_test::bf16(((i % 9) - 4) * 0.125f);
        for (int i = 0; i < static_cast<int>(w.size()); ++i) w[i] = qwen_test::bf16(((i % 5) - 2) * 0.25f);
        for (int i = 0; i < static_cast<int>(st.size()); ++i) st[i] = ((i % 7) - 3) * 0.1f;
        std::vector<float> ref_st = st;
        Buffer<uint16_t> xd(x.size()), wd(w.size()), yd(x.size());
        Buffer<float> std_(st.size());
        Buffer<int32_t> cud(cu.size());
        OPS_U(xd, x); OPS_U(wd, w); OPS_U(std_, st); OPS_U(cud, cu);
        if (int rc = qwen_ple_dilated_conv1d_silu(xd.ptr, wd.ptr, std_.ptr, yd.ptr, cud.ptr, seqs, tokens, channels, ksz, dil, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), ops, "ops ple conv sync")) return rc;
        std::vector<uint16_t> got_y;
        std::vector<float> got_st;
        OPS_D(yd, got_y); OPS_D(std_, got_st);
        for (int t = 0; t < tokens; ++t) {
            for (int ch = 0; ch < channels; ++ch) {
                const float xv = qwen_test::from_bf16(x[t * channels + ch]);
                float acc = xv * qwen_test::from_bf16(w[ch * ksz + (ksz - 1)]);
                for (int tap = 1; tap < ksz; ++tap) {
                    const int pos = slen - tap * dil;
                    acc += ref_st[pos * channels + ch] * qwen_test::from_bf16(w[ch * ksz + (ksz - 1 - tap)]);
                }
                for (int j = 0; j < slen - 1; ++j) ref_st[j * channels + ch] = ref_st[(j + 1) * channels + ch];
                ref_st[(slen - 1) * channels + ch] = xv;
                const float exp_y = qwen_test::from_bf16(qwen_test::bf16(xv + host_silu(acc)));
                qwen_test::max_diff(trace.data(), 2, qwen_test::from_bf16(got_y[t * channels + ch]), exp_y);
            }
        }
        for (size_t i = 0; i < ref_st.size(); ++i) qwen_test::max_diff(trace.data(), 2, got_st[i], ref_st[i]);
    }

    // 4. PLE n-gram hash parity (p=0..n, EOS boundary, negative XOR Euclidean mod).
    {
        const std::vector<int64_t> hist = {99, 99, 1, -7, 2, 99, 4};
        const std::vector<int32_t> sids(7, 0);
        const std::vector<int64_t> mult = {3, 5, 7}, offs = {4, 5}, sizes = {13, 7};
        Buffer<int64_t> hd(hist.size()), md(mult.size()), od(offs.size()), vd(sizes.size()), idxd(8);
        Buffer<int32_t> sd(sids.size());
        OPS_U(hd, hist); OPS_U(sd, sids); OPS_U(md, mult); OPS_U(od, offs); OPS_U(vd, sizes);
        if (int rc = qwen_ple_ngram_hash(hd.ptr, sd.ptr, 4, 2, 99, md.ptr, od.ptr, vd.ptr, 3, 1, 2, idxd.ptr, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), ops, "ops hash sync")) return rc;
        std::vector<int64_t> got;
        OPS_D(idxd, got);
        for (int t = 0; t < 4; ++t) {
            const int cur = t + 2;
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixed = 0;
                for (int p = 0; p < n; ++p) {
                    const int src = cur - p;
                    int64_t tok = 99;
                    bool valid = src >= 0 && sids[src] == sids[cur];
                    for (int j = src + 1; valid && j < cur; ++j) valid &= hist[j] != 99;
                    if (valid && (p == 0 || hist[src] != 99)) tok = hist[src];
                    mixed ^= static_cast<uint64_t>(tok) * static_cast<uint64_t>(mult[p]);
                }
                const int head = n - 2;
                const int64_t sz = sizes[head];
                const int64_t sm = static_cast<int64_t>(mixed);
                const int64_t exp_i = ((sm % sz + sz) % sz) + offs[head];
                trace[3] = std::max(trace[3], static_cast<float>(std::llabs(got[t * 2 + head] - exp_i)));
            }
        }
    }

#undef OPS_U
#undef OPS_D
    if (int rc = qwen::check_cuda(cudaMemcpyAsync(self_test_trace, trace.data(), 4 * sizeof(float), cudaMemcpyHostToDevice, stream), ops, "copy ops self-test trace")) return rc;
    return qwen::check_cuda(cudaStreamSynchronize(stream), ops, "ops self-test finish");
} catch (const std::exception& e) { return qwen::set_error(ops, e.what(), QWEN_CUDA_INTERNAL); }

extern "C" int32_t qwen_hc_mix_decode(
    const uint16_t* h_normed, const uint16_t* w_down, const uint16_t* w_up,
    const uint16_t* w_inj, uint16_t* x_in_out, float* inj_out,
    int32_t rows, int32_t streams, int32_t dim_per_stream, int32_t lowrank,
    cudaStream_t stream) {
    if (!h_normed || !w_down || !w_up || !x_in_out)
        return qwen::set_error(ops, "HC mix decode pointers must be non-null");
    if (rows <= 0 || streams <= 0 || dim_per_stream <= 0 || lowrank <= 0 || lowrank > 256)
        return qwen::set_error(ops, "HC mix decode requires positive shape and lowrank <= 256");
    if ((w_inj != nullptr) != (inj_out != nullptr))
        return qwen::set_error(ops, "HC mix decode w_inj and inj_out must both be null or non-null");

    const int32_t dim = streams * dim_per_stream;
    const int32_t max_tile = std::min<int32_t>(rows, 16);
    int dev = 0;
    if (int rc = qwen::check_cuda(cudaGetDevice(&dev), ops, "cudaGetDevice(hc_mix_decode)")) {
        return rc;
    }
    const uintptr_t align_bits =
        reinterpret_cast<uintptr_t>(h_normed) |
        reinterpret_cast<uintptr_t>(w_down) |
        reinterpret_cast<uintptr_t>(w_up) |
        (w_inj ? reinterpret_cast<uintptr_t>(w_inj) : uintptr_t{0});
    if (rows <= 4 && streams == 4 && lowrank <= 256 && (lowrank & 7) == 0 &&
        (dim & 7) == 0 && (align_bits & 15u) == 0u) {
        int32_t split_k = std::min<int32_t>(4, std::max<int32_t>(1, dim / 2048));
        while (split_k > 1 && (dim % split_k != 0 || ((dim / split_k) & 7) != 0)) --split_k;
        if (dim % split_k == 0 && ((dim / split_k) & 7) == 0) {
            const int32_t total_rows = lowrank + (w_inj ? streams : 0);
            const size_t part_elems = static_cast<size_t>(split_k) * rows *
                static_cast<size_t>(total_rows);
            void* ws = nullptr;
            if (int rc = qwen::check_cuda(
                    acquire_cached_ops_workspace(dev, part_elems * sizeof(float), &ws),
                    ops, "acquire cached HC mix splitk workspace")) {
                return rc;
            }
            float* part_hidden = static_cast<float*>(ws);
            float* part_inj = part_hidden + static_cast<size_t>(split_k) * rows * lowrank;
            cudaError_t err = qwen::launch_with_pdl(
                hc_mix_down_splitk_kernel<4>,
                dim3(static_cast<unsigned int>(total_rows), static_cast<unsigned int>(split_k)),
                dim3(256), 0, stream,
                h_normed, w_down, w_inj, part_hidden, w_inj ? part_inj : nullptr,
                rows, streams, dim, lowrank, split_k);
            if (err == cudaSuccess) {
                err = qwen::launch_with_pdl(
                    hc_mix_up_reduce_splitk_kernel<4>,
                    dim3(static_cast<unsigned int>((dim_per_stream + 1) / 2)), dim3(256), 0, stream,
                    h_normed, w_up, part_hidden, w_inj ? part_inj : nullptr,
                    x_in_out, inj_out, rows, streams, dim_per_stream, lowrank, split_k);
            }
            return qwen::check_cuda(err, ops, "qwen_hc_mix_decode_splitk");
        }
    }
    void* ws = nullptr;
    if (int rc = qwen::check_cuda(
            acquire_cached_ops_workspace(dev, static_cast<size_t>(max_tile) * lowrank * sizeof(float), &ws),
            ops, "acquire cached HC mix decode hidden")) {
        return rc;
    }
    float* hidden_buf = static_cast<float*>(ws);
    const int32_t down_blocks = lowrank + (w_inj ? streams : 0);
    const int32_t up_blocks = (dim_per_stream + 7) / 8;

    cudaError_t err = cudaSuccess;
    for (int32_t r0 = 0; r0 < rows; r0 += 16) {
        const int32_t r_tile = std::min<int32_t>(16, rows - r0);
        const uint16_t* hn_ptr = h_normed + static_cast<int64_t>(r0) * dim;
        uint16_t* xo_ptr = x_in_out + static_cast<int64_t>(r0) * dim_per_stream;
        float* io_ptr = inj_out ? (inj_out + static_cast<int64_t>(r0) * streams) : nullptr;

        err = qwen::launch_with_pdl(
            hc_mix_down_kernel, dim3(static_cast<unsigned int>(down_blocks)), dim3(256), 0, stream,
            hn_ptr, w_down, w_inj, hidden_buf, io_ptr, r_tile, streams, dim, lowrank);
        if (err != cudaSuccess) break;

        err = qwen::launch_with_pdl(
            hc_mix_up_reduce_kernel, dim3(static_cast<unsigned int>(up_blocks)), dim3(256), 0, stream,
            hn_ptr, w_up, hidden_buf, xo_ptr, r_tile, streams, dim_per_stream, lowrank);
        if (err != cudaSuccess) break;
    }
    return qwen::check_cuda(err, ops, "qwen_hc_mix_decode");
}

extern "C" int32_t qwen_hc_mix_decode_fp8(
    const uint16_t* h_normed,
    const uint8_t* w_down_fp8, const float* w_down_scales,
    const uint8_t* w_up_fp8, const float* w_up_scales,
    const uint16_t* w_inj_bf16, uint16_t* x_in_out, float* inj_out,
    int32_t rows, int32_t streams, int32_t dim_per_stream, int32_t lowrank,
    cudaStream_t stream) {
    if (!h_normed || !w_down_fp8 || !w_down_scales || !w_up_fp8 || !w_up_scales || !x_in_out)
        return qwen::set_error(ops, "HC mix decode FP8 pointers must be non-null");
    if (rows <= 0 || streams <= 0 || dim_per_stream <= 0 || lowrank <= 0 || lowrank > 256)
        return qwen::set_error(ops, "HC mix decode FP8 requires positive shape and lowrank <= 256");
    if ((w_inj_bf16 != nullptr) != (inj_out != nullptr))
        return qwen::set_error(ops, "HC mix decode FP8 w_inj and inj_out must both be null or non-null");

    const int32_t dim = streams * dim_per_stream;
    const int32_t max_tile = std::min<int32_t>(rows, 16);
    int dev = 0;
    if (int rc = qwen::check_cuda(cudaGetDevice(&dev), ops, "cudaGetDevice(hc_mix_decode_fp8)")) {
        return rc;
    }
    constexpr int32_t kSplitK = 16;
    const bool use_splitk = (dim >= 4096) && ((dim & 255) == 0) && (streams <= 16);
    if (use_splitk) {
        auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
        const size_t part_h_bytes = align256(static_cast<size_t>(max_tile) * lowrank * kSplitK * sizeof(float));
        const size_t part_i_bytes = w_inj_bf16
            ? align256(static_cast<size_t>(max_tile) * streams * kSplitK * sizeof(float))
            : 0ull;
        void* ws = nullptr;
        if (int rc = qwen::check_cuda(
                acquire_cached_ops_workspace(dev, part_h_bytes + part_i_bytes, &ws),
                ops, "acquire cached HC mix decode FP8 splitk ws")) {
            return rc;
        }
        float* part_hidden = static_cast<float*>(ws);
        float* part_inj = w_inj_bf16
            ? reinterpret_cast<float*>(static_cast<uint8_t*>(ws) + part_h_bytes)
            : nullptr;
        const int32_t row_blocks = (lowrank + (w_inj_bf16 ? streams : 0) + 3) >> 2;
        const dim3 down_grid(static_cast<unsigned int>(kSplitK), static_cast<unsigned int>(row_blocks));
        const bool fast_up64 = (lowrank <= 64) && ((lowrank & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(w_up_fp8) & 15u) == 0u);
        const bool fast_up256 = (lowrank == 256) && (streams == 4) &&
            ((reinterpret_cast<uintptr_t>(w_up_fp8) & 15u) == 0u);
        const int32_t up_blocks = fast_up64
            ? ((dim_per_stream + 31) >> 5)
            : ((dim_per_stream + 7) >> 3);

        cudaError_t err = cudaSuccess;
        for (int32_t r0 = 0; r0 < rows; r0 += 16) {
            const int32_t r_tile = std::min<int32_t>(16, rows - r0);
            const uint16_t* hn_ptr = h_normed + static_cast<int64_t>(r0) * dim;
            uint16_t* xo_ptr = x_in_out + static_cast<int64_t>(r0) * dim_per_stream;
            float* io_ptr = inj_out ? (inj_out + static_cast<int64_t>(r0) * streams) : nullptr;

            if (r_tile == 1) {
                err = launch_hc_mix_splitk_tile<1, kSplitK>(
                    hn_ptr, w_down_fp8, w_down_scales, w_up_fp8, w_up_scales, w_inj_bf16,
                    part_hidden, part_inj, xo_ptr, io_ptr, r_tile, streams, dim, dim_per_stream,
                    lowrank, down_grid, up_blocks, fast_up64, fast_up256, stream);
            } else if (r_tile <= 4) {
                err = launch_hc_mix_splitk_tile<4, kSplitK>(
                    hn_ptr, w_down_fp8, w_down_scales, w_up_fp8, w_up_scales, w_inj_bf16,
                    part_hidden, part_inj, xo_ptr, io_ptr, r_tile, streams, dim, dim_per_stream,
                    lowrank, down_grid, up_blocks, fast_up64, fast_up256, stream);
            } else if (r_tile <= 8) {
                err = launch_hc_mix_splitk_tile<8, kSplitK>(
                    hn_ptr, w_down_fp8, w_down_scales, w_up_fp8, w_up_scales, w_inj_bf16,
                    part_hidden, part_inj, xo_ptr, io_ptr, r_tile, streams, dim, dim_per_stream,
                    lowrank, down_grid, up_blocks, fast_up64, fast_up256, stream);
            } else {
                err = launch_hc_mix_splitk_tile<16, kSplitK>(
                    hn_ptr, w_down_fp8, w_down_scales, w_up_fp8, w_up_scales, w_inj_bf16,
                    part_hidden, part_inj, xo_ptr, io_ptr, r_tile, streams, dim, dim_per_stream,
                    lowrank, down_grid, up_blocks, fast_up64, fast_up256, stream);
            }
            if (err != cudaSuccess) break;
        }
        return qwen::check_cuda(err, ops, "qwen_hc_mix_decode_fp8");
    }

    void* ws = nullptr;
    if (int rc = qwen::check_cuda(
            acquire_cached_ops_workspace(dev, static_cast<size_t>(max_tile) * lowrank * sizeof(float), &ws),
            ops, "acquire cached HC mix decode FP8 hidden")) {
        return rc;
    }
    float* hidden_buf = static_cast<float*>(ws);
    const int32_t down_blocks = (lowrank + (w_inj_bf16 ? streams : 0) + 3) >> 2;
    const int32_t up_blocks = (dim_per_stream + 7) / 8;

    cudaError_t err = cudaSuccess;
    for (int32_t r0 = 0; r0 < rows; r0 += 16) {
        const int32_t r_tile = std::min<int32_t>(16, rows - r0);
        const uint16_t* hn_ptr = h_normed + static_cast<int64_t>(r0) * dim;
        uint16_t* xo_ptr = x_in_out + static_cast<int64_t>(r0) * dim_per_stream;
        float* io_ptr = inj_out ? (inj_out + static_cast<int64_t>(r0) * streams) : nullptr;

        if (r_tile == 1) {
            err = qwen::launch_with_pdl(
                hc_mix_down_fp8_mr_kernel<1>, dim3(static_cast<unsigned int>(down_blocks)), dim3(128), 0, stream,
                hn_ptr, w_down_fp8, w_down_scales, w_inj_bf16, hidden_buf, io_ptr, r_tile, streams, dim, lowrank);
        } else if (r_tile <= 4) {
            err = qwen::launch_with_pdl(
                hc_mix_down_fp8_mr_kernel<4>, dim3(static_cast<unsigned int>(down_blocks)), dim3(128), 0, stream,
                hn_ptr, w_down_fp8, w_down_scales, w_inj_bf16, hidden_buf, io_ptr, r_tile, streams, dim, lowrank);
        } else if (r_tile <= 8) {
            err = qwen::launch_with_pdl(
                hc_mix_down_fp8_mr_kernel<8>, dim3(static_cast<unsigned int>(down_blocks)), dim3(128), 0, stream,
                hn_ptr, w_down_fp8, w_down_scales, w_inj_bf16, hidden_buf, io_ptr, r_tile, streams, dim, lowrank);
        } else {
            err = qwen::launch_with_pdl(
                hc_mix_down_fp8_mr_kernel<16>, dim3(static_cast<unsigned int>(down_blocks)), dim3(128), 0, stream,
                hn_ptr, w_down_fp8, w_down_scales, w_inj_bf16, hidden_buf, io_ptr, r_tile, streams, dim, lowrank);
        }
        if (err != cudaSuccess) break;

        err = qwen::launch_with_pdl(
            hc_mix_up_reduce_fp8_kernel, dim3(static_cast<unsigned int>(up_blocks)), dim3(256), 0, stream,
            hn_ptr, w_up_fp8, w_up_scales, hidden_buf, xo_ptr, r_tile, streams, dim_per_stream, lowrank);
        if (err != cudaSuccess) break;
    }
    return qwen::check_cuda(err, ops, "qwen_hc_mix_decode_fp8");
}

extern "C" int32_t qwen_hc_mix_decode_nvfp4(
    const uint16_t* h_normed,
    const uint8_t* w_down_fp4, const uint8_t* w_down_bs, const float* w_down_gs,
    const uint8_t* w_up_fp4, const uint8_t* w_up_bs, const float* w_up_gs,
    const uint16_t* w_inj_bf16, uint16_t* x_in_out, float* inj_out,
    int32_t rows, int32_t streams, int32_t dim_per_stream, int32_t lowrank,
    cudaStream_t stream) {
    if (!h_normed || !w_down_fp4 || !w_down_bs || !w_down_gs ||
        !w_up_fp4 || !w_up_bs || !w_up_gs || !x_in_out)
        return qwen::set_error(ops, "HC mix decode NVFP4 pointers must be non-null");
    if (rows <= 0 || streams <= 0 || dim_per_stream <= 0 || lowrank <= 0 || lowrank > 256 ||
        ((streams * dim_per_stream) & 15) != 0 || (lowrank & 15) != 0)
        return qwen::set_error(ops, "HC mix decode NVFP4 requires positive shape, lowrank <= 256, dim/lowrank % 16 == 0");
    if ((w_inj_bf16 != nullptr) != (inj_out != nullptr))
        return qwen::set_error(ops, "HC mix decode NVFP4 w_inj and inj_out must both be null or non-null");

    const int32_t dim = streams * dim_per_stream;
    const int32_t max_tile = std::min<int32_t>(rows, 16);
    int dev = 0;
    if (int rc = qwen::check_cuda(cudaGetDevice(&dev), ops, "cudaGetDevice(hc_mix_decode_nvfp4)")) return rc;

    constexpr int32_t kSplitK = 16;
    constexpr int32_t kSplitKMulti = 8;
    const bool use_splitk = (dim >= 4096) && ((dim & 255) == 0) && (lowrank == 256) && (streams == 4) &&
        ((reinterpret_cast<uintptr_t>(w_down_fp4) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_up_fp4) & 7u) == 0u);
    if (use_splitk) {
        auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
        const size_t part_h_bytes = align256(static_cast<size_t>(max_tile) * lowrank * kSplitK * sizeof(float));
        const size_t part_i_bytes = w_inj_bf16
            ? align256(static_cast<size_t>(max_tile) * streams * kSplitK * sizeof(float))
            : 0ull;
        const size_t hidden_f16_bytes = align256(static_cast<size_t>(max_tile) * lowrank * sizeof(uint16_t));
        void* ws_sk = nullptr;
        if (int rc = qwen::check_cuda(
                acquire_cached_ops_workspace(dev, part_h_bytes + part_i_bytes + hidden_f16_bytes, &ws_sk),
                ops, "acquire cached HC mix decode NVFP4 splitk ws")) {
            return rc;
        }
        float* part_hidden = static_cast<float*>(ws_sk);
        float* part_inj = w_inj_bf16
            ? reinterpret_cast<float*>(static_cast<uint8_t*>(ws_sk) + part_h_bytes)
            : nullptr;
        uint16_t* hidden_f16 = reinterpret_cast<uint16_t*>(
            static_cast<uint8_t*>(ws_sk) + part_h_bytes + part_i_bytes);

        const bool can_turnstile = ops_decode_opt_enabled() && (rows > 1) &&
            (dim >= 8192) && ((dim % 8192) == 0) &&
            ((reinterpret_cast<uintptr_t>(h_normed) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_down_fp4) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_up_fp4) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(x_in_out) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_down_bs) & 1u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_up_bs) & 1u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_down_gs) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_up_gs) & 7u) == 0u) &&
            (w_inj_bf16 == nullptr || ((reinterpret_cast<uintptr_t>(w_inj_bf16) & 15u) == 0u));
        int32_t* done_cnt = nullptr;
        if (can_turnstile) {
            if (int rc = qwen::check_cuda(
                    acquire_hc_mix_turnstile_counters(dev, &done_cnt),
                    ops, "acquire HC mix turnstile counters")) {
                return rc;
            }
        }

        const int32_t row_blocks = (lowrank + (w_inj_bf16 ? streams : 0) + 3) >> 2;
        const dim3 down_grid(static_cast<unsigned int>(kSplitK), static_cast<unsigned int>(row_blocks));
        const dim3 down_grid_multi(static_cast<unsigned int>(kSplitKMulti), static_cast<unsigned int>(row_blocks));
        cudaError_t err = cudaSuccess;
        for (int32_t r0 = 0; r0 < rows; r0 += 16) {
            const int32_t r_tile = std::min<int32_t>(16, rows - r0);
            const uint16_t* hn_ptr = h_normed + static_cast<int64_t>(r0) * dim;
            uint16_t* xo_ptr = x_in_out + static_cast<int64_t>(r0) * dim_per_stream;
            float* io_ptr = inj_out ? (inj_out + static_cast<int64_t>(r0) * streams) : nullptr;
            if (r_tile == 1) {
                err = launch_hc_mix_nvfp4_splitk_tile<1, kSplitK>(
                    hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_up_fp4, w_up_bs, w_up_gs, w_inj_bf16,
                    part_hidden, part_inj, xo_ptr, io_ptr, r_tile, streams, dim, dim_per_stream, lowrank, down_grid, stream);
            } else if (can_turnstile) {
                if (r_tile <= 4) {
                    err = launch_hc_mix_nvfp4_tc_turnstile_tile<4>(
                        hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_up_fp4, w_up_bs, w_up_gs, w_inj_bf16,
                        part_hidden, part_inj, hidden_f16, done_cnt, xo_ptr, io_ptr, r_tile, dim, dim_per_stream, stream);
                } else if (r_tile <= 8) {
                    err = launch_hc_mix_nvfp4_tc_turnstile_tile<8>(
                        hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_up_fp4, w_up_bs, w_up_gs, w_inj_bf16,
                        part_hidden, part_inj, hidden_f16, done_cnt, xo_ptr, io_ptr, r_tile, dim, dim_per_stream, stream);
                } else {
                    err = launch_hc_mix_nvfp4_tc_turnstile_tile<16>(
                        hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_up_fp4, w_up_bs, w_up_gs, w_inj_bf16,
                        part_hidden, part_inj, hidden_f16, done_cnt, xo_ptr, io_ptr, r_tile, dim, dim_per_stream, stream);
                }
            } else if (r_tile <= 4) {
                err = launch_hc_mix_nvfp4_splitk_tile<4, kSplitKMulti>(
                    hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_up_fp4, w_up_bs, w_up_gs, w_inj_bf16,
                    part_hidden, part_inj, xo_ptr, io_ptr, r_tile, streams, dim, dim_per_stream, lowrank, down_grid_multi, stream);
            } else if (r_tile <= 8) {
                err = launch_hc_mix_nvfp4_splitk_tile<8, kSplitKMulti>(
                    hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_up_fp4, w_up_bs, w_up_gs, w_inj_bf16,
                    part_hidden, part_inj, xo_ptr, io_ptr, r_tile, streams, dim, dim_per_stream, lowrank, down_grid_multi, stream);
            } else {
                err = launch_hc_mix_nvfp4_splitk_tile<16, kSplitKMulti>(
                    hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_up_fp4, w_up_bs, w_up_gs, w_inj_bf16,
                    part_hidden, part_inj, xo_ptr, io_ptr, r_tile, streams, dim, dim_per_stream, lowrank, down_grid_multi, stream);
            }
            if (err != cudaSuccess) break;
        }
        return qwen::check_cuda(err, ops, "qwen_hc_mix_decode_nvfp4(splitk)");
    }

    void* ws = nullptr;
    if (int rc = qwen::check_cuda(
            acquire_cached_ops_workspace(dev, static_cast<size_t>(max_tile) * lowrank * sizeof(float), &ws),
            ops, "acquire cached HC mix decode NVFP4 hidden")) {
        return rc;
    }
    float* hidden_buf = static_cast<float*>(ws);
    const int32_t down_blocks = (lowrank + (w_inj_bf16 ? streams : 0) + 3) >> 2;
    const int32_t up_blocks = (dim_per_stream + 7) / 8;

    cudaError_t err = cudaSuccess;
    for (int32_t r0 = 0; r0 < rows; r0 += 16) {
        const int32_t r_tile = std::min<int32_t>(16, rows - r0);
        const uint16_t* hn_ptr = h_normed + static_cast<int64_t>(r0) * dim;
        uint16_t* xo_ptr = x_in_out + static_cast<int64_t>(r0) * dim_per_stream;
        float* io_ptr = inj_out ? (inj_out + static_cast<int64_t>(r0) * streams) : nullptr;

        if (r_tile == 1) {
            err = qwen::launch_with_pdl(hc_mix_down_nvfp4_mr_kernel<1>, dim3(static_cast<unsigned int>(down_blocks)), dim3(128), 0, stream,
                hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_inj_bf16, hidden_buf, io_ptr, r_tile, streams, dim, lowrank);
        } else if (r_tile <= 4) {
            err = qwen::launch_with_pdl(hc_mix_down_nvfp4_mr_kernel<4>, dim3(static_cast<unsigned int>(down_blocks)), dim3(128), 0, stream,
                hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_inj_bf16, hidden_buf, io_ptr, r_tile, streams, dim, lowrank);
        } else if (r_tile <= 8) {
            err = qwen::launch_with_pdl(hc_mix_down_nvfp4_mr_kernel<8>, dim3(static_cast<unsigned int>(down_blocks)), dim3(128), 0, stream,
                hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_inj_bf16, hidden_buf, io_ptr, r_tile, streams, dim, lowrank);
        } else {
            err = qwen::launch_with_pdl(hc_mix_down_nvfp4_mr_kernel<16>, dim3(static_cast<unsigned int>(down_blocks)), dim3(128), 0, stream,
                hn_ptr, w_down_fp4, w_down_bs, w_down_gs, w_inj_bf16, hidden_buf, io_ptr, r_tile, streams, dim, lowrank);
        }
        if (err != cudaSuccess) break;

        err = qwen::launch_with_pdl(hc_mix_up_reduce_nvfp4_kernel, dim3(static_cast<unsigned int>(up_blocks)), dim3(256), 0, stream,
            hn_ptr, w_up_fp4, w_up_bs, w_up_gs, hidden_buf, xo_ptr, r_tile, streams, dim_per_stream, lowrank);
        if (err != cudaSuccess) break;
    }
    return qwen::check_cuda(err, ops, "qwen_hc_mix_decode_nvfp4");
}

extern "C" int32_t qwen_embed_to_hc_streams_i32(
    const uint16_t* embedding, const int32_t* token_ids, uint16_t* hc_hidden_out,
    int32_t batch_size, int32_t hc_count, int32_t hidden_size, int32_t vocab_size,
    cudaStream_t stream) {
    if (!embedding || !token_ids || !hc_hidden_out)
        return qwen::set_error(ops, "embed_to_hc_streams_i32 pointers must be non-null");
    if (batch_size <= 0 || hc_count <= 0 || hidden_size <= 0 || vocab_size <= 0)
        return qwen::set_error(ops, "embed_to_hc_streams_i32 dimensions must be positive");
    const cudaError_t err = qwen::launch_with_pdl(
        embed_to_hc_streams_i32_kernel,
        dim3(static_cast<unsigned int>(batch_size)), dim3(256), 0, stream,
        embedding, token_ids, hc_hidden_out, hc_count, hidden_size, vocab_size);
    return qwen::check_cuda(err, ops, "qwen_embed_to_hc_streams_i32");
}

extern "C" int32_t qwen_build_leading_rope_i32(
    const int32_t* positions, float* cos_out, float* sin_out,
    int32_t batch_size, int32_t rotary_dim, float rope_theta,
    cudaStream_t stream) {
    if (!positions || !cos_out || !sin_out)
        return qwen::set_error(ops, "build_leading_rope_i32 pointers must be non-null");
    if (batch_size <= 0 || rotary_dim < 2 || (rotary_dim % 2) != 0 || rotary_dim > 256)
        return qwen::set_error(ops, "build_leading_rope_i32 invalid rotary_dim (2..256 even)");
    const cudaError_t err = qwen::launch_with_pdl(
        build_leading_rope_i32_kernel,
        dim3(static_cast<unsigned int>(batch_size)), dim3(128), 0, stream,
        positions, cos_out, sin_out, rotary_dim, rope_theta);
    return qwen::check_cuda(err, ops, "qwen_build_leading_rope_i32");
}

extern "C" int32_t qwen_ple_dequant_scale(
    const uint8_t* fp8_in, const uint16_t* weight_scale_bf16,
    uint16_t* bf16_out, int64_t num_elems, cudaStream_t stream) {
    if (!fp8_in || !weight_scale_bf16 || !bf16_out)
        return qwen::set_error(ops, "PLE dequant pointers must be non-null");
    if (num_elems <= 0)
        return qwen::set_error(ops, "PLE dequant num_elems must be positive");
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(fp8_in) | reinterpret_cast<uintptr_t>(bf16_out)) & 15u) == 0u);
    const int64_t work_items = aligned16 ? std::max<int64_t>(1, (num_elems + 15) >> 4) : num_elems;
    const int64_t blocks = std::min<int64_t>(65535, (work_items + 255) / 256);
    const cudaError_t err = qwen::launch_with_pdl(
        ple_dequant_scale_kernel,
        dim3(static_cast<unsigned int>(blocks)), dim3(256), 0, stream,
        fp8_in, weight_scale_bf16, bf16_out, num_elems);
    return qwen::check_cuda(err, ops, "qwen_ple_dequant_scale");
}

extern "C" int32_t qwen_ple_dequant_nf4(
    const uint8_t* packed_nf4, const uint16_t* block_scales_f16,
    const uint16_t* channel_scales_f16, uint16_t* bf16_out,
    int32_t rows, int32_t cols, cudaStream_t stream) {
    if (!packed_nf4 || !block_scales_f16 || !channel_scales_f16 || !bf16_out)
        return qwen::set_error(ops, "PLE NF4 dequant pointers must be non-null");
    if (rows <= 0 || cols <= 0)
        return qwen::set_error(ops, "PLE NF4 dequant dimensions must be positive");
    const int64_t packed_stride = (static_cast<int64_t>(cols) + 1) >> 1;
    int32_t threads = 32;
    while (threads < 256 && static_cast<int64_t>(threads) < packed_stride) threads <<= 1;
    const cudaError_t err = qwen::launch_with_pdl(
        ple_dequant_nf4_kernel,
        dim3(static_cast<unsigned int>(rows)), dim3(static_cast<unsigned int>(threads)), 0, stream,
        packed_nf4, block_scales_f16, channel_scales_f16, bf16_out, cols);
    return qwen::check_cuda(err, ops, "qwen_ple_dequant_nf4");
}

extern "C" int32_t qwen_ple_dequant_nf4_interleaved(
    const uint8_t* interleaved_rows, const uint16_t* channel_scales_f16,
    const float* codebook_f32, uint16_t* bf16_out,
    int32_t rows, int32_t cols, cudaStream_t stream) {
    if (!interleaved_rows || !channel_scales_f16 || !bf16_out)
        return qwen::set_error(ops, "PLE NF4 interleaved dequant pointers must be non-null");
    if (rows <= 0 || cols <= 0)
        return qwen::set_error(ops, "PLE NF4 interleaved dequant dimensions must be positive");
    const int64_t packed_stride = (static_cast<int64_t>(cols) + 1) >> 1;
    int32_t threads = 32;
    while (threads < 256 && static_cast<int64_t>(threads) < packed_stride) threads <<= 1;
    const cudaError_t err = qwen::launch_with_pdl(
        ple_dequant_nf4_interleaved_kernel,
        dim3(static_cast<unsigned int>(rows)), dim3(static_cast<unsigned int>(threads)), 0, stream,
        interleaved_rows, channel_scales_f16, codebook_f32, bf16_out, cols);
    return qwen::check_cuda(err, ops, "qwen_ple_dequant_nf4_interleaved");
}

extern "C" int32_t qwen_apply_leading_mrope_bf16(
    const uint16_t* in, uint16_t* out, const float* cos, const float* sin,
    int32_t rows, int32_t heads, int32_t head_dim, int32_t rotary_dim,
    cudaStream_t stream) {
    if (!in || !out || !cos || !sin)
        return qwen::set_error(ops, "MRoPE pointers must be non-null");
    if (rows <= 0 || heads <= 0 || head_dim <= 0 || rotary_dim < 2 ||
        (rotary_dim % 2) != 0 || rotary_dim > head_dim)
        return qwen::set_error(ops, "invalid MRoPE dimensions");
    const dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(heads));
    const cudaError_t err = qwen::launch_with_pdl(
        apply_leading_mrope_bf16_kernel, grid, dim3(128), 0, stream,
        in, out, cos, sin, heads, head_dim, rotary_dim);
    return qwen::check_cuda(err, ops, "qwen_apply_leading_mrope_bf16");
}

extern "C" int32_t qwen_gather_rows_bf16(
    const uint16_t* src, const int64_t* indices, uint16_t* dst,
    int32_t out_rows, int32_t cols, int32_t src_rows, cudaStream_t stream) {
    if (!src || !indices || !dst)
        return qwen::set_error(ops, "gather_rows_bf16 pointers must be non-null");
    if (out_rows <= 0 || cols <= 0 || src_rows <= 0)
        return qwen::set_error(ops, "gather_rows_bf16 shape must be positive");
    const cudaError_t err = qwen::launch_with_pdl(
        gather_rows_bf16_kernel,
        dim3(static_cast<unsigned int>(out_rows)), dim3(256), 0, stream,
        src, indices, dst, out_rows, cols, src_rows);
    return qwen::check_cuda(err, ops, "qwen_gather_rows_bf16");
}

extern "C" int32_t qwen_greedy_argmax(
    const float* logits, int32_t* out_ids,
    int32_t num_rows, int32_t vocab_size, cudaStream_t stream) {
    if (!logits || !out_ids)
        return qwen::set_error(ops, "greedy_argmax pointers must be non-null");
    if (num_rows <= 0 || vocab_size <= 0)
        return qwen::set_error(ops, "greedy_argmax shape must be positive");
    const cudaError_t err = qwen::launch_with_pdl(
        greedy_argmax_kernel,
        dim3(static_cast<unsigned int>(num_rows)), dim3(256), 0, stream,
        logits, out_ids, num_rows, vocab_size);
    return qwen::check_cuda(err, ops, "qwen_greedy_argmax");
}

extern "C" int32_t qwen_sample_top_k_top_p(
    const float* logits,
    const float* temperatures,
    const float* top_ps,
    const int32_t* top_ks,
    const int32_t* suppress_eos,
    const float* uniforms,
    int32_t* out_ids,
    int32_t* out_overflow,
    int32_t num_rows,
    int32_t vocab_size,
    cudaStream_t stream) {
    if (!logits || !temperatures || !top_ps || !top_ks || !suppress_eos || !uniforms || !out_ids || !out_overflow)
        return qwen::set_error(ops, "sample_top_k_top_p pointers must be non-null");
    if (num_rows <= 0 || vocab_size <= 0)
        return qwen::set_error(ops, "sample_top_k_top_p shape must be positive");
    cudaError_t err = cudaMemsetAsync(out_overflow, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) {
        return qwen::check_cuda(err, ops, "qwen_sample_top_k_top_p memset overflow");
    }
    err = qwen::launch_with_pdl(
        sample_top_k_top_p_kernel,
        dim3(static_cast<unsigned int>(num_rows)), dim3(512), 0, stream,
        logits, temperatures, top_ps, top_ks, suppress_eos, uniforms,
        out_ids, out_overflow, num_rows, vocab_size);
    return qwen::check_cuda(err, ops, "qwen_sample_top_k_top_p");
}

extern "C" int32_t qwen_lm_head_fp8_argmax(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* row_scales,
    int32_t* out_ids,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (!x_bf16 || !w_fp8 || !row_scales || !out_ids)
        return qwen::set_error(ops, "qwen_lm_head_fp8_argmax pointers must be non-null");
    if (num_rows <= 0 || vocab_size <= 0 || hidden_size <= 0)
        return qwen::set_error(ops, "qwen_lm_head_fp8_argmax dimensions must be positive");

    int dev = 0;
    if (int rc = qwen::check_cuda(cudaGetDevice(&dev), ops, "cudaGetDevice(lm_head_fp8_argmax)")) {
        return rc;
    }
    const bool enable_pdl = qwen::qwen_pdl_enabled();
    const int32_t total_tiles = (vocab_size + 31) / 32;
    const int32_t num_blocks = std::min<int32_t>(qwen::dense_fp8::kLmHeadArgmaxMaxBlocks, std::max<int32_t>(1, total_tiles));
    const int32_t max_tile = std::min<int32_t>(16, num_rows);
    auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
    const size_t val_bytes = align256(static_cast<size_t>(max_tile) * num_blocks * sizeof(float));
    const size_t idx_bytes = align256(static_cast<size_t>(max_tile) * num_blocks * sizeof(int32_t));
    const size_t req_bytes = val_bytes + idx_bytes;

    void* ws = workspace;
    if (!ws) {
        if (int rc = qwen::check_cuda(
                acquire_cached_ops_workspace(dev, std::max<size_t>(req_bytes, 65536), &ws),
                ops, "acquire cached lm_head_fp8_argmax workspace")) {
            return rc;
        }
    } else if (workspace_bytes < req_bytes) {
        return qwen::set_error(ops, "qwen_lm_head_fp8_argmax workspace_bytes smaller than required");
    }

    auto* block_vals = static_cast<float*>(ws);
    auto* block_idxs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws) + val_bytes);

    cudaError_t err = cudaSuccess;
    for (int32_t r0 = 0; r0 < num_rows; r0 += 16) {
        const int32_t m_tile = std::min<int32_t>(16, num_rows - r0);
        err = qwen::dense_fp8::launch_lm_head_fp8_argmax_tile(
            x_bf16 + static_cast<int64_t>(r0) * hidden_size,
            w_fp8,
            row_scales,
            out_ids + r0,
            block_vals,
            block_idxs,
            m_tile,
            vocab_size,
            hidden_size,
            num_blocks,
            enable_pdl,
            stream);
        if (err != cudaSuccess) break;
    }
    return qwen::check_cuda(err, ops, "qwen_lm_head_fp8_argmax");
}

extern "C" int32_t qwen_lm_head_fp8_block128_argmax(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* block_scales,
    int32_t* out_ids,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (!x_bf16 || !w_fp8 || !block_scales || !out_ids)
        return qwen::set_error(ops, "qwen_lm_head_fp8_block128_argmax pointers must be non-null");
    if (num_rows <= 0 || vocab_size <= 0 || hidden_size <= 0)
        return qwen::set_error(ops, "qwen_lm_head_fp8_block128_argmax dimensions must be positive");

    int dev = 0;
    if (int rc = qwen::check_cuda(cudaGetDevice(&dev), ops, "cudaGetDevice(lm_head_fp8_block128_argmax)")) {
        return rc;
    }
    const bool enable_pdl = qwen::qwen_pdl_enabled();
    const int32_t total_tiles = (vocab_size + 31) / 32;
    const int32_t num_blocks = std::min<int32_t>(qwen::dense_fp8::kLmHeadArgmaxMaxBlocks, std::max<int32_t>(1, total_tiles));
    const int32_t max_tile = std::min<int32_t>(16, num_rows);
    auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
    const size_t val_bytes = align256(static_cast<size_t>(max_tile) * num_blocks * sizeof(float));
    const size_t idx_bytes = align256(static_cast<size_t>(max_tile) * num_blocks * sizeof(int32_t));
    const size_t req_bytes = val_bytes + idx_bytes;

    void* ws = workspace;
    if (!ws) {
        if (int rc = qwen::check_cuda(
                acquire_cached_ops_workspace(dev, std::max<size_t>(req_bytes, 65536), &ws),
                ops, "acquire cached lm_head_fp8_block128_argmax workspace")) {
            return rc;
        }
    } else if (workspace_bytes < req_bytes) {
        return qwen::set_error(ops, "qwen_lm_head_fp8_block128_argmax workspace_bytes smaller than required");
    }

    auto* block_vals = static_cast<float*>(ws);
    auto* block_idxs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws) + val_bytes);

    cudaError_t err = cudaSuccess;
    for (int32_t r0 = 0; r0 < num_rows; r0 += 16) {
        const int32_t m_tile = std::min<int32_t>(16, num_rows - r0);
        err = qwen::dense_fp8::launch_lm_head_fp8_block128_argmax_tile(
            x_bf16 + static_cast<int64_t>(r0) * hidden_size,
            w_fp8,
            block_scales,
            out_ids + r0,
            block_vals,
            block_idxs,
            m_tile,
            vocab_size,
            hidden_size,
            num_blocks,
            enable_pdl,
            stream);
        if (err != cudaSuccess) break;
    }
    return qwen::check_cuda(err, ops, "qwen_lm_head_fp8_block128_argmax");
}
extern "C" int32_t qwen_lm_head_nvfp4_argmax(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    int32_t* out_ids,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (!x_bf16 || !w_fp4 || !w_block_sc || !row_gs || !out_ids)
        return qwen::set_error(ops, "qwen_lm_head_nvfp4_argmax pointers must be non-null");
    if (num_rows <= 0 || vocab_size <= 0 || hidden_size <= 0 || (hidden_size & 15) != 0)
        return qwen::set_error(ops, "qwen_lm_head_nvfp4_argmax requires positive dims and hidden_size % 16 == 0");

    int dev = 0;
    if (int rc = qwen::check_cuda(cudaGetDevice(&dev), ops, "cudaGetDevice(lm_head_nvfp4_argmax)")) {
        return rc;
    }
    const bool enable_pdl = qwen::qwen_pdl_enabled();
    const int32_t max_tile = std::min<int32_t>(16, num_rows);
    const bool tc_aligned = ((hidden_size & 127) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u);
    const bool use_tc_argmax = tc_aligned &&
        ((max_tile > 4 && max_tile <= 8 && hidden_size <= 2048) || (max_tile > 8));
    const int32_t rows_per_cta = use_tc_argmax ? 64 : ((max_tile > 4 && max_tile <= 8) ? 8 : 16);
    const int32_t total_tiles = (vocab_size + rows_per_cta - 1) / rows_per_cta;
    // Standard caller workspace is 65,536 B (holds 16 * 376 * 8 = 48,128 B with 256B align).
    // Derive ws_cap_blocks from available bytes so M = 9..32 (max_tile = 16) can run all 376
    // persistent CTAs instead of artificially capping at 4096 / 16 = 256 CTAs.
    const size_t avail_ws_bytes = workspace ? workspace_bytes : 65536ull;
    const size_t usable_ws_bytes = (avail_ws_bytes > 512ull) ? (avail_ws_bytes - 512ull) : 0ull;
    const size_t ws_cap_raw = usable_ws_bytes / (static_cast<size_t>(max_tile) * 8ull);
    const int32_t ws_cap_blocks = std::max<int32_t>(
        1, static_cast<int32_t>(std::min<size_t>(ws_cap_raw, 1024ull)));
    // For persistent FP16-TC argmax (5 <= M <= 8 FullK=2048 and 9 <= M <= 32 streaming BK=128),
    // cap at 376 CTAs (2 * 188 SMs on Blackwell) for 1 balanced persistent wave.
    const int32_t sm_wave_cap =
        (use_tc_argmax || (max_tile > 4 && max_tile <= 8 && hidden_size <= 2048)) ? 376 : 752;
    const int32_t max_blocks = std::min<int32_t>(sm_wave_cap, ws_cap_blocks);
    const int32_t num_blocks = std::min<int32_t>(max_blocks, std::max<int32_t>(1, total_tiles));
    auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
    const size_t val_bytes = align256(static_cast<size_t>(max_tile) * num_blocks * sizeof(float));
    const size_t idx_bytes = align256(static_cast<size_t>(max_tile) * num_blocks * sizeof(int32_t));
    const size_t req_bytes = val_bytes + idx_bytes;

    void* ws = workspace;
    if (!ws) {
        if (int rc = qwen::check_cuda(
                acquire_cached_ops_workspace(dev, std::max<size_t>(req_bytes, 65536), &ws),
                ops, "acquire cached lm_head_nvfp4_argmax workspace")) {
            return rc;
        }
    } else if (workspace_bytes < req_bytes) {
        return qwen::set_error(ops, "qwen_lm_head_nvfp4_argmax workspace_bytes smaller than required");
    }

    auto* block_vals = static_cast<float*>(ws);
    auto* block_idxs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws) + val_bytes);

    cudaError_t err = cudaSuccess;
    for (int32_t r0 = 0; r0 < num_rows; r0 += 16) {
        const int32_t m_tile = std::min<int32_t>(16, num_rows - r0);
        err = qwen::dense_nvfp4::launch_lm_head_nvfp4_argmax_tile(
            x_bf16 + static_cast<int64_t>(r0) * hidden_size,
            w_fp4,
            w_block_sc,
            row_gs,
            out_ids + r0,
            block_vals,
            block_idxs,
            m_tile,
            vocab_size,
            hidden_size,
            num_blocks,
            enable_pdl,
            stream);
        if (err != cudaSuccess) break;
    }
    return qwen::check_cuda(err, ops, "qwen_lm_head_nvfp4_argmax");
}

namespace {

template <int MaxM, int RowsPerWarp, int kFullKOverride = 0>
__global__ void __launch_bounds__(128) lm_head_bf16_block_argmax_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t num_blocks
) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kTileRows = 4 * RowsPerWarp;
    const int32_t total_tiles = (V + kTileRows - 1) / kTileRows;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    constexpr int32_t kMaxFullK = (kFullKOverride > 0)
        ? kFullKOverride
        : ((MaxM == 1) ? 4096 : ((MaxM <= 8) ? 2048 : 512));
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
            qwen::dense_fp8::stage_x_bf16_chunk<kMaxFullK>(
                x_bf16, s_x_raw + t * smem_row_stride, t, 0, K, K, tid, 128);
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
        const uint16_t* w_rows[RowsPerWarp];
        bool w_aligned16[RowsPerWarp];
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int32_t nr = n_base + r;
            w_rows[r] = (nr < V) ? (w_bf16 + static_cast<int64_t>(nr) * K) : nullptr;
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
                const bool all_valid_aligned = (n_base + RowsPerWarp <= V) && w_aligned16[0] && ((K & 7) == 0);
                for (int32_t step_off = 0; step_off < K; step_off += 256) {
                    const int32_t k_off = step_off + lane * 8;
                    if (k_off >= K) break;
                    const int32_t s_off = qwen::dense_fp8::pad136_idx(k_off);

                    if (k_off + 8 <= K && all_valid_aligned) {
                        uint4 raw_w[RowsPerWarp];
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            raw_w[r] = qwen::dense_fp8::ld_global_stream_uint4(w_rows[r] + k_off);
                        }
                        #pragma unroll
                        for (int t = 0; t < MaxM; ++t) {
                            if (t >= M) break;
                            const uint4 x_u4 = *reinterpret_cast<const uint4*>(
                                &s_x_raw[t * smem_row_stride + s_off]);
                            float xf[8];
                            qwen::dense_fp8::unpack_u4_bf16_to_f32x8(x_u4, xf);
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                float wf[8];
                                qwen::dense_fp8::unpack_u4_bf16_to_f32x8(raw_w[r], wf);
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    acc[t][r] = fmaf(wf[j], xf[j], acc[t][r]);
                                }
                            }
                        }
                    } else {
                        const int32_t rem = min(8, K - k_off);
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            if (w_rows[r] == nullptr) continue;
                            for (int32_t j = 0; j < rem; ++j) {
                                const float wv = qwen::bf16_to_f32(__ldg(w_rows[r] + k_off + j));
                                for (int t = 0; t < M; ++t) {
                                    const float xv = qwen::bf16_to_f32(
                                        s_x_raw[t * smem_row_stride + qwen::dense_fp8::pad136_idx(k_off + j)]);
                                    acc[t][r] = fmaf(wv, xv, acc[t][r]);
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
                    qwen::dense_fp8::stage_x_bf16_chunk<512>(
                        x_bf16, s_x_raw + t * smem_row_stride, t, k_base, k_rem, K, tid, 128);
                }
                __syncthreads();
                if (n_base < V) {
                    for (int32_t step_off = 0; step_off < k_rem; step_off += 256) {
                        const int32_t k_local = step_off + lane * 8;
                        if (k_local >= k_rem) break;
                        const int32_t k_off = k_base + k_local;
                        const int32_t s_off = qwen::dense_fp8::pad136_idx(k_local);
                        const bool all_valid_aligned = (n_base + RowsPerWarp <= V) && w_aligned16[0] &&
                            ((K & 7) == 0) && (k_off + 8 <= K);
                        if (all_valid_aligned) {
                            uint4 raw_w[RowsPerWarp];
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                raw_w[r] = qwen::dense_fp8::ld_global_stream_uint4(w_rows[r] + k_off);
                            }
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                const uint4 x_u4 = *reinterpret_cast<const uint4*>(
                                    &s_x_raw[t * smem_row_stride + s_off]);
                                float xf[8];
                                qwen::dense_fp8::unpack_u4_bf16_to_f32x8(x_u4, xf);
                                #pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    float wf[8];
                                    qwen::dense_fp8::unpack_u4_bf16_to_f32x8(raw_w[r], wf);
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        acc[t][r] = fmaf(wf[j], xf[j], acc[t][r]);
                                    }
                                }
                            }
                        } else {
                            const int32_t rem = min(8, k_rem - k_local);
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (w_rows[r] == nullptr) continue;
                                for (int32_t j = 0; j < rem; ++j) {
                                    const float wv = qwen::bf16_to_f32(__ldg(w_rows[r] + k_off + j));
                                    for (int t = 0; t < M; ++t) {
                                        const float xv = qwen::bf16_to_f32(
                                            s_x_raw[t * smem_row_stride + qwen::dense_fp8::pad136_idx(k_local + j)]);
                                        acc[t][r] = fmaf(wv, xv, acc[t][r]);
                                    }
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
            #pragma unroll
            for (int t = 0; t < MaxM; ++t) {
                if (t >= M) break;
                const float sum = qwen::warp_sum(acc[t][r]);
                if (lane == 0) {
                    consider(t, sum, nr);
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

inline cudaError_t launch_lm_head_bf16_argmax_tile(
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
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
                lm_head_bf16_block_argmax_kernel<1, kRowsPerWarp, 2048>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_bf16, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else {
            err = qwen::dense_fp8::launch_dense_pdl_aware(
                lm_head_bf16_block_argmax_kernel<1, kRowsPerWarp, 4096>, grid1, block1, 0, stream, enable_pdl,
                x_bf16, w_bf16, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        }
    } else if (m <= 4) {
        err = qwen::dense_fp8::launch_dense_pdl_aware(
            lm_head_bf16_block_argmax_kernel<4, kRowsPerWarp, 0>, grid1, block1, 0, stream, enable_pdl,
            x_bf16, w_bf16, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
    } else if (m <= 8) {
        err = qwen::dense_fp8::launch_dense_pdl_aware(
            lm_head_bf16_block_argmax_kernel<8, kRowsPerWarp, 0>, grid1, block1, 0, stream, enable_pdl,
            x_bf16, w_bf16, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
    } else {
        err = qwen::dense_fp8::launch_dense_pdl_aware(
            lm_head_bf16_block_argmax_kernel<16, kRowsPerWarp, 0>, grid1, block1, 0, stream, enable_pdl,
            x_bf16, w_bf16, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
    }
    if (err != cudaSuccess) return err;
    return qwen::dense_fp8::launch_dense_pdl_aware(
        qwen::dense_fp8::lm_head_argmax_reduce_kernel, dim3(static_cast<unsigned int>(m)), dim3(256), 0, stream, enable_pdl,
        block_vals, block_idxs, out_ids, m, num_blocks, vocab_size);
}

} // namespace

extern "C" int32_t qwen_lm_head_bf16_argmax(
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    int32_t* out_ids,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (!x_bf16 || !w_bf16 || !out_ids)
        return qwen::set_error(ops, "qwen_lm_head_bf16_argmax pointers must be non-null");
    if (num_rows <= 0 || vocab_size <= 0 || hidden_size <= 0)
        return qwen::set_error(ops, "qwen_lm_head_bf16_argmax dimensions must be positive");

    int dev = 0;
    if (int rc = qwen::check_cuda(cudaGetDevice(&dev), ops, "cudaGetDevice(lm_head_bf16_argmax)")) {
        return rc;
    }
    const bool enable_pdl = qwen::qwen_pdl_enabled();
    const int32_t total_tiles = (vocab_size + 15) / 16;
    const int32_t max_tile = std::min<int32_t>(16, num_rows);
    const size_t avail_ws_bytes = workspace ? workspace_bytes : 65536ull;
    const size_t usable_ws_bytes = (avail_ws_bytes > 512ull) ? (avail_ws_bytes - 512ull) : 0ull;
    const size_t ws_cap_raw = usable_ws_bytes / (static_cast<size_t>(max_tile) * 8ull);
    const int32_t ws_cap_blocks = std::max<int32_t>(
        1, static_cast<int32_t>(std::min<size_t>(ws_cap_raw, 1024ull)));
    const int32_t max_blocks = std::min<int32_t>(376, ws_cap_blocks);
    const int32_t num_blocks = std::min<int32_t>(max_blocks, std::max<int32_t>(1, total_tiles));
    auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
    const size_t val_bytes = align256(static_cast<size_t>(max_tile) * num_blocks * sizeof(float));
    const size_t idx_bytes = align256(static_cast<size_t>(max_tile) * num_blocks * sizeof(int32_t));
    const size_t req_bytes = val_bytes + idx_bytes;

    void* ws = workspace;
    if (!ws) {
        if (int rc = qwen::check_cuda(
                acquire_cached_ops_workspace(dev, std::max<size_t>(req_bytes, 65536), &ws),
                ops, "acquire cached lm_head_bf16_argmax workspace")) {
            return rc;
        }
    } else if (workspace_bytes < req_bytes) {
        return qwen::set_error(ops, "qwen_lm_head_bf16_argmax workspace_bytes smaller than required");
    }

    auto* block_vals = static_cast<float*>(ws);
    auto* block_idxs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws) + val_bytes);

    cudaError_t err = cudaSuccess;
    for (int32_t r0 = 0; r0 < num_rows; r0 += 16) {
        const int32_t m_tile = std::min<int32_t>(16, num_rows - r0);
        err = launch_lm_head_bf16_argmax_tile(
            x_bf16 + static_cast<int64_t>(r0) * hidden_size,
            w_bf16,
            out_ids + r0,
            block_vals,
            block_idxs,
            m_tile,
            vocab_size,
            hidden_size,
            num_blocks,
            enable_pdl,
            stream);
        if (err != cudaSuccess) break;
    }
    return qwen::check_cuda(err, ops, "qwen_lm_head_bf16_argmax");
}

extern "C" int32_t qwen_hc_prefill_act(
    uint16_t* hidden_bf16, int64_t hidden_elems,
    float* inj_f32, int64_t inj_elems, cudaStream_t stream) {
    const bool has_hidden = hidden_elems > 0;
    const bool has_inj = (inj_f32 != nullptr && inj_elems > 0);
    if (has_hidden && !hidden_bf16) {
        return qwen::set_error(ops, "qwen_hc_prefill_act hidden_bf16 must be non-null");
    }
    const bool hidden_vec8 = has_hidden &&
        ((hidden_elems & 7) == 0) && ((reinterpret_cast<uintptr_t>(hidden_bf16) & 15u) == 0u);
    if (hidden_vec8 && has_inj) {
        const int64_t n8 = hidden_elems >> 3;
        const int64_t work = (n8 > inj_elems) ? n8 : inj_elems;
        const uint32_t blocks = static_cast<uint32_t>((work + 255) / 256);
        const cudaError_t err = qwen::launch_with_pdl(
            hc_prefill_act_fused_vec8_kernel, dim3(blocks), dim3(256), 0, stream,
            hidden_bf16, n8, inj_f32, inj_elems);
        return qwen::check_cuda(err, ops, "qwen_hc_prefill_act(fused)");
    }
    if (has_hidden) {
        cudaError_t err = cudaSuccess;
        if (hidden_vec8) {
            const int64_t n8 = hidden_elems >> 3;
            const uint32_t blocks = static_cast<uint32_t>((n8 + 255) / 256);
            err = qwen::launch_with_pdl(
                hc_prefill_act_hidden_vec8_kernel, dim3(blocks), dim3(256), 0, stream,
                hidden_bf16, n8);
        } else {
            const uint32_t blocks = static_cast<uint32_t>((hidden_elems + 255) / 256);
            err = qwen::launch_with_pdl(
                hc_prefill_act_hidden_kernel, dim3(blocks), dim3(256), 0, stream,
                hidden_bf16, hidden_elems);
        }
        if (int rc = qwen::check_cuda(err, ops, "qwen_hc_prefill_act(hidden)")) return rc;
    }
    if (has_inj) {
        const uint32_t blocks = static_cast<uint32_t>((inj_elems + 255) / 256);
        const cudaError_t err = qwen::launch_with_pdl(
            hc_prefill_act_inj_kernel, dim3(blocks), dim3(256), 0, stream,
            inj_f32, inj_elems);
        if (int rc = qwen::check_cuda(err, ops, "qwen_hc_prefill_act(inj)")) return rc;
    }
    return QWEN_CUDA_OK;
}

// D2: Single-launch fused split + activation after concatenated [down; inject] prefill GEMM.
// Eliminates the redundant [rows, hc*h] x [hc*h, hc] cuBLASLt launch that re-read all 128 MiB of h_normed
// 81 times per prefill forward pass (10.37 GiB DRAM/L2 traffic!).
__global__ __launch_bounds__(256) void hc_prefill_split_act_kernel(
    const uint16_t* __restrict__ down_inj_bf16,
    uint16_t* __restrict__ hidden_bf16,
    float* __restrict__ inj_f32,
    int32_t rows,
    int32_t lowrank,
    int32_t hc,
    int32_t stride) {
    qwen::qwen_pdl_wait();
    const int64_t total_h = static_cast<int64_t>(rows) * lowrank;
    const int64_t total_i = static_cast<int64_t>(rows) * hc;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_h) {
        const int32_t r = static_cast<int32_t>(idx / lowrank);
        const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * lowrank);
        const float v = qwen::bf16_to_f32(__ldg(down_inj_bf16 + static_cast<int64_t>(r) * stride + c));
        hidden_bf16[idx] = qwen::f32_to_bf16(qwen::silu(v * 0.25f));
    }
    if (inj_f32 != nullptr && idx < total_i) {
        const int32_t r = static_cast<int32_t>(idx / hc);
        const int32_t j = static_cast<int32_t>(idx - static_cast<int64_t>(r) * hc);
        const float v = qwen::bf16_to_f32(__ldg(down_inj_bf16 + static_cast<int64_t>(r) * stride + lowrank + j));
        inj_f32[idx] = 2.0f * qwen::sigmoid(v * 0.25f);
    }
    qwen::qwen_pdl_trigger();
}

extern "C" int32_t qwen_hc_prefill_split_act(
    const uint16_t* down_inj_bf16,
    uint16_t* hidden_bf16,
    float* inj_f32,
    int32_t rows,
    int32_t lowrank,
    int32_t hc,
    int32_t stride,
    cudaStream_t stream) {
    if (!down_inj_bf16 || !hidden_bf16 || rows <= 0 || lowrank <= 0 || hc < 0 || stride < lowrank + hc) {
        return qwen::set_error(ops, "qwen_hc_prefill_split_act invalid args");
    }
    const int64_t work = std::max<int64_t>(
        static_cast<int64_t>(rows) * lowrank,
        static_cast<int64_t>(rows) * hc);
    const uint32_t blocks = static_cast<uint32_t>((work + 255) / 256);
    const cudaError_t err = qwen::launch_with_pdl(
        hc_prefill_split_act_kernel, dim3(blocks), dim3(256), 0, stream,
        down_inj_bf16, hidden_bf16, inj_f32, rows, lowrank, hc, stride);
    return qwen::check_cuda(err, ops, "qwen_hc_prefill_split_act");
}

extern "C" int32_t qwen_hc_prefill_up_reduce(
    const uint16_t* h_normed, const uint16_t* up_logits, uint16_t* x_in_out,
    int32_t rows, int32_t streams, int32_t dim_per_stream, cudaStream_t stream) {
    if (!h_normed || !up_logits || !x_in_out)
        return qwen::set_error(ops, "qwen_hc_prefill_up_reduce pointers must be non-null");
    if (rows <= 0 || streams <= 0 || dim_per_stream <= 0)
        return qwen::set_error(ops, "qwen_hc_prefill_up_reduce dimensions must be positive");
    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(h_normed) |
        reinterpret_cast<uintptr_t>(up_logits) |
        reinterpret_cast<uintptr_t>(x_in_out);
    if (ops_prefill_opt_enabled() && streams == 4 &&
        ((dim_per_stream & 7) == 0) && ((ptr_bits & 15u) == 0u)) {
        const int32_t n8 = dim_per_stream >> 3;
        const uint32_t block_x = (n8 <= 64) ? 64u : ((n8 <= 128) ? 128u : 256u);
        const uint32_t grid_x = static_cast<uint32_t>(
            (n8 + static_cast<int32_t>(block_x) - 1) / static_cast<int32_t>(block_x));
        const uint32_t grid_y = static_cast<uint32_t>(std::min<int32_t>(rows, 65535));
        const cudaError_t err = qwen::launch_with_pdl(
            hc_prefill_up_reduce_opt_kernel, dim3(grid_x, grid_y), dim3(block_x), 0, stream,
            h_normed, up_logits, x_in_out, rows, n8);
        return qwen::check_cuda(err, ops, "qwen_hc_prefill_up_reduce");
    }
    if (((dim_per_stream & 15) == 0) && ((ptr_bits & 31u) == 0u)) {
        const int32_t n16 = dim_per_stream >> 4;
        const uint32_t block_x = (n16 <= 64) ? 64u : ((n16 <= 128) ? 128u : 256u);
        const uint32_t grid_x = static_cast<uint32_t>(
            (n16 + static_cast<int32_t>(block_x) - 1) / static_cast<int32_t>(block_x));
        const uint32_t grid_y = static_cast<uint32_t>(std::min<int32_t>(rows, 65535));
        const cudaError_t err = (streams == 4)
            ? qwen::launch_with_pdl(
                  hc_prefill_up_reduce_vec16_kernel<4>, dim3(grid_x, grid_y), dim3(block_x), 0, stream,
                  h_normed, up_logits, x_in_out, rows, streams, n16)
            : qwen::launch_with_pdl(
                  hc_prefill_up_reduce_vec16_kernel<0>, dim3(grid_x, grid_y), dim3(block_x), 0, stream,
                  h_normed, up_logits, x_in_out, rows, streams, n16);
        return qwen::check_cuda(err, ops, "qwen_hc_prefill_up_reduce");
    }
    if (((dim_per_stream & 7) == 0) && ((ptr_bits & 15u) == 0u)) {
        const int32_t n8 = dim_per_stream >> 3;
        const uint32_t block_x = (n8 <= 64) ? 64u : ((n8 <= 128) ? 128u : 256u);
        const uint32_t grid_x = static_cast<uint32_t>(
            (n8 + static_cast<int32_t>(block_x) - 1) / static_cast<int32_t>(block_x));
        const uint32_t grid_y = static_cast<uint32_t>(std::min<int32_t>(rows, 65535));
        const cudaError_t err = qwen::launch_with_pdl(
            hc_prefill_up_reduce_vec8_kernel, dim3(grid_x, grid_y), dim3(block_x), 0, stream,
            h_normed, up_logits, x_in_out, rows, streams, n8);
        return qwen::check_cuda(err, ops, "qwen_hc_prefill_up_reduce");
    }
    const int64_t total = static_cast<int64_t>(rows) * dim_per_stream;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    hc_prefill_up_reduce_kernel<<<blocks, 256, 0, stream>>>(
        h_normed, up_logits, x_in_out, rows, streams, dim_per_stream);
    return qwen::check_launch(ops, "qwen_hc_prefill_up_reduce");
}

namespace {

__device__ __forceinline__ void bf16_u4_sum_sq(uint4 v, float& sum0, float& sum1) {
    const float a0 = __uint_as_float(v.x << 16);
    const float b0 = __uint_as_float(v.x & 0xFFFF0000u);
    sum0 = qwen::f32_fma_rn(a0, a0, sum0);
    sum1 = qwen::f32_fma_rn(b0, b0, sum1);

    const float a1 = __uint_as_float(v.y << 16);
    const float b1 = __uint_as_float(v.y & 0xFFFF0000u);
    sum0 = qwen::f32_fma_rn(a1, a1, sum0);
    sum1 = qwen::f32_fma_rn(b1, b1, sum1);

    const float a2 = __uint_as_float(v.z << 16);
    const float b2 = __uint_as_float(v.z & 0xFFFF0000u);
    sum0 = qwen::f32_fma_rn(a2, a2, sum0);
    sum1 = qwen::f32_fma_rn(b2, b2, sum1);

    const float a3 = __uint_as_float(v.w << 16);
    const float b3 = __uint_as_float(v.w & 0xFFFF0000u);
    sum0 = qwen::f32_fma_rn(a3, a3, sum0);
    sum1 = qwen::f32_fma_rn(b3, b3, sum1);
}

// Fused 1-launch pre-FC split GemmaRMSNorm (1 + w) in FP32 -> BF16.
// blockIdx.x = row in [0..rows), blockIdx.y = 0 (embed) or 1 (hidden).
// Register-resident 1-pass uint4 loads for aligned multiples of 8 up to 8192 elements
// (2048 = 1 uint4/thread, 8192 = 4 uint4/thread at 256 threads); safe for in-place aliasing.
__global__ __launch_bounds__(256) void mtp_pre_fc_norms_split_bf16_kernel(
    const uint16_t* __restrict__ e_in,
    const uint16_t* __restrict__ h_in,
    const uint16_t* __restrict__ w_emb,
    const uint16_t* __restrict__ w_hid,
    uint16_t* __restrict__ e_out,
    uint16_t* __restrict__ h_out,
    int32_t emb_dim,
    int32_t hc_dim,
    float eps) {
    qwen::qwen_pdl_wait();
    __shared__ float scratch[8];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const bool is_hid = (blockIdx.y != 0u);
    const int32_t width = is_hid ? hc_dim : emb_dim;
    const uint16_t* src = (is_hid ? h_in : e_in) + static_cast<int64_t>(row) * width;
    const uint16_t* w = is_hid ? w_hid : w_emb;
    uint16_t* dst = (is_hid ? h_out : e_out) + static_cast<int64_t>(row) * width;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const bool fast_vec = ((width & 7) == 0) && (width <= 8192) &&
        (((reinterpret_cast<uintptr_t>(src) |
           reinterpret_cast<uintptr_t>(w) |
           reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);

    if (fast_vec) {
        const int32_t n8 = width >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);

        uint4 rx[4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            const int32_t idx = tid + k * 256;
            if (idx < n8) {
                rx[k] = __ldg(src4 + idx);
                bf16_u4_sum_sq(rx[k], sum0, sum1);
            }
        }
        const float sum = qwen::block_sum(sum0 + sum1, scratch);
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(sum, static_cast<float>(width)) + eps);
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            const int32_t idx = tid + k * 256;
            if (idx < n8) {
                const uint4 wv = __ldg(w4 + idx);
                dst4[idx] = hc_norm_u4(rx[k], wv, rstd);
            }
        }
    } else {
        float sum = 0.0f;
        for (int32_t j = tid; j < width; j += 256) {
            const float v = qwen::bf16_to_f32(src[j]);
            sum = qwen::f32_fma_rn(v, v, sum);
        }
        sum = qwen::block_sum(sum, scratch);
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(sum, static_cast<float>(width)) + eps);
        for (int32_t j = tid; j < width; j += 256) {
            const float v = qwen::bf16_to_f32(src[j]) * rstd;
            dst[j] = qwen::f32_to_bf16(v * (1.0f + qwen::bf16_to_f32(w[j])));
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void expand_rows_i32_vec4_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int64_t total_rows,
    int32_t repeat,
    int32_t cols4) {
    qwen::qwen_pdl_wait();
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (c < cols4) {
        for (int64_t row = static_cast<int64_t>(blockIdx.y); row < total_rows; row += static_cast<int64_t>(gridDim.y)) {
            const int64_t b = row / repeat;
            dst[row * cols4 + c] = __ldg(src + b * cols4 + c);
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void expand_rows_i32_scalar_kernel(
    const int32_t* __restrict__ src,
    int32_t* __restrict__ dst,
    int64_t total_rows,
    int32_t repeat,
    int32_t cols) {
    qwen::qwen_pdl_wait();
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (c < cols) {
        for (int64_t row = static_cast<int64_t>(blockIdx.y); row < total_rows; row += static_cast<int64_t>(gridDim.y)) {
            const int64_t b = row / repeat;
            dst[row * cols + c] = __ldg(src + b * cols + c);
        }
    }
    qwen::qwen_pdl_trigger();
}

// Exact filtered top-k / top-p distribution extractor for a single 512-thread CTA.
// Outputs (block-synchronized on return):
//   - s_overflow = 1 iff candidate set exceeded 512 (s_keep = 0, s_max_idx = argmax).
//   - s_keep = 0 & s_overflow = 0 iff greedy (temp <= 1e-6 || top_k == 1) or no finite logits;
//     s_max_idx holds exact argmax (0 if none finite).
//   - s_keep >= 1 & s_overflow = 0 iff stochastic: s_cand_id[0..s_keep-1] sorted descending by logit
//     (ascending by id on ties) and s_prob_hist[0..s_keep-1] holds exact normalized probabilities (sum = 1.0).
__device__ void mtp_extract_filtered_dist(
    const float* __restrict__ row,
    int32_t vocab_size,
    float temp,
    float top_p,
    int32_t top_k,
    int32_t eos_id,
    float* s_warp_max,
    int32_t* s_warp_idx,
    float* s_warp_sum,
    uint32_t* s_hist,
    float* s_prob_hist,
    float* s_cand_val,
    int32_t* s_cand_id,
    float& s_max_val,
    int32_t& s_max_idx,
    float& s_total_exp,
    int32_t& s_cutoff_bin,
    uint32_t& s_total_cand,
    uint32_t& s_cand_cnt,
    int32_t& s_keep,
    int32_t& s_overflow) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;

    auto load_val = [&](int32_t c) -> float {
        if (c == eos_id) return -INFINITY;
        const float v = __ldg(row + c);
        return isnan(v) ? -INFINITY : v;
    };

    // Fast Path A: greedy (temp <= 1e-5 || top_k == 1) -> 1-pass exact argmax
    // Matches Rust SamplingParams SAMPLING_EPS = 1e-5f so mixed batches stay exact greedy.
    if (temp <= 1e-5f || top_k == 1) {
        float best_v = -INFINITY;
        int32_t best_i = vocab_size;
        for (int32_t c = tid; c < vocab_size; c += 512) {
            const float v = load_val(c);
            if (best_i >= vocab_size || v > best_v || (v == best_v && c < best_i)) {
                best_v = v;
                best_i = c;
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
        if (lane == 0) {
            s_warp_max[warp] = best_v;
            s_warp_idx[warp] = best_i;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 16) ? s_warp_max[lane] : -INFINITY;
            int32_t wi = (lane < 16) ? s_warp_idx[lane] : vocab_size;
            #pragma unroll
            for (int32_t off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (oi < vocab_size && (wi >= vocab_size || ov > wv || (ov == wv && oi < wi))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                s_max_val = wv;
                s_max_idx = (wi < vocab_size) ? wi : 0;
                s_keep = 0;
                s_overflow = 0;
            }
        }
        __syncthreads();
        return;
    }

    const float inv_temp = 1.0f / temp;

    // Fast Path B: 1-pass exact warp-ballot Top-32 when 2 <= top_k <= 32 (W-chat k=20: 1 HBM read!)
    if (top_k >= 2 && top_k <= 32) {
        float slot_val = -INFINITY;
        int32_t slot_id = INT_MAX;
        float min_val = -INFINITY;
        int32_t min_id = INT_MAX;
        int32_t min_lane = 0;

        for (int32_t base = warp * 32; base < vocab_size; base += 512) {
            const int32_t c = base + lane;
            const float v = (c < vocab_size) ? load_val(c) : -INFINITY;
            const bool beats = isfinite(v) && ((v > min_val) || (v == min_val && c < min_id));
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, beats);
            while (mask != 0u) {
                const int32_t src_lane = __ffs(mask) - 1;
                mask &= (mask - 1u);
                const float cand_v = __shfl_sync(0xFFFFFFFFu, v, src_lane);
                const int32_t cand_i = __shfl_sync(0xFFFFFFFFu, c, src_lane);
                if ((cand_v > min_val) || (cand_v == min_val && cand_i < min_id)) {
                    if (lane == min_lane) {
                        slot_val = cand_v;
                        slot_id = cand_i;
                    }
                    float wv = slot_val;
                    int32_t wi = slot_id;
                    int32_t wl = lane;
                    #pragma unroll
                    for (int32_t off = 16; off > 0; off >>= 1) {
                        const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                        const int32_t ol = __shfl_xor_sync(0xFFFFFFFFu, wl, off);
                        const bool o_worse = (ov < wv) || (ov == wv && (oi > wi || (oi == wi && ol < wl)));
                        if (o_worse) {
                            wv = ov;
                            wi = oi;
                            wl = ol;
                        }
                    }
                    min_val = wv;
                    min_id = wi;
                    min_lane = wl;
                }
            }
        }

        s_cand_val[tid] = slot_val;
        s_cand_id[tid] = slot_id;
        __syncthreads();

        for (int32_t k = 2; k <= 512; k <<= 1) {
            for (int32_t j = k >> 1; j > 0; j >>= 1) {
                const int32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const bool asc = ((tid & k) == 0);
                    const float va = s_cand_val[tid];
                    const int32_t ia = s_cand_id[tid];
                    const float vb = s_cand_val[ixj];
                    const int32_t ib = s_cand_id[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? (!a_better) : a_better) {
                        s_cand_val[tid] = vb;
                        s_cand_id[tid] = ib;
                        s_cand_val[ixj] = va;
                        s_cand_id[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            int32_t n = 0;
            while (n < top_k && n < 512 && isfinite(s_cand_val[n])) {
                ++n;
            }
            if (n <= 0) {
                s_max_val = -INFINITY;
                s_max_idx = 0;
                s_keep = 0;
                s_overflow = 0;
            } else {
                const float top0 = s_cand_val[0];
                float denom = 0.0f;
                for (int32_t i = 0; i < n; ++i) {
                    const float e = expf((s_cand_val[i] - top0) * inv_temp);
                    s_prob_hist[i] = e;
                    denom += e;
                }
                const float tp = fminf(fmaxf(top_p, 1e-7f), 1.0f);
                int32_t keep = 1;
                float kept_mass = s_prob_hist[0];
                float cum = (denom > 0.0f) ? (s_prob_hist[0] / denom) : 1.0f;
                for (int32_t i = 1; i < n; ++i) {
                    if (cum >= tp) break;
                    kept_mass += s_prob_hist[i];
                    cum += (denom > 0.0f) ? (s_prob_hist[i] / denom) : 0.0f;
                    keep = i + 1;
                }
                const float inv_mass = (kept_mass > 0.0f) ? (1.0f / kept_mass) : 0.0f;
                for (int32_t i = 0; i < keep; ++i) {
                    s_prob_hist[i] = (kept_mass > 0.0f) ? (s_prob_hist[i] * inv_mass) : (i == 0 ? 1.0f : 0.0f);
                }
                s_max_val = top0;
                s_max_idx = s_cand_id[0];
                s_keep = keep;
                s_overflow = 0;
            }
        }
        __syncthreads();
        return;
    }

    // Path C: Exact 3-pass histogram fallback (top_k > 32 or pure top_p with top_k <= 0)
    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    for (int32_t c = tid; c < vocab_size; c += 512) {
        const float v = load_val(c);
        if (best_i >= vocab_size || v > best_v || (v == best_v && c < best_i)) {
            best_v = v;
            best_i = c;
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
    if (lane == 0) {
        s_warp_max[warp] = best_v;
        s_warp_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 16) ? s_warp_max[lane] : -INFINITY;
        int32_t wi = (lane < 16) ? s_warp_idx[lane] : vocab_size;
        #pragma unroll
        for (int32_t off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (oi < vocab_size && (wi >= vocab_size || ov > wv || (ov == wv && oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            s_max_val = wv;
            s_max_idx = (wi < vocab_size) ? wi : 0;
        }
    }
    __syncthreads();

    const float max_val = s_max_val;
    if (!isfinite(max_val)) {
        if (tid == 0) {
            s_keep = 0;
            s_overflow = 0;
        }
        __syncthreads();
        return;
    }
    if (top_k > 512) {
        if (tid == 0) {
            s_keep = 0;
            s_overflow = 1;
        }
        __syncthreads();
        return;
    }

    #pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
        s_hist[tid + i * 512] = 0u;
        s_prob_hist[tid + i * 512] = 0.0f;
    }
    __syncthreads();

    const bool use_topk = (top_k > 0);
    float local_sum_exp = 0.0f;
    for (int32_t c = tid; c < vocab_size; c += 512) {
        const float v = load_val(c);
        if (!isfinite(v)) continue;
        const float d = max_val - v;
        const int32_t bin = (d <= 0.0f) ? 0 : min(2047, 1 + static_cast<int32_t>(d * 32.0f));
        atomicAdd(&s_hist[bin], 1u);
        if (!use_topk) {
            const float e = expf((v - max_val) * inv_temp);
            local_sum_exp += e;
            atomicAdd(&s_prob_hist[bin], e);
        }
    }
    if (!use_topk) {
        #pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            local_sum_exp += __shfl_down_sync(0xFFFFFFFFu, local_sum_exp, off);
        }
        if (lane == 0) s_warp_sum[warp] = local_sum_exp;
    }
    __syncthreads();

    if (tid == 0) {
        float total_e = 0.0f;
        if (!use_topk) {
            #pragma unroll
            for (int32_t w = 0; w < 16; ++w) total_e += s_warp_sum[w];
        }
        s_total_exp = total_e;
        if (use_topk) {
            uint32_t cnt = 0u;
            int32_t cutoff = 2047;
            for (int32_t b = 0; b < 2048; ++b) {
                cnt += s_hist[b];
                if (cnt >= static_cast<uint32_t>(top_k)) {
                    cutoff = b;
                    break;
                }
            }
            s_cutoff_bin = cutoff;
            s_total_cand = cnt;
        } else {
            const float target = fminf(fmaxf(top_p, 1e-7f), 1.0f) * total_e;
            float mass = 0.0f;
            uint32_t cnt = 0u;
            int32_t cutoff = 2047;
            for (int32_t b = 0; b < 2048; ++b) {
                mass += s_prob_hist[b];
                cnt += s_hist[b];
                if (mass >= target) {
                    cutoff = b;
                    break;
                }
            }
            s_cutoff_bin = cutoff;
            s_total_cand = cnt;
        }
        s_cand_cnt = 0u;
    }
    __syncthreads();

    const uint32_t total_cand = s_total_cand;
    if (total_cand == 0u || total_cand > 512u) {
        if (tid == 0) {
            s_keep = 0;
            s_overflow = (total_cand > 512u) ? 1 : 0;
        }
        __syncthreads();
        return;
    }

    const int32_t cutoff_bin = s_cutoff_bin;
    for (int32_t c = tid; c < vocab_size; c += 512) {
        const float v = load_val(c);
        if (!isfinite(v)) continue;
        const float d = max_val - v;
        const int32_t bin = (d <= 0.0f) ? 0 : min(2047, 1 + static_cast<int32_t>(d * 32.0f));
        if (bin <= cutoff_bin) {
            const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
            if (pos < 512u) {
                s_cand_val[pos] = v;
                s_cand_id[pos] = c;
            }
        }
    }
    __syncthreads();

    const uint32_t n_cand = min(s_cand_cnt, 512u);
    if (tid >= static_cast<int32_t>(n_cand)) {
        s_cand_val[tid] = -INFINITY;
        s_cand_id[tid] = INT_MAX;
    }
    __syncthreads();

    for (int32_t k = 2; k <= 512; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            const int32_t ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = ((tid & k) == 0);
                const float va = s_cand_val[tid];
                const int32_t ia = s_cand_id[tid];
                const float vb = s_cand_val[ixj];
                const int32_t ib = s_cand_id[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (asc ? (!a_better) : a_better) {
                    s_cand_val[tid] = vb;
                    s_cand_id[tid] = ib;
                    s_cand_val[ixj] = va;
                    s_cand_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int32_t n = use_topk ? min(static_cast<int32_t>(n_cand), top_k) : static_cast<int32_t>(n_cand);
        if (n <= 0) {
            s_keep = 0;
            s_overflow = 0;
        } else {
            const float top0 = s_cand_val[0];
            float denom = 0.0f;
            for (int32_t i = 0; i < n; ++i) {
                const float e = expf((s_cand_val[i] - top0) * inv_temp);
                s_prob_hist[i] = e;
                denom += e;
            }
            const float norm_denom = use_topk ? denom : s_total_exp;
            const float tp = fminf(fmaxf(top_p, 1e-7f), 1.0f);
            int32_t keep = 1;
            float kept_mass = s_prob_hist[0];
            float cum = (norm_denom > 0.0f) ? (s_prob_hist[0] / norm_denom) : 1.0f;
            for (int32_t i = 1; i < n; ++i) {
                if (cum >= tp) break;
                kept_mass += s_prob_hist[i];
                cum += (norm_denom > 0.0f) ? (s_prob_hist[i] / norm_denom) : 0.0f;
                keep = i + 1;
            }
            const float inv_mass = (kept_mass > 0.0f) ? (1.0f / kept_mass) : 0.0f;
            for (int32_t i = 0; i < keep; ++i) {
                s_prob_hist[i] = (kept_mass > 0.0f) ? (s_prob_hist[i] * inv_mass) : (i == 0 ? 1.0f : 0.0f);
            }
            s_keep = keep;
            s_overflow = 0;
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(512) void mtp_draft_sample_top_k_top_p_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ temperatures,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const int32_t* __restrict__ suppress_eos,
    const float* __restrict__ uniforms,
    int32_t* __restrict__ out_token_ids,
    int32_t* __restrict__ out_cand_ids,
    float* __restrict__ out_cand_probs,
    int32_t* __restrict__ out_cand_lens,
    int32_t batch,
    int32_t vocab_size,
    int32_t max_cands) {
    qwen::qwen_pdl_wait();
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= batch) {
        qwen::qwen_pdl_trigger();
        return;
    }

    __shared__ float s_warp_max[16];
    __shared__ int32_t s_warp_idx[16];
    __shared__ float s_warp_sum[16];
    __shared__ uint32_t s_hist[2048];
    __shared__ float s_prob_hist[2048];
    __shared__ float s_cand_val[512];
    __shared__ int32_t s_cand_id[512];
    __shared__ float s_max_val;
    __shared__ int32_t s_max_idx;
    __shared__ float s_total_exp;
    __shared__ int32_t s_cutoff_bin;
    __shared__ uint32_t s_total_cand;
    __shared__ uint32_t s_cand_cnt;
    __shared__ int32_t s_keep;
    __shared__ int32_t s_overflow;

    const float* row = logits + static_cast<int64_t>(r) * vocab_size;
    const int32_t sup_eos = suppress_eos ? suppress_eos[r] : -1;
    mtp_extract_filtered_dist(
        row, vocab_size, temperatures[r], top_ps[r], top_ks[r], sup_eos,
        s_warp_max, s_warp_idx, s_warp_sum, s_hist, s_prob_hist, s_cand_val, s_cand_id,
        s_max_val, s_max_idx, s_total_exp, s_cutoff_bin, s_total_cand, s_cand_cnt,
        s_keep, s_overflow);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t keep = s_keep;
    if (s_overflow != 0 || keep <= 0) {
        if (tid == 0) {
            out_token_ids[r] = s_max_idx;
            if (out_cand_lens) out_cand_lens[r] = 0;
        }
        qwen::qwen_pdl_trigger();
        return;
    }

    const bool write_cands = (out_cand_ids != nullptr && out_cand_probs != nullptr &&
                              out_cand_lens != nullptr && keep <= max_cands);
    if (write_cands) {
        const int64_t dst_base = static_cast<int64_t>(r) * max_cands;
        for (int32_t i = tid; i < keep; i += 512) {
            out_cand_ids[dst_base + i] = s_cand_id[i];
            out_cand_probs[dst_base + i] = s_prob_hist[i];
        }
    }
    if (tid == 0) {
        const float u = fminf(fmaxf(uniforms[r], 0.0f), 0.99999994f);
        float acc = 0.0f;
        int32_t chosen = s_cand_id[keep - 1];
        for (int32_t i = 0; i < keep; ++i) {
            acc += s_prob_hist[i];
            if (u < acc) {
                chosen = s_cand_id[i];
                break;
            }
        }
        out_token_ids[r] = chosen;
        if (out_cand_lens) {
            out_cand_lens[r] = write_cands ? keep : 0;
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(128) void mtp_verify_greedy_kernel(
    const int32_t* __restrict__ target_argmax_ids,
    const int32_t* __restrict__ draft_ids,
    int32_t* __restrict__ out_accepted_cnt,
    int32_t* __restrict__ out_bonus_token,
    int32_t batch,
    int32_t num_spec) {
    qwen::qwen_pdl_wait();
    const int32_t s = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);
    if (s < batch) {
        const int32_t* tgt = target_argmax_ids + static_cast<int64_t>(s) * (num_spec + 1);
        int32_t acc = 0;
        while (acc < num_spec && tgt[acc] == draft_ids[static_cast<int64_t>(acc) * batch + s]) {
            ++acc;
        }
        out_accepted_cnt[s] = acc;
        out_bonus_token[s] = tgt[acc];
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(512) void mtp_verify_sample_stage1_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ draft_cand_ids,
    const float* __restrict__ draft_cand_probs,
    const int32_t* __restrict__ draft_cand_lens,
    const float* __restrict__ temperatures,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const int32_t* __restrict__ eos_ids,
    const int32_t* __restrict__ min_toks_rem,
    const float* __restrict__ u_accept,
    const float* __restrict__ u_bonus,
    int32_t* __restrict__ ws_accepted,
    int32_t* __restrict__ ws_token,
    int32_t* __restrict__ out_overflow,
    int32_t batch,
    int32_t num_spec,
    int32_t vocab_size,
    int32_t max_cands) {
    qwen::qwen_pdl_wait();
    const int32_t stride_t = num_spec + 1;
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= batch * stride_t) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t s = r / stride_t;
    const int32_t j = r - s * stride_t;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    __shared__ float s_warp_max[16];
    __shared__ int32_t s_warp_idx[16];
    __shared__ float s_warp_sum[16];
    __shared__ uint32_t s_hist[2048];
    __shared__ float s_prob_hist[2048];
    __shared__ float s_cand_val[512];
    __shared__ int32_t s_cand_id[512];
    __shared__ float s_max_val;
    __shared__ int32_t s_max_idx;
    __shared__ float s_total_exp;
    __shared__ int32_t s_cutoff_bin;
    __shared__ uint32_t s_total_cand;
    __shared__ uint32_t s_cand_cnt;
    __shared__ int32_t s_keep;
    __shared__ int32_t s_overflow;

    const int32_t eos_raw = eos_ids ? eos_ids[s] : -1;
    const int32_t min_rem = min_toks_rem ? min_toks_rem[s] : 0;
    const int32_t suppress_eos_id = (eos_raw >= 0 && j < min_rem) ? eos_raw : -1;
    const float* row = logits + static_cast<int64_t>(r) * vocab_size;
    mtp_extract_filtered_dist(
        row, vocab_size, temperatures[s], top_ps[s], top_ks[s], suppress_eos_id,
        s_warp_max, s_warp_idx, s_warp_sum, s_hist, s_prob_hist, s_cand_val, s_cand_id,
        s_max_val, s_max_idx, s_total_exp, s_cutoff_bin, s_total_cand, s_cand_cnt,
        s_keep, s_overflow);

    if (s_overflow != 0) {
        if (tid == 0) {
            atomicExch(out_overflow, 1);
            ws_accepted[r] = 0;
            ws_token[r] = s_max_idx;
        }
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t keep = s_keep;
    if (keep <= 0) {
        if (tid == 0) {
            ws_token[r] = s_max_idx;
            ws_accepted[r] = (j < num_spec && s_max_idx == draft_ids[static_cast<int64_t>(j) * batch + s]) ? 1 : 0;
        }
        qwen::qwen_pdl_trigger();
        return;
    }

    // Bonus slot j == num_spec: sample directly from p_{s, K}
    if (j == num_spec) {
        if (tid == 0) {
            const float u = fminf(fmaxf(u_bonus[static_cast<int64_t>(s) * stride_t + j], 0.0f), 0.99999994f);
            float acc = 0.0f;
            int32_t chosen = s_cand_id[keep - 1];
            for (int32_t i = 0; i < keep; ++i) {
                acc += s_prob_hist[i];
                if (u < acc) {
                    chosen = s_cand_id[i];
                    break;
                }
            }
            ws_accepted[r] = 0;
            ws_token[r] = chosen;
        }
        qwen::qwen_pdl_trigger();
        return;
    }

    // Speculative draft slot j < num_spec: step-major draft tensors
    const int64_t step_seq_idx = static_cast<int64_t>(j) * batch + s;
    const int32_t d_tok = draft_ids[step_seq_idx];
    const int32_t q_len_raw = (draft_cand_lens != nullptr && draft_cand_ids != nullptr &&
                               draft_cand_probs != nullptr && max_cands > 0)
        ? draft_cand_lens[step_seq_idx]
        : 0;
    const int32_t q_len = (q_len_raw > 0) ? min(q_len_raw, max_cands) : 0;
    const int64_t q_base = step_seq_idx * max_cands;

    // Stage sparse draft Q into s_hist[0..q_len-1] (ids) and s_cand_val[0..q_len-1] (probs) when q_len <= 512.
    if (q_len > 0 && q_len <= 512) {
        if (tid < q_len) {
            s_hist[tid] = static_cast<uint32_t>(__ldg(draft_cand_ids + q_base + tid));
            s_cand_val[tid] = __ldg(draft_cand_probs + q_base + tid);
        }
        __syncthreads();
    }

    // Parallel computation of residual weights r(v) = max(0, p(v) - q(v)) for v in supp(p),
    // stored in upper slice s_prob_hist[512 + tid].
    if (tid < keep) {
        const int32_t my_id = s_cand_id[tid];
        const float my_p = s_prob_hist[tid];
        float my_r = 0.0f;
        if (q_len > 0) {
            float my_q = 0.0f;
            if (q_len <= 512) {
                for (int32_t b = 0; b < q_len; ++b) {
                    if (static_cast<int32_t>(s_hist[b]) == my_id) {
                        my_q = s_cand_val[b];
                        break;
                    }
                }
            } else {
                for (int32_t b = 0; b < q_len; ++b) {
                    if (__ldg(draft_cand_ids + q_base + b) == my_id) {
                        my_q = __ldg(draft_cand_probs + q_base + b);
                        break;
                    }
                }
            }
            my_r = fmaxf(0.0f, my_p - my_q);
        } else {
            my_r = (my_id == d_tok) ? 0.0f : my_p;
        }
        s_prob_hist[512 + tid] = my_r;
    }
    __syncthreads();

    if (tid == 0) {
        float p_d = 0.0f;
        for (int32_t a = 0; a < keep; ++a) {
            if (s_cand_id[a] == d_tok) {
                p_d = s_prob_hist[a];
                break;
            }
        }
        float alpha = 0.0f;
        if (q_len > 0) {
            float q_d = 0.0f;
            if (q_len <= 512) {
                for (int32_t b = 0; b < q_len; ++b) {
                    if (static_cast<int32_t>(s_hist[b]) == d_tok) {
                        q_d = s_cand_val[b];
                        break;
                    }
                }
            } else {
                for (int32_t b = 0; b < q_len; ++b) {
                    if (__ldg(draft_cand_ids + q_base + b) == d_tok) {
                        q_d = __ldg(draft_cand_probs + q_base + b);
                        break;
                    }
                }
            }
            alpha = (q_d > 0.0f) ? fminf(1.0f, p_d / q_d) : 0.0f;
        } else {
            alpha = fminf(1.0f, p_d);
        }

        const float u_acc = fminf(fmaxf(u_accept[static_cast<int64_t>(s) * num_spec + j], 0.0f), 0.99999994f);
        const bool accepted = (alpha >= 1.0f) || (u_acc < alpha);
        ws_accepted[r] = accepted ? 1 : 0;
        if (accepted) {
            ws_token[r] = d_tok;
        } else {
            float total_r = 0.0f;
            for (int32_t a = 0; a < keep; ++a) {
                total_r += s_prob_hist[512 + a];
            }
            const float u_b = fminf(fmaxf(u_bonus[static_cast<int64_t>(s) * stride_t + j], 0.0f), 0.99999994f);
            int32_t chosen = s_cand_id[0];
            if (total_r > 0.0f) {
                const float thresh = u_b * total_r;
                float acc = 0.0f;
                for (int32_t a = 0; a < keep; ++a) {
                    const float rw = s_prob_hist[512 + a];
                    if (rw > 0.0f) {
                        chosen = s_cand_id[a];
                        acc += rw;
                        if (thresh < acc) {
                            break;
                        }
                    }
                }
            } else {
                // Numerical roundoff fallback: sample directly from p
                float acc = 0.0f;
                chosen = s_cand_id[keep - 1];
                for (int32_t a = 0; a < keep; ++a) {
                    acc += s_prob_hist[a];
                    if (u_b < acc) {
                        chosen = s_cand_id[a];
                        break;
                    }
                }
            }
            ws_token[r] = chosen;
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(128) void mtp_verify_sample_stage2_kernel(
    const int32_t* __restrict__ ws_accepted,
    const int32_t* __restrict__ ws_token,
    int32_t* __restrict__ out_accepted_cnt,
    int32_t* __restrict__ out_bonus_token,
    int32_t batch,
    int32_t num_spec) {
    qwen::qwen_pdl_wait();
    const int32_t s = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);
    if (s < batch) {
        const int32_t stride_t = num_spec + 1;
        const int64_t base = static_cast<int64_t>(s) * stride_t;
        int32_t acc = 0;
        while (acc < num_spec && ws_accepted[base + acc] != 0) {
            ++acc;
        }
        out_accepted_cnt[s] = acc;
        out_bonus_token[s] = ws_token[base + acc];
    }
    qwen::qwen_pdl_trigger();
}

} // namespace

extern "C" int32_t qwen_mtp_pre_fc_norms_split_bf16(
    const uint16_t* e_in, const uint16_t* h_in,
    const uint16_t* w_emb, const uint16_t* w_hid,
    uint16_t* e_out, uint16_t* h_out,
    int32_t rows, int32_t emb_dim, int32_t hc_dim,
    float epsilon, cudaStream_t stream) {
    if (rows == 0) {
        ops[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!e_in || !h_in || !w_emb || !w_hid || !e_out || !h_out)
        return qwen::set_error(ops, "qwen_mtp_pre_fc_norms_split_bf16 pointers must be non-null");
    if (rows < 0 || emb_dim <= 0 || hc_dim <= 0 || !(epsilon > 0.0f))
        return qwen::set_error(ops, "qwen_mtp_pre_fc_norms_split_bf16 invalid shape or epsilon");
    const dim3 grid(static_cast<unsigned int>(rows), 2u);
    const cudaError_t err = qwen::launch_with_pdl(
        mtp_pre_fc_norms_split_bf16_kernel, grid, dim3(256), 0, stream,
        e_in, h_in, w_emb, w_hid, e_out, h_out, emb_dim, hc_dim, epsilon);
    return qwen::check_cuda(err, ops, "qwen_mtp_pre_fc_norms_split_bf16");
}

extern "C" int32_t qwen_expand_rows_i32(
    const int32_t* src, int32_t* dst,
    int32_t batch, int32_t repeat, int32_t cols, cudaStream_t stream) {
    if (batch == 0 || repeat == 0 || cols == 0) {
        ops[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!src || !dst)
        return qwen::set_error(ops, "qwen_expand_rows_i32 pointers must be non-null");
    if (batch < 0 || repeat < 0 || cols < 0)
        return qwen::set_error(ops, "qwen_expand_rows_i32 dimensions must be non-negative");
    const int64_t total_rows = static_cast<int64_t>(batch) * static_cast<int64_t>(repeat);
    const uint32_t grid_y = static_cast<uint32_t>(std::min<int64_t>(total_rows, 65535));
    const bool vec4 = ((cols & 3) == 0) &&
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (vec4) {
        const int32_t cols4 = cols >> 2;
        const uint32_t grid_x = static_cast<uint32_t>((cols4 + 255) / 256);
        const cudaError_t err = qwen::launch_with_pdl(
            expand_rows_i32_vec4_kernel, dim3(grid_x, grid_y), dim3(256), 0, stream,
            reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst),
            total_rows, repeat, cols4);
        return qwen::check_cuda(err, ops, "qwen_expand_rows_i32(vec4)");
    }
    const uint32_t grid_x = static_cast<uint32_t>((cols + 255) / 256);
    const cudaError_t err = qwen::launch_with_pdl(
        expand_rows_i32_scalar_kernel, dim3(grid_x, grid_y), dim3(256), 0, stream,
        src, dst, total_rows, repeat, cols);
    return qwen::check_cuda(err, ops, "qwen_expand_rows_i32");
}

extern "C" int32_t qwen_mtp_draft_sample_top_k_top_p(
    const float* logits, const float* temperatures, const float* top_ps,
    const int32_t* top_ks, const int32_t* suppress_eos, const float* uniforms,
    int32_t* out_token_ids, int32_t* out_cand_ids, float* out_cand_probs,
    int32_t* out_cand_lens, int32_t batch, int32_t vocab_size,
    int32_t max_cands, cudaStream_t stream) {
    if (batch == 0) {
        ops[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!logits || !temperatures || !top_ps || !top_ks || !uniforms || !out_token_ids)
        return qwen::set_error(ops, "qwen_mtp_draft_sample_top_k_top_p required pointers must be non-null");
    if (batch < 0 || vocab_size <= 0 || max_cands < 0)
        return qwen::set_error(ops, "qwen_mtp_draft_sample_top_k_top_p invalid dimensions");
    if (out_cand_lens && max_cands > 0 && (!out_cand_ids || !out_cand_probs))
        return qwen::set_error(ops, "qwen_mtp_draft_sample_top_k_top_p candidate buffers must be non-null");
    const cudaError_t err = qwen::launch_with_pdl(
        mtp_draft_sample_top_k_top_p_kernel,
        dim3(static_cast<unsigned int>(batch)), dim3(512), 0, stream,
        logits, temperatures, top_ps, top_ks, suppress_eos, uniforms,
        out_token_ids, out_cand_ids, out_cand_probs, out_cand_lens,
        batch, vocab_size, max_cands);
    return qwen::check_cuda(err, ops, "qwen_mtp_draft_sample_top_k_top_p");
}

extern "C" int32_t qwen_mtp_verify_greedy(
    const int32_t* target_argmax_ids, const int32_t* draft_ids,
    int32_t* out_accepted_cnt, int32_t* out_bonus_token,
    int32_t batch, int32_t num_spec, cudaStream_t stream) {
    if (batch == 0) {
        ops[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!target_argmax_ids || !out_accepted_cnt || !out_bonus_token || (num_spec > 0 && !draft_ids))
        return qwen::set_error(ops, "qwen_mtp_verify_greedy pointers must be non-null");
    if (batch < 0 || num_spec < 0)
        return qwen::set_error(ops, "qwen_mtp_verify_greedy invalid dimensions");
    const uint32_t blocks = static_cast<uint32_t>((batch + 127) / 128);
    const cudaError_t err = qwen::launch_with_pdl(
        mtp_verify_greedy_kernel, dim3(blocks), dim3(128), 0, stream,
        target_argmax_ids, draft_ids, out_accepted_cnt, out_bonus_token, batch, num_spec);
    return qwen::check_cuda(err, ops, "qwen_mtp_verify_greedy");
}

extern "C" int32_t qwen_mtp_verify_sample_top_k_top_p(
    const float* logits, const int32_t* draft_ids,
    const int32_t* draft_cand_ids, const float* draft_cand_probs,
    const int32_t* draft_cand_lens, const float* temperatures,
    const float* top_ps, const int32_t* top_ks,
    const int32_t* eos_ids, const int32_t* min_toks_rem,
    const float* u_accept, const float* u_bonus,
    int32_t* out_accepted_cnt, int32_t* out_bonus_token, int32_t* out_overflow,
    int32_t batch, int32_t num_spec, int32_t vocab_size, int32_t max_cands,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    if (batch == 0) {
        ops[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!logits || !temperatures || !top_ps || !top_ks ||
        !u_bonus || !out_accepted_cnt || !out_bonus_token || !out_overflow ||
        (num_spec > 0 && (!draft_ids || !u_accept))) {
        return qwen::set_error(ops, "qwen_mtp_verify_sample_top_k_top_p required pointers must be non-null");
    }
    if (batch < 0 || num_spec < 0 || vocab_size <= 0 || max_cands < 0) {
        return qwen::set_error(ops, "qwen_mtp_verify_sample_top_k_top_p invalid dimensions");
    }

    int dev = 0;
    if (int rc = qwen::check_cuda(cudaGetDevice(&dev), ops, "cudaGetDevice(mtp_verify_sample)")) {
        return rc;
    }
    auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
    const size_t total_rows = static_cast<size_t>(batch) * static_cast<size_t>(num_spec + 1);
    const size_t acc_bytes = align256(total_rows * sizeof(int32_t));
    const size_t tok_bytes = align256(total_rows * sizeof(int32_t));
    const size_t req_bytes = acc_bytes + tok_bytes;

    void* ws = workspace;
    if (!ws) {
        if (int rc = qwen::check_cuda(
                acquire_cached_ops_workspace(dev, std::max<size_t>(req_bytes, 8192), &ws),
                ops, "acquire cached mtp_verify_sample workspace")) {
            return rc;
        }
    } else if (workspace_bytes < req_bytes) {
        return qwen::set_error(ops, "qwen_mtp_verify_sample_top_k_top_p workspace_bytes smaller than required");
    }

    auto* ws_accepted = static_cast<int32_t*>(ws);
    auto* ws_token = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws) + acc_bytes);

    cudaError_t err = cudaMemsetAsync(out_overflow, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) {
        return qwen::check_cuda(err, ops, "qwen_mtp_verify_sample_top_k_top_p memset overflow");
    }

    err = qwen::launch_with_pdl(
        mtp_verify_sample_stage1_kernel,
        dim3(static_cast<unsigned int>(total_rows)), dim3(512), 0, stream,
        logits, draft_ids, draft_cand_ids, draft_cand_probs, draft_cand_lens,
        temperatures, top_ps, top_ks, eos_ids, min_toks_rem, u_accept, u_bonus,
        ws_accepted, ws_token, out_overflow,
        batch, num_spec, vocab_size, max_cands);
    if (err != cudaSuccess) {
        return qwen::check_cuda(err, ops, "qwen_mtp_verify_sample_top_k_top_p(stage1)");
    }

    const uint32_t s2_blocks = static_cast<uint32_t>((batch + 127) / 128);
    err = qwen::launch_with_pdl(
        mtp_verify_sample_stage2_kernel, dim3(s2_blocks), dim3(128), 0, stream,
        ws_accepted, ws_token, out_accepted_cnt, out_bonus_token, batch, num_spec);
    return qwen::check_cuda(err, ops, "qwen_mtp_verify_sample_top_k_top_p(stage2)");
}

namespace {

__global__ void __launch_bounds__(256) apply_penalties_sparse_kernel(
    float* __restrict__ logits,
    const int32_t* __restrict__ unique_token_ids,
    const int32_t* __restrict__ unique_token_counts,
    const int32_t* __restrict__ row_offsets,
    const float* __restrict__ presence_penalties,
    const float* __restrict__ frequency_penalties,
    const float* __restrict__ repetition_penalties,
    int32_t batch,
    int32_t vocab_size
) {
    qwen::qwen_pdl_wait();
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= batch) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t start = __ldg(row_offsets + row);
    const int32_t end = __ldg(row_offsets + row + 1);
    if (start >= end) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const float pres = presence_penalties ? __ldg(presence_penalties + row) : 0.0f;
    const float freq = frequency_penalties ? __ldg(frequency_penalties + row) : 0.0f;
    const float rep = repetition_penalties ? __ldg(repetition_penalties + row) : 1.0f;
    if (pres == 0.0f && freq == 0.0f && rep == 1.0f) {
        qwen::qwen_pdl_trigger();
        return;
    }
    float* row_logits = logits + static_cast<int64_t>(row) * vocab_size;
    for (int32_t u = start + static_cast<int32_t>(threadIdx.x); u < end;
         u += static_cast<int32_t>(blockDim.x)) {
        const int32_t tid_tok = __ldg(unique_token_ids + u);
        if (tid_tok < 0 || tid_tok >= vocab_size) continue;
        const int32_t cnt = unique_token_counts ? __ldg(unique_token_counts + u) : 1;
        if (cnt <= 0) continue;
        float val = row_logits[tid_tok];
        if (rep != 1.0f) {
            val = (val > 0.0f) ? __fdiv_rn(val, rep) : __fmul_rn(val, rep);
        }
        const float pen = __fadd_rn(pres, __fmul_rn(freq, static_cast<float>(cnt)));
        val = __fsub_rn(val, pen);
        row_logits[tid_tok] = val;
    }
    qwen::qwen_pdl_trigger();
}

__global__ void __launch_bounds__(256) remap_ids_i32_kernel(
    int32_t* __restrict__ ids,
    const int32_t* __restrict__ d2t,
    int32_t count
) {
    qwen::qwen_pdl_wait();
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i < count) {
        const int32_t local_id = ids[i];
        if (local_id >= 0) {
            ids[i] = __ldg(d2t + local_id);
        }
    }
    qwen::qwen_pdl_trigger();
}

} // namespace

extern "C" int32_t qwen_apply_penalties_sparse(
    float* logits,
    const int32_t* unique_token_ids,
    const int32_t* unique_token_counts,
    const int32_t* row_offsets,
    const float* presence_penalties,
    const float* frequency_penalties,
    const float* repetition_penalties,
    int32_t batch,
    int32_t vocab_size,
    cudaStream_t stream) {
    if (batch == 0) {
        ops[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!logits || !unique_token_ids || !row_offsets) {
        return qwen::set_error(ops, "qwen_apply_penalties_sparse required pointers must be non-null");
    }
    if (batch < 0 || vocab_size <= 0) {
        return qwen::set_error(ops, "qwen_apply_penalties_sparse invalid dimensions");
    }
    const cudaError_t err = qwen::launch_with_pdl(
        apply_penalties_sparse_kernel,
        dim3(static_cast<unsigned int>(batch)), dim3(256), 0, stream,
        logits, unique_token_ids, unique_token_counts, row_offsets,
        presence_penalties, frequency_penalties, repetition_penalties,
        batch, vocab_size);
    return qwen::check_cuda(err, ops, "qwen_apply_penalties_sparse");
}

extern "C" int32_t qwen_remap_ids_i32(
    int32_t* ids,
    const int32_t* d2t,
    int32_t count,
    cudaStream_t stream) {
    if (count == 0) {
        ops[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!ids || !d2t) {
        return qwen::set_error(ops, "qwen_remap_ids_i32 pointers must be non-null");
    }
    if (count < 0) {
        return qwen::set_error(ops, "qwen_remap_ids_i32 count must be non-negative");
    }
    const uint32_t blocks = static_cast<uint32_t>((count + 255) / 256);
    const cudaError_t err = qwen::launch_with_pdl(
        remap_ids_i32_kernel, dim3(blocks), dim3(256), 0, stream,
        ids, d2t, count);
    return qwen::check_cuda(err, ops, "qwen_remap_ids_i32");
}
