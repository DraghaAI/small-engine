#pragma once

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__has_include)
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#define SM120_ATTN_HAS_CUDA_FP8 1
#endif
#endif

// Vendor-free CUDA primitives shared by the Qwen4 shims. Public BF16 tensors
// use their 16-bit wire representation so every ABI is stable from C and Rust.
// Tensor-core helpers below are optional building blocks, not dispatched here.
#define QWEN_CUDA_OK 0
#define QWEN_CUDA_INVALID_ARG -1
#define QWEN_CUDA_ERROR -2
#define QWEN_CUDA_UNSUPPORTED -4
#define QWEN_CUDA_INTERNAL -5

namespace qwen {

inline int set_error(char* error, const char* message, int code = QWEN_CUDA_INVALID_ARG) {
    std::snprintf(error, 1024, "%s", message);
    return code;
}

inline int check_cuda(cudaError_t status, char* error, const char* operation) {
    if (status == cudaSuccess) {
        error[0] = '\0';
        return QWEN_CUDA_OK;
    }
    std::snprintf(error, 1024, "%s: %s", operation, cudaGetErrorString(status));
    return QWEN_CUDA_ERROR;
}

inline int check_launch(char* error, const char* operation) {
    return check_cuda(cudaGetLastError(), error, operation);
}

inline bool checked_product(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0 || (a != 0 && b > INT64_MAX / a)) return false;
    *out = a * b;
    return true;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

// Round-to-nearest-even matches conversion between torch.float32 and BF16.
__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 1u);
    }
    const uint32_t rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(rounded >> 16);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t value) {
    const uint32_t sign = static_cast<uint32_t>(value & 0x80u) << 24;
    const int exponent = (value >> 3) & 0xF;
    const int mantissa = value & 7;
    if (exponent == 15 && mantissa == 7) return __uint_as_float(sign | 0x7FC00000u);
    const float decoded = exponent == 0
        ? ldexpf(static_cast<float>(mantissa), -9)
        : ldexpf(static_cast<float>(8 + mantissa), exponent - 10);
    return (value & 0x80u) ? -decoded : decoded;
}

__device__ __forceinline__ float sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

__device__ __forceinline__ float softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__device__ __forceinline__ float warp_sum(float x) {
    for (int offset = 16; offset > 0; offset /= 2) x += __shfl_down_sync(0xFFFFFFFFu, x, offset);
    return x;
}

// All threads must participate; scratch needs blockDim.x / warpSize elements.
__device__ __forceinline__ float block_sum(float x, float* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    x = warp_sum(x);
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = lane < warps ? scratch[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) scratch[0] = x;
    }
    __syncthreads();
    x = scratch[0];
    __syncthreads();
    return x;
}

inline int cuda_init(int device, char* error, const char* library) {
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) return check_cuda(status, error, "cudaGetDeviceCount");
    if (device < 0 || device >= count) return set_error(error, "device index is out of range");
    status = cudaSetDevice(device);
    if (status != cudaSuccess) return check_cuda(status, error, "cudaSetDevice");
    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess) return check_cuda(status, error, "cudaGetDeviceProperties");
    if (properties.major < 8) {
        std::snprintf(error, 1024, "%s requires compute capability 8.0 or later", library);
        return QWEN_CUDA_UNSUPPORTED;
    }
    error[0] = '\0';
    return QWEN_CUDA_OK;
}

// ---------------------------------------------------------------------------
// Wave 5 uint32_t shared-space saddr PTX helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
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
                 :: "r"(dst_saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    (void)dst_saddr; (void)gmem_src; (void)src_bytes;
#endif
}

__device__ __forceinline__ uint32_t ld_shared_u32(uint32_t saddr) {
#if defined(__CUDA_ARCH__)
    uint32_t val;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(val) : "r"(saddr));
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

__device__ __forceinline__ void ldmatrix_m8n8_x4_saddr(uint32_t (&dst)[4], uint32_t saddr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(saddr));
#else
    (void)saddr;
    dst[0] = dst[1] = dst[2] = dst[3] = 0u;
#endif
}

// ---------------------------------------------------------------------------
// Blackwell 256-bit (SM100+) & Hopper L1/L2 persistence (SM90+) LDG/STG
// ---------------------------------------------------------------------------

struct alignas(32) Float8 {
    float4 lo;
    float4 hi;
};

struct alignas(32) U64x4 {
    uint64_t a;
    uint64_t b;
    uint64_t c;
    uint64_t d;
};

__device__ __forceinline__ Float8 ld_global_v8_f32(const float* ptr) {
    Float8 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=f"(out.lo.x), "=f"(out.lo.y), "=f"(out.lo.z), "=f"(out.lo.w),
          "=f"(out.hi.x), "=f"(out.hi.y), "=f"(out.hi.z), "=f"(out.hi.w)
        : "l"(ptr));
#else
    const float4* p4 = reinterpret_cast<const float4*>(ptr);
    out.lo = p4[0];
    out.hi = p4[1];
#endif
    return out;
}

__device__ __forceinline__ Float8 ld_global_l2persist_v8_f32(const float* ptr) {
    Float8 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.L1::evict_last.L2::256B.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=f"(out.lo.x), "=f"(out.lo.y), "=f"(out.lo.z), "=f"(out.lo.w),
          "=f"(out.hi.x), "=f"(out.hi.y), "=f"(out.hi.z), "=f"(out.hi.w)
        : "l"(ptr));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "ld.global.L1::evict_last.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];\n"
        : "=f"(out.lo.x), "=f"(out.lo.y), "=f"(out.lo.z), "=f"(out.lo.w)
        : "l"(ptr));
    asm volatile(
        "ld.global.L1::evict_last.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];\n"
        : "=f"(out.hi.x), "=f"(out.hi.y), "=f"(out.hi.z), "=f"(out.hi.w)
        : "l"(ptr + 4));
#else
    const float4* p4 = reinterpret_cast<const float4*>(ptr);
    out.lo = p4[0];
    out.hi = p4[1];
#endif
    return out;
}

__device__ __forceinline__ void st_global_v8_f32(float* ptr, const Float8& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :: "l"(ptr),
           "f"(v.lo.x), "f"(v.lo.y), "f"(v.lo.z), "f"(v.lo.w),
           "f"(v.hi.x), "f"(v.hi.y), "f"(v.hi.z), "f"(v.hi.w)
        : "memory");
#else
    float4* p4 = reinterpret_cast<float4*>(ptr);
    p4[0] = v.lo;
    p4[1] = v.hi;
#endif
}

__device__ __forceinline__ U64x4 ld_global_v4_u64(const void* ptr) {
    U64x4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.v4.u64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(out.a), "=l"(out.b), "=l"(out.c), "=l"(out.d)
        : "l"(ptr));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    const uint4 lo = p4[0], hi = p4[1];
    out.a = static_cast<uint64_t>(lo.x) | (static_cast<uint64_t>(lo.y) << 32);
    out.b = static_cast<uint64_t>(lo.z) | (static_cast<uint64_t>(lo.w) << 32);
    out.c = static_cast<uint64_t>(hi.x) | (static_cast<uint64_t>(hi.y) << 32);
    out.d = static_cast<uint64_t>(hi.z) | (static_cast<uint64_t>(hi.w) << 32);
#endif
    return out;
}

__device__ __forceinline__ U64x4 ld_global_l2persist_v4_u64(const void* ptr) {
    U64x4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.L1::evict_last.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(out.a), "=l"(out.b), "=l"(out.c), "=l"(out.d)
        : "l"(ptr));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(ptr);
    asm volatile(
        "ld.global.L1::evict_last.L2::256B.v2.u64 {%0,%1}, [%2];\n"
        : "=l"(out.a), "=l"(out.b)
        : "l"(p64));
    asm volatile(
        "ld.global.L1::evict_last.L2::256B.v2.u64 {%0,%1}, [%2];\n"
        : "=l"(out.c), "=l"(out.d)
        : "l"(p64 + 2));
#else
    out = ld_global_v4_u64(ptr);
#endif
    return out;
}

__device__ __forceinline__ U64x4 ld_global_evict_first_v4_u64(const void* ptr) {
    U64x4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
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
    out.a = static_cast<uint64_t>(v0.x) | (static_cast<uint64_t>(v0.y) << 32);
    out.b = static_cast<uint64_t>(v0.z) | (static_cast<uint64_t>(v0.w) << 32);
    out.c = static_cast<uint64_t>(v1.x) | (static_cast<uint64_t>(v1.y) << 32);
    out.d = static_cast<uint64_t>(v1.z) | (static_cast<uint64_t>(v1.w) << 32);
#else
    out = ld_global_v4_u64(ptr);
#endif
    return out;
}

__device__ __forceinline__ uint4 ld_global_evict_first_uint4(const void* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
#else
    v = __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint64_t ld_global_evict_first_u64(const void* ptr) {
    uint64_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u64 %0, [%1], %2;\n"
        : "=l"(v)
        : "l"(ptr), "l"(pol));
#else
    v = __ldg(reinterpret_cast<const uint64_t*>(ptr));
#endif
    return v;
}

__device__ __forceinline__ void st_global_v4_u64(void* ptr, const U64x4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "st.global.v4.u64 [%0], {%1,%2,%3,%4};\n"
        :: "l"(ptr), "l"(v.a), "l"(v.b), "l"(v.c), "l"(v.d)
        : "memory");
#else
    uint4* p4 = reinterpret_cast<uint4*>(ptr);
    p4[0] = make_uint4(static_cast<uint32_t>(v.a), static_cast<uint32_t>(v.a >> 32),
                       static_cast<uint32_t>(v.b), static_cast<uint32_t>(v.b >> 32));
    p4[1] = make_uint4(static_cast<uint32_t>(v.c), static_cast<uint32_t>(v.c >> 32),
                       static_cast<uint32_t>(v.d), static_cast<uint32_t>(v.d >> 32));
#endif
}

__device__ __forceinline__ float4 ld_global_l2persist_v4_f32(const float* ptr) {
    float4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "ld.global.L1::evict_last.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];\n"
        : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
        : "l"(ptr));
#else
    out = *reinterpret_cast<const float4*>(ptr);
#endif
    return out;
}

__device__ __forceinline__ uint4 ld_global_l2persist_u4(const void* ptr) {
    uint4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "ld.global.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
#else
    out = *reinterpret_cast<const uint4*>(ptr);
#endif
    return out;
}

// ---------------------------------------------------------------------------
// IEEE-754 round-to-nearest-even (_rn) helpers & v2_sm90 FA4 fast math
// ---------------------------------------------------------------------------

__device__ __forceinline__ float f32_fma_rn(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

__device__ __forceinline__ float f32_rsqrt_rn(float x) {
#if defined(__CUDA_ARCH__)
    return __frsqrt_rn(x);
#else
    return 1.0f / sqrtf(x);
#endif
}

__device__ __forceinline__ float f32_div_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

__device__ __forceinline__ float2 f32x2_fma(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return __ffma2_rn(a, b, c);
#else
    return make_float2(f32_fma_rn(a.x, b.x, c.x), f32_fma_rn(a.y, b.y, c.y));
#endif
}

__device__ __forceinline__ float2 f32x2_mul(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return __fmul2_rn(a, b);
#elif defined(__CUDA_ARCH__)
    return make_float2(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y));
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}

__device__ __forceinline__ float2 f32x2_add(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return __fadd2_rn(a, b);
#elif defined(__CUDA_ARCH__)
    return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
#else
    return make_float2(a.x + b.x, a.y + b.y);
#endif
}

/// Software-emulated 2^x via degree-3 Horner polynomial on FMA units + IEEE-754
/// exponent bit-injection (0 SFU instructions on Hopper/Blackwell).
__device__ __forceinline__ float fa4_poly_exp2f(float x) {
    if (!(x > -126.0f)) {
        return 0.0f;
    }
    const float clamped = fminf(x, 88.0f);
    const float n_f = floorf(clamped);
    const float f = clamped - n_f;
    // Minimax cubic coefficients on [0, 1): c0=1.0, c1=0.6957262, c2=0.2263869, c3=0.0778869
    const float poly = fmaf(
        fmaf(fmaf(0.0778869f, f, 0.2263869f), f, 0.6957262f),
        f,
        1.0f);
    const int32_t n_i = static_cast<int32_t>(n_f);
    const uint32_t exp_bits = static_cast<uint32_t>(n_i + 127) << 23;
    return poly * __uint_as_float(exp_bits);
}

__device__ __forceinline__ float fa4_rcpf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#elif defined(__CUDA_ARCH__)
    return __fdividef(1.0f, x);
#else
    return 1.0f / x;
#endif
}

// ---------------------------------------------------------------------------
// Hardware Programmatic Dependent Launch (PDL, SM90+/SM100+)
// ---------------------------------------------------------------------------

inline int qwen_pdl_device_major() {
    static const int major = []() -> int {
        int dev = 0, cc_major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            return cc_major;
        }
        return 0;
    }();
    return major;
}

inline bool qwen_pdl_enabled() {
    // Programmatic dependent launch is SM90+ only. Even when DRAGHAENGINE_SM100_PDL is
    // explicitly set (e.g. implied by the multi-gpu profile), keep it a no-op on
    // sm70-sm89 devices instead of passing an unsupported launch attribute.
    if (qwen_pdl_device_major() < 9) return false;
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("DRAGHAENGINE_SM100_PDL");
        if (env == nullptr || env[0] == '\0') return true;
        return std::strcmp(env, "1") == 0 ||
               std::strcmp(env, "true") == 0 ||
               std::strcmp(env, "TRUE") == 0 ||
               std::strcmp(env, "yes") == 0 ||
               std::strcmp(env, "on") == 0;
    }();
    return enabled;
}

__device__ __forceinline__ void qwen_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void qwen_pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelFunc, typename... Args>
inline cudaError_t launch_with_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t dynamic_smem,
    cudaStream_t stream,
    Args... args
) {
#if CUDART_VERSION >= 12000
    if (qwen_pdl_enabled()) {
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = dynamic_smem;
        config.stream = stream;

        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        config.attrs = attrs;
        config.numAttrs = 1;

        return cudaLaunchKernelEx(&config, kernel, args...);
    }
#endif
    kernel<<<grid, block, dynamic_smem, stream>>>(args...);
    return cudaGetLastError();
}

} // namespace qwen

#define QWEN_LAST_ERROR(name) \
    namespace { thread_local char name[1024] = {}; } \
    extern "C" const char* qwen_##name##_last_error(void) { return name; }

#include <algorithm>
#include <array>
#include <cfloat>
#include <mutex>

namespace sm120_attn {

using qwen::fa4_poly_exp2f;
using qwen::fa4_rcpf;

constexpr float kLog2e = 1.4426950408889634074f;
constexpr float kLn2 = 0.6931471805599453094f;
constexpr size_t kMaxSafeOptinSmemBytes = 98304; // 96 KiB (<= 101,376 B SM120 opt-in limit)

// 3-bit XOR SMEM swizzle over 16-byte (8 x b16) chunks.
// Requires kStride to be a multiple of 64 elements (128 bytes).
template <int kStride>
__device__ __forceinline__ int swizzle_off(int row, int col) {
    const int c_blk = (col >> 3) ^ (row & 7);
    return row * kStride + (c_blk << 3) + (col & 7);
}

// Runtime-stride variant (stride_elems must be a multiple of 64).
__device__ __forceinline__ int swizzle_off_dyn(int row, int col, int stride_elems) {
    const int c_blk = (col >> 3) ^ (row & 7);
    return row * stride_elems + (c_blk << 3) + (col & 7);
}

__device__ __forceinline__ void ldmatrix_x4(const void* smem_ptr, uint32_t (&reg)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
        : "r"(addr));
#else
    (void)smem_ptr;
    reg[0] = reg[1] = reg[2] = reg[3] = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(const void* smem_ptr, uint32_t (&reg)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
        : "r"(addr));
#else
    (void)smem_ptr;
    reg[0] = reg[1] = reg[2] = reg[3] = 0u;
#endif
}

__device__ __forceinline__ void mma_m16n8k16(
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    float (&c)[4],
    __nv_bfloat16*
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)a; (void)b; (void)c;
#endif
}

__device__ __forceinline__ void mma_m16n8k16(
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    float (&c)[4],
    __half*
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)a; (void)b; (void)c;
#endif
}

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (pred) {
        const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
        const uint64_t src_addr = reinterpret_cast<uint64_t>(gmem_src);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(src_addr) : "memory");
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#else
    (void)smem_dst; (void)gmem_src; (void)pred;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ uint32_t pack_pair(float x, float y, __nv_bfloat16*) {
    const __nv_bfloat162 val = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&val);
}

__device__ __forceinline__ uint32_t pack_pair(float x, float y, __half*) {
    const __half2 val = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&val);
}

template <bool Approximate>
__device__ __forceinline__ float fast_exp2(float x) {
    if constexpr (Approximate) {
        if (x <= -126.f) return 0.f;
        if (x >= 127.f) return INFINITY;
        const float integer = floorf(x);
        const float fraction = x - integer;
        const float poly = fmaf(fraction, fmaf(fraction, fmaf(fraction, .0771f, .2276f), .6951f), 1.f);
        if (integer < -126.f) return ldexpf(poly, -126);
        return __uint_as_float(__float_as_uint(poly) + (static_cast<int>(integer) << 23));
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        return r;
#else
        return exp2f(x);
#endif
    }
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if defined(SM120_ATTN_HAS_CUDA_FP8)
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#else
    uint32_t sign = (static_cast<uint32_t>(b) >> 7) & 1u;
    uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0xFu;
    uint32_t mant = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 0u) {
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return 0.0f;
    return __uint_as_float((sign << 31) | ((exp + 120u) << 23) | (mant << 20));
#endif
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0u || e == 255u) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 0x7u];
    return (nib & 0x8u) ? -v : v;
}

// Convert 16 FP8 E4M3 bytes (packed in uint4) scaled by `scale` into 16 BF16 elements (two uint4s).
__device__ __forceinline__ void dequant_fp8x16_to_bf16x16(
    uint4 packed_fp8,
    float scale,
    uint4& out_lo,
    uint4& out_hi
) {
    const uint32_t words[4] = {packed_fp8.x, packed_fp8.y, packed_fp8.z, packed_fp8.w};
    uint32_t dst[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = words[i];
#if defined(SM120_ATTN_HAS_CUDA_FP8)
        const uint16_t p0 = static_cast<uint16_t>(w & 0xFFFFu);
        const uint16_t p1 = static_cast<uint16_t>(w >> 16);
        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(p0, __NV_E4M3);
        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(p1, __NV_E4M3);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        if ((p0 & 0x007Fu) == 0x007Fu) f0.x = 0.0f;
        if ((p0 & 0x7F00u) == 0x7F00u) f0.y = 0.0f;
        if ((p1 & 0x007Fu) == 0x007Fu) f1.x = 0.0f;
        if ((p1 & 0x7F00u) == 0x7F00u) f1.y = 0.0f;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * scale, f0.y * scale);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * scale, f1.y * scale);
#else
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            fp8_e4m3_to_f32(w & 0xFFu) * scale,
            fp8_e4m3_to_f32((w >> 8) & 0xFFu) * scale);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            fp8_e4m3_to_f32((w >> 16) & 0xFFu) * scale,
            fp8_e4m3_to_f32((w >> 24) & 0xFFu) * scale);
#endif
        dst[2 * i] = *reinterpret_cast<const uint32_t*>(&b0);
        dst[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b1);
    }
    out_lo = make_uint4(dst[0], dst[1], dst[2], dst[3]);
    out_hi = make_uint4(dst[4], dst[5], dst[6], dst[7]);
}

// Convert 16 FP4 E2M1 nibbles (8 bytes packed in uint2) scaled by `scale` into 16 BF16 elements (two uint4s).
__device__ __forceinline__ void dequant_fp4x16_to_bf16x16(
    uint2 packed_fp4,
    float scale,
    uint4& out_lo,
    uint4& out_hi
) {
    const uint32_t words[2] = {packed_fp4.x, packed_fp4.y};
    uint32_t dst[8];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t w = words[i];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte = static_cast<uint8_t>((w >> (b * 8)) & 0xFFu);
            const float x0 = fp4_e2m1_to_f32(byte & 0x0Fu) * scale;
            const float x1 = fp4_e2m1_to_f32(byte >> 4) * scale;
            const __nv_bfloat162 bf2 = __floats2bfloat162_rn(x0, x1);
            dst[i * 4 + b] = *reinterpret_cast<const uint32_t*>(&bf2);
        }
    }
    out_lo = make_uint4(dst[0], dst[1], dst[2], dst[3]);
    out_hi = make_uint4(dst[4], dst[5], dst[6], dst[7]);
}

inline cudaError_t ensure_smem_attribute(const void* kernel_ptr, size_t shared_bytes) {
    if (shared_bytes <= 49152) {
        return cudaSuccess;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        dev = 0;
    }
    struct Entry {
        int dev;
        const void* fn;
        size_t bytes;
    };
    static constexpr size_t kMaxEntries = 128;
    static std::array<Entry, kMaxEntries> entries{};
    static size_t num_entries = 0;
    static std::mutex mu;

    std::lock_guard<std::mutex> lock(mu);
    for (size_t i = 0; i < num_entries; ++i) {
        if (entries[i].dev == dev && entries[i].fn == kernel_ptr) {
            if (entries[i].bytes >= shared_bytes) {
                return cudaSuccess;
            }
            const cudaError_t err = cudaFuncSetAttribute(
                kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared_bytes));
            if (err == cudaSuccess) {
                entries[i].bytes = shared_bytes;
            }
            return err;
        }
    }
    const cudaError_t err = cudaFuncSetAttribute(
        kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared_bytes));
    if (err == cudaSuccess && num_entries < kMaxEntries) {
        entries[num_entries++] = Entry{dev, kernel_ptr, shared_bytes};
    }
    return err;
}

} // namespace sm120_attn
