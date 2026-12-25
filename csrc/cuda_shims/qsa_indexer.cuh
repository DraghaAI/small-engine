#pragma once
#include "qwen_common.cuh"
#include <array>
#include <cfloat>
#include <mutex>
#include <type_traits>

namespace qwen::qsa_ptx {

constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLn2 = 0.6931471805599453094f;
constexpr float kNegInf = -1e30f;
constexpr float kNegInfGuard = -0.5e30f;

__device__ __forceinline__ float fa4_poly_exp2f(float x) {
    if (!(x > -126.0f)) {
        return 0.0f;
    }
    const float clamped = fminf(x, 88.0f);
    const float n_f = floorf(clamped);
    const float f = clamped - n_f;
    // Degree-3 Horner minimax polynomial on [0, 1) -> 0 SFU ops
    const float poly = fmaf(
        fmaf(fmaf(0.0778869f, f, 0.2263869f), f, 0.6957262f),
        f,
        1.0f);
    const int32_t n_i = static_cast<int32_t>(n_f);
    const uint32_t exp_bits = static_cast<uint32_t>(n_i + 127) << 23;
    return poly * __uint_as_float(exp_bits);
}

__device__ __forceinline__ float fa4_rcpf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return 1.0f / x;
#endif
}

__device__ __forceinline__ uint32_t to_saddr(const void* smem_ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#else
    (void)smem_ptr;
    return 0u;
#endif
}

__device__ __forceinline__ void cp_async_16_saddr(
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

__device__ __forceinline__ void cp_async_16_cg_saddr(
    uint32_t dst_saddr,
    const void* gmem_src
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(dst_saddr), "l"(gmem_src));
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
                 :: "r"(dst_saddr), "l"(gmem_src));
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
                 :: "r"(dst_saddr), "l"(gmem_src));
#else
    (void)dst_saddr; (void)gmem_src;
#endif
}

__device__ __forceinline__ void cp_async_4_saddr(
    uint32_t dst_saddr,
    const void* gmem_src
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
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

__device__ __forceinline__ void st_shared_u32(uint32_t saddr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(saddr), "r"(val) : "memory");
#else
    (void)saddr; (void)val;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_saddr(uint32_t (&reg)[4], uint32_t saddr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
        : "r"(saddr));
#else
    (void)saddr;
    reg[0] = reg[1] = reg[2] = reg[3] = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans_saddr(uint32_t (&reg)[4], uint32_t saddr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
        : "r"(saddr));
#else
    (void)saddr;
    reg[0] = reg[1] = reg[2] = reg[3] = 0u;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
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

__device__ __forceinline__ uint32_t pack_bf16x2(float x, float y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat162 val = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&val);
#else
    return static_cast<uint32_t>(qwen::f32_to_bf16(x)) |
           (static_cast<uint32_t>(qwen::f32_to_bf16(y)) << 16);
#endif
}

template <int kStride>
__device__ __forceinline__ int swizzle_off(int row, int col) {
    const int c_blk = (col >> 3) ^ (row & 7);
    return row * kStride + (c_blk << 3) + (col & 7);
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v, uint32_t mask) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off, 16);
    }
    return v;
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ld_global_cg_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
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

inline cudaError_t ensure_smem_attribute(const void* kernel_ptr, size_t shared_bytes) {
    // Leave headroom for static shared memory (e.g. s_groups/s_req in s48 kernels).
    if (shared_bytes < 48128) {
        return cudaSuccess;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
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

} // namespace qwen::qsa_ptx

namespace qwen::qsa {

constexpr int kMaxIndexerHeads = 32;

__device__ __forceinline__ float block_max(float x, float* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    x = qsa_ptx::warp_max(x);
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = lane < warps ? scratch[lane] : -INFINITY;
        x = qsa_ptx::warp_max(x);
        if (lane == 0) scratch[0] = x;
    }
    __syncthreads();
    x = scratch[0];
    __syncthreads();
    return x;
}

// ---------------------------------------------------------------------------
// QSA Indexer Scoring & <= 32 KiB SMEM Parallel Radix+Bitonic Top-K Selection
// ---------------------------------------------------------------------------

// INT8 compressed-index rows: head_dim int8 codes + inline F32 scale at byte
// offset head_dim, zero-padded to 16 B (mirrors the FP8 KV row layout).
__device__ __forceinline__ int32_t idx_k_row_bytes_int8(int32_t head_dim) {
    return (head_dim + 4 + 15) & ~15;
}

// Bit-exact int8 -> float conversion without quarter-rate XU-pipe I2F instructions.
// For any signed byte s in [-128, 127]:
//   u = (uint8_t)(s ^ 0x80) = s + 128 in [0, 255]
//   __uint_as_float(0x4B000000u | u) == 2^23 + u (exact IEEE-754 float)
//   (2^23 + u) - 8388736.0f == (2^23 + u) - (2^23 + 128) == s (exact for all 256 values).
__device__ __forceinline__ float int8_u4_lane_to_f32_exact(uint32_t u4_xor80, int32_t byte_idx) {
#if defined(__CUDA_ARCH__)
    uint32_t fbits;
    const uint32_t sel = static_cast<uint32_t>(byte_idx & 3) | 0x7440u;
    // prmt.b32 selects {u_byte, 0x00, 0x00, 0x4B} -> 0x4B000000 | u_byte in 1 full-rate int op.
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(fbits) : "r"(u4_xor80), "r"(0x4B000000u), "r"(sel));
    return __uint_as_float(fbits) - 8388736.0f;
#else
    const uint32_t u = (u4_xor80 >> (8 * (byte_idx & 3))) & 0xFFu;
    return __uint_as_float(0x4B000000u | u) - 8388736.0f;
#endif
}

__device__ __forceinline__ void int8x4_to_f32x4_exact(uint32_t packed4, float& o0, float& o1, float& o2, float& o3) {
    const uint32_t u4 = packed4 ^ 0x80808080u;
    o0 = int8_u4_lane_to_f32_exact(u4, 0);
    o1 = int8_u4_lane_to_f32_exact(u4, 1);
    o2 = int8_u4_lane_to_f32_exact(u4, 2);
    o3 = int8_u4_lane_to_f32_exact(u4, 3);
}

__device__ __forceinline__ float int8_byte_to_f32_exact(uint8_t b) {
    const uint32_t u = static_cast<uint32_t>(b ^ 0x80u);
    return __uint_as_float(0x4B000000u | u) - 8388736.0f;
}

template <bool IsInt8Idx>
__device__ __forceinline__ float load_idx_k_elem(const uint16_t* row_bf16,
                                                 const uint8_t* row_int8,
                                                 float scale, int32_t j) {
    if constexpr (IsInt8Idx) {
        return int8_byte_to_f32_exact(row_int8[j]) * scale;
    } else {
        (void)row_int8; (void)scale;
        return qwen::bf16_to_f32(row_bf16[j]);
    }
}

__device__ __forceinline__ float quantize_idx_k(float v, float scale) {
    if (scale == 0.0f) return 0.0f;
    return rintf(fminf(fmaxf(v / scale, -127.0f), 127.0f));
}

template <bool IsInt8Idx = false>
__global__ void indexer_score_kernel(
    const uint16_t* q, const uint16_t* keys, float* scores,
    int heads, int head_dim, int groups) {
    __shared__ float scratch[8];
    const int g = blockIdx.x;
    if (g >= groups) return;
    const uint16_t* k_row = keys + static_cast<int64_t>(g) * head_dim;
    const uint8_t* k_row8 = reinterpret_cast<const uint8_t*>(keys) + static_cast<int64_t>(g) * idx_k_row_bytes_int8(head_dim);
    const float k_scale = __ldg(reinterpret_cast<const float*>(k_row8 + head_dim));
    const bool vec8 = !IsInt8Idx && ((head_dim & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(k_row) & 15u) == 0u);
    float dot = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const uint16_t* q_row = q + static_cast<int64_t>(h) * head_dim;
        float part = 0.0f;
        if (vec8 && ((reinterpret_cast<uintptr_t>(q_row) & 15u) == 0u)) {
            const int n8 = head_dim >> 3;
            const auto* q8 = reinterpret_cast<const uint4*>(q_row);
            const auto* k8 = reinterpret_cast<const uint4*>(k_row);
            for (int j8 = threadIdx.x; j8 < n8; j8 += blockDim.x) {
                const uint4 qv = __ldg(q8 + j8);
                const uint4 kv = __ldg(k8 + j8);
                const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qw[i] & 0xFFFFu)),
                                qwen::bf16_to_f32(static_cast<uint16_t>(kw[i] & 0xFFFFu)), part);
                    part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qw[i] >> 16)),
                                qwen::bf16_to_f32(static_cast<uint16_t>(kw[i] >> 16)), part);
                }
            }
        } else {
            for (int j = threadIdx.x; j < head_dim; j += blockDim.x) {
                part = fmaf(qwen::bf16_to_f32(q_row[j]),
                            load_idx_k_elem<IsInt8Idx>(k_row, k_row8, k_scale, j), part);
            }
        }
        part = qwen::block_sum(part, scratch);
        dot += fmaxf(part, 0.0f);
    }
    if (threadIdx.x == 0) scores[g] = dot * rsqrtf(static_cast<float>(head_dim));
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    if (isnan(x)) return 0u;
    if (x == 0.0f) return 0x80000000u;
    const uint32_t bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ void warp_hist_add_smem(
    uint32_t* s_hist, bool active, uint32_t bin
) {
    const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, active);
    if (!active) return;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const uint32_t same_mask = __match_any_sync(active_mask, bin);
    const int leader = __ffs(static_cast<int>(same_mask)) - 1;
    if ((static_cast<int>(threadIdx.x) & 31) == leader) {
        atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(same_mask)));
    }
#else
    (void)active_mask;
    atomicAdd(&s_hist[bin], 1u);
#endif
}

__device__ __forceinline__ bool topk_pair_a_better(
    uint32_t ka, int32_t ia, uint32_t kb, int32_t ib
) {
    return (ib == INT_MAX && ia != INT_MAX) ||
           (ia != INT_MAX && ib != INT_MAX && (ka > kb || (ka == kb && ia < ib)));
}

__device__ __forceinline__ void warp_bitonic_merge_64(
    int32_t warp,
    int32_t lane,
    uint32_t& k0,
    int32_t& i0,
    uint32_t& k1,
    int32_t& i1,
    int32_t size,
    int32_t stride_init
) {
    const bool dir_desc = (((warp * 64 + 2 * lane) & size) == 0);
    for (int32_t stride = stride_init; stride >= 2; stride >>= 1) {
        const int32_t lane_xor = stride >> 1;
        const int32_t p_lane = lane ^ lane_xor;
        const bool keep_better = ((lane < p_lane) == dir_desc);

        const uint32_t pk0 = __shfl_xor_sync(0xFFFFFFFFu, k0, lane_xor);
        const int32_t pi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, lane_xor);
        const bool a0_better = topk_pair_a_better(k0, i0, pk0, pi0);
        const bool take_b0 = !(i0 == INT_MAX && pi0 == INT_MAX) && (keep_better ? !a0_better : a0_better);
        if (take_b0) { k0 = pk0; i0 = pi0; }

        const uint32_t pk1 = __shfl_xor_sync(0xFFFFFFFFu, k1, lane_xor);
        const int32_t pi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, lane_xor);
        const bool a1_better = topk_pair_a_better(k1, i1, pk1, pi1);
        const bool take_b1 = !(i1 == INT_MAX && pi1 == INT_MAX) && (keep_better ? !a1_better : a1_better);
        if (take_b1) { k1 = pk1; i1 = pi1; }
    }
    // stride == 1: in-register compare-swap between slot 0 and slot 1
    {
        const bool ab = topk_pair_a_better(k0, i0, k1, i1);
        const bool do_swap = dir_desc ? (!ab && !(i0 == INT_MAX && i1 == INT_MAX)) : ab;
        if (do_swap) {
            const uint32_t tk = k0; k0 = k1; k1 = tk;
            const int32_t ti = i0; i0 = i1; i1 = ti;
        }
    }
}

// 256-thread warp-register + SMEM bitonic sort for p2 <= 512 (power of 2).
// Cuts 45 __syncthreads() barriers down to 10 (or 1 for p2 <= 64), 100% bit-exact.
__device__ __forceinline__ void block_bitonic_sort_desc_u32_i32(
    uint32_t* s_keys,
    int32_t* s_idx,
    int32_t p2
) {
    if (p2 <= 1) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t base = warp * 64;

    // Phase 1: size = 2 .. min(64, p2) in warp registers (0 __syncthreads()!)
    const int32_t init_max_size = (p2 < 64) ? p2 : 64;
    if (base < p2) {
        const int32_t p0 = base + 2 * lane;
        const int32_t p1 = p0 + 1;
        uint32_t k0 = (p0 < p2) ? s_keys[p0] : 0u;
        int32_t i0 = (p0 < p2) ? s_idx[p0] : INT_MAX;
        uint32_t k1 = (p1 < p2) ? s_keys[p1] : 0u;
        int32_t i1 = (p1 < p2) ? s_idx[p1] : INT_MAX;

        for (int32_t size = 2; size <= init_max_size; size <<= 1) {
            warp_bitonic_merge_64(warp, lane, k0, i0, k1, i1, size, size >> 1);
        }

        if (p0 < p2) { s_keys[p0] = k0; s_idx[p0] = i0; }
        if (p1 < p2) { s_keys[p1] = k1; s_idx[p1] = i1; }
    }
    __syncthreads();

    // Phase 2: cross-warp stages size = 128 .. p2, with stride = 32..1 fused in warp registers
    for (int32_t size = 128; size <= p2; size <<= 1) {
        for (int32_t stride = size >> 1; stride >= 64; stride >>= 1) {
            for (int32_t t = tid; t < (p2 >> 1); t += 256) {
                const int32_t pos = 2 * t - (t & (stride - 1));
                const int32_t partner = pos + stride;
                const bool dir_desc = ((pos & size) == 0);
                const uint32_t ka = s_keys[pos];
                const uint32_t kb = s_keys[partner];
                const int32_t ia = s_idx[pos];
                const int32_t ib = s_idx[partner];
                const bool ab = topk_pair_a_better(ka, ia, kb, ib);
                const bool do_swap = dir_desc ? (!ab && !(ia == INT_MAX && ib == INT_MAX)) : ab;
                if (do_swap) {
                    s_keys[pos] = kb;
                    s_keys[partner] = ka;
                    s_idx[pos] = ib;
                    s_idx[partner] = ia;
                }
            }
            __syncthreads();
        }
        if (base < p2) {
            const int32_t p0 = base + 2 * lane;
            const int32_t p1 = p0 + 1;
            uint32_t k0 = s_keys[p0];
            int32_t i0 = s_idx[p0];
            uint32_t k1 = s_keys[p1];
            int32_t i1 = s_idx[p1];
            warp_bitonic_merge_64(warp, lane, k0, i0, k1, i1, size, 32);
            s_keys[p0] = k0;
            s_idx[p0] = i0;
            s_keys[p1] = k1;
            s_idx[p1] = i1;
        }
        __syncthreads();
    }
}

template <int32_t N>
__device__ __forceinline__ bool smem_hist_find_bin(
    const uint32_t* s_hist,
    int32_t rem,
    int32_t* s_warp_sums,
    int32_t& out_bin,
    int32_t& out_gt,
    int32_t& out_eq
) {
    static_assert(N == 4096 || N == 256, "N must be 4096 or 256");
    constexpr int32_t kPerThread = N / 256;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t b_hi = (N - 1) - tid * kPerThread;

    uint32_t local_c[kPerThread];
    uint32_t t_sum = 0u;
    if constexpr (kPerThread == 16) {
        const int32_t b_lo = b_hi - 15;
        const uint4* h4 = reinterpret_cast<const uint4*>(s_hist + b_lo);
        const uint4 v3 = h4[3];
        const uint4 v2 = h4[2];
        const uint4 v1 = h4[1];
        const uint4 v0 = h4[0];
        local_c[0]  = v3.w; local_c[1]  = v3.z; local_c[2]  = v3.y; local_c[3]  = v3.x;
        local_c[4]  = v2.w; local_c[5]  = v2.z; local_c[6]  = v2.y; local_c[7]  = v2.x;
        local_c[8]  = v1.w; local_c[9]  = v1.z; local_c[10] = v1.y; local_c[11] = v1.x;
        local_c[12] = v0.w; local_c[13] = v0.z; local_c[14] = v0.y; local_c[15] = v0.x;
        #pragma unroll
        for (int32_t k = 0; k < 16; ++k) {
            t_sum += local_c[k];
        }
    } else {
        local_c[0] = s_hist[b_hi];
        t_sum = local_c[0];
    }

    uint32_t w_val = t_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_val, off);
        if (lane >= off) w_val += up;
    }
    if (lane == 31) s_warp_sums[warp] = static_cast<int32_t>(w_val);
    __syncthreads();

    if (warp == 0) {
        uint32_t v = (lane < 8) ? static_cast<uint32_t>(s_warp_sums[lane]) : 0u;
        const uint32_t orig = v;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if (lane >= off) v += up;
        }
        if (lane < 8) s_warp_sums[lane] = static_cast<int32_t>(v - orig);
    }
    __syncthreads();

    const uint32_t t_excl = static_cast<uint32_t>(s_warp_sums[warp]) + (w_val - t_sum);
    const uint32_t t_incl = t_excl + t_sum;
    const uint32_t urem = static_cast<uint32_t>(rem);
    if (t_excl < urem && t_incl >= urem) {
        uint32_t acc = t_excl;
        #pragma unroll
        for (int32_t k = 0; k < kPerThread; ++k) {
            const uint32_t c = local_c[k];
            if (acc + c >= urem) {
                out_bin = b_hi - k;
                out_gt = static_cast<int32_t>(acc);
                out_eq = static_cast<int32_t>(c);
                return true;
            }
            acc += c;
        }
    }
    return false;
}

// Mode 0: full 32-bit (4 passes: 8+8+8+8)
// Mode 1: low 22-bit  (3 passes: 8+8+6, top 10 bits fixed in init_prefix)
// Mode 2: low 12-bit  (2 passes: 6+6,   top 20 bits fixed in init_prefix)
// Mode 3: low 20-bit  (3 passes: 8+8+4, top 12 bits fixed in init_prefix)
// Mode 4: low 8-bit   (1 pass:   8,     top 24 bits fixed in init_prefix)
// Early-exits immediately when s_remaining == s_count_eq and fuses s_hist zeroing.
template <int Mode>
__device__ __forceinline__ void smem_radix_select_u32_bits(
    const uint32_t* s_arr,
    int32_t n,
    int32_t k,
    uint32_t init_prefix,
    uint32_t* s_hist,
    int32_t* s_warp_sums,
    uint32_t& s_prefix,
    int32_t& s_remaining,
    int32_t& s_count_gt,
    int32_t& s_count_eq
) {
    static_assert(Mode >= 0 && Mode <= 4, "Mode must be 0..4");
    constexpr int kNumPasses =
        (Mode == 0) ? 4 :
        ((Mode == 1 || Mode == 3) ? 3 : ((Mode == 2) ? 2 : 1));
    constexpr int kShifts[4] = {
        (Mode == 0) ? 24 : ((Mode == 1) ? 14 : ((Mode == 2) ? 6 : ((Mode == 3) ? 12 : 0))),
        (Mode == 0) ? 16 : ((Mode == 1) ? 6  : ((Mode == 2) ? 0 : ((Mode == 3) ? 4  : 0))),
        (Mode == 0) ? 8  : 0,
        0
    };
    constexpr int kBits[4] = {
        (Mode == 2) ? 6 : 8,
        (Mode == 2) ? 6 : 8,
        (Mode == 1) ? 6 : ((Mode == 3) ? 4 : 8),
        8
    };

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    s_hist[tid] = 0u;
    if (tid == 0) {
        s_prefix = init_prefix;
        s_remaining = k;
        s_count_gt = 0;
        s_count_eq = 0;
    }
    __syncthreads();

    for (int pass = 0; pass < kNumPasses; ++pass) {
        const int shift = kShifts[pass];
        const int bits = kBits[pass];
        const int32_t bin_count = 1 << bits;
        const uint32_t bin_mask = static_cast<uint32_t>(bin_count - 1);
        const int prev_shift = shift + bits;
        const uint32_t mask = (prev_shift >= 32) ? 0u : (0xFFFFFFFFu << prev_shift);
        const uint32_t prefix = s_prefix;
        const uint32_t rem = static_cast<uint32_t>(s_remaining);

        for (int32_t base = 0; base < n; base += 256) {
            const int32_t i = base + tid;
            const bool in_range = (i < n);
            const uint32_t key = in_range ? s_arr[i] : 0u;
            const bool match = in_range && ((key & mask) == prefix);
            warp_hist_add_smem(s_hist, match, (key >> shift) & bin_mask);
        }
        __syncthreads();

        const uint32_t my_c = (tid < bin_count) ? s_hist[bin_count - 1 - tid] : 0u;
        uint32_t w_val = my_c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_val, off);
            if (lane >= off) w_val += up;
        }
        if (lane == 31) s_warp_sums[warp] = static_cast<int32_t>(w_val);
        __syncthreads();

        // All warps finished reading s_hist; fuse zeroing for the next pass into the warp-0 scan window.
        if (pass + 1 < kNumPasses) {
            s_hist[tid] = 0u;
        }
        if (warp == 0) {
            uint32_t v = (lane < 8) ? static_cast<uint32_t>(s_warp_sums[lane]) : 0u;
            const uint32_t orig = v;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, off);
                if (lane >= off) v += up;
            }
            if (lane < 8) s_warp_sums[lane] = static_cast<int32_t>(v - orig);
        }
        __syncthreads();

        const uint32_t excl = static_cast<uint32_t>(s_warp_sums[warp]) + (w_val - my_c);
        const uint32_t incl = excl + my_c;
        if (tid < bin_count && excl < rem && incl >= rem) {
            const uint32_t chosen = static_cast<uint32_t>(bin_count - 1 - tid);
            s_prefix = prefix | (chosen << shift);
            s_count_gt += static_cast<int32_t>(excl);
            s_remaining = static_cast<int32_t>(rem - excl);
            s_count_eq = static_cast<int32_t>(my_c);
        }
        __syncthreads();

        // Early exit: all elements in the chosen bin belong in top-k (no further passes or tie-break needed).
        if (s_remaining == s_count_eq) {
            break;
        }
    }
}

__device__ __forceinline__ void warp_emit_u32_i32_smem(
    bool take,
    uint32_t key,
    int32_t idx_val,
    int32_t lane,
    uint32_t* counter,
    uint32_t base_offset,
    uint32_t max_cap,
    uint32_t* dst_k,
    int32_t* dst_i
) {
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, take);
    if (mask == 0u) return;
    const int leader = __ffs(static_cast<int>(mask)) - 1;
    uint32_t base = 0u;
    if (lane == leader) {
        base = atomicAdd(counter, static_cast<uint32_t>(__popc(mask)));
    }
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
    if (take) {
        const uint32_t lane_mask = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
        const uint32_t slot = base_offset + base + static_cast<uint32_t>(__popc(mask & lane_mask));
        if (slot < max_cap) {
            dst_k[slot] = key;
            dst_i[slot] = idx_val;
        }
    }
}

__device__ __forceinline__ void scan_scores_load_cand_vec4(
    const float* __restrict__ scores,
    int32_t groups,
    int32_t tid,
    uint32_t* s_ord,
    int32_t* s_cidx
) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(scores);
    if ((addr & 3u) == 0u && groups >= 8) {
        const int32_t lead = static_cast<int32_t>((4u - ((addr >> 2) & 3u)) & 3u);
        if (tid < lead) {
            s_ord[tid] = float_to_ordered_u32(__ldg(scores + tid));
            s_cidx[tid] = tid;
        }
        const int32_t n4 = (groups - lead) >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(scores + lead);
        for (int32_t i4 = tid; i4 < n4; i4 += 256) {
            const float4 v = __ldg(sc4 + i4);
            const int32_t g0 = lead + (i4 << 2);
            s_ord[g0 + 0] = float_to_ordered_u32(v.x);
            s_ord[g0 + 1] = float_to_ordered_u32(v.y);
            s_ord[g0 + 2] = float_to_ordered_u32(v.z);
            s_ord[g0 + 3] = float_to_ordered_u32(v.w);
            s_cidx[g0 + 0] = g0 + 0;
            s_cidx[g0 + 1] = g0 + 1;
            s_cidx[g0 + 2] = g0 + 2;
            s_cidx[g0 + 3] = g0 + 3;
        }
        const int32_t tail_base = lead + (n4 << 2);
        const int32_t g = tail_base + tid;
        if (g < groups) {
            s_ord[g] = float_to_ordered_u32(__ldg(scores + g));
            s_cidx[g] = g;
        }
    } else {
        for (int32_t g = tid; g < groups; g += 256) {
            s_ord[g] = float_to_ordered_u32(__ldg(scores + g));
            s_cidx[g] = g;
        }
    }
}

template <bool CheckPrefix>
__device__ __forceinline__ void scan_scores_hist_vec4(
    const float* __restrict__ scores,
    int32_t groups,
    int32_t tid,
    uint32_t mask,
    uint32_t prefix,
    int shift,
    uint32_t bin_mask,
    uint32_t* s_hist
) {
    auto push = [&](bool ok, float val) {
        const uint32_t key = ok ? float_to_ordered_u32(val) : 0u;
        const bool active = CheckPrefix ? (ok && ((key & mask) == prefix)) : ok;
        warp_hist_add_smem(s_hist, active, (key >> shift) & bin_mask);
    };
    const uintptr_t addr = reinterpret_cast<uintptr_t>(scores);
    if ((addr & 3u) == 0u && groups >= 8) {
        const int32_t lead = static_cast<int32_t>((4u - ((addr >> 2) & 3u)) & 3u);
        if (lead > 0) {
            const bool ok = (tid < lead);
            push(ok, ok ? __ldg(scores + tid) : 0.0f);
        }
        const int32_t n4 = (groups - lead) >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(scores + lead);
        for (int32_t base4 = 0; base4 < n4; base4 += 256) {
            const int32_t i4 = base4 + tid;
            const bool ok = (i4 < n4);
            const float4 v = ok ? __ldg(sc4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            push(ok, v.x);
            push(ok, v.y);
            push(ok, v.z);
            push(ok, v.w);
        }
        const int32_t tail_base = lead + (n4 << 2);
        if (tail_base < groups) {
            const int32_t g = tail_base + tid;
            const bool ok = (g < groups);
            push(ok, ok ? __ldg(scores + g) : 0.0f);
        }
    } else {
        for (int32_t base = 0; base < groups; base += 256) {
            const int32_t g = base + tid;
            const bool ok = (g < groups);
            push(ok, ok ? __ldg(scores + g) : 0.0f);
        }
    }
}

// PartMode 0: exact fit (key >= coarse_prefix -> s_keys)
// PartMode 1: partition (masked > coarse_prefix -> s_keys, masked == coarse_prefix -> s_cand)
// PartMode 2: strict-gt only (key > coarse_prefix -> s_keys)
template <int PartMode>
__device__ __forceinline__ void scan_scores_partition_vec4(
    const float* __restrict__ scores,
    int32_t groups,
    int32_t tid,
    int32_t lane,
    uint32_t coarse_mask,
    uint32_t coarse_prefix,
    uint32_t* s_gt_pos,
    uint32_t gt_cap,
    uint32_t* s_keys,
    int32_t* s_idx,
    uint32_t* s_eq_pos,
    uint32_t* s_cand_ord,
    int32_t* s_cand_cidx
) {
    auto handle = [&](bool ok, float val, int32_t g) {
        const uint32_t key = ok ? float_to_ordered_u32(val) : 0u;
        if constexpr (PartMode == 0) {
            const bool take = ok && (key >= coarse_prefix);
            warp_emit_u32_i32_smem(take, key, g, lane, s_gt_pos, 0u, gt_cap, s_keys, s_idx);
        } else if constexpr (PartMode == 1) {
            const uint32_t masked = key & coarse_mask;
            const bool is_gt = ok && (masked > coarse_prefix);
            const bool is_eq = ok && (masked == coarse_prefix);
            warp_emit_u32_i32_smem(is_gt, key, g, lane, s_gt_pos, 0u, gt_cap, s_keys, s_idx);
            warp_emit_u32_i32_smem(is_eq, key, g, lane, s_eq_pos, 0u, 2048u, s_cand_ord, s_cand_cidx);
        } else {
            const bool is_gt = ok && (key > coarse_prefix);
            warp_emit_u32_i32_smem(is_gt, key, g, lane, s_gt_pos, 0u, gt_cap, s_keys, s_idx);
        }
    };
    const uintptr_t addr = reinterpret_cast<uintptr_t>(scores);
    if ((addr & 3u) == 0u && groups >= 8) {
        const int32_t lead = static_cast<int32_t>((4u - ((addr >> 2) & 3u)) & 3u);
        if (lead > 0) {
            const bool ok = (tid < lead);
            handle(ok, ok ? __ldg(scores + tid) : 0.0f, tid);
        }
        const int32_t n4 = (groups - lead) >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(scores + lead);
        for (int32_t base4 = 0; base4 < n4; base4 += 256) {
            const int32_t i4 = base4 + tid;
            const bool ok = (i4 < n4);
            const float4 v = ok ? __ldg(sc4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int32_t g0 = lead + (i4 << 2);
            handle(ok, v.x, g0 + 0);
            handle(ok, v.y, g0 + 1);
            handle(ok, v.z, g0 + 2);
            handle(ok, v.w, g0 + 3);
        }
        const int32_t tail_base = lead + (n4 << 2);
        if (tail_base < groups) {
            const int32_t g = tail_base + tid;
            const bool ok = (g < groups);
            handle(ok, ok ? __ldg(scores + g) : 0.0f, g);
        }
    } else {
        for (int32_t base = 0; base < groups; base += 256) {
            const int32_t g = base + tid;
            const bool ok = (g < groups);
            handle(ok, ok ? __ldg(scores + g) : 0.0f, g);
        }
    }
}

__device__ __forceinline__ void block_select_top_groups_smem_12bit(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected,
    int32_t* __restrict__ token_indices,
    int groups,
    int ratio,
    int causal_len,
    int top_groups
) {
    // Static SMEM: s_keys[512] (2 KiB) + s_idx[512] (2 KiB) + union(hist12[4096], ord[2048]+cidx[2048]) (16 KiB)
    // + s_hist256[256] (1 KiB) + scalars (~0.1 KiB) = ~21.1 KiB <= 24 KiB!
    __shared__ uint32_t s_keys[512];
    __shared__ int32_t s_idx[512];
    union alignas(16) SelectBuf {
        struct {
            uint32_t ord[2048];
            int32_t cidx[2048];
        } cand;
        uint32_t hist12[4096];
    };
    __shared__ SelectBuf s_buf;
    __shared__ uint32_t s_hist256[256];
    __shared__ int32_t s_warp_sums[8];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_count_gt;
    __shared__ int32_t s_count_eq;
    __shared__ uint32_t s_gt_pos;
    __shared__ uint32_t s_eq_pos;
    __shared__ int32_t s_eq_written;
    __shared__ int32_t s_tile_eq_total;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;

    auto warp_emit_smem = [&](bool take, uint32_t key, int32_t idx_val,
                              uint32_t* counter, uint32_t base_offset, uint32_t max_cap,
                              uint32_t* dst_k, int32_t* dst_i) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, take);
        if (mask == 0u) return;
        const int leader = __ffs(static_cast<int>(mask)) - 1;
        uint32_t base = 0u;
        if (lane == leader) {
            base = atomicAdd(counter, static_cast<uint32_t>(__popc(mask)));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (take) {
            const uint32_t lane_mask = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
            const uint32_t slot = base_offset + base + static_cast<uint32_t>(__popc(mask & lane_mask));
            if (slot < max_cap) {
                dst_k[slot] = key;
                dst_i[slot] = idx_val;
            }
        }
    };

    auto finalize_smem_candidates = [&](int32_t gt_offset, int32_t work_n, int32_t work_k,
                                        uint32_t threshold_key, int32_t sub_gt, int32_t sub_eq) {
        const int32_t need_eq = work_k - sub_gt;
        if (tid == 0) {
            s_gt_pos = 0u;
            s_eq_pos = 0u;
        }
        __syncthreads();
        if (sub_eq <= need_eq) {
            for (int32_t base = 0; base < work_n; base += 256) {
                const int32_t i = base + tid;
                const bool ok = (i < work_n);
                const uint32_t key = ok ? s_buf.cand.ord[i] : 0u;
                const bool take = ok && (key >= threshold_key);
                warp_emit_smem(
                    take, key, take ? s_buf.cand.cidx[i] : 0,
                    &s_gt_pos, static_cast<uint32_t>(gt_offset), static_cast<uint32_t>(top_groups),
                    s_keys, s_idx);
            }
            __syncthreads();
        } else {
            for (int32_t base = 0; base < work_n; base += 256) {
                const int32_t i = base + tid;
                const bool ok = (i < work_n);
                const uint32_t key = ok ? s_buf.cand.ord[i] : 0u;
                const bool is_gt = ok && (key > threshold_key);
                warp_emit_smem(
                    is_gt, key, is_gt ? s_buf.cand.cidx[i] : 0,
                    &s_gt_pos, static_cast<uint32_t>(gt_offset), static_cast<uint32_t>(gt_offset + sub_gt),
                    s_keys, s_idx);
                if (ok) {
                    s_buf.cand.ord[i] = (key == threshold_key)
                        ? ~static_cast<uint32_t>(s_buf.cand.cidx[i])
                        : 0u;
                }
            }
            __syncthreads();
            smem_radix_select_u32_bits<0>(
                s_buf.cand.ord, work_n, need_eq, 0u, s_hist256, s_warp_sums,
                s_prefix, s_remaining, s_count_gt, s_count_eq);
            const uint32_t idx_thresh_ord = s_prefix;
            for (int32_t base = 0; base < work_n; base += 256) {
                const int32_t i = base + tid;
                const bool take = (i < work_n) && (s_buf.cand.ord[i] >= idx_thresh_ord);
                warp_emit_smem(
                    take, threshold_key, take ? s_buf.cand.cidx[i] : 0,
                    &s_eq_pos, static_cast<uint32_t>(gt_offset + sub_gt), static_cast<uint32_t>(top_groups),
                    s_keys, s_idx);
            }
            __syncthreads();
        }
    };

    if (top_groups > 0) {
        if (top_groups == groups) {
            for (int g = tid; g < groups; g += 256) {
                s_keys[g] = float_to_ordered_u32(__ldg(scores + g));
                s_idx[g] = g;
            }
            __syncthreads();
        } else if (groups <= 2048) {
            // All groups fit in SMEM: load once, run 4x8-bit SMEM radix + exact smallest-index tie-break.
            scan_scores_load_cand_vec4(scores, groups, tid, s_buf.cand.ord, s_buf.cand.cidx);
            __syncthreads();
            smem_radix_select_u32_bits<0>(
                s_buf.cand.ord, groups, top_groups, 0u, s_hist256, s_warp_sums,
                s_prefix, s_remaining, s_count_gt, s_count_eq);
            finalize_smem_candidates(0, groups, top_groups, s_prefix, s_count_gt, s_count_eq);
        } else {
            // Pass 0: 12-bit global radix histogram (bits 31..20, 4096 bins in s_buf.hist12).
            uint4* h4 = reinterpret_cast<uint4*>(s_buf.hist12);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                h4[tid + k * 256] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            scan_scores_hist_vec4<false>(scores, groups, tid, 0u, 0u, 20, 0xFFFu, s_buf.hist12);
            __syncthreads();

            {
                int32_t chosen = 0, out_gt = 0, out_eq = 0;
                if (smem_hist_find_bin<4096>(s_buf.hist12, top_groups, s_warp_sums, chosen, out_gt, out_eq)) {
                    s_prefix = static_cast<uint32_t>(chosen) << 20;
                    s_count_gt = out_gt;
                    s_remaining = top_groups - out_gt;
                    s_count_eq = out_eq;
                }
            }
            __syncthreads();

            uint32_t coarse_mask = 0xFFF00000u;
            int32_t smem_mode = 3; // 20 remaining bits (8+8+4)

            if (s_count_eq > 2048) {
                // Pass 1: 12-bit global radix histogram (bits 19..8, 4096 bins in s_buf.hist12).
                const uint32_t prev_prefix = s_prefix;
                const int32_t prev_rem = s_remaining;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    h4[tid + k * 256] = make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();

                scan_scores_hist_vec4<true>(scores, groups, tid, 0xFFF00000u, prev_prefix, 8, 0xFFFu, s_buf.hist12);
                __syncthreads();

                {
                    int32_t chosen = 0, out_gt = 0, out_eq = 0;
                    if (smem_hist_find_bin<4096>(s_buf.hist12, prev_rem, s_warp_sums, chosen, out_gt, out_eq)) {
                        s_prefix = prev_prefix | (static_cast<uint32_t>(chosen) << 8);
                        s_count_gt += out_gt;
                        s_remaining = prev_rem - out_gt;
                        s_count_eq = out_eq;
                    }
                }
                __syncthreads();
                coarse_mask = 0xFFFFFF00u;
                smem_mode = 4; // 8 remaining bits

                if (s_count_eq > 2048) {
                    // Pass 2: final 8-bit global radix histogram (bits 7..0, 256 bins in s_hist256).
                    const uint32_t p1_prefix = s_prefix;
                    const int32_t p1_rem = s_remaining;
                    s_hist256[tid] = 0u;
                    __syncthreads();

                    scan_scores_hist_vec4<true>(scores, groups, tid, 0xFFFFFF00u, p1_prefix, 0, 0xFFu, s_hist256);
                    __syncthreads();

                    {
                        int32_t chosen = 0, out_gt = 0, out_eq = 0;
                        if (smem_hist_find_bin<256>(s_hist256, p1_rem, s_warp_sums, chosen, out_gt, out_eq)) {
                            s_prefix = p1_prefix | static_cast<uint32_t>(chosen);
                            s_count_gt += out_gt;
                            s_remaining = p1_rem - out_gt;
                            s_count_eq = out_eq;
                        }
                    }
                    __syncthreads();
                    coarse_mask = 0xFFFFFFFFu;
                    smem_mode = -1; // all 32 bits exact
                }
            }

            // s_buf.hist12 is now dead; safe to alias s_buf.cand!
            const uint32_t coarse_prefix = s_prefix;
            const int32_t gt_cnt = s_count_gt;
            const int32_t eq_cnt = s_count_eq;
            const int32_t rem = s_remaining;

            if (eq_cnt == rem) {
                // Exact fit: all keys >= coarse_prefix belong in top_groups!
                if (tid == 0) s_gt_pos = 0u;
                __syncthreads();
                scan_scores_partition_vec4<0>(
                    scores, groups, tid, lane, coarse_mask, coarse_prefix,
                    &s_gt_pos, static_cast<uint32_t>(top_groups), s_keys, s_idx,
                    nullptr, nullptr, nullptr);
                __syncthreads();
            } else if (eq_cnt <= 2048) {
                // Partition in 1 vectorized global pass: strictly-greater straight to s_keys,
                // boundary bin into s_buf.cand[0..eq_cnt-1] for SMEM refinement!
                if (tid == 0) {
                    s_gt_pos = 0u;
                    s_eq_pos = 0u;
                }
                __syncthreads();
                scan_scores_partition_vec4<1>(
                    scores, groups, tid, lane, coarse_mask, coarse_prefix,
                    &s_gt_pos, static_cast<uint32_t>(gt_cnt), s_keys, s_idx,
                    &s_eq_pos, s_buf.cand.ord, s_buf.cand.cidx);
                __syncthreads();

                if (smem_mode == -1) {
                    // All eq_cnt entries share exact 32-bit key coarse_prefix -> smallest-index tie-break in SMEM!
                    for (int32_t i = tid; i < eq_cnt; i += 256) {
                        s_buf.cand.ord[i] = ~static_cast<uint32_t>(s_buf.cand.cidx[i]);
                    }
                    __syncthreads();
                    smem_radix_select_u32_bits<0>(
                        s_buf.cand.ord, eq_cnt, rem, 0u, s_hist256, s_warp_sums,
                        s_prefix, s_remaining, s_count_gt, s_count_eq);
                    const uint32_t idx_thresh_ord = s_prefix;
                    if (tid == 0) s_eq_pos = 0u;
                    __syncthreads();
                    for (int32_t base = 0; base < eq_cnt; base += 256) {
                        const int32_t i = base + tid;
                        const bool take = (i < eq_cnt) && (s_buf.cand.ord[i] >= idx_thresh_ord);
                        warp_emit_smem(
                            take, coarse_prefix, take ? s_buf.cand.cidx[i] : 0,
                            &s_eq_pos, static_cast<uint32_t>(gt_cnt), static_cast<uint32_t>(top_groups),
                            s_keys, s_idx);
                    }
                    __syncthreads();
                } else {
                    if (smem_mode == 3) {
                        smem_radix_select_u32_bits<3>(
                            s_buf.cand.ord, eq_cnt, rem, coarse_prefix, s_hist256, s_warp_sums,
                            s_prefix, s_remaining, s_count_gt, s_count_eq);
                    } else {
                        smem_radix_select_u32_bits<4>(
                            s_buf.cand.ord, eq_cnt, rem, coarse_prefix, s_hist256, s_warp_sums,
                            s_prefix, s_remaining, s_count_gt, s_count_eq);
                    }
                    finalize_smem_candidates(gt_cnt, eq_cnt, rem, s_prefix, s_count_gt, s_count_eq);
                }
            } else {
                // Massive exact 32-bit tie fallback (eq_cnt > 2048, smem_mode == -1):
                // Phase 1 (vectorized): collect strictly-greater keys if any.
                if (gt_cnt > 0) {
                    if (tid == 0) s_gt_pos = 0u;
                    __syncthreads();
                    scan_scores_partition_vec4<2>(
                        scores, groups, tid, lane, coarse_mask, coarse_prefix,
                        &s_gt_pos, static_cast<uint32_t>(gt_cnt), s_keys, s_idx,
                        nullptr, nullptr, nullptr);
                    __syncthreads();
                }
                // Phase 2 (ascending index order, early exit): collect first `rem` exact-tie keys.
                if (tid == 0) s_eq_written = 0;
                __syncthreads();
                for (int32_t base = 0; base < groups; base += 256) {
                    if (s_eq_written >= rem) break;
                    const int32_t g = base + tid;
                    const bool in_range = (g < groups);
                    const uint32_t key = in_range ? float_to_ordered_u32(__ldg(scores + g)) : 0u;
                    const bool is_eq = in_range && (key == coarse_prefix);
                    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
                    const int32_t warp_cnt = __popc(ballot);
                    const uint32_t lane_mask = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
                    const int32_t lane_off = __popc(ballot & lane_mask);
                    if (lane == 0) s_warp_sums[warp] = warp_cnt;
                    __syncthreads();
                    if (tid == 0) {
                        int32_t running = 0;
                        #pragma unroll
                        for (int32_t w = 0; w < 8; ++w) {
                            const int32_t c = s_warp_sums[w];
                            s_warp_sums[w] = running;
                            running += c;
                        }
                        s_tile_eq_total = running;
                    }
                    __syncthreads();
                    const int32_t eq_rank = s_eq_written + s_warp_sums[warp] + lane_off;
                    if (is_eq && eq_rank < rem) {
                        const int32_t slot = gt_cnt + eq_rank;
                        if (slot < 512) {
                            s_keys[slot] = coarse_prefix;
                            s_idx[slot] = g;
                        }
                    }
                    __syncthreads();
                    if (tid == 0) s_eq_written += s_tile_eq_total;
                    __syncthreads();
                }
            }
        }

        int p2 = 1;
        while (p2 < top_groups) p2 <<= 1;
        for (int i = top_groups + tid; i < p2; i += 256) {
            s_keys[i] = 0u;
            s_idx[i] = INT_MAX;
        }
        __syncthreads();

        block_bitonic_sort_desc_u32_i32(s_keys, s_idx, p2);

        if (ratio == 4 && ((reinterpret_cast<uintptr_t>(token_indices) & 15u) == 0u)) {
            int4* tok4 = reinterpret_cast<int4*>(token_indices);
            for (int j = tid; j < top_groups; j += 256) {
                const int32_t g = s_idx[j];
                if (selected) selected[j] = g;
                const int32_t base = g << 2;
                tok4[j] = make_int4(base, base + 1, base + 2, base + 3);
            }
        } else {
            for (int j = tid; j < top_groups; j += 256) {
                if (selected) selected[j] = s_idx[j];
            }
            const int total_sel_tokens = top_groups * ratio;
            for (int idx = tid; idx < total_sel_tokens; idx += 256) {
                const int j = idx / ratio;
                const int r = idx % ratio;
                token_indices[idx] = s_idx[j] * ratio + r;
            }
        }
    }

    const int tail_start = groups * ratio;
    for (int p = tail_start + tid; p < causal_len; p += 256) {
        token_indices[top_groups * ratio + p - tail_start] = p;
    }
}

__device__ __forceinline__ void block_select_top_groups_smem_legacy(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected,
    int32_t* __restrict__ token_indices,
    int groups,
    int ratio,
    int causal_len,
    int top_groups
) {
    // ~13.3 KiB static SMEM (caches ordered score keys for groups <= 2048)
    __shared__ uint32_t s_keys[512];
    __shared__ int32_t s_idx[512];
    __shared__ uint32_t s_ord[2048];
    __shared__ int32_t s_cidx[2048];
    __shared__ uint32_t s_hist[256];
    __shared__ int candidate_count;
    __shared__ int write_offset;
    __shared__ int32_t s_warp_sums[8];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_count_gt;
    __shared__ uint32_t s_gt_pos;
    __shared__ int32_t s_eq_written;
    __shared__ int32_t s_need_eq_eff;
    __shared__ int32_t s_tile_eq_total;

    if (top_groups > 0) {
        if (top_groups == groups) {
            for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                s_keys[g] = float_to_ordered_u32(scores[g]);
                s_idx[g] = g;
            }
            __syncthreads();
        } else {
            const bool cache_ord = (groups <= 2048);
            if (cache_ord) {
                if ((groups & 3) == 0 && ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u)) {
                    const int g4_cnt = groups >> 2;
                    const float4* sc4 = reinterpret_cast<const float4*>(scores);
                    for (int g4 = threadIdx.x; g4 < g4_cnt; g4 += blockDim.x) {
                        const float4 v = __ldg(sc4 + g4);
                        const int base = g4 << 2;
                        s_ord[base + 0] = float_to_ordered_u32(v.x);
                        s_ord[base + 1] = float_to_ordered_u32(v.y);
                        s_ord[base + 2] = float_to_ordered_u32(v.z);
                        s_ord[base + 3] = float_to_ordered_u32(v.w);
                    }
                } else {
                    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                        s_ord[g] = float_to_ordered_u32(__ldg(scores + g));
                    }
                }
            }
            if (threadIdx.x == 0) {
                s_prefix = 0u;
                s_remaining = top_groups;
                s_count_gt = 0;
                s_gt_pos = 0u;
                s_eq_written = 0;
            }
            __syncthreads();

            auto load_ord = [&](int g) -> uint32_t {
                return cache_ord ? s_ord[g] : float_to_ordered_u32(__ldg(scores + g));
            };

            bool compact = false;
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - pass * 8;
                const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
                const uint32_t prefix = s_prefix;
                s_hist[threadIdx.x] = 0u;
                __syncthreads();

                if (compact) {
                    for (int base = 0; base < candidate_count; base += 256) {
                        int i = base + threadIdx.x;
                        uint32_t key = i < candidate_count ? s_ord[i] : 0;
                        warp_hist_add_smem(s_hist, i < candidate_count && (key & mask) == prefix, (key >> shift) & 255);
                    }
                } else if (!cache_ord && (groups & 3) == 0 && ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u)) {
                    const float4* sc4 = reinterpret_cast<const float4*>(scores);
                    const int g4_cnt = groups >> 2;
                    for (int base4 = 0; base4 < g4_cnt; base4 += blockDim.x) {
                        const int g4 = base4 + threadIdx.x;
                        const bool in_range = g4 < g4_cnt;
                        const float4 v = in_range ? __ldg(sc4 + g4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        const uint32_t k0 = float_to_ordered_u32(v.x);
                        const uint32_t k1 = float_to_ordered_u32(v.y);
                        const uint32_t k2 = float_to_ordered_u32(v.z);
                        const uint32_t k3 = float_to_ordered_u32(v.w);
                        warp_hist_add_smem(s_hist, in_range && ((k0 & mask) == prefix), (k0 >> shift) & 0xFFu);
                        warp_hist_add_smem(s_hist, in_range && ((k1 & mask) == prefix), (k1 >> shift) & 0xFFu);
                        warp_hist_add_smem(s_hist, in_range && ((k2 & mask) == prefix), (k2 >> shift) & 0xFFu);
                        warp_hist_add_smem(s_hist, in_range && ((k3 & mask) == prefix), (k3 >> shift) & 0xFFu);
                    }
                } else {
                    for (int base = 0; base < groups; base += blockDim.x) {
                        const int g = base + threadIdx.x;
                        const bool in_range = g < groups;
                        const uint32_t key = in_range ? load_ord(g) : 0u;
                        const bool match = in_range && ((key & mask) == prefix);
                        warp_hist_add_smem(s_hist, match, (key >> shift) & 0xFFu);
                    }
                }
                __syncthreads();

                if (threadIdx.x == 0) {
                    int acc = 0;
                    int chosen = 0;
                    const int rem = s_remaining;
                    for (int b = 255; b >= 0; --b) {
                        const int c = static_cast<int>(s_hist[b]);
                        if (acc + c >= rem) {
                            chosen = b;
                            s_count_gt += acc;
                            s_remaining = rem - acc;
                            if (!compact) candidate_count = s_count_gt + c;
                            break;
                        }
                        acc += c;
                    }
                    s_prefix = prefix | (static_cast<uint32_t>(chosen) << shift);
                }
                __syncthreads();
                if (!cache_ord && !compact && pass < 3 && candidate_count <= 2048) {
                    if (threadIdx.x == 0) write_offset = 0;
                    __syncthreads();
                    const uint32_t lower_bound = s_prefix;
                    for (int g = threadIdx.x; g < groups; g += 256) {
                        const uint32_t key = float_to_ordered_u32(__ldg(scores + g));
                        if (key >= lower_bound) {
                            const int slot = atomicAdd(&write_offset, 1);
                            s_ord[slot] = key;
                            s_cidx[slot] = g;
                        }
                    }
                    __syncthreads();
                    compact = true;
                }
            }

            const uint32_t threshold_key = s_prefix;
            const int count_gt = s_count_gt;
            const int need_eq = top_groups - count_gt;
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;

            const bool vec4_collect = !cache_ord && (groups & 3) == 0 &&
                ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);
            if (compact) {
                // Candidates (all keys >= final-cutoff prefix) are already in SMEM with indices.
                const int n_cand = candidate_count;
                for (int i = threadIdx.x; i < n_cand; i += blockDim.x) {
                    const uint32_t key = s_ord[i];
                    if (key > threshold_key) {
                        const uint32_t slot = atomicAdd(&s_gt_pos, 1u);
                        s_keys[slot] = key;
                        s_idx[slot] = s_cidx[i];
                    }
                }
                __syncthreads();
                for (int i = threadIdx.x; i < n_cand; i += blockDim.x) {
                    if (s_ord[i] != threshold_key) continue;
                    const int32_t idx = s_cidx[i];
                    int rank = 0;
                    for (int j = 0; j < n_cand; ++j) {
                        rank += (s_ord[j] == threshold_key && s_cidx[j] < idx) ? 1 : 0;
                    }
                    if (rank < need_eq) {
                        s_keys[count_gt + rank] = threshold_key;
                        s_idx[count_gt + rank] = idx;
                    }
                }
                __syncthreads();
            } else if (vec4_collect) {
                // Phase 1 (float4): collect >threshold keys, count ==threshold keys.
                const float4* sc4 = reinterpret_cast<const float4*>(scores);
                const int g4_cnt = groups >> 2;
                int eq_local = 0;
                for (int base4 = 0; base4 < g4_cnt; base4 += blockDim.x) {
                    const int g4 = base4 + threadIdx.x;
                    const bool in_range = g4 < g4_cnt;
                    const float4 v = in_range ? __ldg(sc4 + g4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const uint32_t keys[4] = {float_to_ordered_u32(v.x), float_to_ordered_u32(v.y),
                                              float_to_ordered_u32(v.z), float_to_ordered_u32(v.w)};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (in_range && keys[e] > threshold_key) {
                            const uint32_t slot = atomicAdd(&s_gt_pos, 1u);
                            if (slot < 512) { s_keys[slot] = keys[e]; s_idx[slot] = g4 * 4 + e; }
                        } else if (in_range && keys[e] == threshold_key) {
                            ++eq_local;
                        }
                    }
                }
                __syncthreads();
                if (eq_local > 0) atomicAdd(&s_eq_written, eq_local);
                __syncthreads();
                if (threadIdx.x == 0) {
                    s_need_eq_eff = min(need_eq, (int)s_eq_written);
                    s_eq_written = 0;
                }
                __syncthreads();
                const int need_eq_eff = s_need_eq_eff;
                // Phase 2 (scalar, index order, early exit): fill lowest-index ==threshold keys.
                for (int base = 0; base < groups; base += blockDim.x) {
                    if ((int)s_eq_written >= need_eq_eff) break;
                    const int g = base + threadIdx.x;
                    const bool in_range = g < groups;
                    const uint32_t key = in_range ? load_ord(g) : 0u;
                    const bool is_eq = in_range && (key == threshold_key);
                    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
                    const int warp_cnt = __popc(ballot);
                    const uint32_t lane_mask = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
                    const int lane_off = __popc(ballot & lane_mask);
                    if (lane == 0) s_warp_sums[warp] = warp_cnt;
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        int running = 0;
                        for (int w = 0; w < 8; ++w) {
                            const int c = s_warp_sums[w];
                            s_warp_sums[w] = running;
                            running += c;
                        }
                        s_tile_eq_total = running;
                    }
                    __syncthreads();
                    const int eq_rank = s_eq_written + s_warp_sums[warp] + lane_off;
                    if (is_eq && eq_rank < need_eq_eff) {
                        const int slot = count_gt + eq_rank;
                        if (slot < 512) { s_keys[slot] = key; s_idx[slot] = g; }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0) s_eq_written += s_tile_eq_total;
                    __syncthreads();
                }
            } else {
                for (int base = 0; base < groups; base += blockDim.x) {
                    const int g = base + threadIdx.x;
                    const bool in_range = g < groups;
                    const uint32_t key = in_range ? load_ord(g) : 0u;
                    if (in_range && key > threshold_key) {
                        const uint32_t slot = atomicAdd(&s_gt_pos, 1u);
                        s_keys[slot] = key;
                        s_idx[slot] = g;
                    }
                    if (s_eq_written < need_eq) {
                        const bool is_eq = in_range && (key == threshold_key);
                        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
                        const int warp_cnt = __popc(ballot);
                        const uint32_t lane_mask = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
                        const int lane_off = __popc(ballot & lane_mask);
                        if (lane == 0) s_warp_sums[warp] = warp_cnt;
                        __syncthreads();
                        if (threadIdx.x == 0) {
                            int running = 0;
                            for (int w = 0; w < 8; ++w) {
                                const int c = s_warp_sums[w];
                                s_warp_sums[w] = running;
                                running += c;
                            }
                            s_tile_eq_total = running;
                        }
                        __syncthreads();
                        const int eq_rank = s_eq_written + s_warp_sums[warp] + lane_off;
                        if (is_eq && eq_rank < need_eq) {
                            const int slot = count_gt + eq_rank;
                            s_keys[slot] = key;
                            s_idx[slot] = g;
                        }
                        __syncthreads();
                        if (threadIdx.x == 0) s_eq_written += s_tile_eq_total;
                        __syncthreads();
                    }
                }
            }
        }

        int p2 = 1;
        while (p2 < top_groups) p2 <<= 1;
        for (int i = top_groups + threadIdx.x; i < p2; i += blockDim.x) {
            s_keys[i] = 0u;
            s_idx[i] = INT_MAX;
        }
        __syncthreads();

        block_bitonic_sort_desc_u32_i32(s_keys, s_idx, p2);

        if (ratio == 4 && ((reinterpret_cast<uintptr_t>(token_indices) & 15u) == 0u)) {
            int4* tok4 = reinterpret_cast<int4*>(token_indices);
            for (int j = threadIdx.x; j < top_groups; j += blockDim.x) {
                const int32_t g = s_idx[j];
                if (selected) selected[j] = g;
                const int32_t base = g << 2;
                tok4[j] = make_int4(base, base + 1, base + 2, base + 3);
            }
        } else {
            for (int j = threadIdx.x; j < top_groups; j += blockDim.x) {
                if (selected) selected[j] = s_idx[j];
            }
            const int total_sel_tokens = top_groups * ratio;
            for (int idx = threadIdx.x; idx < total_sel_tokens; idx += blockDim.x) {
                const int j = idx / ratio;
                const int r = idx % ratio;
                token_indices[idx] = s_idx[j] * ratio + r;
            }
        }
    }

    const int tail_start = groups * ratio;
    for (int p = tail_start + threadIdx.x; p < causal_len; p += blockDim.x) {
        token_indices[top_groups * ratio + p - tail_start] = p;
    }
}

template <bool Use12BitPass0 = true>
__device__ __forceinline__ void block_select_top_groups_smem(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected,
    int32_t* __restrict__ token_indices,
    int groups,
    int ratio,
    int causal_len,
    int top_groups
) {
    if constexpr (Use12BitPass0) {
        block_select_top_groups_smem_12bit(scores, selected, token_indices, groups, ratio, causal_len, top_groups);
    } else {
        block_select_top_groups_smem_legacy(scores, selected, token_indices, groups, ratio, causal_len, top_groups);
    }
}

__device__ __forceinline__ void block_select_top_groups_smem_streaming(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected,
    int32_t* __restrict__ token_indices,
    int groups,
    int ratio,
    int causal_len,
    int top_groups
) {
    // Single-pass exact top-k: keeps a 2048-entry candidate buffer in SMEM,
    // compacts it to top_groups via in-SMEM radix select whenever it fills,
    // and streams the remaining scores once from DRAM using a strict
    // (key > kth-largest) threshold filter. Ties are safe because streamed
    // group indices are strictly increasing, so equal keys cannot displace
    // earlier equal-key selections.
    __shared__ uint32_t s_keys[512];
    __shared__ int32_t s_idx[512];
    __shared__ uint32_t s_buf_ord[2048];
    __shared__ int32_t s_buf_cidx[2048];
    __shared__ uint32_t s_hist256[256];
    __shared__ int32_t s_warp_sums[8];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_count_gt;
    __shared__ int32_t s_count_eq;
    __shared__ uint32_t s_gt_pos;
    __shared__ uint32_t s_eq_pos;
    __shared__ uint32_t s_buf_count;
    __shared__ uint32_t s_threshold;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    constexpr int32_t kBufCap = 2048;

    auto warp_emit_smem = [&](bool take, uint32_t key, int32_t idx_val,
                              uint32_t* counter, uint32_t base_offset, uint32_t max_cap,
                              uint32_t* dst_k, int32_t* dst_i) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, take);
        if (mask == 0u) return;
        const int leader = __ffs(static_cast<int>(mask)) - 1;
        uint32_t base = 0u;
        if (lane == leader) {
            base = atomicAdd(counter, static_cast<uint32_t>(__popc(mask)));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (take) {
            const uint32_t lane_mask = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
            const uint32_t slot = base_offset + base + static_cast<uint32_t>(__popc(mask & lane_mask));
            if (slot < max_cap) {
                dst_k[slot] = key;
                dst_i[slot] = idx_val;
            }
        }
    };

    auto compact_buffer = [&](int32_t work_n, int32_t work_k) {
        smem_radix_select_u32_bits<0>(
            s_buf_ord, work_n, work_k, 0u, s_hist256, s_warp_sums,
            s_prefix, s_remaining, s_count_gt, s_count_eq);
        __syncthreads();
        const int32_t sub_gt = s_count_gt;
        const int32_t sub_eq = s_count_eq;
        const uint32_t threshold_key = s_prefix;
        const int32_t need_eq = work_k - sub_gt;
        if (tid == 0) {
            s_gt_pos = 0u;
            s_eq_pos = 0u;
        }
        __syncthreads();
        if (sub_eq <= need_eq) {
            for (int32_t base = 0; base < work_n; base += 256) {
                const int32_t i = base + tid;
                const bool ok = (i < work_n);
                const uint32_t key = ok ? s_buf_ord[i] : 0u;
                const bool take = ok && (key >= threshold_key);
                warp_emit_smem(take, key, take ? s_buf_cidx[i] : 0,
                               &s_gt_pos, 0u, static_cast<uint32_t>(work_k), s_keys, s_idx);
            }
            __syncthreads();
        } else {
            for (int32_t base = 0; base < work_n; base += 256) {
                const int32_t i = base + tid;
                const bool ok = (i < work_n);
                const uint32_t key = ok ? s_buf_ord[i] : 0u;
                const bool is_gt = ok && (key > threshold_key);
                warp_emit_smem(is_gt, key, is_gt ? s_buf_cidx[i] : 0,
                               &s_gt_pos, 0u, static_cast<uint32_t>(sub_gt), s_keys, s_idx);
                if (ok) {
                    s_buf_ord[i] = (key == threshold_key)
                        ? ~static_cast<uint32_t>(s_buf_cidx[i])
                        : 0u;
                }
            }
            __syncthreads();
            smem_radix_select_u32_bits<0>(
                s_buf_ord, work_n, need_eq, 0u, s_hist256, s_warp_sums,
                s_prefix, s_remaining, s_count_gt, s_count_eq);
            const uint32_t idx_thresh_ord = s_prefix;
            if (tid == 0) s_eq_pos = 0u;
            __syncthreads();
            for (int32_t base = 0; base < work_n; base += 256) {
                const int32_t i = base + tid;
                const bool take = (i < work_n) && (s_buf_ord[i] >= idx_thresh_ord);
                warp_emit_smem(take, threshold_key, take ? s_buf_cidx[i] : 0,
                               &s_eq_pos, static_cast<uint32_t>(sub_gt), static_cast<uint32_t>(work_k),
                               s_keys, s_idx);
            }
            __syncthreads();
        }
        if (tid == 0) s_threshold = 0xFFFFFFFFu;
        __syncthreads();
        for (int32_t i = tid; i < work_k; i += 256) {
            atomicMin(&s_threshold, s_keys[i]);
        }
        __syncthreads();
        for (int32_t i = tid; i < work_k; i += 256) {
            s_buf_ord[i] = s_keys[i];
            s_buf_cidx[i] = s_idx[i];
        }
        if (tid == 0) s_buf_count = static_cast<uint32_t>(work_k);
        __syncthreads();
    };

    if (top_groups > 0) {
        if (groups <= kBufCap) {
            for (int32_t g = tid; g < groups; g += 256) {
                s_buf_ord[g] = float_to_ordered_u32(__ldg(scores + g));
                s_buf_cidx[g] = g;
            }
            __syncthreads();
            compact_buffer(groups, top_groups);
        } else {
            for (int32_t g = tid; g < kBufCap; g += 256) {
                s_buf_ord[g] = float_to_ordered_u32(__ldg(scores + g));
                s_buf_cidx[g] = g;
            }
            __syncthreads();
            compact_buffer(kBufCap, top_groups);

            auto push = [&](bool valid, float val, int32_t g) {
                if (!valid) return;
                const uint32_t key = float_to_ordered_u32(val);
                if (key > s_threshold) {
                    const uint32_t slot = atomicAdd(&s_buf_count, 1u);
                    if (slot < static_cast<uint32_t>(kBufCap)) {
                        s_buf_ord[slot] = key;
                        s_buf_cidx[slot] = g;
                    }
                }
            };

            const float* tail_ptr = scores + kBufCap;
            const uintptr_t paddr = reinterpret_cast<uintptr_t>(tail_ptr);
            if ((paddr & 3u) == 0u && groups > kBufCap + 8) {
                const int32_t lead = static_cast<int32_t>((4u - ((paddr >> 2) & 3u)) & 3u);
                if (tid < lead) {
                    push(true, __ldg(tail_ptr + tid), kBufCap + tid);
                }
                const int32_t n4 = (groups - kBufCap - lead) >> 2;
                const float4* sc4 = reinterpret_cast<const float4*>(tail_ptr + lead);
                for (int32_t base4 = 0; base4 < n4; base4 += 256) {
                    __syncthreads();
                    if (s_buf_count > 1024u) {
                        compact_buffer(static_cast<int32_t>(s_buf_count), top_groups);
                    }
                    const int32_t i4 = base4 + tid;
                    const bool ok = (i4 < n4);
                    const float4 v = ok ? __ldg(sc4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (ok) {
                        const int32_t g0 = kBufCap + lead + (i4 << 2);
                        push(true, v.x, g0);
                        push(true, v.y, g0 + 1);
                        push(true, v.z, g0 + 2);
                        push(true, v.w, g0 + 3);
                    }
                }
                __syncthreads();
                if (s_buf_count > 1024u) {
                    compact_buffer(static_cast<int32_t>(s_buf_count), top_groups);
                }
                const int32_t tail_base = kBufCap + lead + (n4 << 2);
                const int32_t g = tail_base + tid;
                if (g < groups) {
                    push(true, __ldg(scores + g), g);
                }
            } else {
                for (int32_t base = kBufCap; base < groups; base += 256) {
                    __syncthreads();
                    if (s_buf_count > 1024u) {
                        compact_buffer(static_cast<int32_t>(s_buf_count), top_groups);
                    }
                    const int32_t g = base + tid;
                    if (g < groups) {
                        push(true, __ldg(scores + g), g);
                    }
                }
            }
            __syncthreads();
            if (s_buf_count > static_cast<uint32_t>(top_groups)) {
                compact_buffer(static_cast<int32_t>(s_buf_count), top_groups);
            }
        }

        int p2 = 1;
        while (p2 < top_groups) p2 <<= 1;
        for (int i = top_groups + tid; i < p2; i += 256) {
            s_keys[i] = 0u;
            s_idx[i] = INT_MAX;
        }
        __syncthreads();

        block_bitonic_sort_desc_u32_i32(s_keys, s_idx, p2);

        if (ratio == 4 && ((reinterpret_cast<uintptr_t>(token_indices) & 15u) == 0u)) {
            int4* tok4 = reinterpret_cast<int4*>(token_indices);
            for (int j = tid; j < top_groups; j += 256) {
                const int32_t g = s_idx[j];
                if (selected) selected[j] = g;
                const int32_t base = g << 2;
                tok4[j] = make_int4(base, base + 1, base + 2, base + 3);
            }
        } else {
            for (int j = tid; j < top_groups; j += 256) {
                if (selected) selected[j] = s_idx[j];
            }
            const int total_sel_tokens = top_groups * ratio;
            for (int idx = tid; idx < total_sel_tokens; idx += 256) {
                const int j = idx / ratio;
                const int r = idx % ratio;
                token_indices[idx] = s_idx[j] * ratio + r;
            }
        }
    }

    const int tail_start = groups * ratio;
    for (int p = tail_start + tid; p < causal_len; p += 256) {
        token_indices[top_groups * ratio + p - tail_start] = p;
    }
}
template <bool Use12BitPass0 = true>
__global__ void indexer_select_kernel(
    const float* scores, int32_t* selected, int32_t* token_indices,
    int groups, int ratio, int causal_len, int top_groups) {
    block_select_top_groups_smem<Use12BitPass0>(scores, selected, token_indices, groups, ratio, causal_len, top_groups);
}

// Batched QSA indexer with dense short-context bypass (context_len <= dense_bypass_len):
// grid.x = sequences (for select) or (groups_per_seq, sequences) for scoring.
template <bool IsInt8Idx = false>
__global__ void indexer_score_batched_kernel(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ k_comp,
    const int32_t* __restrict__ k_comp_seq_offsets,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ scores_scratch,
    int32_t max_groups_per_seq,
    int32_t idx_heads,
    int32_t idx_head_dim,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len
) {
    __shared__ float scratch[8];
    const int32_t seq = static_cast<int32_t>(blockIdx.y);
    const int32_t g = static_cast<int32_t>(blockIdx.x);
    const int32_t ctx_len = context_lens[seq];
    const int32_t groups = ctx_len / compress_ratio;
    if (ctx_len <= dense_bypass_len || groups <= top_groups || g >= groups) return;

    const uint16_t* q = q_idx + static_cast<int64_t>(seq) * idx_heads * idx_head_dim;
    const int32_t k_base = k_comp_seq_offsets ? k_comp_seq_offsets[seq] : (seq * max_groups_per_seq);
    const uint16_t* k_row = k_comp + static_cast<int64_t>(k_base + g) * idx_head_dim;
    const uint8_t* k_row8 = reinterpret_cast<const uint8_t*>(k_comp) + static_cast<int64_t>(k_base + g) * idx_k_row_bytes_int8(idx_head_dim);
    const float k_scale = __ldg(reinterpret_cast<const float*>(k_row8 + idx_head_dim));

    float dot = 0.0f;
    for (int32_t h = 0; h < idx_heads; ++h) {
        const uint16_t* q_row = q + static_cast<int64_t>(h) * idx_head_dim;
        float part = 0.0f;
        for (int32_t j = threadIdx.x; j < idx_head_dim; j += blockDim.x) {
            part = fmaf(qwen::bf16_to_f32(__ldg(q_row + j)),
                        load_idx_k_elem<IsInt8Idx>(k_row, k_row8, k_scale, j), part);
        }
        part = qwen::block_sum(part, scratch);
        dot += fmaxf(part, 0.0f);
    }
    if (threadIdx.x == 0) {
        scores_scratch[static_cast<int64_t>(seq) * max_groups_per_seq + g] =
            dot * rsqrtf(static_cast<float>(idx_head_dim));
    }
}

template <bool IsInt8Idx = false>
__global__ void indexer_score_paged_kernel(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ k_comp,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t idx_rows_per_block,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ scores_scratch,
    int32_t num_queries,
    int32_t score_stride,
    int32_t idx_heads,
    int32_t idx_head_dim,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len
) {
    __shared__ float scratch[8];
    const int32_t g = static_cast<int32_t>(blockIdx.x);
    for (int32_t q = static_cast<int32_t>(blockIdx.y); q < num_queries; q += static_cast<int32_t>(gridDim.y)) {
        const int32_t ctx_len = context_lens[q];
        const int32_t groups = ctx_len / compress_ratio;
        if (ctx_len <= dense_bypass_len || groups <= top_groups || g >= groups) continue;

        const int32_t req = req_indices ? req_indices[q] : q;
        const int32_t logical_blk = g / idx_rows_per_block;
        if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) continue;
        const int32_t phys_blk = block_tables[static_cast<int64_t>(req) * max_blocks_per_seq + logical_blk];
        if (phys_blk < 0) continue;
        const int32_t in_blk_g = g - logical_blk * idx_rows_per_block;
        const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;

        const uint16_t* q_base = q_idx + static_cast<int64_t>(q) * idx_heads * idx_head_dim;
        const uint16_t* k_row = k_comp + phys_g * idx_head_dim;
        const uint8_t* k_row8 = reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(idx_head_dim);
        const float k_scale = __ldg(reinterpret_cast<const float*>(k_row8 + idx_head_dim));

        float dot = 0.0f;
        for (int32_t h = 0; h < idx_heads; ++h) {
            const uint16_t* q_row = q_base + static_cast<int64_t>(h) * idx_head_dim;
            float part = 0.0f;
            for (int32_t j = threadIdx.x; j < idx_head_dim; j += blockDim.x) {
                part = fmaf(qwen::bf16_to_f32(__ldg(q_row + j)),
                            load_idx_k_elem<IsInt8Idx>(k_row, k_row8, k_scale, j), part);
            }
            part = qwen::block_sum(part, scratch);
            dot += fmaxf(part, 0.0f);
        }
        if (threadIdx.x == 0) {
            scores_scratch[static_cast<int64_t>(q) * score_stride + g] =
                dot * rsqrtf(static_cast<float>(idx_head_dim));
        }
    }
}

// Persistent grid-stride paged indexer score kernel for decode (idx_head_dim <= 256).
// - FAST_4H_128D = true: Qwen4 fast path (idx_heads == 4, idx_head_dim == 128, 16B-aligned).
//   8 half-warps/CTA -> 8 groups/tile, 0 SMEM, 0 __syncthreads(), q_idx loaded ONCE into registers,
//   128-bit streaming uint4 loads on k_comp, power-of-2 block-table bit-shift, capped grid-stride loop.
// - FAST_4H_128D = false: General fallback (1..32 heads, 1..256 dim).
//   4 warps/CTA -> 4 groups/tile, q_idx cached ONCE per query in SMEM, grid-stride loop over groups.
template <bool FAST_4H_128D, bool IsInt8Idx = false>
__global__ void __launch_bounds__(128) indexer_score_paged_warp_kernel(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ k_comp,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t idx_rows_per_block,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ scores_scratch,
    int32_t num_queries,
    int32_t score_stride,
    int32_t idx_heads,
    int32_t idx_head_dim,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len
) {
    qsa_ptx::pdl_wait();
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const bool pow2_rpb = (idx_rows_per_block > 0) &&
                          ((idx_rows_per_block & (idx_rows_per_block - 1)) == 0);
    const int32_t rpb_shift = pow2_rpb ? (__ffs(idx_rows_per_block) - 1) : 0;
    const int32_t rpb_mask = idx_rows_per_block - 1;

    if constexpr (FAST_4H_128D) {
        const int32_t half_warp = tid >> 4;
        const int32_t h_lane = tid & 15;
        const uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
        const float inv_sqrt_d = rsqrtf(128.0f);
        const int32_t first_tile_g0 = static_cast<int32_t>(blockIdx.x) * 8;
        const int32_t step_g = static_cast<int32_t>(gridDim.x) * 8;

        for (int32_t q = static_cast<int32_t>(blockIdx.y); q < num_queries; q += static_cast<int32_t>(gridDim.y)) {
            const int32_t ctx_len = context_lens[q];
            const int32_t groups = ctx_len / compress_ratio;
            if (ctx_len <= dense_bypass_len || groups <= top_groups || first_tile_g0 >= groups) {
                continue;
            }

            const uint16_t* q_base = q_idx + static_cast<int64_t>(q) * (4 * 128);
            float qf[4][8];
            #pragma unroll
            for (int32_t h = 0; h < 4; ++h) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_base + h * 128) + h_lane);
                qf[h][0] = qwen::bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu));
                qf[h][1] = qwen::bf16_to_f32(static_cast<uint16_t>(qv.x >> 16));
                qf[h][2] = qwen::bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu));
                qf[h][3] = qwen::bf16_to_f32(static_cast<uint16_t>(qv.y >> 16));
                qf[h][4] = qwen::bf16_to_f32(static_cast<uint16_t>(qv.z & 0xFFFFu));
                qf[h][5] = qwen::bf16_to_f32(static_cast<uint16_t>(qv.z >> 16));
                qf[h][6] = qwen::bf16_to_f32(static_cast<uint16_t>(qv.w & 0xFFFFu));
                qf[h][7] = qwen::bf16_to_f32(static_cast<uint16_t>(qv.w >> 16));
            }

            const int32_t req = req_indices ? req_indices[q] : q;
            const int32_t* bt_row = block_tables + static_cast<int64_t>(req) * max_blocks_per_seq;
            float* score_row = scores_scratch + static_cast<int64_t>(q) * score_stride;

            for (int32_t tile_g0 = first_tile_g0; tile_g0 < groups; tile_g0 += step_g) {
                const int32_t g = tile_g0 + half_warp;
                if (g >= groups) continue;
                const int32_t logical_blk = pow2_rpb ? (g >> rpb_shift) : (g / idx_rows_per_block);
                if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) continue;
                const int32_t phys_blk = __ldg(bt_row + logical_blk);
                if (phys_blk < 0) continue;
                const int32_t in_blk_g = pow2_rpb ? (g & rpb_mask) : (g - logical_blk * idx_rows_per_block);
                const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                float k0, k1, k2, k3, k4, k5, k6, k7;
                float out_scale = inv_sqrt_d;
                if constexpr (IsInt8Idx) {
                    const uint8_t* row8 = reinterpret_cast<const uint8_t*>(k_comp) +
                        phys_g * idx_k_row_bytes_int8(128);
                    const float ks = __ldg(reinterpret_cast<const float*>(row8 + 128));
                    out_scale = ks * inv_sqrt_d;
                    const uint2 kv8 = __ldg(reinterpret_cast<const uint2*>(row8) + h_lane);
                    int8x4_to_f32x4_exact(kv8.x, k0, k1, k2, k3);
                    int8x4_to_f32x4_exact(kv8.y, k4, k5, k6, k7);
                } else {
                    const uint4 kv = qsa_ptx::ld_global_cs_u4(
                        reinterpret_cast<const uint4*>(k_comp + phys_g * 128) + h_lane);
                    k0 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.x & 0xFFFFu));
                    k1 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.x >> 16));
                    k2 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.y & 0xFFFFu));
                    k3 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.y >> 16));
                    k4 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.z & 0xFFFFu));
                    k5 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.z >> 16));
                    k6 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.w & 0xFFFFu));
                    k7 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.w >> 16));
                }

                float dot = 0.0f;
                #pragma unroll
                for (int32_t h = 0; h < 4; ++h) {
                    float part = fmaf(qf[h][0], k0, 0.0f);
                    part = fmaf(qf[h][1], k1, part);
                    part = fmaf(qf[h][2], k2, part);
                    part = fmaf(qf[h][3], k3, part);
                    part = fmaf(qf[h][4], k4, part);
                    part = fmaf(qf[h][5], k5, part);
                    part = fmaf(qf[h][6], k6, part);
                    part = fmaf(qf[h][7], k7, part);
                    part = qsa_ptx::half_warp_sum(part, hmask);
                    dot += fmaxf(part, 0.0f);
                }
                if (h_lane == 0) {
                    score_row[g] = dot * out_scale;
                }
            }
        }
    } else {
        __shared__ alignas(16) uint16_t sQ[kMaxIndexerHeads * 256];
        const int32_t warp = tid >> 5;
        const int32_t lane = tid & 31;
        const float inv_sqrt_d = rsqrtf(static_cast<float>(idx_head_dim));
        const int32_t first_tile_g0 = static_cast<int32_t>(blockIdx.x) * 4;
        const int32_t step_g = static_cast<int32_t>(gridDim.x) * 4;
        const int32_t q_elems = idx_heads * idx_head_dim;

        for (int32_t q = static_cast<int32_t>(blockIdx.y); q < num_queries; q += static_cast<int32_t>(gridDim.y)) {
            const int32_t ctx_len = context_lens[q];
            const int32_t groups = ctx_len / compress_ratio;
            if (ctx_len <= dense_bypass_len || groups <= top_groups || first_tile_g0 >= groups) {
                continue;
            }

            const uint16_t* q_base = q_idx + static_cast<int64_t>(q) * q_elems;
            if (((q_elems & 7) == 0) && ((reinterpret_cast<uintptr_t>(q_base) & 15u) == 0u)) {
                const int32_t q8 = q_elems >> 3;
                const uint4* qv_src = reinterpret_cast<const uint4*>(q_base);
                uint4* qv_dst = reinterpret_cast<uint4*>(sQ);
                for (int32_t i = tid; i < q8; i += 128) {
                    qv_dst[i] = __ldg(qv_src + i);
                }
            } else {
                for (int32_t i = tid; i < q_elems; i += 128) {
                    sQ[i] = __ldg(q_base + i);
                }
            }
            __syncthreads();

            const int32_t req = req_indices ? req_indices[q] : q;
            const int32_t* bt_row = block_tables + static_cast<int64_t>(req) * max_blocks_per_seq;
            float* score_row = scores_scratch + static_cast<int64_t>(q) * score_stride;

            for (int32_t tile_g0 = first_tile_g0; tile_g0 < groups; tile_g0 += step_g) {
                const int32_t g = tile_g0 + warp;
                if (g >= groups) continue;
                const int32_t logical_blk = pow2_rpb ? (g >> rpb_shift) : (g / idx_rows_per_block);
                if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) continue;
                const int32_t phys_blk = __ldg(bt_row + logical_blk);
                if (phys_blk < 0) continue;
                const int32_t in_blk_g = pow2_rpb ? (g & rpb_mask) : (g - logical_blk * idx_rows_per_block);
                const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                const uint16_t* k_row = k_comp + phys_g * idx_head_dim;
                const uint8_t* k_row8 = reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(idx_head_dim);
                const float k_scale = __ldg(reinterpret_cast<const float*>(k_row8 + idx_head_dim));

                float dot = 0.0f;
                if (idx_head_dim == 128 && ((reinterpret_cast<uintptr_t>(k_row) & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(k_row8) & 7u) == 0u)) {
                    float k0, k1, k2, k3;
                    if constexpr (IsInt8Idx) {
                        const uint32_t kv4 = __ldg(reinterpret_cast<const uint32_t*>(k_row8) + lane);
                        int8x4_to_f32x4_exact(kv4, k0, k1, k2, k3);
                        k0 *= k_scale;
                        k1 *= k_scale;
                        k2 *= k_scale;
                        k3 *= k_scale;
                    } else {
                        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_row) + lane);
                        k0 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.x & 0xFFFFu));
                        k1 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.x >> 16));
                        k2 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.y & 0xFFFFu));
                        k3 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.y >> 16));
                    }
                    for (int32_t h = 0; h < idx_heads; ++h) {
                        const uint2 qv = reinterpret_cast<const uint2*>(sQ + h * 128)[lane];
                        float part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu)), k0, 0.0f);
                        part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.x >> 16)), k1, part);
                        part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu)), k2, part);
                        part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.y >> 16)), k3, part);
                        part = qsa_ptx::warp_sum(part);
                        dot += fmaxf(part, 0.0f);
                    }
                } else {
                    float k_r[8];
                    int32_t ri = 0;
                    for (int32_t j = lane; j < idx_head_dim; j += 32, ++ri) {
                        k_r[ri] = load_idx_k_elem<IsInt8Idx>(k_row, k_row8, k_scale, j);
                    }
                    for (int32_t h = 0; h < idx_heads; ++h) {
                        const uint16_t* q_row = sQ + h * idx_head_dim;
                        float part = 0.0f;
                        ri = 0;
                        for (int32_t j = lane; j < idx_head_dim; j += 32, ++ri) {
                            part = fmaf(qwen::bf16_to_f32(q_row[j]), k_r[ri], part);
                        }
                        part = qsa_ptx::warp_sum(part);
                        dot += fmaxf(part, 0.0f);
                    }
                }
                if (lane == 0) {
                    score_row[g] = dot * inv_sqrt_d;
                }
            }
            __syncthreads();
        }
    }
    qsa_ptx::pdl_trigger();
}

// Grouped-3 QSA Paged Indexer Scoring Kernel for MTP-2 Verify (idx_heads == 4, idx_head_dim == 128).
// Shares each compressed K row (and block-table lookup + int8 unpack) across up to 3 consecutive
// queries belonging to the same request (3x less idx_k_cache traffic at 425K W4 & 8K W-prefix!).
// Falls back cleanly per-query when a triplet spans mixed requests.
template <bool IsInt8Idx = false>
__global__ void __launch_bounds__(128) indexer_score_paged_warp_grouped3_kernel(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ k_comp,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t idx_rows_per_block,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ scores_scratch,
    int32_t num_queries,
    int32_t score_stride,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len
) {
    qsa_ptx::pdl_wait();
    // 3 * 4 * 128 BF16 = 3 KiB SMEM; uint4 loads at h_lane * 16B have 0 bank conflicts.
    __shared__ alignas(16) uint16_t s_q[3][4][128];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t half_warp = tid >> 4;
    const int32_t h_lane = tid & 15;
    const uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const float inv_sqrt_d = rsqrtf(128.0f);
    const bool pow2_rpb = (idx_rows_per_block > 0) &&
                          ((idx_rows_per_block & (idx_rows_per_block - 1)) == 0);
    const int32_t rpb_shift = pow2_rpb ? (__ffs(idx_rows_per_block) - 1) : 0;
    const int32_t rpb_mask = idx_rows_per_block - 1;
    const int32_t first_tile_g0 = static_cast<int32_t>(blockIdx.x) * 8;
    const int32_t step_g = static_cast<int32_t>(gridDim.x) * 8;
    const int32_t num_trips = (num_queries + 2) / 3;

    auto score_q_from_smem = [&](int32_t qi, float k0, float k1, float k2, float k3,
                                 float k4, float k5, float k6, float k7) -> float {
        float dot = 0.0f;
        #pragma unroll
        for (int32_t h = 0; h < 4; ++h) {
            const uint4 qv = reinterpret_cast<const uint4*>(&s_q[qi][h][0])[h_lane];
            float part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu)), k0, 0.0f);
            part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.x >> 16)), k1, part);
            part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu)), k2, part);
            part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.y >> 16)), k3, part);
            part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.z & 0xFFFFu)), k4, part);
            part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.z >> 16)), k5, part);
            part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.w & 0xFFFFu)), k6, part);
            part = fmaf(qwen::bf16_to_f32(static_cast<uint16_t>(qv.w >> 16)), k7, part);
            part = qsa_ptx::half_warp_sum(part, hmask);
            dot += fmaxf(part, 0.0f);
        }
        return dot;
    };

    auto load_k_row = [&](int64_t phys_g, float& k0, float& k1, float& k2, float& k3,
                          float& k4, float& k5, float& k6, float& k7, float& out_scale) {
        if constexpr (IsInt8Idx) {
            const uint8_t* row8 = reinterpret_cast<const uint8_t*>(k_comp) +
                phys_g * idx_k_row_bytes_int8(128);
            const float ks = __ldg(reinterpret_cast<const float*>(row8 + 128));
            out_scale = ks * inv_sqrt_d;
            const uint2 kv8 = __ldg(reinterpret_cast<const uint2*>(row8) + h_lane);
            int8x4_to_f32x4_exact(kv8.x, k0, k1, k2, k3);
            int8x4_to_f32x4_exact(kv8.y, k4, k5, k6, k7);
        } else {
            out_scale = inv_sqrt_d;
            const uint4 kv = qsa_ptx::ld_global_cs_u4(
                reinterpret_cast<const uint4*>(k_comp + phys_g * 128) + h_lane);
            k0 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.x & 0xFFFFu));
            k1 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.x >> 16));
            k2 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.y & 0xFFFFu));
            k3 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.y >> 16));
            k4 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.z & 0xFFFFu));
            k5 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.z >> 16));
            k6 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.w & 0xFFFFu));
            k7 = qwen::bf16_to_f32(static_cast<uint16_t>(kv.w >> 16));
        }
    };

    for (int32_t trip = static_cast<int32_t>(blockIdx.y); trip < num_trips; trip += static_cast<int32_t>(gridDim.y)) {
        const int32_t q0 = trip * 3;
        const int32_t n_q = min(3, num_queries - q0);

        bool q_active[3] = {false, false, false};
        int32_t q_groups[3] = {0, 0, 0};
        int32_t q_req[3] = {-1, -1, -1};
        int32_t shared_req = -1;
        bool all_same_req = true;
        int32_t max_groups = 0;

        #pragma unroll
        for (int qi = 0; qi < 3; ++qi) {
            if (qi < n_q) {
                const int32_t q = q0 + qi;
                const int32_t ctx_len = context_lens[q];
                const int32_t groups = ctx_len / compress_ratio;
                if (ctx_len > dense_bypass_len && groups > top_groups) {
                    q_active[qi] = true;
                    q_groups[qi] = groups;
                    const int32_t r = req_indices ? req_indices[q] : q;
                    q_req[qi] = r;
                    if (shared_req < 0) shared_req = r;
                    else if (shared_req != r) all_same_req = false;
                    if (groups > max_groups) max_groups = groups;
                }
            }
        }
        if (max_groups <= first_tile_g0) continue;

        if (all_same_req && shared_req >= 0) {
            #pragma unroll
            for (int qi = 0; qi < 3; ++qi) {
                if (q_active[qi] && tid < 64) {
                    const uint4* q_src = reinterpret_cast<const uint4*>(
                        q_idx + static_cast<int64_t>(q0 + qi) * (4 * 128));
                    uint4* q_dst = reinterpret_cast<uint4*>(&s_q[qi][0][0]);
                    q_dst[tid] = __ldg(q_src + tid);
                }
            }
            __syncthreads();

            const int32_t* bt_row = block_tables + static_cast<int64_t>(shared_req) * max_blocks_per_seq;
            for (int32_t tile_g0 = first_tile_g0; tile_g0 < max_groups; tile_g0 += step_g) {
                const int32_t g = tile_g0 + half_warp;
                if (g >= max_groups) continue;
                const int32_t logical_blk = pow2_rpb ? (g >> rpb_shift) : (g / idx_rows_per_block);
                if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) continue;
                const int32_t phys_blk = __ldg(bt_row + logical_blk);
                if (phys_blk < 0) continue;
                const int32_t in_blk_g = pow2_rpb ? (g & rpb_mask) : (g - logical_blk * idx_rows_per_block);
                const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;

                float k0, k1, k2, k3, k4, k5, k6, k7, out_scale;
                load_k_row(phys_g, k0, k1, k2, k3, k4, k5, k6, k7, out_scale);

                #pragma unroll
                for (int qi = 0; qi < 3; ++qi) {
                    if (q_active[qi] && g < q_groups[qi]) {
                        const float dot = score_q_from_smem(qi, k0, k1, k2, k3, k4, k5, k6, k7);
                        if (h_lane == 0) {
                            scores_scratch[static_cast<int64_t>(q0 + qi) * score_stride + g] = dot * out_scale;
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            for (int qi = 0; qi < 3; ++qi) {
                if (!q_active[qi] || first_tile_g0 >= q_groups[qi]) continue;
                if (tid < 64) {
                    const uint4* q_src = reinterpret_cast<const uint4*>(
                        q_idx + static_cast<int64_t>(q0 + qi) * (4 * 128));
                    uint4* q_dst = reinterpret_cast<uint4*>(&s_q[0][0][0]);
                    q_dst[tid] = __ldg(q_src + tid);
                }
                __syncthreads();

                const int32_t* bt_row = block_tables + static_cast<int64_t>(q_req[qi]) * max_blocks_per_seq;
                float* score_row = scores_scratch + static_cast<int64_t>(q0 + qi) * score_stride;
                const int32_t groups = q_groups[qi];
                for (int32_t tile_g0 = first_tile_g0; tile_g0 < groups; tile_g0 += step_g) {
                    const int32_t g = tile_g0 + half_warp;
                    if (g >= groups) continue;
                    const int32_t logical_blk = pow2_rpb ? (g >> rpb_shift) : (g / idx_rows_per_block);
                    if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) continue;
                    const int32_t phys_blk = __ldg(bt_row + logical_blk);
                    if (phys_blk < 0) continue;
                    const int32_t in_blk_g = pow2_rpb ? (g & rpb_mask) : (g - logical_blk * idx_rows_per_block);
                    const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;

                    float k0, k1, k2, k3, k4, k5, k6, k7, out_scale;
                    load_k_row(phys_g, k0, k1, k2, k3, k4, k5, k6, k7, out_scale);
                    const float dot = score_q_from_smem(0, k0, k1, k2, k3, k4, k5, k6, k7);
                    if (h_lane == 0) {
                        score_row[g] = dot * out_scale;
                    }
                }
                __syncthreads();
            }
        }
    }
    qsa_ptx::pdl_trigger();
}

template <int32_t D_PAD, bool IsInt8Idx = false>
__global__ void __launch_bounds__(128) indexer_score_paged_tiled_kernel(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ k_comp,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t idx_rows_per_block,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ scores_scratch,
    int32_t num_queries,
    int32_t score_stride,
    int32_t idx_heads,
    int32_t idx_head_dim,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len
) {
    static_assert(D_PAD == 64 || D_PAD == 128 || D_PAD == 192 || D_PAD == 256,
                  "D_PAD must be a multiple of 64 up to 256");
    constexpr int32_t kBN = (D_PAD <= 128) ? 128 : 64;
    __shared__ uint16_t sQ[32 * D_PAD];
    // sK is extern dynamic shared memory: as static storage it exceeds the
    // 48 KiB static limit at D_PAD=256 (sQ 16 KiB + sK 32 KiB + scalars) on
    // sm89 (L4), where ptxas rejects the kernel. The launcher opts in via
    // cudaFuncAttributeMaxDynamicSharedMemorySize (total static+dynamic).
    extern __shared__ __align__(16) uint16_t sK_raw[];
    uint16_t* const sK = sK_raw;
    __shared__ int32_t s_ctx[32];
    __shared__ int32_t s_req[32];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;
    const int32_t g0 = static_cast<int32_t>(blockIdx.x) * kBN;
    const int32_t q0 = static_cast<int32_t>(blockIdx.y) * 32;

    if (tid < 32) {
        const int32_t q = q0 + tid;
        if (q < num_queries) {
            s_ctx[tid] = context_lens[q];
            s_req[tid] = req_indices ? req_indices[q] : q;
        } else {
            s_ctx[tid] = 0;
            s_req[tid] = -1;
        }
    }
    __syncthreads();

    bool any_active = false;
    bool same_req = true;
    int32_t first_req = -1;
    int32_t max_groups = 0;
    #pragma unroll
    for (int32_t r = 0; r < 32; ++r) {
        const int32_t ctx = s_ctx[r];
        const int32_t groups = ctx / compress_ratio;
        if (ctx > dense_bypass_len && groups > top_groups && g0 < groups) {
            any_active = true;
            if (first_req < 0) {
                first_req = s_req[r];
            } else if (s_req[r] != first_req) {
                same_req = false;
            }
            if (groups > max_groups) {
                max_groups = groups;
            }
        }
    }
    if (!any_active) {
        return;
    }

    const float inv_sqrt_d = rsqrtf(static_cast<float>(idx_head_dim));
    if (!same_req) {
        // Mixed-request boundary tile: compute valid (q, g) pairs cleanly in scalar fallback.
        for (int32_t idx = tid; idx < 32 * kBN; idx += 128) {
            const int32_t r = idx / kBN;
            const int32_t c = idx % kBN;
            const int32_t q = q0 + r;
            const int32_t g = g0 + c;
            if (q >= num_queries) continue;
            const int32_t ctx = s_ctx[r];
            const int32_t groups = ctx / compress_ratio;
            if (ctx <= dense_bypass_len || groups <= top_groups || g >= groups) continue;
            const int32_t req = s_req[r];
            const int32_t logical_blk = g / idx_rows_per_block;
            if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) continue;
            const int32_t phys_blk = block_tables[static_cast<int64_t>(req) * max_blocks_per_seq + logical_blk];
            if (phys_blk < 0) continue;
            const int32_t in_blk_g = g - logical_blk * idx_rows_per_block;
            const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
            const uint16_t* q_base = q_idx + static_cast<int64_t>(q) * idx_heads * idx_head_dim;
            const uint16_t* k_row = k_comp + phys_g * idx_head_dim;
            const uint8_t* k_row8 = reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(idx_head_dim);
            const float k_scale = __ldg(reinterpret_cast<const float*>(k_row8 + idx_head_dim));
            float dot = 0.0f;
            for (int32_t h = 0; h < idx_heads; ++h) {
                const uint16_t* q_row = q_base + static_cast<int64_t>(h) * idx_head_dim;
                float part = 0.0f;
                for (int32_t d = 0; d < idx_head_dim; ++d) {
                    part = fmaf(qwen::bf16_to_f32(__ldg(q_row + d)),
                                load_idx_k_elem<IsInt8Idx>(k_row, k_row8, k_scale, d), part);
                }
                dot += fmaxf(part, 0.0f);
            }
            scores_scratch[static_cast<int64_t>(q) * score_stride + g] = dot * inv_sqrt_d;
        }
        return;
    }

    // Fast path: all active queries in tile share `first_req` -> load K[32, D] once, loop heads with Tensor Cores.
    const int32_t req = first_req;
    const bool k_vec8 = ((idx_head_dim & 7) == 0) && ((reinterpret_cast<uintptr_t>(k_comp) & 15u) == 0u);
    const bool q_vec8 = ((idx_head_dim & 7) == 0) && ((reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0u);
    if constexpr (IsInt8Idx) {
        if ((idx_head_dim & 7) == 0) {
            const int32_t d8_pad = D_PAD >> 3;
            for (int32_t idx8 = tid; idx8 < kBN * d8_pad; idx8 += 128) {
                const int32_t r = idx8 / d8_pad;
                const int32_t d = (idx8 - r * d8_pad) << 3;
                const int32_t g = g0 + r;
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (g < max_groups && d < idx_head_dim) {
                    const int32_t logical_blk = g / idx_rows_per_block;
                    if (logical_blk >= 0 && logical_blk < max_blocks_per_seq) {
                        const int32_t phys_blk = block_tables[static_cast<int64_t>(req) * max_blocks_per_seq + logical_blk];
                        if (phys_blk >= 0) {
                            const int32_t in_blk_g = g - logical_blk * idx_rows_per_block;
                            const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                            const uint8_t* row8 = reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(idx_head_dim);
                            const float ks = __ldg(reinterpret_cast<const float*>(row8 + idx_head_dim));
                            const uint2 kv8 = __ldg(reinterpret_cast<const uint2*>(row8 + d));
                            float f[8];
                            int8x4_to_f32x4_exact(kv8.x, f[0], f[1], f[2], f[3]);
                            int8x4_to_f32x4_exact(kv8.y, f[4], f[5], f[6], f[7]);
                            uint32_t out4[4];
                            #pragma unroll
                            for (int32_t j8 = 0; j8 < 8; j8 += 2) {
                                const float v0 = f[j8] * ks;
                                const float v1 = f[j8 + 1] * ks;
                                out4[j8 >> 1] = (static_cast<uint32_t>(qwen::f32_to_bf16(v1)) << 16) | static_cast<uint32_t>(qwen::f32_to_bf16(v0));
                            }
                            val = make_uint4(out4[0], out4[1], out4[2], out4[3]);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(sK + qsa_ptx::swizzle_off<D_PAD>(r, d)) = val;
            }
        } else {
            for (int32_t idx = tid; idx < kBN * D_PAD; idx += 128) {
                const int32_t r = idx / D_PAD;
                const int32_t d = idx - r * D_PAD;
                const int32_t g = g0 + r;
                uint16_t val = 0u;
                if (g < max_groups && d < idx_head_dim) {
                    const int32_t logical_blk = g / idx_rows_per_block;
                    if (logical_blk >= 0 && logical_blk < max_blocks_per_seq) {
                        const int32_t phys_blk = block_tables[static_cast<int64_t>(req) * max_blocks_per_seq + logical_blk];
                        if (phys_blk >= 0) {
                            const int32_t in_blk_g = g - logical_blk * idx_rows_per_block;
                            const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                            val = qwen::f32_to_bf16(load_idx_k_elem<IsInt8Idx>(k_comp + phys_g * idx_head_dim, reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(idx_head_dim), __ldg(reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(idx_head_dim) + idx_head_dim)), d));
                        }
                    }
                }
                sK[qsa_ptx::swizzle_off<D_PAD>(r, d)] = val;
            }
        }
    } else if (k_vec8) {
        const int32_t d8_pad = D_PAD >> 3;
        for (int32_t idx8 = tid; idx8 < kBN * d8_pad; idx8 += 128) {
            const int32_t r = idx8 / d8_pad;
            const int32_t d = (idx8 - r * d8_pad) << 3;
            const int32_t g = g0 + r;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (g < max_groups && d < idx_head_dim) {
                const int32_t logical_blk = g / idx_rows_per_block;
                if (logical_blk >= 0 && logical_blk < max_blocks_per_seq) {
                    const int32_t phys_blk = block_tables[static_cast<int64_t>(req) * max_blocks_per_seq + logical_blk];
                    if (phys_blk >= 0) {
                        const int32_t in_blk_g = g - logical_blk * idx_rows_per_block;
                        const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                        val = __ldg(reinterpret_cast<const uint4*>(k_comp + phys_g * idx_head_dim + d));
                    }
                }
            }
            *reinterpret_cast<uint4*>(sK + qsa_ptx::swizzle_off<D_PAD>(r, d)) = val;
        }
    } else {
        for (int32_t idx = tid; idx < kBN * D_PAD; idx += 128) {
            const int32_t r = idx / D_PAD;
            const int32_t d = idx - r * D_PAD;
            const int32_t g = g0 + r;
            uint16_t val = 0u;
            if (g < max_groups && d < idx_head_dim) {
                const int32_t logical_blk = g / idx_rows_per_block;
                if (logical_blk >= 0 && logical_blk < max_blocks_per_seq) {
                    const int32_t phys_blk = block_tables[static_cast<int64_t>(req) * max_blocks_per_seq + logical_blk];
                    if (phys_blk >= 0) {
                        const int32_t in_blk_g = g - logical_blk * idx_rows_per_block;
                        const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                        val = __ldg(k_comp + phys_g * idx_head_dim + d);
                    }
                }
            }
            sK[qsa_ptx::swizzle_off<D_PAD>(r, d)] = val;
        }
    }

    float acc[2][4][4] = {};
    for (int32_t h = 0; h < idx_heads; ++h) {
        if (q_vec8) {
            const int32_t d8_pad = D_PAD >> 3;
            for (int32_t idx8 = tid; idx8 < 32 * d8_pad; idx8 += 128) {
                const int32_t r = idx8 / d8_pad;
                const int32_t d = (idx8 - r * d8_pad) << 3;
                const int32_t q = q0 + r;
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (q < num_queries && d < idx_head_dim) {
                    val = __ldg(reinterpret_cast<const uint4*>(
                        q_idx + (static_cast<int64_t>(q) * idx_heads + h) * idx_head_dim + d));
                }
                *reinterpret_cast<uint4*>(sQ + qsa_ptx::swizzle_off<D_PAD>(r, d)) = val;
            }
        } else {
            for (int32_t idx = tid; idx < 32 * D_PAD; idx += 128) {
                const int32_t r = idx / D_PAD;
                const int32_t d = idx - r * D_PAD;
                const int32_t q = q0 + r;
                uint16_t val = 0u;
                if (q < num_queries && d < idx_head_dim) {
                    val = __ldg(q_idx + (static_cast<int64_t>(q) * idx_heads + h) * idx_head_dim + d);
                }
                sQ[qsa_ptx::swizzle_off<D_PAD>(r, d)] = val;
            }
        }
        __syncthreads();

        constexpr int32_t kSub = kBN / 32;
        #pragma unroll
        for (int32_t qsub = 0; qsub < 2; ++qsub) {
            float dot_h[4][4] = {};
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int32_t k0 = 0; k0 < D_PAD; k0 += 16) {
                uint32_t a[4];
                const int32_t qr = lane & 15;
                const int32_t qc = k0 + ((lane >> 4) * 8);
                qsa_ptx::ldmatrix_x4_saddr(a, qsa_ptx::to_saddr(sQ + qsa_ptx::swizzle_off<D_PAD>(qsub * 16 + qr, qc)));
                const int32_t kr = warp_id * 8 + (lane & 7);
                const int32_t kc = k0 + (((lane >> 3) & 1) * 8);
                #pragma unroll
                for (int32_t sub = 0; sub < kSub; ++sub) {
                    uint32_t b[4];
                    qsa_ptx::ldmatrix_x4_saddr(b, qsa_ptx::to_saddr(sK + qsa_ptx::swizzle_off<D_PAD>(kr + sub * 32, kc)));
                    const uint32_t b0[2] = {b[0], b[1]};
                    qsa_ptx::mma_m16n8k16_bf16(dot_h[sub], a, b0, dot_h[sub]);
                }
            }
            #endif
            #pragma unroll
            for (int32_t sub = 0; sub < kSub; ++sub) {
                acc[qsub][sub][0] += fmaxf(dot_h[sub][0], 0.0f);
                acc[qsub][sub][1] += fmaxf(dot_h[sub][1], 0.0f);
                acc[qsub][sub][2] += fmaxf(dot_h[sub][2], 0.0f);
                acc[qsub][sub][3] += fmaxf(dot_h[sub][3], 0.0f);
            }
        }
        __syncthreads();
    }

    const int32_t c0 = g0 + warp_id * 8 + t_in_g * 2;
    auto write_pair = [&](int32_t r, float v0, float v1, int32_t cbase) {
        const int32_t q = q0 + r;
        if (q >= num_queries) return;
        const int32_t ctx = s_ctx[r];
        const int32_t groups = ctx / compress_ratio;
        if (ctx <= dense_bypass_len || groups <= top_groups) return;
        const int64_t row_off = static_cast<int64_t>(q) * score_stride;
        if (cbase < groups) scores_scratch[row_off + cbase] = v0 * inv_sqrt_d;
        if (cbase + 1 < groups) scores_scratch[row_off + cbase + 1] = v1 * inv_sqrt_d;
    };
    #pragma unroll
    for (int32_t qsub = 0; qsub < 2; ++qsub) {
        #pragma unroll
        for (int32_t sub = 0; sub < kBN / 32; ++sub) {
            write_pair(gid + qsub * 16, acc[qsub][sub][0], acc[qsub][sub][1], c0 + sub * 32);
            write_pair(gid + 8 + qsub * 16, acc[qsub][sub][2], acc[qsub][sub][3], c0 + sub * 32);
        }
    }
}

// Optimized Paged Tiled Indexer Score Kernel for Qwen4 (idx_heads == 4, idx_head_dim == 128, SM80+):
// - BM=64 queries x BN=64 groups per K-tile, 256 threads (8 warps = 4 M-warps x 2 N-warps).
// - Holds ALL 4 heads of Q[64, 4, 128] (64 KiB) in dynamic SMEM ONCE per CTA and streams up to
//   `k_strip_tiles` consecutive K[64, 128] tiles via double-buffered cp.async.L2::256B (32 KiB).
// - Grid = (num_q_tiles, num_k_strips) so all Q-tiles for the same K-strip run concurrently and
//   share k_comp in L2 cache (~99% L2 hit rate), cutting total HBM traffic ~4x vs baseline.
// - Uses full 16x16 ldmatrix_x4 on sK (halving K ldmatrix ops) and float2 vectorized score stores.
// - Total SMEM: 96 KiB dynamic + 512 B static = 96.5 KiB <= 99 KiB opt-in on SM120/SM89/SM80+.
constexpr size_t qsa_indexer_score_opt_smem_bytes() {
    // sQ[4 * 64 * 128] (65,536 B) + sK[2 * 64 * 128] (32,768 B) = 98,304 B (96 KiB)
    return (4ull * 64ull * 128ull + 2ull * 64ull * 128ull) * sizeof(uint16_t);
}

template <bool IsInt8Idx = false>
__global__ void __launch_bounds__(256, 1) indexer_score_paged_tiled_opt_kernel(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ k_comp,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t idx_rows_per_block,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ scores_scratch,
    int32_t num_queries,
    int32_t score_stride,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len,
    int32_t k_strip_tiles
) {
    constexpr int32_t kBM = 64;
    constexpr int32_t kBN = 64;
    constexpr int32_t kD = 128;
    constexpr int32_t kHeads = 4;

    extern __shared__ uint16_t smem_raw[];
    uint16_t* sQ = smem_raw;                             // [4][64][128]
    uint16_t* sK = smem_raw + kHeads * kBM * kD;         // [2][64][128]
    __shared__ int32_t s_groups[kBM];
    __shared__ int32_t s_req[kBM];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;
    const int32_t warp_m = warp_id >> 1; // 0..3 -> 16 Q rows each
    const int32_t warp_n = warp_id & 1;  // 0..1 -> 32 K cols each

    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * kBM;
    const int32_t strip_g_start = static_cast<int32_t>(blockIdx.y) * k_strip_tiles * kBN;
    const int32_t strip_g_end = min(score_stride, strip_g_start + k_strip_tiles * kBN);

    if (tid < kBM) {
        const int32_t q = q0 + tid;
        if (q < num_queries) {
            const int32_t ctx = context_lens[q];
            const int32_t grp = ctx / compress_ratio;
            s_groups[tid] = (ctx > dense_bypass_len && grp > top_groups) ? grp : 0;
            s_req[tid] = req_indices ? req_indices[q] : q;
        } else {
            s_groups[tid] = 0;
            s_req[tid] = -1;
        }
    }
    __syncthreads();

    bool any_active = false;
    bool same_req = true;
    int32_t first_req = -1;
    int32_t max_groups = 0;
    #pragma unroll
    for (int32_t r = 0; r < kBM; ++r) {
        const int32_t grp = s_groups[r];
        if (grp > strip_g_start) {
            any_active = true;
            if (first_req < 0) {
                first_req = s_req[r];
            } else if (s_req[r] != first_req) {
                same_req = false;
            }
            if (grp > max_groups) {
                max_groups = grp;
            }
        }
    }
    if (!any_active) {
        return;
    }

    const int32_t eff_g_end = min(strip_g_end, max_groups);
    const float inv_sqrt_d = rsqrtf(128.0f);
    const bool pow2_rpb = (idx_rows_per_block > 0) &&
                          ((idx_rows_per_block & (idx_rows_per_block - 1)) == 0);
    const int32_t rpb_shift = pow2_rpb ? (__ffs(idx_rows_per_block) - 1) : 0;
    const int32_t rpb_mask = idx_rows_per_block - 1;

    if (!same_req) {
        // Mixed-request boundary tile: exact scalar fallback across this strip.
        for (int32_t g0 = strip_g_start; g0 < eff_g_end; g0 += kBN) {
            for (int32_t idx = tid; idx < kBM * kBN; idx += 256) {
                const int32_t r = idx / kBN;
                const int32_t c = idx - r * kBN;
                const int32_t g = g0 + c;
                const int32_t grp = s_groups[r];
                if (g >= grp) continue;
                const int32_t q = q0 + r;
                const int32_t req = s_req[r];
                const int32_t logical_blk = pow2_rpb ? (g >> rpb_shift) : (g / idx_rows_per_block);
                if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) continue;
                const int32_t phys_blk = __ldg(block_tables + static_cast<int64_t>(req) * max_blocks_per_seq + logical_blk);
                if (phys_blk < 0) continue;
                const int32_t in_blk_g = pow2_rpb ? (g & rpb_mask) : (g - logical_blk * idx_rows_per_block);
                const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                const uint16_t* q_base = q_idx + static_cast<int64_t>(q) * (kHeads * kD);
                const uint16_t* k_row = k_comp + phys_g * kD;
                const uint8_t* k_row8 = reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(kD);
                const float k_scale = __ldg(reinterpret_cast<const float*>(k_row8 + kD));
                float dot = 0.0f;
                for (int32_t h = 0; h < kHeads; ++h) {
                    const uint16_t* q_row = q_base + h * kD;
                    float part = 0.0f;
                    for (int32_t d = 0; d < kD; ++d) {
                        part = fmaf(qwen::bf16_to_f32(__ldg(q_row + d)),
                                    load_idx_k_elem<IsInt8Idx>(k_row, k_row8, k_scale, d), part);
                    }
                    dot += fmaxf(part, 0.0f);
                }
                scores_scratch[static_cast<int64_t>(q) * score_stride + g] = dot * inv_sqrt_d;
            }
        }
        return;
    }

    // Fast path: all active queries share `first_req`.
    const int32_t* bt_row = block_tables + static_cast<int64_t>(first_req) * max_blocks_per_seq;
    const bool q_vec8 = ((reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0u);
    const bool k_vec8 = ((reinterpret_cast<uintptr_t>(k_comp) & 15u) == 0u);

    auto load_k_tile = [&](int32_t g0, int32_t buf) {
        uint16_t* sK_buf = sK + buf * (kBN * kD);
        // 64 rows * 16 uint4s/row = 1024 uint4s across 256 threads = 4 iterations/thread.
        #pragma unroll
        for (int32_t it = 0; it < 4; ++it) {
            const int32_t idx8 = tid + it * 256;
            const int32_t r = idx8 >> 4;
            const int32_t d = (idx8 & 15) << 3;
            const int32_t g = g0 + r;
            uint16_t* dst = sK_buf + qsa_ptx::swizzle_off<kD>(r, d);
            bool valid = false;
            int64_t phys_g = 0;
            if (g < max_groups) {
                const int32_t logical_blk = pow2_rpb ? (g >> rpb_shift) : (g / idx_rows_per_block);
                if (logical_blk >= 0 && logical_blk < max_blocks_per_seq) {
                    const int32_t phys_blk = __ldg(bt_row + logical_blk);
                    if (phys_blk >= 0) {
                        const int32_t in_blk_g = pow2_rpb ? (g & rpb_mask) : (g - logical_blk * idx_rows_per_block);
                        phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                        valid = true;
                    }
                }
            }
            if (valid) {
                const uint16_t* src = k_comp + phys_g * kD + d;
                if constexpr (IsInt8Idx) {
                    const uint8_t* row8 = reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(kD);
                    const float ks = __ldg(reinterpret_cast<const float*>(row8 + kD));
                    const uint2 kv8 = __ldg(reinterpret_cast<const uint2*>(row8 + d));
                    float f[8];
                    int8x4_to_f32x4_exact(kv8.x, f[0], f[1], f[2], f[3]);
                    int8x4_to_f32x4_exact(kv8.y, f[4], f[5], f[6], f[7]);
                    uint32_t out4[4];
                    #pragma unroll
                    for (int32_t j8 = 0; j8 < 8; j8 += 2) {
                        const float v0 = f[j8] * ks;
                        const float v1 = f[j8 + 1] * ks;
                        out4[j8 >> 1] = (static_cast<uint32_t>(qwen::f32_to_bf16(v1)) << 16) | static_cast<uint32_t>(qwen::f32_to_bf16(v0));
                    }
                    *reinterpret_cast<uint4*>(dst) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
                } else if (k_vec8) {
                    qsa_ptx::cp_async_16_l2_256b_saddr(qsa_ptx::to_saddr(dst), src);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = __ldg(src + j);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    // Load ALL 4 heads of Q[64, 4, 128] ONCE into sQ (4096 uint4s / 256 threads = 16 iters)
    // and overlap with first K tile load into sK[0].
    #pragma unroll
    for (int32_t it = 0; it < 16; ++it) {
        const int32_t idx8 = tid + it * 256;
        const int32_t h = idx8 >> 10;
        const int32_t rem = idx8 & 1023;
        const int32_t r = rem >> 4;
        const int32_t d = (rem & 15) << 3;
        const int32_t q = q0 + r;
        uint16_t* dst = sQ + h * (kBM * kD) + qsa_ptx::swizzle_off<kD>(r, d);
        if (q < num_queries) {
            const uint16_t* src = q_idx + (static_cast<int64_t>(q) * kHeads + h) * kD + d;
            if (q_vec8) {
                qsa_ptx::cp_async_16_l2_256b_saddr(qsa_ptx::to_saddr(dst), src);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = __ldg(src + j);
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    load_k_tile(strip_g_start, 0);
    if (q_vec8 || k_vec8) {
        qsa_ptx::cp_async_commit();
        qsa_ptx::cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t qr = warp_m * 16 + (lane & 15);
    const int32_t qc_lane = (lane >> 4) * 8;
    const int32_t kr_base = warp_n * 32 + (lane & 7) + ((lane >> 4) * 8);
    const int32_t kc_lane = ((lane >> 3) & 1) * 8;

    const int32_t r0 = warp_m * 16 + gid;
    const int32_t r1 = r0 + 8;
    const int32_t grp_r0 = s_groups[r0];
    const int32_t grp_r1 = s_groups[r1];
    float* row_ptr_r0 = (grp_r0 > 0) ? (scores_scratch + static_cast<int64_t>(q0 + r0) * score_stride) : nullptr;
    float* row_ptr_r1 = (grp_r1 > 0) ? (scores_scratch + static_cast<int64_t>(q0 + r1) * score_stride) : nullptr;
    const bool r0_align8 = row_ptr_r0 && ((reinterpret_cast<uintptr_t>(row_ptr_r0) & 7u) == 0u);
    const bool r1_align8 = row_ptr_r1 && ((reinterpret_cast<uintptr_t>(row_ptr_r1) & 7u) == 0u);

    auto store_pair = [&](float* row_ptr, bool align8, int32_t grp, int32_t cbase, float v0, float v1) {
        if (!row_ptr || cbase >= grp) return;
        const float s0 = v0 * inv_sqrt_d;
        const float s1 = v1 * inv_sqrt_d;
        if (align8 && (cbase + 1 < grp)) {
            *reinterpret_cast<float2*>(row_ptr + cbase) = make_float2(s0, s1);
        } else {
            row_ptr[cbase] = s0;
            if (cbase + 1 < grp) row_ptr[cbase + 1] = s1;
        }
    };

    for (int32_t ti = 0, g0 = strip_g_start; g0 < eff_g_end; ++ti, g0 += kBN) {
        const int32_t cur = ti & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t next_g0 = g0 + kBN;
        const bool has_next = (next_g0 < eff_g_end);

        if (has_next) {
            load_k_tile(next_g0, nxt);
            if (k_vec8) {
                qsa_ptx::cp_async_commit();
            }
        }

        const uint16_t* sK_cur = sK + cur * (kBN * kD);
        float acc[4][4] = {};

        #pragma unroll
        for (int32_t h = 0; h < kHeads; ++h) {
            const uint16_t* sQ_h = sQ + h * (kBM * kD);
            float dot_h[4][4] = {};
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int32_t k0 = 0; k0 < kD; k0 += 16) {
                uint32_t a[4];
                qsa_ptx::ldmatrix_x4_saddr(
                    a, qsa_ptx::to_saddr(sQ_h + qsa_ptx::swizzle_off<kD>(qr, k0 + qc_lane)));

                uint32_t b_lo[4];
                qsa_ptx::ldmatrix_x4_saddr(
                    b_lo, qsa_ptx::to_saddr(sK_cur + qsa_ptx::swizzle_off<kD>(kr_base, k0 + kc_lane)));
                const uint32_t b0[2] = {b_lo[0], b_lo[1]};
                const uint32_t b1[2] = {b_lo[2], b_lo[3]};
                qsa_ptx::mma_m16n8k16_bf16(dot_h[0], a, b0, dot_h[0]);
                qsa_ptx::mma_m16n8k16_bf16(dot_h[1], a, b1, dot_h[1]);

                uint32_t b_hi[4];
                qsa_ptx::ldmatrix_x4_saddr(
                    b_hi, qsa_ptx::to_saddr(sK_cur + qsa_ptx::swizzle_off<kD>(kr_base + 16, k0 + kc_lane)));
                const uint32_t b2[2] = {b_hi[0], b_hi[1]};
                const uint32_t b3[2] = {b_hi[2], b_hi[3]};
                qsa_ptx::mma_m16n8k16_bf16(dot_h[2], a, b2, dot_h[2]);
                qsa_ptx::mma_m16n8k16_bf16(dot_h[3], a, b3, dot_h[3]);
            }
            #endif
            #pragma unroll
            for (int32_t sub = 0; sub < 4; ++sub) {
                acc[sub][0] += fmaxf(dot_h[sub][0], 0.0f);
                acc[sub][1] += fmaxf(dot_h[sub][1], 0.0f);
                acc[sub][2] += fmaxf(dot_h[sub][2], 0.0f);
                acc[sub][3] += fmaxf(dot_h[sub][3], 0.0f);
            }
        }

        const int32_t c_base0 = g0 + warp_n * 32 + t_in_g * 2;
        #pragma unroll
        for (int32_t sub = 0; sub < 4; ++sub) {
            const int32_t cbase = c_base0 + sub * 8;
            store_pair(row_ptr_r0, r0_align8, grp_r0, cbase, acc[sub][0], acc[sub][1]);
            store_pair(row_ptr_r1, r1_align8, grp_r1, cbase, acc[sub][2], acc[sub][3]);
        }

        if (has_next) {
            if (k_vec8) {
                qsa_ptx::cp_async_wait<0>();
            }
            __syncthreads();
        }
    }
}

// SM120 48-KiB Occupancy-Doubling Tiled Paged Indexer Score Kernel (2 CTAs/SM vs 1 CTA/SM).
// Uses kBM=32, kBN=32, kD=128, kHeads=4, 128 threads (2x2 warps):
//   sQ[4][32][128] (32 KiB) + sK[2][32][128] (16 KiB) = 49,152 B dynamic SMEM
//   + 256 B static = 49,408 B <= 50,688 B (49.5 KiB/CTA on SM120's 100 KB SMEM ceiling).
// Bit-identical ReLU + head-sum + inv_sqrt_d accumulation vs indexer_score_paged_tiled_opt_kernel,
// with full-rate non-I2F int8x4_to_f32x4_exact ALU unpack for INT8 compressed indexer keys.
constexpr size_t qsa_indexer_score_opt_s48_smem_bytes() {
    // sQ[4 * 32 * 128] (32,768 B) + sK[2 * 32 * 128] (16,384 B) = 49,152 B (48 KiB)
    return (4ull * 32ull * 128ull + 2ull * 32ull * 128ull) * sizeof(uint16_t);
}

template <bool IsInt8Idx = false>
__global__ void __launch_bounds__(128, 2) indexer_score_paged_tiled_opt_s48_kernel(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ k_comp,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t idx_rows_per_block,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ scores_scratch,
    int32_t num_queries,
    int32_t score_stride,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len,
    int32_t k_strip_tiles
) {
    constexpr int32_t kBM = 32;
    constexpr int32_t kBN = 32;
    constexpr int32_t kD = 128;
    constexpr int32_t kHeads = 4;

    extern __shared__ uint16_t smem_raw[];
    uint16_t* sQ = smem_raw;                       // [4][32][128]
    uint16_t* sK = smem_raw + kHeads * kBM * kD;   // [2][32][128]
    __shared__ int32_t s_groups[kBM];
    __shared__ int32_t s_req[kBM];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;   // 0..3
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;
    const int32_t warp_m = warp_id >> 1; // 0..1 -> 16 Q rows each
    const int32_t warp_n = warp_id & 1;  // 0..1 -> 16 K cols each

    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * kBM;
    const int32_t strip_g_start = static_cast<int32_t>(blockIdx.y) * k_strip_tiles * kBN;
    const int32_t strip_g_end = min(score_stride, strip_g_start + k_strip_tiles * kBN);

    if (tid < kBM) {
        const int32_t q = q0 + tid;
        if (q < num_queries) {
            const int32_t ctx = context_lens[q];
            const int32_t grp = ctx / compress_ratio;
            s_groups[tid] = (ctx > dense_bypass_len && grp > top_groups) ? grp : 0;
            s_req[tid] = req_indices ? req_indices[q] : q;
        } else {
            s_groups[tid] = 0;
            s_req[tid] = -1;
        }
    }
    __syncthreads();

    bool any_active = false;
    bool same_req = true;
    int32_t first_req = -1;
    int32_t max_groups = 0;
    #pragma unroll
    for (int32_t r = 0; r < kBM; ++r) {
        const int32_t grp = s_groups[r];
        if (grp > strip_g_start) {
            any_active = true;
            if (first_req < 0) {
                first_req = s_req[r];
            } else if (s_req[r] != first_req) {
                same_req = false;
            }
            if (grp > max_groups) {
                max_groups = grp;
            }
        }
    }
    if (!any_active) {
        return;
    }

    const int32_t eff_g_end = min(strip_g_end, max_groups);
    const float inv_sqrt_d = rsqrtf(128.0f);
    const bool pow2_rpb = (idx_rows_per_block > 0) &&
                          ((idx_rows_per_block & (idx_rows_per_block - 1)) == 0);
    const int32_t rpb_shift = pow2_rpb ? (__ffs(idx_rows_per_block) - 1) : 0;
    const int32_t rpb_mask = idx_rows_per_block - 1;

    if (!same_req) {
        for (int32_t g0 = strip_g_start; g0 < eff_g_end; g0 += kBN) {
            for (int32_t idx = tid; idx < kBM * kBN; idx += 128) {
                const int32_t r = idx / kBN;
                const int32_t c = idx - r * kBN;
                const int32_t g = g0 + c;
                const int32_t grp = s_groups[r];
                if (g >= grp) continue;
                const int32_t q = q0 + r;
                const int32_t req = s_req[r];
                const int32_t logical_blk = pow2_rpb ? (g >> rpb_shift) : (g / idx_rows_per_block);
                if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) continue;
                const int32_t phys_blk = __ldg(block_tables + static_cast<int64_t>(req) * max_blocks_per_seq + logical_blk);
                if (phys_blk < 0) continue;
                const int32_t in_blk_g = pow2_rpb ? (g & rpb_mask) : (g - logical_blk * idx_rows_per_block);
                const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                const uint16_t* q_base = q_idx + static_cast<int64_t>(q) * (kHeads * kD);
                const uint16_t* k_row = k_comp + phys_g * kD;
                const uint8_t* k_row8 = reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(kD);
                const float k_scale = __ldg(reinterpret_cast<const float*>(k_row8 + kD));
                float dot = 0.0f;
                for (int32_t h = 0; h < kHeads; ++h) {
                    const uint16_t* q_row = q_base + h * kD;
                    float part = 0.0f;
                    for (int32_t d = 0; d < kD; ++d) {
                        part = fmaf(qwen::bf16_to_f32(__ldg(q_row + d)),
                                    load_idx_k_elem<IsInt8Idx>(k_row, k_row8, k_scale, d), part);
                    }
                    dot += fmaxf(part, 0.0f);
                }
                scores_scratch[static_cast<int64_t>(q) * score_stride + g] = dot * inv_sqrt_d;
            }
        }
        return;
    }

    const int32_t* bt_row = block_tables + static_cast<int64_t>(first_req) * max_blocks_per_seq;
    const bool q_vec8 = ((reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0u);
    const bool k_vec8 = ((reinterpret_cast<uintptr_t>(k_comp) & 15u) == 0u);

    auto load_k_tile = [&](int32_t g0, int32_t buf) {
        uint16_t* sK_buf = sK + buf * (kBN * kD);
        // 32 rows * 16 uint4s/row = 512 uint4s across 128 threads = 4 iterations/thread.
        #pragma unroll
        for (int32_t it = 0; it < 4; ++it) {
            const int32_t idx8 = tid + it * 128;
            const int32_t r = idx8 >> 4;
            const int32_t d = (idx8 & 15) << 3;
            const int32_t g = g0 + r;
            uint16_t* dst = sK_buf + qsa_ptx::swizzle_off<kD>(r, d);
            bool valid = false;
            int64_t phys_g = 0;
            if (g < max_groups) {
                const int32_t logical_blk = pow2_rpb ? (g >> rpb_shift) : (g / idx_rows_per_block);
                if (logical_blk >= 0 && logical_blk < max_blocks_per_seq) {
                    const int32_t phys_blk = __ldg(bt_row + logical_blk);
                    if (phys_blk >= 0) {
                        const int32_t in_blk_g = pow2_rpb ? (g & rpb_mask) : (g - logical_blk * idx_rows_per_block);
                        phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                        valid = true;
                    }
                }
            }
            if (valid) {
                const uint16_t* src = k_comp + phys_g * kD + d;
                if constexpr (IsInt8Idx) {
                    const uint8_t* row8 = reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(kD);
                    const float ks = __ldg(reinterpret_cast<const float*>(row8 + kD));
                    const uint2 kv8 = __ldg(reinterpret_cast<const uint2*>(row8 + d));
                    float f[8];
                    int8x4_to_f32x4_exact(kv8.x, f[0], f[1], f[2], f[3]);
                    int8x4_to_f32x4_exact(kv8.y, f[4], f[5], f[6], f[7]);
                    uint32_t out4[4];
                    #pragma unroll
                    for (int32_t j8 = 0; j8 < 8; j8 += 2) {
                        const float v0 = f[j8] * ks;
                        const float v1 = f[j8 + 1] * ks;
                        out4[j8 >> 1] = (static_cast<uint32_t>(qwen::f32_to_bf16(v1)) << 16) |
                                        static_cast<uint32_t>(qwen::f32_to_bf16(v0));
                    }
                    *reinterpret_cast<uint4*>(dst) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
                } else if (k_vec8) {
                    qsa_ptx::cp_async_16_l2_256b_saddr(qsa_ptx::to_saddr(dst), src);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = __ldg(src + j);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    // Load ALL 4 heads of Q[32, 4, 128] ONCE into sQ (2048 uint4s / 128 threads = 16 iters)
    #pragma unroll
    for (int32_t it = 0; it < 16; ++it) {
        const int32_t idx8 = tid + it * 128;
        const int32_t h = idx8 >> 9;
        const int32_t rem = idx8 & 511;
        const int32_t r = rem >> 4;
        const int32_t d = (rem & 15) << 3;
        const int32_t q = q0 + r;
        uint16_t* dst = sQ + h * (kBM * kD) + qsa_ptx::swizzle_off<kD>(r, d);
        if (q < num_queries) {
            const uint16_t* src = q_idx + (static_cast<int64_t>(q) * kHeads + h) * kD + d;
            if (q_vec8) {
                qsa_ptx::cp_async_16_l2_256b_saddr(qsa_ptx::to_saddr(dst), src);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = __ldg(src + j);
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    load_k_tile(strip_g_start, 0);
    if (q_vec8 || (!IsInt8Idx && k_vec8)) {
        qsa_ptx::cp_async_commit();
        qsa_ptx::cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t qr = warp_m * 16 + (lane & 15);
    const int32_t qc_lane = (lane >> 4) * 8;
    const int32_t kr_base = warp_n * 16 + (lane & 7) + ((lane >> 4) * 8);
    const int32_t kc_lane = ((lane >> 3) & 1) * 8;

    const int32_t r0 = warp_m * 16 + gid;
    const int32_t r1 = r0 + 8;
    const int32_t grp_r0 = s_groups[r0];
    const int32_t grp_r1 = s_groups[r1];
    float* row_ptr_r0 = (grp_r0 > 0) ? (scores_scratch + static_cast<int64_t>(q0 + r0) * score_stride) : nullptr;
    float* row_ptr_r1 = (grp_r1 > 0) ? (scores_scratch + static_cast<int64_t>(q0 + r1) * score_stride) : nullptr;
    const bool r0_align8 = row_ptr_r0 && ((reinterpret_cast<uintptr_t>(row_ptr_r0) & 7u) == 0u);
    const bool r1_align8 = row_ptr_r1 && ((reinterpret_cast<uintptr_t>(row_ptr_r1) & 7u) == 0u);

    auto store_pair = [&](float* row_ptr, bool align8, int32_t grp, int32_t cbase, float v0, float v1) {
        if (!row_ptr || cbase >= grp) return;
        const float s0 = v0 * inv_sqrt_d;
        const float s1 = v1 * inv_sqrt_d;
        if (align8 && (cbase + 1 < grp)) {
            *reinterpret_cast<float2*>(row_ptr + cbase) = make_float2(s0, s1);
        } else {
            row_ptr[cbase] = s0;
            if (cbase + 1 < grp) row_ptr[cbase + 1] = s1;
        }
    };

    for (int32_t ti = 0, g0 = strip_g_start; g0 < eff_g_end; ++ti, g0 += kBN) {
        const int32_t cur = ti & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t next_g0 = g0 + kBN;
        const bool has_next = (next_g0 < eff_g_end);

        if (has_next) {
            load_k_tile(next_g0, nxt);
            if (!IsInt8Idx && k_vec8) {
                qsa_ptx::cp_async_commit();
            }
        }

        const uint16_t* sK_cur = sK + cur * (kBN * kD);
        float acc[2][4] = {};

        #pragma unroll
        for (int32_t h = 0; h < kHeads; ++h) {
            const uint16_t* sQ_h = sQ + h * (kBM * kD);
            float dot_h[2][4] = {};
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int32_t k0 = 0; k0 < kD; k0 += 16) {
                uint32_t a[4];
                qsa_ptx::ldmatrix_x4_saddr(
                    a, qsa_ptx::to_saddr(sQ_h + qsa_ptx::swizzle_off<kD>(qr, k0 + qc_lane)));

                uint32_t b_tile[4];
                qsa_ptx::ldmatrix_x4_saddr(
                    b_tile, qsa_ptx::to_saddr(sK_cur + qsa_ptx::swizzle_off<kD>(kr_base, k0 + kc_lane)));
                const uint32_t b0[2] = {b_tile[0], b_tile[1]};
                const uint32_t b1[2] = {b_tile[2], b_tile[3]};
                qsa_ptx::mma_m16n8k16_bf16(dot_h[0], a, b0, dot_h[0]);
                qsa_ptx::mma_m16n8k16_bf16(dot_h[1], a, b1, dot_h[1]);
            }
            #endif
            #pragma unroll
            for (int32_t sub = 0; sub < 2; ++sub) {
                acc[sub][0] += fmaxf(dot_h[sub][0], 0.0f);
                acc[sub][1] += fmaxf(dot_h[sub][1], 0.0f);
                acc[sub][2] += fmaxf(dot_h[sub][2], 0.0f);
                acc[sub][3] += fmaxf(dot_h[sub][3], 0.0f);
            }
        }

        const int32_t c_base0 = g0 + warp_n * 16 + t_in_g * 2;
        #pragma unroll
        for (int32_t sub = 0; sub < 2; ++sub) {
            const int32_t cbase = c_base0 + sub * 8;
            store_pair(row_ptr_r0, r0_align8, grp_r0, cbase, acc[sub][0], acc[sub][1]);
            store_pair(row_ptr_r1, r1_align8, grp_r1, cbase, acc[sub][2], acc[sub][3]);
        }

        if (has_next) {
            if (!IsInt8Idx && k_vec8) {
                qsa_ptx::cp_async_wait<0>();
            }
            __syncthreads();
        }
    }
}

// Int8-indexer variant of the optimized paged tiled score kernel with a
// cp.async raw-K staging pipeline. The raw int8 rows and scales for the next
// K tile are fetched asynchronously into SMEM while the current tile is being
// consumed by the tensor cores; they are then dequantized into bf16 sK.
// Scores are bit-identical to the synchronous kernel.
constexpr size_t qsa_indexer_score_opt_int8_async_smem_bytes() {
    // sQ[4][64][128] bf16 (65,536 B) + sK[64][128] bf16 (16,384 B)
    // + sRaw[64][128] int8 (8,192 B) + sScale[64] float (256 B)
    return (4ull * 64ull * 128ull + 64ull * 128ull) * sizeof(uint16_t)
         + (64ull * 128ull) + (64ull * sizeof(float));
}

__global__ void __launch_bounds__(256, 1) indexer_score_paged_tiled_opt_int8_async_kernel(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ k_comp,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t idx_rows_per_block,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ scores_scratch,
    int32_t num_queries,
    int32_t score_stride,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len,
    int32_t k_strip_tiles
) {
    constexpr int32_t kBM = 64;
    constexpr int32_t kBN = 64;
    constexpr int32_t kD = 128;
    constexpr int32_t kHeads = 4;

    extern __shared__ uint16_t smem_raw[];
    uint16_t* sQ = smem_raw;                              // [4][64][128]
    uint16_t* sK = sQ + kHeads * kBM * kD;                // [64][128]
    uint8_t* sRaw = reinterpret_cast<uint8_t*>(sK + kBN * kD); // [64][128] int8
    float* sScale = reinterpret_cast<float*>(sRaw + kBN * kD); // [64]
    __shared__ int32_t s_groups[kBM];
    __shared__ int32_t s_req[kBM];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;
    const int32_t warp_m = warp_id >> 1;
    const int32_t warp_n = warp_id & 1;

    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * kBM;
    const int32_t strip_g_start = static_cast<int32_t>(blockIdx.y) * k_strip_tiles * kBN;
    const int32_t strip_g_end = min(score_stride, strip_g_start + k_strip_tiles * kBN);

    if (tid < kBM) {
        const int32_t q = q0 + tid;
        if (q < num_queries) {
            const int32_t ctx = context_lens[q];
            const int32_t grp = ctx / compress_ratio;
            s_groups[tid] = (ctx > dense_bypass_len && grp > top_groups) ? grp : 0;
            s_req[tid] = req_indices ? req_indices[q] : q;
        } else {
            s_groups[tid] = 0;
            s_req[tid] = -1;
        }
    }
    __syncthreads();

    bool any_active = false;
    bool same_req = true;
    int32_t first_req = -1;
    int32_t max_groups = 0;
    #pragma unroll
    for (int32_t r = 0; r < kBM; ++r) {
        const int32_t grp = s_groups[r];
        if (grp > strip_g_start) {
            any_active = true;
            if (first_req < 0) {
                first_req = s_req[r];
            } else if (s_req[r] != first_req) {
                same_req = false;
            }
            if (grp > max_groups) {
                max_groups = grp;
            }
        }
    }
    if (!any_active) {
        return;
    }

    const int32_t eff_g_end = min(strip_g_end, max_groups);
    const float inv_sqrt_d = rsqrtf(128.0f);
    const bool pow2_rpb = (idx_rows_per_block > 0) &&
                          ((idx_rows_per_block & (idx_rows_per_block - 1)) == 0);
    const int32_t rpb_shift = pow2_rpb ? (__ffs(idx_rows_per_block) - 1) : 0;
    const int32_t rpb_mask = idx_rows_per_block - 1;

    if (!same_req) {
        // Mixed-request boundary tile: exact scalar fallback across this strip.
        for (int32_t g0 = strip_g_start; g0 < eff_g_end; g0 += kBN) {
            for (int32_t idx = tid; idx < kBM * kBN; idx += 256) {
                const int32_t r = idx / kBN;
                const int32_t c = idx - r * kBN;
                const int32_t g = g0 + c;
                const int32_t grp = s_groups[r];
                if (g >= grp) continue;
                const int32_t q = q0 + r;
                const int32_t req = s_req[r];
                const int32_t logical_blk = pow2_rpb ? (g >> rpb_shift) : (g / idx_rows_per_block);
                if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) continue;
                const int32_t phys_blk = __ldg(block_tables + static_cast<int64_t>(req) * max_blocks_per_seq + logical_blk);
                if (phys_blk < 0) continue;
                const int32_t in_blk_g = pow2_rpb ? (g & rpb_mask) : (g - logical_blk * idx_rows_per_block);
                const int64_t phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
                const uint16_t* q_base = q_idx + static_cast<int64_t>(q) * (kHeads * kD);
                const uint16_t* k_row = k_comp + phys_g * kD;
                const uint8_t* k_row8 = reinterpret_cast<const uint8_t*>(k_comp) + phys_g * idx_k_row_bytes_int8(kD);
                const float k_scale = __ldg(reinterpret_cast<const float*>(k_row8 + kD));
                float dot = 0.0f;
                for (int32_t h = 0; h < kHeads; ++h) {
                    const uint16_t* q_row = q_base + h * kD;
                    float part = 0.0f;
                    for (int32_t d = 0; d < kD; ++d) {
                        part = fmaf(qwen::bf16_to_f32(__ldg(q_row + d)),
                                    int8_byte_to_f32_exact(k_row8[d]) * k_scale, part);
                    }
                    dot += fmaxf(part, 0.0f);
                }
                scores_scratch[static_cast<int64_t>(q) * score_stride + g] = dot * inv_sqrt_d;
            }
        }
        return;
    }

    const int32_t* bt_row = block_tables + static_cast<int64_t>(first_req) * max_blocks_per_seq;
    const bool q_vec8 = ((reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0u);

    auto phys_g_for = [&](int32_t g, int64_t& phys_g) -> bool {
        if (g >= max_groups) return false;
        const int32_t logical_blk = pow2_rpb ? (g >> rpb_shift) : (g / idx_rows_per_block);
        if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) return false;
        const int32_t phys_blk = __ldg(bt_row + logical_blk);
        if (phys_blk < 0) return false;
        const int32_t in_blk_g = pow2_rpb ? (g & rpb_mask) : (g - logical_blk * idx_rows_per_block);
        phys_g = static_cast<int64_t>(phys_blk) * idx_rows_per_block + in_blk_g;
        return true;
    };

    auto issue_k_raw = [&](int32_t g0) {
        #pragma unroll
        for (int32_t it = 0; it < 2; ++it) {
            const int32_t idx = tid + it * 256;
            const int32_t r = idx >> 3;
            const int32_t d = (idx & 7) << 4;
            const int32_t g = g0 + r;
            uint8_t* dst = sRaw + r * kD + d;
            int64_t phys_g = 0;
            if (phys_g_for(g, phys_g)) {
                const uint8_t* row8 = reinterpret_cast<const uint8_t*>(k_comp) +
                                      phys_g * idx_k_row_bytes_int8(kD);
                qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dst), row8 + d, 16);
            } else {
                qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dst), k_comp, 0);
            }
        }
        if (tid < kBN) {
            const int32_t r = tid;
            const int32_t g = g0 + r;
            int64_t phys_g = 0;
            if (phys_g_for(g, phys_g)) {
                const uint8_t* row8 = reinterpret_cast<const uint8_t*>(k_comp) +
                                      phys_g * idx_k_row_bytes_int8(kD);
                qsa_ptx::cp_async_4_saddr(qsa_ptx::to_saddr(sScale + r), row8 + kD);
            } else {
                sScale[r] = 0.0f;
            }
        }
    };

    auto convert_raw_to_sk = [&]() {
        #pragma unroll
        for (int32_t it = 0; it < 4; ++it) {
            const int32_t idx8 = tid + it * 256;
            const int32_t r = idx8 >> 4;
            const int32_t d = (idx8 & 15) << 3;
            const float ks = sScale[r];
            const uint2 kv8 = *reinterpret_cast<const uint2*>(sRaw + r * kD + d);
            float f[8];
            int8x4_to_f32x4_exact(kv8.x, f[0], f[1], f[2], f[3]);
            int8x4_to_f32x4_exact(kv8.y, f[4], f[5], f[6], f[7]);
            uint32_t out4[4];
            #pragma unroll
            for (int32_t j8 = 0; j8 < 8; j8 += 2) {
                const float v0 = f[j8] * ks;
                const float v1 = f[j8 + 1] * ks;
                out4[j8 >> 1] = (static_cast<uint32_t>(qwen::f32_to_bf16(v1)) << 16) |
                                static_cast<uint32_t>(qwen::f32_to_bf16(v0));
            }
            uint16_t* dst = sK + qsa_ptx::swizzle_off<kD>(r, d);
            *reinterpret_cast<uint4*>(dst) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
        }
    };

    // Load ALL 4 heads of Q[64, 4, 128] ONCE into sQ, then start raw K tile 0.
    #pragma unroll
    for (int32_t it = 0; it < 16; ++it) {
        const int32_t idx8 = tid + it * 256;
        const int32_t h = idx8 >> 10;
        const int32_t rem = idx8 & 1023;
        const int32_t r = rem >> 4;
        const int32_t d = (rem & 15) << 3;
        const int32_t q = q0 + r;
        uint16_t* dst = sQ + h * (kBM * kD) + qsa_ptx::swizzle_off<kD>(r, d);
        if (q < num_queries) {
            const uint16_t* src = q_idx + (static_cast<int64_t>(q) * kHeads + h) * kD + d;
            if (q_vec8) {
                qsa_ptx::cp_async_16_l2_256b_saddr(qsa_ptx::to_saddr(dst), src);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = __ldg(src + j);
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    issue_k_raw(strip_g_start);
    qsa_ptx::cp_async_commit();
    qsa_ptx::cp_async_wait<0>();
    __syncthreads();
    convert_raw_to_sk();
    __syncthreads();

    const int32_t qr = warp_m * 16 + (lane & 15);
    const int32_t qc_lane = (lane >> 4) * 8;
    const int32_t kr_base = warp_n * 32 + (lane & 7) + ((lane >> 4) * 8);
    const int32_t kc_lane = ((lane >> 3) & 1) * 8;

    const int32_t r0 = warp_m * 16 + gid;
    const int32_t r1 = r0 + 8;
    const int32_t grp_r0 = s_groups[r0];
    const int32_t grp_r1 = s_groups[r1];
    float* row_ptr_r0 = (grp_r0 > 0) ? (scores_scratch + static_cast<int64_t>(q0 + r0) * score_stride) : nullptr;
    float* row_ptr_r1 = (grp_r1 > 0) ? (scores_scratch + static_cast<int64_t>(q0 + r1) * score_stride) : nullptr;
    const bool r0_align8 = row_ptr_r0 && ((reinterpret_cast<uintptr_t>(row_ptr_r0) & 7u) == 0u);
    const bool r1_align8 = row_ptr_r1 && ((reinterpret_cast<uintptr_t>(row_ptr_r1) & 7u) == 0u);

    auto store_pair = [&](float* row_ptr, bool align8, int32_t grp, int32_t cbase, float v0, float v1) {
        if (!row_ptr || cbase >= grp) return;
        const float s0 = v0 * inv_sqrt_d;
        const float s1 = v1 * inv_sqrt_d;
        if (align8 && (cbase + 1 < grp)) {
            *reinterpret_cast<float2*>(row_ptr + cbase) = make_float2(s0, s1);
        } else {
            row_ptr[cbase] = s0;
            if (cbase + 1 < grp) row_ptr[cbase + 1] = s1;
        }
    };

    for (int32_t g0 = strip_g_start; g0 < eff_g_end; g0 += kBN) {
        const int32_t next_g0 = g0 + kBN;
        const bool has_next = (next_g0 < eff_g_end);

        if (has_next) {
            issue_k_raw(next_g0);
            qsa_ptx::cp_async_commit();
        }

        float acc[4][4] = {};

        #pragma unroll
        for (int32_t h = 0; h < kHeads; ++h) {
            const uint16_t* sQ_h = sQ + h * (kBM * kD);
            float dot_h[4][4] = {};
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int32_t k0 = 0; k0 < kD; k0 += 16) {
                uint32_t a[4];
                qsa_ptx::ldmatrix_x4_saddr(
                    a, qsa_ptx::to_saddr(sQ_h + qsa_ptx::swizzle_off<kD>(qr, k0 + qc_lane)));

                uint32_t b_lo[4];
                qsa_ptx::ldmatrix_x4_saddr(
                    b_lo, qsa_ptx::to_saddr(sK + qsa_ptx::swizzle_off<kD>(kr_base, k0 + kc_lane)));
                const uint32_t b0[2] = {b_lo[0], b_lo[1]};
                const uint32_t b1[2] = {b_lo[2], b_lo[3]};
                qsa_ptx::mma_m16n8k16_bf16(dot_h[0], a, b0, dot_h[0]);
                qsa_ptx::mma_m16n8k16_bf16(dot_h[1], a, b1, dot_h[1]);

                uint32_t b_hi[4];
                qsa_ptx::ldmatrix_x4_saddr(
                    b_hi, qsa_ptx::to_saddr(sK + qsa_ptx::swizzle_off<kD>(kr_base + 16, k0 + kc_lane)));
                const uint32_t b2[2] = {b_hi[0], b_hi[1]};
                const uint32_t b3[2] = {b_hi[2], b_hi[3]};
                qsa_ptx::mma_m16n8k16_bf16(dot_h[2], a, b2, dot_h[2]);
                qsa_ptx::mma_m16n8k16_bf16(dot_h[3], a, b3, dot_h[3]);
            }
            #endif
            #pragma unroll
            for (int32_t sub = 0; sub < 4; ++sub) {
                acc[sub][0] += fmaxf(dot_h[sub][0], 0.0f);
                acc[sub][1] += fmaxf(dot_h[sub][1], 0.0f);
                acc[sub][2] += fmaxf(dot_h[sub][2], 0.0f);
                acc[sub][3] += fmaxf(dot_h[sub][3], 0.0f);
            }
        }

        const int32_t c_base0 = g0 + warp_n * 32 + t_in_g * 2;
        #pragma unroll
        for (int32_t sub = 0; sub < 4; ++sub) {
            const int32_t cbase = c_base0 + sub * 8;
            store_pair(row_ptr_r0, r0_align8, grp_r0, cbase, acc[sub][0], acc[sub][1]);
            store_pair(row_ptr_r1, r1_align8, grp_r1, cbase, acc[sub][2], acc[sub][3]);
        }

        if (has_next) {
            qsa_ptx::cp_async_wait<0>();
            __syncthreads();
            convert_raw_to_sk();
            __syncthreads();
        }
    }
}
template <bool Use12BitPass0 = true>
__global__ void indexer_select_batched_kernel(
    const float* __restrict__ scores_scratch,
    const int32_t* __restrict__ context_lens,
    int32_t* __restrict__ selected_groups,
    int32_t* __restrict__ token_indices,
    int32_t* __restrict__ num_selected_tokens,
    int32_t max_groups_per_seq,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t sparse_stride,
    int32_t dense_bypass_len
) {
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t ctx_len = context_lens[seq];
    const int32_t groups = ctx_len / compress_ratio;
    if (ctx_len <= dense_bypass_len || groups <= top_groups) {
        if (threadIdx.x == 0) {
            num_selected_tokens[seq] = ctx_len;
        }
        return;
    }
    const float* seq_scores = scores_scratch + static_cast<int64_t>(seq) * max_groups_per_seq;
    int32_t* seq_sel = selected_groups ? (selected_groups + static_cast<int64_t>(seq) * top_groups) : nullptr;
    int32_t* seq_toks = token_indices + static_cast<int64_t>(seq) * sparse_stride;
    block_select_top_groups_smem<Use12BitPass0>(seq_scores, seq_sel, seq_toks, groups, compress_ratio, ctx_len, top_groups);
    if (threadIdx.x == 0) {
        num_selected_tokens[seq] = top_groups * compress_ratio + (ctx_len - groups * compress_ratio);
    }
}

__global__ void indexer_select_batched_1pass_kernel(
    const float* __restrict__ scores_scratch,
    const int32_t* __restrict__ context_lens,
    int32_t* __restrict__ selected_groups,
    int32_t* __restrict__ token_indices,
    int32_t* __restrict__ num_selected_tokens,
    int32_t max_groups_per_seq,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t sparse_stride,
    int32_t dense_bypass_len
) {
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t ctx_len = context_lens[seq];
    const int32_t groups = ctx_len / compress_ratio;
    if (ctx_len <= dense_bypass_len || groups <= top_groups) {
        if (threadIdx.x == 0) {
            num_selected_tokens[seq] = ctx_len;
        }
        return;
    }
    const float* seq_scores = scores_scratch + static_cast<int64_t>(seq) * max_groups_per_seq;
    int32_t* seq_sel = selected_groups ? (selected_groups + static_cast<int64_t>(seq) * top_groups) : nullptr;
    int32_t* seq_toks = token_indices + static_cast<int64_t>(seq) * sparse_stride;
    block_select_top_groups_smem_streaming(seq_scores, seq_sel, seq_toks, groups, compress_ratio, ctx_len, top_groups);
    if (threadIdx.x == 0) {
        num_selected_tokens[seq] = top_groups * compress_ratio + (ctx_len - groups * compress_ratio);
    }
}

// ---------------------------------------------------------------------------
// P2c: Exact 2-Stage Parallel Strip Top-K Selection (bit-exact tie-breaking)
// ---------------------------------------------------------------------------
// Splits each query's [0, groups) score vector into kStripGroups=8192 strips
// (13 strips at 420K tokens / 105K groups):
//   - Stage 1 (grid = num_queries x num_strips): loads each 8192-float strip
//     ONCE into 32 KiB SMEM via vectorized float4 __ldg, runs exact 1-pass
//     radix selection inside SMEM (ZERO second DRAM read), and emits the
//     strip's exact top_groups (ordered_u32, group_idx) candidates.
//   - Stage 2 (grid = num_queries): merges the compact candidate array
//     (13 * 512 * 8 B = 53 KiB/query at 420K vs 840 KiB multi-pass DRAM reads
//     -> ~16x reduction in Stage-2 DRAM traffic!), preserving exact
//     (ordered_u32 descending, group_idx ascending) tie-breaking.
constexpr int32_t kStripTopKSize = 8192;

struct __align__(8) StripCand {
    uint32_t key;
    int32_t idx;
};

__global__ void __launch_bounds__(256) indexer_strip_topk_partial_kernel(
    const float* __restrict__ scores_scratch,
    const int32_t* __restrict__ context_lens,
    StripCand* __restrict__ cand_out,
    int32_t score_stride,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len,
    int32_t num_strips
) {
    const int32_t q = static_cast<int32_t>(blockIdx.x);
    const int32_t strip = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t ctx_len = context_lens[q];
    const int32_t groups = ctx_len / compress_ratio;
    if (ctx_len <= dense_bypass_len || groups <= top_groups) return;
    const int32_t g_start = strip * kStripTopKSize;
    if (g_start >= groups) return;
    const int32_t g_end = min(groups, g_start + kStripTopKSize);
    const int32_t n = g_end - g_start;

    __shared__ uint32_t s_ord[kStripTopKSize];
    __shared__ uint32_t s_hist[1024];
    __shared__ uint32_t s_meta[4]; // [thr_bin, count_above, write_pos, exact_eq_need]
    __shared__ uint32_t s_thr_prefix;

    const float* src = scores_scratch + static_cast<int64_t>(q) * score_stride + g_start;
    for (int32_t i = tid; i < 1024; i += 256) s_hist[i] = 0u;
    __syncthreads();

    // Load strip ONCE into SMEM (float4 vectorized when aligned) & populate 10-bit coarse hist.
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        const int32_t n4 = n >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        // Count exact ReLU zeros (ordered 0x80000000 -> bin 512) locally to avoid SMEM bank conflicts.
        uint32_t local_zeros = 0u;
        constexpr uint32_t kZeroOrd = 0x80000000u;
        for (int32_t i4 = tid; i4 < n4; i4 += 256) {
            const float4 v = __ldg(src4 + i4);
            const uint32_t k0 = float_to_ordered_u32(v.x);
            const uint32_t k1 = float_to_ordered_u32(v.y);
            const uint32_t k2 = float_to_ordered_u32(v.z);
            const uint32_t k3 = float_to_ordered_u32(v.w);
            const int32_t base = i4 << 2;
            s_ord[base + 0] = k0;
            s_ord[base + 1] = k1;
            s_ord[base + 2] = k2;
            s_ord[base + 3] = k3;
            if (k0 == kZeroOrd) ++local_zeros; else atomicAdd(&s_hist[k0 >> 22], 1u);
            if (k1 == kZeroOrd) ++local_zeros; else atomicAdd(&s_hist[k1 >> 22], 1u);
            if (k2 == kZeroOrd) ++local_zeros; else atomicAdd(&s_hist[k2 >> 22], 1u);
            if (k3 == kZeroOrd) ++local_zeros; else atomicAdd(&s_hist[k3 >> 22], 1u);
        }
        // Warp-reduce local_zeros -> 1 atomicAdd per warp instead of up to 4*n!
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_zeros += __shfl_down_sync(0xFFFFFFFFu, local_zeros, off);
        if ((tid & 31) == 0 && local_zeros > 0u) atomicAdd(&s_hist[kZeroOrd >> 22], local_zeros);
        const int32_t tail = n4 << 2;
        for (int32_t i = tail + tid; i < n; i += 256) {
            const uint32_t k = float_to_ordered_u32(__ldg(src + i));
            s_ord[i] = k;
            atomicAdd(&s_hist[k >> 22], 1u);
        }
    } else {
        for (int32_t i = tid; i < n; i += 256) {
            const uint32_t k = float_to_ordered_u32(__ldg(src + i));
            s_ord[i] = k;
            atomicAdd(&s_hist[k >> 22], 1u);
        }
    }
    __syncthreads();

    StripCand* dst = cand_out + (static_cast<int64_t>(q) * num_strips + strip) * top_groups;
    if (n <= top_groups) {
        for (int32_t i = tid; i < top_groups; i += 256) {
            dst[i] = (i < n) ? StripCand{s_ord[i], g_start + i} : StripCand{0u, -1};
        }
        return;
    }

    // Exact descending MSB radix search (10 + 10 + 12 = 32 bits) entirely in SMEM.
    if (tid == 0) {
        s_thr_prefix = 0u;
        s_meta[1] = 0u;
    }
    __syncthreads();

    uint32_t prefix = 0u;
    uint32_t above = 0u;
    const int32_t shifts[3] = {22, 12, 0};
    const int32_t bins_arr[3] = {1024, 1024, 4096};
    const uint32_t mask_arr[3] = {0x3FFu, 0x3FFu, 0xFFFu};
    const uint32_t pmask_arr[3] = {0u, 0xFFC00000u, 0xFFFFF000u};

    for (int32_t pass = 0; pass < 3; ++pass) {
        const int32_t sh = shifts[pass];
        const int32_t nb = bins_arr[pass];
        const uint32_t bm = mask_arr[pass];
        const uint32_t pm = pmask_arr[pass];
        if (pass > 0) {
            // Only pass 2 needs 4096 bins; avoid extra SMEM by using 4 x 1024 sub-passes if needed.
            // For pass 1 (1024 bins) we reuse s_hist directly.
            for (int32_t i = tid; i < 1024; i += 256) s_hist[i] = 0u;
            __syncthreads();
            if (pass == 1) {
                for (int32_t i = tid; i < n; i += 256) {
                    const uint32_t k = s_ord[i];
                    if ((k & pm) == prefix) {
                        atomicAdd(&s_hist[(k >> sh) & bm], 1u);
                    }
                }
                __syncthreads();
            } else {
                // Pass 2: scan 4 sub-ranges of 1024 bins for exact 32-bit threshold.
                uint32_t found = 0u;
                uint32_t thr_final = prefix;
                uint32_t rem_k = static_cast<uint32_t>(top_groups) - above;
                for (int32_t sub = 3; sub >= 0 && !found; --sub) {
                    const uint32_t sub_lo = static_cast<uint32_t>(sub) << 10;
                    for (int32_t i = tid; i < 1024; i += 256) s_hist[i] = 0u;
                    __syncthreads();
                    for (int32_t i = tid; i < n; i += 256) {
                        const uint32_t k = s_ord[i];
                        if ((k & pm) == prefix) {
                            const uint32_t lo = k & 0xFFFu;
                            if (lo >= sub_lo && lo < sub_lo + 1024u) {
                                atomicAdd(&s_hist[lo - sub_lo], 1u);
                            }
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t acc = 0u;
                        for (int32_t b = 1023; b >= 0; --b) {
                            const uint32_t c = s_hist[b];
                            if (acc + c >= rem_k) {
                                s_meta[0] = sub_lo + static_cast<uint32_t>(b);
                                s_meta[1] = above + acc;
                                s_meta[3] = 1u;
                                break;
                            }
                            acc += c;
                        }
                        if (s_meta[3] == 0u) {
                            s_meta[1] = above + acc;
                        }
                    }
                    __syncthreads();
                    above = s_meta[1];
                    rem_k = static_cast<uint32_t>(top_groups) - above;
                    if (s_meta[3] != 0u) {
                        thr_final = prefix | s_meta[0];
                        found = 1u;
                    }
                }
                prefix = thr_final;
                break;
            }
        }
        if (tid == 0) {
            uint32_t acc = above;
            s_meta[3] = 0u;
            for (int32_t b = nb - 1; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (acc + c >= static_cast<uint32_t>(top_groups)) {
                    s_meta[0] = static_cast<uint32_t>(b);
                    s_meta[1] = acc;
                    break;
                }
                acc += c;
            }
            s_thr_prefix = prefix | (s_meta[0] << sh);
        }
        __syncthreads();
        prefix = s_thr_prefix;
        above = s_meta[1];
    }

    const uint32_t thr_key = prefix;
    // Emit strictly-greater keys first, then fill exact-tie slots in ascending index order.
    if (tid == 0) s_meta[2] = 0u;
    __syncthreads();
    for (int32_t i = tid; i < n; i += 256) {
        const uint32_t k = s_ord[i];
        if (k > thr_key) {
            const uint32_t pos = atomicAdd(&s_meta[2], 1u);
            if (pos < static_cast<uint32_t>(top_groups)) {
                dst[pos] = StripCand{k, g_start + i};
            }
        }
    }
    __syncthreads();
    // Parallel exact ascending-index tie emission (replaces serial tid==0 8192-elem scan!).
    __shared__ uint32_t s_warp_eq[8];
    const int32_t warp_id = tid >> 5;
    const int32_t lane_id = tid & 31;
    const uint32_t lane_lt_mask = (lane_id == 0) ? 0u : ((1u << lane_id) - 1u);
    uint32_t pos = s_meta[2];
    for (int32_t base = 0; base < n && pos < static_cast<uint32_t>(top_groups); base += 256) {
        const int32_t i = base + tid;
        const bool is_eq = (i < n) && (s_ord[i] == thr_key);
        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane_id == 0) s_warp_eq[warp_id] = static_cast<uint32_t>(__popc(wmask));
        __syncthreads();
        uint32_t warp_off = 0u;
        uint32_t chunk_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t c = s_warp_eq[w];
            if (w < warp_id) warp_off += c;
            chunk_tot += c;
        }
        if (is_eq) {
            const uint32_t dst_idx = pos + warp_off + static_cast<uint32_t>(__popc(wmask & lane_lt_mask));
            if (dst_idx < static_cast<uint32_t>(top_groups)) {
                dst[dst_idx] = StripCand{thr_key, g_start + i};
            }
        }
        pos += chunk_tot;
        __syncthreads();
    }
    for (int32_t p_idx = static_cast<int32_t>(pos) + tid; p_idx < top_groups; p_idx += 256) {
        dst[p_idx] = StripCand{0u, -1};
    }
}

__global__ void __launch_bounds__(256) indexer_strip_topk_merge_kernel(
    const StripCand* __restrict__ cand_in,
    const int32_t* __restrict__ context_lens,
    int32_t* __restrict__ selected_groups,
    int32_t* __restrict__ token_indices,
    int32_t* __restrict__ num_selected_tokens,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t sparse_stride,
    int32_t dense_bypass_len,
    int32_t num_strips
) {
    const int32_t q = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t ctx_len = context_lens[q];
    const int32_t groups = ctx_len / compress_ratio;
    if (ctx_len <= dense_bypass_len || groups <= top_groups) {
        if (tid == 0) num_selected_tokens[q] = ctx_len;
        return;
    }

    const int32_t total_cand = num_strips * top_groups;
    const StripCand* cands = cand_in + static_cast<int64_t>(q) * total_cand;
    int32_t* seq_sel = selected_groups ? (selected_groups + static_cast<int64_t>(q) * top_groups) : nullptr;
    int32_t* seq_toks = token_indices + static_cast<int64_t>(q) * sparse_stride;

    __shared__ uint32_t s_hist[1024];
    __shared__ uint32_t s_meta[4];
    __shared__ uint32_t s_thr_prefix;

    if (tid == 0) {
        s_thr_prefix = 0u;
        s_meta[1] = 0u;
        s_meta[2] = 0u;
    }
    __syncthreads();

    uint32_t prefix = 0u;
    uint32_t above = 0u;
    const int32_t shifts[2] = {22, 12};
    const uint32_t pmask_arr[2] = {0u, 0xFFC00000u};

    for (int32_t pass = 0; pass < 2; ++pass) {
        const int32_t sh = shifts[pass];
        const uint32_t pm = pmask_arr[pass];
        for (int32_t i = tid; i < 1024; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int32_t i = tid; i < total_cand; i += 256) {
            const StripCand c = cands[i];
            if (c.idx >= 0 && (c.key & pm) == prefix) {
                atomicAdd(&s_hist[(c.key >> sh) & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = above;
            for (int32_t b = 1023; b >= 0; --b) {
                const uint32_t cnt = s_hist[b];
                if (acc + cnt >= static_cast<uint32_t>(top_groups)) {
                    s_meta[0] = static_cast<uint32_t>(b);
                    s_meta[1] = acc;
                    break;
                }
                acc += cnt;
            }
            s_thr_prefix = prefix | (s_meta[0] << sh);
        }
        __syncthreads();
        prefix = s_thr_prefix;
        above = s_meta[1];
    }

    // Final exact 12-bit pass (4 x 1024 sub-ranges) to resolve exact 32-bit threshold.
    uint32_t thr_key = prefix;
    uint32_t rem_k = static_cast<uint32_t>(top_groups) - above;
    for (int32_t sub = 3; sub >= 0; --sub) {
        const uint32_t sub_lo = static_cast<uint32_t>(sub) << 10;
        for (int32_t i = tid; i < 1024; i += 256) s_hist[i] = 0u;
        if (tid == 0) s_meta[3] = 0u;
        __syncthreads();
        for (int32_t i = tid; i < total_cand; i += 256) {
            const StripCand c = cands[i];
            if (c.idx >= 0 && (c.key & 0xFFFFF000u) == prefix) {
                const uint32_t lo = c.key & 0xFFFu;
                if (lo >= sub_lo && lo < sub_lo + 1024u) {
                    atomicAdd(&s_hist[lo - sub_lo], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            for (int32_t b = 1023; b >= 0; --b) {
                const uint32_t cnt = s_hist[b];
                if (acc + cnt >= rem_k) {
                    s_meta[0] = sub_lo + static_cast<uint32_t>(b);
                    s_meta[3] = 1u;
                    break;
                }
                acc += cnt;
            }
            if (s_meta[3] == 0u) s_meta[1] = above + acc;
        }
        __syncthreads();
        if (s_meta[3] != 0u) {
            thr_key = prefix | s_meta[0];
            break;
        }
        above = s_meta[1];
        rem_k = static_cast<uint32_t>(top_groups) - above;
    }

    // Gather strictly-greater keys first, then exact-tie candidates sorted ascending by group_idx.
    __shared__ int32_t s_out_idx[2048]; // supports top_groups <= 2048
    if (tid == 0) {
        s_meta[2] = 0u;
        s_meta[3] = 0u;
    }
    __syncthreads();
    for (int32_t i = tid; i < total_cand; i += 256) {
        const StripCand c = cands[i];
        if (c.idx >= 0 && c.key > thr_key) {
            const uint32_t pos = atomicAdd(&s_meta[2], 1u);
            if (pos < static_cast<uint32_t>(top_groups)) s_out_idx[pos] = c.idx;
        }
    }
    __syncthreads();
    const int32_t need_eq = top_groups - static_cast<int32_t>(s_meta[2]);
    if (need_eq > 0 && tid == 0) {
        // Ascending strip scan preserves exact ascending group_idx order within each strip;
        // collect ties then insert sorted.
        int32_t base = static_cast<int32_t>(s_meta[2]);
        for (int32_t s = 0; s < num_strips && base < top_groups; ++s) {
            const StripCand* sc = cands + static_cast<int64_t>(s) * top_groups;
            for (int32_t j = 0; j < top_groups && base < top_groups; ++j) {
                if (sc[j].idx >= 0 && sc[j].key == thr_key) {
                    s_out_idx[base++] = sc[j].idx;
                }
            }
        }
    }
    __syncthreads();

    // Expand selected groups into token_indices.
    for (int32_t i = tid; i < top_groups; i += 256) {
        const int32_t g = s_out_idx[i];
        if (seq_sel) seq_sel[i] = g;
        const int32_t t0 = i * compress_ratio;
        const int32_t g0 = g * compress_ratio;
        for (int32_t r = 0; r < compress_ratio; ++r) {
            seq_toks[t0 + r] = g0 + r;
        }
    }
    const int32_t tail_start = groups * compress_ratio;
    const int32_t tail_len = ctx_len - tail_start;
    for (int32_t r = tid; r < tail_len; r += 256) {
        seq_toks[top_groups * compress_ratio + r] = tail_start + r;
    }
    if (tid == 0) {
        num_selected_tokens[q] = top_groups * compress_ratio + tail_len;
    }
}
// ---------------------------------------------------------------------------
// Multi-CTA Parallel Radix Top-K Selection (small num_queries <= 16, large context)
// 100% bit-exact (descending score, ascending group_idx tie-breaking), CUDA-graph safe,
// dynamically sized to context_lens[q] at runtime even under a 1M static graph score_stride.
// ---------------------------------------------------------------------------

constexpr int32_t kMultiCtaMaxQueries = 16;
constexpr int32_t kMultiCtaMaxSplits = 64;
constexpr int32_t kMultiCtaHistBins = 4096;      // max global hist bins per query (pass 2 = 12-bit)
constexpr int32_t kMultiCtaHist0Bins = 1024;     // 10-bit top pass (4 KiB SMEM -> 4x less atomic/scan traffic)
constexpr int32_t kMultiCtaPass1Bins = 1024;     // 10-bit pass 1 (4 KiB SMEM)
constexpr int32_t kMultiCtaPass2Bins = 4096;     // 12-bit pass 2 (16 KiB SMEM, massive-tie only)
constexpr int32_t kMultiCtaMaxCand = 4096;       // 4096 * 8 B = 32 KiB SMEM in final CTA
constexpr int32_t kMultiCtaSmallDirectLimit = 4096;

enum MultiCtaState : uint32_t {
    kMcStateBypass = 0u,
    kMcStateSmallDirect = 1u,
    kMcStateNeedPass1 = 2u,
    kMcStateNeedPass2 = 3u,
    kMcStateDoneCoarse = 4u,         // key >= prefix (10-bit), total <= kMultiCtaMaxCand
    kMcStateDoneMid = 5u,            // key >= prefix (20-bit), total <= kMultiCtaMaxCand
    kMcStateDoneExact = 6u,          // key >= prefix (32-bit), total <= kMultiCtaMaxCand
    kMcStateDoneExactManyTies = 7u,  // key > prefix in cand (< 512), ties via per-slice counts
};

struct alignas(32) MultiCtaMeta {
    uint32_t state;
    uint32_t prefix;
    int32_t remaining;
    int32_t count_gt;
    int32_t count_eq;
    int32_t groups;
    int32_t g_per_cta;
    uint32_t pad;
};

struct MultiCtaWorkspacePtrs {
    uint32_t* g_hist;          // [kMultiCtaMaxQueries * kMultiCtaHistBins]
    uint32_t* g_cand_keys;     // [kMultiCtaMaxQueries * kMultiCtaMaxCand]
    int32_t* g_cand_idx;       // [kMultiCtaMaxQueries * kMultiCtaMaxCand]
    int32_t* g_slice_eq_cnt;   // [kMultiCtaMaxQueries * kMultiCtaMaxSplits]
    uint32_t* g_done;          // [kMultiCtaMaxQueries]
    uint32_t* g_cand_cnt;      // [kMultiCtaMaxQueries]
    MultiCtaMeta* g_meta;      // [kMultiCtaMaxQueries]
};

template <int32_t N>
__device__ __forceinline__ bool parallel_hist_find_and_zero(
    uint32_t* g_hist_q,
    int32_t rem,
    int32_t* s_warp_sums,
    int32_t& out_bin,
    int32_t& out_gt,
    int32_t& out_eq
) {
    static_assert(N == 4096 || N == 1024, "N must be 4096 or 1024");
    constexpr int32_t kPerThread = N / 256;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t b_hi = (N - 1) - tid * kPerThread;

    uint32_t local_c[kPerThread];
    uint32_t t_sum = 0u;
    #pragma unroll
    for (int32_t k = 0; k < kPerThread; ++k) {
        const int32_t b = b_hi - k;
        const uint32_t c = qsa_ptx::ld_global_cg_u32(g_hist_q + b);
        g_hist_q[b] = 0u;
        local_c[k] = c;
        t_sum += c;
    }

    uint32_t w_val = t_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_val, off);
        if (lane >= off) w_val += up;
    }
    if (lane == 31) s_warp_sums[warp] = static_cast<int32_t>(w_val);
    __syncthreads();

    if (warp == 0) {
        uint32_t v = (lane < 8) ? static_cast<uint32_t>(s_warp_sums[lane]) : 0u;
        const uint32_t orig = v;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if (lane >= off) v += up;
        }
        if (lane < 8) s_warp_sums[lane] = static_cast<int32_t>(v - orig);
    }
    __syncthreads();

    const uint32_t t_excl = static_cast<uint32_t>(s_warp_sums[warp]) + (w_val - t_sum);
    const uint32_t t_incl = t_excl + t_sum;
    const uint32_t urem = static_cast<uint32_t>(rem);
    if (t_excl < urem && t_incl >= urem) {
        uint32_t acc = t_excl;
        #pragma unroll
        for (int32_t k = 0; k < kPerThread; ++k) {
            const uint32_t c = local_c[k];
            if (acc + c >= urem) {
                out_bin = b_hi - k;
                out_gt = static_cast<int32_t>(acc);
                out_eq = static_cast<int32_t>(c);
                return true;
            }
            acc += c;
        }
    }
    return false;
}

__global__ void __launch_bounds__(256) indexer_select_mc_hist0_kernel(
    const float* __restrict__ scores_scratch,
    const int32_t* __restrict__ context_lens,
    MultiCtaWorkspacePtrs ws,
    int32_t score_stride,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len
) {
    qsa_ptx::pdl_wait();
    __shared__ alignas(16) uint32_t s_hist[kMultiCtaHist0Bins];
    __shared__ int32_t s_warp_sums[8];
    __shared__ int32_t s_is_last;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t num_splits = static_cast<int32_t>(gridDim.x);
    const int32_t q = static_cast<int32_t>(blockIdx.y);

    const int32_t ctx_len = context_lens[q];
    const int32_t groups = ctx_len / compress_ratio;
    if (ctx_len <= dense_bypass_len || groups <= top_groups) {
        if (split_id == 0 && tid == 0) {
            MultiCtaMeta m{};
            m.state = kMcStateBypass;
            m.groups = groups;
            ws.g_meta[q] = m;
        }
        qsa_ptx::pdl_trigger();
        return;
    }
    if (groups <= kMultiCtaSmallDirectLimit) {
        if (split_id == 0 && tid == 0) {
            MultiCtaMeta m{};
            m.state = kMcStateSmallDirect;
            m.groups = groups;
            ws.g_meta[q] = m;
        }
        qsa_ptx::pdl_trigger();
        return;
    }

    // Clamp minimum work per CTA to 1024 groups so 19K context activates only ~5 CTAs instead of 64,
    // avoiding global atomic/barrier contention while keeping all 64 CTAs active at 425K context.
    const int32_t raw_per_cta = ((groups + num_splits - 1) / num_splits + 3) & ~3;
    const int32_t g_per_cta = (raw_per_cta < 1024) ? 1024 : raw_per_cta;
    const int32_t active_splits = (groups + g_per_cta - 1) / g_per_cta;
    if (split_id >= active_splits) {
        qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t g_start = split_id * g_per_cta;
    const int32_t g_end = (g_start + g_per_cta < groups) ? (g_start + g_per_cta) : groups;
    uint32_t* g_hist_q = ws.g_hist + static_cast<int64_t>(q) * kMultiCtaHistBins;

    reinterpret_cast<uint4*>(s_hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    const float* seq_scores = scores_scratch + static_cast<int64_t>(q) * score_stride;
    const int32_t slice_len = g_end - g_start;
    if ((reinterpret_cast<uintptr_t>(seq_scores + g_start) & 15u) == 0u) {
        const int32_t n4 = slice_len >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(seq_scores + g_start);
        for (int32_t base4 = 0; base4 < n4; base4 += 256) {
            const int32_t i4 = base4 + tid;
            const bool ok = (i4 < n4);
            const float4 v = ok ? __ldg(sc4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            warp_hist_add_smem(s_hist, ok, float_to_ordered_u32(v.x) >> 22);
            warp_hist_add_smem(s_hist, ok, float_to_ordered_u32(v.y) >> 22);
            warp_hist_add_smem(s_hist, ok, float_to_ordered_u32(v.z) >> 22);
            warp_hist_add_smem(s_hist, ok, float_to_ordered_u32(v.w) >> 22);
        }
        const int32_t tail_base = g_start + (n4 << 2);
        if (tail_base < g_end) {
            const int32_t g = tail_base + tid;
            const bool ok = (g < g_end);
            const uint32_t bin = ok ? (float_to_ordered_u32(__ldg(seq_scores + g)) >> 22) : 0u;
            warp_hist_add_smem(s_hist, ok, bin);
        }
    } else {
        for (int32_t base = 0; base < slice_len; base += 256) {
            const int32_t g = g_start + base + tid;
            const bool ok = (g < g_end);
            const uint32_t bin = ok ? (float_to_ordered_u32(__ldg(seq_scores + g)) >> 22) : 0u;
            warp_hist_add_smem(s_hist, ok, bin);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int32_t b = tid; b < kMultiCtaHist0Bins; b += 256) {
        const uint32_t c = s_hist[b];
        if (c != 0u) {
            atomicAdd(g_hist_q + b, c);
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0) {
        s_is_last = (atomicAdd(&ws.g_done[q], 1u) == static_cast<uint32_t>(active_splits - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        __threadfence();
        int32_t chosen_bin = 0;
        int32_t out_gt = 0;
        int32_t out_eq = 0;
        if (parallel_hist_find_and_zero<kMultiCtaHist0Bins>(
                g_hist_q, top_groups, s_warp_sums, chosen_bin, out_gt, out_eq)) {
            MultiCtaMeta m{};
            m.prefix = static_cast<uint32_t>(chosen_bin) << 22;
            m.count_gt = out_gt;
            m.count_eq = out_eq;
            m.remaining = top_groups - out_gt;
            m.groups = groups;
            m.g_per_cta = g_per_cta;
            m.state = (out_gt + out_eq <= kMultiCtaMaxCand) ? kMcStateDoneCoarse : kMcStateNeedPass1;
            ws.g_meta[q] = m;
        }
        if (tid == 0) {
            ws.g_done[q] = 0u;
            ws.g_cand_cnt[q] = 0u;
        }
    }
    __syncthreads();
    qsa_ptx::pdl_trigger();
}

template <int PASS>
__global__ void __launch_bounds__(256) indexer_select_mc_hist_refine_kernel(
    const float* __restrict__ scores_scratch,
    MultiCtaWorkspacePtrs ws,
    int32_t score_stride
) {
    static_assert(PASS == 1 || PASS == 2, "PASS must be 1 or 2");
    qsa_ptx::pdl_wait();
    constexpr int32_t kBins = (PASS == 1) ? kMultiCtaPass1Bins : kMultiCtaPass2Bins;
    __shared__ alignas(16) uint32_t s_hist[kBins];
    __shared__ int32_t s_warp_sums[8];
    __shared__ int32_t s_is_last;

    const int32_t q = static_cast<int32_t>(blockIdx.y);
    const MultiCtaMeta meta = ws.g_meta[q];
    constexpr uint32_t kExpectedState = (PASS == 1) ? kMcStateNeedPass1 : kMcStateNeedPass2;
    if (meta.state != kExpectedState) {
        qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t groups = meta.groups;
    const int32_t g_per_cta = meta.g_per_cta;
    const int32_t active_splits = (groups + g_per_cta - 1) / g_per_cta;
    if (split_id >= active_splits) {
        qsa_ptx::pdl_trigger();
        return;
    }

    constexpr int kShift = (PASS == 1) ? 12 : 0;
    constexpr uint32_t kMask = (PASS == 1) ? 0xFFC00000u : 0xFFFFF000u;
    constexpr uint32_t kBinMask = static_cast<uint32_t>(kBins - 1);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t prefix = meta.prefix;
    const int32_t g_start = split_id * g_per_cta;
    const int32_t g_end = (g_start + g_per_cta < groups) ? (g_start + g_per_cta) : groups;
    uint32_t* g_hist_q = ws.g_hist + static_cast<int64_t>(q) * kMultiCtaHistBins;

    uint4* sh4 = reinterpret_cast<uint4*>(s_hist);
    #pragma unroll
    for (int k = 0; k < kBins / 1024; ++k) {
        sh4[tid + k * 256] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const float* seq_scores = scores_scratch + static_cast<int64_t>(q) * score_stride;
    const int32_t slice_len = g_end - g_start;
    auto push_val = [&](bool ok, float val) {
        const uint32_t key = ok ? float_to_ordered_u32(val) : 0u;
        const bool match = ok && ((key & kMask) == prefix);
        warp_hist_add_smem(s_hist, match, (key >> kShift) & kBinMask);
    };
    if ((reinterpret_cast<uintptr_t>(seq_scores + g_start) & 15u) == 0u) {
        const int32_t n4 = slice_len >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(seq_scores + g_start);
        for (int32_t base4 = 0; base4 < n4; base4 += 256) {
            const int32_t i4 = base4 + tid;
            const bool ok = (i4 < n4);
            const float4 v = ok ? __ldg(sc4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            push_val(ok, v.x);
            push_val(ok, v.y);
            push_val(ok, v.z);
            push_val(ok, v.w);
        }
        const int32_t tail_base = g_start + (n4 << 2);
        if (tail_base < g_end) {
            const int32_t g = tail_base + tid;
            const bool ok = (g < g_end);
            push_val(ok, ok ? __ldg(seq_scores + g) : 0.0f);
        }
    } else {
        for (int32_t base = 0; base < slice_len; base += 256) {
            const int32_t g = g_start + base + tid;
            const bool ok = (g < g_end);
            push_val(ok, ok ? __ldg(seq_scores + g) : 0.0f);
        }
    }
    __syncthreads();

    for (int32_t b = tid; b < kBins; b += 256) {
        const uint32_t c = s_hist[b];
        if (c != 0u) {
            atomicAdd(g_hist_q + b, c);
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0) {
        s_is_last = (atomicAdd(&ws.g_done[q], 1u) == static_cast<uint32_t>(active_splits - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        __threadfence();
        int32_t chosen_bin = 0;
        int32_t out_gt = 0;
        int32_t out_eq = 0;
        if (parallel_hist_find_and_zero<kBins>(
                g_hist_q, meta.remaining, s_warp_sums, chosen_bin, out_gt, out_eq)) {
            MultiCtaMeta m = meta;
            m.prefix = prefix | (static_cast<uint32_t>(chosen_bin) << kShift);
            m.count_gt = meta.count_gt + out_gt;
            m.count_eq = out_eq;
            m.remaining = meta.remaining - out_gt;
            const int32_t total_cand = m.count_gt + out_eq;
            if constexpr (PASS == 1) {
                m.state = (total_cand <= kMultiCtaMaxCand) ? kMcStateDoneMid : kMcStateNeedPass2;
            } else {
                m.state = (total_cand <= kMultiCtaMaxCand) ? kMcStateDoneExact : kMcStateDoneExactManyTies;
            }
            ws.g_meta[q] = m;
        }
        if (tid == 0) {
            ws.g_done[q] = 0u;
        }
    }
    __syncthreads();
    qsa_ptx::pdl_trigger();
}

__global__ void __launch_bounds__(256) indexer_select_mc_gather_kernel(
    const float* __restrict__ scores_scratch,
    MultiCtaWorkspacePtrs ws,
    int32_t score_stride
) {
    qsa_ptx::pdl_wait();
    __shared__ int32_t s_warp_sums[8];

    const int32_t q = static_cast<int32_t>(blockIdx.y);
    const MultiCtaMeta meta = ws.g_meta[q];
    const uint32_t state = meta.state;
    if (state == kMcStateBypass || state == kMcStateSmallDirect) {
        qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t groups = meta.groups;
    const int32_t g_per_cta = meta.g_per_cta;
    const int32_t active_splits = (groups + g_per_cta - 1) / g_per_cta;
    if (split_id >= active_splits) {
        qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t g_start = split_id * g_per_cta;
    const int32_t g_end = (g_start + g_per_cta < groups) ? (g_start + g_per_cta) : groups;
    const uint32_t prefix = meta.prefix;
    const bool many_ties = (state == kMcStateDoneExactManyTies);

    uint32_t* dst_keys = ws.g_cand_keys + static_cast<int64_t>(q) * kMultiCtaMaxCand;
    int32_t* dst_idx = ws.g_cand_idx + static_cast<int64_t>(q) * kMultiCtaMaxCand;
    uint32_t* cand_cnt = &ws.g_cand_cnt[q];

    auto warp_emit = [&](bool take, uint32_t key, int32_t g) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, take);
        if (mask == 0u) return;
        const int leader = __ffs(static_cast<int>(mask)) - 1;
        uint32_t base = 0u;
        if (lane == leader) {
            base = atomicAdd(cand_cnt, static_cast<uint32_t>(__popc(mask)));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (take) {
            const uint32_t lane_mask = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
            const uint32_t pos = base + static_cast<uint32_t>(__popc(mask & lane_mask));
            if (pos < static_cast<uint32_t>(kMultiCtaMaxCand)) {
                dst_keys[pos] = key;
                dst_idx[pos] = g;
            }
        }
    };

    int32_t local_eq = 0;
    const float* seq_scores = scores_scratch + static_cast<int64_t>(q) * score_stride;
    const int32_t slice_len = g_end - g_start;
    auto handle_elem = [&](bool ok, float val, int32_t g) {
        const uint32_t key = ok ? float_to_ordered_u32(val) : 0u;
        const bool take = ok && (many_ties ? (key > prefix) : (key >= prefix));
        if (many_ties && ok && key == prefix) {
            local_eq += 1;
        }
        warp_emit(take, key, g);
    };
    if ((reinterpret_cast<uintptr_t>(seq_scores + g_start) & 15u) == 0u) {
        const int32_t n4 = slice_len >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(seq_scores + g_start);
        for (int32_t base4 = 0; base4 < n4; base4 += 256) {
            const int32_t i4 = base4 + tid;
            const bool ok = (i4 < n4);
            const float4 v = ok ? __ldg(sc4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int32_t g0 = g_start + (i4 << 2);
            handle_elem(ok, v.x, g0 + 0);
            handle_elem(ok, v.y, g0 + 1);
            handle_elem(ok, v.z, g0 + 2);
            handle_elem(ok, v.w, g0 + 3);
        }
        const int32_t tail_base = g_start + (n4 << 2);
        if (tail_base < g_end) {
            const int32_t g = tail_base + tid;
            const bool ok = (g < g_end);
            handle_elem(ok, ok ? __ldg(seq_scores + g) : 0.0f, g);
        }
    } else {
        for (int32_t base = 0; base < slice_len; base += 256) {
            const int32_t g = g_start + base + tid;
            const bool ok = (g < g_end);
            handle_elem(ok, ok ? __ldg(seq_scores + g) : 0.0f, g);
        }
    }

    if (many_ties) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_eq += __shfl_xor_sync(0xFFFFFFFFu, local_eq, off);
        }
        if (lane == 0) s_warp_sums[warp] = local_eq;
        __syncthreads();
        if (tid == 0) {
            int32_t total = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total += s_warp_sums[w];
            ws.g_slice_eq_cnt[static_cast<int64_t>(q) * kMultiCtaMaxSplits + split_id] = total;
        }
    }
    __syncthreads();
    qsa_ptx::pdl_trigger();
}

__global__ void __launch_bounds__(256) indexer_select_mc_final_kernel(
    const float* __restrict__ scores_scratch,
    const int32_t* __restrict__ context_lens,
    MultiCtaWorkspacePtrs ws,
    int32_t* __restrict__ selected_groups,
    int32_t* __restrict__ token_indices,
    int32_t* __restrict__ num_selected_tokens,
    int32_t score_stride,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t sparse_stride,
    int32_t num_splits
) {
    qsa_ptx::pdl_wait();
    // Static SMEM: 32 KiB candidates + 4 KiB top-512 + 1 KiB hist + scalars = ~37.1 KiB <= 48 KiB.
    __shared__ uint32_t s_cand_keys[kMultiCtaMaxCand];
    __shared__ int32_t s_cand_idx[kMultiCtaMaxCand];
    __shared__ uint32_t s_keys[512];
    __shared__ int32_t s_idx[512];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t s_warp_sums[8];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_count_gt;
    __shared__ int32_t s_count_eq;
    __shared__ uint32_t s_gt_pos;
    __shared__ uint32_t s_eq_pos;
    __shared__ int32_t s_eq_written;
    __shared__ int32_t s_tile_eq_total;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t q = static_cast<int32_t>(blockIdx.x);
    const int32_t ctx_len = context_lens[q];
    const MultiCtaMeta meta = ws.g_meta[q];
    const uint32_t state = meta.state;

    if (state == kMcStateBypass) {
        if (tid == 0) {
            num_selected_tokens[q] = ctx_len;
        }
        qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t groups = meta.groups;
    const float* seq_scores = scores_scratch + static_cast<int64_t>(q) * score_stride;
    int32_t* seq_sel = selected_groups ? (selected_groups + static_cast<int64_t>(q) * top_groups) : nullptr;
    int32_t* seq_toks = token_indices + static_cast<int64_t>(q) * sparse_stride;

    auto warp_emit_smem = [&](bool take, uint32_t key, int32_t idx_val,
                              uint32_t* counter, uint32_t base_offset, uint32_t max_cap,
                              uint32_t* dst_k, int32_t* dst_i) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, take);
        if (mask == 0u) return;
        const int leader = __ffs(static_cast<int>(mask)) - 1;
        uint32_t base = 0u;
        if (lane == leader) {
            base = atomicAdd(counter, static_cast<uint32_t>(__popc(mask)));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (take) {
            const uint32_t lane_mask = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
            const uint32_t slot = base_offset + base + static_cast<uint32_t>(__popc(mask & lane_mask));
            if (slot < max_cap) {
                dst_k[slot] = key;
                dst_i[slot] = idx_val;
            }
        }
    };

    if (state == kMcStateDoneExactManyTies) {
        const int32_t raw_gt = static_cast<int32_t>(ws.g_cand_cnt[q]);
        const int32_t count_gt = (raw_gt < top_groups) ? raw_gt : top_groups;
        const uint32_t* src_keys = ws.g_cand_keys + static_cast<int64_t>(q) * kMultiCtaMaxCand;
        const int32_t* src_idx = ws.g_cand_idx + static_cast<int64_t>(q) * kMultiCtaMaxCand;
        for (int32_t i = tid; i < count_gt; i += 256) {
            s_keys[i] = src_keys[i];
            s_idx[i] = src_idx[i];
        }
        if (tid == 0) {
            s_eq_written = 0;
        }
        __syncthreads();

        const int32_t need_eq = top_groups - count_gt;
        const uint32_t threshold_key = meta.prefix;
        const int32_t g_per_cta = meta.g_per_cta;
        const int32_t active_splits = (groups + g_per_cta - 1) / g_per_cta;
        const int32_t scan_splits = (active_splits < num_splits) ? active_splits : num_splits;
        const int32_t* slice_counts = ws.g_slice_eq_cnt + static_cast<int64_t>(q) * kMultiCtaMaxSplits;

        for (int32_t s = 0; s < scan_splits; ++s) {
            if (s_eq_written >= need_eq) break;
            if (slice_counts[s] <= 0) continue;
            const int32_t g_start = s * g_per_cta;
            const int32_t g_end = (g_start + g_per_cta < groups) ? (g_start + g_per_cta) : groups;
            for (int32_t base = g_start; base < g_end; base += 256) {
                if (s_eq_written >= need_eq) break;
                const int32_t g = base + tid;
                const bool is_eq = (g < g_end) &&
                    (float_to_ordered_u32(__ldg(seq_scores + g)) == threshold_key);
                const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
                const int32_t warp_cnt = __popc(ballot);
                const uint32_t lane_mask = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
                const int32_t lane_off = __popc(ballot & lane_mask);
                if (lane == 0) s_warp_sums[warp] = warp_cnt;
                __syncthreads();
                if (tid == 0) {
                    int32_t running = 0;
                    #pragma unroll
                    for (int32_t w = 0; w < 8; ++w) {
                        const int32_t c = s_warp_sums[w];
                        s_warp_sums[w] = running;
                        running += c;
                    }
                    s_tile_eq_total = running;
                }
                __syncthreads();
                const int32_t eq_rank = s_eq_written + s_warp_sums[warp] + lane_off;
                if (is_eq && eq_rank < need_eq) {
                    const int32_t slot = count_gt + eq_rank;
                    s_keys[slot] = threshold_key;
                    s_idx[slot] = g;
                }
                __syncthreads();
                if (tid == 0) s_eq_written += s_tile_eq_total;
                __syncthreads();
            }
        }
    } else {
        int32_t gt_offset = 0;
        int32_t work_n = 0;
        int32_t work_k = top_groups;
        bool need_radix = true;

        if (state == kMcStateSmallDirect) {
            work_n = groups;
            if ((groups & 3) == 0 && ((reinterpret_cast<uintptr_t>(seq_scores) & 15u) == 0u)) {
                const int32_t g4_cnt = groups >> 2;
                const float4* sc4 = reinterpret_cast<const float4*>(seq_scores);
                for (int32_t g4 = tid; g4 < g4_cnt; g4 += 256) {
                    const float4 v = __ldg(sc4 + g4);
                    const int32_t base = g4 << 2;
                    s_cand_keys[base + 0] = float_to_ordered_u32(v.x);
                    s_cand_keys[base + 1] = float_to_ordered_u32(v.y);
                    s_cand_keys[base + 2] = float_to_ordered_u32(v.z);
                    s_cand_keys[base + 3] = float_to_ordered_u32(v.w);
                    s_cand_idx[base + 0] = base + 0;
                    s_cand_idx[base + 1] = base + 1;
                    s_cand_idx[base + 2] = base + 2;
                    s_cand_idx[base + 3] = base + 3;
                }
            } else {
                for (int32_t g = tid; g < groups; g += 256) {
                    s_cand_keys[g] = float_to_ordered_u32(__ldg(seq_scores + g));
                    s_cand_idx[g] = g;
                }
            }
            __syncthreads();
            if (work_n <= top_groups) {
                for (int32_t i = tid; i < work_n; i += 256) {
                    s_keys[i] = s_cand_keys[i];
                    s_idx[i] = s_cand_idx[i];
                }
                for (int32_t i = work_n + tid; i < top_groups; i += 256) {
                    s_keys[i] = 0u;
                    s_idx[i] = INT_MAX;
                }
                __syncthreads();
                need_radix = false;
            }
        } else {
            const int32_t raw_cnt = static_cast<int32_t>(ws.g_cand_cnt[q]);
            const int32_t cand_n = (raw_cnt < kMultiCtaMaxCand) ? raw_cnt : kMultiCtaMaxCand;
            const uint32_t* src_keys = ws.g_cand_keys + static_cast<int64_t>(q) * kMultiCtaMaxCand;
            const int32_t* src_idx = ws.g_cand_idx + static_cast<int64_t>(q) * kMultiCtaMaxCand;

            if (cand_n <= top_groups) {
                for (int32_t i = tid; i < cand_n; i += 256) {
                    s_keys[i] = src_keys[i];
                    s_idx[i] = src_idx[i];
                }
                for (int32_t i = cand_n + tid; i < top_groups; i += 256) {
                    s_keys[i] = 0u;
                    s_idx[i] = INT_MAX;
                }
                __syncthreads();
                need_radix = false;
            } else {
                // Fused global->SMEM coarse-bin partition:
                // Candidates strictly above meta.prefix go straight into s_keys/s_idx;
                // only candidates inside the boundary bin enter s_cand_keys/s_cand_idx for narrow radix!
                const uint32_t coarse_mask = (state == kMcStateDoneCoarse)
                    ? 0xFFC00000u
                    : ((state == kMcStateDoneMid) ? 0xFFFFF000u : 0xFFFFFFFFu);
                const uint32_t coarse_prefix = meta.prefix;
                if (tid == 0) {
                    s_gt_pos = 0u;
                    s_eq_pos = 0u;
                }
                __syncthreads();

                for (int32_t base = 0; base < cand_n; base += 256) {
                    const int32_t i = base + tid;
                    const bool ok = (i < cand_n);
                    const uint32_t key = ok ? src_keys[i] : 0u;
                    const int32_t g = ok ? src_idx[i] : 0;
                    const uint32_t masked = key & coarse_mask;
                    const bool is_gt = ok && (masked > coarse_prefix);
                    const bool is_eq = ok && (masked == coarse_prefix);
                    warp_emit_smem(is_gt, key, g, &s_gt_pos, 0u, static_cast<uint32_t>(top_groups), s_keys, s_idx);
                    warp_emit_smem(is_eq, key, g, &s_eq_pos, 0u, static_cast<uint32_t>(kMultiCtaMaxCand), s_cand_keys, s_cand_idx);
                }
                __syncthreads();

                gt_offset = static_cast<int32_t>(s_gt_pos);
                if (gt_offset > top_groups) gt_offset = top_groups;
                work_n = static_cast<int32_t>(s_eq_pos);
                if (work_n > kMultiCtaMaxCand) work_n = kMultiCtaMaxCand;
                work_k = top_groups - gt_offset;

                if (work_k <= 0) {
                    need_radix = false;
                } else if (work_n <= work_k) {
                    for (int32_t i = tid; i < work_n; i += 256) {
                        s_keys[gt_offset + i] = s_cand_keys[i];
                        s_idx[gt_offset + i] = s_cand_idx[i];
                    }
                    for (int32_t i = work_n + tid; i < work_k; i += 256) {
                        s_keys[gt_offset + i] = 0u;
                        s_idx[gt_offset + i] = INT_MAX;
                    }
                    __syncthreads();
                    need_radix = false;
                } else if (state == kMcStateDoneExact) {
                    // All work_n elements in s_cand_keys share exact 32-bit key meta.prefix -> direct index tie-break!
                    for (int32_t i = tid; i < work_n; i += 256) {
                        s_cand_keys[i] = ~static_cast<uint32_t>(s_cand_idx[i]);
                    }
                    __syncthreads();
                    smem_radix_select_u32_bits<0>(
                        s_cand_keys, work_n, work_k, 0u, s_hist, s_warp_sums,
                        s_prefix, s_remaining, s_count_gt, s_count_eq);
                    const uint32_t idx_thresh_ord = s_prefix;
                    if (tid == 0) s_eq_pos = 0u;
                    __syncthreads();
                    for (int32_t base = 0; base < work_n; base += 256) {
                        const int32_t i = base + tid;
                        const bool take = (i < work_n) && (s_cand_keys[i] >= idx_thresh_ord);
                        warp_emit_smem(
                            take, coarse_prefix, take ? s_cand_idx[i] : 0,
                            &s_eq_pos, static_cast<uint32_t>(gt_offset), static_cast<uint32_t>(top_groups),
                            s_keys, s_idx);
                    }
                    __syncthreads();
                    need_radix = false;
                }
            }
        }

        if (need_radix) {
            if (state == kMcStateSmallDirect) {
                smem_radix_select_u32_bits<0>(
                    s_cand_keys, work_n, work_k, 0u, s_hist, s_warp_sums,
                    s_prefix, s_remaining, s_count_gt, s_count_eq);
            } else if (state == kMcStateDoneCoarse) {
                smem_radix_select_u32_bits<1>(
                    s_cand_keys, work_n, work_k, meta.prefix, s_hist, s_warp_sums,
                    s_prefix, s_remaining, s_count_gt, s_count_eq);
            } else {
                smem_radix_select_u32_bits<2>(
                    s_cand_keys, work_n, work_k, meta.prefix, s_hist, s_warp_sums,
                    s_prefix, s_remaining, s_count_gt, s_count_eq);
            }

            const uint32_t threshold_key = s_prefix;
            const int32_t count_gt = s_count_gt;
            const int32_t count_eq = s_count_eq;
            const int32_t need_eq = work_k - count_gt;

            if (tid == 0) {
                s_gt_pos = 0u;
                s_eq_pos = 0u;
            }
            __syncthreads();

            if (count_eq <= need_eq) {
                // Early-exit or exact-fit: all elements with key >= threshold_key belong in top-k!
                for (int32_t base = 0; base < work_n; base += 256) {
                    const int32_t i = base + tid;
                    const bool ok = (i < work_n);
                    const uint32_t key = ok ? s_cand_keys[i] : 0u;
                    const bool take = ok && (key >= threshold_key);
                    warp_emit_smem(
                        take, key, take ? s_cand_idx[i] : 0,
                        &s_gt_pos, static_cast<uint32_t>(gt_offset), static_cast<uint32_t>(top_groups),
                        s_keys, s_idx);
                }
                __syncthreads();
            } else {
                // Exact 32-bit tie-breaking by smallest original group index (unique non-negative int32).
                for (int32_t base = 0; base < work_n; base += 256) {
                    const int32_t i = base + tid;
                    const bool ok = (i < work_n);
                    const uint32_t key = ok ? s_cand_keys[i] : 0u;
                    const bool is_gt = ok && (key > threshold_key);
                    warp_emit_smem(
                        is_gt, key, is_gt ? s_cand_idx[i] : 0,
                        &s_gt_pos, static_cast<uint32_t>(gt_offset), static_cast<uint32_t>(gt_offset + count_gt),
                        s_keys, s_idx);
                    if (ok) {
                        s_cand_keys[i] = (key == threshold_key)
                            ? ~static_cast<uint32_t>(s_cand_idx[i])
                            : 0u;
                    }
                }
                __syncthreads();

                smem_radix_select_u32_bits<0>(
                    s_cand_keys, work_n, need_eq, 0u, s_hist, s_warp_sums,
                    s_prefix, s_remaining, s_count_gt, s_count_eq);
                const uint32_t idx_thresh_ord = s_prefix;

                for (int32_t base = 0; base < work_n; base += 256) {
                    const int32_t i = base + tid;
                    const bool take = (i < work_n) && (s_cand_keys[i] >= idx_thresh_ord);
                    warp_emit_smem(
                        take, threshold_key, take ? s_cand_idx[i] : 0,
                        &s_eq_pos, static_cast<uint32_t>(gt_offset + count_gt), static_cast<uint32_t>(top_groups),
                        s_keys, s_idx);
                }
                __syncthreads();
            }
        }
    }

    int32_t p2 = 1;
    while (p2 < top_groups) p2 <<= 1;
    for (int32_t i = top_groups + tid; i < p2; i += 256) {
        s_keys[i] = 0u;
        s_idx[i] = INT_MAX;
    }
    __syncthreads();

    block_bitonic_sort_desc_u32_i32(s_keys, s_idx, p2);

    const int32_t total_sel_tokens = top_groups * compress_ratio;
    if (compress_ratio == 4 && ((reinterpret_cast<uintptr_t>(seq_toks) & 15u) == 0u)) {
        int4* seq_toks4 = reinterpret_cast<int4*>(seq_toks);
        for (int32_t j = tid; j < top_groups; j += 256) {
            const int32_t g = s_idx[j];
            if (seq_sel) seq_sel[j] = g;
            const int32_t base = g << 2;
            seq_toks4[j] = make_int4(base, base + 1, base + 2, base + 3);
        }
    } else {
        for (int32_t j = tid; j < top_groups; j += 256) {
            if (seq_sel) seq_sel[j] = s_idx[j];
        }
        for (int32_t idx = tid; idx < total_sel_tokens; idx += 256) {
            const int32_t j = idx / compress_ratio;
            const int32_t r = idx % compress_ratio;
            seq_toks[idx] = s_idx[j] * compress_ratio + r;
        }
    }
    const int32_t tail_start = groups * compress_ratio;
    for (int32_t p = tail_start + tid; p < ctx_len; p += 256) {
        seq_toks[total_sel_tokens + (p - tail_start)] = p;
    }
    if (tid == 0) {
        num_selected_tokens[q] = total_sel_tokens + (ctx_len - tail_start);
    }
    __syncthreads();
    qsa_ptx::pdl_trigger();
}
// ---------------------------------------------------------------------------
// Backward-Compatible Dense Causal GQA & Compression Tail Kernels
// ---------------------------------------------------------------------------

__global__ void gqa_causal_kernel(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate,
    uint16_t* out, int q_heads, int kv_heads, int q_len, int kv_len, int hd, float scale) {
    extern __shared__ float attention_scores[];
    __shared__ float scratch[8];
    const int qh = blockIdx.y;
    const int qi = blockIdx.x;
    const int kvh = qh / (q_heads / kv_heads);
    const int key_end = kv_len - q_len + qi + 1;
    const int64_t query_index = static_cast<int64_t>(q_heads * qi + qh) * hd;
    float max_score = -INFINITY;
    for (int p = 0; p < key_end; ++p) {
        float dot = 0.0f;
        const int64_t kv_base = (static_cast<int64_t>(p) * kv_heads + kvh) * hd;
        for (int j = threadIdx.x; j < hd; j += blockDim.x)
            dot = fmaf(qwen::bf16_to_f32(q[query_index + j]), qwen::bf16_to_f32(k[kv_base + j]), dot);
        dot = qwen::block_sum(dot, scratch) * scale;
        if (threadIdx.x == 0) attention_scores[p] = qwen::bf16_to_f32(qwen::f32_to_bf16(dot));
        __syncthreads();
        max_score = fmaxf(max_score, attention_scores[p]);
    }
    float denominator = 0.0f;
    for (int p = threadIdx.x; p < key_end; p += blockDim.x)
        denominator += expf(attention_scores[p] - max_score);
    denominator = qwen::block_sum(denominator, scratch);
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float sum = 0.0f;
        for (int p = 0; p < key_end; ++p) {
            const int64_t kv_base = (static_cast<int64_t>(p) * kv_heads + kvh) * hd;
            sum += expf(attention_scores[p] - max_score) * qwen::bf16_to_f32(v[kv_base + j]);
        }
        sum /= denominator;
        if (gate) sum *= qwen::sigmoid(qwen::bf16_to_f32(gate[query_index + j]));
        out[query_index + j] = qwen::f32_to_bf16(sum);
    }
}

__global__ void compute_compressed_bases_kernel(
    const int32_t* tail_len, const int32_t* cu, int32_t* output_counts,
    int sequences, int ratio, int base) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int running = base;
    for (int s = 0; s < sequences; ++s) {
        output_counts[s * 2 + 1] = running;
        const int prev_tail = tail_len[s];
        const int seq_tokens = cu[s + 1] - cu[s];
        if (prev_tail >= 0 && prev_tail < ratio && seq_tokens >= 0) {
            running += (prev_tail + seq_tokens) / ratio;
        }
    }
}

__global__ void prepare_compressed_with_base_kernel(
    const uint16_t* k_raw, const float* cos, const float* sin,
    const uint16_t* norm, float* tail_state, int32_t* tail_len,
    const int32_t* cu, uint16_t* k_comp, int32_t* output_counts,
    int sequences, int hd, int ratio, int max_groups, float eps) {
    __shared__ float scratch[8];
    const int seq = blockIdx.x;
    if (seq >= sequences) return;
    float* tail = tail_state + static_cast<int64_t>(seq) * (ratio - 1) * 3 * hd;
    int pending = tail_len[seq];
    const int seq_base = output_counts[seq * 2 + 1];
    if (pending < 0 || pending >= ratio) {
        if (threadIdx.x == 0) {
            tail_len[seq] = -1;
            output_counts[seq * 2] = 0;
        }
        return;
    }
    int produced = 0;
    for (int t = cu[seq]; t < cu[seq + 1]; ++t) {
        const int64_t tok_off = static_cast<int64_t>(t) * hd;
        if (pending < ratio - 1) {
            for (int j = threadIdx.x; j < hd; j += blockDim.x) {
                tail[(pending * 3) * hd + j] = qwen::bf16_to_f32(k_raw[tok_off + j]);
                tail[(pending * 3 + 1) * hd + j] = cos[tok_off + j];
                tail[(pending * 3 + 2) * hd + j] = sin[tok_off + j];
            }
            ++pending;
        } else {
            if (seq_base + produced >= max_groups) {
                if (threadIdx.x == 0) {
                    tail_len[seq] = -1;
                    output_counts[seq * 2] = produced;
                }
                return;
            }
            uint16_t* dest = k_comp + static_cast<int64_t>(seq_base + produced) * hd;
            float ss = 0.0f;
            for (int j = threadIdx.x; j < hd; j += blockDim.x) {
                float mean = 0.0f;
                for (int p = 0; p < ratio - 1; ++p) mean += tail[(p * 3) * hd + j];
                mean += qwen::bf16_to_f32(k_raw[tok_off + j]);
                mean = qwen::bf16_to_f32(qwen::f32_to_bf16(mean / ratio));
                ss = fmaf(mean, mean, ss);
            }
            ss = qwen::block_sum(ss, scratch);
            const float rstd = rsqrtf(ss / hd + eps);
            for (int j = threadIdx.x; j < hd; j += blockDim.x) {
                float mean = 0.0f;
                for (int p = 0; p < ratio - 1; ++p) mean += tail[(p * 3) * hd + j];
                mean += qwen::bf16_to_f32(k_raw[tok_off + j]);
                mean = qwen::bf16_to_f32(qwen::f32_to_bf16(mean / ratio));
                const bool rotary = j < 64;
                const int mate = (j + 32) % 64;
                float partner = 0.0f;
                if (rotary) {
                    for (int p = 0; p < ratio - 1; ++p) partner += tail[(p * 3) * hd + mate];
                    partner += qwen::bf16_to_f32(k_raw[tok_off + mate]);
                    partner = qwen::bf16_to_f32(qwen::f32_to_bf16(partner / ratio));
                }
                float value = qwen::bf16_to_f32(qwen::f32_to_bf16(mean * rstd * (1.0f + qwen::bf16_to_f32(norm[j]))));
                if (rotary) {
                    partner = qwen::bf16_to_f32(qwen::f32_to_bf16(partner * rstd * (1.0f + qwen::bf16_to_f32(norm[mate]))));
                    value = j < 32
                        ? value * tail[hd + j] - partner * tail[2 * hd + j]
                        : value * tail[hd + j] + partner * tail[2 * hd + j];
                }
                dest[j] = qwen::f32_to_bf16(value);
            }
            ++produced;
            pending = 0;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        tail_len[seq] = pending;
        output_counts[seq * 2] = produced;
    }
}

// ---------------------------------------------------------------------------
// Fused QSA Prep & Paged KV + Compressed Indexer-K Store
// ---------------------------------------------------------------------------

__device__ __forceinline__ float read_rope_val(
    const float* ptr,
    int32_t j,
    int32_t rotary_dim
) {
    const int32_t half = rotary_dim >> 1;
    return ptr[(j < half) ? j : (j - half)];
}

// ModelOpt A2: Register-only width-16 normalized Walsh-Hadamard Transform H_16.
// Symmetric orthogonal (H_16 * H_16^T = I_16, scale = 1/sqrt(16) = 0.25f), aligned
// with the exact 16-element NVFP4 micro-block boundary (head_dim % 32 == 0).
__device__ __forceinline__ float warp_hadamard16(float val, int32_t lane) {
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, val, off, 16);
        val = ((lane & off) == 0) ? (val + other) : (other - val);
    }
    return val * 0.25f;
}

__device__ __forceinline__ void warp_norm_and_leading_mrope(
    const uint16_t* __restrict__ src,
    const uint16_t* __restrict__ norm_w,
    const float* __restrict__ cos_row,
    const float* __restrict__ sin_row,
    uint16_t* __restrict__ dst,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t rope_stride,
    float epsilon,
    float* __restrict__ s_norm_buf,
    int32_t lane,
    bool rotate_h16 = false
) {
    float ss = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float v = qwen::bf16_to_f32(__ldg(src + d));
        ss = fmaf(v, v, ss);
    }
    ss = qsa_ptx::warp_sum(ss);
    const float rstd = rsqrtf(ss / static_cast<float>(head_dim) + epsilon);
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float v = qwen::bf16_to_f32(__ldg(src + d));
        const float w = 1.0f + qwen::bf16_to_f32(__ldg(norm_w + d));
        s_norm_buf[d] = qwen::bf16_to_f32(qwen::f32_to_bf16(v * rstd * w));
    }
    __syncwarp();
    const int32_t half = rotary_dim >> 1;
    const bool do_rot = rotate_h16 && ((head_dim & 31) == 0);
    for (int32_t d = lane; d < head_dim; d += 32) {
        float val = s_norm_buf[d];
        if (d < rotary_dim) {
            const int32_t mate = (d < half) ? (d + half) : (d - half);
            const float partner = s_norm_buf[mate];
            const int32_t r_idx = (rope_stride >= rotary_dim) ? d : (d < half ? d : d - half);
            const float c = __ldg(cos_row + r_idx);
            const float s = __ldg(sin_row + r_idx);
            val = (d < half) ? (val * c - partner * s) : (val * c + partner * s);
        }
        if (do_rot) {
            val = warp_hadamard16(val, lane);
        }
        dst[d] = qwen::f32_to_bf16(val);
    }
}

// ---------------------------------------------------------------------------
// NVFP4 (E2M1 + Block-16 FP8 E4M3 Scale) Helpers for Pool A KV Cache
// Layout per [head_dim] row:
//   bytes [0 .. head_dim/2): packed E2M1 nibbles (lo = even elem, hi = odd elem)
//   bytes [head_dim/2 .. head_dim/2 + head_dim/16): uint8_t E4M3 scale per 16 elems
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ int32_t nvfp4_row_bytes(int32_t head_dim) {
    return (head_dim >> 1) + (head_dim >> 4);
}

// FP8 KV (E4M3 codes + inline F32 scale) layout per [head_dim] row (Sprint 35.2):
//   bytes [0 .. head_dim): uint8_t E4M3FN codes (one per element, RN saturating)
//   bytes [head_dim .. head_dim+4): F32 scale = amax(|row|) / 448 (0 when amax == 0)
//   bytes [head_dim+4 .. align16(head_dim+4)): zero padding
// The 16-byte-aligned stride keeps every row (and cp.async-16 chunk) aligned.
__host__ __device__ __forceinline__ int32_t fp8kv_row_bytes(int32_t head_dim) {
    return (head_dim + 19) & ~15;
}

template <int32_t D_HEAD>
constexpr int32_t fp8kv_row_bytes_c() {
    return (D_HEAD + 19) & ~15;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    if (!(x == x)) return 0u; // NaN -> code 0 (decodes to 0, mirrors qsa_fp8_e4m3_to_f32)
    const uint8_t sign = static_cast<uint8_t>((__float_as_uint(x) >> 24) & 0x80u);
#if defined(SM120_ATTN_HAS_CUDA_FP8)
    const uint8_t enc = static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
    return ((enc & 0x7Fu) == 0x7Fu) ? static_cast<uint8_t>(sign | 0x7Eu) : enc;
#else
    float a = fabsf(x);
    if (a == 0.0f) return sign;
    if (a > 448.0f) a = 448.0f; // saturate to the largest finite E4M3FN value
    int e = 0;
    const float m = frexpf(a, &e); // a = m * 2^e, m in [0.5, 1)
    int biased = e + 6; // unbiased exponent is e - 1; E4M3 bias is 7
    if (biased >= 1) {
        int mant = __float2int_rn((2.0f * m - 1.0f) * 8.0f);
        if (mant >= 8) { mant = 0; ++biased; }
        int code = (biased << 3) | (mant & 7);
        if (code > 0x7E) code = 0x7E;
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(code));
    }
    int code = __float2int_rn(a * 512.0f); // subnormal step is 2^-9
    if (code > 0x7E) code = 0x7E;
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(code));
#endif
}

__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kLut[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ uint8_t f32_to_fp4_e2m1(float x) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint8_t mag;
    if (a <= 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a <= 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a <= 5.0f) mag = 6u;
    else mag = 7u;
    return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_scale(float s) {
    if (!(s > 0.0f)) return 0u;
    const float clamped = fminf(s, 448.0f);
#if defined(SM120_ATTN_HAS_CUDA_FP8)
    const uint8_t enc = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
    return (enc == 0u) ? 1u : ((enc == 0x7Fu) ? 0x7Eu : enc);
#else
    if (clamped < 0.015625f) {
        int m = __float2int_rn(clamped * 512.0f);
        m = max(1, min(7, m));
        return static_cast<uint8_t>(m);
    }
    int exp_unbiased = static_cast<int>(floorf(log2f(clamped)));
    int exp_biased = max(1, min(15, exp_unbiased + 7));
    const float step = ldexpf(1.0f, exp_biased - 7);
    int mant = __float2int_rn((clamped / step - 1.0f) * 8.0f);
    if (mant >= 8) {
        if (exp_biased == 15) mant = 6;
        else { ++exp_biased; mant = 0; }
    }
    if (exp_biased == 15 && mant >= 7) mant = 6;
    return static_cast<uint8_t>((exp_biased << 3) | (mant & 7));
#endif
}

__device__ __forceinline__ void warp_pack_val_nvfp4(
    float val,
    int32_t d,
    int32_t head_dim,
    uint8_t* __restrict__ dst_row,
    int32_t lane
) {
    float local_abs = fabsf(val);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        local_abs = fmaxf(local_abs, __shfl_xor_sync(0xFFFFFFFFu, local_abs, off, 16));
    }
    const uint8_t scale_u8 = f32_to_fp8_e4m3_scale(local_abs * (1.0f / 6.0f));
    const float scale_f = (scale_u8 != 0u) ? qwen::fp8_e4m3_to_f32(scale_u8) : 0.0f;
    const uint8_t nib = (scale_f > 0.0f) ? f32_to_fp4_e2m1(val / scale_f) : 0u;
    const uint32_t partner_nib = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(nib), 1, 16);
    if ((lane & 1) == 0) {
        dst_row[d >> 1] = static_cast<uint8_t>((nib & 0xFu) | ((partner_nib & 0xFu) << 4));
    }
    if ((lane & 15) == 0) {
        dst_row[(head_dim >> 1) + (d >> 4)] = scale_u8;
    }
}

__device__ __forceinline__ void warp_norm_mrope_pack_nvfp4(
    const uint16_t* __restrict__ src,
    const uint16_t* __restrict__ norm_w,
    const float* __restrict__ cos_row,
    const float* __restrict__ sin_row,
    uint8_t* __restrict__ dst_row,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t rope_stride,
    float epsilon,
    float* __restrict__ s_norm_buf,
    int32_t lane,
    bool rotate_h16 = false
) {
    float ss = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float v = qwen::bf16_to_f32(__ldg(src + d));
        ss = fmaf(v, v, ss);
    }
    ss = qsa_ptx::warp_sum(ss);
    const float rstd = rsqrtf(ss / static_cast<float>(head_dim) + epsilon);
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float v = qwen::bf16_to_f32(__ldg(src + d));
        const float w = 1.0f + qwen::bf16_to_f32(__ldg(norm_w + d));
        s_norm_buf[d] = qwen::bf16_to_f32(qwen::f32_to_bf16(v * rstd * w));
    }
    __syncwarp();
    const int32_t half = rotary_dim >> 1;
    const bool do_rot = rotate_h16 && ((head_dim & 31) == 0);
    for (int32_t d = lane; d < head_dim; d += 32) {
        float val = s_norm_buf[d];
        if (d < rotary_dim) {
            const int32_t mate = (d < half) ? (d + half) : (d - half);
            const float partner = s_norm_buf[mate];
            const int32_t r_idx = (rope_stride >= rotary_dim) ? d : (d < half ? d : d - half);
            const float c = __ldg(cos_row + r_idx);
            const float s = __ldg(sin_row + r_idx);
            val = (d < half) ? (val * c - partner * s) : (val * c + partner * s);
        }
        if (do_rot) {
            val = warp_hadamard16(val, lane);
        }
        warp_pack_val_nvfp4(val, d, head_dim, dst_row, lane);
    }
}

__device__ __forceinline__ void warp_pack_bf16_row_nvfp4(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ dst_row,
    int32_t head_dim,
    int32_t lane
) {
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float val = qwen::bf16_to_f32(__ldg(src + d));
        warp_pack_val_nvfp4(val, d, head_dim, dst_row, lane);
    }
}

__device__ __forceinline__ float warp_reduce_amax_fp8kv(float local) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local = fmaxf(local, __shfl_xor_sync(0xFFFFFFFFu, local, off, 32));
    }
    return local;
}

__device__ __forceinline__ void warp_norm_mrope_pack_fp8kv(
    const uint16_t* __restrict__ src,
    const uint16_t* __restrict__ norm_w,
    const float* __restrict__ cos_row,
    const float* __restrict__ sin_row,
    uint8_t* __restrict__ dst_row,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t rope_stride,
    float epsilon,
    float* __restrict__ s_norm_buf,
    int32_t lane
) {
    float ss = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float v = qwen::bf16_to_f32(__ldg(src + d));
        ss = fmaf(v, v, ss);
    }
    ss = qsa_ptx::warp_sum(ss);
    const float rstd = rsqrtf(ss / static_cast<float>(head_dim) + epsilon);
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float v = qwen::bf16_to_f32(__ldg(src + d));
        const float w = 1.0f + qwen::bf16_to_f32(__ldg(norm_w + d));
        s_norm_buf[d] = qwen::bf16_to_f32(qwen::f32_to_bf16(v * rstd * w));
    }
    __syncwarp();
    const int32_t half = rotary_dim >> 1;
    const int32_t row_bytes = fp8kv_row_bytes(head_dim);
    // Pass 1: amax over post-norm + MRoPE values. Values are recomputed rather
    // than stored back into s_norm_buf: a lane's MRoPE mate may still need the
    // pre-RoPE staged value owned by another lane.
    float local_amax = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        float val = s_norm_buf[d];
        if (d < rotary_dim) {
            const int32_t mate = (d < half) ? (d + half) : (d - half);
            const float partner = s_norm_buf[mate];
            const int32_t r_idx = (rope_stride >= rotary_dim) ? d : (d < half ? d : d - half);
            const float c = __ldg(cos_row + r_idx);
            const float s = __ldg(sin_row + r_idx);
            val = (d < half) ? (val * c - partner * s) : (val * c + partner * s);
        }
        local_amax = fmaxf(local_amax, fabsf(val));
    }
    const float amax = warp_reduce_amax_fp8kv(local_amax);
    const float scale = amax * (1.0f / 448.0f); // zero amax -> zero scale, zero codes
    // Pass 2: encode the recomputed post-norm + MRoPE values.
    for (int32_t d = lane; d < head_dim; d += 32) {
        float val = s_norm_buf[d];
        if (d < rotary_dim) {
            const int32_t mate = (d < half) ? (d + half) : (d - half);
            const float partner = s_norm_buf[mate];
            const int32_t r_idx = (rope_stride >= rotary_dim) ? d : (d < half ? d : d - half);
            const float c = __ldg(cos_row + r_idx);
            const float s = __ldg(sin_row + r_idx);
            val = (d < half) ? (val * c - partner * s) : (val * c + partner * s);
        }
        dst_row[d] = (scale > 0.0f) ? f32_to_fp8_e4m3(val / scale) : 0u;
    }
    if (lane == 0) {
        *reinterpret_cast<float*>(dst_row + head_dim) = scale;
    }
    for (int32_t i = lane; i < row_bytes - head_dim - 4; i += 32) {
        dst_row[head_dim + 4 + i] = 0u;
    }
}

__device__ __forceinline__ void warp_pack_bf16_row_fp8kv(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ dst_row,
    int32_t head_dim,
    int32_t lane
) {
    float local_amax = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        local_amax = fmaxf(local_amax, fabsf(qwen::bf16_to_f32(__ldg(src + d))));
    }
    const float amax = warp_reduce_amax_fp8kv(local_amax);
    const float scale = amax * (1.0f / 448.0f); // zero amax -> zero scale, zero codes
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float val = qwen::bf16_to_f32(__ldg(src + d));
        dst_row[d] = (scale > 0.0f) ? f32_to_fp8_e4m3(val / scale) : 0u;
    }
    if (lane == 0) {
        *reinterpret_cast<float*>(dst_row + head_dim) = scale;
    }
    const int32_t row_bytes = fp8kv_row_bytes(head_dim);
    for (int32_t i = lane; i < row_bytes - head_dim - 4; i += 32) {
        dst_row[head_dim + 4 + i] = 0u;
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__))
#  define QSA_NVFP4_SM120A_HW 1
#else
#  define QSA_NVFP4_SM120A_HW 0
#endif

__device__ __forceinline__ float qsa_fp8_e4m3_to_f32(uint8_t b) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#elif defined(__CUDA_ARCH__)
    const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t em = static_cast<uint32_t>(b & 0x7Fu);
    const bool is_sub = (em < 8u);
    const uint32_t adj = is_sub ? (em + 0x3C8u) : (em + 0x3C0u);
    float v = __uint_as_float(s | (adj << 20));
    if (is_sub) v -= __uint_as_float(s | 0x3C800000u);
    return (em == 0x7Fu) ? 0.0f : v;
#else
    return qwen::fp8_e4m3_to_f32(b);
#endif
}

__device__ __forceinline__ __half qsa_fp8_e4m3_to_f16(uint8_t b) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if ((b & 0x7Fu) == 0x7Fu) return __float2half(0.0f);
    return static_cast<__half>(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#else
    return __float2half(qsa_fp8_e4m3_to_f32(b));
#endif
}

// Branchless bit-parallel E2M1 pair decode -> packed BF16x2 (lo nibble in [15:0], hi in [31:16]).
__device__ __forceinline__ uint32_t qsa_e2m1_nibbles_to_bf16x2(uint32_t v_pair) {
    const uint32_t sign = (v_pair & 0x00080008u) << 12;
    const uint32_t m3 = v_pair & 0x00070007u;
    const uint32_t nz8 = (m3 + 0x00070007u) & 0x00080008u;
    const uint32_t ge2_8 = ((m3 & 0x00060006u) + 0x00060006u) & 0x00080008u;
    const uint32_t base = (nz8 << 11) - (nz8 << 5);
    const uint32_t mant = (m3 & (0x00060006u | (ge2_8 >> 3))) << 6;
    return sign | (base + mant);
}

struct QsaFp4Scale {
#if QSA_NVFP4_SM120A_HW
    __half2 h2;
#else
    float f;
#endif
};

__device__ __forceinline__ QsaFp4Scale qsa_decode_fp4_scale(uint8_t sc_u8) {
    QsaFp4Scale s;
#if QSA_NVFP4_SM120A_HW
    s.h2 = __half2half2(qsa_fp8_e4m3_to_f16(sc_u8));
#else
    s.f = qsa_fp8_e4m3_to_f32(sc_u8);
#endif
    return s;
}

// Decode 2 packed FP4 bytes (4 E2M1 nibbles) with a shared E4M3 scale -> 2 BF16x2 words.
// On SM120a, cvt.rn.f16x2.e2m1x2 + __hmul2 is 100% bit-exact (E2M1*E4M3 has <= 6 mantissa bits,
// completely inside FP16 normal range [2^-10, 2688] << [2^-14, 65504]).
__device__ __forceinline__ void qsa_e2m1_2bytes_scaled_to_bf16x2(
    uint8_t b0,
    uint8_t b1,
    QsaFp4Scale sc,
    uint32_t& out0,
    uint32_t& out1
) {
#if QSA_NVFP4_SM120A_HW
    uint32_t h0, h1;
    const uint16_t p16 = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
    asm("{\n"
        "  .reg .b8 x0, x1;\n"
        "  mov.b16 {x0, x1}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, x0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, x1;\n"
        "}\n"
        : "=r"(h0), "=r"(h1)
        : "h"(p16));
    const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc.h2);
    const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc.h2);
    const float2 f0 = __half22float2(v0);
    const float2 f1 = __half22float2(v1);
    out0 = qsa_ptx::pack_bf16x2(f0.x, f0.y);
    out1 = qsa_ptx::pack_bf16x2(f1.x, f1.y);
#else
    const uint32_t vp0 = (static_cast<uint32_t>(b0) & 0x0Fu) | ((static_cast<uint32_t>(b0) & 0xF0u) << 12);
    const uint32_t vp1 = (static_cast<uint32_t>(b1) & 0x0Fu) | ((static_cast<uint32_t>(b1) & 0xF0u) << 12);
    const uint32_t bf0 = qsa_e2m1_nibbles_to_bf16x2(vp0);
    const uint32_t bf1 = qsa_e2m1_nibbles_to_bf16x2(vp1);
    out0 = qsa_ptx::pack_bf16x2(__uint_as_float(bf0 << 16) * sc.f, __uint_as_float(bf0 & 0xFFFF0000u) * sc.f);
    out1 = qsa_ptx::pack_bf16x2(__uint_as_float(bf1 << 16) * sc.f, __uint_as_float(bf1 & 0xFFFF0000u) * sc.f);
#endif
}

// Decode 2 packed FP4 bytes with 2 independent E4M3 scales -> 2 BF16x2 words (for PV row pairs).
__device__ __forceinline__ void qsa_e2m1_2bytes_2scales_to_bf16x2(
    uint8_t b0,
    uint8_t b1,
    QsaFp4Scale sc0,
    QsaFp4Scale sc1,
    uint32_t& out0,
    uint32_t& out1
) {
#if QSA_NVFP4_SM120A_HW
    uint32_t h0, h1;
    const uint16_t p16 = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
    asm("{\n"
        "  .reg .b8 x0, x1;\n"
        "  mov.b16 {x0, x1}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, x0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, x1;\n"
        "}\n"
        : "=r"(h0), "=r"(h1)
        : "h"(p16));
    const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc0.h2);
    const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc1.h2);
    const float2 f0 = __half22float2(v0);
    const float2 f1 = __half22float2(v1);
    out0 = qsa_ptx::pack_bf16x2(f0.x, f0.y);
    out1 = qsa_ptx::pack_bf16x2(f1.x, f1.y);
#else
    const uint32_t vp0 = (static_cast<uint32_t>(b0) & 0x0Fu) | ((static_cast<uint32_t>(b0) & 0xF0u) << 12);
    const uint32_t vp1 = (static_cast<uint32_t>(b1) & 0x0Fu) | ((static_cast<uint32_t>(b1) & 0xF0u) << 12);
    const uint32_t bf0 = qsa_e2m1_nibbles_to_bf16x2(vp0);
    const uint32_t bf1 = qsa_e2m1_nibbles_to_bf16x2(vp1);
    out0 = qsa_ptx::pack_bf16x2(__uint_as_float(bf0 << 16) * sc0.f, __uint_as_float(bf0 & 0xFFFF0000u) * sc0.f);
    out1 = qsa_ptx::pack_bf16x2(__uint_as_float(bf1 << 16) * sc1.f, __uint_as_float(bf1 & 0xFFFF0000u) * sc1.f);
#endif
}

// Decode 4 packed FP4 bytes (8 E2M1 nibbles) -> 8 unscaled floats.
__device__ __forceinline__ void qsa_e2m1_x8_to_f32x8(uint32_t word4, float (&out)[8]) {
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
    const uint32_t b0 = qsa_e2m1_nibbles_to_bf16x2(p0);
    const uint32_t b1 = qsa_e2m1_nibbles_to_bf16x2(p1);
    const uint32_t b2 = qsa_e2m1_nibbles_to_bf16x2(p2);
    const uint32_t b3 = qsa_e2m1_nibbles_to_bf16x2(p3);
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

__device__ __forceinline__ void qsa_e2m1_x4_to_f32x4(uint16_t word2, float (&out)[4]) {
#if QSA_NVFP4_SM120A_HW
    uint32_t h0, h1;
    asm("{\n"
        "  .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "}\n"
        : "=r"(h0), "=r"(h1)
        : "h"(word2));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
#else
    const uint32_t w = static_cast<uint32_t>(word2);
    const uint32_t p0 = (w & 0x000Fu) | ((w & 0x00F0u) << 12);
    const uint32_t p1 = ((w >> 8) & 0x000Fu) | ((w & 0xF000u) << 4);
    const uint32_t b0 = qsa_e2m1_nibbles_to_bf16x2(p0);
    const uint32_t b1 = qsa_e2m1_nibbles_to_bf16x2(p1);
    out[0] = __uint_as_float(b0 << 16);
    out[1] = __uint_as_float(b0 & 0xFFFF0000u);
    out[2] = __uint_as_float(b1 << 16);
    out[3] = __uint_as_float(b1 & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ void qsa_e2m1_x2_to_f32x2(uint8_t byte1, float (&out)[2]) {
#if QSA_NVFP4_SM120A_HW
    uint32_t h0;
    const uint16_t p16 = static_cast<uint16_t>(byte1);
    asm("{\n"
        "  .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}\n"
        : "=r"(h0)
        : "h"(p16));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    out[0] = f0.x; out[1] = f0.y;
#else
    const uint32_t p0 = (static_cast<uint32_t>(byte1) & 0x0Fu) | ((static_cast<uint32_t>(byte1) & 0xF0u) << 12);
    const uint32_t b0 = qsa_e2m1_nibbles_to_bf16x2(p0);
    out[0] = __uint_as_float(b0 << 16);
    out[1] = __uint_as_float(b0 & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ void dequant_nvfp4_8_to_bf16(
    const uint8_t* __restrict__ row_fp4,
    int32_t c,
    int32_t head_dim,
    uint16_t* __restrict__ dst8
) {
    const uint8_t* p = row_fp4 + (c >> 1);
    const uint32_t packed = ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)
        ? __ldg(reinterpret_cast<const uint32_t*>(p))
        : (static_cast<uint32_t>(__ldg(p + 0)) |
           (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(p + 3)) << 24));
    const uint8_t sc_u8 = __ldg(row_fp4 + (head_dim >> 1) + (c >> 4));
    uint32_t out_w[4];
#if QSA_NVFP4_SM120A_HW
    const __half2 sc_h2 = __half2half2(qsa_fp8_e4m3_to_f16(sc_u8));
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
        : "r"(packed));
    const float2 f0 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h0), sc_h2));
    const float2 f1 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h1), sc_h2));
    const float2 f2 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h2), sc_h2));
    const float2 f3 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h3), sc_h2));
    out_w[0] = qsa_ptx::pack_bf16x2(f0.x, f0.y);
    out_w[1] = qsa_ptx::pack_bf16x2(f1.x, f1.y);
    out_w[2] = qsa_ptx::pack_bf16x2(f2.x, f2.y);
    out_w[3] = qsa_ptx::pack_bf16x2(f3.x, f3.y);
#else
    const float sc = qsa_fp8_e4m3_to_f32(sc_u8);
    float f[8];
    qsa_e2m1_x8_to_f32x8(packed, f);
    out_w[0] = qsa_ptx::pack_bf16x2(f[0] * sc, f[1] * sc);
    out_w[1] = qsa_ptx::pack_bf16x2(f[2] * sc, f[3] * sc);
    out_w[2] = qsa_ptx::pack_bf16x2(f[4] * sc, f[5] * sc);
    out_w[3] = qsa_ptx::pack_bf16x2(f[6] * sc, f[7] * sc);
#endif
    if ((reinterpret_cast<uintptr_t>(dst8) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(dst8) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    } else {
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst_u32[i] = out_w[i];
    }
}

__device__ __forceinline__ float dequant_nvfp4_elem(
    const uint8_t* __restrict__ row_fp4,
    int32_t d,
    int32_t head_dim
) {
    const uint8_t b = __ldg(row_fp4 + (d >> 1));
    const uint8_t nib = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
    const float sc = qsa_fp8_e4m3_to_f32(__ldg(row_fp4 + (head_dim >> 1) + (d >> 4)));
    return fp4_e2m1_to_f32(nib) * sc;
}

// ---------------------------------------------------------------------------
// FP8 KV decode helpers (see layout at fp8kv_row_bytes). The F32 scale sits at
// row + head_dim; code 0x7F (NaN) is never emitted by the encoder and decodes
// to 0, mirroring qsa_fp8_e4m3_to_f32. Scales multiply in F32 so every reader
// (dense prefill, sparse TC/SIMT, split-KV decode) yields identical values.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float dequant_fp8kv_row_scale(
    const uint8_t* __restrict__ row_fp8,
    int32_t head_dim
) {
    return __ldg(reinterpret_cast<const float*>(row_fp8 + head_dim));
}

// Decode 2 FP8 codes (packed lo byte = first element) -> 2 unscaled floats.
__device__ __forceinline__ void qsa_fp8x2_to_f32x2(uint16_t packed2, float (&out)[2]) {
#if defined(SM120_ATTN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(packed2, __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    out[0] = ((packed2 & 0x007Fu) == 0x007Fu) ? 0.0f : f.x;
    out[1] = ((packed2 & 0x7F00u) == 0x7F00u) ? 0.0f : f.y;
#else
    out[0] = qsa_fp8_e4m3_to_f32(static_cast<uint8_t>(packed2 & 0xFFu));
    out[1] = qsa_fp8_e4m3_to_f32(static_cast<uint8_t>((packed2 >> 8) & 0xFFu));
#endif
}

// Decode 4 packed FP8 codes -> 4 unscaled floats.
__device__ __forceinline__ void qsa_fp8x4_to_f32x4(uint32_t packed4, float (&out)[4]) {
    float p0[2], p1[2];
    qsa_fp8x2_to_f32x2(static_cast<uint16_t>(packed4 & 0xFFFFu), p0);
    qsa_fp8x2_to_f32x2(static_cast<uint16_t>(packed4 >> 16), p1);
    out[0] = p0[0]; out[1] = p0[1];
    out[2] = p1[0]; out[3] = p1[1];
}

// Decode 8 packed FP8 codes -> 8 unscaled floats.
__device__ __forceinline__ void qsa_fp8x8_to_f32x8(uint2 packed8, float (&out)[8]) {
    float p0[4], p1[4];
    qsa_fp8x4_to_f32x4(packed8.x, p0);
    qsa_fp8x4_to_f32x4(packed8.y, p1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { out[i] = p0[i]; out[i + 4] = p1[i]; }
}

// Decode 2 consecutive FP8 codes with the shared F32 row scale -> one BF16x2 word.
__device__ __forceinline__ void qsa_fp8_2codes_scaled_to_bf16x2(
    uint8_t c0,
    uint8_t c1,
    float scale,
    uint32_t& out
) {
    float f[2];
    qsa_fp8x2_to_f32x2(
        static_cast<uint16_t>(c0) | (static_cast<uint16_t>(c1) << 8), f);
    out = qsa_ptx::pack_bf16x2(f[0] * scale, f[1] * scale);
}

// Decode 2 FP8 codes from each of 2 rows with independent F32 scales -> 2 BF16x2 words
// (for PV row pairs, mirroring qsa_e2m1_2bytes_2scales_to_bf16x2).
__device__ __forceinline__ void qsa_fp8_2codes_2scales_to_bf16x2(
    uint8_t ca0,
    uint8_t ca1,
    uint8_t cb0,
    uint8_t cb1,
    float sca,
    float scb,
    uint32_t& outa,
    uint32_t& outb
) {
    qsa_fp8_2codes_scaled_to_bf16x2(ca0, ca1, sca, outa);
    qsa_fp8_2codes_scaled_to_bf16x2(cb0, cb1, scb, outb);
}

__device__ __forceinline__ void dequant_fp8kv_8_to_bf16(
    const uint8_t* __restrict__ row_fp8,
    int32_t c,
    int32_t head_dim,
    uint16_t* __restrict__ dst8
) {
    const uint8_t* p = row_fp8 + c;
    const uint2 packed = ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u)
        ? __ldg(reinterpret_cast<const uint2*>(p))
        : make_uint2(
              static_cast<uint32_t>(__ldg(p + 0)) |
              (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
              (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
              (static_cast<uint32_t>(__ldg(p + 3)) << 24),
              static_cast<uint32_t>(__ldg(p + 4)) |
              (static_cast<uint32_t>(__ldg(p + 5)) << 8) |
              (static_cast<uint32_t>(__ldg(p + 6)) << 16) |
              (static_cast<uint32_t>(__ldg(p + 7)) << 24));
    const float sc = dequant_fp8kv_row_scale(row_fp8, head_dim);
    float f[8];
    qsa_fp8x8_to_f32x8(packed, f);
    uint32_t out_w[4];
    out_w[0] = qsa_ptx::pack_bf16x2(f[0] * sc, f[1] * sc);
    out_w[1] = qsa_ptx::pack_bf16x2(f[2] * sc, f[3] * sc);
    out_w[2] = qsa_ptx::pack_bf16x2(f[4] * sc, f[5] * sc);
    out_w[3] = qsa_ptx::pack_bf16x2(f[6] * sc, f[7] * sc);
    if ((reinterpret_cast<uintptr_t>(dst8) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(dst8) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    } else {
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst_u32[i] = out_w[i];
    }
}

__device__ __forceinline__ float dequant_fp8kv_elem(
    const uint8_t* __restrict__ row_fp8,
    int32_t d,
    int32_t head_dim
) {
    return qsa_fp8_e4m3_to_f32(__ldg(row_fp8 + d)) *
           dequant_fp8kv_row_scale(row_fp8, head_dim);
}

template <bool IsFp4Kv = false, bool IsFp8Kv = false, bool IsFp8K_Fp4V = false>
__global__ void __launch_bounds__(256) qsa_prep_qkv_scatter_kernel(
    const uint16_t* __restrict__ qg_proj,
    const uint16_t* __restrict__ k_proj,
    const uint16_t* __restrict__ v_proj,
    const uint16_t* __restrict__ qk_idx_proj,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const uint16_t* __restrict__ q_idx_norm_w,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    const int32_t* __restrict__ slot_mapping,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ gate_out,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    uint16_t* __restrict__ q_idx_out,
    int32_t tokens,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t idx_heads,
    int32_t idx_head_dim,
    int32_t rotary_dim,
    int32_t rope_stride,
    float epsilon,
    int32_t rotate_qk = 0
) {
    static_assert((IsFp4Kv ? 1 : 0) + (IsFp8Kv ? 1 : 0) + (IsFp8K_Fp4V ? 1 : 0) <= 1,
                  "KV storage modes are mutually exclusive");
    // 8 warps/CTA, dynamic SMEM holds per-warp norm staging: 8 * max(head_dim, idx_head_dim) floats.
    extern __shared__ float s_norm_pool[];
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    if (tok >= tokens) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t stride_buf = (qk_idx_proj && q_idx_out && q_idx_norm_w) ? max(head_dim, idx_head_dim) : head_dim;
    float* s_warp_buf = s_norm_pool + warp * stride_buf;
    const bool do_rot_qk = IsFp4Kv && (rotate_qk != 0);

    const float* cos_row = cos + static_cast<int64_t>(tok) * rope_stride;
    const float* sin_row = sin + static_cast<int64_t>(tok) * rope_stride;

    // 1. Split interleaved (Q, gate) [q_heads, 2 * head_dim] -> q_norm + MRoPE -> q_out, raw -> gate_out
    //    Skipped in KV-only mode (qg_proj == nullptr && q_out == nullptr && gate_out == nullptr && q_norm_w == nullptr).
    if (qg_proj && q_out && gate_out && q_norm_w) {
        for (int32_t qh = warp; qh < q_heads; qh += 8) {
            const uint16_t* qg_head = qg_proj + (static_cast<int64_t>(tok) * q_heads + qh) * (2 * head_dim);
            const uint16_t* q_src = qg_head;
            const uint16_t* g_src = qg_head + head_dim;
            uint16_t* q_dst = q_out + (static_cast<int64_t>(tok) * q_heads + qh) * head_dim;
            uint16_t* g_dst = gate_out + (static_cast<int64_t>(tok) * q_heads + qh) * head_dim;

            for (int32_t d = lane; d < head_dim; d += 32) {
                g_dst[d] = __ldg(g_src + d);
            }
            warp_norm_and_leading_mrope(
                q_src, q_norm_w, cos_row, sin_row, q_dst,
                head_dim, rotary_dim, rope_stride, epsilon, s_warp_buf, lane, do_rot_qk);
        }
    }

    // 2. Paged K/V scatter (zero-centered k_norm + MRoPE for K, raw copy for V)
    const int32_t slot = slot_mapping[tok];
    if (slot >= 0) {
        const int32_t row_bytes_fp4 = nvfp4_row_bytes(head_dim);
        for (int32_t kvh = warp; kvh < kv_heads; kvh += 8) {
            const uint16_t* k_src = k_proj + (static_cast<int64_t>(tok) * kv_heads + kvh) * head_dim;
            const uint16_t* v_src = v_proj + (static_cast<int64_t>(tok) * kv_heads + kvh) * head_dim;
            const int64_t head_slot = static_cast<int64_t>(slot) * kv_heads + kvh;
            if constexpr (IsFp4Kv) {
                uint8_t* k_dst = static_cast<uint8_t*>(k_cache_raw) + head_slot * row_bytes_fp4;
                uint8_t* v_dst = static_cast<uint8_t*>(v_cache_raw) + head_slot * row_bytes_fp4;
                warp_norm_mrope_pack_nvfp4(
                    k_src, k_norm_w, cos_row, sin_row, k_dst,
                    head_dim, rotary_dim, rope_stride, epsilon, s_warp_buf, lane, do_rot_qk);
                warp_pack_bf16_row_nvfp4(v_src, v_dst, head_dim, lane);
            } else if constexpr (IsFp8Kv) {
                const int32_t row_bytes_fp8 = fp8kv_row_bytes(head_dim);
                uint8_t* k_dst = static_cast<uint8_t*>(k_cache_raw) + head_slot * row_bytes_fp8;
                uint8_t* v_dst = static_cast<uint8_t*>(v_cache_raw) + head_slot * row_bytes_fp8;
                warp_norm_mrope_pack_fp8kv(
                    k_src, k_norm_w, cos_row, sin_row, k_dst,
                    head_dim, rotary_dim, rope_stride, epsilon, s_warp_buf, lane);
                warp_pack_bf16_row_fp8kv(v_src, v_dst, head_dim, lane);
            } else if constexpr (IsFp8K_Fp4V) {
                const int32_t row_bytes_fp8 = fp8kv_row_bytes(head_dim);
                uint8_t* k_dst = static_cast<uint8_t*>(k_cache_raw) + head_slot * row_bytes_fp8;
                uint8_t* v_dst = static_cast<uint8_t*>(v_cache_raw) + head_slot * row_bytes_fp4;
                warp_norm_mrope_pack_fp8kv(
                    k_src, k_norm_w, cos_row, sin_row, k_dst,
                    head_dim, rotary_dim, rope_stride, epsilon, s_warp_buf, lane);
                warp_pack_bf16_row_nvfp4(v_src, v_dst, head_dim, lane);
            } else {
                uint16_t* k_dst = static_cast<uint16_t*>(k_cache_raw) + head_slot * head_dim;
                uint16_t* v_dst = static_cast<uint16_t*>(v_cache_raw) + head_slot * head_dim;
                warp_norm_and_leading_mrope(
                    k_src, k_norm_w, cos_row, sin_row, k_dst,
                    head_dim, rotary_dim, rope_stride, epsilon, s_warp_buf, lane, false);
                for (int32_t d = lane; d < head_dim; d += 32) {
                    v_dst[d] = __ldg(v_src + d);
                }
            }
        }
    }

    // 3. Optional q_idx norm + leading MRoPE
    if (qk_idx_proj && q_idx_out && q_idx_norm_w) {
        const uint16_t* tok_idx_base = qk_idx_proj + static_cast<int64_t>(tok) * (idx_heads + 1) * idx_head_dim;
        for (int32_t ih = warp; ih < idx_heads; ih += 8) {
            const uint16_t* qi_src = tok_idx_base + static_cast<int64_t>(ih) * idx_head_dim;
            uint16_t* qi_dst = q_idx_out + (static_cast<int64_t>(tok) * idx_heads + ih) * idx_head_dim;
            warp_norm_and_leading_mrope(
                qi_src, q_idx_norm_w, cos_row, sin_row, qi_dst,
                idx_head_dim, rotary_dim, rope_stride, epsilon, s_warp_buf, lane, false);
        }
    }
}

// Head-parallel decode variant of qsa_prep_qkv_scatter_kernel (1 warp = 32 threads per head).
// Grid: (q_heads + kv_heads + (has_idx ? idx_heads : 0), tokens) -> spreads all heads across SMs at small tokens.
template <bool IsFp4Kv = false, bool IsFp8Kv = false, bool IsFp8K_Fp4V = false>
__global__ void qsa_prep_qkv_scatter_head_kernel(
    const uint16_t* __restrict__ qg_proj,
    const uint16_t* __restrict__ k_proj,
    const uint16_t* __restrict__ v_proj,
    const uint16_t* __restrict__ qk_idx_proj,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const uint16_t* __restrict__ q_idx_norm_w,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    const int32_t* __restrict__ slot_mapping,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ gate_out,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    uint16_t* __restrict__ q_idx_out,
    int32_t tokens,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t idx_heads,
    int32_t idx_head_dim,
    int32_t rotary_dim,
    int32_t rope_stride,
    float epsilon,
    int32_t rotate_qk = 0
) {
    static_assert((IsFp4Kv ? 1 : 0) + (IsFp8Kv ? 1 : 0) + (IsFp8K_Fp4V ? 1 : 0) <= 1,
                  "KV storage modes are mutually exclusive");
    extern __shared__ float s_norm_pool[];
    const int32_t tok = static_cast<int32_t>(blockIdx.y);
    const int32_t head_job = static_cast<int32_t>(blockIdx.x);
    if (tok >= tokens) return;

    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const bool do_rot_qk = IsFp4Kv && (rotate_qk != 0);
    const float* cos_row = cos + static_cast<int64_t>(tok) * rope_stride;
    const float* sin_row = sin + static_cast<int64_t>(tok) * rope_stride;

    if (head_job < q_heads && qg_proj && q_out && gate_out && q_norm_w) {
        const int32_t qh = head_job;
        const uint16_t* qg_head = qg_proj + (static_cast<int64_t>(tok) * q_heads + qh) * (2 * head_dim);
        const uint16_t* q_src = qg_head;
        const uint16_t* g_src = qg_head + head_dim;
        uint16_t* q_dst = q_out + (static_cast<int64_t>(tok) * q_heads + qh) * head_dim;
        uint16_t* g_dst = gate_out + (static_cast<int64_t>(tok) * q_heads + qh) * head_dim;

        if ((head_dim & 7) == 0 && (((reinterpret_cast<uintptr_t>(g_src) | reinterpret_cast<uintptr_t>(g_dst)) & 15u) == 0u)) {
            for (int32_t d = lane * 8; d < head_dim; d += 256) {
                *reinterpret_cast<uint4*>(g_dst + d) = __ldg(reinterpret_cast<const uint4*>(g_src + d));
            }
        } else {
            for (int32_t d = lane; d < head_dim; d += 32) {
                g_dst[d] = __ldg(g_src + d);
            }
        }
        warp_norm_and_leading_mrope(
            q_src, q_norm_w, cos_row, sin_row, q_dst,
            head_dim, rotary_dim, rope_stride, epsilon, s_norm_pool, lane, do_rot_qk);
    } else if (head_job < q_heads + kv_heads) {
        const int32_t kvh = head_job - q_heads;
        const int32_t slot = slot_mapping[tok];
        if (slot < 0) return;
        const uint16_t* k_src = k_proj + (static_cast<int64_t>(tok) * kv_heads + kvh) * head_dim;
        const uint16_t* v_src = v_proj + (static_cast<int64_t>(tok) * kv_heads + kvh) * head_dim;
        const int64_t head_slot = static_cast<int64_t>(slot) * kv_heads + kvh;
        if constexpr (IsFp4Kv) {
            const int32_t row_bytes_fp4 = nvfp4_row_bytes(head_dim);
            uint8_t* k_dst = static_cast<uint8_t*>(k_cache_raw) + head_slot * row_bytes_fp4;
            uint8_t* v_dst = static_cast<uint8_t*>(v_cache_raw) + head_slot * row_bytes_fp4;
            warp_norm_mrope_pack_nvfp4(
                k_src, k_norm_w, cos_row, sin_row, k_dst,
                head_dim, rotary_dim, rope_stride, epsilon, s_norm_pool, lane, do_rot_qk);
            warp_pack_bf16_row_nvfp4(v_src, v_dst, head_dim, lane);
        } else if constexpr (IsFp8Kv) {
            const int32_t row_bytes_fp8 = fp8kv_row_bytes(head_dim);
            uint8_t* k_dst = static_cast<uint8_t*>(k_cache_raw) + head_slot * row_bytes_fp8;
            uint8_t* v_dst = static_cast<uint8_t*>(v_cache_raw) + head_slot * row_bytes_fp8;
            warp_norm_mrope_pack_fp8kv(
                k_src, k_norm_w, cos_row, sin_row, k_dst,
                head_dim, rotary_dim, rope_stride, epsilon, s_norm_pool, lane);
            warp_pack_bf16_row_fp8kv(v_src, v_dst, head_dim, lane);
        } else if constexpr (IsFp8K_Fp4V) {
            const int32_t row_bytes_fp8 = fp8kv_row_bytes(head_dim);
            const int32_t row_bytes_fp4 = nvfp4_row_bytes(head_dim);
            uint8_t* k_dst = static_cast<uint8_t*>(k_cache_raw) + head_slot * row_bytes_fp8;
            uint8_t* v_dst = static_cast<uint8_t*>(v_cache_raw) + head_slot * row_bytes_fp4;
            warp_norm_mrope_pack_fp8kv(
                k_src, k_norm_w, cos_row, sin_row, k_dst,
                head_dim, rotary_dim, rope_stride, epsilon, s_norm_pool, lane);
            warp_pack_bf16_row_nvfp4(v_src, v_dst, head_dim, lane);
        } else {
            uint16_t* k_dst = static_cast<uint16_t*>(k_cache_raw) + head_slot * head_dim;
            uint16_t* v_dst = static_cast<uint16_t*>(v_cache_raw) + head_slot * head_dim;
            warp_norm_and_leading_mrope(
                k_src, k_norm_w, cos_row, sin_row, k_dst,
                head_dim, rotary_dim, rope_stride, epsilon, s_norm_pool, lane, false);
            for (int32_t d = lane; d < head_dim; d += 32) {
                v_dst[d] = __ldg(v_src + d);
            }
        }
    } else if (qk_idx_proj && q_idx_out && q_idx_norm_w) {
        const int32_t ih = head_job - q_heads - kv_heads;
        if (ih >= 0 && ih < idx_heads) {
            const uint16_t* tok_idx_base = qk_idx_proj + static_cast<int64_t>(tok) * (idx_heads + 1) * idx_head_dim;
            const uint16_t* qi_src = tok_idx_base + static_cast<int64_t>(ih) * idx_head_dim;
            uint16_t* qi_dst = q_idx_out + (static_cast<int64_t>(tok) * idx_heads + ih) * idx_head_dim;
            warp_norm_and_leading_mrope(
                qi_src, q_idx_norm_w, cos_row, sin_row, qi_dst,
                idx_head_dim, rotary_dim, rope_stride, epsilon, s_norm_pool, lane, false);
        }
    }
}

__global__ void __launch_bounds__(256) qsa_mtp_append_self_index_kernel(
    const int32_t* __restrict__ src_token_indices,
    const int32_t* __restrict__ src_num_selected,
    const int32_t* __restrict__ new_positions,
    const int32_t* __restrict__ context_lens,
    int32_t* __restrict__ dst_token_indices,
    int32_t* __restrict__ dst_num_selected,
    int32_t sparse_stride,
    int32_t dense_bypass_len
) {
    qsa_ptx::pdl_wait();
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t ctx_len = context_lens[r];
    const int32_t bypass = (dense_bypass_len > 0) ? dense_bypass_len : 2048;

    if (ctx_len <= bypass) {
        if (tid == 0) {
            dst_num_selected[r] = ctx_len;
        }
        qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t src_n = src_num_selected[r];
    // Synchronize before any in-place write to dst_num_selected[r] (when dst == src).
    __syncthreads();

    int32_t* dst_row = dst_token_indices + static_cast<int64_t>(r) * sparse_stride;
    if (src_n <= 0 || src_n >= ctx_len - 1 || ctx_len == bypass + 1) {
        const int32_t fill = min(ctx_len, sparse_stride);
        for (int32_t i = tid; i < fill; i += 256) {
            dst_row[i] = i;
        }
        if (tid == 0) {
            dst_num_selected[r] = fill;
        }
        qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t copy_n = min(src_n, sparse_stride);
    if (dst_token_indices != src_token_indices) {
        const int32_t* src_row = src_token_indices + static_cast<int64_t>(r) * sparse_stride;
        for (int32_t i = tid; i < copy_n; i += 256) {
            dst_row[i] = __ldg(src_row + i);
        }
    }
    if (tid == 0) {
        const int32_t new_pos = new_positions[r];
        if (new_pos >= 0 && copy_n < sparse_stride) {
            dst_row[copy_n] = new_pos;
            dst_num_selected[r] = copy_n + 1;
        } else {
            dst_num_selected[r] = copy_n;
        }
    }
    qsa_ptx::pdl_trigger();
}

__global__ void compute_compressed_bases_indexed_kernel(
    const int32_t* __restrict__ tail_len,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    int32_t* __restrict__ output_counts,
    int32_t sequences,
    int32_t ratio,
    int32_t base
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int32_t running = base;
    for (int32_t s = 0; s < sequences; ++s) {
        output_counts[s * 2 + 1] = running;
        const int32_t slot = state_indices ? state_indices[s] : s;
        const int32_t prev_tail = (slot >= 0) ? tail_len[slot] : 0;
        const int32_t seq_tokens = cu_seqlens[s + 1] - cu_seqlens[s];
        if (prev_tail >= 0 && prev_tail < ratio && seq_tokens >= 0) {
            running += (prev_tail + seq_tokens) / ratio;
        }
    }
}

template <bool IsInt8Idx = false>
__global__ void qsa_compress_k_idx_strided_kernel(
    const uint16_t* __restrict__ qk_idx_proj,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    const uint16_t* __restrict__ k_idx_norm_w,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ tail_state,
    int32_t* __restrict__ tail_len,
    uint16_t* __restrict__ idx_k_cache,
    const int32_t* __restrict__ idx_k_slots,
    const int32_t* __restrict__ slot_mapping,
    int32_t* __restrict__ output_counts,
    int32_t sequences,
    int32_t idx_heads,
    int32_t hd,
    int32_t rotary_dim,
    int32_t rope_stride,
    int32_t ratio,
    int32_t max_groups,
    float eps
) {
    __shared__ float scratch[8];
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    if (seq >= sequences) return;
    const int32_t state_slot = state_indices ? state_indices[seq] : seq;
    if (state_slot < 0) return;

    float* tail = tail_state + static_cast<int64_t>(state_slot) * (ratio - 1) * 3 * hd;
    int32_t pending = tail_len[state_slot];
    const int32_t seq_base = output_counts[seq * 2 + 1];
    if (pending < 0 || pending >= ratio) {
        if (threadIdx.x == 0) {
            tail_len[state_slot] = -1;
            output_counts[seq * 2] = 0;
        }
        return;
    }

    const int32_t qk_stride = (idx_heads + 1) * hd;
    const int32_t k_in_tok_off = idx_heads * hd;
    const int32_t half = rotary_dim >> 1;
    int32_t produced = 0;

    for (int32_t t = cu_seqlens[seq]; t < cu_seqlens[seq + 1]; ++t) {
        const uint16_t* k_raw_t = qk_idx_proj + static_cast<int64_t>(t) * qk_stride + k_in_tok_off;
        const float* cos_t = cos + static_cast<int64_t>(t) * rope_stride;
        const float* sin_t = sin + static_cast<int64_t>(t) * rope_stride;

        if (pending < ratio - 1) {
            for (int32_t j = threadIdx.x; j < hd; j += blockDim.x) {
                tail[(pending * 3) * hd + j] = qwen::bf16_to_f32(k_raw_t[j]);
                if (j < rotary_dim) {
                    const int32_t r_idx = (rope_stride >= rotary_dim) ? j : (j < half ? j : j - half);
                    tail[(pending * 3 + 1) * hd + j] = cos_t[r_idx];
                    tail[(pending * 3 + 2) * hd + j] = sin_t[r_idx];
                } else {
                    tail[(pending * 3 + 1) * hd + j] = 1.0f;
                    tail[(pending * 3 + 2) * hd + j] = 0.0f;
                }
            }
            ++pending;
        } else {
            int32_t physical_g = -1;
            if (idx_k_slots != nullptr) {
                const int32_t logical_g = seq_base + produced;
                if (logical_g >= max_groups) {
                    if (threadIdx.x == 0) {
                        tail_len[state_slot] = -1;
                        output_counts[seq * 2] = produced;
                    }
                    return;
                }
                physical_g = idx_k_slots[logical_g];
            } else if (slot_mapping != nullptr) {
                const int32_t tok_slot = slot_mapping[t];
                if (tok_slot < 0) {
                    pending = 0;
                    __syncthreads();
                    continue;
                }
                physical_g = tok_slot / ratio;
                if (physical_g < 0 || physical_g >= max_groups) {
                    if (threadIdx.x == 0) {
                        tail_len[state_slot] = -1;
                        output_counts[seq * 2] = produced;
                    }
                    return;
                }
            } else {
                const int32_t logical_g = seq_base + produced;
                if (logical_g >= max_groups) {
                    if (threadIdx.x == 0) {
                        tail_len[state_slot] = -1;
                        output_counts[seq * 2] = produced;
                    }
                    return;
                }
                physical_g = logical_g;
            }
            uint16_t* dest = idx_k_cache + static_cast<int64_t>(physical_g) * hd;
            uint8_t* dest8 = reinterpret_cast<uint8_t*>(idx_k_cache) +
                static_cast<int64_t>(physical_g) * idx_k_row_bytes_int8(hd);

            float ss = 0.0f;
            for (int32_t j = threadIdx.x; j < hd; j += blockDim.x) {
                float mean = 0.0f;
                for (int32_t p = 0; p < ratio - 1; ++p) mean += tail[(p * 3) * hd + j];
                mean += qwen::bf16_to_f32(k_raw_t[j]);
                mean = qwen::bf16_to_f32(qwen::f32_to_bf16(mean / ratio));
                ss = fmaf(mean, mean, ss);
            }
            ss = qwen::block_sum(ss, scratch);
            const float rstd = rsqrtf(ss / static_cast<float>(hd) + eps);

            float idx_scale = 0.0f;
            if constexpr (IsInt8Idx) {
                float amax = 0.0f;
                for (int32_t j = threadIdx.x; j < hd; j += blockDim.x) {
                float mean = 0.0f;
                for (int32_t p = 0; p < ratio - 1; ++p) mean += tail[(p * 3) * hd + j];
                mean += qwen::bf16_to_f32(k_raw_t[j]);
                mean = qwen::bf16_to_f32(qwen::f32_to_bf16(mean / ratio));

                const bool rotary = j < rotary_dim;
                const int32_t mate = (j < half) ? (j + half) : (j - half);
                float partner = 0.0f;
                if (rotary) {
                    for (int32_t p = 0; p < ratio - 1; ++p) partner += tail[(p * 3) * hd + mate];
                    partner += qwen::bf16_to_f32(k_raw_t[mate]);
                    partner = qwen::bf16_to_f32(qwen::f32_to_bf16(partner / ratio));
                }
                float value = qwen::bf16_to_f32(
                    qwen::f32_to_bf16(mean * rstd * (1.0f + qwen::bf16_to_f32(k_idx_norm_w[j]))));
                if (rotary) {
                    partner = qwen::bf16_to_f32(
                        qwen::f32_to_bf16(partner * rstd * (1.0f + qwen::bf16_to_f32(k_idx_norm_w[mate]))));
                    value = (j < half)
                        ? (value * tail[hd + j] - partner * tail[2 * hd + j])
                        : (value * tail[hd + j] + partner * tail[2 * hd + j]);
                }
                    amax = fmaxf(amax, fabsf(value));
                }
                const int32_t warp_id = threadIdx.x >> 5;
                const int32_t lane_id = threadIdx.x & 31;
                const int32_t nwarps = blockDim.x >> 5;
                for (int32_t off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                if (lane_id == 0) scratch[warp_id] = amax;
                __syncthreads();
                if (threadIdx.x == 0) {
                    float m = 0.0f;
                    for (int32_t w = 0; w < nwarps; ++w) m = fmaxf(m, scratch[w]);
                    scratch[0] = m;
                }
                __syncthreads();
                idx_scale = scratch[0] / 127.0f;
                if (threadIdx.x == 0) *reinterpret_cast<float*>(dest8 + hd) = idx_scale;
            }

            for (int32_t j = threadIdx.x; j < hd; j += blockDim.x) {
                float mean = 0.0f;
                for (int32_t p = 0; p < ratio - 1; ++p) mean += tail[(p * 3) * hd + j];
                mean += qwen::bf16_to_f32(k_raw_t[j]);
                mean = qwen::bf16_to_f32(qwen::f32_to_bf16(mean / ratio));

                const bool rotary = j < rotary_dim;
                const int32_t mate = (j < half) ? (j + half) : (j - half);
                float partner = 0.0f;
                if (rotary) {
                    for (int32_t p = 0; p < ratio - 1; ++p) partner += tail[(p * 3) * hd + mate];
                    partner += qwen::bf16_to_f32(k_raw_t[mate]);
                    partner = qwen::bf16_to_f32(qwen::f32_to_bf16(partner / ratio));
                }
                float value = qwen::bf16_to_f32(
                    qwen::f32_to_bf16(mean * rstd * (1.0f + qwen::bf16_to_f32(k_idx_norm_w[j]))));
                if (rotary) {
                    partner = qwen::bf16_to_f32(
                        qwen::f32_to_bf16(partner * rstd * (1.0f + qwen::bf16_to_f32(k_idx_norm_w[mate]))));
                    value = (j < half)
                        ? (value * tail[hd + j] - partner * tail[2 * hd + j])
                        : (value * tail[hd + j] + partner * tail[2 * hd + j]);
                }
                if constexpr (IsInt8Idx) {
                    dest8[j] = static_cast<uint8_t>(static_cast<int8_t>(quantize_idx_k(value, idx_scale)));
                } else {
                    dest[j] = qwen::f32_to_bf16(value);
                }
            }
            ++produced;
            pending = 0;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        tail_len[state_slot] = pending;
        output_counts[seq * 2] = produced;
    }
}

// Parallel indexer K compression across all compressed groups (1 warp per group, 4 warps per CTA).
// Matches qsa_compress_k_idx_strided_kernel BF16 rounding and first-token (p == 0) RoPE phase exactly.
template <bool IsInt8Idx = false>
__global__ void __launch_bounds__(128) qsa_compress_k_idx_groups_parallel_kernel(
    const uint16_t* __restrict__ qk_idx_proj,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    const uint16_t* __restrict__ k_idx_norm_w,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    const float* __restrict__ tail_state,
    const int32_t* __restrict__ tail_len,
    uint16_t* __restrict__ idx_k_cache,
    const int32_t* __restrict__ idx_k_slots,
    const int32_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ output_counts,
    int32_t sequences,
    int32_t idx_heads,
    int32_t hd,
    int32_t rotary_dim,
    int32_t rope_stride,
    int32_t ratio,
    int32_t max_groups,
    float eps
) {
    __shared__ float s_normed[4][256];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * 4;
    const int32_t qk_stride = (idx_heads + 1) * hd;
    const int32_t k_in_tok_off = idx_heads * hd;
    const int32_t half = rotary_dim >> 1;
    const float inv_ratio = 1.0f / static_cast<float>(ratio);

    int32_t seq = 0;
    int32_t seq_g_base = 0;
    for (int32_t g_glob = static_cast<int32_t>(blockIdx.x) * 4 + warp_id;; g_glob += total_warps) {
        int32_t g_in_seq = g_glob - seq_g_base;
        while (seq < sequences) {
            const int32_t st = state_indices ? state_indices[seq] : seq;
            const int32_t pt = (st >= 0) ? tail_len[st] : -1;
            const int32_t ntok = cu_seqlens[seq + 1] - cu_seqlens[seq];
            const int32_t ng = (pt >= 0 && pt < ratio && ntok > 0) ? ((pt + ntok) / ratio) : 0;
            if (g_in_seq < ng) break;
            seq_g_base += ng;
            g_in_seq -= ng;
            ++seq;
        }
        if (seq >= sequences) break;

        const int32_t state_slot = state_indices ? state_indices[seq] : seq;
        const int32_t prev_tail = tail_len[state_slot];
        const int32_t t_start = cu_seqlens[seq];
        const int32_t seq_base = output_counts[seq * 2 + 1];
        const float* tail = tail_state + static_cast<int64_t>(state_slot) * (ratio - 1) * 3 * hd;

        int32_t physical_g = -1;
        if (idx_k_slots != nullptr) {
            const int32_t logical_g = seq_base + g_in_seq;
            if (logical_g >= max_groups) continue;
            physical_g = idx_k_slots[logical_g];
        } else if (slot_mapping != nullptr) {
            const int32_t t_last = t_start + (g_in_seq + 1) * ratio - 1 - prev_tail;
            const int32_t tok_slot = slot_mapping[t_last];
            if (tok_slot < 0) continue;
            physical_g = tok_slot / ratio;
            if (physical_g < 0 || physical_g >= max_groups) continue;
        } else {
            const int32_t logical_g = seq_base + g_in_seq;
            if (logical_g >= max_groups) continue;
            physical_g = logical_g;
        }

        float sum_arr[8] = {};
        float c0[8] = {};
        float s0[8] = {};
        for (int32_t p = 0; p < ratio; ++p) {
            const int32_t v_idx = g_in_seq * ratio + p;
            if (v_idx < prev_tail) {
                const int32_t tail_off = (v_idx * 3) * hd;
                #pragma unroll
                for (int32_t k = 0; k < 8; ++k) {
                    const int32_t j = lane + k * 32;
                    if (j < hd) {
                        sum_arr[k] += tail[tail_off + j];
                        if (p == 0 && j < rotary_dim) {
                            c0[k] = tail[hd + j];
                            s0[k] = tail[2 * hd + j];
                        }
                    }
                }
            } else {
                const int32_t t = t_start + (v_idx - prev_tail);
                const uint16_t* k_raw_t = qk_idx_proj + static_cast<int64_t>(t) * qk_stride + k_in_tok_off;
                const float* cos_t = (p == 0) ? (cos + static_cast<int64_t>(t) * rope_stride) : nullptr;
                const float* sin_t = (p == 0) ? (sin + static_cast<int64_t>(t) * rope_stride) : nullptr;
                #pragma unroll
                for (int32_t k = 0; k < 8; ++k) {
                    const int32_t j = lane + k * 32;
                    if (j < hd) {
                        sum_arr[k] += qwen::bf16_to_f32(__ldg(k_raw_t + j));
                        if (p == 0 && j < rotary_dim) {
                            const int32_t r_idx = (rope_stride >= rotary_dim) ? j : (j < half ? j : j - half);
                            c0[k] = __ldg(cos_t + r_idx);
                            s0[k] = __ldg(sin_t + r_idx);
                        }
                    }
                }
            }
        }

        float ss = 0.0f;
        float mean_arr[8] = {};
        #pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t j = lane + k * 32;
            if (j < hd) {
                const float m = qwen::bf16_to_f32(qwen::f32_to_bf16(sum_arr[k] * inv_ratio));
                mean_arr[k] = m;
                ss = fmaf(m, m, ss);
            }
        }
        #pragma unroll
        for (int32_t off = 16; off >= 1; off >>= 1) {
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        }
        const float rstd = rsqrtf(ss / static_cast<float>(hd) + eps);

        #pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t j = lane + k * 32;
            if (j < hd) {
                const float normed = qwen::bf16_to_f32(
                    qwen::f32_to_bf16(mean_arr[k] * rstd * (1.0f + qwen::bf16_to_f32(__ldg(k_idx_norm_w + j)))));
                s_normed[warp_id][j] = normed;
                mean_arr[k] = normed;
            }
        }
        __syncwarp();

        float vals[8];
        #pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t j = lane + k * 32;
            float val = 0.0f;
            if (j < hd) {
                val = mean_arr[k];
                if (j < rotary_dim) {
                    const int32_t mate = (j < half) ? (j + half) : (j - half);
                    const float partner = s_normed[warp_id][mate];
                    val = (j < half) ? (val * c0[k] - partner * s0[k]) : (val * c0[k] + partner * s0[k]);
                }
            }
            vals[k] = val;
        }
        if constexpr (IsInt8Idx) {
            float amax = 0.0f;
            #pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                if (lane + k * 32 < hd) amax = fmaxf(amax, fabsf(vals[k]));
            }
            #pragma unroll
            for (int32_t off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const float scale = amax / 127.0f;
            uint8_t* dest8 = reinterpret_cast<uint8_t*>(idx_k_cache) +
                static_cast<int64_t>(physical_g) * idx_k_row_bytes_int8(hd);
            #pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                const int32_t j = lane + k * 32;
                if (j < hd) {
                    dest8[j] = static_cast<uint8_t>(static_cast<int8_t>(quantize_idx_k(vals[k], scale)));
                }
            }
            if (lane == 0) *reinterpret_cast<float*>(dest8 + hd) = scale;
        } else {
            uint16_t* dest = idx_k_cache + static_cast<int64_t>(physical_g) * hd;
            #pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                const int32_t j = lane + k * 32;
                if (j < hd) dest[j] = qwen::f32_to_bf16(vals[k]);
            }
        }
        __syncwarp();
    }
}

__global__ void qsa_compress_k_idx_tail_parallel_kernel(
    const uint16_t* __restrict__ qk_idx_proj,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ tail_state,
    int32_t* __restrict__ tail_len,
    const int32_t* __restrict__ idx_k_slots,
    const int32_t* __restrict__ slot_mapping,
    int32_t* __restrict__ output_counts,
    int32_t sequences,
    int32_t idx_heads,
    int32_t hd,
    int32_t rotary_dim,
    int32_t rope_stride,
    int32_t ratio,
    int32_t max_groups
) {
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    if (seq >= sequences) return;
    const int32_t state_slot = state_indices ? state_indices[seq] : seq;
    if (state_slot < 0) return;

    const int32_t prev_tail = tail_len[state_slot];
    if (prev_tail < 0 || prev_tail >= ratio) {
        if (threadIdx.x == 0) {
            tail_len[state_slot] = -1;
            output_counts[seq * 2] = 0;
        }
        return;
    }

    const int32_t t_start = cu_seqlens[seq];
    const int32_t seq_tokens = cu_seqlens[seq + 1] - t_start;
    if (seq_tokens < 0) return;

    const int32_t seq_base = output_counts[seq * 2 + 1];
    const int32_t total_groups = (prev_tail + seq_tokens) / ratio;
    if (idx_k_slots != nullptr || slot_mapping == nullptr) {
        if (seq_base + total_groups > max_groups) {
            if (threadIdx.x == 0) {
                tail_len[state_slot] = -1;
                output_counts[seq * 2] = max(0, max_groups - seq_base);
            }
            return;
        }
    }

    const int32_t new_pending = (prev_tail + seq_tokens) - total_groups * ratio;
    const int32_t start_p = (total_groups == 0) ? prev_tail : 0;
    const int32_t qk_stride = (idx_heads + 1) * hd;
    const int32_t k_in_tok_off = idx_heads * hd;
    const int32_t half = rotary_dim >> 1;
    float* tail = tail_state + static_cast<int64_t>(state_slot) * (ratio - 1) * 3 * hd;

    for (int32_t p = start_p; p < new_pending; ++p) {
        const int32_t t = t_start + (total_groups * ratio + p - prev_tail);
        const uint16_t* k_raw_t = qk_idx_proj + static_cast<int64_t>(t) * qk_stride + k_in_tok_off;
        const float* cos_t = cos + static_cast<int64_t>(t) * rope_stride;
        const float* sin_t = sin + static_cast<int64_t>(t) * rope_stride;
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < hd; j += static_cast<int32_t>(blockDim.x)) {
            tail[(p * 3) * hd + j] = qwen::bf16_to_f32(__ldg(k_raw_t + j));
            if (j < rotary_dim) {
                const int32_t r_idx = (rope_stride >= rotary_dim) ? j : (j < half ? j : j - half);
                tail[(p * 3 + 1) * hd + j] = __ldg(cos_t + r_idx);
                tail[(p * 3 + 2) * hd + j] = __ldg(sin_t + r_idx);
            } else {
                tail[(p * 3 + 1) * hd + j] = 1.0f;
                tail[(p * 3 + 2) * hd + j] = 0.0f;
            }
        }
    }
    if (threadIdx.x == 0) {
        tail_len[state_slot] = new_pending;
        output_counts[seq * 2] = total_groups;
    }
}

// ---------------------------------------------------------------------------
// FA4 Tensor-Core GQA Prefill (D=256 primary, D=64/128 supported)
// mma.sync.aligned.m16n8k16 + double-buffered cp.async + fa4_poly_exp2f (0 SFU)
// + conditional online softmax rescaling (tau=8.0) + 0 inter-warp barriers +
// cached ensure_smem_attribute + fused * sigmoid(gate) epilogue.
// Supports dense causal (<= dense_bypass_len) and sparse top-512 4-token gather.
// ---------------------------------------------------------------------------

template <int32_t D_HEAD>
__device__ __forceinline__ const uint16_t* resolve_kv_row(
    const uint16_t* __restrict__ base,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    int32_t b_idx,
    int32_t k_start,
    int32_t k_loc,
    int32_t h_kv,
    int32_t kv_heads
) {
    int64_t phys_tok = 0;
    if (block_tables != nullptr && block_size > 0) {
        const int32_t blk_idx = k_loc / block_size;
        const int32_t blk_off = k_loc - blk_idx * block_size;
        if (blk_idx >= 0 && blk_idx < max_blocks_per_seq) {
            const int32_t phys_blk = block_tables[static_cast<int64_t>(b_idx) * max_blocks_per_seq + blk_idx];
            if (phys_blk >= 0) {
                phys_tok = static_cast<int64_t>(phys_blk) * block_size + blk_off;
            } else {
                return nullptr;
            }
        } else {
            return nullptr;
        }
    } else {
        phys_tok = static_cast<int64_t>(k_start) + k_loc;
    }
    return base + (phys_tok * kv_heads + h_kv) * D_HEAD;
}

template <int32_t D_HEAD>
__device__ __forceinline__ const uint8_t* resolve_kv_row_fp4(
    const uint8_t* __restrict__ base,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    int32_t b_idx,
    int32_t k_start,
    int32_t k_loc,
    int32_t h_kv,
    int32_t kv_heads
) {
    int64_t phys_tok = 0;
    if (block_tables != nullptr && block_size > 0) {
        const int32_t blk_idx = k_loc / block_size;
        const int32_t blk_off = k_loc - blk_idx * block_size;
        const int32_t phys_blk = block_tables[static_cast<int64_t>(b_idx) * max_blocks_per_seq + blk_idx];
        phys_tok = static_cast<int64_t>(phys_blk) * block_size + blk_off;
    } else {
        phys_tok = static_cast<int64_t>(k_start) + k_loc;
    }
    return base + (phys_tok * kv_heads + h_kv) * nvfp4_row_bytes(D_HEAD);
}

template <int32_t D_HEAD>
__device__ __forceinline__ const uint8_t* resolve_kv_row_fp8kv(
    const uint8_t* __restrict__ base,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    int32_t b_idx,
    int32_t k_start,
    int32_t k_loc,
    int32_t h_kv,
    int32_t kv_heads
) {
    int64_t phys_tok = 0;
    if (block_tables != nullptr && block_size > 0) {
        const int32_t blk_idx = k_loc / block_size;
        const int32_t blk_off = k_loc - blk_idx * block_size;
        if (blk_idx >= 0 && blk_idx < max_blocks_per_seq) {
            const int32_t phys_blk = block_tables[static_cast<int64_t>(b_idx) * max_blocks_per_seq + blk_idx];
            if (phys_blk >= 0) {
                phys_tok = static_cast<int64_t>(phys_blk) * block_size + blk_off;
            } else {
                return nullptr;
            }
        } else {
            return nullptr;
        }
    } else {
        phys_tok = static_cast<int64_t>(k_start) + k_loc;
    }
    return base + (phys_tok * kv_heads + h_kv) * fp8kv_row_bytes_c<D_HEAD>();
}


// ---------------------------------------------------------------------------
// QP4: PackGQA Flash-Attention Prefill Kernel (Delta-NLL = 0.0, 8x less KV load/dequant)
// Packs kGqa=8 GQA heads x 8 query positions into each BM=64 tile sharing 1 KV head.
// grid = (num_q_pos_tiles, kv_heads, batch_size), block = 128 threads (4 warps).
// SingleBuf=true uses 48 KiB SMEM for D=256 (2 CTAs/SM on SM120!); false uses 64 KiB double-buf.
// ---------------------------------------------------------------------------
template <int32_t D_HEAD, bool SingleBuf>
constexpr size_t qsa_fa4_packgqa_smem_bytes() {
    constexpr size_t kBM = 64;
    constexpr size_t kBN = 16;
    return (kBM + (SingleBuf ? 2 : 4) * kBN) * static_cast<size_t>(D_HEAD) * sizeof(uint16_t);
}

template <int32_t D_HEAD, bool IsFp4Kv = false, bool DensePrefixOnly = false,
          bool IsFp8Kv = false, bool IsFp8K_Fp4V = false, bool SingleBuf = true>
__global__ void __launch_bounds__(128, SingleBuf ? 2 : 1) qsa_fa4_prefill_packgqa_kernel(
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
    int32_t sparse_per_query,
    int32_t batch_size,
    int32_t q_heads,
    int32_t kv_heads,
    float scale,
    float rescale_threshold_log2,
    int32_t dense_bypass_len,
    float skip_log2_thresh = -INFINITY
) {
    static_assert(D_HEAD == 64 || D_HEAD == 128 || D_HEAD == 256, "D_HEAD must be 64, 128, or 256");
    static_assert((IsFp4Kv ? 1 : 0) + (IsFp8Kv ? 1 : 0) + (IsFp8K_Fp4V ? 1 : 0) <= 1,
                  "KV storage modes are mutually exclusive");
    qsa_ptx::pdl_wait();

    constexpr int32_t kGqa = 8;
    constexpr int32_t kQPosPerTile = 8;  // 8 Q positions * 8 GQA heads = 64 rows
    constexpr int32_t BM = 64;
    constexpr int32_t BN = 16;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;

    const int32_t b_idx = static_cast<int32_t>(blockIdx.z);
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    if (b_idx >= batch_size || h_kv >= kv_heads) {
        qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t q_start = cu_seqlens_q[b_idx];
    const int32_t seqlen_q = cu_seqlens_q[b_idx + 1] - q_start;
    const int32_t num_tiles_q = (seqlen_q + kQPosPerTile - 1) / kQPosPerTile;
    if (num_tiles_q <= 0 || static_cast<int32_t>(blockIdx.x) >= num_tiles_q) {
        qsa_ptx::pdl_trigger();
        return;
    }
    const int32_t k_start = block_tables ? 0 : cu_seqlens_kv[b_idx];
    const int32_t seqlen_kv = block_tables ? cu_seqlens_kv[b_idx] : (cu_seqlens_kv[b_idx + 1] - k_start);
    const int32_t q_offset = seqlen_kv - seqlen_q;
    const int32_t h_q0 = h_kv * kGqa;

    const bool force_dense_prefix = DensePrefixOnly && (seqlen_q > 1);
    const bool use_sparse = !force_dense_prefix &&
                            (token_indices != nullptr && num_selected_kv != nullptr && seqlen_kv > dense_bypass_len);
    const int32_t sparse_slot = sparse_per_query ? q_start : b_idx;
    const int32_t* seq_tok_idx = use_sparse ? (token_indices + static_cast<int64_t>(sparse_slot) * sparse_stride) : nullptr;
    const int32_t sparse_count = use_sparse ? num_selected_kv[sparse_slot] : 0;

    extern __shared__ __align__(16) uint16_t smem_raw[];
    uint16_t* sQ = smem_raw;
    uint16_t* sK0 = sQ + BM * D_HEAD;
    uint16_t* sV0 = SingleBuf ? (sK0 + BN * D_HEAD) : (sK0 + 2 * BN * D_HEAD);
    uint16_t* sK_buf[2] = {sK0, SingleBuf ? sK0 : (sK0 + BN * D_HEAD)};
    uint16_t* sV_buf[2] = {sV0, SingleBuf ? sV0 : (sV0 + BN * D_HEAD)};

    const bool q_aligned16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
    const bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(k_raw) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(v_raw) & 15u) == 0u);
    const int32_t warp_q_base = warp_id * 16;  // 2 Q positions * 8 heads per warp
    const float scale_log2 = scale * qsa_ptx::kLog2E;
    constexpr int32_t kVoTiles = D_HEAD / 8;

    for (int32_t tile_q = static_cast<int32_t>(blockIdx.x); tile_q < num_tiles_q; tile_q += static_cast<int32_t>(gridDim.x)) {
        const int32_t q_pos_tile_start = tile_q * kQPosPerTile;
        if constexpr (DensePrefixOnly) {
            if (seqlen_q > 1 && (q_pos_tile_start + q_offset + 1) > dense_bypass_len) {
                break;
            }
        }

        // Load Q[8 Q_pos x 8 GQA heads, D_HEAD] into swizzled SMEM
        for (int32_t idx = tid * 8; idx < BM * D_HEAD; idx += 128 * 8) {
            const int32_t r = idx / D_HEAD;
            const int32_t c = idx % D_HEAD;
            const int32_t q_loc = q_pos_tile_start + (r >> 3);
            const int32_t h_q = h_q0 + (r & 7);
            uint16_t* dst = sQ + qsa_ptx::swizzle_off<D_HEAD>(r, c);
            if (q_loc < seqlen_q && q_aligned16) {
                const uint16_t* src = q + (static_cast<int64_t>(q_start + q_loc) * q_heads + h_q) * D_HEAD + c;
                qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dst), src, 16);
            } else if (q_loc < seqlen_q) {
                const uint16_t* src = q + (static_cast<int64_t>(q_start + q_loc) * q_heads + h_q) * D_HEAD + c;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = src[j];
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        const int32_t q_pos_tile_end = min(seqlen_q, q_pos_tile_start + kQPosPerTile);
        const int32_t max_q_loc = q_pos_tile_end - 1;
        int32_t causal_k_limit = min(seqlen_kv, max_q_loc + q_offset + 1);
        if constexpr (DensePrefixOnly) {
            if (seqlen_q > 1) {
                causal_k_limit = min(causal_k_limit, dense_bypass_len);
            }
        }
        const int32_t total_kv_iters = use_sparse ? sparse_count : causal_k_limit;
        const int32_t num_k_tiles = (total_kv_iters > 0) ? ((total_kv_iters + BN - 1) / BN) : 0;

        auto load_kv_tile = [&](int32_t tile_idx, int32_t stage) {
            const int32_t k_base = tile_idx * BN;
            uint16_t* sK = sK_buf[stage];
            uint16_t* sV = sV_buf[stage];
            for (int32_t idx = tid * 8; idx < BN * D_HEAD; idx += 128 * 8) {
                const int32_t r = idx / D_HEAD;
                const int32_t c = idx % D_HEAD;
                const int32_t iter_pos = k_base + r;
                int32_t k_loc = -1;
                if (iter_pos < total_kv_iters) {
                    k_loc = use_sparse ? seq_tok_idx[iter_pos] : iter_pos;
                }
                const bool valid = (k_loc >= 0 && k_loc < seqlen_kv);
                uint16_t* dstK = sK + qsa_ptx::swizzle_off<D_HEAD>(r, c);
                uint16_t* dstV = sV + qsa_ptx::swizzle_off<D_HEAD>(r, c);
                if (valid) {
                    if constexpr (IsFp4Kv) {
                        const uint8_t* srcK = resolve_kv_row_fp4<D_HEAD>(
                            static_cast<const uint8_t*>(k_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        const uint8_t* srcV = resolve_kv_row_fp4<D_HEAD>(
                            static_cast<const uint8_t*>(v_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        dequant_nvfp4_8_to_bf16(srcK, c, D_HEAD, dstK);
                        dequant_nvfp4_8_to_bf16(srcV, c, D_HEAD, dstV);
                    } else if constexpr (IsFp8Kv) {
                        const uint8_t* srcK = resolve_kv_row_fp8kv<D_HEAD>(
                            static_cast<const uint8_t*>(k_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        const uint8_t* srcV = resolve_kv_row_fp8kv<D_HEAD>(
                            static_cast<const uint8_t*>(v_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        if (srcK != nullptr && srcV != nullptr) {
                            dequant_fp8kv_8_to_bf16(srcK, c, D_HEAD, dstK);
                            dequant_fp8kv_8_to_bf16(srcV, c, D_HEAD, dstV);
                        } else {
                            *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    } else if constexpr (IsFp8K_Fp4V) {
                        const uint8_t* srcK = resolve_kv_row_fp8kv<D_HEAD>(
                            static_cast<const uint8_t*>(k_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        if (srcK != nullptr) {
                            const uint8_t* srcV = resolve_kv_row_fp4<D_HEAD>(
                                static_cast<const uint8_t*>(v_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                            dequant_fp8kv_8_to_bf16(srcK, c, D_HEAD, dstK);
                            dequant_nvfp4_8_to_bf16(srcV, c, D_HEAD, dstV);
                        } else {
                            *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    } else {
                        const uint16_t* srcK = resolve_kv_row<D_HEAD>(
                            static_cast<const uint16_t*>(k_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        const uint16_t* srcV = resolve_kv_row<D_HEAD>(
                            static_cast<const uint16_t*>(v_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        if (srcK != nullptr && srcV != nullptr) {
                            srcK += c;
                            srcV += c;
                            if (kv_aligned16) {
                                qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dstK), srcK, 16);
                                qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dstV), srcV, 16);
                            } else {
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    dstK[j] = srcK[j];
                                    dstV[j] = srcV[j];
                                }
                            }
                        } else {
                            *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        if (num_k_tiles > 0) {
            load_kv_tile(0, 0);
        }
        qsa_ptx::cp_async_commit();
        qsa_ptx::cp_async_wait<0>();
        __syncthreads();

        float o_acc[kVoTiles][4] = {};
        float m_eff_r0 = qsa_ptx::kNegInf, m_eff_r1 = qsa_ptx::kNegInf;
        float l_r0 = 0.0f, l_r1 = 0.0f;

        // Every warp owns 2 consecutive Q positions (8 GQA heads each):
        //   r0 = warp_q_base + gid       (gid in 0..7 -> q_pos = q_pos_tile_start + warp_id * 2,     head = h_q0 + gid)
        //   r1 = warp_q_base + gid + 8   (             -> q_pos = q_pos_tile_start + warp_id * 2 + 1, head = h_q0 + gid)
        const int32_t q_loc_r0 = q_pos_tile_start + warp_id * 2;
        const int32_t q_loc_r1 = q_loc_r0 + 1;
        const int32_t h_q_row = h_q0 + gid;
        const int32_t q_align_r0 = q_loc_r0 + q_offset;
        const int32_t q_align_r1 = q_loc_r1 + q_offset;

        for (int32_t kt = 0; kt < num_k_tiles; ++kt) {
            const int32_t cur_stage = SingleBuf ? 0 : (kt & 1);
            const int32_t next_kt = kt + 1;
            if constexpr (!SingleBuf) {
                if (next_kt < num_k_tiles) {
                    load_kv_tile(next_kt, cur_stage ^ 1);
                    qsa_ptx::cp_async_commit();
                }
            }

            const uint16_t* sK = sK_buf[cur_stage];
            const uint16_t* sV = sV_buf[cur_stage];

            float s0[4] = {}, s1[4] = {};
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int32_t k0 = 0; k0 < D_HEAD; k0 += 16) {
                uint32_t a[4];
                const int32_t qr = warp_q_base + (lane & 15);
                const int32_t qc = k0 + ((lane >> 4) * 8);
                qsa_ptx::ldmatrix_x4_saddr(a, qsa_ptx::to_saddr(sQ + qsa_ptx::swizzle_off<D_HEAD>(qr, qc)));

                uint32_t b[4];
                const int32_t kr = (lane & 7) + ((lane >> 4) * 8);
                const int32_t kc = k0 + (((lane >> 3) & 1) * 8);
                qsa_ptx::ldmatrix_x4_saddr(b, qsa_ptx::to_saddr(sK + qsa_ptx::swizzle_off<D_HEAD>(kr, kc)));

                const uint32_t b0[2] = {b[0], b[1]};
                const uint32_t b1[2] = {b[2], b[3]};
                qsa_ptx::mma_m16n8k16_bf16(s0, a, b0, s0);
                qsa_ptx::mma_m16n8k16_bf16(s1, a, b1, s1);
            }
            #endif

            const int32_t k_base = kt * BN;
            auto get_kpos = [&](int32_t local_c) -> int32_t {
                const int32_t p = k_base + local_c;
                if (p >= total_kv_iters) return -1;
                return use_sparse ? seq_tok_idx[p] : p;
            };
            const int32_t kp0 = get_kpos(t_in_g * 2);
            const int32_t kp1 = get_kpos(t_in_g * 2 + 1);
            const int32_t kp2 = get_kpos(8 + t_in_g * 2);
            const int32_t kp3 = get_kpos(8 + t_in_g * 2 + 1);

            auto mask_log2 = [&](float raw_s, int32_t q_loc, int32_t q_al, int32_t k_pos) -> float {
                if (q_loc >= seqlen_q || k_pos < 0 || k_pos >= seqlen_kv || k_pos > q_al) {
                    return qsa_ptx::kNegInf;
                }
                return raw_s * scale_log2;
            };

            s0[0] = mask_log2(s0[0], q_loc_r0, q_align_r0, kp0);
            s0[1] = mask_log2(s0[1], q_loc_r0, q_align_r0, kp1);
            s1[0] = mask_log2(s1[0], q_loc_r0, q_align_r0, kp2);
            s1[1] = mask_log2(s1[1], q_loc_r0, q_align_r0, kp3);

            s0[2] = mask_log2(s0[2], q_loc_r1, q_align_r1, kp0);
            s0[3] = mask_log2(s0[3], q_loc_r1, q_align_r1, kp1);
            s1[2] = mask_log2(s1[2], q_loc_r1, q_align_r1, kp2);
            s1[3] = mask_log2(s1[3], q_loc_r1, q_align_r1, kp3);

            const float tile_m0 = qsa_ptx::quad_max(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
            const float tile_m1 = qsa_ptx::quad_max(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));

            bool skip_tile = false;
            if (skip_log2_thresh > -1e30f) {
                const bool skip_r0 = (!(tile_m0 > qsa_ptx::kNegInfGuard)) ||
                                     (m_eff_r0 > qsa_ptx::kNegInfGuard && (tile_m0 - m_eff_r0) < skip_log2_thresh);
                const bool skip_r1 = (!(tile_m1 > qsa_ptx::kNegInfGuard)) ||
                                     (m_eff_r1 > qsa_ptx::kNegInfGuard && (tile_m1 - m_eff_r1) < skip_log2_thresh);
                skip_tile = (__all_sync(0xFFFFFFFFu, skip_r0 && skip_r1) != 0);
            }

            if (!skip_tile) {
                float alpha0 = 1.0f;
                if (tile_m0 > qsa_ptx::kNegInfGuard) {
                    if (!(m_eff_r0 > qsa_ptx::kNegInfGuard)) {
                        m_eff_r0 = tile_m0;
                    } else if ((tile_m0 - m_eff_r0) > rescale_threshold_log2) {
                        alpha0 = qsa_ptx::fa4_poly_exp2f(m_eff_r0 - tile_m0);
                        m_eff_r0 = tile_m0;
                        l_r0 *= alpha0;
                    }
                }
                float alpha1 = 1.0f;
                if (tile_m1 > qsa_ptx::kNegInfGuard) {
                    if (!(m_eff_r1 > qsa_ptx::kNegInfGuard)) {
                        m_eff_r1 = tile_m1;
                    } else if ((tile_m1 - m_eff_r1) > rescale_threshold_log2) {
                        alpha1 = qsa_ptx::fa4_poly_exp2f(m_eff_r1 - tile_m1);
                        m_eff_r1 = tile_m1;
                        l_r1 *= alpha1;
                    }
                }

                const float p0_0 = (s0[0] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[0] - m_eff_r0) : 0.0f;
                const float p0_1 = (s0[1] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[1] - m_eff_r0) : 0.0f;
                const float p1_0 = (s1[0] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[0] - m_eff_r0) : 0.0f;
                const float p1_1 = (s1[1] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[1] - m_eff_r0) : 0.0f;

                const float p0_2 = (s0[2] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[2] - m_eff_r1) : 0.0f;
                const float p0_3 = (s0[3] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[3] - m_eff_r1) : 0.0f;
                const float p1_2 = (s1[2] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[2] - m_eff_r1) : 0.0f;
                const float p1_3 = (s1[3] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[3] - m_eff_r1) : 0.0f;

                l_r0 += qsa_ptx::quad_sum((p0_0 + p0_1) + (p1_0 + p1_1));
                l_r1 += qsa_ptx::quad_sum((p0_2 + p0_3) + (p1_2 + p1_3));

                const uint32_t pa[4] = {
                    qsa_ptx::pack_bf16x2(p0_0, p0_1),
                    qsa_ptx::pack_bf16x2(p0_2, p0_3),
                    qsa_ptx::pack_bf16x2(p1_0, p1_1),
                    qsa_ptx::pack_bf16x2(p1_2, p1_3)
                };

                const bool rescale0 = (alpha0 != 1.0f);
                const bool rescale1 = (alpha1 != 1.0f);
                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                #pragma unroll
                for (int32_t t = 0; t < kVoTiles / 2; ++t) {
                    const int32_t t0 = t * 2;
                    const int32_t t1 = t0 + 1;
                    if (rescale0) {
                        o_acc[t0][0] *= alpha0; o_acc[t0][1] *= alpha0;
                        o_acc[t1][0] *= alpha0; o_acc[t1][1] *= alpha0;
                    }
                    if (rescale1) {
                        o_acc[t0][2] *= alpha1; o_acc[t0][3] *= alpha1;
                        o_acc[t1][2] *= alpha1; o_acc[t1][3] *= alpha1;
                    }
                    uint32_t vb[4];
                    const int32_t vr = lane & 15;
                    const int32_t vc = t * 16 + ((lane >> 4) * 8);
                    qsa_ptx::ldmatrix_x4_trans_saddr(vb, qsa_ptx::to_saddr(sV + qsa_ptx::swizzle_off<D_HEAD>(vr, vc)));
                    const uint32_t vb0[2] = {vb[0], vb[1]};
                    const uint32_t vb1[2] = {vb[2], vb[3]};
                    qsa_ptx::mma_m16n8k16_bf16(o_acc[t0], pa, vb0, o_acc[t0]);
                    qsa_ptx::mma_m16n8k16_bf16(o_acc[t1], pa, vb1, o_acc[t1]);
                }
                #endif
            }

            if constexpr (SingleBuf) {
                if (next_kt < num_k_tiles) {
                    __syncthreads();
                    load_kv_tile(next_kt, 0);
                    qsa_ptx::cp_async_commit();
                    qsa_ptx::cp_async_wait<0>();
                    __syncthreads();
                }
            } else {
                if (next_kt < num_k_tiles) {
                    qsa_ptx::cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }

        const float inv_l0 = (l_r0 > 0.0f) ? qsa_ptx::fa4_rcpf(l_r0) : 0.0f;
        const float inv_l1 = (l_r1 > 0.0f) ? qsa_ptx::fa4_rcpf(l_r1) : 0.0f;

        auto write_epilogue_row = [&](int32_t q_loc, float inv_l, int idx_a, int idx_b) {
            if (q_loc >= seqlen_q) return;
            if constexpr (DensePrefixOnly) {
                if (seqlen_q > 1 && (q_loc + q_offset + 1) > dense_bypass_len) return;
            }
            const int64_t row_off = (static_cast<int64_t>(q_start + q_loc) * q_heads + h_q_row) * D_HEAD;
            uint16_t* o_row = out + row_off;
            const uint16_t* g_row = gate ? (gate + row_off) : nullptr;
            #pragma unroll
            for (int32_t t = 0; t < kVoTiles; ++t) {
                const int32_t c = t * 8 + t_in_g * 2;
                float v0 = o_acc[t][idx_a] * inv_l;
                float v1 = o_acc[t][idx_b] * inv_l;
                if (g_row) {
                    v0 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c)));
                    v1 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c + 1)));
                }
                *reinterpret_cast<uint32_t*>(o_row + c) = qsa_ptx::pack_bf16x2(v0, v1);
            }
        };

        write_epilogue_row(q_loc_r0, inv_l0, 0, 1);
        write_epilogue_row(q_loc_r1, inv_l1, 2, 3);
        if (tile_q + static_cast<int32_t>(gridDim.x) < num_tiles_q) {
            __syncthreads();
        }
    }
    qsa_ptx::pdl_trigger();
}

template <int32_t D_HEAD>
constexpr size_t qsa_fa4_prefill_smem_bytes() {
    constexpr size_t kBM = 64;
    constexpr size_t kBN = 16;
    return (kBM + 4 * kBN) * static_cast<size_t>(D_HEAD) * sizeof(uint16_t);
}

template <int32_t D_HEAD, bool IsFp4Kv = false, bool DensePrefixOnly = false, bool IsFp8Kv = false, bool IsFp8K_Fp4V = false>
__global__ void __launch_bounds__(128) qsa_fa4_prefill_kernel(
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
    int32_t sparse_per_query,
    int32_t batch_size,
    int32_t q_heads,
    int32_t kv_heads,
    float scale,
    float rescale_threshold_log2,
    int32_t dense_bypass_len,
    float skip_log2_thresh = -INFINITY
) {
    static_assert(D_HEAD == 64 || D_HEAD == 128 || D_HEAD == 256, "D_HEAD must be 64, 128, or 256");
    static_assert((IsFp4Kv ? 1 : 0) + (IsFp8Kv ? 1 : 0) + (IsFp8K_Fp4V ? 1 : 0) <= 1,
                  "KV storage modes are mutually exclusive");
    qsa_ptx::pdl_wait();

    constexpr int32_t BM = 64;
    constexpr int32_t BN = 16;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;

    const int32_t b_idx = static_cast<int32_t>(blockIdx.z);
    const int32_t h_q = static_cast<int32_t>(blockIdx.y);
    if (b_idx >= batch_size || h_q >= q_heads) {
        qsa_ptx::pdl_trigger();
        return;
    }

    const int32_t q_start = cu_seqlens_q[b_idx];
    const int32_t seqlen_q = cu_seqlens_q[b_idx + 1] - q_start;
    const int32_t num_tiles_q = (seqlen_q + BM - 1) / BM;
    if (num_tiles_q <= 0 || static_cast<int32_t>(blockIdx.x) >= num_tiles_q) {
        qsa_ptx::pdl_trigger();
        return;
    }
    const int32_t k_start = block_tables ? 0 : cu_seqlens_kv[b_idx];
    const int32_t seqlen_kv = block_tables ? cu_seqlens_kv[b_idx] : (cu_seqlens_kv[b_idx + 1] - k_start);
    const int32_t q_offset = seqlen_kv - seqlen_q;

    const int32_t h_kv = h_q / (q_heads / kv_heads);
    const bool force_dense_prefix = DensePrefixOnly && (seqlen_q > 1);
    const bool use_sparse = !force_dense_prefix &&
                            (token_indices != nullptr && num_selected_kv != nullptr && seqlen_kv > dense_bypass_len);
    const int32_t sparse_slot = sparse_per_query ? q_start : b_idx;
    const int32_t* seq_tok_idx = use_sparse ? (token_indices + static_cast<int64_t>(sparse_slot) * sparse_stride) : nullptr;
    const int32_t sparse_count = use_sparse ? num_selected_kv[sparse_slot] : 0;

    extern __shared__ __align__(16) uint16_t smem_raw[];
    uint16_t* sQ = smem_raw;
    uint16_t* sK0 = sQ + BM * D_HEAD;
    uint16_t* sK1 = sK0 + BN * D_HEAD;
    uint16_t* sV0 = sK1 + BN * D_HEAD;
    uint16_t* sV1 = sV0 + BN * D_HEAD;
    uint16_t* sK_buf[2] = {sK0, sK1};
    uint16_t* sV_buf[2] = {sV0, sV1};

    const bool q_aligned16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
    const bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(k_raw) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(v_raw) & 15u) == 0u);
    const int32_t warp_q_base = warp_id * 16;
    const float scale_log2 = scale * qsa_ptx::kLog2E;
    constexpr int32_t kVoTiles = D_HEAD / 8;

    for (int32_t tile_q = static_cast<int32_t>(blockIdx.x); tile_q < num_tiles_q; tile_q += static_cast<int32_t>(gridDim.x)) {
        const int32_t q_tile_start = tile_q * BM;
        if constexpr (DensePrefixOnly) {
            if (seqlen_q > 1 && (q_tile_start + q_offset + 1) > dense_bypass_len) {
                break;
            }
        }

        // Load Q[64, D_HEAD] into swizzled SMEM with cp.async
        for (int32_t idx = tid * 8; idx < BM * D_HEAD; idx += 128 * 8) {
            const int32_t r = idx / D_HEAD;
            const int32_t c = idx % D_HEAD;
            const int32_t q_loc = q_tile_start + r;
            uint16_t* dst = sQ + qsa_ptx::swizzle_off<D_HEAD>(r, c);
            if (q_loc < seqlen_q && q_aligned16) {
                const uint16_t* src = q + (static_cast<int64_t>(q_start + q_loc) * q_heads + h_q) * D_HEAD + c;
                qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dst), src, 16);
            } else if (q_loc < seqlen_q) {
                const uint16_t* src = q + (static_cast<int64_t>(q_start + q_loc) * q_heads + h_q) * D_HEAD + c;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = src[j];
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        const int32_t q_tile_end = min(seqlen_q, q_tile_start + BM);
        const int32_t max_q_loc = q_tile_end - 1;
        int32_t causal_k_limit = min(seqlen_kv, max_q_loc + q_offset + 1);
        if constexpr (DensePrefixOnly) {
            if (seqlen_q > 1) {
                causal_k_limit = min(causal_k_limit, dense_bypass_len);
            }
        }
        const int32_t total_kv_iters = use_sparse ? sparse_count : causal_k_limit;
        const int32_t num_k_tiles = (total_kv_iters > 0) ? ((total_kv_iters + BN - 1) / BN) : 0;

        auto load_kv_tile = [&](int32_t tile_idx, int32_t stage) {
            const int32_t k_base = tile_idx * BN;
            uint16_t* sK = sK_buf[stage];
            uint16_t* sV = sV_buf[stage];
            for (int32_t idx = tid * 8; idx < BN * D_HEAD; idx += 128 * 8) {
                const int32_t r = idx / D_HEAD;
                const int32_t c = idx % D_HEAD;
                const int32_t iter_pos = k_base + r;
                int32_t k_loc = -1;
                if (iter_pos < total_kv_iters) {
                    k_loc = use_sparse ? seq_tok_idx[iter_pos] : iter_pos;
                }
                const bool valid = (k_loc >= 0 && k_loc < seqlen_kv);
                uint16_t* dstK = sK + qsa_ptx::swizzle_off<D_HEAD>(r, c);
                uint16_t* dstV = sV + qsa_ptx::swizzle_off<D_HEAD>(r, c);
                if (valid) {
                    if constexpr (IsFp4Kv) {
                        const uint8_t* srcK = resolve_kv_row_fp4<D_HEAD>(
                            static_cast<const uint8_t*>(k_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        const uint8_t* srcV = resolve_kv_row_fp4<D_HEAD>(
                            static_cast<const uint8_t*>(v_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        dequant_nvfp4_8_to_bf16(srcK, c, D_HEAD, dstK);
                        dequant_nvfp4_8_to_bf16(srcV, c, D_HEAD, dstV);
                    } else if constexpr (IsFp8Kv) {
                        const uint8_t* srcK = resolve_kv_row_fp8kv<D_HEAD>(
                            static_cast<const uint8_t*>(k_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        const uint8_t* srcV = resolve_kv_row_fp8kv<D_HEAD>(
                            static_cast<const uint8_t*>(v_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        if (srcK != nullptr && srcV != nullptr) {
                            dequant_fp8kv_8_to_bf16(srcK, c, D_HEAD, dstK);
                            dequant_fp8kv_8_to_bf16(srcV, c, D_HEAD, dstV);
                        } else {
                            *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    } else if constexpr (IsFp8K_Fp4V) {
                        const uint8_t* srcK = resolve_kv_row_fp8kv<D_HEAD>(
                            static_cast<const uint8_t*>(k_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        if (srcK != nullptr) {
                            const uint8_t* srcV = resolve_kv_row_fp4<D_HEAD>(
                                static_cast<const uint8_t*>(v_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                            dequant_fp8kv_8_to_bf16(srcK, c, D_HEAD, dstK);
                            dequant_nvfp4_8_to_bf16(srcV, c, D_HEAD, dstV);
                        } else {
                            *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    } else {
                        const uint16_t* srcK = resolve_kv_row<D_HEAD>(
                            static_cast<const uint16_t*>(k_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        const uint16_t* srcV = resolve_kv_row<D_HEAD>(
                            static_cast<const uint16_t*>(v_raw), block_tables, max_blocks_per_seq, block_size, b_idx, k_start, k_loc, h_kv, kv_heads);
                        if (srcK != nullptr && srcV != nullptr) {
                            srcK += c;
                            srcV += c;
                            if (kv_aligned16) {
                                qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dstK), srcK, 16);
                                qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dstV), srcV, 16);
                            } else {
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    dstK[j] = srcK[j];
                                    dstV[j] = srcV[j];
                                }
                            }
                        } else {
                            *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        if (num_k_tiles > 0) {
            load_kv_tile(0, 0);
        }
        qsa_ptx::cp_async_commit();
        qsa_ptx::cp_async_wait<0>();
        __syncthreads();

        float o_acc[kVoTiles][4] = {};
        float m_eff_r0 = qsa_ptx::kNegInf, m_eff_r1 = qsa_ptx::kNegInf;
        float l_r0 = 0.0f, l_r1 = 0.0f;

        const int32_t q_loc_r0 = q_tile_start + warp_q_base + gid;
        const int32_t q_loc_r1 = q_tile_start + warp_q_base + gid + 8;
        const int32_t q_align_r0 = q_loc_r0 + q_offset;
        const int32_t q_align_r1 = q_loc_r1 + q_offset;

        for (int32_t kt = 0; kt < num_k_tiles; ++kt) {
            const int32_t cur_stage = kt & 1;
            const int32_t next_kt = kt + 1;
            if (next_kt < num_k_tiles) {
                load_kv_tile(next_kt, cur_stage ^ 1);
                qsa_ptx::cp_async_commit();
            }

            const uint16_t* sK = sK_buf[cur_stage];
            const uint16_t* sV = sV_buf[cur_stage];

            float s0[4] = {}, s1[4] = {};

            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int32_t k0 = 0; k0 < D_HEAD; k0 += 16) {
                uint32_t a[4];
                const int32_t qr = warp_q_base + (lane & 15);
                const int32_t qc = k0 + ((lane >> 4) * 8);
                qsa_ptx::ldmatrix_x4_saddr(a, qsa_ptx::to_saddr(sQ + qsa_ptx::swizzle_off<D_HEAD>(qr, qc)));

                uint32_t b[4];
                const int32_t kr = (lane & 7) + ((lane >> 4) * 8);
                const int32_t kc = k0 + (((lane >> 3) & 1) * 8);
                qsa_ptx::ldmatrix_x4_saddr(b, qsa_ptx::to_saddr(sK + qsa_ptx::swizzle_off<D_HEAD>(kr, kc)));

                const uint32_t b0[2] = {b[0], b[1]};
                const uint32_t b1[2] = {b[2], b[3]};
                qsa_ptx::mma_m16n8k16_bf16(s0, a, b0, s0);
                qsa_ptx::mma_m16n8k16_bf16(s1, a, b1, s1);
            }
            #endif

            const int32_t k_base = kt * BN;
            auto get_kpos = [&](int32_t local_c) -> int32_t {
                const int32_t p = k_base + local_c;
                if (p >= total_kv_iters) return -1;
                return use_sparse ? seq_tok_idx[p] : p;
            };
            const int32_t kp0 = get_kpos(t_in_g * 2);
            const int32_t kp1 = get_kpos(t_in_g * 2 + 1);
            const int32_t kp2 = get_kpos(8 + t_in_g * 2);
            const int32_t kp3 = get_kpos(8 + t_in_g * 2 + 1);

            auto mask_log2 = [&](float raw_s, int32_t q_loc, int32_t q_al, int32_t k_pos) -> float {
                if (q_loc >= seqlen_q || k_pos < 0 || k_pos >= seqlen_kv || k_pos > q_al) {
                    return qsa_ptx::kNegInf;
                }
                return raw_s * scale_log2;
            };

            s0[0] = mask_log2(s0[0], q_loc_r0, q_align_r0, kp0);
            s0[1] = mask_log2(s0[1], q_loc_r0, q_align_r0, kp1);
            s1[0] = mask_log2(s1[0], q_loc_r0, q_align_r0, kp2);
            s1[1] = mask_log2(s1[1], q_loc_r0, q_align_r0, kp3);

            s0[2] = mask_log2(s0[2], q_loc_r1, q_align_r1, kp0);
            s0[3] = mask_log2(s0[3], q_loc_r1, q_align_r1, kp1);
            s1[2] = mask_log2(s1[2], q_loc_r1, q_align_r1, kp2);
            s1[3] = mask_log2(s1[3], q_loc_r1, q_align_r1, kp3);

            const float tile_m0 = qsa_ptx::quad_max(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
            const float tile_m1 = qsa_ptx::quad_max(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));

            // ModelOpt A4 (FlashSkipSoftmax): skip exp2 + V ldmatrix + PV MMA when every lane's
            // tile max is below running max + log2(skip_threshold). Disabled when skip_log2_thresh == -INF.
            bool skip_tile = false;
            if (skip_log2_thresh > -1e30f) {
                const bool skip_r0 = (!(tile_m0 > qsa_ptx::kNegInfGuard)) ||
                                     (m_eff_r0 > qsa_ptx::kNegInfGuard && (tile_m0 - m_eff_r0) < skip_log2_thresh);
                const bool skip_r1 = (!(tile_m1 > qsa_ptx::kNegInfGuard)) ||
                                     (m_eff_r1 > qsa_ptx::kNegInfGuard && (tile_m1 - m_eff_r1) < skip_log2_thresh);
                skip_tile = (__all_sync(0xFFFFFFFFu, skip_r0 && skip_r1) != 0);
            }

            if (!skip_tile) {
                float alpha0 = 1.0f;
                if (tile_m0 > qsa_ptx::kNegInfGuard) {
                    if (!(m_eff_r0 > qsa_ptx::kNegInfGuard)) {
                        m_eff_r0 = tile_m0;
                    } else if ((tile_m0 - m_eff_r0) > rescale_threshold_log2) {
                        alpha0 = qsa_ptx::fa4_poly_exp2f(m_eff_r0 - tile_m0);
                        m_eff_r0 = tile_m0;
                        l_r0 *= alpha0;
                    }
                }
                float alpha1 = 1.0f;
                if (tile_m1 > qsa_ptx::kNegInfGuard) {
                    if (!(m_eff_r1 > qsa_ptx::kNegInfGuard)) {
                        m_eff_r1 = tile_m1;
                    } else if ((tile_m1 - m_eff_r1) > rescale_threshold_log2) {
                        alpha1 = qsa_ptx::fa4_poly_exp2f(m_eff_r1 - tile_m1);
                        m_eff_r1 = tile_m1;
                        l_r1 *= alpha1;
                    }
                }

                const float p0_0 = (s0[0] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[0] - m_eff_r0) : 0.0f;
                const float p0_1 = (s0[1] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[1] - m_eff_r0) : 0.0f;
                const float p1_0 = (s1[0] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[0] - m_eff_r0) : 0.0f;
                const float p1_1 = (s1[1] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[1] - m_eff_r0) : 0.0f;

                const float p0_2 = (s0[2] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[2] - m_eff_r1) : 0.0f;
                const float p0_3 = (s0[3] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[3] - m_eff_r1) : 0.0f;
                const float p1_2 = (s1[2] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[2] - m_eff_r1) : 0.0f;
                const float p1_3 = (s1[3] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[3] - m_eff_r1) : 0.0f;

                l_r0 += qsa_ptx::quad_sum((p0_0 + p0_1) + (p1_0 + p1_1));
                l_r1 += qsa_ptx::quad_sum((p0_2 + p0_3) + (p1_2 + p1_3));

                const uint32_t pa[4] = {
                    qsa_ptx::pack_bf16x2(p0_0, p0_1),
                    qsa_ptx::pack_bf16x2(p0_2, p0_3),
                    qsa_ptx::pack_bf16x2(p1_0, p1_1),
                    qsa_ptx::pack_bf16x2(p1_2, p1_3)
                };

                const bool rescale0 = (alpha0 != 1.0f);
                const bool rescale1 = (alpha1 != 1.0f);

                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                #pragma unroll
                for (int32_t t = 0; t < kVoTiles / 2; ++t) {
                    const int32_t t0 = t * 2;
                    const int32_t t1 = t0 + 1;
                    if (rescale0) {
                        o_acc[t0][0] *= alpha0; o_acc[t0][1] *= alpha0;
                        o_acc[t1][0] *= alpha0; o_acc[t1][1] *= alpha0;
                    }
                    if (rescale1) {
                        o_acc[t0][2] *= alpha1; o_acc[t0][3] *= alpha1;
                        o_acc[t1][2] *= alpha1; o_acc[t1][3] *= alpha1;
                    }
                    uint32_t vb[4];
                    const int32_t vr = lane & 15;
                    const int32_t vc = t * 16 + ((lane >> 4) * 8);
                    qsa_ptx::ldmatrix_x4_trans_saddr(vb, qsa_ptx::to_saddr(sV + qsa_ptx::swizzle_off<D_HEAD>(vr, vc)));
                    const uint32_t vb0[2] = {vb[0], vb[1]};
                    const uint32_t vb1[2] = {vb[2], vb[3]};
                    qsa_ptx::mma_m16n8k16_bf16(o_acc[t0], pa, vb0, o_acc[t0]);
                    qsa_ptx::mma_m16n8k16_bf16(o_acc[t1], pa, vb1, o_acc[t1]);
                }
                #endif
            }

            if (next_kt < num_k_tiles) {
                qsa_ptx::cp_async_wait<0>();
                __syncthreads();
            }
        }

        const float inv_l0 = (l_r0 > 0.0f) ? qsa_ptx::fa4_rcpf(l_r0) : 0.0f;
        const float inv_l1 = (l_r1 > 0.0f) ? qsa_ptx::fa4_rcpf(l_r1) : 0.0f;

        auto write_epilogue_row = [&](int32_t q_loc, float inv_l, int idx_a, int idx_b) {
            if (q_loc >= seqlen_q) return;
            if constexpr (DensePrefixOnly) {
                if (seqlen_q > 1 && (q_loc + q_offset + 1) > dense_bypass_len) return;
            }
            const int64_t row_off = (static_cast<int64_t>(q_start + q_loc) * q_heads + h_q) * D_HEAD;
            uint16_t* o_row = out + row_off;
            const uint16_t* g_row = gate ? (gate + row_off) : nullptr;
            #pragma unroll
            for (int32_t t = 0; t < kVoTiles; ++t) {
                const int32_t c = t * 8 + t_in_g * 2;
                float v0 = o_acc[t][idx_a] * inv_l;
                float v1 = o_acc[t][idx_b] * inv_l;
                if (g_row) {
                    v0 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c)));
                    v1 *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c + 1)));
                }
                *reinterpret_cast<uint32_t*>(o_row + c) = qsa_ptx::pack_bf16x2(v0, v1);
            }
        };

        write_epilogue_row(q_loc_r0, inv_l0, 0, 1);
        write_epilogue_row(q_loc_r1, inv_l1, 2, 3);
        if (tile_q + static_cast<int32_t>(gridDim.x) < num_tiles_q) {
            __syncthreads();
        }
    }
    qsa_ptx::pdl_trigger();
}

template <int32_t kMode, int32_t D_HEAD, int32_t kRows, int32_t kThreads, int32_t kBf16Stride>
__device__ __forceinline__ void qsa_load_kv_smem_mode(
    const void* __restrict__ src_raw,
    void* __restrict__ dst_smem,
    const int64_t* __restrict__ s_hs_row,
    int32_t tid,
    bool kv_aligned
) {
    if constexpr (kMode == 1) {
        constexpr int32_t kRowBytesFp4 = (D_HEAD >> 1) + (D_HEAD >> 4);
        constexpr int32_t kFp4ChunksPerRow = 9;
        constexpr int32_t kFp4ChunkBytes = kRowBytesFp4 / kFp4ChunksPerRow;
        const uint8_t* src_base = static_cast<const uint8_t*>(src_raw);
        uint8_t* dst_base = static_cast<uint8_t*>(dst_smem);
        for (int32_t ci = tid; ci < kRows * kFp4ChunksPerRow; ci += kThreads) {
            const int32_t r = ci / kFp4ChunksPerRow;
            const int32_t ch = ci - r * kFp4ChunksPerRow;
            const int64_t hs = s_hs_row[r];
            uint8_t* dst = dst_base + r * kRowBytesFp4 + ch * kFp4ChunkBytes;
            if (hs >= 0) {
                const uint8_t* src = src_base + hs * kRowBytesFp4 + ch * kFp4ChunkBytes;
                if (kv_aligned) {
                    if constexpr (kFp4ChunkBytes == 16) {
                        qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dst), src, 16);
                    } else if constexpr (kFp4ChunkBytes == 8) {
                        qsa_ptx::cp_async_8_saddr(qsa_ptx::to_saddr(dst), src);
                    } else {
                        qsa_ptx::cp_async_4_saddr(qsa_ptx::to_saddr(dst), src);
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
    } else if constexpr (kMode == 2) {
        constexpr int32_t kRowBytesFp8 = fp8kv_row_bytes_c<D_HEAD>();
        constexpr int32_t kFp8ChunksPerRow = kRowBytesFp8 / 16;
        const uint8_t* src_base = static_cast<const uint8_t*>(src_raw);
        uint8_t* dst_base = static_cast<uint8_t*>(dst_smem);
        for (int32_t ci = tid; ci < kRows * kFp8ChunksPerRow; ci += kThreads) {
            const int32_t r = ci / kFp8ChunksPerRow;
            const int32_t ch = ci - r * kFp8ChunksPerRow;
            const int64_t hs = s_hs_row[r];
            uint8_t* dst = dst_base + r * kRowBytesFp8 + ch * 16;
            if (hs >= 0) {
                const uint8_t* src = src_base + hs * kRowBytesFp8 + ch * 16;
                if (kv_aligned) {
                    qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dst), src, 16);
                } else {
                    #pragma unroll
                    for (int32_t j = 0; j < 16; ++j) dst[j] = __ldg(src + j);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        const uint16_t* src_base = static_cast<const uint16_t*>(src_raw);
        uint16_t* dst_base = static_cast<uint16_t*>(dst_smem);
        for (int32_t idx = tid * 8; idx < kRows * D_HEAD; idx += kThreads * 8) {
            const int32_t r = idx / D_HEAD;
            const int32_t c = idx - r * D_HEAD;
            uint16_t* dst = (kBf16Stride == 0)
                ? (dst_base + qsa_ptx::swizzle_off<D_HEAD>(r, c))
                : (dst_base + r * kBf16Stride + c);
            const int64_t hs = s_hs_row[r];
            if (hs >= 0) {
                const uint16_t* src = src_base + hs * D_HEAD + c;
                if (kv_aligned) {
                    qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dst), src, 16);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = __ldg(src + j);
                }
            } else if constexpr (kBf16Stride == 0) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

template <int32_t D_HEAD, bool IsFp4Kv, bool IsFp8Kv = false, bool IsFp8K_Fp4V = false>
constexpr int32_t qsa_sparse_gqa_tc_num_warps() {
    return (IsFp4Kv || IsFp8Kv || IsFp8K_Fp4V || D_HEAD <= 128) ? 4 : 2;
}

template <int32_t D_HEAD, bool IsFp4Kv, bool IsFp8Kv = false, bool IsFp8K_Fp4V = false>
constexpr int32_t qsa_sparse_gqa_tc_threads() {
    return qsa_sparse_gqa_tc_num_warps<D_HEAD, IsFp4Kv, IsFp8Kv, IsFp8K_Fp4V>() * 32;
}

// High-occupancy GQA-grouped Tensor Core sparse prefill kernel:
// - Split-KV across warps (BKV = 64 for FP4 & D<=128 BF16; 32 for D=256 BF16):
//   0 K-split barriers, 0 sS_half SMEM roundtrips, 0 redundant 4x softmax, 4x fewer __syncthreads()!
// - Single-sK + single-sV pipelined cp.async overlap: loads sV(t) during QK^T(t) and sK(t+1) during PV(t).
// - For FP4 KV: stages raw NVFP4 rows directly via cp.async (23.1 KiB static SMEM for D=256, GqaLe8 ->
//   4 CTAs/SM = 16 warps/SM on SM_120!) and dequantizes register-direct into mma.m16n8k16 using
//   SM_120a cvt.rn.f16x2.e2m1x2 + __hmul2 (with lane^4 register transpose for PV, 0 ldmatrix.trans!).
// - GqaLe8=true halves sQ SMEM, o_acc registers (64 regs for D=256), and softmax work for gqa_ratio <= 8.
template <int32_t D_HEAD, bool IsFp4Kv = false, bool SkipDensePrefix = false, bool GqaLe8 = true, bool IsFp8Kv = false, bool IsFp8K_Fp4V = false>
__global__ void __launch_bounds__((IsFp4Kv || IsFp8Kv || IsFp8K_Fp4V || D_HEAD <= 128) ? 128 : 64) qsa_sparse_per_query_gqa_tc_kernel(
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
    int32_t dense_bypass_len,
    float skip_log2_thresh = -INFINITY
) {
    static_assert(D_HEAD == 64 || D_HEAD == 128 || D_HEAD == 256, "D_HEAD must be 64, 128, or 256");
    static_assert((IsFp4Kv ? 1 : 0) + (IsFp8Kv ? 1 : 0) + (IsFp8K_Fp4V ? 1 : 0) <= 1,
                  "KV storage modes are mutually exclusive");
    qsa_ptx::pdl_wait();

    constexpr int32_t kNumWarps = qsa_sparse_gqa_tc_num_warps<D_HEAD, IsFp4Kv, IsFp8Kv, IsFp8K_Fp4V>();
    constexpr int32_t kThreads = kNumWarps * 32;
    constexpr int32_t kBKV = kNumWarps * 16; // 64 for 4 warps, 32 for 2 warps
    constexpr int32_t kQRows = GqaLe8 ? 8 : 16;
    constexpr int32_t kVoTiles = D_HEAD / 8;
    constexpr int32_t kOElems = GqaLe8 ? 2 : 4;
    constexpr int32_t kRowBytesFp4 = (D_HEAD >> 1) + (D_HEAD >> 4); // 144, 72, 36
    constexpr int32_t kFp4ChunksPerRow = 9;
    constexpr int32_t kFp4ChunkBytes = kRowBytesFp4 / kFp4ChunksPerRow; // 16, 8, 4
    constexpr int32_t kRowBytesFp8 = fp8kv_row_bytes_c<D_HEAD>(); // 272, 144, 80
    constexpr int32_t kFp8ChunksPerRow = kRowBytesFp8 / 16; // 17, 9, 5 (16B cp.async chunks)
    constexpr int32_t kNumScales = D_HEAD / 16; // 16, 8, 4
    constexpr int32_t kScWords = kNumScales / 4; // 4, 2, 1
    constexpr int32_t kDataBytes = D_HEAD / 2; // 128, 64, 32
    constexpr int32_t kChunkCols = GqaLe8 ? 32 : 16;
    constexpr int32_t kChunkTiles = kChunkCols / 8;
    constexpr int32_t kKMode = IsFp4Kv ? 1 : ((IsFp8Kv || IsFp8K_Fp4V) ? 2 : 0);
    constexpr int32_t kVMode = (IsFp4Kv || IsFp8K_Fp4V) ? 1 : (IsFp8Kv ? 2 : 0);

    const int32_t total_q = cu_seqlens_q[batch_size];
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    if (total_q <= 0 || h_kv >= kv_heads || static_cast<int32_t>(blockIdx.x) >= total_q) {
        qsa_ptx::pdl_trigger();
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
    static_assert((kBKV * kRowBytesFp4) % 16 == 0, "FP4 KV buffer must be 16-byte aligned");
    static_assert((kBKV * kRowBytesFp8) % 16 == 0, "FP8 KV buffer must be 16-byte aligned");
    static_assert((kBKV * D_HEAD * sizeof(uint16_t)) % 16 == 0, "BF16 KV buffer must be 16-byte aligned");
    struct Fp4KvSmem {
        uint8_t sK_fp4[IsFp4Kv ? (kBKV * kRowBytesFp4) : 16];
        uint8_t sV_fp4[IsFp4Kv ? (kBKV * kRowBytesFp4) : 16];
    };
    struct Fp8KvSmem {
        uint8_t sK_fp8[IsFp8Kv ? (kBKV * kRowBytesFp8) : 16];
        uint8_t sV_fp8[IsFp8Kv ? (kBKV * kRowBytesFp8) : 16];
    };
    struct MixedKvSmem {
        uint8_t sK_fp8[IsFp8K_Fp4V ? (kBKV * kRowBytesFp8) : 16];
        uint8_t sV_fp4[IsFp8K_Fp4V ? (kBKV * kRowBytesFp4) : 16];
    };
    struct Bf16KvSmem {
        uint16_t sK_bf16[(IsFp4Kv || IsFp8Kv || IsFp8K_Fp4V) ? 8 : (kBKV * D_HEAD)];
        uint16_t sV_bf16[(IsFp4Kv || IsFp8Kv || IsFp8K_Fp4V) ? 8 : (kBKV * D_HEAD)];
    };
    union alignas(16) KvOrMergeSmem {
        Fp4KvSmem fp4;
        Fp8KvSmem fp8;
        MixedKvSmem mixed;
        Bf16KvSmem bf16;
        MergeScratch merge;
    };
    __shared__ KvOrMergeSmem u_kv;
    __shared__ int64_t s_hs[2][kBKV];
    __shared__ uint8_t s_valid[2][kBKV];

    const bool q_aligned16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
    const bool kv_aligned = IsFp8K_Fp4V
        ? (((reinterpret_cast<uintptr_t>(k_raw) & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(v_raw) & static_cast<uintptr_t>(kFp4ChunkBytes - 1)) == 0u))
        : IsFp8Kv
        ? (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) & 15u) == 0u)
        : IsFp4Kv
        ? (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) &
            static_cast<uintptr_t>(kFp4ChunkBytes - 1)) == 0u)
        : (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) & 15u) == 0u);
    const float scale_log2 = scale * qsa_ptx::kLog2E;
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
                bool valid = (p < n_iters && k_loc >= 0 && k_loc < seqlen_kv && k_loc <= q_align);
                int64_t phys_tok = 0;
                if (valid && req_blk_tbl && block_size > 0) {
                    const int32_t blk_idx = pow2_blk ? (k_loc >> blk_shift) : (k_loc / block_size);
                    const int32_t blk_off = pow2_blk ? (k_loc & blk_mask) : (k_loc - blk_idx * block_size);
                    if (!IsFp4Kv && blk_idx >= max_blocks_per_seq) {
                        valid = false;
                    } else {
                        const int32_t phys_blk = __ldg(req_blk_tbl + blk_idx);
                        if (!IsFp4Kv && phys_blk < 0) {
                            valid = false;
                        } else {
                            phys_tok = static_cast<int64_t>(phys_blk) * block_size + blk_off;
                        }
                    }
                } else if (valid) {
                    phys_tok = static_cast<int64_t>(k_start) + k_loc;
                }
                s_valid[buf][tid] = valid ? 1u : 0u;
                if (valid) {
                    s_hs[buf][tid] = phys_tok * kv_heads + h_kv;
                } else {
                    s_hs[buf][tid] = -1;
                }
            }
        };

        auto load_k_buf = [&](int32_t buf) {
            void* dst = nullptr;
            if constexpr (IsFp4Kv) dst = u_kv.fp4.sK_fp4;
            else if constexpr (IsFp8Kv) dst = u_kv.fp8.sK_fp8;
            else if constexpr (IsFp8K_Fp4V) dst = u_kv.mixed.sK_fp8;
            else dst = u_kv.bf16.sK_bf16;
            qsa_load_kv_smem_mode<kKMode, D_HEAD, kBKV, kThreads, 0>(k_raw, dst, s_hs[buf], tid, kv_aligned);
        };
        auto load_v_buf = [&](int32_t buf) {
            void* dst = nullptr;
            if constexpr (IsFp4Kv) dst = u_kv.fp4.sV_fp4;
            else if constexpr (IsFp8Kv) dst = u_kv.fp8.sV_fp8;
            else if constexpr (IsFp8K_Fp4V) dst = u_kv.mixed.sV_fp4;
            else dst = u_kv.bf16.sV_bf16;
            qsa_load_kv_smem_mode<kVMode, D_HEAD, kBKV, kThreads, 0>(v_raw, dst, s_hs[buf], tid, kv_aligned);
        };

        // Load Q[gqa_ratio, D_HEAD] into swizzled sQ[kQRows, D_HEAD] and resolve first KV tile together.
        for (int32_t idx = tid * 8; idx < kQRows * D_HEAD; idx += kThreads * 8) {
            const int32_t r = idx / D_HEAD;
            const int32_t c = idx - r * D_HEAD;
            uint16_t* dst = sQ + qsa_ptx::swizzle_off<D_HEAD>(r, c);
            if (r < gqa_ratio) {
                const uint16_t* src = q + (static_cast<int64_t>(q_glob) * q_heads + q_head0 + r) * D_HEAD + c;
                if (q_aligned16) {
                    qsa_ptx::cp_async_16_saddr(qsa_ptx::to_saddr(dst), src, 16);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = __ldg(src + j);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (n_iters > 0) {
            resolve_tile(0, 0);
        }
        if (q_aligned16) {
            qsa_ptx::cp_async_commit();
            qsa_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        float o_acc[kVoTiles][kOElems] = {};
        float m_eff_r0 = qsa_ptx::kNegInf;
        float l_r0 = 0.0f;
        float m_eff_r1 = qsa_ptx::kNegInf;
        float l_r1 = 0.0f;

        if (n_iters > 0) {
            load_k_buf(0);
            if (kv_aligned) {
                qsa_ptx::cp_async_commit();
                qsa_ptx::cp_async_wait<0>();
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
                qsa_ptx::mma_m16n8k16_bf16(c, pa, vb, c);
                o_acc[tile_idx][0] = c[0];
                o_acc[tile_idx][1] = c[1];
            } else {
                qsa_ptx::mma_m16n8k16_bf16(o_acc[tile_idx], pa, vb, o_acc[tile_idx]);
            }
        };

        for (int32_t tile_idx = 0, p0 = 0; p0 < n_iters; ++tile_idx, p0 += kBKV) {
            const int32_t cur_buf = tile_idx & 1;
            const int32_t nxt_buf = cur_buf ^ 1;
            const int32_t next_p0 = p0 + kBKV;
            const bool has_next = (next_p0 < n_iters);

            // Step A: Async prefetch sV(cur) while computing QK^T(cur) + resolve next tile metadata.
            load_v_buf(cur_buf);
            if (kv_aligned) {
                qsa_ptx::cp_async_commit();
            }
            if (has_next) {
                resolve_tile(next_p0, nxt_buf);
            }

            // Step B: Warp-local Q[kQRows, D_HEAD] @ K_warp[16, D_HEAD]^T (0 K-split barriers!).
            float s0[4] = {}, s1[4] = {};
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if constexpr (IsFp4Kv) {
                const uint8_t* k_row0 = u_kv.fp4.sK_fp4 + (warp_kv_base + gid) * kRowBytesFp4;
                const uint8_t* k_row1 = u_kv.fp4.sK_fp4 + (warp_kv_base + 8 + gid) * kRowBytesFp4;
                uint32_t sc_k0[kScWords];
                uint32_t sc_k1[kScWords];
                load_sc_words(k_row0, sc_k0);
                load_sc_words(k_row1, sc_k1);

                #pragma unroll
                for (int32_t sb = 0; sb < kNumScales; ++sb) {
                    const int32_t k0 = sb * 16;
                    uint32_t a[4];
                    const int32_t qr = GqaLe8 ? (lane & 7) : (lane & 15);
                    const int32_t qc = k0 + ((lane >> 4) * 8);
                    qsa_ptx::ldmatrix_x4_saddr(a, qsa_ptx::to_saddr(sQ + qsa_ptx::swizzle_off<D_HEAD>(qr, qc)));

                    const QsaFp4Scale sc0 = qsa_decode_fp4_scale(
                        static_cast<uint8_t>((sc_k0[sb >> 2] >> ((sb & 3) * 8)) & 0xFFu));
                    const QsaFp4Scale sc1 = qsa_decode_fp4_scale(
                        static_cast<uint8_t>((sc_k1[sb >> 2] >> ((sb & 3) * 8)) & 0xFFu));
                    uint32_t b0[2], b1[2];
                    const int32_t byte_off = sb * 8 + t_in_g;
                    qsa_e2m1_2bytes_scaled_to_bf16x2(k_row0[byte_off], k_row0[byte_off + 4], sc0, b0[0], b0[1]);
                    qsa_e2m1_2bytes_scaled_to_bf16x2(k_row1[byte_off], k_row1[byte_off + 4], sc1, b1[0], b1[1]);
                    qsa_ptx::mma_m16n8k16_bf16(s0, a, b0, s0);
                    qsa_ptx::mma_m16n8k16_bf16(s1, a, b1, s1);
                }
            } else if constexpr (IsFp8Kv || IsFp8K_Fp4V) {
                const uint8_t* sK_fp8_base = IsFp8K_Fp4V ? u_kv.mixed.sK_fp8 : u_kv.fp8.sK_fp8;
                const uint8_t* k_row0 = sK_fp8_base + (warp_kv_base + gid) * kRowBytesFp8;
                const uint8_t* k_row1 = sK_fp8_base + (warp_kv_base + 8 + gid) * kRowBytesFp8;
                const float sc_k0 = *reinterpret_cast<const float*>(k_row0 + D_HEAD);
                const float sc_k1 = *reinterpret_cast<const float*>(k_row1 + D_HEAD);

                #pragma unroll
                for (int32_t sb = 0; sb < kNumScales; ++sb) {
                    const int32_t k0 = sb * 16;
                    uint32_t a[4];
                    const int32_t qr = GqaLe8 ? (lane & 7) : (lane & 15);
                    const int32_t qc = k0 + ((lane >> 4) * 8);
                    qsa_ptx::ldmatrix_x4_saddr(a, qsa_ptx::to_saddr(sQ + qsa_ptx::swizzle_off<D_HEAD>(qr, qc)));

                    const int32_t coff = k0 + t_in_g * 2;
                    uint32_t b0[2], b1[2];
                    qsa_fp8_2codes_scaled_to_bf16x2(k_row0[coff], k_row0[coff + 1], sc_k0, b0[0]);
                    qsa_fp8_2codes_scaled_to_bf16x2(k_row0[coff + 8], k_row0[coff + 9], sc_k0, b0[1]);
                    qsa_fp8_2codes_scaled_to_bf16x2(k_row1[coff], k_row1[coff + 1], sc_k1, b1[0]);
                    qsa_fp8_2codes_scaled_to_bf16x2(k_row1[coff + 8], k_row1[coff + 9], sc_k1, b1[1]);
                    qsa_ptx::mma_m16n8k16_bf16(s0, a, b0, s0);
                    qsa_ptx::mma_m16n8k16_bf16(s1, a, b1, s1);
                }
            } else {
                const uint16_t* sK = u_kv.bf16.sK_bf16;
                #pragma unroll
                for (int32_t k0 = 0; k0 < D_HEAD; k0 += 16) {
                    uint32_t a[4];
                    const int32_t qr = GqaLe8 ? (lane & 7) : (lane & 15);
                    const int32_t qc = k0 + ((lane >> 4) * 8);
                    qsa_ptx::ldmatrix_x4_saddr(a, qsa_ptx::to_saddr(sQ + qsa_ptx::swizzle_off<D_HEAD>(qr, qc)));

                    uint32_t b[4];
                    const int32_t kr = warp_kv_base + (lane & 7) + ((lane >> 4) * 8);
                    const int32_t kc = k0 + (((lane >> 3) & 1) * 8);
                    qsa_ptx::ldmatrix_x4_saddr(b, qsa_ptx::to_saddr(sK + qsa_ptx::swizzle_off<D_HEAD>(kr, kc)));

                    const uint32_t b0[2] = {b[0], b[1]};
                    const uint32_t b1[2] = {b[2], b[3]};
                    qsa_ptx::mma_m16n8k16_bf16(s0, a, b0, s0);
                    qsa_ptx::mma_m16n8k16_bf16(s1, a, b1, s1);
                }
            }
            #endif

            // Online softmax (completely warp-local; only rows 0..7 when GqaLe8=true!).
            const uint8_t* sv_w = s_valid[cur_buf] + warp_kv_base;
            const bool v0 = (sv_w[t_in_g * 2] != 0u);
            const bool v1 = (sv_w[t_in_g * 2 + 1] != 0u);
            const bool v2 = (sv_w[8 + t_in_g * 2] != 0u);
            const bool v3 = (sv_w[8 + t_in_g * 2 + 1] != 0u);

            const bool r0_ok = (gid < gqa_ratio);
            s0[0] = (r0_ok && v0) ? (s0[0] * scale_log2) : qsa_ptx::kNegInf;
            s0[1] = (r0_ok && v1) ? (s0[1] * scale_log2) : qsa_ptx::kNegInf;
            s1[0] = (r0_ok && v2) ? (s1[0] * scale_log2) : qsa_ptx::kNegInf;
            s1[1] = (r0_ok && v3) ? (s1[1] * scale_log2) : qsa_ptx::kNegInf;
            const float tile_m0 = qsa_ptx::quad_max(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));

            float tile_m1 = qsa_ptx::kNegInf;
            if constexpr (!GqaLe8) {
                const bool r1_ok = ((gid + 8) < gqa_ratio);
                s0[2] = (r1_ok && v0) ? (s0[2] * scale_log2) : qsa_ptx::kNegInf;
                s0[3] = (r1_ok && v1) ? (s0[3] * scale_log2) : qsa_ptx::kNegInf;
                s1[2] = (r1_ok && v2) ? (s1[2] * scale_log2) : qsa_ptx::kNegInf;
                s1[3] = (r1_ok && v3) ? (s1[3] * scale_log2) : qsa_ptx::kNegInf;
                tile_m1 = qsa_ptx::quad_max(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));
            }

            bool skip_tile = false;
            if (skip_log2_thresh > -1e30f) {
                const bool skip_r0 = (!(tile_m0 > qsa_ptx::kNegInfGuard)) ||
                                     (m_eff_r0 > qsa_ptx::kNegInfGuard && (tile_m0 - m_eff_r0) < skip_log2_thresh);
                bool skip_r1 = true;
                if constexpr (!GqaLe8) {
                    skip_r1 = (!(tile_m1 > qsa_ptx::kNegInfGuard)) ||
                              (m_eff_r1 > qsa_ptx::kNegInfGuard && (tile_m1 - m_eff_r1) < skip_log2_thresh);
                }
                skip_tile = (__all_sync(0xFFFFFFFFu, skip_r0 && skip_r1) != 0);
            }

            constexpr float kTauLog2 = 8.0f;
            float alpha0 = 1.0f;
            float alpha1 = 1.0f;
            uint32_t pa[4] = {0u, 0u, 0u, 0u};

            if (!skip_tile) {
                if (tile_m0 > qsa_ptx::kNegInfGuard) {
                    if (!(m_eff_r0 > qsa_ptx::kNegInfGuard)) {
                        m_eff_r0 = tile_m0;
                    } else if ((tile_m0 - m_eff_r0) > kTauLog2) {
                        alpha0 = qsa_ptx::fa4_poly_exp2f(m_eff_r0 - tile_m0);
                        m_eff_r0 = tile_m0;
                        l_r0 *= alpha0;
                    }
                }

                const float p0_0 = (s0[0] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[0] - m_eff_r0) : 0.0f;
                const float p0_1 = (s0[1] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[1] - m_eff_r0) : 0.0f;
                const float p1_0 = (s1[0] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[0] - m_eff_r0) : 0.0f;
                const float p1_1 = (s1[1] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[1] - m_eff_r0) : 0.0f;
                l_r0 += qsa_ptx::quad_sum((p0_0 + p0_1) + (p1_0 + p1_1));

                uint32_t pa1 = 0u, pa3 = 0u;
                if constexpr (!GqaLe8) {
                    if (tile_m1 > qsa_ptx::kNegInfGuard) {
                        if (!(m_eff_r1 > qsa_ptx::kNegInfGuard)) {
                            m_eff_r1 = tile_m1;
                        } else if ((tile_m1 - m_eff_r1) > kTauLog2) {
                            alpha1 = qsa_ptx::fa4_poly_exp2f(m_eff_r1 - tile_m1);
                            m_eff_r1 = tile_m1;
                            l_r1 *= alpha1;
                        }
                    }
                    const float p0_2 = (s0[2] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[2] - m_eff_r1) : 0.0f;
                    const float p0_3 = (s0[3] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s0[3] - m_eff_r1) : 0.0f;
                    const float p1_2 = (s1[2] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[2] - m_eff_r1) : 0.0f;
                    const float p1_3 = (s1[3] > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(s1[3] - m_eff_r1) : 0.0f;
                    l_r1 += qsa_ptx::quad_sum((p0_2 + p0_3) + (p1_2 + p1_3));
                    pa1 = qsa_ptx::pack_bf16x2(p0_2, p0_3);
                    pa3 = qsa_ptx::pack_bf16x2(p1_2, p1_3);
                }

                pa[0] = qsa_ptx::pack_bf16x2(p0_0, p0_1);
                pa[1] = pa1;
                pa[2] = qsa_ptx::pack_bf16x2(p1_0, p1_1);
                pa[3] = pa3;
            }

            // Wait for sV(cur) and next tile metadata before launching sK(next) & PV(cur).
            if (kv_aligned) {
                qsa_ptx::cp_async_wait<0>();
            }
            __syncthreads();

            // Step C: Async prefetch sK(next) while computing PV(cur)!
            if (has_next) {
                load_k_buf(nxt_buf);
                if (kv_aligned) {
                    qsa_ptx::cp_async_commit();
                }
            }

            // Step D: Warp-local PV accumulation across all D_HEAD columns.
            if (!skip_tile) {
                const bool rescale0 = (alpha0 != 1.0f);
                const bool rescale1 = (!GqaLe8) && (alpha1 != 1.0f);

                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                if constexpr (IsFp4Kv || IsFp8K_Fp4V) {
                    const uint8_t* sV_fp4_base = IsFp8K_Fp4V ? u_kv.mixed.sV_fp4 : u_kv.fp4.sV_fp4;
                    // Lane-pair register transpose (lane ^ 4): zero extra SMEM, zero ldmatrix.trans!
                    const bool is_odd = ((gid & 1) != 0);
                    const int32_t pair_m = gid >> 1; // 0..3
                    const int32_t row_a = warp_kv_base + (is_odd ? (8 + t_in_g * 2) : (t_in_g * 2));
                    const int32_t row_b = row_a + 1;
                    const uint8_t* v_row_a = sV_fp4_base + row_a * kRowBytesFp4;
                    const uint8_t* v_row_b = sV_fp4_base + row_b * kRowBytesFp4;
                    uint32_t sc_va[kScWords];
                    uint32_t sc_vb[kScWords];
                    load_sc_words(v_row_a, sc_va);
                    load_sc_words(v_row_b, sc_vb);

                    #pragma unroll
                    for (int32_t sb = 0; sb < kNumScales; ++sb) {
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

                        const QsaFp4Scale sca = qsa_decode_fp4_scale(
                            static_cast<uint8_t>((sc_va[sb >> 2] >> ((sb & 3) * 8)) & 0xFFu));
                        const QsaFp4Scale scb = qsa_decode_fp4_scale(
                            static_cast<uint8_t>((sc_vb[sb >> 2] >> ((sb & 3) * 8)) & 0xFFu));
                        const int32_t boff = sb * 8 + pair_m;

                        uint32_t pa0, pb0;
                        qsa_e2m1_2bytes_2scales_to_bf16x2(
                            v_row_a[boff], v_row_b[boff], sca, scb, pa0, pb0);
                        const uint32_t ce0 = __byte_perm(pa0, pb0, 0x5410u);
                        const uint32_t co0 = __byte_perm(pa0, pb0, 0x7632u);
                        const uint32_t rv0 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce0 : co0, 4);
                        const uint32_t vb0[2] = {is_odd ? rv0 : ce0, is_odd ? co0 : rv0};
                        mma_o(t0, pa, vb0);

                        uint32_t pa1_w, pb1_w;
                        qsa_e2m1_2bytes_2scales_to_bf16x2(
                            v_row_a[boff + 4], v_row_b[boff + 4], sca, scb, pa1_w, pb1_w);
                        const uint32_t ce1 = __byte_perm(pa1_w, pb1_w, 0x5410u);
                        const uint32_t co1 = __byte_perm(pa1_w, pb1_w, 0x7632u);
                        const uint32_t rv1 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce1 : co1, 4);
                        const uint32_t vb1[2] = {is_odd ? rv1 : ce1, is_odd ? co1 : rv1};
                        mma_o(t1, pa, vb1);
                    }
                } else if constexpr (IsFp8Kv) {
                    // Lane-pair register transpose (lane ^ 4), same as the FP4 branch.
                    const bool is_odd = ((gid & 1) != 0);
                    const int32_t pair_m = gid >> 1; // 0..3
                    const int32_t row_a = warp_kv_base + (is_odd ? (8 + t_in_g * 2) : (t_in_g * 2));
                    const int32_t row_b = row_a + 1;
                    const uint8_t* v_row_a = u_kv.fp8.sV_fp8 + row_a * kRowBytesFp8;
                    const uint8_t* v_row_b = u_kv.fp8.sV_fp8 + row_b * kRowBytesFp8;
                    const float sca = *reinterpret_cast<const float*>(v_row_a + D_HEAD);
                    const float scb = *reinterpret_cast<const float*>(v_row_b + D_HEAD);

                    #pragma unroll
                    for (int32_t sb = 0; sb < kNumScales; ++sb) {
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

                        const int32_t coff = sb * 16 + pair_m * 2;
                        uint32_t pa0, pb0;
                        qsa_fp8_2codes_2scales_to_bf16x2(
                            v_row_a[coff], v_row_a[coff + 1], v_row_b[coff], v_row_b[coff + 1],
                            sca, scb, pa0, pb0);
                        const uint32_t ce0 = __byte_perm(pa0, pb0, 0x5410u);
                        const uint32_t co0 = __byte_perm(pa0, pb0, 0x7632u);
                        const uint32_t rv0 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce0 : co0, 4);
                        const uint32_t vb0[2] = {is_odd ? rv0 : ce0, is_odd ? co0 : rv0};
                        mma_o(t0, pa, vb0);

                        uint32_t pa1_w, pb1_w;
                        qsa_fp8_2codes_2scales_to_bf16x2(
                            v_row_a[coff + 8], v_row_a[coff + 9], v_row_b[coff + 8], v_row_b[coff + 9],
                            sca, scb, pa1_w, pb1_w);
                        const uint32_t ce1 = __byte_perm(pa1_w, pb1_w, 0x5410u);
                        const uint32_t co1 = __byte_perm(pa1_w, pb1_w, 0x7632u);
                        const uint32_t rv1 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? ce1 : co1, 4);
                        const uint32_t vb1[2] = {is_odd ? rv1 : ce1, is_odd ? co1 : rv1};
                        mma_o(t1, pa, vb1);
                    }
                } else {
                    const uint16_t* sV = u_kv.bf16.sV_bf16;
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
                        const int32_t vr = warp_kv_base + (lane & 15);
                        const int32_t vc = t * 16 + ((lane >> 4) * 8);
                        qsa_ptx::ldmatrix_x4_trans_saddr(vb, qsa_ptx::to_saddr(sV + qsa_ptx::swizzle_off<D_HEAD>(vr, vc)));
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
                    qsa_ptx::cp_async_wait<0>();
                }
                __syncthreads();
            }
        }

        // Wait until all warps finish reading sV before aliasing u_kv.merge.
        __syncthreads();

        // Final kNumWarps online-softmax merge (once per query).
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
            float m_max = qsa_ptx::kNegInf;
            #pragma unroll
            for (int32_t w = 0; w < kNumWarps; ++w) {
                if (u_kv.merge.l[w][row] > 0.0f) {
                    m_max = fmaxf(m_max, u_kv.merge.m[w][row]);
                }
            }
            if (!(m_max > qsa_ptx::kNegInfGuard)) return 0.0f;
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
                    *reinterpret_cast<uint32_t*>(out + row_off + c) = qsa_ptx::pack_bf16x2(v0, v1);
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
    qsa_ptx::pdl_trigger();
}
// Per-query sparse fallback when seqlen_q > 1 and sparse_per_query != 0
template <bool IsFp4Kv = false, bool IsFp8Kv = false, bool IsFp8K_Fp4V = false>
__global__ void __launch_bounds__(256) qsa_sparse_per_query_kernel(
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
    int32_t head_dim,
    float scale,
    int32_t dense_bypass_len
) {
    static_assert((IsFp4Kv ? 1 : 0) + (IsFp8Kv ? 1 : 0) + (IsFp8K_Fp4V ? 1 : 0) <= 1,
                  "KV storage modes are mutually exclusive");
    // 1 CTA per (query_token_in_batch, h_q)
    const int32_t q_glob = static_cast<int32_t>(blockIdx.x);
    const int32_t h_q = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    int32_t lo = 0, hi = batch_size;
    while (lo + 1 < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (cu_seqlens_q[mid] <= q_glob) lo = mid;
        else hi = mid;
    }
    const int32_t b_idx = lo;
    const int32_t q_start = cu_seqlens_q[b_idx];
    const int32_t seqlen_q = cu_seqlens_q[b_idx + 1] - q_start;
    const int32_t q_loc = q_glob - q_start;
    if (q_loc < 0 || q_loc >= seqlen_q) return;

    const int32_t k_start = block_tables ? 0 : cu_seqlens_kv[b_idx];
    const int32_t seqlen_kv = block_tables ? cu_seqlens_kv[b_idx] : (cu_seqlens_kv[b_idx + 1] - k_start);
    const int32_t q_align = q_loc + (seqlen_kv - seqlen_q);
    const int32_t h_kv = h_q / (q_heads / kv_heads);

    const int32_t causal_len = min(seqlen_kv, q_align + 1);
    const bool use_sparse = (token_indices != nullptr && num_selected_kv != nullptr &&
                             causal_len > dense_bypass_len && num_selected_kv[q_glob] < causal_len);
    const int32_t n_iters = use_sparse ? num_selected_kv[q_glob] : causal_len;
    const int32_t* q_tok_idx = use_sparse ? (token_indices + static_cast<int64_t>(q_glob) * sparse_stride) : nullptr;

    extern __shared__ float s_q_and_tmp[];
    float* s_q = s_q_and_tmp;
    float* s_red = s_q_and_tmp + head_dim;

    const int64_t q_off = (static_cast<int64_t>(q_glob) * q_heads + h_q) * head_dim;
    for (int32_t d = tid; d < head_dim; d += 256) {
        s_q[d] = qwen::bf16_to_f32(__ldg(q + q_off + d));
    }
    __syncthreads();

    // head_dim <= 256 -> each thread holds at most 1 output dim
    float o_val = 0.0f;
    float m_log2 = qsa_ptx::kNegInf;
    float l_sum = 0.0f;
    const float scale_log2 = scale * qsa_ptx::kLog2E;

    for (int32_t p = 0; p < n_iters; ++p) {
        const int32_t k_loc = use_sparse ? q_tok_idx[p] : p;
        if (k_loc < 0 || k_loc >= seqlen_kv || k_loc > q_align) continue;
        int64_t phys_tok = 0;
        if (block_tables && block_size > 0) {
            const int32_t blk_idx = k_loc / block_size;
            const int32_t blk_off = k_loc - blk_idx * block_size;
            if (!IsFp4Kv && blk_idx >= max_blocks_per_seq) continue;
            const int32_t phys_blk = block_tables[static_cast<int64_t>(b_idx) * max_blocks_per_seq + blk_idx];
            if (!IsFp4Kv && phys_blk < 0) continue;
            phys_tok = static_cast<int64_t>(phys_blk) * block_size + blk_off;
        } else {
            phys_tok = static_cast<int64_t>(k_start) + k_loc;
        }
        const int64_t head_slot = phys_tok * kv_heads + h_kv;
        if constexpr (IsFp4Kv) {
            const int32_t row_bytes_fp4 = nvfp4_row_bytes(head_dim);
            const uint8_t* k_row = static_cast<const uint8_t*>(k_raw) + head_slot * row_bytes_fp4;
            const uint8_t* v_row = static_cast<const uint8_t*>(v_raw) + head_slot * row_bytes_fp4;
            float dot = 0.0f;
            for (int32_t d = tid; d < head_dim; d += 256) {
                dot = fmaf(s_q[d], dequant_nvfp4_elem(k_row, d, head_dim), dot);
            }
            dot = qwen::block_sum(dot, s_red) * scale_log2;

            if (dot > m_log2) {
                const float alpha = (m_log2 > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(m_log2 - dot) : 0.0f;
                o_val *= alpha;
                l_sum = l_sum * alpha + 1.0f;
                m_log2 = dot;
                if (tid < head_dim) {
                    o_val += dequant_nvfp4_elem(v_row, tid, head_dim);
                }
            } else {
                const float w = qsa_ptx::fa4_poly_exp2f(dot - m_log2);
                l_sum += w;
                if (tid < head_dim) {
                    o_val = fmaf(w, dequant_nvfp4_elem(v_row, tid, head_dim), o_val);
                }
            }
        } else if constexpr (IsFp8Kv) {
            const int32_t row_bytes_fp8 = fp8kv_row_bytes(head_dim);
            const uint8_t* k_row = static_cast<const uint8_t*>(k_raw) + head_slot * row_bytes_fp8;
            const uint8_t* v_row = static_cast<const uint8_t*>(v_raw) + head_slot * row_bytes_fp8;
            float dot = 0.0f;
            for (int32_t d = tid; d < head_dim; d += 256) {
                dot = fmaf(s_q[d], dequant_fp8kv_elem(k_row, d, head_dim), dot);
            }
            dot = qwen::block_sum(dot, s_red) * scale_log2;

            if (dot > m_log2) {
                const float alpha = (m_log2 > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(m_log2 - dot) : 0.0f;
                o_val *= alpha;
                l_sum = l_sum * alpha + 1.0f;
                m_log2 = dot;
                if (tid < head_dim) {
                    o_val += dequant_fp8kv_elem(v_row, tid, head_dim);
                }
            } else {
                const float w = qsa_ptx::fa4_poly_exp2f(dot - m_log2);
                l_sum += w;
                if (tid < head_dim) {
                    o_val = fmaf(w, dequant_fp8kv_elem(v_row, tid, head_dim), o_val);
                }
            }
        } else if constexpr (IsFp8K_Fp4V) {
            const int32_t row_bytes_fp8 = fp8kv_row_bytes(head_dim);
            const int32_t row_bytes_fp4 = nvfp4_row_bytes(head_dim);
            const uint8_t* k_row = static_cast<const uint8_t*>(k_raw) + head_slot * row_bytes_fp8;
            const uint8_t* v_row = static_cast<const uint8_t*>(v_raw) + head_slot * row_bytes_fp4;
            float dot = 0.0f;
            for (int32_t d = tid; d < head_dim; d += 256) {
                dot = fmaf(s_q[d], dequant_fp8kv_elem(k_row, d, head_dim), dot);
            }
            dot = qwen::block_sum(dot, s_red) * scale_log2;

            if (dot > m_log2) {
                const float alpha = (m_log2 > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(m_log2 - dot) : 0.0f;
                o_val *= alpha;
                l_sum = l_sum * alpha + 1.0f;
                m_log2 = dot;
                if (tid < head_dim) {
                    o_val += dequant_nvfp4_elem(v_row, tid, head_dim);
                }
            } else {
                const float w = qsa_ptx::fa4_poly_exp2f(dot - m_log2);
                l_sum += w;
                if (tid < head_dim) {
                    o_val = fmaf(w, dequant_nvfp4_elem(v_row, tid, head_dim), o_val);
                }
            }
        } else {
            const uint16_t* k_row = static_cast<const uint16_t*>(k_raw) + head_slot * head_dim;
            const uint16_t* v_row = static_cast<const uint16_t*>(v_raw) + head_slot * head_dim;

            float dot = 0.0f;
            for (int32_t d = tid; d < head_dim; d += 256) {
                dot = fmaf(s_q[d], qwen::bf16_to_f32(__ldg(k_row + d)), dot);
            }
            dot = qwen::block_sum(dot, s_red) * scale_log2;

            if (dot > m_log2) {
                const float alpha = (m_log2 > qsa_ptx::kNegInfGuard) ? qsa_ptx::fa4_poly_exp2f(m_log2 - dot) : 0.0f;
                o_val *= alpha;
                l_sum = l_sum * alpha + 1.0f;
                m_log2 = dot;
                if (tid < head_dim) {
                    o_val += qwen::bf16_to_f32(__ldg(v_row + tid));
                }
            } else {
                const float w = qsa_ptx::fa4_poly_exp2f(dot - m_log2);
                l_sum += w;
                if (tid < head_dim) {
                    o_val = fmaf(w, qwen::bf16_to_f32(__ldg(v_row + tid)), o_val);
                }
            }
        }
    }

    if (tid < head_dim) {
        float val = (l_sum > 0.0f) ? (o_val * qsa_ptx::fa4_rcpf(l_sum)) : 0.0f;
        if (gate) {
            val *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(gate + q_off + tid)));
        }
        out[q_off + tid] = qwen::f32_to_bf16(val);
    }
}

// ---------------------------------------------------------------------------
// GQA 16Q / 2KV Split-KV FlashDecoding
// 1 CTA per (seq, kv_head, kv_split), holding 8 Q heads per CTA (8x KV BW amp),
// fused * sigmoid(gate) in reduction epilogue.
// ---------------------------------------------------------------------------

constexpr int32_t kSplitKvTile = 16;

// High-bandwidth Split-KV Decode Kernel:
// - Hoisted power-of-2 block_size shift + single cooperative resolve_tile per 16 tokens.
// - For FP4 KV: stages raw NVFP4 rows via cp.async (4.9 KiB SMEM for D=256!) with pipelined
//   K/V overlap (loads V(t) during Q·K(t), loads K(t+1) during P·V(t)), SM120a hardware
//   cvt.rn.f16x2.e2m1x2, and factored per-16 scale multiply (1 mul per 8 elems instead of 8).
// - Batched 16-token softmax (at most 1 o_reg rescale per 16 tokens) + vectorized float4 partial_out stores.
template <int32_t D_HEAD, bool IsFp4Kv = false, bool IsFp8Kv = false, bool IsFp8K_Fp4V = false>
__global__ void __launch_bounds__(256) qsa_split_kv_decode_kernel(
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
    static_assert((IsFp4Kv ? 1 : 0) + (IsFp8Kv ? 1 : 0) + (IsFp8K_Fp4V ? 1 : 0) <= 1,
                  "KV storage modes are mutually exclusive");
    qsa_ptx::pdl_wait();
    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gqa_ratio = q_heads / kv_heads; // 8 for 16Q / 2KV
    const int32_t qh_base = kv_head * gqa_ratio;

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
        qsa_ptx::pdl_trigger();
        return;
    }

    constexpr int32_t kRowBytesFp4 = (D_HEAD >> 1) + (D_HEAD >> 4); // 144, 72, 36
    constexpr int32_t kFp4ChunksPerRow = 9;
    constexpr int32_t kFp4ChunkBytes = kRowBytesFp4 / kFp4ChunksPerRow; // 16, 8, 4
    constexpr int32_t kRowBytesFp8 = fp8kv_row_bytes_c<D_HEAD>(); // 272, 144, 80
    constexpr int32_t kFp8ChunksPerRow = kRowBytesFp8 / 16; // 17, 9, 5 (16B cp.async chunks)
    constexpr int32_t kDataBytes = D_HEAD >> 1;
    constexpr int32_t kStride = D_HEAD + 8;
    constexpr int32_t kElemsPerLane = D_HEAD / 32; // 8 (D=256), 4 (D=128), 2 (D=64)
    constexpr int32_t kKMode = IsFp4Kv ? 1 : ((IsFp8Kv || IsFp8K_Fp4V) ? 2 : 0);
    constexpr int32_t kVMode = (IsFp4Kv || IsFp8K_Fp4V) ? 1 : (IsFp8Kv ? 2 : 0);

    __shared__ alignas(16) uint8_t sK_fp4[IsFp4Kv ? (kSplitKvTile * kRowBytesFp4) : 16];
    __shared__ alignas(16) uint8_t sV_fp4[(IsFp4Kv || IsFp8K_Fp4V) ? (kSplitKvTile * kRowBytesFp4) : 16];
    __shared__ alignas(16) uint8_t sK_fp8[(IsFp8Kv || IsFp8K_Fp4V) ? (kSplitKvTile * kRowBytesFp8) : 16];
    __shared__ alignas(16) uint8_t sV_fp8[IsFp8Kv ? (kSplitKvTile * kRowBytesFp8) : 16];
    __shared__ alignas(16) uint16_t sK_bf16[(IsFp4Kv || IsFp8Kv || IsFp8K_Fp4V) ? 8 : (kSplitKvTile * kStride)];
    __shared__ alignas(16) uint16_t sV_bf16[(IsFp4Kv || IsFp8Kv || IsFp8K_Fp4V) ? 8 : (kSplitKvTile * kStride)];
    __shared__ int64_t s_hs[2][kSplitKvTile];
    __shared__ uint8_t s_valid[2][kSplitKvTile];

    int32_t contig_k_base = 0;
    if (block_tables == nullptr) {
        for (int32_t s = 0; s < seq_idx; ++s) contig_k_base += context_lens[s];
    }
    const bool pow2_blk = (block_size > 0) && ((block_size & (block_size - 1)) == 0);
    const int32_t blk_shift = pow2_blk ? (__ffs(block_size) - 1) : 0;
    const int32_t blk_mask = block_size - 1;
    const int32_t* req_blk_tbl = block_tables ? (block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq) : nullptr;
    const bool kv_aligned = IsFp8K_Fp4V
        ? (((reinterpret_cast<uintptr_t>(k_raw) & 15u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(v_raw) & static_cast<uintptr_t>(kFp4ChunkBytes - 1)) == 0u))
        : IsFp8Kv
        ? (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) & 15u) == 0u)
        : IsFp4Kv
        ? (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) &
            static_cast<uintptr_t>(kFp4ChunkBytes - 1)) == 0u)
        : (((reinterpret_cast<uintptr_t>(k_raw) | reinterpret_cast<uintptr_t>(v_raw)) & 15u) == 0u);
    const float scale_log2 = scale * qsa_ptx::kLog2E;

    auto resolve_tile = [&](int32_t tile_start, int32_t buf) {
        if (tid < kSplitKvTile) {
            const int32_t iter_pos = tile_start + tid;
            const int32_t k_loc = (iter_pos < split_end)
                ? (use_sparse ? __ldg(seq_tok_idx + iter_pos) : iter_pos)
                : -1;
            bool valid = (iter_pos < split_end && k_loc >= 0 && k_loc < ctx_len);
            int64_t phys_tok = 0;
            if (valid && req_blk_tbl && block_size > 0) {
                const int32_t blk_idx = pow2_blk ? (k_loc >> blk_shift) : (k_loc / block_size);
                const int32_t blk_off = pow2_blk ? (k_loc & blk_mask) : (k_loc - blk_idx * block_size);
                if (!IsFp4Kv && blk_idx >= max_blocks_per_seq) {
                    valid = false;
                } else {
                    const int32_t phys_blk = __ldg(req_blk_tbl + blk_idx);
                    if (!IsFp4Kv && phys_blk < 0) {
                        valid = false;
                    } else {
                        phys_tok = static_cast<int64_t>(phys_blk) * block_size + blk_off;
                    }
                }
            } else if (valid) {
                phys_tok = static_cast<int64_t>(contig_k_base) + k_loc;
            }
            s_valid[buf][tid] = valid ? 1u : 0u;
            if (valid) {
                s_hs[buf][tid] = phys_tok * kv_heads + kv_head;
            } else {
                s_hs[buf][tid] = -1;
            }
        }
    };

    auto load_k_buf = [&](int32_t buf) {
        void* dst = nullptr;
        if constexpr (IsFp4Kv) dst = sK_fp4;
        else if constexpr (IsFp8Kv || IsFp8K_Fp4V) dst = sK_fp8;
        else dst = sK_bf16;
        qsa_load_kv_smem_mode<kKMode, D_HEAD, kSplitKvTile, 256, kStride>(k_raw, dst, s_hs[buf], tid, kv_aligned);
    };
    auto load_v_buf = [&](int32_t buf) {
        void* dst = nullptr;
        if constexpr (IsFp4Kv || IsFp8K_Fp4V) dst = sV_fp4;
        else if constexpr (IsFp8Kv) dst = sV_fp8;
        else dst = sV_bf16;
        qsa_load_kv_smem_mode<kVMode, D_HEAD, kSplitKvTile, 256, kStride>(v_raw, dst, s_hs[buf], tid, kv_aligned);
    };

    const int32_t head_passes = (gqa_ratio + 7) >> 3;
    for (int32_t hp = 0; hp < head_passes; ++hp) {
        const int32_t local_qh = hp * 8 + warp;
        const bool active_warp = (local_qh < gqa_ratio);
        const int32_t qh = qh_base + local_qh;

        float q_reg[kElemsPerLane] = {};
        float o_reg[kElemsPerLane] = {};
        if (active_warp) {
            const uint16_t* q_ptr = q + (static_cast<int64_t>(seq_idx) * q_heads + qh) * D_HEAD + lane * kElemsPerLane;
            if constexpr (kElemsPerLane == 8) {
                if ((reinterpret_cast<uintptr_t>(q_ptr) & 15u) == 0u) {
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_ptr));
                    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        q_reg[i * 2 + 0] = qwen::bf16_to_f32(static_cast<uint16_t>(qw[i] & 0xFFFFu));
                        q_reg[i * 2 + 1] = qwen::bf16_to_f32(static_cast<uint16_t>(qw[i] >> 16));
                    }
                } else {
                    #pragma unroll
                    for (int32_t j = 0; j < 8; ++j) q_reg[j] = qwen::bf16_to_f32(__ldg(q_ptr + j));
                }
            } else {
                #pragma unroll
                for (int32_t j = 0; j < kElemsPerLane; ++j) {
                    q_reg[j] = qwen::bf16_to_f32(__ldg(q_ptr + j));
                }
            }
        }
        float m_log2 = qsa_ptx::kNegInf;
        float l_sum = 0.0f;

        // Prologue: resolve & load K for tile 0.
        resolve_tile(split_start, 0);
        __syncthreads();
        load_k_buf(0);
        if (kv_aligned) {
            qsa_ptx::cp_async_commit();
            qsa_ptx::cp_async_wait<0>();
        }
        __syncthreads();

        for (int32_t ti = 0, tile_start = split_start; tile_start < split_end; ++ti, tile_start += kSplitKvTile) {
            const int32_t cur_buf = ti & 1;
            const int32_t nxt_buf = cur_buf ^ 1;
            const int32_t tile_cnt = min(kSplitKvTile, split_end - tile_start);
            const int32_t next_start = tile_start + kSplitKvTile;
            const bool has_next = (next_start < split_end);

            // Overlap async V(cur) fetch + next tile address resolution with Q·K(cur).
            load_v_buf(cur_buf);
            if (kv_aligned) {
                qsa_ptx::cp_async_commit();
            }
            if (has_next) {
                resolve_tile(next_start, nxt_buf);
            }

            float scores[kSplitKvTile];
            bool skip_tile = false;
            if (active_warp) {
                float tile_max = qsa_ptx::kNegInf;
                for (int32_t r = 0; r < tile_cnt; ++r) {
                    if (s_valid[cur_buf][r] == 0u) {
                        scores[r] = qsa_ptx::kNegInf;
                        continue;
                    }
                    float dot = 0.0f;
                    if constexpr (IsFp4Kv) {
                        const uint8_t* k_row = sK_fp4 + r * kRowBytesFp4;
                        float k_f[kElemsPerLane];
                        float sc_k = 0.0f;
                        if constexpr (kElemsPerLane == 8) {
                            const uint32_t w4 = *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
                            qsa_e2m1_x8_to_f32x8(w4, k_f);
                            sc_k = qsa_fp8_e4m3_to_f32(k_row[kDataBytes + (lane >> 1)]);
                        } else if constexpr (kElemsPerLane == 4) {
                            const uint16_t w2 = *reinterpret_cast<const uint16_t*>(k_row + lane * 2);
                            qsa_e2m1_x4_to_f32x4(w2, k_f);
                            sc_k = qsa_fp8_e4m3_to_f32(k_row[kDataBytes + (lane >> 2)]);
                        } else {
                            qsa_e2m1_x2_to_f32x2(k_row[lane], k_f);
                            sc_k = qsa_fp8_e4m3_to_f32(k_row[kDataBytes + (lane >> 3)]);
                        }
                        #pragma unroll
                        for (int32_t j = 0; j < kElemsPerLane; ++j) {
                            dot = fmaf(q_reg[j], k_f[j], dot);
                        }
                        // All kElemsPerLane elements in this lane belong to the same 16-elem scale block!
                        dot *= sc_k;
                    } else if constexpr (IsFp8Kv || IsFp8K_Fp4V) {
                        const uint8_t* k_row = sK_fp8 + r * kRowBytesFp8;
                        float k_f[kElemsPerLane];
                        if constexpr (kElemsPerLane == 8) {
                            const uint2 w8 = *reinterpret_cast<const uint2*>(k_row + lane * 8);
                            qsa_fp8x8_to_f32x8(w8, k_f);
                        } else if constexpr (kElemsPerLane == 4) {
                            const uint32_t w4 = *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
                            qsa_fp8x4_to_f32x4(w4, k_f);
                        } else {
                            const uint16_t w2 = *reinterpret_cast<const uint16_t*>(k_row + lane * 2);
                            qsa_fp8x2_to_f32x2(w2, k_f);
                        }
                        #pragma unroll
                        for (int32_t j = 0; j < kElemsPerLane; ++j) {
                            dot = fmaf(q_reg[j], k_f[j], dot);
                        }
                        // Single F32 row scale, factored out of the dot like FP4.
                        dot *= *reinterpret_cast<const float*>(k_row + D_HEAD);
                    } else {
                        const uint16_t* k_smem = sK_bf16 + r * kStride + lane * kElemsPerLane;
                        if constexpr (kElemsPerLane == 8) {
                            const uint4 kv = *reinterpret_cast<const uint4*>(k_smem);
                            const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
                            #pragma unroll
                            for (int32_t i = 0; i < 4; ++i) {
                                dot = fmaf(q_reg[i * 2 + 0], qwen::bf16_to_f32(static_cast<uint16_t>(kw[i] & 0xFFFFu)), dot);
                                dot = fmaf(q_reg[i * 2 + 1], qwen::bf16_to_f32(static_cast<uint16_t>(kw[i] >> 16)), dot);
                            }
                        } else {
                            #pragma unroll
                            for (int32_t j = 0; j < kElemsPerLane; ++j) {
                                dot = fmaf(q_reg[j], qwen::bf16_to_f32(k_smem[j]), dot);
                            }
                        }
                    }
                    const float sc_log2 = qsa_ptx::warp_sum(dot) * scale_log2;
                    scores[r] = sc_log2;
                    tile_max = fmaxf(tile_max, sc_log2);
                }

                // ModelOpt A4 (FlashSkipSoftmax): warp-uniform tile skip when tile_max << running m_log2.
                if (skip_log2_thresh > -1e30f && m_log2 > qsa_ptx::kNegInfGuard &&
                    (!(tile_max > qsa_ptx::kNegInfGuard) || ((tile_max - m_log2) < skip_log2_thresh))) {
                    skip_tile = true;
                }

                // Batched online softmax rescale: at most ONCE per 16 tokens!
                if (!skip_tile && tile_max > m_log2) {
                    const float alpha = (m_log2 > qsa_ptx::kNegInfGuard)
                        ? qsa_ptx::fa4_poly_exp2f(m_log2 - tile_max)
                        : 0.0f;
                    #pragma unroll
                    for (int32_t j = 0; j < kElemsPerLane; ++j) {
                        o_reg[j] *= alpha;
                    }
                    l_sum *= alpha;
                    m_log2 = tile_max;
                }
            }

            if (kv_aligned) {
                qsa_ptx::cp_async_wait<0>();
            }
            __syncthreads();

            // Overlap async K(next) fetch with P·V(cur)!
            if (has_next) {
                load_k_buf(nxt_buf);
                if (kv_aligned) {
                    qsa_ptx::cp_async_commit();
                }
            }

            if (active_warp && !skip_tile) {
                for (int32_t r = 0; r < tile_cnt; ++r) {
                    if (s_valid[cur_buf][r] == 0u || !(scores[r] > qsa_ptx::kNegInfGuard)) continue;
                    const float w = qsa_ptx::fa4_poly_exp2f(scores[r] - m_log2);
                    l_sum += w;
                    if constexpr (IsFp4Kv || IsFp8K_Fp4V) {
                        const uint8_t* v_row = sV_fp4 + r * kRowBytesFp4;
                        float v_f[kElemsPerLane];
                        float sc_v = 0.0f;
                        if constexpr (kElemsPerLane == 8) {
                            const uint32_t w4 = *reinterpret_cast<const uint32_t*>(v_row + lane * 4);
                            qsa_e2m1_x8_to_f32x8(w4, v_f);
                            sc_v = qsa_fp8_e4m3_to_f32(v_row[kDataBytes + (lane >> 1)]);
                        } else if constexpr (kElemsPerLane == 4) {
                            const uint16_t w2 = *reinterpret_cast<const uint16_t*>(v_row + lane * 2);
                            qsa_e2m1_x4_to_f32x4(w2, v_f);
                            sc_v = qsa_fp8_e4m3_to_f32(v_row[kDataBytes + (lane >> 2)]);
                        } else {
                            qsa_e2m1_x2_to_f32x2(v_row[lane], v_f);
                            sc_v = qsa_fp8_e4m3_to_f32(v_row[kDataBytes + (lane >> 3)]);
                        }
                        const float w_sc = w * sc_v;
                        #pragma unroll
                        for (int32_t j = 0; j < kElemsPerLane; ++j) {
                            o_reg[j] = fmaf(w_sc, v_f[j], o_reg[j]);
                        }
                    } else if constexpr (IsFp8Kv) {
                        const uint8_t* v_row = sV_fp8 + r * kRowBytesFp8;
                        float v_f[kElemsPerLane];
                        if constexpr (kElemsPerLane == 8) {
                            const uint2 w8 = *reinterpret_cast<const uint2*>(v_row + lane * 8);
                            qsa_fp8x8_to_f32x8(w8, v_f);
                        } else if constexpr (kElemsPerLane == 4) {
                            const uint32_t w4 = *reinterpret_cast<const uint32_t*>(v_row + lane * 4);
                            qsa_fp8x4_to_f32x4(w4, v_f);
                        } else {
                            const uint16_t w2 = *reinterpret_cast<const uint16_t*>(v_row + lane * 2);
                            qsa_fp8x2_to_f32x2(w2, v_f);
                        }
                        const float w_sc = w * (*reinterpret_cast<const float*>(v_row + D_HEAD));
                        #pragma unroll
                        for (int32_t j = 0; j < kElemsPerLane; ++j) {
                            o_reg[j] = fmaf(w_sc, v_f[j], o_reg[j]);
                        }
                    } else {
                        const uint16_t* v_smem = sV_bf16 + r * kStride + lane * kElemsPerLane;
                        if constexpr (kElemsPerLane == 8) {
                            const uint4 vv = *reinterpret_cast<const uint4*>(v_smem);
                            const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
                            #pragma unroll
                            for (int32_t i = 0; i < 4; ++i) {
                                o_reg[i * 2 + 0] = fmaf(w, qwen::bf16_to_f32(static_cast<uint16_t>(vw[i] & 0xFFFFu)), o_reg[i * 2 + 0]);
                                o_reg[i * 2 + 1] = fmaf(w, qwen::bf16_to_f32(static_cast<uint16_t>(vw[i] >> 16)), o_reg[i * 2 + 1]);
                            }
                        } else {
                            #pragma unroll
                            for (int32_t j = 0; j < kElemsPerLane; ++j) {
                                o_reg[j] = fmaf(w, qwen::bf16_to_f32(v_smem[j]), o_reg[j]);
                            }
                        }
                    }
                }
            }

            if (has_next) {
                if (kv_aligned) {
                    qsa_ptx::cp_async_wait<0>();
                }
                __syncthreads();
            }
        }

        if (active_warp) {
            const float inv_l = (l_sum > 0.0f) ? qsa_ptx::fa4_rcpf(l_sum) : 0.0f;
            float* p_out = partial_out + ((static_cast<int64_t>(seq_idx) * num_splits + split_idx) * q_heads + qh) * D_HEAD
                         + lane * kElemsPerLane;
            if constexpr (kElemsPerLane == 8) {
                *reinterpret_cast<float4*>(p_out + 0) = make_float4(
                    o_reg[0] * inv_l, o_reg[1] * inv_l, o_reg[2] * inv_l, o_reg[3] * inv_l);
                *reinterpret_cast<float4*>(p_out + 4) = make_float4(
                    o_reg[4] * inv_l, o_reg[5] * inv_l, o_reg[6] * inv_l, o_reg[7] * inv_l);
            } else if constexpr (kElemsPerLane == 4) {
                *reinterpret_cast<float4*>(p_out) = make_float4(
                    o_reg[0] * inv_l, o_reg[1] * inv_l, o_reg[2] * inv_l, o_reg[3] * inv_l);
            } else {
                *reinterpret_cast<float2*>(p_out) = make_float2(o_reg[0] * inv_l, o_reg[1] * inv_l);
            }
            if (lane == 0) {
                const int64_t lse_off = (static_cast<int64_t>(seq_idx) * num_splits + split_idx) * q_heads + qh;
                partial_lse[lse_off] = (l_sum > 0.0f) ? ((m_log2 + log2f(l_sum)) * qsa_ptx::kLn2) : -INFINITY;
            }
        }
        if (hp + 1 < head_passes) {
            __syncthreads();
        }
    }
    qsa_ptx::pdl_trigger();
}

// Multi-CTA, 16-way split-parallel vectorized reduction with cooperative 1-pass LSE weights
// and fused sigmoid(gate) epilogue. Each CTA handles 64 head_dim columns (4 CTAs/head for D=256).
__global__ void __launch_bounds__(256) qsa_split_kv_reduce_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    int32_t num_splits,
    int32_t q_heads,
    int32_t head_dim,
    int32_t d_chunks
) {
    qsa_ptx::pdl_wait();
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    if (d_chunks > 0 && (head_dim & 63) == 0 && num_splits <= 64) {
        const int32_t bx = static_cast<int32_t>(blockIdx.x);
        const int32_t qh = bx / d_chunks;
        const int32_t d_chunk = bx - qh * d_chunks;
        const int32_t d_base = d_chunk * 64;

        __shared__ float s_w[64];
        __shared__ float s_warp_buf[2];
        __shared__ float4 s_red[8][16];

        // Cooperative 1-pass LSE softmax weights across splits 0..num_splits-1 (warps 0 & 1).
        const int32_t warp = tid >> 5;
        const int32_t lane = tid & 31;
        float my_lse = -INFINITY;
        if (tid < num_splits) {
            my_lse = __ldg(partial_lse + (static_cast<int64_t>(seq_idx) * num_splits + tid) * q_heads + qh);
        }
        if (warp < 2) {
            const float wm = qsa_ptx::warp_max(my_lse);
            if (lane == 0) s_warp_buf[warp] = wm;
        }
        __syncthreads();

        const float max_lse = fmaxf(s_warp_buf[0], s_warp_buf[1]);
        float my_w = 0.0f;
        if (tid < num_splits && isfinite(max_lse) && isfinite(my_lse)) {
            my_w = qsa_ptx::fa4_poly_exp2f((my_lse - max_lse) * qsa_ptx::kLog2E);
        }
        if (warp < 2) {
            const float ws = qsa_ptx::warp_sum(my_w);
            if (lane == 0) s_warp_buf[warp] = ws;
        }
        __syncthreads();

        const float sum_w = s_warp_buf[0] + s_warp_buf[1];
        const float inv_sum_w = (sum_w > 0.0f) ? qsa_ptx::fa4_rcpf(sum_w) : 0.0f;
        if (tid < 64) {
            s_w[tid] = my_w * inv_sum_w;
        }
        __syncthreads();

        // 16 split-groups x 16 float4 vectors (64 floats) -> 4 float4 loads per thread at 64 splits!
        const int32_t sg = tid >> 4;
        const int32_t dv = tid & 15;
        const int64_t s_stride = static_cast<int64_t>(q_heads) * head_dim;
        const float* po_base = partial_out +
            (static_cast<int64_t>(seq_idx) * num_splits * q_heads + qh) * head_dim + d_base + dv * 4;

        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int32_t s = sg; s < num_splits; s += 16) {
            const float w = s_w[s];
            if (w > 0.0f) {
                const float4 v = *reinterpret_cast<const float4*>(po_base + static_cast<int64_t>(s) * s_stride);
                acc.x = fmaf(w, v.x, acc.x);
                acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z);
                acc.w = fmaf(w, v.w, acc.w);
            }
        }

        // Pair-reduce within each warp (sg = 2*warp + 0 and 2*warp + 1 share the same dv).
        acc.x += __shfl_down_sync(0xFFFFFFFFu, acc.x, 16);
        acc.y += __shfl_down_sync(0xFFFFFFFFu, acc.y, 16);
        acc.z += __shfl_down_sync(0xFFFFFFFFu, acc.z, 16);
        acc.w += __shfl_down_sync(0xFFFFFFFFu, acc.w, 16);
        if (lane < 16) {
            s_red[warp][dv] = acc;
        }
        __syncthreads();

        if (tid < 16) {
            float4 tot = s_red[0][tid];
            #pragma unroll
            for (int32_t w = 1; w < 8; ++w) {
                const float4 r = s_red[w][tid];
                tot.x += r.x; tot.y += r.y; tot.z += r.z; tot.w += r.w;
            }
            const int64_t out_off = (static_cast<int64_t>(seq_idx) * q_heads + qh) * head_dim + d_base + tid * 4;
            if (gate != nullptr) {
                const uint16_t* gp = gate + out_off;
                if ((reinterpret_cast<uintptr_t>(gp) & 7u) == 0u) {
                    const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gp));
                    tot.x *= qwen::sigmoid(qwen::bf16_to_f32(static_cast<uint16_t>(gv.x & 0xFFFFu)));
                    tot.y *= qwen::sigmoid(qwen::bf16_to_f32(static_cast<uint16_t>(gv.x >> 16)));
                    tot.z *= qwen::sigmoid(qwen::bf16_to_f32(static_cast<uint16_t>(gv.y & 0xFFFFu)));
                    tot.w *= qwen::sigmoid(qwen::bf16_to_f32(static_cast<uint16_t>(gv.y >> 16)));
                } else {
                    tot.x *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(gp + 0)));
                    tot.y *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(gp + 1)));
                    tot.z *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(gp + 2)));
                    tot.w *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(gp + 3)));
                }
            }
            uint16_t* op = out + out_off;
            const uint32_t p0 = qsa_ptx::pack_bf16x2(tot.x, tot.y);
            const uint32_t p1 = qsa_ptx::pack_bf16x2(tot.z, tot.w);
            if ((reinterpret_cast<uintptr_t>(op) & 7u) == 0u) {
                *reinterpret_cast<uint2*>(op) = make_uint2(p0, p1);
            } else {
                op[0] = static_cast<uint16_t>(p0 & 0xFFFFu);
                op[1] = static_cast<uint16_t>(p0 >> 16);
                op[2] = static_cast<uint16_t>(p1 & 0xFFFFu);
                op[3] = static_cast<uint16_t>(p1 >> 16);
            }
        }
        qsa_ptx::pdl_trigger();
        return;
    }

    // Generic fallback for non-multiple-of-64 head_dim or num_splits > 64.
    const int32_t qh = static_cast<int32_t>(blockIdx.x);
    const int32_t d = tid;
    if (d >= head_dim) { qsa_ptx::pdl_trigger(); return; }

    float max_lse = -INFINITY;
    for (int32_t s = 0; s < num_splits; ++s) {
        const float lse = partial_lse[(static_cast<int64_t>(seq_idx) * num_splits + s) * q_heads + qh];
        max_lse = fmaxf(max_lse, lse);
    }

    float acc = 0.0f;
    float sum_w = 0.0f;
    if (isfinite(max_lse)) {
        for (int32_t s = 0; s < num_splits; ++s) {
            const float lse = partial_lse[(static_cast<int64_t>(seq_idx) * num_splits + s) * q_heads + qh];
            if (!isfinite(lse)) continue;
            const float w = qsa_ptx::fa4_poly_exp2f((lse - max_lse) * qsa_ptx::kLog2E);
            const float po = partial_out[((static_cast<int64_t>(seq_idx) * num_splits + s) * q_heads + qh) * head_dim + d];
            acc = fmaf(w, po, acc);
            sum_w += w;
        }
    }

    float val = (sum_w > 0.0f) ? (acc * qsa_ptx::fa4_rcpf(sum_w)) : 0.0f;
    const int64_t out_off = (static_cast<int64_t>(seq_idx) * q_heads + qh) * head_dim + d;
    if (gate != nullptr) {
        val *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(gate + out_off)));
    }
    out[out_off] = qwen::f32_to_bf16(val);
    qsa_ptx::pdl_trigger();
}

} // namespace qwen::qsa
