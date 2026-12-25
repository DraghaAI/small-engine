#include "qwen_dflash2.hpp"
#include "qwen_common.cuh"
#include "qwen_dense_nvfp4.cuh"
#include "qwen_test_utils.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <vector>

QWEN_LAST_ERROR(dflash2)

namespace {

// ---------------------------------------------------------------------------
// Per-device cached scratch pools (CUDA-graph safe after warmup)
// ---------------------------------------------------------------------------

struct ScratchPool {
    struct Entry {
        int dev = -1;
        void* ptr = nullptr;
        size_t bytes = 0;
    };
    size_t initial_bytes;
    std::mutex mu;
    std::array<Entry, 16> entries{};
    size_t count = 0;
    // Retain superseded buffers so pointers baked into earlier CUDA graphs never dangle.
    std::array<void*, 64> retired{};
    size_t retired_count = 0;

    explicit ScratchPool(size_t min_initial_bytes = static_cast<size_t>(1u << 20))
        : initial_bytes(min_initial_bytes) {}

    cudaError_t acquire(size_t needed, void** out_ptr) {
        int dev = 0;
        cudaError_t err = cudaGetDevice(&dev);
        if (err != cudaSuccess) return err;
        std::lock_guard<std::mutex> lock(mu);
        for (size_t i = 0; i < count; ++i) {
            if (entries[i].dev == dev) {
                if (entries[i].bytes >= needed) {
                    *out_ptr = entries[i].ptr;
                    return cudaSuccess;
                }
                void* next_ptr = nullptr;
                const size_t alloc_bytes = std::max(needed, entries[i].bytes * 2);
                err = cudaMalloc(&next_ptr, alloc_bytes);
                if (err != cudaSuccess) return err;
                if (entries[i].ptr != nullptr && retired_count < retired.size()) {
                    retired[retired_count++] = entries[i].ptr;
                }
                entries[i].ptr = next_ptr;
                entries[i].bytes = alloc_bytes;
                *out_ptr = next_ptr;
                return cudaSuccess;
            }
        }
        void* ptr = nullptr;
        const size_t alloc_bytes = std::max(needed, initial_bytes);
        err = cudaMalloc(&ptr, alloc_bytes);
        if (err != cudaSuccess) return err;
        if (count < entries.size()) {
            entries[count++] = Entry{dev, ptr, alloc_bytes};
        }
        *out_ptr = ptr;
        return cudaSuccess;
    }
};

ScratchPool& block_attn_scratch_pool() {
    static ScratchPool pool;
    return pool;
}

ScratchPool& lm_head_topk_scratch_pool() {
    static ScratchPool pool;
    return pool;
}

ScratchPool& gemm_splitk_scratch_pool() {
    static ScratchPool pool;
    return pool;
}

ScratchPool& gemm_nvfp4_prefill_scratch_pool() {
    static ScratchPool pool;
    return pool;
}

inline bool is_sm120_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return false;
    }
    static std::atomic<int8_t> cached[16];
    int8_t v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        const bool ok =
            (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
            (major >= 12);
        v = ok ? 2 : 1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

// ---------------------------------------------------------------------------
// Small device math & warp helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t packed) {
    return make_float2(
        __uint_as_float((packed & 0xFFFFu) << 16),
        __uint_as_float(packed & 0xFFFF0000u));
}

__device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) return va > vb;
    return ia < ib;
}

__device__ __forceinline__ bool topk_worse_with_lane(
    float va, int32_t ia, int32_t la,
    float vb, int32_t ib, int32_t lb
) {
    if (va != vb) return va < vb;
    if (ia != ib) return ia > ib;
    return la < lb;
}

// Bitonic descending merge over 32 lanes (lanes 0..15 descending, lanes 16..31 ascending).
// On exit, all 32 lanes are sorted descending with ties broken by smaller index,
// so lanes 0..15 hold the exact sorted descending top-16.
__device__ __forceinline__ void bitonic_merge32_desc(float& v, int32_t& idx, int32_t lane) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
        const bool is_lo = (lane & stride) == 0;
        const bool other_better = topk_better(ov, oi, v, idx);
        if (is_lo ? other_better : !other_better) {
            v = ov;
            idx = oi;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Standard Qwen3 RMSNorm (x * rstd * w), Residual Add + RMSNorm, SwiGLU
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) dflash2_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out,
    int32_t rows,
    int32_t hidden,
    float eps
) {
    qwen::qwen_pdl_wait();
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint16_t* x_row = x + static_cast<int64_t>(row) * hidden;
    uint16_t* y_row = out + static_cast<int64_t>(row) * hidden;

    constexpr int32_t kRegCap = 16; // up to 4096 dims cached in regs
    float cached[kRegCap];
    int32_t n_reg = 0;
    float sum_sq = 0.0f;

    for (int32_t c = tid; c < hidden; c += 256) {
        const float v = qwen::bf16_to_f32(__ldg(x_row + c));
        sum_sq = qwen::f32_fma_rn(v, v, sum_sq);
        if (n_reg < kRegCap) {
            cached[n_reg++] = v;
        }
    }

    __shared__ float s_scratch[8];
    const float total_sq = qwen::block_sum(sum_sq, s_scratch);
    const float rstd = qwen::f32_rsqrt_rn(total_sq / static_cast<float>(hidden) + eps);

    int32_t idx = 0;
    for (int32_t c = tid; c < hidden; c += 256) {
        const float v = (idx < kRegCap) ? cached[idx] : qwen::bf16_to_f32(__ldg(x_row + c));
        ++idx;
        const float w = qwen::bf16_to_f32(__ldg(weight + c));
        y_row[c] = qwen::f32_to_bf16(v * rstd * w);
    }
    qwen::qwen_pdl_trigger();
}

__global__ void __launch_bounds__(256) dflash2_add_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ res_out,
    uint16_t* __restrict__ norm_out,
    int32_t rows,
    int32_t hidden,
    float eps
) {
    qwen::qwen_pdl_wait();
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t row_off = static_cast<int64_t>(row) * hidden;
    const uint16_t* res_row = residual + row_off;
    const uint16_t* x_row = x + row_off;
    uint16_t* rout = res_out + row_off;
    const bool do_norm = (norm_out != nullptr && weight != nullptr);

    constexpr int32_t kRegCap = 16;
    float cached[kRegCap];
    int32_t n_reg = 0;
    float sum_sq = 0.0f;

    for (int32_t c = tid; c < hidden; c += 256) {
        const float rv = qwen::bf16_to_f32(__ldg(res_row + c));
        const float xv = qwen::bf16_to_f32(__ldg(x_row + c));
        const uint16_t r_bf16 = qwen::f32_to_bf16(rv + xv);
        rout[c] = r_bf16;
        if (do_norm) {
            const float rf = qwen::bf16_to_f32(r_bf16);
            sum_sq = qwen::f32_fma_rn(rf, rf, sum_sq);
            if (n_reg < kRegCap) {
                cached[n_reg++] = rf;
            }
        }
    }

    if (do_norm) {
        __shared__ float s_scratch[8];
        const float total_sq = qwen::block_sum(sum_sq, s_scratch);
        const float rstd = qwen::f32_rsqrt_rn(total_sq / static_cast<float>(hidden) + eps);
        uint16_t* nout = norm_out + row_off;
        int32_t idx = 0;
        for (int32_t c = tid; c < hidden; c += 256) {
            const float rf = (idx < kRegCap) ? cached[idx] : qwen::bf16_to_f32(rout[c]);
            ++idx;
            const float w = qwen::bf16_to_f32(__ldg(weight + c));
            nout[c] = qwen::f32_to_bf16(rf * rstd * w);
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ void __launch_bounds__(256) dflash2_swiglu_bf16_kernel(
    const uint16_t* __restrict__ gate_up,
    uint16_t* __restrict__ out,
    int32_t rows,
    int32_t inter
) {
    qwen::qwen_pdl_wait();
    const int64_t total = static_cast<int64_t>(rows) * inter;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int32_t r = static_cast<int32_t>(idx / inter);
        const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * inter);
        const int64_t base = static_cast<int64_t>(r) * (2 * inter);
        const float g = qwen::bf16_to_f32(__ldg(gate_up + base + c));
        const float u = qwen::bf16_to_f32(__ldg(gate_up + base + inter + c));
        out[idx] = qwen::f32_to_bf16(qwen::silu(g) * u);
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 2. DFlashGroupedConv (prepare side 0, finish_add_rmsnorm side 1)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) dflash2_grouped_conv_prepare_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ proj,
    const uint16_t* __restrict__ base_kernel,
    uint16_t* __restrict__ out,
    int32_t tokens,
    int32_t hidden,
    int32_t block_size,
    int32_t taps,
    int32_t group_size
) {
    qwen::qwen_pdl_wait();
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= tokens) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t num_groups = hidden / group_size;
    const int32_t pos = t % block_size;
    const int32_t max_j = min(taps - 1, pos);
    const uint16_t* proj_side0 = proj + static_cast<int64_t>(t) * (2 * taps * num_groups);
    uint16_t* y_row = out + static_cast<int64_t>(t) * hidden;

    const bool vec8 =
        ((hidden & 7) == 0) &&
        ((group_size & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(base_kernel) |
           reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
    if (vec8) {
        const int32_t hidden_v8 = hidden >> 3;
        const int32_t gs_v8 = group_size >> 3;
        for (int32_t c8 = tid; c8 < hidden_v8; c8 += 256) {
            const int32_t g = c8 / gs_v8;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int32_t j = 0; j <= max_j; ++j) {
                const float d = qwen::bf16_to_f32(__ldg(proj_side0 + static_cast<int64_t>(j) * num_groups + g));
                const uint4 braw = __ldg(reinterpret_cast<const uint4*>(base_kernel + static_cast<int64_t>(j) * hidden) + c8);
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t - j) * hidden) + c8);
                const uint32_t bw[4] = {braw.x, braw.y, braw.z, braw.w};
                const uint32_t xw[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 bf = bf16x2_u32_to_f32x2(bw[q]);
                    const float2 xf = bf16x2_u32_to_f32x2(xw[q]);
                    acc[q * 2 + 0] = qwen::f32_fma_rn(bf.x + d, xf.x, acc[q * 2 + 0]);
                    acc[q * 2 + 1] = qwen::f32_fma_rn(bf.y + d, xf.y, acc[q * 2 + 1]);
                }
            }
            uint32_t ow[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t lo = static_cast<uint32_t>(qwen::f32_to_bf16(acc[q * 2 + 0]));
                const uint32_t hi = static_cast<uint32_t>(qwen::f32_to_bf16(acc[q * 2 + 1]));
                ow[q] = lo | (hi << 16);
            }
            reinterpret_cast<uint4*>(y_row)[c8] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        for (int32_t c = tid; c < hidden; c += 256) {
            const int32_t g = c / group_size;
            float acc = 0.0f;
            for (int32_t j = 0; j <= max_j; ++j) {
                const float b = qwen::bf16_to_f32(__ldg(base_kernel + static_cast<int64_t>(j) * hidden + c));
                const float d = qwen::bf16_to_f32(__ldg(proj_side0 + static_cast<int64_t>(j) * num_groups + g));
                const float xv = qwen::bf16_to_f32(__ldg(x + static_cast<int64_t>(t - j) * hidden + c));
                acc = qwen::f32_fma_rn(b + d, xv, acc);
            }
            y_row[c] = qwen::f32_to_bf16(acc);
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ void __launch_bounds__(256) dflash2_grouped_conv_finish_add_rmsnorm_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ proj,
    const uint16_t* __restrict__ base_kernel,
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ res_out,
    uint16_t* __restrict__ norm_out,
    int32_t tokens,
    int32_t hidden,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    float eps
) {
    qwen::qwen_pdl_wait();
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= tokens) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t num_groups = hidden / group_size;
    const int32_t pos = t % block_size;
    const int32_t max_j = min(taps - 1, pos);

    const uint16_t* base_side1 = base_kernel + static_cast<int64_t>(taps) * hidden;
    const uint16_t* proj_side1 =
        proj + static_cast<int64_t>(t) * (2 * taps * num_groups) + static_cast<int64_t>(taps) * num_groups;
    const int64_t row_off = static_cast<int64_t>(t) * hidden;
    const uint16_t* res_row = residual + row_off;
    uint16_t* rout = res_out + row_off;
    const bool do_norm = (norm_out != nullptr && norm_weight != nullptr);

    constexpr int32_t kRegCap = 16; // up to 4096 hidden cached in regs
    float cached[kRegCap];
    int32_t n_reg = 0;
    float sum_sq = 0.0f;
    __shared__ float s_scratch[8];

    const bool vec8 =
        ((hidden & 7) == 0) &&
        ((group_size & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(base_kernel) |
           reinterpret_cast<uintptr_t>(residual) | reinterpret_cast<uintptr_t>(res_out)) & 15u) == 0u) &&
        (!do_norm || (((reinterpret_cast<uintptr_t>(norm_weight) | reinterpret_cast<uintptr_t>(norm_out)) & 15u) == 0u));

    if (vec8) {
        const int32_t hidden_v8 = hidden >> 3;
        const int32_t gs_v8 = group_size >> 3;
        for (int32_t c8 = tid; c8 < hidden_v8; c8 += 256) {
            const int32_t g = c8 / gs_v8;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int32_t j = 0; j <= max_j; ++j) {
                const float d = qwen::bf16_to_f32(__ldg(proj_side1 + static_cast<int64_t>(j) * num_groups + g));
                const uint4 braw = __ldg(reinterpret_cast<const uint4*>(base_side1 + static_cast<int64_t>(j) * hidden) + c8);
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t - j) * hidden) + c8);
                const uint32_t bw[4] = {braw.x, braw.y, braw.z, braw.w};
                const uint32_t xw[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 bf = bf16x2_u32_to_f32x2(bw[q]);
                    const float2 xf = bf16x2_u32_to_f32x2(xw[q]);
                    acc[q * 2 + 0] = qwen::f32_fma_rn(bf.x + d, xf.x, acc[q * 2 + 0]);
                    acc[q * 2 + 1] = qwen::f32_fma_rn(bf.y + d, xf.y, acc[q * 2 + 1]);
                }
            }
            const uint4 rraw = __ldg(reinterpret_cast<const uint4*>(res_row) + c8);
            const uint32_t rw[4] = {rraw.x, rraw.y, rraw.z, rraw.w};
            uint32_t out_rw[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 rold = bf16x2_u32_to_f32x2(rw[q]);
                const float c0 = qwen::bf16_to_f32(qwen::f32_to_bf16(acc[q * 2 + 0]));
                const float c1 = qwen::bf16_to_f32(qwen::f32_to_bf16(acc[q * 2 + 1]));
                const uint16_t r0_b = qwen::f32_to_bf16(rold.x + c0);
                const uint16_t r1_b = qwen::f32_to_bf16(rold.y + c1);
                out_rw[q] = static_cast<uint32_t>(r0_b) | (static_cast<uint32_t>(r1_b) << 16);
                if (do_norm) {
                    const float rf0 = qwen::bf16_to_f32(r0_b);
                    const float rf1 = qwen::bf16_to_f32(r1_b);
                    sum_sq = qwen::f32_fma_rn(rf0, rf0, sum_sq);
                    sum_sq = qwen::f32_fma_rn(rf1, rf1, sum_sq);
                    if (n_reg + 1 < kRegCap) {
                        cached[n_reg++] = rf0;
                        cached[n_reg++] = rf1;
                    }
                }
            }
            reinterpret_cast<uint4*>(rout)[c8] = make_uint4(out_rw[0], out_rw[1], out_rw[2], out_rw[3]);
        }

        if (do_norm) {
            const float total_sq = qwen::block_sum(sum_sq, s_scratch);
            const float rstd = qwen::f32_rsqrt_rn(total_sq / static_cast<float>(hidden) + eps);
            uint16_t* nout = norm_out + row_off;
            int32_t idx = 0;
            for (int32_t c8 = tid; c8 < hidden_v8; c8 += 256) {
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(norm_weight) + c8);
                const uint32_t ww[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
                uint32_t nw_out[4];
                const bool use_cache = (idx + 7 < kRegCap);
                uint4 rreload = make_uint4(0u, 0u, 0u, 0u);
                if (!use_cache) {
                    rreload = reinterpret_cast<const uint4*>(rout)[c8];
                }
                const uint32_t rrw[4] = {rreload.x, rreload.y, rreload.z, rreload.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 wf = bf16x2_u32_to_f32x2(ww[q]);
                    float rf0, rf1;
                    if (use_cache) {
                        rf0 = cached[idx++];
                        rf1 = cached[idx++];
                    } else {
                        const float2 rf2 = bf16x2_u32_to_f32x2(rrw[q]);
                        rf0 = rf2.x;
                        rf1 = rf2.y;
                        idx += 2;
                    }
                    const uint32_t lo = static_cast<uint32_t>(qwen::f32_to_bf16(rf0 * rstd * wf.x));
                    const uint32_t hi = static_cast<uint32_t>(qwen::f32_to_bf16(rf1 * rstd * wf.y));
                    nw_out[q] = lo | (hi << 16);
                }
                reinterpret_cast<uint4*>(nout)[c8] = make_uint4(nw_out[0], nw_out[1], nw_out[2], nw_out[3]);
            }
        }
    } else {
        for (int32_t c = tid; c < hidden; c += 256) {
            const int32_t g = c / group_size;
            float acc = 0.0f;
            for (int32_t j = 0; j <= max_j; ++j) {
                const float b = qwen::bf16_to_f32(__ldg(base_side1 + static_cast<int64_t>(j) * hidden + c));
                const float d = qwen::bf16_to_f32(__ldg(proj_side1 + static_cast<int64_t>(j) * num_groups + g));
                const float xv = qwen::bf16_to_f32(__ldg(x + static_cast<int64_t>(t - j) * hidden + c));
                acc = qwen::f32_fma_rn(b + d, xv, acc);
            }
            // Round conv_out to BF16 before residual add (matches dflash_grouped_conv.py).
            const uint16_t conv_bf16 = qwen::f32_to_bf16(acc);
            const float conv_f = qwen::bf16_to_f32(conv_bf16);
            const float r_old = qwen::bf16_to_f32(__ldg(res_row + c));
            const uint16_t r_bf16 = qwen::f32_to_bf16(r_old + conv_f);
            rout[c] = r_bf16;
            if (do_norm) {
                const float rf = qwen::bf16_to_f32(r_bf16);
                sum_sq = qwen::f32_fma_rn(rf, rf, sum_sq);
                if (n_reg < kRegCap) {
                    cached[n_reg++] = rf;
                }
            }
        }

        if (do_norm) {
            const float total_sq = qwen::block_sum(sum_sq, s_scratch);
            const float rstd = qwen::f32_rsqrt_rn(total_sq / static_cast<float>(hidden) + eps);
            uint16_t* nout = norm_out + row_off;
            int32_t idx = 0;
            for (int32_t c = tid; c < hidden; c += 256) {
                const float rf = (idx < kRegCap) ? cached[idx] : qwen::bf16_to_f32(rout[c]);
                ++idx;
                const float w = qwen::bf16_to_f32(__ldg(norm_weight + c));
                nout[c] = qwen::f32_to_bf16(rf * rstd * w);
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 3. QK-Norm (standard Qwen3 x*rstd*w) + Half-Split NeoX RoPE + Ring Append
// ---------------------------------------------------------------------------

__device__ __forceinline__ void apply_head_norm_neox_rope_warp(
    const uint16_t* __restrict__ src,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ dst,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t pos,
    double rope_theta,
    float eps,
    int32_t lane
) {
    float rstd = 1.0f;
    if (norm_w != nullptr) {
        float ss = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            const float v = qwen::bf16_to_f32(__ldg(src + d));
            ss = qwen::f32_fma_rn(v, v, ss);
        }
        ss = warp_allreduce_sum(ss);
        rstd = qwen::f32_rsqrt_rn(ss / static_cast<float>(head_dim) + eps);
    }

    const int32_t half_rot = rotary_dim >> 1;
    const double inv_rot = -2.0 / static_cast<double>(rotary_dim);
    const double p_d = static_cast<double>(pos);

    for (int32_t i = lane; i < half_rot; i += 32) {
        float x0 = qwen::bf16_to_f32(__ldg(src + i));
        float x1 = qwen::bf16_to_f32(__ldg(src + i + half_rot));
        if (norm_w != nullptr) {
            x0 = qwen::bf16_to_f32(qwen::f32_to_bf16(x0 * rstd * qwen::bf16_to_f32(__ldg(norm_w + i))));
            x1 = qwen::bf16_to_f32(qwen::f32_to_bf16(x1 * rstd * qwen::bf16_to_f32(__ldg(norm_w + i + half_rot))));
        }
        const double inv_freq = pow(rope_theta, static_cast<double>(i) * inv_rot);
        const double angle = p_d * inv_freq;
        double s_d = 0.0, c_d = 1.0;
        sincos(angle, &s_d, &c_d);
        const float c = static_cast<float>(c_d);
        const float s = static_cast<float>(s_d);
        const float y0 = x0 * c - x1 * s;
        const float y1 = x1 * c + x0 * s;
        dst[i] = qwen::f32_to_bf16(y0);
        dst[i + half_rot] = qwen::f32_to_bf16(y1);
    }

    for (int32_t d = rotary_dim + lane; d < head_dim; d += 32) {
        float v = qwen::bf16_to_f32(__ldg(src + d));
        if (norm_w != nullptr) {
            v = v * rstd * qwen::bf16_to_f32(__ldg(norm_w + d));
        }
        dst[d] = qwen::f32_to_bf16(v);
    }
}

__global__ void __launch_bounds__(128) dflash2_qkv_norm_rope_split_bf16_kernel(
    const uint16_t* __restrict__ q_in,
    int32_t q_row_stride,
    const uint16_t* __restrict__ k_in,
    int32_t k_row_stride,
    const uint16_t* __restrict__ v_in,
    int32_t v_row_stride,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    int32_t tokens,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    float eps
) {
    qwen::qwen_pdl_wait();
    const int32_t warp_id = static_cast<int32_t>(blockIdx.x) * 4 + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t active_q = (q_in != nullptr && q_out != nullptr) ? q_heads : 0;
    const int32_t active_k = (k_in != nullptr && k_out != nullptr) ? kv_heads : 0;
    const int32_t active_v = (v_in != nullptr && v_out != nullptr) ? kv_heads : 0;
    const int32_t heads_per_tok = active_q + active_k + active_v;
    if (heads_per_tok <= 0 || warp_id >= tokens * heads_per_tok) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t t = warp_id / heads_per_tok;
    const int32_t h_local = warp_id - t * heads_per_tok;

    if (h_local < active_q) {
        const int32_t pos = __ldg(positions + t);
        const int64_t src_off = static_cast<int64_t>(t) * q_row_stride + static_cast<int64_t>(h_local) * head_dim;
        const int64_t dst_off = (static_cast<int64_t>(t) * q_heads + h_local) * head_dim;
        apply_head_norm_neox_rope_warp(
            q_in + src_off, q_norm_w, q_out + dst_off,
            head_dim, rotary_dim, pos, static_cast<double>(rope_theta), eps, lane);
    } else if (h_local < active_q + active_k) {
        const int32_t pos = __ldg(positions + t);
        const int32_t kh = h_local - active_q;
        const int64_t src_off = static_cast<int64_t>(t) * k_row_stride + static_cast<int64_t>(kh) * head_dim;
        const int64_t dst_off = (static_cast<int64_t>(t) * kv_heads + kh) * head_dim;
        apply_head_norm_neox_rope_warp(
            k_in + src_off, k_norm_w, k_out + dst_off,
            head_dim, rotary_dim, pos, static_cast<double>(rope_theta), eps, lane);
    } else {
        const int32_t vh = h_local - active_q - active_k;
        const uint16_t* vs = v_in + static_cast<int64_t>(t) * v_row_stride + static_cast<int64_t>(vh) * head_dim;
        uint16_t* vd = v_out + (static_cast<int64_t>(t) * kv_heads + vh) * head_dim;
        if (((head_dim & 7) == 0) &&
            (((reinterpret_cast<uintptr_t>(vs) | reinterpret_cast<uintptr_t>(vd)) & 15u) == 0u)) {
            const int32_t n8 = head_dim >> 3;
            for (int32_t v = lane; v < n8; v += 32) {
                reinterpret_cast<uint4*>(vd)[v] = __ldg(reinterpret_cast<const uint4*>(vs) + v);
            }
        } else {
            for (int32_t d = lane; d < head_dim; d += 32) {
                vd[d] = __ldg(vs + d);
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ void __launch_bounds__(128) dflash2_kv_ring_append_strided_bf16_kernel(
    const uint16_t* __restrict__ k_in,
    int32_t k_row_stride,
    const uint16_t* __restrict__ v_in,
    int32_t v_row_stride,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring,
    int32_t tokens,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t ring_cap,
    float rope_theta,
    float eps
) {
    qwen::qwen_pdl_wait();
    const int32_t warp_id = static_cast<int32_t>(blockIdx.x) * 4 + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (warp_id >= tokens * kv_heads) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t t = warp_id / kv_heads;
    const int32_t kh = warp_id - t * kv_heads;
    const int32_t pos = __ldg(positions + t);
    if (pos < 0) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t seq = (seq_ids != nullptr) ? __ldg(seq_ids + t) : 0;
    const int32_t slot = (slot_ids != nullptr) ? __ldg(slot_ids + seq) : seq;
    const int32_t ring_idx = pos % ring_cap;

    const int64_t k_src_off = static_cast<int64_t>(t) * k_row_stride + static_cast<int64_t>(kh) * head_dim;
    const int64_t v_src_off = static_cast<int64_t>(t) * v_row_stride + static_cast<int64_t>(kh) * head_dim;
    const int64_t dst_off =
        ((static_cast<int64_t>(slot) * ring_cap + ring_idx) * kv_heads + kh) * head_dim;

    if (k_norm_w != nullptr) {
        apply_head_norm_neox_rope_warp(
            k_in + k_src_off, k_norm_w, k_ring + dst_off,
            head_dim, rotary_dim, pos, static_cast<double>(rope_theta), eps, lane);
    } else {
        const uint16_t* ks = k_in + k_src_off;
        uint16_t* kd = k_ring + dst_off;
        if (((head_dim & 7) == 0) &&
            (((reinterpret_cast<uintptr_t>(ks) | reinterpret_cast<uintptr_t>(kd)) & 15u) == 0u)) {
            const int32_t n8 = head_dim >> 3;
            for (int32_t v = lane; v < n8; v += 32) {
                reinterpret_cast<uint4*>(kd)[v] = __ldg(reinterpret_cast<const uint4*>(ks) + v);
            }
        } else {
            for (int32_t d = lane; d < head_dim; d += 32) {
                kd[d] = __ldg(ks + d);
            }
        }
    }

    const uint16_t* vs = v_in + v_src_off;
    uint16_t* vd = v_ring + dst_off;
    if (((head_dim & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(vs) | reinterpret_cast<uintptr_t>(vd)) & 15u) == 0u)) {
        const int32_t n8 = head_dim >> 3;
        for (int32_t v = lane; v < n8; v += 32) {
            reinterpret_cast<uint4*>(vd)[v] = __ldg(reinterpret_cast<const uint4*>(vs) + v);
        }
    } else {
        for (int32_t d = lane; d < head_dim; d += 32) {
            vd[d] = __ldg(vs + d);
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ void __launch_bounds__(128) dflash2_qk_norm_rope_bf16_kernel(
    const uint16_t* __restrict__ q_in,
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_out,
    int32_t tokens,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    float eps
) {
    qwen::qwen_pdl_wait();
    const int32_t warp_id = static_cast<int32_t>(blockIdx.x) * 4 + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t active_q = (q_in != nullptr && q_out != nullptr) ? q_heads : 0;
    const int32_t active_k = (k_in != nullptr && k_out != nullptr) ? kv_heads : 0;
    const int32_t heads_per_tok = active_q + active_k;
    if (heads_per_tok <= 0 || warp_id >= tokens * heads_per_tok) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t t = warp_id / heads_per_tok;
    const int32_t h_local = warp_id - t * heads_per_tok;
    const int32_t pos = __ldg(positions + t);

    if (h_local < active_q) {
        const int64_t off = (static_cast<int64_t>(t) * q_heads + h_local) * head_dim;
        apply_head_norm_neox_rope_warp(
            q_in + off, q_norm_w, q_out + off,
            head_dim, rotary_dim, pos, static_cast<double>(rope_theta), eps, lane);
    } else {
        const int32_t kh = h_local - active_q;
        const int64_t off = (static_cast<int64_t>(t) * kv_heads + kh) * head_dim;
        apply_head_norm_neox_rope_warp(
            k_in + off, k_norm_w, k_out + off,
            head_dim, rotary_dim, pos, static_cast<double>(rope_theta), eps, lane);
    }
    qwen::qwen_pdl_trigger();
}

__global__ void __launch_bounds__(128) dflash2_kv_ring_append_bf16_kernel(
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring,
    int32_t tokens,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t ring_cap,
    float rope_theta,
    float eps
) {
    qwen::qwen_pdl_wait();
    const int32_t warp_id = static_cast<int32_t>(blockIdx.x) * 4 + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (warp_id >= tokens * kv_heads) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t t = warp_id / kv_heads;
    const int32_t kh = warp_id - t * kv_heads;
    const int32_t pos = __ldg(positions + t);
    if (pos < 0) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t seq = (seq_ids != nullptr) ? __ldg(seq_ids + t) : 0;
    const int32_t slot = (slot_ids != nullptr) ? __ldg(slot_ids + seq) : seq;
    const int32_t ring_idx = pos % ring_cap;

    const int64_t src_off = (static_cast<int64_t>(t) * kv_heads + kh) * head_dim;
    const int64_t dst_off =
        ((static_cast<int64_t>(slot) * ring_cap + ring_idx) * kv_heads + kh) * head_dim;

    if (k_norm_w != nullptr) {
        apply_head_norm_neox_rope_warp(
            k_in + src_off, k_norm_w, k_ring + dst_off,
            head_dim, rotary_dim, pos, static_cast<double>(rope_theta), eps, lane);
    } else {
        const uint16_t* ks = k_in + src_off;
        uint16_t* kd = k_ring + dst_off;
        if (((head_dim & 7) == 0) &&
            (((reinterpret_cast<uintptr_t>(ks) | reinterpret_cast<uintptr_t>(kd)) & 15u) == 0u)) {
            const int32_t n8 = head_dim >> 3;
            for (int32_t v = lane; v < n8; v += 32) {
                reinterpret_cast<uint4*>(kd)[v] = __ldg(reinterpret_cast<const uint4*>(ks) + v);
            }
        } else {
            for (int32_t d = lane; d < head_dim; d += 32) {
                kd[d] = __ldg(ks + d);
            }
        }
    }

    const uint16_t* vs = v_in + src_off;
    uint16_t* vd = v_ring + dst_off;
    if (((head_dim & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(vs) | reinterpret_cast<uintptr_t>(vd)) & 15u) == 0u)) {
        const int32_t n8 = head_dim >> 3;
        for (int32_t v = lane; v < n8; v += 32) {
            reinterpret_cast<uint4*>(vd)[v] = __ldg(reinterpret_cast<const uint4*>(vs) + v);
        }
    } else {
        for (int32_t d = lane; d < head_dim; d += 32) {
            vd[d] = __ldg(vs + d);
        }
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 4. DFlashAttention: Sliding-Window Ring-KV + Bidirectional Block Split-KV
// ---------------------------------------------------------------------------

inline int32_t choose_block_attn_splits(int32_t batch_size, int32_t kv_heads, int32_t ring_cap) {
    const int64_t base_ctas = static_cast<int64_t>(batch_size) * kv_heads;
    int32_t splits = 32;
    if (base_ctas <= 2) {
        splits = (ring_cap >= 512) ? 64 : 32;
    } else if (base_ctas <= 4) {
        splits = 32;
    } else if (base_ctas <= 8) {
        splits = 16;
    } else if (base_ctas <= 16) {
        splits = 8;
    } else {
        splits = 4;
    }
    if (ring_cap > 0 && ring_cap <= 64) {
        splits = std::min(splits, 4);
    }
    return std::max(1, splits);
}

constexpr int32_t kDflashAttnTileKV = 16;
constexpr int32_t kDflashAttnMaxQBlk = 8;

template <int32_t D_HEAD>
__global__ void __launch_bounds__(256) dflash2_block_attn_splitkv_stage1_kernel(
    const uint16_t* __restrict__ q_blk,
    const uint16_t* __restrict__ k_blk,
    const uint16_t* __restrict__ v_blk,
    const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring,
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ valid_starts,
    const int32_t* __restrict__ slot_ids,
    float* __restrict__ partial_out,   // [batch, num_splits, block_size, q_heads, D_HEAD]
    float* __restrict__ partial_lse,   // [batch, num_splits, block_size, q_heads]
    int32_t num_splits,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t ring_cap,
    int32_t window_size,
    int32_t is_causal,
    float scale
) {
    static_assert(D_HEAD == 64 || D_HEAD == 128 || D_HEAD == 256, "D_HEAD must be 64, 128, or 256");
    qwen::qwen_pdl_wait();

    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gqa_ratio = q_heads / kv_heads;
    const int32_t qh_base = kv_head * gqa_ratio;

    const int32_t prefix_len = max(0, __ldg(prefix_lens + seq_idx));
    const int32_t valid_start = (valid_starts != nullptr) ? __ldg(valid_starts + seq_idx) : 0;
    const int32_t slot = (slot_ids != nullptr) ? __ldg(slot_ids + seq_idx) : seq_idx;

    int32_t eff_lo = max(0, prefix_len - ring_cap);
    if (window_size > 0) {
        eff_lo = max(eff_lo, prefix_len - window_size);
    }
    int32_t ring_valid_len = 0;
    if (k_ring != nullptr && v_ring != nullptr && ring_cap > 0 &&
        valid_start >= 0 && valid_start < prefix_len) {
        eff_lo = max(eff_lo, valid_start);
        ring_valid_len = max(0, prefix_len - eff_lo);
    }
    const int32_t total_kv = ring_valid_len + block_size;
    const int32_t kv_per_split = (total_kv + num_splits - 1) / num_splits;
    const int32_t split_start = split_idx * kv_per_split;
    const int32_t split_end = min(total_kv, split_start + kv_per_split);

    if (split_start >= split_end || total_kv <= 0) {
        const int32_t total_qh_qr = block_size * gqa_ratio;
        for (int32_t idx = tid; idx < total_qh_qr; idx += 256) {
            const int32_t qr = idx / gqa_ratio;
            const int32_t g = idx - qr * gqa_ratio;
            const int64_t lse_off =
                ((static_cast<int64_t>(seq_idx) * num_splits + split_idx) * block_size + qr) * q_heads +
                qh_base + g;
            partial_lse[lse_off] = -INFINITY;
        }
        qwen::qwen_pdl_trigger();
        return;
    }

    constexpr int32_t kStride = D_HEAD + 8; // 16-byte aligned row stride (136*2=272B)
    constexpr int32_t kElemsPerLane = D_HEAD / 32; // 4 for D=128
    constexpr int32_t kChunksPerRow = D_HEAD / 8;  // 16 for D=128
    constexpr int32_t kTotalChunks = kDflashAttnTileKV * kChunksPerRow; // 256 for D=128

    static_assert(
        2 * kDflashAttnTileKV * kStride * sizeof(uint16_t) * 2 +
        2 * kDflashAttnTileKV * (sizeof(int32_t) + sizeof(uint8_t)) <= 49152,
        "dflash2_block_attn_splitkv_stage1_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t sK[2][kDflashAttnTileKV * kStride];
    __shared__ __align__(16) uint16_t sV[2][kDflashAttnTileKV * kStride];
    __shared__ int32_t sPos[2][kDflashAttnTileKV];
    __shared__ uint8_t sIsBlk[2][kDflashAttnTileKV];

    const bool pow2_cap = (ring_cap > 0) && ((ring_cap & (ring_cap - 1)) == 0);
    const int32_t cap_mask = ring_cap - 1;
    const bool ring_aligned =
        (k_ring != nullptr && v_ring != nullptr) &&
        (((reinterpret_cast<uintptr_t>(k_ring) | reinterpret_cast<uintptr_t>(v_ring)) & 15u) == 0u);
    const bool blk_aligned =
        (((reinterpret_cast<uintptr_t>(k_blk) | reinterpret_cast<uintptr_t>(v_blk)) & 15u) == 0u);

    auto load_tile = [&](int buf, int32_t tile_vi) {
        if (tid < kDflashAttnTileKV) {
            const int32_t vi = tile_vi + tid;
            if (vi < split_end) {
                if (vi < ring_valid_len) {
                    sPos[buf][tid] = eff_lo + vi;
                    sIsBlk[buf][tid] = 0u;
                } else {
                    sPos[buf][tid] = vi - ring_valid_len;
                    sIsBlk[buf][tid] = 1u;
                }
            } else {
                sPos[buf][tid] = -1;
                sIsBlk[buf][tid] = 2u;
            }
        }

        for (int32_t ch = tid; ch < kTotalChunks; ch += 256) {
            const int32_t r = ch / kChunksPerRow;
            const int32_t c8 = (ch - r * kChunksPerRow) << 3;
            const int32_t vi = tile_vi + r;
            uint16_t* dst_k = &sK[buf][r * kStride + c8];
            uint16_t* dst_v = &sV[buf][r * kStride + c8];
            if (vi < split_end) {
                const uint16_t* src_k = nullptr;
                const uint16_t* src_v = nullptr;
                bool aligned = false;
                if (vi < ring_valid_len) {
                    const int32_t pos = eff_lo + vi;
                    const int32_t ridx = pow2_cap ? (pos & cap_mask) : (pos % ring_cap);
                    const int64_t off =
                        ((static_cast<int64_t>(slot) * ring_cap + ridx) * kv_heads + kv_head) * D_HEAD + c8;
                    src_k = k_ring + off;
                    src_v = v_ring + off;
                    aligned = ring_aligned;
                } else {
                    const int32_t kb = vi - ring_valid_len;
                    const int64_t off =
                        ((static_cast<int64_t>(seq_idx) * block_size + kb) * kv_heads + kv_head) * D_HEAD + c8;
                    src_k = k_blk + off;
                    src_v = v_blk + off;
                    aligned = blk_aligned;
                }
                if (aligned) {
                    sm120_attn::cp_async_16(dst_k, src_k, true);
                    sm120_attn::cp_async_16(dst_v, src_v, true);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dst_k[j] = __ldg(src_k + j);
                        dst_v[j] = __ldg(src_v + j);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const int32_t num_tiles = (split_end - split_start + kDflashAttnTileKV - 1) / kDflashAttnTileKV;
    const int32_t d_base = lane * kElemsPerLane;

    for (int32_t g_base = 0; g_base < gqa_ratio; g_base += 8) {
        const int32_t g = g_base + warp;
        const bool active_warp = (g < gqa_ratio);
        const int32_t qh = qh_base + g;

        for (int32_t qb_base = 0; qb_base < block_size; qb_base += kDflashAttnMaxQBlk) {
            const int32_t qb_cnt = min(kDflashAttnMaxQBlk, block_size - qb_base);

            float q_reg[kDflashAttnMaxQBlk][kElemsPerLane];
            float o_reg[kDflashAttnMaxQBlk][kElemsPerLane];
            float m_reg[kDflashAttnMaxQBlk];
            float l_reg[kDflashAttnMaxQBlk];

            #pragma unroll
            for (int qb = 0; qb < kDflashAttnMaxQBlk; ++qb) {
                m_reg[qb] = -INFINITY;
                l_reg[qb] = 0.0f;
                #pragma unroll
                for (int e = 0; e < kElemsPerLane; ++e) {
                    o_reg[qb][e] = 0.0f;
                    q_reg[qb][e] = 0.0f;
                }
                if (active_warp && qb < qb_cnt) {
                    const int32_t qr = qb_base + qb;
                    const uint16_t* qp =
                        q_blk + ((static_cast<int64_t>(seq_idx) * block_size + qr) * q_heads + qh) * D_HEAD + d_base;
                    #pragma unroll
                    for (int e = 0; e < kElemsPerLane; ++e) {
                        q_reg[qb][e] = qwen::bf16_to_f32(__ldg(qp + e));
                    }
                }
            }

            load_tile(0, split_start);
            sm120_attn::cp_async_commit();

            for (int32_t tile = 0; tile < num_tiles; ++tile) {
                const int cur = tile & 1;
                const int nxt = cur ^ 1;
                if (tile + 1 < num_tiles) {
                    load_tile(nxt, split_start + (tile + 1) * kDflashAttnTileKV);
                    sm120_attn::cp_async_commit();
                    sm120_attn::cp_async_wait<1>();
                } else {
                    sm120_attn::cp_async_wait<0>();
                }
                __syncthreads();

                if (active_warp) {
                    const int32_t tile_len = min(kDflashAttnTileKV, split_end - (split_start + tile * kDflashAttnTileKV));
                    for (int32_t kt = 0; kt < tile_len; ++kt) {
                        const uint8_t is_blk = sIsBlk[cur][kt];
                        if (is_blk == 2u) continue;
                        const int32_t k_pos = sPos[cur][kt];
                        const uint16_t* sk_ptr = &sK[cur][kt * kStride + d_base];
                        const uint16_t* sv_ptr = &sV[cur][kt * kStride + d_base];

                        float k_vec[kElemsPerLane];
                        float v_vec[kElemsPerLane];
                        if constexpr (kElemsPerLane == 4) {
                            const uint2 kw = *reinterpret_cast<const uint2*>(sk_ptr);
                            const uint2 vw = *reinterpret_cast<const uint2*>(sv_ptr);
                            const float2 kf0 = bf16x2_u32_to_f32x2(kw.x);
                            const float2 kf1 = bf16x2_u32_to_f32x2(kw.y);
                            const float2 vf0 = bf16x2_u32_to_f32x2(vw.x);
                            const float2 vf1 = bf16x2_u32_to_f32x2(vw.y);
                            k_vec[0] = kf0.x; k_vec[1] = kf0.y; k_vec[2] = kf1.x; k_vec[3] = kf1.y;
                            v_vec[0] = vf0.x; v_vec[1] = vf0.y; v_vec[2] = vf1.x; v_vec[3] = vf1.y;
                        } else {
                            #pragma unroll
                            for (int e = 0; e < kElemsPerLane; ++e) {
                                k_vec[e] = qwen::bf16_to_f32(sk_ptr[e]);
                                v_vec[e] = qwen::bf16_to_f32(sv_ptr[e]);
                            }
                        }

                        #pragma unroll
                        for (int qb = 0; qb < kDflashAttnMaxQBlk; ++qb) {
                            if (qb >= qb_cnt) break;
                            const int32_t qr = qb_base + qb;
                            const bool masked = (is_blk == 0u)
                                ? ((window_size > 0) && ((prefix_len + qr) > (k_pos + window_size)))
                                : ((is_causal != 0) && (k_pos > qr));
                            if (masked) continue;

                            float dot = 0.0f;
                            #pragma unroll
                            for (int e = 0; e < kElemsPerLane; ++e) {
                                dot = qwen::f32_fma_rn(q_reg[qb][e], k_vec[e], dot);
                            }
                            dot = warp_allreduce_sum(dot) * scale;

                            const float m_old = m_reg[qb];
                            const float m_new = fmaxf(m_old, dot);
                            const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                            const float p = expf(dot - m_new);
                            l_reg[qb] = l_reg[qb] * alpha + p;
                            m_reg[qb] = m_new;
                            #pragma unroll
                            for (int e = 0; e < kElemsPerLane; ++e) {
                                o_reg[qb][e] = qwen::f32_fma_rn(p, v_vec[e], o_reg[qb][e] * alpha);
                            }
                        }
                    }
                }

                if (tile + 1 < num_tiles) {
                    __syncthreads();
                }
            }

            if (active_warp) {
                #pragma unroll
                for (int qb = 0; qb < kDflashAttnMaxQBlk; ++qb) {
                    if (qb >= qb_cnt) break;
                    const int32_t qr = qb_base + qb;
                    const int64_t lse_off =
                        ((static_cast<int64_t>(seq_idx) * num_splits + split_idx) * block_size + qr) * q_heads + qh;
                    if (l_reg[qb] > 0.0f) {
                        const float inv_l = 1.0f / l_reg[qb];
                        if (lane == 0) {
                            partial_lse[lse_off] = m_reg[qb] + logf(l_reg[qb]);
                        }
                        float* dst = partial_out + lse_off * D_HEAD + d_base;
                        if constexpr (kElemsPerLane == 4) {
                            *reinterpret_cast<float4*>(dst) = make_float4(
                                o_reg[qb][0] * inv_l,
                                o_reg[qb][1] * inv_l,
                                o_reg[qb][2] * inv_l,
                                o_reg[qb][3] * inv_l);
                        } else {
                            #pragma unroll
                            for (int e = 0; e < kElemsPerLane; ++e) {
                                dst[e] = o_reg[qb][e] * inv_l;
                            }
                        }
                    } else {
                        if (lane == 0) {
                            partial_lse[lse_off] = -INFINITY;
                        }
                    }
                }
            }

            if (qb_base + kDflashAttnMaxQBlk < block_size || g_base + 8 < gqa_ratio) {
                __syncthreads();
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// SM80+ BF16 Tensor Core Split-KV Block Attention (exact DFlash2 geometry:
// head_dim == 128, block_size == 8, gqa_ratio == 8 -> 64 query rows per (seq, kv_head)).
// 128 threads (4 warps), BM = 64 (16 rows/warp = 2 block positions x 8 GQA heads),
// BN = 16 KV keys/tile, double-buffered cp.async sK/sV (17.5 KiB SMEM -> high occupancy).
// Q is staged once via union over sK/sV and held in registers q_frag[8][4] for the entire loop.
template <int32_t D_HEAD>
__global__ void __launch_bounds__(128, 3) dflash2_block_attn_splitkv_tc_stage1_kernel(
    const uint16_t* __restrict__ q_blk,
    const uint16_t* __restrict__ k_blk,
    const uint16_t* __restrict__ v_blk,
    const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring,
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ valid_starts,
    const int32_t* __restrict__ slot_ids,
    float* __restrict__ partial_out,   // [batch, num_splits, block_size, q_heads, D_HEAD]
    float* __restrict__ partial_lse,   // [batch, num_splits, block_size, q_heads]
    int32_t num_splits,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t ring_cap,
    int32_t window_size,
    int32_t is_causal,
    float scale
) {
    static_assert(D_HEAD == 128, "dflash2_block_attn_splitkv_tc_stage1_kernel requires D_HEAD == 128");
    qwen::qwen_pdl_wait();

    (void)block_size;
    constexpr int32_t kBlockSize = 8;
    constexpr int32_t kGqaRatio = 8;
    constexpr int32_t kTileKV = 16;
    constexpr int32_t kStride = D_HEAD + 8;            // 136 BF16 = 272B (16B aligned, 0 bank conflicts)
    constexpr int32_t kChunksPerRow = D_HEAD / 8;      // 16 x 16B chunks per row
    constexpr int32_t kTotalQChunks = 64 * kChunksPerRow;
    constexpr int32_t kTotalKVChunks = kTileKV * kChunksPerRow;

    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;   // 0..3
    const int32_t lane = tid & 31;   // 0..31
    const int32_t qh_base = kv_head * kGqaRatio;

    const int32_t prefix_len = max(0, __ldg(prefix_lens + seq_idx));
    const int32_t valid_start = (valid_starts != nullptr) ? __ldg(valid_starts + seq_idx) : 0;
    const int32_t slot = (slot_ids != nullptr) ? __ldg(slot_ids + seq_idx) : seq_idx;

    int32_t eff_lo = max(0, prefix_len - ring_cap);
    if (window_size > 0) {
        eff_lo = max(eff_lo, prefix_len - window_size);
    }
    int32_t ring_valid_len = 0;
    if (k_ring != nullptr && v_ring != nullptr && ring_cap > 0 &&
        valid_start >= 0 && valid_start < prefix_len) {
        eff_lo = max(eff_lo, valid_start);
        ring_valid_len = max(0, prefix_len - eff_lo);
    }
    const int32_t total_kv = ring_valid_len + kBlockSize;
    const int32_t kv_per_split = (total_kv + num_splits - 1) / num_splits;
    const int32_t split_start = split_idx * kv_per_split;
    const int32_t split_end = min(total_kv, split_start + kv_per_split);

    if (split_start >= split_end || total_kv <= 0) {
        if (tid < 64) {
            const int32_t qr = tid >> 3;
            const int32_t g = tid & 7;
            const int64_t lse_off =
                ((static_cast<int64_t>(seq_idx) * num_splits + split_idx) * kBlockSize + qr) * q_heads +
                qh_base + g;
            partial_lse[lse_off] = -INFINITY;
        }
        qwen::qwen_pdl_trigger();
        return;
    }

    union alignas(16) SharedStorage {
        uint16_t sQ[64 * kStride];
        struct {
            uint16_t sK[2][kTileKV * kStride];
            uint16_t sV[2][kTileKV * kStride];
        } kv;
    };
    static_assert(
        sizeof(SharedStorage) + 2 * kTileKV * (sizeof(int32_t) + sizeof(uint8_t)) <= 20480,
        "dflash2_block_attn_splitkv_tc_stage1_kernel SMEM exceeds 20 KiB budget");
    __shared__ SharedStorage smem;
    __shared__ int32_t sPos[2][kTileKV];
    __shared__ uint8_t sIsBlk[2][kTileKV];

    // Stage Q [64, 128] once into smem.sQ, load into register fragments q_frag[8][4],
    // then reuse smem for double-buffered sK/sV.
    const bool q_aligned = ((reinterpret_cast<uintptr_t>(q_blk) & 15u) == 0u);
    #pragma unroll
    for (int32_t ch = tid; ch < kTotalQChunks; ch += 128) {
        const int32_t row = ch >> 4;        // 0..63
        const int32_t c8 = (ch & 15) << 3;  // 0, 8, ..., 120
        const int32_t qr = row >> 3;        // 0..7
        const int32_t g = row & 7;          // 0..7
        const uint16_t* q_src =
            q_blk + ((static_cast<int64_t>(seq_idx) * kBlockSize + qr) * q_heads + (qh_base + g)) * D_HEAD + c8;
        uint16_t* q_dst = &smem.sQ[row * kStride + c8];
        if (q_aligned) {
            sm120_attn::cp_async_16(q_dst, q_src, true);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                q_dst[j] = __ldg(q_src + j);
            }
        }
    }
    if (q_aligned) {
        sm120_attn::cp_async_commit();
        sm120_attn::cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t mat_id = lane >> 3;           // 0..3
    const int32_t row_in_mat = lane & 7;        // 0..7
    const int32_t a_mat_m = (mat_id & 1) << 3;  // 0 for mat 0,2; 8 for mat 1,3
    const int32_t a_mat_k = (mat_id >> 1) << 3; // 0 for mat 0,1; 8 for mat 2,3
    const int32_t q_ld_row = warp * 16 + a_mat_m + row_in_mat;

    uint32_t q_frag[8][4];
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        sm120_attn::ldmatrix_x4(
            &smem.sQ[q_ld_row * kStride + kd * 16 + a_mat_k],
            q_frag[kd]);
    }
    __syncthreads();

    const bool pow2_cap = (ring_cap > 0) && ((ring_cap & (ring_cap - 1)) == 0);
    const int32_t cap_mask = ring_cap - 1;
    const bool ring_aligned =
        (k_ring != nullptr && v_ring != nullptr) &&
        (((reinterpret_cast<uintptr_t>(k_ring) | reinterpret_cast<uintptr_t>(v_ring)) & 15u) == 0u);
    const bool blk_aligned =
        (((reinterpret_cast<uintptr_t>(k_blk) | reinterpret_cast<uintptr_t>(v_blk)) & 15u) == 0u);

    auto load_kv_tile = [&](int buf, int32_t tile_vi) {
        if (tid < kTileKV) {
            const int32_t vi = tile_vi + tid;
            if (vi < split_end) {
                if (vi < ring_valid_len) {
                    sPos[buf][tid] = eff_lo + vi;
                    sIsBlk[buf][tid] = 0u;
                } else {
                    sPos[buf][tid] = vi - ring_valid_len;
                    sIsBlk[buf][tid] = 1u;
                }
            } else {
                sPos[buf][tid] = -1;
                sIsBlk[buf][tid] = 2u;
            }
        }

        #pragma unroll
        for (int32_t ch = tid; ch < kTotalKVChunks; ch += 128) {
            const int32_t r = ch >> 4;          // 0..15
            const int32_t c8 = (ch & 15) << 3;  // 0, 8, ..., 120
            const int32_t vi = tile_vi + r;
            uint16_t* dst_k = &smem.kv.sK[buf][r * kStride + c8];
            uint16_t* dst_v = &smem.kv.sV[buf][r * kStride + c8];
            if (vi < split_end) {
                const uint16_t* src_k = nullptr;
                const uint16_t* src_v = nullptr;
                bool aligned = false;
                if (vi < ring_valid_len) {
                    const int32_t pos = eff_lo + vi;
                    const int32_t ridx = pow2_cap ? (pos & cap_mask) : (pos % ring_cap);
                    const int64_t off =
                        ((static_cast<int64_t>(slot) * ring_cap + ridx) * kv_heads + kv_head) * D_HEAD + c8;
                    src_k = k_ring + off;
                    src_v = v_ring + off;
                    aligned = ring_aligned;
                } else {
                    const int32_t kb = vi - ring_valid_len;
                    const int64_t off =
                        ((static_cast<int64_t>(seq_idx) * kBlockSize + kb) * kv_heads + kv_head) * D_HEAD + c8;
                    src_k = k_blk + off;
                    src_v = v_blk + off;
                    aligned = blk_aligned;
                }
                if (aligned) {
                    sm120_attn::cp_async_16(dst_k, src_k, true);
                    sm120_attn::cp_async_16(dst_v, src_v, true);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dst_k[j] = __ldg(src_k + j);
                        dst_v[j] = __ldg(src_v + j);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float o_acc[16][4];
    #pragma unroll
    for (int vd = 0; vd < 16; ++vd) {
        o_acc[vd][0] = 0.0f;
        o_acc[vd][1] = 0.0f;
        o_acc[vd][2] = 0.0f;
        o_acc[vd][3] = 0.0f;
    }
    float m_reg[2] = {-INFINITY, -INFINITY};
    float l_reg[2] = {0.0f, 0.0f};

    const int32_t gid = lane >> 2;              // 0..7 (GQA head offset g)
    const int32_t tg = lane & 3;                // 0..3
    const int32_t qr0 = warp * 2;               // block pos for r0 (rows 0..7 in warp)
    const int32_t qr1 = warp * 2 + 1;           // block pos for r1 (rows 8..15 in warp)

    // sK ldmatrix.x4 loads two m8n16 B-operands at once (n=0..7 into k_frag[0..1], n=8..15 into k_frag[2..3]).
    const int32_t k_mat_n = (mat_id >> 1) << 3; // 0 for mat 0,1; 8 for mat 2,3
    const int32_t k_mat_k = (mat_id & 1) << 3;  // 0 for mat 0,2; 8 for mat 1,3
    const int32_t k_ld_row = k_mat_n + row_in_mat;

    // sV ldmatrix.x4.trans loads two transposed m16n8 B-operands at once (vd*2 into v_frag[0..1], vd*2+1 into v_frag[2..3]).
    const int32_t v_mat_k = (mat_id & 1) << 3;  // 0 for mat 0,2; 8 for mat 1,3
    const int32_t v_mat_d = (mat_id >> 1) << 3; // 0 for mat 0,1; 8 for mat 2,3
    const int32_t v_ld_row = v_mat_k + row_in_mat;

    const int32_t k_idx0 = 2 * tg;
    const int32_t k_idx1 = 2 * tg + 1;
    const int32_t k_idx2 = 8 + 2 * tg;
    const int32_t k_idx3 = 8 + 2 * tg + 1;

    const int32_t num_tiles = (split_end - split_start + kTileKV - 1) / kTileKV;
    load_kv_tile(0, split_start);
    sm120_attn::cp_async_commit();

    for (int32_t tile = 0; tile < num_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        if (tile + 1 < num_tiles) {
            load_kv_tile(nxt, split_start + (tile + 1) * kTileKV);
            sm120_attn::cp_async_commit();
            sm120_attn::cp_async_wait<1>();
        } else {
            sm120_attn::cp_async_wait<0>();
        }
        __syncthreads();

        // 1. Q @ K^T ([16, 128] x [16, 128]^T -> S0[4], S1[4])
        float S0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float S1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t k_frag[4];
            sm120_attn::ldmatrix_x4(
                &smem.kv.sK[cur][k_ld_row * kStride + kd * 16 + k_mat_k],
                k_frag);
            uint32_t kb0[2] = {k_frag[0], k_frag[1]};
            uint32_t kb1[2] = {k_frag[2], k_frag[3]};
            sm120_attn::mma_m16n8k16(q_frag[kd], kb0, S0, static_cast<__nv_bfloat16*>(nullptr));
            sm120_attn::mma_m16n8k16(q_frag[kd], kb1, S1, static_cast<__nv_bfloat16*>(nullptr));
        }

        // 2. Apply scale + sliding-window / causal / split_end mask
        auto key_masked = [&](int32_t qr, int32_t kt) -> bool {
            const uint8_t ib = sIsBlk[cur][kt];
            if (ib == 2u) return true;
            const int32_t kp = sPos[cur][kt];
            if (ib == 0u) {
                return (window_size > 0) && ((prefix_len + qr) > (kp + window_size));
            }
            return (is_causal != 0) && (kp > qr);
        };

        const float s0_0 = key_masked(qr0, k_idx0) ? -INFINITY : (S0[0] * scale);
        const float s0_1 = key_masked(qr0, k_idx1) ? -INFINITY : (S0[1] * scale);
        const float s0_2 = key_masked(qr0, k_idx2) ? -INFINITY : (S1[0] * scale);
        const float s0_3 = key_masked(qr0, k_idx3) ? -INFINITY : (S1[1] * scale);

        const float s1_0 = key_masked(qr1, k_idx0) ? -INFINITY : (S0[2] * scale);
        const float s1_1 = key_masked(qr1, k_idx1) ? -INFINITY : (S0[3] * scale);
        const float s1_2 = key_masked(qr1, k_idx2) ? -INFINITY : (S1[2] * scale);
        const float s1_3 = key_masked(qr1, k_idx3) ? -INFINITY : (S1[3] * scale);

        // 3. Online softmax across 4-lane quad (gid fixed, tg in 0..3)
        float r0_max = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s0_2, s0_3));
        r0_max = fmaxf(r0_max, __shfl_xor_sync(0xFFFFFFFFu, r0_max, 1));
        r0_max = fmaxf(r0_max, __shfl_xor_sync(0xFFFFFFFFu, r0_max, 2));

        float r1_max = fmaxf(fmaxf(s1_0, s1_1), fmaxf(s1_2, s1_3));
        r1_max = fmaxf(r1_max, __shfl_xor_sync(0xFFFFFFFFu, r1_max, 1));
        r1_max = fmaxf(r1_max, __shfl_xor_sync(0xFFFFFFFFu, r1_max, 2));

        const bool has0 = (r0_max > -INFINITY);
        const bool has1 = (r1_max > -INFINITY);

        if (__any_sync(0xFFFFFFFFu, has0 || has1)) {
            const float m0_new = has0 ? fmaxf(m_reg[0], r0_max) : m_reg[0];
            const float alpha0 = (!has0) ? 1.0f : ((m_reg[0] == -INFINITY) ? 0.0f : expf(m_reg[0] - m0_new));
            m_reg[0] = m0_new;
            const float p0_0 = (has0 && s0_0 > -INFINITY) ? expf(s0_0 - m0_new) : 0.0f;
            const float p0_1 = (has0 && s0_1 > -INFINITY) ? expf(s0_1 - m0_new) : 0.0f;
            const float p0_2 = (has0 && s0_2 > -INFINITY) ? expf(s0_2 - m0_new) : 0.0f;
            const float p0_3 = (has0 && s0_3 > -INFINITY) ? expf(s0_3 - m0_new) : 0.0f;
            float r0_sum = (p0_0 + p0_1) + (p0_2 + p0_3);
            r0_sum += __shfl_xor_sync(0xFFFFFFFFu, r0_sum, 1);
            r0_sum += __shfl_xor_sync(0xFFFFFFFFu, r0_sum, 2);
            l_reg[0] = l_reg[0] * alpha0 + r0_sum;

            const float m1_new = has1 ? fmaxf(m_reg[1], r1_max) : m_reg[1];
            const float alpha1 = (!has1) ? 1.0f : ((m_reg[1] == -INFINITY) ? 0.0f : expf(m_reg[1] - m1_new));
            m_reg[1] = m1_new;
            const float p1_0 = (has1 && s1_0 > -INFINITY) ? expf(s1_0 - m1_new) : 0.0f;
            const float p1_1 = (has1 && s1_1 > -INFINITY) ? expf(s1_1 - m1_new) : 0.0f;
            const float p1_2 = (has1 && s1_2 > -INFINITY) ? expf(s1_2 - m1_new) : 0.0f;
            const float p1_3 = (has1 && s1_3 > -INFINITY) ? expf(s1_3 - m1_new) : 0.0f;
            float r1_sum = (p1_0 + p1_1) + (p1_2 + p1_3);
            r1_sum += __shfl_xor_sync(0xFFFFFFFFu, r1_sum, 1);
            r1_sum += __shfl_xor_sync(0xFFFFFFFFu, r1_sum, 2);
            l_reg[1] = l_reg[1] * alpha1 + r1_sum;

            #pragma unroll
            for (int vd = 0; vd < 16; ++vd) {
                o_acc[vd][0] *= alpha0;
                o_acc[vd][1] *= alpha0;
                o_acc[vd][2] *= alpha1;
                o_acc[vd][3] *= alpha1;
            }

            // 4. Pack P into BF16x2 A-fragment in-place (zero shuffles!) & run P @ V
            uint32_t p_frag[4];
            p_frag[0] = sm120_attn::pack_pair(p0_0, p0_1, static_cast<__nv_bfloat16*>(nullptr));
            p_frag[1] = sm120_attn::pack_pair(p1_0, p1_1, static_cast<__nv_bfloat16*>(nullptr));
            p_frag[2] = sm120_attn::pack_pair(p0_2, p0_3, static_cast<__nv_bfloat16*>(nullptr));
            p_frag[3] = sm120_attn::pack_pair(p1_2, p1_3, static_cast<__nv_bfloat16*>(nullptr));

            #pragma unroll
            for (int vp = 0; vp < 8; ++vp) {
                uint32_t v_frag[4];
                sm120_attn::ldmatrix_x4_trans(
                    &smem.kv.sV[cur][v_ld_row * kStride + vp * 16 + v_mat_d],
                    v_frag);
                uint32_t vb0[2] = {v_frag[0], v_frag[1]};
                uint32_t vb1[2] = {v_frag[2], v_frag[3]};
                sm120_attn::mma_m16n8k16(p_frag, vb0, o_acc[vp * 2], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(p_frag, vb1, o_acc[vp * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
            }
        }

        if (tile + 1 < num_tiles) {
            __syncthreads();
        }
    }

    // Epilogue: write normalized partial_out (o_acc / l_reg) and partial_lse (m_reg + log(l_reg))
    const int32_t qh = qh_base + gid;
    const int64_t lse_off0 =
        ((static_cast<int64_t>(seq_idx) * num_splits + split_idx) * kBlockSize + qr0) * q_heads + qh;
    const int64_t lse_off1 =
        ((static_cast<int64_t>(seq_idx) * num_splits + split_idx) * kBlockSize + qr1) * q_heads + qh;

    if (l_reg[0] > 0.0f) {
        const float inv_l0 = 1.0f / l_reg[0];
        if (tg == 0) {
            partial_lse[lse_off0] = m_reg[0] + logf(l_reg[0]);
        }
        float* dst0 = partial_out + lse_off0 * D_HEAD;
        #pragma unroll
        for (int vd = 0; vd < 16; ++vd) {
            *reinterpret_cast<float2*>(dst0 + vd * 8 + 2 * tg) =
                make_float2(o_acc[vd][0] * inv_l0, o_acc[vd][1] * inv_l0);
        }
    } else if (tg == 0) {
        partial_lse[lse_off0] = -INFINITY;
    }

    if (l_reg[1] > 0.0f) {
        const float inv_l1 = 1.0f / l_reg[1];
        if (tg == 0) {
            partial_lse[lse_off1] = m_reg[1] + logf(l_reg[1]);
        }
        float* dst1 = partial_out + lse_off1 * D_HEAD;
        #pragma unroll
        for (int vd = 0; vd < 16; ++vd) {
            *reinterpret_cast<float2*>(dst1 + vd * 8 + 2 * tg) =
                make_float2(o_acc[vd][2] * inv_l1, o_acc[vd][3] * inv_l1);
        }
    } else if (tg == 0) {
        partial_lse[lse_off1] = -INFINITY;
    }
    qwen::qwen_pdl_trigger();
}

__global__ void __launch_bounds__(128) dflash2_block_attn_splitkv_reduce_kernel(
    const float* __restrict__ partial_out,   // [batch, num_splits, block_size, q_heads, head_dim]
    const float* __restrict__ partial_lse,   // [batch, num_splits, block_size, q_heads]
    uint16_t* __restrict__ out,              // [batch, block_size, q_heads, head_dim]
    int32_t num_splits,
    int32_t block_size,
    int32_t q_heads,
    int32_t head_dim
) {
    qwen::qwen_pdl_wait();
    const int32_t qh = static_cast<int32_t>(blockIdx.x);
    const int32_t qr = static_cast<int32_t>(blockIdx.y);
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    constexpr int32_t kMaxSplits = 64;
    __shared__ float s_weights[kMaxSplits];
    __shared__ float s_inv_denom;

    if (tid < 32) {
        const int32_t sp0 = tid;
        const int32_t sp1 = tid + 32;
        const int64_t base_seq = static_cast<int64_t>(seq_idx) * num_splits;
        const float lse0 = (sp0 < num_splits)
            ? partial_lse[((base_seq + sp0) * block_size + qr) * q_heads + qh]
            : -INFINITY;
        const float lse1 = (sp1 < num_splits)
            ? partial_lse[((base_seq + sp1) * block_size + qr) * q_heads + qh]
            : -INFINITY;
        float m_max = fmaxf(lse0, lse1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, off));
        }
        const float w0 = (sp0 < num_splits && lse0 > -INFINITY && m_max > -INFINITY) ? expf(lse0 - m_max) : 0.0f;
        const float w1 = (sp1 < num_splits && lse1 > -INFINITY && m_max > -INFINITY) ? expf(lse1 - m_max) : 0.0f;
        if (sp0 < num_splits) s_weights[sp0] = w0;
        if (sp1 < num_splits) s_weights[sp1] = w1;
        float denom = w0 + w1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            denom += __shfl_xor_sync(0xFFFFFFFFu, denom, off);
        }
        if (tid == 0) {
            s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_denom = s_inv_denom;
    uint16_t* out_row =
        out + ((static_cast<int64_t>(seq_idx) * block_size + qr) * q_heads + qh) * head_dim;

    for (int32_t d = tid; d < head_dim; d += 128) {
        float acc = 0.0f;
        for (int32_t sp = 0; sp < num_splits; ++sp) {
            const float w = s_weights[sp];
            if (w == 0.0f) continue;
            const int64_t off =
                (((static_cast<int64_t>(seq_idx) * num_splits + sp) * block_size + qr) * q_heads + qh) *
                    head_dim + d;
            acc = qwen::f32_fma_rn(w, partial_out[off], acc);
        }
        out_row[d] = qwen::f32_to_bf16(acc * inv_denom);
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 5. CandidateSelector Greedy Lattice Walk
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) dflash2_selector_walk_kernel(
    const int32_t* __restrict__ candidate_ids,   // [batch, num_slots, top_k]
    const float* __restrict__ unary_logits,      // [batch, num_slots, top_k]
    const uint16_t* __restrict__ h_proj,         // [batch, num_slots, rank]
    const uint16_t* __restrict__ pred_codebook,  // [vocab_size, rank]
    const uint16_t* __restrict__ succ_codebook,  // [vocab_size, rank]
    const int32_t* __restrict__ anchor_ids,      // [batch]
    int32_t* __restrict__ draft_out,             // [batch, num_slots]
    float* __restrict__ draft_scores,            // optional [batch, num_slots]
    int32_t batch_size,
    int32_t num_slots,
    int32_t top_k,
    int32_t rank,
    int32_t vocab_size
) {
    qwen::qwen_pdl_wait();
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    constexpr int32_t kMaxSmemRank = 4096;
    constexpr int32_t kMaxSmemScores = 256;
    __shared__ float s_ph[kMaxSmemRank];
    __shared__ float s_scores[kMaxSmemScores];
    __shared__ int32_t s_prev;

    if (tid == 0) {
        s_prev = __ldg(anchor_ids + b);
    }
    __syncthreads();

    const bool use_smem_ph = (rank <= kMaxSmemRank);

    for (int32_t slot = 0; slot < num_slots; ++slot) {
        const int32_t prev = s_prev;
        const bool prev_valid = (prev >= 0 && prev < vocab_size);
        const uint16_t* pred_row = prev_valid ? (pred_codebook + static_cast<int64_t>(prev) * rank) : nullptr;
        const uint16_t* h_row = h_proj + (static_cast<int64_t>(b) * num_slots + slot) * rank;

        if (use_smem_ph) {
            for (int32_t r = tid; r < rank; r += 256) {
                const float pv = prev_valid ? qwen::bf16_to_f32(__ldg(pred_row + r)) : 0.0f;
                const float hv = qwen::bf16_to_f32(__ldg(h_row + r));
                s_ph[r] = pv * hv;
            }
            __syncthreads();
        }

        const int64_t slot_cand_base = (static_cast<int64_t>(b) * num_slots + slot) * top_k;
        float best_score = -INFINITY;
        int32_t best_c = 0;

        for (int32_t c_base = 0; c_base < top_k; c_base += kMaxSmemScores) {
            const int32_t c_cnt = min(kMaxSmemScores, top_k - c_base);
            for (int32_t cl = warp; cl < c_cnt; cl += 8) {
                const int32_t c = c_base + cl;
                const int32_t cand = __ldg(candidate_ids + slot_cand_base + c);
                float dot = 0.0f;
                if (prev_valid && cand >= 0 && cand < vocab_size) {
                    const uint16_t* succ_row = succ_codebook + static_cast<int64_t>(cand) * rank;
                    if (use_smem_ph) {
                        for (int32_t r = lane; r < rank; r += 32) {
                            dot = qwen::f32_fma_rn(s_ph[r], qwen::bf16_to_f32(__ldg(succ_row + r)), dot);
                        }
                    } else {
                        for (int32_t r = lane; r < rank; r += 32) {
                            const float ph =
                                qwen::bf16_to_f32(__ldg(pred_row + r)) *
                                qwen::bf16_to_f32(__ldg(h_row + r));
                            dot = qwen::f32_fma_rn(ph, qwen::bf16_to_f32(__ldg(succ_row + r)), dot);
                        }
                    }
                }
                const float edge = qwen::warp_sum(dot);
                if (lane == 0) {
                    s_scores[cl] = __ldg(unary_logits + slot_cand_base + c) + edge;
                }
            }
            __syncthreads();

            if (tid == 0) {
                for (int32_t cl = 0; cl < c_cnt; ++cl) {
                    const int32_t c = c_base + cl;
                    const float sc = s_scores[cl];
                    if (c == 0 || sc > best_score) {
                        best_score = sc;
                        best_c = c;
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            const int32_t chosen = __ldg(candidate_ids + slot_cand_base + best_c);
            const int64_t out_off = static_cast<int64_t>(b) * num_slots + slot;
            draft_out[out_off] = chosen;
            if (draft_scores != nullptr) {
                draft_scores[out_off] = best_score;
            }
            s_prev = chosen;
        }
        __syncthreads();
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 6. Fused lm_head Top-16 (NVFP4 primary + FP8 & BF16 fallbacks)
// ---------------------------------------------------------------------------

constexpr int32_t kLmHeadTopK = 16;
constexpr int32_t kLmHeadMaxBlocks = 376; // 2 * 188 SMs = 1 balanced wave on RTX PRO 6000 Blackwell

inline int32_t choose_lm_head_blocks(int32_t vocab_size) {
    constexpr int32_t kTileRows = 16; // 4 warps * 4 rows/warp
    const int32_t total_tiles = (vocab_size + kTileRows - 1) / kTileRows;
    return std::max(1, std::min(kLmHeadMaxBlocks, total_tiles));
}

inline int32_t choose_lm_head_tc_blocks(int32_t vocab_size) {
    constexpr int32_t kTileRows = 64; // 4 warps * 2 m16n8 atoms = 64 vocab rows/tile
    const int32_t total_tiles = (vocab_size + kTileRows - 1) / kTileRows;
    return std::max(1, std::min(kLmHeadMaxBlocks, total_tiles));
}

// ---------------------------------------------------------------------------
// SM120a FP16 Tensor Core NVFP4 lm_head helpers & Stage 1/2 kernels
// (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 with in-register
// cvt.rn.f16x2.e2m1x2 + __hmul2(sf_h2) — zero activation quantization,
// zero B-SMEM, 100% HBM-bound on 286 MB NVFP4 vocab weights).
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t dflash2_e2m1x2_byte_to_f16x2(uint32_t packed_byte) {
#if QWEN_NVFP4_SM120A_HW
    uint32_t h;
    const uint16_t p16 = static_cast<uint16_t>(packed_byte);
    asm("{\n"
        "  .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}\n"
        : "=r"(h)
        : "h"(p16));
    return h;
#else
    const float2 f2 = qwen_moe_nvfp4::e2m1_decode_pair(static_cast<uint8_t>(packed_byte));
    const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
    uint32_t out;
    std::memcpy(&out, &h2, 4);
    return out;
#endif
}

__device__ __forceinline__ __half2 dflash2_e4m3x2_to_half2(uint16_t sf2) {
#if defined(QWEN_MOE_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(sf2, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&h2);
#else
    const float2 f2 = qwen_moe_nvfp4::e4m3x2_to_f32x2(sf2);
    return __floats2half2_rn(f2.x, f2.y);
#endif
}

__device__ __forceinline__ uint32_t dflash2_f16x2_mul_u32(uint32_t h_u32, __half2 sf_h2) {
    const __half2 h = *reinterpret_cast<const __half2*>(&h_u32);
    const __half2 p = __hmul2(h, sf_h2);
    uint32_t out;
    std::memcpy(&out, &p, 4);
    return out;
}

__device__ __forceinline__ uint32_t dflash2_bf16x2_to_f16x2_clamped(uint32_t bf2) {
    float f0 = __uint_as_float((bf2 & 0xFFFFu) << 16);
    float f1 = __uint_as_float(bf2 & 0xFFFF0000u);
    f0 = fminf(fmaxf(f0, -65504.0f), 65504.0f);
    f1 = fminf(fmaxf(f1, -65504.0f), 65504.0f);
    const __half2 h2 = __floats2half2_rn(f0, f1);
    uint32_t out;
    std::memcpy(&out, &h2, 4);
    return out;
}

template <int32_t MaxM, int32_t kSmemStride>
__device__ __forceinline__ void dflash2_lm_head_nvfp4_tc_stage_x(
    const uint16_t* __restrict__ x_bf16,
    uint16_t (&sA)[MaxM][kSmemStride],
    uint16_t (&sZero)[8],
    int32_t M,
    int32_t K,
    int32_t tid
) {
    if (tid < 8) {
        sZero[tid] = 0u;
    }
    const bool vec8 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u);
    if (vec8) {
        const int32_t n8 = K >> 3;
        const int32_t total_chunks = MaxM * n8;
        for (int32_t idx = tid; idx < total_chunks; idx += 128) {
            const int32_t r = idx / n8;
            const int32_t c8 = (idx - r * n8) << 3;
            uint4 out_u4 = make_uint4(0u, 0u, 0u, 0u);
            if (r < M) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    x_bf16 + static_cast<int64_t>(r) * K + c8));
                out_u4.x = dflash2_bf16x2_to_f16x2_clamped(raw.x);
                out_u4.y = dflash2_bf16x2_to_f16x2_clamped(raw.y);
                out_u4.z = dflash2_bf16x2_to_f16x2_clamped(raw.z);
                out_u4.w = dflash2_bf16x2_to_f16x2_clamped(raw.w);
            }
            *reinterpret_cast<uint4*>(&sA[r][c8]) = out_u4;
        }
    } else {
        const int32_t total = MaxM * K;
        for (int32_t idx = tid; idx < total; idx += 128) {
            const int32_t r = idx / K;
            const int32_t c = idx - r * K;
            uint16_t h_raw = 0u;
            if (r < M) {
                float f = qwen::bf16_to_f32(__ldg(x_bf16 + static_cast<int64_t>(r) * K + c));
                f = fminf(fmaxf(f, -65504.0f), 65504.0f);
                const __half h = __float2half_rn(f);
                std::memcpy(&h_raw, &h, 2);
            }
            sA[r][c] = h_raw;
        }
    }
}

template <int32_t MaxM, int32_t kSmemStride>
__device__ __forceinline__ void dflash2_lm_head_nvfp4_tc_compute_tile(
    const uint16_t (&sA)[MaxM][kSmemStride],
    const uint16_t (&sZero)[8],
    const uint8_t* w0_ptr,
    const uint8_t* bs0_ptr,
    const uint8_t* w1_ptr,
    const uint8_t* bs1_ptr,
    int32_t K,
    uint64_t pol,
    int32_t lane,
    float (&d0)[4],
    float (&d1)[4]
) {
    d0[0] = d0[1] = d0[2] = d0[3] = 0.0f;
    d1[0] = d1[1] = d1[2] = d1[3] = 0.0f;

    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t mat_id = lane >> 3;
    const int32_t row_in_mat = lane & 7;
    const bool is_lower_m = (mat_id & 1) != 0;
    const int32_t mat_k = (mat_id >> 1) << 3;
    const uint32_t shift = static_cast<uint32_t>(tg << 3);

    const int32_t k_chunks = K >> 7;
    if (k_chunks <= 0) return;

    uint4 ws0_cur = (w0_ptr != nullptr)
        ? qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w0_ptr + (tg << 4), pol)
        : make_uint4(0u, 0u, 0u, 0u);
    uint16_t bs0_cur = (bs0_ptr != nullptr)
        ? __ldg(reinterpret_cast<const uint16_t*>(bs0_ptr + (tg << 1)))
        : 0u;
    uint4 ws1_cur = (w1_ptr != nullptr)
        ? qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w1_ptr + (tg << 4), pol)
        : make_uint4(0u, 0u, 0u, 0u);
    uint16_t bs1_cur = (bs1_ptr != nullptr)
        ? __ldg(reinterpret_cast<const uint16_t*>(bs1_ptr + (tg << 1)))
        : 0u;

    for (int32_t kc = 0; kc < k_chunks; ++kc) {
        uint4 ws0_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint16_t bs0_nxt = 0u;
        uint4 ws1_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint16_t bs1_nxt = 0u;
        if (kc + 1 < k_chunks) {
            const int32_t w_off = ((kc + 1) << 6) + (tg << 4);
            const int32_t bs_off = ((kc + 1) << 3) + (tg << 1);
            if (w0_ptr != nullptr) {
                ws0_nxt = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w0_ptr + w_off, pol);
                bs0_nxt = __ldg(reinterpret_cast<const uint16_t*>(bs0_ptr + bs_off));
            }
            if (w1_ptr != nullptr) {
                ws1_nxt = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w1_ptr + w_off, pol);
                bs1_nxt = __ldg(reinterpret_cast<const uint16_t*>(bs1_ptr + bs_off));
            }
        }

        const int32_t k_base = kc << 7;
        #pragma unroll
        for (int src = 0; src < 4; ++src) {
            const int32_t src_lane = (gid << 2) | src;
            const uint32_t w0x = __shfl_sync(0xFFFFFFFFu, ws0_cur.x, src_lane);
            const uint32_t w0y = __shfl_sync(0xFFFFFFFFu, ws0_cur.y, src_lane);
            const uint32_t w0z = __shfl_sync(0xFFFFFFFFu, ws0_cur.z, src_lane);
            const uint32_t w0w = __shfl_sync(0xFFFFFFFFu, ws0_cur.w, src_lane);
            const uint32_t b0s = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(bs0_cur), src_lane);

            const uint32_t w1x = __shfl_sync(0xFFFFFFFFu, ws1_cur.x, src_lane);
            const uint32_t w1y = __shfl_sync(0xFFFFFFFFu, ws1_cur.y, src_lane);
            const uint32_t w1z = __shfl_sync(0xFFFFFFFFu, ws1_cur.z, src_lane);
            const uint32_t w1w = __shfl_sync(0xFFFFFFFFu, ws1_cur.w, src_lane);
            const uint32_t b1s = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(bs1_cur), src_lane);

            const __half2 sf0_pair = dflash2_e4m3x2_to_half2(static_cast<uint16_t>(b0s));
            const __half2 sf1_pair = dflash2_e4m3x2_to_half2(static_cast<uint16_t>(b1s));
            const __half2 sf0_lo = __low2half2(sf0_pair);
            const __half2 sf0_hi = __high2half2(sf0_pair);
            const __half2 sf1_lo = __low2half2(sf1_pair);
            const __half2 sf1_hi = __high2half2(sf1_pair);

            const int32_t k_sub0 = k_base + (src << 5);

            // Sub-block 0: k in [k_sub0 .. k_sub0 + 15]
            {
                uint32_t a_frag[4];
                const void* a_ptr = is_lower_m
                    ? static_cast<const void*>(&sZero[0])
                    : static_cast<const void*>(&sA[row_in_mat][k_sub0 + mat_k]);
                sm120_attn::ldmatrix_x4(a_ptr, a_frag);

                uint32_t b0_frag[2];
                b0_frag[0] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w0x >> shift), sf0_lo);
                b0_frag[1] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w0y >> shift), sf0_lo);
                sm120_attn::mma_m16n8k16(a_frag, b0_frag, d0, static_cast<__half*>(nullptr));

                uint32_t b1_frag[2];
                b1_frag[0] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w1x >> shift), sf1_lo);
                b1_frag[1] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w1y >> shift), sf1_lo);
                sm120_attn::mma_m16n8k16(a_frag, b1_frag, d1, static_cast<__half*>(nullptr));
            }
            // Sub-block 1: k in [k_sub0 + 16 .. k_sub0 + 31]
            {
                uint32_t a_frag[4];
                const void* a_ptr = is_lower_m
                    ? static_cast<const void*>(&sZero[0])
                    : static_cast<const void*>(&sA[row_in_mat][k_sub0 + 16 + mat_k]);
                sm120_attn::ldmatrix_x4(a_ptr, a_frag);

                uint32_t b0_frag[2];
                b0_frag[0] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w0z >> shift), sf0_hi);
                b0_frag[1] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w0w >> shift), sf0_hi);
                sm120_attn::mma_m16n8k16(a_frag, b0_frag, d0, static_cast<__half*>(nullptr));

                uint32_t b1_frag[2];
                b1_frag[0] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w1z >> shift), sf1_hi);
                b1_frag[1] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w1w >> shift), sf1_hi);
                sm120_attn::mma_m16n8k16(a_frag, b1_frag, d1, static_cast<__half*>(nullptr));
            }
        }

        ws0_cur = ws0_nxt;
        bs0_cur = bs0_nxt;
        ws1_cur = ws1_nxt;
        bs1_cur = bs1_nxt;
    }
}

template <int32_t MaxM = 8, int32_t kBN = 64, int32_t FullK = 2048>
__global__ void __launch_bounds__(128) dflash2_lm_head_nvfp4_tc_argmax_stage1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    float* __restrict__ block_vals,    // [M, num_blocks]
    int32_t* __restrict__ block_idxs,  // [M, num_blocks]
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t num_blocks
) {
    qwen::qwen_pdl_wait();
    static_assert(MaxM == 8, "dflash2_lm_head_nvfp4_tc_argmax_stage1_kernel requires MaxM == 8");
    static_assert(kBN == 64, "dflash2_lm_head_nvfp4_tc_argmax_stage1_kernel requires kBN == 64");
    static_assert((FullK & 127) == 0, "FullK must be a multiple of 128");
    // Row stride FullK + 8 halfs = 4112B (mod 128 == 16 -> 0 bank conflicts on ldmatrix.x4).
    constexpr int32_t kSmemStride = FullK + 8;
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemStride) * sizeof(uint16_t) +
        8 * sizeof(uint16_t) + MaxM * 4 * (sizeof(float) + sizeof(int32_t)) <= 49152,
        "dflash2_lm_head_nvfp4_tc_argmax_stage1_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t sA[MaxM][kSmemStride];
    __shared__ __align__(16) uint16_t sZero[8];
    __shared__ float s_rv[MaxM][4];
    __shared__ int32_t s_ri[MaxM][4];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    dflash2_lm_head_nvfp4_tc_stage_x<MaxM, kSmemStride>(x_bf16, sA, sZero, M, K, tid);
    __syncthreads();

    float best_v = -INFINITY;
    int32_t best_i = V;

    const int32_t total_tiles = (V + kBN - 1) / kBN;
    for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += num_blocks) {
        const int32_t n_warp = tile * kBN + warp * 16;
        if (n_warp >= V) break;

        const int32_t nr0 = n_warp + gid;
        const int32_t nr1 = n_warp + 8 + gid;
        const uint8_t* w0_ptr = (nr0 < V) ? (w_fp4 + static_cast<int64_t>(nr0) * k_half) : nullptr;
        const uint8_t* bs0_ptr = (nr0 < V) ? (w_block_sc + static_cast<int64_t>(nr0) * k_blocks) : nullptr;
        const uint8_t* w1_ptr = (nr1 < V) ? (w_fp4 + static_cast<int64_t>(nr1) * k_half) : nullptr;
        const uint8_t* bs1_ptr = (nr1 < V) ? (w_block_sc + static_cast<int64_t>(nr1) * k_blocks) : nullptr;

        float d0[4], d1[4];
        dflash2_lm_head_nvfp4_tc_compute_tile<MaxM, kSmemStride>(
            sA, sZero, w0_ptr, bs0_ptr, w1_ptr, bs1_ptr, K, pol, lane, d0, d1);

        if (gid < M) {
            const int32_t c0 = n_warp + (tg << 1);
            const int32_t c1 = c0 + 1;
            const int32_t c2 = c0 + 8;
            const int32_t c3 = c2 + 1;
            auto upd = [&](float v, int32_t col) {
                if (isnan(v)) v = -INFINITY;
                if (topk_better(v, col, best_v, best_i)) {
                    best_v = v;
                    best_i = col;
                }
            };
            if (c0 < V) upd(d0[0] * __ldg(row_gs + c0), c0);
            if (c1 < V) upd(d0[1] * __ldg(row_gs + c1), c1);
            if (c2 < V) upd(d1[0] * __ldg(row_gs + c2), c2);
            if (c3 < V) upd(d1[1] * __ldg(row_gs + c3), c3);
        }
    }

    // Quad reduce across tg = 0..3 (within each token gid)
    #pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (topk_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (tg == 0 && gid < M) {
        s_rv[gid][warp] = best_v;
        s_ri[gid][warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (gid < M) ? s_rv[gid][tg] : -INFINITY;
        int32_t wi = (gid < M) ? s_ri[gid][tg] : V;
        #pragma unroll
        for (int off = 2; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (topk_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (tg == 0 && gid < M) {
            const int64_t off = static_cast<int64_t>(gid) * num_blocks + static_cast<int32_t>(blockIdx.x);
            block_vals[off] = wv;
            block_idxs[off] = wi;
        }
    }
    qwen::qwen_pdl_trigger();
}

// Stage 2 argmax reduction: 1 CTA per row, 128 threads -> out_ids[M].
__global__ void __launch_bounds__(128) dflash2_lm_head_argmax_reduce_kernel(
    const float* __restrict__ block_vals,    // [M, num_blocks]
    const int32_t* __restrict__ block_idxs,  // [M, num_blocks]
    int32_t* __restrict__ out_ids,           // [M]
    int32_t M,
    int32_t num_blocks,
    int32_t V
) {
    qwen::qwen_pdl_wait();
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    float best_v = -INFINITY;
    int32_t best_i = V;
    const int64_t row_base = static_cast<int64_t>(row) * num_blocks;
    for (int32_t blk = tid; blk < num_blocks; blk += 128) {
        const float v = block_vals[row_base + blk];
        const int32_t idx = block_idxs[row_base + blk];
        if (topk_better(v, idx, best_v, best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (topk_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    if (lane == 0) {
        s_wv[warp] = best_v;
        s_wi[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < 4) ? s_wv[lane] : -INFINITY;
        int32_t wi = (lane < 4) ? s_wi[lane] : V;
        #pragma unroll
        for (int off = 2; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (topk_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            out_ids[row] = (wi >= 0 && wi < V) ? wi : -1;
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ void __launch_bounds__(256) dflash2_extract_col0_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ out_ids,
    int32_t M,
    int32_t stride
) {
    qwen::qwen_pdl_wait();
    const int32_t r = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (r < M) {
        out_ids[r] = topk_ids[static_cast<int64_t>(r) * stride];
    }
    qwen::qwen_pdl_trigger();
}

// SM120a FP16 Tensor Core Stage 1 NVFP4 lm_head Top-16 kernel:
// Same 100% HBM-bound mma.m16n8k16 mainloop as argmax, maintaining an exact
// quad-distributed Top-16 (4 regs/lane across tg=0..3 per token gid) with
// zero warp divergence and parallel 4-warp SMEM reduction at CTA exit.
template <int32_t MaxM = 8, int32_t kBN = 64, int32_t FullK = 2048>
__global__ void __launch_bounds__(128) dflash2_lm_head_nvfp4_tc_topk16_stage1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    float* __restrict__ block_vals,    // [M, num_blocks, 16]
    int32_t* __restrict__ block_idxs,  // [M, num_blocks, 16]
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t num_blocks
) {
    qwen::qwen_pdl_wait();
    static_assert(MaxM == 8, "dflash2_lm_head_nvfp4_tc_topk16_stage1_kernel requires MaxM == 8");
    static_assert(kBN == 64, "dflash2_lm_head_nvfp4_tc_topk16_stage1_kernel requires kBN == 64");
    static_assert((FullK & 127) == 0, "FullK must be a multiple of 128");
    constexpr int32_t kSmemStride = FullK + 8;
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemStride) * sizeof(uint16_t) +
        8 * sizeof(uint16_t) <= 49152,
        "dflash2_lm_head_nvfp4_tc_topk16_stage1_kernel SMEM exceeds 48 KiB");
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemStride) * sizeof(uint16_t) >=
        static_cast<size_t>(MaxM) * 64 * (sizeof(float) + sizeof(int32_t)),
        "sA SMEM too small to reuse for Top-16 epilogue");

    __shared__ __align__(16) uint16_t sA[MaxM][kSmemStride];
    __shared__ __align__(16) uint16_t sZero[8];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();

    dflash2_lm_head_nvfp4_tc_stage_x<MaxM, kSmemStride>(x_bf16, sA, sZero, M, K, tid);
    __syncthreads();

    float tk_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t tk_i[4] = {V, V, V, V};
    float my_min_v = -INFINITY;
    int32_t my_min_i = V;
    int32_t my_min_slot = 0;
    float q_min_v = -INFINITY;
    int32_t q_min_i = V;
    int32_t q_min_pos = 0;

    auto recompute_quad_min = [&]() {
        float wv = my_min_v;
        int32_t wi = my_min_i;
        int32_t wp = (tg << 2) | my_min_slot;
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, wp, off);
            if (topk_worse_with_lane(ov, oi, op, wv, wi, wp)) {
                wv = ov;
                wi = oi;
                wp = op;
            }
        }
        q_min_v = wv;
        q_min_i = wi;
        q_min_pos = wp;
    };

    const int32_t total_tiles = (V + kBN - 1) / kBN;
    for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += num_blocks) {
        const int32_t n_warp = tile * kBN + warp * 16;
        if (n_warp >= V) break;

        const int32_t nr0 = n_warp + gid;
        const int32_t nr1 = n_warp + 8 + gid;
        const uint8_t* w0_ptr = (nr0 < V) ? (w_fp4 + static_cast<int64_t>(nr0) * k_half) : nullptr;
        const uint8_t* bs0_ptr = (nr0 < V) ? (w_block_sc + static_cast<int64_t>(nr0) * k_blocks) : nullptr;
        const uint8_t* w1_ptr = (nr1 < V) ? (w_fp4 + static_cast<int64_t>(nr1) * k_half) : nullptr;
        const uint8_t* bs1_ptr = (nr1 < V) ? (w_block_sc + static_cast<int64_t>(nr1) * k_blocks) : nullptr;

        float d0[4], d1[4];
        dflash2_lm_head_nvfp4_tc_compute_tile<MaxM, kSmemStride>(
            sA, sZero, w0_ptr, bs0_ptr, w1_ptr, bs1_ptr, K, pol, lane, d0, d1);

        const int32_t c[4] = {
            n_warp + (tg << 1),
            n_warp + (tg << 1) + 1,
            n_warp + 8 + (tg << 1),
            n_warp + 8 + (tg << 1) + 1
        };
        float v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (gid < M) {
            if (c[0] < V) { float t = d0[0] * __ldg(row_gs + c[0]); v[0] = isnan(t) ? -INFINITY : t; }
            if (c[1] < V) { float t = d0[1] * __ldg(row_gs + c[1]); v[1] = isnan(t) ? -INFINITY : t; }
            if (c[2] < V) { float t = d1[0] * __ldg(row_gs + c[2]); v[2] = isnan(t) ? -INFINITY : t; }
            if (c[3] < V) { float t = d1[1] * __ldg(row_gs + c[3]); v[3] = isnan(t) ? -INFINITY : t; }
        }

        uint32_t local_mask = 0u;
        if (gid < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c[j] < V && topk_better(v[j], c[j], q_min_v, q_min_i)) {
                    local_mask |= (1u << j);
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, local_mask != 0u)) {
            #pragma unroll
            for (int src = 0; src < 4; ++src) {
                const int32_t src_lane = (gid << 2) | src;
                const uint32_t smask = __shfl_sync(0xFFFFFFFFu, local_mask, src_lane);
                if (__any_sync(0xFFFFFFFFu, smask != 0u)) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float cv = __shfl_sync(0xFFFFFFFFu, v[j], src_lane);
                        const int32_t ci = __shfl_sync(0xFFFFFFFFu, c[j], src_lane);
                        const bool do_ins =
                            (gid < M) && ((smask & (1u << j)) != 0u) &&
                            topk_better(cv, ci, q_min_v, q_min_i);
                        if (do_ins && tg == (q_min_pos >> 2)) {
                            const int32_t slot = q_min_pos & 3;
                            tk_v[slot] = cv;
                            tk_i[slot] = ci;
                            my_min_v = tk_v[0];
                            my_min_i = tk_i[0];
                            my_min_slot = 0;
                            #pragma unroll
                            for (int s = 1; s < 4; ++s) {
                                if (topk_worse_with_lane(tk_v[s], tk_i[s], s, my_min_v, my_min_i, my_min_slot)) {
                                    my_min_v = tk_v[s];
                                    my_min_i = tk_i[s];
                                    my_min_slot = s;
                                }
                            }
                        }
                        if (__any_sync(0xFFFFFFFFu, do_ins)) {
                            recompute_quad_min();
                        }
                    }
                }
            }
        }
    }

    // Reuse sA SMEM to merge 4 warps' 16 candidates (64 total per token) in parallel across 4 warps.
    __syncthreads();
    float* s_all_v = reinterpret_cast<float*>(&sA[0][0]);
    int32_t* s_all_i = reinterpret_cast<int32_t*>(s_all_v + MaxM * 64);
    if (gid < M) {
        const int32_t base = gid * 64 + warp * 16 + (tg << 2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_all_v[base + j] = tk_v[j];
            s_all_i[base + j] = tk_i[j];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int32_t t = warp + step * 4;
        if (t >= M) break;
        float v0 = s_all_v[t * 64 + lane];
        int32_t i0 = s_all_i[t * 64 + lane];
        float v1 = s_all_v[t * 64 + lane + 32];
        int32_t i1 = s_all_i[t * 64 + lane + 32];
        const int64_t out_base =
            (static_cast<int64_t>(t) * num_blocks + static_cast<int32_t>(blockIdx.x)) * kLmHeadTopK;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const bool pick0 = topk_better(v0, i0, v1, i1);
            float bv = pick0 ? v0 : v1;
            int32_t bi = pick0 ? i0 : i1;
            int32_t bsrc = (lane << 1) | (pick0 ? 0 : 1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                const int32_t osrc = __shfl_xor_sync(0xFFFFFFFFu, bsrc, off);
                if (topk_better(ov, oi, bv, bi) || (ov == bv && oi == bi && osrc < bsrc)) {
                    bv = ov;
                    bi = oi;
                    bsrc = osrc;
                }
            }
            if (lane == 0) {
                block_vals[out_base + k] = (bi < V) ? bv : -INFINITY;
                block_idxs[out_base + k] = (bi < V) ? bi : V;
            }
            if ((bsrc >> 1) == lane) {
                if ((bsrc & 1) == 0) {
                    v0 = -INFINITY;
                    i0 = V + 1;
                } else {
                    v1 = -INFINITY;
                    i1 = V + 1;
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// SM120a FP16 Tensor Core Stage 1 NVFP4 lm_head Top-16 kernel for M in 9..16 (and K > 2048):
// Streaming-A (BK = 128, 2-stage sA[2][16][136] = 8,704 B SMEM -> <= 48 KiB with 8 CTAs/SM),
// persistent 376 CTAs, 4 warps x 2 m16n8 atoms = 64 vocab rows/tile, reading w_fp4 ONCE for
// all 16 tokens while maintaining quad-distributed Top-16 for both r0=gid (0..7) and r1=gid+8 (8..15).
template <int32_t MaxM = 16, int32_t kBN = 64, int32_t kBK = 128>
__global__ void __launch_bounds__(128) dflash2_lm_head_nvfp4_tc_topk16_m16_stage1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_block_sc,
    const float* __restrict__ row_gs,
    float* __restrict__ block_vals,    // [M, num_blocks, 16]
    int32_t* __restrict__ block_idxs,  // [M, num_blocks, 16]
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t num_blocks
) {
    qwen::qwen_pdl_wait();
    static_assert(MaxM == 16, "dflash2_lm_head_nvfp4_tc_topk16_m16_stage1_kernel requires MaxM == 16");
    static_assert(kBN == 64, "dflash2_lm_head_nvfp4_tc_topk16_m16_stage1_kernel requires kBN == 64");
    static_assert(kBK == 128, "dflash2_lm_head_nvfp4_tc_topk16_m16_stage1_kernel requires kBK == 128");
    // Row stride 136 halfs = 272B (0 bank conflicts on ldmatrix.x4).
    // 2 * 16 * 136 * 2 = 8,704 B SMEM (>= 8,192 B needed for 16 * 64 * 8B epilogue).
    constexpr int32_t kSmemStride = kBK + 8;
    static_assert(
        static_cast<size_t>(2) * static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemStride) * sizeof(uint16_t) <= 49152,
        "dflash2_lm_head_nvfp4_tc_topk16_m16_stage1_kernel SMEM exceeds 48 KiB");
    static_assert(
        static_cast<size_t>(2) * static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemStride) * sizeof(uint16_t) >=
        static_cast<size_t>(MaxM) * 64 * (sizeof(float) + sizeof(int32_t)),
        "sA SMEM too small to reuse for Top-16 epilogue");

    __shared__ __align__(16) uint16_t sA[2][MaxM][kSmemStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t mat_row = lane & 15;       // 0..15 for m16 ldmatrix.x4
    const int32_t mat_k = (lane >> 4) << 3;  // 0 for lanes 0..15, 8 for lanes 16..31
    const uint32_t shift = static_cast<uint32_t>(tg << 3);

    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const int32_t k_chunks = K >> 7;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();
    const bool x_vec8 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u);

    auto stage_x_chunk = [&](int stage, int32_t k_base) {
        if (x_vec8) {
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int32_t idx = tid + iter * 128; // 0..255 = 16 rows * 16 uint4s
                const int32_t r = idx >> 4;           // 0..15
                const int32_t c8 = (idx & 15) << 3;   // 0, 8, ..., 120
                uint4 out_u4 = make_uint4(0u, 0u, 0u, 0u);
                if (r < M) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        x_bf16 + static_cast<int64_t>(r) * K + k_base + c8));
                    out_u4.x = dflash2_bf16x2_to_f16x2_clamped(raw.x);
                    out_u4.y = dflash2_bf16x2_to_f16x2_clamped(raw.y);
                    out_u4.z = dflash2_bf16x2_to_f16x2_clamped(raw.z);
                    out_u4.w = dflash2_bf16x2_to_f16x2_clamped(raw.w);
                }
                *reinterpret_cast<uint4*>(&sA[stage][r][c8]) = out_u4;
            }
        } else {
            for (int32_t idx = tid; idx < MaxM * kBK; idx += 128) {
                const int32_t r = idx >> 7;
                const int32_t c = idx & 127;
                uint16_t h_raw = 0u;
                if (r < M) {
                    float f = qwen::bf16_to_f32(__ldg(x_bf16 + static_cast<int64_t>(r) * K + k_base + c));
                    f = fminf(fmaxf(f, -65504.0f), 65504.0f);
                    const __half h = __float2half_rn(f);
                    std::memcpy(&h_raw, &h, 2);
                }
                sA[stage][r][c] = h_raw;
            }
        }
    };

    // Quad-distributed Top-16 state for r0 = gid (h=0) and r1 = gid + 8 (h=1): 8 regs/lane.
    float tk_v[2][4] = {
        {-INFINITY, -INFINITY, -INFINITY, -INFINITY},
        {-INFINITY, -INFINITY, -INFINITY, -INFINITY}
    };
    int32_t tk_i[2][4] = {
        {V, V, V, V},
        {V, V, V, V}
    };
    float my_min_v[2] = {-INFINITY, -INFINITY};
    int32_t my_min_i[2] = {V, V};
    int32_t my_min_slot[2] = {0, 0};
    float q_min_v[2] = {-INFINITY, -INFINITY};
    int32_t q_min_i[2] = {V, V};
    int32_t q_min_pos[2] = {0, 0};

    auto recompute_quad_min = [&](int h) {
        float wv = my_min_v[h];
        int32_t wi = my_min_i[h];
        int32_t wp = (tg << 2) | my_min_slot[h];
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, wp, off);
            if (topk_worse_with_lane(ov, oi, op, wv, wi, wp)) {
                wv = ov;
                wi = oi;
                wp = op;
            }
        }
        q_min_v[h] = wv;
        q_min_i[h] = wi;
        q_min_pos[h] = wp;
    };

    const int32_t total_tiles = (V + kBN - 1) / kBN;
    for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += num_blocks) {
        if (tile != static_cast<int32_t>(blockIdx.x)) {
            __syncthreads();
        }
        const int32_t n_warp = tile * kBN + warp * 16;
        const int32_t nr0 = n_warp + gid;
        const int32_t nr1 = n_warp + 8 + gid;
        const uint8_t* w0_ptr = (nr0 < V) ? (w_fp4 + static_cast<int64_t>(nr0) * k_half) : nullptr;
        const uint8_t* bs0_ptr = (nr0 < V) ? (w_block_sc + static_cast<int64_t>(nr0) * k_blocks) : nullptr;
        const uint8_t* w1_ptr = (nr1 < V) ? (w_fp4 + static_cast<int64_t>(nr1) * k_half) : nullptr;
        const uint8_t* bs1_ptr = (nr1 < V) ? (w_block_sc + static_cast<int64_t>(nr1) * k_blocks) : nullptr;

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (k_chunks > 0) {
            stage_x_chunk(0, 0);
            uint4 ws0_cur = (w0_ptr != nullptr)
                ? qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w0_ptr + (tg << 4), pol)
                : make_uint4(0u, 0u, 0u, 0u);
            uint16_t bs0_cur = (bs0_ptr != nullptr)
                ? __ldg(reinterpret_cast<const uint16_t*>(bs0_ptr + (tg << 1)))
                : 0u;
            uint4 ws1_cur = (w1_ptr != nullptr)
                ? qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w1_ptr + (tg << 4), pol)
                : make_uint4(0u, 0u, 0u, 0u);
            uint16_t bs1_cur = (bs1_ptr != nullptr)
                ? __ldg(reinterpret_cast<const uint16_t*>(bs1_ptr + (tg << 1)))
                : 0u;
            __syncthreads();

            for (int32_t kc = 0; kc < k_chunks; ++kc) {
                const int cur = kc & 1;
                const int nxt = cur ^ 1;
                uint4 ws0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint16_t bs0_nxt = 0u;
                uint4 ws1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint16_t bs1_nxt = 0u;
                if (kc + 1 < k_chunks) {
                    stage_x_chunk(nxt, (kc + 1) << 7);
                    const int32_t w_off = ((kc + 1) << 6) + (tg << 4);
                    const int32_t bs_off = ((kc + 1) << 3) + (tg << 1);
                    if (w0_ptr != nullptr) {
                        ws0_nxt = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w0_ptr + w_off, pol);
                        bs0_nxt = __ldg(reinterpret_cast<const uint16_t*>(bs0_ptr + bs_off));
                    }
                    if (w1_ptr != nullptr) {
                        ws1_nxt = qwen_moe_nvfp4::ld_nvfp4_uint4_pol<true>(w1_ptr + w_off, pol);
                        bs1_nxt = __ldg(reinterpret_cast<const uint16_t*>(bs1_ptr + bs_off));
                    }
                }

                #pragma unroll
                for (int src = 0; src < 4; ++src) {
                    const int32_t src_lane = (gid << 2) | src;
                    const uint32_t w0x = __shfl_sync(0xFFFFFFFFu, ws0_cur.x, src_lane);
                    const uint32_t w0y = __shfl_sync(0xFFFFFFFFu, ws0_cur.y, src_lane);
                    const uint32_t w0z = __shfl_sync(0xFFFFFFFFu, ws0_cur.z, src_lane);
                    const uint32_t w0w = __shfl_sync(0xFFFFFFFFu, ws0_cur.w, src_lane);
                    const uint32_t b0s = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(bs0_cur), src_lane);

                    const uint32_t w1x = __shfl_sync(0xFFFFFFFFu, ws1_cur.x, src_lane);
                    const uint32_t w1y = __shfl_sync(0xFFFFFFFFu, ws1_cur.y, src_lane);
                    const uint32_t w1z = __shfl_sync(0xFFFFFFFFu, ws1_cur.z, src_lane);
                    const uint32_t w1w = __shfl_sync(0xFFFFFFFFu, ws1_cur.w, src_lane);
                    const uint32_t b1s = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(bs1_cur), src_lane);

                    const __half2 sf0_pair = dflash2_e4m3x2_to_half2(static_cast<uint16_t>(b0s));
                    const __half2 sf1_pair = dflash2_e4m3x2_to_half2(static_cast<uint16_t>(b1s));
                    const __half2 sf0_lo = __low2half2(sf0_pair);
                    const __half2 sf0_hi = __high2half2(sf0_pair);
                    const __half2 sf1_lo = __low2half2(sf1_pair);
                    const __half2 sf1_hi = __high2half2(sf1_pair);

                    const int32_t k_sub_local = src << 5;

                    // Sub-block 0: k_local in [k_sub_local .. k_sub_local + 15]
                    {
                        uint32_t a_frag[4];
                        const void* a_ptr = static_cast<const void*>(&sA[cur][mat_row][k_sub_local + mat_k]);
                        sm120_attn::ldmatrix_x4(a_ptr, a_frag);

                        uint32_t b0_frag[2];
                        b0_frag[0] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w0x >> shift), sf0_lo);
                        b0_frag[1] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w0y >> shift), sf0_lo);
                        sm120_attn::mma_m16n8k16(a_frag, b0_frag, d0, static_cast<__half*>(nullptr));

                        uint32_t b1_frag[2];
                        b1_frag[0] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w1x >> shift), sf1_lo);
                        b1_frag[1] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w1y >> shift), sf1_lo);
                        sm120_attn::mma_m16n8k16(a_frag, b1_frag, d1, static_cast<__half*>(nullptr));
                    }
                    // Sub-block 1: k_local in [k_sub_local + 16 .. k_sub_local + 31]
                    {
                        uint32_t a_frag[4];
                        const void* a_ptr = static_cast<const void*>(&sA[cur][mat_row][k_sub_local + 16 + mat_k]);
                        sm120_attn::ldmatrix_x4(a_ptr, a_frag);

                        uint32_t b0_frag[2];
                        b0_frag[0] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w0z >> shift), sf0_hi);
                        b0_frag[1] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w0w >> shift), sf0_hi);
                        sm120_attn::mma_m16n8k16(a_frag, b0_frag, d0, static_cast<__half*>(nullptr));

                        uint32_t b1_frag[2];
                        b1_frag[0] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w1z >> shift), sf1_hi);
                        b1_frag[1] = dflash2_f16x2_mul_u32(dflash2_e2m1x2_byte_to_f16x2(w1w >> shift), sf1_hi);
                        sm120_attn::mma_m16n8k16(a_frag, b1_frag, d1, static_cast<__half*>(nullptr));
                    }
                }

                ws0_cur = ws0_nxt;
                bs0_cur = bs0_nxt;
                ws1_cur = ws1_nxt;
                bs1_cur = bs1_nxt;

                if (kc + 1 < k_chunks) {
                    __syncthreads();
                }
            }
        }

        const int32_t c[4] = {
            n_warp + (tg << 1),
            n_warp + (tg << 1) + 1,
            n_warp + 8 + (tg << 1),
            n_warp + 8 + (tg << 1) + 1
        };
        float gs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (c[0] < V) gs[0] = __ldg(row_gs + c[0]);
        if (c[1] < V) gs[1] = __ldg(row_gs + c[1]);
        if (c[2] < V) gs[2] = __ldg(row_gs + c[2]);
        if (c[3] < V) gs[3] = __ldg(row_gs + c[3]);

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int32_t tok_r = gid + (h << 3);
            float v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            if (tok_r < M) {
                const float raw_v[4] = {
                    (h == 0) ? d0[0] : d0[2],
                    (h == 0) ? d0[1] : d0[3],
                    (h == 0) ? d1[0] : d1[2],
                    (h == 0) ? d1[1] : d1[3]
                };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (c[j] < V) {
                        const float t = raw_v[j] * gs[j];
                        v[j] = isnan(t) ? -INFINITY : t;
                    }
                }
            }
            uint32_t local_mask = 0u;
            if (tok_r < M) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (c[j] < V && topk_better(v[j], c[j], q_min_v[h], q_min_i[h])) {
                        local_mask |= (1u << j);
                    }
                }
            }
            if (__any_sync(0xFFFFFFFFu, local_mask != 0u)) {
                #pragma unroll
                for (int src = 0; src < 4; ++src) {
                    const int32_t src_lane = (gid << 2) | src;
                    const uint32_t smask = __shfl_sync(0xFFFFFFFFu, local_mask, src_lane);
                    if (__any_sync(0xFFFFFFFFu, smask != 0u)) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float cv = __shfl_sync(0xFFFFFFFFu, v[j], src_lane);
                            const int32_t ci = __shfl_sync(0xFFFFFFFFu, c[j], src_lane);
                            const bool do_ins =
                                (tok_r < M) && ((smask & (1u << j)) != 0u) &&
                                topk_better(cv, ci, q_min_v[h], q_min_i[h]);
                            if (do_ins && tg == (q_min_pos[h] >> 2)) {
                                const int32_t slot = q_min_pos[h] & 3;
                                tk_v[h][slot] = cv;
                                tk_i[h][slot] = ci;
                                my_min_v[h] = tk_v[h][0];
                                my_min_i[h] = tk_i[h][0];
                                my_min_slot[h] = 0;
                                #pragma unroll
                                for (int s = 1; s < 4; ++s) {
                                    if (topk_worse_with_lane(
                                            tk_v[h][s], tk_i[h][s], s,
                                            my_min_v[h], my_min_i[h], my_min_slot[h])) {
                                        my_min_v[h] = tk_v[h][s];
                                        my_min_i[h] = tk_i[h][s];
                                        my_min_slot[h] = s;
                                    }
                                }
                            }
                            if (__any_sync(0xFFFFFFFFu, do_ins)) {
                                recompute_quad_min(h);
                            }
                        }
                    }
                }
            }
        }
    }

    // Reuse sA SMEM (8,704 B >= 16 * 64 * 8 B) to merge 4 warps' 16 candidates per token.
    __syncthreads();
    float* s_all_v = reinterpret_cast<float*>(&sA[0][0][0]);
    int32_t* s_all_i = reinterpret_cast<int32_t*>(s_all_v + MaxM * 64);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int32_t tok_r = gid + (h << 3);
        if (tok_r < M) {
            const int32_t base = tok_r * 64 + warp * 16 + (tg << 2);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_all_v[base + j] = tk_v[h][j];
                s_all_i[base + j] = tk_i[h][j];
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int32_t t = warp + step * 4;
        if (t >= M) break;
        float v0 = s_all_v[t * 64 + lane];
        int32_t i0 = s_all_i[t * 64 + lane];
        float v1 = s_all_v[t * 64 + lane + 32];
        int32_t i1 = s_all_i[t * 64 + lane + 32];
        const int64_t out_base =
            (static_cast<int64_t>(t) * num_blocks + static_cast<int32_t>(blockIdx.x)) * kLmHeadTopK;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const bool pick0 = topk_better(v0, i0, v1, i1);
            float bv = pick0 ? v0 : v1;
            int32_t bi = pick0 ? i0 : i1;
            int32_t bsrc = (lane << 1) | (pick0 ? 0 : 1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                const int32_t osrc = __shfl_xor_sync(0xFFFFFFFFu, bsrc, off);
                if (topk_better(ov, oi, bv, bi) || (ov == bv && oi == bi && osrc < bsrc)) {
                    bv = ov;
                    bi = oi;
                    bsrc = osrc;
                }
            }
            if (lane == 0) {
                block_vals[out_base + k] = (bi < V) ? bv : -INFINITY;
                block_idxs[out_base + k] = (bi < V) ? bi : V;
            }
            if ((bsrc >> 1) == lane) {
                if ((bsrc & 1) == 0) {
                    v0 = -INFINITY;
                    i0 = V + 1;
                } else {
                    v1 = -INFINITY;
                    i1 = V + 1;
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Shared Stage 2: merge [M, num_blocks, 16] sorted descending block candidates into
// exact sorted descending [M, 16] (out_ids, out_vals).
__global__ void __launch_bounds__(256) dflash2_lm_head_topk16_reduce_kernel(
    const float* __restrict__ block_vals,    // [M, num_blocks, 16]
    const int32_t* __restrict__ block_idxs,  // [M, num_blocks, 16]
    int32_t* __restrict__ out_ids,           // [M, 16]
    float* __restrict__ out_vals,            // [M, 16]
    int32_t M,
    int32_t num_blocks,
    int32_t V
) {
    qwen::qwen_pdl_wait();
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    float cur_v = -INFINITY;
    int32_t cur_i = V;
    const int64_t row_base = static_cast<int64_t>(row) * num_blocks * kLmHeadTopK;

    for (int32_t blk = warp; blk < num_blocks; blk += 8) {
        if (lane >= 16) {
            const int32_t rev_k = 31 - lane; // 15..0 -> ascending for bitonic merge
            const int64_t off = row_base + static_cast<int64_t>(blk) * kLmHeadTopK + rev_k;
            cur_v = block_vals[off];
            cur_i = block_idxs[off];
        }
        bitonic_merge32_desc(cur_v, cur_i, lane);
    }

    __shared__ float s_wval[8][16];
    __shared__ int32_t s_widx[8][16];
    if (lane < 16) {
        s_wval[warp][lane] = cur_v;
        s_widx[warp][lane] = cur_i;
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (lane >= 16) {
                const int32_t rev_k = 31 - lane;
                cur_v = s_wval[w][rev_k];
                cur_i = s_widx[w][rev_k];
            }
            bitonic_merge32_desc(cur_v, cur_i, lane);
        }
        if (lane < 16) {
            const int64_t out_off = static_cast<int64_t>(row) * kLmHeadTopK + lane;
            const bool valid = (cur_i >= 0 && cur_i < V);
            out_ids[out_off] = valid ? cur_i : -1;
            out_vals[out_off] = valid ? cur_v : -INFINITY;
        }
    }
    qwen::qwen_pdl_trigger();
}

// Helper: insert candidate (val, nr) into warp-local lane-distributed top-16 (lanes 0..15).
// All 32 lanes must call uniformly with identical (val, nr).
__device__ __forceinline__ void warp_topk16_insert(
    float val,
    int32_t nr,
    int32_t lane,
    float& tk_v,
    int32_t& tk_i,
    float& min_v,
    int32_t& min_i,
    int32_t& min_lane
) {
    if (isnan(val)) val = -INFINITY;
    if (topk_better(val, nr, min_v, min_i)) {
        if (lane == min_lane) {
            tk_v = val;
            tk_i = nr;
        }
        float wv = (lane < 16) ? tk_v : INFINITY;
        int32_t wi = (lane < 16) ? tk_i : -1;
        int32_t wl = lane;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            const int32_t ol = __shfl_xor_sync(0xFFFFFFFFu, wl, off);
            if (topk_worse_with_lane(ov, oi, ol, wv, wi, wl)) {
                wv = ov;
                wi = oi;
                wl = ol;
            }
        }
        min_v = __shfl_sync(0xFFFFFFFFu, wv, 0);
        min_i = __shfl_sync(0xFFFFFFFFu, wi, 0);
        min_lane = __shfl_sync(0xFFFFFFFFu, wl, 0);
    }
}

// Helper: reduce 4 warps' lane-distributed top-16s (64 candidates total) to sorted descending
// block top-16 written to block_vals / block_idxs. Uses only 512 bytes of SMEM.
template <int MaxM>
__device__ __forceinline__ void cta_emit_sorted_topk16(
    const float (&tk_v)[MaxM],
    const int32_t (&tk_i)[MaxM],
    float* __restrict__ s_cand_v,    // [64]
    int32_t* __restrict__ s_cand_i,  // [64]
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int32_t M,
    int32_t V,
    int32_t num_blocks,
    int32_t warp,
    int32_t lane
) {
    for (int32_t t = 0; t < M; ++t) {
        if (lane < 16) {
            s_cand_v[warp * 16 + lane] = tk_v[t];
            s_cand_i[warp * 16 + lane] = tk_i[t];
        }
        __syncthreads();
        if (warp == 0) {
            float v0 = s_cand_v[lane];
            int32_t i0 = s_cand_i[lane];
            float v1 = s_cand_v[lane + 32];
            int32_t i1 = s_cand_i[lane + 32];
            const int64_t out_base =
                (static_cast<int64_t>(t) * num_blocks + static_cast<int32_t>(blockIdx.x)) * kLmHeadTopK;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const bool pick0 = topk_better(v0, i0, v1, i1);
                float bv = pick0 ? v0 : v1;
                int32_t bi = pick0 ? i0 : i1;
                int32_t bsrc = (lane << 1) | (pick0 ? 0 : 1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    const int32_t osrc = __shfl_xor_sync(0xFFFFFFFFu, bsrc, off);
                    if (topk_better(ov, oi, bv, bi) || (ov == bv && oi == bi && osrc < bsrc)) {
                        bv = ov;
                        bi = oi;
                        bsrc = osrc;
                    }
                }
                if (lane == 0) {
                    block_vals[out_base + k] = (bi < V) ? bv : -INFINITY;
                    block_idxs[out_base + k] = (bi < V) ? bi : V;
                }
                if ((bsrc >> 1) == lane) {
                    if ((bsrc & 1) == 0) {
                        v0 = -INFINITY;
                        i0 = V + 1;
                    } else {
                        v1 = -INFINITY;
                        i1 = V + 1;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Stage 1 NVFP4 lm_head top-16 kernel:
// Persistent pad72 FP16 (x/32) SMEM for M <= 8, K <= 2048 (36.5 KiB <= 48 KiB),
// 16B uint4 weight loads (ld_nvfp4_uint4_pol), paired e4m3x2_to_f32x2 scales,
// SM120a hardware cvt.rn.f16x2.e2m1x2 + dual __hfma2 (nvfp4_dot16_hfma2_regs).
template <int MaxM, int RowsPerWarp, int FullK = 0>
__global__ void __launch_bounds__(128) dflash2_lm_head_nvfp4_topk16_stage1_kernel(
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
    constexpr int32_t kStageElems = kPersistentX ? FullK : 1024;
    constexpr int32_t kSmemRowStride = qwen_moe_nvfp4::nvfp4_pad72_elems(kStageElems);
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) +
        64 * (sizeof(float) + sizeof(int32_t)) <= 49152,
        "dflash2_lm_head_nvfp4_topk16_stage1_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t s_x_raw[MaxM * kSmemRowStride];
    __shared__ float s_cand_v[64];
    __shared__ int32_t s_cand_i[64];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t k_half = K >> 1;
    const int32_t k_blocks = K >> 4;
    const int32_t tile_rows = 4 * RowsPerWarp;
    const uint64_t pol = qwen::moe_ptx::l2_evict_first_policy();
    const bool vec16 = ((K & 31) == 0) &&
                       ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u);

    if constexpr (kPersistentX) {
        for (int32_t t = 0; t < M; ++t) {
            qwen::dense_nvfp4::stage_x_nvfp4_pad72<128>(
                x_bf16, s_x_raw + t * kSmemRowStride, t, 0, K, K, tid);
        }
        __syncthreads();
    }

    float tk_v[MaxM];
    int32_t tk_i[MaxM];
    float min_v[MaxM];
    int32_t min_i[MaxM];
    int32_t min_lane[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) {
        tk_v[t] = -INFINITY;
        tk_i[t] = V;
        min_v[t] = -INFINITY;
        min_i[t] = V;
        min_lane[t] = 0;
    }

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
                                sf[r] = (w_rows[r] != nullptr)
                                    ? qwen_moe_nvfp4::e4m3x2_to_f32x2(raw_bs[r])
                                    : make_float2(0.0f, 0.0f);
                            }
                            const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(kb2 << 5);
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
                    qwen::dense_nvfp4::stage_x_nvfp4_pad72<128>(
                        x_bf16, s_x_raw + t * kSmemRowStride, t, k_base, k_rem, K, tid);
                }
                __syncthreads();
                if (n_base < V) {
                    if (vec16) {
                        const int32_t k_rem_blocks_32 = k_rem >> 5;
                        const int32_t kb2_base = k_base >> 5;
                        for (int32_t kb2_loc = lane; kb2_loc < k_rem_blocks_32; kb2_loc += 32) {
                            const int32_t kb2 = kb2_base + kb2_loc;
                            const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(kb2_loc << 5);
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
            const float scale = __ldg(row_gs + nr);
            #pragma unroll
            for (int t = 0; t < MaxM; ++t) {
                if (t >= M) break;
                const float sum = warp_allreduce_sum(acc[t][r]);
                warp_topk16_insert(
                    sum * scale, nr, lane,
                    tk_v[t], tk_i[t], min_v[t], min_i[t], min_lane[t]);
            }
        }
    }

    cta_emit_sorted_topk16<MaxM>(
        tk_v, tk_i, s_cand_v, s_cand_i, block_vals, block_idxs, M, V, num_blocks, warp, lane);
    qwen::qwen_pdl_trigger();
}

// Helper: stage BF16 activation row into pad72 SMEM (raw BF16, zero bank conflicts on uint4 LDS.128).
template <int32_t kThreads>
__device__ __forceinline__ void stage_x_bf16_pad72(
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
            *reinterpret_cast<uint4*>(s_x_row + qwen_moe_nvfp4::nvfp4_pad72_idx(v << 3)) = __ldg(src4 + v);
        }
    } else {
        for (int32_t j = tid; j < k_rem; j += kThreads) {
            s_x_row[qwen_moe_nvfp4::nvfp4_pad72_idx(j)] = __ldg(x_row + j);
        }
    }
}

// Stage 1 FP8 (E4M3 rowwise, or block-128 when Block128) lm_head top-16 fallback kernel.
// scales is [V] rowwise by default; with Block128 it is the F32
// [ceil(V/128), ceil(K/128)] table indexed [n/128, k/128], applied per
// 16-wide vec partial (scalar path: per element) instead of once per row.
template <int MaxM, int RowsPerWarp, bool Block128 = false>
__global__ void __launch_bounds__(128) dflash2_lm_head_fp8_topk16_stage1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ scales,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t num_blocks
) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kChunk = (MaxM <= 8) ? 2048 : 1024;
    constexpr int32_t kSmemRowStride = qwen_moe_nvfp4::nvfp4_pad72_elems(kChunk);
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) +
        64 * (sizeof(float) + sizeof(int32_t)) <= 49152,
        "dflash2_lm_head_fp8_topk16_stage1_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t s_x_raw[MaxM * kSmemRowStride];
    __shared__ float s_cand_v[64];
    __shared__ int32_t s_cand_i[64];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t tile_rows = 4 * RowsPerWarp;
    const bool persistent = (K <= kChunk);
    const bool vec16 = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_fp8) & 15u) == 0u);
    const int32_t scale_k_stride = (K + 127) >> 7; // block128 scale row stride; unused (1.0f) rowwise

    if (persistent) {
        for (int32_t t = 0; t < M; ++t) {
            stage_x_bf16_pad72<128>(x_bf16, s_x_raw + t * kSmemRowStride, t, 0, K, K, tid);
        }
        __syncthreads();
    }

    float tk_v[MaxM];
    int32_t tk_i[MaxM];
    float min_v[MaxM];
    int32_t min_i[MaxM];
    int32_t min_lane[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) {
        tk_v[t] = -INFINITY;
        tk_i[t] = V;
        min_v[t] = -INFINITY;
        min_i[t] = V;
        min_lane[t] = 0;
    }

    const int32_t total_tiles = (V + tile_rows - 1) / tile_rows;
    for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += num_blocks) {
        const int32_t n_base = tile * tile_rows + warp * RowsPerWarp;
        float acc[MaxM][RowsPerWarp];
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            #pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) acc[t][r] = 0.0f;
        }

        for (int32_t k_base = 0; k_base < K; k_base += kChunk) {
            const int32_t k_rem = min(kChunk, K - k_base);
            if (!persistent) {
                for (int32_t t = 0; t < M; ++t) {
                    stage_x_bf16_pad72<128>(x_bf16, s_x_raw + t * kSmemRowStride, t, k_base, k_rem, K, tid);
                }
                __syncthreads();
            }
            if (n_base < V) {
                if (vec16) {
                    for (int32_t k_loc = lane * 16; k_loc < k_rem; k_loc += 512) {
                        const int32_t k_abs = k_base + k_loc;
                        const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_loc);
                        uint4 wraw[RowsPerWarp];
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            const int32_t nr = n_base + r;
                            wraw[r] = (nr < V)
                                ? qwen::ld_global_evict_first_uint4(w_fp8 + static_cast<int64_t>(nr) * K + k_abs)
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            if (n_base + r >= V) break;
                            float wf0[4], wf1[4], wf2[4], wf3[4];
                            qwen::dense_fp8::fp8x4_to_f32x4(wraw[r].x, wf0);
                            qwen::dense_fp8::fp8x4_to_f32x4(wraw[r].y, wf1);
                            qwen::dense_fp8::fp8x4_to_f32x4(wraw[r].z, wf2);
                            qwen::dense_fp8::fp8x4_to_f32x4(wraw[r].w, wf3);
                            // The 16-wide chunk at k_abs lies within one 128 block:
                            // k_abs is 16-aligned and 128 is a multiple of 16.
                            const float block_scale = qwen::dense_fp8::fp8_block_scale_or_one<Block128>(
                                scales, n_base + r, k_abs, scale_k_stride);
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                const uint16_t* sx = s_x_raw + t * kSmemRowStride + s_off;
                                const uint4 xlo = *reinterpret_cast<const uint4*>(sx);
                                const uint4 xhi = *reinterpret_cast<const uint4*>(sx + 8);
                                float2 p2 = qwen::f32x2_mul(make_float2(wf0[0], wf0[1]), bf16x2_u32_to_f32x2(xlo.x));
                                p2 = qwen::f32x2_fma(make_float2(wf0[2], wf0[3]), bf16x2_u32_to_f32x2(xlo.y), p2);
                                p2 = qwen::f32x2_fma(make_float2(wf1[0], wf1[1]), bf16x2_u32_to_f32x2(xlo.z), p2);
                                p2 = qwen::f32x2_fma(make_float2(wf1[2], wf1[3]), bf16x2_u32_to_f32x2(xlo.w), p2);
                                p2 = qwen::f32x2_fma(make_float2(wf2[0], wf2[1]), bf16x2_u32_to_f32x2(xhi.x), p2);
                                p2 = qwen::f32x2_fma(make_float2(wf2[2], wf2[3]), bf16x2_u32_to_f32x2(xhi.y), p2);
                                p2 = qwen::f32x2_fma(make_float2(wf3[0], wf3[1]), bf16x2_u32_to_f32x2(xhi.z), p2);
                                p2 = qwen::f32x2_fma(make_float2(wf3[2], wf3[3]), bf16x2_u32_to_f32x2(xhi.w), p2);
                                if constexpr (Block128) {
                                    acc[t][r] = qwen::f32_fma_rn(p2.x + p2.y, block_scale, acc[t][r]);
                                } else {
                                    acc[t][r] += p2.x + p2.y;
                                }
                            }
                        }
                    }
                } else {
                    for (int32_t k_loc = lane; k_loc < k_rem; k_loc += 32) {
                        const int32_t k_abs = k_base + k_loc;
                        const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_loc);
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            const int32_t nr = n_base + r;
                            if (nr >= V) break;
                            float wf = qwen::dense_fp8::fp8_e4m3_to_f32_fast(
                                __ldg(w_fp8 + static_cast<int64_t>(nr) * K + k_abs));
                            if constexpr (Block128) {
                                wf *= qwen::dense_fp8::fp8_block_scale_or_one<Block128>(
                                    scales, nr, k_abs, scale_k_stride);
                            }
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                acc[t][r] = qwen::f32_fma_rn(
                                    wf, qwen::bf16_to_f32(s_x_raw[t * kSmemRowStride + s_off]), acc[t][r]);
                            }
                        }
                    }
                }
            }
            if (!persistent) {
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int32_t nr = n_base + r;
            if (nr >= V) break;
            float scale = 1.0f;
            if constexpr (!Block128) {
                scale = __ldg(scales + nr);
            }
            #pragma unroll
            for (int t = 0; t < MaxM; ++t) {
                if (t >= M) break;
                const float sum = warp_allreduce_sum(acc[t][r]);
                warp_topk16_insert(
                    sum * scale, nr, lane,
                    tk_v[t], tk_i[t], min_v[t], min_i[t], min_lane[t]);
            }
        }
    }

    cta_emit_sorted_topk16<MaxM>(
        tk_v, tk_i, s_cand_v, s_cand_i, block_vals, block_idxs, M, V, num_blocks, warp, lane);
    qwen::qwen_pdl_trigger();
}

// Stage 1 BF16 lm_head top-16 fallback kernel.
template <int MaxM, int RowsPerWarp>
__global__ void __launch_bounds__(128) dflash2_lm_head_bf16_topk16_stage1_kernel(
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
    constexpr int32_t kChunk = (MaxM <= 8) ? 2048 : 1024;
    constexpr int32_t kSmemRowStride = qwen_moe_nvfp4::nvfp4_pad72_elems(kChunk);
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) +
        64 * (sizeof(float) + sizeof(int32_t)) <= 49152,
        "dflash2_lm_head_bf16_topk16_stage1_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t s_x_raw[MaxM * kSmemRowStride];
    __shared__ float s_cand_v[64];
    __shared__ int32_t s_cand_i[64];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t tile_rows = 4 * RowsPerWarp;
    const bool persistent = (K <= kChunk);
    const bool vec8 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0u);

    if (persistent) {
        for (int32_t t = 0; t < M; ++t) {
            stage_x_bf16_pad72<128>(x_bf16, s_x_raw + t * kSmemRowStride, t, 0, K, K, tid);
        }
        __syncthreads();
    }

    float tk_v[MaxM];
    int32_t tk_i[MaxM];
    float min_v[MaxM];
    int32_t min_i[MaxM];
    int32_t min_lane[MaxM];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) {
        tk_v[t] = -INFINITY;
        tk_i[t] = V;
        min_v[t] = -INFINITY;
        min_i[t] = V;
        min_lane[t] = 0;
    }

    const int32_t total_tiles = (V + tile_rows - 1) / tile_rows;
    for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += num_blocks) {
        const int32_t n_base = tile * tile_rows + warp * RowsPerWarp;
        float acc[MaxM][RowsPerWarp];
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            #pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) acc[t][r] = 0.0f;
        }

        for (int32_t k_base = 0; k_base < K; k_base += kChunk) {
            const int32_t k_rem = min(kChunk, K - k_base);
            if (!persistent) {
                for (int32_t t = 0; t < M; ++t) {
                    stage_x_bf16_pad72<128>(x_bf16, s_x_raw + t * kSmemRowStride, t, k_base, k_rem, K, tid);
                }
                __syncthreads();
            }
            if (n_base < V) {
                if (vec8) {
                    for (int32_t k_loc = lane * 8; k_loc < k_rem; k_loc += 256) {
                        const int32_t k_abs = k_base + k_loc;
                        const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_loc);
                        uint4 wraw[RowsPerWarp];
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            const int32_t nr = n_base + r;
                            wraw[r] = (nr < V)
                                ? qwen::ld_global_evict_first_uint4(w_bf16 + static_cast<int64_t>(nr) * K + k_abs)
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
                        #pragma unroll
                        for (int t = 0; t < MaxM; ++t) {
                            if (t >= M) break;
                            const uint4 xraw = *reinterpret_cast<const uint4*>(s_x_raw + t * kSmemRowStride + s_off);
                            const float2 x0 = bf16x2_u32_to_f32x2(xraw.x);
                            const float2 x1 = bf16x2_u32_to_f32x2(xraw.y);
                            const float2 x2 = bf16x2_u32_to_f32x2(xraw.z);
                            const float2 x3 = bf16x2_u32_to_f32x2(xraw.w);
                            #pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                if (n_base + r >= V) break;
                                float2 p = qwen::f32x2_mul(bf16x2_u32_to_f32x2(wraw[r].x), x0);
                                p = qwen::f32x2_fma(bf16x2_u32_to_f32x2(wraw[r].y), x1, p);
                                p = qwen::f32x2_fma(bf16x2_u32_to_f32x2(wraw[r].z), x2, p);
                                p = qwen::f32x2_fma(bf16x2_u32_to_f32x2(wraw[r].w), x3, p);
                                acc[t][r] += p.x + p.y;
                            }
                        }
                    }
                } else {
                    for (int32_t k_loc = lane; k_loc < k_rem; k_loc += 32) {
                        const int32_t k_abs = k_base + k_loc;
                        const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_loc);
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            const int32_t nr = n_base + r;
                            if (nr >= V) break;
                            const float wf = qwen::bf16_to_f32(__ldg(w_bf16 + static_cast<int64_t>(nr) * K + k_abs));
                            #pragma unroll
                            for (int t = 0; t < MaxM; ++t) {
                                if (t >= M) break;
                                acc[t][r] = qwen::f32_fma_rn(
                                    wf, qwen::bf16_to_f32(s_x_raw[t * kSmemRowStride + s_off]), acc[t][r]);
                            }
                        }
                    }
                }
            }
            if (!persistent) {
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
                const float sum = warp_allreduce_sum(acc[t][r]);
                warp_topk16_insert(
                    sum, nr, lane,
                    tk_v[t], tk_i[t], min_v[t], min_i[t], min_lane[t]);
            }
        }
    }

    cta_emit_sorted_topk16<MaxM>(
        tk_v, tk_i, s_cand_v, s_cand_i, block_vals, block_idxs, M, V, num_blocks, warp, lane);
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 7. Vendor-Free BF16 GEMM (M <= 16 Warp Decode + M > 16 TC mma_m16n8k16)
// ---------------------------------------------------------------------------

template <int MaxM, int RowsPerWarp>
__global__ void __launch_bounds__(128) dflash2_gemm_bf16_decode_kernel(
    const uint16_t* __restrict__ x,     // [M, K]
    const uint16_t* __restrict__ w,     // [N, K]
    const uint16_t* __restrict__ bias,  // optional [N]
    uint16_t* __restrict__ out,         // [M, N]
    int32_t M,
    int32_t N,
    int32_t K
) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kChunk = (MaxM <= 8) ? 2048 : 1024;
    constexpr int32_t kSmemRowStride = qwen_moe_nvfp4::nvfp4_pad72_elems(kChunk);
    static_assert(
        static_cast<size_t>(MaxM) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) <= 49152,
        "dflash2_gemm_bf16_decode_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t s_x[MaxM][kSmemRowStride];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n_base = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * RowsPerWarp;

    const uint16_t* w_rows[RowsPerWarp];
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int32_t nr = n_base + r;
        w_rows[r] = (nr < N) ? (w + static_cast<int64_t>(nr) * K) : nullptr;
    }

    const bool vec8 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);

    float acc[MaxM][RowsPerWarp];
    #pragma unroll
    for (int t = 0; t < MaxM; ++t) {
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) acc[t][r] = 0.0f;
    }

    for (int32_t k_base = 0; k_base < K; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, K - k_base);
        for (int32_t t = 0; t < M; ++t) {
            stage_x_bf16_pad72<128>(x, s_x[t], t, k_base, k_rem, K, tid);
        }
        __syncthreads();

        if (n_base < N) {
            if (vec8) {
                for (int32_t k_loc = lane * 8; k_loc < k_rem; k_loc += 256) {
                    const int32_t k_abs = k_base + k_loc;
                    const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_loc);
                    uint4 wraw[RowsPerWarp];
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        wraw[r] = (w_rows[r] != nullptr)
                            ? qwen::ld_global_evict_first_uint4(w_rows[r] + k_abs)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                    #pragma unroll
                    for (int t = 0; t < MaxM; ++t) {
                        if (t >= M) break;
                        const uint4 xraw = *reinterpret_cast<const uint4*>(&s_x[t][s_off]);
                        const float2 x0 = bf16x2_u32_to_f32x2(xraw.x);
                        const float2 x1 = bf16x2_u32_to_f32x2(xraw.y);
                        const float2 x2 = bf16x2_u32_to_f32x2(xraw.z);
                        const float2 x3 = bf16x2_u32_to_f32x2(xraw.w);
                        #pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            if (w_rows[r] == nullptr) continue;
                            float2 p = qwen::f32x2_mul(bf16x2_u32_to_f32x2(wraw[r].x), x0);
                            p = qwen::f32x2_fma(bf16x2_u32_to_f32x2(wraw[r].y), x1, p);
                            p = qwen::f32x2_fma(bf16x2_u32_to_f32x2(wraw[r].z), x2, p);
                            p = qwen::f32x2_fma(bf16x2_u32_to_f32x2(wraw[r].w), x3, p);
                            acc[t][r] += p.x + p.y;
                        }
                    }
                }
            } else {
                for (int32_t k_loc = lane; k_loc < k_rem; k_loc += 32) {
                    const int32_t k_abs = k_base + k_loc;
                    const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_loc);
                    #pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        if (w_rows[r] == nullptr) continue;
                        const float wf = qwen::bf16_to_f32(__ldg(w_rows[r] + k_abs));
                        #pragma unroll
                        for (int t = 0; t < MaxM; ++t) {
                            if (t >= M) break;
                            acc[t][r] = qwen::f32_fma_rn(wf, qwen::bf16_to_f32(s_x[t][s_off]), acc[t][r]);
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
        const float bval = (lane == 0 && bias != nullptr) ? qwen::bf16_to_f32(__ldg(bias + nr)) : 0.0f;
        #pragma unroll
        for (int t = 0; t < MaxM; ++t) {
            if (t >= M) break;
            const float sum = qwen::warp_sum(acc[t][r]);
            if (lane == 0) {
                out[static_cast<int64_t>(t) * N + nr] = qwen::f32_to_bf16(sum + bval);
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Fused BF16 conv_proj GEMM + DFlashGroupedConv prepare (side 0) for taps=2, group_size=16, block_size<=8.
// Grid: (num_groups, batch), Block: 128 (4 warps: warp 0..3 -> (side=0,tap=0),(0,1),(1,0),(1,1) for group g).
// Eliminates separate grouped_conv_prepare launches and reuses staged x SMEM across GEMM + prepare epilogue.
__global__ void __launch_bounds__(128) dflash2_conv_proj_prepare_bf16_kernel(
    const uint16_t* __restrict__ x,            // [batch * block_size, hidden]
    const uint16_t* __restrict__ proj_w_bf16,  // [4 * num_groups, hidden]
    const uint16_t* __restrict__ base_kernel,  // [2, 2, hidden]
    uint16_t* __restrict__ out_proj,           // [batch * block_size, 4 * num_groups]
    uint16_t* __restrict__ out_conv,           // [batch * block_size, hidden]
    int32_t hidden,
    int32_t block_size,
    int32_t num_groups
) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kMaxBlock = 8;
    constexpr int32_t kChunk = 2048;
    constexpr int32_t kSmemRowStride = qwen_moe_nvfp4::nvfp4_pad72_elems(kChunk);
    static_assert(
        static_cast<size_t>(kMaxBlock) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) +
        2 * kMaxBlock * sizeof(float) <= 49152,
        "dflash2_conv_proj_prepare_bf16_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t s_x[kMaxBlock][kSmemRowStride];
    __shared__ float s_delta[2][kMaxBlock];

    const int32_t g = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t nr = warp * num_groups + g;

    const uint16_t* x_blk = x + static_cast<int64_t>(b) * block_size * hidden;
    const uint16_t* w_row = proj_w_bf16 + static_cast<int64_t>(nr) * hidden;
    uint16_t* proj_blk = out_proj + static_cast<int64_t>(b) * block_size * (4 * num_groups);
    uint16_t* conv_blk = out_conv + static_cast<int64_t>(b) * block_size * hidden;

    const bool vec8 = ((hidden & 7) == 0) && ((reinterpret_cast<uintptr_t>(proj_w_bf16) & 15u) == 0u);

    float acc[kMaxBlock];
    #pragma unroll
    for (int t = 0; t < kMaxBlock; ++t) acc[t] = 0.0f;

    for (int32_t k_base = 0; k_base < hidden; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, hidden - k_base);
        for (int32_t t = 0; t < block_size; ++t) {
            stage_x_bf16_pad72<128>(x_blk, s_x[t], t, k_base, k_rem, hidden, tid);
        }
        __syncthreads();

        if (vec8) {
            for (int32_t k_loc = lane * 8; k_loc < k_rem; k_loc += 256) {
                const int32_t k_abs = k_base + k_loc;
                const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_loc);
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(w_row + k_abs));
                const float2 w0 = bf16x2_u32_to_f32x2(wraw.x);
                const float2 w1 = bf16x2_u32_to_f32x2(wraw.y);
                const float2 w2 = bf16x2_u32_to_f32x2(wraw.z);
                const float2 w3 = bf16x2_u32_to_f32x2(wraw.w);
                #pragma unroll
                for (int t = 0; t < kMaxBlock; ++t) {
                    if (t >= block_size) break;
                    const uint4 xraw = *reinterpret_cast<const uint4*>(&s_x[t][s_off]);
                    float2 p = qwen::f32x2_mul(w0, bf16x2_u32_to_f32x2(xraw.x));
                    p = qwen::f32x2_fma(w1, bf16x2_u32_to_f32x2(xraw.y), p);
                    p = qwen::f32x2_fma(w2, bf16x2_u32_to_f32x2(xraw.z), p);
                    p = qwen::f32x2_fma(w3, bf16x2_u32_to_f32x2(xraw.w), p);
                    acc[t] += p.x + p.y;
                }
            }
        } else {
            for (int32_t k_loc = lane; k_loc < k_rem; k_loc += 32) {
                const int32_t k_abs = k_base + k_loc;
                const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(k_loc);
                const float wf = qwen::bf16_to_f32(__ldg(w_row + k_abs));
                #pragma unroll
                for (int t = 0; t < kMaxBlock; ++t) {
                    if (t >= block_size) break;
                    acc[t] = qwen::f32_fma_rn(wf, qwen::bf16_to_f32(s_x[t][s_off]), acc[t]);
                }
            }
        }
        if (k_base + kChunk < hidden) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int t = 0; t < kMaxBlock; ++t) {
        if (t >= block_size) break;
        const float sum = qwen::warp_sum(acc[t]);
        if (lane == 0) {
            const uint16_t d_bf16 = qwen::f32_to_bf16(sum);
            proj_blk[static_cast<int64_t>(t) * (4 * num_groups) + nr] = d_bf16;
            if (warp < 2) {
                s_delta[warp][t] = qwen::bf16_to_f32(d_bf16);
            }
        }
    }
    __syncthreads();

    const int32_t t_loc = tid >> 4; // 0..7
    const int32_t ch = tid & 15;    // 0..15
    const int32_t c = (g << 4) + ch;
    if (t_loc < block_size && c < hidden) {
        const float b0 = qwen::bf16_to_f32(__ldg(base_kernel + c));
        const float d0 = s_delta[0][t_loc];
        const uint16_t x0_u16 = (hidden <= kChunk)
            ? s_x[t_loc][qwen_moe_nvfp4::nvfp4_pad72_idx(c)]
            : __ldg(x_blk + static_cast<int64_t>(t_loc) * hidden + c);
        float out_acc = qwen::f32_fma_rn(b0 + d0, qwen::bf16_to_f32(x0_u16), 0.0f);
        if (t_loc >= 1) {
            const float b1 = qwen::bf16_to_f32(__ldg(base_kernel + hidden + c));
            const float d1 = s_delta[1][t_loc];
            const uint16_t x1_u16 = (hidden <= kChunk)
                ? s_x[t_loc - 1][qwen_moe_nvfp4::nvfp4_pad72_idx(c)]
                : __ldg(x_blk + static_cast<int64_t>(t_loc - 1) * hidden + c);
            out_acc = qwen::f32_fma_rn(b1 + d1, qwen::bf16_to_f32(x1_u16), out_acc);
        }
        conv_blk[static_cast<int64_t>(t_loc) * hidden + c] = qwen::f32_to_bf16(out_acc);
    }
    qwen::qwen_pdl_trigger();
}

// Fused NVFP4 conv_proj GEMM + DFlashGroupedConv prepare (side 0) for taps=2, group_size=16,
// block_size<=8, hidden % 32 == 0, 16B-aligned w_fp4, 2B-aligned w_bs.
// Grid: (num_groups, batch), Block: 128 (4 warps: 1 output row per warp).
__global__ void __launch_bounds__(128) dflash2_conv_proj_prepare_nvfp4_kernel(
    const uint16_t* __restrict__ x,           // [batch * block_size, hidden]
    const uint8_t* __restrict__ proj_w_fp4,   // [4 * num_groups, hidden / 2]
    const uint8_t* __restrict__ proj_w_bs,    // [4 * num_groups, hidden / 16]
    const float* __restrict__ proj_w_gs,      // [4 * num_groups]
    const uint16_t* __restrict__ base_kernel, // [2, 2, hidden]
    uint16_t* __restrict__ out_proj,          // [batch * block_size, 4 * num_groups]
    uint16_t* __restrict__ out_conv,          // [batch * block_size, hidden]
    int32_t hidden,
    int32_t block_size,
    int32_t num_groups
) {
    qwen::qwen_pdl_wait();
    constexpr int32_t kMaxBlock = 8;
    constexpr int32_t kChunk = 2048;
    constexpr int32_t kSmemRowStride = qwen_moe_nvfp4::nvfp4_pad72_elems(kChunk);
    static_assert(
        static_cast<size_t>(kMaxBlock) * static_cast<size_t>(kSmemRowStride) * sizeof(uint16_t) +
        2 * kMaxBlock * sizeof(float) <= 49152,
        "dflash2_conv_proj_prepare_nvfp4_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t s_x[kMaxBlock][kSmemRowStride];
    __shared__ float s_delta[2][kMaxBlock];

    const int32_t g = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t nr = warp * num_groups + g;
    const int32_t k_half = hidden >> 1;
    const int32_t k_blocks = hidden >> 4;

    const uint16_t* x_blk = x + static_cast<int64_t>(b) * block_size * hidden;
    const uint8_t* w_row = proj_w_fp4 + static_cast<int64_t>(nr) * k_half;
    const uint8_t* bs_row = proj_w_bs + static_cast<int64_t>(nr) * k_blocks;
    uint16_t* proj_blk = out_proj + static_cast<int64_t>(b) * block_size * (4 * num_groups);
    uint16_t* conv_blk = out_conv + static_cast<int64_t>(b) * block_size * hidden;

    float acc[kMaxBlock];
    #pragma unroll
    for (int t = 0; t < kMaxBlock; ++t) acc[t] = 0.0f;

    for (int32_t k_base = 0; k_base < hidden; k_base += kChunk) {
        const int32_t k_rem = min(kChunk, hidden - k_base);
        const int32_t k_rem_blocks_32 = k_rem >> 5;
        const int32_t kb2_base = k_base >> 5;

        uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
        uint16_t bs_cur = 0u;
        if (lane < k_rem_blocks_32) {
            const int32_t kb2_0 = kb2_base + lane;
            w_cur = __ldg(reinterpret_cast<const uint4*>(w_row + (kb2_0 << 4)));
            bs_cur = __ldg(reinterpret_cast<const uint16_t*>(bs_row + (kb2_0 << 1)));
        }
        for (int32_t t = 0; t < block_size; ++t) {
            qwen::dense_nvfp4::stage_x_nvfp4_pad72<128>(x_blk, s_x[t], t, k_base, k_rem, hidden, tid);
        }
        __syncthreads();

        if (lane < k_rem_blocks_32) {
            for (int32_t kb2_loc = lane; kb2_loc < k_rem_blocks_32; kb2_loc += 32) {
                const int32_t kb2_loc_nxt = kb2_loc + 32;
                const bool has_nxt = (kb2_loc_nxt < k_rem_blocks_32);
                uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint16_t bs_nxt = 0u;
                if (has_nxt) {
                    const int32_t kb2_nxt = kb2_base + kb2_loc_nxt;
                    w_nxt = __ldg(reinterpret_cast<const uint4*>(w_row + (kb2_nxt << 4)));
                    bs_nxt = __ldg(reinterpret_cast<const uint16_t*>(bs_row + (kb2_nxt << 1)));
                }
                const float2 s2 = qwen_moe_nvfp4::e4m3x2_to_f32x2(bs_cur);
                const float sf0 = s2.x * 32.0f;
                const float sf1 = s2.y * 32.0f;
                const int32_t s_off = qwen_moe_nvfp4::nvfp4_pad72_idx(kb2_loc << 5);

                uint32_t hw[8];
                qwen::dense_nvfp4::nvfp4_unpack16_to_h2(w_cur.x, w_cur.y, hw);
                #pragma unroll
                for (int t = 0; t < kMaxBlock; ++t) {
                    if (t >= block_size) break;
                    uint32_t x_h2[8];
                    qwen_moe_nvfp4::load_x16_h2_smem(&s_x[t][s_off], x_h2);
                    qwen::dense_nvfp4::nvfp4_dot16_unpacked_hfma2(hw, sf0, x_h2, acc[t]);
                }

                qwen::dense_nvfp4::nvfp4_unpack16_to_h2(w_cur.z, w_cur.w, hw);
                #pragma unroll
                for (int t = 0; t < kMaxBlock; ++t) {
                    if (t >= block_size) break;
                    uint32_t x_h2[8];
                    qwen_moe_nvfp4::load_x16_h2_smem(&s_x[t][s_off + 16], x_h2);
                    qwen::dense_nvfp4::nvfp4_dot16_unpacked_hfma2(hw, sf1, x_h2, acc[t]);
                }

                if (has_nxt) {
                    w_cur = w_nxt;
                    bs_cur = bs_nxt;
                }
            }
        }
        if (k_base + kChunk < hidden) {
            __syncthreads();
        }
    }

    const float gs = __ldg(proj_w_gs + nr);
    #pragma unroll
    for (int t = 0; t < kMaxBlock; ++t) {
        if (t >= block_size) break;
        const float sum = qwen::warp_sum(acc[t]) * gs;
        if (lane == 0) {
            const uint16_t d_bf16 = qwen::f32_to_bf16(sum);
            proj_blk[static_cast<int64_t>(t) * (4 * num_groups) + nr] = d_bf16;
            if (warp < 2) {
                s_delta[warp][t] = qwen::bf16_to_f32(d_bf16);
            }
        }
    }
    __syncthreads();

    const int32_t t_loc = tid >> 4; // 0..7
    const int32_t ch = tid & 15;    // 0..15
    const int32_t c = (g << 4) + ch;
    if (t_loc < block_size && c < hidden) {
        const float b0 = qwen::bf16_to_f32(__ldg(base_kernel + c));
        const float d0 = s_delta[0][t_loc];
        const float x0 = qwen::bf16_to_f32(__ldg(x_blk + static_cast<int64_t>(t_loc) * hidden + c));
        float out_acc = qwen::f32_fma_rn(b0 + d0, x0, 0.0f);
        if (t_loc >= 1) {
            const float b1 = qwen::bf16_to_f32(__ldg(base_kernel + hidden + c));
            const float d1 = s_delta[1][t_loc];
            const float x1 = qwen::bf16_to_f32(__ldg(x_blk + static_cast<int64_t>(t_loc - 1) * hidden + c));
            out_acc = qwen::f32_fma_rn(b1 + d1, x1, out_acc);
        }
        conv_blk[static_cast<int64_t>(t_loc) * hidden + c] = qwen::f32_to_bf16(out_acc);
    }
    qwen::qwen_pdl_trigger();
}

__device__ __forceinline__ void dflash2_ldmatrix_x2(const void* smem_ptr, uint32_t (&reg)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(reg[0]), "=r"(reg[1])
        : "r"(addr));
#else
    (void)smem_ptr;
    reg[0] = reg[1] = 0u;
#endif
}

// Small-M Tensor-Core BF16 GEMM (4 <= M <= 16):
// Single M-tile BM=16 (rows M..15 zero-padded in SMEM), BK=64, 3-stage cp.async pipeline,
// stride 72 (144B/row -> 16B aligned, 0 bank conflicts on ldmatrix.m8n8.x4/.x2),
// mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
//   BN=32: 4 warps along N (1 m16n8/warp, 4 MMAs/stage, 0 epilogue SMEM reduce)
//   BN=16: 2 warps along N x 2 warps along K (2 MMAs/stage, 1 KiB epilogue reduce)
//   BN=8 : 1 warp  along N x 4 warps along K (1 MMA/stage, 1.5 KiB epilogue reduce)
template <int32_t BN, int32_t BK = 64, int32_t Stages = 3, bool kSplitK = false>
__global__ void __launch_bounds__(128) dflash2_gemm_bf16_m8_tc_kernel(
    const uint16_t* __restrict__ x,      // [M, K]
    const uint16_t* __restrict__ w,      // [N, K]
    const uint16_t* __restrict__ bias,   // optional [N] (unused when kSplitK)
    void* __restrict__ out_void,         // uint16_t* [M, N] when !kSplitK; float* [SplitK, M, N] when kSplitK
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k = 1
) {
    qwen::qwen_pdl_wait();
    constexpr int32_t BM = 16;
    static_assert(BN == 8 || BN == 16 || BN == 32, "dflash2_gemm_bf16_m8_tc_kernel BN must be 8, 16, or 32");
    static_assert(BK == 64, "dflash2_gemm_bf16_m8_tc_kernel BK must be 64");
    static_assert(Stages == 2 || Stages == 3, "dflash2_gemm_bf16_m8_tc_kernel Stages must be 2 or 3");

    constexpr int32_t kStride = BK + 8; // 72 BF16 = 144B -> 16B aligned & 0 bank conflicts
    constexpr int32_t kWarpN = BN / 8;
    constexpr int32_t kWarpK = 4 / kWarpN;
    constexpr int32_t kKPerWarp = BK / kWarpK;
    constexpr int32_t kRedElems = (kWarpK > 1) ? ((kWarpK - 1) * kWarpN * 128) : 1;

    static_assert(
        static_cast<size_t>(Stages) * static_cast<size_t>(BM + BN) * static_cast<size_t>(kStride) * sizeof(uint16_t) +
        static_cast<size_t>(kRedElems) * sizeof(float) <= 49152,
        "dflash2_gemm_bf16_m8_tc_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t sA[Stages][BM * kStride];
    __shared__ __align__(16) uint16_t sB[Stages][BN * kStride];
    __shared__ float s_red[kRedElems];

    const int32_t n_base = static_cast<int32_t>(blockIdx.x) * BN;
    if (n_base >= N) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_n = warp & (kWarpN - 1);
    const int32_t warp_k = warp / kWarpN;
    const int32_t n_warp = warp_n * 8;
    const int32_t k_warp_base = warp_k * kKPerWarp;

    const bool a_vec16 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool b_vec16 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);

    const int32_t ar = tid >> 3;        // 0..15 (16 rows * 8 chunks of 8 BF16s = 128 chunks)
    const int32_t ac8 = (tid & 7) << 3; // 0, 8, ..., 56
    constexpr int32_t kBChunks = BN * (BK / 8);

    auto load_stage = [&](int32_t stage, int32_t k_off) {
        const bool k_full = (k_off + BK <= K);
        uint16_t* dst_a = &sA[stage][ar * kStride + ac8];
        if (a_vec16) {
            const bool pred = (ar < M) && (k_full || (k_off + ac8 < K));
            sm120_attn::cp_async_16(dst_a, x + static_cast<int64_t>(ar) * K + k_off + ac8, pred);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int32_t gk = k_off + ac8 + j;
                dst_a[j] = (ar < M && gk < K) ? __ldg(x + static_cast<int64_t>(ar) * K + gk) : 0u;
            }
        }

        #pragma unroll
        for (int32_t chunk = tid; chunk < kBChunks; chunk += 128) {
            const int32_t br = chunk >> 3;
            const int32_t bc8 = (chunk & 7) << 3;
            const int32_t gn = n_base + br;
            uint16_t* dst_b = &sB[stage][br * kStride + bc8];
            if (b_vec16) {
                const bool pred = (gn < N) && (k_full || (k_off + bc8 < K));
                sm120_attn::cp_async_16(dst_b, w + static_cast<int64_t>(gn) * K + k_off + bc8, pred);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t gk = k_off + bc8 + j;
                    dst_b[j] = (gn < N && gk < K) ? __ldg(w + static_cast<int64_t>(gn) * K + gk) : 0u;
                }
            }
        }
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int32_t mat_id = lane >> 3;         // 0..3
    const int32_t row_in_mat = lane & 7;      // 0..7
    const int32_t mat_mn = (mat_id & 1) << 3; // 0 for mat 0,2; 8 for mat 1,3
    const int32_t mat_k = (mat_id >> 1) << 3; // 0 for mat 0,1; 8 for mat 2,3
    const int32_t b_mat_k = (mat_id & 1) << 3; // 0 for lanes 0..7 (mat 0); 8 for lanes 8..15 (mat 1)

    auto compute_stage = [&](int32_t stage) {
        #pragma unroll
        for (int32_t k_off_sub = 0; k_off_sub < kKPerWarp; k_off_sub += 16) {
            const int32_t k_sub = k_warp_base + k_off_sub;
            uint32_t a_frag[4];
            sm120_attn::ldmatrix_x4(
                &sA[stage][(mat_mn + row_in_mat) * kStride + k_sub + mat_k],
                a_frag);
            uint32_t b_frag[2];
            dflash2_ldmatrix_x2(
                &sB[stage][(n_warp + row_in_mat) * kStride + k_sub + b_mat_k],
                b_frag);
            sm120_attn::mma_m16n8k16(a_frag, b_frag, acc, static_cast<__nv_bfloat16*>(nullptr));
        }
    };

    const int32_t total_k_stages = (K + BK - 1) / BK;
    const int32_t split_idx = kSplitK ? static_cast<int32_t>(blockIdx.y) : 0;
    const int32_t stages_per_split = kSplitK ? ((total_k_stages + split_k - 1) / split_k) : total_k_stages;
    const int32_t ks_begin = kSplitK ? (split_idx * stages_per_split) : 0;
    const int32_t ks_end = kSplitK ? min(total_k_stages, ks_begin + stages_per_split) : total_k_stages;
    const int32_t num_k_stages = max(0, ks_end - ks_begin);

    const int32_t preload = min(Stages - 1, num_k_stages);
    for (int32_t ks = 0; ks < preload; ++ks) {
        load_stage(ks, (ks_begin + ks) * BK);
        sm120_attn::cp_async_commit();
    }

    int32_t cur = 0;
    int32_t nxt = Stages - 1;
    for (int32_t ks = 0; ks < num_k_stages; ++ks) {
        const int32_t next_ks = ks + (Stages - 1);
        if (next_ks < num_k_stages) {
            load_stage(nxt, (ks_begin + next_ks) * BK);
            sm120_attn::cp_async_commit();
            sm120_attn::cp_async_wait<Stages - 1>();
        } else if (ks + 1 < num_k_stages) {
            sm120_attn::cp_async_wait<1>();
        } else {
            sm120_attn::cp_async_wait<0>();
        }
        __syncthreads();
        compute_stage(cur);
        if (ks + 1 < num_k_stages) {
            __syncthreads();
        }
        if (++cur == Stages) cur = 0;
        if (++nxt == Stages) nxt = 0;
    }

    if constexpr (kWarpK > 1) {
        if (warp_k > 0) {
            const int32_t base = ((warp_k - 1) * kWarpN + warp_n) * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_red[base + i] = acc[i];
            }
        }
        __syncthreads();
        if (warp_k != 0) {
            qwen::qwen_pdl_trigger();
            return;
        }
        #pragma unroll
        for (int wk = 1; wk < kWarpK; ++wk) {
            const int32_t base = ((wk - 1) * kWarpN + warp_n) * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] += s_red[base + i];
            }
        }
    }

    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const int32_t c0 = n_base + n_warp + tg * 2;
    const int32_t c1 = c0 + 1;
    if (c0 < N) {
        const int32_t r0 = gid;
        const int32_t r1 = gid + 8;
        if constexpr (kSplitK) {
            float* partials = static_cast<float*>(out_void);
            const int64_t split_off = static_cast<int64_t>(split_idx) * M * N;
            if (r0 < M) {
                const int64_t base = split_off + static_cast<int64_t>(r0) * N + c0;
                partials[base] = acc[0];
                if (c1 < N) partials[base + 1] = acc[1];
            }
            if (r1 < M) {
                const int64_t base = split_off + static_cast<int64_t>(r1) * N + c0;
                partials[base] = acc[2];
                if (c1 < N) partials[base + 1] = acc[3];
            }
        } else {
            uint16_t* out = static_cast<uint16_t*>(out_void);
            const float b0 = (bias != nullptr) ? qwen::bf16_to_f32(__ldg(bias + c0)) : 0.0f;
            const float b1 = (bias != nullptr && c1 < N) ? qwen::bf16_to_f32(__ldg(bias + c1)) : 0.0f;
            const bool even_n = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u);
            const bool vec2 = even_n && (c1 < N);

            if (r0 < M) {
                const int64_t ro = static_cast<int64_t>(r0) * N;
                const float v0 = acc[0] + b0;
                if (vec2) {
                    const float v1 = acc[1] + b1;
                    const __nv_bfloat162 p2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + ro + c0) = *reinterpret_cast<const uint32_t*>(&p2);
                } else {
                    out[ro + c0] = qwen::f32_to_bf16(v0);
                    if (c1 < N) out[ro + c1] = qwen::f32_to_bf16(acc[1] + b1);
                }
            }
            if (r1 < M) {
                const int64_t ro = static_cast<int64_t>(r1) * N;
                const float v0 = acc[2] + b0;
                if (vec2) {
                    const float v1 = acc[3] + b1;
                    const __nv_bfloat162 p2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + ro + c0) = *reinterpret_cast<const uint32_t*>(&p2);
                } else {
                    out[ro + c0] = qwen::f32_to_bf16(v0);
                    if (c1 < N) out[ro + c1] = qwen::f32_to_bf16(acc[3] + b1);
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Split-K FP32 partials [SplitK, M, N] -> bias-added BF16 [M, N] reduction.
template <int32_t SplitK>
__global__ void __launch_bounds__(256) dflash2_gemm_bf16_splitk_reduce_kernel(
    const float* __restrict__ partials,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out,
    int32_t M,
    int32_t N
) {
    qwen::qwen_pdl_wait();
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (row < M && col < N) {
        const int64_t plane = static_cast<int64_t>(M) * N;
        const int64_t idx = static_cast<int64_t>(row) * N + col;
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < SplitK; ++s) {
            sum += partials[static_cast<int64_t>(s) * plane + idx];
        }
        if (bias != nullptr) {
            sum += qwen::bf16_to_f32(__ldg(bias + col));
        }
        out[idx] = qwen::f32_to_bf16(sum);
    }
    qwen::qwen_pdl_trigger();
}

// Prefill Tensor-Core BF16 GEMM (M > 16):
// 64x64x32 tile, 4 warps (2x2 warp grid: 32x32 per warp), 2-stage double-buffered cp.async,
// stride 40 (80B/row -> 0 bank conflicts on ldmatrix.m8n8.x4), mma.sync.aligned.m16n8k16.
__global__ void __launch_bounds__(128) dflash2_gemm_bf16_tc_64x64x32_kernel(
    const uint16_t* __restrict__ x,     // [M, K]
    const uint16_t* __restrict__ w,     // [N, K]
    const uint16_t* __restrict__ bias,  // optional [N]
    uint16_t* __restrict__ out,         // [M, N]
    int32_t M,
    int32_t N,
    int32_t K
) {
    qwen::qwen_pdl_wait();
    constexpr int32_t BM = 64;
    constexpr int32_t BN = 64;
    constexpr int32_t BK = 32;
    constexpr int32_t kStride = 40; // 32 + 8 BF16s = 80 bytes -> 8 distinct bank-quads across 8 rows

    static_assert(
        2 * BM * kStride * sizeof(uint16_t) + 2 * BN * kStride * sizeof(uint16_t) <= 49152,
        "dflash2_gemm_bf16_tc_64x64x32_kernel SMEM exceeds 48 KiB");

    __shared__ __align__(16) uint16_t sA[2][BM * kStride];
    __shared__ __align__(16) uint16_t sB[2][BN * kStride];

    const int32_t m_tiles = (M + BM - 1) / BM;
    const int32_t n_tiles = (N + BN - 1) / BN;
    const int32_t tile_idx = static_cast<int32_t>(blockIdx.x);
    if (tile_idx >= m_tiles * n_tiles) {
        qwen::qwen_pdl_trigger();
        return;
    }

    // Swizzle CTA tiles in groups of 8 along M for better L2 weight reuse.
    constexpr int32_t kSwizzleM = 8;
    const int32_t mg = tile_idx / (kSwizzleM * n_tiles);
    const int32_t rem = tile_idx - mg * (kSwizzleM * n_tiles);
    const int32_t m_group_len = min(kSwizzleM, m_tiles - mg * kSwizzleM);
    const int32_t n_tile = rem / m_group_len;
    const int32_t m_tile = mg * kSwizzleM + (rem - n_tile * m_group_len);
    const int32_t m_base = m_tile * BM;
    const int32_t n_base = n_tile * BN;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = warp >> 1; // 0..1
    const int32_t warp_n = warp & 1;  // 0..1
    const int32_t m_warp = warp_m * 32;
    const int32_t n_warp = warp_n * 32;

    const bool a_vec16 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool b_vec16 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);

    auto load_stage = [&](int stage, int32_t k_off) {
        const bool k_full = (k_off + BK <= K);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int32_t chunk = tid + it * 128; // 0..255 (64 rows * 4 chunks of 8 BF16s)
            const int32_t r = chunk >> 2;
            const int32_t c8 = (chunk & 3) << 3;
            uint16_t* dst_a = &sA[stage][r * kStride + c8];
            uint16_t* dst_b = &sB[stage][r * kStride + c8];

            const int32_t gm = m_base + r;
            if (a_vec16 && (k_full || k_off + c8 + 8 <= K)) {
                sm120_attn::cp_async_16(dst_a, x + static_cast<int64_t>(gm) * K + k_off + c8, gm < M);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t gk = k_off + c8 + j;
                    dst_a[j] = (gm < M && gk < K) ? __ldg(x + static_cast<int64_t>(gm) * K + gk) : 0u;
                }
            }

            const int32_t gn = n_base + r;
            if (b_vec16 && (k_full || k_off + c8 + 8 <= K)) {
                sm120_attn::cp_async_16(dst_b, w + static_cast<int64_t>(gn) * K + k_off + c8, gn < N);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t gk = k_off + c8 + j;
                    dst_b[j] = (gn < N && gk < K) ? __ldg(w + static_cast<int64_t>(gn) * K + gk) : 0u;
                }
            }
        }
    };

    float acc[2][4][4] = {};
    const int32_t mat_id = lane >> 3;      // 0..3
    const int32_t row_in_mat = lane & 7;   // 0..7
    const int32_t mat_mn = (mat_id & 1) << 3;
    const int32_t mat_k = (mat_id >> 1) << 3;

    auto compute_stage = [&](int stage) {
        #pragma unroll
        for (int k_sub = 0; k_sub < BK; k_sub += 16) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int ma = 0; ma < 2; ++ma) {
                const int32_t m_atom = m_warp + ma * 16;
                sm120_attn::ldmatrix_x4(
                    &sA[stage][(m_atom + mat_mn + row_in_mat) * kStride + k_sub + mat_k],
                    a_frag[ma]);
            }
            #pragma unroll
            for (int na = 0; na < 4; na += 2) {
                const int32_t n_atom = n_warp + na * 8;
                uint32_t b_quad[4];
                sm120_attn::ldmatrix_x4(
                    &sB[stage][(n_atom + mat_mn + row_in_mat) * kStride + k_sub + mat_k],
                    b_quad);
                const uint32_t b0[2] = {b_quad[0], b_quad[2]};
                const uint32_t b1[2] = {b_quad[1], b_quad[3]};
                #pragma unroll
                for (int ma = 0; ma < 2; ++ma) {
                    sm120_attn::mma_m16n8k16(a_frag[ma], b0, acc[ma][na], static_cast<__nv_bfloat16*>(nullptr));
                    sm120_attn::mma_m16n8k16(a_frag[ma], b1, acc[ma][na + 1], static_cast<__nv_bfloat16*>(nullptr));
                }
            }
        }
    };

    const int32_t num_k_stages = (K + BK - 1) / BK;
    if (num_k_stages > 0) {
        load_stage(0, 0);
        sm120_attn::cp_async_commit();
    }
    for (int32_t ks = 0; ks < num_k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        if (ks + 1 < num_k_stages) {
            load_stage(nxt, (ks + 1) * BK);
            sm120_attn::cp_async_commit();
            sm120_attn::cp_async_wait<1>();
        } else {
            sm120_attn::cp_async_wait<0>();
        }
        __syncthreads();
        compute_stage(cur);
        if (ks + 1 < num_k_stages) {
            __syncthreads();
        }
    }

    const int32_t gid = lane >> 2;
    const int32_t tg = lane & 3;
    const bool even_n = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u);

    #pragma unroll
    for (int na = 0; na < 4; ++na) {
        const int32_t c0 = n_base + n_warp + na * 8 + tg * 2;
        const int32_t c1 = c0 + 1;
        if (c0 >= N) continue;
        const float b0 = (bias != nullptr) ? qwen::bf16_to_f32(__ldg(bias + c0)) : 0.0f;
        const float b1 = (bias != nullptr && c1 < N) ? qwen::bf16_to_f32(__ldg(bias + c1)) : 0.0f;
        const bool vec2 = even_n && (c1 < N);

        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            const int32_t r0 = m_base + m_warp + ma * 16 + gid;
            const int32_t r1 = r0 + 8;
            if (r0 < M) {
                const int64_t ro = static_cast<int64_t>(r0) * N;
                const float v0 = acc[ma][na][0] + b0;
                if (vec2) {
                    const float v1 = acc[ma][na][1] + b1;
                    const __nv_bfloat162 p2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + ro + c0) = *reinterpret_cast<const uint32_t*>(&p2);
                } else {
                    out[ro + c0] = qwen::f32_to_bf16(v0);
                    if (c1 < N) out[ro + c1] = qwen::f32_to_bf16(acc[ma][na][1] + b1);
                }
            }
            if (r1 < M) {
                const int64_t ro = static_cast<int64_t>(r1) * N;
                const float v0 = acc[ma][na][2] + b0;
                if (vec2) {
                    const float v1 = acc[ma][na][3] + b1;
                    const __nv_bfloat162 p2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + ro + c0) = *reinterpret_cast<const uint32_t*>(&p2);
                } else {
                    out[ro + c0] = qwen::f32_to_bf16(v0);
                    if (c1 < N) out[ro + c1] = qwen::f32_to_bf16(acc[ma][na][3] + b1);
                }
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 7. Phase 5B-1 Verify / Aux-Capture / Commit / Gather Kernels
// ---------------------------------------------------------------------------

struct ZeroedScratchPool {
    struct Entry {
        int dev = -1;
        void* ptr = nullptr;
        size_t bytes = 0;
    };
    std::mutex mu;
    std::array<Entry, 16> entries{};
    size_t count = 0;
    // Retain superseded buffers so pointers baked into earlier CUDA graphs never dangle.
    std::array<void*, 64> retired{};
    size_t retired_count = 0;

    cudaError_t acquire(size_t needed, void** out_ptr, cudaStream_t stream) {
        int dev = 0;
        cudaError_t err = cudaGetDevice(&dev);
        if (err != cudaSuccess) return err;
        std::lock_guard<std::mutex> lock(mu);
        for (size_t i = 0; i < count; ++i) {
            if (entries[i].dev == dev) {
                if (entries[i].bytes >= needed) {
                    *out_ptr = entries[i].ptr;
                    return cudaSuccess;
                }
                void* next_ptr = nullptr;
                const size_t alloc_bytes = std::max(needed, entries[i].bytes * 2);
                err = cudaMalloc(&next_ptr, alloc_bytes);
                if (err != cudaSuccess) return err;
                err = cudaMemsetAsync(next_ptr, 0, alloc_bytes, stream);
                if (err != cudaSuccess) {
                    cudaFree(next_ptr);
                    return err;
                }
                if (entries[i].ptr != nullptr && retired_count < retired.size()) {
                    retired[retired_count++] = entries[i].ptr;
                }
                entries[i].ptr = next_ptr;
                entries[i].bytes = alloc_bytes;
                *out_ptr = next_ptr;
                return cudaSuccess;
            }
        }
        void* ptr = nullptr;
        const size_t alloc_bytes = std::max(needed, static_cast<size_t>(256u * 1024u));
        err = cudaMalloc(&ptr, alloc_bytes);
        if (err != cudaSuccess) return err;
        err = cudaMemsetAsync(ptr, 0, alloc_bytes, stream);
        if (err != cudaSuccess) {
            cudaFree(ptr);
            return err;
        }
        if (count < entries.size()) {
            entries[count++] = Entry{dev, ptr, alloc_bytes};
        }
        *out_ptr = ptr;
        return cudaSuccess;
    }
};

ScratchPool& gdn_verify_otmp_pool() {
    // Pre-size to 8 MiB so B=1..64, block_size=1..8, v_heads=32 never resizes inside graph capture.
    static ScratchPool pool(static_cast<size_t>(8u << 20));
    return pool;
}

ScratchPool& gdn_verify_ss_pool() {
    static ScratchPool pool;
    return pool;
}

ZeroedScratchPool& gdn_verify_done_pool() {
    static ZeroedScratchPool pool;
    return pool;
}

__device__ __forceinline__ float dflash2_ldcg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

template <bool StateIsBf16>
__device__ __forceinline__ float dflash2_gdn_load_state1(const void* head_base, int64_t elem_off) {
    if constexpr (StateIsBf16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        uint16_t raw;
        asm volatile("ld.global.L1::evict_last.L2::256B.u16 %0, [%1];"
                     : "=h"(raw)
                     : "l"(static_cast<const uint16_t*>(head_base) + elem_off));
        return qwen::bf16_to_f32(raw);
#else
        return qwen::bf16_to_f32(static_cast<const uint16_t*>(head_base)[elem_off]);
#endif
    } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        float raw;
        asm volatile("ld.global.L1::evict_last.L2::256B.f32 %0, [%1];"
                     : "=f"(raw)
                     : "l"(static_cast<const float*>(head_base) + elem_off));
        return raw;
#else
        return static_cast<const float*>(head_base)[elem_off];
#endif
    }
}

template <bool StateIsBf16>
__device__ __forceinline__ void dflash2_gdn_store_state1(void* head_base, int64_t elem_off, float v) {
    if constexpr (StateIsBf16) {
        static_cast<uint16_t*>(head_base)[elem_off] = qwen::f32_to_bf16(v);
    } else {
        static_cast<float*>(head_base)[elem_off] = v;
    }
}

// Streaming write-no-allocate stores for GDN verify checkpoints: checkpoints are
// read on-demand only on rollback (commit_indexed_state) and must not evict hot
// MoE/dense weights from the 128 MB L2. `.cs` hint keeps lines evict-first.
__device__ __forceinline__ void dflash2_st_global_cs_u16(uint16_t* ptr, uint16_t v) {
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(ptr), "h"(v) : "memory");
}

__device__ __forceinline__ void dflash2_st_global_cs_f32(float* ptr, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
}

template <bool StateIsBf16>
__device__ __forceinline__ void dflash2_gdn_store_ckpt_cs(void* head_base, int64_t elem_off, float v) {
    if constexpr (StateIsBf16) {
        dflash2_st_global_cs_u16(static_cast<uint16_t*>(head_base) + elem_off, qwen::f32_to_bf16(v));
    } else {
        dflash2_st_global_cs_f32(static_cast<float*>(head_base) + elem_off, v);
    }
}

// 7.1 Copy aux hidden slot (vec8 uint4 + scalar fallback)
__global__ __launch_bounds__(256) void dflash2_copy_aux_slot_vec8_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int64_t total_vec,
    int64_t hidden_v8,
    int64_t num_slots,
    int64_t slot_idx
) {
    qwen::qwen_pdl_wait();
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vec;
         idx += stride) {
        const int64_t t = idx / hidden_v8;
        const int64_t d = idx - t * hidden_v8;
        dst[(t * num_slots + slot_idx) * hidden_v8 + d] = src[idx];
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void dflash2_copy_aux_slot_scalar_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t total_elems,
    int64_t hidden,
    int64_t num_slots,
    int64_t slot_idx
) {
    qwen::qwen_pdl_wait();
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += stride) {
        const int64_t t = idx / hidden;
        const int64_t d = idx - t * hidden;
        dst[(t * num_slots + slot_idx) * hidden + d] = src[idx];
    }
    qwen::qwen_pdl_trigger();
}

// 7.2 Multi-token causal depthwise conv1d + SiLU verify with per-step checkpoints.
// Bit-exact match to qwen_gdn.cu:conv_decode_vec2_kernel for kernel_size == 4.
__global__ __launch_bounds__(64) void dflash2_conv1d_verify_k4_vec2_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ conv_state_pool,
    const int32_t* __restrict__ state_indices,
    uint16_t* __restrict__ output,
    float* __restrict__ state_checkpoints,
    int32_t batch,
    int32_t block_size,
    int32_t channels
) {
    qwen::qwen_pdl_wait();
    const int64_t c2 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    const int64_t batch_channels = static_cast<int64_t>(batch) * channels;
    if (c2 < batch_channels) {
        const int32_t seq = static_cast<int32_t>(c2 / channels);
        const int32_t ch = static_cast<int32_t>(c2 - static_cast<int64_t>(seq) * channels);
        const int32_t slot = state_indices ? state_indices[seq] : seq;

        float* h_ptr = conv_state_pool + static_cast<int64_t>(slot) * 3 * channels + ch;
        float2 h0 = *reinterpret_cast<const float2*>(h_ptr);
        float2 h1 = *reinterpret_cast<const float2*>(h_ptr + channels);
        float2 h2 = *reinterpret_cast<const float2*>(h_ptr + 2 * channels);

        const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(ch) * 4));
        const float w0_0 = qwen::bf16_to_f32(static_cast<uint16_t>(w01.x & 0xFFFFu));
        const float w0_1 = qwen::bf16_to_f32(static_cast<uint16_t>(w01.x >> 16));
        const float w0_2 = qwen::bf16_to_f32(static_cast<uint16_t>(w01.y & 0xFFFFu));
        const float w0_3 = qwen::bf16_to_f32(static_cast<uint16_t>(w01.y >> 16));
        const float w1_0 = qwen::bf16_to_f32(static_cast<uint16_t>(w01.z & 0xFFFFu));
        const float w1_1 = qwen::bf16_to_f32(static_cast<uint16_t>(w01.z >> 16));
        const float w1_2 = qwen::bf16_to_f32(static_cast<uint16_t>(w01.w & 0xFFFFu));
        const float w1_3 = qwen::bf16_to_f32(static_cast<uint16_t>(w01.w >> 16));

        const int64_t tok_base = static_cast<int64_t>(seq) * block_size;
        for (int32_t t = 0; t < block_size; ++t) {
            const int64_t tok = tok_base + t;
            const int64_t row_off = tok * channels + ch;
            const uint32_t x_raw = __ldg(reinterpret_cast<const uint32_t*>(x + row_off));
            const float x0 = qwen::bf16_to_f32(static_cast<uint16_t>(x_raw & 0xFFFFu));
            const float x1 = qwen::bf16_to_f32(static_cast<uint16_t>(x_raw >> 16));

            float sum0 = qwen::f32_fma_rn(h0.x, w0_0, 0.0f);
            sum0 = qwen::f32_fma_rn(h1.x, w0_1, sum0);
            sum0 = qwen::f32_fma_rn(h2.x, w0_2, sum0);
            sum0 = qwen::f32_fma_rn(x0, w0_3, sum0);
            const uint16_t y0 = qwen::f32_to_bf16(qwen::silu(sum0));

            float sum1 = qwen::f32_fma_rn(h0.y, w1_0, 0.0f);
            sum1 = qwen::f32_fma_rn(h1.y, w1_1, sum1);
            sum1 = qwen::f32_fma_rn(h2.y, w1_2, sum1);
            sum1 = qwen::f32_fma_rn(x1, w1_3, sum1);
            const uint16_t y1 = qwen::f32_to_bf16(qwen::silu(sum1));

            *reinterpret_cast<uint32_t*>(output + row_off) =
                static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);

            h0 = h1;
            h1 = h2;
            h2 = make_float2(x0, x1);

            if (state_checkpoints != nullptr && t + 1 < block_size) {
                float* ckpt = state_checkpoints + tok * 3 * channels + ch;
                *reinterpret_cast<float2*>(ckpt) = h0;
                *reinterpret_cast<float2*>(ckpt + channels) = h1;
                *reinterpret_cast<float2*>(ckpt + 2 * channels) = h2;
            }
        }

        *reinterpret_cast<float2*>(h_ptr) = h0;
        *reinterpret_cast<float2*>(h_ptr + channels) = h1;
        *reinterpret_cast<float2*>(h_ptr + 2 * channels) = h2;
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void dflash2_conv1d_verify_scalar_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ conv_state_pool,
    const int32_t* __restrict__ state_indices,
    uint16_t* __restrict__ output,
    float* __restrict__ state_checkpoints,
    int32_t batch,
    int32_t block_size,
    int32_t channels,
    int32_t kernel_size
) {
    qwen::qwen_pdl_wait();
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t batch_channels = static_cast<int64_t>(batch) * channels;
    if (c < batch_channels) {
        const int32_t seq = static_cast<int32_t>(c / channels);
        const int32_t ch = static_cast<int32_t>(c - static_cast<int64_t>(seq) * channels);
        const int32_t slot = state_indices ? state_indices[seq] : seq;
        const int32_t state_len = kernel_size - 1;

        float taps[15];
        float w_reg[16];
        float* h_ptr = conv_state_pool + static_cast<int64_t>(slot) * state_len * channels + ch;
        for (int32_t j = 0; j < state_len; ++j) {
            taps[j] = h_ptr[static_cast<int64_t>(j) * channels];
        }
        for (int32_t j = 0; j < kernel_size; ++j) {
            w_reg[j] = qwen::bf16_to_f32(__ldg(w + static_cast<int64_t>(ch) * kernel_size + j));
        }

        const int64_t tok_base = static_cast<int64_t>(seq) * block_size;
        for (int32_t t = 0; t < block_size; ++t) {
            const int64_t tok = tok_base + t;
            const int64_t row_off = tok * channels + ch;
            const float xv = qwen::bf16_to_f32(__ldg(x + row_off));
            float sum = 0.0f;
            for (int32_t j = 0; j < state_len; ++j) {
                sum = qwen::f32_fma_rn(taps[j], w_reg[j], sum);
            }
            sum = qwen::f32_fma_rn(xv, w_reg[state_len], sum);
            output[row_off] = qwen::f32_to_bf16(qwen::silu(sum));

            for (int32_t j = 0; j < state_len - 1; ++j) {
                taps[j] = taps[j + 1];
            }
            if (state_len > 0) {
                taps[state_len - 1] = xv;
            }
            if (state_checkpoints != nullptr && t + 1 < block_size) {
                float* ckpt = state_checkpoints + tok * state_len * channels + ch;
                for (int32_t j = 0; j < state_len; ++j) {
                    ckpt[static_cast<int64_t>(j) * channels] = taps[j];
                }
            }
        }
        for (int32_t j = 0; j < state_len; ++j) {
            h_ptr[static_cast<int64_t>(j) * channels] = taps[j];
        }
    }
    qwen::qwen_pdl_trigger();
}

// Fused 2-channel block sum using only 2 __syncthreads() (caller must sync
// before reusing s_a/s_b on a subsequent iteration).
__device__ __forceinline__ void dflash2_block_sum2(
    float a, float b, float* s_a, float* s_b, float& out_a, float& out_b
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    a = qwen::warp_sum(a);
    b = qwen::warp_sum(b);
    if (lane == 0) {
        s_a[warp] = a;
        s_b[warp] = b;
    }
    __syncthreads();
    if (warp == 0) {
        a = (lane < warps) ? s_a[lane] : 0.0f;
        b = (lane < warps) ? s_b[lane] : 0.0f;
        a = qwen::warp_sum(a);
        b = qwen::warp_sum(b);
        if (lane == 0) {
            s_a[0] = a;
            s_b[0] = b;
        }
    }
    __syncthreads();
    out_a = s_a[0];
    out_b = s_b[0];
}

// Lean GDN verify replay log. One record per (seq, t, v_head), indexed by
// bh_tok = (seq * block_size + t) * v_heads + head:
//   [0, 128)   normalized k   (exact FP32 s_k[r] used by the verify update)
//   [128, 256) delta          (exact FP32 s_delta[c] = (v - kv_mem) * beta)
//   [256]      decay          (exact FP32 exp(-exp(a_log) * softplus(a + dt_bias)))
//   [257, 260) padding        (record = 1040 B, 16 B aligned)
// The state update S_t[r][c] = fma(k[r], delta[c], S_{t-1}[r][c] * decay) is purely
// elementwise given (k, delta, decay), so replaying the accepted prefix from the untouched
// start state reproduces the full-checkpoint path bit-exactly (same IEEE ops, same order).
constexpr int32_t kDflash2LeanRecFloats = 260;
constexpr int32_t kDflash2LeanDeltaOff = 128;
constexpr int32_t kDflash2LeanDecayOff = 256;

// 7.3 Split-8 multi-token register-resident GDN recurrent verify for kd==128, vd==128.
// Bit-exact match to sequential qwen_gdn.cu:gdn_recurrent_decode_split8_kernel<StateIsBf16>.
// Lean=false: writes a full per-position state checkpoint (rollback) + final state to pool.
// Lean=true:  `state_checkpoints` is the FP32 replay log (see above); the state pool is
//             left untouched (start state) and dflash2_commit_lean_multi_kernel rebuilds it.
template <bool StateIsBf16, bool Lean>
__global__ __launch_bounds__(128) void dflash2_gdn_verify_split8_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ nw,
    void* __restrict__ state_pool,
    const int32_t* __restrict__ state_indices,
    uint16_t* __restrict__ output,
    void* __restrict__ state_checkpoints,
    float* __restrict__ o_tmp,
    float* __restrict__ ss_parts,
    int32_t* __restrict__ done_cnt,
    int32_t block_size,
    int32_t qk_heads,
    int32_t v_heads,
    float eps
) {
    qwen::qwen_pdl_wait();

    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int32_t split_idx = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t col = tid & 15;
    const int32_t k_grp = tid >> 4; // 0..7
    const int32_t k_start = k_grp * 16;
    const int32_t col_base = split_idx * 16;

    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int32_t bh_slot = slot * v_heads + head;
    const int32_t qh = head / (v_heads / qk_heads);

    __shared__ float s_scratch2[2][8];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[16];
    __shared__ float s_red[8][16];
    __shared__ float s_decay_beta[2];
    __shared__ int32_t s_is_last;

    const int64_t head_elem_off = static_cast<int64_t>(bh_slot) * 128 * 128;
    void* s_head = StateIsBf16
        ? static_cast<void*>(static_cast<uint16_t*>(state_pool) + head_elem_off)
        : static_cast<void*>(static_cast<float*>(state_pool) + head_elem_off);

    // Load the 16 state elements for this (k_grp, col) ONCE into registers.
    float s_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r = k_start + i;
        s_reg[i] = dflash2_gdn_load_state1<StateIsBf16>(
            s_head, static_cast<int64_t>(r) * 128 + col_base + col);
    }

    const float a_log_h = qwen::bf16_to_f32(__ldg(a_log + head));
    const float dt_bias_h = qwen::bf16_to_f32(__ldg(dt_bias + head));
    const float nw_tid = qwen::bf16_to_f32(__ldg(nw + tid));

    for (int32_t t = 0; t < block_size; ++t) {
        if (t > 0) {
            __syncthreads();
        }
        const int64_t tok = static_cast<int64_t>(seq) * block_size + t;
        const int64_t bh_tok = tok * v_heads + head;
        const int64_t qk_base = (tok * qk_heads + qh) * 128;
        const int64_t v_base = bh_tok * 128;

        const float qv = qwen::bf16_to_f32(__ldg(q + qk_base + tid));
        const float kv = qwen::bf16_to_f32(__ldg(k + qk_base + tid));
        float ssq = 0.0f;
        float ssk = 0.0f;
        dflash2_block_sum2(qv * qv, kv * kv, s_scratch2[0], s_scratch2[1], ssq, ssk);

        // Lean replay record for this (seq, t, head). Only dereferenced when Lean.
        float* lean_rec = Lean
            ? static_cast<float*>(state_checkpoints) + bh_tok * kDflash2LeanRecFloats
            : nullptr;
        if (tid == 0) {
            const float decay_t = expf(-expf(a_log_h) *
                qwen::softplus(qwen::bf16_to_f32(__ldg(a + bh_tok)) + dt_bias_h));
            s_decay_beta[0] = decay_t;
            s_decay_beta[1] = qwen::sigmoid(qwen::bf16_to_f32(__ldg(b + bh_tok)));
            if constexpr (Lean) {
                if (split_idx == 0) {
                    lean_rec[kDflash2LeanDecayOff] = decay_t;
                }
            }
        }
        const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * 0.08838834764831844f;
        const float k_norm = qwen::f32_rsqrt_rn(ssk + 1e-6f);
        s_q[tid] = qv * q_scale;
        const float k_n = kv * k_norm;
        s_k[tid] = k_n;
        if constexpr (Lean) {
            // All 8 split CTAs compute bit-identical s_k (same inputs, same reduction tree),
            // so split 0 alone records it.
            if (split_idx == 0) {
                lean_rec[tid] = k_n;
            }
        }
        __syncthreads();

        const float decay = s_decay_beta[0];
        const float beta = s_decay_beta[1];

        float kv_acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int r = k_start + i;
            kv_acc = qwen::f32_fma_rn(s_reg[i], s_k[r] * decay, kv_acc);
        }
        s_red[k_grp][col] = kv_acc;
        __syncthreads();

        if (k_grp == 0) {
            const float kv_mem =
                ((s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col])) +
                ((s_red[4][col] + s_red[5][col]) + (s_red[6][col] + s_red[7][col]));
            const float v_val = qwen::bf16_to_f32(__ldg(v + v_base + col_base + col));
            const float delta_c = (v_val - kv_mem) * beta;
            s_delta[col] = delta_c;
            if constexpr (Lean) {
                lean_rec[kDflash2LeanDeltaOff + col_base + col] = delta_c;
            }
        }
        __syncthreads();

        void* ckpt_head = nullptr;
        if constexpr (!Lean) {
            if (state_checkpoints != nullptr) {
                const int64_t ckpt_off = bh_tok * 128 * 128;
                ckpt_head = StateIsBf16
                    ? static_cast<void*>(static_cast<uint16_t*>(state_checkpoints) + ckpt_off)
                    : static_cast<void*>(static_cast<float*>(state_checkpoints) + ckpt_off);
            }
        }

        const float d_val = s_delta[col];
        float o_acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int r = k_start + i;
            const float updated = qwen::f32_fma_rn(s_k[r], d_val, s_reg[i] * decay);
            o_acc = qwen::f32_fma_rn(updated, s_q[r], o_acc);
            if constexpr (StateIsBf16) {
                const uint16_t u16 = qwen::f32_to_bf16(updated);
                s_reg[i] = qwen::bf16_to_f32(u16);
                if (ckpt_head != nullptr && t + 1 < block_size) {
                    dflash2_st_global_cs_u16(
                        static_cast<uint16_t*>(ckpt_head) + static_cast<int64_t>(r) * 128 + col_base + col, u16);
                }
            } else {
                s_reg[i] = updated;
                if (ckpt_head != nullptr && t + 1 < block_size) {
                    dflash2_st_global_cs_f32(
                        static_cast<float*>(ckpt_head) + static_cast<int64_t>(r) * 128 + col_base + col, updated);
                }
            }
        }
        s_red[k_grp][col] = o_acc;
        __syncthreads();

        if (tid < 32) {
            float ss_in = 0.0f;
            if (k_grp == 0) {
                const float out_col =
                    ((s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col])) +
                    ((s_red[4][col] + s_red[5][col]) + (s_red[6][col] + s_red[7][col]));
                o_tmp[bh_tok * 128 + col_base + col] = out_col;
                ss_in = out_col * out_col;
            }
            const float ss_part = qwen::warp_sum(ss_in);
            if (tid == 0) {
                ss_parts[bh_tok * 8 + split_idx] = ss_part;
            }
        }
    }

    // Write final post-step (t = block_size - 1) state back to state_pool.
    // Lean: the pool keeps the start state; the commit replays the accepted prefix.
    if constexpr (!Lean) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int r = k_start + i;
            dflash2_gdn_store_state1<StateIsBf16>(
                s_head, static_cast<int64_t>(r) * 128 + col_base + col, s_reg[i]);
        }
    }

    // Single cross-CTA fence + atomic arrival across all 8 splits for this (seq, head).
    const int64_t bh_seq = static_cast<int64_t>(seq) * v_heads + head;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int32_t old = atomicAdd(done_cnt + bh_seq, 1);
        s_is_last = (old == 7) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) {
            done_cnt[bh_seq] = 0;
        }
        for (int32_t t = 0; t < block_size; ++t) {
            if (t > 0) {
                __syncthreads();
            }
            const int64_t tok = static_cast<int64_t>(seq) * block_size + t;
            const int64_t bh_tok = tok * v_heads + head;
            const int64_t v_base = bh_tok * 128;

            const float out_val = dflash2_ldcg_f32(o_tmp + bh_tok * 128 + tid);
            float p_ss = 0.0f;
            if (tid < 8) {
                p_ss = dflash2_ldcg_f32(ss_parts + bh_tok * 8 + tid);
            }
            if (tid < 32) {
                const float sum_ss = qwen::warp_sum(p_ss);
                if (tid == 0) s_scratch2[0][0] = sum_ss;
            }
            __syncthreads();
            const float output_ss = s_scratch2[0][0];

            const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(output_ss, 128.0f) + eps);
            const uint16_t normed = qwen::f32_to_bf16(out_val * rstd);
            const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * nw_tid);
            const float val = qwen::bf16_to_f32(weighted) * qwen::sigmoid(qwen::bf16_to_f32(__ldg(z + v_base + tid)));
            output[v_base + tid] = qwen::f32_to_bf16(val);
        }
    }

    qwen::qwen_pdl_trigger();
}

// 7.3b Single-CTA 128-bit vectorized (`uint4`, 8 BF16s/thread) lean GDN recurrent verify for
// kd==128, vd==128, BF16 state pool, and batch * v_heads >= 256 (C >= 8 on Qwen4-35B-A3B).
// Eliminates 8x CTA launches, scalar 16-bit half-warp state loads, redundant q/k/a/b norms,
// global o_tmp/ss_parts traffic, and cross-CTA atomic barriers while keeping exact lean replay.
__global__ __launch_bounds__(512, 2) void dflash2_gdn_verify_split1_bf16_v8_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ nw,
    const uint16_t* __restrict__ state_pool,
    const int32_t* __restrict__ state_indices,
    uint16_t* __restrict__ output,
    float* __restrict__ replay_log,
    int32_t block_size,
    int32_t qk_heads,
    int32_t v_heads,
    float eps
) {
    qwen::qwen_pdl_wait();

    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t row_grp = tid >> 4;  // 0..31 (each owns 4 rows)
    const int32_t col_grp = tid & 15;  // 0..15 (each owns 8 contiguous cols = 16B uint4)
    const int32_t r_base = row_grp * 4;
    const int32_t c_base = col_grp * 8;

    // For tid < 128 column work: maps tid -> col so s_red[row_grp][tid] is bank-conflict-free
    // on both writes (col_grp + j * 16) and reads (tid = j * 16 + col_grp).
    const int32_t col_for_t = (tid & 15) * 8 + (tid >> 4);

    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int32_t bh_slot = slot * v_heads + head;
    const int32_t qh = head / (v_heads / qk_heads);

    __shared__ float s_scratch2[2][4];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[128];
    __shared__ float s_decay_beta[2];
    __shared__ float s_red[32][144]; // padded +16 so adjacent row_grp warps hit disjoint banks

    const uint16_t* s_head = state_pool + static_cast<int64_t>(bh_slot) * 128 * 128;

    // Coalesced 128-bit uint4 state load: 16 threads * 16 B = 256 B (2 full 128B lines per row).
    float s_reg[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            s_head + static_cast<int64_t>(r_base + i) * 128 + c_base);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            s_reg[i][p * 2] = qwen::bf16_to_f32(static_cast<uint16_t>(words[p] & 0xffffu));
            s_reg[i][p * 2 + 1] = qwen::bf16_to_f32(static_cast<uint16_t>(words[p] >> 16));
        }
    }

    const float a_log_h = qwen::bf16_to_f32(__ldg(a_log + head));
    const float dt_bias_h = qwen::bf16_to_f32(__ldg(dt_bias + head));
    const float nw_col = (tid < 128) ? qwen::bf16_to_f32(__ldg(nw + col_for_t)) : 0.0f;

    for (int32_t t = 0; t < block_size; ++t) {
        if (t > 0) {
            __syncthreads();
        }
        const int64_t tok = static_cast<int64_t>(seq) * block_size + t;
        const int64_t bh_tok = tok * v_heads + head;
        const int64_t qk_base = (tok * qk_heads + qh) * 128;
        const int64_t v_base = bh_tok * 128;
        float* lean_rec = replay_log + bh_tok * kDflash2LeanRecFloats;

        float qv = 0.0f;
        float kv = 0.0f;
        if (tid < 128) {
            qv = qwen::bf16_to_f32(__ldg(q + qk_base + tid));
            kv = qwen::bf16_to_f32(__ldg(k + qk_base + tid));
            const float w_ssq = qwen::warp_sum(qv * qv);
            const float w_ssk = qwen::warp_sum(kv * kv);
            if ((tid & 31) == 0) {
                const int32_t warp = tid >> 5;
                s_scratch2[0][warp] = w_ssq;
                s_scratch2[1][warp] = w_ssk;
            }
            if (tid == 0) {
                const float decay_t = expf(-expf(a_log_h) *
                    qwen::softplus(qwen::bf16_to_f32(__ldg(a + bh_tok)) + dt_bias_h));
                s_decay_beta[0] = decay_t;
                s_decay_beta[1] = qwen::sigmoid(qwen::bf16_to_f32(__ldg(b + bh_tok)));
                lean_rec[kDflash2LeanDecayOff] = decay_t;
            }
        }
        __syncthreads();

        if (tid < 128) {
            const float ssq = (s_scratch2[0][0] + s_scratch2[0][1]) + (s_scratch2[0][2] + s_scratch2[0][3]);
            const float ssk = (s_scratch2[1][0] + s_scratch2[1][1]) + (s_scratch2[1][2] + s_scratch2[1][3]);
            const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * 0.08838834764831844f;
            const float k_norm = qwen::f32_rsqrt_rn(ssk + 1e-6f);
            s_q[tid] = qv * q_scale;
            const float k_n = kv * k_norm;
            s_k[tid] = k_n;
            lean_rec[tid] = k_n;
        }
        __syncthreads();

        const float decay = s_decay_beta[0];
        const float beta = s_decay_beta[1];

        float kv_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float kd = s_k[r_base + i] * decay;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                kv_acc[j] = qwen::f32_fma_rn(s_reg[i][j], kd, kv_acc[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_red[row_grp][col_grp + j * 16] = kv_acc[j];
        }
        __syncthreads();

        if (tid < 128) {
            float g[8];
            #pragma unroll
            for (int k_grp = 0; k_grp < 8; ++k_grp) {
                const int rg = k_grp * 4;
                g[k_grp] = (s_red[rg][tid] + s_red[rg + 1][tid]) + (s_red[rg + 2][tid] + s_red[rg + 3][tid]);
            }
            const float kv_mem =
                ((g[0] + g[1]) + (g[2] + g[3])) +
                ((g[4] + g[5]) + (g[6] + g[7]));
            const float v_val = qwen::bf16_to_f32(__ldg(v + v_base + col_for_t));
            const float delta_c = (v_val - kv_mem) * beta;
            s_delta[col_for_t] = delta_c;
            lean_rec[kDflash2LeanDeltaOff + col_for_t] = delta_c;
        }
        __syncthreads();

        float d_val[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            d_val[j] = s_delta[c_base + j];
        }
        float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float kr = s_k[r_base + i];
            const float qr = s_q[r_base + i];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float updated = qwen::f32_fma_rn(kr, d_val[j], s_reg[i][j] * decay);
                o_acc[j] = qwen::f32_fma_rn(updated, qr, o_acc[j]);
                s_reg[i][j] = qwen::bf16_to_f32(qwen::f32_to_bf16(updated));
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_red[row_grp][col_grp + j * 16] = o_acc[j];
        }
        __syncthreads();

        float out_col = 0.0f;
        if (tid < 128) {
            float g[8];
            #pragma unroll
            for (int k_grp = 0; k_grp < 8; ++k_grp) {
                const int rg = k_grp * 4;
                g[k_grp] = (s_red[rg][tid] + s_red[rg + 1][tid]) + (s_red[rg + 2][tid] + s_red[rg + 3][tid]);
            }
            out_col =
                ((g[0] + g[1]) + (g[2] + g[3])) +
                ((g[4] + g[5]) + (g[6] + g[7]));
            const float w_ss = qwen::warp_sum(out_col * out_col);
            if ((tid & 31) == 0) {
                s_scratch2[0][tid >> 5] = w_ss;
            }
        }
        __syncthreads();

        if (tid < 128) {
            const float output_ss =
                (s_scratch2[0][0] + s_scratch2[0][1]) + (s_scratch2[0][2] + s_scratch2[0][3]);
            const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(output_ss, 128.0f) + eps);
            const uint16_t normed = qwen::f32_to_bf16(out_col * rstd);
            const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * nw_col);
            const float val = qwen::bf16_to_f32(weighted) * qwen::sigmoid(qwen::bf16_to_f32(__ldg(z + v_base + col_for_t)));
            output[v_base + col_for_t] = qwen::f32_to_bf16(val);
        }
    }

    qwen::qwen_pdl_trigger();
}

// General fallback GDN verify kernel for arbitrary key_dim/value_dim <= 256.
template <bool StateIsBf16>
__global__ __launch_bounds__(128) void dflash2_gdn_verify_general_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ nw,
    void* __restrict__ state_pool,
    const int32_t* __restrict__ state_indices,
    uint16_t* __restrict__ output,
    void* __restrict__ state_checkpoints,
    int32_t block_size,
    int32_t qk_heads,
    int32_t v_heads,
    int32_t key_dim,
    int32_t value_dim,
    float eps
) {
    qwen::qwen_pdl_wait();
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int32_t bh_slot = slot * v_heads + head;
    const int32_t qh = head / (v_heads / qk_heads);

    __shared__ float s_scratch[8];
    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_out[256];
    __shared__ float s_decay_beta[2];

    const int64_t head_stride = static_cast<int64_t>(key_dim) * value_dim;
    const int64_t head_elem_off = static_cast<int64_t>(bh_slot) * head_stride;
    void* s_head = StateIsBf16
        ? static_cast<void*>(static_cast<uint16_t*>(state_pool) + head_elem_off)
        : static_cast<void*>(static_cast<float*>(state_pool) + head_elem_off);

    const float a_log_h = qwen::bf16_to_f32(__ldg(a_log + head));
    const float dt_bias_h = qwen::bf16_to_f32(__ldg(dt_bias + head));
    const float inv_sqrt_kd = rsqrtf(static_cast<float>(key_dim));

    for (int32_t t = 0; t < block_size; ++t) {
        if (t > 0) __syncthreads();
        const int64_t tok = static_cast<int64_t>(seq) * block_size + t;
        const int64_t bh_tok = tok * v_heads + head;
        const int64_t qk_base = (tok * qk_heads + qh) * key_dim;
        const int64_t v_base = bh_tok * value_dim;

        float q_ss = 0.0f, k_ss = 0.0f;
        for (int32_t r = tid; r < key_dim; r += blockDim.x) {
            const float qv = qwen::bf16_to_f32(__ldg(q + qk_base + r));
            const float kv = qwen::bf16_to_f32(__ldg(k + qk_base + r));
            s_q[r] = qv;
            s_k[r] = kv;
            q_ss += qv * qv;
            k_ss += kv * kv;
        }
        const float ssq = qwen::block_sum(q_ss, s_scratch);
        const float ssk = qwen::block_sum(k_ss, s_scratch);
        if (tid == 0) {
            s_decay_beta[0] = expf(-expf(a_log_h) *
                qwen::softplus(qwen::bf16_to_f32(__ldg(a + bh_tok)) + dt_bias_h));
            s_decay_beta[1] = qwen::sigmoid(qwen::bf16_to_f32(__ldg(b + bh_tok)));
        }
        const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * inv_sqrt_kd;
        const float k_norm = qwen::f32_rsqrt_rn(ssk + 1e-6f);
        for (int32_t r = tid; r < key_dim; r += blockDim.x) {
            s_q[r] *= q_scale;
            s_k[r] *= k_norm;
        }
        __syncthreads();

        const float decay = s_decay_beta[0];
        const float beta = s_decay_beta[1];

        void* ckpt_head = nullptr;
        if (state_checkpoints != nullptr) {
            const int64_t ckpt_off = bh_tok * head_stride;
            ckpt_head = StateIsBf16
                ? static_cast<void*>(static_cast<uint16_t*>(state_checkpoints) + ckpt_off)
                : static_cast<void*>(static_cast<float*>(state_checkpoints) + ckpt_off);
        }

        float out_ss_local = 0.0f;
        for (int32_t c = tid; c < value_dim; c += blockDim.x) {
            float kv_mem = 0.0f;
            for (int32_t r = 0; r < key_dim; ++r) {
                const float sv = dflash2_gdn_load_state1<StateIsBf16>(
                    s_head, static_cast<int64_t>(r) * value_dim + c);
                kv_mem = qwen::f32_fma_rn(sv, s_k[r] * decay, kv_mem);
            }
            const float v_val = qwen::bf16_to_f32(__ldg(v + v_base + c));
            const float delta = (v_val - kv_mem) * beta;
            float o_acc = 0.0f;
            for (int32_t r = 0; r < key_dim; ++r) {
                const int64_t idx = static_cast<int64_t>(r) * value_dim + c;
                const float sv = dflash2_gdn_load_state1<StateIsBf16>(s_head, idx);
                const float updated = qwen::f32_fma_rn(s_k[r], delta, sv * decay);
                o_acc = qwen::f32_fma_rn(updated, s_q[r], o_acc);
                dflash2_gdn_store_state1<StateIsBf16>(s_head, idx, updated);
                if (ckpt_head != nullptr && t + 1 < block_size) {
                    dflash2_gdn_store_ckpt_cs<StateIsBf16>(ckpt_head, idx, updated);
                }
            }
            s_out[c] = o_acc;
            out_ss_local += o_acc * o_acc;
        }
        const float output_ss = qwen::block_sum(out_ss_local, s_scratch);
        const float rstd = qwen::f32_rsqrt_rn(
            qwen::f32_div_rn(output_ss, static_cast<float>(value_dim)) + eps);
        for (int32_t c = tid; c < value_dim; c += blockDim.x) {
            const uint16_t normed = qwen::f32_to_bf16(s_out[c] * rstd);
            const uint16_t weighted = qwen::f32_to_bf16(
                qwen::bf16_to_f32(normed) * qwen::bf16_to_f32(__ldg(nw + c)));
            const float val = qwen::bf16_to_f32(weighted) *
                qwen::sigmoid(qwen::bf16_to_f32(__ldg(z + v_base + c)));
            output[v_base + c] = qwen::f32_to_bf16(val);
        }
    }
    qwen::qwen_pdl_trigger();
}

// 7.4 Generic vectorized D2D rollback/commit of indexed state checkpoints.
__global__ __launch_bounds__(256) void dflash2_commit_indexed_state_u4_kernel(
    const uint8_t* __restrict__ checkpoints,
    uint8_t* __restrict__ state_pool,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ accepted_idx,
    int32_t block_size,
    int64_t bytes_per_slot
) {
    qwen::qwen_pdl_wait();
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    const int32_t acc = accepted_idx[s];
    if (acc < 0 || acc + 1 >= block_size) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t slot = state_indices ? state_indices[s] : s;
    const uint4* src = reinterpret_cast<const uint4*>(
        checkpoints + (static_cast<int64_t>(s) * block_size + acc) * bytes_per_slot);
    uint4* dst = reinterpret_cast<uint4*>(
        state_pool + static_cast<int64_t>(slot) * bytes_per_slot);
    const int64_t num_u4 = bytes_per_slot >> 4;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < num_u4;
         i += stride) {
        dst[i] = src[i];
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void dflash2_commit_indexed_state_u8_kernel(
    const uint8_t* __restrict__ checkpoints,
    uint8_t* __restrict__ state_pool,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ accepted_idx,
    int32_t block_size,
    int64_t bytes_per_slot
) {
    qwen::qwen_pdl_wait();
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    const int32_t acc = accepted_idx[s];
    if (acc < 0 || acc + 1 >= block_size) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int32_t slot = state_indices ? state_indices[s] : s;
    const uint8_t* src = checkpoints + (static_cast<int64_t>(s) * block_size + acc) * bytes_per_slot;
    uint8_t* dst = state_pool + static_cast<int64_t>(slot) * bytes_per_slot;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < bytes_per_slot;
         i += stride) {
        dst[i] = src[i];
    }
    qwen::qwen_pdl_trigger();
}

// 7.4b Lean commit batches the GDN layers using a by-value pointer table.
constexpr int32_t kDflash2LeanMaxLayers = 32;
struct Dflash2LeanCommitTable {
    QwenDflash2LeanGdnLayer layers[kDflash2LeanMaxLayers];
};

// grid = (ssm_blocks + conv_blocks, num_layers, batch), block = 256.
//  * blockIdx.x <  ssm_blocks: SSM replay. Each thread owns 4 consecutive columns of one
//    state row: idx -> head = idx / 4096, r = (idx % 4096) / 32, c4 = (idx % 32) * 4.
//    n_apply = acc + 1 rank-1 updates (block_size when acc < 0 or acc + 1 >= block_size,
//    matching the full path where the pool already holds the final state in that case).
//  * blockIdx.x >= ssm_blocks: conv checkpoint copy (identical to commit_indexed_state_u4).
// Branches are block-uniform; no shared memory, no barriers.
template <bool StateIsBf16>
__global__ __launch_bounds__(256) void dflash2_commit_lean_multi_kernel(
    const __grid_constant__ Dflash2LeanCommitTable tbl,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ accepted_idx,
    int32_t block_size,
    int32_t v_heads,
    int32_t ssm_blocks,
    int64_t conv_bytes_per_slot
) {
    qwen::qwen_pdl_wait();
    const int32_t layer = static_cast<int32_t>(blockIdx.y);
    const int32_t s = static_cast<int32_t>(blockIdx.z);
    const int32_t acc = accepted_idx[s];
    const int32_t slot = state_indices ? state_indices[s] : s;
    const int32_t bx = static_cast<int32_t>(blockIdx.x);
    const bool partial = acc >= 0 && acc < block_size - 1;
    const QwenDflash2LeanGdnLayer& state = tbl.layers[layer];

    if (bx < ssm_blocks) {
        const float* lg = state.replay_log;
        void* pool = state.ssm_pool;
        const int64_t idx = static_cast<int64_t>(bx) * 256 + threadIdx.x;
        {
            const int32_t head = static_cast<int32_t>(idx >> 12);
            const int32_t rem = static_cast<int32_t>(idx & 4095);
            const int32_t r = rem >> 5;
            const int32_t c4 = (rem & 31) << 2;
            const int64_t elem = (static_cast<int64_t>(slot) * v_heads + head) * (128 * 128) +
                static_cast<int64_t>(r) * 128 + c4;
            float s0, s1, s2, s3;
            if constexpr (StateIsBf16) {
                const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(pool) + elem);
                s0 = qwen::bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
                s1 = qwen::bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
                s2 = qwen::bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
                s3 = qwen::bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
            } else {
                const float4 raw = *reinterpret_cast<const float4*>(static_cast<const float*>(pool) + elem);
                s0 = raw.x;
                s1 = raw.y;
                s2 = raw.z;
                s3 = raw.w;
            }
            const int32_t n_apply = partial ? acc + 1 : block_size;
            for (int32_t t = 0; t < n_apply; ++t) {
                const float* rec = lg +
                    ((static_cast<int64_t>(s) * block_size + t) * v_heads + head) * kDflash2LeanRecFloats;
                const float decay = __ldg(rec + kDflash2LeanDecayOff);
                const float kr = __ldg(rec + r);
                const float4 d4 = __ldg(reinterpret_cast<const float4*>(rec + kDflash2LeanDeltaOff + c4));
                // Same IEEE ops as the verify kernel: fma(k[r], delta[c], S * decay).
                float u0 = qwen::f32_fma_rn(kr, d4.x, s0 * decay);
                float u1 = qwen::f32_fma_rn(kr, d4.y, s1 * decay);
                float u2 = qwen::f32_fma_rn(kr, d4.z, s2 * decay);
                float u3 = qwen::f32_fma_rn(kr, d4.w, s3 * decay);
                if constexpr (StateIsBf16) {
                    u0 = qwen::bf16_to_f32(qwen::f32_to_bf16(u0));
                    u1 = qwen::bf16_to_f32(qwen::f32_to_bf16(u1));
                    u2 = qwen::bf16_to_f32(qwen::f32_to_bf16(u2));
                    u3 = qwen::bf16_to_f32(qwen::f32_to_bf16(u3));
                }
                s0 = u0;
                s1 = u1;
                s2 = u2;
                s3 = u3;
            }
            if constexpr (StateIsBf16) {
                uint2 out;
                out.x = static_cast<uint32_t>(qwen::f32_to_bf16(s0)) |
                    (static_cast<uint32_t>(qwen::f32_to_bf16(s1)) << 16);
                out.y = static_cast<uint32_t>(qwen::f32_to_bf16(s2)) |
                    (static_cast<uint32_t>(qwen::f32_to_bf16(s3)) << 16);
                *reinterpret_cast<uint2*>(static_cast<uint16_t*>(pool) + elem) = out;
            } else {
                *reinterpret_cast<float4*>(static_cast<float*>(pool) + elem) = make_float4(s0, s1, s2, s3);
            }
        }
    } else if (partial) {
        const uint4* src = reinterpret_cast<const uint4*>(
            state.conv_checkpoints + (static_cast<int64_t>(s) * block_size + acc) * conv_bytes_per_slot);
        uint4* dst = reinterpret_cast<uint4*>(state.conv_pool + static_cast<int64_t>(slot) * conv_bytes_per_slot);
        const int64_t num_u4 = conv_bytes_per_slot >> 4;
        const int64_t i = static_cast<int64_t>(bx - ssm_blocks) * 256 + threadIdx.x;
        if (i < num_u4) {
            dst[i] = src[i];
        }
    }
    qwen::qwen_pdl_trigger();
}

// Vectorized 128-bit (uint4 = 8 BF16s/thread) lean commit for 16B-aligned BF16 SSM pools.
// Halves CTA count & replay-log decay/k reads and issues full 128-bit coalesced load/store + f32x2 FMA.
__global__ __launch_bounds__(256) void dflash2_commit_lean_multi_bf16_v8_kernel(
    const __grid_constant__ Dflash2LeanCommitTable tbl,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ accepted_idx,
    int32_t block_size,
    int32_t v_heads,
    int32_t ssm_blocks,
    int64_t conv_bytes_per_slot
) {
    qwen::qwen_pdl_wait();
    const int32_t layer = static_cast<int32_t>(blockIdx.y);
    const int32_t s = static_cast<int32_t>(blockIdx.z);
    const int32_t acc = accepted_idx[s];
    const int32_t slot = state_indices ? state_indices[s] : s;
    const int32_t bx = static_cast<int32_t>(blockIdx.x);
    const bool partial = acc >= 0 && acc < block_size - 1;
    const QwenDflash2LeanGdnLayer& state = tbl.layers[layer];

    if (bx < ssm_blocks) {
        const float* lg = state.replay_log;
        uint16_t* pool = static_cast<uint16_t*>(state.ssm_pool);
        const int64_t idx = static_cast<int64_t>(bx) * 256 + threadIdx.x;
        const int32_t head = static_cast<int32_t>(idx >> 11);
        const int32_t rem = static_cast<int32_t>(idx & 2047);
        const int32_t r = rem >> 4;
        const int32_t c8 = (rem & 15) << 3;
        const int64_t elem = (static_cast<int64_t>(slot) * v_heads + head) * (128 * 128) +
            static_cast<int64_t>(r) * 128 + c8;
        const uint4 raw = *reinterpret_cast<const uint4*>(pool + elem);
        float2 s01 = make_float2(
            qwen::bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)),
            qwen::bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)));
        float2 s23 = make_float2(
            qwen::bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)),
            qwen::bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)));
        float2 s45 = make_float2(
            qwen::bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu)),
            qwen::bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)));
        float2 s67 = make_float2(
            qwen::bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu)),
            qwen::bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)));
        const int32_t n_apply = partial ? acc + 1 : block_size;
        for (int32_t t = 0; t < n_apply; ++t) {
            const float* rec = lg +
                ((static_cast<int64_t>(s) * block_size + t) * v_heads + head) * kDflash2LeanRecFloats;
            const float decay = __ldg(rec + kDflash2LeanDecayOff);
            const float kr = __ldg(rec + r);
            const float2 kr2 = make_float2(kr, kr);
            const float4 d0 = __ldg(reinterpret_cast<const float4*>(rec + kDflash2LeanDeltaOff + c8));
            const float4 d1 = __ldg(reinterpret_cast<const float4*>(rec + kDflash2LeanDeltaOff + c8 + 4));
            auto step2 = [&](float2 sv, float dx, float dy) -> float2 {
                float2 u = qwen::f32x2_fma(kr2, make_float2(dx, dy), make_float2(sv.x * decay, sv.y * decay));
                return make_float2(
                    qwen::bf16_to_f32(qwen::f32_to_bf16(u.x)),
                    qwen::bf16_to_f32(qwen::f32_to_bf16(u.y)));
            };
            s01 = step2(s01, d0.x, d0.y);
            s23 = step2(s23, d0.z, d0.w);
            s45 = step2(s45, d1.x, d1.y);
            s67 = step2(s67, d1.z, d1.w);
        }
        uint4 out;
        out.x = static_cast<uint32_t>(qwen::f32_to_bf16(s01.x)) |
            (static_cast<uint32_t>(qwen::f32_to_bf16(s01.y)) << 16);
        out.y = static_cast<uint32_t>(qwen::f32_to_bf16(s23.x)) |
            (static_cast<uint32_t>(qwen::f32_to_bf16(s23.y)) << 16);
        out.z = static_cast<uint32_t>(qwen::f32_to_bf16(s45.x)) |
            (static_cast<uint32_t>(qwen::f32_to_bf16(s45.y)) << 16);
        out.w = static_cast<uint32_t>(qwen::f32_to_bf16(s67.x)) |
            (static_cast<uint32_t>(qwen::f32_to_bf16(s67.y)) << 16);
        *reinterpret_cast<uint4*>(pool + elem) = out;
    } else if (partial) {
        const uint4* src = reinterpret_cast<const uint4*>(
            state.conv_checkpoints + (static_cast<int64_t>(s) * block_size + acc) * conv_bytes_per_slot);
        uint4* dst = reinterpret_cast<uint4*>(state.conv_pool + static_cast<int64_t>(slot) * conv_bytes_per_slot);
        const int64_t num_u4 = conv_bytes_per_slot >> 4;
        const int64_t i = static_cast<int64_t>(bx - ssm_blocks) * 256 + threadIdx.x;
        if (i < num_u4) {
            dst[i] = src[i];
        }
    }
    qwen::qwen_pdl_trigger();
}

// 7.5 Vectorized BF16 embedding row gather (uint4 + scalar fallback).
__global__ __launch_bounds__(256) void dflash2_gather_bf16_rows_vec8_kernel(
    const uint4* __restrict__ table,
    const int32_t* __restrict__ token_ids,
    uint4* __restrict__ out,
    int64_t hidden_v8,
    int32_t vocab_size
) {
    qwen::qwen_pdl_wait();
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int32_t tok = token_ids[row];
    uint4* dst = out + row * hidden_v8;
    if (tok >= 0 && tok < vocab_size) {
        const uint4* src = table + static_cast<int64_t>(tok) * hidden_v8;
        for (int64_t d = threadIdx.x; d < hidden_v8; d += blockDim.x) {
            dst[d] = src[d];
        }
    } else {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        for (int64_t d = threadIdx.x; d < hidden_v8; d += blockDim.x) {
            dst[d] = zero;
        }
    }
    qwen::qwen_pdl_trigger();
}

__global__ __launch_bounds__(256) void dflash2_gather_bf16_rows_scalar_kernel(
    const uint16_t* __restrict__ table,
    const int32_t* __restrict__ token_ids,
    uint16_t* __restrict__ out,
    int64_t hidden,
    int32_t vocab_size
) {
    qwen::qwen_pdl_wait();
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int32_t tok = token_ids[row];
    uint16_t* dst = out + row * hidden;
    if (tok >= 0 && tok < vocab_size) {
        const uint16_t* src = table + static_cast<int64_t>(tok) * hidden;
        for (int64_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            dst[d] = src[d];
        }
    } else {
        for (int64_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            dst[d] = 0u;
        }
    }
    qwen::qwen_pdl_trigger();
}

} // namespace

// ===========================================================================
// Public C-ABI Exports
// ===========================================================================

extern "C" int32_t qwen_dflash2_init(int32_t device) {
    return qwen::cuda_init(device, dflash2, "dragha_engine_dflash2");
}

extern "C" int32_t qwen_dflash2_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int32_t rows,
    int32_t hidden,
    float epsilon,
    cudaStream_t stream
) {
    if (rows == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x || !weight || !out) {
        return qwen::set_error(dflash2, "qwen_dflash2_rmsnorm_bf16 pointers must be non-null");
    }
    if (rows < 0 || hidden <= 0 || !(epsilon >= 0.0f)) {
        return qwen::set_error(dflash2, "qwen_dflash2_rmsnorm_bf16 invalid dimensions or epsilon");
    }
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_rmsnorm_bf16_kernel,
        dim3(static_cast<unsigned int>(rows)),
        dim3(256),
        0,
        stream,
        x, weight, out, rows, hidden, epsilon);
    return qwen::check_cuda(err, dflash2, "dflash2_rmsnorm_bf16_kernel");
}

extern "C" int32_t qwen_dflash2_add_rmsnorm_bf16(
    const uint16_t* residual,
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* res_out,
    uint16_t* norm_out,
    int32_t rows,
    int32_t hidden,
    float epsilon,
    cudaStream_t stream
) {
    if (rows == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!residual || !x || !res_out) {
        return qwen::set_error(dflash2, "qwen_dflash2_add_rmsnorm_bf16 residual/x/res_out must be non-null");
    }
    if ((norm_out != nullptr) != (weight != nullptr)) {
        return qwen::set_error(dflash2, "qwen_dflash2_add_rmsnorm_bf16 weight and norm_out must both be null or non-null");
    }
    if (rows < 0 || hidden <= 0 || !(epsilon >= 0.0f)) {
        return qwen::set_error(dflash2, "qwen_dflash2_add_rmsnorm_bf16 invalid dimensions or epsilon");
    }
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_add_rmsnorm_bf16_kernel,
        dim3(static_cast<unsigned int>(rows)),
        dim3(256),
        0,
        stream,
        residual, x, weight, res_out, norm_out, rows, hidden, epsilon);
    return qwen::check_cuda(err, dflash2, "dflash2_add_rmsnorm_bf16_kernel");
}

extern "C" int32_t qwen_dflash2_swiglu_bf16(
    const uint16_t* gate_up,
    uint16_t* out,
    int32_t rows,
    int32_t intermediate_size,
    cudaStream_t stream
) {
    if (rows == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!gate_up || !out) {
        return qwen::set_error(dflash2, "qwen_dflash2_swiglu_bf16 pointers must be non-null");
    }
    if (rows < 0 || intermediate_size <= 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_swiglu_bf16 invalid dimensions");
    }
    const int64_t total = static_cast<int64_t>(rows) * intermediate_size;
    const int64_t blocks = std::min<int64_t>((total + 255) / 256, 4096);
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_swiglu_bf16_kernel,
        dim3(static_cast<unsigned int>(blocks)),
        dim3(256),
        0,
        stream,
        gate_up, out, rows, intermediate_size);
    return qwen::check_cuda(err, dflash2, "dflash2_swiglu_bf16_kernel");
}

extern "C" int32_t qwen_dflash2_grouped_conv_prepare(
    const uint16_t* x,
    const uint16_t* proj,
    const uint16_t* base_kernel,
    uint16_t* out,
    int32_t tokens,
    int32_t hidden,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    cudaStream_t stream
) {
    if (tokens == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x || !proj || !base_kernel || !out) {
        return qwen::set_error(dflash2, "qwen_dflash2_grouped_conv_prepare pointers must be non-null");
    }
    if (tokens < 0 || hidden <= 0 || block_size <= 0 || taps <= 0 || group_size <= 0 || (hidden % group_size) != 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_grouped_conv_prepare invalid dimensions");
    }
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_grouped_conv_prepare_kernel,
        dim3(static_cast<unsigned int>(tokens)),
        dim3(256),
        0,
        stream,
        x, proj, base_kernel, out, tokens, hidden, block_size, taps, group_size);
    return qwen::check_cuda(err, dflash2, "dflash2_grouped_conv_prepare_kernel");
}

extern "C" int32_t qwen_dflash2_grouped_conv_finish_add_rmsnorm(
    const uint16_t* x,
    const uint16_t* proj,
    const uint16_t* base_kernel,
    const uint16_t* residual,
    const uint16_t* norm_weight,
    uint16_t* res_out,
    uint16_t* norm_out,
    int32_t tokens,
    int32_t hidden,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    float epsilon,
    cudaStream_t stream
) {
    if (tokens == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x || !proj || !base_kernel || !residual || !res_out) {
        return qwen::set_error(dflash2, "qwen_dflash2_grouped_conv_finish_add_rmsnorm required pointers must be non-null");
    }
    if ((norm_out != nullptr) != (norm_weight != nullptr)) {
        return qwen::set_error(
            dflash2,
            "qwen_dflash2_grouped_conv_finish_add_rmsnorm norm_weight and norm_out must both be null or non-null");
    }
    if (tokens < 0 || hidden <= 0 || block_size <= 0 || taps <= 0 || group_size <= 0 ||
        (hidden % group_size) != 0 || !(epsilon >= 0.0f)) {
        return qwen::set_error(dflash2, "qwen_dflash2_grouped_conv_finish_add_rmsnorm invalid dimensions or epsilon");
    }
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_grouped_conv_finish_add_rmsnorm_kernel,
        dim3(static_cast<unsigned int>(tokens)),
        dim3(256),
        0,
        stream,
        x, proj, base_kernel, residual, norm_weight, res_out, norm_out,
        tokens, hidden, block_size, taps, group_size, epsilon);
    return qwen::check_cuda(err, dflash2, "dflash2_grouped_conv_finish_add_rmsnorm_kernel");
}

extern "C" int32_t qwen_dflash2_conv_proj_prepare_bf16(
    const uint16_t* x,
    const uint16_t* proj_w_bf16,
    const uint16_t* base_kernel,
    uint16_t* out_proj,
    uint16_t* out_conv,
    int32_t tokens,
    int32_t hidden,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    cudaStream_t stream
) {
    if (tokens == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x || !proj_w_bf16 || !base_kernel || !out_proj || !out_conv) {
        return qwen::set_error(dflash2, "qwen_dflash2_conv_proj_prepare_bf16 pointers must be non-null");
    }
    if (tokens < 0 || hidden <= 0 || block_size <= 0 || taps <= 0 || group_size <= 0 || (hidden % group_size) != 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_conv_proj_prepare_bf16 invalid dimensions");
    }
    const int32_t num_groups = hidden / group_size;
    if (taps == 2 && group_size == 16 && block_size <= 8 && (tokens % block_size) == 0) {
        const int32_t batch = tokens / block_size;
        const dim3 grid(static_cast<unsigned int>(num_groups), static_cast<unsigned int>(batch));
        const cudaError_t err = qwen::launch_with_pdl(
            dflash2_conv_proj_prepare_bf16_kernel,
            grid,
            dim3(128),
            0,
            stream,
            x, proj_w_bf16, base_kernel, out_proj, out_conv, hidden, block_size, num_groups);
        return qwen::check_cuda(err, dflash2, "dflash2_conv_proj_prepare_bf16_kernel");
    }
    const int32_t proj_dim = 2 * taps * num_groups;
    if (int rc = qwen_dflash2_gemm_bf16_nt(x, proj_w_bf16, nullptr, out_proj, tokens, proj_dim, hidden, stream)) {
        return rc;
    }
    return qwen_dflash2_grouped_conv_prepare(
        x, out_proj, base_kernel, out_conv, tokens, hidden, block_size, taps, group_size, stream);
}

extern "C" int32_t qwen_dflash2_conv_proj_prepare_nvfp4(
    const uint16_t* x,
    const uint8_t* proj_w_fp4,
    const uint8_t* proj_w_bs,
    const float* proj_w_gs,
    const uint16_t* base_kernel,
    uint16_t* out_proj,
    uint16_t* out_conv,
    int32_t tokens,
    int32_t hidden,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    cudaStream_t stream
) {
    if (tokens == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x || !proj_w_fp4 || !proj_w_bs || !proj_w_gs || !base_kernel || !out_proj || !out_conv) {
        return qwen::set_error(dflash2, "qwen_dflash2_conv_proj_prepare_nvfp4 pointers must be non-null");
    }
    if (tokens < 0 || hidden <= 0 || (hidden & 15) != 0 || block_size <= 0 || taps <= 0 ||
        group_size <= 0 || (hidden % group_size) != 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_conv_proj_prepare_nvfp4 invalid dimensions");
    }
    const int32_t num_groups = hidden / group_size;
    const bool fast_ok =
        (taps == 2) &&
        (group_size == 16) &&
        (block_size <= 8) &&
        ((tokens % block_size) == 0) &&
        ((hidden & 31) == 0) &&
        ((reinterpret_cast<uintptr_t>(proj_w_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(proj_w_bs) & 1u) == 0u);
    if (fast_ok) {
        const int32_t batch = tokens / block_size;
        const dim3 grid(static_cast<unsigned int>(num_groups), static_cast<unsigned int>(batch));
        const cudaError_t err = qwen::launch_with_pdl(
            dflash2_conv_proj_prepare_nvfp4_kernel,
            grid,
            dim3(128),
            0,
            stream,
            x, proj_w_fp4, proj_w_bs, proj_w_gs, base_kernel, out_proj, out_conv,
            hidden, block_size, num_groups);
        return qwen::check_cuda(err, dflash2, "dflash2_conv_proj_prepare_nvfp4_kernel");
    }
    const int32_t proj_dim = 2 * taps * num_groups;
    if (int rc = qwen_dflash2_gemm_nvfp4_nt(
            x, proj_w_fp4, proj_w_bs, proj_w_gs, out_proj, tokens, proj_dim, hidden, stream)) {
        return rc;
    }
    return qwen_dflash2_grouped_conv_prepare(
        x, out_proj, base_kernel, out_conv, tokens, hidden, block_size, taps, group_size, stream);
}

extern "C" int32_t qwen_dflash2_qk_norm_rope_bf16(
    const uint16_t* q_in,
    const uint16_t* k_in,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    uint16_t* q_out,
    uint16_t* k_out,
    int32_t tokens,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    float epsilon,
    cudaStream_t stream
) {
    if (tokens == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!positions) {
        return qwen::set_error(dflash2, "qwen_dflash2_qk_norm_rope_bf16 positions must be non-null");
    }
    const bool has_q = (q_in != nullptr || q_out != nullptr);
    const bool has_k = (k_in != nullptr || k_out != nullptr);
    if (!has_q && !has_k) {
        return qwen::set_error(dflash2, "qwen_dflash2_qk_norm_rope_bf16 requires at least one of Q or K");
    }
    if ((has_q && (!q_in || !q_out || q_heads <= 0)) ||
        (has_k && (!k_in || !k_out || kv_heads <= 0))) {
        return qwen::set_error(dflash2, "qwen_dflash2_qk_norm_rope_bf16 mismatched Q/K pointers or head counts");
    }
    if (tokens < 0 || head_dim <= 0 || rotary_dim <= 0 || rotary_dim > head_dim ||
        (rotary_dim & 1) != 0 || !(rope_theta > 0.0f) || !(epsilon >= 0.0f)) {
        return qwen::set_error(dflash2, "qwen_dflash2_qk_norm_rope_bf16 invalid dimensions or RoPE params");
    }
    const int32_t heads_per_tok = (has_q ? q_heads : 0) + (has_k ? kv_heads : 0);
    const int64_t total_warps = static_cast<int64_t>(tokens) * heads_per_tok;
    const int64_t grid_x = (total_warps + 3) / 4;
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_qk_norm_rope_bf16_kernel,
        dim3(static_cast<unsigned int>(grid_x)),
        dim3(128),
        0,
        stream,
        q_in, k_in, q_norm_w, k_norm_w, positions, q_out, k_out,
        tokens, q_heads, kv_heads, head_dim, rotary_dim, rope_theta, epsilon);
    return qwen::check_cuda(err, dflash2, "dflash2_qk_norm_rope_bf16_kernel");
}

extern "C" int32_t qwen_dflash2_qkv_norm_rope_split_bf16(
    const uint16_t* q_in,
    int32_t q_row_stride,
    const uint16_t* k_in,
    int32_t k_row_stride,
    const uint16_t* v_in,
    int32_t v_row_stride,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    uint16_t* q_out,
    uint16_t* k_out,
    uint16_t* v_out,
    int32_t tokens,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    float epsilon,
    cudaStream_t stream
) {
    if (tokens == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    const bool has_q = (q_in != nullptr || q_out != nullptr);
    const bool has_k = (k_in != nullptr || k_out != nullptr);
    const bool has_v = (v_in != nullptr || v_out != nullptr);
    if (!has_q && !has_k && !has_v) {
        return qwen::set_error(dflash2, "qwen_dflash2_qkv_norm_rope_split_bf16 requires at least one of Q, K, or V");
    }
    if ((has_q || has_k) && !positions) {
        return qwen::set_error(dflash2, "qwen_dflash2_qkv_norm_rope_split_bf16 positions must be non-null");
    }
    if ((has_q && (!q_in || !q_out || q_heads <= 0 || q_row_stride < q_heads * head_dim)) ||
        (has_k && (!k_in || !k_out || kv_heads <= 0 || k_row_stride < kv_heads * head_dim)) ||
        (has_v && (!v_in || !v_out || kv_heads <= 0 || v_row_stride < kv_heads * head_dim))) {
        return qwen::set_error(dflash2, "qwen_dflash2_qkv_norm_rope_split_bf16 mismatched Q/K/V pointers, head counts, or strides");
    }
    if (tokens < 0 || head_dim <= 0 ||
        ((has_q || has_k) && (rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 ||
                              !(rope_theta > 0.0f) || !(epsilon >= 0.0f)))) {
        return qwen::set_error(dflash2, "qwen_dflash2_qkv_norm_rope_split_bf16 invalid dimensions or RoPE params");
    }
    const int32_t heads_per_tok =
        (has_q ? q_heads : 0) + (has_k ? kv_heads : 0) + (has_v ? kv_heads : 0);
    const int64_t total_warps = static_cast<int64_t>(tokens) * heads_per_tok;
    const int64_t grid_x = (total_warps + 3) / 4;
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_qkv_norm_rope_split_bf16_kernel,
        dim3(static_cast<unsigned int>(grid_x)),
        dim3(128),
        0,
        stream,
        q_in, q_row_stride, k_in, k_row_stride, v_in, v_row_stride,
        q_norm_w, k_norm_w, positions, q_out, k_out, v_out,
        tokens, q_heads, kv_heads, head_dim, rotary_dim, rope_theta, epsilon);
    return qwen::check_cuda(err, dflash2, "dflash2_qkv_norm_rope_split_bf16_kernel");
}

extern "C" int32_t qwen_dflash2_kv_ring_append_strided_bf16(
    const uint16_t* k_in,
    int32_t k_row_stride,
    const uint16_t* v_in,
    int32_t v_row_stride,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    const int32_t* seq_ids,
    const int32_t* slot_ids,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t tokens,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t ring_cap,
    float rope_theta,
    float epsilon,
    cudaStream_t stream
) {
    if (tokens == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!k_in || !v_in || !positions || !k_ring || !v_ring) {
        return qwen::set_error(dflash2, "qwen_dflash2_kv_ring_append_strided_bf16 pointers must be non-null");
    }
    if (tokens < 0 || kv_heads <= 0 || head_dim <= 0 || ring_cap <= 0 ||
        k_row_stride < kv_heads * head_dim || v_row_stride < kv_heads * head_dim ||
        (k_norm_w != nullptr && (rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 ||
                                 !(rope_theta > 0.0f) || !(epsilon >= 0.0f)))) {
        return qwen::set_error(dflash2, "qwen_dflash2_kv_ring_append_strided_bf16 invalid dimensions or parameters");
    }
    const int64_t total_warps = static_cast<int64_t>(tokens) * kv_heads;
    const int64_t grid_x = (total_warps + 3) / 4;
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_kv_ring_append_strided_bf16_kernel,
        dim3(static_cast<unsigned int>(grid_x)),
        dim3(128),
        0,
        stream,
        k_in, k_row_stride, v_in, v_row_stride, k_norm_w, positions, seq_ids, slot_ids,
        k_ring, v_ring, tokens, kv_heads, head_dim, rotary_dim, ring_cap, rope_theta, epsilon);
    return qwen::check_cuda(err, dflash2, "dflash2_kv_ring_append_strided_bf16_kernel");
}

extern "C" int32_t qwen_dflash2_kv_ring_append_bf16(
    const uint16_t* k_in,
    const uint16_t* v_in,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    const int32_t* seq_ids,
    const int32_t* slot_ids,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t tokens,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t ring_cap,
    float rope_theta,
    float epsilon,
    cudaStream_t stream
) {
    if (tokens == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!k_in || !v_in || !positions || !k_ring || !v_ring) {
        return qwen::set_error(dflash2, "qwen_dflash2_kv_ring_append_bf16 pointers must be non-null");
    }
    if (tokens < 0 || kv_heads <= 0 || head_dim <= 0 || ring_cap <= 0 ||
        (k_norm_w != nullptr && (rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 ||
                                 !(rope_theta > 0.0f) || !(epsilon >= 0.0f)))) {
        return qwen::set_error(dflash2, "qwen_dflash2_kv_ring_append_bf16 invalid dimensions or parameters");
    }
    const int64_t total_warps = static_cast<int64_t>(tokens) * kv_heads;
    const int64_t grid_x = (total_warps + 3) / 4;
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_kv_ring_append_bf16_kernel,
        dim3(static_cast<unsigned int>(grid_x)),
        dim3(128),
        0,
        stream,
        k_in, v_in, k_norm_w, positions, seq_ids, slot_ids, k_ring, v_ring,
        tokens, kv_heads, head_dim, rotary_dim, ring_cap, rope_theta, epsilon);
    return qwen::check_cuda(err, dflash2, "dflash2_kv_ring_append_bf16_kernel");
}

extern "C" int32_t qwen_dflash2_block_attn_workspace_bytes(
    int32_t batch_size,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t ring_cap,
    int64_t* out_bytes
) {
    if (!out_bytes) {
        return qwen::set_error(dflash2, "qwen_dflash2_block_attn_workspace_bytes out_bytes must be non-null");
    }
    if (batch_size <= 0 || block_size <= 0 || q_heads <= 0 || kv_heads <= 0 ||
        (q_heads % kv_heads) != 0 || head_dim <= 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_block_attn_workspace_bytes invalid dimensions");
    }
    const int32_t num_splits = choose_block_attn_splits(batch_size, kv_heads, ring_cap);
    const int64_t lse_elems =
        static_cast<int64_t>(batch_size) * num_splits * block_size * q_heads;
    const size_t out_bytes_raw = static_cast<size_t>(lse_elems) * static_cast<size_t>(head_dim) * sizeof(float);
    const size_t lse_bytes_raw = static_cast<size_t>(lse_elems) * sizeof(float);
    *out_bytes = static_cast<int64_t>(align_up_256(out_bytes_raw) + align_up_256(lse_bytes_raw));
    dflash2[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_dflash2_block_attn_splitkv_bf16(
    const uint16_t* q_blk,
    const uint16_t* k_blk,
    const uint16_t* v_blk,
    const uint16_t* k_ring,
    const uint16_t* v_ring,
    const int32_t* prefix_lens,
    const int32_t* valid_starts,
    const int32_t* slot_ids,
    uint16_t* out,
    int32_t batch_size,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t ring_cap,
    int32_t window_size,
    int32_t is_causal,
    float scale,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream
) {
    if (batch_size == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!q_blk || !k_blk || !v_blk || !prefix_lens || !out) {
        return qwen::set_error(dflash2, "qwen_dflash2_block_attn_splitkv_bf16 required pointers must be non-null");
    }
    if ((k_ring != nullptr) != (v_ring != nullptr)) {
        return qwen::set_error(dflash2, "qwen_dflash2_block_attn_splitkv_bf16 k_ring and v_ring must both be null or non-null");
    }
    if (batch_size < 0 || block_size <= 0 || q_heads <= 0 || kv_heads <= 0 ||
        (q_heads % kv_heads) != 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_block_attn_splitkv_bf16 invalid dimensions");
    }
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        return qwen::set_error(dflash2, "qwen_dflash2_block_attn_splitkv_bf16 requires head_dim in {64, 128, 256}");
    }

    const int32_t num_splits = choose_block_attn_splits(batch_size, kv_heads, ring_cap);
    const int64_t lse_elems =
        static_cast<int64_t>(batch_size) * num_splits * block_size * q_heads;
    const size_t part_out_bytes =
        align_up_256(static_cast<size_t>(lse_elems) * static_cast<size_t>(head_dim) * sizeof(float));
    const size_t part_lse_bytes = align_up_256(static_cast<size_t>(lse_elems) * sizeof(float));
    const size_t needed = part_out_bytes + part_lse_bytes;

    void* ws_ptr = workspace;
    if (ws_ptr == nullptr) {
        if (workspace_bytes != 0) {
            return qwen::set_error(dflash2, "qwen_dflash2_block_attn_splitkv_bf16 null workspace with non-zero bytes");
        }
        const cudaError_t aerr = block_attn_scratch_pool().acquire(needed, &ws_ptr);
        if (aerr != cudaSuccess) {
            return qwen::check_cuda(aerr, dflash2, "block_attn_scratch_pool");
        }
    } else if (workspace_bytes < needed) {
        return qwen::set_error(dflash2, "qwen_dflash2_block_attn_splitkv_bf16 workspace_bytes is too small");
    }

    float* partial_out = static_cast<float*>(ws_ptr);
    float* partial_lse = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_ptr) + part_out_bytes);
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const dim3 grid1(
        static_cast<unsigned int>(num_splits),
        static_cast<unsigned int>(kv_heads),
        static_cast<unsigned int>(batch_size));
    cudaError_t err = cudaSuccess;
    static const bool df2_force_simt = []() {
        const char* env = std::getenv("DRAGHAENGINE_DF2_ATTN_SIMT");
        return env && env[0] && std::strcmp(env, "0") != 0;
    }();
    if (!df2_force_simt && head_dim == 128 && block_size == 8 && (q_heads / kv_heads) == 8) {
        err = qwen::launch_with_pdl(
            dflash2_block_attn_splitkv_tc_stage1_kernel<128>, grid1, dim3(128), 0, stream,
            q_blk, k_blk, v_blk, k_ring, v_ring, prefix_lens, valid_starts, slot_ids,
            partial_out, partial_lse, num_splits, block_size, q_heads, kv_heads,
            ring_cap, window_size, is_causal, eff_scale);
    } else if (head_dim == 128) {
        err = qwen::launch_with_pdl(
            dflash2_block_attn_splitkv_stage1_kernel<128>, grid1, dim3(256), 0, stream,
            q_blk, k_blk, v_blk, k_ring, v_ring, prefix_lens, valid_starts, slot_ids,
            partial_out, partial_lse, num_splits, block_size, q_heads, kv_heads,
            ring_cap, window_size, is_causal, eff_scale);
    } else if (head_dim == 64) {
        err = qwen::launch_with_pdl(
            dflash2_block_attn_splitkv_stage1_kernel<64>, grid1, dim3(256), 0, stream,
            q_blk, k_blk, v_blk, k_ring, v_ring, prefix_lens, valid_starts, slot_ids,
            partial_out, partial_lse, num_splits, block_size, q_heads, kv_heads,
            ring_cap, window_size, is_causal, eff_scale);
    } else {
        err = qwen::launch_with_pdl(
            dflash2_block_attn_splitkv_stage1_kernel<256>, grid1, dim3(256), 0, stream,
            q_blk, k_blk, v_blk, k_ring, v_ring, prefix_lens, valid_starts, slot_ids,
            partial_out, partial_lse, num_splits, block_size, q_heads, kv_heads,
            ring_cap, window_size, is_causal, eff_scale);
    }
    if (err != cudaSuccess) {
        return qwen::check_cuda(err, dflash2, "dflash2_block_attn_splitkv_stage1_kernel");
    }

    const dim3 grid2(
        static_cast<unsigned int>(q_heads),
        static_cast<unsigned int>(block_size),
        static_cast<unsigned int>(batch_size));
    err = qwen::launch_with_pdl(
        dflash2_block_attn_splitkv_reduce_kernel, grid2, dim3(128), 0, stream,
        partial_out, partial_lse, out, num_splits, block_size, q_heads, head_dim);
    return qwen::check_cuda(err, dflash2, "dflash2_block_attn_splitkv_reduce_kernel");
}

extern "C" int32_t qwen_dflash2_selector_walk(
    const int32_t* candidate_ids,
    const float* unary_logits,
    const uint16_t* h_proj,
    const uint16_t* pred_codebook,
    const uint16_t* succ_codebook,
    const int32_t* anchor_ids,
    int32_t* draft_out,
    float* draft_scores,
    int32_t batch_size,
    int32_t num_slots,
    int32_t top_k,
    int32_t rank,
    int32_t vocab_size,
    cudaStream_t stream
) {
    if (batch_size == 0 || num_slots == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!candidate_ids || !unary_logits || !h_proj || !pred_codebook || !succ_codebook ||
        !anchor_ids || !draft_out) {
        return qwen::set_error(dflash2, "qwen_dflash2_selector_walk pointers must be non-null");
    }
    if (batch_size < 0 || num_slots < 0 || top_k <= 0 || rank <= 0 || vocab_size <= 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_selector_walk invalid dimensions");
    }
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_selector_walk_kernel,
        dim3(static_cast<unsigned int>(batch_size)),
        dim3(256),
        0,
        stream,
        candidate_ids, unary_logits, h_proj, pred_codebook, succ_codebook,
        anchor_ids, draft_out, draft_scores, batch_size, num_slots, top_k, rank, vocab_size);
    return qwen::check_cuda(err, dflash2, "dflash2_selector_walk_kernel");
}

extern "C" int32_t qwen_dflash2_lm_head_topk16_workspace_bytes(
    int32_t num_rows,
    int32_t vocab_size,
    int64_t* out_bytes
) {
    if (!out_bytes) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_topk16_workspace_bytes out_bytes must be non-null");
    }
    if (num_rows <= 0 || vocab_size <= 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_topk16_workspace_bytes invalid dimensions");
    }
    const int32_t chunk_m = std::min(num_rows, 16);
    const int32_t num_blocks = choose_lm_head_blocks(vocab_size);
    const size_t elems = static_cast<size_t>(chunk_m) * static_cast<size_t>(num_blocks) * kLmHeadTopK;
    *out_bytes = static_cast<int64_t>(
        align_up_256(elems * sizeof(float)) + align_up_256(elems * sizeof(int32_t)));
    dflash2[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_dflash2_lm_head_nvfp4_topk16(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    int32_t* out_ids,
    float* out_vals,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream
) {
    if (num_rows == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x_bf16 || !w_fp4 || !w_block_sc || !row_gs || !out_ids || !out_vals) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_nvfp4_topk16 pointers must be non-null");
    }
    if (num_rows < 0 || vocab_size <= 0 || hidden_size <= 0 || (hidden_size & 15) != 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_nvfp4_topk16 invalid dimensions (hidden_size % 16 == 0 required)");
    }

    const int32_t num_blocks = choose_lm_head_blocks(vocab_size);
    const int32_t chunk_cap = std::min(num_rows, 16);
    const size_t elems = static_cast<size_t>(chunk_cap) * static_cast<size_t>(num_blocks) * kLmHeadTopK;
    const size_t vals_bytes = align_up_256(elems * sizeof(float));
    const size_t idxs_bytes = align_up_256(elems * sizeof(int32_t));
    const size_t needed = vals_bytes + idxs_bytes;

    void* ws_ptr = workspace;
    if (ws_ptr == nullptr) {
        if (workspace_bytes != 0) {
            return qwen::set_error(dflash2, "qwen_dflash2_lm_head_nvfp4_topk16 null workspace with non-zero bytes");
        }
        const cudaError_t aerr = lm_head_topk_scratch_pool().acquire(needed, &ws_ptr);
        if (aerr != cudaSuccess) {
            return qwen::check_cuda(aerr, dflash2, "lm_head_topk_scratch_pool");
        }
    } else if (workspace_bytes < needed) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_nvfp4_topk16 workspace_bytes is too small");
    }

    float* block_vals = static_cast<float*>(ws_ptr);
    int32_t* block_idxs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws_ptr) + vals_bytes);

    const bool can_use_tc =
        is_sm120_device() &&
        ((hidden_size & 127) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u);

    if (can_use_tc) {
        const int32_t tc_blocks = choose_lm_head_tc_blocks(vocab_size);
        const dim3 grid1(static_cast<unsigned int>(tc_blocks));
        const dim3 block1(128);
        for (int32_t row_off = 0; row_off < num_rows; row_off += 16) {
            const int32_t m = std::min(16, num_rows - row_off);
            const uint16_t* x_chunk = x_bf16 + static_cast<int64_t>(row_off) * hidden_size;
            int32_t* ids_chunk = out_ids + static_cast<int64_t>(row_off) * kLmHeadTopK;
            float* vals_chunk = out_vals + static_cast<int64_t>(row_off) * kLmHeadTopK;

            cudaError_t err = cudaSuccess;
            if (m <= 8 && hidden_size <= 2048) {
                err = qwen::launch_with_pdl(
                    dflash2_lm_head_nvfp4_tc_topk16_stage1_kernel<8, 64, 2048>,
                    grid1, block1, 0, stream,
                    x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, tc_blocks);
            } else {
                err = qwen::launch_with_pdl(
                    dflash2_lm_head_nvfp4_tc_topk16_m16_stage1_kernel<16, 64, 128>,
                    grid1, block1, 0, stream,
                    x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, tc_blocks);
            }
            if (err != cudaSuccess) {
                return qwen::check_cuda(err, dflash2, "dflash2_lm_head_nvfp4_tc_topk16_stage1_kernel");
            }

            err = qwen::launch_with_pdl(
                dflash2_lm_head_topk16_reduce_kernel,
                dim3(static_cast<unsigned int>(m)),
                dim3(256),
                0,
                stream,
                block_vals, block_idxs, ids_chunk, vals_chunk, m, tc_blocks, vocab_size);
            if (err != cudaSuccess) {
                return qwen::check_cuda(err, dflash2, "dflash2_lm_head_topk16_reduce_kernel");
            }
        }
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }

    constexpr int32_t kRowsPerWarp = 4;
    const dim3 grid1(static_cast<unsigned int>(num_blocks));
    const dim3 block1(128);

    for (int32_t row_off = 0; row_off < num_rows; row_off += 16) {
        const int32_t m = std::min(16, num_rows - row_off);
        const uint16_t* x_chunk = x_bf16 + static_cast<int64_t>(row_off) * hidden_size;
        int32_t* ids_chunk = out_ids + static_cast<int64_t>(row_off) * kLmHeadTopK;
        float* vals_chunk = out_vals + static_cast<int64_t>(row_off) * kLmHeadTopK;

        cudaError_t err = cudaSuccess;
        if (m == 1) {
            if (hidden_size <= 2048) {
                err = qwen::launch_with_pdl(
                    dflash2_lm_head_nvfp4_topk16_stage1_kernel<1, kRowsPerWarp, 2048>,
                    grid1, block1, 0, stream,
                    x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            } else if (hidden_size <= 4096) {
                err = qwen::launch_with_pdl(
                    dflash2_lm_head_nvfp4_topk16_stage1_kernel<1, kRowsPerWarp, 4096>,
                    grid1, block1, 0, stream,
                    x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            } else {
                err = qwen::launch_with_pdl(
                    dflash2_lm_head_nvfp4_topk16_stage1_kernel<1, kRowsPerWarp, 0>,
                    grid1, block1, 0, stream,
                    x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            }
        } else if (m <= 4) {
            if (hidden_size <= 2048) {
                err = qwen::launch_with_pdl(
                    dflash2_lm_head_nvfp4_topk16_stage1_kernel<4, kRowsPerWarp, 2048>,
                    grid1, block1, 0, stream,
                    x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            } else if (hidden_size <= 4096) {
                err = qwen::launch_with_pdl(
                    dflash2_lm_head_nvfp4_topk16_stage1_kernel<4, kRowsPerWarp, 4096>,
                    grid1, block1, 0, stream,
                    x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            } else {
                err = qwen::launch_with_pdl(
                    dflash2_lm_head_nvfp4_topk16_stage1_kernel<4, kRowsPerWarp, 0>,
                    grid1, block1, 0, stream,
                    x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            }
        } else if (m <= 8) {
            constexpr int32_t kRowsPerWarpM8 = 4;
            if (hidden_size <= 2048) {
                err = qwen::launch_with_pdl(
                    dflash2_lm_head_nvfp4_topk16_stage1_kernel<8, kRowsPerWarpM8, 2048>,
                    grid1, block1, 0, stream,
                    x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            } else {
                err = qwen::launch_with_pdl(
                    dflash2_lm_head_nvfp4_topk16_stage1_kernel<8, kRowsPerWarpM8, 0>,
                    grid1, block1, 0, stream,
                    x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            }
        } else {
            constexpr int32_t kRowsPerWarpM16 = 2;
            err = qwen::launch_with_pdl(
                dflash2_lm_head_nvfp4_topk16_stage1_kernel<16, kRowsPerWarpM16, 0>,
                grid1, block1, 0, stream,
                x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        }
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "dflash2_lm_head_nvfp4_topk16_stage1_kernel");
        }

        err = qwen::launch_with_pdl(
            dflash2_lm_head_topk16_reduce_kernel,
            dim3(static_cast<unsigned int>(m)),
            dim3(256),
            0,
            stream,
            block_vals, block_idxs, ids_chunk, vals_chunk, m, num_blocks, vocab_size);
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "dflash2_lm_head_topk16_reduce_kernel");
        }
    }
    dflash2[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_dflash2_lm_head_nvfp4_argmax(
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
    cudaStream_t stream
) {
    if (num_rows == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x_bf16 || !w_fp4 || !w_block_sc || !row_gs || !out_ids) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_nvfp4_argmax pointers must be non-null");
    }
    if (num_rows < 0 || vocab_size <= 0 || hidden_size <= 0 || (hidden_size & 15) != 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_nvfp4_argmax invalid dimensions (hidden_size % 16 == 0 required)");
    }

    const bool can_use_tc =
        is_sm120_device() &&
        (hidden_size <= 2048) &&
        ((hidden_size & 127) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u);

    if (can_use_tc) {
        const int32_t num_blocks = choose_lm_head_tc_blocks(vocab_size);
        const int32_t chunk_cap = std::min(num_rows, 8);
        const size_t elems = static_cast<size_t>(chunk_cap) * static_cast<size_t>(num_blocks);
        const size_t vals_bytes = align_up_256(elems * sizeof(float));
        const size_t idxs_bytes = align_up_256(elems * sizeof(int32_t));
        const size_t needed = vals_bytes + idxs_bytes;

        void* ws_ptr = workspace;
        if (ws_ptr == nullptr) {
            if (workspace_bytes != 0) {
                return qwen::set_error(dflash2, "qwen_dflash2_lm_head_nvfp4_argmax null workspace with non-zero bytes");
            }
            const cudaError_t aerr = lm_head_topk_scratch_pool().acquire(needed, &ws_ptr);
            if (aerr != cudaSuccess) {
                return qwen::check_cuda(aerr, dflash2, "lm_head_topk_scratch_pool");
            }
        } else if (workspace_bytes < needed) {
            return qwen::set_error(dflash2, "qwen_dflash2_lm_head_nvfp4_argmax workspace_bytes is too small");
        }

        float* block_vals = static_cast<float*>(ws_ptr);
        int32_t* block_idxs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws_ptr) + vals_bytes);
        const dim3 grid1(static_cast<unsigned int>(num_blocks));
        const dim3 block1(128);

        for (int32_t row_off = 0; row_off < num_rows; row_off += 8) {
            const int32_t m = std::min(8, num_rows - row_off);
            const uint16_t* x_chunk = x_bf16 + static_cast<int64_t>(row_off) * hidden_size;
            int32_t* ids_chunk = out_ids + row_off;

            cudaError_t err = qwen::launch_with_pdl(
                dflash2_lm_head_nvfp4_tc_argmax_stage1_kernel<8, 64, 2048>,
                grid1, block1, 0, stream,
                x_chunk, w_fp4, w_block_sc, row_gs, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
            if (err != cudaSuccess) {
                return qwen::check_cuda(err, dflash2, "dflash2_lm_head_nvfp4_tc_argmax_stage1_kernel");
            }

            err = qwen::launch_with_pdl(
                dflash2_lm_head_argmax_reduce_kernel,
                dim3(static_cast<unsigned int>(m)),
                dim3(128),
                0,
                stream,
                block_vals, block_idxs, ids_chunk, m, num_blocks, vocab_size);
            if (err != cudaSuccess) {
                return qwen::check_cuda(err, dflash2, "dflash2_lm_head_argmax_reduce_kernel");
            }
        }
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }

    // Fallback (non-SM120, hidden_size > 2048, or unaligned): run topk16 and extract col 0.
    const int32_t chunk_cap = std::min(num_rows, 16);
    int64_t topk_ws_bytes_i64 = 0;
    if (int rc = qwen_dflash2_lm_head_topk16_workspace_bytes(chunk_cap, vocab_size, &topk_ws_bytes_i64)) {
        return rc;
    }
    const size_t topk_ids_bytes = align_up_256(static_cast<size_t>(chunk_cap) * kLmHeadTopK * sizeof(int32_t));
    const size_t topk_vals_bytes = align_up_256(static_cast<size_t>(chunk_cap) * kLmHeadTopK * sizeof(float));
    const size_t topk_ws_bytes = static_cast<size_t>(topk_ws_bytes_i64);
    const size_t needed = topk_ids_bytes + topk_vals_bytes + topk_ws_bytes;

    void* ws_ptr = workspace;
    if (ws_ptr == nullptr) {
        if (workspace_bytes != 0) {
            return qwen::set_error(dflash2, "qwen_dflash2_lm_head_nvfp4_argmax null workspace with non-zero bytes");
        }
        const cudaError_t aerr = lm_head_topk_scratch_pool().acquire(needed, &ws_ptr);
        if (aerr != cudaSuccess) {
            return qwen::check_cuda(aerr, dflash2, "lm_head_topk_scratch_pool");
        }
    } else if (workspace_bytes < needed) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_nvfp4_argmax workspace_bytes is too small for fallback");
    }

    uint8_t* ws_u8 = static_cast<uint8_t*>(ws_ptr);
    int32_t* tmp_ids = reinterpret_cast<int32_t*>(ws_u8);
    float* tmp_vals = reinterpret_cast<float*>(ws_u8 + topk_ids_bytes);
    void* sub_ws = ws_u8 + topk_ids_bytes + topk_vals_bytes;

    for (int32_t row_off = 0; row_off < num_rows; row_off += 16) {
        const int32_t m = std::min(16, num_rows - row_off);
        const uint16_t* x_chunk = x_bf16 + static_cast<int64_t>(row_off) * hidden_size;
        if (int rc = qwen_dflash2_lm_head_nvfp4_topk16(
                x_chunk, w_fp4, w_block_sc, row_gs, tmp_ids, tmp_vals,
                m, vocab_size, hidden_size, sub_ws, topk_ws_bytes, stream)) {
            return rc;
        }
        const cudaError_t err = qwen::launch_with_pdl(
            dflash2_extract_col0_kernel,
            dim3(static_cast<unsigned int>((m + 255) / 256)),
            dim3(256),
            0,
            stream,
            tmp_ids, out_ids + row_off, m, kLmHeadTopK);
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "dflash2_extract_col0_kernel");
        }
    }
    dflash2[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_dflash2_lm_head_fp8_topk16(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* row_scales,
    int32_t* out_ids,
    float* out_vals,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream
) {
    if (num_rows == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x_bf16 || !w_fp8 || !row_scales || !out_ids || !out_vals) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_fp8_topk16 pointers must be non-null");
    }
    if (num_rows < 0 || vocab_size <= 0 || hidden_size <= 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_fp8_topk16 invalid dimensions");
    }

    const int32_t num_blocks = choose_lm_head_blocks(vocab_size);
    const int32_t chunk_cap = std::min(num_rows, 16);
    const size_t elems = static_cast<size_t>(chunk_cap) * static_cast<size_t>(num_blocks) * kLmHeadTopK;
    const size_t vals_bytes = align_up_256(elems * sizeof(float));
    const size_t idxs_bytes = align_up_256(elems * sizeof(int32_t));
    const size_t needed = vals_bytes + idxs_bytes;

    void* ws_ptr = workspace;
    if (ws_ptr == nullptr) {
        if (workspace_bytes != 0) {
            return qwen::set_error(dflash2, "qwen_dflash2_lm_head_fp8_topk16 null workspace with non-zero bytes");
        }
        const cudaError_t aerr = lm_head_topk_scratch_pool().acquire(needed, &ws_ptr);
        if (aerr != cudaSuccess) {
            return qwen::check_cuda(aerr, dflash2, "lm_head_topk_scratch_pool");
        }
    } else if (workspace_bytes < needed) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_fp8_topk16 workspace_bytes is too small");
    }

    float* block_vals = static_cast<float*>(ws_ptr);
    int32_t* block_idxs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws_ptr) + vals_bytes);
    const dim3 grid1(static_cast<unsigned int>(num_blocks));
    const dim3 block1(128);

    for (int32_t row_off = 0; row_off < num_rows; row_off += 16) {
        const int32_t m = std::min(16, num_rows - row_off);
        const uint16_t* x_chunk = x_bf16 + static_cast<int64_t>(row_off) * hidden_size;
        int32_t* ids_chunk = out_ids + static_cast<int64_t>(row_off) * kLmHeadTopK;
        float* vals_chunk = out_vals + static_cast<int64_t>(row_off) * kLmHeadTopK;

        cudaError_t err = cudaSuccess;
        if (m == 1) {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_fp8_topk16_stage1_kernel<1, 4>, grid1, block1, 0, stream,
                x_chunk, w_fp8, row_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else if (m <= 4) {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_fp8_topk16_stage1_kernel<4, 4>, grid1, block1, 0, stream,
                x_chunk, w_fp8, row_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else if (m <= 8) {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_fp8_topk16_stage1_kernel<8, 4>, grid1, block1, 0, stream,
                x_chunk, w_fp8, row_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_fp8_topk16_stage1_kernel<16, 4>, grid1, block1, 0, stream,
                x_chunk, w_fp8, row_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        }
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "dflash2_lm_head_fp8_topk16_stage1_kernel");
        }
        err = qwen::launch_with_pdl(
            dflash2_lm_head_topk16_reduce_kernel,
            dim3(static_cast<unsigned int>(m)),
            dim3(256),
            0,
            stream,
            block_vals, block_idxs, ids_chunk, vals_chunk, m, num_blocks, vocab_size);
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "dflash2_lm_head_topk16_reduce_kernel");
        }
    }
    dflash2[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_dflash2_lm_head_fp8_block128_topk16(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* block_scales,
    int32_t* out_ids,
    float* out_vals,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream
) {
    if (num_rows == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x_bf16 || !w_fp8 || !block_scales || !out_ids || !out_vals) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_fp8_block128_topk16 pointers must be non-null");
    }
    if (num_rows < 0 || vocab_size <= 0 || hidden_size <= 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_fp8_block128_topk16 invalid dimensions");
    }

    const int32_t num_blocks = choose_lm_head_blocks(vocab_size);
    const int32_t chunk_cap = std::min(num_rows, 16);
    const size_t elems = static_cast<size_t>(chunk_cap) * static_cast<size_t>(num_blocks) * kLmHeadTopK;
    const size_t vals_bytes = align_up_256(elems * sizeof(float));
    const size_t idxs_bytes = align_up_256(elems * sizeof(int32_t));
    const size_t needed = vals_bytes + idxs_bytes;

    void* ws_ptr = workspace;
    if (ws_ptr == nullptr) {
        if (workspace_bytes != 0) {
            return qwen::set_error(dflash2, "qwen_dflash2_lm_head_fp8_block128_topk16 null workspace with non-zero bytes");
        }
        const cudaError_t aerr = lm_head_topk_scratch_pool().acquire(needed, &ws_ptr);
        if (aerr != cudaSuccess) {
            return qwen::check_cuda(aerr, dflash2, "lm_head_topk_scratch_pool");
        }
    } else if (workspace_bytes < needed) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_fp8_block128_topk16 workspace_bytes is too small");
    }

    float* block_vals = static_cast<float*>(ws_ptr);
    int32_t* block_idxs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws_ptr) + vals_bytes);
    const dim3 grid1(static_cast<unsigned int>(num_blocks));
    const dim3 block1(128);

    for (int32_t row_off = 0; row_off < num_rows; row_off += 16) {
        const int32_t m = std::min(16, num_rows - row_off);
        const uint16_t* x_chunk = x_bf16 + static_cast<int64_t>(row_off) * hidden_size;
        int32_t* ids_chunk = out_ids + static_cast<int64_t>(row_off) * kLmHeadTopK;
        float* vals_chunk = out_vals + static_cast<int64_t>(row_off) * kLmHeadTopK;

        cudaError_t err = cudaSuccess;
        if (m == 1) {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_fp8_topk16_stage1_kernel<1, 4, true>, grid1, block1, 0, stream,
                x_chunk, w_fp8, block_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else if (m <= 4) {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_fp8_topk16_stage1_kernel<4, 4, true>, grid1, block1, 0, stream,
                x_chunk, w_fp8, block_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else if (m <= 8) {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_fp8_topk16_stage1_kernel<8, 4, true>, grid1, block1, 0, stream,
                x_chunk, w_fp8, block_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_fp8_topk16_stage1_kernel<16, 4, true>, grid1, block1, 0, stream,
                x_chunk, w_fp8, block_scales, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        }
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "dflash2_lm_head_fp8_topk16_stage1_kernel");
        }
        err = qwen::launch_with_pdl(
            dflash2_lm_head_topk16_reduce_kernel,
            dim3(static_cast<unsigned int>(m)),
            dim3(256),
            0,
            stream,
            block_vals, block_idxs, ids_chunk, vals_chunk, m, num_blocks, vocab_size);
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "dflash2_lm_head_topk16_reduce_kernel");
        }
    }
    dflash2[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_dflash2_lm_head_bf16_topk16(
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    int32_t* out_ids,
    float* out_vals,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t hidden_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream
) {
    if (num_rows == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x_bf16 || !w_bf16 || !out_ids || !out_vals) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_bf16_topk16 pointers must be non-null");
    }
    if (num_rows < 0 || vocab_size <= 0 || hidden_size <= 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_bf16_topk16 invalid dimensions");
    }

    const int32_t num_blocks = choose_lm_head_blocks(vocab_size);
    const int32_t chunk_cap = std::min(num_rows, 16);
    const size_t elems = static_cast<size_t>(chunk_cap) * static_cast<size_t>(num_blocks) * kLmHeadTopK;
    const size_t vals_bytes = align_up_256(elems * sizeof(float));
    const size_t idxs_bytes = align_up_256(elems * sizeof(int32_t));
    const size_t needed = vals_bytes + idxs_bytes;

    void* ws_ptr = workspace;
    if (ws_ptr == nullptr) {
        if (workspace_bytes != 0) {
            return qwen::set_error(dflash2, "qwen_dflash2_lm_head_bf16_topk16 null workspace with non-zero bytes");
        }
        const cudaError_t aerr = lm_head_topk_scratch_pool().acquire(needed, &ws_ptr);
        if (aerr != cudaSuccess) {
            return qwen::check_cuda(aerr, dflash2, "lm_head_topk_scratch_pool");
        }
    } else if (workspace_bytes < needed) {
        return qwen::set_error(dflash2, "qwen_dflash2_lm_head_bf16_topk16 workspace_bytes is too small");
    }

    float* block_vals = static_cast<float*>(ws_ptr);
    int32_t* block_idxs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws_ptr) + vals_bytes);
    const dim3 grid1(static_cast<unsigned int>(num_blocks));
    const dim3 block1(128);

    for (int32_t row_off = 0; row_off < num_rows; row_off += 16) {
        const int32_t m = std::min(16, num_rows - row_off);
        const uint16_t* x_chunk = x_bf16 + static_cast<int64_t>(row_off) * hidden_size;
        int32_t* ids_chunk = out_ids + static_cast<int64_t>(row_off) * kLmHeadTopK;
        float* vals_chunk = out_vals + static_cast<int64_t>(row_off) * kLmHeadTopK;

        cudaError_t err = cudaSuccess;
        if (m == 1) {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_bf16_topk16_stage1_kernel<1, 4>, grid1, block1, 0, stream,
                x_chunk, w_bf16, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else if (m <= 4) {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_bf16_topk16_stage1_kernel<4, 4>, grid1, block1, 0, stream,
                x_chunk, w_bf16, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else if (m <= 8) {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_bf16_topk16_stage1_kernel<8, 4>, grid1, block1, 0, stream,
                x_chunk, w_bf16, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        } else {
            err = qwen::launch_with_pdl(
                dflash2_lm_head_bf16_topk16_stage1_kernel<16, 4>, grid1, block1, 0, stream,
                x_chunk, w_bf16, block_vals, block_idxs, m, vocab_size, hidden_size, num_blocks);
        }
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "dflash2_lm_head_bf16_topk16_stage1_kernel");
        }
        err = qwen::launch_with_pdl(
            dflash2_lm_head_topk16_reduce_kernel,
            dim3(static_cast<unsigned int>(m)),
            dim3(256),
            0,
            stream,
            block_vals, block_idxs, ids_chunk, vals_chunk, m, num_blocks, vocab_size);
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "dflash2_lm_head_topk16_reduce_kernel");
        }
    }
    dflash2[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_dflash2_gemm_bf16_nt(
    const uint16_t* x,
    const uint16_t* w,
    const uint16_t* bias,
    uint16_t* out,
    int32_t m,
    int32_t n,
    int32_t k,
    cudaStream_t stream
) {
    if (m == 0 || n == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x || !w || !out) {
        return qwen::set_error(dflash2, "qwen_dflash2_gemm_bf16_nt pointers must be non-null");
    }
    if (m < 0 || n < 0 || k <= 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_gemm_bf16_nt invalid dimensions");
    }

    if (m < 4) {
        const bool use_2rows = (n > 2048);
        const int32_t rows_per_cta = use_2rows ? 8 : 4;
        const dim3 grid(static_cast<unsigned int>((n + rows_per_cta - 1) / rows_per_cta));
        const dim3 block(128);
        cudaError_t err = cudaSuccess;
        if (m == 1) {
            err = use_2rows
                ? qwen::launch_with_pdl(dflash2_gemm_bf16_decode_kernel<1, 2>, grid, block, 0, stream, x, w, bias, out, m, n, k)
                : qwen::launch_with_pdl(dflash2_gemm_bf16_decode_kernel<1, 1>, grid, block, 0, stream, x, w, bias, out, m, n, k);
        } else {
            err = use_2rows
                ? qwen::launch_with_pdl(dflash2_gemm_bf16_decode_kernel<4, 2>, grid, block, 0, stream, x, w, bias, out, m, n, k)
                : qwen::launch_with_pdl(dflash2_gemm_bf16_decode_kernel<4, 1>, grid, block, 0, stream, x, w, bias, out, m, n, k);
        }
        return qwen::check_cuda(err, dflash2, "dflash2_gemm_bf16_decode_kernel");
    }

    if (m <= 16) {
        const dim3 block(128);
        cudaError_t err = cudaSuccess;
        if (k >= 4096 && n <= 2048) {
            constexpr int32_t kSplitK = 4;
            const size_t needed =
                static_cast<size_t>(kSplitK) * static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(float);
            void* ws_ptr = nullptr;
            const cudaError_t aerr = gemm_splitk_scratch_pool().acquire(needed, &ws_ptr);
            if (aerr != cudaSuccess) {
                return qwen::check_cuda(aerr, dflash2, "gemm_splitk_scratch_pool");
            }
            if (n <= 512) {
                const dim3 grid(static_cast<unsigned int>((n + 7) / 8), static_cast<unsigned int>(kSplitK));
                err = qwen::launch_with_pdl(
                    dflash2_gemm_bf16_m8_tc_kernel<8, 64, 3, true>,
                    grid, block, 0, stream, x, w, static_cast<const uint16_t*>(nullptr), ws_ptr, m, n, k, kSplitK);
            } else {
                const dim3 grid(static_cast<unsigned int>((n + 15) / 16), static_cast<unsigned int>(kSplitK));
                err = qwen::launch_with_pdl(
                    dflash2_gemm_bf16_m8_tc_kernel<16, 64, 3, true>,
                    grid, block, 0, stream, x, w, static_cast<const uint16_t*>(nullptr), ws_ptr, m, n, k, kSplitK);
            }
            if (err != cudaSuccess) {
                return qwen::check_cuda(err, dflash2, "dflash2_gemm_bf16_m8_tc_kernel(splitk)");
            }
            const dim3 rgrid(static_cast<unsigned int>((n + 255) / 256), static_cast<unsigned int>(m));
            err = qwen::launch_with_pdl(
                dflash2_gemm_bf16_splitk_reduce_kernel<kSplitK>,
                rgrid, dim3(256), 0, stream,
                static_cast<const float*>(ws_ptr), bias, out, m, n);
            return qwen::check_cuda(err, dflash2, "dflash2_gemm_bf16_splitk_reduce_kernel");
        }
        if (n <= 512) {
            const dim3 grid(static_cast<unsigned int>((n + 7) / 8));
            err = qwen::launch_with_pdl(
                dflash2_gemm_bf16_m8_tc_kernel<8, 64, 3, false>,
                grid, block, 0, stream, x, w, bias, static_cast<void*>(out), m, n, k, 1);
        } else if (n <= 3072) {
            const dim3 grid(static_cast<unsigned int>((n + 15) / 16));
            err = qwen::launch_with_pdl(
                dflash2_gemm_bf16_m8_tc_kernel<16, 64, 3, false>,
                grid, block, 0, stream, x, w, bias, static_cast<void*>(out), m, n, k, 1);
        } else {
            const dim3 grid(static_cast<unsigned int>((n + 31) / 32));
            err = qwen::launch_with_pdl(
                dflash2_gemm_bf16_m8_tc_kernel<32, 64, 3, false>,
                grid, block, 0, stream, x, w, bias, static_cast<void*>(out), m, n, k, 1);
        }
        return qwen::check_cuda(err, dflash2, "dflash2_gemm_bf16_m8_tc_kernel");
    }

    const int32_t m_tiles = (m + 63) / 64;
    const int32_t n_tiles = (n + 63) / 64;
    const dim3 grid(static_cast<unsigned int>(m_tiles * n_tiles));
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_gemm_bf16_tc_64x64x32_kernel,
        grid,
        dim3(128),
        0,
        stream,
        x, w, bias, out, m, n, k);
    return qwen::check_cuda(err, dflash2, "dflash2_gemm_bf16_tc_64x64x32_kernel");
}

extern "C" int32_t qwen_dflash2_quantize_bf16_to_nvfp4(
    const uint16_t* src_bf16,
    uint8_t* dst_fp4,
    uint8_t* dst_block_sc,
    float* dst_row_gs,
    int32_t rows,
    int32_t cols,
    cudaStream_t stream
) {
    if (rows == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!src_bf16 || !dst_fp4 || !dst_block_sc || !dst_row_gs) {
        return qwen::set_error(dflash2, "qwen_dflash2_quantize_bf16_to_nvfp4 pointers must be non-null");
    }
    if (rows < 0 || cols <= 0 || (cols & 15) != 0) {
        return qwen::set_error(
            dflash2,
            "qwen_dflash2_quantize_bf16_to_nvfp4 invalid dimensions (cols % 16 == 0 required)");
    }
    qwen::dense_nvfp4::quantize_bf16_to_nvfp4_kernel<<<
        dim3(static_cast<unsigned int>(rows)),
        dim3(256),
        0,
        stream>>>(src_bf16, dst_fp4, dst_block_sc, dst_row_gs, rows, cols);
    return qwen::check_launch(dflash2, "qwen_dflash2_quantize_bf16_to_nvfp4");
}

extern "C" int32_t qwen_dflash2_gemm_nvfp4_nt(
    const uint16_t* x_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_block_sc,
    const float* row_gs,
    uint16_t* out_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    cudaStream_t stream
) {
    if (m == 0 || n == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x_bf16 || !w_fp4 || !w_block_sc || !row_gs || !out_bf16) {
        return qwen::set_error(dflash2, "qwen_dflash2_gemm_nvfp4_nt pointers must be non-null");
    }
    if (m < 0 || n < 0 || k <= 0 || (k & 15) != 0) {
        return qwen::set_error(
            dflash2,
            "qwen_dflash2_gemm_nvfp4_nt invalid dimensions (k % 16 == 0 required)");
    }
    const bool enable_pdl = qwen::qwen_pdl_enabled();
    if (m >= 64 && (k & 63) == 0 && is_sm120_device()) {
        const size_t a_fp4_bytes = align_up_256(static_cast<size_t>(m) * static_cast<size_t>(k >> 1));
        const size_t a_bs_bytes = align_up_256(static_cast<size_t>(m) * static_cast<size_t>(k >> 4));
        const size_t a_gs_bytes = align_up_256(static_cast<size_t>(m) * sizeof(float));
        void* ws_ptr = nullptr;
        const cudaError_t aerr = gemm_nvfp4_prefill_scratch_pool().acquire(
            a_fp4_bytes + a_bs_bytes + a_gs_bytes, &ws_ptr);
        if (aerr != cudaSuccess) {
            return qwen::check_cuda(aerr, dflash2, "gemm_nvfp4_prefill_scratch_pool");
        }
        uint8_t* a_fp4 = static_cast<uint8_t*>(ws_ptr);
        uint8_t* a_bs = a_fp4 + a_fp4_bytes;
        float* a_gs = reinterpret_cast<float*>(a_bs + a_bs_bytes);
        const cudaError_t lerr = qwen::dense_nvfp4::launch_gemm_nvfp4_tc_prefill(
            x_bf16, w_fp4, w_block_sc, row_gs,
            &a_fp4, &a_bs, &a_gs,
            out_bf16, m, n, k, false, enable_pdl, stream);
        return qwen::check_cuda(lerr, dflash2, "qwen_dflash2_gemm_nvfp4_nt prefill");
    }
    const bool can_smallm_tc =
        ((k & 127) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u);
    const int32_t max_chunk = can_smallm_tc ? 32 : 16;
    for (int32_t m0 = 0; m0 < m; m0 += max_chunk) {
        const int32_t chunk_m = std::min(max_chunk, m - m0);
        const uint16_t* x_ptr = x_bf16 + static_cast<int64_t>(m0) * k;
        uint16_t* out_ptr = out_bf16 + static_cast<int64_t>(m0) * n;
        const cudaError_t err = qwen::dense_nvfp4::dispatch_nvfp4_decode_mr_rows<4>(
            x_ptr, w_fp4, w_block_sc, row_gs, out_ptr,
            chunk_m, n, k, false, enable_pdl, stream);
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "qwen_dflash2_gemm_nvfp4_nt");
        }
    }
    dflash2[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_dflash2_copy_aux_slot_bf16(
    const uint16_t* src_hidden,
    uint16_t* dst_aux,
    int32_t tokens,
    int32_t hidden,
    int32_t num_slots,
    int32_t slot_idx,
    cudaStream_t stream
) {
    if (tokens == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!src_hidden || !dst_aux) {
        return qwen::set_error(dflash2, "qwen_dflash2_copy_aux_slot_bf16 pointers must be non-null");
    }
    if (tokens < 0 || hidden <= 0 || num_slots <= 0 || slot_idx < 0 || slot_idx >= num_slots) {
        return qwen::set_error(dflash2, "qwen_dflash2_copy_aux_slot_bf16 invalid dimensions or slot_idx");
    }
    const bool vec8 = ((hidden & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_hidden) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_aux) & 15u) == 0u);
    if (vec8) {
        const int64_t hidden_v8 = static_cast<int64_t>(hidden) >> 3;
        const int64_t total_vec = static_cast<int64_t>(tokens) * hidden_v8;
        const int64_t blocks = std::min<int64_t>((total_vec + 255) / 256, 4096);
        const cudaError_t err = qwen::launch_with_pdl(
            dflash2_copy_aux_slot_vec8_kernel,
            dim3(static_cast<unsigned int>(blocks)),
            dim3(256),
            0,
            stream,
            reinterpret_cast<const uint4*>(src_hidden),
            reinterpret_cast<uint4*>(dst_aux),
            total_vec,
            hidden_v8,
            static_cast<int64_t>(num_slots),
            static_cast<int64_t>(slot_idx));
        return qwen::check_cuda(err, dflash2, "dflash2_copy_aux_slot_vec8_kernel");
    }
    const int64_t total_elems = static_cast<int64_t>(tokens) * hidden;
    const int64_t blocks = std::min<int64_t>((total_elems + 255) / 256, 4096);
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_copy_aux_slot_scalar_kernel,
        dim3(static_cast<unsigned int>(blocks)),
        dim3(256),
        0,
        stream,
        src_hidden,
        dst_aux,
        total_elems,
        static_cast<int64_t>(hidden),
        static_cast<int64_t>(num_slots),
        static_cast<int64_t>(slot_idx));
    return qwen::check_cuda(err, dflash2, "dflash2_copy_aux_slot_scalar_kernel");
}

extern "C" int32_t qwen_dflash2_conv1d_verify_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    float* conv_state_pool,
    const int32_t* state_indices,
    uint16_t* output,
    float* state_checkpoints,
    int32_t batch,
    int32_t block_size,
    int32_t channels,
    int32_t kernel_size,
    cudaStream_t stream
) {
    if (batch == 0 || block_size == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!x || !weight || !conv_state_pool || !output) {
        return qwen::set_error(dflash2, "qwen_dflash2_conv1d_verify_bf16 required pointers must be non-null");
    }
    if (batch < 0 || block_size < 0 || channels <= 0 || kernel_size < 2 || kernel_size > 16) {
        return qwen::set_error(dflash2, "qwen_dflash2_conv1d_verify_bf16 invalid dimensions (kernel_size 2..16)");
    }
    const int64_t total_bc = static_cast<int64_t>(batch) * channels;
    const bool vec2 = (kernel_size == 4) &&
        ((channels & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(conv_state_pool) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(output)) & 3u) == 0u) &&
        (state_checkpoints == nullptr || ((reinterpret_cast<uintptr_t>(state_checkpoints) & 7u) == 0u));
    if (vec2) {
        const int64_t total_vec = total_bc >> 1;
        const dim3 grid(static_cast<unsigned int>((total_vec + 63) / 64));
        const cudaError_t err = qwen::launch_with_pdl(
            dflash2_conv1d_verify_k4_vec2_kernel,
            grid,
            dim3(64),
            0,
            stream,
            x, weight, conv_state_pool, state_indices, output, state_checkpoints,
            batch, block_size, channels);
        return qwen::check_cuda(err, dflash2, "dflash2_conv1d_verify_k4_vec2_kernel");
    }
    const dim3 grid(static_cast<unsigned int>((total_bc + 255) / 256));
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_conv1d_verify_scalar_kernel,
        grid,
        dim3(256),
        0,
        stream,
        x, weight, conv_state_pool, state_indices, output, state_checkpoints,
        batch, block_size, channels, kernel_size);
    return qwen::check_cuda(err, dflash2, "dflash2_conv1d_verify_scalar_kernel");
}

namespace {

template <bool StateIsBf16>
int32_t launch_dflash2_gdn_verify_impl(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* z,
    const uint16_t* a,
    const uint16_t* b,
    const uint16_t* a_log,
    const uint16_t* dt_bias,
    const uint16_t* norm_weight,
    void* state_pool,
    const int32_t* state_indices,
    uint16_t* output,
    void* state_checkpoints,
    int32_t batch,
    int32_t block_size,
    int32_t qk_heads,
    int32_t v_heads,
    int32_t key_dim,
    int32_t value_dim,
    float epsilon,
    bool lean,
    cudaStream_t stream
) {
    const uintptr_t align_mask = lean ? 15u : (StateIsBf16 ? 1u : 3u);
    const bool use_split8 = (key_dim == 128) && (value_dim == 128) &&
        ((reinterpret_cast<uintptr_t>(state_pool) & (StateIsBf16 ? 1u : 3u)) == 0u) &&
        (state_checkpoints == nullptr || ((reinterpret_cast<uintptr_t>(state_checkpoints) & align_mask) == 0u));
    if (lean && (!use_split8 || state_checkpoints == nullptr ||
                 (reinterpret_cast<uintptr_t>(state_pool) & (StateIsBf16 ? 7u : 15u)) != 0u)) {
        return qwen::set_error(
            dflash2,
            "qwen_dflash2_gdn_verify_lean requires 128x128 state and aligned state pool and replay log");
    }
    if (use_split8) {
        if constexpr (StateIsBf16) {
            const bool aligned16 = (reinterpret_cast<uintptr_t>(state_pool) & 15u) == 0u;
            const int64_t total_heads = static_cast<int64_t>(batch) * static_cast<int64_t>(v_heads);
            if (lean && aligned16 && total_heads >= 256) {
                const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(v_heads));
                const cudaError_t err = qwen::launch_with_pdl(
                    dflash2_gdn_verify_split1_bf16_v8_kernel,
                    grid,
                    dim3(512),
                    0,
                    stream,
                    q, k, v, z, a, b, a_log, dt_bias, norm_weight,
                    static_cast<const uint16_t*>(state_pool),
                    state_indices,
                    output,
                    static_cast<float*>(state_checkpoints),
                    block_size, qk_heads, v_heads, epsilon);
                return qwen::check_cuda(err, dflash2, "dflash2_gdn_verify_split1_bf16_v8_kernel");
            }
        }
        const size_t total_bh =
            static_cast<size_t>(batch) * static_cast<size_t>(block_size) * static_cast<size_t>(v_heads);
        void* o_tmp_raw = nullptr;
        void* ss_parts_raw = nullptr;
        void* done_cnt_raw = nullptr;
        cudaError_t err = gdn_verify_otmp_pool().acquire(total_bh * 128 * sizeof(float), &o_tmp_raw);
        if (err != cudaSuccess) return qwen::check_cuda(err, dflash2, "gdn_verify_otmp_pool");
        err = gdn_verify_ss_pool().acquire(total_bh * 8 * sizeof(float), &ss_parts_raw);
        if (err != cudaSuccess) return qwen::check_cuda(err, dflash2, "gdn_verify_ss_pool");
        const size_t total_bh_seq = static_cast<size_t>(batch) * static_cast<size_t>(v_heads);
        err = gdn_verify_done_pool().acquire(total_bh_seq * sizeof(int32_t), &done_cnt_raw, stream);
        if (err != cudaSuccess) return qwen::check_cuda(err, dflash2, "gdn_verify_done_pool");

        const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(v_heads), 8u);
        err = qwen::launch_with_pdl(
            lean ? dflash2_gdn_verify_split8_kernel<StateIsBf16, true>
                 : dflash2_gdn_verify_split8_kernel<StateIsBf16, false>,
            grid,
            dim3(128),
            0,
            stream,
            q, k, v, z, a, b, a_log, dt_bias, norm_weight,
            state_pool, state_indices, output, state_checkpoints,
            static_cast<float*>(o_tmp_raw),
            static_cast<float*>(ss_parts_raw),
            static_cast<int32_t*>(done_cnt_raw),
            block_size, qk_heads, v_heads, epsilon);
        return qwen::check_cuda(err, dflash2, "dflash2_gdn_verify_split8_kernel");
    }
    if (key_dim > 256 || value_dim > 256) {
        return qwen::set_error(dflash2, "qwen_dflash2_gdn_verify_split8 supports key_dim, value_dim <= 256");
    }
    const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(v_heads));
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_gdn_verify_general_kernel<StateIsBf16>,
        grid,
        dim3(128),
        0,
        stream,
        q, k, v, z, a, b, a_log, dt_bias, norm_weight,
        state_pool, state_indices, output, state_checkpoints,
        block_size, qk_heads, v_heads, key_dim, value_dim, epsilon);
    return qwen::check_cuda(err, dflash2, "dflash2_gdn_verify_general_kernel");
}

} // namespace

extern "C" int32_t qwen_dflash2_gdn_verify_split8(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* z,
    const uint16_t* a,
    const uint16_t* b,
    const uint16_t* a_log,
    const uint16_t* dt_bias,
    const uint16_t* norm_weight,
    void* state_pool,
    const int32_t* state_indices,
    uint16_t* output,
    void* state_checkpoints,
    int32_t state_is_bf16,
    int32_t batch,
    int32_t block_size,
    int32_t qk_heads,
    int32_t v_heads,
    int32_t key_dim,
    int32_t value_dim,
    float epsilon,
    cudaStream_t stream
) {
    if (batch == 0 || block_size == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!q || !k || !v || !z || !a || !b || !a_log || !dt_bias || !norm_weight || !state_pool || !output) {
        return qwen::set_error(dflash2, "qwen_dflash2_gdn_verify_split8 required pointers must be non-null");
    }
    if (batch < 0 || block_size < 0 || qk_heads <= 0 || v_heads <= 0 ||
        (v_heads % qk_heads) != 0 || key_dim <= 0 || value_dim <= 0 || !(epsilon >= 0.0f)) {
        return qwen::set_error(dflash2, "qwen_dflash2_gdn_verify_split8 invalid dimensions or epsilon");
    }
    if (state_is_bf16 != 0) {
        return launch_dflash2_gdn_verify_impl<true>(
            q, k, v, z, a, b, a_log, dt_bias, norm_weight,
            state_pool, state_indices, output, state_checkpoints,
            batch, block_size, qk_heads, v_heads, key_dim, value_dim, epsilon, false, stream);
    }
    return launch_dflash2_gdn_verify_impl<false>(
        q, k, v, z, a, b, a_log, dt_bias, norm_weight,
        state_pool, state_indices, output, state_checkpoints,
        batch, block_size, qk_heads, v_heads, key_dim, value_dim, epsilon, false, stream);
}

extern "C" int64_t qwen_dflash2_gdn_lean_log_bytes(int32_t num_tokens, int32_t v_heads) {
    constexpr int64_t record_bytes = kDflash2LeanRecFloats * sizeof(float);
    if (num_tokens <= 0 || v_heads <= 0) {
        return 0;
    }
    const int64_t records = static_cast<int64_t>(num_tokens) * v_heads;
    return records <= INT64_MAX / record_bytes ? records * record_bytes : 0;
}

extern "C" int32_t qwen_dflash2_gdn_verify_lean(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* z,
    const uint16_t* a,
    const uint16_t* b,
    const uint16_t* a_log,
    const uint16_t* dt_bias,
    const uint16_t* norm_weight,
    void* state_pool,
    const int32_t* state_indices,
    uint16_t* output,
    void* replay_log,
    int32_t state_is_bf16,
    int32_t batch,
    int32_t block_size,
    int32_t qk_heads,
    int32_t v_heads,
    int32_t key_dim,
    int32_t value_dim,
    float epsilon,
    cudaStream_t stream
) {
    if (batch == 0 || block_size == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!q || !k || !v || !z || !a || !b || !a_log || !dt_bias || !norm_weight || !state_pool || !output ||
        !replay_log) {
        return qwen::set_error(dflash2, "qwen_dflash2_gdn_verify_lean required pointers must be non-null");
    }
    if (batch < 0 || block_size < 0 || qk_heads <= 0 || v_heads <= 0 ||
        (v_heads % qk_heads) != 0 || key_dim <= 0 || value_dim <= 0 || !(epsilon >= 0.0f)) {
        return qwen::set_error(dflash2, "qwen_dflash2_gdn_verify_lean invalid dimensions or epsilon");
    }
    if (state_is_bf16 != 0) {
        return launch_dflash2_gdn_verify_impl<true>(
            q, k, v, z, a, b, a_log, dt_bias, norm_weight,
            state_pool, state_indices, output, replay_log,
            batch, block_size, qk_heads, v_heads, key_dim, value_dim, epsilon, true, stream);
    }
    return launch_dflash2_gdn_verify_impl<false>(
        q, k, v, z, a, b, a_log, dt_bias, norm_weight,
        state_pool, state_indices, output, replay_log,
        batch, block_size, qk_heads, v_heads, key_dim, value_dim, epsilon, true, stream);
}

extern "C" int32_t qwen_dflash2_commit_lean_multi(
    const QwenDflash2LeanGdnLayer* layers,
    int32_t num_layers,
    const int32_t* state_indices,
    const int32_t* accepted_idx,
    int32_t state_is_bf16,
    int32_t batch,
    int32_t block_size,
    int32_t v_heads,
    int64_t conv_bytes_per_slot,
    cudaStream_t stream
) {
    if (batch == 0 || num_layers == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!layers || !accepted_idx || batch < 0 || batch > 65535 || num_layers < 0 || block_size <= 0 ||
        v_heads <= 0 || v_heads > 65535 || conv_bytes_per_slot < 0 || conv_bytes_per_slot % 16 != 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_commit_lean_multi invalid arguments");
    }
    const uintptr_t ssm_align = state_is_bf16 != 0 ? 7u : 15u;
    bool all_bf16_aligned16 = (state_is_bf16 != 0);
    for (int32_t i = 0; i < num_layers; ++i) {
        const auto& state = layers[i];
        if (!state.replay_log || !state.ssm_pool || (reinterpret_cast<uintptr_t>(state.replay_log) & 15u) ||
            (reinterpret_cast<uintptr_t>(state.ssm_pool) & ssm_align)) {
            return qwen::set_error(dflash2, "qwen_dflash2_commit_lean_multi missing or misaligned SSM pointer");
        }
        if ((reinterpret_cast<uintptr_t>(state.ssm_pool) & 15u) != 0u) {
            all_bf16_aligned16 = false;
        }
        if (conv_bytes_per_slot != 0 &&
            (!state.conv_checkpoints || !state.conv_pool ||
             (reinterpret_cast<uintptr_t>(state.conv_checkpoints) & 15u) ||
             (reinterpret_cast<uintptr_t>(state.conv_pool) & 15u))) {
            return qwen::set_error(dflash2, "qwen_dflash2_commit_lean_multi missing or misaligned conv pointer");
        }
    }
    const int32_t ssm_blocks = all_bf16_aligned16 ? (v_heads * 8) : (v_heads * 16);
    const int64_t grid_x = ssm_blocks + ((conv_bytes_per_slot >> 4) + 255) / 256;
    if (grid_x > INT32_MAX) {
        return qwen::set_error(dflash2, "qwen_dflash2_commit_lean_multi grid too large");
    }
    for (int32_t l0 = 0; l0 < num_layers;) {
        const int32_t nl = std::min<int32_t>(kDflash2LeanMaxLayers, num_layers - l0);
        Dflash2LeanCommitTable tbl{};
        std::copy_n(layers + l0, nl, tbl.layers);
        const dim3 grid(
            static_cast<unsigned int>(grid_x),
            static_cast<unsigned int>(nl),
            static_cast<unsigned int>(batch));
        const cudaError_t err = all_bf16_aligned16
            ? qwen::launch_with_pdl(
                  dflash2_commit_lean_multi_bf16_v8_kernel,
                  grid,
                  dim3(256),
                  0,
                  stream,
                  tbl,
                  state_indices,
                  accepted_idx,
                  block_size,
                  v_heads,
                  ssm_blocks,
                  conv_bytes_per_slot)
            : qwen::launch_with_pdl(
                  state_is_bf16 != 0 ? dflash2_commit_lean_multi_kernel<true>
                                     : dflash2_commit_lean_multi_kernel<false>,
                  grid,
                  dim3(256),
                  0,
                  stream,
                  tbl,
                  state_indices,
                  accepted_idx,
                  block_size,
                  v_heads,
                  ssm_blocks,
                  conv_bytes_per_slot);
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, dflash2, "dflash2_commit_lean_multi_kernel");
        }
        l0 += nl;
    }
    dflash2[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_dflash2_commit_indexed_state(
    const void* checkpoints,
    void* state_pool,
    const int32_t* state_indices,
    const int32_t* accepted_idx,
    int32_t batch,
    int32_t block_size,
    int64_t bytes_per_slot,
    cudaStream_t stream
) {
    if (batch == 0 || bytes_per_slot == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!checkpoints || !state_pool || !accepted_idx) {
        return qwen::set_error(dflash2, "qwen_dflash2_commit_indexed_state required pointers must be non-null");
    }
    if (batch < 0 || block_size <= 0 || bytes_per_slot < 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_commit_indexed_state invalid dimensions");
    }
    const bool vec16 = ((bytes_per_slot & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(checkpoints) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(state_pool) & 15u) == 0u);
    if (vec16) {
        const int64_t num_u4 = bytes_per_slot >> 4;
        const int64_t blocks_x = std::min<int64_t>((num_u4 + 255) / 256, 256);
        const dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(batch));
        const cudaError_t err = qwen::launch_with_pdl(
            dflash2_commit_indexed_state_u4_kernel,
            grid,
            dim3(256),
            0,
            stream,
            static_cast<const uint8_t*>(checkpoints),
            static_cast<uint8_t*>(state_pool),
            state_indices,
            accepted_idx,
            block_size,
            bytes_per_slot);
        return qwen::check_cuda(err, dflash2, "dflash2_commit_indexed_state_u4_kernel");
    }
    const int64_t blocks_x = std::min<int64_t>((bytes_per_slot + 255) / 256, 256);
    const dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(batch));
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_commit_indexed_state_u8_kernel,
        grid,
        dim3(256),
        0,
        stream,
        static_cast<const uint8_t*>(checkpoints),
        static_cast<uint8_t*>(state_pool),
        state_indices,
        accepted_idx,
        block_size,
        bytes_per_slot);
    return qwen::check_cuda(err, dflash2, "dflash2_commit_indexed_state_u8_kernel");
}

extern "C" int32_t qwen_dflash2_gather_bf16_rows(
    const uint16_t* table,
    const int32_t* token_ids,
    uint16_t* out,
    int32_t num_tokens,
    int32_t hidden,
    int32_t vocab_size,
    cudaStream_t stream
) {
    if (num_tokens == 0) {
        dflash2[0] = '\0';
        return QWEN_CUDA_OK;
    }
    if (!table || !token_ids || !out) {
        return qwen::set_error(dflash2, "qwen_dflash2_gather_bf16_rows pointers must be non-null");
    }
    if (num_tokens < 0 || hidden <= 0 || vocab_size <= 0) {
        return qwen::set_error(dflash2, "qwen_dflash2_gather_bf16_rows invalid dimensions");
    }
    const bool vec8 = ((hidden & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(table) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec8) {
        const cudaError_t err = qwen::launch_with_pdl(
            dflash2_gather_bf16_rows_vec8_kernel,
            dim3(static_cast<unsigned int>(num_tokens)),
            dim3(256),
            0,
            stream,
            reinterpret_cast<const uint4*>(table),
            token_ids,
            reinterpret_cast<uint4*>(out),
            static_cast<int64_t>(hidden) >> 3,
            vocab_size);
        return qwen::check_cuda(err, dflash2, "dflash2_gather_bf16_rows_vec8_kernel");
    }
    const cudaError_t err = qwen::launch_with_pdl(
        dflash2_gather_bf16_rows_scalar_kernel,
        dim3(static_cast<unsigned int>(num_tokens)),
        dim3(256),
        0,
        stream,
        table,
        token_ids,
        out,
        static_cast<int64_t>(hidden),
        vocab_size);
    return qwen::check_cuda(err, dflash2, "dflash2_gather_bf16_rows_scalar_kernel");
}

// ===========================================================================
// Comprehensive Self-Test Against Exact CPU References
// ===========================================================================

extern "C" int32_t qwen_dflash2_self_test(float* trace_out, cudaStream_t stream) try {
    if (!trace_out) {
        return qwen::set_error(dflash2, "qwen_dflash2_self_test trace must be non-null");
    }
    using qwen_test::Buffer;
    std::vector<float> trace(4, 0.0f);

#define DF2_U(dst, src) \
    if (int rc = qwen::check_cuda(qwen_test::fill(dst, src), dflash2, "dflash2 self-test upload")) return rc
#define DF2_D(src, dst) \
    if (int rc = qwen::check_cuda(qwen_test::get(src, dst), dflash2, "dflash2 self-test download")) return rc

    // -----------------------------------------------------------------------
    // Test 1: DFlashGroupedConv (prepare side 0 + finish_add_rmsnorm side 1)
    // -----------------------------------------------------------------------
    {
        constexpr int32_t M = 16; // 2 blocks of 8
        constexpr int32_t H = 64;
        constexpr int32_t B = 8;
        constexpr int32_t TAPS = 2;
        constexpr int32_t GSIZE = 16;
        constexpr int32_t NG = H / GSIZE;
        constexpr float EPS = 1e-6f;

        std::vector<uint16_t> x(M * H), proj(M * 2 * TAPS * NG), base(2 * TAPS * H), res(M * H), nw(H);
        for (int i = 0; i < M * H; ++i) {
            x[i] = qwen_test::bf16(((i * 7) % 13 - 6) * 0.0625f);
            res[i] = qwen_test::bf16(((i * 5) % 11 - 5) * 0.0625f);
        }
        for (int i = 0; i < static_cast<int>(proj.size()); ++i) {
            proj[i] = qwen_test::bf16(((i * 3) % 9 - 4) * 0.03125f);
        }
        for (int i = 0; i < static_cast<int>(base.size()); ++i) {
            base[i] = qwen_test::bf16(((i * 11) % 7 - 3) * 0.0625f);
        }
        for (int c = 0; c < H; ++c) {
            nw[c] = qwen_test::bf16(0.75f + (c % 5) * 0.125f);
        }

        Buffer<uint16_t> xd(x.size()), pd(proj.size()), bd(base.size()), rd(res.size()), nwd(nw.size());
        Buffer<uint16_t> prep_d(M * H), rout_d(M * H), nout_d(M * H);
        DF2_U(xd, x); DF2_U(pd, proj); DF2_U(bd, base); DF2_U(rd, res); DF2_U(nwd, nw);

        if (int rc = qwen_dflash2_grouped_conv_prepare(
                xd.ptr, pd.ptr, bd.ptr, prep_d.ptr, M, H, B, TAPS, GSIZE, stream)) return rc;
        if (int rc = qwen_dflash2_grouped_conv_finish_add_rmsnorm(
                prep_d.ptr, pd.ptr, bd.ptr, rd.ptr, nwd.ptr, rout_d.ptr, nout_d.ptr,
                M, H, B, TAPS, GSIZE, EPS, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test conv sync")) return rc;

        std::vector<uint16_t> got_prep, got_res, got_norm;
        DF2_D(prep_d, got_prep); DF2_D(rout_d, got_res); DF2_D(nout_d, got_norm);

        std::vector<uint16_t> ref_prep(M * H);
        for (int t = 0; t < M; ++t) {
            const int pos = t % B;
            for (int c = 0; c < H; ++c) {
                const int g = c / GSIZE;
                float acc = 0.0f;
                for (int j = 0; j < TAPS && j <= pos; ++j) {
                    const float b = qwen_test::from_bf16(base[j * H + c]);
                    const float d = qwen_test::from_bf16(proj[t * (2 * TAPS * NG) + j * NG + g]);
                    acc += (b + d) * qwen_test::from_bf16(x[(t - j) * H + c]);
                }
                ref_prep[t * H + c] = qwen_test::bf16(acc);
                qwen_test::max_diff(trace.data(), 0,
                    qwen_test::from_bf16(ref_prep[t * H + c]),
                    qwen_test::from_bf16(got_prep[t * H + c]));
            }
        }
        for (int t = 0; t < M; ++t) {
            const int pos = t % B;
            std::vector<float> res_row(H);
            float ss = 0.0f;
            for (int c = 0; c < H; ++c) {
                const int g = c / GSIZE;
                float acc = 0.0f;
                for (int j = 0; j < TAPS && j <= pos; ++j) {
                    const float b = qwen_test::from_bf16(base[(TAPS + j) * H + c]);
                    const float d = qwen_test::from_bf16(proj[t * (2 * TAPS * NG) + (TAPS + j) * NG + g]);
                    acc += (b + d) * qwen_test::from_bf16(ref_prep[(t - j) * H + c]);
                }
                const float conv_f = qwen_test::from_bf16(qwen_test::bf16(acc));
                const uint16_t r_new = qwen_test::bf16(qwen_test::from_bf16(res[t * H + c]) + conv_f);
                const float rf = qwen_test::from_bf16(r_new);
                res_row[c] = rf;
                ss += rf * rf;
                qwen_test::max_diff(trace.data(), 0, rf, qwen_test::from_bf16(got_res[t * H + c]));
            }
            const float rstd = 1.0f / std::sqrt(ss / static_cast<float>(H) + EPS);
            for (int c = 0; c < H; ++c) {
                const float exp_n = qwen_test::from_bf16(
                    qwen_test::bf16(res_row[c] * rstd * qwen_test::from_bf16(nw[c])));
                qwen_test::max_diff(trace.data(), 0, exp_n, qwen_test::from_bf16(got_norm[t * H + c]));
            }
        }
    }

    // -----------------------------------------------------------------------
    // Test 1b: Fused conv_proj_prepare (BF16 & NVFP4, batch=2, H=256)
    // -----------------------------------------------------------------------
    {
        constexpr int32_t M = 16; // batch=2, block_size=8
        constexpr int32_t B = 8;
        constexpr int32_t H = 256;
        constexpr int32_t TAPS = 2;
        constexpr int32_t GSIZE = 16;
        constexpr int32_t NG = H / GSIZE;
        constexpr int32_t PDIM = 2 * TAPS * NG;

        std::vector<uint16_t> x(M * H), w(PDIM * H), base(2 * TAPS * H);
        for (int i = 0; i < M * H; ++i) x[i] = qwen_test::bf16(((i * 7) % 13 - 6) * 0.03125f);
        for (int i = 0; i < PDIM * H; ++i) w[i] = qwen_test::bf16(((i * 5) % 11 - 5) * 0.015625f);
        for (int i = 0; i < 2 * TAPS * H; ++i) base[i] = qwen_test::bf16(((i * 3) % 7 - 3) * 0.0625f);

        Buffer<uint16_t> xd(x.size()), wd(w.size()), bd(base.size());
        Buffer<uint16_t> proj_fused(M * PDIM), conv_fused(M * H);
        Buffer<uint16_t> proj_ref(M * PDIM), conv_ref(M * H);
        DF2_U(xd, x); DF2_U(wd, w); DF2_U(bd, base);

        // BF16 fused vs separate
        if (int rc = qwen_dflash2_conv_proj_prepare_bf16(
                xd.ptr, wd.ptr, bd.ptr, proj_fused.ptr, conv_fused.ptr,
                M, H, B, TAPS, GSIZE, stream)) return rc;
        if (int rc = qwen_dflash2_gemm_bf16_nt(xd.ptr, wd.ptr, nullptr, proj_ref.ptr, M, PDIM, H, stream)) return rc;
        if (int rc = qwen_dflash2_grouped_conv_prepare(
                xd.ptr, proj_ref.ptr, bd.ptr, conv_ref.ptr, M, H, B, TAPS, GSIZE, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test 1b bf16 sync")) return rc;

        std::vector<uint16_t> pf_h, cf_h, pr_h, cr_h;
        DF2_D(proj_fused, pf_h); DF2_D(conv_fused, cf_h);
        DF2_D(proj_ref, pr_h); DF2_D(conv_ref, cr_h);
        for (size_t i = 0; i < pf_h.size(); ++i) {
            qwen_test::max_diff(trace.data(), 0, qwen_test::from_bf16(pr_h[i]), qwen_test::from_bf16(pf_h[i]));
        }
        for (size_t i = 0; i < cf_h.size(); ++i) {
            qwen_test::max_diff(trace.data(), 0, qwen_test::from_bf16(cr_h[i]), qwen_test::from_bf16(cf_h[i]));
        }

        // NVFP4 fused vs separate NVFP4 GEMM + prepare
        Buffer<uint8_t> w_fp4(static_cast<size_t>(PDIM) * (H / 2));
        Buffer<uint8_t> w_bs(static_cast<size_t>(PDIM) * (H / 16));
        Buffer<float> w_gs(PDIM);
        if (int rc = qwen_dflash2_quantize_bf16_to_nvfp4(wd.ptr, w_fp4.ptr, w_bs.ptr, w_gs.ptr, PDIM, H, stream)) return rc;
        if (int rc = qwen_dflash2_conv_proj_prepare_nvfp4(
                xd.ptr, w_fp4.ptr, w_bs.ptr, w_gs.ptr, bd.ptr, proj_fused.ptr, conv_fused.ptr,
                M, H, B, TAPS, GSIZE, stream)) return rc;
        if (int rc = qwen_dflash2_gemm_nvfp4_nt(
                xd.ptr, w_fp4.ptr, w_bs.ptr, w_gs.ptr, proj_ref.ptr, M, PDIM, H, stream)) return rc;
        if (int rc = qwen_dflash2_grouped_conv_prepare(
                xd.ptr, proj_ref.ptr, bd.ptr, conv_ref.ptr, M, H, B, TAPS, GSIZE, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test 1b nvfp4 sync")) return rc;

        DF2_D(proj_fused, pf_h); DF2_D(conv_fused, cf_h);
        DF2_D(proj_ref, pr_h); DF2_D(conv_ref, cr_h);
        double err_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < cf_h.size(); ++i) {
            const double g = qwen_test::from_bf16(cf_h[i]);
            const double r = qwen_test::from_bf16(cr_h[i]);
            err_sq += (g - r) * (g - r);
            ref_sq += r * r;
        }
        const double rel_err = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : 0.0;
        if (!(rel_err <= 0.02)) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "self-test 1b NVFP4 conv_proj_prepare rel_err=%.5f > 0.02", rel_err);
            return qwen::set_error(dflash2, msg, QWEN_CUDA_INTERNAL);
        }
    }

    // -----------------------------------------------------------------------
    // Test 2: Standard QK-Norm + Half-Split NeoX RoPE (in-place) + Strided QKV Split
    // -----------------------------------------------------------------------
    {
        constexpr int32_t M = 4, QH = 4, KH = 2, D = 128;
        constexpr float THETA = 10000000.0f, EPS = 1e-6f;
        std::vector<uint16_t> q(M * QH * D), k(M * KH * D), qw(D), kw(D);
        std::vector<int32_t> pos = {0, 7, 1024, 4099};
        for (int i = 0; i < static_cast<int>(q.size()); ++i) q[i] = qwen_test::bf16(((i * 3) % 11 - 5) * 0.0625f);
        for (int i = 0; i < static_cast<int>(k.size()); ++i) k[i] = qwen_test::bf16(((i * 5) % 13 - 6) * 0.0625f);
        for (int d = 0; d < D; ++d) {
            qw[d] = qwen_test::bf16(0.5f + (d % 4) * 0.125f);
            kw[d] = qwen_test::bf16(0.625f + (d % 3) * 0.125f);
        }

        Buffer<uint16_t> qd(q.size()), kd(k.size()), qwd(D), kwd(D);
        Buffer<int32_t> pd(pos.size());
        DF2_U(qd, q); DF2_U(kd, k); DF2_U(qwd, qw); DF2_U(kwd, kw); DF2_U(pd, pos);

        if (int rc = qwen_dflash2_qk_norm_rope_bf16(
                qd.ptr, kd.ptr, qwd.ptr, kwd.ptr, pd.ptr, qd.ptr, kd.ptr,
                M, QH, KH, D, D, THETA, EPS, stream)) return rc;

        // Also test strided QKV norm+RoPE+split from a packed [M, q_dim + 2*kv_dim] buffer.
        const int32_t QDIM = QH * D;
        const int32_t KVDIM = KH * D;
        const int32_t QKV_STRIDE = QDIM + 2 * KVDIM;
        std::vector<uint16_t> qkv(M * QKV_STRIDE), v_orig(M * KVDIM);
        for (int t = 0; t < M; ++t) {
            for (int c = 0; c < QDIM; ++c) qkv[t * QKV_STRIDE + c] = q[t * QDIM + c];
            for (int c = 0; c < KVDIM; ++c) qkv[t * QKV_STRIDE + QDIM + c] = k[t * KVDIM + c];
            for (int c = 0; c < KVDIM; ++c) {
                const uint16_t vv = qwen_test::bf16(((t * 17 + c * 3) % 11 - 5) * 0.0625f);
                qkv[t * QKV_STRIDE + QDIM + KVDIM + c] = vv;
                v_orig[t * KVDIM + c] = vv;
            }
        }
        Buffer<uint16_t> qkvd(qkv.size()), q_sp(M * QDIM), k_sp(M * KVDIM), v_sp(M * KVDIM);
        DF2_U(qkvd, qkv);
        if (int rc = qwen_dflash2_qkv_norm_rope_split_bf16(
                qkvd.ptr, QKV_STRIDE,
                qkvd.ptr + QDIM, QKV_STRIDE,
                qkvd.ptr + QDIM + KVDIM, QKV_STRIDE,
                qwd.ptr, kwd.ptr, pd.ptr,
                q_sp.ptr, k_sp.ptr, v_sp.ptr,
                M, QH, KH, D, D, THETA, EPS, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test qk_rope sync")) return rc;

        std::vector<uint16_t> got_q, got_k, got_qs, got_ks, got_vs;
        DF2_D(qd, got_q); DF2_D(kd, got_k);
        DF2_D(q_sp, got_qs); DF2_D(k_sp, got_ks); DF2_D(v_sp, got_vs);
        for (size_t i = 0; i < got_q.size(); ++i) {
            qwen_test::max_diff(trace.data(), 0, qwen_test::from_bf16(got_q[i]), qwen_test::from_bf16(got_qs[i]));
        }
        for (size_t i = 0; i < got_k.size(); ++i) {
            qwen_test::max_diff(trace.data(), 0, qwen_test::from_bf16(got_k[i]), qwen_test::from_bf16(got_ks[i]));
            qwen_test::max_diff(trace.data(), 0, qwen_test::from_bf16(v_orig[i]), qwen_test::from_bf16(got_vs[i]));
        }

        auto check_tensor = [&](const std::vector<uint16_t>& orig, const std::vector<uint16_t>& got,
                                const std::vector<uint16_t>& w, int heads) {
            for (int t = 0; t < M; ++t) {
                for (int h = 0; h < heads; ++h) {
                    const int off = (t * heads + h) * D;
                    float ss = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        const float v = qwen_test::from_bf16(orig[off + d]);
                        ss += v * v;
                    }
                    const float rstd = 1.0f / std::sqrt(ss / static_cast<float>(D) + EPS);
                    std::vector<float> normed(D);
                    for (int d = 0; d < D; ++d) {
                        normed[d] = qwen_test::from_bf16(
                            qwen_test::bf16(qwen_test::from_bf16(orig[off + d]) * rstd * qwen_test::from_bf16(w[d])));
                    }
                    for (int i = 0; i < D / 2; ++i) {
                        const double inv_f = std::pow(static_cast<double>(THETA), -2.0 * i / static_cast<double>(D));
                        const double ang = static_cast<double>(pos[t]) * inv_f;
                        const float c = static_cast<float>(std::cos(ang));
                        const float s = static_cast<float>(std::sin(ang));
                        const float y0 = qwen_test::from_bf16(qwen_test::bf16(normed[i] * c - normed[i + D / 2] * s));
                        const float y1 = qwen_test::from_bf16(qwen_test::bf16(normed[i + D / 2] * c + normed[i] * s));
                        qwen_test::max_diff(trace.data(), 0, y0, qwen_test::from_bf16(got[off + i]));
                        qwen_test::max_diff(trace.data(), 0, y1, qwen_test::from_bf16(got[off + i + D / 2]));
                    }
                }
            }
        };
        check_tensor(q, got_q, qw, QH);
        check_tensor(k, got_k, kw, KH);
    }

    // -----------------------------------------------------------------------
    // Test 3: Ring KV Append (wrap-around) + Sliding-Window Bidirectional Block Attn
    // -----------------------------------------------------------------------
    {
        constexpr int32_t BATCH = 2, BLK = 8, QH = 16, KH = 2, D = 128;
        constexpr int32_t RING_CAP = 32, WINDOW = 24;
        // seq 0: prefix_len = 40 (> RING_CAP -> tests wrap-around AND sliding window!)
        // seq 1: prefix_len = 0  (empty prefix -> tests pure bidirectional block attention!)
        const int32_t ctx0 = 40;
        std::vector<uint16_t> k_ctx(ctx0 * KH * D), v_ctx(ctx0 * KH * D);
        std::vector<int32_t> pos_ctx(ctx0), seq_ctx(ctx0, 0), slots = {1, 0}; // non-identity slot mapping
        for (int i = 0; i < ctx0; ++i) pos_ctx[i] = i;
        for (int i = 0; i < static_cast<int>(k_ctx.size()); ++i) {
            k_ctx[i] = qwen_test::bf16(((i * 7) % 13 - 6) * 0.03125f);
            v_ctx[i] = qwen_test::bf16(((i * 5) % 11 - 5) * 0.03125f);
        }

        std::vector<uint16_t> q_blk(BATCH * BLK * QH * D);
        std::vector<uint16_t> k_blk(BATCH * BLK * KH * D), v_blk(BATCH * BLK * KH * D);
        for (int i = 0; i < static_cast<int>(q_blk.size()); ++i) {
            q_blk[i] = qwen_test::bf16(((i * 3) % 9 - 4) * 0.03125f);
        }
        for (int i = 0; i < static_cast<int>(k_blk.size()); ++i) {
            k_blk[i] = qwen_test::bf16(((i * 11) % 7 - 3) * 0.03125f);
            v_blk[i] = qwen_test::bf16(((i * 13) % 9 - 4) * 0.03125f);
        }
        std::vector<int32_t> prefix_lens = {ctx0, 0};

        Buffer<uint16_t> kctxd(k_ctx.size()), vctxd(v_ctx.size());
        Buffer<uint16_t> kringd(2 * RING_CAP * KH * D), vringd(2 * RING_CAP * KH * D);
        Buffer<uint16_t> qbd(q_blk.size()), kbd(k_blk.size()), vbd(v_blk.size()), outd(q_blk.size());
        Buffer<int32_t> posd(pos_ctx.size()), seqd(seq_ctx.size()), slotd(slots.size()), prefd(prefix_lens.size());
        DF2_U(kctxd, k_ctx); DF2_U(vctxd, v_ctx);
        DF2_U(qbd, q_blk); DF2_U(kbd, k_blk); DF2_U(vbd, v_blk);
        DF2_U(posd, pos_ctx); DF2_U(seqd, seq_ctx); DF2_U(slotd, slots); DF2_U(prefd, prefix_lens);
        if (int rc = qwen::check_cuda(cudaMemsetAsync(kringd.ptr, 0, kringd.count * 2, stream), dflash2, "memset kring")) return rc;
        if (int rc = qwen::check_cuda(cudaMemsetAsync(vringd.ptr, 0, vringd.count * 2, stream), dflash2, "memset vring")) return rc;

        if (int rc = qwen_dflash2_kv_ring_append_bf16(
                kctxd.ptr, vctxd.ptr, nullptr, posd.ptr, seqd.ptr, slotd.ptr,
                kringd.ptr, vringd.ptr, ctx0, KH, D, D, RING_CAP, 10000000.0f, 1e-6f, stream)) return rc;
        // Verify strided KV ring append matches contiguous ring append bit-for-bit.
        {
            const int32_t kv_dim = KH * D;
            std::vector<uint16_t> kv_packed(ctx0 * 2 * kv_dim);
            for (int t = 0; t < ctx0; ++t) {
                for (int c = 0; c < kv_dim; ++c) {
                    kv_packed[t * (2 * kv_dim) + c] = k_ctx[t * kv_dim + c];
                    kv_packed[t * (2 * kv_dim) + kv_dim + c] = v_ctx[t * kv_dim + c];
                }
            }
            Buffer<uint16_t> kvpd(kv_packed.size());
            Buffer<uint16_t> kring_s(kringd.count), vring_s(vringd.count);
            DF2_U(kvpd, kv_packed);
            if (int rc = qwen::check_cuda(cudaMemsetAsync(kring_s.ptr, 0, kring_s.count * 2, stream), dflash2, "memset kring_s")) return rc;
            if (int rc = qwen::check_cuda(cudaMemsetAsync(vring_s.ptr, 0, vring_s.count * 2, stream), dflash2, "memset vring_s")) return rc;
            if (int rc = qwen_dflash2_kv_ring_append_strided_bf16(
                    kvpd.ptr, 2 * kv_dim, kvpd.ptr + kv_dim, 2 * kv_dim,
                    nullptr, posd.ptr, seqd.ptr, slotd.ptr,
                    kring_s.ptr, vring_s.ptr, ctx0, KH, D, D, RING_CAP, 10000000.0f, 1e-6f, stream)) return rc;
            if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test strided ring sync")) return rc;
            std::vector<uint16_t> kr0, vr0, kr1, vr1;
            DF2_D(kringd, kr0); DF2_D(vringd, vr0);
            DF2_D(kring_s, kr1); DF2_D(vring_s, vr1);
            for (size_t i = 0; i < kr0.size(); ++i) {
                qwen_test::max_diff(trace.data(), 1, qwen_test::from_bf16(kr0[i]), qwen_test::from_bf16(kr1[i]));
                qwen_test::max_diff(trace.data(), 1, qwen_test::from_bf16(vr0[i]), qwen_test::from_bf16(vr1[i]));
            }
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        if (int rc = qwen_dflash2_block_attn_splitkv_bf16(
                qbd.ptr, kbd.ptr, vbd.ptr, kringd.ptr, vringd.ptr, prefd.ptr, nullptr, slotd.ptr, outd.ptr,
                BATCH, BLK, QH, KH, D, RING_CAP, WINDOW, 0, scale, nullptr, 0, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test attn sync")) return rc;

        std::vector<uint16_t> got_out;
        DF2_D(outd, got_out);

        for (int s = 0; s < BATCH; ++s) {
            const int plen = prefix_lens[s];
            const int gqa = QH / KH;
            for (int qr = 0; qr < BLK; ++qr) {
                const int q_pos = plen + qr;
                const int p_lo = std::max(0, std::max(plen - RING_CAP, q_pos - WINDOW));
                for (int qh = 0; qh < QH; ++qh) {
                    const int kh = qh / gqa;
                    const int q_off = ((s * BLK + qr) * QH + qh) * D;
                    std::vector<float> logits;
                    std::vector<const uint16_t*> v_ptrs;
                    for (int pos = p_lo; pos < plen; ++pos) {
                        const uint16_t* kp = &k_ctx[(pos * KH + kh) * D];
                        const uint16_t* vp = &v_ctx[(pos * KH + kh) * D];
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            dot += qwen_test::from_bf16(q_blk[q_off + d]) * qwen_test::from_bf16(kp[d]);
                        }
                        logits.push_back(dot * scale);
                        v_ptrs.push_back(vp);
                    }
                    for (int kb = 0; kb < BLK; ++kb) {
                        const uint16_t* kp = &k_blk[((s * BLK + kb) * KH + kh) * D];
                        const uint16_t* vp = &v_blk[((s * BLK + kb) * KH + kh) * D];
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            dot += qwen_test::from_bf16(q_blk[q_off + d]) * qwen_test::from_bf16(kp[d]);
                        }
                        logits.push_back(dot * scale);
                        v_ptrs.push_back(vp);
                    }
                    float m_max = -INFINITY;
                    for (float v : logits) m_max = std::max(m_max, v);
                    float denom = 0.0f;
                    std::vector<float> probs(logits.size());
                    for (size_t i = 0; i < logits.size(); ++i) {
                        probs[i] = std::exp(logits[i] - m_max);
                        denom += probs[i];
                    }
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (size_t i = 0; i < probs.size(); ++i) {
                            acc += (probs[i] / denom) * qwen_test::from_bf16(v_ptrs[i][d]);
                        }
                        const float exp_v = qwen_test::from_bf16(qwen_test::bf16(acc));
                        qwen_test::max_diff(trace.data(), 1, exp_v, qwen_test::from_bf16(got_out[q_off + d]));
                    }
                }
            }
        }

        // Test 3b: Causal block attention (is_causal = 1) + valid_starts ring floor.
        // seq 0: prefix_len = 40, valid_start = 28 (floors ring to [28..39], masking older ring entries [16..27]).
        // seq 1: prefix_len = 40, valid_start = -1 (skips ring entirely, causal block keys kb <= qr only).
        std::vector<int32_t> causal_prefs = {ctx0, ctx0};
        std::vector<int32_t> valid_starts = {28, -1};
        Buffer<int32_t> cprefd(causal_prefs.size()), vstartd(valid_starts.size());
        DF2_U(cprefd, causal_prefs);
        DF2_U(vstartd, valid_starts);
        if (int rc = qwen_dflash2_block_attn_splitkv_bf16(
                qbd.ptr, kbd.ptr, vbd.ptr, kringd.ptr, vringd.ptr,
                cprefd.ptr, vstartd.ptr, slotd.ptr, outd.ptr,
                BATCH, BLK, QH, KH, D, RING_CAP, WINDOW, 1, scale, nullptr, 0, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test causal attn sync")) return rc;

        std::vector<uint16_t> got_causal;
        DF2_D(outd, got_causal);

        for (int s = 0; s < BATCH; ++s) {
            const int plen = causal_prefs[s];
            const int vstart = valid_starts[s];
            const int gqa = QH / KH;
            for (int qr = 0; qr < BLK; ++qr) {
                const int q_pos = plen + qr;
                const int p_lo = std::max(0, std::max(plen - RING_CAP, std::max(q_pos - WINDOW, vstart)));
                for (int qh = 0; qh < QH; ++qh) {
                    const int kh = qh / gqa;
                    const int q_off = ((s * BLK + qr) * QH + qh) * D;
                    std::vector<float> logits;
                    std::vector<const uint16_t*> v_ptrs;
                    if (vstart >= 0 && vstart < plen) {
                        for (int pos = p_lo; pos < plen; ++pos) {
                            const uint16_t* kp = &k_ctx[(pos * KH + kh) * D];
                            const uint16_t* vp = &v_ctx[(pos * KH + kh) * D];
                            float dot = 0.0f;
                            for (int d = 0; d < D; ++d) {
                                dot += qwen_test::from_bf16(q_blk[q_off + d]) * qwen_test::from_bf16(kp[d]);
                            }
                            logits.push_back(dot * scale);
                            v_ptrs.push_back(vp);
                        }
                    }
                    for (int kb = 0; kb <= qr; ++kb) {
                        const uint16_t* kp = &k_blk[((s * BLK + kb) * KH + kh) * D];
                        const uint16_t* vp = &v_blk[((s * BLK + kb) * KH + kh) * D];
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            dot += qwen_test::from_bf16(q_blk[q_off + d]) * qwen_test::from_bf16(kp[d]);
                        }
                        logits.push_back(dot * scale);
                        v_ptrs.push_back(vp);
                    }
                    float m_max = -INFINITY;
                    for (float v : logits) m_max = std::max(m_max, v);
                    float denom = 0.0f;
                    std::vector<float> probs(logits.size());
                    for (size_t i = 0; i < logits.size(); ++i) {
                        probs[i] = std::exp(logits[i] - m_max);
                        denom += probs[i];
                    }
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (size_t i = 0; i < probs.size(); ++i) {
                            acc += (probs[i] / denom) * qwen_test::from_bf16(v_ptrs[i][d]);
                        }
                        const float exp_v = qwen_test::from_bf16(qwen_test::bf16(acc));
                        qwen_test::max_diff(trace.data(), 1, exp_v, qwen_test::from_bf16(got_causal[q_off + d]));
                    }
                }
            }
        }

        // Test 3c: Full 2048-token ring (num_splits = 64, SM80+ BF16 TC path)
        // verifying BOTH is_causal = 0 and is_causal = 1 against exact CPU reference.
        {
            constexpr int32_t B2K = 1, RING2K = 2048, WIN2K = 2048;
            std::vector<uint16_t> k2k(RING2K * KH * D), v2k(RING2K * KH * D);
            std::vector<int32_t> pos2k(RING2K);
            for (int i = 0; i < RING2K; ++i) pos2k[i] = i;
            for (size_t i = 0; i < k2k.size(); ++i) {
                k2k[i] = qwen_test::bf16((static_cast<int>((i * 17 + 3) % 13) - 6) * 0.03125f);
                v2k[i] = qwen_test::bf16((static_cast<int>((i * 11 + 5) % 11) - 5) * 0.03125f);
            }
            std::vector<uint16_t> q2k(B2K * BLK * QH * D);
            std::vector<uint16_t> kb2k(B2K * BLK * KH * D), vb2k(B2K * BLK * KH * D);
            for (size_t i = 0; i < q2k.size(); ++i) {
                q2k[i] = qwen_test::bf16((static_cast<int>((i * 7 + 1) % 9) - 4) * 0.03125f);
            }
            for (size_t i = 0; i < kb2k.size(); ++i) {
                kb2k[i] = qwen_test::bf16((static_cast<int>((i * 13 + 2) % 9) - 4) * 0.03125f);
                vb2k[i] = qwen_test::bf16((static_cast<int>((i * 19 + 4) % 11) - 5) * 0.03125f);
            }
            std::vector<int32_t> pref2k = {RING2K};

            Buffer<uint16_t> k2k_d(k2k.size()), v2k_d(v2k.size());
            Buffer<uint16_t> kring2k_d(k2k.size()), vring2k_d(v2k.size());
            Buffer<uint16_t> q2k_d(q2k.size()), kb2k_d(kb2k.size()), vb2k_d(vb2k.size()), out2k_d(q2k.size());
            Buffer<int32_t> pos2k_d(pos2k.size()), pref2k_d(pref2k.size());
            DF2_U(k2k_d, k2k); DF2_U(v2k_d, v2k);
            DF2_U(q2k_d, q2k); DF2_U(kb2k_d, kb2k); DF2_U(vb2k_d, vb2k);
            DF2_U(pos2k_d, pos2k); DF2_U(pref2k_d, pref2k);

            if (int rc = qwen_dflash2_kv_ring_append_bf16(
                    k2k_d.ptr, v2k_d.ptr, nullptr, pos2k_d.ptr, nullptr, nullptr,
                    kring2k_d.ptr, vring2k_d.ptr, RING2K, KH, D, D, RING2K, 10000000.0f, 1e-6f, stream)) return rc;

            for (int causal_mode = 0; causal_mode <= 1; ++causal_mode) {
                if (int rc = qwen_dflash2_block_attn_splitkv_bf16(
                        q2k_d.ptr, kb2k_d.ptr, vb2k_d.ptr, kring2k_d.ptr, vring2k_d.ptr,
                        pref2k_d.ptr, nullptr, nullptr, out2k_d.ptr,
                        B2K, BLK, QH, KH, D, RING2K, WIN2K, causal_mode, scale, nullptr, 0, stream)) return rc;
                if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test 2k attn sync")) return rc;

                std::vector<uint16_t> got2k;
                DF2_D(out2k_d, got2k);

                const int gqa = QH / KH;
                float max_err_2k = 0.0f;
                for (int qr = 0; qr < BLK; ++qr) {
                    const int q_pos = RING2K + qr;
                    const int p_lo = std::max(0, std::max(RING2K - RING2K, q_pos - WIN2K));
                    const int kb_end = causal_mode ? (qr + 1) : BLK;
                    for (int qh = 0; qh < QH; ++qh) {
                        const int kh = qh / gqa;
                        const int q_off = (qr * QH + qh) * D;
                        float qf[D];
                        for (int d = 0; d < D; ++d) qf[d] = qwen_test::from_bf16(q2k[q_off + d]);
                        std::vector<float> logits;
                        logits.reserve(RING2K + BLK);
                        float m_max = -INFINITY;
                        for (int pos = p_lo; pos < RING2K; ++pos) {
                            const uint16_t* kp = &k2k[(pos * KH + kh) * D];
                            float dot = 0.0f;
                            for (int d = 0; d < D; ++d) dot += qf[d] * qwen_test::from_bf16(kp[d]);
                            const float sc = dot * scale;
                            logits.push_back(sc);
                            if (sc > m_max) m_max = sc;
                        }
                        for (int kb = 0; kb < kb_end; ++kb) {
                            const uint16_t* kp = &kb2k[(kb * KH + kh) * D];
                            float dot = 0.0f;
                            for (int d = 0; d < D; ++d) dot += qf[d] * qwen_test::from_bf16(kp[d]);
                            const float sc = dot * scale;
                            logits.push_back(sc);
                            if (sc > m_max) m_max = sc;
                        }
                        float denom = 0.0f;
                        for (float& lv : logits) {
                            lv = std::exp(lv - m_max);
                            denom += lv;
                        }
                        const float inv_denom = 1.0f / denom;
                        float out_acc[D];
                        for (int d = 0; d < D; ++d) out_acc[d] = 0.0f;
                        size_t li = 0;
                        for (int pos = p_lo; pos < RING2K; ++pos, ++li) {
                            const float w = logits[li] * inv_denom;
                            const uint16_t* vp = &v2k[(pos * KH + kh) * D];
                            for (int d = 0; d < D; ++d) out_acc[d] += w * qwen_test::from_bf16(vp[d]);
                        }
                        for (int kb = 0; kb < kb_end; ++kb, ++li) {
                            const float w = logits[li] * inv_denom;
                            const uint16_t* vp = &vb2k[(kb * KH + kh) * D];
                            for (int d = 0; d < D; ++d) out_acc[d] += w * qwen_test::from_bf16(vp[d]);
                        }
                        for (int d = 0; d < D; ++d) {
                            const float exp_v = qwen_test::from_bf16(qwen_test::bf16(out_acc[d]));
                            const float got_v = qwen_test::from_bf16(got2k[q_off + d]);
                            const float err = std::fabs(exp_v - got_v);
                            if (err > max_err_2k) max_err_2k = err;
                            qwen_test::max_diff(trace.data(), 1, exp_v, got_v);
                        }
                    }
                }
                if (max_err_2k > 0.004f) {
                    char msg[256];
                    std::snprintf(
                        msg, sizeof(msg),
                        "self-test 3c (ring_valid_len=2048, is_causal=%d) max_err=%.6f > 0.004",
                        causal_mode, max_err_2k);
                    return qwen::set_error(dflash2, msg, QWEN_CUDA_INTERNAL);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Test 4: BF16 GEMM (Small-M TC m8_tc BN=8/16/32 + M=48 TC 64x64x32 path)
    // -----------------------------------------------------------------------
    {
        auto run_gemm_case = [&](int32_t M, int32_t N, int32_t K, bool with_bias) -> int32_t {
            const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
            const size_t w_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
            std::vector<uint16_t> x(x_elems), w(w_elems), bias(N);
            for (size_t i = 0; i < x_elems; ++i) x[i] = qwen_test::bf16((static_cast<int>((i * 3) % 7) - 3) * 0.03125f);
            for (size_t i = 0; i < w_elems; ++i) w[i] = qwen_test::bf16((static_cast<int>((i * 5) % 9) - 4) * 0.03125f);
            for (int i = 0; i < N; ++i) bias[i] = qwen_test::bf16(((i % 5) - 2) * 0.03125f);

            Buffer<uint16_t> xd(x.size()), wd(w.size()), bd(bias.size()), od(static_cast<size_t>(M) * N);
            DF2_U(xd, x); DF2_U(wd, w); DF2_U(bd, bias);
            const uint16_t* bias_ptr = with_bias ? bd.ptr : nullptr;
            if (int rc = qwen_dflash2_gemm_bf16_nt(xd.ptr, wd.ptr, bias_ptr, od.ptr, M, N, K, stream)) return rc;
            if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test gemm sync")) return rc;
            std::vector<uint16_t> got;
            DF2_D(od, got);
            for (int r = 0; r < M; ++r) {
                for (int c = 0; c < N; ++c) {
                    float acc = with_bias ? qwen_test::from_bf16(bias[c]) : 0.0f;
                    const size_t xr = static_cast<size_t>(r) * K;
                    const size_t wc = static_cast<size_t>(c) * K;
                    for (int kk = 0; kk < K; ++kk) {
                        acc += qwen_test::from_bf16(x[xr + kk]) * qwen_test::from_bf16(w[wc + kk]);
                    }
                    const float exp_v = qwen_test::from_bf16(qwen_test::bf16(acc));
                    qwen_test::max_diff(trace.data(), 2, exp_v, qwen_test::from_bf16(got[static_cast<size_t>(r) * N + c]));
                }
            }
            return QWEN_CUDA_OK;
        };
        if (int rc = run_gemm_case(8, 96, 128, true)) return rc;
        if (int rc = run_gemm_case(7, 256, 2048, false)) return rc;
        if (int rc = run_gemm_case(8, 2048, 2048, true)) return rc;
        if (int rc = run_gemm_case(7, 2048, 10240, true)) return rc;
        if (int rc = run_gemm_case(8, 2080, 128, false)) return rc;
        if (int rc = run_gemm_case(48, 80, 96, true)) return rc;
    }

    // -----------------------------------------------------------------------
    // Test 4b: NVFP4 Weight Quantize + NVFP4 GEMM (M=8, N=2048, K=2048 + chunked M=40)
    // -----------------------------------------------------------------------
    {
        auto run_nvfp4_gemm_case = [&](int32_t M, int32_t N, int32_t K) -> int32_t {
            const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
            const size_t w_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
            std::vector<uint16_t> x(x_elems), w(w_elems);
            uint32_t rng = 0x12345678u ^ static_cast<uint32_t>(M * 997 + N * 31);
            auto next_unit = [&]() -> float {
                rng = rng * 1664525u + 1013904223u;
                // Sum of two uniforms -> bell-shaped distribution in [-0.5, 0.5]
                const float u0 = static_cast<float>((rng >> 8) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
                rng = rng * 1664525u + 1013904223u;
                const float u1 = static_cast<float>((rng >> 8) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
                return 0.5f * (u0 + u1);
            };
            for (size_t i = 0; i < x_elems; ++i) x[i] = qwen_test::bf16(next_unit());
            for (size_t i = 0; i < w_elems; ++i) w[i] = qwen_test::bf16(next_unit());

            Buffer<uint16_t> xd(x_elems), wd(w_elems);
            Buffer<uint8_t> w_fp4(static_cast<size_t>(N) * static_cast<size_t>(K / 2));
            Buffer<uint8_t> w_bs(static_cast<size_t>(N) * static_cast<size_t>(K / 16));
            Buffer<float> w_gs(static_cast<size_t>(N));
            Buffer<uint16_t> od_nvfp4(static_cast<size_t>(M) * static_cast<size_t>(N));
            Buffer<uint16_t> od_ref(static_cast<size_t>(M) * static_cast<size_t>(N));
            DF2_U(xd, x);
            DF2_U(wd, w);

            if (int rc = qwen_dflash2_quantize_bf16_to_nvfp4(
                    wd.ptr, w_fp4.ptr, w_bs.ptr, w_gs.ptr, N, K, stream)) return rc;
            if (int rc = qwen_dflash2_gemm_nvfp4_nt(
                    xd.ptr, w_fp4.ptr, w_bs.ptr, w_gs.ptr, od_nvfp4.ptr, M, N, K, stream)) return rc;
            if (int rc = qwen_dflash2_gemm_bf16_nt(
                    xd.ptr, wd.ptr, nullptr, od_ref.ptr, M, N, K, stream)) return rc;
            if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test nvfp4 gemm sync")) return rc;

            std::vector<uint16_t> got_nvfp4, ref_bf16;
            DF2_D(od_nvfp4, got_nvfp4);
            DF2_D(od_ref, ref_bf16);

            double err_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
            for (size_t i = 0; i < got_nvfp4.size(); ++i) {
                const double g = static_cast<double>(qwen_test::from_bf16(got_nvfp4[i]));
                const double r = static_cast<double>(qwen_test::from_bf16(ref_bf16[i]));
                const double d = g - r;
                err_sq += d * d;
                ref_sq += r * r;
                got_sq += g * g;
                dot += g * r;
            }
            const double rel_err = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : 0.0;
            const double cos_sim = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / std::sqrt(ref_sq * got_sq)) : 0.0;
            if (!(rel_err <= 0.105) || !(cos_sim >= 0.994)) {
                char msg[256];
                std::snprintf(
                    msg, sizeof(msg),
                    "self-test 4b NVFP4 GEMM (M=%d,N=%d,K=%d) failed: rel_err=%.5f (limit 0.105), cos_sim=%.6f (limit 0.994)",
                    M, N, K, rel_err, cos_sim);
                return qwen::set_error(dflash2, msg, QWEN_CUDA_INTERNAL);
            }
            return QWEN_CUDA_OK;
        };
        if (int rc = run_nvfp4_gemm_case(8, 2048, 2048)) return rc;
        if (int rc = run_nvfp4_gemm_case(40, 256, 256)) return rc;
    }

    // -----------------------------------------------------------------------
    // Test 5: Fused NVFP4 lm_head Top-16 (M=7, V=512, K=128)
    // -----------------------------------------------------------------------
    {
        constexpr int32_t M = 7, V = 512, K = 128;
        std::vector<uint16_t> x(M * K), w(V * K);
        for (int i = 0; i < M * K; ++i) x[i] = qwen_test::bf16(((i * 7) % 5 - 2) * 0.25f);
        static constexpr float kE2m1Vals[8] = {-6.0f, -3.0f, -1.5f, -0.5f, 0.5f, 1.5f, 3.0f, 6.0f};
        static constexpr float kRowSteps[3] = {0.0625f, 0.125f, 0.25f};
        for (int r = 0; r < V; ++r) {
            const float step = kRowSteps[r % 3];
            for (int c = 0; c < K; ++c) {
                // First elem of each 16-block hits max magnitude 6*step -> block_scale=448,
                // s_q=step (exact power of 2), and every weight is exact in E2M1/FP16/BF16/FP32.
                const float e = ((c & 15) == 0)
                    ? (((r + (c >> 4)) & 1) ? 6.0f : -6.0f)
                    : kE2m1Vals[(r * 13 + c * 5) & 7];
                w[r * K + c] = qwen_test::bf16(e * step);
            }
        }
        Buffer<uint16_t> xd(x.size()), wd(w.size()), wdq_d(w.size());
        Buffer<uint8_t> wfp4_d(static_cast<size_t>(V) * (K / 2)), wbs_d(static_cast<size_t>(V) * (K / 16));
        Buffer<float> wgs_d(V), out_vals_d(M * 16);
        Buffer<int32_t> out_ids_d(M * 16);
        DF2_U(xd, x); DF2_U(wd, w);

        qwen::dense_nvfp4::quantize_bf16_to_nvfp4_kernel<<<V, 256, 0, stream>>>(
            wd.ptr, wfp4_d.ptr, wbs_d.ptr, wgs_d.ptr, V, K);
        if (int rc = qwen::check_launch(dflash2, "quantize_bf16_to_nvfp4_kernel")) return rc;
        qwen::dense_nvfp4::dequant_nvfp4_to_bf16_kernel<<<64, 256, 0, stream>>>(
            wfp4_d.ptr, wbs_d.ptr, wgs_d.ptr, wdq_d.ptr, 0, V, K);
        if (int rc = qwen::check_launch(dflash2, "dequant_nvfp4_to_bf16_kernel")) return rc;

        if (int rc = qwen_dflash2_lm_head_nvfp4_topk16(
                xd.ptr, wfp4_d.ptr, wbs_d.ptr, wgs_d.ptr,
                out_ids_d.ptr, out_vals_d.ptr, M, V, K, nullptr, 0, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test nvfp4 topk sync")) return rc;

        std::vector<uint16_t> w_deq;
        std::vector<int32_t> got_ids;
        std::vector<float> got_vals;
        DF2_D(wdq_d, w_deq); DF2_D(out_ids_d, got_ids); DF2_D(out_vals_d, got_vals);

        for (int r = 0; r < M; ++r) {
            std::vector<std::pair<float, int32_t>> ref(V);
            for (int v = 0; v < V; ++v) {
                float acc = 0.0f;
                for (int c = 0; c < K; ++c) {
                    acc += qwen_test::from_bf16(x[r * K + c]) * qwen_test::from_bf16(w_deq[v * K + c]);
                }
                ref[v] = {acc, v};
            }
            std::partial_sort(
                ref.begin(), ref.begin() + 16, ref.end(),
                [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
            for (int k = 0; k < 16; ++k) {
                qwen_test::max_diff(trace.data(), 3, ref[k].first, got_vals[r * 16 + k]);
                // Verify each GPU-returned ID's logit matches the k-th reference logit within tolerance.
                const int32_t gid = got_ids[r * 16 + k];
                if (gid < 0 || gid >= V) {
                    trace[3] = std::max(trace[3], 1.0f);
                } else if (gid != ref[k].second && std::fabs(ref[k].first - got_vals[r * 16 + k]) > 1e-3f) {
                    trace[3] = std::max(trace[3], 1.0f);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Test 5b: Fused NVFP4 lm_head Argmax & Top-16 at full K=2048 (M=7, V=512, K=2048)
    // -----------------------------------------------------------------------
    {
        constexpr int32_t M = 7, V = 512, K = 2048;
        std::vector<uint16_t> x(static_cast<size_t>(M) * K), w(static_cast<size_t>(V) * K);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = qwen_test::bf16(((static_cast<int>((i * 7) % 5) - 2)) * 0.25f);
        }
        static constexpr float kE2m1Vals[8] = {-6.0f, -3.0f, -1.5f, -0.5f, 0.5f, 1.5f, 3.0f, 6.0f};
        static constexpr float kRowSteps[3] = {0.0625f, 0.125f, 0.25f};
        for (int r = 0; r < V; ++r) {
            const float step = kRowSteps[r % 3];
            for (int c = 0; c < K; ++c) {
                const float e = ((c & 15) == 0)
                    ? (((r + (c >> 4)) & 1) ? 6.0f : -6.0f)
                    : kE2m1Vals[(r * 13 + c * 5) & 7];
                w[static_cast<size_t>(r) * K + c] = qwen_test::bf16(e * step);
            }
        }
        Buffer<uint16_t> xd(x.size()), wd(w.size()), wdq_d(w.size());
        Buffer<uint8_t> wfp4_d(static_cast<size_t>(V) * (K / 2)), wbs_d(static_cast<size_t>(V) * (K / 16));
        Buffer<float> wgs_d(V), topk_vals_d(M * 16);
        Buffer<int32_t> topk_ids_d(M * 16), argmax_ids_d(M);
        DF2_U(xd, x); DF2_U(wd, w);

        qwen::dense_nvfp4::quantize_bf16_to_nvfp4_kernel<<<V, 256, 0, stream>>>(
            wd.ptr, wfp4_d.ptr, wbs_d.ptr, wgs_d.ptr, V, K);
        if (int rc = qwen::check_launch(dflash2, "quantize_bf16_to_nvfp4_kernel(2048)")) return rc;
        qwen::dense_nvfp4::dequant_nvfp4_to_bf16_kernel<<<64, 256, 0, stream>>>(
            wfp4_d.ptr, wbs_d.ptr, wgs_d.ptr, wdq_d.ptr, 0, V, K);
        if (int rc = qwen::check_launch(dflash2, "dequant_nvfp4_to_bf16_kernel(2048)")) return rc;

        if (int rc = qwen_dflash2_lm_head_nvfp4_topk16(
                xd.ptr, wfp4_d.ptr, wbs_d.ptr, wgs_d.ptr,
                topk_ids_d.ptr, topk_vals_d.ptr, M, V, K, nullptr, 0, stream)) return rc;
        if (int rc = qwen_dflash2_lm_head_nvfp4_argmax(
                xd.ptr, wfp4_d.ptr, wbs_d.ptr, wgs_d.ptr,
                argmax_ids_d.ptr, M, V, K, nullptr, 0, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test nvfp4 argmax sync")) return rc;

        std::vector<uint16_t> w_deq;
        std::vector<int32_t> got_topk_ids, got_argmax_ids;
        std::vector<float> got_topk_vals;
        DF2_D(wdq_d, w_deq);
        DF2_D(topk_ids_d, got_topk_ids);
        DF2_D(topk_vals_d, got_topk_vals);
        DF2_D(argmax_ids_d, got_argmax_ids);

        for (int r = 0; r < M; ++r) {
            std::vector<std::pair<float, int32_t>> ref(V);
            for (int v = 0; v < V; ++v) {
                float acc = 0.0f;
                const size_t xr = static_cast<size_t>(r) * K;
                const size_t wv = static_cast<size_t>(v) * K;
                for (int c = 0; c < K; ++c) {
                    acc += qwen_test::from_bf16(x[xr + c]) * qwen_test::from_bf16(w_deq[wv + c]);
                }
                ref[v] = {acc, v};
            }
            std::partial_sort(
                ref.begin(), ref.begin() + 16, ref.end(),
                [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
            for (int k = 0; k < 16; ++k) {
                qwen_test::max_diff(trace.data(), 3, ref[k].first, got_topk_vals[r * 16 + k]);
                const int32_t gid = got_topk_ids[r * 16 + k];
                if (gid < 0 || gid >= V) {
                    trace[3] = std::max(trace[3], 1.0f);
                } else if (gid != ref[k].second && std::fabs(ref[k].first - got_topk_vals[r * 16 + k]) > 1e-3f) {
                    trace[3] = std::max(trace[3], 1.0f);
                }
            }
            const int32_t aid = got_argmax_ids[r];
            if (aid < 0 || aid >= V || aid != got_topk_ids[r * 16]) {
                trace[3] = std::max(trace[3], 1.0f);
            } else if (aid != ref[0].second) {
                // Verify exact CPU logit of GPU argmax matches ref[0] within tolerance.
                float aid_logit = 0.0f;
                for (int c = 0; c < K; ++c) {
                    aid_logit += qwen_test::from_bf16(x[static_cast<size_t>(r) * K + c]) *
                                 qwen_test::from_bf16(w_deq[static_cast<size_t>(aid) * K + c]);
                }
                if (std::fabs(ref[0].first - aid_logit) > 1e-3f) {
                    trace[3] = std::max(trace[3], 1.0f);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Test 5c: Fused NVFP4 lm_head Top-16 M=14 (c=2 m16 FP16-TC path, V=512, K=2048)
    // -----------------------------------------------------------------------
    {
        constexpr int32_t M = 14, V = 512, K = 2048;
        std::vector<uint16_t> x(static_cast<size_t>(M) * K), w(static_cast<size_t>(V) * K);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = qwen_test::bf16(((static_cast<int>((i * 11) % 5) - 2)) * 0.25f);
        }
        static constexpr float kE2m1Vals[8] = {-6.0f, -3.0f, -1.5f, -0.5f, 0.5f, 1.5f, 3.0f, 6.0f};
        static constexpr float kRowSteps[3] = {0.0625f, 0.125f, 0.25f};
        for (int r = 0; r < V; ++r) {
            const float step = kRowSteps[r % 3];
            for (int c = 0; c < K; ++c) {
                const float e = ((c & 15) == 0)
                    ? (((r + (c >> 4)) & 1) ? 6.0f : -6.0f)
                    : kE2m1Vals[(r * 13 + c * 5) & 7];
                w[static_cast<size_t>(r) * K + c] = qwen_test::bf16(e * step);
            }
        }
        Buffer<uint16_t> xd(x.size()), wd(w.size()), wdq_d(w.size());
        Buffer<uint8_t> wfp4_d(static_cast<size_t>(V) * (K / 2)), wbs_d(static_cast<size_t>(V) * (K / 16));
        Buffer<float> wgs_d(V), topk_vals_d(M * 16);
        Buffer<int32_t> topk_ids_d(M * 16);
        DF2_U(xd, x); DF2_U(wd, w);

        qwen::dense_nvfp4::quantize_bf16_to_nvfp4_kernel<<<V, 256, 0, stream>>>(
            wd.ptr, wfp4_d.ptr, wbs_d.ptr, wgs_d.ptr, V, K);
        if (int rc = qwen::check_launch(dflash2, "quantize_bf16_to_nvfp4_kernel(m14)")) return rc;
        qwen::dense_nvfp4::dequant_nvfp4_to_bf16_kernel<<<64, 256, 0, stream>>>(
            wfp4_d.ptr, wbs_d.ptr, wgs_d.ptr, wdq_d.ptr, 0, V, K);
        if (int rc = qwen::check_launch(dflash2, "dequant_nvfp4_to_bf16_kernel(m14)")) return rc;

        if (int rc = qwen_dflash2_lm_head_nvfp4_topk16(
                xd.ptr, wfp4_d.ptr, wbs_d.ptr, wgs_d.ptr,
                topk_ids_d.ptr, topk_vals_d.ptr, M, V, K, nullptr, 0, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test nvfp4 m14 sync")) return rc;

        std::vector<uint16_t> w_deq;
        std::vector<int32_t> got_topk_ids;
        std::vector<float> got_topk_vals;
        DF2_D(wdq_d, w_deq);
        DF2_D(topk_ids_d, got_topk_ids);
        DF2_D(topk_vals_d, got_topk_vals);

        for (int r = 0; r < M; ++r) {
            std::vector<std::pair<float, int32_t>> ref(V);
            for (int v = 0; v < V; ++v) {
                float acc = 0.0f;
                const size_t xr = static_cast<size_t>(r) * K;
                const size_t wv = static_cast<size_t>(v) * K;
                for (int c = 0; c < K; ++c) {
                    acc += qwen_test::from_bf16(x[xr + c]) * qwen_test::from_bf16(w_deq[wv + c]);
                }
                ref[v] = {acc, v};
            }
            std::partial_sort(
                ref.begin(), ref.begin() + 16, ref.end(),
                [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
            for (int k = 0; k < 16; ++k) {
                qwen_test::max_diff(trace.data(), 3, ref[k].first, got_topk_vals[r * 16 + k]);
                const int32_t gid = got_topk_ids[r * 16 + k];
                if (gid < 0 || gid >= V) {
                    trace[3] = std::max(trace[3], 1.0f);
                } else if (gid != ref[k].second && std::fabs(ref[k].first - got_topk_vals[r * 16 + k]) > 1e-3f) {
                    trace[3] = std::max(trace[3], 1.0f);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Test 6: CandidateSelector Greedy Lattice Walk (batch=2, slots=7, top_k=16, rank=256)
    // -----------------------------------------------------------------------
    {
        constexpr int32_t B = 2, SLOTS = 7, TOPK = 16, RANK = 256, VOCAB = 128;
        std::vector<int32_t> cids(B * SLOTS * TOPK), anchors = {3, 17};
        std::vector<float> unary(B * SLOTS * TOPK);
        std::vector<uint16_t> hproj(B * SLOTS * RANK), pred(VOCAB * RANK), succ(VOCAB * RANK);

        for (int i = 0; i < static_cast<int>(cids.size()); ++i) {
            cids[i] = (i * 19 + 5) % VOCAB;
            unary[i] = ((i * 7) % 13 - 6) * 0.25f;
        }
        for (int i = 0; i < static_cast<int>(hproj.size()); ++i) {
            hproj[i] = qwen_test::bf16(((i * 3) % 7 - 3) * 0.0625f);
        }
        for (int i = 0; i < static_cast<int>(pred.size()); ++i) {
            pred[i] = qwen_test::bf16(((i * 5) % 9 - 4) * 0.0625f);
            succ[i] = qwen_test::bf16(((i * 11) % 7 - 3) * 0.0625f);
        }

        Buffer<int32_t> cids_d(cids.size()), anc_d(anchors.size()), out_d(B * SLOTS);
        Buffer<float> unary_d(unary.size()), sc_d(B * SLOTS);
        Buffer<uint16_t> h_d(hproj.size()), pred_d(pred.size()), succ_d(succ.size());
        DF2_U(cids_d, cids); DF2_U(anc_d, anchors); DF2_U(unary_d, unary);
        DF2_U(h_d, hproj); DF2_U(pred_d, pred); DF2_U(succ_d, succ);

        if (int rc = qwen_dflash2_selector_walk(
                cids_d.ptr, unary_d.ptr, h_d.ptr, pred_d.ptr, succ_d.ptr,
                anc_d.ptr, out_d.ptr, sc_d.ptr, B, SLOTS, TOPK, RANK, VOCAB, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test selector sync")) return rc;

        std::vector<int32_t> got_draft;
        std::vector<float> got_scores;
        DF2_D(out_d, got_draft); DF2_D(sc_d, got_scores);

        for (int b = 0; b < B; ++b) {
            int32_t prev = anchors[b];
            for (int slot = 0; slot < SLOTS; ++slot) {
                float best_sc = -INFINITY;
                int32_t best_c = 0;
                for (int c = 0; c < TOPK; ++c) {
                    const int32_t cand = cids[(b * SLOTS + slot) * TOPK + c];
                    float edge = 0.0f;
                    for (int r = 0; r < RANK; ++r) {
                        const float p = qwen_test::from_bf16(pred[prev * RANK + r]);
                        const float h = qwen_test::from_bf16(hproj[(b * SLOTS + slot) * RANK + r]);
                        const float s = qwen_test::from_bf16(succ[cand * RANK + r]);
                        edge += (p * h) * s;
                    }
                    const float sc = unary[(b * SLOTS + slot) * TOPK + c] + edge;
                    if (c == 0 || sc > best_sc) {
                        best_sc = sc;
                        best_c = c;
                    }
                }
                const int32_t exp_tok = cids[(b * SLOTS + slot) * TOPK + best_c];
                if (got_draft[b * SLOTS + slot] != exp_tok) {
                    trace[3] = std::max(trace[3], 1.0f);
                }
                qwen_test::max_diff(trace.data(), 3, best_sc, got_scores[b * SLOTS + slot]);
                prev = exp_tok;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Test 7: copy_aux_slot_bf16 & gather_bf16_rows
    // -----------------------------------------------------------------------
    {
        constexpr int32_t T = 4, H = 32, SLOTS = 5, VOCAB = 16;
        std::vector<uint16_t> src(T * H), dst(T * SLOTS * H, 0u);
        for (int i = 0; i < T * H; ++i) src[i] = qwen_test::bf16(((i * 7) % 11 - 5) * 0.125f);
        Buffer<uint16_t> src_d(src.size()), dst_d(dst.size());
        DF2_U(src_d, src);
        DF2_U(dst_d, dst);
        if (int rc = qwen_dflash2_copy_aux_slot_bf16(src_d.ptr, dst_d.ptr, T, H, SLOTS, 3, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test copy_aux sync")) return rc;
        std::vector<uint16_t> got_aux;
        DF2_D(dst_d, got_aux);
        for (int t = 0; t < T; ++t) {
            for (int sl = 0; sl < SLOTS; ++sl) {
                for (int d = 0; d < H; ++d) {
                    const uint16_t exp_u16 = (sl == 3) ? src[t * H + d] : 0u;
                    const uint16_t got_u16 = got_aux[(t * SLOTS + sl) * H + d];
                    if (got_u16 != exp_u16) trace[0] = std::max(trace[0], 1.0f);
                }
            }
        }

        std::vector<uint16_t> tbl(VOCAB * H);
        for (int i = 0; i < VOCAB * H; ++i) tbl[i] = qwen_test::bf16(((i * 5) % 13 - 6) * 0.0625f);
        std::vector<int32_t> tids = {11, 0, 15, 4};
        Buffer<uint16_t> tbl_d(tbl.size()), gather_d(T * H);
        Buffer<int32_t> tids_d(tids.size());
        DF2_U(tbl_d, tbl); DF2_U(tids_d, tids);
        if (int rc = qwen_dflash2_gather_bf16_rows(tbl_d.ptr, tids_d.ptr, gather_d.ptr, T, H, VOCAB, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test gather sync")) return rc;
        std::vector<uint16_t> got_g;
        DF2_D(gather_d, got_g);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < H; ++d) {
                if (got_g[t * H + d] != tbl[tids[t] * H + d]) trace[0] = std::max(trace[0], 1.0f);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Test 8: conv1d_verify_bf16 + commit_indexed_state vs sequential 1-tok CPU
    // -----------------------------------------------------------------------
    {
        constexpr int32_t B = 2, BLK = 8, CH = 64, KS = 4, SLEN = KS - 1, NUM_SLOTS = 3;
        std::vector<uint16_t> x(B * BLK * CH), w(CH * KS);
        std::vector<float> state_init(NUM_SLOTS * SLEN * CH);
        std::vector<int32_t> sidx = {2, 0}, acc = {3, 7};
        for (int i = 0; i < B * BLK * CH; ++i) x[i] = qwen_test::bf16(((i * 7) % 11 - 5) * 0.125f);
        for (int i = 0; i < CH * KS; ++i) w[i] = qwen_test::bf16(((i * 5) % 9 - 4) * 0.125f);
        for (int i = 0; i < NUM_SLOTS * SLEN * CH; ++i) state_init[i] = ((i * 3) % 7 - 3) * 0.1f;

        Buffer<uint16_t> x_d(x.size()), w_d(w.size()), out_d(B * BLK * CH);
        Buffer<float> st_d(state_init.size()), ckpt_d(B * BLK * SLEN * CH);
        Buffer<int32_t> sidx_d(sidx.size()), acc_d(acc.size());
        DF2_U(x_d, x); DF2_U(w_d, w); DF2_U(st_d, state_init); DF2_U(sidx_d, sidx); DF2_U(acc_d, acc);

        if (int rc = qwen_dflash2_conv1d_verify_bf16(
                x_d.ptr, w_d.ptr, st_d.ptr, sidx_d.ptr, out_d.ptr, ckpt_d.ptr,
                B, BLK, CH, KS, stream)) return rc;
        if (int rc = qwen_dflash2_commit_indexed_state(
                ckpt_d.ptr, st_d.ptr, sidx_d.ptr, acc_d.ptr,
                B, BLK, static_cast<int64_t>(SLEN) * CH * sizeof(float), stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test conv1d verify sync")) return rc;

        std::vector<uint16_t> got_out;
        std::vector<float> got_st;
        DF2_D(out_d, got_out); DF2_D(st_d, got_st);

        std::vector<float> ref_st = state_init;
        for (int s = 0; s < B; ++s) {
            const int32_t slot = sidx[s];
            std::vector<float> saved_acc(SLEN * CH, 0.0f);
            for (int t = 0; t < BLK; ++t) {
                const int tok = s * BLK + t;
                for (int c = 0; c < CH; ++c) {
                    float* h = ref_st.data() + slot * SLEN * CH + c;
                    const float xv = qwen_test::from_bf16(x[tok * CH + c]);
                    float sum = h[0] * qwen_test::from_bf16(w[c * KS + 0])
                              + h[CH] * qwen_test::from_bf16(w[c * KS + 1])
                              + h[2 * CH] * qwen_test::from_bf16(w[c * KS + 2])
                              + xv * qwen_test::from_bf16(w[c * KS + 3]);
                    const float silu_v = sum / (1.0f + std::exp(-sum));
                    const float exp_y = qwen_test::from_bf16(qwen_test::bf16(silu_v));
                    qwen_test::max_diff(trace.data(), 1, exp_y, qwen_test::from_bf16(got_out[tok * CH + c]));
                    h[0] = h[CH];
                    h[CH] = h[2 * CH];
                    h[2 * CH] = xv;
                    if (t == acc[s]) {
                        saved_acc[0 * CH + c] = h[0];
                        saved_acc[1 * CH + c] = h[CH];
                        saved_acc[2 * CH + c] = h[2 * CH];
                    }
                }
            }
            for (int i = 0; i < SLEN * CH; ++i) {
                ref_st[slot * SLEN * CH + i] = saved_acc[i];
            }
        }
        for (size_t i = 0; i < ref_st.size(); ++i) {
            qwen_test::max_diff(trace.data(), 1, ref_st[i], got_st[i]);
        }
    }

    // -----------------------------------------------------------------------
    // Test 9: gdn_verify_split8 (FP32 & BF16) + commit_indexed_state vs 1-tok CPU
    // -----------------------------------------------------------------------
    {
        auto run_gdn_case = [&](bool bf16_state) -> int32_t {
            constexpr int32_t B = 2, BLK = 8, QKH = 2, VH = 4, KD = 128, VD = 128, NUM_SLOTS = 3;
            constexpr float EPS = 1e-6f;
            std::vector<uint16_t> q(B * BLK * QKH * KD), k(B * BLK * QKH * KD);
            std::vector<uint16_t> v(B * BLK * VH * VD), z(B * BLK * VH * VD);
            std::vector<uint16_t> a(B * BLK * VH), b(B * BLK * VH);
            std::vector<uint16_t> a_log(VH), dt_bias(VH), nw(VD);
            std::vector<int32_t> sidx = {2, 0}, acc = {4, 7};

            for (size_t i = 0; i < q.size(); ++i) {
                q[i] = qwen_test::bf16((static_cast<int>((i * 7) % 11) - 5) * 0.0625f);
                k[i] = qwen_test::bf16((static_cast<int>((i * 5) % 13) - 6) * 0.0625f);
            }
            for (size_t i = 0; i < v.size(); ++i) {
                v[i] = qwen_test::bf16((static_cast<int>((i * 3) % 9) - 4) * 0.0625f);
                z[i] = qwen_test::bf16((static_cast<int>((i * 11) % 7) - 3) * 0.125f);
            }
            for (size_t i = 0; i < a.size(); ++i) {
                a[i] = qwen_test::bf16((static_cast<int>((i * 3) % 5) - 2) * 0.25f);
                b[i] = qwen_test::bf16((static_cast<int>((i * 5) % 7) - 3) * 0.25f);
            }
            for (int i = 0; i < VH; ++i) {
                a_log[i] = qwen_test::bf16(-0.5f + 0.125f * i);
                dt_bias[i] = qwen_test::bf16(-0.25f + 0.125f * i);
            }
            for (int i = 0; i < VD; ++i) nw[i] = qwen_test::bf16(0.875f + (i % 4) * 0.0625f);

            const size_t slot_elems = static_cast<size_t>(VH) * KD * VD;
            std::vector<float> st_f32(NUM_SLOTS * slot_elems);
            std::vector<uint16_t> st_bf16(NUM_SLOTS * slot_elems);
            for (size_t i = 0; i < st_f32.size(); ++i) {
                const float val = (static_cast<int>((i * 17) % 9) - 4) * 0.015625f;
                st_bf16[i] = qwen_test::bf16(val);
                st_f32[i] = bf16_state ? qwen_test::from_bf16(st_bf16[i]) : val;
            }

            Buffer<uint16_t> q_d(q.size()), k_d(k.size()), v_d(v.size()), z_d(z.size());
            Buffer<uint16_t> a_d(a.size()), b_d(b.size()), alog_d(a_log.size()), dt_d(dt_bias.size()), nw_d(nw.size());
            Buffer<uint16_t> out_d(B * BLK * VH * VD);
            Buffer<int32_t> sidx_d(sidx.size()), acc_d(acc.size());
            DF2_U(q_d, q); DF2_U(k_d, k); DF2_U(v_d, v); DF2_U(z_d, z);
            DF2_U(a_d, a); DF2_U(b_d, b); DF2_U(alog_d, a_log); DF2_U(dt_d, dt_bias); DF2_U(nw_d, nw);
            DF2_U(sidx_d, sidx); DF2_U(acc_d, acc);

            std::vector<float> got_st_f32;
            std::vector<uint16_t> got_st_bf16;
            if (bf16_state) {
                Buffer<uint16_t> st_d(st_bf16.size()), ckpt_d(static_cast<size_t>(B) * BLK * slot_elems);
                DF2_U(st_d, st_bf16);
                if (int rc = qwen_dflash2_gdn_verify_split8(
                        q_d.ptr, k_d.ptr, v_d.ptr, z_d.ptr, a_d.ptr, b_d.ptr,
                        alog_d.ptr, dt_d.ptr, nw_d.ptr, st_d.ptr, sidx_d.ptr,
                        out_d.ptr, ckpt_d.ptr, 1, B, BLK, QKH, VH, KD, VD, EPS, stream)) return rc;
                if (int rc = qwen_dflash2_commit_indexed_state(
                        ckpt_d.ptr, st_d.ptr, sidx_d.ptr, acc_d.ptr,
                        B, BLK, static_cast<int64_t>(slot_elems * sizeof(uint16_t)), stream)) return rc;
                if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test gdn bf16 sync")) return rc;
                DF2_D(st_d, got_st_bf16);
            } else {
                Buffer<float> st_d(st_f32.size()), ckpt_d(static_cast<size_t>(B) * BLK * slot_elems);
                DF2_U(st_d, st_f32);
                if (int rc = qwen_dflash2_gdn_verify_split8(
                        q_d.ptr, k_d.ptr, v_d.ptr, z_d.ptr, a_d.ptr, b_d.ptr,
                        alog_d.ptr, dt_d.ptr, nw_d.ptr, st_d.ptr, sidx_d.ptr,
                        out_d.ptr, ckpt_d.ptr, 0, B, BLK, QKH, VH, KD, VD, EPS, stream)) return rc;
                if (int rc = qwen_dflash2_commit_indexed_state(
                        ckpt_d.ptr, st_d.ptr, sidx_d.ptr, acc_d.ptr,
                        B, BLK, static_cast<int64_t>(slot_elems * sizeof(float)), stream)) return rc;
                if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "self-test gdn fp32 sync")) return rc;
                DF2_D(st_d, got_st_f32);
            }
            std::vector<uint16_t> got_out;
            DF2_D(out_d, got_out);

            // Exact sequential 1-token CPU reference
            std::vector<float> ref_st = st_f32;
            for (int s = 0; s < B; ++s) {
                const int32_t slot = sidx[s];
                std::vector<float> saved_slot(slot_elems, 0.0f);
                for (int t = 0; t < BLK; ++t) {
                    const int tok = s * BLK + t;
                    for (int h = 0; h < VH; ++h) {
                        const int qh = h / (VH / QKH);
                        const size_t qk_off = (static_cast<size_t>(tok) * QKH + qh) * KD;
                        const size_t v_off = (static_cast<size_t>(tok) * VH + h) * VD;
                        const size_t ab_off = static_cast<size_t>(tok) * VH + h;
                        float ssq = 0.0f, ssk = 0.0f;
                        std::vector<float> qn(KD), kn(KD);
                        for (int r = 0; r < KD; ++r) {
                            qn[r] = qwen_test::from_bf16(q[qk_off + r]);
                            kn[r] = qwen_test::from_bf16(k[qk_off + r]);
                            ssq += qn[r] * qn[r];
                            ssk += kn[r] * kn[r];
                        }
                        const float q_sc = (1.0f / std::sqrt(ssq + 1e-6f)) * 0.08838834764831844f;
                        const float k_sc = 1.0f / std::sqrt(ssk + 1e-6f);
                        for (int r = 0; r < KD; ++r) { qn[r] *= q_sc; kn[r] *= k_sc; }
                        const float a_in = qwen_test::from_bf16(a[ab_off]) + qwen_test::from_bf16(dt_bias[h]);
                        const float sp = std::max(a_in, 0.0f) + std::log1p(std::exp(-std::fabs(a_in)));
                        const float decay = std::exp(-std::exp(qwen_test::from_bf16(a_log[h])) * sp);
                        const float bv = qwen_test::from_bf16(b[ab_off]);
                        const float beta = 1.0f / (1.0f + std::exp(-bv));

                        float* sh = ref_st.data() + (static_cast<size_t>(slot) * VH + h) * KD * VD;
                        std::vector<float> out_f(VD, 0.0f);
                        float out_ss = 0.0f;
                        for (int c = 0; c < VD; ++c) {
                            float kv_mem = 0.0f;
                            for (int r = 0; r < KD; ++r) kv_mem += sh[r * VD + c] * (kn[r] * decay);
                            const float delta = (qwen_test::from_bf16(v[v_off + c]) - kv_mem) * beta;
                            float o_acc = 0.0f;
                            for (int r = 0; r < KD; ++r) {
                                const float upd = sh[r * VD + c] * decay + kn[r] * delta;
                                o_acc += upd * qn[r];
                                sh[r * VD + c] = bf16_state ? qwen_test::from_bf16(qwen_test::bf16(upd)) : upd;
                            }
                            out_f[c] = o_acc;
                            out_ss += o_acc * o_acc;
                        }
                        const float rstd = 1.0f / std::sqrt(out_ss / 128.0f + EPS);
                        for (int c = 0; c < VD; ++c) {
                            const uint16_t n_u16 = qwen_test::bf16(out_f[c] * rstd);
                            const uint16_t w_u16 = qwen_test::bf16(qwen_test::from_bf16(n_u16) * qwen_test::from_bf16(nw[c]));
                            const float zv = qwen_test::from_bf16(z[v_off + c]);
                            const float sig_z = 1.0f / (1.0f + std::exp(-zv));
                            const float exp_o = qwen_test::from_bf16(qwen_test::bf16(qwen_test::from_bf16(w_u16) * sig_z));
                            qwen_test::max_diff(trace.data(), 2, exp_o, qwen_test::from_bf16(got_out[v_off + c]));
                        }
                    }
                    if (t == acc[s]) {
                        std::copy_n(ref_st.data() + static_cast<size_t>(slot) * slot_elems, slot_elems, saved_slot.data());
                    }
                }
                std::copy_n(saved_slot.data(), slot_elems, ref_st.data() + static_cast<size_t>(slot) * slot_elems);
            }
            for (size_t i = 0; i < ref_st.size(); ++i) {
                const float got_v = bf16_state ? qwen_test::from_bf16(got_st_bf16[i]) : got_st_f32[i];
                qwen_test::max_diff(trace.data(), 2, ref_st[i], got_v);
            }
            return QWEN_CUDA_OK;
        };
        if (int rc = run_gdn_case(false)) return rc;
        if (int rc = run_gdn_case(true)) return rc;
    }

#undef DF2_U
#undef DF2_D

    if (int rc = qwen::check_cuda(
            cudaMemcpyAsync(trace_out, trace.data(), 4 * sizeof(float), cudaMemcpyDefault, stream),
            dflash2, "copy dflash2 self-test trace")) return rc;
    return qwen::check_cuda(cudaStreamSynchronize(stream), dflash2, "dflash2 self-test finish");
} catch (const std::exception& e) {
    return qwen::set_error(dflash2, e.what(), QWEN_CUDA_INTERNAL);
}
