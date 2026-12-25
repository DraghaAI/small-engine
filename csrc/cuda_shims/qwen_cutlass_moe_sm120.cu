// Direct NVIDIA CUTLASS 3.x/4.x SM120 FP8 Groupwise (1x128 x 128x128) Grouped GEMM shim
// for Qwen4-35B-A3B MoE FC1 and FC2. Compiled into optional libdragha_engine_cutlass_moe.so
// and dynamically loaded via dlopen() from qwen_gemm_moe.cpp (falling back to bk128 if absent).
//
// Strictly uses SM120 .shared::cta 2D TMA + on-device tensormap.replace + Cooperative 128x128x128.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>

#include <flashinfer/gemm/group_gemm_fp8_groupwise_sm120.cuh>

namespace {

struct CutlassMoeScratch {
    void* int_buf = nullptr;
    size_t int_bytes = 0;
    void* float_buf = nullptr;
    size_t float_bytes = 0;

    bool ensure(size_t need_int, size_t need_float) {
        if (need_int > int_bytes) {
            if (int_buf) cudaFree(int_buf);
            int_buf = nullptr;
            int_bytes = 0;
            size_t alloc = ((need_int + (1 << 20) - 1) >> 20) << 20;
            if (cudaMalloc(&int_buf, alloc) != cudaSuccess) return false;
            int_bytes = alloc;
        }
        if (need_float > float_bytes) {
            if (float_buf) cudaFree(float_buf);
            float_buf = nullptr;
            float_bytes = 0;
            size_t alloc = ((need_float + (1 << 20) - 1) >> 20) << 20;
            if (cudaMalloc(&float_buf, alloc) != cudaSuccess) return false;
            float_bytes = alloc;
        }
        return true;
    }
};

CutlassMoeScratch& get_scratch(int dev) {
    static std::mutex mu;
    static std::unordered_map<int, CutlassMoeScratch> map;
    std::lock_guard<std::mutex> lk(mu);
    return map[dev];
}

// Fused SwiGLU (gate = src[row, 0..inter), up = src[row, inter..2*inter)) + dynamic 1x128 FP8 quant
// directly from CUTLASS FC1 BF16 output [total_valid, 2*inter] -> mid_fp8 [total_valid, inter] + mid_sf.
__global__ void __launch_bounds__(256) cutlass_fc1_bf16_swiglu_quant_1x128_kernel(
    const __nv_bfloat16* __restrict__ fc1_bf16,
    const int32_t* __restrict__ d_total_valid,
    uint8_t* __restrict__ mid_fp8,
    float* __restrict__ mid_sf,
    int32_t inter
) {
    const int32_t total_valid = *d_total_valid;
    const int32_t num_kb = (inter + 127) >> 7;
    const int64_t total_blocks = static_cast<int64_t>(total_valid) * num_kb;
    const int64_t warp_id = static_cast<int64_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int64_t total_warps = static_cast<int64_t>((gridDim.x * blockDim.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

    for (int64_t blk = warp_id; blk < total_blocks; blk += total_warps) {
        const int64_t pos = blk / num_kb;
        const int32_t kb = static_cast<int32_t>(blk - pos * num_kb);
        const int32_t k_start = kb * 128 + lane * 4;
        const __nv_bfloat16* row_gate = fc1_bf16 + pos * (2 * inter);
        const __nv_bfloat16* row_up = row_gate + inter;

        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float local_amax = 0.0f;
        if (k_start + 4 <= inter) {
            const uint2 g4 = *reinterpret_cast<const uint2*>(row_gate + k_start);
            const uint2 u4 = *reinterpret_cast<const uint2*>(row_up + k_start);
            const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&g4.x);
            const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&g4.y);
            const __nv_bfloat162 u01 = *reinterpret_cast<const __nv_bfloat162*>(&u4.x);
            const __nv_bfloat162 u23 = *reinterpret_cast<const __nv_bfloat162*>(&u4.y);
            const float2 gf01 = __bfloat1622float2(g01);
            const float2 gf23 = __bfloat1622float2(g23);
            const float2 uf01 = __bfloat1622float2(u01);
            const float2 uf23 = __bfloat1622float2(u23);
            const float g[4] = {gf01.x, gf01.y, gf23.x, gf23.y};
            const float u[4] = {uf01.x, uf01.y, uf23.x, uf23.y};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sig = 1.0f / (1.0f + __expf(-g[j]));
                const float v = g[j] * sig * u[j];
                vals[j] = v;
                local_amax = fmaxf(local_amax, fabsf(v));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int32_t k = k_start + j;
                if (k < inter) {
                    const float gv = __bfloat162float(row_gate[k]);
                    const float uv = __bfloat162float(row_up[k]);
                    const float v = gv * (1.0f / (1.0f + __expf(-gv))) * uv;
                    vals[j] = v;
                    local_amax = fmaxf(local_amax, fabsf(v));
                }
            }
        }

        // Warp-wide max reduction
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, mask));
        }
        const float scale = fmaxf(local_amax, 1e-12f) * (1.0f / 448.0f);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            mid_sf[pos * num_kb + kb] = scale;
        }
        if (k_start + 4 <= inter) {
            const __nv_fp8_e4m3 f0(vals[0] * inv_scale);
            const __nv_fp8_e4m3 f1(vals[1] * inv_scale);
            const __nv_fp8_e4m3 f2(vals[2] * inv_scale);
            const __nv_fp8_e4m3 f3(vals[3] * inv_scale);
            const uint32_t packed =
                static_cast<uint32_t>(f0.__x) |
                (static_cast<uint32_t>(f1.__x) << 8) |
                (static_cast<uint32_t>(f2.__x) << 16) |
                (static_cast<uint32_t>(f3.__x) << 24);
            *reinterpret_cast<uint32_t*>(mid_fp8 + pos * inter + k_start) = packed;
        } else {
            for (int j = 0; j < 4; ++j) {
                const int32_t k = k_start + j;
                if (k < inter) {
                    mid_fp8[pos * inter + k] = __nv_fp8_e4m3(vals[j] * inv_scale).__x;
                }
            }
        }
    }
}

}  // namespace

extern "C" int32_t qwen_cutlass_sm120_fp8_grouped_gemm_bf16(
    const uint8_t* a_fp8,
    const uint8_t* b_fp8,
    const float* sfa,
    const float* sfb,
    uint16_t* d_bf16,
    const int32_t* m_indptr,
    int32_t max_m,
    int32_t n,
    int32_t k,
    int32_t num_groups,
    cudaStream_t stream
) {
    if (!a_fp8 || !b_fp8 || !sfa || !sfb || !d_bf16 || !m_indptr || max_m <= 0 || n <= 0 || k <= 0 || num_groups <= 0) {
        return -1;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -2;
    // 256 groups needs < 128 KiB int_buf and < 16 MiB workspace.
    const size_t need_int = std::max<size_t>(1 << 20, static_cast<size_t>(num_groups) * 512);
    const size_t need_float = 32ull << 20;
    auto& sc = get_scratch(dev);
    if (!sc.ensure(need_int, need_float)) return -3;

    cudaError_t err = flashinfer::group_gemm::CutlassFP8GroupwiseScaledGroupGEMMSM120<
        1, 128, 128, true, cutlass::float_e4m3_t, cutlass::bfloat16_t>(
        sc.int_buf, sc.int_bytes,
        sc.float_buf, sc.float_bytes,
        const_cast<cutlass::float_e4m3_t*>(reinterpret_cast<const cutlass::float_e4m3_t*>(a_fp8)),
        const_cast<cutlass::float_e4m3_t*>(reinterpret_cast<const cutlass::float_e4m3_t*>(b_fp8)),
        const_cast<float*>(sfa),
        const_cast<float*>(sfb),
        reinterpret_cast<cutlass::bfloat16_t*>(d_bf16),
        const_cast<int32_t*>(m_indptr),
        max_m, n, k, num_groups, stream);
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

extern "C" int32_t qwen_cutlass_sm120_fp8_grouped_gemm_f32(
    const uint8_t* a_fp8,
    const uint8_t* b_fp8,
    const float* sfa,
    const float* sfb,
    float* d_f32,
    const int32_t* m_indptr,
    int32_t max_m,
    int32_t n,
    int32_t k,
    int32_t num_groups,
    cudaStream_t stream
) {
    if (!a_fp8 || !b_fp8 || !sfa || !sfb || !d_f32 || !m_indptr || max_m <= 0 || n <= 0 || k <= 0 || num_groups <= 0) {
        return -1;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -2;
    const size_t need_int = std::max<size_t>(1 << 20, static_cast<size_t>(num_groups) * 512);
    const size_t need_float = 32ull << 20;
    auto& sc = get_scratch(dev);
    if (!sc.ensure(need_int, need_float)) return -3;

    cudaError_t err = flashinfer::group_gemm::CutlassFP8GroupwiseScaledGroupGEMMSM120<
        1, 128, 128, true, cutlass::float_e4m3_t, float>(
        sc.int_buf, sc.int_bytes,
        sc.float_buf, sc.float_bytes,
        const_cast<cutlass::float_e4m3_t*>(reinterpret_cast<const cutlass::float_e4m3_t*>(a_fp8)),
        const_cast<cutlass::float_e4m3_t*>(reinterpret_cast<const cutlass::float_e4m3_t*>(b_fp8)),
        const_cast<float*>(sfa),
        const_cast<float*>(sfb),
        d_f32,
        const_cast<int32_t*>(m_indptr),
        max_m, n, k, num_groups, stream);
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

extern "C" int32_t qwen_cutlass_sm120_fc1_swiglu_quant_bf16(
    const uint16_t* fc1_bf16,
    const int32_t* d_total_valid,
    uint8_t* mid_fp8,
    float* mid_sf,
    int32_t total_pairs,
    int32_t inter,
    cudaStream_t stream
) {
    const int32_t num_kb = (inter + 127) >> 7;
    const int32_t blocks = static_cast<int32_t>(std::min<size_t>(2048, (static_cast<size_t>(total_pairs) * num_kb + 7) / 8));
    cutlass_fc1_bf16_swiglu_quant_1x128_kernel<<<std::max(1, blocks), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(fc1_bf16),
        d_total_valid, mid_fp8, mid_sf, inter);
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}
