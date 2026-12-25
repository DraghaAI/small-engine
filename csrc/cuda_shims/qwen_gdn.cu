#include "qwen_gdn.hpp"
#include "qwen_common.cuh"
#include "qwen_test_utils.cuh"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <type_traits>
#include <vector>

#if defined(__has_include)
#  if __has_include(<cuda_fp8.h>)
#    include <cuda_fp8.h>
#    define QWEN_GDN_HAS_CUDA_FP8 1
#  endif
#endif

QWEN_LAST_ERROR(gdn)

namespace {

constexpr int kConvTileChannels = 64;
constexpr int kConvTileTokens = 32;
constexpr int kGdnChunkSize = 64;

struct GdnChunkDesc {
    int32_t seq;
    int32_t start;
    int32_t len;
};

__device__ __forceinline__ float ldcg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

// Vectorized 2-channel-per-thread causal depthwise conv1d decode + SiLU (32 threads/CTA -> 128 CTAs for 8192 ch).
__global__ __launch_bounds__(32) void conv_decode_vec2_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ state,
    uint16_t* __restrict__ y,
    const int32_t* __restrict__ state_indices,
    int channels,
    int batch_stride) {
    qwen::qwen_pdl_wait();
    const int c2 = (static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x)) * 2;
    if (c2 < batch_stride) {
        const int seq = c2 / channels;
        const int ch = c2 - seq * channels;
        const int slot = state_indices ? state_indices[seq] : seq;
        float* h = state + static_cast<int64_t>(slot) * 3 * channels + ch;

        const float2 h0 = *reinterpret_cast<const float2*>(h);
        const float2 h1 = *reinterpret_cast<const float2*>(h + channels);
        const float2 h2 = *reinterpret_cast<const float2*>(h + 2 * channels);

        const uint32_t x_raw = __ldg(reinterpret_cast<const uint32_t*>(x + c2));
        const float x0 = qwen::bf16_to_f32(static_cast<uint16_t>(x_raw & 0xFFFFu));
        const float x1 = qwen::bf16_to_f32(static_cast<uint16_t>(x_raw >> 16));

        const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(ch) * 4));

        auto eval_ch = [](float s0, float s1, float s2, float xv, uint32_t w_lo, uint32_t w_hi) -> uint16_t {
            float sum = qwen::f32_fma_rn(s0, qwen::bf16_to_f32(static_cast<uint16_t>(w_lo & 0xFFFFu)), 0.0f);
            sum = qwen::f32_fma_rn(s1, qwen::bf16_to_f32(static_cast<uint16_t>(w_lo >> 16)), sum);
            sum = qwen::f32_fma_rn(s2, qwen::bf16_to_f32(static_cast<uint16_t>(w_hi & 0xFFFFu)), sum);
            sum = qwen::f32_fma_rn(xv, qwen::bf16_to_f32(static_cast<uint16_t>(w_hi >> 16)), sum);
            return qwen::f32_to_bf16(qwen::silu(sum));
        };

        const uint16_t y0 = eval_ch(h0.x, h1.x, h2.x, x0, w01.x, w01.y);
        const uint16_t y1 = eval_ch(h0.y, h1.y, h2.y, x1, w01.z, w01.w);

        *reinterpret_cast<float2*>(h) = h1;
        *reinterpret_cast<float2*>(h + channels) = h2;
        *reinterpret_cast<float2*>(h + 2 * channels) = make_float2(x0, x1);
        *reinterpret_cast<uint32_t*>(y + c2) = static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
    }
    qwen::qwen_pdl_trigger();
}

// Vectorized 4-channel-per-thread causal depthwise conv1d decode + SiLU.
// Uses float4 coalesced state load/store and uint4 weight / uint2 IO loads when aligned.
__global__ __launch_bounds__(64) void conv_decode_vec4_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ state,
    uint16_t* __restrict__ y,
    const int32_t* __restrict__ state_indices,
    int channels,
    int batch_stride) {
    qwen::qwen_pdl_wait();
    const int c4 = (static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x)) * 4;
    if (c4 < batch_stride) {
        const int seq = c4 / channels;
        const int ch = c4 - seq * channels;
        const int slot = state_indices ? state_indices[seq] : seq;
        float* h = state + static_cast<int64_t>(slot) * 3 * channels + ch;

        const float4 h0 = *reinterpret_cast<const float4*>(h);
        const float4 h1 = *reinterpret_cast<const float4*>(h + channels);
        const float4 h2 = *reinterpret_cast<const float4*>(h + 2 * channels);

        const uint2 x_raw = __ldg(reinterpret_cast<const uint2*>(x + c4));
        const float x0 = qwen::bf16_to_f32(static_cast<uint16_t>(x_raw.x & 0xFFFFu));
        const float x1 = qwen::bf16_to_f32(static_cast<uint16_t>(x_raw.x >> 16));
        const float x2 = qwen::bf16_to_f32(static_cast<uint16_t>(x_raw.y & 0xFFFFu));
        const float x3 = qwen::bf16_to_f32(static_cast<uint16_t>(x_raw.y >> 16));

        const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(ch) * 4));
        const uint4 w23 = __ldg(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(ch) * 4 + 8));

        auto eval_ch = [](float s0, float s1, float s2, float xv, uint32_t w_lo, uint32_t w_hi) -> uint16_t {
            float sum = qwen::f32_fma_rn(s0, qwen::bf16_to_f32(static_cast<uint16_t>(w_lo & 0xFFFFu)), 0.0f);
            sum = qwen::f32_fma_rn(s1, qwen::bf16_to_f32(static_cast<uint16_t>(w_lo >> 16)), sum);
            sum = qwen::f32_fma_rn(s2, qwen::bf16_to_f32(static_cast<uint16_t>(w_hi & 0xFFFFu)), sum);
            sum = qwen::f32_fma_rn(xv, qwen::bf16_to_f32(static_cast<uint16_t>(w_hi >> 16)), sum);
            return qwen::f32_to_bf16(qwen::silu(sum));
        };

        const uint16_t y0 = eval_ch(h0.x, h1.x, h2.x, x0, w01.x, w01.y);
        const uint16_t y1 = eval_ch(h0.y, h1.y, h2.y, x1, w01.z, w01.w);
        const uint16_t y2 = eval_ch(h0.z, h1.z, h2.z, x2, w23.x, w23.y);
        const uint16_t y3 = eval_ch(h0.w, h1.w, h2.w, x3, w23.z, w23.w);

        *reinterpret_cast<float4*>(h) = h1;
        *reinterpret_cast<float4*>(h + channels) = h2;
        *reinterpret_cast<float4*>(h + 2 * channels) = make_float4(x0, x1, x2, x3);

        uint2 y_out;
        y_out.x = static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
        y_out.y = static_cast<uint32_t>(y2) | (static_cast<uint32_t>(y3) << 16);
        *reinterpret_cast<uint2*>(y + c4) = y_out;
    }
    qwen::qwen_pdl_trigger();
}

__global__ void conv_decode_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ state,
    uint16_t* __restrict__ y,
    const int32_t* __restrict__ state_indices,
    int channels,
    int batch_stride) {
    qwen::qwen_pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < batch_stride) {
        const int seq = c / channels;
        const int ch = c % channels;
        const int slot = state_indices ? state_indices[seq] : seq;
        float* h = state + static_cast<int64_t>(slot) * 3 * channels + ch;
        const float h0 = h[0];
        const float h1 = h[channels];
        const float h2 = h[2 * channels];
        const float x_val = qwen::bf16_to_f32(x[c]);
        float sum = 0.0f;
        sum = qwen::f32_fma_rn(h0, qwen::bf16_to_f32(w[ch * 4 + 0]), sum);
        sum = qwen::f32_fma_rn(h1, qwen::bf16_to_f32(w[ch * 4 + 1]), sum);
        sum = qwen::f32_fma_rn(h2, qwen::bf16_to_f32(w[ch * 4 + 2]), sum);
        sum = qwen::f32_fma_rn(x_val, qwen::bf16_to_f32(w[ch * 4 + 3]), sum);
        h[0] = h1;
        h[channels] = h2;
        h[2 * channels] = x_val;
        y[c] = qwen::f32_to_bf16(qwen::silu(sum));
    }
    qwen::qwen_pdl_trigger();
}

// SMEM-tiled sliding window causal conv1d + SiLU over packed cu_seqlens.
// Grid: (sequences, ceil_div(channels, 64)), Block: 256 threads.
__global__ __launch_bounds__(256) void conv_prefill_tiled_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ state,
    uint16_t* __restrict__ y,
    const int32_t* __restrict__ cu,
    const int32_t* __restrict__ state_indices,
    int sequences,
    int channels) {
    qwen::qwen_pdl_wait();
    const int seq = static_cast<int>(blockIdx.x);
    const int ch_base = static_cast<int>(blockIdx.y) * kConvTileChannels;
    if (seq >= sequences || ch_base >= channels) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int slot = state_indices ? state_indices[seq] : seq;

    __shared__ float s_win[3 + kConvTileTokens][kConvTileChannels + 1];
    __shared__ float s_w[4][kConvTileChannels + 1];
    __shared__ float s_hist[3][kConvTileChannels + 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int tid_t = tid / kConvTileChannels; // 0..3
    const int tid_c = tid % kConvTileChannels; // 0..63
    const int ch = ch_base + tid_c;
    const bool valid_ch = ch < channels;

    if (tid_t == 0 && valid_ch) {
        const int64_t w_off = static_cast<int64_t>(ch) * 4;
        s_w[0][tid_c] = qwen::bf16_to_f32(w[w_off + 0]);
        s_w[1][tid_c] = qwen::bf16_to_f32(w[w_off + 1]);
        s_w[2][tid_c] = qwen::bf16_to_f32(w[w_off + 2]);
        s_w[3][tid_c] = qwen::bf16_to_f32(w[w_off + 3]);

        const float* h = state + static_cast<int64_t>(slot) * 3 * channels + ch;
        s_hist[0][tid_c] = h[0];
        s_hist[1][tid_c] = h[channels];
        s_hist[2][tid_c] = h[2 * channels];
    }
    __syncthreads();

    const int seq_start = cu[seq];
    const int seq_end = cu[seq + 1];
    const int seq_len = seq_end - seq_start;

    if (seq_len > 0) {
        for (int tile_t = 0; tile_t < seq_len; tile_t += kConvTileTokens) {
            const int tile_len = min(kConvTileTokens, seq_len - tile_t);

            if (tid_t < 3 && valid_ch) {
                s_win[tid_t][tid_c] = s_hist[tid_t][tid_c];
            }
            if (valid_ch) {
                for (int dt = tid_t; dt < tile_len; dt += 4) {
                    const int64_t tok = static_cast<int64_t>(seq_start + tile_t + dt);
                    s_win[3 + dt][tid_c] = qwen::bf16_to_f32(x[tok * channels + ch]);
                }
            }
            __syncthreads();

            if (valid_ch) {
                const float w0 = s_w[0][tid_c];
                const float w1 = s_w[1][tid_c];
                const float w2 = s_w[2][tid_c];
                const float w3 = s_w[3][tid_c];
                for (int dt = tid_t; dt < tile_len; dt += 4) {
                    float sum = qwen::f32_fma_rn(s_win[dt + 0][tid_c], w0, 0.0f);
                    sum = qwen::f32_fma_rn(s_win[dt + 1][tid_c], w1, sum);
                    sum = qwen::f32_fma_rn(s_win[dt + 2][tid_c], w2, sum);
                    sum = qwen::f32_fma_rn(s_win[dt + 3][tid_c], w3, sum);
                    const int64_t tok = static_cast<int64_t>(seq_start + tile_t + dt);
                    y[tok * channels + ch] = qwen::f32_to_bf16(qwen::silu(sum));
                }
            }
            __syncthreads();

            if (tid_t < 3 && valid_ch) {
                s_hist[tid_t][tid_c] = s_win[tile_len + tid_t][tid_c];
            }
            __syncthreads();
        }

        if (tid_t < 3 && valid_ch) {
            float* h = state + static_cast<int64_t>(slot) * 3 * channels + ch;
            h[tid_t * channels] = s_hist[tid_t][tid_c];
        }
    }
    qwen::qwen_pdl_trigger();
}

constexpr int kConvParTokens = 64;

__device__ __forceinline__ void conv_unpack_u4_bf16(uint4 raw, float out[8]) {
    out[0] = qwen::bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
    out[1] = qwen::bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
    out[2] = qwen::bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
    out[3] = qwen::bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
    out[4] = qwen::bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
    out[5] = qwen::bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
    out[6] = qwen::bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
    out[7] = qwen::bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
}

__device__ __forceinline__ void conv_load_state8_f32(const float* ptr, float out[8]) {
    const float4 lo = __ldg(reinterpret_cast<const float4*>(ptr));
    const float4 hi = __ldg(reinterpret_cast<const float4*>(ptr + 4));
    out[0] = lo.x; out[1] = lo.y; out[2] = lo.z; out[3] = lo.w;
    out[4] = hi.x; out[5] = hi.y; out[6] = hi.z; out[7] = hi.w;
}

__device__ __forceinline__ void conv_store_state8_f32(float* ptr, const float in[8]) {
    *reinterpret_cast<float4*>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
    *reinterpret_cast<float4*>(ptr + 4) = make_float4(in[4], in[5], in[6], in[7]);
}

// Parallel-over-time 8-channel-per-thread (uint4) causal depthwise conv1d + SiLU prefill.
// Grid: (ceil_div(channels, 256), ceil_div(tokens, 64)), Block: 32 threads (1 warp = 256 ch = 512B coalesced).
// Read-only on conv_state; paired with conv_prefill_update_state_kernel for race-free state update.
__global__ __launch_bounds__(32) void conv_prefill_vec8_parallel_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const float* __restrict__ state,
    uint16_t* __restrict__ y,
    const int32_t* __restrict__ cu,
    const int32_t* __restrict__ state_indices,
    int sequences,
    int channels) {
    qwen::qwen_pdl_wait();
    const int ch = (static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x)) * 8;
    if (ch >= channels) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int total_valid = cu[sequences];
    const int t_tile_start = static_cast<int>(blockIdx.y) * kConvParTokens;
    const int t_start = max(t_tile_start, cu[0]);
    const int t_end = min(t_tile_start + kConvParTokens, total_valid);
    if (t_start >= t_end) {
        qwen::qwen_pdl_trigger();
        return;
    }

    int seq = 0;
    if (sequences > 1) {
        int lo = 0;
        int hi = sequences - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (cu[mid + 1] <= t_start) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        seq = lo;
    }
    int seq_start = cu[seq];
    int seq_end = cu[seq + 1];
    int slot = state_indices ? state_indices[seq] : seq;

    // Load 4 taps for 8 channels via 4 coalesced uint4 loads (64 bytes/thread).
    float w0[8], w1[8], w2[8], w3[8];
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(ch) * 4);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 wp = __ldg(w_u4 + p);
        const int c0 = p * 2;
        const int c1 = c0 + 1;
        w0[c0] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.x & 0xFFFFu));
        w1[c0] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.x >> 16));
        w2[c0] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.y & 0xFFFFu));
        w3[c0] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.y >> 16));
        w0[c1] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.z & 0xFFFFu));
        w1[c1] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.z >> 16));
        w2[c1] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.w & 0xFFFFu));
        w3[c1] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.w >> 16));
    }

    float h0[8], h1[8], h2[8];
    const int dt0 = t_start - seq_start;
    if (dt0 >= 3) {
        conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 3) * channels + ch)), h0);
        conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 2) * channels + ch)), h1);
        conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 1) * channels + ch)), h2);
    } else {
        const float* h_base = state + static_cast<int64_t>(slot) * 3 * channels + ch;
        if (dt0 == 0) {
            conv_load_state8_f32(h_base, h0);
            conv_load_state8_f32(h_base + channels, h1);
            conv_load_state8_f32(h_base + 2 * channels, h2);
        } else if (dt0 == 1) {
            conv_load_state8_f32(h_base + channels, h0);
            conv_load_state8_f32(h_base + 2 * channels, h1);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 1) * channels + ch)), h2);
        } else {
            conv_load_state8_f32(h_base + 2 * channels, h0);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 2) * channels + ch)), h1);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 1) * channels + ch)), h2);
        }
    }

    for (int t = t_start; t < t_end; ++t) {
        if (sequences > 1 && t >= seq_end) {
            do {
                ++seq;
            } while (seq < sequences && t >= cu[seq + 1]);
            if (seq >= sequences) break;
            seq_start = cu[seq];
            seq_end = cu[seq + 1];
            slot = state_indices ? state_indices[seq] : seq;
            const float* h_base = state + static_cast<int64_t>(slot) * 3 * channels + ch;
            conv_load_state8_f32(h_base, h0);
            conv_load_state8_f32(h_base + channels, h1);
            conv_load_state8_f32(h_base + 2 * channels, h2);
        }

        float xv[8];
        conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t) * channels + ch)), xv);

        uint16_t yv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sum = qwen::f32_fma_rn(h0[i], w0[i], 0.0f);
            sum = qwen::f32_fma_rn(h1[i], w1[i], sum);
            sum = qwen::f32_fma_rn(h2[i], w2[i], sum);
            sum = qwen::f32_fma_rn(xv[i], w3[i], sum);
            yv[i] = qwen::f32_to_bf16(qwen::silu(sum));
            h0[i] = h1[i];
            h1[i] = h2[i];
            h2[i] = xv[i];
        }

        uint4 y_out;
        y_out.x = static_cast<uint32_t>(yv[0]) | (static_cast<uint32_t>(yv[1]) << 16);
        y_out.y = static_cast<uint32_t>(yv[2]) | (static_cast<uint32_t>(yv[3]) << 16);
        y_out.z = static_cast<uint32_t>(yv[4]) | (static_cast<uint32_t>(yv[5]) << 16);
        y_out.w = static_cast<uint32_t>(yv[6]) | (static_cast<uint32_t>(yv[7]) << 16);
        *reinterpret_cast<uint4*>(y + static_cast<int64_t>(t) * channels + ch) = y_out;
    }

    qwen::qwen_pdl_trigger();
}

inline bool gdn_prefill_opt_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("DRAGHAENGINE_GDN_PREFILL_OPT");
        if (env == nullptr || env[0] == '\0') return true;
        return !(std::strcmp(env, "0") == 0 ||
                 std::strcmp(env, "false") == 0 ||
                 std::strcmp(env, "FALSE") == 0 ||
                 std::strcmp(env, "no") == 0 ||
                 std::strcmp(env, "off") == 0);
    }();
    return enabled;
}

inline int gdn_stage3_split_override() {
    static const int split = []() -> int {
        const char* env = std::getenv("DRAGHAENGINE_GDN_STAGE3_SPLIT");
        if (env == nullptr || env[0] == '\0') return 0;
        if (std::strcmp(env, "4") == 0) return 4;
        if (std::strcmp(env, "8") == 0) return 8;
        return 0;
    }();
    return split;
}

inline void ensure_gdn_max_smem_carveout(const void* func, int dev, int slot_id, int dyn_smem_bytes = 0) {
    static std::mutex mu;
    static std::array<std::array<bool, 8>, 16> configured{};
    if (dev < 0 || dev >= 16 || slot_id < 0 || slot_id >= 8) return;
    if (configured[dev][slot_id]) return;
    std::lock_guard<std::mutex> lock(mu);
    if (configured[dev][slot_id]) return;
    if (dyn_smem_bytes > 0) {
        const cudaError_t derr = cudaFuncSetAttribute(
            func, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem_bytes);
        if (derr != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    const cudaError_t err = cudaFuncSetAttribute(
        func, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    configured[dev][slot_id] = true;
}

// Optimized parallel-over-time 8-channel-per-thread causal depthwise conv1d + SiLU prefill.
// Grid: (ceil_div(channels, 512), ceil_div(tokens, 64)), Block: 64 threads (2 warps = 512 ch = 1024B coalesced).
// Fast path when tile does not cross a sequence boundary (t_end <= seq_end): pointer-increment loop with
// 1-step software-pipelined x[t+1] prefetch overlapping 8x SiLU SFU instructions.
template <bool UpdateState = false>
__global__ __launch_bounds__(64) void conv_prefill_vec8_opt_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ state,
    uint16_t* __restrict__ y,
    const int32_t* __restrict__ cu,
    const int32_t* __restrict__ state_indices,
    int sequences,
    int channels) {
    qwen::qwen_pdl_wait();
    const int ch = (static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x)) * 8;
    if (ch >= channels) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int total_valid = cu[sequences];
    const int t_tile_start = static_cast<int>(blockIdx.y) * kConvParTokens;
    const int t_start = max(t_tile_start, cu[0]);
    const int t_end = min(t_tile_start + kConvParTokens, total_valid);
    if (t_start >= t_end) {
        qwen::qwen_pdl_trigger();
        return;
    }

    int seq = 0;
    if (sequences > 1) {
        int lo = 0;
        int hi = sequences - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (cu[mid + 1] <= t_start) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        seq = lo;
    }
    int seq_start = cu[seq];
    int seq_end = cu[seq + 1];
    int slot = state_indices ? state_indices[seq] : seq;

    // Load 4 taps for 8 channels via 4 coalesced uint4 loads (64 bytes/thread).
    float w0[8], w1[8], w2[8], w3[8];
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(ch) * 4);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 wp = __ldg(w_u4 + p);
        const int c0 = p * 2;
        const int c1 = c0 + 1;
        w0[c0] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.x & 0xFFFFu));
        w1[c0] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.x >> 16));
        w2[c0] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.y & 0xFFFFu));
        w3[c0] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.y >> 16));
        w0[c1] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.z & 0xFFFFu));
        w1[c1] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.z >> 16));
        w2[c1] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.w & 0xFFFFu));
        w3[c1] = qwen::bf16_to_f32(static_cast<uint16_t>(wp.w >> 16));
    }

    float h0[8], h1[8], h2[8];
    const int dt0 = t_start - seq_start;
    if (dt0 >= 3) {
        conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 3) * channels + ch)), h0);
        conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 2) * channels + ch)), h1);
        conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 1) * channels + ch)), h2);
    } else {
        const float* h_base = state + static_cast<int64_t>(slot) * 3 * channels + ch;
        if (dt0 == 0) {
            conv_load_state8_f32(h_base, h0);
            conv_load_state8_f32(h_base + channels, h1);
            conv_load_state8_f32(h_base + 2 * channels, h2);
        } else if (dt0 == 1) {
            conv_load_state8_f32(h_base + channels, h0);
            conv_load_state8_f32(h_base + 2 * channels, h1);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 1) * channels + ch)), h2);
        } else {
            conv_load_state8_f32(h_base + 2 * channels, h0);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 2) * channels + ch)), h1);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t_start - 1) * channels + ch)), h2);
        }
    }

    if (t_end <= seq_end) {
        // Fast path: entire tile lies inside one sequence -> software-pipelined 1-step prefetch.
        const uint16_t* x_row = x + static_cast<int64_t>(t_start) * channels + ch;
        uint16_t* y_row = y + static_cast<int64_t>(t_start) * channels + ch;
        const int n_steps = t_end - t_start;
        uint4 x_cur = __ldg(reinterpret_cast<const uint4*>(x_row));
        for (int step = 0; step < n_steps; ++step) {
            uint4 x_nxt = x_cur;
            if (step + 1 < n_steps) {
                x_nxt = __ldg(reinterpret_cast<const uint4*>(x_row + channels));
            }
            float xv[8];
            conv_unpack_u4_bf16(x_cur, xv);

            uint16_t yv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sum = qwen::f32_fma_rn(h0[i], w0[i], 0.0f);
                sum = qwen::f32_fma_rn(h1[i], w1[i], sum);
                sum = qwen::f32_fma_rn(h2[i], w2[i], sum);
                sum = qwen::f32_fma_rn(xv[i], w3[i], sum);
                yv[i] = qwen::f32_to_bf16(qwen::silu(sum));
                h0[i] = h1[i];
                h1[i] = h2[i];
                h2[i] = xv[i];
            }

            uint4 y_out;
            y_out.x = static_cast<uint32_t>(yv[0]) | (static_cast<uint32_t>(yv[1]) << 16);
            y_out.y = static_cast<uint32_t>(yv[2]) | (static_cast<uint32_t>(yv[3]) << 16);
            y_out.z = static_cast<uint32_t>(yv[4]) | (static_cast<uint32_t>(yv[5]) << 16);
            y_out.w = static_cast<uint32_t>(yv[6]) | (static_cast<uint32_t>(yv[7]) << 16);
            *reinterpret_cast<uint4*>(y_row) = y_out;

            x_cur = x_nxt;
            x_row += channels;
            y_row += channels;
        }
        if constexpr (UpdateState) {
            if (n_steps > 0 && t_end == seq_end) {
                float* h_base = state + static_cast<int64_t>(slot) * 3 * channels + ch;
                conv_store_state8_f32(h_base, h0);
                conv_store_state8_f32(h_base + channels, h1);
                conv_store_state8_f32(h_base + 2 * channels, h2);
            }
        }
    } else {
        bool wrote_cur_seq = false;
        for (int t = t_start; t < t_end; ++t) {
            if (t >= seq_end) {
                if constexpr (UpdateState) {
                    if (wrote_cur_seq) {
                        float* h_base = state + static_cast<int64_t>(slot) * 3 * channels + ch;
                        conv_store_state8_f32(h_base, h0);
                        conv_store_state8_f32(h_base + channels, h1);
                        conv_store_state8_f32(h_base + 2 * channels, h2);
                    }
                }
                wrote_cur_seq = false;
                do {
                    ++seq;
                } while (seq < sequences && t >= cu[seq + 1]);
                if (seq >= sequences) break;
                seq_start = cu[seq];
                seq_end = cu[seq + 1];
                slot = state_indices ? state_indices[seq] : seq;
                const float* h_base = state + static_cast<int64_t>(slot) * 3 * channels + ch;
                conv_load_state8_f32(h_base, h0);
                conv_load_state8_f32(h_base + channels, h1);
                conv_load_state8_f32(h_base + 2 * channels, h2);
            }

            float xv[8];
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t) * channels + ch)), xv);

            uint16_t yv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sum = qwen::f32_fma_rn(h0[i], w0[i], 0.0f);
                sum = qwen::f32_fma_rn(h1[i], w1[i], sum);
                sum = qwen::f32_fma_rn(h2[i], w2[i], sum);
                sum = qwen::f32_fma_rn(xv[i], w3[i], sum);
                yv[i] = qwen::f32_to_bf16(qwen::silu(sum));
                h0[i] = h1[i];
                h1[i] = h2[i];
                h2[i] = xv[i];
            }

            uint4 y_out;
            y_out.x = static_cast<uint32_t>(yv[0]) | (static_cast<uint32_t>(yv[1]) << 16);
            y_out.y = static_cast<uint32_t>(yv[2]) | (static_cast<uint32_t>(yv[3]) << 16);
            y_out.z = static_cast<uint32_t>(yv[4]) | (static_cast<uint32_t>(yv[5]) << 16);
            y_out.w = static_cast<uint32_t>(yv[6]) | (static_cast<uint32_t>(yv[7]) << 16);
            *reinterpret_cast<uint4*>(y + static_cast<int64_t>(t) * channels + ch) = y_out;
            wrote_cur_seq = true;
        }
        if constexpr (UpdateState) {
            if (wrote_cur_seq && t_end == seq_end) {
                float* h_base = state + static_cast<int64_t>(slot) * 3 * channels + ch;
                conv_store_state8_f32(h_base, h0);
                conv_store_state8_f32(h_base + channels, h1);
                conv_store_state8_f32(h_base + 2 * channels, h2);
            }
        }
    }

    qwen::qwen_pdl_trigger();
}

// Companion state-update kernel for conv_prefill_vec8_parallel_kernel.
// Grid: (ceil_div(channels, 256), sequences), Block: 32 threads.
__global__ __launch_bounds__(32) void conv_prefill_update_state_kernel(
    const uint16_t* __restrict__ x,
    float* __restrict__ state,
    const int32_t* __restrict__ cu,
    const int32_t* __restrict__ state_indices,
    int sequences,
    int channels) {
    qwen::qwen_pdl_wait();
    const int ch = (static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x)) * 8;
    const int seq = static_cast<int>(blockIdx.y);
    if (ch >= channels || seq >= sequences) {
        qwen::qwen_pdl_trigger();
        return;
    }
    const int seq_start = cu[seq];
    const int seq_end = cu[seq + 1];
    const int seq_len = seq_end - seq_start;
    if (seq_len > 0) {
        const int slot = state_indices ? state_indices[seq] : seq;
        float* h_base = state + static_cast<int64_t>(slot) * 3 * channels + ch;
        float n0[8], n1[8], n2[8];
        if (seq_len >= 3) {
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(seq_end - 3) * channels + ch)), n0);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(seq_end - 2) * channels + ch)), n1);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(seq_end - 1) * channels + ch)), n2);
        } else if (seq_len == 2) {
            conv_load_state8_f32(h_base + 2 * channels, n0);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(seq_end - 2) * channels + ch)), n1);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(seq_end - 1) * channels + ch)), n2);
        } else {
            conv_load_state8_f32(h_base + channels, n0);
            conv_load_state8_f32(h_base + 2 * channels, n1);
            conv_unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(seq_end - 1) * channels + ch)), n2);
        }
        conv_store_state8_f32(h_base, n0);
        conv_store_state8_f32(h_base + channels, n1);
        conv_store_state8_f32(h_base + 2 * channels, n2);
    }
    qwen::qwen_pdl_trigger();
}

template <typename T>
__device__ __forceinline__ float sample_f32(const T* ptr, int64_t index);
template <> __device__ __forceinline__ float sample_f32(const uint16_t* p, int64_t i) { return qwen::bf16_to_f32(p[i]); }
template <> __device__ __forceinline__ float sample_f32(const float* p, int64_t i) { return p[i]; }

template <bool StateIsBf16>
__device__ __forceinline__ float gdn_load_state1(const void* head_base, int64_t elem_off) {
    if constexpr (StateIsBf16) {
        return qwen::bf16_to_f32(static_cast<const uint16_t*>(head_base)[elem_off]);
    } else {
        return static_cast<const float*>(head_base)[elem_off];
    }
}

template <bool StateIsBf16>
__device__ __forceinline__ void gdn_store_state1(void* head_base, int64_t elem_off, float v) {
    if constexpr (StateIsBf16) {
        static_cast<uint16_t*>(head_base)[elem_off] = qwen::f32_to_bf16(v);
    } else {
        static_cast<float*>(head_base)[elem_off] = v;
    }
}

template <bool StateIsBf16>
__device__ __forceinline__ qwen::Float8 gdn_load_state8(const void* head_base, int64_t elem_off) {
    if constexpr (StateIsBf16) {
        const uint16_t* p = static_cast<const uint16_t*>(head_base) + elem_off;
        const uint4 raw = qwen::ld_global_l2persist_u4(p);
        qwen::Float8 out;
        out.lo.x = qwen::bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        out.lo.y = qwen::bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        out.lo.z = qwen::bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        out.lo.w = qwen::bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        out.hi.x = qwen::bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
        out.hi.y = qwen::bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
        out.hi.z = qwen::bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
        out.hi.w = qwen::bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
        return out;
    } else {
        return qwen::ld_global_l2persist_v8_f32(static_cast<const float*>(head_base) + elem_off);
    }
}

template <bool StateIsBf16>
__device__ __forceinline__ void gdn_store_state8(void* head_base, int64_t elem_off, const qwen::Float8& v) {
    if constexpr (StateIsBf16) {
        uint16_t* p = static_cast<uint16_t*>(head_base) + elem_off;
        uint4 packed;
        packed.x = static_cast<uint32_t>(qwen::f32_to_bf16(v.lo.x))
            | (static_cast<uint32_t>(qwen::f32_to_bf16(v.lo.y)) << 16);
        packed.y = static_cast<uint32_t>(qwen::f32_to_bf16(v.lo.z))
            | (static_cast<uint32_t>(qwen::f32_to_bf16(v.lo.w)) << 16);
        packed.z = static_cast<uint32_t>(qwen::f32_to_bf16(v.hi.x))
            | (static_cast<uint32_t>(qwen::f32_to_bf16(v.hi.y)) << 16);
        packed.w = static_cast<uint32_t>(qwen::f32_to_bf16(v.hi.z))
            | (static_cast<uint32_t>(qwen::f32_to_bf16(v.hi.w)) << 16);
        *reinterpret_cast<uint4*>(p) = packed;
    } else {
        qwen::st_global_v8_f32(static_cast<float*>(head_base) + elem_off, v);
    }
}

// Per-device cached scratch for split-column GDN decode (o_tmp + ss_parts + done_cnt).
// Retires superseded allocations instead of freeing them so earlier captured CUDA graphs
// never dereference a freed pointer on replay.
struct CachedGdnDecodeScratch {
    void* ptr = nullptr;
    size_t capacity = 0;
    void* retired[64]{};
    int32_t retired_count = 0;
    void retire_current() {
        if (ptr) {
            if (retired_count < 64) {
                retired[retired_count++] = ptr;
            }
            ptr = nullptr;
            capacity = 0;
        }
    }
    ~CachedGdnDecodeScratch() {
        if (ptr) cudaFree(ptr);
        for (int32_t i = 0; i < retired_count; ++i) {
            if (retired[i]) cudaFree(retired[i]);
        }
    }
};

cudaError_t acquire_gdn_decode_scratch(int dev, size_t needed, void** out_ptr, cudaStream_t stream) {
    static std::mutex mu;
    static std::array<CachedGdnDecodeScratch, 16> arenas{};
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(mu);
    if (arenas[dev].capacity < needed) {
        const size_t alloc_bytes = std::max(needed, size_t{1024 * 1024});
        void* next_ptr = nullptr;
        cudaError_t err = cudaMalloc(&next_ptr, alloc_bytes);
        if (err != cudaSuccess) {
            return err;
        }
        // Zero-initialize entire buffer once on allocation so done_cnt starts at 0.
        // Last arriving CTA resets done_cnt[bh] = 0 so zeroing never repeats in CUDA graphs.
        err = cudaMemsetAsync(next_ptr, 0, alloc_bytes, stream);
        if (err != cudaSuccess) {
            cudaFree(next_ptr);
            return err;
        }
        arenas[dev].retire_current();
        arenas[dev].ptr = next_ptr;
        arenas[dev].capacity = alloc_bytes;
    }
    *out_ptr = arenas[dev].ptr;
    return cudaSuccess;
}

// Split-8 single-pass register-resident GDN decode kernel for kd==128, vd==128.
// Grid: (batch, v_heads, 8) -> 256 CTAs for batch=1 (saturates 188-SM Blackwell G4), 16 floats/thread.
template <bool StateIsBf16>
__global__ __launch_bounds__(128) void gdn_recurrent_decode_split8_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ nw,
    void* __restrict__ state_raw,
    uint16_t* __restrict__ output,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ o_tmp,
    float* __restrict__ ss_parts,
    int32_t* __restrict__ done_cnt,
    int qk_heads,
    int v_heads,
    float eps) {
    qwen::qwen_pdl_wait();

    const int seq = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int split_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int col = tid & 15;
    const int k_grp = tid >> 4; // 0..7
    const int k_start = k_grp * 16;
    const int col_base = split_idx * 16;

    const int slot = state_indices ? state_indices[seq] : seq;
    const int bh_slot = slot * v_heads + head;
    const int bh_batch = seq * v_heads + head;
    const int qh = head / (v_heads / qk_heads);

    __shared__ float s_scratch[8];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[16];
    __shared__ float s_red[8][16];
    __shared__ float s_decay_beta[2];
    __shared__ int32_t s_is_last;

    const int64_t qk_base = (static_cast<int64_t>(seq) * qk_heads + qh) * 128;
    const int64_t v_base = (static_cast<int64_t>(seq) * v_heads + head) * 128;
    const int64_t ab_idx = static_cast<int64_t>(seq) * v_heads + head;
    const int64_t head_elem_off = static_cast<int64_t>(bh_slot) * 128 * 128;
    void* s_head = StateIsBf16
        ? static_cast<void*>(static_cast<uint16_t*>(state_raw) + head_elem_off)
        : static_cast<void*>(static_cast<float*>(state_raw) + head_elem_off);

    const float qv = qwen::bf16_to_f32(__ldg(q + qk_base + tid));
    const float kv = qwen::bf16_to_f32(__ldg(k + qk_base + tid));
    const float ssq = qwen::block_sum(qv * qv, s_scratch);
    const float ssk = qwen::block_sum(kv * kv, s_scratch);

    if (tid == 0) {
        s_decay_beta[0] = expf(-expf(qwen::bf16_to_f32(__ldg(a_log + head))) *
            qwen::softplus(qwen::bf16_to_f32(__ldg(a + ab_idx)) + qwen::bf16_to_f32(__ldg(dt_bias + head))));
        s_decay_beta[1] = qwen::sigmoid(qwen::bf16_to_f32(__ldg(b + ab_idx)));
    }
    const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * 0.08838834764831844f;
    const float k_norm = qwen::f32_rsqrt_rn(ssk + 1e-6f);
    s_q[tid] = qv * q_scale;
    s_k[tid] = kv * k_norm;
    __syncthreads();

    const float decay = s_decay_beta[0];
    const float beta = s_decay_beta[1];

    float s_reg[16];
    float kv_acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r = k_start + i;
        const float sv = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(r) * 128 + col_base + col);
        s_reg[i] = sv;
        kv_acc = qwen::f32_fma_rn(sv, s_k[r] * decay, kv_acc);
    }
    s_red[k_grp][col] = kv_acc;
    __syncthreads();

    if (k_grp == 0) {
        const float kv_mem =
            ((s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col])) +
            ((s_red[4][col] + s_red[5][col]) + (s_red[6][col] + s_red[7][col]));
        const float v_val = qwen::bf16_to_f32(__ldg(v + v_base + col_base + col));
        s_delta[col] = (v_val - kv_mem) * beta;
    }
    __syncthreads();

    const float d_val = s_delta[col];
    float o_acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r = k_start + i;
        const float updated = qwen::f32_fma_rn(s_k[r], d_val, s_reg[i] * decay);
        gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(r) * 128 + col_base + col, updated);
        o_acc = qwen::f32_fma_rn(updated, s_q[r], o_acc);
    }
    s_red[k_grp][col] = o_acc;
    __syncthreads();

    if (tid < 32) {
        float ss_in = 0.0f;
        if (k_grp == 0) {
            const float out_col =
                ((s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col])) +
                ((s_red[4][col] + s_red[5][col]) + (s_red[6][col] + s_red[7][col]));
            o_tmp[static_cast<int64_t>(bh_batch) * 128 + col_base + col] = out_col;
            ss_in = out_col * out_col;
        }
        const float ss_part = qwen::warp_sum(ss_in);
        if (tid == 0) {
            ss_parts[static_cast<int64_t>(bh_batch) * 8 + split_idx] = ss_part;
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const int32_t old = atomicAdd(done_cnt + bh_batch, 1);
        s_is_last = (old == 7) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) {
            done_cnt[bh_batch] = 0;
        }
        const float out_val = ldcg_f32(o_tmp + static_cast<int64_t>(bh_batch) * 128 + tid);
        float p_ss = 0.0f;
        if (tid < 8) {
            p_ss = ldcg_f32(ss_parts + static_cast<int64_t>(bh_batch) * 8 + tid);
        }
        if (tid < 32) {
            const float sum_ss = qwen::warp_sum(p_ss);
            if (tid == 0) s_scratch[0] = sum_ss;
        }
        __syncthreads();
        const float output_ss = s_scratch[0];

        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(output_ss, 128.0f) + eps);
        const uint16_t normed = qwen::f32_to_bf16(out_val * rstd);
        const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * qwen::bf16_to_f32(__ldg(nw + tid)));
        const float val = qwen::bf16_to_f32(weighted) * qwen::sigmoid(qwen::bf16_to_f32(__ldg(z + v_base + tid)));
        output[v_base + tid] = qwen::f32_to_bf16(val);
    }

    qwen::qwen_pdl_trigger();
}

// Split-4 single-pass register-resident GDN decode kernel for kd==128, vd==128.
// Grid: (batch, v_heads, 4) -> 128 CTAs for batch=1 (saturates L4 58 SMs & A100 108 SMs).
// Each CTA owns 32 contiguous columns; each thread holds 32 floats of S in registers
// (1 global load + 1 global store of S, 33% less HBM traffic, 0 register spills).
template <bool StateIsBf16>
__global__ __launch_bounds__(128) void gdn_recurrent_decode_split4_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ nw,
    void* __restrict__ state_raw,
    uint16_t* __restrict__ output,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ o_tmp,
    float* __restrict__ ss_parts,
    int32_t* __restrict__ done_cnt,
    int qk_heads,
    int v_heads,
    float eps) {
    qwen::qwen_pdl_wait();

    const int seq = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int split_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int col = tid & 31;
    const int k_grp = tid >> 5; // 0..3
    const int k_start = k_grp * 32;
    const int col_base = split_idx * 32;

    const int slot = state_indices ? state_indices[seq] : seq;
    const int bh_slot = slot * v_heads + head;
    const int bh_batch = seq * v_heads + head;
    const int qh = head / (v_heads / qk_heads);

    __shared__ float s_scratch[8];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[32];
    __shared__ float s_red[4][32];
    __shared__ float s_decay_beta[2];
    __shared__ int32_t s_is_last;

    const int64_t qk_base = (static_cast<int64_t>(seq) * qk_heads + qh) * 128;
    const int64_t v_base = (static_cast<int64_t>(seq) * v_heads + head) * 128;
    const int64_t ab_idx = static_cast<int64_t>(seq) * v_heads + head;
    const int64_t head_elem_off = static_cast<int64_t>(bh_slot) * 128 * 128;
    void* s_head = StateIsBf16
        ? static_cast<void*>(static_cast<uint16_t*>(state_raw) + head_elem_off)
        : static_cast<void*>(static_cast<float*>(state_raw) + head_elem_off);

    const float qv = qwen::bf16_to_f32(__ldg(q + qk_base + tid));
    const float kv = qwen::bf16_to_f32(__ldg(k + qk_base + tid));
    const float ssq = qwen::block_sum(qv * qv, s_scratch);
    const float ssk = qwen::block_sum(kv * kv, s_scratch);

    if (tid == 0) {
        s_decay_beta[0] = expf(-expf(qwen::bf16_to_f32(__ldg(a_log + head))) *
            qwen::softplus(qwen::bf16_to_f32(__ldg(a + ab_idx)) + qwen::bf16_to_f32(__ldg(dt_bias + head))));
        s_decay_beta[1] = qwen::sigmoid(qwen::bf16_to_f32(__ldg(b + ab_idx)));
    }
    const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * 0.08838834764831844f; // rsqrt(128)
    const float k_norm = qwen::f32_rsqrt_rn(ssk + 1e-6f);
    s_q[tid] = qv * q_scale;
    s_k[tid] = kv * k_norm;
    __syncthreads();

    const float decay = s_decay_beta[0];
    const float beta = s_decay_beta[1];

    // Pass 1: Load 32 state elements per thread ONCE into registers + accumulate kv_mem
    float s_reg[32];
    float kv_acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int r = k_start + i;
        const float sv = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(r) * 128 + col_base + col);
        s_reg[i] = sv;
        kv_acc = qwen::f32_fma_rn(sv, s_k[r] * decay, kv_acc);
    }
    s_red[k_grp][col] = kv_acc;
    __syncthreads();

    if (k_grp == 0) {
        const float kv_mem = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
        const float v_val = qwen::bf16_to_f32(__ldg(v + v_base + col_base + col));
        s_delta[col] = (v_val - kv_mem) * beta;
    }
    __syncthreads();

    // Pass 2: In-register state update + single global store + o accumulation
    const float d_val = s_delta[col];
    float o_acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int r = k_start + i;
        const float updated = qwen::f32_fma_rn(s_k[r], d_val, s_reg[i] * decay);
        gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(r) * 128 + col_base + col, updated);
        o_acc = qwen::f32_fma_rn(updated, s_q[r], o_acc);
    }
    s_red[k_grp][col] = o_acc;
    __syncthreads();

    if (k_grp == 0) {
        const float out_col = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
        o_tmp[static_cast<int64_t>(bh_batch) * 128 + col_base + col] = out_col;
        const float ss_part = qwen::warp_sum(out_col * out_col);
        if (col == 0) {
            ss_parts[static_cast<int64_t>(bh_batch) * 4 + split_idx] = ss_part;
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const int32_t old = atomicAdd(done_cnt + bh_batch, 1);
        s_is_last = (old == 3) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) {
            done_cnt[bh_batch] = 0;
        }
        const float out_val = ldcg_f32(o_tmp + static_cast<int64_t>(bh_batch) * 128 + tid);
        float p_ss = 0.0f;
        if (tid < 4) {
            p_ss = ldcg_f32(ss_parts + static_cast<int64_t>(bh_batch) * 4 + tid);
        }
        float output_ss = qwen::warp_sum(p_ss);
        if (tid == 0) s_scratch[0] = output_ss;
        __syncthreads();
        output_ss = s_scratch[0];

        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(output_ss, 128.0f) + eps);
        const uint16_t normed = qwen::f32_to_bf16(out_val * rstd);
        const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * qwen::bf16_to_f32(__ldg(nw + tid)));
        const float val = qwen::bf16_to_f32(weighted) * qwen::sigmoid(qwen::bf16_to_f32(__ldg(z + v_base + tid)));
        output[v_base + tid] = qwen::f32_to_bf16(val);
    }

    qwen::qwen_pdl_trigger();
}

// Single-CTA register-resident GDN decode kernel (when batch * v_heads >= 96 or general kd, vd).
template <bool StateIsBf16>
__global__ __launch_bounds__(128) void gdn_recurrent_decode_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ nw,
    void* __restrict__ state_raw,
    uint16_t* __restrict__ output,
    const int32_t* __restrict__ state_indices,
    int qk_heads,
    int v_heads,
    int kd,
    int vd,
    float eps) {
    qwen::qwen_pdl_wait();

    const int seq = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = state_indices ? state_indices[seq] : seq;
    const int bh = slot * v_heads + head;
    const int qh = head / (v_heads / qk_heads);

    __shared__ float s_scratch[8];
    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_delta[256];
    __shared__ float s_red[8][128];
    __shared__ float s_decay_beta[2];

    const int64_t qk_base = (static_cast<int64_t>(seq) * qk_heads + qh) * kd;
    const int64_t v_base = (static_cast<int64_t>(seq) * v_heads + head) * vd;
    const int64_t ab_idx = static_cast<int64_t>(seq) * v_heads + head;
    const int64_t head_elem_off = static_cast<int64_t>(bh) * kd * vd;
    void* s_head = StateIsBf16
        ? static_cast<void*>(static_cast<uint16_t*>(state_raw) + head_elem_off)
        : static_cast<void*>(static_cast<float*>(state_raw) + head_elem_off);

    float ssq = 0.0f;
    float ssk = 0.0f;
    for (int j = tid; j < kd; j += 128) {
        const float qv = qwen::bf16_to_f32(q[qk_base + j]);
        const float kv = qwen::bf16_to_f32(k[qk_base + j]);
        s_q[j] = qv;
        s_k[j] = kv;
        ssq = qwen::f32_fma_rn(qv, qv, ssq);
        ssk = qwen::f32_fma_rn(kv, kv, ssk);
    }
    ssq = qwen::block_sum(ssq, s_scratch);
    ssk = qwen::block_sum(ssk, s_scratch);

    if (tid == 0) {
        s_decay_beta[0] = expf(-expf(qwen::bf16_to_f32(a_log[head])) *
            qwen::softplus(qwen::bf16_to_f32(a[ab_idx]) + qwen::bf16_to_f32(dt_bias[head])));
        s_decay_beta[1] = qwen::sigmoid(qwen::bf16_to_f32(b[ab_idx]));
    }
    const float q_norm = qwen::f32_rsqrt_rn(ssq + 1e-6f);
    const float k_norm = qwen::f32_rsqrt_rn(ssk + 1e-6f);
    const float q_scale = q_norm * qwen::f32_rsqrt_rn(static_cast<float>(kd));

    for (int j = tid; j < kd; j += 128) {
        s_q[j] *= q_scale;
        s_k[j] *= k_norm;
    }
    __syncthreads();

    const float decay = s_decay_beta[0];
    const float beta = s_decay_beta[1];

    float out_val = 0.0f;
    const uintptr_t align_mask = StateIsBf16 ? 15u : 31u;
    const bool fast_128 = (kd == 128) && (vd == 128) &&
        ((reinterpret_cast<uintptr_t>(s_head) & align_mask) == 0u);

    if (fast_128) {
        // 128 threads = 8 row-groups x 16 column-groups of 8 elements.
        // Single global load of S into s_reg[16] + single global store!
        const int cg = tid & 15;
        const int rg = tid >> 4;
        const int col0 = cg * 8;

        qwen::Float8 s_reg[16];
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int r = rg + it * 8;
            const qwen::Float8 sv = gdn_load_state8<StateIsBf16>(s_head, static_cast<int64_t>(r) * 128 + col0);
            s_reg[it] = sv;
            const float kd_val = s_k[r] * decay;
            acc[0] = qwen::f32_fma_rn(sv.lo.x, kd_val, acc[0]);
            acc[1] = qwen::f32_fma_rn(sv.lo.y, kd_val, acc[1]);
            acc[2] = qwen::f32_fma_rn(sv.lo.z, kd_val, acc[2]);
            acc[3] = qwen::f32_fma_rn(sv.lo.w, kd_val, acc[3]);
            acc[4] = qwen::f32_fma_rn(sv.hi.x, kd_val, acc[4]);
            acc[5] = qwen::f32_fma_rn(sv.hi.y, kd_val, acc[5]);
            acc[6] = qwen::f32_fma_rn(sv.hi.z, kd_val, acc[6]);
            acc[7] = qwen::f32_fma_rn(sv.hi.w, kd_val, acc[7]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[rg][col0 + i] = acc[i];
        }
        __syncthreads();

        float kv_mem = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            kv_mem += s_red[g][tid];
        }
        const float v_val = qwen::bf16_to_f32(v[v_base + tid]);
        s_delta[tid] = (v_val - kv_mem) * beta;
        __syncthreads();

        float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float d0 = s_delta[col0 + 0];
        const float d1 = s_delta[col0 + 1];
        const float d2 = s_delta[col0 + 2];
        const float d3 = s_delta[col0 + 3];
        const float d4 = s_delta[col0 + 4];
        const float d5 = s_delta[col0 + 5];
        const float d6 = s_delta[col0 + 6];
        const float d7 = s_delta[col0 + 7];

        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int r = rg + it * 8;
            qwen::Float8 sv = s_reg[it];
            const float kr = s_k[r];
            const float qr = s_q[r];
            sv.lo.x = qwen::f32_fma_rn(kr, d0, sv.lo.x * decay);
            sv.lo.y = qwen::f32_fma_rn(kr, d1, sv.lo.y * decay);
            sv.lo.z = qwen::f32_fma_rn(kr, d2, sv.lo.z * decay);
            sv.lo.w = qwen::f32_fma_rn(kr, d3, sv.lo.w * decay);
            sv.hi.x = qwen::f32_fma_rn(kr, d4, sv.hi.x * decay);
            sv.hi.y = qwen::f32_fma_rn(kr, d5, sv.hi.y * decay);
            sv.hi.z = qwen::f32_fma_rn(kr, d6, sv.hi.z * decay);
            sv.hi.w = qwen::f32_fma_rn(kr, d7, sv.hi.w * decay);
            gdn_store_state8<StateIsBf16>(s_head, static_cast<int64_t>(r) * 128 + col0, sv);

            o_acc[0] = qwen::f32_fma_rn(sv.lo.x, qr, o_acc[0]);
            o_acc[1] = qwen::f32_fma_rn(sv.lo.y, qr, o_acc[1]);
            o_acc[2] = qwen::f32_fma_rn(sv.lo.z, qr, o_acc[2]);
            o_acc[3] = qwen::f32_fma_rn(sv.lo.w, qr, o_acc[3]);
            o_acc[4] = qwen::f32_fma_rn(sv.hi.x, qr, o_acc[4]);
            o_acc[5] = qwen::f32_fma_rn(sv.hi.y, qr, o_acc[5]);
            o_acc[6] = qwen::f32_fma_rn(sv.hi.z, qr, o_acc[6]);
            o_acc[7] = qwen::f32_fma_rn(sv.hi.w, qr, o_acc[7]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[rg][col0 + i] = o_acc[i];
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            out_val += s_red[g][tid];
        }
        __syncthreads();

        const float output_ss = qwen::block_sum(out_val * out_val, s_scratch);
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(output_ss, 128.0f) + eps);
        const uint16_t normed = qwen::f32_to_bf16(out_val * rstd);
        const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * qwen::bf16_to_f32(nw[tid]));
        const float val = qwen::bf16_to_f32(weighted) * qwen::sigmoid(qwen::bf16_to_f32(z[v_base + tid]));
        output[v_base + tid] = qwen::f32_to_bf16(val);
    } else {
        auto load_s = [&](int64_t idx) -> float {
            return StateIsBf16
                ? qwen::bf16_to_f32(static_cast<const uint16_t*>(s_head)[idx])
                : static_cast<const float*>(s_head)[idx];
        };
        auto store_s = [&](int64_t idx, float val) {
            if constexpr (StateIsBf16) {
                static_cast<uint16_t*>(s_head)[idx] = qwen::f32_to_bf16(val);
            } else {
                static_cast<float*>(s_head)[idx] = val;
            }
        };
        for (int col = tid; col < vd; col += 128) {
            float kv_mem = 0.0f;
            for (int r = 0; r < kd; ++r) {
                kv_mem = qwen::f32_fma_rn(load_s(static_cast<int64_t>(r) * vd + col) * decay, s_k[r], kv_mem);
            }
            s_delta[col] = (qwen::bf16_to_f32(v[v_base + col]) - kv_mem) * beta;
        }
        __syncthreads();

        float* s_out = &s_red[0][0];
        for (int col = tid; col < vd; col += 128) {
            const float d_col = s_delta[col];
            float o_acc = 0.0f;
            for (int r = 0; r < kd; ++r) {
                const int64_t idx = static_cast<int64_t>(r) * vd + col;
                const float updated = qwen::f32_fma_rn(s_k[r], d_col, load_s(idx) * decay);
                store_s(idx, updated);
                o_acc = qwen::f32_fma_rn(updated, s_q[r], o_acc);
            }
            s_out[col] = o_acc;
        }
        __syncthreads();

        float output_ss = 0.0f;
        for (int j = tid; j < vd; j += 128) {
            output_ss = qwen::f32_fma_rn(s_out[j], s_out[j], output_ss);
        }
        output_ss = qwen::block_sum(output_ss, s_scratch);
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(output_ss, static_cast<float>(vd)) + eps);
        for (int j = tid; j < vd; j += 128) {
            const uint16_t normed = qwen::f32_to_bf16(s_out[j] * rstd);
            const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * qwen::bf16_to_f32(nw[j]));
            const float val = qwen::bf16_to_f32(weighted) * qwen::sigmoid(qwen::bf16_to_f32(z[v_base + j]));
            output[v_base + j] = qwen::f32_to_bf16(val);
        }
    }

    qwen::qwen_pdl_trigger();
}

// High-occupancy 256-thread single-CTA GDN decode kernel for kd==128, vd==128 when batch * v_heads >= 96.
// Halves per-thread state registers (8 rows/thread = 64 floats vs 16 rows/thread = 128 floats)
// to eliminate register pressure / low occupancy on unified-memory and high-batch decode.
template <bool StateIsBf16>
__global__ __launch_bounds__(256) void gdn_recurrent_decode_256_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ nw,
    void* __restrict__ state_raw,
    uint16_t* __restrict__ output,
    const int32_t* __restrict__ state_indices,
    int qk_heads,
    int v_heads,
    float eps) {
    qwen::qwen_pdl_wait();

    const int seq = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = state_indices ? state_indices[seq] : seq;
    const int bh = slot * v_heads + head;
    const int qh = head / (v_heads / qk_heads);

    __shared__ float s_scratch[8];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[128];
    __shared__ float s_red[16][128];
    __shared__ float s_decay_beta[2];

    const int64_t qk_base = (static_cast<int64_t>(seq) * qk_heads + qh) * 128;
    const int64_t v_base = (static_cast<int64_t>(seq) * v_heads + head) * 128;
    const int64_t ab_idx = static_cast<int64_t>(seq) * v_heads + head;
    const int64_t head_elem_off = static_cast<int64_t>(bh) * 128 * 128;
    void* s_head = StateIsBf16
        ? static_cast<void*>(static_cast<uint16_t*>(state_raw) + head_elem_off)
        : static_cast<void*>(static_cast<float*>(state_raw) + head_elem_off);

    float ssq = 0.0f;
    float ssk = 0.0f;
    if (tid < 128) {
        const float qv = qwen::bf16_to_f32(q[qk_base + tid]);
        const float kv = qwen::bf16_to_f32(k[qk_base + tid]);
        s_q[tid] = qv;
        s_k[tid] = kv;
        ssq = qwen::f32_fma_rn(qv, qv, 0.0f);
        ssk = qwen::f32_fma_rn(kv, kv, 0.0f);
    }
    ssq = qwen::block_sum(ssq, s_scratch);
    ssk = qwen::block_sum(ssk, s_scratch);

    if (tid == 0) {
        s_decay_beta[0] = expf(-expf(qwen::bf16_to_f32(a_log[head])) *
            qwen::softplus(qwen::bf16_to_f32(a[ab_idx]) + qwen::bf16_to_f32(dt_bias[head])));
        s_decay_beta[1] = qwen::sigmoid(qwen::bf16_to_f32(b[ab_idx]));
    }
    if (tid < 128) {
        const float q_norm = qwen::f32_rsqrt_rn(ssq + 1e-6f);
        const float k_norm = qwen::f32_rsqrt_rn(ssk + 1e-6f);
        const float q_scale = q_norm * qwen::f32_rsqrt_rn(128.0f);
        s_q[tid] *= q_scale;
        s_k[tid] *= k_norm;
    }
    __syncthreads();

    const float decay = s_decay_beta[0];
    const float beta = s_decay_beta[1];

    // 256 threads = 16 row-groups (rg = 0..15) x 16 col-groups of 8 (cg = 0..15).
    const int cg = tid & 15;
    const int rg = tid >> 4;
    const int col0 = cg * 8;

    qwen::Float8 s_reg[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = rg + it * 16;
        qwen::Float8 sv;
        if constexpr (StateIsBf16) {
            const uint16_t* p = static_cast<const uint16_t*>(s_head) + static_cast<int64_t>(r) * 128 + col0;
            const uint4 raw = qwen::ld_global_evict_first_uint4(p);
            sv.lo.x = qwen::bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
            sv.lo.y = qwen::bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            sv.lo.z = qwen::bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
            sv.lo.w = qwen::bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
            sv.hi.x = qwen::bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
            sv.hi.y = qwen::bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
            sv.hi.z = qwen::bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
            sv.hi.w = qwen::bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
        } else {
            sv = gdn_load_state8<false>(s_head, static_cast<int64_t>(r) * 128 + col0);
        }
        s_reg[it] = sv;
        const float kd_val = s_k[r] * decay;
        acc[0] = qwen::f32_fma_rn(sv.lo.x, kd_val, acc[0]);
        acc[1] = qwen::f32_fma_rn(sv.lo.y, kd_val, acc[1]);
        acc[2] = qwen::f32_fma_rn(sv.lo.z, kd_val, acc[2]);
        acc[3] = qwen::f32_fma_rn(sv.lo.w, kd_val, acc[3]);
        acc[4] = qwen::f32_fma_rn(sv.hi.x, kd_val, acc[4]);
        acc[5] = qwen::f32_fma_rn(sv.hi.y, kd_val, acc[5]);
        acc[6] = qwen::f32_fma_rn(sv.hi.z, kd_val, acc[6]);
        acc[7] = qwen::f32_fma_rn(sv.hi.w, kd_val, acc[7]);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[rg][col0 + i] = acc[i];
    }
    __syncthreads();

    if (tid < 128) {
        float kv_mem = 0.0f;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            kv_mem += s_red[g][tid];
        }
        const float v_val = qwen::bf16_to_f32(v[v_base + tid]);
        s_delta[tid] = (v_val - kv_mem) * beta;
    }
    __syncthreads();

    float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float d0 = s_delta[col0 + 0];
    const float d1 = s_delta[col0 + 1];
    const float d2 = s_delta[col0 + 2];
    const float d3 = s_delta[col0 + 3];
    const float d4 = s_delta[col0 + 4];
    const float d5 = s_delta[col0 + 5];
    const float d6 = s_delta[col0 + 6];
    const float d7 = s_delta[col0 + 7];

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = rg + it * 16;
        qwen::Float8 sv = s_reg[it];
        const float kr = s_k[r];
        const float qr = s_q[r];
        sv.lo.x = qwen::f32_fma_rn(kr, d0, sv.lo.x * decay);
        sv.lo.y = qwen::f32_fma_rn(kr, d1, sv.lo.y * decay);
        sv.lo.z = qwen::f32_fma_rn(kr, d2, sv.lo.z * decay);
        sv.lo.w = qwen::f32_fma_rn(kr, d3, sv.lo.w * decay);
        sv.hi.x = qwen::f32_fma_rn(kr, d4, sv.hi.x * decay);
        sv.hi.y = qwen::f32_fma_rn(kr, d5, sv.hi.y * decay);
        sv.hi.z = qwen::f32_fma_rn(kr, d6, sv.hi.z * decay);
        sv.hi.w = qwen::f32_fma_rn(kr, d7, sv.hi.w * decay);
        gdn_store_state8<StateIsBf16>(s_head, static_cast<int64_t>(r) * 128 + col0, sv);

        o_acc[0] = qwen::f32_fma_rn(sv.lo.x, qr, o_acc[0]);
        o_acc[1] = qwen::f32_fma_rn(sv.lo.y, qr, o_acc[1]);
        o_acc[2] = qwen::f32_fma_rn(sv.lo.z, qr, o_acc[2]);
        o_acc[3] = qwen::f32_fma_rn(sv.lo.w, qr, o_acc[3]);
        o_acc[4] = qwen::f32_fma_rn(sv.hi.x, qr, o_acc[4]);
        o_acc[5] = qwen::f32_fma_rn(sv.hi.y, qr, o_acc[5]);
        o_acc[6] = qwen::f32_fma_rn(sv.hi.z, qr, o_acc[6]);
        o_acc[7] = qwen::f32_fma_rn(sv.hi.w, qr, o_acc[7]);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[rg][col0 + i] = o_acc[i];
    }
    __syncthreads();

    float out_val = 0.0f;
    float sq_val = 0.0f;
    if (tid < 128) {
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            out_val += s_red[g][tid];
        }
        sq_val = out_val * out_val;
    }
    const float output_ss = qwen::block_sum(sq_val, s_scratch);
    if (tid < 128) {
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(output_ss, 128.0f) + eps);
        const uint16_t normed = qwen::f32_to_bf16(out_val * rstd);
        const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * qwen::bf16_to_f32(nw[tid]));
        const float val = qwen::bf16_to_f32(weighted) * qwen::sigmoid(qwen::bf16_to_f32(z[v_base + tid]));
        output[v_base + tid] = qwen::f32_to_bf16(val);
    }

    qwen::qwen_pdl_trigger();
}

template <typename T, typename O>
__global__ void recurrent_step_kernel(
    const T* q, const T* k, const T* v, const T* z,
    const T* a, const T* b, const T* a_log, const T* dt_bias, const T* nw,
    float* state, O* output, float* intermediate,
    int batch, int tokens, int qk_heads, int v_heads, int kd, int vd, float eps) {
    qwen::qwen_pdl_wait();
    __shared__ float scratch[8];
    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float kv_mem_by_v[256];
    __shared__ float token_output[256];
    const int bh = blockIdx.x;
    const int seq = bh / v_heads;
    const int head = bh % v_heads;
    const int qh = head / (v_heads / qk_heads);
    const int state_count = kd * vd;
    float* s = state + static_cast<int64_t>(bh) * state_count;
    if (intermediate) {
        for (int i = threadIdx.x; i < state_count; i += blockDim.x) {
            intermediate[static_cast<int64_t>(bh) * state_count + i] = s[i];
        }
    }
    const float inv_sqrt_kd = qwen::f32_rsqrt_rn(static_cast<float>(kd));
    for (int t = 0; t < tokens; ++t) {
        const int token = t * batch + seq;
        const int64_t qk_base = (static_cast<int64_t>(token) * qk_heads + qh) * kd;
        const int64_t v_base = (static_cast<int64_t>(token) * v_heads + head) * vd;
        float ssq = 0.0f, ssk = 0.0f;
        for (int j = threadIdx.x; j < kd; j += blockDim.x) {
            const float qv = sample_f32(q, qk_base + j);
            const float kv = sample_f32(k, qk_base + j);
            s_q[j] = qv;
            s_k[j] = kv;
            ssq = qwen::f32_fma_rn(qv, qv, ssq);
            ssk = qwen::f32_fma_rn(kv, kv, ssk);
        }
        ssq = qwen::block_sum(ssq, scratch);
        ssk = qwen::block_sum(ssk, scratch);
        const float decay = expf(-expf(sample_f32(a_log, head)) *
            qwen::softplus(sample_f32(a, (static_cast<int64_t>(token) * v_heads) + head) + sample_f32(dt_bias, head)));
        const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * inv_sqrt_kd;
        const float k_norm = qwen::f32_rsqrt_rn(ssk + 1e-6f);
        const float beta = qwen::sigmoid(sample_f32(b, static_cast<int64_t>(token) * v_heads + head));
        for (int j = threadIdx.x; j < kd; j += blockDim.x) {
            s_q[j] *= q_scale;
            s_k[j] *= k_norm;
        }
        __syncthreads();

        for (int col = threadIdx.x; col < vd; col += blockDim.x) {
            float kv_mem = 0.0f;
            for (int r = 0; r < kd; ++r) {
                kv_mem = qwen::f32_fma_rn(s[r * vd + col] * decay, s_k[r], kv_mem);
            }
            kv_mem_by_v[col] = (sample_f32(v, v_base + col) - kv_mem) * beta;
        }
        __syncthreads();
        for (int col = threadIdx.x; col < vd; col += blockDim.x) {
            const float delta = kv_mem_by_v[col];
            float result = 0.0f;
            for (int r = 0; r < kd; ++r) {
                const int idx = r * vd + col;
                const float updated = qwen::f32_fma_rn(s_k[r], delta, s[idx] * decay);
                s[idx] = updated;
                result = qwen::f32_fma_rn(updated, s_q[r], result);
            }
            token_output[col] = result;
        }
        __syncthreads();
        float output_ss = 0.0f;
        for (int j = threadIdx.x; j < vd; j += blockDim.x) {
            output_ss = qwen::f32_fma_rn(token_output[j], token_output[j], output_ss);
        }
        output_ss = qwen::block_sum(output_ss, scratch);
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(output_ss, static_cast<float>(vd)) + eps);
        for (int j = threadIdx.x; j < vd; j += blockDim.x) {
            const uint16_t normed = qwen::f32_to_bf16(token_output[j] * rstd);
            const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * sample_f32(nw, j));
            const float val = qwen::bf16_to_f32(weighted) * qwen::sigmoid(sample_f32(z, v_base + j));
            if constexpr (std::is_same<O, uint16_t>::value) output[v_base + j] = qwen::f32_to_bf16(val);
            else output[v_base + j] = val;
        }
        if (intermediate) {
            float* dest = intermediate + (static_cast<int64_t>(t + 1) * batch * v_heads + bh) * state_count;
            for (int i = threadIdx.x; i < state_count; i += blockDim.x) dest[i] = s[i];
        }
        __syncthreads();
    }
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 4-Stage Windowed FLA Chunkwise Prefill (chunk_size = 64)
// Uses bounded chunk-window staging (<= 128 MiB, halves on tight VRAM) so 16K+
// prefill never OOMs on L4 while keeping single-window speed for <= 2048 chunks.
// ---------------------------------------------------------------------------

__global__ void gdn_build_chunk_map_kernel(
    const int32_t* __restrict__ cu_seqlens,
    int32_t sequences,
    int32_t max_chunks,
    GdnChunkDesc* __restrict__ chunk_descs,
    int32_t* __restrict__ seq_chunk_offsets,
    int32_t* __restrict__ total_chunks_out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int32_t c_idx = 0;
    for (int32_t s = 0; s < sequences; ++s) {
        seq_chunk_offsets[s] = c_idx;
        const int32_t start = cu_seqlens[s];
        const int32_t end = cu_seqlens[s + 1];
        for (int32_t pos = start; pos < end; pos += kGdnChunkSize) {
            if (c_idx < max_chunks) {
                chunk_descs[c_idx] = GdnChunkDesc{s, pos, min(kGdnChunkSize, end - pos)};
                ++c_idx;
            }
        }
    }
    seq_chunk_offsets[sequences] = c_idx;
    total_chunks_out[0] = c_idx;
    qwen::qwen_pdl_trigger();
}

static __device__ __forceinline__ uint16_t gdn_f32_to_bf16_u16(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat16 bf = __float2bfloat16(v);
    return *reinterpret_cast<const uint16_t*>(&bf);
#else
    return qwen::f32_to_bf16(v);
#endif
}

static __device__ __forceinline__ uint32_t gdn_pack_bf16_2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    return static_cast<uint32_t>(qwen::f32_to_bf16(a)) |
           (static_cast<uint32_t>(qwen::f32_to_bf16(b)) << 16);
#endif
}

static __device__ __forceinline__ uint4 gdn_scale_bf16_u4(uint4 raw, float scale) {
    uint4 out;
    out.x = gdn_pack_bf16_2(
        qwen::bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)) * scale,
        qwen::bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)) * scale);
    out.y = gdn_pack_bf16_2(
        qwen::bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)) * scale,
        qwen::bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)) * scale);
    out.z = gdn_pack_bf16_2(
        qwen::bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu)) * scale,
        qwen::bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)) * scale);
    out.w = gdn_pack_bf16_2(
        qwen::bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu)) * scale,
        qwen::bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)) * scale);
    return out;
}

// Stage 1 (windowed): per-head L2-norm + q/sqrt(kd), beta = sigmoid(b), g_cum = inclusive cumsum(g_t).
// Grid: (win_chunks, v_heads), Block: 128 threads (4 warps).
// OutBf16=true writes compact BF16 q_norm/k_norm (2x less workspace traffic on the TC fast path).
template <bool OutBf16>
__global__ __launch_bounds__(128) void gdn_fla_stage1_cumsum_l2norm_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ total_chunks_dev,
    std::conditional_t<OutBf16, uint16_t, float>* __restrict__ q_norm_out,
    std::conditional_t<OutBf16, uint16_t, float>* __restrict__ k_norm_out,
    float* __restrict__ g_cum_out,
    float* __restrict__ beta_out,
    int32_t win_base,
    int32_t qk_heads,
    int32_t v_heads,
    int32_t kd) {
    qwen::qwen_pdl_wait();
    const int32_t local_c = static_cast<int32_t>(blockIdx.x);
    const int32_t c_idx = win_base + local_c;
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (c_idx >= total_chunks_dev[0]) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const GdnChunkDesc desc = chunk_descs[c_idx];
    const int32_t q_per_k = v_heads / qk_heads;
    const int32_t qh = head / q_per_k;
    const bool write_qk = (head % q_per_k) == 0;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;

    if (write_qk) {
        const float inv_sqrt_kd = qwen::f32_rsqrt_rn(static_cast<float>(kd));
        const bool qk_vec4 = (kd == 128) &&
            (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)) & 7u) == 0u);
        if (qk_vec4) {
            const int32_t j4 = lane * 4;
            for (int32_t t = warp; t < desc.len; t += 4) {
                const int64_t qk_in = (static_cast<int64_t>(desc.start + t) * qk_heads + qh) * 128;
                const int64_t qk_out = ((static_cast<int64_t>(local_c) * kGdnChunkSize + t) * qk_heads + qh) * 128;
                const uint2 qr = __ldg(reinterpret_cast<const uint2*>(q + qk_in + j4));
                const uint2 kr = __ldg(reinterpret_cast<const uint2*>(k + qk_in + j4));
                const float q0 = qwen::bf16_to_f32(static_cast<uint16_t>(qr.x & 0xFFFFu));
                const float q1 = qwen::bf16_to_f32(static_cast<uint16_t>(qr.x >> 16));
                const float q2 = qwen::bf16_to_f32(static_cast<uint16_t>(qr.y & 0xFFFFu));
                const float q3 = qwen::bf16_to_f32(static_cast<uint16_t>(qr.y >> 16));
                const float k0 = qwen::bf16_to_f32(static_cast<uint16_t>(kr.x & 0xFFFFu));
                const float k1 = qwen::bf16_to_f32(static_cast<uint16_t>(kr.x >> 16));
                const float k2 = qwen::bf16_to_f32(static_cast<uint16_t>(kr.y & 0xFFFFu));
                const float k3 = qwen::bf16_to_f32(static_cast<uint16_t>(kr.y >> 16));

                float ssq = qwen::f32_fma_rn(q0, q0, 0.0f);
                ssq = qwen::f32_fma_rn(q1, q1, ssq);
                ssq = qwen::f32_fma_rn(q2, q2, ssq);
                ssq = qwen::f32_fma_rn(q3, q3, ssq);
                float ssk = qwen::f32_fma_rn(k0, k0, 0.0f);
                ssk = qwen::f32_fma_rn(k1, k1, ssk);
                ssk = qwen::f32_fma_rn(k2, k2, ssk);
                ssk = qwen::f32_fma_rn(k3, k3, ssk);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, off);
                    ssk += __shfl_xor_sync(0xFFFFFFFFu, ssk, off);
                }
                const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * inv_sqrt_kd;
                const float k_scale = qwen::f32_rsqrt_rn(ssk + 1e-6f);
                if constexpr (OutBf16) {
                    uint2 qo, ko;
                    qo.x = gdn_pack_bf16_2(q0 * q_scale, q1 * q_scale);
                    qo.y = gdn_pack_bf16_2(q2 * q_scale, q3 * q_scale);
                    ko.x = gdn_pack_bf16_2(k0 * k_scale, k1 * k_scale);
                    ko.y = gdn_pack_bf16_2(k2 * k_scale, k3 * k_scale);
                    *reinterpret_cast<uint2*>(q_norm_out + qk_out + j4) = qo;
                    *reinterpret_cast<uint2*>(k_norm_out + qk_out + j4) = ko;
                } else {
                    *reinterpret_cast<float4*>(q_norm_out + qk_out + j4) =
                        make_float4(q0 * q_scale, q1 * q_scale, q2 * q_scale, q3 * q_scale);
                    *reinterpret_cast<float4*>(k_norm_out + qk_out + j4) =
                        make_float4(k0 * k_scale, k1 * k_scale, k2 * k_scale, k3 * k_scale);
                }
            }
        } else {
            for (int32_t t = warp; t < desc.len; t += 4) {
                const int64_t qk_in = (static_cast<int64_t>(desc.start + t) * qk_heads + qh) * kd;
                const int64_t qk_out = ((static_cast<int64_t>(local_c) * kGdnChunkSize + t) * qk_heads + qh) * kd;
                float ssq = 0.0f;
                float ssk = 0.0f;
                float q_r[8];
                float k_r[8];
                int32_t reg_idx = 0;
                for (int32_t j = lane; j < kd; j += 32, ++reg_idx) {
                    const float qv = qwen::bf16_to_f32(__ldg(q + qk_in + j));
                    const float kv = qwen::bf16_to_f32(__ldg(k + qk_in + j));
                    q_r[reg_idx] = qv;
                    k_r[reg_idx] = kv;
                    ssq = qwen::f32_fma_rn(qv, qv, ssq);
                    ssk = qwen::f32_fma_rn(kv, kv, ssk);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, off);
                    ssk += __shfl_xor_sync(0xFFFFFFFFu, ssk, off);
                }
                const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * inv_sqrt_kd;
                const float k_scale = qwen::f32_rsqrt_rn(ssk + 1e-6f);
                reg_idx = 0;
                for (int32_t j = lane; j < kd; j += 32, ++reg_idx) {
                    if constexpr (OutBf16) {
                        q_norm_out[qk_out + j] = gdn_f32_to_bf16_u16(q_r[reg_idx] * q_scale);
                        k_norm_out[qk_out + j] = gdn_f32_to_bf16_u16(k_r[reg_idx] * k_scale);
                    } else {
                        q_norm_out[qk_out + j] = q_r[reg_idx] * q_scale;
                        k_norm_out[qk_out + j] = k_r[reg_idx] * k_scale;
                    }
                }
            }
        }
    }

    // Parallel 2-warp inclusive prefix sum for g_cum + coalesced beta store.
    float g_val = 0.0f;
    if (tid < desc.len) {
        const int64_t ab_idx = static_cast<int64_t>(desc.start + tid) * v_heads + head;
        const float al = expf(qwen::bf16_to_f32(__ldg(a_log + head)));
        const float dt = qwen::bf16_to_f32(__ldg(dt_bias + head));
        const float av = qwen::bf16_to_f32(__ldg(a + ab_idx));
        const float bv = qwen::bf16_to_f32(__ldg(b + ab_idx));
        g_val = -al * qwen::softplus(av + dt);
        const int64_t cb_off = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize + tid;
        beta_out[cb_off] = qwen::sigmoid(bv);
    }
    __shared__ float s_w0_total;
    if (warp < 2) {
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xFFFFFFFFu, g_val, off);
            if (lane >= off) g_val += up;
        }
        if (tid == 31) {
            s_w0_total = g_val;
        }
    }
    __syncthreads();

    if (tid < desc.len) {
        if (warp == 1) {
            g_val += s_w0_total;
        }
        const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
        g_cum_out[cb_base + tid] = g_val;
    }
    qwen::qwen_pdl_trigger();
}

// Stage 2 (windowed): Build A[t,j] = beta[t]*exp(g_cum[t]-g_cum[j])*(k[t].k[j]) (j < t),
// solve T = (I+A)^{-1} via forward substitution in SMEM, and compute W and U.
// Grid: (win_chunks, v_heads), Block: 128 threads. Static SMEM ~26 KiB.
__global__ __launch_bounds__(128) void gdn_fla_stage2_wy_solve_kernel(
    const float* __restrict__ k_norm,
    const uint16_t* __restrict__ v,
    const float* __restrict__ g_cum,
    const float* __restrict__ beta,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ total_chunks_dev,
    float* __restrict__ w_out,
    float* __restrict__ u_out,
    int32_t win_base,
    int32_t qk_heads,
    int32_t v_heads,
    int32_t kd,
    int32_t vd) {
    qwen::qwen_pdl_wait();
    const int32_t local_c = static_cast<int32_t>(blockIdx.x);
    const int32_t c_idx = win_base + local_c;
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (c_idx >= total_chunks_dev[0]) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const GdnChunkDesc desc = chunk_descs[c_idx];
    const int32_t len = desc.len;
    const int32_t qh = head / (v_heads / qk_heads);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    __shared__ float s_A[64][65];
    __shared__ float s_tile[64][33];
    __shared__ float s_g[64];
    __shared__ float s_b[64];

    const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
    if (tid < len) {
        s_g[tid] = g_cum[cb_base + tid];
        s_b[tid] = beta[cb_base + tid];
    }
    for (int32_t idx = tid; idx < 64 * 64; idx += 128) {
        const int32_t r = idx >> 6;
        const int32_t c = idx & 63;
        s_A[r][c] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (int32_t kb = 0; kb < kd; kb += 32) {
        const int32_t sw = min(32, kd - kb);
        if (sw == 32 && ((kd & 3) == 0)) {
            for (int32_t idx4 = tid; idx4 < len * 8; idx4 += 128) {
                const int32_t r = idx4 >> 3;
                const int32_t c4 = idx4 & 7;
                const int64_t k_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + r) * qk_heads + qh) * kd + kb;
                const float4 kv = __ldg(reinterpret_cast<const float4*>(k_norm + k_off) + c4);
                const int32_t c = c4 * 4;
                s_tile[r][c + 0] = kv.x;
                s_tile[r][c + 1] = kv.y;
                s_tile[r][c + 2] = kv.z;
                s_tile[r][c + 3] = kv.w;
            }
        } else {
            for (int32_t idx = tid; idx < len * sw; idx += 128) {
                const int32_t r = idx / sw;
                const int32_t c = idx % sw;
                const int64_t k_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + r) * qk_heads + qh) * kd + kb + c;
                s_tile[r][c] = k_norm[k_off];
            }
        }
        __syncthreads();

        for (int32_t idx = tid; idx < len * len; idx += 128) {
            const int32_t i = idx / len;
            const int32_t j = idx % len;
            if (j < i) {
                float dot = s_A[i][j];
                #pragma unroll 4
                for (int32_t c = 0; c < sw; ++c) {
                    dot = qwen::f32_fma_rn(s_tile[i][c], s_tile[j][c], dot);
                }
                s_A[i][j] = dot;
            }
        }
        __syncthreads();
    }

    for (int32_t idx = tid; idx < len * len; idx += 128) {
        const int32_t i = idx / len;
        const int32_t j = idx % len;
        if (j < i) {
            s_A[i][j] *= s_b[i] * expf(s_g[i] - s_g[j]);
        }
    }
    __syncthreads();

    for (int32_t i = 1; i < len; ++i) {
        if (i <= 32) {
            if (tid < 32) {
                float new_val = 0.0f;
                if (tid < i) {
                    const int32_t j = tid;
                    float sum = s_A[i][j];
                    for (int32_t m = j + 1; m < i; ++m) {
                        sum = qwen::f32_fma_rn(s_A[i][m], s_A[m][j], sum);
                    }
                    new_val = -sum;
                }
                __syncwarp();
                if (tid < i) {
                    s_A[i][tid] = new_val;
                }
                __syncwarp();
            }
            if (i == 32 && len > 33) {
                __syncthreads();
            }
        } else {
            float new_val = 0.0f;
            if (tid < i) {
                const int32_t j = tid;
                float sum = s_A[i][j];
                for (int32_t m = j + 1; m < i; ++m) {
                    sum = qwen::f32_fma_rn(s_A[i][m], s_A[m][j], sum);
                }
                new_val = -sum;
            }
            __syncthreads();
            if (tid < i) {
                s_A[i][tid] = new_val;
            }
            __syncthreads();
        }
    }
    if (len <= 33) {
        __syncthreads();
    }

    float* w_dst = w_out + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * kd;
    for (int32_t kb = 0; kb < kd; kb += 32) {
        const int32_t sw = min(32, kd - kb);
        for (int32_t idx = tid; idx < len * sw; idx += 128) {
            const int32_t j = idx / sw;
            const int32_t c = idx % sw;
            const int64_t k_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + j) * qk_heads + qh) * kd + kb + c;
            s_tile[j][c] = k_norm[k_off] * s_b[j] * expf(s_g[j]);
        }
        __syncthreads();

        for (int32_t idx = tid; idx < len * sw; idx += 128) {
            const int32_t i = idx / sw;
            const int32_t c = idx % sw;
            float sum = 0.0f;
            for (int32_t j = 0; j <= i; ++j) {
                sum = qwen::f32_fma_rn(s_A[i][j], s_tile[j][c], sum);
            }
            w_dst[static_cast<int64_t>(i) * kd + kb + c] = sum;
        }
        __syncthreads();
    }

    float* u_dst = u_out + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * vd;
    for (int32_t vb = 0; vb < vd; vb += 32) {
        const int32_t sw = min(32, vd - vb);
        for (int32_t idx = tid; idx < len * sw; idx += 128) {
            const int32_t j = idx / sw;
            const int32_t c = idx % sw;
            const int64_t v_off = (static_cast<int64_t>(desc.start + j) * v_heads + head) * vd + vb + c;
            s_tile[j][c] = qwen::bf16_to_f32(__ldg(v + v_off)) * s_b[j];
        }
        __syncthreads();

        for (int32_t idx = tid; idx < len * sw; idx += 128) {
            const int32_t i = idx / sw;
            const int32_t c = idx % sw;
            float sum = 0.0f;
            for (int32_t j = 0; j <= i; ++j) {
                sum = qwen::f32_fma_rn(s_A[i][j], s_tile[j][c], sum);
            }
            u_dst[static_cast<int64_t>(i) * vd + vb + c] = sum;
        }
        __syncthreads();
    }

    qwen::qwen_pdl_trigger();
}

// Tensor Core Stage 2 WY solve kernel for kd==128, vd==128 on sm_80+ (BF16 workspace).
// Uses uint4 BF16 loads (both K halves staged together in 1 barrier), warp-uniform lower-triangular
// MMA skips (37.5% fewer MMAs), exact FP32 2-level 32x32 block triangular inversion, and packed
// BF16 W/U stores (2x less HBM traffic). Static SMEM = 33,792 B -> 3 CTAs/SM on sm_120.
__global__ __launch_bounds__(128) void gdn_fla_stage2_wy_solve_tc_kernel(
    const uint16_t* __restrict__ k_norm,
    const uint16_t* __restrict__ v,
    const float* __restrict__ g_cum,
    const float* __restrict__ beta,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ total_chunks_dev,
    uint16_t* __restrict__ w_out,
    uint16_t* __restrict__ u_out,
    int32_t win_base,
    int32_t qk_heads,
    int32_t v_heads) {
    qwen::qwen_pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t local_c = static_cast<int32_t>(blockIdx.x);
    const int32_t c_idx = win_base + local_c;
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (c_idx >= total_chunks_dev[0]) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const GdnChunkDesc desc = chunk_descs[c_idx];
    const int32_t len = desc.len;
    const int32_t qh = head / (v_heads / qk_heads);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;

    __shared__ float s_A[64][65];
    __shared__ alignas(16) uint16_t s_Q_or_A[64 * 64];
    __shared__ union {
        alignas(16) uint16_t mat[64 * 64];
        float c32[32][33];
    } s_work;
    __shared__ float s_g[64];
    __shared__ float s_b[64];
    __shared__ float s_ks[64];

    const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
    if (tid < len) {
        const float gv = g_cum[cb_base + tid];
        const float bv = beta[cb_base + tid];
        s_g[tid] = gv;
        s_b[tid] = bv;
        s_ks[tid] = bv * expf(gv);
    }

    // 1. Stage both K[64][0..63] (-> s_Q_or_A) and K[64][64..127] (-> s_work.mat) via uint4 in 1 barrier.
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t idx8 = tid; idx8 < 64 * 8; idx8 += 128) {
        const int32_t r = idx8 >> 3;
        const int32_t c8 = idx8 & 7;
        const int32_t c = c8 << 3;
        const int32_t off = sm120_attn::swizzle_off<64>(r, c);
        if (r < len) {
            const int64_t k_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + r) * qk_heads + qh) * 128;
            *reinterpret_cast<uint4*>(s_Q_or_A + off) =
                __ldg(reinterpret_cast<const uint4*>(k_norm + k_off) + c8);
            *reinterpret_cast<uint4*>(s_work.mat + off) =
                __ldg(reinterpret_cast<const uint4*>(k_norm + k_off + 64) + c8);
        } else {
            *reinterpret_cast<uint4*>(s_Q_or_A + off) = zero4;
            *reinterpret_cast<uint4*>(s_work.mat + off) = zero4;
        }
    }
    __syncthreads();

    // Lower-triangular K @ K^T (64x128 @ 128x64): skip nt2 > warp (strictly upper triangle).
    float kkt[8][4] = {};
    #pragma unroll
    for (int32_t k0 = 0; k0 < 64; k0 += 16) {
        uint32_t a0[4], a1[4];
        const int32_t ar = warp * 16 + (lane & 15);
        const int32_t ac = k0 + ((lane >> 4) * 8);
        const int32_t a_off = sm120_attn::swizzle_off<64>(ar, ac);
        sm120_attn::ldmatrix_x4(s_Q_or_A + a_off, a0);
        sm120_attn::ldmatrix_x4(s_work.mat + a_off, a1);

        for (int32_t nt2 = 0; nt2 <= warp; ++nt2) {
            uint32_t b[4];
            const int32_t br = nt2 * 16 + (lane & 7) + ((lane >> 4) * 8);
            const int32_t bc = k0 + (((lane >> 3) & 1) * 8);
            const int32_t b_off = sm120_attn::swizzle_off<64>(br, bc);
            sm120_attn::ldmatrix_x4(s_Q_or_A + b_off, b);
            const uint32_t b0[2] = {b[0], b[1]};
            const uint32_t b1[2] = {b[2], b[3]};
            sm120_attn::mma_m16n8k16(a0, b0, kkt[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
            sm120_attn::mma_m16n8k16(a0, b1, kkt[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));

            sm120_attn::ldmatrix_x4(s_work.mat + b_off, b);
            const uint32_t b2[2] = {b[0], b[1]};
            const uint32_t b3[2] = {b[2], b[3]};
            sm120_attn::mma_m16n8k16(a1, b2, kkt[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
            sm120_attn::mma_m16n8k16(a1, b3, kkt[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
        }
    }

    // Build I + L in s_A[64][65] from strict lower triangle of K@K^T.
    {
        const int32_t r0 = warp * 16 + gid;
        const int32_t r1 = r0 + 8;
        const float b_r0 = (r0 < len) ? s_b[r0] : 0.0f;
        const float b_r1 = (r1 < len) ? s_b[r1] : 0.0f;
        const float g_r0 = (r0 < len) ? s_g[r0] : 0.0f;
        const float g_r1 = (r1 < len) ? s_g[r1] : 0.0f;
        const int32_t max_nt = warp * 2 + 1;
        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = nt * 8 + t_in_g * 2;
            const int32_t c1 = c0 + 1;
            if (nt <= max_nt) {
                const float g_c0 = (c0 < len) ? s_g[c0] : 0.0f;
                const float g_c1 = (c1 < len) ? s_g[c1] : 0.0f;
                if (r0 < len) {
                    s_A[r0][c0] = (c0 < r0) ? (kkt[nt][0] * b_r0 * expf(g_r0 - g_c0)) : ((c0 == r0) ? 1.0f : 0.0f);
                    s_A[r0][c1] = (c1 < r0) ? (kkt[nt][1] * b_r0 * expf(g_r0 - g_c1)) : ((c1 == r0) ? 1.0f : 0.0f);
                } else {
                    s_A[r0][c0] = 0.0f;
                    s_A[r0][c1] = 0.0f;
                }
                if (r1 < len) {
                    s_A[r1][c0] = (c0 < r1) ? (kkt[nt][2] * b_r1 * expf(g_r1 - g_c0)) : ((c0 == r1) ? 1.0f : 0.0f);
                    s_A[r1][c1] = (c1 < r1) ? (kkt[nt][3] * b_r1 * expf(g_r1 - g_c1)) : ((c1 == r1) ? 1.0f : 0.0f);
                } else {
                    s_A[r1][c0] = 0.0f;
                    s_A[r1][c1] = 0.0f;
                }
            } else {
                s_A[r0][c0] = 0.0f;
                s_A[r0][c1] = 0.0f;
                s_A[r1][c0] = 0.0f;
                s_A[r1][c1] = 0.0f;
            }
        }
    }
    __syncthreads();

    // 2. Exact FP32 2-level 32x32 block forward substitution: (I + L)^-1 in 3 CTA barriers.
    {
        const int32_t m0 = min(32, len);
        if (warp == 0) {
            for (int32_t i = 1; i < m0; ++i) {
                float new_val = 0.0f;
                if (lane < i) {
                    float sum = s_A[i][lane];
                    for (int32_t m = lane + 1; m < i; ++m) {
                        sum = qwen::f32_fma_rn(s_A[i][m], s_A[m][lane], sum);
                    }
                    new_val = -sum;
                }
                __syncwarp();
                if (lane < i) {
                    s_A[i][lane] = new_val;
                }
                __syncwarp();
            }
        } else if (warp == 1 && len > 32) {
            const int32_t m1 = len - 32;
            for (int32_t i = 1; i < m1; ++i) {
                float new_val = 0.0f;
                if (lane < i) {
                    float sum = s_A[32 + i][32 + lane];
                    for (int32_t m = lane + 1; m < i; ++m) {
                        sum = qwen::f32_fma_rn(s_A[32 + i][32 + m], s_A[32 + m][32 + lane], sum);
                    }
                    new_val = -sum;
                }
                __syncwarp();
                if (lane < i) {
                    s_A[32 + i][32 + lane] = new_val;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        if (len > 32) {
            const int32_t r_tail = len - 32;
            for (int32_t idx = tid; idx < r_tail * 32; idx += 128) {
                const int32_t i = idx >> 5;
                const int32_t j = idx & 31;
                float sum = s_A[32 + i][j];
                for (int32_t m = j + 1; m < 32; ++m) {
                    sum = qwen::f32_fma_rn(s_A[32 + i][m], s_A[m][j], sum);
                }
                s_work.c32[i][j] = sum;
            }
            __syncthreads();

            for (int32_t idx = tid; idx < r_tail * 32; idx += 128) {
                const int32_t i = idx >> 5;
                const int32_t j = idx & 31;
                float sum = s_work.c32[i][j];
                for (int32_t m = 0; m < i; ++m) {
                    sum = qwen::f32_fma_rn(s_A[32 + i][32 + m], s_work.c32[m][j], sum);
                }
                s_A[32 + i][j] = -sum;
            }
            __syncthreads();
        }
    }

    // Pack inverted s_A[64][64] -> BF16 in s_Q_or_A (reused for both W and U).
    for (int32_t idx4 = tid; idx4 < 64 * 16; idx4 += 128) {
        const int32_t r = idx4 >> 4;
        const int32_t c4 = idx4 & 15;
        const int32_t c = c4 << 2;
        uint2 a2 = make_uint2(0u, 0u);
        if (r < len && c <= r) {
            a2.x = gdn_pack_bf16_2(s_A[r][c + 0], s_A[r][c + 1]);
            a2.y = gdn_pack_bf16_2(s_A[r][c + 2], s_A[r][c + 3]);
        }
        *reinterpret_cast<uint2*>(s_Q_or_A + sm120_attn::swizzle_off<64>(r, c)) = a2;
    }
    __syncthreads();

    const int32_t k0_lim = warp * 16;

    // 3. W = s_A @ K_scaled (64x64 @ 64x128) -> BF16 w_out in 2 kb=64 halves.
    uint16_t* w_dst = w_out + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
    for (int32_t kb = 0; kb < 128; kb += 64) {
        for (int32_t idx8 = tid; idx8 < 64 * 8; idx8 += 128) {
            const int32_t r = idx8 >> 3;
            const int32_t c8 = idx8 & 7;
            const int32_t c = c8 << 3;
            uint4 k4 = zero4;
            if (r < len) {
                const int64_t k_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + r) * qk_heads + qh) * 128 + kb;
                const uint4 kr = __ldg(reinterpret_cast<const uint4*>(k_norm + k_off) + c8);
                k4 = gdn_scale_bf16_u4(kr, s_ks[r]);
            }
            *reinterpret_cast<uint4*>(s_work.mat + sm120_attn::swizzle_off<64>(r, c)) = k4;
        }
        __syncthreads();

        float w_acc[8][4] = {};
        for (int32_t k0 = 0; k0 <= k0_lim; k0 += 16) {
            uint32_t a[4];
            const int32_t ar = warp * 16 + (lane & 15);
            const int32_t ac = k0 + ((lane >> 4) * 8);
            sm120_attn::ldmatrix_x4(s_Q_or_A + sm120_attn::swizzle_off<64>(ar, ac), a);

            #pragma unroll
            for (int32_t nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t b[4];
                const int32_t br = k0 + (lane & 15);
                const int32_t bc = nt2 * 16 + ((lane >> 4) * 8);
                sm120_attn::ldmatrix_x4_trans(s_work.mat + sm120_attn::swizzle_off<64>(br, bc), b);
                const uint32_t b0[2] = {b[0], b[1]};
                const uint32_t b1[2] = {b[2], b[3]};
                sm120_attn::mma_m16n8k16(a, b0, w_acc[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a, b1, w_acc[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
            }
        }

        const int32_t r0 = warp * 16 + gid;
        const int32_t r1 = r0 + 8;
        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = kb + nt * 8 + t_in_g * 2;
            if (r0 < len) {
                *reinterpret_cast<uint32_t*>(w_dst + static_cast<int64_t>(r0) * 128 + c0) =
                    gdn_pack_bf16_2(w_acc[nt][0], w_acc[nt][1]);
            }
            if (r1 < len) {
                *reinterpret_cast<uint32_t*>(w_dst + static_cast<int64_t>(r1) * 128 + c0) =
                    gdn_pack_bf16_2(w_acc[nt][2], w_acc[nt][3]);
            }
        }
        __syncthreads();
    }

    // 4. U = s_A @ V_scaled (64x64 @ 64x128) -> BF16 u_out in 2 vb=64 halves.
    uint16_t* u_dst = u_out + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
    const bool v_aligned16 = ((reinterpret_cast<uintptr_t>(v) & 15u) == 0u);
    const bool v_aligned8 = ((reinterpret_cast<uintptr_t>(v) & 7u) == 0u);
    for (int32_t vb = 0; vb < 128; vb += 64) {
        if (v_aligned16) {
            for (int32_t idx8 = tid; idx8 < 64 * 8; idx8 += 128) {
                const int32_t r = idx8 >> 3;
                const int32_t c8 = idx8 & 7;
                const int32_t c = c8 << 3;
                uint4 v4 = zero4;
                if (r < len) {
                    const int64_t v_off = (static_cast<int64_t>(desc.start + r) * v_heads + head) * 128 + vb + c;
                    const uint4 vr = __ldg(reinterpret_cast<const uint4*>(v + v_off));
                    v4 = gdn_scale_bf16_u4(vr, s_b[r]);
                }
                *reinterpret_cast<uint4*>(s_work.mat + sm120_attn::swizzle_off<64>(r, c)) = v4;
            }
        } else {
            for (int32_t idx4 = tid; idx4 < 64 * 16; idx4 += 128) {
                const int32_t r = idx4 >> 4;
                const int32_t c4 = idx4 & 15;
                const int32_t c = c4 << 2;
                uint2 v2 = make_uint2(0u, 0u);
                if (r < len) {
                    const float br = s_b[r];
                    const int64_t v_off = (static_cast<int64_t>(desc.start + r) * v_heads + head) * 128 + vb + c;
                    float vf0, vf1, vf2, vf3;
                    if (v_aligned8) {
                        const uint2 vr = __ldg(reinterpret_cast<const uint2*>(v + v_off));
                        vf0 = qwen::bf16_to_f32(static_cast<uint16_t>(vr.x & 0xFFFFu)) * br;
                        vf1 = qwen::bf16_to_f32(static_cast<uint16_t>(vr.x >> 16)) * br;
                        vf2 = qwen::bf16_to_f32(static_cast<uint16_t>(vr.y & 0xFFFFu)) * br;
                        vf3 = qwen::bf16_to_f32(static_cast<uint16_t>(vr.y >> 16)) * br;
                    } else {
                        vf0 = qwen::bf16_to_f32(__ldg(v + v_off + 0)) * br;
                        vf1 = qwen::bf16_to_f32(__ldg(v + v_off + 1)) * br;
                        vf2 = qwen::bf16_to_f32(__ldg(v + v_off + 2)) * br;
                        vf3 = qwen::bf16_to_f32(__ldg(v + v_off + 3)) * br;
                    }
                    v2.x = gdn_pack_bf16_2(vf0, vf1);
                    v2.y = gdn_pack_bf16_2(vf2, vf3);
                }
                *reinterpret_cast<uint2*>(s_work.mat + sm120_attn::swizzle_off<64>(r, c)) = v2;
            }
        }
        __syncthreads();

        float u_acc[8][4] = {};
        for (int32_t k0 = 0; k0 <= k0_lim; k0 += 16) {
            uint32_t a[4];
            const int32_t ar = warp * 16 + (lane & 15);
            const int32_t ac = k0 + ((lane >> 4) * 8);
            sm120_attn::ldmatrix_x4(s_Q_or_A + sm120_attn::swizzle_off<64>(ar, ac), a);

            #pragma unroll
            for (int32_t nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t b[4];
                const int32_t br = k0 + (lane & 15);
                const int32_t bc = nt2 * 16 + ((lane >> 4) * 8);
                sm120_attn::ldmatrix_x4_trans(s_work.mat + sm120_attn::swizzle_off<64>(br, bc), b);
                const uint32_t b0[2] = {b[0], b[1]};
                const uint32_t b1[2] = {b[2], b[3]};
                sm120_attn::mma_m16n8k16(a, b0, u_acc[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a, b1, u_acc[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
            }
        }

        const int32_t r0 = warp * 16 + gid;
        const int32_t r1 = r0 + 8;
        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = vb + nt * 8 + t_in_g * 2;
            if (r0 < len) {
                *reinterpret_cast<uint32_t*>(u_dst + static_cast<int64_t>(r0) * 128 + c0) =
                    gdn_pack_bf16_2(u_acc[nt][0], u_acc[nt][1]);
            }
            if (r1 < len) {
                *reinterpret_cast<uint32_t*>(u_dst + static_cast<int64_t>(r1) * 128 + c0) =
                    gdn_pack_bf16_2(u_acc[nt][2], u_acc[nt][3]);
            }
        }
        if (vb == 0) {
            __syncthreads();
        }
    }
#endif
    qwen::qwen_pdl_trigger();
}

// Fast split-8 register-resident Stage 3 kernel for kd==128, vd==128 (windowed).
// Grid: (sequences, v_heads, 8) -> 256 CTAs for seq=1 (saturates 188-SM Blackwell), 16-token tiles, 16 floats/thread.
template <bool StateIsBf16>
__global__ __launch_bounds__(128) void gdn_fla_stage3_state_split8_kernel(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ g_cum,
    const float* __restrict__ w_buf,
    float* __restrict__ u_delta_buf,
    float* __restrict__ o_inter_buf,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ seq_chunk_offsets,
    void* __restrict__ state_raw,
    const int32_t* __restrict__ state_indices,
    int32_t win_base,
    int32_t win_end,
    int32_t sequences,
    int32_t qk_heads,
    int32_t v_heads) {
    qwen::qwen_pdl_wait();
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int32_t split_idx = static_cast<int32_t>(blockIdx.z);
    if (seq >= sequences) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t c_begin = max(seq_chunk_offsets[seq], win_base);
    const int32_t c_end = min(seq_chunk_offsets[seq + 1], win_end);
    if (c_begin >= c_end) {
        qwen::qwen_pdl_trigger();
        return;
    }

    __shared__ float s_g[64];
    __shared__ float s_w_tile[16][128];
    __shared__ float s_q_tile[16][128];
    __shared__ float s_d_tile[16][16];
    __shared__ float s_red_w[8][16][16];
    __shared__ float s_red_q[8][16][16];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t col = tid & 15;
    const int32_t k_grp = tid >> 4;
    const int32_t k_start = k_grp * 16;
    const int32_t col_base = split_idx * 16;

    const int32_t qh = head / (v_heads / qk_heads);
    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int64_t g_off = (static_cast<int64_t>(slot) * v_heads + head) * 128 * 128;
    void* s_head = StateIsBf16
        ? static_cast<void*>(static_cast<uint16_t*>(state_raw) + g_off)
        : static_cast<void*>(static_cast<float*>(state_raw) + g_off);

    float s_reg[16];
    #pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
        s_reg[i] = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(k_start + i) * 128 + col_base + col);
    }

    for (int32_t c_idx = c_begin; c_idx < c_end; ++c_idx) {
        const int32_t local_c = c_idx - win_base;
        const GdnChunkDesc desc = chunk_descs[c_idx];
        const int32_t len = desc.len;
        const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
        if (tid < len) {
            s_g[tid] = g_cum[cb_base + tid];
        }
        __syncthreads();

        const float* w_ptr = w_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
        float* d_ptr = u_delta_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
        float* o_ptr = o_inter_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;

        for (int32_t t0 = 0; t0 < len; t0 += 16) {
            const int32_t cnt = min(16, len - t0);
            const int32_t w4 = tid >> 5;
            const int32_t l4 = tid & 31;
            for (int32_t j0 = 0; j0 < cnt; j0 += 4) {
                const int32_t j = j0 + w4;
                if (j < cnt) {
                    const int32_t t = t0 + j;
                    const int64_t q_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + t) * qk_heads + qh) * 128;
                    const int64_t w_off = static_cast<int64_t>(t) * 128;
                    reinterpret_cast<float4*>(s_w_tile[j])[l4] = __ldg(reinterpret_cast<const float4*>(w_ptr + w_off) + l4);
                    reinterpret_cast<float4*>(s_q_tile[j])[l4] = __ldg(reinterpret_cast<const float4*>(q_norm + q_off) + l4);
                }
            }
            __syncthreads();

            float ws[16] = {};
            float qs[16] = {};
            #pragma unroll
            for (int32_t i = 0; i < 16; ++i) {
                const float sv = s_reg[i];
                const int32_t k = k_start + i;
                #pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    if (j < cnt) {
                        ws[j] = qwen::f32_fma_rn(s_w_tile[j][k], sv, ws[j]);
                        qs[j] = qwen::f32_fma_rn(s_q_tile[j][k], sv, qs[j]);
                    }
                }
            }
            #pragma unroll
            for (int32_t j = 0; j < 16; ++j) {
                s_red_w[k_grp][j][col] = ws[j];
                s_red_q[k_grp][j][col] = qs[j];
            }
            __syncthreads();

            if (k_grp == 0) {
                for (int32_t j = 0; j < cnt; ++j) {
                    const int64_t td = static_cast<int64_t>(t0 + j) * 128 + col_base + col;
                    const float w_sum =
                        ((s_red_w[0][j][col] + s_red_w[1][j][col]) + (s_red_w[2][j][col] + s_red_w[3][j][col])) +
                        ((s_red_w[4][j][col] + s_red_w[5][j][col]) + (s_red_w[6][j][col] + s_red_w[7][j][col]));
                    const float q_sum =
                        ((s_red_q[0][j][col] + s_red_q[1][j][col]) + (s_red_q[2][j][col] + s_red_q[3][j][col])) +
                        ((s_red_q[4][j][col] + s_red_q[5][j][col]) + (s_red_q[6][j][col] + s_red_q[7][j][col]));
                    d_ptr[td] -= w_sum;
                    o_ptr[td] = expf(s_g[t0 + j]) * q_sum;
                }
            }
            __syncthreads();
        }

        const float g_end = s_g[len - 1];
        const float exp_g_end = expf(g_end);
        #pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
            s_reg[i] *= exp_g_end;
        }

        for (int32_t t0 = 0; t0 < len; t0 += 16) {
            const int32_t cnt = min(16, len - t0);
            const int32_t w4 = tid >> 5;
            const int32_t l4 = tid & 31;
            for (int32_t j0 = 0; j0 < cnt; j0 += 4) {
                const int32_t j = j0 + w4;
                if (j < cnt) {
                    const int32_t t = t0 + j;
                    const float k_decay = expf(g_end - s_g[t]);
                    const int64_t k_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + t) * qk_heads + qh) * 128;
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(k_norm + k_off) + l4);
                    reinterpret_cast<float4*>(s_w_tile[j])[l4] = make_float4(kv.x * k_decay, kv.y * k_decay, kv.z * k_decay, kv.w * k_decay);
                }
            }
            if (k_grp == 0) {
                for (int32_t j = 0; j < cnt; ++j) {
                    s_d_tile[j][col] = d_ptr[static_cast<int64_t>(t0 + j) * 128 + col_base + col];
                }
            }
            __syncthreads();

            float dv[16];
            #pragma unroll
            for (int32_t j = 0; j < 16; ++j) {
                dv[j] = (j < cnt) ? s_d_tile[j][col] : 0.0f;
            }
            #pragma unroll
            for (int32_t i = 0; i < 16; ++i) {
                const int32_t k = k_start + i;
                float acc = s_reg[i];
                #pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    if (j < cnt) {
                        acc = qwen::f32_fma_rn(s_w_tile[j][k], dv[j], acc);
                    }
                }
                s_reg[i] = acc;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
        gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(k_start + i) * 128 + col_base + col, s_reg[i]);
    }
    qwen::qwen_pdl_trigger();
}

// Pipelined Tensor Core split-4 Stage 3 kernel for kd==128, vd==128 on sm_80+ (BF16 workspace).
// Grid: (4, v_heads, sequences) so all 4 column splits of each head run in lockstep for peak L2 reuse.
// Block: 256 threads (4 M-warps x 2 N-warps), col_tile=32, 100% register-resident FP32 state S_reg[2][2][4],
// double-buffered cp.async staging of W/Q (45,312 B <= 48 KiB static SMEM), zero K^T transpose via
// ldmatrix_x4_trans, and only 3 __syncthreads() per chunk (down from 12).
template <bool StateIsBf16>
__global__ __launch_bounds__(256) void gdn_fla_stage3_state_tc_kernel(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ k_norm,
    const float* __restrict__ g_cum,
    const uint16_t* __restrict__ w_buf,
    uint16_t* __restrict__ u_delta_buf,
    uint16_t* __restrict__ o_inter_buf,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ seq_chunk_offsets,
    void* __restrict__ state_raw,
    const int32_t* __restrict__ state_indices,
    int32_t win_base,
    int32_t win_end,
    int32_t sequences,
    int32_t qk_heads,
    int32_t v_heads) {
    qwen::qwen_pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int32_t seq = static_cast<int32_t>(blockIdx.z);
    if (seq >= sequences) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t c_begin = max(seq_chunk_offsets[seq], win_base);
    const int32_t c_end = min(seq_chunk_offsets[seq + 1], win_end);
    if (c_begin >= c_end) {
        qwen::qwen_pdl_trigger();
        return;
    }

    __shared__ alignas(16) uint16_t s_mat[2][64 * 128]; // 32,768 B double-buffered W / Q / K_scaled
    __shared__ alignas(16) uint16_t s_ST[32 * 128];     //  8,192 B S^T[32][128]
    __shared__ alignas(16) uint16_t s_UT[32 * 64];      //  4,096 B U_new^T[32][64]
    __shared__ float s_g[64];                           //    256 B (total = 45,312 B <= 48 KiB)

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;        // 0..7
    const int32_t warp_m = warp & 3;      // 0..3
    const int32_t warp_n = warp >> 2;     // 0..1
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;        // 0..7
    const int32_t t_in_g = lane & 3;      // 0..3
    const int32_t n_base = warp_n * 16;   // 0 or 16
    const int32_t col_base = split_idx * 32;

    const int32_t qh = head / (v_heads / qk_heads);
    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int64_t g_off = (static_cast<int64_t>(slot) * v_heads + head) * 128 * 128;
    void* s_head = StateIsBf16
        ? static_cast<void*>(static_cast<uint16_t*>(state_raw) + g_off)
        : static_cast<void*>(static_cast<float*>(state_raw) + g_off);

    // Load initial recurrent state S[128][32] directly into registers S_reg[2][2][4] + s_ST[32][128].
    float S_reg[2][2][4];
    #pragma unroll
    for (int32_t mt = 0; mt < 2; ++mt) {
        const int32_t kr0 = mt * 64 + warp_m * 16 + gid;
        const int32_t kr1 = kr0 + 8;
        #pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
            const float s00 = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr0) * 128 + col_base + c0 + 0);
            const float s01 = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr0) * 128 + col_base + c0 + 1);
            const float s10 = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr1) * 128 + col_base + c0 + 0);
            const float s11 = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr1) * 128 + col_base + c0 + 1);
            S_reg[mt][nt][0] = s00;
            S_reg[mt][nt][1] = s01;
            S_reg[mt][nt][2] = s10;
            S_reg[mt][nt][3] = s11;
            s_ST[sm120_attn::swizzle_off<128>(c0 + 0, kr0)] = gdn_f32_to_bf16_u16(s00);
            s_ST[sm120_attn::swizzle_off<128>(c0 + 1, kr0)] = gdn_f32_to_bf16_u16(s01);
            s_ST[sm120_attn::swizzle_off<128>(c0 + 0, kr1)] = gdn_f32_to_bf16_u16(s10);
            s_ST[sm120_attn::swizzle_off<128>(c0 + 1, kr1)] = gdn_f32_to_bf16_u16(s11);
        }
    }

    // Prefetch first chunk W[c_begin] -> s_mat[0].
    {
        const int32_t loc0 = c_begin - win_base;
        const int32_t len0 = chunk_descs[c_begin].len;
        const uint16_t* w0_ptr = w_buf + (static_cast<int64_t>(loc0) * v_heads + head) * 64 * 128;
        #pragma unroll
        for (int32_t iter = 0; iter < 4; ++iter) {
            const int32_t idx8 = iter * 256 + tid;
            const int32_t r = idx8 >> 4;
            const int32_t c8 = idx8 & 15;
            const int32_t c = c8 << 3;
            sm120_attn::cp_async_16(
                s_mat[0] + sm120_attn::swizzle_off<128>(r, c),
                w0_ptr + static_cast<int64_t>(r) * 128 + c,
                r < len0);
        }
        sm120_attn::cp_async_commit();
    }

    const int32_t r0 = warp_m * 16 + gid;
    const int32_t r1 = r0 + 8;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int32_t c_idx = c_begin; c_idx < c_end; ++c_idx) {
        const int32_t local_c = c_idx - win_base;
        const int32_t len = chunk_descs[c_idx].len;
        const int32_t p = (c_idx - c_begin) & 1;
        const int32_t q = p ^ 1;

        // Barrier 1: W[c] in s_mat[p] ready, updated s_ST ready, s_mat[q] and s_g free.
        sm120_attn::cp_async_wait<0>();
        __syncthreads();

        // Stage s_g for chunk c (used after Barrier 2) and async-prefetch Q[c] -> s_mat[q].
        if (tid < len) {
            const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
            s_g[tid] = g_cum[cb_base + tid];
        }
        #pragma unroll
        for (int32_t iter = 0; iter < 4; ++iter) {
            const int32_t idx8 = iter * 256 + tid;
            const int32_t r = idx8 >> 4;
            const int32_t c8 = idx8 & 15;
            const int32_t c = c8 << 3;
            const int64_t q_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + r) * qk_heads + qh) * 128 + c;
            sm120_attn::cp_async_16(
                s_mat[q] + sm120_attn::swizzle_off<128>(r, c),
                q_norm + q_off,
                r < len);
        }
        sm120_attn::cp_async_commit();

        // Phase A: W @ S (64x128 @ 128x32) -> u_delta = u - W@S, stage U_new^T in s_UT.
        float ws[2][4] = {};
        #pragma unroll
        for (int32_t k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4], b[4];
            const int32_t ar = warp_m * 16 + (lane & 15);
            const int32_t ac = k0 + ((lane >> 4) * 8);
            sm120_attn::ldmatrix_x4(s_mat[p] + sm120_attn::swizzle_off<128>(ar, ac), a);

            const int32_t sr = n_base + (lane & 7) + ((lane >> 4) * 8);
            const int32_t sc = k0 + (((lane >> 3) & 1) * 8);
            sm120_attn::ldmatrix_x4(s_ST + sm120_attn::swizzle_off<128>(sr, sc), b);

            const uint32_t b0[2] = {b[0], b[1]};
            const uint32_t b1[2] = {b[2], b[3]};
            sm120_attn::mma_m16n8k16(a, b0, ws[0], static_cast<__nv_bfloat16*>(nullptr));
            sm120_attn::mma_m16n8k16(a, b1, ws[1], static_cast<__nv_bfloat16*>(nullptr));
        }

        uint16_t* d_ptr = u_delta_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
        #pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
            uint32_t p0 = 0u;
            if (r0 < len) {
                uint32_t* dp = reinterpret_cast<uint32_t*>(d_ptr + static_cast<int64_t>(r0) * 128 + col_base + c0);
                const uint32_t d_raw = *dp;
                const float d0 = qwen::bf16_to_f32(static_cast<uint16_t>(d_raw & 0xFFFFu));
                const float d1 = qwen::bf16_to_f32(static_cast<uint16_t>(d_raw >> 16));
                p0 = gdn_pack_bf16_2(d0 - ws[nt][0], d1 - ws[nt][1]);
                *dp = p0;
            }
            s_UT[sm120_attn::swizzle_off<64>(c0 + 0, r0)] = static_cast<uint16_t>(p0 & 0xFFFFu);
            s_UT[sm120_attn::swizzle_off<64>(c0 + 1, r0)] = static_cast<uint16_t>(p0 >> 16);

            uint32_t p1 = 0u;
            if (r1 < len) {
                uint32_t* dp = reinterpret_cast<uint32_t*>(d_ptr + static_cast<int64_t>(r1) * 128 + col_base + c0);
                const uint32_t d_raw = *dp;
                const float d0 = qwen::bf16_to_f32(static_cast<uint16_t>(d_raw & 0xFFFFu));
                const float d1 = qwen::bf16_to_f32(static_cast<uint16_t>(d_raw >> 16));
                p1 = gdn_pack_bf16_2(d0 - ws[nt][2], d1 - ws[nt][3]);
                *dp = p1;
            }
            s_UT[sm120_attn::swizzle_off<64>(c0 + 0, r1)] = static_cast<uint16_t>(p1 & 0xFFFFu);
            s_UT[sm120_attn::swizzle_off<64>(c0 + 1, r1)] = static_cast<uint16_t>(p1 >> 16);
        }

        // Barrier 2: Q[c] in s_mat[q] ready, s_UT ready, s_g ready, s_mat[p] free.
        sm120_attn::cp_async_wait<0>();
        __syncthreads();

        // Phase B: Q @ S (64x128 @ 128x32) -> o_inter = exp(g) * (Q@S).
        float qs[2][4] = {};
        #pragma unroll
        for (int32_t k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4], b[4];
            const int32_t ar = warp_m * 16 + (lane & 15);
            const int32_t ac = k0 + ((lane >> 4) * 8);
            sm120_attn::ldmatrix_x4(s_mat[q] + sm120_attn::swizzle_off<128>(ar, ac), a);

            const int32_t sr = n_base + (lane & 7) + ((lane >> 4) * 8);
            const int32_t sc = k0 + (((lane >> 3) & 1) * 8);
            sm120_attn::ldmatrix_x4(s_ST + sm120_attn::swizzle_off<128>(sr, sc), b);

            const uint32_t b0[2] = {b[0], b[1]};
            const uint32_t b1[2] = {b[2], b[3]};
            sm120_attn::mma_m16n8k16(a, b0, qs[0], static_cast<__nv_bfloat16*>(nullptr));
            sm120_attn::mma_m16n8k16(a, b1, qs[1], static_cast<__nv_bfloat16*>(nullptr));
        }

        uint16_t* o_ptr = o_inter_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
        if (r0 < len) {
            const float eg0 = expf(s_g[r0]);
            #pragma unroll
            for (int32_t nt = 0; nt < 2; ++nt) {
                const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
                *reinterpret_cast<uint32_t*>(o_ptr + static_cast<int64_t>(r0) * 128 + col_base + c0) =
                    gdn_pack_bf16_2(eg0 * qs[nt][0], eg0 * qs[nt][1]);
            }
        }
        if (r1 < len) {
            const float eg1 = expf(s_g[r1]);
            #pragma unroll
            for (int32_t nt = 0; nt < 2; ++nt) {
                const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
                *reinterpret_cast<uint32_t*>(o_ptr + static_cast<int64_t>(r1) * 128 + col_base + c0) =
                    gdn_pack_bf16_2(eg1 * qs[nt][2], eg1 * qs[nt][3]);
            }
        }

        // Stage K_scaled[64][128] -> s_mat[p] directly (free since Barrier 2; no transpose needed!).
        const float g_end = s_g[len - 1];
        const float exp_g_end = expf(g_end);
        #pragma unroll
        for (int32_t iter = 0; iter < 4; ++iter) {
            const int32_t idx8 = iter * 256 + tid;
            const int32_t r = idx8 >> 4;
            const int32_t c8 = idx8 & 15;
            const int32_t c = c8 << 3;
            uint4 k4 = zero4;
            if (r < len) {
                const float k_decay = expf(g_end - s_g[r]);
                const int64_t k_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + r) * qk_heads + qh) * 128;
                const uint4 kr = __ldg(reinterpret_cast<const uint4*>(k_norm + k_off) + c8);
                k4 = gdn_scale_bf16_u4(kr, k_decay);
            }
            *reinterpret_cast<uint4*>(s_mat[p] + sm120_attn::swizzle_off<128>(r, c)) = k4;
        }

        // Barrier 3: K_scaled[c] in s_mat[p] ready; s_mat[q] and s_ST free after Phase B.
        __syncthreads();

        const bool has_next = (c_idx + 1 < c_end);
        if (has_next) {
            const int32_t next_len = chunk_descs[c_idx + 1].len;
            const uint16_t* wn_ptr = w_buf + (static_cast<int64_t>(local_c + 1) * v_heads + head) * 64 * 128;
            #pragma unroll
            for (int32_t iter = 0; iter < 4; ++iter) {
                const int32_t idx8 = iter * 256 + tid;
                const int32_t r = idx8 >> 4;
                const int32_t c8 = idx8 & 15;
                const int32_t c = c8 << 3;
                sm120_attn::cp_async_16(
                    s_mat[q] + sm120_attn::swizzle_off<128>(r, c),
                    wn_ptr + static_cast<int64_t>(r) * 128 + c,
                    r < next_len);
            }
            sm120_attn::cp_async_commit();
        }

        // Phase C: S_reg = exp(g_end) * S_reg + K^T @ U_new (128x64 @ 64x32) via ldmatrix_x4_trans.
        #pragma unroll
        for (int32_t mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int32_t nt = 0; nt < 2; ++nt) {
                S_reg[mt][nt][0] *= exp_g_end;
                S_reg[mt][nt][1] *= exp_g_end;
                S_reg[mt][nt][2] *= exp_g_end;
                S_reg[mt][nt][3] *= exp_g_end;
            }
        }

        #pragma unroll
        for (int32_t t0 = 0; t0 < 64; t0 += 16) {
            uint32_t b[4];
            const int32_t ur = n_base + (lane & 7) + ((lane >> 4) * 8);
            const int32_t uc = t0 + (((lane >> 3) & 1) * 8);
            sm120_attn::ldmatrix_x4(s_UT + sm120_attn::swizzle_off<64>(ur, uc), b);
            const uint32_t b0[2] = {b[0], b[1]};
            const uint32_t b1[2] = {b[2], b[3]};

            #pragma unroll
            for (int32_t mt = 0; mt < 2; ++mt) {
                uint32_t a[4];
                const int32_t m0 = mt * 64 + warp_m * 16;
                const int32_t sr = t0 + (lane & 7) + ((lane >> 4) * 8);
                const int32_t sc = m0 + (((lane >> 3) & 1) * 8);
                sm120_attn::ldmatrix_x4_trans(s_mat[p] + sm120_attn::swizzle_off<128>(sr, sc), a);

                sm120_attn::mma_m16n8k16(a, b0, S_reg[mt][0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a, b1, S_reg[mt][1], static_cast<__nv_bfloat16*>(nullptr));
            }
        }

        if (has_next) {
            #pragma unroll
            for (int32_t mt = 0; mt < 2; ++mt) {
                const int32_t kr0 = mt * 64 + warp_m * 16 + gid;
                const int32_t kr1 = kr0 + 8;
                #pragma unroll
                for (int32_t nt = 0; nt < 2; ++nt) {
                    const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
                    s_ST[sm120_attn::swizzle_off<128>(c0 + 0, kr0)] = gdn_f32_to_bf16_u16(S_reg[mt][nt][0]);
                    s_ST[sm120_attn::swizzle_off<128>(c0 + 1, kr0)] = gdn_f32_to_bf16_u16(S_reg[mt][nt][1]);
                    s_ST[sm120_attn::swizzle_off<128>(c0 + 0, kr1)] = gdn_f32_to_bf16_u16(S_reg[mt][nt][2]);
                    s_ST[sm120_attn::swizzle_off<128>(c0 + 1, kr1)] = gdn_f32_to_bf16_u16(S_reg[mt][nt][3]);
                }
            }
        }
    }

    // Write final register-resident FP32 state back to global state_raw.
    #pragma unroll
    for (int32_t mt = 0; mt < 2; ++mt) {
        const int32_t kr0 = mt * 64 + warp_m * 16 + gid;
        const int32_t kr1 = kr0 + 8;
        #pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
            gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr0) * 128 + col_base + c0 + 0, S_reg[mt][nt][0]);
            gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr0) * 128 + col_base + c0 + 1, S_reg[mt][nt][1]);
            gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr1) * 128 + col_base + c0 + 0, S_reg[mt][nt][2]);
            gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr1) * 128 + col_base + c0 + 1, S_reg[mt][nt][3]);
        }
    }
#endif
    qwen::qwen_pdl_trigger();
}

// Fast split-4 register-resident Stage 3 kernel for kd==128, vd==128 (windowed).
// Grid: (sequences, v_heads, 4) -> 128 CTAs for seq=1, ~13 KiB SMEM, 32 floats/thread in regs.
template <bool StateIsBf16>
__global__ __launch_bounds__(128) void gdn_fla_stage3_state_split4_kernel(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ g_cum,
    const float* __restrict__ w_buf,
    float* __restrict__ u_delta_buf,
    float* __restrict__ o_inter_buf,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ seq_chunk_offsets,
    void* __restrict__ state_raw,
    const int32_t* __restrict__ state_indices,
    int32_t win_base,
    int32_t win_end,
    int32_t sequences,
    int32_t qk_heads,
    int32_t v_heads) {
    qwen::qwen_pdl_wait();
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int32_t split_idx = static_cast<int32_t>(blockIdx.z);
    if (seq >= sequences) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t c_begin = max(seq_chunk_offsets[seq], win_base);
    const int32_t c_end = min(seq_chunk_offsets[seq + 1], win_end);
    if (c_begin >= c_end) {
        qwen::qwen_pdl_trigger();
        return;
    }

    __shared__ float s_g[64];
    __shared__ float s_w_tile[8][128];
    __shared__ float s_q_tile[8][128];
    __shared__ float s_d_tile[8][32];
    __shared__ float s_red[4][8][32];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t col = tid & 31;
    const int32_t k_grp = tid >> 5;
    const int32_t k_start = k_grp * 32;
    const int32_t col_base = split_idx * 32;

    const int32_t qh = head / (v_heads / qk_heads);
    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int64_t g_off = (static_cast<int64_t>(slot) * v_heads + head) * 128 * 128;
    void* s_head = StateIsBf16
        ? static_cast<void*>(static_cast<uint16_t*>(state_raw) + g_off)
        : static_cast<void*>(static_cast<float*>(state_raw) + g_off);

    float s_reg[32];
    #pragma unroll
    for (int32_t i = 0; i < 32; ++i) {
        s_reg[i] = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(k_start + i) * 128 + col_base + col);
    }

    for (int32_t c_idx = c_begin; c_idx < c_end; ++c_idx) {
        const int32_t local_c = c_idx - win_base;
        const GdnChunkDesc desc = chunk_descs[c_idx];
        const int32_t len = desc.len;
        const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
        if (tid < len) {
            s_g[tid] = g_cum[cb_base + tid];
        }
        __syncthreads();

        const float* w_ptr = w_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
        float* d_ptr = u_delta_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
        float* o_ptr = o_inter_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;

        for (int32_t t0 = 0; t0 < len; t0 += 8) {
            const int32_t cnt = min(8, len - t0);
            for (int32_t j = 0; j < cnt; ++j) {
                const int32_t t = t0 + j;
                const int64_t q_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + t) * qk_heads + qh) * 128;
                const int64_t w_off = static_cast<int64_t>(t) * 128;
                s_w_tile[j][tid] = w_ptr[w_off + tid];
                s_q_tile[j][tid] = q_norm[q_off + tid];
            }
            __syncthreads();

            float ws[8] = {};
            float qs[8] = {};
            #pragma unroll
            for (int32_t i = 0; i < 32; ++i) {
                const float sv = s_reg[i];
                const int32_t k = k_start + i;
                #pragma unroll
                for (int32_t j = 0; j < 8; ++j) {
                    if (j < cnt) {
                        ws[j] = qwen::f32_fma_rn(s_w_tile[j][k], sv, ws[j]);
                        qs[j] = qwen::f32_fma_rn(s_q_tile[j][k], sv, qs[j]);
                    }
                }
            }
            #pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                s_red[k_grp][j][col] = ws[j];
            }
            __syncthreads();

            if (k_grp == 0) {
                for (int32_t j = 0; j < cnt; ++j) {
                    const int64_t td = static_cast<int64_t>(t0 + j) * 128 + col_base + col;
                    d_ptr[td] -= (s_red[0][j][col] + s_red[1][j][col]) + (s_red[2][j][col] + s_red[3][j][col]);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                s_red[k_grp][j][col] = qs[j];
            }
            __syncthreads();

            if (k_grp == 0) {
                for (int32_t j = 0; j < cnt; ++j) {
                    const int64_t td = static_cast<int64_t>(t0 + j) * 128 + col_base + col;
                    const float q_sum = (s_red[0][j][col] + s_red[1][j][col]) + (s_red[2][j][col] + s_red[3][j][col]);
                    o_ptr[td] = expf(s_g[t0 + j]) * q_sum;
                }
            }
            __syncthreads();
        }

        const float g_end = s_g[len - 1];
        const float exp_g_end = expf(g_end);
        #pragma unroll
        for (int32_t i = 0; i < 32; ++i) {
            s_reg[i] *= exp_g_end;
        }

        for (int32_t t0 = 0; t0 < len; t0 += 8) {
            const int32_t cnt = min(8, len - t0);
            for (int32_t j = 0; j < cnt; ++j) {
                const int32_t t = t0 + j;
                const float k_decay = expf(g_end - s_g[t]);
                const int64_t k_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + t) * qk_heads + qh) * 128;
                s_w_tile[j][tid] = k_norm[k_off + tid] * k_decay;
                if (k_grp == 0) {
                    s_d_tile[j][col] = d_ptr[static_cast<int64_t>(t) * 128 + col_base + col];
                }
            }
            __syncthreads();

            float dv[8];
            #pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                dv[j] = (j < cnt) ? s_d_tile[j][col] : 0.0f;
            }
            #pragma unroll
            for (int32_t i = 0; i < 32; ++i) {
                const int32_t k = k_start + i;
                float acc = s_reg[i];
                #pragma unroll
                for (int32_t j = 0; j < 8; ++j) {
                    if (j < cnt) {
                        acc = qwen::f32_fma_rn(s_w_tile[j][k], dv[j], acc);
                    }
                }
                s_reg[i] = acc;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int32_t i = 0; i < 32; ++i) {
        gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(k_start + i) * 128 + col_base + col, s_reg[i]);
    }
    qwen::qwen_pdl_trigger();
}

// General Stage 3 fallback for arbitrary (kd, vd) != 128 (windowed).
template <bool StateIsBf16>
__global__ __launch_bounds__(128) void gdn_fla_stage3_state_kernel(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ g_cum,
    const float* __restrict__ w_buf,
    float* __restrict__ u_delta_buf,
    float* __restrict__ o_inter_buf,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ seq_chunk_offsets,
    void* __restrict__ state_raw,
    const int32_t* __restrict__ state_indices,
    int32_t win_base,
    int32_t win_end,
    int32_t sequences,
    int32_t qk_heads,
    int32_t v_heads,
    int32_t kd,
    int32_t vd,
    bool use_smem_state) {
    qwen::qwen_pdl_wait();
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (seq >= sequences) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t c_begin = max(seq_chunk_offsets[seq], win_base);
    const int32_t c_end = min(seq_chunk_offsets[seq + 1], win_end);
    if (c_begin >= c_end) {
        qwen::qwen_pdl_trigger();
        return;
    }

    extern __shared__ float s_state_dyn[];
    __shared__ float s_g[64];
    __shared__ float s_w_tile[4][256];
    __shared__ float s_q_tile[4][256];
    __shared__ float s_d_tile[4][256];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t qh = head / (v_heads / qk_heads);
    const int32_t state_count = kd * vd;
    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int64_t g_off = (static_cast<int64_t>(slot) * v_heads + head) * state_count;
    float* g_state_f32 = static_cast<float*>(state_raw) + g_off;
    uint16_t* g_state_bf16 = static_cast<uint16_t*>(state_raw) + g_off;

    auto read_s = [&](int32_t idx) -> float {
        if (use_smem_state) return s_state_dyn[idx];
        return StateIsBf16 ? qwen::bf16_to_f32(g_state_bf16[idx]) : g_state_f32[idx];
    };
    auto write_s = [&](int32_t idx, float val) {
        if (use_smem_state) {
            s_state_dyn[idx] = val;
        } else if constexpr (StateIsBf16) {
            g_state_bf16[idx] = qwen::f32_to_bf16(val);
        } else {
            g_state_f32[idx] = val;
        }
    };

    if (use_smem_state) {
        for (int32_t i = tid; i < state_count; i += 128) {
            s_state_dyn[i] = StateIsBf16 ? qwen::bf16_to_f32(g_state_bf16[i]) : g_state_f32[i];
        }
        __syncthreads();
    }

    for (int32_t c_idx = c_begin; c_idx < c_end; ++c_idx) {
        const int32_t local_c = c_idx - win_base;
        const GdnChunkDesc desc = chunk_descs[c_idx];
        const int32_t len = desc.len;
        const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
        if (tid < len) {
            s_g[tid] = g_cum[cb_base + tid];
        }
        __syncthreads();

        const float* w_ptr = w_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * kd;
        float* d_ptr = u_delta_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * vd;
        float* o_ptr = o_inter_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * vd;

        for (int32_t t0 = 0; t0 < len; t0 += 4) {
            const int32_t cnt = min(4, len - t0);
            for (int32_t j = 0; j < cnt; ++j) {
                const int32_t t = t0 + j;
                const int64_t q_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + t) * qk_heads + qh) * kd;
                const int64_t w_off = static_cast<int64_t>(t) * kd;
                for (int32_t k = tid; k < kd; k += 128) {
                    s_w_tile[j][k] = w_ptr[w_off + k];
                    s_q_tile[j][k] = q_norm[q_off + k];
                }
            }
            __syncthreads();

            for (int32_t d = tid; d < vd; d += 128) {
                float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
                for (int32_t k = 0; k < kd; ++k) {
                    const float skd = read_s(k * vd + d);
                    ws0 = qwen::f32_fma_rn(s_w_tile[0][k], skd, ws0);
                    qs0 = qwen::f32_fma_rn(s_q_tile[0][k], skd, qs0);
                    if (cnt > 1) {
                        ws1 = qwen::f32_fma_rn(s_w_tile[1][k], skd, ws1);
                        qs1 = qwen::f32_fma_rn(s_q_tile[1][k], skd, qs1);
                    }
                    if (cnt > 2) {
                        ws2 = qwen::f32_fma_rn(s_w_tile[2][k], skd, ws2);
                        qs2 = qwen::f32_fma_rn(s_q_tile[2][k], skd, qs2);
                    }
                    if (cnt > 3) {
                        ws3 = qwen::f32_fma_rn(s_w_tile[3][k], skd, ws3);
                        qs3 = qwen::f32_fma_rn(s_q_tile[3][k], skd, qs3);
                    }
                }
                const int64_t td0 = static_cast<int64_t>(t0) * vd + d;
                d_ptr[td0] -= ws0;
                o_ptr[td0] = expf(s_g[t0]) * qs0;
                if (cnt > 1) {
                    const int64_t td1 = static_cast<int64_t>(t0 + 1) * vd + d;
                    d_ptr[td1] -= ws1;
                    o_ptr[td1] = expf(s_g[t0 + 1]) * qs1;
                }
                if (cnt > 2) {
                    const int64_t td2 = static_cast<int64_t>(t0 + 2) * vd + d;
                    d_ptr[td2] -= ws2;
                    o_ptr[td2] = expf(s_g[t0 + 2]) * qs2;
                }
                if (cnt > 3) {
                    const int64_t td3 = static_cast<int64_t>(t0 + 3) * vd + d;
                    d_ptr[td3] -= ws3;
                    o_ptr[td3] = expf(s_g[t0 + 3]) * qs3;
                }
            }
            __syncthreads();
        }

        const float g_end = s_g[len - 1];
        const float exp_g_end = expf(g_end);
        for (int32_t i = tid; i < state_count; i += 128) {
            write_s(i, read_s(i) * exp_g_end);
        }
        __syncthreads();

        for (int32_t t0 = 0; t0 < len; t0 += 4) {
            const int32_t cnt = min(4, len - t0);
            for (int32_t j = 0; j < cnt; ++j) {
                const int32_t t = t0 + j;
                const float k_decay = expf(g_end - s_g[t]);
                const int64_t k_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + t) * qk_heads + qh) * kd;
                const int64_t d_off = static_cast<int64_t>(t) * vd;
                for (int32_t k = tid; k < kd; k += 128) {
                    s_w_tile[j][k] = k_norm[k_off + k] * k_decay;
                }
                for (int32_t d = tid; d < vd; d += 128) {
                    s_d_tile[j][d] = d_ptr[d_off + d];
                }
            }
            __syncthreads();

            for (int32_t d = tid; d < vd; d += 128) {
                const float dv0 = s_d_tile[0][d];
                const float dv1 = (cnt > 1) ? s_d_tile[1][d] : 0.0f;
                const float dv2 = (cnt > 2) ? s_d_tile[2][d] : 0.0f;
                const float dv3 = (cnt > 3) ? s_d_tile[3][d] : 0.0f;
                for (int32_t k = 0; k < kd; ++k) {
                    const int32_t idx = k * vd + d;
                    float acc = qwen::f32_fma_rn(s_w_tile[0][k], dv0, read_s(idx));
                    if (cnt > 1) acc = qwen::f32_fma_rn(s_w_tile[1][k], dv1, acc);
                    if (cnt > 2) acc = qwen::f32_fma_rn(s_w_tile[2][k], dv2, acc);
                    if (cnt > 3) acc = qwen::f32_fma_rn(s_w_tile[3][k], dv3, acc);
                    write_s(idx, acc);
                }
            }
            __syncthreads();
        }
    }

    if (use_smem_state) {
        for (int32_t i = tid; i < state_count; i += 128) {
            if constexpr (StateIsBf16) {
                g_state_bf16[i] = qwen::f32_to_bf16(s_state_dyn[i]);
            } else {
                g_state_f32[i] = s_state_dyn[i];
            }
        }
    }
    qwen::qwen_pdl_trigger();
}

// Stage 4 (windowed): Intra-chunk causal attention M = exp(g_cum[t] - g_cum[j]) * (Q @ K^T),
// O = O_inter + M @ Delta, and Qwen4RMSNormGated(sigmoid).
// Grid: (win_chunks, v_heads), Block: 128 threads (4 warps). Static SMEM ~34 KiB.
__global__ __launch_bounds__(128) void gdn_fla_stage4_output_kernel(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ nw,
    const float* __restrict__ g_cum,
    const float* __restrict__ delta_buf,
    const float* __restrict__ o_inter_buf,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ total_chunks_dev,
    uint16_t* __restrict__ output,
    int32_t win_base,
    int32_t qk_heads,
    int32_t v_heads,
    int32_t kd,
    int32_t vd,
    float eps) {
    qwen::qwen_pdl_wait();
    const int32_t local_c = static_cast<int32_t>(blockIdx.x);
    const int32_t c_idx = win_base + local_c;
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (c_idx >= total_chunks_dev[0]) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const GdnChunkDesc desc = chunk_descs[c_idx];
    const int32_t len = desc.len;
    const int32_t qh = head / (v_heads / qk_heads);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;

    __shared__ float s_M[64][64];
    __shared__ union {
        struct {
            uint16_t q[64 * 64];
            uint16_t k[64 * 64];
            float g[64];
        } bf16;
        struct {
            float q[64][33];
            float k[64][33];
            float g[64];
        } qkg;
        float d[64][128];
    } s_work;

    const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
    const bool use_tc_qk = ((kd & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(q_norm) | reinterpret_cast<uintptr_t>(k_norm)) & 15u) == 0u);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (use_tc_qk) {
        if (tid < len) {
            s_work.bf16.g[tid] = g_cum[cb_base + tid];
        }
        float m_acc[8][4] = {};
        for (int32_t kb = 0; kb < kd; kb += 64) {
            const int32_t sw = min(64, kd - kb);
            for (int32_t idx4 = tid; idx4 < 64 * 16; idx4 += 128) {
                const int32_t r = idx4 >> 4;
                const int32_t c4 = idx4 & 15;
                const int32_t c = c4 << 2;
                uint2 q2 = make_uint2(0u, 0u);
                uint2 k2 = make_uint2(0u, 0u);
                if (r < len && c < sw) {
                    const int64_t qk_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + r) * qk_heads + qh) * kd + kb;
                    const float4 qv = __ldg(reinterpret_cast<const float4*>(q_norm + qk_off) + c4);
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(k_norm + qk_off) + c4);
                    const __nv_bfloat162 qb0 = __floats2bfloat162_rn(qv.x, qv.y);
                    const __nv_bfloat162 qb1 = __floats2bfloat162_rn(qv.z, qv.w);
                    const __nv_bfloat162 kb0 = __floats2bfloat162_rn(kv.x, kv.y);
                    const __nv_bfloat162 kb1 = __floats2bfloat162_rn(kv.z, kv.w);
                    q2.x = *reinterpret_cast<const uint32_t*>(&qb0);
                    q2.y = *reinterpret_cast<const uint32_t*>(&qb1);
                    k2.x = *reinterpret_cast<const uint32_t*>(&kb0);
                    k2.y = *reinterpret_cast<const uint32_t*>(&kb1);
                }
                const int32_t off = sm120_attn::swizzle_off<64>(r, c);
                *reinterpret_cast<uint2*>(s_work.bf16.q + off) = q2;
                *reinterpret_cast<uint2*>(s_work.bf16.k + off) = k2;
            }
            __syncthreads();

            #pragma unroll
            for (int32_t k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a[4];
                const int32_t qr = warp * 16 + (lane & 15);
                const int32_t qc = k0 + ((lane >> 4) * 8);
                sm120_attn::ldmatrix_x4(s_work.bf16.q + sm120_attn::swizzle_off<64>(qr, qc), a);

                #pragma unroll
                for (int32_t nt2 = 0; nt2 < 4; ++nt2) {
                    uint32_t b[4];
                    const int32_t kr = nt2 * 16 + (lane & 7) + ((lane >> 4) * 8);
                    const int32_t kc = k0 + (((lane >> 3) & 1) * 8);
                    sm120_attn::ldmatrix_x4(s_work.bf16.k + sm120_attn::swizzle_off<64>(kr, kc), b);
                    const uint32_t b0[2] = {b[0], b[1]};
                    const uint32_t b1[2] = {b[2], b[3]};
                    sm120_attn::mma_m16n8k16(a, b0, m_acc[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
                    sm120_attn::mma_m16n8k16(a, b1, m_acc[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
                }
            }
            __syncthreads();
        }

        const int32_t gid = lane >> 2;
        const int32_t t_in_g = lane & 3;
        const int32_t r0 = warp * 16 + gid;
        const int32_t r1 = r0 + 8;
        const float g_r0 = (r0 < len) ? s_work.bf16.g[r0] : 0.0f;
        const float g_r1 = (r1 < len) ? s_work.bf16.g[r1] : 0.0f;
        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = nt * 8 + t_in_g * 2;
            const int32_t c1 = c0 + 1;
            const float g_c0 = (c0 < len) ? s_work.bf16.g[c0] : 0.0f;
            const float g_c1 = (c1 < len) ? s_work.bf16.g[c1] : 0.0f;
            if (r0 < len) {
                s_M[r0][c0] = (c0 <= r0) ? (m_acc[nt][0] * expf(g_r0 - g_c0)) : 0.0f;
                s_M[r0][c1] = (c1 <= r0) ? (m_acc[nt][1] * expf(g_r0 - g_c1)) : 0.0f;
            }
            if (r1 < len) {
                s_M[r1][c0] = (c0 <= r1) ? (m_acc[nt][2] * expf(g_r1 - g_c0)) : 0.0f;
                s_M[r1][c1] = (c1 <= r1) ? (m_acc[nt][3] * expf(g_r1 - g_c1)) : 0.0f;
            }
        }
        __syncthreads();
    } else
#endif
    {
        if (tid < len) {
            s_work.qkg.g[tid] = g_cum[cb_base + tid];
        }
        for (int32_t idx = tid; idx < 64 * 64; idx += 128) {
            s_M[idx >> 6][idx & 63] = 0.0f;
        }
        __syncthreads();

        for (int32_t kb = 0; kb < kd; kb += 32) {
            const int32_t sw = min(32, kd - kb);
            if (sw == 32 && ((kd & 3) == 0)) {
                for (int32_t idx4 = tid; idx4 < len * 8; idx4 += 128) {
                    const int32_t r = idx4 >> 3;
                    const int32_t c4 = idx4 & 7;
                    const int64_t qk_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + r) * qk_heads + qh) * kd + kb;
                    const float4 qv = __ldg(reinterpret_cast<const float4*>(q_norm + qk_off) + c4);
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(k_norm + qk_off) + c4);
                    const int32_t c = c4 * 4;
                    s_work.qkg.q[r][c + 0] = qv.x;
                    s_work.qkg.q[r][c + 1] = qv.y;
                    s_work.qkg.q[r][c + 2] = qv.z;
                    s_work.qkg.q[r][c + 3] = qv.w;
                    s_work.qkg.k[r][c + 0] = kv.x;
                    s_work.qkg.k[r][c + 1] = kv.y;
                    s_work.qkg.k[r][c + 2] = kv.z;
                    s_work.qkg.k[r][c + 3] = kv.w;
                }
            } else {
                for (int32_t idx = tid; idx < len * sw; idx += 128) {
                    const int32_t r = idx / sw;
                    const int32_t c = idx % sw;
                    const int64_t qk_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + r) * qk_heads + qh) * kd + kb + c;
                    s_work.qkg.q[r][c] = q_norm[qk_off];
                    s_work.qkg.k[r][c] = k_norm[qk_off];
                }
            }
            __syncthreads();

            for (int32_t idx = tid; idx < len * len; idx += 128) {
                const int32_t t = idx / len;
                const int32_t j = idx % len;
                if (j <= t) {
                    float dot = s_M[t][j];
                    #pragma unroll 4
                    for (int32_t c = 0; c < sw; ++c) {
                        dot = qwen::f32_fma_rn(s_work.qkg.q[t][c], s_work.qkg.k[j][c], dot);
                    }
                    s_M[t][j] = dot;
                }
            }
            __syncthreads();
        }

        for (int32_t idx = tid; idx < len * len; idx += 128) {
            const int32_t t = idx / len;
            const int32_t j = idx % len;
            if (j <= t) {
                s_M[t][j] *= expf(s_work.qkg.g[t] - s_work.qkg.g[j]);
            }
        }
        __syncthreads();
    }

    const float* d_ptr = delta_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * vd;
    const float* o_inter_ptr = o_inter_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * vd;
    const bool use_smem_d = (vd <= 128) && ((vd & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(d_ptr) & 15u) == 0u);
    if (use_smem_d) {
        const int32_t row4 = vd >> 2;
        for (int32_t idx4 = tid; idx4 < len * row4; idx4 += 128) {
            const int32_t r = idx4 / row4;
            const int32_t c4 = idx4 - r * row4;
            reinterpret_cast<float4*>(s_work.d[r])[c4] =
                __ldg(reinterpret_cast<const float4*>(d_ptr + static_cast<int64_t>(r) * vd) + c4);
        }
        __syncthreads();
    }

    for (int32_t t = warp; t < len; t += 4) {
        const int64_t v_base = (static_cast<int64_t>(desc.start + t) * v_heads + head) * vd;
        float o_regs[8];
        float ss = 0.0f;
        int32_t k_reg = 0;
        for (int32_t d = lane; d < vd; d += 32, ++k_reg) {
            float o_val = o_inter_ptr[static_cast<int64_t>(t) * vd + d];
            if (use_smem_d) {
                for (int32_t j = 0; j <= t; ++j) {
                    o_val = qwen::f32_fma_rn(s_M[t][j], s_work.d[j][d], o_val);
                }
            } else {
                for (int32_t j = 0; j <= t; ++j) {
                    o_val = qwen::f32_fma_rn(s_M[t][j], d_ptr[static_cast<int64_t>(j) * vd + d], o_val);
                }
            }
            o_regs[k_reg] = o_val;
            ss = qwen::f32_fma_rn(o_val, o_val, ss);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        }
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(ss, static_cast<float>(vd)) + eps);
        k_reg = 0;
        for (int32_t d = lane; d < vd; d += 32, ++k_reg) {
            const uint16_t normed = qwen::f32_to_bf16(o_regs[k_reg] * rstd);
            const uint16_t weighted = qwen::f32_to_bf16(
                qwen::bf16_to_f32(normed) * qwen::bf16_to_f32(__ldg(nw + d)));
            const float val = qwen::bf16_to_f32(weighted) *
                qwen::sigmoid(qwen::bf16_to_f32(__ldg(z + v_base + d)));
            output[v_base + d] = qwen::f32_to_bf16(val);
        }
    }

    qwen::qwen_pdl_trigger();
}

// Tensor Core Stage 4 kernel for kd==128, vd==128 on sm_80+ (BF16 workspace).
// Computes BOTH causal Q@K^T and O = O_inter + M@Delta via mma_m16n8k16 with warp-uniform
// causal skips (37.5% fewer MMAs), plus register-resident Qwen4RMSNormGated(sigmoid).
// Grid: (win_chunks, v_heads), Block: 128 threads (4 warps). Static SMEM = 24,832 B -> 4 CTAs/SM.
__global__ __launch_bounds__(128) void gdn_fla_stage4_output_tc_kernel(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ k_norm,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ nw,
    const float* __restrict__ g_cum,
    const uint16_t* __restrict__ delta_buf,
    const uint16_t* __restrict__ o_inter_buf,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ total_chunks_dev,
    uint16_t* __restrict__ output,
    int32_t win_base,
    int32_t qk_heads,
    int32_t v_heads,
    float eps) {
    qwen::qwen_pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t local_c = static_cast<int32_t>(blockIdx.x);
    const int32_t c_idx = win_base + local_c;
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (c_idx >= total_chunks_dev[0]) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const GdnChunkDesc desc = chunk_descs[c_idx];
    const int32_t len = desc.len;
    const int32_t qh = head / (v_heads / qk_heads);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;

    __shared__ alignas(16) uint16_t s_M_bf16[64 * 64]; //  8,192 B
    __shared__ union {
        struct {
            alignas(16) uint16_t q[64 * 64];           //  8,192 B
            alignas(16) uint16_t k[64 * 64];           //  8,192 B
        } qk;
        alignas(16) uint16_t d[2][64 * 64];            // 16,384 B (full Delta[64][128])
    } s_work;
    __shared__ float s_g[64];                          //    256 B (total = 24,832 B)

    const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
    if (tid < len) {
        s_g[tid] = g_cum[cb_base + tid];
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    // 1. Causal Q @ K^T (64x128 @ 128x64) via Tensor Cores with warp-uniform causal skip (nt2 <= warp).
    float m_acc[8][4] = {};
    #pragma unroll
    for (int32_t kb = 0; kb < 128; kb += 64) {
        for (int32_t idx8 = tid; idx8 < 64 * 8; idx8 += 128) {
            const int32_t r = idx8 >> 3;
            const int32_t c8 = idx8 & 7;
            const int32_t c = c8 << 3;
            const int32_t off = sm120_attn::swizzle_off<64>(r, c);
            if (r < len) {
                const int64_t qk_off = ((static_cast<int64_t>(local_c) * kGdnChunkSize + r) * qk_heads + qh) * 128 + kb;
                *reinterpret_cast<uint4*>(s_work.qk.q + off) =
                    __ldg(reinterpret_cast<const uint4*>(q_norm + qk_off) + c8);
                *reinterpret_cast<uint4*>(s_work.qk.k + off) =
                    __ldg(reinterpret_cast<const uint4*>(k_norm + qk_off) + c8);
            } else {
                *reinterpret_cast<uint4*>(s_work.qk.q + off) = zero4;
                *reinterpret_cast<uint4*>(s_work.qk.k + off) = zero4;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int32_t k0 = 0; k0 < 64; k0 += 16) {
            uint32_t a[4];
            const int32_t qr = warp * 16 + (lane & 15);
            const int32_t qc = k0 + ((lane >> 4) * 8);
            sm120_attn::ldmatrix_x4(s_work.qk.q + sm120_attn::swizzle_off<64>(qr, qc), a);

            for (int32_t nt2 = 0; nt2 <= warp; ++nt2) {
                uint32_t b[4];
                const int32_t kr = nt2 * 16 + (lane & 7) + ((lane >> 4) * 8);
                const int32_t kc = k0 + (((lane >> 3) & 1) * 8);
                sm120_attn::ldmatrix_x4(s_work.qk.k + sm120_attn::swizzle_off<64>(kr, kc), b);
                const uint32_t b0[2] = {b[0], b[1]};
                const uint32_t b1[2] = {b[2], b[3]};
                sm120_attn::mma_m16n8k16(a, b0, m_acc[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a, b1, m_acc[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
            }
        }
        if (kb == 0) {
            __syncthreads();
        }
    }

    // Write causal masked M = exp(g[r] - g[c]) * (Q@K^T) directly to swizzled s_M_bf16.
    const int32_t r0 = warp * 16 + gid;
    const int32_t r1 = r0 + 8;
    {
        const float g_r0 = (r0 < len) ? s_g[r0] : 0.0f;
        const float g_r1 = (r1 < len) ? s_g[r1] : 0.0f;
        const int32_t max_nt = warp * 2 + 1;
        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = nt * 8 + t_in_g * 2;
            const int32_t c1 = c0 + 1;
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            if (nt <= max_nt) {
                const float g_c0 = (c0 < len) ? s_g[c0] : 0.0f;
                const float g_c1 = (c1 < len) ? s_g[c1] : 0.0f;
                if (r0 < len) {
                    const float m00 = (c0 <= r0) ? (m_acc[nt][0] * expf(g_r0 - g_c0)) : 0.0f;
                    const float m01 = (c1 <= r0) ? (m_acc[nt][1] * expf(g_r0 - g_c1)) : 0.0f;
                    p0 = gdn_pack_bf16_2(m00, m01);
                }
                if (r1 < len) {
                    const float m10 = (c0 <= r1) ? (m_acc[nt][2] * expf(g_r1 - g_c0)) : 0.0f;
                    const float m11 = (c1 <= r1) ? (m_acc[nt][3] * expf(g_r1 - g_c1)) : 0.0f;
                    p1 = gdn_pack_bf16_2(m10, m11);
                }
            }
            *reinterpret_cast<uint32_t*>(s_M_bf16 + sm120_attn::swizzle_off<64>(r0, c0)) = p0;
            *reinterpret_cast<uint32_t*>(s_M_bf16 + sm120_attn::swizzle_off<64>(r1, c0)) = p1;
        }
    }
    __syncthreads();

    // 2. Stage full Delta[64][128] (BF16) into s_work.d[0..1] via coalesced uint4 loads.
    const uint16_t* d_ptr = delta_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
    for (int32_t idx8 = tid; idx8 < 64 * 8; idx8 += 128) {
        const int32_t r = idx8 >> 3;
        const int32_t c8 = idx8 & 7;
        const int32_t c = c8 << 3;
        const int32_t off = sm120_attn::swizzle_off<64>(r, c);
        if (r < len) {
            const uint16_t* row_ptr = d_ptr + static_cast<int64_t>(r) * 128;
            *reinterpret_cast<uint4*>(s_work.d[0] + off) =
                __ldg(reinterpret_cast<const uint4*>(row_ptr) + c8);
            *reinterpret_cast<uint4*>(s_work.d[1] + off) =
                __ldg(reinterpret_cast<const uint4*>(row_ptr + 64) + c8);
        } else {
            *reinterpret_cast<uint4*>(s_work.d[0] + off) = zero4;
            *reinterpret_cast<uint4*>(s_work.d[1] + off) = zero4;
        }
    }
    __syncthreads();

    // 3. Initialize O_acc[2][8][4] from O_inter (BF16) and accumulate M @ Delta via Tensor Cores.
    const uint16_t* o_inter_ptr = o_inter_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
    float o_acc[2][8][4];
    #pragma unroll
    for (int32_t vb_idx = 0; vb_idx < 2; ++vb_idx) {
        const int32_t vb = vb_idx * 64;
        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = vb + nt * 8 + t_in_g * 2;
            if (r0 < len) {
                const uint32_t o0 = __ldg(reinterpret_cast<const uint32_t*>(o_inter_ptr + static_cast<int64_t>(r0) * 128 + c0));
                o_acc[vb_idx][nt][0] = qwen::bf16_to_f32(static_cast<uint16_t>(o0 & 0xFFFFu));
                o_acc[vb_idx][nt][1] = qwen::bf16_to_f32(static_cast<uint16_t>(o0 >> 16));
            } else {
                o_acc[vb_idx][nt][0] = 0.0f;
                o_acc[vb_idx][nt][1] = 0.0f;
            }
            if (r1 < len) {
                const uint32_t o1 = __ldg(reinterpret_cast<const uint32_t*>(o_inter_ptr + static_cast<int64_t>(r1) * 128 + c0));
                o_acc[vb_idx][nt][2] = qwen::bf16_to_f32(static_cast<uint16_t>(o1 & 0xFFFFu));
                o_acc[vb_idx][nt][3] = qwen::bf16_to_f32(static_cast<uint16_t>(o1 >> 16));
            } else {
                o_acc[vb_idx][nt][2] = 0.0f;
                o_acc[vb_idx][nt][3] = 0.0f;
            }
        }
    }

    const int32_t k0_lim = warp * 16;
    for (int32_t k0 = 0; k0 <= k0_lim; k0 += 16) {
        uint32_t a[4];
        const int32_t ar = warp * 16 + (lane & 15);
        const int32_t ac = k0 + ((lane >> 4) * 8);
        sm120_attn::ldmatrix_x4(s_M_bf16 + sm120_attn::swizzle_off<64>(ar, ac), a);

        #pragma unroll
        for (int32_t vb_idx = 0; vb_idx < 2; ++vb_idx) {
            #pragma unroll
            for (int32_t nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t b[4];
                const int32_t br = k0 + (lane & 15);
                const int32_t bc = nt2 * 16 + ((lane >> 4) * 8);
                sm120_attn::ldmatrix_x4_trans(s_work.d[vb_idx] + sm120_attn::swizzle_off<64>(br, bc), b);
                const uint32_t b0[2] = {b[0], b[1]};
                const uint32_t b1[2] = {b[2], b[3]};
                sm120_attn::mma_m16n8k16(a, b0, o_acc[vb_idx][nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a, b1, o_acc[vb_idx][nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
            }
        }
    }

    // 4. Register-resident Qwen4RMSNormGated(sigmoid): 4 lanes (t_in_g=0..3) own all 128 cols of r0 & r1.
    float ss0 = 0.0f;
    float ss1 = 0.0f;
    #pragma unroll
    for (int32_t vb_idx = 0; vb_idx < 2; ++vb_idx) {
        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            ss0 = qwen::f32_fma_rn(o_acc[vb_idx][nt][0], o_acc[vb_idx][nt][0], ss0);
            ss0 = qwen::f32_fma_rn(o_acc[vb_idx][nt][1], o_acc[vb_idx][nt][1], ss0);
            ss1 = qwen::f32_fma_rn(o_acc[vb_idx][nt][2], o_acc[vb_idx][nt][2], ss1);
            ss1 = qwen::f32_fma_rn(o_acc[vb_idx][nt][3], o_acc[vb_idx][nt][3], ss1);
        }
    }
    ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 1);
    ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 2);
    ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 1);
    ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 2);

    const float rstd0 = qwen::f32_rsqrt_rn(qwen::f32_div_rn(ss0, 128.0f) + eps);
    const float rstd1 = qwen::f32_rsqrt_rn(qwen::f32_div_rn(ss1, 128.0f) + eps);

    const bool io_aligned4 = (((reinterpret_cast<uintptr_t>(z) |
        reinterpret_cast<uintptr_t>(nw) | reinterpret_cast<uintptr_t>(output)) & 3u) == 0u);
    const int64_t v_base_r0 = (static_cast<int64_t>(desc.start + r0) * v_heads + head) * 128;
    const int64_t v_base_r1 = (static_cast<int64_t>(desc.start + r1) * v_heads + head) * 128;

    auto apply_gated_norm = [](float o_val, float rstd, float nw_f, float z_f) -> uint16_t {
        const uint16_t normed = qwen::f32_to_bf16(o_val * rstd);
        const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * nw_f);
        return qwen::f32_to_bf16(qwen::bf16_to_f32(weighted) * qwen::sigmoid(z_f));
    };

    #pragma unroll
    for (int32_t vb_idx = 0; vb_idx < 2; ++vb_idx) {
        const int32_t vb = vb_idx * 64;
        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = vb + nt * 8 + t_in_g * 2;
            float nw0, nw1;
            if (io_aligned4) {
                const uint32_t nwr = __ldg(reinterpret_cast<const uint32_t*>(nw + c0));
                nw0 = qwen::bf16_to_f32(static_cast<uint16_t>(nwr & 0xFFFFu));
                nw1 = qwen::bf16_to_f32(static_cast<uint16_t>(nwr >> 16));
            } else {
                nw0 = qwen::bf16_to_f32(__ldg(nw + c0));
                nw1 = qwen::bf16_to_f32(__ldg(nw + c0 + 1));
            }
            if (r0 < len) {
                if (io_aligned4) {
                    const uint32_t zr = __ldg(reinterpret_cast<const uint32_t*>(z + v_base_r0 + c0));
                    const uint16_t y0 = apply_gated_norm(o_acc[vb_idx][nt][0], rstd0, nw0,
                        qwen::bf16_to_f32(static_cast<uint16_t>(zr & 0xFFFFu)));
                    const uint16_t y1 = apply_gated_norm(o_acc[vb_idx][nt][1], rstd0, nw1,
                        qwen::bf16_to_f32(static_cast<uint16_t>(zr >> 16)));
                    *reinterpret_cast<uint32_t*>(output + v_base_r0 + c0) =
                        static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
                } else {
                    output[v_base_r0 + c0 + 0] = apply_gated_norm(o_acc[vb_idx][nt][0], rstd0, nw0,
                        qwen::bf16_to_f32(__ldg(z + v_base_r0 + c0 + 0)));
                    output[v_base_r0 + c0 + 1] = apply_gated_norm(o_acc[vb_idx][nt][1], rstd0, nw1,
                        qwen::bf16_to_f32(__ldg(z + v_base_r0 + c0 + 1)));
                }
            }
            if (r1 < len) {
                if (io_aligned4) {
                    const uint32_t zr = __ldg(reinterpret_cast<const uint32_t*>(z + v_base_r1 + c0));
                    const uint16_t y0 = apply_gated_norm(o_acc[vb_idx][nt][2], rstd1, nw0,
                        qwen::bf16_to_f32(static_cast<uint16_t>(zr & 0xFFFFu)));
                    const uint16_t y1 = apply_gated_norm(o_acc[vb_idx][nt][3], rstd1, nw1,
                        qwen::bf16_to_f32(static_cast<uint16_t>(zr >> 16)));
                    *reinterpret_cast<uint32_t*>(output + v_base_r1 + c0) =
                        static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
                } else {
                    output[v_base_r1 + c0 + 0] = apply_gated_norm(o_acc[vb_idx][nt][2], rstd1, nw0,
                        qwen::bf16_to_f32(__ldg(z + v_base_r1 + c0 + 0)));
                    output[v_base_r1 + c0 + 1] = apply_gated_norm(o_acc[vb_idx][nt][3], rstd1, nw1,
                        qwen::bf16_to_f32(__ldg(z + v_base_r1 + c0 + 1)));
                }
            }
        }
    }
#endif
    qwen::qwen_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Optimized 3-Stage Fused/Pipelined FLA Chunkwise Prefill Kernels (kd=128, vd=128)
// Controlled by DRAGHAENGINE_GDN_PREFILL_OPT=1|0 (default 1).
// Uses contiguous [win_chunks, qk_heads, 64, 128] layout for q_norm/k_norm and
// eliminates beta_buf HBM round-trips, Stage 1 launch, and uncoalesced 4B stores.
// ---------------------------------------------------------------------------

// Fused Stage 1 + Stage 2 TC kernel for kd==128, vd==128 on sm_80+.
// Grid: (win_chunks, v_heads), Block: 128 threads (4 warps).
// Static SMEM = 33,792 B (33.0 KiB -> 3 CTAs/SM = 99 KiB on SM120 with max carveout).
// Eliminates:
// - Separate Stage 1 kernel launch and beta_buf HBM write/read
// - g_cum HBM re-read and 2x k_norm HBM re-reads (keeps K_norm in s_K0/s_K1 for both K@K^T and W)
// - Uncoalesced 4B stores of W and U (staged through out_stage for 16B uint4 coalesced stores)
// - Idle warps during triangular inversion (4-warp parallel 16x16 -> 32x32 -> 64x64 exact FP32 inverse)
__global__ __launch_bounds__(128) void gdn_fla_stage12_fused_tc_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ total_chunks_dev,
    uint16_t* __restrict__ q_norm_out,
    uint16_t* __restrict__ k_norm_out,
    float* __restrict__ g_cum_out,
    uint16_t* __restrict__ w_out,
    uint16_t* __restrict__ u_out,
    int32_t win_base,
    int32_t qk_heads,
    int32_t v_heads) {
    qwen::qwen_pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t local_c = static_cast<int32_t>(blockIdx.x);
    const int32_t c_idx = win_base + local_c;
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (c_idx >= total_chunks_dev[0]) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const GdnChunkDesc desc = chunk_descs[c_idx];
    const int32_t len = desc.len;
    const int32_t q_per_k = v_heads / qk_heads;
    const int32_t qh = head / q_per_k;
    const int32_t sub = head - qh * q_per_k;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;

    __shared__ union {
        float A[64][65];                             // 16,640 B (exact FP32 I+L and (I+L)^{-1})
        struct {
            alignas(16) uint16_t A_bf16[64 * 64];    //  8,192 B (swizzled inverted T)
            alignas(16) uint16_t out_stage[64 * 64]; //  8,192 B (flat [64][64] coalesced store staging)
        } post;
    } s_main;                                        // 16,640 B
    __shared__ alignas(16) uint16_t s_K0[64 * 64];   //  8,192 B (K_norm[:,0..63], then V_scaled[:,0..63])
    __shared__ alignas(16) uint16_t s_K1[64 * 64];   //  8,192 B (K_norm[:,64..127], then V_scaled[:,64..127])
    __shared__ float s_g[64];                        //    256 B
    __shared__ float s_b[64];                        //    256 B
    __shared__ float s_ks[64];                       //    256 B (Total = 33,792 B = 33.0 KiB)

    // 0. Compute g_cum (2-warp inclusive prefix sum) and beta directly into SMEM; write g_cum_out.
    float g_val = 0.0f;
    float b_val = 0.0f;
    if (tid < len) {
        const int64_t ab_idx = static_cast<int64_t>(desc.start + tid) * v_heads + head;
        const float al = expf(qwen::bf16_to_f32(__ldg(a_log + head)));
        const float dt = qwen::bf16_to_f32(__ldg(dt_bias + head));
        const float av = qwen::bf16_to_f32(__ldg(a + ab_idx));
        const float bv = qwen::bf16_to_f32(__ldg(b + ab_idx));
        g_val = -al * qwen::softplus(av + dt);
        b_val = qwen::sigmoid(bv);
    }
    if (warp < 2) {
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xFFFFFFFFu, g_val, off);
            if (lane >= off) g_val += up;
        }
        if (tid == 31) {
            s_main.A[0][0] = g_val;
        }
    }
    __syncthreads();

    if (tid < len) {
        if (warp == 1) {
            g_val += s_main.A[0][0];
        }
        const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
        s_g[tid] = g_val;
        s_b[tid] = b_val;
        s_ks[tid] = b_val * expf(g_val);
        g_cum_out[cb_base + tid] = g_val;
    }

    // 1. L2-normalize K directly into swizzled s_K0/s_K1; striped-write contiguous k_norm_out & q_norm_out.
    {
        constexpr float kInvSqrt128 = 0.08838834764831844f;
        const bool qk_aligned8 =
            (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)) & 7u) == 0u);
        const int32_t j4 = lane * 4;
        uint16_t* s_k_half = (lane < 16) ? s_K0 : s_K1;
        const int32_t c_local = (lane & 15) * 4;
        const int64_t qk_chunk_base = (static_cast<int64_t>(local_c) * qk_heads + qh) * 64 * 128;
        const uint2 zero2 = make_uint2(0u, 0u);

        for (int32_t r = warp; r < 64; r += 4) {
            const int32_t sw_off = sm120_attn::swizzle_off<64>(r, c_local);
            if (r < len) {
                const int64_t qk_in = (static_cast<int64_t>(desc.start + r) * qk_heads + qh) * 128 + j4;
                float k0, k1, k2, k3;
                if (qk_aligned8) {
                    const uint2 kr = __ldg(reinterpret_cast<const uint2*>(k + qk_in));
                    k0 = qwen::bf16_to_f32(static_cast<uint16_t>(kr.x & 0xFFFFu));
                    k1 = qwen::bf16_to_f32(static_cast<uint16_t>(kr.x >> 16));
                    k2 = qwen::bf16_to_f32(static_cast<uint16_t>(kr.y & 0xFFFFu));
                    k3 = qwen::bf16_to_f32(static_cast<uint16_t>(kr.y >> 16));
                } else {
                    k0 = qwen::bf16_to_f32(__ldg(k + qk_in + 0));
                    k1 = qwen::bf16_to_f32(__ldg(k + qk_in + 1));
                    k2 = qwen::bf16_to_f32(__ldg(k + qk_in + 2));
                    k3 = qwen::bf16_to_f32(__ldg(k + qk_in + 3));
                }
                float ssk = qwen::f32_fma_rn(k0, k0, 0.0f);
                ssk = qwen::f32_fma_rn(k1, k1, ssk);
                ssk = qwen::f32_fma_rn(k2, k2, ssk);
                ssk = qwen::f32_fma_rn(k3, k3, ssk);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ssk += __shfl_xor_sync(0xFFFFFFFFu, ssk, off);
                }
                const float k_scale = qwen::f32_rsqrt_rn(ssk + 1e-6f);
                uint2 ko;
                ko.x = gdn_pack_bf16_2(k0 * k_scale, k1 * k_scale);
                ko.y = gdn_pack_bf16_2(k2 * k_scale, k3 * k_scale);
                *reinterpret_cast<uint2*>(s_k_half + sw_off) = ko;

                if ((r % q_per_k) == sub) {
                    const int64_t qk_out = qk_chunk_base + static_cast<int64_t>(r) * 128 + j4;
                    *reinterpret_cast<uint2*>(k_norm_out + qk_out) = ko;

                    float q0, q1, q2, q3;
                    if (qk_aligned8) {
                        const uint2 qr = __ldg(reinterpret_cast<const uint2*>(q + qk_in));
                        q0 = qwen::bf16_to_f32(static_cast<uint16_t>(qr.x & 0xFFFFu));
                        q1 = qwen::bf16_to_f32(static_cast<uint16_t>(qr.x >> 16));
                        q2 = qwen::bf16_to_f32(static_cast<uint16_t>(qr.y & 0xFFFFu));
                        q3 = qwen::bf16_to_f32(static_cast<uint16_t>(qr.y >> 16));
                    } else {
                        q0 = qwen::bf16_to_f32(__ldg(q + qk_in + 0));
                        q1 = qwen::bf16_to_f32(__ldg(q + qk_in + 1));
                        q2 = qwen::bf16_to_f32(__ldg(q + qk_in + 2));
                        q3 = qwen::bf16_to_f32(__ldg(q + qk_in + 3));
                    }
                    float ssq = qwen::f32_fma_rn(q0, q0, 0.0f);
                    ssq = qwen::f32_fma_rn(q1, q1, ssq);
                    ssq = qwen::f32_fma_rn(q2, q2, ssq);
                    ssq = qwen::f32_fma_rn(q3, q3, ssq);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, off);
                    }
                    const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * kInvSqrt128;
                    uint2 qo;
                    qo.x = gdn_pack_bf16_2(q0 * q_scale, q1 * q_scale);
                    qo.y = gdn_pack_bf16_2(q2 * q_scale, q3 * q_scale);
                    *reinterpret_cast<uint2*>(q_norm_out + qk_out) = qo;
                }
            } else {
                *reinterpret_cast<uint2*>(s_k_half + sw_off) = zero2;
            }
        }
    }
    __syncthreads();

    // 2. Lower-triangular K @ K^T (64x128 @ 128x64) via Tensor Cores (skip nt2 > warp).
    float kkt[8][4] = {};
    #pragma unroll
    for (int32_t k0 = 0; k0 < 64; k0 += 16) {
        uint32_t a0[4], a1[4];
        const int32_t ar = warp * 16 + (lane & 15);
        const int32_t ac = k0 + ((lane >> 4) * 8);
        const int32_t a_off = sm120_attn::swizzle_off<64>(ar, ac);
        sm120_attn::ldmatrix_x4(s_K0 + a_off, a0);
        sm120_attn::ldmatrix_x4(s_K1 + a_off, a1);

        for (int32_t nt2 = 0; nt2 <= warp; ++nt2) {
            uint32_t b[4];
            const int32_t br = nt2 * 16 + (lane & 7) + ((lane >> 4) * 8);
            const int32_t bc = k0 + (((lane >> 3) & 1) * 8);
            const int32_t b_off = sm120_attn::swizzle_off<64>(br, bc);
            sm120_attn::ldmatrix_x4(s_K0 + b_off, b);
            const uint32_t b0[2] = {b[0], b[1]};
            const uint32_t b1[2] = {b[2], b[3]};
            sm120_attn::mma_m16n8k16(a0, b0, kkt[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
            sm120_attn::mma_m16n8k16(a0, b1, kkt[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));

            sm120_attn::ldmatrix_x4(s_K1 + b_off, b);
            const uint32_t b2[2] = {b[0], b[1]};
            const uint32_t b3[2] = {b[2], b[3]};
            sm120_attn::mma_m16n8k16(a1, b2, kkt[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
            sm120_attn::mma_m16n8k16(a1, b3, kkt[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
        }
    }

    // Build I + L in s_main.A[64][65] from strict lower triangle of K@K^T.
    const int32_t r0 = warp * 16 + gid;
    const int32_t r1 = r0 + 8;
    {
        const float b_r0 = (r0 < len) ? s_b[r0] : 0.0f;
        const float b_r1 = (r1 < len) ? s_b[r1] : 0.0f;
        const float g_r0 = (r0 < len) ? s_g[r0] : 0.0f;
        const float g_r1 = (r1 < len) ? s_g[r1] : 0.0f;
        const int32_t max_nt = warp * 2 + 1;
        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = nt * 8 + t_in_g * 2;
            const int32_t c1 = c0 + 1;
            if (nt <= max_nt) {
                const float g_c0 = (c0 < len) ? s_g[c0] : 0.0f;
                const float g_c1 = (c1 < len) ? s_g[c1] : 0.0f;
                if (r0 < len) {
                    s_main.A[r0][c0] = (c0 < r0) ? (kkt[nt][0] * b_r0 * expf(g_r0 - g_c0)) : ((c0 == r0) ? 1.0f : 0.0f);
                    s_main.A[r0][c1] = (c1 < r0) ? (kkt[nt][1] * b_r0 * expf(g_r0 - g_c1)) : ((c1 == r0) ? 1.0f : 0.0f);
                } else {
                    s_main.A[r0][c0] = 0.0f;
                    s_main.A[r0][c1] = 0.0f;
                }
                if (r1 < len) {
                    s_main.A[r1][c0] = (c0 < r1) ? (kkt[nt][2] * b_r1 * expf(g_r1 - g_c0)) : ((c0 == r1) ? 1.0f : 0.0f);
                    s_main.A[r1][c1] = (c1 < r1) ? (kkt[nt][3] * b_r1 * expf(g_r1 - g_c1)) : ((c1 == r1) ? 1.0f : 0.0f);
                } else {
                    s_main.A[r1][c0] = 0.0f;
                    s_main.A[r1][c1] = 0.0f;
                }
            } else {
                s_main.A[r0][c0] = 0.0f;
                s_main.A[r0][c1] = 0.0f;
                s_main.A[r1][c0] = 0.0f;
                s_main.A[r1][c1] = 0.0f;
            }
        }
    }
    __syncthreads();

    // 3. Exact FP32 4-block hierarchical inversion (16x16 -> 32x32 -> 64x64) using upper triangle as scratch.
    {
        // 3a. All 4 warps invert their 16x16 diagonal blocks in parallel (max 15 serial steps).
        const int32_t b0 = warp * 16;
        const int32_t bm = min(16, max(0, len - b0));
        for (int32_t i = 1; i < bm; ++i) {
            float new_val = 0.0f;
            if (lane < i) {
                float sum = s_main.A[b0 + i][b0 + lane];
                for (int32_t m = lane + 1; m < i; ++m) {
                    sum = qwen::f32_fma_rn(s_main.A[b0 + i][b0 + m], s_main.A[b0 + m][b0 + lane], sum);
                }
                new_val = -sum;
            }
            __syncwarp();
            if (lane < i) {
                s_main.A[b0 + i][b0 + lane] = new_val;
            }
            __syncwarp();
        }
        __syncthreads();

        // 3b. Merge 16x16 -> two 32x32 diagonal inverses (Warp 0: rows 16..31; Warp 2: rows 48..63).
        if (warp == 0 && len > 16) {
            const int32_t r10 = min(16, len - 16);
            for (int32_t idx = lane; idx < r10 * 16; idx += 32) {
                const int32_t i = idx >> 4;
                const int32_t j = idx & 15;
                float sum = s_main.A[16 + i][j];
                for (int32_t m = j + 1; m < 16; ++m) {
                    sum = qwen::f32_fma_rn(s_main.A[16 + i][m], s_main.A[m][j], sum);
                }
                s_main.A[i][16 + j] = sum;
            }
            __syncwarp();
            for (int32_t idx = lane; idx < r10 * 16; idx += 32) {
                const int32_t i = idx >> 4;
                const int32_t j = idx & 15;
                float sum = s_main.A[i][16 + j];
                for (int32_t m = 0; m < i; ++m) {
                    sum = qwen::f32_fma_rn(s_main.A[16 + i][16 + m], s_main.A[m][16 + j], sum);
                }
                s_main.A[16 + i][j] = -sum;
            }
        } else if (warp == 2 && len > 48) {
            const int32_t r32 = len - 48;
            for (int32_t idx = lane; idx < r32 * 16; idx += 32) {
                const int32_t i = idx >> 4;
                const int32_t j = idx & 15;
                float sum = s_main.A[48 + i][32 + j];
                for (int32_t m = j + 1; m < 16; ++m) {
                    sum = qwen::f32_fma_rn(s_main.A[48 + i][32 + m], s_main.A[32 + m][32 + j], sum);
                }
                s_main.A[32 + i][48 + j] = sum;
            }
            __syncwarp();
            for (int32_t idx = lane; idx < r32 * 16; idx += 32) {
                const int32_t i = idx >> 4;
                const int32_t j = idx & 15;
                float sum = s_main.A[32 + i][48 + j];
                for (int32_t m = 0; m < i; ++m) {
                    sum = qwen::f32_fma_rn(s_main.A[48 + i][48 + m], s_main.A[32 + m][48 + j], sum);
                }
                s_main.A[48 + i][32 + j] = -sum;
            }
        }
        __syncthreads();

        // 3c. Merge the two 32x32 blocks -> 64x64 across all 4 warps using s_main.A[0..31][32..63].
        if (len > 32) {
            const int32_t r_tail = len - 32;
            for (int32_t idx = tid; idx < r_tail * 32; idx += 128) {
                const int32_t i = idx >> 5;
                const int32_t j = idx & 31;
                float sum = s_main.A[32 + i][j];
                for (int32_t m = j + 1; m < 32; ++m) {
                    sum = qwen::f32_fma_rn(s_main.A[32 + i][m], s_main.A[m][j], sum);
                }
                s_main.A[i][32 + j] = sum;
            }
            __syncthreads();

            for (int32_t idx = tid; idx < r_tail * 32; idx += 128) {
                const int32_t i = idx >> 5;
                const int32_t j = idx & 31;
                float sum = s_main.A[i][32 + j];
                for (int32_t m = 0; m < i; ++m) {
                    sum = qwen::f32_fma_rn(s_main.A[32 + i][32 + m], s_main.A[m][32 + j], sum);
                }
                s_main.A[32 + i][j] = -sum;
            }
            __syncthreads();
        }
    }

    // 4. Pack lower-triangular T = (I+L)^{-1} into registers, overlay s_main.post.A_bf16,
    //    and scale s_K0/s_K1 in-place by s_ks[r] (zero HBM reads for W!).
    {
        uint2 packed_a[8];
        #pragma unroll
        for (int32_t it = 0; it < 8; ++it) {
            const int32_t idx4 = it * 128 + tid;
            const int32_t r = idx4 >> 4;
            const int32_t c = (idx4 & 15) << 2;
            uint2 a2 = make_uint2(0u, 0u);
            if (r < len && c <= r) {
                const float v0 = s_main.A[r][c + 0];
                const float v1 = (c + 1 <= r) ? s_main.A[r][c + 1] : 0.0f;
                const float v2 = (c + 2 <= r) ? s_main.A[r][c + 2] : 0.0f;
                const float v3 = (c + 3 <= r) ? s_main.A[r][c + 3] : 0.0f;
                a2.x = gdn_pack_bf16_2(v0, v1);
                a2.y = gdn_pack_bf16_2(v2, v3);
            }
            packed_a[it] = a2;
        }
        __syncthreads();

        #pragma unroll
        for (int32_t it = 0; it < 8; ++it) {
            const int32_t idx4 = it * 128 + tid;
            const int32_t r = idx4 >> 4;
            const int32_t c = (idx4 & 15) << 2;
            *reinterpret_cast<uint2*>(s_main.post.A_bf16 + sm120_attn::swizzle_off<64>(r, c)) = packed_a[it];
        }

        for (int32_t idx8 = tid; idx8 < 64 * 8; idx8 += 128) {
            const int32_t r = idx8 >> 3;
            const int32_t c = (idx8 & 7) << 3;
            if (r < len) {
                const int32_t off = sm120_attn::swizzle_off<64>(r, c);
                const float ks = s_ks[r];
                const uint4 k0 = *reinterpret_cast<const uint4*>(s_K0 + off);
                const uint4 k1 = *reinterpret_cast<const uint4*>(s_K1 + off);
                *reinterpret_cast<uint4*>(s_K0 + off) = gdn_scale_bf16_u4(k0, ks);
                *reinterpret_cast<uint4*>(s_K1 + off) = gdn_scale_bf16_u4(k1, ks);
            }
        }
        __syncthreads();
    }

    const int32_t k0_lim = warp * 16;

    // 5. W = T @ K_scaled (64x64 @ 64x128) -> coalesced uint4 stores via s_main.post.out_stage.
    uint16_t* w_dst = w_out + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
    #pragma unroll
    for (int32_t kb_idx = 0; kb_idx < 2; ++kb_idx) {
        const uint16_t* k_mat = (kb_idx == 0) ? s_K0 : s_K1;
        float w_acc[8][4] = {};
        for (int32_t k0 = 0; k0 <= k0_lim; k0 += 16) {
            uint32_t a[4];
            const int32_t ar = warp * 16 + (lane & 15);
            const int32_t ac = k0 + ((lane >> 4) * 8);
            sm120_attn::ldmatrix_x4(s_main.post.A_bf16 + sm120_attn::swizzle_off<64>(ar, ac), a);

            #pragma unroll
            for (int32_t nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t b[4];
                const int32_t br = k0 + (lane & 15);
                const int32_t bc = nt2 * 16 + ((lane >> 4) * 8);
                sm120_attn::ldmatrix_x4_trans(k_mat + sm120_attn::swizzle_off<64>(br, bc), b);
                const uint32_t b0[2] = {b[0], b[1]};
                const uint32_t b1[2] = {b[2], b[3]};
                sm120_attn::mma_m16n8k16(a, b0, w_acc[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a, b1, w_acc[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
            }
        }

        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = nt * 8 + t_in_g * 2;
            *reinterpret_cast<uint32_t*>(s_main.post.out_stage + r0 * 64 + c0) =
                gdn_pack_bf16_2(w_acc[nt][0], w_acc[nt][1]);
            *reinterpret_cast<uint32_t*>(s_main.post.out_stage + r1 * 64 + c0) =
                gdn_pack_bf16_2(w_acc[nt][2], w_acc[nt][3]);
        }
        __syncwarp();
        const int32_t kb = kb_idx * 64;
        #pragma unroll
        for (int32_t it = 0; it < 4; ++it) {
            const int32_t elem8 = it * 32 + lane;
            const int32_t r_out = warp * 16 + (elem8 >> 3);
            const int32_t c_out = (elem8 & 7) << 3;
            if (r_out < len) {
                *reinterpret_cast<uint4*>(w_dst + static_cast<int64_t>(r_out) * 128 + kb + c_out) =
                    *reinterpret_cast<const uint4*>(s_main.post.out_stage + r_out * 64 + c_out);
            }
        }
        if (kb_idx == 0) {
            __syncwarp();
        }
    }
    __syncthreads();

    // 6. Stage full V_scaled[64][128] into s_K0/s_K1 in 1 barrier, compute U = T @ V_scaled -> coalesced uint4.
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const bool v_aligned16 = ((reinterpret_cast<uintptr_t>(v) & 15u) == 0u);
    const bool v_aligned8 = ((reinterpret_cast<uintptr_t>(v) & 7u) == 0u);
    if (v_aligned16) {
        for (int32_t idx8 = tid; idx8 < 64 * 8; idx8 += 128) {
            const int32_t r = idx8 >> 3;
            const int32_t c8 = idx8 & 7;
            const int32_t c = c8 << 3;
            const int32_t off = sm120_attn::swizzle_off<64>(r, c);
            if (r < len) {
                const float br = s_b[r];
                const int64_t v_row = (static_cast<int64_t>(desc.start + r) * v_heads + head) * 128 + c;
                const uint4 vr0 = __ldg(reinterpret_cast<const uint4*>(v + v_row));
                const uint4 vr1 = __ldg(reinterpret_cast<const uint4*>(v + v_row + 64));
                *reinterpret_cast<uint4*>(s_K0 + off) = gdn_scale_bf16_u4(vr0, br);
                *reinterpret_cast<uint4*>(s_K1 + off) = gdn_scale_bf16_u4(vr1, br);
            } else {
                *reinterpret_cast<uint4*>(s_K0 + off) = zero4;
                *reinterpret_cast<uint4*>(s_K1 + off) = zero4;
            }
        }
    } else {
        for (int32_t idx4 = tid; idx4 < 64 * 16; idx4 += 128) {
            const int32_t r = idx4 >> 4;
            const int32_t c = (idx4 & 15) << 2;
            const int32_t off = sm120_attn::swizzle_off<64>(r, c);
            uint2 v0 = make_uint2(0u, 0u);
            uint2 v1 = make_uint2(0u, 0u);
            if (r < len) {
                const float br = s_b[r];
                const int64_t v_row = (static_cast<int64_t>(desc.start + r) * v_heads + head) * 128 + c;
                if (v_aligned8) {
                    const uint2 vr0 = __ldg(reinterpret_cast<const uint2*>(v + v_row));
                    const uint2 vr1 = __ldg(reinterpret_cast<const uint2*>(v + v_row + 64));
                    v0.x = gdn_pack_bf16_2(qwen::bf16_to_f32(static_cast<uint16_t>(vr0.x & 0xFFFFu)) * br,
                                           qwen::bf16_to_f32(static_cast<uint16_t>(vr0.x >> 16)) * br);
                    v0.y = gdn_pack_bf16_2(qwen::bf16_to_f32(static_cast<uint16_t>(vr0.y & 0xFFFFu)) * br,
                                           qwen::bf16_to_f32(static_cast<uint16_t>(vr0.y >> 16)) * br);
                    v1.x = gdn_pack_bf16_2(qwen::bf16_to_f32(static_cast<uint16_t>(vr1.x & 0xFFFFu)) * br,
                                           qwen::bf16_to_f32(static_cast<uint16_t>(vr1.x >> 16)) * br);
                    v1.y = gdn_pack_bf16_2(qwen::bf16_to_f32(static_cast<uint16_t>(vr1.y & 0xFFFFu)) * br,
                                           qwen::bf16_to_f32(static_cast<uint16_t>(vr1.y >> 16)) * br);
                } else {
                    v0.x = gdn_pack_bf16_2(qwen::bf16_to_f32(__ldg(v + v_row + 0)) * br,
                                           qwen::bf16_to_f32(__ldg(v + v_row + 1)) * br);
                    v0.y = gdn_pack_bf16_2(qwen::bf16_to_f32(__ldg(v + v_row + 2)) * br,
                                           qwen::bf16_to_f32(__ldg(v + v_row + 3)) * br);
                    v1.x = gdn_pack_bf16_2(qwen::bf16_to_f32(__ldg(v + v_row + 64)) * br,
                                           qwen::bf16_to_f32(__ldg(v + v_row + 65)) * br);
                    v1.y = gdn_pack_bf16_2(qwen::bf16_to_f32(__ldg(v + v_row + 66)) * br,
                                           qwen::bf16_to_f32(__ldg(v + v_row + 67)) * br);
                }
            }
            *reinterpret_cast<uint2*>(s_K0 + off) = v0;
            *reinterpret_cast<uint2*>(s_K1 + off) = v1;
        }
    }
    __syncthreads();

    uint16_t* u_dst = u_out + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
    #pragma unroll
    for (int32_t vb_idx = 0; vb_idx < 2; ++vb_idx) {
        const uint16_t* v_mat = (vb_idx == 0) ? s_K0 : s_K1;
        float u_acc[8][4] = {};
        for (int32_t k0 = 0; k0 <= k0_lim; k0 += 16) {
            uint32_t a[4];
            const int32_t ar = warp * 16 + (lane & 15);
            const int32_t ac = k0 + ((lane >> 4) * 8);
            sm120_attn::ldmatrix_x4(s_main.post.A_bf16 + sm120_attn::swizzle_off<64>(ar, ac), a);

            #pragma unroll
            for (int32_t nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t b[4];
                const int32_t br = k0 + (lane & 15);
                const int32_t bc = nt2 * 16 + ((lane >> 4) * 8);
                sm120_attn::ldmatrix_x4_trans(v_mat + sm120_attn::swizzle_off<64>(br, bc), b);
                const uint32_t b0[2] = {b[0], b[1]};
                const uint32_t b1[2] = {b[2], b[3]};
                sm120_attn::mma_m16n8k16(a, b0, u_acc[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a, b1, u_acc[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
            }
        }

        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = nt * 8 + t_in_g * 2;
            *reinterpret_cast<uint32_t*>(s_main.post.out_stage + r0 * 64 + c0) =
                gdn_pack_bf16_2(u_acc[nt][0], u_acc[nt][1]);
            *reinterpret_cast<uint32_t*>(s_main.post.out_stage + r1 * 64 + c0) =
                gdn_pack_bf16_2(u_acc[nt][2], u_acc[nt][3]);
        }
        __syncwarp();
        const int32_t vb = vb_idx * 64;
        #pragma unroll
        for (int32_t it = 0; it < 4; ++it) {
            const int32_t elem8 = it * 32 + lane;
            const int32_t r_out = warp * 16 + (elem8 >> 3);
            const int32_t c_out = (elem8 & 7) << 3;
            if (r_out < len) {
                *reinterpret_cast<uint4*>(u_dst + static_cast<int64_t>(r_out) * 128 + vb + c_out) =
                    *reinterpret_cast<const uint4*>(s_main.post.out_stage + r_out * 64 + c_out);
            }
        }
        if (vb_idx == 0) {
            __syncwarp();
        }
    }
#endif
    qwen::qwen_pdl_trigger();
}

// Fully-overlapped pipelined TC Stage 3 kernel for kd==128, vd==128 on sm_80+.
// Supports Split=8 (128 threads, col_tile=16, 40,960 B SMEM -> 256 CTAs for seq=1, 2 CTAs/SM on SM120)
// and Split=4 (256 threads, col_tile=32, 49,152 B SMEM -> 2 CTAs/SM on SM120).
// Key optimizations vs baseline stage3_state_tc_kernel:
// 1. Moves k_decay = exp(g_end - g_t) scaling from K[64,128] onto register-resident U_new[64,col_tile]
//    (exact identity: sum_t (k_t * decay_t)^T u_t = sum_t k_t^T (u_t * decay_t)), enabling raw K[c] cp.async
//    overlapped with Phase B (Q@S) and eliminating 8192 BF16 unpack/scale/repack ops + blocking HBM stall!
// 2. Stages U[c] via cp.async alongside W[c] during Phase C -> zero blocking HBM read stall after Phase A!
// 3. Flushes U_new and O_inter via per-warp s_U coalesced uint4 stores (zero extra __syncthreads, 2x less write amp).
// 4. 1-step ldmatrix register double-buffering across volatile asm MMA K-loops.
// 5. Reads contiguous [win_chunks, qk_heads, 64, 128] q_norm / k_norm layout.
template <bool StateIsBf16, int Split>
__global__ __launch_bounds__((Split == 4) ? 256 : 128) void gdn_fla_stage3_state_tc_opt_kernel(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ k_norm,
    const float* __restrict__ g_cum,
    const uint16_t* __restrict__ w_buf,
    uint16_t* __restrict__ u_delta_buf,
    uint16_t* __restrict__ o_inter_buf,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ seq_chunk_offsets,
    void* __restrict__ state_raw,
    const int32_t* __restrict__ state_indices,
    int32_t win_base,
    int32_t win_end,
    int32_t sequences,
    int32_t qk_heads,
    int32_t v_heads) {
    static_assert(Split == 4 || Split == 8, "Split must be 4 or 8");
    qwen::qwen_pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int32_t kColTile = 128 / Split;            // 32 (Split=4) or 16 (Split=8)
    constexpr int32_t kThreads = (Split == 4) ? 256 : 128;
    constexpr int32_t kMatIters = 1024 / kThreads;       // 4 (Split=4) or 8 (Split=8)
    constexpr int32_t kUShift = (Split == 4) ? 2 : 1;
    constexpr int32_t kUMask = (1 << kUShift) - 1;

    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int32_t seq = static_cast<int32_t>(blockIdx.z);
    if (seq >= sequences) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const int32_t c_begin = max(seq_chunk_offsets[seq], win_base);
    const int32_t c_end = min(seq_chunk_offsets[seq + 1], win_end);
    if (c_begin >= c_end) {
        qwen::qwen_pdl_trigger();
        return;
    }

    // Static SMEM: Split=8 -> 38,912 B; Split=4 -> 45,056 B (well below 48 KiB static limit).
    // Dynamic SMEM (s_U_dyn): Split=8 -> 2,048 B (total 40,960 B); Split=4 -> 4,096 B (total 49,152 B).
    extern __shared__ uint16_t s_U_dyn[];
    __shared__ alignas(16) uint16_t s_mat[2][64 * 128];   // 32,768 B double-buffered W / Q / K
    __shared__ alignas(16) uint16_t s_ST[kColTile * 128]; //  8,192 B (Split=4) or 4,096 B (Split=8)
    __shared__ alignas(16) uint16_t s_UT[kColTile * 64];  //  4,096 B (Split=4) or 2,048 B (Split=8)
    auto s_U_at = [&](int32_t r, int32_t c) -> uint16_t* {
        return s_U_dyn + r * kColTile + c;
    };

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t warp_m = warp & 3;
    const int32_t warp_n = (Split == 4) ? (warp >> 2) : 0;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;
    const int32_t n_base = warp_n * 16;
    const int32_t col_base = split_idx * kColTile;
    const int32_t ur_cp = tid >> kUShift;
    const int32_t uc_cp = (tid & kUMask) << 3;

    const int32_t qh = head / (v_heads / qk_heads);
    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int64_t g_off = (static_cast<int64_t>(slot) * v_heads + head) * 128 * 128;
    void* s_head = StateIsBf16
        ? static_cast<void*>(static_cast<uint16_t*>(state_raw) + g_off)
        : static_cast<void*>(static_cast<float*>(state_raw) + g_off);

    // Prefetch first chunk W[c_begin] -> s_mat[0] and U[c_begin] -> s_U BEFORE loading initial S from HBM.
    {
        const int32_t loc0 = c_begin - win_base;
        const int32_t len0 = chunk_descs[c_begin].len;
        const uint16_t* w0_ptr = w_buf + (static_cast<int64_t>(loc0) * v_heads + head) * 64 * 128;
        const uint16_t* u0_ptr = u_delta_buf + (static_cast<int64_t>(loc0) * v_heads + head) * 64 * 128;
        #pragma unroll
        for (int32_t iter = 0; iter < kMatIters; ++iter) {
            const int32_t idx8 = iter * kThreads + tid;
            const int32_t r = idx8 >> 4;
            const int32_t c = (idx8 & 15) << 3;
            sm120_attn::cp_async_16(
                s_mat[0] + sm120_attn::swizzle_off<128>(r, c),
                w0_ptr + static_cast<int64_t>(r) * 128 + c,
                r < len0);
        }
        sm120_attn::cp_async_16(
            s_U_at(ur_cp, uc_cp),
            u0_ptr + static_cast<int64_t>(ur_cp) * 128 + col_base + uc_cp,
            ur_cp < len0);
        sm120_attn::cp_async_commit();
    }

    // Load initial recurrent state S[128][kColTile] into registers S_reg[2][2][4] + s_ST[kColTile][128].
    float S_reg[2][2][4];
    #pragma unroll
    for (int32_t mt = 0; mt < 2; ++mt) {
        const int32_t kr0 = mt * 64 + warp_m * 16 + gid;
        const int32_t kr1 = kr0 + 8;
        #pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
            const float s00 = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr0) * 128 + col_base + c0 + 0);
            const float s01 = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr0) * 128 + col_base + c0 + 1);
            const float s10 = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr1) * 128 + col_base + c0 + 0);
            const float s11 = gdn_load_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr1) * 128 + col_base + c0 + 1);
            S_reg[mt][nt][0] = s00;
            S_reg[mt][nt][1] = s01;
            S_reg[mt][nt][2] = s10;
            S_reg[mt][nt][3] = s11;
            const uint32_t sp0 = gdn_pack_bf16_2(s00, s01);
            const uint32_t sp1 = gdn_pack_bf16_2(s10, s11);
            s_ST[sm120_attn::swizzle_off<128>(c0 + 0, kr0)] = static_cast<uint16_t>(sp0 & 0xFFFFu);
            s_ST[sm120_attn::swizzle_off<128>(c0 + 1, kr0)] = static_cast<uint16_t>(sp0 >> 16);
            s_ST[sm120_attn::swizzle_off<128>(c0 + 0, kr1)] = static_cast<uint16_t>(sp1 & 0xFFFFu);
            s_ST[sm120_attn::swizzle_off<128>(c0 + 1, kr1)] = static_cast<uint16_t>(sp1 >> 16);
        }
    }

    const int32_t r0 = warp_m * 16 + gid;
    const int32_t r1 = r0 + 8;
    const int32_t r_out = warp_m * 16 + (lane >> 1);
    const int32_t c_out = n_base + ((lane & 1) << 3);
    const int32_t ar_base = warp_m * 16 + (lane & 15);
    const int32_t sr_base = n_base + (lane & 7) + ((lane >> 4) * 8);
    const int32_t lane_hi8 = (lane >> 4) * 8;
    const int32_t lane_b8 = ((lane >> 3) & 1) * 8;

    for (int32_t c_idx = c_begin; c_idx < c_end; ++c_idx) {
        const int32_t local_c = c_idx - win_base;
        const int32_t len = chunk_descs[c_idx].len;
        const int32_t p = (c_idx - c_begin) & 1;
        const int32_t q = p ^ 1;

        // Barrier 1: W[c] in s_mat[p], U[c] in s_U, and updated s_ST are ready; s_mat[q] is free.
        sm120_attn::cp_async_wait<0>();
        __syncthreads();

        // Issue async prefetch Q[c] -> s_mat[q] (overlapped with Phase A!).
        {
            const uint16_t* q_chunk = q_norm + (static_cast<int64_t>(local_c) * qk_heads + qh) * 64 * 128;
            #pragma unroll
            for (int32_t iter = 0; iter < kMatIters; ++iter) {
                const int32_t idx8 = iter * kThreads + tid;
                const int32_t r = idx8 >> 4;
                const int32_t c = (idx8 & 15) << 3;
                sm120_attn::cp_async_16(
                    s_mat[q] + sm120_attn::swizzle_off<128>(r, c),
                    q_chunk + static_cast<int64_t>(r) * 128 + c,
                    r < len);
            }
            sm120_attn::cp_async_commit();
        }

        // Load per-row g_cum scalars directly via L1-cached __ldg (0 SMEM, 0 extra barriers).
        const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
        const float g_end = __ldg(g_cum + cb_base + len - 1);
        const float g_r0 = (r0 < len) ? __ldg(g_cum + cb_base + r0) : 0.0f;
        const float g_r1 = (r1 < len) ? __ldg(g_cum + cb_base + r1) : 0.0f;
        const float k_decay_r0 = (r0 < len) ? expf(g_end - g_r0) : 0.0f;
        const float k_decay_r1 = (r1 < len) ? expf(g_end - g_r1) : 0.0f;
        const float eg_r0 = (r0 < len) ? expf(g_r0) : 0.0f;
        const float eg_r1 = (r1 < len) ? expf(g_r1) : 0.0f;
        const float exp_g_end = expf(g_end);

        // Phase A: W @ S (64x128 @ 128xkColTile) with 1-step ldmatrix register double-buffering.
        float ws[2][4] = {};
        {
            uint32_t a_cur[4], b_cur[4];
            sm120_attn::ldmatrix_x4(s_mat[p] + sm120_attn::swizzle_off<128>(ar_base, lane_hi8), a_cur);
            sm120_attn::ldmatrix_x4(s_ST + sm120_attn::swizzle_off<128>(sr_base, lane_b8), b_cur);
            #pragma unroll
            for (int32_t k0 = 0; k0 < 128; k0 += 16) {
                uint32_t a_nxt[4], b_nxt[4];
                if (k0 + 16 < 128) {
                    sm120_attn::ldmatrix_x4(s_mat[p] + sm120_attn::swizzle_off<128>(ar_base, k0 + 16 + lane_hi8), a_nxt);
                    sm120_attn::ldmatrix_x4(s_ST + sm120_attn::swizzle_off<128>(sr_base, k0 + 16 + lane_b8), b_nxt);
                }
                const uint32_t b0[2] = {b_cur[0], b_cur[1]};
                const uint32_t b1[2] = {b_cur[2], b_cur[3]};
                sm120_attn::mma_m16n8k16(a_cur, b0, ws[0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a_cur, b1, ws[1], static_cast<__nv_bfloat16*>(nullptr));
                if (k0 + 16 < 128) {
                    #pragma unroll
                    for (int32_t i = 0; i < 4; ++i) {
                        a_cur[i] = a_nxt[i];
                        b_cur[i] = b_nxt[i];
                    }
                }
            }
        }

        // U_new = U - W@S (reads s_U from SMEM -> zero HBM stall!), writes scaled U_new -> s_UT,
        // writes unscaled U_new -> s_U, and flushes coalesced uint4 to u_delta_buf.
        #pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
            uint32_t p0_scaled = 0u;
            if (r0 < len) {
                const uint32_t u_raw = *reinterpret_cast<const uint32_t*>(s_U_at(r0, c0));
                const float un0 = qwen::bf16_to_f32(static_cast<uint16_t>(u_raw & 0xFFFFu)) - ws[nt][0];
                const float un1 = qwen::bf16_to_f32(static_cast<uint16_t>(u_raw >> 16)) - ws[nt][1];
                *reinterpret_cast<uint32_t*>(s_U_at(r0, c0)) = gdn_pack_bf16_2(un0, un1);
                p0_scaled = gdn_pack_bf16_2(un0 * k_decay_r0, un1 * k_decay_r0);
            }
            s_UT[sm120_attn::swizzle_off<64>(c0 + 0, r0)] = static_cast<uint16_t>(p0_scaled & 0xFFFFu);
            s_UT[sm120_attn::swizzle_off<64>(c0 + 1, r0)] = static_cast<uint16_t>(p0_scaled >> 16);

            uint32_t p1_scaled = 0u;
            if (r1 < len) {
                const uint32_t u_raw = *reinterpret_cast<const uint32_t*>(s_U_at(r1, c0));
                const float un0 = qwen::bf16_to_f32(static_cast<uint16_t>(u_raw & 0xFFFFu)) - ws[nt][2];
                const float un1 = qwen::bf16_to_f32(static_cast<uint16_t>(u_raw >> 16)) - ws[nt][3];
                *reinterpret_cast<uint32_t*>(s_U_at(r1, c0)) = gdn_pack_bf16_2(un0, un1);
                p1_scaled = gdn_pack_bf16_2(un0 * k_decay_r1, un1 * k_decay_r1);
            }
            s_UT[sm120_attn::swizzle_off<64>(c0 + 0, r1)] = static_cast<uint16_t>(p1_scaled & 0xFFFFu);
            s_UT[sm120_attn::swizzle_off<64>(c0 + 1, r1)] = static_cast<uint16_t>(p1_scaled >> 16);
        }
        __syncwarp();
        if (r_out < len) {
            uint16_t* d_ptr = u_delta_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
            *reinterpret_cast<uint4*>(d_ptr + static_cast<int64_t>(r_out) * 128 + col_base + c_out) =
                *reinterpret_cast<const uint4*>(s_U_at(r_out, c_out));
        }

        // Barrier 2: Q[c] in s_mat[q] and s_UT ready; s_mat[p] and s_U free.
        sm120_attn::cp_async_wait<0>();
        __syncthreads();

        // Issue async prefetch of raw K[c] -> s_mat[p] (overlapped with Phase B!).
        {
            const uint16_t* k_chunk = k_norm + (static_cast<int64_t>(local_c) * qk_heads + qh) * 64 * 128;
            #pragma unroll
            for (int32_t iter = 0; iter < kMatIters; ++iter) {
                const int32_t idx8 = iter * kThreads + tid;
                const int32_t r = idx8 >> 4;
                const int32_t c = (idx8 & 15) << 3;
                sm120_attn::cp_async_16(
                    s_mat[p] + sm120_attn::swizzle_off<128>(r, c),
                    k_chunk + static_cast<int64_t>(r) * 128 + c,
                    r < len);
            }
            sm120_attn::cp_async_commit();
        }

        // Phase B: Q @ S (64x128 @ 128xkColTile) with 1-step ldmatrix register double-buffering.
        float qs[2][4] = {};
        {
            uint32_t a_cur[4], b_cur[4];
            sm120_attn::ldmatrix_x4(s_mat[q] + sm120_attn::swizzle_off<128>(ar_base, lane_hi8), a_cur);
            sm120_attn::ldmatrix_x4(s_ST + sm120_attn::swizzle_off<128>(sr_base, lane_b8), b_cur);
            #pragma unroll
            for (int32_t k0 = 0; k0 < 128; k0 += 16) {
                uint32_t a_nxt[4], b_nxt[4];
                if (k0 + 16 < 128) {
                    sm120_attn::ldmatrix_x4(s_mat[q] + sm120_attn::swizzle_off<128>(ar_base, k0 + 16 + lane_hi8), a_nxt);
                    sm120_attn::ldmatrix_x4(s_ST + sm120_attn::swizzle_off<128>(sr_base, k0 + 16 + lane_b8), b_nxt);
                }
                const uint32_t b0[2] = {b_cur[0], b_cur[1]};
                const uint32_t b1[2] = {b_cur[2], b_cur[3]};
                sm120_attn::mma_m16n8k16(a_cur, b0, qs[0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a_cur, b1, qs[1], static_cast<__nv_bfloat16*>(nullptr));
                if (k0 + 16 < 128) {
                    #pragma unroll
                    for (int32_t i = 0; i < 4; ++i) {
                        a_cur[i] = a_nxt[i];
                        b_cur[i] = b_nxt[i];
                    }
                }
            }
        }

        // Write O_inter = exp(g) * (Q@S) via s_U coalesced uint4 stores.
        #pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
            if (r0 < len) {
                *reinterpret_cast<uint32_t*>(s_U_at(r0, c0)) =
                    gdn_pack_bf16_2(eg_r0 * qs[nt][0], eg_r0 * qs[nt][1]);
            }
            if (r1 < len) {
                *reinterpret_cast<uint32_t*>(s_U_at(r1, c0)) =
                    gdn_pack_bf16_2(eg_r1 * qs[nt][2], eg_r1 * qs[nt][3]);
            }
        }
        __syncwarp();
        if (r_out < len) {
            uint16_t* o_ptr = o_inter_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
            *reinterpret_cast<uint4*>(o_ptr + static_cast<int64_t>(r_out) * 128 + col_base + c_out) =
                *reinterpret_cast<const uint4*>(s_U_at(r_out, c_out));
        }

        // Barrier 3: K[c] in s_mat[p] ready; s_mat[q], s_U, and s_ST free after Phase B.
        sm120_attn::cp_async_wait<0>();
        __syncthreads();

        const bool has_next = (c_idx + 1 < c_end);
        if (has_next) {
            const int32_t next_len = chunk_descs[c_idx + 1].len;
            const uint16_t* wn_ptr = w_buf + (static_cast<int64_t>(local_c + 1) * v_heads + head) * 64 * 128;
            const uint16_t* un_ptr = u_delta_buf + (static_cast<int64_t>(local_c + 1) * v_heads + head) * 64 * 128;
            #pragma unroll
            for (int32_t iter = 0; iter < kMatIters; ++iter) {
                const int32_t idx8 = iter * kThreads + tid;
                const int32_t r = idx8 >> 4;
                const int32_t c = (idx8 & 15) << 3;
                sm120_attn::cp_async_16(
                    s_mat[q] + sm120_attn::swizzle_off<128>(r, c),
                    wn_ptr + static_cast<int64_t>(r) * 128 + c,
                    r < next_len);
            }
            sm120_attn::cp_async_16(
                s_U_at(ur_cp, uc_cp),
                un_ptr + static_cast<int64_t>(ur_cp) * 128 + col_base + uc_cp,
                ur_cp < next_len);
            sm120_attn::cp_async_commit();
        }

        // Phase C: S_reg = exp(g_end) * S_reg + K[c]^T @ U_scaled (128x64 @ 64xkColTile).
        #pragma unroll
        for (int32_t mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int32_t nt = 0; nt < 2; ++nt) {
                S_reg[mt][nt][0] *= exp_g_end;
                S_reg[mt][nt][1] *= exp_g_end;
                S_reg[mt][nt][2] *= exp_g_end;
                S_reg[mt][nt][3] *= exp_g_end;
            }
        }

        #pragma unroll
        for (int32_t t0 = 0; t0 < 64; t0 += 16) {
            uint32_t b[4];
            const int32_t uc = t0 + lane_b8;
            sm120_attn::ldmatrix_x4(s_UT + sm120_attn::swizzle_off<64>(sr_base, uc), b);
            const uint32_t b0[2] = {b[0], b[1]};
            const uint32_t b1[2] = {b[2], b[3]};

            uint32_t a0[4], a1[4];
            const int32_t kr_t = t0 + (lane & 7) + lane_hi8;
            sm120_attn::ldmatrix_x4_trans(s_mat[p] + sm120_attn::swizzle_off<128>(kr_t, warp_m * 16 + lane_b8), a0);
            sm120_attn::ldmatrix_x4_trans(s_mat[p] + sm120_attn::swizzle_off<128>(kr_t, 64 + warp_m * 16 + lane_b8), a1);

            sm120_attn::mma_m16n8k16(a0, b0, S_reg[0][0], static_cast<__nv_bfloat16*>(nullptr));
            sm120_attn::mma_m16n8k16(a0, b1, S_reg[0][1], static_cast<__nv_bfloat16*>(nullptr));
            sm120_attn::mma_m16n8k16(a1, b0, S_reg[1][0], static_cast<__nv_bfloat16*>(nullptr));
            sm120_attn::mma_m16n8k16(a1, b1, S_reg[1][1], static_cast<__nv_bfloat16*>(nullptr));
        }

        if (has_next) {
            #pragma unroll
            for (int32_t mt = 0; mt < 2; ++mt) {
                const int32_t kr0 = mt * 64 + warp_m * 16 + gid;
                const int32_t kr1 = kr0 + 8;
                #pragma unroll
                for (int32_t nt = 0; nt < 2; ++nt) {
                    const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
                    const uint32_t sp0 = gdn_pack_bf16_2(S_reg[mt][nt][0], S_reg[mt][nt][1]);
                    const uint32_t sp1 = gdn_pack_bf16_2(S_reg[mt][nt][2], S_reg[mt][nt][3]);
                    s_ST[sm120_attn::swizzle_off<128>(c0 + 0, kr0)] = static_cast<uint16_t>(sp0 & 0xFFFFu);
                    s_ST[sm120_attn::swizzle_off<128>(c0 + 1, kr0)] = static_cast<uint16_t>(sp0 >> 16);
                    s_ST[sm120_attn::swizzle_off<128>(c0 + 0, kr1)] = static_cast<uint16_t>(sp1 & 0xFFFFu);
                    s_ST[sm120_attn::swizzle_off<128>(c0 + 1, kr1)] = static_cast<uint16_t>(sp1 >> 16);
                }
            }
        }
    }

    // Write final register-resident FP32 state back to global state_raw.
    #pragma unroll
    for (int32_t mt = 0; mt < 2; ++mt) {
        const int32_t kr0 = mt * 64 + warp_m * 16 + gid;
        const int32_t kr1 = kr0 + 8;
        #pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            const int32_t c0 = n_base + nt * 8 + t_in_g * 2;
            gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr0) * 128 + col_base + c0 + 0, S_reg[mt][nt][0]);
            gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr0) * 128 + col_base + c0 + 1, S_reg[mt][nt][1]);
            gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr1) * 128 + col_base + c0 + 0, S_reg[mt][nt][2]);
            gdn_store_state1<StateIsBf16>(s_head, static_cast<int64_t>(kr1) * 128 + col_base + c0 + 1, S_reg[mt][nt][3]);
        }
    }
#endif
    qwen::qwen_pdl_trigger();
}

// Optimized TC Stage 4 kernel for kd==128, vd==128 on sm_80+.
// Grid: (win_chunks, v_heads), Block: 128 threads (4 warps). Static SMEM = 24,832 B -> 4 CTAs/SM.
// Optimizations vs baseline stage4_output_tc_kernel:
// 1. Reads contiguous [win_chunks, qk_heads, 64, 128] q_norm / k_norm via cp.async.
// 2. Overlaps cp.async load of Delta[64][128] behind the causal expf(g_r - g_c) masking loop.
// 3. Computes M @ Delta from 0 (no blocking O_inter load before TC MMAs).
// 4. Coalesced bank-conflict-free swizzled s_work.o_f32 epilogue: uint2 loads of O_inter, z,
//    single-load nw in registers, and coalesced uint2 stores of output (2x less HBM sector traffic).
__global__ __launch_bounds__(128) void gdn_fla_stage4_output_tc_opt_kernel(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ k_norm,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ nw,
    const float* __restrict__ g_cum,
    const uint16_t* __restrict__ delta_buf,
    const uint16_t* __restrict__ o_inter_buf,
    const GdnChunkDesc* __restrict__ chunk_descs,
    const int32_t* __restrict__ total_chunks_dev,
    uint16_t* __restrict__ output,
    int32_t win_base,
    int32_t qk_heads,
    int32_t v_heads,
    float eps) {
    qwen::qwen_pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t local_c = static_cast<int32_t>(blockIdx.x);
    const int32_t c_idx = win_base + local_c;
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (c_idx >= total_chunks_dev[0]) {
        qwen::qwen_pdl_trigger();
        return;
    }

    const GdnChunkDesc desc = chunk_descs[c_idx];
    const int32_t len = desc.len;
    const int32_t qh = head / (v_heads / qk_heads);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t gid = lane >> 2;
    const int32_t t_in_g = lane & 3;

    __shared__ alignas(16) uint16_t s_M_bf16[64 * 64]; //  8,192 B
    __shared__ union {
        struct {
            alignas(16) uint16_t q[64 * 64];           //  8,192 B
            alignas(16) uint16_t k[64 * 64];           //  8,192 B
        } qk;
        alignas(16) uint16_t d[2][64 * 64];            // 16,384 B (Delta[64][128])
        float o_f32[4][8][128];                        // 16,384 B (per-warp 8-row FP32 epilogue)
    } s_work;
    __shared__ float s_g[64];                          //    256 B (Total = 24,832 B -> 4 CTAs/SM)

    const int64_t cb_base = (static_cast<int64_t>(local_c) * v_heads + head) * kGdnChunkSize;
    if (tid < len) {
        s_g[tid] = __ldg(g_cum + cb_base + tid);
    }

    const uint16_t* q_chunk = q_norm + (static_cast<int64_t>(local_c) * qk_heads + qh) * 64 * 128;
    const uint16_t* k_chunk = k_norm + (static_cast<int64_t>(local_c) * qk_heads + qh) * 64 * 128;

    // 1. Causal Q @ K^T (64x128 @ 128x64) via cp.async + Tensor Cores (skip nt2 > warp).
    float m_acc[8][4] = {};
    #pragma unroll
    for (int32_t kb = 0; kb < 128; kb += 64) {
        for (int32_t idx8 = tid; idx8 < 64 * 8; idx8 += 128) {
            const int32_t r = idx8 >> 3;
            const int32_t c = (idx8 & 7) << 3;
            const int32_t off = sm120_attn::swizzle_off<64>(r, c);
            const int64_t qk_off = static_cast<int64_t>(r) * 128 + kb + c;
            sm120_attn::cp_async_16(s_work.qk.q + off, q_chunk + qk_off, r < len);
            sm120_attn::cp_async_16(s_work.qk.k + off, k_chunk + qk_off, r < len);
        }
        sm120_attn::cp_async_commit();
        sm120_attn::cp_async_wait<0>();
        __syncthreads();

        #pragma unroll
        for (int32_t k0 = 0; k0 < 64; k0 += 16) {
            uint32_t a[4];
            const int32_t qr = warp * 16 + (lane & 15);
            const int32_t qc = k0 + ((lane >> 4) * 8);
            sm120_attn::ldmatrix_x4(s_work.qk.q + sm120_attn::swizzle_off<64>(qr, qc), a);

            for (int32_t nt2 = 0; nt2 <= warp; ++nt2) {
                uint32_t b[4];
                const int32_t kr = nt2 * 16 + (lane & 7) + ((lane >> 4) * 8);
                const int32_t kc = k0 + (((lane >> 3) & 1) * 8);
                sm120_attn::ldmatrix_x4(s_work.qk.k + sm120_attn::swizzle_off<64>(kr, kc), b);
                const uint32_t b0[2] = {b[0], b[1]};
                const uint32_t b1[2] = {b[2], b[3]};
                sm120_attn::mma_m16n8k16(a, b0, m_acc[nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a, b1, m_acc[nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
            }
        }
        __syncthreads();
    }

    // 2. Issue async prefetch of full Delta[64][128] -> s_work.d[0..1] OVERLAPPED with expf masking!
    {
        const uint16_t* d_ptr = delta_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
        for (int32_t idx8 = tid; idx8 < 64 * 8; idx8 += 128) {
            const int32_t r = idx8 >> 3;
            const int32_t c = (idx8 & 7) << 3;
            const int32_t off = sm120_attn::swizzle_off<64>(r, c);
            const uint16_t* row_ptr = d_ptr + static_cast<int64_t>(r) * 128 + c;
            sm120_attn::cp_async_16(s_work.d[0] + off, row_ptr, r < len);
            sm120_attn::cp_async_16(s_work.d[1] + off, row_ptr + 64, r < len);
        }
        sm120_attn::cp_async_commit();
    }

    // Write causal masked M = exp(g[r] - g[c]) * (Q@K^T) directly to swizzled s_M_bf16 while Delta loads.
    const int32_t r0 = warp * 16 + gid;
    const int32_t r1 = r0 + 8;
    {
        const float g_r0 = (r0 < len) ? s_g[r0] : 0.0f;
        const float g_r1 = (r1 < len) ? s_g[r1] : 0.0f;
        const int32_t max_nt = warp * 2 + 1;
        #pragma unroll
        for (int32_t nt = 0; nt < 8; ++nt) {
            const int32_t c0 = nt * 8 + t_in_g * 2;
            const int32_t c1 = c0 + 1;
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            if (nt <= max_nt) {
                const float g_c0 = (c0 < len) ? s_g[c0] : 0.0f;
                const float g_c1 = (c1 < len) ? s_g[c1] : 0.0f;
                if (r0 < len) {
                    const float m00 = (c0 <= r0) ? (m_acc[nt][0] * expf(g_r0 - g_c0)) : 0.0f;
                    const float m01 = (c1 <= r0) ? (m_acc[nt][1] * expf(g_r0 - g_c1)) : 0.0f;
                    p0 = gdn_pack_bf16_2(m00, m01);
                }
                if (r1 < len) {
                    const float m10 = (c0 <= r1) ? (m_acc[nt][2] * expf(g_r1 - g_c0)) : 0.0f;
                    const float m11 = (c1 <= r1) ? (m_acc[nt][3] * expf(g_r1 - g_c1)) : 0.0f;
                    p1 = gdn_pack_bf16_2(m10, m11);
                }
            }
            *reinterpret_cast<uint32_t*>(s_M_bf16 + sm120_attn::swizzle_off<64>(r0, c0)) = p0;
            *reinterpret_cast<uint32_t*>(s_M_bf16 + sm120_attn::swizzle_off<64>(r1, c0)) = p1;
        }
    }
    sm120_attn::cp_async_wait<0>();
    __syncthreads();

    // 3. Accumulate M @ Delta from zero (no O_inter stall before Tensor Cores!).
    float o_acc[2][8][4] = {};
    const int32_t k0_lim = warp * 16;
    for (int32_t k0 = 0; k0 <= k0_lim; k0 += 16) {
        uint32_t a[4];
        const int32_t ar = warp * 16 + (lane & 15);
        const int32_t ac = k0 + ((lane >> 4) * 8);
        sm120_attn::ldmatrix_x4(s_M_bf16 + sm120_attn::swizzle_off<64>(ar, ac), a);

        #pragma unroll
        for (int32_t vb_idx = 0; vb_idx < 2; ++vb_idx) {
            #pragma unroll
            for (int32_t nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t b[4];
                const int32_t br = k0 + (lane & 15);
                const int32_t bc = nt2 * 16 + ((lane >> 4) * 8);
                sm120_attn::ldmatrix_x4_trans(s_work.d[vb_idx] + sm120_attn::swizzle_off<64>(br, bc), b);
                const uint32_t b0[2] = {b[0], b[1]};
                const uint32_t b1[2] = {b[2], b[3]};
                sm120_attn::mma_m16n8k16(a, b0, o_acc[vb_idx][nt2 * 2 + 0], static_cast<__nv_bfloat16*>(nullptr));
                sm120_attn::mma_m16n8k16(a, b1, o_acc[vb_idx][nt2 * 2 + 1], static_cast<__nv_bfloat16*>(nullptr));
            }
        }
    }
    __syncthreads();

    // 4. Coalesced FP32 O = O_inter + M@Delta + Qwen4RMSNormGated(sigmoid) via swizzled s_work.o_f32.
    const uint16_t* o_inter_ptr = o_inter_buf + (static_cast<int64_t>(local_c) * v_heads + head) * 64 * 128;
    const bool io_aligned8 = (((reinterpret_cast<uintptr_t>(z) |
        reinterpret_cast<uintptr_t>(nw) | reinterpret_cast<uintptr_t>(output)) & 7u) == 0u);
    const int32_t j4 = lane * 4;

    // Preload 4 norm weights once per thread into registers (reused across all 16 rows!).
    float nw0, nw1, nw2, nw3;
    if (io_aligned8) {
        const uint2 nwr = __ldg(reinterpret_cast<const uint2*>(nw + j4));
        nw0 = qwen::bf16_to_f32(static_cast<uint16_t>(nwr.x & 0xFFFFu));
        nw1 = qwen::bf16_to_f32(static_cast<uint16_t>(nwr.x >> 16));
        nw2 = qwen::bf16_to_f32(static_cast<uint16_t>(nwr.y & 0xFFFFu));
        nw3 = qwen::bf16_to_f32(static_cast<uint16_t>(nwr.y >> 16));
    } else {
        nw0 = qwen::bf16_to_f32(__ldg(nw + j4 + 0));
        nw1 = qwen::bf16_to_f32(__ldg(nw + j4 + 1));
        nw2 = qwen::bf16_to_f32(__ldg(nw + j4 + 2));
        nw3 = qwen::bf16_to_f32(__ldg(nw + j4 + 3));
    }

    auto apply_gated_norm = [](float o_val, float rstd, float nw_f, float z_f) -> uint16_t {
        const uint16_t normed = qwen::f32_to_bf16(o_val * rstd);
        const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * nw_f);
        return qwen::f32_to_bf16(qwen::bf16_to_f32(weighted) * qwen::sigmoid(z_f));
    };

    #pragma unroll
    for (int32_t half = 0; half < 2; ++half) {
        #pragma unroll
        for (int32_t vb_idx = 0; vb_idx < 2; ++vb_idx) {
            const int32_t vb = vb_idx * 64;
            #pragma unroll
            for (int32_t nt = 0; nt < 8; ++nt) {
                const int32_t c0 = vb + nt * 8 + t_in_g * 2;
                const int32_t c_swiz = (((c0 >> 2) ^ gid) << 2) | (c0 & 2);
                const float v0 = (half == 0) ? o_acc[vb_idx][nt][0] : o_acc[vb_idx][nt][2];
                const float v1 = (half == 0) ? o_acc[vb_idx][nt][1] : o_acc[vb_idx][nt][3];
                *reinterpret_cast<float2*>(&s_work.o_f32[warp][gid][c_swiz]) = make_float2(v0, v1);
            }
        }
        __syncwarp();

        #pragma unroll
        for (int32_t rl = 0; rl < 8; ++rl) {
            const int32_t row = warp * 16 + half * 8 + rl;
            if (row < len) {
                float4 ov = *reinterpret_cast<const float4*>(&s_work.o_f32[warp][rl][(lane ^ rl) * 4]);
                const uint2 oi = __ldg(reinterpret_cast<const uint2*>(o_inter_ptr + static_cast<int64_t>(row) * 128 + j4));
                ov.x += qwen::bf16_to_f32(static_cast<uint16_t>(oi.x & 0xFFFFu));
                ov.y += qwen::bf16_to_f32(static_cast<uint16_t>(oi.x >> 16));
                ov.z += qwen::bf16_to_f32(static_cast<uint16_t>(oi.y & 0xFFFFu));
                ov.w += qwen::bf16_to_f32(static_cast<uint16_t>(oi.y >> 16));

                float ss = qwen::f32_fma_rn(ov.x, ov.x, 0.0f);
                ss = qwen::f32_fma_rn(ov.y, ov.y, ss);
                ss = qwen::f32_fma_rn(ov.z, ov.z, ss);
                ss = qwen::f32_fma_rn(ov.w, ov.w, ss);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
                }
                const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(ss, 128.0f) + eps);
                const int64_t v_base = (static_cast<int64_t>(desc.start + row) * v_heads + head) * 128 + j4;

                if (io_aligned8) {
                    const uint2 zr = __ldg(reinterpret_cast<const uint2*>(z + v_base));
                    const uint16_t y0 = apply_gated_norm(ov.x, rstd, nw0, qwen::bf16_to_f32(static_cast<uint16_t>(zr.x & 0xFFFFu)));
                    const uint16_t y1 = apply_gated_norm(ov.y, rstd, nw1, qwen::bf16_to_f32(static_cast<uint16_t>(zr.x >> 16)));
                    const uint16_t y2 = apply_gated_norm(ov.z, rstd, nw2, qwen::bf16_to_f32(static_cast<uint16_t>(zr.y & 0xFFFFu)));
                    const uint16_t y3 = apply_gated_norm(ov.w, rstd, nw3, qwen::bf16_to_f32(static_cast<uint16_t>(zr.y >> 16)));
                    uint2 y_out;
                    y_out.x = static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
                    y_out.y = static_cast<uint32_t>(y2) | (static_cast<uint32_t>(y3) << 16);
                    *reinterpret_cast<uint2*>(output + v_base) = y_out;
                } else {
                    output[v_base + 0] = apply_gated_norm(ov.x, rstd, nw0, qwen::bf16_to_f32(__ldg(z + v_base + 0)));
                    output[v_base + 1] = apply_gated_norm(ov.y, rstd, nw1, qwen::bf16_to_f32(__ldg(z + v_base + 1)));
                    output[v_base + 2] = apply_gated_norm(ov.z, rstd, nw2, qwen::bf16_to_f32(__ldg(z + v_base + 2)));
                    output[v_base + 3] = apply_gated_norm(ov.w, rstd, nw3, qwen::bf16_to_f32(__ldg(z + v_base + 3)));
                }
            }
        }
        if (half == 0) {
            __syncwarp();
        }
    }
#endif
    qwen::qwen_pdl_trigger();
}

int validate_step(const void* q, const void* k, const void* v, const void* z,
    const void* a, const void* b, const void* al, const void* bias,
    const void* nw, const void* state, const void* out,
    int batch, int tokens, int qh, int vh, int kd, int vd, float eps) {
    if (!q || !k || !v || !z || !a || !b || !al || !bias || !nw || !state || !out)
        return qwen::set_error(gdn, "GDN input, state and output pointers must be non-null");
    if (batch <= 0 || tokens <= 0 || qh <= 0 || vh <= 0 || kd <= 0 || vd <= 0 ||
        batch * vh > INT_MAX || kd > 256 || vd > 256 || kd * vd > 65536)
        return qwen::set_error(gdn, "invalid GDN shape (kd, vd <= 256)");
    if (vh % qh != 0) return qwen::set_error(gdn, "v_heads must be a multiple of qk_heads");
    if (!(eps > 0.0f) || !std::isfinite(eps)) return qwen::set_error(gdn, "epsilon must be finite and positive");
    return 0;
}

cudaError_t alloc_stream_ws(void** ptr, size_t bytes, cudaStream_t stream, bool* used_async) {
    cudaError_t err = cudaMalloc(ptr, bytes);
    *used_async = false;
    return err;
}

cudaError_t acquire_gdn_prefill_ws(int dev, size_t needed, void** out_ptr) {
    static std::mutex mu;
    static std::array<CachedGdnDecodeScratch, 16> prefill_ws{};
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(mu);
    if (prefill_ws[dev].capacity < needed) {
        void* next_ptr = nullptr;
        cudaError_t err = cudaMalloc(&next_ptr, needed);
        if (err != cudaSuccess) {
            return err;
        }
        prefill_ws[dev].retire_current();
        prefill_ws[dev].ptr = next_ptr;
        prefill_ws[dev].capacity = needed;
    }
    *out_ptr = prefill_ws[dev].ptr;
    return cudaSuccess;
}

void free_stream_ws(void* ptr, cudaStream_t stream, bool used_async) {
    if (!ptr) return;
#if CUDART_VERSION >= 11020
    if (used_async) {
        cudaFreeAsync(ptr, stream);
        return;
    }
#endif
    (void)stream;
    cudaFree(ptr);
}

} // namespace

extern "C" int32_t qwen_gdn_init(int32_t device) {
    try { return qwen::cuda_init(device, gdn, "libdragha_engine_gdn"); }
    catch (const std::exception& e) { return qwen::set_error(gdn, e.what(), QWEN_CUDA_INTERNAL); }
}

extern "C" int32_t qwen_gdn_conv1d_decode_indexed(
    const uint16_t* input, const uint16_t* weights, float* conv_state,
    uint16_t* output, int32_t batch, int32_t channels,
    const int32_t* state_indices, cudaStream_t stream) {
    if (!input || !weights || !conv_state || !output)
        return qwen::set_error(gdn, "GDN decode conv pointers must be non-null");
    if (batch <= 0 || channels <= 0)
        return qwen::set_error(gdn, "GDN decode conv shape must be positive");
    const int64_t total_elems = static_cast<int64_t>(batch) * channels;
    const bool vec2 = (total_elems <= 16384) && ((channels & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(conv_state) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 3u) == 0u);
    if (vec2) {
        const int64_t total_vec = total_elems >> 1;
        const dim3 grid(static_cast<unsigned int>((total_vec + 31) / 32));
        const cudaError_t err = qwen::launch_with_pdl(
            conv_decode_vec2_kernel, grid, dim3(32), 0, stream,
            input, weights, conv_state, output, state_indices, channels, batch * channels);
        return qwen::check_cuda(err, gdn, "qwen_gdn_conv1d_decode");
    }
    const bool vec4 = ((channels & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(conv_state) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 7u) == 0u);
    if (vec4) {
        const int64_t total_vec = total_elems >> 2;
        const dim3 grid(static_cast<unsigned int>((total_vec + 63) / 64));
        const cudaError_t err = qwen::launch_with_pdl(
            conv_decode_vec4_kernel, grid, dim3(64), 0, stream,
            input, weights, conv_state, output, state_indices, channels, batch * channels);
        return qwen::check_cuda(err, gdn, "qwen_gdn_conv1d_decode");
    }
    const dim3 grid(static_cast<unsigned int>((static_cast<int64_t>(batch) * channels + 255) / 256));
    const cudaError_t err = qwen::launch_with_pdl(
        conv_decode_kernel, grid, dim3(256), 0, stream,
        input, weights, conv_state, output, state_indices, channels, batch * channels);
    return qwen::check_cuda(err, gdn, "qwen_gdn_conv1d_decode");
}

extern "C" int32_t qwen_gdn_conv1d_decode(
    const uint16_t* input, const uint16_t* weights, float* conv_state,
    uint16_t* output, int32_t batch, int32_t channels, cudaStream_t stream) {
    return qwen_gdn_conv1d_decode_indexed(
        input, weights, conv_state, output, batch, channels, nullptr, stream);
}

extern "C" int32_t qwen_gdn_conv1d_prefill_indexed(
    const uint16_t* input, const uint16_t* weights, float* conv_state,
    uint16_t* output, const int32_t* cu_seqlens, int32_t sequences,
    int32_t tokens, int32_t channels, const int32_t* state_indices,
    cudaStream_t stream) {
    if (!input || !weights || !conv_state || !output || !cu_seqlens)
        return qwen::set_error(gdn, "GDN prefill conv pointers must be non-null");
    if (sequences <= 0 || tokens <= 0 || channels <= 0)
        return qwen::set_error(gdn, "GDN prefill conv shape must be positive");
    const bool use_vec8_par = ((channels & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(conv_state) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);
    if (use_vec8_par) {
        const int32_t tok_blocks = (tokens + kConvParTokens - 1) / kConvParTokens;
        cudaError_t err = cudaSuccess;
        // D3: When the entire batch fits in a single token tile (e.g. MTP verify T=3..kConvParTokens),
        // fuse conv_state write-back directly into conv_prefill_vec8_opt_kernel<true>, eliminating
        // the separate conv_prefill_update_state_kernel launch and extra global read of x tail.
        // Note: guard tok_blocks == 1 && total_valid_bound (tokens <= kConvParTokens) and
        // ensure cu[0] >= 0 (if cu[0] > 0 we still cover [cu[0], cu[sequences]) because sequences <= tokens).
        if (gdn_prefill_opt_enabled()) {
            const int32_t ch_blocks_opt = (channels + 511) / 512;
            const dim3 par_grid(static_cast<unsigned int>(ch_blocks_opt), static_cast<unsigned int>(tok_blocks));
            if (tok_blocks == 1) {
                err = qwen::launch_with_pdl(
                    conv_prefill_vec8_opt_kernel<true>, par_grid, dim3(64), 0, stream,
                    input, weights, conv_state, output, cu_seqlens, state_indices, sequences, channels);
                return qwen::check_cuda(err, gdn, "qwen_gdn_conv1d_prefill_vec8_fused");
            }
            err = qwen::launch_with_pdl(
                conv_prefill_vec8_opt_kernel<false>, par_grid, dim3(64), 0, stream,
                input, weights, conv_state, output, cu_seqlens, state_indices, sequences, channels);
        } else {
            const int32_t ch_blocks = (channels + 255) / 256;
            const dim3 par_grid(static_cast<unsigned int>(ch_blocks), static_cast<unsigned int>(tok_blocks));
            err = qwen::launch_with_pdl(
                conv_prefill_vec8_parallel_kernel, par_grid, dim3(32), 0, stream,
                input, weights, conv_state, output, cu_seqlens, state_indices, sequences, channels);
        }
        if (err != cudaSuccess) {
            return qwen::check_cuda(err, gdn, "qwen_gdn_conv1d_prefill_vec8_parallel");
        }
        const int32_t st_ch_blocks = (channels + 255) / 256;
        const dim3 st_grid(static_cast<unsigned int>(st_ch_blocks), static_cast<unsigned int>(sequences));
        err = qwen::launch_with_pdl(
            conv_prefill_update_state_kernel, st_grid, dim3(32), 0, stream,
            input, conv_state, cu_seqlens, state_indices, sequences, channels);
        return qwen::check_cuda(err, gdn, "qwen_gdn_conv1d_prefill_update_state");
    }
    const int32_t ch_tiles = (channels + kConvTileChannels - 1) / kConvTileChannels;
    const dim3 grid(static_cast<unsigned int>(sequences), static_cast<unsigned int>(ch_tiles));
    const cudaError_t err = qwen::launch_with_pdl(
        conv_prefill_tiled_kernel, grid, dim3(256), 0, stream,
        input, weights, conv_state, output, cu_seqlens, state_indices, sequences, channels);
    return qwen::check_cuda(err, gdn, "qwen_gdn_conv1d_prefill");
}

extern "C" int32_t qwen_gdn_conv1d_prefill(
    const uint16_t* input, const uint16_t* weights, float* conv_state,
    uint16_t* output, const int32_t* cu_seqlens, int32_t sequences,
    int32_t tokens, int32_t channels, cudaStream_t stream) {
    return qwen_gdn_conv1d_prefill_indexed(
        input, weights, conv_state, output, cu_seqlens,
        sequences, tokens, channels, nullptr, stream);
}

template <bool StateIsBf16>
int32_t launch_gdn_recurrent_decode_impl(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    void* state_raw, uint16_t* output,
    int32_t batch, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream) {
    const uintptr_t align_mask = StateIsBf16 ? 1u : 3u;
    const int32_t bh_int = batch * v_heads;
    const bool use_split = (key_dim == 128) && (value_dim == 128) &&
        (bh_int < 96) &&
        ((reinterpret_cast<uintptr_t>(state_raw) & align_mask) == 0u);
    if (use_split) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
        // Partition scratch using fixed upper bound (batch * v_heads < 96) so CUDA graph capture
        // across descending batch sizes (b=2 before b=1) keeps done_cnt disjoint from o_tmp.
        constexpr size_t kMaxSplit4Bh = 96;
        auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
        const size_t o_bytes = align256(kMaxSplit4Bh * 128 * sizeof(float));
        const size_t ss_bytes = align256(kMaxSplit4Bh * 8 * sizeof(float));
        const size_t cnt_bytes = align256(kMaxSplit4Bh * sizeof(int32_t));
        void* ws = nullptr;
        if (acquire_gdn_decode_scratch(dev, o_bytes + ss_bytes + cnt_bytes, &ws, stream) == cudaSuccess) {
            auto* o_tmp = static_cast<float*>(ws);
            auto* ss_parts = reinterpret_cast<float*>(static_cast<uint8_t*>(ws) + o_bytes);
            auto* done_cnt = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ws) + o_bytes + ss_bytes);
            if (bh_int <= 32) {
                const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(v_heads), 8u);
                const cudaError_t err = qwen::launch_with_pdl(
                    gdn_recurrent_decode_split8_kernel<StateIsBf16>, grid, dim3(128), 0, stream,
                    q, k, v, z, a, b, a_log, dt_bias, norm_weight, state_raw, output,
                    state_indices, o_tmp, ss_parts, done_cnt, qk_heads, v_heads, epsilon);
                return qwen::check_cuda(err, gdn, "qwen_gdn_recurrent_decode_split8");
            }
            const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(v_heads), 4u);
            const cudaError_t err = qwen::launch_with_pdl(
                gdn_recurrent_decode_split4_kernel<StateIsBf16>, grid, dim3(128), 0, stream,
                q, k, v, z, a, b, a_log, dt_bias, norm_weight, state_raw, output,
                state_indices, o_tmp, ss_parts, done_cnt, qk_heads, v_heads, epsilon);
            return qwen::check_cuda(err, gdn, "qwen_gdn_recurrent_decode_split4");
        }
    }
    const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(v_heads));
    const uintptr_t fast_align_mask = StateIsBf16 ? 15u : 31u;
    if (key_dim == 128 && value_dim == 128 &&
        ((reinterpret_cast<uintptr_t>(state_raw) & fast_align_mask) == 0u)) {
        const cudaError_t err = qwen::launch_with_pdl(
            gdn_recurrent_decode_256_kernel<StateIsBf16>, grid, dim3(256), 0, stream,
            q, k, v, z, a, b, a_log, dt_bias, norm_weight, state_raw, output,
            state_indices, qk_heads, v_heads, epsilon);
        return qwen::check_cuda(err, gdn, "qwen_gdn_recurrent_decode_256");
    }
    const cudaError_t err = qwen::launch_with_pdl(
        gdn_recurrent_decode_kernel<StateIsBf16>, grid, dim3(128), 0, stream,
        q, k, v, z, a, b, a_log, dt_bias, norm_weight, state_raw, output,
        state_indices, qk_heads, v_heads, key_dim, value_dim, epsilon);
    return qwen::check_cuda(err, gdn, "qwen_gdn_recurrent_decode");
}

extern "C" int32_t qwen_gdn_recurrent_decode_indexed(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    float* state, uint16_t* output,
    int32_t batch, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream) {
    if (int rc = validate_step(q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output,
            batch, 1, qk_heads, v_heads, key_dim, value_dim, epsilon)) {
        return rc;
    }
    return launch_gdn_recurrent_decode_impl<false>(
        q, k, v, z, a, b, a_log, dt_bias, norm_weight, static_cast<void*>(state), output,
        batch, qk_heads, v_heads, key_dim, value_dim, epsilon, state_indices, stream);
}

extern "C" int32_t qwen_gdn_recurrent_decode_indexed_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    uint16_t* state, uint16_t* output,
    int32_t batch, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream) {
    if (int rc = validate_step(q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output,
            batch, 1, qk_heads, v_heads, key_dim, value_dim, epsilon)) {
        return rc;
    }
    return launch_gdn_recurrent_decode_impl<true>(
        q, k, v, z, a, b, a_log, dt_bias, norm_weight, static_cast<void*>(state), output,
        batch, qk_heads, v_heads, key_dim, value_dim, epsilon, state_indices, stream);
}

namespace {

__device__ __forceinline__ float gdn_block_max(float x, float* scratch) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warps = (static_cast<int>(blockDim.x) + 31) >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, off));
    }
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < warps) ? scratch[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        if (lane == 0) scratch[0] = m;
    }
    __syncthreads();
    return scratch[0];
}

__device__ __forceinline__ float gdn_fp8_e4m3_to_f32(uint8_t b) {
#if defined(QWEN_GDN_HAS_CUDA_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    const __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
#else
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t mag = static_cast<uint32_t>(b & 0x7Fu);
    if (mag == 0x7Fu) return 0.0f;
    const uint32_t norm_bits = (mag << 20) + 0x3C000000u;
    const float f_norm = __uint_as_float(norm_bits);
    const float f_abs = (mag < 8u) ? fmaf(f_norm, 2.0f, -0x1.0p-6f) : f_norm;
    return __uint_as_float(__float_as_uint(f_abs) | sign);
#endif
}

__device__ __forceinline__ uint8_t gdn_f32_to_fp8_e4m3(float v) {
#if defined(QWEN_GDN_HAS_CUDA_FP8)
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
    if (!isfinite(v)) return 0u;
    const uint8_t sign = signbit(v) ? 0x80u : 0u;
    const float a = fminf(fabsf(v), 448.0f);
    if (a == 0.0f) return sign;
    if (a < 0.015625f) {
        int m = max(0, min(7, __float2int_rn(a * 512.0f)));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    int exp_u = static_cast<int>(floorf(log2f(a)));
    int exp_b = max(1, min(15, exp_u + 7));
    const float step = ldexpf(1.0f, exp_b - 7);
    int mant = __float2int_rn((a / step - 1.0f) * 8.0f);
    if (mant >= 8) {
        if (exp_b == 15) {
            mant = 6;
        } else {
            ++exp_b;
            mant = 0;
        }
    }
    if (exp_b == 15 && mant >= 7) mant = 6;
    return static_cast<uint8_t>(sign | (exp_b << 3) | (mant & 7));
#endif
}

// Fast 1-pass coalesced 128x128 FP8 GDN recurrent decode kernel (ModelOpt A1):
// Grid: (batch, v_heads), Block: 256 threads (16 row-groups x 16 col-groups of 8 cols).
// Each thread holds 8 rows x 8 cols = 64 floats in registers -> single 128B-coalesced FP8 load,
// exact FP32 recurrence, per-[128, 64] tile dynamic scale (2 tiles), single 128B-coalesced FP8 store.
__global__ void __launch_bounds__(256) gdn_recurrent_decode_fp8_128x128_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ nw,
    uint8_t* __restrict__ state_fp8,
    float* __restrict__ state_scales,
    uint16_t* __restrict__ output,
    const int32_t* __restrict__ state_indices,
    int qk_heads,
    int v_heads,
    float eps
) {
    qwen::qwen_pdl_wait();
    const int seq = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = state_indices ? state_indices[seq] : seq;
    const int bh = slot * v_heads + head;
    const int qh = head / (v_heads / qk_heads);

    __shared__ float s_scratch[8];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[128];
    __shared__ float s_red[16][128];
    __shared__ float s_tile_max[2][16];
    __shared__ float s_tile_scale[2];
    __shared__ float s_tile_inv_scale[2];
    __shared__ float s_decay_beta[2];

    const int64_t qk_base = (static_cast<int64_t>(seq) * qk_heads + qh) * 128;
    const int64_t v_base = (static_cast<int64_t>(seq) * v_heads + head) * 128;
    const int64_t ab_idx = static_cast<int64_t>(seq) * v_heads + head;
    uint8_t* s_head = state_fp8 + static_cast<int64_t>(bh) * 128 * 128;
    float* sc_head = state_scales + static_cast<int64_t>(bh) * 2;

    float ssq = 0.0f;
    float ssk = 0.0f;
    if (tid < 128) {
        const float qv = qwen::bf16_to_f32(q[qk_base + tid]);
        const float kv = qwen::bf16_to_f32(k[qk_base + tid]);
        s_q[tid] = qv;
        s_k[tid] = kv;
        ssq = qv * qv;
        ssk = kv * kv;
    }
    ssq = qwen::block_sum(ssq, s_scratch);
    ssk = qwen::block_sum(ssk, s_scratch);

    if (tid == 0) {
        s_decay_beta[0] = expf(-expf(qwen::bf16_to_f32(a_log[head])) *
            qwen::softplus(qwen::bf16_to_f32(a[ab_idx]) + qwen::bf16_to_f32(dt_bias[head])));
        s_decay_beta[1] = qwen::sigmoid(qwen::bf16_to_f32(b[ab_idx]));
    }
    if (tid < 2) {
        const float sc_in = sc_head[tid];
        s_tile_scale[tid] = (sc_in > 0.0f) ? sc_in : 1.0f;
    }
    const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * qwen::f32_rsqrt_rn(128.0f);
    const float k_norm = qwen::f32_rsqrt_rn(ssk + 1e-6f);
    if (tid < 128) {
        s_q[tid] *= q_scale;
        s_k[tid] *= k_norm;
    }
    __syncthreads();

    const float decay = s_decay_beta[0];
    const float beta = s_decay_beta[1];
    const int cg = tid & 15;
    const int rg = tid >> 4;
    const int col0 = cg * 8;
    const int v_tile = cg >> 3;
    const float in_scale = s_tile_scale[v_tile];

    float s_reg[8][8];
    float acc[8] = {};
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = rg + it * 16;
        const uint2 raw = *reinterpret_cast<const uint2*>(s_head + static_cast<int64_t>(r) * 128 + col0);
        const float kd_val = s_k[r] * decay;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v0 = gdn_fp8_e4m3_to_f32(static_cast<uint8_t>((raw.x >> (j * 8)) & 0xFFu)) * in_scale;
            const float v1 = gdn_fp8_e4m3_to_f32(static_cast<uint8_t>((raw.y >> (j * 8)) & 0xFFu)) * in_scale;
            s_reg[it][j] = v0;
            s_reg[it][j + 4] = v1;
            acc[j] = qwen::f32_fma_rn(v0, kd_val, acc[j]);
            acc[j + 4] = qwen::f32_fma_rn(v1, kd_val, acc[j + 4]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_red[rg][col0 + j] = acc[j];
    __syncthreads();

    if (tid < 128) {
        float kv_mem = 0.0f;
        #pragma unroll
        for (int g = 0; g < 16; ++g) kv_mem += s_red[g][tid];
        const float v_val = qwen::bf16_to_f32(v[v_base + tid]);
        s_delta[tid] = (v_val - kv_mem) * beta;
    }
    __syncthreads();

    float d_loc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) d_loc[j] = s_delta[col0 + j];

    float o_acc[8] = {};
    float local_amax = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = rg + it * 16;
        const float kr = s_k[r];
        const float qr = s_q[r];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float nv = qwen::f32_fma_rn(kr, d_loc[j], s_reg[it][j] * decay);
            s_reg[it][j] = nv;
            o_acc[j] = qwen::f32_fma_rn(nv, qr, o_acc[j]);
            local_amax = fmaxf(local_amax, fabsf(nv));
        }
    }

    // Reduce amax across the 8 col-groups belonging to the same (rg, v_tile).
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, off));
    }
    if ((cg & 7) == 0) {
        s_tile_max[v_tile][rg] = local_amax;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_red[rg][col0 + j] = o_acc[j];
    __syncthreads();

    if (tid < 2) {
        float t_amax = 0.0f;
        #pragma unroll
        for (int g = 0; g < 16; ++g) t_amax = fmaxf(t_amax, s_tile_max[tid][g]);
        const float sc_out = (t_amax > 0.0f) ? fmaxf(t_amax / 448.0f, 1e-12f) : 1.0f;
        s_tile_scale[tid] = sc_out;
        s_tile_inv_scale[tid] = (t_amax > 0.0f) ? (1.0f / sc_out) : 0.0f;
        sc_head[tid] = sc_out;
    }
    __syncthreads();

    const float inv_out_scale = s_tile_inv_scale[v_tile];
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = rg + it * 16;
        uint32_t w0 = 0u, w1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            w0 |= static_cast<uint32_t>(gdn_f32_to_fp8_e4m3(s_reg[it][j] * inv_out_scale)) << (j * 8);
            w1 |= static_cast<uint32_t>(gdn_f32_to_fp8_e4m3(s_reg[it][j + 4] * inv_out_scale)) << (j * 8);
        }
        *reinterpret_cast<uint2*>(s_head + static_cast<int64_t>(r) * 128 + col0) = make_uint2(w0, w1);
    }

    float out_val = 0.0f;
    if (tid < 128) {
        #pragma unroll
        for (int g = 0; g < 16; ++g) out_val += s_red[g][tid];
    }
    const float output_ss = qwen::block_sum((tid < 128) ? (out_val * out_val) : 0.0f, s_scratch);
    if (tid < 128) {
        const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(output_ss, 128.0f) + eps);
        const uint16_t normed = qwen::f32_to_bf16(out_val * rstd);
        const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * qwen::bf16_to_f32(nw[tid]));
        const float val = qwen::bf16_to_f32(weighted) * qwen::sigmoid(qwen::bf16_to_f32(z[v_base + tid]));
        output[v_base + tid] = qwen::f32_to_bf16(val);
    }
    qwen::qwen_pdl_trigger();
}

// Generic FP8 GDN decode fallback for arbitrary key_dim/value_dim <= 256.
__global__ void __launch_bounds__(128) gdn_recurrent_decode_fp8_generic_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ nw,
    uint8_t* __restrict__ state_fp8,
    float* __restrict__ state_scales,
    uint16_t* __restrict__ output,
    const int32_t* __restrict__ state_indices,
    int qk_heads,
    int v_heads,
    int kd,
    int vd,
    float eps
) {
    qwen::qwen_pdl_wait();
    const int seq = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = state_indices ? state_indices[seq] : seq;
    const int bh = slot * v_heads + head;
    const int qh = head / (v_heads / qk_heads);
    const int num_v_tiles = (vd + 63) >> 6;

    __shared__ float s_scratch[8];
    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_delta[256];
    __shared__ float s_out[256];
    __shared__ float s_decay_beta[2];
    __shared__ float s_tile_amax[8];

    const int64_t qk_base = (static_cast<int64_t>(seq) * qk_heads + qh) * kd;
    const int64_t v_base = (static_cast<int64_t>(seq) * v_heads + head) * vd;
    const int64_t ab_idx = static_cast<int64_t>(seq) * v_heads + head;
    uint8_t* s_head = state_fp8 + static_cast<int64_t>(bh) * kd * vd;
    float* sc_head = state_scales + static_cast<int64_t>(bh) * num_v_tiles;

    float ssq = 0.0f, ssk = 0.0f;
    for (int j = tid; j < kd; j += 128) {
        const float qv = qwen::bf16_to_f32(q[qk_base + j]);
        const float kv = qwen::bf16_to_f32(k[qk_base + j]);
        s_q[j] = qv;
        s_k[j] = kv;
        ssq = qwen::f32_fma_rn(qv, qv, ssq);
        ssk = qwen::f32_fma_rn(kv, kv, ssk);
    }
    ssq = qwen::block_sum(ssq, s_scratch);
    ssk = qwen::block_sum(ssk, s_scratch);
    if (tid == 0) {
        s_decay_beta[0] = expf(-expf(qwen::bf16_to_f32(a_log[head])) *
            qwen::softplus(qwen::bf16_to_f32(a[ab_idx]) + qwen::bf16_to_f32(dt_bias[head])));
        s_decay_beta[1] = qwen::sigmoid(qwen::bf16_to_f32(b[ab_idx]));
    }
    const float q_scale = qwen::f32_rsqrt_rn(ssq + 1e-6f) * qwen::f32_rsqrt_rn(static_cast<float>(kd));
    const float k_norm = qwen::f32_rsqrt_rn(ssk + 1e-6f);
    for (int j = tid; j < kd; j += 128) {
        s_q[j] *= q_scale;
        s_k[j] *= k_norm;
    }
    __syncthreads();

    const float decay = s_decay_beta[0];
    const float beta = s_decay_beta[1];

    // Process one [kd, 64] tile at a time so each tile's dynamic amax is exact.
    for (int vt = 0; vt < num_v_tiles; ++vt) {
        const int c_start = vt * 64;
        const int c_end = min(vd, c_start + 64);
        const float in_sc_raw = sc_head[vt];
        const float in_sc = (in_sc_raw > 0.0f) ? in_sc_raw : 1.0f;

        // Pass 1: kv_mem & delta for columns in this tile.
        for (int col = c_start + tid; col < c_end; col += 128) {
            float kv_mem = 0.0f;
            for (int r = 0; r < kd; ++r) {
                const float sv = gdn_fp8_e4m3_to_f32(s_head[static_cast<int64_t>(r) * vd + col]) * in_sc;
                kv_mem = qwen::f32_fma_rn(sv * decay, s_k[r], kv_mem);
            }
            s_delta[col] = (qwen::bf16_to_f32(v[v_base + col]) - kv_mem) * beta;
        }
        __syncthreads();

        // Pass 2: compute updated amax + output across the [kd, c_end-c_start] tile.
        float loc_amax = 0.0f;
        for (int col = c_start + tid; col < c_end; col += 128) {
            const float d_col = s_delta[col];
            float o_acc = 0.0f;
            for (int r = 0; r < kd; ++r) {
                const float sv = gdn_fp8_e4m3_to_f32(s_head[static_cast<int64_t>(r) * vd + col]) * in_sc;
                const float nv = qwen::f32_fma_rn(s_k[r], d_col, sv * decay);
                o_acc = qwen::f32_fma_rn(nv, s_q[r], o_acc);
                loc_amax = fmaxf(loc_amax, fabsf(nv));
            }
            s_out[col] = o_acc;
        }
        const float tile_amax = gdn_block_max(loc_amax, s_tile_amax);
        const float sc_out = (tile_amax > 0.0f) ? fmaxf(tile_amax / 448.0f, 1e-12f) : 1.0f;
        const float inv_sc_out = (tile_amax > 0.0f) ? (1.0f / sc_out) : 0.0f;
        if (tid == 0) sc_head[vt] = sc_out;

        // Pass 3: quantize and store updated tile.
        for (int col = c_start + tid; col < c_end; col += 128) {
            const float d_col = s_delta[col];
            for (int r = 0; r < kd; ++r) {
                const float sv = gdn_fp8_e4m3_to_f32(s_head[static_cast<int64_t>(r) * vd + col]) * in_sc;
                const float nv = qwen::f32_fma_rn(s_k[r], d_col, sv * decay);
                s_head[static_cast<int64_t>(r) * vd + col] = gdn_f32_to_fp8_e4m3(nv * inv_sc_out);
            }
        }
        __syncthreads();
    }

    float oss = 0.0f;
    for (int col = tid; col < vd; col += 128) {
        const float ov = s_out[col];
        oss = qwen::f32_fma_rn(ov, ov, oss);
    }
    oss = qwen::block_sum(oss, s_scratch);
    const float rstd = qwen::f32_rsqrt_rn(qwen::f32_div_rn(oss, static_cast<float>(vd)) + eps);
    for (int col = tid; col < vd; col += 128) {
        const uint16_t normed = qwen::f32_to_bf16(s_out[col] * rstd);
        const uint16_t weighted = qwen::f32_to_bf16(qwen::bf16_to_f32(normed) * qwen::bf16_to_f32(nw[col]));
        const float val = qwen::bf16_to_f32(weighted) * qwen::sigmoid(qwen::bf16_to_f32(z[v_base + col]));
        output[v_base + col] = qwen::f32_to_bf16(val);
    }
    qwen::qwen_pdl_trigger();
}

// Dequantize indexed FP8 GDN state [slot, vh, K, V] + scales [slot, vh, num_v_tiles] -> contiguous FP32 [seq, vh, K, V].
__global__ void __launch_bounds__(256) gdn_state_fp8_to_f32_indexed_kernel(
    const uint8_t* __restrict__ state_fp8,
    const float* __restrict__ state_scales,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ state_f32,
    int32_t v_heads,
    int32_t kd,
    int32_t vd
) {
    qwen::qwen_pdl_wait();
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t vh = static_cast<int32_t>(blockIdx.y);
    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int32_t num_v_tiles = (vd + 63) >> 6;
    const int64_t kv_size = static_cast<int64_t>(kd) * vd;
    const uint8_t* src = state_fp8 + (static_cast<int64_t>(slot) * v_heads + vh) * kv_size;
    const float* sc = state_scales + (static_cast<int64_t>(slot) * v_heads + vh) * num_v_tiles;
    float* dst = state_f32 + (static_cast<int64_t>(seq) * v_heads + vh) * kv_size;

    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < kv_size; idx += 256) {
        const int32_t col = static_cast<int32_t>(idx % vd);
        const float s_raw = __ldg(sc + (col >> 6));
        const float s = (s_raw > 0.0f) ? s_raw : 1.0f;
        dst[idx] = gdn_fp8_e4m3_to_f32(src[idx]) * s;
    }
    qwen::qwen_pdl_trigger();
}

// Quantize contiguous FP32 GDN state [seq, vh, K, V] -> indexed FP8 [slot, vh, K, V] + per-[K, 64] tile scales.
__global__ void __launch_bounds__(256) gdn_state_f32_to_fp8_indexed_kernel(
    const float* __restrict__ state_f32,
    const int32_t* __restrict__ state_indices,
    uint8_t* __restrict__ state_fp8,
    float* __restrict__ state_scales,
    int32_t v_heads,
    int32_t kd,
    int32_t vd
) {
    qwen::qwen_pdl_wait();
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t vh = static_cast<int32_t>(blockIdx.y);
    const int32_t vt = static_cast<int32_t>(blockIdx.z);
    const int32_t slot = state_indices ? state_indices[seq] : seq;
    const int32_t num_v_tiles = (vd + 63) >> 6;
    const int32_t c_start = vt * 64;
    const int32_t c_end = min(vd, c_start + 64);
    const int32_t c_len = c_end - c_start;
    const int64_t kv_size = static_cast<int64_t>(kd) * vd;
    const float* src = state_f32 + (static_cast<int64_t>(seq) * v_heads + vh) * kv_size;
    uint8_t* dst = state_fp8 + (static_cast<int64_t>(slot) * v_heads + vh) * kv_size;
    float* sc_dst = state_scales + (static_cast<int64_t>(slot) * v_heads + vh) * num_v_tiles + vt;

    __shared__ float s_max[8];
    const int32_t tile_elems = kd * c_len;
    float local_amax = 0.0f;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < tile_elems; i += 256) {
        const int32_t r = i / c_len;
        const int32_t c = c_start + (i - r * c_len);
        local_amax = fmaxf(local_amax, fabsf(src[static_cast<int64_t>(r) * vd + c]));
    }
    const float amax = gdn_block_max(local_amax, s_max);
    const float scale = (amax > 0.0f) ? fmaxf(amax / 448.0f, 1e-12f) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (threadIdx.x == 0) *sc_dst = scale;

    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < tile_elems; i += 256) {
        const int32_t r = i / c_len;
        const int32_t c = c_start + (i - r * c_len);
        const int64_t off = static_cast<int64_t>(r) * vd + c;
        dst[off] = gdn_f32_to_fp8_e4m3(src[off] * inv_scale);
    }
    qwen::qwen_pdl_trigger();
}

cudaError_t acquire_gdn_fp8_prefill_state_ws(int dev, size_t needed, void** out_ptr) {
    static std::mutex mu;
    static std::array<CachedGdnDecodeScratch, 16> state_ws{};
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(mu);
    if (state_ws[dev].capacity < needed) {
        void* next_ptr = nullptr;
        cudaError_t err = cudaMalloc(&next_ptr, needed);
        if (err != cudaSuccess) return err;
        state_ws[dev].retire_current();
        state_ws[dev].ptr = next_ptr;
        state_ws[dev].capacity = needed;
    }
    *out_ptr = state_ws[dev].ptr;
    return cudaSuccess;
}

} // namespace

extern "C" int32_t qwen_gdn_recurrent_decode_indexed_fp8(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    uint8_t* state_fp8, float* state_scales, uint16_t* output,
    int32_t batch, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream) {
    if (!state_scales) {
        return qwen::set_error(gdn, "qwen_gdn_recurrent_decode_indexed_fp8 state_scales must be non-null");
    }
    if (int rc = validate_step(q, k, v, z, a, b, a_log, dt_bias, norm_weight, state_fp8, output,
            batch, 1, qk_heads, v_heads, key_dim, value_dim, epsilon)) {
        return rc;
    }
    if (key_dim > 256 || value_dim > 256) {
        return qwen::set_error(gdn, "qwen_gdn_recurrent_decode_indexed_fp8 requires key_dim, value_dim <= 256");
    }
    const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(v_heads));
    if (key_dim == 128 && value_dim == 128 &&
        ((reinterpret_cast<uintptr_t>(state_fp8) & 7u) == 0u)) {
        const cudaError_t err = qwen::launch_with_pdl(
            gdn_recurrent_decode_fp8_128x128_kernel, grid, dim3(256), 0, stream,
            q, k, v, z, a, b, a_log, dt_bias, norm_weight,
            state_fp8, state_scales, output, state_indices,
            qk_heads, v_heads, epsilon);
        return qwen::check_cuda(err, gdn, "qwen_gdn_recurrent_decode_indexed_fp8(128x128)");
    }
    const cudaError_t err = qwen::launch_with_pdl(
        gdn_recurrent_decode_fp8_generic_kernel, grid, dim3(128), 0, stream,
        q, k, v, z, a, b, a_log, dt_bias, norm_weight,
        state_fp8, state_scales, output, state_indices,
        qk_heads, v_heads, key_dim, value_dim, epsilon);
    return qwen::check_cuda(err, gdn, "qwen_gdn_recurrent_decode_indexed_fp8(generic)");
}

extern "C" int32_t qwen_gdn_recurrent_decode(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    float* state, uint16_t* output,
    int32_t batch, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon, cudaStream_t stream) {
    return qwen_gdn_recurrent_decode_indexed(
        q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output,
        batch, qk_heads, v_heads, key_dim, value_dim, epsilon, nullptr, stream);
}

extern "C" int32_t qwen_gdn_recurrent_step(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    float* state, uint16_t* output, float* intermediate_states,
    int32_t batch, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon, cudaStream_t stream) {
    if (int rc = validate_step(q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output,
            batch, tokens, qk_heads, v_heads, key_dim, value_dim, epsilon)) {
        return rc;
    }
    if (tokens == 1 && intermediate_states == nullptr) {
        return qwen_gdn_recurrent_decode(
            q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output,
            batch, qk_heads, v_heads, key_dim, value_dim, epsilon, stream);
    }
    const cudaError_t err = qwen::launch_with_pdl(
        recurrent_step_kernel<uint16_t, uint16_t>,
        dim3(static_cast<unsigned int>(batch * v_heads)), dim3(256), 0, stream,
        q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output, intermediate_states,
        batch, tokens, qk_heads, v_heads, key_dim, value_dim, epsilon);
    return qwen::check_cuda(err, gdn, "qwen_gdn_recurrent_step");
}

extern "C" int32_t qwen_gdn_recurrent_step_with_checkpoints(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    float* state, uint16_t* output, float* intermediate_states,
    int32_t save_intermediate_states,
    int32_t batch, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon, cudaStream_t stream) {
    if (save_intermediate_states != 0 && !intermediate_states) {
        return qwen::set_error(gdn, "intermediate_states must be non-null when save_intermediate_states != 0");
    }
    return qwen_gdn_recurrent_step(
        q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output,
        save_intermediate_states != 0 ? intermediate_states : nullptr,
        batch, tokens, qk_heads, v_heads, key_dim, value_dim, epsilon, stream);
}

extern "C" int32_t qwen_gdn_recurrent_step_f32(
    const float* q, const float* k, const float* v, const float* z,
    const float* a, const float* b, const float* a_log, const float* dt_bias,
    const float* norm_weight, float* state, float* output,
    float* intermediate_states, int32_t batch, int32_t tokens,
    int32_t qk_heads, int32_t v_heads, int32_t key_dim, int32_t value_dim,
    float epsilon, cudaStream_t stream) {
    if (int rc = validate_step(q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output,
            batch, tokens, qk_heads, v_heads, key_dim, value_dim, epsilon)) {
        return rc;
    }
    const cudaError_t err = qwen::launch_with_pdl(
        recurrent_step_kernel<float, float>,
        dim3(static_cast<unsigned int>(batch * v_heads)), dim3(256), 0, stream,
        q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output, intermediate_states,
        batch, tokens, qk_heads, v_heads, key_dim, value_dim, epsilon);
    return qwen::check_cuda(err, gdn, "qwen_gdn_recurrent_step_f32");
}

template <bool StateIsBf16>
int32_t gdn_chunkwise_prefill_indexed_impl(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    const int32_t* cu_seqlens,
    void* state, uint16_t* output,
    int32_t sequences, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream) {
    if (!cu_seqlens) {
        return qwen::set_error(gdn, "cu_seqlens must be non-null");
    }
    if (int rc = validate_step(q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output,
            sequences, tokens, qk_heads, v_heads, key_dim, value_dim, epsilon)) {
        return rc;
    }

    const int64_t max_chunks = (sequences == 1)
        ? ((static_cast<int64_t>(tokens) + kGdnChunkSize - 1) / kGdnChunkSize)
        : (static_cast<int64_t>(tokens / kGdnChunkSize) + sequences);
    auto align256 = [](int64_t bytes) -> int64_t { return (bytes + 255) & ~int64_t(255); };

    const int64_t sz_descs = align256(max_chunks * static_cast<int64_t>(sizeof(GdnChunkDesc)));
    const int64_t sz_seq_off = align256((static_cast<int64_t>(sequences) + 1) * sizeof(int32_t));
    const int64_t sz_tot = align256(sizeof(int32_t));
    const int64_t fixed_ws = sz_descs + sz_seq_off + sz_tot;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const bool use_split_stage3 = (key_dim == 128) && (value_dim == 128);
    int cc_major = 0;
    if (use_split_stage3) {
        if (dev >= 0 && dev < 16) {
            static std::array<std::atomic<int>, 16> cached_cc_major{};
            int cached = cached_cc_major[dev].load(std::memory_order_relaxed);
            if (cached == 0) {
                int queried = 0;
                if (cudaDeviceGetAttribute(&queried, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && queried > 0) {
                    cached_cc_major[dev].store(queried, std::memory_order_relaxed);
                    cached = queried;
                }
            }
            cc_major = cached;
        } else {
            (void)cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
        }
    }
    const bool use_tc_bf16_ws = use_split_stage3 && (cc_major >= 8);
    const int64_t ws_elem_bytes = use_tc_bf16_ws ? int64_t(sizeof(uint16_t)) : int64_t(sizeof(float));

    const int64_t per_chunk_bytes =
        align256(static_cast<int64_t>(v_heads) * kGdnChunkSize * sizeof(float)) * 2 +
        align256(static_cast<int64_t>(qk_heads) * kGdnChunkSize * key_dim * ws_elem_bytes) * 2 +
        align256(static_cast<int64_t>(v_heads) * kGdnChunkSize * key_dim * ws_elem_bytes) +
        align256(static_cast<int64_t>(v_heads) * kGdnChunkSize * value_dim * ws_elem_bytes) * 2;

    // Use cached workspace up to 544 MiB (covers T=16384 = 256 chunks in 1 window with BF16 ws)
    // when free VRAM permits, falling back to <=128 MiB windowed staging + OOM halving on tight VRAM.
    // Cache the target workspace tier per device so we do not invoke synchronous
    // cudaMemGetInfo() 30x per prefill forward pass (once per GDN layer).
    int64_t target_ws = 128LL * 1024 * 1024;
    if (dev >= 0 && dev < 16) {
        static std::array<std::atomic<int64_t>, 16> cached_target_ws{};
        int64_t cached = cached_target_ws[dev].load(std::memory_order_relaxed);
        if (cached == 0) {
            size_t free_vram = 0, total_vram = 0;
            if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
                cached = (free_vram > (2ULL << 30))
                    ? (544LL * 1024 * 1024)
                    : (128LL * 1024 * 1024);
                cached_target_ws[dev].store(cached, std::memory_order_relaxed);
            } else {
                cached = 128LL * 1024 * 1024;
            }
        }
        target_ws = cached;
    } else {
        size_t free_vram = 0, total_vram = 0;
        (void)cudaMemGetInfo(&free_vram, &total_vram);
        target_ws = (free_vram > (2ULL << 30))
            ? (544LL * 1024 * 1024)
            : (128LL * 1024 * 1024);
    }
    int64_t win_chunks = std::max<int64_t>(1, std::min<int64_t>(max_chunks, (target_ws - fixed_ws) / std::max<int64_t>(1, per_chunk_bytes)));

    auto compute_win_ws = [&](int64_t wc) -> int64_t {
        int64_t total = fixed_ws;
        total += align256(wc * v_heads * kGdnChunkSize * sizeof(float)) * 2;
        total += align256(wc * kGdnChunkSize * qk_heads * key_dim * ws_elem_bytes) * 2;
        total += align256(wc * v_heads * kGdnChunkSize * key_dim * ws_elem_bytes);
        total += align256(wc * v_heads * kGdnChunkSize * value_dim * ws_elem_bytes) * 2;
        return total;
    };

    void* ws = nullptr;
    bool used_cached_ws = false;
    bool used_async = false;
    while (true) {
        const size_t req = static_cast<size_t>(compute_win_ws(win_chunks));
        if (req <= 560ULL * 1024 * 1024 && acquire_gdn_prefill_ws(dev, req, &ws) == cudaSuccess) {
            used_cached_ws = true;
            break;
        }
        (void)cudaGetLastError();
        cudaError_t aerr = alloc_stream_ws(&ws, req, stream, &used_async);
        if (aerr == cudaSuccess) break;
        if (aerr == cudaErrorMemoryAllocation && win_chunks > 1) {
            (void)cudaGetLastError();
            win_chunks = std::max<int64_t>(1, win_chunks >> 1);
            continue;
        }
        return qwen::check_cuda(aerr, gdn, "alloc GDN chunkwise workspace");
    }
    auto release_ws = [&]() {
        if (!used_cached_ws) {
            free_stream_ws(ws, stream, used_async);
        }
    };

    auto* base = static_cast<uint8_t*>(ws);
    int64_t off = 0;
    auto* chunk_descs = reinterpret_cast<GdnChunkDesc*>(base + off); off += sz_descs;
    auto* seq_chunk_offsets = reinterpret_cast<int32_t*>(base + off); off += sz_seq_off;
    auto* total_chunks_dev = reinterpret_cast<int32_t*>(base + off); off += sz_tot;

    const int64_t sz_g = align256(win_chunks * v_heads * kGdnChunkSize * sizeof(float));
    const int64_t sz_qk = align256(win_chunks * kGdnChunkSize * qk_heads * key_dim * ws_elem_bytes);
    const int64_t sz_w = align256(win_chunks * v_heads * kGdnChunkSize * key_dim * ws_elem_bytes);
    const int64_t sz_uo = align256(win_chunks * v_heads * kGdnChunkSize * value_dim * ws_elem_bytes);

    auto* g_cum = reinterpret_cast<float*>(base + off); off += sz_g;
    auto* beta_buf = reinterpret_cast<float*>(base + off); off += sz_g;
    void* q_norm_raw = base + off; off += sz_qk;
    void* k_norm_raw = base + off; off += sz_qk;
    void* w_buf_raw = base + off; off += sz_w;
    void* u_buf_raw = base + off; off += sz_uo;
    void* o_inter_raw = base + off;

    cudaError_t err = qwen::launch_with_pdl(
        gdn_build_chunk_map_kernel, dim3(1), dim3(1), 0, stream,
        cu_seqlens, sequences, static_cast<int32_t>(max_chunks),
        chunk_descs, seq_chunk_offsets, total_chunks_dev);
    if (err != cudaSuccess) {
        release_ws();
        return qwen::check_cuda(err, gdn, "gdn_build_chunk_map_kernel");
    }

    const bool use_smem_state = !use_split_stage3 && ((key_dim * value_dim) <= 16384);
    const size_t state_smem_bytes = use_smem_state
        ? static_cast<size_t>(key_dim) * value_dim * sizeof(float)
        : 0;
    if (state_smem_bytes > 49152) {
        err = sm120_attn::ensure_smem_attribute(
            reinterpret_cast<const void*>(gdn_fla_stage3_state_kernel<StateIsBf16>), state_smem_bytes);
        if (err != cudaSuccess) {
            release_ws();
            return qwen::check_cuda(err, gdn, "gdn_fla_stage3_state_kernel smem attribute");
        }
    }

    for (int64_t win_base = 0; win_base < max_chunks; win_base += win_chunks) {
        const int32_t cur_win = static_cast<int32_t>(std::min<int64_t>(win_chunks, max_chunks - win_base));
        const int32_t w_base = static_cast<int32_t>(win_base);
        const int32_t w_end = w_base + cur_win;
        const dim3 chunk_grid(static_cast<unsigned int>(cur_win), static_cast<unsigned int>(v_heads));

        if (use_tc_bf16_ws) {
            auto* q_norm_bf16 = static_cast<uint16_t*>(q_norm_raw);
            auto* k_norm_bf16 = static_cast<uint16_t*>(k_norm_raw);
            auto* w_buf_bf16 = static_cast<uint16_t*>(w_buf_raw);
            auto* u_buf_bf16 = static_cast<uint16_t*>(u_buf_raw);
            auto* o_inter_bf16 = static_cast<uint16_t*>(o_inter_raw);

            if (gdn_prefill_opt_enabled()) {
                ensure_gdn_max_smem_carveout(
                    reinterpret_cast<const void*>(gdn_fla_stage12_fused_tc_kernel), dev, 0);
                err = qwen::launch_with_pdl(
                    gdn_fla_stage12_fused_tc_kernel, chunk_grid, dim3(128), 0, stream,
                    q, k, v, a, b, a_log, dt_bias, chunk_descs, total_chunks_dev,
                    q_norm_bf16, k_norm_bf16, g_cum, w_buf_bf16, u_buf_bf16,
                    w_base, qk_heads, v_heads);
                if (err != cudaSuccess) {
                    release_ws();
                    return qwen::check_cuda(err, gdn, "gdn_fla_stage12_fused_tc_kernel");
                }

                const int split_override = gdn_stage3_split_override();
                const bool use_split8 = (split_override == 8) ||
                    (split_override == 0 && (static_cast<int64_t>(sequences) * v_heads <= 48));
                if (use_split8) {
                    constexpr size_t kDynU8 = 64u * 16u * sizeof(uint16_t);
                    ensure_gdn_max_smem_carveout(
                        reinterpret_cast<const void*>(gdn_fla_stage3_state_tc_opt_kernel<StateIsBf16, 8>),
                        dev, StateIsBf16 ? 2 : 1, static_cast<int>(kDynU8));
                    const dim3 state_grid(8u, static_cast<unsigned int>(v_heads), static_cast<unsigned int>(sequences));
                    err = qwen::launch_with_pdl(
                        gdn_fla_stage3_state_tc_opt_kernel<StateIsBf16, 8>, state_grid, dim3(128), kDynU8, stream,
                        q_norm_bf16, k_norm_bf16, g_cum, w_buf_bf16, u_buf_bf16, o_inter_bf16,
                        chunk_descs, seq_chunk_offsets, state, state_indices,
                        w_base, w_end, sequences, qk_heads, v_heads);
                } else {
                    constexpr size_t kDynU4 = 64u * 32u * sizeof(uint16_t);
                    ensure_gdn_max_smem_carveout(
                        reinterpret_cast<const void*>(gdn_fla_stage3_state_tc_opt_kernel<StateIsBf16, 4>),
                        dev, StateIsBf16 ? 4 : 3, static_cast<int>(kDynU4));
                    const dim3 state_grid(4u, static_cast<unsigned int>(v_heads), static_cast<unsigned int>(sequences));
                    err = qwen::launch_with_pdl(
                        gdn_fla_stage3_state_tc_opt_kernel<StateIsBf16, 4>, state_grid, dim3(256), kDynU4, stream,
                        q_norm_bf16, k_norm_bf16, g_cum, w_buf_bf16, u_buf_bf16, o_inter_bf16,
                        chunk_descs, seq_chunk_offsets, state, state_indices,
                        w_base, w_end, sequences, qk_heads, v_heads);
                }
                if (err != cudaSuccess) {
                    release_ws();
                    return qwen::check_cuda(err, gdn, "gdn_fla_stage3_state_tc_opt_kernel");
                }

                ensure_gdn_max_smem_carveout(
                    reinterpret_cast<const void*>(gdn_fla_stage4_output_tc_opt_kernel), dev, 5);
                err = qwen::launch_with_pdl(
                    gdn_fla_stage4_output_tc_opt_kernel, chunk_grid, dim3(128), 0, stream,
                    q_norm_bf16, k_norm_bf16, z, norm_weight, g_cum, u_buf_bf16, o_inter_bf16,
                    chunk_descs, total_chunks_dev, output, w_base, qk_heads, v_heads, epsilon);
                if (err != cudaSuccess) {
                    release_ws();
                    return qwen::check_cuda(err, gdn, "gdn_fla_stage4_output_tc_opt_kernel");
                }
            } else {
                err = qwen::launch_with_pdl(
                    gdn_fla_stage1_cumsum_l2norm_kernel<true>, chunk_grid, dim3(128), 0, stream,
                    q, k, a, b, a_log, dt_bias, chunk_descs, total_chunks_dev,
                    q_norm_bf16, k_norm_bf16, g_cum, beta_buf, w_base, qk_heads, v_heads, key_dim);
                if (err != cudaSuccess) {
                    release_ws();
                    return qwen::check_cuda(err, gdn, "gdn_fla_stage1_cumsum_l2norm_kernel");
                }

                err = qwen::launch_with_pdl(
                    gdn_fla_stage2_wy_solve_tc_kernel, chunk_grid, dim3(128), 0, stream,
                    k_norm_bf16, v, g_cum, beta_buf, chunk_descs, total_chunks_dev,
                    w_buf_bf16, u_buf_bf16, w_base, qk_heads, v_heads);
                if (err != cudaSuccess) {
                    release_ws();
                    return qwen::check_cuda(err, gdn, "gdn_fla_stage2_wy_solve_tc_kernel");
                }

                const dim3 state_grid(4u, static_cast<unsigned int>(v_heads), static_cast<unsigned int>(sequences));
                err = qwen::launch_with_pdl(
                    gdn_fla_stage3_state_tc_kernel<StateIsBf16>, state_grid, dim3(256), 0, stream,
                    q_norm_bf16, k_norm_bf16, g_cum, w_buf_bf16, u_buf_bf16, o_inter_bf16,
                    chunk_descs, seq_chunk_offsets, state, state_indices,
                    w_base, w_end, sequences, qk_heads, v_heads);
                if (err != cudaSuccess) {
                    release_ws();
                    return qwen::check_cuda(err, gdn, "gdn_fla_stage3_state_tc_kernel");
                }

                err = qwen::launch_with_pdl(
                    gdn_fla_stage4_output_tc_kernel, chunk_grid, dim3(128), 0, stream,
                    q_norm_bf16, k_norm_bf16, z, norm_weight, g_cum, u_buf_bf16, o_inter_bf16,
                    chunk_descs, total_chunks_dev, output, w_base, qk_heads, v_heads, epsilon);
                if (err != cudaSuccess) {
                    release_ws();
                    return qwen::check_cuda(err, gdn, "gdn_fla_stage4_output_tc_kernel");
                }
            }
        } else {
            auto* q_norm = static_cast<float*>(q_norm_raw);
            auto* k_norm = static_cast<float*>(k_norm_raw);
            auto* w_buf = static_cast<float*>(w_buf_raw);
            auto* u_buf = static_cast<float*>(u_buf_raw);
            auto* o_inter = static_cast<float*>(o_inter_raw);

            err = qwen::launch_with_pdl(
                gdn_fla_stage1_cumsum_l2norm_kernel<false>, chunk_grid, dim3(128), 0, stream,
                q, k, a, b, a_log, dt_bias, chunk_descs, total_chunks_dev,
                q_norm, k_norm, g_cum, beta_buf, w_base, qk_heads, v_heads, key_dim);
            if (err != cudaSuccess) {
                release_ws();
                return qwen::check_cuda(err, gdn, "gdn_fla_stage1_cumsum_l2norm_kernel");
            }

            err = qwen::launch_with_pdl(
                gdn_fla_stage2_wy_solve_kernel, chunk_grid, dim3(128), 0, stream,
                k_norm, v, g_cum, beta_buf, chunk_descs, total_chunks_dev,
                w_buf, u_buf, w_base, qk_heads, v_heads, key_dim, value_dim);
            if (err != cudaSuccess) {
                release_ws();
                return qwen::check_cuda(err, gdn, "gdn_fla_stage2_wy_solve_kernel");
            }

            if (use_split_stage3) {
                const dim3 state_grid(static_cast<unsigned int>(sequences), static_cast<unsigned int>(v_heads), 8u);
                err = qwen::launch_with_pdl(
                    gdn_fla_stage3_state_split8_kernel<StateIsBf16>, state_grid, dim3(128), 0, stream,
                    q_norm, k_norm, g_cum, w_buf, u_buf, o_inter, chunk_descs, seq_chunk_offsets,
                    state, state_indices, w_base, w_end, sequences, qk_heads, v_heads);
            } else {
                const dim3 state_grid(static_cast<unsigned int>(sequences), static_cast<unsigned int>(v_heads));
                err = qwen::launch_with_pdl(
                    gdn_fla_stage3_state_kernel<StateIsBf16>, state_grid, dim3(128), state_smem_bytes, stream,
                    q_norm, k_norm, g_cum, w_buf, u_buf, o_inter, chunk_descs, seq_chunk_offsets,
                    state, state_indices, w_base, w_end, sequences, qk_heads, v_heads, key_dim, value_dim, use_smem_state);
            }
            if (err != cudaSuccess) {
                release_ws();
                return qwen::check_cuda(err, gdn, "gdn_fla_stage3_state_kernel");
            }

            err = qwen::launch_with_pdl(
                gdn_fla_stage4_output_kernel, chunk_grid, dim3(128), 0, stream,
                q_norm, k_norm, z, norm_weight, g_cum, u_buf, o_inter, chunk_descs, total_chunks_dev,
                output, w_base, qk_heads, v_heads, key_dim, value_dim, epsilon);
            if (err != cudaSuccess) {
                release_ws();
                return qwen::check_cuda(err, gdn, "gdn_fla_stage4_output_kernel");
            }
        }
    }

    release_ws();
    return qwen::check_cuda(err, gdn, "qwen_gdn_chunkwise_prefill");
}

extern "C" int32_t qwen_gdn_chunkwise_prefill_indexed(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    const int32_t* cu_seqlens,
    float* state, uint16_t* output,
    int32_t sequences, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream) {
    return gdn_chunkwise_prefill_indexed_impl<false>(
        q, k, v, z, a, b, a_log, dt_bias, norm_weight, cu_seqlens,
        static_cast<void*>(state), output, sequences, tokens,
        qk_heads, v_heads, key_dim, value_dim, epsilon, state_indices, stream);
}

extern "C" int32_t qwen_gdn_chunkwise_prefill_indexed_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    const int32_t* cu_seqlens,
    uint16_t* state, uint16_t* output,
    int32_t sequences, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream) {
    return gdn_chunkwise_prefill_indexed_impl<true>(
        q, k, v, z, a, b, a_log, dt_bias, norm_weight, cu_seqlens,
        static_cast<void*>(state), output, sequences, tokens,
        qk_heads, v_heads, key_dim, value_dim, epsilon, state_indices, stream);
}

extern "C" int32_t qwen_gdn_chunkwise_prefill_indexed_fp8(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    const int32_t* cu_seqlens,
    uint8_t* state_fp8, float* state_scales, uint16_t* output,
    int32_t sequences, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon,
    const int32_t* state_indices, cudaStream_t stream) {
    if (!state_fp8 || !state_scales) {
        return qwen::set_error(gdn, "qwen_gdn_chunkwise_prefill_indexed_fp8 state pointers must be non-null");
    }
    if (sequences <= 0 || tokens <= 0 || qk_heads <= 0 || v_heads <= 0 ||
        key_dim <= 0 || value_dim <= 0) {
        return qwen::set_error(gdn, "qwen_gdn_chunkwise_prefill_indexed_fp8 invalid dimensions");
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const size_t state_f32_bytes = static_cast<size_t>(sequences) * static_cast<size_t>(v_heads) *
        static_cast<size_t>(key_dim) * static_cast<size_t>(value_dim) * sizeof(float);
    void* tmp_state_raw = nullptr;
    if (int rc = qwen::check_cuda(
            acquire_gdn_fp8_prefill_state_ws(dev, state_f32_bytes, &tmp_state_raw),
            gdn, "acquire_gdn_fp8_prefill_state_ws")) {
        return rc;
    }
    auto* tmp_state = static_cast<float*>(tmp_state_raw);

    const dim3 deq_grid(static_cast<unsigned int>(sequences), static_cast<unsigned int>(v_heads));
    cudaError_t err = qwen::launch_with_pdl(
        gdn_state_fp8_to_f32_indexed_kernel, deq_grid, dim3(256), 0, stream,
        state_fp8, state_scales, state_indices, tmp_state, v_heads, key_dim, value_dim);
    if (int rc = qwen::check_cuda(err, gdn, "gdn_state_fp8_to_f32_indexed_kernel")) {
        return rc;
    }

    if (int rc = gdn_chunkwise_prefill_indexed_impl<false>(
            q, k, v, z, a, b, a_log, dt_bias, norm_weight, cu_seqlens,
            tmp_state_raw, output, sequences, tokens,
            qk_heads, v_heads, key_dim, value_dim, epsilon, nullptr, stream)) {
        return rc;
    }

    const int32_t num_v_tiles = (value_dim + 63) >> 6;
    const dim3 q_grid(
        static_cast<unsigned int>(sequences),
        static_cast<unsigned int>(v_heads),
        static_cast<unsigned int>(num_v_tiles));
    err = qwen::launch_with_pdl(
        gdn_state_f32_to_fp8_indexed_kernel, q_grid, dim3(256), 0, stream,
        tmp_state, state_indices, state_fp8, state_scales, v_heads, key_dim, value_dim);
    return qwen::check_cuda(err, gdn, "gdn_state_f32_to_fp8_indexed_kernel");
}

extern "C" int32_t qwen_gdn_chunkwise_prefill(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* z, const uint16_t* a, const uint16_t* b,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm_weight,
    const int32_t* cu_seqlens,
    float* state, uint16_t* output,
    int32_t sequences, int32_t tokens, int32_t qk_heads, int32_t v_heads,
    int32_t key_dim, int32_t value_dim, float epsilon, cudaStream_t stream) {
    return qwen_gdn_chunkwise_prefill_indexed(
        q, k, v, z, a, b, a_log, dt_bias, norm_weight, cu_seqlens, state, output,
        sequences, tokens, qk_heads, v_heads, key_dim, value_dim, epsilon,
        nullptr, stream);
}

extern "C" int32_t qwen_gdn_self_test(float* self_test_trace, cudaStream_t stream) {
    if (!self_test_trace) return qwen::set_error(gdn, "self_test_trace must be non-null");
    if (int rc = qwen::check_cuda(cudaMemsetAsync(self_test_trace, 0, 4 * sizeof(float), stream), gdn, "zero GDN trace")) return rc;
    try {
        using qwen_test::Buffer;
        constexpr int kd = 4, vd = 4;
        std::vector<float> q(kd), k(kd), v(vd), z(vd), a(1, .2f), b(1, -.3f), al(1, .1f), dt(1, .01f), w(vd, .75f);
        for (int i = 0; i < kd; ++i) { q[i] = (i - 1.5f) * .3f; k[i] = (i - 2) * .25f; }
        for (int i = 0; i < vd; ++i) { v[i] = (i - 2.5f) * .12f; z[i] = (i - 1) * .5f; }
        std::vector<float> state(kd * vd);
        for (size_t i = 0; i < state.size(); ++i) state[i] = (i + 1) * .005f;
        const std::vector<float> initial = state;
        Buffer<float> qd(kd), kd_(kd), vd_(vd), zd(vd), ad(1), bd(1), ald(1), dtd(1), wd(vd), sd(state.size()), yd(vd), tr(4);
#define UPLOAD(dst, source) if (int rc = qwen::check_cuda(qwen_test::fill(dst, source), gdn, "self test upload")) return rc
        UPLOAD(qd, q); UPLOAD(kd_, k); UPLOAD(vd_, v); UPLOAD(zd, z); UPLOAD(ad, a); UPLOAD(bd, b);
        UPLOAD(ald, al); UPLOAD(dtd, dt); UPLOAD(wd, w); UPLOAD(sd, state);
#undef UPLOAD
        if (int rc = qwen::check_cuda(cudaMemset(tr.ptr, 0, 4 * sizeof(float)), gdn, "zero inside self test")) return rc;
        if (int rc = qwen_gdn_recurrent_step_f32(qd.ptr, kd_.ptr, vd_.ptr, zd.ptr, ad.ptr, bd.ptr, ald.ptr, dtd.ptr, wd.ptr, sd.ptr, yd.ptr, nullptr, 1, 1, 1, 1, kd, vd, 1e-6f, stream)) return rc;
        if (int rc = qwen::check_cuda(cudaStreamSynchronize(stream), gdn, "synchronize GDN self test")) return rc;
        std::vector<float> actual_state, actual;
        if (int rc = qwen::check_cuda(qwen_test::get(sd, actual_state), gdn, "download GDN state")) return rc;
        if (int rc = qwen::check_cuda(qwen_test::get(yd, actual), gdn, "download GDN output")) return rc;
        std::vector<float> errors(4);
        if (int rc = qwen::check_cuda(qwen_test::get(tr, errors), gdn, "download GDN comparison")) return rc;
        float ssq = 0, ssk = 0;
        for (int j = 0; j < kd; ++j) { ssq += q[j] * q[j]; ssk += k[j] * k[j]; }
        const float qn = 1 / std::sqrt(ssq + 1e-6f), kn = 1 / std::sqrt(ssk + 1e-6f);
        const float decay = std::exp(-std::exp(.1f) * std::log1p(std::exp(.2f + .01f)));
        const float beta = 1 / (1 + std::exp(.3f));
        std::vector<float> expected_state = initial, o(vd);
        for (int c = 0; c < vd; ++c) {
            float mem = 0; for (int j = 0; j < kd; ++j) mem += expected_state[j * vd + c] * decay * k[j] * kn;
            for (int j = 0; j < kd; ++j) expected_state[j * vd + c] = expected_state[j * vd + c] * decay + k[j] * kn * (v[c] - mem) * beta;
        }
        float sum = 0;
        for (int c = 0; c < vd; ++c) { for (int j = 0; j < kd; ++j) o[c] += expected_state[j * vd + c] * q[j] * qn / std::sqrt((float)kd); sum += o[c] * o[c]; }
        for (size_t i = 0; i < state.size(); ++i) qwen_test::max_diff(errors.data(), 1, actual_state[i], expected_state[i]);
        for (int c = 0; c < vd; ++c) { const float n = qwen_test::from_bf16(qwen_test::bf16(o[c] / std::sqrt(sum / vd + 1e-6f))); const float weighted = qwen_test::from_bf16(qwen_test::bf16(n * w[c])); const float expected = weighted / (1 + std::exp(-z[c])); qwen_test::max_diff(errors.data(), 2, actual[c], expected); }
        if (int rc = qwen::check_cuda(cudaMemcpyAsync(self_test_trace, errors.data(), 4 * sizeof(float), cudaMemcpyHostToDevice, stream), gdn, "copy GDN self test results")) return rc;
        return qwen::check_cuda(cudaStreamSynchronize(stream), gdn, "GDN self test output synchronize");
    } catch (const std::exception& e) { return qwen::set_error(gdn, e.what(), QWEN_CUDA_INTERNAL); }
}

namespace {

constexpr int32_t kBatchCopyMaxChunk = 128;

struct BatchCopyDesc128 {
    uint64_t dst[kBatchCopyMaxChunk];
    uint64_t src[kBatchCopyMaxChunk];
    uint32_t len[kBatchCopyMaxChunk];
    int32_t count;
};

__global__ void __launch_bounds__(256) batch_copy_d2d_kernel(BatchCopyDesc128 desc) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (int32_t r = 0; r < desc.count; ++r) {
        const uint32_t nbytes = desc.len[r];
        if (nbytes == 0u) continue;
        const uint64_t d_addr = desc.dst[r];
        const uint64_t s_addr = desc.src[r];
        if (((d_addr | s_addr) & 15ull) == 0ull) {
            const uint32_t n16 = nbytes >> 4;
            uint4* __restrict__ d4 = reinterpret_cast<uint4*>(d_addr);
            const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(s_addr);
            for (uint32_t i = tid; i < n16; i += stride) {
                d4[i] = s4[i];
            }
            const uint32_t tail_off = n16 << 4;
            const uint32_t tail_len = nbytes - tail_off;
            if (tid < tail_len) {
                reinterpret_cast<uint8_t*>(d_addr)[tail_off + tid] =
                    reinterpret_cast<const uint8_t*>(s_addr)[tail_off + tid];
            }
        } else {
            uint8_t* __restrict__ d8 = reinterpret_cast<uint8_t*>(d_addr);
            const uint8_t* __restrict__ s8 = reinterpret_cast<const uint8_t*>(s_addr);
            for (uint32_t i = tid; i < nbytes; i += stride) {
                d8[i] = s8[i];
            }
        }
    }
}

}  // namespace

extern "C" int32_t qwen_batch_copy_d2d(
    const uint64_t* dst_ptrs, const uint64_t* src_ptrs, const uint64_t* byte_lens,
    int32_t num_ranges, cudaStream_t stream) {
    if (num_ranges <= 0) return QWEN_CUDA_OK;
    if (!dst_ptrs || !src_ptrs || !byte_lens) {
        return qwen::set_error(gdn, "qwen_batch_copy_d2d pointers must be non-null");
    }
    for (int32_t off = 0; off < num_ranges; off += kBatchCopyMaxChunk) {
        BatchCopyDesc128 desc{};
        const int32_t n = std::min(kBatchCopyMaxChunk, num_ranges - off);
        uint64_t max_bytes = 0;
        int32_t out_idx = 0;
        for (int32_t i = 0; i < n; ++i) {
            const uint64_t len = byte_lens[off + i];
            if (len == 0) continue;
            if (len > UINT32_MAX) {
                return qwen::set_error(gdn, "qwen_batch_copy_d2d range exceeds 4 GiB");
            }
            desc.dst[out_idx] = dst_ptrs[off + i];
            desc.src[out_idx] = src_ptrs[off + i];
            desc.len[out_idx] = static_cast<uint32_t>(len);
            if (len > max_bytes) max_bytes = len;
            ++out_idx;
        }
        if (out_idx == 0) continue;
        desc.count = out_idx;
        const uint32_t vec16_max = static_cast<uint32_t>((max_bytes + 15ull) >> 4);
        const uint32_t blocks = std::max<uint32_t>(1u, std::min<uint32_t>(256u, (vec16_max + 255u) >> 8));
        batch_copy_d2d_kernel<<<blocks, 256, 0, stream>>>(desc);
        if (int rc = qwen::check_cuda(cudaGetLastError(), gdn, "batch_copy_d2d_kernel")) {
            return rc;
        }
    }
    return QWEN_CUDA_OK;
}
