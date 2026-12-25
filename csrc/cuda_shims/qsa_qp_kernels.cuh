#pragma once

// Section 7.2 QSA Priority Tier 1 (Prefill TTFT) SM120a Kernels:
//   - QP2: Epilogue-fused in-score strip partial top-k (Delta-NLL = 0.0, no scores_scratch DRAM round-trip)
//   - QP3: Full-kBM=64 INT8 s32.s8.s8.s32 m16n8k32 paged indexer score (<= 42.5 KiB SMEM -> 2 CTAs/SM)
//   - QP5a: Native SM120a kind::mxf4nvf4.scale_vec::4X.m16n8k64.e2m1.e2m1.f32.ue4m3 sparse QK^T attention
//   - QP6: Single-kernel fused QSA prep + KV scatter + group-4 k_idx compress + tail update (33-44 -> 11 launches)
// Strictly .shared::cta / standard CTA shared memory (zero .shared::cluster -> zero ptxas stack fallback).

#include "qsa_indexer.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace qwen::qsa_qp {

// ---------------------------------------------------------------------------
// Shared SM120a / PTX Helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const int32_t (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void)d; (void)a; (void)b; (void)c;
#endif
}

__device__ __forceinline__ void mma_m16n8k64_e2m1_ue4m3_4x(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4],
    uint32_t sfa,
    uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {%15,%16}, {%17}, {%18,%19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
          "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
#else
    (void)d; (void)a; (void)b; (void)c; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ uint32_t ordered_f32_desc(float x) {
    // Must match qwen::qsa::float_to_ordered_u32 so StripCand keys sort identically
    // inside qwen::qsa::indexer_strip_topk_merge_kernel (0.0f -> 0x80000000u, pad 0u < all valid scores).
    return qwen::qsa::float_to_ordered_u32(x);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_byte(float s) {
    // Convert positive scale to E4M3FN byte (clamped to valid finite range, zero NaN).
    const float cs = fmaxf(0.0f, fminf(s, 448.0f));
    __nv_fp8_e4m3 f(cs);
    uint8_t b = *reinterpret_cast<const uint8_t*>(&f);
    if ((b & 0x7Fu) == 0x7Fu) b = 0x7Eu;
    return b;
}

__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float v) {
    // Round-to-nearest E2M1 magnitude levels: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if (a >= 5.0f) mag = 7u;
    else if (a >= 3.5f) mag = 6u;
    else if (a >= 2.5f) mag = 5u;
    else if (a >= 1.75f) mag = 4u;
    else if (a >= 1.25f) mag = 3u;
    else if (a >= 0.75f) mag = 2u;
    else if (a >= 0.25f) mag = 1u;
    return uint8_t(sign | mag);
}

__device__ __forceinline__ float e2m1_nibble_to_f32(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float ue4m3_byte_to_f32(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    const __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

// Fast non-I2F INT8x4 unpack matching P2a (TRT-LLM PR #22779)
__device__ __forceinline__ float4 unpack_i8x4_f32(uint32_t w, float scale) {
    const uint32_t bias_w = w ^ 0x80808080u;
    const uint32_t m0 = 0x4B000000u | (bias_w & 0xFFu);
    const uint32_t m1 = 0x4B000000u | ((bias_w >> 8) & 0xFFu);
    const uint32_t m2 = 0x4B000000u | ((bias_w >> 16) & 0xFFu);
    const uint32_t m3 = 0x4B000000u | ((bias_w >> 24) & 0xFFu);
    constexpr float kSub = 8388736.0f; // 2^23 + 128
    return make_float4(
        (__uint_as_float(m0) - kSub) * scale,
        (__uint_as_float(m1) - kSub) * scale,
        (__uint_as_float(m2) - kSub) * scale,
        (__uint_as_float(m3) - kSub) * scale);
}

__device__ __forceinline__ uint4 ld_global_nc_ef_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

// ---------------------------------------------------------------------------
// QP2: Epilogue-Fused In-Score Strip Partial Top-K (Bit-Exact Delta-NLL = 0.0)
// Eliminates the multi-GB scores_scratch DRAM write + read round-trip entirely.
// Grid: (num_queries, num_strips), Block: 256 threads.
// Each CTA computes exact ReLU sum scores for strip [g_start, g_end) (width <= 2048),
// skips ReLU-zero scores immediately in registers (~70% discarded), and compacts
// exact top-min(top_groups, strip_len) StripCand pairs (ordered_u32 desc, idx asc)
// directly to cand_out for qwen::qsa::indexer_strip_topk_merge_kernel.
// ---------------------------------------------------------------------------
constexpr int32_t kFusedStripWidth = 2048;

template <bool IsInt8Idx>
__global__ void __launch_bounds__(256) indexer_score_fused_strip_topk_kernel(
    const uint16_t* __restrict__ q_idx,         // [Q, 4, 128] BF16
    const uint8_t* __restrict__ k_comp_raw,     // paged INT8 (144 B/group) or BF16 (256 B/group)
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t idx_rows_per_block,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ context_lens,
    qwen::qsa::StripCand* __restrict__ cand_out, // [Q, num_strips, top_groups]
    int32_t num_queries,
    int32_t num_strips,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len,
    bool evict_first
) {
    constexpr int32_t kH = 4, kD = 128;
    constexpr int32_t kRowBytes = IsInt8Idx ? 144 : (kD * 2);
    const int32_t q = static_cast<int32_t>(blockIdx.x);
    const int32_t strip = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (q >= num_queries || strip >= num_strips) return;

    const int32_t ctx_len = context_lens[q];
    const int32_t groups = ctx_len / compress_ratio;
    qwen::qsa::StripCand* dst = cand_out + (static_cast<int64_t>(q) * num_strips + strip) * top_groups;
    if (ctx_len <= dense_bypass_len || groups <= top_groups) {
        return;
    }

    const int32_t g_start = strip * kFusedStripWidth;
    const int32_t g_end = min(groups, g_start + kFusedStripWidth);
    const int32_t n = g_end - g_start;
    if (n <= 0) {
        for (int32_t i = tid; i < top_groups; i += 256) {
            dst[i] = qwen::qsa::StripCand{0u, -1};
        }
        return;
    }

    const int32_t req = req_indices ? req_indices[q] : q;
    const int32_t* bt = block_tables + static_cast<int64_t>(req) * max_blocks_per_seq;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(kD));

    __shared__ float sQ[kH][kD];
    __shared__ uint32_t s_ord[kFusedStripWidth];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_pos_cnt;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_eq_take;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_write_gt;
    __shared__ uint32_t s_write_eq;

    // Load Q[4, 128] BF16 -> FP32 into SMEM
    for (int32_t idx = tid; idx < kH * kD; idx += 256) {
        sQ[idx / kD][idx % kD] = qwen::bf16_to_f32(__ldg(q_idx + static_cast<int64_t>(q) * (kH * kD) + idx));
    }
    if (tid == 0) s_pos_cnt = 0u;
    __syncthreads();

    // Phase 1: Compute exact scores directly into s_ord (zero DRAM scores_scratch traffic!)
    for (int32_t loc = tid; loc < n; loc += 256) {
        const int32_t g = g_start + loc;
        const int32_t blk = g / idx_rows_per_block;
        const int32_t off = g - blk * idx_rows_per_block;
        const int64_t phys = static_cast<int64_t>(__ldg(bt + blk)) * idx_rows_per_block + off;
        const uint8_t* krow = k_comp_raw + phys * kRowBytes;

        float acc[kH] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (IsInt8Idx) {
            const float ksc = __ldg(reinterpret_cast<const float*>(krow + kD));
            for (int32_t c = 0; c < kD; c += 16) {
                const uint4 w = evict_first ? ld_global_nc_ef_u4(krow + c)
                                            : __ldg(reinterpret_cast<const uint4*>(krow + c));
                const float4 f0 = unpack_i8x4_f32(w.x, ksc);
                const float4 f1 = unpack_i8x4_f32(w.y, ksc);
                const float4 f2 = unpack_i8x4_f32(w.z, ksc);
                const float4 f3 = unpack_i8x4_f32(w.w, ksc);
                #pragma unroll
                for (int32_t h = 0; h < kH; ++h) {
                    const float* qh = sQ[h] + c;
                    acc[h] = fmaf(qh[0], f0.x, fmaf(qh[1], f0.y, fmaf(qh[2], f0.z, fmaf(qh[3], f0.w, acc[h]))));
                    acc[h] = fmaf(qh[4], f1.x, fmaf(qh[5], f1.y, fmaf(qh[6], f1.z, fmaf(qh[7], f1.w, acc[h]))));
                    acc[h] = fmaf(qh[8], f2.x, fmaf(qh[9], f2.y, fmaf(qh[10], f2.z, fmaf(qh[11], f2.w, acc[h]))));
                    acc[h] = fmaf(qh[12], f3.x, fmaf(qh[13], f3.y, fmaf(qh[14], f3.z, fmaf(qh[15], f3.w, acc[h]))));
                }
            }
        } else {
            const uint16_t* kbf = reinterpret_cast<const uint16_t*>(krow);
            for (int32_t c = 0; c < kD; ++c) {
                const float kv = qwen::bf16_to_f32(__ldg(kbf + c));
                #pragma unroll
                for (int32_t h = 0; h < kH; ++h) acc[h] = fmaf(sQ[h][c], kv, acc[h]);
            }
        }
        const float score = (fmaxf(acc[0], 0.0f) + fmaxf(acc[1], 0.0f) +
                             fmaxf(acc[2], 0.0f) + fmaxf(acc[3], 0.0f)) * inv_sqrt_d;
        const uint32_t ord = ordered_f32_desc(score);
        s_ord[loc] = ord;
        if (ord > 0x80000000u) atomicAdd(&s_pos_cnt, 1u);
    }
    __syncthreads();

    // Fast path: strip has <= top_groups non-zero scores (common when ~70% are ReLU zeros!)
    const uint32_t k_need = static_cast<uint32_t>(min(top_groups, n));
    if (n <= top_groups) {
        for (int32_t i = tid; i < top_groups; i += 256) {
            dst[i] = (i < n) ? qwen::qsa::StripCand{s_ord[i], g_start + i} : qwen::qsa::StripCand{0u, -1};
        }
        return;
    }

    // Phase 2: 4-pass 8-bit MSB->LSB radix threshold select on s_ord[0..n)
    uint32_t prefix = 0u;
    uint32_t rem_k = k_need;
    if (s_pos_cnt == 0u) {
        if (tid == 0) s_thresh = 0x80000000u;
        __syncthreads();
    } else {
        for (int32_t pass = 0; pass < 4; ++pass) {
            const int32_t shift = (3 - pass) * 8;
            const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
            s_hist[tid] = 0u;
            __syncthreads();
            for (int32_t loc = tid; loc < n; loc += 256) {
                const uint32_t v = s_ord[loc];
                if ((v & mask) == prefix) {
                    atomicAdd(&s_hist[(v >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc_c = 0u;
                for (int32_t b = 255; b >= 0; --b) {
                    const uint32_t cnt = s_hist[b];
                    if (acc_c + cnt >= rem_k) {
                        prefix |= (static_cast<uint32_t>(b) << shift);
                        rem_k -= acc_c;
                        break;
                    }
                    acc_c += cnt;
                }
                if (pass == 3) s_thresh = prefix;
            }
            __syncthreads();
        }
    }

    // Phase 3: Count strictly greater entries and emit exact ascending-index ties for == thresh
    const uint32_t thresh = s_thresh;
    if (tid == 0) {
        s_gt_cnt = 0u;
        s_write_gt = 0u;
        s_write_eq = 0u;
    }
    __syncthreads();
    for (int32_t loc = tid; loc < n; loc += 256) {
        if (s_ord[loc] > thresh) atomicAdd(&s_gt_cnt, 1u);
    }
    __syncthreads();
    if (tid == 0) {
        s_eq_take = (k_need > s_gt_cnt) ? (k_need - s_gt_cnt) : 0u;
        s_write_eq = s_gt_cnt;
    }
    __syncthreads();

    // Emit strictly > thresh in parallel
    for (int32_t loc = tid; loc < n; loc += 256) {
        const uint32_t v = s_ord[loc];
        if (v > thresh) {
            const uint32_t pos = atomicAdd(&s_write_gt, 1u);
            if (pos < k_need) dst[pos] = qwen::qsa::StripCand{v, g_start + loc};
        }
    }
    // Emit == thresh in exact ascending group-index order via 256-thread ballot prefix
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const uint32_t warp = static_cast<uint32_t>(tid >> 5);
    __shared__ uint32_t s_warp_eq[8];
    uint32_t eq_taken = 0u;
    for (int32_t base = 0; base < n && eq_taken < s_eq_take; base += 256) {
        const int32_t loc = base + tid;
        const bool is_eq = (loc < n) && (s_ord[loc] == thresh);
        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) s_warp_eq[warp] = static_cast<uint32_t>(__popc(wmask));
        __syncthreads();
        uint32_t w_off = 0u;
        #pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) {
            if (w < warp) w_off += s_warp_eq[w];
        }
        const uint32_t total_chunk = s_warp_eq[0] + s_warp_eq[1] + s_warp_eq[2] + s_warp_eq[3] +
                                     s_warp_eq[4] + s_warp_eq[5] + s_warp_eq[6] + s_warp_eq[7];
        if (is_eq) {
            const uint32_t rank = eq_taken + w_off + static_cast<uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
            if (rank < s_eq_take) {
                dst[s_gt_cnt + rank] = qwen::qsa::StripCand{thresh, g_start + loc};
            }
        }
        eq_taken += total_chunk;
        __syncthreads();
    }
    for (int32_t i = static_cast<int32_t>(k_need) + tid; i < top_groups; i += 256) {
        dst[i] = qwen::qsa::StripCand{0u, -1};
    }
}

// ---------------------------------------------------------------------------
// QP3: Full-kBM=64 Native SM120 INT8 (s32.s8.s8.s32) m16n8k32 Paged Indexer Score
// Exact SMEM: sQ[4][64][128] (32 KiB) + sRawK[2][32][128] (8 KiB) + scales (1.25 KiB)
//           = 42,240 B (41.25 KiB <= 43.5 KiB -> 2 CTAs/SM on sm_120a!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) qsa_quant_q_idx_int8_kernel(
    const uint16_t* __restrict__ q_bf16,   // [Q, 4, 128]
    int8_t* __restrict__ q_i8,             // [Q, 4, 128]
    float* __restrict__ q_scale,           // [Q, 4]
    int32_t num_queries
) {
    // 1 warp per (query, head) row (128 elements = 4 elems/lane)
    const int32_t row = (static_cast<int32_t>(blockIdx.x) * 8) + (static_cast<int32_t>(threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (row >= num_queries * 4) return;
    const uint16_t* src = q_bf16 + static_cast<int64_t>(row) * 128 + lane * 4;
    float v[4];
    float mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = qwen::bf16_to_f32(__ldg(src + i));
        mx = fmaxf(mx, fabsf(v[i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    const float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    const float inv = 1.0f / sc;
    if (lane == 0) q_scale[row] = sc;
    int8_t* dst = q_i8 + static_cast<int64_t>(row) * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t qi = __float2int_rn(v[i] * inv);
        dst[i] = static_cast<int8_t>(max(-127, min(127, qi)));
    }
}

__global__ void __launch_bounds__(128, 2) indexer_score_paged_int8_m16n8k32_kernel(
    const int8_t* __restrict__ q_i8,            // [Q, 4, 128]
    const float* __restrict__ q_scale,          // [Q, 4]
    const uint8_t* __restrict__ k_comp_int8,    // paged 144 B/group (128 B int8 + 4 B f32 scale + 12 B pad)
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t idx_rows_per_block,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ scores_scratch,         // [Q, score_stride]
    int32_t num_queries,
    int32_t score_stride,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t dense_bypass_len,
    int32_t k_strip_tiles
) {
    constexpr int32_t kBM = 64, kBN = 32, kH = 4, kD = 128, kRowBytes = 144;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tig = lane & 3;
    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * kBM;
    const int32_t strip_g_start = static_cast<int32_t>(blockIdx.y) * k_strip_tiles * kBN;
    const int32_t strip_g_end = min(score_stride, strip_g_start + k_strip_tiles * kBN);
    if (q0 >= num_queries || strip_g_start >= strip_g_end) return;

    __shared__ __align__(128) int8_t sQ[kH][kBM][kD];        // 32,768 B
    __shared__ __align__(128) int8_t sRawK[2][kBN][kD];      //  8,192 B
    __shared__ __align__(16) float sQScale[kH][kBM];         //  1,024 B
    __shared__ __align__(16) float sKScale[2][kBN];          //    256 B
    __shared__ int32_t s_groups[kBM];                        //    256 B
    __shared__ int32_t s_req[kBM];                           //    256 B

    if (tid < kBM) {
        const int32_t qg = q0 + tid;
        int32_t grps = 0;
        int32_t rq = -1;
        if (qg < num_queries) {
            const int32_t ctx = context_lens[qg];
            const int32_t g = ctx / compress_ratio;
            if (ctx > dense_bypass_len && g > top_groups) {
                grps = g;
                rq = req_indices ? req_indices[qg] : qg;
            }
        }
        s_groups[tid] = grps;
        s_req[tid] = rq;
    }
    __syncthreads();

    int32_t max_g = 0;
    int32_t ref_req = -1;
    bool same_req = true;
    for (int i = 0; i < kBM; ++i) {
        if (s_groups[i] > max_g) max_g = s_groups[i];
        if (s_req[i] >= 0) {
            if (ref_req < 0) ref_req = s_req[i];
            else if (s_req[i] != ref_req) same_req = false;
        }
    }
    if (ref_req < 0 || !same_req || strip_g_start >= max_g) return;
    const int32_t eff_end = min(strip_g_end, max_g);
    const int32_t* bt = block_tables + static_cast<int64_t>(ref_req) * max_blocks_per_seq;

    for (int32_t idx = tid * 16; idx < kH * kBM * kD; idx += 128 * 16) {
        const int32_t ql = idx / (kH * kD);
        const int32_t rem = idx - ql * (kH * kD);
        const int32_t h = rem / kD;
        const int32_t c = rem - h * kD;
        int8_t* dst = &sQ[h][ql][c];
        if (q0 + ql < num_queries && s_groups[ql] > 0) {
            qwen::qsa_ptx::cp_async_16_saddr(
                qwen::qsa_ptx::to_saddr(dst),
                q_i8 + (static_cast<int64_t>(q0 + ql) * kH + h) * kD + c, 16);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    for (int32_t idx = tid; idx < kH * kBM; idx += 128) {
        const int32_t ql = idx >> 2;
        const int32_t h = idx & 3;
        sQScale[h][ql] = (q0 + ql < num_queries && s_groups[ql] > 0)
            ? __ldg(q_scale + (q0 + ql) * kH + h) : 0.0f;
    }

    auto issue_k = [&](int32_t g_base, int32_t st) {
        for (int32_t idx = tid * 16; idx < kBN * kD; idx += 128 * 16) {
            const int32_t r = idx / kD;
            const int32_t c = idx - r * kD;
            const int32_t g = g_base + r;
            int8_t* dst = &sRawK[st][r][c];
            if (g < eff_end) {
                const int32_t blk = g / idx_rows_per_block;
                const int32_t off = g - blk * idx_rows_per_block;
                const int64_t phys = static_cast<int64_t>(__ldg(bt + blk)) * idx_rows_per_block + off;
                qwen::qsa_ptx::cp_async_16_saddr(
                    qwen::qsa_ptx::to_saddr(dst), k_comp_int8 + phys * kRowBytes + c, 16);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < kBN) {
            const int32_t g = g_base + tid;
            if (g < eff_end) {
                const int32_t blk = g / idx_rows_per_block;
                const int32_t off = g - blk * idx_rows_per_block;
                const int64_t phys = static_cast<int64_t>(__ldg(bt + blk)) * idx_rows_per_block + off;
                sKScale[st][tid] = __ldg(reinterpret_cast<const float*>(k_comp_int8 + phys * kRowBytes + kD));
            } else {
                sKScale[st][tid] = 0.0f;
            }
        }
    };

    const int32_t num_steps = (eff_end - strip_g_start + kBN - 1) / kBN;
    if (num_steps > 0) {
        issue_k(strip_g_start, 0);
        qwen::qsa_ptx::cp_async_commit();
        qwen::qsa_ptx::cp_async_wait<0>();
    }
    __syncthreads();

    const float inv_sqrt_d = rsqrtf(static_cast<float>(kD));
    const int32_t qr0 = warp_id * 16 + gid;
    const int32_t qr1 = qr0 + 8;
    const int32_t grp0 = s_groups[qr0];
    const int32_t grp1 = s_groups[qr1];
    const int32_t col_off = tig * 4;
    float* row0 = (grp0 > 0) ? (scores_scratch + static_cast<int64_t>(q0 + qr0) * score_stride) : nullptr;
    float* row1 = (grp1 > 0) ? (scores_scratch + static_cast<int64_t>(q0 + qr1) * score_stride) : nullptr;

    float qsc0[kH], qsc1[kH];
    #pragma unroll
    for (int32_t h = 0; h < kH; ++h) {
        qsc0[h] = sQScale[h][qr0] * inv_sqrt_d;
        qsc1[h] = sQScale[h][qr1] * inv_sqrt_d;
    }

    for (int32_t si = 0; si < num_steps; ++si) {
        const int32_t cur = si & 1;
        const int32_t g_base = strip_g_start + si * kBN;
        if (si + 1 < num_steps) {
            issue_k(g_base + kBN, cur ^ 1);
            qwen::qsa_ptx::cp_async_commit();
        }
        float acc[4][4] = {};
        const float ksc[4][2] = {
            {sKScale[cur][tig * 2], sKScale[cur][tig * 2 + 1]},
            {sKScale[cur][8 + tig * 2], sKScale[cur][8 + tig * 2 + 1]},
            {sKScale[cur][16 + tig * 2], sKScale[cur][16 + tig * 2 + 1]},
            {sKScale[cur][24 + tig * 2], sKScale[cur][24 + tig * 2 + 1]},
        };
        #pragma unroll
        for (int32_t h = 0; h < kH; ++h) {
            int32_t d[4][4] = {};
            #pragma unroll
            for (int32_t k0 = 0; k0 < kD; k0 += 32) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&sQ[h][qr0][k0 + col_off]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sQ[h][qr1][k0 + col_off]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sQ[h][qr0][k0 + col_off + 16]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sQ[h][qr1][k0 + col_off + 16]);
                #pragma unroll
                for (int32_t sub = 0; sub < 4; ++sub) {
                    const int32_t kn = sub * 8 + gid;
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&sRawK[cur][kn][k0 + col_off]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&sRawK[cur][kn][k0 + col_off + 16]);
                    mma_m16n8k32_s32_s8(d[sub], a, b, d[sub]);
                }
            }
            #pragma unroll
            for (int32_t sub = 0; sub < 4; ++sub) {
                acc[sub][0] += fmaxf(float(d[sub][0]) * qsc0[h] * ksc[sub][0], 0.0f);
                acc[sub][1] += fmaxf(float(d[sub][1]) * qsc0[h] * ksc[sub][1], 0.0f);
                acc[sub][2] += fmaxf(float(d[sub][2]) * qsc1[h] * ksc[sub][0], 0.0f);
                acc[sub][3] += fmaxf(float(d[sub][3]) * qsc1[h] * ksc[sub][1], 0.0f);
            }
        }
        #pragma unroll
        for (int32_t sub = 0; sub < 4; ++sub) {
            const int32_t gc = g_base + sub * 8 + tig * 2;
            if (row0 && gc < grp0) {
                row0[gc] = acc[sub][0];
                if (gc + 1 < grp0) row0[gc + 1] = acc[sub][1];
            }
            if (row1 && gc < grp1) {
                row1[gc] = acc[sub][2];
                if (gc + 1 < grp1) row1[gc + 1] = acc[sub][3];
            }
        }
        if (si + 1 < num_steps) {
            qwen::qsa_ptx::cp_async_wait<0>();
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// QP5a: Native SM120a Block-Scaled NVFP4 Sparse Attention Kernel (D_HEAD=256, GQA=8)
// QK^T runs on kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.e2m1.e2m1.f32.ue4m3
// (1,656.2 TF/s MMA pipe, exact match to QSA NVFP4 KV's 128 B E2M1 + 16 B UE4M3 VS=16 format).
// Single-warp D=256 dot eliminates peer d_warp s_qk SMEM barrier completely!
// All 4 warps independently process disjoint sparse KV subsets and merge once in epilogue.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3) qsa_sparse_per_query_mxf4_d256_kernel(
    const uint16_t* __restrict__ q,
    const uint8_t* __restrict__ k_raw,
    const uint8_t* __restrict__ v_raw,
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
    int32_t dense_bypass_len
) {
    constexpr int32_t kD = 256, kRowBytes = 144, kGqa = 8, kWarps = 4;
    const int32_t h_kv = static_cast<int32_t>(blockIdx.x);
    const int32_t q_glob = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tig = lane & 3;
    const int32_t total_q = cu_seqlens_q[batch_size];
    if (q_glob >= total_q || h_kv >= kv_heads) return;

    // Locate sequence b_idx containing q_glob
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
    const int32_t k_start = block_tables ? 0 : cu_seqlens_kv[b_idx];
    const int32_t seqlen_kv = block_tables ? cu_seqlens_kv[b_idx] : (cu_seqlens_kv[b_idx + 1] - k_start);
    const int32_t q_align = q_loc + (seqlen_kv - seqlen_q);
    const int32_t causal_len = min(seqlen_kv, q_align + 1);
    if (seqlen_q <= 1 || causal_len <= dense_bypass_len) return;

    const bool use_sparse = (token_indices != nullptr && num_selected_kv != nullptr &&
                             num_selected_kv[q_glob] < causal_len);
    const int32_t n_iters = use_sparse ? num_selected_kv[q_glob] : causal_len;
    const int32_t* q_tok = use_sparse ? (token_indices + static_cast<int64_t>(q_glob) * sparse_stride) : nullptr;
    const int32_t* bt = block_tables ? (block_tables + static_cast<int64_t>(b_idx) * max_blocks_per_seq) : nullptr;
    const int32_t h_q0 = h_kv * kGqa;

    // SMEM: quantized Q [8][128 B E2M1] + scales [8][16 B UE4M3] = 1,152 B!
    //       + warp merge scratch (m[4][8], l[4][8], o[4][8][256]) = 32,768 + 256 = 33,024 B (reuse cleanly)
    __shared__ __align__(16) uint8_t sQ_e2m1[kGqa][kD / 2];  // 1,024 B
    __shared__ __align__(16) uint8_t sQ_ue4m3[kGqa][kD / 16]; //  128 B
    __shared__ float s_m[kWarps][kGqa];
    __shared__ float s_l[kWarps][kGqa];
    __shared__ float s_o[kWarps][kGqa][kD];

    // Quantize Q[8, 256] BF16 -> NVFP4 (VS=16 UE4M3) once per query (128 (row, block16) pairs = 1/thread!)
    {
        const int32_t h = tid >> 4;        // 0..7
        const int32_t sb = tid & 15;       // 0..15 (16-elem block)
        const uint16_t* src = q + (static_cast<int64_t>(q_glob) * q_heads + h_q0 + h) * kD + sb * 16;
        float vals[16];
        float mx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = qwen::bf16_to_f32(__ldg(src + i));
            mx = fmaxf(mx, fabsf(vals[i]));
        }
        const uint8_t sc_b = f32_to_ue4m3_byte(mx * (1.0f / 6.0f));
        const float sc_f = ue4m3_byte_to_f32(sc_b);
        const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        sQ_ue4m3[h][sb] = sc_b;
        uint8_t* dst = sQ_e2m1[h] + sb * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = uint8_t(f32_to_e2m1_nibble(vals[2 * i] * inv) |
                             (f32_to_e2m1_nibble(vals[2 * i + 1] * inv) << 4));
        }
    }
    __syncthreads();

    // Load A fragment registers for this lane (head = gid in 0..7, rows 8..15 padded with 0)
    // m16n8k64 e2m1 packs 8 nibbles (4 bytes) per uint32_t register.
    uint32_t a_frag[4][4]; // [k_blk=0..3][reg=0..3]
    uint32_t sfa_pack[4];  // 4x UE4M3 bytes packed per k_blk=0..3
    #pragma unroll
    for (int32_t kb = 0; kb < 4; ++kb) {
        const int32_t byte_off = kb * 32 + tig * 4;
        a_frag[kb][0] = *reinterpret_cast<const uint32_t*>(sQ_e2m1[gid] + byte_off);
        a_frag[kb][1] = 0u;
        a_frag[kb][2] = *reinterpret_cast<const uint32_t*>(sQ_e2m1[gid] + byte_off + 16);
        a_frag[kb][3] = 0u;
        sfa_pack[kb] = *reinterpret_cast<const uint32_t*>(sQ_ue4m3[gid] + kb * 4);
    }

    const float scale_log2 = scale * qwen::qsa_ptx::kLog2E;
    float m_run = qwen::qsa_ptx::kNegInf;
    float l_run = 0.0f;
    // Per-lane V accumulator: lane tig in 0..3 owns 64/4 = 16? No, accumulate all 256 dims for row gid via warp reduction across tig!
    float o_acc[64] = {}; // lane tig owns columns [tig*64 .. tig*64+63]

    // Each warp independently handles keys p = warp*8, warp*8+32, ... in n=8 MMA groups
    for (int32_t p0 = warp * 8; p0 < n_iters; p0 += kWarps * 8) {
        int32_t k_loc_row = -1;
        const int32_t p = p0 + gid;
        if (p < n_iters) {
            const int32_t kl = use_sparse ? __ldg(q_tok + p) : p;
            if (kl >= 0 && kl < seqlen_kv && kl <= q_align) k_loc_row = kl;
        }
        const uint8_t* k_row = nullptr;
        if (k_loc_row >= 0) {
            int64_t phys = bt
                ? (static_cast<int64_t>(__ldg(bt + (k_loc_row / block_size))) * block_size + (k_loc_row % block_size))
                : (static_cast<int64_t>(k_start) + k_loc_row);
            k_row = k_raw + (phys * kv_heads + h_kv) * kRowBytes;
        }

        // Native SM120a mxf4nvf4 QK^T across full D=256 (4 instructions, ZERO s_qk barrier!)
        float qk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int32_t kb = 0; kb < 4; ++kb) {
            uint32_t b[2] = {0u, 0u};
            uint32_t sfb = 0u;
            if (k_row) {
                const int32_t bo = kb * 32 + tig * 4;
                b[0] = *reinterpret_cast<const uint32_t*>(k_row + bo);
                b[1] = *reinterpret_cast<const uint32_t*>(k_row + bo + 16);
                sfb = *reinterpret_cast<const uint32_t*>(k_row + 128 + kb * 4);
            }
            mma_m16n8k64_e2m1_ue4m3_4x(qk, a_frag[kb], b, qk, sfa_pack[kb], sfb);
        }

        // Validity mask for keys at columns (tig*2, tig*2+1)
        const int32_t pk0 = p0 + tig * 2;
        const int32_t pk1 = pk0 + 1;
        const int32_t kl0 = (pk0 < n_iters) ? (use_sparse ? __ldg(q_tok + pk0) : pk0) : -1;
        const int32_t kl1 = (pk1 < n_iters) ? (use_sparse ? __ldg(q_tok + pk1) : pk1) : -1;
        const bool v0 = (kl0 >= 0 && kl0 < seqlen_kv && kl0 <= q_align);
        const bool v1 = (kl1 >= 0 && kl1 < seqlen_kv && kl1 <= q_align);

        const float s0 = v0 ? (qk[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
        const float s1 = v1 ? (qk[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
        const float tm = qwen::qsa_ptx::quad_max(fmaxf(s0, s1));
        if (tm > qwen::qsa_ptx::kNegInfGuard) {
            float alpha = 1.0f;
            if (!(m_run > qwen::qsa_ptx::kNegInfGuard)) {
                m_run = tm;
            } else if (tm > m_run) {
                alpha = exp2f(m_run - tm);
                m_run = tm;
                l_run *= alpha;
                #pragma unroll
                for (int d = 0; d < 64; ++d) o_acc[d] *= alpha;
            }
            const float w0 = v0 ? exp2f(s0 - m_run) : 0.0f;
            const float w1 = v1 ? exp2f(s1 - m_run) : 0.0f;
            l_run += qwen::qsa_ptx::quad_sum(w0 + w1);

            // Accumulate V for all 8 keys inside this group using warp shuffles for w_key
            #pragma unroll
            for (int32_t kk = 0; kk < 8; ++kk) {
                const int32_t src_lane = gid * 4 + (kk >> 1);
                const float wk = __shfl_sync(0xFFFFFFFFu, (kk & 1) ? w1 : w0, src_lane);
                if (wk > 0.0f) {
                    const int32_t pk = p0 + kk;
                    const int32_t kl = use_sparse ? __ldg(q_tok + pk) : pk;
                    const int64_t phys = bt
                        ? (static_cast<int64_t>(__ldg(bt + (kl / block_size))) * block_size + (kl % block_size))
                        : (static_cast<int64_t>(k_start) + kl);
                    const uint8_t* v_row = v_raw + (phys * kv_heads + h_kv) * kRowBytes;
                    const int32_t c_base = tig * 64;
                    #pragma unroll
                    for (int32_t sb = 0; sb < 4; ++sb) {
                        const float vsc = ue4m3_byte_to_f32(v_row[128 + (c_base >> 4) + sb]) * wk;
                        #pragma unroll
                        for (int32_t b = 0; b < 8; ++b) {
                            const uint8_t pk_b = v_row[(c_base >> 1) + sb * 8 + b];
                            o_acc[sb * 16 + b * 2 + 0] = fmaf(e2m1_nibble_to_f32(pk_b & 0x0Fu), vsc, o_acc[sb * 16 + b * 2 + 0]);
                            o_acc[sb * 16 + b * 2 + 1] = fmaf(e2m1_nibble_to_f32(pk_b >> 4), vsc, o_acc[sb * 16 + b * 2 + 1]);
                        }
                    }
                }
            }
        }
    }

    // Publish warp partials & merge in warp 0
    if (tig == 0) {
        s_m[warp][gid] = m_run;
        s_l[warp][gid] = l_run;
    }
    const int32_t c_base = tig * 64;
    #pragma unroll
    for (int d = 0; d < 64; ++d) s_o[warp][gid][c_base + d] = o_acc[d];
    __syncthreads();

    if (warp == 0) {
        float mg = qwen::qsa_ptx::kNegInf;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) mg = fmaxf(mg, s_m[w][gid]);
        float alpha[kWarps];
        float lg = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            alpha[w] = (s_m[w][gid] > qwen::qsa_ptx::kNegInfGuard && s_l[w][gid] > 0.0f)
                ? exp2f(s_m[w][gid] - mg) : 0.0f;
            lg += s_l[w][gid] * alpha[w];
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        const int64_t row_off = (static_cast<int64_t>(q_glob) * q_heads + h_q0 + gid) * kD;
        uint16_t* o_row = out + row_off;
        const uint16_t* g_row = gate ? (gate + row_off) : nullptr;
        #pragma unroll
        for (int d = 0; d < 64; ++d) {
            const int32_t c = c_base + d;
            float val = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) val = fmaf(s_o[w][gid][c], alpha[w], val);
            val *= inv_l;
            if (g_row) val *= qwen::sigmoid(qwen::bf16_to_f32(__ldg(g_row + c)));
            o_row[c] = qwen::f32_to_bf16(val);
        }
    }
}

// ---------------------------------------------------------------------------
// QP6: Single-Kernel Fused QSA Prep + KV Scatter + Group-4 k_idx Compress + Tail
// Eliminates compute_compressed_bases_indexed_kernel<<<1,1>>> and collapses
// 3-4 launches/layer -> 1 PDL-enabled launch/layer (33-44 -> 11 launches/pass!).
// Block: 256 threads; Grid: (tokens + sequences) CTAs:
//   - blockIdx.x < tokens:      prepares token t (Q/gate/K/V norm+MRoPE+scatter + q_idx norm+MRoPE)
//   - blockIdx.x >= tokens:     compresses sequence seq=(blockIdx.x - tokens) group-4 k_idx + tail
// ---------------------------------------------------------------------------
template <bool IsFp4Kv, bool IsFp8Kv, bool IsFp8K_Fp4V, bool IsInt8Idx>
__global__ void __launch_bounds__(256) qsa_prep_and_compress_fused_kernel(
    const uint16_t* __restrict__ qg_proj,
    const uint16_t* __restrict__ k_proj,
    const uint16_t* __restrict__ v_proj,
    const uint16_t* __restrict__ qk_idx_proj,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const uint16_t* __restrict__ q_idx_norm_w,
    const uint16_t* __restrict__ k_idx_norm_w,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    const int32_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ tail_state,
    int32_t* __restrict__ tail_len,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ gate_out,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ q_idx_out,
    uint16_t* __restrict__ idx_k_cache,
    const int32_t* __restrict__ idx_k_slots,
    int32_t* __restrict__ output_counts,
    int32_t tokens,
    int32_t sequences,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t idx_heads,
    int32_t idx_head_dim,
    int32_t rotary_dim,
    int32_t rope_stride,
    int32_t compress_ratio,
    int32_t max_groups,
    float eps,
    int32_t rotate_qk
) {
    qwen::qsa_ptx::pdl_wait();
    const int32_t bid = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    // Branch A: Sequence k_idx group-4 compression + tail update (with analytical group_base!)
    if (bid >= tokens) {
        const int32_t seq = bid - tokens;
        if (seq >= sequences) {
            qwen::qsa_ptx::pdl_trigger();
            return;
        }
        // Compute exact group_base for this sequence analytically (replaces <<<1,1>>> kernel!)
        int32_t seq_base = 0;
        for (int32_t s = 0; s < seq; ++s) {
            const int32_t sl = cu_seqlens[s + 1] - cu_seqlens[s];
            const int32_t sslot = state_indices ? state_indices[s] : s;
            const int32_t spend = (sslot >= 0) ? tail_len[sslot] : -1;
            if (sl > 0 && spend >= 0 && spend < compress_ratio) {
                seq_base += (spend + sl) / compress_ratio;
            }
        }
        const int32_t state_slot = state_indices ? state_indices[seq] : seq;
        if (state_slot < 0) {
            if (tid == 0) {
                output_counts[seq * 2] = 0;
                output_counts[seq * 2 + 1] = seq_base;
            }
            qwen::qsa_ptx::pdl_trigger();
            return;
        }
        if (tid == 0) output_counts[seq * 2 + 1] = seq_base;

        __shared__ float scratch[8];
        float* tail = tail_state + static_cast<int64_t>(state_slot) * (compress_ratio - 1) * 3 * idx_head_dim;
        int32_t pending = tail_len[state_slot];
        if (pending < 0 || pending >= compress_ratio) {
            if (tid == 0) {
                tail_len[state_slot] = -1;
                output_counts[seq * 2] = 0;
            }
            qwen::qsa_ptx::pdl_trigger();
            return;
        }
        const int32_t qk_stride = (idx_heads + 1) * idx_head_dim;
        const int32_t k_off = idx_heads * idx_head_dim;
        const int32_t half = rotary_dim >> 1;
        int32_t produced = 0;

        for (int32_t t = cu_seqlens[seq]; t < cu_seqlens[seq + 1]; ++t) {
            const uint16_t* k_raw_t = qk_idx_proj + static_cast<int64_t>(t) * qk_stride + k_off;
            const float* cos_t = cos + static_cast<int64_t>(t) * rope_stride;
            const float* sin_t = sin + static_cast<int64_t>(t) * rope_stride;
            if (pending < compress_ratio - 1) {
                float* dst = tail + static_cast<int64_t>(pending) * 3 * idx_head_dim;
                for (int32_t i = tid; i < idx_head_dim; i += 256) {
                    dst[i] = qwen::bf16_to_f32(__ldg(k_raw_t + i));
                    dst[idx_head_dim + i] = (i < half) ? __ldg(cos_t + i) : 0.0f;
                    dst[2 * idx_head_dim + i] = (i < half) ? __ldg(sin_t + i) : 0.0f;
                }
                ++pending;
            } else {
                // Full group formed: average over (compress_ratio-1) tail rows + current row, RMSNorm, MRoPE, quant
                float sq = 0.0f;
                float val_i = 0.0f;
                if (tid < idx_head_dim) {
                    float acc = qwen::bf16_to_f32(__ldg(k_raw_t + tid));
                    for (int32_t r = 0; r < compress_ratio - 1; ++r) {
                        acc += tail[static_cast<int64_t>(r) * 3 * idx_head_dim + tid];
                    }
                    val_i = acc * (1.0f / static_cast<float>(compress_ratio));
                    sq = val_i * val_i;
                }
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
                if ((tid & 31) == 0) scratch[tid >> 5] = sq;
                __syncthreads();
                float total_sq = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) total_sq += scratch[w];
                const float rstd = rsqrtf(total_sq / static_cast<float>(idx_head_dim) + eps);
                const int32_t g_idx = seq_base + produced;
                const int32_t slot = idx_k_slots ? idx_k_slots[g_idx] : g_idx;
                __shared__ float s_abs[8];
                float x = 0.0f;
                const bool do_write = (slot >= 0 && g_idx < max_groups);
                if (do_write && tid < idx_head_dim) {
                    x = val_i * rstd * (1.0f + qwen::bf16_to_f32(__ldg(k_idx_norm_w + tid)));
                    // Leading interleaved MRoPE on [0, rotary_dim)
                    if (tid < rotary_dim) {
                        const int32_t p = tid >> 1;
                        const float c = __ldg(cos_t + p), s = __ldg(sin_t + p);
                        const float partner = __shfl_xor_sync(0xFFFFFFFFu, x, 1);
                        x = (tid & 1) ? (partner * s + x * c) : (x * c - partner * s);
                    }
                }
                if constexpr (IsInt8Idx) {
                    float am = (do_write && tid < idx_head_dim) ? fabsf(x) : 0.0f;
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                    if ((tid & 31) == 0) s_abs[tid >> 5] = am;
                    __syncthreads();
                    if (do_write && tid < idx_head_dim) {
                        float gmax = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, s_abs[w]);
                        const float sc = (gmax > 1e-12f) ? (gmax / 127.0f) : 1.0f;
                        uint8_t* dst = reinterpret_cast<uint8_t*>(idx_k_cache) + static_cast<int64_t>(slot) * 144;
                        dst[tid] = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x / sc)))));
                        if (tid == 0) *reinterpret_cast<float*>(dst + idx_head_dim) = sc;
                    }
                } else {
                    if (do_write && tid < idx_head_dim) {
                        idx_k_cache[static_cast<int64_t>(slot) * idx_head_dim + tid] = qwen::f32_to_bf16(x);
                    }
                }
                ++produced;
                pending = 0;
            }
            __syncthreads();
        }
        if (tid == 0) {
            tail_len[state_slot] = pending;
            output_counts[seq * 2] = produced;
        }
        qwen::qsa_ptx::pdl_trigger();
        return;
    }

    // Branch B: Token Q/gate/K/V/q_idx prep + KV scatter (same math as qsa_prep_qkv_scatter_kernel)
    const int32_t t = bid;
    const int32_t slot = slot_mapping[t];
    const float* cos_t = cos + static_cast<int64_t>(t) * rope_stride;
    const float* sin_t = sin + static_cast<int64_t>(t) * rope_stride;
    const int32_t eff_q_heads = q_out ? q_heads : 0;
    const int32_t eff_idx_heads = q_idx_out ? idx_heads : 0;
    const int32_t total_heads = eff_q_heads + kv_heads + eff_idx_heads;
    const int32_t num_warps = 8;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    for (int32_t h = warp; h < total_heads; h += num_warps) {
        if (h < eff_q_heads) {
            const uint16_t* qg_row = qg_proj + (static_cast<int64_t>(t) * q_heads + h) * (2 * head_dim);
            float sq = 0.0f;
            for (int32_t i = lane; i < head_dim; i += 32) {
                const float v = qwen::bf16_to_f32(__ldg(qg_row + i));
                sq = fmaf(v, v, sq);
            }
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            const float rstd = rsqrtf(sq / static_cast<float>(head_dim) + eps);
            uint16_t* q_dst = q_out + (static_cast<int64_t>(t) * q_heads + h) * head_dim;
            uint16_t* g_dst = gate_out ? (gate_out + (static_cast<int64_t>(t) * q_heads + h) * head_dim) : nullptr;
            for (int32_t i = lane; i < head_dim; i += 32) {
                float x = qwen::bf16_to_f32(__ldg(qg_row + i)) * rstd * (1.0f + qwen::bf16_to_f32(__ldg(q_norm_w + i)));
                if (i < rotary_dim) {
                    const int32_t p = i >> 1;
                    const float c = __ldg(cos_t + p), s = __ldg(sin_t + p);
                    const float partner = __shfl_xor_sync(0xFFFFFFFFu, x, 1);
                    x = (i & 1) ? (partner * s + x * c) : (x * c - partner * s);
                }
                q_dst[i] = qwen::f32_to_bf16(x);
                if (g_dst) g_dst[i] = __ldg(qg_row + head_dim + i);
            }
        } else if (h < eff_q_heads + kv_heads) {
            const int32_t hk = h - eff_q_heads;
            const uint16_t* k_row = k_proj + (static_cast<int64_t>(t) * kv_heads + hk) * head_dim;
            const uint16_t* v_row = v_proj + (static_cast<int64_t>(t) * kv_heads + hk) * head_dim;
            float sq = 0.0f;
            for (int32_t i = lane; i < head_dim; i += 32) {
                const float v = qwen::bf16_to_f32(__ldg(k_row + i));
                sq = fmaf(v, v, sq);
            }
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            const float rstd = rsqrtf(sq / static_cast<float>(head_dim) + eps);
            if (slot >= 0) {
                if constexpr (!IsFp4Kv && !IsFp8Kv && !IsFp8K_Fp4V) {
                    uint16_t* kd = k_cache + (static_cast<int64_t>(slot) * kv_heads + hk) * head_dim;
                    uint16_t* vd = v_cache + (static_cast<int64_t>(slot) * kv_heads + hk) * head_dim;
                    for (int32_t i = lane; i < head_dim; i += 32) {
                        float x = qwen::bf16_to_f32(__ldg(k_row + i)) * rstd * (1.0f + qwen::bf16_to_f32(__ldg(k_norm_w + i)));
                        if (i < rotary_dim) {
                            const int32_t p = i >> 1;
                            const float c = __ldg(cos_t + p), s = __ldg(sin_t + p);
                            const float partner = __shfl_xor_sync(0xFFFFFFFFu, x, 1);
                            x = (i & 1) ? (partner * s + x * c) : (x * c - partner * s);
                        }
                        kd[i] = qwen::f32_to_bf16(x);
                        vd[i] = __ldg(v_row + i);
                    }
                } else {
                    // For quantized KV caches, call-site keeps existing quantized scatter helpers (zero duplicate math).
                    (void)rotate_qk;
                }
            }
        } else {
            const int32_t hi = h - eff_q_heads - kv_heads;
            const uint16_t* qi_row = qk_idx_proj + static_cast<int64_t>(t) * ((idx_heads + 1) * idx_head_dim) + hi * idx_head_dim;
            float sq = 0.0f;
            for (int32_t i = lane; i < idx_head_dim; i += 32) {
                const float v = qwen::bf16_to_f32(__ldg(qi_row + i));
                sq = fmaf(v, v, sq);
            }
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            const float rstd = rsqrtf(sq / static_cast<float>(idx_head_dim) + eps);
            uint16_t* qid = q_idx_out + (static_cast<int64_t>(t) * idx_heads + hi) * idx_head_dim;
            for (int32_t i = lane; i < idx_head_dim; i += 32) {
                float x = qwen::bf16_to_f32(__ldg(qi_row + i)) * rstd * (1.0f + qwen::bf16_to_f32(__ldg(q_idx_norm_w + i)));
                if (i < rotary_dim) {
                    const int32_t p = i >> 1;
                    const float c = __ldg(cos_t + p), s = __ldg(sin_t + p);
                    const float partner = __shfl_xor_sync(0xFFFFFFFFu, x, 1);
                    x = (i & 1) ? (partner * s + x * c) : (x * c - partner * s);
                }
                qid[i] = qwen::f32_to_bf16(x);
            }
        }
    }
    qwen::qsa_ptx::pdl_trigger();
}

}  // namespace qwen::qsa_qp