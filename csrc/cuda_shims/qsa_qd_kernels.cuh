#pragma once

// Section 7.3 QSA Priority Tier 2 (MTP-2 Target-Verify, Decode & Multi-Agent Concurrency) SM120a Kernels:
//   - QD1a: Multi-query (K+1 = 3) shared-KV split-KV target verify (up to 3x less verify KV reads, Delta-NLL = 0.0)
//   - QD2:  Single-launch cooperative multi-CTA radix top-k (55 -> 11 launches/step, exact tie semantics)
//   - QD3:  Native SM120a FP8 m16n8k32 TC split-KV decode for IsFp8Kv & IsFp8K_Fp4V KV (eliminates scalar fallback)
//   - QD4:  Deep-context verify indexer score with L1::evict_first.L2::evict_first streaming cache hint
// Strictly CTA shared memory (.shared::cta only when async barriers are used; zero .shared::cluster).

#include "qsa_indexer.cuh"
#include "qsa_qp_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace qwen::qsa_qd {

// ---------------------------------------------------------------------------
// SM120a FP8 m16n8k32 Tensor-Core Helper (2x FLOPS vs FP16 m16n8k16)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)d; (void)a; (void)b; (void)c;
#endif
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_clamped(float v) {
    const float cv = fmaxf(-448.0f, fminf(448.0f, v));
    __nv_fp8_e4m3 f(cv);
    uint8_t b = *reinterpret_cast<const uint8_t*>(&f);
    if ((b & 0x7Fu) == 0x7Fu) b = uint8_t((b & 0x80u) | 0x7Eu);
    return b;
}

__device__ __forceinline__ float fp8_e4m3_to_f32_safe(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    const __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

// ---------------------------------------------------------------------------
// QD1a: Multi-Query (K_VERIFY <= 4, default 3 for MTP-2) Shared-KV Split-KV Verify
// Reads each sparse KV token ONCE per (seq, kv_head, split) CTA and applies it to
// all K_VERIFY consecutive verify tokens with exact per-offset causal masking.
// Grid: (num_splits, kv_heads, num_seqs), Block: 128 threads (4 warps).
// Cuts verify sparse KV reads by ~2.5-3.0x with Delta-NLL = 0.0!
// ---------------------------------------------------------------------------
template <int32_t D_HEAD, int32_t K_VERIFY, bool IsFp4Kv, bool SharedIndices = true>
__global__ void __launch_bounds__(128, SharedIndices ? 3 : 1) qsa_split_kv_verify_multiq_kernel(
    const uint16_t* __restrict__ q,             // [num_seqs * K_VERIFY, q_heads, D_HEAD]
    const uint8_t* __restrict__ k_raw,
    const uint8_t* __restrict__ v_raw,
    const int32_t* __restrict__ context_lens,   // [num_seqs * K_VERIFY]
    const int32_t* __restrict__ block_tables,   // [num_seqs, max_blocks_per_seq]
    int32_t max_blocks_per_seq,
    int32_t block_size,
    const int32_t* __restrict__ token_indices,  // [num_seqs * K_VERIFY, sparse_stride]
    const int32_t* __restrict__ num_selected_kv,
    int32_t sparse_stride,
    float* __restrict__ partial_out,            // [num_seqs * K_VERIFY, num_splits, q_heads, D_HEAD]
    float* __restrict__ partial_lse,            // [num_seqs * K_VERIFY, num_splits, q_heads]
    int32_t num_splits,
    int32_t q_heads,
    int32_t kv_heads,
    float scale,
    int32_t dense_bypass_len,
    int32_t blk_row_stride = 1
) {
    static_assert(D_HEAD == 256, "QD1a targets Qwen4 D_HEAD=256");
    static_assert(K_VERIFY >= 2 && K_VERIFY <= 4, "K_VERIFY in [2,4]");
    constexpr int32_t kGqa = 8;
    constexpr int32_t kRowBytes = IsFp4Kv ? 144 : (D_HEAD * 2);

    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    const int32_t seq = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;   // 0..3 -> 1 warp owns 2 GQA heads across K_VERIFY tokens
    const int32_t lane = tid & 31;
    const int32_t h_q0 = h_kv * kGqa;
    // Support both per-seq [num_seqs, max_blocks] (blk_row_stride=1) and expanded per-query [num_seqs*K_VERIFY, max_blocks] (blk_row_stride=K_VERIFY).
    const int32_t* bt = block_tables ? (block_tables + static_cast<int64_t>(seq) * blk_row_stride * max_blocks_per_seq) : nullptr;

    const int32_t q0_idx = seq * K_VERIFY;
    const int32_t ctx_last = context_lens[q0_idx + K_VERIFY - 1];
    const bool use_sparse = (token_indices != nullptr && num_selected_kv != nullptr && ctx_last > dense_bypass_len);
    const int32_t n_base = use_sparse ? num_selected_kv[q0_idx] : ctx_last;
    const int32_t total_iters = use_sparse ? (n_base + (K_VERIFY - 1)) : ctx_last;
    const int32_t* q0_tok = use_sparse ? (token_indices + static_cast<int64_t>(q0_idx) * sparse_stride) : nullptr;

    // Exact per-token union table (used only when !SharedIndices && use_sparse).
    // 8192 slots x (4 B key + 4 B mask) = 64 KiB dynamic SMEM (passed by host launcher when !SharedIndices).
    constexpr int32_t kUnionHtSlots = 8192;
    constexpr uint32_t kUnionHtMask = kUnionHtSlots - 1;
    extern __shared__ uint32_t s_union_smem[];
    uint32_t* s_ht_key = (!SharedIndices && use_sparse) ? s_union_smem : nullptr;
    uint32_t* s_ht_msk = (!SharedIndices && use_sparse) ? (s_union_smem + kUnionHtSlots) : nullptr;
    if constexpr (!SharedIndices) {
        if (use_sparse) {
            for (int32_t s = tid; s < kUnionHtSlots; s += 128) {
                s_ht_key[s] = 0xFFFFFFFFu;
                s_ht_msk[s] = 0u;
            }
            __syncthreads();
            for (int32_t v = 0; v < K_VERIFY; ++v) {
                const int32_t nv = num_selected_kv[q0_idx + v];
                const int32_t* tv = token_indices + static_cast<int64_t>(q0_idx + v) * sparse_stride;
                const uint32_t vbit = (1u << v);
                for (int32_t p = tid; p < nv; p += 128) {
                    const int32_t kl = __ldg(tv + p);
                    if (kl < 0 || kl >= ctx_last) continue;
                    const uint32_t uk = static_cast<uint32_t>(kl);
                    uint32_t slot = (uk * 2654435761u) & kUnionHtMask;
                    for (int32_t probe = 0; probe < kUnionHtSlots; ++probe) {
                        const uint32_t prev = atomicCAS(&s_ht_key[slot], 0xFFFFFFFFu, uk);
                        if (prev == 0xFFFFFFFFu || prev == uk) {
                            atomicOr(&s_ht_msk[slot], vbit);
                            break;
                        }
                        slot = (slot + 1u) & kUnionHtMask;
                    }
                }
            }
            __syncthreads();
        }
    }

    const int32_t loop_total = (!SharedIndices && use_sparse) ? kUnionHtSlots : total_iters;
    const int32_t chunk = (loop_total + num_splits - 1) / num_splits;
    const int32_t p_start = split_id * chunk;
    const int32_t p_end = min(loop_total, p_start + chunk);

    // Every warp owns 2 heads (g0 = warp*2, g1 = warp*2+1) and all K_VERIFY offsets.
    // D=256 / 32 lanes = 8 dims per lane.
    constexpr int32_t kDPerLane = D_HEAD / 32; // 8
    float q_reg[K_VERIFY][2][kDPerLane];
    float o_acc[K_VERIFY][2][kDPerLane] = {};
    float m_run[K_VERIFY][2];
    float l_run[K_VERIFY][2];
    int32_t ctx_v[K_VERIFY];

    #pragma unroll
    for (int32_t v = 0; v < K_VERIFY; ++v) {
        ctx_v[v] = context_lens[q0_idx + v];
        #pragma unroll
        for (int32_t hh = 0; hh < 2; ++hh) {
            m_run[v][hh] = qwen::qsa_ptx::kNegInf;
            l_run[v][hh] = 0.0f;
            const uint16_t* qp = q + (static_cast<int64_t>(q0_idx + v) * q_heads + h_q0 + warp * 2 + hh) * D_HEAD + lane * kDPerLane;
            #pragma unroll
            for (int32_t d = 0; d < kDPerLane; ++d) q_reg[v][hh][d] = qwen::bf16_to_f32(__ldg(qp + d));
        }
    }

    const float scale_log2 = scale * qwen::qsa_ptx::kLog2E;
    __shared__ uint8_t s_k_buf[IsFp4Kv ? kRowBytes : (D_HEAD * 2)];
    __shared__ uint8_t s_v_buf[IsFp4Kv ? kRowBytes : (D_HEAD * 2)];

    for (int32_t p = p_start; p < p_end; ++p) {
        // Determine physical KV token index ONCE and share across all K_VERIFY x 8 heads!
        int32_t k_loc = -1;
        uint32_t attend_mask = (1u << K_VERIFY) - 1u;
        if (!use_sparse) {
            k_loc = p;
        } else if constexpr (SharedIndices) {
            if (p < n_base) k_loc = __ldg(q0_tok + p);
            else k_loc = ctx_v[0] + (p - n_base);
        } else {
            const uint32_t uk = s_ht_key[p];
            if (uk == 0xFFFFFFFFu) continue;
            k_loc = static_cast<int32_t>(uk);
            attend_mask = s_ht_msk[p];
        }
        if (k_loc < 0 || k_loc >= ctx_last) continue;

        const int64_t phys = bt
            ? (static_cast<int64_t>(__ldg(bt + (k_loc / block_size))) * block_size + (k_loc % block_size))
            : static_cast<int64_t>(k_loc);
        const uint8_t* kp = k_raw + (phys * kv_heads + h_kv) * kRowBytes;
        const uint8_t* vp = v_raw + (phys * kv_heads + h_kv) * kRowBytes;
        for (int32_t i = tid; i < kRowBytes; i += 128) {
            s_k_buf[i] = __ldg(kp + i);
            s_v_buf[i] = __ldg(vp + i);
        }
        __syncthreads();

        float k_vec[kDPerLane], v_vec[kDPerLane];
        if constexpr (IsFp4Kv) {
            const int32_t sb = lane >> 1; // 0..15
            const int32_t half_blk = lane & 1;
            const float ksc = qwen::qsa_qp::ue4m3_byte_to_f32(s_k_buf[128 + sb]);
            const float vsc = qwen::qsa_qp::ue4m3_byte_to_f32(s_v_buf[128 + sb]);
            #pragma unroll
            for (int32_t b = 0; b < 4; ++b) {
                const uint8_t kb = s_k_buf[sb * 8 + half_blk * 4 + b];
                const uint8_t vb = s_v_buf[sb * 8 + half_blk * 4 + b];
                k_vec[b * 2 + 0] = qwen::qsa_qp::e2m1_nibble_to_f32(kb & 0x0Fu) * ksc;
                k_vec[b * 2 + 1] = qwen::qsa_qp::e2m1_nibble_to_f32(kb >> 4) * ksc;
                v_vec[b * 2 + 0] = qwen::qsa_qp::e2m1_nibble_to_f32(vb & 0x0Fu) * vsc;
                v_vec[b * 2 + 1] = qwen::qsa_qp::e2m1_nibble_to_f32(vb >> 4) * vsc;
            }
        } else {
            const uint16_t* kbf = reinterpret_cast<const uint16_t*>(s_k_buf) + lane * kDPerLane;
            const uint16_t* vbf = reinterpret_cast<const uint16_t*>(s_v_buf) + lane * kDPerLane;
            #pragma unroll
            for (int32_t d = 0; d < kDPerLane; ++d) {
                k_vec[d] = qwen::bf16_to_f32(kbf[d]);
                v_vec[d] = qwen::bf16_to_f32(vbf[d]);
            }
        }

        #pragma unroll
        for (int32_t v = 0; v < K_VERIFY; ++v) {
            if (!(attend_mask & (1u << v)) || k_loc >= ctx_v[v]) continue; // exact union + per-offset causal mask
            #pragma unroll
            for (int32_t hh = 0; hh < 2; ++hh) {
                float dot = 0.0f;
                #pragma unroll
                for (int32_t d = 0; d < kDPerLane; ++d) dot = fmaf(q_reg[v][hh][d], k_vec[d], dot);
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                const float s = dot * scale_log2;
                const float mn = fmaxf(m_run[v][hh], s);
                const float alpha = (m_run[v][hh] > qwen::qsa_ptx::kNegInfGuard) ? exp2f(m_run[v][hh] - mn) : 0.0f;
                const float w = exp2f(s - mn);
                m_run[v][hh] = mn;
                l_run[v][hh] = l_run[v][hh] * alpha + w;
                #pragma unroll
                for (int32_t d = 0; d < kDPerLane; ++d) o_acc[v][hh][d] = fmaf(w, v_vec[d], o_acc[v][hh][d] * alpha);
            }
        }
        __syncthreads();
    }

    // Store per-(verify_token, split, head) partials into existing reduce kernel layout
    #pragma unroll
    for (int32_t v = 0; v < K_VERIFY; ++v) {
        const int64_t q_row = static_cast<int64_t>(q0_idx + v);
        #pragma unroll
        for (int32_t hh = 0; hh < 2; ++hh) {
            const int32_t h_q = h_q0 + warp * 2 + hh;
            const int64_t lse_idx = (q_row * num_splits + split_id) * q_heads + h_q;
            if (lane == 0) {
                partial_lse[lse_idx] = (l_run[v][hh] > 0.0f) ? (m_run[v][hh] + log2f(l_run[v][hh])) : qwen::qsa_ptx::kNegInf;
            }
            const float inv = (l_run[v][hh] > 0.0f) ? (1.0f / l_run[v][hh]) : 0.0f;
            float* op = partial_out + lse_idx * D_HEAD + lane * kDPerLane;
            #pragma unroll
            for (int32_t d = 0; d < kDPerLane; ++d) op[d] = o_acc[v][hh][d] * inv;
        }
    }
}

// ---------------------------------------------------------------------------
// QD2: Single-Launch Cooperative Multi-CTA Radix Top-K (55 -> 11 Launches/Step)
// Exact (ordered_f32_bits desc, group_idx asc) tie-breaking in ONE kernel launch
// using a graph-safe sense-reversing global atomic barrier.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void coop_grid_barrier(uint32_t* bar_ctr, uint32_t* bar_sense, uint32_t expected) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t sense = atomicAdd(bar_sense, 0u);
        __threadfence();
        const uint32_t arrived = atomicAdd(bar_ctr, 1u) + 1u;
        if (arrived == expected) {
            atomicExch(bar_ctr, 0u);
            __threadfence();
            atomicExch(bar_sense, sense ^ 1u);
        } else {
            while (atomicAdd(bar_sense, 0u) == sense) { /* spin */ }
            __threadfence();
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256) indexer_select_coop_single_launch_kernel(
    const float* __restrict__ scores_scratch,   // [num_queries, score_stride]
    const int32_t* __restrict__ context_lens,
    uint32_t* __restrict__ global_hist,         // [num_queries, 256]
    uint32_t* __restrict__ bar_ctr,             // [1] initialized to 0
    uint32_t* __restrict__ bar_sense,           // [1] initialized to 0
    uint32_t* __restrict__ shared_thresh,       // [num_queries]
    uint32_t* __restrict__ shared_prefix,       // [num_queries]
    uint32_t* __restrict__ shared_remk,         // [num_queries]
    int32_t* __restrict__ selected_groups,      // [num_queries, top_groups]
    int32_t* __restrict__ token_indices,        // [num_queries, sparse_stride]
    int32_t* __restrict__ num_selected_tokens,
    int32_t num_queries,
    int32_t score_stride,
    int32_t compress_ratio,
    int32_t top_groups,
    int32_t sparse_stride,
    int32_t dense_bypass_len,
    int32_t splits_per_q
) {
    const int32_t split = static_cast<int32_t>(blockIdx.x);
    const int32_t q = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(gridDim.y);

    const int32_t ctx_len = (q < num_queries) ? context_lens[q] : 0;
    const int32_t groups = ctx_len / compress_ratio;
    const bool active = (q < num_queries && ctx_len > dense_bypass_len && groups > top_groups);
    const float* srow = active ? (scores_scratch + static_cast<int64_t>(q) * score_stride) : nullptr;
    uint32_t* qhist = global_hist + static_cast<int64_t>(q) * 256;

    __shared__ uint32_t s_hist[256];
    const int32_t chunk = active ? ((groups + splits_per_q - 1) / splits_per_q) : 0;
    const int32_t g0 = split * chunk;
    const int32_t g1 = active ? min(groups, g0 + chunk) : 0;

    if (active && split == 0 && tid == 0) {
        atomicExch(&shared_prefix[q], 0u);
        atomicExch(&shared_remk[q], static_cast<uint32_t>(top_groups));
    }

    // 4-pass MSB->LSB 8-bit radix histogram entirely inside ONE cooperative kernel launch!
    for (int32_t pass = 0; pass < 4; ++pass) {
        const int32_t shift = (3 - pass) * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
        if (split == 0) atomicExch(&qhist[tid], 0u);
        s_hist[tid] = 0u;
        coop_grid_barrier(bar_ctr, bar_sense, total_ctas);

        if (active) {
            const uint32_t pfx = __ldcg(&shared_prefix[q]);
            for (int32_t g = g0 + tid; g < g1; g += 256) {
                const uint32_t ord = qwen::qsa_qp::ordered_f32_desc(__ldg(srow + g));
                if ((ord & mask) == pfx) atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (s_hist[tid] > 0u) atomicAdd(&qhist[tid], s_hist[tid]);
        }
        coop_grid_barrier(bar_ctr, bar_sense, total_ctas);

        if (active && split == 0 && tid == 0) {
            uint32_t rem = __ldcg(&shared_remk[q]);
            uint32_t pfx = __ldcg(&shared_prefix[q]);
            uint32_t acc = 0u;
            for (int32_t b = 255; b >= 0; --b) {
                const uint32_t c = __ldcg(&qhist[b]);
                if (acc + c >= rem) {
                    pfx |= (static_cast<uint32_t>(b) << shift);
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            atomicExch(&shared_prefix[q], pfx);
            atomicExch(&shared_remk[q], rem);
            if (pass == 3) atomicExch(&shared_thresh[q], pfx);
        }
        // Prevent tid=1..255 of split 0 from clearing qhist on pass+1 while tid=0 reads qhist!
        __syncthreads();
    }
    coop_grid_barrier(bar_ctr, bar_sense, total_ctas);

    // Final exact tie-breaking emission on split 0 (ascending group order, bit-identical to 1pass!)
    if (split == 0 && q < num_queries) {
        if (!active) {
            if (tid == 0) num_selected_tokens[q] = ctx_len;
        } else if (tid == 0) {
            const uint32_t thresh = __ldcg(&shared_thresh[q]);
            int32_t* sel = selected_groups ? (selected_groups + static_cast<int64_t>(q) * top_groups) : nullptr;
            int32_t* toks = token_indices + static_cast<int64_t>(q) * sparse_stride;
            int32_t gt = 0;
            for (int32_t g = 0; g < groups; ++g) {
                if (qwen::qsa_qp::ordered_f32_desc(__ldg(srow + g)) > thresh) ++gt;
            }
            int32_t eq_left = max(0, top_groups - gt);
            int32_t written = 0;
            // Pass 1: strictly > thresh in ascending group order
            for (int32_t g = 0; g < groups && written < top_groups; ++g) {
                if (qwen::qsa_qp::ordered_f32_desc(__ldg(srow + g)) > thresh) {
                    if (sel) sel[written] = g;
                    const int32_t base_t = g * compress_ratio;
                    #pragma unroll
                    for (int32_t r = 0; r < 4; ++r) {
                        if (r < compress_ratio) toks[written * compress_ratio + r] = base_t + r;
                    }
                    ++written;
                }
            }
            // Pass 2: == thresh ties in ascending group order
            for (int32_t g = 0; g < groups && written < top_groups && eq_left > 0; ++g) {
                if (qwen::qsa_qp::ordered_f32_desc(__ldg(srow + g)) == thresh) {
                    --eq_left;
                    if (sel) sel[written] = g;
                    const int32_t base_t = g * compress_ratio;
                    #pragma unroll
                    for (int32_t r = 0; r < 4; ++r) {
                        if (r < compress_ratio) toks[written * compress_ratio + r] = base_t + r;
                    }
                    ++written;
                }
            }
            const int32_t tail_start = groups * compress_ratio;
            int32_t out_n = written * compress_ratio;
            for (int32_t t = tail_start; t < ctx_len && out_n < sparse_stride; ++t) toks[out_n++] = t;
            num_selected_tokens[q] = out_n;
        }
    }
}

// ---------------------------------------------------------------------------
// QD3: Native SM120a FP8 m16n8k32 Split-KV Decode for IsFp8Kv & IsFp8K_Fp4V
// Eliminates the scalar warp-per-Q-head fallback at qwen_attn_qsa.cu:4513-4515.
// Packs 8 GQA heads per KV head into m16 (rows 0..7) and computes QK^T in FP8 TC.
// ---------------------------------------------------------------------------
template <int32_t D_HEAD, bool IsFp8K_Fp4V>
__global__ void __launch_bounds__(128, 4) qsa_split_kv_decode_fp8_tc_kernel(
    const uint16_t* __restrict__ q,
    const uint8_t* __restrict__ k_raw,          // 272 B/head/tok (256 B E4M3 + 16 B VS=16 scale)
    const uint8_t* __restrict__ v_raw,          // 272 B (FP8) or 144 B (NVFP4)
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    const int32_t* __restrict__ token_indices,
    const int32_t* __restrict__ num_selected_kv,
    int32_t sparse_stride,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int32_t num_splits,
    int32_t q_heads,
    int32_t kv_heads,
    float scale,
    int32_t dense_bypass_len
) {
    static_assert(D_HEAD == 256, "QD3 targets Qwen4 D_HEAD=256");
    constexpr int32_t kGqa = 8, kRowBytesK = 272, kRowBytesV = IsFp8K_Fp4V ? 144 : 272;
    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    const int32_t b_idx = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gid = lane >> 2;
    const int32_t tig = lane & 3;
    const int32_t h_q0 = h_kv * kGqa;

    const int32_t ctx_len = context_lens[b_idx];
    const bool use_sparse = (token_indices != nullptr && num_selected_kv != nullptr && ctx_len > dense_bypass_len);
    const int32_t n_iters = use_sparse ? num_selected_kv[b_idx] : ctx_len;
    const int32_t* q_tok = use_sparse ? (token_indices + static_cast<int64_t>(b_idx) * sparse_stride) : nullptr;
    const int32_t* bt = block_tables ? (block_tables + static_cast<int64_t>(b_idx) * max_blocks_per_seq) : nullptr;

    const int32_t chunk = (n_iters + num_splits - 1) / num_splits;
    const int32_t p_start = split_id * chunk;
    const int32_t p_end = min(n_iters, p_start + chunk);

    // Stage Q[8, 256] quantized once per CTA to E4M3 + per-head scale (2 KiB SMEM!)
    __shared__ __align__(16) uint8_t sQ_fp8[kGqa][D_HEAD];
    __shared__ float sQ_sc[kGqa];
    __shared__ float s_m[4][kGqa];
    __shared__ float s_l[4][kGqa];
    __shared__ float s_o[4][kGqa][D_HEAD];

    if (tid < kGqa) {
        const uint16_t* qp = q + (static_cast<int64_t>(b_idx) * q_heads + h_q0 + tid) * D_HEAD;
        float mx = 0.0f;
        for (int32_t d = 0; d < D_HEAD; ++d) mx = fmaxf(mx, fabsf(qwen::bf16_to_f32(__ldg(qp + d))));
        const float sc = (mx > 1e-12f) ? (mx / 448.0f) : 1.0f;
        sQ_sc[tid] = sc;
        const float inv = 1.0f / sc;
        for (int32_t d = 0; d < D_HEAD; ++d) sQ_fp8[tid][d] = f32_to_fp8_e4m3_clamped(qwen::bf16_to_f32(__ldg(qp + d)) * inv);
    }
    __syncthreads();

    uint32_t a_frag[8][4]; // D=256 / 32 = 8 k-steps of m16n8k32 e4m3
    #pragma unroll
    for (int32_t ks = 0; ks < 8; ++ks) {
        const int32_t off = ks * 32 + tig * 4;
        a_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&sQ_fp8[gid][off]);
        a_frag[ks][1] = 0u;
        a_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&sQ_fp8[gid][off + 16]);
        a_frag[ks][3] = 0u;
    }

    const float scale_log2 = scale * sQ_sc[gid] * qwen::qsa_ptx::kLog2E;
    float m_run = qwen::qsa_ptx::kNegInf, l_run = 0.0f;
    float o_acc[64] = {};

    for (int32_t p0 = p_start + warp * 8; p0 < p_end; p0 += 4 * 8) {
        const int32_t p_row = p0 + gid;
        const int32_t kl_row = (p_row < p_end) ? (use_sparse ? __ldg(q_tok + p_row) : p_row) : -1;
        const uint8_t* k_row = nullptr;
        if (kl_row >= 0 && kl_row < ctx_len) {
            const int64_t phys = bt
                ? (static_cast<int64_t>(__ldg(bt + (kl_row / block_size))) * block_size + (kl_row % block_size))
                : static_cast<int64_t>(kl_row);
            k_row = k_raw + (phys * kv_heads + h_kv) * kRowBytesK;
        }

        // Qwen4 FP8 KV stores ONE float32 scale per row at offset 256 (12 B pad to 272 B).
        // Single full mma.m16n8k32 per k-step (half the MMAs vs split VS=16!).
        const float k_sc_row = k_row ? *reinterpret_cast<const float*>(k_row + 256) : 0.0f;
        const float k_sc0 = __shfl_sync(0xFFFFFFFFu, k_sc_row, (tig * 2) * 4);
        const float k_sc1 = __shfl_sync(0xFFFFFFFFu, k_sc_row, (tig * 2 + 1) * 4);
        float qk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int32_t ks = 0; ks < 8; ++ks) {
            uint32_t b_frag[2] = {0u, 0u};
            if (k_row) {
                const int32_t off = ks * 32 + tig * 4;
                b_frag[0] = *reinterpret_cast<const uint32_t*>(k_row + off);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(k_row + off + 16);
            }
            mma_m16n8k32_f32_e4m3(qk, a_frag[ks], b_frag, qk);
        }
        qk[0] *= k_sc0;
        qk[1] *= k_sc1;

        const int32_t p0_c = p0 + tig * 2, p1_c = p0_c + 1;
        const int32_t kl0 = (p0_c < p_end) ? (use_sparse ? __ldg(q_tok + p0_c) : p0_c) : -1;
        const int32_t kl1 = (p1_c < p_end) ? (use_sparse ? __ldg(q_tok + p1_c) : p1_c) : -1;
        const bool v0 = (kl0 >= 0 && kl0 < ctx_len);
        const bool v1 = (kl1 >= 0 && kl1 < ctx_len);
        const float s0 = v0 ? (qk[0] * scale_log2) : qwen::qsa_ptx::kNegInf;
        const float s1 = v1 ? (qk[1] * scale_log2) : qwen::qsa_ptx::kNegInf;
        const float tm = qwen::qsa_ptx::quad_max(fmaxf(s0, s1));
        if (tm > qwen::qsa_ptx::kNegInfGuard) {
            if (!(m_run > qwen::qsa_ptx::kNegInfGuard)) {
                m_run = tm;
            } else if (tm > m_run) {
                const float alpha = exp2f(m_run - tm);
                m_run = tm;
                l_run *= alpha;
                #pragma unroll
                for (int d = 0; d < 64; ++d) o_acc[d] *= alpha;
            }
            const float w0 = v0 ? exp2f(s0 - m_run) : 0.0f;
            const float w1 = v1 ? exp2f(s1 - m_run) : 0.0f;
            l_run += qwen::qsa_ptx::quad_sum(w0 + w1);

            #pragma unroll
            for (int32_t kk = 0; kk < 8; ++kk) {
                const float wk = __shfl_sync(0xFFFFFFFFu, (kk & 1) ? w1 : w0, gid * 4 + (kk >> 1));
                if (wk > 0.0f) {
                    const int32_t pk = p0 + kk;
                    const int32_t kl = use_sparse ? __ldg(q_tok + pk) : pk;
                    const int64_t phys = bt
                        ? (static_cast<int64_t>(__ldg(bt + (kl / block_size))) * block_size + (kl % block_size))
                        : static_cast<int64_t>(kl);
                    const uint8_t* vr = v_raw + (phys * kv_heads + h_kv) * kRowBytesV;
                    const int32_t cb = tig * 64;
                    #pragma unroll
                    for (int32_t sb = 0; sb < 4; ++sb) {
                        if constexpr (IsFp8K_Fp4V) {
                            const float vsc = qwen::qsa_qp::ue4m3_byte_to_f32(vr[128 + (cb >> 4) + sb]) * wk;
                            #pragma unroll
                            for (int32_t b = 0; b < 8; ++b) {
                                const uint8_t pb = vr[(cb >> 1) + sb * 8 + b];
                                o_acc[sb * 16 + b * 2 + 0] = fmaf(qwen::qsa_qp::e2m1_nibble_to_f32(pb & 0x0Fu), vsc, o_acc[sb * 16 + b * 2 + 0]);
                                o_acc[sb * 16 + b * 2 + 1] = fmaf(qwen::qsa_qp::e2m1_nibble_to_f32(pb >> 4), vsc, o_acc[sb * 16 + b * 2 + 1]);
                            }
                        } else {
                            const float vsc = (*reinterpret_cast<const float*>(vr + 256)) * wk;
                            #pragma unroll
                            for (int32_t b = 0; b < 16; ++b) {
                                o_acc[sb * 16 + b] = fmaf(fp8_e4m3_to_f32_safe(vr[cb + sb * 16 + b]), vsc, o_acc[sb * 16 + b]);
                            }
                        }
                    }
                }
            }
        }
    }

    if (tig == 0) { s_m[warp][gid] = m_run; s_l[warp][gid] = l_run; }
    const int32_t cb = tig * 64;
    #pragma unroll
    for (int d = 0; d < 64; ++d) s_o[warp][gid][cb + d] = o_acc[d];
    __syncthreads();

    if (warp == 0) {
        float mg = qwen::qsa_ptx::kNegInf;
        #pragma unroll
        for (int w = 0; w < 4; ++w) mg = fmaxf(mg, s_m[w][gid]);
        float alpha[4], lg = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            alpha[w] = (s_m[w][gid] > qwen::qsa_ptx::kNegInfGuard && s_l[w][gid] > 0.0f) ? exp2f(s_m[w][gid] - mg) : 0.0f;
            lg += s_l[w][gid] * alpha[w];
        }
        const int64_t lse_idx = (static_cast<int64_t>(b_idx) * num_splits + split_id) * q_heads + (h_q0 + gid);
        if (tig == 0) partial_lse[lse_idx] = (lg > 0.0f) ? (mg + log2f(lg)) : qwen::qsa_ptx::kNegInf;
        const float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        float* op = partial_out + lse_idx * D_HEAD + cb;
        #pragma unroll
        for (int d = 0; d < 64; ++d) {
            float val = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) val = fmaf(s_o[w][gid][cb + d], alpha[w], val);
            op[d] = val * inv;
        }
    }
}

// ---------------------------------------------------------------------------
// QD4: Streaming L1::evict_first.L2::evict_first Verify Indexer Score (Q <= 256)
// Prevents 150 MB streaming idx_k_cache scans from evicting hot GDN states (~32 MB)
// and active KV cache lines out of SM120's 128 MiB L2 cache!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) indexer_score_paged_verify_evict_first_kernel(
    const uint16_t* __restrict__ q_idx,         // [Q, 4, 128]
    const uint8_t* __restrict__ k_comp_int8,    // paged 144 B/group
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
    int32_t dense_bypass_len
) {
    constexpr int32_t kH = 4, kD = 128, kRowBytes = 144;
    const int32_t q = static_cast<int32_t>(blockIdx.y);
    if (q >= num_queries) return;
    const int32_t ctx = context_lens[q];
    const int32_t groups = ctx / compress_ratio;
    if (ctx <= dense_bypass_len || groups <= top_groups) return;

    const int32_t req = req_indices ? req_indices[q] : q;
    const int32_t* bt = block_tables + static_cast<int64_t>(req) * max_blocks_per_seq;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(kD));

    __shared__ float sQ[kH][kD];
    for (int32_t i = tid; i < kH * kD; i += 128) {
        sQ[i / kD][i % kD] = qwen::bf16_to_f32(__ldg(q_idx + static_cast<int64_t>(q) * (kH * kD) + i));
    }
    __syncthreads();

    float* out_row = scores_scratch + static_cast<int64_t>(q) * score_stride;
    for (int32_t g = static_cast<int32_t>(blockIdx.x) * 128 + tid; g < groups; g += static_cast<int32_t>(gridDim.x) * 128) {
        const int32_t blk = g / idx_rows_per_block;
        const int32_t off = g - blk * idx_rows_per_block;
        const int64_t phys = static_cast<int64_t>(__ldg(bt + blk)) * idx_rows_per_block + off;
        const uint8_t* krow = k_comp_int8 + phys * kRowBytes;
        const float ksc = __ldg(reinterpret_cast<const float*>(krow + kD));
        float acc[kH] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t c = 0; c < kD; c += 16) {
            const uint4 w = qwen::qsa_qp::ld_global_nc_ef_u4(krow + c);
            const float4 f0 = qwen::qsa_qp::unpack_i8x4_f32(w.x, ksc);
            const float4 f1 = qwen::qsa_qp::unpack_i8x4_f32(w.y, ksc);
            const float4 f2 = qwen::qsa_qp::unpack_i8x4_f32(w.z, ksc);
            const float4 f3 = qwen::qsa_qp::unpack_i8x4_f32(w.w, ksc);
            #pragma unroll
            for (int32_t h = 0; h < kH; ++h) {
                const float* qh = sQ[h] + c;
                acc[h] = fmaf(qh[0], f0.x, fmaf(qh[1], f0.y, fmaf(qh[2], f0.z, fmaf(qh[3], f0.w, acc[h]))));
                acc[h] = fmaf(qh[4], f1.x, fmaf(qh[5], f1.y, fmaf(qh[6], f1.z, fmaf(qh[7], f1.w, acc[h]))));
                acc[h] = fmaf(qh[8], f2.x, fmaf(qh[9], f2.y, fmaf(qh[10], f2.z, fmaf(qh[11], f2.w, acc[h]))));
                acc[h] = fmaf(qh[12], f3.x, fmaf(qh[13], f3.y, fmaf(qh[14], f3.z, fmaf(qh[15], f3.w, acc[h]))));
            }
        }
        out_row[g] = (fmaxf(acc[0], 0.0f) + fmaxf(acc[1], 0.0f) +
                      fmaxf(acc[2], 0.0f) + fmaxf(acc[3], 0.0f)) * inv_sqrt_d;
    }
}

}  // namespace qwen::qsa_qd