// Direct 425K W4 shape microbenchmark for P2c fixed strip_topk AND QP2 fused score+strip+merge vs score+1pass.
// Build: nvcc -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr -gencode=arch=compute_120a,code=sm_120a -I csrc/cuda_shims \
//        -o build/sm120_p2c_strip_bench benches/sm120_p2c_strip_bench.cu
#include "qsa_indexer.cuh"
#include "qsa_qp_kernels.cuh"
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <vector>

static float bench_ms(auto&& fn, int w = 5, int it = 20) {
    for (int i = 0; i < w; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s); for (int i = 0; i < it; ++i) fn(); cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0.f; cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / float(it);
}

int main() {
    // Realistic W4 425K ReLU-sparse indexer scores: compress_ratio=4 -> ~106,240 groups/query, ~70% zeros!
    constexpr int32_t kCompress = 4;
    constexpr int32_t kTopGroups = 512; // 2048 tokens
    constexpr int32_t kSparseStride = kTopGroups * kCompress;
    constexpr int32_t kScoreStride = 106496; // multiple of 8192 -> 13 strips
    constexpr int32_t kBypass = 2048;
    constexpr int32_t kIdxH = 4, kIdxD = 128, kRowBytes = 144, kRowsPerBlk = 16;
    constexpr int32_t kNumStripsP2c = (kScoreStride + qwen::qsa::kStripTopKSize - 1) / qwen::qsa::kStripTopKSize;
    constexpr int32_t kNumStripsQp2 = (kScoreStride + qwen::qsa_qp::kFusedStripWidth - 1) / qwen::qsa_qp::kFusedStripWidth;
    constexpr int32_t kMaxBlks = (kScoreStride + kRowsPerBlk - 1) / kRowsPerBlk;

    for (int32_t Q : {1, 64, 128}) {
        std::vector<float> h_sc(size_t(Q) * kScoreStride, 0.f);
        for (size_t i = 0; i < h_sc.size(); ++i) {
            if ((i * 2654435761u) % 10u >= 7u) h_sc[i] = float((i * 131u) % 1000u) * 0.01f;
        }
        std::vector<int32_t> h_ctx(Q, 425000);
        std::vector<int32_t> h_req(Q, 0);
        std::vector<int32_t> h_bt(kMaxBlks);
        for (int32_t b = 0; b < kMaxBlks; ++b) h_bt[b] = b;
        std::vector<uint16_t> h_q(size_t(Q) * kIdxH * kIdxD);
        for (size_t i = 0; i < h_q.size(); ++i) {
            __nv_bfloat16 bf = __float2bfloat16(float(int((i * 7 + 3) % 17) - 8) * 0.1f);
            h_q[i] = *reinterpret_cast<uint16_t*>(&bf);
        }
        std::vector<uint8_t> h_k(size_t(kMaxBlks) * kRowsPerBlk * kRowBytes, 0);
        for (int32_t g = 0; g < kScoreStride; ++g) {
            uint8_t* r = &h_k[size_t(g) * kRowBytes];
            for (int32_t d = 0; d < kIdxD; ++d) r[d] = uint8_t(int8_t(((g + d) % 31) - 15));
            const float sc = 0.05f;
            std::memcpy(r + kIdxD, &sc, 4);
        }

        float* d_sc; int32_t *d_ctx, *d_sg, *d_ti, *d_ns, *d_req, *d_bt;
        uint16_t* d_q; uint8_t* d_k;
        qwen::qsa::StripCand *d_cand_p2c, *d_cand_qp2;
        cudaMalloc(&d_sc, h_sc.size() * 4);
        cudaMalloc(&d_ctx, Q * 4);
        cudaMalloc(&d_req, Q * 4);
        cudaMalloc(&d_bt, kMaxBlks * 4);
        cudaMalloc(&d_q, h_q.size() * 2);
        cudaMalloc(&d_k, h_k.size());
        cudaMalloc(&d_sg, size_t(Q) * kTopGroups * 4);
        cudaMalloc(&d_ti, size_t(Q) * kSparseStride * 4);
        cudaMalloc(&d_ns, Q * 4);
        cudaMalloc(&d_cand_p2c, size_t(Q) * kNumStripsP2c * kTopGroups * sizeof(qwen::qsa::StripCand));
        cudaMalloc(&d_cand_qp2, size_t(Q) * kNumStripsQp2 * kTopGroups * sizeof(qwen::qsa::StripCand));
        cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ctx, h_ctx.data(), Q * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_req, h_req.data(), Q * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bt, h_bt.data(), kMaxBlks * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice);

        float m_1p = bench_ms([&]{
            qwen::qsa::indexer_select_batched_1pass_kernel<<<Q, 256>>>(
                d_sc, d_ctx, d_sg, d_ti, d_ns, kScoreStride, kCompress, kTopGroups, kSparseStride, kBypass);
        });
        float m_st = bench_ms([&]{
            qwen::qsa::indexer_strip_topk_partial_kernel<<<dim3(Q, kNumStripsP2c), 256>>>(
                d_sc, d_ctx, d_cand_p2c, kScoreStride, kCompress, kTopGroups, kBypass, kNumStripsP2c);
            qwen::qsa::indexer_strip_topk_merge_kernel<<<Q, 256>>>(
                d_cand_p2c, d_ctx, d_sg, d_ti, d_ns, kCompress, kTopGroups, kSparseStride, kBypass, kNumStripsP2c);
        });

        // End-to-end separate score+1pass vs QP2 fused score+strip+merge (zero scores_scratch DRAM!)
        const int32_t score_gx = (Q == 1) ? 256 : 64;
        float m_sep_e2e = bench_ms([&]{
            qwen::qsa::indexer_score_paged_warp_kernel<true, true><<<dim3(score_gx, Q), 128>>>(
                d_q, reinterpret_cast<const uint16_t*>(d_k), d_bt, kMaxBlks, kRowsPerBlk,
                d_req, d_ctx, d_sc, Q, kScoreStride, kIdxH, kIdxD, kCompress, kTopGroups, kBypass);
            qwen::qsa::indexer_select_batched_1pass_kernel<<<Q, 256>>>(
                d_sc, d_ctx, d_sg, d_ti, d_ns, kScoreStride, kCompress, kTopGroups, kSparseStride, kBypass);
        });
        float m_qp2_e2e = bench_ms([&]{
            qwen::qsa_qp::indexer_score_fused_strip_topk_kernel<true><<<dim3(Q, kNumStripsQp2), 256>>>(
                d_q, d_k, d_bt, kMaxBlks, kRowsPerBlk,
                d_req, d_ctx, d_cand_qp2, Q, kNumStripsQp2, kCompress, kTopGroups, kBypass, true);
            qwen::qsa::indexer_strip_topk_merge_kernel<<<Q, 256>>>(
                d_cand_qp2, d_ctx, d_sg, d_ti, d_ns, kCompress, kTopGroups, kSparseStride, kBypass, kNumStripsQp2);
        });

        const double gb = double(Q) * kScoreStride * 4.0 / 1e9;
        std::printf("P2c 425K Q=%3d (%.2f MB): 1pass=%.3fms (%.0fGB/s) | strip_fixed=%.3fms (%.0fGB/s) [%.2fx]\n",
            Q, gb * 1000.0, m_1p, gb / (m_1p * 1e-3), m_st, gb / (m_st * 1e-3), m_1p / m_st);
        std::printf("QP2 425K Q=%3d e2e:        score+1pass=%.3fms | fused_strip+merge=%.3fms [%.2fx]\n",
            Q, m_sep_e2e, m_qp2_e2e, m_sep_e2e / m_qp2_e2e);

        cudaFree(d_sc); cudaFree(d_ctx); cudaFree(d_req); cudaFree(d_bt);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_sg); cudaFree(d_ti); cudaFree(d_ns);
        cudaFree(d_cand_p2c); cudaFree(d_cand_qp2);
    }
    return 0;
}