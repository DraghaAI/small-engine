// QD1a: Multi-query (K+1=3) shared-KV split-KV target verify microbenchmark
// Compares qsa_split_kv_verify_multiq_kernel<256, 3, true> vs 3x single-query qsa_split_kv_decode_tc_kernel.
// Build:
//   nvcc -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr -I csrc/cuda_shims \
//        -gencode=arch=compute_120a,code=sm_120a -Xptxas=-v \
//        -o build/sm120_qsa_verify_splitkv_bench benches/sm120_qsa_verify_splitkv_bench.cu
#include "qsa_qd_kernels.cuh"
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>

static float bench_ms(auto&& fn, int w = 5, int it = 30) {
    for (int i = 0; i < w; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s); for (int i = 0; i < it; ++i) fn(); cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0.0f; cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / float(it);
}

int main() {
    constexpr int32_t D = 256, QH = 16, KVH = 2, KV = 3, KSEL = 2048, BLK = 16, RB = 144;
    for (int32_t B : {1, 4, 16}) {
        const int32_t total_q = B * KV;
        const int32_t nblk = (KSEL + BLK - 1) / BLK + 2;
        const int32_t splits = std::max(1, std::min(32, 256 / (B * KVH)));
        std::vector<uint16_t> hq(size_t(total_q) * QH * D);
        std::vector<uint8_t> hk(size_t(B) * nblk * BLK * KVH * RB, 0x38);
        std::vector<int32_t> hctx(total_q), hbt(B * nblk), hidx(total_q * KSEL), hns(total_q, KSEL);
        for (int b = 0; b < B; ++b) {
            for (int v = 0; v < KV; ++v) {
                hctx[b * KV + v] = KSEL + v + 1;
                for (int i = 0; i < KSEL; ++i) hidx[(b * KV + v) * KSEL + i] = i;
            }
            for (int i = 0; i < nblk; ++i) hbt[b * nblk + i] = b * nblk + i;
        }
        for (size_t i = 0; i < hq.size(); ++i) {
            __nv_bfloat16 bf = __float2bfloat16(float(int((i * 11 + 3) % 19) - 9) * 0.05f);
            hq[i] = *reinterpret_cast<uint16_t*>(&bf);
        }
        uint16_t *dq; uint8_t *dk, *dv; int32_t *dctx, *dbt, *didx, *dns; float *dpo, *dpl;
        cudaMalloc(&dq, hq.size() * 2);
        cudaMalloc(&dk, hk.size()); cudaMalloc(&dv, hk.size());
        cudaMalloc(&dctx, hctx.size() * 4); cudaMalloc(&dbt, hbt.size() * 4);
        cudaMalloc(&didx, hidx.size() * 4); cudaMalloc(&dns, hns.size() * 4);
        cudaMalloc(&dpo, size_t(total_q) * splits * QH * D * 4);
        cudaMalloc(&dpl, size_t(total_q) * splits * QH * 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hk.data(), hk.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dctx, hctx.data(), hctx.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dbt, hbt.data(), hbt.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(didx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dns, hns.data(), hns.size() * 4, cudaMemcpyHostToDevice);
        float ms = bench_ms([&]{
            qwen::qsa_qd::qsa_split_kv_verify_multiq_kernel<D, KV, true><<<dim3(splits, KVH, B), 128>>>(
                dq, dk, dv, dctx, dbt, nblk, BLK, didx, dns, KSEL, dpo, dpl, splits, QH, KVH, 1.0f / 16.0f, 2048);
        });
        std::printf("QD1a multiq B=%2d K_VERIFY=%d splits=%2d K_sel=%d: %.4f ms\n", B, KV, splits, KSEL, ms);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dctx); cudaFree(dbt);
        cudaFree(didx); cudaFree(dns); cudaFree(dpo); cudaFree(dpl);
    }
    return 0;
}