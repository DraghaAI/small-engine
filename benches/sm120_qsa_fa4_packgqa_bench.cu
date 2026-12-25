// QP4: SM120a PackGQA (grid.y = kv_heads=2, 8 Q_pos x 8 GQA heads in BM=64)
// vs baseline qsa_fa4_prefill_kernel (grid.y = q_heads=16, 8x redundant KV load/dequant).
// Compares both correctness (max_abs, cos) and latency at 1K, 2K, 4K, 16K (dense-prefix D=256 FP4 KV).
// Build:
//   nvcc -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr -I csrc/cuda_shims \
//        -gencode=arch=compute_120a,code=sm_120a -Xptxas=-v \
//        -o build/sm120_qsa_fa4_packgqa_bench benches/sm120_qsa_fa4_packgqa_bench.cu

#include "qsa_indexer.cuh"
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>

static float bench_ms(auto&& fn, int w = 5, int it = 20) {
    for (int i = 0; i < w; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int i = 0; i < it; ++i) fn();
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    return ms / float(it);
}

int main() {
    constexpr int32_t D = 256, QH = 16, KVH = 2, BLK = 16;
    constexpr int32_t kRowBytes = (D >> 1) + (D >> 4); // 144 B/head/tok
    constexpr float scale = 1.0f / 16.0f;
    constexpr float tau = 4.0f;
    const float neg_inf = -INFINITY;

    int occ_base = 0, occ_sb = 0, occ_db = 0;
    constexpr size_t smem_base = qwen::qsa::qsa_fa4_prefill_smem_bytes<D>();
    constexpr size_t smem_sb = qwen::qsa::qsa_fa4_packgqa_smem_bytes<D, true>();
    constexpr size_t smem_db = qwen::qsa::qsa_fa4_packgqa_smem_bytes<D, false>();
    auto fn_base = qwen::qsa::qsa_fa4_prefill_kernel<D, true, true, false, false>;
    auto fn_sb = qwen::qsa::qsa_fa4_prefill_packgqa_kernel<D, true, true, false, false, true>;
    auto fn_db = qwen::qsa::qsa_fa4_prefill_packgqa_kernel<D, true, true, false, false, false>;
    cudaFuncSetAttribute(fn_base, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_base);
    cudaFuncSetAttribute(fn_sb, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sb);
    cudaFuncSetAttribute(fn_db, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_db);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_base, fn_base, 128, smem_base);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sb, fn_sb, 128, smem_sb);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_db, fn_db, 128, smem_db);
    std::printf("SMEM/occ (D=256 FP4): base=%zu B (%d CTA/SM), packgqa_sb=%zu B (%d CTA/SM), packgqa_db=%zu B (%d CTA/SM)\n",
                smem_base, occ_base, smem_sb, occ_sb, smem_db, occ_db);

    for (int32_t seq : {1024, 2048, 4096, 16384}) {
        const int32_t bypass = (seq <= 2048) ? seq : 2048;
        const int32_t nblk = (seq + BLK - 1) / BLK;
        std::vector<uint16_t> hq(size_t(seq) * QH * D), hg(size_t(seq) * QH * D);
        std::vector<uint8_t> hk(size_t(nblk) * BLK * KVH * kRowBytes);
        std::vector<uint8_t> hv(size_t(nblk) * BLK * KVH * kRowBytes);
        std::vector<int32_t> hbt(nblk), hcu_q = {0, seq}, hcu_kv = {seq};
        for (size_t i = 0; i < hq.size(); ++i) {
            __nv_bfloat16 b = __float2bfloat16(float(int((i * 17 + 3) % 29) - 14) * 0.05f);
            hq[i] = *reinterpret_cast<uint16_t*>(&b);
            __nv_bfloat16 g = __float2bfloat16(float(int((i * 7 + 1) % 19) - 9) * 0.1f);
            hg[i] = *reinterpret_cast<uint16_t*>(&g);
        }
        // Populate valid E2M1 nibbles + UE4M3 scales (0x38 = 1.0)
        for (size_t r = 0; r < size_t(nblk) * BLK * KVH; ++r) {
            uint8_t* rk = hk.data() + r * kRowBytes;
            uint8_t* rv = hv.data() + r * kRowBytes;
            for (int j = 0; j < D / 2; ++j) {
                rk[j] = uint8_t(((r + j * 3) & 0x07u) | ((((r * 5 + j) & 0x07u) << 4)));
                rv[j] = uint8_t(((r * 3 + j) & 0x07u) | ((((r + j * 7) & 0x07u) << 4)));
            }
            for (int s = 0; s < D / 16; ++s) {
                rk[D / 2 + s] = 0x38; // UE4M3 1.0
                rv[D / 2 + s] = 0x38;
            }
        }
        for (int i = 0; i < nblk; ++i) hbt[i] = i;

        uint16_t *dq, *dg, *do_base, *do_sb, *do_db;
        uint8_t *dk, *dv;
        int32_t *dbt, *dcu_q, *dcu_kv;
        cudaMalloc(&dq, hq.size() * 2);
        cudaMalloc(&dg, hg.size() * 2);
        cudaMalloc(&do_base, hq.size() * 2);
        cudaMalloc(&do_sb, hq.size() * 2);
        cudaMalloc(&do_db, hq.size() * 2);
        cudaMalloc(&dk, hk.size());
        cudaMalloc(&dv, hv.size());
        cudaMalloc(&dbt, hbt.size() * 4);
        cudaMalloc(&dcu_q, 8);
        cudaMalloc(&dcu_kv, 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dbt, hbt.data(), hbt.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dcu_q, hcu_q.data(), 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dcu_kv, hcu_kv.data(), 4, cudaMemcpyHostToDevice);
        cudaMemset(do_base, 0, hq.size() * 2);
        cudaMemset(do_sb, 0, hq.size() * 2);
        cudaMemset(do_db, 0, hq.size() * 2);

        const int32_t gx_base = std::max(1, std::min(256, (bypass + 63) / 64));
        const int32_t gx_pg = std::max(1, std::min(512, (bypass + 7) / 8));
        const dim3 grid_base(gx_base, QH, 1), grid_pg(gx_pg, KVH, 1), blk(128);

        float ms_base = bench_ms([&] {
            fn_base<<<grid_base, blk, smem_base>>>(dq, dk, dv, dg, do_base, dcu_q, dcu_kv, dbt, nblk, BLK,
                nullptr, nullptr, 0, 0, 1, QH, KVH, scale, tau, bypass, neg_inf);
        });
        float ms_sb = bench_ms([&] {
            fn_sb<<<grid_pg, blk, smem_sb>>>(dq, dk, dv, dg, do_sb, dcu_q, dcu_kv, dbt, nblk, BLK,
                nullptr, nullptr, 0, 0, 1, QH, KVH, scale, tau, bypass, neg_inf);
        });
        float ms_db = bench_ms([&] {
            fn_db<<<grid_pg, blk, smem_db>>>(dq, dk, dv, dg, do_db, dcu_q, dcu_kv, dbt, nblk, BLK,
                nullptr, nullptr, 0, 0, 1, QH, KVH, scale, tau, bypass, neg_inf);
        });

        const size_t check_elems = size_t(bypass) * QH * D;
        std::vector<uint16_t> ob(check_elems), os(check_elems), od(check_elems);
        cudaMemcpy(ob.data(), do_base, check_elems * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(os.data(), do_sb, check_elems * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(od.data(), do_db, check_elems * 2, cudaMemcpyDeviceToHost);
        float max_sb = 0.0f, max_db = 0.0f;
        int diffs_sb = 0, diffs_db = 0;
        for (size_t i = 0; i < check_elems; ++i) {
            if (ob[i] != os[i]) ++diffs_sb;
            if (ob[i] != od[i]) ++diffs_db;
            float fb = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&ob[i]));
            max_sb = std::max(max_sb, std::abs(fb - __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&os[i]))));
            max_db = std::max(max_db, std::abs(fb - __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&od[i]))));
        }
        std::printf("seq=%5d bypass=%4d: base=%.3f ms | sb=%.3f ms (%.2fx, diffs=%d max=%.5f) | db=%.3f ms (%.2fx, diffs=%d max=%.5f)\n",
                    seq, bypass, ms_base, ms_sb, ms_base / ms_sb, diffs_sb, max_sb, ms_db, ms_base / ms_db, diffs_db, max_db);

        cudaFree(dq); cudaFree(dg); cudaFree(do_base); cudaFree(do_sb); cudaFree(do_db);
        cudaFree(dk); cudaFree(dv); cudaFree(dbt); cudaFree(dcu_q); cudaFree(dcu_kv);
    }
    return 0;
}