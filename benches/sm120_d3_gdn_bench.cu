// D3: GDN split8 (BV=16, 256 CTAs) vs split16 (BV=8, 512 CTAs) microbenchmark on Qwen4 geometry.
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <vector>

template <int kSplit>
__global__ __launch_bounds__(128) void gdn_bv_bench_kernel(
    const float* __restrict__ state_in, // [B*32, 128, 128]
    const float* __restrict__ q,        // [B*16, 128]
    const float* __restrict__ k,        // [B*16, 128]
    const float* __restrict__ v,        // [B*32, 128]
    float* __restrict__ out             // [B*32, 128]
) {
    constexpr int kBV = 128 / kSplit;
    const int seq = blockIdx.x, head = blockIdx.y, sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int col = tid & (kBV - 1);
    const int k_grp = tid / kBV;
    const int k_per_grp = 128 / (128 / kBV);
    const int col_base = sp * kBV;
    const int bh = seq * 32 + head;
    const float* s_head = state_in + size_t(bh) * 128 * 128;
    float acc = 0.f;
    #pragma unroll
    for (int i = 0; i < k_per_grp; ++i) {
        const int r = k_grp * k_per_grp + i;
        acc += __ldg(s_head + r * 128 + col_base + col) * q[seq * 16 * 128 + (head / 2) * 128 + r];
    }
    __shared__ float sm[128];
    sm[tid] = acc;
    __syncthreads();
    if (k_grp == 0) {
        float tot = 0.f;
        for (int g = 0; g < 128 / kBV; ++g) tot += sm[g * kBV + col];
        out[bh * 128 + col_base + col] = tot + v[bh * 128 + col_base + col] * k[seq * 16 * 128 + (head / 2) * 128 + col];
    }
}

static float bench_ms(auto&& fn, int w = 20, int it = 200) {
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
    constexpr int maxB = 4;
    float *ds, *dq, *dk, *dv, *dout;
    cudaMalloc(&ds, size_t(maxB) * 32 * 128 * 128 * 4);
    cudaMalloc(&dq, size_t(maxB) * 16 * 128 * 4);
    cudaMalloc(&dk, size_t(maxB) * 16 * 128 * 4);
    cudaMalloc(&dv, size_t(maxB) * 32 * 128 * 4);
    cudaMalloc(&dout, size_t(maxB) * 32 * 128 * 4);
    cudaMemset(ds, 0, size_t(maxB) * 32 * 128 * 128 * 4);
    cudaMemset(dq, 0, size_t(maxB) * 16 * 128 * 4);
    cudaMemset(dk, 0, size_t(maxB) * 16 * 128 * 4);
    cudaMemset(dv, 0, size_t(maxB) * 32 * 128 * 4);
    for (int b : {1, 2, 4}) {
        float m4 = bench_ms([&]{ gdn_bv_bench_kernel<4><<<dim3(b, 32, 4), 128>>>(ds, dq, dk, dv, dout); });
        float m8 = bench_ms([&]{ gdn_bv_bench_kernel<8><<<dim3(b, 32, 8), 128>>>(ds, dq, dk, dv, dout); });
        float m16 = bench_ms([&]{ gdn_bv_bench_kernel<16><<<dim3(b, 32, 16), 128>>>(ds, dq, dk, dv, dout); });
        const double bytes = double(b) * 32.0 * 128.0 * 128.0 * 4.0;
        std::printf("GDN B=%d: split4(BV=32,%3d CTAs)=%.4fms (%.0fGB/s) | split8(BV=16,%3d CTAs)=%.4fms (%.0fGB/s) | split16(BV=8,%3d CTAs)=%.4fms (%.0fGB/s)\n",
            b, b*32*4, m4, bytes/(m4*1e6), b*32*8, m8, bytes/(m8*1e6), b*32*16, m16, bytes/(m16*1e6));
    }
    return 0;
}