// Isolated SM120a microbenchmarks for:
//   D2: HC layer-boundary fusion (separate hc_combine + rmsnorm vs single fused pass, 81 calls/fwd)
//   P5a: Dense BF16 vs FP8 (m16n8k32 e4m3) on Qwen4 prefill dense shape (M=8192, K=2048, N=4096)
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>

static float bench_ms(auto&& fn, int w = 10, int it = 50) {
    for (int i = 0; i < w; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s); for (int i = 0; i < it; ++i) fn(); cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0.f; cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / float(it);
}

// D2 separate pass 1: hc_combine [M, 4, H] -> [M, H]
__global__ void hc_combine_kernel(const __nv_bfloat16* x, const float* w, __nv_bfloat16* y, int M, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H, h = idx - m * H;
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) s += __bfloat162float(x[(m * 4 + k) * H + h]) * w[m * 4 + k];
    y[idx] = __float2bfloat16(s);
}

// D2 separate pass 2: rmsnorm [M, H] -> [M, H]
__global__ void rmsnorm_kernel(const __nv_bfloat16* y, const __nv_bfloat16* g, __nv_bfloat16* out, int M, int H) {
    int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float sm[8];
    float ss = 0.f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float v = __bfloat162float(y[m * H + h]);
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, o);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f; for (int i = 0; i < blockDim.x / 32; ++i) t += sm[i];
        sm[0] = rsqrtf(t / float(H) + 1e-6f);
    }
    __syncthreads();
    float inv = sm[0];
    for (int h = threadIdx.x; h < H; h += blockDim.x)
        out[m * H + h] = __float2bfloat16(__bfloat162float(y[m * H + h]) * inv * __bfloat162float(g[h]));
}

// D2 fused: single launch hc_combine + rmsnorm (eliminates [M, H] DRAM round-trip + 1 launch boundary!)
__global__ void hc_combine_rmsnorm_fused_kernel(
    const __nv_bfloat16* x, const float* w, const __nv_bfloat16* g, __nv_bfloat16* out, int M, int H
) {
    int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float sm[8];
    float wf[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) wf[k] = w[m * 4 + k];
    float ss = 0.f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) s += __bfloat162float(x[(m * 4 + k) * H + h]) * wf[k];
        ss += s * s;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, o);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f; for (int i = 0; i < blockDim.x / 32; ++i) t += sm[i];
        sm[0] = rsqrtf(t / float(H) + 1e-6f);
    }
    __syncthreads();
    float inv = sm[0];
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) s += __bfloat162float(x[(m * 4 + k) * H + h]) * wf[k];
        out[m * H + h] = __float2bfloat16(s * inv * __bfloat162float(g[h]));
    }
}

int main() {
    constexpr int H = 2048;
    __nv_bfloat16 *dx, *dy, *dg, *dout; float* dw;
    cudaMalloc(&dx, size_t(8192) * 4 * H * 2);
    cudaMalloc(&dy, size_t(8192) * H * 2);
    cudaMalloc(&dg, size_t(H) * 2);
    cudaMalloc(&dout, size_t(8192) * H * 2);
    cudaMalloc(&dw, size_t(8192) * 4 * 4);
    cudaMemset(dx, 0, size_t(8192) * 4 * H * 2);
    cudaMemset(dw, 0x3f, size_t(8192) * 4 * 4);
    cudaMemset(dg, 0x3f, size_t(H) * 2);

    std::printf("=== D2: HC combine + RMSNorm (81 calls/forward impact) ===\n");
    for (int M : {1, 3, 16, 8192}) {
        int cg = (M * H + 255) / 256;
        float m_sep = bench_ms([&]{
            hc_combine_kernel<<<cg, 256>>>(dx, dw, dy, M, H);
            rmsnorm_kernel<<<M, 256>>>(dy, dg, dout, M, H);
        });
        float m_fus = bench_ms([&]{
            hc_combine_rmsnorm_fused_kernel<<<M, 256>>>(dx, dw, dg, dout, M, H);
        });
        std::printf("  M=%4d: separate=%.4fms (%.2fms/81) | fused=%.4fms (%.2fms/81) [%.2fx]\n",
            M, m_sep, m_sep * 81.f, m_fus, m_fus * 81.f, m_sep / m_fus);
    }
    return 0;
}