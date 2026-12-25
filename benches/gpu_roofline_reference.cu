// Same-device bandwidth and GEMM references for the serving roofline. Build with:
// nvcc -O3 -std=c++17 -arch=sm_120a benches/gpu_roofline_reference.cu -lcublasLt -o gpu_roofline_reference
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

static void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLASLt error: %d\n", static_cast<int>(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void stream_copy(const uint4* src, uint4* dst, size_t count) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < count; i += stride) dst[i] = src[i];
}

// Warm up on the same stream, then take the median of five CUDA-event windows.
// Returns seconds per invocation; no allocations/transfers are timed here.
template <typename Launch>
static double measure(cudaStream_t stream, int iterations, Launch launch) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int i = 0; i < iterations; ++i) launch();
    check(cudaStreamSynchronize(stream));
    std::array<double, 5> samples{};
    for (double& sample : samples) {
        check(cudaEventRecord(start, stream));
        for (int i = 0; i < iterations; ++i) launch();
        check(cudaEventRecord(stop, stream));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        sample = ms / (1000.0 * iterations);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void measure_dram(const cudaDeviceProp& device, cudaStream_t stream) {
    // Use two distinct buffers at least eight times the device's L2 capacity.
    const size_t bytes = std::max(size_t{512} << 20, 8 * static_cast<size_t>(device.l2CacheSize));
    uint4* src = nullptr;
    uint4* dst = nullptr;
    check(cudaMalloc(&src, bytes));
    check(cudaMalloc(&dst, bytes));
    check(cudaMemsetAsync(src, 0x5a, bytes, stream));
    const double seconds = measure(stream, 30, [&] {
        stream_copy<<<device.multiProcessorCount * 16, 256, 0, stream>>>(
            src, dst, bytes / sizeof(uint4));
        check(cudaGetLastError());
    });
    uint4 result{};
    check(cudaMemcpy(&result, dst, sizeof(result), cudaMemcpyDeviceToHost));
    if (result.x != 0x5a5a5a5au) std::exit(EXIT_FAILURE);
    std::printf("stream_copy,bytes_per_buffer=%zu,read_plus_write_GBps=%.2f\n",
                bytes, 2.0 * bytes / (1e9 * seconds));
    check(cudaFree(dst));
    check(cudaFree(src));
}

static void measure_gemm(cublasLtHandle_t lt, cudaStream_t stream, bool fp8) {
    constexpr int dim = 8192;
    constexpr size_t elements = static_cast<size_t>(dim) * dim;
    constexpr size_t workspace_bytes = size_t{64} << 20;
    const size_t input_bytes = elements * (fp8 ? 1 : sizeof(__nv_bfloat16));
    const cudaDataType_t type = fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    void *a = nullptr, *b = nullptr, *d = nullptr, *workspace = nullptr;
    check(cudaMalloc(&a, input_bytes));
    check(cudaMalloc(&b, input_bytes));
    check(cudaMalloc(&d, elements * sizeof(__nv_bfloat16)));
    check(cudaMalloc(&workspace, workspace_bytes));
    // Non-zero, exactly representable values in each input dtype.
    check(cudaMemsetAsync(a, fp8 ? 0x38 : 0x3f, input_bytes, stream));
    check(cudaMemsetAsync(b, fp8 ? 0x38 : 0x3f, input_bytes, stream));

    cublasLtMatmulDesc_t op;
    check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t transpose = CUBLAS_OP_T;
    check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA,
                                        &transpose, sizeof(transpose)));
    float* scale = nullptr;
    if (fp8) {
        const float one = 1.0f;
        check(cudaMalloc(&scale, sizeof(one)));
        check(cudaMemcpyAsync(scale, &one, sizeof(one), cudaMemcpyHostToDevice, stream));
        // 'one' is stack-backed; complete the copy before leaving this scope.
        check(cudaStreamSynchronize(stream));
        check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                            &scale, sizeof(scale)));
        check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                            &scale, sizeof(scale)));
    }
    cublasLtMatrixLayout_t input, output;
    check(cublasLtMatrixLayoutCreate(&input, type, dim, dim, dim));
    check(cublasLtMatrixLayoutCreate(&output, CUDA_R_16BF, dim, dim, dim));
    cublasLtMatmulPreference_t preference;
    check(cublasLtMatmulPreferenceCreate(&preference));
    check(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &workspace_bytes, sizeof(workspace_bytes)));
    std::array<cublasLtMatmulHeuristicResult_t, 4> candidates{};
    int returned = 0;
    check(cublasLtMatmulAlgoGetHeuristic(lt, op, input, input, output, output, preference,
                                        candidates.size(), candidates.data(), &returned));
    const float alpha = 1.0f, beta = 0.0f;
    double best_tflops = 0.0;
    for (int i = 0; i < returned; ++i) {
        const auto& candidate = candidates[i];
        if (candidate.state != CUBLAS_STATUS_SUCCESS) continue;
        const auto run = [&] {
            return cublasLtMatmul(lt, op, &alpha, a, input, b, input, &beta, d, output,
                                  d, output, &candidate.algo, workspace, workspace_bytes, stream);
        };
        if (run() != CUBLAS_STATUS_SUCCESS) continue;
        const double seconds = measure(stream, 20, [&] { check(run()); });
        best_tflops = std::max(best_tflops, 2.0 * elements * dim / (1e12 * seconds));
    }
    const char* precision = fp8 ? "fp8_e4m3" : "bf16";
    if (best_tflops == 0.0) {
        std::fprintf(stderr, "No supported %s cuBLASLt algorithm for this shape\n", precision);
        std::exit(EXIT_FAILURE);
    }
    __nv_bfloat16 result;
    check(cudaMemcpy(&result, d, sizeof(result), cudaMemcpyDeviceToHost));
    const float input_value = fp8 ? 1.0f : __bfloat162float(__ushort_as_bfloat16(0x3f3f));
    if (__bfloat162float(result) != __bfloat162float(__float2bfloat16(dim * input_value * input_value))) {
        std::fprintf(stderr, "%s reference GEMM produced an unexpected output\n", precision);
        std::exit(EXIT_FAILURE);
    }
    std::printf("gemm,precision=%s,m=%d,n=%d,k=%d,dense_TFLOPs=%.2f\n",
                precision, dim, dim, dim, best_tflops);

    check(cublasLtMatmulPreferenceDestroy(preference));
    check(cublasLtMatrixLayoutDestroy(output));
    check(cublasLtMatrixLayoutDestroy(input));
    check(cublasLtMatmulDescDestroy(op));
    check(cudaFree(scale));
    check(cudaFree(workspace));
    check(cudaFree(d));
    check(cudaFree(b));
    check(cudaFree(a));
}

int main() {
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::printf("device=%s,sm=%d.%d,l2_bytes=%d\n", device.name, device.major, device.minor,
                device.l2CacheSize);
    measure_dram(device, stream);
    cublasLtHandle_t lt;
    check(cublasLtCreate(&lt));
    measure_gemm(lt, stream, false);
    measure_gemm(lt, stream, true);
    check(cublasLtDestroy(lt));
    check(cudaStreamDestroy(stream));
}
