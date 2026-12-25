// Standalone SM120a MXFP8 block-scaled MMA microbenchmark + correctness self-test.
//
// Exercises the exact production-shaped PTX instruction:
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col
//       .f32.e4m3.e4m3.f32.ue8m0
// with E4M3 data and UE8M0 (1 byte per 32 K) scale factors, verifying the
// register and scale-factor layouts against a CPU reference.
//
// STATUS: research prototype. Not wired into any production dispatch path.
//
// Build (SM120a, CUDA >= 12.8):
//   nvcc -std=c++17 -O3 -gencode=arch=compute_120a,code=sm_120a \
//        -o build/sm120_mxfp8_gemm benches/sm120_mxfp8_gemm.cu
//
// Explicit PTX generation + ptxas check targeting sm_120a:
//   nvcc -std=c++17 -O3 -ptx -arch=compute_120a \
//        -o build/sm120_mxfp8_gemm.ptx benches/sm120_mxfp8_gemm.cu
//   ptxas -arch=sm_120a -O3 -o build/sm120_mxfp8_gemm.cubin build/sm120_mxfp8_gemm.ptx
//
// Run:
//   ./build/sm120_mxfp8_gemm              # self-test + microbenchmark
//   ./build/sm120_mxfp8_gemm --no-bench   # self-test only
//   ./build/sm120_mxfp8_gemm --iters 50000
//
// Exit codes: 0 pass, 1 self-test failure, 2 unsupported device (not SM120),
//             3 binary compiled without the SM120a native gate, 4 CUDA error.

#include "../csrc/cuda_shims/qwen_moe_mxfp8.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int32_t kTestM = 16;
constexpr int32_t kTestN = 8;
constexpr int32_t kMaxTestK = 128;
constexpr int32_t kTestMaxBlocks = kMaxTestK / 32;

#define CUDA_CHECK(call, what)                                                   \
    do {                                                                         \
        const cudaError_t err__ = (call);                                        \
        if (err__ != cudaSuccess) {                                              \
            std::fprintf(stderr, "%s failed: %s\n", (what),                      \
                         cudaGetErrorString(err__));                             \
            return false;                                                        \
        }                                                                        \
    } while (0)

__device__ __forceinline__ uint32_t load_u32(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint32_t*>(p));
}

__global__ void mxfp8_arch_probe_kernel(int* out) {
    *out = QWEN_MXFP8_SM120A_HW;
}

// One-warp verification of a 16x8 x (K in {32,64,96,128}) tile.
// A [16, K] E4M3 row-major, SFA [16, K/32] UE8M0 row-major,
// B [8, K] E4M3 row-major (weights [N, K] = B col-major), SFB [8, K/32],
// C/D [16, 8] FP32 row-major.
// Packs all K-block scales for a row into one u32 and selects byte t with
// bid_a = bid_b = t (runtime .u16 registers) to exercise the packed-scale ABI.
__global__ void mxfp8_selftest_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFB,
    const float* __restrict__ C,
    float* __restrict__ D,
    int32_t K
) {
#if QWEN_MXFP8_SM120A_HW
    const int32_t k_blocks = K >> 5;
    if ((K & 31) != 0 || k_blocks < 1 || k_blocks > 4) return;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t group = lane >> 2;   // 0..7
    const int32_t tid = lane & 3;      // 0..3

    const int32_t sfa_row = qwen_moe_mxfp8::mxfp8_sfa_row(lane);
    const int32_t sfb_col = qwen_moe_mxfp8::mxfp8_sfb_col(lane);
    uint32_t sfa4 = 0u;
    uint32_t sfb4 = 0u;
    for (int32_t t = 0; t < k_blocks; ++t) {
        sfa4 |= static_cast<uint32_t>(SFA[sfa_row * k_blocks + t]) << (t * 8);
        sfb4 |= static_cast<uint32_t>(SFB[sfb_col * k_blocks + t]) << (t * 8);
    }

    float acc[4];
    acc[0] = C[group * 8 + tid * 2 + 0];
    acc[1] = C[group * 8 + tid * 2 + 1];
    acc[2] = C[(group + 8) * 8 + tid * 2 + 0];
    acc[3] = C[(group + 8) * 8 + tid * 2 + 1];

    for (int32_t t = 0; t < k_blocks; ++t) {
        const int32_t k0 = t * 32 + tid * 4;
        uint32_t a[4];
        uint32_t b[2];
        // m16n8k32 A fragment (4 x 4 E4M3 bytes):
        a[0] = load_u32(A + group * K + k0);
        a[1] = load_u32(A + (group + 8) * K + k0);
        a[2] = load_u32(A + group * K + k0 + 16);
        a[3] = load_u32(A + (group + 8) * K + k0 + 16);
        // m16n8k32 B fragment (2 x 4 E4M3 bytes from row-major weight rows):
        b[0] = load_u32(B + group * K + k0);
        b[1] = load_u32(B + group * K + k0 + 16);
        qwen_moe_mxfp8::mma_m16n8k32_mxfp8(
            acc, a, b, acc, sfa4, sfb4,
            static_cast<uint16_t>(t), 0, static_cast<uint16_t>(t), 0);
    }

    D[group * 8 + tid * 2 + 0] = acc[0];
    D[group * 8 + tid * 2 + 1] = acc[1];
    D[(group + 8) * 8 + tid * 2 + 0] = acc[2];
    D[(group + 8) * 8 + tid * 2 + 1] = acc[3];
#else
    (void)A; (void)SFA; (void)B; (void)SFB; (void)C; (void)D; (void)K;
#endif
}

// Throughput microbenchmark: 8 warps/CTA, 4 independent MMAs per loop step
// (one per byte selector 0..3), volatile asm blocks prevent DCE.
__global__ void __launch_bounds__(256) mxfp8_mma_bench_kernel(
    float* __restrict__ sink,
    int32_t iters
) {
#if QWEN_MXFP8_SM120A_HW
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    // E4M3 0x38 = +1.0; UE8M0 0x7F = 2^0 = 1.0 for all four scale bytes.
    uint32_t a[4];
    uint32_t b[2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = 0x38383838u ^ (lane & 1u);
    b[0] = 0x38383838u;
    b[1] = 0x38383838u;
    const uint32_t sfa4 = 0x7F7F7F7Fu;
    const uint32_t sfb4 = 0x7F7F7F7Fu;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t i = 0; i < iters; ++i) {
        qwen_moe_mxfp8::mma_m16n8k32_mxfp8(acc0, a, b, acc0, sfa4, sfb4, 0, 0, 0, 0);
        qwen_moe_mxfp8::mma_m16n8k32_mxfp8(acc1, a, b, acc1, sfa4, sfb4, 1, 0, 1, 0);
        qwen_moe_mxfp8::mma_m16n8k32_mxfp8(acc2, a, b, acc2, sfa4, sfb4, 2, 0, 2, 0);
        qwen_moe_mxfp8::mma_m16n8k32_mxfp8(acc3, a, b, acc3, sfa4, sfb4, 3, 0, 3, 0);
    }
    const float sum = acc0[0] + acc0[1] + acc0[2] + acc0[3]
                    + acc1[0] + acc1[1] + acc1[2] + acc1[3]
                    + acc2[0] + acc2[1] + acc2[2] + acc2[3]
                    + acc3[0] + acc3[1] + acc3[2] + acc3[3];
    sink[static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x] = sum;
#else
    (void)sink; (void)iters;
#endif
}

float e4m3_host(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0F;
    const int man = b & 0x07;
    if (exp == 15 && man == 7) return std::nanf("");
    if (exp == 0) return sign * (static_cast<float>(man) / 8.0f) * std::ldexp(1.0f, -6);
    return sign * (1.0f + static_cast<float>(man) / 8.0f) * std::ldexp(1.0f, exp - 7);
}

float ue8m0_host(uint8_t b) {
    return std::ldexp(1.0f, static_cast<int>(b) - 127);
}

struct Lcg {
    uint64_t state;
    explicit Lcg(uint64_t seed) : state(seed) {}
    uint32_t next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(state >> 32);
    }
};

bool run_self_test() {
    uint8_t* d_A = nullptr;
    uint8_t* d_SFA = nullptr;
    uint8_t* d_B = nullptr;
    uint8_t* d_SFB = nullptr;
    float* d_C = nullptr;
    float* d_D = nullptr;
    constexpr size_t kABytes = static_cast<size_t>(kTestM) * kMaxTestK;
    constexpr size_t kBBytes = static_cast<size_t>(kTestN) * kMaxTestK;
    constexpr size_t kSfaBytes = static_cast<size_t>(kTestM) * kTestMaxBlocks;
    constexpr size_t kSfbBytes = static_cast<size_t>(kTestN) * kTestMaxBlocks;
    CUDA_CHECK(cudaMalloc(&d_A, kABytes), "cudaMalloc A");
    CUDA_CHECK(cudaMalloc(&d_SFA, kSfaBytes), "cudaMalloc SFA");
    CUDA_CHECK(cudaMalloc(&d_B, kBBytes), "cudaMalloc B");
    CUDA_CHECK(cudaMalloc(&d_SFB, kSfbBytes), "cudaMalloc SFB");
    CUDA_CHECK(cudaMalloc(&d_C, kTestM * kTestN * sizeof(float)), "cudaMalloc C");
    CUDA_CHECK(cudaMalloc(&d_D, kTestM * kTestN * sizeof(float)), "cudaMalloc D");

    bool ok = true;
    double worst_rel = 0.0;
    double worst_abs = 0.0;
    int worst_trial = -1;
    int total_trials = 0;
    const int32_t ks[] = {128, 64, 32};
    Lcg rng(0x9E3779B97F4A7C15ull);
    for (int32_t K : ks) {
        const int32_t k_blocks = K / 32;
        for (int trial = 0; trial < 3; ++trial) {
            std::vector<uint8_t> A(kABytes), B(kBBytes), SFA(kSfaBytes), SFB(kSfbBytes);
            std::vector<float> C(kTestM * kTestN, 0.0f);
            for (int32_t r = 0; r < kTestM; ++r) {
                for (int32_t k = 0; k < K; ++k) {
                    uint8_t b = static_cast<uint8_t>(rng.next() & 0xFFu);
                    if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;  // drop E4M3 NaN encodings 0x7F/0xFF
                    A[static_cast<size_t>(r) * K + k] = b;
                }
                for (int32_t kb = 0; kb < k_blocks; ++kb) {
                    SFA[static_cast<size_t>(r) * k_blocks + kb] = static_cast<uint8_t>(123 + (rng.next() % 7));
                }
            }
            for (int32_t c = 0; c < kTestN; ++c) {
                for (int32_t k = 0; k < K; ++k) {
                    uint8_t b = static_cast<uint8_t>(rng.next() & 0xFFu);
                    if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
                    B[static_cast<size_t>(c) * K + k] = b;
                }
                for (int32_t kb = 0; kb < k_blocks; ++kb) {
                    SFB[static_cast<size_t>(c) * k_blocks + kb] = static_cast<uint8_t>(123 + (rng.next() % 7));
                }
            }
            if (!(K == 128 && trial == 0)) {
                for (int i = 0; i < kTestM * kTestN; ++i) {
                    C[i] = (static_cast<float>(static_cast<int32_t>(rng.next() % 2001) - 1000)) / 125.0f;
                }
            }

            CUDA_CHECK(cudaMemcpy(d_A, A.data(), kABytes, cudaMemcpyHostToDevice), "copy A");
            CUDA_CHECK(cudaMemcpy(d_SFA, SFA.data(), kSfaBytes, cudaMemcpyHostToDevice), "copy SFA");
            CUDA_CHECK(cudaMemcpy(d_B, B.data(), kBBytes, cudaMemcpyHostToDevice), "copy B");
            CUDA_CHECK(cudaMemcpy(d_SFB, SFB.data(), kSfbBytes, cudaMemcpyHostToDevice), "copy SFB");
            CUDA_CHECK(cudaMemcpy(d_C, C.data(), C.size() * sizeof(float), cudaMemcpyHostToDevice), "copy C");

            mxfp8_selftest_kernel<<<1, 32>>>(d_A, d_SFA, d_B, d_SFB, d_C, d_D, K);
            CUDA_CHECK(cudaGetLastError(), "selftest kernel launch");
            CUDA_CHECK(cudaDeviceSynchronize(), "selftest kernel sync");

            std::vector<float> D(kTestM * kTestN, 0.0f);
            CUDA_CHECK(cudaMemcpy(D.data(), d_D, D.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy D");

            for (int32_t r = 0; r < kTestM; ++r) {
                for (int32_t c = 0; c < kTestN; ++c) {
                    double ref = static_cast<double>(C[r * kTestN + c]);
                    double abs_sum = std::fabs(ref);
                    for (int32_t kb = 0; kb < k_blocks; ++kb) {
                        const double sa = ue8m0_host(SFA[static_cast<size_t>(r) * k_blocks + kb]);
                        const double sb = ue8m0_host(SFB[static_cast<size_t>(c) * k_blocks + kb]);
                        for (int32_t kk = 0; kk < 32; ++kk) {
                            const int32_t k = kb * 32 + kk;
                            const double av = static_cast<double>(e4m3_host(A[static_cast<size_t>(r) * K + k])) * sa;
                            const double bv = static_cast<double>(e4m3_host(B[static_cast<size_t>(c) * K + k])) * sb;
                            const double term = av * bv;
                            ref += term;
                            abs_sum += std::fabs(term);
                        }
                    }
                    const double got = static_cast<double>(D[r * kTestN + c]);
                    const double err = std::fabs(got - ref);
                    const double tol = 2e-4 * abs_sum + 1e-3;
                    const double rel = err / std::max(1.0, std::fabs(ref));
                    if (err > worst_abs) worst_abs = err;
                    if (rel > worst_rel) { worst_rel = rel; worst_trial = total_trials; }
                    if (!std::isfinite(got) || err > tol) {
                        if (ok) {
                            std::fprintf(stderr,
                                "MISMATCH trial=%d K=%d Kblocks=%d r=%d c=%d got=%.9g ref=%.9g err=%.9g tol=%.9g\n",
                                total_trials, K, k_blocks, r, c, got, ref, err, tol);
                        }
                        ok = false;
                    }
                }
            }
            ++total_trials;
        }
    }

    cudaFree(d_A); cudaFree(d_SFA); cudaFree(d_B); cudaFree(d_SFB); cudaFree(d_C); cudaFree(d_D);
    std::printf("self-test: %s (%d trials across K=32/64/128, worst_rel=%.3e at trial %d, worst_abs=%.3e)\n",
                ok ? "PASS" : "FAIL", total_trials, worst_rel, worst_trial, worst_abs);
    return ok;
}

bool run_bench(const cudaDeviceProp& prop, int32_t iters) {
    const int32_t blocks = std::max(1, prop.multiProcessorCount * 2);
    const int32_t threads = 256;
    const size_t sink_elems = static_cast<size_t>(blocks) * threads;
    float* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sink, sink_elems * sizeof(float)), "cudaMalloc sink");

    mxfp8_mma_bench_kernel<<<blocks, threads>>>(d_sink, std::min(iters, 1000));
    CUDA_CHECK(cudaGetLastError(), "bench warmup launch");
    CUDA_CHECK(cudaDeviceSynchronize(), "bench warmup sync");

    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start), "event create start");
    CUDA_CHECK(cudaEventCreate(&stop), "event create stop");
    constexpr int kRepeats = 5;
    CUDA_CHECK(cudaEventRecord(start), "event record start");
    for (int r = 0; r < kRepeats; ++r) {
        mxfp8_mma_bench_kernel<<<blocks, threads>>>(d_sink, iters);
        CUDA_CHECK(cudaGetLastError(), "bench kernel launch");
    }
    CUDA_CHECK(cudaEventRecord(stop), "event record stop");
    CUDA_CHECK(cudaEventSynchronize(stop), "event sync stop");
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop), "event elapsed");
    CUDA_CHECK(cudaEventDestroy(start), "event destroy start");
    CUDA_CHECK(cudaEventDestroy(stop), "event destroy stop");
    CUDA_CHECK(cudaFree(d_sink), "cudaFree sink");

    const double warps_total = static_cast<double>(blocks) * (threads / 32);
    const double mma_count = warps_total * static_cast<double>(iters) * 4.0 * kRepeats;
    const double flops = mma_count * 2.0 * 16.0 * 8.0 * 32.0;
    const double seconds = static_cast<double>(elapsed_ms) * 1e-3;
    const double tflops = flops / seconds / 1e12;
    std::printf("bench: %.3f ms total for %d launches, blocks=%d threads=%d iters=%d\n",
                elapsed_ms, kRepeats, blocks, threads, iters);
    std::printf("bench: %.2f GFLOP/s (%.3f TFLOP/s) of m16n8k32 mxfp8 MMA issue\n",
                tflops * 1e3, tflops);
    return true;
}

void print_usage(const char* prog) {
    std::printf("usage: %s [--no-bench] [--iters N] [--help]\n", prog);
}

}  // namespace

int main(int argc, char** argv) {
    int32_t iters = 20000;
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) {
            do_bench = false;
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = static_cast<int32_t>(std::atoi(argv[++i]));
            if (iters <= 0) {
                std::fprintf(stderr, "error: --iters must be > 0\n");
                return 4;
            }
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 4;
        }
    }

    int device = 0;
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceProperties failed: %s\n", cudaGetErrorString(err));
        return 4;
    }
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaSetDevice failed: %s\n", cudaGetErrorString(err));
        return 4;
    }
    std::printf("device: %s (compute capability %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major != 12 || prop.minor != 0) {
        std::fprintf(stderr,
            "error: this prototype requires an SM120/SM120a device (compute capability 12.0); found %d.%d\n",
            prop.major, prop.minor);
        return 2;
    }

    int* d_probe = nullptr;
    if (cudaMalloc(&d_probe, sizeof(int)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc probe failed\n");
        return 4;
    }
    mxfp8_arch_probe_kernel<<<1, 1>>>(d_probe);
    err = cudaGetLastError();
    int compiled_native = 0;
    if (err == cudaSuccess) err = cudaMemcpy(&compiled_native, d_probe, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_probe);
    if (err != cudaSuccess) {
        std::fprintf(stderr,
            "error: failed to launch probe kernel (%s); compile with -gencode=arch=compute_120a,code=sm_120a\n",
            cudaGetErrorString(err));
        return 3;
    }
    std::printf("native SM120a MXFP8 gate compiled in: %s\n", compiled_native ? "yes" : "no");
    if (!compiled_native) {
        std::fprintf(stderr,
            "error: binary was compiled without the SM120a native gate; "
            "use -gencode=arch=compute_120a,code=sm_120a (not -arch=sm_120a alone)\n");
        return 3;
    }

    if (!run_self_test()) {
        std::fprintf(stderr, "SELF-TEST FAILED\n");
        return 1;
    }
    if (do_bench && !run_bench(prop, iters)) {
        std::fprintf(stderr, "BENCHMARK FAILED\n");
        return 4;
    }
    return 0;
}
