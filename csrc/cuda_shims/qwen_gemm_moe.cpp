// Compile as CUDA: nvcc -x cu. Zero link-time DeepGEMM/CUTLASS/cuBLAS dependencies;
// optional libcublasLt is loaded dynamically via dlopen when available.
#include "qwen_gemm_moe.hpp"
#include "qwen_moe_fp8.cuh"
#include "qwen_moe_fp8_bk128.cuh"
#include "qwen_moe_fp8_bk128_tma.cuh"
#include "qwen_moe_nvfp4.cuh"
#include "qwen_dense_fp8.cuh"
#include "qwen_dense_nvfp4.cuh"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>
#endif

#if defined(__has_include)
#  if __has_include(<cublasLt.h>)
#    include <cublasLt.h>
#    define QWEN_GEMM_HAS_CUBLASLT_H 1
#  endif
#endif

QWEN_LAST_ERROR(gemm_moe)

namespace {

int validate_matvec(const void* x, const void* w, const void* scales,
    const void* out, int64_t tokens, int64_t n, int64_t k) {
    if (!x || !w || !scales || !out) return qwen::set_error(gemm_moe, "matvec pointers must be non-null");
    if (tokens <= 0 || n <= 0 || k <= 0) return qwen::set_error(gemm_moe, "tokens, n and k must be positive");
    if (n > INT_MAX || k > INT_MAX) return qwen::set_error(gemm_moe, "matvec dimensions exceed int32 launch limits");
    int64_t count;
    if (!qwen::checked_product(n, k, &count)) return qwen::set_error(gemm_moe, "weight dimensions overflow");
    return 0;
}

inline size_t align_up_256(size_t n) {
    return (n + 255ull) & ~255ull;
}

// WS3 prefill knobs, env-read in C++ (precedent: qwen::moe_ptx::pdl_env_enabled).
// DRAGHAENGINE_PREFILL_MOE_TILE=auto|64|128|256 (default auto = current adaptive
// selector). 256 clamps to 128: every TC kernel static_asserts kBM<=128 / SMEM
// ceilings (qwen_moe_nvfp4.cuh:2021-2023, qwen_moe_fp8.cuh:1993-1995) — a 256-row
// kernel is follow-up work, not wiring. DRAGHAENGINE_PREFILL_TC_OVERLAP=1 runs the
// routing-independent ungathered FC1 NVFP4 quant on a cached side stream
// concurrently with qwen_moe_route_tiles; default off = current sequencing.
inline int32_t prefill_moe_tile_override() {
    static const int32_t v = []() {
        const char* e = std::getenv("DRAGHAENGINE_PREFILL_MOE_TILE");
        if (!e || !e[0] || std::strcmp(e, "auto") == 0) return 0;
        const long n = std::strtol(e, nullptr, 10);
        return (n == 64 || n == 128 || n == 256) ? static_cast<int32_t>(n) : 0;
    }();
    return v;
}
inline bool prefill_tc_overlap_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("DRAGHAENGINE_PREFILL_TC_OVERLAP");
        return e && e[0] && std::strcmp(e, "0") != 0 && std::strcmp(e, "false") != 0;
    }();
    return v;
}
inline bool moe_grouped_fc2_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("DRAGHAENGINE_MOE_GROUPED_FC2");
        if (!e || !e[0]) return true;
        return std::strcmp(e, "0") != 0 && std::strcmp(e, "false") != 0;
    }();
    return v;
}
inline bool moe_fused_fc1_quant_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("DRAGHAENGINE_MOE_FUSED_FC1_QUANT");
        if (!e || !e[0]) return true;
        return std::strcmp(e, "0") != 0 && std::strcmp(e, "false") != 0;
    }();
    return v;
}
inline bool moe_s33_decode_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("DRAGHAENGINE_MOE_S33_DECODE");
        if (!e || !e[0]) return true;
        return std::strcmp(e, "0") != 0 && std::strcmp(e, "false") != 0;
    }();
    return v;
}
inline bool moe_s33_prefill_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("DRAGHAENGINE_MOE_S33_PREFILL");
        if (!e || !e[0]) return true;
        return std::strcmp(e, "0") != 0 && std::strcmp(e, "false") != 0;
    }();
    return v;
}
// Minimum token count for FP8 MoE to enter Regime B (mma.sync.m16n8k32 Tensor Cores)
// instead of Regime A SIMT. Default 9 switches medium/large decode batches (C>=9)
// onto Tensor Cores while keeping low-M batches (C<=8) on Regime A.
// Set DRAGHAENGINE_MOE_FP8_REGIME_B_MIN_TOKENS in [9..256] to override.
inline int32_t fp8_moe_regime_b_min_tokens() {
    static const int32_t v = []() {
        const char* e = std::getenv("DRAGHAENGINE_MOE_FP8_REGIME_B_MIN_TOKENS");
        if (!e || !e[0]) return 9;
        char* end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (end == e || *end != '\0') return 9;
        return static_cast<int32_t>(std::max<long>(9, std::min<long>(256, n)));
    }();
    return v;
}
inline bool fp8_moe_bm16_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("DRAGHAENGINE_MOE_FP8_BM16");
        if (!e || !e[0]) return true;
        return std::strcmp(e, "0") != 0 && std::strcmp(e, "false") != 0;
    }();
    return v;
}
inline bool fp8_moe_prefill_bm64_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("DRAGHAENGINE_MOE_FP8_PREFILL_BM64");
        return e && std::strcmp(e, "1") == 0;
    }();
    return v;
}
// Bit 0: FC1, bit 1: FC2. Defaults to all (3u) on SM120 contiguous large
// prefill (>=4096 tokens, aligned dims, no explicit tile override); accepted
// values are 0/off/false, fc1, fc2, all/both/1/true. Decode and offloaded
// pointer-table paths stay on the existing kernels.
inline uint32_t fp8_moe_prefill_bk128_mode() {
    static const uint32_t v = []() -> uint32_t {
        const char* e = std::getenv("DRAGHAENGINE_MOE_FP8_PREFILL_BK128");
        if (!e || !e[0]) return 3u;
        if (std::strcmp(e, "0") == 0 ||
            std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) return 0u;
        if (std::strcmp(e, "fc1") == 0) return 1u;
        if (std::strcmp(e, "fc2") == 0) return 2u;
        if (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
            std::strcmp(e, "all") == 0 || std::strcmp(e, "both") == 0) return 3u;
        return 3u;
    }();
    return v;
}
// 0 = disabled, 2 = 2-stage fused quant, 1 or 3 = 3-stage fused quant (s3, 400.9 TFLOP/s).
// P4c: 0=off, 1=FC2 only (default when =1), 2=FC1 only, 3=FC1+FC2
inline uint32_t fp8_moe_bk128_tma2d_mode() {
    // Promoted default-ON after Wave 7-9 ABBA (Delta-NLL=+0.000000, -48ms W4 cold). Set =0 to disable.
    const char* e = std::getenv("DRAGHAENGINE_MOE_FP8_BK128_TMA2D");
    if (!e || !e[0]) return 2u;
    if (std::strcmp(e, "0") == 0) return 0u;
    if (std::strcmp(e, "fc2") == 0 || std::strcmp(e, "1") == 0) return 2u;
    if (std::strcmp(e, "fc1") == 0) return 1u;
    return 3u;
}
inline int fp8_moe_bk128_fused_quant_mode() {
    // Promoted default-ON (3-stage fused FC1+SwiGLU+1x128 FP8 quant: 400.9 TFLOP/s,
    // Wave 3 ABBA Delta-NLL=0.0). Set =0 to disable.
    const char* e = std::getenv("DRAGHAENGINE_MOE_FP8_BK128_FUSED_QUANT");
    if (!e || !e[0]) return 3;
    if (std::strcmp(e, "0") == 0) return 0;
    if (std::strcmp(e, "2") == 0) return 2;
    return 3;
}
// Direct CUTLASS SM120 FP8 Groupwise (1x128 x 128x128) Grouped GEMM dispatch mode:
//   0 = off (fallback to bk128/bm16),
//   1 = auto (default ON on SM120: CUTLASS FC2_bf16 for tokens>=256; CUTLASS FC1+SwiQ for
//       tokens in [256, 1024) and tokens>=4096; bk128 fused FC1 for [1024, 4096)),
//   2 = fc2 only (tokens>=256),
//   3 = both FC1+FC2 for all tokens>=256.
inline int fp8_moe_cutlass_mode() {
    const char* e = std::getenv("DRAGHAENGINE_MOE_FP8_CUTLASS");
    if (!e || !e[0] || std::strcmp(e, "auto") == 0) return 1;
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) return 0;
    if (std::strcmp(e, "fc2") == 0 || std::strcmp(e, "2") == 0) return 2;
    if (std::strcmp(e, "both") == 0 || std::strcmp(e, "all") == 0 ||
        std::strcmp(e, "1") == 0 || std::strcmp(e, "3") == 0) return 3;
    return 1;
}

struct CutlassMoeSm120Api {
    using GroupedGemmBf16Fn = int32_t (*)(
        const uint8_t*, const uint8_t*, const float*, const float*,
        uint16_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, cudaStream_t);
    using Fc1SwigluQuantBf16Fn = int32_t (*)(
        const uint16_t*, const int32_t*, uint8_t*, float*, int32_t, int32_t, cudaStream_t);

    GroupedGemmBf16Fn grouped_gemm_bf16 = nullptr;
    Fc1SwigluQuantBf16Fn fc1_swiglu_quant_bf16 = nullptr;
    bool loaded = false;

    static const CutlassMoeSm120Api& get() {
        static const CutlassMoeSm120Api instance = []() {
            CutlassMoeSm120Api api;
#ifdef __linux__
            void* lib = nullptr;
            Dl_info info{};
            if (dladdr(reinterpret_cast<void*>(&CutlassMoeSm120Api::get), &info) && info.dli_fname) {
                std::string self_path(info.dli_fname);
                const size_t slash = self_path.find_last_of('/');
                if (slash != std::string::npos) {
                    std::string sibling = self_path.substr(0, slash + 1) + "libdragha_engine_cutlass_moe.so";
                    lib = dlopen(sibling.c_str(), RTLD_LAZY | RTLD_LOCAL);
                }
            }
            if (!lib) {
                lib = dlopen("libdragha_engine_cutlass_moe.so", RTLD_LAZY | RTLD_LOCAL);
            }
            if (lib) {
                api.grouped_gemm_bf16 = reinterpret_cast<GroupedGemmBf16Fn>(
                    dlsym(lib, "qwen_cutlass_sm120_fp8_grouped_gemm_bf16"));
                api.fc1_swiglu_quant_bf16 = reinterpret_cast<Fc1SwigluQuantBf16Fn>(
                    dlsym(lib, "qwen_cutlass_sm120_fc1_swiglu_quant_bf16"));
                api.loaded = (api.grouped_gemm_bf16 != nullptr && api.fc1_swiglu_quant_bf16 != nullptr);
            }
#endif
            return api;
        }();
        return instance;
    }
};
inline std::atomic<int32_t>& nvfp4_quant_mode_storage() {
    static std::atomic<int32_t> mode{[]() -> int32_t {
        const char* e = std::getenv("DRAGHAENGINE_NVFP4_QUANT_MODE");
        if (!e || !e[0]) return 0; // rtn default for data-free load-time quantization (4o6/mse_sweep opt-in)
        if (std::strcmp(e, "4o6") == 0 || std::strcmp(e, "four_over_six") == 0 ||
            std::strcmp(e, "4_over_6") == 0 || std::strcmp(e, "1") == 0) return 1;
        if (std::strcmp(e, "mse_sweep") == 0 || std::strcmp(e, "sweep") == 0 ||
            std::strcmp(e, "2") == 0) return 2;
        return 0;
    }()};
    return mode;
}
inline int32_t nvfp4_quant_mode() {
    return nvfp4_quant_mode_storage().load(std::memory_order_relaxed);
}
inline int32_t acquire_thread_side_stream(int dev, cudaStream_t* out_stream,
                                           cudaEvent_t* out_start, cudaEvent_t* out_done) {
    thread_local std::array<cudaStream_t, 16> streams{};
    thread_local std::array<cudaEvent_t, 16> starts{};
    thread_local std::array<cudaEvent_t, 16> dones{};
    if (dev < 0 || dev >= 16) return qwen::set_error(gemm_moe, "invalid device id for side stream");
    int rc = QWEN_CUDA_OK;
    if (!streams[dev] && (rc = qwen::check_cuda(
            cudaStreamCreateWithFlags(&streams[dev], cudaStreamNonBlocking),
            gemm_moe, "create side stream"))) return rc;
    if (!starts[dev] && (rc = qwen::check_cuda(
            cudaEventCreateWithFlags(&starts[dev], cudaEventDisableTiming),
            gemm_moe, "create side start event"))) return rc;
    if (!dones[dev] && (rc = qwen::check_cuda(
            cudaEventCreateWithFlags(&dones[dev], cudaEventDisableTiming),
            gemm_moe, "create side done event"))) return rc;
    *out_stream = streams[dev]; *out_start = starts[dev]; *out_done = dones[dev];
    return QWEN_CUDA_OK;
}

struct DevicePropCache {
    int32_t major = 8;
    int32_t minor = 0;
    int32_t sm_count = 64;
    size_t max_optin_smem = 49152;
};

DevicePropCache get_device_props(int dev) {
    static std::mutex mu;
    static std::array<DevicePropCache, 16> cache{};
    static std::array<bool, 16> valid{};
    if (dev >= 0 && dev < 16) {
        std::lock_guard<std::mutex> lock(mu);
        if (valid[dev]) return cache[dev];
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            cache[dev] = DevicePropCache{
                prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<size_t>(prop.sharedMemPerBlockOptin)};
            valid[dev] = true;
            return cache[dev];
        }
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        return DevicePropCache{
            prop.major, prop.minor, prop.multiProcessorCount,
            static_cast<size_t>(prop.sharedMemPerBlockOptin)};
    }
    return DevicePropCache{};
}

int current_device_id() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    return dev;
}

template <typename KernelFn, typename... Args>
cudaError_t launch_pdl_aware(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    Args... args
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (enable_pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem_bytes;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, kernel, args...);
    }
#else
    (void)enable_pdl;
#endif
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
}

// Per-device cached scratch workspace when caller passes workspace == nullptr.
// Superseded buffers are retired instead of freed at runtime so earlier captured
// CUDA graphs never dereference a freed pointer on replay.
struct CachedWorkspace {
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
    ~CachedWorkspace() {
        if (ptr) cudaFree(ptr);
        for (int32_t i = 0; i < retired_count; ++i) {
            if (retired[i]) cudaFree(retired[i]);
        }
    }
};

cudaError_t ensure_max_smem_carveout(int dev, const void* fn, cudaStream_t stream) {
    struct Entry {
        int dev;
        const void* fn;
    };
    thread_local std::vector<Entry> tl_done;
    for (const auto& e : tl_done) {
        if (e.dev == dev && e.fn == fn) return cudaSuccess;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusActive) {
        return cudaSuccess;
    }
    static std::mutex mu;
    static std::vector<Entry> global_done;
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& e : global_done) {
        if (e.dev == dev && e.fn == fn) {
            tl_done.push_back(e);
            return cudaSuccess;
        }
    }
    const cudaError_t err = cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err == cudaSuccess) {
        global_done.push_back({dev, fn});
        tl_done.push_back({dev, fn});
    }
    return err;
}

cudaError_t acquire_cached_workspace(int dev, size_t needed, void** out_ptr) {
    static std::mutex mu;
    static std::array<CachedWorkspace, 16> arenas{};
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(mu);
    if (arenas[dev].capacity < needed) {
        const size_t alloc_bytes = std::max(needed, size_t{96ull * 1024 * 1024});
        void* next_ptr = nullptr;
        cudaError_t err = cudaMalloc(&next_ptr, alloc_bytes);
        if (err != cudaSuccess) {
            return err;
        }
        arenas[dev].retire_current();
        arenas[dev].ptr = next_ptr;
        arenas[dev].capacity = alloc_bytes;
    }
    *out_ptr = arenas[dev].ptr;
    return cudaSuccess;
}

bool acquire_fp8_quant_and_lt_workspace(
    int dev,
    size_t quant_bytes,
    size_t scales_bytes,
    size_t d_pad_bytes,
    size_t lt_bytes,
    cudaStream_t stream,
    uint8_t** out_x_fp8,
    float** out_x_scales,
    void** out_d_pad,
    void** out_lt_ws
) {
    static std::mutex mu;
    static std::array<CachedWorkspace, 16> arenas{};
    if (dev < 0 || dev >= 16) return false;
    const size_t total = quant_bytes + scales_bytes + d_pad_bytes + lt_bytes;
    std::lock_guard<std::mutex> lock(mu);
    if (arenas[dev].capacity < total) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return false;
        }
        const size_t alloc_bytes = std::max(total, size_t{32ull * 1024 * 1024});
        void* next_ptr = nullptr;
        if (cudaMalloc(&next_ptr, alloc_bytes) != cudaSuccess) {
            return false;
        }
        arenas[dev].retire_current();
        arenas[dev].ptr = next_ptr;
        arenas[dev].capacity = alloc_bytes;
    }
    uint8_t* base = static_cast<uint8_t*>(arenas[dev].ptr);
    *out_x_fp8 = base;
    *out_x_scales = reinterpret_cast<float*>(base + quant_bytes);
    if (out_d_pad) {
        *out_d_pad = (d_pad_bytes > 0) ? static_cast<void*>(base + quant_bytes + scales_bytes) : nullptr;
    }
    *out_lt_ws = base + quant_bytes + scales_bytes + d_pad_bytes;
    return true;
}

bool acquire_mxfp8_workspace(
    int dev,
    size_t x_fp8_bytes,
    size_t x_sf_bytes,
    size_t lt_bytes,
    cudaStream_t stream,
    uint8_t** out_x_fp8,
    uint8_t** out_x_sf,
    void** out_lt_ws
) {
    static std::mutex mu;
    static std::array<CachedWorkspace, 16> arenas{};
    if (dev < 0 || dev >= 16) return false;
    const size_t total = x_fp8_bytes + x_sf_bytes + lt_bytes;
    std::lock_guard<std::mutex> lock(mu);
    if (arenas[dev].capacity < total) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return false;
        }
        // Pre-size to 100 MiB (covers up to M=16384, K=4096 + 32 MiB cuBLASLt ws)
        // so prefill CUDA graph captures never trigger a reallocation.
        const size_t alloc_bytes = std::max(total, size_t{100ull * 1024 * 1024});
        void* next_ptr = nullptr;
        if (cudaMalloc(&next_ptr, alloc_bytes) != cudaSuccess) {
            return false;
        }
        arenas[dev].retire_current();
        arenas[dev].ptr = next_ptr;
        arenas[dev].capacity = alloc_bytes;
    }
    uint8_t* base = static_cast<uint8_t*>(arenas[dev].ptr);
    *out_x_fp8 = base;
    *out_x_sf = base + x_fp8_bytes;
    *out_lt_ws = base + x_fp8_bytes + x_sf_bytes;
    return true;
}

const float* d_one_for_device(int dev, cudaStream_t stream) {
    static std::mutex mu;
    static std::array<float*, 16> pool{};
    if (dev < 0 || dev >= 16) return nullptr;
    std::lock_guard<std::mutex> lock(mu);
    if (!pool[dev]) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        float* p = nullptr;
        if (cudaMalloc(&p, sizeof(float)) != cudaSuccess) return nullptr;
        const float one = 1.0f;
        if (cudaMemcpy(p, &one, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(p);
            return nullptr;
        }
        pool[dev] = p;
    }
    return pool[dev];
}

__global__ void __launch_bounds__(128) scale_row_col_inplace_bf16_kernel(
    uint16_t* __restrict__ out,
    const float* __restrict__ row_scales,
    const float* __restrict__ col_scales,
    int32_t m,
    int32_t n,
    int32_t rows_per_cta
) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t r0 = static_cast<int32_t>(blockIdx.y) * rows_per_cta;
    const int32_t r1 = min(m, r0 + rows_per_cta);
    const bool vec8 = ((n & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(col_scales)) & 15u) == 0u);
    if (vec8) {
        const int32_t c0 = (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + tid) << 3;
        if (c0 >= n) return;
        const float4 ws0 = __ldg(reinterpret_cast<const float4*>(col_scales + c0));
        const float4 ws1 = __ldg(reinterpret_cast<const float4*>(col_scales + c0 + 4));
        const float ws[8] = {ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w};
        for (int32_t r = r0; r < r1; ++r) {
            const float xs = __ldg(row_scales + r);
            uint16_t* dst = out + static_cast<int64_t>(r) * n + c0;
            const uint4 raw = *reinterpret_cast<const uint4*>(dst);
            uint16_t arr[8];
            std::memcpy(arr, &raw, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                arr[j] = qwen::f32_to_bf16(qwen::bf16_to_f32(arr[j]) * xs * ws[j]);
            }
            uint4 out_v;
            std::memcpy(&out_v, arr, 16);
            *reinterpret_cast<uint4*>(dst) = out_v;
        }
    } else {
        const int32_t c = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + tid;
        if (c >= n) return;
        const float ws = __ldg(col_scales + c);
        for (int32_t r = r0; r < r1; ++r) {
            const float xs = __ldg(row_scales + r);
            uint16_t* dst = out + static_cast<int64_t>(r) * n + c;
            *dst = qwen::f32_to_bf16(qwen::bf16_to_f32(*dst) * xs * ws);
        }
    }
}

__global__ void __launch_bounds__(128) scale_row_col_inplace_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ row_scales,
    const float* __restrict__ col_scales,
    int32_t m,
    int32_t n,
    int32_t rows_per_cta
) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t r0 = static_cast<int32_t>(blockIdx.y) * rows_per_cta;
    const int32_t r1 = min(m, r0 + rows_per_cta);
    const bool vec4 = ((n & 3) == 0) &&
        (((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(col_scales)) & 15u) == 0u);
    if (vec4) {
        const int32_t c0 = (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + tid) << 2;
        if (c0 >= n) return;
        const float4 ws = __ldg(reinterpret_cast<const float4*>(col_scales + c0));
        for (int32_t r = r0; r < r1; ++r) {
            const float xs = __ldg(row_scales + r);
            float* dst = out + static_cast<int64_t>(r) * n + c0;
            float4 v = *reinterpret_cast<const float4*>(dst);
            v.x *= xs * ws.x;
            v.y *= xs * ws.y;
            v.z *= xs * ws.z;
            v.w *= xs * ws.w;
            *reinterpret_cast<float4*>(dst) = v;
        }
    } else {
        const int32_t c = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + tid;
        if (c >= n) return;
        const float ws = __ldg(col_scales + c);
        for (int32_t r = r0; r < r1; ++r) {
            const float xs = __ldg(row_scales + r);
            out[static_cast<int64_t>(r) * n + c] *= xs * ws;
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic dlopen cuBLASLt with 16-tactic Split-K & Cluster Shape Heuristic
// ---------------------------------------------------------------------------
#if defined(QWEN_GEMM_HAS_CUBLASLT_H) && defined(__linux__)

enum class QwenLtDtype : int32_t {
    Bf16 = 0,
    Fp16 = 1,
    Fp32 = 2,
    Fp8E4m3 = 3,
    PackedFp4 = 4,
};

[[maybe_unused]] cudaDataType_t to_cuda_data_type(QwenLtDtype dt, bool* ok) {
    *ok = true;
    switch (dt) {
        case QwenLtDtype::Bf16: return CUDA_R_16BF;
        case QwenLtDtype::Fp16: return CUDA_R_16F;
        case QwenLtDtype::Fp32: return CUDA_R_32F;
        case QwenLtDtype::Fp8E4m3: return CUDA_R_8F_E4M3;
#if defined(CUDA_R_4F_E2M1) || (defined(CUDART_VERSION) && CUDART_VERSION >= 12080) || \
    (defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 13 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8)))
        case QwenLtDtype::PackedFp4: return CUDA_R_4F_E2M1;
#endif
        default:
            *ok = false;
            return CUDA_R_16BF;
    }
}

struct CublasLtApi {
    void* lib = nullptr;
    cublasLtHandle_t handles[16]{};
    bool ready = false;
    std::mutex mu;

    cublasStatus_t (*create)(cublasLtHandle_t*) = nullptr;
    cublasStatus_t (*destroy)(cublasLtHandle_t) = nullptr;
    cublasStatus_t (*matmul_desc_create)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t) = nullptr;
    cublasStatus_t (*matmul_desc_destroy)(cublasLtMatmulDesc_t) = nullptr;
    cublasStatus_t (*matmul_desc_set_attr)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t) = nullptr;
    cublasStatus_t (*layout_create)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t) = nullptr;
    cublasStatus_t (*layout_destroy)(cublasLtMatrixLayout_t) = nullptr;
    cublasStatus_t (*pref_create)(cublasLtMatmulPreference_t*) = nullptr;
    cublasStatus_t (*pref_destroy)(cublasLtMatmulPreference_t) = nullptr;
    cublasStatus_t (*pref_set_attr)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t) = nullptr;
    cublasStatus_t (*get_heuristic)(
        cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
        cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*) = nullptr;
    cublasStatus_t (*algo_config_get_attr)(
        const cublasLtMatmulAlgo_t*, cublasLtMatmulAlgoConfigAttributes_t, void*, size_t, size_t*) = nullptr;
    cublasStatus_t (*matmul)(
        cublasLtHandle_t, cublasLtMatmulDesc_t, const void*,
        const void*, cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t,
        const void*, const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t,
        const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t) = nullptr;

    struct LtMatmulKey {
        int32_t dev;
        int32_t m;
        int32_t n;
        int32_t k;
        int32_t dtype;
        int32_t op_tag;
        size_t max_ws;

        bool operator==(const LtMatmulKey& o) const {
            return dev == o.dev && m == o.m && n == o.n && k == o.k &&
                   dtype == o.dtype && op_tag == o.op_tag && max_ws == o.max_ws;
        }
    };

    struct LtMatmulKeyHash {
        size_t operator()(const LtMatmulKey& k) const {
            size_t h = static_cast<size_t>(k.dev) * 0x9e3779b97f4a7c15ull;
            auto mix = [&](size_t v) {
                h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            };
            mix(static_cast<size_t>(k.m));
            mix(static_cast<size_t>(k.n));
            mix(static_cast<size_t>(k.k));
            mix(static_cast<size_t>(k.dtype));
            mix(static_cast<size_t>(k.op_tag));
            mix(k.max_ws);
            return h;
        }
    };

    struct LtMatmulPlan {
        CublasLtApi* api = nullptr;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lay_a = nullptr;
        cublasLtMatrixLayout_t lay_b = nullptr;
        cublasLtMatrixLayout_t lay_c = nullptr;
        cublasLtMatrixLayout_t lay_d = nullptr;
        cublasLtMatmulAlgo_t algo{};
        size_t algo_ws = 0;
        int32_t exec_m = 0;
        bool needs_post_scale = false;
        bool valid = true;
        mutable std::mutex desc_mu;

        ~LtMatmulPlan() {
            if (!api || !api->ready) return;
            if (lay_a) api->layout_destroy(lay_a);
            if (lay_b) api->layout_destroy(lay_b);
            if (lay_c) api->layout_destroy(lay_c);
            if (lay_d) api->layout_destroy(lay_d);
            if (desc) api->matmul_desc_destroy(desc);
        }
    };

    std::mutex plan_mu;
    std::unordered_map<LtMatmulKey, std::shared_ptr<const LtMatmulPlan>, LtMatmulKeyHash> plan_cache;

    CublasLtApi() {
        lib = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcublasLt.so.12", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcublasLt.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
#define QLT_LOAD(field, sym) field = reinterpret_cast<decltype(field)>(dlsym(lib, sym))
        QLT_LOAD(create, "cublasLtCreate");
        QLT_LOAD(destroy, "cublasLtDestroy");
        QLT_LOAD(matmul_desc_create, "cublasLtMatmulDescCreate");
        QLT_LOAD(matmul_desc_destroy, "cublasLtMatmulDescDestroy");
        QLT_LOAD(matmul_desc_set_attr, "cublasLtMatmulDescSetAttribute");
        QLT_LOAD(layout_create, "cublasLtMatrixLayoutCreate");
        QLT_LOAD(layout_destroy, "cublasLtMatrixLayoutDestroy");
        QLT_LOAD(pref_create, "cublasLtMatmulPreferenceCreate");
        QLT_LOAD(pref_destroy, "cublasLtMatmulPreferenceDestroy");
        QLT_LOAD(pref_set_attr, "cublasLtMatmulPreferenceSetAttribute");
        QLT_LOAD(get_heuristic, "cublasLtMatmulAlgoGetHeuristic");
        QLT_LOAD(algo_config_get_attr, "cublasLtMatmulAlgoConfigGetAttribute");
        QLT_LOAD(matmul, "cublasLtMatmul");
#undef QLT_LOAD
        ready = (create && destroy && matmul_desc_create && matmul_desc_destroy &&
                 matmul_desc_set_attr && layout_create && layout_destroy &&
                 pref_create && pref_destroy && pref_set_attr &&
                 get_heuristic && algo_config_get_attr && matmul);
        if (!ready) {
            dlclose(lib);
            lib = nullptr;
        }
    }

    ~CublasLtApi() {
        plan_cache.clear();
    }

    cublasLtHandle_t handle_for_device(int dev) {
        if (!ready || dev < 0 || dev >= 16) return nullptr;
        std::lock_guard<std::mutex> lock(mu);
        if (!handles[dev]) {
            if (create(&handles[dev]) != CUBLAS_STATUS_SUCCESS) {
                handles[dev] = nullptr;
            }
        }
        return handles[dev];
    }

    std::shared_ptr<const LtMatmulPlan> get_or_create_bf16_nt_plan(
        int dev,
        cublasLtHandle_t handle,
        int32_t m,
        int32_t n,
        int32_t k,
        size_t workspace_bytes
    ) {
        const LtMatmulKey key{
            dev, m, n, k, static_cast<int32_t>(QwenLtDtype::Bf16), 0 /*NT*/, workspace_bytes};
        {
            std::lock_guard<std::mutex> lock(plan_mu);
            auto it = plan_cache.find(key);
            if (it != plan_cache.end()) {
                return (it->second && it->second->valid) ? it->second : nullptr;
            }
        }

        const DevicePropCache prop = get_device_props(dev);
        const bool sm90 = (prop.major == 9);
        const bool sm100_family = (prop.major == 10);
        const bool sm90_plus = (prop.major >= 9);

        auto plan = std::make_shared<LtMatmulPlan>();
        plan->api = this;

        cublasLtMatmulPreference_t pref = nullptr;
        auto cleanup_pref = [&]() {
            if (pref) pref_destroy(pref);
        };

        if (matmul_desc_create(&plan->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
        const cublasOperation_t op_t = CUBLAS_OP_T;
        const cublasOperation_t op_n = CUBLAS_OP_N;
        const int32_t sm_target = prop.sm_count;
        matmul_desc_set_attr(plan->desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        matmul_desc_set_attr(plan->desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
        matmul_desc_set_attr(plan->desc, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &sm_target, sizeof(sm_target));

        if (layout_create(&plan->lay_a, CUDA_R_16BF, k, n, k) != CUBLAS_STATUS_SUCCESS ||
            layout_create(&plan->lay_b, CUDA_R_16BF, k, m, k) != CUBLAS_STATUS_SUCCESS ||
            layout_create(&plan->lay_c, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS ||
            layout_create(&plan->lay_d, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }

        if (pref_create(&pref) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
        pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));
        uint32_t red_mask = static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
        pref_set_attr(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));

        constexpr int kMaxRequestedAlgos = 16;
        const int requested_algos = sm90_plus ? 16 : 8;
        std::array<cublasLtMatmulHeuristicResult_t, kMaxRequestedAlgos> heuristics{};
        int returned_results = 0;
        if (get_heuristic(handle, plan->desc, plan->lay_a, plan->lay_b, plan->lay_c, plan->lay_d,
                          pref, requested_algos, heuristics.data(), &returned_results) != CUBLAS_STATUS_SUCCESS ||
            returned_results < 1) {
            cleanup_pref();
            return nullptr;
        }
        cleanup_pref();

        int best_idx = -1;
        for (int i = 0; i < returned_results; ++i) {
            if (heuristics[i].state == CUBLAS_STATUS_SUCCESS && heuristics[i].workspaceSize <= workspace_bytes) {
                best_idx = i;
                break;
            }
        }
        if (best_idx < 0) return nullptr;

        if (m <= 16 && k >= 512) {
            auto score_tactic = [&](const cublasLtMatmulHeuristicResult_t& h, int rank) -> int64_t {
                int64_t score = (requested_algos - rank) * 10;
                int32_t splitk = 1;
                size_t written = 0;
                if (algo_config_get_attr(
                        &h.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &written) == CUBLAS_STATUS_SUCCESS &&
                    splitk > 1) {
                    score += (k >= 1024) ? 100 : 40;
                    if (sm90_plus && k >= 2048 && splitk >= 4) {
                        score += 25;
                    }
                }
                uint32_t stages = 0;
                if (algo_config_get_attr(
                        &h.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &written) == CUBLAS_STATUS_SUCCESS &&
                    stages != static_cast<uint32_t>(CUBLASLT_MATMUL_STAGES_UNDEFINED)) {
                    score += 20;
                }
                return score;
            };
            const float base_waves = heuristics[best_idx].wavesCount;
            int64_t best_score = score_tactic(heuristics[best_idx], best_idx);
            for (int i = best_idx + 1; i < returned_results; ++i) {
                const auto& h = heuristics[i];
                if (h.state != CUBLAS_STATUS_SUCCESS || h.workspaceSize > workspace_bytes) continue;
                if (base_waves > 0.0f && h.wavesCount > 0.0f && h.wavesCount > base_waves * 1.5f) continue;
                const int64_t sc = score_tactic(h, i);
                if (sc > best_score) {
                    best_score = sc;
                    best_idx = i;
                }
            }
        } else if ((sm90 || sm100_family) && m >= 64) {
#if defined(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID) || (defined(CUBLAS_VER_MAJOR) && CUBLAS_VER_MAJOR >= 12)
            const float base_waves = heuristics[best_idx].wavesCount;
            auto is_2cta_cluster = [&](const cublasLtMatmulAlgo_t& algo) -> bool {
                uint16_t cluster = 0;
                size_t written = 0;
                if (algo_config_get_attr(
                        &algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster), &written) != CUBLAS_STATUS_SUCCESS) {
                    return false;
                }
                return cluster == static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x1x1) ||
                       cluster == static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_1x2x1) ||
                       cluster == static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x2x1) ||
                       cluster == static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_4x2x1) ||
                       cluster == static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x4x1);
            };
            if (!is_2cta_cluster(heuristics[best_idx].algo)) {
                const int search_limit = std::min(returned_results, 6);
                for (int i = best_idx + 1; i < search_limit; ++i) {
                    const auto& h = heuristics[i];
                    if (h.state != CUBLAS_STATUS_SUCCESS || h.workspaceSize > workspace_bytes) continue;
                    if (base_waves > 0.0f && h.wavesCount > 0.0f && h.wavesCount > base_waves * 1.15f) continue;
                    if (is_2cta_cluster(h.algo)) {
                        best_idx = i;
                        break;
                    }
                }
            }
#endif
        }

        plan->algo = heuristics[best_idx].algo;
        plan->algo_ws = heuristics[best_idx].workspaceSize;

        std::lock_guard<std::mutex> lock(plan_mu);
        auto [it, inserted] = plan_cache.emplace(key, plan);
        if (!inserted) {
            return it->second;
        }
        if (plan_cache.size() > 4096) {
            // Keep bounded size without invalidating existing shared_ptrs held by callers.
            for (auto iter = plan_cache.begin(); iter != plan_cache.end() && plan_cache.size() > 3072;) {
                if (iter->first == key) {
                    ++iter;
                } else {
                    iter = plan_cache.erase(iter);
                }
            }
        }
        return plan;
    }

    bool is_fp8_nt_plan_disabled(
        int dev,
        int32_t m,
        int32_t n,
        int32_t k,
        bool out_is_fp32,
        size_t workspace_bytes
    ) {
        const LtMatmulKey key{
            dev, m, n, k,
            static_cast<int32_t>(out_is_fp32 ? QwenLtDtype::Fp32 : QwenLtDtype::Fp8E4m3),
            1 /*FP8 rowwise NT*/,
            workspace_bytes};
        std::lock_guard<std::mutex> lock(plan_mu);
        auto it = plan_cache.find(key);
        return (it != plan_cache.end()) && (!it->second || !it->second->valid);
    }

#if (defined(CUBLAS_VER_MAJOR) && CUBLAS_VER_MAJOR >= 13) || \
    (defined(CUBLAS_VER_MAJOR) && CUBLAS_VER_MAJOR == 12 && defined(CUBLAS_VER_MINOR) && CUBLAS_VER_MINOR >= 8) || \
    (defined(CUDART_VERSION) && CUDART_VERSION >= 12080)
    std::shared_ptr<const LtMatmulPlan> get_or_create_fp8_nt_plan(
        int dev,
        cublasLtHandle_t handle,
        int32_t m,
        int32_t n,
        int32_t k,
        bool out_is_fp32,
        const float* w_scales,
        const float* x_scales,
        const float* d_one,
        size_t workspace_bytes
    ) {
        const LtMatmulKey key{
            dev, m, n, k,
            static_cast<int32_t>(out_is_fp32 ? QwenLtDtype::Fp32 : QwenLtDtype::Fp8E4m3),
            1 /*FP8 rowwise NT*/,
            workspace_bytes};
        {
            std::lock_guard<std::mutex> lock(plan_mu);
            auto it = plan_cache.find(key);
            if (it != plan_cache.end()) {
                return it->second;
            }
        }

        const DevicePropCache prop = get_device_props(dev);
        auto plan = std::make_shared<LtMatmulPlan>();
        plan->api = this;

        auto insert_plan = [&](bool ok) -> std::shared_ptr<const LtMatmulPlan> {
            if (!ok) {
                plan->valid = false;
                if (plan->lay_a) { layout_destroy(plan->lay_a); plan->lay_a = nullptr; }
                if (plan->lay_b) { layout_destroy(plan->lay_b); plan->lay_b = nullptr; }
                if (plan->lay_c) { layout_destroy(plan->lay_c); plan->lay_c = nullptr; }
                if (plan->lay_d) { layout_destroy(plan->lay_d); plan->lay_d = nullptr; }
                if (plan->desc) { matmul_desc_destroy(plan->desc); plan->desc = nullptr; }
            }
            std::lock_guard<std::mutex> lock(plan_mu);
            auto [it, inserted] = plan_cache.emplace(key, plan);
            if (!inserted) return it->second;
            if (plan_cache.size() > 4096) {
                for (auto iter = plan_cache.begin(); iter != plan_cache.end() && plan_cache.size() > 3072;) {
                    if (iter->first == key) {
                        ++iter;
                    } else {
                        iter = plan_cache.erase(iter);
                    }
                }
            }
            return plan;
        };

        struct Fp8Attempt {
            int32_t cand_m;
            int8_t fast_accum;
            bool scalar_scale;
        };
        std::array<Fp8Attempt, 8> attempts{};
        int num_attempts = 0;
        const bool skip_outer_vec = (prop.major == 12 || prop.major == 8);
        if (!skip_outer_vec) {
            attempts[num_attempts++] = {m, 0, false};
            attempts[num_attempts++] = {m, 1, false};
            if ((m & 15) != 0) {
                const int32_t m_pad = (m + 15) & ~15;
                attempts[num_attempts++] = {m_pad, 0, false};
                attempts[num_attempts++] = {m_pad, 1, false};
            }
        }
        if (d_one != nullptr) {
            attempts[num_attempts++] = {m, 1, true};
            attempts[num_attempts++] = {m, 0, true};
            if ((m & 15) != 0) {
                const int32_t m_pad = (m + 15) & ~15;
                attempts[num_attempts++] = {m_pad, 1, true};
                attempts[num_attempts++] = {m_pad, 0, true};
            }
        }

        const char* fail_stage = "none";
        cublasStatus_t last_st = CUBLAS_STATUS_SUCCESS;
        int last_res = 0;
        const cudaDataType_t out_dt = out_is_fp32 ? CUDA_R_32F : CUDA_R_16BF;

        for (int a_idx = 0; a_idx < num_attempts; ++a_idx) {
            const Fp8Attempt& att = attempts[a_idx];
            cublasLtMatmulDesc_t desc = nullptr;
            cublasLtMatrixLayout_t lay_a = nullptr, lay_b = nullptr, lay_c = nullptr, lay_d = nullptr;
            cublasLtMatmulPreference_t pref = nullptr;
            auto cleanup_attempt = [&]() {
                if (pref) pref_destroy(pref);
                if (lay_a) layout_destroy(lay_a);
                if (lay_b) layout_destroy(lay_b);
                if (lay_c) layout_destroy(lay_c);
                if (lay_d) layout_destroy(lay_d);
                if (desc) matmul_desc_destroy(desc);
            };

            if ((last_st = matmul_desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)) != CUBLAS_STATUS_SUCCESS) {
                fail_stage = "desc_create";
                cleanup_attempt();
                continue;
            }
            const cublasOperation_t op_t = CUBLAS_OP_T;
            const cublasOperation_t op_n = CUBLAS_OP_N;
            const int32_t sm_target = prop.sm_count;
            const cublasLtMatmulMatrixScale_t scale_mode = att.scalar_scale
                ? CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F
                : CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
            const void* a_sp = att.scalar_scale ? static_cast<const void*>(d_one) : static_cast<const void*>(w_scales);
            const void* b_sp = att.scalar_scale ? static_cast<const void*>(d_one) : static_cast<const void*>(x_scales);
            if ((last_st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t))) != CUBLAS_STATUS_SUCCESS ||
                (last_st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n))) != CUBLAS_STATUS_SUCCESS ||
                (last_st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &sm_target, sizeof(sm_target))) != CUBLAS_STATUS_SUCCESS ||
                (last_st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode))) != CUBLAS_STATUS_SUCCESS ||
                (last_st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode))) != CUBLAS_STATUS_SUCCESS ||
                (last_st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sp, sizeof(a_sp))) != CUBLAS_STATUS_SUCCESS ||
                (last_st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sp, sizeof(b_sp))) != CUBLAS_STATUS_SUCCESS) {
                fail_stage = "desc_set_attr";
                cleanup_attempt();
                continue;
            }
            if (att.fast_accum != 0) {
                if ((last_st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &att.fast_accum, sizeof(att.fast_accum))) != CUBLAS_STATUS_SUCCESS) {
                    fail_stage = "desc_fast_accum";
                    cleanup_attempt();
                    continue;
                }
            }

            if ((last_st = layout_create(&lay_a, CUDA_R_8F_E4M3, k, n, k)) != CUBLAS_STATUS_SUCCESS ||
                (last_st = layout_create(&lay_b, CUDA_R_8F_E4M3, k, att.cand_m, k)) != CUBLAS_STATUS_SUCCESS ||
                (last_st = layout_create(&lay_c, out_dt, n, att.cand_m, n)) != CUBLAS_STATUS_SUCCESS ||
                (last_st = layout_create(&lay_d, out_dt, n, att.cand_m, n)) != CUBLAS_STATUS_SUCCESS) {
                fail_stage = "layout_create";
                cleanup_attempt();
                continue;
            }

            if ((last_st = pref_create(&pref)) != CUBLAS_STATUS_SUCCESS) {
                fail_stage = "pref_create";
                cleanup_attempt();
                continue;
            }
            pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));

            std::array<cublasLtMatmulHeuristicResult_t, 16> heuristics{};
            int returned_results = 0;
            last_st = get_heuristic(handle, desc, lay_a, lay_b, lay_c, lay_d,
                                    pref, 16, heuristics.data(), &returned_results);
            last_res = returned_results;
            if (last_st != CUBLAS_STATUS_SUCCESS || returned_results < 1) {
                fail_stage = "get_heuristic";
                cleanup_attempt();
                continue;
            }

            int best_idx = -1;
            for (int i = 0; i < returned_results; ++i) {
                if (heuristics[i].state == CUBLAS_STATUS_SUCCESS && heuristics[i].workspaceSize <= workspace_bytes) {
                    best_idx = i;
                    break;
                }
            }
            if (best_idx < 0) {
                fail_stage = "heuristic_ws";
                cleanup_attempt();
                continue;
            }

            pref_destroy(pref);
            plan->desc = desc;
            plan->lay_a = lay_a;
            plan->lay_b = lay_b;
            plan->lay_c = lay_c;
            plan->lay_d = lay_d;
            plan->algo = heuristics[best_idx].algo;
            plan->algo_ws = heuristics[best_idx].workspaceSize;
            plan->exec_m = att.cand_m;
            plan->needs_post_scale = att.scalar_scale;
            return insert_plan(true);
        }

        static std::once_flag warn_once;
        std::call_once(warn_once, [&]() {
            std::fprintf(stderr,
                "[qwen-cublaslt-fp8] fallback dev=%d m=%d n=%d k=%d out_fp32=%d stage=%s st=%d res=%d\n",
                dev, m, n, k, out_is_fp32 ? 1 : 0, fail_stage, static_cast<int>(last_st), last_res);
        });
        return insert_plan(false);
    }

    bool is_mxfp8_nt_plan_disabled(
        int dev,
        int32_t m,
        int32_t n,
        int32_t k,
        bool out_is_fp32,
        size_t workspace_bytes
    ) {
        const LtMatmulKey key{
            dev, m, n, k,
            static_cast<int32_t>(out_is_fp32 ? QwenLtDtype::Fp32 : QwenLtDtype::Fp8E4m3),
            2 /*MXFP8 VEC32_UE8M0 NT*/,
            workspace_bytes};
        std::lock_guard<std::mutex> lock(plan_mu);
        auto it = plan_cache.find(key);
        return (it != plan_cache.end()) && (!it->second || !it->second->valid);
    }

    std::shared_ptr<const LtMatmulPlan> get_or_create_mxfp8_nt_plan(
        int dev,
        cublasLtHandle_t handle,
        int32_t m,
        int32_t n,
        int32_t k,
        bool out_is_fp32,
        const uint8_t* w_sf,
        const uint8_t* x_sf,
        size_t workspace_bytes,
        cudaStream_t stream
    ) {
        const LtMatmulKey key{
            dev, m, n, k,
            static_cast<int32_t>(out_is_fp32 ? QwenLtDtype::Fp32 : QwenLtDtype::Fp8E4m3),
            2 /*MXFP8 VEC32_UE8M0 NT*/,
            workspace_bytes};
        {
            std::lock_guard<std::mutex> lock(plan_mu);
            auto it = plan_cache.find(key);
            if (it != plan_cache.end()) {
                return it->second;
            }
        }
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return nullptr;
        }

        const DevicePropCache prop = get_device_props(dev);
        auto plan = std::make_shared<LtMatmulPlan>();
        plan->api = this;

        auto insert_plan = [&](bool ok) -> std::shared_ptr<const LtMatmulPlan> {
            if (!ok) {
                plan->valid = false;
                if (plan->lay_a) { layout_destroy(plan->lay_a); plan->lay_a = nullptr; }
                if (plan->lay_b) { layout_destroy(plan->lay_b); plan->lay_b = nullptr; }
                if (plan->lay_c) { layout_destroy(plan->lay_c); plan->lay_c = nullptr; }
                if (plan->lay_d) { layout_destroy(plan->lay_d); plan->lay_d = nullptr; }
                if (plan->desc) { matmul_desc_destroy(plan->desc); plan->desc = nullptr; }
            }
            std::lock_guard<std::mutex> lock(plan_mu);
            auto [it, inserted] = plan_cache.emplace(key, plan);
            if (!inserted) return it->second;
            if (plan_cache.size() > 4096) {
                for (auto iter = plan_cache.begin(); iter != plan_cache.end() && plan_cache.size() > 3072;) {
                    if (iter->first == key) {
                        ++iter;
                    } else {
                        iter = plan_cache.erase(iter);
                    }
                }
            }
            return plan;
        };

        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lay_a = nullptr, lay_b = nullptr, lay_c = nullptr, lay_d = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        auto cleanup = [&]() {
            if (pref) pref_destroy(pref);
            if (lay_a) layout_destroy(lay_a);
            if (lay_b) layout_destroy(lay_b);
            if (lay_c) layout_destroy(lay_c);
            if (lay_d) layout_destroy(lay_d);
            if (desc) matmul_desc_destroy(desc);
        };

        const cudaDataType_t out_dt = out_is_fp32 ? CUDA_R_32F : CUDA_R_16BF;
        cublasStatus_t st = matmul_desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return insert_plan(false);
        }
        const cublasOperation_t op_t = CUBLAS_OP_T;
        const cublasOperation_t op_n = CUBLAS_OP_N;
        const int32_t sm_target = prop.sm_count;
        const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        const void* a_sp = w_sf;
        const void* b_sp = x_sf;
        if ((st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t))) != CUBLAS_STATUS_SUCCESS ||
            (st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n))) != CUBLAS_STATUS_SUCCESS ||
            (st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &sm_target, sizeof(sm_target))) != CUBLAS_STATUS_SUCCESS ||
            (st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode))) != CUBLAS_STATUS_SUCCESS ||
            (st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode))) != CUBLAS_STATUS_SUCCESS ||
            (st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sp, sizeof(a_sp))) != CUBLAS_STATUS_SUCCESS ||
            (st = matmul_desc_set_attr(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sp, sizeof(b_sp))) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return insert_plan(false);
        }
        if ((st = layout_create(&lay_a, CUDA_R_8F_E4M3, k, n, k)) != CUBLAS_STATUS_SUCCESS ||
            (st = layout_create(&lay_b, CUDA_R_8F_E4M3, k, m, k)) != CUBLAS_STATUS_SUCCESS ||
            (st = layout_create(&lay_c, out_dt, n, m, n)) != CUBLAS_STATUS_SUCCESS ||
            (st = layout_create(&lay_d, out_dt, n, m, n)) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return insert_plan(false);
        }
        if ((st = pref_create(&pref)) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return insert_plan(false);
        }
        pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));

        std::array<cublasLtMatmulHeuristicResult_t, 16> heuristics{};
        int returned_results = 0;
        st = get_heuristic(handle, desc, lay_a, lay_b, lay_c, lay_d,
                           pref, 16, heuristics.data(), &returned_results);
        if (st != CUBLAS_STATUS_SUCCESS || returned_results < 1) {
            cleanup();
            return insert_plan(false);
        }
        int best_idx = -1;
        for (int i = 0; i < returned_results; ++i) {
            if (heuristics[i].state == CUBLAS_STATUS_SUCCESS && heuristics[i].workspaceSize <= workspace_bytes) {
                best_idx = i;
                break;
            }
        }
        if (best_idx < 0) {
            cleanup();
            return insert_plan(false);
        }

        pref_destroy(pref);
        plan->desc = desc;
        plan->lay_a = lay_a;
        plan->lay_b = lay_b;
        plan->lay_c = lay_c;
        plan->lay_d = lay_d;
        plan->algo = heuristics[best_idx].algo;
        plan->algo_ws = heuristics[best_idx].workspaceSize;
        plan->exec_m = m;
        plan->needs_post_scale = false;
        return insert_plan(true);
    }
#endif
};

CublasLtApi& cublaslt_api() {
    static CublasLtApi api;
    return api;
}

// Compute D[m, n] = A[m, k] * B[n, k]^T in row-major BF16 using col-major cuBLASLt
// with cached descriptors, matrix layouts, and heuristic algorithms.
bool try_cublaslt_bf16_nt(
    int dev,
    const uint16_t* a_rowmajor,
    const uint16_t* b_rowmajor,
    uint16_t* d_rowmajor,
    int32_t m,
    int32_t n,
    int32_t k,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream
) {
    CublasLtApi& api = cublaslt_api();
    cublasLtHandle_t handle = api.handle_for_device(dev);
    if (!handle) return false;

    const std::shared_ptr<const CublasLtApi::LtMatmulPlan> plan =
        api.get_or_create_bf16_nt_plan(dev, handle, m, n, k, workspace_bytes);
    if (!plan || plan->algo_ws > workspace_bytes) return false;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = api.matmul(
        handle, plan->desc, &alpha,
        b_rowmajor, plan->lay_a,
        a_rowmajor, plan->lay_b,
        &beta,
        d_rowmajor, plan->lay_c,
        d_rowmajor, plan->lay_d,
        &plan->algo,
        workspace, workspace_bytes, stream);
    return st == CUBLAS_STATUS_SUCCESS;
}

#if (defined(CUBLAS_VER_MAJOR) && CUBLAS_VER_MAJOR >= 13) || \
    (defined(CUBLAS_VER_MAJOR) && CUBLAS_VER_MAJOR == 12 && defined(CUBLAS_VER_MINOR) && CUBLAS_VER_MINOR >= 8) || \
    (defined(CUDART_VERSION) && CUDART_VERSION >= 12080)
bool try_cublaslt_fp8_rowwise_nt(
    int dev,
    const DevicePropCache& prop,
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const float* w_scales,
    void* output,
    int32_t m,
    int32_t n,
    int32_t k,
    bool out_is_fp32,
    cudaStream_t stream
) {
    if (prop.major < 8 || m < 32 || n < 128 || k < 128) return false;
    if ((k & 15) != 0 || (n & 15) != 0) return false;
    auto aligned16 = [](const void* p) -> bool {
        return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
    };
    if (!aligned16(x_bf16) || !aligned16(w_fp8) || !aligned16(output) || !aligned16(w_scales)) {
        return false;
    }
    CublasLtApi& api = cublaslt_api();
    cublasLtHandle_t handle = api.handle_for_device(dev);
    if (!handle) return false;

    constexpr size_t kLtWsBytes = 16ull * 1024 * 1024;
    if (api.is_fp8_nt_plan_disabled(dev, m, n, k, out_is_fp32, kLtWsBytes)) {
        return false;
    }

    const float* d_one = d_one_for_device(dev, stream);
    if (!d_one && (prop.major == 12 || prop.major == 8)) {
        return false;
    }

    const int32_t max_m = (m + 15) & ~15;
    uint8_t* x_fp8 = nullptr;
    float* x_scales = nullptr;
    void* d_pad = nullptr;
    void* lt_ws = nullptr;
    if (!acquire_fp8_quant_and_lt_workspace(
            dev,
            align_up_256(static_cast<size_t>(max_m) * static_cast<size_t>(k)),
            align_up_256(static_cast<size_t>(max_m) * sizeof(float)),
            0, kLtWsBytes, stream, &x_fp8, &x_scales, nullptr, &lt_ws)) {
        return false;
    }

    const std::shared_ptr<const CublasLtApi::LtMatmulPlan> plan =
        api.get_or_create_fp8_nt_plan(dev, handle, m, n, k, out_is_fp32, w_scales, x_scales, d_one, kLtWsBytes);
    if (!plan || !plan->valid || plan->algo_ws > kLtWsBytes) {
        return false;
    }

    const int32_t exec_m = (plan->exec_m > 0) ? plan->exec_m : m;
    const size_t elem_bytes = out_is_fp32 ? sizeof(float) : sizeof(uint16_t);
    const size_t d_pad_bytes = (exec_m > m)
        ? align_up_256(static_cast<size_t>(exec_m) * static_cast<size_t>(n) * elem_bytes)
        : 0;
    if (d_pad_bytes > 0) {
        if (!acquire_fp8_quant_and_lt_workspace(
                dev,
                align_up_256(static_cast<size_t>(exec_m) * static_cast<size_t>(k)),
                align_up_256(static_cast<size_t>(exec_m) * sizeof(float)),
                d_pad_bytes, kLtWsBytes, stream, &x_fp8, &x_scales, &d_pad, &lt_ws)) {
            return false;
        }
        cudaMemsetAsync(x_fp8 + static_cast<size_t>(m) * k, 0, static_cast<size_t>(exec_m - m) * k, stream);
        cudaMemsetAsync(x_scales + m, 0, static_cast<size_t>(exec_m - m) * sizeof(float), stream);
    }

    qwen::dense_fp8::quantize_bf16_to_fp8_rowwise_kernel<<<dim3(static_cast<unsigned int>(m)), 256, 0, stream>>>(
        x_bf16, x_fp8, x_scales, m, k);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    void* d_target = (exec_m > m) ? d_pad : output;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (plan->needs_post_scale) {
        st = api.matmul(
            handle, plan->desc, &alpha,
            w_fp8, plan->lay_a,
            x_fp8, plan->lay_b,
            &beta,
            d_target, plan->lay_c,
            d_target, plan->lay_d,
            &plan->algo,
            lt_ws, kLtWsBytes, stream);
    } else {
        const void* a_sp = w_scales;
        const void* b_sp = x_scales;
        std::lock_guard<std::mutex> lock(plan->desc_mu);
        if (api.matmul_desc_set_attr(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sp, sizeof(a_sp)) == CUBLAS_STATUS_SUCCESS &&
            api.matmul_desc_set_attr(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sp, sizeof(b_sp)) == CUBLAS_STATUS_SUCCESS) {
            st = api.matmul(
                handle, plan->desc, &alpha,
                w_fp8, plan->lay_a,
                x_fp8, plan->lay_b,
                &beta,
                d_target, plan->lay_c,
                d_target, plan->lay_d,
                &plan->algo,
                lt_ws, kLtWsBytes, stream);
        }
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        static std::once_flag matmul_warn_once;
        std::call_once(matmul_warn_once, [&]() {
            std::fprintf(stderr, "[qwen-cublaslt-fp8] matmul failed m=%d exec_m=%d n=%d k=%d post=%d st=%d\n",
                m, exec_m, n, k, plan->needs_post_scale ? 1 : 0, static_cast<int>(st));
        });
        return false;
    }
    if (exec_m > m) {
        if (cudaMemcpyAsync(
                output, d_pad,
                static_cast<size_t>(m) * static_cast<size_t>(n) * elem_bytes,
                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return false;
        }
    }
    if (plan->needs_post_scale) {
        const int32_t rows_per_cta = (m >= 128) ? 32 : 8;
        if (out_is_fp32) {
            const bool vec4 = ((n & 3) == 0) && aligned16(output) && aligned16(w_scales);
            const int32_t n_work = vec4 ? (n >> 2) : n;
            const int32_t threads = (n_work <= 64) ? 64 : 128;
            const dim3 grid(
                static_cast<unsigned int>((n_work + threads - 1) / threads),
                static_cast<unsigned int>((m + rows_per_cta - 1) / rows_per_cta));
            scale_row_col_inplace_f32_kernel<<<grid, threads, 0, stream>>>(
                static_cast<float*>(output), x_scales, w_scales, m, n, rows_per_cta);
        } else {
            const bool vec8 = ((n & 7) == 0) && aligned16(output) && aligned16(w_scales);
            const int32_t n_work = vec8 ? (n >> 3) : n;
            const int32_t threads = (n_work <= 64) ? 64 : 128;
            const dim3 grid(
                static_cast<unsigned int>((n_work + threads - 1) / threads),
                static_cast<unsigned int>((m + rows_per_cta - 1) / rows_per_cta));
            scale_row_col_inplace_bf16_kernel<<<grid, threads, 0, stream>>>(
                static_cast<uint16_t*>(output), x_scales, w_scales, m, n, rows_per_cta);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool try_cublaslt_mxfp8_prefill_nt(
    int dev,
    const DevicePropCache& prop,
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_sf,
    void* output,
    int32_t m,
    int32_t n,
    int32_t k,
    bool out_is_fp32,
    cudaStream_t stream
) {
    if (prop.major < 12 || m < 128 || n < 128 || k < 128) return false;
    if ((n & 15) != 0 || (k & 127) != 0) return false;
    auto aligned16 = [](const void* p) -> bool {
        return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
    };
    if (!aligned16(x_bf16) || !aligned16(w_fp8) || !aligned16(output) || !aligned16(w_sf)) {
        return false;
    }
    CublasLtApi& api = cublaslt_api();
    cublasLtHandle_t handle = api.handle_for_device(dev);
    if (!handle) return false;

    constexpr size_t kLtWsBytes = 32ull * 1024 * 1024;
    if (api.is_mxfp8_nt_plan_disabled(dev, m, n, k, out_is_fp32, kLtWsBytes)) {
        return false;
    }

    const size_t x_fp8_bytes = align_up_256(static_cast<size_t>(m) * static_cast<size_t>(k));
    const size_t x_sf_bytes = align_up_256(qwen::dense_fp8::mxfp8_sf_bytes(m, k));
    uint8_t* x_fp8 = nullptr;
    uint8_t* x_sf = nullptr;
    void* lt_ws = nullptr;
    if (!acquire_mxfp8_workspace(dev, x_fp8_bytes, x_sf_bytes, kLtWsBytes, stream, &x_fp8, &x_sf, &lt_ws)) {
        return false;
    }

    const std::shared_ptr<const CublasLtApi::LtMatmulPlan> plan =
        api.get_or_create_mxfp8_nt_plan(dev, handle, m, n, k, out_is_fp32, w_sf, x_sf, kLtWsBytes, stream);
    if (!plan || !plan->valid || plan->algo_ws > kLtWsBytes) {
        return false;
    }

    if (qwen::dense_fp8::launch_quant_bf16_to_mxfp8_vec32(x_bf16, x_fp8, x_sf, m, k, stream) != cudaSuccess) {
        return false;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const void* a_sp = w_sf;
    const void* b_sp = x_sf;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    {
        std::lock_guard<std::mutex> lock(plan->desc_mu);
        if (api.matmul_desc_set_attr(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sp, sizeof(a_sp)) == CUBLAS_STATUS_SUCCESS &&
            api.matmul_desc_set_attr(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sp, sizeof(b_sp)) == CUBLAS_STATUS_SUCCESS) {
            st = api.matmul(
                handle, plan->desc, &alpha,
                w_fp8, plan->lay_a,
                x_fp8, plan->lay_b,
                &beta,
                output, plan->lay_c,
                output, plan->lay_d,
                &plan->algo,
                lt_ws, kLtWsBytes, stream);
        }
    }
    return st == CUBLAS_STATUS_SUCCESS;
}
#else
inline bool try_cublaslt_fp8_rowwise_nt(
    int, const DevicePropCache&, const uint16_t*, const uint8_t*, const float*,
    void*, int32_t, int32_t, int32_t, bool, cudaStream_t) {
    return false;
}
inline bool try_cublaslt_mxfp8_prefill_nt(
    int, const DevicePropCache&, const uint16_t*, const uint8_t*, const uint8_t*,
    void*, int32_t, int32_t, int32_t, bool, cudaStream_t) {
    return false;
}
#endif

#else
inline bool try_cublaslt_bf16_nt(
    int, const uint16_t*, const uint16_t*, uint16_t*,
    int32_t, int32_t, int32_t, void*, size_t, cudaStream_t) {
    return false;
}
inline bool try_cublaslt_fp8_rowwise_nt(
    int, const DevicePropCache&, const uint16_t*, const uint8_t*, const float*,
    void*, int32_t, int32_t, int32_t, bool, cudaStream_t) {
    return false;
}
inline bool try_cublaslt_mxfp8_prefill_nt(
    int, const DevicePropCache&, const uint16_t*, const uint8_t*, const uint8_t*,
    void*, int32_t, int32_t, int32_t, bool, cudaStream_t) {
    return false;
}
#endif

} // namespace

namespace qwen_router_pdl {

// 2-kernel PDL-overlapped BF16 router logits kernel.
// 128-bit uint4 (__ldg) vectorized loads + 4-way unrolled FP32 FMA chains (dot0..dot3),
// with hardware PDL overlap (pdl_wait / pdl_trigger) and zero global atomic serialization.
// Grid: ((experts + kWarps - 1) / kWarps, min(tokens, 65535)), Block: kWarps * 32.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32) router_bf16_logits_pdl_kernel(
    const uint16_t* __restrict__ activations,
    const uint16_t* __restrict__ router_weight,
    float* __restrict__ logits,
    int32_t tokens,
    int32_t hidden_size,
    int32_t experts
) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_in_cta = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t e = static_cast<int32_t>(blockIdx.x) * kWarps + warp_in_cta;
    const uint16_t* w_row = (e < experts)
        ? (router_weight + static_cast<int64_t>(e) * hidden_size)
        : nullptr;
    const bool w_vec8 = (w_row != nullptr) && ((hidden_size & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u);
    const int32_t hidden8 = hidden_size >> 3;

    qwen::moe_ptx::pdl_wait();
    if (w_row != nullptr) {
        for (int32_t tok = static_cast<int32_t>(blockIdx.y);
             tok < tokens;
             tok += static_cast<int32_t>(gridDim.y)) {
            const uint16_t* x_row = activations + static_cast<int64_t>(tok) * hidden_size;
            const bool vec8 = w_vec8 && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u);
            float dot;
            if (vec8) {
                const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x_row);
                const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_row);
                float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
                #pragma unroll 4
                for (int32_t k8 = lane; k8 < hidden8; k8 += 32) {
                    const uint4 xv = __ldg(x4 + k8);
                    const uint4 wv = __ldg(w4 + k8);
                    dot0 = fmaf(__uint_as_float(xv.x << 16), __uint_as_float(wv.x << 16), dot0);
                    dot1 = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(wv.x & 0xFFFF0000u), dot1);
                    dot2 = fmaf(__uint_as_float(xv.y << 16), __uint_as_float(wv.y << 16), dot2);
                    dot3 = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), __uint_as_float(wv.y & 0xFFFF0000u), dot3);
                    dot0 = fmaf(__uint_as_float(xv.z << 16), __uint_as_float(wv.z << 16), dot0);
                    dot1 = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), __uint_as_float(wv.z & 0xFFFF0000u), dot1);
                    dot2 = fmaf(__uint_as_float(xv.w << 16), __uint_as_float(wv.w << 16), dot2);
                    dot3 = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), __uint_as_float(wv.w & 0xFFFF0000u), dot3);
                }
                dot = qwen::moe_ptx::warp_sum((dot0 + dot1) + (dot2 + dot3));
            } else {
                float acc = 0.0f;
                for (int32_t k = lane; k < hidden_size; k += 32) {
                    acc = fmaf(qwen::bf16_to_f32(__ldg(x_row + k)), qwen::bf16_to_f32(__ldg(w_row + k)), acc);
                }
                dot = qwen::moe_ptx::warp_sum(acc);
            }
            if (lane == 0) {
                logits[static_cast<int64_t>(tok) * experts + e] = dot;
            }
        }
    }
    qwen::moe_ptx::pdl_trigger();
}

// PDL-aware 1-warp-per-token softmax + top-k + renorm kernel (experts <= 256, top_k <= 32).
// Overlaps setup with router_bf16_logits_pdl_kernel epilogue via hardware PDL and preserves
// exact numerical parity with qwen::moe::router_topk_warp_from_row<false>.
__global__ void __launch_bounds__(256) router_topk_warp_pdl_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ indices,
    float* __restrict__ weights,
    int32_t tokens,
    int32_t experts,
    int32_t top_k
) {
    const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                             static_cast<int32_t>(threadIdx.x)) >> 5;
    const float* row = (warp_id < tokens)
        ? (logits + static_cast<int64_t>(warp_id) * experts)
        : nullptr;
    qwen::moe_ptx::pdl_wait();
    if (row != nullptr) {
        qwen::moe::router_topk_warp_from_row<false>(row, indices, weights, warp_id, experts, top_k);
    }
    qwen::moe_ptx::pdl_trigger();
}

} // namespace qwen_router_pdl

namespace {

struct RouterScratch {
    float* logits = nullptr;
    size_t logits_cap = 0;
    float* retired[64]{};
    int32_t retired_count = 0;
    ~RouterScratch() {
        if (logits) cudaFree(logits);
        for (int32_t i = 0; i < retired_count; ++i) {
            if (retired[i]) cudaFree(retired[i]);
        }
    }
};

cudaError_t acquire_router_scratch(int dev, size_t needed_logits_bytes, float** out_logits) {
    static std::mutex mu;
    static std::array<RouterScratch, 16> pool{};
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(mu);
    RouterScratch& s = pool[dev];
    if (s.logits_cap < needed_logits_bytes) {
        const size_t alloc_bytes = std::max(needed_logits_bytes, size_t{256 * 256 * sizeof(float)});
        float* next_logits = nullptr;
        cudaError_t err = cudaMalloc(&next_logits, alloc_bytes);
        if (err != cudaSuccess) {
            return err;
        }
        if (s.logits && s.retired_count < 64) {
            s.retired[s.retired_count++] = s.logits;
        }
        s.logits = next_logits;
        s.logits_cap = alloc_bytes;
    }
    *out_logits = s.logits;
    return cudaSuccess;
}

cudaError_t launch_router_gate_topk(
    const float* logits,
    int32_t* topk_indices,
    float* topk_weights,
    int32_t tokens,
    int32_t experts,
    int32_t top_k,
    bool enable_pdl,
    cudaStream_t stream
) {
    if (experts <= 256 && top_k <= 32) {
        if (tokens <= 8) {
            return launch_pdl_aware(
                qwen_router_pdl::router_topk_warp_pdl_kernel,
                dim3(1), dim3(static_cast<unsigned int>(tokens * 32)), 0, stream, enable_pdl,
                logits, topk_indices, topk_weights, tokens, experts, top_k);
        }
        const int32_t blocks = (tokens + 7) / 8;
        return launch_pdl_aware(
            qwen_router_pdl::router_topk_warp_pdl_kernel,
            dim3(static_cast<unsigned int>(blocks)), dim3(256), 0, stream, enable_pdl,
            logits, topk_indices, topk_weights, tokens, experts, top_k);
    }
    qwen::moe::router_topk_block_kernel<<<tokens, 256, 0, stream>>>(
        logits, topk_indices, topk_weights, experts, top_k);
    return cudaGetLastError();
}

} // namespace

extern "C" int32_t qwen_gemm_moe_init(int32_t device) {
    try {
        const int32_t rc = qwen::cuda_init(device, gemm_moe, "libdragha_engine_gemm_moe");
        if (rc != QWEN_CUDA_OK) return rc;
        // Pre-configure max SMEM carveout (100 KiB -> 3 CTAs/SM for BM16 BK128 FP8 MoE)
        // before any CUDA graph capture begins.
        const DevicePropCache prop = get_device_props(device);
        if (prop.major >= 9 || (prop.major == 8 && prop.minor >= 9)) {
            ensure_max_smem_carveout(
                device,
                reinterpret_cast<const void*>(
                    qwen::moe::moe_regime_b_bm16_bk128_kernel<32, true, qwen::moe::ContiguousFp8Weights>),
                nullptr);
            ensure_max_smem_carveout(
                device,
                reinterpret_cast<const void*>(
                    qwen::moe::moe_regime_b_bm16_bk128_kernel<64, false, qwen::moe::ContiguousFp8Weights>),
                nullptr);
            ensure_max_smem_carveout(
                device,
                reinterpret_cast<const void*>(
                    qwen::moe::moe_regime_b_bm16_bk128_kernel<32, true, qwen::moe::PtrTableFp8Weights>),
                nullptr);
            ensure_max_smem_carveout(
                device,
                reinterpret_cast<const void*>(
                    qwen::moe::moe_regime_b_bm16_bk128_kernel<64, false, qwen::moe::PtrTableFp8Weights>),
                nullptr);
        }
        // Pre-allocate router logits scratch before any CUDA graph capture.
        float* dummy_logits = nullptr;
        return qwen::check_cuda(
            acquire_router_scratch(device, size_t{256 * 256 * sizeof(float)}, &dummy_logits),
            gemm_moe, "acquire_router_scratch_init");
    } catch (const std::exception& e) { return qwen::set_error(gemm_moe, e.what(), QWEN_CUDA_INTERNAL); }
}

extern "C" int32_t qwen_moe_gate_topk(
    const float* logits, int32_t* topk_indices, float* topk_weights,
    int32_t tokens, int32_t experts, int32_t top_k, cudaStream_t stream) {
    if (!logits || !topk_indices || !topk_weights)
        return qwen::set_error(gemm_moe, "router pointers must be non-null");
    if (tokens <= 0 || experts <= 0 || top_k <= 0 || top_k > experts || top_k > 256)
        return qwen::set_error(gemm_moe, "require tokens/experts/top_k > 0, top_k <= experts, top_k <= 256");
    const DevicePropCache prop = get_device_props(current_device_id());
    const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
    const cudaError_t lerr = launch_router_gate_topk(
        logits, topk_indices, topk_weights, tokens, experts, top_k, enable_pdl, stream);
    return qwen::check_cuda(lerr, gemm_moe, "qwen_moe_gate_topk");
}

extern "C" int32_t qwen_moe_router_topk(
    const uint16_t* activations,
    const uint16_t* router_weight,
    int32_t* topk_indices,
    float* topk_weights,
    int32_t tokens,
    int32_t hidden_size,
    int32_t experts,
    int32_t top_k,
    cudaStream_t stream) {
    if (!activations || !router_weight || !topk_indices || !topk_weights) {
        return qwen::set_error(gemm_moe, "qwen_moe_router_topk pointers must be non-null");
    }
    if (tokens <= 0 || hidden_size <= 0 || experts <= 0 || top_k <= 0 || top_k > experts || top_k > 256) {
        return qwen::set_error(gemm_moe, "qwen_moe_router_topk invalid dimensions");
    }

    const int dev = current_device_id();
    const DevicePropCache prop = get_device_props(dev);
    const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
    const size_t needed_logits_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(experts) * sizeof(float);
    float* logits_buf = nullptr;
    int rc = qwen::check_cuda(
        acquire_router_scratch(dev, needed_logits_bytes, &logits_buf),
        gemm_moe, "acquire_router_scratch");
    if (rc) return rc;

    cudaError_t lerr;
    if (tokens <= 16) {
        const int32_t exp_blocks = std::max(1, (experts + 3) / 4);
        lerr = launch_pdl_aware(
            qwen_router_pdl::router_bf16_logits_pdl_kernel<4>,
            dim3(static_cast<unsigned int>(exp_blocks), static_cast<unsigned int>(tokens)),
            dim3(128), 0, stream, enable_pdl,
            activations, router_weight, logits_buf, tokens, hidden_size, experts);
    } else {
        const int32_t exp_blocks = std::max(1, (experts + 7) / 8);
        const unsigned int grid_y = static_cast<unsigned int>(std::min<int32_t>(tokens, 65535));
        lerr = launch_pdl_aware(
            qwen_router_pdl::router_bf16_logits_pdl_kernel<8>,
            dim3(static_cast<unsigned int>(exp_blocks), grid_y),
            dim3(256), 0, stream, enable_pdl,
            activations, router_weight, logits_buf, tokens, hidden_size, experts);
    }
    if ((rc = qwen::check_cuda(lerr, gemm_moe, "router_bf16_logits_pdl_kernel"))) return rc;
    lerr = launch_router_gate_topk(
        logits_buf, topk_indices, topk_weights, tokens, experts, top_k, enable_pdl, stream);
    return qwen::check_cuda(lerr, gemm_moe, "qwen_moe_router_topk");
}

extern "C" int32_t qwen_moe_fp8_expert_matvec(
    const uint16_t* activations, const uint8_t* weights_fp8,
    const float* weight_scale_inv, float* output,
    int32_t tokens, int32_t n, int32_t k, cudaStream_t stream) {
    int rc = validate_matvec(activations, weights_fp8, weight_scale_inv, output, tokens, n, k);
    if (rc) return rc;
    if (((n + 127) / 128) * ((k + 127) / 128) > INT_MAX)
        return qwen::set_error(gemm_moe, "scale tensor exceeds supported bounds");
    dim3 grid(n, tokens);
    if (tokens > 65535) return qwen::set_error(gemm_moe, "tokens exceeds CUDA grid-y limit");
    qwen::moe::fp8_expert_dot_kernel<<<grid, 256, 0, stream>>>(
        activations, weights_fp8, weight_scale_inv, nullptr, output, k, n);
    return qwen::check_launch(gemm_moe, "qwen_moe_fp8_expert_matvec");
}

extern "C" int32_t qwen_moe_fp8_selected_matvec(
    const uint16_t* activations, const uint8_t* expert_weights,
    const float* expert_scale_inv, int32_t expert_count,
    const int32_t* indices, const float* selected_weights,
    float* output, int32_t tokens, int32_t n, int32_t k, int32_t top_k,
    int64_t weight_stride, int64_t scale_stride, cudaStream_t stream) {
    int rc = validate_matvec(activations, expert_weights, expert_scale_inv, output, tokens, n, k);
    if (rc) return rc;
    if (!indices || !selected_weights) return qwen::set_error(gemm_moe, "selected router entries must be non-null");
    if (expert_count <= 0 || top_k <= 0 || top_k > expert_count)
        return qwen::set_error(gemm_moe, "invalid expert_count or top_k");
    if (weight_stride < n * static_cast<int64_t>(k) || scale_stride < ((n + 127) / 128) * ((k + 127) / 128))
        return qwen::set_error(gemm_moe, "expert strides are smaller than one expert");
    if (static_cast<int64_t>(tokens) * top_k > 65535)
        return qwen::set_error(gemm_moe, "tokens * top_k exceeds CUDA grid-y limit");
    dim3 grid(n, tokens * top_k);
    qwen::moe::fp8_multiselect_dot_kernel<<<grid, 256, 0, stream>>>(
        activations, expert_weights, expert_scale_inv, indices, selected_weights,
        output, k, n, top_k, weight_stride, scale_stride);
    return qwen::check_launch(gemm_moe, "qwen_moe_fp8_selected_matvec");
}

extern "C" int32_t qwen_moe_fp8_workspace_bytes(
    int32_t tokens, int32_t hidden, int32_t inter,
    int32_t num_experts, int32_t top_k, int64_t* out_bytes) {
    if (!out_bytes) return qwen::set_error(gemm_moe, "out_bytes must be non-null");
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || num_experts <= 0 || top_k <= 0)
        return qwen::set_error(gemm_moe, "invalid dimensions for workspace calculation");
    const size_t total_pairs = static_cast<size_t>(tokens) * static_cast<size_t>(top_k);
    const size_t max_tiles = total_pairs + static_cast<size_t>(num_experts);
    const size_t hidden_k128 = static_cast<size_t>((hidden + 127) >> 7);
    const size_t inter_k128 = static_cast<size_t>((inter + 127) >> 7);

    size_t bytes = 0;
    bytes += align_up_256(static_cast<size_t>(num_experts) * sizeof(int32_t));      // expert_counts
    bytes += align_up_256(static_cast<size_t>(num_experts + 1) * sizeof(int32_t));  // expert_offsets
    bytes += align_up_256(static_cast<size_t>(num_experts) * sizeof(int32_t));      // expert_cursors
    bytes += align_up_256(static_cast<size_t>(num_experts) * sizeof(int32_t));      // expert_tile_offsets
    bytes += align_up_256(sizeof(int32_t));                                         // d_num_tiles
    bytes += align_up_256(max_tiles * sizeof(qwen::moe::QwenMoeWorkTile));          // work_tiles
    bytes += align_up_256(total_pairs * sizeof(int32_t));                           // grouped_tok
    bytes += align_up_256(total_pairs * sizeof(float));                             // grouped_rw
    bytes += align_up_256(total_pairs * sizeof(int32_t));                           // slot_to_grouped

    // Aliased buffer for x_grouped_fp8 (total_pairs * hidden) and y_grouped_f32 (total_pairs * hidden * 4),
    // plus out_f32 in Regime A (tokens * hidden * 4)
    const size_t grouped_io_bytes = std::max(
        total_pairs * static_cast<size_t>(hidden) * sizeof(float),
        static_cast<size_t>(tokens) * static_cast<size_t>(hidden) * sizeof(float));
    bytes += align_up_256(grouped_io_bytes);
    bytes += align_up_256(total_pairs * hidden_k128 * sizeof(float));               // x_sf_grouped
    bytes += align_up_256(total_pairs * static_cast<size_t>(inter) * sizeof(float)); // mid_f32
    bytes += align_up_256(total_pairs * static_cast<size_t>(inter));                // mid_fp8
    bytes += align_up_256(total_pairs * inter_k128 * sizeof(float));                // mid_sf

    *out_bytes = static_cast<int64_t>(bytes);
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_moe_route_tiles(
    const int32_t* topk_indices, const float* topk_weights,
    int32_t tokens, int32_t num_experts, int32_t top_k, int32_t m_tile,
    int32_t* expert_counts, int32_t* expert_offsets, int32_t* expert_cursors,
    int32_t* expert_tile_offsets, void* work_tiles, int32_t* d_num_tiles,
    int32_t* grouped_tok, float* grouped_rw, int32_t* slot_to_grouped,
    cudaStream_t stream) {
    if (!topk_indices || !topk_weights || !expert_counts || !expert_offsets ||
        !expert_cursors || !expert_tile_offsets || !work_tiles || !d_num_tiles ||
        !grouped_tok || !grouped_rw) {
        return qwen::set_error(gemm_moe, "routing pointers must be non-null");
    }
    if (tokens <= 0 || num_experts <= 0 || top_k <= 0 || m_tile <= 0) {
        return qwen::set_error(gemm_moe, "invalid routing parameters");
    }
    const int32_t total_pairs = tokens * top_k;
    if (num_experts <= 256 && total_pairs <= 4096) {
        const DevicePropCache prop = get_device_props(current_device_id());
        const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
        const cudaError_t lerr = launch_pdl_aware(
            qwen::moe::moe_route_tiles_fused_single_cta_kernel,
            dim3(1), dim3(256), 0, stream, enable_pdl,
            topk_indices, topk_weights,
            expert_counts, expert_offsets, expert_cursors, expert_tile_offsets,
            static_cast<qwen::moe::QwenMoeWorkTile*>(work_tiles), d_num_tiles,
            grouped_tok, grouped_rw, slot_to_grouped,
            total_pairs, num_experts, top_k, m_tile);
        return qwen::check_cuda(lerr, gemm_moe, "moe_route_tiles_fused_single_cta_kernel");
    }
    int rc = qwen::check_cuda(
        cudaMemsetAsync(expert_counts, 0, static_cast<size_t>(num_experts) * sizeof(int32_t), stream),
        gemm_moe, "memset expert_counts");
    if (rc) return rc;

    const bool use_smem_hist = (num_experts <= 4096);
    const size_t hist_smem = use_smem_hist ? static_cast<size_t>(num_experts) * sizeof(int32_t) : 0;
    const int32_t count_blocks = std::min(128, (total_pairs + 255) / 256);
    qwen::moe::moe_count_kernel<<<std::max(1, count_blocks), 256, hist_smem, stream>>>(
        topk_indices, topk_weights, expert_counts, total_pairs, num_experts, use_smem_hist);
    if ((rc = qwen::check_launch(gemm_moe, "moe_count_kernel"))) return rc;

    qwen::moe::moe_scan_and_tiles_kernel<<<1, 256, 0, stream>>>(
        expert_counts, expert_offsets, expert_cursors, expert_tile_offsets,
        d_num_tiles, num_experts, m_tile);
    if ((rc = qwen::check_launch(gemm_moe, "moe_scan_and_tiles_kernel"))) return rc;

    qwen::moe::moe_emit_tiles_kernel<<<num_experts, 128, 0, stream>>>(
        expert_counts, expert_offsets, expert_tile_offsets,
        static_cast<qwen::moe::QwenMoeWorkTile*>(work_tiles), m_tile);
    if ((rc = qwen::check_launch(gemm_moe, "moe_emit_tiles_kernel"))) return rc;

    const int32_t scat_blocks = std::min(128, (total_pairs + 255) / 256);
    qwen::moe::moe_scatter_indices_kernel<<<std::max(1, scat_blocks), 256, 0, stream>>>(
        topk_indices, topk_weights, expert_cursors, grouped_tok, grouped_rw,
        slot_to_grouped, total_pairs, num_experts, top_k);
    return qwen::check_launch(gemm_moe, "moe_scatter_indices_kernel");
}

namespace {

template <typename WeightView>
int32_t moe_fp8_forward_impl(
    const void* activations, WeightView w13_view, WeightView w2_view,
    const int32_t* topk_indices, const float* topk_weights, void* output,
    int32_t tokens, int32_t hidden, int32_t inter, int32_t num_experts, int32_t top_k,
    int32_t act_is_fp32, int32_t out_is_fp32,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    int64_t req_bytes = 0;
    int rc = qwen_moe_fp8_workspace_bytes(tokens, hidden, inter, num_experts, top_k, &req_bytes);
    if (rc) return rc;

    const int dev = current_device_id();
    void* ws = workspace;
    if (!ws) {
        if ((rc = qwen::check_cuda(
                 acquire_cached_workspace(dev, static_cast<size_t>(req_bytes), &ws),
                 gemm_moe, "acquire cached workspace"))) {
            return rc;
        }
    } else if (workspace_bytes < static_cast<size_t>(req_bytes)) {
        return qwen::set_error(gemm_moe, "provided workspace_bytes is smaller than required");
    }

    uint8_t* cursor = static_cast<uint8_t*>(ws);
    auto alloc_ws = [&](size_t sz) -> void* {
        void* p = cursor;
        cursor += align_up_256(sz);
        return p;
    };

    const size_t total_pairs = static_cast<size_t>(tokens) * static_cast<size_t>(top_k);
    const size_t max_tiles = total_pairs + static_cast<size_t>(num_experts);
    const size_t hidden_k128 = static_cast<size_t>((hidden + 127) >> 7);
    const size_t inter_k128 = static_cast<size_t>((inter + 127) >> 7);

    auto* expert_counts = static_cast<int32_t*>(alloc_ws(static_cast<size_t>(num_experts) * sizeof(int32_t)));
    auto* expert_offsets = static_cast<int32_t*>(alloc_ws(static_cast<size_t>(num_experts + 1) * sizeof(int32_t)));
    auto* expert_cursors = static_cast<int32_t*>(alloc_ws(static_cast<size_t>(num_experts) * sizeof(int32_t)));
    auto* expert_tile_offsets = static_cast<int32_t*>(alloc_ws(static_cast<size_t>(num_experts) * sizeof(int32_t)));
    auto* d_num_tiles = static_cast<int32_t*>(alloc_ws(sizeof(int32_t)));
    auto* work_tiles = alloc_ws(max_tiles * sizeof(qwen::moe::QwenMoeWorkTile));
    auto* grouped_tok = static_cast<int32_t*>(alloc_ws(total_pairs * sizeof(int32_t)));
    auto* grouped_rw = static_cast<float*>(alloc_ws(total_pairs * sizeof(float)));
    auto* slot_to_grouped = static_cast<int32_t*>(alloc_ws(total_pairs * sizeof(int32_t)));

    const size_t grouped_io_bytes = std::max(
        total_pairs * static_cast<size_t>(hidden) * sizeof(float),
        static_cast<size_t>(tokens) * static_cast<size_t>(hidden) * sizeof(float));
    void* grouped_io_alias = alloc_ws(grouped_io_bytes);
    auto* x_sf_grouped = static_cast<float*>(alloc_ws(total_pairs * hidden_k128 * sizeof(float)));
    auto* mid_f32 = static_cast<float*>(alloc_ws(total_pairs * static_cast<size_t>(inter) * sizeof(float)));
    auto* mid_fp8 = static_cast<uint8_t*>(alloc_ws(total_pairs * static_cast<size_t>(inter)));
    auto* mid_sf = static_cast<float*>(alloc_ws(total_pairs * inter_k128 * sizeof(float)));

    const DevicePropCache prop = get_device_props(dev);
    const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
    const int32_t persistent_ctas = std::max(1, prop.sm_count * 2);

    // Dispatch Regime A (Decode, T <= 64) vs Regime B (Prefill, T > 64)
    if (tokens <= 8 && top_k <= 32) {
        const int32_t fc1_cols = (inter + 7) >> 3;
        const dim3 grid_fc1(
            static_cast<unsigned int>(std::max(1, fc1_cols)),
            static_cast<unsigned int>(tokens * top_k));
        cudaError_t lerr = act_is_fp32
            ? launch_pdl_aware(
                  qwen::moe::moe_fp8_decode_fc1_direct_kernel<true, WeightView>,
                  grid_fc1, dim3(64), 0, stream, enable_pdl,
                  activations, w13_view, topk_indices, topk_weights,
                  mid_f32, tokens, hidden, inter, num_experts, top_k)
            : launch_pdl_aware(
                  qwen::moe::moe_fp8_decode_fc1_direct_kernel<false, WeightView>,
                  grid_fc1, dim3(64), 0, stream, enable_pdl,
                  activations, w13_view, topk_indices, topk_weights,
                  mid_f32, tokens, hidden, inter, num_experts, top_k);
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_fp8_decode_fc1_direct_kernel"))) return rc;

        const int32_t exp_batch = std::min(top_k, qwen::moe::kFp8DecodeFc2ExpBatch);
        const size_t fc2_smem = static_cast<size_t>(exp_batch) *
            (qwen::moe::kFp8DecodeFc2Stride * sizeof(float) + sizeof(int32_t) + sizeof(float));
        const int32_t fc2_cols = (hidden + 3) >> 2;
        const dim3 grid_fc2(
            static_cast<unsigned int>(std::max(1, fc2_cols)),
            static_cast<unsigned int>(tokens));
        lerr = out_is_fp32
            ? launch_pdl_aware(
                  qwen::moe::moe_fp8_decode_fc2_combine_kernel<true, WeightView>,
                  grid_fc2, dim3(128), fc2_smem, stream, enable_pdl,
                  mid_f32, w2_view, topk_indices, topk_weights,
                  output, tokens, hidden, inter, num_experts, top_k)
            : launch_pdl_aware(
                  qwen::moe::moe_fp8_decode_fc2_combine_kernel<false, WeightView>,
                  grid_fc2, dim3(128), fc2_smem, stream, enable_pdl,
                  mid_f32, w2_view, topk_indices, topk_weights,
                  output, tokens, hidden, inter, num_experts, top_k);
        return qwen::check_cuda(lerr, gemm_moe, "moe_fp8_decode_fc2_combine_kernel");
    }

    if (tokens < fp8_moe_regime_b_min_tokens()) {
        const int32_t m_tile = qwen::moe::kRegimeAMT;
        if ((rc = qwen_moe_route_tiles(
                 topk_indices, topk_weights, tokens, num_experts, top_k, m_tile,
                 expert_counts, expert_offsets, expert_cursors, expert_tile_offsets,
                 work_tiles, d_num_tiles, grouped_tok, grouped_rw, slot_to_grouped, stream))) {
            return rc;
        }
        float* out_f32 = out_is_fp32
            ? static_cast<float*>(output)
            : static_cast<float*>(grouped_io_alias);
        if ((rc = qwen::check_cuda(
                 cudaMemsetAsync(out_f32, 0, static_cast<size_t>(tokens) * hidden * sizeof(float), stream),
                 gemm_moe, "memset Regime A out_f32"))) {
            return rc;
        }
        const int32_t grid_fc1 = std::min<int32_t>(persistent_ctas, static_cast<int32_t>(max_tiles) * ((inter + 7) >> 3));
        const int32_t grid_fc2 = std::min<int32_t>(persistent_ctas, static_cast<int32_t>(max_tiles) * ((hidden + 7) >> 3));
        cudaError_t lerr = act_is_fp32
            ? launch_pdl_aware(
                  qwen::moe::moe_regime_a_2stage_fc1_kernel<true, WeightView>,
                  dim3(std::max(1, grid_fc1)), dim3(256), 0, stream, enable_pdl,
                  activations, w13_view, grouped_tok,
                  static_cast<const qwen::moe::QwenMoeWorkTile*>(work_tiles),
                  d_num_tiles, mid_f32, hidden, inter)
            : launch_pdl_aware(
                  qwen::moe::moe_regime_a_2stage_fc1_kernel<false, WeightView>,
                  dim3(std::max(1, grid_fc1)), dim3(256), 0, stream, enable_pdl,
                  activations, w13_view, grouped_tok,
                  static_cast<const qwen::moe::QwenMoeWorkTile*>(work_tiles),
                  d_num_tiles, mid_f32, hidden, inter);
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_regime_a_2stage_fc1_kernel"))) return rc;
        lerr = launch_pdl_aware(
            qwen::moe::moe_regime_a_2stage_fc2_kernel<WeightView>,
            dim3(std::max(1, grid_fc2)), dim3(256), 0, stream, enable_pdl,
            mid_f32, grouped_rw,
            static_cast<const qwen::moe::QwenMoeWorkTile*>(work_tiles),
            d_num_tiles, w2_view, grouped_tok, out_f32, hidden, inter);
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_regime_a_2stage_fc2_kernel"))) return rc;
        if (!out_is_fp32) {
            const int64_t total_out = static_cast<int64_t>(tokens) * hidden;
            const int32_t cast_blocks = static_cast<int32_t>(std::min<int64_t>(1024, (total_out + 255) / 256));
            qwen::moe::moe_f32_to_bf16_kernel<<<std::max(1, cast_blocks), 256, 0, stream>>>(
                out_f32, static_cast<uint16_t*>(output), total_out);
            if ((rc = qwen::check_launch(gemm_moe, "moe_f32_to_bf16_kernel"))) return rc;
        }
        return QWEN_CUDA_OK;
    }

    // Regime B (Prefill & C>=4 decode/verify):
    // - SM80 (A100): BF16 Tensor Core mma_m16n8k16 path (unpack FP8 weights -> BF16, zero act quant)
    // - SM89+/SM120a low-M (avg_tok_per_exp < 8, e.g. C=4..64 verify): 3-stage BK=128 BM=16
    //   high-occupancy kernel (128 threads, 3 CTAs/SM, 0 wasted warps, 1 barrier/128K stage)
    // - SM89+/SM120a prefill: adaptive m_tile (32 / 64 / 128)
    const bool use_sm80_bf16_tc = (prop.major == 8 && prop.minor < 9);
    const bool sm89_or_newer = (prop.major >= 9) || (prop.major == 8 && prop.minor >= 9);
    const int32_t avg_tok_per_exp = static_cast<int32_t>(total_pairs / static_cast<size_t>(num_experts));
    bool w_aligned16 = true;
    if constexpr (std::is_same_v<WeightView, qwen::moe::ContiguousFp8Weights>) {
        w_aligned16 = (((reinterpret_cast<uintptr_t>(w13_view.fp8) |
                         reinterpret_cast<uintptr_t>(w2_view.fp8)) & 15u) == 0u);
    }
    const bool use_packed_f32 = qwen::moe::moe_f32x2_packed_enabled() && prop.major >= 10;
    const int32_t moe_tile_ovr = prefill_moe_tile_override();
    // SM120-only BK128 pipeline (default on; override with DRAGHAENGINE_MOE_FP8_PREFILL_BK128=0)
    // for contiguous FP8 prefill (>=1024 tokens & avg_tok_per_exp >= 24, so m_tile=64).
    // Explicit tile overrides and unsupported dims keep the existing path.
    const uint32_t bk128_mode =
        (prop.major == 12 && prop.minor == 0 && tokens >= 1024 && avg_tok_per_exp >= 24 &&
         (moe_tile_ovr == 0) &&
         std::is_same_v<WeightView, qwen::moe::ContiguousFp8Weights> &&
         w_aligned16 && ((hidden & 127) == 0) && ((inter & 127) == 0))
            ? fp8_moe_prefill_bk128_mode()
            : 0u;
    const bool use_bm16_bk128 = !use_sm80_bf16_tc && sm89_or_newer && fp8_moe_bm16_enabled() &&
        (moe_tile_ovr == 0) && (avg_tok_per_exp < 8) &&
        ((hidden & 127) == 0) && ((inter & 127) == 0) && w_aligned16;
    // Narrow the SM120 W4 tile win to large resident FP8 batches. In particular,
    // retain the BM16/32 decode and MTP verify dispatch, unlike a global override.
    const bool use_prefill_bm64 = prop.major == 12 && prop.minor == 0 && tokens >= 4096 &&
        std::is_same_v<WeightView, qwen::moe::ContiguousFp8Weights> && fp8_moe_prefill_bm64_enabled();
    int32_t m_tile_auto = 128;
    if (use_sm80_bf16_tc) {
        m_tile_auto = qwen::moe::kSm80TcBM;
    } else if (use_bm16_bk128) {
        m_tile_auto = 16;
    } else if (avg_tok_per_exp < 24) {
        m_tile_auto = 32;
    } else if (avg_tok_per_exp <= 192 || use_prefill_bm64 || bk128_mode != 0u) {
        m_tile_auto = 64;
    }
    // WS3: override only on SM89+ TC path (branches below key kernel BM on
    // m_tile; SM80 kernel is fixed kSm80TcBM and must keep m_tile==32 to avoid
    // dropping rows past min(m_count,kBM)). 256 clamps to 128 (SMEM asserts).
    const int32_t m_tile = (!use_sm80_bf16_tc && moe_tile_ovr > 0)
        ? std::min<int32_t>(moe_tile_ovr, 128) : m_tile_auto;
    if ((rc = qwen_moe_route_tiles(
             topk_indices, topk_weights, tokens, num_experts, top_k, m_tile,
             expert_counts, expert_offsets, expert_cursors, expert_tile_offsets,
             work_tiles, d_num_tiles, grouped_tok, grouped_rw, slot_to_grouped, stream))) {
        return rc;
    }

    auto* x_fp8_grouped = static_cast<uint8_t*>(grouped_io_alias);
    auto* y_grouped_f32 = static_cast<float*>(grouped_io_alias);
    auto* y_grouped_bf16 = static_cast<uint16_t*>(grouped_io_alias);
    const auto* wt = static_cast<const qwen::moe::QwenMoeWorkTile*>(work_tiles);
    cudaError_t lerr = cudaSuccess;
    bool fc2_output_is_bf16 = false;

    if (use_sm80_bf16_tc) {
        auto* mid_bf16 = reinterpret_cast<uint16_t*>(mid_f32);
        const int32_t fc1_ctas = std::min<int32_t>(
            std::max(1, prop.sm_count * 3),
            static_cast<int32_t>(max_tiles) * ((inter + qwen::moe::kSm80TcBN - 1) / qwen::moe::kSm80TcBN));
        lerr = act_is_fp32
            ? launch_pdl_aware(
                  qwen::moe::moe_regime_b_sm80_bf16_gemm_kernel<true, true, WeightView>,
                  dim3(std::max(1, fc1_ctas)), dim3(256), 0, stream, enable_pdl,
                  activations, wt, d_num_tiles, grouped_tok, w13_view, mid_bf16, inter, hidden)
            : launch_pdl_aware(
                  qwen::moe::moe_regime_b_sm80_bf16_gemm_kernel<true, false, WeightView>,
                  dim3(std::max(1, fc1_ctas)), dim3(256), 0, stream, enable_pdl,
                  activations, wt, d_num_tiles, grouped_tok, w13_view, mid_bf16, inter, hidden);
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_regime_b_sm80_fc1"))) return rc;

        const int32_t fc2_ctas = std::min<int32_t>(
            std::max(1, prop.sm_count * 6),
            static_cast<int32_t>(max_tiles) * ((hidden + qwen::moe::kSm80TcBN - 1) / qwen::moe::kSm80TcBN));
        lerr = launch_pdl_aware(
            qwen::moe::moe_regime_b_sm80_bf16_gemm_kernel<false, false, WeightView>,
            dim3(std::max(1, fc2_ctas)), dim3(256), 0, stream, enable_pdl,
            mid_bf16, wt, d_num_tiles, grouped_tok, w2_view, y_grouped_f32, hidden, inter);
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_regime_b_sm80_fc2"))) return rc;
    } else {
        const int32_t* d_total_valid = expert_offsets + num_experts;
        const int32_t q1_warps = static_cast<int32_t>(std::min<size_t>(2048, (total_pairs * hidden_k128 + 7) / 8));
        lerr = act_is_fp32
            ? launch_pdl_aware(
                  qwen::moe::moe_gather_quant_1x128_fp8_kernel<true>,
                  dim3(std::max(1, q1_warps)), dim3(256), 0, stream, enable_pdl,
                  activations, grouped_tok, d_total_valid, x_fp8_grouped, x_sf_grouped, hidden)
            : launch_pdl_aware(
                  qwen::moe::moe_gather_quant_1x128_fp8_kernel<false>,
                  dim3(std::max(1, q1_warps)), dim3(256), 0, stream, enable_pdl,
                  activations, grouped_tok, d_total_valid, x_fp8_grouped, x_sf_grouped, hidden);
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_gather_quant_1x128_fp8_kernel"))) return rc;

        const int32_t gemm_ctas = std::min<int32_t>(persistent_ctas, static_cast<int32_t>(max_tiles) * 8);

        // Direct NVIDIA CUTLASS SM120 FP8 Groupwise (1x128 x 128x128) Grouped GEMM fast path.
        // Loaded dynamically via dlopen; automatically falls back to bk128/bm16 when unavailable.
        const int cutlass_mode = fp8_moe_cutlass_mode();
        const CutlassMoeSm120Api* cutlass_api = nullptr;
        bool cutlass_fc1_eligible = false;
        bool cutlass_fc2_eligible = false;
        if constexpr (std::is_same_v<WeightView, qwen::moe::ContiguousFp8Weights>) {
            if (cutlass_mode != 0 && prop.major == 12 && prop.minor == 0 &&
                tokens >= 256 && (moe_tile_ovr == 0) && w_aligned16 &&
                ((hidden & 127) == 0) && ((inter & 127) == 0) &&
                total_pairs <= static_cast<size_t>(INT32_MAX)) {
                const auto& api = CutlassMoeSm120Api::get();
                if (api.loaded) {
                    cutlass_api = &api;
                    cutlass_fc2_eligible = true;
                    if (cutlass_mode == 3) {
                        cutlass_fc1_eligible = true;
                    } else if (cutlass_mode == 1) {
                        // Auto policy (verified end-to-end on RTX PRO 6000): direct NVIDIA CUTLASS
                        // SM120 FP8 grouped GEMM wins across all prefill/chunked sizes >= 256
                        // (cuts 4096/256 C=48 TTFT p95 by -356 ms and C=64 by -869 ms).
                        cutlass_fc1_eligible = true;
                    }
                }
            }
        }

        bool did_fused_fc1_quant = false;
        // FC1: <= 30.2 KiB SMEM (3 CTAs/SM) for BM=16 BK=128, or <= 40,448 B SMEM (2 CTAs/SM) for BM>=32
        const int fq_mode = fp8_moe_bk128_fused_quant_mode();
        bool did_cutlass_fc1 = false;
        if constexpr (std::is_same_v<WeightView, qwen::moe::ContiguousFp8Weights>) {
            if (cutlass_fc1_eligible && cutlass_api != nullptr) {
                auto* fc1_bf16 = reinterpret_cast<uint16_t*>(mid_f32);
                const int32_t crc1 = cutlass_api->grouped_gemm_bf16(
                    x_fp8_grouped, w13_view.fp8, x_sf_grouped, w13_view.sf,
                    fc1_bf16, expert_offsets, static_cast<int32_t>(total_pairs),
                    2 * inter, hidden, num_experts, stream);
                if (crc1 == 0) {
                    const int32_t crc2 = cutlass_api->fc1_swiglu_quant_bf16(
                        fc1_bf16, d_total_valid, mid_fp8, mid_sf,
                        static_cast<int32_t>(total_pairs), inter, stream);
                    if (crc2 == 0) {
                        did_cutlass_fc1 = true;
                        did_fused_fc1_quant = true;
                        lerr = cudaSuccess;
                    }
                }
            }
        }
        if (did_cutlass_fc1) {
            // Completed via CUTLASS SM120 FP8 Grouped GEMM + SwiGLU-Quant
        } else if ((bk128_mode & 1u) != 0u && fq_mode != 0 &&
            ((reinterpret_cast<uintptr_t>(mid_fp8) & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(mid_sf) & 3u) == 0u)) {
            lerr = (fq_mode == 2)
                ? qwen::moe::bk128::launch_fc1_fused_quant(
                      x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view,
                      mid_fp8, mid_sf, inter, hidden, stream, enable_pdl)
                : qwen::moe::bk128::launch_fc1_fused_quant_s3(
                      x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view,
                      mid_fp8, mid_sf, inter, hidden, stream, enable_pdl);
            did_fused_fc1_quant = (lerr == cudaSuccess);
        } else if ((bk128_mode & 1u) != 0u) {
            lerr = qwen::moe::bk128::launch_fc1(
                x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view, mid_f32,
                inter, hidden, stream, enable_pdl);
        } else if (m_tile == 16) {
            constexpr size_t smem = qwen::moe::moe_regime_b_bm16_bk128_smem_bytes<32, true>();
            ensure_max_smem_carveout(
                dev,
                reinterpret_cast<const void*>(
                    qwen::moe::moe_regime_b_bm16_bk128_kernel<32, true, WeightView>),
                stream);
            const int32_t bm16_ctas = std::min<int32_t>(
                std::max(1, prop.sm_count * 3),
                static_cast<int32_t>(max_tiles) * (inter / 32));
            lerr = launch_pdl_aware(
                qwen::moe::moe_regime_b_bm16_bk128_kernel<32, true, WeightView>,
                dim3(std::max(1, bm16_ctas)), dim3(128), smem, stream, enable_pdl,
                x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view, mid_f32, inter, hidden);
        } else if (m_tile == 32) {
            constexpr size_t smem = qwen::moe::moe_regime_b_smem_bytes<32, 64, true>();
            if (use_packed_f32) {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<32, 64, true, WeightView, true>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view, mid_f32, inter, hidden);
            } else {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<32, 64, true, WeightView>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view, mid_f32, inter, hidden);
            }
        } else if (m_tile == 64) {
            constexpr size_t smem = qwen::moe::moe_regime_b_smem_bytes<64, 64, true>();
            if (use_packed_f32) {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<64, 64, true, WeightView, true>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view, mid_f32, inter, hidden);
            } else {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<64, 64, true, WeightView>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view, mid_f32, inter, hidden);
            }
        } else {
            constexpr size_t smem = qwen::moe::moe_regime_b_smem_bytes<128, 32, true>();
            if (use_packed_f32) {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<128, 32, true, WeightView, true>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view, mid_f32, inter, hidden);
            } else {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<128, 32, true, WeightView>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view, mid_f32, inter, hidden);
            }
        }
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_regime_b_fc1"))) return rc;

        if (!did_fused_fc1_quant) {
            // Dynamic 1x128 FP8 quant of mid_f32 -> mid_fp8 + mid_sf
            const int32_t q2_warps = static_cast<int32_t>(std::min<size_t>(2048, (total_pairs * inter_k128 + 7) / 8));
            lerr = launch_pdl_aware(
                qwen::moe::moe_quant_1x128_fp8_kernel,
                dim3(std::max(1, q2_warps)), dim3(256), 0, stream, enable_pdl,
                mid_f32, d_total_valid, mid_fp8, mid_sf, inter);
            if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_quant_1x128_fp8_kernel"))) return rc;
        }

        // FC2: CUTLASS SM120 BF16 grouped GEMM primary (halves FC2+scatter DRAM traffic),
        // falling back to bk128_tma2d / bk128 / bm16 / m_tile kernels.
        bool did_cutlass_fc2 = false;
        if constexpr (std::is_same_v<WeightView, qwen::moe::ContiguousFp8Weights>) {
            if (cutlass_fc2_eligible && cutlass_api != nullptr &&
                ((hidden & 7) == 0) &&
                (reinterpret_cast<uintptr_t>(static_cast<const void*>(output)) % 16 == 0)) {
                const int32_t crc = cutlass_api->grouped_gemm_bf16(
                    mid_fp8, w2_view.fp8, mid_sf, w2_view.sf,
                    y_grouped_bf16, expert_offsets, static_cast<int32_t>(total_pairs),
                    hidden, inter, num_experts, stream);
                if (crc == 0) {
                    did_cutlass_fc2 = true;
                    fc2_output_is_bf16 = true;
                    lerr = cudaSuccess;
                }
            }
        }
        if (did_cutlass_fc2) {
            // Completed via CUTLASS SM120 FP8 Grouped GEMM (BF16 output)
        } else if ((bk128_mode & 2u) != 0u) {
            bool did_tma2d_fc2 = false;
            if constexpr (std::is_same_v<WeightView, qwen::moe::ContiguousFp8Weights>) {
                if ((fp8_moe_bk128_tma2d_mode() & 2u) != 0u && total_pairs <= static_cast<size_t>(INT32_MAX)) {
                    lerr = qwen::moe::bk128_tma2d::launch_tma2d<64, 3, false>(
                        mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32,
                        num_experts, static_cast<int32_t>(total_pairs), hidden, inter, stream, enable_pdl);
                    did_tma2d_fc2 = (lerr == cudaSuccess);
                }
            }
            if (!did_tma2d_fc2) {
                lerr = qwen::moe::bk128::launch_fc2(
                    mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32,
                    hidden, inter, stream, enable_pdl);
            }
        } else if (m_tile == 16) {
            constexpr size_t smem = qwen::moe::moe_regime_b_bm16_bk128_smem_bytes<64, false>();
            ensure_max_smem_carveout(
                dev,
                reinterpret_cast<const void*>(
                    qwen::moe::moe_regime_b_bm16_bk128_kernel<64, false, WeightView>),
                stream);
            const int32_t bm16_ctas = std::min<int32_t>(
                std::max(1, prop.sm_count * 3),
                static_cast<int32_t>(max_tiles) * (hidden / 64));
            lerr = launch_pdl_aware(
                qwen::moe::moe_regime_b_bm16_bk128_kernel<64, false, WeightView>,
                dim3(std::max(1, bm16_ctas)), dim3(128), smem, stream, enable_pdl,
                mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32, hidden, inter);
        } else if (m_tile == 32) {
            constexpr size_t smem = qwen::moe::moe_regime_b_smem_bytes<32, 128, false>();
            if (use_packed_f32) {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<32, 128, false, WeightView, true>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32, hidden, inter);
            } else {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<32, 128, false, WeightView>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32, hidden, inter);
            }
        } else if (m_tile == 64) {
            constexpr size_t smem = qwen::moe::moe_regime_b_smem_bytes<64, 128, false>();
            if (use_packed_f32) {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<64, 128, false, WeightView, true>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32, hidden, inter);
            } else {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<64, 128, false, WeightView>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32, hidden, inter);
            }
        } else {
            constexpr size_t smem = qwen::moe::moe_regime_b_smem_bytes<128, 64, false>();
            if (use_packed_f32) {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<128, 64, false, WeightView, true>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32, hidden, inter);
            } else {
                lerr = launch_pdl_aware(
                    qwen::moe::moe_regime_b_gemm_kernel<128, 64, false, WeightView>,
                    dim3(std::max(1, gemm_ctas)), dim3(256), smem, stream, enable_pdl,
                    mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32, hidden, inter);
            }
        }
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_regime_b_fc2"))) return rc;
    }

    // Weighted scatter-combine: BF16x8 vectorized path when CUTLASS FC2 wrote BF16,
    // else FP32 float4 / scalar path.
    const size_t total_out = static_cast<size_t>(tokens) * hidden;
    if (fc2_output_is_bf16) {
        const size_t total8 = total_out / 8;
        const int32_t comb_blocks = static_cast<int32_t>(std::min<size_t>(1024, (total8 + 255) / 256));
        lerr = out_is_fp32
            ? launch_pdl_aware(
                  qwen::moe::moe_scatter_combine_bf16_v8_kernel<true>,
                  dim3(std::max(1, comb_blocks)), dim3(256), 0, stream, enable_pdl,
                  y_grouped_bf16, slot_to_grouped, grouped_rw, output, tokens, hidden, top_k)
            : launch_pdl_aware(
                  qwen::moe::moe_scatter_combine_bf16_v8_kernel<false>,
                  dim3(std::max(1, comb_blocks)), dim3(256), 0, stream, enable_pdl,
                  y_grouped_bf16, slot_to_grouped, grouped_rw, output, tokens, hidden, top_k);
        return qwen::check_cuda(lerr, gemm_moe, "moe_scatter_combine_bf16_v8_kernel");
    }
    static const bool scatter_f4_env = [] {
        const char* v = std::getenv("DRAGHAENGINE_MOE_SCATTER_F4");
        return !v || !v[0] || std::strcmp(v, "0") != 0;
    }();
    const bool use_f4 = scatter_f4_env && (hidden % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(static_cast<const void*>(y_grouped_f32)) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(static_cast<const void*>(output)) % 16 == 0);
    if (use_f4) {
        const size_t total4 = total_out / 4;
        const int32_t comb_blocks = static_cast<int32_t>(std::min<size_t>(1024, (total4 + 255) / 256));
        if (use_packed_f32) {
            lerr = out_is_fp32
                ? launch_pdl_aware(
                      qwen::moe::moe_scatter_combine_f4_packed_kernel<true>,
                      dim3(std::max(1, comb_blocks)), dim3(256), 0, stream, enable_pdl,
                      y_grouped_f32, slot_to_grouped, grouped_rw, output, tokens, hidden, top_k)
                : launch_pdl_aware(
                      qwen::moe::moe_scatter_combine_f4_packed_kernel<false>,
                      dim3(std::max(1, comb_blocks)), dim3(256), 0, stream, enable_pdl,
                      y_grouped_f32, slot_to_grouped, grouped_rw, output, tokens, hidden, top_k);
        } else {
            lerr = out_is_fp32
                ? launch_pdl_aware(
                      qwen::moe::moe_scatter_combine_f4_kernel<true>,
                      dim3(std::max(1, comb_blocks)), dim3(256), 0, stream, enable_pdl,
                      y_grouped_f32, slot_to_grouped, grouped_rw, output, tokens, hidden, top_k)
                : launch_pdl_aware(
                      qwen::moe::moe_scatter_combine_f4_kernel<false>,
                      dim3(std::max(1, comb_blocks)), dim3(256), 0, stream, enable_pdl,
                      y_grouped_f32, slot_to_grouped, grouped_rw, output, tokens, hidden, top_k);
        }
    } else {
        const int32_t comb_blocks = static_cast<int32_t>(std::min<size_t>(1024, (total_out + 255) / 256));
        lerr = out_is_fp32
            ? launch_pdl_aware(
                  qwen::moe::moe_scatter_combine_kernel<true>,
                  dim3(std::max(1, comb_blocks)), dim3(256), 0, stream, enable_pdl,
                  y_grouped_f32, slot_to_grouped, grouped_rw, output, tokens, hidden, top_k)
            : launch_pdl_aware(
                  qwen::moe::moe_scatter_combine_kernel<false>,
                  dim3(std::max(1, comb_blocks)), dim3(256), 0, stream, enable_pdl,
                  y_grouped_f32, slot_to_grouped, grouped_rw, output, tokens, hidden, top_k);
    }
    return qwen::check_cuda(lerr, gemm_moe, "moe_scatter_combine_kernel");
}

} // namespace

extern "C" int32_t qwen_moe_fp8_forward(
    const void* activations, const uint8_t* w13_fp8, const float* w13_scale_inv,
    const uint8_t* w2_fp8, const float* w2_scale_inv,
    const int32_t* topk_indices, const float* topk_weights, void* output,
    int32_t tokens, int32_t hidden, int32_t inter, int32_t num_experts, int32_t top_k,
    int32_t act_is_fp32, int32_t out_is_fp32,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    if (!activations || !w13_fp8 || !w13_scale_inv || !w2_fp8 || !w2_scale_inv ||
        !topk_indices || !topk_weights || !output) {
        return qwen::set_error(gemm_moe, "qwen_moe_fp8_forward pointers must be non-null");
    }
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || num_experts <= 0 || top_k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_moe_fp8_forward dimensions must be positive");
    }

    const int64_t w13_k_blocks = (hidden + 127) >> 7;
    const int64_t w13_n_blocks = (2 * inter + 127) >> 7;
    const int64_t w2_k_blocks = (inter + 127) >> 7;
    const int64_t w2_n_blocks = (hidden + 127) >> 7;
    const qwen::moe::ContiguousFp8Weights w13_view{
        w13_fp8, w13_scale_inv,
        static_cast<int64_t>(2 * inter) * hidden,
        w13_n_blocks * w13_k_blocks};
    const qwen::moe::ContiguousFp8Weights w2_view{
        w2_fp8, w2_scale_inv,
        static_cast<int64_t>(hidden) * inter,
        w2_n_blocks * w2_k_blocks};
    return moe_fp8_forward_impl(
        activations, w13_view, w2_view,
        topk_indices, topk_weights, output,
        tokens, hidden, inter, num_experts, top_k,
        act_is_fp32, out_is_fp32, workspace, workspace_bytes, stream);
}

extern "C" int32_t qwen_moe_fp8_forward_ptrs(
    const void* activations,
    const uint8_t* const* w13_ptrs, const float* const* w13_sf_ptrs,
    const uint8_t* const* w2_ptrs, const float* const* w2_sf_ptrs,
    const int32_t* topk_indices, const float* topk_weights, void* output,
    int32_t tokens, int32_t hidden, int32_t inter, int32_t num_experts, int32_t top_k,
    int32_t act_is_fp32, int32_t out_is_fp32,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    if (!activations || !w13_ptrs || !w13_sf_ptrs || !w2_ptrs || !w2_sf_ptrs ||
        !topk_indices || !topk_weights || !output) {
        return qwen::set_error(gemm_moe, "qwen_moe_fp8_forward_ptrs pointers must be non-null");
    }
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || num_experts <= 0 || top_k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_moe_fp8_forward_ptrs dimensions must be positive");
    }

    const qwen::moe::PtrTableFp8Weights w13_view{w13_ptrs, w13_sf_ptrs};
    const qwen::moe::PtrTableFp8Weights w2_view{w2_ptrs, w2_sf_ptrs};
    return moe_fp8_forward_impl(
        activations, w13_view, w2_view,
        topk_indices, topk_weights, output,
        tokens, hidden, inter, num_experts, top_k,
        act_is_fp32, out_is_fp32, workspace, workspace_bytes, stream);
}

extern "C" int32_t qwen_quantize_moe_fp8_to_nvfp4(
    const uint8_t* w_fp8, const float* w_scale_inv,
    uint8_t* w_fp4, uint8_t* w_block_scales, float* global_scales,
    int32_t num_experts, int32_t n, int32_t k, int32_t num_halves,
    cudaStream_t stream) {
    if (!w_fp8 || !w_scale_inv || !w_fp4 || !w_block_scales || !global_scales) {
        return qwen::set_error(gemm_moe, "qwen_quantize_moe_fp8_to_nvfp4 pointers must be non-null");
    }
    if (num_experts <= 0 || n <= 0 || k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_quantize_moe_fp8_to_nvfp4 dimensions must be positive");
    }
    if (num_halves != 1 && num_halves != 2) {
        return qwen::set_error(gemm_moe, "qwen_quantize_moe_fp8_to_nvfp4 requires num_halves == 1 or 2");
    }
    if ((n % num_halves) != 0 || (k % 16) != 0) {
        return qwen::set_error(gemm_moe, "qwen_quantize_moe_fp8_to_nvfp4 requires k % 16 == 0 and n % num_halves == 0");
    }

    const int32_t qmode = nvfp4_quant_mode();
    const int32_t tasks = num_experts * num_halves;
    qwen_moe_nvfp4::moe_fp8_expert_amax_kernel<<<dim3(static_cast<unsigned int>(tasks)), dim3(256), 0, stream>>>(
        w_fp8, w_scale_inv, global_scales, num_experts, n, k, num_halves, qmode);
    int rc = qwen::check_launch(gemm_moe, "moe_fp8_expert_amax_kernel");
    if (rc) return rc;

    const int64_t total_blocks = static_cast<int64_t>(num_experts) * n * (k >> 4);
    const int64_t pack_blocks = (total_blocks + 255) / 256;
    if (pack_blocks > 0) {
        qwen_moe_nvfp4::moe_fp8_to_nvfp4_pack_kernel<<<dim3(static_cast<unsigned int>(pack_blocks)), dim3(256), 0, stream>>>(
            w_fp8, w_scale_inv, global_scales, w_fp4, w_block_scales, num_experts, n, k, num_halves, qmode);
        if ((rc = qwen::check_launch(gemm_moe, "moe_fp8_to_nvfp4_pack_kernel"))) return rc;
    }
    return QWEN_CUDA_OK;
}

namespace {

template <int kBM, typename WeightView>
int32_t launch_bf16tc_pair(
    const void* activations, WeightView w13_view, WeightView w2_view,
    const float* grouped_rw, const int32_t* grouped_tok,
    const qwen::moe::QwenMoeWorkTile* wt, const int32_t* d_num_tiles,
    uint16_t* mid_bf16, float* out_f32,
    int32_t hidden, int32_t inter, int32_t grid_fc1, int32_t grid_fc2,
    bool act_is_fp32, bool enable_pdl, cudaStream_t stream) {
    cudaError_t err = act_is_fp32
        ? launch_pdl_aware(
              qwen_moe_nvfp4::moe_nvfp4_bf16tc_gemm_kernel<kBM, true, true, WeightView>,
              dim3(std::max(1, grid_fc1)), dim3(256), 0, stream, enable_pdl,
              activations, w13_view, grouped_rw, grouped_tok, wt, d_num_tiles, mid_bf16, inter, hidden)
        : launch_pdl_aware(
              qwen_moe_nvfp4::moe_nvfp4_bf16tc_gemm_kernel<kBM, true, false, WeightView>,
              dim3(std::max(1, grid_fc1)), dim3(256), 0, stream, enable_pdl,
              activations, w13_view, grouped_rw, grouped_tok, wt, d_num_tiles, mid_bf16, inter, hidden);
    if (int32_t e = qwen::check_cuda(err, gemm_moe, "moe_nvfp4_bf16tc_fc1")) return e;
    err = launch_pdl_aware(
        qwen_moe_nvfp4::moe_nvfp4_bf16tc_gemm_kernel<kBM, false, false, WeightView>,
        dim3(std::max(1, grid_fc2)), dim3(256), 0, stream, enable_pdl,
        mid_bf16, w2_view, grouped_rw, grouped_tok, wt, d_num_tiles, out_f32, hidden, inter);
    return qwen::check_cuda(err, gemm_moe, "moe_nvfp4_bf16tc_fc2");
}

template <typename WeightView>
int32_t moe_nvfp4_forward_impl(
    const void* activations, WeightView w13_view, WeightView w2_view,
    const int32_t* topk_indices, const float* topk_weights, void* output,
    int32_t tokens, int32_t hidden, int32_t inter, int32_t num_experts, int32_t top_k,
    int32_t act_is_fp32, int32_t out_is_fp32,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    int64_t req_bytes = 0;
    int rc = qwen_moe_fp8_workspace_bytes(tokens, hidden, inter, num_experts, top_k, &req_bytes);
    if (rc) return rc;

    const int dev = current_device_id();
    void* ws = workspace;
    if (!ws) {
        if ((rc = qwen::check_cuda(
                 acquire_cached_workspace(dev, static_cast<size_t>(req_bytes), &ws),
                 gemm_moe, "acquire cached workspace"))) {
            return rc;
        }
    } else if (workspace_bytes < static_cast<size_t>(req_bytes)) {
        return qwen::set_error(gemm_moe, "provided workspace_bytes is smaller than required");
    }

    uint8_t* cursor = static_cast<uint8_t*>(ws);
    auto alloc_ws = [&](size_t sz) -> void* {
        void* p = cursor;
        cursor += align_up_256(sz);
        return p;
    };

    const size_t total_pairs = static_cast<size_t>(tokens) * static_cast<size_t>(top_k);
    const size_t max_tiles = total_pairs + static_cast<size_t>(num_experts);
    const size_t hidden_k128 = static_cast<size_t>((hidden + 127) >> 7);
    const size_t inter_k128 = static_cast<size_t>((inter + 127) >> 7);

    auto* expert_counts = static_cast<int32_t*>(alloc_ws(static_cast<size_t>(num_experts) * sizeof(int32_t)));
    auto* expert_offsets = static_cast<int32_t*>(alloc_ws(static_cast<size_t>(num_experts + 1) * sizeof(int32_t)));
    auto* expert_cursors = static_cast<int32_t*>(alloc_ws(static_cast<size_t>(num_experts) * sizeof(int32_t)));
    auto* expert_tile_offsets = static_cast<int32_t*>(alloc_ws(static_cast<size_t>(num_experts) * sizeof(int32_t)));
    auto* d_num_tiles = static_cast<int32_t*>(alloc_ws(sizeof(int32_t)));
    auto* work_tiles = alloc_ws(max_tiles * sizeof(qwen::moe::QwenMoeWorkTile));
    auto* grouped_tok = static_cast<int32_t*>(alloc_ws(total_pairs * sizeof(int32_t)));
    auto* grouped_rw = static_cast<float*>(alloc_ws(total_pairs * sizeof(float)));
    auto* slot_to_grouped = static_cast<int32_t*>(alloc_ws(total_pairs * sizeof(int32_t)));

    const size_t grouped_io_bytes = std::max(
        total_pairs * static_cast<size_t>(hidden) * sizeof(float),
        static_cast<size_t>(tokens) * static_cast<size_t>(hidden) * sizeof(float));
    void* grouped_io_alias = alloc_ws(grouped_io_bytes);
    (void)alloc_ws(total_pairs * hidden_k128 * sizeof(float)); // x_sf_grouped slot parity
    auto* mid_f32 = static_cast<float*>(alloc_ws(total_pairs * static_cast<size_t>(inter) * sizeof(float)));
    auto* mid_fp8_alias = static_cast<uint8_t*>(alloc_ws(total_pairs * static_cast<size_t>(inter)));
    auto* mid_sf_alias = static_cast<float*>(alloc_ws(total_pairs * inter_k128 * sizeof(float)));

    const DevicePropCache prop = get_device_props(dev);
    const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
    const int32_t persistent_ctas = std::max(1, prop.sm_count * 2);

    const int32_t direct_decode_max_tokens = (prop.sm_count >= 128) ? 32 : 8;
    if (tokens <= direct_decode_max_tokens && top_k <= 32) {
        const size_t fc1_smem =
            static_cast<size_t>(qwen_moe_nvfp4::nvfp4_pad72_elems(hidden)) * sizeof(uint16_t);
        const int32_t exp_batch = std::min(top_k, qwen_moe_nvfp4::kNvfp4DecodeFc2ExpBatch);
        const size_t fc2_smem = static_cast<size_t>(exp_batch) *
            (qwen_moe_nvfp4::kNvfp4DecodeFc2StrideH * sizeof(uint16_t) + sizeof(int32_t) + sizeof(float));
        const bool high_sm = (prop.sm_count >= 100);
        const bool evict_first = (tokens == 1) || (prop.major < 12);

        auto launch_fc1 = [&](auto rows_tag, auto evict_tag) -> int32_t {
            constexpr int kRows = decltype(rows_tag)::value;
            constexpr bool kEvict = decltype(evict_tag)::value;
            const void* fc1_fn = act_is_fp32
                ? reinterpret_cast<const void*>(qwen_moe_nvfp4::moe_nvfp4_decode_fc1_direct_kernel<true, WeightView, kRows, kEvict>)
                : reinterpret_cast<const void*>(qwen_moe_nvfp4::moe_nvfp4_decode_fc1_direct_kernel<false, WeightView, kRows, kEvict>);
            if (prop.major >= 8) {
                if (int err_rc = qwen::check_cuda(
                        ensure_max_smem_carveout(dev, fc1_fn, stream),
                        gemm_moe, "nvfp4 fc1 carveout")) {
                    return err_rc;
                }
            }
            if (fc1_smem > 49152) {
                if (int err_rc = qwen::check_cuda(
                        cudaFuncSetAttribute(fc1_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(fc1_smem)),
                        gemm_moe, "nvfp4 fc1 smem")) {
                    return err_rc;
                }
            }
            constexpr int32_t kColsPerCta = 4 * kRows;
            const int32_t fc1_cols = (inter + kColsPerCta - 1) / kColsPerCta;
            const dim3 grid_fc1(
                static_cast<unsigned int>(std::max(1, fc1_cols)),
                static_cast<unsigned int>(tokens * top_k));
            const cudaError_t lerr = act_is_fp32
                ? launch_pdl_aware(
                      qwen_moe_nvfp4::moe_nvfp4_decode_fc1_direct_kernel<true, WeightView, kRows, kEvict>,
                      grid_fc1, dim3(128), fc1_smem, stream, enable_pdl,
                      activations, w13_view, topk_indices, topk_weights, mid_f32,
                      tokens, hidden, inter, num_experts, top_k)
                : launch_pdl_aware(
                      qwen_moe_nvfp4::moe_nvfp4_decode_fc1_direct_kernel<false, WeightView, kRows, kEvict>,
                      grid_fc1, dim3(128), fc1_smem, stream, enable_pdl,
                      activations, w13_view, topk_indices, topk_weights, mid_f32,
                      tokens, hidden, inter, num_experts, top_k);
            return qwen::check_cuda(lerr, gemm_moe, "moe_nvfp4_decode_fc1_direct_kernel");
        };

        auto launch_fc2 = [&](auto warps_tag, auto cols_tag, auto evict_tag) -> int32_t {
            constexpr int kWarps = decltype(warps_tag)::value;
            constexpr int kCols = decltype(cols_tag)::value;
            constexpr bool kEvict = decltype(evict_tag)::value;
            const void* fc2_fn = out_is_fp32
                ? reinterpret_cast<const void*>(qwen_moe_nvfp4::moe_nvfp4_decode_fc2_combine_kernel<true, WeightView, kWarps, kCols, kEvict>)
                : reinterpret_cast<const void*>(qwen_moe_nvfp4::moe_nvfp4_decode_fc2_combine_kernel<false, WeightView, kWarps, kCols, kEvict>);
            if (prop.major >= 8) {
                if (int err_rc = qwen::check_cuda(
                        ensure_max_smem_carveout(dev, fc2_fn, stream),
                        gemm_moe, "nvfp4 fc2 carveout")) {
                    return err_rc;
                }
            }
            if (fc2_smem > 49152) {
                if (int err_rc = qwen::check_cuda(
                        cudaFuncSetAttribute(fc2_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(fc2_smem)),
                        gemm_moe, "nvfp4 fc2 smem")) {
                    return err_rc;
                }
            }
            constexpr int32_t kColsPerCta = kWarps * kCols;
            const int32_t fc2_cols = (hidden + kColsPerCta - 1) / kColsPerCta;
            const dim3 grid_fc2(
                static_cast<unsigned int>(std::max(1, fc2_cols)),
                static_cast<unsigned int>(tokens));
            const cudaError_t lerr = out_is_fp32
                ? launch_pdl_aware(
                      qwen_moe_nvfp4::moe_nvfp4_decode_fc2_combine_kernel<true, WeightView, kWarps, kCols, kEvict>,
                      grid_fc2, dim3(kWarps * 32), fc2_smem, stream, enable_pdl,
                      mid_f32, w2_view, topk_indices, topk_weights, output,
                      tokens, hidden, inter, num_experts, top_k)
                : launch_pdl_aware(
                      qwen_moe_nvfp4::moe_nvfp4_decode_fc2_combine_kernel<false, WeightView, kWarps, kCols, kEvict>,
                      grid_fc2, dim3(kWarps * 32), fc2_smem, stream, enable_pdl,
                      mid_f32, w2_view, topk_indices, topk_weights, output,
                      tokens, hidden, inter, num_experts, top_k);
            return qwen::check_cuda(lerr, gemm_moe, "moe_nvfp4_decode_fc2_combine_kernel");
        };

        auto dispatch_pair = [&](auto rows_tag, auto warps_tag, auto cols_tag) -> int32_t {
            if (evict_first) {
                if (int err_rc = launch_fc1(rows_tag, std::true_type{})) return err_rc;
                return launch_fc2(warps_tag, cols_tag, std::true_type{});
            }
            if (int err_rc = launch_fc1(rows_tag, std::false_type{})) return err_rc;
            return launch_fc2(warps_tag, cols_tag, std::false_type{});
        };

        if (prop.sm_count >= 128 && tokens == 1) {
            // RTX PRO 6000 (188 SMs): FC1 512 CTAs (kRows=2, exact divisor of 512),
            // FC2 512 CTAs (kWarps=4, kCols=1, 0 idle SMs, 0 serial col stalls, 9.1 KiB SMEM).
            return dispatch_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
        } else if (prop.sm_count >= 128 && tokens >= 4) {
            // RTX PRO 6000 tokens 4..32 (DFlash 2 M=8/16/32 verify at c=1/2/4):
            // Group pairs sharing the same expert into chunks of up to 8 (zero host sync)
            // so duplicate expert FC1 & FC2 weights are read & decoded ONCE per group instead of
            // 1 token at a time, cutting active CTAs & weight traffic across both FC1 and FC2.
            if (tokens <= 32 && num_experts <= 256 && (tokens * top_k) <= 256) {
                static_assert(
                    2 * sizeof(qwen::moe::QwenMoeWorkTile) >=
                        static_cast<size_t>(qwen_moe_nvfp4::kNvfp4SmallGrpMax) * sizeof(int32_t),
                    "work_tiles alias must hold kNvfp4SmallGrpMax int32_t per group (num_groups <= (total_pairs + num_experts) / 2)");
                int32_t* grp_expert = grouped_tok;
                int32_t* grp_count = slot_to_grouped;
                int32_t* grp_pairs = reinterpret_cast<int32_t*>(work_tiles);
                int32_t* d_num_groups = d_num_tiles;

                const bool use_grouped_fc2 = moe_grouped_fc2_enabled();
                const bool use_s33_decode = moe_s33_decode_enabled();
                float* gfc2_out_f32 = out_is_fp32
                    ? static_cast<float*>(output)
                    : static_cast<float*>(grouped_io_alias);

                if (use_s33_decode) {
                    auto run_s33_grouped = [&](auto max_grp_tag) -> int32_t {
                        constexpr int kMaxGrp = decltype(max_grp_tag)::value;
                        const int64_t total_out = static_cast<int64_t>(tokens) * hidden;
                        int32_t zero_blocks = 0;
                        if (use_grouped_fc2) {
                            const int64_t zero_work = ((total_out & 3) == 0 &&
                                ((reinterpret_cast<uintptr_t>(gfc2_out_f32) & 15u) == 0u))
                                ? std::max<int64_t>(1, total_out >> 2) : total_out;
                            zero_blocks = static_cast<int32_t>(
                                std::min<int64_t>(1024, (zero_work + 255) / 256));
                        }
                        const cudaError_t perr = launch_pdl_aware(
                            qwen_moe_nvfp4::moe_nvfp4_small_group_plan_zero_kernel<kMaxGrp>,
                            dim3(static_cast<unsigned int>(1 + zero_blocks)), dim3(256), 0, stream, enable_pdl,
                            topk_indices, topk_weights,
                            grp_expert, grp_count, grp_pairs, d_num_groups,
                            static_cast<int32_t>(total_pairs), num_experts,
                            use_grouped_fc2 ? gfc2_out_f32 : nullptr,
                            use_grouped_fc2 ? total_out : int64_t{0});
                        if (int err_rc = qwen::check_cuda(perr, gemm_moe, "moe_nvfp4_small_group_plan_zero_kernel")) {
                            return err_rc;
                        }

                        const void* gfc1_fn = act_is_fp32
                            ? reinterpret_cast<const void*>(
                                  qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc1_s33_kernel<true, WeightView, kMaxGrp, 1024, false>)
                            : reinterpret_cast<const void*>(
                                  qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc1_s33_kernel<false, WeightView, kMaxGrp, 1024, false>);
                        if (prop.major >= 8) {
                            if (int err_rc = qwen::check_cuda(
                                    ensure_max_smem_carveout(dev, gfc1_fn, stream),
                                    gemm_moe, "nvfp4 grouped fc1 s33 carveout")) {
                                return err_rc;
                            }
                        }
                        const int32_t fc1_cols = (inter + 7) >> 3;
                        const dim3 grid_fc1(
                            static_cast<unsigned int>(std::max(1, fc1_cols)),
                            static_cast<unsigned int>(total_pairs));
                        const cudaError_t lerr = act_is_fp32
                            ? launch_pdl_aware(
                                  qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc1_s33_kernel<true, WeightView, kMaxGrp, 1024, false>,
                                  grid_fc1, dim3(128), 0, stream, enable_pdl,
                                  activations, w13_view, grp_expert, grp_count, grp_pairs, d_num_groups,
                                  mid_f32, hidden, inter, top_k)
                            : launch_pdl_aware(
                                  qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc1_s33_kernel<false, WeightView, kMaxGrp, 1024, false>,
                                  grid_fc1, dim3(128), 0, stream, enable_pdl,
                                  activations, w13_view, grp_expert, grp_count, grp_pairs, d_num_groups,
                                  mid_f32, hidden, inter, top_k);
                        if (int err_rc = qwen::check_cuda(lerr, gemm_moe, "moe_nvfp4_grouped_decode_fc1_s33_kernel")) {
                            return err_rc;
                        }

                        if (use_grouped_fc2) {
                            constexpr int kFc2Warps = 4;
                            constexpr int kFc2ColsPerHw = 2;
                            constexpr int32_t kFc2ColsPerCta = kFc2Warps * 2 * kFc2ColsPerHw;
                            const int32_t fc2_cols = (hidden + kFc2ColsPerCta - 1) / kFc2ColsPerCta;
                            const dim3 grid_fc2(
                                static_cast<unsigned int>(std::max(1, fc2_cols)),
                                static_cast<unsigned int>(total_pairs));
                            const cudaError_t f2err = evict_first
                                ? launch_pdl_aware(
                                      qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc2_kernel<WeightView, kFc2Warps, kFc2ColsPerHw, true, kMaxGrp>,
                                      grid_fc2, dim3(kFc2Warps * 32), 0, stream, enable_pdl,
                                      mid_f32, w2_view, topk_weights,
                                      grp_expert, grp_count, grp_pairs, d_num_groups,
                                      gfc2_out_f32, hidden, inter, top_k)
                                : launch_pdl_aware(
                                      qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc2_kernel<WeightView, kFc2Warps, kFc2ColsPerHw, false, kMaxGrp>,
                                      grid_fc2, dim3(kFc2Warps * 32), 0, stream, enable_pdl,
                                      mid_f32, w2_view, topk_weights,
                                      grp_expert, grp_count, grp_pairs, d_num_groups,
                                      gfc2_out_f32, hidden, inter, top_k);
                            if (int err_rc = qwen::check_cuda(f2err, gemm_moe, "moe_nvfp4_grouped_decode_fc2_kernel")) {
                                return err_rc;
                            }
                            if (!out_is_fp32) {
                                const bool vec8 = ((total_out & 7) == 0) &&
                                    ((reinterpret_cast<uintptr_t>(gfc2_out_f32) & 15u) == 0u) &&
                                    ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);
                                const bool vec4 = ((total_out & 3) == 0) &&
                                    ((reinterpret_cast<uintptr_t>(gfc2_out_f32) & 15u) == 0u) &&
                                    ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u);
                                const int64_t cast_work = vec8
                                    ? std::max<int64_t>(1, total_out >> 3)
                                    : (vec4 ? std::max<int64_t>(1, total_out >> 2) : total_out);
                                const int32_t cast_blocks = static_cast<int32_t>(
                                    std::min<int64_t>(1024, (cast_work + 255) / 256));
                                const cudaError_t cerr = launch_pdl_aware(
                                    qwen_moe_nvfp4::moe_nvfp4_f32_to_bf16_kernel,
                                    dim3(std::max(1, cast_blocks)), dim3(256), 0, stream, enable_pdl,
                                    gfc2_out_f32, static_cast<uint16_t*>(output), total_out);
                                if (int err_rc = qwen::check_cuda(cerr, gemm_moe, "moe_nvfp4_f32_to_bf16_kernel")) {
                                    return err_rc;
                                }
                            }
                            return QWEN_CUDA_OK;
                        }

                        if (evict_first) {
                            return launch_fc2(
                                std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::true_type{});
                        }
                        return launch_fc2(
                            std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::false_type{});
                    };

                    if (tokens <= 12) {
                        return run_s33_grouped(std::integral_constant<int, 4>{});
                    }
                    return run_s33_grouped(std::integral_constant<int, 8>{});
                }

                if (use_grouped_fc2) {
                    const int64_t total_out = static_cast<int64_t>(tokens) * hidden;
                    const int64_t zero_work = ((total_out & 3) == 0 &&
                        ((reinterpret_cast<uintptr_t>(gfc2_out_f32) & 15u) == 0u))
                        ? std::max<int64_t>(1, total_out >> 2) : total_out;
                    const int32_t zero_blocks = static_cast<int32_t>(
                        std::min<int64_t>(1024, (zero_work + 255) / 256));
                    const cudaError_t zerr = launch_pdl_aware(
                        qwen_moe_nvfp4::moe_nvfp4_zero_f32_kernel,
                        dim3(std::max(1, zero_blocks)), dim3(256), 0, stream, enable_pdl,
                        gfc2_out_f32, total_out);
                    if (int err_rc = qwen::check_cuda(zerr, gemm_moe, "moe_nvfp4_zero_f32_kernel")) {
                        return err_rc;
                    }
                }

                const cudaError_t perr = launch_pdl_aware(
                    qwen_moe_nvfp4::moe_nvfp4_small_group_plan_kernel,
                    dim3(1), dim3(256), 0, stream, enable_pdl,
                    topk_indices, topk_weights,
                    grp_expert, grp_count, grp_pairs, d_num_groups,
                    static_cast<int32_t>(total_pairs), num_experts);
                if (int err_rc = qwen::check_cuda(perr, gemm_moe, "moe_nvfp4_small_group_plan_kernel")) {
                    return err_rc;
                }

                constexpr int kRows = 2;
                const void* gfc1_fn = act_is_fp32
                    ? reinterpret_cast<const void*>(qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc1_kernel<true, WeightView, kRows>)
                    : reinterpret_cast<const void*>(qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc1_kernel<false, WeightView, kRows>);
                if (prop.major >= 8) {
                    if (int err_rc = qwen::check_cuda(
                            ensure_max_smem_carveout(dev, gfc1_fn, stream),
                            gemm_moe, "nvfp4 grouped fc1 carveout")) {
                        return err_rc;
                    }
                }
                constexpr int32_t kColsPerCta = 4 * kRows;
                const int32_t fc1_cols = (inter + kColsPerCta - 1) / kColsPerCta;
                const dim3 grid_fc1(
                    static_cast<unsigned int>(std::max(1, fc1_cols)),
                    static_cast<unsigned int>(total_pairs));
                const cudaError_t lerr = act_is_fp32
                    ? launch_pdl_aware(
                          qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc1_kernel<true, WeightView, kRows>,
                          grid_fc1, dim3(128), 0, stream, enable_pdl,
                          activations, w13_view, grp_expert, grp_count, grp_pairs, d_num_groups,
                          mid_f32, hidden, inter, top_k)
                    : launch_pdl_aware(
                          qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc1_kernel<false, WeightView, kRows>,
                          grid_fc1, dim3(128), 0, stream, enable_pdl,
                          activations, w13_view, grp_expert, grp_count, grp_pairs, d_num_groups,
                          mid_f32, hidden, inter, top_k);
                if (int err_rc = qwen::check_cuda(lerr, gemm_moe, "moe_nvfp4_grouped_decode_fc1_kernel")) {
                    return err_rc;
                }

                if (use_grouped_fc2) {
                    constexpr int kFc2Warps = 4;
                    constexpr int kFc2ColsPerHw = 2;
                    constexpr int32_t kFc2ColsPerCta = kFc2Warps * 2 * kFc2ColsPerHw;
                    const int32_t fc2_cols = (hidden + kFc2ColsPerCta - 1) / kFc2ColsPerCta;
                    const dim3 grid_fc2(
                        static_cast<unsigned int>(std::max(1, fc2_cols)),
                        static_cast<unsigned int>(total_pairs));
                    const cudaError_t f2err = evict_first
                        ? launch_pdl_aware(
                              qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc2_kernel<WeightView, kFc2Warps, kFc2ColsPerHw, true>,
                              grid_fc2, dim3(kFc2Warps * 32), 0, stream, enable_pdl,
                              mid_f32, w2_view, topk_weights,
                              grp_expert, grp_count, grp_pairs, d_num_groups,
                              gfc2_out_f32, hidden, inter, top_k)
                        : launch_pdl_aware(
                              qwen_moe_nvfp4::moe_nvfp4_grouped_decode_fc2_kernel<WeightView, kFc2Warps, kFc2ColsPerHw, false>,
                              grid_fc2, dim3(kFc2Warps * 32), 0, stream, enable_pdl,
                              mid_f32, w2_view, topk_weights,
                              grp_expert, grp_count, grp_pairs, d_num_groups,
                              gfc2_out_f32, hidden, inter, top_k);
                    if (int err_rc = qwen::check_cuda(f2err, gemm_moe, "moe_nvfp4_grouped_decode_fc2_kernel")) {
                        return err_rc;
                    }
                    if (!out_is_fp32) {
                        const int64_t total_out = static_cast<int64_t>(tokens) * hidden;
                        const int64_t cast_work = ((total_out & 3) == 0 &&
                            ((reinterpret_cast<uintptr_t>(gfc2_out_f32) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u))
                            ? std::max<int64_t>(1, total_out >> 2) : total_out;
                        const int32_t cast_blocks = static_cast<int32_t>(
                            std::min<int64_t>(1024, (cast_work + 255) / 256));
                        const cudaError_t cerr = launch_pdl_aware(
                            qwen_moe_nvfp4::moe_nvfp4_f32_to_bf16_kernel,
                            dim3(std::max(1, cast_blocks)), dim3(256), 0, stream, enable_pdl,
                            gfc2_out_f32, static_cast<uint16_t*>(output), total_out);
                        if (int err_rc = qwen::check_cuda(cerr, gemm_moe, "moe_nvfp4_f32_to_bf16_kernel")) {
                            return err_rc;
                        }
                    }
                    return QWEN_CUDA_OK;
                }

                if (evict_first) {
                    return launch_fc2(
                        std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::true_type{});
                }
                return launch_fc2(
                    std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::false_type{});
            }
            return dispatch_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        } else if (prop.sm_count >= 128) {
            // tokens 2..3: 1024..1536 FC1 CTAs, 512..768 FC2 CTAs with 2x s_mid reuse and expert-pipelined FC2.
            return dispatch_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        } else if (high_sm && tokens <= 2) {
            return dispatch_pair(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
        } else if (high_sm) {
            return dispatch_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        } else {
            if ((rc = launch_fc1(std::integral_constant<int, 2>{}, std::true_type{}))) return rc;
            return launch_fc2(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::true_type{});
        }
    }

    // SM120a (Blackwell) native block-scaled FP4xFP4 Tensor Core path for all tokens > direct_decode_max_tokens (% 64 dims).
    // Eliminates the SIMT fallback gap for C=12..48 MTP-2 verify batches (M=36..144) as well as prefill.
    const bool use_sm120_fp4_tc = (prop.major == 12) && (tokens > direct_decode_max_tokens) &&
                                  ((hidden % 64) == 0) && ((inter % 64) == 0);
    const bool use_tc_prefill = !use_sm120_fp4_tc && (tokens > 96) &&
                                ((hidden % 32) == 0) && ((inter % 32) == 0) && (prop.major >= 8);
    const int32_t avg_tok_per_exp = static_cast<int32_t>(total_pairs / static_cast<size_t>(num_experts));
    const int32_t m_tile_auto = use_sm120_fp4_tc
        ? ((avg_tok_per_exp < 24) ? 32 : ((avg_tok_per_exp <= 64) ? 64 : 128))
        : (use_tc_prefill
            ? ((avg_tok_per_exp < 24) ? 32 : ((avg_tok_per_exp < 48) ? 64 : 128))
            : qwen_moe_nvfp4::kNvfp4MTile);
    const int32_t moe_tile_ovr = prefill_moe_tile_override();
    const int32_t m_tile = ((use_sm120_fp4_tc || use_tc_prefill) && moe_tile_ovr > 0)
        ? std::min<int32_t>(moe_tile_ovr, 128) : m_tile_auto;
    // WS3 TC overlap: ungathered FC1 quant does not depend on routing. Record
    // start on primary BEFORE route_tiles enqueues, run quant on side stream
    // concurrent with routing, join before FC1 TC. Never under graph capture.
    cudaStream_t quant_stream = stream;
    cudaEvent_t quant_done_evt = nullptr;
    bool tc_overlap = false;
    if (use_sm120_fp4_tc && prefill_tc_overlap_enabled()) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaEvent_t qstart = nullptr;
            if (acquire_thread_side_stream(dev, &quant_stream, &qstart, &quant_done_evt) == QWEN_CUDA_OK &&
                cudaEventRecord(qstart, stream) == cudaSuccess &&
                cudaStreamWaitEvent(quant_stream, qstart, 0) == cudaSuccess) {
                tc_overlap = true;
            } else { quant_stream = stream; }
        }
    }
    if ((rc = qwen_moe_route_tiles(
             topk_indices, topk_weights, tokens, num_experts, top_k, m_tile,
             expert_counts, expert_offsets, expert_cursors, expert_tile_offsets,
             work_tiles, d_num_tiles, grouped_tok, grouped_rw, slot_to_grouped, stream))) {
        return rc;
    }
    float* out_f32 = out_is_fp32
        ? static_cast<float*>(output)
        : static_cast<float*>(grouped_io_alias);
    cudaError_t lerr = cudaSuccess;
    if (use_sm120_fp4_tc) {
        const size_t t_fp4_bytes = align_up_256(static_cast<size_t>(tokens) * static_cast<size_t>(hidden >> 1));
        const size_t t_bs_bytes = align_up_256(static_cast<size_t>(tokens) * static_cast<size_t>(hidden >> 4));
        auto* x_fp4 = static_cast<uint8_t*>(grouped_io_alias);
        auto* x_bs = x_fp4 + t_fp4_bytes;
        auto* x_gs = reinterpret_cast<float*>(x_bs + t_bs_bytes);

        const bool use_s33_prefill = moe_s33_prefill_enabled();
        const int32_t q1_ctas = std::min<int32_t>(std::max(1, prop.sm_count * 8), (tokens + 7) / 8);
        if (use_s33_prefill) {
            lerr = act_is_fp32
                ? launch_pdl_aware(
                      qwen_moe_nvfp4::moe_quant_1x16_nvfp4_kernel<true>,
                      dim3(std::max(1, q1_ctas)), dim3(256), 0, quant_stream, enable_pdl && !tc_overlap,
                      activations, static_cast<const int32_t*>(nullptr), tokens,
                      x_fp4, x_bs, x_gs, hidden)
                : launch_pdl_aware(
                      qwen_moe_nvfp4::moe_quant_1x16_nvfp4_kernel<false>,
                      dim3(std::max(1, q1_ctas)), dim3(256), 0, quant_stream, enable_pdl && !tc_overlap,
                      activations, static_cast<const int32_t*>(nullptr), tokens,
                      x_fp4, x_bs, x_gs, hidden);
        } else {
            lerr = act_is_fp32
                ? launch_pdl_aware(
                      qwen_moe_nvfp4::moe_quant_1x16_nvfp4_legacy_kernel<true>,
                      dim3(std::max(1, q1_ctas)), dim3(256), 0, quant_stream, enable_pdl && !tc_overlap,
                      activations, static_cast<const int32_t*>(nullptr), tokens,
                      x_fp4, x_bs, x_gs, hidden)
                : launch_pdl_aware(
                      qwen_moe_nvfp4::moe_quant_1x16_nvfp4_legacy_kernel<false>,
                      dim3(std::max(1, q1_ctas)), dim3(256), 0, quant_stream, enable_pdl && !tc_overlap,
                      activations, static_cast<const int32_t*>(nullptr), tokens,
                      x_fp4, x_bs, x_gs, hidden);
        }
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_quant_1x16_nvfp4_fc1"))) return rc;

        if (tc_overlap) {
            if ((rc = qwen::check_cuda(cudaEventRecord(quant_done_evt, quant_stream),
                                       gemm_moe, "tc_overlap quant done"))) return rc;
            if ((rc = qwen::check_cuda(cudaStreamWaitEvent(stream, quant_done_evt, 0),
                                       gemm_moe, "tc_overlap join"))) return rc;
        }

        auto* mid_bf16 = reinterpret_cast<uint16_t*>(mid_f32);
        const int32_t* d_total_valid = expert_offsets + num_experts;
        const size_t m_fp4_bytes = align_up_256(total_pairs * static_cast<size_t>(inter >> 1));
        auto* mid_fp4 = mid_fp8_alias;
        auto* mid_bs = mid_fp8_alias + m_fp4_bytes;
        auto* mid_gs = mid_sf_alias;

        const auto* wt = static_cast<const qwen::moe::QwenMoeWorkTile*>(work_tiles);
        const int32_t grid_fc1_cap = use_s33_prefill
            ? std::max(1, prop.sm_count * 2)
            : std::max(1, prop.sm_count * 4);
        const int32_t grid_fc1 = std::min<int32_t>(
            grid_fc1_cap,
            static_cast<int32_t>(max_tiles) * ((inter + 63) >> 6));
        auto launch_sm120_tc = [&](auto bm_tag, auto bn_tag, auto fc1_tag, auto out_f32_tag, auto fuse_q_tag,
                                   int32_t grid_sz,
                                   const uint8_t* a_p, const uint8_t* bs_p, const float* gs_p,
                                   WeightView wv, void* out_p, uint16_t* out_sq_p, int32_t n_dim, int32_t k_dim) -> int32_t {
            constexpr int kBM = decltype(bm_tag)::value;
            constexpr int kBN = decltype(bn_tag)::value;
            constexpr bool kIsFc1 = decltype(fc1_tag)::value;
            constexpr bool kOutFp32 = decltype(out_f32_tag)::value;
            constexpr bool kFuseQ = decltype(fuse_q_tag)::value;
            if (use_s33_prefill && ((k_dim & 127) == 0)) {
                constexpr int kStages = (kBM == 128) ? 2 : 3;
                const void* fn = reinterpret_cast<const void*>(
                    qwen_moe_nvfp4::moe_nvfp4_sm120_tc_gemm_bk128_kernel<kBM, kBN, kStages, kIsFc1, WeightView, kOutFp32, kFuseQ>);
                if (int err_rc = qwen::check_cuda(
                        ensure_max_smem_carveout(dev, fn, stream),
                        gemm_moe, "moe_nvfp4_sm120_tc_bk128 carveout")) {
                    return err_rc;
                }
                const cudaError_t err = launch_pdl_aware(
                    qwen_moe_nvfp4::moe_nvfp4_sm120_tc_gemm_bk128_kernel<kBM, kBN, kStages, kIsFc1, WeightView, kOutFp32, kFuseQ>,
                    dim3(std::max(1, grid_sz)), dim3(256), 0, stream, enable_pdl,
                    a_p, bs_p, gs_p, grouped_rw, grouped_tok, wt, d_num_tiles,
                    wv, out_p, out_sq_p, n_dim, k_dim);
                return qwen::check_cuda(err, gemm_moe, kIsFc1 ? "moe_nvfp4_sm120_tc_bk128_fc1" : "moe_nvfp4_sm120_tc_bk128_fc2");
            }
            const void* fn = reinterpret_cast<const void*>(
                qwen_moe_nvfp4::moe_nvfp4_sm120_tc_gemm_kernel<kBM, kBN, kIsFc1, WeightView, kOutFp32, kFuseQ>);
            if (int err_rc = qwen::check_cuda(
                    ensure_max_smem_carveout(dev, fn, stream),
                    gemm_moe, "moe_nvfp4_sm120_tc carveout")) {
                return err_rc;
            }
            const cudaError_t err = launch_pdl_aware(
                qwen_moe_nvfp4::moe_nvfp4_sm120_tc_gemm_kernel<kBM, kBN, kIsFc1, WeightView, kOutFp32, kFuseQ>,
                dim3(std::max(1, grid_sz)), dim3(256), 0, stream, enable_pdl,
                a_p, bs_p, gs_p, grouped_rw, grouped_tok, wt, d_num_tiles,
                wv, out_p, out_sq_p, n_dim, k_dim);
            return qwen::check_cuda(err, gemm_moe, kIsFc1 ? "moe_nvfp4_sm120_tc_fc1" : "moe_nvfp4_sm120_tc_fc2");
        };

        const int32_t q2_ctas = std::min<int32_t>(
            std::max(1, prop.sm_count * 8),
            static_cast<int32_t>((total_pairs + 7) / 8));
        const bool fuse_fc1_quant = moe_fused_fc1_quant_enabled() && ((inter % 64) == 0);

        if (fuse_fc1_quant) {
            uint16_t* mid_sq_bf16 = mid_bf16;
            if (m_tile == 32) {
                if ((rc = launch_sm120_tc(std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{},
                         std::true_type{}, std::false_type{}, std::true_type{},
                         grid_fc1, x_fp4, x_bs, x_gs, w13_view, mid_fp4, mid_sq_bf16, inter, hidden))) return rc;
            } else if (m_tile == 64) {
                if ((rc = launch_sm120_tc(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                         std::true_type{}, std::false_type{}, std::true_type{},
                         grid_fc1, x_fp4, x_bs, x_gs, w13_view, mid_fp4, mid_sq_bf16, inter, hidden))) return rc;
            } else {
                if ((rc = launch_sm120_tc(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{},
                         std::true_type{}, std::false_type{}, std::true_type{},
                         grid_fc1, x_fp4, x_bs, x_gs, w13_view, mid_fp4, mid_sq_bf16, inter, hidden))) return rc;
            }
            lerr = launch_pdl_aware(
                qwen_moe_nvfp4::moe_nvfp4_finalize_scales_kernel,
                dim3(std::max(1, q2_ctas)), dim3(256), 0, stream, enable_pdl,
                mid_sq_bf16, d_total_valid, static_cast<int32_t>(total_pairs),
                mid_bs, mid_gs, inter);
            if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_nvfp4_finalize_scales_kernel"))) return rc;
        } else {
            if (m_tile == 32) {
                if ((rc = launch_sm120_tc(std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{},
                         std::true_type{}, std::false_type{}, std::false_type{},
                         grid_fc1, x_fp4, x_bs, x_gs, w13_view, mid_bf16, nullptr, inter, hidden))) return rc;
            } else if (m_tile == 64) {
                if ((rc = launch_sm120_tc(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                         std::true_type{}, std::false_type{}, std::false_type{},
                         grid_fc1, x_fp4, x_bs, x_gs, w13_view, mid_bf16, nullptr, inter, hidden))) return rc;
            } else {
                if ((rc = launch_sm120_tc(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{},
                         std::true_type{}, std::false_type{}, std::false_type{},
                         grid_fc1, x_fp4, x_bs, x_gs, w13_view, mid_bf16, nullptr, inter, hidden))) return rc;
            }
            const bool use_smallk_q2 = (inter <= 512) && ((reinterpret_cast<uintptr_t>(mid_bf16) & 15u) == 0u);
            lerr = use_smallk_q2
                ? launch_pdl_aware(
                      qwen_moe_nvfp4::moe_quant_1x16_nvfp4_smallk_kernel,
                      dim3(std::max(1, q2_ctas)), dim3(256), 0, stream, enable_pdl,
                      mid_bf16, d_total_valid, static_cast<int32_t>(total_pairs),
                      mid_fp4, mid_bs, mid_gs, inter)
                : launch_pdl_aware(
                      qwen_moe_nvfp4::moe_quant_1x16_nvfp4_kernel<false>,
                      dim3(std::max(1, q2_ctas)), dim3(256), 0, stream, enable_pdl,
                      mid_bf16, d_total_valid, static_cast<int32_t>(total_pairs),
                      mid_fp4, mid_bs, mid_gs, inter);
            if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_quant_1x16_nvfp4_fc2"))) return rc;
        }

        void* grouped_out = grouped_io_alias;
        auto launch_fc2_and_combine = [&](auto out_f32_tag) -> int32_t {
            if (m_tile == 32) {
                const int32_t grid_fc2 = std::min<int32_t>(
                    std::max(1, prop.sm_count * 4),
                    static_cast<int32_t>(max_tiles) * ((hidden + 63) >> 6));
                if (int err_rc = launch_sm120_tc(std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{},
                        std::false_type{}, out_f32_tag, std::false_type{},
                        grid_fc2, mid_fp4, mid_bs, mid_gs, w2_view, grouped_out, nullptr, hidden, inter)) return err_rc;
            } else if (m_tile == 64) {
                const int32_t grid_fc2 = std::min<int32_t>(
                    use_s33_prefill ? std::max(1, prop.sm_count * 2) : std::max(1, prop.sm_count * 4),
                    static_cast<int32_t>(max_tiles) * ((hidden + 127) >> 7));
                if (int err_rc = launch_sm120_tc(std::integral_constant<int, 64>{}, std::integral_constant<int, 128>{},
                        std::false_type{}, out_f32_tag, std::false_type{},
                        grid_fc2, mid_fp4, mid_bs, mid_gs, w2_view, grouped_out, nullptr, hidden, inter)) return err_rc;
            } else {
                const int32_t grid_fc2 = std::min<int32_t>(
                    use_s33_prefill ? std::max(1, prop.sm_count * 2) : std::max(1, prop.sm_count * 4),
                    static_cast<int32_t>(max_tiles) * ((hidden + 127) >> 7));
                if (int err_rc = launch_sm120_tc(std::integral_constant<int, 128>{}, std::integral_constant<int, 128>{},
                        std::false_type{}, out_f32_tag, std::false_type{},
                        grid_fc2, mid_fp4, mid_bs, mid_gs, w2_view, grouped_out, nullptr, hidden, inter)) return err_rc;
            }
            constexpr bool kOutFp32 = decltype(out_f32_tag)::value;
            const cudaError_t cerr = launch_pdl_aware(
                qwen_moe_nvfp4::moe_nvfp4_scatter_combine_kernel<kOutFp32>,
                dim3(static_cast<unsigned int>(tokens)), dim3(256), 0, stream, enable_pdl,
                grouped_out, slot_to_grouped, output, tokens, hidden, top_k);
            return qwen::check_cuda(cerr, gemm_moe, "moe_nvfp4_scatter_combine_kernel");
        };

        if (out_is_fp32 != 0) {
            return launch_fc2_and_combine(std::true_type{});
        } else {
            return launch_fc2_and_combine(std::false_type{});
        }
    } else if (use_tc_prefill) {
        if ((rc = qwen::check_cuda(
                 cudaMemsetAsync(out_f32, 0, static_cast<size_t>(tokens) * hidden * sizeof(float), stream),
                 gemm_moe, "memset nvfp4 out_f32"))) {
            return rc;
        }
        const int32_t grid_fc1 = std::min<int32_t>(
            std::max(1, prop.sm_count * 4),
            static_cast<int32_t>(max_tiles) * ((inter + qwen_moe_nvfp4::kBf16TcBN - 1) / qwen_moe_nvfp4::kBf16TcBN));
        const int32_t grid_fc2 = std::min<int32_t>(
            std::max(1, prop.sm_count * 4),
            static_cast<int32_t>(max_tiles) * ((hidden + qwen_moe_nvfp4::kBf16TcBN - 1) / qwen_moe_nvfp4::kBf16TcBN));
        auto* mid_bf16 = reinterpret_cast<uint16_t*>(mid_f32);
        const auto* wt = static_cast<const qwen::moe::QwenMoeWorkTile*>(work_tiles);
        if (m_tile == 32) {
            if ((rc = launch_bf16tc_pair<32>(
                     activations, w13_view, w2_view, grouped_rw, grouped_tok, wt, d_num_tiles,
                     mid_bf16, out_f32, hidden, inter, grid_fc1, grid_fc2,
                     act_is_fp32 != 0, enable_pdl, stream))) return rc;
        } else if (m_tile == 64) {
            if ((rc = launch_bf16tc_pair<64>(
                     activations, w13_view, w2_view, grouped_rw, grouped_tok, wt, d_num_tiles,
                     mid_bf16, out_f32, hidden, inter, grid_fc1, grid_fc2,
                     act_is_fp32 != 0, enable_pdl, stream))) return rc;
        } else {
            if ((rc = launch_bf16tc_pair<128>(
                     activations, w13_view, w2_view, grouped_rw, grouped_tok, wt, d_num_tiles,
                     mid_bf16, out_f32, hidden, inter, grid_fc1, grid_fc2,
                     act_is_fp32 != 0, enable_pdl, stream))) return rc;
        }
    } else {
        if ((rc = qwen::check_cuda(
                 cudaMemsetAsync(out_f32, 0, static_cast<size_t>(tokens) * hidden * sizeof(float), stream),
                 gemm_moe, "memset nvfp4 out_f32"))) {
            return rc;
        }
        const int32_t grid_fc1 = std::min<int32_t>(persistent_ctas, static_cast<int32_t>(max_tiles) * ((inter + 7) >> 3));
        const int32_t grid_fc2 = std::min<int32_t>(persistent_ctas, static_cast<int32_t>(max_tiles) * ((hidden + 7) >> 3));
        lerr = act_is_fp32
            ? launch_pdl_aware(
                  qwen_moe_nvfp4::moe_nvfp4_2stage_fc1_kernel<true, WeightView>,
                  dim3(std::max(1, grid_fc1)), dim3(256), 0, stream, enable_pdl,
                  activations, w13_view, grouped_tok,
                  static_cast<const qwen::moe::QwenMoeWorkTile*>(work_tiles),
                  d_num_tiles, mid_f32, hidden, inter)
            : launch_pdl_aware(
                  qwen_moe_nvfp4::moe_nvfp4_2stage_fc1_kernel<false, WeightView>,
                  dim3(std::max(1, grid_fc1)), dim3(256), 0, stream, enable_pdl,
                  activations, w13_view, grouped_tok,
                  static_cast<const qwen::moe::QwenMoeWorkTile*>(work_tiles),
                  d_num_tiles, mid_f32, hidden, inter);
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_nvfp4_2stage_fc1_kernel"))) return rc;

        lerr = launch_pdl_aware(
            qwen_moe_nvfp4::moe_nvfp4_2stage_fc2_kernel<WeightView>,
            dim3(std::max(1, grid_fc2)), dim3(256), 0, stream, enable_pdl,
            mid_f32, grouped_rw,
            static_cast<const qwen::moe::QwenMoeWorkTile*>(work_tiles),
            d_num_tiles, w2_view, grouped_tok, out_f32, hidden, inter);
        if ((rc = qwen::check_cuda(lerr, gemm_moe, "moe_nvfp4_2stage_fc2_kernel"))) return rc;
    }

    if (!out_is_fp32) {
        const int64_t total_out = static_cast<int64_t>(tokens) * hidden;
        const int32_t cast_blocks = static_cast<int32_t>(std::min<int64_t>(1024, (total_out + 255) / 256));
        qwen::moe::moe_f32_to_bf16_kernel<<<std::max(1, cast_blocks), 256, 0, stream>>>(
            out_f32, static_cast<uint16_t*>(output), total_out);
        if ((rc = qwen::check_launch(gemm_moe, "moe_nvfp4_f32_to_bf16_kernel"))) return rc;
    }
    return QWEN_CUDA_OK;
}

} // namespace

extern "C" int32_t qwen_moe_nvfp4_forward(
    const void* activations,
    const uint8_t* w13_fp4, const uint8_t* w13_block_scales, const float* w13_global_scales,
    const uint8_t* w2_fp4, const uint8_t* w2_block_scales, const float* w2_global_scales,
    const int32_t* topk_indices, const float* topk_weights, void* output,
    int32_t tokens, int32_t hidden, int32_t inter, int32_t num_experts, int32_t top_k,
    int32_t act_is_fp32, int32_t out_is_fp32,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    if (!activations || !w13_fp4 || !w13_block_scales || !w13_global_scales ||
        !w2_fp4 || !w2_block_scales || !w2_global_scales ||
        !topk_indices || !topk_weights || !output) {
        return qwen::set_error(gemm_moe, "qwen_moe_nvfp4_forward pointers must be non-null");
    }
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || num_experts <= 0 || top_k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_moe_nvfp4_forward dimensions must be positive");
    }
    if ((hidden % 16) != 0 || (inter % 16) != 0) {
        return qwen::set_error(gemm_moe, "qwen_moe_nvfp4_forward requires hidden % 16 == 0 and inter % 16 == 0");
    }

    const qwen_moe_nvfp4::ContiguousNvfp4Weights w13_view{
        w13_fp4, w13_block_scales, w13_global_scales,
        static_cast<int64_t>(2 * inter) * (hidden >> 1),
        static_cast<int64_t>(2 * inter) * (hidden >> 4),
        2};
    const qwen_moe_nvfp4::ContiguousNvfp4Weights w2_view{
        w2_fp4, w2_block_scales, w2_global_scales,
        static_cast<int64_t>(hidden) * (inter >> 1),
        static_cast<int64_t>(hidden) * (inter >> 4),
        1};
    return moe_nvfp4_forward_impl(
        activations, w13_view, w2_view,
        topk_indices, topk_weights, output,
        tokens, hidden, inter, num_experts, top_k,
        act_is_fp32, out_is_fp32, workspace, workspace_bytes, stream);
}

extern "C" int32_t qwen_moe_nvfp4_forward_ptrs(
    const void* activations,
    const uint8_t* const* w13_ptrs, const uint8_t* const* w13_bs_ptrs, const float* const* w13_gs_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* w2_bs_ptrs, const float* const* w2_gs_ptrs,
    const int32_t* topk_indices, const float* topk_weights, void* output,
    int32_t tokens, int32_t hidden, int32_t inter, int32_t num_experts, int32_t top_k,
    int32_t act_is_fp32, int32_t out_is_fp32,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    if (!activations || !w13_ptrs || !w13_bs_ptrs || !w13_gs_ptrs ||
        !w2_ptrs || !w2_bs_ptrs || !w2_gs_ptrs ||
        !topk_indices || !topk_weights || !output) {
        return qwen::set_error(gemm_moe, "qwen_moe_nvfp4_forward_ptrs pointers must be non-null");
    }
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || num_experts <= 0 || top_k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_moe_nvfp4_forward_ptrs dimensions must be positive");
    }
    if ((hidden % 16) != 0 || (inter % 16) != 0) {
        return qwen::set_error(gemm_moe, "qwen_moe_nvfp4_forward_ptrs requires hidden % 16 == 0 and inter % 16 == 0");
    }

    const qwen_moe_nvfp4::PtrTableNvfp4Weights w13_view{w13_ptrs, w13_bs_ptrs, w13_gs_ptrs};
    const qwen_moe_nvfp4::PtrTableNvfp4Weights w2_view{w2_ptrs, w2_bs_ptrs, w2_gs_ptrs};
    return moe_nvfp4_forward_impl(
        activations, w13_view, w2_view,
        topk_indices, topk_weights, output,
        tokens, hidden, inter, num_experts, top_k,
        act_is_fp32, out_is_fp32, workspace, workspace_bytes, stream);
}

namespace {

struct ThreadEventPair {
    cudaEvent_t start = nullptr;
    cudaEvent_t done = nullptr;
    ~ThreadEventPair() {
        if (start) cudaEventDestroy(start);
        if (done) cudaEventDestroy(done);
    }
};

int32_t acquire_thread_overlap_events(int dev, cudaEvent_t* out_start, cudaEvent_t* out_done) {
    if (dev < 0 || dev >= 16) return qwen::set_error(gemm_moe, "invalid device id for overlap events");
    thread_local std::array<ThreadEventPair, 16> pairs{};
    auto& p = pairs[dev];
    int rc = QWEN_CUDA_OK;
    if (!p.start) {
        if ((rc = qwen::check_cuda(cudaEventCreateWithFlags(&p.start, cudaEventDisableTiming), gemm_moe, "create start event"))) {
            return rc;
        }
    }
    if (!p.done) {
        if ((rc = qwen::check_cuda(cudaEventCreateWithFlags(&p.done, cudaEventDisableTiming), gemm_moe, "create done event"))) {
            return rc;
        }
    }
    *out_start = p.start;
    *out_done = p.done;
    return QWEN_CUDA_OK;
}

} // namespace

extern "C" int32_t qwen_moe_shared_expert_forward(
    const uint16_t* activations, const uint16_t* gate_up_weight,
    const uint16_t* down_weight, const uint16_t* shared_gate_weight,
    uint16_t* output, int32_t tokens, int32_t hidden, int32_t inter,
    int32_t add_to_output, cudaStream_t primary_stream, cudaStream_t shared_stream) {
    if (!activations || !gate_up_weight || !down_weight || !shared_gate_weight || !output) {
        return qwen::set_error(gemm_moe, "shared expert pointers must be non-null");
    }
    if (tokens <= 0 || hidden <= 0 || inter <= 0) {
        return qwen::set_error(gemm_moe, "shared expert dimensions must be positive");
    }

    const int dev = current_device_id();
    const bool overlap = (shared_stream != nullptr && shared_stream != primary_stream);
    cudaStream_t exec_stream = overlap ? shared_stream : primary_stream;

    cudaEvent_t start_evt = nullptr, done_evt = nullptr;
    int rc = QWEN_CUDA_OK;
    if (overlap) {
        if ((rc = acquire_thread_overlap_events(dev, &start_evt, &done_evt))) return rc;
        cudaEventRecord(start_evt, primary_stream);
        cudaStreamWaitEvent(exec_stream, start_evt, 0);
    }

    const size_t gate_up_bytes = align_up_256(static_cast<size_t>(tokens) * 2 * inter * sizeof(uint16_t));
    const size_t mid_bytes = align_up_256(static_cast<size_t>(tokens) * inter * sizeof(uint16_t));
    const size_t scales_bytes = align_up_256(static_cast<size_t>(tokens) * sizeof(float));
    const size_t down_bytes = align_up_256(static_cast<size_t>(tokens) * hidden * sizeof(uint16_t));
    constexpr size_t kLtWorkspaceBytes = 16ull * 1024 * 1024;
    const size_t total_ws = gate_up_bytes + mid_bytes + scales_bytes + down_bytes + kLtWorkspaceBytes;

    void* ws = nullptr;
    if ((rc = qwen::check_cuda(acquire_cached_workspace(dev, total_ws, &ws), gemm_moe, "shared expert workspace"))) {
        return rc;
    }

    uint8_t* p = static_cast<uint8_t*>(ws);
    auto* gate_up_buf = reinterpret_cast<uint16_t*>(p); p += gate_up_bytes;
    auto* mid_bf16 = reinterpret_cast<uint16_t*>(p);    p += mid_bytes;
    auto* gate_scales = reinterpret_cast<float*>(p);    p += scales_bytes;
    auto* down_buf = reinterpret_cast<uint16_t*>(p);    p += down_bytes;
    void* lt_ws = p;

    auto is_aligned16 = [](const void* ptr) -> bool {
        return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
    };
    const DevicePropCache prop = get_device_props(dev);
    const bool use_splitk_decode = (tokens <= 4) && ((hidden & 7) == 0) && ((inter & 7) == 0) &&
        (prop.sm_count >= 48) &&
        is_aligned16(activations) && is_aligned16(gate_up_weight) &&
        is_aligned16(down_weight) && is_aligned16(shared_gate_weight);

    if (use_splitk_decode) {
        const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
        uint16_t* dst_buf = overlap ? down_buf : output;
        const bool do_add = (!overlap && add_to_output != 0);
        auto launch_bf16_splitk = [&](auto max_m_tag) -> int32_t {
            constexpr int kMaxM = decltype(max_m_tag)::value;
            const dim3 gu_grid(static_cast<unsigned int>(inter + 1));
            cudaError_t lerr = launch_pdl_aware(
                qwen::moe::shared_expert_bf16_decode_gate_up_silu_splitk_kernel<kMaxM>,
                gu_grid, dim3(128), 0, exec_stream, enable_pdl,
                activations, gate_up_weight, shared_gate_weight,
                mid_bf16, gate_scales, tokens, hidden, inter);
            if (int err_rc = qwen::check_cuda(
                    lerr, gemm_moe, "shared_expert_bf16_decode_gate_up_silu_splitk_kernel")) {
                return err_rc;
            }
            const dim3 dn_grid(static_cast<unsigned int>(hidden));
            lerr = do_add
                ? launch_pdl_aware(
                      qwen::moe::shared_expert_bf16_decode_down_splitk_kernel<kMaxM, true>,
                      dn_grid, dim3(128), 0, exec_stream, enable_pdl,
                      mid_bf16, down_weight, gate_scales, dst_buf, tokens, hidden, inter)
                : launch_pdl_aware(
                      qwen::moe::shared_expert_bf16_decode_down_splitk_kernel<kMaxM, false>,
                      dn_grid, dim3(128), 0, exec_stream, enable_pdl,
                      mid_bf16, down_weight, gate_scales, dst_buf, tokens, hidden, inter);
            return qwen::check_cuda(
                lerr, gemm_moe, "shared_expert_bf16_decode_down_splitk_kernel");
        };
        if (tokens == 1) {
            if ((rc = launch_bf16_splitk(std::integral_constant<int, 1>{}))) return rc;
        } else {
            if ((rc = launch_bf16_splitk(std::integral_constant<int, 4>{}))) return rc;
        }
    } else {
        const int32_t scale_blocks = (tokens + 7) / 8;
        qwen::moe::shared_expert_gate_scale_kernel<<<std::max(1, scale_blocks), 256, 0, exec_stream>>>(
            activations, shared_gate_weight, gate_scales, tokens, hidden);
        if ((rc = qwen::check_launch(gemm_moe, "shared_expert_gate_scale_kernel"))) {
            return rc;
        }

        const bool lt_fc1 = (tokens >= 5) && try_cublaslt_bf16_nt(
            dev, activations, gate_up_weight, gate_up_buf, tokens, 2 * inter, hidden, lt_ws, kLtWorkspaceBytes, exec_stream);
        if (lt_fc1) {
            const int64_t total_mid = static_cast<int64_t>(tokens) * inter;
            const int32_t sw_blocks = static_cast<int32_t>(std::min<int64_t>(1024, (total_mid + 255) / 256));
            qwen::moe::shared_expert_swiglu_from_gemm_kernel<<<std::max(1, sw_blocks), 256, 0, exec_stream>>>(
                gate_up_buf, mid_bf16, tokens, inter);
            if ((rc = qwen::check_launch(gemm_moe, "shared_expert_swiglu_from_gemm_kernel"))) {
                return rc;
            }
        } else {
            const int32_t gu_blocks = (tokens * inter + 7) / 8;
            qwen::moe::shared_expert_gate_up_silu_kernel<<<std::max(1, gu_blocks), 256, 0, exec_stream>>>(
                activations, gate_up_weight, nullptr, mid_bf16, tokens, hidden, inter);
            if ((rc = qwen::check_launch(gemm_moe, "shared_expert_gate_up_silu_kernel"))) {
                return rc;
            }
        }

        uint16_t* dst_buf = overlap ? down_buf : output;
        const bool lt_fc2 = (tokens >= 5) && try_cublaslt_bf16_nt(
            dev, mid_bf16, down_weight, down_buf, tokens, hidden, inter, lt_ws, kLtWorkspaceBytes, exec_stream);
        if (lt_fc2) {
            const int64_t total_out = static_cast<int64_t>(tokens) * hidden;
            const int32_t sc_blocks = static_cast<int32_t>(std::min<int64_t>(1024, (total_out + 255) / 256));
            qwen::moe::shared_expert_apply_scale_add_kernel<<<std::max(1, sc_blocks), 256, 0, exec_stream>>>(
                down_buf, gate_scales, dst_buf, tokens, hidden, (!overlap && add_to_output != 0));
            if ((rc = qwen::check_launch(gemm_moe, "shared_expert_apply_scale_add_kernel"))) {
                return rc;
            }
        } else {
            const int32_t dn_blocks = (tokens * hidden + 7) / 8;
            qwen::moe::shared_expert_down_fallback_kernel<<<std::max(1, dn_blocks), 256, 0, exec_stream>>>(
                mid_bf16, down_weight, gate_scales, dst_buf, tokens, hidden, inter, (!overlap && add_to_output != 0));
            if ((rc = qwen::check_launch(gemm_moe, "shared_expert_down_fallback_kernel"))) {
                return rc;
            }
        }
    }

    if (overlap) {
        cudaEventRecord(done_evt, exec_stream);
        cudaStreamWaitEvent(primary_stream, done_evt, 0);
        const int64_t total_out = static_cast<int64_t>(tokens) * hidden;
        const int32_t add_blocks = static_cast<int32_t>(std::min<int64_t>(1024, (total_out + 255) / 256));
        if (add_to_output != 0) {
            qwen::moe::bf16_add_inplace_kernel<<<std::max(1, add_blocks), 256, 0, primary_stream>>>(
                output, down_buf, total_out);
        } else {
            cudaMemcpyAsync(output, down_buf, static_cast<size_t>(total_out) * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, primary_stream);
        }
        return qwen::check_launch(gemm_moe, "shared_expert_overlap_combine");
    }

    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_gemm_bf16_decode_nt(
    const uint16_t* x_bf16, const uint16_t* w_bf16, void* output,
    int32_t m, int32_t n, int32_t k, int32_t out_is_fp32, cudaStream_t stream) {
    if (!x_bf16 || !w_bf16 || !output) {
        return qwen::set_error(gemm_moe, "qwen_gemm_bf16_decode_nt pointers must be non-null");
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_gemm_bf16_decode_nt dimensions must be positive");
    }
    if (m > 4 || (k & 7) != 0 ||
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_bf16) & 15u) != 0u)) {
        return QWEN_CUDA_UNSUPPORTED;
    }
    const int dev = current_device_id();
    const DevicePropCache prop = get_device_props(dev);
    const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
    const bool fp32 = (out_is_fp32 != 0);
    cudaError_t lerr = cudaSuccess;
    if (n < 256) {
        const dim3 grid(static_cast<unsigned int>(n));
        if (m == 1) {
            lerr = fp32
                ? launch_pdl_aware(qwen::moe::gemm_bf16_decode_splitk_kernel<1, true>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_bf16, output, m, n, k)
                : launch_pdl_aware(qwen::moe::gemm_bf16_decode_splitk_kernel<1, false>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_bf16, output, m, n, k);
        } else {
            lerr = fp32
                ? launch_pdl_aware(qwen::moe::gemm_bf16_decode_splitk_kernel<4, true>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_bf16, output, m, n, k)
                : launch_pdl_aware(qwen::moe::gemm_bf16_decode_splitk_kernel<4, false>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_bf16, output, m, n, k);
        }
    } else {
        const dim3 grid(static_cast<unsigned int>((n + 3) / 4));
        if (m == 1) {
            lerr = fp32
                ? launch_pdl_aware(qwen::moe::gemm_bf16_decode_warp_kernel<1, true>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_bf16, output, m, n, k)
                : launch_pdl_aware(qwen::moe::gemm_bf16_decode_warp_kernel<1, false>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_bf16, output, m, n, k);
        } else {
            lerr = fp32
                ? launch_pdl_aware(qwen::moe::gemm_bf16_decode_warp_kernel<4, true>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_bf16, output, m, n, k)
                : launch_pdl_aware(qwen::moe::gemm_bf16_decode_warp_kernel<4, false>, grid, dim3(128), 0, stream, enable_pdl, x_bf16, w_bf16, output, m, n, k);
        }
    }
    return qwen::check_cuda(lerr, gemm_moe, "qwen_gemm_bf16_decode_nt");
}

namespace {

cudaError_t acquire_dense_fp8_workspace(int dev, size_t needed, void** out_ptr) {
    static std::mutex mu;
    static std::array<CachedWorkspace, 16> arenas{};
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(mu);
    if (arenas[dev].capacity < needed) {
        const size_t alloc_bytes = std::max(needed, size_t{256 * 1024});
        void* next_ptr = nullptr;
        cudaError_t err = cudaMalloc(&next_ptr, alloc_bytes);
        if (err != cudaSuccess) {
            return err;
        }
        arenas[dev].retire_current();
        arenas[dev].ptr = next_ptr;
        arenas[dev].capacity = alloc_bytes;
    }
    *out_ptr = arenas[dev].ptr;
    return cudaSuccess;
}

} // namespace

extern "C" int32_t qwen_quantize_bf16_to_fp8_rowwise(
    const uint16_t* w_bf16, uint8_t* w_fp8, float* row_scales,
    int32_t n, int32_t k, cudaStream_t stream) {
    if (!w_bf16 || !w_fp8 || !row_scales) {
        return qwen::set_error(gemm_moe, "qwen_quantize_bf16_to_fp8_rowwise pointers must be non-null");
    }
    if (n <= 0 || k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_quantize_bf16_to_fp8_rowwise dimensions must be positive");
    }
    qwen::dense_fp8::quantize_bf16_to_fp8_rowwise_kernel<<<dim3(static_cast<unsigned int>(n)), 256, 0, stream>>>(
        w_bf16, w_fp8, row_scales, n, k);
    return qwen::check_launch(gemm_moe, "qwen_quantize_bf16_to_fp8_rowwise");
}

extern "C" int32_t qwen_dequant_fp8_rowwise_to_bf16(
    const uint8_t* w_fp8, const float* row_scales, uint16_t* out_bf16,
    int32_t row_offset, int32_t num_rows, int32_t k, cudaStream_t stream) {
    if (!w_fp8 || !row_scales || !out_bf16) {
        return qwen::set_error(gemm_moe, "qwen_dequant_fp8_rowwise_to_bf16 pointers must be non-null");
    }
    if (row_offset < 0 || num_rows <= 0 || k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_dequant_fp8_rowwise_to_bf16 invalid shape");
    }
    const int64_t total = static_cast<int64_t>(num_rows) * k;
    const bool aligned16 = ((k & 15) == 0) &&
        (((reinterpret_cast<uintptr_t>(w_fp8 + static_cast<int64_t>(row_offset) * k) |
           reinterpret_cast<uintptr_t>(out_bf16)) & 15u) == 0u);
    const int64_t work = aligned16 ? std::max<int64_t>(1, total >> 4) : total;
    const int32_t blocks = static_cast<int32_t>(std::min<int64_t>(4096, (work + 255) / 256));
    qwen::dense_fp8::dequant_fp8_rowwise_to_bf16_kernel<<<std::max(1, blocks), 256, 0, stream>>>(
        w_fp8, row_scales, out_bf16, row_offset, num_rows, k);
    return qwen::check_launch(gemm_moe, "qwen_dequant_fp8_rowwise_to_bf16");
}

extern "C" int32_t qwen_gemm_fp8_rowwise_nt(
    const uint16_t* x_bf16, const uint8_t* w_fp8, const float* row_scales,
    void* output, int32_t m, int32_t n, int32_t k,
    int32_t out_is_fp32, cudaStream_t stream) {
    if (!x_bf16 || !w_fp8 || !row_scales || !output) {
        return qwen::set_error(gemm_moe, "qwen_gemm_fp8_rowwise_nt pointers must be non-null");
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_gemm_fp8_rowwise_nt requires positive m, n, k", QWEN_CUDA_UNSUPPORTED);
    }
    const int dev = current_device_id();
    const DevicePropCache prop = get_device_props(dev);
    if (try_cublaslt_fp8_rowwise_nt(
            dev, prop, x_bf16, w_fp8, row_scales, output, m, n, k, out_is_fp32 != 0, stream)) {
        return QWEN_CUDA_OK;
    }
    const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
    const cudaError_t lerr = qwen::dense_fp8::launch_gemm_fp8_rowwise_nt(
        x_bf16, w_fp8, row_scales, output, m, n, k, out_is_fp32 != 0, enable_pdl, stream);
    return qwen::check_cuda(lerr, gemm_moe, "qwen_gemm_fp8_rowwise_nt");
}

extern "C" int32_t qwen_quantize_bf16_to_mxfp8_vec32(
    const uint16_t* w_bf16, uint8_t* w_fp8, uint8_t* w_sf,
    int32_t rows, int32_t k, cudaStream_t stream) {
    if (!w_bf16 || !w_fp8 || !w_sf) {
        return qwen::set_error(gemm_moe, "qwen_quantize_bf16_to_mxfp8_vec32 pointers must be non-null");
    }
    if (rows <= 0 || k <= 0 || (k & 127) != 0) {
        return qwen::set_error(gemm_moe, "qwen_quantize_bf16_to_mxfp8_vec32 requires positive rows and k % 128 == 0", QWEN_CUDA_UNSUPPORTED);
    }
    if (((reinterpret_cast<uintptr_t>(w_bf16) | reinterpret_cast<uintptr_t>(w_fp8)) & 15u) != 0u) {
        return qwen::set_error(gemm_moe, "qwen_quantize_bf16_to_mxfp8_vec32 requires 16-byte aligned pointers", QWEN_CUDA_UNSUPPORTED);
    }
    const cudaError_t lerr = qwen::dense_fp8::launch_quant_bf16_to_mxfp8_vec32(
        w_bf16, w_fp8, w_sf, rows, k, stream);
    return qwen::check_cuda(lerr, gemm_moe, "qwen_quantize_bf16_to_mxfp8_vec32");
}

extern "C" int32_t qwen_gemm_mxfp8_prefill_nt(
    const uint16_t* x_bf16, const uint8_t* w_fp8, const uint8_t* w_sf,
    void* output, int32_t m, int32_t n, int32_t k,
    int32_t out_is_fp32, cudaStream_t stream) {
    if (!x_bf16 || !w_fp8 || !w_sf || !output) {
        return qwen::set_error(gemm_moe, "qwen_gemm_mxfp8_prefill_nt pointers must be non-null");
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_gemm_mxfp8_prefill_nt requires positive m, n, k", QWEN_CUDA_UNSUPPORTED);
    }
    const int dev = current_device_id();
    const DevicePropCache prop = get_device_props(dev);
    if (try_cublaslt_mxfp8_prefill_nt(
            dev, prop, x_bf16, w_fp8, w_sf, output, m, n, k, out_is_fp32 != 0, stream)) {
        return QWEN_CUDA_OK;
    }
    return QWEN_CUDA_UNSUPPORTED;
}

extern "C" int32_t qwen_gemm_fp8_block128_nt(
    const uint16_t* x_bf16, const uint8_t* w_fp8, const float* block_scales,
    void* output, int32_t m, int32_t n, int32_t k,
    int32_t out_is_fp32, cudaStream_t stream) {
    if (!x_bf16 || !w_fp8 || !block_scales || !output) {
        return qwen::set_error(gemm_moe, "qwen_gemm_fp8_block128_nt pointers must be non-null");
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        return qwen::set_error(gemm_moe, "qwen_gemm_fp8_block128_nt requires positive m, n, k", QWEN_CUDA_UNSUPPORTED);
    }
    // Block-128 scales have no cuBLASLt row/col form; always use the fused dense kernels.
    const int dev = current_device_id();
    const DevicePropCache prop = get_device_props(dev);
    const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
    const cudaError_t lerr = qwen::dense_fp8::launch_gemm_fp8_block128_nt(
        x_bf16, w_fp8, block_scales, output, m, n, k, out_is_fp32 != 0, enable_pdl, stream);
    return qwen::check_cuda(lerr, gemm_moe, "qwen_gemm_fp8_block128_nt");
}

extern "C" int32_t qwen_nvfp4_set_quant_mode(int32_t mode) {
    if (mode < 0 || mode > 2) {
        return qwen::set_error(gemm_moe, "qwen_nvfp4_set_quant_mode requires mode in {0=rtn, 1=4o6, 2=mse_sweep}");
    }
    nvfp4_quant_mode_storage().store(mode, std::memory_order_relaxed);
    gemm_moe[0] = '\0';
    return QWEN_CUDA_OK;
}

extern "C" int32_t qwen_quantize_bf16_to_nvfp4_dense(
    const uint16_t* w_bf16, uint8_t* w_fp4, uint8_t* w_block_sc, float* row_gs,
    int32_t n, int32_t k, cudaStream_t stream) {
    if (!w_bf16 || !w_fp4 || !w_block_sc || !row_gs) {
        return qwen::set_error(gemm_moe, "qwen_quantize_bf16_to_nvfp4_dense pointers must be non-null");
    }
    if (n <= 0 || k <= 0 || (k & 15) != 0) {
        return qwen::set_error(gemm_moe, "qwen_quantize_bf16_to_nvfp4_dense requires positive n and k % 16 == 0");
    }
    const int32_t qmode = nvfp4_quant_mode();
    qwen::dense_nvfp4::quantize_bf16_to_nvfp4_kernel<<<dim3(static_cast<unsigned int>(n)), 256, 0, stream>>>(
        w_bf16, w_fp4, w_block_sc, row_gs, n, k, qmode);
    return qwen::check_launch(gemm_moe, "qwen_quantize_bf16_to_nvfp4_dense");
}

extern "C" int32_t qwen_dequant_nvfp4_dense_to_bf16(
    const uint8_t* w_fp4, const uint8_t* w_block_sc, const float* row_gs,
    uint16_t* out_bf16, int32_t row_offset, int32_t num_rows, int32_t k, cudaStream_t stream) {
    if (!w_fp4 || !w_block_sc || !row_gs || !out_bf16) {
        return qwen::set_error(gemm_moe, "qwen_dequant_nvfp4_dense_to_bf16 pointers must be non-null");
    }
    if (row_offset < 0 || num_rows <= 0 || k <= 0 || (k & 15) != 0) {
        return qwen::set_error(gemm_moe, "qwen_dequant_nvfp4_dense_to_bf16 invalid shape");
    }
    const int64_t total = static_cast<int64_t>(num_rows) * (k >> 4);
    const int32_t blocks = static_cast<int32_t>(std::min<int64_t>(4096, (total + 255) / 256));
    qwen::dense_nvfp4::dequant_nvfp4_to_bf16_kernel<<<std::max(1, blocks), 256, 0, stream>>>(
        w_fp4, w_block_sc, row_gs, out_bf16, row_offset, num_rows, k);
    return qwen::check_launch(gemm_moe, "qwen_dequant_nvfp4_dense_to_bf16");
}

extern "C" int32_t qwen_gemm_nvfp4_dense_nt(
    const uint16_t* x_bf16, const uint8_t* w_fp4, const uint8_t* w_block_sc,
    const float* row_gs, void* output, int32_t m, int32_t n, int32_t k,
    int32_t out_is_fp32, cudaStream_t stream) {
    if (!x_bf16 || !w_fp4 || !w_block_sc || !row_gs || !output) {
        return qwen::set_error(gemm_moe, "qwen_gemm_nvfp4_dense_nt pointers must be non-null");
    }
    if (m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0) {
        return qwen::set_error(gemm_moe, "qwen_gemm_nvfp4_dense_nt requires positive m, n, k and k % 16 == 0", QWEN_CUDA_UNSUPPORTED);
    }
    const int dev = current_device_id();
    const DevicePropCache prop = get_device_props(dev);
    const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
    // Small-batch verify (17 <= M <= 32, e.g. c=4 DFlash 2 at M=32): run FP16-TC
    // small-M GEMM with grid.y M-tiling in 1 launch (avoids quant kernel + BM=64 padding).
    if (m > 16 && m <= 32 &&
        (k & 127) == 0 &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_block_sc) & 1u) == 0u)) {
        const cudaError_t lerr = qwen::dense_nvfp4::dispatch_nvfp4_smallm_f16tc(
            x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32 != 0, enable_pdl, stream);
        return qwen::check_cuda(lerr, gemm_moe, "qwen_gemm_nvfp4_dense_nt smallm_f16tc");
    }
    // Prefill: native SM120a block-scale FP4 tensor-core path (K % 64 == 0).
    // Falls back to UNSUPPORTED (Rust dequant+cuBLASLt) otherwise.
    if (m > 16) {
        if ((k & 63) != 0 || prop.major != 12) {
            return QWEN_CUDA_UNSUPPORTED;
        }
        const size_t a_fp4_bytes = align_up_256(static_cast<size_t>(m) * static_cast<size_t>(k >> 1));
        const size_t a_bs_bytes = align_up_256(static_cast<size_t>(m) * static_cast<size_t>(k >> 4));
        const size_t a_gs_bytes = align_up_256(static_cast<size_t>(m) * sizeof(float));
        uint8_t* x_fp8 = nullptr;
        float* x_scales = nullptr;
        void* lt_ws = nullptr;
        if (!acquire_fp8_quant_and_lt_workspace(
                dev, a_fp4_bytes, a_bs_bytes, a_gs_bytes, 0, stream,
                &x_fp8, &x_scales, nullptr, &lt_ws)) {
            return QWEN_CUDA_UNSUPPORTED;
        }
        (void)lt_ws;
        uint8_t* x_bs = reinterpret_cast<uint8_t*>(x_scales);
        float* x_gs = reinterpret_cast<float*>(x_bs + a_bs_bytes);
        uint8_t* fp4_scratch = x_fp8;
        uint8_t* bs_scratch = x_bs;
        const cudaError_t lerr = qwen::dense_nvfp4::launch_gemm_nvfp4_tc_prefill(
            x_bf16, w_fp4, w_block_sc, row_gs,
            &fp4_scratch, &bs_scratch, &x_gs,
            output, m, n, k, out_is_fp32 != 0, enable_pdl, stream);
        return qwen::check_cuda(lerr, gemm_moe, "qwen_gemm_nvfp4_dense_nt prefill");
    }
    cudaError_t lerr;
    if (m <= 4) {
        if (n >= 16384) {
            lerr = qwen::dense_nvfp4::dispatch_nvfp4_decode_mr_rows<8>(x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32 != 0, enable_pdl, stream);
        } else {
            lerr = qwen::dense_nvfp4::dispatch_nvfp4_decode_mr_rows<1>(x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32 != 0, enable_pdl, stream);
        }
    } else if (n >= 16384) {
        lerr = qwen::dense_nvfp4::dispatch_nvfp4_decode_mr_rows<8>(x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32 != 0, enable_pdl, stream);
    } else if (n >= 4096) {
        lerr = qwen::dense_nvfp4::dispatch_nvfp4_decode_mr_rows<4>(x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32 != 0, enable_pdl, stream);
    } else if (n > 2048) {
        lerr = qwen::dense_nvfp4::dispatch_nvfp4_decode_mr_rows<2>(x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32 != 0, enable_pdl, stream);
    } else {
        lerr = qwen::dense_nvfp4::dispatch_nvfp4_decode_mr_rows<1>(x_bf16, w_fp4, w_block_sc, row_gs, output, m, n, k, out_is_fp32 != 0, enable_pdl, stream);
    }
    return qwen::check_cuda(lerr, gemm_moe, "qwen_gemm_nvfp4_dense_nt");
}

extern "C" int32_t qwen_moe_shared_expert_fp8_forward(
    const uint16_t* activations,
    const uint8_t* gate_up_fp8, const float* gate_up_scales,
    const uint8_t* down_fp8, const float* down_scales,
    const uint16_t* shared_gate_weight,
    uint16_t* output, int32_t tokens, int32_t hidden, int32_t inter,
    int32_t add_to_output, cudaStream_t primary_stream, cudaStream_t shared_stream) {
    if (!activations || !gate_up_fp8 || !gate_up_scales || !down_fp8 || !down_scales || !shared_gate_weight || !output) {
        return qwen::set_error(gemm_moe, "shared expert FP8 pointers must be non-null");
    }
    if (tokens <= 0 || hidden <= 0 || inter <= 0) {
        return qwen::set_error(gemm_moe, "shared expert FP8 dimensions must be positive");
    }

    const int dev = current_device_id();
    int rc = QWEN_CUDA_OK;
    const bool overlap = (shared_stream != nullptr && shared_stream != primary_stream);
    cudaStream_t exec_stream = overlap ? shared_stream : primary_stream;
    cudaEvent_t start_evt = nullptr, done_evt = nullptr;
    if (overlap) {
        if ((rc = acquire_thread_overlap_events(dev, &start_evt, &done_evt))) return rc;
        cudaEventRecord(start_evt, primary_stream);
        cudaStreamWaitEvent(exec_stream, start_evt, 0);
    }

    const size_t gate_up_bytes = align_up_256(static_cast<size_t>(tokens) * 2 * inter * sizeof(uint16_t));
    const size_t mid_bytes = align_up_256(static_cast<size_t>(tokens) * inter * sizeof(uint16_t));
    const size_t scales_bytes = align_up_256(static_cast<size_t>(tokens) * sizeof(float));
    const size_t down_bytes = align_up_256(static_cast<size_t>(tokens) * hidden * sizeof(uint16_t));
    void* ws = nullptr;
    if ((rc = qwen::check_cuda(acquire_dense_fp8_workspace(dev, gate_up_bytes + mid_bytes + scales_bytes + down_bytes, &ws), gemm_moe, "shared_expert_fp8 workspace"))) {
        return rc;
    }
    uint8_t* p = static_cast<uint8_t*>(ws);
    auto* gate_up_buf = reinterpret_cast<uint16_t*>(p); p += gate_up_bytes;
    auto* mid_bf16 = reinterpret_cast<uint16_t*>(p); p += mid_bytes;
    auto* gate_scales = reinterpret_cast<float*>(p); p += scales_bytes;
    auto* down_buf = reinterpret_cast<uint16_t*>(p);
    const int64_t total_out = static_cast<int64_t>(tokens) * hidden;

    auto is_aligned16 = [](const void* ptr) -> bool {
        return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
    };
    const bool use_fused_decode = (tokens <= 8) && ((hidden & 15) == 0) && ((inter & 15) == 0) &&
        is_aligned16(activations) && is_aligned16(gate_up_fp8) &&
        is_aligned16(down_fp8) && is_aligned16(shared_gate_weight);

    if (use_fused_decode) {
        const DevicePropCache prop = get_device_props(dev);
        const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
        const bool high_sm = (prop.sm_count >= 100);
        uint16_t* dst_buf = overlap ? down_buf : output;
        const bool do_add = (!overlap && add_to_output != 0);

        auto launch_fused_down = [&](auto dn_warps_tag, auto max_m_tag, auto dn_rows_tag, auto max_k_tag) -> int32_t {
            constexpr int kDnWarps = decltype(dn_warps_tag)::value;
            constexpr int kMaxM = decltype(max_m_tag)::value;
            constexpr int kDnRows = decltype(dn_rows_tag)::value;
            constexpr int kMaxK = decltype(max_k_tag)::value;
            constexpr int32_t kColsPerCta = kDnWarps * kDnRows;
            const dim3 dn_grid(static_cast<unsigned int>(std::max(1, (hidden + kColsPerCta - 1) / kColsPerCta)));
            const cudaError_t lerr = do_add
                ? launch_pdl_aware(
                      qwen::moe::shared_expert_fp8_decode_down_kernel<kDnWarps, kMaxM, kDnRows, true, kMaxK>,
                      dn_grid, dim3(kDnWarps * 32), 0, exec_stream, enable_pdl,
                      mid_bf16, down_fp8, down_scales, gate_scales,
                      dst_buf, tokens, hidden, inter)
                : launch_pdl_aware(
                      qwen::moe::shared_expert_fp8_decode_down_kernel<kDnWarps, kMaxM, kDnRows, false, kMaxK>,
                      dn_grid, dim3(kDnWarps * 32), 0, exec_stream, enable_pdl,
                      mid_bf16, down_fp8, down_scales, gate_scales,
                      dst_buf, tokens, hidden, inter);
            return qwen::check_cuda(lerr, gemm_moe, "shared_expert_fp8_decode_down_kernel");
        };

        auto launch_fused = [&](auto gu_warps_tag, auto gu_rows_tag, auto dn_warps_tag, auto dn_rows_tag, auto max_m_tag) -> int32_t {
            constexpr int kGuWarps = decltype(gu_warps_tag)::value;
            constexpr int kGuRows = decltype(gu_rows_tag)::value;
            constexpr int kMaxM = decltype(max_m_tag)::value;
            constexpr int32_t kGuColsPerCta = kGuWarps * kGuRows;
            const dim3 gu_grid(static_cast<unsigned int>(std::max(1, (inter + kGuColsPerCta - 1) / kGuColsPerCta) + 1));
            const void* gu_fn = reinterpret_cast<const void*>(
                qwen::moe::shared_expert_fp8_decode_gate_up_silu_kernel<kGuWarps, kMaxM, kGuRows>);
            if (prop.major >= 8 && kMaxM > 1) {
                if (int err_rc = qwen::check_cuda(
                        ensure_max_smem_carveout(dev, gu_fn, exec_stream),
                        gemm_moe, "shared_expert gu carveout")) {
                    return err_rc;
                }
            }
            const cudaError_t lerr = launch_pdl_aware(
                qwen::moe::shared_expert_fp8_decode_gate_up_silu_kernel<kGuWarps, kMaxM, kGuRows>,
                gu_grid, dim3(kGuWarps * 32), 0, exec_stream, enable_pdl,
                activations, gate_up_fp8, gate_up_scales, shared_gate_weight,
                mid_bf16, gate_scales, tokens, hidden, inter);
            if (int err_rc = qwen::check_cuda(lerr, gemm_moe, "shared_expert_fp8_decode_gate_up_silu_kernel")) {
                return err_rc;
            }
            if (inter <= 512) {
                return launch_fused_down(dn_warps_tag, max_m_tag, dn_rows_tag, std::integral_constant<int, 512>{});
            } else if (inter <= 1024) {
                return launch_fused_down(dn_warps_tag, max_m_tag, dn_rows_tag, std::integral_constant<int, 1024>{});
            } else {
                return launch_fused_down(dn_warps_tag, max_m_tag, dn_rows_tag, std::integral_constant<int, 2048>{});
            }
        };

        if (high_sm) {
            auto launch_splitk = [&](auto max_m_tag) -> int32_t {
                constexpr int kMaxM = decltype(max_m_tag)::value;
                const dim3 gu_grid(static_cast<unsigned int>(inter + 1));
                const void* gu_fn = reinterpret_cast<const void*>(
                    qwen::moe::shared_expert_fp8_decode_gate_up_silu_splitk_kernel<kMaxM>);
                if (prop.major >= 8 && kMaxM > 1) {
                    if (int err_rc = qwen::check_cuda(
                            ensure_max_smem_carveout(dev, gu_fn, exec_stream),
                            gemm_moe, "shared_expert gu splitk carveout")) {
                        return err_rc;
                    }
                }
                const cudaError_t lerr = launch_pdl_aware(
                    qwen::moe::shared_expert_fp8_decode_gate_up_silu_splitk_kernel<kMaxM>,
                    gu_grid, dim3(128), 0, exec_stream, enable_pdl,
                    activations, gate_up_fp8, gate_up_scales, shared_gate_weight,
                    mid_bf16, gate_scales, tokens, hidden, inter);
                if (int err_rc = qwen::check_cuda(lerr, gemm_moe, "shared_expert_fp8_decode_gate_up_silu_splitk_kernel")) {
                    return err_rc;
                }
                auto dn_warps_tag = std::integral_constant<int, 2>{};
                auto dn_rows_tag = std::integral_constant<int, 1>{};
                if (inter <= 512) {
                    return launch_fused_down(dn_warps_tag, max_m_tag, dn_rows_tag, std::integral_constant<int, 512>{});
                } else if (inter <= 1024) {
                    return launch_fused_down(dn_warps_tag, max_m_tag, dn_rows_tag, std::integral_constant<int, 1024>{});
                } else {
                    return launch_fused_down(dn_warps_tag, max_m_tag, dn_rows_tag, std::integral_constant<int, 2048>{});
                }
            };
            if (tokens == 1) {
                if ((rc = launch_splitk(std::integral_constant<int, 1>{}))) return rc;
            } else if (tokens <= 4) {
                if ((rc = launch_splitk(std::integral_constant<int, 4>{}))) return rc;
            } else {
                if ((rc = launch_splitk(std::integral_constant<int, 8>{}))) return rc;
            }
        } else {
            if (tokens == 1) {
                if ((rc = launch_fused(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{},
                         std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{},
                         std::integral_constant<int, 1>{}))) return rc;
            } else if (tokens <= 4) {
                if ((rc = launch_fused(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{},
                         std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{},
                         std::integral_constant<int, 4>{}))) return rc;
            } else {
                if ((rc = launch_fused(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{},
                         std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{},
                         std::integral_constant<int, 8>{}))) return rc;
            }
        }
    } else {
        const int32_t scale_blocks = (tokens + 7) / 8;
        qwen::moe::shared_expert_gate_scale_kernel<<<std::max(1, scale_blocks), 256, 0, exec_stream>>>(
            activations, shared_gate_weight, gate_scales, tokens, hidden);
        if ((rc = qwen::check_launch(gemm_moe, "shared_expert_gate_scale_kernel"))) return rc;

        if ((rc = qwen_gemm_fp8_rowwise_nt(activations, gate_up_fp8, gate_up_scales, gate_up_buf, tokens, 2 * inter, hidden, 0, exec_stream))) {
            return rc;
        }
        const int64_t total_mid = static_cast<int64_t>(tokens) * inter;
        const int64_t sw_work = ((inter & 7) == 0 && is_aligned16(gate_up_buf) && is_aligned16(mid_bf16))
            ? std::max<int64_t>(1, total_mid >> 3) : total_mid;
        const int32_t sw_blocks = static_cast<int32_t>(std::min<int64_t>(4096, (sw_work + 255) / 256));
        qwen::moe::shared_expert_swiglu_from_gemm_kernel<<<std::max(1, sw_blocks), 256, 0, exec_stream>>>(
            gate_up_buf, mid_bf16, tokens, inter);
        if ((rc = qwen::check_launch(gemm_moe, "shared_expert_swiglu_from_gemm_kernel"))) return rc;

        if ((rc = qwen_gemm_fp8_rowwise_nt(mid_bf16, down_fp8, down_scales, down_buf, tokens, hidden, inter, 0, exec_stream))) {
            return rc;
        }
        uint16_t* dst_buf = overlap ? down_buf : output;
        const int64_t sc_work = ((hidden & 7) == 0 && is_aligned16(down_buf) && is_aligned16(dst_buf))
            ? std::max<int64_t>(1, total_out >> 3) : total_out;
        const int32_t sc_blocks = static_cast<int32_t>(std::min<int64_t>(4096, (sc_work + 255) / 256));
        qwen::moe::shared_expert_apply_scale_add_kernel<<<std::max(1, sc_blocks), 256, 0, exec_stream>>>(
            down_buf, gate_scales, dst_buf, tokens, hidden, (!overlap && add_to_output != 0));
        if ((rc = qwen::check_launch(gemm_moe, "shared_expert_apply_scale_add_kernel"))) return rc;
    }

    if (overlap) {
        cudaEventRecord(done_evt, exec_stream);
        cudaStreamWaitEvent(primary_stream, done_evt, 0);
        const int64_t add_work = (is_aligned16(output) && is_aligned16(down_buf))
            ? std::max<int64_t>(1, total_out >> 3) : total_out;
        const int32_t add_blocks = static_cast<int32_t>(std::min<int64_t>(4096, (add_work + 255) / 256));
        if (add_to_output != 0) {
            qwen::moe::bf16_add_inplace_kernel<<<std::max(1, add_blocks), 256, 0, primary_stream>>>(output, down_buf, total_out);
        } else {
            cudaMemcpyAsync(output, down_buf, static_cast<size_t>(total_out) * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, primary_stream);
        }
        return qwen::check_launch(gemm_moe, "shared_expert_fp8_overlap_combine");
    }
    return QWEN_CUDA_OK;
}

// NVFP4 shared expert:
//   - Decode / verify (tokens <= 32, tiled in chunks of <= 16): fused 2-kernel
//     PDL-overlapped path (fc1+swiglu+shared_gate_scale -> down+gate_scale+add),
//     matching FP8's 2-launch budget at 0.5x HBM weight traffic.
//   - Prefill (tokens > 32) or unaligned fallback: unfused TC prefill path via
//     qwen_gemm_nvfp4_dense_nt.
extern "C" int32_t qwen_moe_shared_expert_nvfp4_forward(
    const uint16_t* activations,
    const uint8_t* gate_up_fp4, const uint8_t* gate_up_bs, const float* gate_up_gs,
    const uint8_t* down_fp4, const uint8_t* down_bs, const float* down_gs,
    const uint16_t* shared_gate_weight,
    uint16_t* output, int32_t tokens, int32_t hidden, int32_t inter,
    int32_t add_to_output, cudaStream_t primary_stream, cudaStream_t shared_stream) {
    if (!activations || !gate_up_fp4 || !gate_up_bs || !gate_up_gs ||
        !down_fp4 || !down_bs || !down_gs || !shared_gate_weight || !output) {
        return qwen::set_error(gemm_moe, "shared expert NVFP4 pointers must be non-null");
    }
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || (hidden & 15) != 0 || (inter & 15) != 0) {
        return qwen::set_error(gemm_moe, "shared expert NVFP4 requires positive dims, hidden/inter % 16 == 0", QWEN_CUDA_UNSUPPORTED);
    }

    const int dev = current_device_id();
    int rc = QWEN_CUDA_OK;
    const bool overlap = (shared_stream != nullptr && shared_stream != primary_stream);
    cudaStream_t exec_stream = overlap ? shared_stream : primary_stream;
    cudaEvent_t start_evt = nullptr, done_evt = nullptr;
    if (overlap) {
        if ((rc = acquire_thread_overlap_events(dev, &start_evt, &done_evt))) return rc;
        cudaEventRecord(start_evt, primary_stream);
        cudaStreamWaitEvent(exec_stream, start_evt, 0);
    }

    const size_t gate_up_bytes = align_up_256(static_cast<size_t>(tokens) * 2 * inter * sizeof(uint16_t));
    const size_t mid_bytes = align_up_256(static_cast<size_t>(tokens) * inter * sizeof(uint16_t));
    const size_t scales_bytes = align_up_256(static_cast<size_t>(tokens) * sizeof(float));
    const size_t down_bytes = align_up_256(static_cast<size_t>(tokens) * hidden * sizeof(uint16_t));
    void* ws = nullptr;
    if ((rc = qwen::check_cuda(acquire_dense_fp8_workspace(dev, gate_up_bytes + mid_bytes + scales_bytes + down_bytes, &ws), gemm_moe, "shared_expert_nvfp4 workspace"))) {
        return rc;
    }
    uint8_t* p = static_cast<uint8_t*>(ws);
    auto* gate_up_buf = reinterpret_cast<uint16_t*>(p); p += gate_up_bytes;
    auto* mid_bf16 = reinterpret_cast<uint16_t*>(p); p += mid_bytes;
    auto* gate_scales = reinterpret_cast<float*>(p); p += scales_bytes;
    auto* down_buf = reinterpret_cast<uint16_t*>(p);
    const int64_t total_out = static_cast<int64_t>(tokens) * hidden;

    auto is_aligned16 = [](const void* ptr) -> bool {
        return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
    };
    auto is_aligned8 = [](const void* ptr) -> bool {
        return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
    };
    const bool use_fused_decode = (tokens <= 32) && ((hidden & 15) == 0) && ((inter & 15) == 0) &&
        is_aligned16(activations) && is_aligned16(shared_gate_weight) &&
        is_aligned8(gate_up_fp4) && is_aligned8(down_fp4);

    if (use_fused_decode) {
        const DevicePropCache prop = get_device_props(dev);
        const bool enable_pdl = (prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled();
        uint16_t* dst_buf = overlap ? down_buf : output;
        const bool do_add = (!overlap && add_to_output != 0);

        auto launch_fused_nvfp4 = [&](
            auto max_m_tag,
            const uint16_t* act_chunk,
            uint16_t* mid_chunk,
            float* gs_chunk,
            uint16_t* dst_chunk,
            int32_t t_chunk) -> int32_t {
            constexpr int kMaxM = decltype(max_m_tag)::value;
            constexpr int kFc1Warps = (kMaxM == 1) ? 2 : 4;
            constexpr int kDnWarps = (kMaxM == 1) ? 2 : 4;
            constexpr int kDnRowsPerHw = (kMaxM == 1) ? 1 : 2;
            constexpr int32_t kDnRowsPerCta = kDnWarps * 2 * kDnRowsPerHw;
            const int32_t fc1_col_blocks = (kMaxM == 1)
                ? inter
                : ((inter + kFc1Warps - 1) / kFc1Warps);
            const dim3 fc1_grid(static_cast<unsigned int>(fc1_col_blocks + 1));
            const cudaError_t lerr1 = launch_pdl_aware(
                qwen_moe_nvfp4::shared_expert_nvfp4_decode_fc1_swiglu_kernel<kMaxM, kFc1Warps>,
                fc1_grid, dim3(kFc1Warps * 32), 0, exec_stream, enable_pdl,
                act_chunk, gate_up_fp4, gate_up_bs, gate_up_gs, shared_gate_weight,
                mid_chunk, gs_chunk, t_chunk, hidden, inter);
            if (int err_rc = qwen::check_cuda(lerr1, gemm_moe, "shared_expert_nvfp4_decode_fc1_swiglu_kernel")) {
                return err_rc;
            }
            const dim3 dn_grid(static_cast<unsigned int>(std::max(1, (hidden + kDnRowsPerCta - 1) / kDnRowsPerCta)));
            const cudaError_t lerr2 = do_add
                ? launch_pdl_aware(
                      qwen_moe_nvfp4::shared_expert_nvfp4_decode_down_kernel<kDnWarps, kMaxM, true, kDnRowsPerHw>,
                      dn_grid, dim3(kDnWarps * 32), 0, exec_stream, enable_pdl,
                      mid_chunk, down_fp4, down_bs, down_gs, gs_chunk,
                      dst_chunk, t_chunk, hidden, inter)
                : launch_pdl_aware(
                      qwen_moe_nvfp4::shared_expert_nvfp4_decode_down_kernel<kDnWarps, kMaxM, false, kDnRowsPerHw>,
                      dn_grid, dim3(kDnWarps * 32), 0, exec_stream, enable_pdl,
                      mid_chunk, down_fp4, down_bs, down_gs, gs_chunk,
                      dst_chunk, t_chunk, hidden, inter);
            return qwen::check_cuda(lerr2, gemm_moe, "shared_expert_nvfp4_decode_down_kernel");
        };

        const bool use_f16tc_shared =
            (prop.major >= 12) &&
            (tokens >= 5) && (tokens <= 32) &&
            ((hidden & 127) == 0) && ((inter & 127) == 0) &&
            is_aligned16(gate_up_fp4) && is_aligned16(down_fp4) &&
            ((reinterpret_cast<uintptr_t>(gate_up_bs) & 1u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(down_bs) & 1u) == 0u);

        if (use_f16tc_shared) {
            auto launch_f16tc_fc1 = [&](auto max_m_tag, auto persist_tag) -> int32_t {
                constexpr int32_t kMaxM = decltype(max_m_tag)::value;
                constexpr bool kPersist = decltype(persist_tag)::value;
                constexpr int32_t kWarpN = 1;
                constexpr int32_t kWarpK = 4;
                constexpr int32_t kBN = kWarpN * 8;
                const uint32_t gx = static_cast<uint32_t>((inter + kBN - 1) / kBN + 1);
                const uint32_t gy = static_cast<uint32_t>((tokens + kMaxM - 1) / kMaxM);
                const cudaError_t lerr = launch_pdl_aware(
                    qwen_moe_nvfp4::shared_expert_nvfp4_f16tc_fc1_swiglu_kernel<kMaxM, kWarpN, kWarpK, kPersist>,
                    dim3(gx, gy), dim3(128), 0, exec_stream, enable_pdl,
                    activations, gate_up_fp4, gate_up_bs, gate_up_gs, shared_gate_weight,
                    mid_bf16, gate_scales, tokens, hidden, inter);
                return qwen::check_cuda(lerr, gemm_moe, "shared_expert_nvfp4_f16tc_fc1_swiglu_kernel");
            };
            auto launch_f16tc_down = [&](auto max_m_tag, auto wn_tag, auto wk_tag, auto persist_tag) -> int32_t {
                constexpr int32_t kMaxM = decltype(max_m_tag)::value;
                constexpr int32_t kWarpN = decltype(wn_tag)::value;
                constexpr int32_t kWarpK = decltype(wk_tag)::value;
                constexpr bool kPersist = decltype(persist_tag)::value;
                constexpr int32_t kBN = kWarpN * 8;
                const uint32_t gx = static_cast<uint32_t>((hidden + kBN - 1) / kBN);
                const uint32_t gy = static_cast<uint32_t>((tokens + kMaxM - 1) / kMaxM);
                const cudaError_t lerr = do_add
                    ? launch_pdl_aware(
                          qwen_moe_nvfp4::shared_expert_nvfp4_f16tc_down_kernel<kMaxM, kWarpN, kWarpK, kPersist, true>,
                          dim3(gx, gy), dim3(128), 0, exec_stream, enable_pdl,
                          mid_bf16, down_fp4, down_bs, down_gs, gate_scales,
                          dst_buf, tokens, hidden, inter)
                    : launch_pdl_aware(
                          qwen_moe_nvfp4::shared_expert_nvfp4_f16tc_down_kernel<kMaxM, kWarpN, kWarpK, kPersist, false>,
                          dim3(gx, gy), dim3(128), 0, exec_stream, enable_pdl,
                          mid_bf16, down_fp4, down_bs, down_gs, gate_scales,
                          dst_buf, tokens, hidden, inter);
                return qwen::check_cuda(lerr, gemm_moe, "shared_expert_nvfp4_f16tc_down_kernel");
            };

            if (tokens <= 8) {
                if (hidden <= 2048) {
                    if ((rc = launch_f16tc_fc1(std::integral_constant<int32_t, 8>{}, std::true_type{}))) return rc;
                } else {
                    if ((rc = launch_f16tc_fc1(std::integral_constant<int32_t, 8>{}, std::false_type{}))) return rc;
                }
                if (inter <= 512) {
                    if ((rc = launch_f16tc_down(
                             std::integral_constant<int32_t, 8>{},
                             std::integral_constant<int32_t, 2>{},
                             std::integral_constant<int32_t, 2>{},
                             std::true_type{}))) return rc;
                } else {
                    if ((rc = launch_f16tc_down(
                             std::integral_constant<int32_t, 8>{},
                             std::integral_constant<int32_t, 2>{},
                             std::integral_constant<int32_t, 2>{},
                             std::false_type{}))) return rc;
                }
            } else {
                if ((rc = launch_f16tc_fc1(std::integral_constant<int32_t, 16>{}, std::false_type{}))) return rc;
                if (tokens <= 16) {
                    if (inter <= 512) {
                        if ((rc = launch_f16tc_down(
                                 std::integral_constant<int32_t, 16>{},
                                 std::integral_constant<int32_t, 2>{},
                                 std::integral_constant<int32_t, 2>{},
                                 std::true_type{}))) return rc;
                    } else {
                        if ((rc = launch_f16tc_down(
                                 std::integral_constant<int32_t, 16>{},
                                 std::integral_constant<int32_t, 2>{},
                                 std::integral_constant<int32_t, 2>{},
                                 std::false_type{}))) return rc;
                    }
                } else if (inter <= 512) {
                    if ((rc = launch_f16tc_down(
                             std::integral_constant<int32_t, 16>{},
                             std::integral_constant<int32_t, 4>{},
                             std::integral_constant<int32_t, 1>{},
                             std::true_type{}))) return rc;
                } else {
                    if ((rc = launch_f16tc_down(
                             std::integral_constant<int32_t, 16>{},
                             std::integral_constant<int32_t, 2>{},
                             std::integral_constant<int32_t, 2>{},
                             std::false_type{}))) return rc;
                }
            }
        } else {
            for (int32_t t0 = 0; t0 < tokens; t0 += 16) {
                const int32_t t_chunk = std::min<int32_t>(16, tokens - t0);
                const uint16_t* act_chunk = activations + static_cast<int64_t>(t0) * hidden;
                uint16_t* mid_chunk = mid_bf16 + static_cast<int64_t>(t0) * inter;
                float* gs_chunk = gate_scales + t0;
                uint16_t* dst_chunk = dst_buf + static_cast<int64_t>(t0) * hidden;
                if (t_chunk == 1) {
                    if ((rc = launch_fused_nvfp4(std::integral_constant<int, 1>{}, act_chunk, mid_chunk, gs_chunk, dst_chunk, t_chunk))) return rc;
                } else if (t_chunk <= 4) {
                    if ((rc = launch_fused_nvfp4(std::integral_constant<int, 4>{}, act_chunk, mid_chunk, gs_chunk, dst_chunk, t_chunk))) return rc;
                } else if (t_chunk <= 8) {
                    if ((rc = launch_fused_nvfp4(std::integral_constant<int, 8>{}, act_chunk, mid_chunk, gs_chunk, dst_chunk, t_chunk))) return rc;
                } else {
                    if ((rc = launch_fused_nvfp4(std::integral_constant<int, 16>{}, act_chunk, mid_chunk, gs_chunk, dst_chunk, t_chunk))) return rc;
                }
            }
        }
    } else {
        const int32_t scale_blocks = (tokens + 7) / 8;
        qwen::moe::shared_expert_gate_scale_kernel<<<std::max(1, scale_blocks), 256, 0, exec_stream>>>(
            activations, shared_gate_weight, gate_scales, tokens, hidden);
        if ((rc = qwen::check_launch(gemm_moe, "shared_expert_gate_scale_kernel"))) return rc;

        if ((rc = qwen_gemm_nvfp4_dense_nt(activations, gate_up_fp4, gate_up_bs, gate_up_gs, gate_up_buf, tokens, 2 * inter, hidden, 0, exec_stream))) {
            return rc;
        }
        const int64_t total_mid = static_cast<int64_t>(tokens) * inter;
        const int64_t sw_work = ((inter & 7) == 0 && is_aligned16(gate_up_buf) && is_aligned16(mid_bf16))
            ? std::max<int64_t>(1, total_mid >> 3) : total_mid;
        const int32_t sw_blocks = static_cast<int32_t>(std::min<int64_t>(4096, (sw_work + 255) / 256));
        qwen::moe::shared_expert_swiglu_from_gemm_kernel<<<std::max(1, sw_blocks), 256, 0, exec_stream>>>(
            gate_up_buf, mid_bf16, tokens, inter);
        if ((rc = qwen::check_launch(gemm_moe, "shared_expert_swiglu_from_gemm_kernel"))) return rc;

        if ((rc = qwen_gemm_nvfp4_dense_nt(mid_bf16, down_fp4, down_bs, down_gs, down_buf, tokens, hidden, inter, 0, exec_stream))) {
            return rc;
        }
        uint16_t* dst_buf = overlap ? down_buf : output;
        const int64_t sc_work = ((hidden & 7) == 0 && is_aligned16(down_buf) && is_aligned16(dst_buf))
            ? std::max<int64_t>(1, total_out >> 3) : total_out;
        const int32_t sc_blocks = static_cast<int32_t>(std::min<int64_t>(4096, (sc_work + 255) / 256));
        qwen::moe::shared_expert_apply_scale_add_kernel<<<std::max(1, sc_blocks), 256, 0, exec_stream>>>(
            down_buf, gate_scales, dst_buf, tokens, hidden, (!overlap && add_to_output != 0));
        if ((rc = qwen::check_launch(gemm_moe, "shared_expert_apply_scale_add_kernel"))) return rc;
    }

    if (overlap) {
        cudaEventRecord(done_evt, exec_stream);
        cudaStreamWaitEvent(primary_stream, done_evt, 0);
        const int64_t add_work = (is_aligned16(output) && is_aligned16(down_buf))
            ? std::max<int64_t>(1, total_out >> 3) : total_out;
        const int32_t add_blocks = static_cast<int32_t>(std::min<int64_t>(4096, (add_work + 255) / 256));
        if (add_to_output != 0) {
            qwen::moe::bf16_add_inplace_kernel<<<std::max(1, add_blocks), 256, 0, primary_stream>>>(output, down_buf, total_out);
        } else {
            cudaMemcpyAsync(output, down_buf, static_cast<size_t>(total_out) * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, primary_stream);
        }
        return qwen::check_launch(gemm_moe, "shared_expert_nvfp4_overlap_combine");
    }
    return QWEN_CUDA_OK;
}

namespace {

__global__ void moe_validation_kernel(
    const uint16_t* x, const uint8_t* w, const float* s,
    const float* y, float* trace, int k) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float expected = 0.0f;
    for (int kb = 0; kb < (k + 127) / 128; ++kb) {
        float sum = 0.0f;
        for (int j = kb * 128; j < min(k, (kb + 1) * 128); ++j)
            sum = fmaf(qwen::bf16_to_f32(x[j]), qwen::fp8_e4m3_to_f32(w[j]), sum);
        expected += sum * s[kb];
    }
    trace[0] = fabsf(y[0] - expected);
}

__global__ void router_validation_kernel(
    const int32_t* indices, const float* weights, float* trace,
    int32_t experts, int32_t top_k) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float logits[4] = {0.1f, 3.0f, -0.5f, 2.0f};
    int expected[2] = {1, 3};
    float total = 0.0f;
    for (int i = 0; i < 4; ++i) total += expf(logits[i] - 3.0f);
    float expected_weight[2] = {
        1.0f / total,
        expf(2.0f - 3.0f) / total,
    };
    const float sum = expected_weight[0] + expected_weight[1];
    for (int i = 0; i < 2; ++i) {
        trace[1] = fmaxf(trace[1], static_cast<float>(abs(indices[i] - expected[i])));
        trace[2] = fmaxf(trace[2], fabsf(weights[i] - expected_weight[i] / sum));
    }
    trace[3] = fabsf(qwen::fp8_e4m3_to_f32(0x30) - 0.5f);
}

cudaError_t upload(const void* src, void* dst, size_t size, cudaStream_t stream) {
    return cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream);
}

struct DeviceBytes {
    void* p = nullptr;
    explicit DeviceBytes(size_t n) : p(nullptr) { if (cudaMalloc(&p, n) != cudaSuccess) p = nullptr; }
    ~DeviceBytes() { if (p) cudaFree(p); }
};

} // namespace

extern "C" int32_t qwen_gemm_moe_self_test(float* self_test_trace, cudaStream_t stream) try {
    if (!self_test_trace) return qwen::set_error(gemm_moe, "self_test_trace must be non-null");
    int rc = qwen::check_cuda(cudaMemsetAsync(self_test_trace, 0, 4 * sizeof(float), stream),
        gemm_moe, "MemSet self test trace");
    if (rc) return rc;
    const int k = 256;
    std::vector<uint16_t> x(k);
    std::vector<uint8_t> w(k);
    float scales[2] = {0.25f, 0.5f};
    for (int i = 0; i < k; ++i) {
        const float v = (i % 13 - 6) * 0.0625f;
        const uint32_t bits = std::bit_cast<uint32_t>(v);
        x[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        w[i] = static_cast<uint8_t>((i * 17 + 5) % 127);
    }
    DeviceBytes xd(k * 2), wd(k), sd(8), yd(4), logits_d(4 * 4);
    DeviceBytes id(2 * 4), tw(2 * 4);
    if (!xd.p || !wd.p || !sd.p || !yd.p || !logits_d.p || !id.p || !tw.p)
        return qwen::set_error(gemm_moe, "self-test cudaMalloc failed", QWEN_CUDA_ERROR);
    const float logits[4] = {0.1f, 3.0f, -0.5f, 2.0f};
    if ((rc = qwen::check_cuda(upload(x.data(), xd.p, k * sizeof(uint16_t), stream), gemm_moe, "upload x"))) return rc;
    if ((rc = qwen::check_cuda(upload(w.data(), wd.p, k, stream), gemm_moe, "upload w"))) return rc;
    if ((rc = qwen::check_cuda(upload(scales, sd.p, 8, stream), gemm_moe, "upload scales"))) return rc;
    if ((rc = qwen::check_cuda(upload(logits, logits_d.p, sizeof(logits), stream), gemm_moe, "upload logits"))) return rc;
    qwen::moe::fp8_expert_dot_kernel<<<dim3(1, 1), 256, 0, stream>>>(
        static_cast<uint16_t*>(xd.p), static_cast<uint8_t*>(wd.p),
        static_cast<float*>(sd.p), nullptr, static_cast<float*>(yd.p), k, 1);
    if ((rc = qwen_moe_gate_topk(
             static_cast<float*>(logits_d.p), static_cast<int32_t*>(id.p),
             static_cast<float*>(tw.p), 1, 4, 2, stream))) {
        return rc;
    }
    moe_validation_kernel<<<1, 32, 0, stream>>>(static_cast<uint16_t*>(xd.p),
        static_cast<uint8_t*>(wd.p), static_cast<float*>(sd.p),
        static_cast<float*>(yd.p), self_test_trace, k);
    router_validation_kernel<<<1, 32, 0, stream>>>(static_cast<int32_t*>(id.p),
        static_cast<float*>(tw.p), self_test_trace, 4, 2);
    return qwen::check_cuda(cudaStreamSynchronize(stream), gemm_moe, "self-test synchronize");
} catch (const std::exception& e) {
    return qwen::set_error(gemm_moe, e.what(), QWEN_CUDA_INTERNAL);
}
