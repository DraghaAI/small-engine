#include "qwen_ep.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <new>
#include <vector>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#ifdef __linux__
#include <dlfcn.h>
#endif

#define QWEN_EP_OK 0
#define QWEN_EP_INVALID -1
#define QWEN_EP_CUDA -2
#define QWEN_EP_NCCL -3
#define QWEN_EP_UNSUPPORTED -4

namespace { thread_local char last_error[1024] = {}; }

extern "C" const char* qwen_ep_last_error(void) { return last_error; }

namespace {

int error(int code, const char* text) {
    std::snprintf(last_error, sizeof(last_error), "%s", text);
    return code;
}

int dtype(int value) {
    switch (value) { case 0: return 7; case 1: return 9; case 2: return 6; default: return -1; }
}

size_t dtype_bytes(int value) {
    switch (value) { case 0: return 4; case 1: case 2: return 2; default: return 0; }
}

int red_op(int value) {
    // ncclRedOp_t: 0=ncclSum, 1=ncclProd, 2=ncclMax. Public ABI: 0=sum, 1=max.
    switch (value) { case 0: return 0; case 1: return 2; default: return -1; }
}

#ifdef __linux__
#if !defined(__CUDACC__)
constexpr int kCudaMemcpyHostToDevice = 1;
constexpr int kCudaMemcpyDeviceToHost = 2;
constexpr int kCudaMemcpyDeviceToDevice = 3;
#endif

struct NcclApi {
    void* lib = nullptr;
    int (*get_unique_id)(void*) = nullptr;
    int (*comm_init_rank)(void**, int, const void*, int) = nullptr;
    int (*comm_destroy)(void*) = nullptr;
    int (*send)(const void*, size_t, int, int, void*, void*) = nullptr;
    int (*recv)(void*, size_t, int, int, void*, void*) = nullptr;
    int (*group_start)() = nullptr;
    int (*group_end)() = nullptr;
    int (*all_reduce)(const void*, void*, size_t, int, int, void*, void*) = nullptr;
    int (*all_gather)(const void*, void*, size_t, int, void*, void*) = nullptr;
    int (*reduce_scatter)(const void*, void*, size_t, int, int, void*, void*) = nullptr;
    NcclApi() {
        lib = dlopen("libnccl.so.2", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
#define LOAD(field, symbol) field = reinterpret_cast<decltype(field)>(dlsym(lib, symbol))
        LOAD(get_unique_id, "ncclGetUniqueId");
        LOAD(comm_init_rank, "ncclCommInitRank");
        LOAD(comm_destroy, "ncclCommDestroy");
        LOAD(send, "ncclSend");
        LOAD(recv, "ncclRecv");
        LOAD(group_start, "ncclGroupStart");
        LOAD(group_end, "ncclGroupEnd");
        LOAD(all_reduce, "ncclAllReduce");
        LOAD(all_gather, "ncclAllGather");
        LOAD(reduce_scatter, "ncclReduceScatter");
#undef LOAD
        if (!get_unique_id || !comm_init_rank || !comm_destroy || !send || !recv || !group_start ||
            !group_end || !all_reduce || !all_gather || !reduce_scatter) {
            dlclose(lib);
            lib = nullptr;
        }
    }
};

struct RuntimeApi {
    void* lib = nullptr;
    int (*get_count)(int*) = nullptr;
    int (*set_device)(int) = nullptr;
    int (*stream_sync)(void*) = nullptr;
    int (*event_record)(void*, void*) = nullptr;
    int (*event_sync)(void*) = nullptr;
    int (*event_create_with_flags)(void**, unsigned) = nullptr;
    int (*stream_wait_event)(void*, void*) = nullptr;
    int (*event_destroy)(void*) = nullptr;
    int (*memcpy_async)(void*, const void*, size_t, int, void*) = nullptr;
    int (*memset_async)(void*, int, size_t, void*) = nullptr;
    RuntimeApi() {
        lib = dlopen("libcudart.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
#define LOAD(field, symbol) field = reinterpret_cast<decltype(field)>(dlsym(lib, symbol))
        LOAD(get_count, "cudaGetDeviceCount");
        LOAD(set_device, "cudaSetDevice");
        LOAD(stream_sync, "cudaStreamSynchronize");
        LOAD(event_create_with_flags, "cudaEventCreateWithFlags");
        LOAD(event_record, "cudaEventRecord");
        LOAD(event_sync, "cudaEventSynchronize");
        LOAD(stream_wait_event, "cudaStreamWaitEvent");
        LOAD(event_destroy, "cudaEventDestroy");
        LOAD(memcpy_async, "cudaMemcpyAsync");
        LOAD(memset_async, "cudaMemsetAsync");
#undef LOAD
        if (!get_count || !set_device || !stream_sync || !event_create_with_flags || !event_record ||
            !event_sync || !stream_wait_event || !event_destroy || !memcpy_async || !memset_async) {
            dlclose(lib);
            lib = nullptr;
        }
    }
};

struct LibrarySet {
    NcclApi nccl;
    RuntimeApi cuda;
};

LibrarySet& libraries() { static LibrarySet instance; return instance; }

int nccl_status(int code, const char* operation) {
    if (code == 0) { last_error[0] = '\0'; return 0; }
    std::snprintf(last_error, sizeof(last_error), "%s: NCCL status %d", operation, code);
    return QWEN_EP_NCCL;
}

int cuda_status(int code, const char* operation) {
    if (code == 0) { last_error[0] = '\0'; return 0; }
    std::snprintf(last_error, sizeof(last_error), "%s: CUDA status %d", operation, code);
    return QWEN_EP_CUDA;
}
#else
struct LibrarySet { int nccl = 0; int cuda = 0; };
LibrarySet& libraries() { static LibrarySet s; return s; }
#endif

int group_code(QwenEpComm comm) {
#ifdef __linux__
    if (!comm) return error(QWEN_EP_INVALID, "collector handle must be non-null");
    if (!libraries().nccl.lib) return error(QWEN_EP_UNSUPPORTED, "NCCL 2.x not found at runtime");
    return 0;
#else
    (void)comm;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL is only available on Linux");
#endif
}

#if defined(__CUDACC__)
__global__ void __launch_bounds__(256) qwen_ep_dispatch_layout_single_rank_kernel(
    const void* __restrict__ topk_idx,
    int32_t topk_idx_bits,
    int32_t num_tokens,
    int32_t num_topk,
    int32_t num_experts,
    int32_t* __restrict__ per_rank_out,
    int32_t* __restrict__ per_rdma_rank_out,
    int32_t* __restrict__ per_expert_out,
    uint8_t* __restrict__ is_token_in_rank_out
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    bool has_valid = false;
    if (t < num_tokens) {
        for (int32_t k = 0; k < num_topk; ++k) {
            const size_t pos = static_cast<size_t>(t) * num_topk + k;
            const int64_t e = (topk_idx_bits == 32)
                ? static_cast<int64_t>(static_cast<const int32_t*>(topk_idx)[pos])
                : static_cast<const int64_t*>(topk_idx)[pos];
            if (e < 0 || e >= num_experts) continue;
            atomicAdd(per_expert_out + e, 1);
            has_valid = true;
        }
        is_token_in_rank_out[t] = has_valid ? 1u : 0u;
    }

    uint32_t mask = __ballot_sync(0xFFFFFFFFu, has_valid);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    __shared__ int32_t s_warp_counts[8];
    if (lane == 0) s_warp_counts[warp] = __popc(mask);
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t block_total = 0;
        for (int32_t w = 0; w < 8; ++w) block_total += s_warp_counts[w];
        if (block_total > 0) {
            atomicAdd(per_rank_out, block_total);
            if (per_rdma_rank_out != nullptr) {
                atomicAdd(per_rdma_rank_out, block_total);
            }
        }
    }
}

__global__ void __launch_bounds__(256) qwen_ep_dispatch_layout_kernel(
    const void* __restrict__ topk_idx,
    int32_t topk_idx_bits,
    int32_t num_tokens,
    int32_t num_topk,
    int32_t num_experts,
    int32_t num_ranks,
    int32_t experts_per_rank,
    int32_t num_nvl_ranks,
    int32_t* __restrict__ per_rank_out,
    int32_t* __restrict__ per_rdma_rank_out,
    int32_t* __restrict__ per_expert_out,
    uint8_t* __restrict__ is_token_in_rank_out
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (t >= num_tokens) return;

    uint8_t* row_in_rank = is_token_in_rank_out + static_cast<size_t>(t) * num_ranks;
    for (int32_t k = 0; k < num_topk; ++k) {
        const size_t pos = static_cast<size_t>(t) * num_topk + k;
        const int64_t e = (topk_idx_bits == 32)
            ? static_cast<int64_t>(static_cast<const int32_t*>(topk_idx)[pos])
            : static_cast<const int64_t*>(topk_idx)[pos];
        if (e < 0 || e >= num_experts) continue;
        atomicAdd(per_expert_out + e, 1);
        const int32_t r = static_cast<int32_t>(e / experts_per_rank);
        if (row_in_rank[r] == 0u) {
            row_in_rank[r] = 1u;
            atomicAdd(per_rank_out + r, 1);
            if (per_rdma_rank_out != nullptr) {
                const int32_t rdma_r = r / num_nvl_ranks;
                const int32_t rdma_base = rdma_r * num_nvl_ranks;
                bool seen_rdma = false;
                for (int32_t nr = 0; nr < num_nvl_ranks; ++nr) {
                    const int32_t peer = rdma_base + nr;
                    if (peer != r && row_in_rank[peer] != 0u) {
                        seen_rdma = true;
                        break;
                    }
                }
                if (!seen_rdma) {
                    atomicAdd(per_rdma_rank_out + rdma_r, 1);
                }
            }
        }
    }
}
#endif

} // namespace

struct QwenEpCommImpl {
    int32_t world_size = 1;
    int32_t rank = 0;
#ifdef __linux__
    void* nccl = nullptr;
#endif
};

extern "C" int32_t qwen_ep_init(int32_t device) {
#ifdef __linux__
    if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
    int count = 0;
    if (int rc = cuda_status(libraries().cuda.get_count(&count), "cudaGetDeviceCount")) return rc;
    if (device < 0 || device >= count) return error(QWEN_EP_INVALID, "device index out of range");
    if (int rc = cuda_status(libraries().cuda.set_device(device), "cudaSetDevice")) return rc;
    if (!libraries().nccl.lib) return error(QWEN_EP_UNSUPPORTED, "CUDA is available but NCCL 2.x is absent");
    last_error[0] = '\0';
    return 0;
#else
    (void)device;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL is only available on Linux");
#endif
}

extern "C" int32_t qwen_ep_nccl_available(void) {
#ifdef __linux__
    return libraries().nccl.lib ? 1 : 0;
#else
    return 0;
#endif
}

extern "C" int32_t qwen_ep_nccl_unique_id(uint8_t out_id[128]) {
#ifdef __linux__
    if (!out_id) return error(QWEN_EP_INVALID, "unique ID must be non-null");
    if (!libraries().nccl.lib) return error(QWEN_EP_UNSUPPORTED, "NCCL not found");
    return nccl_status(libraries().nccl.get_unique_id(out_id), "ncclGetUniqueId");
#else
    (void)out_id;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL requires Linux");
#endif
}

extern "C" int32_t qwen_ep_create_nccl_comm(const uint8_t id[128], int32_t rank,
    int32_t world_size, int32_t device, QwenEpComm* out) {
#ifdef __linux__
    if (!id || !out) return error(QWEN_EP_INVALID, "unique ID/output must be non-null");
    if (rank < 0 || world_size <= 0 || rank >= world_size) return error(QWEN_EP_INVALID, "invalid rank/world size");
    if (world_size == 1 && !libraries().nccl.lib) {
        if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
        int count = 0;
        if (int rc = cuda_status(libraries().cuda.get_count(&count), "cudaGetDeviceCount")) return rc;
        if (device < 0 || device >= count) return error(QWEN_EP_INVALID, "device index out of range");
        if (int rc = cuda_status(libraries().cuda.set_device(device), "cudaSetDevice")) return rc;
        QwenEpComm handle = new (std::nothrow) QwenEpCommImpl{};
        if (!handle) return error(-5, "communicator allocation failed");
        handle->world_size = 1;
        handle->rank = 0;
        handle->nccl = nullptr;
        *out = handle;
        last_error[0] = '\0';
        return 0;
    }
    if (int rc = qwen_ep_init(device)) return rc;
    QwenEpComm handle = new (std::nothrow) QwenEpCommImpl{};
    if (!handle) return error(-5, "communicator allocation failed");
    handle->world_size = world_size;
    handle->rank = rank;
    int status = libraries().nccl.comm_init_rank(&handle->nccl, world_size, id, rank);
    if (status) { delete handle; return nccl_status(status, "ncclCommInitRank"); }
    *out = handle;
    return 0;
#else
    (void)id; (void)rank; (void)world_size; (void)device; (void)out;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL requires Linux");
#endif
}

extern "C" int32_t qwen_ep_comm_destroy(QwenEpComm comm) {
#ifdef __linux__
    if (!comm) return 0;
    int rc = 0;
    if (comm->nccl) {
        if (!libraries().nccl.lib) {
            delete comm;
            return error(QWEN_EP_UNSUPPORTED, "NCCL 2.x not found at runtime");
        }
        rc = nccl_status(libraries().nccl.comm_destroy(comm->nccl), "ncclCommDestroy");
    }
    delete comm;
    return rc;
#else
    (void)comm;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL requires Linux");
#endif
}

extern "C" int32_t qwen_ep_group_start(QwenEpComm comm) {
#ifdef __linux__
    if (!comm) return error(QWEN_EP_INVALID, "collector handle must be non-null");
    if (comm->world_size == 1 && !comm->nccl) { last_error[0] = '\0'; return 0; }
    if (int rc = group_code(comm)) return rc;
    return nccl_status(libraries().nccl.group_start(), "ncclGroupStart");
#else
    (void)comm;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL requires Linux");
#endif
}

extern "C" int32_t qwen_ep_group_end(QwenEpComm comm) {
#ifdef __linux__
    if (!comm) return error(QWEN_EP_INVALID, "collector handle must be non-null");
    if (comm->world_size == 1 && !comm->nccl) { last_error[0] = '\0'; return 0; }
    if (int rc = group_code(comm)) return rc;
    return nccl_status(libraries().nccl.group_end(), "ncclGroupEnd");
#else
    (void)comm;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL requires Linux");
#endif
}

extern "C" int32_t qwen_ep_send(QwenEpComm comm, const void* send, int64_t count,
    int32_t datatype, int32_t peer, qwen_cuda_stream_t stream) {
#ifdef __linux__
    if (int rc = group_code(comm)) return rc;
    if (!send || count < 0 || dtype(datatype) < 0) return error(QWEN_EP_INVALID, "invalid send arguments");
    return nccl_status(libraries().nccl.send(send, (size_t)count, dtype(datatype), peer, comm->nccl, stream), "ncclSend");
#else
    (void)comm; (void)send; (void)count; (void)datatype; (void)peer; (void)stream;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL requires Linux");
#endif
}

extern "C" int32_t qwen_ep_recv(QwenEpComm comm, void* receive, int64_t count,
    int32_t datatype, int32_t peer, qwen_cuda_stream_t stream) {
#ifdef __linux__
    if (int rc = group_code(comm)) return rc;
    if (!receive || count < 0 || dtype(datatype) < 0) return error(QWEN_EP_INVALID, "invalid recv arguments");
    return nccl_status(libraries().nccl.recv(receive, (size_t)count, dtype(datatype), peer, comm->nccl, stream), "ncclRecv");
#else
    (void)comm; (void)receive; (void)count; (void)datatype; (void)peer; (void)stream;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL requires Linux");
#endif
}

extern "C" int32_t qwen_ep_all_reduce(QwenEpComm comm, const void* send, void* receive,
    int64_t count, int32_t datatype, int32_t reduce_op, qwen_cuda_stream_t stream) {
#ifdef __linux__
    if (!comm) return error(QWEN_EP_INVALID, "collector handle must be non-null");
    if (!send || !receive || count < 0 || dtype(datatype) < 0 || red_op(reduce_op) < 0)
        return error(QWEN_EP_INVALID, "invalid all-reduce arguments");
    if (comm->world_size == 1) {
        if (count == 0 || send == receive) { last_error[0] = '\0'; return 0; }
        const size_t bytes = static_cast<size_t>(count) * dtype_bytes(datatype);
#if defined(__CUDACC__)
        return cuda_status(static_cast<int>(cudaMemcpyAsync(
            receive, send, bytes, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream))),
            "cudaMemcpyAsync(single-rank all_reduce)");
#else
        if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
        return cuda_status(libraries().cuda.memcpy_async(
            receive, send, bytes, kCudaMemcpyDeviceToDevice, stream),
            "cudaMemcpyAsync(single-rank all_reduce)");
#endif
    }
    if (int rc = group_code(comm)) return rc;
    return nccl_status(libraries().nccl.all_reduce(send, receive, count,
        dtype(datatype), red_op(reduce_op), comm->nccl, stream), "ncclAllReduce");
#else
    (void)comm; (void)send; (void)receive; (void)count; (void)datatype; (void)reduce_op; (void)stream;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL requires Linux");
#endif
}

extern "C" int32_t qwen_ep_all_gather(QwenEpComm comm, const void* send, void* receive,
    int64_t count, int32_t datatype, qwen_cuda_stream_t stream) {
#ifdef __linux__
    if (!comm) return error(QWEN_EP_INVALID, "collector handle must be non-null");
    if (!send || !receive || count < 0 || dtype(datatype) < 0)
        return error(QWEN_EP_INVALID, "invalid all-gather arguments");
    if (comm->world_size == 1) {
        if (count == 0 || send == receive) { last_error[0] = '\0'; return 0; }
        const size_t bytes = static_cast<size_t>(count) * dtype_bytes(datatype);
#if defined(__CUDACC__)
        return cuda_status(static_cast<int>(cudaMemcpyAsync(
            receive, send, bytes, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream))),
            "cudaMemcpyAsync(single-rank all_gather)");
#else
        if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
        return cuda_status(libraries().cuda.memcpy_async(
            receive, send, bytes, kCudaMemcpyDeviceToDevice, stream),
            "cudaMemcpyAsync(single-rank all_gather)");
#endif
    }
    if (int rc = group_code(comm)) return rc;
    return nccl_status(libraries().nccl.all_gather(send, receive, count,
        dtype(datatype), comm->nccl, stream), "ncclAllGather");
#else
    (void)comm; (void)send; (void)receive; (void)count; (void)datatype; (void)stream;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL requires Linux");
#endif
}

extern "C" int32_t qwen_ep_reduce_scatter(QwenEpComm comm, const void* send, void* receive,
    int64_t count, int32_t datatype, int32_t reduce_op, qwen_cuda_stream_t stream) {
#ifdef __linux__
    if (!comm) return error(QWEN_EP_INVALID, "collector handle must be non-null");
    if (!send || !receive || count < 0 || dtype(datatype) < 0 || red_op(reduce_op) < 0)
        return error(QWEN_EP_INVALID, "invalid reduce-scatter arguments");
    if (comm->world_size == 1) {
        if (count == 0 || send == receive) { last_error[0] = '\0'; return 0; }
        const size_t bytes = static_cast<size_t>(count) * dtype_bytes(datatype);
#if defined(__CUDACC__)
        return cuda_status(static_cast<int>(cudaMemcpyAsync(
            receive, send, bytes, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream))),
            "cudaMemcpyAsync(single-rank reduce_scatter)");
#else
        if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
        return cuda_status(libraries().cuda.memcpy_async(
            receive, send, bytes, kCudaMemcpyDeviceToDevice, stream),
            "cudaMemcpyAsync(single-rank reduce_scatter)");
#endif
    }
    if (int rc = group_code(comm)) return rc;
    return nccl_status(libraries().nccl.reduce_scatter(send, receive, count,
        dtype(datatype), red_op(reduce_op), comm->nccl, stream), "ncclReduceScatter");
#else
    (void)comm; (void)send; (void)receive; (void)count; (void)datatype; (void)reduce_op; (void)stream;
    return error(QWEN_EP_UNSUPPORTED, "runtime NCCL requires Linux");
#endif
}

extern "C" int32_t qwen_ep_event_create(qwen_cuda_event_t* event) {
#ifdef __linux__
    if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
    if (!event) return error(QWEN_EP_INVALID, "event output must be non-null");
    // 0x2 = cudaEventDisableTiming; no timing dependency in EP.
    return cuda_status(libraries().cuda.event_create_with_flags(event, 2), "cudaEventCreateWithFlags");
#else
    (void)event;
    return error(QWEN_EP_UNSUPPORTED, "runtime CUDA events require Linux");
#endif
}

extern "C" int32_t qwen_ep_event_record(qwen_cuda_event_t event, qwen_cuda_stream_t stream) {
#ifdef __linux__
    if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
    if (!event) return error(QWEN_EP_INVALID, "event must be non-null");
    return cuda_status(libraries().cuda.event_record(event, stream), "cudaEventRecord");
#else
    (void)event; (void)stream;
    return error(QWEN_EP_UNSUPPORTED, "runtime CUDA events require Linux");
#endif
}

extern "C" int32_t qwen_ep_stream_wait_event(qwen_cuda_stream_t stream, qwen_cuda_event_t event) {
#ifdef __linux__
    if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
    if (!event) return error(QWEN_EP_INVALID, "event must be non-null");
    return cuda_status(libraries().cuda.stream_wait_event(stream, event), "cudaStreamWaitEvent");
#else
    (void)stream; (void)event;
    return error(QWEN_EP_UNSUPPORTED, "runtime CUDA events require Linux");
#endif
}

extern "C" int32_t qwen_ep_event_synchronize(qwen_cuda_event_t event) {
#ifdef __linux__
    if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
    if (!event) return error(QWEN_EP_INVALID, "event must be non-null");
    return cuda_status(libraries().cuda.event_sync(event), "cudaEventSynchronize");
#else
    (void)event;
    return error(QWEN_EP_UNSUPPORTED, "runtime CUDA events require Linux");
#endif
}

extern "C" int32_t qwen_ep_event_destroy(qwen_cuda_event_t event) {
#ifdef __linux__
    if (!event) return 0;
    if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
    return cuda_status(libraries().cuda.event_destroy(event), "cudaEventDestroy");
#else
    (void)event;
    return error(QWEN_EP_UNSUPPORTED, "runtime CUDA events require Linux");
#endif
}

extern "C" int32_t qwen_ep_dispatch_layout(const QwenEpDispatchLayoutArgs* args) {
#ifdef __linux__
    if (!args || !args->num_tokens_per_rank_out || !args->num_tokens_per_expert_out ||
        !args->is_token_in_rank_out) {
        return error(QWEN_EP_INVALID, "invalid arguments to qwen_ep_dispatch_layout");
    }
    if (args->num_tokens < 0 || args->num_topk < 0 || args->num_experts <= 0 || args->num_ranks <= 0) {
        return error(QWEN_EP_INVALID, "qwen_ep_dispatch_layout dimensions must be valid");
    }
    if (args->num_tokens > 0 && args->num_topk > 0 && !args->topk_idx) {
        return error(QWEN_EP_INVALID, "topk_idx must be non-null when num_tokens > 0 and num_topk > 0");
    }
    if (args->topk_idx_bits != 32 && args->topk_idx_bits != 64) {
        return error(QWEN_EP_INVALID, "topk_idx_bits must be 32 or 64");
    }
    if (args->num_experts % args->num_ranks != 0) {
        return error(QWEN_EP_INVALID, "num_experts must be divisible by num_ranks");
    }
    const int32_t num_ranks = args->num_ranks;
    const int32_t num_nvl_ranks = (args->num_nvl_ranks > 0) ? args->num_nvl_ranks : num_ranks;
    if (num_nvl_ranks <= 0 || num_ranks % num_nvl_ranks != 0) {
        return error(QWEN_EP_INVALID, "num_ranks must be divisible by num_nvl_ranks");
    }
    const int32_t num_rdma_ranks = num_ranks / num_nvl_ranks;
    const int32_t experts_per_rank = args->num_experts / num_ranks;

#if defined(__CUDACC__)
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(args->stream);
    if (int rc = cuda_status(static_cast<int>(
            cudaMemsetAsync(args->num_tokens_per_rank_out, 0, sizeof(int32_t) * num_ranks, stream)),
            "cudaMemsetAsync(per_rank)")) return rc;
    if (int rc = cuda_status(static_cast<int>(
            cudaMemsetAsync(args->num_tokens_per_expert_out, 0, sizeof(int32_t) * args->num_experts, stream)),
            "cudaMemsetAsync(per_expert)")) return rc;
    if (args->num_tokens > 0) {
        if (int rc = cuda_status(static_cast<int>(
                cudaMemsetAsync(args->is_token_in_rank_out, 0,
                                static_cast<size_t>(args->num_tokens) * num_ranks, stream)),
                "cudaMemsetAsync(is_token_in_rank)")) return rc;
    }
    if (args->num_tokens_per_rdma_rank_out) {
        if (int rc = cuda_status(static_cast<int>(
                cudaMemsetAsync(args->num_tokens_per_rdma_rank_out, 0, sizeof(int32_t) * num_rdma_ranks, stream)),
                "cudaMemsetAsync(per_rdma_rank)")) return rc;
    }
    if (args->num_tokens > 0 && args->num_topk > 0) {
        const unsigned int threads = 256u;
        const unsigned int blocks = static_cast<unsigned int>((args->num_tokens + 255) / 256);
        if (num_ranks == 1) {
            qwen_ep_dispatch_layout_single_rank_kernel<<<blocks, threads, 0, stream>>>(
                args->topk_idx, args->topk_idx_bits,
                args->num_tokens, args->num_topk, args->num_experts,
                args->num_tokens_per_rank_out,
                args->num_tokens_per_rdma_rank_out,
                args->num_tokens_per_expert_out,
                args->is_token_in_rank_out);
        } else {
            qwen_ep_dispatch_layout_kernel<<<blocks, threads, 0, stream>>>(
                args->topk_idx, args->topk_idx_bits,
                args->num_tokens, args->num_topk, args->num_experts,
                num_ranks, experts_per_rank, num_nvl_ranks,
                args->num_tokens_per_rank_out,
                args->num_tokens_per_rdma_rank_out,
                args->num_tokens_per_expert_out,
                args->is_token_in_rank_out);
        }
        if (int rc = cuda_status(static_cast<int>(cudaGetLastError()), "qwen_ep_dispatch_layout_kernel")) {
            return rc;
        }
    }
    if (args->async_finish) {
        if (args->out_event) {
            if (int rc = cuda_status(static_cast<int>(
                    cudaEventRecord(reinterpret_cast<cudaEvent_t>(args->out_event), stream)),
                    "cudaEventRecord(dispatch_layout)")) return rc;
        }
    } else {
        if (int rc = cuda_status(static_cast<int>(cudaStreamSynchronize(stream)),
                "cudaStreamSynchronize(dispatch_layout)")) return rc;
    }
    last_error[0] = '\0';
    return QWEN_EP_OK;
#else
    if (!libraries().cuda.lib) return error(QWEN_EP_CUDA, "CUDA runtime not found");
    void* stream = args->stream;

    if (args->num_tokens == 0 || args->num_topk == 0) {
        if (int rc = cuda_status(libraries().cuda.memset_async(
                args->num_tokens_per_rank_out, 0, sizeof(int32_t) * num_ranks, stream),
                "cudaMemsetAsync(per_rank)")) return rc;
        if (int rc = cuda_status(libraries().cuda.memset_async(
                args->num_tokens_per_expert_out, 0, sizeof(int32_t) * args->num_experts, stream),
                "cudaMemsetAsync(per_expert)")) return rc;
        if (args->num_tokens > 0) {
            if (int rc = cuda_status(libraries().cuda.memset_async(
                    args->is_token_in_rank_out, 0,
                    static_cast<size_t>(args->num_tokens) * num_ranks, stream),
                    "cudaMemsetAsync(is_token_in_rank)")) return rc;
        }
        if (args->num_tokens_per_rdma_rank_out) {
            if (int rc = cuda_status(libraries().cuda.memset_async(
                    args->num_tokens_per_rdma_rank_out, 0, sizeof(int32_t) * num_rdma_ranks, stream),
                    "cudaMemsetAsync(per_rdma_rank)")) return rc;
        }
        if (args->async_finish && args->out_event) {
            if (int rc = cuda_status(libraries().cuda.event_record(args->out_event, stream),
                    "cudaEventRecord(dispatch_layout)")) return rc;
        } else if (!args->async_finish) {
            if (int rc = cuda_status(libraries().cuda.stream_sync(stream),
                    "cudaStreamSynchronize(dispatch_layout)")) return rc;
        }
        last_error[0] = '\0';
        return QWEN_EP_OK;
    }

    const size_t total_idx = static_cast<size_t>(args->num_tokens) * args->num_topk;
    std::vector<int64_t> host_topk(total_idx, -1);
    if (args->topk_idx_bits == 32) {
        std::vector<int32_t> tmp(total_idx);
        if (int rc = cuda_status(libraries().cuda.memcpy_async(
                tmp.data(), args->topk_idx, total_idx * sizeof(int32_t), kCudaMemcpyDeviceToHost, stream),
                "cudaMemcpyAsync(topk_idx i32)")) return rc;
        if (int rc = cuda_status(libraries().cuda.stream_sync(stream), "cudaStreamSynchronize(topk_idx i32)")) return rc;
        for (size_t i = 0; i < total_idx; ++i) host_topk[i] = static_cast<int64_t>(tmp[i]);
    } else {
        if (int rc = cuda_status(libraries().cuda.memcpy_async(
                host_topk.data(), args->topk_idx, total_idx * sizeof(int64_t), kCudaMemcpyDeviceToHost, stream),
                "cudaMemcpyAsync(topk_idx i64)")) return rc;
        if (int rc = cuda_status(libraries().cuda.stream_sync(stream), "cudaStreamSynchronize(topk_idx i64)")) return rc;
    }

    std::vector<int32_t> per_rank(num_ranks, 0);
    std::vector<int32_t> per_rdma_rank(num_rdma_ranks, 0);
    std::vector<int32_t> per_expert(args->num_experts, 0);
    std::vector<uint8_t> in_rank(static_cast<size_t>(args->num_tokens) * num_ranks, 0);

    if (num_ranks == 1) {
        for (int32_t t = 0; t < args->num_tokens; ++t) {
            bool valid = false;
            for (int32_t k = 0; k < args->num_topk; ++k) {
                const int64_t e = host_topk[static_cast<size_t>(t) * args->num_topk + k];
                if (e < 0 || e >= args->num_experts) continue;
                per_expert[static_cast<size_t>(e)] += 1;
                valid = true;
            }
            if (valid) {
                in_rank[t] = 1;
                per_rank[0] += 1;
            }
        }
        per_rdma_rank[0] = per_rank[0];
    } else {
        std::vector<uint8_t> seen_rdma(num_rdma_ranks, 0);
        for (int32_t t = 0; t < args->num_tokens; ++t) {
            std::fill(seen_rdma.begin(), seen_rdma.end(), 0);
            for (int32_t k = 0; k < args->num_topk; ++k) {
                const int64_t e = host_topk[static_cast<size_t>(t) * args->num_topk + k];
                if (e < 0 || e >= args->num_experts) continue;
                per_expert[static_cast<size_t>(e)] += 1;
                const int32_t r = static_cast<int32_t>(e / experts_per_rank);
                if (!in_rank[static_cast<size_t>(t) * num_ranks + r]) {
                    in_rank[static_cast<size_t>(t) * num_ranks + r] = 1;
                    per_rank[r] += 1;
                }
                const int32_t rdma_r = r / num_nvl_ranks;
                if (!seen_rdma[rdma_r]) {
                    seen_rdma[rdma_r] = 1;
                    per_rdma_rank[rdma_r] += 1;
                }
            }
        }
    }

    if (int rc = cuda_status(libraries().cuda.memcpy_async(
            args->num_tokens_per_rank_out, per_rank.data(), sizeof(int32_t) * num_ranks, kCudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(per_rank)")) return rc;
    if (int rc = cuda_status(libraries().cuda.memcpy_async(
            args->num_tokens_per_expert_out, per_expert.data(), sizeof(int32_t) * args->num_experts, kCudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(per_expert)")) return rc;
    if (int rc = cuda_status(libraries().cuda.memcpy_async(
            args->is_token_in_rank_out, in_rank.data(), in_rank.size(), kCudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(is_token_in_rank)")) return rc;
    if (args->num_tokens_per_rdma_rank_out) {
        if (int rc = cuda_status(libraries().cuda.memcpy_async(
                args->num_tokens_per_rdma_rank_out, per_rdma_rank.data(), sizeof(int32_t) * num_rdma_ranks, kCudaMemcpyHostToDevice, stream),
                "cudaMemcpyAsync(per_rdma_rank)")) return rc;
    }
    if (args->async_finish && args->out_event) {
        if (int rc = cuda_status(libraries().cuda.event_record(args->out_event, stream),
                "cudaEventRecord(dispatch_layout)")) return rc;
    } else {
        if (int rc = cuda_status(libraries().cuda.stream_sync(stream),
                "cudaStreamSynchronize(dispatch_layout)")) return rc;
    }
    last_error[0] = '\0';
    return QWEN_EP_OK;
#endif
#else
    (void)args;
    return error(QWEN_EP_UNSUPPORTED, "qwen_ep_dispatch_layout requires Linux");
#endif
}
