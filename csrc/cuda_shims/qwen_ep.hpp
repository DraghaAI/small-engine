#pragma once
#include <cstdint>
#ifdef __cplusplus
extern "C" {
#endif

typedef void* qwen_cuda_stream_t;
typedef void* qwen_cuda_event_t;
typedef struct QwenEpCommImpl* QwenEpComm;

// No Engram and no vendored DeepEP device kernels: rank collectives use NCCL.
int32_t qwen_ep_init(int32_t device);
const char* qwen_ep_last_error(void);
int32_t qwen_ep_nccl_available(void);
int32_t qwen_ep_nccl_unique_id(uint8_t out_id[128]);
int32_t qwen_ep_create_nccl_comm(const uint8_t root_unique_id[128], int32_t rank,
    int32_t world_size, int32_t device, QwenEpComm* out);
int32_t qwen_ep_comm_destroy(QwenEpComm comm);

// datatype 0=FP32, 1=BF16, 2=FP16. reduce_op 0=sum, 1=max.
int32_t qwen_ep_all_reduce(QwenEpComm comm, const void* send, void* receive,
    int64_t count, int32_t datatype, int32_t reduce_op, qwen_cuda_stream_t stream);
int32_t qwen_ep_all_gather(QwenEpComm comm, const void* send, void* receive,
    int64_t count_per_rank, int32_t datatype, qwen_cuda_stream_t stream);
int32_t qwen_ep_reduce_scatter(QwenEpComm comm, const void* send, void* receive,
    int64_t count_per_rank, int32_t datatype, int32_t reduce_op, qwen_cuda_stream_t stream);

// Grouped point-to-point transport is the generic runtime-NCCL EP fallback.
// Caller provides dispatched/received buffers and combines in a second group.
int32_t qwen_ep_group_start(QwenEpComm comm);
int32_t qwen_ep_group_end(QwenEpComm comm);
int32_t qwen_ep_send(QwenEpComm comm, const void* send, int64_t count,
    int32_t datatype, int32_t peer_rank, qwen_cuda_stream_t stream);
int32_t qwen_ep_recv(QwenEpComm comm, void* receive, int64_t count,
    int32_t datatype, int32_t peer_rank, qwen_cuda_stream_t stream);

int32_t qwen_ep_event_create(qwen_cuda_event_t* event);
int32_t qwen_ep_event_record(qwen_cuda_event_t event, qwen_cuda_stream_t stream);
int32_t qwen_ep_stream_wait_event(qwen_cuda_stream_t stream, qwen_cuda_event_t event);
int32_t qwen_ep_event_synchronize(qwen_cuda_event_t event);
int32_t qwen_ep_event_destroy(qwen_cuda_event_t event);

typedef struct QwenEpDispatchLayoutArgs {
    const void* topk_idx;                   // device ptr: int32_t or int64_t [num_tokens, num_topk]
    int32_t topk_idx_bits;                  // 32 or 64
    int32_t num_tokens;
    int32_t num_topk;
    int32_t num_experts;
    int32_t num_ranks;
    int32_t num_nvl_ranks;                  // <= 0 defaults to num_ranks
    int32_t* num_tokens_per_rank_out;       // device ptr [num_ranks]
    int32_t* num_tokens_per_rdma_rank_out;  // optional device ptr [num_rdma_ranks]
    int32_t* num_tokens_per_expert_out;     // device ptr [num_experts]
    uint8_t* is_token_in_rank_out;          // device ptr [num_tokens, num_ranks]
    int32_t async_finish;                   // != 0: zero-sync (records out_event if non-null)
    qwen_cuda_stream_t stream;
    qwen_cuda_event_t out_event;            // optional
} QwenEpDispatchLayoutArgs;

// GPU-native zero-sync dispatch layout (with CUDA/CPU dual path for host C++ compilation)
// and num_ranks == 1 fast-path.
int32_t qwen_ep_dispatch_layout(const QwenEpDispatchLayoutArgs* args);

#ifdef __cplusplus
}
#endif
