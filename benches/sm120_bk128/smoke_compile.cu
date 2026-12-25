// Compile-only smoke test for csrc/cuda_shims/qwen_moe_fp8_bk128.cuh.
// No device execution or runtime validation is performed here.
#include "qwen_moe_fp8_bk128.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace qm = qwen::moe;
namespace bk = qwen::moe::bk128;

static_assert(
    bk::moe_regime_b_bm64_bk128_smem_bytes<32, 2, true>() == 33280u,
    "FC1 2-stage SMEM must be 33,280 B");
static_assert(
    bk::moe_regime_b_bm64_bk128_smem_bytes<32, 3, true>() == 49920u,
    "FC1 3-stage SMEM must be 49,920 B");
static_assert(
    bk::moe_regime_b_bm64_bk128_smem_bytes<64, 2, false>() == 33280u,
    "FC2 2-stage SMEM must be 33,280 B");
static_assert(
    bk::moe_regime_b_bm64_bk128_smem_bytes<64, 3, false>() == 49920u,
    "FC2 3-stage SMEM must be 49,920 B");
static_assert(
    bk::moe_regime_b_bm64_bk128_smem_bytes<32, 3, true>() <=
        bk::kSm120MaxOptinSmemBytes,
    "FC1 3-stage SMEM must fit SM120 opt-in limit");
static_assert(
    bk::moe_regime_b_bm64_bk128_smem_bytes<64, 3, false>() <=
        bk::kSm120MaxOptinSmemBytes,
    "FC2 3-stage SMEM must fit SM120 opt-in limit");
static_assert(
    bk::moe_regime_b_bm64_bk128_smem_bytes<32, 2, true>() <=
        bk::kDefaultSmemLimitBytes,
    "2-stage SMEM must fit default 48 KiB dynamic limit");
static_assert(
    bk::moe_regime_b_bm64_bk128_smem_bytes<64, 2, false>() <=
        bk::kDefaultSmemLimitBytes,
    "2-stage SMEM must fit default 48 KiB dynamic limit");
static_assert(alignof(qm::QwenMoeWorkTile) == 16, "work tile ABI alignment");
static_assert(sizeof(qm::QwenMoeWorkTile) == 16, "work tile ABI size");

// Force instantiation of every supported device kernel combination:
// {FC1 kBN=32, FC2 kBN=64} x {2, 3 stages} x {Contiguous, PtrTable}.
template <typename KernelFn>
void bk128_force_kernel_instantiation(KernelFn) {}

void bk128_force_device_instantiations() {
    bk128_force_kernel_instantiation(
        &bk::moe_regime_b_bm64_bk128_kernel<32, 2, true, qm::ContiguousFp8Weights>);
    bk128_force_kernel_instantiation(
        &bk::moe_regime_b_bm64_bk128_kernel<32, 3, true, qm::ContiguousFp8Weights>);
    bk128_force_kernel_instantiation(
        &bk::moe_regime_b_bm64_bk128_kernel<32, 2, true, qm::PtrTableFp8Weights>);
    bk128_force_kernel_instantiation(
        &bk::moe_regime_b_bm64_bk128_kernel<32, 3, true, qm::PtrTableFp8Weights>);
    bk128_force_kernel_instantiation(
        &bk::moe_regime_b_bm64_bk128_kernel<64, 2, false, qm::ContiguousFp8Weights>);
    bk128_force_kernel_instantiation(
        &bk::moe_regime_b_bm64_bk128_kernel<64, 3, false, qm::ContiguousFp8Weights>);
    bk128_force_kernel_instantiation(
        &bk::moe_regime_b_bm64_bk128_kernel<64, 2, false, qm::PtrTableFp8Weights>);
    bk128_force_kernel_instantiation(
        &bk::moe_regime_b_bm64_bk128_kernel<64, 3, false, qm::PtrTableFp8Weights>);
}

// Force host launch-helper instantiation for all combinations and both
// default (3-stage) and explicit 2-stage calls. Never invoked at runtime.
cudaError_t bk128_force_host_launch_helpers(
    const uint8_t* a_grouped,
    const float* sfa_grouped,
    const qm::QwenMoeWorkTile* work_tiles,
    const int32_t* d_num_tiles,
    qm::ContiguousFp8Weights w_contig,
    qm::PtrTableFp8Weights w_ptrs,
    float* out_f32,
    int32_t N,
    int32_t K,
    cudaStream_t stream,
    bool enable_pdl
) {
    cudaError_t err = cudaSuccess;
    err = bk::launch_fc1(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_contig, out_f32,
        N, K, stream, enable_pdl);
    err = bk::launch_fc1<2>(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_contig, out_f32,
        N, K, stream, enable_pdl);
    err = bk::launch_fc1(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_ptrs, out_f32,
        N, K, stream, enable_pdl);
    err = bk::launch_fc1<2>(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_ptrs, out_f32,
        N, K, stream, enable_pdl);
    err = bk::launch_fc2(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_contig, out_f32,
        N, K, stream, enable_pdl);
    err = bk::launch_fc2<2>(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_contig, out_f32,
        N, K, stream, enable_pdl);
    err = bk::launch_fc2(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_ptrs, out_f32,
        N, K, stream, enable_pdl);
    err = bk::launch_fc2<2>(
        a_grouped, sfa_grouped, work_tiles, d_num_tiles, w_ptrs, out_f32,
        N, K, stream, enable_pdl);
    return err;
}
