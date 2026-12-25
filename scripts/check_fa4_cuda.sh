#!/usr/bin/env bash
# Name retained for migration tooling compatibility. Validates Qwen4 foundation,
# not legacy FA4/MLA. Requires a functioning CUDA device for numeric execution.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_ROOT="${CUDA_ROOT:-${CUDA_HOME:-/usr/local/cuda}}"
OUT="${DRAGHAENGINE_CUDA_SHIM_DIR:-${ROOT}/build/release/cuda_shims}"
NVCC="${NVCC:-${CUDA_ROOT}/bin/nvcc}"
DRIVER="${OUT}/test_qwen4_cuda_foundation"
[[ -x "${NVCC}" ]] || { echo "error: nvcc required (${NVCC})" >&2; exit 1; }
"${NVCC}" --version | tail -n 2
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
cat > "${DRIVER}.cu" <<'EOF'
#include "qwen_gemm_moe.hpp"
#include "qwen_attn_qsa.hpp"
#include "qwen_gdn.hpp"
#include "qwen_ops.hpp"
#include "qwen_ep.hpp"
#include <cstdio>
#include <cstdlib>

int main() {
    float h[4]{};
    float* d = nullptr;
    if (cudaMalloc(&d, sizeof(h)) != cudaSuccess) { std::fprintf(stderr, "CUDA allocation failed\n"); return 2; }
    struct Check { const char* name; int(*init)(int); int(*test)(float*,cudaStream_t); } checks[] = {
        {"gemm_moe", qwen_gemm_moe_init, qwen_gemm_moe_self_test},
        {"attn_qsa", qwen_attn_qsa_init, qwen_attn_qsa_self_test},
        {"gdn", qwen_gdn_init, qwen_gdn_self_test},
        {"ops", qwen_ops_init, qwen_ops_self_test},
    };
    int failures = 0;
    for (auto c : checks) {
        int rc=c.init(0); if(rc==0) rc=c.test(d,nullptr);
        cudaMemcpy(h,d,sizeof(h),cudaMemcpyDeviceToHost);
        std::printf("%s rc=%d max_errors=[%g,%g,%g,%g]\n",c.name,rc,h[0],h[1],h[2],h[3]);
        if(rc != 0) ++failures;
    }
    std::printf("ep nccl_available=%d init=%d (missing NCCL is a supported failure)\n",
        qwen_ep_nccl_available(),qwen_ep_init(0));
    if(qwen_moe_gate_topk(nullptr,nullptr,nullptr,1,256,8,nullptr) != -1) ++failures;
    if(qwen_rmsnorm_bf16(nullptr,nullptr,nullptr,1,2048,2048,1e-6,nullptr) != -1) ++failures;
    cudaFree(d);
    return failures != 0 ? 1 : 0;
}
EOF
"${NVCC}" -std=c++20 -O2 -I"${ROOT}/csrc/cuda_shims" "${DRIVER}.cu" \
  -L"${OUT}" -ldragha_engine_gemm_moe -ldragha_engine_attn_qsa \
  -ldragha_engine_gdn -ldragha_engine_ops -ldragha_engine_ep \
  -Xlinker -rpath,"${OUT}" -o "${DRIVER}"
"${DRIVER}"