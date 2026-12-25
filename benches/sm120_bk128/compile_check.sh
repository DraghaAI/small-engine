#!/usr/bin/env bash
# Compile-only static check for csrc/cuda_shims/qwen_moe_fp8_bk128.cuh.
# Requires nvcc (CUDA toolkit). Does not execute any GPU kernel.
# Usage:
#   bash benches/sm120_bk128/compile_check.sh
#   DRAGHAENGINE_BK128_ARCHS="120a" NVCC=/usr/local/cuda/bin/nvcc bash benches/sm120_bk128/compile_check.sh
# Default archs 80 89 90: sm_80 parses the <SM89 software fallback, sm_89/sm_90
# compile the mma.sync/SM89+ path. Add 120a on a CUDA 12.8+/13 toolkit that
# supports Blackwell consumer archs.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
NVCC="${NVCC:-nvcc}"
OUT_DIR="${DRAGHAENGINE_BK128_OBJ_DIR:-${TMPDIR:-/tmp}/qwen_bk128_compile_check}"
ARCHS="${DRAGHAENGINE_BK128_ARCHS:-80 89 90}"

if ! command -v "${NVCC}" >/dev/null 2>&1; then
  echo "error: nvcc not found: ${NVCC}" >&2
  exit 1
fi
mkdir -p "${OUT_DIR}"
for arch in ${ARCHS}; do
  echo "==> nvcc -c smoke_compile.cu [sm_${arch}]"
  "${NVCC}" -std=c++20 -O2 --use_fast_math -lineinfo -DNDEBUG \
    --expt-relaxed-constexpr \
    -gencode "arch=compute_${arch},code=sm_${arch}" \
    -I "${ROOT}/csrc/cuda_shims" \
    -c "${SCRIPT_DIR}/smoke_compile.cu" \
    -o "${OUT_DIR}/smoke_compile_sm${arch}.o"
done
echo "compile check passed for archs: ${ARCHS}"
