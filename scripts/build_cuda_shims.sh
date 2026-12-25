#!/usr/bin/env bash
# Vendor-free Phase 3 Qwen4 CUDA foundation. Requires the CUDA toolkit and nvcc.
# Produces exactly libdragha_engine_{gemm_moe,attn_qsa,gdn,ops,dflash2,ep}.so under OUT.
#
# Architecture selection: DRAGHAENGINE_CUDA_ARCHS (comma-separated, e.g. "80,89,90a,120a").
#   - unset: existing defaults (CUDA >= 13 -> 90a,100f,103a,120a; otherwise 90a)
#   - "auto": compute capability of GPU 0 from nvidia-smi
#   - "multi-gpu": portable fleet set for the nvcc present (75,80,86,87,88,89,
#     90a,100f,103a,120a,121a, filtered to what this nvcc accepts)
#   - "all": every arch in the supported matrix (75,80,86,87,88,89,90a,100f,103a,
#     120a,121a) that this nvcc accepts
# Supported architectures are sm_75 (Turing) onwards — the oldest set CUDA 13
# still compiles. sm_70 (V100) is NOT supported; requesting it fails fast below.
# DRAGHAENGINE_INCLUDE_PTX=1 additionally embeds PTX (compute_<arch>) for the first arch.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${ROOT}/csrc/cuda_shims"
CUDA_ROOT="${CUDA_ROOT:-${CUDA_HOME:-/usr/local/cuda}}"
NVCC="${NVCC:-${CUDA_ROOT}/bin/nvcc}"
HOST_CXX="${HOST_CXX:-g++}"
OUT="${DRAGHAENGINE_CUDA_SHIM_DIR:-${ROOT}/build/release/cuda_shims}"
BUILD_DIR="${DRAGHAENGINE_CUDA_BUILD_DIR:-${ROOT}/build/release/cuda_shims_obj}"
mkdir -p "${OUT}" "${BUILD_DIR}"

major=""
minor=""
NVCC_SUPPORTED_ARCHS=""
init_nvcc() {
  [[ -x "${NVCC}" ]] || { echo "error: nvcc not found: ${NVCC}" >&2; exit 1; }
  local version listed
  version="$("${NVCC}" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1 \2/p')"
  major="${version%% *}"
  minor="${version#* }"
  # Space-delimited compute_<N> numbers advertised by this nvcc (e.g. " 75 80 ... ").
  NVCC_SUPPORTED_ARCHS=""
  listed="$("${NVCC}" --list-gpu-arch 2>/dev/null || true)"
  if [[ -n "${listed}" ]]; then
    NVCC_SUPPORTED_ARCHS=" $(printf '%s\n' "${listed}" | sed -n 's/^compute_\([0-9][0-9]*\).*/\1/p' | tr '\n' ' ') "
  fi
}

# Base compute capability of an arch token ("90a" -> "90", "100f" -> "100").
arch_base() {
  local arch="$1"
  arch="${arch%a}"; arch="${arch%f}"
  echo "${arch}"
}

# True when nvcc's --list-gpu-arch advertises the base arch. Old nvcc without
# --list-gpu-arch (empty list) is trusted to reject bad archs itself.
arch_supported() {
  local base
  base="$(arch_base "$1")"
  [[ -z "${NVCC_SUPPORTED_ARCHS// /}" ]] && return 0
  [[ "${NVCC_SUPPORTED_ARCHS}" == *" ${base} "* ]]
}

init_nvcc

normalize_arch() {
  local arch="$1"
  arch="${arch#sm_}"; arch="${arch#compute_}"; arch="${arch//./}"
  case "${arch}" in
    70|70a) echo "70" ;;          # Volta (V100) - unsupported, rejected below
    75|75a) echo "75" ;;          # Turing (T4/RTX 20xx)
    80|80a) echo "80" ;;          # Ampere (A100/A30)
    86) echo "86" ;;              # Ampere (A10/RTX 30xx)
    87) echo "87" ;;              # Orin
    88) echo "88" ;;              # IGX/Thor
    89|89a) echo "89" ;;          # Ada (L40S/RTX 40xx)
    90|90a|90f) echo "90a" ;;     # Hopper (H100) - keep 'a' variant
    100|100a|100f) echo "100f" ;;
    103|103a) echo "103a" ;;
    120|120a) echo "120a" ;;
    120f) echo "120f" ;;
    121|121a) echo "121a" ;;
    *) echo "${arch}" ;;
  esac
}

# Expand a named profile into the comma-separated normalized archs this nvcc accepts.
expand_profile_arches() {
  local profile="$1"
  local -a candidates=()
  case "${profile}" in
    multi-gpu|multi_gpu)
      # Full supported matrix: sm75 Turing, sm80/86/87/88 Ampere, sm89 Ada,
      # sm90 Hopper, sm100f/103a Blackwell, sm120a/121a RTX 50xx/Blackwell.
      candidates=(75 80 86 87 88 89 90a 100f 103a 120a 121a)
      ;;
    all)
      candidates=(75 80 86 87 88 89 90a 100f 103a 120a 121a)
      ;;
    *)
      echo "${profile}"
      return 0
      ;;
  esac
  local picked="" c
  for c in "${candidates[@]}"; do
    if arch_supported "${c}"; then
      picked="${picked:+${picked},}${c}"
    fi
  done
  if [[ -z "${picked}" ]]; then
    echo "error: ${NVCC} (CUDA ${major:-unknown}) reports no supported archs for profile '${profile}'" >&2
    exit 1
  fi
  echo "${picked}"
}

requested="${DRAGHAENGINE_CUDA_ARCHS:-}"

if [[ -z "${requested}" ]]; then
  if [[ -n "${major}" && "${major}" -ge 13 ]]; then
    ARCHS="90a,100f,103a,120a"
  else
    ARCHS="90a"
  fi
elif [[ "${requested}" == "auto" ]]; then
  ARCHS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .\r')"
else
  ARCHS="$(expand_profile_arches "${requested}")"
fi

# Validate explicitly-requested archs up front with an actionable message instead of
# letting nvcc emit a cryptic "Unsupported gpu architecture" error.
for token in ${ARCHS//,/ }; do
  [[ -z "${token}" ]] && continue
  norm="$(normalize_arch "${token}")"
  if ! arch_supported "${norm}"; then
    if [[ "${norm}" == "70" ]]; then
      echo "error: sm_70 (V100/Volta) is not supported; supported architectures are sm_75 (Turing) onwards." >&2
    else
      echo "error: ${NVCC} (CUDA ${major:-unknown}) does not support sm_${norm}; supported compute archs:$(printf ' %s' ${NVCC_SUPPORTED_ARCHS:-unknown})" >&2
    fi
    exit 1
  fi
done

BUILD_EP="${DRAGHAENGINE_BUILD_EP:-1}"
INCLUDE_PTX="${DRAGHAENGINE_INCLUDE_PTX:-0}"
CUDA13_EXTRA_VEC="${DRAGHAENGINE_CUDA13_EXTRA_VEC:-1}"
CUDA13_SPLIT_COMPILE="${DRAGHAENGINE_CUDA13_SPLIT_COMPILE:-1}"
COMMON_FLAGS=(-std=c++20 -O3 --use_fast_math -lineinfo -DNDEBUG
  --expt-relaxed-constexpr -Xcompiler -fPIC -I"${SRC}" -I"${CUDA_ROOT}/include")
# CUDA13 tile flags, withheld from qwen_gdn.cu (see compile_cuda). Kept in a
# separate array: filtering "-split-compile 0" out of COMMON_FLAGS by value
# would orphan the stray "0" argument.
TILE_FLAGS=()
if [[ -n "${major}" && "${major}" -ge 13 ]]; then
  COMMON_FLAGS+=(-DDRAGHAENGINE_CUDA13=1 -t 0 --ptxas-options=-O3)
  if [[ "${CUDA13_EXTRA_VEC}" != "0" ]]; then
    TILE_FLAGS+=(--extra-device-vectorization)
  fi
  if [[ "${CUDA13_SPLIT_COMPILE}" != "0" ]]; then
    TILE_FLAGS+=(-split-compile 0)
  fi
fi
LINK=(-shared -L"${CUDA_ROOT}/lib64")
if [[ -d "${CUDA_ROOT}/lib64/stubs" ]]; then
  LINK+=(-L"${CUDA_ROOT}/lib64/stubs")
fi
LINK+=(-lcudart -ldl -Xlinker -z,defs)

# No nccl headers, libraries, PyTorch, DeepGEMM, FlashMLA or cuBLAS required.
# EP dynamic-loads CUDA/NCCL, and cleanly reports unsupported if not found.
compile_cuda() {
  local name="$1"; shift
  local source="$1"; shift
  local -a gencode=()
  local raw="${ARCHS//,/ }"
  local first=""
  for arch in ${raw}; do
    [[ -z "${arch}" ]] && continue
    arch="$(normalize_arch "${arch}")"
    [[ -z "${first}" ]] && first="${arch}"
    gencode+=(-gencode "arch=compute_${arch},code=sm_${arch}")
  done
  if [[ "${INCLUDE_PTX}" == "1" && -n "${first}" ]]; then
    # Fallback PTX for the first normalized architecture, alongside requested cubins.
    # Only a trailing family-specific 'f' is stripped (100f -> compute_100); plain
    # numeric archs (75/80/89) and arch-specific 'a' variants (90a/120a) are valid
    # PTX targets as-is and must not be truncated.
    local ptx_arch="${first%f}"
    gencode+=(-gencode "arch=compute_${ptx_arch},code=compute_${ptx_arch}")
  fi
  local -a use_flags=("${COMMON_FLAGS[@]}")
  # WS3 build fix (reports/DRAGHAENGINE_VS_BASALT.md §3): qwen_gdn.cu hit a ptxas
  # syntax error under CUDA 13.2; verified clean on CUDA 13.5+ (-24 ms on 16K prefill).
  # minor parsed in init_nvcc
  local gdn_vec_default="0"
  if [[ -n "${major}" && ( "${major}" -gt 13 || ( "${major}" -eq 13 && -n "${minor}" && "${minor}" -ge 5 ) ) ]]; then
    gdn_vec_default="1"
  fi
  if [[ "$name" != "dragha_engine_gdn" || "${DRAGHAENGINE_GDN_TILE_FLAGS:-${gdn_vec_default}}" == "1" ]]; then
    use_flags+=("${TILE_FLAGS[@]}")
  fi
  # WS3 build fix (§3): qwen_ops.cu cicc >25 CPU-min at -O3 under CUDA 13;
  # -O2 keeps host/cicc fast while --ptxas-options=-O3 still optimizes SASS.
  if [[ "$name" == "dragha_engine_ops" ]]; then
    use_flags+=(-O2)
  fi
  echo "==> lib${name}.so (${source##*/}) [archs: ${ARCHS}]"
  "${NVCC}" "${use_flags[@]}" "${gencode[@]}" "${source}" \
    -o "${OUT}/lib${name}.so" "${LINK[@]}" "$@"
}

compile_cuda dragha_engine_gemm_moe "${SRC}/qwen_gemm_moe.cpp" -x cu
compile_cuda dragha_engine_attn_qsa "${SRC}/qwen_attn_qsa.cu"
compile_cuda dragha_engine_gdn "${SRC}/qwen_gdn.cu"
compile_cuda dragha_engine_ops "${SRC}/qwen_ops.cu"
compile_cuda dragha_engine_dflash2 "${SRC}/qwen_dflash2.cu"
if [[ "${BUILD_EP}" == "1" ]]; then
  echo "==> libdragha_engine_ep.so [runtime dlopen NCCL; no NCCL compile dependency]"
  "${HOST_CXX}" -std=c++20 -O3 -fPIC -shared -Wl,-z,defs \
    -I"${SRC}" "${SRC}/qwen_ep.cpp" -o "${OUT}/libdragha_engine_ep.so" -ldl
else
  echo "==> libdragha_engine_ep.so skipped (DRAGHAENGINE_BUILD_EP=0)"
fi

# Optional direct CUTLASS SM120 FP8 Grouped GEMM shim (loaded dynamically via dlopen;
# falls back cleanly to bk128/bm16 when absent).
CUTLASS_INC="${DRAGHAENGINE_CUTLASS_INC:-}"
FLASHINFER_INC="${DRAGHAENGINE_FLASHINFER_INC:-}"
if [[ -z "${CUTLASS_INC}" || -z "${FLASHINFER_INC}" ]]; then
  for _cand in \
    "$(python3 -c 'import importlib.util, pathlib; sp=importlib.util.find_spec("flashinfer"); print(pathlib.Path(sp.submodule_search_locations[0]) / "data") if sp else None' 2>/dev/null || true)" \
    /usr/local/lib/python*/dist-packages/flashinfer/data; do
    if [[ -d "${_cand}/cutlass/include" && -d "${_cand}/include/flashinfer/gemm" ]]; then
      CUTLASS_INC="${CUTLASS_INC:-${_cand}/cutlass/include}"
      FLASHINFER_INC="${FLASHINFER_INC:-${_cand}/include}"
      break
    fi
  done
fi
if [[ "${ARCHS}" == *"120a"* && -n "${CUTLASS_INC}" && -n "${FLASHINFER_INC}" && -f "${SRC}/qwen_cutlass_moe_sm120.cu" ]]; then
  echo "==> libdragha_engine_cutlass_moe.so (qwen_cutlass_moe_sm120.cu) [SM120 CUTLASS]"
  "${NVCC}" -std=c++20 -O3 --use_fast_math -DNDEBUG --expt-relaxed-constexpr -Xcompiler -fPIC \
    -I"${SRC}" -I"${CUDA_ROOT}/include" -I"${CUTLASS_INC}" -I"${CUTLASS_INC}/../tools/util/include" -I"${FLASHINFER_INC}" \
    -gencode arch=compute_120a,code=sm_120a \
    "${SRC}/qwen_cutlass_moe_sm120.cu" -o "${OUT}/libdragha_engine_cutlass_moe.so" \
    -shared -L"${CUDA_ROOT}/lib64" -lcudart
fi

echo "Built vendor-free Qwen4 foundation in ${OUT}"