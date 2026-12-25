# SM120a routed FP8 MoE BK128 opt-in kernels

Header under test: `csrc/cuda_shims/qwen_moe_fp8_bk128.cuh`
Namespace: `qwen::moe::bk128`

## What is implemented

Two persistent routed FP8 E4M3 MoE prefill kernels with BK = 128 and 128-element
FP32 scale blocks, supporting both `ContiguousFp8Weights` and
`PtrTableFp8Weights`:

| Kernel | Tile | Stages | Dynamic SMEM |
| --- | --- | --- | --- |
| FC1 (`kIsFc1=true`) | BM=64, BN=32, BK=128 | 2 | 33,280 B |
| FC1 (`kIsFc1=true`) | BM=64, BN=32, BK=128 | 3 | 49,920 B |
| FC2 (`kIsFc1=false`) | BM=64, BN=64, BK=128 | 2 | 33,280 B |
| FC2 (`kIsFc1=false`) | BM=64, BN=64, BK=128 | 3 | 49,920 B |

Both stage counts satisfy the static `<= 101,376` byte SM120 opt-in
shared-memory limit. The 3-stage variants exceed the default 48 KiB dynamic
limit, so the launch helpers set `cudaFuncAttributeMaxDynamicSharedMemorySize`
and the maximum shared-memory carveout once per device/function.

Design points:

- 256 threads / 8 warps: 2 warps in M (2 m16 atoms each), 4 warps in N
  (1 n8 atom for FC1 BN=32, 2 n8 atoms for FC2 BN=64).
- 128-byte row XOR swizzle over 16-byte chunks
  (`row * 128 + ((chunk ^ (row & 7)) << 4)`), reusing the existing
  `qwen::moe_ptx` cp.async / ldmatrix.x4 / mma.m16n8k32 e4m3 /
  ld.global evict-first primitives.
- 2-stage (`stage % 2`, prefetch stage + 1) and 3-stage
  (`stage % 3`, prefetch stage + 2) circular pipelines using
  `cp.async.commit_group` / `cp.async.wait_group` plus one barrier per stage.
- Persistent CTA loop over `num_m_tiles * n_tiles`, M-swizzled in groups
  of 4 like `moe_regime_b_gemm_kernel`, with PDL
  `pdl_wait()` at entry and `pdl_trigger()` on all exits.
- One stage is exactly one 128-K scale block. Raw FP8 MMA accumulates into a
  per-stage `blk_acc` (reset each stage); promotion is
  `acc = fmaf(blk_acc, sfa * sfb, acc)` in ascending K order, then
  FC1 applies `silu(gate) * up` once in the epilogue. FC2 outputs down.
- A software scalar fallback branch is included for targets below SM89 so the
  header compiles for older archs; intended execution is SM89+/SM120a only.

## Integration API (call with the existing regime B launch arguments)

```cpp
#include "qwen_moe_fp8_bk128.cuh"  // after qwen_moe_fp8.cuh; self-includes it too

// FC1: N = inter, K = hidden, out = mid_f32 [rows, inter]
cudaError_t lerr = qwen::moe::bk128::launch_fc1(
    x_fp8_grouped, x_sf_grouped, wt, d_num_tiles, w13_view, mid_f32,
    inter, hidden, stream, enable_pdl);

// FC2: N = hidden, K = inter, out = y_grouped_f32 [rows, hidden]
lerr = qwen::moe::bk128::launch_fc2(
    mid_fp8, mid_sf, wt, d_num_tiles, w2_view, y_grouped_f32,
    hidden, inter, stream, enable_pdl);
```

- Default is 3 stages. Pass `launch_fc1<2>(...)` or `launch_fc2<2>(...)`
  for the 2-stage variants.
- Both helpers return `cudaError_t` (compatible with
  `qwen::check_cuda(lerr, gemm_moe, "...")`).
- Optional trailing `grid_cap` caps the persistent CTA count, e.g.
  `min(persistent_ctas, max_tiles * (N / kBN))`; 0 derives an
  occupancy-based persistent grid from the current device.
- `enable_pdl` should be computed by the caller as in the current path:
  `(prop.major >= 9) && qwen::moe_ptx::pdl_env_enabled()`.

Preconditions (validated where host-checkable):

- `N > 0, K > 0, N % 128 == 0, K % 128 == 0`; FC1 uses
  N = inter, K = hidden; FC2 uses N = hidden, K = inter.
- Work tiles from `qwen_moe_route_tiles` with `m_tile <= 64`, so
  `tile.m_count <= 64`.
- Activations/out layouts and weight/scale orientation are identical to
  `moe_regime_b_gemm_kernel` (see the header comment for offsets):
  FC1 weight rows `[0,N)` are gate, `[N,2N)` are up; weight scales
  are indexed by `(out_row >> 7) * (K/128) + k_block`.
- `a_grouped` 16B aligned, `sfa_grouped` 4B aligned, `out_f32` 8B
  aligned; contiguous weights 16B aligned with 16B-multiple expert stride;
  pointer-table expert pointers 16B aligned (not host-verifiable).
- Caller gates dispatch on SM89+/SM120a and on the existing alignment checks
  (`hidden % 128 == 0 && inter % 128 == 0 && w_aligned16`).

## Static checks run

```bash
# nvcc compile-only smoke test (all 8 kernel variants + both launch helpers)
bash benches/sm120_bk128/compile_check.sh

# layout / swizzle / MMA fragment / scale-block / pipeline model checks
python3 benches/sm120_bk128/verify_layout.py
```

`smoke_compile.cu` instantiates every supported combination and asserts
the expected shared-memory sizes. `verify_layout.py` mirrors the header's
shared-memory offsets, swizzle coverage, ldmatrix chunk coverage, scale block
containment, output-tile coverage and the 2/3-stage pipeline visibility model.

No GPU execution or numerical runtime validation was performed in this
environment; the validations above are compile-time/static only.
