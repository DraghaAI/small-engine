# Fast matrix multiplication: mixed accurate schemes over a vendor GEMM

This document summarizes arXiv:2611.38484 for DraghaEngine-Rust. The paper's key
idea is a calibrated planner that composes different fast matrix multiplication
schemes over a vendor GEMM and chooses a plan under a measured time/error model.

## Scheme-as-operator and fused passes

A scheme $\langle g_1\times g_2\times g_3:r\rangle$ is represented by linear
maps $L,R,P$ such that

$$\operatorname{vec}(AB)=P\left((L\operatorname{vec}A)\circ(R\operatorname{vec}B)\right).$$

At one level, $L$ forms $r$ left factors, $R$ forms $r$ right factors, the vendor
GEMM computes their products, and $P$ assembles output blocks. The level's fused
memory traffic is

$$W(m,k,n)=(g_1g_2+r)\frac{mk}{g_1g_2}+(g_2g_3+r)\frac{kn}{g_2g_3}+(g_1g_3+r)\frac{mn}{g_1g_3},$$

and its estimated time is

$$t(m,k,n)=r\,t(m/g_1,k/g_2,n/g_3)+\frac{wW(m,k,n)}{B}.$$

Each of the three passes evaluates its full straight-line program at one block
position and writes its outputs directly, avoiding one memory sweep per scalar
addition. Candidate schemes are SW $\langle2\times2\times2:7\rangle$, D48
$\langle4\times4\times4:48\rangle$, and the three orientations R336/R363/R633
of $\langle3\times3\times6:40\rangle$.

## Planner and numerical policy

The paper prices plans recursively (Eq. 6) from calibrated vendor GEMM timing
and fused-pass timing. Its order-sensitive error model is

$$\operatorname{err}^2=c^2\left(1+\frac{\beta}{N^{3/4}}\right)k_{\mathrm{leaf}}A_d^2+\sum_i\pi_{X_i}^2A_{i-1}^2,\qquad A_i=\prod_{j\le i}a_{X_j},\quad N=\prod_i\nu_{X_i}.$$

Plans are selected under an error-growth budget and a tie rule (the paper uses
3% speed / 10% error on CPU and 8% / 25% for its GPU co-execution case). The
paper uses exact power-of-two prescaling for badly scaled inputs, folded into
the top level; uniform inputs should skip it because unconditional scaling can
worsen f32 error.

## Repository status

The FastMM scheme algebra, error-model fitter, and DP planner live under
[`src/perf/fastmm/`](../src/perf/fastmm/), while the strict-FP32 CUDA
executor lives in [`src/device/cuda/fastmm.rs`](../src/device/cuda/fastmm.rs)
alongside [`examples/fastmm_calibrate.rs`](../examples/fastmm_calibrate.rs)
and [`examples/fastmm_scheme_probe.rs`](../examples/fastmm_scheme_probe.rs).
The existing `src/perf/gemm.rs` is a CPU-reference GEMM and is intentionally
not used for GPU speedup claims.

Planner & executor safeguards in tree:
- `MeasuredPrefixError` budgets and `caps.max_depth` / `caps.require_fp32_leaf`
  are part of the planner cache key and candidate filter.
- Depth-1 fallback matches `product_seconds` stream counts (`[1, 3, 4, 6]`),
  `compute_outer_factors` rejects non-finite inputs symmetrically for `A` and
  `B`, and `RuntimeConfig::from_environment` returns early when `DRAGHAENGINE_FASTMM`
  is disabled.
- Depth >= 2 executes nested child products sequentially within the assigned
  product stream and synchronizes on the parent stream before output assembly.
- `fit_error_model` zeroes column 1 (`c^2 * beta`) on classical leaf
  observations (`levels.is_empty()`) per Eq. 5.
- Post-fix Colab RTX PRO 6000 Blackwell (`SM120a`) validation (`FASTMM-002`,
  `FASTMM-003`) passed (`device::cuda::fastmm::tests` 6/6, `fastmm_scheme_probe`
  `1.1758e-7` / `1.1596e-7`, `fastmm_calibrate` exit 0: `c=553770.23`,
  `beta=5.4575`, `2304^3` 1-stream leaf `0.5614 ms`, BW `377.07 GB/s`; see
  [`reports/colab-g4-validation/summary.md`](../reports/colab-g4-validation/summary.md)).

## GPU-only validation

- Check each scheme identity in the scheme tensor form before dispatch.
- Compare planned results against true-FP32 cublasLt and verify error growth is
  within the calibrated budget.
- Benchmark against the same GPU cublasLt leaf and report the measured crossover
  and selected plan; leaf-only is a valid result.
- Validate calibration key invalidation, workspace cap, odd-shape fallback,
  and power-of-two prescaling on the GPU host.
