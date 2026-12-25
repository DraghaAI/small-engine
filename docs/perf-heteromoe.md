# HeteroMoE: activation-aware CPU/GPU expert balancing

This document records the HeteroMoE mechanisms from arXiv:2611.40668 and how
they map to DraghaEngine-Rust. The paper models offline throughput inference where
routed experts are in pinned host memory and some experts are cached on the GPU.

## Cost model

For a MoE call, let $c_e$ be the routed-token count for expert $e$. The active,
uncached experts are sorted hottest-first, $e_1,\dots,e_N$. If the first $m$ are
transferred, the CPU work left is $W(m)=\sum_{i>m}c_{e_i}$.

$$
t_{\mathrm{mem}}(m)=t_{\mathrm{rd}}(N-m+\theta m),\qquad
t_{\mathrm{comp}}(m)=t_{\mathrm{tok}}W(m),
$$

$$
t_{\mathrm{cpu}}(m)=t^0_{\mathrm{cpu}}+\max(t_{\mathrm{mem}}(m),t_{\mathrm{comp}}(m)),
\quad t_{\mathrm{cpu}}(N)=0.
$$

The fused CPU branch is **not** a sum of fixed per-expert costs: its memory
traffic is bounded by one expert-weight read per remaining expert, and its
compute term follows the routed token work.

The GPU branch overlaps serial H2D copies with expert kernels:

$$
t_{\mathrm{xfer}}(m)=t_{\mathrm{tr}}m+t_{\mathrm{ker}}(c_{e_m}),\qquad
t_{\mathrm{kern}}(m)=\sum_{e\in E_{\mathrm{gpu}}}t_{\mathrm{ker}}(c_e)+\sum_{i\le m}t_{\mathrm{ker}}(c_{e_i}),
$$

$$
t_{\mathrm{gpu}}(m)=t^0_{\mathrm{gpu}}+\max(t_{\mathrm{xfer}}(m),t_{\mathrm{kern}}(m)),\quad
a^*=\arg\min_{0\le m\le N}\max(t_{\mathrm{cpu}}(m),t_{\mathrm{gpu}}(m)).
$$

Because the expert sizes are equal, the hottest $m$ uncached experts maximize
CPU work removed for every fixed transfer count. Prefix sums make the full scan
linear after sorting.

## Cache and routing state

- Per-call activation counts are available from `DispatchResult::rows_by_expert`;
  they use **physical** expert IDs after EPLB remapping.
- Cache priority follows $s_e\leftarrow0.9s_e+c_e$ (activation-weighted recency).
- A transferred expert replaces the lowest-scored cached expert only when its
  score is higher. Otherwise it occupies a one-call transfer-ring slot.
- Up to eight high-scoring experts from the next layer may be prefetched while
  the current layer runs.

The host-side implementation lives in
[`src/model_executor/moe_balance/`](../src/model_executor/moe_balance/),
and the concurrent CUDA+CPU packed MXFP4/UE8M0 executor is wired in
[`src/model_executor/models/v4_modules/hybrid_moe.rs`](../src/model_executor/models/v4_modules/hybrid_moe.rs)
and [`src/device/cuda/expert_store.rs`](../src/device/cuda/expert_store.rs),
with GPU-first VRAM-scarcity tier placement in
[`src/device/offload.rs`](../src/device/offload.rs) (see also
[`docs/perf-vram-offload.md`](perf-vram-offload.md)).
In the cost model, `t_gpu` returns `0.0` when `m == 0` with zero active GPU
kernels, `prefetch_max == 0` disables next-layer prefetching explicitly,
`hybrid_moe::forward_layer` synchronizes pending H2D transfers before restaging
slots, and `mxfp4_block_dot` decodes scales via `crate::dtype::ue8m0_to_f32`.
Post-fix GPU validation (`MOE-003`/`MOE-004`) passed 2/2 on Colab RTX PRO 6000
Blackwell (`SM120a`: `cpu_mape=4.56%`, `gpu_mape=3.61%`,
`partition_agreement=100.0%`, `hybrid_vs_full_device=1.91e-3`, `T=128` `hybrid`
`32,460.7 tok/s` vs `all_cpu` `27,113.7 tok/s`; see
[`reports/colab-g4-validation/summary.md`](../reports/colab-g4-validation/summary.md)).

## Important implementation constraint

The current engine's CPU experts are f32. A large f32 expert is much larger than
an MXFP4 expert; the model can correctly choose all-CPU for a memory-bound call.
The planned hybrid executor must use the packed MXFP4/UE8M0 checkpoint layout
already described by the CUDA checkpoint loader, and it must preserve a safe
all-CPU fallback for other formats.

## Calibration and validation

Calibration stores model/device/shape/kernel fingerprints with `t_rd`,
`t_tok`, `t_cpu0`, $\theta$, `t_tr`, `t_ker(c)`, and `t_gpu0`. Missing or stale
GPU calibration must disable offload rather than use guessed constants.

Validation is **GPU-only** per repository policy. Required measurements include:

1. Roofline branch error within ±10% on held-out calls and $m^*$ agreement of at
   least 95% against an exhaustive measured sweep.
2. Hybrid vs full-device numerical comparison (BF16/MXFP4 `hybrid_moe` test tolerance `<= 3.91e-3`, with strict FP32 target `<= 3.5e-4`).
3. All-CPU vs hybrid throughput across small/large prefill and decode batches;
   do not claim speedup until recorded on a GPU host.
4. Cache slot bijection, one-copy-per-transferred-expert, and pinned-memory
   lifetime checks.
