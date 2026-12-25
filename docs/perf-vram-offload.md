# VRAM-Scarcity GPU+CPU/RAM/Disk Tandem Offload

DraghaEngine never substitutes GPU inference kernels, tests, or execution paths with
CPU-only fallbacks. When a model fits within usable GPU VRAM, 100% of weights
remain GPU-resident (`StorageTier::GpuVram`, `uses_cpu_tandem() == false`).

When model weights exceed usable GPU VRAM (for example, a 500 GiB model on
380 GiB of usable VRAM), operators can opt in to **tandem execution** where
GPU executes the hot/priority tiers (up to full usable VRAM) and CPU processes
only overflow layers/routed experts backed by pinned host RAM and disk shards.

## Configuration

- `DRAGHAENGINE_ENABLE_VRAM_OFFLOAD=1`: Opt in to VRAM-scarcity tandem offload
  (default `0` / fail closed when model bytes exceed usable GPU VRAM).
- `DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB=<GiB>`: Optional ceiling for overflow shards
  placed in `StorageTier::PinnedHostRam`.
- `DRAGHAENGINE_OFFLOAD_DISK_DIR=<dir>`: Optional directory for `DiskShardStore`
  backing shards that exceed both usable GPU VRAM and pinned host RAM.

## Placement Priority & Bridge

1. **Strict Non-Substitution:** `gpu_vram_bytes == 0` or `gpu_usable_bytes == 0`
   always fails closed with an explicit error.
2. **Tier Priority (`ShardKind`):** `Embedding` / `LmHead` -> `Attention` ->
   `SharedExpert` -> `DenseFfn` -> hottest `RoutedExpert`s fill `GpuVram` first.
3. **Overflow Spill:** Remaining shards spill into `PinnedHostRam` up to the
   RAM budget, then `DiskShard` via `DiskShardStore`.
4. **HeteroMoE Integration:** `TandemExecutionPolicy::to_expert_store_limits`
   (and `hybrid_moe::expert_store_limits_from_offload`) converts the active
   placement into `ExpertStoreLimits` for concurrent CUDA + CPU routed-expert
   execution.

## Consumer GPUs with at most 32 GiB VRAM

Use the native Qwen4 CUDA backend with **disk-backed PLE**, FP8 dense projections,
and NVFP4 routed experts. Keep PLE GPU residency disabled; it would add 20.48 GB
back to VRAM (19.07 GiB).

```powershell
$env:DRAGHAENGINE_PLE_STORAGE_TIER = "disk"
$env:DRAGHAENGINE_PLE_ON_GPU = "0"
$env:DRAGHAENGINE_MOE_WEIGHT_DTYPE = "nvfp4"
$env:DRAGHAENGINE_DENSE_FP8 = "1"
$env:DRAGHAENGINE_KV_CACHE_DTYPE = "nvfp4"
$env:DRAGHAENGINE_SSM_DTYPE = "bf16"
```

Start with one sequence, a 4K context, and `gpu_memory_utilization = 0.85`.
Increase context or concurrency only after checking memory usage on the target
GPU. A long prefill still needs token-proportional activation and PLE staging;
shortening the prompt or limiting scheduler prefill batch tokens is necessary
when these exceed VRAM. No per-card fit is guaranteed without measurements.

- `DRAGHAENGINE_PLE_STORAGE_TIER=disk` retains only PLE geometry and scales in the
  process, directly gathering each requested 128-byte FP8 row from the original
  safetensors shards. It removes the **20.48 GB (19.07 GiB) pinned/aligned host
  table**. It does not delete the original checkpoint or reduce required disk
  capacity. `ram` preserves the previous behavior and remains the default; `gpu`
  holds the full table in VRAM.
- The returned FP8 rows and their GPU dequantization are identical to RAM mode.
  The existing copy path stages 2 KiB/token over PCIe, with host-to-device work
  overlapped with layer 0. Disk reads occur before that transfer, so an SSD is
  strongly preferred to a network filesystem or HDD. Disk mode trades additional
  I/O latency for a large reduction in process RAM.
- FP8 and native NVFP4 expert tensors now upload with a bounded 4 MiB scratch
  buffer instead of assembling every layer's tensors in host `Vec`s. Their GPU
  layout and byte order are unchanged. FP8-to-NVFP4 conversion still requires
  source and destination expert allocation during conversion, so startup headroom
  must be measured independently from steady-state weight size.
- NVFP4 routed weight conversion is lossy relative to the FP8 checkpoint;
  validate generation quality separately from numerical PLE equivalence.
  Consumer cards must use a CUDA architecture and kernels supported by this
  engine. In particular, older GTX/FP32-only cards are not supported by the FP8
  execution path.
- `ram` plus `DRAGHAENGINE_PLE_ON_GPU=1` retains legacy GPU placement. Setting
  `gpu` directly is preferred for new configurations.

Approximate physical weight accounting at the production shape: NVFP4 reduces
the 40 layers of routed experts from about 30.2 GiB FP8 to about 15.1 GiB; FP8
dense projections and embedding/head weights account for several more GiB.
With PLE on disk, this leaves room for a bounded cache and runtime workspace on
suitable 32 GB cards. The CUDA-only `resident_weight_bytes` report includes PLE
only when its full GPU residency was actually allocated.

### Validation and limits

Disk/host PLE row-gather equivalence, bounds checks, the environment parser,
and the PLE hash boundary tests run on CPU. Build the native CUDA libraries and
run `cargo check --features cuda --lib` for CUDA-enabled Rust type checking.
On the target card, additionally verify one cold-start generation, prompt/decode
throughput, steady-state resident weights, peak VRAM during NVFP4 conversion,
host RSS, and disk read latency. CPU tests cannot establish a card-specific VRAM
ceiling or end-to-end speed.
