# Plugging `dragha-engine-multi-gpu` into the engine (later)

This crate was built standalone on purpose: **no existing engine file was
modified**. When the engine grows multi-GPU detection, integration is a
small, well-defined seam. Nothing here is wired up yet — this document is
the contract.

## Detection seam

At startup, after the existing single-device probe
(`dragha_engine::device::cuda::ffi::cuda_available` /
`query_device_properties`), enumerate ordinals and hand them to:

```rust
// with --features cuda in this crate:
let topo = dragha_engine_multi_gpu::topology::probe::probe_all()?; // GpuTopology
```

`GpuTopology` carries (ordinal, name, SM, SM count, total/free VRAM,
link kind) — everything the planner needs, nothing engine-specific.

If `topo.devices.len() == 1`, keep today's single-device path untouched.

## Planning seam

```rust
use dragha_engine_multi_gpu::model::ModelSpec;
use dragha_engine_multi_gpu::planner::{plan_split, PlanRequest};

let model = ModelSpec::qwen4_35b_a3b_fp8();       // or from Qwen4TextConfig
let plan = plan_split(&topo, &model, &PlanRequest {
    context_len: cfg.max_model_len,
    batch_size:  cfg.max_num_seqs,
    ..Default::default()
}, None)?;
```

`plan` gives the engine, per device: layer slice `[layer_start, layer_end)`,
resident expert ids, spilled-expert bytes, embedding placement, and a
VRAM budget that already accounts for KV/GDN state and reserves.

Wiring into existing engine types (no changes needed here — done at
plug-in time in the engine crate):

| Multi-GPU concept | Engine counterpart |
|---|---|
| `Mesh` (PP×TP×EP) | `dragha_engine::distributed::parallel_state::RankTopology` (`dp/cp/ep/enp` sizes) |
| `CollectiveBackend` | `dragha_engine::device::cuda::comm::CudaComm` (NCCL) via `HostSliceComm` adapter in `comm::nccl_adapter` |
| `DeviceShard` | `dragha_engine::device::cuda::CudaBuffer` allocations per ordinal |
| KV/state bytes | `model_executor::models::qwen4::kv_cache` state banks |
| Cold-expert spill | `device::offload` tiered placement (pinned host RAM) |

## Execution seam

Implement `MultiGpuExecutor` (`exec.rs`) with real CUDA buffers:
`execute_decode_step` runs the token through the plan's pipeline stages,
issuing the mesh's all-reduces / all-to-alls through the engine's NCCL
`CudaComm`. Until then, `SimulatedExecutor` + `SimulatedComm` exercise the
full dataflow shape on CPU (used by the crate's tests).

## Environment knobs (suggested, engine-side)

- `DRAGHAENGINE_MULTI_GPU=auto|off|<n>` — auto-detect, disable, or cap fleet.
- `DRAGHAENGINE_MULTI_GPU_STRATEGY=auto|pp|tp|ep|ppxtp|ppxep|tpxep|3d` —
  force a mesh family; `auto` uses the planner ranking.
- `DRAGHAENGINE_EXPERT_RESIDENCY=0.0..1.0` — VRAM-resident expert fraction
  (planner relaxes automatically when full residency overflows).

## What deliberately stays out of scope here

- Real CUDA kernel launches per shard (engine `device::cuda` owns those).
- NCCL communicator creation (engine `CudaComm::init_rank` owns that;
  this crate only defines the collective trait and an adapter hook).
- Checkpoint loading/sharding (engine `CudaDevice` + safetensors reader
  own that; the planner works from `ModelSpec` sizes).
- Changing any existing engine behaviour for single-GPU fleets.
