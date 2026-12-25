//! Standalone multi-GPU model splitting for SM_120-class fleets.
//!
//! This crate is intentionally **independent of the engine crate**: it
//! probes devices, enumerates PP/TP/EP meshes, prices them with a
//! roofline + PCIe-collective cost model, budgets VRAM (weights + Qwen4
//! hybrid KV/GDN state), and simulates execution — all without touching
//! any existing engine file. When the fleet grows (2× RTX 5060 Ti today,
//! N× cards tomorrow) the engine later calls [`plan_split`] once at
//! startup and wires the chosen [`SplitPlan`] into its CUDA backend.
//!
//! # Quick start
//!
//! ```rust
//! use dragha_engine_multi_gpu::model::ModelSpec;
//! use dragha_engine_multi_gpu::planner::{plan_split, PlanRequest};
//! use dragha_engine_multi_gpu::topology::homogeneous_sm120;
//!
//! let model = ModelSpec::qwen4_35b_a3b_fp8();
//! let topo = homogeneous_sm120(2, 16 << 30, 448.0, 120.0, 36,
//!     dragha_engine_multi_gpu::topology::LinkKind::Pcie5).unwrap();
//! let plan = plan_split(&topo, &model, &PlanRequest::default(), None).unwrap();
//! println!("{}: {:.1} tok/s decode", plan.strategy.kind().label(),
//!     plan.estimate.decode_tok_s);
//! ```
//!
//! Modules:
//! * [`topology`] — device descriptors, link bandwidths, live CUDA probe.
//! * [`model`] — Qwen4 geometry + weight/state sizing.
//! * [`strategy`] — PP/TP/EP/DP mesh enumeration and rank layout.
//! * [`planner`] — strategy search + VRAM budgets + throughput estimates.
//! * [`kv`] — hybrid KV/GDN state budgeting and stage partitioning.
//! * [`comm`] — collective backend trait + simulator (+ NCCL adapter hook).
//! * [`exec`] — executor trait, shard descriptors, latency simulator.

pub mod comm;
pub mod error;
pub mod exec;
pub mod kv;
pub mod model;
pub mod planner;
pub mod strategy;
pub mod topology;

pub use error::{MultiGpuError, Result};
pub use exec::{MultiGpuExecutor, SimulatedExecutor};
pub use planner::{plan_split, PlanRequest, SplitPlan};
pub use strategy::{Mesh, Strategy, StrategyKind};
pub use topology::{GpuDevice, GpuTopology, LinkKind};
