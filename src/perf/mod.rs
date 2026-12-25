//! Performance concepts adapted from [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)
//! to this crate's CPU reference kernels.
//!
//! CUTLASS gets its throughput from a small set of structural ideas that are
//! independent of the ISA. This module ports those ideas as real, measured
//! optimizations for the crate's `f32` reference math:
//!
//! | CUTLASS concept | Rust port |
//! | --- | --- |
//! | `Swizzle<B, M, S>` bank-conflict-free shared-memory layouts | [`swizzle`] |
//! | Threadblock → warp → instruction tiling, persistent threadblocks | [`tiling`] |
//! | Stream-K / split-K work decomposition | [`tiling::StreamKScheduler`] |
//! | Epilogue fusion (`D = alpha * Acc + beta * C`, bias, activation) | [`gemm`] |
//! | Predicated tile iterators / boundary handling | [`gemm`] |
//! | Persistent worker pool | [`pool`] |
//!
//! [`gemm::gemm_nt`] / [`gemm::gemm_nt_into`] compose them and
//! [`gemm::gemm_nt_naive`] is the baseline used by `examples/cutlass_perf.rs` to
//! measure the speedup.

pub mod fastmm;
pub mod gemm;
pub mod pool;
pub mod simd;
pub mod swizzle;
pub mod tiling;

pub use gemm::{
    gemm_nn, gemm_nn_into, gemm_nt, gemm_nt_into, gemm_nt_naive, Epilogue, GemmConfig, GemmStats,
};
pub use pool::{parallel_for, parallel_for_range, pool_threads};
pub use swizzle::Swizzle;
pub use tiling::{StreamKScheduler, TileShape, WorkUnit};
