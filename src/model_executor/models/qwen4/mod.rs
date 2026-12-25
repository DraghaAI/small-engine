//! Qwen4 model family: hybrid Gated-DeltaNet + Qwen Sparse Attention.
//!
//! Phase 1 scaffolding. The full CPU reference (GDN, QSA + indexer,
//! GatedResidualHC, PLE, MoE, tokenizer) lands in later milestones; this
//! module currently exposes the config + math stubs the engine needs to
//! link against while DeepSeek coupling is pruned.

pub mod act;
pub mod config;
pub mod cuda_backend;
pub mod dflash2;
pub use dflash2::DFlash2RingSnapshot;
pub mod layers;
pub mod gdn;
pub mod kv_cache;
pub mod model;
pub mod moe;
pub mod mtp;
pub mod norm;
pub mod state;
pub mod tensor;
pub mod ple;
pub mod qsa;
pub mod mxfp8_loader;
pub mod rope;
pub mod tiered_lookahead;
