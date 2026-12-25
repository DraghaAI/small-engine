#![recursion_limit = "512"]
//! DraghaEngine - clean-room Rust + CUDA inference engine for
//! `Qwen/Qwen4-35B-A3B-FP8`.
//!
//! The crate is a selective import of the model-agnostic runtime and
//! performance infrastructure of the reference engine, retargeted at Qwen4's
//! hybrid Gated-DeltaNet / Qwen Sparse Attention backbone. Qwen4-specific math
//! lives under [`model_executor::models::qwen4`]; CUDA bodies live in
//! `csrc/cuda_shims/` behind the typed C-ABI layer in [`device::cuda`].

pub mod attrdict;
pub mod config;
pub mod deep_cluster;
pub mod device;
pub mod distributed;
pub mod dtype;
pub mod engine;
pub mod entrypoints;
pub mod environ;
pub mod hugging_face;
pub mod logger;
pub mod model_executor;
pub mod perf;
pub mod platform;
pub mod sampling_params;
pub mod shared_memory;
pub mod structure_output;
pub mod testing;
pub mod timer;
pub mod utils;
pub mod worker;

pub use attrdict::{merge, AttrDict};
pub use environ::Envs;
pub use sampling_params::SamplingParams;
