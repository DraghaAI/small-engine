//! Neural-network layer primitives and sampling utilities for DraghaEngine.
//!
//! Host-CPU reference implementations (and CUDA kernel dispatch wrappers under
//! [`tilelang_ops`]) mirroring `dragha_engine/model_executor/layers/`:
//! normalization, linear projections, rotary positional embeddings, and sampling.

/// Root mean square layer normalization (`Qwen4RMSNorm`, `RMSNormGated`).
pub mod layernorm;
/// Replicated linear projections and FP8/BF16 GEMM helpers.
pub mod linear;
/// Rotary positional embeddings (`RotaryEmbedding`, leading partial MRoPE).
pub mod rotary_embedding;
/// High-level token sampler, structured-output bitmasking, and golden overrides.
pub mod sampler;
/// Low-level sampling primitives (top-p/top-k, SplitMix64 RNG, prompt logprobs).
pub mod sampler_utils;
/// TileLang custom kernel wrappers and CUDA dispatch bindings.
pub mod tilelang_ops;
