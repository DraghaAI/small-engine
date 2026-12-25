//! Ported from Python: `dragha_engine/entrypoints/`.
//!
//! `llm.py` is the offline batched-inference entry point. There is no
//! online-serving wrapper in the Python release, so none is ported here.

pub mod llm;

pub use llm::{GenerateRequest, GenerateResult, LLM};
