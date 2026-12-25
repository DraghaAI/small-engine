//! Structured outputs. Port of `dragha_engine/structure_output/`.
//!
//! The grammar engine itself (xgrammar `CompiledGrammar` / inner
//! `GrammarMatcher`) is an external native library in the original. Here the
//! inner matcher is abstracted as [`GrammarMatcher`]; DraghaEngine's own trigger /
//! bound / EOS / rollback logic ([`matcher::XGrammarMatcher`]) is fully ported.

use std::fmt::Debug;

/// Grammar compilation wrapper and error types.
pub mod compiler;
/// KMP failure table computation for trigger token sequences.
pub mod kmp;
/// CPU token bitmask application utilities.
pub mod mask;
/// Stateful structured-output token matcher with trigger, bound, EOS, and rollback support.
pub mod matcher;
/// Deterministic reasoning-block closure, BPE boundary audit, and trace consistency guard.
pub mod readout_guard;
/// Synchronous matcher builder and pending dispatch queue.
pub mod so_matcher_builder;

pub use kmp::kmp_failure;
pub use matcher::{allocate_vocab_mask, validate_trigger_bound, XGrammarMatcher};
pub use readout_guard::{
    audit_control_tag_bpe, audit_trace_answer_consistency, ControlTagAudit, ReasoningReadoutGuard,
    TraceConsistencyResult,
};

/// `bitmask_dtype` from xgrammar: `torch.int32`. `_FULL_MASK = -1`.
pub const FULL_MASK: i32 = -1;
/// Bits per vocab-mask word.
pub const BITMASK_WORD_BITS: usize = 32;

/// `get_bitmask_shape(batch_size, vocab_size)`.
pub fn bitmask_shape(batch_size: usize, vocab_size: usize) -> (usize, usize) {
    (batch_size, vocab_size.div_ceil(BITMASK_WORD_BITS))
}

/// Inner grammar matcher (xgrammar `GrammarMatcher` analogue).
///
/// The original calls `accept_token`, `fill_next_token_bitmask`, `rollback`.
pub trait GrammarMatcher: Send + Sync {
    /// Advance the matcher state by `token`, returning `true` if the token is accepted.
    fn accept_token(&mut self, token: i32, debug_print: bool) -> bool;
    /// Fill `vocab_mask[idx]` with the next-token bitmask. Returns `false` when
    /// the matcher has already accepted a stop token (`!IsStopTokenAccepted`).
    fn fill_next_token_bitmask(
        &mut self,
        vocab_mask: &mut [i32],
        idx: usize,
        debug_print: bool,
    ) -> bool;
    /// Roll back matcher state by `steps` accepted tokens.
    fn rollback(&mut self, steps: usize);
}

/// Compiled grammar (xgrammar `CompiledGrammar` analogue).
pub trait CompiledGrammar: Send + Sync + Debug {
    /// Human-readable grammar identifier or name for diagnostics.
    fn name(&self) -> &str;
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use compiler::XGrammarCompiler;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn structure_output_types_are_send_sync() {
        assert_send_sync::<XGrammarCompiler>();
        assert_send_sync::<XGrammarMatcher>();
        assert_send_sync::<so_matcher_builder::SOMatcherBuilder>();
        assert_send_sync::<mask::XGrammarUtils>();
        assert_send_sync::<compiler::XGrammarError>();
        assert_send_sync::<compiler::GrammarCompilerError>();
        assert_send_sync::<Arc<dyn CompiledGrammar>>();
        assert_send_sync::<Arc<dyn compiler::GrammarCompiler>>();
        assert_send_sync::<Arc<dyn so_matcher_builder::GrammarMatcherFactory>>();
        assert_send_sync::<Box<dyn GrammarMatcher>>();
    }
}
