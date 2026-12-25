//! `XGrammarMatcher`. Port of `dragha_engine/structure_output/matcher.py`.
//!
//! Wraps an inner [`GrammarMatcher`] (xgrammar) with DraghaEngine's trigger-token,
//! bound-token, EOS, and rollback logic. `MAX_ROLLBACK_TOKENS =
//! DRAGHAENGINE_USE_NEXTN_DECODE + 2`.

use std::collections::VecDeque;
use std::sync::Arc;

use super::{kmp_failure, CompiledGrammar, GrammarMatcher, FULL_MASK};
use crate::environ::Envs;

/// `MAX_ROLLBACK_TOKENS`.
pub fn max_rollback_tokens() -> usize {
    Envs::dragha_engine_use_nextn_decode().saturating_add(2).max(0) as usize
}

/// `allocate_vocab_mask`. `mask` is `[batch_size, ceil(vocab_size/32)]` int32.
pub fn allocate_vocab_mask(
    batch_size: usize,
    vocab_size: usize,
    _pin_memory: bool,
    fill_with_full_mask: bool,
) -> Vec<i32> {
    let (b, w) = super::bitmask_shape(batch_size, vocab_size);
    let fill = if fill_with_full_mask { FULL_MASK } else { 0 };
    vec![fill; b.saturating_mul(w)]
}

/// Validate `trigger_tokens` and `bound_token_id` invariants.
pub fn validate_trigger_bound(
    trigger_tokens: &[i64],
    bound_token_id: Option<i64>,
) -> Result<(), String> {
    if trigger_tokens.iter().any(|&t| t < 0) {
        return Err("trigger_token_ids must be a list of non-negative integers".to_string());
    }
    if let Some(bound) = bound_token_id {
        if bound < 0 {
            return Err("bound_token_id must be a non-negative integer".to_string());
        }
        if trigger_tokens.is_empty() {
            return Err("bound_token_id requires non-empty trigger_token_ids".to_string());
        }
    }
    Ok(())
}

fn validate_trigger_bound_i32(
    trigger_tokens: &[i32],
    bound_token_id: Option<i32>,
) -> Result<(), String> {
    if trigger_tokens.iter().any(|&t| t < 0) {
        return Err("trigger_token_ids must be a list of non-negative integers".to_string());
    }
    if let Some(bound) = bound_token_id {
        if bound < 0 {
            return Err("bound_token_id must be a non-negative integer".to_string());
        }
        if trigger_tokens.is_empty() {
            return Err("bound_token_id requires non-empty trigger_token_ids".to_string());
        }
    }
    Ok(())
}

/// Stateful structured-output matcher wrapping an inner [`GrammarMatcher`] with
/// trigger-token, bound-token, EOS, and rollback tracking.
pub struct XGrammarMatcher {
    /// Optional compiled grammar context kept alive for the matcher's lifetime.
    pub ctx: Option<Arc<dyn CompiledGrammar>>,
    /// EOS token ID used to detect when generation transitions past EOS.
    pub eos_token_id: Option<i32>,
    /// Bitmask row applied once EOS has been accepted.
    pub mask_after_eos: Vec<i32>,
    /// Trigger token sequence that activates grammar-constrained decoding.
    pub trigger_tokens: Vec<i32>,
    /// Optional bound token ID that forces immediate replay of `trigger_tokens`.
    pub bound_token_id: Option<i32>,

    /// Number of consecutive trigger tokens matched so far.
    pub trigger_progress: usize,
    trigger_failure: Vec<usize>,
    progress_history: VecDeque<usize>,
    /// Tokens accepted since `bound_token_id` fired (`-1` if not fired).
    pub tokens_after_bound: i64,
    /// Total tokens accepted by `inner_matcher`.
    pub tokens_in_matcher: usize,
    /// Tokens accepted after EOS (`-1` before EOS, `0` on EOS, `>0` afterwards).
    pub tokens_after_eos: i64,

    /// Optional inner grammar matcher driving constrained bitmasks.
    pub inner_matcher: Option<Box<dyn GrammarMatcher>>,
    /// Error message when this matcher represents an aborted/failed build.
    pub aborted_msg: Option<String>,
}

impl XGrammarMatcher {
    /// Construct a new [`XGrammarMatcher`], returning an error if `trigger_tokens`
    /// or `bound_token_id` fail validation.
    pub fn try_new(
        ctx: Option<Arc<dyn CompiledGrammar>>,
        eos_token_id: Option<i32>,
        mask_after_eos: Vec<i32>,
        trigger_tokens: Vec<i32>,
        bound_token_id: Option<i32>,
        inner_matcher: Option<Box<dyn GrammarMatcher>>,
    ) -> Result<XGrammarMatcher, String> {
        validate_trigger_bound_i32(&trigger_tokens, bound_token_id)?;
        let trigger_failure = kmp_failure(&trigger_tokens);
        Ok(XGrammarMatcher {
            ctx,
            eos_token_id,
            mask_after_eos,
            trigger_tokens,
            bound_token_id,
            trigger_progress: 0,
            trigger_failure,
            progress_history: VecDeque::new(),
            tokens_after_bound: -1,
            tokens_in_matcher: 0,
            tokens_after_eos: -1,
            inner_matcher,
            aborted_msg: None,
        })
    }

    /// Construct a new [`XGrammarMatcher`].
    ///
    /// # Panics
    /// Panics if `trigger_tokens` contains negative IDs, `bound_token_id` is
    /// negative, or `bound_token_id` is `Some` while `trigger_tokens` is empty.
    /// Use [`Self::try_new`] for a non-panicking constructor.
    pub fn new(
        ctx: Option<Arc<dyn CompiledGrammar>>,
        eos_token_id: Option<i32>,
        mask_after_eos: Vec<i32>,
        trigger_tokens: Vec<i32>,
        bound_token_id: Option<i32>,
        inner_matcher: Option<Box<dyn GrammarMatcher>>,
    ) -> XGrammarMatcher {
        Self::try_new(
            ctx,
            eos_token_id,
            mask_after_eos,
            trigger_tokens,
            bound_token_id,
            inner_matcher,
        )
        .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Construct an aborted matcher carrying `msg`.
    ///
    /// # Panics
    /// Panics with `"aborted_matcher msg must not be None"` if `msg` is empty.
    pub fn aborted_matcher(msg: &str) -> XGrammarMatcher {
        assert!(!msg.is_empty(), "aborted_matcher msg must not be None");
        let mut m = XGrammarMatcher::new(None, None, Vec::new(), Vec::new(), None, None);
        m.aborted_msg = Some(msg.to_string());
        m
    }

    /// Construct a matcher from a compiled grammar and an inner [`GrammarMatcher`].
    ///
    /// # Panics
    /// Panics if `trigger_tokens` / `bound_token_id` validation fails.
    pub fn from_compiled(
        compiled: Arc<dyn CompiledGrammar>,
        vocab_size: usize,
        eos_token_id: i32,
        trigger_tokens: Vec<i32>,
        bound_token_id: Option<i32>,
        inner_matcher: Box<dyn GrammarMatcher>,
    ) -> XGrammarMatcher {
        let mask_after_eos = allocate_vocab_mask(1, vocab_size, false, true);
        XGrammarMatcher::new(
            Some(compiled),
            Some(eos_token_id),
            mask_after_eos,
            trigger_tokens,
            bound_token_id,
            Some(inner_matcher),
        )
    }

    /// Return `true` if this matcher is in the aborted state.
    pub fn is_aborted(&self) -> bool {
        self.aborted_msg.is_some()
    }

    /// Mark this matcher as aborted with `msg`.
    pub fn set_aborted(&mut self, msg: &str) {
        self.aborted_msg = Some(msg.to_string());
    }

    fn trigger_pending(&self) -> bool {
        self.trigger_progress < self.trigger_tokens.len()
    }
    fn bound_fired(&self) -> bool {
        self.tokens_after_bound >= 0
    }

    /// Return `true` when grammar constraints (or bound replay) are currently active.
    pub fn constrained(&self) -> bool {
        self.bound_fired() || !self.trigger_pending()
    }

    /// Return `true` once the matcher has accepted `eos_token_id`.
    pub fn finished(&self) -> bool {
        self.tokens_after_eos >= 0
    }

    fn record_progress(&mut self) {
        if self.trigger_tokens.is_empty() {
            return;
        }
        self.progress_history.push_back(self.trigger_progress);
        let cap = max_rollback_tokens();
        while self.progress_history.len() > cap {
            self.progress_history.pop_front();
        }
    }

    /// `accept_token`.
    pub fn accept_token(&mut self, token: i32) -> bool {
        let debug_print = Envs::dragha_engine_xgrammar_debug();
        if self.trigger_pending() {
            if self.bound_fired() {
                if token != self.trigger_tokens[self.trigger_progress] {
                    return false;
                }
                self.record_progress();
                self.trigger_progress += 1;
            } else {
                self.record_progress();
                let mut progress = self.trigger_progress;
                while progress > 0 && token != self.trigger_tokens[progress] {
                    progress = self.trigger_failure[progress - 1];
                }
                if token == self.trigger_tokens[progress] {
                    progress += 1;
                }
                self.trigger_progress = progress;
            }
            if self.bound_fired() {
                self.tokens_after_bound += 1;
            } else if self.bound_token_id == Some(token) {
                self.tokens_after_bound = 0;
            }
            return true;
        }
        if self.finished() {
            self.tokens_after_eos += 1;
            return true;
        }
        let res = match self.inner_matcher.as_mut() {
            Some(m) => m.accept_token(token, debug_print),
            None => true,
        };
        if res {
            self.tokens_in_matcher += 1;
            self.record_progress();
            if self.bound_fired() {
                self.tokens_after_bound += 1;
            }
            if Some(token) == self.eos_token_id {
                debug_assert_eq!(
                    self.tokens_after_eos, -1,
                    "expected tokens_after_eos == -1 before accepting EOS, got {}",
                    self.tokens_after_eos
                );
                self.tokens_after_eos = 0;
            }
        }
        res
    }

    /// `fill_vocab_mask`. `row` is a single vocab-mask row (`ceil(vocab/32)` int32s).
    pub fn fill_vocab_mask(&mut self, row: &mut [i32]) -> bool {
        let debug_print = Envs::dragha_engine_xgrammar_debug();
        if self.bound_fired() && self.trigger_pending() {
            let expected = self.trigger_tokens[self.trigger_progress] as usize;
            row.fill(0);
            if let Some(slot) = row.get_mut(expected >> 5) {
                *slot |= (1u32 << (expected & 31)) as i32;
            }
            return true;
        }
        if self.finished() {
            let copy_len = row.len().min(self.mask_after_eos.len());
            row[..copy_len].copy_from_slice(&self.mask_after_eos[..copy_len]);
            if copy_len < row.len() {
                row[copy_len..].fill(FULL_MASK);
            }
            return true;
        }
        match self.inner_matcher.as_mut() {
            Some(m) => m.fill_next_token_bitmask(row, 0, debug_print),
            None => true,
        }
    }

    /// Non-panicking rollback by `steps` accepted tokens.
    pub fn try_rollback(&mut self, mut steps: usize) -> Result<(), String> {
        let remaining_steps = if self.finished() {
            steps.saturating_sub(self.tokens_after_eos as usize)
        } else {
            steps
        };
        if remaining_steps > 0
            && !self.trigger_tokens.is_empty()
            && remaining_steps > self.progress_history.len()
        {
            return Err(format!(
                "rollback {} steps exceeds retained trigger progress history ({}, cap {})",
                remaining_steps,
                self.progress_history.len(),
                max_rollback_tokens()
            ));
        }

        if self.finished() {
            let steps_after_eos = steps.min(self.tokens_after_eos as usize);
            self.tokens_after_eos -= steps_after_eos as i64;
            steps -= steps_after_eos;
        }
        if steps == 0 {
            return Ok(());
        }
        if self.tokens_after_eos >= 0 {
            self.tokens_after_eos = -1;
        }
        let steps_in_matcher = steps.min(self.tokens_in_matcher);
        if steps_in_matcher > 0 {
            if let Some(m) = self.inner_matcher.as_mut() {
                m.rollback(steps_in_matcher);
            }
            self.tokens_in_matcher -= steps_in_matcher;
        }
        if !self.trigger_tokens.is_empty() {
            let len = self.progress_history.len();
            self.trigger_progress = self.progress_history[len - steps];
            self.progress_history.truncate(len - steps);
        }
        if self.tokens_after_bound >= 0 {
            self.tokens_after_bound = (self.tokens_after_bound - steps as i64).max(-1);
        }
        Ok(())
    }

    /// `rollback`.
    ///
    /// # Panics
    /// Panics if `steps` exceeds the retained trigger progress history. Use
    /// [`Self::try_rollback`] for a fallible variant.
    pub fn rollback(&mut self, steps: usize) {
        self.try_rollback(steps).unwrap_or_else(|e| panic!("{e}"));
    }

    /// `copy_without_status`.
    pub fn copy_without_status(&self) -> XGrammarMatcher {
        XGrammarMatcher {
            ctx: self.ctx.clone(),
            eos_token_id: self.eos_token_id,
            mask_after_eos: self.mask_after_eos.clone(),
            trigger_tokens: self.trigger_tokens.clone(),
            bound_token_id: self.bound_token_id,
            trigger_progress: 0,
            trigger_failure: self.trigger_failure.clone(),
            progress_history: VecDeque::new(),
            tokens_after_bound: -1,
            tokens_in_matcher: 0,
            tokens_after_eos: -1,
            inner_matcher: None,
            aborted_msg: self.aborted_msg.clone(),
        }
    }

    /// `release`.
    pub fn release(&mut self) {
        self.inner_matcher = None;
        self.ctx = None;
        self.mask_after_eos.clear();
        self.trigger_tokens.clear();
        self.trigger_progress = 0;
        self.progress_history.clear();
        self.bound_token_id = None;
        self.tokens_after_bound = -1;
        self.tokens_in_matcher = 0;
    }
}

impl std::fmt::Debug for XGrammarMatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XGrammarMatcher")
            .field("eos_token_id", &self.eos_token_id)
            .field("trigger_tokens", &self.trigger_tokens)
            .field("bound_token_id", &self.bound_token_id)
            .field("trigger_progress", &self.trigger_progress)
            .field("tokens_after_bound", &self.tokens_after_bound)
            .field("tokens_in_matcher", &self.tokens_in_matcher)
            .field("tokens_after_eos", &self.tokens_after_eos)
            .field("aborted_msg", &self.aborted_msg)
            .finish_non_exhaustive()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_trigger_bound_rules() {
        assert!(validate_trigger_bound(&[1, 2, 3], None).is_ok());
        assert!(validate_trigger_bound(&[], Some(5)).is_err());
        assert!(validate_trigger_bound(&[1], Some(-1)).is_err());
        assert!(validate_trigger_bound(&[1], Some(0)).is_ok()); // 0 is valid bound
        assert!(validate_trigger_bound(&[-1], None).is_err());
    }

    #[test]
    fn trigger_progress_kmp_and_bound() {
        // trigger [1,2], bound token 9 (bound only applies while trigger pending)
        let mut m = XGrammarMatcher::new(None, Some(0), Vec::new(), vec![1, 2], Some(9), None);
        assert!(!m.constrained());
        assert!(m.accept_token(1)); // progress 1
                                    // bound token while trigger pending fires bound
        assert!(m.accept_token(9));
        assert!(m.bound_fired());
        // bound mode forces replay of remaining trigger tokens
        assert!(m.accept_token(1)); // progress 1 (trigger_progress was reset to 0)
        assert!(m.accept_token(2)); // progress 2 -> trigger done
        assert!(m.constrained());
        // rollback restores bound state
        m.rollback(1);
        assert!(m.bound_fired());
    }

    #[test]
    fn eos_then_finished() {
        let mut m = XGrammarMatcher::new(None, Some(7), vec![FULL_MASK], Vec::new(), None, None);
        // no inner matcher -> accept true; eos marks finished
        assert!(m.accept_token(7));
        assert!(m.finished());
        assert!(m.accept_token(5)); // after eos counts
        assert_eq!(m.tokens_after_eos, 1);
    }

    #[test]
    fn try_new_and_try_rollback_handle_errors_without_panicking() {
        assert!(XGrammarMatcher::try_new(None, None, Vec::new(), vec![-1], None, None).is_err());
        assert!(XGrammarMatcher::try_new(None, None, Vec::new(), vec![], Some(1), None).is_err());

        let mut m =
            XGrammarMatcher::try_new(None, None, Vec::new(), vec![1, 2], None, None).unwrap();
        assert!(m.accept_token(1));
        assert!(m.try_rollback(2).is_err());
        assert!(m.try_rollback(1).is_ok());
        assert_eq!(m.trigger_progress, 0);
    }

    #[test]
    fn fill_vocab_mask_bound_and_finished_tail() {
        let mut m = XGrammarMatcher::new(None, Some(0), vec![0x0001], vec![33, 2], Some(9), None);
        assert!(m.accept_token(9)); // fires bound; expects token 33 (word 1, bit 1)
        let mut row = vec![-1i32; 3];
        assert!(m.fill_vocab_mask(&mut row));
        assert_eq!(row, vec![0, 1 << 1, 0]);

        assert!(m.accept_token(33));
        assert!(m.accept_token(2));
        assert!(m.accept_token(0)); // EOS -> finished
        assert!(m.fill_vocab_mask(&mut row));
        assert_eq!(row, vec![0x0001, FULL_MASK, FULL_MASK]);
    }

    #[test]
    fn record_progress_eviction_and_rollback_bounds() {
        let cap = max_rollback_tokens();
        let mut m = XGrammarMatcher::new(None, None, Vec::new(), vec![10, 20], None, None);
        for _ in 0..(cap + 3) {
            assert!(m.accept_token(99));
        }
        assert!(m.try_rollback(cap + 1).is_err());
        if cap > 0 {
            assert!(m.try_rollback(cap).is_ok());
            assert_eq!(m.trigger_progress, 0);
        }
    }
}
