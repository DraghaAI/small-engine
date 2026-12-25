//! Deterministic readout guards and BPE control-tag boundary auditing.
//!
//! Synthesizes:
//! - **Budget, Readout or Reasoning?** (`arXiv:2611.34068`): closes open
//!   `<think>...</think>` blocks deterministically before budget exhaustion
//!   (recovering readout accuracy lost when reasoning gets truncated mid-block)
//!   and flags trace-vs-final-answer pass-over disagreements.
//! - **Deterministic Forward-Only Weight-Space Programming** (`arXiv:2611.34612`):
//!   explicitly audits whether critical control tags (e.g., `</think>`,
//!   `<｜end▁of▁sentence｜>`) tokenize atomically as single token IDs vs.
//!   splitting across multi-token BPE boundaries.

use std::collections::VecDeque;

use crate::model_executor::model_loader::Tokenizer;

/// Audit record for one control tag's tokenization under a given [`Tokenizer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlTagAudit {
    pub tag: String,
    pub token_ids: Vec<i32>,
    /// `true` iff `tag` encodes to a single atomic token ID (safe single-token trigger).
    pub is_atomic: bool,
}

/// Inspect each control tag through `tokenizer.encode(tag)` to detect multi-token
/// BPE splits (such as `</think>` splitting across subwords in some tokenizers).
pub fn audit_control_tag_bpe(tokenizer: &dyn Tokenizer, tags: &[&str]) -> Vec<ControlTagAudit> {
    tags.iter()
        .map(|&tag| {
            let ids = tokenizer.encode(tag);
            ControlTagAudit {
                tag: tag.to_string(),
                is_atomic: ids.len() == 1,
                token_ids: ids,
            }
        })
        .collect()
}

/// Tracks open reasoning blocks and remaining token budget for one sequence,
/// deterministically forcing the `close_tokens` sequence (e.g., `</think>`)
/// before `max_tokens` expires so the final answer readout is never truncated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReasoningReadoutGuard {
    pub open_tokens: Vec<i32>,
    pub close_tokens: Vec<i32>,
    /// Tokens reserved after `close_tokens` for emitting the final answer.
    pub answer_reserve: usize,
    pub in_thinking_block: bool,
    pub closed_once: bool,
    open_match: usize,
    close_match: usize,
    pending_forced: VecDeque<i32>,
}

impl ReasoningReadoutGuard {
    pub fn new(open_tokens: Vec<i32>, close_tokens: Vec<i32>, answer_reserve: usize) -> Self {
        assert!(
            !close_tokens.is_empty(),
            "close_tokens must be non-empty for ReasoningReadoutGuard"
        );
        Self {
            open_tokens,
            close_tokens,
            answer_reserve,
            in_thinking_block: false,
            closed_once: false,
            open_match: 0,
            close_match: 0,
            pending_forced: VecDeque::new(),
        }
    }

    /// Observe an emitted token ID and update `<think>` / `</think>` state.
    pub fn observe_token(&mut self, token: i32) {
        if self.pending_forced.front().copied() == Some(token) {
            self.pending_forced.pop_front();
        }
        if !self.open_tokens.is_empty() && !self.in_thinking_block {
            if token == self.open_tokens[self.open_match] {
                self.open_match += 1;
                if self.open_match == self.open_tokens.len() {
                    self.in_thinking_block = true;
                    self.open_match = 0;
                    self.close_match = 0;
                }
            } else {
                self.open_match = usize::from(token == self.open_tokens[0]);
            }
        } else if self.in_thinking_block {
            if token == self.close_tokens[self.close_match] {
                self.close_match += 1;
                if self.close_match == self.close_tokens.len() {
                    self.in_thinking_block = false;
                    self.closed_once = true;
                    self.close_match = 0;
                    self.pending_forced.clear();
                }
            } else {
                self.close_match = usize::from(token == self.close_tokens[0]);
            }
        }
    }

    /// Check remaining output budget (`max_tokens - generated_tokens`). If inside
    /// an open reasoning block with remaining budget at or below
    /// `close_tokens.len() + answer_reserve`, queues the remaining `close_tokens`
    /// and returns the next forced token ID to inject/mask.
    pub fn check_forced_close_token(
        &mut self,
        generated_tokens: usize,
        max_tokens: usize,
    ) -> Option<i32> {
        if let Some(&next) = self.pending_forced.front() {
            return Some(next);
        }
        if !self.in_thinking_block {
            return None;
        }
        let remaining = max_tokens.saturating_sub(generated_tokens);
        let needed = self.close_tokens.len().saturating_sub(self.close_match);
        if remaining <= needed + self.answer_reserve {
            for &tok in &self.close_tokens[self.close_match..] {
                self.pending_forced.push_back(tok);
            }
            return self.pending_forced.front().copied();
        }
        None
    }
}

/// Result of auditing trace-ranked candidates against the final readout answer
/// (`arXiv:2611.34068`: detects pass-over errors on small reasoning models).
#[derive(Clone, Debug, PartialEq)]
pub struct TraceConsistencyResult {
    pub trace_best_label: Option<String>,
    pub trace_best_score: Option<f64>,
    pub final_label: String,
    pub passed_over: bool,
}

/// Compare candidate `(label, score)` pairs extracted from a reasoning trace
/// against the model's `final_answer`, flagging a pass-over disagreement when the
/// trace's highest-scoring candidate differs from `final_answer`.
pub fn audit_trace_answer_consistency(
    trace_candidates: &[(&str, f64)],
    final_answer: &str,
) -> TraceConsistencyResult {
    let best = trace_candidates
        .iter()
        .filter(|(_, s)| s.is_finite())
        .max_by(|a, b| a.1.total_cmp(&b.1));
    match best {
        Some(&(label, score)) => TraceConsistencyResult {
            trace_best_label: Some(label.to_string()),
            trace_best_score: Some(score),
            final_label: final_answer.to_string(),
            passed_over: label.trim() != final_answer.trim(),
        },
        None => TraceConsistencyResult {
            trace_best_label: None,
            trace_best_score: None,
            final_label: final_answer.to_string(),
            passed_over: false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_executor::model_loader::ByteTokenizer;

    #[test]
    fn bpe_audit_detects_split_control_tags() {
        let tok = ByteTokenizer::default();
        let audits = audit_control_tag_bpe(&tok, &["</think>", "a"]);
        assert!(!audits[0].is_atomic);
        assert_eq!(audits[0].token_ids.len(), 8);
        assert!(audits[1].is_atomic);
    }

    #[test]
    fn readout_guard_closes_open_thinking_before_budget_exhaustion() {
        let mut guard = ReasoningReadoutGuard::new(vec![100], vec![101, 102], 2);
        guard.observe_token(100);
        assert!(guard.in_thinking_block);
        // max_tokens = 8: generated 3 => remaining 5 > 2 + 2 = 4 => no force yet.
        assert_eq!(guard.check_forced_close_token(3, 8), None);
        // generated 4 => remaining 4 <= 4 => forces 101 then 102, leaving 2 tokens for answer.
        assert_eq!(guard.check_forced_close_token(4, 8), Some(101));
        guard.observe_token(101);
        assert_eq!(guard.check_forced_close_token(5, 8), Some(102));
        guard.observe_token(102);
        assert!(!guard.in_thinking_block);
        assert!(guard.closed_once);
        assert_eq!(guard.check_forced_close_token(6, 8), None);
    }

    #[test]
    fn trace_consistency_detects_pass_over_disagreement() {
        let ok = audit_trace_answer_consistency(&[("42", 0.9), ("99", 0.4)], "42");
        assert!(!ok.passed_over);
        let bad = audit_trace_answer_consistency(&[("42", 0.9), ("99", 0.4)], "99");
        assert!(bad.passed_over);
        assert_eq!(bad.trace_best_label.as_deref(), Some("42"));
    }
}
