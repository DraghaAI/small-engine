//! Zero-weight Prompt-Lookup / N-Gram Suffix Speculative Draft Proposer.
//!
//! Inspired by TensorRT-LLM's `SADecodingConfig` / `SuffixAutomatonManager`
//! and ModelOpt speculative decoding patterns for agentic coding and JSON
//! tool-call workloads. With zero extra draft-model weights, matches the
//! longest suffix n-gram (`min_ngram..=max_ngram`) against earlier occurrences
//! within a bounded recent context window and proposes continuation tokens.

use std::collections::HashMap;

use super::sequence::Sequence;

/// Environment variable gating the zero-weight prompt-lookup drafter.
pub const ENV_PROMPT_LOOKUP_SPEC: &str = "DRAGHAENGINE_PROMPT_LOOKUP_SPEC";

/// Configuration for [`PromptLookupProposer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptLookupConfig {
    /// Whether prompt-lookup drafting is enabled.
    pub enabled: bool,
    /// Minimum suffix n-gram length to match (clamped `>= 1`).
    pub min_ngram: usize,
    /// Maximum suffix n-gram length to match (clamped `>= min_ngram`).
    pub max_ngram: usize,
    /// Maximum draft continuation tokens proposed per step (`1..=8`).
    pub max_draft_len: usize,
    /// Bounded trailing context window scanned per proposal (e.g. 8192 tokens).
    pub search_window: usize,
    /// Prefer the most recent matching occurrence over the earliest match.
    pub prefer_most_recent: bool,
}

impl Default for PromptLookupConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_ngram: 2,
            max_ngram: 5,
            max_draft_len: 5,
            search_window: 8192,
            prefer_most_recent: true,
        }
    }
}

impl PromptLookupConfig {
    /// Construct config reading `DRAGHAENGINE_PROMPT_LOOKUP_SPEC` from the environment.
    pub fn from_env() -> Self {
        let enabled = std::env::var(ENV_PROMPT_LOOKUP_SPEC)
            .ok()
            .map(|v| {
                let s = v.trim();
                matches!(s, "1" | "true" | "TRUE" | "True" | "yes" | "YES" | "on" | "ON")
            })
            .unwrap_or(false);
        Self {
            enabled,
            ..Self::default()
        }
    }

    /// Normalize bounds so `min_ngram >= 1`, `max_ngram >= min_ngram`,
    /// `max_draft_len >= 1`, and `search_window >= 2`.
    pub fn normalized(mut self) -> Self {
        self.min_ngram = self.min_ngram.max(1);
        self.max_ngram = self.max_ngram.max(self.min_ngram);
        self.max_draft_len = self.max_draft_len.clamp(1, 16);
        self.search_window = self.search_window.max(self.min_ngram + 1);
        self
    }
}

/// Cumulative telemetry for prompt-lookup speculative drafting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptLookupStats {
    pub calls: u64,
    pub hits: u64,
    pub proposed_tokens: u64,
    pub verified_steps: u64,
    pub accepted_tokens: u64,
}

impl PromptLookupStats {
    /// Fraction of `propose` calls that produced at least one draft token.
    pub fn hit_rate(&self) -> f64 {
        if self.calls == 0 {
            0.0
        } else {
            self.hits as f64 / self.calls as f64
        }
    }

    /// Fraction of proposed draft tokens accepted by verification.
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.proposed_tokens as f64
        }
    }
}

/// Output of a single prompt-lookup draft proposal.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromptLookupDraft {
    /// Proposed continuation token IDs (empty on miss).
    pub tokens: Vec<i32>,
    /// Length of the matched suffix n-gram (`0` on miss).
    pub matched_ngram_len: usize,
    /// Start index of the match inside the scanned window.
    pub match_start_offset: usize,
}

/// Compute the number of leading tokens in `proposed` that match `actual`.
#[inline]
pub fn count_accepted_prefix(proposed: &[i32], actual: &[i32]) -> usize {
    proposed
        .iter()
        .zip(actual.iter())
        .take_while(|(a, b)| a == b)
        .count()
}

/// Zero-weight n-gram suffix speculative draft proposer with verification
/// accounting and per-request pending draft tracking.
#[derive(Clone, Debug)]
pub struct PromptLookupProposer {
    config: PromptLookupConfig,
    stats: PromptLookupStats,
    pending_drafts: HashMap<String, Vec<i32>>,
}

impl Default for PromptLookupProposer {
    fn default() -> Self {
        Self::new(PromptLookupConfig::default())
    }
}

impl PromptLookupProposer {
    pub fn new(config: PromptLookupConfig) -> Self {
        Self {
            config: config.normalized(),
            stats: PromptLookupStats::default(),
            pending_drafts: HashMap::new(),
        }
    }

    pub fn from_env() -> Self {
        Self::new(PromptLookupConfig::from_env())
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.config.enabled = enabled;
    }

    pub fn config(&self) -> &PromptLookupConfig {
        &self.config
    }

    pub fn stats(&self) -> PromptLookupStats {
        self.stats
    }

    /// Propose up to `max_draft` (defaulting to `config.max_draft_len`) continuation
    /// tokens by matching the longest suffix n-gram in the trailing `search_window`.
    pub fn propose(&mut self, context_tokens: &[i32], max_draft: Option<usize>) -> PromptLookupDraft {
        self.stats.calls += 1;

        let draft_cap = max_draft
            .unwrap_or(self.config.max_draft_len)
            .min(self.config.max_draft_len);
        if draft_cap == 0 || context_tokens.len() <= self.config.min_ngram {
            return PromptLookupDraft::default();
        }

        let win_start = context_tokens.len().saturating_sub(self.config.search_window);
        let window = &context_tokens[win_start..];
        let wlen = window.len();
        let max_n = self.config.max_ngram.min(wlen - 1);

        for n in (self.config.min_ngram..=max_n).rev() {
            let needle_start = wlen - n;
            let needle = &window[needle_start..];
            // A match at `pos` needs `pos + n < wlen` so at least 1 continuation
            // token exists before the end of `window`.
            let max_pos = needle_start - 1;
            let first = needle[0];
            let last = needle[n - 1];

            let found_pos = if self.config.prefer_most_recent {
                (0..=max_pos).rev().find(|&pos| {
                    window[pos] == first
                        && window[pos + n - 1] == last
                        && &window[pos..pos + n] == needle
                })
            } else {
                (0..=max_pos).find(|&pos| {
                    window[pos] == first
                        && window[pos + n - 1] == last
                        && &window[pos..pos + n] == needle
                })
            };

            if let Some(pos) = found_pos {
                let cont_start = pos + n;
                let cont_end = (cont_start + draft_cap).min(wlen);
                let tokens = window[cont_start..cont_end].to_vec();
                if !tokens.is_empty() {
                    self.stats.hits += 1;
                    self.stats.proposed_tokens += tokens.len() as u64;
                    return PromptLookupDraft {
                        tokens,
                        matched_ngram_len: n,
                        match_start_offset: pos,
                    };
                }
            }
        }

        PromptLookupDraft::default()
    }

    /// Record verification results for a single step (`proposed` draft tokens
    /// evaluated against target logits, with `accepted` matching tokens).
    pub fn record_verification(&mut self, proposed: usize, accepted: usize) {
        self.stats.verified_steps += 1;
        self.stats.accepted_tokens += accepted.min(proposed) as u64;
    }

    /// Verify `actual_tokens` against any pending draft stored for `request_id`
    /// and update acceptance accounting. Returns `(proposed_len, accepted_len)`.
    pub fn verify_request_tokens(
        &mut self,
        request_id: &str,
        actual_tokens: &[i32],
    ) -> (usize, usize) {
        let Some(proposed) = self.pending_drafts.remove(request_id) else {
            return (0, 0);
        };
        let accepted = count_accepted_prefix(&proposed, actual_tokens);
        self.record_verification(proposed.len(), accepted);
        (proposed.len(), accepted)
    }

    /// Propose draft tokens for `request_id` from `context_tokens` and stash them
    /// as the pending draft for next-step verification.
    pub fn propose_for_request(
        &mut self,
        request_id: &str,
        context_tokens: &[i32],
        max_draft: Option<usize>,
    ) -> PromptLookupDraft {
        let draft = self.propose(context_tokens, max_draft);
        if !draft.tokens.is_empty() {
            self.pending_drafts
                .insert(request_id.to_string(), draft.tokens.clone());
        } else {
            self.pending_drafts.remove(request_id);
        }
        draft
    }

    /// Convenience helper for [`Sequence`]: proposes draft tokens from
    /// `seq.get_token_ids()` and records them in `pending_drafts`.
    pub fn propose_for_sequence(
        &mut self,
        seq: &Sequence,
        max_draft: Option<usize>,
    ) -> PromptLookupDraft {
        self.propose_for_request(&seq.request.request_id, seq.get_token_ids(), max_draft)
    }

    /// Drop any pending draft state for a finished or aborted request.
    pub fn clear_request(&mut self, request_id: &str) {
        self.pending_drafts.remove(request_id);
    }

    /// Inspect pending draft tokens for `request_id`, if any.
    pub fn pending_draft(&self, request_id: &str) -> Option<&[i32]> {
        self.pending_drafts.get(request_id).map(Vec::as_slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_lookup_prefers_longest_and_most_recent_ngram() {
        let mut proposer = PromptLookupProposer::new(PromptLookupConfig {
            enabled: true,
            min_ngram: 2,
            max_ngram: 4,
            max_draft_len: 4,
            search_window: 1024,
            prefer_most_recent: true,
        });

        // Earlier 2-gram [10, 11] -> [99, 98]; later 3-gram [9, 10, 11] -> [20, 21, 22, 23].
        let ctx = vec![10, 11, 99, 98, 1, 9, 10, 11, 20, 21, 22, 23, 2, 9, 10, 11];
        let draft = proposer.propose(&ctx, None);
        assert_eq!(draft.matched_ngram_len, 3);
        assert_eq!(draft.tokens, vec![20, 21, 22, 23]);
        assert_eq!(proposer.stats().hits, 1);
        assert_eq!(proposer.stats().proposed_tokens, 4);
    }

    #[test]
    fn prompt_lookup_high_acceptance_on_repeated_json_tool_calls() {
        let mut proposer = PromptLookupProposer::new(PromptLookupConfig {
            enabled: true,
            min_ngram: 2,
            max_ngram: 5,
            max_draft_len: 5,
            search_window: 8192,
            prefer_most_recent: true,
        });

        // Simulate repeated JSON tool-call boilerplate:
        // {"tool":"read_file","args":{"path":"src/main.rs","offset":0,"limit":200}}
        let tool_call_template: Vec<i32> = (100..136).collect();
        // Prompt already contains the first tool call; second tool call starts with [100, 101, 102].
        let mut stream = tool_call_template.clone();
        stream.extend_from_slice(&[200, 201]); // separator
        stream.extend_from_slice(&tool_call_template[..3]);

        // Step through the remaining 33 tokens of the repeated JSON call.
        let mut idx = 3usize;
        while idx < tool_call_template.len() {
            let draft = proposer.propose(&stream, None);
            assert!(
                !draft.tokens.is_empty(),
                "expected prompt-lookup match at idx={idx}"
            );
            let remaining = &tool_call_template[idx..];
            let accepted = count_accepted_prefix(&draft.tokens, remaining);
            proposer.record_verification(draft.tokens.len(), accepted);
            assert!(accepted > 0);
            stream.extend_from_slice(&remaining[..accepted]);
            idx += accepted;
        }

        let stats = proposer.stats();
        assert!(stats.hit_rate() > 0.99);
        assert!(
            stats.acceptance_rate() >= 0.85,
            "expected high acceptance rate on repeated JSON tool call, got {:.3}",
            stats.acceptance_rate()
        );
    }

    #[test]
    fn prompt_lookup_bounded_search_window_and_miss_handling() {
        let mut proposer = PromptLookupProposer::new(PromptLookupConfig {
            enabled: true,
            min_ngram: 2,
            max_ngram: 4,
            max_draft_len: 3,
            search_window: 8,
            prefer_most_recent: true,
        });

        // Match [1, 2] sits outside the 8-token trailing window.
        let ctx = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2];
        let miss = proposer.propose(&ctx, None);
        assert!(miss.tokens.is_empty());
        assert_eq!(miss.matched_ngram_len, 0);
        assert_eq!(proposer.stats().calls, 1);
        assert_eq!(proposer.stats().hits, 0);
    }

    #[test]
    fn prompt_lookup_request_verification_lifecycle() {
        let mut proposer = PromptLookupProposer::new(PromptLookupConfig {
            enabled: true,
            ..Default::default()
        });
        let ctx = vec![7, 8, 9, 10, 11, 7, 8];
        let draft = proposer.propose_for_request("req-1", &ctx, Some(3));
        assert_eq!(draft.tokens, vec![9, 10, 11]);
        assert_eq!(proposer.pending_draft("req-1"), Some(&[9, 10, 11][..]));

        let (proposed, accepted) = proposer.verify_request_tokens("req-1", &[9, 10, 99]);
        assert_eq!(proposed, 3);
        assert_eq!(accepted, 2);
        assert!(proposer.pending_draft("req-1").is_none());
        assert_eq!(proposer.stats().accepted_tokens, 2);
        assert_eq!(proposer.stats().proposed_tokens, 3);
    }
}
