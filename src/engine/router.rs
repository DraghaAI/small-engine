//! Budget-aware dynamic conditional-computation router for `LLMEngine` / `Scheduler`.
//!
//! Synthesizes:
//! - **MeterRouter** (`arXiv:2611.34327`): conservative token/cost Meter that
//!   filters unaffordable execution tiers and clamps per-request `max_tokens`
//!   so total spend stays within the allocated budget.
//! - **JOVE-ICE** (`arXiv:2611.33735`): 3-tier intent/complexity cascade
//!   (`Tier1Deterministic`, `Tier2SpeculativeDraft`, `Tier3FullCompute`) so
//!   routine/structured queries avoid unnecessary heavy compute.
//! - **Unified Allocation** (`arXiv:2611.34112`): $\mathcal{T}_{\text{Allocate}} \circ \mathcal{S}_{\text{Inspect}}$
//!   with telemetry covering tier selection, clamping, and budget compliance.

use crate::sampling_params::SamplingParams;

/// Execution tier selected for an incoming inference request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExecutionTier {
    /// Tier 1: Deterministic/grammar-constrained or ultra-short fast-path.
    Tier1Deterministic = 1,
    /// Tier 2: Speculative / draft-accelerated decoding (`MTP` / `DFlash` / tight cap).
    Tier2SpeculativeDraft = 2,
    /// Tier 3: Full Qwen4-V4 compute budget.
    Tier3FullCompute = 3,
}

/// Hard token/latency budget meter enforced across requests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetMeter {
    /// Total remaining token budget (prompt + completion units, or completion tokens).
    pub remaining_tokens: usize,
    /// Hard per-request cap for Tier 1 requests.
    pub tier1_cap: i32,
    /// Hard per-request cap for Tier 2 requests.
    pub tier2_cap: i32,
    /// Hard per-request cap for Tier 3 requests.
    pub tier3_cap: i32,
    /// Prompt length threshold above which a request escalates to Tier 3.
    pub complex_prompt_threshold: usize,
    /// Latency target in milliseconds (informational guard for escalation).
    pub latency_budget_ms: f64,
}

impl Default for BudgetMeter {
    fn default() -> Self {
        Self {
            remaining_tokens: usize::MAX / 2,
            tier1_cap: 64,
            tier2_cap: 256,
            tier3_cap: 4096,
            complex_prompt_threshold: 512,
            latency_budget_ms: 5000.0,
        }
    }
}

/// Routing outcome produced by [`BudgetMeterRouter::route_and_clamp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteDecision {
    pub tier: ExecutionTier,
    pub original_max_tokens: i32,
    pub granted_max_tokens: i32,
    pub clamped_by_budget: bool,
    pub preferred_draft_steps: i32,
}

/// Cumulative routing telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouterStats {
    pub tier1_count: usize,
    pub tier2_count: usize,
    pub tier3_count: usize,
    pub clamped_count: usize,
    pub rejected_count: usize,
    pub reserved_tokens_total: usize,
}

/// Intent- and budget-aware 3-tier conditional compute router.
#[derive(Clone, Debug)]
pub struct BudgetMeterRouter {
    pub meter: BudgetMeter,
    pub stats: RouterStats,
}

impl Default for BudgetMeterRouter {
    fn default() -> Self {
        Self::new(BudgetMeter::default())
    }
}

impl BudgetMeterRouter {
    pub fn new(meter: BudgetMeter) -> Self {
        Self {
            meter,
            stats: RouterStats::default(),
        }
    }

    /// Inspect request features and remaining budget to assign an [`ExecutionTier`]
    /// and clamp `params.max_tokens` inside the remaining budget.
    pub fn route_and_clamp(
        &mut self,
        prompt_len: usize,
        params: &mut SamplingParams,
    ) -> Result<RouteDecision, String> {
        if self.meter.remaining_tokens == 0 {
            self.stats.rejected_count += 1;
            return Err("BudgetMeter exhausted: 0 remaining tokens".to_string());
        }

        let original = params.max_tokens.max(1);
        let has_schema = params.so_args.is_some();

        // Tier inspection:
        // - Tier 1: structured-output / deterministic short responses (<= tier1_cap)
        // - Tier 2: moderate prompts with speculative draft acceleration
        // - Tier 3: long-context or high-max_tokens requests
        let desired_tier = if has_schema && original <= self.meter.tier1_cap && prompt_len <= 256 {
            ExecutionTier::Tier1Deterministic
        } else if prompt_len <= self.meter.complex_prompt_threshold
            && original <= self.meter.tier2_cap
        {
            ExecutionTier::Tier2SpeculativeDraft
        } else {
            ExecutionTier::Tier3FullCompute
        };

        // Downgrade if remaining budget cannot sustain Tier 3 / Tier 2 caps.
        let tier = match desired_tier {
            ExecutionTier::Tier3FullCompute
                if self.meter.remaining_tokens <= self.meter.tier1_cap.max(1) as usize =>
            {
                ExecutionTier::Tier1Deterministic
            }
            ExecutionTier::Tier3FullCompute
                if self.meter.remaining_tokens <= self.meter.tier2_cap.max(1) as usize =>
            {
                ExecutionTier::Tier2SpeculativeDraft
            }
            ExecutionTier::Tier2SpeculativeDraft
                if self.meter.remaining_tokens <= self.meter.tier1_cap.max(1) as usize =>
            {
                ExecutionTier::Tier1Deterministic
            }
            t => t,
        };

        let tier_cap = match tier {
            ExecutionTier::Tier1Deterministic => self.meter.tier1_cap.max(1),
            ExecutionTier::Tier2SpeculativeDraft => self.meter.tier2_cap.max(1),
            ExecutionTier::Tier3FullCompute => self.meter.tier3_cap.max(1),
        };

        let budget_cap = self.meter.remaining_tokens.min(i32::MAX as usize) as i32;
        let granted = original.min(tier_cap).min(budget_cap).max(1);
        let clamped = granted < original;

        params.max_tokens = granted;
        self.meter.remaining_tokens = self.meter.remaining_tokens.saturating_sub(granted as usize);

        match tier {
            ExecutionTier::Tier1Deterministic => self.stats.tier1_count += 1,
            ExecutionTier::Tier2SpeculativeDraft => self.stats.tier2_count += 1,
            ExecutionTier::Tier3FullCompute => self.stats.tier3_count += 1,
        }
        if clamped {
            self.stats.clamped_count += 1;
        }
        self.stats.reserved_tokens_total += granted as usize;

        let preferred_draft_steps = match tier {
            ExecutionTier::Tier1Deterministic => 0,
            ExecutionTier::Tier2SpeculativeDraft => 4,
            ExecutionTier::Tier3FullCompute => 2,
        };

        Ok(RouteDecision {
            tier,
            original_max_tokens: original,
            granted_max_tokens: granted,
            clamped_by_budget: clamped,
            preferred_draft_steps,
        })
    }

    /// Refund unused tokens when a request finishes before `granted_max_tokens`.
    pub fn refund_unused(&mut self, granted: i32, actual_generated: usize) {
        let g = granted.max(0) as usize;
        if actual_generated < g {
            self.meter.remaining_tokens = self
                .meter
                .remaining_tokens
                .saturating_add(g - actual_generated);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling_params::SoArgs;

    #[test]
    fn routes_across_tiers_and_clamps_budget() {
        let mut router = BudgetMeterRouter::new(BudgetMeter {
            remaining_tokens: 300,
            tier1_cap: 32,
            tier2_cap: 128,
            tier3_cap: 1024,
            complex_prompt_threshold: 256,
            latency_budget_ms: 1000.0,
        });

        let mut p1 = SamplingParams::builder()
            .max_tokens(16)
            .so_args(Some(SoArgs {
                schema_type: "json".into(),
                schema: "{}".into(),
                ..Default::default()
            }))
            .build()
            .unwrap();
        let d1 = router.route_and_clamp(32, &mut p1).unwrap();
        assert_eq!(d1.tier, ExecutionTier::Tier1Deterministic);
        assert_eq!(d1.granted_max_tokens, 16);
        assert!(!d1.clamped_by_budget);

        let mut p2 = SamplingParams::builder().max_tokens(100).build().unwrap();
        let d2 = router.route_and_clamp(128, &mut p2).unwrap();
        assert_eq!(d2.tier, ExecutionTier::Tier2SpeculativeDraft);
        assert_eq!(d2.preferred_draft_steps, 4);

        let mut p3 = SamplingParams::builder().max_tokens(512).build().unwrap();
        let d3 = router.route_and_clamp(600, &mut p3).unwrap();
        // Remaining budget before p3 = 300 - 16 - 100 = 184 <= 1024 => clamped to 184.
        assert_eq!(d3.granted_max_tokens, 184);
        assert!(d3.clamped_by_budget);
        assert_eq!(router.meter.remaining_tokens, 0);

        let mut p4 = SamplingParams::builder().max_tokens(8).build().unwrap();
        assert!(router.route_and_clamp(10, &mut p4).is_err());
        assert_eq!(router.stats.rejected_count, 1);

        router.refund_unused(100, 20);
        assert_eq!(router.meter.remaining_tokens, 80);
    }
}
