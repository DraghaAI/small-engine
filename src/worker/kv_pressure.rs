//! Pressure-adaptive KV offload policy and inactive-session swap planner.
//!
//! This module is pure logic (no CUDA, no allocation beyond small plans) so it
//! can be unit tested deterministically and driven by the engine/worker:
//!
//! * `KvPressurePolicy` turns free-HBM ratio observations into a hysteretic
//!   `Normal -> Elevated -> Critical` level. `Normal` keeps the fast path
//!   (CUDA graphs + MTP-2, zero host traffic) completely untouched.
//! * `plan_kv_spill` selects cold, inactive, unpinned, non-opted-out KV blocks
//!   to move to the host RAM/disk tier until enough GPU blocks are free.
//!   Active requests, pinned/system-prefix blocks, and per-request opt-outs
//!   are never selected; recently-touched hot blocks are protected in
//!   `Elevated` and only eligible in `Critical`.
//!
//! The caller (engine) applies a plan by calling
//! `CacheEngine::apply_kv_spill` (which performs the D2H copy through
//! `demote_gpu_block_to_host`) and then releasing only the successfully
//! spilled GPU blocks back to the block manager. Restoration on resume uses
//! `CacheEngine::promote_host_block_to_gpu`.

/// Pressure level derived from free GPU KV block ratio.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvPressureLevel {
    /// Working set fits in HBM: no offload, fast path intact.
    #[default]
    Normal,
    /// Approaching the block budget: spill only cold inactive blocks.
    Elevated,
    /// Block budget nearly exhausted: spill cold and recent inactive blocks.
    Critical,
}

impl KvPressureLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Elevated => "elevated",
            Self::Critical => "critical",
        }
    }
}

/// Watermarks and hot-block protection thresholds.
#[derive(Clone, Debug, PartialEq)]
pub struct KvPressureConfig {
    /// Enter `Elevated` when free ratio drops below this fraction.
    pub elevated_enter_free_ratio: f64,
    /// Enter `Critical` when free ratio drops below this fraction.
    pub critical_enter_free_ratio: f64,
    /// Leave `Critical` back to `Elevated` at/above this free ratio.
    pub critical_exit_free_ratio: f64,
    /// Leave `Elevated` back to `Normal` at/above this free ratio.
    pub normal_exit_free_ratio: f64,
    /// In `Elevated`, protect candidates touched within this many steps.
    pub hot_protect_steps: u64,
}

impl Default for KvPressureConfig {
    fn default() -> Self {
        Self {
            elevated_enter_free_ratio: 0.25,
            critical_enter_free_ratio: 0.10,
            critical_exit_free_ratio: 0.20,
            normal_exit_free_ratio: 0.35,
            hot_protect_steps: 64,
        }
    }
}

impl KvPressureConfig {
    /// Build from optional env overrides; invalid values fall back to defaults.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("DRAGHAENGINE_KV_ELEVATED_FREE_RATIO") {
            if let Ok(parsed) = v.trim().parse::<f64>() {
                if parsed.is_finite() && parsed > 0.0 && parsed < 1.0 {
                    cfg.elevated_enter_free_ratio = parsed;
                }
            }
        }
        if let Ok(v) = std::env::var("DRAGHAENGINE_KV_CRITICAL_FREE_RATIO") {
            if let Ok(parsed) = v.trim().parse::<f64>() {
                if parsed.is_finite() && parsed > 0.0 && parsed < 1.0 {
                    cfg.critical_enter_free_ratio = parsed.min(cfg.elevated_enter_free_ratio);
                }
            }
        }
        if let Ok(v) = std::env::var("DRAGHAENGINE_KV_HOT_PROTECT_STEPS") {
            if let Ok(parsed) = v.trim().parse::<u64>() {
                cfg.hot_protect_steps = parsed;
            }
        }
        // Keep the hysteresis band coherent after overrides.
        cfg.critical_exit_free_ratio = cfg
            .critical_exit_free_ratio
            .max(cfg.critical_enter_free_ratio)
            .min(cfg.elevated_enter_free_ratio);
        cfg.normal_exit_free_ratio = cfg
            .normal_exit_free_ratio
            .max(cfg.elevated_enter_free_ratio);
        cfg
    }
}

/// Stateful hysteretic pressure tracker.
#[derive(Clone, Debug)]
pub struct KvPressurePolicy {
    config: KvPressureConfig,
    level: KvPressureLevel,
    last_free_ratio: f64,
    transitions: u64,
}

impl Default for KvPressurePolicy {
    fn default() -> Self {
        Self::new(KvPressureConfig::from_env())
    }
}

impl KvPressurePolicy {
    pub fn new(config: KvPressureConfig) -> Self {
        Self {
            config,
            level: KvPressureLevel::Normal,
            last_free_ratio: 1.0,
            transitions: 0,
        }
    }

    pub fn config(&self) -> &KvPressureConfig {
        &self.config
    }

    pub fn level(&self) -> KvPressureLevel {
        self.level
    }

    pub fn last_free_ratio(&self) -> f64 {
        self.last_free_ratio
    }

    pub fn transitions(&self) -> u64 {
        self.transitions
    }

    /// Observe free/total KV blocks and return the new pressure level.
    pub fn observe(&mut self, free_blocks: usize, total_blocks: usize) -> KvPressureLevel {
        if total_blocks == 0 {
            self.last_free_ratio = 0.0;
            // No blocks at all is maximally pressured for admission purposes.
            let next = KvPressureLevel::Critical;
            if next != self.level {
                self.level = next;
                self.transitions = self.transitions.saturating_add(1);
            }
            return self.level;
        }
        let ratio = (free_blocks.min(total_blocks) as f64) / (total_blocks as f64);
        self.last_free_ratio = ratio;
        let next = match self.level {
            KvPressureLevel::Normal => {
                if ratio < self.config.critical_enter_free_ratio {
                    KvPressureLevel::Critical
                } else if ratio < self.config.elevated_enter_free_ratio {
                    KvPressureLevel::Elevated
                } else {
                    KvPressureLevel::Normal
                }
            }
            KvPressureLevel::Elevated => {
                if ratio < self.config.critical_enter_free_ratio {
                    KvPressureLevel::Critical
                } else if ratio >= self.config.normal_exit_free_ratio {
                    KvPressureLevel::Normal
                } else {
                    KvPressureLevel::Elevated
                }
            }
            KvPressureLevel::Critical => {
                if ratio >= self.config.normal_exit_free_ratio {
                    KvPressureLevel::Normal
                } else if ratio >= self.config.critical_exit_free_ratio {
                    KvPressureLevel::Elevated
                } else {
                    KvPressureLevel::Critical
                }
            }
        };
        if next != self.level {
            self.level = next;
            self.transitions = self.transitions.saturating_add(1);
        }
        self.level
    }
}

/// One resident KV block that may be spilled if pressure requires it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvBlockCandidate {
    pub block_id: usize,
    pub content_hash: u64,
    pub bytes: usize,
    /// Prefix-chain depth (deeper blocks are evicted first, matching the host
    /// pool's LRU-K prefix-depth policy).
    pub prefix_depth: usize,
    /// Retention priority: higher values are evicted later.
    pub priority: u8,
    /// Last step index in which the owning request touched this block.
    pub last_touched_step: u64,
    /// Access count (used as a coldness signal).
    pub hit_count: u64,
    /// True while the owning sequence is running/being stepped this step.
    pub active: bool,
    /// True for pinned blocks (system prompt, current-step writes, shared COW).
    pub pinned: bool,
    /// True when the request opted out of KV offload (per-request flag).
    pub request_opt_out: bool,
}

/// A selected block to spill to host RAM/disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpillVictim {
    pub block_id: usize,
    pub content_hash: u64,
    pub bytes: usize,
    pub prefix_depth: usize,
    pub priority: u8,
}

/// Why candidates were not selected (telemetry / tests).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvSpillPlan {
    pub level: KvPressureLevel,
    pub current_free_blocks: usize,
    pub target_free_blocks: usize,
    pub victims: Vec<SpillVictim>,
    pub freed_blocks: usize,
    pub freed_bytes: usize,
    pub skipped_active: usize,
    pub skipped_pinned: usize,
    pub skipped_opt_out: usize,
    pub skipped_hot: usize,
}

/// Result of applying a spill plan through CacheEngine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvSpillOutcome {
    pub demoted_blocks: usize,
    pub demoted_bytes: usize,
    /// Blocks that could not be demoted (host/disk full, DMA error, ...).
    pub failed: Vec<(usize, u64, String)>,
}

fn candidate_sort_key(c: &KvBlockCandidate) -> (u8, usize, u64, u64, usize, u64) {
    // Lower retention priority first, then colder (older last touch, fewer
    // hits), then deeper prefix blocks, with a deterministic key fallback.
    (
        c.priority,
        0usize.wrapping_sub(c.prefix_depth),
        c.last_touched_step,
        c.hit_count,
        c.block_id,
        c.content_hash,
    )
}

/// Select inactive blocks to spill until `target_free_blocks` are reachable.
///
/// `Normal` pressure returns an empty plan (fast path untouched). The planner
/// never invents capacity: callers free only blocks reported in `victims`.
pub fn plan_kv_spill(
    level: KvPressureLevel,
    candidates: &[KvBlockCandidate],
    current_free_blocks: usize,
    target_free_blocks: usize,
    config: &KvPressureConfig,
    now_step: u64,
) -> KvSpillPlan {
    let mut plan = KvSpillPlan {
        level,
        current_free_blocks,
        target_free_blocks,
        ..Default::default()
    };
    if level == KvPressureLevel::Normal || target_free_blocks <= current_free_blocks {
        return plan;
    }
    let needed = target_free_blocks - current_free_blocks;
    let mut eligible: Vec<&KvBlockCandidate> = Vec::new();
    for c in candidates {
        if c.active {
            plan.skipped_active += 1;
            continue;
        }
        if c.pinned {
            plan.skipped_pinned += 1;
            continue;
        }
        if c.request_opt_out {
            plan.skipped_opt_out += 1;
            continue;
        }
        let age = now_step.saturating_sub(c.last_touched_step);
        if level == KvPressureLevel::Elevated && age < config.hot_protect_steps && c.hit_count > 0 {
            plan.skipped_hot += 1;
            continue;
        }
        eligible.push(c);
    }
    eligible.sort_by_key(|c| candidate_sort_key(c));
    for c in eligible {
        if plan.freed_blocks >= needed {
            break;
        }
        plan.victims.push(SpillVictim {
            block_id: c.block_id,
            content_hash: c.content_hash,
            bytes: c.bytes,
            prefix_depth: c.prefix_depth,
            priority: c.priority,
        });
        plan.freed_blocks += 1;
        plan.freed_bytes = plan.freed_bytes.saturating_add(c.bytes);
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> KvPressureConfig {
        KvPressureConfig::default()
    }

    fn cand(block_id: usize, hash: u64, depth: usize, prio: u8, last: u64) -> KvBlockCandidate {
        KvBlockCandidate {
            block_id,
            content_hash: hash,
            bytes: 1024,
            prefix_depth: depth,
            priority: prio,
            last_touched_step: last,
            hit_count: 1,
            active: false,
            pinned: false,
            request_opt_out: false,
        }
    }

    #[test]
    fn policy_hysteresis_avoids_flapping() {
        let mut p = KvPressurePolicy::new(cfg());
        // Starts normal; 40% free stays normal.
        assert_eq!(p.observe(40, 100), KvPressureLevel::Normal);
        // Drops under 25% -> Elevated.
        assert_eq!(p.observe(20, 100), KvPressureLevel::Elevated);
        // Recovers to 30%: still Elevated (below 35% exit).
        assert_eq!(p.observe(30, 100), KvPressureLevel::Elevated);
        // Drops under 10% -> Critical.
        assert_eq!(p.observe(5, 100), KvPressureLevel::Critical);
        // 22% free exits Critical to Elevated (>= 20%), still below 35%.
        assert_eq!(p.observe(22, 100), KvPressureLevel::Elevated);
        // 35% exits to Normal.
        assert_eq!(p.observe(35, 100), KvPressureLevel::Normal);
        assert_eq!(p.observe(50, 100), KvPressureLevel::Normal);
        assert_eq!(p.transitions(), 4);
    }

    #[test]
    fn policy_handles_zero_blocks_as_critical() {
        let mut p = KvPressurePolicy::new(cfg());
        assert_eq!(p.observe(0, 0), KvPressureLevel::Critical);
        assert_eq!(p.transitions(), 1);
    }

    #[test]
    fn normal_pressure_plans_no_offload() {
        let c = vec![cand(1, 0xA, 0, 0, 0)];
        let plan = plan_kv_spill(KvPressureLevel::Normal, &c, 10, 20, &cfg(), 100);
        assert!(plan.victims.is_empty());
        assert_eq!(plan.freed_blocks, 0);
    }

    #[test]
    fn elevated_spills_cold_inactive_and_protects_hot_pinned_active_optout() {
        let mut active = cand(1, 0x1, 0, 0, 0);
        active.active = true;
        let mut pinned = cand(2, 0x2, 0, 0, 0);
        pinned.pinned = true;
        let mut opt_out = cand(3, 0x3, 0, 0, 0);
        opt_out.request_opt_out = true;
        let hot = cand(4, 0x4, 0, 0, 99); // age 1 < 64 steps
        let cold = cand(5, 0x5, 2, 1, 0);
        let cold_low_prio = cand(6, 0x6, 1, 0, 0);
        let candidates = vec![active, pinned, opt_out, hot, cold, cold_low_prio];
        let plan = plan_kv_spill(KvPressureLevel::Elevated, &candidates, 2, 4, &cfg(), 100);
        assert_eq!(plan.skipped_active, 1);
        assert_eq!(plan.skipped_pinned, 1);
        assert_eq!(plan.skipped_opt_out, 1);
        assert_eq!(plan.skipped_hot, 1);
        // Need 2 blocks: lowest priority first (6), then 5.
        let ids: Vec<usize> = plan.victims.iter().map(|v| v.block_id).collect();
        assert_eq!(ids, vec![6, 5]);
        assert_eq!(plan.freed_blocks, 2);
        assert_eq!(plan.freed_bytes, 2048);
    }

    #[test]
    fn critical_may_spill_recent_inactive_but_never_active_or_opted_out() {
        let mut active = cand(1, 0x1, 0, 0, 0);
        active.active = true;
        let mut opt_out = cand(2, 0x2, 0, 0, 0);
        opt_out.request_opt_out = true;
        let recent = cand(3, 0x3, 0, 1, 99);
        let plan = plan_kv_spill(
            KvPressureLevel::Critical,
            &[active, opt_out, recent],
            0,
            1,
            &cfg(),
            100,
        );
        assert_eq!(plan.skipped_active, 1);
        assert_eq!(plan.skipped_opt_out, 1);
        assert_eq!(plan.skipped_hot, 0);
        assert_eq!(plan.victims.len(), 1);
        assert_eq!(plan.victims[0].block_id, 3);
    }

    #[test]
    fn victim_order_is_deterministic_by_priority_depth_touch_hits() {
        let a = cand(10, 0x10, 1, 1, 50);
        let b = cand(11, 0x11, 3, 1, 50); // deeper prefix -> evicted first
        let c = cand(12, 0x12, 3, 1, 10); // older touch -> first
        let d = cand(13, 0x13, 0, 2, 0); // higher priority -> later
        let plan = plan_kv_spill(
            KvPressureLevel::Critical,
            &[a, b, c, d],
            0,
            4,
            &cfg(),
            100,
        );
        let ids: Vec<usize> = plan.victims.iter().map(|v| v.block_id).collect();
        assert_eq!(ids, vec![12, 11, 10, 13]);
    }

    #[test]
    fn stops_once_target_free_blocks_reachable() {
        let candidates: Vec<_> = (0..10)
            .map(|i| cand(i, i as u64 + 1, 0, 0, 0))
            .collect();
        let plan = plan_kv_spill(
            KvPressureLevel::Elevated,
            &candidates,
            5,
            8,
            &cfg(),
            100,
        );
        assert_eq!(plan.freed_blocks, 3);
        assert_eq!(plan.victims.len(), 3);
    }

    #[test]
    fn no_candidates_or_already_enough_free_blocks_is_noop() {
        let plan = plan_kv_spill(KvPressureLevel::Critical, &[], 0, 4, &cfg(), 100);
        assert!(plan.victims.is_empty());
        let c = vec![cand(1, 1, 0, 0, 0)];
        let plan = plan_kv_spill(KvPressureLevel::Critical, &c, 10, 4, &cfg(), 100);
        assert!(plan.victims.is_empty());
    }

    #[test]
    fn per_request_opt_out_blocks_entire_session_candidates() {
        let candidates: Vec<_> = (0..8)
            .map(|i| {
                let mut c = cand(i, i as u64 + 1, 0, 0, 0);
                c.request_opt_out = true;
                c
            })
            .collect();
        let plan = plan_kv_spill(KvPressureLevel::Critical, &candidates, 0, 8, &cfg(), 100);
        assert!(plan.victims.is_empty());
        assert_eq!(plan.skipped_opt_out, 8);
    }
}
