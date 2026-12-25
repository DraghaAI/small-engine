//! QD5: Zero-sync 3-GDN-layer-lookahead async tiered QSA KV prefetch schedule.
//!
//! Qwen4 places QSA layers at indices `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}` with
//! 3 GDN layers between consecutive QSA layers. With `idx_k_cache` kept 100% GPU-resident
//! (~360 MiB for 1M tokens across all 10 target QSA layers), cold host-RAM KV pages for
//! QSA layer `L` can be prefetched on a dedicated H2D copy stream starting at GDN layer
//! `L - 3`, synchronized solely via CUDA events (`cudaEventRecord` / `cudaStreamWaitEvent`).

/// Default Qwen4-35B-A3B QSA layer indices.
pub const QWEN4_QSA_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];

/// Number of intervening GDN layers available to overlap H2D KV prefetch.
pub const GDN_LOOKAHEAD_LAYERS: usize = 3;

/// Opt-in flag: `DRAGHAENGINE_QSA_TIERED_LOOKAHEAD=1`.
#[inline]
pub fn tiered_lookahead_enabled() -> bool {
    std::env::var("DRAGHAENGINE_QSA_TIERED_LOOKAHEAD")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false)
}

/// Estimated GPU-resident INT8 `idx_k_cache` bytes for `max_ctx_tokens` across all target QSA layers.
/// Each group compresses 4 tokens into 144 B (128 B int8 + 4 B f32 scale + 12 B pad).
pub const fn idx_k_resident_bytes(max_ctx_tokens: usize, num_qsa_layers: usize) -> usize {
    let groups = max_ctx_tokens / 4;
    groups * 144 * num_qsa_layers
}

/// Prefetch schedule entry emitted when the forward pass enters `trigger_layer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TieredPrefetchPlan {
    /// Layer index where H2D prefetch should be enqueued on the copy stream.
    pub trigger_layer: usize,
    /// Target QSA layer whose cold KV pages are awaited via `cudaStreamWaitEvent`.
    pub target_qsa_layer: usize,
    /// Wait-event slot index in `[0, QWEN4_QSA_LAYERS.len())`.
    pub event_slot: usize,
}

/// Build the static 3-GDN-layer-lookahead prefetch schedule for `qsa_layers`.
pub fn build_lookahead_schedule(qsa_layers: &[usize]) -> Vec<TieredPrefetchPlan> {
    qsa_layers
        .iter()
        .enumerate()
        .map(|(slot, &qsa_l)| TieredPrefetchPlan {
            trigger_layer: qsa_l.saturating_sub(GDN_LOOKAHEAD_LAYERS),
            target_qsa_layer: qsa_l,
            event_slot: slot,
        })
        .collect()
}

/// Return the QSA layer (if any) whose H2D prefetch should start at `layer_idx`.
pub fn prefetch_for_trigger_layer(
    schedule: &[TieredPrefetchPlan],
    layer_idx: usize,
) -> Option<TieredPrefetchPlan> {
    schedule.iter().copied().find(|p| p.trigger_layer == layer_idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_schedule_gives_three_gdn_layers_of_overlap() {
        let sched = build_lookahead_schedule(&QWEN4_QSA_LAYERS);
        assert_eq!(sched.len(), 10);
        assert_eq!(sched[0], TieredPrefetchPlan { trigger_layer: 0, target_qsa_layer: 3, event_slot: 0 });
        assert_eq!(sched[1], TieredPrefetchPlan { trigger_layer: 4, target_qsa_layer: 7, event_slot: 1 });
        assert_eq!(sched[9], TieredPrefetchPlan { trigger_layer: 36, target_qsa_layer: 39, event_slot: 9 });
        for p in &sched {
            assert_eq!(p.target_qsa_layer - p.trigger_layer, 3);
            assert_eq!(prefetch_for_trigger_layer(&sched, p.trigger_layer), Some(*p));
        }
        assert_eq!(prefetch_for_trigger_layer(&sched, 1), None);
    }

    #[test]
    fn idx_k_1m_footprint_is_360mib() {
        let bytes = idx_k_resident_bytes(1_048_576, 10);
        assert_eq!(bytes, 377_487_360);
    }
}