//! MTP varlen scheduling + runtime estimation. Port of `csrc/engine/mtp_varlen.hpp`.

use std::collections::{BTreeMap, HashMap, VecDeque};

use super::scheduler::DpReduceOp;
use super::sequence::Sequence;

/// Ordered `f64` for `BTreeMap`. `NaN` sorts greater than everything (std::total_order-ish).
#[derive(Clone, Copy, PartialEq)]
struct OrdF64(f64);
impl Eq for OrdF64 {}
impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Sorted multiset of `f64`.
#[derive(Default, Clone)]
struct Multiset {
    map: BTreeMap<OrdF64, usize>,
    len: usize,
}
impl Multiset {
    fn insert(&mut self, v: f64) {
        *self.map.entry(OrdF64(v)).or_insert(0) += 1;
        self.len += 1;
    }
    fn erase_one(&mut self, v: f64) {
        if let Some(c) = self.map.get_mut(&OrdF64(v)) {
            *c -= 1;
            if *c == 0 {
                self.map.remove(&OrdF64(v));
            }
            self.len -= 1;
        }
    }
    fn smallest(&self) -> f64 {
        self.map.iter().next().map(|(k, _)| k.0).unwrap_or(0.0)
    }
    fn largest(&self) -> f64 {
        self.map.iter().next_back().map(|(k, _)| k.0).unwrap_or(0.0)
    }
    fn len(&self) -> usize {
        self.len
    }
    fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// `MedianTracker`. Two halves; `_lower` has >= size of `_upper` by 1.
#[derive(Default, Clone)]
struct MedianTracker {
    lower: Multiset,
    upper: Multiset,
}
impl MedianTracker {
    fn insert(&mut self, value: f64) {
        if self.lower.is_empty() || value <= self.lower.largest() {
            self.lower.insert(value);
        } else {
            self.upper.insert(value);
        }
        self.rebalance();
    }
    fn erase(&mut self, value: f64) {
        if self.lower.map.contains_key(&OrdF64(value)) {
            self.lower.erase_one(value);
        } else {
            self.upper.erase_one(value);
        }
        self.rebalance();
    }
    fn size(&self) -> usize {
        self.lower.len() + self.upper.len()
    }
    fn get(&self) -> f64 {
        assert!(!self.lower.is_empty());
        if self.lower.len() == self.upper.len() {
            (self.lower.largest() + self.upper.smallest()) * 0.5
        } else {
            self.lower.largest()
        }
    }
    fn rebalance(&mut self) {
        if self.lower.len() > self.upper.len() + 1 {
            let v = self.lower.largest();
            self.lower.erase_one(v);
            self.upper.insert(v);
        } else if self.lower.len() < self.upper.len() {
            let v = self.upper.smallest();
            self.upper.erase_one(v);
            self.lower.insert(v);
        }
    }
}

/// `SamplerRuntimeEstimator`. Sliding window of 9, min 5 samples, median.
pub struct SamplerRuntimeEstimator {
    samples: [f64; 9],
    size: usize,
    next: usize,
    median_ms: f64,
}
impl SamplerRuntimeEstimator {
    pub const WINDOW_SIZE: usize = 9;
    pub const MIN_SAMPLES: usize = 5;
    pub fn new() -> Self {
        SamplerRuntimeEstimator {
            samples: [0.0; 9],
            size: 0,
            next: 0,
            median_ms: 0.0,
        }
    }
    pub fn update(&mut self, value_ms: f64) {
        self.samples[self.next] = value_ms;
        self.next = (self.next + 1) % Self::WINDOW_SIZE;
        self.size = (self.size + 1).min(Self::WINDOW_SIZE);
        let mut sorted = self.samples;
        sorted[..self.size].sort_by(|a, b| a.total_cmp(b));
        let middle = self.size / 2;
        self.median_ms = if self.size % 2 == 0 {
            (sorted[middle - 1] + sorted[middle]) * 0.5
        } else {
            sorted[middle]
        };
    }
    pub fn get(&self) -> Option<f64> {
        if self.size >= Self::MIN_SAMPLES {
            Some(self.median_ms)
        } else {
            None
        }
    }
}
impl Default for SamplerRuntimeEstimator {
    fn default() -> Self {
        Self::new()
    }
}

/// `ForwardRuntimeEstimator`. Two-level median; window 5000, min 10 per graph.
pub struct ForwardRuntimeEstimator {
    window: VecDeque<(i32, f64)>,
    samples_by_graph: BTreeMap<i32, MedianTracker>,
    graph_medians: MedianTracker,
}
impl ForwardRuntimeEstimator {
    pub const WINDOW_SIZE: usize = 5000;
    pub const MIN_SAMPLES: usize = 10;
    pub fn new() -> Self {
        ForwardRuntimeEstimator {
            window: VecDeque::new(),
            samples_by_graph: BTreeMap::new(),
            graph_medians: MedianTracker::default(),
        }
    }
    pub fn update(&mut self, graph_size: i32, normalized_residual: f64) {
        if self.window.len() == Self::WINDOW_SIZE {
            if let Some((old_graph, old_value)) = self.window.pop_front() {
                self.update_graph(old_graph, old_value, false);
            }
        }
        self.window.push_back((graph_size, normalized_residual));
        self.update_graph(graph_size, normalized_residual, true);
    }
    fn update_graph(&mut self, graph_size: i32, value: f64, insert: bool) {
        let had = self
            .samples_by_graph
            .get(&graph_size)
            .map(|s| s.size())
            .unwrap_or(0)
            >= Self::MIN_SAMPLES;
        let was_median = if had {
            self.samples_by_graph.get(&graph_size).map(|s| s.get())
        } else {
            None
        };
        let tracker = self.samples_by_graph.entry(graph_size).or_default();
        if let Some(was_median) = was_median {
            self.graph_medians.erase(was_median);
        }
        if insert {
            tracker.insert(value);
        } else {
            tracker.erase(value);
        }
        let size = tracker.size();
        if size >= Self::MIN_SAMPLES {
            let m = tracker.get();
            self.graph_medians.insert(m);
        } else if size == 0 {
            self.samples_by_graph.remove(&graph_size);
        }
    }
    pub fn get(&self) -> f64 {
        if self.graph_medians.size() == 0 {
            0.0
        } else {
            self.graph_medians.get()
        }
    }
}
impl Default for ForwardRuntimeEstimator {
    fn default() -> Self {
        Self::new()
    }
}

/// Counterfactual advantage + smoothness regularization policy for `MTPVarlen`
/// (inspired by arXiv:2611.33764 IEWM+CAL): scores speculative draft depths as
/// marginal throughput advantage over the `k = 0` held-action baseline minus an
/// actuator-fluctuation penalty relative to the previous step's draft count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CounterfactualDraftPolicy {
    pub enabled: bool,
    /// Penalty weight `beta` applied to draft-depth jumps between consecutive steps.
    pub smoothness_weight: f64,
    /// Use sub-linear `ln(1 + |k - k_prev|)` when true, or linear `|k - k_prev|`.
    pub use_log_smoothness: bool,
    /// Minimum counterfactual throughput advantage required to switch away from baseline.
    pub min_advantage: f64,
    /// Previous step's chosen extra draft count (updated via `record_chosen_drafts`).
    pub prev_extra_drafts: Option<i32>,
}

impl Default for CounterfactualDraftPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            smoothness_weight: 0.05,
            use_log_smoothness: false,
            min_advantage: 0.0,
            prev_extra_drafts: None,
        }
    }
}

/// Origin of the currently active decode performance curve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CurveSource {
    /// Curve measured at runtime / loaded from the existing decode profile.
    #[default]
    Measured,
    /// Curve computed from a ServeCast prediction.
    Predicted,
}

/// `MTPVarlen`.
pub struct MTPVarlen {
    dp_sync_algorithm: String,
    decode_perf_curve: Vec<(i32, f32)>, // batch_size strictly increasing
    measured_decode_perf_curve: Vec<(i32, f32)>,
    curve_source: CurveSource,
    forward_time_slope: ForwardRuntimeEstimator,
    sampler_time_by_num_seqs: HashMap<i32, SamplerRuntimeEstimator>,
    sampler_time_fallback: SamplerRuntimeEstimator,
    counterfactual_policy: CounterfactualDraftPolicy,
}
impl MTPVarlen {
    pub fn new() -> Self {
        MTPVarlen {
            dp_sync_algorithm: "disable".to_string(),
            decode_perf_curve: Vec::new(),
            measured_decode_perf_curve: Vec::new(),
            curve_source: CurveSource::Measured,
            forward_time_slope: ForwardRuntimeEstimator::new(),
            sampler_time_by_num_seqs: HashMap::new(),
            sampler_time_fallback: SamplerRuntimeEstimator::new(),
            counterfactual_policy: CounterfactualDraftPolicy::default(),
        }
    }
    pub fn set_dp_sync_algorithm(&mut self, algorithm: String) {
        self.dp_sync_algorithm = algorithm;
    }
    pub fn dp_sync_algorithm(&self) -> &str {
        &self.dp_sync_algorithm
    }
    pub fn set_counterfactual_policy(&mut self, policy: CounterfactualDraftPolicy) {
        self.counterfactual_policy = policy;
    }
    pub fn counterfactual_policy(&self) -> CounterfactualDraftPolicy {
        self.counterfactual_policy
    }
    pub fn record_chosen_drafts(&mut self, extra_drafts: i32) {
        self.counterfactual_policy.prev_extra_drafts = Some(extra_drafts.max(0));
    }
    pub fn decode_perf_curve(&self) -> &[(i32, f32)] {
        &self.decode_perf_curve
    }
    pub fn curve_source(&self) -> CurveSource {
        self.curve_source
    }
    pub fn measured_decode_perf_curve(&self) -> &[(i32, f32)] {
        &self.measured_decode_perf_curve
    }
    pub fn set_decode_perf_curve(&mut self, mut curve: Vec<(i32, f32)>) {
        curve.retain(|&(bsz, ms)| bsz > 0 && ms.is_finite() && ms > 0.0);
        curve.sort_by_key(|p| p.0);
        self.measured_decode_perf_curve = curve.clone();
        self.decode_perf_curve = curve;
        self.curve_source = CurveSource::Measured;
    }
    /// Validate every activation requirement before touching the live curve.
    pub fn validate_predicted_curve(curve: &[(i32, f32)], fit_mape: f64) -> bool {
        fit_mape.is_finite()
            && fit_mape >= 0.0
            && fit_mape < 0.15
            && !curve.is_empty()
            && curve
                .iter()
                .all(|(size, ms)| *size > 0 && ms.is_finite() && *ms > 0.0)
            && curve.windows(2).all(|w| w[0].0 < w[1].0)
    }

    /// Activate a predicted curve only when a held-out fit meets the caller's
    /// quality threshold. The previously measured curve remains available as
    /// the automatic fallback.
    pub fn set_predicted_curve(&mut self, mut curve: Vec<(i32, f32)>, fit_mape: f64) -> bool {
        curve.sort_by_key(|p| p.0);
        if !Self::validate_predicted_curve(&curve, fit_mape) {
            return false;
        }
        self.decode_perf_curve = curve;
        self.curve_source = CurveSource::Predicted;
        true
    }
    /// Revert to the last measured curve if the ServeCast prediction drifts.
    pub fn revert_to_measured(&mut self) {
        self.decode_perf_curve
            .clone_from(&self.measured_decode_perf_curve);
        self.curve_source = CurveSource::Measured;
    }

    /// `update_runtime`.
    pub fn update_runtime(
        &mut self,
        num_seqs: i32,
        graph_size: i32,
        forward_ms: f64,
        sampler_ms: f64,
    ) {
        if self.decode_perf_curve.is_empty() {
            return;
        }
        // lower_bound on graph_size
        let idx = self.decode_perf_curve.partition_point(|p| p.0 < graph_size);
        let baseline_ms = self.decode_perf_curve.get(idx).map(|p| p.1).unwrap_or(0.0) as f64;
        let gs = graph_size.max(1) as f64;
        self.forward_time_slope
            .update(graph_size, (forward_ms - baseline_ms) / gs);
        self.sampler_time_by_num_seqs
            .entry(num_seqs)
            .or_default()
            .update(sampler_ms);
        self.sampler_time_fallback.update(sampler_ms);
    }

    /// Single-rank convenience wrapper for `schedule_with_dp`.
    pub fn schedule(&self, scheduled: &[Sequence], seqlens_q: &mut Vec<i32>) {
        self.schedule_with_dp(
            scheduled,
            true,
            seqlens_q,
            |_values, _op| {},
            |values| values,
        );
    }

    /// `schedule_with_dp(scheduled, prev_step_is_decode, seqlens_q, allreduce, allgather)`.
    pub fn schedule_with_dp<R, G>(
        &self,
        scheduled: &[Sequence],
        prev_step_is_decode: bool,
        seqlens_q: &mut Vec<i32>,
        mut allreduce: R,
        mut allgather: G,
    ) where
        R: FnMut(&mut Vec<f64>, DpReduceOp),
        G: FnMut(Vec<i32>) -> Vec<i32>,
    {
        seqlens_q.clear();
        seqlens_q.reserve(scheduled.len());
        if self.decode_perf_curve.is_empty() {
            for seq in scheduled {
                seqlens_q.push(1 + seq.mtp.draft_tokens.len() as i32);
            }
            return;
        }

        let num_bsz_selections = self.decode_perf_curve.len();
        let num_seqs = scheduled.len();

        // (accept_rate, seq_idx)
        let mut acc_queue_for_bsz: Vec<(f32, usize)> = Vec::new();
        let mut acc_queue_for_seqs_q: Vec<(f32, usize)> = Vec::new();

        let push_rates = |queue: &mut Vec<(f32, usize)>,
                          rates: &[f32],
                          nd: usize,
                          seq_idx: usize,
                          has_draft: bool| {
            if rates.is_empty() {
                for _ in 0..nd {
                    queue.push((if has_draft { 1.0 } else { 0.0 }, seq_idx));
                }
                return;
            }
            assert_eq!(rates.len(), nd);
            for j in 0..nd {
                queue.push((rates[j], seq_idx));
            }
        };

        for (i, seq) in scheduled.iter().enumerate() {
            let mtp = &seq.mtp;
            let nd = mtp.draft_tokens.len();
            assert!(
                mtp.process_cnt <= mtp.schedule_cnt && mtp.schedule_cnt <= mtp.process_cnt + 1,
                "schedule_cnt: {}, process_cnt: {}, should not happen.",
                mtp.schedule_cnt,
                mtp.process_cnt
            );
            let post_process_paired = mtp.process_cnt == mtp.schedule_cnt;
            // If prev_step_is_decode is true, in-flight sequences have real drafts;
            // if prev_step_is_decode is false (prefill), in-flight sequences only have pad tokens.
            let has_draft =
                mtp.has_draft_info || (mtp.schedule_cnt == mtp.process_cnt + 1 && prev_step_is_decode);
            push_rates(
                &mut acc_queue_for_bsz,
                if post_process_paired {
                    &mtp.prev_accept_rates
                } else {
                    &mtp.accept_rates
                },
                nd,
                i,
                has_draft,
            );
            push_rates(
                &mut acc_queue_for_seqs_q,
                &mtp.accept_rates,
                nd,
                i,
                has_draft,
            );
        }

        let by_rate_desc = |a: &(f32, usize), b: &(f32, usize)| {
            if a.0 != b.0 {
                b.0.total_cmp(&a.0)
            } else {
                a.1.cmp(&b.1)
            }
        };
        acc_queue_for_bsz.sort_by(by_rate_desc);
        acc_queue_for_seqs_q.sort_by(by_rate_desc);

        // Empty ranks use a placeholder request of size 1.
        let estimate = self
            .sampler_time_by_num_seqs
            .get(&(num_seqs as i32).max(1))
            .and_then(|s| s.get())
            .or_else(|| self.sampler_time_fallback.get());
        let sampler_ms = estimate.unwrap_or(0.0);
        let slope_ms = self.forward_time_slope.get().max(0.0);

        let cf = self.counterfactual_policy;
        let max_curve_bsz = self.decode_perf_curve.last().map(|p| p.0).unwrap_or(0);
        let best_bsz = if (num_seqs as i32) > max_curve_bsz {
            num_seqs as i32
        } else if cf.enabled && self.dp_sync_algorithm == "disable" {
            let mut best_throughput = f64::NEG_INFINITY;
            let mut best_bsz = 0i32;
            let mut cur_expected = num_seqs as f32;
            let mut cur_bsz = num_seqs as i32;
            let mut cur_bsz_idx = 0usize;
            let mut base_throughput: Option<f64> = None;

            let update_best = |cur_expected: f32,
                               cur_bsz: i32,
                               cur_bsz_idx: &mut usize,
                               base_throughput: &mut Option<f64>,
                               best_throughput: &mut f64,
                               best_bsz: &mut i32| {
                while *cur_bsz_idx < num_bsz_selections
                    && cur_bsz > self.decode_perf_curve[*cur_bsz_idx].0
                {
                    *cur_bsz_idx += 1;
                }
                if *cur_bsz_idx == num_bsz_selections {
                    return;
                }
                let (graph_size, baseline_ms) = self.decode_perf_curve[*cur_bsz_idx];
                let time_ms = baseline_ms as f64 + slope_ms * graph_size as f64 + sampler_ms;
                let cur_throughput = cur_expected as f64 / time_ms;
                let base = *base_throughput.get_or_insert(cur_throughput);
                let extra = cur_bsz - num_seqs as i32;
                let advantage = cur_throughput - base;
                let smoothness = if let Some(prev) = cf.prev_extra_drafts {
                    let delta = (extra - prev).abs() as f64;
                    if cf.use_log_smoothness {
                        (1.0 + delta).ln()
                    } else {
                        delta
                    }
                } else {
                    0.0
                };
                let score = if extra > 0 && advantage <= cf.min_advantage {
                    f64::NEG_INFINITY
                } else {
                    advantage - cf.smoothness_weight * smoothness
                };
                if score > *best_throughput {
                    *best_throughput = score;
                    *best_bsz = cur_bsz;
                }
            };

            update_best(
                cur_expected,
                cur_bsz,
                &mut cur_bsz_idx,
                &mut base_throughput,
                &mut best_throughput,
                &mut best_bsz,
            );
            for acc in &acc_queue_for_bsz {
                cur_expected += acc.0;
                cur_bsz += 1;
                update_best(
                    cur_expected,
                    cur_bsz,
                    &mut cur_bsz_idx,
                    &mut base_throughput,
                    &mut best_throughput,
                    &mut best_bsz,
                );
            }
            best_bsz
        } else {
            let local_max_q = num_seqs as i32 + acc_queue_for_bsz.len() as i32;
            let mut expected = vec![0.0_f64; num_bsz_selections];
            let mut times = vec![f32::MAX as f64; num_bsz_selections];
            let mut cur_expected = num_seqs as f32;
            let mut local_q = num_seqs as i32;
            let mut graph_idx = 0usize;
            for (i, &(target_q, _)) in self.decode_perf_curve.iter().enumerate() {
                if target_q < num_seqs as i32 {
                    continue;
                }
                let capped_q = target_q.min(local_max_q);
                while local_q < capped_q {
                    cur_expected += acc_queue_for_bsz[(local_q - num_seqs as i32) as usize].0;
                    local_q += 1;
                }
                while graph_idx < num_bsz_selections
                    && local_q > self.decode_perf_curve[graph_idx].0
                {
                    graph_idx += 1;
                }
                if graph_idx == num_bsz_selections {
                    break;
                }
                let (graph_size, baseline_ms) = self.decode_perf_curve[graph_idx];
                expected[i] = cur_expected as f64;
                times[i] = baseline_ms as f64 + slope_ms * graph_size as f64 + sampler_ms;
            }

            let select_index = |benefits: &[f64], costs: &[f64]| -> usize {
                let mut best_throughput = 0.0_f64;
                let mut best = 0usize;
                for i in 0..benefits.len() {
                    if costs[i] <= 0.0 || !costs[i].is_finite() {
                        continue;
                    }
                    let throughput = benefits[i] / costs[i];
                    if throughput > best_throughput {
                        best_throughput = throughput;
                        best = i;
                    }
                }
                best
            };

            let local_best_q = self.decode_perf_curve[select_index(&expected, &times)].0;
            let target_q = if self.dp_sync_algorithm == "simple" {
                let gathered = allgather(vec![local_best_q, num_seqs as i32]);
                let mut choices = Vec::with_capacity(gathered.len() / 2);
                let mut max_num_seqs = 0i32;
                for chunk in gathered.chunks_exact(2) {
                    choices.push(chunk[0]);
                    max_num_seqs = max_num_seqs.max(chunk[1]);
                }
                choices.sort_unstable();
                let middle = choices[choices.len() / 2];
                let minimum_q = middle.max(max_num_seqs);
                let idx = self.decode_perf_curve.partition_point(|p| p.0 < minimum_q);
                self.decode_perf_curve
                    .get(idx)
                    .map(|p| p.0)
                    .unwrap_or_else(|| self.decode_perf_curve.last().unwrap().0)
            } else {
                let mut bounds = vec![
                    -(local_best_q as f64),
                    local_best_q as f64,
                    num_seqs as f64,
                ];
                if self.dp_sync_algorithm != "disable" {
                    allreduce(&mut bounds, DpReduceOp::Max);
                }
                let max_q = bounds[1] as i32;
                if self.dp_sync_algorithm == "complex" {
                    let min_q = ((-bounds[0]) as i32).max(bounds[2] as i32);
                    let first = self.decode_perf_curve.partition_point(|p| p.0 < min_q);
                    let last =
                        first + self.decode_perf_curve[first..].partition_point(|p| p.0 <= max_q);
                    if first < last {
                        let mut expected_slice = expected[first..last].to_vec();
                        let mut times_slice = times[first..last].to_vec();
                        allreduce(&mut expected_slice, DpReduceOp::Sum);
                        allreduce(&mut times_slice, DpReduceOp::Max);
                        self.decode_perf_curve[first + select_index(&expected_slice, &times_slice)].0
                    } else {
                        max_q
                    }
                } else {
                    max_q
                }
            };
            target_q.min(local_max_q)
        };

        let best_bsz = best_bsz.max(num_seqs as i32);
        assert!(best_bsz >= num_seqs as i32);

        seqlens_q.resize(num_seqs, 1);
        for i in 0..(best_bsz - num_seqs as i32).max(0) as usize {
            let seq_idx = acc_queue_for_seqs_q[i].1;
            seqlens_q[seq_idx] += 1;
        }
    }
}
impl Default for MTPVarlen {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod counterfactual_tests {
    use super::*;
    use crate::engine::sequence::{
        KvCacheState, MtpState, SequenceData, SequenceInput, SequenceRequest,
        SequenceScheduleState, SequenceStatus, StructuredOutputState,
    };
    use crate::sampling_params::SamplingParams;

    #[test]
    fn predicted_curve_quality_and_shape_are_validated_before_activation() {
        assert!(MTPVarlen::validate_predicted_curve(
            &[(1, 1.0), (2, 2.0)],
            0.149
        ));
        assert!(!MTPVarlen::validate_predicted_curve(&[(1, 1.0)], 0.15));
        assert!(!MTPVarlen::validate_predicted_curve(&[], 0.1));
        assert!(!MTPVarlen::validate_predicted_curve(
            &[(1, 1.0), (1, 2.0)],
            0.1
        ));
    }

    #[test]
    fn counterfactual_policy_suppresses_oscillatory_marginal_drafts() {
        let mut mtp = MTPVarlen::new();
        mtp.set_decode_perf_curve(vec![(1, 10.0), (2, 11.0), (3, 12.0)]);
        mtp.set_counterfactual_policy(CounterfactualDraftPolicy {
            enabled: true,
            smoothness_weight: 0.02,
            use_log_smoothness: false,
            min_advantage: 0.005,
            prev_extra_drafts: Some(0),
        });
        let mut seq = Sequence::new(
            SequenceRequest::default(),
            SequenceInput {
                tokens: SequenceData::new(vec![1, 2, 3]),
                ..Default::default()
            },
            SamplingParams::default(),
            KvCacheState {
                block_size: 4,
                state_id: -1,
                ..Default::default()
            },
            MtpState {
                draft_tokens: vec![10, 11],
                accept_rates: vec![0.20, 0.15],
                prev_accept_rates: vec![0.20, 0.15],
                has_draft_info: true,
                ..Default::default()
            },
            StructuredOutputState::default(),
            SequenceScheduleState {
                status: SequenceStatus::Running,
                schedulable: true,
                ..Default::default()
            },
        );
        seq.mtp.schedule_cnt = 0;
        let mut seqlens_q = Vec::new();
        mtp.schedule(&[seq], &mut seqlens_q);
        // Raw throughput at k=1 is 1.2/11 = 0.109 vs base 1/10 = 0.100, advantage=0.009,
        // minus 0.02*1 = -0.011 < 0 => counterfactual policy holds baseline k=0.
        assert_eq!(seqlens_q, vec![1]);
    }

    fn make_seq(draft_tokens: Vec<i32>, has_draft_info: bool, schedule_cnt: i64, process_cnt: i64) -> Sequence {
        Sequence::new(
            SequenceRequest::default(),
            SequenceInput {
                tokens: SequenceData::new(vec![1, 2, 3]),
                ..Default::default()
            },
            SamplingParams::default(),
            KvCacheState {
                block_size: 4,
                state_id: -1,
                ..Default::default()
            },
            MtpState {
                draft_tokens,
                has_draft_info,
                schedule_cnt,
                process_cnt,
                ..Default::default()
            },
            StructuredOutputState::default(),
            SequenceScheduleState {
                status: SequenceStatus::Running,
                schedulable: true,
                ..Default::default()
            },
        )
    }

    #[test]
    fn update_runtime_is_noop_when_perf_curve_empty() {
        let mut mtp = MTPVarlen::new();
        mtp.update_runtime(0, 8, 5.0, 1.0);
        assert!(mtp.sampler_time_by_num_seqs.is_empty());
        assert_eq!(mtp.sampler_time_fallback.get(), None);
    }

    #[test]
    fn has_draft_respects_prev_step_is_decode() {
        let mut mtp = MTPVarlen::new();
        // Curve where adding drafts is much faster per token if has_draft=1.0,
        // whereas has_draft=0.0 gives 0 benefit so best_bsz stays at num_seqs=1.
        mtp.set_decode_perf_curve(vec![(1, 10.0), (2, 11.0), (3, 12.0)]);
        let seq = make_seq(vec![10, 11], false, 1, 0);

        let mut seqlens_prefill = Vec::new();
        mtp.schedule_with_dp(
            std::slice::from_ref(&seq),
            false,
            &mut seqlens_prefill,
            |_, _| {},
            |v| v,
        );
        assert_eq!(
            seqlens_prefill,
            vec![1],
            "prev_step_is_decode=false means pad drafts (rate 0.0), so no extra drafts scheduled"
        );

        let mut seqlens_decode = Vec::new();
        mtp.schedule_with_dp(
            std::slice::from_ref(&seq),
            true,
            &mut seqlens_decode,
            |_, _| {},
            |v| v,
        );
        assert_eq!(
            seqlens_decode,
            vec![3],
            "prev_step_is_decode=true means real drafts (rate 1.0), so all drafts scheduled"
        );
    }

    #[test]
    fn dp_sync_simple_and_complex_and_empty_rank() {
        let mut mtp = MTPVarlen::new();
        mtp.set_decode_perf_curve(vec![(1, 10.0), (2, 12.0), (4, 15.0), (8, 20.0)]);
        let mut seq = make_seq(vec![10, 11, 12], true, 0, 0);
        seq.mtp.accept_rates = vec![0.9, 0.9, 0.9];
        seq.mtp.prev_accept_rates = vec![0.9, 0.9, 0.9];

        // "simple" uses upper median of choices, floored by max_num_seqs, rounded up to curve bucket.
        mtp.set_dp_sync_algorithm("simple".to_string());
        let mut seqlens_q = Vec::new();
        // Local best is 4 (expected=3.7/15=0.247 vs 1/10=0.1, 2/12=0.158).
        // Simulate 4 DP ranks with choices [1, 2, 4, 8] and max_num_seqs=3:
        // sorted choices = [1, 2, 4, 8], upper median choices[2] = 4, max(4, 3) = 4 -> bucket 4.
        mtp.schedule_with_dp(
            std::slice::from_ref(&seq),
            true,
            &mut seqlens_q,
            |_, _| {},
            |_| vec![1, 0, 2, 1, 4, 3, 8, 1],
        );
        assert_eq!(seqlens_q, vec![4]);

        // If max_num_seqs=5 > upper median=2, minimum_q=5 rounds up to curve bucket 8, capped at local_max_q=4.
        mtp.schedule_with_dp(
            std::slice::from_ref(&seq),
            true,
            &mut seqlens_q,
            |_, _| {},
            |_| vec![1, 1, 2, 5, 2, 1, 8, 1],
        );
        assert_eq!(seqlens_q, vec![4]);

        // "complex" reduces expected with Sum and times with Max over [min_q, max_q].
        mtp.set_dp_sync_algorithm("complex".to_string());
        let mut saw_ops = Vec::new();
        mtp.schedule_with_dp(
            std::slice::from_ref(&seq),
            true,
            &mut seqlens_q,
            |vals, op| {
                saw_ops.push((op, vals.len()));
                if op == DpReduceOp::Max && vals.len() == 3 {
                    // Simulate another rank having local_best_q = 2, num_seqs = 1
                    vals[0] = vals[0].max(-2.0); // -min_q = -2
                    vals[1] = vals[1].max(4.0); // max_q = 4
                    vals[2] = vals[2].max(1.0); // max_num_seqs = 1
                } else if op == DpReduceOp::Sum {
                    // Peer rank has 0 extra benefit at q=4, making q=2 better globally
                    if vals.len() == 2 {
                        vals[0] += 10.0;
                        vals[1] += 0.0;
                    }
                } else if op == DpReduceOp::Max {
                    for v in vals.iter_mut() {
                        *v = v.max(10.0);
                    }
                }
            },
            |v| v,
        );
        assert_eq!(seqlens_q, vec![2]);
        assert_eq!(
            saw_ops,
            vec![
                (DpReduceOp::Max, 3),
                (DpReduceOp::Sum, 2),
                (DpReduceOp::Max, 2),
            ]
        );

        // Empty rank (num_seqs = 0) works cleanly with max(1, num_seqs) sampler lookup.
        let mut empty_q = Vec::new();
        mtp.schedule_with_dp(&[], true, &mut empty_q, |_, _| {}, |v| v);
        assert!(empty_q.is_empty());
    }

    #[test]
    fn schedule_with_dp_handles_batch_above_curve_and_filters_zero_ms() {
        let mut mtp = MTPVarlen::new();
        mtp.set_dp_sync_algorithm("simple".to_string());
        mtp.set_decode_perf_curve(vec![(1, 0.0), (2, -1.0), (4, 12.0)]);
        assert_eq!(mtp.decode_perf_curve(), &[(4, 12.0)]);

        let seqs: Vec<_> = (0..6)
            .map(|_| {
                let mut s = make_seq(vec![10, 11, 12, 13], true, 0, 0);
                s.mtp.accept_rates = vec![0.8; 4];
                s
            })
            .collect();
        let mut seqlens_q = Vec::new();
        mtp.schedule_with_dp(&seqs, true, &mut seqlens_q, |_, _| {}, |v| v);
        assert_eq!(seqlens_q, vec![1; 6]);
    }
}
