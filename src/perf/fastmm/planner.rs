//! Dynamic-programming planner for mixed scheme/GEMM plans.
//!
//! Ported from: arXiv:2611.38484 §7, Eq. (6). This implementation refuses to
//! invent costs: without a matching calibration entry it returns a leaf-only
//! plan, leaving the caller's vendor GEMM path unchanged.

use super::error_model::ErrorModel;
use super::plan::{FastmmPlan, FastmmPlanLevel, LeafPlan, PlanCaps};
use super::scheme::{all_schemes, scheme, SchemeId};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Calibrated timings for one shape/dtype bucket and machine.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlanCalibration {
    /// Calibration id / fingerprint.
    pub id: u64,
    /// Whether these measurements are for a true FP32 vendor GEMM.
    pub fp32_leaf: bool,
    /// Streaming bandwidth in bytes/s used for pass-cost estimates.
    pub memory_bandwidth_bytes_s: f64,
    /// Vendor GEMM timings keyed by exact `(m,k,n,streams)`.
    pub leaf_seconds: HashMap<String, f64>,
    /// Fused pass timings keyed by `(scheme, shape, pass_threads)`.
    pub pass_seconds: HashMap<String, f64>,
    /// Product kernel timings keyed by `(scheme, subshape, streams)`.
    pub product_seconds: HashMap<String, f64>,
    /// Actual end-to-end CUDA event times for validated recursive prefixes at
    /// exact shapes, keyed by their full top-to-bottom scheme sequence.
    pub subtree_seconds: HashMap<String, f64>,
    /// Fully retained native temporary bytes for a measured recursive prefix.
    pub subtree_workspace_bytes: HashMap<String, usize>,
    /// Held-out measured errors keyed by `prefix_error_key(levels, m, k, n)`.
    #[serde(default)]
    pub prefix_errors: HashMap<String, super::error_model::MeasuredPrefixError>,
    /// Error model fit for this precision and scheme set.
    pub error_model: ErrorModel,
    /// Classical GEMM error coefficient in units of unit roundoff.
    pub classical_c: f64,
}

impl PlanCalibration {
    /// Exact leaf key.
    pub fn leaf_key(m: usize, k: usize, n: usize, streams: u8) -> String {
        format!("{m}:{k}:{n}:{streams}")
    }

    /// Scheme pass key.
    pub fn pass_key(id: SchemeId, m: usize, k: usize, n: usize, threads: u8) -> String {
        format!("{}:{m}:{k}:{n}:{threads}", id as u8)
    }

    /// Exact recursive-prefix key at its root shape.
    pub fn subtree_key(
        levels: &[crate::perf::fastmm::plan::FastmmPlanLevel],
        m: usize,
        k: usize,
        n: usize,
    ) -> String {
        let ids: Vec<String> = levels
            .iter()
            .map(|level| level.scheme.index().to_string())
            .collect();
        format!("{}:{m}:{k}:{n}", ids.join(","))
    }

    /// Exact recursive-prefix error lookup key at its root shape.
    pub fn prefix_error_key(schemes: &[SchemeId], m: usize, k: usize, n: usize) -> String {
        let ids: Vec<String> = schemes
            .iter()
            .map(|scheme| scheme.index().to_string())
            .collect();
        format!("{}:{m}:{k}:{n}", ids.join(","))
    }

    /// Per-product GEMM key.
    pub fn product_key(id: SchemeId, m: usize, k: usize, n: usize, streams: u8) -> String {
        format!("{}:{m}:{k}:{n}:{streams}", id as u8)
    }
}

/// Plan candidate selector with a bounded per-instance shape cache.
#[derive(Clone, Debug)]
pub struct FastmmPlanner {
    calibration: PlanCalibration,
    cache: HashMap<(usize, usize, usize, i64, usize, usize, bool), FastmmPlan>,
    max_cache_entries: usize,
}

impl FastmmPlanner {
    /// Build a planner with a matching machine/dtype calibration artifact.
    pub fn new(calibration: PlanCalibration) -> Self {
        Self {
            calibration,
            cache: HashMap::new(),
            max_cache_entries: 64,
        }
    }

    /// Borrow calibration metadata.
    pub fn calibration(&self) -> &PlanCalibration {
        &self.calibration
    }

    /// Compute or retrieve a plan. Missing calibration falls back to a leaf.
    pub fn plan(&mut self, m: usize, k: usize, n: usize, caps: PlanCaps) -> FastmmPlan {
        let budget_key = if caps.max_error_growth < 0.0 {
            -1
        } else if caps.max_error_growth.is_finite() {
            ((caps.max_error_growth * 1000.0).round() as i64).max(0)
        } else {
            i64::MAX
        };
        let key = (
            m,
            k,
            n,
            budget_key,
            caps.max_workspace_bytes,
            caps.max_depth,
            caps.require_fp32_leaf,
        );
        if let Some(cached) = self.cache.get(&key) {
            return cached.clone();
        }
        let plan = self.search(m, k, n, caps);
        if self.cache.len() >= self.max_cache_entries {
            self.cache.clear();
        }
        self.cache.insert(key, plan.clone());
        plan
    }

    fn search(&self, m: usize, k: usize, n: usize, caps: PlanCaps) -> FastmmPlan {
        let leaf = self.leaf(m, k, n);
        if caps.require_fp32_leaf && !self.calibration.fp32_leaf
            || caps.max_depth == 0
            || self.calibration.id == 0
        {
            return leaf;
        }
        let mut best = leaf;
        let mut prefix = Vec::new();
        self.search_root(m, k, n, (m, k, n), caps, &mut prefix, &mut best);
        best
    }

    fn search_root(
        &self,
        m: usize,
        k: usize,
        n: usize,
        root: (usize, usize, usize),
        caps: PlanCaps,
        prefix: &mut Vec<FastmmPlanLevel>,
        best: &mut FastmmPlan,
    ) {
        if prefix.len() >= caps.max_depth {
            return;
        }
        for &id in all_schemes() {
            let descriptor = scheme(id);
            let (g1, g2, g3) = descriptor.grid;
            if m % g1 != 0 || k % g2 != 0 || n % g3 != 0 {
                continue;
            }
            prefix.push(FastmmPlanLevel {
                scheme: id,
                pass_threads: 1,
            });
            if let Some(workspace) = retained_workspace_bytes(prefix, root) {
                if workspace <= caps.max_workspace_bytes {
                    let ids: Vec<_> = prefix.iter().map(|level| level.scheme).collect();
                    let error_growth = self.calibration.error_model.predicted_growth(
                        &ids,
                        root.1,
                        self.calibration.classical_c,
                    );
                    let prefix_allowed = self
                        .calibration
                        .prefix_errors
                        .get(&PlanCalibration::prefix_error_key(&ids, root.0, root.1, root.2))
                        .is_none_or(|measured_err| measured_err.budget_allowed(caps.max_error_growth));
                    if (caps.max_error_growth < 0.0 || error_growth <= caps.max_error_growth)
                        && error_growth.is_finite()
                        && prefix_allowed
                    {
                        let measured = self
                            .calibration
                            .subtree_seconds
                            .get(&PlanCalibration::subtree_key(prefix, root.0, root.1, root.2))
                            .copied()
                            .map(|time| (time, 6u8));
                        let one_level = if prefix.len() == 1 {
                            let subshape = (root.0 / g1, root.1 / g2, root.2 / g3);
                            let passes = self.calibration.pass_seconds.get(
                                &PlanCalibration::pass_key(id, root.0, root.1, root.2, 1),
                            );
                            passes.and_then(|pass_time| {
                                [1u8, 3, 4, 6]
                                    .into_iter()
                                    .filter_map(|candidate_streams| {
                                        self.calibration
                                            .product_seconds
                                            .get(&PlanCalibration::product_key(
                                                id,
                                                subshape.0,
                                                subshape.1,
                                                subshape.2,
                                                candidate_streams,
                                            ))
                                            .map(|products| {
                                                (
                                                    pass_time + descriptor.rank as f64 * products,
                                                    candidate_streams,
                                                )
                                            })
                                    })
                                    .filter(|(time, _)| time.is_finite() && *time > 0.0)
                                    .min_by(|a, b| a.0.total_cmp(&b.0))
                            })
                        } else {
                            None
                        };
                        if let Some((time, streams)) = measured.or(one_level) {
                            if time.is_finite() && time > 0.0 && time < best.time_s {
                                *best = FastmmPlan {
                                    levels: prefix.clone(),
                                    leaf: Some(LeafPlan::Vendor { streams }),
                                    time_s: time,
                                    error_growth,
                                    workspace_bytes: workspace,
                                    shape: root,
                                    padded_shape: None,
                                };
                            }
                        }
                    }
                }
            }
            self.search_root(m / g1, k / g2, n / g3, root, caps, prefix, best);
            prefix.pop();
        }
    }

    fn leaf(&self, m: usize, k: usize, n: usize) -> FastmmPlan {
        let mut best = f64::INFINITY;
        let mut streams = 1;
        for candidate in [1u8, 3, 4, 6] {
            if let Some(&seconds) = self
                .calibration
                .leaf_seconds
                .get(&PlanCalibration::leaf_key(m, k, n, candidate))
            {
                if seconds.is_finite() && seconds > 0.0 && seconds < best {
                    best = seconds;
                    streams = candidate;
                }
            }
        }
        FastmmPlan {
            levels: Vec::new(),
            leaf: Some(LeafPlan::Vendor { streams }),
            time_s: best,
            error_growth: 1.0,
            workspace_bytes: 0,
            shape: (m, k, n),
            padded_shape: None,
        }
    }
}

fn retained_workspace_bytes(
    levels: &[FastmmPlanLevel],
    root: (usize, usize, usize),
) -> Option<usize> {
    fn visit(
        levels: &[FastmmPlanLevel],
        depth: usize,
        shape: (usize, usize, usize),
        retained: &mut usize,
    ) -> Option<()> {
        if depth == levels.len() {
            return Some(());
        }
        let descriptor = scheme(levels[depth].scheme);
        let subshape = (
            shape.0.checked_div(descriptor.grid.0)?,
            shape.1.checked_div(descriptor.grid.1)?,
            shape.2.checked_div(descriptor.grid.2)?,
        );
        if shape.0 % descriptor.grid.0 != 0
            || shape.1 % descriptor.grid.1 != 0
            || shape.2 % descriptor.grid.2 != 0
        {
            return None;
        }
        let node = subshape
            .0
            .checked_mul(subshape.1)?
            .checked_add(subshape.1.checked_mul(subshape.2)?)?
            .checked_add(subshape.0.checked_mul(subshape.2)?)?
            .checked_mul(descriptor.rank)?;
        *retained = retained.checked_add(4 * node)?;
        for _ in 0..descriptor.rank {
            visit(levels, depth + 1, subshape, retained)?;
        }
        Some(())
    }
    let mut retained = root.0.checked_mul(root.2)?.checked_mul(4)?;
    visit(levels, 0, root, &mut retained)?;
    Some(retained)
}

