//! Ported from Python: dragha_engine/model_executor/eplb/policy.py
//!
//! MoE 负载均衡策略：根据 token 统计重算 physical expert 放置。
//! 术语：
//! - logical expert：模型定义的 expert，简写 log
//! - physical expert：GPU 上实际放置的 expert 副本，简写 phy，数量 = num_logical + num_redundant
//!
//! Original uses PyTorch tensors; here tensors are replaced with plain Rust
//! integer/float vectors. `tokens_per_expert` is `[num_steps][num_moe_layers][num_logical_experts]` f32.

use std::cmp::Ordering;

/// Tokens-per-expert tensor: `[num_steps][num_moe_layers][num_logical_experts]`.
pub type TokensPerExpert = Vec<Vec<Vec<f32>>>;
/// Per-layer physical->logical map: `[num_moe_layers][num_physical_experts]`.
pub type PhysicalToLogicalMap = Vec<Vec<i64>>;
/// Per-layer logical->physical map: `[num_moe_layers][num_logical_experts][num_redundant_experts + 1]`, invalid = -1.
pub type LogicalToPhysicalMap = Vec<Vec<Vec<i64>>>;
/// Per-layer per-logical replica counts: `[num_moe_layers][num_logical_experts]`.
pub type LogicalCount = Vec<Vec<i64>>;

/// Ordering matching PyTorch scalar comparison for sorting/reductions:
/// NaN compares greater than any number, NaN == NaN, and `-0.0 == +0.0`.
#[inline]
fn torch_cmp(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if a < b {
                Ordering::Less
            } else if a > b {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

/// `torch.maximum`: NaN propagates, left operand wins on ties (preserving `-0.0` vs `+0.0`).
#[inline]
fn torch_maximum(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// `tensor.argmin(dim=-1)`: first occurrence on tie; NaN treated as greatest.
#[inline]
fn argmin_first(v: &[f32]) -> usize {
    if v.is_empty() {
        return 0;
    }
    let has_nan = v.iter().any(|x| x.is_nan());
    let mut best = 0usize;
    let mut best_val = v[0];
    if !has_nan {
        for (i, &val) in v.iter().enumerate().skip(1) {
            if val < best_val {
                best = i;
                best_val = val;
            }
        }
    } else {
        for (i, &val) in v.iter().enumerate().skip(1) {
            if torch_cmp(val, best_val) == Ordering::Less {
                best = i;
                best_val = val;
            }
        }
    }
    best
}

/// Reusable flat scratch buffers for [`batch_greedy_indices_layer`].
#[derive(Default)]
struct BatchGreedyScratch {
    weights: Vec<f32>,
    w_phys: Vec<f32>,
    physical_order: Vec<i64>,
    expert_order: Vec<usize>,
    vectors: Vec<f32>,
    loads: Vec<f32>,
    peaks: Vec<f32>,
    occupancy: Vec<usize>,
}

impl BatchGreedyScratch {
    fn prepare(
        &mut self,
        num_steps: usize,
        num_logical: usize,
        num_physical: usize,
        num_ranks: usize,
    ) {
        self.weights.resize(num_logical, 0.0);
        self.w_phys.resize(num_physical, 0.0);
        self.physical_order.clear();
        self.physical_order.reserve(num_physical);
        self.expert_order.clear();
        self.expert_order.reserve(num_physical);
        self.vectors.resize(num_logical * num_steps, 0.0);
        self.loads.resize(num_ranks * num_steps, 0.0);
        self.peaks.resize(num_steps, 0.0);
        self.occupancy.resize(num_ranks, 0);
    }
}

/// Reusable flat scratch buffers across all layers in [`try_rebalance_experts_global`].
#[derive(Default)]
struct PolicyScratch {
    tokens_layer: Vec<f32>,
    score_cache: Vec<f32>,
    values_sum: Vec<f32>,
    inv_buf: Vec<i64>,
    ptl_buf: Vec<i64>,
    indices_row: Vec<i64>,
    greedy: BatchGreedyScratch,
}

/// Executes Phase B (`batch_greedy_indices`) for a single layer using flat `tokens_layer`
/// (`[num_steps * num_logical]`) and reusable `scratch`.
#[allow(clippy::too_many_arguments)]
fn batch_greedy_indices_layer(
    tokens_layer: &[f32],
    num_steps: usize,
    num_logical: usize,
    physical_map_layer: &[i64],
    logical_count_layer: &[i64],
    capacity: usize,
    scratch: &mut BatchGreedyScratch,
    out_indices: &mut [i64],
) {
    let num_physical = physical_map_layer.len();
    if num_physical == 0 {
        return;
    }
    let num_ranks = num_physical / capacity;
    scratch.prepare(num_steps, num_logical, num_physical, num_ranks);

    // weights[logical] = sum_{step} tokens[step, logical] / logical_count[logical]
    scratch.weights.fill(0.0);
    for step in 0..num_steps {
        let row = &tokens_layer[step * num_logical..(step + 1) * num_logical];
        for (dst, &val) in scratch.weights.iter_mut().zip(row.iter()) {
            *dst += val;
        }
    }
    for (w, &c) in scratch.weights.iter_mut().zip(logical_count_layer.iter()) {
        *w /= c as f32;
    }

    // physical_order = argsort_desc_stable(w_phys)
    for (dst, &logical) in scratch.w_phys.iter_mut().zip(physical_map_layer.iter()) {
        *dst = scratch.weights[logical as usize];
    }
    scratch.physical_order.extend(0..num_physical as i64);
    let w_phys = &scratch.w_phys;
    scratch
        .physical_order
        .sort_by(|&a, &b| torch_cmp(w_phys[b as usize], w_phys[a as usize]));

    for &p in &scratch.physical_order {
        scratch
            .expert_order
            .push(physical_map_layer[p as usize] as usize);
    }

    // vectors[logical * num_steps + step] = tokens_layer[step * num_logical + logical] / count
    let mut layer_all_finite = true;
    for (logical, &c) in logical_count_layer.iter().enumerate() {
        let count = c as f32;
        let vec_row = &mut scratch.vectors[logical * num_steps..(logical + 1) * num_steps];
        for (step, dst) in vec_row.iter_mut().enumerate() {
            let v = tokens_layer[step * num_logical + logical] / count;
            if !v.is_finite() {
                layer_all_finite = false;
            }
            *dst = v;
        }
    }

    scratch.loads.fill(0.0);
    scratch.peaks.fill(0.0);
    scratch.occupancy.fill(0);

    for job_index in 0..num_physical {
        let expert = scratch.expert_order[job_index];
        let vector = &scratch.vectors[expert * num_steps..(expert + 1) * num_steps];
        let peaks = &mut scratch.peaks;

        let mut best_rank = 0usize;
        let mut best_score = 0.0f32;
        let mut found = false;

        if layer_all_finite {
            for j in 0..num_ranks {
                if scratch.occupancy[j] == capacity {
                    continue;
                }
                let loads_j = &scratch.loads[j * num_steps..(j + 1) * num_steps];
                let mut acc = 0.0f32;
                for ((&l, &v), &p) in loads_j.iter().zip(vector.iter()).zip(peaks.iter()) {
                    let s = l + v;
                    acc += if s >= p { s } else { p };
                }
                if !found || acc < best_score {
                    best_rank = j;
                    best_score = acc;
                    found = true;
                }
            }
        } else {
            for j in 0..num_ranks {
                if scratch.occupancy[j] == capacity {
                    continue;
                }
                let loads_j = &scratch.loads[j * num_steps..(j + 1) * num_steps];
                let mut acc = 0.0f32;
                for ((&l, &v), &p) in loads_j.iter().zip(vector.iter()).zip(peaks.iter()) {
                    acc += torch_maximum(l + v, p);
                }
                if !found || torch_cmp(acc, best_score) == Ordering::Less {
                    best_rank = j;
                    best_score = acc;
                    found = true;
                }
            }
        }

        let occupied = scratch.occupancy[best_rank];
        out_indices[best_rank * capacity + occupied] = scratch.physical_order[job_index];
        scratch.occupancy[best_rank] = occupied + 1;

        let updated_base = &mut scratch.loads[best_rank * num_steps..(best_rank + 1) * num_steps];
        if layer_all_finite {
            for ((u, &v), p) in updated_base
                .iter_mut()
                .zip(vector.iter())
                .zip(peaks.iter_mut())
            {
                let updated = *u + v;
                *u = updated;
                if updated >= *p {
                    *p = updated;
                }
            }
        } else {
            for ((u, &v), p) in updated_base
                .iter_mut()
                .zip(vector.iter())
                .zip(peaks.iter_mut())
            {
                let updated = *u + v;
                *u = updated;
                *p = torch_maximum(*p, updated);
            }
        }
    }
}

/// Fallible port of `_batch_greedy_indices`.
///
/// Validates all shape, capacity, count, and index invariants, returning an `Err`
/// instead of panicking on invalid inputs.
///
/// Parameters:
/// - `tokens_per_expert`: `[num_steps][num_moe_layers][num_logical_experts]` f32
/// - `physical_to_logical_map`: `[num_moe_layers][num_physical_experts]`
/// - `logical_count`: `[num_moe_layers][num_logical_experts]`
/// - `capacity`: physical experts per rank (`> 0`)
pub fn try_batch_greedy_indices(
    tokens_per_expert: &[Vec<Vec<f32>>],
    physical_to_logical_map: &[Vec<i64>],
    logical_count: &[Vec<i64>],
    capacity: i64,
) -> Result<Vec<Vec<i64>>, String> {
    if capacity <= 0 {
        return Err(format!("capacity must be positive, got {capacity}"));
    }
    let cap = capacity as usize;
    let num_steps = tokens_per_expert.len();
    let num_layers = physical_to_logical_map.len();

    if logical_count.len() != num_layers {
        return Err(format!(
            "logical_count layer count {} != physical_to_logical_map layer count {}",
            logical_count.len(),
            num_layers
        ));
    }
    for (step, step_layers) in tokens_per_expert.iter().enumerate() {
        if step_layers.len() != num_layers {
            return Err(format!(
                "tokens_per_expert[{step}] layer count {} != {num_layers}",
                step_layers.len()
            ));
        }
    }
    if num_layers == 0 {
        return Ok(Vec::new());
    }

    let num_physical = physical_to_logical_map[0].len();
    if !num_physical.is_multiple_of(cap) {
        return Err(format!(
            "num_physical={num_physical} is not divisible by capacity={cap}"
        ));
    }
    let num_logical = logical_count[0].len();

    for layer in 0..num_layers {
        if physical_to_logical_map[layer].len() != num_physical {
            return Err(format!(
                "physical_to_logical_map[{layer}] len {} != {num_physical}",
                physical_to_logical_map[layer].len()
            ));
        }
        if logical_count[layer].len() != num_logical {
            return Err(format!(
                "logical_count[{layer}] len {} != {num_logical}",
                logical_count[layer].len()
            ));
        }
        for (step, step_layers) in tokens_per_expert.iter().enumerate() {
            if step_layers[layer].len() != num_logical {
                return Err(format!(
                    "tokens_per_expert[{step}][{layer}] len {} != {num_logical}",
                    step_layers[layer].len()
                ));
            }
        }
        for (p, &logical) in physical_to_logical_map[layer].iter().enumerate() {
            if logical < 0 || (logical as usize) >= num_logical {
                return Err(format!(
                    "physical_to_logical_map[{layer}][{p}]={logical} out of bounds [0, {num_logical})"
                ));
            }
        }
        for (e, &count) in logical_count[layer].iter().enumerate() {
            if count <= 0 {
                return Err(format!(
                    "logical_count[{layer}][{e}]={count} must be positive"
                ));
            }
        }
    }

    let mut indices = vec![vec![0i64; num_physical]; num_layers];
    let mut tokens_layer = vec![0.0f32; num_steps * num_logical];
    let mut scratch = BatchGreedyScratch::default();

    for layer in 0..num_layers {
        for (step, step_layers) in tokens_per_expert.iter().enumerate() {
            tokens_layer[step * num_logical..(step + 1) * num_logical]
                .copy_from_slice(&step_layers[layer]);
        }
        batch_greedy_indices_layer(
            &tokens_layer,
            num_steps,
            num_logical,
            &physical_to_logical_map[layer],
            &logical_count[layer],
            cap,
            &mut scratch,
            &mut indices[layer],
        );
    }

    Ok(indices)
}

/// Port of `_batch_greedy_indices`.
///
/// 确定 physical expert 如何复制后，根据历史 batch 的信息贪心排布到各 rank 上。
///
/// Parameters:
/// - `tokens_per_expert`: `[num_steps][num_moe_layers][num_logical_experts]` f32
/// - `physical_to_logical_map`: `[num_moe_layers][num_physical_experts]`
/// - `logical_count`: `[num_moe_layers][num_logical_experts]`
/// - `capacity`: 每个 rank 放置的 physical expert 数，即 num_local_physical_experts
///
/// Returns `indices`: `[num_moe_layers][num_physical_experts]`，每层为原 physical expert 编号的一个排列（0-based）；
/// 每连续 `capacity` 个元素表示一个 rank 放置的 physical experts。
///
/// Returns an empty vector on invalid or empty inputs without panicking; prefer
/// [`try_batch_greedy_indices`] when explicit validation errors are desired.
pub fn batch_greedy_indices(
    tokens_per_expert: &[Vec<Vec<f32>>],
    physical_to_logical_map: &[Vec<i64>],
    logical_count: &[Vec<i64>],
    capacity: i64,
) -> Vec<Vec<i64>> {
    try_batch_greedy_indices(
        tokens_per_expert,
        physical_to_logical_map,
        logical_count,
        capacity,
    )
    .unwrap_or_default()
}

/// Fallible port of `rebalance_experts_global`.
///
/// Validates shape and bound invariants, returning `Err` instead of panicking.
/// Gracefully returns empty maps when `tokens_per_expert` has 0 steps or 0 MoE layers.
///
/// Parameters:
/// - `tokens_per_expert`: `[num_steps][num_moe_layers][num_logical_experts]`
/// - `num_physical_experts`: `num_logical + num_redundant`
/// - `num_local_physical_experts`: physical experts placed on each rank (`> 0`)
pub fn try_rebalance_experts_global(
    tokens_per_expert: &[Vec<Vec<f32>>],
    num_physical_experts: i64,
    num_local_physical_experts: i64,
) -> Result<(PhysicalToLogicalMap, LogicalToPhysicalMap, LogicalCount), String> {
    if num_local_physical_experts <= 0 {
        return Err(format!(
            "num_local_physical_experts must be positive, got {num_local_physical_experts}"
        ));
    }
    let num_steps = tokens_per_expert.len();
    if num_steps == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let num_moe_layers = tokens_per_expert[0].len();
    for (step, step_layers) in tokens_per_expert.iter().enumerate() {
        if step_layers.len() != num_moe_layers {
            return Err(format!(
                "tokens_per_expert[{step}] layer count {} != {num_moe_layers}",
                step_layers.len()
            ));
        }
    }
    if num_moe_layers == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let num_logical_experts = tokens_per_expert[0][0].len();

    for (step, step_layers) in tokens_per_expert.iter().enumerate() {
        for (layer, row) in step_layers.iter().enumerate() {
            if row.len() != num_logical_experts {
                return Err(format!(
                    "tokens_per_expert[{step}][{layer}] len {} != {num_logical_experts}",
                    row.len()
                ));
            }
        }
    }

    if num_physical_experts < num_logical_experts as i64 {
        return Err(format!(
            "num_physical_experts ({num_physical_experts}) < num_logical_experts ({num_logical_experts})"
        ));
    }
    if num_logical_experts == 0 && num_physical_experts > 0 {
        return Err("cannot allocate physical experts when num_logical_experts == 0".to_string());
    }

    let num_redundant_experts = (num_physical_experts - num_logical_experts as i64) as usize;
    let num_physical = num_physical_experts as usize;
    let local_cap = num_local_physical_experts as usize;
    if num_local_physical_experts > 1 && !num_physical.is_multiple_of(local_cap) {
        return Err(format!(
            "num_physical_experts={num_physical_experts} is not divisible by num_local_physical_experts={num_local_physical_experts}"
        ));
    }

    let mut physical_to_logical_map: PhysicalToLogicalMap =
        vec![vec![0i64; num_physical]; num_moe_layers];
    let mut logical_to_physical_map: LogicalToPhysicalMap =
        vec![vec![vec![-1i64; num_redundant_experts + 1]; num_logical_experts]; num_moe_layers];
    let mut logical_count: LogicalCount = vec![vec![1i64; num_logical_experts]; num_moe_layers];

    if num_logical_experts == 0 {
        return Ok((
            physical_to_logical_map,
            logical_to_physical_map,
            logical_count,
        ));
    }

    let mut scratch = PolicyScratch::default();
    scratch
        .tokens_layer
        .resize(num_steps * num_logical_experts, 0.0);
    if num_redundant_experts > 0 {
        scratch
            .score_cache
            .resize(num_steps * num_logical_experts, 0.0);
        scratch.values_sum.resize(num_logical_experts, 0.0);
    }
    if num_local_physical_experts > 1 {
        scratch.inv_buf.resize(num_physical, 0);
        scratch.ptl_buf.resize(num_physical, 0);
        scratch.indices_row.resize(num_physical, 0);
    }

    for layer in 0..num_moe_layers {
        let ptl_layer = &mut physical_to_logical_map[layer];
        let ltp_layer = &mut logical_to_physical_map[layer];
        let count_layer = &mut logical_count[layer];

        for logical in 0..num_logical_experts {
            ptl_layer[logical] = logical as i64;
            ltp_layer[logical][0] = logical as i64;
        }

        // Flatten this layer's [num_steps][num_logical_experts] slice into L1-resident scratch.
        let mut layer_has_nan = false;
        for (step, step_layers) in tokens_per_expert.iter().enumerate() {
            let src = &step_layers[layer];
            let dst = &mut scratch.tokens_layer
                [step * num_logical_experts..(step + 1) * num_logical_experts];
            dst.copy_from_slice(src);
            for &v in src {
                if v.is_nan() {
                    layer_has_nan = true;
                }
            }
        }

        // Phase A: greedy redundant expert replication.
        if num_redundant_experts > 0 {
            for step in 0..num_steps {
                let base = step * num_logical_experts;
                for j in 0..num_logical_experts {
                    scratch.score_cache[base + j] =
                        scratch.tokens_layer[base + j] + (j as f32) * 1e-4f32;
                }
            }

            for i in 0..num_redundant_experts {
                scratch.values_sum.fill(0.0);

                for step in 0..num_steps {
                    let base = step * num_logical_experts;
                    let score_row = &scratch.score_cache[base..base + num_logical_experts];

                    let (argmax, orig_max, new_max) = if !layer_has_nan {
                        let mut argmax = 0usize;
                        let mut orig_max = score_row[0];
                        let mut second_idx = 0usize;
                        let mut second_max = 0.0f32;
                        let mut has_second = false;
                        for (j, &val) in score_row.iter().enumerate().skip(1) {
                            if val > orig_max {
                                second_max = orig_max;
                                second_idx = argmax;
                                has_second = true;
                                orig_max = val;
                                argmax = j;
                            } else if !has_second || val > second_max {
                                second_max = val;
                                second_idx = j;
                                has_second = true;
                            }
                        }
                        let score_added_at_best = scratch.tokens_layer[base + argmax]
                            / ((count_layer[argmax] + 1) as f32);
                        let new_max = if !has_second {
                            score_added_at_best
                        } else if second_idx < argmax {
                            if second_max >= score_added_at_best {
                                second_max
                            } else {
                                score_added_at_best
                            }
                        } else if score_added_at_best >= second_max {
                            score_added_at_best
                        } else {
                            second_max
                        };
                        (argmax, orig_max, new_max)
                    } else {
                        let mut argmax = 0usize;
                        let mut orig_max = score_row[0];
                        for (j, &val) in score_row.iter().enumerate().skip(1) {
                            if torch_cmp(val, orig_max) == Ordering::Greater {
                                orig_max = val;
                                argmax = j;
                            }
                        }
                        let score_added_at_best = scratch.tokens_layer[base + argmax]
                            / ((count_layer[argmax] + 1) as f32);
                        let mut m = if argmax > 0 {
                            let mut acc = score_row[0];
                            for &x in &score_row[1..argmax] {
                                acc = torch_maximum(acc, x);
                            }
                            torch_maximum(acc, score_added_at_best)
                        } else {
                            score_added_at_best
                        };
                        for &x in &score_row[argmax + 1..] {
                            m = torch_maximum(m, x);
                        }
                        (argmax, orig_max, m)
                    };

                    let (left, right) = scratch.values_sum.split_at_mut(argmax);
                    for v in left {
                        *v += orig_max;
                    }
                    right[0] += new_max;
                    for v in &mut right[1..] {
                        *v += orig_max;
                    }
                }

                let redundancy_index = argmin_first(&scratch.values_sum);
                let physical_index = (num_logical_experts + i) as i64;
                ptl_layer[physical_index as usize] = redundancy_index as i64;
                let redundancy_count = count_layer[redundancy_index] as usize;
                ltp_layer[redundancy_index][redundancy_count] = physical_index;
                count_layer[redundancy_index] += 1;

                if i + 1 < num_redundant_experts {
                    let count_f = count_layer[redundancy_index] as f32;
                    let diff = (redundancy_index as f32) * 1e-4f32;
                    for step in 0..num_steps {
                        let idx = step * num_logical_experts + redundancy_index;
                        scratch.score_cache[idx] = (scratch.tokens_layer[idx] + diff) / count_f;
                    }
                }
            }
        }

        // Phase B: greedy placement across ranks when local slots > 1.
        if num_local_physical_experts > 1 {
            batch_greedy_indices_layer(
                &scratch.tokens_layer,
                num_steps,
                num_logical_experts,
                ptl_layer,
                count_layer,
                local_cap,
                &mut scratch.greedy,
                &mut scratch.indices_row,
            );

            scratch.ptl_buf.copy_from_slice(ptl_layer);
            for (k, &old_slot) in scratch.indices_row.iter().enumerate() {
                let old = old_slot as usize;
                ptl_layer[k] = scratch.ptl_buf[old];
                scratch.inv_buf[old] = k as i64;
            }
            for slots in ltp_layer.iter_mut() {
                for slot in slots.iter_mut() {
                    let v = *slot;
                    if v != -1 {
                        *slot = scratch.inv_buf[v as usize];
                    }
                }
            }
        }
    }

    Ok((
        physical_to_logical_map,
        logical_to_physical_map,
        logical_count,
    ))
}

/// Port of `rebalance_experts_global`.
///
/// 全局负载均衡：给热点 logical expert 分配冗余副本，再把所有副本均衡到各 GPU。
///
/// Parameters:
/// - `tokens_per_expert`: `[num_steps][num_moe_layers][num_logical_experts]`
/// - `num_physical_experts`: num_logical + num_redundant
/// - `num_local_physical_experts`: 每个 rank 放置的 physical expert 数
///
/// Returns `(physical_to_logical_map, logical_to_physical_map, logical_count)`:
/// - `physical_to_logical_map`: `[num_moe_layers][num_physical_experts]`
/// - `logical_to_physical_map`: `[num_moe_layers][num_logical_experts][num_redundant_experts + 1]`，无效位 -1
/// - `logical_count`: `[num_moe_layers][num_logical_experts]`，各 logical expert 的副本数
///
/// Returns empty maps on invalid or empty inputs without panicking; prefer
/// [`try_rebalance_experts_global`] when explicit validation errors are desired.
pub fn rebalance_experts_global(
    tokens_per_expert: &[Vec<Vec<f32>>],
    num_physical_experts: i64,
    num_local_physical_experts: i64,
) -> (PhysicalToLogicalMap, LogicalToPhysicalMap, LogicalCount) {
    try_rebalance_experts_global(
        tokens_per_expert,
        num_physical_experts,
        num_local_physical_experts,
    )
    .unwrap_or_default()
}

/// Per-batch MoE routing skew & collapse diagnostics (`arXiv:2611.34112`).
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertSkewReport {
    /// Max-to-mean expert token ratio per MoE layer.
    pub layer_imbalance_ratios: Vec<f32>,
    /// Maximum imbalance ratio observed across all layers.
    pub max_imbalance_ratio: f32,
    /// Number of collapsed (dead/starved) logical experts across all layers.
    pub collapsed_expert_count: usize,
    /// Mean normalized Shannon routing entropy in `[0, 1]` (`1.0` = uniform).
    pub mean_normalized_entropy: f32,
    /// Whether rebalancing is recommended under the configured thresholds.
    pub needs_rebalance: bool,
}

/// Diagnose MoE load imbalance and expert collapse from `[steps][layers][experts]`
/// token counts. An expert is flagged collapsed when its cumulative fraction falls
/// below `collapse_floor / num_experts`, and `needs_rebalance` triggers if
/// `max_imbalance_ratio >= imbalance_threshold` or any expert collapses.
pub fn analyze_expert_skew(
    tokens_per_expert: &[Vec<Vec<f32>>],
    imbalance_threshold: f32,
    collapse_floor: f32,
) -> ExpertSkewReport {
    let num_steps = tokens_per_expert.len();
    if num_steps == 0 || tokens_per_expert[0].is_empty() {
        return ExpertSkewReport {
            layer_imbalance_ratios: Vec::new(),
            max_imbalance_ratio: 1.0,
            collapsed_expert_count: 0,
            mean_normalized_entropy: 1.0,
            needs_rebalance: false,
        };
    }
    let num_layers = tokens_per_expert[0].len();
    let num_experts = tokens_per_expert[0][0].len();
    if num_experts == 0 {
        return ExpertSkewReport {
            layer_imbalance_ratios: vec![1.0; num_layers],
            max_imbalance_ratio: 1.0,
            collapsed_expert_count: 0,
            mean_normalized_entropy: 1.0,
            needs_rebalance: false,
        };
    }

    let mut ratios = Vec::with_capacity(num_layers);
    let mut max_ratio = 1.0f32;
    let mut collapsed = 0usize;
    let mut entropy_sum = 0.0f32;
    let uniform_share = 1.0f32 / num_experts as f32;
    let min_share = collapse_floor.max(0.0) * uniform_share;
    let log_n = (num_experts as f32).ln().max(1e-6);

    let mut totals = vec![0.0f32; num_experts];
    for layer in 0..num_layers {
        totals.fill(0.0);
        for step_rows in tokens_per_expert {
            if let Some(row) = step_rows.get(layer) {
                for (dst, &val) in totals.iter_mut().zip(row.iter()) {
                    if val.is_finite() && val > 0.0 {
                        *dst += val;
                    }
                }
            }
        }
        let sum: f32 = totals.iter().sum();
        if sum <= 0.0 {
            ratios.push(1.0);
            entropy_sum += 1.0;
            continue;
        }
        let mean = sum / num_experts as f32;
        let max_load = totals.iter().copied().fold(0.0f32, f32::max);
        let ratio = max_load / mean.max(1e-9);
        if ratio > max_ratio {
            max_ratio = ratio;
        }
        ratios.push(ratio);

        let mut h = 0.0f32;
        for &t in &totals {
            let p = t / sum;
            if p < min_share {
                collapsed += 1;
            }
            if p > 0.0 {
                h -= p * p.ln();
            }
        }
        entropy_sum += if num_experts > 1 {
            (h / log_n).clamp(0.0, 1.0)
        } else {
            1.0
        };
    }

    let mean_entropy = entropy_sum / num_layers as f32;
    let needs_rebalance = max_ratio >= imbalance_threshold || collapsed > 0;
    ExpertSkewReport {
        layer_imbalance_ratios: ratios,
        max_imbalance_ratio: max_ratio,
        collapsed_expert_count: collapsed,
        mean_normalized_entropy: mean_entropy,
        needs_rebalance,
    }
}

/// Smooth-regularized EPLB rebalancing (`arXiv:2611.34112`): blends each expert's
/// instantaneous counts toward the layer mean with `smoothing_alpha in [0, 1]`
/// (`0.0` = raw EPLB, `1.0` = fully uniform) to prevent replica thrashing on
/// transient spikes.
pub fn try_rebalance_experts_regularized(
    tokens_per_expert: &[Vec<Vec<f32>>],
    num_physical_experts: i64,
    num_local_physical_experts: i64,
    smoothing_alpha: f32,
) -> Result<(PhysicalToLogicalMap, LogicalToPhysicalMap, LogicalCount), String> {
    let alpha = smoothing_alpha.clamp(0.0, 1.0);
    if alpha == 0.0 || tokens_per_expert.is_empty() {
        return try_rebalance_experts_global(
            tokens_per_expert,
            num_physical_experts,
            num_local_physical_experts,
        );
    }
    let smoothed: TokensPerExpert = tokens_per_expert
        .iter()
        .map(|step| {
            step.iter()
                .map(|layer| {
                    if layer.is_empty() {
                        return Vec::new();
                    }
                    let mean = layer.iter().sum::<f32>() / layer.len() as f32;
                    layer
                        .iter()
                        .map(|&x| (1.0 - alpha) * x + alpha * mean)
                        .collect()
                })
                .collect()
        })
        .collect();
    try_rebalance_experts_global(&smoothed, num_physical_experts, num_local_physical_experts)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Reference Oracle (pre-optimization algorithm) ----

    fn ref_torch_cmp(a: f32, b: f32) -> Ordering {
        match (a.is_nan(), b.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => {
                if a < b {
                    Ordering::Less
                } else if a > b {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            }
        }
    }

    fn ref_torch_maximum(a: f32, b: f32) -> f32 {
        if a.is_nan() || b.is_nan() {
            f32::NAN
        } else if a >= b {
            a
        } else {
            b
        }
    }

    fn ref_max_value(v: &[f32]) -> f32 {
        v.iter()
            .copied()
            .reduce(ref_torch_maximum)
            .unwrap_or(f32::NAN)
    }

    fn ref_argmax_first(v: &[f32]) -> usize {
        let mut best = 0usize;
        for i in 1..v.len() {
            if ref_torch_cmp(v[i], v[best]) == Ordering::Greater {
                best = i;
            }
        }
        best
    }

    fn ref_argmin_first(v: &[f32]) -> usize {
        let mut best = 0usize;
        for i in 1..v.len() {
            if ref_torch_cmp(v[i], v[best]) == Ordering::Less {
                best = i;
            }
        }
        best
    }

    fn ref_argsort_desc_stable(values: &[f32]) -> Vec<i64> {
        let mut idx: Vec<i64> = (0..values.len() as i64).collect();
        idx.sort_by(|&a, &b| ref_torch_cmp(values[b as usize], values[a as usize]));
        idx
    }

    fn ref_batch_greedy_indices(
        tokens_per_expert: &[Vec<Vec<f32>>],
        physical_to_logical_map: &[Vec<i64>],
        logical_count: &[Vec<i64>],
        capacity: i64,
    ) -> Vec<Vec<i64>> {
        let num_steps = tokens_per_expert.len();
        let num_layers = physical_to_logical_map.len();
        let capacity = capacity.max(0) as usize;

        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let num_logical = logical_count[layer].len();
            let mut row = vec![0f32; num_logical];
            for logical in 0..num_logical {
                let mut acc = 0f32;
                for step_layers in tokens_per_expert {
                    acc += step_layers[layer][logical];
                }
                row[logical] = acc / (logical_count[layer][logical] as f32);
            }
            weights.push(row);
        }

        let mut physical_order: Vec<Vec<i64>> = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let physical = &physical_to_logical_map[layer];
            let mut w_phys = vec![0f32; physical.len()];
            for (p, &logical) in physical.iter().enumerate() {
                w_phys[p] = weights[layer][logical as usize];
            }
            physical_order.push(ref_argsort_desc_stable(&w_phys));
        }

        let mut expert_order: Vec<Vec<i64>> = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let physical = &physical_to_logical_map[layer];
            expert_order.push(
                physical_order[layer]
                    .iter()
                    .map(|&p| physical[p as usize])
                    .collect(),
            );
        }

        let num_logical = if num_layers > 0 {
            logical_count[0].len()
        } else {
            0
        };
        let mut vectors = vec![vec![vec![0f32; num_steps]; num_logical]; num_layers];
        for layer in 0..num_layers {
            let n_logical = logical_count[layer].len();
            for logical in 0..n_logical {
                let count = logical_count[layer][logical] as f32;
                for step in 0..num_steps {
                    vectors[layer][logical][step] = tokens_per_expert[step][layer][logical] / count;
                }
            }
        }

        let num_physical = physical_order.first().map(|r| r.len()).unwrap_or(0);
        let num_ranks = num_physical / capacity;

        let mut loads = vec![vec![vec![0f32; num_steps]; num_ranks]; num_layers];
        let mut peaks = vec![vec![0f32; num_steps]; num_layers];
        let mut occupancy = vec![vec![0usize; num_ranks]; num_layers];
        let mut indices = vec![vec![0i64; num_physical]; num_layers];

        for job_index in 0..num_physical {
            for layer in 0..num_layers {
                let expert = expert_order[layer][job_index] as usize;
                let vector = &vectors[layer][expert];

                let mut scores = vec![f32::INFINITY; num_ranks];
                for j in 0..num_ranks {
                    if occupancy[layer][j] == capacity {
                        continue;
                    }
                    let mut acc = 0f32;
                    for step in 0..num_steps {
                        acc += ref_torch_maximum(
                            loads[layer][j][step] + vector[step],
                            peaks[layer][step],
                        );
                    }
                    scores[j] = acc;
                }

                let rank = ref_argmin_first(&scores);
                let occupied = occupancy[layer][rank];
                indices[layer][rank * capacity + occupied] = physical_order[layer][job_index];
                occupancy[layer][rank] = occupied + 1;

                let updated_base = &mut loads[layer][rank];
                for step in 0..num_steps {
                    let updated = updated_base[step] + vector[step];
                    updated_base[step] = updated;
                    peaks[layer][step] = ref_torch_maximum(peaks[layer][step], updated);
                }
            }
        }

        indices
    }

    fn ref_rebalance_experts_global(
        tokens_per_expert: &[Vec<Vec<f32>>],
        num_physical_experts: i64,
        num_local_physical_experts: i64,
    ) -> (PhysicalToLogicalMap, LogicalToPhysicalMap, LogicalCount) {
        let num_moe_layers = tokens_per_expert[0].len();
        let num_logical_experts = tokens_per_expert[0][0].len();
        let num_steps = tokens_per_expert.len();
        let num_redundant_experts = num_physical_experts - num_logical_experts as i64;
        let num_physical = num_physical_experts as usize;

        let mut physical_to_logical_map = vec![vec![0i64; num_physical]; num_moe_layers];
        let mut logical_to_physical_map =
            vec![
                vec![vec![-1i64; (num_redundant_experts + 1).max(0) as usize]; num_logical_experts];
                num_moe_layers
            ];
        let mut logical_count = vec![vec![1i64; num_logical_experts]; num_moe_layers];

        for layer in 0..num_moe_layers {
            for logical in 0..num_logical_experts {
                physical_to_logical_map[layer][logical] = logical as i64;
                logical_to_physical_map[layer][logical][0] = logical as i64;
            }
        }

        let mut tokens_per_expert_all_diff = tokens_per_expert.to_vec();
        for step_layers in &mut tokens_per_expert_all_diff {
            for layer_row in step_layers {
                for (logical, val) in layer_row.iter_mut().enumerate() {
                    *val += (logical as f32) * 1e-4f32;
                }
            }
        }

        for i in 0..num_redundant_experts.max(0) {
            let mut values_sum = vec![vec![0f32; num_logical_experts]; num_moe_layers];
            for layer in 0..num_moe_layers {
                for step in 0..num_steps {
                    let mut score = vec![0f32; num_logical_experts];
                    let mut score_added = vec![0f32; num_logical_experts];
                    for j in 0..num_logical_experts {
                        let count_int = logical_count[layer][j];
                        score[j] = tokens_per_expert_all_diff[step][layer][j] / (count_int as f32);
                        score_added[j] =
                            tokens_per_expert[step][layer][j] / ((count_int + 1) as f32);
                    }
                    let argmax = ref_argmax_first(&score);
                    let orig_max = score[argmax];
                    let mut values = vec![orig_max; num_logical_experts];
                    let mut score_scattered = score.clone();
                    score_scattered[argmax] = score_added[argmax];
                    values[argmax] = ref_max_value(&score_scattered);
                    for j in 0..num_logical_experts {
                        values_sum[layer][j] += values[j];
                    }
                }
            }
            let physical_index = num_logical_experts as i64 + i;
            for layer in 0..num_moe_layers {
                let redundancy_index = ref_argmin_first(&values_sum[layer]);
                physical_to_logical_map[layer][physical_index as usize] = redundancy_index as i64;
                let redundancy_count = logical_count[layer][redundancy_index] as usize;
                logical_to_physical_map[layer][redundancy_index][redundancy_count] = physical_index;
                logical_count[layer][redundancy_index] += 1;
            }
        }

        if num_local_physical_experts > 1 {
            let indices = ref_batch_greedy_indices(
                tokens_per_expert,
                &physical_to_logical_map,
                &logical_count,
                num_local_physical_experts,
            );
            let mut gathered = vec![vec![0i64; num_physical]; num_moe_layers];
            let mut inverse = vec![vec![0i64; num_physical]; num_moe_layers];
            for layer in 0..num_moe_layers {
                for k in 0..num_physical {
                    let old_slot = indices[layer][k] as usize;
                    gathered[layer][k] = physical_to_logical_map[layer][old_slot];
                    inverse[layer][old_slot] = k as i64;
                }
            }
            physical_to_logical_map = gathered;
            for (layer, layer_ltp) in logical_to_physical_map.iter_mut().enumerate() {
                for slots in layer_ltp.iter_mut() {
                    for slot in slots.iter_mut() {
                        let v = *slot;
                        *slot = if v == -1 {
                            -1
                        } else {
                            inverse[layer][v as usize]
                        };
                    }
                }
            }
        }

        (
            physical_to_logical_map,
            logical_to_physical_map,
            logical_count,
        )
    }

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    #[test]
    fn batch_greedy_indices_stable_ties() {
        let tokens: Vec<Vec<Vec<f32>>> = vec![vec![vec![1.0, 1.0, 1.0, 1.0]]];
        let map: Vec<Vec<i64>> = vec![vec![0, 1, 2, 3]];
        let counts: Vec<Vec<i64>> = vec![vec![1, 1, 1, 1]];
        let out = batch_greedy_indices(&tokens, &map, &counts, 2);
        assert_eq!(out, vec![vec![0, 2, 1, 3]]);
    }

    #[test]
    fn batch_greedy_indices_sorted_by_weight() {
        let tokens: Vec<Vec<Vec<f32>>> = vec![vec![vec![4.0, 1.0, 3.0, 2.0]]];
        let map: Vec<Vec<i64>> = vec![vec![0, 1, 2, 3]];
        let counts: Vec<Vec<i64>> = vec![vec![1, 1, 1, 1]];
        let out = batch_greedy_indices(&tokens, &map, &counts, 2);
        let mut perm = out[0].clone();
        perm.sort_unstable();
        assert_eq!(perm, vec![0, 1, 2, 3]);
    }

    #[test]
    fn rebalance_no_reorder_single_local() {
        let tokens: Vec<Vec<Vec<f32>>> = vec![vec![vec![3.0, 1.0]]];
        let (ptl, ltp, count) = rebalance_experts_global(&tokens, 3, 1);
        assert_eq!(ptl, vec![vec![0, 1, 0]]);
        assert_eq!(ltp, vec![vec![vec![0, 2], vec![1, -1]]]);
        assert_eq!(count, vec![vec![2, 1]]);
    }

    #[test]
    fn rebalance_with_reorder() {
        let tokens: Vec<Vec<Vec<f32>>> = vec![vec![vec![3.0, 1.0]]];
        let (ptl, ltp, count) = rebalance_experts_global(&tokens, 4, 2);
        assert_eq!(ptl, vec![vec![0, 0, 1, 0]]);
        assert_eq!(ltp, vec![vec![vec![0, 1, 3], vec![2, -1, -1]]]);
        assert_eq!(count, vec![vec![3, 1]]);
    }

    #[test]
    fn rebalance_counts_sum_to_num_physical() {
        let tokens: Vec<Vec<Vec<f32>>> = vec![
            vec![vec![10.0, 1.0, 2.0, 5.0], vec![3.0, 4.0, 0.5, 2.0]],
            vec![vec![9.0, 2.0, 1.0, 4.0], vec![2.0, 5.0, 1.0, 3.0]],
        ];
        let num_logical = 4i64;
        let num_physical = 6i64;
        let (ptl, ltp, count) = rebalance_experts_global(&tokens, num_physical, 1);
        for layer in 0..count.len() {
            let total: i64 = count[layer].iter().sum();
            assert_eq!(total, num_physical);
            for &v in &ptl[layer] {
                assert!(v >= 0 && v < num_logical);
            }
            let mut tally = vec![0i64; num_logical as usize];
            for &v in &ptl[layer] {
                tally[v as usize] += 1;
            }
            assert_eq!(tally, count[layer]);
            for logical in 0..num_logical as usize {
                let valid = ltp[layer][logical].iter().filter(|&&x| x != -1).count() as i64;
                assert_eq!(valid, count[layer][logical]);
            }
        }
    }

    #[test]
    fn oracle_equivalence_randomized_diverse_shapes() {
        let mut rng = SplitMix64(0x1234_5678_9abc_def0);
        let configs = [
            // (S, L, E, P, C)
            (1, 1, 1, 1, 1),
            (1, 1, 1, 4, 2),
            (3, 2, 5, 6, 2),
            (4, 3, 7, 10, 5),
            (8, 4, 16, 20, 4),
            (8, 4, 64, 72, 9),
            (5, 3, 12, 12, 3), // num_redundant = 0
            (2, 2, 8, 16, 16), // num_ranks = 1
        ];
        for &(s, l, e, p, c) in &configs {
            for trial in 0..5 {
                let tokens: Vec<Vec<Vec<f32>>> = (0..s)
                    .map(|_| {
                        (0..l)
                            .map(|_| {
                                (0..e)
                                    .map(|_| match trial {
                                        0 => (rng.next_u64() % 1000) as f32,
                                        1 => (rng.next_u64() % 3) as f32, // heavy ties
                                        2 => 0.0,                         // all zeros
                                        3 => ((rng.next_u64() % 200) as f32 - 100.0) * 0.1, // negatives
                                        _ => ((rng.next_u64() % 50) as f32) * 1.5,
                                    })
                                    .collect()
                            })
                            .collect()
                    })
                    .collect();

                let expected = ref_rebalance_experts_global(&tokens, p, c);
                let actual = rebalance_experts_global(&tokens, p, c);
                assert_eq!(
                    actual, expected,
                    "rebalance mismatch for config=({s},{l},{e},{p},{c}) trial={trial}"
                );

                // Also test standalone batch_greedy_indices with the generated maps.
                let expected_idx = ref_batch_greedy_indices(&tokens, &expected.0, &expected.2, c);
                let actual_idx = batch_greedy_indices(&tokens, &expected.0, &expected.2, c);
                assert_eq!(
                    actual_idx, expected_idx,
                    "batch_greedy mismatch for config=({s},{l},{e},{p},{c}) trial={trial}"
                );
            }
        }
    }

    #[test]
    fn oracle_equivalence_special_floats_and_signed_zero() {
        let tokens = vec![
            vec![vec![-0.0f32, 0.0, f32::INFINITY, 1.0, f32::NAN]],
            vec![vec![0.0f32, -0.0, 2.0, f32::NEG_INFINITY, 3.0]],
        ];
        let expected = ref_rebalance_experts_global(&tokens, 8, 2);
        let actual = rebalance_experts_global(&tokens, 8, 2);
        assert_eq!(actual, expected);

        let expected_idx = ref_batch_greedy_indices(&tokens, &expected.0, &expected.2, 2);
        let actual_idx = batch_greedy_indices(&tokens, &expected.0, &expected.2, 2);
        assert_eq!(actual_idx, expected_idx);

        // Pure signed-zero ties with no NaN/Inf.
        let neg_zero_tokens = vec![
            vec![vec![-0.0f32, 0.0, -0.0, 0.0]],
            vec![vec![0.0f32, -0.0, 0.0, -0.0]],
        ];
        assert_eq!(
            rebalance_experts_global(&neg_zero_tokens, 6, 2),
            ref_rebalance_experts_global(&neg_zero_tokens, 6, 2)
        );
    }

    #[test]
    fn degenerate_empty_and_zero_step_inputs_no_panic() {
        let empty_steps: Vec<Vec<Vec<f32>>> = vec![];
        assert_eq!(
            rebalance_experts_global(&empty_steps, 4, 2),
            (vec![], vec![], vec![])
        );
        assert_eq!(
            try_rebalance_experts_global(&empty_steps, 4, 2),
            Ok((vec![], vec![], vec![]))
        );

        let empty_layers: Vec<Vec<Vec<f32>>> = vec![vec![], vec![]];
        assert_eq!(
            rebalance_experts_global(&empty_layers, 4, 2),
            (vec![], vec![], vec![])
        );

        // num_steps = 0 in batch_greedy_indices with valid non-empty maps
        let map = vec![vec![0, 1, 2, 3]];
        let counts = vec![vec![1, 1, 1, 1]];
        assert_eq!(
            batch_greedy_indices(&empty_steps, &map, &counts, 2),
            ref_batch_greedy_indices(&empty_steps, &map, &counts, 2)
        );

        // num_layers = 0 in batch_greedy_indices
        assert_eq!(
            batch_greedy_indices(&empty_steps, &[], &[], 2),
            Vec::<Vec<i64>>::new()
        );
    }

    #[test]
    fn try_entrypoints_validate_errors() {
        let tokens = vec![vec![vec![1.0, 2.0]]];
        assert!(try_rebalance_experts_global(&tokens, 4, 0).is_err());
        assert!(try_rebalance_experts_global(&tokens, 1, 1).is_err()); // num_physical < num_logical
        assert!(try_rebalance_experts_global(&tokens, 3, 2).is_err()); // 3 % 2 != 0

        let jagged = vec![vec![vec![1.0, 2.0]], vec![vec![1.0]]];
        assert!(try_rebalance_experts_global(&jagged, 4, 2).is_err());

        let jagged_empty_step0 = vec![vec![], vec![vec![1.0]]];
        assert!(try_rebalance_experts_global(&jagged_empty_step0, 2, 1).is_err());
        assert_eq!(
            rebalance_experts_global(&jagged_empty_step0, 2, 1),
            (vec![], vec![], vec![])
        );

        let map = vec![vec![0, 1]];
        let counts = vec![vec![1, 1]];
        assert!(try_batch_greedy_indices(&tokens, &map, &counts, 0).is_err());
        assert!(try_batch_greedy_indices(&tokens, &map, &counts, 3).is_err());
        assert!(try_batch_greedy_indices(&tokens, &[vec![0, 5]], &counts, 1).is_err());
        assert!(try_batch_greedy_indices(&tokens, &map, &[vec![1, 0]], 1).is_err());
    }

    #[test]
    fn skew_report_detects_collapse_and_regularization_damps_spikes() {
        let skewed = vec![vec![vec![100.0, 0.0, 0.0, 0.0]]];
        let report = analyze_expert_skew(&skewed, 2.0, 0.1);
        assert!(report.needs_rebalance);
        assert_eq!(report.collapsed_expert_count, 3);
        assert!((report.max_imbalance_ratio - 4.0).abs() < 1e-4);
        assert!(report.mean_normalized_entropy < 0.05);

        let balanced = vec![vec![vec![25.0, 25.0, 25.0, 25.0]]];
        let ok_report = analyze_expert_skew(&balanced, 2.0, 0.1);
        assert!(!ok_report.needs_rebalance);
        assert_eq!(ok_report.collapsed_expert_count, 0);
        assert!((ok_report.mean_normalized_entropy - 1.0).abs() < 1e-4);

        let (ptl_reg, _, cnt_reg) = try_rebalance_experts_regularized(&skewed, 6, 1, 1.0).unwrap();
        assert_eq!(ptl_reg[0].len(), 6);
        assert_eq!(cnt_reg[0].iter().sum::<i64>(), 6);
    }
}
