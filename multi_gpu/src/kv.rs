//! KV / recurrent-state budgeting and layer-to-stage partitioning.
//!
//! Qwen4 is hybrid: 30 GDN layers keep a fixed-size FP32 recurrent state
//! (context-length independent) while 10 full-attention layers grow a KV
//! cache linearly with context. Both follow the pipeline slice a layer
//! lands in, so the functions here are shared by the planner (VRAM
//! accounting) and the executor (actual `StateBank` allocation).

use crate::model::{LayerKind, ModelSpec};

/// Layers `[start, end)` of pipeline stage `stage` in a `pp`-stage split.
pub fn stage_layers(num_layers: usize, pp: usize, stage: usize) -> (usize, usize) {
    let per = num_layers / pp.max(1);
    let start = stage * per;
    let end = if stage + 1 == pp {
        num_layers
    } else {
        start + per
    };
    (start, end)
}

/// Fixed-size per-sequence state bytes of one GDN (linear-attention) layer:
/// FP32 recurrent matrix + BF16 conv buffer. Mirrors the engine's
/// `hybrid_state_bytes_per_seq` GDN/conv terms.
pub fn gdn_state_bytes_per_seq(model: &ModelSpec) -> u64 {
    let recurrent = (model.linear_num_value_heads
        * model.linear_key_head_dim
        * model.linear_value_head_dim) as u64
        * 4;
    let conv = (model.gdn_qkv_width() * (model.linear_conv_kernel_dim - 1) * 2) as u64;
    recurrent + conv
}

/// Per-sequence state bytes of a layer slice `[start, end)` at `context_len`.
pub fn slice_state_bytes(model: &ModelSpec, start: usize, end: usize, context_len: usize) -> u64 {
    let mut total: u64 = 0;
    for layer in start..end {
        match model.layer_kinds.get(layer).copied() {
            Some(LayerKind::LinearAttention) => {
                total += gdn_state_bytes_per_seq(model);
            }
            Some(LayerKind::FullAttention) => {
                total += model.kv_bytes_per_token_per_layer() * context_len as u64;
                // Indexer compressed-K tail (3 of every 4 positions kept).
                total += ((model.indexer_compress_ratio - 1)
                    * model.indexer_head_dim
                    * (context_len / model.indexer_compress_ratio.max(1))
                    * 2) as u64;
            }
            None => {}
        }
    }
    if start <= model.ple_layer_id && model.ple_layer_id < end {
        // PLE conv state (BF16), lives with the PLE layer.
        total +=
            (model.hidden_size * model.hc_count * 3 * (model.ple_conv_kernel_size - 1) * 2) as u64;
    }
    total
}

/// Largest context length (per sequence) that fits `available_bytes` of
/// KV/state budget for `batch` sequences across the whole model.
/// Returns `None` when even the fixed GDN state does not fit.
pub fn max_context_for_budget(
    model: &ModelSpec,
    available_bytes: u64,
    batch: usize,
) -> Option<usize> {
    if batch == 0 {
        return None;
    }
    let fixed_per_seq = model.hybrid_state_bytes_per_seq()
        - model.num_full_attention_layers() as u64
            * (model.indexer_compress_ratio - 1) as u64
            * model.indexer_head_dim as u64
            * 2;
    let fixed_total = fixed_per_seq.checked_mul(batch as u64)?;
    if fixed_total > available_bytes {
        return None;
    }
    let per_token_total = model.kv_bytes_per_token_per_layer()
        * model.num_full_attention_layers() as u64
        * batch as u64;
    if per_token_total == 0 {
        return Some(usize::MAX / 2);
    }
    let remaining = available_bytes - fixed_total;
    Some((remaining / per_token_total) as usize)
}

/// Split `num_layers` into `pp` contiguous stages, balancing *full-attention*
/// (KV-heavy) layers evenly so no stage's KV budget dominates. Layers are
/// assigned greedily by cumulative state cost at `context_len`; the result
/// is still a set of contiguous slices (pipeline order preserved).
pub fn balanced_stage_bounds(
    model: &ModelSpec,
    pp: usize,
    context_len: usize,
) -> Vec<(usize, usize)> {
    if pp <= 1 {
        return vec![(0, model.num_hidden_layers)];
    }
    // Cost of each layer boundary prefix.
    let cost: Vec<u64> = (0..=model.num_hidden_layers)
        .map(|end| slice_state_bytes(model, 0, end, context_len))
        .collect();
    let total = *cost.last().unwrap_or(&0);
    let target = total / pp.max(1) as u64;
    let mut bounds = Vec::with_capacity(pp);
    let mut start = 0usize;
    for stage in 0..pp {
        if stage + 1 == pp {
            bounds.push((start, model.num_hidden_layers));
            break;
        }
        let goal = target * (stage as u64 + 1);
        let mut end = start + 1;
        while end < model.num_hidden_layers && cost[end] < goal {
            end += 1;
        }
        // Keep at least one layer for every remaining stage.
        let max_end = model.num_hidden_layers - (pp - stage - 1);
        end = end.min(max_end).max(start + 1);
        bounds.push((start, end));
        start = end;
    }
    bounds
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_layers_partition() {
        assert_eq!(stage_layers(40, 2, 0), (0, 20));
        assert_eq!(stage_layers(40, 2, 1), (20, 40));
        assert_eq!(stage_layers(40, 4, 3), (30, 40));
    }

    #[test]
    fn slice_state_sums_to_total() {
        let m = ModelSpec::qwen4_35b_a3b_fp8();
        let whole = slice_state_bytes(&m, 0, 40, 4096);
        let a = slice_state_bytes(&m, 0, 20, 4096);
        let b = slice_state_bytes(&m, 20, 40, 4096);
        assert_eq!(whole, a + b);
        assert!(whole > m.hybrid_state_bytes_per_seq());
    }

    #[test]
    fn balanced_bounds_cover_all_layers() {
        let m = ModelSpec::qwen4_35b_a3b_fp8();
        let bounds = balanced_stage_bounds(&m, 2, 8192);
        assert_eq!(bounds.len(), 2);
        assert_eq!(bounds[0].0, 0);
        assert_eq!(bounds[1].1, 40);
        assert_eq!(bounds[0].1, bounds[1].0);
    }

    #[test]
    fn max_context_roundtrip() {
        let m = ModelSpec::qwen4_35b_a3b_fp8();
        let avail = 512u64 << 20;
        let ctx = max_context_for_budget(&m, avail, 1).unwrap();
        assert!(ctx > 0);
        // The fixed state alone exceeds a tiny budget.
        assert!(max_context_for_budget(&m, 1024, 1).is_none());
    }
}
