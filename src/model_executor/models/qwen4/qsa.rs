//! QSA indexer + sparse group selection (plan §2.2 item 5).
//!
//! Complete causal groups (`compress_ratio = 4`) are scored with
//! `score[g] = sum_h ReLU(dot(q_idx[h], k_comp[g])) / sqrt(128)`.
//! Top-`budget/4 = 512` groups expand to 2048 tokens plus the `0..3`
//! unfinished tail. When `seq_len <= 2048` the caller short-circuits to dense
//! causal GQA; `topk_groups` still passes through all groups when
//! `G <= budget`.

const INDEX_HEADS: usize = 4;
const INDEX_DIM: usize = 128;

/// Indexer scores for `G` compressed groups.
///
/// `q_idx: [4, 128]`, `k_comp: [G, 128]` (both row-major) → `[G]`.
pub fn qsa_index_scores(q_idx: &[f32], k_comp: &[f32]) -> Vec<f32> {
    assert_eq!(q_idx.len(), INDEX_HEADS * INDEX_DIM);
    assert_eq!(k_comp.len() % INDEX_DIM, 0);
    let groups = k_comp.len() / INDEX_DIM;
    let scale = 1.0 / (INDEX_DIM as f32).sqrt();
    let mut scores = vec![0.0f32; groups];
    for g in 0..groups {
        let mut acc = 0.0f32;
        for h in 0..INDEX_HEADS {
            let mut dot = 0.0f32;
            for d in 0..INDEX_DIM {
                dot += q_idx[h * INDEX_DIM + d] * k_comp[g * INDEX_DIM + d];
            }
            if dot > 0.0 {
                acc += dot;
            }
        }
        scores[g] = acc * scale;
    }
    scores
}

/// Top-`budget_groups` group ids, highest score first.
///
/// Passthrough: when `scores.len() <= budget_groups` every group is kept in
/// order (dense short-context equivalence, `seq_len <= 2048`).
pub fn topk_groups(scores: &[f32], budget_groups: usize) -> Vec<usize> {
    if scores.len() <= budget_groups {
        return (0..scores.len()).collect();
    }
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    idx.truncate(budget_groups);
    idx
}

/// Gather rows `indices` from `[N, dim]` row-major `data` → `[K, dim]`.
pub fn sparse_gather(data: &[f32], indices: &[usize], dim: usize) -> Vec<f32> {
    assert!(dim > 0 && data.len() % dim == 0);
    let n = data.len() / dim;
    let mut out = Vec::with_capacity(indices.len() * dim);
    for &i in indices {
        assert!(i < n, "gather index out of bounds");
        out.extend_from_slice(&data[i * dim..(i + 1) * dim]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relu_zeroes_negative_dots() {
        // q = +1s, k = -1s → every dot = -128 → ReLU → 0.
        let q = vec![1.0f32; 4 * 128];
        let k = vec![-1.0f32; 2 * 128];
        let s = qsa_index_scores(&q, &k);
        assert_eq!(s.len(), 2);
        assert!(s.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn topk_returns_highest_first() {
        let scores = vec![0.1f32, 0.5, 0.3, 0.9];
        let top = topk_groups(&scores, 2);
        assert_eq!(top, vec![3, 1]);
    }

    #[test]
    fn short_context_passes_through_all_groups() {
        // Dense equivalence: G=2 <= budget=512 keeps [0, 1] in order.
        let scores = vec![0.2f32, 0.8];
        assert_eq!(topk_groups(&scores, 512), vec![0, 1]);
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(sparse_gather(&data, &[1, 0], 2), vec![3.0, 4.0, 1.0, 2.0]);
    }
}
