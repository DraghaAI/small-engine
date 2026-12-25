//! Rank-layout helpers ported from `dragha_engine/model_executor/parallel_utils/parallel_state.py`.
//!
//! Only the `einops.rearrange` rank math used by the distributed runtime is
//! kept here; the CPU process-group simulation was removed.

/// A global process rank.
pub type Rank = usize;

/// `rearrange(ranks, "(replica dp cp) -> (replica cp) dp", dp, cp)`.
pub fn dp_ranks(n: usize, dp: usize, cp: usize) -> Vec<Vec<Rank>> {
    assert!(dp > 0 && cp > 0 && n % (dp * cp) == 0);
    let replica = n / (dp * cp);
    let mut out = Vec::with_capacity(replica * cp);
    for r in 0..replica {
        for c in 0..cp {
            let group = (0..dp).map(|d| r * dp * cp + d * cp + c).collect();
            out.push(group);
        }
    }
    out
}

/// `rearrange(ranks, "(dp cp) -> dp cp", cp)` (and the EP/ENP variants):
/// contiguous chunks of `chunk` ranks.
pub fn contiguous_ranks(n: usize, chunk: usize) -> Vec<Vec<Rank>> {
    assert!(chunk > 0 && n % chunk == 0);
    (0..n / chunk)
        .map(|i| (i * chunk..(i + 1) * chunk).collect())
        .collect()
}

pub fn cp_ranks(n: usize, cp: usize) -> Vec<Vec<Rank>> {
    contiguous_ranks(n, cp)
}

pub fn ep_ranks(n: usize, ep: usize) -> Vec<Vec<Rank>> {
    contiguous_ranks(n, ep)
}

pub fn enp_ranks(n: usize, enp: usize) -> Vec<Vec<Rank>> {
    contiguous_ranks(n, enp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dp_ranks_stride_by_cp() {
        // ranks=[0,1,2,3,4,5], dp=2, cp=3 -> replica=1, (replica cp) groups of dp
        assert_eq!(dp_ranks(6, 2, 3), vec![vec![0, 3], vec![1, 4], vec![2, 5]]);
    }

    #[test]
    fn dp_ranks_two_replicas() {
        // ranks 0..8, dp=2, cp=2 -> replica=2, 4 groups of 2
        assert_eq!(
            dp_ranks(8, 2, 2),
            vec![vec![0, 2], vec![1, 3], vec![4, 6], vec![5, 7]]
        );
    }

    #[test]
    fn cp_and_ep_ranks_are_contiguous() {
        assert_eq!(cp_ranks(6, 3), vec![vec![0, 1, 2], vec![3, 4, 5]]);
        assert_eq!(ep_ranks(4, 2), vec![vec![0, 1], vec![2, 3]]);
        assert_eq!(enp_ranks(4, 4), vec![vec![0, 1, 2, 3]]);
    }
}
