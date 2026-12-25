//! PLE n-gram indexing + signed-sqrt gating (plan §2.2 item 3, `layers.1`).
//!
//! Matches HuggingFace `Qwen4MoeTextNGramEmbedding`:
//! `token_history = [previous_context (last-2 tokens, EOS-padded), input_ids]`.
//! `shift = 0` computes 2-gram heads; `shift = 1` computes 3-gram heads.
//! For `p in 0..ngram`, `shifted[0]` is current token `token_history[pos]`
//! (even if it equals `eos_id`), and for `p >= 1`, `shifted[p] = token_history[pos - p]`
//! if `pos - p >= segment_start` else `eos_id`, where `segment_start` resets
//! AFTER any prior EOS in `0..pos`.
//!
//! `mixed = XOR_p (shifted[p] * multipliers[p])` (`i64` wrapping mul), then
//! `idx[h] = mixed.rem_euclid(vocab_sizes[h]) + offsets[h]`.

/// N-gram row indices for one query position.
///
/// `pos`: index into `token_history`. `shift == 0` -> 2-gram, `shift == 1` -> 3-gram.
/// Returns one `i64` per head (`vocab_sizes.len() == offsets.len()`).
pub fn ngram_index(
    token_history: &[i64],
    shift: usize,
    pos: usize,
    multipliers: &[i64; 3],
    vocab_sizes: &[usize],
    offsets: &[i64],
    eos_id: i64,
) -> Vec<i64> {
    assert!(
        shift < multipliers.len().saturating_sub(1),
        "shift in 0..ngram_size-1"
    );
    assert_eq!(vocab_sizes.len(), offsets.len());
    assert!(!vocab_sizes.is_empty());
    assert!(pos < token_history.len());
    let ngram = 2 + shift;
    let mut shifted = [eos_id; 3];
    shifted[0] = token_history[pos];
    // Segment starts after the last EOS strictly before pos: tokens at or
    // before that EOS must not leak into the n-gram as shifted context.
    let segment_start = token_history[..pos]
        .iter()
        .rposition(|&token| token == eos_id)
        .map_or(0, |index| index + 1);
    for (p, slot) in shifted.iter_mut().enumerate().skip(1).take(1 + shift) {
        if p <= pos && pos - p >= segment_start {
            if let Some(&token) = token_history.get(pos - p) {
                if token != eos_id {
                    *slot = token;
                }
            }
        }
    }
    let mut mixed = 0i64;
    for p in 0..ngram {
        mixed ^= shifted[p].wrapping_mul(multipliers[p]);
    }
    vocab_sizes
        .iter()
        .zip(offsets.iter())
        .map(|(v, o)| mixed.rem_euclid(*v as i64) + *o)
        .collect()
}

/// Signed-sqrt gate: `sign(g) * sqrt(max(|g|, 1e-6))`.
pub fn signed_sqrt_gate(g: f32) -> f32 {
    let mag = g.abs().max(1e-6).sqrt();
    if g < 0.0 {
        -mag
    } else {
        mag
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mult() -> [i64; 3] {
        [1000003, 9176, 31]
    }

    #[test]
    fn right_shift_initial_eos_matches_upstream_windows() {
        let hist = [265i64, 265, 3];
        let multipliers = [1000003, 9176, 31];
        let two = ngram_index(&hist, 0, 2, &multipliers, &[64], &[0], 265);
        let three = ngram_index(&hist, 1, 2, &multipliers, &[64], &[0], 265);
        let expected2 = (3i64.wrapping_mul(multipliers[0]) ^ 265i64.wrapping_mul(multipliers[1]))
            .rem_euclid(64);
        let expected3 = (3i64.wrapping_mul(multipliers[0])
            ^ 265i64.wrapping_mul(multipliers[1])
            ^ 265i64.wrapping_mul(multipliers[2]))
        .rem_euclid(64);
        assert_eq!(two[0], expected2);
        assert_eq!(three[0], expected3);

        // Verify 2-gram includes both `pos` and `pos - 1` when neither is EOS.
        let hist2 = [265i64, 7, 3];
        let two_non_eos = ngram_index(&hist2, 0, 2, &multipliers, &[64], &[0], 265);
        let expected2_non_eos =
            (3i64.wrapping_mul(multipliers[0]) ^ 7i64.wrapping_mul(multipliers[1])).rem_euclid(64);
        assert_eq!(two_non_eos[0], expected2_non_eos);
    }

    #[test]
    fn negative_xor_stays_non_negative() {
        // multipliers[1] = -1 drives mixed negative; rem_euclid keeps
        // idx in [offset, offset + vocab).
        let hist = vec![1i64, 2, 3, 4, 5];
        let idx = ngram_index(&hist, 1, 4, &[1, -1, 0], &[1000], &[10], 248044);
        assert_eq!(idx.len(), 1);
        assert!(idx[0] >= 10 && idx[0] < 1010, "idx = {}", idx[0]);
        // Manual check: shifted = [5, 4, 3]; mixed = 5 ^ -4 ^ 0 < 0.
        let mixed: i64 = 5i64 ^ (-4i64).wrapping_mul(1) ^ 0;
        assert!(mixed < 0);
        assert_eq!(idx[0], mixed.rem_euclid(1000) + 10);
    }

    #[test]
    fn eos_boundary_forces_eos_replacement() {
        let eos = 248044i64;
        // EOS at history[1]; pos=3 (3-gram: p=0->hist[3]=10, p=1->hist[2]=9, p=2->eos).
        let hist = vec![7i64, eos, 9, 10];
        let idx = ngram_index(&hist, 1, 3, &mult(), &[1000], &[0], eos);
        let mut mixed: i64 = 0;
        let shifted = [10, 9, eos];
        for p in 0..3 {
            mixed ^= shifted[p].wrapping_mul(mult()[p]);
        }
        assert_eq!(idx[0], mixed.rem_euclid(1000));
        // When hist[pos] itself is EOS, prior context is still active for that closing token.
        let hist_end = vec![7i64, 8, 9, eos];
        let idx_end = ngram_index(&hist_end, 1, 3, &mult(), &[1000], &[0], eos);
        let mut m_end: i64 = 0;
        for (p, v) in [eos, 9, 8].into_iter().enumerate() {
            m_end ^= v.wrapping_mul(mult()[p]);
        }
        assert_eq!(idx_end[0], m_end.rem_euclid(1000));
        // EOS immediately before pos: p=2 must be EOS, not the pre-EOS token
        // at pos-2 (49) that lies before the segment boundary.
        let hist_after = vec![49i64, eos, 123];
        let idx_after = ngram_index(&hist_after, 1, 2, &mult(), &[1000], &[0], eos);
        let mut m_after: i64 = 0;
        for (p, v) in [123i64, eos, eos].into_iter().enumerate() {
            m_after ^= v.wrapping_mul(mult()[p]);
        }
        assert_eq!(idx_after[0], m_after.rem_euclid(1000));
        // Underflow: pos=0 -> p=1/2 read negative indices -> eos;
        // p=0 reads hist[0] itself.
        let idx0 = ngram_index(&hist, 1, 0, &mult(), &[1000], &[0], eos);
        let mut m0: i64 = 0;
        let sh0 = [hist[0], eos, eos];
        for p in 0..3 {
            m0 ^= sh0[p].wrapping_mul(mult()[p]);
        }
        assert_eq!(idx0[0], m0.rem_euclid(1000));
    }

    #[test]
    fn signed_sqrt_preserves_sign_and_floors() {
        assert!((signed_sqrt_gate(4.0) - 2.0).abs() < 1e-6);
        assert!((signed_sqrt_gate(-9.0) + 3.0).abs() < 1e-6);
        assert!((signed_sqrt_gate(0.0) - 1e-3).abs() < 1e-6);
        assert!(signed_sqrt_gate(-0.0) >= 0.0);
        assert!(signed_sqrt_gate(-1e-9) < 0.0);
    }
}
