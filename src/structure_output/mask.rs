//! Ported from Python: `dragha_engine/structure_output/mask.py`.
//!
//! `allocate_vocab_mask` re-exports `matcher::allocate_vocab_mask` (the
//! original lazily imports it from `dragha_engine.structure_output.matcher`).
//!
//! [`XGrammarUtils::apply_vocab_mask_by_step_inplace`] ports
//! `XGrammarUtils.apply_vocab_mask_by_step_inplace`, which calls
//! `apply_token_bitmask_by_step_inplace`
//! (`dragha_engine/model_executor/layers/tilelang_ops/structure_output.py`). The
//! original targets CUDA tensors via a TileLang kernel; this is a **CPU**
//! port matching the kernel's reference implementation
//! `apply_token_bitmask_by_step_inplace_ref`, for f32 logits + int32 bitmask.
//!
//! # Recovered semantics (from `apply_token_bitmask_by_step_inplace_ref`)
//! * `logits`: row-major `[total_q, logits_vocab_size]` f32, modified in place.
//! * `vocab_mask` / `bitmask`: row-major `[num_requests, vocab_mask_stride]`
//!   int32. `vocab_mask_stride = ceil(vocab_size / 32)`. Word `word_id =
//!   col / 32`, bit `bit_id = col % 32` (LSB first). Bit set => token allowed;
//!   bit clear => token forbidden => logit set to `-inf`. Bit 31 (sign bit) is
//!   read via the raw word; arithmetic vs logical shift doesn't matter for
//!   `& 1`. Full mask `_FULL_MASK = -1` allows everything.
//! * `indices`: int32 `[num_selected_requests]`, CPU-int32 (original asserts
//!   `indices.dtype == torch.int32` and `indices.device == logits.device`; on
//!   CPU that's trivially satisfied). `request_idx` indexes `vocab_mask` rows
//!   (and `ftp`, and `ftp[request_idx + 1]`). Only selected requests are
//!   modified.
//! * `ftp`: optional int32 `[num_requests]`, first packed `logits` row of
//!   each request. When `None`, `logits_row = request_idx`. When `Some`,
//!   `logits_row = ftp[request_idx] + step`, and if `logits_row >= logits_end`
//!   the request is skipped, where `logits_end = ftp[request_idx + 1]` if
//!   `request_idx + 1 < ftp.len()` else `total_q`. (`total_q = logits.len() /
//!   logits_vocab_size`.)
//! * `step`: offset from each request's first packed row (default `0`).
//! * masked width `vocab_size = min(logits_vocab_size, vocab_mask_stride *
//!   32)`; only `logits[row, :vocab_size]` is touched; tail columns `>=
//!   vocab_size` are left unchanged. `-inf` is `-f32::INFINITY`.
//! * Precondition (original `assert`): `(logits_vocab_size + 31) / 32 >=
//!   vocab_mask_stride`.
//!
//! # Shape plumbing
//! Rust has no torch tensors, so shapes are explicit. The flat-slice form
//! ([`apply_token_bitmask_by_step_inplace`]) takes `logits` as `&mut [f32]`
//! plus `logits_vocab_size`, and `vocab_mask` as `&[i32]` plus
//! `vocab_mask_stride`. Inputs are expected to be well-formed (non-negative
//! indices/ftp, matching strides); out-of-range `request_idx` panics like
//! Python indexing would raise. `logits_row < 0` (unrepresentable in torch
//! here) is skipped; `logits_row >= total_q` is skipped per `logits_end`.
//! `ftp`'s `i32` entries are compared in `i64`.

/// `-inf` written for disallowed tokens (Python `-torch.inf`).
pub const NEG_INFINITY: f32 = f32::NEG_INFINITY;

/// `_BITS_PER_BLOCK`.
pub const BITS_PER_BLOCK: usize = 32;

/// `allocate_vocab_mask`. Re-export of `matcher::allocate_vocab_mask`.
pub use crate::structure_output::matcher::allocate_vocab_mask;

use crate::engine::sequence::SequenceMetadata;
use crate::environ::Envs;
use crate::model_executor::sampling_inputs::SamplerInputs;

/// Direct row-indexed bitmask application (`apply_token_bitmask`).
///
/// For each row `r` in `0..row_mask.len()`, if `row_mask[r]` is `true`, masks
/// disallowed tokens in `logits[r, ..min(logits_vocab_size, bitmask_words * 32)]`
/// to `-inf`. Rows with `row_mask[r] == false` are left untouched even if
/// `bitmask` holds stale bits.
pub fn apply_token_bitmask(
    logits: &mut [f32],
    logits_vocab_size: usize,
    bitmask: &[i32],
    bitmask_words: usize,
    row_mask: &[bool],
) {
    assert!(
        bitmask_words == 0 || logits_vocab_size.div_ceil(BITS_PER_BLOCK) >= bitmask_words,
        "The provided logits's vocab size should be no less than the bitmask's vocab size \
         (converted from bitmask size). But got vocab size {logits_vocab_size} vs bitmask size {bitmask_words}"
    );
    let num_rows = row_mask.len();
    if num_rows == 0 || logits_vocab_size == 0 || bitmask_words == 0 {
        return;
    }
    assert!(
        logits.len() >= num_rows * logits_vocab_size,
        "logits len {} < {}",
        logits.len(),
        num_rows * logits_vocab_size
    );
    assert!(
        bitmask.len() >= num_rows * bitmask_words,
        "bitmask len {} < {}",
        bitmask.len(),
        num_rows * bitmask_words
    );
    let masked_vocab = logits_vocab_size.min(bitmask_words.saturating_mul(BITS_PER_BLOCK));
    let num_words = masked_vocab.div_ceil(BITS_PER_BLOCK);

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");

    for (row, &active) in row_mask.iter().enumerate() {
        if !active {
            continue;
        }
        let mask_base = row * bitmask_words;
        let mask_row = &bitmask[mask_base..mask_base + num_words];
        let row_base = row * logits_vocab_size;
        let logits_row_slice = &mut logits[row_base..row_base + masked_vocab];

        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `is_x86_feature_detected!("avx2")` returned `true`.
            unsafe {
                apply_row_avx2(logits_row_slice, mask_row);
            }
            continue;
        }

        apply_row_scalar(logits_row_slice, mask_row);
    }
}

/// Collect active structured-output request indices (`so_status > 0`) and status vector.
/// Returns `None` if no request has `so_status > 0`.
pub fn prepare_so_rows(seq_metadata_list: &[SequenceMetadata]) -> Option<(Vec<usize>, Vec<i32>)> {
    let statuses: Vec<i32> = seq_metadata_list.iter().map(|s| s.so_status).collect();
    let active: Vec<usize> = statuses
        .iter()
        .enumerate()
        .filter_map(|(i, &st)| if st > 0 { Some(i) } else { None })
        .collect();
    if active.is_empty() {
        None
    } else {
        Some((active, statuses))
    }
}

/// Reusable host-side SO bitmask buffer + static `DRAGHAENGINE_DECODE_TOKEN_BLACKLIST`.
#[derive(Clone, Debug)]
pub struct SoMaskBuffer {
    pub vocab_size: usize,
    pub capacity: usize,
    pub bitmask: Option<Vec<i32>>,
    pub row_mask: Option<Vec<bool>>,
    pub blacklist: Option<Vec<i32>>,
    read_pending: bool,
}

impl SoMaskBuffer {
    pub fn new(vocab_size: usize, max_num_seqs: usize, nextn: usize) -> Result<Self, String> {
        let raw_blacklist = Envs::dragha_engine_decode_token_blacklist();
        let blacklist = if raw_blacklist.is_empty() {
            None
        } else {
            let parsed = crate::model_executor::utils::parse_values(
                &raw_blacklist,
                0,
                vocab_size as i64 - 1,
                "DRAGHAENGINE_DECODE_TOKEN_BLACKLIST",
            )?;
            Some(parsed.into_iter().map(|v| v as i32).collect())
        };
        Ok(Self {
            vocab_size,
            capacity: max_num_seqs.saturating_mul(nextn + 1),
            bitmask: None,
            row_mask: None,
            blacklist,
            read_pending: false,
        })
    }

    pub fn allocate(&mut self) {
        if self.bitmask.is_some() {
            return;
        }
        let words = self.vocab_size.div_ceil(BITS_PER_BLOCK);
        self.bitmask = Some(vec![-1i32; self.capacity * words]);
        self.row_mask = Some(vec![false; self.capacity]);
    }

    pub fn reset(&mut self) {
        let row_mask = self
            .row_mask
            .as_mut()
            .expect("SoMaskBuffer::reset called before allocate");
        row_mask.fill(false);
    }

    pub fn record_read(&mut self) {
        self.read_pending = true;
    }

    pub fn wait_for_read(&mut self) {
        self.read_pending = false;
    }

    pub fn read_pending(&self) -> bool {
        self.read_pending
    }

    pub fn apply_blacklist(&self, logits: &mut [f32]) {
        if self.vocab_size == 0 {
            return;
        }
        let Some(blacklist) = &self.blacklist else {
            return;
        };
        for row in logits.chunks_mut(self.vocab_size) {
            for &tok in blacklist {
                if tok >= 0 && (tok as usize) < row.len() {
                    row[tok as usize] = NEG_INFINITY;
                }
            }
        }
    }

    pub fn prepare_so_masks(
        &mut self,
        sampler_inputs: &SamplerInputs,
        seq_metadata_list: Option<&[SequenceMetadata]>,
        is_prompt: bool,
    ) -> Option<Vec<i32>> {
        self.wait_for_read();
        self.reset();
        let total_q = if is_prompt {
            sampler_inputs.selected_token_indices.len()
        } else if let Some(list) = seq_metadata_list {
            list.iter().map(|s| s.seqlen_q).sum()
        } else if let Some(dec) = &sampler_inputs.decode {
            dec.mtp_seqlens_q
                .iter()
                .map(|&v| v.max(0) as usize)
                .sum()
        } else {
            sampler_inputs.selected_token_indices.len()
        };
        assert!(
            total_q <= self.capacity,
            "SoMaskBuffer capacity {} < total_q {total_q}",
            self.capacity
        );
        let list = seq_metadata_list?;
        let (active, mut so_status) = prepare_so_rows(list)?;

        let words = self.vocab_size.div_ceil(BITS_PER_BLOCK);
        let bitmask = self
            .bitmask
            .as_mut()
            .expect("SoMaskBuffer::allocate must be called");
        let row_mask = self
            .row_mask
            .as_mut()
            .expect("SoMaskBuffer::allocate must be called");

        let mut row_starts = Vec::new();
        if !is_prompt {
            let mut offset = 0usize;
            for sm in list {
                row_starts.push(offset);
                offset += sm.seqlen_q;
            }
            assert_eq!(offset, total_q);
        }

        for idx in active {
            let sm = &list[idx];
            let row_base = if is_prompt { idx } else { row_starts[idx] };
            let length = if is_prompt { 1 } else { sm.seqlen_q };

            if sm.last_output_token == -1 {
                continue;
            }
            let Some(matcher_arc) = sm.so_matcher.as_ref() else {
                so_status[idx] = -1;
                continue;
            };
            let mut matcher = matcher_arc.lock().unwrap_or_else(|e| e.into_inner());
            if matcher.is_aborted() {
                so_status[idx] = -1;
                continue;
            }

            let mut failed = false;
            match so_status[idx] {
                2 => {
                    for &tok in sm
                        .mtp_accepted_tokens
                        .iter()
                        .chain(std::iter::once(&sm.last_output_token))
                    {
                        if !matcher.accept_token(tok) {
                            failed = true;
                            break;
                        }
                    }
                }
                1 => {
                    so_status[idx] = 2;
                }
                _ => failed = true,
            }
            if failed {
                matcher.set_aborted("SO matcher runtime failure in update_so_status");
                so_status[idx] = -1;
                continue;
            }

            if words > 0 && matcher.constrained() {
                let row_slice = &mut bitmask[row_base * words..(row_base + 1) * words];
                if !matcher.fill_vocab_mask(row_slice) {
                    matcher.set_aborted("SO matcher runtime failure in update_so_status");
                    so_status[idx] = -1;
                    continue;
                }
                row_mask[row_base] = true;
            }

            let mut num_accepted_steps = 0usize;
            for (k, &draft_token) in sm.mtp_draft_tokens.iter().enumerate() {
                if matcher.accept_token(draft_token) {
                    if words > 0 && k + 1 < length && matcher.constrained() {
                        let dst_row = row_base + k + 1;
                        let row_slice = &mut bitmask[dst_row * words..(dst_row + 1) * words];
                        if !matcher.fill_vocab_mask(row_slice) {
                            matcher.set_aborted("SO matcher runtime failure in update_so_status");
                            so_status[idx] = -1;
                            break;
                        }
                        row_mask[dst_row] = true;
                    }
                    num_accepted_steps += 1;
                } else {
                    break;
                }
            }
            matcher.rollback(num_accepted_steps);
        }

        Some(so_status)
    }
}

/// `apply_token_bitmask_by_step_inplace`. CPU f32 + int32 reference port.
///
/// See module docs for exact semantics. `logits` is row-major
/// `[total_q, logits_vocab_size]`; `vocab_mask` is row-major
/// `[num_requests, vocab_mask_stride]`. `total_q` is inferred as
/// `logits.len() / logits_vocab_size`.
///
/// # Panics
/// Panics if:
/// - `vocab_mask_stride > 0` and `logits_vocab_size.div_ceil(32) < vocab_mask_stride`
/// - any entry in `indices` is negative
/// - `ftp` is `Some` and an entry in `indices` is out of bounds of `ftp`
/// - an active `request_idx * vocab_mask_stride` row is out of bounds of `vocab_mask`
#[allow(clippy::too_many_arguments)]
pub fn apply_token_bitmask_by_step_inplace(
    logits: &mut [f32],
    logits_vocab_size: usize,
    vocab_mask: &[i32],
    vocab_mask_stride: usize,
    indices: &[i32],
    ftp: Option<&[i32]>,
    step: i32,
) {
    assert!(
        vocab_mask_stride == 0
            || logits_vocab_size.div_ceil(BITS_PER_BLOCK) >= vocab_mask_stride,
        "The provided logits's vocab size should be no less than the bitmask's vocab size \
         (converted from bitmask size). But got vocab size {logits_vocab_size} vs bitmask size {vocab_mask_stride}"
    );

    // vocab_size = min(logits.shape[1], bitmask.shape[1] * _BITS_PER_BLOCK)
    let masked_vocab = logits_vocab_size.min(vocab_mask_stride.saturating_mul(BITS_PER_BLOCK));
    let total_q = logits.len().checked_div(logits_vocab_size).unwrap_or(0);
    let total_q_i64 = total_q as i64;
    let step_i64 = step as i64;
    let num_words = masked_vocab.div_ceil(BITS_PER_BLOCK);

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");

    for request in indices {
        let request_idx = *request;
        assert!(request_idx >= 0, "negative request index {request_idx}");
        let request_idx = request_idx as usize;

        let logits_row: i64 = match ftp {
            None => request_idx as i64,
            Some(ftp_slice) => {
                let first = (*ftp_slice.get(request_idx).unwrap_or_else(|| {
                    panic!(
                        "ftp index {request_idx} out of range (len {})",
                        ftp_slice.len()
                    )
                })) as i64;
                let logits_row = first + step_i64;
                // logits_end = ftp[request_idx + 1] if request_idx + 1 < ftp.len() else total_q
                let logits_end = if request_idx + 1 < ftp_slice.len() {
                    ftp_slice[request_idx + 1] as i64
                } else {
                    total_q_i64
                };
                if logits_row >= logits_end {
                    continue;
                }
                logits_row
            }
        };

        // `logits[logits_row, :vocab_size].masked_fill_(~allowed, -inf)`.
        if logits_row < 0 {
            // torch would treat negative index from the end; reference data is
            // non-negative. Skip rather than corrupt; see module docs.
            continue;
        }
        let logits_row = logits_row as usize;
        if logits_row >= total_q || masked_vocab == 0 {
            continue;
        }

        let mask_base = request_idx * vocab_mask_stride;
        let mask_row = &vocab_mask[mask_base..mask_base + num_words];
        let row_base = logits_row * logits_vocab_size;
        let logits_row_slice = &mut logits[row_base..row_base + masked_vocab];

        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `is_x86_feature_detected!("avx2")` returned `true`.
            unsafe {
                apply_row_avx2(logits_row_slice, mask_row);
            }
            continue;
        }

        apply_row_scalar(logits_row_slice, mask_row);
    }
}

#[inline]
fn apply_row_tail(tail_chunk: &mut [f32], raw_word: i32) {
    if tail_chunk.is_empty() {
        return;
    }
    let tail_len = tail_chunk.len();
    // `tail_len` is strictly in `1..32` as the remainder of `as_chunks_mut::<32>()`.
    let valid_mask = (1u32 << tail_len) - 1;
    let word = (raw_word as u32) & valid_mask;
    if word == valid_mask {
        return;
    }
    if word == 0 {
        tail_chunk.fill(NEG_INFINITY);
        return;
    }
    if (word & (word - 1)) == 0 {
        let keep_idx = word.trailing_zeros() as usize;
        let keep_val = tail_chunk[keep_idx];
        tail_chunk.fill(NEG_INFINITY);
        tail_chunk[keep_idx] = keep_val;
        return;
    }
    for (bit_id, slot) in tail_chunk.iter_mut().enumerate() {
        *slot = if ((word >> bit_id) & 1) != 0 {
            *slot
        } else {
            NEG_INFINITY
        };
    }
}

#[inline]
fn apply_row_scalar(logits_row: &mut [f32], mask_row: &[i32]) {
    let (full_chunks, tail_chunk) = logits_row.as_chunks_mut::<BITS_PER_BLOCK>();
    let num_full = full_chunks.len();
    for (chunk, &raw_word) in full_chunks.iter_mut().zip(&mask_row[..num_full]) {
        let word = raw_word as u32;
        if word == u32::MAX {
            continue;
        }
        if word == 0 {
            chunk.fill(NEG_INFINITY);
            continue;
        }
        if (word & (word - 1)) == 0 {
            let keep_idx = word.trailing_zeros() as usize;
            let keep_val = chunk[keep_idx];
            chunk.fill(NEG_INFINITY);
            chunk[keep_idx] = keep_val;
            continue;
        }
        for (bit_id, slot) in chunk.iter_mut().enumerate() {
            *slot = if ((word >> bit_id) & 1) != 0 {
                *slot
            } else {
                NEG_INFINITY
            };
        }
    }
    if !tail_chunk.is_empty() {
        apply_row_tail(tail_chunk, mask_row[num_full]);
    }
}

/// Apply one row's bitmask using AVX2 256-bit SIMD masked blends.
///
/// # Safety
/// Caller must ensure the current CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_row_avx2(logits_row: &mut [f32], mask_row: &[i32]) {
    use std::arch::x86_64::{
        _mm256_blendv_ps, _mm256_castsi256_ps, _mm256_loadu_ps, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_setr_epi32, _mm256_sllv_epi32, _mm256_storeu_ps,
    };

    let neg_inf = _mm256_set1_ps(NEG_INFINITY);
    let shifts0 = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    let shifts1 = _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16);
    let shifts2 = _mm256_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8);
    let shifts3 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    let (full_chunks, tail_chunk) = logits_row.as_chunks_mut::<BITS_PER_BLOCK>();
    let num_full = full_chunks.len();
    for (chunk, &raw_word) in full_chunks.iter_mut().zip(&mask_row[..num_full]) {
        let word = raw_word as u32;
        if word == u32::MAX {
            continue;
        }
        if word == 0 {
            chunk.fill(NEG_INFINITY);
            continue;
        }
        if (word & (word - 1)) == 0 {
            let keep_idx = word.trailing_zeros() as usize;
            let keep_val = chunk[keep_idx];
            chunk.fill(NEG_INFINITY);
            chunk[keep_idx] = keep_val;
            continue;
        }

        let w = _mm256_set1_epi32(raw_word);
        let m0 = _mm256_castsi256_ps(_mm256_sllv_epi32(w, shifts0));
        let m1 = _mm256_castsi256_ps(_mm256_sllv_epi32(w, shifts1));
        let m2 = _mm256_castsi256_ps(_mm256_sllv_epi32(w, shifts2));
        let m3 = _mm256_castsi256_ps(_mm256_sllv_epi32(w, shifts3));

        let ptr = chunk.as_mut_ptr();
        // SAFETY: `chunk` is `&mut [f32; 32]`, so offsets `0`, `8`, `16`, `24`
        // each address 8 valid `f32` elements within `chunk`; unaligned
        // loads/stores are valid for `_mm256_loadu_ps` / `_mm256_storeu_ps`.
        unsafe {
            let v0 = _mm256_loadu_ps(ptr);
            let v1 = _mm256_loadu_ps(ptr.add(8));
            let v2 = _mm256_loadu_ps(ptr.add(16));
            let v3 = _mm256_loadu_ps(ptr.add(24));

            _mm256_storeu_ps(ptr, _mm256_blendv_ps(neg_inf, v0, m0));
            _mm256_storeu_ps(ptr.add(8), _mm256_blendv_ps(neg_inf, v1, m1));
            _mm256_storeu_ps(ptr.add(16), _mm256_blendv_ps(neg_inf, v2, m2));
            _mm256_storeu_ps(ptr.add(24), _mm256_blendv_ps(neg_inf, v3, m3));
        }
    }

    if !tail_chunk.is_empty() {
        apply_row_tail(tail_chunk, mask_row[num_full]);
    }
}

/// `XGrammarUtils`.
pub struct XGrammarUtils;

impl XGrammarUtils {
    /// `apply_vocab_mask_by_step_inplace`. Port of
    /// `XGrammarUtils.apply_vocab_mask_by_step_inplace`, which calls
    /// `apply_token_bitmask_by_step_inplace`.
    ///
    /// The original asserts `indices.dtype == torch.int32` and
    /// `indices.device == logits.device`. Here `indices` is `&[i32]` and all
    /// buffers are CPU, so both hold. `logits` f32 in-place; `vocab_mask`
    /// int32. `ftp` optional; `step` default `0` in Python (no default in
    /// Rust). Shapes are explicit; see module docs for full semantics.
    ///
    /// # Panics
    /// Propagates all preconditions of [`apply_token_bitmask_by_step_inplace`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply_vocab_mask_by_step_inplace(
        logits: &mut [f32],
        logits_vocab_size: usize,
        vocab_mask: &[i32],
        vocab_mask_stride: usize,
        indices: &[i32],
        ftp: Option<&[i32]>,
        step: i32,
    ) {
        apply_token_bitmask_by_step_inplace(
            logits,
            logits_vocab_size,
            vocab_mask,
            vocab_mask_stride,
            indices,
            ftp,
            step,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure_output::FULL_MASK;

    const VOCAB: usize = 4;
    const STRIDE: usize = 1; // ceil(4 / 32)

    fn zeros(rows: usize) -> Vec<f32> {
        vec![0.0f32; rows * VOCAB]
    }

    #[test]
    fn allocate_vocab_mask_shapes_and_fill() {
        // re-exported matcher::allocate_vocab_mask
        let m = allocate_vocab_mask(2, 33, false, false);
        assert_eq!(m.len(), 2 * 2); // ceil(33/32)=2
        assert!(m.iter().all(|&v| v == 0));
        let full = allocate_vocab_mask(1, 33, true, true);
        assert_eq!(full.len(), 2);
        assert!(full.iter().all(|&v| v == FULL_MASK));
    }

    #[test]
    fn applies_bitmask_without_ftp() {
        let mut logits = zeros(2); // [2, 4]
                                   // row0: only token0 allowed (bit0 set). row1: all 4 allowed (bits 0..3).
        let vocab_mask = vec![0b0001i32, 0b1111i32];
        let indices = [0i32, 1i32];

        apply_token_bitmask_by_step_inplace(
            &mut logits,
            VOCAB,
            &vocab_mask,
            STRIDE,
            &indices,
            None,
            0,
        );

        let inf = NEG_INFINITY;
        assert_eq!(&logits[0..4], &[0.0, inf, inf, inf]);
        assert_eq!(&logits[4..8], &[0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn only_selected_requests_modified() {
        let mut logits = zeros(2);
        let vocab_mask = vec![0i32, 0i32]; // nothing allowed in either row
        let indices = [1i32]; // only request 1

        apply_token_bitmask_by_step_inplace(
            &mut logits,
            VOCAB,
            &vocab_mask,
            STRIDE,
            &indices,
            None,
            0,
        );

        assert_eq!(&logits[0..4], &[0.0, 0.0, 0.0, 0.0]); // untouched
        assert_eq!(&logits[4..8], &[NEG_INFINITY; 4]);
    }

    #[test]
    fn full_mask_allows_all_and_tail_untouched() {
        let mut logits = vec![1.0f32; 2 * 5]; // vocab 5, stride 1 covers 32
        let vocab_mask = vec![FULL_MASK, FULL_MASK];
        let indices = [0i32, 1i32];
        // masked_vocab = min(5, 32) = 5; tail col 4 always < 5 here; test cols < 4 masked.
        // use stride such that masked width < logits width:
        let stride = 1usize; // 32 bits; masked_vocab=5
        apply_token_bitmask_by_step_inplace(&mut logits, 5, &vocab_mask, stride, &indices, None, 0);
        assert!(logits.iter().all(|&v| v == 1.0)); // FULL_MASK -> nothing masked
    }

    #[test]
    fn negative_sign_bit_extracts_correctly() {
        // word = i32::MIN has bit0 = 0, bit31 = 1. token0 disallowed, others...
        let mut logits = zeros(1);
        let vocab_mask = vec![i32::MIN]; // 0x8000_0000: only bit31 set; tokens 0..3 not set
        let indices = [0i32];
        apply_token_bitmask_by_step_inplace(
            &mut logits,
            VOCAB,
            &vocab_mask,
            STRIDE,
            &indices,
            None,
            0,
        );
        assert_eq!(&logits[0..4], &[NEG_INFINITY; 4]); // tokens 0..3 not allowed
                                                       // bit extraction on negative words: -1 >> k & 1 == 1
        assert_eq!((std::hint::black_box(FULL_MASK) >> 3) & 1, 1);
    }

    #[test]
    fn ftp_packed_rows_and_step() {
        // one request, two packed rows; ftp=[0], total_q=2.
        let mut logits = zeros(2); // [2,4]
        let vocab_mask = vec![0b0001i32]; // token0 allowed only
        let indices = [0i32];
        let ftp = [0i32];

        // step=1 -> logits_row = 0 + 1 = 1; logits_end = total_q(2); modify row1.
        apply_token_bitmask_by_step_inplace(
            &mut logits,
            VOCAB,
            &vocab_mask,
            STRIDE,
            &indices,
            Some(&ftp),
            1,
        );

        assert_eq!(&logits[0..4], &[0.0, 0.0, 0.0, 0.0]); // row0 untouched
        assert_eq!(
            &logits[4..8],
            &[0.0, NEG_INFINITY, NEG_INFINITY, NEG_INFINITY]
        ); // row1 masked
    }

    #[test]
    fn ftp_skips_when_row_beyond_end() {
        // two requests, ftp=[0,1]; request0's row = ftp[0]+step. step=1 ->
        // logits_row=1 >= logits_end=ftp[1]=1 -> skipped. request1 -> row=1+1=2 >= total_q=2 skip.
        let mut logits = zeros(2);
        let vocab_mask = vec![0i32, 0i32];
        let indices = [0i32, 1i32];
        let ftp = [0i32, 1i32];
        apply_token_bitmask_by_step_inplace(
            &mut logits,
            VOCAB,
            &vocab_mask,
            STRIDE,
            &indices,
            Some(&ftp),
            1,
        );
        assert_eq!(&logits[0..8], &[0.0; 8]);
    }

    #[test]
    fn masked_width_is_min_of_logits_and_bitmask() {
        // logits vocab 3, stride 1 (32 bits). masked_vocab=3. token3 doesn't exist.
        let mut logits = vec![0.0f32; 3];
        let vocab_mask = vec![0i32]; // nothing allowed
        apply_token_bitmask_by_step_inplace(&mut logits, 3, &vocab_mask, STRIDE, &[0], None, 0);
        assert_eq!(&logits[0..3], &[NEG_INFINITY; 3]);
    }

    #[test]
    fn xgrammar_utils_delegates() {
        let mut logits = zeros(1);
        let vocab_mask = vec![0i32];
        XGrammarUtils::apply_vocab_mask_by_step_inplace(
            &mut logits,
            VOCAB,
            &vocab_mask,
            STRIDE,
            &[0],
            None,
            0,
        );
        assert_eq!(&logits[0..4], &[NEG_INFINITY; 4]);
    }

    #[test]
    fn word_fast_paths_and_partial_tail_and_special_floats() {
        // 100 columns per row, stride=3 => masked_vocab = 96 (3 full words of 32), cols 96..100 untouched.
        // Plus 70 columns, stride=3 => masked_vocab = 70 (2 full words + 6-bit tail).
        let special = [
            f32::from_bits(0x7FC0_0001), // payload NaN
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0f32,
        ];
        let mut logits = Vec::with_capacity(70);
        for i in 0..70 {
            logits.push(special[i % special.len()]);
        }
        // Word 0: FULL_MASK (-1) -> all 32 preserved
        // Word 1: single bit 17 -> only col 32+17=49 preserved, others -inf
        // Word 2 (tail len 6, valid bits 0..6): 0b00_1001 with unused high bits set -> cols 64, 67 preserved
        let mask = [FULL_MASK, 1i32 << 17, (0x7FFF_FFC0u32 | 0b10_1001) as i32];
        let orig = logits.clone();
        apply_token_bitmask_by_step_inplace(&mut logits, 70, &mask, 3, &[0], None, 0);

        for c in 0..32 {
            assert_eq!(logits[c].to_bits(), orig[c].to_bits(), "col {c}");
        }
        for c in 32..64 {
            if c == 49 {
                assert_eq!(logits[c].to_bits(), orig[c].to_bits(), "col {c}");
            } else {
                assert_eq!(logits[c].to_bits(), NEG_INFINITY.to_bits(), "col {c}");
            }
        }
        for (bit, col) in (64..70).enumerate() {
            if bit == 0 || bit == 3 || bit == 5 {
                assert_eq!(logits[col].to_bits(), orig[col].to_bits(), "col {col}");
            } else {
                assert_eq!(logits[col].to_bits(), NEG_INFINITY.to_bits(), "col {col}");
            }
        }

        // Mixed dense word + all-zero word + partial tail with scalar path parity
        let mut logits_mixed = (0..101).map(|i| i as f32 + 0.5).collect::<Vec<_>>();
        let mut logits_scalar = logits_mixed.clone();
        // 3 full words + 5-element tail: full, zero, mixed, tail_all_allowed (with high bits clear)
        let mask_mixed = [
            0x5555_5555u32 as i32,
            0i32,
            0x8000_0001u32 as i32,
            0b0_0010i32,
        ];
        apply_token_bitmask_by_step_inplace(&mut logits_mixed, 101, &mask_mixed, 4, &[0], None, 0);
        apply_row_scalar(&mut logits_scalar, &mask_mixed);
        assert_eq!(
            logits_mixed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            logits_scalar
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        // Partial tail where masked_word == valid_mask even though unused high bits are 0
        let mut tail_full = vec![3.25f32; 37];
        apply_token_bitmask_by_step_inplace(
            &mut tail_full,
            37,
            &[0i32, 0b1_1111i32],
            2,
            &[0],
            None,
            0,
        );
        assert!(tail_full[..32].iter().all(|&v| v == NEG_INFINITY));
        assert!(tail_full[32..37].iter().all(|&v| v == 3.25));

        // masked_vocab < logits_vocab_size leaves tail columns >= masked_vocab untouched
        let mut wide = vec![7.5f32; 70];
        apply_token_bitmask_by_step_inplace(&mut wide, 70, &[0i32], 1, &[0], None, 0);
        assert!(wide[..32].iter().all(|&v| v == NEG_INFINITY));
        assert!(wide[32..70].iter().all(|&v| v == 7.5));
    }

    #[test]
    fn zero_vocab_and_zero_stride_are_noops() {
        let mut empty_logits: Vec<f32> = Vec::new();
        apply_token_bitmask_by_step_inplace(&mut empty_logits, 0, &[], 0, &[0], None, 0);

        let mut logits = vec![1.0f32; 8];
        apply_token_bitmask_by_step_inplace(&mut logits, 8, &[], 0, &[0], None, 0);
        assert_eq!(logits, vec![1.0f32; 8]);
    }

    #[test]
    fn negative_ftp_row_and_oob_row_skipped_and_multi_row_parity() {
        // Negative `ftp + step` and `logits_row >= total_q` must be skipped without indexing vocab_mask.
        let mut logits = vec![2.5f32; 2 * 35];
        let orig = logits.clone();
        apply_token_bitmask_by_step_inplace(&mut logits, 35, &[], 1, &[0, 1], Some(&[-5, 2]), 1);
        assert_eq!(logits, orig);

        // Multi-row parity across scalar and dispatch paths (including bit 31, single-bit, zero, full, tail).
        let vocab: usize = 130; // 4 full words + 2-bit tail
        let stride = vocab.div_ceil(32); // 5
        let batch: usize = 4;
        let mut logits_dispatch: Vec<f32> =
            (0..(batch * vocab)).map(|i| (i as f32) * 0.25).collect();
        let mut logits_scalar = logits_dispatch.clone();
        let masks = [
            FULL_MASK,
            0,
            1 << 31,
            0x5555_5555u32 as i32,
            0b01,
            0xAAAA_AAAAu32 as i32,
            1,
            FULL_MASK,
            0x0F0F_0F0Fu32 as i32,
            0b10,
            0,
            1 << 15,
            FULL_MASK,
            0x8000_0001u32 as i32,
            0b11,
            0x1234_5678,
            0x8765_4321u32 as i32,
            0,
            1 << 7,
            0b00,
        ];
        apply_token_bitmask_by_step_inplace(
            &mut logits_dispatch,
            vocab,
            &masks,
            stride,
            &[0, 1, 2, 3],
            None,
            0,
        );
        for r in 0..batch {
            let row_slice = &mut logits_scalar[r * vocab..(r + 1) * vocab];
            let mask_slice = &masks[r * stride..(r + 1) * stride];
            apply_row_scalar(row_slice, mask_slice);
        }
        assert_eq!(
            logits_dispatch
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            logits_scalar
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn apply_token_bitmask_respects_row_mask_across_reuse() {
        let mut logits = vec![1.0f32; 3 * 4];
        let bitmask = vec![0b0011i32, 0b0000i32, 0b1010i32];
        let mut row_mask = vec![true, false, true];
        apply_token_bitmask(&mut logits, 4, &bitmask, 1, &row_mask);
        assert_eq!(&logits[0..4], &[1.0, 1.0, NEG_INFINITY, NEG_INFINITY]);
        assert_eq!(&logits[4..8], &[1.0, 1.0, 1.0, 1.0]); // inactive row untouched despite 0 bitmask
        assert_eq!(&logits[8..12], &[NEG_INFINITY, 1.0, NEG_INFINITY, 1.0]);

        // Resetting row_mask leaves stale bitmask unread on next batch.
        logits.fill(2.0);
        row_mask.fill(false);
        apply_token_bitmask(&mut logits, 4, &bitmask, 1, &row_mask);
        assert!(logits.iter().all(|&v| v == 2.0));
    }

    #[test]
    fn so_mask_buffer_blacklist_and_reset_work() {
        let _guard = crate::environ::environment_test_lock();
        let _restore =
            crate::environ::EnvironmentRestore::capture(&["DRAGHAENGINE_DECODE_TOKEN_BLACKLIST"]);
        std::env::set_var("DRAGHAENGINE_DECODE_TOKEN_BLACKLIST", "1,3");
        Envs::refresh_cache();

        let mut buf = SoMaskBuffer::new(6, 2, 2).unwrap();
        assert_eq!(buf.capacity, 6);
        assert_eq!(buf.blacklist.as_deref(), Some(&[1i32, 3][..]));
        buf.allocate();
        let mut logits = vec![0.5f32; 2 * 6];
        buf.apply_blacklist(&mut logits);
        assert_eq!(&logits[0..6], &[0.5, NEG_INFINITY, 0.5, NEG_INFINITY, 0.5, 0.5]);
        assert_eq!(&logits[6..12], &[0.5, NEG_INFINITY, 0.5, NEG_INFINITY, 0.5, 0.5]);

        let inputs = SamplerInputs {
            selected_token_indices: vec![0, 1],
            selected_prompt_indices: vec![],
            decode: None,
        };
        assert_eq!(buf.prepare_so_masks(&inputs, None, true), None);
        buf.record_read();
        assert!(buf.read_pending());
        buf.wait_for_read();
        assert!(!buf.read_pending());
    }
}
