//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/structure_output.py
//!
//! Typed CPU wrappers for `apply_token_bitmask_by_step_inplace` and its
//! reference semantics `apply_token_bitmask_by_step_inplace_ref`. Both entry
//! points share `crate::structure_output::mask`'s CPU helper instead of
//! duplicating bit extraction: word `col / 32`, bit `col % 32`, a clear bit
//! writes `-inf`, and `ftp[request] + step` selects a packed logits row.
//!
//! Unlike the Python tensors, every 2-D buffer carries explicit dimensions
//! and row strides: `logits` is `[logits_rows, logits_vocab_size]` with
//! `logits_stride`, and `bitmask` is `[bitmask_rows, bitmask_words]` with
//! `bitmask_stride`. `bitmask_words` is the logical width (a padding row
//! stride must not extend the masked vocabulary). The masked width is
//! `min(logits_vocab_size, bitmask_words * 32)`, and the upstream assertion
//! `ceil(logits_vocab_size / 32) >= bitmask_words` is enforced.
//!
//! FIXME(gpu): `ops.apply_token_bitmask_by_step_inplace_tl(vocab_size,
//! has_ftp)` is a CUDA TileLang kernel using PDL, 8192-element tiles and
//! strided device tensor views. Those device buffers and the kernel launch
//! are omitted; accelerator backends return a typed error from
//! [`apply_token_bitmask_by_step_inplace_on`].

use crate::device::{ComputeBackend, DeviceRuntime};
use crate::structure_output::mask::{
    apply_token_bitmask as cpu_apply_token_bitmask_row,
    apply_token_bitmask_by_step_inplace as cpu_apply_token_bitmask,
};

/// Python `_BITS_PER_BLOCK`.
pub const BITS_PER_BLOCK: usize = 32;

/// Upstream `apply_token_bitmask_by_step_inplace_tl` factory name.
pub const FACTORY: &str = "apply_token_bitmask_by_step_inplace_tl";
/// Upstream `apply_token_bitmask_tl` factory name.
pub const APPLY_BITMASK_FACTORY: &str = "apply_token_bitmask_tl";

/// All arguments of the Python wrapper, with explicit CPU row strides.
#[derive(Debug)]
pub struct ApplyTokenBitmaskArgs<'a> {
    /// `[logits_rows, logits_vocab_size]` f32, modified in place.
    pub logits: &'a mut [f32],
    pub logits_rows: usize,
    pub logits_vocab_size: usize,
    pub logits_stride: usize,
    /// `[bitmask_rows, bitmask_words]` int32, LSB-first bits.
    pub bitmask: &'a [i32],
    pub bitmask_rows: usize,
    pub bitmask_words: usize,
    pub bitmask_stride: usize,
    /// Selected request indices; `[num_selected_requests]` int32 upstream.
    pub indices: &'a [i32],
    /// Optional first packed logits row per request; `[bitmask_rows]` upstream.
    pub ftp: Option<&'a [i32]>,
    /// Offset from each request's first packed row.
    pub step: i32,
}

impl ApplyTokenBitmaskArgs<'_> {
    /// Effective masked vocabulary: `min(logits_vocab_size, bitmask_words * 32)`.
    pub fn masked_vocab_size(&self) -> usize {
        self.logits_vocab_size
            .min(self.bitmask_words.saturating_mul(BITS_PER_BLOCK))
    }

    /// Validate the Python shape contract and the explicit row strides.
    pub fn validate(&self) -> Result<(), String> {
        if self.logits_vocab_size == 0 {
            return Err("structure_output: logits_vocab_size must be positive".to_string());
        }
        if self.bitmask_words == 0 {
            return Err("structure_output: bitmask_words must be positive".to_string());
        }
        if self.logits_vocab_size.div_ceil(BITS_PER_BLOCK) < self.bitmask_words {
            return Err(format!(
                "The provided logits's vocab size should be no less than the bitmask's vocab size \
                 (converted from bitmask size). But got vocab size {} vs bitmask size {}",
                self.logits_vocab_size, self.bitmask_words
            ));
        }
        if self.logits_stride < self.logits_vocab_size {
            return Err(format!(
                "structure_output: logits_stride {} < logits_vocab_size {}",
                self.logits_stride, self.logits_vocab_size
            ));
        }
        if self.bitmask_stride < self.bitmask_words {
            return Err(format!(
                "structure_output: bitmask_stride {} < bitmask_words {}",
                self.bitmask_stride, self.bitmask_words
            ));
        }
        let logits_needed = if self.logits_rows == 0 {
            0
        } else {
            (self.logits_rows - 1) * self.logits_stride + self.logits_vocab_size
        };
        if self.logits.len() < logits_needed {
            return Err(format!(
                "structure_output: logits buffer {} too small for {logits_needed}",
                self.logits.len()
            ));
        }
        let bitmask_needed = if self.bitmask_rows == 0 {
            0
        } else {
            (self.bitmask_rows - 1) * self.bitmask_stride + self.bitmask_words
        };
        if self.bitmask.len() < bitmask_needed {
            return Err(format!(
                "structure_output: bitmask buffer {} too small for {bitmask_needed}",
                self.bitmask.len()
            ));
        }
        for &request in self.indices {
            if request < 0 || request as usize >= self.bitmask_rows {
                return Err(format!(
                    "structure_output: request index {request} outside {} bitmask rows",
                    self.bitmask_rows
                ));
            }
        }
        if let Some(ftp) = self.ftp {
            if ftp.len() < self.bitmask_rows {
                return Err(format!(
                    "structure_output: ftp len {} < {} bitmask rows",
                    ftp.len(),
                    self.bitmask_rows
                ));
            }
        }
        Ok(())
    }
}

/// `apply_token_bitmask_by_step_inplace`: CPU path with explicit row strides.
///
/// Dense rows are passed straight to the existing CPU helper. Strided rows are
/// gathered into dense row buffers, the same helper is applied, and only the
/// selected logits rows are scattered back; padding columns are never touched.
pub fn apply_token_bitmask_by_step_inplace(
    args: &mut ApplyTokenBitmaskArgs<'_>,
) -> Result<(), String> {
    args.validate()?;
    if args.indices.is_empty() {
        return Ok(());
    }

    let vocab = args.logits_vocab_size;
    let words = args.bitmask_words;
    let rows = args.logits_rows;
    let mask_rows = args.bitmask_rows;
    let logits_stride = args.logits_stride;
    let bitmask_stride = args.bitmask_stride;
    let indices = args.indices;
    let ftp = args.ftp;
    let step = args.step;

    if logits_stride == vocab && bitmask_stride == words {
        cpu_apply_token_bitmask(
            &mut args.logits[..rows * vocab],
            vocab,
            &args.bitmask[..mask_rows * words],
            words,
            indices,
            ftp,
            step,
        );
        return Ok(());
    }

    let mut dense_logits = vec![0.0f32; rows * vocab];
    for row in 0..rows {
        let src = &args.logits[row * logits_stride..row * logits_stride + vocab];
        dense_logits[row * vocab..(row + 1) * vocab].copy_from_slice(src);
    }
    let mut dense_bitmask = vec![0i32; mask_rows * words];
    for row in 0..mask_rows {
        let src = &args.bitmask[row * bitmask_stride..row * bitmask_stride + words];
        dense_bitmask[row * words..(row + 1) * words].copy_from_slice(src);
    }

    cpu_apply_token_bitmask(
        &mut dense_logits,
        vocab,
        &dense_bitmask,
        words,
        indices,
        ftp,
        step,
    );

    for row in 0..rows {
        let dst = &mut args.logits[row * logits_stride..row * logits_stride + vocab];
        dst.copy_from_slice(&dense_logits[row * vocab..(row + 1) * vocab]);
    }
    Ok(())
}

/// `apply_token_bitmask_by_step_inplace_ref`: reference semantics.
///
/// Python keeps a separate PyTorch loop for tests, but on CPU it has the same
/// semantics as the wrapper, so both share the one existing helper.
pub fn apply_token_bitmask_by_step_inplace_ref(
    args: &mut ApplyTokenBitmaskArgs<'_>,
) -> Result<(), String> {
    apply_token_bitmask_by_step_inplace(args)
}

/// Typed stand-in for the JIT kernel returned by `apply_token_bitmask_by_step_inplace_tl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApplyTokenBitmaskKernel {
    /// Python compile-time `vocab_size` (the masked vocabulary width).
    pub vocab_size: usize,
    /// Python compile-time `has_ftp`.
    pub has_ftp: bool,
}

impl ApplyTokenBitmaskKernel {
    /// Apply the CPU reference under the kernel's specialization checks.
    pub fn call(&self, args: &mut ApplyTokenBitmaskArgs<'_>) -> Result<(), String> {
        let masked_vocab = args.masked_vocab_size();
        if masked_vocab != self.vocab_size {
            return Err(format!(
                "structure_output kernel: vocab specialization {} != masked vocab {}",
                self.vocab_size, masked_vocab
            ));
        }
        if args.ftp.is_some() != self.has_ftp {
            return Err("structure_output kernel: has_ftp specialization mismatch".to_string());
        }
        apply_token_bitmask_by_step_inplace(args)
    }

    /// Reference entry point, matching Python's `_ref` test helper.
    pub fn call_ref(&self, args: &mut ApplyTokenBitmaskArgs<'_>) -> Result<(), String> {
        self.call(args)
    }
}

/// `ops.apply_token_bitmask_by_step_inplace_tl(vocab_size, has_ftp)` factory.
pub fn apply_token_bitmask_by_step_inplace_tl(
    vocab_size: usize,
    has_ftp: bool,
) -> Result<ApplyTokenBitmaskKernel, String> {
    if vocab_size == 0 {
        return Err("structure_output: vocab_size must be positive".to_string());
    }
    Ok(ApplyTokenBitmaskKernel {
        vocab_size,
        has_ftp,
    })
}

/// Direct row-indexed bitmask kernel (`apply_token_bitmask_tl(vocab_size)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApplyTokenBitmaskDirectKernel {
    pub vocab_size: usize,
}

impl ApplyTokenBitmaskDirectKernel {
    pub fn call(
        &self,
        logits: &mut [f32],
        logits_vocab_size: usize,
        bitmask: &[i32],
        bitmask_words: usize,
        row_mask: &[bool],
    ) -> Result<(), String> {
        let masked_vocab = logits_vocab_size.min(bitmask_words.saturating_mul(BITS_PER_BLOCK));
        if masked_vocab != self.vocab_size {
            return Err(format!(
                "apply_token_bitmask kernel: vocab specialization {} != masked vocab {}",
                self.vocab_size, masked_vocab
            ));
        }
        apply_token_bitmask(logits, logits_vocab_size, bitmask, bitmask_words, row_mask)
    }
}

/// `ops.apply_token_bitmask_tl(vocab_size)` factory.
pub fn apply_token_bitmask_tl(vocab_size: usize) -> Result<ApplyTokenBitmaskDirectKernel, String> {
    if vocab_size == 0 {
        return Err("apply_token_bitmask_tl: vocab_size must be positive".to_string());
    }
    Ok(ApplyTokenBitmaskDirectKernel { vocab_size })
}

/// Direct row-indexed `apply_token_bitmask` wrapper matching `structure_output.py`.
pub fn apply_token_bitmask(
    logits: &mut [f32],
    logits_vocab_size: usize,
    bitmask: &[i32],
    bitmask_words: usize,
    row_mask: &[bool],
) -> Result<(), String> {
    if logits_vocab_size == 0 || bitmask_words == 0 {
        return Err("apply_token_bitmask: logits_vocab_size and bitmask_words must be positive".into());
    }
    if logits_vocab_size.div_ceil(BITS_PER_BLOCK) < bitmask_words {
        return Err(format!(
            "The provided logits's vocab size should be no less than the bitmask's vocab size \
             (converted from bitmask size). But got vocab size {logits_vocab_size} vs bitmask size {bitmask_words}"
        ));
    }
    let rows = row_mask.len();
    if rows == 0 {
        return Ok(());
    }
    if logits.len() < rows * logits_vocab_size {
        return Err("apply_token_bitmask: logits buffer too small".to_string());
    }
    if bitmask.len() < rows * bitmask_words {
        return Err("apply_token_bitmask: bitmask buffer too small".to_string());
    }
    cpu_apply_token_bitmask_row(logits, logits_vocab_size, bitmask, bitmask_words, row_mask);
    Ok(())
}

/// Reference entry point matching `apply_token_bitmask_ref`.
pub fn apply_token_bitmask_ref(
    logits: &mut [f32],
    logits_vocab_size: usize,
    bitmask: &[i32],
    bitmask_words: usize,
    row_mask: &[bool],
) -> Result<(), String> {
    apply_token_bitmask(logits, logits_vocab_size, bitmask, bitmask_words, row_mask)
}

fn ensure_cpu<B: ComputeBackend + ?Sized>(compute: &B) -> Result<(), String> {
    if compute.kind().is_gpu() {
        Err(format!(
            "FIXME(gpu): structure_output needs a {:?} TileLang kernel",
            compute.kind()
        ))
    } else {
        Ok(())
    }
}

/// Backend dispatch for the in-place op.
pub fn apply_token_bitmask_by_step_inplace_on<B: ComputeBackend + ?Sized>(
    compute: &B,
    args: &mut ApplyTokenBitmaskArgs<'_>,
) -> Result<(), String> {
    ensure_cpu(compute)?;
    apply_token_bitmask_by_step_inplace(args)
}

/// Runtime-backed dispatch for the in-place op.
pub fn apply_token_bitmask_by_step_inplace_with_runtime(
    runtime: &DeviceRuntime,
    args: &mut ApplyTokenBitmaskArgs<'_>,
) -> Result<(), String> {
    ensure_cpu(runtime.compute.as_ref())?;
    apply_token_bitmask_by_step_inplace(args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{CpuCompute, DeviceKind, DeviceRuntime};

    #[allow(clippy::too_many_arguments)]
    fn args<'a>(
        logits: &'a mut [f32],
        logits_rows: usize,
        vocab: usize,
        logits_stride: usize,
        bitmask: &'a [i32],
        bitmask_rows: usize,
        words: usize,
        bitmask_stride: usize,
        indices: &'a [i32],
        ftp: Option<&'a [i32]>,
        step: i32,
    ) -> ApplyTokenBitmaskArgs<'a> {
        ApplyTokenBitmaskArgs {
            logits,
            logits_rows,
            logits_vocab_size: vocab,
            logits_stride,
            bitmask,
            bitmask_rows,
            bitmask_words: words,
            bitmask_stride,
            indices,
            ftp,
            step,
        }
    }

    fn padded_logits(rows: usize, vocab: usize, stride: usize) -> Vec<f32> {
        let mut logits = vec![-1000.0; rows * stride];
        for row in 0..rows {
            for col in 0..vocab {
                logits[row * stride + col] = (row * 100 + col) as f32;
            }
        }
        logits
    }

    fn padded_bitmask(rows: usize, words: usize, stride: usize, dense: &[i32]) -> Vec<i32> {
        let mut bitmask = vec![0i32; rows * stride];
        for row in 0..rows {
            for col in 0..words {
                bitmask[row * stride + col] = dense[row * words + col];
            }
        }
        bitmask
    }

    #[test]
    fn no_mask_leaves_strided_logits_untouched() {
        let (vocab, words, logits_stride, bitmask_stride) = (4, 1, 6, 3);
        let mut logits = padded_logits(2, vocab, logits_stride);
        let original = logits.clone();
        let bitmask = vec![0i32; 2 * bitmask_stride];

        apply_token_bitmask_by_step_inplace(&mut args(
            &mut logits,
            2,
            vocab,
            logits_stride,
            &bitmask,
            2,
            words,
            bitmask_stride,
            &[],
            None,
            0,
        ))
        .unwrap();
        assert_eq!(logits, original);

        let mut allowed = original.clone();
        let full_mask = padded_bitmask(2, words, bitmask_stride, &[-1, -1]);
        apply_token_bitmask_by_step_inplace_ref(&mut args(
            &mut allowed,
            2,
            vocab,
            logits_stride,
            &full_mask,
            2,
            words,
            bitmask_stride,
            &[0, 1],
            None,
            0,
        ))
        .unwrap();
        assert_eq!(allowed, original);
    }

    #[test]
    fn single_step_masks_selected_requests_with_strides() {
        let (vocab, words, logits_stride, bitmask_stride) = (70, 3, 72, 4);
        let mut logits = padded_logits(2, vocab, logits_stride);
        let expected = logits.clone();
        // Row 0 allows cols 0, 1, 63 and 64..69 (including the sign bit in word 1).
        let bitmask = padded_bitmask(2, words, bitmask_stride, &[0b0011, i32::MIN, -1, 0, 0, 0]);

        apply_token_bitmask_by_step_inplace(&mut args(
            &mut logits,
            2,
            vocab,
            logits_stride,
            &bitmask,
            2,
            words,
            bitmask_stride,
            &[0, 1],
            None,
            0,
        ))
        .unwrap();

        let row0 = 0 * logits_stride;
        assert_eq!(logits[row0], expected[row0]);
        assert_eq!(logits[row0 + 1], expected[row0 + 1]);
        assert_eq!(logits[row0 + 2], f32::NEG_INFINITY);
        assert_eq!(logits[row0 + 31], f32::NEG_INFINITY);
        assert_eq!(logits[row0 + 63], expected[row0 + 63]);
        assert_eq!(logits[row0 + 64], expected[row0 + 64]);
        assert_eq!(logits[row0 + 69], expected[row0 + 69]);
        let row1 = logits_stride;
        for col in 0..vocab {
            assert_eq!(logits[row1 + col], f32::NEG_INFINITY, "col {col}");
        }
        assert_eq!(logits[row0 + 70], -1000.0);
        assert_eq!(logits[row1 + 71], -1000.0);
    }

    #[test]
    fn single_ftp_step_selects_packed_row() {
        let (vocab, words, logits_stride, bitmask_stride) = (8, 1, 10, 2);
        let mut logits = padded_logits(2, vocab, logits_stride);
        let expected = logits.clone();
        let bitmask = padded_bitmask(1, words, bitmask_stride, &[0b0000_0001]);
        let ftp = [0i32];

        apply_token_bitmask_by_step_inplace_ref(&mut args(
            &mut logits,
            2,
            vocab,
            logits_stride,
            &bitmask,
            1,
            words,
            bitmask_stride,
            &[0],
            Some(&ftp),
            1,
        ))
        .unwrap();

        for col in 0..vocab {
            assert_eq!(logits[col], expected[col]);
            let expected_row1 = if col == 0 {
                expected[logits_stride + col]
            } else {
                f32::NEG_INFINITY
            };
            assert_eq!(logits[logits_stride + col], expected_row1, "col {col}");
        }
    }

    #[test]
    fn batched_multi_step_matches_reference_and_skips_ended_requests() {
        let (vocab, words, logits_stride, bitmask_stride) = (8, 1, 10, 3);
        let ftp = [0i32, 4, 6];
        let indices = [0i32, 1, 2];
        let bitmask = padded_bitmask(3, words, bitmask_stride, &[0b0000_0101, 0, 0b1000_0000]);

        let mut got = padded_logits(11, vocab, logits_stride);
        let mut expected = got.clone();
        apply_token_bitmask_by_step_inplace(&mut args(
            &mut got,
            11,
            vocab,
            logits_stride,
            &bitmask,
            3,
            words,
            bitmask_stride,
            &indices,
            Some(&ftp),
            2,
        ))
        .unwrap();
        apply_token_bitmask_by_step_inplace_ref(&mut args(
            &mut expected,
            11,
            vocab,
            logits_stride,
            &bitmask,
            3,
            words,
            bitmask_stride,
            &indices,
            Some(&ftp),
            2,
        ))
        .unwrap();
        assert_eq!(got, expected);

        // Request 0: row 0 + step 2, end ftp[1] = 4. Only cols 0 and 2 survive.
        for col in 0..vocab {
            let want = if col == 0 || col == 2 {
                expected[2 * logits_stride + col]
            } else {
                f32::NEG_INFINITY
            };
            assert_eq!(got[2 * logits_stride + col], want, "request 0 col {col}");
        }
        // Request 1: row 4 + 2 equals its end (ftp[2] = 6), so it is skipped.
        for col in 0..vocab {
            assert_eq!(
                got[6 * logits_stride + col],
                expected[6 * logits_stride + col]
            );
        }
        // Request 2: row 6 + 2, end total_q = 11. Only col 7 survives.
        for col in 0..vocab {
            let want = if col == 7 {
                expected[8 * logits_stride + col]
            } else {
                f32::NEG_INFINITY
            };
            assert_eq!(got[8 * logits_stride + col], want, "request 2 col {col}");
        }
        assert_eq!(got[0], expected[0]);
        assert_eq!(got[10 * logits_stride + 9], -1000.0);
    }

    #[test]
    fn kernel_specialization_validation_and_backend_dispatch() {
        let (vocab, words, logits_stride, bitmask_stride) = (8, 1, 10, 2);
        let mut logits = padded_logits(1, vocab, logits_stride);
        let bitmask = padded_bitmask(1, words, bitmask_stride, &[0b0000_0011]);
        let kernel = apply_token_bitmask_by_step_inplace_tl(vocab, false).unwrap();
        assert_eq!(
            kernel,
            ApplyTokenBitmaskKernel {
                vocab_size: vocab,
                has_ftp: false
            }
        );
        assert_eq!(FACTORY, "apply_token_bitmask_by_step_inplace_tl");
        assert!(apply_token_bitmask_by_step_inplace_tl(0, false).is_err());

        {
            let mut args = args(
                &mut logits,
                1,
                vocab,
                logits_stride,
                &bitmask,
                1,
                words,
                bitmask_stride,
                &[0],
                None,
                0,
            );
            kernel.call(&mut args).unwrap();
        }
        assert_eq!(logits[0], 0.0);
        assert_eq!(logits[1], 1.0);
        assert_eq!(logits[2], f32::NEG_INFINITY);
        assert_eq!(logits[vocab], -1000.0);

        let mut logits2 = padded_logits(1, vocab, logits_stride);
        let ftp = [0i32];
        let mut bad_ftp = args(
            &mut logits2,
            1,
            vocab,
            logits_stride,
            &bitmask,
            1,
            words,
            bitmask_stride,
            &[0],
            Some(&ftp),
            0,
        );
        assert!(kernel.call(&mut bad_ftp).is_err());
        assert!(apply_token_bitmask_by_step_inplace_on(&CpuCompute, &mut bad_ftp).is_ok());

        let runtime = DeviceRuntime::for_kind(DeviceKind::Cuda);
        let mut gpu_logits = padded_logits(1, vocab, logits_stride);
        let mut gpu_args = args(
            &mut gpu_logits,
            1,
            vocab,
            logits_stride,
            &bitmask,
            1,
            words,
            bitmask_stride,
            &[0],
            None,
            0,
        );
        let err =
            apply_token_bitmask_by_step_inplace_with_runtime(&runtime, &mut gpu_args).unwrap_err();
        assert!(err.contains("FIXME(gpu)"), "{err}");

        let mut bad_stride_logits = padded_logits(1, vocab, logits_stride);
        let bad_stride = args(
            &mut bad_stride_logits,
            1,
            vocab,
            vocab - 1,
            &bitmask,
            1,
            words,
            bitmask_stride,
            &[],
            None,
            0,
        );
        assert!(bad_stride.validate().is_err());
    }

    #[test]
    fn direct_apply_token_bitmask_matches_ref() {
        let mut logits = vec![1.0f32; 2 * 5];
        let mut logits_ref = logits.clone();
        let bitmask = vec![0b00101i32, 0b00000i32];
        let row_mask = vec![true, false];
        let k = apply_token_bitmask_tl(5).unwrap();
        k.call(&mut logits, 5, &bitmask, 1, &row_mask).unwrap();
        apply_token_bitmask_ref(&mut logits_ref, 5, &bitmask, 1, &row_mask).unwrap();
        assert_eq!(logits, logits_ref);
        assert_eq!(
            &logits[0..5],
            &[
                1.0,
                f32::NEG_INFINITY,
                1.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY
            ]
        );
        assert_eq!(&logits[5..10], &[1.0; 5]);
        assert!(apply_token_bitmask(&mut [], 5, &[], 1, &[]).is_ok());
    }
}
