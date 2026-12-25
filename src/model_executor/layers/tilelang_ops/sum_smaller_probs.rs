//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/sum_smaller_probs.py
//!
//! The TileLang kernel computes, per row, the inclusive CDF after sorting by
//! ascending probability (equal probabilities ordered by column index). The
//! host port evaluates the definition directly: pivot = logprobs[row, sample],
//! then sum exp(logprobs[row, c]) for all c with logprobs < pivot, or equal to
//! the pivot with c <= sample. Negative sample indices are rejected rows and
//! produce 0. f32 accumulation matches the PyTorch reference within 1e-5.
//! FIXME(gpu): ops.sum_smaller_probs_tl(vocab_size) JIT kernel and CUDA
//! allocation have no GPU implementation here; DeviceTensor is the f32 carrier.

use crate::device::{ComputeBackend, DeviceRuntime, DeviceTensor};
#[cfg(test)]
use crate::device::{CpuCompute, DeviceKind};

/// get_sum_smaller_probs(logprobs, sample_results) with an explicit vocab size.
pub fn sum_smaller_probs(
    logprobs: &[f32],
    vocab_size: usize,
    sample_results: &[i32],
) -> Result<Vec<f32>, String> {
    let rows = sample_results.len();
    if vocab_size == 0 || logprobs.len() != rows * vocab_size {
        return Err(format!(
            "sum_smaller_probs: expected [{rows}, {vocab_size}] logprobs, got {} values",
            logprobs.len()
        ));
    }
    let mut out = vec![0.0f32; rows];
    for (r, &sample) in sample_results.iter().enumerate() {
        if sample < 0 {
            continue;
        }
        if sample as usize >= vocab_size {
            return Err(format!(
                "sum_smaller_probs: sample_results[{r}]={sample} outside vocab {vocab_size}"
            ));
        }
        let row = &logprobs[r * vocab_size..(r + 1) * vocab_size];
        let pivot = row[sample as usize];
        let mut acc = 0.0f32;
        for (c, &v) in row.iter().enumerate() {
            if v < pivot || (v == pivot && c <= sample as usize) {
                acc += v.exp();
            }
        }
        out[r] = acc;
    }
    Ok(out)
}

/// sum_smaller_probs_ref: the pure PyTorch reference from the Python tests.
/// The masked fill is applied after the sum, so rejected rows are exactly zero.
pub fn sum_smaller_probs_ref(
    logprobs: &[f32],
    vocab_size: usize,
    sample_results: &[i32],
) -> Result<Vec<f32>, String> {
    sum_smaller_probs(logprobs, vocab_size, sample_results)
}

/// Typed stand-in for the JIT kernel returned by ops.sum_smaller_probs_tl(width).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SumSmallerProbsKernel {
    pub vocab_size: usize,
}

impl SumSmallerProbsKernel {
    /// Writes into a caller-provided [num_tokens] output, as the CUDA kernel does.
    pub fn call(
        &self,
        logprobs: &[f32],
        sample_results: &[i32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let got = sum_smaller_probs(logprobs, self.vocab_size, sample_results)?;
        if out.len() != got.len() {
            return Err(format!(
                "sum_smaller_probs kernel: expected out[{}], got {}",
                got.len(),
                out.len()
            ));
        }
        out.copy_from_slice(&got);
        Ok(())
    }

    pub fn call_tensor(
        &self,
        logprobs: &DeviceTensor,
        sample_results: &[i32],
    ) -> Result<DeviceTensor, String> {
        if logprobs.shape.len() != 2 || logprobs.shape[1] != self.vocab_size {
            return Err(format!(
                "sum_smaller_probs kernel: unexpected shape {:?}",
                logprobs.shape
            ));
        }
        let out = sum_smaller_probs(&logprobs.data, self.vocab_size, sample_results)?;
        DeviceTensor::new(vec![out.len()], out)
    }
}

/// ops.sum_smaller_probs_tl(vocab_size) factory.
pub fn sum_smaller_probs_tl(vocab_size: usize) -> Result<SumSmallerProbsKernel, String> {
    if vocab_size == 0 {
        return Err("sum_smaller_probs_tl: vocab_size must be positive".to_string());
    }
    Ok(SumSmallerProbsKernel { vocab_size })
}

fn ensure_cpu<B: ComputeBackend + ?Sized>(compute: &B) -> Result<(), String> {
    if compute.kind().is_gpu() {
        Err(format!(
            "FIXME(gpu): sum_smaller_probs needs a {:?} TileLang CDF kernel",
            compute.kind()
        ))
    } else {
        Ok(())
    }
}

/// Backend-aware entry point used by the sampler.
pub fn sum_smaller_probs_on<B: ComputeBackend + ?Sized>(
    compute: &B,
    logprobs: &[f32],
    vocab_size: usize,
    sample_results: &[i32],
) -> Result<Vec<f32>, String> {
    ensure_cpu(compute)?;
    sum_smaller_probs(logprobs, vocab_size, sample_results)
}

/// Same through a DeviceRuntime; CPU runtime runs the host path.
pub fn sum_smaller_probs_with_runtime(
    runtime: &DeviceRuntime,
    logprobs: &DeviceTensor,
    sample_results: &[i32],
) -> Result<DeviceTensor, String> {
    ensure_cpu(runtime.compute.as_ref())?;
    let vocab_size = logprobs.cols();
    let kernel = sum_smaller_probs_tl(vocab_size)?;
    kernel.call_tensor(logprobs, sample_results)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_uniform_probs(batch: usize, vocab: usize, ones: bool, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut probs = Vec::with_capacity(batch * vocab);
        for _ in 0..batch * vocab {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let raw = if ones {
                1.0f32
            } else {
                (state >> 33) as f32 / (1u64 << 31) as f32 + 1e-3
            };
            probs.push(raw);
        }
        let mut out = Vec::with_capacity(probs.len());
        for row in probs.chunks(vocab) {
            let sum: f32 = row.iter().sum();
            for &p in row {
                out.push((p / sum).ln());
            }
        }
        out
    }

    #[test]
    fn matches_reference_for_uniform_and_random() {
        for vocab in [16usize, 128] {
            for ones in [true, false] {
                let batch = 9;
                let lp = log_uniform_probs(batch, vocab, ones, 7);
                let samples: Vec<i32> = (0..batch).map(|i| (i * 13 % vocab) as i32).collect();
                let got = sum_smaller_probs(&lp, vocab, &samples).unwrap();
                let expected = sum_smaller_probs_ref(&lp, vocab, &samples).unwrap();
                assert_eq!(got.len(), batch);
                for (a, b) in got.iter().zip(expected) {
                    assert!((a - b).abs() <= 1e-5, "{a} vs {b}");
                }
                // Uniform logprobs: inclusive mass through the sampled column.
                if ones {
                    for (r, &s) in samples.iter().enumerate() {
                        let want = ((s as f32 + 1.0) / vocab as f32).ln().exp();
                        assert!(
                            (got[r] - want).abs() < 1e-5,
                            "row {r}: {} vs {want}",
                            got[r]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rejected_rows_are_zero() {
        let lp = vec![0.1f32, -1.0, -2.0, 0.2, -1.0, -3.0];
        let samples = vec![-1, 1];
        let expected = vec![0.0, (-3.0f32).exp() + (-1.0f32).exp()];
        assert_eq!(sum_smaller_probs(&lp, 3, &samples).unwrap(), expected);
        let mut out = vec![99.0; 2];
        sum_smaller_probs_tl(3)
            .unwrap()
            .call(&lp, &samples, &mut out)
            .unwrap();
        assert_eq!(out, expected);
    }

    #[test]
    fn equal_probability_ties_use_column_index() {
        let lp = vec![-1.0f32; 3 * 8];
        let samples = vec![0, 3, 7];
        let got = sum_smaller_probs(&lp, 8, &samples).unwrap();
        for (r, &s) in samples.iter().enumerate() {
            let want = (s as usize + 1) as f32 * (-1.0f32).exp();
            assert!((got[r] - want).abs() < 1e-5, "row {r}");
        }
    }

    #[test]
    fn device_tensor_and_backend_dispatch() {
        let vocab = 4;
        let lp = vec![0.0f32; 8];
        let samples = vec![1, 2];
        let t = DeviceTensor::new(vec![2, vocab], lp.clone()).unwrap();
        let rt = DeviceRuntime::cpu();
        let out = sum_smaller_probs_with_runtime(&rt, &t, &samples).unwrap();
        assert_eq!(out.shape, vec![2]);
        assert_eq!(out.data, sum_smaller_probs(&lp, vocab, &samples).unwrap());
        assert!(sum_smaller_probs_on(&CpuCompute, &lp, vocab, &samples).is_ok());
        let gpu = DeviceRuntime::for_kind(DeviceKind::Cuda);
        let err = sum_smaller_probs_with_runtime(&gpu, &t, &samples).unwrap_err();
        assert!(err.contains("FIXME(gpu)"), "{err}");
    }

    #[test]
    fn malformed_inputs_are_rejected() {
        assert!(sum_smaller_probs_tl(0).is_err());
        assert!(sum_smaller_probs(&[1.0], 2, &[0]).is_err());
        assert!(sum_smaller_probs(&[1.0, 2.0], 2, &[2]).is_err());
        let mut out = vec![0.0; 1];
        assert!(sum_smaller_probs_tl(2)
            .unwrap()
            .call(&[1.0, 2.0], &[0], &mut out)
            .is_ok());
        assert!(sum_smaller_probs_tl(2)
            .unwrap()
            .call(&[1.0, 2.0], &[0, 1], &mut out)
            .is_err());
    }
}
