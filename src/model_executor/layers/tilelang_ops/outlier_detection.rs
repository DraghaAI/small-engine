//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/cuda/outlier_detection.py
//! Public wrapper: dragha_engine/model_executor/layers/tilelang_ops/outlier_detection.py
//!
//! MAX_ABS, the 1024-element fragment / 256-thread layout and the NaN / ±max_abs
//! predicate are kept. FIXME(gpu): the TileLang JIT kernel, T.pdl_sync,
//! fragment copy, extern printf and device_assert are replaced by a
//! deterministic host scan that returns an Err instead of aborting the process.
//! fp16/bf16/fp32 inputs all become f32; noncontiguous inputs are already flat.

use std::fmt;

use crate::device::DeviceTensor;

/// MAX_ABS from the Python wrapper.
pub const MAX_ABS: f32 = 1e11;
/// BLOCK_SIZE from the CUDA prim_func.
pub const BLOCK_SIZE: usize = 1024;
/// threads=256 from the CUDA prim_func.
pub const THREADS: usize = 256;

/// Accepted input dtypes in the Python wrapper (all compare in f32 here).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F16,
    Bf16,
    F32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutlierReason {
    Nan,
    LessThanOrEqualNegMax,
    GreaterThanOrEqualMax,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outlier {
    pub offset: usize,
    pub value: f32,
    pub reason: OutlierReason,
}

/// Rust equivalent of the CUDA printf + device_assert failure.
#[derive(Clone, Debug, PartialEq)]
pub struct OutlierError {
    pub id: i64,
    pub outlier: Outlier,
}

impl fmt::Display for OutlierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Python printf uses %.9g; Rust's {:.9} is fixed-point. Only the id,
        // value and offset fields are parity-relevant in the host port.
        write!(
            f,
            "outlier detected: id={}, value={:.9}, offset={}
",
            self.id, self.outlier.value, self.outlier.offset
        )
    }
}

impl std::error::Error for OutlierError {}

/// Host scan equivalent of the kernel predicate: isnan(v) or v <= -max_abs
/// or v >= max_abs. Returns the first offending element, if any.
pub fn first_outlier(data: &[f32], max_abs: f32) -> Option<Outlier> {
    data.iter().enumerate().find_map(|(offset, &value)| {
        let reason = if value.is_nan() {
            Some(OutlierReason::Nan)
        } else if value <= -max_abs {
            Some(OutlierReason::LessThanOrEqualNegMax)
        } else if value >= max_abs {
            Some(OutlierReason::GreaterThanOrEqualMax)
        } else {
            None
        };
        reason.map(|reason| Outlier {
            offset,
            value,
            reason,
        })
    })
}

/// Typed stand-in for the JIT-compiled kernel returned by
/// ops.detect_outlier_and_abort_tl(dtype, max_abs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectOutlierKernel {
    pub dtype: DType,
    pub max_abs: f32,
}

impl DetectOutlierKernel {
    /// Equivalent of kernel(flat_data, id). Empty input is a no-op.
    pub fn call(&self, data: &[f32], id: i64) -> Result<(), OutlierError> {
        if data.is_empty() {
            return Ok(());
        }
        match first_outlier(data, self.max_abs) {
            Some(outlier) => Err(OutlierError { id, outlier }),
            None => Ok(()),
        }
    }

    /// Same over a crate::device tensor (f32 stand-in for CUDA storage).
    pub fn call_tensor(&self, data: &DeviceTensor, id: i64) -> Result<(), OutlierError> {
        self.call(&data.data, id)
    }
}

/// detect_outlier_and_abort_tl(dtype, max_abs) factory. dtype is accepted for
/// API parity; FIXME(gpu) the CPU scan always compares in f32.
pub fn detect_outlier_and_abort_tl(_dtype: DType, max_abs: f32) -> DetectOutlierKernel {
    DetectOutlierKernel {
        dtype: DType::F32,
        max_abs,
    }
}

/// Wrapper detect_outlier_and_abort(data, id=0) with MAX_ABS.
pub fn detect_outlier_and_abort(data: &[f32], id: i64) -> Result<(), OutlierError> {
    detect_outlier_and_abort_tl(DType::F32, MAX_ABS).call(data, id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input_is_a_noop() {
        assert!(detect_outlier_and_abort(&[], 0).is_ok());
    }

    #[test]
    fn ordinary_values_pass() {
        assert!(detect_outlier_and_abort(&[0.0, -1.0, MAX_ABS * 0.5, -MAX_ABS * 0.5], 1).is_ok());
    }

    #[test]
    fn nan_is_reported_with_offset() {
        let err = detect_outlier_and_abort(&[1.0, 2.0, f32::NAN], 7).unwrap_err();
        assert_eq!(err.id, 7);
        assert_eq!(err.outlier.offset, 2);
        assert_eq!(err.outlier.reason, OutlierReason::Nan);
        assert!(err.to_string().contains("id=7"));
        assert!(err.to_string().contains("offset=2"));
    }

    #[test]
    fn infinities_and_boundaries_are_outliers() {
        for v in [f32::INFINITY, f32::NEG_INFINITY, MAX_ABS, -MAX_ABS] {
            let o = first_outlier(&[v], MAX_ABS).unwrap();
            assert_eq!(o.offset, 0);
            assert!(matches!(
                o.reason,
                OutlierReason::GreaterThanOrEqualMax | OutlierReason::LessThanOrEqualNegMax
            ));
        }
        // Just inside the bound is fine (use a representable value).
        assert!(first_outlier(&[MAX_ABS * 0.999], MAX_ABS).is_none());
    }

    #[test]
    fn custom_max_abs_and_tensor_input() {
        let k = detect_outlier_and_abort_tl(DType::Bf16, 2.0);
        assert_eq!(k.dtype, DType::F32); // CPU stand-in compares in f32
        assert!(k.call(&[1.0, -1.5], 0).is_ok());
        let t = DeviceTensor::from_vec(vec![0.5, 3.0]);
        let err = k.call_tensor(&t, 11).unwrap_err();
        assert_eq!(err.outlier.offset, 1);
        assert_eq!(err.id, 11);
    }

    #[test]
    fn block_and_thread_constants_match_kernel() {
        assert_eq!(BLOCK_SIZE, 1024);
        assert_eq!(THREADS, 256);
    }
}
