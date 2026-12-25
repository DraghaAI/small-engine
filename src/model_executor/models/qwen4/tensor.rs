//! Checked, row-major tensor operations shared by the CPU model and tests.
//!
//! BF16 checkpoints are decoded into FP32 at the execution boundary; recurrent
//! state remains FP32. Gated normalization explicitly models the intermediate
//! BF16 rounding required by Qwen4. No dimension is inferred from another
//! tensor: the model configuration is checked independently for every load.

use crate::dtype::f32_to_bf16;
use crate::hugging_face::weights::{RawTensor, TensorFp32};

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, String> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| "tensor dimensions overflow".to_string())?;
        if rows == 0 || cols == 0 || data.len() != expected {
            return Err(format!(
                "tensor [{rows},{cols}] requires {expected} finite-sized values, got {}",
                data.len()
            ));
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err("tensor contains non-finite values".into());
        }
        Ok(Self { rows, cols, data })
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn from_hf(raw: RawTensor, expected_cols: usize) -> Result<Self, String> {
        if raw.dtype != "BF16" {
            return Err(format!("dense tensor has dtype {}, expected BF16", raw.dtype));
        }
        if raw.shape.as_slice() != [expected_cols] && raw.shape.as_slice() != [1, expected_cols] {
            return Err(format!(
                "dense tensor shape {:?}, expected [{expected_cols}] or [1,{expected_cols}]", raw.shape
            ));
        }
        if raw.data.len() != expected_cols * 2 {
            return Err("truncated BF16 vector".into());
        }
        let data = raw.data.chunks_exact(2)
            .map(|v| crate::dtype::bf16_to_f32(u16::from_le_bytes([v[0], v[1]])))
            .collect();
        Self::new(1, expected_cols, data)
    }

    pub fn from_hf_matrix(raw: RawTensor, expected: [usize; 2]) -> Result<Self, String> {
        if raw.dtype != "BF16" {
            return Err(format!("matrix has dtype {}, expected BF16", raw.dtype));
        }
        if raw.shape != expected {
            return Err(format!("matrix shape {:?}, expected {expected:?}", raw.shape));
        }
        if raw.data.len() != expected[0] * expected[1] * 2 {
            return Err("truncated BF16 matrix".into());
        }
        let data = raw.data.chunks_exact(2)
            .map(|v| crate::dtype::bf16_to_f32(u16::from_le_bytes([v[0], v[1]])))
            .collect();
        Self::new(expected[0], expected[1], data)
    }

    pub fn from_hf_conv(raw: RawTensor, channels: usize, taps: usize) -> Result<Self, String> {
        if raw.dtype != "BF16" || raw.shape != [channels, 1, taps] {
            return Err(format!(
                "causal depthwise convolution must be BF16 [{channels},1,{taps}], got {:?} {}",
                raw.shape, raw.dtype
            ));
        }
        if raw.data.len() != channels * taps * 2 {
            return Err("truncated BF16 convolution tensor".into());
        }
        let values = raw.data.chunks_exact(2)
            .map(|v| crate::dtype::bf16_to_f32(u16::from_le_bytes([v[0], v[1]])))
            .collect();
        Self::new(channels, taps, values)
    }

    pub fn from_tensor_fp32(t: TensorFp32, expected: [usize; 2]) -> Result<Self, String> {
        if t.shape != expected {
            return Err(format!("matrix shape {:?}, expected {expected:?}", t.shape));
        }
        Self::new(expected[0], expected[1], t.data)
    }

    pub fn row(&self, row: usize) -> &[f32] {
        &self.data[row * self.cols..(row + 1) * self.cols]
    }

    pub fn row_mut(&mut self, row: usize) -> &mut [f32] {
        &mut self.data[row * self.cols..(row + 1) * self.cols]
    }

    pub fn vertical_concat(tensors: &[&Self]) -> Result<Self, String> {
        let first = tensors.first().ok_or("cannot concatenate no tensors")?;
        if tensors.iter().any(|t| t.cols != first.cols) {
            return Err("vertical concatenation requires identical widths".into());
        }
        let rows = tensors.iter().try_fold(0usize, |sum, t| sum.checked_add(t.rows))
            .ok_or("concatenated rows overflow")?;
        let mut data = Vec::with_capacity(rows * first.cols);
        for t in tensors { data.extend_from_slice(&t.data); }
        Self::new(rows, first.cols, data)
    }

    /// `[T,K] × [N,K]^T` matrix product. Every row reduces in FP32 in input order.
    pub fn linear(&self, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        if input.len() != rows * self.cols {
            return Err(format!(
                "matrix [{},{}] cannot consume [{};{rows}]",
                self.rows, self.cols, input.len()
            ));
        }
        let mut out = vec![0.0; rows * self.rows];
        for token in 0..rows {
            let x = &input[token * self.cols..(token + 1) * self.cols];
            let target = &mut out[token * self.rows..(token + 1) * self.rows];
            for (to, weight) in target.iter_mut().zip(self.data.chunks_exact(self.cols)) {
                *to = dot(x, weight);
            }
        }
        Ok(out)
    }

    pub fn linear_vec(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        self.linear(input, 1)
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&a, &b)| a * b).sum()
}

/// BF16 round-trip used at module storage and precision-contract boundaries.
#[inline]
pub fn bf16(value: f32) -> f32 {
    crate::dtype::bf16_to_f32(f32_to_bf16(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_shape_and_reduction_order() {
        let m = Tensor::new(2, 2, vec![1., 2., 3., 4.]).unwrap();
        assert_eq!(m.linear(&[2., -1.], 1).unwrap(), &[0., 2.]);
        assert!(m.linear(&[1.], 1).is_err());
        assert!(Tensor::new(2, 2, vec![0.; 3]).is_err());
    }
}