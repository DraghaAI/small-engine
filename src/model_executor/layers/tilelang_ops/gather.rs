//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/gather.py
//!
//! Row gather x[index] with zero-filled out-of-range rows. The Python kernel
//! views rows as int8 bytes and supports strided (but row-dense) inputs; the
//! host port is generic over Copy + Default elements, with an explicit source
//! row stride. An optional caller-owned output buffer is filled in place.
//! FIXME(gpu): gather_tl (byte-level vectorized gather, PDL, non-contiguous row
//! renorm) is not implemented; accelerator backends return a typed error.

use crate::device::{ComputeBackend, DeviceRuntime, DeviceTensor};

/// _flat_dense_int8: validate/normalize a row-dense 2D layout.
pub fn flat_dense_shape(
    shape: &[usize],
    stride0: usize,
    src_len: usize,
) -> Result<(usize, usize, usize), String> {
    if shape.is_empty() {
        return Err("gather: x must have at least one dimension".to_string());
    }
    let rows = shape[0];
    let width: usize = shape[1..].iter().product();
    if width == 0 || stride0 < width {
        return Err("gather: row stride must cover a dense row".to_string());
    }
    if src_len < rows.saturating_sub(1) * stride0 + width {
        return Err("gather: source buffer too small for its shape/stride".to_string());
    }
    Ok((rows, width, stride0))
}

/// gather(x, index, out): y[i] = x[index[i]] if 0 <= index[i] < n else zero.
pub fn gather<T: Copy + Default>(
    x: &[T],
    rows: usize,
    width: usize,
    stride0: usize,
    index: &[i32],
    out: Option<&mut [T]>,
) -> Result<Vec<T>, String> {
    flat_dense_shape(&[rows, width], stride0, x.len())?;
    if out
        .as_deref()
        .map_or(false, |o| o.len() != index.len() * width)
    {
        return Err("gather: out shape mismatch".to_string());
    }
    let mut owned = out.map_or_else(|| vec![T::default(); index.len() * width], |o| o.to_vec());
    for (i, &raw) in index.iter().enumerate() {
        let dst = &mut owned[i * width..(i + 1) * width];
        if raw >= 0 && (raw as usize) < rows {
            let src = &x[raw as usize * stride0..raw as usize * stride0 + width];
            dst.copy_from_slice(src);
        } else {
            dst.fill(T::default());
        }
    }
    Ok(owned)
}

/// gather_into: fill a caller-provided buffer (no allocation).
pub fn gather_into<T: Copy + Default>(
    x: &[T],
    rows: usize,
    width: usize,
    stride0: usize,
    index: &[i32],
    out: &mut [T],
) -> Result<(), String> {
    if out.len() != index.len() * width {
        return Err("gather_into: out shape mismatch".to_string());
    }
    let filled = gather(x, rows, width, stride0, index, None)?;
    out.copy_from_slice(&filled);
    Ok(())
}

/// Standalone PyTorch-style reference (no kernel, no strides).
pub fn gather_ref<T: Copy + Default>(
    x: &[T],
    rows: usize,
    width: usize,
    index: &[i32],
) -> Result<Vec<T>, String> {
    gather(x, rows, width, width, index, None)
}

/// Typed stand-in for ops.gather_tl(row_bytes, x_dtype, index_dtype, stride0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherKernel {
    pub row_width: usize,
    pub elem_size: usize,
    pub index_dtype: &'static str,
    pub stride0: usize,
}

impl GatherKernel {
    pub fn call_f32(
        &self,
        x: &[f32],
        rows: usize,
        index: &[i32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if self.row_width * self.elem_size != self.row_width * 4 {
            return Err("gather kernel: element size mismatch".to_string());
        }
        gather_into(x, rows, self.row_width, self.stride0, index, out)
    }
}

pub fn gather_tl(
    row_width: usize,
    elem_size: usize,
    index_dtype: &str,
    stride0: usize,
) -> Result<GatherKernel, String> {
    if index_dtype != "int32" && index_dtype != "int64" {
        return Err(format!(
            "gather_tl: unsupported index dtype {}",
            index_dtype
        ));
    }
    Ok(GatherKernel {
        row_width,
        elem_size,
        index_dtype: if index_dtype == "int32" {
            "int32"
        } else {
            "int64"
        },
        stride0,
    })
}

/// DeviceTensor entry point (f32 carrier, 2D shape [n, d]).
pub fn gather_tensor(
    x: &DeviceTensor,
    index: &[i32],
    out: Option<&mut [f32]>,
) -> Result<Vec<f32>, String> {
    if x.shape.len() != 2 {
        return Err("gather_tensor: x must be 2D".to_string());
    }
    gather(&x.data, x.shape[0], x.shape[1], x.shape[1], index, out)
}

fn ensure_cpu<B: ComputeBackend + ?Sized>(compute: &B) -> Result<(), String> {
    if compute.kind().is_gpu() {
        Err(format!(
            "FIXME(gpu): gather needs a {:?} TileLang kernel",
            compute.kind()
        ))
    } else {
        Ok(())
    }
}

pub fn gather_on<B: ComputeBackend + ?Sized>(
    compute: &B,
    x: &[f32],
    rows: usize,
    width: usize,
    stride0: usize,
    index: &[i32],
    out: Option<&mut [f32]>,
) -> Result<Vec<f32>, String> {
    ensure_cpu(compute)?;
    gather(x, rows, width, stride0, index, out)
}

pub fn gather_with_runtime(
    runtime: &DeviceRuntime,
    x: &[f32],
    rows: usize,
    width: usize,
    stride0: usize,
    index: &[i32],
    out: Option<&mut [f32]>,
) -> Result<Vec<f32>, String> {
    ensure_cpu(runtime.compute.as_ref())?;
    gather(x, rows, width, stride0, index, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{CpuCompute, DeviceKind};

    #[test]
    fn gathers_valid_and_out_of_range_rows() {
        let rows = 5usize;
        let width = 3usize;
        let x: Vec<i32> = (0..(rows * width) as i32).collect();
        let index = vec![4, -1, 0, 5, 2];
        let got = gather(&x, rows, width, width, &index, None).unwrap();
        assert_eq!(got, vec![12, 13, 14, 0, 0, 0, 0, 1, 2, 0, 0, 0, 6, 7, 8]);
        assert_eq!(got, gather_ref(&x, rows, width, &index).unwrap());
    }

    #[test]
    fn strided_source_and_caller_output() {
        let (rows, width, stride0) = (3usize, 2usize, 5usize);
        let mut x = vec![0i32; rows * stride0];
        for r in 0..rows {
            x[r * stride0..r * stride0 + width].copy_from_slice(&[10 + r as i32, 20 + r as i32]);
        }
        let mut out = vec![-1i32; 8];
        gather_into(&x, rows, width, stride0, &[2, -1, 0, 1], &mut out).unwrap();
        assert_eq!(out, vec![12, 22, 0, 0, 10, 20, 11, 21]);
        assert_eq!(
            flat_dense_shape(&[rows, width], stride0, x.len()).unwrap(),
            (rows, width, stride0)
        );
    }

    #[test]
    fn empty_index_and_tensor_bridge() {
        let t = DeviceTensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(gather_tensor(&t, &[], None).unwrap().is_empty());
        assert_eq!(gather_tensor(&t, &[1], None).unwrap(), vec![3.0, 4.0]);
        let kernel = gather_tl(2, 4, "int32", 2).unwrap();
        let mut out = vec![0.0; 4];
        kernel.call_f32(&t.data, 2, &[1, 0], &mut out).unwrap();
        assert_eq!(out, vec![3.0, 4.0, 1.0, 2.0]);
        assert!(gather_tl(2, 4, "fp8", 2).is_err());
    }

    #[test]
    fn invalid_shapes_and_backend_dispatch() {
        let x = vec![1.0f32; 6];
        assert!(gather(&x, 2, 3, 2, &[0], None).is_err());
        let mut small = vec![0.0; 1];
        assert!(gather_into(&x, 2, 3, 3, &[0], &mut small).is_err());
        assert!(gather_on(&CpuCompute, &x, 2, 3, 3, &[1], None).is_ok());
        let rt = DeviceRuntime::for_kind(DeviceKind::Cuda);
        assert!(gather_with_runtime(&rt, &x, 2, 3, 3, &[1], None)
            .unwrap_err()
            .contains("FIXME(gpu)"));
    }
}
