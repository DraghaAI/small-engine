//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/norm.py
//!
//! Typed CPU wrappers for the `norm` / `norm_ref` RMSNorm entry points. The
//! numerical path reuses `layernorm::RMSNorm`, and FP8 scale metadata is
//! expressed with `fused_transform::CastArgs` plus `store_kv_cache` scale
//! formats. CPU tensors stay `f32`, so the wrapper exposes the normalized
//! output and logical scale values rather than device FP8/packed-byte tensors.
//!
//! FIXME(gpu): `norm_tl`, `norm_on` and `norm_with_runtime` cannot execute the
//! TileLang kernel, its vectorized/non-contiguous strides, TMA-aligned scale
//! stores, packed UE8M0 writes or the extra `mega_moe` shared-scale scatter.
//! Accelerator backends return a typed error instead of a device result.

use serde_json::json;

use crate::attrdict::AttrDict;
use crate::device::{ComputeBackend, DeviceRuntime};
use crate::model_executor::layers::layernorm::RMSNorm;

use super::fused_transform::{
    e4m3_decode, fused_norm_rope_hadamard_cast_store_kvcache, CastArgs, NormArgs,
};
use super::store_kv_cache::{
    QuantizedDtype as QuantizedFormat, ScaleFormat as ScaleFactorFormat,
};

/// Upstream `norm(eps=1e-6)` default.
pub const DEFAULT_EPS: f32 = 1e-6;
/// Upstream `norm(out_scale=1.0)` default.
pub const DEFAULT_OUT_SCALE: f32 = 1.0;
/// Upstream `ops.norm_tl` factory name.
pub const FACTORY: &str = "norm_tl";

/// Weight, epsilon and output scale collapsed into one typed call argument.
#[derive(Clone, Debug, PartialEq)]
pub struct NormSpec {
    /// Per-channel weight (`weight.shape == (d,)`).
    pub weight: Vec<f32>,
    /// Variance epsilon added inside the square root.
    pub eps: f32,
    /// Multiplier applied to the normalized output.
    pub out_scale: f32,
}

impl NormSpec {
    pub fn new(weight: Vec<f32>, eps: f32, out_scale: f32) -> Self {
        Self {
            weight,
            eps,
            out_scale,
        }
    }

    /// Python defaults: ones weight, `eps=1e-6`, `out_scale=1.0`.
    pub fn with_defaults(hidden_size: usize) -> Self {
        Self::new(vec![1.0; hidden_size], DEFAULT_EPS, DEFAULT_OUT_SCALE)
    }

    /// Reuse the fused-transform norm arguments (`weight`, `eps`).
    pub fn from_fused(args: &NormArgs, out_scale: f32) -> Self {
        Self::new(args.weight.clone(), args.eps, out_scale)
    }

    fn validate(&self, hidden: usize) -> Result<(), String> {
        if self.weight.len() != hidden {
            return Err(format!(
                "norm: weight shape must be ({hidden},), got {}",
                self.weight.len()
            ));
        }
        if !self.eps.is_finite() || self.eps < 0.0 {
            return Err(format!(
                "norm: eps must be finite and >= 0, got {}",
                self.eps
            ));
        }
        if !self.out_scale.is_finite() {
            return Err(format!(
                "norm: out_scale must be finite, got {}",
                self.out_scale
            ));
        }
        Ok(())
    }
}

/// Logical scale-factor memory layout chosen by the upstream flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SfLayout {
    RowMajor,
    ColumnMajorTma,
}

impl SfLayout {
    pub fn as_str(self) -> &'static str {
        match self {
            SfLayout::RowMajor => "row_major",
            SfLayout::ColumnMajorTma => "col_major_tma",
        }
    }
}

/// Extra scale-factor output layout (`extra_sf_layout`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtraSfLayout {
    MegaMoe,
}

impl ExtraSfLayout {
    pub fn as_str(self) -> &'static str {
        match self {
            ExtraSfLayout::MegaMoe => "mega_moe",
        }
    }
}

/// Shape, stride and format metadata for `sf_out` returned by the FP8 path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaleFactorMetadata {
    /// `float32` scales unless the scales are packed UE8M0 bytes.
    pub format: ScaleFactorFormat,
    pub layout: SfLayout,
    pub packed: bool,
    /// CPU exposes one byte per scale; device packs into `PLATFORM.fp8_sf_type`.
    pub pack_factor: usize,
    pub num_per_channels: usize,
    pub round_sf: bool,
    /// Canonical 3-D `[B, M, d_scale_or_packs]` view.
    pub logical_shape: Vec<usize>,
    /// Strides of the logical view, in storage elements.
    pub logical_strides: Vec<usize>,
    /// Storage shape before an optional column-major transpose/pad.
    pub storage_shape: Vec<usize>,
    /// Shape returned to the caller (batch dropped for 2-D inputs).
    pub returned_shape: Vec<usize>,
}

/// Metadata for `extra_sf_out` (mega-moe shared acts scale factors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtraScaleFactorMetadata {
    pub layout: ExtraSfLayout,
    pub block_m: usize,
    /// Padded number of rows in the underlying buffer.
    pub rows: usize,
    /// Upstream `extra_sf_out.shape`, normally `[M, d / 128]`.
    pub shape: Vec<usize>,
    /// Upstream M-major strides, normally `[1, rows]`.
    pub strides: Vec<usize>,
}

/// FP8 output form: `fmt="e4m3"` plus every scale-factor layout switch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fp8OutputForm {
    /// `num_per_channels` (scale granularity); must be non-zero with FP8.
    pub num_per_channels: usize,
    /// TMA-aligned column-major scale storage.
    pub use_tma_aligned_col_major_sf: bool,
    /// Round scale factors to UE8M0 exponents.
    pub round_sf: bool,
    /// Pack UE8M0 scales into `PLATFORM.fp8_sf_type` on device.
    pub use_packed_ue8m0: bool,
    /// Also return the pre-cast normalized output.
    pub return_bf16: bool,
    /// Caller supplies `out` / `(out, sf_out)` buffers.
    pub use_out_buffers: bool,
    /// Optional extra shared-scale layout.
    pub extra_sf_layout: Option<ExtraSfLayout>,
    /// `extra_sf_block_m`; zero when no extra scale output is requested.
    pub extra_sf_block_m: usize,
    /// Logical bytes per packed scale on this CPU port (always 1).
    pub pack_factor: usize,
}

impl Fp8OutputForm {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_per_channels: usize,
        use_tma_aligned_col_major_sf: bool,
        round_sf: bool,
        use_packed_ue8m0: bool,
        return_bf16: bool,
        use_out_buffers: bool,
        extra_sf_layout: Option<ExtraSfLayout>,
        extra_sf_block_m: usize,
    ) -> Self {
        Self {
            num_per_channels,
            use_tma_aligned_col_major_sf,
            round_sf,
            use_packed_ue8m0,
            return_bf16,
            use_out_buffers,
            extra_sf_layout,
            extra_sf_block_m,
            pack_factor: 1,
        }
    }

    /// Production layout: rounded packed UE8M0 scales in column-major order.
    pub fn production(num_per_channels: usize) -> Self {
        Self::new(num_per_channels, true, true, true, false, false, None, 0)
    }

    fn validate_static(&self) -> Result<(), String> {
        if self.num_per_channels == 0 {
            return Err("norm: num_per_channels must be non-zero for FP8".to_string());
        }
        if self.use_packed_ue8m0 && !self.round_sf {
            return Err("norm: use_packed_ue8m0 requires round_sf".to_string());
        }
        if self.pack_factor == 0 {
            return Err("norm: pack_factor must be non-zero".to_string());
        }
        if self.extra_sf_layout.is_some() && !(self.round_sf && self.num_per_channels == 32) {
            return Err(
                "norm: extra_sf_layout requires round_sf and num_per_channels=32".to_string(),
            );
        }
        if self.extra_sf_block_m > 0 && self.extra_sf_layout.is_none() {
            return Err("norm: extra_sf_block_m requires extra_sf_layout".to_string());
        }
        Ok(())
    }

    fn validate_shape(&self, shape: &[usize]) -> Result<ShapeInfo, String> {
        self.validate_static()?;
        let info = shape_info(shape)?;
        if info.hidden % self.num_per_channels != 0 {
            return Err(format!(
                "norm: hidden_size {} is not divisible by num_per_channels {}",
                info.hidden, self.num_per_channels
            ));
        }
        let d_scale = info.hidden / self.num_per_channels;
        if self.use_packed_ue8m0
            && !self.use_tma_aligned_col_major_sf
            && d_scale % self.pack_factor != 0
        {
            return Err(
                "norm: row-major packed sf requires d_scale % pack_factor == 0".to_string(),
            );
        }
        if self.extra_sf_block_m > 0 && (info.xdim != 2 || info.hidden % 128 != 0) {
            return Err("norm: extra_sf_out requires 2-D x and hidden_size % 128 == 0".to_string());
        }
        Ok(info)
    }

    /// Scale bytes used by the fused-transform quantizer. Rounded non-packed
    /// scales are represented as UE8M0 bytes, then decoded into `f32` for the
    /// CPU result; metadata still reports the upstream `float32` storage.
    fn cast_sf_format(&self) -> ScaleFactorFormat {
        if self.round_sf || self.use_packed_ue8m0 {
            ScaleFactorFormat::Ue8m0
        } else {
            ScaleFactorFormat::Fp32
        }
    }

    fn cast_args(&self) -> CastArgs {
        CastArgs::new(
            QuantizedFormat::E4M3,
            self.num_per_channels,
            self.round_sf,
            self.cast_sf_format(),
            false,
        )
    }

    fn scale_metadata(&self, shape: &[usize]) -> Result<ScaleFactorMetadata, String> {
        let info = self.validate_shape(shape)?;
        let d_scale = info.hidden / self.num_per_channels;
        let groups = d_scale.div_ceil(self.pack_factor);
        let (logical_shape, logical_strides, storage_shape) = if self.use_tma_aligned_col_major_sf {
            let m_pad = align_up(info.seqlen, 4);
            if self.use_packed_ue8m0 {
                (
                    vec![info.batch, info.seqlen, groups],
                    vec![groups * m_pad, 1, m_pad],
                    vec![info.batch, groups, m_pad],
                )
            } else {
                (
                    vec![info.batch, info.seqlen, d_scale],
                    vec![d_scale * m_pad, 1, m_pad],
                    vec![info.batch, d_scale, m_pad],
                )
            }
        } else {
            let width = if self.use_packed_ue8m0 {
                groups
            } else {
                d_scale
            };
            (
                vec![info.batch, info.seqlen, width],
                vec![info.seqlen * width, width, 1],
                vec![info.batch, info.seqlen, width],
            )
        };
        let returned_shape = if info.xdim == 2 {
            logical_shape[1..].to_vec()
        } else {
            logical_shape.clone()
        };
        Ok(ScaleFactorMetadata {
            format: if self.use_packed_ue8m0 {
                ScaleFactorFormat::Ue8m0
            } else {
                ScaleFactorFormat::Fp32
            },
            layout: if self.use_tma_aligned_col_major_sf {
                SfLayout::ColumnMajorTma
            } else {
                SfLayout::RowMajor
            },
            packed: self.use_packed_ue8m0,
            pack_factor: self.pack_factor,
            num_per_channels: self.num_per_channels,
            round_sf: self.round_sf,
            logical_shape,
            logical_strides,
            storage_shape,
            returned_shape,
        })
    }

    fn extra_sf_metadata(
        &self,
        shape: &[usize],
    ) -> Result<Option<ExtraScaleFactorMetadata>, String> {
        if self.extra_sf_block_m == 0 {
            return Ok(None);
        }
        let info = self.validate_shape(shape)?;
        let aligned_block_m = align_up(self.extra_sf_block_m, 128);
        let rows = info.seqlen.div_ceil(self.extra_sf_block_m) * aligned_block_m;
        Ok(Some(ExtraScaleFactorMetadata {
            layout: self.extra_sf_layout.expect("validated above"),
            block_m: self.extra_sf_block_m,
            rows,
            shape: vec![info.seqlen, info.hidden / 128],
            strides: vec![1, rows],
        }))
    }
}

/// Result shape of `norm` / `(out, sf)` / `(result, out_bf16)` /
/// `(result, residual_out)` unpacked into named fields.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NormOutput {
    /// Normalized output, before any FP8 cast (the upstream `out` / `out_origin`).
    pub out: Vec<f32>,
    /// `x + residual`, present when a residual was passed.
    pub residual_out: Option<Vec<f32>>,
    /// Pre-cast output requested by `return_bf16`.
    pub bf16_out: Option<Vec<f32>>,
    /// E4M3FN bytes produced by the FP8 form.
    pub quantized: Option<Vec<u8>>,
    /// Logical scale values (packed UE8M0 bytes are decoded to `f32`).
    pub scales: Option<Vec<f32>>,
    pub scale_meta: Option<ScaleFactorMetadata>,
    pub extra_sf: Option<ExtraScaleFactorMetadata>,
    pub out_form: OutputForm,
}

/// Caller-owned output buffers, mirroring `out` / `sf_out`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NormBuffers {
    pub out: Option<Vec<f32>>,
    pub bf16_out: Option<Vec<f32>>,
    pub residual_out: Option<Vec<f32>>,
    /// Logical scale values; packed bytes stay in [`NormOutput::quantized`].
    pub scales: Option<Vec<f32>>,
}

/// Output form selected by the Python `fmt` / scale / `return_bf16` flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputForm {
    /// `fmt == ""`: normalized output in the input dtype (here `f32`).
    Direct {
        return_bf16: bool,
        use_out_buffers: bool,
    },
    /// `fmt == "e4m3"` with scale-factor layout switches.
    Fp8(Fp8OutputForm),
}

impl Default for OutputForm {
    fn default() -> Self {
        Self::direct()
    }
}

impl OutputForm {
    pub fn direct() -> Self {
        Self::Direct {
            return_bf16: false,
            use_out_buffers: false,
        }
    }

    pub fn fp8(form: Fp8OutputForm) -> Self {
        Self::Fp8(form)
    }

    pub fn do_fp8_cast(&self) -> bool {
        matches!(self, Self::Fp8(_))
    }

    pub fn return_bf16(&self) -> bool {
        match self {
            Self::Direct { return_bf16, .. } => *return_bf16,
            Self::Fp8(form) => form.return_bf16,
        }
    }

    pub fn use_out_buffers(&self) -> bool {
        match self {
            Self::Direct {
                use_out_buffers, ..
            } => *use_out_buffers,
            Self::Fp8(form) => form.use_out_buffers,
        }
    }

    /// Stable tag following the upstream `_out_form_id` convention.
    pub fn tag(&self) -> String {
        match self {
            Self::Direct { .. } => "bf16".to_string(),
            Self::Fp8(form) => {
                let mut tag = format!("npc{}", form.num_per_channels);
                if form.use_tma_aligned_col_major_sf {
                    tag.push('c');
                }
                if form.round_sf {
                    tag.push('r');
                }
                if form.use_packed_ue8m0 {
                    tag.push('p');
                }
                if form.extra_sf_block_m > 0 {
                    tag.push_str(&format!("-shared{}", form.extra_sf_block_m));
                }
                if form.return_bf16 {
                    tag.push_str("-bf16out");
                }
                if form.use_out_buffers {
                    tag.push_str("-buf");
                }
                tag
            }
        }
    }

    fn validate(&self, shape: &[usize]) -> Result<ShapeInfo, String> {
        match self {
            Self::Direct { .. } => shape_info(shape),
            Self::Fp8(form) => form.validate_shape(shape),
        }
    }

    fn scale_metadata(&self, shape: &[usize]) -> Result<Option<ScaleFactorMetadata>, String> {
        match self {
            Self::Direct { .. } => Ok(None),
            Self::Fp8(form) => Ok(Some(form.scale_metadata(shape)?)),
        }
    }

    fn extra_sf_metadata(
        &self,
        shape: &[usize],
    ) -> Result<Option<ExtraScaleFactorMetadata>, String> {
        match self {
            Self::Direct { .. } => Ok(None),
            Self::Fp8(form) => form.extra_sf_metadata(shape),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ShapeInfo {
    batch: usize,
    seqlen: usize,
    hidden: usize,
    xdim: usize,
    rows: usize,
}

fn shape_info(shape: &[usize]) -> Result<ShapeInfo, String> {
    let (batch, seqlen, hidden, xdim) = match shape {
        [m, d] => (1, *m, *d, 2),
        [b, m, d] => (*b, *m, *d, 3),
        other => return Err(format!("norm: x.ndim must be 2 or 3, got {}", other.len())),
    };
    if batch == 0 || seqlen == 0 || hidden == 0 {
        return Err("norm: x shape dimensions must be non-zero".to_string());
    }
    Ok(ShapeInfo {
        batch,
        seqlen,
        hidden,
        xdim,
        rows: batch * seqlen,
    })
}

fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) / alignment * alignment
}

fn prepare(
    x: &[f32],
    shape: &[usize],
    spec: &NormSpec,
    residual: Option<&[f32]>,
) -> Result<ShapeInfo, String> {
    let info = shape_info(shape)?;
    if x.len() != info.rows * info.hidden {
        return Err(format!(
            "norm: x length {} does not match shape {:?}",
            x.len(),
            shape
        ));
    }
    if let Some(r) = residual {
        if r.len() != x.len() {
            return Err(format!(
                "norm: residual shape must match x ({} vs {})",
                r.len(),
                x.len()
            ));
        }
    }
    spec.validate(info.hidden)?;
    Ok(info)
}

fn normalize(
    x: &[f32],
    info: ShapeInfo,
    spec: &NormSpec,
    residual: Option<&[f32]>,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let layer = RMSNorm::new(
        info.hidden,
        spec.eps,
        Some(spec.weight.clone()),
        spec.out_scale,
    );
    match residual {
        Some(r) => {
            let (out, residual_out) = layer.forward_residual(x, r);
            (out, Some(residual_out))
        }
        None => (layer.forward(x, None), None),
    }
}

fn decode_scales(bytes: &[u8], format: ScaleFactorFormat) -> Vec<f32> {
    match format {
        ScaleFactorFormat::Fp32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        ScaleFactorFormat::Ue8m0 => bytes.iter().map(|b| 2.0f32.powi(*b as i32 - 127)).collect(),
        ScaleFactorFormat::E4M3 => bytes.iter().map(|b| e4m3_decode(*b)).collect(),
    }
}

fn copy_to_buffers(result: &mut NormOutput, buffers: &mut NormBuffers) -> Result<(), String> {
    let zero_copy: Vec<f32>;
    let out_source = if result.quantized.is_some() {
        // Mirrors fused_transform's f32 carrier for encoded FP8 bytes.
        zero_copy = result
            .quantized
            .as_ref()
            .expect("quantized checked")
            .iter()
            .map(|b| *b as f32)
            .collect();
        &zero_copy
    } else {
        &result.out
    };
    let pairs: [(&mut Option<Vec<f32>>, &[f32]); 4] = [
        (&mut buffers.out, out_source),
        (
            &mut buffers.bf16_out,
            result.bf16_out.as_deref().unwrap_or(&[]),
        ),
        (
            &mut buffers.residual_out,
            result.residual_out.as_deref().unwrap_or(&[]),
        ),
        (&mut buffers.scales, result.scales.as_deref().unwrap_or(&[])),
    ];
    for (dst, src) in pairs {
        if let Some(dst) = dst {
            if dst.len() != src.len() {
                return Err(format!(
                    "norm: buffer shape mismatch ({} vs {})",
                    dst.len(),
                    src.len()
                ));
            }
            dst.copy_from_slice(src);
        }
    }
    Ok(())
}

/// CPU `norm_ref`: `x -> w * x / sqrt(E[x^2] + eps)` with optional fused
/// residual add. Returns a typed form of either `out` or `(out, residual_out)`.
pub fn norm_ref(
    x: &[f32],
    shape: &[usize],
    spec: &NormSpec,
    residual: Option<&[f32]>,
) -> Result<NormOutput, String> {
    let info = prepare(x, shape, spec, residual)?;
    let (out, residual_out) = normalize(x, info, spec, residual);
    Ok(NormOutput {
        out,
        residual_out,
        out_form: OutputForm::direct(),
        ..Default::default()
    })
}

/// CPU `norm`: normalized output plus the requested output form metadata.
/// FP8 forms also expose E4M3FN bytes and logical scale values produced by the
/// existing fused-transform quantizer.
pub fn norm(
    x: &[f32],
    shape: &[usize],
    spec: &NormSpec,
    residual: Option<&[f32]>,
    form: &OutputForm,
    mut buffers: Option<&mut NormBuffers>,
) -> Result<NormOutput, String> {
    prepare(x, shape, spec, residual)?;
    let info = form.validate(shape)?;
    let (out, residual_out) = normalize(x, info, spec, residual);
    let mut result = NormOutput {
        out,
        residual_out,
        out_form: form.clone(),
        ..Default::default()
    };

    if form.return_bf16() && !form.do_fp8_cast() {
        result.bf16_out = Some(result.out.clone());
    }

    if let OutputForm::Fp8(fp8) = form {
        let scale_format = fp8.cast_sf_format();
        // RMSNorm is linear in the weight, so folding out_scale into it keeps
        // the fused-transform quantizer bit-equivalent on the normalized value.
        let args = NormArgs::new(
            spec.weight.iter().map(|w| w * spec.out_scale).collect(),
            spec.eps,
        );
        let cast = fp8.cast_args();
        let norm_input = result.residual_out.as_deref().unwrap_or(x);
        let fused = fused_norm_rope_hadamard_cast_store_kvcache(
            norm_input,
            info.rows,
            1,
            info.hidden,
            Some(&args),
            None,
            None,
            Some(&cast),
            None,
        )?;
        result.quantized = fused.quantized;
        result.scales = Some(decode_scales(
            &fused.scales.ok_or("norm: FP8 form produced no scales")?,
            scale_format,
        ));
        result.scale_meta = form.scale_metadata(shape)?;
        result.extra_sf = form.extra_sf_metadata(shape)?;
        if fp8.return_bf16 {
            result.bf16_out = Some(result.out.clone());
        }
    }

    if let Some(buffers) = buffers.as_deref_mut() {
        copy_to_buffers(&mut result, buffers)?;
    }
    Ok(result)
}

/// Compile-time specialization of the upstream `ops.norm_tl` factory.
#[derive(Clone, Debug, PartialEq)]
pub struct NormKernelConfig {
    pub hidden_size: usize,
    pub xdim: usize,
    pub has_residual: bool,
    pub eps: f32,
    pub out_scale: f32,
    pub output_form: OutputForm,
    pub x_stride_s: usize,
    pub y_stride_s: usize,
    pub residual_stride_s: usize,
    pub residual_out_stride_s: usize,
    pub y_origin_stride_s: usize,
    pub shared_sf_block_m: usize,
}

impl NormKernelConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0 {
            return Err("norm_tl: d must be > 0".to_string());
        }
        if self.xdim != 2 && self.xdim != 3 {
            return Err("norm_tl: xdim must be 2 or 3".to_string());
        }
        if !self.eps.is_finite() || self.eps < 0.0 || !self.out_scale.is_finite() {
            return Err("norm_tl: eps/out_scale must be finite".to_string());
        }
        if [self.x_stride_s, self.y_stride_s, self.residual_stride_s]
            .iter()
            .any(|s| *s == 0)
        {
            return Err("norm_tl: strides must be non-zero".to_string());
        }
        match &self.output_form {
            OutputForm::Direct { .. } => Ok(()),
            OutputForm::Fp8(form) => form.validate_static(),
        }
    }

    /// Upstream JIT kwargs, recorded for traceability on CPU.
    pub fn config_dict(&self) -> AttrDict {
        let (do_fp8, npc, col_major, round_sf, packed, return_origin, block_m, sf_fmt) =
            match &self.output_form {
                OutputForm::Direct { return_bf16, .. } => {
                    (false, 0, false, false, false, *return_bf16, 0, "")
                }
                OutputForm::Fp8(form) => (
                    true,
                    form.num_per_channels,
                    form.use_tma_aligned_col_major_sf,
                    form.round_sf,
                    form.use_packed_ue8m0,
                    form.return_bf16,
                    form.extra_sf_block_m,
                    form.cast_sf_format().as_str(),
                ),
            };
        AttrDict::from_pairs([
            ("factory", json!(FACTORY)),
            ("d", json!(self.hidden_size)),
            ("x_dtype", json!("float32")),
            (
                "return_dtype",
                json!(if do_fp8 { "float8_e4m3fn" } else { "float32" }),
            ),
            ("reduce_dtype", json!("float")),
            ("has_residual", json!(self.has_residual)),
            ("eps", json!(self.eps)),
            ("out_scale", json!(self.out_scale)),
            ("do_fp8_cast", json!(do_fp8)),
            ("num_per_channels", json!(npc)),
            ("use_tma_aligned_col_major_sf", json!(col_major)),
            ("round_sf", json!(round_sf)),
            ("use_packed_ue8m0", json!(packed)),
            ("return_origin_out", json!(return_origin)),
            ("xdim", json!(self.xdim)),
            ("shared_sf_block_m", json!(block_m)),
            ("x_stride_s", json!(self.x_stride_s)),
            ("y_stride_s", json!(self.y_stride_s)),
            ("residual_stride_s", json!(self.residual_stride_s)),
            ("residual_out_stride_s", json!(self.residual_out_stride_s)),
            ("y_origin_stride_s", json!(self.y_origin_stride_s)),
            ("sf_format", json!(sf_fmt)),
            ("out_form", json!(self.output_form.tag())),
        ])
    }
}

/// Typed stand-in for the JIT kernel returned by `norm_tl(..)`.
/// FIXME(gpu): no device kernel is available; `call` runs the CPU path.
#[derive(Clone, Debug, PartialEq)]
pub struct NormKernel {
    pub config: NormKernelConfig,
}

impl NormKernel {
    pub fn call(
        &self,
        x: &[f32],
        shape: &[usize],
        spec: &NormSpec,
        residual: Option<&[f32]>,
        buffers: Option<&mut NormBuffers>,
    ) -> Result<NormOutput, String> {
        let info = prepare(x, shape, spec, residual)?;
        if info.hidden != self.config.hidden_size || info.xdim != self.config.xdim {
            return Err("norm_tl: specialization shape mismatch".to_string());
        }
        if residual.is_some() != self.config.has_residual {
            return Err("norm_tl: residual specialization mismatch".to_string());
        }
        norm(x, shape, spec, residual, &self.config.output_form, buffers)
    }
}

/// `ops.norm_tl(..)` factory. FIXME(gpu): records the specialization only.
pub fn norm_tl(config: NormKernelConfig) -> Result<NormKernel, String> {
    config.validate()?;
    Ok(NormKernel { config })
}

fn ensure_cpu<B: ComputeBackend + ?Sized>(compute: &B) -> Result<(), String> {
    if compute.kind().is_gpu() {
        Err(format!(
            "FIXME(gpu): norm needs a {:?} TileLang norm_tl kernel",
            compute.kind()
        ))
    } else {
        Ok(())
    }
}

/// Backend-dispatched CPU norm. FIXME(gpu): accelerator kernels are absent.
#[allow(clippy::too_many_arguments)]
pub fn norm_on<B: ComputeBackend + ?Sized>(
    compute: &B,
    x: &[f32],
    shape: &[usize],
    spec: &NormSpec,
    residual: Option<&[f32]>,
    form: &OutputForm,
    buffers: Option<&mut NormBuffers>,
) -> Result<NormOutput, String> {
    ensure_cpu(compute)?;
    norm(x, shape, spec, residual, form, buffers)
}

/// Runtime-dispatched CPU norm. FIXME(gpu): accelerator kernels are absent.
#[allow(clippy::too_many_arguments)]
pub fn norm_with_runtime(
    runtime: &DeviceRuntime,
    x: &[f32],
    shape: &[usize],
    spec: &NormSpec,
    residual: Option<&[f32]>,
    form: &OutputForm,
    buffers: Option<&mut NormBuffers>,
) -> Result<NormOutput, String> {
    ensure_cpu(runtime.compute.as_ref())?;
    norm(x, shape, spec, residual, form, buffers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{AcceleratorCompute, CpuCompute, DeviceKind};

    fn approx(a: f32, b: f32, tol: f32) {
        assert!((a - b).abs() <= tol, "{a} vs {b}");
    }

    #[test]
    fn norm_ref_without_residual_matches_rms_norm() {
        let spec = NormSpec::new(vec![1.0, 2.0], 1e-12, 1.0);
        let x = [3.0f32, 4.0, 1.0, 0.0];
        let out = norm_ref(&x, &[2, 2], &spec, None).unwrap();
        let r0 = 12.5f32.sqrt();
        let r1 = 0.5f32.sqrt();
        approx(out.out[0], 3.0 / r0, 1e-5);
        approx(out.out[1], 2.0 * 4.0 / r0, 1e-5);
        approx(out.out[2], 1.0 / r1, 1e-5);
        approx(out.out[3], 0.0, 1e-5);
        assert!(out.residual_out.is_none());
        assert!(out.scale_meta.is_none());
        assert_eq!(out.out_form, OutputForm::direct());
    }

    #[test]
    fn norm_direct_form_with_residual_and_out_scale() {
        let spec = NormSpec::new(vec![1.0, 1.0], 1e-12, 2.0);
        let from_fused = NormSpec::from_fused(&NormArgs::new(vec![1.0, 1.0], 1e-12), 2.0);
        assert_eq!(spec, from_fused);

        let x = [1.0f32, 1.0];
        let residual = [1.0f32, 3.0];
        let out = norm(
            &x,
            &[1, 2],
            &spec,
            Some(&residual),
            &OutputForm::Direct {
                return_bf16: true,
                use_out_buffers: false,
            },
            None,
        )
        .unwrap();
        let rms = 10.0f32.sqrt();
        approx(out.out[0], 4.0 / rms, 1e-5);
        approx(out.out[1], 8.0 / rms, 1e-5);
        assert_eq!(out.residual_out, Some(vec![2.0, 4.0]));
        assert_eq!(out.bf16_out, Some(out.out.clone()));
    }

    #[test]
    fn norm_fp8_row_packed_form_exposes_scale_metadata() {
        let spec = NormSpec::new(vec![1.0; 32], 1e-6, 1.5);
        let shape = [2, 32];
        let x: Vec<f32> = (0..64).map(|i| (i % 7) as f32 * 0.25).collect();
        let residual: Vec<f32> = (0..64).map(|i| (i % 3) as f32 * 0.5).collect();
        let form = OutputForm::fp8(Fp8OutputForm::new(
            32, false, true, true, true, false, None, 0,
        ));
        let mut buffers = NormBuffers {
            out: Some(vec![0.0; 64]),
            scales: Some(vec![0.0; 2]),
            ..Default::default()
        };
        let out = norm(
            &x,
            &shape,
            &spec,
            Some(&residual),
            &form,
            Some(&mut buffers),
        )
        .unwrap();

        assert_eq!(out.quantized.as_ref().unwrap().len(), 64);
        assert_eq!(out.scales.as_ref().unwrap().len(), 2);
        assert_eq!(out.bf16_out.as_ref().unwrap().len(), 64);
        assert_eq!(out.residual_out.as_ref().unwrap().len(), 64);
        let meta = out.scale_meta.as_ref().unwrap();
        assert_eq!(meta.format, ScaleFactorFormat::Ue8m0);
        assert_eq!(meta.layout, SfLayout::RowMajor);
        assert!(meta.packed);
        assert_eq!(meta.logical_shape, vec![1, 2, 1]);
        assert_eq!(meta.returned_shape, vec![2, 1]);
        assert_eq!(buffers.out.unwrap().len(), 64);
        assert_eq!(buffers.scales.unwrap(), out.scales.clone().unwrap());
        assert_eq!(form.tag(), "npc32rp-bf16out");
    }

    #[test]
    fn norm_fp8_col_major_form_with_extra_shared_scale() {
        let spec = NormSpec::with_defaults(128);
        let shape = [1, 128];
        let x = vec![0.5f32; 128];
        let form = OutputForm::fp8(Fp8OutputForm::new(
            32,
            true,
            true,
            true,
            false,
            true,
            Some(ExtraSfLayout::MegaMoe),
            16,
        ));
        let out = norm(&x, &shape, &spec, None, &form, None).unwrap();

        let meta = out.scale_meta.as_ref().unwrap();
        assert_eq!(meta.layout, SfLayout::ColumnMajorTma);
        assert_eq!(meta.logical_shape, vec![1, 1, 4]);
        assert_eq!(meta.logical_strides, vec![16, 1, 4]);
        assert_eq!(meta.storage_shape, vec![1, 4, 4]);
        let extra = out.extra_sf.as_ref().unwrap();
        assert_eq!(extra.layout, ExtraSfLayout::MegaMoe);
        assert_eq!(extra.rows, 128);
        assert_eq!(extra.shape, vec![1, 1]);
        assert_eq!(extra.strides, vec![1, 128]);
        assert!(out.bf16_out.is_none());
        assert_eq!(form.tag(), "npc32crp-shared16-buf");
    }

    #[test]
    fn factory_and_backend_dispatch() {
        let config = NormKernelConfig {
            hidden_size: 4,
            xdim: 2,
            has_residual: true,
            eps: 1e-6,
            out_scale: 1.0,
            output_form: OutputForm::direct(),
            x_stride_s: 4,
            y_stride_s: 4,
            residual_stride_s: 4,
            residual_out_stride_s: 4,
            y_origin_stride_s: 4,
            shared_sf_block_m: 0,
        };
        let kernel = norm_tl(config).unwrap();
        let dict = kernel.config.config_dict();
        assert_eq!(dict.get_str("factory"), Some(FACTORY));
        assert_eq!(dict.get_i64("d"), Some(4));
        assert_eq!(dict.get_bool("has_residual"), Some(true));
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let residual = [0.5f32; 4];
        let spec = NormSpec::with_defaults(4);
        assert!(kernel
            .call(&x, &[1, 4], &spec, Some(&residual), None)
            .is_ok());
        assert!(norm_on(
            &CpuCompute,
            &x,
            &[1, 4],
            &spec,
            None,
            &OutputForm::direct(),
            None
        )
        .is_ok());
        let err = norm_on(
            &AcceleratorCompute(DeviceKind::Cuda),
            &x,
            &[1, 4],
            &spec,
            None,
            &OutputForm::direct(),
            None,
        )
        .unwrap_err();
        assert!(err.contains("FIXME(gpu)"), "{err}");
    }

    #[test]
    fn invalid_fp8_and_shape_inputs_are_rejected() {
        let spec = NormSpec::with_defaults(4);
        let x = [1.0f32; 4];
        let bad_packed = Fp8OutputForm::new(4, false, false, true, false, false, None, 0);
        assert!(norm(&x, &[1, 4], &spec, None, &OutputForm::fp8(bad_packed), None).is_err());
        let bad_npc = Fp8OutputForm::new(3, false, true, false, false, false, None, 0);
        assert!(norm(&x, &[1, 4], &spec, None, &OutputForm::fp8(bad_npc), None).is_err());
        assert!(norm_ref(&x, &[4], &spec, None).is_err());
        assert!(norm_ref(&x, &[1, 4], &spec, Some(&[0.0f32; 3])).is_err());
    }
}
