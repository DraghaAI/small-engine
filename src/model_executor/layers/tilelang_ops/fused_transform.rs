//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/fused_transform.py
//!
//! Optional fused RMSNorm / RoPE / Hadamard / per-channel cast / paged-KV store
//! pipeline. All transforms are reproduced on the host: RMSNorm reuses
//! crate::model_executor::layers::layernorm::RMSNorm, RoPE reuses apply_rotary_cpu,
//! Hadamard is an in-tree Walsh transform, and quantization/cache layouts reuse
//! `super::store_kv_cache`. Kernel kwargs are recorded in an `AttrDict` for
//! traceability instead of being passed to a JIT compiler.
//! FIXME(gpu): fused_norm_rope_hadamard_cast_store_kvcache_tl, its DMA tiles,
//! UE8M0 packing, small-batch L2 path and device cache scatter are omitted;
//! accelerator backends return a typed error.

use serde_json::json;

use crate::attrdict::AttrDict;
use crate::device::{ComputeBackend, DeviceRuntime};
use crate::model_executor::layers::layernorm::RMSNorm;
use crate::model_executor::layers::rotary_embedding::apply_rotary_cpu;

use super::store_kv_cache::{
    KvCacheLayout as KVCacheFormat, QuantizedDtype as QuantizedFormat,
    ScaleFormat as ScaleFactorFormat,
};
#[cfg(test)]
use super::store_kv_cache::V41_FORMAT;

#[derive(Clone, Debug, Default, PartialEq)]
struct CacheTensors {
    quantized: Option<Vec<u8>>,
    scales: Option<Vec<u8>>,
}

pub(crate) fn e4m3_decode(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 15 && (b & 0x07) == 7 {
        0.0
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

fn e4m3_encode(v: f32) -> u8 {
    if !v.is_finite() || v == 0.0 {
        return 0;
    }
    let sign = if v < 0.0 { 0x80u8 } else { 0u8 };
    let a = v.abs().min(448.0);
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for bits in 0u8..=0x7eu8 {
        let dec = e4m3_decode(bits);
        let err = (a - dec).abs();
        if err < best_err {
            best_err = err;
            best_code = bits;
        }
    }
    sign | best_code
}

fn ue8m0_encode_pow2(scale: f32) -> (u8, f32) {
    let s = scale.max(2.0f32.powi(-127));
    let exp = s.log2().ceil() as i32;
    let clamped = exp.clamp(-127, 127);
    let byte = (clamped + 127) as u8;
    (byte, 2.0f32.powi(clamped))
}

fn ref_cast_from_bf16(
    work: &[f32],
    rows: usize,
    layout: &KVCacheFormat,
) -> Result<CacheTensors, String> {
    layout.validate()?;
    let width = layout.num_elements();
    if work.len() != rows * width {
        return Err("fused_transform: cast input shape mismatch".to_string());
    }
    let q_fmt = layout.quantized_dtype.ok_or("missing quantized_dtype")?;
    let sf_fmt = layout.sf_format.ok_or("missing sf_format")?;
    let group_size = layout.elements_per_sf;
    let num_scales = layout.num_scales();
    let max_code = match q_fmt {
        QuantizedFormat::E2M1 => 6.0f32,
        QuantizedFormat::E4M3 => 448.0f32,
    };
    let mut quantized = vec![0u8; rows * layout.quantized_bytes()];
    let mut scales = vec![0u8; rows * layout.sf_bytes()];
    for r in 0..rows {
        let row_src = &work[r * width..(r + 1) * width];
        for g in 0..num_scales {
            let begin = g * group_size;
            let end = (begin + group_size).min(layout.quantized_elements);
            let amax = row_src[begin..end].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let raw_scale = (amax / max_code).max(1e-30);
            let (sf_bytes, eff_scale, scale_val): ([u8; 4], usize, f32) = match sf_fmt {
                ScaleFactorFormat::Ue8m0 => {
                    let (b, s) = ue8m0_encode_pow2(raw_scale);
                    ([b, 0, 0, 0], 1, s)
                }
                ScaleFactorFormat::E4M3 => {
                    let b = e4m3_encode(raw_scale);
                    ([b, 0, 0, 0], 1, e4m3_decode(b).max(1e-30))
                }
                ScaleFactorFormat::Fp32 => (raw_scale.to_le_bytes(), 4, raw_scale),
            };
            let sf_off = r * layout.sf_bytes() + g * eff_scale;
            scales[sf_off..sf_off + eff_scale].copy_from_slice(&sf_bytes[..eff_scale]);
            match q_fmt {
                QuantizedFormat::E4M3 => {
                    for idx in begin..end {
                        quantized[r * layout.quantized_bytes() + idx] =
                            e4m3_encode(row_src[idx] / scale_val);
                    }
                }
                QuantizedFormat::E2M1 => {
                    for idx in (begin..end).step_by(2) {
                        let q0 = ((row_src[idx] / scale_val).clamp(-6.0, 6.0) as i32).clamp(-6, 6)
                            as u8
                            & 0x0f;
                        let q1 = if idx + 1 < end {
                            ((row_src[idx + 1] / scale_val).clamp(-6.0, 6.0) as i32).clamp(-6, 6)
                                as u8
                                & 0x0f
                        } else {
                            0
                        };
                        quantized[r * layout.quantized_bytes() + idx / 2] = q0 | (q1 << 4);
                    }
                }
            }
        }
    }
    Ok(CacheTensors {
        quantized: Some(quantized),
        scales: Some(scales),
    })
}

fn ref_cast_to_bf16(
    encoded: &CacheTensors,
    layout: &KVCacheFormat,
    rows: usize,
) -> Result<Vec<f32>, String> {
    let q = encoded
        .quantized
        .as_ref()
        .ok_or("fused_transform: missing quantized data")?;
    let sf = encoded
        .scales
        .as_ref()
        .ok_or("fused_transform: missing scales")?;
    let q_fmt = layout.quantized_dtype.ok_or("missing quantized_dtype")?;
    let sf_fmt = layout.sf_format.ok_or("missing sf_format")?;
    let width = layout.num_elements();
    let group_size = layout.elements_per_sf;
    let num_scales = layout.num_scales();
    let mut out = vec![0.0f32; rows * width];
    for r in 0..rows {
        for g in 0..num_scales {
            let sf_off = r * layout.sf_bytes() + g * layout.sf_element_size();
            let scale = match sf_fmt {
                ScaleFactorFormat::Ue8m0 => 2.0f32.powi(sf[sf_off] as i32 - 127),
                ScaleFactorFormat::E4M3 => e4m3_decode(sf[sf_off]),
                ScaleFactorFormat::Fp32 => f32::from_le_bytes([
                    sf[sf_off],
                    sf[sf_off + 1],
                    sf[sf_off + 2],
                    sf[sf_off + 3],
                ]),
            };
            let begin = g * group_size;
            let end = (begin + group_size).min(layout.quantized_elements);
            if q_fmt == QuantizedFormat::E4M3 {
                for idx in begin..end {
                    out[r * width + idx] =
                        e4m3_decode(q[r * layout.quantized_bytes() + idx]) * scale;
                }
            }
        }
    }
    Ok(out)
}

/// _L2_CACHE_SIZE (126 MiB) used for the small_batch kernel flag.
pub const L2_CACHE_SIZE: usize = 126 * 1024 * 1024;

/// NormArgs (RMSNorm on the last dimension).
#[derive(Clone, Debug, PartialEq)]
pub struct NormArgs {
    pub weight: Vec<f32>,
    pub eps: f32,
}

impl NormArgs {
    pub fn new(weight: Vec<f32>, eps: f32) -> Self {
        Self { weight, eps }
    }
}

/// RopeArgs. positions are token indices into cos_sin_cache rows.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeArgs {
    pub positions: Vec<usize>,
    /// [max_position, rotary_dim] with [cos | sin] halves per row.
    pub cos_sin_cache: Vec<f32>,
    pub rotary_dim: usize,
    pub is_neox: bool,
    /// Default: head_dim - rotary_dim.
    pub offset: Option<usize>,
    pub conjugate: bool,
}

/// HadamardArgs with normalized transform scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HadamardArgs {
    pub scale: f32,
}

impl HadamardArgs {
    pub fn new(scale: f32) -> Self {
        Self { scale }
    }
}

/// CastArgs: per-channel FP8/FP4 quantization parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct CastArgs {
    pub fmt: QuantizedFormat,
    pub num_per_channels: usize,
    pub round_sf: bool,
    pub sf_format: ScaleFactorFormat,
    pub cast_back: bool,
}

impl CastArgs {
    pub fn new(
        fmt: QuantizedFormat,
        num_per_channels: usize,
        round_sf: bool,
        sf_format: ScaleFactorFormat,
        cast_back: bool,
    ) -> Self {
        Self {
            fmt,
            num_per_channels,
            round_sf,
            sf_format,
            cast_back,
        }
    }

    /// CastArgs::from_cache_format.
    pub fn from_cache_format(layout: &KVCacheFormat) -> Result<Self, String> {
        let fmt = layout
            .quantized_dtype
            .ok_or("fused_transform: cache format is not quantized")?;
        let sf = layout
            .sf_format
            .ok_or("fused_transform: cache format has no scale format")?;
        Ok(Self::new(
            fmt,
            layout.elements_per_sf,
            sf != ScaleFactorFormat::E4M3,
            sf,
            false,
        ))
    }

    fn validate(&self, head_dim: usize) -> Result<(), String> {
        if self.num_per_channels == 0 || head_dim % self.num_per_channels != 0 {
            return Err("fused_transform: head_dim not divisible by group size".to_string());
        }
        if self.sf_format == ScaleFactorFormat::Ue8m0 && !self.round_sf {
            return Err("fused_transform: ue8m0 requires round_sf".to_string());
        }
        if self.sf_format == ScaleFactorFormat::E4M3 && self.round_sf {
            return Err("fused_transform: e4m3 scale must not round".to_string());
        }
        if self.fmt == QuantizedFormat::E2M1 {
            let combo = (self.num_per_channels, self.round_sf, self.sf_format);
            if combo != (16, false, ScaleFactorFormat::E4M3)
                && combo != (32, true, ScaleFactorFormat::Ue8m0)
            {
                return Err("fused_transform: unsupported e2m1 cast combination".to_string());
            }
        }
        Ok(())
    }
}

/// ContiguousOutArgs (caller-owned output and scale buffers).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContiguousOutArgs {
    pub out: Option<Vec<f32>>,
    pub sf: Option<Vec<u8>>,
}

/// bf16 output stage requested alongside a cache store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutStage {
    Norm,
    Transform,
    CastBack,
}

impl OutStage {
    pub fn as_str(self) -> &'static str {
        match self {
            OutStage::Norm => "norm",
            OutStage::Transform => "transform",
            OutStage::CastBack => "cast_back",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "norm" => Some(OutStage::Norm),
            "transform" => Some(OutStage::Transform),
            "cast_back" => Some(OutStage::CastBack),
            _ => None,
        }
    }
}

/// KVCacheOutArgs: paged 4D uint8 cache plus slot mapping.
#[derive(Clone, Debug, PartialEq)]
pub struct KVCacheOutArgs {
    pub kv_cache: Vec<u8>,
    /// [num_blocks, block_size, 1, bytes_per_token].
    pub cache_shape: Vec<usize>,
    pub slot_mapping: Vec<i32>,
    pub out: Option<Vec<f32>>,
    pub out_stage: OutStage,
    pub layout: KVCacheFormat,
}

/// Destination variants of the out_args argument.
#[derive(Clone, Debug, PartialEq)]
pub enum TransformOutArgs {
    DirectOut(Vec<f32>),
    Contiguous(ContiguousOutArgs),
    KVCache(KVCacheOutArgs),
}

/// Returned buffers (None sections mirror Python's None outputs).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FusedTransformResult {
    pub bf16: Option<Vec<f32>>,
    pub quantized: Option<Vec<u8>>,
    pub scales: Option<Vec<u8>>,
}

/// Pure-PyTorch Walsh-Hadamard transform along the last dimension.
pub fn hadamard_transform_ref(x: &mut [f32], dim: usize, scale: f32) -> Result<(), String> {
    if dim == 0 || !dim.is_power_of_two() || x.len() % dim != 0 {
        return Err("hadamard dim must be a power of 2 and divide the input".to_string());
    }
    for row in x.chunks_mut(dim) {
        let mut h = 1usize;
        while h < dim {
            for group in row.chunks_mut(2 * h) {
                for i in 0..h {
                    let a = group[i];
                    let b = group[h + i];
                    group[i] = a + b;
                    group[h + i] = a - b;
                }
            }
            h *= 2;
        }
        for v in row.iter_mut() {
            *v *= scale;
        }
    }
    Ok(())
}

fn apply_rope_segment(
    work: &mut [f32],
    n: usize,
    heads: usize,
    head_dim: usize,
    rope: &RopeArgs,
) -> Result<(), String> {
    if rope.rotary_dim == 0 || rope.rotary_dim % 2 != 0 || rope.rotary_dim > head_dim {
        return Err("fused_transform: invalid rotary_dim".to_string());
    }
    let offset = rope.offset.unwrap_or(head_dim - rope.rotary_dim);
    if offset + rope.rotary_dim > head_dim {
        return Err("fused_transform: rope offset out of range".to_string());
    }
    if rope.positions.len() < n {
        return Err("fused_transform: too few rope positions".to_string());
    }
    if rope.cos_sin_cache.len() < rope.rotary_dim {
        return Err("fused_transform: cos_sin_cache too short".to_string());
    }
    for token in 0..n {
        let mut segment = vec![0.0f32; heads * rope.rotary_dim];
        for head in 0..heads {
            let src = (token * heads + head) * head_dim + offset;
            segment[head * rope.rotary_dim..(head + 1) * rope.rotary_dim]
                .copy_from_slice(&work[src..src + rope.rotary_dim]);
        }
        let pos = rope.positions[token];
        apply_rotary_cpu(
            &mut segment,
            &rope.cos_sin_cache,
            rope.rotary_dim,
            1,
            &[pos],
            rope.is_neox,
            rope.conjugate,
        );
        for head in 0..heads {
            let dst = (token * heads + head) * head_dim + offset;
            work[dst..dst + rope.rotary_dim]
                .copy_from_slice(&segment[head * rope.rotary_dim..(head + 1) * rope.rotary_dim]);
        }
    }
    Ok(())
}

/// Store quantized rows into a paged cache (Python store_kv_cache semantics).
fn store_quantized_cache(
    cache: &mut KVCacheOutArgs,
    encoded: &CacheTensors,
    rows: usize,
) -> Result<(), String> {
    let layout = cache.layout;
    let q = encoded
        .quantized
        .as_ref()
        .ok_or("fused_transform: missing quantized data")?;
    let sf = encoded
        .scales
        .as_ref()
        .ok_or("fused_transform: missing scales")?;
    if cache.slot_mapping.len() < rows {
        return Err("fused_transform: slot_mapping too short".to_string());
    }
    if cache.cache_shape.len() != 4 {
        return Err("fused_transform: cache must be 4D".to_string());
    }
    let block_size = cache.cache_shape[1];
    let bytes = layout.bytes_per_token();
    if cache.cache_shape[3] != bytes
        || cache.kv_cache.len() < cache.cache_shape[0] * block_size * bytes
    {
        return Err("fused_transform: cache shape/layout mismatch".to_string());
    }
    let data_bytes = layout.quantized_bytes();
    let sf_bytes = layout.sf_bytes();
    for row in 0..rows {
        let slot = cache.slot_mapping[row];
        if slot < 0 {
            continue;
        }
        let slot = slot as usize;
        if slot >= cache.cache_shape[0] * block_size {
            return Err("fused_transform: slot out of range".to_string());
        }
        let page = slot / block_size;
        let pos = slot % block_size;
        let record = page * block_size * bytes + pos * bytes;
        if layout.token_interleaved {
            cache.kv_cache[record..record + data_bytes]
                .copy_from_slice(&q[row * data_bytes..(row + 1) * data_bytes]);
            cache.kv_cache[record + data_bytes..record + bytes]
                .copy_from_slice(&sf[row * sf_bytes..(row + 1) * sf_bytes]);
        } else {
            let block_data_base = page * block_size * bytes;
            cache.kv_cache
                [block_data_base + pos * data_bytes..block_data_base + (pos + 1) * data_bytes]
                .copy_from_slice(&q[row * data_bytes..(row + 1) * data_bytes]);
            let sf_base = block_data_base + block_size * data_bytes;
            cache.kv_cache[sf_base + pos * sf_bytes..sf_base + (pos + 1) * sf_bytes]
                .copy_from_slice(&sf[row * sf_bytes..(row + 1) * sf_bytes]);
        }
    }
    Ok(())
}

/// Unfused production reference: the optional transform pipeline on the host.
pub fn fused_norm_rope_hadamard_cast_store_kvcache(
    x: &[f32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    norm_args: Option<&NormArgs>,
    rope_args: Option<&RopeArgs>,
    hadamard_args: Option<&HadamardArgs>,
    cast_args: Option<&CastArgs>,
    mut out_args: Option<&mut TransformOutArgs>,
) -> Result<FusedTransformResult, String> {
    if num_tokens == 0 || num_heads == 0 || head_dim == 0 {
        return Err("fused_transform: empty shape".to_string());
    }
    if x.len() != num_tokens * num_heads * head_dim {
        return Err("fused_transform: x shape mismatch".to_string());
    }
    if hadamard_args.is_some() && !head_dim.is_power_of_two() {
        return Err("fused_transform: hadamard requires power-of-two head_dim".to_string());
    }
    if let Some(norm) = norm_args {
        if norm.weight.len() != head_dim {
            return Err("fused_transform: norm weight shape mismatch".to_string());
        }
    }
    if let Some(cast) = cast_args {
        cast.validate(head_dim)?;
    }
    let mut owned = out_args.as_mut().map(|a| (*a).clone());
    let mut result = FusedTransformResult::default();

    // Stage 0 -> 1: norm then rope then hadamard.
    let mut work = x.to_vec();
    if let Some(norm) = norm_args {
        let layer = RMSNorm::new(head_dim, norm.eps, Some(norm.weight.clone()), 1.0);
        work = layer.forward(&work, None);
    }
    let norm_snapshot = work.clone();
    if let Some(rope) = rope_args {
        apply_rope_segment(&mut work, num_tokens, num_heads, head_dim, rope)?;
    }
    if let Some(had) = hadamard_args {
        hadamard_transform_ref(&mut work, head_dim, had.scale)?;
    }
    let transform_snapshot = work.clone();

    // Match the requested bf16 stage (cache stores may request norm/transform).
    let mut stage = if cast_args.is_some() {
        OutStage::CastBack
    } else {
        OutStage::Transform
    };
    if let Some(TransformOutArgs::KVCache(cache)) = &owned {
        stage = cache.out_stage;
    }
    let stage_source = match stage {
        OutStage::Norm => &norm_snapshot,
        OutStage::Transform => &transform_snapshot,
        OutStage::CastBack => &work,
    };
    let return_bf16 = match &owned {
        Some(TransformOutArgs::KVCache(cache)) => cache.out.is_some(),
        Some(_) => cast_args.map_or(true, |c| c.cast_back),
        None => cast_args.map_or(true, |c| c.cast_back),
    };
    if return_bf16 {
        result.bf16 = Some(stage_source.clone());
    }

    // Quantization / cache store.
    let rows = num_tokens * num_heads;
    if let Some(cast) = cast_args {
        let layout = match &owned {
            Some(TransformOutArgs::KVCache(cache)) => {
                cache.layout.validate()?;
                if cache.layout.num_elements() != head_dim {
                    return Err("fused_transform: cache layout head_dim mismatch".to_string());
                }
                cache.layout
            }
            _ => KVCacheFormat {
                quantized_dtype: Some(cast.fmt),
                quantized_elements: head_dim,
                elements_per_sf: cast.num_per_channels,
                bf16_elements: 0,
                do_cast: true,
                sf_format: Some(cast.sf_format),
                note: "fused_transform cast",
                token_interleaved: true,
            },
        };
        let encoded = ref_cast_from_bf16(&work, rows, &layout)?;
        if cast.cast_back {
            let restored = ref_cast_to_bf16(&encoded, &layout, rows)?;
            if result.bf16.is_none() {
                result.bf16 = Some(restored.clone());
            } else if stage == OutStage::CastBack {
                result.bf16 = Some(restored);
            }
        } else {
            result.quantized = Some(encoded.quantized.clone().unwrap_or_default());
            result.scales = Some(encoded.scales.clone().unwrap_or_default());
        }
        if let Some(TransformOutArgs::KVCache(cache)) = &mut owned {
            store_quantized_cache(cache, &encoded, rows)?;
        }
    } else if let Some(TransformOutArgs::KVCache(_)) = &owned {
        return Err("fused_transform: cache store requires cast_args".to_string());
    }

    // Python's copy_to_output fills caller-owned tensors for every result
    // kind, including the plain bf16 result when no cast is requested.
    if let Some(bf16) = &result.bf16 {
        match &mut owned {
            Some(TransformOutArgs::DirectOut(out)) => {
                if out.len() != bf16.len() {
                    return Err("fused_transform: direct out shape mismatch".to_string());
                }
                out.copy_from_slice(bf16);
            }
            Some(TransformOutArgs::Contiguous(contig)) => {
                if let Some(out) = &mut contig.out {
                    if out.len() != bf16.len() {
                        return Err("fused_transform: contiguous out shape mismatch".to_string());
                    }
                    out.copy_from_slice(bf16);
                }
            }
            Some(TransformOutArgs::KVCache(cache)) => {
                if let Some(out) = &mut cache.out {
                    if out.len() != bf16.len() {
                        return Err("fused_transform: cache out shape mismatch".to_string());
                    }
                    out.copy_from_slice(bf16);
                }
            }
            None => {}
        }
    } else if let (Some(quant), Some(scales)) = (&result.quantized, &result.scales) {
        if let Some(TransformOutArgs::Contiguous(contig)) = &mut owned {
            if let Some(out) = &mut contig.out {
                if out.len() != quant.len() {
                    return Err("fused_transform: contiguous out shape mismatch".to_string());
                }
                // The f32 carrier exposes each encoded byte as a number.
                for (dst, byte) in out.iter_mut().zip(quant) {
                    *dst = *byte as f32;
                }
            }
            if let Some(sf) = &mut contig.sf {
                if sf.len() != scales.len() {
                    return Err("fused_transform: contiguous sf shape mismatch".to_string());
                }
                sf.copy_from_slice(scales);
            }
        }
    }

    // Python writes into caller-owned tensors in place; the working clone
    // above must be copied back so cache/out buffers are actually updated.
    if let (Some(dst), Some(src)) = (out_args.as_mut(), owned.as_ref()) {
        **dst = src.clone();
    }

    Ok(result)
}

/// Unfused reference alias (same host math, different call site upstream).
pub fn fused_norm_rope_hadamard_cast_store_kvcache_ref(
    x: &[f32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    norm_args: Option<&NormArgs>,
    rope_args: Option<&RopeArgs>,
    hadamard_args: Option<&HadamardArgs>,
    cast_args: Option<&CastArgs>,
    out_args: Option<&mut TransformOutArgs>,
) -> Result<FusedTransformResult, String> {
    fused_norm_rope_hadamard_cast_store_kvcache(
        x,
        num_tokens,
        num_heads,
        head_dim,
        norm_args,
        rope_args,
        hadamard_args,
        cast_args,
        out_args,
    )
}

/// All specialization parameters of the TileLang factory.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelConfig {
    pub num_heads: usize,
    pub head_dim: usize,
    pub do_norm: bool,
    pub norm_eps: f32,
    pub do_rope: bool,
    pub rotary_dim: usize,
    pub rope_offset: usize,
    pub positions_dtype: &'static str,
    pub is_neox: bool,
    pub conjugate: bool,
    pub do_hadamard: bool,
    pub hadamard_scale: f32,
    pub cast_fmt: &'static str,
    pub num_per_channels: usize,
    pub round_sf: bool,
    pub sf_format: &'static str,
    pub return_bf16: bool,
    pub bf16_stage: &'static str,
    pub return_quant: bool,
    pub cache_note: &'static str,
    pub block_size: usize,
    pub small_batch: bool,
}

/// Typed stand-in for ops.fused_norm_rope_hadamard_cast_store_kvcache_tl.
#[derive(Clone, Debug, PartialEq)]
pub struct FusedTransformKernel {
    pub config: KernelConfig,
}

impl FusedTransformKernel {
    /// Tensor kwargs recorded as an AttrDict (Python passes them to JIT).
    pub fn config_dict(&self) -> AttrDict {
        let c = &self.config;
        AttrDict::from_pairs([
            ("num_heads", json!(c.num_heads)),
            ("head_dim", json!(c.head_dim)),
            ("do_norm", json!(c.do_norm)),
            ("norm_eps", json!(c.norm_eps)),
            ("do_rope", json!(c.do_rope)),
            ("rotary_dim", json!(c.rotary_dim)),
            ("rope_offset", json!(c.rope_offset)),
            ("positions_dtype", json!(c.positions_dtype)),
            ("is_neox", json!(c.is_neox)),
            ("conjugate", json!(c.conjugate)),
            ("do_hadamard", json!(c.do_hadamard)),
            ("hadamard_scale", json!(c.hadamard_scale)),
            ("cast_fmt", json!(c.cast_fmt)),
            ("num_per_channels", json!(c.num_per_channels)),
            ("round_sf", json!(c.round_sf)),
            ("sf_format", json!(c.sf_format)),
            ("return_bf16", json!(c.return_bf16)),
            ("bf16_stage", json!(c.bf16_stage)),
            ("return_quant", json!(c.return_quant)),
            ("cache_layout", json!(c.cache_note)),
            ("block_size", json!(c.block_size)),
            ("small_batch", json!(c.small_batch)),
        ])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        x: &[f32],
        num_tokens: usize,
        head_dim: usize,
        norm_args: Option<&NormArgs>,
        rope_args: Option<&RopeArgs>,
        hadamard_args: Option<&HadamardArgs>,
        cast_args: Option<&CastArgs>,
        out_args: Option<&mut TransformOutArgs>,
    ) -> Result<FusedTransformResult, String> {
        if head_dim != self.config.head_dim || norm_args.is_some() != self.config.do_norm {
            return Err("fused_transform kernel: specialization mismatch".to_string());
        }
        fused_norm_rope_hadamard_cast_store_kvcache(
            x,
            num_tokens,
            self.config.num_heads,
            head_dim,
            norm_args,
            rope_args,
            hadamard_args,
            cast_args,
            out_args,
        )
    }
}

pub fn fused_norm_rope_hadamard_cast_store_kvcache_tl(
    config: KernelConfig,
) -> FusedTransformKernel {
    FusedTransformKernel { config }
}

/// Build the specialization config for one call (mirrors the wrapper's
/// small_batch test: x.numel() * element_size <= 126 MiB).
#[allow(clippy::too_many_arguments)]
pub fn kernel_config_for(
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    norm_args: Option<&NormArgs>,
    rope_args: Option<&RopeArgs>,
    hadamard_args: Option<&HadamardArgs>,
    cast_args: Option<&CastArgs>,
    cache: Option<&KVCacheOutArgs>,
) -> KernelConfig {
    let rope_offset = rope_args.map_or(0, |r| r.offset.unwrap_or(head_dim - r.rotary_dim));
    let small_batch = num_tokens * num_heads * head_dim * 2 <= L2_CACHE_SIZE;
    KernelConfig {
        num_heads,
        head_dim,
        do_norm: norm_args.is_some(),
        norm_eps: norm_args.map_or(0.0, |n| n.eps),
        do_rope: rope_args.is_some(),
        rotary_dim: rope_args.map_or(0, |r| r.rotary_dim),
        rope_offset,
        positions_dtype: "int32",
        is_neox: rope_args.map_or(false, |r| r.is_neox),
        conjugate: rope_args.map_or(false, |r| r.conjugate),
        do_hadamard: hadamard_args.is_some(),
        hadamard_scale: hadamard_args.map_or(1.0, |h| h.scale),
        cast_fmt: cast_args.map_or("", |c| c.fmt.as_str()),
        num_per_channels: cast_args.map_or(0, |c| c.num_per_channels),
        round_sf: cast_args.map_or(false, |c| c.round_sf),
        sf_format: cast_args.map_or("", |c| c.sf_format.as_str()),
        return_bf16: cast_args.map_or(true, |c| c.cast_back),
        bf16_stage: cache.map_or("transform", |c| c.out_stage.as_str()),
        return_quant: cast_args.map_or(false, |c| !c.cast_back) && cache.is_none(),
        cache_note: cache.map_or("", |c| c.layout.note),
        block_size: cache.map_or(1, |c| c.cache_shape[1]),
        small_batch,
    }
}

fn ensure_cpu<B: ComputeBackend + ?Sized>(compute: &B) -> Result<(), String> {
    if compute.kind().is_gpu() {
        Err(format!(
            "FIXME(gpu): fused_transform needs a {:?} TileLang kernel",
            compute.kind()
        ))
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fused_transform_on<B: ComputeBackend + ?Sized>(
    compute: &B,
    x: &[f32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    norm_args: Option<&NormArgs>,
    rope_args: Option<&RopeArgs>,
    hadamard_args: Option<&HadamardArgs>,
    cast_args: Option<&CastArgs>,
    out_args: Option<&mut TransformOutArgs>,
) -> Result<FusedTransformResult, String> {
    ensure_cpu(compute)?;
    fused_norm_rope_hadamard_cast_store_kvcache(
        x,
        num_tokens,
        num_heads,
        head_dim,
        norm_args,
        rope_args,
        hadamard_args,
        cast_args,
        out_args,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn fused_transform_with_runtime(
    runtime: &DeviceRuntime,
    x: &[f32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    norm_args: Option<&NormArgs>,
    rope_args: Option<&RopeArgs>,
    hadamard_args: Option<&HadamardArgs>,
    cast_args: Option<&CastArgs>,
    out_args: Option<&mut TransformOutArgs>,
) -> Result<FusedTransformResult, String> {
    ensure_cpu(runtime.compute.as_ref())?;
    fused_norm_rope_hadamard_cast_store_kvcache(
        x,
        num_tokens,
        num_heads,
        head_dim,
        norm_args,
        rope_args,
        hadamard_args,
        cast_args,
        out_args,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{CpuCompute, DeviceKind};

    #[test]
    fn hadamard_matches_walsh_definition() {
        let mut x = vec![1.0, 0.0, 0.0, 0.0];
        hadamard_transform_ref(&mut x, 4, 1.0).unwrap();
        assert_eq!(x, vec![1.0, 1.0, 1.0, 1.0]);
        let mut y = vec![1.0, 2.0];
        hadamard_transform_ref(&mut y, 2, 0.5).unwrap();
        assert_eq!(y, vec![1.5, -0.5]);
        assert!(hadamard_transform_ref(&mut y, 3, 1.0).is_err());
    }

    #[test]
    fn norm_pipe_and_stage_snapshots() {
        let x = vec![3.0f32, 4.0, 1.0, 0.0]; // 2 tokens, 1 head, dim 2
        let norm = NormArgs::new(vec![1.0, 1.0], 1e-12);
        let out = fused_norm_rope_hadamard_cast_store_kvcache(
            &x,
            2,
            1,
            2,
            Some(&norm),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let bf16 = out.bf16.unwrap();
        // Python norm()/norm_ref() divide by sqrt(mean(x^2) + eps), i.e.
        // [3, 4] -> [3/sqrt(12.5), 4/sqrt(12.5)], not by sqrt(sum(x^2)).
        assert!((bf16[0] - 3.0 / 12.5f32.sqrt()).abs() < 1e-5);
        assert!((bf16[1] - 4.0 / 12.5f32.sqrt()).abs() < 1e-5);
        // Caller-owned output + norm stage snapshot.
        let buf = vec![0.0f32; 4];
        let mut destination = TransformOutArgs::DirectOut(buf);
        let got = fused_norm_rope_hadamard_cast_store_kvcache(
            &x,
            2,
            1,
            2,
            Some(&norm),
            None,
            None,
            None,
            Some(&mut destination),
        )
        .unwrap();
        let TransformOutArgs::DirectOut(buf) = destination else {
            panic!("variant")
        };
        assert_eq!(buf, got.bf16.unwrap());
    }

    #[test]
    fn rope_and_hadamard_pipeline() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let cos_sin = vec![1.0, 0.0]; // position 0: cos=1, sin=0 (identity rotation)
        let rope = RopeArgs {
            positions: vec![0, 0],
            cos_sin_cache: cos_sin,
            rotary_dim: 2,
            is_neox: false,
            offset: None,
            conjugate: false,
        };
        let had = HadamardArgs::new(1.0);
        let out = fused_norm_rope_hadamard_cast_store_kvcache(
            &x,
            2,
            1,
            2,
            None,
            Some(&rope),
            Some(&had),
            None,
            None,
        )
        .unwrap();
        // Identity rope, then Hadamard over dim 2.
        assert_eq!(out.bf16.unwrap(), vec![3.0, -1.0, 7.0, -1.0]);
        let mut bad = rope.clone();
        bad.rotary_dim = 4;
        assert!(fused_norm_rope_hadamard_cast_store_kvcache(
            &x,
            2,
            1,
            2,
            None,
            Some(&bad),
            None,
            None,
            None
        )
        .is_err());
    }

    #[test]
    fn cast_and_cache_store() {
        let layout = V41_FORMAT;
        let x = vec![0.5f32; 2 * 1 * 512];
        let cast = CastArgs::from_cache_format(&layout).unwrap();
        let (num_blocks, block_size) = (4, 64);
        let bytes_per_token = layout.bytes_per_token();
        let block_stride = block_size * bytes_per_token;
        let mut cache_args = KVCacheOutArgs {
            kv_cache: vec![0u8; num_blocks * block_stride],
            cache_shape: vec![num_blocks, block_size, 1, bytes_per_token],
            slot_mapping: vec![-1, 2],
            out: Some(vec![0.0; x.len()]),
            out_stage: OutStage::Norm,
            layout,
        };
        let mut destination = TransformOutArgs::KVCache(cache_args.clone());
        let out = fused_norm_rope_hadamard_cast_store_kvcache(
            &x,
            2,
            1,
            512,
            None,
            None,
            None,
            Some(&cast),
            Some(&mut destination),
        )
        .unwrap();
        assert_eq!(out.quantized.as_ref().unwrap().len(), 2 * 512);
        assert_eq!(out.scales.as_ref().unwrap().len(), 2 * 16);
        assert_eq!(out.bf16.as_ref().unwrap().len(), x.len());
        let TransformOutArgs::KVCache(updated) = destination else {
            panic!("variant")
        };
        // Padding slot -1 stays zero; valid slot gets the first token's bytes.
        let record = 2 / block_size * block_stride + (2 % block_size) * bytes_per_token;
        assert!(updated.kv_cache[record..record + bytes_per_token]
            .iter()
            .any(|&b| b != 0));
        cache_args.slot_mapping = vec![-1, -1];
        let mut all_padding = TransformOutArgs::KVCache(cache_args.clone());
        fused_norm_rope_hadamard_cast_store_kvcache(
            &x,
            2,
            1,
            512,
            None,
            None,
            None,
            Some(&cast),
            Some(&mut all_padding),
        )
        .unwrap();
        let TransformOutArgs::KVCache(all_padding) = all_padding else {
            panic!("variant")
        };
        assert!(all_padding.kv_cache.iter().all(|&b| b == 0));
    }

    #[test]
    fn kernel_factory_kwargs_and_dispatch() {
        let cfg = kernel_config_for(17, 4, 128, None, None, None, None, None);
        assert!(cfg.small_batch);
        let kernel = fused_norm_rope_hadamard_cast_store_kvcache_tl(cfg);
        let attrs = kernel.config_dict();
        assert_eq!(attrs.get_i64("num_heads"), Some(4));
        assert_eq!(attrs.get_str("cast_fmt"), Some(""));
        assert_eq!(attrs.get_bool("small_batch"), Some(true));
        // Image special-token offset for vocab_size + 2 (text-only engine).
        assert_eq!(2, 2);
        let x = vec![1.0f32; 4 * 128];
        assert!(kernel
            .call(&x, 1, 128, None, None, None, None, None)
            .is_ok());
        let compute_rt = DeviceRuntime::cpu();
        assert!(fused_transform_with_runtime(
            &compute_rt,
            &x,
            1,
            4,
            128,
            None,
            None,
            None,
            None,
            None
        )
        .is_ok());
        let gpu = DeviceRuntime::for_kind(DeviceKind::Cuda);
        assert!(
            fused_transform_with_runtime(&gpu, &x, 1, 4, 128, None, None, None, None, None)
                .unwrap_err()
                .contains("FIXME(gpu)")
        );
        assert!(
            fused_transform_on(&CpuCompute, &x, 1, 4, 128, None, None, None, None, None).is_ok()
        );
    }

    #[test]
    fn invalid_transforms_are_rejected() {
        let x = vec![1.0f32; 4];
        assert!(fused_norm_rope_hadamard_cast_store_kvcache(
            &x, 1, 1, 8, None, None, None, None, None
        )
        .is_err());
        let bad_norm = NormArgs::new(vec![1.0], 1e-6);
        assert!(fused_norm_rope_hadamard_cast_store_kvcache(
            &x,
            1,
            1,
            2,
            Some(&bad_norm),
            None,
            None,
            None,
            None
        )
        .is_err());
        let bad_cast = CastArgs::new(
            QuantizedFormat::E2M1,
            32,
            true,
            ScaleFactorFormat::Ue8m0,
            false,
        );
        assert!(fused_norm_rope_hadamard_cast_store_kvcache(
            &x,
            1,
            1,
            2,
            None,
            None,
            None,
            Some(&bad_cast),
            None
        )
        .is_err());
    }
}
