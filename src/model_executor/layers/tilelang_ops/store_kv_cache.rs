//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/store_kv_cache.py
//!
//! store_kv_cache scatters one BF16 token per valid slot into a paged cache:
//! block = slot // block_size, offset = slot % block_size, and slot == -1 is
//! padding. slot 0 is special in the PyTorch reference: after scattering, the
//! first token that targeted slot 0 is restored into cache[0, 0] so multiple
//! padding tokens cannot corrupt it. The quantized sections are carried as f32
//! host values (code and scale) instead of packed FP4/FP8 bytes; layout
//! metadata (bytes_per_token, num_scales, element sizes) is reproduced exactly.
//! FIXME(gpu): ops.store_kv_cache_tl, ref_cast_from_bf16 FP4/FP8 quantization,
//! guarded byte backings and CUDA/NPU allocation have no GPU implementation.

use crate::device::{ComputeBackend, DeviceRuntime};
#[cfg(test)]
use crate::device::{CpuCompute, DeviceKind};

/// quantized_dtype from cache_common.py.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizedDtype {
    E2M1,
    E4M3,
}

impl QuantizedDtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::E2M1 => "e2m1",
            Self::E4M3 => "e4m3",
        }
    }
}

/// sf_format from cache_common.py.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleFormat {
    Ue8m0,
    E4M3,
    Fp32,
}

impl ScaleFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ue8m0 => "ue8m0",
            Self::E4M3 => "e4m3",
            Self::Fp32 => "fp32",
        }
    }
}

/// KVCacheFormat from cache_common.py, with a static note string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCacheLayout {
    pub quantized_dtype: Option<QuantizedDtype>,
    pub quantized_elements: usize,
    pub elements_per_sf: usize,
    pub bf16_elements: usize,
    pub do_cast: bool,
    pub sf_format: Option<ScaleFormat>,
    pub note: &'static str,
    pub token_interleaved: bool,
}

pub const V41_FORMAT: KvCacheLayout = KvCacheLayout {
    quantized_dtype: Some(QuantizedDtype::E4M3),
    quantized_elements: 512,
    elements_per_sf: 32,
    bf16_elements: 0,
    do_cast: true,
    sf_format: Some(ScaleFormat::Ue8m0),
    note: "V41, main/swa kv.",
    token_interleaved: true,
};

pub const V41_FP4_FORMAT: KvCacheLayout = KvCacheLayout {
    quantized_dtype: Some(QuantizedDtype::E2M1),
    quantized_elements: 512,
    elements_per_sf: 16,
    bf16_elements: 0,
    do_cast: true,
    sf_format: Some(ScaleFormat::E4M3),
    note: "V41, FP4 main kv.",
    token_interleaved: true,
};

pub const FP4_INDEX_KV_FORMAT: KvCacheLayout = KvCacheLayout {
    quantized_dtype: Some(QuantizedDtype::E2M1),
    quantized_elements: 128,
    elements_per_sf: 32,
    bf16_elements: 0,
    do_cast: false,
    sf_format: Some(ScaleFormat::Ue8m0),
    note: "V4/V41, index kv.",
    token_interleaved: false,
};

pub const FP8_FLOAT32_SF_INDEX_KV_FORMAT: KvCacheLayout = KvCacheLayout {
    quantized_dtype: Some(QuantizedDtype::E4M3),
    quantized_elements: 128,
    elements_per_sf: 128,
    bf16_elements: 0,
    do_cast: false,
    sf_format: Some(ScaleFormat::Fp32),
    note: "V4, per token fp32 sf index kv.",
    token_interleaved: false,
};

pub const MXFP8_INDEX_KV_FORMAT: KvCacheLayout = KvCacheLayout {
    quantized_dtype: Some(QuantizedDtype::E4M3),
    quantized_elements: 128,
    elements_per_sf: 32,
    bf16_elements: 0,
    do_cast: false,
    sf_format: Some(ScaleFormat::Ue8m0),
    note: "V41, index kv.",
    token_interleaved: false,
};

pub const PLAIN_BF16_FORMAT: KvCacheLayout = KvCacheLayout {
    quantized_dtype: None,
    quantized_elements: 0,
    elements_per_sf: 0,
    bf16_elements: 512,
    do_cast: false,
    sf_format: None,
    note: "Plain BF16 kv.",
    token_interleaved: false,
};

impl KvCacheLayout {
    pub fn validate(&self) -> Result<(), String> {
        match self.quantized_dtype {
            None => {
                if self.quantized_elements != 0
                    || self.elements_per_sf != 0
                    || self.sf_format.is_some()
                {
                    return Err(format!(
                        "store_kv_cache: inconsistent unquantized layout {}",
                        self.note
                    ));
                }
            }
            Some(_) => {
                if self.quantized_elements == 0
                    || self.elements_per_sf == 0
                    || self.sf_format.is_none()
                {
                    return Err(format!(
                        "store_kv_cache: inconsistent quantized layout {}",
                        self.note
                    ));
                }
                if self.bf16_elements != 0 {
                    return Err(
                        "Mixed quantized/BF16 KV caches are no longer supported".to_string()
                    );
                }
                if self.do_cast && !self.token_interleaved {
                    return Err("Main/SWA KV caches must be token-interleaved".to_string());
                }
            }
        }
        Ok(())
    }

    pub fn num_elements(&self) -> usize {
        self.quantized_elements + self.bf16_elements
    }

    pub fn quantized_bytes(&self) -> usize {
        match self.quantized_dtype {
            None => 0,
            Some(QuantizedDtype::E2M1) => self.quantized_elements / 2,
            Some(QuantizedDtype::E4M3) => self.quantized_elements,
        }
    }

    pub fn num_scales(&self) -> usize {
        match self.quantized_dtype {
            None => 0,
            Some(_) => (self.quantized_elements + self.elements_per_sf - 1) / self.elements_per_sf,
        }
    }

    pub fn sf_element_size(&self) -> usize {
        match self.sf_format {
            None => 0,
            Some(ScaleFormat::Ue8m0 | ScaleFormat::E4M3) => 1,
            Some(ScaleFormat::Fp32) => 4,
        }
    }

    pub fn sf_bytes(&self) -> usize {
        self.num_scales() * self.sf_element_size()
    }

    pub fn bytes_per_token(&self) -> usize {
        self.quantized_bytes() + self.sf_bytes() + self.bf16_elements * 2
    }
}

/// Typed views of the three logical cache sections, using f32 carriers for
/// quantized codes and scale factors instead of packed device bytes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KvCacheSections {
    pub quantized_data: Vec<f32>,
    pub sf_data: Vec<f32>,
    pub bf16_data: Vec<f32>,
}

impl KvCacheSections {
    /// Allocate zero-filled sections for [num_blocks, block_size, *].
    pub fn zeros(
        num_blocks: usize,
        block_size: usize,
        layout: &KvCacheLayout,
    ) -> Result<Self, String> {
        layout.validate()?;
        let tokens = num_blocks * block_size;
        Ok(Self {
            quantized_data: vec![0.0; tokens * layout.quantized_elements],
            sf_data: vec![0.0; tokens * layout.num_scales()],
            bf16_data: vec![0.0; tokens * layout.bf16_elements],
        })
    }

    fn check(&self, block_size: usize, layout: &KvCacheLayout) -> Result<usize, String> {
        if block_size == 0 {
            return Err("store_kv_cache: block_size must be positive".to_string());
        }
        let rows = if layout.quantized_dtype.is_some() {
            self.quantized_data
                .len()
                .checked_div(layout.quantized_elements.max(1))
        } else {
            self.bf16_data
                .len()
                .checked_div(layout.bf16_elements.max(1))
        }
        .filter(|&r| r > 0)
        .ok_or("store_kv_cache: cache section is empty")?;
        if rows % block_size != 0
            || self.sf_data.len() != rows * layout.num_scales()
            || self.bf16_data.len() != rows * layout.bf16_elements
            || (layout.quantized_dtype.is_some()
                && self.quantized_data.len() != rows * layout.quantized_elements)
        {
            return Err("store_kv_cache: cache section shape mismatch".to_string());
        }
        Ok(rows / block_size)
    }
}

/// ref_cast_from_bf16 host stand-in: split each row into a code section and a
/// per-group scale section. Real FP4/FP8 byte packing is device-only.
fn encode(kv: &[f32], layout: &KvCacheLayout) -> Result<KvCacheSections, String> {
    layout.validate()?;
    let n = kv.len() / layout.num_elements();
    if n == 0 || kv.len() != n * layout.num_elements() {
        return Err("store_kv_cache: kv shape mismatch".to_string());
    }
    let mut out = KvCacheSections::zeros(n, 1, layout)?;
    for row in 0..n {
        let src = &kv[row * layout.num_elements()..(row + 1) * layout.num_elements()];
        if layout.quantized_dtype.is_none() {
            out.bf16_data[row * layout.bf16_elements..(row + 1) * layout.bf16_elements]
                .copy_from_slice(src);
            continue;
        }
        let max_code = match layout.quantized_dtype.unwrap() {
            QuantizedDtype::E2M1 => 6.0f32,
            QuantizedDtype::E4M3 => 448.0f32,
        };
        for g in 0..layout.num_scales() {
            let begin = g * layout.elements_per_sf;
            let end = (begin + layout.elements_per_sf).min(layout.quantized_elements);
            let amax = src[begin..end].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let scale = amax / max_code;
            out.sf_data[row * layout.num_scales() + g] = scale;
            if scale > 0.0 {
                for (c, &v) in src[begin..end].iter().enumerate() {
                    out.quantized_data[row * layout.quantized_elements + begin + c] = v / scale;
                }
            }
        }
    }
    Ok(out)
}

fn masked_store(
    dst: &mut [f32],
    width: usize,
    token_rows: usize,
    slots: &[i32],
    encoded: &[f32],
) -> Result<(), String> {
    if slots.is_empty() {
        return Ok(());
    }
    let old_zero = dst[..width].to_vec();
    for (i, &slot) in slots.iter().enumerate() {
        if slot < 0 {
            continue;
        }
        if slot as usize >= token_rows {
            return Err(format!(
                "store_kv_cache: slot {slot} exceeds cache rows {token_rows}"
            ));
        }
        let base = slot as usize * width;
        dst[base..base + width].copy_from_slice(&encoded[i * width..(i + 1) * width]);
    }
    // HACK from the Python reference: keep the first token targeting slot 0.
    if let Some(first) = slots.iter().position(|&s| s == 0) {
        dst[..width].copy_from_slice(&encoded[first * width..(first + 1) * width]);
    } else {
        dst[..width].copy_from_slice(&old_zero);
    }
    Ok(())
}

/// store_kv_cache_ref: PyTorch reference control flow on host value carriers.
pub fn store_kv_cache_ref(
    kv: &[f32],
    cache: &mut KvCacheSections,
    slot_mapping: &[i32],
    layout: &KvCacheLayout,
    block_size: usize,
) -> Result<(), String> {
    let n = slot_mapping.len();
    if kv.len() != n * layout.num_elements() {
        return Err(format!(
            "store_kv_cache: expected kv [{n}, {}], got {}",
            layout.num_elements(),
            kv.len()
        ));
    }
    let num_blocks = cache.check(block_size, layout)?;
    if n == 0 {
        return Ok(());
    }
    if let Some(&bad) = slot_mapping.iter().find(|&&s| s < -1) {
        return Err(format!(
            "store_kv_cache: slot {bad} is not -1 or a valid slot"
        ));
    }
    let encoded = encode(kv, layout)?;
    let rows = num_blocks * block_size;
    if !cache.quantized_data.is_empty() {
        masked_store(
            &mut cache.quantized_data,
            layout.quantized_elements,
            rows,
            slot_mapping,
            &encoded.quantized_data,
        )?;
    }
    if !cache.sf_data.is_empty() {
        masked_store(
            &mut cache.sf_data,
            layout.num_scales(),
            rows,
            slot_mapping,
            &encoded.sf_data,
        )?;
    }
    if !cache.bf16_data.is_empty() {
        masked_store(
            &mut cache.bf16_data,
            layout.bf16_elements,
            rows,
            slot_mapping,
            &encoded.bf16_data,
        )?;
    }
    Ok(())
}

/// store_kv_cache: production entry point (CPU host path).
pub fn store_kv_cache(
    kv: &[f32],
    cache: &mut KvCacheSections,
    slot_mapping: &[i32],
    layout: &KvCacheLayout,
    block_size: usize,
) -> Result<(), String> {
    store_kv_cache_ref(kv, cache, slot_mapping, layout, block_size)
}

/// Typed stand-in for ops.store_kv_cache_tl(layout, block_size).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreKvCacheKernel {
    pub layout: KvCacheLayout,
    pub block_size: usize,
}

impl StoreKvCacheKernel {
    pub fn call(
        &self,
        kv: &[f32],
        cache: &mut KvCacheSections,
        slot_mapping: &[i32],
    ) -> Result<(), String> {
        store_kv_cache(kv, cache, slot_mapping, &self.layout, self.block_size)
    }
}

/// ops.store_kv_cache_tl(layout, block_size) factory (fp4 strides are folded
/// into the layout's quantized_elements and elements_per_sf on the host).
pub fn store_kv_cache_tl(
    layout: KvCacheLayout,
    block_size: usize,
) -> Result<StoreKvCacheKernel, String> {
    layout.validate()?;
    if block_size == 0 {
        return Err("store_kv_cache_tl: block_size must be positive".to_string());
    }
    Ok(StoreKvCacheKernel { layout, block_size })
}

fn ensure_cpu<B: ComputeBackend + ?Sized>(compute: &B) -> Result<(), String> {
    if compute.kind().is_gpu() {
        Err(format!(
            "FIXME(gpu): store_kv_cache needs a {:?} TileLang kernel",
            compute.kind()
        ))
    } else {
        Ok(())
    }
}

/// Backend-aware entry point.
pub fn store_kv_cache_on<B: ComputeBackend + ?Sized>(
    compute: &B,
    kv: &[f32],
    cache: &mut KvCacheSections,
    slot_mapping: &[i32],
    layout: &KvCacheLayout,
    block_size: usize,
) -> Result<(), String> {
    ensure_cpu(compute)?;
    store_kv_cache(kv, cache, slot_mapping, layout, block_size)
}

/// Same through a DeviceRuntime.
pub fn store_kv_cache_with_runtime(
    runtime: &DeviceRuntime,
    kv: &[f32],
    cache: &mut KvCacheSections,
    slot_mapping: &[i32],
    layout: &KvCacheLayout,
    block_size: usize,
) -> Result<(), String> {
    store_kv_cache_on(
        runtime.compute.as_ref(),
        kv,
        cache,
        slot_mapping,
        layout,
        block_size,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_properties_match_cache_common() {
        for (l, qbytes, scales, sbytes, bpt) in [
            (V41_FORMAT, 512, 16, 16, 528),
            (V41_FP4_FORMAT, 256, 32, 32, 288),
            (FP4_INDEX_KV_FORMAT, 64, 4, 4, 68),
            (FP8_FLOAT32_SF_INDEX_KV_FORMAT, 128, 1, 4, 132),
            (MXFP8_INDEX_KV_FORMAT, 128, 4, 4, 132),
            (PLAIN_BF16_FORMAT, 0, 0, 0, 1024),
        ] {
            assert_eq!(l.quantized_bytes(), qbytes, "{}", l.note);
            assert_eq!(l.num_scales(), scales, "{}", l.note);
            assert_eq!(l.sf_bytes(), sbytes, "{}", l.note);
            assert_eq!(l.bytes_per_token(), bpt, "{}", l.note);
            assert_eq!(l.num_elements(), l.quantized_elements + l.bf16_elements);
        }
        assert_eq!(V41_FORMAT.sf_element_size(), 1);
        assert_eq!(FP8_FLOAT32_SF_INDEX_KV_FORMAT.sf_element_size(), 4);
        assert!(KvCacheLayout {
            bf16_elements: 64,
            ..V41_FORMAT
        }
        .validate()
        .is_err());
        assert!(KvCacheLayout {
            token_interleaved: false,
            ..V41_FORMAT
        }
        .validate()
        .is_err());
    }

    #[test]
    fn plain_bf16_store_and_slot_zero_preservation() {
        let layout = PLAIN_BF16_FORMAT;
        let block_size = 4;
        let mut cache = KvCacheSections::zeros(3, block_size, &layout).unwrap();
        cache.bf16_data[0] = -999.0; // slot 0 before the store
        let kv: Vec<f32> = (0..4)
            .flat_map(|r| vec![r as f32; layout.num_elements()])
            .collect();
        let slots = vec![0, 1, -1, 9]; // 9 -> block 2, offset 1
        store_kv_cache(&kv, &mut cache, &slots, &layout, block_size).unwrap();
        let width = layout.num_elements();
        assert_eq!(cache.bf16_data[..width], vec![0.0; width]);
        assert_eq!(cache.bf16_data[width..2 * width], vec![1.0; width]);
        assert_eq!(cache.bf16_data[9 * width..10 * width], vec![3.0; width]);
        assert_eq!(cache.bf16_data[4 * width..5 * width], vec![0.0; width]); // -1 skipped
                                                                             // Multiple tokens targeting slot 0: the first one wins.
        let kv2: Vec<f32> = (0..3).flat_map(|r| vec![10.0 + r as f32; width]).collect();
        store_kv_cache(&kv2, &mut cache, &[0, 2, 0], &layout, block_size).unwrap();
        assert_eq!(cache.bf16_data[..width], vec![10.0; width]);
        assert_eq!(cache.bf16_data[2 * width..3 * width], vec![11.0; width]);
    }

    #[test]
    fn quantized_sections_and_invalid_slots() {
        let layout = FP4_INDEX_KV_FORMAT;
        let block_size = 32;
        let mut cache = KvCacheSections::zeros(2, block_size, &layout).unwrap();
        let kv: Vec<f32> = (0..2)
            .flat_map(|r| (0..layout.num_elements()).map(move |c| (r * 100 + c) as f32))
            .collect();
        store_kv_cache(&kv, &mut cache, &[0, 40], &layout, block_size).unwrap();
        assert_eq!(
            cache.quantized_data.len(),
            2 * block_size * layout.quantized_elements
        );
        assert_eq!(cache.sf_data.len(), 2 * block_size * layout.num_scales());
        assert!(cache.sf_data[..layout.num_scales()]
            .iter()
            .any(|&v| v > 0.0));
        assert_eq!(cache.quantized_data[0], 0.0); // first element of row 0
        assert!(cache.quantized_data[40 * layout.quantized_elements] > 0.0);
        assert!(store_kv_cache(&kv, &mut cache, &[-2], &layout, block_size).is_err());
        assert!(store_kv_cache(&kv, &mut cache, &[1000], &layout, block_size).is_err());
        assert!(store_kv_cache(&[], &mut cache, &[], &layout, block_size).is_ok());
    }

    #[test]
    fn factory_and_backend_dispatch() {
        let layout = MXFP8_INDEX_KV_FORMAT;
        let k = store_kv_cache_tl(layout, 64).unwrap();
        assert_eq!(k.block_size, 64);
        let mut cache = KvCacheSections::zeros(1, 64, &layout).unwrap();
        let kv = vec![0.5f32; layout.num_elements()];
        assert!(k.call(&kv, &mut cache, &[0]).is_ok());
        assert!(store_kv_cache_tl(layout, 0).is_err());
        let rt = DeviceRuntime::cpu();
        assert!(store_kv_cache_with_runtime(&rt, &kv, &mut cache, &[1], &layout, 64).is_ok());
        assert!(store_kv_cache_on(&CpuCompute, &kv, &mut cache, &[1], &layout, 64).is_ok());
        let gpu = DeviceRuntime::for_kind(DeviceKind::Cuda);
        assert!(
            store_kv_cache_with_runtime(&gpu, &kv, &mut cache, &[1], &layout, 64)
                .unwrap_err()
                .contains("FIXME(gpu)")
        );
    }
}
