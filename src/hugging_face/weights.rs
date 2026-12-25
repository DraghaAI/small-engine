//! Ported from Python: `dragha_engine/hugging_face/weights.py`.
//!
//! Load weights from HF safetensors into a CPU-representable parameter map.
//! Validate shard integrity before building coverage, and validate that every
//! target parameter is covered before loading. Quantized weights require a
//! matching scale; experts and PLE shards use the aggregation channels
//! described in the original module:
//!
//! 1. per-parameter coverage, including Qwen4 `mlp.shared_expert` and PLE
//!    projections / I64 hash constants passed through unchanged;
//! 2. routed experts, aggregated by layer (all experts plus their F32
//!    `[128,128]`-block `weight_scale_inv` scales);
//! 3. PLE n-gram shards, read row by row over this rank's row range with the
//!    shared BF16 scalar `weight_scale` (dequant `fp8 * weight_scale`).
//!
//! Python `torch.Tensor` / device copies become `Vec<u8>` byte buffers plus
//! `LoadedParam` metadata; Qwen4 routed-expert `F32` block scales and PLE
//! `BF16` scalar scales are accepted alongside legacy `F8_E8M0` row-block
//! scales (`2^(bits-127)` lossless restore still applies to the legacy path).
//! Native `ue8m0` packing is represented by
//! `crate::hugging_face::parameters::collect_ue8m0_sf` (selection phase only).
//! The raw reader also supports bounded staging for native CUDA uploads.
//! FIXME(gpu): the `batched_transpose_weight_sf` layout-transform JIT kernel
//! is not wired in the CUDA shim yet; the device weight store keeps raw scale
//! bytes on device alongside the packed weights.
//! FIXME(gpu): `torch.cuda.synchronize` / memory accounting in
//! `log_load_phase` is replaced by wall-clock timing only.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
#[cfg(feature = "cuda")]
use std::sync::Arc;
use std::time::Instant;

use serde_json::{Map, Value};

use crate::attrdict::AttrDict;
use crate::dtype::{
    bf16_to_f32, decode_fp8_block_scaled_into, decode_nf4_interleaved_row_into, f16_to_f32,
    f32_to_bf16, fp8_e4m3_to_f32, nf4_interleaved_row_bytes, NF4_BLOCK_SIZE,
};
use crate::hugging_face::names::{
    dense_fp8_scale_name, dense_fp8_weight_name, fused_projection_sources, hf_layer_module_prefix,
    hf_to_model, is_dense_fp8_name, is_ple_nf4_name, plan_ple_shards, ple_nf4_channel_scales_name,
    ple_nf4_codebook_name, ple_nf4_shard_name, ple_scale_name, resolve_hf_name, scale_name,
};
use crate::hugging_face::parameters::{
    collect_ue8m0_sf, DType, Device as ScaleDevice, Fp8Param, ScaleTensor, Ue8m0Plan,
};
use crate::logger::init_logger;

pub const INDEX_FILE: &str = "model.safetensors.index.json";
pub const SINGLE_SHARD_FILE: &str = "model.safetensors";

/// Root 'config.json' key of the Sprint 35.1.2 dense FP8 pack marker.
pub const DENSE_FP8_PACK_MARKER_KEY: &str = "dragha_engine_dense_fp8_pack";
/// Block edge of the dense FP8 pack ('fp8_e4m3_block128'): scales are
/// '[ceil(N/128), ceil(K/128)]' in N-block/K-block layout.
pub const DENSE_FP8_BLOCK: usize = 128;
const DENSE_FP8_PACK_VERSION: u64 = 1;
const DENSE_FP8_PACK_FORMAT: &str = "fp8_e4m3_block128";
const DENSE_FP8_PACK_SCALE_LAYOUT: &str = "nblock_kblock";

/// Root `config.json` key of the Sprint 35.4 NF4-PLE pack marker.
pub const PLE_NF4_PACK_MARKER_KEY: &str = "dragha_engine_ple_nf4_pack";
const PLE_NF4_PACK_VERSION: u64 = 1;
const PLE_NF4_PACK_FORMAT: &str = "nf4_block32_chan_rms";
const PLE_NF4_PACK_LAYOUT: &str = "interleaved_row";

/// Validated metadata parsed from `config.json`'s `dragha_engine_ple_nf4_pack` marker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleNf4PackMarker {
    pub dim: usize,
    pub row_bytes: usize,
    pub codebook_kind: String,
}

// ---------------------------------------------------------------------------
// Coverage (frozen dataclass in Python)
// ---------------------------------------------------------------------------

/// Validated HF index and parameter groups used throughout model loading.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HFCoverage {
    /// Validated HF index, shared by all loading phases.
    pub weight_map: HashMap<String, String>,
    /// model_name -> HF tensor names (1 or 2).
    pub tensors: HashMap<String, Vec<String>>,
    /// model_name -> per-expert HF names ordered by expert index.
    pub expert_tensors: HashMap<String, Vec<Vec<String>>>,
    /// model_name -> HF weight name for huge Engram tables.
    pub engram_tables: HashMap<String, String>,
    /// Aggregated PLE tables. Unlike the legacy rank-local channel this maps
    /// one target to the complete shard sequence in checkpoint index order.
    pub ple_tables: HashMap<String, Vec<String>>,
    /// tied model target -> loaded model source.
    pub aliases: HashMap<String, String>,
}

impl HFCoverage {
    /// Python `model_names()`.
    pub fn model_names(&self) -> HashSet<String> {
        let mut out: HashSet<String> = self.tensors.keys().cloned().collect();
        out.extend(self.expert_tensors.keys().cloned());
        out.extend(self.engram_tables.keys().cloned());
        out.extend(self.ple_tables.keys().cloned());
        out.extend(self.aliases.keys().cloned());
        out
    }

    /// Equivalent of `dataclasses.replace(coverage, aliases=...)`.
    pub fn with_aliases(&self, aliases: HashMap<String, String>) -> Self {
        Self {
            aliases,
            ..self.clone()
        }
    }
}

/// Per-expert tensors are aggregated by layer, not by the per-parameter path.
/// Qwen4 shared experts (`mlp.shared_expert.*`, `mlp.shared_expert_gate`) are
/// ordinary BF16 tensors, not routed experts.
pub fn is_expert(name: &str) -> bool {
    name.contains(".experts.") && !name.contains("shared_expert")
}

/// A PLE FP8 n-gram shard (`...ngram_embedding.shard_{N}.weight`); other PLE
/// tensors (projections, the BF16 scalar `weight_scale`, I64 hash constants)
/// are ordinary weights. (Keeps the historical `is_engram_table` name.)
pub fn is_engram_table(name: &str) -> bool {
    name.ends_with("engram.embed.weight")
        || (name.contains("ngram_embedding.shard_") && name.ends_with(".weight"))
}

/// Parse Qwen4 `layers.{L}.mlp.experts.{E}.{gate_proj,up_proj,down_proj}.weight`
/// and `mtp.layers.{i}.mlp.experts.{E}.*.weight` expert tensor names
/// (regex-free port of `_HF_EXPERT_RE`). Returns `(prefix, expert index,
/// gate_proj|up_proj|down_proj)`. The `prefix` matches
/// [`hf_layer_module_prefix`] (`layers.{L}` or `mtp.layers.{i}`).
pub fn parse_expert_name(name: &str) -> Option<(String, usize, &'static str)> {
    let name = name.strip_prefix("model.language_model.").unwrap_or(name);
    let name = name.strip_prefix("model.").unwrap_or(name);
    let (prefix, rest) = if let Some(rest) = name.strip_prefix("mtp.layers.") {
        let dot = rest.find('.')?;
        let (digits, after) = rest.split_at(dot);
        let layer = digits.parse::<usize>().ok()?;
        (format!("mtp.layers.{layer}"), &after[1..])
    } else if let Some(rest) = name.strip_prefix("layers.") {
        let dot = rest.find('.')?;
        let (digits, after) = rest.split_at(dot);
        let layer = digits.parse::<usize>().ok()?;
        (format!("layers.{layer}"), &after[1..])
    } else {
        return None;
    };
    let mut parts = rest.split('.');
    let (mlp, experts, expert, which, weight) = (
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
    );
    if parts.next().is_some() {
        return None;
    }
    if mlp != "mlp" || experts != "experts" || weight != "weight" {
        return None;
    }
    let expert = expert.parse::<usize>().ok()?;
    let which = match which {
        "gate_proj" => "gate_proj",
        "up_proj" => "up_proj",
        "down_proj" => "down_proj",
        _ => return None,
    };
    Some((prefix, expert, which))
}

fn cfg_i64(gpt_cfg: &AttrDict, key: &str) -> Result<i64, String> {
    gpt_cfg
        .get_i64(key)
        .ok_or_else(|| format!("gpt_cfg.{key} is missing"))
}

/// True when any FP8 scale companion is present in the available-name set:
/// `.weight_scale_inv` (routed experts), per-shard `.weight_scale`, or the
/// single shared PLE `ngram_embedding.weight_scale`.
fn has_scale_companion(available: &HashSet<String>, weight: &str) -> bool {
    if available.contains(&scale_name(weight)) || available.contains(&ple_scale_name(weight)) {
        return true;
    }
    ple_shared_scale_name(weight).is_some_and(|shared| available.contains(&shared))
}

/// Aggregate routed experts by layer: a layer is coverable only when the
/// `gate_proj`/`up_proj`/`down_proj` weights and FP8 scale companion
/// (`.weight_scale_inv`, falling back to `.weight_scale`) of **all** experts
/// in it are local. `gate_proj` + `up_proj` stream as fused `linear1`,
/// `down_proj` as `linear2`.
pub fn scan_expert_coverage(
    available: &HashSet<String>,
    gpt_cfg: &AttrDict,
) -> HashMap<String, Vec<Vec<String>>> {
    let mut layers: HashMap<String, HashMap<usize, HashMap<String, String>>> = HashMap::new();
    let mut names: Vec<&String> = available.iter().collect();
    names.sort();
    for name in names {
        let Some((prefix, expert, which)) = parse_expert_name(name) else {
            continue;
        };
        // Qwen4 FP8 companions: `.weight_scale_inv` (F32 blocks) for routed
        // experts, `.weight_scale` (BF16 scalar, per-shard or shared) for PLE.
        if !has_scale_companion(available, name) {
            continue;
        }
        layers
            .entry(prefix)
            .or_default()
            .entry(expert)
            .or_default()
            .insert(which.to_string(), name.clone());
    }

    let n_layer = cfg_i64(gpt_cfg, "num_hidden_layers").unwrap_or(0).max(0) as usize;
    let default_expected = gpt_cfg
        .get_object("moe")
        .and_then(|m| m.get("num_experts").or_else(|| m.get("n_routed_experts")))
        .and_then(Value::as_i64)
        .or_else(|| gpt_cfg.get_i64("num_experts"))
        .unwrap_or(0);
    let mut out = HashMap::new();
    for (prefix, experts) in layers {
        let mut ids: Vec<usize> = experts.keys().copied().collect();
        ids.sort_unstable();
        if ids.iter().enumerate().any(|(i, &id)| i != id) {
            continue; // non-contiguous indices: layer is not fully covered
        }
        if ids.is_empty() || experts.values().any(|per| per.len() != 3) {
            continue;
        }
        let expected = if prefix.starts_with("mtp.") {
            gpt_cfg
                .get_object("dflash_cfg")
                .and_then(|d| d.get("moe"))
                .and_then(Value::as_object)
                .and_then(|m| m.get("n_routed_experts"))
                .and_then(Value::as_i64)
                .unwrap_or(default_expected)
        } else {
            default_expected
        };
        if ids.len() as i64 != expected {
            continue;
        }
        let module_prefix = match hf_layer_module_prefix(&prefix, n_layer as u64) {
            Ok(p) => p,
            Err(_) => continue,
        };
        let linear1: Vec<Vec<String>> = ids
            .iter()
            .filter_map(|e| {
                let per = experts.get(e)?;
                Some(vec![
                    per.get("gate_proj")?.clone(),
                    per.get("up_proj")?.clone(),
                ])
            })
            .collect();
        let linear2: Vec<Vec<String>> = ids
            .iter()
            .filter_map(|e| Some(vec![experts.get(e)?.get("down_proj")?.clone()]))
            .collect();
        out.insert(format!("{module_prefix}experts.linear1.weight"), linear1);
        out.insert(format!("{module_prefix}experts.linear2.weight"), linear2);
    }
    out
}

/// PLE n-gram shard itself: model_name -> HF weight name (the shard's FP8
/// scale companion — per-shard `.weight_scale`, the shared
/// `ngram_embedding.weight_scale`, or `.weight_scale_inv` — must be local).
pub fn scan_engram_tables(available: &HashSet<String>, n_layer: usize) -> HashMap<String, String> {
    let mut names: Vec<&String> = available.iter().collect();
    names.sort();
    let mut tables = HashMap::new();
    for name in names {
        if !is_engram_table(name) || !has_scale_companion(available, name) {
            continue;
        }
        if let Some(model_name) = hf_to_model(name, n_layer as u64) {
            tables.insert(model_name, name.clone());
        }
    }
    tables
}

/// Qwen4 FP8 scale companion dtypes: legacy `F8_E8M0` row-block bytes,
/// F32 `[128,128]` `weight_scale_inv` blocks (routed experts), and BF16
/// `weight_scale` scalars (PLE shards).
fn is_fp8_scale_dtype(dtype: &str) -> bool {
    matches!(dtype, "F8_E8M0" | "F32" | "BF16")
}

/// Decode an FP8 scale companion to `f32` by dtype: legacy `F8_E8M0`
/// row-block bytes (`2^(bits-127)`), native LE `F32` `weight_scale_inv`
/// blocks, or native LE `BF16` `weight_scale` values.
fn decode_scale_f32(dtype: &str, bytes: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        "F8_E8M0" => Ok(ue8m0_bytes_to_f32(bytes)),
        "F32" => {
            if bytes.len() % 4 != 0 {
                return Err("F32 scale byte length is not a multiple of 4".to_string());
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "BF16" => {
            if bytes.len() % 2 != 0 {
                return Err("BF16 scale byte length is not a multiple of 2".to_string());
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        other => Err(format!("unsupported FP8 scale dtype {other}")),
    }
}

/// Pick the FP8 scale companion present in the HF index:
/// `.weight_scale_inv` (F32 `[128,128]` blocks, routed experts) first, then
/// `.weight_scale` (BF16 scalar, PLE shards — per-shard `shard_{N}.weight_scale`
/// or the single shared `ngram_embedding.weight_scale`), falling back to
/// per-shard `.weight_scale_inv`. `model.`-prefix alternates resolve at read
/// time; when nothing is indexed the primary `.weight_scale_inv` name is
/// returned so the error names it.
fn probe_scale_name(index: &HashMap<String, String>, weight: &str) -> String {
    let inv = scale_name(weight);
    if shard_of(index, &inv).is_ok() {
        return inv;
    }
    let plain = ple_scale_name(weight);
    if shard_of(index, &plain).is_ok() {
        return plain;
    }
    if let Some(shared) = ple_shared_scale_name(weight) {
        if shard_of(index, &shared).is_ok() {
            return shared;
        }
    }
    inv
}

/// The single BF16 scalar shared by all PLE n-gram shards:
/// `...ngram_embedding.shard_{N}.weight` -> `...ngram_embedding.weight_scale`.
/// Returns `None` for non-shard weights.
fn ple_shared_scale_name(weight: &str) -> Option<String> {
    let (head, tail) = weight.split_once("ngram_embedding.shard_")?;
    let dot = tail.find('.')?;
    if &tail[dot + 1..] != "weight" {
        return None;
    }
    Some(format!("{head}ngram_embedding.weight_scale"))
}

/// Map a validated index to complete ordinary, expert and PLE-shard groups.
pub fn build_coverage(
    weight_map: &HashMap<String, String>,
    gpt_cfg: &AttrDict,
) -> Result<HFCoverage, String> {
    let n_layer = cfg_i64(gpt_cfg, "num_hidden_layers")?;
    if n_layer < 0 {
        return Err("num_hidden_layers must be non-negative".to_string());
    }
    let n_layer = n_layer as usize;
    let available: HashSet<String> = weight_map.keys().cloned().collect();
    let mut tensors: HashMap<String, Vec<String>> = HashMap::new();
    let mut fused_sources = HashSet::new();
    let indexed = available.clone();
    // Sprint 35.1.2 dense FP8 and Sprint 35.4 NF4 PLE sidecars stay in
    // 'weight_map' (opt-in readers look them up there) but are never ordinary,
    // fused, expert or baseline FP8 PLE parameters.
    let ordinary_available: HashSet<String> = available
        .iter()
        .filter(|name| !is_dense_fp8_name(name) && !is_ple_nf4_name(name))
        .cloned()
        .collect();
    for name in &ordinary_available {
        let Some((target, sources)) = fused_projection_sources(name, n_layer as u64) else {
            continue;
        };
        let resolved = sources
            .iter()
            .map(|source| resolve_hf_name(source, &indexed).ok())
            .collect::<Option<Vec<_>>>();
        let Some(resolved) = resolved else {
            // Preserve legacy partial-parameter coverage. Complete Qwen4
            // fusions still validate every required source before loading.
            continue;
        };
        if resolved.iter().any(|source| fused_sources.contains(source)) {
            return Err(format!(
                "duplicate HF sources in projection fusion {target}"
            ));
        }
        fused_sources.extend(resolved.iter().cloned());
        tensors.insert(target, resolved);
    }
    let mut names: Vec<&String> = ordinary_available.iter().collect();
    names.sort();
    for name in names {
        // FP8 scale companions ride with their weight (experts / PLE-shard
        // channels) and dense FP8 sidecars are pack extras; neither is an
        // ordinary parameter.
        if is_dense_fp8_name(name)
            || is_ple_nf4_name(name)
            || name.ends_with(".scale")
            || name.ends_with(".weight_scale_inv")
            || name.ends_with(".weight_scale")
            || is_expert(name)
            || is_engram_table(name)
            || fused_sources.contains(name)
        {
            continue;
        }
        if let Some(model_name) = hf_to_model(name, n_layer as u64) {
            tensors.entry(model_name).or_default().push(name.clone());
        }
    }
    // Aggregate PLE shards by numeric index, never by HashMap replacement.
    let ple_layer = gpt_cfg
        .get_array("ple_layer_ids")
        .and_then(|layers| layers.first())
        .and_then(Value::as_u64)
        .and_then(|id| id.checked_sub(1))
        .unwrap_or(1) as usize;
    let has_ple = ordinary_available.iter().any(|name| {
        crate::hugging_face::names::parse_ple_shard_name(name)
            .is_some_and(|(prefix, _)| prefix == format!("layers.{ple_layer}"))
    });
    let mut ple_tables = HashMap::new();
    let mut ple_sources = HashSet::new();
    if has_ple {
        if let Some(expected) = gpt_cfg
            .get_i64("split_ngram_parts")
            .filter(|&count| count > 0)
            .map(|count| count as usize)
        {
            let plan = plan_ple_shards(&ordinary_available, n_layer as u64, ple_layer, expected)?;
            ple_sources = plan.sources.iter().cloned().collect();
            ple_tables.insert(plan.model_name, plan.sources);
        }
    }
    let legacy_tables: HashSet<String> =
        ordinary_available.difference(&ple_sources).cloned().collect();
    // Qwen4 shared experts are independent BF16 projections (no merge).
    Ok(HFCoverage {
        weight_map: weight_map.clone(),
        tensors,
        expert_tensors: scan_expert_coverage(&ordinary_available, gpt_cfg),
        engram_tables: scan_engram_tables(&legacy_tables, n_layer),
        ple_tables,
        aliases: HashMap::new(),
    })
}

// ---------------------------------------------------------------------------
// Scales, shard headers and the tensor reader
// ---------------------------------------------------------------------------

/// `F8_E8M0` (exponent only) -> `f32`: `value = 2^(bits - 127)`, lossless.
pub fn ue8m0_to_fp32(bits: u8) -> f32 {
    2.0f32.powi(bits as i32 - 127)
}

/// Decode a slice of packed `F8_E8M0` bytes to `f32` values.
pub fn ue8m0_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.iter().map(|&b| ue8m0_to_fp32(b)).collect()
}

/// Byte width of a safetensors dtype name (`_TensorReader._DTYPES`).
pub fn dtype_itemsize(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "F32" | "I32" => 4,
        "BF16" | "F16" | "I16" => 2,
        "F8_E4M3" | "F8_E8M0" | "I8" | "U8" | "BOOL" => 1,
        "I64" => 8,
        _ => return None,
    })
}

/// Index keys as a set, for `resolve_hf_name`.
pub fn index_keys(index: &HashMap<String, String>) -> HashSet<String> {
    index.keys().cloned().collect()
}

/// Return the indexed shard for a tensor name, with optional `model.` prefix.
pub fn shard_of(index: &HashMap<String, String>, name: &str) -> Result<String, String> {
    if let Some(shard) = index.get(name) {
        return Ok(shard.clone());
    }
    let keys = index_keys(index);
    let resolved = resolve_hf_name(name, &keys).map_err(|e| e.to_string())?;
    index
        .get(&resolved)
        .cloned()
        .ok_or_else(|| format!("tensor not in weight map: {name}"))
}

/// Group tensor names by their indexed shard.
pub fn group_by_shard(
    index: &HashMap<String, String>,
    names: &[String],
) -> Result<HashMap<String, Vec<String>>, String> {
    let mut grouped: HashMap<String, Vec<String>> = HashMap::new();
    for name in names {
        grouped
            .entry(shard_of(index, name)?)
            .or_default()
            .push(name.clone());
    }
    Ok(grouped)
}

/// Parsed safetensors header: tensor metadata plus the byte offset where the
/// data section starts.
#[derive(Clone, Debug)]
pub struct ShardHeader {
    pub shard: String,
    pub entries: Map<String, Value>,
    pub data_start: usize,
    pub file_len: usize,
}

/// A validated tensor byte range inside a shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

impl ShardHeader {
    /// Read and validate the 8-byte length prefix and JSON header of a shard.
    pub fn read(path: &Path) -> Result<Self, String> {
        let shard = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let file_len = std::fs::metadata(path)
            .map_err(|e| format!("cannot stat shard {shard}: {e}"))?
            .len() as usize;
        if file_len < 8 {
            return Err(format!("Invalid safetensors prefix in {shard}"));
        }
        // Map the header region instead of reading it into a heap Vec. Large
        // V4 shards carry multi-MB JSON headers (expert maps, attn_module_list);
        // an OS file view avoids doubling peak host RAM during coverage scans.
        let view = crate::utils::MmapView::open(path)
            .map_err(|e| format!("cannot map shard {shard}: {e}"))?;
        let bytes: &[u8] = view.as_ref();
        if bytes.len() < 8 {
            return Err(format!("Invalid safetensors prefix in {shard}"));
        }
        let mut prefix = [0u8; 8];
        prefix.copy_from_slice(&bytes[..8]);
        let header_size = u64::from_le_bytes(prefix) as usize;
        if header_size == 0 || header_size > 100_000_000 || header_size > file_len.saturating_sub(8)
        {
            return Err(format!("Invalid safetensors header size: {shard}"));
        }
        let header_bytes = bytes
            .get(8..8 + header_size)
            .ok_or_else(|| format!("short safetensors header in {shard}"))?;
        let entries: Map<String, Value> = serde_json::from_slice(header_bytes)
            .map_err(|e| format!("invalid safetensors header JSON in {shard}: {e}"))?;
        Ok(Self {
            shard,
            entries,
            data_start: 8 + header_size,
            file_len,
        })
    }

    /// Resolve and validate a tensor entry's dtype, shape and byte range.
    pub fn entry(&self, name: &str) -> Result<TensorEntry, String> {
        let entry = if let Some(entry) = self.entries.get(name) {
            entry
        } else {
            let keys = self.entries.keys().cloned().collect();
            let key = resolve_hf_name(name, &keys).map_err(|err| err.to_string())?;
            &self.entries[&key]
        };
        let dtype = entry
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{name}: missing dtype"))?
            .to_string();
        let itemsize =
            dtype_itemsize(&dtype).ok_or_else(|| format!("{name}: unsupported dtype {dtype}"))?;
        let shape = entry
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{name}: missing shape"))?
            .iter()
            .map(|v| v.as_u64().map(|n| n as usize).ok_or("invalid shape"))
            .collect::<Result<Vec<usize>, &str>>()
            .map_err(|e| format!("{name}: {e}"))?;
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{name}: missing data_offsets"))?;
        let start = offsets
            .first()
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("{name}: invalid start"))? as usize;
        let end = offsets
            .get(1)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("{name}: invalid end"))? as usize;
        let byte_len = shape
            .iter()
            .try_fold(itemsize, |bytes, &dim| bytes.checked_mul(dim))
            .ok_or_else(|| format!("{name}: tensor size overflow"))?;
        if start > end
            || end > self.file_len.saturating_sub(self.data_start)
            || end - start != byte_len
        {
            return Err(format!(
                "Invalid HF tensor byte range: {}:{name}",
                self.shard
            ));
        }
        Ok(TensorEntry {
            dtype,
            shape,
            start,
            end,
        })
    }
}

/// A decoded tensor buffer staged on the CPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Read validated HF byte ranges with ordinary file I/O, reusing shard handles.
#[derive(Debug)]
pub struct TensorReader {
    hf_dir: PathBuf,
    index: HashMap<String, String>,
    headers: HashMap<String, ShardHeader>,
}

impl TensorReader {
    pub fn new(hf_dir: &Path, index: &HashMap<String, String>) -> Self {
        Self {
            hf_dir: hf_dir.to_path_buf(),
            index: index.clone(),
            headers: HashMap::new(),
        }
    }

    /// The indexed weight map (used to probe which FP8 scale companion —
    /// `.weight_scale_inv` or `.weight_scale` — is present).
    pub fn index(&self) -> &HashMap<String, String> {
        &self.index
    }

    fn locate(&mut self, name: &str) -> Result<(String, usize, TensorEntry), String> {
        let shard = shard_of(&self.index, name)
            .map_err(|_| format!("tensor is referenced by no live indexed shard: {name}"))?;
        if !self.headers.contains_key(&shard) {
            let header = ShardHeader::read(&self.hf_dir.join(&shard))?;
            self.headers.insert(shard.clone(), header);
        }
        let header = self.headers.get(&shard).unwrap();
        let entry = header.entry(name)?;
        Ok((shard, header.data_start, entry))
    }

    /// Root checkpoint directory backing this reader.
    pub fn hf_dir(&self) -> &Path {
        &self.hf_dir
    }

    /// Inspect a tensor's validated safetensors metadata without reading payload bytes.
    pub fn entry(&mut self, name: &str) -> Result<TensorEntry, String> {
        let (_, _, entry) = self.locate(name)?;
        Ok(entry)
    }

    fn locate_concat(
        &mut self,
        names: &[String],
    ) -> Result<(TensorEntry, Vec<(String, usize, TensorEntry)>), String> {
        if names.is_empty() {
            return Err("read_concat: no tensors".to_string());
        }
        let mut parts = Vec::with_capacity(names.len());
        for name in names {
            parts.push(self.locate(name)?);
        }
        let first = &parts[0].2;
        if parts.len() == 1 {
            let entry = TensorEntry {
                dtype: first.dtype.clone(),
                shape: first.shape.clone(),
                start: 0,
                end: first.end - first.start,
            };
            return Ok((entry, parts));
        }
        if first.shape.is_empty() {
            return Err("incompatible HF concatenation shapes".to_string());
        }
        let tail = &first.shape[1..];
        if parts.iter().any(|(_, _, p)| {
            p.dtype != first.dtype || p.shape.len() != first.shape.len() || &p.shape[1..] != tail
        }) {
            return Err("incompatible HF concatenation shapes".to_string());
        }
        let mut shape = first.shape.clone();
        shape[0] = parts
            .iter()
            .try_fold(0usize, |acc, (_, _, p)| acc.checked_add(p.shape[0]))
            .ok_or_else(|| "concatenated tensor shape overflow".to_string())?;
        let total_bytes = parts
            .iter()
            .try_fold(0usize, |acc, (_, _, p)| acc.checked_add(p.end - p.start))
            .ok_or_else(|| "concatenated tensor size overflow".to_string())?;
        let combined = TensorEntry {
            dtype: first.dtype.clone(),
            shape,
            start: 0,
            end: total_bytes,
        };
        Ok((combined, parts))
    }

    fn open_at(&self, shard: &str, offset: usize) -> Result<File, String> {
        let mut file = File::open(self.hf_dir.join(shard))
            .map_err(|err| format!("cannot open shard {shard}: {err}"))?;
        file.seek(SeekFrom::Start(offset as u64))
            .map_err(|err| format!("cannot seek to {offset} in shard {shard}: {err}"))?;
        Ok(file)
    }

    /// Read one tensor's exact byte range; require a complete read.
    pub fn read(&mut self, name: &str) -> Result<RawTensor, String> {
        let (shard, data_start, entry) = self.locate(name)?;
        let mut data = vec![0u8; entry.end - entry.start];
        if !data.is_empty() {
            self.open_at(&shard, data_start + entry.start)?
                .read_exact(&mut data)
                .map_err(|err| format!("Short HF tensor read: {shard}:{name}: {err}"))?;
        }
        Ok(RawTensor {
            dtype: entry.dtype,
            shape: entry.shape,
            data,
        })
    }

    /// Stream packed bytes into a destination created from the validated tensor metadata.
    /// The destination is returned only after every read and write succeeds.
    pub fn stream_raw<T>(
        &mut self,
        name: &str,
        scratch: &mut [u8],
        init: impl FnOnce(&TensorEntry) -> Result<T, String>,
        mut write: impl FnMut(&mut T, usize, &[u8]) -> Result<(), String>,
    ) -> Result<T, String> {
        if scratch.is_empty() {
            return Err("checkpoint staging buffer must not be empty".into());
        }
        let (shard, data_start, entry) = self.locate(name)?;
        let mut file = self.open_at(&shard, data_start + entry.start)?;
        let mut destination = init(&entry)?;
        let mut offset = 0;
        let byte_len = entry.end - entry.start;
        while offset < byte_len {
            let len = scratch.len().min(byte_len - offset);
            let chunk = &mut scratch[..len];
            file.read_exact(chunk)
                .map_err(|err| format!("Short HF tensor read: {shard}:{name}: {err}"))?;
            write(&mut destination, offset, chunk)?;
            offset += len;
        }
        Ok(destination)
    }

    /// Stream one or more tensors concatenated along dim 0 into a destination
    /// created from the combined metadata, using bounded host staging (`scratch`).
    pub fn stream_concat_raw<T>(
        &mut self,
        names: &[String],
        scratch: &mut [u8],
        init: impl FnOnce(&TensorEntry) -> Result<T, String>,
        mut write: impl FnMut(&mut T, usize, &[u8]) -> Result<(), String>,
    ) -> Result<T, String> {
        if scratch.is_empty() {
            return Err("checkpoint staging buffer must not be empty".into());
        }
        let (combined, parts) = self.locate_concat(names)?;
        let mut destination = init(&combined)?;
        let mut base_offset = 0usize;
        for (name, (shard, data_start, entry)) in names.iter().zip(parts.iter()) {
            let mut file = self.open_at(shard, data_start + entry.start)?;
            let byte_len = entry.end - entry.start;
            let mut offset = 0usize;
            while offset < byte_len {
                let len = scratch.len().min(byte_len - offset);
                let chunk = &mut scratch[..len];
                file.read_exact(chunk)
                    .map_err(|err| format!("Short HF tensor read: {shard}:{name}: {err}"))?;
                write(&mut destination, base_offset + offset, chunk)?;
                offset += len;
            }
            base_offset += byte_len;
        }
        Ok(destination)
    }

    /// Stream one or more `F32` tensors concatenated along dim 0, converting each
    /// bounded host chunk to `BF16` in place before calling `write`.
    pub fn stream_concat_f32_as_bf16_raw<T>(
        &mut self,
        names: &[String],
        scratch: &mut [u8],
        init: impl FnOnce(&TensorEntry) -> Result<T, String>,
        mut write: impl FnMut(&mut T, usize, &[u8]) -> Result<(), String>,
    ) -> Result<T, String> {
        if scratch.len() < 4 {
            return Err("F32-to-BF16 staging buffer must be at least 4 bytes".into());
        }
        let (combined, parts) = self.locate_concat(names)?;
        if combined.dtype != "F32" {
            return Err(format!(
                "expected F32 tensor for BF16 conversion, got {}",
                combined.dtype
            ));
        }
        let total_f32_bytes = combined.end - combined.start;
        if total_f32_bytes % 4 != 0 {
            return Err("F32 tensor byte length is not a multiple of 4".into());
        }
        let bf16_entry = TensorEntry {
            dtype: "BF16".to_string(),
            shape: combined.shape,
            start: 0,
            end: total_f32_bytes / 2,
        };
        let mut destination = init(&bf16_entry)?;
        let chunk_cap = (scratch.len() / 4) * 4;
        let mut bf16_offset = 0usize;
        for (name, (shard, data_start, entry)) in names.iter().zip(parts.iter()) {
            let byte_len = entry.end - entry.start;
            if byte_len % 4 != 0 {
                return Err(format!("{name}: F32 byte length is not a multiple of 4"));
            }
            let mut file = self.open_at(shard, data_start + entry.start)?;
            let mut offset = 0usize;
            while offset < byte_len {
                let len = chunk_cap.min(byte_len - offset);
                file.read_exact(&mut scratch[..len])
                    .map_err(|err| format!("Short HF tensor read: {shard}:{name}: {err}"))?;
                let n_floats = len / 4;
                for k in 0..n_floats {
                    let f = f32::from_le_bytes([
                        scratch[4 * k],
                        scratch[4 * k + 1],
                        scratch[4 * k + 2],
                        scratch[4 * k + 3],
                    ]);
                    let bits = crate::dtype::f32_to_bf16(f).to_le_bytes();
                    scratch[2 * k] = bits[0];
                    scratch[2 * k + 1] = bits[1];
                }
                let out_len = n_floats * 2;
                write(&mut destination, bf16_offset, &scratch[..out_len])?;
                bf16_offset += out_len;
                offset += len;
            }
        }
        Ok(destination)
    }

    /// Upload a packed tensor to the current physical CUDA device using the given scratch buffer.
    #[cfg(feature = "cuda")]
    pub fn stream_to_cuda(
        &mut self,
        name: &str,
        scratch: &mut [u8],
    ) -> Result<(TensorEntry, crate::device::cuda::CudaBuffer), String> {
        self.stream_concat_to_cuda(&[name.to_string()], scratch)
    }

    /// Upload one or more dim-0-concatenated tensors to the current physical CUDA
    /// device using bounded host staging.
    #[cfg(feature = "cuda")]
    pub fn stream_concat_to_cuda(
        &mut self,
        names: &[String],
        scratch: &mut [u8],
    ) -> Result<(TensorEntry, crate::device::cuda::CudaBuffer), String> {
        use crate::device::cuda::ffi::CudaRuntimeApi;
        use crate::device::cuda::CudaBuffer;

        let runtime = CudaRuntimeApi::load()?;
        self.stream_concat_raw(
            names,
            scratch,
            |entry| {
                Ok((
                    entry.clone(),
                    CudaBuffer::alloc_bytes(entry.end - entry.start)?,
                ))
            },
            |(_, buffer), offset, chunk| copy_checkpoint_to_cuda(&runtime, buffer, offset, chunk),
        )
    }

    /// Stream one or more dim-0-concatenated tensors directly into a page-locked
    /// host `PinnedHostBuffer` using bounded host scratch (zero GPU memory).
    #[cfg(feature = "cuda")]
    pub fn stream_concat_to_pinned_host(
        &mut self,
        names: &[String],
        scratch: &mut [u8],
    ) -> Result<(TensorEntry, crate::device::cuda::PinnedHostBuffer), String> {
        use crate::device::cuda::PinnedHostBuffer;

        self.stream_concat_raw(
            names,
            scratch,
            |entry| {
                Ok((
                    entry.clone(),
                    PinnedHostBuffer::new_zeroed(entry.end - entry.start)?,
                ))
            },
            |(_, buffer), offset, chunk| {
                let dst = buffer.as_mut_slice();
                let end = offset
                    .checked_add(chunk.len())
                    .ok_or_else(|| "pinned host write offset overflow".to_string())?;
                if end > dst.len() {
                    return Err("pinned host write exceeds allocated buffer".to_string());
                }
                dst[offset..end].copy_from_slice(chunk);
                Ok(())
            },
        )
    }

    /// Upload one or more dim-0-concatenated `F32` tensors as `BF16` to the
    /// current physical CUDA device using bounded host staging.
    #[cfg(feature = "cuda")]
    pub fn stream_concat_f32_as_bf16_to_cuda(
        &mut self,
        names: &[String],
        scratch: &mut [u8],
    ) -> Result<(TensorEntry, crate::device::cuda::CudaBuffer), String> {
        use crate::device::cuda::ffi::CudaRuntimeApi;
        use crate::device::cuda::CudaBuffer;

        let runtime = CudaRuntimeApi::load()?;
        self.stream_concat_f32_as_bf16_raw(
            names,
            scratch,
            |entry| {
                Ok((
                    entry.clone(),
                    CudaBuffer::alloc_bytes(entry.end - entry.start)?,
                ))
            },
            |(_, buffer), offset, chunk| copy_checkpoint_to_cuda(&runtime, buffer, offset, chunk),
        )
    }

    /// Read one tensor or concatenate several tensors along dim 0.
    pub fn read_concat(&mut self, names: &[String]) -> Result<RawTensor, String> {
        let mut parts = Vec::with_capacity(names.len());
        for name in names {
            parts.push(self.read(name)?);
        }
        if parts.len() == 1 {
            return Ok(parts.remove(0));
        }
        let first = parts.first().ok_or("read_concat: no tensors")?;
        if first.shape.is_empty() {
            return Err("cannot concatenate scalar tensors".into());
        }
        let tail = &first.shape[1..];
        if parts
            .iter()
            .any(|p| p.dtype != first.dtype || &p.shape[1..] != tail)
        {
            return Err("incompatible HF concatenation shapes".to_string());
        }
        let dtype = first.dtype.clone();
        let mut shape = first.shape.clone();
        shape[0] = parts.iter().map(|p| p.shape[0]).sum();
        let mut data = Vec::with_capacity(parts.iter().map(|p| p.data.len()).sum());
        for part in parts {
            data.extend_from_slice(&part.data);
        }
        Ok(RawTensor { dtype, shape, data })
    }
}

// ---------------------------------------------------------------------------
// Dense FP8 sidecar pack (Sprint 35.1.2)
// ---------------------------------------------------------------------------
//
// The pack converter retains every original index key and BF16 payload
// (hardlinks) and adds, per opted-in dense matrix, an F8_E4M3 tensor
// 'dragha_engine_dense_fp8.{canonical}' plus its F32 block-scale companion
// 'dragha_engine_dense_fp8.{canonical minus .weight}.weight_scale_inv' with
// shape '[ceil(N/128), ceil(K/128)]', little-endian, in [N-block, K-block]
// layout. The root config.json carries the marker
// 'dragha_engine_dense_fp8_pack: {version: 1, format: "fp8_e4m3_block128",
// scale_layout: "nblock_kblock"}'. Without the marker (or without opt-in)
// the BF16 originals are used exactly as before.

/// Read the dense FP8 pack marker from '<dir>/config.json'.
///
/// Absent marker returns Ok(false). A present marker must be exactly
/// {version: 1, format: "fp8_e4m3_block128", scale_layout: "nblock_kblock"}:
/// unreadable/invalid JSON, a non-object root or marker, missing or extra
/// fields, and unsupported version/format/layout values are all Err.
pub fn read_dense_fp8_pack_marker(dir: &Path) -> Result<bool, String> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "failed to read config for dense FP8 pack marker {}: {e}",
            path.display()
        )
    })?;
    let root: Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid config JSON {}: {e}", path.display()))?;
    let root = root
        .as_object()
        .ok_or_else(|| format!("config {} must be a JSON object", path.display()))?;
    let Some(marker) = root.get(DENSE_FP8_PACK_MARKER_KEY) else {
        return Ok(false);
    };
    let marker = marker
        .as_object()
        .ok_or_else(|| format!("{DENSE_FP8_PACK_MARKER_KEY} marker must be a JSON object"))?;
    if marker.len() != 3 {
        return Err(format!(
            "{DENSE_FP8_PACK_MARKER_KEY} marker must have exactly version, format and              scale_layout fields, got {:?}",
            marker.keys().collect::<Vec<_>>()
        ));
    }
    let version = marker
        .get("version")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{DENSE_FP8_PACK_MARKER_KEY}.version must be an unsigned integer"))?;
    if version != DENSE_FP8_PACK_VERSION {
        return Err(format!(
            "unsupported {DENSE_FP8_PACK_MARKER_KEY}.version {version}, expected {DENSE_FP8_PACK_VERSION}"
        ));
    }
    let format = marker
        .get("format")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{DENSE_FP8_PACK_MARKER_KEY}.format must be a string"))?;
    if format != DENSE_FP8_PACK_FORMAT {
        return Err(format!(
            "unsupported {DENSE_FP8_PACK_MARKER_KEY}.format {format:?}, expected {DENSE_FP8_PACK_FORMAT:?}"
        ));
    }
    let scale_layout = marker
        .get("scale_layout")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{DENSE_FP8_PACK_MARKER_KEY}.scale_layout must be a string"))?;
    if scale_layout != DENSE_FP8_PACK_SCALE_LAYOUT {
        return Err(format!(
            "unsupported {DENSE_FP8_PACK_MARKER_KEY}.scale_layout {scale_layout:?}, expected {DENSE_FP8_PACK_SCALE_LAYOUT:?}"
        ));
    }
    Ok(true)
}

/// Read the Sprint 35.4 NF4-PLE pack marker from `<dir>/config.json`.
///
/// Absent marker returns `Ok(None)`. A present marker must carry the exact
/// v1 schema `{version: 1, format: "nf4_block32_chan_rms", layout: "interleaved_row",
/// block_size: 32, dim: <usize>, row_bytes: <usize>, codebook_kind: "nf4"|"kmeans16"}`;
/// malformed JSON or invalid/inconsistent fields return `Err`.
pub fn read_ple_nf4_pack_marker(dir: &Path) -> Result<Option<PleNf4PackMarker>, String> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "failed to read config for NF4 PLE pack marker {}: {e}",
            path.display()
        )
    })?;
    let root: Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid config JSON {}: {e}", path.display()))?;
    let root = root
        .as_object()
        .ok_or_else(|| format!("config {} must be a JSON object", path.display()))?;
    let Some(marker) = root.get(PLE_NF4_PACK_MARKER_KEY) else {
        return Ok(None);
    };
    let marker = marker
        .as_object()
        .ok_or_else(|| format!("{PLE_NF4_PACK_MARKER_KEY} marker must be a JSON object"))?;
    if marker.len() != 7 {
        return Err(format!(
            "{PLE_NF4_PACK_MARKER_KEY} marker must have exactly 7 fields (version, format, layout, block_size, dim, row_bytes, codebook_kind), got {:?}",
            marker.keys().collect::<Vec<_>>()
        ));
    }
    let version = marker
        .get("version")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{PLE_NF4_PACK_MARKER_KEY}.version must be an unsigned integer"))?;
    if version != PLE_NF4_PACK_VERSION {
        return Err(format!(
            "unsupported {PLE_NF4_PACK_MARKER_KEY}.version {version}, expected {PLE_NF4_PACK_VERSION}"
        ));
    }
    let format = marker
        .get("format")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{PLE_NF4_PACK_MARKER_KEY}.format must be a string"))?;
    if format != PLE_NF4_PACK_FORMAT {
        return Err(format!(
            "unsupported {PLE_NF4_PACK_MARKER_KEY}.format {format:?}, expected {PLE_NF4_PACK_FORMAT:?}"
        ));
    }
    let layout = marker
        .get("layout")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{PLE_NF4_PACK_MARKER_KEY}.layout must be a string"))?;
    if layout != PLE_NF4_PACK_LAYOUT {
        return Err(format!(
            "unsupported {PLE_NF4_PACK_MARKER_KEY}.layout {layout:?}, expected {PLE_NF4_PACK_LAYOUT:?}"
        ));
    }
    let block_size = marker
        .get("block_size")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{PLE_NF4_PACK_MARKER_KEY}.block_size must be an unsigned integer"))?;
    if block_size as usize != NF4_BLOCK_SIZE {
        return Err(format!(
            "unsupported {PLE_NF4_PACK_MARKER_KEY}.block_size {block_size}, expected {NF4_BLOCK_SIZE}"
        ));
    }
    let dim_u64 = marker
        .get("dim")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{PLE_NF4_PACK_MARKER_KEY}.dim must be an unsigned integer"))?;
    let dim = usize::try_from(dim_u64)
        .map_err(|_| format!("{PLE_NF4_PACK_MARKER_KEY}.dim overflows usize"))?;
    if dim == 0 {
        return Err(format!("{PLE_NF4_PACK_MARKER_KEY}.dim must be positive"));
    }
    let row_bytes_u64 = marker
        .get("row_bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{PLE_NF4_PACK_MARKER_KEY}.row_bytes must be an unsigned integer"))?;
    let row_bytes = usize::try_from(row_bytes_u64)
        .map_err(|_| format!("{PLE_NF4_PACK_MARKER_KEY}.row_bytes overflows usize"))?;
    let expected_row_bytes = nf4_interleaved_row_bytes(dim);
    if row_bytes != expected_row_bytes {
        return Err(format!(
            "{PLE_NF4_PACK_MARKER_KEY}.row_bytes mismatch: got {row_bytes}, expected {expected_row_bytes} for dim={dim}"
        ));
    }
    let codebook_kind = marker
        .get("codebook_kind")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{PLE_NF4_PACK_MARKER_KEY}.codebook_kind must be a string"))?;
    if !matches!(codebook_kind, "nf4" | "kmeans16") {
        return Err(format!(
            "unsupported {PLE_NF4_PACK_MARKER_KEY}.codebook_kind {codebook_kind:?}, expected \"nf4\" or \"kmeans16\""
        ));
    }
    Ok(Some(PleNf4PackMarker {
        dim,
        row_bytes,
        codebook_kind: codebook_kind.to_string(),
    }))
}

/// Validate one dense FP8 block-128 sidecar pair and return what the
/// direct-upload caller needs: `(sidecar weight key, validated scales)`.
///
/// 'canonical' is the bare HF tensor name the converter used after the
/// 'dragha_engine_dense_fp8.' prefix — no 'model.'/'model.language_model.'
/// namespace and no sidecar prefix of its own (e.g. 'lm_head.weight',
/// 'layers.0.linear_attn.in_proj_qkvzab.weight',
/// 'mtp.layers.0.self_attn.o_proj.weight') — and 'n'/'k' are the expected
/// '[N, K]' matrix dimensions. Callers must gate this on
/// read_dense_fp8_pack_marker plus their own opt-in; this function does not
/// consult config.json.
///
/// The weight payload is deliberately NOT read here: only its metadata
/// (`reader.entry`: F8_E4M3 '[N, K]' with exactly 'N*K' payload bytes) is
/// validated, and callers stream the payload with bounded staging via
/// `TensorReader::stream_to_cuda`. The small F32 scale payload
/// ('[ceil(N/128), ceil(K/128)]', all scales positive and finite) is read
/// fully, validated, and returned unmodified for upload.
///
/// Both sidecar tensors are required under exact keys: there is
/// deliberately no fallback to the retained BF16 original or to a
/// 'model.'-prefixed alias, so a pack that carries the marker but is
/// missing either tensor fails loudly.
pub fn prepare_dense_fp8_block128(
    reader: &mut TensorReader,
    canonical: &str,
    n: usize,
    k: usize,
) -> Result<(String, RawTensor), String> {
    validate_dense_fp8_canonical(canonical)?;
    if n == 0 || k == 0 {
        return Err(format!(
            "dense FP8 sidecar {canonical}: dimensions must be positive, got [{n}, {k}]"
        ));
    }
    let weight_name = dense_fp8_weight_name(canonical);
    let scale_name = dense_fp8_scale_name(canonical);
    // Exact-key lookups only: TensorReader resolves a missing name through
    // its 'model.'-prefix alias, which would silently accept a mis-packed
    // 'model.dragha_engine_dense_fp8.*' key. Both tensors are required whenever
    // the caller opted in under a valid marker.
    if !reader.index().contains_key(&weight_name) {
        return Err(format!(
            "{weight_name}: missing dense FP8 sidecar weight for {canonical}; \
             marker+opt-in requires both sidecar tensors (BF16 original is not a fallback)"
        ));
    }
    if !reader.index().contains_key(&scale_name) {
        return Err(format!(
            "{scale_name}: missing dense FP8 sidecar scale for {canonical}; \
             marker+opt-in requires both sidecar tensors (BF16 original is not a fallback)"
        ));
    }
    let w_entry = reader.entry(&weight_name)?;
    if w_entry.dtype != "F8_E4M3" {
        return Err(format!(
            "{weight_name}: expected F8_E4M3 dense FP8 sidecar, got {}",
            w_entry.dtype
        ));
    }
    if w_entry.shape != [n, k] {
        return Err(format!(
            "{weight_name}: expected shape [{n}, {k}], got {:?}",
            w_entry.shape
        ));
    }
    let elements = n
        .checked_mul(k)
        .ok_or_else(|| format!("{weight_name}: [{n}, {k}] element count overflow"))?;
    if w_entry.end - w_entry.start != elements {
        return Err(format!(
            "{weight_name}: F8_E4M3 payload has {} bytes, expected {elements} for [{n}, {k}]",
            w_entry.end - w_entry.start
        ));
    }
    let scale = reader.read(&scale_name)?;
    if scale.dtype != "F32" {
        return Err(format!(
            "{scale_name}: expected F32 dense FP8 block scales, got {}",
            scale.dtype
        ));
    }
    let expected_scale_shape = [n.div_ceil(DENSE_FP8_BLOCK), k.div_ceil(DENSE_FP8_BLOCK)];
    if scale.shape != expected_scale_shape {
        return Err(format!(
            "{scale_name}: expected scale shape {expected_scale_shape:?} \
             ([ceil(N/128), ceil(K/128)] for [{n}, {k}]), got {:?}",
            scale.shape
        ));
    }
    let scale_elements = expected_scale_shape[0]
        .checked_mul(expected_scale_shape[1])
        .ok_or_else(|| format!("{scale_name}: scale shape {expected_scale_shape:?} overflow"))?;
    let expected_bytes = scale_elements
        .checked_mul(4)
        .ok_or_else(|| format!("{scale_name}: scale byte count overflow"))?;
    if scale.data.len() != expected_bytes {
        return Err(format!(
            "{scale_name}: F32 payload has {} bytes, expected {expected_bytes} for {expected_scale_shape:?}",
            scale.data.len()
        ));
    }
    let scales =
        decode_scale_f32(&scale.dtype, &scale.data).map_err(|e| format!("{scale_name}: {e}"))?;
    if let Some((index, value)) = scales
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || **value <= 0.0)
    {
        return Err(format!(
            "{scale_name}: scale {index} must be positive and finite, got {value}"
        ));
    }
    Ok((weight_name, scale))
}
fn validate_dense_fp8_canonical(canonical: &str) -> Result<(), String> {
    if canonical.is_empty()
        || canonical.len() <= ".weight".len()
        || !canonical.ends_with(".weight")
        || canonical.starts_with("model.")
        || is_dense_fp8_name(canonical)
    {
        return Err(format!(
            "invalid dense FP8 canonical {canonical:?}: expected a bare name ending in              .weight with no model. namespace and no dragha_engine_dense_fp8. prefix"
        ));
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn copy_checkpoint_to_cuda(
    runtime: &crate::device::cuda::ffi::CudaRuntimeApi,
    buffer: &crate::device::cuda::CudaBuffer,
    offset: usize,
    bytes: &[u8],
) -> Result<(), String> {
    use crate::device::cuda::ffi::CUDA_MEMCPY_HOST_TO_DEVICE;

    if offset > buffer.byte_len || bytes.len() > buffer.byte_len - offset {
        return Err("checkpoint upload exceeds CUDA allocation".into());
    }
    if bytes.is_empty() {
        return Ok(());
    }
    let stream = std::ptr::null_mut();
    let status = unsafe {
        (runtime.cuda_memcpy_async)(
            (buffer.ptr + offset as u64) as *mut _,
            bytes.as_ptr().cast(),
            bytes.len(),
            CUDA_MEMCPY_HOST_TO_DEVICE,
            stream,
        )
    };
    runtime.check(status, "cudaMemcpyAsync(checkpoint H2D)")?;
    let status = unsafe { (runtime.cuda_stream_synchronize)(stream) };
    runtime.check(status, "cudaStreamSynchronize(checkpoint H2D)")
}

// ---------------------------------------------------------------------------
// Shape validation and loading
// ---------------------------------------------------------------------------

/// A row-major two-dimensional FP32 matrix. This is the stable handoff for a
/// CPU Qwen4 backend: callers can provide decoded values without bit casting.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorFp32 {
    pub shape: [usize; 2],
    pub data: Vec<f32>,
}

impl TensorFp32 {
    pub fn from_f32_rows(shape: [usize; 2], data: Vec<f32>) -> Result<Self, String> {
        let elements = shape[0]
            .checked_mul(shape[1])
            .ok_or_else(|| "FP32 matrix size overflow".to_string())?;
        if data.len() != elements {
            return Err(format!(
                "raw f32 rows contain {} values, expected {elements} for {shape:?}",
                data.len()
            ));
        }
        Ok(Self { shape, data })
    }

    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[f32]> {
        self.data.chunks_exact(self.shape[1])
    }

    pub fn to_bf16(&self) -> TensorBf16 {
        TensorBf16 {
            shape: self.shape,
            data: self.data.iter().map(|value| f32_to_bf16(*value)).collect(),
        }
    }
}

/// Row-major two-dimensional BF16 storage, encoded as native `u16` words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorBf16 {
    pub shape: [usize; 2],
    pub data: Vec<u16>,
}

impl TensorBf16 {
    pub fn from_f32_rows(shape: [usize; 2], data: Vec<f32>) -> Result<Self, String> {
        Ok(TensorFp32::from_f32_rows(shape, data)?.to_bf16())
    }

    pub fn from_bf16(shape: [usize; 2], data: &[u8]) -> Result<Self, String> {
        let elements = shape[0]
            .checked_mul(shape[1])
            .ok_or_else(|| "BF16 matrix size overflow".to_string())?;
        let bytes = elements
            .checked_mul(2)
            .ok_or_else(|| "BF16 byte count overflow".to_string())?;
        if data.len() != bytes {
            return Err(format!(
                "BF16 matrix byte length {} != {bytes} for {shape:?}",
                data.len()
            ));
        }
        Ok(Self {
            shape,
            data: data
                .chunks_exact(2)
                .map(|word| u16::from_le_bytes([word[0], word[1]]))
                .collect(),
        })
    }

    pub fn to_le_bytes(&self) -> Vec<u8> {
        self.data
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }

    pub fn to_fp32(&self) -> Result<TensorFp32, String> {
        TensorFp32::from_f32_rows(
            self.shape,
            self.data.iter().map(|word| bf16_to_f32(*word)).collect(),
        )
    }
}

/// A checkpoint matrix decoded as exact BF16, or a supported FP8 matrix with
/// its scale. Alternatives cannot accidentally be accepted as BF16 fusion
/// inputs: [`decode_fused_bf16_inputs`] rejects FP8 on the BF16-only path.
#[derive(Clone, Debug, PartialEq)]
pub enum CheckpointMatrix {
    Bf16(TensorBf16),
    Fp8BlockScaled {
        weights: Vec<u8>,
        scales: Vec<f32>,
        shape: [usize; 2],
        block_shape: [usize; 2],
    },
    Fp8PerTensor {
        weights: Vec<u8>,
        scale: f32,
        shape: [usize; 2],
    },
}

impl CheckpointMatrix {
    pub fn shape(&self) -> [usize; 2] {
        match self {
            Self::Bf16(tensor) => tensor.shape,
            Self::Fp8BlockScaled { shape, .. } | Self::Fp8PerTensor { shape, .. } => *shape,
        }
    }

    pub fn dequantize(&self) -> Result<TensorFp32, String> {
        match self {
            Self::Bf16(tensor) => tensor.to_fp32(),
            Self::Fp8BlockScaled {
                weights,
                scales,
                shape,
                block_shape,
            } => {
                // `block_shape` is the quantization block size (e.g. [128, 128]),
                // not the scale grid: derive the grid from the matrix shape.
                let rows = shape[0];
                let cols = shape[1];
                let scale_rows = rows.div_ceil(block_shape[0]).max(1);
                let scale_cols = cols.div_ceil(block_shape[1]).max(1);
                let mut data = vec![0.0; rows * cols];
                decode_fp8_block_scaled_into(
                    weights,
                    rows,
                    cols,
                    scales,
                    scale_rows,
                    scale_cols,
                    &mut data,
                )?;
                TensorFp32::from_f32_rows(*shape, data)
            }
            Self::Fp8PerTensor {
                weights,
                scale,
                shape,
            } => TensorFp32::from_f32_rows(
                *shape,
                weights
                    .iter()
                    .map(|value| fp8_e4m3_to_f32(*value) * scale)
                    .collect(),
            ),
        }
    }
}

fn raw_matrix_shape(raw: &RawTensor) -> Result<[usize; 2], String> {
    match raw.shape.as_slice() {
        [rows, cols] if *rows > 0 && *cols > 0 => Ok([*rows, *cols]),
        _ => Err(format!(
            "expected a nonempty 2D matrix, got {:?}",
            raw.shape
        )),
    }
}

fn validate_scale_count(scale_elements: usize, decoded: &[f32]) -> Result<(), String> {
    if decoded.len() != scale_elements || decoded.is_empty() {
        return Err(format!(
            "scale has {} values, expected {scale_elements}",
            decoded.len()
        ));
    }
    Ok(())
}

pub fn checkpoint_matrix_from_raw(
    name: &str,
    weight: &RawTensor,
    scale: Option<&RawTensor>,
    block_shape: [usize; 2],
) -> Result<CheckpointMatrix, String> {
    let shape = raw_matrix_shape(weight)?;
    if block_shape.contains(&0) {
        return Err(format!("{name}: zero quantization block dimension"));
    }
    match weight.dtype.as_str() {
        "BF16" => {
            if scale.is_some() {
                return Err(format!(
                    "{name}: BF16 matrix cannot carry a quantization scale"
                ));
            }
            Ok(CheckpointMatrix::Bf16(TensorBf16::from_bf16(
                shape,
                &weight.data,
            )?))
        }
        "F8_E4M3" => {
            let scale = scale.ok_or_else(|| format!("{name}: missing FP8 scale"))?;
            let count = raw_matrix_shape(weight)?[0]
                .checked_mul(shape[1])
                .ok_or("FP8 weight size overflow")?;
            if weight.data.len() != count {
                return Err(format!("{name}: inconsistent FP8 byte count"));
            }
            let scale_shape = scale.shape.as_slice();
            let scale_elements = scale_shape.iter().product::<usize>();
            let scales =
                decode_scale_f32(&scale.dtype, &scale.data).map_err(|e| format!("{name}: {e}"))?;
            validate_scale_count(scale_elements, &scales)?;
            if !scales.iter().all(|value| value.is_finite()) {
                return Err(format!("{name}: FP8 scales must be finite"));
            }
            if matches!(scale_shape, [1] | [1, 1]) {
                if !matches!(scale.dtype.as_str(), "F32" | "BF16") {
                    return Err(format!("{name}: per-tensor scale must be F32 or BF16"));
                }
                Ok(CheckpointMatrix::Fp8PerTensor {
                    weights: weight.data.clone(),
                    scale: scales[0],
                    shape,
                })
            } else {
                let scale_shape = raw_matrix_shape(scale)?;
                let expected = [
                    shape[0].div_ceil(block_shape[0]),
                    shape[1].div_ceil(block_shape[1]),
                ];
                if scale_shape != expected || !matches!(scale.dtype.as_str(), "F32") {
                    return Err(format!(
                        "{name}: F32 scale shape {:?} != {expected:?} for block {block_shape:?}",
                        scale_shape
                    ));
                }
                Ok(CheckpointMatrix::Fp8BlockScaled {
                    weights: weight.data.clone(),
                    scales,
                    shape,
                    block_shape,
                })
            }
        }
        other => Err(format!(
            "{name}: unsupported matrix dtype {other}; expected BF16 or F8_E4M3"
        )),
    }
}

/// Convert a BF16 tensor, or explicitly accepted raw-f32 calibration rows,
/// to BF16. Quantized data must instead use [`checkpoint_matrix_from_raw`].
pub fn decode_dense_matrix_as_bf16(name: &str, raw: &RawTensor) -> Result<TensorBf16, String> {
    let shape = raw_matrix_shape(raw)?;
    match raw.dtype.as_str() {
        "BF16" => TensorBf16::from_bf16(shape, &raw.data),
        "F32" => {
            if raw.data.len() != shape[0] * shape[1] * 4 {
                return Err(format!("{name}: invalid F32 byte count"));
            }
            TensorBf16::from_f32_rows(
                shape,
                raw.data
                    .chunks_exact(4)
                    .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                    .collect(),
            )
        }
        other => Err(format!(
            "{name}: densely typed fusion requires BF16, got {other}"
        )),
    }
}

pub fn fuse_bf16_matrices(inputs: &[(&str, &TensorBf16)]) -> Result<TensorBf16, String> {
    let Some((_, first)) = inputs.first() else {
        return Err("no matrices supplied for BF16 fusion".into());
    };
    if inputs.iter().any(|(_, t)| t.shape[1] != first.shape[1]) {
        return Err("fused BF16 matrices have inconsistent column counts".into());
    }
    TensorBf16::from_f32_rows(
        [inputs.iter().map(|(_, t)| t.shape[0]).sum(), first.shape[1]],
        inputs
            .iter()
            .flat_map(|(_, tensor)| tensor.data.iter().map(|bits| bf16_to_f32(*bits)))
            .collect(),
    )
}

pub fn decode_fused_bf16_inputs(
    inputs: &[(&str, &RawTensor, Option<&RawTensor>)],
) -> Result<TensorBf16, String> {
    let mut tensors = Vec::with_capacity(inputs.len());
    for (name, raw, scale) in inputs {
        if scale.is_some() || raw.dtype.starts_with("F8_") {
            return Err(format!(
                "{name}: BF16 fusion inputs must not be quantized; use CheckpointMatrix::dequantize explicitly"
            ));
        }
        tensors.push(decode_dense_matrix_as_bf16(name, raw)?);
    }
    let refs: Vec<(&str, &TensorBf16)> = inputs
        .iter()
        .map(|(name, _, _)| *name)
        .zip(tensors.iter())
        .collect();
    fuse_bf16_matrices(&refs)
}

/// Scale metadata of a runtime parameter (shape / dtype / device type).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaleMeta {
    pub shape: Vec<usize>,
    pub dtype: String,
    pub device_cpu: bool,
}

/// Lightweight stand-in for `torch.nn.Parameter`: only the attributes used
/// by coverage validation and loading are modelled.
#[derive(Clone, Debug)]
pub struct ParamMeta {
    pub name: String,
    pub shape: Vec<usize>,
    /// safetensors dtype name, e.g. `BF16` / `F8_E4M3`.
    pub dtype: String,
    pub is_engram: bool,
    pub mxfp4: bool,
    pub row_start: usize,
    pub sf: Option<ScaleMeta>,
    pub einsum_info: Option<(usize, usize, usize)>,
    pub n_experts: Option<usize>,
    pub has_ue8m0_sf: bool,
    pub device_cpu: bool,
}

impl ParamMeta {
    pub fn new(name: &str, shape: Vec<usize>, dtype: &str) -> Self {
        Self {
            name: name.to_string(),
            shape,
            dtype: dtype.to_string(),
            is_engram: false,
            mxfp4: false,
            row_start: 0,
            sf: None,
            einsum_info: None,
            n_experts: None,
            has_ue8m0_sf: false,
            device_cpu: true,
        }
    }

    pub fn element_size(&self) -> usize {
        dtype_itemsize(&self.dtype).unwrap_or(0)
    }
}

/// A loaded parameter: raw bytes plus decoded/packed scales.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedParam {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub data: Vec<u8>,
    /// Restored FP8 scales (ordinary / PLE paths): legacy `F8_E8M0` row-block
    /// bytes decoded via `2^(bits-127)`, native LE `F32` `weight_scale_inv`
    /// blocks, or native LE `BF16` `weight_scale` scalars.
    pub sf: Option<Vec<f32>>,
    /// Raw scale bytes as stored in HF (expert path; `param.mxfp4 = true`):
    /// legacy packed `F8_E8M0`, or Qwen4 `F32` / `BF16` companions.
    pub packed_sf: Option<Vec<u8>>,
    pub mxfp4: bool,
}

/// Counters returned by the loading phases.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadStats {
    pub params: usize,
    pub aliases: usize,
    pub fp8: usize,
    pub expert_params: usize,
    pub experts: usize,
    pub expert_skipped: usize,
    pub engram_tables: usize,
    pub engram_rows: usize,
}

impl LoadStats {
    pub fn merge(&mut self, other: &LoadStats) {
        self.params += other.params;
        self.aliases += other.aliases;
        self.fp8 += other.fp8;
        self.expert_params += other.expert_params;
        self.experts += other.experts;
        self.expert_skipped += other.expert_skipped;
        self.engram_tables += other.engram_tables;
        self.engram_rows += other.engram_rows;
    }
}

/// Match `_HC_FN` / `_SINK` without a regex dependency.
fn layer_suffix(cm: &str) -> Option<&str> {
    let rest = cm.strip_prefix("module.module.")?;
    let dot = rest.find('.')?;
    if !rest[..dot].bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut suffix = &rest[dot + 1..];
    if let Some(after) = suffix.strip_prefix("block.") {
        suffix = after;
    }
    Some(suffix)
}

pub fn is_hc_fn(cm: &str) -> bool {
    matches!(
        layer_suffix(cm),
        Some("hc_attn_fn" | "hc_ffn_fn" | "hc_head_layer_fn")
    )
}

pub fn is_sink(cm: &str) -> bool {
    layer_suffix(cm) == Some("self_attn.attn_sink_params")
}

/// Log a completed loading phase; returns a fresh timestamp.
pub fn log_load_phase(phase: &str, started: Instant) -> Instant {
    // FIXME(gpu): CUDA synchronize + allocated/peak/reserved memory is not
    // available without a device backend.
    init_logger("dragha_engine.hugging_face.weights").info(
        file!(),
        line!(),
        &format!(
            "HF load phase {phase}: {:.3}s",
            started.elapsed().as_secs_f64()
        ),
    );
    Instant::now()
}

/// Fail before tensor loading if an ordinary HF target is incompatible.
/// Safetensors headers are read, not the potentially huge weights.
pub fn validate_hf_shapes(
    params: &HashMap<String, ParamMeta>,
    coverage: &HFCoverage,
    hf_dir: &Path,
) -> Result<(), String> {
    let todo: Vec<(&String, &Vec<String>)> = coverage
        .tensors
        .iter()
        .filter(|(cm, _)| params.contains_key(*cm))
        .collect();
    let mut all_names = Vec::new();
    for (_, names) in &todo {
        for name in names.iter() {
            if !all_names.contains(name) {
                all_names.push(name.clone());
            }
        }
    }
    let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
    let mut dtypes: HashMap<String, String> = HashMap::new();
    for (shard, names) in group_by_shard(&coverage.weight_map, &all_names)? {
        let header = ShardHeader::read(&hf_dir.join(&shard))?;
        for name in names {
            let entry = header.entry(&name)?;
            shapes.insert(name.clone(), entry.shape);
            dtypes.insert(name, entry.dtype);
        }
    }
    for (cm, sources) in todo {
        let param = &params[cm];
        let first = sources.first().ok_or_else(|| format!("{cm}: no sources"))?;
        let mut shape = shapes
            .get(first)
            .cloned()
            .ok_or_else(|| format!("{cm}: missing shape for {first}"))?;
        if sources.len() > 1 {
            if shape.is_empty() {
                return Err(format!("{cm}: cannot concatenate 0-D HF tensors"));
            }
            // Concatenation is along dim 0; the trailing dims must agree.
            let trailing = shape[1..].to_vec();
            if sources.iter().any(|n| {
                shapes
                    .get(n)
                    .map(|s| s.len() != shape.len() || s[1..] != trailing[..])
                    .unwrap_or(true)
            }) {
                return Err(format!("{cm}: incompatible HF concatenation shapes"));
            }
            shape[0] = sources
                .iter()
                .map(|n| shapes.get(n).and_then(|s| s.first()).copied().unwrap_or(0))
                .sum();
        }
        if shape != param.shape {
            return Err(format!(
                "{cm}: HF shape {shape:?} != model shape {:?}",
                param.shape
            ));
        }
        if is_fused_projection(cm) && param.dtype == "BF16" {
            let source_dtypes: HashSet<&str> = sources
                .iter()
                .map(|name| dtypes.get(name).map(String::as_str).unwrap_or("missing"))
                .collect();
            if source_dtypes == HashSet::from(["F8_E4M3"]) {
                // Dequantization occurs in read_fused_dense_matrix; only the
                // requested BF16 representation remains at the destination.
                continue;
            }
        }
        // HC/sink must remain FP32: a cast would defeat folded-value loading.
        if (is_hc_fn(cm) || is_sink(cm))
            && (param.dtype != "F32"
                || sources
                    .iter()
                    .any(|n| dtypes.get(n).map(String::as_str) != Some("F32")))
        {
            return Err(format!("{cm}: folded HC/sink weights must be FP32"));
        }
        if sources
            .iter()
            .any(|n| dtypes.get(n).map(String::as_str) != Some(param.dtype.as_str()))
        {
            return Err(format!("{cm}: HF dtypes != model dtype {}", param.dtype));
        }
    }
    for (target, source) in &coverage.aliases {
        let t = params
            .get(target)
            .ok_or_else(|| format!("{target}: missing tied parameter"))?;
        let s = params
            .get(source)
            .ok_or_else(|| format!("{source}: missing tied parameter"))?;
        if t.shape != s.shape || t.dtype != s.dtype {
            return Err(format!(
                "{target}: tied parameter shape/dtype differs from {source}"
            ));
        }
    }
    Ok(())
}

fn is_fused_projection(model_name: &str) -> bool {
    model_name.ends_with(".in_proj_qkvzab.weight")
        || model_name.ends_with(".qkv_idx_proj.weight")
        || model_name.ends_with(".gate_up_proj.weight")
}

/// Load a fused dense matrix. Dense BF16 inputs concatenate verbatim; raw F32
/// rows are explicitly reduced. Checkpoint FP8 is dequantized only when every
/// source has a validated F8_E4M3 tensor/scale pair. This explicit conversion
/// supports calibration checkpoints but cannot reinterpret FP8 as BF16.
fn read_fused_dense_matrix(
    reader: &mut TensorReader,
    model_name: &str,
    names: &[String],
) -> Result<RawTensor, String> {
    let mut raw = Vec::with_capacity(names.len());
    for name in names {
        raw.push(reader.read(name)?);
    }
    let fp8 = raw
        .iter()
        .filter(|tensor| tensor.dtype.starts_with("F8_"))
        .count();
    let tensors: Vec<TensorBf16> = if fp8 != 0 {
        if fp8 != raw.len() {
            return Err(format!(
                "{model_name}: mixed quantized and unquantized fusion sources"
            ));
        }
        let mut decoded = Vec::with_capacity(raw.len());
        for (name, tensor) in names.iter().zip(&raw) {
            let scale_name = probe_scale_name(&reader.index, name);
            let scale = reader.read(&scale_name)?;
            let matrix = checkpoint_matrix_from_raw(name, tensor, Some(&scale), [128, 128])
                .map_err(|e| format!("{model_name}: {e}"))?;
            decoded.push(matrix.dequantize()?.to_bf16());
        }
        decoded
    } else {
        names
            .iter()
            .zip(&raw)
            .map(|(name, tensor)| decode_dense_matrix_as_bf16(name, tensor))
            .collect::<Result<_, _>>()?
    };
    let references: Vec<(&str, &TensorBf16)> = names
        .iter()
        .map(String::as_str)
        .zip(tensors.iter())
        .collect();
    let tensor = fuse_bf16_matrices(&references)?;
    Ok(RawTensor {
        dtype: "BF16".to_string(),
        shape: tensor.shape.to_vec(),
        data: tensor.to_le_bytes(),
    })
}

/// Build the `set_ue8m0_sf` selection plan for ordinary FP8 parameters
/// (delegates to the selection phase in the already-ported parameters module).
pub fn plan_ue8m0(
    names: &[String],
    params: &HashMap<String, ParamMeta>,
) -> Result<Ue8m0Plan, String> {
    let mut fp8_params = Vec::new();
    for name in names {
        let meta = params
            .get(name)
            .ok_or_else(|| format!("missing param {name}"))?;
        let sf_meta = meta
            .sf
            .as_ref()
            .ok_or_else(|| format!("{name}: missing sf"))?;
        fp8_params.push(Fp8Param {
            mxfp4: meta.mxfp4,
            is_engram: meta.is_engram,
            dtype: if meta.dtype == "F8_E4M3" {
                DType::Float8E4M3Fn
            } else {
                DType::Other
            },
            shape: meta.shape.clone(),
            einsum_info: meta.einsum_info,
            n_experts: meta.n_experts,
            sf: ScaleTensor {
                shape: sf_meta.shape.clone(),
                device: if sf_meta.device_cpu {
                    ScaleDevice::Cpu
                } else {
                    ScaleDevice::Other
                },
            },
            has_ue8m0_sf: meta.has_ue8m0_sf,
        });
    }
    collect_ue8m0_sf(&fp8_params).map_err(|e| e.message)
}

/// FP8 E4M3 expert-major matrix with unmodified block F32 scales. Each entry
/// in the source list is concatenated along output rows before the next expert.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedFp8Experts {
    pub shape: [usize; 3],
    pub scale_shape: [usize; 3],
    pub weights: Vec<u8>,
    pub scales: Vec<f32>,
    pub block_shape: [usize; 2],
}

impl PackedFp8Experts {
    pub fn raw_scale_bytes(&self) -> Vec<u8> {
        self.scales
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// Expose a flat FP32 row matrix for CPU reference/MoE implementations.
    pub fn dequantize(&self) -> Result<TensorFp32, String> {
        let [experts, rows, cols] = self.shape;
        let [scale_experts, scale_rows, scale_cols] = self.scale_shape;
        if scale_experts != experts
            || scale_rows == 0
            || scale_cols == 0
            || self.weights.len() != experts * rows * cols
            || self.scales.len() != experts * scale_rows * scale_cols
        {
            return Err("inconsistent packed FP8 expert geometry".into());
        }
        let mut output = vec![0.0; self.weights.len()];
        for expert in 0..experts {
            let weights = &self.weights[expert * rows * cols..(expert + 1) * rows * cols];
            let scales = &self.scales
                [expert * scale_rows * scale_cols..(expert + 1) * scale_rows * scale_cols];
            for row in 0..rows {
                // Several projections may be concatenated along rows. The
                // scale grid belongs to each source projection, not to one
                // conceptual [rows/128, cols/128] matrix after concatenation.
                let scale_row = (row / self.block_shape[0]).min(scale_rows - 1);
                for col in 0..cols {
                    let scale_col = col / self.block_shape[1];
                    if scale_col >= scale_cols {
                        return Err("FP8 column exceeds packed scale grid".into());
                    }
                    let index = expert * rows * cols + row * cols + col;
                    output[index] = fp8_e4m3_to_f32(weights[row * cols + col])
                        * scales[scale_row * scale_cols + scale_col];
                }
            }
        }
        TensorFp32::from_f32_rows([experts * rows, cols], output)
    }
}

pub fn assemble_packed_fp8_experts(
    reader: &mut TensorReader,
    per_expert: &[Vec<String>],
    block_shape: [usize; 2],
) -> Result<PackedFp8Experts, String> {
    if per_expert.is_empty() || block_shape.contains(&0) {
        return Err("expert assembly requires experts and nonzero block dimensions".into());
    }
    let mut weights = Vec::new();
    let mut scales = Vec::new();
    let mut rows = 0usize;
    let mut cols = 0usize;
    let mut block_rows = 0usize;
    let mut block_cols = 0usize;
    for (expert, sources) in per_expert.iter().enumerate() {
        if sources.is_empty() {
            return Err(format!("expert {expert} has no projections"));
        }
        let mut next_rows = 0usize;
        let mut projection_shape = None;
        for source in sources {
            let weight = reader.read(source)?;
            if weight.dtype != "F8_E4M3" {
                return Err(format!(
                    "{source}: routed experts require F8_E4M3, got {}",
                    weight.dtype
                ));
            }
            let shape = raw_matrix_shape(&weight)?;
            if projection_shape
                .replace(shape)
                .is_some_and(|previous| previous != shape)
            {
                return Err(format!(
                    "{source}: fused expert projections must have identical dimensions"
                ));
            }
            if weight.data.len() != shape[0] * shape[1] {
                return Err(format!("{source}: invalid FP8 payload"));
            }
            if expert == 0 {
                cols = shape[1];
            }
            if shape[1] != cols {
                return Err(format!("{source}: inconsistent expert input width"));
            }
            let scale_name = probe_scale_name(reader.index(), source);
            let scale = reader.read(&scale_name)?;
            if scale.dtype != "F32" {
                return Err(format!("{scale_name}: routed expert scales must be F32"));
            }
            let expected = [
                shape[0].div_ceil(block_shape[0]),
                shape[1].div_ceil(block_shape[1]),
            ];
            if scale.shape != expected {
                return Err(format!(
                    "{scale_name}: block scale shape {:?} != {expected:?}",
                    scale.shape
                ));
            }
            if expert == 0 {
                block_rows += expected[0];
                block_cols = expected[1];
            }
            let values = decode_scale_f32(&scale.dtype, &scale.data)?;
            if values.len() != expected[0] * expected[1] || !values.iter().all(|v| v.is_finite()) {
                return Err(format!("{scale_name}: invalid F32 block scale payload"));
            }
            weights.extend_from_slice(&weight.data);
            scales.extend_from_slice(&values);
            next_rows += shape[0];
        }
        if expert == 0 {
            rows = next_rows;
        } else if rows != next_rows {
            return Err(format!("expert {expert} has a different output width"));
        }
    }
    let count = per_expert.len();
    if weights.len() != count * rows * cols || scales.len() != count * block_rows * block_cols {
        return Err("expert matrix and block scales have inconsistent geometry".into());
    }
    Ok(PackedFp8Experts {
        shape: [count, rows, cols],
        scale_shape: [count, block_rows, block_cols],
        weights,
        scales,
        block_shape,
    })
}

pub fn assemble_routed_expert_matrix(
    reader: &mut TensorReader,
    coverage: &HFCoverage,
    model_name: &str,
) -> Result<PackedFp8Experts, String> {
    let sources = coverage
        .expert_tensors
        .get(model_name)
        .ok_or_else(|| format!("{model_name}: missing routed expert coverage"))?;
    assemble_packed_fp8_experts(reader, sources, [128, 128])
}

/// Validated byte-streaming layout for rank-local packed expert weights and
/// their FP8 scale companions (legacy `F8_E8M0` row-block bytes, Qwen4 F32
/// `[128,128]` `weight_scale_inv` blocks, or BF16 `weight_scale`).
pub struct PackedExpertLayout<'a> {
    model_name: &'a str,
    sources: &'a [Vec<String>],
    local_ids: &'a [usize],
    weight_bytes: usize,
    scale_bytes: usize,
    packed_cols: usize,
}

impl<'a> PackedExpertLayout<'a> {
    pub fn new(
        param: &'a ParamMeta,
        coverage: &'a HFCoverage,
        local_ids: &'a [usize],
    ) -> Result<Self, String> {
        let model_name = param.name.as_str();
        let sources = coverage
            .expert_tensors
            .get(model_name)
            .ok_or_else(|| format!("{model_name}: missing packed expert coverage"))?;
        let [local_count, rows, packed_cols] = param.shape.as_slice() else {
            return Err(format!("{model_name}: expected rank-local 3D expert shape"));
        };
        let scales = param
            .sf
            .as_ref()
            .ok_or_else(|| format!("{model_name}: missing packed expert scales"))?;
        if !param
            .shape
            .iter()
            .chain(scales.shape.iter())
            .all(|&dimension| dimension > 0)
        {
            return Err(format!("{model_name}: empty packed expert dimensions"));
        }
        let (scale_count, scale_dims) = scales
            .shape
            .split_first()
            .ok_or_else(|| format!("{model_name}: missing expert dimension on scales"))?;
        // Runtime packed layout: native `I8` weights with packed `I16`/`I32`
        // (or legacy `F8_E8M0` byte) scale views. HF companion dtypes
        // (`F32`/`BF16`) are validated at stream time instead.
        if !matches!(param.dtype.as_str(), "I8" | "F8_E4M3")
            || !matches!(scales.dtype.as_str(), "F8_E8M0" | "I16" | "I32" | "F32")
            || (param.dtype == "F8_E4M3" && scales.dtype != "F32")
            || *local_count != local_ids.len()
            || local_ids.is_empty()
            || scale_count != local_count
            || local_ids
                .iter()
                .any(|&id| sources.get(id).is_none_or(Vec::is_empty))
        {
            return Err(format!("{model_name}: incompatible packed expert layout"));
        }
        let weight_bytes = rows
            .checked_mul(*packed_cols)
            .filter(|&bytes| bytes > 0)
            .ok_or_else(|| format!("{model_name}: invalid expert weight size"))?;
        let scale_bytes = scale_dims
            .iter()
            .try_fold(dtype_itemsize(&scales.dtype).unwrap_or(0), |size, dim| {
                size.checked_mul(*dim)
            })
            .filter(|&bytes| bytes > 0)
            .ok_or_else(|| format!("{model_name}: invalid expert scale size"))?;
        if weight_bytes.checked_mul(*local_count).is_none()
            || scale_bytes.checked_mul(*local_count).is_none()
        {
            return Err(format!("{model_name}: rank-local allocation size overflow"));
        }
        let source_count = sources[0].len();
        if sources
            .iter()
            .any(|projections| projections.len() != source_count)
            || weight_bytes % source_count != 0
            || scale_bytes % source_count != 0
        {
            return Err(format!(
                "{model_name}: incompatible expert projection layout"
            ));
        }
        Ok(Self {
            model_name,
            sources,
            local_ids,
            weight_bytes,
            scale_bytes,
            packed_cols: *packed_cols,
        })
    }

    pub fn total_weight_bytes(&self) -> usize {
        self.weight_bytes * self.local_ids.len()
    }

    pub fn total_scale_bytes(&self) -> usize {
        self.scale_bytes * self.local_ids.len()
    }

    pub fn stream(
        &self,
        reader: &mut TensorReader,
        scratch: &mut [u8],
        mut write: impl FnMut(bool, usize, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        if scratch.is_empty() {
            return Err("expert checkpoint staging buffer must not be empty".into());
        }
        for (local_slot, &global_id) in self.local_ids.iter().enumerate() {
            for (scale, expert_bytes) in [(false, self.weight_bytes), (true, self.scale_bytes)] {
                let mut written = 0;
                for source in &self.sources[global_id] {
                    // Qwen4 routed experts stream F32 `weight_scale_inv` (PLE
                    // shards: BF16 `weight_scale`); legacy E8M0 packs stay raw.
                    let name = if scale {
                        probe_scale_name(reader.index(), source)
                    } else {
                        source.clone()
                    };
                    let bytes = reader.stream_raw(
                        &name,
                        scratch,
                        |entry| {
                            let bytes = entry.end - entry.start;
                            let ok = if scale {
                                // Validate each physical scale independently in
                                // addition to the combined per-expert byte count.
                                is_fp8_scale_dtype(&entry.dtype)
                            } else {
                                matches!(entry.dtype.as_str(), "I8" | "F8_E4M3")
                                    && entry.shape.len() == 2
                                    && entry.shape[1] == self.packed_cols
                            };
                            if !ok
                                || bytes > expert_bytes - written
                                || !scale && bytes * self.sources[global_id].len() != expert_bytes
                                || scale && bytes * self.sources[global_id].len() != expert_bytes
                                || scale && entry.shape.is_empty()
                            {
                                return Err(format!("{name}: incompatible packed expert tensor"));
                            }
                            Ok(bytes)
                        },
                        |_, offset, chunk| {
                            write(scale, local_slot * expert_bytes + written + offset, chunk)
                        },
                    )?;
                    written += bytes;
                }
                if written != expert_bytes {
                    let kind = if scale { "scale" } else { "weight" };
                    return Err(format!(
                        "{}: expert {global_id} {kind} bytes: expected {expert_bytes}, got {written}",
                        self.model_name
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Upload packed weights and raw UE8M0 scales in the caller's rank-local expert order.
#[cfg(feature = "cuda")]
pub fn load_packed_experts_to_cuda(
    reader: &mut TensorReader,
    param: &ParamMeta,
    coverage: &HFCoverage,
    local_ids: &[usize],
    scratch: &mut [u8],
) -> Result<
    (
        crate::device::cuda::CudaBuffer,
        crate::device::cuda::CudaBuffer,
    ),
    String,
> {
    use crate::device::cuda::ffi::CudaRuntimeApi;
    use crate::device::cuda::CudaBuffer;

    let layout = PackedExpertLayout::new(param, coverage, local_ids)?;
    let runtime = CudaRuntimeApi::load()?;
    let weights = CudaBuffer::alloc_bytes(layout.total_weight_bytes())?;
    let scales = CudaBuffer::alloc_bytes(layout.total_scale_bytes())?;
    layout.stream(reader, scratch, |scale, offset, chunk| {
        let target = if scale { &scales } else { &weights };
        copy_checkpoint_to_cuda(&runtime, target, offset, chunk)
    })?;
    Ok((weights, scales))
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_usize(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        0
    } else {
        a / gcd_usize(a, b) * b
    }
}

/// Encoded `1.0` for an FP8 scale dtype, used for alignment-row padding
/// (legacy `F8_E8M0` unit `127`, native LE `F32`/`BF16` one).
fn unit_scale_bytes(dtype: &str) -> Vec<u8> {
    match dtype {
        "F32" => 1.0f32.to_le_bytes().to_vec(),
        "BF16" => 0x3F80u16.to_le_bytes().to_vec(),
        _ => vec![127u8],
    }
}

/// Validated streaming layout for a rank-partitioned FP8 PLE n-gram shard
/// and its FP8 scale companion (legacy `F8_E8M0` row-block scales, Qwen4 F32
/// `[128,128]` `weight_scale_inv` blocks, or the BF16 scalar `weight_scale`
/// broadcast across rows).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramTableLayout {
    pub model_name: String,
    pub weight_hf_name: String,
    pub scale_hf_name: String,
    pub scale_dtype: String,
    pub scale_is_scalar: bool,
    pub weight_dtype: String,
    pub table_rows: usize,
    pub width: usize,
    pub sf_width: usize,
    pub row_start: usize,
    pub num_per_part: usize,
    pub valid_rows: usize,
}

impl EngramTableLayout {
    /// Compute the rank-local row partition for `table_rows` using upstream's
    /// `lcm(256, engram_parallel_size)` alignment rule.
    pub fn for_rank(
        reader: &mut TensorReader,
        model_name: &str,
        weight_hf_name: &str,
        engram_parallel_size: usize,
        engram_parallel_rank: usize,
    ) -> Result<Self, String> {
        if engram_parallel_size == 0 || engram_parallel_rank >= engram_parallel_size {
            return Err(format!(
                "{model_name}: invalid Engram rank {engram_parallel_rank}/{engram_parallel_size}"
            ));
        }
        let w = reader.entry(weight_hf_name)?;
        if w.shape.len() != 2 {
            return Err(format!("{model_name}: Engram table must be 2D"));
        }
        let table_rows = w.shape[0];
        let alignment = lcm_usize(256, engram_parallel_size);
        let padded_rows = table_rows
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or_else(|| format!("{model_name}: Engram padded_rows overflow"))?;
        let num_per_part = padded_rows / engram_parallel_size;
        let row_start = engram_parallel_rank
            .checked_mul(num_per_part)
            .ok_or_else(|| format!("{model_name}: Engram row_start overflow"))?;
        Self::with_partition(reader, model_name, weight_hf_name, row_start, num_per_part)
    }

    /// Build a layout for an explicit `[row_start .. row_start + num_per_part)` slice.
    /// The scale companion is probed as `.weight_scale_inv` then
    /// `.weight_scale`; a scalar PLE `weight_scale` broadcasts one value
    /// across all rows (`sf_width = 1`).
    pub fn with_partition(
        reader: &mut TensorReader,
        model_name: &str,
        weight_hf_name: &str,
        row_start: usize,
        num_per_part: usize,
    ) -> Result<Self, String> {
        let scale_hf_name = probe_scale_name(reader.index(), weight_hf_name);
        let w = reader.entry(weight_hf_name)?;
        let s = reader.entry(&scale_hf_name)?;
        if w.shape.len() != 2 {
            return Err(format!("{model_name}: Engram weight must be 2D"));
        }
        if dtype_itemsize(&w.dtype) != Some(1) {
            return Err(format!(
                "{model_name}: expected 1-byte FP8 Engram table, got {}",
                w.dtype
            ));
        }
        if !is_fp8_scale_dtype(&s.dtype) {
            return Err(format!(
                "{model_name}: expected FP8 scale (F8_E8M0/F32/BF16), got {}",
                s.dtype
            ));
        }
        let table_rows = w.shape[0];
        let width = w.shape[1];
        let scalar = s.shape.iter().product::<usize>() == 1;
        let sf_width = if scalar {
            1
        } else {
            s.shape.get(1).copied().unwrap_or(0)
        };
        let scale_dtype = s.dtype.clone();
        if width == 0 || sf_width == 0 {
            return Err(format!("{model_name}: empty Engram table width"));
        }
        if !scalar {
            if s.shape.len() != 2 {
                return Err(format!("{model_name}: Engram scale must be 2D"));
            }
            if s.shape[0] != table_rows {
                return Err(format!(
                    "{model_name}: HF scale rows {} != table rows {table_rows}",
                    s.shape[0]
                ));
            }
            if sf_width != width.div_ceil(32) {
                return Err(format!(
                    "{model_name}: incompatible Engram scale width {sf_width} for width {width}"
                ));
            }
        }
        if num_per_part == 0 || row_start >= table_rows {
            return Err(format!(
                "{model_name}: row_start {row_start} exceeds the {table_rows} rows of the HF table"
            ));
        }
        let valid_rows = num_per_part.min(table_rows - row_start);
        if num_per_part.checked_mul(width).is_none() || num_per_part.checked_mul(sf_width).is_none()
        {
            return Err(format!("{model_name}: Engram allocation size overflow"));
        }
        Ok(Self {
            model_name: model_name.to_string(),
            weight_hf_name: weight_hf_name.to_string(),
            scale_hf_name,
            scale_dtype,
            scale_is_scalar: scalar,
            weight_dtype: w.dtype,
            table_rows,
            width,
            sf_width,
            row_start,
            num_per_part,
            valid_rows,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.num_per_part * self.width
    }

    pub fn scale_bytes(&self) -> usize {
        self.num_per_part * self.sf_width * dtype_itemsize(&self.scale_dtype).unwrap_or(1)
    }

    /// Stream this partition's weight and its FP8 scale companion using bounded
    /// `scratch` staging, zero-filling alignment weight rows. Row-block scales
    /// stream per row; a scalar PLE `weight_scale` broadcasts one value across
    /// all rows, and alignment padding repeats the unit scale for the scale
    /// dtype (`127` for `F8_E8M0`, `1.0` for `F32`/`BF16`).
    pub fn stream(
        &self,
        reader: &mut TensorReader,
        scratch: &mut [u8],
        mut write: impl FnMut(bool, usize, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        if scratch.is_empty() {
            return Err("checkpoint staging buffer must not be empty".into());
        }
        // Weight rows stream verbatim.
        {
            let (shard, data_start, entry) = reader.locate(&self.weight_hf_name)?;
            let start_off = self
                .row_start
                .checked_mul(self.width)
                .ok_or_else(|| format!("{}: Engram offset overflow", self.model_name))?;
            let valid_bytes = self
                .valid_rows
                .checked_mul(self.width)
                .ok_or_else(|| format!("{}: Engram valid byte overflow", self.model_name))?;
            if start_off + valid_bytes > entry.end - entry.start {
                return Err(format!(
                    "{}: Engram slice out of shard bounds",
                    self.weight_hf_name
                ));
            }
            let mut file = reader.open_at(&shard, data_start + entry.start + start_off)?;
            let mut offset = 0usize;
            while offset < valid_bytes {
                let len = scratch.len().min(valid_bytes - offset);
                let chunk: Vec<u8> = {
                    let buf = &mut scratch[..len];
                    file.read_exact(buf).map_err(|e| {
                        format!("Short HF Engram read: {shard}:{}: {e}", self.weight_hf_name)
                    })?;
                    buf.to_vec()
                };
                write(false, offset, &chunk)?;
                offset += len;
            }
            if valid_bytes < self.weight_bytes() {
                let pad_total = self.weight_bytes() - valid_bytes;
                let fill_len = scratch.len().min(pad_total);
                scratch[..fill_len].fill(0u8);
                let mut pad_off = 0usize;
                while pad_off < pad_total {
                    let len = scratch.len().min(pad_total - pad_off);
                    let chunk: Vec<u8> = scratch[..len].to_vec();
                    write(false, valid_bytes + pad_off, &chunk)?;
                    pad_off += len;
                }
            }
        }
        // Scale companion: per-row bytes, or one scalar value broadcast.
        {
            let (shard, data_start, entry) = reader.locate(&self.scale_hf_name)?;
            let scale_itemsize = dtype_itemsize(&self.scale_dtype).unwrap_or(1);
            let row_bytes = self.sf_width * scale_itemsize;
            if self.scale_is_scalar {
                let scalar_len = entry.end - entry.start;
                if scalar_len == 0 {
                    return Err(format!(
                        "{}: empty Engram scale {}",
                        self.model_name, self.scale_hf_name
                    ));
                }
                let mut scalar_file =
                    reader
                        .open_at(&shard, data_start + entry.start)
                        .map_err(|e| {
                            format!("Short HF Engram read: {shard}:{}: {e}", self.scale_hf_name)
                        })?;
                let mut scalar = vec![0u8; scalar_len];
                scalar_file.read_exact(&mut scalar).map_err(|e| {
                    format!("Short HF Engram read: {shard}:{}: {e}", self.scale_hf_name)
                })?;
                let repeats = row_bytes / scalar_len.max(1);
                let mut offset = 0usize;
                while offset < self.scale_bytes() {
                    let rows = (scratch.len() / row_bytes)
                        .max(1)
                        .min((self.scale_bytes() - offset) / row_bytes);
                    let mut staged = 0usize;
                    for _ in 0..rows {
                        for _ in 0..repeats.max(1) {
                            if staged + scalar_len > scratch.len() {
                                break;
                            }
                            scratch[staged..staged + scalar_len].copy_from_slice(&scalar);
                            staged += scalar_len;
                        }
                    }
                    if staged == 0 {
                        return Err(format!(
                            "{}: staging buffer too small for Engram scalar scale",
                            self.model_name
                        ));
                    }
                    let chunk: Vec<u8> = scratch[..staged].to_vec();
                    write(true, offset, &chunk)?;
                    offset += staged;
                }
            } else {
                let start_off = self
                    .row_start
                    .checked_mul(row_bytes)
                    .ok_or_else(|| format!("{}: Engram offset overflow", self.model_name))?;
                let valid_bytes = self
                    .valid_rows
                    .checked_mul(row_bytes)
                    .ok_or_else(|| format!("{}: Engram valid byte overflow", self.model_name))?;
                if start_off + valid_bytes > entry.end - entry.start {
                    return Err(format!(
                        "{}: Engram slice out of shard bounds",
                        self.scale_hf_name
                    ));
                }
                let mut file = reader.open_at(&shard, data_start + entry.start + start_off)?;
                let mut offset = 0usize;
                while offset < valid_bytes {
                    let len = scratch.len().min(valid_bytes - offset);
                    let chunk: Vec<u8> = {
                        let buf = &mut scratch[..len];
                        file.read_exact(buf).map_err(|e| {
                            format!("Short HF Engram read: {shard}:{}: {e}", self.scale_hf_name)
                        })?;
                        buf.to_vec()
                    };
                    write(true, offset, &chunk)?;
                    offset += len;
                }
                if valid_bytes < self.scale_bytes() {
                    let unit = unit_scale_bytes(&self.scale_dtype);
                    let pad_total = self.scale_bytes() - valid_bytes;
                    let mut pad_off = 0usize;
                    while pad_off < pad_total {
                        let mut staged = 0usize;
                        while staged + unit.len() <= scratch.len() && staged < pad_total - pad_off {
                            scratch[staged..staged + unit.len()].copy_from_slice(&unit);
                            staged += unit.len();
                        }
                        if staged == 0 {
                            return Err(format!(
                                "{}: staging buffer too small for Engram scale padding",
                                self.model_name
                            ));
                        }
                        let chunk: Vec<u8> = scratch[..staged].to_vec();
                        write(true, valid_bytes + pad_off, &chunk)?;
                        pad_off += staged;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Stream a rank-local FP8 PLE n-gram shard and its FP8 scale companion to the
/// current physical CUDA device using bounded host staging.
#[cfg(feature = "cuda")]
pub fn load_engram_table_to_cuda(
    reader: &mut TensorReader,
    layout: &EngramTableLayout,
    scratch: &mut [u8],
) -> Result<
    (
        crate::device::cuda::CudaBuffer,
        crate::device::cuda::CudaBuffer,
    ),
    String,
> {
    use crate::device::cuda::ffi::CudaRuntimeApi;
    use crate::device::cuda::CudaBuffer;

    let runtime = CudaRuntimeApi::load()?;
    let weights = CudaBuffer::alloc_bytes(layout.weight_bytes())?;
    let scales = CudaBuffer::alloc_bytes(layout.scale_bytes())?;
    layout.stream(reader, scratch, |is_scale, offset, chunk| {
        let target = if is_scale { &scales } else { &weights };
        copy_checkpoint_to_cuda(&runtime, target, offset, chunk)
    })?;
    Ok((weights, scales))
}

/// Concatenate HF per-expert tensors back into the runtime 3D packed layout.
/// `local_expert_ids` maps a model parameter name to the **global** expert
/// indices held locally (the Python EPLB mapping is supplied by the caller).
pub fn load_expert_params(
    params: &HashMap<String, ParamMeta>,
    coverage: &HFCoverage,
    local_expert_ids: &HashMap<String, Vec<usize>>,
    hf_dir: &Path,
) -> Result<(HashMap<String, LoadedParam>, LoadStats), String> {
    let mut stats = LoadStats {
        expert_params: 0,
        experts: 0,
        expert_skipped: 0,
        ..LoadStats::default()
    };
    let mut loaded = HashMap::new();
    if coverage.expert_tensors.is_empty() {
        return Ok((loaded, stats));
    }
    let mut names: Vec<&String> = coverage.expert_tensors.keys().collect();
    names.sort();
    for model_name in names {
        let per_expert = &coverage.expert_tensors[model_name];
        let Some(param) = params.get(model_name) else {
            stats.expert_skipped += 1;
            continue;
        };
        let ids = local_expert_ids.get(model_name).ok_or_else(|| {
            format!("HF expert parameter has no local expert layout: {model_name}")
        })?;
        if param.shape.len() != 3 || !matches!(param.dtype.as_str(), "I8" | "F8_E4M3") {
            return Err(format!("{model_name}: expected packed FP8 3D weights"));
        }
        let sf_meta = param
            .sf
            .as_ref()
            .ok_or_else(|| format!("{model_name}: missing sf"))?;
        let native_fp8 = param.dtype == "F8_E4M3";
        if !matches!(sf_meta.dtype.as_str(), "I16" | "I32" | "F32")
            || (native_fp8 && sf_meta.dtype != "F32")
        {
            return Err(format!(
                "{model_name}: unsupported packed scale dtype {}",
                sf_meta.dtype
            ));
        }
        if param.shape[0] != ids.len() {
            return Err(format!(
                "{model_name}: local expert count {} does not match {}",
                param.shape[0],
                ids.len()
            ));
        }
        // Python: packed_sf = scale.view(param.sf.dtype) and
        // want_sf = tuple(param.sf[local].shape). The per-expert scale is
        // therefore sf_meta.shape[1..] viewed with the packed dtype; the
        // byte buffer mirrors that view (one byte per raw E8M0 element).
        let sf_itemsize = dtype_itemsize(&sf_meta.dtype).unwrap_or(0);
        let want_sf: usize = sf_meta.shape[1..].iter().product::<usize>() * sf_itemsize;
        let total_sf: usize = sf_meta.shape.iter().product::<usize>() * sf_itemsize;
        if ids.iter().any(|&id| id >= per_expert.len()) {
            return Err(format!(
                "{model_name}: HF has only {} experts",
                per_expert.len()
            ));
        }
        let rows: usize = param.shape[1..].iter().product();
        let mut weight = vec![0u8; ids.len() * rows];
        let mut packed_sf = vec![0u8; total_sf];
        if native_fp8 {
            let mut reader = TensorReader::new(hf_dir, &coverage.weight_map);
            let mut ordered_sources = Vec::with_capacity(per_expert.len());
            ordered_sources.extend(ids.iter().map(|&global| per_expert[global].clone()));
            let packed = assemble_packed_fp8_experts(&mut reader, &ordered_sources, [128, 128])?;
            if packed.shape != param.shape.as_slice()
                || packed.scale_shape != sf_meta.shape.as_slice()
                || weight.len() != packed.weights.len()
                || packed_sf.len() != packed.scales.len() * 4
            {
                return Err(format!(
                    "{model_name}: incompatible native FP8 packed geometry"
                ));
            }
            weight.copy_from_slice(&packed.weights);
            packed_sf.copy_from_slice(&packed.raw_scale_bytes());
            loaded.insert(
                model_name.clone(),
                LoadedParam {
                    name: model_name.clone(),
                    shape: param.shape.clone(),
                    dtype: param.dtype.clone(),
                    data: weight,
                    sf: Some(packed.scales),
                    packed_sf: Some(packed_sf),
                    mxfp4: false,
                },
            );
            stats.expert_params += 1;
            stats.experts += ids.len();
            continue;
        }
        for (local, &expert) in ids.iter().enumerate() {
            let mut reader = TensorReader::new(hf_dir, &coverage.weight_map);
            let src = &per_expert[expert];
            let w = reader.read_concat(src)?;
            // Qwen4 FP8 companions: `.weight_scale_inv` (F32 blocks) first,
            // falling back to `.weight_scale` (BF16 scalar / legacy).
            let scale_names: Vec<String> = src
                .iter()
                .map(|n| probe_scale_name(&coverage.weight_map, n))
                .collect();
            let scale = reader.read_concat(&scale_names)?;
            if !is_fp8_scale_dtype(&scale.dtype) {
                return Err(format!(
                    "{model_name}: expected FP8 scale (F8_E8M0/F32/BF16), got {}",
                    scale.dtype
                ));
            }
            if w.data.len() != rows || scale.data.len() != want_sf {
                return Err(format!(
                    "{model_name}[{local}]: incompatible HF scale/shape"
                ));
            }
            weight[local * rows..(local + 1) * rows].copy_from_slice(&w.data);
            packed_sf[local * want_sf..(local + 1) * want_sf].copy_from_slice(&scale.data);
            stats.experts += 1;
        }
        loaded.insert(
            model_name.clone(),
            LoadedParam {
                name: model_name.clone(),
                shape: param.shape.clone(),
                dtype: param.dtype.clone(),
                data: weight,
                sf: None,
                packed_sf: Some(packed_sf),
                // Expert sf is already packed ue8m0; skip generic conversion.
                mxfp4: true,
            },
        );
        stats.expert_params += 1;
    }
    Ok((loaded, stats))
}

/// Environment variable enabling GPU-resident PLE n-gram table staging.
pub const PLE_ENV_ON_GPU: &str = "DRAGHAENGINE_PLE_ON_GPU";

/// Host byte alignment used by the CPU fallback buffer for PLE tables.
/// 4 KiB alignment satisfies cache-line, AVX-512, 128 B head-row, and DMA
/// page-alignment requirements.
pub const PLE_HOST_ALIGNMENT: usize = 4096;

/// Default FP8 bytes per PLE head row (`128 B` per head).
pub const PLE_DEFAULT_HEAD_BYTES: usize = 128;

/// Default number of PLE n-gram heads per token (`16` heads = `2 KB/tok`).
pub const PLE_DEFAULT_HEADS_PER_TOKEN: usize = 16;

/// Default FP8 bytes gathered per token across 16 PLE heads (`2048 B`).
pub const PLE_DEFAULT_BYTES_PER_TOKEN: usize = PLE_DEFAULT_HEAD_BYTES * PLE_DEFAULT_HEADS_PER_TOKEN;

/// Structured error returned by weight loading and PLE host/device operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightError(pub String);

impl WeightError {
    /// Construct a [`WeightError`] from any message string.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for WeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for WeightError {}

impl From<String> for WeightError {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<&str> for WeightError {
    fn from(message: &str) -> Self {
        Self(message.to_string())
    }
}

impl From<WeightError> for String {
    fn from(err: WeightError) -> Self {
        err.0
    }
}

/// Read `DRAGHAENGINE_PLE_ON_GPU` (`0/1/false/true`, default `false`).
pub fn ple_on_gpu_enabled() -> Result<bool, WeightError> {
    let raw = std::env::var(PLE_ENV_ON_GPU).ok();
    crate::environ::parse_bool(raw.as_deref(), false)
        .map_err(|err| WeightError::new(format!("{PLE_ENV_ON_GPU}: {err}")))
}

/// PLE table placement. Disk mode reads rows from their original safetensors
/// payloads, avoiding a second 20.48 GB table in pinned host RAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PleStorageTier {
    Auto,
    Gpu,
    Disk,
    #[default]
    HostRam,
}

impl PleStorageTier {
    fn from_env() -> Result<Self, WeightError> {
        match crate::environ::Envs::dragha_engine_ple_storage_tier().as_str() {
            "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "disk" => Ok(Self::Disk),
            "ram" if ple_on_gpu_enabled()? => Ok(Self::Gpu),
            "ram" => Ok(Self::HostRam),
            _ => unreachable!("validated PLE storage tier"),
        }
    }
}

fn available_host_ram_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut mem_free_kb = None;
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<usize>().ok())
                {
                    return kb.checked_mul(1024);
                }
            } else if let Some(rest) = line.strip_prefix("MemFree:") {
                mem_free_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<usize>().ok());
            }
        }
        mem_free_kb.and_then(|kb| kb.checked_mul(1024))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Auto tier resolution shared by the FP8 and NF4 PLE paths: prefer HostRam when
/// the table plus proportional headroom (capped at 10 GiB, so full-size tables
/// keep the original 10 GiB safety margin) fits in available RAM.
fn ple_auto_tier_chosen(total_bytes: usize) -> PleStorageTier {
    let avail = available_host_ram_bytes();
    let headroom = total_bytes.min(10 * 1024 * 1024 * 1024);
    if avail.is_some_and(|a| a >= total_bytes.saturating_add(headroom))
        || (avail.is_none() && total_bytes <= 4 * 1024 * 1024 * 1024)
    {
        PleStorageTier::HostRam
    } else {
        PleStorageTier::Disk
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PleDiskShard {
    path: PathBuf,
    data_offset: usize,
}

/// File-backed gather source for the original Qwen4 FP8 shards. Shard handles
/// are opened once lazily and reused across batches with sorted positional I/O
/// (`pread` on Unix) and intra-batch deduplication.
#[derive(Clone, Debug)]
struct PleDiskShards {
    shards: Vec<PleDiskShard>,
    rows_per_shard: usize,
    row_bytes: usize,
    #[cfg_attr(not(unix), allow(dead_code))]
    handles: std::sync::Arc<std::sync::OnceLock<Vec<File>>>,
}

impl PartialEq for PleDiskShards {
    fn eq(&self, other: &Self) -> bool {
        self.shards == other.shards
            && self.rows_per_shard == other.rows_per_shard
            && self.row_bytes == other.row_bytes
    }
}

impl Eq for PleDiskShards {}

impl PleDiskShards {
    fn new(shards: Vec<PleDiskShard>, rows_per_shard: usize, row_bytes: usize) -> Self {
        Self {
            shards,
            rows_per_shard,
            row_bytes,
            handles: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }

    #[cfg(unix)]
    fn open_handles(&self) -> Result<&[File], WeightError> {
        if let Some(files) = self.handles.get() {
            return Ok(files.as_slice());
        }
        let mut opened = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            let file = File::open(&shard.path).map_err(|err| {
                WeightError::new(format!(
                    "cannot open PLE shard {}: {err}",
                    shard.path.display()
                ))
            })?;
            opened.push(file);
        }
        let _ = self.handles.set(opened);
        Ok(self
            .handles
            .get()
            .expect("OnceLock initialized just above")
            .as_slice())
    }

    fn gather_rows(&self, indices: &[i64], out: &mut [u8]) -> Result<usize, WeightError> {
        if indices.is_empty() {
            return Ok(0);
        }
        let mut seen: HashMap<usize, usize> = HashMap::with_capacity(indices.len().min(4096));
        let mut unique_reads: Vec<(usize, usize, usize)> = Vec::with_capacity(indices.len());
        let mut dups: Vec<(usize, usize)> = Vec::new();

        for (pos, &idx) in indices.iter().enumerate() {
            if idx < 0 {
                return Err(WeightError::new(format!(
                    "negative PLE embedding index {idx}"
                )));
            }
            let global_row = idx as usize;
            if let Some(&first_pos) = seen.get(&global_row) {
                dups.push((first_pos, pos));
                continue;
            }
            let shard_id = global_row / self.rows_per_shard;
            let row = global_row % self.rows_per_shard;
            let shard = self.shards.get(shard_id).ok_or_else(|| {
                WeightError::new(format!("PLE embedding index {idx} is out of bounds"))
            })?;
            let offset = shard
                .data_offset
                .checked_add(
                    row.checked_mul(self.row_bytes)
                        .ok_or_else(|| WeightError::new("PLE disk row offset overflow"))?,
                )
                .ok_or_else(|| WeightError::new("PLE disk row offset overflow"))?;
            seen.insert(global_row, pos);
            unique_reads.push((shard_id, offset, pos));
        }

        unique_reads.sort_unstable_by_key(|&(shard_id, offset, _)| (shard_id, offset));

        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let handles = self.open_handles()?;
            let read_at_exact = |file: &File,
                                 path: &Path,
                                 offset: usize,
                                 dst: &mut [u8]|
             -> Result<(), WeightError> {
                let mut done = 0usize;
                while done < dst.len() {
                    let n = file
                        .read_at(&mut dst[done..], (offset + done) as u64)
                        .map_err(|err| {
                            WeightError::new(format!(
                                "cannot pread PLE shard {} at byte {}: {err}",
                                path.display(),
                                offset + done
                            ))
                        })?;
                    if n == 0 {
                        return Err(WeightError::new(format!(
                            "unexpected EOF reading PLE shard {} at byte {}",
                            path.display(),
                            offset + done
                        )));
                    }
                    done += n;
                }
                Ok(())
            };
            if unique_reads.len() >= 256 {
                let n_threads = std::thread::available_parallelism()
                    .map_or(8, |n| n.get())
                    .clamp(2, 16)
                    .min(unique_reads.len());
                let chunk_size = unique_reads.len().div_ceil(n_threads);
                let row_bytes = self.row_bytes;
                let shards = &self.shards;
                let chunk_bufs: Vec<Result<Vec<u8>, WeightError>> = std::thread::scope(|s| {
                    let mut join_handles = Vec::with_capacity(n_threads);
                    for chunk in unique_reads.chunks(chunk_size) {
                        join_handles.push(s.spawn(move || -> Result<Vec<u8>, WeightError> {
                            let mut buf = vec![0u8; chunk.len() * row_bytes];
                            for (i, &(shard_id, offset, _)) in chunk.iter().enumerate() {
                                read_at_exact(
                                    &handles[shard_id],
                                    &shards[shard_id].path,
                                    offset,
                                    &mut buf[i * row_bytes..(i + 1) * row_bytes],
                                )?;
                            }
                            Ok(buf)
                        }));
                    }
                    join_handles
                        .into_iter()
                        .map(|h| {
                            h.join().unwrap_or_else(|_| {
                                Err(WeightError::new("PLE disk pread worker panicked"))
                            })
                        })
                        .collect()
                });
                for (chunk, res_buf) in unique_reads.chunks(chunk_size).zip(chunk_bufs) {
                    let buf = res_buf?;
                    for (i, &(_, _, pos)) in chunk.iter().enumerate() {
                        out[pos * row_bytes..(pos + 1) * row_bytes]
                            .copy_from_slice(&buf[i * row_bytes..(i + 1) * row_bytes]);
                    }
                }
            } else {
                for (shard_id, offset, pos) in unique_reads {
                    let dst = &mut out[pos * self.row_bytes..(pos + 1) * self.row_bytes];
                    read_at_exact(
                        &handles[shard_id],
                        &self.shards[shard_id].path,
                        offset,
                        dst,
                    )?;
                }
            }
        }

        #[cfg(not(unix))]
        {
            let mut files: HashMap<usize, File> = HashMap::new();
            for (shard_id, offset, pos) in unique_reads {
                let shard = &self.shards[shard_id];
                let file = match files.entry(shard_id) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let f = File::open(&shard.path).map_err(|err| {
                            WeightError::new(format!(
                                "cannot open PLE shard {}: {err}",
                                shard.path.display()
                            ))
                        })?;
                        entry.insert(f)
                    }
                };
                file.seek(SeekFrom::Start(offset as u64))
                    .and_then(|_| {
                        file.read_exact(&mut out[pos * self.row_bytes..(pos + 1) * self.row_bytes])
                    })
                    .map_err(|err| {
                        WeightError::new(format!(
                            "cannot read PLE shard {} at byte {offset}: {err}",
                            shard.path.display()
                        ))
                    })?;
            }
        }

        for (src_pos, dst_pos) in dups {
            let src = src_pos * self.row_bytes;
            let dst = dst_pos * self.row_bytes;
            out.copy_within(src..src + self.row_bytes, dst);
        }

        Ok(indices.len() * self.row_bytes)
    }
}

/// Host storage backing [`PleHostTable`] weights: CUDA page-locked pinned RAM
/// (`PinnedHostBuffer`) when `--features cuda` and a CUDA runtime/device are
/// available, with transparent [`PLE_HOST_ALIGNMENT`]-byte aligned `Vec<u8>`
/// fallback on CPU.
#[derive(Debug)]
pub enum PleHostBuffer {
    /// Aligned host `Vec<u8>` fallback (usable slice starts at `offset`).
    HostAligned {
        storage: Vec<u8>,
        offset: usize,
        len: usize,
    },
    /// CUDA page-locked host RAM (`cudaMallocHost` / `cudaHostAlloc`).
    #[cfg(feature = "cuda")]
    CudaPinned(crate::device::cuda::PinnedHostBuffer),
}

// SAFETY: `HostAligned` is plain `Vec<u8>` data; `CudaPinned` wraps a CUDA
// page-locked host allocation that is process-wide and respects Rust's `&`/`&mut`
// aliasing rules via `as_slice`/`as_mut_slice`.
unsafe impl Send for PleHostBuffer {}
unsafe impl Sync for PleHostBuffer {}

impl PleHostBuffer {
    /// Allocate a zero-initialized buffer of `byte_len` bytes, preferring CUDA
    /// pinned host memory when available and falling back to aligned host RAM.
    pub fn new_zeroed(byte_len: usize) -> Self {
        #[cfg(feature = "cuda")]
        if byte_len > 0 && crate::device::cuda::CudaDevice::is_hardware_available() {
            if let Ok(pinned) = crate::device::cuda::PinnedHostBuffer::new_zeroed(byte_len) {
                return Self::CudaPinned(pinned);
            }
        }
        Self::new_host_aligned(byte_len)
    }

    /// Allocate a zero-initialized [`PLE_HOST_ALIGNMENT`]-byte aligned host `Vec<u8>`.
    pub fn new_host_aligned(byte_len: usize) -> Self {
        if byte_len == 0 {
            return Self::HostAligned {
                storage: Vec::new(),
                offset: 0,
                len: 0,
            };
        }
        let storage = vec![0u8; byte_len + PLE_HOST_ALIGNMENT - 1];
        let addr = storage.as_ptr() as usize;
        let offset = (PLE_HOST_ALIGNMENT - (addr % PLE_HOST_ALIGNMENT)) % PLE_HOST_ALIGNMENT;
        Self::HostAligned {
            storage,
            offset,
            len: byte_len,
        }
    }

    /// Copy `bytes` into a newly allocated [`PleHostBuffer`].
    pub fn from_slice(bytes: &[u8]) -> Self {
        let mut buf = Self::new_zeroed(bytes.len());
        buf.as_mut_slice().copy_from_slice(bytes);
        buf
    }

    /// Wrap an existing `Vec<u8>`, pinning it when CUDA is available or reusing
    /// it directly if already [`PLE_HOST_ALIGNMENT`]-aligned.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        #[cfg(feature = "cuda")]
        if !bytes.is_empty() && crate::device::cuda::CudaDevice::is_hardware_available() {
            if let Ok(mut pinned) = crate::device::cuda::PinnedHostBuffer::new_zeroed(bytes.len()) {
                pinned.as_mut_slice().copy_from_slice(&bytes);
                return Self::CudaPinned(pinned);
            }
        }
        if bytes.is_empty() || (bytes.as_ptr() as usize).is_multiple_of(PLE_HOST_ALIGNMENT) {
            let len = bytes.len();
            return Self::HostAligned {
                storage: bytes,
                offset: 0,
                len,
            };
        }
        let mut buf = Self::new_host_aligned(bytes.len());
        buf.as_mut_slice().copy_from_slice(&bytes);
        buf
    }

    /// Returns `true` when backed by CUDA page-locked pinned host RAM.
    pub fn is_pinned(&self) -> bool {
        match self {
            Self::HostAligned { .. } => false,
            #[cfg(feature = "cuda")]
            Self::CudaPinned(_) => true,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::HostAligned { len, .. } => *len,
            #[cfg(feature = "cuda")]
            Self::CudaPinned(buf) => buf.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::HostAligned {
                storage,
                offset,
                len,
            } => &storage[*offset..*offset + *len],
            #[cfg(feature = "cuda")]
            Self::CudaPinned(buf) => buf.as_slice(),
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::HostAligned {
                storage,
                offset,
                len,
            } => &mut storage[*offset..*offset + *len],
            #[cfg(feature = "cuda")]
            Self::CudaPinned(buf) => buf.as_mut_slice(),
        }
    }

    /// Convert into an owned `Vec<u8>`, avoiding copies when possible.
    pub fn into_vec(self) -> Vec<u8> {
        match self {
            Self::HostAligned {
                mut storage,
                offset,
                len,
            } => {
                if offset != 0 {
                    storage.copy_within(offset..offset + len, 0);
                }
                storage.truncate(len);
                storage
            }
            #[cfg(feature = "cuda")]
            Self::CudaPinned(buf) => buf.as_slice().to_vec(),
        }
    }
}

impl Clone for PleHostBuffer {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl PartialEq for PleHostBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for PleHostBuffer {}

impl PartialEq<Vec<u8>> for PleHostBuffer {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<[u8]> for PleHostBuffer {
    fn eq(&self, other: &[u8]) -> bool {
        self.as_slice() == other
    }
}

impl Deref for PleHostBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for PleHostBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for PleHostBuffer {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for PleHostBuffer {
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

/// Storage format of rows inside a [`PleHostTable`].
#[derive(Clone, Debug, PartialEq)]
pub enum PleTableFormat {
    /// Original HF checkpoint format: 1 U8 FP8 E4M3 element per dimension,
    /// scaled by `shard_scales[shard]`.
    Fp8,
    /// Sprint 35.4 interleaved NF4 block-32 + per-channel RMS format:
    /// each row holds `[packed nibbles (ceil(dim/2) B) | pad_to_even | block_scales_f16]`.
    Nf4 {
        dim: usize,
        channel_scales_f16_le: Vec<u8>,
        codebook_f32: [f32; 16],
    },
}

/// Host- or GPU-staged PLE table (FP8 or NF4 interleaved) and scale metadata across all shards.
#[derive(Clone, Debug)]
pub struct PleHostTable {
    pub shape: [usize; 2],
    pub weights: PleHostBuffer,
    pub shard_scales: Vec<f32>,
    pub shard_rows: usize,
    pub use_gpu: bool,
    pub format: PleTableFormat,
    disk_shards: Option<PleDiskShards>,
    #[cfg(feature = "cuda")]
    device_buffer: Option<Arc<crate::device::cuda::CudaBuffer>>,
}

impl PartialEq for PleHostTable {
    fn eq(&self, other: &Self) -> bool {
        let same_host = self.shape == other.shape
            && self.weights == other.weights
            && self.shard_scales == other.shard_scales
            && self.shard_rows == other.shard_rows
            && self.use_gpu == other.use_gpu
            && self.format == other.format
            && self.disk_shards == other.disk_shards;
        #[cfg(feature = "cuda")]
        {
            same_host
                && self.device_buffer.as_ref().map(|b| (b.ptr, b.byte_len))
                    == other.device_buffer.as_ref().map(|b| (b.ptr, b.byte_len))
        }
        #[cfg(not(feature = "cuda"))]
        {
            same_host
        }
    }
}

impl PleHostTable {
    /// Construct a host-resident FP8 [`PleHostTable`] from raw bytes and shard scales.
    pub fn from_host_parts(
        shape: [usize; 2],
        weights: PleHostBuffer,
        shard_scales: Vec<f32>,
        shard_rows: usize,
        use_gpu: bool,
    ) -> Result<Self, WeightError> {
        let table = Self {
            shape,
            weights,
            shard_scales,
            shard_rows,
            use_gpu,
            format: PleTableFormat::Fp8,
            disk_shards: None,
            #[cfg(feature = "cuda")]
            device_buffer: None,
        };
        table.validate_geometry()?;
        Ok(table)
    }

    /// Construct a host-resident NF4 interleaved [`PleHostTable`].
    pub fn from_nf4_parts(
        rows: usize,
        dim: usize,
        weights: PleHostBuffer,
        num_shards: usize,
        shard_rows: usize,
        channel_scales_f16_le: Vec<u8>,
        codebook_f32: [f32; 16],
        use_gpu: bool,
    ) -> Result<Self, WeightError> {
        let row_bytes = nf4_interleaved_row_bytes(dim);
        let table = Self {
            shape: [rows, row_bytes],
            weights,
            shard_scales: vec![1.0; num_shards],
            shard_rows,
            use_gpu,
            format: PleTableFormat::Nf4 {
                dim,
                channel_scales_f16_le,
                codebook_f32,
            },
            disk_shards: None,
            #[cfg(feature = "cuda")]
            device_buffer: None,
        };
        table.validate_geometry()?;
        Ok(table)
    }

    pub fn validate_geometry(&self) -> Result<(), WeightError> {
        let expected_rows = self
            .shard_scales
            .len()
            .checked_mul(self.shard_rows)
            .ok_or_else(|| WeightError::new("invalid host PLE table geometry"))?;
        let expected_bytes = self.shape[0]
            .checked_mul(self.shape[1])
            .ok_or_else(|| WeightError::new("invalid host PLE table geometry"))?;
        if self.shard_rows == 0
            || self.shape[1] == 0
            || self.shape[0] != expected_rows
            || (self.disk_shards.is_none() && self.weights.len() != expected_bytes)
            || (self.disk_shards.is_some() && !self.weights.is_empty())
        {
            return Err(WeightError::new("invalid host PLE table geometry"));
        }
        if let PleTableFormat::Nf4 {
            dim,
            channel_scales_f16_le,
            codebook_f32,
        } = &self.format
        {
            if *dim == 0
                || self.shape[1] != nf4_interleaved_row_bytes(*dim)
                || channel_scales_f16_le.len() != *dim * 2
                || codebook_f32.iter().any(|v| !v.is_finite())
            {
                return Err(WeightError::new("invalid NF4 host PLE table geometry"));
            }
        }
        Ok(())
    }

    pub fn format(&self) -> &PleTableFormat {
        &self.format
    }

    pub fn is_nf4(&self) -> bool {
        matches!(self.format, PleTableFormat::Nf4 { .. })
    }

    /// Logical embedding width per shard row (`128` on Qwen4-35B, `8` on tiny_qwen4).
    pub fn embed_dim(&self) -> usize {
        match &self.format {
            PleTableFormat::Fp8 => self.shape[1],
            PleTableFormat::Nf4 { dim, .. } => *dim,
        }
    }

    /// Returns `(dim, channel_scales_f16_le, codebook_f32)` when this table is NF4.
    pub fn nf4_params(&self) -> Option<(usize, &[u8], &[f32; 16])> {
        match &self.format {
            PleTableFormat::Fp8 => None,
            PleTableFormat::Nf4 {
                dim,
                channel_scales_f16_le,
                codebook_f32,
            } => Some((*dim, channel_scales_f16_le.as_slice(), codebook_f32)),
        }
    }

    pub fn num_shards(&self) -> usize {
        self.shard_scales.len()
    }

    pub fn rows_per_shard(&self) -> usize {
        self.shard_rows
    }

    pub fn row_bytes(&self) -> usize {
        self.shape[1]
    }

    pub fn is_pinned(&self) -> bool {
        self.weights.is_pinned()
    }

    pub fn is_disk_backed(&self) -> bool {
        self.disk_shards.is_some()
    }

    pub fn resident_host_bytes(&self) -> usize {
        self.weights.len()
    }

    pub fn with_use_gpu(mut self, use_gpu: bool) -> Self {
        self.set_use_gpu(use_gpu);
        self
    }

    pub fn set_use_gpu(&mut self, use_gpu: bool) {
        self.use_gpu = use_gpu;
        #[cfg(feature = "cuda")]
        if !use_gpu {
            self.device_buffer = None;
        }
    }

    /// Returns `true` when GPU-resident mode is enabled and a device allocation
    /// is currently attached.
    pub fn is_gpu_resident(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.use_gpu && self.device_buffer.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Device pointer of the GPU-resident table when staged on CUDA.
    pub fn device_ptr(&self) -> Option<u64> {
        #[cfg(feature = "cuda")]
        {
            self.device_buffer.as_ref().map(|buf| buf.ptr)
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    /// Borrow the GPU-resident [`CudaBuffer`](crate::device::cuda::CudaBuffer) handle.
    #[cfg(feature = "cuda")]
    pub fn device_buffer(&self) -> Option<&crate::device::cuda::CudaBuffer> {
        self.device_buffer.as_deref()
    }

    /// Resolve a global PLE table index into `(shard, row)` where
    /// `shard = idx / rows_per_shard` and `row = idx % rows_per_shard`.
    pub fn resolve_row_address(&self, idx: i64) -> Result<(usize, usize), WeightError> {
        self.validate_geometry()?;
        if idx < 0 {
            return Err(WeightError::new(format!(
                "negative PLE embedding index {idx}"
            )));
        }
        let idx_usize = idx as usize;
        if idx_usize >= self.shape[0] {
            return Err(WeightError::new(format!(
                "PLE embedding index {idx_usize} out of bounds for {} rows",
                self.shape[0]
            )));
        }
        let shard = idx_usize / self.shard_rows;
        let row = idx_usize % self.shard_rows;
        if shard >= self.shard_scales.len() {
            return Err(WeightError::new(format!(
                "PLE shard {shard} out of bounds for {} shards",
                self.shard_scales.len()
            )));
        }
        Ok((shard, row))
    }

    pub fn scale_for_row(&self, row: usize) -> Option<f32> {
        if row >= self.shape[0] || self.shard_rows == 0 {
            return None;
        }
        self.shard_scales.get(row / self.shard_rows).copied()
    }

    /// Gather FP8 rows (`128 B` per head, `2 KB/tok` for 16 heads) for
    /// `indices` into `out`, returning the total number of bytes written.
    pub fn gather_rows_fp8(&self, indices: &[i64], out: &mut [u8]) -> Result<usize, WeightError> {
        self.validate_geometry()?;
        let row_bytes = self.shape[1];
        let required_bytes = indices
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| WeightError::new("PLE gather output byte count overflows usize"))?;
        if out.len() < required_bytes {
            return Err(WeightError::new(format!(
                "PLE gather output buffer too small: need {required_bytes} bytes, got {}",
                out.len()
            )));
        }
        if self.disk_shards.is_some() {
            return self.validate_disk_geometry_and_gather(indices, out);
        }
        let weights = self.weights.as_slice();
        for (pos, &idx) in indices.iter().enumerate() {
            let (shard, row) = self.resolve_row_address(idx)?;
            let global_row = shard * self.shard_rows + row;
            let src_start = global_row * row_bytes;
            let dst_start = pos * row_bytes;
            out[dst_start..dst_start + row_bytes]
                .copy_from_slice(&weights[src_start..src_start + row_bytes]);
        }
        Ok(required_bytes)
    }

    fn validate_disk_geometry_and_gather(
        &self,
        indices: &[i64],
        out: &mut [u8],
    ) -> Result<usize, WeightError> {
        let disk = self
            .disk_shards
            .as_ref()
            .ok_or_else(|| WeightError::new("missing disk-backed PLE shards"))?;
        if disk.shards.len() != self.num_shards()
            || disk.rows_per_shard != self.shard_rows
            || disk.row_bytes != self.row_bytes()
        {
            return Err(WeightError::new("invalid disk-backed PLE table geometry"));
        }
        for &idx in indices {
            self.resolve_row_address(idx)?;
        }
        disk.gather_rows(indices, out)
    }

    /// Asynchronously stage the full PLE table from host memory onto the GPU
    /// device buffer handle on `stream` when `use_gpu` is enabled.
    ///
    /// Returns `Ok(false)` when `use_gpu` is `false` (host-resident mode),
    /// `Ok(true)` once the H2D copy has been enqueued on `stream`, or an error
    /// if GPU residency was requested without an available CUDA runtime/device.
    pub fn stage_h2d_async(
        &mut self,
        stream: *mut std::os::raw::c_void,
    ) -> Result<bool, WeightError> {
        self.validate_geometry()?;
        if !self.use_gpu {
            return Ok(false);
        }
        if self.is_disk_backed() {
            return Err(
                "disk-backed PLE cannot stage the full table; use stage_rows_h2d_async".into(),
            );
        }
        #[cfg(feature = "cuda")]
        {
            use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};
            use crate::device::cuda::{CudaBuffer, CudaDevice};

            if !CudaDevice::is_hardware_available() {
                return Err(WeightError::new(
                    "cannot stage PLE table H2D: CUDA runtime/hardware is unavailable",
                ));
            }
            let rt = CudaRuntimeApi::load().map_err(WeightError::new)?;
            let total_bytes = self.weights.len();
            let reuse_existing = self
                .device_buffer
                .as_ref()
                .is_some_and(|arc| arc.byte_len == total_bytes && Arc::strong_count(arc) == 1);
            if !reuse_existing {
                let buf = CudaBuffer::alloc_bytes(total_bytes).map_err(WeightError::new)?;
                self.device_buffer = Some(Arc::new(buf));
            }
            if total_bytes > 0 {
                let dst_ptr = self
                    .device_buffer
                    .as_ref()
                    .ok_or_else(|| WeightError::new("missing PLE device buffer"))?
                    .ptr;
                let rc = unsafe {
                    (rt.cuda_memcpy_async)(
                        dst_ptr as *mut std::os::raw::c_void,
                        self.weights.as_ptr().cast(),
                        total_bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    )
                };
                rt.check(rc, "cudaMemcpyAsync(PLE table H2D)")
                    .map_err(WeightError::new)?;
            }
            Ok(true)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = stream;
            Err(WeightError::new(
                "cannot stage PLE table H2D: compiled without `cuda` feature",
            ))
        }
    }

    /// Gather FP8 rows for `indices` into `host_staging` and asynchronously copy
    /// them to `device_dst_ptr` on `stream`.
    pub fn stage_rows_h2d_async(
        &self,
        indices: &[i64],
        host_staging: &mut [u8],
        device_dst_ptr: u64,
        device_dst_bytes: usize,
        stream: *mut std::os::raw::c_void,
    ) -> Result<usize, WeightError> {
        let bytes = self.gather_rows_fp8(indices, host_staging)?;
        if bytes > device_dst_bytes {
            return Err(WeightError::new(format!(
                "PLE device staging buffer too small: need {bytes} bytes, got {device_dst_bytes}"
            )));
        }
        if bytes == 0 {
            return Ok(0);
        }
        #[cfg(feature = "cuda")]
        {
            use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};
            use crate::device::cuda::CudaDevice;

            if device_dst_ptr == 0 {
                return Err(WeightError::new(
                    "PLE device staging destination pointer is null",
                ));
            }
            if !CudaDevice::is_hardware_available() {
                return Err(WeightError::new(
                    "cannot stage gathered PLE rows H2D: CUDA runtime/hardware is unavailable",
                ));
            }
            let rt = CudaRuntimeApi::load().map_err(WeightError::new)?;
            let rc = unsafe {
                (rt.cuda_memcpy_async)(
                    device_dst_ptr as *mut std::os::raw::c_void,
                    host_staging.as_ptr().cast(),
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            };
            rt.check(rc, "cudaMemcpyAsync(PLE rows H2D)")
                .map_err(WeightError::new)?;
            Ok(bytes)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (device_dst_ptr, stream);
            Err(WeightError::new(
                "cannot stage gathered PLE rows H2D: compiled without `cuda` feature",
            ))
        }
    }

    pub fn dequantize(&self) -> Result<TensorFp32, String> {
        self.validate_geometry().map_err(String::from)?;
        if self.is_disk_backed() {
            return Err(
                "full dequantization is unavailable for disk-backed PLE; use gather_rows_fp8"
                    .into(),
            );
        }
        match &self.format {
            PleTableFormat::Fp8 => TensorFp32::from_f32_rows(
                self.shape,
                self.weights
                    .as_slice()
                    .iter()
                    .enumerate()
                    .map(|(index, value)| {
                        fp8_e4m3_to_f32(*value)
                            * self.shard_scales[(index / self.shape[1]) / self.shard_rows]
                    })
                    .collect(),
            ),
            PleTableFormat::Nf4 {
                dim,
                channel_scales_f16_le,
                codebook_f32,
            } => {
                let row_bytes = self.shape[1];
                let rows = self.shape[0];
                let mut out = vec![0.0f32; rows * *dim];
                let weights = self.weights.as_slice();
                for r in 0..rows {
                    decode_nf4_interleaved_row_into(
                        &weights[r * row_bytes..(r + 1) * row_bytes],
                        channel_scales_f16_le,
                        codebook_f32,
                        &mut out[r * *dim..(r + 1) * *dim],
                    )?;
                }
                TensorFp32::from_f32_rows([rows, *dim], out)
            }
        }
    }
}

/// Assemble every PLE shard in index order using bounded host staging.
/// `write` is invoked sequentially; byte offsets therefore always refer to
/// the final concatenated table despite index/shard file iteration order.
fn assemble_ple_table(
    reader: &mut TensorReader,
    sources: &[String],
    scratch: &mut [u8],
    mut write: Option<&mut dyn FnMut(usize, &[u8]) -> Result<(), String>>,
    tier: PleStorageTier,
) -> Result<PleHostTable, String> {
    if sources.is_empty() || scratch.is_empty() {
        return Err("PLE assembly requires sources and a nonempty staging buffer".into());
    }
    let mut shard_scales = Vec::with_capacity(sources.len());
    let mut shard_rows = 0usize;
    let mut width = 0usize;
    let mut disk_shards = Vec::with_capacity(sources.len());
    for (expected, source) in sources.iter().enumerate() {
        let (_, index) = crate::hugging_face::names::parse_ple_shard_name(source)
            .ok_or_else(|| format!("not a PLE shard: {source}"))?;
        if index != expected {
            return Err(format!("PLE shard {index} appears at position {expected}"));
        }
        let entry = reader.entry(source)?;
        if entry.dtype != "F8_E4M3" || entry.shape.len() != 2 {
            return Err(format!("{source}: expected a 2D F8_E4M3 PLE table"));
        }
        if expected == 0 {
            shard_rows = entry.shape[0];
            width = entry.shape[1];
            if shard_rows == 0 || width == 0 {
                return Err(format!("{source}: PLE shard dimensions must be positive"));
            }
        } else if entry.shape != [shard_rows, width] {
            return Err(format!("{source}: inconsistent PLE shard dimensions"));
        }
        if matches!(tier, PleStorageTier::Disk | PleStorageTier::Auto) {
            let (shard, data_start, _) = reader.locate(source)?;
            disk_shards.push(PleDiskShard {
                path: reader.hf_dir.join(shard),
                data_offset: data_start + entry.start,
            });
        }
        let scale_name = probe_scale_name(reader.index(), source);
        let scale = reader.read(&scale_name)?;
        if !matches!(scale.dtype.as_str(), "BF16" | "F32")
            || scale.shape != [1]
            || decode_scale_f32(&scale.dtype, &scale.data)?
                .iter()
                .filter(|value| value.is_finite())
                .count()
                != 1
        {
            return Err(format!(
                "{scale_name}: expected a scalar [1] BF16/F32 PLE scale"
            ));
        }
        shard_scales.push(decode_scale_f32(&scale.dtype, &scale.data)?[0]);
    }
    let rows = shard_rows
        .checked_mul(sources.len())
        .ok_or_else(|| "PLE row count overflows usize".to_string())?;
    let total_bytes = rows
        .checked_mul(width)
        .ok_or_else(|| "PLE byte count overflows usize".to_string())?;
    let effective_tier = if tier == PleStorageTier::Auto {
        let chosen = ple_auto_tier_chosen(total_bytes);
        eprintln!(
            "[qwen4-ple] auto tier selected {:?} (ple={:.1} MiB, avail_ram={:?} MiB)",
            chosen,
            total_bytes as f64 / (1024.0 * 1024.0),
            available_host_ram_bytes().map(|a| a / (1024 * 1024)),
        );
        chosen
    } else {
        tier
    };
    let use_gpu = effective_tier == PleStorageTier::Gpu;
    let disk_backed = effective_tier == PleStorageTier::Disk;
    if disk_backed && disk_shards.len() != sources.len() {
        return Err("PLE disk shard metadata is incomplete".into());
    }
    let mut weights = if disk_backed {
        PleHostBuffer::new_zeroed(0)
    } else if !use_gpu && total_bytes > 512 * 1024 * 1024 {
        PleHostBuffer::new_host_aligned(total_bytes)
    } else {
        PleHostBuffer::new_zeroed(total_bytes)
    };
    if !disk_backed {
        let mut total_offset = 0usize;
        for source in sources {
            reader.stream_raw(
                source,
                scratch,
                |_| Ok(()),
                |_, _, chunk| {
                    if let Some(write) = write.as_deref_mut() {
                        write(total_offset, chunk)?;
                    }
                    let end = total_offset
                        .checked_add(chunk.len())
                        .ok_or_else(|| "PLE byte offset overflow".to_string())?;
                    if end > total_bytes {
                        return Err("PLE byte count exceeds assembled dimensions".into());
                    }
                    weights.as_mut_slice()[total_offset..end].copy_from_slice(chunk);
                    total_offset = end;
                    Ok(())
                },
            )?;
        }
        if total_offset != total_bytes {
            return Err("PLE byte count does not match assembled dimensions".into());
        }
    }
    let mut table = PleHostTable {
        shape: [rows, width],
        weights,
        shard_scales,
        shard_rows,
        use_gpu,
        format: PleTableFormat::Fp8,
        disk_shards: disk_backed.then_some(PleDiskShards::new(
            disk_shards,
            shard_rows,
            width,
        )),
        #[cfg(feature = "cuda")]
        device_buffer: None,
    };
    table.validate_geometry().map_err(String::from)?;
    #[cfg(feature = "cuda")]
    if use_gpu && crate::device::cuda::CudaDevice::is_hardware_available() {
        table
            .stage_h2d_async(std::ptr::null_mut())
            .map_err(String::from)?;
        let rt = crate::device::cuda::ffi::CudaRuntimeApi::load()?;
        let rc = unsafe { (rt.cuda_stream_synchronize)(std::ptr::null_mut()) };
        rt.check(rc, "cudaStreamSynchronize(PLE table H2D)")?;
    }
    #[cfg(not(feature = "cuda"))]
    let _ = &mut table;
    Ok(table)
}

pub fn assemble_ple_host_table_with(
    reader: &mut TensorReader,
    sources: &[String],
    scratch: &mut [u8],
    mut write: impl FnMut(usize, &[u8]) -> Result<(), String>,
) -> Result<PleHostTable, String> {
    let tier = PleStorageTier::from_env().map_err(String::from)?;
    if tier == PleStorageTier::Disk {
        return assemble_ple_table(reader, sources, scratch, None, tier);
    }
    assemble_ple_table(reader, sources, scratch, Some(&mut write), tier)
}

pub fn assemble_ple_host_table(
    reader: &mut TensorReader,
    sources: &[String],
    scratch: &mut [u8],
) -> Result<PleHostTable, String> {
    let tier = PleStorageTier::from_env().map_err(String::from)?;
    assemble_ple_table(reader, sources, scratch, None, tier)
}

/// Assemble a Sprint 35.4 NF4 interleaved PLE table from sidecar shards
/// (`dragha_engine_ple_nf4.*`) across RAM-pinned, GPU, or disk-backed tiers.
///
/// Requires exact sidecar keys (no `model.` prefix alias or FP8 fallback) once
/// the caller has validated `marker` from `config.json`.
pub fn assemble_ple_nf4_host_table_with_tier(
    reader: &mut TensorReader,
    layer: usize,
    num_shards: usize,
    marker: &PleNf4PackMarker,
    scratch: &mut [u8],
    tier: PleStorageTier,
) -> Result<PleHostTable, String> {
    if num_shards == 0 || scratch.is_empty() {
        return Err("NF4 PLE assembly requires >= 1 shard and a nonempty staging buffer".into());
    }
    let ch_name = ple_nf4_channel_scales_name(layer);
    if !reader.index().contains_key(&ch_name) {
        return Err(format!(
            "{ch_name}: missing NF4 PLE channel_scales sidecar (marker active)"
        ));
    }
    let ch_raw = reader.read(&ch_name)?;
    if ch_raw.dtype != "F16" || ch_raw.shape != [marker.dim] || ch_raw.data.len() != marker.dim * 2
    {
        return Err(format!(
            "{ch_name}: expected F16 [{}] channel_scales, got {} {:?} ({} bytes)",
            marker.dim,
            ch_raw.dtype,
            ch_raw.shape,
            ch_raw.data.len()
        ));
    }
    for (idx, chunk) in ch_raw.data.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let val = f16_to_f32(bits);
        if !val.is_finite() || val <= 0.0 {
            return Err(format!(
                "{ch_name}: channel scale at dim {idx} must be positive and finite (got F16 0x{bits:04x})"
            ));
        }
    }

    let cb_name = ple_nf4_codebook_name(layer);
    if !reader.index().contains_key(&cb_name) {
        return Err(format!(
            "{cb_name}: missing NF4 PLE codebook sidecar (marker active)"
        ));
    }
    let cb_raw = reader.read(&cb_name)?;
    if cb_raw.dtype != "F32" || cb_raw.shape != [16] || cb_raw.data.len() != 64 {
        return Err(format!(
            "{cb_name}: expected F32 [16] codebook, got {} {:?} ({} bytes)",
            cb_raw.dtype,
            cb_raw.shape,
            cb_raw.data.len()
        ));
    }
    let mut codebook_f32 = [0.0f32; 16];
    for (i, chunk) in cb_raw.data.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err(format!("{cb_name}: codebook entry {i} is non-finite ({v})"));
        }
        codebook_f32[i] = v;
    }

    let mut shard_names = Vec::with_capacity(num_shards);
    let mut disk_shards = Vec::with_capacity(num_shards);
    let mut shard_rows = 0usize;
    for s in 0..num_shards {
        let name = ple_nf4_shard_name(layer, s);
        if !reader.index().contains_key(&name) {
            return Err(format!(
                "{name}: missing NF4 PLE shard {s}/{num_shards} (marker active)"
            ));
        }
        let entry = reader.entry(&name)?;
        if entry.dtype != "U8" || entry.shape.len() != 2 || entry.shape[1] != marker.row_bytes {
            return Err(format!(
                "{name}: expected U8 [shard_rows, {}], got {} {:?}",
                marker.row_bytes, entry.dtype, entry.shape
            ));
        }
        if s == 0 {
            shard_rows = entry.shape[0];
            if shard_rows == 0 {
                return Err(format!("{name}: NF4 PLE shard rows must be positive"));
            }
        } else if entry.shape[0] != shard_rows {
            return Err(format!(
                "{name}: inconsistent NF4 PLE shard rows {} (expected {shard_rows})",
                entry.shape[0]
            ));
        }
        if matches!(tier, PleStorageTier::Disk | PleStorageTier::Auto) {
            let (shard_file, data_start, _) = reader.locate(&name)?;
            disk_shards.push(PleDiskShard {
                path: reader.hf_dir.join(shard_file),
                data_offset: data_start + entry.start,
            });
        }
        shard_names.push(name);
    }

    let rows = shard_rows
        .checked_mul(num_shards)
        .ok_or_else(|| "NF4 PLE row count overflows usize".to_string())?;
    let total_bytes = rows
        .checked_mul(marker.row_bytes)
        .ok_or_else(|| "NF4 PLE byte count overflows usize".to_string())?;
    let effective_tier = if tier == PleStorageTier::Auto {
        let chosen = ple_auto_tier_chosen(total_bytes);
        eprintln!(
            "[qwen4-ple] auto tier selected {:?} for NF4 PLE (ple={:.1} MiB, avail_ram={:?} MiB)",
            chosen,
            total_bytes as f64 / (1024.0 * 1024.0),
            available_host_ram_bytes().map(|a| a / (1024 * 1024)),
        );
        chosen
    } else {
        tier
    };
    let use_gpu = effective_tier == PleStorageTier::Gpu;
    let disk_backed = effective_tier == PleStorageTier::Disk;
    if disk_backed && disk_shards.len() != num_shards {
        return Err("NF4 PLE disk shard metadata is incomplete".into());
    }
    let mut weights = if disk_backed {
        PleHostBuffer::new_zeroed(0)
    } else if !use_gpu && total_bytes > 512 * 1024 * 1024 {
        PleHostBuffer::new_host_aligned(total_bytes)
    } else {
        PleHostBuffer::new_zeroed(total_bytes)
    };
    if !disk_backed {
        let mut total_offset = 0usize;
        for name in &shard_names {
            reader.stream_raw(
                name,
                scratch,
                |_| Ok(()),
                |_, _, chunk| {
                    let end = total_offset
                        .checked_add(chunk.len())
                        .ok_or_else(|| "NF4 PLE byte offset overflow".to_string())?;
                    if end > total_bytes {
                        return Err("NF4 PLE byte count exceeds assembled dimensions".into());
                    }
                    weights.as_mut_slice()[total_offset..end].copy_from_slice(chunk);
                    total_offset = end;
                    Ok(())
                },
            )?;
        }
        if total_offset != total_bytes {
            return Err("NF4 PLE byte count does not match assembled dimensions".into());
        }
    }
    let mut table = PleHostTable {
        shape: [rows, marker.row_bytes],
        weights,
        shard_scales: vec![1.0; num_shards],
        shard_rows,
        use_gpu,
        format: PleTableFormat::Nf4 {
            dim: marker.dim,
            channel_scales_f16_le: ch_raw.data,
            codebook_f32,
        },
        disk_shards: disk_backed.then_some(PleDiskShards::new(
            disk_shards,
            shard_rows,
            marker.row_bytes,
        )),
        #[cfg(feature = "cuda")]
        device_buffer: None,
    };
    table.validate_geometry().map_err(String::from)?;
    #[cfg(feature = "cuda")]
    if use_gpu && crate::device::cuda::CudaDevice::is_hardware_available() {
        table
            .stage_h2d_async(std::ptr::null_mut())
            .map_err(String::from)?;
        let rt = crate::device::cuda::ffi::CudaRuntimeApi::load()?;
        let rc = unsafe { (rt.cuda_stream_synchronize)(std::ptr::null_mut()) };
        rt.check(rc, "cudaStreamSynchronize(NF4 PLE table H2D)")?;
    }
    #[cfg(not(feature = "cuda"))]
    let _ = &mut table;
    Ok(table)
}

pub fn assemble_ple_nf4_host_table(
    reader: &mut TensorReader,
    layer: usize,
    num_shards: usize,
    marker: &PleNf4PackMarker,
    scratch: &mut [u8],
) -> Result<PleHostTable, String> {
    let tier = PleStorageTier::from_env().map_err(String::from)?;
    assemble_ple_nf4_host_table_with_tier(reader, layer, num_shards, marker, scratch, tier)
}

/// Read this rank's rows from the HF global Engram/PLE table in chunks,
/// starting at `row_start`. Alignment rows beyond the vocabulary keep zero
/// weights and unit scale. Qwen4 PLE shards carry the shared BF16 scalar
/// `weight_scale` (`fp8 * weight_scale`); other scale dtypes decode via
/// [`decode_scale_f32`]. FIXME(gpu): no device-resident global table / D2H staging.
pub fn load_engram_tables(
    params: &HashMap<String, ParamMeta>,
    coverage: &HFCoverage,
    hf_dir: &Path,
) -> Result<(HashMap<String, LoadedParam>, LoadStats), String> {
    let mut stats = LoadStats {
        engram_tables: 0,
        engram_rows: 0,
        ..LoadStats::default()
    };
    let mut loaded = HashMap::new();
    let row_chunk_bytes = 1usize << 28;
    let mut names: Vec<&String> = coverage.engram_tables.keys().collect();
    names.sort();
    for model_name in names {
        let weight_name = &coverage.engram_tables[model_name];
        let Some(param) = params.get(model_name) else {
            continue; // logged as a warning in Python
        };
        if !param.is_engram || param.element_size() != 1 {
            return Err(format!("{model_name}: not an fp8 Engram table"));
        }
        let scale_hf_name = probe_scale_name(&coverage.weight_map, weight_name);
        let shard = shard_of(&coverage.weight_map, weight_name)?;
        if shard_of(&coverage.weight_map, &scale_hf_name)? != shard {
            return Err(format!(
                "{model_name}: weight and scale are not in the same shard"
            ));
        }
        let header = ShardHeader::read(&hf_dir.join(&shard))?;
        let w = header.entry(weight_name)?;
        let s = header.entry(&scale_hf_name)?;
        if !is_fp8_scale_dtype(&s.dtype) {
            return Err(format!(
                "{model_name}: expected FP8 scale (F8_E8M0/F32/BF16), got {}",
                s.dtype
            ));
        }
        let width = w.shape.get(1).copied().unwrap_or(0);
        if width != param.shape.get(1).copied().unwrap_or(0) {
            return Err(format!("{model_name}: HF table width != runtime"));
        }
        let scalar = s.shape.iter().product::<usize>() == 1;
        if !scalar && s.shape.first().copied().unwrap_or(0) != w.shape.first().copied().unwrap_or(0)
        {
            return Err(format!("{model_name}: HF scale rows != table rows"));
        }
        let valid_rows = param.shape[0].min(w.shape[0].saturating_sub(param.row_start));
        if valid_rows == 0 {
            return Err(format!("{model_name}: row_start exceeds the HF table rows"));
        }
        let rows_per_chunk = (row_chunk_bytes / width.max(1)).max(1);
        let sf_width = if scalar {
            1
        } else {
            s.shape.get(1).copied().unwrap_or(1)
        };
        let mut data = vec![0u8; param.shape[0] * width];
        let mut sf = vec![1.0f32; param.shape[0] * sf_width];
        let w_bytes = dtype_itemsize(&w.dtype).unwrap_or(1);
        let s_bytes = dtype_itemsize(&s.dtype).unwrap_or(1);
        // Qwen4 PLE shards share one BF16 scalar: decode once, broadcast over
        // every valid row (`fp8 * weight_scale`); alignment rows keep 1.0.
        let scalar_value = if scalar {
            let mut sf_file = File::open(hf_dir.join(&shard)).map_err(|e| e.to_string())?;
            sf_file
                .seek(SeekFrom::Start((header.data_start + s.start) as u64))
                .map_err(|e| e.to_string())?;
            let mut scalar_buf = vec![0u8; s.end - s.start];
            sf_file
                .read_exact(&mut scalar_buf)
                .map_err(|e| format!("Short HF Engram scale read: {e}"))?;
            let decoded = decode_scale_f32(&s.dtype, &scalar_buf)?;
            if decoded.len() != 1 {
                return Err(format!(
                    "{model_name}: scalar Engram scale decoded to multiple values"
                ));
            }
            Some(decoded[0])
        } else {
            None
        };
        for start in (0..valid_rows).step_by(rows_per_chunk) {
            let stop = (start + rows_per_chunk).min(valid_rows);
            let source = param.row_start + start;
            let mut file = File::open(hf_dir.join(&shard)).map_err(|e| e.to_string())?;
            file.seek(SeekFrom::Start(
                (header.data_start + w.start + source * width * w_bytes) as u64,
            ))
            .map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; (stop - start) * width * w_bytes];
            file.read_exact(&mut buf)
                .map_err(|e| format!("Short HF Engram read: {e}"))?;
            data[start * width..stop * width].copy_from_slice(&buf);
            if let Some(value) = scalar_value {
                for row in start..stop {
                    sf[row * sf_width..(row + 1) * sf_width].fill(value);
                }
            } else {
                let mut file = File::open(hf_dir.join(&shard)).map_err(|e| e.to_string())?;
                file.seek(SeekFrom::Start(
                    (header.data_start + s.start + source * sf_width * s_bytes) as u64,
                ))
                .map_err(|e| e.to_string())?;
                let mut sf_buf = vec![0u8; (stop - start) * sf_width * s_bytes];
                file.read_exact(&mut sf_buf)
                    .map_err(|e| format!("Short HF Engram scale read: {e}"))?;
                let decoded = decode_scale_f32(&s.dtype, &sf_buf)?;
                sf[start * sf_width..stop * sf_width].copy_from_slice(&decoded);
            }
        }
        loaded.insert(
            model_name.clone(),
            LoadedParam {
                name: model_name.clone(),
                shape: param.shape.clone(),
                dtype: param.dtype.clone(),
                data,
                sf: Some(sf),
                packed_sf: None,
                mxfp4: false,
            },
        );
        stats.engram_rows += valid_rows;
        stats.engram_tables += 1;
    }
    Ok((loaded, stats))
}

pub fn load_ple_tables(
    params: &HashMap<String, ParamMeta>,
    coverage: &HFCoverage,
    hf_dir: &Path,
    scratch: &mut [u8],
) -> Result<(HashMap<String, LoadedParam>, LoadStats), String> {
    let mut reader = TensorReader::new(hf_dir, &coverage.weight_map);
    let mut loaded = HashMap::new();
    let mut stats = LoadStats::default();
    let mut names: Vec<&String> = coverage.ple_tables.keys().collect();
    names.sort();
    for model_name in names {
        let Some(param) = params.get(model_name) else {
            continue;
        };
        if !param.is_engram || param.dtype != "F8_E4M3" {
            return Err(format!(
                "{model_name}: PLE host tables require F8_E4M3 metadata"
            ));
        }
        let table =
            assemble_ple_host_table(&mut reader, &coverage.ple_tables[model_name], scratch)?;
        if table.shape != param.shape.as_slice() {
            return Err(format!(
                "{model_name}: PLE table shape {:?} != {:?}",
                table.shape, param.shape
            ));
        }
        stats.engram_rows += table.shape[0];
        stats.engram_tables += 1;
        loaded.insert(
            model_name.clone(),
            LoadedParam {
                name: model_name.clone(),
                shape: table.shape.to_vec(),
                dtype: "F8_E4M3".to_string(),
                data: table.weights.into_vec(),
                sf: Some(table.shard_scales.clone()),
                packed_sf: Some(
                    table
                        .shard_scales
                        .iter()
                        .flat_map(|scale| f32_to_bf16(*scale).to_le_bytes())
                        .collect(),
                ),
                mxfp4: false,
            },
        );
    }
    Ok((loaded, stats))
}

/// Load the parameters in coverage from HF safetensors into CPU buffers.
/// Three channels: per-parameter, layer-aggregated routed experts, and Engram
/// tables. Tied parameters must already share storage when the model is
/// materialized; only their source is loaded here.
pub fn load_covered_params(
    params: &HashMap<String, ParamMeta>,
    coverage: &HFCoverage,
    local_expert_ids: &HashMap<String, Vec<usize>>,
    hf_dir: &Path,
) -> Result<(HashMap<String, LoadedParam>, LoadStats), String> {
    let started = Instant::now();
    let mut loaded = HashMap::new();
    let mut stats = LoadStats {
        aliases: coverage.aliases.len(),
        ..LoadStats::default()
    };
    let mut todo: Vec<(&String, &Vec<String>)> = coverage
        .tensors
        .iter()
        .filter(|(cm, _)| params.contains_key(*cm))
        .collect();
    todo.sort_by(|a, b| a.0.cmp(b.0));
    let mut reader = TensorReader::new(hf_dir, &coverage.weight_map);
    let mut fp8_names = Vec::new();
    let mut fp8_count = 0;
    for (model_name, names) in todo {
        let param = &params[model_name];
        if param.element_size() == 0 || param.is_engram || param.mxfp4 {
            return Err(format!(
                "{model_name}: unsupported dtype or Engram/MXFP4 parameter on ordinary path"
            ));
        }
        let tensor = if is_fused_projection(model_name)
            && param.dtype == "BF16"
            && !param.is_engram
            && !param.mxfp4
        {
            read_fused_dense_matrix(&mut reader, model_name, names)?
        } else {
            reader.read_concat(names)?
        };
        if tensor.shape != param.shape {
            return Err(format!(
                "{model_name}: HF shape {:?} != model shape {:?}",
                tensor.shape, param.shape
            ));
        }
        let mut sf = None;
        let mut packed_sf = None;
        let is_fp8 = param.dtype.starts_with("F8_") || param.dtype.starts_with("FP8");
        if is_fp8 {
            fp8_count += 1;
            let scale_names: Vec<String> = names
                .iter()
                .map(|n| probe_scale_name(&coverage.weight_map, n))
                .collect();
            let scales = reader.read_concat(&scale_names)?;
            if !is_fp8_scale_dtype(&scales.dtype) {
                return Err(format!(
                    "{model_name}: expected FP8 scale (F8_E8M0/F32/BF16), got {}",
                    scales.dtype
                ));
            }
            sf = Some(decode_scale_f32(&scales.dtype, &scales.data)?);
            packed_sf = Some(scales.data);
            let modern_native_scale = matches!(scales.dtype.as_str(), "F32" | "BF16")
                || is_fused_projection(model_name) && param.dtype == "BF16";
            if !modern_native_scale {
                // Only legacy UE8M0 storage uses the I16/I32 view packing
                // recipe. Qwen4 F32 blocks and scalar scales are already in
                // their final representation and need no UE8M0 transposition.
                fp8_names.push(model_name.clone());
            }
        }
        loaded.insert(
            model_name.clone(),
            LoadedParam {
                name: model_name.clone(),
                shape: tensor.shape,
                dtype: tensor.dtype,
                data: tensor.data,
                sf,
                packed_sf,
                mxfp4: false,
            },
        );
        stats.params += 1;
    }
    if !fp8_names.is_empty() {
        let _plan = plan_ue8m0(&fp8_names, params)?; // native packing happens on device
    }
    stats.fp8 = fp8_count;
    let _ = log_load_phase("ordinary", started);
    let started = Instant::now();
    let (expert_params, expert_stats) =
        load_expert_params(params, coverage, local_expert_ids, hf_dir)?;
    loaded.extend(expert_params);
    stats.merge(&expert_stats);
    let _ = log_load_phase("experts", started);
    let started = Instant::now();
    let (ple_params, ple_stats) =
        load_ple_tables(params, coverage, hf_dir, &mut vec![0u8; 1usize << 20])?;
    loaded.extend(ple_params);
    stats.merge(&ple_stats);
    let (engram_params, engram_stats) = load_engram_tables(params, coverage, hf_dir)?;
    loaded.extend(engram_params);
    stats.merge(&engram_stats);
    let _ = log_load_phase("engram", started);
    Ok((loaded, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn write_shard(dir: &Path, shard: &str, entries: Value, data: &[u8]) {
        let header = serde_json::to_vec(&entries).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(data);
        std::fs::write(dir.join(shard), bytes).unwrap();
    }

    fn tmp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dragha_engine_weights_test_{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn gpt_cfg() -> AttrDict {
        AttrDict::from_value(json!({
            "num_hidden_layers": 2,
            "moe": {"n_routed_experts": 2},
            "dflash_cfg": {"moe": {"n_routed_experts": 2}}
        }))
    }

    #[test]
    fn ue8m0_scale_restore_is_lossless() {
        assert_eq!(ue8m0_to_fp32(127), 1.0);
        assert_eq!(ue8m0_to_fp32(128), 2.0);
        assert_eq!(ue8m0_to_fp32(126), 0.5);
        assert_eq!(ue8m0_bytes_to_f32(&[126, 127, 128]), vec![0.5, 1.0, 2.0]);
        assert_eq!(dtype_itemsize("BF16"), Some(2));
        assert_eq!(dtype_itemsize("F8_E8M0"), Some(1));
        assert_eq!(dtype_itemsize("UNKNOWN"), None);
    }

    #[test]
    fn build_coverage_channels() {
        let mut weight_map = HashMap::new();
        weight_map.insert(
            "model.language_model.embed_tokens.weight".into(),
            "s0".into(),
        );
        weight_map.insert(
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight".into(),
            "s0".into(),
        );
        weight_map.insert(
            "model.language_model.layers.0.mlp.shared_expert.up_proj.weight".into(),
            "s0".into(),
        );
        weight_map.insert(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight".into(),
            "s0".into(),
        );
        weight_map.insert(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale".into(),
            "s0".into(),
        );
        for e in 0..2 {
            for w in ["gate_proj", "up_proj", "down_proj"] {
                let name = format!("model.language_model.layers.0.mlp.experts.{e}.{w}.weight");
                weight_map.insert(name.clone(), "s0".into());
                weight_map.insert(scale_name(&name), "s0".into());
            }
        }
        let cov = build_coverage(&weight_map, &gpt_cfg()).unwrap();
        assert_eq!(cov.tensors["module.module.0.emb.tok_emb.weight"].len(), 1);
        assert_eq!(
            cov.tensors["module.module.1.mlp.shared_expert.gate_up_proj.weight"].len(),
            2
        );
        assert!(!cov
            .tensors
            .contains_key("module.module.1.mlp.shared_expert.up_proj.weight"));
        assert_eq!(cov.expert_tensors.len(), 2);
        assert_eq!(
            cov.expert_tensors["module.module.1.experts.linear1.weight"].len(),
            2
        );
        assert_eq!(
            cov.expert_tensors["module.module.1.experts.linear2.weight"].len(),
            2
        );
        assert_eq!(cov.engram_tables.len(), 1);
        assert!(cov
            .model_names()
            .contains("module.module.0.emb.tok_emb.weight"));
        let aliased = cov.with_aliases(HashMap::from([(
            "module.module.8.emb.tok_emb.weight".to_string(),
            "module.module.0.emb.tok_emb.weight".to_string(),
        )]));
        assert_eq!(aliased.aliases.len(), 1);
    }

    #[test]
    fn shard_reader_validates_and_concats() {
        let dir = tmp_dir("reader");
        let entries = json!({
            "w0": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
            "w1": {"dtype": "F32", "shape": [1, 2], "data_offsets": [16, 24]}
        });
        let mut data = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        write_shard(&dir, "s0", entries, &data);
        let index = HashMap::from([
            ("w0".to_string(), "s0".to_string()),
            ("w1".to_string(), "s0".to_string()),
        ]);
        let mut reader = TensorReader::new(&dir, &index);
        let t = reader.read("w0").unwrap();
        assert_eq!(t.shape, vec![2, 2]);
        assert_eq!(t.data.len(), 16);
        let cat = reader
            .read_concat(&["w0".to_string(), "w1".to_string()])
            .unwrap();
        assert_eq!(cat.shape, vec![3, 2]);
        assert_eq!(cat.data.len(), 24);
        assert!(reader.read("missing").is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tensor_stream_preserves_packed_weights_and_scales() {
        let dir = tmp_dir("packed-stream");
        write_shard(
            &dir,
            "s0",
            json!({
                "weight": {"dtype": "I8", "shape": [1, 5], "data_offsets": [0, 5]},
                "scale": {"dtype": "F8_E8M0", "shape": [1, 1], "data_offsets": [5, 6]}
            }),
            &[0xaa, 0x01, 0xff, 0x8e, 0x09, 128],
        );
        let index = HashMap::from([
            ("weight".into(), "s0".into()),
            ("scale".into(), "s0".into()),
        ]);
        let mut reader = TensorReader::new(&dir, &index);
        for (name, dtype, shape, bytes) in [
            (
                "weight",
                "I8",
                vec![1, 5],
                &[0xaa, 0x01, 0xff, 0x8e, 0x09][..],
            ),
            ("scale", "F8_E8M0", vec![1, 1], &[128][..]),
        ] {
            let data = reader
                .stream_raw(
                    name,
                    &mut [0; 2],
                    |entry| {
                        assert_eq!(entry.dtype, dtype);
                        assert_eq!(entry.shape, shape);
                        Ok(Vec::with_capacity(entry.end - entry.start))
                    },
                    |data, offset, chunk| {
                        assert_eq!(offset, data.len());
                        assert!(chunk.len() <= 2);
                        data.extend_from_slice(chunk);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(data, bytes);
        }
        let failure = reader.stream_raw(
            "weight",
            &mut [0; 2],
            |_| Ok(()),
            |_, _, _| Err("destination failed".into()),
        );
        assert_eq!(failure.unwrap_err(), "destination failed");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    #[cfg(feature = "cuda")]
    #[ignore = "requires a physical CUDA device"]
    fn tensor_stream_cuda_round_trips_packed_bytes() {
        let dir = tmp_dir("packed-stream-cuda");
        let packed = [0xaa, 0x01, 0xff, 0x8e, 0x09];
        write_shard(
            &dir,
            "s0",
            json!({
                "weight": {"dtype": "I8", "shape": [1, 5], "data_offsets": [0, 5]},
                "scale": {"dtype": "F8_E8M0", "shape": [1, 1], "data_offsets": [5, 6]}
            }),
            &[packed.as_slice(), &[128]].concat(),
        );
        let index = HashMap::from([
            ("weight".into(), "s0".into()),
            ("scale".into(), "s0".into()),
        ]);
        let mut reader = TensorReader::new(&dir, &index);
        for (name, dtype, expected) in [
            ("weight", "I8", packed.as_slice()),
            ("scale", "F8_E8M0", &[128][..]),
        ] {
            let (entry, device) = reader.stream_to_cuda(name, &mut [0; 2]).unwrap();
            assert_eq!(entry.dtype, dtype);
            assert_eq!(device.to_host_bytes().unwrap(), expected);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hc_and_sink_name_detection() {
        assert!(is_hc_fn("module.module.1.hc_attn_fn"));
        assert!(is_hc_fn("module.module.3.block.hc_ffn_fn"));
        assert!(is_hc_fn("module.module.5.hc_head_layer_fn"));
        assert!(is_sink("module.module.1.block.self_attn.attn_sink_params"));
        assert!(!is_sink("module.module.1.self_attn.Wq.A.weight"));
        assert!(!is_hc_fn("module.module.x.hc_attn_fn"));
    }

    #[test]
    fn validate_and_load_ordinary_fp8_param() {
        let dir = tmp_dir("load");
        let w_name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
        let s_name = scale_name(w_name);
        let mut entries = Map::new();
        entries.insert(
            w_name.to_string(),
            json!({"dtype": "F8_E4M3", "shape": [2, 2], "data_offsets": [0, 4]}),
        );
        entries.insert(
            s_name.clone(),
            json!({"dtype": "F32", "shape": [1, 1], "data_offsets": [4, 8]}),
        );
        write_shard(
            &dir,
            "s0",
            Value::Object(entries),
            &[1, 2, 3, 4, 0, 0, 128, 63],
        );
        let index = HashMap::from([
            (w_name.to_string(), "s0".to_string()),
            (s_name.clone(), "s0".to_string()),
        ]);
        let cov = build_coverage(&index, &gpt_cfg()).unwrap();
        let cm = "module.module.1.linear_attn.in_proj_qkv.weight";
        let mut meta = ParamMeta::new(cm, vec![2, 2], "F8_E4M3");
        meta.sf = Some(ScaleMeta {
            shape: vec![1, 1],
            dtype: "F32".to_string(),
            device_cpu: true,
        });
        let params = HashMap::from([(cm.to_string(), meta)]);
        validate_hf_shapes(&params, &cov, &dir).unwrap();
        let (loaded, stats) = load_covered_params(&params, &cov, &HashMap::new(), &dir).unwrap();
        assert_eq!(stats.params, 1);
        assert_eq!(stats.fp8, 1);
        assert_eq!(loaded[cm].data, vec![1, 2, 3, 4]);
        assert_eq!(loaded[cm].sf.clone().unwrap(), vec![1.0]);
        let mut bad = params.clone();
        bad.get_mut(cm).unwrap().shape = vec![4, 1];
        assert!(validate_hf_shapes(&bad, &cov, &dir).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expert_and_engram_loading() {
        check_expert_loading("experts", |_, _, _, _, _| {});
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a physical CUDA device"]
    fn packed_experts_round_trip_on_cuda() {
        check_expert_loading("experts-cuda", |reader, param, coverage, ids, expected| {
            let (weights, scales) =
                load_packed_experts_to_cuda(reader, param, coverage, ids, &mut [0; 3]).unwrap();
            assert_eq!(weights.to_host_bytes().unwrap(), expected.data);
            assert_eq!(
                scales.to_host_bytes().unwrap(),
                expected.packed_sf.as_deref().unwrap()
            );
        });
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a physical CUDA device and the DeepGEMM shim"]
    fn packed_checkpoint_executes_routed_mega_moe_on_cuda() {
        use crate::device::cuda::vendor::deep_gemm::{
            packed_routed_moe, quantize_mxfp8_rows, MmaKind, PackedRoutedMoeInput, SymBufferSpec,
        };

        const WIDTH: usize = 256;
        const INTERMEDIATE: usize = 128;
        const EXPERTS: usize = 2;
        const TOKENS: usize = 3;
        let dir = tmp_dir("packed-weights-mega-moe");
        let mut entries = Map::new();
        let mut data = Vec::new();
        let mut index = HashMap::new();
        for expert in 0..EXPERTS {
            for (projection, rows, inputs, packed, scale) in [
                ("gate_proj", INTERMEDIATE, WIDTH, 0x22, 127u8),
                ("up_proj", INTERMEDIATE, WIDTH, 0x22, 120 + expert as u8),
                ("down_proj", WIDTH, INTERMEDIATE, 0x44, 127u8),
            ] {
                let name = format!(
                    "model.language_model.layers.0.mlp.experts.{expert}.{projection}.weight"
                );
                for (tensor, dtype, cols, byte) in [
                    (scale_name(&name), "F8_E8M0", inputs / 32, scale),
                    (name, "I8", inputs / 2, packed),
                ] {
                    let start = data.len();
                    data.resize(start + rows * cols, byte);
                    entries.insert(
                        tensor.clone(),
                        json!({"dtype": dtype, "shape": [rows, cols], "data_offsets": [start, data.len()]}),
                    );
                    index.insert(tensor, "s0".to_string());
                }
            }
        }
        write_shard(&dir, "s0", Value::Object(entries), &data);
        let coverage = build_coverage(&index, &gpt_cfg()).unwrap();
        let mut reader = TensorReader::new(&dir, &index);
        let mut load = |name, rows, inputs| {
            let mut meta = ParamMeta::new(name, vec![EXPERTS, rows, inputs / 2], "I8");
            meta.sf = Some(ScaleMeta {
                shape: vec![EXPERTS, rows, inputs / 64],
                dtype: "I16".to_string(),
                device_cpu: true,
            });
            load_packed_experts_to_cuda(&mut reader, &meta, &coverage, &[1, 0], &mut [0; 97])
                .unwrap()
        };
        let (gate_up, gate_up_scales) = load(
            "module.module.1.experts.linear1.weight",
            2 * INTERMEDIATE,
            WIDTH,
        );
        let (down, down_scales) = load(
            "module.module.1.experts.linear2.weight",
            WIDTH,
            INTERMEDIATE,
        );
        let spec = SymBufferSpec {
            num_ranks: 1,
            num_experts: EXPERTS,
            num_max_tokens_per_rank: TOKENS,
            num_topk: 1,
            hidden: WIDTH,
            intermediate_hidden: INTERMEDIATE,
            num_shared_experts: 0,
            mma_kind: MmaKind::MxFp8Fp4,
        };
        let mut rows = [0.0; TOKENS * WIDTH];
        for token in 0..TOKENS {
            rows[token * WIDTH] = 1.0;
        }
        let (activations, activation_scales) = quantize_mxfp8_rows(&rows, WIDTH).unwrap();
        let output = unsafe {
            packed_routed_moe(
                &spec,
                (&gate_up, &gate_up_scales),
                (&down, &down_scales),
                PackedRoutedMoeInput {
                    activations: &activations,
                    activation_scales: &activation_scales,
                    expert_ids: &[0, 1, -1],
                    route_weights: &[1.0; TOKENS],
                    activation_clamp: 0.0,
                },
            )
        }
        .unwrap();
        let output = output.to_host_bytes().unwrap();
        assert_eq!(output.len(), TOKENS * WIDTH * 2);
        let silu_times_up = 2.0 / (1.0 + (-1.0f32).exp());
        for (row, expected) in
            output
                .chunks_exact(WIDTH * 2)
                .zip([2.0 * silu_times_up, silu_times_up, 0.0])
        {
            for word in row.chunks_exact(2) {
                let actual =
                    f32::from_bits(u32::from(u16::from_ne_bytes([word[0], word[1]])) << 16);
                assert!(
                    (actual - expected).abs() <= 0.004 * expected,
                    "{actual} != {expected}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn check_expert_loading(
        fixture: &str,
        check_device: impl FnOnce(&mut TensorReader, &ParamMeta, &HFCoverage, &[usize], &LoadedParam),
    ) {
        let dir = tmp_dir(fixture);
        let mut entries = Map::new();
        let mut data = Vec::new();
        let mut weight_map = HashMap::new();
        for e in 0..2 {
            for (projection, w) in ["gate_proj", "up_proj", "down_proj"]
                .into_iter()
                .enumerate()
            {
                let name = format!("model.language_model.layers.0.mlp.experts.{e}.{w}.weight");
                let scale = scale_name(&name);
                let off = data.len();
                let byte = (e * 16 + projection) as u8;
                data.extend_from_slice(&[byte; 4]);
                entries.insert(
                    name.clone(),
                    json!({"dtype": "I8", "shape": [2, 2], "data_offsets": [off, off + 4]}),
                );
                let soff = data.len();
                data.extend_from_slice(&[127 + byte; 4]);
                entries.insert(
                    scale.clone(),
                    json!({"dtype": "F8_E8M0", "shape": [1, 4], "data_offsets": [soff, soff + 4]}),
                );
                weight_map.insert(name, "s0".to_string());
                weight_map.insert(scale, "s0".to_string());
            }
        }
        write_shard(&dir, "s0", Value::Object(entries), &data);
        let cov = build_coverage(&weight_map, &gpt_cfg()).unwrap();
        let cm = "module.module.1.experts.linear1.weight";
        // Runtime layout is (n_local, h_out, h_in//2); linear1 concatenates
        // gate_proj and up_proj along dim 0, so each local expert holds
        // 2*2*2 bytes.
        let mut meta = ParamMeta::new(cm, vec![2, 4, 2], "I8");
        meta.sf = Some(ScaleMeta {
            shape: vec![2, 1, 4],
            dtype: "I16".to_string(),
            device_cpu: true,
        });
        let params = HashMap::from([(cm.to_string(), meta)]);
        let ids = HashMap::from([(cm.to_string(), vec![1usize, 0])]);
        let (loaded, stats) = load_expert_params(&params, &cov, &ids, &dir).unwrap();
        assert_eq!(stats.expert_params, 1);
        assert_eq!(stats.experts, 2);
        assert!(loaded[cm].mxfp4);
        // Full sf buffer: (n_local, 1, 4) elements of I16 = 16 bytes.
        assert_eq!(loaded[cm].packed_sf.clone().unwrap().len(), 16);
        let layout = PackedExpertLayout::new(&params[cm], &cov, &ids[cm]).unwrap();
        let mut reader = TensorReader::new(&dir, &weight_map);
        let mut weights = [0; 16];
        let mut scales = [0; 16];
        layout
            .stream(&mut reader, &mut [0; 3], |scale, offset, chunk| {
                let destination = if scale { &mut scales } else { &mut weights };
                destination[offset..offset + chunk.len()].copy_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        // gate_proj (byte 16/0) streams before up_proj (byte 17/1) per expert.
        assert_eq!(&weights[..4], &[16; 4]);
        assert_eq!(&weights[4..8], &[17; 4]);
        assert_eq!(&weights[8..12], &[0; 4]);
        assert_eq!(&weights[12..], &[1; 4]);
        assert_eq!(weights.as_slice(), loaded[cm].data);
        assert_eq!(scales.as_slice(), loaded[cm].packed_sf.as_deref().unwrap());
        assert!(PackedExpertLayout::new(&params[cm], &cov, &[1, 2]).is_err());
        check_device(&mut reader, &params[cm], &cov, &ids[cm], &loaded[cm]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn stream_concat_and_f32_to_bf16_use_bounded_staging() {
        let dir = tmp_dir("stream-concat-bf16");
        let w1: [f32; 4] = [1.0, -2.5, 3.25, 0.5];
        let w3: [f32; 2] = [-4.0, 8.0];
        let mut payload = Vec::new();
        for v in w1.iter().chain(w3.iter()) {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        write_shard(
            &dir,
            "s0",
            json!({
                "w1": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
                "w3": {"dtype": "F32", "shape": [1, 2], "data_offsets": [16, 24]}
            }),
            &payload,
        );
        let index = HashMap::from([("w1".into(), "s0".into()), ("w3".into(), "s0".into())]);
        let mut reader = TensorReader::new(&dir, &index);
        let names = vec!["w1".to_string(), "w3".to_string()];

        // Raw concat with tiny 3-byte staging buffer.
        let raw = reader
            .stream_concat_raw(
                &names,
                &mut [0u8; 3],
                |entry| {
                    assert_eq!(entry.dtype, "F32");
                    assert_eq!(entry.shape, vec![3, 2]);
                    Ok(vec![0u8; entry.end - entry.start])
                },
                |dst, offset, chunk| {
                    dst[offset..offset + chunk.len()].copy_from_slice(chunk);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(raw, payload);

        // Bounded chunked F32 -> BF16 conversion with odd 7-byte staging buffer.
        let bf16 = reader
            .stream_concat_f32_as_bf16_raw(
                &names,
                &mut [0u8; 7],
                |entry| {
                    assert_eq!(entry.dtype, "BF16");
                    assert_eq!(entry.shape, vec![3, 2]);
                    assert_eq!(entry.end - entry.start, 12);
                    Ok(vec![0u8; entry.end - entry.start])
                },
                |dst, offset, chunk| {
                    dst[offset..offset + chunk.len()].copy_from_slice(chunk);
                    Ok(())
                },
            )
            .unwrap();
        let expected: Vec<u8> = w1
            .iter()
            .chain(w3.iter())
            .flat_map(|v| crate::dtype::f32_to_bf16(*v).to_le_bytes())
            .collect();
        assert_eq!(bf16, expected);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn engram_table_layout_scalar_scale_broadcasts_and_pads() {
        // Qwen4 PLE shards share one BF16 `weight_scale` scalar: every row
        // streams the same value, and alignment padding repeats it.
        let dir = tmp_dir("engram-scalar");
        let rows = 3usize;
        let width = 4usize;
        let weight_hf_name =
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let scale_hf_name = ple_scale_name(weight_hf_name);
        let scale_val = 0.5f32;
        let scale_bits = crate::dtype::f32_to_bf16(scale_val).to_le_bytes();
        let mut data = Vec::new();
        for r in 0..rows {
            data.extend(std::iter::repeat_n(r as u8 + 1, width));
        }
        let weight_off = 0usize;
        let scale_off = data.len();
        data.extend_from_slice(&scale_bits);
        let mut scalar_entries = Map::new();
        scalar_entries.insert(
            weight_hf_name.to_string(),
            json!({
                "dtype": "F8_E4M3",
                "shape": [rows, width],
                "data_offsets": [weight_off, scale_off]
            }),
        );
        scalar_entries.insert(
            scale_hf_name.clone(),
            json!({
                "dtype": "BF16",
                "shape": [1],
                "data_offsets": [scale_off, data.len()]
            }),
        );
        write_shard(&dir, "s0", Value::Object(scalar_entries), &data);
        let index = HashMap::from([
            (weight_hf_name.to_string(), "s0".into()),
            (scale_hf_name.clone(), "s0".into()),
        ]);
        let mut reader = TensorReader::new(&dir, &index);
        let layout =
            EngramTableLayout::with_partition(&mut reader, "ple", weight_hf_name, 0, 4).unwrap();
        assert_eq!(layout.sf_width, 1);
        assert_eq!(layout.scale_dtype, "BF16");
        assert_eq!(layout.scale_bytes(), 8);
        let mut w_out = vec![0xffu8; layout.weight_bytes()];
        let mut s_out = vec![0u8; layout.scale_bytes()];
        layout
            .stream(&mut reader, &mut [0u8; 10], |is_scale, offset, chunk| {
                let dst = if is_scale { &mut s_out } else { &mut w_out };
                dst[offset..offset + chunk.len()].copy_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(&w_out[..3 * width], &[1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]);
        assert!(w_out[3 * width..].iter().all(|&b| b == 0));
        for chunk in s_out.chunks_exact(2) {
            assert_eq!(chunk, scale_bits, "scalar weight_scale must broadcast");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn engram_table_layout_streams_rank_partition_and_padding() {
        let dir = tmp_dir("engram-stream");
        let rows = 300usize;
        let width = 64usize;
        let sf_width = 2usize;
        let weight_hf_name =
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let scale_hf_name = ple_scale_name(weight_hf_name);
        let mut data = Vec::with_capacity(rows * (width + sf_width));
        let weight_off = 0usize;
        for r in 0..rows {
            let val = ((r * 7 + 3) % 251) as u8;
            data.extend(std::iter::repeat_n(val, width));
        }
        let scale_off = data.len();
        for r in 0..rows {
            data.push(120 + (r % 10) as u8);
            data.push(125 + (r % 5) as u8);
        }
        let mut row_entries = Map::new();
        row_entries.insert(
            weight_hf_name.to_string(),
            json!({
                "dtype": "F8_E4M3",
                "shape": [rows, width],
                "data_offsets": [weight_off, scale_off]
            }),
        );
        row_entries.insert(
            scale_hf_name.clone(),
            json!({
                "dtype": "F8_E8M0",
                "shape": [rows, sf_width],
                "data_offsets": [scale_off, data.len()]
            }),
        );
        write_shard(&dir, "s0", Value::Object(row_entries), &data);
        let index = HashMap::from([
            (weight_hf_name.to_string(), "s0".into()),
            (scale_hf_name.clone(), "s0".into()),
        ]);
        let mut reader = TensorReader::new(&dir, &index);
        // ep_size=2 -> alignment = lcm(256, 2) = 256 -> padded_rows = 512 -> 256 per rank.
        // Rank 1 owns rows [256..300) (44 valid rows) + [44..256) zero/unit padding.
        let layout = EngramTableLayout::for_rank(
            &mut reader,
            "module.module.2.ple.ple_embedding.ngram_embedding.shard_0.weight",
            weight_hf_name,
            2,
            1,
        )
        .unwrap();
        assert_eq!(layout.row_start, 256);
        assert_eq!(layout.num_per_part, 256);
        assert_eq!(layout.valid_rows, 44);
        let mut w_out = vec![0xffu8; layout.weight_bytes()];
        let mut s_out = vec![0u8; layout.scale_bytes()];
        layout
            .stream(&mut reader, &mut [0u8; 19], |is_scale, offset, chunk| {
                let dst = if is_scale { &mut s_out } else { &mut w_out };
                dst[offset..offset + chunk.len()].copy_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            &w_out[..44 * width],
            &data[256 * width..300 * width],
            "rank 1 valid rows must match shard slice"
        );
        assert!(
            w_out[44 * width..].iter().all(|&b| b == 0),
            "alignment padding rows must be zeroed"
        );
        assert_eq!(
            &s_out[..44 * sf_width],
            &data[scale_off + 256 * sf_width..scale_off + 300 * sf_width],
            "rank 1 valid scales must match shard slice"
        );
        assert!(
            s_out[44 * sf_width..].iter().all(|&b| b == 127),
            "alignment padding scales must be unit UE8M0 (127)"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a physical CUDA device"]
    fn engram_table_round_trips_on_cuda() {
        let dir = tmp_dir("engram-cuda");
        let rows = 300usize;
        let width = 64usize;
        let sf_width = 2usize;
        let weight_hf_name =
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let scale_hf_name = ple_scale_name(weight_hf_name);
        let mut data = Vec::with_capacity(rows * (width + sf_width));
        for r in 0..rows {
            data.extend(std::iter::repeat_n(((r * 3 + 1) % 200) as u8, width));
        }
        let scale_off = data.len();
        for r in 0..rows {
            data.push(126 + (r % 3) as u8);
            data.push(127);
        }
        let mut cuda_entries = Map::new();
        cuda_entries.insert(
            weight_hf_name.to_string(),
            json!({
                "dtype": "F8_E4M3",
                "shape": [rows, width],
                "data_offsets": [0, scale_off]
            }),
        );
        cuda_entries.insert(
            scale_hf_name.clone(),
            json!({
                "dtype": "F8_E8M0",
                "shape": [rows, sf_width],
                "data_offsets": [scale_off, data.len()]
            }),
        );
        write_shard(&dir, "s0", Value::Object(cuda_entries), &data);
        let index = HashMap::from([
            (weight_hf_name.to_string(), "s0".into()),
            (scale_hf_name.clone(), "s0".into()),
        ]);
        let mut reader = TensorReader::new(&dir, &index);
        let layout = EngramTableLayout::for_rank(
            &mut reader,
            "module.module.2.ple.ple_embedding.ngram_embedding.shard_0.weight",
            weight_hf_name,
            2,
            1,
        )
        .unwrap();
        let (w_dev, s_dev) =
            load_engram_table_to_cuda(&mut reader, &layout, &mut [0u8; 31]).unwrap();
        let w_host = w_dev.to_host_bytes().unwrap();
        let s_host = s_dev.to_host_bytes().unwrap();
        assert_eq!(&w_host[..44 * width], &data[256 * width..300 * width]);
        assert!(w_host[44 * width..].iter().all(|&b| b == 0));
        assert_eq!(
            &s_host[..44 * sf_width],
            &data[scale_off + 256 * sf_width..scale_off + 300 * sf_width]
        );
        assert!(s_host[44 * sf_width..].iter().all(|&b| b == 127));
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod phase_one_tests {
    use super::*;
    use serde_json::{json, Map, Value};

    fn tmp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dragha_engine_phase1_weights_{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_shard(dir: &Path, name: &str, entries: Value, data: &[u8]) {
        let header = serde_json::to_vec(&entries).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(data);
        std::fs::write(dir.join(name), bytes).unwrap();
    }

    fn gpt_cfg() -> AttrDict {
        AttrDict::from_value(json!({
            "num_hidden_layers": 2,
            "moe": {"num_experts": 2},
            "split_ngram_parts": 128,
            "ple_layer_ids": [2],
            "dflash_cfg": {"moe": {"n_routed_experts": 2}}
        }))
    }

    fn tensor(
        entries: &mut Map<String, Value>,
        index: &mut HashMap<String, String>,
        data: &mut Vec<u8>,
        name: &str,
        dtype: &str,
        shape: &[usize],
        bytes: &[u8],
    ) {
        let start = data.len();
        data.extend_from_slice(bytes);
        entries.insert(
            name.to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
        index.insert(name.to_string(), "s0".to_string());
    }

    fn float_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn bf16_projection_coverage_load_and_f32_rows_keep_order() {
        let dir = tmp_dir("new-fused-dense");
        let mut entries = Map::new();
        let mut index = HashMap::new();
        let mut data = Vec::new();
        let groups = [
            (
                "model.language_model.layers.0.linear_attn.",
                vec![
                    "in_proj_qkv.weight",
                    "in_proj_z.weight",
                    "in_proj_a.weight",
                    "in_proj_b.weight",
                ],
            ),
            (
                "model.language_model.layers.1.self_attn.",
                vec![
                    "q_proj.weight",
                    "k_proj.weight",
                    "v_proj.weight",
                    "indexer.index_qk_proj.weight",
                ],
            ),
            (
                "model.language_model.layers.0.mlp.shared_expert.",
                vec!["gate_proj.weight", "up_proj.weight"],
            ),
        ];
        let mut next = 1.0f32;
        for (prefix, suffixes) in &groups {
            for suffix in suffixes {
                let name = format!("{prefix}{suffix}");
                let words: Vec<u8> = [next, -next]
                    .iter()
                    .flat_map(|v| f32_to_bf16(*v).to_le_bytes())
                    .collect();
                tensor(
                    &mut entries,
                    &mut index,
                    &mut data,
                    &name,
                    "BF16",
                    &[1, 2],
                    &words,
                );
                next += 1.0;
            }
        }
        write_shard(&dir, "s0", Value::Object(entries), &data);
        let coverage = build_coverage(&index, &gpt_cfg()).unwrap();
        let gdn = "module.module.1.linear_attn.in_proj_qkvzab.weight";
        let qsa = "module.module.2.self_attn.qkv_idx_proj.weight";
        let shared = "module.module.1.mlp.shared_expert.gate_up_proj.weight";
        assert!(coverage.tensors.get(gdn).unwrap()[0].ends_with("in_proj_qkv.weight"));
        assert!(!coverage
            .tensors
            .contains_key("module.module.1.linear_attn.in_proj_z.weight"));
        assert!(fused_projection_sources(
            "model.language_model.layers.1.self_attn.q_proj.weight",
            2
        )
        .is_some());
        let mut map = HashMap::new();
        for (name, rows) in [(gdn, 4), (qsa, 4), (shared, 2)] {
            map.insert(
                name.to_string(),
                ParamMeta::new(name, vec![rows, 2], "BF16"),
            );
        }
        validate_hf_shapes(&map, &coverage, &dir).unwrap();
        let (loaded, _) = load_covered_params(&map, &coverage, &HashMap::new(), &dir).unwrap();
        let gdn_f32 = TensorBf16::from_bf16([4, 2], &loaded[gdn].data)
            .unwrap()
            .to_fp32()
            .unwrap();
        assert_eq!(gdn_f32.data, [1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0]);
        let input = TensorFp32::from_f32_rows([1, 2], vec![1.25, -2.5]).unwrap();
        assert_eq!(input.rows().collect::<Vec<_>>(), vec![&[1.25, -2.5][..]]);
        assert_eq!(input.to_bf16().to_fp32().unwrap(), input);
        assert!(TensorFp32::from_f32_rows([1, 2], vec![0.0]).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn explicit_fp8_projection_dequantization_and_dense_type_refusal() {
        let dir = tmp_dir("new-fused-fp8");
        let mut entries = Map::new();
        let mut index = HashMap::new();
        let mut data = Vec::new();
        let prefix = "model.language_model.layers.0.linear_attn.";
        let name = format!("{prefix}in_proj_qkv.weight");
        let weight_bytes = vec![0x38; 4];
        tensor(
            &mut entries,
            &mut index,
            &mut data,
            &name,
            "F8_E4M3",
            &[2, 2],
            &weight_bytes,
        );
        tensor(
            &mut entries,
            &mut index,
            &mut data,
            &ple_scale_name(&name),
            "F32",
            &[1],
            &float_bytes(&[0.25]),
        );
        write_shard(&dir, "s0", Value::Object(entries), &data);
        let mut reader = TensorReader::new(&dir, &index);
        let weight = reader.read(&name).unwrap();
        let scale = reader.read(&ple_scale_name(&name)).unwrap();
        let matrix = checkpoint_matrix_from_raw(&name, &weight, Some(&scale), [128, 128]).unwrap();
        assert_eq!(matrix.dequantize().unwrap().data, vec![0.25; 4]);
        assert!(decode_fused_bf16_inputs(&[(&name, &weight, Some(&scale))]).is_err());
        assert!(decode_dense_matrix_as_bf16(&name, &weight).is_err());
        let raw_f32 = RawTensor {
            dtype: "F32".into(),
            shape: vec![1, 2],
            data: float_bytes(&[1.25, -2.5]),
        };
        let dense = decode_fused_bf16_inputs(&[("calibration", &raw_f32, None)]).unwrap();
        assert_eq!(dense.to_fp32().unwrap().data, [1.25, -2.5]);
        // Per-tensor scales remain valid for larger matrices; a BF16 tensor
        // must not be silently accepted as an F32 block scale.
        let mut block = scale.clone();
        block.shape = vec![2, 1];
        block.dtype = "BF16".into();
        block.data = vec![0, 0, 0, 0, 0, 128, 0, 0];
        let malformed = RawTensor {
            dtype: "F8_E4M3".into(),
            shape: vec![256, 128],
            data: vec![0x38; 256 * 128],
        };
        assert!(checkpoint_matrix_from_raw(&name, &malformed, Some(&block), [128, 128]).is_err());
        assert!(assemble_packed_fp8_experts(&mut reader, &[vec![name]], [128, 128]).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn block_scaled_fp8_matrix_dequantizes_with_128_scale_grid() {
        // [128, 256] F8_E4M3 with 128x128 blocks: scale grid is [1, 2], not [128, 128].
        // Row-major: cols 0..128 code 1.0 left block, cols 128..256 code 2.0 right block.
        let row: Vec<u8> = {
            let mut r = vec![0x38u8; 128]; // 1.0
            r.extend(std::iter::repeat(0x40u8).take(128)); // 2.0
            r
        };
        let weights: Vec<u8> = row.iter().copied().cycle().take(128 * 256).collect();
        let weight = RawTensor { dtype: "F8_E4M3".into(), shape: vec![128, 256], data: weights };
        let scale = RawTensor {
            dtype: "F32".into(),
            shape: vec![1, 2],
            data: float_bytes(&[1.0, 4.0]),
        };
        let matrix = checkpoint_matrix_from_raw("expert.gate_proj", &weight, Some(&scale), [128, 128])
            .expect("128x128 block-scaled FP8 matrix must load");
        let dense = matrix.dequantize().expect("block-scaled dequantize");
        assert_eq!(dense.shape, [128, 256]);
        assert_eq!(dense.data[0], 1.0);
        assert_eq!(dense.data[128], 8.0);
        assert_eq!(dense.data[128 * 255], 8.0);
    }

    #[test]
    fn native_fp8_expert_assembly_checks_blocks_and_local_order() {
        let dir = tmp_dir("new-fp8-experts");
        let mut entries = Map::new();
        let mut index = HashMap::new();
        let mut data = Vec::new();
        let mut sources = Vec::new();
        for expert in 0..2 {
            let mut projections = Vec::new();
            for (part, byte) in [
                ("gate_proj", 0x38 + expert as u8),
                ("up_proj", 0x40 + expert as u8),
            ] {
                let name =
                    format!("model.language_model.layers.0.mlp.experts.{expert}.{part}.weight");
                tensor(
                    &mut entries,
                    &mut index,
                    &mut data,
                    &name,
                    "F8_E4M3",
                    &[128, 128],
                    &vec![byte; 128 * 128],
                );
                tensor(
                    &mut entries,
                    &mut index,
                    &mut data,
                    &scale_name(&name),
                    "F32",
                    &[1, 1],
                    &float_bytes(&[0.5 + expert as f32]),
                );
                projections.push(name);
            }
            sources.push(projections);
            let down =
                format!("model.language_model.layers.0.mlp.experts.{expert}.down_proj.weight");
            tensor(
                &mut entries,
                &mut index,
                &mut data,
                &down,
                "F8_E4M3",
                &[128, 128],
                &vec![0x48 + expert as u8; 128 * 128],
            );
            tensor(
                &mut entries,
                &mut index,
                &mut data,
                &scale_name(&down),
                "F32",
                &[1, 1],
                &float_bytes(&[1.0]),
            );
        }
        write_shard(&dir, "s0", Value::Object(entries), &data);
        let mut reader = TensorReader::new(&dir, &index);
        let packed = assemble_packed_fp8_experts(&mut reader, &sources, [128, 128]).unwrap();
        assert_eq!(packed.shape, [2, 256, 128]);
        assert_eq!(packed.scale_shape, [2, 2, 1]);
        assert_eq!(packed.scales, [0.5, 0.5, 1.5, 1.5]);
        assert!((packed.dequantize().unwrap().data[0] - 0.5).abs() < 1e-6);
        let coverage = build_coverage(&index, &gpt_cfg()).unwrap();
        let target = "module.module.1.experts.linear1.weight";
        let mut meta = ParamMeta::new(target, vec![2, 256, 128], "F8_E4M3");
        meta.sf = Some(ScaleMeta {
            shape: vec![2, 2, 1],
            dtype: "F32".into(),
            device_cpu: true,
        });
        let map = HashMap::from([(target.to_string(), meta)]);
        let ids = HashMap::from([(target.to_string(), vec![1, 0])]);
        let (loaded, _) = load_expert_params(&map, &coverage, &ids, &dir).unwrap();
        let reordered = assemble_packed_fp8_experts(
            &mut reader,
            &[sources[1].clone(), sources[0].clone()],
            [128, 128],
        )
        .unwrap();
        assert_eq!(loaded[target].data, reordered.weights);
        assert_eq!(loaded[target].data[0], packed.weights[256 * 128]);
        assert_eq!(
            loaded[target].sf.as_deref(),
            Some(&[1.5, 1.5, 0.5, 0.5][..])
        );
        let layout = PackedExpertLayout::new(&map[target], &coverage, &ids[target]).unwrap();
        let mut streamed_weights = vec![0; reordered.weights.len()];
        let mut streamed_scales = vec![0; reordered.scales.len() * 4];
        layout
            .stream(&mut reader, &mut [0u8; 17], |is_scale, offset, chunk| {
                let destination = if is_scale {
                    &mut streamed_scales
                } else {
                    &mut streamed_weights
                };
                destination[offset..offset + chunk.len()].copy_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(streamed_weights, reordered.weights);
        assert_eq!(streamed_scales, reordered.raw_scale_bytes());
        assert!(!loaded[target].mxfp4);
        let wrong = RawTensor {
            dtype: "F32".into(),
            shape: vec![1, 2],
            data: float_bytes(&[1.0, 2.0]),
        };
        let weight = RawTensor {
            dtype: "F8_E4M3".into(),
            shape: vec![128, 128],
            data: vec![0x38; 128 * 128],
        };
        assert!(
            checkpoint_matrix_from_raw("bad-block", &weight, Some(&wrong), [128, 128]).is_err()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ple_plan_and_chunked_host_assembly_preserve_global_offsets() {
        let _env_guard = crate::environ::environment_test_lock();
        let dir = tmp_dir("new-ple");
        let mut entries = Map::new();
        let mut index = HashMap::new();
        let mut data = Vec::new();
        // Deliberately build shard_1 first. Assembly must still emit 0 then 1.
        for (shard, byte, scale) in [(1, 0x40, 0.5f32), (0, 0x38, 2.0)] {
            let name = format!(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
            );
            tensor(
                &mut entries,
                &mut index,
                &mut data,
                &name,
                "F8_E4M3",
                &[2, 4],
                &vec![byte; 8],
            );
            tensor(
                &mut entries,
                &mut index,
                &mut data,
                &ple_scale_name(&name),
                "BF16",
                &[1],
                &f32_to_bf16(scale).to_le_bytes(),
            );
        }
        write_shard(&dir, "s0", Value::Object(entries), &data);
        let available = index.keys().cloned().collect();
        let plan = plan_ple_shards(&available, 2, 1, 2).unwrap();
        assert!(plan.sources[0].contains("shard_0"));
        assert!(plan.sources[1].contains("shard_1"));
        let cfg = AttrDict::from_value(json!({
            "num_hidden_layers": 2,
            "moe": {"num_experts": 2},
            "split_ngram_parts": 2,
            "ple_layer_ids": [2]
        }));
        let coverage = build_coverage(&index, &cfg).unwrap();
        assert!(coverage.ple_tables.contains_key(&plan.model_name));
        assert!(coverage.engram_tables.is_empty());
        let mut reader = TensorReader::new(&dir, &index);
        let mut offsets = Vec::new();
        let table = assemble_ple_host_table_with(
            &mut reader,
            &plan.sources,
            &mut [0u8; 3],
            |offset, chunk| {
                offsets.push((offset, chunk.len()));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(table.weights, [vec![0x38; 8], vec![0x40; 8]].concat());
        assert_eq!(table.shard_scales, [2.0, 0.5]);
        assert_eq!(table.shape, [4, 4]);
        assert_eq!(offsets, [(0, 3), (3, 3), (6, 2), (8, 3), (11, 3), (14, 2)]);
        assert_eq!(table.dequantize().unwrap().data[..4], [2.0; 4]);
        assert!(plan_ple_shards(&available, 2, 1, 3).is_err());
        let mut reordered = plan.sources.clone();
        reordered.reverse();
        assert!(assemble_ple_host_table(&mut reader, &reordered, &mut [0u8; 3]).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    struct EnvVarReset {
        key: &'static str,
        prev: Option<String>,
    }

    impl EnvVarReset {
        fn set(key: &'static str, value: Option<&str>) -> Self {
            let prev = std::env::var(key).ok();
            match value {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
            Self { key, prev }
        }
    }

    impl Drop for EnvVarReset {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
            crate::environ::Envs::refresh_cache();
        }
    }

    fn build_synthetic_ple_dir(
        tag: &str,
        num_shards: usize,
        rows_per_shard: usize,
        width: usize,
    ) -> (PathBuf, HashMap<String, String>) {
        let dir = tmp_dir(tag);
        let mut entries = Map::new();
        let mut index = HashMap::new();
        let mut data = Vec::new();
        // Write shards in reverse order to verify index-order assembly.
        for shard in (0..num_shards).rev() {
            let name = format!(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
            );
            let mut shard_bytes = vec![0u8; rows_per_shard * width];
            for row in 0..rows_per_shard {
                for col in 0..width {
                    shard_bytes[row * width + col] =
                        (((shard * 7) ^ (row * 13) ^ col) & 0xFF) as u8;
                }
            }
            tensor(
                &mut entries,
                &mut index,
                &mut data,
                &name,
                "F8_E4M3",
                &[rows_per_shard, width],
                &shard_bytes,
            );
            let scale = 0.5 + ((shard % 8) as f32) * 0.25;
            tensor(
                &mut entries,
                &mut index,
                &mut data,
                &ple_scale_name(&name),
                "BF16",
                &[1],
                &f32_to_bf16(scale).to_le_bytes(),
            );
        }
        write_shard(&dir, "s0", Value::Object(entries), &data);
        (dir, index)
    }

    #[test]
    fn ple_128_shard_assembly_addressing_and_gather_2kb_per_tok() {
        let _env_guard = crate::environ::environment_test_lock();
        let _ple_env = EnvVarReset::set(PLE_ENV_ON_GPU, Some("0"));

        let num_shards = 128usize;
        let rows_per_shard = 4usize;
        let width = PLE_DEFAULT_HEAD_BYTES; // 128 B per head
        let (dir, index) = build_synthetic_ple_dir("ple-128", num_shards, rows_per_shard, width);
        let available: HashSet<String> = index.keys().cloned().collect();
        let plan = plan_ple_shards(&available, 2, 1, num_shards).unwrap();
        assert_eq!(plan.sources.len(), 128);

        let mut reader = TensorReader::new(&dir, &index);
        let mut scratch = vec![0u8; 307];
        let table = assemble_ple_host_table(&mut reader, &plan.sources, &mut scratch).unwrap();

        assert_eq!(table.num_shards(), 128);
        assert_eq!(table.rows_per_shard(), rows_per_shard);
        assert_eq!(table.row_bytes(), 128);
        assert_eq!(table.shape, [num_shards * rows_per_shard, width]);
        assert_eq!(table.weights.len(), num_shards * rows_per_shard * width);
        assert!(!table.use_gpu);
        if !table.is_pinned() {
            assert_eq!((table.weights.as_ptr() as usize) % PLE_HOST_ALIGNMENT, 0);
        }

        // Verify shard/row addressing: shard = idx / rows_per_shard, row = idx % rows_per_shard.
        for idx in [0i64, 3, 4, 5, 17, 255, 507, 511] {
            let (shard, row) = table.resolve_row_address(idx).unwrap();
            assert_eq!(shard, (idx as usize) / rows_per_shard);
            assert_eq!(row, (idx as usize) % rows_per_shard);
            let expected_scale = bf16_to_f32(f32_to_bf16(0.5 + ((shard % 8) as f32) * 0.25));
            assert_eq!(table.scale_for_row(idx as usize), Some(expected_scale));
        }
        assert!(table.resolve_row_address(-1).is_err());
        assert!(table
            .resolve_row_address((num_shards * rows_per_shard) as i64)
            .is_err());

        // Gather 16 heads for 1 token = 2048 B (2 KB/tok).
        let indices: Vec<i64> = (0..PLE_DEFAULT_HEADS_PER_TOKEN)
            .map(|h| ((h * 8) * rows_per_shard + (h % rows_per_shard)) as i64)
            .collect();
        let mut out = vec![0u8; PLE_DEFAULT_BYTES_PER_TOKEN];
        let written = table.gather_rows_fp8(&indices, &mut out).unwrap();
        assert_eq!(written, 2048);
        for (h, &idx) in indices.iter().enumerate() {
            let shard = (idx as usize) / rows_per_shard;
            let row = (idx as usize) % rows_per_shard;
            let slice = &out[h * width..(h + 1) * width];
            for (col, &byte) in slice.iter().enumerate() {
                assert_eq!(byte, (((shard * 7) ^ (row * 13) ^ col) & 0xFF) as u8);
            }
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ple_gather_rows_fp8_bounds_and_values() {
        let rows_per_shard = 3usize;
        let num_shards = 4usize;
        let width = PLE_DEFAULT_HEAD_BYTES;
        let total_rows = num_shards * rows_per_shard;
        let mut raw = vec![0u8; total_rows * width];
        for idx in 0..total_rows {
            let shard = idx / rows_per_shard;
            let row = idx % rows_per_shard;
            for col in 0..width {
                raw[idx * width + col] = ((shard * 31 + row * 11 + col) & 0xFF) as u8;
            }
        }
        let table = PleHostTable::from_host_parts(
            [total_rows, width],
            PleHostBuffer::from_slice(&raw),
            vec![1.0, 2.0, 0.5, 4.0],
            rows_per_shard,
            false,
        )
        .unwrap();

        // Empty indices write 0 bytes cleanly.
        let mut empty_out = [];
        assert_eq!(table.gather_rows_fp8(&[], &mut empty_out).unwrap(), 0);

        // Oversized output buffer writes exact bytes and leaves trailing bytes intact.
        let indices = [0i64, 5, 11];
        let mut out = vec![0xAA; indices.len() * width + 17];
        let written = table.gather_rows_fp8(&indices, &mut out).unwrap();
        assert_eq!(written, indices.len() * width);
        assert!(out[written..].iter().all(|&b| b == 0xAA));
        for (pos, &idx) in indices.iter().enumerate() {
            let shard = (idx as usize) / rows_per_shard;
            let row = (idx as usize) % rows_per_shard;
            for col in 0..width {
                assert_eq!(
                    out[pos * width + col],
                    ((shard * 31 + row * 11 + col) & 0xFF) as u8
                );
            }
        }

        // Undersized output buffer fails cleanly.
        let mut too_small = vec![0u8; indices.len() * width - 1];
        let err = table.gather_rows_fp8(&indices, &mut too_small).unwrap_err();
        assert!(err.0.contains("too small"));

        // Negative or out-of-bounds indices fail cleanly.
        assert!(table.gather_rows_fp8(&[0, -1], &mut out).is_err());
        assert!(table
            .gather_rows_fp8(&[total_rows as i64], &mut out)
            .is_err());
    }

    #[test]
    fn ple_disk_gather_matches_host_without_full_table_allocation() {
        let _env_guard = crate::environ::environment_test_lock();
        let _gpu_env = EnvVarReset::set(PLE_ENV_ON_GPU, Some("0"));
        let _tier_env = EnvVarReset::set("DRAGHAENGINE_PLE_STORAGE_TIER", Some("disk"));
        crate::environ::Envs::refresh_cache();
        let (dir, index) = build_synthetic_ple_dir("ple-disk-offload", 4, 32, 128);
        let available: HashSet<String> = index.keys().cloned().collect();
        let plan = plan_ple_shards(&available, 2, 1, 4).unwrap();
        let mut reader = TensorReader::new(&dir, &index);
        let disk = assemble_ple_host_table(&mut reader, &plan.sources, &mut [0; 128]).unwrap();
        assert!(disk.is_disk_backed());
        assert_eq!(disk.resident_host_bytes(), 0);
        assert!(!disk.is_pinned());
        drop(_tier_env);
        crate::environ::Envs::refresh_cache();
        let host = assemble_ple_host_table(&mut reader, &plan.sources, &mut [0; 37]).unwrap();
        assert!(!host.is_disk_backed());
        assert_eq!(host.resident_host_bytes(), 4 * 32 * 128);
        assert_eq!(host.shard_scales, disk.shard_scales);
        let indices = [0, 3, 31, 32, 47, 91, 32, 32, 127];
        let mut disk_rows = vec![0; indices.len() * 128];
        let mut host_rows = vec![0; indices.len() * 128];
        assert_eq!(
            disk.gather_rows_fp8(&indices, &mut disk_rows).unwrap(),
            disk_rows.len()
        );
        assert_eq!(
            host.gather_rows_fp8(&indices, &mut host_rows).unwrap(),
            host_rows.len()
        );
        assert_eq!(disk_rows, host_rows);
        let mut invalid = [0; 128];
        assert!(disk.gather_rows_fp8(&[128], &mut invalid).is_err());
        assert!(disk.gather_rows_fp8(&[-1], &mut invalid).is_err());
        assert!(disk.dequantize().is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ple_on_gpu_env_toggle_and_stage_h2d_async_behavior() {
        let _env_guard = crate::environ::environment_test_lock();

        // Unset -> default false.
        let unset_guard = EnvVarReset::set(PLE_ENV_ON_GPU, None);
        assert!(!ple_on_gpu_enabled().unwrap());
        drop(unset_guard);

        // Explicit "0" / "false" -> false.
        {
            let _g = EnvVarReset::set(PLE_ENV_ON_GPU, Some("0"));
            assert!(!ple_on_gpu_enabled().unwrap());
        }
        {
            let _g = EnvVarReset::set(PLE_ENV_ON_GPU, Some("false"));
            assert!(!ple_on_gpu_enabled().unwrap());
        }

        // Invalid value -> structured WeightError mentioning DRAGHAENGINE_PLE_ON_GPU.
        {
            let _g = EnvVarReset::set(PLE_ENV_ON_GPU, Some("maybe"));
            let err = ple_on_gpu_enabled().unwrap_err();
            assert!(err.0.contains(PLE_ENV_ON_GPU));
        }

        // Enabled ("1") -> use_gpu = true on assembled PleHostTable.
        let (dir, index) = build_synthetic_ple_dir("ple-gpu-toggle", 2, 2, 128);
        let available: HashSet<String> = index.keys().cloned().collect();
        let plan = plan_ple_shards(&available, 2, 1, 2).unwrap();
        let mut reader = TensorReader::new(&dir, &index);
        let mut scratch = vec![0u8; 256];

        {
            let _g = EnvVarReset::set(PLE_ENV_ON_GPU, Some("1"));
            assert!(ple_on_gpu_enabled().unwrap());
            let mut table =
                assemble_ple_host_table(&mut reader, &plan.sources, &mut scratch).unwrap();
            assert!(table.use_gpu);
            assert_eq!(table.weights.len(), 4 * 128);

            // On CPU / without CUDA hardware, stage_h2d_async returns a clean error;
            // on CUDA hardware, it succeeds and populates device_ptr.
            #[cfg(feature = "cuda")]
            let cuda_hw = crate::device::cuda::CudaDevice::is_hardware_available();
            #[cfg(not(feature = "cuda"))]
            let cuda_hw = false;

            if cuda_hw {
                assert!(table.is_gpu_resident());
                assert!(table.device_ptr().is_some());
                assert!(table.stage_h2d_async(std::ptr::null_mut()).unwrap());
            } else {
                assert!(!table.is_gpu_resident());
                assert!(table.device_ptr().is_none());
                assert!(table.stage_h2d_async(std::ptr::null_mut()).is_err());
            }

            // Toggling use_gpu off clears device state and makes stage_h2d_async a no-op.
            table.set_use_gpu(false);
            assert!(!table.use_gpu);
            assert!(!table.is_gpu_resident());
            assert!(table.device_ptr().is_none());
            assert!(!table.stage_h2d_async(std::ptr::null_mut()).unwrap());
        }

        // Host buffer alignment & fallback checks.
        let aligned = PleHostBuffer::new_zeroed(256);
        assert_eq!(aligned.len(), 256);
        assert!(aligned.iter().all(|&b| b == 0));
        if !aligned.is_pinned() {
            assert_eq!((aligned.as_ptr() as usize) % PLE_HOST_ALIGNMENT, 0);
        }
        let cloned = aligned.clone();
        assert_eq!(cloned, aligned);
        assert_eq!(cloned.into_vec().len(), 256);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ple_disk_parallel_gather_and_auto_tier_parse() {
        let _env_guard = crate::environ::environment_test_lock();
        let _gpu_env = EnvVarReset::set(PLE_ENV_ON_GPU, Some("0"));
        let _tier_env = EnvVarReset::set("DRAGHAENGINE_PLE_STORAGE_TIER", Some("auto"));
        crate::environ::Envs::refresh_cache();
        assert_eq!(PleStorageTier::from_env().unwrap(), PleStorageTier::Auto);

        let (dir, index) = build_synthetic_ple_dir("ple-disk-parallel", 4, 96, 128);
        let available: HashSet<String> = index.keys().cloned().collect();
        let plan = plan_ple_shards(&available, 2, 1, 4).unwrap();
        let mut reader = TensorReader::new(&dir, &index);
        // Auto resolves to HostRam when table + proportional headroom (capped at
        // 10 GiB) fits in available RAM; small tables need far less than 10 GiB.
        let auto_table =
            assemble_ple_host_table(&mut reader, &plan.sources, &mut [0; 128]).unwrap();
        assert!(!auto_table.is_disk_backed());

        let _disk_env = EnvVarReset::set("DRAGHAENGINE_PLE_STORAGE_TIER", Some("disk"));
        crate::environ::Envs::refresh_cache();
        let disk = assemble_ple_host_table(&mut reader, &plan.sources, &mut [0; 128]).unwrap();
        assert!(disk.is_disk_backed());

        // >= 256 unique indices plus duplicates exercises the parallel Unix pread path.
        let mut indices: Vec<i64> = (0..(4 * 96) as i64).rev().collect();
        indices.extend([0, 7, 95, 96, 200, 383, 7, 200]);
        let mut disk_rows = vec![0u8; indices.len() * 128];
        let mut auto_rows = vec![0u8; indices.len() * 128];
        assert_eq!(
            disk.gather_rows_fp8(&indices, &mut disk_rows).unwrap(),
            disk_rows.len()
        );
        assert_eq!(
            auto_table.gather_rows_fp8(&indices, &mut auto_rows).unwrap(),
            auto_rows.len()
        );
        assert_eq!(disk_rows, auto_rows);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dense_fp8_pack_marker_parsing() {
        let mut dirs: Vec<PathBuf> = Vec::new();
        let mut write_config = |name: &str, text: &str| {
            let dir = tmp_dir(&format!("dense-fp8-marker-{name}"));
            std::fs::write(dir.join("config.json"), text).unwrap();
            dirs.push(dir.clone());
            dir
        };
        // Absent marker -> false; the exact supported marker -> true.
        let dir = write_config("absent", "{\"model_type\":\"qwen4_moe\"}");
        assert!(!read_dense_fp8_pack_marker(&dir).unwrap());
        let dir = write_config(
            "valid",
            "{\"dragha_engine_dense_fp8_pack\":{\"version\":1,\"format\":\"fp8_e4m3_block128\",\"scale_layout\":\"nblock_kblock\"}}",
        );
        assert!(read_dense_fp8_pack_marker(&dir).unwrap());
        for (name, text) in [
            ("version2", "{\"dragha_engine_dense_fp8_pack\":{\"version\":2,\"format\":\"fp8_e4m3_block128\",\"scale_layout\":\"nblock_kblock\"}}"),
            ("version-float", "{\"dragha_engine_dense_fp8_pack\":{\"version\":1.0,\"format\":\"fp8_e4m3_block128\",\"scale_layout\":\"nblock_kblock\"}}"),
            ("version-string", "{\"dragha_engine_dense_fp8_pack\":{\"version\":\"1\",\"format\":\"fp8_e4m3_block128\",\"scale_layout\":\"nblock_kblock\"}}"),
            ("missing-format", "{\"dragha_engine_dense_fp8_pack\":{\"version\":1,\"scale_layout\":\"nblock_kblock\"}}"),
            ("bad-format", "{\"dragha_engine_dense_fp8_pack\":{\"version\":1,\"format\":\"fp8_e4m3\",\"scale_layout\":\"nblock_kblock\"}}"),
            ("bad-layout", "{\"dragha_engine_dense_fp8_pack\":{\"version\":1,\"format\":\"fp8_e4m3_block128\",\"scale_layout\":\"kblock_nblock\"}}"),
            ("extra-field", "{\"dragha_engine_dense_fp8_pack\":{\"version\":1,\"format\":\"fp8_e4m3_block128\",\"scale_layout\":\"nblock_kblock\",\"block\":128}}"),
            ("marker-bool", "{\"dragha_engine_dense_fp8_pack\":true}"),
            ("marker-null", "{\"dragha_engine_dense_fp8_pack\":null}"),
            ("root-array", "[]"),
            ("invalid-json", "{\"dragha_engine_dense_fp8_pack\":"),
        ] {
            let dir = write_config(name, text);
            assert!(read_dense_fp8_pack_marker(&dir).is_err(), "{name}");
        }
        let missing = tmp_dir("dense-fp8-marker-missing-config");
        assert!(read_dense_fp8_pack_marker(&missing).is_err());
        dirs.push(missing);
        for dir in dirs {
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn dense_fp8_sidecar_prepare_validates_dims_and_keeps_bf16() {
        let dir = tmp_dir("dense-fp8-read");
        let mut entries = Map::new();
        let mut index = HashMap::new();
        let mut data = Vec::new();
        // Retained BF16 original stays present (CPU path unaffected).
        tensor(
            &mut entries,
            &mut index,
            &mut data,
            "layers.0.linear_attn.out_proj.weight",
            "BF16",
            &[129, 128],
            &vec![0u8; 129 * 128 * 2],
        );
        let canonical = "layers.0.linear_attn.out_proj.weight";
        let fp8_bytes: Vec<u8> = (0..129 * 128).map(|i| (i % 251) as u8).collect();
        tensor(
            &mut entries,
            &mut index,
            &mut data,
            &dense_fp8_weight_name(canonical),
            "F8_E4M3",
            &[129, 128],
            &fp8_bytes,
        );
        tensor(
            &mut entries,
            &mut index,
            &mut data,
            &dense_fp8_scale_name(canonical),
            "F32",
            &[2, 1],
            &float_bytes(&[0.25, 2.0]),
        );
        write_shard(&dir, "s0", Value::Object(entries), &data);
        let mut reader = TensorReader::new(&dir, &index);
        let (weight_name, scale) =
            prepare_dense_fp8_block128(&mut reader, canonical, 129, 128).unwrap();
        assert_eq!(weight_name, dense_fp8_weight_name(canonical));
        // Weight payload is not read by prepare: only its entry metadata is
        // validated (callers stream the payload with bounded staging).
        let w_entry = reader.entry(&weight_name).unwrap();
        assert_eq!(w_entry.dtype, "F8_E4M3");
        assert_eq!(w_entry.shape, vec![129, 128]);
        assert_eq!(w_entry.end - w_entry.start, fp8_bytes.len());
        assert_eq!(scale.dtype, "F32");
        assert_eq!(scale.shape, vec![2, 1]);
        assert_eq!(scale.data, float_bytes(&[0.25, 2.0]));
        // Caller-declared dims are the contract: wrong/transposed/zero fail.
        assert!(prepare_dense_fp8_block128(&mut reader, canonical, 128, 129).is_err());
        assert!(prepare_dense_fp8_block128(&mut reader, canonical, 0, 128).is_err());
        assert!(prepare_dense_fp8_block128(&mut reader, canonical, 129, 0).is_err());
        // BF16 original is untouched by sidecar presence.
        let bf16 = reader.read("layers.0.linear_attn.out_proj.weight").unwrap();
        assert_eq!(bf16.dtype, "BF16");
        assert!(decode_dense_matrix_as_bf16(canonical, &bf16).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dense_fp8_sidecar_prepare_rejects_bad_dtype_shape_bytes_scales() {
        let canonical = "layers.0.linear_attn.out_proj.weight";
        // Each case plants a fresh shard holding the given (dtype, shape,
        // bytes) weight/scale sidecars at canonical [129, 128] and runs
        // the real prepare path against it.
        let prepare_err = |case: &str,
                           w: (&str, Vec<usize>, Vec<u8>),
                           s: (&str, Vec<usize>, Vec<u8>)|
         -> Result<(String, RawTensor), String> {
            let dir = tmp_dir(&format!("dense-fp8-bad-{case}"));
            let mut entries = Map::new();
            let mut index = HashMap::new();
            let mut data = Vec::new();
            tensor(
                &mut entries,
                &mut index,
                &mut data,
                &dense_fp8_weight_name(canonical),
                w.0,
                &w.1,
                &w.2,
            );
            tensor(
                &mut entries,
                &mut index,
                &mut data,
                &dense_fp8_scale_name(canonical),
                s.0,
                &s.1,
                &s.2,
            );
            write_shard(&dir, "s0", Value::Object(entries), &data);
            let mut reader = TensorReader::new(&dir, &index);
            let res = prepare_dense_fp8_block128(&mut reader, canonical, 129, 128);
            std::fs::remove_dir_all(&dir).ok();
            res
        };
        let good_w = || ("F8_E4M3", vec![129, 128], vec![0x38; 129 * 128]);
        let good_s = || ("F32", vec![2, 1], float_bytes(&[1.0, 0.5]));
        assert!(prepare_err("good", good_w(), good_s()).is_ok());
        // Bad weight dtype.
        assert!(prepare_err(
            "wdtype",
            ("BF16", vec![129, 128], vec![0u8; 129 * 128 * 2]),
            good_s()
        )
        .is_err());
        // Transposed weight shape (same element count).
        assert!(prepare_err(
            "wshape",
            ("F8_E4M3", vec![128, 129], vec![0x38; 129 * 128]),
            good_s()
        )
        .is_err());
        // Short weight payload vs declared shape.
        assert!(prepare_err(
            "wbytes",
            ("F8_E4M3", vec![129, 128], vec![0x38; 129 * 128 - 1]),
            good_s()
        )
        .is_err());
        // Bad scale dtype.
        assert!(prepare_err("sdtype", good_w(), ("BF16", vec![2, 1], vec![0u8; 4])).is_err());
        // Transposed scale shape.
        assert!(prepare_err(
            "sshape",
            good_w(),
            ("F32", vec![1, 2], float_bytes(&[1.0, 0.5]))
        )
        .is_err());
        // Short scale payload vs declared shape.
        assert!(prepare_err("sbytes", good_w(), ("F32", vec![2, 1], vec![0u8; 4])).is_err());
        for (i, bad) in [0.0f32, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .iter()
            .enumerate()
        {
            assert!(
                prepare_err(
                    &format!("sval{i}"),
                    good_w(),
                    ("F32", vec![2, 1], float_bytes(&[1.0, *bad]))
                )
                .is_err(),
                "scale {bad}"
            );
        }
        // Canonical-name validation unchanged.
        for bad in [
            "",
            ".weight",
            "lm_head",
            "model.lm_head.weight",
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "dragha_engine_dense_fp8.lm_head.weight",
        ] {
            assert!(validate_dense_fp8_canonical(bad).is_err(), "{bad:?}");
        }
        assert!(validate_dense_fp8_canonical("lm_head.weight").is_ok());
        assert!(validate_dense_fp8_canonical("mtp.layers.0.self_attn.o_proj.weight").is_ok());
    }
    #[test]
    fn dense_fp8_sidecar_requires_exact_keys_no_alias_or_bf16_fallback() {
        // Only a model.-prefixed sidecar alias exists: exact-key rule rejects
        // it even though the BF16 original (and the alias) are readable.
        let dir = tmp_dir("dense-fp8-exact");
        let mut entries = Map::new();
        let mut index = HashMap::new();
        let mut data = Vec::new();
        tensor(&mut entries, &mut index, &mut data, "lm_head.weight", "BF16", &[2, 2], &[0u8; 8]);
        tensor(
            &mut entries,
            &mut index,
            &mut data,
            "model.dragha_engine_dense_fp8.lm_head.weight",
            "F8_E4M3",
            &[2, 2],
            &[0x38; 4],
        );
        tensor(
            &mut entries,
            &mut index,
            &mut data,
            "model.dragha_engine_dense_fp8.lm_head.weight_scale_inv",
            "F32",
            &[1, 1],
            &float_bytes(&[1.0]),
        );
        write_shard(&dir, "s0", Value::Object(entries), &data);
        let mut reader = TensorReader::new(&dir, &index);
        let err = prepare_dense_fp8_block128(&mut reader, "lm_head.weight", 2, 2).unwrap_err();
        assert!(err.contains("dragha_engine_dense_fp8.lm_head.weight"), "{err}");
        std::fs::remove_dir_all(&dir).ok();

        // Exact weight present but scale missing: still an error, never a
        // silent BF16 fallback.
        let dir = tmp_dir("dense-fp8-noscale");
        let mut entries = Map::new();
        let mut index = HashMap::new();
        let mut data = Vec::new();
        tensor(&mut entries, &mut index, &mut data, "lm_head.weight", "BF16", &[2, 2], &[0u8; 8]);
        tensor(
            &mut entries,
            &mut index,
            &mut data,
            "dragha_engine_dense_fp8.lm_head.weight",
            "F8_E4M3",
            &[2, 2],
            &[0x38; 4],
        );
        write_shard(&dir, "s0", Value::Object(entries), &data);
        let mut reader = TensorReader::new(&dir, &index);
        let err = prepare_dense_fp8_block128(&mut reader, "lm_head.weight", 2, 2).unwrap_err();
        assert!(
            err.contains("dragha_engine_dense_fp8.lm_head.weight_scale_inv"),
            "{err}"
        );
        std::fs::remove_dir_all(&dir).ok();

        // Exact scale present but weight missing: error names the weight.
        let dir = tmp_dir("dense-fp8-noweight");
        let mut entries = Map::new();
        let mut index = HashMap::new();
        let mut data = Vec::new();
        tensor(&mut entries, &mut index, &mut data, "lm_head.weight", "BF16", &[2, 2], &[0u8; 8]);
        tensor(
            &mut entries,
            &mut index,
            &mut data,
            "dragha_engine_dense_fp8.lm_head.weight_scale_inv",
            "F32",
            &[1, 1],
            &float_bytes(&[1.0]),
        );
        write_shard(&dir, "s0", Value::Object(entries), &data);
        let mut reader = TensorReader::new(&dir, &index);
        let err = prepare_dense_fp8_block128(&mut reader, "lm_head.weight", 2, 2).unwrap_err();
        assert!(err.contains("dragha_engine_dense_fp8.lm_head.weight"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dense_fp8_sidecars_do_not_change_coverage_or_bf16_fallback() {
        let mut weight_map: HashMap<String, String> = HashMap::new();
        for name in [
            "lm_head.weight",
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "model.language_model.layers.1.self_attn.q_proj.weight",
            "model.language_model.layers.1.self_attn.k_proj.weight",
            "model.language_model.layers.1.self_attn.v_proj.weight",
            "model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight",
            "model.language_model.layers.1.self_attn.o_proj.weight",
        ] {
            weight_map.insert(name.to_string(), "s0".to_string());
        }
        let base = build_coverage(&weight_map, &gpt_cfg()).unwrap();
        let mut packed = weight_map.clone();
        for canonical in [
            "lm_head.weight",
            "layers.0.linear_attn.in_proj_qkvzab.weight",
            "layers.0.linear_attn.out_proj.weight",
            "layers.1.self_attn.qkv_idx_proj.weight",
            "layers.1.self_attn.o_proj.weight",
            "mtp.layers.0.linear_attn.in_proj_qkvzab.weight",
            "mtp.layers.0.self_attn.qkv_idx_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight",
            // Decoy: a sidecar spelling of a fused BF16 source must not fuse.
            "layers.1.self_attn.q_proj.weight",
            "layers.0.linear_attn.in_proj_qkv.weight",
        ] {
            packed.insert(dense_fp8_weight_name(canonical), "s0".to_string());
            packed.insert(dense_fp8_scale_name(canonical), "s0".to_string());
        }
        let cov = build_coverage(&packed, &gpt_cfg()).unwrap();
        assert_eq!(cov.tensors, base.tensors);
        assert_eq!(cov.expert_tensors, base.expert_tensors);
        assert_eq!(cov.engram_tables, base.engram_tables);
        assert_eq!(cov.ple_tables, base.ple_tables);
        assert_eq!(cov.model_names(), base.model_names());
        // Sidecars remain addressable for the opt-in reader...
        assert!(cov
            .weight_map
            .contains_key("dragha_engine_dense_fp8.lm_head.weight"));
        assert!(cov.weight_map.contains_key(
            "dragha_engine_dense_fp8.layers.0.linear_attn.in_proj_qkvzab.weight_scale_inv"
        ));
        // ...but no coverage target or source mentions them, and the BF16
        // fallback targets still point at the originals (gpt_cfg: 2 layers).
        assert!(cov.tensors.keys().all(|name| !name.contains("dragha_engine_dense_fp8")));
        assert!(cov
            .tensors
            .values()
            .all(|sources| sources.iter().all(|name| !name.contains("dragha_engine_dense_fp8"))));
        assert_eq!(
            cov.tensors["module.module.3.shared_head.head.weight"],
            vec!["lm_head.weight".to_string()]
        );
        let gdn = &cov.tensors["module.module.1.linear_attn.in_proj_qkvzab.weight"];
        assert_eq!(gdn.len(), 4);
        assert!(gdn[0].ends_with("linear_attn.in_proj_qkv.weight"));
        assert!(gdn.iter().all(|name| !is_dense_fp8_name(name)));
        let qsa = &cov.tensors["module.module.2.self_attn.qkv_idx_proj.weight"];
        assert_eq!(qsa.len(), 4);
        assert!(qsa.iter().all(|name| !is_dense_fp8_name(name)));
    }

    #[test]
    fn ple_nf4_marker_and_ram_disk_assembly_roundtrip() {
        use crate::dtype::{
            encode_nf4_interleaved_row_into, f32_to_f16, nf4_interleaved_row_bytes, NF4_CODEBOOK,
        };
        let dir = std::env::temp_dir().join(format!(
            "dragha_engine_ple_nf4_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Absent marker -> Ok(None).
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4"}"#).unwrap();
        assert_eq!(read_ple_nf4_pack_marker(&dir).unwrap(), None);

        // Bad row_bytes -> Err.
        std::fs::write(
            dir.join("config.json"),
            r#"{"dragha_engine_ple_nf4_pack":{"version":1,"format":"nf4_block32_chan_rms","layout":"interleaved_row","block_size":32,"dim":128,"row_bytes":70,"codebook_kind":"nf4"}}"#,
        )
        .unwrap();
        assert!(read_ple_nf4_pack_marker(&dir).is_err());

        // Valid dim=128 marker.
        let dim = 128usize;
        let row_bytes = nf4_interleaved_row_bytes(dim);
        assert_eq!(row_bytes, 72);
        std::fs::write(
            dir.join("config.json"),
            format!(
                r#"{{"dragha_engine_ple_nf4_pack":{{"version":1,"format":"nf4_block32_chan_rms","layout":"interleaved_row","block_size":32,"dim":{dim},"row_bytes":{row_bytes},"codebook_kind":"nf4"}}}}"#
            ),
        )
        .unwrap();
        let marker = read_ple_nf4_pack_marker(&dir).unwrap().unwrap();
        assert_eq!(marker.dim, 128);
        assert_eq!(marker.row_bytes, 72);
        assert_eq!(marker.codebook_kind, "nf4");

        // Build 2 shards x 4 rows of interleaved NF4 data in a safetensors file.
        let ch_scales_f16: Vec<u8> = (0..dim)
            .flat_map(|i| f32_to_f16(0.5 + 0.01 * (i as f32)).to_le_bytes())
            .collect();
        let cb_bytes: Vec<u8> = NF4_CODEBOOK.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shard_rows = 4usize;
        let num_shards = 2usize;
        let mut shard_payloads = Vec::new();
        let mut expected_f32 = Vec::new();
        for s in 0..num_shards {
            let mut payload = vec![0u8; shard_rows * row_bytes];
            for r in 0..shard_rows {
                let src: Vec<f32> = (0..dim)
                    .map(|c| (((s * 4 + r) * 13 + c) as f32 * 0.17).sin() * 0.6)
                    .collect();
                let mut row_buf = vec![0u8; row_bytes];
                encode_nf4_interleaved_row_into(&src, &ch_scales_f16, &NF4_CODEBOOK, &mut row_buf)
                    .unwrap();
                let mut dec = vec![0.0f32; dim];
                decode_nf4_interleaved_row_into(&row_buf, &ch_scales_f16, &NF4_CODEBOOK, &mut dec)
                    .unwrap();
                expected_f32.extend_from_slice(&dec);
                payload[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row_buf);
            }
            shard_payloads.push(payload);
        }

        let shard_file = "ple_nf4.safetensors";
        let mut entries: Vec<(String, &str, Vec<usize>, &[u8])> = vec![
            (
                ple_nf4_channel_scales_name(1),
                "F16",
                vec![dim],
                ch_scales_f16.as_slice(),
            ),
            (ple_nf4_codebook_name(1), "F32", vec![16], cb_bytes.as_slice()),
        ];
        for (s, payload) in shard_payloads.iter().enumerate() {
            entries.push((
                ple_nf4_shard_name(1, s),
                "U8",
                vec![shard_rows, row_bytes],
                payload.as_slice(),
            ));
        }
        let mut header_map = serde_json::Map::new();
        let mut raw_body = Vec::new();
        let mut weight_map = HashMap::new();
        for (name, dtype, shape, bytes) in entries {
            let start = raw_body.len();
            raw_body.extend_from_slice(bytes);
            let end = raw_body.len();
            header_map.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
            weight_map.insert(name, shard_file.to_string());
        }
        let mut hbytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        while hbytes.len() % 8 != 0 {
            hbytes.push(b' ');
        }
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&hbytes);
        st_bytes.extend_from_slice(&raw_body);
        std::fs::write(dir.join(shard_file), &st_bytes).unwrap();

        let mut reader = TensorReader::new(&dir, &weight_map);
        let mut scratch = vec![0u8; 4096];
        let ram_table = assemble_ple_nf4_host_table_with_tier(
            &mut reader,
            1,
            num_shards,
            &marker,
            &mut scratch,
            PleStorageTier::HostRam,
        )
        .unwrap();
        assert!(ram_table.is_nf4());
        assert_eq!(ram_table.shape, [8, 72]);
        assert_eq!(ram_table.embed_dim(), 128);
        assert_eq!(ram_table.row_bytes(), 72);
        assert_eq!(ram_table.resident_host_bytes(), 8 * 72);
        let deq = ram_table.dequantize().unwrap();
        assert_eq!(deq.shape, [8, 128]);
        assert_eq!(deq.data, expected_f32);

        let disk_table = assemble_ple_nf4_host_table_with_tier(
            &mut reader,
            1,
            num_shards,
            &marker,
            &mut scratch,
            PleStorageTier::Disk,
        )
        .unwrap();
        assert!(disk_table.is_disk_backed());
        assert_eq!(disk_table.resident_host_bytes(), 0);

        let indices = [5i64, 0, 7, 2];
        let mut out_ram = vec![0u8; indices.len() * row_bytes];
        let mut out_disk = vec![0u8; indices.len() * row_bytes];
        assert_eq!(
            ram_table.gather_rows_fp8(&indices, &mut out_ram).unwrap(),
            indices.len() * row_bytes
        );
        assert_eq!(
            disk_table.gather_rows_fp8(&indices, &mut out_disk).unwrap(),
            indices.len() * row_bytes
        );
        assert_eq!(out_ram, out_disk);

        // Missing shard fails loudly.
        let mut bad_wmap = weight_map.clone();
        bad_wmap.remove(&ple_nf4_shard_name(1, 1));
        let mut bad_reader = TensorReader::new(&dir, &bad_wmap);
        assert!(assemble_ple_nf4_host_table_with_tier(
            &mut bad_reader,
            1,
            num_shards,
            &marker,
            &mut scratch,
            PleStorageTier::HostRam,
        )
        .is_err());

        // NF4 sidecar keys never pollute build_coverage.
        let cov = build_coverage(&weight_map, &gpt_cfg()).unwrap();
        assert!(cov.tensors.is_empty());
        assert!(cov.ple_tables.is_empty());
        assert!(cov.weight_map.contains_key(&ple_nf4_shard_name(1, 0)));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
