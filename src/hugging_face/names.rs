//! Ported from Python: `dragha_engine/hugging_face/names.py`.
//!
//! Mapping from Qwen4 HF tensor names to the internal parameter container
//! `model_name` for the `Qwen/Qwen4-35B-A3B-FP8` checkpoint
//! (`model.language_model.*`, `mtp.*`, `model.visual.*`, top-level `lm_head`).
//! The hierarchical prefix relations are as follows:
//!
//! ```text
//! Internal module no.  Meaning                          HF prefix
//! 0                    embedding stage                  `embed_tokens.weight`
//! 1..n_layer           Backbone layer L = module-1      `layers.{L}.`
//! n_layer+1            Main head + final mixer          `lm_head.weight` / `hyper_connection_mixer.*`
//! n_layer+2+i          MTP layer i (single i = 0)       `mtp.layers.{i}.` / `mtp.*` extras
//! ```
//!
//! The tied copies of MTP (`emb.tok_emb.weight`, `shared_head.head.weight`) are
//! shared with the backbone in HF and stored only once; the caller fills in the
//! backbone <-> MTP copy coverage according to the actual model.
//!
//! Qwen4 layer tensors pass through unchanged (`module.module.{L+1}.{suffix}`);
//! the weight loader fuses the GDN `in_proj_qkv/z/a/b` projections, the
//! `conv1d(.weight)` / `A_log` / `dt_bias` state-space params and the MoE
//! `gate_proj` / `up_proj` / `down_proj` projections. Vision tensors map
//! `model.visual.*` -> `vision.*`; PLE shards and I64 hash constants pass
//! through as ordinary tensors.

use std::collections::{HashMap, HashSet};

/// Error returned by [`resolve_hf_name`] when no matching tensor is available.
///
/// Mirrors the Python `KeyError`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolveHfNameError {
    /// The originally requested HF tensor name.
    pub name: String,
}

impl std::fmt::Display for ResolveHfNameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "HF tensor {:?} is missing (with or without model. prefix)",
            self.name
        )
    }
}

impl std::error::Error for ResolveHfNameError {}

/// Error returned by [`hf_layer_module_prefix`] for a non-layer prefix.
///
/// Mirrors the Python `ValueError`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfPrefixError {
    /// The offending prefix.
    pub prefix: String,
}

impl std::fmt::Display for HfPrefixError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Not an HF layer prefix: {:?}", self.prefix)
    }
}

impl std::error::Error for HfPrefixError {}

/// Resolve the optional `model.` namespace consistently in indexes and shards.
///
/// If `name` is present in `available` it is returned unchanged; otherwise a
/// single `model.` prefix is added or removed. Returns
/// [`ResolveHfNameError`] when neither form is available.
pub fn resolve_hf_name(
    name: &str,
    available: &HashSet<String>,
) -> Result<String, ResolveHfNameError> {
    if available.contains(name) {
        return Ok(name.to_string());
    }
    let plain = name.strip_prefix("model.").unwrap_or(name);
    let alternate = if name != plain {
        plain.to_string()
    } else {
        format!("model.{plain}")
    };
    if available.contains(alternate.as_str()) {
        return Ok(alternate);
    }
    Err(ResolveHfNameError {
        name: name.to_string(),
    })
}

// ---------------------------------------------------------------------------
// HF suffix -> internal module suffix (`_HF_TO_MODEL_SUFFIX`).
// ---------------------------------------------------------------------------

/// HF suffix -> internal module suffix for tensors under `layers.` /
/// `mtp.layers.`.
///
/// Qwen4 layer tensors pass through unchanged; the loader fuses GDN
/// projections, conv1d state-space params and MoE projections. This function
/// therefore returns `None` for every suffix so the caller uses the HF suffix
/// verbatim (`module.module.{L+1}.{suffix}`).
#[allow(dead_code)]
fn hf_to_model_suffix(_suffix: &str) -> Option<&'static str> {
    None
}

/// Items in module 0 that are not under `block.`: HF name -> internal suffix
/// (`_HF_TO_EMBED_SUFFIX`).
///
/// Qwen4 has a single `embed_tokens.weight` (`BF16 [248320,2048]`, untied).
fn hf_to_embed_suffix(hf_name: &str) -> Option<&'static str> {
    Some(match hf_name {
        "embed_tokens.weight" => "emb.tok_emb.weight",
        _ => return None,
    })
}

/// Items in module n_layer+1 that are not under `block.`: HF name -> internal
/// suffix (`_HF_TO_HEAD_SUFFIX`).
///
/// Qwen4 has a single top-level `lm_head.weight` (`BF16 [248320,2048]`) plus the
/// final readout mixer `hyper_connection_mixer.{hc_norm,input_mix_weight_down,
/// input_mix_weight_up}.weight` (all under `module.module.{n_layer+1}.`); there
/// is no `model.language_model.norm` (the final `hyper_connection_mixer`
/// returns the readout directly).
fn hf_to_head_suffix(hf_name: &str) -> Option<&'static str> {
    Some(match hf_name {
        "lm_head.weight" => "shared_head.head.weight",
        "hyper_connection_mixer.hc_norm.weight" => "hyper_connection_mixer.hc_norm.weight",
        "hyper_connection_mixer.input_mix_weight_down.weight" => {
            "hyper_connection_mixer.input_mix_weight_down.weight"
        }
        "hyper_connection_mixer.input_mix_weight_up.weight" => {
            "hyper_connection_mixer.input_mix_weight_up.weight"
        }
        _ => return None,
    })
}

/// MTP-layer extras (not under `block.`): HF name -> internal suffix
/// (`_HF_TO_MTP_EXTRA`).
///
/// Qwen4 MTP extras are `mtp.{pre_fc_norm_embedding,pre_fc_norm_hidden,
/// fc_embedding,fc_hidden}.weight` plus `mtp.hyper_connection_mixer.*.weight`.
/// They live directly under `module.module.{n_layer+2}.` (no `block.`).
fn hf_to_mtp_extra(hf_name: &str) -> Option<&'static str> {
    Some(match hf_name {
        "pre_fc_norm_embedding.weight" => "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight" => "pre_fc_norm_hidden.weight",
        "fc_embedding.weight" => "fc_embedding.weight",
        "fc_hidden.weight" => "fc_hidden.weight",
        "hyper_connection_mixer.hc_norm.weight" => "hyper_connection_mixer.hc_norm.weight",
        "hyper_connection_mixer.input_mix_weight_down.weight" => {
            "hyper_connection_mixer.input_mix_weight_down.weight"
        }
        "hyper_connection_mixer.input_mix_weight_up.weight" => {
            "hyper_connection_mixer.input_mix_weight_up.weight"
        }
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Vision-side mapping (Phase 5: accepted, no deep mapping).
// ---------------------------------------------------------------------------

/// HF prefix -> internal prefix (`_VISION_PREFIX`): accept `model.visual.*`
/// unchanged as `vision.*`.
const VISION_PREFIX: &[(&str, &str)] = &[("model.visual.", "vision.")];

/// HF name fragment -> internal vision-side name fragment (`_VISION_RENAME`).
///
/// Qwen4 vision tensors pass through unchanged (`vision.*`); no renames apply.
const VISION_RENAME: &[(&str, &str)] = &[];

fn vision_to_model(hf_name: &str) -> Option<String> {
    // Accept `model.visual.*` unchanged as `vision.*` (Phase 5: no deep mapping).
    let mut name = None;
    for (hf_prefix, model_prefix) in VISION_PREFIX.iter().copied() {
        if hf_name.starts_with(hf_prefix) {
            name = Some(format!("{model_prefix}{}", &hf_name[hf_prefix.len()..]));
            break;
        }
    }
    let mut name = name?;
    for (hf_form, model_form) in VISION_RENAME.iter().copied() {
        if name.contains(hf_form) {
            name = name.replace(hf_form, model_form);
            break;
        }
    }
    Some(name)
}

/// Strip one trailing `.weight` segment before matching.
///
/// Both `...conv1d.weight` and `...conv1d` key forms pass through verbatim,
/// so no stripping is needed at match time; this helper documents the
/// accepted spelling pair.
#[allow(dead_code)]
fn strip_one_weight_suffix(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}

// ---------------------------------------------------------------------------
// `layers.N` / `mtp.N` parsing (no regex dependency).
// ---------------------------------------------------------------------------

fn parse_digits(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u64>().ok()
}

/// `_HF_LAYER_RE`: `^layers\.(\d+)\.(.+)$`.
fn match_layer(s: &str) -> Option<(u64, &str)> {
    match_prefixed(s, "layers.")
}

/// `_HF_MTP_RE`: `^mtp\.(\d+)\.(.+)$` (legacy form; Qwen4 nests the single
/// MTP layer under `mtp.layers.{i}`, see [`match_mtp_layer`]).
#[allow(dead_code)]
fn match_mtp(s: &str) -> Option<(u64, &str)> {
    match_prefixed(s, "mtp.")
}

fn match_prefixed<'a>(s: &'a str, prefix: &str) -> Option<(u64, &'a str)> {
    let rest = s.strip_prefix(prefix)?;
    let dot = rest.find('.')?;
    let (digits, after) = rest.split_at(dot);
    let id = parse_digits(digits)?;
    let suffix = &after[1..];
    if suffix.is_empty() {
        return None;
    }
    Some((id, suffix))
}

/// `re.fullmatch(r"layers\.(\d+)", s)`.
fn fullmatch_layer_id(s: &str, prefix: &str) -> Option<u64> {
    let rest = s.strip_prefix(prefix)?;
    parse_digits(rest)
}

/// HF layer prefix (`layers.{L}` / `mtp.layers.{i}`) -> internal module name
/// prefix.
///
/// Backbone layer L is `module.module.{L+1}.`; MTP layer i is
/// `module.module.{n_layer+2+i}.block.`. Qwen4 has a single MTP layer
/// (`mtp.layers.0.*`) mapped to `module.module.{n_layer+2}.block.`.
/// The legacy `mtp.{i}` form is also accepted for compatibility.
pub fn hf_layer_module_prefix(hf_prefix: &str, n_layer: u64) -> Result<String, HfPrefixError> {
    if let Some(layer) = fullmatch_layer_id(hf_prefix, "layers.") {
        return Ok(format!("module.module.{}.", layer + 1));
    }
    // Qwen4 nests the single MTP layer under `mtp.layers.{i}`.
    if let Some(rest) = hf_prefix.strip_prefix("mtp.layers.") {
        if let Some(id) = parse_digits(rest) {
            return Ok(format!("module.module.{}.block.", n_layer + 2 + id));
        }
        return Err(HfPrefixError {
            prefix: hf_prefix.to_string(),
        });
    }
    // Legacy `mtp.{i}` form.
    if let Some(mtp_index) = fullmatch_layer_id(hf_prefix, "mtp.") {
        return Ok(format!("module.module.{}.block.", n_layer + 2 + mtp_index));
    }
    Err(HfPrefixError {
        prefix: hf_prefix.to_string(),
    })
}

/// Match `mtp.layers.{i}.{suffix}` (Qwen4 single MTP layer) against the
/// `mtp.`-stripped remainder (i.e. `layers.{i}.{suffix}`).
fn match_mtp_layer(rest: &str) -> Option<(u64, &str)> {
    let rest = rest.strip_prefix("layers.")?;
    let dot = rest.find('.')?;
    let (digits, after) = rest.split_at(dot);
    let suffix = &after[1..];
    if suffix.is_empty() {
        return None;
    }
    Some((parse_digits(digits)?, suffix))
}

/// Strip the Qwen4 language-model namespace: `model.language_model.` first,
/// then a bare `model.` prefix. Returns the stripped remainder.
fn strip_qwen4_namespace(hf_name: &str) -> &str {
    if let Some(rest) = hf_name.strip_prefix("model.language_model.") {
        return rest;
    }
    hf_name.strip_prefix("model.").unwrap_or(hf_name)
}

/// HF weight tensor name -> a single internal model_name; `None` when there is
/// no matching global item.
///
/// Qwen4 layer tensors (including MoE experts, `weight_scale_inv` scales, PLE
/// shards/projections, I64 hash constants and `hyper_connection_mixer`
/// weights) pass through unchanged under `module.module.{L+1}.{suffix}` after
/// stripping `model.language_model.layers.{L}.`. Only embed/head/MTP-tied/
/// vision names have special cases. Both `...conv1d.weight` and `...conv1d`
/// spellings pass through (suffix matching strips one trailing `.weight`
/// first, the output keeps the caller's original spelling).
pub fn hf_to_model(hf_name: &str, n_layer: u64) -> Option<String> {
    // Dense FP8 (Sprint 35.1.2) and NF4 PLE (Sprint 35.4) sidecars are pack
    // extras addressed by their opt-in readers only; they never become
    // ordinary parameters.
    if is_dense_fp8_name(hf_name) || is_ple_nf4_name(hf_name) {
        return None;
    }
    let stripped = strip_qwen4_namespace(hf_name);

    // Vision: `model.visual.*` -> `vision.*` + rest.
    if stripped == "visual" {
        return Some("vision.".to_string());
    }
    if let Some(rest) = stripped.strip_prefix("visual.") {
        return Some(format!("vision.{rest}"));
    }
    if let Some(vision) = vision_to_model(hf_name) {
        return Some(vision);
    }

    if let Some(suffix) = hf_to_embed_suffix(stripped) {
        return Some(format!("module.module.0.{suffix}"));
    }
    if let Some(suffix) = hf_to_head_suffix(stripped) {
        return Some(format!("module.module.{}.{suffix}", n_layer + 1));
    }

    // Backbone layers: `layers.{L}.{suffix}` -> `module.module.{L+1}.{suffix}`.
    // The suffix passes through verbatim (both `conv1d` and `conv1d.weight`
    // spellings are accepted since no suffix rewrite is applied).
    if let Some((layer_id, suffix)) = match_layer(stripped) {
        return Some(format!("module.module.{}.{suffix}", layer_id + 1));
    }

    // MTP: `mtp.{pre_fc_norm_embedding,...}.weight` extras pass through under
    // `module.module.{n_layer+2}.{suffix}`; `mtp.layers.0.*` maps to
    // `module.module.{n_layer+2}.block.{suffix}`. Tied embed/head copies
    // return None (stored once in the backbone).
    if let Some(rest) = stripped.strip_prefix("mtp.") {
        if matches!(
            rest,
            "embed_tokens.weight" | "embed.weight" | "lm_head.weight" | "head.weight"
        ) {
            return None;
        }
        if let Some((mtp_index, suffix)) = match_mtp_layer(rest) {
            let module_id = n_layer + 2 + mtp_index;
            return Some(format!("module.module.{module_id}.block.{suffix}"));
        }
        if hf_to_mtp_extra(rest).is_some() {
            return Some(format!("module.module.{}.{rest}", n_layer + 2));
        }
        return None;
    }

    None
}

pub const GDN_FUSED_PROJECTION: &str = "linear_attn.in_proj_qkvzab.weight";
pub const QSA_FUSED_PROJECTION: &str = "self_attn.qkv_idx_proj.weight";
pub const SHARED_EXPERT_FUSED_PROJECTION: &str = "mlp.shared_expert.gate_up_proj.weight";

/// Parse a Qwen4 PLE shard suffix and return `(layer prefix, shard index)`.
/// Similar-looking tensor names and out-of-order indices must never be used
/// to assemble a single table accidentally.
pub fn parse_ple_shard_name(hf_name: &str) -> Option<(String, usize)> {
    let name = strip_qwen4_namespace(hf_name);
    let (prefix, shard) = name.split_once(".ple.ple_embedding.ngram_embedding.shard_")?;
    let shard = shard.strip_suffix(".weight")?;
    if shard.is_empty()
        || !shard.bytes().all(|byte| byte.is_ascii_digit())
        || !(prefix.starts_with("layers.") || prefix.starts_with("mtp.layers."))
    {
        return None;
    }
    Some((prefix.to_string(), shard.parse().ok()?))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleShardPlan {
    /// Assembled runtime target. Rows retain the checkpoint shard order.
    pub model_name: String,
    /// Complete global shard names ordered `shard_0..shard_N`.
    pub sources: Vec<String>,
}

pub fn plan_ple_shards(
    available: &HashSet<String>,
    n_layer: u64,
    layer_id_0indexed: usize,
    expected_shards: usize,
) -> Result<PleShardPlan, String> {
    if expected_shards == 0 {
        return Err("PLE split_ngram_parts must be positive".into());
    }
    let mut by_index = HashMap::new();
    for name in available {
        let Some((prefix, index)) = parse_ple_shard_name(name) else {
            continue;
        };
        if prefix != format!("layers.{layer_id_0indexed}") {
            continue;
        }
        if by_index.insert(index, name.clone()).is_some() {
            return Err(format!("duplicate PLE shard {index}"));
        }
    }
    let mut sources = Vec::with_capacity(expected_shards);
    for index in 0..expected_shards {
        sources.push(
            by_index
                .remove(&index)
                .ok_or_else(|| format!("missing PLE shard {index} of {expected_shards}"))?,
        );
    }
    if !by_index.is_empty() {
        return Err("PLE shard count exceeds split_ngram_parts".into());
    }
    let model_name = format!(
        "{}ple.ple_embedding.ngram_embedding.weight",
        hf_layer_module_prefix(&format!("layers.{layer_id_0indexed}"), n_layer)
            .map_err(|error| error.to_string())?
    );
    Ok(PleShardPlan {
        model_name,
        sources,
    })
}

/// Return the complete ordered source set for a Qwen4 dense input fusion, or
/// `None` for an unrelated tensor. The first source name of every group is
/// removed from ordinary coverage once the fused target is installed.
pub fn fused_projection_sources(hf_name: &str, n_layer: u64) -> Option<(String, Vec<String>)> {
    // A sidecar spelling of a fused BF16 source must not trigger fusion.
    if is_dense_fp8_name(hf_name) || is_ple_nf4_name(hf_name) {
        return None;
    }
    let stripped = strip_qwen4_namespace(hf_name);
    let (prefix, fusion, sources): (&str, &str, &[&str]) =
        if let Some(prefix) = stripped.strip_suffix("linear_attn.in_proj_qkv.weight") {
            (
                prefix,
                GDN_FUSED_PROJECTION,
                &[
                    "linear_attn.in_proj_qkv.weight",
                    "linear_attn.in_proj_z.weight",
                    "linear_attn.in_proj_a.weight",
                    "linear_attn.in_proj_b.weight",
                ],
            )
        } else if let Some(prefix) = stripped.strip_suffix("self_attn.q_proj.weight") {
            (
                prefix,
                QSA_FUSED_PROJECTION,
                &[
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.indexer.index_qk_proj.weight",
                ],
            )
        } else if let Some(prefix) = stripped.strip_suffix("mlp.shared_expert.gate_proj.weight") {
            (
                prefix,
                SHARED_EXPERT_FUSED_PROJECTION,
                &[
                    "mlp.shared_expert.gate_proj.weight",
                    "mlp.shared_expert.up_proj.weight",
                ],
            )
        } else {
            return None;
        };
    // hf_layer_module_prefix validates the complete layer prefix and handles
    // both backbone and MTP layers.
    let layer_prefix = prefix.strip_suffix('.')?;
    let module = hf_layer_module_prefix(layer_prefix, n_layer).ok()?;
    Some((
        format!("{module}{fusion}"),
        sources
            .iter()
            .map(|suffix| {
                // Preserve the caller's optional model namespace. resolve_hf_name
                // handles the exact spelling during coverage/readback.
                match hf_name.strip_suffix(stripped) {
                    Some(namespace) if !namespace.is_empty() => {
                        format!("{namespace}{prefix}{suffix}")
                    }
                    _ => format!("{prefix}{suffix}"),
                }
            })
            .collect(),
    ))
}

/// The FP8 block scale corresponding to a routed-expert weight on the HF side:
/// the `weight_scale_inv` of `X.weight` is `X.weight_scale_inv`
/// (F32 `[128,128]`-block scales).
pub fn scale_name(hf_name: &str) -> String {
    let base = hf_name.strip_suffix(".weight").unwrap_or(hf_name);
    format!("{base}.weight_scale_inv")
}

/// The PLE scalar scale for an FP8 n-gram shard: the `weight_scale` of
/// `X.weight` is `X.weight_scale` (BF16 scalar multiplier).
pub fn ple_scale_name(hf_name: &str) -> String {
    let base = hf_name.strip_suffix(".weight").unwrap_or(hf_name);
    format!("{base}.weight_scale")
}

/// Prefix of the Sprint 35.1.2 dense-FP8 sidecar tensors added by the pack
/// converter alongside the retained BF16 originals. Sidecar keys carry no
/// 'model.'/'model.language_model.' namespace: the remainder after this
/// prefix is the bare canonical HF name (e.g. 'lm_head.weight',
/// 'layers.0.linear_attn.in_proj_qkvzab.weight',
/// 'mtp.layers.0.self_attn.o_proj.weight').
pub const DENSE_FP8_PREFIX: &str = "dragha_engine_dense_fp8.";

/// True for dense-FP8 sidecar weights and their scale companions. Sidecars
/// are never ordinary model parameters: hf_to_model and
/// fused_projection_sources reject them, and coverage keeps them in the
/// weight map only so the opt-in FP8 reader can find them.
pub fn is_dense_fp8_name(name: &str) -> bool {
    name.starts_with(DENSE_FP8_PREFIX)
}

/// Sidecar weight key for a bare canonical dense tensor:
/// 'dragha_engine_dense_fp8.{canonical}'.
pub fn dense_fp8_weight_name(canonical: &str) -> String {
    format!("{DENSE_FP8_PREFIX}{canonical}")
}

/// Sidecar scale key for a bare canonical dense tensor: the sidecar weight
/// with its trailing '.weight' replaced by '.weight_scale_inv'
/// ('dragha_engine_dense_fp8.{canonical minus .weight}.weight_scale_inv').
pub fn dense_fp8_scale_name(canonical: &str) -> String {
    scale_name(&dense_fp8_weight_name(canonical))
}

/// Prefix of the Sprint 35.4 NF4-PLE sidecar tensors added by the offline
/// converter alongside the retained FP8 PLE shards. Sidecar keys carry no
/// `model.` / `model.language_model.` namespace.
pub const PLE_NF4_PREFIX: &str = "dragha_engine_ple_nf4.";

/// True for Sprint 35.4 NF4-PLE sidecar tensors (interleaved rows, per-channel
/// F16 scales, and 16-entry F32 codebook LUT).
pub fn is_ple_nf4_name(name: &str) -> bool {
    name.starts_with(PLE_NF4_PREFIX)
}

/// Sidecar key for one interleaved NF4 PLE shard (`U8 [shard_rows, row_bytes]`).
pub fn ple_nf4_shard_name(layer: usize, shard: usize) -> String {
    format!("{PLE_NF4_PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{shard}.rows")
}

/// Sidecar key for the per-channel F16 normalization scales (`F16 [dim]`).
pub fn ple_nf4_channel_scales_name(layer: usize) -> String {
    format!("{PLE_NF4_PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding.channel_scales")
}

/// Sidecar key for the 16-entry F32 codebook LUT (`F32 [16]`).
pub fn ple_nf4_codebook_name(layer: usize) -> String {
    format!("{PLE_NF4_PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding.codebook")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn set(items: &[&str]) -> HashSet<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn resolve_hf_name_optional_model_namespace() {
        // present unchanged
        let avail = set(&["model.language_model.embed_tokens.weight", "lm_head.weight"]);
        assert_eq!(
            resolve_hf_name("model.language_model.embed_tokens.weight", &avail).unwrap(),
            "model.language_model.embed_tokens.weight"
        );
        assert_eq!(
            resolve_hf_name("lm_head.weight", &avail).unwrap(),
            "lm_head.weight"
        );
        // add `model.` prefix
        let avail = set(&["model.language_model.embed_tokens.weight"]);
        assert_eq!(
            resolve_hf_name("language_model.embed_tokens.weight", &avail).unwrap(),
            "model.language_model.embed_tokens.weight"
        );
        // strip `model.` prefix
        let avail = set(&["language_model.embed_tokens.weight"]);
        assert_eq!(
            resolve_hf_name("model.language_model.embed_tokens.weight", &avail).unwrap(),
            "language_model.embed_tokens.weight"
        );
        // prefer exact match over alternate
        let avail = set(&[
            "language_model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ]);
        assert_eq!(
            resolve_hf_name("language_model.embed_tokens.weight", &avail).unwrap(),
            "language_model.embed_tokens.weight"
        );
        // missing
        let avail = set(&["something.else"]);
        assert!(resolve_hf_name("language_model.embed_tokens.weight", &avail).is_err());
    }

    #[test]
    fn embedding_and_head_mapping() {
        let n = 40;
        // embed_tokens (untied BF16 [248320,2048]).
        assert_eq!(
            hf_to_model("model.language_model.embed_tokens.weight", n).unwrap(),
            "module.module.0.emb.tok_emb.weight"
        );
        assert_eq!(
            hf_to_model("embed_tokens.weight", n).unwrap(),
            "module.module.0.emb.tok_emb.weight"
        );
        assert_eq!(
            hf_to_model("model.embed_tokens.weight", n).unwrap(),
            "module.module.0.emb.tok_emb.weight"
        );
        // Top-level lm_head (BF16 [248320,2048]).
        assert_eq!(
            hf_to_model("lm_head.weight", n).unwrap(),
            "module.module.41.shared_head.head.weight"
        );
        // Final readout mixer (no model.language_model.norm).
        assert_eq!(
            hf_to_model(
                "model.language_model.hyper_connection_mixer.hc_norm.weight",
                n
            )
            .unwrap(),
            "module.module.41.hyper_connection_mixer.hc_norm.weight"
        );
        assert_eq!(
            hf_to_model(
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                n
            )
            .unwrap(),
            "module.module.41.hyper_connection_mixer.input_mix_weight_down.weight"
        );
        assert_eq!(
            hf_to_model(
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                n
            )
            .unwrap(),
            "module.module.41.hyper_connection_mixer.input_mix_weight_up.weight"
        );
    }

    #[test]
    fn backbone_gdn_layer_mapping() {
        let n = 40;
        // GDN layer L=0 (L % 4 != 3): fused qkvzab inputs + state-space params
        // pass through verbatim for the loader to fuse.
        let p = "model.language_model.layers.0.";
        for suffix in [
            "linear_attn.in_proj_qkv.weight",
            "linear_attn.in_proj_z.weight",
            "linear_attn.in_proj_a.weight",
            "linear_attn.in_proj_b.weight",
            "linear_attn.out_proj.weight",
            "linear_attn.conv1d.weight",
            "linear_attn.conv1d",
            "linear_attn.A_log.weight",
            "linear_attn.dt_bias.weight",
            "linear_attn.norm.weight",
            "attn_hyper_connection.hc_norm.weight",
            "attn_hyper_connection.input_mix_weight_down.weight",
            "attn_hyper_connection.input_mix_weight_up.weight",
            "attn_hyper_connection.block_inject_weight.weight",
            "mlp_hyper_connection.hc_norm.weight",
            "mlp_hyper_connection.input_mix_weight_down.weight",
            "mlp_hyper_connection.input_mix_weight_up.weight",
            "mlp_hyper_connection.block_inject_weight.weight",
        ] {
            assert_eq!(
                hf_to_model(&format!("{p}{suffix}"), n).unwrap(),
                format!("module.module.1.{suffix}"),
                "{suffix}"
            );
        }
        // `model.`-only namespace and bare suffixes are stripped / passed through.
        assert_eq!(
            hf_to_model("model.layers.0.linear_attn.in_proj_qkv.weight", n).unwrap(),
            "module.module.1.linear_attn.in_proj_qkv.weight"
        );
        assert_eq!(
            hf_to_model("layers.1.something.unknown", n).unwrap(),
            "module.module.2.something.unknown"
        );
        // Scale companions pass through as ordinary tensors.
        assert_eq!(
            hf_to_model(
                "model.language_model.layers.0.mlp.experts.5.down_proj.weight_scale_inv",
                n
            )
            .unwrap(),
            "module.module.1.mlp.experts.5.down_proj.weight_scale_inv"
        );
    }

    #[test]
    fn backbone_qsa_layer_mapping() {
        let n = 40;
        // QSA layer L=3: GQA projections + QSA indexer.
        let p = "model.language_model.layers.3.";
        for suffix in [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "self_attn.indexer.index_qk_proj.weight",
            "self_attn.indexer.q_layernorm.weight",
            "self_attn.indexer.k_layernorm.weight",
        ] {
            assert_eq!(
                hf_to_model(&format!("{p}{suffix}"), n).unwrap(),
                format!("module.module.4.{suffix}"),
                "{suffix}"
            );
        }
    }

    #[test]
    fn backbone_moe_mapping() {
        let n = 40;
        let p = "model.language_model.layers.2.";
        // Softmax router.
        assert_eq!(
            hf_to_model(&format!("{p}mlp.gate.weight"), n).unwrap(),
            "module.module.3.mlp.gate.weight"
        );
        // Routed expert FP8 weight + F32 block scale.
        assert_eq!(
            hf_to_model(&format!("{p}mlp.experts.7.gate_proj.weight"), n).unwrap(),
            "module.module.3.mlp.experts.7.gate_proj.weight"
        );
        assert_eq!(
            hf_to_model(&format!("{p}mlp.experts.7.gate_proj.weight_scale_inv"), n).unwrap(),
            "module.module.3.mlp.experts.7.gate_proj.weight_scale_inv"
        );
        assert_eq!(
            hf_to_model(&format!("{p}mlp.experts.7.down_proj.weight_scale_inv"), n).unwrap(),
            "module.module.3.mlp.experts.7.down_proj.weight_scale_inv"
        );
        // BF16 shared expert + sigmoid gate.
        for suffix in [
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.up_proj.weight",
            "mlp.shared_expert.down_proj.weight",
            "mlp.shared_expert_gate.weight",
        ] {
            assert_eq!(
                hf_to_model(&format!("{p}{suffix}"), n).unwrap(),
                format!("module.module.3.{suffix}"),
                "{suffix}"
            );
        }
    }

    #[test]
    fn backbone_ple_mapping() {
        let n = 40;
        let p = "model.language_model.layers.1.";
        // PLE projections (layers.1 only).
        for suffix in [
            "ple.key_proj.weight",
            "ple.value_proj.weight",
            "ple.conv1d.weight",
            "ple.norm_query.weight",
            "ple.norm_key.weight",
            "ple.norm_conv.weight",
        ] {
            assert_eq!(
                hf_to_model(&format!("{p}{suffix}"), n).unwrap(),
                format!("module.module.2.{suffix}"),
                "{suffix}"
            );
        }
        // FP8 n-gram shard + BF16 scalar + I64 hash constants.
        let shard = "ple.ple_embedding.ngram_embedding.shard_0.weight";
        assert_eq!(
            hf_to_model(&format!("{p}{shard}"), n).unwrap(),
            format!("module.module.2.{shard}")
        );
        let scale = "ple.ple_embedding.ngram_embedding.shard_0.weight_scale";
        assert_eq!(
            hf_to_model(&format!("{p}{scale}"), n).unwrap(),
            format!("module.module.2.{scale}")
        );
        for name in [
            "ple.ple_embedding.layer_multipliers",
            "ple.ple_embedding.ngram_heads_offsets",
            "ple.ple_embedding.ngram_heads_vocab_sizes",
        ] {
            assert_eq!(
                hf_to_model(&format!("{p}{name}"), n).unwrap(),
                format!("module.module.2.{name}"),
                "{name}"
            );
        }
    }

    #[test]
    fn mtp_mapping() {
        let n = 40;
        // Tied MTP embed/head copies are stored once in the backbone.
        assert!(hf_to_model("mtp.embed_tokens.weight", n).is_none());
        assert!(hf_to_model("mtp.embed.weight", n).is_none());
        assert!(hf_to_model("mtp.lm_head.weight", n).is_none());
        assert!(hf_to_model("mtp.head.weight", n).is_none());
        // MTP extra norms/projections live under module.module.{n_layer+2}.
        for suffix in [
            "pre_fc_norm_embedding.weight",
            "pre_fc_norm_hidden.weight",
            "fc_embedding.weight",
            "fc_hidden.weight",
            "hyper_connection_mixer.hc_norm.weight",
            "hyper_connection_mixer.input_mix_weight_down.weight",
            "hyper_connection_mixer.input_mix_weight_up.weight",
        ] {
            assert_eq!(
                hf_to_model(&format!("mtp.{suffix}"), n).unwrap(),
                format!("module.module.42.{suffix}"),
                "{suffix}"
            );
        }
        // Single MTP layer i=0 maps to module.module.42.block.*.
        assert_eq!(
            hf_to_model("mtp.layers.0.self_attn.q_proj.weight", n).unwrap(),
            "module.module.42.block.self_attn.q_proj.weight"
        );
        assert_eq!(
            hf_to_model("mtp.layers.0.mlp.experts.3.up_proj.weight", n).unwrap(),
            "module.module.42.block.mlp.experts.3.up_proj.weight"
        );
        assert_eq!(
            hf_to_model("mtp.layers.0.mlp.experts.3.up_proj.weight_scale_inv", n).unwrap(),
            "module.module.42.block.mlp.experts.3.up_proj.weight_scale_inv"
        );
        assert!(hf_to_model("mtp.layers.0", n).is_none());
        assert!(hf_to_model("mtp.unknown_thing.weight", n).is_none());
    }

    #[test]
    fn unknown_names_return_none() {
        assert!(hf_to_model("something.else", 4).is_none());
        assert!(hf_to_model("layers.notanumber.x", 4).is_none());
        assert!(hf_to_model("layers.0.", 4).is_none());
        assert!(hf_to_model("", 4).is_none());
    }

    #[test]
    fn vision_mapping() {
        let n = 40;
        // Phase 5: `model.visual.*` is accepted without deep mapping.
        assert_eq!(
            hf_to_model("model.visual.patch_embed.weight", n).unwrap(),
            "vision.patch_embed.weight"
        );
        assert_eq!(
            hf_to_model("model.visual.blocks.0.attn.qkv.weight", n).unwrap(),
            "vision.blocks.0.attn.qkv.weight"
        );
        assert_eq!(
            hf_to_model("model.visual.merger.weight", n).unwrap(),
            "vision.merger.weight"
        );
        // Bare `visual.*` (namespace already stripped) also maps.
        assert_eq!(
            hf_to_model("visual.pos_embed", n).unwrap(),
            "vision.pos_embed"
        );
    }

    #[test]
    fn hf_layer_module_prefix_works() {
        assert_eq!(
            hf_layer_module_prefix("layers.0", 40).unwrap(),
            "module.module.1."
        );
        assert_eq!(
            hf_layer_module_prefix("layers.39", 40).unwrap(),
            "module.module.40."
        );
        assert_eq!(
            hf_layer_module_prefix("mtp.layers.0", 40).unwrap(),
            "module.module.42.block."
        );
        assert!(hf_layer_module_prefix("layers", 40).is_err());
        assert!(hf_layer_module_prefix("layers.x", 40).is_err());
        assert!(hf_layer_module_prefix("layers.0.foo", 40).is_err());
        assert!(hf_layer_module_prefix("mtp", 40).is_err());
        assert!(hf_layer_module_prefix("mtp.layers", 40).is_err());
        assert!(hf_layer_module_prefix("foo.0", 40).is_err());
    }

    #[test]
    fn dense_fusions_preserve_mtp_layer_namespace() {
        let (target, sources) =
            fused_projection_sources("mtp.layers.0.self_attn.q_proj.weight", 40).unwrap();
        assert_eq!(
            target,
            "module.module.42.block.self_attn.qkv_idx_proj.weight"
        );
        assert_eq!(
            sources[3],
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight"
        );
    }

    #[test]
    fn scale_names_cover_experts_and_ple() {
        // Routed-expert F32 block scales.
        assert_eq!(scale_name("a.b.weight"), "a.b.weight_scale_inv");
        assert_eq!(scale_name("a.b"), "a.b.weight_scale_inv");
        assert_eq!(scale_name("weight"), "weight.weight_scale_inv");
        // PLE BF16 scalar scales.
        assert_eq!(ple_scale_name("a.b.weight"), "a.b.weight_scale");
        assert_eq!(ple_scale_name("a.b"), "a.b.weight_scale");
        assert_eq!(
            ple_scale_name(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
            ),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight_scale"
        );
    }

    #[test]
    fn dense_fp8_sidecar_names_are_not_model_tensors() {
        for canonical in [
            "lm_head.weight",
            "layers.0.linear_attn.in_proj_qkvzab.weight",
            "layers.0.linear_attn.out_proj.weight",
            "layers.3.self_attn.qkv_idx_proj.weight",
            "layers.3.self_attn.o_proj.weight",
            "mtp.layers.0.linear_attn.in_proj_qkvzab.weight",
            "mtp.layers.0.self_attn.qkv_idx_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight",
        ] {
            let weight = dense_fp8_weight_name(canonical);
            let scale = dense_fp8_scale_name(canonical);
            assert_eq!(weight, format!("dragha_engine_dense_fp8.{canonical}"));
            assert_eq!(
                scale,
                format!(
                    "dragha_engine_dense_fp8.{}.weight_scale_inv",
                    canonical.strip_suffix(".weight").unwrap()
                )
            );
            assert!(is_dense_fp8_name(&weight) && is_dense_fp8_name(&scale));
            // Sidecars never become ordinary parameters or fused targets.
            assert_eq!(hf_to_model(&weight, 40), None, "{weight}");
            assert_eq!(hf_to_model(&scale, 40), None, "{scale}");
            assert_eq!(fused_projection_sources(&weight, 40), None, "{weight}");
            assert_eq!(fused_projection_sources(&scale, 40), None, "{scale}");
        }
        // Even a sidecar spelling of a fused-projection source must not
        // trigger BF16 fusion coverage.
        assert_eq!(
            fused_projection_sources(
                "dragha_engine_dense_fp8.layers.3.self_attn.q_proj.weight",
                40
            ),
            None
        );
        assert_eq!(
            fused_projection_sources(
                "dragha_engine_dense_fp8.layers.0.linear_attn.in_proj_qkv.weight",
                40
            ),
            None
        );
        assert!(!is_dense_fp8_name("lm_head.weight"));
        assert!(!is_dense_fp8_name("model.dragha_engine_dense_fp8.lm_head.weight"));
    }
}
