//! Ported from Python: `dragha_engine/model_executor/model_metadata_utils.py`.
//!
//! `ModelMetadata` derives the per-layer attention layout from the HF model
//! config (`model_cfg.gpt`) and owns the input-metadata preparation entry point.
//! The Python class also selects the `InputMetadata` subclass and the native
//! `prepare_prompt_v4` / `prepare_decode_v4(_zos)` functions; in this CPU port
//! both are implemented in Rust ([`InputMetadataV4::build`]).
//!
//! Deliberate differences:
//! - `build_shared_layer_metadata` (`v4_modules/cross_layer.rs`) is wired here:
//!   [`cross_layer::build_shared_layer_metadata`] returns `usize` lists, while
//!   the FLOPs estimator keeps `i32` lists, so the values are narrowed on
//!   assignment.
//!   FIXME(gpu): index candidate blocks / KV-source masks only affect FLOPs
//!   accounting, not execution.
//! - `prepare_inputmetadata_dict` returns the typed [`InputMetadata`] instead of
//!   a dict consumed by the subclass constructor.
//! - `out_dict` (pre-allocated CUDA-graph buffers) is not modeled; graph capture
//!   re-prepares host metadata instead.

use serde_json::{Map, Value};

use crate::attrdict::AttrDict;
use crate::engine::flops_estimator::{
    EngramCfg as FlopsEngramCfg, FlopsMetadata, SharedLayerMetadata,
};

use crate::environ::YocoPrefillTruncationMode;
use super::model_output::PromptLogprobs;

/// `YOCO_PREFILL_TRUNCATION_MODES`: `"off"` / `"mask"` / `"compact"` ->
/// `YocoPrefillTruncationMode`.
pub fn yoco_prefill_truncation_mode(mode: &str) -> YocoPrefillTruncationMode {
    match mode {
        "mask" => YocoPrefillTruncationMode::Mask,
        "compact" => YocoPrefillTruncationMode::Compact,
        _ => YocoPrefillTruncationMode::Off,
    }
}

/// Borrowed accessor for one attention module config (`attn_module.cfg`).
///
/// Python `attn_module_list` entries are objects exposing `.cfg`. A JSON config
/// may either nest it under `"cfg"` or inline the fields; both are accepted.
#[derive(Clone, Copy, Debug)]
pub struct AttnCfg<'a>(pub &'a Map<String, Value>);

impl<'a> AttnCfg<'a> {
    pub fn get_i64(&self, key: &str, default: i64) -> i64 {
        self.0.get(key).and_then(Value::as_i64).unwrap_or(default)
    }
    pub fn get_f64(&self, key: &str, default: f64) -> f64 {
        self.0.get(key).and_then(Value::as_f64).unwrap_or(default)
    }
    pub fn get_bool(&self, key: &str, default: bool) -> bool {
        self.0.get(key).and_then(Value::as_bool).unwrap_or(default)
    }
    pub fn get_str(&self, key: &str) -> Option<&'a str> {
        self.0.get(key).and_then(Value::as_str)
    }
    pub fn get_obj(&self, key: &str) -> Option<&'a Map<String, Value>> {
        self.0.get(key).and_then(Value::as_object)
    }
    pub fn contains(&self, key: &str) -> bool {
        self.0.contains_key(key)
    }
}

/// `attn_module.cfg`.
pub fn attn_cfg(attn_module: &AttrDict) -> AttnCfg<'_> {
    AttnCfg(
        attn_module
            .get_object("cfg")
            .unwrap_or_else(|| attn_module.as_map()),
    )
}

/// `layer_utils.iter_runtime_attn_modules`.
///
/// Yields `(runtime_layer_id, config_idx, attn_module)`. The lm-head entry at
/// `config_idx == n_main_layers` is skipped; entries after it shift down by one.
/// Python asserts every non-skipped entry is not `None`.
pub fn iter_runtime_attn_modules(
    attn_module_list: &[AttrDict],
    n_main_layers: usize,
) -> Vec<(usize, usize, &AttrDict)> {
    let mut out = Vec::with_capacity(attn_module_list.len());
    for (config_idx, attn_module) in attn_module_list.iter().enumerate() {
        if config_idx == n_main_layers {
            continue;
        }
        let runtime_layer_id = if config_idx < n_main_layers {
            config_idx
        } else {
            config_idx - 1
        };
        out.push((runtime_layer_id, config_idx, attn_module));
    }
    out
}

/// `derive_compress_ratios`. Dense = ratio>0 with `index_topk==0`; sparse =
/// `index_topk>0`. Both sorted and de-duplicated.
pub fn derive_compress_ratios(cfg: &AttrDict) -> (Vec<i64>, Vec<i64>) {
    let mut attn_module_list: Vec<AttrDict> = Vec::new();
    if let Some(list) = cfg.get_array("attn_module_list") {
        for v in list {
            attn_module_list.push(AttrDict::from_value(v.clone()));
        }
    }
    let n_layer = cfg.get_i64("num_hidden_layers").unwrap_or(0).max(0) as usize;
    let mut dense = Vec::new();
    let mut sparse = Vec::new();
    for (_, _, attn) in iter_runtime_attn_modules(&attn_module_list, n_layer) {
        let c = attn_cfg(attn);
        let ratio = c.get_i64("kv_compress_ratio", 0);
        let topk = c.get_i64("index_topk", 0);
        if topk > 0 {
            if !sparse.contains(&ratio) {
                sparse.push(ratio);
            }
        } else if ratio > 0 && !dense.contains(&ratio) {
            dense.push(ratio);
        }
    }
    dense.sort_unstable();
    sparse.sort_unstable();
    (dense, sparse)
}

/// `derive_main_kv_cache_num_per_channels`: FP4 main compressed KV shares one
/// scale per 16 values; MXFP8 main KV and SWA use one per 32.
pub fn derive_main_kv_cache_num_per_channels(cfg: &AttrDict, is_swa: bool) -> i64 {
    let use_fp4 = cfg.get_bool("use_fp4_sparse_kv").unwrap_or(false);
    if !is_swa && use_fp4 {
        16
    } else {
        32
    }
}

/// `ModelMetadata`.
#[derive(Clone, Debug, Default)]
pub struct ModelMetadata {
    pub hc_enabled: bool,
    pub hc_mult: i64,
    pub hc_shifted: bool,
    /// `kv_compress_ratio` per runtime attention layer.
    pub kv_compress_ratio_list: Vec<i64>,
    pub dense_compress_ratios: Vec<i64>,
    pub sparse_compress_ratios: Vec<i64>,
    pub topk_tokens: Vec<i64>,
    pub is_sparse: Vec<bool>,
    pub has_packed_kv_list: Vec<bool>,
    pub use_swa_list: Vec<bool>,
    pub indexer_use_fp4: bool,
    pub use_fp4_sparse_kv: bool,
    pub index_attn_num_heads: Vec<i64>,
    pub index_attn_head_dim: Vec<i64>,
    pub indexer_use_kproj_list: Vec<bool>,
    pub shared_layer_metadata: SharedLayerMetadata,
    pub fp8_attn: bool,
    pub n_prefill_layer: i64,
    pub window_size: i64,
    pub q_head_dim: i64,
    pub v_head_dim: i64,
    pub o_head_dim: i64,
    pub n_wv_group: i64,
    pub n_embed: i64,
    pub n_layer: i64,
    pub n_head: i64,
    pub q_lora_rank: i64,
    pub yoco_enabled: bool,
    pub kv_lora_rank: Option<i64>,
    pub n_routed_experts: i64,
    pub fp8_mlp: bool,
    pub moe_top_k: i64,
    pub n_shared_experts: i64,
    pub vocab_size: i64,
    pub moe_intermediate_size: i64,
    pub engram_cfg: AttrDict,
    pub engram_fp8_proj: bool,
    pub is_vl: bool,
    pub aligner_downsample_ratio: i64,
    /// `input_metadata_class`: `InputMetadataV4` or `InputMetadataV4VL`.
    pub is_vl_input_metadata: bool,
}

/// `InputMetadata` implementation kind (`get_input_metadata_class_and_prepare_inputs_func`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputMetadataKind {
    V4,
    V4Vl,
}

impl ModelMetadata {
    /// `ModelMetadata.__init__`. Returns `Err` where Python raises.
    ///
    /// Fields absent from `cfg` fall back to the Python defaults. The Python
    /// assertion `moe is not None` is kept: the supported models are MoE-only.
    pub fn new(cfg: &AttrDict) -> Result<Self, String> {
        let mut config_attn_list: Vec<AttrDict> = Vec::new();
        if let Some(list) = cfg.get_array("attn_module_list") {
            for v in list {
                config_attn_list.push(AttrDict::from_value(v.clone()));
            }
        }
        let n_layer_cfg = cfg.get_i64("num_hidden_layers").unwrap_or(0).max(0) as usize;
        let attn_list: Vec<&AttrDict> = iter_runtime_attn_modules(&config_attn_list, n_layer_cfg)
            .into_iter()
            .map(|(_, _, a)| a)
            .collect();

        let mut kv_compress_ratio_list = Vec::with_capacity(attn_list.len());
        for attn in &attn_list {
            kv_compress_ratio_list.push(attn_cfg(attn).get_i64("kv_compress_ratio", 0));
        }
        if !kv_compress_ratio_list
            .iter()
            .all(|r| matches!(r, 0 | 1 | 2))
        {
            return Err(
                "Only C1/C2 compression is supported; C4 and C128 have been removed".to_string(),
            );
        }
        for attn in &attn_list {
            if attn_cfg(attn).get_bool("compress_overlap", false) {
                return Err("Compression overlap is no longer supported".to_string());
            }
        }
        let use_ape = cfg.get_bool("use_ape").unwrap_or(true);
        if kv_compress_ratio_list.iter().any(|&r| r != 0) && use_ape {
            return Err(
                "Compression APE is no longer supported; use an APE-free checkpoint".to_string(),
            );
        }

        let (dense_compress_ratios, sparse_compress_ratios) = derive_compress_ratios(cfg);

        let mut topk_tokens = Vec::with_capacity(attn_list.len());
        let mut is_sparse = Vec::with_capacity(attn_list.len());
        let mut has_packed_kv_list = Vec::with_capacity(attn_list.len());
        let mut use_swa_list = Vec::with_capacity(attn_list.len());
        let mut index_attn_num_heads = Vec::with_capacity(attn_list.len());
        let mut index_attn_head_dim = Vec::with_capacity(attn_list.len());
        let mut indexer_use_kproj_list = Vec::with_capacity(attn_list.len());
        for attn in &attn_list {
            let c = attn_cfg(attn);
            topk_tokens.push(c.get_i64("index_topk", 0));
            is_sparse.push(c.get_i64("index_topk", 0) > 0);
            has_packed_kv_list.push(c.get_i64("n_packed_heads", 0) > 0);
            use_swa_list.push(c.get_bool("use_swa", true));
            match c.get_obj("attn_index") {
                Some(index_cfg) => {
                    let ic = AttnCfg(index_cfg);
                    index_attn_num_heads.push(ic.get_i64("index_n_heads", 0));
                    index_attn_head_dim.push(ic.get_i64("index_head_dim", 0));
                    indexer_use_kproj_list.push(ic.get_bool("use_kproj", false));
                }
                None => {
                    index_attn_num_heads.push(0);
                    index_attn_head_dim.push(0);
                    indexer_use_kproj_list.push(false);
                }
            }
        }
        let mut heads: Vec<i64> = index_attn_num_heads
            .iter()
            .copied()
            .filter(|&h| h > 0)
            .collect();
        heads.sort_unstable();
        heads.dedup();
        if heads.len() > 1 {
            return Err(format!(
                "index_attn_num_heads not globally unique: {heads:?}"
            ));
        }

        let n = attn_list.len();
        let shared_layer_metadata = SharedLayerMetadata {
            index_candidate_blocks: vec![0; n],
            index_candidate_block_size: vec![0; n],
            is_kv_source_list: vec![true; n],
            is_index_source_list: vec![true; n],
            is_index_k_source_list: vec![true; n],
        };

        let n_layer = cfg.get_i64("num_hidden_layers").unwrap_or(0);
        let n_prefill_layer = cfg.get_i64("n_prefill_layer").unwrap_or(n_layer);
        let yoco_enabled = n_prefill_layer < n_layer;
        let yoco_mode = crate::environ::Envs::dragha_engine_yoco_prefill_truncation_mode();
        if yoco_mode != crate::environ::YocoPrefillTruncationMode::Off {
            if !yoco_enabled || n_prefill_layer <= 0 {
                return Err(
                    "YoCo prefill truncation requires a model with YoCo consumer layers"
                        .to_string(),
                );
            }
            if crate::environ::Envs::dragha_engine_yoco_prefill_keep_tokens() <= 0 {
                return Err(
                    "DRAGHAENGINE_YOCO_PREFILL_KEEP_TOKENS must be > 0 with truncation".to_string(),
                );
            }
        }
        let window_size = match cfg.get("window_size") {
            Some(Value::Array(a)) => a.first().and_then(Value::as_i64).unwrap_or(-1),
            Some(v) => v.as_i64().unwrap_or(-1),
            None => -1,
        };

        let moe = cfg
            .get_object("moe")
            .ok_or_else(|| "only MoE models are supported (V4.1)".to_string())?;
        let moe_cfg = AttrDict::from_value(Value::Object(moe.clone()));

        let engram_cfg = AttrDict::from_value(
            cfg.get("engram")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new())),
        );
        let engram_fp8_proj = engram_cfg.get_bool("fp8_proj").unwrap_or(false);
        let engram_enabled = !engram_cfg.is_empty();
        if engram_enabled
            && !engram_cfg
                .get_bool("enable_tokenizer_compression")
                .unwrap_or(false)
        {
            return Err("engram requires engram_cfg.enable_tokenizer_compression=True".to_string());
        }

        let is_vl = cfg.contains_key("vision") && cfg.contains_key("aligner");
        let aligner_downsample_ratio = if is_vl {
            cfg.get_object("aligner")
                .and_then(|a| a.get("downsample_ratio"))
                .and_then(Value::as_i64)
                .unwrap_or(0)
        } else {
            0
        };

        Ok(ModelMetadata {
            hc_enabled: cfg.get_bool("hc_enabled").unwrap_or(false),
            hc_mult: cfg.get_i64("hc_mult").unwrap_or(1),
            hc_shifted: cfg.get_bool("hc_shifted").unwrap_or(false),
            kv_compress_ratio_list,
            dense_compress_ratios,
            sparse_compress_ratios,
            topk_tokens,
            is_sparse,
            has_packed_kv_list,
            use_swa_list,
            indexer_use_fp4: true,
            use_fp4_sparse_kv: cfg.get_bool("use_fp4_sparse_kv").unwrap_or(false),
            index_attn_num_heads,
            index_attn_head_dim,
            indexer_use_kproj_list,
            shared_layer_metadata,
            fp8_attn: cfg.get_bool("fp8_attn").unwrap_or(false),
            n_prefill_layer,
            window_size,
            q_head_dim: cfg.get_i64("head_dim").unwrap_or(0),
            v_head_dim: cfg.get_i64("head_dim").unwrap_or(0),
            o_head_dim: cfg.get_i64("o_lora_rank").unwrap_or(0),
            n_wv_group: cfg.get_i64("o_groups").unwrap_or(0),
            n_embed: cfg.get_i64("hidden_size").unwrap_or(0),
            n_layer,
            n_head: cfg.get_i64("num_attention_heads").unwrap_or(0),
            q_lora_rank: cfg.get_i64("q_lora_rank").unwrap_or(0),
            yoco_enabled,
            kv_lora_rank: cfg.get_i64("kv_lora_rank"),
            n_routed_experts: moe_cfg.get_i64("n_routed_experts").unwrap_or(0),
            fp8_mlp: cfg.get_bool("fp8_mlp").unwrap_or(false),
            moe_top_k: moe_cfg.get_i64("num_experts_per_tok").unwrap_or(0),
            n_shared_experts: moe_cfg.get_i64("n_shared_experts").unwrap_or(0),
            vocab_size: cfg.get_i64("vocab_size").unwrap_or(0),
            moe_intermediate_size: moe_cfg.get_i64("moe_intermediate_size").unwrap_or(0),
            engram_cfg,
            engram_fp8_proj,
            is_vl,
            aligner_downsample_ratio,
            is_vl_input_metadata: is_vl,
        })
    }

    /// `engram_enabled`.
    pub fn engram_enabled(&self) -> bool {
        !self.engram_cfg.is_empty()
    }

    /// `ngram_pad_id`. The compressed pad token is a tokenizer constant in the
    /// original (`CompressedTokenizer.compressed_pad_token`); the CPU port uses
    /// `engram.compressed_pad_token` when present, else 0.
    pub fn ngram_pad_id(&self) -> i32 {
        self.engram_cfg.get_i64("compressed_pad_token").unwrap_or(0) as i32
    }

    /// `resolved_tokens_per_block`.
    pub fn resolved_tokens_per_block(&self) -> i64 {
        128
    }

    /// `kvcache_align_to`: MXFP8 / sparse FP4 cache requires 128-byte blocks.
    pub fn kvcache_align_to(&self) -> i64 {
        128
    }

    /// `get_input_metadata_class_and_prepare_inputs_func`: the input-metadata
    /// implementation kind. `prepare_decode_v4_zos` is selected by
    /// `DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING` inside
    /// [`InputMetadataV4::build`] via `metadata_zos`.
    pub fn input_metadata_kind(&self) -> InputMetadataKind {
        if self.is_vl_input_metadata {
            InputMetadataKind::V4Vl
        } else {
            InputMetadataKind::V4
        }
    }

    /// `FlopsMetadata` view for `FlopsEstimator` construction.
    pub fn to_flops_metadata(&self) -> FlopsMetadata {
        FlopsMetadata {
            n_layer: self.n_layer as i32,
            n_prefill_layer: self.n_prefill_layer as i32,
            n_embed: self.n_embed as i32,
            vocab_size: self.vocab_size as i32,
            n_head: self.n_head as i32,
            q_lora_rank: self.q_lora_rank as i32,
            q_head_dim: self.q_head_dim as i32,
            o_head_dim: self.o_head_dim as i32,
            n_wv_group: self.n_wv_group as i32,
            fp8_mlp: self.fp8_mlp,
            moe_intermediate_size: self.moe_intermediate_size as i32,
            moe_top_k: self.moe_top_k as i32,
            n_shared_experts: self.n_shared_experts as i32,
            n_routed_experts: self.n_routed_experts as i32,
            hc_enabled: self.hc_enabled,
            hc_mult: self.hc_mult as i32,
            hc_shifted: self.hc_shifted,
            engram_cfg: FlopsEngramCfg::default(),
            engram_fp8_proj: self.engram_fp8_proj,
            fp8_attn: self.fp8_attn,
            indexer_use_fp4: self.indexer_use_fp4,
            window_size: self.window_size as i32,
            kv_compress_ratio_list: self
                .kv_compress_ratio_list
                .iter()
                .map(|&v| v as i32)
                .collect(),
            topk_tokens: self.topk_tokens.iter().map(|&v| v as i32).collect(),
            index_attn_num_heads: self
                .index_attn_num_heads
                .iter()
                .map(|&v| v as i32)
                .collect(),
            index_attn_head_dim: self.index_attn_head_dim.iter().map(|&v| v as i32).collect(),
            has_packed_kv_list: self.has_packed_kv_list.clone(),
            use_swa_list: self.use_swa_list.clone(),
            indexer_use_kproj_list: self.indexer_use_kproj_list.clone(),
            shared_layer_metadata: self.shared_layer_metadata.clone(),
        }
    }

    /// `prepare_inputmetadata_dict`. Builds the typed CPU input metadata; the
    /// Python version fills an `out_dict` of device buffers instead.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_inputmetadata_dict(
        &self,
        block_size: usize,
        seq_metadata_list: &[crate::engine::sequence::SequenceMetadata],
        max_num_blocks: usize,
        window_size: i64,
        swa_block_size: i64,
    ) -> InputMetadata {
        let base = InputMetadataV4::build_with_engram_width(
            block_size,
            seq_metadata_list,
            self.engram_enabled(),
            self.ngram_pad_id(),
            self.engram_cfg
                .get_i64("max_ngram_size")
                .or_else(|| self.engram_cfg.get_i64("engram_max_ngram_size"))
                .unwrap_or(0)
                .max(0) as usize,
            max_num_blocks,
            window_size,
            swa_block_size,
        );
        if self.is_vl_input_metadata {
            InputMetadata::V4Vl(InputMetadataV4VL {
                base,
                pixel_values: Vec::new(),
                image_sizes: Vec::new(),
                aligner_downsample_ratio: self.aligner_downsample_ratio,
            })
        } else {
            InputMetadata::V4(base)
        }
    }
}

/// Flattened CPU input metadata (`InputMetadataV4`).
///
/// Field names follow the varlen layout used by the native preparation code:
/// query-major `[total_q]` buffers plus per-request `[num_reqs]` buffers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputMetadataV4 {
    pub is_prompt: bool,
    pub num_reqs: usize,
    pub total_q: usize,
    pub max_seqlen_q: usize,
    pub max_seqlen_k: usize,
    /// `[total_q]` query token ids.
    pub input_ids: Vec<i32>,
    /// `[total_q]` absolute positions.
    pub positions: Vec<i32>,
    /// `[num_reqs]` query length of each request.
    pub seq_lens_q: Vec<i32>,
    /// `[num_reqs]` key/value length (positions covered) of each request.
    pub seq_lens_k: Vec<i32>,
    /// `[num_reqs + 1]` exclusive prefix sum of `seq_lens_q`.
    pub query_start_loc: Vec<i32>,
    /// `[num_reqs, max_num_blocks]`, zero padded.
    pub block_tables: Vec<i32>,
    pub max_num_blocks: usize,
    /// `[num_reqs]` same as `seq_lens_k` (paged attention context).
    pub context_lens: Vec<i32>,
    /// `[total_q]` paged KV slot of each query token.
    pub slot_mapping: Vec<i64>,
    /// `[num_reqs]` state-cache slot, `-1` when the model has no state cache.
    pub state_ids: Vec<i64>,
    /// `[num_reqs]` SWA valid start for chunked prefill.
    pub swa_valid_starts: Vec<i32>,
    /// `[num_reqs]` structured-output ledger status.
    pub so_status: Vec<i32>,
    /// `[num_reqs]` engram n-gram ids (`0` when engram is disabled).
    pub ngram_ids: Vec<i64>,
    /// `[total_q, ngram_row_size]` flattened lookback n-gram compressed ids.
    pub ngram_token_ids: Option<Vec<i32>>,
    /// Width of each row in `ngram_token_ids` (`max_ngram_size`).
    pub ngram_row_size: usize,
    /// Optional `[total_q]` per-token multimodal bypass mask (`true` on image tokens).
    pub images_seq_mask: Option<Vec<bool>>,
}

impl InputMetadataV4 {
    /// `prepare_prompt_v4` / `prepare_decode_v4` CPU port.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        block_size: usize,
        seq_metadata_list: &[crate::engine::sequence::SequenceMetadata],
        engram_enabled: bool,
        engram_pad_id: i32,
        max_num_blocks: usize,
        window_size: i64,
        swa_block_size: i64,
    ) -> InputMetadataV4 {
        Self::build_with_engram_width(
            block_size,
            seq_metadata_list,
            engram_enabled,
            engram_pad_id,
            if engram_enabled { 3 } else { 0 },
            max_num_blocks,
            window_size,
            swa_block_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_engram_width(
        block_size: usize,
        seq_metadata_list: &[crate::engine::sequence::SequenceMetadata],
        engram_enabled: bool,
        engram_pad_id: i32,
        max_ngram_size: usize,
        max_num_blocks: usize,
        window_size: i64,
        swa_block_size: i64,
    ) -> InputMetadataV4 {
        assert!(
            !seq_metadata_list.is_empty(),
            "input metadata needs >= 1 req"
        );
        // Mixed prefill+decode steps carry both row kinds; the batch counts
        // as prompt whenever any scheduled sequence is prompting.
        let is_prompt = seq_metadata_list.iter().any(|s| s.is_prompt);
        let num_reqs = seq_metadata_list.len();

        let mut input_ids = Vec::new();
        let mut positions = Vec::new();
        let mut seq_lens_q = Vec::with_capacity(num_reqs);
        let mut seq_lens_k = Vec::with_capacity(num_reqs);
        let mut query_start_loc = Vec::with_capacity(num_reqs + 1);
        let mut block_tables = vec![0i32; num_reqs * max_num_blocks];
        let mut context_lens = Vec::with_capacity(num_reqs);
        let mut slot_mapping = Vec::new();
        let mut state_ids = Vec::with_capacity(num_reqs);
        let mut swa_valid_starts = Vec::with_capacity(num_reqs);
        let mut so_status = Vec::with_capacity(num_reqs);
        let mut ngram_ids = Vec::with_capacity(num_reqs);
        let ngram_row_size = if engram_enabled {
            max_ngram_size.max(2)
        } else {
            0
        };
        let mut ngram_token_ids = if ngram_row_size > 0 {
            Some(Vec::new())
        } else {
            None
        };
        let mut images_seq_mask = Vec::new();
        let mut any_image_mask = false;

        let mut total_q = 0usize;
        let mut max_seqlen_q = 0usize;
        let mut max_seqlen_k = 0usize;
        query_start_loc.push(0);

        for (i, seq) in seq_metadata_list.iter().enumerate() {
            let (q_len, k_len) = (seq.seqlen_q, seq.seqlen_k);
            assert!(q_len > 0, "seqlen_q must be positive for req {i}");
            assert!(
                k_len >= q_len,
                "seqlens_k ({k_len}) must cover seqlens_q ({q_len}) for req {i}"
            );
            seq_lens_q.push(q_len as i32);
            seq_lens_k.push(k_len as i32);
            context_lens.push(k_len as i32);
            max_seqlen_q = max_seqlen_q.max(q_len);
            max_seqlen_k = max_seqlen_k.max(k_len);

            let tokens = seq.seq_data.get_token_ids();
            let prompt_len = seq.seq_data.get_prompt_len();
            assert!(
                k_len <= tokens.len().max(prompt_len),
                "seqlen_k ({k_len}) exceeds available tokens ({}; prompt_len={prompt_len}, req={}, is_prompt={is_prompt})",
                tokens.len().max(prompt_len),
                seq.request_id
            );
            let chunk_start = k_len - q_len;
            for pos in chunk_start..k_len {
                let token_id = if pos < tokens.len() {
                    tokens[pos]
                } else {
                    // Chunked prefill of the very last position before any output
                    // token exists: the scheduler guarantees this is a decode row.
                    -1
                };
                input_ids.push(token_id);
                positions.push(pos as i32);
                if block_size > 0 {
                    let block_idx = pos / block_size;
                    let slot = *seq.block_table.get(block_idx).unwrap_or_else(|| {
                        panic!(
                            "block_table too short for position {pos}: req={} blocks={}",
                            seq.request_id,
                            seq.block_table.len()
                        )
                    });
                    slot_mapping.push((slot * block_size + pos % block_size) as i64);
                }
                let is_img = token_id < 0
                    || seq
                        .compressed_seq_data
                        .token_ids
                        .get(pos)
                        .is_some_and(|&t| t < 0);
                if is_img {
                    any_image_mask = true;
                }
                images_seq_mask.push(is_img);
                if let Some(ref mut rows_buf) = ngram_token_ids {
                    let compressed = &seq.compressed_seq_data.token_ids;
                    let mut hit_image = false;
                    for r in 0..ngram_row_size {
                        if hit_image || pos < r {
                            rows_buf.push(engram_pad_id);
                            continue;
                        }
                        let src_pos = pos - r;
                        let val = compressed.get(src_pos).copied().unwrap_or(engram_pad_id);
                        if val < 0 {
                            hit_image = true;
                            rows_buf.push(if r == 0 { val } else { engram_pad_id });
                        } else {
                            rows_buf.push(val);
                        }
                    }
                }
            }
            let table = &seq.block_table;
            for (b, &block) in table.iter().take(max_num_blocks).enumerate() {
                block_tables[i * max_num_blocks + b] = block as i32;
            }
            state_ids.push(seq.state_id);
            swa_valid_starts.push(seq.swa_valid_start as i32);
            so_status.push(seq.so_status);
            if engram_enabled {
                // `prepare_prompt_v4` maps prompt n-grams through the compressed
                // tokenizer; the CPU port keeps the compressed pad for out-of-range
                // positions and the compressed id otherwise.
                ngram_ids.push(if chunk_start < seq.compressed_seq_data.token_ids.len() {
                    seq.compressed_seq_data.token_ids[chunk_start] as i64
                } else {
                    engram_pad_id as i64
                });
            }
            total_q += q_len;
            query_start_loc.push(total_q as i32);
        }

        let _ = (window_size, swa_block_size);

        InputMetadataV4 {
            is_prompt,
            num_reqs,
            total_q,
            max_seqlen_q,
            max_seqlen_k,
            input_ids,
            positions,
            seq_lens_q,
            seq_lens_k,
            query_start_loc,
            block_tables,
            max_num_blocks,
            context_lens,
            slot_mapping,
            state_ids,
            swa_valid_starts,
            so_status,
            ngram_ids,
            ngram_token_ids,
            ngram_row_size,
            images_seq_mask: if any_image_mask {
                Some(images_seq_mask)
            } else {
                None
            },
        }
    }

    /// `narrow(num_reqs)` / CUDA-graph bucket cut.
    pub fn cut(&self, num_reqs: usize) -> InputMetadataV4 {
        assert!(
            num_reqs <= self.num_reqs,
            "cut out of range: {num_reqs} > {}",
            self.num_reqs
        );
        let total_q: usize = self.seq_lens_q[..num_reqs]
            .iter()
            .map(|&v| v as usize)
            .sum();
        let mut query_start_loc = Vec::with_capacity(num_reqs + 1);
        query_start_loc.push(0);
        let mut acc = 0i32;
        for &q in &self.seq_lens_q[..num_reqs] {
            acc += q;
            query_start_loc.push(acc);
        }
        let mut cut = InputMetadataV4 {
            is_prompt: self.is_prompt,
            num_reqs,
            total_q,
            max_seqlen_q: self.seq_lens_q[..num_reqs]
                .iter()
                .copied()
                .max()
                .unwrap_or(0) as usize,
            max_seqlen_k: self.seq_lens_k[..num_reqs]
                .iter()
                .copied()
                .max()
                .unwrap_or(0) as usize,
            input_ids: self.input_ids[..total_q].to_vec(),
            positions: self.positions[..total_q].to_vec(),
            seq_lens_q: self.seq_lens_q[..num_reqs].to_vec(),
            seq_lens_k: self.seq_lens_k[..num_reqs].to_vec(),
            query_start_loc,
            block_tables: self.block_tables[..num_reqs * self.max_num_blocks].to_vec(),
            max_num_blocks: self.max_num_blocks,
            context_lens: self.context_lens[..num_reqs].to_vec(),
            slot_mapping: self.slot_mapping[..total_q].to_vec(),
            state_ids: self.state_ids[..num_reqs].to_vec(),
            swa_valid_starts: self.swa_valid_starts[..num_reqs].to_vec(),
            so_status: self.so_status[..num_reqs].to_vec(),
            ngram_ids: self.ngram_ids[..num_reqs.min(self.ngram_ids.len())].to_vec(),
            ngram_token_ids: self.ngram_token_ids.as_ref().map(|v| {
                let take = total_q.saturating_mul(self.ngram_row_size).min(v.len());
                v[..take].to_vec()
            }),
            ngram_row_size: self.ngram_row_size,
            images_seq_mask: self
                .images_seq_mask
                .as_ref()
                .map(|m| m[..total_q.min(m.len())].to_vec()),
        };
        if cut.max_num_blocks == 0 {
            cut.block_tables.clear();
        }
        cut
    }

    /// `recursive_fn(lambda x: x.cuda(non_blocking=True))`.
    /// FIXME(gpu): there is no device; the CPU buffers are cloned as-is.
    pub fn to_device(&self) -> InputMetadataV4 {
        self.clone()
    }

    /// Request row's block table (padded).
    pub fn block_table(&self, req: usize) -> &[i32] {
        &self.block_tables[req * self.max_num_blocks..(req + 1) * self.max_num_blocks]
    }
}

/// `InputMetadataV4VL`: VL models add vision tensors to the text metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputMetadataV4VL {
    pub base: InputMetadataV4,
    /// `[num_patches, hidden]` pixel values.
    pub pixel_values: Vec<f32>,
    /// `[num_images, 2]`.
    pub image_sizes: Vec<(i32, i32)>,
    pub aligner_downsample_ratio: i64,
}

/// `InputMetadata` (class union).
#[derive(Clone, Debug, PartialEq)]
pub enum InputMetadata {
    V4(InputMetadataV4),
    V4Vl(InputMetadataV4VL),
}

impl InputMetadata {
    pub fn as_v4(&self) -> &InputMetadataV4 {
        match self {
            InputMetadata::V4(v) => v,
            InputMetadata::V4Vl(v) => &v.base,
        }
    }
    pub fn as_v4_mut(&mut self) -> &mut InputMetadataV4 {
        match self {
            InputMetadata::V4(v) => v,
            InputMetadata::V4Vl(v) => &mut v.base,
        }
    }
    pub fn is_prompt(&self) -> bool {
        self.as_v4().is_prompt
    }
    pub fn num_reqs(&self) -> usize {
        self.as_v4().num_reqs
    }
    pub fn set_num_reqs(&mut self, value: usize) {
        self.as_v4_mut().num_reqs = value;
    }
    /// `recursive_fn(|x| x.cuda(non_blocking=True))` / `recursive_fn(_cut)`.
    pub fn cut(&self, num_reqs: usize) -> InputMetadata {
        match self {
            InputMetadata::V4(v) => InputMetadata::V4(v.cut(num_reqs)),
            InputMetadata::V4Vl(v) => InputMetadata::V4Vl(InputMetadataV4VL {
                base: v.base.cut(num_reqs),
                ..v.clone()
            }),
        }
    }

    /// `recursive_fn(|x| x.cuda(non_blocking=True))`.
    /// FIXME(gpu): there is no device; the CPU buffers are cloned as-is.
    pub fn to_device(&self) -> InputMetadata {
        self.clone()
    }
}

impl Default for InputMetadata {
    fn default() -> Self {
        InputMetadata::V4(InputMetadataV4::default())
    }
}

/// Held prompt-logprob buffer (`PromptLogprobs` rows are per request).
pub type PromptLogprobsRows = Vec<Option<PromptLogprobs>>;

#[cfg(test)]
pub mod test_support {
    //! Minimal model config shared by the port's unit/integration tests.
    use serde_json::{json, Value};

    use crate::attrdict::AttrDict;

    /// A V4-ish MoE config with `n_layer` dense (ratio 0) attention layers.
    pub fn default_cfg(vocab_size: usize, n_layer: usize) -> AttrDict {
        let mut attn_module_list: Vec<Value> = (0..n_layer)
            .map(|_| json!({"cfg": {"kv_compress_ratio": 0, "sink_mode": "", "index_topk": 0}}))
            .collect();
        // The lm-head entry sits at index `num_hidden_layers`; it is skipped.
        attn_module_list.push(json!({}));
        AttrDict::from_value(json!({
            "vocab_size": vocab_size,
            "num_hidden_layers": n_layer,
            "num_attention_heads": 4,
            "head_dim": 8,
            "hidden_size": 32,
            "q_lora_rank": 16,
            "o_lora_rank": 8,
            "o_groups": 1,
            // 504 + 8 == 512 elements, the V41 KV layout requirement.
            "kv_lora_rank": 504,
            "qk_rope_head_dim": 8,
            "window_size": [-1, -1],
            "use_fp4_sparse_kv": false,
            "attn_module_list": attn_module_list,
            "moe": {
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
                "moe_intermediate_size": 16
            }
        }))
    }

    /// Config with one SWA layer, as used by cache-engine tests.
    pub fn swa_cfg(vocab_size: usize, n_layer: usize, window_size: i64) -> AttrDict {
        let mut cfg = default_cfg(vocab_size, n_layer);
        let list = (0..n_layer)
            .map(|i| {
                json!({"cfg": {
                    "kv_compress_ratio": 0,
                    "sink_mode": if i == 0 { "swa" } else { "" },
                    "index_topk": 0
                }})
            })
            .chain(std::iter::once(json!({})))
            .collect::<Vec<_>>();
        cfg.set("attn_module_list", Value::Array(list));
        cfg.set("window_size", json!([window_size, window_size]));
        cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sequence::{SequenceData, SequenceMetadata};
    use crate::sampling_params::SamplingParams;

    fn seq_meta(
        seq_id: i64,
        prompt: Vec<i32>,
        seqlen_q: usize,
        seqlen_k: usize,
    ) -> SequenceMetadata {
        SequenceMetadata {
            request_id: seq_id.to_string(),
            seq_id,
            is_placeholder: false,
            seq_data: SequenceData::new(prompt),
            compressed_seq_data: SequenceData::default(),
            prompt_tokens: None,
            block_table: vec![1, 2],
            multi_modal_data: None,
            sampling_params: SamplingParams::new(),
            sampling: SamplingParams::new().sampling_scalars(),
            is_prompt: true,
            seqlen_q,
            seqlen_k,
            golden_token: None,
            swa_valid_start: 0,
            state_id: -1,
            last_output_token: -1,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            mtp_draft_tokens: Vec::new(),
            so_status: 0,
            so_matcher: None,
            prompt_logprobs: None,
        }
    }

    #[test]
    fn metadata_defaults_match_config() {
        let cfg = test_support::default_cfg(64, 4);
        let md = ModelMetadata::new(&cfg).unwrap();
        assert_eq!(md.vocab_size, 64);
        assert_eq!(md.n_layer, 4);
        assert_eq!(md.kv_compress_ratio_list, vec![0, 0, 0, 0]);
        assert_eq!(md.n_routed_experts, 4);
        assert_eq!(md.moe_top_k, 2);
        assert!(!md.yoco_enabled);
        assert!(!md.engram_enabled());
        assert_eq!(md.kvcache_align_to(), 128);
        assert_eq!(md.input_metadata_kind(), InputMetadataKind::V4);
    }

    #[test]
    fn iter_attn_modules_skips_lm_head() {
        let cfg = test_support::default_cfg(16, 3);
        let list: Vec<AttrDict> = cfg
            .get_array("attn_module_list")
            .unwrap()
            .iter()
            .map(|v| AttrDict::from_value(v.clone()))
            .collect();
        let modules = iter_runtime_attn_modules(&list, 3);
        assert_eq!(modules.len(), 3);
        assert_eq!(
            modules.iter().map(|m| m.0).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn compression_config_is_rejected() {
        let mut cfg = test_support::default_cfg(16, 1);
        let list = vec![
            serde_json::json!({"cfg": {"kv_compress_ratio": 1, "index_topk": 0}}),
            serde_json::json!({}),
        ];
        cfg.set("attn_module_list", Value::Array(list));
        let err = ModelMetadata::new(&cfg).unwrap_err();
        assert!(err.contains("APE-free"), "{err}");
    }

    #[test]
    fn input_metadata_slots_and_cut() {
        let a = seq_meta(0, vec![10, 11, 12, 13], 2, 4);
        let b = seq_meta(1, vec![20, 21], 2, 2);
        let md = InputMetadataV4::build(2, &[a, b], false, 0, 4, -1, 0);
        assert_eq!(md.num_reqs, 2);
        assert_eq!(md.total_q, 4);
        assert_eq!(md.input_ids, vec![12, 13, 20, 21]);
        assert_eq!(md.positions, vec![2, 3, 0, 1]);
        // pos 2 -> block_table[1]=2 -> slot 2*2 + 0 = 4; pos 3 -> 5.
        assert_eq!(md.slot_mapping, vec![4, 5, 2, 3]);
        assert_eq!(md.query_start_loc, vec![0, 2, 4]);
        // Both fixtures use block_table [1, 2]; row 1 is the second padded row.
        assert_eq!(md.block_table(1), &[1, 2, 0, 0]);
        let cut = md.cut(1);
        assert_eq!(cut.total_q, 2);
        assert_eq!(cut.input_ids, vec![12, 13]);
        assert_eq!(cut.query_start_loc, vec![0, 2]);
    }

    #[test]
    fn vl_metadata_uses_vision_wrapper() {
        let mut cfg = test_support::default_cfg(16, 1);
        cfg.set("vision", serde_json::json!({}));
        cfg.set("aligner", serde_json::json!({"downsample_ratio": 4}));
        let md = ModelMetadata::new(&cfg).unwrap();
        assert_eq!(md.input_metadata_kind(), InputMetadataKind::V4Vl);
        assert_eq!(md.aligner_downsample_ratio, 4);
        let built =
            md.prepare_inputmetadata_dict(2, &[seq_meta(0, vec![1, 2], 2, 2)], 2, -1, 0);
        assert!(matches!(built, InputMetadata::V4Vl(_)));
        assert_eq!(built.as_v4().total_q, 2);
    }
}
