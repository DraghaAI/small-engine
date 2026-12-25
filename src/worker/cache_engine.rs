//! Hybrid cache engine for Qwen4 (Pool A paged QSA + Pool B fixed state slab)
//! with fallback support for synthetic V4 test configurations.
//!
//! Layout overview for Qwen4 Hybrid models:
//! - **Pool A (Paged QSA KV + Indexer K):** allocated across the `N_full`
//!   `full_attention` layers (`k_cache`, `v_cache`, `idx_k_cache`), with
//!   `block_size` divisible by `indexer_compress_ratio` (default 64).
//! - **Pool B (Fixed Hybrid Sequence State Slab):** 6 contiguous named slabs
//!   matching [`HybridStateGeometry`]:
//!   `gdn_ssm_state`, `gdn_conv_state`, `ple_conv_state`, `ple_token_ctx`,
//!   `qsa_idx_tail`, and `qsa_tail_len`.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::attrdict::AttrDict;
use crate::engine::arg_utils::CacheConfig;
use crate::environ::Envs;
use crate::hugging_face::config::qwen4_text_config_from_runtime;
use crate::model_executor::model_metadata_utils::{
    attn_cfg, derive_main_kv_cache_num_per_channels, iter_runtime_attn_modules, AttnCfg,
    ModelMetadata,
};
use crate::model_executor::models::qwen4::kv_cache::{
    HybridCacheGeometry, HybridStateGeometry, DEFAULT_BLOCK_SIZE,
};

/// Environment-derived sliding-window block size configuration (kept for
/// legacy input-metadata / runner compatibility).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvStoreSwaConfig {
    pub max_backtracking_tokens: i64,
    pub prefill_store_extra_state: bool,
    pub prefill_store_extra_size: i64,
}

impl Default for KvStoreSwaConfig {
    fn default() -> Self {
        Self {
            max_backtracking_tokens: 6,
            prefill_store_extra_state: false,
            prefill_store_extra_size: 128,
        }
    }
}

pub fn get_inference_swa_block_size(window_size: i64, cfg: &KvStoreSwaConfig) -> i64 {
    if window_size > 0 {
        window_size + cfg.max_backtracking_tokens
    } else {
        0
    }
}

pub fn get_kvstore_swa_block_size(window_size: i64, cfg: &KvStoreSwaConfig) -> i64 {
    let extra = if cfg.prefill_store_extra_state {
        cfg.prefill_store_extra_size
    } else {
        0
    };
    get_inference_swa_block_size(window_size, cfg) + extra
}

/// `KVSTORE_GRAIN`: only token counts that are multiples of 128 are persisted.
pub const KVSTORE_GRAIN: usize = 128;

/// `_align_to_multiple`: group by `denominator`, then align the group count to
/// `alignment` (plain byte alignment when `denominator == 1`).
pub fn align_to_multiple(numerator: usize, denominator: usize, alignment: usize) -> usize {
    let denominator = denominator.max(1);
    let alignment = alignment.max(1);
    let step = denominator * alignment;
    numerator.div_ceil(step) * alignment
}

/// `_state_bytes`: bytes of an fp32 `[num_state_token, 2, head_dim]` ring.
pub fn state_bytes(head_dim: usize, num_state_token: usize) -> usize {
    num_state_token * 2 * head_dim * std::mem::size_of::<f32>()
}

/// Derive packed token byte width from config dimensions (used only by non-Qwen4
/// synthetic test fixtures without `layer_types`).
fn generic_packed_token_bytes(dim: usize, per_n_cast: usize, use_fp4: bool) -> usize {
    let dim = dim.max(1);
    let sf_elem = per_n_cast.max(1);
    let sf_bytes = dim.div_ceil(sf_elem);
    if use_fp4 {
        dim.div_ceil(2) + sf_bytes
    } else {
        dim + sf_bytes
    }
}

/// Environment-derived [`KvStoreSwaConfig`].
pub fn kvstore_swa_config() -> KvStoreSwaConfig {
    KvStoreSwaConfig {
        max_backtracking_tokens: Envs::dragha_engine_max_backtracking_tokens(),
        prefill_store_extra_state: Envs::dragha_engine_prefill_store_extra_state(),
        prefill_store_extra_size: Envs::dragha_engine_prefill_store_extra_size(),
    }
}

/// `_get_from_attn_index_configs`: the candidate must agree across index layers
/// (`0` when no layer has `attn_index`).
pub fn get_from_attn_index_configs(
    cfg: &AttrDict,
    candidate_fn: impl Fn(AttnCfg<'_>) -> usize,
) -> usize {
    let mut attn_module_list: Vec<AttrDict> = Vec::new();
    if let Some(list) = cfg.get_array("attn_module_list") {
        for v in list {
            attn_module_list.push(AttrDict::from_value(v.clone()));
        }
    }
    let n_layer = cfg.get_i64("num_hidden_layers").unwrap_or(0).max(0) as usize;
    let mut result = 0usize;
    for (_, _, attn) in iter_runtime_attn_modules(&attn_module_list, n_layer) {
        if let Some(index_cfg) = attn_cfg(attn).get_obj("attn_index") {
            let candidate = candidate_fn(AttnCfg(index_cfg));
            assert!(
                result == 0 || result == candidate,
                "index layer configs disagree: {result} vs {candidate}"
            );
            result = candidate;
        }
    }
    result
}

/// `_get_qk_topk_bytes`: FP4 index KV bytes (two values per byte, one UE8M0
/// scale per 32 channels).
pub fn get_qk_topk_bytes(cfg: &AttrDict) -> usize {
    get_from_attn_index_configs(cfg, |ic| {
        let dim = ic.get_i64("index_head_dim", 0).max(0) as usize;
        dim / 2 + dim / 32
    })
}

/// `_get_qk_topk_head_dim`.
pub fn get_qk_topk_head_dim(cfg: &AttrDict) -> usize {
    get_from_attn_index_configs(cfg, |ic| ic.get_i64("index_head_dim", 0).max(0) as usize)
}

/// `_needs_compress_state`.
pub fn needs_compress_state(compress_ratio: i64) -> bool {
    compress_ratio > 1
}

/// `_needs_index_state`.
pub fn needs_index_state(attn_module: &AttrDict) -> bool {
    let c = attn_cfg(attn_module);
    if c.get_i64("index_topk", 0) <= 0 {
        return false;
    }
    match c.get_obj("attn_index") {
        None => true,
        Some(index_cfg) => !AttnCfg(index_cfg).get_bool("use_kproj", false),
    }
}

/// `get_inference_compress_block_size`: compression ring + rollback history.
pub fn get_inference_compress_block_size(compress_ratio: i64) -> usize {
    let backtracking = Envs::dragha_engine_max_backtracking_tokens().max(1);
    (compress_ratio + (backtracking - 1).max(0)) as usize
}

/// `clear_compress_block_size_cache`.
pub fn clear_compress_block_size_cache() {}

/// `_get_shared_mapped_layer_id`.
pub fn get_shared_mapped_layer_id(
    attn_module: &AttrDict,
    layer_id: usize,
    map_key: &str,
) -> Result<usize, String> {
    let c = attn_cfg(attn_module);
    let Some(shared) = c.get_obj("layer_info_shared_cfg") else {
        return Ok(layer_id);
    };
    let map = shared
        .get(map_key)
        .ok_or_else(|| format!("layer_info_shared_cfg exists but {map_key} is missing"))?;
    let mapped = map
        .as_object()
        .and_then(|m| m.get(&layer_id.to_string()))
        .and_then(Value::as_i64)
        .map(|v| v.max(0) as usize)
        .unwrap_or(layer_id);
    if mapped > layer_id {
        return Err(format!(
            "share may only reuse earlier layers: map_key={map_key}, layer_id={layer_id}, mapped={mapped}"
        ));
    }
    Ok(mapped)
}

/// `_get_kv_mapped_layer_id`.
pub fn get_kv_mapped_layer_id(attn_module: &AttrDict, layer_id: usize) -> Result<usize, String> {
    get_shared_mapped_layer_id(attn_module, layer_id, "layer_kv_map")
}

/// `_get_index_mapped_layer_id`: `layer_index_k_map` wins, else
/// `layer_index_module_map`.
pub fn get_index_mapped_layer_id(attn_module: &AttrDict, layer_id: usize) -> Result<usize, String> {
    let c = attn_cfg(attn_module);
    let map_key = match c.get_obj("layer_info_shared_cfg") {
        Some(shared) if shared.contains_key("layer_index_k_map") => "layer_index_k_map",
        _ => "layer_index_module_map",
    };
    get_shared_mapped_layer_id(attn_module, layer_id, map_key)
}

/// `_iter_owning_compress_state_layers`: `(attn_module, owns_main, owns_index)`.
pub fn iter_owning_compress_state_layers(
    attn_module_list: &[AttrDict],
    n_layer: usize,
) -> Vec<(AttrDict, bool, bool)> {
    let mut out = Vec::new();
    for (layer_id, _, attn) in iter_runtime_attn_modules(attn_module_list, n_layer) {
        let ratio = attn_cfg(attn).get_i64("kv_compress_ratio", 0);
        if needs_compress_state(ratio) {
            let owns_main = get_kv_mapped_layer_id(attn, layer_id).expect("share map") == layer_id;
            let owns_index = needs_index_state(attn)
                && get_index_mapped_layer_id(attn, layer_id).expect("share map") == layer_id;
            if owns_main || owns_index {
                out.push((attn.clone(), owns_main, owns_index));
            }
        }
    }
    out
}

/// `get_num_state_slots`.
pub fn get_num_state_slots(max_num_seqs: usize) -> usize {
    (max_num_seqs as f64 * Envs::dragha_engine_num_state_slots_ratio()) as usize + 1
}

// ---------------------------------------------------------------------------
// Views & Regions
// ---------------------------------------------------------------------------

/// Byte range of one paged cache tensor (`[rows, token_count, token_bytes]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheRegion {
    /// Byte offset inside the backing pool buffer (or inside one KV block in generic mode).
    pub offset: usize,
    /// Number of rows (`num_gpu_blocks`; or `num_state_slots` for legacy SWA ring).
    pub rows: usize,
    pub token_count: usize,
    pub token_bytes: usize,
}

impl CacheRegion {
    pub fn bytes_per_row(&self) -> usize {
        self.token_count * self.token_bytes
    }
    pub fn total_bytes(&self) -> usize {
        self.rows * self.bytes_per_row()
    }
}

/// Byte range of one fp32 state ring (`[rows, num_tokens, 2, head_dim]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateRegion {
    pub offset: usize,
    pub rows: usize,
    pub num_tokens: usize,
    pub head_dim: usize,
}

impl StateRegion {
    pub fn bytes_per_row(&self) -> usize {
        state_bytes(self.head_dim, self.num_tokens)
    }
    pub fn total_bytes(&self) -> usize {
        self.rows * self.bytes_per_row()
    }
}

/// Target cache tensor kind for Qwen4 QSA Pool A (`K / V / idx_k`) and
/// generic synthetic cache layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaCacheKind {
    /// QSA paged key cache (`k_cache`).
    Key,
    /// QSA paged value cache (`v_cache`).
    Value,
    /// QSA group-compressed indexer key cache (`idx_k_cache`).
    IndexKey,
    /// Generic synthetic compressed KV region (non-Qwen4 tests).
    Compressed,
    /// Generic synthetic SWA ring region (non-Qwen4 tests).
    SlidingWindow,
}

/// `KVCache`: per-layer cache views.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KVCache {
    /// QSA Pool A paged `k_cache` (`[num_blocks, block_size, num_kv_heads, head_dim]`).
    pub k_cache: Option<CacheRegion>,
    /// QSA Pool A paged `v_cache` (`[num_blocks, block_size, num_kv_heads, head_dim]`).
    pub v_cache: Option<CacheRegion>,
    /// QSA Pool A paged `idx_k_cache` (`[num_blocks, block_size / compress_ratio, idx_kv_heads, idx_head_dim]`).
    pub idx_k_cache: Option<CacheRegion>,
    /// 0-based index among QSA (`full_attention`) layers (`0..N_full`), if this layer is QSA.
    pub qsa_layer_idx: Option<usize>,
    /// 0-based index among GDN (`linear_attention`) layers (`0..N_gdn`), if this layer is GDN.
    pub gdn_layer_idx: Option<usize>,

    // Synthetic/generic V4 fallback views:
    pub ica_cache: Option<CacheRegion>,
    pub ica_owner_layer: Option<usize>,
    pub ica_state: Option<StateRegion>,
    pub ca_cache: Option<CacheRegion>,
    pub ca_owner_layer: Option<usize>,
    pub ca_state: Option<StateRegion>,
    pub swa_cache: Option<CacheRegion>,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// `math.lcm`.
pub fn lcm(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        0
    } else {
        a / gcd(a, b) * b
    }
}

/// `StateBlock`: state-slot byte layout for generic synthetic non-Qwen4 configs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StateBlock {
    pub swa_num_layer: usize,
    pub swa_block_size_kvstore: usize,
    pub swa_block_size_inference: usize,
    pub swa_bytes_per_layer_kvstore: usize,
    pub swa_bytes_per_layer_kvstore_pad: usize,
    pub swa_bytes_per_layer_inference: usize,
    pub swa_bytes_per_layer_inference_pad: usize,
    pub swa_total_bytes_kvstore_pad: usize,
    pub swa_total_bytes_inference_pad: usize,
    pub all_compress_block_size: BTreeMap<i64, usize>,
    pub compress_total_bytes_kvstore: usize,
    pub total_bytes_kvstore: usize,
    pub total_bytes_inference: usize,
    pub state_size_to_disk: usize,
}

impl StateBlock {
    /// `StateBlock.__init__` for generic non-Qwen4 configs.
    pub fn new(
        cfg: &AttrDict,
        attn_module_list: &[AttrDict],
        align_to: usize,
    ) -> Result<StateBlock, String> {
        let kv_lora_rank = cfg.get_i64("kv_lora_rank").unwrap_or(0).max(0) as usize;
        let rope_head_dim = cfg.get_i64("qk_rope_head_dim").unwrap_or(0).max(0) as usize;
        let head_dim = cfg.get_i64("head_dim").unwrap_or(0).max(0) as usize;
        let compress_dim = if kv_lora_rank + rope_head_dim > 0 {
            kv_lora_rank + rope_head_dim
        } else {
            head_dim.max(1)
        };
        let window_size = match cfg.get("window_size") {
            Some(Value::Array(a)) => a.first().and_then(Value::as_i64).unwrap_or(-1),
            Some(v) => v.as_i64().unwrap_or(-1),
            None => -1,
        };
        let qk_topk_head_dim = get_qk_topk_head_dim(cfg);
        let n_layer = cfg.get_i64("num_hidden_layers").unwrap_or(0).max(0) as usize;
        let runtime_attn_modules: Vec<&AttrDict> =
            iter_runtime_attn_modules(attn_module_list, n_layer)
                .into_iter()
                .map(|(_, _, a)| a)
                .collect();

        let swa_cfg = kvstore_swa_config();
        let swa_size_per_token = generic_packed_token_bytes(
            compress_dim,
            derive_main_kv_cache_num_per_channels(cfg, true).max(1) as usize,
            false,
        );

        let mut sb = StateBlock::default();
        sb.swa_num_layer = runtime_attn_modules
            .iter()
            .filter(|a| GPUCacheInterface::has_swa(a))
            .count();
        sb.swa_block_size_kvstore =
            get_kvstore_swa_block_size(window_size, &swa_cfg).max(0) as usize;
        sb.swa_block_size_inference =
            get_inference_swa_block_size(window_size, &swa_cfg).max(0) as usize;
        sb.swa_bytes_per_layer_kvstore = sb.swa_block_size_kvstore * swa_size_per_token;
        sb.swa_bytes_per_layer_kvstore_pad =
            align_to_multiple(sb.swa_bytes_per_layer_kvstore, 1, 32);
        sb.swa_bytes_per_layer_inference = sb.swa_block_size_inference * swa_size_per_token;
        sb.swa_bytes_per_layer_inference_pad =
            align_to_multiple(sb.swa_bytes_per_layer_inference, 1, 32);
        sb.swa_total_bytes_kvstore_pad = sb.swa_num_layer * sb.swa_bytes_per_layer_kvstore_pad;
        sb.swa_total_bytes_inference_pad = sb.swa_num_layer * sb.swa_bytes_per_layer_inference_pad;

        let mut ratios: Vec<i64> = Vec::new();
        for attn in &runtime_attn_modules {
            let ratio = attn_cfg(attn).get_i64("kv_compress_ratio", 0);
            if needs_compress_state(ratio) && !ratios.contains(&ratio) {
                ratios.push(ratio);
            }
        }
        for ratio in ratios {
            sb.all_compress_block_size
                .insert(ratio, get_inference_compress_block_size(ratio));
        }

        let mut compress_bytes = 0usize;
        for (attn, owns_main, owns_index) in
            iter_owning_compress_state_layers(attn_module_list, n_layer)
        {
            let ratio = attn_cfg(&attn).get_i64("kv_compress_ratio", 0);
            let num_tokens = *sb
                .all_compress_block_size
                .get(&ratio)
                .expect("compression ring size");
            if owns_index {
                compress_bytes += state_bytes(qk_topk_head_dim, num_tokens);
            }
            if owns_main {
                compress_bytes += state_bytes(compress_dim, num_tokens);
            }
        }
        sb.compress_total_bytes_kvstore = compress_bytes;

        let align_to = if sb.swa_num_layer > 0 {
            lcm(32, swa_size_per_token)
        } else {
            align_to.max(1)
        };
        sb.total_bytes_kvstore =
            align_to_multiple(sb.swa_total_bytes_kvstore_pad + compress_bytes, 1, align_to);
        sb.total_bytes_inference = align_to_multiple(
            sb.swa_total_bytes_inference_pad + compress_bytes,
            1,
            align_to,
        );
        sb.state_size_to_disk = sb.swa_total_bytes_inference_pad;
        Ok(sb)
    }
}

/// `KVCacheManager`: assigns every attention layer its KV/state byte ranges.
/// Supports both Qwen4 hybrid layers and generic/synthetic attention layers
/// (including full-attention layers without compression).
#[derive(Clone, Debug)]
pub struct KVCacheManager {
    pub cfg: AttrDict,
    pub align_to: usize,
    pub qk_topk_bytes: usize,
    pub qk_topk_head_dim: usize,
    pub compress_dim: usize,
    pub bytes_per_token: usize,
    pub full_attn_kv_bytes_per_token: usize,
    pub state_block: StateBlock,
    pub state_total_in_bytes: usize,
    pub state_to_disk_in_bytes: usize,
    pub kv_offset: usize,
    pub swa_offset: usize,
    pub dropped_state_offset: usize,
    pub kv_total_in_bytes: usize,
    pub num_state_slots: usize,
    pub num_gpu_blocks: usize,
}

impl KVCacheManager {
    /// `KVCacheManager.__init__`.
    pub fn new(
        cfg: &AttrDict,
        attn_module_list: &[AttrDict],
        num_state_slots: usize,
        num_gpu_blocks: usize,
    ) -> Result<KVCacheManager, String> {
        let metadata = ModelMetadata::new(cfg)?;
        let align_to = metadata.kvcache_align_to().max(1) as usize;
        let kv_lora_rank = cfg.get_i64("kv_lora_rank").unwrap_or(0).max(0) as usize;
        let rope_head_dim = cfg.get_i64("qk_rope_head_dim").unwrap_or(0).max(0) as usize;
        let head_dim = cfg.get_i64("head_dim").unwrap_or(64).max(1) as usize;
        let num_kv_heads = cfg
            .get_i64("num_key_value_heads")
            .or_else(|| cfg.get_i64("num_attention_heads"))
            .unwrap_or(1)
            .max(1) as usize;
        let dim = if kv_lora_rank + rope_head_dim > 0 {
            kv_lora_rank + rope_head_dim
        } else {
            num_kv_heads * head_dim
        };
        let bytes_per_token = generic_packed_token_bytes(
            dim,
            derive_main_kv_cache_num_per_channels(cfg, false).max(1) as usize,
            metadata.use_fp4_sparse_kv,
        );
        // BF16 K/V token width for full-attention fallback layers.
        let full_attn_kv_bytes_per_token = num_kv_heads * head_dim * 2;
        let state_block = StateBlock::new(cfg, attn_module_list, align_to)?;
        let dropped_state_offset = state_block.swa_total_bytes_kvstore_pad;
        let state_total_in_bytes = state_block.total_bytes_kvstore;
        let state_to_disk_in_bytes = state_block.state_size_to_disk;
        Ok(KVCacheManager {
            cfg: cfg.clone(),
            align_to,
            qk_topk_bytes: get_qk_topk_bytes(cfg),
            qk_topk_head_dim: get_qk_topk_head_dim(cfg),
            compress_dim: dim,
            bytes_per_token,
            full_attn_kv_bytes_per_token,
            state_block,
            state_total_in_bytes,
            state_to_disk_in_bytes,
            kv_offset: 0,
            swa_offset: 0,
            dropped_state_offset,
            kv_total_in_bytes: 0,
            num_state_slots,
            num_gpu_blocks,
        })
    }

    fn alloc_state(&mut self, num_state_token: usize, head_dim: usize) -> Option<StateRegion> {
        let delta = state_bytes(head_dim, num_state_token);
        let start = self.dropped_state_offset;
        self.dropped_state_offset += delta;
        if self.num_state_slots == 0 {
            return None;
        }
        Some(StateRegion {
            offset: start,
            rows: self.num_state_slots,
            num_tokens: num_state_token,
            head_dim,
        })
    }

    /// `KVCacheManager.process`: carve one layer's KV/state ranges.
    pub fn process(
        &mut self,
        layer_id: usize,
        attn_module: &AttrDict,
        block_size: usize,
        cache_list: &[KVCache],
    ) -> Result<(KVCache, (usize, usize, usize)), String> {
        assert!(self.kv_offset % 32 == 0, "kv_offset must stay 32B aligned");
        let c = attn_cfg(attn_module);
        let ratio = c.get_i64("kv_compress_ratio", 0);
        let kv_mapped_layer_id = get_kv_mapped_layer_id(attn_module, layer_id)?;
        assert!(
            kv_mapped_layer_id == layer_id || kv_mapped_layer_id < cache_list.len(),
            "share-kv references an unprocessed layer: layer_id={layer_id}, mapped={kv_mapped_layer_id}"
        );
        let index_mapped_layer_id = get_index_mapped_layer_id(attn_module, layer_id)?;
        assert!(
            index_mapped_layer_id == layer_id || index_mapped_layer_id < cache_list.len(),
            "share-index references an unprocessed layer: layer_id={layer_id}, mapped={index_mapped_layer_id}"
        );

        let kv_offset_start = self.kv_offset;
        let mut kv_length = 0usize;
        let mut cache = KVCache::default();
        let sb = self.state_block.clone();

        // ---- SWA ----
        if GPUCacheInterface::has_swa(attn_module) {
            let swa_size = sb.swa_bytes_per_layer_kvstore;
            let swa_block_size = sb.swa_block_size_kvstore;
            let swa_size_per_token = if swa_block_size > 0 {
                swa_size / swa_block_size
            } else {
                0
            };
            let start = self.swa_offset;
            self.swa_offset += sb.swa_bytes_per_layer_kvstore_pad;
            assert!(start % 32 == 0, "SWA state offset must be 32B aligned");
            cache.swa_cache = Some(CacheRegion {
                offset: start,
                rows: self.num_state_slots,
                token_count: swa_block_size,
                token_bytes: swa_size_per_token,
            });
        }

        // ---- Index attention ----
        if GPUCacheInterface::is_sparse(attn_module) {
            cache.ica_owner_layer = Some(index_mapped_layer_id);
            if index_mapped_layer_id != layer_id {
                cache.ica_cache = cache_list[index_mapped_layer_id].ica_cache;
            } else {
                let token_per_block = if ratio > 0 {
                    block_size / ratio.max(1) as usize
                } else {
                    block_size
                };
                let delta = token_per_block * self.qk_topk_bytes;
                cache.ica_cache = Some(CacheRegion {
                    offset: self.kv_offset,
                    rows: self.num_gpu_blocks,
                    token_count: token_per_block,
                    token_bytes: self.qk_topk_bytes,
                });
                let padded_delta = align_to_multiple(delta, 1, 32);
                self.kv_offset += padded_delta;
                kv_length += padded_delta;

                if needs_compress_state(ratio) && needs_index_state(attn_module) {
                    let num_state_token = *sb
                        .all_compress_block_size
                        .get(&ratio)
                        .expect("compression ring size");
                    cache.ica_state = self.alloc_state(num_state_token, self.qk_topk_head_dim);
                }
            }
        }

        // ---- Main attention ----
        if ratio > 0 {
            cache.ca_owner_layer = Some(kv_mapped_layer_id);
            if kv_mapped_layer_id != layer_id {
                cache.ca_cache = cache_list[kv_mapped_layer_id].ca_cache;
            } else {
                let token_per_block = block_size / ratio.max(1) as usize;
                let delta = token_per_block * self.bytes_per_token;
                cache.ca_cache = Some(CacheRegion {
                    offset: self.kv_offset,
                    rows: self.num_gpu_blocks,
                    token_count: token_per_block,
                    token_bytes: self.bytes_per_token,
                });
                let padded_delta = align_to_multiple(delta, 1, 32);
                self.kv_offset += padded_delta;
                kv_length += padded_delta;

                if needs_compress_state(ratio) {
                    let num_state_token = *sb
                        .all_compress_block_size
                        .get(&ratio)
                        .expect("compression ring size");
                    cache.ca_state = self.alloc_state(num_state_token, self.compress_dim);
                }
            }
        } else if GPUCacheInterface::is_full(attn_module) {
            // Full-attention layers store standard paged K and V blocks.
            let delta = block_size * self.full_attn_kv_bytes_per_token;
            let padded_delta = align_to_multiple(delta, 1, 32);
            cache.k_cache = Some(CacheRegion {
                offset: self.kv_offset,
                rows: self.num_gpu_blocks,
                token_count: block_size,
                token_bytes: self.full_attn_kv_bytes_per_token,
            });
            self.kv_offset += padded_delta;
            kv_length += padded_delta;

            cache.v_cache = Some(CacheRegion {
                offset: self.kv_offset,
                rows: self.num_gpu_blocks,
                token_count: block_size,
                token_bytes: self.full_attn_kv_bytes_per_token,
            });
            self.kv_offset += padded_delta;
            kv_length += padded_delta;
        }

        Ok((cache, (layer_id, kv_offset_start, kv_length)))
    }

    /// `KVCacheManager.finalize`.
    pub fn finalize(&mut self) -> Result<(), String> {
        let block_alignment = lcm(self.align_to, self.bytes_per_token).max(1);
        self.kv_total_in_bytes = align_to_multiple(self.kv_offset, 1, block_alignment);

        let sb = &self.state_block;
        if self.swa_offset != sb.swa_total_bytes_kvstore_pad {
            return Err(format!(
                "SWA offset {} != expected {}",
                self.swa_offset, sb.swa_total_bytes_kvstore_pad
            ));
        }
        let expected = sb.swa_total_bytes_kvstore_pad + sb.compress_total_bytes_kvstore;
        if self.dropped_state_offset != expected {
            return Err(format!(
                "state offset {} != compress {} + total SWA {}",
                self.dropped_state_offset,
                sb.compress_total_bytes_kvstore,
                sb.swa_total_bytes_kvstore_pad
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Pool B slab layout descriptor
// ---------------------------------------------------------------------------

/// Contiguous slab offsets inside host `gpu_states` (and per-slab sizes) for Pool B.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HybridPoolBSlabLayout {
    pub num_state_slots: usize,
    pub gdn_layers: usize,
    pub qsa_layers: usize,
    pub ssm_is_bf16: bool,
    pub ssm_is_fp8: bool,
    pub ssm_per_layer_per_slot: usize,
    pub ssm_scale_per_layer_per_slot: usize,
    pub gdn_conv_per_layer_per_slot: usize,
    pub ple_conv_per_slot: usize,
    pub ple_token_ctx_per_slot: usize,
    pub qsa_idx_tail_per_layer_per_slot: usize,
    pub cuda_qsa_idx_tail_per_layer_per_slot: usize,
    pub qsa_tail_len_per_layer_per_slot: usize,
    pub gdn_ssm_offset: usize,
    pub gdn_ssm_bytes: usize,
    pub gdn_ssm_scales_offset: usize,
    pub gdn_ssm_scales_bytes: usize,
    pub gdn_conv_offset: usize,
    pub gdn_conv_bytes: usize,
    pub ple_conv_offset: usize,
    pub ple_conv_bytes: usize,
    pub ple_token_ctx_offset: usize,
    pub ple_token_ctx_bytes: usize,
    pub qsa_idx_tail_offset: usize,
    pub qsa_idx_tail_bytes: usize,
    pub cuda_qsa_idx_tail_bytes: usize,
    pub qsa_tail_len_offset: usize,
    pub qsa_tail_len_bytes: usize,
    pub total_bytes: usize,
}

impl HybridPoolBSlabLayout {
    pub fn new(state: &HybridStateGeometry, num_state_slots: usize) -> Result<Self, String> {
        let ssm_per_layer_per_slot = state.ssm_bytes_per_layer();
        let ssm_scale_per_layer_per_slot = state.ssm_scale_bytes_per_layer();
        let gdn_conv_per_layer_per_slot = state.gdn_conv_bytes_per_layer();
        let ple_conv_per_slot = state.ple_conv_bytes();
        let ple_token_ctx_per_slot = state.ple_token_ctx_bytes();
        let qsa_idx_tail_per_layer_per_slot = state.qsa_tail_bytes_per_layer();
        let cuda_qsa_idx_tail_per_layer_per_slot = state.qsa_cuda_tail_bytes_per_layer();
        let qsa_tail_len_per_layer_per_slot = state.qsa_tail_len_bytes_per_layer();

        let gdn_ssm_bytes = state
            .gdn_layers
            .checked_mul(num_state_slots)
            .and_then(|v| v.checked_mul(ssm_per_layer_per_slot))
            .ok_or("Pool B gdn_ssm_state byte size overflow")?;
        let gdn_ssm_scales_bytes = state
            .gdn_layers
            .checked_mul(num_state_slots)
            .and_then(|v| v.checked_mul(ssm_scale_per_layer_per_slot))
            .ok_or("Pool B gdn_ssm_scales byte size overflow")?;
        let gdn_conv_bytes = state
            .gdn_layers
            .checked_mul(num_state_slots)
            .and_then(|v| v.checked_mul(gdn_conv_per_layer_per_slot))
            .ok_or("Pool B gdn_conv_state byte size overflow")?;
        let _ = gdn_conv_bytes
            .checked_mul(2)
            .ok_or("Pool B CUDA gdn_conv_state byte size overflow")?;
        let ple_conv_bytes = num_state_slots
            .checked_mul(ple_conv_per_slot)
            .ok_or("Pool B ple_conv_state byte size overflow")?;
        let _ = ple_conv_bytes
            .checked_mul(2)
            .ok_or("Pool B CUDA ple_conv_state byte size overflow")?;
        let ple_token_ctx_bytes = num_state_slots
            .checked_mul(ple_token_ctx_per_slot)
            .ok_or("Pool B ple_token_ctx byte size overflow")?;
        let qsa_idx_tail_bytes = state
            .qsa_layers
            .checked_mul(num_state_slots)
            .and_then(|v| v.checked_mul(qsa_idx_tail_per_layer_per_slot))
            .ok_or("Pool B qsa_idx_tail byte size overflow")?;
        let cuda_qsa_idx_tail_bytes = state
            .qsa_layers
            .checked_mul(num_state_slots)
            .and_then(|v| v.checked_mul(cuda_qsa_idx_tail_per_layer_per_slot))
            .ok_or("Pool B CUDA qsa_idx_tail byte size overflow")?;
        let qsa_tail_len_bytes = state
            .qsa_layers
            .checked_mul(num_state_slots)
            .and_then(|v| v.checked_mul(qsa_tail_len_per_layer_per_slot))
            .ok_or("Pool B qsa_tail_len byte size overflow")?;

        let gdn_ssm_offset = 0usize;
        let gdn_ssm_scales_offset = gdn_ssm_offset
            .checked_add(gdn_ssm_bytes)
            .ok_or("Pool B offset overflow")?;
        let gdn_conv_offset = gdn_ssm_scales_offset
            .checked_add(gdn_ssm_scales_bytes)
            .ok_or("Pool B offset overflow")?;
        let ple_conv_offset = gdn_conv_offset
            .checked_add(gdn_conv_bytes)
            .ok_or("Pool B offset overflow")?;
        let ple_token_ctx_offset = ple_conv_offset
            .checked_add(ple_conv_bytes)
            .ok_or("Pool B offset overflow")?;
        let qsa_idx_tail_offset = ple_token_ctx_offset
            .checked_add(ple_token_ctx_bytes)
            .ok_or("Pool B offset overflow")?;
        let qsa_tail_len_offset = qsa_idx_tail_offset
            .checked_add(qsa_idx_tail_bytes)
            .ok_or("Pool B offset overflow")?;
        let total_bytes = qsa_tail_len_offset
            .checked_add(qsa_tail_len_bytes)
            .ok_or("Pool B total byte size overflow")?;

        Ok(Self {
            num_state_slots,
            gdn_layers: state.gdn_layers,
            qsa_layers: state.qsa_layers,
            ssm_is_bf16: state.ssm_element_bytes == 2,
            ssm_is_fp8: state.ssm_element_bytes == 1,
            ssm_per_layer_per_slot,
            ssm_scale_per_layer_per_slot,
            gdn_conv_per_layer_per_slot,
            ple_conv_per_slot,
            ple_token_ctx_per_slot,
            qsa_idx_tail_per_layer_per_slot,
            cuda_qsa_idx_tail_per_layer_per_slot,
            qsa_tail_len_per_layer_per_slot,
            gdn_ssm_offset,
            gdn_ssm_bytes,
            gdn_ssm_scales_offset,
            gdn_ssm_scales_bytes,
            gdn_conv_offset,
            gdn_conv_bytes,
            ple_conv_offset,
            ple_conv_bytes,
            ple_token_ctx_offset,
            ple_token_ctx_bytes,
            qsa_idx_tail_offset,
            qsa_idx_tail_bytes,
            cuda_qsa_idx_tail_bytes,
            qsa_tail_len_offset,
            qsa_tail_len_bytes,
            total_bytes,
        })
    }

    /// CUDA per-layer per-slot bytes for `gdn_ssm_state`.
    pub fn cuda_ssm_per_layer_per_slot(&self) -> usize {
        self.ssm_per_layer_per_slot
    }

    /// CUDA per-layer per-slot bytes for `gdn_ssm_scales` (`f32` per `[K, 64]` tile when `ssm_is_fp8`).
    pub fn cuda_ssm_scale_per_layer_per_slot(&self) -> usize {
        self.ssm_scale_per_layer_per_slot
    }

    /// CUDA per-layer per-slot bytes for `gdn_conv_state` (`f32` vs host `bf16`: `2x`).
    pub fn cuda_gdn_conv_per_layer_per_slot(&self) -> usize {
        self.gdn_conv_per_layer_per_slot * 2
    }

    /// CUDA per-slot bytes for `ple_conv_state` (`f32` vs host `bf16`: `2x`).
    pub fn cuda_ple_conv_per_slot(&self) -> usize {
        self.ple_conv_per_slot * 2
    }

    /// CUDA per-slot bytes for `ple_token_ctx` (`i64`).
    pub fn cuda_ple_token_ctx_per_slot(&self) -> usize {
        self.ple_token_ctx_per_slot
    }

    /// CUDA per-layer per-slot bytes for `qsa_idx_tail` (`(ratio - 1) * 3 * indexer_head_dim * 4`).
    pub fn cuda_qsa_idx_tail_per_layer_per_slot(&self) -> usize {
        self.cuda_qsa_idx_tail_per_layer_per_slot
    }

    /// CUDA per-layer per-slot bytes for `qsa_tail_len` (`i32`).
    pub fn cuda_qsa_tail_len_per_layer_per_slot(&self) -> usize {
        self.qsa_tail_len_per_layer_per_slot
    }

    /// Total CUDA allocation bytes for `gdn_conv_state`.
    pub fn cuda_gdn_conv_bytes(&self) -> usize {
        self.gdn_conv_bytes * 2
    }

    /// Total CUDA allocation bytes for `ple_conv_state`.
    pub fn cuda_ple_conv_bytes(&self) -> usize {
        self.ple_conv_bytes * 2
    }

    /// Total CUDA allocation bytes for `qsa_idx_tail`.
    pub fn cuda_qsa_idx_tail_bytes(&self) -> usize {
        self.cuda_qsa_idx_tail_bytes
    }

    /// Exact byte size of one Pool B state slot in CUDA layout (matches the sum
    /// of `pool_b_cuda_slot_ranges`).
    pub fn cuda_slot_bytes(&self) -> usize {
        self.gdn_layers
            .saturating_mul(self.cuda_ssm_per_layer_per_slot())
            .saturating_add(
                self.gdn_layers
                    .saturating_mul(self.cuda_ssm_scale_per_layer_per_slot()),
            )
            .saturating_add(
                self.gdn_layers
                    .saturating_mul(self.cuda_gdn_conv_per_layer_per_slot()),
            )
            .saturating_add(self.cuda_ple_conv_per_slot())
            .saturating_add(self.cuda_ple_token_ctx_per_slot())
            .saturating_add(
                self.qsa_layers
                    .saturating_mul(self.cuda_qsa_idx_tail_per_layer_per_slot()),
            )
            .saturating_add(
                self.qsa_layers
                    .saturating_mul(self.cuda_qsa_tail_len_per_layer_per_slot()),
            )
    }
}

/// Device pointers and geometry for a single QSA (`full_attention`) layer's Pool A cache.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaCudaLayerPtrs {
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub idx_k_ptr: u64,
    pub block_size: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub idx_rows_per_block: usize,
    pub idx_kv_heads: usize,
    pub idx_head_dim: usize,
    pub max_blocks: usize,
    pub kv_storage: crate::model_executor::models::qwen4::kv_cache::KvCacheStorage,
    pub idx_storage: crate::model_executor::models::qwen4::kv_cache::IndexKeyStorage,
}

/// Device pointers for all 6 Pool B recurrent state slabs.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridPoolBCudaPtrs {
    pub gdn_ssm_ptr: u64,
    pub gdn_ssm_bytes: usize,
    pub gdn_ssm_scales_ptr: u64,
    pub gdn_ssm_scales_bytes: usize,
    pub gdn_conv_ptr: u64,
    pub gdn_conv_bytes: usize,
    pub ple_conv_ptr: u64,
    pub ple_conv_bytes: usize,
    pub ple_token_ctx_ptr: u64,
    pub ple_token_ctx_bytes: usize,
    pub qsa_idx_tail_ptr: u64,
    pub qsa_idx_tail_bytes: usize,
    pub qsa_tail_len_ptr: u64,
    pub qsa_tail_len_bytes: usize,
    pub num_state_slots: usize,
    pub gdn_layers: usize,
    pub qsa_layers: usize,
    pub ssm_is_bf16: bool,
    pub ssm_is_fp8: bool,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Debug)]
struct HybridPoolBCudaStorage {
    gdn_ssm_state: std::sync::Arc<crate::device::cuda::CudaBuffer>,
    gdn_ssm_scales: Option<std::sync::Arc<crate::device::cuda::CudaBuffer>>,
    gdn_conv_state: std::sync::Arc<crate::device::cuda::CudaBuffer>,
    ple_conv_state: std::sync::Arc<crate::device::cuda::CudaBuffer>,
    ple_token_ctx: std::sync::Arc<crate::device::cuda::CudaBuffer>,
    qsa_idx_tail: std::sync::Arc<crate::device::cuda::CudaBuffer>,
    qsa_tail_len: std::sync::Arc<crate::device::cuda::CudaBuffer>,
    layout: HybridPoolBSlabLayout,
}

#[cfg(feature = "cuda")]
impl HybridPoolBCudaStorage {
    fn total_bytes(&self) -> usize {
        self.gdn_ssm_state.byte_len
            + self.gdn_ssm_scales.as_ref().map_or(0, |b| b.byte_len)
            + self.gdn_conv_state.byte_len
            + self.ple_conv_state.byte_len
            + self.ple_token_ctx.byte_len
            + self.qsa_idx_tail.byte_len
            + self.qsa_tail_len.byte_len
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Debug)]
struct CudaCacheStorage {
    device_id: i32,
    blocks: std::sync::Arc<crate::device::cuda::CudaBuffer>,
    states: Option<std::sync::Arc<crate::device::cuda::CudaBuffer>>,
    hybrid_pool_b: Option<HybridPoolBCudaStorage>,
    /// Elastic KV backing (on-demand physical pages over one contiguous VA
    /// range); `None` on the pre-allocation path. Arc+Mutex because
    /// `GPUCacheInterface` is cloned across worker copies while the VMM
    /// reservation must have a single owner.
    vmm: Option<
        std::sync::Arc<std::sync::Mutex<crate::device::cuda::ffi::CudaVmmBuffer>>,
    >,
}

#[cfg(feature = "cuda")]
impl CudaCacheStorage {
    fn total_state_bytes(&self) -> usize {
        if let Some(pool_b) = &self.hybrid_pool_b {
            pool_b.total_bytes()
        } else if let Some(states) = &self.states {
            states.byte_len
        } else {
            0
        }
    }
}

// ---------------------------------------------------------------------------
// GPUCacheInterface
// ---------------------------------------------------------------------------

/// `GPUCacheInterface`: owns the per-layer KV/state layout and persistent CUDA
/// Pool A + Pool B handles when allocated on device.
#[derive(Clone, Debug, Default)]
pub struct GPUCacheInterface {
    pub cache_list: Vec<KVCache>,
    pub kvcache_layout: Vec<(usize, usize, usize)>,
    #[cfg(feature = "cuda")]
    cuda_storage: Option<CudaCacheStorage>,
    pub gpu_blocks: Option<Vec<u8>>,
    pub gpu_states: Option<Vec<u8>>,
    pub num_gpu_blocks: usize,
    pub block_bytes: usize,
    pub num_state_slots: usize,
    pub state_bytes: usize,

    /// Elastic KV bookkeeping; defaults (false/0) keep the prealloc path
    /// identical. `logical_num_blocks` is the scheduler-admissible capacity;
    /// `committed_num_blocks` is the physically mapped prefix.
    pub elastic_enabled: bool,
    pub logical_num_blocks: usize,
    pub committed_num_blocks: usize,
    pub grow_chunk_blocks: usize,
    pub grow_chunk_bytes: usize,

    pub hybrid_geometry: Option<HybridCacheGeometry>,
    pub state_geometry: Option<HybridStateGeometry>,
    pub pool_b_layout: Option<HybridPoolBSlabLayout>,

    /// Optional QSA index-resident tiered KV runtime (`DRAGHAENGINE_QSA_TIERED_KV`).
    /// `None` keeps the standard full-HBM Pool A path byte-identical.
    pub tiered_kv: Option<
        std::sync::Arc<std::sync::Mutex<crate::worker::qsa_tiered_kv::QsaTieredKvRuntime>>,
    >,

    pub state_size_to_disk: usize,
    pub total_bytes_inference: usize,
    pub prefill_store_extra_state: bool,
    pub cache_info_ready: bool,
    pub kvcache_layout_logged: bool,

    pub swa_num_layer: usize,
    pub swa_bytes_per_layer_kvstore: usize,
    pub swa_bytes_per_layer_kvstore_pad: usize,
    pub swa_bytes_per_layer_inference: usize,
    pub swa_bytes_per_layer_inference_pad: usize,
    pub swa_block_size_inference: usize,
    pub swa_block_size_kvstore: usize,
    pub swa_total_bytes_inference_pad: usize,
    pub swa_total_bytes_kvstore_pad: usize,
}

impl GPUCacheInterface {
    /// Hybrid Qwen4 geometry (Pool A + Pool B), when laid out from a Qwen4 config.
    pub fn hybrid_geometry(&self) -> Option<&HybridCacheGeometry> {
        self.hybrid_geometry.as_ref()
    }

    /// Hybrid Qwen4 Pool B state geometry, available even when `block_size == -1`.
    pub fn state_geometry(&self) -> Option<&HybridStateGeometry> {
        self.state_geometry.as_ref()
    }

    /// Number of QSA (`full_attention`) layers in this model.
    pub fn qsa_layer_count(&self) -> usize {
        self.cache_list
            .iter()
            .filter(|c| c.qsa_layer_idx.is_some())
            .count()
    }

    /// 0-based QSA layer index (`0..N_full`) for model layer `layer`, if it is full-attention.
    pub fn qsa_layer_index(&self, layer: usize) -> Option<usize> {
        self.cache_list.get(layer).and_then(|c| c.qsa_layer_idx)
    }

    /// 0-based GDN layer index (`0..N_gdn`) for model layer `layer`, if it is linear-attention.
    pub fn gdn_layer_index(&self, layer: usize) -> Option<usize> {
        self.cache_list.get(layer).and_then(|c| c.gdn_layer_idx)
    }

    /// Whether this interface uses Qwen4 Hybrid Pool A + Pool B layout.
    pub fn is_hybrid(&self) -> bool {
        self.hybrid_geometry.is_some() || self.state_geometry.is_some()
    }

    /// True when `DRAGHAENGINE_QSA_TIERED_KV` is active (hot K/V slabs smaller
    /// than the logical block count; `idx_k_cache` stays fully HBM-resident).
    pub fn tiered_kv_active(&self) -> bool {
        self.tiered_kv.as_ref().is_some_and(|rt| {
            rt.lock()
                .map(|g| g.active())
                .unwrap_or(false)
        })
    }

    /// Logical-to-HBM hot K/V block capacity when tiered KV is active.
    pub fn tiered_hot_blocks(&self) -> usize {
        self.tiered_kv
            .as_ref()
            .and_then(|rt| rt.lock().ok().map(|g| g.hot_blocks()))
            .unwrap_or(0)
    }

    /// Current tiered KV metrics, if enabled.
    pub fn tiered_kv_metrics(&self) -> Option<crate::worker::qsa_tiered_kv::TieredKvMetrics> {
        self.tiered_kv
            .as_ref()
            .and_then(|rt| rt.lock().ok().map(|g| g.metrics()))
    }

    /// Clone Pool A blocks `(src, dst)` pairs under tiered KV: K/V payloads go
    /// through the tiered hot-slot / cold store (`clone_logical_block`), while
    /// `idx_k_cache` regions keep logical block addressing and are copied
    /// directly in HBM. Returns the list of source ids to release.
    #[cfg(feature = "cuda")]
    pub fn tiered_clone_blocks(&self, clone_blocks: &[i32]) -> Result<Vec<i32>, String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_DEVICE_TO_DEVICE};
        let Some(rt) = &self.tiered_kv else {
            return Err("tiered KV runtime is not attached".into());
        };
        let mut guard = rt
            .lock()
            .map_err(|_| "tiered KV runtime lock poisoned".to_string())?;
        if !guard.active() {
            return Err("tiered KV runtime is inactive".into());
        }
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let runtime = CudaRuntimeApi::load()?;
        let stream = std::ptr::null_mut();
        let mut idx_slices = Vec::new();
        for cache in &self.cache_list {
            if let Some(idx) = cache.idx_k_cache {
                let per_block = idx.bytes_per_row();
                if per_block > 0 {
                    idx_slices.push((idx.offset, per_block));
                }
            }
        }
        let mut to_release = Vec::with_capacity(clone_blocks.len() / 2);
        let mut copied_idx = false;
        for pair in clone_blocks.chunks_exact(2) {
            let src = usize::try_from(pair[0]).map_err(|_| "negative src block id")?;
            let dst = usize::try_from(pair[1]).map_err(|_| "negative dst block id")?;
            if dst != 0 && src != dst {
                if src >= self.num_gpu_blocks || dst >= self.num_gpu_blocks {
                    return Err(format!(
                        "tiered Pool A clone block id out of range (src={src}, dst={dst}, logical={})",
                        self.num_gpu_blocks
                    ));
                }
                guard.clone_logical_block(src as u64, dst as u64)?;
                for &(offset, per_block) in &idx_slices {
                    let source = storage.blocks.ptr + (offset + src * per_block) as u64;
                    let destination = storage.blocks.ptr + (offset + dst * per_block) as u64;
                    let status = unsafe {
                        (runtime.cuda_memcpy_async)(
                            destination as *mut _,
                            source as *const _,
                            per_block,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    };
                    runtime.check(status, "cudaMemcpyAsync(tiered Pool A idx clone)")?;
                }
                copied_idx = true;
            }
            to_release.push(pair[0]);
        }
        if copied_idx {
            let status = unsafe { (runtime.cuda_stream_synchronize)(stream) };
            runtime.check(status, "cudaStreamSynchronize(tiered Pool A idx clone)")?;
        }
        Ok(to_release)
    }

    /// Per-step `idx_k_slots` device pointer for the full-HBM `idx_k_cache`
    /// when tiered KV is active (maps the kernels' per-batch group counter to
    /// the logical block-addressed indexer slot).
    #[cfg(feature = "cuda")]
    pub fn tiered_idx_k_slots_ptr(&self) -> Option<u64> {
        self.tiered_kv
            .as_ref()
            .and_then(|rt| rt.lock().ok().and_then(|g| g.idx_k_slots_ptr()))
    }

    /// Begin a forward step under tiered KV: clear stale pins, translate
    /// `md.slot_mapping` to hot-slot token positions, pin written blocks, and
    /// upload the translated slot map. Returns `None` when tiering is inactive.
    #[cfg(feature = "cuda")]
    pub fn tiered_begin_forward(
        &self,
        md: &crate::model_executor::model_metadata_utils::InputMetadataV4,
    ) -> Result<Option<u64>, String> {
        let Some(rt) = &self.tiered_kv else {
            return Ok(None);
        };
        let mut guard = rt
            .lock()
            .map_err(|_| "tiered KV runtime lock poisoned".to_string())?;
        if !guard.active() {
            return Ok(None);
        }
        guard.end_step();
        let block_size = self
            .hybrid_geometry
            .as_ref()
            .map(|g| g.paged.block_size)
            .unwrap_or(64);
        let translated = guard.translate_slot_mapping(&md.slot_mapping, block_size)?;
        let ptr = guard.upload_slot_mapping(&translated)?;
        // `prep_kv_store*` must still write `idx_k_cache` (logical-block
        // addressed, full HBM) with logical group slots; with a translated
        // slot_mapping it cannot derive them, so upload the per-step logical
        // group-slot map (`seq_base + produced` -> logical_slot / ratio).
        let idx_slots = guard.build_idx_k_slots(md);
        if !idx_slots.is_empty() {
            guard.upload_idx_k_slots(&idx_slots)?;
        }
        Ok(Some(ptr))
    }

    /// Build and upload translated hot-slot block tables for dense attention
    /// (promoting/pinning all blocks in the dense causal window).
    #[cfg(feature = "cuda")]
    pub fn tiered_prepare_dense_attention(
        &self,
        md: &crate::model_executor::model_metadata_utils::InputMetadataV4,
        dense_bypass_len: usize,
    ) -> Result<Option<u64>, String> {
        let Some(rt) = &self.tiered_kv else {
            return Ok(None);
        };
        let mut guard = rt
            .lock()
            .map_err(|_| "tiered KV runtime lock poisoned".to_string())?;
        if !guard.active() {
            return Ok(None);
        }
        let block_size = self
            .hybrid_geometry
            .as_ref()
            .map(|g| g.paged.block_size)
            .unwrap_or(64);
        let tables = guard.prepare_dense_block_tables(md, block_size, dense_bypass_len)?;
        let ptr = guard.upload_block_tables(&tables)?;
        Ok(Some(ptr))
    }

    /// Build and upload translated hot-slot block tables for sparse attention
    /// from the indexer's `token_indices` / `num_selected` device buffers.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn tiered_prepare_sparse_attention(
        &self,
        md: &crate::model_executor::model_metadata_utils::InputMetadataV4,
        token_indices_ptr: u64,
        num_selected_ptr: u64,
        total_q: usize,
        sparse_stride: usize,
        dense_bypass_len: usize,
    ) -> Result<Option<u64>, String> {
        let Some(rt) = &self.tiered_kv else {
            return Ok(None);
        };
        let mut guard = rt
            .lock()
            .map_err(|_| "tiered KV runtime lock poisoned".to_string())?;
        if !guard.active() {
            return Ok(None);
        }
        let block_size = self
            .hybrid_geometry
            .as_ref()
            .map(|g| g.paged.block_size)
            .unwrap_or(64);
        let token_indices = guard.download_i32(token_indices_ptr, total_q * sparse_stride)?;
        let num_selected = guard.download_i32(num_selected_ptr, total_q)?;
        let tables = guard.prepare_sparse_block_tables(
            md,
            &token_indices,
            &num_selected,
            total_q,
            sparse_stride,
            block_size,
            dense_bypass_len,
        )?;
        let ptr = guard.upload_block_tables(&tables)?;
        Ok(Some(ptr))
    }

    /// Synchronize the attention stream and unpin layer-read hot slots.
    pub fn tiered_end_layer(&self, stream: Option<*mut std::ffi::c_void>) {
        if let Some(rt) = &self.tiered_kv {
            if let Ok(mut guard) = rt.lock() {
                let _ = guard.end_layer(stream);
            }
        }
    }

    /// Release step-write pins at the end of a forward step.
    pub fn tiered_end_forward(&self) {
        if let Some(rt) = &self.tiered_kv {
            if let Ok(mut guard) = rt.lock() {
                guard.end_step();
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_blocks(&self) -> Option<&crate::device::cuda::CudaBuffer> {
        self.cuda_storage
            .as_ref()
            .map(|storage| storage.blocks.as_ref())
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_states(&self) -> Option<&crate::device::cuda::CudaBuffer> {
        self.cuda_storage
            .as_ref()
            .and_then(|storage| storage.states.as_deref())
    }

    /// Persistent `gdn_ssm_state` buffer in Pool B (used for CUDA 13 L2 persistence).
    #[cfg(feature = "cuda")]
    pub fn cuda_gdn_ssm_buffer(&self) -> Option<&crate::device::cuda::CudaBuffer> {
        self.cuda_storage
            .as_ref()
            .and_then(|s| s.hybrid_pool_b.as_ref())
            .map(|pb| pb.gdn_ssm_state.as_ref())
    }

    /// CUDA ordinal the persistent cache lives on, when allocated.
    #[cfg(feature = "cuda")]
    pub fn cuda_device_id(&self) -> Option<i32> {
        self.cuda_storage.as_ref().map(|storage| storage.device_id)
    }

    /// `(kv_bytes, state_bytes)` of the persistent CUDA cache, when allocated.
    #[cfg(feature = "cuda")]
    pub fn cuda_cache_bytes(&self) -> Option<(usize, usize)> {
        self.cuda_storage
            .as_ref()
            .map(|storage| (storage.blocks.byte_len, storage.total_state_bytes()))
    }

    /// Device pointers and dimensions for a QSA (`full_attention`) layer's Pool A cache.
    #[cfg(feature = "cuda")]
    pub fn cuda_qsa_layer_ptrs(&self, layer: usize) -> Result<QsaCudaLayerPtrs, String> {
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let geo = self
            .hybrid_geometry
            .as_ref()
            .ok_or("cuda_qsa_layer_ptrs requires a Qwen4 hybrid layout")?;
        let cache = self.cache_list.get(layer).ok_or("invalid CUDA KV layer")?;
        let k_reg = cache
            .k_cache
            .ok_or_else(|| format!("layer {layer} has no QSA k_cache"))?;
        let v_reg = cache
            .v_cache
            .ok_or_else(|| format!("layer {layer} has no QSA v_cache"))?;
        let idx_reg = cache
            .idx_k_cache
            .ok_or_else(|| format!("layer {layer} has no QSA idx_k_cache"))?;
        Ok(QsaCudaLayerPtrs {
            k_ptr: storage.blocks.ptr + k_reg.offset as u64,
            v_ptr: storage.blocks.ptr + v_reg.offset as u64,
            idx_k_ptr: storage.blocks.ptr + idx_reg.offset as u64,
            block_size: geo.paged.block_size,
            num_kv_heads: geo.paged.num_kv_heads,
            head_dim: geo.paged.head_dim,
            idx_rows_per_block: geo.paged.idx_rows_per_block(),
            idx_kv_heads: geo.paged.indexer_kv_heads,
            idx_head_dim: geo.paged.indexer_head_dim,
            max_blocks: if storage.vmm.is_some() {
                self.committed_num_blocks
            } else {
                self.num_gpu_blocks
            },
            kv_storage: geo.paged.kv_storage,
            idx_storage: geo.paged.idx_storage,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_qsa_k_ptr(&self, layer: usize) -> Result<u64, String> {
        Ok(self.cuda_qsa_layer_ptrs(layer)?.k_ptr)
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_qsa_v_ptr(&self, layer: usize) -> Result<u64, String> {
        Ok(self.cuda_qsa_layer_ptrs(layer)?.v_ptr)
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_qsa_idx_k_ptr(&self, layer: usize) -> Result<u64, String> {
        Ok(self.cuda_qsa_layer_ptrs(layer)?.idx_k_ptr)
    }

    /// Device base pointers and byte sizes for all 6 Pool B recurrent state slabs.
    #[cfg(feature = "cuda")]
    pub fn cuda_pool_b_ptrs(&self) -> Result<HybridPoolBCudaPtrs, String> {
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let pb = storage
            .hybrid_pool_b
            .as_ref()
            .ok_or("Pool B hybrid storage is not allocated")?;
        Ok(HybridPoolBCudaPtrs {
            gdn_ssm_ptr: pb.gdn_ssm_state.ptr,
            gdn_ssm_bytes: pb.gdn_ssm_state.byte_len,
            gdn_ssm_scales_ptr: pb.gdn_ssm_scales.as_ref().map_or(0, |b| b.ptr),
            gdn_ssm_scales_bytes: pb.gdn_ssm_scales.as_ref().map_or(0, |b| b.byte_len),
            gdn_conv_ptr: pb.gdn_conv_state.ptr,
            gdn_conv_bytes: pb.gdn_conv_state.byte_len,
            ple_conv_ptr: pb.ple_conv_state.ptr,
            ple_conv_bytes: pb.ple_conv_state.byte_len,
            ple_token_ctx_ptr: pb.ple_token_ctx.ptr,
            ple_token_ctx_bytes: pb.ple_token_ctx.byte_len,
            qsa_idx_tail_ptr: pb.qsa_idx_tail.ptr,
            qsa_idx_tail_bytes: pb.qsa_idx_tail.byte_len,
            qsa_tail_len_ptr: pb.qsa_tail_len.ptr,
            qsa_tail_len_bytes: pb.qsa_tail_len.byte_len,
            num_state_slots: pb.layout.num_state_slots,
            gdn_layers: pb.layout.gdn_layers,
            qsa_layers: pb.layout.qsa_layers,
            ssm_is_bf16: pb.layout.ssm_is_bf16,
            ssm_is_fp8: pb.layout.ssm_is_fp8,
        })
    }

    /// Contiguous `[num_state_slots, v_heads, key_dim, value_dim]` pointer for GDN layer `gdn_layer_idx`.
    #[cfg(feature = "cuda")]
    pub fn cuda_gdn_ssm_layer_ptr(&self, gdn_layer_idx: usize) -> Result<u64, String> {
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let pb = storage
            .hybrid_pool_b
            .as_ref()
            .ok_or("Pool B hybrid storage is not allocated")?;
        if gdn_layer_idx >= pb.layout.gdn_layers {
            return Err(format!(
                "gdn_layer_idx {gdn_layer_idx} out of range (gdn_layers={})",
                pb.layout.gdn_layers
            ));
        }
        let layer_bytes = pb.layout.num_state_slots * pb.layout.ssm_per_layer_per_slot;
        Ok(pb.gdn_ssm_state.ptr + (gdn_layer_idx * layer_bytes) as u64)
    }

    /// Contiguous `[num_state_slots, v_heads, ceil(value_dim / 64)]` (`f32`) pointer for
    /// dynamic FP8 GDN state scales at GDN layer `gdn_layer_idx` (`0` when `ssm_is_fp8 == false`).
    #[cfg(feature = "cuda")]
    pub fn cuda_gdn_ssm_scales_layer_ptr(&self, gdn_layer_idx: usize) -> Result<u64, String> {
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let pb = storage
            .hybrid_pool_b
            .as_ref()
            .ok_or("Pool B hybrid storage is not allocated")?;
        if gdn_layer_idx >= pb.layout.gdn_layers {
            return Err(format!(
                "gdn_layer_idx {gdn_layer_idx} out of range (gdn_layers={})",
                pb.layout.gdn_layers
            ));
        }
        let Some(scales_buf) = pb.gdn_ssm_scales.as_ref() else {
            return Ok(0);
        };
        let layer_bytes = pb.layout.num_state_slots * pb.layout.ssm_scale_per_layer_per_slot;
        Ok(scales_buf.ptr + (gdn_layer_idx * layer_bytes) as u64)
    }

    /// Contiguous `[num_state_slots, qkv_width, conv_width]` pointer for GDN layer `gdn_layer_idx`.
    #[cfg(feature = "cuda")]
    pub fn cuda_gdn_conv_layer_ptr(&self, gdn_layer_idx: usize) -> Result<u64, String> {
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let pb = storage
            .hybrid_pool_b
            .as_ref()
            .ok_or("Pool B hybrid storage is not allocated")?;
        if gdn_layer_idx >= pb.layout.gdn_layers {
            return Err(format!(
                "gdn_layer_idx {gdn_layer_idx} out of range (gdn_layers={})",
                pb.layout.gdn_layers
            ));
        }
        let layer_bytes = pb.layout.num_state_slots * pb.layout.cuda_gdn_conv_per_layer_per_slot();
        Ok(pb.gdn_conv_state.ptr + (gdn_layer_idx * layer_bytes) as u64)
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_ple_conv_ptr(&self) -> Result<u64, String> {
        Ok(self.cuda_pool_b_ptrs()?.ple_conv_ptr)
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_ple_token_ctx_ptr(&self) -> Result<u64, String> {
        Ok(self.cuda_pool_b_ptrs()?.ple_token_ctx_ptr)
    }

    /// Contiguous `[num_state_slots, compress_ratio - 1, 3, indexer_head_dim]` (`f32`) pointer
    /// for QSA layer `layer` (model layer index).
    #[cfg(feature = "cuda")]
    pub fn cuda_qsa_idx_tail_layer_ptr(&self, layer: usize) -> Result<u64, String> {
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let pb = storage
            .hybrid_pool_b
            .as_ref()
            .ok_or("Pool B hybrid storage is not allocated")?;
        let qsa_idx = self
            .qsa_layer_index(layer)
            .ok_or_else(|| format!("layer {layer} is not a QSA full_attention layer"))?;
        let layer_bytes =
            pb.layout.num_state_slots * pb.layout.cuda_qsa_idx_tail_per_layer_per_slot();
        Ok(pb.qsa_idx_tail.ptr + (qsa_idx * layer_bytes) as u64)
    }

    /// Contiguous `[num_state_slots]` (`i32`) tail length pointer for QSA layer `layer` (model layer index).
    #[cfg(feature = "cuda")]
    pub fn cuda_qsa_tail_len_layer_ptr(&self, layer: usize) -> Result<u64, String> {
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let pb = storage
            .hybrid_pool_b
            .as_ref()
            .ok_or("Pool B hybrid storage is not allocated")?;
        let qsa_idx = self
            .qsa_layer_index(layer)
            .ok_or_else(|| format!("layer {layer} is not a QSA full_attention layer"))?;
        let layer_bytes =
            pb.layout.num_state_slots * pb.layout.cuda_qsa_tail_len_per_layer_per_slot();
        Ok(pb.qsa_tail_len.ptr + (qsa_idx * layer_bytes) as u64)
    }

    /// Return FP32 device byte strides per slot for `(gdn_ssm, gdn_conv, ple_conv)`.
    #[cfg(feature = "cuda")]
    pub fn cuda_slot_strides(&self) -> Result<(usize, usize, usize), String> {
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let pb = storage
            .hybrid_pool_b
            .as_ref()
            .ok_or("Pool B hybrid storage is not allocated")?;
        Ok((
            pb.layout.cuda_ssm_per_layer_per_slot(),
            pb.layout.cuda_gdn_conv_per_layer_per_slot(),
            pb.layout.cuda_ple_conv_per_slot(),
        ))
    }

    /// Zero all Pool B recurrent/conv/QSA tail state for `state_slot` on `stream`.
    #[cfg(feature = "cuda")]
    pub fn cuda_zero_state_slot(
        &self,
        state_slot: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let pb = storage
            .hybrid_pool_b
            .as_ref()
            .ok_or("Pool B hybrid storage is not allocated")?;
        if state_slot >= pb.layout.num_state_slots {
            return Err(format!(
                "state_slot {state_slot} out of range (num_state_slots={})",
                pb.layout.num_state_slots
            ));
        }
        let rt = crate::device::cuda::ffi::CudaRuntimeApi::load()?;
        for (base_ptr, slot_bytes) in pool_b_cuda_slot_ranges(pb, state_slot) {
            if slot_bytes == 0 {
                continue;
            }
            let status =
                unsafe { (rt.cuda_memset_async)(base_ptr as *mut _, 0, slot_bytes, stream) };
            rt.check(status, "cudaMemsetAsync(Pool B slot)")?;
        }
        Ok(())
    }

    /// Resolve the backing device buffer, region, page stride, and capacity for
    /// Qwen4 QSA (`K / V / idx_k`) or generic fallback cache scatter.
    ///
    /// Returns `(region, buffer, page_stride, max_pages, description)`.
    #[cfg(feature = "cuda")]
    fn resolve_cuda_kv_target(
        &self,
        layer: usize,
        kind: QsaCacheKind,
    ) -> Result<(CacheRegion, &crate::device::cuda::CudaBuffer, usize, usize, &'static str), String> {
        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let cache = self.cache_list.get(layer).ok_or("invalid CUDA KV layer")?;
        match kind {
            QsaCacheKind::Key => {
                let region = cache
                    .k_cache
                    .ok_or_else(|| format!("layer {layer} has no QSA k_cache"))?;
                let stride = if self.hybrid_geometry.is_some() {
                    region.bytes_per_row()
                } else {
                    self.block_bytes
                };
                Ok((region, &storage.blocks, stride, self.num_gpu_blocks, "QSA key"))
            }
            QsaCacheKind::Value => {
                let region = cache
                    .v_cache
                    .ok_or_else(|| format!("layer {layer} has no QSA v_cache"))?;
                let stride = if self.hybrid_geometry.is_some() {
                    region.bytes_per_row()
                } else {
                    self.block_bytes
                };
                Ok((region, &storage.blocks, stride, self.num_gpu_blocks, "QSA value"))
            }
            QsaCacheKind::IndexKey => {
                if let Some(owner) = cache.ica_owner_layer {
                    if owner != layer {
                        return Err(format!(
                            "layer {layer} is a shared-index consumer of layer {owner} and cannot write index KV pages"
                        ));
                    }
                }
                let region = cache
                    .idx_k_cache
                    .or(cache.ica_cache)
                    .ok_or_else(|| format!("layer {layer} has no QSA idx_k_cache"))?;
                let stride = if self.hybrid_geometry.is_some() {
                    region.bytes_per_row()
                } else {
                    self.block_bytes
                };
                Ok((
                    region,
                    &storage.blocks,
                    stride,
                    self.num_gpu_blocks,
                    "QSA index key",
                ))
            }
            QsaCacheKind::Compressed => {
                if let Some(owner) = cache.ca_owner_layer {
                    if owner != layer {
                        return Err(format!(
                            "layer {layer} is a shared-KV consumer of layer {owner} and cannot write compressed KV pages"
                        ));
                    }
                }
                Ok((
                    cache.ca_cache.ok_or("layer has no compressed KV cache")?,
                    &storage.blocks,
                    self.block_bytes,
                    self.num_gpu_blocks,
                    "compressed",
                ))
            }
            QsaCacheKind::SlidingWindow => {
                let states = storage
                    .states
                    .as_deref()
                    .ok_or("legacy SWA state buffer is not allocated")?;
                Ok((
                    cache.swa_cache.ok_or("layer has no SWA KV cache")?,
                    states,
                    self.state_bytes,
                    self.num_state_slots,
                    "SWA",
                ))
            }
        }
    }

    /// Return raw device scatter geometry for writing QSA `K`/`V`/`idx_k` (or
    /// fallback) rows directly on the GPU in one kernel launch:
    /// `(base_ptr, region_offset, page_stride, token_count, token_bytes, max_pages)`.
    #[cfg(feature = "cuda")]
    pub fn cuda_packed_kv_scatter_target(
        &self,
        layer: usize,
        kind: QsaCacheKind,
    ) -> Result<(u64, usize, usize, usize, usize, usize), String> {
        let (region, buffer, stride, pages, _description) =
            self.resolve_cuda_kv_target(layer, kind)?;
        if buffer.ptr == 0 || region.token_bytes == 0 || region.token_count == 0 {
            return Err("invalid CUDA KV cache target".into());
        }
        let max_pages = region.rows.min(pages);
        // Elastic: never hand out pages beyond the physically committed prefix,
        // and validate tensor virtual offsets against the full VMM reservation
        // (since each QSA layer's region starts at an offset strided by
        // logical_blocks, not committed_num_blocks).
        let vmm_virtual_bytes = self
            .cuda_storage
            .as_ref()
            .and_then(|s| s.vmm.as_ref())
            .and_then(|v| v.lock().ok().map(|b| b.virtual_bytes));
        let (mut max_pages, backing_limit) = if let Some(vbytes) = vmm_virtual_bytes {
            (max_pages.min(self.committed_num_blocks), vbytes)
        } else {
            (max_pages, buffer.byte_len)
        };
        if self.tiered_kv_active() && matches!(kind, QsaCacheKind::Key | QsaCacheKind::Value) {
            max_pages = max_pages.min(self.tiered_hot_blocks());
        }
        if self.hybrid_geometry.is_some()
            && matches!(
                kind,
                QsaCacheKind::Key | QsaCacheKind::Value | QsaCacheKind::IndexKey
            )
        {
            // Pool A tensors are tensor-contiguous per QSA layer starting at `buffer.ptr + region.offset`.
            let total_region_bytes = max_pages
                .checked_mul(stride)
                .ok_or("CUDA QSA tensor size overflow")?;
            let end = region
                .offset
                .checked_add(total_region_bytes)
                .ok_or("CUDA QSA tensor offset overflow")?;
            if end > backing_limit || region.bytes_per_row() > stride {
                return Err("CUDA QSA scatter target exceeds Pool A allocation".into());
            }
            return Ok((
                buffer.ptr + region.offset as u64,
                0,
                stride,
                region.token_count,
                region.token_bytes,
                max_pages,
            ));
        }

        let page_end = region
            .token_count
            .checked_mul(region.token_bytes)
            .and_then(|bytes| region.offset.checked_add(bytes))
            .filter(|&end| end <= stride)
            .ok_or("invalid CUDA KV page layout")?;
        if let Some(last) = max_pages.checked_sub(1) {
            last.checked_mul(stride)
                .and_then(|base| base.checked_add(page_end))
                .filter(|&end| end <= backing_limit)
                .ok_or("CUDA KV scatter target exceeds cache allocation")?;
        }
        Ok((
            buffer.ptr,
            region.offset,
            stride,
            region.token_count,
            region.token_bytes,
            max_pages,
        ))
    }

    /// Copy one row from a device-resident source pointer into the specified
    /// layer's QSA (`K / V / idx_k`) or fallback KV slot.
    ///
    /// # Safety
    /// `source_ptr` must point to a valid device buffer of `source_bytes` on the cache's GPU.
    #[cfg(feature = "cuda")]
    pub unsafe fn write_cuda_kv_ptr(
        &self,
        layer: usize,
        slot: usize,
        source_ptr: u64,
        source_bytes: usize,
        kind: QsaCacheKind,
    ) -> Result<(), String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_DEVICE_TO_DEVICE};
        use crate::device::cuda::CudaDevice;

        let storage = self
            .cuda_storage
            .as_ref()
            .ok_or("CUDA cache is not allocated")?;
        let (base_ptr, region_offset, stride, token_count, token_bytes, max_pages) =
            self.cuda_packed_kv_scatter_target(layer, kind)?;
        if source_ptr == 0 || source_bytes != token_bytes || token_bytes == 0 || token_count == 0 {
            return Err("invalid CUDA KV source row".into());
        }
        let page = slot / token_count;
        if page >= max_pages {
            return Err("CUDA KV slot is out of range".into());
        }
        let row = slot % token_count;
        let offset_in_page = row
            .checked_mul(token_bytes)
            .and_then(|bytes| region_offset.checked_add(bytes))
            .ok_or("CUDA KV row offset overflow")?;
        let offset = page
            .checked_mul(stride)
            .and_then(|base| base.checked_add(offset_in_page))
            .ok_or("CUDA KV page offset overflow")?;
        CudaDevice::new(storage.device_id)?;
        let runtime = CudaRuntimeApi::load()?;
        let stream = std::ptr::null_mut();
        let status = unsafe {
            (runtime.cuda_memcpy_async)(
                (base_ptr + offset as u64) as *mut _,
                source_ptr as *const _,
                token_bytes,
                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )
        };
        runtime.check(status, "cudaMemcpyAsync(KV row)")?;
        let status = unsafe { (runtime.cuda_stream_synchronize)(stream) };
        runtime.check(status, "cudaStreamSynchronize(KV row)")
    }

    /// `_has_SWA`.
    pub fn has_swa(attn_module: &AttrDict) -> bool {
        attn_cfg(attn_module).get_str("sink_mode") == Some("swa")
    }

    /// `_is_sparse`.
    pub fn is_sparse(attn_module: &AttrDict) -> bool {
        attn_cfg(attn_module).get_i64("index_topk", 0) > 0
    }

    /// `_is_full`.
    pub fn is_full(attn_module: &AttrDict) -> bool {
        let c = attn_cfg(attn_module);
        c.get_str("layer_kind") == Some("full_attention")
            || (c.get_i64("kv_compress_ratio", 0) == 0 && c.get_str("sink_mode") != Some("swa"))
    }

    /// Lay out Pool A + Pool B for Qwen4 Hybrid configs (`layer_types` present)
    /// or generic synthetic V4 configs.
    pub fn layout(
        cfg: &AttrDict,
        block_size: i64,
        max_num_seqs: usize,
        num_gpu_blocks: usize,
    ) -> Result<GPUCacheInterface, String> {
        if cfg.contains_key("layer_types") {
            return Self::layout_qwen4_hybrid(cfg, block_size, max_num_seqs, num_gpu_blocks);
        }
        Self::layout_generic(cfg, block_size, max_num_seqs, num_gpu_blocks)
    }

    fn layout_qwen4_hybrid(
        cfg: &AttrDict,
        block_size: i64,
        max_num_seqs: usize,
        num_gpu_blocks: usize,
    ) -> Result<GPUCacheInterface, String> {
        let mut qwen_cfg = if cfg.contains_key("dtype") {
            qwen4_text_config_from_runtime(cfg)?
        } else {
            let mut normalized = cfg.clone();
            normalized.set("dtype", Value::String("bfloat16".to_string()));
            qwen4_text_config_from_runtime(&normalized)?
        };
        let ssm_env = Envs::dragha_engine_ssm_dtype();
        if ssm_env.eq_ignore_ascii_case("bf16") {
            qwen_cfg.mamba_ssm_dtype = "bfloat16".to_string();
        } else if ssm_env.eq_ignore_ascii_case("fp8") {
            qwen_cfg.mamba_ssm_dtype = "fp8".to_string();
        }
        let num_state_slots = get_num_state_slots(max_num_seqs);
        let state_geo = HybridStateGeometry::from_config(&qwen_cfg)?;
        let pool_b_layout = HybridPoolBSlabLayout::new(&state_geo, num_state_slots)?;
        let need_state_shape_only = block_size == -1;

        if need_state_shape_only {
            return Ok(GPUCacheInterface {
                num_gpu_blocks,
                block_bytes: 0,
                num_state_slots,
                state_bytes: state_geo.bytes_per_seq(),
                state_geometry: Some(state_geo),
                pool_b_layout: Some(pool_b_layout),
                cache_info_ready: true,
                kvcache_layout_logged: false,
                ..Default::default()
            });
        }

        let bs = usize::try_from(block_size)
            .map_err(|_| format!("block_size must be non-negative, got {block_size}"))?;
        let bs = if bs == 0 { DEFAULT_BLOCK_SIZE } else { bs };
        let kv_dtype_explicit = std::env::var_os("DRAGHAENGINE_KV_CACHE_DTYPE").is_some();
        let mut kv_storage =
            crate::model_executor::models::qwen4::kv_cache::KvCacheStorage::from_str_opt(
                &Envs::dragha_engine_kv_cache_dtype(),
            )?;
        if kv_storage == crate::model_executor::models::qwen4::kv_cache::KvCacheStorage::Fp8
            && !kv_dtype_explicit
            && !matches!(qwen_cfg.head_dim, 64 | 128 | 256)
        {
            kv_storage = crate::model_executor::models::qwen4::kv_cache::KvCacheStorage::Bf16;
        }
        let idx_storage =
            crate::model_executor::models::qwen4::kv_cache::IndexKeyStorage::from_str_opt(
                &Envs::dragha_engine_index_key_dtype(),
            )?;
        let geo = HybridCacheGeometry::new_with_kv_and_idx_storage(
            &qwen_cfg,
            bs,
            num_state_slots.max(1),
            kv_storage,
            idx_storage,
        )?;

        let mut cache_list = Vec::with_capacity(qwen_cfg.num_hidden_layers);
        let mut layout_items = Vec::with_capacity(geo.paged.layers);

        let k_block_bytes = geo.paged.k_bytes_per_block_per_layer();
        let v_block_bytes = geo.paged.v_bytes_per_block_per_layer();
        let idx_k_block_bytes = geo.paged.idx_k_bytes_per_block_per_layer();
        let k_token_bytes = geo.paged.k_token_bytes();
        let v_token_bytes = geo.paged.v_token_bytes();
        let idx_k_token_bytes = geo.paged.idx_k_token_bytes();
        let idx_rows = geo.paged.idx_rows_per_block();

        let mut byte_cursor = 0usize;
        let mut qsa_idx = 0usize;
        let mut gdn_idx = 0usize;
        for layer_id in 0..qwen_cfg.num_hidden_layers {
            if qwen_cfg.is_full_attention_layer(layer_id) {
                let layer_start = byte_cursor;
                let k_cache = CacheRegion {
                    offset: byte_cursor,
                    rows: num_gpu_blocks,
                    token_count: bs,
                    token_bytes: k_token_bytes,
                };
                byte_cursor = byte_cursor
                    .checked_add(num_gpu_blocks * k_block_bytes)
                    .ok_or("Pool A k_cache byte offset overflow")?;

                let v_cache = CacheRegion {
                    offset: byte_cursor,
                    rows: num_gpu_blocks,
                    token_count: bs,
                    token_bytes: v_token_bytes,
                };
                byte_cursor = byte_cursor
                    .checked_add(num_gpu_blocks * v_block_bytes)
                    .ok_or("Pool A v_cache byte offset overflow")?;

                let idx_k_cache = CacheRegion {
                    offset: byte_cursor,
                    rows: num_gpu_blocks,
                    token_count: idx_rows,
                    token_bytes: idx_k_token_bytes,
                };
                byte_cursor = byte_cursor
                    .checked_add(num_gpu_blocks * idx_k_block_bytes)
                    .ok_or("Pool A idx_k_cache byte offset overflow")?;

                let per_block_layer_bytes = k_block_bytes + v_block_bytes + idx_k_block_bytes;
                layout_items.push((layer_id, layer_start, per_block_layer_bytes));
                cache_list.push(KVCache {
                    k_cache: Some(k_cache),
                    v_cache: Some(v_cache),
                    idx_k_cache: Some(idx_k_cache),
                    qsa_layer_idx: Some(qsa_idx),
                    ..Default::default()
                });
                qsa_idx += 1;
            } else {
                cache_list.push(KVCache {
                    gdn_layer_idx: Some(gdn_idx),
                    ..Default::default()
                });
                gdn_idx += 1;
            }
        }

        Ok(GPUCacheInterface {
            cache_list,
            kvcache_layout: layout_items,
            #[cfg(feature = "cuda")]
            cuda_storage: None,
            gpu_blocks: None,
            gpu_states: None,
            num_gpu_blocks,
            block_bytes: geo.paged.bytes_per_block(),
            num_state_slots,
            state_bytes: geo.state.bytes_per_seq(),
            hybrid_geometry: Some(geo),
            state_geometry: Some(state_geo),
            pool_b_layout: Some(pool_b_layout),
            state_size_to_disk: geo.state.bytes_per_seq(),
            total_bytes_inference: geo.state.bytes_per_seq(),
            prefill_store_extra_state: false,
            cache_info_ready: true,
            kvcache_layout_logged: true,
            ..Default::default()
        })
    }

    fn layout_generic(
        cfg: &AttrDict,
        block_size: i64,
        max_num_seqs: usize,
        num_gpu_blocks: usize,
    ) -> Result<GPUCacheInterface, String> {
        let mut attn_module_list: Vec<AttrDict> = Vec::new();
        if let Some(list) = cfg.get_array("attn_module_list") {
            for v in list {
                attn_module_list.push(AttrDict::from_value(v.clone()));
            }
        }
        if attn_module_list.is_empty() {
            return Err("config must carry attn_module_list or layer_types".to_string());
        }
        let need_state_shape_only = block_size == -1;
        let n_layer = cfg.get_i64("num_hidden_layers").unwrap_or(0).max(0) as usize;
        let num_state_slots = get_num_state_slots(max_num_seqs);

        let mut manager =
            KVCacheManager::new(cfg, &attn_module_list, num_state_slots, num_gpu_blocks)?;
        let sb = manager.state_block.clone();

        let mut cache_list: Vec<KVCache> = Vec::new();
        let mut layout_items: Vec<(usize, usize, usize)> = Vec::new();
        if !need_state_shape_only {
            let blocksize = block_size.max(0) as usize;
            for (layer_id, _, attn) in iter_runtime_attn_modules(&attn_module_list, n_layer) {
                let (cache, layout_item) =
                    manager.process(layer_id, attn, blocksize, &cache_list)?;
                cache_list.push(cache);
                if layout_item.2 > 0 {
                    layout_items.push(layout_item);
                }
            }
            manager.finalize()?;
        }

        Ok(GPUCacheInterface {
            cache_list,
            kvcache_layout: layout_items,
            #[cfg(feature = "cuda")]
            cuda_storage: None,
            gpu_blocks: None,
            gpu_states: None,
            num_gpu_blocks,
            block_bytes: manager.kv_total_in_bytes,
            num_state_slots,
            state_bytes: manager.state_total_in_bytes,
            elastic_enabled: false,
            logical_num_blocks: num_gpu_blocks,
            committed_num_blocks: num_gpu_blocks,
            grow_chunk_blocks: 0,
            grow_chunk_bytes: 0,
            hybrid_geometry: None,
            state_geometry: None,
            pool_b_layout: None,
            tiered_kv: None,
            state_size_to_disk: sb.state_size_to_disk,
            total_bytes_inference: sb.total_bytes_inference,
            prefill_store_extra_state: Envs::dragha_engine_prefill_store_extra_state(),
            cache_info_ready: true,
            kvcache_layout_logged: !need_state_shape_only,
            swa_num_layer: sb.swa_num_layer,
            swa_bytes_per_layer_kvstore: sb.swa_bytes_per_layer_kvstore,
            swa_bytes_per_layer_kvstore_pad: sb.swa_bytes_per_layer_kvstore_pad,
            swa_bytes_per_layer_inference: sb.swa_bytes_per_layer_inference,
            swa_bytes_per_layer_inference_pad: sb.swa_bytes_per_layer_inference_pad,
            swa_block_size_inference: sb.swa_block_size_inference,
            swa_block_size_kvstore: sb.swa_block_size_kvstore,
            swa_total_bytes_inference_pad: sb.swa_total_bytes_inference_pad,
            swa_total_bytes_kvstore_pad: sb.swa_total_bytes_kvstore_pad,
        })
    }

    /// `__getitem__`.
    pub fn get(&self, layer_idx: usize) -> &KVCache {
        &self.cache_list[layer_idx]
    }

    /// `is_valid_layeridx`.
    pub fn is_valid_layeridx(&self, layer_idx: usize) -> bool {
        layer_idx < self.cache_list.len()
    }

    /// Producer layer index that owns `layer`'s `ca_cache` (`Some(layer)` when self-owned).
    pub fn ca_owner_layer(&self, layer: usize) -> Option<usize> {
        self.cache_list
            .get(layer)
            .and_then(|c| c.ca_cache.map(|_| c.ca_owner_layer.unwrap_or(layer)))
    }

    /// Producer layer index that owns `layer`'s `ica_cache` (`Some(layer)` when self-owned).
    pub fn ica_owner_layer(&self, layer: usize) -> Option<usize> {
        self.cache_list
            .get(layer)
            .and_then(|c| c.ica_cache.map(|_| c.ica_owner_layer.unwrap_or(layer)))
    }

    /// Whether `layer` owns write permission to its `ca_cache` region.
    pub fn layer_owns_ca_cache(&self, layer: usize) -> bool {
        self.ca_owner_layer(layer) == Some(layer)
    }

    /// Whether `layer` owns write permission to its `ica_cache` region.
    pub fn layer_owns_ica_cache(&self, layer: usize) -> bool {
        self.ica_owner_layer(layer) == Some(layer)
    }

    /// Collect Pool A block-slice `(offset_base, bytes_per_block)` pairs for every
    /// QSA layer (`k_cache`, `v_cache`, `idx_k_cache`).
    fn hybrid_block_slices(&self) -> Vec<(usize, usize)> {
        let mut slices = Vec::new();
        for c in &self.cache_list {
            for reg in [c.k_cache, c.v_cache, c.idx_k_cache].into_iter().flatten() {
                let per_block = reg.bytes_per_row();
                if per_block > 0 {
                    slices.push((reg.offset, per_block));
                }
            }
        }
        slices
    }

    /// `select_state_slice_to_store`: extracts a state slot from host `state_cache`.
    pub fn select_state_slice_to_store(
        &self,
        state_id: usize,
        last_hit_position: usize,
        state_cache: &[u8],
        to_ce: bool,
    ) -> Result<Option<Vec<u8>>, String> {
        if !to_ce && last_hit_position % KVSTORE_GRAIN != 0 {
            return Err(format!(
                "last_hit_position={last_hit_position} must be a multiple of KVSTORE_GRAIN={KVSTORE_GRAIN}"
            ));
        }
        if let Some(pb) = &self.pool_b_layout {
            if state_id >= pb.num_state_slots {
                return Err(format!(
                    "state_id={state_id} out of range (num_state_slots={})",
                    pb.num_state_slots
                ));
            }
            if state_cache.len() < pb.total_bytes {
                return Err(format!(
                    "state_cache length {} < expected {}",
                    state_cache.len(),
                    pb.total_bytes
                ));
            }
            let mut out = Vec::with_capacity(self.state_bytes);
            for spec in pool_b_slot_slice_specs(pb) {
                let off = spec.slot_offset(state_id);
                out.extend_from_slice(&state_cache[off..off + spec.len]);
            }
            return Ok(Some(out));
        }

        let state_size = if to_ce {
            self.total_bytes_inference
        } else {
            self.state_size_to_disk
        };
        if state_size == 0 {
            return Ok(None);
        }
        let base = state_id * self.state_bytes;
        if base + self.state_bytes > state_cache.len() {
            return Err(format!(
                "state_id={state_id} out of range: slot {state_id} ends at {} but cache is {} bytes",
                base + self.state_bytes,
                state_cache.len()
            ));
        }
        if !self.prefill_store_extra_state {
            return Ok(Some(state_cache[base..base + state_size].to_vec()));
        }

        let mut out = vec![0u8; state_size];
        select_state_slice(
            &mut out[..self.swa_total_bytes_inference_pad],
            self.swa_bytes_per_layer_inference_pad,
            &state_cache[base..base + self.swa_total_bytes_kvstore_pad],
            self.swa_bytes_per_layer_kvstore_pad,
            last_hit_position,
            self.swa_num_layer,
            self.swa_block_size_inference,
            self.swa_block_size_kvstore,
        );
        if to_ce {
            let compress_bytes = self.total_bytes_inference - self.swa_total_bytes_inference_pad;
            let compress_out = self.swa_total_bytes_inference_pad;
            let compress_in = self.swa_total_bytes_kvstore_pad;
            out[compress_out..compress_out + compress_bytes].copy_from_slice(
                &state_cache[base + compress_in..base + compress_in + compress_bytes],
            );
        }
        Ok(Some(out))
    }

    /// `load_state_from_store_to_prefill_cache`: inverse of [`Self::select_state_slice_to_store`].
    pub fn load_state_from_store_to_prefill_cache(
        &self,
        state_id: usize,
        last_hit_position: usize,
        state_tensor: &[u8],
        state_cache: &mut [u8],
    ) -> Result<(), String> {
        if let Some(pb) = &self.pool_b_layout {
            if state_id >= pb.num_state_slots {
                return Err(format!(
                    "state_id={state_id} out of range (num_state_slots={})",
                    pb.num_state_slots
                ));
            }
            if state_tensor.len() < self.state_bytes {
                return Err("state_tensor too small for hybrid state restore".into());
            }
            let mut cursor = 0usize;
            for spec in pool_b_slot_slice_specs(pb) {
                let off = spec.slot_offset(state_id);
                state_cache[off..off + spec.len]
                    .copy_from_slice(&state_tensor[cursor..cursor + spec.len]);
                cursor += spec.len;
            }
            return Ok(());
        }

        if !self.prefill_store_extra_state {
            if self.state_size_to_disk == 0 {
                return Ok(());
            }
            let base = state_id * self.state_bytes;
            state_cache[base..base + self.state_size_to_disk]
                .copy_from_slice(&state_tensor[..self.state_size_to_disk]);
            return Ok(());
        }

        let base = state_id * self.state_bytes;
        let stored_bytes = self.swa_total_bytes_kvstore_pad;
        let rotated = load_state_to_cache(
            &state_tensor[..self.swa_total_bytes_inference_pad],
            self.swa_bytes_per_layer_inference_pad,
            &state_cache[base..base + stored_bytes],
            self.swa_bytes_per_layer_kvstore_pad,
            last_hit_position,
            self.swa_num_layer,
            self.swa_block_size_inference,
            self.swa_block_size_kvstore,
        );
        state_cache[base..base + stored_bytes].copy_from_slice(&rotated);
        Ok(())
    }
}

/// CPU reference for `select_state_slice`.
#[allow(clippy::too_many_arguments)]
pub fn select_state_slice(
    out: &mut [u8],
    out_layer_stride: usize,
    cache: &[u8],
    cache_layer_stride: usize,
    last_hit_position: usize,
    num_layer: usize,
    tensor_block_size: usize,
    cache_block_size: usize,
) {
    if num_layer == 0 || tensor_block_size == 0 || cache_block_size == 0 {
        return;
    }
    let out_token_bytes = out_layer_stride / tensor_block_size;
    let cache_token_bytes = cache_layer_stride / cache_block_size;
    assert_eq!(
        out_token_bytes, cache_token_bytes,
        "state token record size must match between layouts"
    );
    let token_bytes = out_token_bytes;
    let window_start = last_hit_position.saturating_sub(tensor_block_size);
    for layer in 0..num_layer {
        let out_base = layer * out_layer_stride;
        let cache_base = layer * cache_layer_stride;
        for t in 0..tensor_block_size {
            let position = window_start + t;
            let ring_idx = position % cache_block_size;
            let src = cache_base + ring_idx * cache_token_bytes;
            let dst = out_base + t * token_bytes;
            out[dst..dst + token_bytes].copy_from_slice(&cache[src..src + token_bytes]);
        }
    }
}

/// CPU reference for `load_state_to_cache`.
#[allow(clippy::too_many_arguments)]
pub fn load_state_to_cache(
    tensor: &[u8],
    tensor_layer_stride: usize,
    cache: &[u8],
    cache_layer_stride: usize,
    last_hit_position: usize,
    num_layer: usize,
    tensor_block_size: usize,
    cache_block_size: usize,
) -> Vec<u8> {
    let mut out = cache.to_vec();
    if num_layer == 0 || tensor_block_size == 0 || cache_block_size == 0 {
        return out;
    }
    let tensor_token_bytes = tensor_layer_stride / tensor_block_size;
    let cache_token_bytes = cache_layer_stride / cache_block_size;
    assert_eq!(
        tensor_token_bytes, cache_token_bytes,
        "state token record size must match between layouts"
    );
    let window_start = last_hit_position.saturating_sub(tensor_block_size);
    for layer in 0..num_layer {
        let tensor_base = layer * tensor_layer_stride;
        let cache_base = layer * cache_layer_stride;
        for t in 0..tensor_block_size {
            let position = window_start + t;
            let ring_idx = position % cache_block_size;
            let dst = cache_base + ring_idx * cache_token_bytes;
            let src = tensor_base + t * tensor_token_bytes;
            out[dst..dst + cache_token_bytes]
                .copy_from_slice(&tensor[src..src + cache_token_bytes]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Pool B per-slot slice helpers (shared by CPU & CUDA clone_states/zero_states)
// ---------------------------------------------------------------------------

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoolBSlabKind {
    GdnSsm,
    GdnSsmScales,
    GdnConv,
    PleConv,
    PleTokenCtx,
    QsaIdxTail,
    QsaTailLen,
}

#[derive(Clone, Copy, Debug)]
struct PoolBSlotSliceSpec {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    kind: PoolBSlabKind,
    slab_global_offset: usize,
    base_in_slab: usize,
    stride: usize,
    len: usize,
}

impl PoolBSlotSliceSpec {
    fn slot_offset(&self, slot: usize) -> usize {
        self.slab_global_offset + self.base_in_slab + slot * self.stride
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn in_slab_offset(&self, slot: usize) -> usize {
        self.base_in_slab + slot * self.stride
    }
}

fn pool_b_slot_slice_specs_with_strides(
    layout: &HybridPoolBSlabLayout,
    ssm_per_layer_per_slot: usize,
    ssm_scale_per_layer_per_slot: usize,
    gdn_conv_per_layer_per_slot: usize,
    ple_conv_per_slot: usize,
    ple_token_ctx_per_slot: usize,
    qsa_idx_tail_per_layer_per_slot: usize,
    qsa_tail_len_per_layer_per_slot: usize,
) -> Vec<PoolBSlotSliceSpec> {
    let per_gdn_slabs = 2 + usize::from(ssm_scale_per_layer_per_slot > 0);
    let mut specs =
        Vec::with_capacity(per_gdn_slabs * layout.gdn_layers + 2 + 2 * layout.qsa_layers);
    for g in 0..layout.gdn_layers {
        if ssm_per_layer_per_slot > 0 {
            specs.push(PoolBSlotSliceSpec {
                kind: PoolBSlabKind::GdnSsm,
                slab_global_offset: layout.gdn_ssm_offset,
                base_in_slab: g * layout.num_state_slots * ssm_per_layer_per_slot,
                stride: ssm_per_layer_per_slot,
                len: ssm_per_layer_per_slot,
            });
        }
        if ssm_scale_per_layer_per_slot > 0 {
            specs.push(PoolBSlotSliceSpec {
                kind: PoolBSlabKind::GdnSsmScales,
                slab_global_offset: layout.gdn_ssm_scales_offset,
                base_in_slab: g * layout.num_state_slots * ssm_scale_per_layer_per_slot,
                stride: ssm_scale_per_layer_per_slot,
                len: ssm_scale_per_layer_per_slot,
            });
        }
        if gdn_conv_per_layer_per_slot > 0 {
            specs.push(PoolBSlotSliceSpec {
                kind: PoolBSlabKind::GdnConv,
                slab_global_offset: layout.gdn_conv_offset,
                base_in_slab: g * layout.num_state_slots * gdn_conv_per_layer_per_slot,
                stride: gdn_conv_per_layer_per_slot,
                len: gdn_conv_per_layer_per_slot,
            });
        }
    }
    if ple_conv_per_slot > 0 {
        specs.push(PoolBSlotSliceSpec {
            kind: PoolBSlabKind::PleConv,
            slab_global_offset: layout.ple_conv_offset,
            base_in_slab: 0,
            stride: ple_conv_per_slot,
            len: ple_conv_per_slot,
        });
    }
    if ple_token_ctx_per_slot > 0 {
        specs.push(PoolBSlotSliceSpec {
            kind: PoolBSlabKind::PleTokenCtx,
            slab_global_offset: layout.ple_token_ctx_offset,
            base_in_slab: 0,
            stride: ple_token_ctx_per_slot,
            len: ple_token_ctx_per_slot,
        });
    }
    for q in 0..layout.qsa_layers {
        if qsa_idx_tail_per_layer_per_slot > 0 {
            specs.push(PoolBSlotSliceSpec {
                kind: PoolBSlabKind::QsaIdxTail,
                slab_global_offset: layout.qsa_idx_tail_offset,
                base_in_slab: q * layout.num_state_slots * qsa_idx_tail_per_layer_per_slot,
                stride: qsa_idx_tail_per_layer_per_slot,
                len: qsa_idx_tail_per_layer_per_slot,
            });
        }
        if qsa_tail_len_per_layer_per_slot > 0 {
            specs.push(PoolBSlotSliceSpec {
                kind: PoolBSlabKind::QsaTailLen,
                slab_global_offset: layout.qsa_tail_len_offset,
                base_in_slab: q * layout.num_state_slots * qsa_tail_len_per_layer_per_slot,
                stride: qsa_tail_len_per_layer_per_slot,
                len: qsa_tail_len_per_layer_per_slot,
            });
        }
    }
    specs
}

fn pool_b_slot_slice_specs(layout: &HybridPoolBSlabLayout) -> Vec<PoolBSlotSliceSpec> {
    pool_b_slot_slice_specs_with_strides(
        layout,
        layout.ssm_per_layer_per_slot,
        layout.ssm_scale_per_layer_per_slot,
        layout.gdn_conv_per_layer_per_slot,
        layout.ple_conv_per_slot,
        layout.ple_token_ctx_per_slot,
        layout.qsa_idx_tail_per_layer_per_slot,
        layout.qsa_tail_len_per_layer_per_slot,
    )
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn pool_b_cuda_slot_slice_specs(layout: &HybridPoolBSlabLayout) -> Vec<PoolBSlotSliceSpec> {
    pool_b_slot_slice_specs_with_strides(
        layout,
        layout.cuda_ssm_per_layer_per_slot(),
        layout.cuda_ssm_scale_per_layer_per_slot(),
        layout.cuda_gdn_conv_per_layer_per_slot(),
        layout.cuda_ple_conv_per_slot(),
        layout.cuda_ple_token_ctx_per_slot(),
        layout.cuda_qsa_idx_tail_per_layer_per_slot(),
        layout.cuda_qsa_tail_len_per_layer_per_slot(),
    )
}

#[cfg(feature = "cuda")]
fn pool_b_cuda_slot_ranges(pb: &HybridPoolBCudaStorage, state_slot: usize) -> Vec<(u64, usize)> {
    pool_b_cuda_slot_slice_specs(&pb.layout)
        .into_iter()
        .map(|spec| {
            let buf = CudaCacheStorage::slab_buffer(pb, spec.kind);
            (buf.ptr + spec.in_slab_offset(state_slot) as u64, spec.len)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// CacheEngine
// ---------------------------------------------------------------------------

/// Default upper bound for auto-sized GPU-resident Pool B prefix-cache snapshot
/// slots on high-VRAM GPUs (`256` slots × ~31.6 MiB ≈ 7.9 GiB VRAM on Qwen4-35B,
/// eliminating synchronous PCIe D2H/H2D stalls on prefix-cache hits and captures).
pub const DEFAULT_PREFIX_CACHE_GPU_SLOTS: usize = 256;

/// Plan how many GPU-resident Pool B prefix-cache snapshot slots to allocate
/// out of `available_cache_bytes` (post-weight, post-active-Pool-B VRAM budget).
///
/// - When `explicit_slots == Some(0)`, returns `0` (host fallback only).
/// - When `explicit_slots == Some(n)`, caps `n` to at most 50% of
///   `available_cache_bytes` so Pool A KV cache always retains ample capacity.
/// - When `explicit_slots == None` (`auto`), enables only when
///   `prefix_cache_enabled && !low_vram` and uses at most 25% of
///   `available_cache_bytes`, capped at [`DEFAULT_PREFIX_CACHE_GPU_SLOTS`].
pub fn plan_prefix_cache_gpu_pool_b_slots(
    available_cache_bytes: usize,
    slot_bytes: usize,
    prefix_cache_enabled: bool,
    low_vram: bool,
    explicit_slots: Option<usize>,
) -> usize {
    if slot_bytes == 0 || available_cache_bytes < slot_bytes {
        return 0;
    }
    match explicit_slots {
        Some(0) => 0,
        Some(req) => {
            let max_by_vram = (available_cache_bytes / 2) / slot_bytes;
            req.min(max_by_vram)
        }
        None => {
            if !prefix_cache_enabled || low_vram {
                return 0;
            }
            let max_by_vram = (available_cache_bytes / 4) / slot_bytes;
            max_by_vram.min(DEFAULT_PREFIX_CACHE_GPU_SLOTS)
        }
    }
}

/// GPU-resident (or CPU-mirrored in tests) contiguous slab of Pool B prefix-cache
/// snapshot slots. Allows `HybridPrefixCache` capture and restore to run as async
/// device-to-device copies on `compute_stream` (~23 us on RTX PRO 6000) with zero
/// PCIe traffic and zero host stream synchronization.
#[derive(Clone, Debug, Default)]
pub struct PoolBSnapshotPool {
    pub capacity: usize,
    pub slot_bytes: usize,
    free_slots: Vec<usize>,
    host_buf: Vec<u8>,
    #[cfg(feature = "cuda")]
    cuda_buf: Option<std::sync::Arc<crate::device::cuda::CudaBuffer>>,
    #[cfg(feature = "cuda")]
    device_id: i32,
}

impl PoolBSnapshotPool {
    pub fn new_host(capacity: usize, slot_bytes: usize) -> Result<Self, String> {
        if capacity == 0 || slot_bytes == 0 {
            return Ok(Self::default());
        }
        let total = capacity
            .checked_mul(slot_bytes)
            .ok_or("PoolBSnapshotPool host size overflow")?;
        Ok(Self {
            capacity,
            slot_bytes,
            free_slots: (0..capacity).rev().collect(),
            host_buf: vec![0u8; total],
            #[cfg(feature = "cuda")]
            cuda_buf: None,
            #[cfg(feature = "cuda")]
            device_id: 0,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn new_cuda(capacity: usize, slot_bytes: usize, device_id: i32) -> Result<Self, String> {
        use crate::device::cuda::{CudaBuffer, CudaDevice};
        if capacity == 0 || slot_bytes == 0 {
            return Ok(Self::default());
        }
        let total = capacity
            .checked_mul(slot_bytes)
            .ok_or("PoolBSnapshotPool CUDA size overflow")?;
        CudaDevice::new(device_id)?;
        let buf = CudaBuffer::alloc_bytes(total).map_err(|err| {
            format!(
                "cudaMalloc for {total} B ({capacity} slots x {slot_bytes} B) of GPU Pool B prefix-cache slab on device {device_id} failed: {err}"
            )
        })?;
        Ok(Self {
            capacity,
            slot_bytes,
            free_slots: (0..capacity).rev().collect(),
            host_buf: Vec::new(),
            cuda_buf: Some(std::sync::Arc::new(buf)),
            device_id,
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn num_free(&self) -> usize {
        self.free_slots.len()
    }

    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.capacity.saturating_mul(self.slot_bytes)
    }

    pub fn allocate_slot(&mut self) -> Option<usize> {
        self.free_slots.pop()
    }

    pub fn free_slot(&mut self, slot: usize) {
        if slot < self.capacity && !self.free_slots.contains(&slot) {
            self.free_slots.push(slot);
        }
    }
}

/// `CacheEngine`.
#[derive(Clone, Debug)]
pub struct CacheEngine {
    pub max_num_seqs: usize,
    pub num_layers: usize,
    pub num_gpu_blocks: usize,
    pub gpu_cache: GPUCacheInterface,
    pub gpu_blocks: Vec<u8>,
    pub gpu_states: Vec<u8>,
    pub kvcache_layout: Vec<(usize, usize, usize)>,
    pub state_size_to_disk: usize,
    pub allocated: bool,
    pub prefix_cache_stats: PrefixCacheStats,
    pub host_kv_pool: HostKvOffloadPool,
    /// Hysteretic KV pressure state driven by `observe_kv_pressure`.
    pub kv_pressure: KvPressurePolicy,
    /// Elastic-KV plan supplied by the worker profile (`None` = prealloc).
    pub elastic_plan: Option<crate::worker::worker::ElasticKvPlan>,
    /// Optional GPU-resident Pool B snapshot pool for zero-PCIe prefix caching.
    pub pool_b_snapshot_pool: PoolBSnapshotPool,
}

/// (region_offset, bytes_per_block) for every Pool A slice, deduped (shared
/// layers reuse regions). Pool A is SoA: a block's slices live in every
/// per-layer region, so elastic grow must map one segment per slice.
pub(crate) fn elastic_block_slices(iface: &GPUCacheInterface) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    for c in &iface.cache_list {
        for r in [c.k_cache, c.v_cache, c.idx_k_cache, c.ca_cache, c.ica_cache]
            .into_iter()
            .flatten()
        {
            let per_block = r.bytes_per_row();
            if per_block > 0 {
                v.push((r.offset, per_block));
            }
        }
    }
    v.sort_unstable();
    v.dedup();
    v
}

/// Live byte intervals `[start, end)` of blocks `[0, keep_blocks)` across
/// every Pool A slice. Pure helper for VMM reclaim selection & unit tests.
pub(crate) fn elastic_live_ranges(
    slices: &[(usize, usize)],
    block_bytes: usize,
    keep_blocks: usize,
) -> Result<Vec<(usize, usize)>, String> {
    if slices.is_empty() {
        let len = keep_blocks
            .checked_mul(block_bytes)
            .ok_or("elastic live ranges overflow")?;
        return Ok(vec![(0, len)]);
    }
    let mut out = Vec::with_capacity(slices.len());
    for &(off, per) in slices {
        let len = keep_blocks
            .checked_mul(per)
            .ok_or("elastic live ranges overflow")?;
        let end = off.checked_add(len).ok_or("elastic live ranges overflow")?;
        out.push((off, end));
    }
    Ok(out)
}

/// VA segments that must be mapped for blocks `[from, to)`; checked
/// arithmetic throughout. `slices = None` falls back to a prefix mapping of
/// `block_bytes` per block (contiguous AoA layout).
pub(crate) fn elastic_segments(
    slices: Option<&[(usize, usize)]>,
    block_bytes: usize,
    from: usize,
    to: usize,
) -> Result<Vec<(usize, usize)>, String> {
    if to < from {
        return Err(format!("elastic segments: to={to} < from={from}"));
    }
    let n = to - from;
    let mut out = Vec::new();
    if let Some(slices) = slices {
        for &(off, per) in slices {
            let start = off
                .checked_add(from.checked_mul(per).ok_or("elastic segment overflow")?)
                .ok_or("elastic segment overflow")?;
            let len = n.checked_mul(per).ok_or("elastic segment overflow")?;
            if len > 0 {
                out.push((start, len));
            }
        }
    } else {
        let start = from
            .checked_mul(block_bytes)
            .ok_or("elastic segment overflow")?;
        let len = n
            .checked_mul(block_bytes)
            .ok_or("elastic segment overflow")?;
        if len > 0 {
            out.push((start, len));
        }
    }
    Ok(out)
}

/// Exact physical device bytes required by VMM to map blocks `[from, to)`
/// for a slice layout at `granularity` bytes, matching
/// [`CudaVmmBuffer::map_range`]'s granularity-aligned gap mapping. Adjacent
/// slices sharing a granularity page are merged so nothing is double-counted.
pub fn elastic_physical_bytes(
    slices: Option<&[(usize, usize)]>,
    block_bytes: usize,
    from: usize,
    to: usize,
    granularity: usize,
) -> Result<usize, String> {
    let gran = granularity.max(1);
    let segs = elastic_segments(slices, block_bytes, from, to)?;
    let mut aligned: Vec<(usize, usize)> = Vec::with_capacity(segs.len());
    for (start, len) in segs {
        if len == 0 {
            continue;
        }
        let end = start
            .checked_add(len)
            .ok_or("elastic physical bytes overflow")?;
        let a_start = start - start % gran;
        let a_end = end
            .div_ceil(gran)
            .checked_mul(gran)
            .ok_or("elastic physical bytes overflow")?;
        aligned.push((a_start, a_end));
    }
    aligned.sort_unstable();
    let mut total = 0usize;
    let mut cur: Option<(usize, usize)> = None;
    for (s, e) in aligned {
        match cur {
            None => cur = Some((s, e)),
            Some((cs, ce)) if s <= ce => cur = Some((cs, ce.max(e))),
            Some((cs, ce)) => {
                total = total
                    .checked_add(ce - cs)
                    .ok_or("elastic physical bytes overflow")?;
                cur = Some((s, e));
            }
        }
    }
    if let Some((cs, ce)) = cur {
        total = total
            .checked_add(ce - cs)
            .ok_or("elastic physical bytes overflow")?;
    }
    Ok(total)
}

#[cfg(feature = "cuda")]
fn elastic_map_and_zero(
    vmm: &std::sync::Arc<std::sync::Mutex<crate::device::cuda::ffi::CudaVmmBuffer>>,
    base: u64,
    segments: &[(usize, usize)],
) -> Result<(), String> {
    use crate::device::cuda::ffi::CudaRuntimeApi;
    {
        let mut buf = vmm
            .lock()
            .map_err(|_| "elastic KV VMM lock poisoned".to_string())?;
        for &(off, len) in segments {
            if len > 0 {
                buf.map_range(off, len)?;
            }
        }
    }
    let runtime = CudaRuntimeApi::load()?;
    let stream = std::ptr::null_mut();
    for &(off, len) in segments {
        if len > 0 {
            let rc = unsafe {
                (runtime.cuda_memset_async)(
                    (base + off as u64) as *mut _,
                    0,
                    len,
                    stream,
                )
            };
            runtime.check(rc, "cudaMemsetAsync(elastic KV chunk)")?;
        }
    }
    let rc = unsafe { (runtime.cuda_stream_synchronize)(stream) };
    runtime.check(rc, "cudaStreamSynchronize(elastic KV chunk)")
}

impl CacheEngine {
    /// `CacheEngine.__init__`.
    pub fn new(
        cache_config: &mut CacheConfig,
        cfg: &AttrDict,
        max_num_seqs: usize,
        allocate: bool,
        num_gpu_blocks: Option<usize>,
    ) -> Result<CacheEngine, String> {
        let mut attn_module_list: Vec<AttrDict> = Vec::new();
        if let Some(list) = cfg.get_array("attn_module_list") {
            for v in list {
                attn_module_list.push(AttrDict::from_value(v.clone()));
            }
        }
        let n_layer = cfg.get_i64("num_hidden_layers").unwrap_or(0).max(0) as usize;
        let num_layers = if cfg.contains_key("layer_types") {
            n_layer
        } else if !attn_module_list.is_empty() {
            iter_runtime_attn_modules(&attn_module_list, n_layer).len()
        } else {
            n_layer + Envs::dragha_engine_use_nextn_decode().max(0) as usize
        };
        let num_gpu_blocks = match num_gpu_blocks {
            Some(v) => v,
            None => cache_config.num_gpu_blocks.unwrap_or(0).max(0) as usize,
        };

        let mut engine = CacheEngine {
            max_num_seqs,
            num_layers,
            num_gpu_blocks,
            gpu_cache: GPUCacheInterface::default(),
            gpu_blocks: Vec::new(),
            gpu_states: Vec::new(),
            kvcache_layout: Vec::new(),
            state_size_to_disk: 0,
            allocated: false,
            prefix_cache_stats: PrefixCacheStats::default(),
            host_kv_pool: HostKvOffloadPool::from_env(),
            kv_pressure: KvPressurePolicy::default(),
            elastic_plan: None,
            pool_b_snapshot_pool: PoolBSnapshotPool::default(),
        };
        if allocate {
            engine.do_allocate_kv_cache(cache_config, cfg)?;
        }
        Ok(engine)
    }

    /// `get_block_shape`: total bytes of one block across all layers.
    pub fn get_block_shape(cfg: &AttrDict, block_size: usize) -> Result<usize, String> {
        Ok(GPUCacheInterface::layout(cfg, block_size as i64, 0, 0)?.block_bytes)
    }

    /// Bytes of one KV block (as laid out for this engine).
    pub fn block_bytes(&self) -> usize {
        self.gpu_cache.block_bytes
    }

    /// Bytes held by the KV pages and the state cache, device or host.
    pub fn allocated_bytes(&self) -> (usize, usize) {
        #[cfg(feature = "cuda")]
        if let Some(storage) = &self.gpu_cache.cuda_storage {
            return (storage.blocks.byte_len, storage.total_state_bytes());
        }
        (self.gpu_blocks.len(), self.gpu_states.len())
    }

    /// Whether persistent CUDA KV/state buffers are attached.
    pub fn cuda_cache_allocated(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.gpu_cache.cuda_storage.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// `get_kvcache_layout`: per-layer `(layer_id, kv_offset, kv_length)`.
    pub fn get_kvcache_layout(
        cfg: &AttrDict,
        block_size: usize,
    ) -> Result<(Vec<(usize, usize, usize)>, usize), String> {
        let iface = GPUCacheInterface::layout(cfg, block_size as i64, 0, 0)?;
        Ok((iface.kvcache_layout, iface.state_size_to_disk))
    }

    /// `get_state_shape`: `(num_state_slots, bytes_of_state_per_slot)`.
    pub fn get_state_shape(cfg: &AttrDict, max_num_seqs: usize) -> Result<(usize, usize), String> {
        let iface = GPUCacheInterface::layout(cfg, -1, max_num_seqs, 0)?;
        Ok((iface.num_state_slots, iface.state_bytes))
    }

    /// `get_cache_block_size`.
    pub fn get_cache_block_size(block_size: usize, cfg: &AttrDict) -> Result<usize, String> {
        CacheEngine::get_block_shape(cfg, block_size)
    }

    /// `do_allocate_kv_cache` (host buffers for CPU execution/tests).
    pub fn do_allocate_kv_cache(
        &mut self,
        cache_config: &mut CacheConfig,
        cfg: &AttrDict,
    ) -> Result<(), String> {
        let block_size = cache_config.block_size.max(0) as usize;
        let iface = GPUCacheInterface::layout(
            cfg,
            block_size as i64,
            self.max_num_seqs,
            self.num_gpu_blocks,
        )?;
        self.gpu_blocks = vec![0u8; self.num_gpu_blocks * iface.block_bytes];
        self.gpu_states = vec![0u8; iface.num_state_slots * iface.state_bytes];
        self.install_layout(cache_config, iface);
        Ok(())
    }

    /// Allocate Pool A and Pool B storage on the specified physical GPU.
    #[cfg(feature = "cuda")]
    pub fn allocate_cuda_cache(
        &mut self,
        cache_config: &mut CacheConfig,
        cfg: &AttrDict,
        device_id: i32,
    ) -> Result<(), String> {
        use crate::device::cuda::ffi::CudaRuntimeApi;
        use crate::device::cuda::{CudaBuffer, CudaDevice};
        use std::sync::{Arc, Mutex};

        let mut iface = GPUCacheInterface::layout(
            cfg,
            cache_config.block_size.max(0),
            self.max_num_seqs,
            self.num_gpu_blocks,
        )?;
        if iface.block_bytes > 0 && self.num_gpu_blocks == 0 {
            return Err(format!(
                "CUDA KV cache needs at least one block: num_gpu_blocks=0, block_bytes={} B; \
                 run profile_num_available_blocks before init_cache_engine",
                iface.block_bytes
            ));
        }
        // QSA index-resident tiered KV planning (`DRAGHAENGINE_QSA_TIERED_KV`).
        let tiered_setup = if let Some(geo) = iface.hybrid_geometry.as_ref() {
            let mode = crate::worker::qsa_tiered_kv::QsaTieredKvMode::parse(
                &crate::environ::Envs::dragha_engine_qsa_tiered_kv(),
            )?;
            if mode.is_enabled() && iface.block_bytes > 0 && self.num_gpu_blocks > 0 {
                let tgeom = crate::worker::qsa_tiered_kv::QsaTieredGeometry::from_hybrid(
                    geo,
                    self.num_gpu_blocks,
                );
                let cold_full = tgeom
                    .kv_block_bytes_total()
                    .saturating_mul(self.num_gpu_blocks);
                let tcfg =
                    crate::worker::qsa_tiered_kv::QsaTieredKvConfig::from_env(cold_full)?;
                let tplan = crate::worker::qsa_tiered_kv::plan_qsa_tiered_kv(&tgeom, &tcfg)?;
                Some((tgeom, tplan))
            } else {
                None
            }
        } else {
            None
        };
        let tiered_active_plan = tiered_setup
            .as_ref()
            .and_then(|(_, p)| if p.active { Some(p.clone()) } else { None });
        let tiered_active = tiered_active_plan.is_some();

        // Elastic mode: fail loudly if requested without a worker-supplied
        // plan — never silently fall back to full pre-allocation. Tiered KV
        // maps its own bounded hot K/V slabs + full idx upfront, so it
        // supersedes elastic growth when active.
        let elastic_plan = if crate::environ::Envs::dragha_engine_kv_elastic_growth() && !tiered_active {
            let plan = self.elastic_plan.clone().ok_or_else(|| {
                "DRAGHAENGINE_KV_ELASTIC_GROWTH=1 but no ElasticKvPlan was supplied by the worker \
                 profile; refusing to silently pre-allocate the full pool — run \
                 profile_num_available_blocks on a load_format=cuda worker, or unset the flag"
                    .to_string()
            })?;
            if plan.logical_blocks != self.num_gpu_blocks || plan.block_bytes != iface.block_bytes {
                return Err(format!(
                    "elastic KV plan mismatch: logical={} blocks x {} B but engine \
                     sized {} blocks x {} B",
                    plan.logical_blocks, plan.block_bytes, self.num_gpu_blocks, iface.block_bytes
                ));
            }
            Some(plan)
        } else {
            None
        };
        let block_bytes = self
            .num_gpu_blocks
            .checked_mul(iface.block_bytes)
            .ok_or("CUDA KV cache size overflow")?;
        let state_bytes = iface
            .num_state_slots
            .checked_mul(iface.state_bytes)
            .ok_or("CUDA state cache size overflow")?;

        CudaDevice::new(device_id)?;
        let runtime = CudaRuntimeApi::load()?;
        let stream = std::ptr::null_mut();
        let mut vmm: Option<Arc<Mutex<crate::device::cuda::ffi::CudaVmmBuffer>>> = None;
        let blocks = if let Some(tplan) = &tiered_active_plan {
            let vmm_arc = Arc::new(Mutex::new(
                crate::device::cuda::ffi::CudaVmmBuffer::reserve(device_id, block_bytes)
                    .map_err(|e| {
                        format!(
                            "tiered KV VMM reservation of {block_bytes} B on device {device_id} failed: {e}"
                        )
                    })?,
            ));
            let base = vmm_arc
                .lock()
                .map_err(|_| "tiered KV VMM lock poisoned".to_string())?
                .ptr;
            let mut segments = Vec::new();
            for cache in &iface.cache_list {
                for (reg_opt, is_idx) in [
                    (cache.k_cache, false),
                    (cache.v_cache, false),
                    (cache.idx_k_cache, true),
                ] {
                    if let Some(reg) = reg_opt {
                        let mapped_blocks = if is_idx {
                            self.num_gpu_blocks
                        } else {
                            tplan.hot_blocks
                        };
                        let len = mapped_blocks
                            .checked_mul(reg.bytes_per_row())
                            .ok_or("tiered KV mapped segment overflow")?;
                        if len > 0 {
                            segments.push((reg.offset, len));
                        }
                    }
                }
            }
            elastic_map_and_zero(&vmm_arc, base, &segments)?;
            vmm = Some(vmm_arc);
            CudaBuffer::non_owning(base, block_bytes, device_id)
        } else if let Some(plan) = &elastic_plan {
            let vmm_arc = Arc::new(Mutex::new(
                crate::device::cuda::ffi::CudaVmmBuffer::reserve(device_id, block_bytes)
                    .map_err(|e| {
                        format!(
                            "elastic KV VMM reservation of {block_bytes} B on device \
                             {device_id} failed: {e}; disable DRAGHAENGINE_KV_ELASTIC_GROWTH for \
                             the fixed pre-allocation path"
                        )
                    })?,
            ));
            let base = vmm_arc
                .lock()
                .map_err(|_| "elastic KV VMM lock poisoned".to_string())?
                .ptr;
            let slices = elastic_block_slices(&iface);
            let segments = elastic_segments(
                if slices.is_empty() {
                    None
                } else {
                    Some(slices.as_slice())
                },
                iface.block_bytes,
                0,
                plan.initial_blocks,
            )?;
            elastic_map_and_zero(&vmm_arc, base, &segments)?;
            vmm = Some(vmm_arc);
            CudaBuffer::non_owning(base, plan.initial_bytes(), device_id)
        } else {
            let blocks = CudaBuffer::alloc_bytes(block_bytes).map_err(|err| {
                format!(
                    "cudaMalloc for {block_bytes} B of Pool A KV cache on device {device_id} failed: {err}"
                )
            })?;
            if blocks.byte_len != 0 {
                let status = unsafe {
                    (runtime.cuda_memset_async)(blocks.ptr as *mut _, 0, blocks.byte_len, stream)
                };
                runtime.check(status, "cudaMemsetAsync(Pool A)")?;
            }
            blocks
        };

        let (states, hybrid_pool_b) = if let Some(pb_layout) = iface.pool_b_layout {
            let alloc_zero = |name: &str, len: usize| -> Result<Arc<CudaBuffer>, String> {
                let buf = CudaBuffer::alloc_bytes(len).map_err(|err| {
                    format!("cudaMalloc for {len} B of Pool B {name} on device {device_id} failed: {err}")
                })?;
                if buf.byte_len != 0 {
                    let status = unsafe {
                        (runtime.cuda_memset_async)(buf.ptr as *mut _, 0, buf.byte_len, stream)
                    };
                    runtime.check(status, "cudaMemsetAsync(Pool B)")?;
                }
                Ok(Arc::new(buf))
            };
            let gdn_ssm_scales = if pb_layout.gdn_ssm_scales_bytes > 0 {
                Some(alloc_zero("gdn_ssm_scales", pb_layout.gdn_ssm_scales_bytes)?)
            } else {
                None
            };
            let pool_b = HybridPoolBCudaStorage {
                gdn_ssm_state: alloc_zero("gdn_ssm_state", pb_layout.gdn_ssm_bytes)?,
                gdn_ssm_scales,
                gdn_conv_state: alloc_zero("gdn_conv_state", pb_layout.cuda_gdn_conv_bytes())?,
                ple_conv_state: alloc_zero("ple_conv_state", pb_layout.cuda_ple_conv_bytes())?,
                ple_token_ctx: alloc_zero("ple_token_ctx", pb_layout.ple_token_ctx_bytes)?,
                qsa_idx_tail: alloc_zero("qsa_idx_tail", pb_layout.cuda_qsa_idx_tail_bytes())?,
                qsa_tail_len: alloc_zero("qsa_tail_len", pb_layout.qsa_tail_len_bytes)?,
                layout: pb_layout,
            };
            (None, Some(pool_b))
        } else {
            let states = CudaBuffer::alloc_bytes(state_bytes).map_err(|err| {
                format!(
                    "cudaMalloc for {state_bytes} B of state cache on device {device_id} failed: {err}"
                )
            })?;
            if states.byte_len != 0 {
                let status = unsafe {
                    (runtime.cuda_memset_async)(states.ptr as *mut _, 0, states.byte_len, stream)
                };
                runtime.check(status, "cudaMemsetAsync(state cache)")?;
            }
            (Some(Arc::new(states)), None)
        };

        let status = unsafe { (runtime.cuda_stream_synchronize)(stream) };
        runtime.check(status, "cudaStreamSynchronize(cache allocation)")?;
        let kv_dtype = iface
            .hybrid_geometry
            .map(|g| g.paged.kv_storage.as_str())
            .unwrap_or("bf16");
        crate::logger::init_logger("dragha_engine.worker").info(
            file!(),
            line!(),
            &format!(
                "CUDA cache allocation on device {device_id}: {} blocks x {} B = {} MiB Pool A (kv_dtype={kv_dtype}), \
                 {} state slots x {} B = {} MiB Pool B",
                self.num_gpu_blocks,
                iface.block_bytes,
                block_bytes / (1 << 20),
                iface.num_state_slots,
                iface.state_bytes,
                state_bytes / (1 << 20),
            ),
        );
        iface.elastic_enabled = elastic_plan.is_some() && !tiered_active;
        iface.logical_num_blocks = self.num_gpu_blocks;
        iface.committed_num_blocks = if tiered_active {
            self.num_gpu_blocks
        } else {
            elastic_plan
                .as_ref()
                .map_or(self.num_gpu_blocks, |p| p.initial_blocks)
        };
        iface.grow_chunk_blocks = elastic_plan.as_ref().map_or(0, |p| p.grow_chunk_blocks);
        iface.grow_chunk_bytes = elastic_plan.as_ref().map_or(0, |p| p.grow_chunk_bytes);
        if let Some(plan) = &elastic_plan {
            crate::logger::init_logger("dragha_engine.worker").info(
                file!(),
                line!(),
                &format!(
                    "elastic KV cache on device {device_id}: logical={} blocks ({} MiB virtual), \
                     committed={} blocks ({} MiB), chunk={} blocks ({} MiB), budget ceiling={} blocks",
                    plan.logical_blocks,
                    block_bytes / (1 << 20),
                    plan.initial_blocks,
                    plan.initial_bytes() / (1 << 20),
                    plan.grow_chunk_blocks,
                    plan.grow_chunk_bytes / (1 << 20),
                    plan.budget_blocks
                ),
            );
        }
        iface.cuda_storage = Some(CudaCacheStorage {
            device_id,
            blocks: Arc::new(blocks),
            states,
            hybrid_pool_b,
            vmm,
        });
        if let Some((tgeom, tplan)) = tiered_setup {
            if tplan.active {
                let base_ptr = iface
                    .cuda_storage
                    .as_ref()
                    .map(|s| s.blocks.ptr)
                    .unwrap_or(0);
                let runtime = crate::worker::qsa_tiered_kv::QsaTieredKvRuntime::new_cuda(
                    tplan.clone(),
                    tgeom,
                    device_id,
                    base_ptr,
                    &iface,
                )?;
                crate::logger::init_logger("dragha_engine.worker").info(
                    file!(),
                    line!(),
                    &format!(
                        "tiered QSA KV active: mode={} backing={} logical_blocks={} hot_blocks={} \
                         idx_hbm={} MiB hot_kv_hbm={} MiB total_hbm={} MiB ({} B/token, full={} B/token) \
                         ram_budget={} MiB disk_budget={} MiB",
                        tplan.mode.as_str(),
                        tplan.backing.as_str(),
                        tplan.logical_blocks,
                        tplan.hot_blocks,
                        tplan.idx_hbm_bytes / (1 << 20),
                        tplan.hot_kv_bytes / (1 << 20),
                        tplan.total_hbm_bytes / (1 << 20),
                        tplan.effective_hbm_bytes_per_token,
                        tplan.full_hbm_bytes
                            / (tplan.logical_blocks.max(1)
                                * (cache_config.block_size.max(0) as usize).max(1)),
                        tplan.cold_ram_budget_bytes / (1 << 20),
                        tplan.cold_disk_budget_bytes / (1 << 20),
                    ),
                );
                iface.tiered_kv = Some(Arc::new(Mutex::new(runtime)));
            } else if tplan.mode.is_enabled() {
                crate::logger::init_logger("dragha_engine.worker").info(
                    file!(),
                    line!(),
                    &format!(
                        "tiered QSA KV mode={} inactive: full K/V ({} blocks) fits in hot budget ({} MiB)",
                        tplan.mode.as_str(),
                        tplan.logical_blocks,
                        tplan.hot_blocks,
                    ),
                );
            }
        }
        self.gpu_blocks = Vec::new();
        self.gpu_states = Vec::new();
        self.install_layout(cache_config, iface);
        Ok(())
    }

    fn install_layout(&mut self, cache_config: &mut CacheConfig, iface: GPUCacheInterface) {
        self.kvcache_layout = iface.kvcache_layout.clone();
        self.state_size_to_disk = iface.state_size_to_disk;

        cache_config.bytes_of_state_per_seqs = Some(iface.state_bytes as i64);
        cache_config.num_state_seqs = Some(iface.num_state_slots as i64);
        cache_config.bytes_per_block = Some(iface.block_bytes as i64);

        self.gpu_cache = iface;
        self.allocated = true;
    }

    /// Grow the committed elastic KV pool to at least `target_blocks`, in
    /// `grow_chunk_blocks` increments, capped by the logical capacity and the
    /// VRAM budget watermark from the plan. Returns the new committed count.
    /// On failure returns `Err` (already-mapped ranges stay mapped, so a retry
    /// is idempotent) — never panics, never moves live KV.
    pub fn grow_kv_cache(&mut self, target_blocks: usize) -> Result<usize, String> {
        if self.gpu_cache.tiered_kv_active() {
            // Tiered KV maps logical idx blocks + bounded hot K/V slabs up
            // front; elastic VMM growth is superseded.
            return Ok(self.gpu_cache.committed_num_blocks);
        }
        if !self.gpu_cache.elastic_enabled {
            return Err(
                "elastic KV growth is not enabled for this cache \
                 (set DRAGHAENGINE_KV_ELASTIC_GROWTH=1 with load_format=cuda)"
                    .into(),
            );
        }
        let plan = self
            .elastic_plan
            .clone()
            .ok_or("elastic KV growth requested but no ElasticKvPlan is attached")?;
        if target_blocks > plan.logical_blocks {
            return Err(format!(
                "elastic KV growth to {target_blocks} blocks exceeds logical capacity \
                 {} blocks ({} tokens); lower --max-model-len",
                plan.logical_blocks, plan.max_model_len_tokens
            ));
        }
        let committed = self.gpu_cache.committed_num_blocks;
        if target_blocks <= committed {
            return Ok(committed);
        }
        if target_blocks > plan.budget_blocks {
            return Err(format!(
                "elastic KV growth to {target_blocks} blocks exceeds the VRAM budget watermark of {} blocks; free device memory, raise --gpu-memory-utilization, or lower --max-model-len",
                plan.budget_blocks
            ));
        }
        #[cfg(feature = "cuda")]
        {
            use std::sync::Arc;
            let effective = target_blocks
                .checked_next_multiple_of(plan.grow_chunk_blocks.max(1))
                .unwrap_or(usize::MAX)
                .min(plan.logical_blocks)
                .min(plan.budget_blocks);
            let slices = elastic_block_slices(&self.gpu_cache);
            let segments = elastic_segments(
                if slices.is_empty() {
                    None
                } else {
                    Some(slices.as_slice())
                },
                self.gpu_cache.block_bytes,
                committed,
                effective,
            )?;
            let (vmm, base) = {
                let s = self
                    .gpu_cache
                    .cuda_storage
                    .as_ref()
                    .ok_or("elastic KV storage has no VMM backing")?;
                (
                    s.vmm
                        .clone()
                        .ok_or("elastic KV storage has no VMM backing")?,
                    s.blocks.ptr,
                )
            };
            elastic_map_and_zero(&vmm, base, &segments)?;
            let effective_bytes = effective
                .checked_mul(plan.block_bytes)
                .ok_or("elastic KV committed byte size overflows usize")?;
            let s = self
                .gpu_cache
                .cuda_storage
                .as_mut()
                .expect("checked above");
            s.blocks = Arc::new(crate::device::cuda::CudaBuffer::non_owning(
                base,
                effective_bytes,
                s.device_id,
            ));
            self.gpu_cache.committed_num_blocks = effective;
            return Ok(effective);
        }
        #[cfg(not(feature = "cuda"))]
        Err("elastic KV growth requires a CUDA build with VMM storage".into())
    }

    /// Reclaim unused tail of an elastic KV pool by unmapping mapped VMM
    /// handles that do not overlap blocks `[0, keep_blocks)`. Keeps the VA
    /// reservation intact so a later grow re-maps the gaps in place. Returns
    /// `(new_committed_blocks, bytes_unmapped)`; never unmaps live blocks.
    pub fn shrink_kv_cache(&mut self, keep_blocks: usize) -> Result<(usize, usize), String> {
        if self.gpu_cache.tiered_kv_active() {
            return Ok((self.gpu_cache.committed_num_blocks, 0));
        }
        if !self.gpu_cache.elastic_enabled {
            return Err(
                "elastic KV reclaim is not enabled for this cache \
                 (set DRAGHAENGINE_KV_ELASTIC_GROWTH=1 with load_format=cuda)"
                    .into(),
            );
        }
        let plan = self
            .elastic_plan
            .clone()
            .ok_or("elastic KV shrink requested but no ElasticKvPlan is attached")?;
        let committed = self.gpu_cache.committed_num_blocks;
        if keep_blocks >= committed {
            return Ok((committed, 0));
        }
        let slices = elastic_block_slices(&self.gpu_cache);
        let live_ranges = elastic_live_ranges(
            if slices.is_empty() { &[] } else { &slices },
            self.gpu_cache.block_bytes,
            keep_blocks,
        )?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (&plan, &live_ranges);
        }
        #[cfg(feature = "cuda")]
        {
            use std::sync::Arc;
            let (vmm, base, device_id) = {
                let s = self
                    .gpu_cache
                    .cuda_storage
                    .as_ref()
                    .ok_or("elastic KV storage has no VMM backing")?;
                (
                    s.vmm
                        .clone()
                        .ok_or("elastic KV storage has no VMM backing")?,
                    s.blocks.ptr,
                    s.device_id,
                )
            };
            let unmapped = {
                let mut buf = vmm
                    .lock()
                    .map_err(|_| "elastic KV VMM lock poisoned".to_string())?;
                buf.unmap_outside_live_ranges(&live_ranges)?
            };
            let effective_bytes = keep_blocks
                .checked_mul(plan.block_bytes)
                .ok_or("elastic KV committed byte size overflows usize")?;
            let s = self
                .gpu_cache
                .cuda_storage
                .as_mut()
                .expect("checked above");
            s.blocks = Arc::new(crate::device::cuda::CudaBuffer::non_owning(
                base,
                effective_bytes,
                device_id,
            ));
            self.gpu_cache.committed_num_blocks = keep_blocks;
            return Ok((keep_blocks, unmapped));
        }
        #[cfg(not(feature = "cuda"))]
        Err("elastic KV shrink requires a CUDA build with VMM storage".into())
    }

    /// True when tiered QSA KV is active (see `GPUCacheInterface::tiered_kv_active`).
    pub fn tiered_kv_active(&self) -> bool {
        self.gpu_cache.tiered_kv_active()
    }

    /// Tiered QSA KV metrics, if `DRAGHAENGINE_QSA_TIERED_KV` is active.
    pub fn tiered_kv_metrics(&self) -> Option<crate::worker::qsa_tiered_kv::TieredKvMetrics> {
        self.gpu_cache.tiered_kv_metrics()
    }

    /// Physical bytes currently mapped by the elastic VMM backing, if any.
    pub fn mapped_physical_bytes(&self) -> Option<usize> {
        #[cfg(feature = "cuda")]
        if let Some(storage) = &self.gpu_cache.cuda_storage {
            if let Some(vmm) = &storage.vmm {
                return vmm.lock().ok().map(|b| b.mapped_bytes());
            }
        }
        None
    }

    /// Compute the first valid token index for sliding-window attention (SWA).
    pub fn swa_valid_start(seq_len: usize, window_size: usize) -> usize {
        if window_size == 0 {
            return seq_len;
        }
        seq_len.saturating_sub(window_size)
    }

    /// Record a prefix-cache lookup hit or miss.
    pub fn record_prefix_cache_access(&mut self, hit: bool) {
        if hit {
            self.prefix_cache_stats.hits += 1;
        } else {
            self.prefix_cache_stats.misses += 1;
        }
    }

    /// Return accumulated prefix-cache hit/miss statistics.
    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache_stats
    }

    /// Configure the bounded Host-RAM secondary KV offload pool in bytes.
    /// Passing `0` disables the pool (after evicting/removing cached entries).
    pub fn configure_host_kv_cache(&mut self, host_kv_cache_bytes: usize) {
        if host_kv_cache_bytes == 0 {
            self.host_kv_pool.disable();
        } else {
            self.host_kv_pool.set_capacity_bytes(host_kv_cache_bytes);
        }
    }

    /// Return current Host-RAM secondary KV offload telemetry.
    pub fn host_kv_metrics(&self) -> HostKvOffloadMetrics {
        self.host_kv_pool.metrics()
    }

    /// Refresh the auto host-RAM budget from current system memory. Shrinks the
    /// pool (spilling to disk when configured) if the host is under pressure.
    pub fn refresh_host_kv_pressure(&mut self) {
        self.host_kv_pool.refresh_auto_capacity();
    }

    /// Protect a cached prefix block hash from LRU eviction.
    pub fn pin_host_kv_block(&mut self, content_hash: u64) {
        self.host_kv_pool.pin(content_hash);
    }

    /// Release a previously pinned cached prefix block hash.
    pub fn unpin_host_kv_block(&mut self, content_hash: u64) {
        self.host_kv_pool.unpin(content_hash);
    }

    /// Observe free/total GPU KV blocks and update the hysteretic pressure
    /// level. `Normal` keeps the fast path (graphs + MTP-2) untouched.
    pub fn observe_kv_pressure(
        &mut self,
        free_blocks: usize,
        total_blocks: usize,
    ) -> KvPressureLevel {
        let level = self.kv_pressure.observe(free_blocks, total_blocks);
        if level != KvPressureLevel::Normal {
            self.host_kv_pool.refresh_auto_capacity();
        }
        level
    }

    /// Current KV pressure level.
    pub fn kv_pressure_level(&self) -> KvPressureLevel {
        self.kv_pressure.level()
    }

    /// Plan which inactive KV blocks to spill to the host tier under pressure.
    pub fn plan_kv_spill(
        &self,
        candidates: &[KvBlockCandidate],
        current_free_blocks: usize,
        target_free_blocks: usize,
        now_step: u64,
    ) -> KvSpillPlan {
        crate::worker::kv_pressure::plan_kv_spill(
            self.kv_pressure.level(),
            candidates,
            current_free_blocks,
            target_free_blocks,
            self.kv_pressure.config(),
            now_step,
        )
    }

    /// Apply a spill plan: D2H copy each victim into the host RAM/disk tier.
    ///
    /// Returns only the blocks that were successfully copied; the caller may
    /// then release exactly those GPU block ids back to the block manager.
    pub fn apply_kv_spill(&mut self, plan: &KvSpillPlan) -> KvSpillOutcome {
        let mut outcome = KvSpillOutcome::default();
        for v in &plan.victims {
            match self.demote_gpu_block_to_host(
                v.block_id,
                v.content_hash,
                v.prefix_depth,
                v.priority,
            ) {
                Ok(true) => {
                    outcome.demoted_blocks += 1;
                    outcome.demoted_bytes = outcome.demoted_bytes.saturating_add(v.bytes);
                }
                Ok(false) => outcome.failed.push((
                    v.block_id,
                    v.content_hash,
                    "host KV tier has no free capacity or is disabled".to_string(),
                )),
                Err(e) => outcome.failed.push((v.block_id, v.content_hash, e)),
            }
        }
        outcome
    }

    /// Demote a VRAM KV block payload into the secondary Host-RAM KV pool.
    pub fn demote_gpu_block_to_host(
        &mut self,
        gpu_block_id: usize,
        content_hash: u64,
        prefix_depth: usize,
        priority: u8,
    ) -> Result<bool, String> {
        let block_bytes = self.gpu_cache.block_bytes;
        // Refresh the auto RAM budget (system RAM pressure) before copying so a
        // shrink under host pressure is reflected immediately.
        self.host_kv_pool.refresh_auto_capacity();
        if block_bytes == 0 || !self.host_kv_pool.is_enabled() {
            return Ok(false);
        }
        if gpu_block_id >= self.num_gpu_blocks {
            return Err(format!(
                "gpu_block_id {gpu_block_id} out of range (num_gpu_blocks={})",
                self.num_gpu_blocks
            ));
        }
        if self.gpu_cache.tiered_kv_active() {
            return Err(
                "host KV block demotion is not supported while tiered QSA KV is active \
                 (DRAGHAENGINE_QSA_TIERED_KV); the tiered cold store owns spilled K/V"
                    .into(),
            );
        }

        let mut payload = vec![0u8; block_bytes];

        #[cfg(feature = "cuda")]
        if let Some(storage) = &self.gpu_cache.cuda_storage {
            use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_DEVICE_TO_HOST};
            use crate::device::cuda::CudaDevice;

            CudaDevice::new(storage.device_id)?;
            let runtime = CudaRuntimeApi::load()?;
            let stream = std::ptr::null_mut();

            if self.gpu_cache.hybrid_geometry.is_some() {
                let slices = self.gpu_cache.hybrid_block_slices();
                let mut cursor = 0usize;
                for (region_off, per_block) in slices {
                    let src_ptr = storage.blocks.ptr + (region_off + gpu_block_id * per_block) as u64;
                    let status = unsafe {
                        (runtime.cuda_memcpy_async)(
                            payload[cursor..cursor + per_block].as_mut_ptr() as *mut _,
                            src_ptr as *const _,
                            per_block,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            stream,
                        )
                    };
                    runtime.check(status, "cudaMemcpyAsync(D2H hybrid KV demote)")?;
                    cursor += per_block;
                }
            } else {
                if (gpu_block_id + 1).saturating_mul(block_bytes) > storage.blocks.byte_len {
                    return Err("CUDA cache block offset exceeds allocation".into());
                }
                let src_ptr = storage.blocks.ptr + (gpu_block_id * block_bytes) as u64;
                let status = unsafe {
                    (runtime.cuda_memcpy_async)(
                        payload.as_mut_ptr() as *mut _,
                        src_ptr as *const _,
                        block_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    )
                };
                runtime.check(status, "cudaMemcpyAsync(D2H host KV demote)")?;
            }
            let status = unsafe { (runtime.cuda_stream_synchronize)(stream) };
            runtime.check(status, "cudaStreamSynchronize(D2H host KV demote)")?;
            return Ok(self
                .host_kv_pool
                .demote_block(content_hash, payload, prefix_depth, priority));
        }

        if self.gpu_cache.hybrid_geometry.is_some() {
            let slices = self.gpu_cache.hybrid_block_slices();
            let mut cursor = 0usize;
            for (region_off, per_block) in slices {
                let start = region_off + gpu_block_id * per_block;
                if start + per_block > self.gpu_blocks.len() {
                    return Err("CPU hybrid KV block buffer too small for demotion".into());
                }
                payload[cursor..cursor + per_block]
                    .copy_from_slice(&self.gpu_blocks[start..start + per_block]);
                cursor += per_block;
            }
        } else {
            let start = gpu_block_id * block_bytes;
            if start + block_bytes > self.gpu_blocks.len() {
                return Err("CPU KV block buffer too small for demotion".into());
            }
            payload.copy_from_slice(&self.gpu_blocks[start..start + block_bytes]);
        }
        Ok(self
            .host_kv_pool
            .demote_block(content_hash, payload, prefix_depth, priority))
    }

    /// Promote a matching KV block payload from the secondary Host-RAM pool back
    /// into `dst_gpu_block_id` on GPU.
    pub fn promote_host_block_to_gpu(
        &mut self,
        content_hash: u64,
        dst_gpu_block_id: usize,
    ) -> Result<bool, String> {
        let block_bytes = self.gpu_cache.block_bytes;
        if block_bytes == 0 || !self.host_kv_pool.is_enabled() {
            return Ok(false);
        }
        if dst_gpu_block_id >= self.num_gpu_blocks {
            return Err(format!(
                "dst_gpu_block_id {dst_gpu_block_id} out of range (num_gpu_blocks={})",
                self.num_gpu_blocks
            ));
        }
        if self.gpu_cache.tiered_kv_active() {
            return Err(
                "host KV block promotion is not supported while tiered QSA KV is active \
                 (DRAGHAENGINE_QSA_TIERED_KV); the tiered cold store owns spilled K/V"
                    .into(),
            );
        }

        let Some(payload) = self.host_kv_pool.promote_block(content_hash) else {
            self.record_prefix_cache_access(false);
            return Ok(false);
        };
        if payload.len() != block_bytes {
            return Err(format!(
                "host KV payload length mismatch: expected {block_bytes}, got {}",
                payload.len()
            ));
        }

        #[cfg(feature = "cuda")]
        if let Some(storage) = &self.gpu_cache.cuda_storage {
            use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};
            use crate::device::cuda::CudaDevice;

            CudaDevice::new(storage.device_id)?;
            let runtime = CudaRuntimeApi::load()?;
            let stream = std::ptr::null_mut();
            if self.gpu_cache.hybrid_geometry.is_some() {
                let slices = self.gpu_cache.hybrid_block_slices();
                let mut cursor = 0usize;
                for (region_off, per_block) in slices {
                    let dst_ptr =
                        storage.blocks.ptr + (region_off + dst_gpu_block_id * per_block) as u64;
                    let status = unsafe {
                        (runtime.cuda_memcpy_async)(
                            dst_ptr as *mut _,
                            payload[cursor..cursor + per_block].as_ptr() as *const _,
                            per_block,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            stream,
                        )
                    };
                    runtime.check(status, "cudaMemcpyAsync(H2D hybrid KV promote)")?;
                    cursor += per_block;
                }
            } else {
                if (dst_gpu_block_id + 1).saturating_mul(block_bytes) > storage.blocks.byte_len {
                    return Err("CUDA cache block offset exceeds allocation".into());
                }
                let dst_ptr = storage.blocks.ptr + (dst_gpu_block_id * block_bytes) as u64;
                let status = unsafe {
                    (runtime.cuda_memcpy_async)(
                        dst_ptr as *mut _,
                        payload.as_ptr() as *const _,
                        block_bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    )
                };
                runtime.check(status, "cudaMemcpyAsync(H2D host KV promote)")?;
            }
            let status = unsafe { (runtime.cuda_stream_synchronize)(stream) };
            runtime.check(status, "cudaStreamSynchronize(H2D host KV promote)")?;
            self.record_prefix_cache_access(true);
            return Ok(true);
        }

        if self.gpu_cache.hybrid_geometry.is_some() {
            let slices = self.gpu_cache.hybrid_block_slices();
            let mut cursor = 0usize;
            for (region_off, per_block) in slices {
                let dst_start = region_off + dst_gpu_block_id * per_block;
                if dst_start + per_block > self.gpu_blocks.len() {
                    return Err("CPU hybrid KV block buffer too small for promotion".into());
                }
                self.gpu_blocks[dst_start..dst_start + per_block]
                    .copy_from_slice(&payload[cursor..cursor + per_block]);
                cursor += per_block;
            }
        } else {
            let dst_start = dst_gpu_block_id * block_bytes;
            if dst_start + block_bytes > self.gpu_blocks.len() {
                return Err("CPU KV block buffer too small for promotion".into());
            }
            self.gpu_blocks[dst_start..dst_start + block_bytes].copy_from_slice(&payload);
        }
        self.record_prefix_cache_access(true);
        Ok(true)
    }

    /// Build a copy/clone/zero plan for block table maintenance.
    pub fn build_copy_plan(
        copies: Vec<(usize, usize)>,
        clones: Vec<(usize, usize)>,
        zeros: Vec<usize>,
    ) -> CacheCopyPlan {
        CacheCopyPlan {
            copies: copies
                .into_iter()
                .map(|(src_block, dst_block)| BlockCopyOp {
                    src_block,
                    dst_block,
                })
                .collect(),
            clones: clones
                .into_iter()
                .map(|(src_block, dst_block)| BlockCopyOp {
                    src_block,
                    dst_block,
                })
                .collect(),
            zeros,
        }
    }

    /// Execute a [`CacheCopyPlan`] on the allocated KV storage.
    pub fn apply_copy_plan(&mut self, plan: &CacheCopyPlan) -> Result<(), String> {
        let block_bytes = self.gpu_cache.block_bytes;
        if block_bytes == 0 {
            return Ok(());
        }
        let check_block = |b: usize| -> Result<(), String> {
            if b >= self.num_gpu_blocks {
                Err(format!(
                    "block index {b} out of range (num_gpu_blocks={})",
                    self.num_gpu_blocks
                ))
            } else {
                Ok(())
            }
        };

        for op in plan.copies.iter().chain(plan.clones.iter()) {
            check_block(op.src_block)?;
            check_block(op.dst_block)?;
        }
        for &block in &plan.zeros {
            check_block(block)?;
        }

        let hybrid_slices = if self.gpu_cache.hybrid_geometry.is_some() {
            Some(self.gpu_cache.hybrid_block_slices())
        } else {
            None
        };

        #[cfg(feature = "cuda")]
        if let Some(storage) = &self.gpu_cache.cuda_storage {
            // Elastic (VMM): logical count legitimately exceeds the committed
            // byte_len mid-grow; per-slice/dst bounds checks inside enforce
            // committed limits instead.
            if storage.vmm.is_none() && self.num_gpu_blocks > storage.blocks.byte_len / block_bytes
            {
                return Err("CUDA cache block layout exceeds allocation".into());
            }
            return storage.apply_copy_plan(plan, block_bytes, hybrid_slices.as_deref());
        }

        if let Some(slices) = &hybrid_slices {
            for op in plan.copies.iter().chain(plan.clones.iter()) {
                if op.src_block == op.dst_block {
                    continue;
                }
                for &(region_off, per_block) in slices {
                    let src_start = region_off + op.src_block * per_block;
                    let dst_start = region_off + op.dst_block * per_block;
                    self.gpu_blocks
                        .copy_within(src_start..src_start + per_block, dst_start);
                }
            }
            for &b in &plan.zeros {
                for &(region_off, per_block) in slices {
                    let start = region_off + b * per_block;
                    self.gpu_blocks[start..start + per_block].fill(0);
                }
            }
        } else {
            for op in plan.copies.iter().chain(plan.clones.iter()) {
                if op.src_block == op.dst_block {
                    continue;
                }
                let src_start = op.src_block * block_bytes;
                let dst_start = op.dst_block * block_bytes;
                self.gpu_blocks
                    .copy_within(src_start..src_start + block_bytes, dst_start);
            }
            for &b in &plan.zeros {
                let start = b * block_bytes;
                self.gpu_blocks[start..start + block_bytes].fill(0);
            }
        }

        Ok(())
    }

    /// Clone Pool B (or fallback) recurrent sequence state slots (`[src0, dst0, ...]`).
    pub fn clone_states(&mut self, clone_states: &[i32]) -> Result<Vec<i32>, String> {
        let (released, _) = self.clone_and_zero_states_and_blocks(clone_states, &[], &[])?;
        Ok(released)
    }

    /// Zero Pool B (or fallback) recurrent sequence state slots.
    pub fn zero_states(&mut self, zero_states: &[i32]) -> Result<(), String> {
        let _ = self.clone_and_zero_states_and_blocks(&[], &[], zero_states)?;
        Ok(())
    }

    /// Copy one physical Pool A (or generic) KV block `src_block -> dst_block`.
    pub fn clone_single_block(&mut self, src_block: usize, dst_block: usize) -> Result<(), String> {
        self.clone_single_block_on_stream(src_block, dst_block, None)
    }

    /// Stream-ordered Pool A block copy `src_block -> dst_block`. When
    /// `compute_stream` is provided on CUDA (non-tiered), enqueues async D2D
    /// copies directly on `compute_stream` without synchronizing the host.
    pub fn clone_single_block_on_stream(
        &mut self,
        src_block: usize,
        dst_block: usize,
        compute_stream: Option<*mut std::ffi::c_void>,
    ) -> Result<(), String> {
        if src_block == dst_block || dst_block == 0 {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if let Some(raw_stream) = compute_stream {
            if !self.gpu_cache.tiered_kv_active() {
                if let Some(storage) = &self.gpu_cache.cuda_storage {
                    use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_DEVICE_TO_DEVICE};
                    use crate::device::cuda::CudaDevice;
                    CudaDevice::new(storage.device_id)?;
                    let runtime = CudaRuntimeApi::load()?;
                    let stream = raw_stream as crate::device::cuda::ffi::CudaStreamT;
                    if self.gpu_cache.hybrid_geometry.is_some() {
                        for &(region_off, per_block) in &self.gpu_cache.hybrid_block_slices() {
                            let source =
                                storage.blocks.ptr + (region_off + src_block * per_block) as u64;
                            let destination =
                                storage.blocks.ptr + (region_off + dst_block * per_block) as u64;
                            let status = unsafe {
                                (runtime.cuda_memcpy_async)(
                                    destination as *mut _,
                                    source as *const _,
                                    per_block,
                                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                    stream,
                                )
                            };
                            runtime.check(status, "cudaMemcpyAsync(hybrid cache block on stream)")?;
                        }
                    } else {
                        let block_bytes = self.gpu_cache.block_bytes;
                        let source = storage.blocks.ptr + (src_block * block_bytes) as u64;
                        let destination = storage.blocks.ptr + (dst_block * block_bytes) as u64;
                        let status = unsafe {
                            (runtime.cuda_memcpy_async)(
                                destination as *mut _,
                                source as *const _,
                                block_bytes,
                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        };
                        runtime.check(status, "cudaMemcpyAsync(cache block on stream)")?;
                    }
                    return Ok(());
                }
            }
        }
        let _ = compute_stream;
        let _ = self.clone_and_zero_states_and_blocks(
            &[],
            &[src_block as i32, dst_block as i32],
            &[],
        )?;
        Ok(())
    }

    /// Initialize the GPU-resident (or CPU-mirrored) Pool B prefix-cache snapshot
    /// slab with `capacity` slots.
    pub fn init_pool_b_snapshot_pool(
        &mut self,
        capacity: usize,
        device_id: Option<i32>,
    ) -> Result<(), String> {
        if capacity == 0 {
            self.pool_b_snapshot_pool = PoolBSnapshotPool::default();
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if let Some(storage) = &self.gpu_cache.cuda_storage {
            if let Some(pb) = &storage.hybrid_pool_b {
                let slot_bytes = pb.layout.cuda_slot_bytes();
                let dev = device_id.unwrap_or(storage.device_id);
                let pool = PoolBSnapshotPool::new_cuda(capacity, slot_bytes, dev)?;
                crate::logger::init_logger("dragha_engine.worker").info(
                    file!(),
                    line!(),
                    &format!(
                        "GPU Pool B prefix-cache slab allocated on device {dev}: \
                         {capacity} slots x {slot_bytes} B = {} MiB (async D2D, zero PCIe)",
                        pool.allocated_bytes() / (1 << 20),
                    ),
                );
                self.pool_b_snapshot_pool = pool;
                return Ok(());
            }
        }
        let _ = device_id;
        let slot_bytes = if let Some(pb_layout) = self.gpu_cache.pool_b_layout {
            pool_b_slot_slice_specs(&pb_layout)
                .iter()
                .map(|s| s.len)
                .sum()
        } else {
            self.gpu_cache.state_bytes
        };
        self.pool_b_snapshot_pool = PoolBSnapshotPool::new_host(capacity, slot_bytes)?;
        Ok(())
    }

    #[inline]
    pub fn pool_b_snapshot_pool_capacity(&self) -> usize {
        self.pool_b_snapshot_pool.capacity()
    }

    #[inline]
    pub fn pool_b_snapshot_pool_free(&self) -> usize {
        self.pool_b_snapshot_pool.num_free()
    }

    pub fn allocate_pool_b_snapshot_slot(&mut self) -> Option<usize> {
        self.pool_b_snapshot_pool.allocate_slot()
    }

    pub fn free_pool_b_snapshot_slot(&mut self, snap_slot: usize) {
        self.pool_b_snapshot_pool.free_slot(snap_slot);
    }

    /// Helper: copy `(dst, src, len)` D2D ranges via single-launch `qwen_batch_copy_d2d`
    /// when available, falling back to `cudaMemcpyAsync` per range.
    #[cfg(feature = "cuda")]
    fn pool_b_d2d_copy_ranges(
        dst_ptrs: &[u64],
        src_ptrs: &[u64],
        byte_lens: &[u64],
        rt: &crate::device::cuda::ffi::CudaRuntimeApi,
        stream: crate::device::cuda::ffi::CudaStreamT,
        label: &str,
    ) -> Result<(), String> {
        use crate::device::cuda::ffi::{CudaStreamT, CUDA_MEMCPY_DEVICE_TO_DEVICE};
        use std::sync::OnceLock;
        type BatchCopyD2dFn =
            unsafe extern "C" fn(*const u64, *const u64, *const u64, i32, CudaStreamT) -> i32;
        static BATCH_COPY_FN: OnceLock<Option<BatchCopyD2dFn>> = OnceLock::new();
        let batch_fn = *BATCH_COPY_FN.get_or_init(|| unsafe {
            crate::device::cuda::vendor::qwen_shims::gdn::optional_fn::<BatchCopyD2dFn>(
                "qwen_batch_copy_d2d",
            )
            .ok()
        });
        if let Some(f) = batch_fn {
            if !dst_ptrs.is_empty() {
                let rc = unsafe {
                    f(
                        dst_ptrs.as_ptr(),
                        src_ptrs.as_ptr(),
                        byte_lens.as_ptr(),
                        dst_ptrs.len() as i32,
                        stream,
                    )
                };
                if rc == 0 {
                    return Ok(());
                }
            } else {
                return Ok(());
            }
        }
        for ((&dst, &src), &len) in dst_ptrs
            .iter()
            .zip(src_ptrs.iter())
            .zip(byte_lens.iter())
        {
            if len > 0 {
                let status = unsafe {
                    (rt.cuda_memcpy_async)(
                        dst as *mut _,
                        src as *const _,
                        len as usize,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                };
                rt.check(status, label)?;
            }
        }
        Ok(())
    }

    /// Capture active Pool B `state_slot` into GPU-resident snapshot slot
    /// `snap_slot` via async D2D copies on `compute_stream` (no host sync).
    pub fn capture_pool_b_to_gpu_slot_on_stream(
        &mut self,
        state_slot: usize,
        snap_slot: usize,
        compute_stream: Option<*mut std::ffi::c_void>,
    ) -> Result<(), String> {
        if snap_slot >= self.pool_b_snapshot_pool.capacity {
            return Err(format!(
                "capture_pool_b_to_gpu_slot: snap_slot {snap_slot} >= capacity {}",
                self.pool_b_snapshot_pool.capacity
            ));
        }
        #[cfg(feature = "cuda")]
        if let (Some(storage), Some(cuda_buf)) = (
            &self.gpu_cache.cuda_storage,
            &self.pool_b_snapshot_pool.cuda_buf,
        ) {
            if let Some(pb) = &storage.hybrid_pool_b {
                use crate::device::cuda::ffi::CudaRuntimeApi;
                use crate::device::cuda::CudaDevice;
                if state_slot >= pb.layout.num_state_slots {
                    return Err(format!(
                        "capture_pool_b_to_gpu_slot: state_slot {state_slot} >= num_state_slots {}",
                        pb.layout.num_state_slots
                    ));
                }
                CudaDevice::new(self.pool_b_snapshot_pool.device_id)?;
                let rt = CudaRuntimeApi::load()?;
                let stream = compute_stream
                    .map(|s| s as crate::device::cuda::ffi::CudaStreamT)
                    .unwrap_or(std::ptr::null_mut());
                let ranges = pool_b_cuda_slot_ranges(pb, state_slot);
                let total: usize = ranges.iter().map(|(_, len)| *len).sum();
                if total != self.pool_b_snapshot_pool.slot_bytes {
                    return Err(format!(
                        "capture_pool_b_to_gpu_slot size mismatch: state={total} B, pool slot={} B",
                        self.pool_b_snapshot_pool.slot_bytes
                    ));
                }
                let dst_base =
                    cuda_buf.ptr + (snap_slot * self.pool_b_snapshot_pool.slot_bytes) as u64;
                let mut dst_ptrs = Vec::with_capacity(ranges.len());
                let mut src_ptrs = Vec::with_capacity(ranges.len());
                let mut byte_lens = Vec::with_capacity(ranges.len());
                let mut offset = 0usize;
                for (src_ptr, len) in ranges {
                    if len > 0 {
                        dst_ptrs.push(dst_base + offset as u64);
                        src_ptrs.push(src_ptr);
                        byte_lens.push(len as u64);
                        offset += len;
                    }
                }
                return Self::pool_b_d2d_copy_ranges(
                    &dst_ptrs,
                    &src_ptrs,
                    &byte_lens,
                    rt,
                    stream,
                    "cudaMemcpyAsync(capture_pool_b_to_gpu_slot D2D)",
                );
            }
        }
        let _ = compute_stream;
        let slot_bytes = self.pool_b_snapshot_pool.slot_bytes;
        let dst_start = snap_slot
            .checked_mul(slot_bytes)
            .ok_or("capture_pool_b_to_gpu_slot host offset overflow")?;
        if let Some(pb_layout) = self.gpu_cache.pool_b_layout {
            if state_slot >= pb_layout.num_state_slots {
                return Err(format!(
                    "capture_pool_b_to_gpu_slot: state_slot {state_slot} >= num_state_slots {}",
                    pb_layout.num_state_slots
                ));
            }
            let specs = pool_b_slot_slice_specs(&pb_layout);
            let mut cursor = dst_start;
            for spec in &specs {
                let off = spec.slot_offset(state_slot);
                self.pool_b_snapshot_pool.host_buf[cursor..cursor + spec.len]
                    .copy_from_slice(&self.gpu_states[off..off + spec.len]);
                cursor += spec.len;
            }
            return Ok(());
        }
        if slot_bytes == 0 {
            return Ok(());
        }
        let src_start = state_slot
            .checked_mul(slot_bytes)
            .ok_or("capture_pool_b_to_gpu_slot src offset overflow")?;
        self.pool_b_snapshot_pool.host_buf[dst_start..dst_start + slot_bytes]
            .copy_from_slice(&self.gpu_states[src_start..src_start + slot_bytes]);
        Ok(())
    }

    /// Restore GPU-resident snapshot slot `snap_slot` into active Pool B
    /// `state_slot` via async D2D copies on `compute_stream` (no host sync).
    pub fn restore_pool_b_from_gpu_slot_on_stream(
        &mut self,
        state_slot: usize,
        snap_slot: usize,
        compute_stream: Option<*mut std::ffi::c_void>,
    ) -> Result<(), String> {
        if snap_slot >= self.pool_b_snapshot_pool.capacity {
            return Err(format!(
                "restore_pool_b_from_gpu_slot: snap_slot {snap_slot} >= capacity {}",
                self.pool_b_snapshot_pool.capacity
            ));
        }
        #[cfg(feature = "cuda")]
        if let (Some(storage), Some(cuda_buf)) = (
            &self.gpu_cache.cuda_storage,
            &self.pool_b_snapshot_pool.cuda_buf,
        ) {
            if let Some(pb) = &storage.hybrid_pool_b {
                use crate::device::cuda::ffi::CudaRuntimeApi;
                use crate::device::cuda::CudaDevice;
                if state_slot >= pb.layout.num_state_slots {
                    return Err(format!(
                        "restore_pool_b_from_gpu_slot: state_slot {state_slot} >= num_state_slots {}",
                        pb.layout.num_state_slots
                    ));
                }
                CudaDevice::new(self.pool_b_snapshot_pool.device_id)?;
                let rt = CudaRuntimeApi::load()?;
                let stream = compute_stream
                    .map(|s| s as crate::device::cuda::ffi::CudaStreamT)
                    .unwrap_or(std::ptr::null_mut());
                let ranges = pool_b_cuda_slot_ranges(pb, state_slot);
                let total: usize = ranges.iter().map(|(_, len)| *len).sum();
                if total != self.pool_b_snapshot_pool.slot_bytes {
                    return Err(format!(
                        "restore_pool_b_from_gpu_slot size mismatch: state={total} B, pool slot={} B",
                        self.pool_b_snapshot_pool.slot_bytes
                    ));
                }
                let src_base =
                    cuda_buf.ptr + (snap_slot * self.pool_b_snapshot_pool.slot_bytes) as u64;
                let mut dst_ptrs = Vec::with_capacity(ranges.len());
                let mut src_ptrs = Vec::with_capacity(ranges.len());
                let mut byte_lens = Vec::with_capacity(ranges.len());
                let mut offset = 0usize;
                for (dst_ptr, len) in ranges {
                    if len > 0 {
                        dst_ptrs.push(dst_ptr);
                        src_ptrs.push(src_base + offset as u64);
                        byte_lens.push(len as u64);
                        offset += len;
                    }
                }
                return Self::pool_b_d2d_copy_ranges(
                    &dst_ptrs,
                    &src_ptrs,
                    &byte_lens,
                    rt,
                    stream,
                    "cudaMemcpyAsync(restore_pool_b_from_gpu_slot D2D)",
                );
            }
        }
        let _ = compute_stream;
        let slot_bytes = self.pool_b_snapshot_pool.slot_bytes;
        let src_start = snap_slot
            .checked_mul(slot_bytes)
            .ok_or("restore_pool_b_from_gpu_slot host offset overflow")?;
        if let Some(pb_layout) = self.gpu_cache.pool_b_layout {
            if state_slot >= pb_layout.num_state_slots {
                return Err(format!(
                    "restore_pool_b_from_gpu_slot: state_slot {state_slot} >= num_state_slots {}",
                    pb_layout.num_state_slots
                ));
            }
            let specs = pool_b_slot_slice_specs(&pb_layout);
            let mut cursor = src_start;
            for spec in &specs {
                let off = spec.slot_offset(state_slot);
                self.gpu_states[off..off + spec.len]
                    .copy_from_slice(&self.pool_b_snapshot_pool.host_buf[cursor..cursor + spec.len]);
                cursor += spec.len;
            }
            return Ok(());
        }
        if slot_bytes == 0 {
            return Ok(());
        }
        let dst_start = state_slot
            .checked_mul(slot_bytes)
            .ok_or("restore_pool_b_from_gpu_slot dst offset overflow")?;
        self.gpu_states[dst_start..dst_start + slot_bytes]
            .copy_from_slice(&self.pool_b_snapshot_pool.host_buf[src_start..src_start + slot_bytes]);
        Ok(())
    }

    /// Capture the full Pool B (or fallback) recurrent/conv/QSA-tail state for `state_slot`.
    pub fn capture_pool_b_snapshot(&self, state_slot: usize) -> Result<Vec<u8>, String> {
        self.capture_pool_b_snapshot_on_stream(state_slot, None)
    }

    /// Capture as above, ordering device transfers against `compute_stream`
    /// (the model compute stream) when provided.
    pub fn capture_pool_b_snapshot_on_stream(
        &self,
        state_slot: usize,
        compute_stream: Option<*mut std::ffi::c_void>,
    ) -> Result<Vec<u8>, String> {
        #[cfg(feature = "cuda")]
        if let Some(storage) = &self.gpu_cache.cuda_storage {
            if let Some(pb) = &storage.hybrid_pool_b {
                use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_DEVICE_TO_HOST};
                use crate::device::cuda::CudaDevice;
                if state_slot >= pb.layout.num_state_slots {
                    return Err(format!(
                        "capture_pool_b_snapshot: slot {state_slot} >= num_state_slots {}",
                        pb.layout.num_state_slots
                    ));
                }
                CudaDevice::new(storage.device_id)?;
                let rt = CudaRuntimeApi::load()?;
                let stream = compute_stream
                    .map(|s| s as crate::device::cuda::ffi::CudaStreamT)
                    .unwrap_or(std::ptr::null_mut());
                let ranges = pool_b_cuda_slot_ranges(pb, state_slot);
                let total: usize = ranges.iter().map(|(_, len)| *len).sum();
                let mut out = vec![0u8; total];
                let mut offset = 0usize;
                for (ptr, len) in ranges {
                    if len > 0 {
                        let status = unsafe {
                            (rt.cuda_memcpy_async)(
                                out[offset..offset + len].as_mut_ptr() as *mut _,
                                ptr as *const _,
                                len,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                stream,
                            )
                        };
                        rt.check(status, "cudaMemcpyAsync(capture_pool_b_snapshot)")?;
                        offset += len;
                    }
                }
                let status = unsafe { (rt.cuda_stream_synchronize)(stream) };
                rt.check(status, "cudaStreamSynchronize(capture_pool_b_snapshot)")?;
                return Ok(out);
            }
        }
        let _ = compute_stream;

        if let Some(pb_layout) = self.gpu_cache.pool_b_layout {
            if state_slot >= pb_layout.num_state_slots {
                return Err(format!(
                    "capture_pool_b_snapshot: slot {state_slot} >= num_state_slots {}",
                    pb_layout.num_state_slots
                ));
            }
            let specs = pool_b_slot_slice_specs(&pb_layout);
            let total: usize = specs.iter().map(|s| s.len).sum();
            let mut out = Vec::with_capacity(total);
            for spec in &specs {
                let off = spec.slot_offset(state_slot);
                out.extend_from_slice(&self.gpu_states[off..off + spec.len]);
            }
            return Ok(out);
        }

        let state_bytes = self.gpu_cache.state_bytes;
        if state_bytes == 0 {
            return Ok(Vec::new());
        }
        let start = state_slot
            .checked_mul(state_bytes)
            .ok_or("capture_pool_b_snapshot offset overflow")?;
        let end = start + state_bytes;
        if end > self.gpu_states.len() {
            return Err("capture_pool_b_snapshot out of range".to_string());
        }
        Ok(self.gpu_states[start..end].to_vec())
    }

    /// Restore a previously captured Pool B snapshot into `state_slot`.
    pub fn restore_pool_b_snapshot(&mut self, state_slot: usize, data: &[u8]) -> Result<(), String> {
        self.restore_pool_b_snapshot_on_stream(state_slot, data, None)
    }

    /// Restore as above, ordering device transfers against `compute_stream`
    /// when provided.
    pub fn restore_pool_b_snapshot_on_stream(
        &mut self,
        state_slot: usize,
        data: &[u8],
        compute_stream: Option<*mut std::ffi::c_void>,
    ) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        if let Some(storage) = &self.gpu_cache.cuda_storage {
            if let Some(pb) = &storage.hybrid_pool_b {
                use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};
                use crate::device::cuda::CudaDevice;
                if state_slot >= pb.layout.num_state_slots {
                    return Err(format!(
                        "restore_pool_b_snapshot: slot {state_slot} >= num_state_slots {}",
                        pb.layout.num_state_slots
                    ));
                }
                CudaDevice::new(storage.device_id)?;
                let rt = CudaRuntimeApi::load()?;
                let stream = compute_stream
                    .map(|s| s as crate::device::cuda::ffi::CudaStreamT)
                    .unwrap_or(std::ptr::null_mut());
                let ranges = pool_b_cuda_slot_ranges(pb, state_slot);
                let expected: usize = ranges.iter().map(|(_, len)| *len).sum();
                if data.len() != expected {
                    return Err(format!(
                        "restore_pool_b_snapshot size mismatch: got {} bytes, expected {expected}",
                        data.len()
                    ));
                }
                let mut offset = 0usize;
                for (ptr, len) in ranges {
                    if len > 0 {
                        let status = unsafe {
                            (rt.cuda_memcpy_async)(
                                ptr as *mut _,
                                data[offset..offset + len].as_ptr() as *const _,
                                len,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                stream,
                            )
                        };
                        rt.check(status, "cudaMemcpyAsync(restore_pool_b_snapshot)")?;
                        offset += len;
                    }
                }
                let status = unsafe { (rt.cuda_stream_synchronize)(stream) };
                rt.check(status, "cudaStreamSynchronize(restore_pool_b_snapshot)")?;
                return Ok(());
            }
        }
        let _ = compute_stream;

        if let Some(pb_layout) = self.gpu_cache.pool_b_layout {
            if state_slot >= pb_layout.num_state_slots {
                return Err(format!(
                    "restore_pool_b_snapshot: slot {state_slot} >= num_state_slots {}",
                    pb_layout.num_state_slots
                ));
            }
            let specs = pool_b_slot_slice_specs(&pb_layout);
            let expected: usize = specs.iter().map(|s| s.len).sum();
            if data.len() != expected {
                return Err(format!(
                    "restore_pool_b_snapshot size mismatch: got {} bytes, expected {expected}",
                    data.len()
                ));
            }
            let mut offset = 0usize;
            for spec in &specs {
                let off = spec.slot_offset(state_slot);
                self.gpu_states[off..off + spec.len]
                    .copy_from_slice(&data[offset..offset + spec.len]);
                offset += spec.len;
            }
            return Ok(());
        }

        let state_bytes = self.gpu_cache.state_bytes;
        if state_bytes == 0 {
            return Ok(());
        }
        if data.len() != state_bytes {
            return Err(format!(
                "restore_pool_b_snapshot size mismatch: got {} bytes, expected {state_bytes}",
                data.len()
            ));
        }
        let start = state_slot
            .checked_mul(state_bytes)
            .ok_or("restore_pool_b_snapshot offset overflow")?;
        let end = start + state_bytes;
        if end > self.gpu_states.len() {
            return Err("restore_pool_b_snapshot out of range".to_string());
        }
        self.gpu_states[start..end].copy_from_slice(data);
        Ok(())
    }

    /// Execute CoW state/block clones and zeroing from `SchedulerOutputs`.
    pub fn clone_and_zero_states_and_blocks(
        &mut self,
        clone_states: &[i32],
        clone_blocks: &[i32],
        zero_states: &[i32],
    ) -> Result<(Vec<i32>, Vec<i32>), String> {
        if clone_states.len() % 2 != 0 {
            return Err("clone_states must have even length [n, 2]".into());
        }
        if clone_blocks.len() % 2 != 0 {
            return Err("clone_blocks must have even length [n, 2]".into());
        }

        let state_bytes = self.gpu_cache.state_bytes;
        let block_bytes = self.gpu_cache.block_bytes;
        let hybrid_slices = if self.gpu_cache.hybrid_geometry.is_some() {
            Some(self.gpu_cache.hybrid_block_slices())
        } else {
            None
        };

        #[cfg(feature = "cuda")]
        if self.gpu_cache.tiered_kv_active() {
            // Pool A K/V blocks live in hot slots + cold store under tiered
            // KV; raw block-offset copies would read unmapped VMM rows or
            // stale data. Clone states through the regular path and route the
            // K/V block clones through the tiered runtime.
            let storage = self
                .gpu_cache
                .cuda_storage
                .as_ref()
                .ok_or("CUDA cache is not allocated")?;
            let (to_release, _) = storage.clone_and_zero(
                clone_states,
                &[],
                zero_states,
                state_bytes,
                block_bytes,
                None,
            )?;
            let to_release2 = if clone_blocks.is_empty() {
                Vec::new()
            } else {
                self.gpu_cache.tiered_clone_blocks(clone_blocks)?
            };
            return Ok((to_release, to_release2));
        }

        #[cfg(feature = "cuda")]
        if let Some(storage) = &self.gpu_cache.cuda_storage {
            return storage.clone_and_zero(
                clone_states,
                clone_blocks,
                zero_states,
                state_bytes,
                block_bytes,
                hybrid_slices.as_deref(),
            );
        }

        if let Some(pb_layout) = self.gpu_cache.pool_b_layout {
            let specs = pool_b_slot_slice_specs(&pb_layout);
            let mut to_release = Vec::with_capacity(clone_states.len() / 2);
            for pair in clone_states.chunks_exact(2) {
                let src = usize::try_from(pair[0]).map_err(|_| "negative src state id")?;
                let dst = usize::try_from(pair[1]).map_err(|_| "negative dst state id")?;
                if src < pb_layout.num_state_slots && dst < pb_layout.num_state_slots && src != dst {
                    for spec in &specs {
                        let s = spec.slot_offset(src);
                        let d = spec.slot_offset(dst);
                        self.gpu_states.copy_within(s..s + spec.len, d);
                    }
                }
                to_release.push(pair[0]);
            }

            let mut to_release2 = Vec::with_capacity(clone_blocks.len() / 2);
            for pair in clone_blocks.chunks_exact(2) {
                let src = usize::try_from(pair[0]).map_err(|_| "negative src block id")?;
                let dst = usize::try_from(pair[1]).map_err(|_| "negative dst block id")?;
                if src >= self.num_gpu_blocks || dst >= self.num_gpu_blocks {
                    return Err("Pool A clone block id out of range".into());
                }
                if dst != 0 && src != dst {
                    if let Some(slices) = &hybrid_slices {
                        for &(region_off, per_block) in slices {
                            let source = region_off + src * per_block;
                            let destination = region_off + dst * per_block;
                            self.gpu_blocks.copy_within(source..source + per_block, destination);
                        }
                    }
                }
                to_release2.push(pair[0]);
            }

            for &id in zero_states {
                let idx = usize::try_from(id).map_err(|_| "negative zero state id")?;
                if idx < pb_layout.num_state_slots {
                    for spec in &specs {
                        let off = spec.slot_offset(idx);
                        self.gpu_states[off..off + spec.len].fill(0);
                    }
                }
            }

            return Ok((to_release, to_release2));
        }

        Ok(crate::engine::scheduler::clone_and_zero_states_and_blocks(
            &mut self.gpu_states,
            &mut self.gpu_blocks,
            clone_states,
            clone_blocks,
            zero_states,
            state_bytes,
            block_bytes,
        ))
    }
}

#[cfg(feature = "cuda")]
impl CudaCacheStorage {
    fn apply_copy_plan(
        &self,
        plan: &CacheCopyPlan,
        block_bytes: usize,
        hybrid_slices: Option<&[(usize, usize)]>,
    ) -> Result<(), String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_DEVICE_TO_DEVICE};
        use crate::device::cuda::CudaDevice;

        CudaDevice::new(self.device_id)?;
        let runtime = CudaRuntimeApi::load()?;
        let stream = std::ptr::null_mut();

        if let Some(slices) = hybrid_slices {
            for op in plan.copies.iter().chain(plan.clones.iter()) {
                if op.src_block == op.dst_block {
                    continue;
                }
                for &(region_off, per_block) in slices {
                    let source = self.blocks.ptr + (region_off + op.src_block * per_block) as u64;
                    let destination =
                        self.blocks.ptr + (region_off + op.dst_block * per_block) as u64;
                    let status = unsafe {
                        (runtime.cuda_memcpy_async)(
                            destination as *mut _,
                            source as *const _,
                            per_block,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    };
                    runtime.check(status, "cudaMemcpyAsync(hybrid cache block)")?;
                }
            }
            for &block in &plan.zeros {
                for &(region_off, per_block) in slices {
                    let destination = self.blocks.ptr + (region_off + block * per_block) as u64;
                    let status = unsafe {
                        (runtime.cuda_memset_async)(destination as *mut _, 0, per_block, stream)
                    };
                    runtime.check(status, "cudaMemsetAsync(hybrid cache block)")?;
                }
            }
        } else {
            for op in plan.copies.iter().chain(plan.clones.iter()) {
                if op.src_block == op.dst_block {
                    continue;
                }
                let source = self.blocks.ptr + (op.src_block * block_bytes) as u64;
                let destination = self.blocks.ptr + (op.dst_block * block_bytes) as u64;
                let status = unsafe {
                    (runtime.cuda_memcpy_async)(
                        destination as *mut _,
                        source as *const _,
                        block_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                };
                runtime.check(status, "cudaMemcpyAsync(cache block)")?;
            }
            for &block in &plan.zeros {
                let destination = self.blocks.ptr + (block * block_bytes) as u64;
                let status = unsafe {
                    (runtime.cuda_memset_async)(destination as *mut _, 0, block_bytes, stream)
                };
                runtime.check(status, "cudaMemsetAsync(cache block)")?;
            }
        }

        let status = unsafe { (runtime.cuda_stream_synchronize)(stream) };
        runtime.check(status, "cudaStreamSynchronize(cache copy plan)")
    }

    fn slab_buffer<'a>(
        pool_b: &'a HybridPoolBCudaStorage,
        kind: PoolBSlabKind,
    ) -> &'a crate::device::cuda::CudaBuffer {
        match kind {
            PoolBSlabKind::GdnSsm => &pool_b.gdn_ssm_state,
            PoolBSlabKind::GdnSsmScales => pool_b
                .gdn_ssm_scales
                .as_ref()
                .expect("GdnSsmScales slice emitted only when gdn_ssm_scales is allocated"),
            PoolBSlabKind::GdnConv => &pool_b.gdn_conv_state,
            PoolBSlabKind::PleConv => &pool_b.ple_conv_state,
            PoolBSlabKind::PleTokenCtx => &pool_b.ple_token_ctx,
            PoolBSlabKind::QsaIdxTail => &pool_b.qsa_idx_tail,
            PoolBSlabKind::QsaTailLen => &pool_b.qsa_tail_len,
        }
    }

    fn clone_and_zero(
        &self,
        clone_states: &[i32],
        clone_blocks: &[i32],
        zero_states: &[i32],
        state_bytes: usize,
        block_bytes: usize,
        hybrid_slices: Option<&[(usize, usize)]>,
    ) -> Result<(Vec<i32>, Vec<i32>), String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_DEVICE_TO_DEVICE};
        use crate::device::cuda::CudaDevice;

        CudaDevice::new(self.device_id)?;
        let runtime = CudaRuntimeApi::load()?;
        let stream = std::ptr::null_mut();
        let mut to_release = Vec::new();
        let mut to_release2 = Vec::new();

        if let Some(pool_b) = &self.hybrid_pool_b {
            let specs = pool_b_cuda_slot_slice_specs(&pool_b.layout);
            for pair in clone_states.chunks_exact(2) {
                let src = usize::try_from(pair[0]).map_err(|_| "negative src state id")?;
                let dst = usize::try_from(pair[1]).map_err(|_| "negative dst state id")?;
                if src < pool_b.layout.num_state_slots
                    && dst < pool_b.layout.num_state_slots
                    && src != dst
                {
                    for spec in &specs {
                        let buf = Self::slab_buffer(pool_b, spec.kind);
                        let src_off = spec.in_slab_offset(src);
                        let dst_off = spec.in_slab_offset(dst);
                        let status = unsafe {
                            (runtime.cuda_memcpy_async)(
                                (buf.ptr + dst_off as u64) as *mut _,
                                (buf.ptr + src_off as u64) as *const _,
                                spec.len,
                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        };
                        runtime.check(status, "cudaMemcpyAsync(Pool B clone_states)")?;
                    }
                }
                to_release.push(pair[0]);
            }

            let mut to_release2 = Vec::with_capacity(clone_blocks.len() / 2);
            for pair in clone_blocks.chunks_exact(2) {
                let src = usize::try_from(pair[0]).map_err(|_| "negative src block id")?;
                let dst = usize::try_from(pair[1]).map_err(|_| "negative dst block id")?;
                let committed = self.blocks.byte_len.checked_div(block_bytes).unwrap_or(0);
                if src >= committed || dst >= committed {
                    return Err("Pool A clone block id exceeds committed capacity".into());
                }
                if dst != 0 && src != dst {
                    if let Some(slices) = hybrid_slices {
                        for &(region_off, per_block) in slices {
                            let source = self.blocks.ptr + (region_off + src * per_block) as u64;
                            let destination = self.blocks.ptr + (region_off + dst * per_block) as u64;
                            let status = unsafe {
                                (runtime.cuda_memcpy_async)(destination as *mut _, source as *const _,
                                    per_block, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream)
                            };
                            runtime.check(status, "cudaMemcpyAsync(Pool A clone_blocks)")?;
                        }
                    }
                }
                to_release2.push(pair[0]);
            }

            for &id in zero_states {
                let idx = usize::try_from(id).map_err(|_| "negative zero state id")?;
                if idx < pool_b.layout.num_state_slots {
                    for spec in &specs {
                        let buf = Self::slab_buffer(pool_b, spec.kind);
                        let off = spec.in_slab_offset(idx);
                        let status = unsafe {
                            (runtime.cuda_memset_async)(
                                (buf.ptr + off as u64) as *mut _,
                                0,
                                spec.len,
                                stream,
                            )
                        };
                        runtime.check(status, "cudaMemsetAsync(Pool B zero_states)")?;
                    }
                }
            }

            return Ok((to_release, to_release2));
        }

        let states_buf = self
            .states
            .as_ref()
            .ok_or("CUDA state buffer is not allocated")?;

        for pair in clone_states.chunks_exact(2) {
            let src = usize::try_from(pair[0]).map_err(|_| "negative src state id")?;
            let dst = usize::try_from(pair[1]).map_err(|_| "negative dst state id")?;
            if state_bytes > 0
                && (src + 1).saturating_mul(state_bytes) <= states_buf.byte_len
                && (dst + 1).saturating_mul(state_bytes) <= states_buf.byte_len
            {
                let status = unsafe {
                    (runtime.cuda_memcpy_async)(
                        (states_buf.ptr + (dst * state_bytes) as u64) as *mut _,
                        (states_buf.ptr + (src * state_bytes) as u64) as *const _,
                        state_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                };
                runtime.check(status, "cudaMemcpyAsync(clone_states)")?;
            }
            to_release.push(pair[0]);
        }

        for pair in clone_blocks.chunks_exact(2) {
            let src = usize::try_from(pair[0]).map_err(|_| "negative src block id")?;
            let dst = usize::try_from(pair[1]).map_err(|_| "negative dst block id")?;
            if dst != 0
                && block_bytes > 0
                && (src + 1).saturating_mul(block_bytes) <= self.blocks.byte_len
                && (dst + 1).saturating_mul(block_bytes) <= self.blocks.byte_len
            {
                let status = unsafe {
                    (runtime.cuda_memcpy_async)(
                        (self.blocks.ptr + (dst * block_bytes) as u64) as *mut _,
                        (self.blocks.ptr + (src * block_bytes) as u64) as *const _,
                        block_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                };
                runtime.check(status, "cudaMemcpyAsync(clone_blocks)")?;
            }
            to_release2.push(pair[0]);
        }

        for &id in zero_states {
            let idx = usize::try_from(id).map_err(|_| "negative zero state id")?;
            if state_bytes > 0 && (idx + 1).saturating_mul(state_bytes) <= states_buf.byte_len {
                let status = unsafe {
                    (runtime.cuda_memset_async)(
                        (states_buf.ptr + (idx * state_bytes) as u64) as *mut _,
                        0,
                        state_bytes,
                        stream,
                    )
                };
                runtime.check(status, "cudaMemsetAsync(zero_states)")?;
            }
        }

        Ok((to_release, to_release2))
    }
}
/// Prefix-cache hit/miss accounting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
}

pub use crate::worker::host_kv::{
    HostKvOffloadMetrics, HostKvOffloadPool, ENV_HOST_KV_MB,
};
pub use crate::worker::kv_pressure::{
    KvBlockCandidate, KvPressureLevel, KvPressurePolicy, KvSpillOutcome, KvSpillPlan, SpillVictim,
};

impl PrefixCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Single block-to-block copy/clone operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockCopyOp {
    pub src_block: usize,
    pub dst_block: usize,
}

/// Plan of block copies, clones, and zero-initializations.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheCopyPlan {
    pub copies: Vec<BlockCopyOp>,
    pub clones: Vec<BlockCopyOp>,
    pub zeros: Vec<usize>,
}

// ---------------------------------------------------------------------------
// CUDA cache copy dispatch
// ---------------------------------------------------------------------------

/// Which backend should execute a [`CacheCopyPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheCopyBackend {
    Host,
    CudaDeviceToDevice,
}

impl CacheCopyBackend {
    pub fn select(device_kind: crate::device::DeviceKind, device_resident: bool) -> Self {
        if device_kind == crate::device::DeviceKind::Cuda && device_resident {
            Self::CudaDeviceToDevice
        } else {
            Self::Host
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::arg_utils::CacheConfig;
    use crate::model_executor::model_metadata_utils::test_support;

    #[test]
    fn cache_copy_backend_requires_cuda_and_device_resident() {
        use crate::device::DeviceKind;
        assert_eq!(
            CacheCopyBackend::select(DeviceKind::Cuda, true),
            CacheCopyBackend::CudaDeviceToDevice
        );
        assert_eq!(
            CacheCopyBackend::select(DeviceKind::Cuda, false),
            CacheCopyBackend::Host
        );
        assert_eq!(
            CacheCopyBackend::select(DeviceKind::Cpu, true),
            CacheCopyBackend::Host
        );
    }

    fn qwen4_cfg_attr(n_layer: usize) -> AttrDict {
        let layer_types: Vec<Value> = (0..n_layer)
            .map(|l| {
                if l % 4 == 3 {
                    Value::String("full_attention".into())
                } else {
                    Value::String("linear_attention".into())
                }
            })
            .collect();
        AttrDict::from_value(serde_json::json!({
            "architectures": ["Qwen4MoeForCausalLM"],
            "model_type": "qwen4_moe",
            "dtype": "bfloat16",
            "hidden_act": "silu",
            "attention_bias": false,
            "attention_dropout": 0.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "hidden_size": 32,
            "num_hidden_layers": n_layer,
            "vocab_size": 270,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "partial_rotary_factor": 0.5,
            "rope_parameters": {
                "rope_type": "mrope",
                "rope_theta": 10000000.0,
                "mrope_section": [2, 2, 0],
                "mrope_interleaved": true
            },
            "output_gate_type": "sigmoid",
            "layer_types": layer_types,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "hc_count": 4,
            "hc_lowrank": 8,
            "ple_layer_ids": [2],
            "ple_embed_dim": 32,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "split_ngram_parts": 4,
            "heads_per_ngram": 2,
            "num_experts": 16,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "norm_topk_prob": true
        }))
    }

    fn cfg_with(ratio: i64, sink_mode: &str, n_layer: usize) -> AttrDict {
        let mut cfg = test_support::default_cfg(64, n_layer);
        if ratio > 1 {
            cfg.set("use_ape", serde_json::json!(false));
        }
        let list = (0..n_layer)
            .map(|_| {
                serde_json::json!({"cfg": {
                    "kv_compress_ratio": ratio,
                    "sink_mode": sink_mode,
                    "index_topk": 0
                }})
            })
            .chain(std::iter::once(serde_json::json!({})))
            .collect::<Vec<_>>();
        cfg.set("attn_module_list", Value::Array(list));
        cfg.set("window_size", serde_json::json!([4, 4]));
        cfg
    }

    #[test]
    fn elastic_grow_without_vmm_storage_errors_not_panics() {
        reset_env();
        let cfg = cfg_with(2, "", 1);
        let mut cache_cfg = CacheConfig::new(4, 0.9, 0).unwrap();
        let mut engine =
            CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(4)).unwrap();
        engine.elastic_plan = Some(crate::worker::worker::ElasticKvPlan {
            logical_blocks: 64,
            initial_blocks: 2,
            grow_chunk_blocks: 2,
            grow_chunk_bytes: 2 * engine.block_bytes(),
            budget_blocks: 31,
            block_bytes: engine.block_bytes(),
            max_model_len_tokens: 256,
        });
        engine.gpu_cache.elastic_enabled = true;
        assert!(engine.grow_kv_cache(32).unwrap_err().contains("watermark"));
        let err = engine.grow_kv_cache(31).unwrap_err();
        assert!(err.contains("VMM") || err.contains("CUDA"), "{err}");
    }

    #[test]
    fn elastic_segments_cover_every_region_slice() {
        let segs = elastic_segments(Some(&[(0, 100), (1000, 50)]), 180, 2, 5).unwrap();
        assert_eq!(segs, vec![(200, 300), (1100, 150)]);
        assert!(elastic_segments(Some(&[(0, 100)]), 100, usize::MAX - 1, usize::MAX).is_err());
        assert!(elastic_segments(None, 100, 5, 2).is_err());
    }

    #[test]
    fn elastic_physical_bytes_accounts_for_granularity_and_merges_shared_pages() {
        // Contiguous slices within one 64 KiB page merge into one page.
        let slices = [(0usize, 100usize), (100, 900usize)];
        assert_eq!(
            elastic_physical_bytes(Some(&slices), 1000, 0, 1, 65536).unwrap(),
            65536
        );
        // Disjoint slices far apart each round up to a separate 64 KiB page.
        let sparse = [(0usize, 100usize), (2 * 65536, 500usize)];
        assert_eq!(
            elastic_physical_bytes(Some(&sparse), 600, 0, 1, 65536).unwrap(),
            2 * 65536
        );
        // Blocks past the first stay in the same pages until a page boundary.
        assert_eq!(
            elastic_physical_bytes(Some(&sparse), 600, 0, 100, 65536).unwrap(),
            2 * 65536
        );
        // Fallback contiguous AoA layout without slices.
        assert_eq!(elastic_physical_bytes(None, 1000, 0, 2, 65536).unwrap(), 65536);
        assert_eq!(elastic_physical_bytes(None, 1000, 0, 100, 65536).unwrap(), 131072);
    }

    #[test]
    fn elastic_live_ranges_and_shrink_without_vmm_errors_gracefully() {
        reset_env();
        let ranges = elastic_live_ranges(&[(0, 100), (1000, 50)], 180, 2).unwrap();
        assert_eq!(ranges, vec![(0, 200), (1000, 1100)]);
        assert_eq!(elastic_live_ranges(&[], 64, 3).unwrap(), vec![(0, 192)]);
        assert!(elastic_live_ranges(&[], usize::MAX, 100).is_err());
        assert!(elastic_live_ranges(&[(0, 100)], 0, usize::MAX).is_err());

        // Grow handles live-range overlap checks: handles touching only the free
        // tail must be reclaimed; handles covering live bytes stay mapped.
        #[cfg(feature = "cuda")]
        {
            use crate::device::cuda::ffi::vmm_range_overlaps_live;
            assert!(vmm_range_overlaps_live(0, 100, &ranges));
            assert!(!vmm_range_overlaps_live(200, 500, &ranges));
            assert!(vmm_range_overlaps_live(150, 250, &ranges));
            assert!(!vmm_range_overlaps_live(1100, 2000, &ranges));
        }
        #[cfg(not(feature = "cuda"))]
        let _ = &ranges;

        let cfg = cfg_with(2, "", 1);
        let mut cache_cfg = CacheConfig::new(4, 0.9, 0).unwrap();
        let mut engine =
            CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(4)).unwrap();
        let err = engine.shrink_kv_cache(1).unwrap_err();
        assert!(err.contains("not enabled"), "{err}");
    }

    fn reset_env() {
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::remove_var("DRAGHAENGINE_MAX_BACKTRACKING_TOKENS");
        std::env::remove_var("DRAGHAENGINE_PREFILL_STORE_EXTRA_STATE");
        std::env::remove_var("DRAGHAENGINE_PREFILL_STORE_EXTRA_SIZE");
        std::env::remove_var("DRAGHAENGINE_NUM_STATE_SLOTS_RATIO");
        std::env::remove_var("DRAGHAENGINE_SSM_DTYPE");
        std::env::remove_var("DRAGHAENGINE_PROFILE");
        std::env::remove_var("DRAGHAENGINE_HOST_KV_MB");
        std::env::remove_var("DRAGHAENGINE_HOST_KV_DISK");
        std::env::remove_var("DRAGHAENGINE_HOST_KV_DISK_DIR");
        std::env::remove_var("DRAGHAENGINE_OFFLOAD_DISK_DIR");
        std::env::remove_var("DRAGHAENGINE_KV_DISK_BUDGET_MB");
        std::env::remove_var("DRAGHAENGINE_KV_PRESSURE_ADAPTIVE");
        crate::environ::Envs::refresh_cache();
    }

    #[test]
    fn qwen4_hybrid_cache_allocates_pool_a_and_pool_b_and_clones_zeros_states() {
        reset_env();
        let cfg = qwen4_cfg_attr(8); // 6 GDN + 2 QSA layers
        let mut cache_cfg = CacheConfig::new(64, 0.9, 0).unwrap();
        let mut engine = CacheEngine::new(&mut cache_cfg, &cfg, 3, true, Some(4)).unwrap();

        let geo = engine.gpu_cache.hybrid_geometry().unwrap();
        assert_eq!(geo.paged.layers, 2);
        assert_eq!(geo.paged.block_size, 64);
        assert_eq!(geo.state.gdn_layers, 6);
        assert_eq!(geo.state.qsa_layers, 2);

        assert_eq!(engine.block_bytes(), geo.paged.bytes_per_block());
        assert_eq!(
            engine.allocated_bytes(),
            (4 * geo.paged.bytes_per_block(), geo.state_pool_bytes())
        );

        // Verify QSA vs GDN layer mapping.
        for l in 0..8 {
            if l % 4 == 3 {
                let c = engine.gpu_cache.get(l);
                assert!(c.k_cache.is_some());
                assert!(c.v_cache.is_some());
                assert!(c.idx_k_cache.is_some());
                assert!(c.qsa_layer_idx.is_some());
                assert!(c.gdn_layer_idx.is_none());
            } else {
                let c = engine.gpu_cache.get(l);
                assert!(c.k_cache.is_none());
                assert!(c.gdn_layer_idx.is_some());
            }
        }

        // Write sentinel bytes into every Pool B slab of slot 0, clone 0 -> 1, then zero 0.
        let pb = engine.gpu_cache.pool_b_layout.unwrap();
        let specs = pool_b_slot_slice_specs(&pb);
        for (idx, spec) in specs.iter().enumerate() {
            let off = spec.slot_offset(0);
            engine.gpu_states[off..off + spec.len].fill((idx as u8).wrapping_add(1));
        }

        let released = engine.clone_states(&[0, 1]).unwrap();
        assert_eq!(released, vec![0]);
        for (idx, spec) in specs.iter().enumerate() {
            let off1 = spec.slot_offset(1);
            let expected = (idx as u8).wrapping_add(1);
            assert!(engine.gpu_states[off1..off1 + spec.len]
                .iter()
                .all(|&b| b == expected));
        }

        // Verify DRAGHAENGINE_SSM_DTYPE=bf16 halves gdn_ssm_bytes and marks ssm_is_bf16=true.
        std::env::set_var("DRAGHAENGINE_SSM_DTYPE", "bf16");
        crate::environ::Envs::refresh_cache();
        let engine_bf16 = CacheEngine::new(&mut cache_cfg, &cfg, 3, true, Some(4)).unwrap();
        let pb_bf16 = engine_bf16.gpu_cache.pool_b_layout.unwrap();
        assert!(pb_bf16.ssm_is_bf16);
        assert!(!pb.ssm_is_bf16);
        assert_eq!(pb_bf16.gdn_ssm_bytes * 2, pb.gdn_ssm_bytes);
        reset_env();

        engine.zero_states(&[0]).unwrap();
        for spec in &specs {
            let off0 = spec.slot_offset(0);
            assert!(engine.gpu_states[off0..off0 + spec.len]
                .iter()
                .all(|&b| b == 0));
        }

        // Verify block copy/clone/zero + host KV offload round trip in Pool A.
        let slices = engine.gpu_cache.hybrid_block_slices();
        for &(region_off, per_block) in &slices {
            engine.gpu_blocks[region_off..region_off + per_block].fill(0x5A);
        }
        let invalid = CacheEngine::build_copy_plan(vec![], vec![], vec![4]);
        assert!(engine.apply_copy_plan(&invalid).is_err());
        let plan = CacheEngine::build_copy_plan(vec![(0, 2)], vec![], vec![1]);
        engine.apply_copy_plan(&plan).unwrap();
        engine.clone_and_zero_states_and_blocks(&[], &[2, 3], &[]).unwrap();
        for &(region_off, per_block) in &slices {
            assert!(engine.gpu_blocks[region_off + 2 * per_block..region_off + 3 * per_block]
                .iter()
                .all(|&b| b == 0x5A));
            assert!(engine.gpu_blocks[region_off + 3 * per_block..region_off + 4 * per_block]
                .iter()
                .all(|&b| b == 0x5A));
        }

        engine.configure_host_kv_cache(engine.block_bytes() * 2);
        assert!(engine.demote_gpu_block_to_host(2, 0x1234, 0, 1).unwrap());
        assert!(engine.promote_host_block_to_gpu(0x1234, 1).unwrap());
        for &(region_off, per_block) in &slices {
            assert!(engine.gpu_blocks[region_off + per_block..region_off + 2 * per_block]
                .iter()
                .all(|&b| b == 0x5A));
        }
    }

    #[test]
    fn qwen4_full_attention_is_supported_and_block_size_must_divide_4() {
        reset_env();
        let cfg = qwen4_cfg_attr(4);
        assert!(CacheEngine::get_block_shape(&cfg, 64).unwrap() > 0);
        assert!(CacheEngine::get_block_shape(&cfg, 16).unwrap() > 0);
        // Not divisible by 4 / unsupported block size must fail cleanly.
        assert!(CacheEngine::get_block_shape(&cfg, 6).is_err());

        // Generic full-attention layer (no layer_types) also succeeds instead of
        // rejecting full-attention layers.
        let generic_full = cfg_with(0, "", 1);
        assert!(CacheEngine::get_block_shape(&generic_full, 4).unwrap() > 0);
    }

    #[test]
    fn align_and_state_helpers() {
        assert_eq!(align_to_multiple(100, 1, 32), 128);
        assert_eq!(align_to_multiple(96, 1, 32), 96);
        assert_eq!(align_to_multiple(3, 2, 4), 4);
        assert_eq!(state_bytes(8, 4), 4 * 2 * 8 * 4);
        assert_eq!(lcm(32, 528), 1056);
    }

    #[test]
    fn num_state_slots_matches_python() {
        assert_eq!(get_num_state_slots(10), 13);
        assert_eq!(get_num_state_slots(0), 1);
    }

    #[test]
    fn share_maps_resolve_and_reject_forward_refs() {
        let attn = AttrDict::from_value(serde_json::json!({
            "cfg": {
                "kv_compress_ratio": 1,
                "index_topk": 0,
                "layer_info_shared_cfg": {"layer_kv_map": {"3": 1}}
            }
        }));
        assert_eq!(get_kv_mapped_layer_id(&attn, 3).unwrap(), 1);
        assert_eq!(get_kv_mapped_layer_id(&attn, 2).unwrap(), 2);
        let bad = AttrDict::from_value(serde_json::json!({
            "cfg": {"layer_info_shared_cfg": {"layer_kv_map": {"1": 4}}}
        }));
        assert!(get_kv_mapped_layer_id(&bad, 1).is_err());
    }

    #[test]
    fn swa_state_block_layout() {
        reset_env();
        let cfg = cfg_with(0, "swa", 2);
        let list: Vec<AttrDict> = cfg
            .get_array("attn_module_list")
            .unwrap()
            .iter()
            .map(|v| AttrDict::from_value(v.clone()))
            .collect();
        let swa_cfg = kvstore_swa_config();
        let inference = get_inference_swa_block_size(4, &swa_cfg).max(0) as usize;
        let kvstore = get_kvstore_swa_block_size(4, &swa_cfg).max(0) as usize;
        let sb = StateBlock::new(&cfg, &list, 128).unwrap();
        assert_eq!(sb.swa_num_layer, 2);
        assert_eq!(sb.swa_block_size_inference, inference);
        assert_eq!(sb.swa_block_size_kvstore, kvstore);
        assert_eq!(sb.swa_bytes_per_layer_kvstore, kvstore * 528);
        let padded = align_to_multiple(kvstore * 528, 1, 32);
        assert_eq!(sb.swa_bytes_per_layer_kvstore_pad, padded);
        assert_eq!(sb.swa_total_bytes_kvstore_pad, 2 * padded);
        assert_eq!(
            sb.state_size_to_disk,
            2 * align_to_multiple(inference * 528, 1, 32)
        );
        assert_eq!(sb.compress_total_bytes_kvstore, 0);
    }

    #[test]
    fn manager_assigns_padded_kv_offsets() {
        reset_env();
        let cfg = cfg_with(2, "", 1);
        let (layout, state_to_disk) = CacheEngine::get_kvcache_layout(&cfg, 8).unwrap();
        assert_eq!(layout.len(), 1);
        assert_eq!(layout[0], (0, 0, 2112));
        assert_eq!(state_to_disk, 0);
        assert_eq!(CacheEngine::get_block_shape(&cfg, 8).unwrap(), 4224);
    }

    #[test]
    fn cache_engine_allocates_state_and_reports_config() {
        reset_env();
        let cfg = cfg_with(0, "swa", 1);
        let swa_cfg = kvstore_swa_config();
        let inference = get_inference_swa_block_size(4, &swa_cfg).max(0) as usize;
        let kvstore = get_kvstore_swa_block_size(4, &swa_cfg).max(0) as usize;
        let slots = get_num_state_slots(2);
        let padded = align_to_multiple(inference * 528, 1, 32);
        let slot_bytes = align_to_multiple(padded, 1, lcm(32, 528));
        let mut cache_cfg = CacheConfig::new(4, 0.9, 0).unwrap();
        let engine = CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(4)).unwrap();
        assert!(engine.allocated);
        assert_eq!(engine.num_gpu_blocks, 4);
        assert_eq!(cache_cfg.num_state_seqs, Some(slots as i64));
        assert_eq!(cache_cfg.bytes_of_state_per_seqs, Some(slot_bytes as i64));
        assert_eq!(engine.gpu_states.len(), slots * slot_bytes);
        assert_eq!(engine.num_layers, 1);
        assert_eq!(
            engine.allocated_bytes(),
            (4 * engine.block_bytes(), slots * slot_bytes)
        );
        assert!(engine.gpu_cache.is_valid_layeridx(0));
        assert!(!engine.gpu_cache.is_valid_layeridx(1));
        assert_eq!(
            engine.gpu_cache.get(0).swa_cache.unwrap().token_count,
            kvstore
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_cache_allocation_rejects_zero_blocks_before_touching_the_device() {
        reset_env();
        let cfg = cfg_with(2, "", 1);
        let mut cache_cfg = CacheConfig::new(4, 0.9, 0).unwrap();
        let mut engine = CacheEngine::new(&mut cache_cfg, &cfg, 2, false, Some(0)).unwrap();
        let err = engine
            .allocate_cuda_cache(&mut cache_cfg, &cfg, 0)
            .unwrap_err();
        assert!(err.contains("at least one block"), "{err}");
        assert!(!engine.cuda_cache_allocated());
        assert!(engine.gpu_blocks.is_empty());
    }

    #[test]
    fn state_store_and_load_roundtrip_with_extra_state() {
        let token_bytes = 528;
        let iface = GPUCacheInterface {
            swa_num_layer: 1,
            swa_block_size_inference: 6,
            swa_block_size_kvstore: 8,
            swa_bytes_per_layer_inference_pad: 6 * token_bytes,
            swa_bytes_per_layer_kvstore_pad: 8 * token_bytes,
            swa_total_bytes_inference_pad: 6 * token_bytes,
            swa_total_bytes_kvstore_pad: 8 * token_bytes,
            state_bytes: 8 * token_bytes,
            state_size_to_disk: 6 * token_bytes,
            total_bytes_inference: 6 * token_bytes,
            prefill_store_extra_state: true,
            num_state_slots: 3,
            cache_info_ready: true,
            kvcache_layout_logged: true,
            ..Default::default()
        };
        assert_eq!(iface.swa_block_size_inference, 6);
        assert_eq!(iface.swa_block_size_kvstore, 8);
        assert_eq!(iface.state_size_to_disk, 6 * token_bytes);

        let mut cache = vec![0u8; 2 * iface.state_bytes];
        for pos in 0..128usize {
            let start = pos % 8 * token_bytes;
            cache[start..start + token_bytes].fill(pos as u8);
        }
        let stored = iface
            .select_state_slice_to_store(0, 128, &cache, false)
            .unwrap()
            .unwrap();
        assert_eq!(stored.len(), iface.state_size_to_disk);
        for t in 0..6usize {
            let pos = 122 + t;
            assert_eq!(stored[t * token_bytes], pos as u8);
        }

        let mut cache2 = vec![0u8; 2 * iface.state_bytes];
        iface
            .load_state_from_store_to_prefill_cache(1, 128, &stored, &mut cache2)
            .unwrap();
        let base = iface.state_bytes;
        for t in 0..6usize {
            let pos = 122 + t;
            assert_eq!(cache2[base + pos % 8 * token_bytes], pos as u8);
        }
    }

    #[test]
    fn store_requires_grain_alignment() {
        reset_env();
        let cfg = cfg_with(0, "swa", 1);
        let mut cache_cfg = CacheConfig::new(4, 0.9, 0).unwrap();
        let engine = CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(2)).unwrap();
        let err = engine
            .gpu_cache
            .select_state_slice_to_store(0, 100, &engine.gpu_states, false)
            .unwrap_err();
        assert!(err.contains("multiple of KVSTORE_GRAIN"), "{err}");
    }

    #[test]
    fn swa_valid_start_and_prefix_cache_stats() {
        assert_eq!(CacheEngine::swa_valid_start(10, 4), 6);
        assert_eq!(CacheEngine::swa_valid_start(3, 8), 0);
        assert_eq!(CacheEngine::swa_valid_start(5, 0), 5);

        reset_env();
        let cfg = cfg_with(0, "swa", 1);
        let mut cache_cfg = CacheConfig::new(4, 0.9, 0).unwrap();
        let mut engine = CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(4)).unwrap();
        engine.record_prefix_cache_access(true);
        engine.record_prefix_cache_access(true);
        engine.record_prefix_cache_access(false);
        let stats = engine.prefix_cache_stats();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
        assert!((stats.hit_rate() - (2.0 / 3.0)).abs() < 1e-9);
    }

    #[test]
    fn copy_clone_zero_plan_updates_blocks() {
        reset_env();
        let cfg = cfg_with(2, "", 1);
        let mut cache_cfg = CacheConfig::new(4, 0.9, 0).unwrap();
        let mut engine = CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(4)).unwrap();
        let block_bytes = engine.gpu_cache.block_bytes;
        assert!(block_bytes > 0);
        engine.gpu_blocks[0..block_bytes].fill(0xAA);
        engine.gpu_blocks[2 * block_bytes..3 * block_bytes].fill(0x55);

        let invalid = CacheEngine::build_copy_plan(vec![(0, 1)], vec![], vec![4]);
        assert!(engine.apply_copy_plan(&invalid).is_err());
        assert!(engine.gpu_blocks[block_bytes..2 * block_bytes]
            .iter()
            .all(|&byte| byte == 0));

        let plan = CacheEngine::build_copy_plan(vec![(0, 1)], vec![(0, 3)], vec![2]);
        engine.apply_copy_plan(&plan).unwrap();

        assert!(engine.gpu_blocks[block_bytes..2 * block_bytes]
            .iter()
            .all(|&b| b == 0xAA));
        assert!(engine.gpu_blocks[3 * block_bytes..4 * block_bytes]
            .iter()
            .all(|&b| b == 0xAA));
        assert!(engine.gpu_blocks[2 * block_bytes..3 * block_bytes]
            .iter()
            .all(|&b| b == 0));
    }

    #[test]
    fn host_kv_offload_demote_promote_round_trip_and_metrics() {
        reset_env();
        let cfg = cfg_with(2, "", 1);
        let mut cache_cfg = CacheConfig::new(4, 0.9, 0).unwrap();
        let mut engine = CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(4)).unwrap();
        let blk_bytes = engine.block_bytes();
        assert!(blk_bytes > 0);

        engine.configure_host_kv_cache(blk_bytes * 2);

        for blk in 0..3 {
            let start = blk * blk_bytes;
            engine.gpu_blocks[start..start + blk_bytes].fill((blk as u8) + 10);
        }

        assert!(engine.demote_gpu_block_to_host(0, 0xAAAA, 0, 2).unwrap());
        assert!(engine.demote_gpu_block_to_host(1, 0xBBBB, 4, 1).unwrap());
        assert!(engine.demote_gpu_block_to_host(2, 0xCCCC, 5, 1).unwrap());

        assert!(engine.host_kv_pool.contains(0xAAAA));
        assert!(!engine.host_kv_pool.contains(0xBBBB));
        assert!(engine.host_kv_pool.contains(0xCCCC));

        let dst_start = 3 * blk_bytes;
        engine.gpu_blocks[dst_start..dst_start + blk_bytes].fill(0);
        assert!(engine.promote_host_block_to_gpu(0xAAAA, 3).unwrap());
        assert!(engine.gpu_blocks[dst_start..dst_start + blk_bytes]
            .iter()
            .all(|&b| b == 10));

        assert!(!engine.promote_host_block_to_gpu(0xBBBB, 3).unwrap());

        let m = engine.host_kv_metrics();
        assert_eq!(m.host_kv_demotions, 3);
        assert_eq!(m.host_kv_hits, 1);
        assert_eq!(m.host_kv_promotions, 1);
        assert_eq!(m.prefix_hit_blocks, 1);
        assert_eq!(m.host_evictions, 1);
        assert_eq!(m.cached_blocks, 2);
        assert_eq!(m.current_bytes, blk_bytes * 2);
    }

    #[test]
    fn cache_engine_pressure_plan_and_spill_round_trip() {
        reset_env();
        let cfg = cfg_with(2, "", 1);
        let mut cache_cfg = CacheConfig::new(4, 0.9, 0).unwrap();
        let mut engine = CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(8)).unwrap();
        let blk_bytes = engine.block_bytes();
        assert!(blk_bytes > 0);
        engine.configure_host_kv_cache(blk_bytes * 4);
        for blk in 0..8 {
            let s = blk * blk_bytes;
            engine.gpu_blocks[s..s + blk_bytes].fill((blk as u8) + 1);
        }

        // Plenty of free blocks: fast path (Normal) plans nothing.
        assert_eq!(engine.observe_kv_pressure(7, 8), KvPressureLevel::Normal);
        let candidates: Vec<KvBlockCandidate> = (0..8)
            .map(|i| KvBlockCandidate {
                block_id: i,
                content_hash: 0x100 + i as u64,
                bytes: blk_bytes,
                prefix_depth: i,
                priority: 1,
                last_touched_step: 1,
                hit_count: 1,
                active: i == 0,
                pinned: i == 7,
                request_opt_out: false,
            })
            .collect();
        let plan = engine.plan_kv_spill(&candidates, 7, 4, 100);
        assert!(plan.victims.is_empty());

        // Heavy pressure: Critical; spill 2 inactive blocks, protecting active/pinned.
        assert_eq!(engine.observe_kv_pressure(0, 8), KvPressureLevel::Critical);
        let plan = engine.plan_kv_spill(&candidates, 0, 2, 100);
        assert_eq!(plan.freed_blocks, 2);
        assert!(plan.victims.iter().all(|v| v.block_id != 0 && v.block_id != 7));
        let outcome = engine.apply_kv_spill(&plan);
        assert_eq!(outcome.demoted_blocks, 2, "{outcome:?}");
        assert!(outcome.failed.is_empty());
        let (b0, _b1) = (plan.victims[0].block_id, plan.victims[1].block_id);
        // Restore the first spilled block into block 6 and verify bytes.
        let h = plan.victims[0].content_hash;
        let dst = 6usize;
        let dst_start = dst * blk_bytes;
        engine.gpu_blocks[dst_start..dst_start + blk_bytes].fill(0);
        assert!(engine.promote_host_block_to_gpu(h, dst).unwrap());
        assert!(engine.gpu_blocks[dst_start..dst_start + blk_bytes]
            .iter()
            .all(|&b| b == (b0 as u8) + 1));
        let m = engine.host_kv_metrics();
        assert_eq!(m.host_kv_demotions, 2);
        assert_eq!(m.host_kv_promotions, 1);
    }

    #[test]
    fn pool_b_cuda_strides_and_slice_specs_match_asymmetric_qsa_geometry() {
        use crate::model_executor::models::qwen4::config::Qwen4TextConfig;

        let cfg = Qwen4TextConfig::default();
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.indexer_head_dim, 128);
        assert_eq!(cfg.indexer_compress_ratio, 4);

        let state = HybridStateGeometry::from_config(&cfg).unwrap();
        let num_slots = 4usize;
        let layout = HybridPoolBSlabLayout::new(&state, num_slots).unwrap();

        // Host qsa_idx_tail remains [3, head_dim] bf16 = 1536 B, while CUDA tail_state
        // uses (ratio - 1) * 3 * indexer_head_dim * sizeof(f32) = 4608 B.
        assert_eq!(layout.qsa_idx_tail_per_layer_per_slot, 1536);
        assert_eq!(layout.cuda_qsa_idx_tail_per_layer_per_slot(), 4608);
        assert_eq!(layout.cuda_ssm_per_layer_per_slot(), layout.ssm_per_layer_per_slot);
        assert_eq!(
            layout.cuda_gdn_conv_per_layer_per_slot(),
            layout.gdn_conv_per_layer_per_slot * 2
        );
        assert_eq!(layout.cuda_ple_conv_per_slot(), layout.ple_conv_per_slot * 2);
        assert_eq!(layout.cuda_ple_token_ctx_per_slot(), layout.ple_token_ctx_per_slot);
        assert_eq!(
            layout.cuda_qsa_tail_len_per_layer_per_slot(),
            layout.qsa_tail_len_per_layer_per_slot
        );

        let expected_allocs = [
            (PoolBSlabKind::GdnSsm, layout.gdn_ssm_bytes),
            (PoolBSlabKind::GdnConv, layout.cuda_gdn_conv_bytes()),
            (PoolBSlabKind::PleConv, layout.cuda_ple_conv_bytes()),
            (PoolBSlabKind::PleTokenCtx, layout.ple_token_ctx_bytes),
            (PoolBSlabKind::QsaIdxTail, layout.cuda_qsa_idx_tail_bytes()),
            (PoolBSlabKind::QsaTailLen, layout.qsa_tail_len_bytes),
        ];
        assert_eq!(layout.cuda_qsa_idx_tail_bytes(), layout.qsa_layers * num_slots * 4608);
        assert_eq!(layout.cuda_gdn_conv_bytes(), layout.gdn_conv_bytes * 2);
        assert_eq!(layout.cuda_ple_conv_bytes(), layout.ple_conv_bytes * 2);

        let specs = pool_b_cuda_slot_slice_specs(&layout);
        assert_eq!(
            specs.len(),
            2 * layout.gdn_layers + 2 + 2 * layout.qsa_layers
        );

        // Verify per-slab strides, exact allocation coverage across all slots, and
        // layer/slot offsets for state_slot = 0, 1, 2.
        for (kind, total_alloc) in expected_allocs {
            let matching: Vec<&PoolBSlotSliceSpec> =
                specs.iter().filter(|s| s.kind == kind).collect();
            assert!(!matching.is_empty());
            let sum_all_slots: usize = matching.iter().map(|s| s.len * num_slots).sum();
            assert_eq!(sum_all_slots, total_alloc, "mismatch for {kind:?}");
        }

        let qsa_tail_specs: Vec<&PoolBSlotSliceSpec> = specs
            .iter()
            .filter(|s| s.kind == PoolBSlabKind::QsaIdxTail)
            .collect();
        assert_eq!(qsa_tail_specs.len(), layout.qsa_layers);
        for (q, spec) in qsa_tail_specs.iter().enumerate() {
            assert_eq!(spec.stride, 4608);
            assert_eq!(spec.len, 4608);
            let layer_base = q * num_slots * layout.cuda_qsa_idx_tail_per_layer_per_slot();
            for slot in 0..3 {
                let off = spec.in_slab_offset(slot);
                assert_eq!(off, layer_base + slot * 4608);
                assert!(off + spec.len <= layout.cuda_qsa_idx_tail_bytes());
            }
        }

        // Also check GdnConv (*2), PleConv (*2), and non-4 compress_ratio = 6.
        let gdn_conv_specs: Vec<&PoolBSlotSliceSpec> = specs
            .iter()
            .filter(|s| s.kind == PoolBSlabKind::GdnConv)
            .collect();
        assert_eq!(gdn_conv_specs.len(), layout.gdn_layers);
        for (g, spec) in gdn_conv_specs.iter().enumerate() {
            let expected_stride = layout.gdn_conv_per_layer_per_slot * 2;
            assert_eq!(spec.stride, expected_stride);
            assert_eq!(spec.len, expected_stride);
            for slot in 0..3 {
                assert_eq!(
                    spec.in_slab_offset(slot),
                    g * num_slots * expected_stride + slot * expected_stride
                );
            }
        }
        let ple_conv_spec = specs
            .iter()
            .find(|s| s.kind == PoolBSlabKind::PleConv)
            .unwrap();
        assert_eq!(ple_conv_spec.stride, layout.ple_conv_per_slot * 2);
        assert_eq!(ple_conv_spec.len, layout.ple_conv_per_slot * 2);
        for slot in 0..3 {
            assert_eq!(
                ple_conv_spec.in_slab_offset(slot),
                slot * (layout.ple_conv_per_slot * 2)
            );
        }

        let mut ratio6_cfg = cfg;
        ratio6_cfg.indexer_compress_ratio = 6;
        let state6 = HybridStateGeometry::from_config(&ratio6_cfg).unwrap();
        let layout6 = HybridPoolBSlabLayout::new(&state6, 3).unwrap();
        // (6 - 1) * 3 * 128 * 4 = 7680 B
        assert_eq!(layout6.cuda_qsa_idx_tail_per_layer_per_slot(), 7680);
        let specs6 = pool_b_cuda_slot_slice_specs(&layout6);
        let q0_tail6 = specs6
            .iter()
            .find(|s| s.kind == PoolBSlabKind::QsaIdxTail)
            .unwrap();
        assert_eq!(q0_tail6.stride, 7680);
        assert_eq!(q0_tail6.in_slab_offset(1), 7680);
        assert_eq!(q0_tail6.in_slab_offset(2), 15360);
    }

    #[test]
    fn modelopt_a1_fp8_ssm_and_a3_fp8k_fp4v_kv_layout_and_snapshot_roundtrip() {
        use crate::environ::{environment_test_lock, EnvironmentRestore};
        use crate::model_executor::models::qwen4::kv_cache::KvCacheStorage;

        let _guard = environment_test_lock();
        let keys = [
            "DRAGHAENGINE_SSM_DTYPE",
            "DRAGHAENGINE_KV_CACHE_DTYPE",
            "DRAGHAENGINE_INDEX_KEY_DTYPE",
            "DRAGHAENGINE_PROFILE",
        ];
        let _restore = EnvironmentRestore::capture(&keys);
        for k in keys {
            std::env::remove_var(k);
        }

        // Production head/tile dimensions on a compact 4-layer (3 GDN + 1 QSA) fixture:
        // D=256, 2 KV heads, idx_head_dim=128 (ratio=4), 32 GDN V heads, K=128, V=128 (2 tiles of 64).
        let mut cfg = qwen4_cfg_attr(4);
        cfg.set("head_dim", serde_json::json!(256));
        cfg.set("partial_rotary_factor", serde_json::json!(0.25));
        cfg.set(
            "rope_parameters",
            serde_json::json!({
                "rope_type": "mrope",
                "rope_theta": 10000000.0,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": true
            }),
        );
        cfg.set("num_key_value_heads", serde_json::json!(2));
        cfg.set("indexer_head_dim", serde_json::json!(128));
        cfg.set("indexer_compress_ratio", serde_json::json!(4));
        cfg.set("linear_num_key_heads", serde_json::json!(16));
        cfg.set("linear_num_value_heads", serde_json::json!(32));
        cfg.set("linear_key_head_dim", serde_json::json!(128));
        cfg.set("linear_value_head_dim", serde_json::json!(128));

        // Baseline BF16 SSM for comparison
        std::env::set_var("DRAGHAENGINE_SSM_DTYPE", "bf16");
        std::env::set_var("DRAGHAENGINE_KV_CACHE_DTYPE", "fp8k_fp4v");
        std::env::set_var("DRAGHAENGINE_INDEX_KEY_DTYPE", "int8");
        Envs::refresh_cache();

        let mut cache_cfg = CacheConfig::new(64, 0.9, 0).unwrap();
        let eng_bf16 = CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(4)).unwrap();
        let pb_bf16 = eng_bf16.gpu_cache.pool_b_layout.unwrap();
        assert!(pb_bf16.ssm_is_bf16);
        assert!(!pb_bf16.ssm_is_fp8);
        assert_eq!(pb_bf16.gdn_ssm_scales_bytes, 0);

        // A3: Mixed FP8-K (272 B/head) / NVFP4-V (144 B/head) -> 832 B/tok/layer main KV + 36 B/tok/layer INT8 idx
        // (= 8,320 + 360 = 8,680 B/tok across 10 QSA layers).
        let geo = eng_bf16.gpu_cache.hybrid_geometry().unwrap();
        assert_eq!(geo.paged.kv_storage, KvCacheStorage::Fp8K_Fp4V);
        assert_eq!(geo.paged.k_token_bytes(), 2 * 272);
        assert_eq!(geo.paged.v_token_bytes(), 2 * 144);
        assert_eq!(geo.paged.bytes_per_token(), 868);
        assert_eq!(10 * geo.paged.bytes_per_token(), 8_680);
        assert_eq!(eng_bf16.gpu_cache.block_bytes, 64 * 868);

        // A1: Dynamic per-[K,64] tile FP8 GDN state
        std::env::set_var("DRAGHAENGINE_SSM_DTYPE", "fp8");
        Envs::refresh_cache();
        let mut eng_fp8 = CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(4)).unwrap();
        let pb_fp8 = eng_fp8.gpu_cache.pool_b_layout.unwrap();
        assert!(!pb_fp8.ssm_is_bf16);
        assert!(pb_fp8.ssm_is_fp8);
        assert_eq!(pb_fp8.gdn_ssm_bytes * 2, pb_bf16.gdn_ssm_bytes);
        // 32 V heads * ceil(128/64)=2 tiles * 4 B = 256 B per layer per slot
        assert_eq!(pb_fp8.ssm_scale_per_layer_per_slot, 32 * 2 * 4);
        assert_eq!(
            pb_fp8.gdn_ssm_scales_bytes,
            pb_fp8.gdn_layers * pb_fp8.num_state_slots * 256
        );
        assert_eq!(
            pb_fp8.total_bytes,
            pb_fp8.num_state_slots * eng_fp8.gpu_cache.state_bytes
        );

        // Verify Pool B snapshot / restore / clone / zero include GdnSsmScales.
        let specs = pool_b_slot_slice_specs(&pb_fp8);
        let scale_specs: Vec<_> = specs
            .iter()
            .filter(|s| s.kind == PoolBSlabKind::GdnSsmScales)
            .collect();
        assert_eq!(scale_specs.len(), pb_fp8.gdn_layers);
        for (i, spec) in scale_specs.iter().enumerate() {
            let off = spec.slot_offset(0);
            eng_fp8.gpu_states[off..off + spec.len].fill(((i + 7) & 0xFF) as u8);
        }
        let snap = eng_fp8.capture_pool_b_snapshot(0).unwrap();
        assert_eq!(snap.len(), eng_fp8.gpu_cache.state_bytes);
        eng_fp8.restore_pool_b_snapshot(1, &snap).unwrap();
        for (i, spec) in scale_specs.iter().enumerate() {
            let off1 = spec.slot_offset(1);
            let expected = ((i + 7) & 0xFF) as u8;
            assert!(eng_fp8.gpu_states[off1..off1 + spec.len]
                .iter()
                .all(|&b| b == expected));
        }
        eng_fp8.zero_states(&[0]).unwrap();
        for spec in &scale_specs {
            let off0 = spec.slot_offset(0);
            assert!(eng_fp8.gpu_states[off0..off0 + spec.len]
                .iter()
                .all(|&b| b == 0));
        }
    }

    #[test]
    fn prefix_cache_gpu_pool_b_planner_and_snapshot_pool_roundtrip() {
        let _guard = crate::environ::environment_test_lock();
        reset_env();
        let slot_bytes = 32 * 1024 * 1024usize; // ~32 MiB per Pool B slot
        let avail_40g = 40usize * 1024 * 1024 * 1024;
        // Auto mode with prefix cache ON uses up to 25% of available VRAM, capped at 256.
        assert_eq!(
            plan_prefix_cache_gpu_pool_b_slots(avail_40g, slot_bytes, true, false, None),
            DEFAULT_PREFIX_CACHE_GPU_SLOTS
        );
        // Prefix cache OFF -> 0 slots.
        assert_eq!(
            plan_prefix_cache_gpu_pool_b_slots(avail_40g, slot_bytes, false, false, None),
            0
        );
        // Low-VRAM mode -> 0 slots in auto mode.
        assert_eq!(
            plan_prefix_cache_gpu_pool_b_slots(avail_40g, slot_bytes, true, true, None),
            0
        );
        // Explicit 0 disables; explicit positive is honored up to 50% VRAM cap.
        assert_eq!(
            plan_prefix_cache_gpu_pool_b_slots(avail_40g, slot_bytes, true, false, Some(0)),
            0
        );
        assert_eq!(
            plan_prefix_cache_gpu_pool_b_slots(avail_40g, slot_bytes, true, true, Some(64)),
            64
        );
        // Tight VRAM (1 GiB): 25% = 256 MiB -> 8 slots.
        assert_eq!(
            plan_prefix_cache_gpu_pool_b_slots(1usize << 30, slot_bytes, true, false, None),
            8
        );

        // Verify CPU/host-mirror PoolBSnapshotPool capture -> zero -> restore -> free/reuse.
        let cfg = qwen4_cfg_attr(8);
        let mut cache_cfg = CacheConfig::new(64, 0.9, 0).unwrap();
        let mut eng = CacheEngine::new(&mut cache_cfg, &cfg, 2, true, Some(4)).unwrap();
        eng.init_pool_b_snapshot_pool(2, None).unwrap();
        assert_eq!(eng.pool_b_snapshot_pool_capacity(), 2);

        let pb = eng.gpu_cache.pool_b_layout.unwrap();
        let specs = pool_b_slot_slice_specs(&pb);
        for (idx, spec) in specs.iter().enumerate() {
            let off = spec.slot_offset(0);
            eng.gpu_states[off..off + spec.len].fill(((idx * 13 + 5) & 0xFF) as u8);
        }

        let snap_slot = eng.allocate_pool_b_snapshot_slot().unwrap();
        eng.capture_pool_b_to_gpu_slot_on_stream(0, snap_slot, None)
            .unwrap();
        eng.zero_states(&[0]).unwrap();
        eng.restore_pool_b_from_gpu_slot_on_stream(1, snap_slot, None)
            .unwrap();
        for (idx, spec) in specs.iter().enumerate() {
            let off1 = spec.slot_offset(1);
            let expected = ((idx * 13 + 5) & 0xFF) as u8;
            assert!(eng.gpu_states[off1..off1 + spec.len]
                .iter()
                .all(|&b| b == expected));
        }

        let snap_slot2 = eng.allocate_pool_b_snapshot_slot().unwrap();
        assert_ne!(snap_slot, snap_slot2);
        assert!(eng.allocate_pool_b_snapshot_slot().is_none());
        eng.free_pool_b_snapshot_slot(snap_slot);
        assert_eq!(eng.allocate_pool_b_snapshot_slot(), Some(snap_slot));
    }
}
