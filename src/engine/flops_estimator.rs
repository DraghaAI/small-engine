//! Actual-FLOPs estimator (2 FLOPs per multiply-add regardless of precision).
//! Port of `csrc/engine/flops_estimator.hpp`.

use std::collections::BTreeMap;

/// `engram_cfg`.
#[derive(Clone, Debug, Default)]
pub struct EngramCfg {
    pub n_embed_per_ngram: Vec<i32>,
    pub engram_layer_ids: Vec<i32>,
}

/// `shared_layer_metadata`.
#[derive(Clone, Debug, Default)]
pub struct SharedLayerMetadata {
    pub index_candidate_blocks: Vec<i32>,
    pub index_candidate_block_size: Vec<i32>,
    pub is_kv_source_list: Vec<bool>,
    pub is_index_source_list: Vec<bool>,
    pub is_index_k_source_list: Vec<bool>,
}

/// Metadata for FLOPs estimation (Python `metadata` object fields).
#[derive(Clone, Debug, Default)]
pub struct FlopsMetadata {
    pub n_layer: i32,
    pub n_prefill_layer: i32,
    pub n_embed: i32,
    pub vocab_size: i32,
    pub n_head: i32,
    pub q_lora_rank: i32,
    pub q_head_dim: i32,
    pub o_head_dim: i32,
    pub n_wv_group: i32,
    pub fp8_mlp: bool,
    pub moe_intermediate_size: i32,
    pub moe_top_k: i32,
    pub n_shared_experts: i32,
    pub n_routed_experts: i32,
    pub hc_enabled: bool,
    pub hc_mult: i32,
    pub hc_shifted: bool,
    pub engram_cfg: EngramCfg,
    pub engram_fp8_proj: bool,
    pub fp8_attn: bool,
    pub indexer_use_fp4: bool,
    pub window_size: i32,
    pub kv_compress_ratio_list: Vec<i32>,
    pub topk_tokens: Vec<i32>,
    pub index_attn_num_heads: Vec<i32>,
    pub index_attn_head_dim: Vec<i32>,
    pub has_packed_kv_list: Vec<bool>,
    pub use_swa_list: Vec<bool>,
    pub indexer_use_kproj_list: Vec<bool>,
    pub shared_layer_metadata: SharedLayerMetadata,
}

#[derive(Clone, Copy, Debug)]
struct QueryRange {
    begin: i64,
    end: i64,
    swa_pairs: i64,
}
impl QueryRange {
    fn rows(&self) -> i64 {
        self.end - self.begin
    }
}

#[derive(Clone, Copy, Debug)]
struct PairTerm {
    ratio: i64,
    cap: i64,
    shift: i64,
    full_coef: i64,
    consumer_coef: i64,
}
impl PairTerm {
    fn count(&self, queries: &QueryRange) -> i64 {
        pairs(
            queries.begin + self.shift,
            queries.end + self.shift,
            self.ratio,
            self.cap,
        )
    }
}

/// `floor_prefix`: sum floor(t/ratio), t=1..n.
fn floor_prefix(n: i64, ratio: i64) -> i64 {
    let blocks = n / ratio;
    blocks * (n + 1) - ratio * blocks * (blocks + 1) / 2
}
/// `capped_prefix`: sum min(floor(t/ratio), cap), t=1..n.
fn capped_prefix(n: i64, ratio: i64, cap: i64) -> i64 {
    let stop = n.min(ratio * cap);
    floor_prefix(stop, ratio) + (n - stop) * cap
}
/// `pairs`.
fn pairs(begin: i64, end: i64, ratio: i64, cap: i64) -> i64 {
    if cap == 0 {
        floor_prefix(end, ratio) - floor_prefix(begin, ratio)
    } else {
        capped_prefix(end, ratio, cap) - capped_prefix(begin, ratio, cap)
    }
}

/// `FlopsEstimator`.
pub struct FlopsEstimator {
    compact: bool,
    keep_tokens: i64,
    producer_non_attn_per_row: i64,
    consumer_non_attn_per_row: i64,
    logits_per_row: i64,
    window_size: i64,
    has_truncated_swa: bool,
    full_attn_per_row: i64,
    consumer_attn_per_row: i64,
    full_swa_coef: i64,
    consumer_swa_coef: i64,
    decode_kproj_per_row: i64,
    kproj_terms: Vec<(i64, i64)>,
    pair_terms: Vec<PairTerm>,
}

impl FlopsEstimator {
    pub fn new(metadata: &FlopsMetadata, yoco_mode: &str, keep_tokens: i64) -> FlopsEstimator {
        let compact = yoco_mode == "compact";
        let truncate = yoco_mode != "off";
        let mut e = FlopsEstimator {
            compact,
            keep_tokens,
            producer_non_attn_per_row: 0,
            consumer_non_attn_per_row: 0,
            logits_per_row: 0,
            window_size: 0,
            has_truncated_swa: false,
            full_attn_per_row: 0,
            consumer_attn_per_row: 0,
            full_swa_coef: 0,
            consumer_swa_coef: 0,
            decode_kproj_per_row: 0,
            kproj_terms: Vec::new(),
            pair_terms: Vec::new(),
        };
        e.init_attention(metadata, truncate);
        e.init_non_attention(metadata);
        e.init_logits(metadata);
        e
    }

    /// `calc_flops`. Returns `(attention, total)`.
    pub fn calc_flops(
        &self,
        q: i64,
        k: i64,
        is_prompt: bool,
        full_len: i64,
        swa_valid_start: i64,
    ) -> (i64, i64) {
        let (full, consumer) = self.query_ranges(q, k, is_prompt, full_len, swa_valid_start);
        let attn = self.calc_attn_flops(&full, &consumer, is_prompt);
        let non_attn = self.calc_non_attn_flops(full.rows(), consumer.rows());
        let logits = self.calc_logits_flops(q, is_prompt);
        (attn, attn + non_attn + logits)
    }

    fn init_non_attention(&mut self, m: &FlopsMetadata) {
        let n_layer = m.n_layer as i64;
        let n_prefill_layer = m.n_prefill_layer as i64;
        let (producer_mlp, consumer_mlp) = mlp_flops_per_row(m, n_layer, n_prefill_layer);
        let (producer_router, consumer_router) = router_flops_per_row(m, n_layer, n_prefill_layer);
        let (producer_hc, consumer_hc) = self.hc_flops_per_row(m, n_layer, n_prefill_layer);
        let (producer_engram, consumer_engram) =
            FlopsEstimator::engram_flops_per_row(m, n_prefill_layer);
        self.producer_non_attn_per_row =
            producer_mlp + producer_router + producer_hc + producer_engram;
        self.consumer_non_attn_per_row =
            consumer_mlp + consumer_router + consumer_hc + consumer_engram;
    }

    fn init_logits(&mut self, m: &FlopsMetadata) {
        self.logits_per_row = 2 * m.n_embed as i64 * m.vocab_size as i64;
    }

    fn mlp_flops_per_row(m: &FlopsMetadata, n_layer: i64, n_prefill_layer: i64) -> (i64, i64) {
        let hidden = m.n_embed as i64;
        let coef = 2i64;
        let width = m.moe_intermediate_size as i64;
        let experts = m.moe_top_k as i64 + m.n_shared_experts as i64;
        let per_row = coef * 3 * hidden * width * experts;
        (
            n_prefill_layer * per_row,
            (n_layer - n_prefill_layer) * per_row,
        )
    }
    fn router_flops_per_row(m: &FlopsMetadata, n_layer: i64, n_prefill_layer: i64) -> (i64, i64) {
        let hidden = m.n_embed as i64;
        let per_row = 2 * hidden * m.n_routed_experts as i64;
        (
            n_prefill_layer * per_row,
            (n_layer - n_prefill_layer) * per_row,
        )
    }
    fn hc_flops_per_row(
        &self,
        m: &FlopsMetadata,
        n_layer: i64,
        n_prefill_layer: i64,
    ) -> (i64, i64) {
        if !m.hc_enabled {
            return (0, 0);
        }
        let hidden = m.n_embed as i64;
        let c = m.hc_mult as i64;
        let shifted = m.hc_shifted;
        let mix = 2 * c * hidden;
        let pre = 2 * c * hidden * c * (c + 2) + mix;
        let post = 2 * c * (c + 1) * hidden;
        let sublayer = pre + post;
        let head = mix + if shifted { 0 } else { 2 * c * hidden * c };
        let boundary = if self.compact && n_prefill_layer < n_layer {
            pre
        } else {
            0
        };
        (
            2 * sublayer * n_prefill_layer - if shifted { mix } else { 0 } + boundary,
            2 * sublayer * (n_layer - n_prefill_layer) + head - boundary,
        )
    }
    fn engram_flops_per_row(m: &FlopsMetadata, n_prefill_layer: i64) -> (i64, i64) {
        if m.engram_cfg.n_embed_per_ngram.is_empty() && m.engram_cfg.engram_layer_ids.is_empty() {
            return (0, 0);
        }
        let hidden = m.n_embed as i64;
        let c = m.hc_mult as i64;
        let embed: i64 = m
            .engram_cfg
            .n_embed_per_ngram
            .iter()
            .map(|&w| w as i64)
            .sum();
        let per_row = 2 * embed * hidden * (c + 1) + 2 * c * hidden;
        let mut producer = 0;
        let mut consumer = 0;
        for &layer in &m.engram_cfg.engram_layer_ids {
            if (layer as i64) < n_prefill_layer {
                producer += per_row;
            } else {
                consumer += per_row;
            }
        }
        (producer, consumer)
    }

    fn init_attention(&mut self, m: &FlopsMetadata, truncate: bool) {
        let n_layer = m.n_layer as usize;
        let n_prefill_layer = m.n_prefill_layer as i64;
        let hidden = m.n_embed as i64;
        let heads = m.n_head as i64;
        let q_rank = m.q_lora_rank as i64;
        let head_dim = m.q_head_dim as i64;
        let o_dim = m.o_head_dim as i64;
        let wv_groups = m.n_wv_group as i64;
        self.window_size = m.window_size as i64;
        let shared = &m.shared_layer_metadata;
        let ratios = &m.kv_compress_ratio_list;
        let topks = &m.topk_tokens;
        let idx_heads = &m.index_attn_num_heads;
        let idx_dims = &m.index_attn_head_dim;
        let candidate_blocks = &shared.index_candidate_blocks;
        let candidate_sizes = &shared.index_candidate_block_size;
        let packed = &m.has_packed_kv_list;
        let swas = &m.use_swa_list;
        let kprojs = &m.indexer_use_kproj_list;
        let kv_sources = &shared.is_kv_source_list;
        let index_sources = &shared.is_index_source_list;
        let index_k_sources = &shared.is_index_k_source_list;

        let mut kproj_coefs: BTreeMap<i64, i64> = BTreeMap::new();
        let mut pair_coefs: BTreeMap<(i64, i64, i64), (i64, i64)> = BTreeMap::new();
        let get = |v: &Vec<i32>, i: usize| v.get(i).copied().unwrap_or(0) as i64;
        let getb = |v: &Vec<bool>, i: usize| v.get(i).copied().unwrap_or(false);

        for i in 0..n_layer {
            let ratio = if getb(packed, i) { get(ratios, i) } else { 0 };
            let topk = get(topks, i);
            let use_swa = getb(swas, i) && self.window_size > 0;
            let consumer = truncate && (i as i64) >= n_prefill_layer;
            let compact_queries = consumer && self.compact;
            self.has_truncated_swa |= use_swa && consumer;
            let local_index = topk > 0 && getb(index_sources, i);
            let kv_source = getb(packed, i) && getb(kv_sources, i);
            let idx_h = if local_index { get(idx_heads, i) } else { 0 };
            let idx_d = if local_index { get(idx_dims, i) } else { 0 };
            assert!(
                !local_index || getb(kprojs, i),
                "FLOPs estimator requires KProject for index attention"
            );

            let mut q_coef = 2 * hidden * (q_rank + if getb(swas, i) { head_dim } else { 0 });
            q_coef += 2 * q_rank * (heads * head_dim + idx_h * idx_d);
            q_coef += 2 * heads * head_dim * o_dim;
            q_coef += 2 * wv_groups * o_dim * hidden;
            q_coef += 2 * hidden * idx_h;
            if compact_queries {
                self.consumer_attn_per_row += q_coef;
            } else {
                self.full_attn_per_row += q_coef;
            }

            let compressor_outputs = if ratio == 1 { 1 } else { 2 };
            if kv_source {
                self.full_attn_per_row += 2 * hidden * compressor_outputs * head_dim;
            }
            if local_index && getb(index_k_sources, i) {
                let coef = 2 * head_dim * idx_d;
                *kproj_coefs.entry(ratio).or_insert(0) += coef;
                self.decode_kproj_per_row += coef;
            }

            let core_coef = 2 * heads * 2 * head_dim;
            if use_swa {
                if consumer {
                    self.consumer_swa_coef += core_coef;
                } else {
                    self.full_swa_coef += core_coef;
                }
            }
            let add_pairs = |map: &mut BTreeMap<(i64, i64, i64), (i64, i64)>,
                             ratio: i64,
                             cap: i64,
                             shift: i64,
                             coef: i64,
                             consumer: bool| {
                let entry = map.entry((ratio, cap, shift)).or_insert((0, 0));
                if consumer {
                    entry.1 += coef;
                } else {
                    entry.0 += coef;
                }
            };
            if ratio > 0 {
                add_pairs(&mut pair_coefs, ratio, topk, 0, core_coef, compact_queries);
            }
            let local_index_coef = 2 * idx_h * idx_d;
            if local_index && get(candidate_blocks, i) > 0 {
                let block = get(candidate_sizes, i);
                add_pairs(
                    &mut pair_coefs,
                    ratio * block,
                    get(candidate_blocks, i),
                    ratio * (block - 1),
                    local_index_coef * block,
                    compact_queries,
                );
            } else if local_index {
                add_pairs(
                    &mut pair_coefs,
                    ratio,
                    0,
                    0,
                    local_index_coef,
                    compact_queries,
                );
            }
        }
        self.kproj_terms = kproj_coefs.into_iter().collect();
        self.pair_terms = pair_coefs
            .into_iter()
            .map(
                |((ratio, cap, shift), (full_coef, consumer_coef))| PairTerm {
                    ratio,
                    cap,
                    shift,
                    full_coef,
                    consumer_coef,
                },
            )
            .collect();
    }

    fn query_ranges(
        &self,
        q: i64,
        k: i64,
        is_prompt: bool,
        full_len: i64,
        swa_valid_start: i64,
    ) -> (QueryRange, QueryRange) {
        assert!(q > 0 && k >= q, "invalid sequence lengths");
        let full_len = if full_len == -1 { k } else { full_len };
        assert!(
            !is_prompt || full_len >= k,
            "full_len must cover the prefill chunk"
        );
        let start = k - q;
        assert!(
            swa_valid_start >= 0 && swa_valid_start <= start,
            "invalid SWA valid start"
        );
        let full = QueryRange {
            begin: start,
            end: k,
            swa_pairs: if self.window_size > 0 {
                pairs(
                    start - swa_valid_start,
                    k - swa_valid_start,
                    1,
                    self.window_size,
                )
            } else {
                0
            },
        };
        let mut consumer = full;
        if is_prompt && (self.compact || self.has_truncated_swa) {
            let cutoff = full_len - self.keep_tokens;
            if self.compact {
                consumer.begin = cutoff.clamp(start, k - 1);
            }
            let swa_start = swa_valid_start.max(cutoff);
            consumer.swa_pairs = if self.window_size > 0 {
                pairs(
                    (consumer.begin - swa_start).max(0),
                    (k - swa_start).max(0),
                    1,
                    self.window_size,
                )
            } else {
                0
            };
        }
        (full, consumer)
    }

    fn calc_non_attn_flops(&self, full_rows: i64, consumer_rows: i64) -> i64 {
        full_rows * self.producer_non_attn_per_row + consumer_rows * self.consumer_non_attn_per_row
    }
    fn calc_logits_flops(&self, q: i64, is_prompt: bool) -> i64 {
        let rows = if is_prompt { 1 } else { q };
        rows * self.logits_per_row
    }
    fn calc_kproj_flops(&self, full: &QueryRange, is_prompt: bool) -> i64 {
        if !is_prompt {
            return self.decode_kproj_per_row * full.rows();
        }
        let mut total = 0;
        for &(ratio, coef) in &self.kproj_terms {
            let rows = ((full.end / ratio) - (full.begin / ratio)).max(1);
            total += coef * rows;
        }
        total
    }
    fn calc_pair_flops(&self, full: &QueryRange, consumer: &QueryRange) -> i64 {
        let mut total = 0;
        for term in &self.pair_terms {
            total += term.full_coef * term.count(full);
            total += term.consumer_coef * term.count(consumer);
        }
        total
    }
    fn calc_attn_flops(&self, full: &QueryRange, consumer: &QueryRange, is_prompt: bool) -> i64 {
        self.full_attn_per_row * full.rows()
            + self.consumer_attn_per_row * consumer.rows()
            + self.full_swa_coef * full.swa_pairs
            + self.consumer_swa_coef * consumer.swa_pairs
            + self.calc_kproj_flops(full, is_prompt)
            + self.calc_pair_flops(full, consumer)
    }
}

fn mlp_flops_per_row(m: &FlopsMetadata, n_layer: i64, n_prefill_layer: i64) -> (i64, i64) {
    FlopsEstimator::mlp_flops_per_row(m, n_layer, n_prefill_layer)
}
fn router_flops_per_row(m: &FlopsMetadata, n_layer: i64, n_prefill_layer: i64) -> (i64, i64) {
    FlopsEstimator::router_flops_per_row(m, n_layer, n_prefill_layer)
}

/// FLOPs and HBM traffic attributed to one Qwen4 component group for a single step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4ComponentCost {
    pub flops: u64,
    pub hbm_bytes: u64,
}

/// Per-step Qwen4 FLOPs and HBM bytes broken down across its 5 component groups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4StepCost {
    /// 30x Gated DeltaNet layers.
    pub gdn: Qwen4ComponentCost,
    /// 10x QSA + Indexer layers.
    pub qsa: Qwen4ComponentCost,
    /// 40x MoE layers (8 active FP8 routed experts + 1 BF16 shared expert).
    pub moe: Qwen4ComponentCost,
    /// 80x Hyper-Connection projections (2 per transformer layer).
    pub hc: Qwen4ComponentCost,
    /// 1x Per-Layer Embedding layer.
    pub ple: Qwen4ComponentCost,
}

impl Qwen4StepCost {
    /// Sum of FLOPs across all 5 Qwen4 component groups.
    pub fn total_flops(&self) -> u64 {
        self.gdn.flops + self.qsa.flops + self.moe.flops + self.hc.flops + self.ple.flops
    }

    /// Sum of HBM bytes across all 5 Qwen4 component groups.
    pub fn total_hbm_bytes(&self) -> u64 {
        self.gdn.hbm_bytes
            + self.qsa.hbm_bytes
            + self.moe.hbm_bytes
            + self.hc.hbm_bytes
            + self.ple.hbm_bytes
    }
}

/// Exact Qwen4-35B-A3B-FP8 FLOPs and HBM byte estimator metadata.
///
/// Models the verified 3:1 hybrid architecture separately for:
/// - 30x Gated DeltaNet (GDN) layers (`in_proj_qkvzab`, causal `conv1d`, delta-rule state, `out_proj`)
/// - 10x Qwen Sparse Attention (QSA) + Indexer layers (`qkv_idx_proj`, dense bypass `<= 2048` / top-`2048` sparse above, `o_proj`)
/// - 40x MoE layers (`8` active `[128,128]` FP8 routed experts + `1` BF16 shared expert + router)
/// - 80x Hyper-Connection (HC) projections (`2` per layer: `W_down`, `W_up`, `W_inject`, `hc_norm`)
/// - 1x Per-Layer Embedding (PLE) layer (`16x128 B` FP8 gather, `key_proj`, `value_proj`, dilated `conv1d`)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4FlopsMetadata {
    pub hidden_size: usize,
    pub num_gdn_layers: usize,
    pub num_qsa_layers: usize,
    pub num_moe_layers: usize,
    pub num_hc_projections: usize,
    pub num_ple_layers: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub ssm_bytes_per_element: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub qsa_head_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub num_routed_experts: usize,
    pub moe_top_k: usize,
    pub moe_intermediate_size: usize,
    pub n_shared_experts: usize,
    pub shared_expert_intermediate_size: usize,
    pub fp8_block_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub kv_bytes_per_element: usize,
    pub bf16_bytes_per_element: usize,
    pub fp8_bytes_per_element: usize,
}

impl Default for Qwen4FlopsMetadata {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            num_gdn_layers: 30,
            num_qsa_layers: 10,
            num_moe_layers: 40,
            num_hc_projections: 80,
            num_ple_layers: 1,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            ssm_bytes_per_element: 4,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            qsa_head_dim: 256,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            num_routed_experts: 256,
            moe_top_k: 8,
            moe_intermediate_size: 512,
            n_shared_experts: 1,
            shared_expert_intermediate_size: 512,
            fp8_block_size: 128,
            hc_count: 4,
            hc_lowrank: 256,
            ple_embed_dim: 2048,
            ple_conv_kernel_size: 4,
            kv_bytes_per_element: 2,
            bf16_bytes_per_element: 2,
            fp8_bytes_per_element: 1,
        }
    }
}

impl Qwen4FlopsMetadata {
    /// Construct metadata from a parsed [`Qwen4TextConfig`].
    pub fn from_qwen4_config(
        cfg: &crate::model_executor::models::qwen4::config::Qwen4TextConfig,
    ) -> Self {
        let gdn_layers = cfg.num_linear_attention_layers();
        let qsa_layers = cfg.num_full_attention_layers();
        let total_layers = cfg.num_hidden_layers;
        let ssm_bytes = if cfg.mamba_ssm_dtype == "bfloat16" || cfg.mamba_ssm_dtype == "bf16" {
            2
        } else {
            4
        };
        Self {
            hidden_size: cfg.hidden_size,
            num_gdn_layers: gdn_layers,
            num_qsa_layers: qsa_layers,
            num_moe_layers: total_layers,
            num_hc_projections: total_layers * 2,
            num_ple_layers: usize::from(total_layers > 0),
            linear_num_key_heads: cfg.linear_num_key_heads,
            linear_num_value_heads: cfg.linear_num_value_heads,
            linear_key_head_dim: cfg.linear_key_head_dim,
            linear_value_head_dim: cfg.linear_value_head_dim,
            linear_conv_kernel_dim: cfg.linear_conv_kernel_dim,
            ssm_bytes_per_element: ssm_bytes,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            qsa_head_dim: cfg.head_dim,
            indexer_n_heads: cfg.indexer_n_heads,
            indexer_kv_heads: cfg.indexer_kv_heads,
            indexer_head_dim: cfg.indexer_head_dim,
            indexer_budget: cfg.indexer_budget,
            indexer_compress_ratio: cfg.indexer_compress_ratio,
            num_routed_experts: cfg.num_experts,
            moe_top_k: cfg.num_experts_per_tok,
            moe_intermediate_size: cfg.moe_intermediate_size,
            n_shared_experts: 1,
            shared_expert_intermediate_size: cfg.shared_expert_intermediate_size,
            fp8_block_size: 128,
            hc_count: cfg.hc_count,
            hc_lowrank: cfg.hc_lowrank,
            ple_embed_dim: cfg.ple_embed_dim,
            ple_conv_kernel_size: cfg.ple_conv_kernel_size,
            kv_bytes_per_element: 2,
            bf16_bytes_per_element: 2,
            fp8_bytes_per_element: 1,
        }
    }

    /// Estimate a homogeneous decode step with `batch_size` sequences at `context_len`.
    pub fn estimate_decode_step(&self, batch_size: usize, context_len: usize) -> Qwen4StepCost {
        self.estimate_step(batch_size, batch_size, context_len, false)
    }

    /// Estimate a single-sequence causal prefill step of length `seq_len`.
    pub fn estimate_prefill_step(&self, seq_len: usize) -> Qwen4StepCost {
        self.estimate_step(seq_len, 1, seq_len, true)
    }

    /// Estimate per-step FLOPs and HBM bytes across all 5 Qwen4 component groups.
    pub fn estimate_step(
        &self,
        num_tokens: usize,
        num_seqs: usize,
        context_len: usize,
        is_prompt: bool,
    ) -> Qwen4StepCost {
        if num_tokens == 0 {
            return Qwen4StepCost::default();
        }
        let t = num_tokens as u64;
        let s = num_seqs.max(1) as u64;
        let h = self.hidden_size as u64;
        let bf16 = self.bf16_bytes_per_element as u64;
        let fp8 = self.fp8_bytes_per_element as u64;
        let kv_b = self.kv_bytes_per_element as u64;

        // 1. GDN layers (30x)
        let qk_w = (self.linear_num_key_heads * self.linear_key_head_dim) as u64;
        let v_w = (self.linear_num_value_heads * self.linear_value_head_dim) as u64;
        let qkv_w = 2 * qk_w + v_w;
        let gdn_in_rows = qkv_w + v_w + 2 * self.linear_num_value_heads as u64;
        let kd = self.linear_key_head_dim as u64;
        let vd = self.linear_value_head_dim as u64;
        let vh = self.linear_num_value_heads as u64;
        let gdn_conv_k = self.linear_conv_kernel_dim as u64;
        let gdn_flops_per_layer = 2 * t * gdn_in_rows * h
            + 2 * t * qkv_w * gdn_conv_k
            + t * vh * (7 * kd * vd + 2 * vd)
            + 2 * t * v_w * h;
        let gdn_weight_bytes = (gdn_in_rows * h + qkv_w * gdn_conv_k + h * v_w) * bf16;
        let gdn_state_bytes_per_seq =
            vh * kd * vd * self.ssm_bytes_per_element as u64 + qkv_w * gdn_conv_k.saturating_sub(1) * bf16;
        let gdn_hbm_per_layer =
            gdn_weight_bytes + 2 * s * gdn_state_bytes_per_seq + 2 * t * h * bf16;
        let gdn = Qwen4ComponentCost {
            flops: self.num_gdn_layers as u64 * gdn_flops_per_layer,
            hbm_bytes: self.num_gdn_layers as u64 * gdn_hbm_per_layer,
        };

        // 2. QSA + Indexer layers (10x)
        let q_rows = (2 * self.num_attention_heads * self.qsa_head_dim) as u64;
        let kv_rows = (2 * self.num_key_value_heads * self.qsa_head_dim) as u64;
        let idx_rows = ((self.indexer_n_heads + self.indexer_kv_heads) * self.indexer_head_dim) as u64;
        let qsa_in_rows = q_rows + kv_rows + idx_rows;
        let qsa_o_cols = (self.num_attention_heads * self.qsa_head_dim) as u64;
        let budget = self.indexer_budget as u64;
        let ratio = self.indexer_compress_ratio.max(1) as u64;
        let ctx = context_len as u64;

        let (att_pairs, idx_group_pairs, kv_read_tokens, idx_k_read_groups) = if is_prompt {
            let per_seq_ctx = (t / s).max(ctx);
            let pairs_per_seq = capped_prefix(per_seq_ctx as i64, 1, budget as i64) as u64;
            let idx_per_seq = if per_seq_ctx > budget {
                (floor_prefix(per_seq_ctx as i64, ratio as i64)
                    - floor_prefix(budget as i64, ratio as i64)) as u64
            } else {
                0
            };
            (
                s * pairs_per_seq,
                s * idx_per_seq,
                s * per_seq_ctx.min(budget),
                if per_seq_ctx > budget {
                    s * (per_seq_ctx / ratio)
                } else {
                    0
                },
            )
        } else {
            let eff_kv = ctx.min(budget);
            let idx_groups = if ctx > budget { ctx / ratio } else { 0 };
            (t * eff_kv, t * idx_groups, t * eff_kv, t * idx_groups)
        };

        let qsa_core_flops =
            4 * self.num_attention_heads as u64 * self.qsa_head_dim as u64 * att_pairs;
        let qsa_idx_flops =
            2 * self.indexer_n_heads as u64 * self.indexer_head_dim as u64 * idx_group_pairs;
        let qsa_flops_per_layer =
            2 * t * qsa_in_rows * h + qsa_core_flops + qsa_idx_flops + 2 * t * qsa_o_cols * h;

        let qsa_weight_bytes = (qsa_in_rows * h + h * qsa_o_cols) * bf16;
        let main_kv_bytes_per_tok =
            2 * self.num_key_value_heads as u64 * self.qsa_head_dim as u64 * kv_b;
        let idx_k_bytes_per_group =
            self.indexer_kv_heads as u64 * self.indexer_head_dim as u64 * kv_b;
        let qsa_kv_write_bytes =
            t * (main_kv_bytes_per_tok + idx_k_bytes_per_group / ratio);
        let qsa_kv_read_bytes =
            kv_read_tokens * main_kv_bytes_per_tok + idx_k_read_groups * idx_k_bytes_per_group;
        let qsa_hbm_per_layer =
            qsa_weight_bytes + qsa_kv_write_bytes + qsa_kv_read_bytes + 2 * t * h * bf16;
        let qsa = Qwen4ComponentCost {
            flops: self.num_qsa_layers as u64 * qsa_flops_per_layer,
            hbm_bytes: self.num_qsa_layers as u64 * qsa_hbm_per_layer,
        };

        // 3. MoE layers (40x: 8 active FP8 routed experts + 1 BF16 shared expert)
        let n_routed = self.num_routed_experts as u64;
        let top_k = self.moe_top_k as u64;
        let inter = self.moe_intermediate_size as u64;
        let n_shared = self.n_shared_experts as u64;
        let shared_inter = self.shared_expert_intermediate_size as u64;

        let moe_router_flops = 2 * t * h * n_routed + 2 * t * h;
        let moe_routed_flops = 2 * t * top_k * 3 * h * inter;
        let moe_shared_flops = 2 * t * n_shared * 3 * h * shared_inter;
        let moe_flops_per_layer = moe_router_flops + moe_routed_flops + moe_shared_flops;

        let blk = self.fp8_block_size.max(1) as u64;
        let blocks_h = h.div_ceil(blk);
        let blocks_inter = inter.div_ceil(blk);
        // [gate_proj + up_proj] + [down_proj]: 3 * inter * h FP8 bytes + 3 * blocks_inter * blocks_h F32 scales
        let fp8_bytes_per_expert = 3 * inter * h * fp8 + 3 * blocks_inter * blocks_h * 4;
        let active_routed_loads = (t * top_k).min(n_routed);
        let shared_expert_bytes = n_shared * 3 * h * shared_inter * bf16;
        let router_weight_bytes = (n_routed * h + h) * bf16;
        let moe_hbm_per_layer = router_weight_bytes
            + active_routed_loads * fp8_bytes_per_expert
            + shared_expert_bytes
            + 2 * t * h * bf16;
        let moe = Qwen4ComponentCost {
            flops: self.num_moe_layers as u64 * moe_flops_per_layer,
            hbm_bytes: self.num_moe_layers as u64 * moe_hbm_per_layer,
        };

        // 4. Hyper-Connection projections (80x: 2 per layer)
        let hc_c = self.hc_count as u64;
        let hc_w = hc_c * h;
        let hc_r = self.hc_lowrank as u64;
        let hc_flops_per_proj = 2 * t * (2 * hc_w * hc_r + hc_c * hc_w);
        let hc_weight_bytes = (2 * hc_w * hc_r + hc_c * hc_w + hc_w) * bf16;
        let hc_act_bytes = t * (2 * hc_w + 2 * h) * bf16;
        let hc = Qwen4ComponentCost {
            flops: self.num_hc_projections as u64 * hc_flops_per_proj,
            hbm_bytes: self.num_hc_projections as u64 * (hc_weight_bytes + hc_act_bytes),
        };

        // 5. PLE layer (1x)
        let ple_dim = self.ple_embed_dim as u64;
        let ple_k = self.ple_conv_kernel_size as u64;
        let ple_flops_per_layer =
            2 * t * (hc_w * ple_dim + h * ple_dim + hc_w + hc_w * ple_k);
        let ple_gather_bytes = t * ple_dim * fp8;
        let ple_weight_bytes = (hc_w * ple_dim + h * ple_dim + hc_w * ple_k + 3 * hc_w) * bf16;
        let ple_conv_state_rw = 2 * s * hc_w * 3 * ple_k.saturating_sub(1) * bf16;
        let ple_act_bytes = 2 * t * hc_w * bf16;
        let ple = Qwen4ComponentCost {
            flops: self.num_ple_layers as u64 * ple_flops_per_layer,
            hbm_bytes: self.num_ple_layers as u64
                * (ple_gather_bytes + ple_weight_bytes + ple_conv_state_rw + ple_act_bytes),
        };

        Qwen4StepCost {
            gdn,
            qsa,
            moe,
            hc,
            ple,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_metadata() -> FlopsMetadata {
        FlopsMetadata {
            n_layer: 2,
            n_prefill_layer: 1,
            n_embed: 16,
            vocab_size: 32,
            n_head: 2,
            q_lora_rank: 8,
            q_head_dim: 4,
            o_head_dim: 8,
            n_wv_group: 1,
            fp8_mlp: false,
            moe_intermediate_size: 12,
            moe_top_k: 2,
            n_shared_experts: 1,
            n_routed_experts: 4,
            hc_enabled: true,
            hc_mult: 2,
            hc_shifted: false,
            engram_cfg: EngramCfg {
                n_embed_per_ngram: vec![4],
                engram_layer_ids: vec![0],
            },
            engram_fp8_proj: false,
            fp8_attn: false,
            indexer_use_fp4: false,
            window_size: 4,
            kv_compress_ratio_list: vec![1, 1],
            topk_tokens: vec![0, 4],
            index_attn_num_heads: vec![2, 2],
            index_attn_head_dim: vec![4, 4],
            has_packed_kv_list: vec![false, true],
            use_swa_list: vec![true, false],
            indexer_use_kproj_list: vec![false, true],
            shared_layer_metadata: SharedLayerMetadata {
                index_candidate_blocks: vec![0, 0],
                index_candidate_block_size: vec![0, 0],
                is_kv_source_list: vec![false, true],
                is_index_source_list: vec![false, true],
                is_index_k_source_list: vec![false, true],
            },
        }
    }

    #[test]
    fn actual_flops_ignores_precision_weights() {
        let bf16 = base_metadata();
        let mut quantized = bf16.clone();
        quantized.fp8_mlp = true;
        quantized.engram_fp8_proj = true;
        quantized.fp8_attn = true;
        quantized.indexer_use_fp4 = true;

        let est_bf16 = FlopsEstimator::new(&bf16, "off", 0);
        let est_quant = FlopsEstimator::new(&quantized, "off", 0);
        assert_eq!(
            est_bf16.calc_flops(4, 8, true, 8, 0),
            est_quant.calc_flops(4, 8, true, 8, 0)
        );
        assert_eq!(
            est_bf16.calc_flops(2, 10, false, -1, 0),
            est_quant.calc_flops(2, 10, false, -1, 0)
        );
    }

    #[test]
    fn actual_flops_uses_2_per_mac_for_all_components() {
        let mut m = FlopsMetadata {
            n_layer: 1,
            n_prefill_layer: 1,
            n_embed: 8,
            vocab_size: 10,
            n_head: 2,
            q_lora_rank: 4,
            q_head_dim: 4,
            o_head_dim: 4,
            n_wv_group: 1,
            moe_intermediate_size: 6,
            moe_top_k: 1,
            n_shared_experts: 0,
            n_routed_experts: 2,
            hc_enabled: false,
            ..Default::default()
        };
        m.fp8_mlp = true;
        let est = FlopsEstimator::new(&m, "off", 0);
        // Logits: 1 * (2 * 8 * 10) = 160
        // MLP: 1 * (2 * 3 * 8 * 6 * 1) = 288
        // Router: 1 * (2 * 8 * 2) = 32
        // Attn per row: 2*(8*4) + 2*(4*(2*4)) + 2*(2*4*4) + 2*(1*4*8) = 64 + 64 + 64 + 64 = 256
        let (attn, total) = est.calc_flops(1, 1, true, 1, 0);
        assert_eq!(attn, 256);
        assert_eq!(total, 256 + 288 + 32 + 160);
    }

    #[test]
    fn qwen4_flops_metadata_defaults_match_architecture_counts_and_fp8_geometry() {
        let meta = Qwen4FlopsMetadata::default();
        assert_eq!(meta.num_gdn_layers, 30);
        assert_eq!(meta.num_qsa_layers, 10);
        assert_eq!(meta.num_moe_layers, 40);
        assert_eq!(meta.num_hc_projections, 80);
        assert_eq!(meta.num_ple_layers, 1);

        let cost = meta.estimate_decode_step(1, 1024);
        assert!(cost.gdn.flops > 0 && cost.gdn.hbm_bytes > 0);
        assert!(cost.qsa.flops > 0 && cost.qsa.hbm_bytes > 0);
        assert!(cost.moe.flops > 0 && cost.moe.hbm_bytes > 0);
        assert!(cost.hc.flops > 0 && cost.hc.hbm_bytes > 0);
        assert!(cost.ple.flops > 0 && cost.ple.hbm_bytes > 0);
        assert_eq!(
            cost.total_flops(),
            cost.gdn.flops + cost.qsa.flops + cost.moe.flops + cost.hc.flops + cost.ple.flops
        );
        assert_eq!(
            cost.total_hbm_bytes(),
            cost.gdn.hbm_bytes
                + cost.qsa.hbm_bytes
                + cost.moe.hbm_bytes
                + cost.hc.hbm_bytes
                + cost.ple.hbm_bytes
        );

        // Verify single-token active MoE expert HBM footprint:
        // 40 layers * (8 FP8 experts * 3,146,496 B + 1 BF16 shared expert * 6,291,456 B + router/gate + act I/O).
        let expected_expert_bytes = 8u64 * 3_146_496 + 6_291_456 + (256 * 2048 + 2048) * 2 + 2048 * 4;
        assert_eq!(cost.moe.hbm_bytes, 40 * expected_expert_bytes);
    }

    #[test]
    fn qwen4_gdn_decode_is_constant_and_qsa_caps_at_2048() {
        let meta = Qwen4FlopsMetadata::default();
        let c512 = meta.estimate_decode_step(1, 512);
        let c2048 = meta.estimate_decode_step(1, 2048);
        let c8192 = meta.estimate_decode_step(1, 8192);
        let c32768 = meta.estimate_decode_step(1, 32768);

        // GDN, MoE, HC, and PLE decode FLOPs & HBM traffic are independent of context_len.
        assert_eq!(c512.gdn, c2048.gdn);
        assert_eq!(c2048.gdn, c8192.gdn);
        assert_eq!(c8192.gdn, c32768.gdn);
        assert_eq!(c512.moe, c32768.moe);
        assert_eq!(c512.hc, c32768.hc);
        assert_eq!(c512.ple, c32768.ple);

        // Below 2048: dense causal QSA bypasses indexer scoring; FLOPs & HBM scale linearly.
        assert!(c2048.qsa.flops > c512.qsa.flops);
        assert!(c2048.qsa.hbm_bytes > c512.qsa.hbm_bytes);

        // Above 2048: main GQA attention is capped at 2048 tokens; only the lightweight
        // compressed indexer (4 heads * 128 dim over L/4 groups) grows with L.
        let growth_512_to_2048 = c2048.qsa.hbm_bytes - c512.qsa.hbm_bytes;
        let growth_2048_to_8192 = c8192.qsa.hbm_bytes - c2048.qsa.hbm_bytes;
        // 1536 tokens of full 2*2*256*2=2048 B/tok KV per layer > 2048 groups*128*2/4=64 B/tok over 6144 tokens.
        assert!(growth_512_to_2048 > growth_2048_to_8192);

        // Exact QSA FLOPs check at L=8192 vs L=2048: difference is purely 10 layers of indexer scoring.
        let expected_idx_flops = 10u64 * (2 * 4 * 128 * (8192 / 4));
        assert_eq!(c8192.qsa.flops - c2048.qsa.flops, expected_idx_flops);
    }

    #[test]
    fn qwen4_flops_metadata_from_text_config_scales_custom_shapes() {
        let cfg = crate::model_executor::models::qwen4::config::Qwen4TextConfig::default();
        let from_cfg = Qwen4FlopsMetadata::from_qwen4_config(&cfg);
        assert_eq!(from_cfg, Qwen4FlopsMetadata::default());

        let prefill = from_cfg.estimate_prefill_step(4096);
        assert!(prefill.total_flops() > from_cfg.estimate_decode_step(1, 4096).total_flops());
        // MoE active experts cap at num_routed_experts (256) in HBM reads during large prefill.
        let prefill_8k = from_cfg.estimate_prefill_step(8192);
        assert_eq!(prefill.moe.hbm_bytes - 4096 * 2048 * 4 * 40, prefill_8k.moe.hbm_bytes - 8192 * 2048 * 4 * 40);
    }
}
