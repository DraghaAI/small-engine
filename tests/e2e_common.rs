#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use dragha_engine::attrdict::AttrDict;
use dragha_engine::engine::arg_utils::{EngineArgs, ModelConfig as ArgModelConfig};
use dragha_engine::engine::engine_type::EngineType;
use dragha_engine::engine::scheduler::SequencePtr;
use dragha_engine::engine::sequence::{
    KvCacheState, MtpState, Sequence, SequenceData, SequenceInput, SequenceRequest,
    SequenceScheduleState, SequenceStatus, StructuredOutputState,
};
use dragha_engine::sampling_params::SamplingParams;
use dragha_engine::shared_memory::SharedMemory;
use dragha_engine::structure_output::compiler::{
    GrammarCompiler, GrammarCompilerError, XGrammarCompiler,
};
use dragha_engine::structure_output::so_matcher_builder::{
    GrammarMatcherFactory, SOMatcherBuilder, Sequence as SoSequence,
};
use dragha_engine::structure_output::{CompiledGrammar, GrammarMatcher, XGrammarMatcher};
use serde_json::{json, Value};

static ENV_MUTEX: OnceLock<Mutex<()>> = OnceLock::new();
static UNIQUE_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn lock_env() -> MutexGuard<'static, ()> {
    ENV_MUTEX
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

pub fn unique_id(prefix: &str) -> String {
    let seq = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{}_{}", std::process::id(), seq)
}

const IMPLICIT_ENV_KEYS: &[&str] = &[
    "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
    "DRAGHAENGINE_USE_MULTIMODAL_POOL",
];

/// RAII guard that serializes env-mutating tests and restores every modified key on Drop.
pub struct EnvGuard {
    _lock: MutexGuard<'static, ()>,
    saved: Vec<(String, Option<String>)>,
}

impl EnvGuard {
    pub fn new(vars: &[(&str, Option<&str>)]) -> Self {
        let lock = lock_env();
        let mut saved = Vec::with_capacity(IMPLICIT_ENV_KEYS.len() + vars.len());
        for &k in IMPLICIT_ENV_KEYS {
            saved.push((k.to_string(), std::env::var(k).ok()));
        }
        for &(k, v) in vars {
            if !saved.iter().any(|(sk, _)| sk == k) {
                saved.push((k.to_string(), std::env::var(k).ok()));
            }
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
        dragha_engine::Envs::refresh_cache();
        Self { _lock: lock, saved }
    }

    pub fn set(&mut self, key: &str, val: Option<&str>) {
        if !self.saved.iter().any(|(k, _)| k == key) {
            self.saved.push((key.to_string(), std::env::var(key).ok()));
        }
        match val {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
        dragha_engine::Envs::refresh_cache();
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, prev) in self.saved.iter().rev() {
            match prev {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
        dragha_engine::Envs::refresh_cache();
    }
}

/// RAII temporary directory removed recursively on Drop.
/// Always declare `MmapView` variables AFTER `TempDirGuard` so views drop first on Windows.
pub struct TempDirGuard {
    pub path: PathBuf,
}

impl TempDirGuard {
    pub fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(unique_id(prefix));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// RAII guard that unlinks registered SharedMemory segments on Drop.
pub struct ShmGuard {
    names: Vec<String>,
}

impl ShmGuard {
    pub fn new() -> Self {
        Self { names: Vec::new() }
    }

    pub fn register(&mut self, name: impl Into<String>) -> String {
        let n = name.into();
        self.names.push(n.clone());
        n
    }
}

impl Drop for ShmGuard {
    fn drop(&mut self) {
        for n in &self.names {
            if let Ok(shm) = SharedMemory::attach(n) {
                shm.unlink();
            }
        }
    }
}

/// Minimal valid V4 model `AttrDict` matching the V41 layout contract (`kv_lora_rank + qk_rope_head_dim == 512`)
/// and `CacheEngine` compressed KV requirement (`kv_compress_ratio: 1`, `use_ape: false`).
pub fn make_v4_cfg(vocab_size: usize, n_layer: usize) -> AttrDict {
    let mut attn_module_list: Vec<Value> = (0..n_layer)
        .map(|_| json!({"cfg": {"kv_compress_ratio": 1, "sink_mode": "", "index_topk": 0}}))
        .collect();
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
        "kv_lora_rank": 504,
        "qk_rope_head_dim": 8,
        "window_size": [-1, -1],
        "use_ape": false,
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

pub fn make_v4_qwen4_cfg(vocab_size: usize, n_layer: usize) -> AttrDict {
    let mut cfg = make_v4_cfg(vocab_size, n_layer);
    cfg.set("architectures", json!(["Qwen4MoeForCausalLM"]));
    cfg.set("model_type", json!("qwen4_moe"));
    cfg
}

pub fn make_engine_args(model_name: &str, max_model_len: i64, max_num_seqs: i64) -> EngineArgs {
    let mut args = EngineArgs::new(model_name);
    args.load_format = "dummy".to_string();
    args.max_model_len = Some(max_model_len);
    args.max_num_batched_tokens = Some(max_model_len.max(128));
    args.max_num_seqs = max_num_seqs;
    args.disable_log_stats = false;
    args
}

pub fn make_arg_model_config(
    model_name: &str,
    max_model_len: i64,
    max_num_seqs: i64,
) -> ArgModelConfig {
    ArgModelConfig::new(
        model_name,
        model_name,
        false,
        "dummy",
        42,
        max_num_seqs,
        None,
        None,
        Some(max_model_len),
        Some(max_model_len.max(128)),
        128 << 20,
        "dragha_engine-e2e",
        EngineType::Normal,
    )
    .expect("valid ArgModelConfig")
}

pub fn make_seq(
    seq_id: i64,
    req_id: &str,
    prompt_tokens: Vec<i32>,
    params: SamplingParams,
    block_size: usize,
) -> SequencePtr {
    let compressed = prompt_tokens.clone();
    let seq = Sequence::new(
        SequenceRequest {
            seq_id,
            request_id: req_id.to_string(),
            user_id: "e2e_user".to_string(),
            arrival_time: 0.0,
        },
        SequenceInput {
            tokens: SequenceData::new(prompt_tokens),
            compressed_tokens: SequenceData::new(compressed),
            multi_modal_data: None,
        },
        params,
        KvCacheState {
            block_size,
            state_id: -1,
            ..Default::default()
        },
        MtpState::default(),
        StructuredOutputState::default(),
        SequenceScheduleState {
            schedulable: true,
            status: SequenceStatus::Waiting,
            ..Default::default()
        },
    );
    std::rc::Rc::new(std::cell::RefCell::new(seq))
}

/// Write a `.safetensors` file from `(name, dtype, shape, raw_le_bytes)` entries.
pub fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header.insert(
            name.to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let header_len = (header_bytes.len() as u64).to_le_bytes();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&header_len);
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, &file_bytes).expect("write safetensors");
}

pub fn f32s_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn le_bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub fn bf16_le_bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| {
            let bits = (u16::from_le_bytes(c) as u32) << 16;
            f32::from_bits(bits)
        })
        .collect()
}

pub fn f32_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        let bf16 = ((bits >> 16) & 0xFFFF) as u16;
        out.extend_from_slice(&bf16.to_le_bytes());
    }
    out
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Write Qwen4 Tiktoken `tiktoken.model` and `tokenizer_config.json` (plus minimal `config.json` if absent).
/// Automatically fills in all 256 single-byte tokens required by `parse_tokenizer_files` while preserving
/// every `(token, id)` pair from `vocab` and `bos_token` / `eos_token` / `pad_token` in `added_tokens_decoder`.
pub fn write_native_tokenizer_dir(
    dir: &Path,
    vocab: &[(&str, i64)],
    _merges: &[Value],
    bos_token: &str,
    eos_token: &str,
    pad_token: &str,
) {
    use std::collections::{BTreeMap, HashSet};

    let mut used_ids: HashSet<i64> = HashSet::new();
    let mut seen_bytes: HashSet<Vec<u8>> = HashSet::new();
    let mut rank_entries: BTreeMap<i64, Vec<u8>> = BTreeMap::new();

    let find_id = |name: &str| -> Option<i64> {
        vocab.iter().find(|&&(t, _)| t == name).map(|&(_, id)| id)
    };
    let mut next_free = 0i64;
    for &(_, id) in vocab {
        used_ids.insert(id);
        next_free = next_free.max(id + 1);
    }
    fn alloc_id(used_ids: &mut HashSet<i64>) -> i64 {
        let mut candidate = 0i64;
        while used_ids.contains(&candidate) {
            candidate += 1;
        }
        used_ids.insert(candidate);
        candidate
    }

    let bos_id = find_id(bos_token).unwrap_or_else(|| alloc_id(&mut used_ids));
    used_ids.insert(bos_id);
    let eos_id = find_id(eos_token).unwrap_or_else(|| alloc_id(&mut used_ids));
    used_ids.insert(eos_id);
    let pad_id = find_id(pad_token).unwrap_or_else(|| alloc_id(&mut used_ids));
    used_ids.insert(pad_id);

    for &(tok, id) in vocab {
        if tok == bos_token || tok == eos_token || tok == pad_token {
            continue;
        }
        let raw = tok.as_bytes().to_vec();
        if !raw.is_empty() && seen_bytes.insert(raw.clone()) {
            rank_entries.insert(id, raw);
        }
    }

    let mut byte_rank = 0i64;
    for b in 0u8..=255 {
        let raw = vec![b];
        if seen_bytes.contains(&raw) {
            continue;
        }
        while used_ids.contains(&byte_rank) {
            byte_rank += 1;
        }
        used_ids.insert(byte_rank);
        seen_bytes.insert(raw.clone());
        rank_entries.insert(byte_rank, raw);
        byte_rank += 1;
    }

    let mut tiktoken_lines = String::new();
    for (rank, raw) in &rank_entries {
        tiktoken_lines.push_str(&format!("{} {}\n", base64_encode(raw), rank));
    }

    let mut added_tokens_decoder = serde_json::Map::new();
    for (id, content) in [(bos_id, bos_token), (eos_id, eos_token), (pad_id, pad_token)] {
        added_tokens_decoder.insert(
            id.to_string(),
            json!({
                "content": content,
                "special": true,
            }),
        );
    }

    let tok_cfg = json!({
        "bos_token": bos_token,
        "eos_token": eos_token,
        "pad_token": pad_token,
        "add_bos_token": true,
        "add_eos_token": false,
        "added_tokens_decoder": Value::Object(added_tokens_decoder),
    });
    let cfg = json!({
        "tokenizer_compatibility": "qwen4"
    });
    std::fs::write(dir.join("tiktoken.model"), tiktoken_lines).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec_pretty(&tok_cfg).unwrap(),
    )
    .unwrap();
    if !dir.join("config.json").exists() {
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg).unwrap(),
        )
        .unwrap();
    }
}

/// Write a valid `qwen4_moe` `config.json` into `dir`.
pub fn write_hf_qwen4_dir(dir: &Path, vocab_size: usize, hidden_size: usize, n_layer: usize) {
    let n_layer = n_layer.max(1);
    let layer_types: Vec<&str> = (0..n_layer)
        .map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" })
        .collect();
    let ple_layer_id = if n_layer >= 2 { 2 } else { 1 };
    let part1 = json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128]
        },
        "hidden_size": hidden_size,
        "num_hidden_layers": n_layer,
        "vocab_size": vocab_size,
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
        "tie_word_embeddings": false,
        "hidden_act": "silu",
        "attention_bias": false,
        "attention_dropout": 0.0
    });
    let part2 = json!({
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 8192,
        "layer_types": layer_types,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "linear_a_log": [0.0],
        "linear_dt_bias": [0.0],
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 8,
        "indexer_budget": 16,
        "indexer_compress_ratio": 4,
        "hc_count": 4,
        "hc_lowrank": 8,
        "ple_layer_ids": [ple_layer_id],
        "ple_embed_dim": 32,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "split_ngram_parts": 4,
        "heads_per_ngram": 2,
        "num_experts": 16,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": hidden_size,
        "shared_expert_intermediate_size": hidden_size,
        "norm_topk_prob": true
    });
    let mut cfg_map = part1.as_object().unwrap().clone();
    cfg_map.extend(part2.as_object().unwrap().clone());
    let cfg = Value::Object(cfg_map);
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();
}

/// Opaque-box test implementation of `CompiledGrammar`, `GrammarCompiler`, `GrammarMatcher`,
/// and `GrammarMatcherFactory` supporting an explicit allowed-token subset and step limit.
#[derive(Debug)]
pub struct SubsetCompiledGrammar {
    pub label: String,
    pub allowed_tokens: Vec<i32>,
    pub max_steps: usize,
}

impl CompiledGrammar for SubsetCompiledGrammar {
    fn name(&self) -> &str {
        &self.label
    }
}

pub struct SubsetCompiler {
    pub allowed_tokens: Vec<i32>,
    pub max_steps: usize,
    pub cleared: std::sync::atomic::AtomicUsize,
    pub closed: std::sync::atomic::AtomicBool,
    pub last_strict: Mutex<Option<bool>>,
    pub force_error: Option<String>,
}

impl SubsetCompiler {
    pub fn new(allowed_tokens: Vec<i32>, max_steps: usize) -> Self {
        Self {
            allowed_tokens,
            max_steps,
            cleared: std::sync::atomic::AtomicUsize::new(0),
            closed: std::sync::atomic::AtomicBool::new(false),
            last_strict: Mutex::new(None),
            force_error: None,
        }
    }
}

impl GrammarCompiler for SubsetCompiler {
    fn compile_json_schema(
        &self,
        schema: &str,
        strict_mode: bool,
    ) -> Result<Arc<dyn CompiledGrammar>, GrammarCompilerError> {
        *self.last_strict.lock().unwrap() = Some(strict_mode);
        if let Some(ref err) = self.force_error {
            return Err(GrammarCompilerError::Value(err.clone()));
        }
        Ok(Arc::new(SubsetCompiledGrammar {
            label: format!("json:{schema}"),
            allowed_tokens: self.allowed_tokens.clone(),
            max_steps: self.max_steps,
        }))
    }

    fn compile_regex(&self, regex: &str) -> Result<Arc<dyn CompiledGrammar>, GrammarCompilerError> {
        if let Some(ref err) = self.force_error {
            return Err(GrammarCompilerError::Runtime(err.clone()));
        }
        Ok(Arc::new(SubsetCompiledGrammar {
            label: format!("regex:{regex}"),
            allowed_tokens: self.allowed_tokens.clone(),
            max_steps: self.max_steps,
        }))
    }

    fn compile_grammar(
        &self,
        grammar: &str,
    ) -> Result<Arc<dyn CompiledGrammar>, GrammarCompilerError> {
        if let Some(ref err) = self.force_error {
            return Err(GrammarCompilerError::Other(err.clone()));
        }
        Ok(Arc::new(SubsetCompiledGrammar {
            label: format!("ebnf:{grammar}"),
            allowed_tokens: self.allowed_tokens.clone(),
            max_steps: self.max_steps,
        }))
    }

    fn clear_cache(&self) {
        self.cleared.fetch_add(1, Ordering::Relaxed);
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Relaxed);
    }
}

pub struct SubsetMatcher {
    pub allowed_tokens: Vec<i32>,
    pub history: Vec<i32>,
    pub max_steps: usize,
}

impl GrammarMatcher for SubsetMatcher {
    fn accept_token(&mut self, token: i32, _debug_print: bool) -> bool {
        if self.history.len() >= self.max_steps {
            return false;
        }
        if self.allowed_tokens.contains(&token) {
            self.history.push(token);
            true
        } else {
            false
        }
    }

    fn fill_next_token_bitmask(
        &mut self,
        vocab_mask: &mut [i32],
        _idx: usize,
        _debug_print: bool,
    ) -> bool {
        vocab_mask.fill(0);
        let mut any = false;
        for &tok in &self.allowed_tokens {
            if tok >= 0 {
                let w = (tok as usize) / 32;
                let b = (tok as usize) % 32;
                if w < vocab_mask.len() {
                    vocab_mask[w] |= 1i32 << b;
                    any = true;
                }
            }
        }
        any
    }

    fn rollback(&mut self, steps: usize) {
        let keep = self.history.len().saturating_sub(steps);
        self.history.truncate(keep);
    }
}

pub struct SubsetMatcherFactory {
    pub allowed_tokens: Vec<i32>,
    pub max_steps: usize,
}

impl GrammarMatcherFactory for SubsetMatcherFactory {
    fn create_matcher(
        &self,
        _compiled: Arc<dyn CompiledGrammar>,
        _max_rollback_tokens: usize,
    ) -> Box<dyn GrammarMatcher> {
        Box::new(SubsetMatcher {
            allowed_tokens: self.allowed_tokens.clone(),
            history: Vec::new(),
            max_steps: self.max_steps,
        })
    }
}

pub fn make_subset_so_builder(
    vocab_size: usize,
    eos_id: i32,
    allowed_tokens: Vec<i32>,
    max_steps: usize,
) -> SOMatcherBuilderWrapper {
    let compiler = Arc::new(SubsetCompiler::new(allowed_tokens.clone(), max_steps));
    let xg_compiler = XGrammarCompiler::new(compiler.clone());
    let factory = Arc::new(SubsetMatcherFactory {
        allowed_tokens,
        max_steps,
    });
    let builder = SOMatcherBuilder::new(xg_compiler, vocab_size, eos_id, factory);
    SOMatcherBuilderWrapper { builder, compiler }
}

pub struct SOMatcherBuilderWrapper {
    pub builder: SOMatcherBuilder,
    pub compiler: Arc<SubsetCompiler>,
}

pub struct TestSoSeq {
    pub matcher: Option<XGrammarMatcher>,
}

impl SoSequence for TestSoSeq {
    fn set_so_matcher(&mut self, matcher: XGrammarMatcher) {
        self.matcher = Some(matcher);
    }
}
