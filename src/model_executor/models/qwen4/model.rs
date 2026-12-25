//! Complete CPU Qwen4 causal-LM reference and checkpoint execution entry.
//!
//! The pseudo-random `CpuReferenceModel` in `model_loader` is scheduler-only;
//! it is never used by this real checkpoint path. This module owns the exact
//! Qwen4 topology so a synthetic golden checkpoint exercises every weight.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde_json::{Value, Map};

use crate::hugging_face::loading::read_weight_map;
use crate::hugging_face::weights::TensorReader;

use super::config::Qwen4TextConfig;
use super::layers::{
    matrix, GdnWeights, HyperConnections, MoeWeights, PleWeights, QsaWeights,
};
use super::state::Qwen4SequenceState;
use super::tensor::Tensor;

#[derive(Clone, Debug)]
pub enum AttentionWeights {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub attention: AttentionWeights,
    pub attn_hyper: HyperConnections,
    pub mlp_hyper: HyperConnections,
    pub moe: MoeWeights,
    pub ple: Option<PleWeights>,
}

#[derive(Clone, Debug)]
pub struct Qwen4Weights {
    pub embedding: Tensor,
    pub layers: Vec<LayerWeights>,
    pub mixer: HyperConnections,
    pub lm_head: Tensor,
}

#[derive(Clone, Debug)]
pub struct Qwen4ForCausalLM {
    pub config: Qwen4TextConfig,
    pub weights: Qwen4Weights,
    pub eos_token_id: i64,
    checkpoint_dir: PathBuf,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckpointCoverage {
    pub required_text_tensors: usize,
    pub loaded_text_tensors: usize,
    pub missing: Vec<String>,
    pub extra_text_tensors: Vec<String>,
    pub optional_tensors: usize,
    pub checkpoint_tensors: usize,
}

#[derive(Clone, Debug)]
pub struct ForwardStep {
    pub logits: Vec<f32>,
    pub pre_mixer_hidden: Vec<f32>,
    pub final_hidden: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Qwen4Session {
    pub state: Qwen4SequenceState,
}

impl Qwen4Session {
    pub fn debug_through_layer(
        &mut self,
        model: &Qwen4ForCausalLM,
        id: i64,
        layer_max: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let base = self.state.token_history.len();
        let mut hidden = model.embed(&[id])?;
        for layer in 0..layer_max {
            if layer == model.config.ple_layer_id_0indexed {
                hidden = self.state.ple(
                    id,
                    &hidden,
                    model.weights.layers[layer].ple.as_ref().unwrap(),
                    &model.config,
                    model.eos_token_id,
                )?;
            }
            let (input, inj) = model.weights.layers[layer]
                .attn_hyper
                .pre(&hidden, 1, &model.config)?;
            let output = match &model.weights.layers[layer].attention {
                AttentionWeights::Gdn(w) => {
                    self.state
                        .token(&input, w, &model.config, model.gdn_slot(layer))?
                }
                AttentionWeights::Qsa(w) => self.state.qsa(
                    &input,
                    model.qsa_slot(layer),
                    base,
                    w,
                    &model.config,
                )?,
            };
            model.weights.layers[layer]
                .attn_hyper
                .post(&mut hidden, &output, &inj, &model.config)?;
            let (input, inj) = model.weights.layers[layer]
                .mlp_hyper
                .pre(&hidden, 1, &model.config)?;
            let output = model.weights.layers[layer]
                .moe
                .forward_token(&input, &model.config)?;
            model.weights.layers[layer]
                .mlp_hyper
                .post(&mut hidden, &output, &inj, &model.config)?;
        }
        Ok((
            hidden.clone(),
            model.weights.mixer.pre(&hidden, 1, &model.config)?.0,
        ))
    }

    pub fn new(model: &Qwen4ForCausalLM) -> Self {
        Self { state: Qwen4SequenceState::new(&model.config, model.eos_token_id) }
    }

    /// Prefill `ids` and return only the `[ids.len(), hidden_size]` post-mixer
    /// hidden states without projecting intermediate tokens through `lm_head`.
    pub fn prefill_hidden(&mut self, model: &Qwen4ForCausalLM, ids: &[i64]) -> Result<Vec<f32>, String> {
        self.state.validate(&model.config)?;
        if ids.is_empty() {
            return Err("prefill requires at least one token".into());
        }
        for &id in ids {
            model.check_token_id(id)?;
        }
        let mut hidden = Vec::with_capacity(ids.len() * model.config.hidden_size);
        for &id in ids {
            let (_, final_hidden) = self.decode_hidden(model, id).map_err(|e| {
                format!("decode position {} token {id}: {e}", self.state.token_history.len())
            })?;
            hidden.extend_from_slice(&final_hidden);
        }
        Ok(hidden)
    }

    pub fn prefill(&mut self, model: &Qwen4ForCausalLM, ids: &[i64]) -> Result<Vec<f32>, String> {
        self.state.validate(&model.config)?;
        if ids.is_empty() {
            return Err("prefill requires at least one token".into());
        }
        for &id in ids { model.check_token_id(id)?; }
        let mut logits = Vec::with_capacity(ids.len() * model.config.vocab_size);
        for &id in ids {
            let computed = self.decode(model, id).map_err(|e| format!("decode position {} token {id}: {e}", self.state.token_history.len()))?;
            logits.extend(computed.logits);
        }
        Ok(logits)
    }

    /// Execute one token step through all layers and the final mixer, returning
    /// `(pre_mixer_hidden, final_hidden)` without computing `lm_head`.
    pub fn decode_hidden(&mut self, model: &Qwen4ForCausalLM, id: i64) -> Result<(Vec<f32>, Vec<f32>), String> {
        let position = self.state.token_history.len();
        self.state.validate(&model.config)?;
        model.check_token_id(id)?;
        let mut hidden = model.embed(&[id])?;
        for layer in 0..model.config.num_hidden_layers {
            if layer == model.config.ple_layer_id_0indexed {
                hidden = self.state.ple(id, &hidden, model.weights.layers[layer].ple.as_ref().ok_or("missing PLE weights")?, &model.config, model.eos_token_id)?;
                if std::env::var_os("QWEN4_TRACE").is_some() { eprintln!("PLE after {:?}", &hidden[..5]); }
            }
            let (input, inj) = model.weights.layers[layer].attn_hyper.pre(&hidden, 1, &model.config)
                .map_err(|e| format!("layer {layer} attention HC: {e}"))?;

            let output = match &model.weights.layers[layer].attention {
                AttentionWeights::Gdn(w) => self.state.token(&input, w, &model.config, model.gdn_slot(layer))?,
                AttentionWeights::Qsa(w) => self.state.qsa(&input, model.qsa_slot(layer), position, w, &model.config)?,
            };
            model.weights.layers[layer].attn_hyper.post(&mut hidden, &output, &inj, &model.config)?;
            let (input, inj) = model.weights.layers[layer].mlp_hyper.pre(&hidden, 1, &model.config).map_err(|e| format!("layer {layer} MLP HC: {e}"))?;
            let output = model.weights.layers[layer].moe.forward_token(&input, &model.config)?;
            model.weights.layers[layer].mlp_hyper.post(&mut hidden, &output, &inj, &model.config)?;
        }
        self.state.commit_history(id, model.eos_token_id);
        let pre_mixer_hidden = hidden;
        let final_hidden = model.weights.mixer.pre(&pre_mixer_hidden, 1, &model.config)?.0;
        Ok((pre_mixer_hidden, final_hidden))
    }

    pub fn decode(&mut self, model: &Qwen4ForCausalLM, id: i64) -> Result<ForwardStep, String> {
        let (pre_mixer_hidden, final_hidden) = self.decode_hidden(model, id)?;
        let logits = model.weights.lm_head.linear(&final_hidden, 1)?;
        Ok(ForwardStep { logits, pre_mixer_hidden, final_hidden })
    }

    pub fn greedy(&mut self, model: &Qwen4ForCausalLM, id: i64) -> Result<(i64, ForwardStep), String> {
        let step = self.decode(model, id)?;
        let (next, _) = step.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))
            .ok_or("cannot sample an empty vocabulary")?;
        Ok((next as i64, step))
    }

    /// Execute one token through a single layer `global_layer` using local layer
    /// weights `layer_w` and an optional EP `all_reduce` hook for MoE reduction.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_single_layer_sharded<F>(
        &mut self,
        model: &Qwen4ForCausalLM,
        global_layer: usize,
        layer_w: &LayerWeights,
        id: i64,
        position: usize,
        hidden: &mut Vec<f32>,
        local_experts: Option<&HashSet<usize>>,
        include_shared: bool,
        mut ep_reduce: F,
    ) -> Result<(), String>
    where
        F: FnMut(&mut [f32]) -> Result<(), String>,
    {
        if global_layer == model.config.ple_layer_id_0indexed {
            let ple = layer_w.ple.as_ref().ok_or("missing PLE weights on shard")?;
            *hidden = self.state.ple(id, hidden, ple, &model.config, model.eos_token_id)?;
        }
        let (input, inj) = layer_w
            .attn_hyper
            .pre(hidden, 1, &model.config)
            .map_err(|e| format!("layer {global_layer} attention HC: {e}"))?;
        let attn_out = match &layer_w.attention {
            AttentionWeights::Gdn(w) => {
                self.state
                    .token(&input, w, &model.config, model.gdn_slot(global_layer))?
            }
            AttentionWeights::Qsa(w) => {
                self.state
                    .qsa(&input, model.qsa_slot(global_layer), position, w, &model.config)?
            }
        };
        layer_w
            .attn_hyper
            .post(hidden, &attn_out, &inj, &model.config)?;
        let (mlp_in, mlp_inj) = layer_w
            .mlp_hyper
            .pre(hidden, 1, &model.config)
            .map_err(|e| format!("layer {global_layer} MLP HC: {e}"))?;
        let mut mlp_out =
            layer_w
                .moe
                .forward_token_partial(&mlp_in, &model.config, local_experts, include_shared)?;
        ep_reduce(&mut mlp_out)?;
        for o in &mut mlp_out {
            *o = super::tensor::bf16(*o);
        }
        layer_w
            .mlp_hyper
            .post(hidden, &mlp_out, &mlp_inj, &model.config)?;
        Ok(())
    }

    /// Commit `id` to the session's token history after all local layers ran.
    pub fn commit_token(&mut self, id: i64, eos_token_id: i64) {
        self.state.commit_history(id, eos_token_id);
    }
}

impl Qwen4ForCausalLM {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let text = load_text_config(dir)?;
        let config = crate::hugging_face::config::parse_qwen4_text_config(&text)?;
        if config.mamba_ssm_dtype != "float32" {
            return Err("CPU Qwen4 requires mamba_ssm_dtype=float32".into());
        }
        let map = read_weight_map(dir)?;
        let mut reader = TensorReader::new(dir, &map);
        let embedding = matrix(&mut reader, "", "embed_tokens.weight", [config.vocab_size, config.hidden_size])?;
        let lm_head = matrix(&mut reader, "lm_head", "weight", [config.vocab_size, config.hidden_size])?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer in 0..config.num_hidden_layers {
            let prefix = format!("layers.{layer}");
            let contrib = if config.is_full_attention_layer(layer) {
                AttentionWeights::Qsa(QsaWeights::load(&mut reader, &prefix, &config)?)
            } else {
                AttentionWeights::Gdn(GdnWeights::load(&mut reader, &prefix, &config)?)
            };
            let ple = if layer == config.ple_layer_id_0indexed {
                Some(PleWeights::load(&mut reader, layer, &config)?)
            } else { None };
            layers.push(LayerWeights {
                attention: contrib,
                attn_hyper: HyperConnections::load(&mut reader, &format!("{prefix}.attn_hyper_connection"), &config, true)?,
                mlp_hyper: HyperConnections::load(&mut reader, &format!("{prefix}.mlp_hyper_connection"), &config, true)?,
                moe: MoeWeights::load(&mut reader, &prefix, &config)?,
                ple,
            });
        }
        let weights = Qwen4Weights {
            embedding,
            layers,
            mixer: HyperConnections::load(&mut reader, "hyper_connection_mixer", &config, false)?,
            lm_head,
        };
        let eos = read_eos(dir, &text)?;
        let model = Self { config, weights, eos_token_id: eos, checkpoint_dir: dir.to_path_buf() };
        let coverage = model.coverage()?;
        if !coverage.missing.is_empty() {
            return Err(format!("checkpoint is missing {} required tensors: {:?}", coverage.missing.len(), coverage.missing));
        }
        if !coverage.extra_text_tensors.is_empty() {
            return Err(format!("unsupported text tensor inventory: {} unexpected tensors, first: {}", coverage.extra_text_tensors.len(), coverage.extra_text_tensors[0]));
        }
        Ok(model)
    }

    /// Load a PP×EP shard of a Qwen4 checkpoint: only layers `[layer_start..layer_end)`
    /// are materialized, only experts in `local_experts` (if `Some`) are loaded,
    /// and `embedding` / `lm_head` are only loaded when `load_embedding` / `load_lm_head`
    /// are true.
    pub fn load_sharded(
        dir: impl AsRef<Path>,
        layer_start: usize,
        layer_end: usize,
        local_experts: Option<&HashSet<usize>>,
        load_embedding: bool,
        load_lm_head: bool,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let text = load_text_config(dir)?;
        let config = crate::hugging_face::config::parse_qwen4_text_config(&text)?;
        if config.mamba_ssm_dtype != "float32" {
            return Err("CPU Qwen4 requires mamba_ssm_dtype=float32".into());
        }
        if layer_start > layer_end || layer_end > config.num_hidden_layers {
            return Err(format!(
                "invalid shard layer range [{layer_start}..{layer_end}) for {} layers",
                config.num_hidden_layers
            ));
        }
        let map = read_weight_map(dir)?;
        let mut reader = TensorReader::new(dir, &map);
        let embedding = if load_embedding {
            matrix(&mut reader, "", "embed_tokens.weight", [config.vocab_size, config.hidden_size])?
        } else {
            Tensor::zeros(0, 0)
        };
        let lm_head = if load_lm_head {
            matrix(&mut reader, "lm_head", "weight", [config.vocab_size, config.hidden_size])?
        } else {
            Tensor::zeros(0, 0)
        };
        let mut layers = Vec::with_capacity(layer_end - layer_start);
        for layer in layer_start..layer_end {
            let prefix = format!("layers.{layer}");
            let contrib = if config.is_full_attention_layer(layer) {
                AttentionWeights::Qsa(QsaWeights::load(&mut reader, &prefix, &config)?)
            } else {
                AttentionWeights::Gdn(GdnWeights::load(&mut reader, &prefix, &config)?)
            };
            let ple = if layer == config.ple_layer_id_0indexed {
                Some(PleWeights::load(&mut reader, layer, &config)?)
            } else {
                None
            };
            layers.push(LayerWeights {
                attention: contrib,
                attn_hyper: HyperConnections::load(&mut reader, &format!("{prefix}.attn_hyper_connection"), &config, true)?,
                mlp_hyper: HyperConnections::load(&mut reader, &format!("{prefix}.mlp_hyper_connection"), &config, true)?,
                moe: MoeWeights::load_sharded(&mut reader, &prefix, &config, local_experts)?,
                ple,
            });
        }
        let mixer = if load_lm_head {
            HyperConnections::load(&mut reader, "hyper_connection_mixer", &config, false)?
        } else {
            // Non-final PP stage never invokes mixer; load tiny placeholder only if needed.
            HyperConnections::load(&mut reader, "hyper_connection_mixer", &config, false)?
        };
        let weights = Qwen4Weights {
            embedding,
            layers,
            mixer,
            lm_head,
        };
        let eos = read_eos(dir, &text)?;
        Ok(Self {
            config,
            weights,
            eos_token_id: eos,
            checkpoint_dir: dir.to_path_buf(),
        })
    }

    pub fn embed_tokens(&self, ids: &[i64]) -> Result<Vec<f32>, String> {
        self.embed(ids)
    }

    pub fn mix_final_hidden(&self, pre_mixer_hidden: &[f32]) -> Result<Vec<f32>, String> {
        Ok(self.weights.mixer.pre(pre_mixer_hidden, 1, &self.config)?.0)
    }

    pub fn project_lm_head(&self, final_hidden: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        self.weights.lm_head.linear(final_hidden, rows)
    }

    fn check_token_id(&self, id: i64) -> Result<(), String> {
        if id < 0 || id as usize >= self.weights.embedding.rows {
            Err(format!("token id {id} is outside [0,{})", self.weights.embedding.rows))
        } else { Ok(()) }
    }

    fn embed(&self, ids: &[i64]) -> Result<Vec<f32>, String> {
        let mut hidden = Vec::with_capacity(ids.len() * self.config.hidden_size * self.config.hc_count);
        for &id in ids {
            self.check_token_id(id)?;
            for _ in 0..self.config.hc_count {
                hidden.extend_from_slice(self.weights.embedding.row(id as usize));
            }
        }
        Ok(hidden)
    }

    fn gdn_slot(&self, layer: usize) -> usize {
        (0..layer).filter(|&l| self.config.is_linear_attention_layer(l)).count()
    }
    fn qsa_slot(&self, layer: usize) -> usize {
        (0..layer).filter(|&l| self.config.is_full_attention_layer(l)).count()
    }

    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    pub fn checkpoint_dir(&self) -> &Path {
        &self.checkpoint_dir
    }

    /// Project `[num_tokens, hidden_size]` hidden states through `lm_head`.
    pub fn logits_from_hidden(
        &self,
        hidden_states: &[f32],
        num_tokens: usize,
    ) -> Result<Vec<f32>, String> {
        let h = self.config.hidden_size;
        let required = num_tokens
            .checked_mul(h)
            .ok_or_else(|| "logits_from_hidden: size overflow".to_string())?;
        if hidden_states.len() < required {
            return Err(format!(
                "logits_from_hidden: expected at least {required} floats, got {}",
                hidden_states.len()
            ));
        }
        if num_tokens == 0 {
            return Ok(Vec::new());
        }
        self.weights.lm_head.linear(&hidden_states[..required], num_tokens)
    }

    /// Gather `selected_rows` from `[total_q, hidden_size]` and project only
    /// those rows through `lm_head`.
    pub fn logits_selected_from_hidden(
        &self,
        hidden_states: &[f32],
        total_q: usize,
        selected_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if selected_rows.is_empty() {
            return Ok(Vec::new());
        }
        let h = self.config.hidden_size;
        let required = total_q
            .checked_mul(h)
            .ok_or_else(|| "logits_selected_from_hidden: size overflow".to_string())?;
        if hidden_states.len() < required {
            return Err(format!(
                "logits_selected_from_hidden: expected at least {required} floats, got {}",
                hidden_states.len()
            ));
        }
        if selected_rows.len() == total_q
            && selected_rows.iter().enumerate().all(|(i, &r)| r == i)
        {
            return self.logits_from_hidden(hidden_states, total_q);
        }
        let mut selected = Vec::with_capacity(selected_rows.len() * h);
        for &row in selected_rows {
            if row >= total_q {
                return Err(format!(
                    "logits_selected_from_hidden: selected row {row} out of bounds for total_q={total_q}"
                ));
            }
            selected.extend_from_slice(&hidden_states[row * h..(row + 1) * h]);
        }
        self.logits_from_hidden(&selected, selected_rows.len())
    }

    /// Compute greedy argmax token IDs for `selected_rows` without returning full logits.
    pub fn sample_greedy_from_hidden(
        &self,
        hidden_states: &[f32],
        total_q: usize,
        selected_rows: &[usize],
    ) -> Result<Vec<i32>, String> {
        if selected_rows.is_empty() {
            return Ok(Vec::new());
        }
        let v = self.config.vocab_size;
        if v == 0 {
            return Err("cannot sample an empty vocabulary".into());
        }
        let logits = self.logits_selected_from_hidden(hidden_states, total_q, selected_rows)?;
        let mut out = Vec::with_capacity(selected_rows.len());
        for row in logits.chunks_exact(v) {
            let (best, _) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .ok_or("cannot sample an empty vocabulary")?;
            out.push(best as i32);
        }
        Ok(out)
    }

    pub fn coverage(&self) -> Result<CheckpointCoverage, String> {
        let map = read_weight_map(&self.checkpoint_dir)?;
        let actual: HashSet<String> = map.keys().cloned().collect();
        let expected = required_names(&self.config);
        let missing = expected.difference(&actual).cloned().collect();
        let prefix = |name: &String| {
            name.starts_with("model.language_model.")
                || name.starts_with("layers.") || name.starts_with("lm_head.")
        };
        let mut extra = actual.difference(&expected).filter(|n| prefix(n)).cloned().collect::<Vec<_>>();
        extra.sort();
        let optional = actual.difference(&expected).filter(|n| !prefix(n)).count();
        Ok(CheckpointCoverage {
            required_text_tensors: expected.len(),
            loaded_text_tensors: expected.intersection(&actual).count(),
            missing,
            extra_text_tensors: extra,
            optional_tensors: optional,
            checkpoint_tensors: actual.len(),
        })
    }
}

fn load_text_config(dir: &Path) -> Result<Map<String, Value>, String> {
    let root: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("read config.json: {e}"))?).map_err(|e| format!("parse config.json: {e}"))?;
    let root = root.as_object().ok_or("config must be a JSON object")?;
    let mut text = root.get("text_config").and_then(Value::as_object).cloned().unwrap_or_else(|| root.clone());
    for key in ["dtype", "quantization_config", "architectures"] {
        if !text.contains_key(key) {
            if let Some(v) = root.get(key) { text.insert(key.to_string(), v.clone()); }
        }
    }
    Ok(text)
}

fn read_eos(dir: &Path, text: &Map<String, Value>) -> Result<i64, String> {
    if let Some(id) = text.get("eos_token_id").and_then(Value::as_i64) { return Ok(id); }
    let path = dir.join("tokenizer_config.json");
    let value: Value = serde_json::from_str(&std::fs::read_to_string(&path)
        .map_err(|e| format!("read tokenizer_config.json: {e}"))?).map_err(|e| format!("parse tokenizer_config.json: {e}"))?;
    let token = value.get("eos_token").and_then(|v| v.as_str().or_else(|| v.get("content").and_then(Value::as_str))).unwrap_or("<|endoftext|>");
    let id = value.get("added_tokens_decoder").and_then(Value::as_object)
        .and_then(|m| m.iter().find(|(_, v)| v.get("content").and_then(Value::as_str) == Some(token)))
        .and_then(|(id, _)| id.parse().ok());
    id.ok_or_else(|| "cannot resolve PLE EOS id from tokenizer_config.json".into())
}

/// Full text checkpoint inventory, including source projections and scales.
/// Vision and speculative components are excluded and counted separately.
pub fn required_names(cfg: &Qwen4TextConfig) -> HashSet<String> {
    let mut names = HashSet::new();
    macro_rules! add { ($name:expr) => { names.insert(format!("model.language_model.{}", $name)); } }
    add!("embed_tokens.weight");
    names.insert("lm_head.weight".to_string());
    for suffix in ["hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"] {
        add!(&format!("hyper_connection_mixer.{suffix}"));
    }
    for layer in 0..cfg.num_hidden_layers {
        let prefix = format!("layers.{layer}");
        for connection in ["attn_hyper_connection", "mlp_hyper_connection"] {
            for suffix in ["hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight", "block_inject_weight.weight"] {
                add!(&format!("{prefix}.{connection}.{suffix}"));
            }
        }
        if cfg.is_full_attention_layer(layer) {
            for suffix in ["q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight", "indexer.index_qk_proj.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"] {
                add!(&format!("{prefix}.self_attn.{suffix}"));
            }
        } else {
            for suffix in ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "out_proj.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight"] {
                add!(&format!("{prefix}.linear_attn.{suffix}"));
            }
        }
        for expert in 0..cfg.num_experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                add!(&format!("{prefix}.mlp.experts.{expert}.{proj}.weight"));
                add!(&format!("{prefix}.mlp.experts.{expert}.{proj}.weight_scale_inv"));
            }
        }
        for suffix in ["mlp.gate.weight", "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight", "mlp.shared_expert_gate.weight"] {
            add!(&format!("{prefix}.{suffix}"));
        }
        if layer == cfg.ple_layer_id_0indexed {
            for suffix in ["ple.key_proj.weight", "ple.value_proj.weight", "ple.conv1d.weight", "ple.norm_query.weight", "ple.norm_key.weight", "ple.norm_conv.weight"] {
                add!(&format!("{prefix}.{suffix}"));
            }
            let ple = format!("{prefix}.ple.ple_embedding");
            add!(&format!("{ple}.ngram_embedding.weight_scale"));
            for shard in 0..cfg.split_ngram_parts {
                add!(&format!("{ple}.ngram_embedding.shard_{shard}.weight"));
            }
            for suffix in ["layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"] {
                add!(&format!("{ple}.{suffix}"));
            }
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_required_inventory_includes_both_hc_sublayers() {
        let cfg = Qwen4TextConfig {
            hidden_size: 8, num_hidden_layers: 4, vocab_size: 16,
            num_attention_heads: 2, num_key_value_heads: 1, head_dim: 4,
            partial_rotary_factor: 0.5, mrope_section: [1, 0, 0],
            linear_num_key_heads: 1, linear_num_value_heads: 2,
            linear_key_head_dim: 2, linear_value_head_dim: 2,
            indexer_n_heads: 1, indexer_head_dim: 2, indexer_budget: 4,
            hc_lowrank: 2, ple_embed_dim: 4, heads_per_ngram: 2,
            split_ngram_parts: 2, num_experts: 1, num_experts_per_tok: 1,
            moe_intermediate_size: 2, shared_expert_intermediate_size: 2,
            ..Qwen4TextConfig::default()
        };
        let names = required_names(&cfg);
        assert!(names.contains("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"));
        assert!(names.contains("model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight"));
        assert!(names.contains("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"));
        assert!(names.contains("model.language_model.layers.3.self_attn.indexer.k_layernorm.weight"));
        assert!(!names.contains("model.language_model.norm.weight"));
    }

    #[test]
    fn serving_hidden_and_selected_logits_match_full_prefill() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
        if !dir.join("config.json").is_file() {
            return;
        }
        let model = Qwen4ForCausalLM::load(&dir).unwrap();
        let prompt = [5i64, 6, 7, 8];

        let mut full_sess = Qwen4Session::new(&model);
        let full_logits = full_sess.prefill(&model, &prompt).unwrap();

        let mut hidden_sess = Qwen4Session::new(&model);
        let hidden = hidden_sess.prefill_hidden(&model, &prompt).unwrap();
        assert_eq!(hidden.len(), prompt.len() * model.hidden_size());
        assert_eq!(full_sess.state, hidden_sess.state);

        let last_row = prompt.len() - 1;
        let sel_logits = model
            .logits_selected_from_hidden(&hidden, prompt.len(), &[last_row])
            .unwrap();
        let v = model.vocab_size();
        assert_eq!(sel_logits, full_logits[last_row * v..(last_row + 1) * v]);

        let greedy = model
            .sample_greedy_from_hidden(&hidden, prompt.len(), &[0, last_row])
            .unwrap();
        assert_eq!(greedy.len(), 2);
        let expected_last = sel_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        assert_eq!(greedy[1], expected_last);
    }
}
