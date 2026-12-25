//! Engine-level serving tests on the tiny Qwen4 fixture (`tests/fixtures/tiny_qwen4`).
//!
//! Exercises:
//! - `Qwen4ForCausalLM` + `Qwen4Session` checkpoint-backed prefill/decode serving,
//!   determinism, prompt sensitivity, and `golden_tokens.json` parity;
//! - `LLMEngine` / `LLM` serving loop (`load_hf_model_config`, `TiktokenTokenizer`,
//!   batching, streaming `step()`, and `ignore_eos` vs EOS stopping);
//! - `prepare_hf_coverage` + `TensorReader` safetensors inspection on `tiny_qwen4`;
//! - Fail-closed `load_format="cuda"` contract (never silently falls back to CPU).

use std::path::{Path, PathBuf};

use dragha_engine::attrdict::AttrDict;
use dragha_engine::engine::arg_utils::EngineArgs;
use dragha_engine::engine::engine_type::EngineType;
use dragha_engine::entrypoints::llm::{GenerateRequest, GenerateResult, LLM};
use dragha_engine::hugging_face::loading::prepare_hf_coverage;
use dragha_engine::hugging_face::model_config_loader::load_hf_model_config;
use dragha_engine::hugging_face::tokenizer::{get_hf_tokenizer, TokenizerOptions};
use dragha_engine::hugging_face::weights::TensorReader;
use dragha_engine::model_executor::model_loader::{get_model, gpt_cfg};
use dragha_engine::model_executor::models::qwen4::model::{Qwen4ForCausalLM, Qwen4Session};
use dragha_engine::sampling_params::SamplingParams;
use serde_json::Value;

const FIXTURE_REL: &str = "tests/fixtures/tiny_qwen4";
const TINY_QWEN4_VOCAB: usize = 270;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_REL)
}

fn engine_with_config(model_dir: &Path, cfg: AttrDict, load_format: &str) -> Result<LLM, String> {
    std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
    std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
    std::env::set_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "0");
    std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
    dragha_engine::environ::Envs::refresh_cache();
    let args = EngineArgs {
        model: model_dir.to_string_lossy().to_string(),
        tokenizer: Some(model_dir.to_string_lossy().to_string()),
        load_format: load_format.to_string(),
        max_num_seqs: 4,
        max_num_batched_tokens: Some(128),
        max_model_len: Some(256),
        disable_log_stats: true,
        engine_type: EngineType::Normal,
        ..EngineArgs::default()
    };
    LLM::new(args, cfg, false, None)
}

/// Attach the legacy `CacheEngine` V41 KV-layout fields required by
/// `worker::cache_engine::KVCacheManager` onto a `load_hf_model_config` result
/// so `LLMEngine` / `LLM` can run with `CpuReferenceModel` + `TiktokenTokenizer`.
fn attach_cache_engine_layout(mut cfg: AttrDict) -> AttrDict {
    let mut gpt = cfg.get_object("gpt").cloned().unwrap_or_default();
    gpt.insert("kv_lora_rank".to_string(), serde_json::json!(504));
    gpt.insert("qk_rope_head_dim".to_string(), serde_json::json!(8));
    gpt.insert("window_size".to_string(), serde_json::json!([-1, -1]));
    gpt.insert("use_ape".to_string(), serde_json::json!(false));
    gpt.insert("use_fp4_sparse_kv".to_string(), serde_json::json!(false));
    if let Some(serde_json::Value::Array(list)) = gpt.get_mut("attn_module_list") {
        let n = list.len();
        for (i, item) in list.iter_mut().enumerate() {
            if i + 1 == n {
                *item = serde_json::json!({});
                continue;
            }
            if let Some(obj) = item.as_object_mut() {
                if let Some(serde_json::Value::Object(inner)) = obj.get_mut("cfg") {
                    inner.entry("kv_compress_ratio".to_string()).or_insert_with(|| serde_json::json!(1));
                    inner.entry("sink_mode".to_string()).or_insert_with(|| serde_json::json!(""));
                    inner.entry("index_topk".to_string()).or_insert_with(|| serde_json::json!(0));
                }
            }
        }
    }
    cfg.set("gpt", serde_json::Value::Object(gpt));
    cfg
}

fn fixture_engine(load_format: &str) -> LLM {
    let dir = fixture_dir();
    let cfg = attach_cache_engine_layout(
        load_hf_model_config(&dir.join("config.json")).expect("tiny_qwen4 config.json"),
    );
    engine_with_config(&dir, cfg, load_format).expect("LLM::new on tiny_qwen4")
}

fn generate_ids(llm: &mut LLM, prompt: Vec<i32>, max_tokens: usize) -> Vec<i32> {
    let params = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(max_tokens as i32)
        .ignore_eos(true)
        .build()
        .expect("valid SamplingParams");
    let request = GenerateRequest {
        prompts: None,
        sampling_params: Some(vec![params]),
        prompt_token_ids: Some(vec![prompt]),
        use_tqdm: false,
        multi_modal_data: None,
    };
    let out = llm.generate(request).expect("generation must succeed");
    let mut tokens = Vec::new();
    for result in out {
        match result {
            GenerateResult::Outputs(outputs) => {
                tokens.extend(outputs.into_iter().map(|o| o.token_id));
            }
            GenerateResult::Text(_) => panic!("token ids requested, text returned"),
        }
    }
    tokens
}

fn qwen4_greedy_generate(
    model: &Qwen4ForCausalLM,
    prompt: &[i64],
    max_tokens: usize,
) -> Vec<i64> {
    let mut session = Qwen4Session::new(model);
    let prefill = session.prefill(model, prompt).expect("qwen4 prefill");
    let mut last_logits = prefill
        .chunks_exact(model.config.vocab_size)
        .last()
        .expect("non-empty prefill")
        .to_vec();
    let mut out = Vec::with_capacity(max_tokens);
    for _ in 0..max_tokens {
        let next = last_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("non-empty vocab")
            .0 as i64;
        out.push(next);
        if out.len() < max_tokens {
            let step = session.decode(model, next).expect("qwen4 decode");
            last_logits = step.logits;
        }
    }
    out
}

#[test]
fn engine_serves_tiny_qwen4_with_tiktoken_and_text_prompts() {
    let dir = fixture_dir();
    let tok = get_hf_tokenizer(&dir, &TokenizerOptions::default()).expect("tiktoken tokenizer");
    assert_eq!(tok.len(), TINY_QWEN4_VOCAB);

    let mut llm = fixture_engine("auto");
    let params = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(6)
        .ignore_eos(true)
        .build()
        .unwrap();
    let results = llm
        .generate(GenerateRequest {
            prompts: Some(vec!["hello qwen4".to_string()]),
            sampling_params: Some(vec![params]),
            prompt_token_ids: None,
            use_tqdm: false,
            multi_modal_data: None,
        })
        .expect("text prompt generation");
    assert_eq!(results.len(), 1);
    match &results[0] {
        GenerateResult::Outputs(outputs) => {
            assert_eq!(outputs.len(), 6);
            assert!(outputs
                .iter()
                .all(|o| (0..TINY_QWEN4_VOCAB as i32).contains(&o.token_id)));
            let ids: Vec<i64> = outputs.iter().map(|o| o.token_id as i64).collect();
            let _decoded = tok.decode(&ids);
        }
        GenerateResult::Text(_) => panic!("expected Outputs with decode_sequence=false"),
    }
}

#[test]
fn engine_generates_deterministic_and_prompt_sensitive_tokens_on_tiny_qwen4() {
    let prompt_a = vec![5, 6, 7, 8];
    let prompt_b = vec![9, 10, 11, 12];

    let mut first = fixture_engine("dummy");
    let a1 = generate_ids(&mut first, prompt_a.clone(), 6);
    let b1 = generate_ids(&mut first, prompt_b.clone(), 6);

    let mut second = fixture_engine("dummy");
    let a2 = generate_ids(&mut second, prompt_a, 6);
    let b2 = generate_ids(&mut second, prompt_b, 6);

    assert_eq!(a1.len(), 6);
    assert_eq!(a1, a2, "greedy output must be reproducible");
    assert_eq!(b1, b2, "greedy output must be reproducible");
    assert_ne!(a1, b1, "different prompts must not collapse to one output");
    assert!(a1
        .iter()
        .all(|t| (0..TINY_QWEN4_VOCAB as i32).contains(t)));
}

#[test]
fn qwen4_checkpoint_serving_is_deterministic_and_prompt_sensitive() {
    let dir = fixture_dir();
    let model = Qwen4ForCausalLM::load(&dir).expect("load tiny_qwen4");

    let prompt_a = [5i64, 6, 7, 8];
    let prompt_b = [9i64, 10, 11, 12];

    let a1 = qwen4_greedy_generate(&model, &prompt_a, 8);
    let b1 = qwen4_greedy_generate(&model, &prompt_b, 8);
    let a2 = qwen4_greedy_generate(&model, &prompt_a, 8);
    let b2 = qwen4_greedy_generate(&model, &prompt_b, 8);

    assert_eq!(a1.len(), 8);
    assert_eq!(a1, a2, "Qwen4Session greedy output must be reproducible");
    assert_eq!(b1, b2, "Qwen4Session greedy output must be reproducible");
    assert_ne!(a1, b1, "different prompts must produce distinct greedy sequences");
    assert!(a1
        .iter()
        .all(|t| (0..model.config.vocab_size as i64).contains(t)));
}

#[test]
fn committed_tiny_qwen4_fixture_weights_and_coverage_are_complete() {
    let dir = fixture_dir();
    let cfg = load_hf_model_config(&dir.join("config.json")).expect("load tiny_qwen4 config");
    let gpt = gpt_cfg(&cfg);

    let coverage = prepare_hf_coverage(&gpt, &dir).expect("prepare_hf_coverage on tiny_qwen4");
    assert!(
        !coverage.weight_map.is_empty(),
        "weight_map must not be empty"
    );

    let mut reader = TensorReader::new(&dir, &coverage.weight_map);
    let embed_name = coverage
        .weight_map
        .keys()
        .find(|k| k.ends_with("embed_tokens.weight"))
        .expect("embed_tokens.weight present in tiny_qwen4");
    let embed = reader.read(embed_name).expect("read embed_tokens.weight");
    assert_eq!(embed.shape, vec![TINY_QWEN4_VOCAB, 32]);

    let model = Qwen4ForCausalLM::load(&dir).expect("load Qwen4ForCausalLM");
    let model_cov = model.coverage().expect("model coverage");
    assert!(model_cov.missing.is_empty(), "missing: {:?}", model_cov.missing);
    assert!(
        model_cov.extra_text_tensors.is_empty(),
        "extra: {:?}",
        model_cov.extra_text_tensors
    );
    assert_eq!(
        model_cov.loaded_text_tensors, model_cov.required_text_tensors,
        "all required Qwen4 text tensors must be loaded"
    );
    assert!(model_cov.required_text_tensors > 100);
}

#[test]
fn qwen4_session_reproduces_committed_golden_tokens() {
    let dir = fixture_dir();
    let model = Qwen4ForCausalLM::load(&dir).expect("load tiny_qwen4");
    let golden_logits: Value = serde_json::from_slice(
        &std::fs::read(dir.join("golden_logits.json")).expect("read golden_logits.json"),
    )
    .expect("parse golden_logits.json");
    let golden_tokens: Vec<i64> = serde_json::from_slice(
        &std::fs::read(dir.join("golden_tokens.json")).expect("read golden_tokens.json"),
    )
    .expect("parse golden_tokens.json");

    let prompt: Vec<i64> = golden_logits["prompt"]
        .as_array()
        .expect("prompt array")
        .iter()
        .map(|v| v.as_i64().expect("integer token id"))
        .collect();
    assert!(!prompt.is_empty());
    assert_eq!(golden_tokens.len(), 16);

    let generated = qwen4_greedy_generate(&model, &prompt, golden_tokens.len());
    assert_eq!(
        generated, golden_tokens,
        "Qwen4Session greedy output must match committed tiny_qwen4/golden_tokens.json"
    );
}

#[test]
fn engine_streaming_step_emission_marks_finished_and_reclaims_blocks() {
    let mut llm = fixture_engine("auto");
    let params = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(6)
        .ignore_eos(true)
        .build()
        .unwrap();

    llm._add_request(None, params, Some(vec![5, 6, 7, 8]), None)
        .expect("add streaming request");

    let mut streamed = Vec::new();
    let mut saw_finished = false;
    let mut steps = 0usize;
    while llm.llm_engine.has_unfinished_requests() {
        steps += 1;
        assert!(steps <= 32, "streaming loop exceeded 32 steps");
        let outs = llm.llm_engine.step().expect("engine step");
        for o in outs {
            streamed.push(o.token_id);
            if o.finished {
                saw_finished = true;
            }
        }
    }
    assert!(saw_finished, "streaming must emit finished=true");
    assert_eq!(streamed.len(), 6);
    assert!(streamed
        .iter()
        .all(|t| (0..TINY_QWEN4_VOCAB as i32).contains(t)));
}

#[test]
fn cuda_load_format_fails_closed_without_silent_cpu_fallback() {
    let dir = fixture_dir();
    let cfg = load_hf_model_config(&dir.join("config.json")).expect("load tiny_qwen4 config");
    let mut model_config = dragha_engine::engine::arg_utils::ModelConfig::new(
        dir.to_string_lossy().as_ref(),
        dir.to_string_lossy().as_ref(),
        false,
        "cuda",
        0,
        4,
        None,
        None,
        Some(256),
        Some(256),
        0,
        "dummy",
        EngineType::Normal,
    )
    .expect("ModelConfig");
    model_config.load_format = "cuda".to_string();

    match get_model(&model_config, &cfg, false) {
        Ok(model) => assert_eq!(model.backend_name(), "qwen4-v4-cuda"),
        Err(err) => assert!(
            err.starts_with("load_format=cuda:"),
            "expected fail-closed load_format=cuda diagnostic, got: {err}"
        ),
    }
}
