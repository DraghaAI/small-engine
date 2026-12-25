//! Ported from Python: `dragha_engine/entrypoints/llm.py`.
//!
//! `LLM` wraps [`LLMEngine`] with request bookkeeping: it numbers requests,
//! tokenizes string prompts, enqueues, drives the engine loop and collects the
//! per-request output stream. `decode_sequence` (default `true`) decodes the
//! collected token ids into text.
//!
//! Differences from Python:
//! - `tqdm` progress bars are not rendered (the CPU port has no UI dependency).
//! - `transformers` tokenizers are replaced by [`crate::model_executor::model_loader::Tokenizer`].
//! - `copy.deepcopy(sampling_params)` becomes `SamplingParams::clone`.

use std::collections::HashMap;

use crate::engine::arg_utils::{EngineArgs, ModelMetadata};
use crate::engine::llm_engine::{AddRequest, LLMEngine, RequestOutput};
use crate::model_executor::model_loader::Tokenizer;
use crate::sampling_params::SamplingParams;
use crate::utils::Counter;

/// Result of [`LLM::generate`]: either raw per-token outputs or decoded text.
#[derive(Clone, Debug, PartialEq)]
pub enum GenerateResult {
    Outputs(Vec<RequestOutput>),
    Text(String),
}

impl GenerateResult {
    /// Decoded text when `decode_sequence` was enabled.
    pub fn text(&self) -> Option<&str> {
        match self {
            GenerateResult::Text(t) => Some(t),
            GenerateResult::Outputs(_) => None,
        }
    }
}

/// `generate` arguments (Python positional/keyword arguments).
#[derive(Clone, Debug, Default)]
pub struct GenerateRequest {
    pub prompts: Option<Vec<String>>,
    pub sampling_params: Option<Vec<SamplingParams>>,
    pub prompt_token_ids: Option<Vec<Vec<i32>>>,
    pub use_tqdm: bool,
    pub multi_modal_data: Option<Vec<serde_json::Value>>,
}

/// `LLM`.
pub struct LLM {
    pub llm_engine: LLMEngine,
    pub request_counter: Counter,
    pub decode_sequence: bool,
}

impl LLM {
    /// `LLM.__init__`.
    ///
    /// `model_cfg` is the loaded HF config (`model_config.model_cfg`); the Rust
    /// `ModelConfig` does not carry it yet.
    pub fn new(
        engine_args: EngineArgs,
        model_cfg: crate::attrdict::AttrDict,
        decode_sequence: bool,
        tokenizer: Option<Box<dyn Tokenizer>>,
    ) -> Result<LLM, String> {
        let configs = engine_args.create_engine_configs(&ModelMetadata::with_defaults())?;
        let llm_engine = LLMEngine::new(
            configs.model,
            model_cfg,
            configs.cache,
            configs.parallel,
            configs.scheduler,
            !engine_args.disable_log_stats,
            engine_args.engine_type,
            true,
            tokenizer,
        )?;
        Ok(LLM {
            llm_engine,
            request_counter: Counter::new(0),
            decode_sequence,
        })
    }

    /// `get_tokenizer`.
    pub fn get_tokenizer(&self) -> &dyn Tokenizer {
        self.llm_engine.get_tokenizer()
    }

    /// `generate`.
    pub fn generate(&mut self, request: GenerateRequest) -> Result<Vec<GenerateResult>, String> {
        let GenerateRequest {
            prompts,
            sampling_params,
            prompt_token_ids,
            use_tqdm: _,
            multi_modal_data,
        } = request;
        if prompts.is_none() && prompt_token_ids.is_none() {
            return Err("Either prompts or prompt_token_ids must be provided.".to_string());
        }
        if let (Some(prompts), Some(ids)) = (&prompts, &prompt_token_ids) {
            if prompts.len() != ids.len() {
                return Err(
                    "The lengths of prompts and prompt_token_ids must be the same.".to_string(),
                );
            }
        }
        let num_requests = prompts
            .as_ref()
            .map(Vec::len)
            .or_else(|| prompt_token_ids.as_ref().map(Vec::len))
            .unwrap_or(0);
        let shared_params = match &sampling_params {
            Some(params) if params.len() == 1 && num_requests > 1 => Some(params[0].clone()),
            _ => None,
        };

        for i in 0..num_requests {
            let prompt = prompts.as_ref().map(|p| p[i].clone());
            let token_ids = prompt_token_ids.as_ref().map(|ids| ids[i].clone());
            let params = match (&sampling_params, &shared_params) {
                (Some(params), _) if params.len() == num_requests => params[i].clone(),
                (_, Some(shared)) => shared.clone(),
                (Some(params), _) if !params.is_empty() => params[0].clone(),
                _ => SamplingParams::new(),
            };
            let mm = multi_modal_data.as_ref().map(|mm| mm[i].clone());
            self._add_request(prompt, params, token_ids, mm)?;
        }
        self._run_engine()
    }

    /// `_add_request`.
    pub fn _add_request(
        &mut self,
        prompt: Option<String>,
        sampling_params: SamplingParams,
        prompt_token_ids: Option<Vec<i32>>,
        multi_modal_data: Option<serde_json::Value>,
    ) -> Result<(), String> {
        let sampling_params = sampling_params;
        let request_id = format!(
            "{}",
            self.request_counter.next().expect("counter is infinite")
        );
        let prompt_token_ids = match prompt_token_ids {
            Some(ids) => ids,
            None => {
                let prompt = prompt
                    .ok_or_else(|| "prompt and prompt_token_ids cannot both be None".to_string())?;
                self.llm_engine.get_tokenizer().encode(&prompt)
            }
        };
        // Text-only engine: multimodal payloads are rejected (Phase 5 re-adds vision).
        let _ = multi_modal_data;
        self.llm_engine.add_request(AddRequest {
            user_id: "0".to_string(),
            request_id,
            sampling_params: Some(sampling_params),
            prompt_token_ids,
            arrival_time: None,
            extra: None,
            enqueue: true,
            chunk_checkpoints: None,
        })?;
        Ok(())
    }

    /// `_run_engine`.
    pub fn _run_engine(&mut self) -> Result<Vec<GenerateResult>, String> {
        let mut outputs: HashMap<String, Vec<RequestOutput>> = HashMap::new();
        // Guard against a scheduler that cannot make progress: Python's
        // `while True` spins forever if every step is empty (e.g. no token was
        // produced for a request that is still marked unfinished). Surface the
        // state instead of hanging the caller.
        let mut steps = 0usize;
        let mut empty_steps = 0usize;
        loop {
            steps += 1;
            if steps > 10_000 {
                return Err(format!(
                    "_run_engine made no progress after {steps} steps \
                     ({empty_steps} consecutive empty): unfinished={}, pending={}, outputs={}",
                    self.llm_engine.has_unfinished_requests(),
                    self.llm_engine.get_num_unfinished_requests(),
                    outputs.values().map(Vec::len).sum::<usize>(),
                ));
            }
            let unfinished = self.llm_engine.has_unfinished_requests();
            let mut step_outputs = if unfinished {
                self.llm_engine.step()?
            } else {
                self.llm_engine.flush_inflight_reqs()?
            };
            // FIXME(gpu): under zero-overhead scheduling a decode step may be
            // deferred by the worker. Flush it here so the engine loop always
            // observes its outputs and a request cannot be left "unfinished"
            // forever by a stale scheduler status.
            if step_outputs.is_empty() {
                let flushed = self.llm_engine.flush_inflight_reqs()?;
                if !flushed.is_empty() {
                    step_outputs = flushed;
                }
            }
            if step_outputs.is_empty() {
                empty_steps += 1;
                if empty_steps >= 2 {
                    break;
                }
            } else {
                empty_steps = 0;
            }
            for output in step_outputs {
                // `RequestOutput.clone(raw_output)`: step outputs are released on
                // the next step.
                let output = output.clone_output();
                outputs
                    .entry(output.request_id.clone())
                    .or_default()
                    .push(output);
            }
            if !unfinished {
                // Drain any final deferred decode state.
                let flushed = self.llm_engine.flush_inflight_reqs()?;
                for output in flushed {
                    let output = output.clone_output();
                    outputs
                        .entry(output.request_id.clone())
                        .or_default()
                        .push(output);
                }
                break;
            }
        }

        let mut request_ids: Vec<String> = outputs.keys().cloned().collect();
        request_ids.sort_by_key(|id| id.parse::<i64>().unwrap_or(i64::MAX));
        let mut results = Vec::with_capacity(request_ids.len());
        for request_id in request_ids {
            let out = outputs.remove(&request_id).unwrap_or_default();
            if self.decode_sequence {
                let token_ids: Vec<i32> = out.iter().map(|o| o.token_id).collect();
                results.push(GenerateResult::Text(
                    self.llm_engine.get_tokenizer().decode(&token_ids),
                ));
            } else {
                results.push(GenerateResult::Outputs(out));
            }
        }
        Ok(results)
    }

    /// `close`.
    pub fn close(&mut self) {
        self.llm_engine.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::engine_type::EngineType;
    use crate::engine::scheduler::SchedulerConfig;
    use crate::model_executor::model_loader::ByteTokenizer;
    use crate::model_executor::model_metadata_utils::test_support;

    fn engine() -> LLMEngine {
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
        crate::environ::Envs::refresh_cache();
        let cfg = test_support::swa_cfg(256, 1, 4);
        let model_config = crate::engine::arg_utils::ModelConfig::new(
            "cpu-ref",
            "cpu-ref",
            false,
            "dummy",
            0,
            4,
            None,
            None,
            Some(64),
            Some(64),
            0,
            "cpu-ref",
            EngineType::Normal,
        )
        .unwrap();
        let parallel =
            crate::engine::arg_utils::ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal)
                .unwrap();
        let scheduler = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let cache = crate::engine::arg_utils::CacheConfig::new(4, 0.9, 0).unwrap();
        LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(255, 256))),
        )
        .unwrap()
    }

    #[test]
    fn generate_returns_one_result_per_request() {
        let engine = engine();
        let mut llm = LLM {
            llm_engine: engine,
            request_counter: Counter::new(0),
            decode_sequence: false,
        };
        let results = llm
            .generate(GenerateRequest {
                prompt_token_ids: Some(vec![vec![10, 11], vec![12, 13, 14]]),
                sampling_params: Some(vec![
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .build()
                        .unwrap(),
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .build()
                        .unwrap(),
                ]),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(results.len(), 2);
        for (i, result) in results.into_iter().enumerate() {
            match result {
                GenerateResult::Outputs(outputs) => {
                    assert_eq!(outputs.len(), 2, "request {i} must emit 2 tokens");
                    assert!(outputs.last().unwrap().finished);
                    assert_eq!(
                        outputs.last().unwrap().finish_reason.as_deref(),
                        Some("length")
                    );
                }
                GenerateResult::Text(_) => panic!("decode_sequence is off"),
            }
        }
    }

    #[test]
    fn generate_requires_a_prompt_source() {
        let engine = engine();
        let mut llm = LLM {
            llm_engine: engine,
            request_counter: Counter::new(0),
            decode_sequence: true,
        };
        let err = llm.generate(GenerateRequest::default()).unwrap_err();
        assert!(err.contains("Either prompts or prompt_token_ids"), "{err}");
    }

    #[test]
    fn generate_decodes_when_requested() {
        let engine = engine();
        let mut llm = LLM {
            llm_engine: engine,
            request_counter: Counter::new(0),
            decode_sequence: true,
        };
        let results = llm
            .generate(GenerateRequest {
                prompts: Some(vec!["hi".to_string()]),
                sampling_params: Some(vec![SamplingParams::builder()
                    .temperature(0.0)
                    .max_tokens(1)
                    .build()
                    .unwrap()]),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].text().is_some());
    }
}
