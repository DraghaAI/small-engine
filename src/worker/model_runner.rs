//! Ported from Python: `dragha_engine/worker/model_runner.py`.
//!
//! The runner owns the model backend, the CUDA-graph plan, the MTP draft plan
//! and the CPU sampler. Its public surface mirrors the Python class:
//! `load_model`, `_prepare_input_tensors`, `_prepare_input`,
//! `prepare_sampler_inputs`, `execute_main_model`, `execute_sample`,
//! `post_process`, `profile_run`, `capture_model`, `capture_dflash_model` and
//! `profile_decode_perf`.
//!
//! FIXME(gpu): `InputMetadata.recursive_fn(lambda x: x.cuda(...))`,
//! `forbid_cuda_sync`, `torch.inference_mode`, graph replay and the
//! `broadcast_tensor_dict` CP path are device features. The CPU port keeps the
//! same ordering and buffers.
//! FIXME(model): the CPU reference backend has no MTP head. Draft tokens come
//! from [`ModelBackend::predict_drafts`] (default: empty), and verification is
//! a greedy CPU reference; see [`ModelRunner::execute_sample`].

use crate::engine::arg_utils::{ModelConfig, ParallelConfig};
use crate::engine::scheduler::SchedulerConfig;
use crate::engine::sequence::{SequenceData, SequenceMetadata, PLACEHOLDER_REQUEST_ID};
use crate::environ::Envs;
use crate::model_executor::layers::sampler::{SampledInfo, Sampler};
use crate::model_executor::layers::sampler_utils::{argmax, log_softmax_inplace, SamplingKernelInputs};
use crate::model_executor::model_loader::ModelBackend;
use crate::model_executor::model_metadata_utils::{
    yoco_prefill_truncation_mode, InputMetadata, ModelMetadata,
};
use crate::model_executor::model_output::{CausalLMForwardOutput, MTPPredictInfo, SamplerOutput};
use crate::model_executor::sampling_inputs::{
    build_sampling_kernel_inputs, prepare_sampler_inputs, DecodeSamplingInputs, SamplerInputs,
};
use crate::sampling_params::SamplingParams;
use crate::structure_output::BITMASK_WORD_BITS;
use crate::worker::cache_engine::GPUCacheInterface;
use crate::worker::cuda_graph_runner::CudaGraphRunner;

/// `get_nextn_pad_token_ids`: placeholder draft ids matching MTP pool slot 0.
pub fn get_nextn_pad_token_ids(vocab_size: usize) -> Vec<i32> {
    let nextn = Envs::dragha_engine_use_nextn_decode().max(0) as usize;
    vec![vocab_size.saturating_sub(1) as i32; nextn]
}

/// `MainModelOutput`.
#[derive(Clone, Debug)]
pub struct MainModelOutput {
    pub model_output: CausalLMForwardOutput,
    pub input_metadata: InputMetadata,
    pub graph_size: usize,
}

/// `ModelRunner`.
pub struct ModelRunner {
    pub model_config: ModelConfig,
    pub model_cfg: crate::attrdict::AttrDict,
    pub vocab_size: usize,
    pub parallel_config: ParallelConfig,
    pub scheduler_config: SchedulerConfig,
    pub nextn: i32,
    pub is_driver_worker: bool,

    pub model: Option<Box<dyn ModelBackend>>,

    pub use_cuda_graph: bool,
    pub cuda_graph_runner: Option<CudaGraphRunner>,

    pub block_size: usize,

    pub window_size: i64,
    pub swa_block_size: i64,
    /// `"off"` / `"mask"` / `"compact"`.
    pub yoco_prefill_truncation_mode: String,
    pub max_num_blocks: usize,

    pub sampler: Sampler,
}

impl ModelRunner {
    /// `ModelRunner.__init__`.
    ///
    /// `model_cfg` is passed separately because the crate's `ModelConfig`
    /// (in `engine::arg_utils`) does not carry `model_cfg.gpt` yet.
    pub fn new(
        model_config: ModelConfig,
        model_cfg: crate::attrdict::AttrDict,
        parallel_config: ParallelConfig,
        scheduler_config: SchedulerConfig,
        is_driver_worker: bool,
        block_size: usize,
    ) -> ModelRunner {
        let vocab_size = crate::model_executor::model_loader::gpt_cfg(&model_cfg)
            .get_i64("vocab_size")
            .unwrap_or(0)
            .max(0) as usize;
        let nextn = Envs::dragha_engine_use_nextn_decode().max(0) as i32;

        // `use_cuda_graph = DRAGHAENGINE_CUDA_GRAPH and not DRAGHAENGINE_ENFORCE_EAGER and engine_type != PROMPT`
        let use_cuda_graph = Envs::dragha_engine_cuda_graph()
            && !Envs::dragha_engine_enforce_eager()
            && parallel_config.engine_type != crate::engine::engine_type::EngineType::Prompt;
        let cuda_graph_runner = if use_cuda_graph {
            let max_bs = (scheduler_config.max_num_seqs.max(0) as usize) * (1 + nextn.max(0) as usize);
            Some(if model_config.load_format == "cuda" {
                CudaGraphRunner::new_qwen4(max_bs, Envs::dragha_engine_zero_overhead_scheduling())
            } else {
                CudaGraphRunner::new(max_bs, Envs::dragha_engine_zero_overhead_scheduling())
            })
        } else {
            None
        };

        let force_topk = Envs::dragha_engine_sampler_force_topk().max(0) as usize;
        let blacklist = Envs::dragha_engine_decode_token_blacklist()
            .split(',')
            .filter_map(|s| s.trim().parse::<i32>().ok())
            .collect::<Vec<_>>();
        let sampler = Sampler::new(vocab_size)
            .with_force_topk(force_topk)
            .with_sum_smaller_probs(Envs::dragha_engine_compute_sum_smaller_probs())
            .with_decode_token_blacklist(blacklist);

        ModelRunner {
            model_config,
            model_cfg,
            vocab_size,
            parallel_config,
            scheduler_config,
            nextn,
            is_driver_worker,
            model: None,
            use_cuda_graph,
            cuda_graph_runner,
            block_size,
            window_size: -1,
            swa_block_size: 0,
            yoco_prefill_truncation_mode: "off".to_string(),
            max_num_blocks: 0,
            sampler,
        }
    }

    /// `load_model`.
    pub fn load_model(&mut self, skip_load: bool) -> Result<(), String> {
        let model = crate::model_executor::model_loader::get_model_with_parallel(
            &self.model_config,
            &self.model_cfg,
            Some(&self.parallel_config),
            skip_load,
        )?;
        if self.is_driver_worker
            && self.parallel_config.engine_type != crate::engine::engine_type::EngineType::Prompt
            && model.has_mtp_module()
        {
            // `model.MTP_module.init_mtp_info_pool(max_num_seqs)`.
            // FIXME(gpu): the MTP info pool lives on device.
        }
        let metadata = model.metadata();
        self.window_size = metadata.window_size;
        self.swa_block_size = crate::worker::cache_engine::get_kvstore_swa_block_size(
            self.window_size,
            &crate::worker::cache_engine::kvstore_swa_config(),
        );
        self.yoco_prefill_truncation_mode = match Envs::dragha_engine_yoco_prefill_truncation_mode() {
            crate::environ::YocoPrefillTruncationMode::Mask => "mask".to_string(),
            crate::environ::YocoPrefillTruncationMode::Compact => "compact".to_string(),
            crate::environ::YocoPrefillTruncationMode::Off => "off".to_string(),
        };
        if self.yoco_prefill_truncation_mode != "off" {
            assert!(
                self.window_size > 0,
                "YoCo prefill truncation requires window_size > 0"
            );
            assert!(
                self.window_size + Envs::dragha_engine_max_backtracking_tokens()
                    <= Envs::dragha_engine_yoco_prefill_keep_tokens(),
                "DRAGHAENGINE_YOCO_PREFILL_KEEP_TOKENS must be >= window_size + DRAGHAENGINE_MAX_BACKTRACKING_TOKENS"
            );
        }
        // 64-block alignment; `block_size` counts pre-compression tokens.
        let runtime_max_model_len = self.model_config.runtime_max_model_len.max(0) as usize;
        let block_size = self.block_size.max(1);
        self.max_num_blocks = (runtime_max_model_len.div_ceil(block_size).div_ceil(64)) * 64;
        self.vocab_size = metadata.vocab_size.max(0) as usize;
        self.model = Some(model);
        Ok(())
    }

    pub fn set_block_size(&mut self, block_size: usize) {
        self.block_size = block_size;
    }

    /// Model metadata (panics before `load_model`).
    pub fn metadata(&self) -> &ModelMetadata {
        self.model.as_ref().expect("load_model first").metadata()
    }

    /// `_prepare_input_tensors`.
    pub fn _prepare_input_tensors(
        &self,
        seq_metadata_list: &[SequenceMetadata],
    ) -> InputMetadata {
        assert!(!seq_metadata_list.is_empty(), "input metadata needs a seq");
        self.metadata().prepare_inputmetadata_dict(
            self.block_size,
            seq_metadata_list,
            self.max_num_blocks,
            self.window_size,
            self.swa_block_size,
        )
    }

    /// `_graph_input_metadata`: the padded device metadata, with `num_reqs`
    /// narrowed to the real request count.
    pub fn _graph_input_metadata(
        cuda_graph_used: &crate::worker::cuda_graph_runner::CudaGraphData,
        num_reqs: usize,
    ) -> InputMetadata {
        let mut metadata = cuda_graph_used
            .input_metadata_device
            .as_ref()
            .expect("captured device metadata")
            .clone();
        metadata.set_num_reqs(num_reqs);
        metadata
    }

    /// `_prepare_input_driver`.
    ///
    /// Returns `(input_metadata, total_q, run_cuda_graph, bucket, graph_size)`.
    #[allow(clippy::type_complexity)]
    pub fn _prepare_input_driver(
        &mut self,
        seq_metadata_list: &[SequenceMetadata],
        total_q: Option<usize>,
    ) -> (InputMetadata, usize, bool, Option<usize>, usize) {
        let num_reqs = seq_metadata_list.len();
        assert!(num_reqs > 0, "_prepare_input_driver needs >= 1 req");
        let total_q = total_q.unwrap_or_else(|| seq_metadata_list.iter().map(|s| s.seqlen_q).sum());
        let is_prompt = seq_metadata_list.iter().any(|s| s.is_prompt);
        let run_cuda_graph = !is_prompt
            && self.use_cuda_graph
            && !self.has_dflash2()
            && !self.has_native_mtp()
            && self
                .cuda_graph_runner
                .as_ref()
                .map(|r| {
                    let has_graphs = r.graphs.as_ref().map_or(false, |g| !g.is_empty());
                    if self.model_config.load_format == "cuda" {
                        #[cfg(feature = "cuda")]
                        {
                            has_graphs && r.static_device_ptrs().is_some()
                        }
                        #[cfg(not(feature = "cuda"))]
                        {
                            false
                        }
                    } else {
                        has_graphs
                    }
                })
                .unwrap_or(false);

        if run_cuda_graph {
            let (graph_size, bucket) = self
                .cuda_graph_runner
                .as_ref()
                .unwrap()
                .select(total_q)
                .expect("select within captured buckets");
            let mut padded = seq_metadata_list.to_vec();
            let padding = self
                .cuda_graph_runner
                .as_ref()
                .unwrap()
                .padding_seq_metadata_list
                .clone()
                .expect("captured padding metadata");
            padded.extend_from_slice(&padding[..graph_size - total_q]);
            let source = self._prepare_input_tensors(&padded);
            let device = source.clone();
            let input_metadata = {
                let runner = self.cuda_graph_runner.as_mut().unwrap();
                let data = runner.data_mut(bucket);
                data.input_metadata_source = Some(source);
                data.input_metadata_device = Some(device);
                Self::_graph_input_metadata(data, num_reqs)
            };
            (input_metadata, total_q, true, Some(bucket), graph_size)
        } else {
            let input_metadata = self._prepare_input_tensors(seq_metadata_list);
            (input_metadata.to_device(), total_q, false, None, 0)
        }
    }

    /// `_prepare_input` (`_prepare_input_follower` is FIXME(gpu): CP > 1).
    #[allow(clippy::type_complexity)]
    pub fn _prepare_input(
        &mut self,
        seq_metadata_list: &[SequenceMetadata],
        total_q: Option<usize>,
    ) -> (InputMetadata, usize, bool, Option<usize>, usize) {
        assert!(
            self.is_driver_worker,
            "CP follower ranks are not supported by the CPU port"
        );
        self._prepare_input_driver(seq_metadata_list, total_q)
    }

    /// `prepare_sampler_inputs`.
    pub fn prepare_sampler_inputs(
        &self,
        seq_metadata_list: &[SequenceMetadata],
        input_metadata: &InputMetadata,
    ) -> SamplerInputs {
        let mode = if input_metadata.is_prompt() {
            self.yoco_prefill_truncation_mode.clone()
        } else {
            "off".to_string()
        };
        let _ = yoco_prefill_truncation_mode(&mode);
        prepare_sampler_inputs(
            seq_metadata_list,
            self.nextn,
            &mode,
            Envs::dragha_engine_yoco_prefill_keep_tokens(),
        )
    }

    /// `execute_model_profile_run` (synchronous forward + sample + post-process).
    pub fn execute_model_profile_run(
        &mut self,
        seq_metadata_list: &[SequenceMetadata],
        kv_caches: &GPUCacheInterface,
    ) -> Result<(), String> {
        let main = self.execute_main_model(seq_metadata_list, kv_caches, None)?;
        let input_metadata = main.input_metadata;
        let model_output = main.model_output;
        let sampler_output =
            self.execute_sample(seq_metadata_list, &input_metadata, &model_output, kv_caches)?;
        self.post_process(
            seq_metadata_list,
            &sampler_output,
            input_metadata.is_prompt(),
        );
        Ok(())
    }

    /// `execute_main_model`.
    pub fn execute_main_model(
        &mut self,
        seq_metadata_list: &[SequenceMetadata],
        kv_caches: &GPUCacheInterface,
        total_q: Option<usize>,
    ) -> Result<MainModelOutput, String> {
        let _prep_t0 = std::time::Instant::now();
        let (input_metadata, _total_q, run_cuda_graph, bucket, graph_size) =
            self._prepare_input(seq_metadata_list, total_q);
        if std::env::var("DRAGHAENGINE_PHASE_TIMING").is_ok() {
            if let Some(tq) = total_q { if tq >= 4096 { eprintln!("[phase-prep] prepare_input={}us total_q={tq}", _prep_t0.elapsed().as_micros()); } }
        }

        let (input_metadata, model_output, graph_size) = if run_cuda_graph {
            if self.model_config.load_format == "cuda" {
                #[cfg(feature = "cuda")]
                {
                    let replayed = {
                        let runner = self.cuda_graph_runner.as_ref().expect("captured");
                        let max_ctx = input_metadata.as_v4().max_seqlen_k.max(1);
                        let (_sz, bucket_idx, mode) =
                            runner.select_with_mode(graph_size, max_ctx)?;
                        let model = self
                            .model
                            .as_mut()
                            .ok_or_else(|| "load_model first".to_string())?;
                        model.try_replay_cuda_graph(
                            runner,
                            bucket_idx,
                            mode,
                            input_metadata.as_v4(),
                            graph_size,
                        )?
                    };
                    if let Some(out) = replayed {
                        (input_metadata, out, graph_size)
                    } else {
                        let eager_metadata =
                            self._prepare_input_tensors(seq_metadata_list).to_device();
                        let model = self
                            .model
                            .as_mut()
                            .ok_or_else(|| "load_model first".to_string())?;
                        let out =
                            model.try_forward_for_serving(kv_caches, eager_metadata.as_v4())?;
                        (eager_metadata, out, 0)
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Err(
                        "CUDA graph replay for load_format=cuda requires --features cuda"
                            .to_string(),
                    );
                }
            } else {
                let out = self
                    .cuda_graph_runner
                    .as_ref()
                    .expect("captured")
                    .replay(bucket.expect("bucket"))
                    .ok_or_else(|| "CUDA graph replay produced no output".to_string())?;
                (input_metadata, out, graph_size)
            }
        } else {
            let model = self
                .model
                .as_mut()
                .ok_or_else(|| "load_model first".to_string())?;
            let out = model.try_forward_for_serving(kv_caches, input_metadata.as_v4())?;
            (input_metadata, out, graph_size)
        };

        Ok(MainModelOutput {
            model_output,
            input_metadata,
            graph_size,
        })
    }

    /// `execute_sample`.
    ///
    /// CPU reference verification: the target logits of every query row are
    /// compared against the MTP draft tokens; a draft is accepted while it
    /// equals the greedy target token, which is the temperature-0 special case
    /// of rejection sampling.
    pub fn execute_sample(
        &mut self,
        seq_metadata_list: &[SequenceMetadata],
        input_metadata: &InputMetadata,
        model_output: &CausalLMForwardOutput,
        kv_caches: &GPUCacheInterface,
    ) -> Result<SamplerOutput, String> {
        let base = input_metadata.as_v4();
        let total_q = base.total_q;
        let sampler_inputs = self.prepare_sampler_inputs(seq_metadata_list, input_metadata);
        let sel = &sampler_inputs.selected_token_indices;

        // Structured-output step: advance every active matcher past the tokens the
        // previous step emitted and materialise this step's next-token bitmask.
        // Must run exactly once per step (it mutates matcher state), before logits
        // are masked. Mirrors `Sampler._get_so_mask` in the CUDA original.
        let so_mask = self.sampler.get_so_mask(seq_metadata_list);

        // Predict MTP drafts before logits so we know whether verification needs
        // all `total_q` logit rows.
        let drafts = {
            let model = self
                .model
                .as_mut()
                .ok_or_else(|| "load_model first".to_string())?;
            model.predict_drafts(base, kv_caches)
        };
        let needs_prompt_logprobs = input_metadata.is_prompt()
            && seq_metadata_list
                .iter()
                .any(|s| s.sampling_params.prompt_logprobs && s.seqlen_q > 0);
        let needs_draft_verify = !base.is_prompt
            && self.nextn > 0
            && drafts
                .token_ids
                .as_ref()
                .is_some_and(|rows| !rows.is_empty());
        let needs_full_logits = needs_prompt_logprobs || needs_draft_verify;
        let max_top_logprobs = seq_metadata_list
            .iter()
            .map(|s| s.sampling.top_logprobs.max(0) as usize)
            .max()
            .unwrap_or(0);
        let so_active = so_mask.as_ref().is_some_and(|so| !so.indices.is_empty());
        let sparse_penalties =
            crate::model_executor::layers::sampler::build_sparse_penalty_inputs(
                seq_metadata_list,
                sel,
            );
        let device_greedy_eligible = !needs_full_logits
            && !so_active
            && sparse_penalties.is_none()
            && max_top_logprobs == 0
            && !self.sampler.need_sum_smaller_probs
            && self.sampler.decode_token_blacklist.is_empty()
            && !sel.is_empty()
            && !seq_metadata_list.is_empty()
            && seq_metadata_list.iter().all(|s| {
                s.sampling.temperature <= crate::sampling_params::SAMPLING_EPS
                    && (s.sampling.top_p - 1.0).abs() < 1e-6
                    && s.sampling.top_k < 0
                    && s.sampling.first_n_token_no_eos <= 0
                    && (s.sampling.ignore_eos
                        || (s.seq_data.get_output_len() as i32) >= s.sampling_params.min_tokens)
                    && s.sampling_params.golden_token_ids.is_none()
                    && !s.sampling.need_prompt_logprobs
            });

        let device_greedy_ids = if device_greedy_eligible {
            let model = self
                .model
                .as_ref()
                .ok_or_else(|| "load_model first".to_string())?;
            match model.try_sample_greedy(&model_output.hidden_states, total_q, sel)? {
                Some(ids) => {
                    if ids.len() != sel.len() {
                        return Err(format!(
                            "device greedy sampling returned {} tokens for {} selected rows",
                            ids.len(),
                            sel.len()
                        ));
                    }
                    Some(ids)
                }
                None => None,
            }
        } else {
            None
        };

        let device_sampled_ids = if let Some(ids) = device_greedy_ids {
            Some(ids)
        } else {
            let device_sample_eligible = !needs_full_logits
                && !so_active
                && max_top_logprobs == 0
                && !self.sampler.need_sum_smaller_probs
                && self.sampler.decode_token_blacklist.is_empty()
                && !sel.is_empty()
                && !seq_metadata_list.is_empty()
                && seq_metadata_list.iter().all(|s| {
                    s.sampling.first_n_token_no_eos <= 0
                        && s.sampling_params.golden_token_ids.is_none()
                        && !s.sampling.need_prompt_logprobs
                });
            if device_sample_eligible {
                let kernel = build_sampling_kernel_inputs(seq_metadata_list, sel);
                let mut suppress_eos_ids = vec![-1i32; sel.len()];
                let mut cursor = 0usize;
                let mut query_offset = 0usize;
                for seq in seq_metadata_list {
                    let end = query_offset + seq.seqlen_q;
                    let min_tokens = seq.sampling_params.min_tokens;
                    let output_len = seq.seq_data.get_output_len() as i32;
                    let suppress_eos =
                        !seq.sampling.ignore_eos && min_tokens > 0 && output_len < min_tokens;
                    while cursor < sel.len() && sel[cursor] < end {
                        if suppress_eos && seq.sampling.eos_id >= 0 {
                            suppress_eos_ids[cursor] = seq.sampling.eos_id as i32;
                        }
                        cursor += 1;
                    }
                    query_offset = end;
                    if cursor >= sel.len() {
                        break;
                    }
                }
                let uniforms: Vec<f32> = kernel
                    .seq_seeds
                    .iter()
                    .zip(kernel.sample_positions.iter())
                    .map(|(&seed, &pos)| {
                        crate::model_executor::layers::sampler_utils::sampling_uniform(
                            seed, pos, false,
                        ) as f32
                    })
                    .collect();
                let model = self
                    .model
                    .as_ref()
                    .ok_or_else(|| "load_model first".to_string())?;
                match model.try_sample_top_k_top_p_with_penalties(
                    &model_output.hidden_states,
                    total_q,
                    sel,
                    &kernel.logits.temperatures,
                    &kernel.logits.top_ps,
                    &kernel.logits.top_ks,
                    &suppress_eos_ids,
                    &uniforms,
                    sparse_penalties.as_ref(),
                )? {
                    Some(ids) => {
                        if ids.len() != sel.len() {
                            return Err(format!(
                                "device top-k/top-p sampling returned {} tokens for {} selected rows",
                                ids.len(),
                                sel.len()
                            ));
                        }
                        Some(ids)
                    }
                    None => None,
                }
            } else {
                None
            }
        };

        let (full_logits, mut sampled) = if let Some(token_ids) = device_sampled_ids {
            let num_rows = sel.len();
            let info = SampledInfo {
                bs: Some(num_rows),
                nextn: 1,
                is_verified_token: false,
                token_ids,
                token_logprobs: vec![0.0f32; num_rows],
                topk_tokens: crate::model_executor::layers::sampler::DraghaEngineTopkInfo {
                    topk: Some(0),
                    logps: None,
                    tokens: None,
                },
                sum_smaller_probs: None,
            };
            (None, info)
        } else {
            let (full_logits, selected_logits) = {
                let model = self
                    .model
                    .as_ref()
                    .ok_or_else(|| "load_model first".to_string())?;
                if needs_full_logits {
                    let logits = model.try_logits(&model_output.hidden_states, total_q)?;
                    let mut gathered = Vec::with_capacity(sel.len() * self.vocab_size);
                    for &row in sel {
                        gathered.extend_from_slice(
                            &logits[row * self.vocab_size..(row + 1) * self.vocab_size],
                        );
                    }
                    (Some(logits), gathered)
                } else if sel.is_empty() {
                    (None, Vec::new())
                } else {
                    (
                        None,
                        model.try_logits_selected(&model_output.hidden_states, total_q, sel)?,
                    )
                }
            };

            // Apply the structured-output bitmask to the selected logits rows before
            // any sampling math runs (`XGrammarUtils.apply_vocab_mask_by_step_inplace`).
            let mut selected_logits = selected_logits;
            if let Some(so) = so_mask.as_ref() {
                if !so.indices.is_empty() && !selected_logits.is_empty() {
                    let words = self.vocab_size.div_ceil(BITMASK_WORD_BITS);
                    crate::structure_output::mask::XGrammarUtils::apply_vocab_mask_by_step_inplace(
                        &mut selected_logits,
                        self.vocab_size,
                        &so.bitmask,
                        words,
                        &so.indices,
                        None,
                        0,
                    );
                }
            }

            let mut cursor = 0usize;
            let mut query_offset = 0usize;
            for seq in seq_metadata_list {
                let end = query_offset + seq.seqlen_q;
                let min_tokens = seq.sampling_params.min_tokens;
                let output_len = seq.seq_data.get_output_len() as i32;
                let suppress_eos =
                    !seq.sampling.ignore_eos && min_tokens > 0 && output_len < min_tokens;
                while cursor < sel.len() && sel[cursor] < end {
                    if suppress_eos {
                        let row_start = cursor * self.vocab_size;
                        let row_end = row_start + self.vocab_size;
                        if row_end <= selected_logits.len() {
                            crate::model_executor::layers::sampler::apply_eos_suppression(
                                &mut selected_logits[row_start..row_end],
                                seq.sampling.eos_id,
                            );
                        }
                    }
                    cursor += 1;
                }
                query_offset = end;
                if cursor >= sel.len() {
                    break;
                }
            }

            if let Some(penalties) = sparse_penalties.as_ref() {
                crate::model_executor::layers::sampler::apply_penalties_sparse_cpu(
                    &mut selected_logits,
                    self.vocab_size,
                    penalties,
                );
            }

            let kernel: SamplingKernelInputs = build_sampling_kernel_inputs(seq_metadata_list, sel);
            let sampled: SampledInfo = self.sampler.prefill_golden_gen(
                &selected_logits,
                sel.len(),
                &kernel,
                max_top_logprobs,
                None,
            );
            (full_logits, sampled)
        };
        sampled.is_verified_token = false;
        apply_think_budget_guard(seq_metadata_list, &mut sampled.token_ids);

        // ---- MTP draft verification (CPU reference) ----
        let (predict_tokens, verified) = match full_logits.as_deref() {
            Some(logits) if needs_draft_verify => {
                self.verify_drafts(seq_metadata_list, base, logits, &sampler_inputs, drafts)
            }
            _ => (drafts, SampledInfo::default()),
        };

        let mut output = SamplerOutput {
            sampled_token: sampled,
            predict_tokens,
            ..Default::default()
        };
        output.verified_tokens = verified;
        output.first_token_positions = sampler_inputs
            .decode
            .as_ref()
            .map(|d: &DecodeSamplingInputs| d.mtp_first_token_positions.clone());
        output.so_status = Some(match so_mask {
            // `_get_so_mask` returns the post-update ledger (promotions 1->2 and
            // aborts -1 included); without SO the ledger is unchanged.
            Some(so) => so.status,
            None => seq_metadata_list.iter().map(|s| s.so_status).collect(),
        });
        output.prompt_logprobs = match full_logits.as_deref() {
            Some(logits) if needs_prompt_logprobs => {
                self.compute_prompt_logprobs(seq_metadata_list, base, logits)
            }
            _ => None,
        };
        if self.nextn > 0 {
            output.sampled_token_ids_gpu = Some(output.sampled_token.token_ids.clone());
            output.predict_token_ids_gpu = output.predict_tokens.token_ids.clone();
            // Per-request accepted draft count, derived from the verified slot
            // layout (`-1` marks a rejection).
            let mut num_accepted = Vec::with_capacity(seq_metadata_list.len());
            let mut row = 0usize;
            for seq in seq_metadata_list {
                let mut count = 0i32;
                while count as usize + 1 < seq.seqlen_q
                    && output
                        .verified_tokens
                        .token_ids
                        .get(row)
                        .copied()
                        .unwrap_or(-1)
                        != -1
                {
                    count += 1;
                    row += 1;
                }
                row += 1; // skip the remaining draft slots and the target slot
                num_accepted.push(count);
            }
            output.num_accepted_tokens_gpu = Some(num_accepted);
            output.confidence_rates_gpu = output.predict_tokens.confidence_rates.clone();
        }
        Ok(output)
    }

    /// Greedy draft verification; returns `(predict_tokens, verified_tokens)`.
    fn verify_drafts(
        &self,
        seq_metadata_list: &[SequenceMetadata],
        base: &crate::model_executor::model_metadata_utils::InputMetadataV4,
        logits: &[f32],
        sampler_inputs: &SamplerInputs,
        drafts: MTPPredictInfo,
    ) -> (MTPPredictInfo, SampledInfo) {
        let Some(draft_rows) = drafts.token_ids.as_ref() else {
            return (drafts, SampledInfo::default());
        };
        if draft_rows.is_empty() || self.nextn <= 0 || base.is_prompt {
            return (drafts, SampledInfo::default());
        }
        // Flat `[total_q]` accepted ids: `seqlens_q - 1` draft slots per request
        // followed by the unused target slot, as `process_outputs` expects.
        let mut accepted = Vec::with_capacity(base.total_q);
        let mut accepted_per_req = Vec::with_capacity(seq_metadata_list.len());
        for (i, seq) in seq_metadata_list.iter().enumerate() {
            let mut accepted_i = 0i32;
            let draft_slots = seq.seqlen_q.saturating_sub(1);
            for k in 0..draft_slots {
                let draft = draft_rows
                    .get(i)
                    .and_then(|row| row.get(k))
                    .copied()
                    .unwrap_or(-1);
                let first_row = sampler_inputs.selected_token_indices[i];
                let row = first_row + k + 1;
                let ok = draft >= 0 && row < base.total_q && {
                    let target = &logits[row * self.vocab_size..(row + 1) * self.vocab_size];
                    !target.is_empty() && argmax(target) as i32 == draft
                };
                if ok {
                    accepted.push(draft);
                    accepted_i += 1;
                } else {
                    accepted.push(-1);
                }
            }
            // unused target slot of this request
            accepted.push(0);
            accepted_per_req.push(accepted_i);
        }
        let verified = SampledInfo {
            bs: Some(seq_metadata_list.len()),
            nextn: self.nextn.max(1) as usize,
            is_verified_token: true,
            token_ids: accepted,
            token_logprobs: Vec::new(),
            topk_tokens: Default::default(),
            sum_smaller_probs: None,
        };
        let _ = accepted_per_req;
        (drafts, verified)
    }

    /// Prompt logprobs for this prefill chunk of every request that asked for
    /// them, in prompt order.
    ///
    /// `update_prompt_logprobs` in C++ shifts the sampler output per request;
    /// the CPU port computes `log_softmax(logits[pos - 1])[token[pos]]` for the
    /// chunk positions after the first one. The last logits row of a non-final
    /// chunk also scores the next chunk's first prompt token (already known),
    /// so appending chunk rows in order yields exactly one score per prompt
    /// token after the first, across chunked prefill. Internal scoring is
    /// capped to prompt positions (`chunk_start`..`prompt_chunk_end`): on a
    /// decode-preemption recompute the chunk may span generated tokens, and
    /// those must never enter prompt scores. The boundary score below is
    /// already capped to the prompt.
    fn compute_prompt_logprobs(
        &self,
        seq_metadata_list: &[SequenceMetadata],
        base: &crate::model_executor::model_metadata_utils::InputMetadataV4,
        logits: &[f32],
    ) -> Option<Vec<Option<Vec<f32>>>> {
        let mut out: Vec<Option<Vec<f32>>> = Vec::with_capacity(seq_metadata_list.len());
        let mut any = false;
        let mut row_start = 0usize;
        for seq in seq_metadata_list {
            if !seq.sampling_params.prompt_logprobs || seq.seqlen_q == 0 {
                out.push(None);
                row_start += seq.seqlen_q;
                continue;
            }
            let prompt_len = seq.seq_data.get_prompt_len();
            let chunk_start = seq.chunk_start();
            let chunk_end = seq.seqlen_k;
            let internal_end = seq.prompt_chunk_end();
            let mut logprobs = Vec::with_capacity(seq.seqlen_q);
            let score_at = |logprobs: &mut Vec<f32>, prev_row: usize, token: i32| {
                let mut row =
                    logits[prev_row * self.vocab_size..(prev_row + 1) * self.vocab_size].to_vec();
                log_softmax_inplace(&mut row);
                logprobs.push(
                    row.get(token as usize)
                        .copied()
                        .unwrap_or(f32::NEG_INFINITY),
                );
            };
            for local in 1..seq.seqlen_q {
                // Absolute position of this query token. Positions at or
                // after `internal_end` are generated tokens (or past this
                // chunk) and are never scored as prompt tokens.
                if chunk_start + local >= internal_end {
                    break;
                }
                let token = base.input_ids[row_start + local];
                score_at(&mut logprobs, row_start + local - 1, token);
            }
            // Boundary score: on a non-final chunk the last logits row predicts
            // the first token of the next chunk. Emit it now so chunked prefill
            // accumulates scores for tokens 1..=seqlen_k in order.
            if chunk_end < prompt_len {
                if let Some(&token) = seq.seq_data.get_token_ids().get(chunk_end) {
                    score_at(&mut logprobs, row_start + seq.seqlen_q - 1, token);
                }
            }
            any = true;
            out.push(Some(logprobs));
            row_start += seq.seqlen_q;
        }
        if any {
            Some(out)
        } else {
            None
        }
    }

    /// Whether the loaded model backend has an active DFlash 2 block speculative drafter.
    pub fn has_dflash2(&self) -> bool {
        self.model.as_ref().is_some_and(|m| m.has_dflash2())
    }

    /// Block size of the active DFlash 2 drafter (`0` when inactive).
    pub fn dflash2_block_size(&self) -> usize {
        self.model.as_ref().map_or(0, |m| m.dflash2_block_size())
    }

    /// Reset the DFlash 2 KV ring metadata for `state_slot`.
    pub fn dflash2_reset_slot(&mut self, state_slot: usize) {
        if let Some(model) = self.model.as_mut() {
            model.dflash2_reset_slot(state_slot);
        }
    }

    /// Raw compute-stream handle of the active backend, if it exposes one.
    /// Used to order Pool B snapshot transfers without device-wide syncs.
    pub fn compute_stream_raw(&self) -> Option<*mut std::ffi::c_void> {
        self.model
            .as_ref()
            .and_then(|m| m.compute_stream_raw())
    }

    /// Drain deferred prefill work on the active backend, if any.
    pub fn sync_prefill_pending(&self) -> Result<(), String> {
        match self.model.as_ref() {
            Some(model) => model.sync_prefill_pending(),
            None => Ok(()),
        }
    }

    /// Snapshot the DFlash 2 KV ring for `state_slot` into host memory (for prefix caching).
    pub fn dflash2_snapshot_slot(
        &self,
        state_slot: usize,
    ) -> Result<Option<crate::model_executor::models::qwen4::dflash2::DFlash2RingSnapshot>, String>
    {
        match self.model.as_ref() {
            Some(model) => model.dflash2_snapshot_slot(state_slot),
            None => Ok(None),
        }
    }

    /// Restore a previously snapshotted DFlash 2 KV ring into `state_slot`.
    pub fn dflash2_restore_slot(
        &mut self,
        state_slot: usize,
        snap: &crate::model_executor::models::qwen4::dflash2::DFlash2RingSnapshot,
    ) -> Result<(), String> {
        match self.model.as_mut() {
            Some(model) => model.dflash2_restore_slot(state_slot, snap),
            None => Ok(()),
        }
    }

    /// Execute one DFlash 2 draft + target multi-token verify + exact Pool B commit step.
    ///
    /// Returns `(SamplerOutput, block_size)` formatted identically to the MTP
    /// flat verified-token layout expected by `Scheduler::process_outputs` and
    /// `build_request_outputs`.
    pub fn execute_dflash2_decode_step(
        &mut self,
        seq_metadata_list: &[SequenceMetadata],
        kv_caches: &GPUCacheInterface,
        eos_token_id: i32,
        max_model_len: i32,
    ) -> Result<(SamplerOutput, usize), String> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| "load_model first".to_string())?;
        let res = model.execute_dflash2_verify_step(
            kv_caches,
            seq_metadata_list,
            self.block_size,
            eos_token_id,
            max_model_len,
        )?;
        let batch = seq_metadata_list.len();
        let block_size = res.block_size.max(2);
        let num_draft = block_size - 1;
        if res.accepted_drafts.len() != batch || res.bonus_tokens.len() != batch {
            return Err(format!(
                "DFlash2 verify result size mismatch: batch={batch} accepted={} bonus={}",
                res.accepted_drafts.len(),
                res.bonus_tokens.len()
            ));
        }
        // Flat `[batch * block_size]` verified draft slots: accepted drafts,
        // `-1` rejection sentinels up to `block_size - 1`, then `0` for the
        // trailing bonus slot (matching `Scheduler::process_outputs`).
        let mut accepted_flat = Vec::with_capacity(batch * block_size);
        let mut num_verified = Vec::with_capacity(batch);
        for i in 0..batch {
            let acc = &res.accepted_drafts[i];
            let acc_len = acc.len().min(num_draft);
            accepted_flat.extend_from_slice(&acc[..acc_len]);
            for _ in acc_len..num_draft {
                accepted_flat.push(-1);
            }
            accepted_flat.push(0);
            num_verified.push((acc_len + 1) as i64);
        }
        let sampled = SampledInfo {
            bs: Some(batch),
            nextn: num_draft,
            is_verified_token: false,
            token_ids: res.bonus_tokens,
            token_logprobs: vec![0.0; batch],
            topk_tokens: Default::default(),
            sum_smaller_probs: None,
        };
        let verified = SampledInfo {
            bs: Some(batch),
            nextn: num_draft,
            is_verified_token: true,
            token_ids: accepted_flat,
            token_logprobs: Vec::new(),
            topk_tokens: Default::default(),
            sum_smaller_probs: None,
        };
        let mut output = SamplerOutput {
            sampled_token: sampled,
            predict_tokens: MTPPredictInfo::default(),
            ..Default::default()
        };
        output.verified_tokens = verified;
        output.so_status = Some(seq_metadata_list.iter().map(|s| s.so_status).collect());
        output.num_generated_tokens = Some(vec![block_size as i64; batch]);
        output.num_verified_tokens = Some(num_verified);
        Ok((output, block_size))
    }

    /// Whether the loaded model backend has an active checkpoint-bundled native Qwen4 MTP drafter.
    pub fn has_native_mtp(&self) -> bool {
        self.model.as_ref().is_some_and(|m| m.has_native_mtp())
    }

    /// Configured speculative draft steps (`K`, e.g. `2`) for the active native MTP drafter (`0` when inactive).
    pub fn native_mtp_spec_steps(&self) -> usize {
        self.model.as_ref().map_or(0, |m| m.native_mtp_spec_steps())
    }

    /// Reset native MTP per-slot state for `state_slot`.
    pub fn native_mtp_reset_slot(&mut self, state_slot: usize) {
        if let Some(model) = self.model.as_mut() {
            model.native_mtp_reset_slot(state_slot);
        }
    }

    /// Snapshot native MTP per-slot pre-final-mixer `multi_hidden` (`[8192]` BF16) for prefix caching.
    pub fn native_mtp_snapshot_slot(&self, state_slot: usize) -> Result<Option<Vec<u8>>, String> {
        match self.model.as_ref() {
            Some(model) => model.native_mtp_snapshot_slot(state_slot),
            None => Ok(None),
        }
    }

    /// Restore a previously snapshotted native MTP `multi_hidden` (`[8192]` BF16) into `state_slot`.
    pub fn native_mtp_restore_slot(
        &mut self,
        state_slot: usize,
        hidden_bytes: &[u8],
    ) -> Result<(), String> {
        match self.model.as_mut() {
            Some(model) => model.native_mtp_restore_slot(state_slot, hidden_bytes),
            None => Ok(()),
        }
    }

    /// Async GPU-to-GPU snapshot of native MTP `slot_last_hidden[state_slot]` into `snap_slot`.
    pub fn native_mtp_snapshot_slot_to_gpu(
        &mut self,
        state_slot: usize,
        snap_slot: usize,
    ) -> Result<bool, String> {
        match self.model.as_mut() {
            Some(model) => model.native_mtp_snapshot_slot_to_gpu(state_slot, snap_slot),
            None => Ok(false),
        }
    }

    /// Async GPU-to-GPU restore of native MTP `slot_last_hidden[state_slot]` from `snap_slot`.
    pub fn native_mtp_restore_slot_from_gpu(
        &mut self,
        state_slot: usize,
        snap_slot: usize,
    ) -> Result<bool, String> {
        match self.model.as_mut() {
            Some(model) => model.native_mtp_restore_slot_from_gpu(state_slot, snap_slot),
            None => Ok(false),
        }
    }

    /// Execute one native Qwen4 MTP-K draft + target multi-token verify + exact commit/rollback step.
    ///
    /// Returns `(SamplerOutput, block_size)` formatted identically to `execute_dflash2_decode_step`
    /// with `block_size = spec_steps + 1`, matching the flat verified-token layout expected by
    /// `Scheduler::process_outputs` and `build_request_outputs`.
    pub fn execute_native_mtp_decode_step(
        &mut self,
        seq_metadata_list: &[SequenceMetadata],
        kv_caches: &GPUCacheInterface,
        eos_token_id: i32,
        max_model_len: i32,
    ) -> Result<(SamplerOutput, usize), String> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| "load_model first".to_string())?;
        let res = model.execute_native_mtp_step(
            kv_caches,
            seq_metadata_list,
            self.block_size,
            eos_token_id,
            max_model_len,
        )?;
        let batch = seq_metadata_list.len();
        let num_draft = res.spec_steps.max(1);
        let block_size = num_draft + 1;
        if res.accepted_drafts.len() != batch || res.bonus_tokens.len() != batch {
            return Err(format!(
                "Native MTP verify result size mismatch: batch={batch} accepted={} bonus={}",
                res.accepted_drafts.len(),
                res.bonus_tokens.len()
            ));
        }
        let mut accepted_flat = Vec::with_capacity(batch * block_size);
        let mut num_verified = Vec::with_capacity(batch);
        for i in 0..batch {
            let acc = &res.accepted_drafts[i];
            let acc_len = acc.len().min(num_draft);
            accepted_flat.extend_from_slice(&acc[..acc_len]);
            for _ in acc_len..num_draft {
                accepted_flat.push(-1);
            }
            accepted_flat.push(0);
            num_verified.push((acc_len + 1) as i64);
        }
        let sampled = SampledInfo {
            bs: Some(batch),
            nextn: num_draft,
            is_verified_token: false,
            token_ids: res.bonus_tokens,
            token_logprobs: vec![0.0; batch],
            topk_tokens: Default::default(),
            sum_smaller_probs: None,
        };
        let verified = SampledInfo {
            bs: Some(batch),
            nextn: num_draft,
            is_verified_token: true,
            token_ids: accepted_flat,
            token_logprobs: Vec::new(),
            topk_tokens: Default::default(),
            sum_smaller_probs: None,
        };
        let mut output = SamplerOutput {
            sampled_token: sampled,
            predict_tokens: MTPPredictInfo::default(),
            ..Default::default()
        };
        output.verified_tokens = verified;
        output.so_status = Some(seq_metadata_list.iter().map(|s| s.so_status).collect());
        output.num_generated_tokens = Some(vec![block_size as i64; batch]);
        output.num_verified_tokens = Some(num_verified);
        Ok((output, block_size))
    }

    /// `post_process`.
    pub fn post_process(
        &mut self,
        seq_metadata_list: &[SequenceMetadata],
        sampler_output: &SamplerOutput,
        is_prompt: bool,
    ) {
        // `sampler_output.post_funcs` are deferred device callbacks; there are
        // none in the CPU port.
        let _ = (&sampler_output.post_funcs, seq_metadata_list);
        if self.is_driver_worker && is_prompt {
            // `update_prompt_logprobs` is applied in `execute_sample` above.
        }
    }

    /// `_placeholder_seq_metadata`.
    pub fn _placeholder_seq_metadata(&self, is_prompt: bool) -> SequenceMetadata {
        let nextn_pad_token_id = get_nextn_pad_token_ids(self.vocab_size);
        SequenceMetadata {
            request_id: PLACEHOLDER_REQUEST_ID.to_string(),
            seq_id: 0,
            is_placeholder: true,
            seq_data: SequenceData::new(vec![0]),
            compressed_seq_data: SequenceData::new(vec![0]),
            prompt_tokens: None,
            multi_modal_data: None,
            sampling_params: SamplingParams::builder()
                .temperature(0.0)
                .build()
                .expect("greedy params"),
            sampling: SamplingParams::builder()
                .temperature(0.0)
                .build()
                .expect("greedy params")
                .sampling_scalars(),
            is_prompt,
            block_table: vec![0],
            seqlen_q: 1,
            seqlen_k: 1,
            golden_token: None,
            swa_valid_start: 0,
            // Reserve state slot 0 for sacrificial placeholder/padding, matching `block_table: vec![0]`.
            state_id: 0,
            last_output_token: 0,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            // `last_next_n_token`: pad drafts for a decode placeholder.
            mtp_draft_tokens: if is_prompt {
                Vec::new()
            } else {
                nextn_pad_token_id
            },
            so_status: 0,
            so_matcher: None,
            prompt_logprobs: None,
        }
    }

    /// `_build_prompt_profile_seq_lens`.
    pub fn _build_prompt_profile_seq_lens(
        &self,
        max_num_seqs: usize,
        max_num_batched_tokens: usize,
    ) -> (Vec<usize>, Vec<usize>) {
        let max_num_seqs = max_num_seqs.max(1);
        let mut profile_seq_lens_q = Vec::with_capacity(max_num_seqs);
        for seq_id in 0..max_num_seqs {
            profile_seq_lens_q.push(
                max_num_batched_tokens / max_num_seqs
                    + usize::from(seq_id < max_num_batched_tokens % max_num_seqs),
            );
        }
        let mut profile_seq_lens_k = profile_seq_lens_q.clone();
        let runtime_max_model_len = self.model_config.runtime_max_model_len.max(0) as usize;
        assert!(
            profile_seq_lens_q
                .iter()
                .all(|&len| len <= runtime_max_model_len),
            "profile seqlen_q exceeds runtime_max_model_len"
        );
        profile_seq_lens_k[0] = runtime_max_model_len;
        let min_profile_sum_seqlen_k: usize = profile_seq_lens_k.iter().sum();
        let max_profile_sum_seqlen_k = max_num_seqs * runtime_max_model_len;
        let limit = Envs::dragha_engine_prefill_max_sum_seqlen_k().max(0) as usize;
        let target = limit
            .max(min_profile_sum_seqlen_k)
            .min(max_profile_sum_seqlen_k);
        if target != limit {
            eprintln!("Clamped prefill profile sum-K: {limit} -> {target}");
        }
        let mut remaining_k = target - min_profile_sum_seqlen_k;
        for seq_id in 1..max_num_seqs {
            let remaining_seqs = max_num_seqs - seq_id;
            let extra_k = remaining_k
                .div_ceil(remaining_seqs)
                .min(runtime_max_model_len - profile_seq_lens_k[seq_id]);
            profile_seq_lens_k[seq_id] += extra_k;
            remaining_k -= extra_k;
        }
        assert_eq!(remaining_k, 0, "profile sum-K target not reached");
        assert_eq!(
            profile_seq_lens_k.iter().sum::<usize>(),
            target,
            "profile sum-K mismatch"
        );
        (profile_seq_lens_q, profile_seq_lens_k)
    }

    /// `profile_run`.
    ///
    /// The CPU port builds the same dummy batch and runs one full step through
    /// a temporary cache engine. FIXME(gpu): no memory probing / `mem_get_info`.
    pub fn profile_run(&mut self) -> Result<(), String> {
        self.profile_run_inner(None)
    }

    /// `profile_run` bound to an explicit CUDA device ordinal for `load_format=cuda`.
    pub fn profile_run_on_device(&mut self, device_id: i32) -> Result<(), String> {
        self.profile_run_inner(Some(device_id))
    }

    fn profile_run_inner(&mut self, device_id: Option<i32>) -> Result<(), String> {
        let max_num_seqs = self.scheduler_config.max_num_seqs.max(0) as usize;
        let max_num_batched_tokens = self.scheduler_config.max_num_batched_tokens.max(0) as usize;
        let is_prompt =
            self.parallel_config.engine_type != crate::engine::engine_type::EngineType::Completion;

        let (profile_seq_lens_q, profile_seq_lens_k) = if is_prompt {
            self._build_prompt_profile_seq_lens(max_num_seqs, max_num_batched_tokens)
        } else {
            (Vec::new(), Vec::new())
        };

        let num_state_slots = crate::worker::cache_engine::get_num_state_slots(max_num_seqs);
        let mut seqs = Vec::with_capacity(max_num_seqs);
        let mut num_blocks = 0usize;
        for seq_id in 0..max_num_seqs {
            let (seq_len_q, seq_len_k, seq_data_len) = if !is_prompt {
                let q = 1 + self.nextn.max(0) as usize;
                (q, q, q)
            } else {
                let q = profile_seq_lens_q[seq_id];
                let k = profile_seq_lens_k[seq_id];
                (q, k, k)
            };
            let prompt_ids: Vec<i32> = (0..seq_data_len)
                .map(|i| ((seq_id * 7919 + i) % self.vocab_size.max(1)) as i32)
                .collect();
            let num_seq_blocks = seq_len_k.div_ceil(self.block_size.max(1));
            let block_table = (num_blocks..num_blocks + num_seq_blocks).collect::<Vec<_>>();
            let params = SamplingParams::builder()
                .top_p(0.99)
                .top_logprobs(20)
                .build()
                .expect("profile params");
            seqs.push(SequenceMetadata {
                request_id: seq_id.to_string(),
                seq_id: seq_id as i64,
                is_placeholder: false,
                seq_data: SequenceData::new(prompt_ids.clone()),
                compressed_seq_data: SequenceData::new(prompt_ids),
                prompt_tokens: None,
                block_table,
                multi_modal_data: None,
                sampling: params.sampling_scalars(),
                sampling_params: params,
                is_prompt,
                seqlen_q: seq_len_q,
                seqlen_k: seq_len_k,
                golden_token: None,
                swa_valid_start: 0,
                state_id: (seq_id % num_state_slots.max(1)) as i64,
                last_output_token: 0,
                mtp_info_read_slot: 0,
                // Profile-run sequences need distinct writable slots.
                mtp_info_write_slot: seq_id + 1,
                mtp_accepted_tokens: Vec::new(),
                mtp_draft_tokens: Vec::new(),
                so_status: 0,
                so_matcher: None,
                prompt_logprobs: None,
            });
            num_blocks += num_seq_blocks;
        }

        let mut cache_config =
            crate::engine::arg_utils::CacheConfig::new(self.block_size.max(1) as i64, 0.9, 0)
                .expect("profile cache config");
        if self.model_config.load_format == "cuda" {
            #[cfg(feature = "cuda")]
            {
                let total_q_blocks: usize = seqs
                    .iter()
                    .map(|s| s.seqlen_q.div_ceil(self.block_size.max(1)))
                    .sum();
                let min_pool_blocks = total_q_blocks.max(256);
                let pool_blocks = if num_blocks > min_pool_blocks {
                    for seq in &mut seqs {
                        for b in &mut seq.block_table {
                            *b %= min_pool_blocks;
                        }
                    }
                    min_pool_blocks
                } else {
                    num_blocks.max(1)
                };
                let gpt = crate::config::cache_gpt_cfg_with_mtp(
                    &self.model_cfg,
                    self.has_native_mtp(),
                );
                let mut engine = crate::worker::cache_engine::CacheEngine::new(
                    &mut cache_config,
                    &gpt,
                    max_num_seqs,
                    false,
                    Some(pool_blocks),
                )?;
                if crate::environ::Envs::dragha_engine_kv_elastic_growth() {
                    let block_size = self.block_size.max(1);
                    let block_bytes =
                        crate::worker::cache_engine::CacheEngine::get_block_shape(&gpt, block_size)?;
                    let total_bytes = pool_blocks
                        .checked_mul(block_bytes)
                        .ok_or("profile elastic KV byte size overflows usize")?;
                    engine.elastic_plan = Some(crate::worker::worker::ElasticKvPlan {
                        logical_blocks: pool_blocks,
                        initial_blocks: pool_blocks,
                        grow_chunk_blocks: pool_blocks,
                        grow_chunk_bytes: total_bytes,
                        budget_blocks: pool_blocks,
                        block_bytes,
                        max_model_len_tokens: pool_blocks.saturating_mul(block_size),
                    });
                }
                let dev = device_id.unwrap_or(self.parallel_config.engine_rank.max(0) as i32);
                engine.allocate_cuda_cache(&mut cache_config, &gpt, dev)?;
                return self.execute_model_profile_run(&seqs, &engine.gpu_cache);
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = device_id;
                return Err("load_format=cuda requires --features cuda".into());
            }
        }
        let _ = device_id;
        let engine = crate::worker::cache_engine::CacheEngine::new(
            &mut cache_config,
            &self.model_cfg,
            max_num_seqs,
            true,
            Some(num_blocks.max(1)),
        )?;
        self.execute_model_profile_run(&seqs, &engine.gpu_cache)
    }

    /// `capture_model`.
    pub fn capture_model(&mut self, kv_caches: &GPUCacheInterface) {
        if let Err(err) = self.try_capture_model(kv_caches) {
            crate::logger::print_error_line(&format!("capture_model failed: {err}"));
        }
    }

    /// Fallible `capture_model` supporting real CUDA Graph capture for `load_format="cuda"`.
    pub fn try_capture_model(&mut self, kv_caches: &GPUCacheInterface) -> Result<(), String> {
        if !self.use_cuda_graph || !CudaGraphRunner::is_enabled() {
            return Ok(());
        }
        let padding = self._placeholder_seq_metadata(false);
        let max_num_blocks = self.max_num_blocks;
        let block_size = self.block_size;
        let window_size = self.window_size;
        let swa_block_size = self.swa_block_size;
        let metadata = self.metadata().clone();
        #[allow(unused_mut)]
        let mut prepare = move |seqs: &[SequenceMetadata]| {
            metadata.prepare_inputmetadata_dict(
                block_size,
                seqs,
                max_num_blocks,
                window_size,
                swa_block_size,
            )
        };
        #[cfg(feature = "cuda")]
        if self.model_config.load_format == "cuda" {
            let mut runner = self
                .cuda_graph_runner
                .take()
                .ok_or_else(|| "CUDA graph runner not initialized".to_string())?;
            let model = self
                .model
                .as_mut()
                .ok_or_else(|| "load_model first".to_string())?;
            let res = model.try_capture_cuda_graphs(
                &mut runner,
                kv_caches,
                max_num_blocks,
                padding.clone(),
                &mut prepare,
            );
            self.cuda_graph_runner = Some(runner);
            let captured = res?;
            if !captured {
                self.use_cuda_graph = false;
            }
            return Ok(());
        }
        let _ = kv_caches;
        let allocate = |max: usize| CausalLMForwardOutput::new(vec![0.0; max * 1], 1);
        self.cuda_graph_runner
            .as_mut()
            .expect("use_cuda_graph")
            .capture(allocate, prepare, padding);
        Ok(())
    }

    /// `profile_decode_perf`: cached curve lookup only.
    /// FIXME(gpu): the actual per-batch-size timing loop needs a GPU.
    pub fn profile_decode_perf(&self) -> Vec<(i64, f64)> {
        if !self.use_cuda_graph {
            return Vec::new();
        }
        let Some(runner) = self.cuda_graph_runner.as_ref() else {
            return Vec::new();
        };
        let batch_sizes = runner.batch_sizes.iter().map(|&b| b as i64).collect();
        let cache = crate::worker::decode_perf_cache::DecodePerfCache::new(
            &self.model_config.model,
            &crate::worker::decode_perf_cache::ParallelConfig {
                data_parallel_size: self.parallel_config.data_parallel_size,
                context_parallel_size: self.parallel_config.context_parallel_size,
                expert_parallel_size: self.parallel_config.expert_parallel_size,
            },
            batch_sizes,
            0,
        );
        cache.load_decode_perf_cache().unwrap_or_default()
    }

}

/// Thinking budget guard (`--answer-room`): once a decode sequence reaches
/// `think_budget_tokens` generated tokens without having emitted
/// `close_think_token_id`, force the sampled token to `close_think_token_id`.
/// Runs after sampling so `device_greedy_eligible` stays unchanged with zero
/// overhead on normal tokens.
fn apply_think_budget_guard(seq_metadata_list: &[SequenceMetadata], token_ids: &mut [i32]) {
    if token_ids.len() != seq_metadata_list.len() {
        return;
    }
    for (i, seq_meta) in seq_metadata_list.iter().enumerate() {
        if seq_meta.is_prompt {
            continue;
        }
        if let (Some(budget), Some(close_id)) = (
            seq_meta.sampling_params.think_budget_tokens,
            seq_meta.sampling_params.close_think_token_id,
        ) {
            if budget > 0 {
                let out_ids = seq_meta.seq_data.get_output_token_ids();
                if (out_ids.len() as i32) >= budget && !out_ids.contains(&close_id) {
                    token_ids[i] = close_id;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::arg_utils::get_runtime_max_model_len;
    use crate::engine::engine_type::EngineType;
    use crate::model_executor::model_metadata_utils::test_support;

    fn runner(max_num_seqs: i32, max_num_batched_tokens: i32) -> ModelRunner {
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        crate::environ::Envs::refresh_cache();
        let cfg = test_support::swa_cfg(64, 1, 4);
        let model_config = ModelConfig::new(
            "cpu-ref",
            "cpu-ref",
            false,
            "dummy",
            0,
            max_num_seqs as i64,
            None,
            None,
            Some(64),
            Some(max_num_batched_tokens as i64),
            0,
            "cpu-ref",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens,
            max_num_seqs,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut runner = ModelRunner::new(model_config, cfg, parallel, scheduler, true, 4);
        runner.load_model(true).unwrap();
        runner
    }

    #[test]
    fn load_model_sets_swa_and_block_budget() {
        let r = runner(4, 64);
        assert_eq!(r.window_size, 4);
        // window_size + DRAGHAENGINE_MAX_BACKTRACKING_TOKENS (Python formula);
        // read the env snapshot here because other tests may mutate it.
        let cfg = crate::worker::cache_engine::kvstore_swa_config();
        assert_eq!(
            r.swa_block_size as usize,
            crate::worker::cache_engine::get_inference_swa_block_size(4, &cfg).max(0) as usize
        );
        assert_eq!(r.vocab_size, 64);
        assert_eq!(r.max_num_blocks, 64);
        assert!(r.model.is_some());
    }

    #[test]
    fn prompt_profile_lens_respect_limit() {
        let _guard = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_PREFILL_MAX_SUM_SEQLEN_K",
            "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
        ]);
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "0");
        std::env::remove_var("DRAGHAENGINE_PREFILL_MAX_SUM_SEQLEN_K");
        crate::environ::Envs::refresh_cache();
        let runtime_len = get_runtime_max_model_len(64).max(0) as usize;
        assert_eq!(runtime_len, 64);
        let r = runner(4, 64);
        let (q, k) = r._build_prompt_profile_seq_lens(4, 32);
        assert_eq!(q, vec![8, 8, 8, 8]);
        assert_eq!(k[0], runtime_len);
        // Default DRAGHAENGINE_PREFILL_MAX_SUM_SEQLEN_K (2 << 20) clamps to max_profile_sum_seqlen_k = 4 * 64 = 256.
        assert_eq!(k.iter().sum::<usize>(), 4 * runtime_len);

        std::env::set_var("DRAGHAENGINE_PREFILL_MAX_SUM_SEQLEN_K", "96");
        crate::environ::Envs::refresh_cache();
        let (_, k) = r._build_prompt_profile_seq_lens(4, 32);
        assert_eq!(k.iter().sum::<usize>(), 96);
    }

    #[test]
    fn prompt_logprobs_cap_generated_tokens_on_recompute() {
        let r = runner(4, 64);
        let vocab = r.vocab_size;
        let make_meta =
            |prompt: Vec<i32>, generated: Vec<i32>, seqlen_q: usize, seqlen_k: usize| {
                let mut seq_data = SequenceData::new(prompt);
                for token in generated {
                    seq_data.append_token_id(token);
                }
                let params = SamplingParams::builder()
                    .prompt_logprobs(true)
                    .build()
                    .unwrap();
                SequenceMetadata {
                    request_id: "score".into(),
                    seq_id: 0,
                    is_placeholder: false,
                    seq_data,
                    compressed_seq_data: SequenceData::default(),
                    prompt_tokens: None,
                    block_table: vec![1],
                    multi_modal_data: None,
                    sampling: params.sampling_scalars(),
                    sampling_params: params,
                    is_prompt: true,
                    seqlen_q,
                    seqlen_k,
                    golden_token: None,
                    swa_valid_start: 0,
                    state_id: 0,
                    last_output_token: -1,
                    mtp_info_read_slot: 0,
                    mtp_info_write_slot: 0,
                    mtp_accepted_tokens: Vec::new(),
                    mtp_draft_tokens: Vec::new(),
                    so_status: 0,
                    so_matcher: None,
                    prompt_logprobs: None,
                }
            };
        let uniform = |scores: &[f32]| {
            let expected = -(vocab as f32).ln();
            assert!(scores
                .iter()
                .all(|s| (s - expected).abs() < 1e-5));
        };
        let run = |meta: &SequenceMetadata, input_ids: Vec<i32>| {
            let base = crate::model_executor::model_metadata_utils::InputMetadataV4 {
                input_ids,
                ..Default::default()
            };
            let logits = vec![0.0f32; meta.seqlen_q * vocab];
            let out = r.compute_prompt_logprobs(std::slice::from_ref(meta), &base, &logits);
            out.expect("prompt-logprob rows")[0]
                .clone()
                .expect("scoring request row")
        };

        // Valid prompt-only prefill is unchanged: tokens 1..5 scored.
        let scores = run(
            &make_meta(vec![10, 11, 12, 13, 14], Vec::new(), 5, 5),
            vec![10, 11, 12, 13, 14],
        );
        assert_eq!(scores.len(), 4);
        uniform(&scores);

        // Non-final chunk keeps its boundary score: internal token 1 plus
        // boundary token 2.
        let scores = run(
            &make_meta(vec![10, 11, 12, 13, 14], Vec::new(), 2, 2),
            vec![10, 11],
        );
        assert_eq!(scores.len(), 2);

        // Decode-preemption recompute: one chunk spans prompt + generated
        // tokens. Only prompt tokens 1..5 are scored; generated tokens
        // (positions 5..8) never enter the scores.
        let scores = run(
            &make_meta(vec![10, 11, 12, 13, 14], vec![20, 21, 22], 8, 8),
            vec![10, 11, 12, 13, 14, 20, 21, 22],
        );
        assert_eq!(scores.len(), 4);
        uniform(&scores);

        // Chunk crossing the prompt boundary scores only the prompt token
        // inside it (position 4); the previous chunk boundary scored
        // position 3.
        let scores = run(
            &make_meta(vec![10, 11, 12, 13, 14], vec![20, 21, 22], 5, 8),
            vec![13, 14, 20, 21, 22],
        );
        assert_eq!(scores.len(), 1);

        // Chunk lying entirely in generated tokens scores nothing.
        let scores = run(
            &make_meta(vec![10, 11, 12, 13, 14], vec![20, 21, 22], 3, 8),
            vec![20, 21, 22],
        );
        assert!(scores.is_empty());
    }

    #[test]
    fn sampler_inputs_and_forward_shapes() {
        let mut r = runner(4, 64);
        let seqs = vec![SequenceMetadata {
            request_id: "0".into(),
            seq_id: 0,
            is_placeholder: false,
            seq_data: SequenceData::new(vec![1, 2, 3, 4]),
            compressed_seq_data: SequenceData::new(vec![1, 2, 3, 4]),
            prompt_tokens: None,
            block_table: vec![1],
            multi_modal_data: None,
            sampling_params: SamplingParams::new(),
            sampling: SamplingParams::new().sampling_scalars(),
            is_prompt: true,
            seqlen_q: 4,
            seqlen_k: 4,
            golden_token: None,
            swa_valid_start: 0,
            state_id: 0,
            last_output_token: -1,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            mtp_draft_tokens: Vec::new(),
            so_status: 0,
            so_matcher: None,
            prompt_logprobs: None,
        }];
        let engine = crate::worker::cache_engine::CacheEngine::new(
            &mut crate::engine::arg_utils::CacheConfig::new(4, 0.9, 0).unwrap(),
            &r.model_cfg.clone(),
            4,
            true,
            Some(4),
        )
        .unwrap();
        let main = r
            .execute_main_model(&seqs, &engine.gpu_cache, None)
            .unwrap();
        assert_eq!(main.input_metadata.as_v4().total_q, 4);
        assert_eq!(main.model_output.num_tokens, 4);
        let out = r
            .execute_sample(
                &seqs,
                &main.input_metadata,
                &main.model_output,
                &engine.gpu_cache,
            )
            .unwrap();
        assert_eq!(out.token_ids().len(), 1);
        assert!(out.accepted_token_ids().is_none());
        assert_eq!(out.first_token_positions, None);

        struct FailingForward(Box<dyn ModelBackend>);

        impl ModelBackend for FailingForward {
            fn metadata(&self) -> &crate::model_executor::model_metadata_utils::ModelMetadata {
                self.0.metadata()
            }

            fn cfg(&self) -> &crate::AttrDict {
                self.0.cfg()
            }

            fn forward(
                &mut self,
                _: &GPUCacheInterface,
                _: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> CausalLMForwardOutput {
                panic!("runner must use fallible forward")
            }

            fn try_forward(
                &mut self,
                _: &GPUCacheInterface,
                _: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> Result<CausalLMForwardOutput, String> {
                Err("checkpoint forward failed".into())
            }

            fn logits(&self, _: &[f32], _: usize) -> Vec<f32> {
                panic!("failed forward must not reach sampling")
            }

            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.0.allocate_output(max_batch_size)
            }
        }

        r.model = Some(Box::new(FailingForward(r.model.take().unwrap())));
        let result = r.execute_model_profile_run(&seqs, &engine.gpu_cache);
        assert_eq!(result.unwrap_err(), "checkpoint forward failed");
    }

    #[test]
    fn execute_sample_uses_device_greedy_fast_path_and_propagates_errors() {
        let mut r = runner(4, 64);
        let greedy_params = SamplingParams::builder().temperature(0.0).build().unwrap();
        let seqs = vec![SequenceMetadata {
            request_id: "g0".into(),
            seq_id: 0,
            is_placeholder: false,
            seq_data: SequenceData::new(vec![1, 2, 3, 4]),
            compressed_seq_data: SequenceData::new(vec![1, 2, 3, 4]),
            prompt_tokens: None,
            block_table: vec![1],
            multi_modal_data: None,
            sampling_params: greedy_params.clone(),
            sampling: greedy_params.sampling_scalars(),
            is_prompt: true,
            seqlen_q: 4,
            seqlen_k: 4,
            golden_token: None,
            swa_valid_start: 0,
            state_id: 0,
            last_output_token: -1,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            mtp_draft_tokens: Vec::new(),
            so_status: 0,
            so_matcher: None,
            prompt_logprobs: None,
        }];
        let engine = crate::worker::cache_engine::CacheEngine::new(
            &mut crate::engine::arg_utils::CacheConfig::new(4, 0.9, 0).unwrap(),
            &r.model_cfg.clone(),
            4,
            true,
            Some(4),
        )
        .unwrap();
        let main = r
            .execute_main_model(&seqs, &engine.gpu_cache, None)
            .unwrap();

        struct DeviceGreedyStub {
            inner: Box<dyn ModelBackend>,
            fail_greedy: bool,
            fail_logits: bool,
            greedy_calls: std::cell::Cell<usize>,
        }

        impl ModelBackend for DeviceGreedyStub {
            fn metadata(&self) -> &crate::model_executor::model_metadata_utils::ModelMetadata {
                self.inner.metadata()
            }
            fn cfg(&self) -> &crate::AttrDict {
                self.inner.cfg()
            }
            fn forward(
                &mut self,
                c: &GPUCacheInterface,
                m: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> CausalLMForwardOutput {
                self.inner.forward(c, m)
            }
            fn logits(&self, _: &[f32], _: usize) -> Vec<f32> {
                panic!("device greedy path should not call infallible logits")
            }
            fn try_logits(&self, hidden: &[f32], n: usize) -> Result<Vec<f32>, String> {
                if self.fail_logits {
                    Err("device lm_head failed".into())
                } else {
                    Ok(self.inner.logits(hidden, n))
                }
            }
            fn try_sample_greedy(
                &self,
                _hidden: &[f32],
                total_q: usize,
                selected: &[usize],
            ) -> Result<Option<Vec<i32>>, String> {
                self.greedy_calls.set(self.greedy_calls.get() + 1);
                if self.fail_greedy {
                    Err(format!("device greedy argmax failed at total_q={total_q}"))
                } else {
                    Ok(Some(selected.iter().map(|&r| (r as i32) + 7).collect()))
                }
            }
            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.inner.allocate_output(max_batch_size)
            }
        }

        let base_model = r.model.take().unwrap();
        r.model = Some(Box::new(DeviceGreedyStub {
            inner: base_model,
            fail_greedy: false,
            fail_logits: false,
            greedy_calls: std::cell::Cell::new(0),
        }));
        let out = r
            .execute_sample(
                &seqs,
                &main.input_metadata,
                &main.model_output,
                &engine.gpu_cache,
            )
            .unwrap();
        assert_eq!(out.token_ids(), &[10]);

        // Fail-closed propagation on device greedy error.
        let mut s_fail = seqs.clone();
        r.model = Some(Box::new(DeviceGreedyStub {
            inner: crate::model_executor::model_loader::get_model(
                &r.model_config,
                &r.model_cfg,
                true,
            )
            .unwrap(),
            fail_greedy: true,
            fail_logits: false,
            greedy_calls: std::cell::Cell::new(0),
        }));
        let err = r
            .execute_sample(
                &s_fail,
                &main.input_metadata,
                &main.model_output,
                &engine.gpu_cache,
            )
            .unwrap_err();
        assert!(err.contains("device greedy argmax failed"), "{err}");

        // Fail-closed propagation on non-greedy try_logits error.
        s_fail[0].sampling_params = SamplingParams::builder().temperature(0.8).build().unwrap();
        s_fail[0].sampling = s_fail[0].sampling_params.sampling_scalars();
        r.model = Some(Box::new(DeviceGreedyStub {
            inner: crate::model_executor::model_loader::get_model(
                &r.model_config,
                &r.model_cfg,
                true,
            )
            .unwrap(),
            fail_greedy: false,
            fail_logits: true,
            greedy_calls: std::cell::Cell::new(0),
        }));
        let err = r
            .execute_sample(
                &s_fail,
                &main.input_metadata,
                &main.model_output,
                &engine.gpu_cache,
            )
            .unwrap_err();
        assert_eq!(err, "device lm_head failed");
    }

    #[test]
    fn execute_main_model_and_sample_support_zero_d2h_serving_backend() {
        let mut r = runner(4, 64);
        let top_p_params = SamplingParams::builder()
            .temperature(0.8)
            .top_p(0.9)
            .build()
            .unwrap();
        let seqs = vec![SequenceMetadata {
            request_id: "z0".into(),
            seq_id: 0,
            is_placeholder: false,
            seq_data: SequenceData::new(vec![1, 2, 3, 4]),
            compressed_seq_data: SequenceData::new(vec![1, 2, 3, 4]),
            prompt_tokens: None,
            block_table: vec![1],
            multi_modal_data: None,
            sampling_params: top_p_params.clone(),
            sampling: top_p_params.sampling_scalars(),
            is_prompt: true,
            seqlen_q: 4,
            seqlen_k: 4,
            golden_token: None,
            swa_valid_start: 0,
            state_id: 0,
            last_output_token: -1,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            mtp_draft_tokens: Vec::new(),
            so_status: 0,
            so_matcher: None,
            prompt_logprobs: None,
        }];
        let engine = crate::worker::cache_engine::CacheEngine::new(
            &mut crate::engine::arg_utils::CacheConfig::new(4, 0.9, 0).unwrap(),
            &r.model_cfg.clone(),
            4,
            true,
            Some(4),
        )
        .unwrap();

        struct ZeroD2hStub {
            inner: Box<dyn ModelBackend>,
            cached_hidden: std::cell::RefCell<Option<CausalLMForwardOutput>>,
            selected_calls: std::cell::Cell<usize>,
        }

        impl ModelBackend for ZeroD2hStub {
            fn metadata(&self) -> &crate::model_executor::model_metadata_utils::ModelMetadata {
                self.inner.metadata()
            }
            fn cfg(&self) -> &crate::AttrDict {
                self.inner.cfg()
            }
            fn forward(
                &mut self,
                _: &GPUCacheInterface,
                _: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> CausalLMForwardOutput {
                panic!("serving runner must call try_forward_for_serving")
            }
            fn try_forward(
                &mut self,
                _: &GPUCacheInterface,
                _: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> Result<CausalLMForwardOutput, String> {
                panic!("serving runner must call try_forward_for_serving")
            }
            fn try_forward_for_serving(
                &mut self,
                c: &GPUCacheInterface,
                m: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> Result<CausalLMForwardOutput, String> {
                let out = self.inner.try_forward(c, m)?;
                let h = out.hidden_size;
                *self.cached_hidden.borrow_mut() = Some(out);
                Ok(CausalLMForwardOutput::new(Vec::new(), h))
            }
            fn logits(&self, _: &[f32], _: usize) -> Vec<f32> {
                panic!("expected try_logits_selected or try_logits")
            }
            fn try_logits_selected(
                &self,
                hidden: &[f32],
                total_q: usize,
                selected: &[usize],
            ) -> Result<Vec<f32>, String> {
                assert!(hidden.is_empty());
                assert_eq!(total_q, 4);
                self.selected_calls.set(self.selected_calls.get() + 1);
                let guard = self.cached_hidden.borrow();
                let cached = guard.as_ref().expect("cached device output");
                self.inner
                    .try_logits_selected(&cached.hidden_states, cached.num_tokens, selected)
            }
            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.inner.allocate_output(max_batch_size)
            }
        }

        let base_model = r.model.take().unwrap();
        r.model = Some(Box::new(ZeroD2hStub {
            inner: base_model,
            cached_hidden: std::cell::RefCell::new(None),
            selected_calls: std::cell::Cell::new(0),
        }));
        let main = r
            .execute_main_model(&seqs, &engine.gpu_cache, None)
            .unwrap();
        assert!(main.model_output.hidden_states.is_empty());
        let out = r
            .execute_sample(
                &seqs,
                &main.input_metadata,
                &main.model_output,
                &engine.gpu_cache,
            )
            .unwrap();
        assert_eq!(out.token_ids().len(), 1);
    }

    #[test]
    fn model_runner_loads_real_qwen4_checkpoint_and_executes_serving_step() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
        if !dir.join("config.json").is_file() {
            return;
        }
        let _guard = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_ENFORCE_EAGER",
        ]);
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        crate::environ::Envs::refresh_cache();

        let cfg =
            crate::hugging_face::model_config_loader::load_hf_model_config(&dir.join("config.json"))
                .unwrap();
        let model_config = ModelConfig::new(
            dir.to_str().unwrap(),
            dir.to_str().unwrap(),
            false,
            "auto",
            0,
            4,
            None,
            None,
            Some(256),
            Some(256),
            0,
            "tiny-qwen4",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler = SchedulerConfig {
            max_model_len: 256,
            runtime_max_model_len: 256,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut r = ModelRunner::new(model_config, cfg.clone(), parallel, scheduler, true, 64);
        r.load_model(false).unwrap();
        assert_eq!(r.model.as_ref().unwrap().backend_name(), "qwen4-cpu");

        let gpt = crate::model_executor::model_loader::gpt_cfg(&cfg);
        let engine = crate::worker::cache_engine::CacheEngine::new(
            &mut crate::engine::arg_utils::CacheConfig::new(64, 0.9, 0).unwrap(),
            &gpt,
            4,
            true,
            Some(8),
        )
        .unwrap();

        let greedy = SamplingParams::builder().temperature(0.0).build().unwrap();
        let seqs = vec![SequenceMetadata {
            request_id: "q4".into(),
            seq_id: 0,
            is_placeholder: false,
            seq_data: SequenceData::new(vec![5, 6, 7]),
            compressed_seq_data: SequenceData::new(vec![5, 6, 7]),
            prompt_tokens: None,
            block_table: vec![0],
            multi_modal_data: None,
            sampling_params: greedy.clone(),
            sampling: greedy.sampling_scalars(),
            is_prompt: true,
            seqlen_q: 3,
            seqlen_k: 3,
            golden_token: None,
            swa_valid_start: 0,
            state_id: 0,
            last_output_token: -1,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            mtp_draft_tokens: Vec::new(),
            so_status: 0,
            so_matcher: None,
            prompt_logprobs: None,
        }];
        let main = r
            .execute_main_model(&seqs, &engine.gpu_cache, None)
            .unwrap();
        assert!(main.model_output.hidden_states.is_empty());
        let out = r
            .execute_sample(&seqs, &main.input_metadata, &main.model_output, &engine.gpu_cache)
            .unwrap();
        assert_eq!(out.token_ids().len(), 1);
    }

    #[test]
    fn think_budget_guard_forces_close_think_once_at_budget() {
        let close_id = 151668;
        let params = SamplingParams::builder()
            .temperature(0.0)
            .think_budget_tokens(Some(3))
            .close_think_token_id(Some(close_id))
            .build()
            .unwrap();
        let make_meta = |is_prompt: bool, out_tokens: &[i32]| -> SequenceMetadata {
            let mut sd = SequenceData::new(vec![1, 2]);
            for &t in out_tokens {
                sd.append_token_id(t);
            }
            SequenceMetadata {
                request_id: "tb".into(),
                seq_id: 0,
                is_placeholder: false,
                seq_data: sd.clone(),
                compressed_seq_data: sd,
                prompt_tokens: None,
                block_table: vec![0],
                multi_modal_data: None,
                sampling_params: params.clone(),
                sampling: params.sampling_scalars(),
                is_prompt,
                seqlen_q: 1,
                seqlen_k: 2 + out_tokens.len(),
                golden_token: None,
                swa_valid_start: 0,
                state_id: 0,
                last_output_token: -1,
                mtp_info_read_slot: 0,
                mtp_info_write_slot: 0,
                mtp_accepted_tokens: Vec::new(),
                mtp_draft_tokens: Vec::new(),
                so_status: 0,
                so_matcher: None,
                prompt_logprobs: None,
            }
        };

        // 0: decode below budget (2 < 3) -> unchanged
        // 1: decode at budget (3 >= 3) without close_id -> forced to close_id
        // 2: decode past budget (4 >= 3) already containing close_id -> unchanged
        // 3: prefill even with 3 output tokens -> unchanged
        let seqs = vec![
            make_meta(false, &[10, 11]),
            make_meta(false, &[10, 11, 12]),
            make_meta(false, &[10, 11, close_id, 13]),
            make_meta(true, &[10, 11, 12]),
        ];
        let mut tokens = vec![99, 99, 99, 99];
        apply_think_budget_guard(&seqs, &mut tokens);
        assert_eq!(tokens, vec![99, close_id, 99, 99]);
    }

    #[test]
    fn dflash2_one_token_fallback_uses_eager_serving_without_cuda_graph_error() {
        let _guard = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_CUDA_GRAPH",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_USE_NEXTN_DECODE",
        ]);
        std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", "1");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "0");
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        crate::environ::Envs::refresh_cache();

        let mut r = runner(4, 64);
        std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", "1");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "0");
        crate::environ::Envs::refresh_cache();
        r.model_config.load_format = "cuda".to_string();
        r.use_cuda_graph = true;
        r.cuda_graph_runner = Some(CudaGraphRunner::new_qwen4(4, false));

        let engine = crate::worker::cache_engine::CacheEngine::new(
            &mut crate::engine::arg_utils::CacheConfig::new(4, 0.9, 0).unwrap(),
            &r.model_cfg.clone(),
            4,
            true,
            Some(4),
        )
        .unwrap();

        struct DFlash2FallbackStub {
            inner: Box<dyn ModelBackend>,
            eager_calls: std::cell::Cell<usize>,
        }

        impl ModelBackend for DFlash2FallbackStub {
            fn metadata(&self) -> &crate::model_executor::model_metadata_utils::ModelMetadata {
                self.inner.metadata()
            }
            fn cfg(&self) -> &crate::AttrDict {
                self.inner.cfg()
            }
            fn forward(
                &mut self,
                c: &GPUCacheInterface,
                m: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> CausalLMForwardOutput {
                self.inner.forward(c, m)
            }
            fn try_forward_for_serving(
                &mut self,
                c: &GPUCacheInterface,
                m: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> Result<CausalLMForwardOutput, String> {
                self.eager_calls.set(self.eager_calls.get() + 1);
                assert_eq!(m.total_q, 1);
                self.inner.try_forward_for_serving(c, m)
            }
            fn logits(&self, hidden: &[f32], total_q: usize) -> Vec<f32> {
                self.inner.logits(hidden, total_q)
            }
            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.inner.allocate_output(max_batch_size)
            }
            fn has_dflash2(&self) -> bool {
                true
            }
            #[cfg(feature = "cuda")]
            fn try_capture_cuda_graphs(
                &mut self,
                _runner: &mut CudaGraphRunner,
                _kv_caches: &GPUCacheInterface,
                _max_num_blocks_per_seq: usize,
                _padding_seq: SequenceMetadata,
                _prepare_input: &mut dyn FnMut(&[SequenceMetadata]) -> InputMetadata,
            ) -> Result<bool, String> {
                Ok(false)
            }
            #[cfg(feature = "cuda")]
            fn try_replay_cuda_graph(
                &mut self,
                _runner: &CudaGraphRunner,
                _bucket: usize,
                _mode: crate::worker::cuda_graph_runner::QsaGraphMode,
                _padded_md: &crate::model_executor::model_metadata_utils::InputMetadataV4,
                _graph_size: usize,
            ) -> Result<Option<CausalLMForwardOutput>, String> {
                Ok(None)
            }
        }

        let base_model = r.model.take().unwrap();
        r.model = Some(Box::new(DFlash2FallbackStub {
            inner: base_model,
            eager_calls: std::cell::Cell::new(0),
        }));
        r.try_capture_model(&engine.gpu_cache).unwrap();

        let greedy = SamplingParams::builder().temperature(0.0).build().unwrap();
        let seqs = vec![SequenceMetadata {
            request_id: "df2-tail".into(),
            seq_id: 0,
            is_placeholder: false,
            seq_data: SequenceData::new(vec![1, 2, 3]),
            compressed_seq_data: SequenceData::new(vec![1, 2, 3]),
            prompt_tokens: None,
            block_table: vec![0],
            multi_modal_data: None,
            sampling_params: greedy.clone(),
            sampling: greedy.sampling_scalars(),
            is_prompt: false,
            seqlen_q: 1,
            seqlen_k: 3,
            golden_token: None,
            swa_valid_start: 0,
            state_id: 0,
            last_output_token: -1,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            mtp_draft_tokens: Vec::new(),
            so_status: 0,
            so_matcher: None,
            prompt_logprobs: None,
        }];
        let main = r
            .execute_main_model(&seqs, &engine.gpu_cache, None)
            .expect("1-token fallback with DFlash2 must succeed eagerly");
        assert_eq!(main.graph_size, 0);
        assert_eq!(main.input_metadata.as_v4().total_q, 1);
    }

    #[test]
    fn min_tokens_blocks_eos_stop_and_suppresses_eos_logits_until_reached() {
        use crate::engine::block_manager::BlockManager;
        use crate::engine::flops_estimator::{FlopsEstimator, FlopsMetadata};
        use crate::engine::scheduler::{Scheduler, SchedulerConfig};
        use crate::engine::sequence::{
            KvCacheState, Sequence, SequenceInput, SequenceRequest, SequenceScheduleState,
        };
        use std::sync::{Arc, Mutex};

        let eos = 151645;
        let sched = Scheduler::new(
            16,
            Arc::new(Mutex::new(BlockManager::new(16))),
            None,
            eos,
            SchedulerConfig {
                max_num_batched_tokens: 128,
                max_num_seqs: 4,
                max_model_len: 128,
                runtime_max_model_len: 128,
                stop_preempted_request: true,
                chunked_prefill: false,
                engine_type: crate::engine::engine_type::EngineType::Normal,
                prefill_attempt_interval: 1,
                prefill_any_attempt_interval: 1,
                mtp_dp_sync_algorithm: "auto".to_string(),
            },
            0,
            0,
            1 << 30,
            FlopsEstimator::new(&FlopsMetadata::default(), "off", 0),
            vec![],
            1,
            248320,
            false,
        );
        let params = SamplingParams::builder()
            .temperature(0.0)
            .max_tokens(5)
            .min_tokens(3)
            .eos_id(eos as i64)
            .build()
            .unwrap();
        let mut seq = Sequence::new(
            SequenceRequest {
                seq_id: 1,
                request_id: "min-tok".into(),
                user_id: String::new(),
                arrival_time: 0.0,
            },
            SequenceInput {
                tokens: SequenceData::new(vec![1, 2, 3]),
                ..Default::default()
            },
            params.clone(),
            KvCacheState {
                block_size: 16,
                ..Default::default()
            },
            Default::default(),
            Default::default(),
            SequenceScheduleState::default(),
        );

        // output_len = 1 < min_tokens(3): EOS must not stop sequence.
        seq.append_token_id(eos);
        sched._check_stop(&mut seq);
        assert!(!seq.is_finished());

        // output_len = 2 < min_tokens(3): EOS must not stop sequence.
        seq.append_token_id(eos);
        sched._check_stop(&mut seq);
        assert!(!seq.is_finished());

        // Masking EOS logits row before min_tokens suppresses EOS.
        let mut row = vec![0.1f32, 0.2, 9.0, 0.3];
        crate::model_executor::layers::sampler::apply_eos_suppression(&mut row, 2);
        assert_eq!(crate::model_executor::layers::sampler::sample_greedy(&row), 3);

        // output_len = 3 >= min_tokens(3): EOS stops sequence normally.
        seq.append_token_id(eos);
        sched._check_stop(&mut seq);
        assert_eq!(
            seq.schedule.status,
            crate::engine::sequence::SequenceStatus::FinishedStopped
        );
    }

    #[test]
    fn native_mtp_one_token_fallback_uses_eager_serving_and_formats_verify_output() {
        use crate::model_executor::model_loader::MtpVerifyResult;

        let _guard = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_CUDA_GRAPH",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_USE_NEXTN_DECODE",
        ]);
        std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", "1");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "0");
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        crate::environ::Envs::refresh_cache();

        let mut r = runner(4, 64);
        std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", "1");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "0");
        crate::environ::Envs::refresh_cache();
        r.model_config.load_format = "cuda".to_string();
        r.use_cuda_graph = true;
        r.cuda_graph_runner = Some(CudaGraphRunner::new_qwen4(4, false));

        let engine = crate::worker::cache_engine::CacheEngine::new(
            &mut crate::engine::arg_utils::CacheConfig::new(4, 0.9, 0).unwrap(),
            &r.model_cfg.clone(),
            4,
            true,
            Some(4),
        )
        .unwrap();

        struct NativeMtpStub {
            inner: Box<dyn ModelBackend>,
            eager_calls: std::cell::Cell<usize>,
        }

        impl ModelBackend for NativeMtpStub {
            fn metadata(&self) -> &crate::model_executor::model_metadata_utils::ModelMetadata {
                self.inner.metadata()
            }
            fn cfg(&self) -> &crate::AttrDict {
                self.inner.cfg()
            }
            fn forward(
                &mut self,
                c: &GPUCacheInterface,
                m: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> CausalLMForwardOutput {
                self.inner.forward(c, m)
            }
            fn try_forward_for_serving(
                &mut self,
                c: &GPUCacheInterface,
                m: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> Result<CausalLMForwardOutput, String> {
                self.eager_calls.set(self.eager_calls.get() + 1);
                self.inner.try_forward_for_serving(c, m)
            }
            fn logits(&self, hidden: &[f32], total_q: usize) -> Vec<f32> {
                self.inner.logits(hidden, total_q)
            }
            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.inner.allocate_output(max_batch_size)
            }
            fn has_native_mtp(&self) -> bool {
                true
            }
            fn native_mtp_spec_steps(&self) -> usize {
                2
            }
            fn execute_native_mtp_step(
                &mut self,
                _kv_caches: &GPUCacheInterface,
                seq_metadata_list: &[SequenceMetadata],
                _kv_block_size: usize,
                _eos_token_id: i32,
                _max_model_len: i32,
            ) -> Result<MtpVerifyResult, String> {
                assert_eq!(seq_metadata_list.len(), 2);
                Ok(MtpVerifyResult {
                    accepted_drafts: vec![vec![11, 12], vec![21]],
                    bonus_tokens: vec![13, 22],
                    spec_steps: 2,
                })
            }
        }

        let base_model = r.model.take().unwrap();
        r.model = Some(Box::new(NativeMtpStub {
            inner: base_model,
            eager_calls: std::cell::Cell::new(0),
        }));
        assert!(r.has_native_mtp());
        assert_eq!(r.native_mtp_spec_steps(), 2);

        let greedy = SamplingParams::builder().temperature(0.0).build().unwrap();
        let make_seq = |rid: &str, id: i64| SequenceMetadata {
            request_id: rid.into(),
            seq_id: id,
            is_placeholder: false,
            seq_data: SequenceData::new(vec![1, 2, 3]),
            compressed_seq_data: SequenceData::new(vec![1, 2, 3]),
            prompt_tokens: None,
            block_table: vec![0],
            multi_modal_data: None,
            sampling_params: greedy.clone(),
            sampling: greedy.sampling_scalars(),
            is_prompt: false,
            seqlen_q: 1,
            seqlen_k: 3,
            golden_token: None,
            swa_valid_start: 0,
            state_id: id,
            last_output_token: -1,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            mtp_draft_tokens: Vec::new(),
            so_status: 0,
            so_matcher: None,
            prompt_logprobs: None,
        };
        let one_seq = vec![make_seq("mtp-fallback", 0)];
        let main = r
            .execute_main_model(&one_seq, &engine.gpu_cache, None)
            .expect("1-token fallback with native MTP must succeed eagerly");
        assert_eq!(main.graph_size, 0);
        assert_eq!(main.input_metadata.as_v4().total_q, 1);

        let two_seqs = vec![make_seq("mtp-0", 0), make_seq("mtp-1", 1)];
        let (out, block_size) = r
            .execute_native_mtp_decode_step(&two_seqs, &engine.gpu_cache, 0, 64)
            .unwrap();
        assert_eq!(block_size, 3);
        assert_eq!(out.token_ids(), &[13, 22]);
        assert_eq!(
            out.accepted_token_ids().unwrap().as_slice(),
            &[11, 12, 0, 21, -1, 0]
        );
        assert_eq!(out.num_generated_tokens, Some(vec![3, 3]));
        assert_eq!(out.num_verified_tokens, Some(vec![3, 2]));
    }

    #[test]
    fn sparse_penalties_suppress_repeated_tokens_on_greedy_decode() {
        let _env = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_USE_NEXTN_DECODE",
        ]);
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        crate::environ::Envs::refresh_cache();

        let mut r = runner(4, 32);
        let vocab_size = r.vocab_size;

        // Stub wrapping base backend with deterministic logits favoring token 2 (5.0) over token 3 (4.0).
        struct FixedLogitsStub {
            inner: Box<dyn ModelBackend>,
            vocab_size: usize,
            gpu_penalty_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
            use_gpu_penalty_fast_path: bool,
        }
        impl ModelBackend for FixedLogitsStub {
            fn metadata(&self) -> &crate::model_executor::model_metadata_utils::ModelMetadata {
                self.inner.metadata()
            }
            fn cfg(&self) -> &crate::AttrDict {
                self.inner.cfg()
            }
            fn forward(
                &mut self,
                c: &GPUCacheInterface,
                m: &crate::model_executor::model_metadata_utils::InputMetadataV4,
            ) -> CausalLMForwardOutput {
                self.inner.forward(c, m)
            }
            fn logits(&self, _hidden_states: &[f32], num_tokens: usize) -> Vec<f32> {
                let mut out = vec![0.0f32; num_tokens * self.vocab_size];
                for row in 0..num_tokens {
                    out[row * self.vocab_size + 2] = 5.0;
                    out[row * self.vocab_size + 3] = 4.0;
                }
                out
            }
            fn try_sample_greedy(
                &self,
                _hidden_states: &[f32],
                _total_q: usize,
                selected_rows: &[usize],
            ) -> Result<Option<Vec<i32>>, String> {
                // Would return 2 without penalties; must NOT be invoked when penalties are active.
                Ok(Some(vec![2; selected_rows.len()]))
            }
            fn try_sample_top_k_top_p_with_penalties(
                &self,
                _hidden_states: &[f32],
                _total_q: usize,
                selected_rows: &[usize],
                _temperatures: &[f32],
                _top_ps: &[f32],
                _top_ks: &[i32],
                _suppress_eos_ids: &[i32],
                _uniforms: &[f32],
                penalties: Option<&crate::model_executor::layers::sampler::SparsePenaltyInputs>,
            ) -> Result<Option<Vec<i32>>, String> {
                if let Some(p) = penalties {
                    self.gpu_penalty_calls
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if self.use_gpu_penalty_fast_path {
                        let mut logits = self.logits(&[], selected_rows.len());
                        crate::model_executor::layers::sampler::apply_penalties_sparse_cpu(
                            &mut logits,
                            self.vocab_size,
                            p,
                        );
                        let ids = (0..selected_rows.len())
                            .map(|row| {
                                crate::model_executor::layers::sampler::sample_greedy(
                                    &logits[row * self.vocab_size..(row + 1) * self.vocab_size],
                                )
                            })
                            .collect();
                        return Ok(Some(ids));
                    }
                }
                Ok(None)
            }
            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.inner.allocate_output(max_batch_size)
            }
        }

        let gpu_penalty_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let base_model = r.model.take().unwrap();
        r.model = Some(Box::new(FixedLogitsStub {
            inner: base_model,
            vocab_size,
            gpu_penalty_calls: gpu_penalty_calls.clone(),
            use_gpu_penalty_fast_path: false,
        }));
        let mut cache_cfg = crate::engine::arg_utils::CacheConfig::new(4, 0.9, 0).unwrap();
        let engine = crate::worker::cache_engine::CacheEngine::new(
            &mut cache_cfg,
            &r.model_cfg.clone(),
            4,
            true,
            Some(8),
        )
        .unwrap();

        let make_seq = |params: SamplingParams, emitted: &[i32]| {
            let mut sd = crate::engine::sequence::SequenceData::new(vec![1]);
            for &t in emitted {
                sd.append_token_id(t);
            }
            SequenceMetadata {
                request_id: "pen".into(),
                seq_id: 0,
                is_placeholder: false,
                seq_data: sd,
                compressed_seq_data: crate::engine::sequence::SequenceData::default(),
                prompt_tokens: None,
                block_table: vec![1],
                multi_modal_data: None,
                sampling: params.sampling_scalars(),
                sampling_params: params,
                is_prompt: false,
                seqlen_q: 1,
                seqlen_k: 1 + emitted.len(),
                golden_token: None,
                swa_valid_start: 0,
                state_id: 0,
                last_output_token: emitted.last().copied().unwrap_or(1),
                mtp_info_read_slot: 0,
                mtp_info_write_slot: 0,
                mtp_accepted_tokens: Vec::new(),
                mtp_draft_tokens: Vec::new(),
                so_status: 0,
                so_matcher: None,
                prompt_logprobs: None,
            }
        };

        let run_step = |runner: &mut ModelRunner, seqs: &[SequenceMetadata]| {
            let main = runner
                .execute_main_model(seqs, &engine.gpu_cache, None)
                .unwrap();
            runner
                .execute_sample(
                    seqs,
                    &main.input_metadata,
                    &main.model_output,
                    &engine.gpu_cache,
                )
                .unwrap()
        };

        // Without penalties, token 2 wins (5.0 > 4.0) via device greedy fast path.
        let no_pen = make_seq(
            SamplingParams::builder().temperature(0.0).build().unwrap(),
            &[2],
        );
        let out_no_pen = run_step(&mut r, &[no_pen]);
        assert_eq!(out_no_pen.token_ids(), &[2]);
        assert_eq!(
            gpu_penalty_calls.load(std::sync::atomic::Ordering::SeqCst),
            0
        );

        // With presence_penalty=1.5 on emitted token 2, logit[2] drops 5.0 -> 3.5 < 4.0, so token 3 wins
        // via host fallback when GPU penalty path returns Ok(None).
        let with_pen = make_seq(
            SamplingParams::builder()
                .temperature(0.0)
                .presence_penalty(1.5)
                .build()
                .unwrap(),
            &[2],
        );
        let out_pen = run_step(&mut r, &[with_pen.clone()]);
        assert_eq!(out_pen.token_ids(), &[3]);
        assert_eq!(
            gpu_penalty_calls.load(std::sync::atomic::Ordering::SeqCst),
            1
        );

        // Now verify GPU fast-path when try_sample_top_k_top_p_with_penalties returns Ok(Some(...)).
        let mut r2 = runner(4, 32);
        let base_model2 = r2.model.take().unwrap();
        r2.model = Some(Box::new(FixedLogitsStub {
            inner: base_model2,
            vocab_size: r2.vocab_size,
            gpu_penalty_calls: gpu_penalty_calls.clone(),
            use_gpu_penalty_fast_path: true,
        }));
        let out_gpu = run_step(&mut r2, &[with_pen]);
        assert_eq!(out_gpu.token_ids(), &[3]);
        assert_eq!(
            gpu_penalty_calls.load(std::sync::atomic::Ordering::SeqCst),
            2
        );
    }
}
