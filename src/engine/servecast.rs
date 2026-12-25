//! Pure iteration-time core for ServeCast (main-paper equations 2–5 and 17).
//!
//! The predictor is a single-GPU roofline model for decoder-only attention and
//! feed-forward layers. It uses full-attention KV widths, one shared KV read in
//! pure decode, linear peak-FLOP scaling with core clock, and the paper's
//! clock-normalized residual. It does not model queueing, scheduling, KV-block
//! fragmentation, tensor parallelism, router work, or kernel-specific traffic.
//! For MoE, the simplified FFN term uses only activated routed experts plus
//! active shared experts. Prefill and decode can be passed separately; a mixed
//! iteration uses gamma = 1 unless a mixed-batch config explicitly overrides it.

use serde::{Deserialize, Serialize};

pub mod advisor;
pub mod fit;
pub mod runtime;
pub mod sim;

/// Routed and shared MoE widths used by one token in the simplified FFN term.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeShape {
    /// Number of routed experts in the model.
    pub num_experts: u64,
    /// Number of routed experts activated for one token.
    pub top_k: u64,
    /// Intermediate width of each routed expert.
    pub expert_intermediate_size: u64,
    /// Number of shared experts that are active for each token.
    pub num_shared_experts: u64,
    /// Intermediate width of each shared expert.
    pub shared_expert_intermediate_size: u64,
}

impl MoeShape {
    /// Return the activated FFN width: top-k routed widths plus shared widths.
    pub fn activated_ffn_width(&self) -> Result<u128, String> {
        if self.num_experts == 0 {
            return Err("MoE num_experts must be positive".to_owned());
        }
        if self.top_k == 0 || self.top_k > self.num_experts {
            return Err("MoE top_k must be in 1..=num_experts".to_owned());
        }
        if self.expert_intermediate_size == 0 {
            return Err("MoE expert_intermediate_size must be positive".to_owned());
        }
        if self.num_shared_experts > 0 && self.shared_expert_intermediate_size == 0 {
            return Err(
                "MoE shared_expert_intermediate_size must be positive when shared experts exist"
                    .to_owned(),
            );
        }

        let routed = checked_mul(
            u128::from(self.top_k),
            u128::from(self.expert_intermediate_size),
            "activated routed FFN width",
        )?;
        let shared = checked_mul(
            u128::from(self.num_shared_experts),
            u128::from(self.shared_expert_intermediate_size),
            "activated shared FFN width",
        )?;
        checked_add(routed, shared, "activated MoE FFN width")
    }
}

/// Explicit model architecture and storage precision inputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelParams {
    /// Hidden width, `d` in the paper.
    pub hidden_size: u64,
    /// Transformer layer count, `ell` in the paper.
    pub num_layers: u64,
    /// Query-head count, `h_q` in the paper.
    pub num_query_heads: u64,
    /// KV-head count, `h_KV` in the paper.
    pub num_kv_heads: u64,
    /// Vocabulary size, `V` in the paper.
    pub vocab_size: u64,
    /// Dense FFN intermediate width; ignored when `moe` is present.
    pub ffn_intermediate_size: u64,
    /// Bytes per stored weight parameter, `b_w`.
    pub weight_bytes_per_parameter: f64,
    /// Bytes per stored KV-cache element, `b_KV`.
    pub kv_cache_bytes_per_element: f64,
    /// Optional MoE layout. Its activated FFN width replaces the dense width.
    pub moe: Option<MoeShape>,
}

impl ModelParams {
    /// Validate the decoder shape and storage inputs assumed by equations 2–5, 17.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0 || self.num_layers == 0 || self.vocab_size == 0 {
            return Err("hidden_size, num_layers, and vocab_size must be positive".to_owned());
        }
        if self.num_query_heads == 0 || self.num_kv_heads == 0 {
            return Err("query and KV head counts must be positive".to_owned());
        }
        if self.hidden_size % self.num_query_heads != 0 {
            return Err("hidden_size must be divisible by num_query_heads".to_owned());
        }
        if self.num_query_heads % self.num_kv_heads != 0 {
            return Err("num_query_heads must be divisible by num_kv_heads".to_owned());
        }
        if !self.weight_bytes_per_parameter.is_finite() || self.weight_bytes_per_parameter <= 0.0 {
            return Err("weight_bytes_per_parameter must be finite and positive".to_owned());
        }
        if !self.kv_cache_bytes_per_element.is_finite() || self.kv_cache_bytes_per_element <= 0.0 {
            return Err("kv_cache_bytes_per_element must be finite and positive".to_owned());
        }

        if let Some(moe) = &self.moe {
            moe.activated_ffn_width()?;
        } else if self.ffn_intermediate_size == 0 {
            return Err("ffn_intermediate_size must be positive for a dense model".to_owned());
        }
        Ok(())
    }

    /// Return the active FFN width used for one token's linear work.
    pub fn active_ffn_width(&self) -> Result<u128, String> {
        self.validate()?;
        self.active_ffn_width_unchecked()
    }

    /// Return `h_q / h_KV`, used as gamma by the paper for mixed GQA batches.
    pub fn grouped_query_multiplier(&self) -> Result<f64, String> {
        self.validate()?;
        Ok(self.num_query_heads as f64 / self.num_kv_heads as f64)
    }

    fn active_ffn_width_unchecked(&self) -> Result<u128, String> {
        match &self.moe {
            Some(moe) => moe.activated_ffn_width(),
            None => Ok(u128::from(self.ffn_intermediate_size)),
        }
    }
}

/// GPU execution inputs. Peak FLOPs are specified at the reference clock.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardwareParams {
    /// Sustained/configured memory bandwidth, in bytes per second.
    pub memory_bandwidth_bytes_per_sec: f64,
    /// Peak arithmetic throughput at `reference_clock_hz` and model precision.
    pub peak_flops_per_sec: f64,
    /// Reference core clock for `peak_flops_per_sec`, in cycles per second.
    pub reference_clock_hz: f64,
    /// Operating core clock, in cycles per second.
    pub core_clock_hz: f64,
    /// Configured CUDA-graph token batch sizes. Empty means no graph padding.
    #[serde(default)]
    pub graph_batch_sizes: Vec<u64>,
}

impl HardwareParams {
    /// Validate the nonzero hardware rates and graph-padding sizes.
    pub fn validate(&self) -> Result<(), String> {
        validate_positive(self.memory_bandwidth_bytes_per_sec, "memory bandwidth")?;
        validate_positive(self.peak_flops_per_sec, "peak FLOPs per second")?;
        validate_positive(self.reference_clock_hz, "reference clock")?;
        validate_positive(self.core_clock_hz, "core clock")?;
        if self.graph_batch_sizes.iter().any(|&size| size == 0) {
            return Err("graph batch sizes must all be positive".to_owned());
        }
        let _ = self.effective_peak_flops()?;
        Ok(())
    }

    fn effective_peak_flops(&self) -> Result<f64, String> {
        let peak = self.peak_flops_per_sec * (self.core_clock_hz / self.reference_clock_hz);
        validate_positive(peak, "clock-adjusted peak FLOPs per second")?;
        Ok(peak)
    }
}

/// Calibrated coefficients from equation 5. Residuals are clock-normalized cycles.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimingCoefficients {
    /// Compute efficiency `eta_c`.
    pub eta_c: f64,
    /// Constant residual `c_0`, in cycles.
    pub c0_cycles: f64,
    /// Per-decode-request residual `c_d`, in cycles/request.
    pub cd_cycles_per_decode: f64,
}

impl Default for TimingCoefficients {
    fn default() -> Self {
        Self {
            eta_c: 0.75,
            c0_cycles: 0.0,
            cd_cycles_per_decode: 0.0,
        }
    }
}

impl TimingCoefficients {
    /// Validate the physical ranges used by the paper's fitted timing model.
    pub fn validate(&self) -> Result<(), String> {
        if !self.eta_c.is_finite() || self.eta_c <= 0.0 || self.eta_c > 1.0 {
            return Err("eta_c must be finite and in (0, 1]".to_owned());
        }
        validate_nonnegative(self.c0_cycles, "c0_cycles")?;
        validate_nonnegative(self.cd_cycles_per_decode, "cd_cycles_per_decode")
    }
}

/// Provenance of the timing coefficients applied to a target model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CoefficientSource {
    /// Operator-supplied analytical values, not fitted calibration evidence.
    OperatorDeclared,
    /// Calibrated directly on this model/GPU pair.
    Target,
    /// Transferred from another model on the same GPU.
    Transferred { from_model: String },
}

/// Qwen4 hybrid Gated DeltaNet + QSA sparse-attention shape for
/// `ArchitectureMode::HybridGdnQsa`.
///
/// Models constant-memory GDN decode state traffic (`gdn_state_bytes_per_request`,
/// independent of `context_tokens`) plus QSA KV-cache reads capped at
/// `qsa_budget_tokens` (2048) per full-attention layer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridGdnQsaShape {
    /// Number of Gated DeltaNet (`linear_attention`) layers (e.g. 30).
    pub num_gdn_layers: u64,
    /// Number of QSA (`full_attention`) layers (e.g. 10).
    pub num_qsa_layers: u64,
    /// Constant GDN recurrent + conv state bytes read+written per decode request
    /// across all `num_gdn_layers`, independent of context length.
    pub gdn_state_bytes_per_request: u64,
    /// QSA sparse KV budget cap per layer (e.g. 2048).
    pub qsa_budget_tokens: u64,
    /// QSA attention head dimension (e.g. 256).
    pub qsa_head_dim: u64,
    /// Indexer compression group size (e.g. 4); `0` omits indexer K-cache reads.
    #[serde(default)]
    pub indexer_compress_ratio: u64,
    /// Indexer KV head count (e.g. 1).
    #[serde(default)]
    pub indexer_kv_heads: u64,
    /// Indexer head dimension (e.g. 128).
    #[serde(default)]
    pub indexer_head_dim: u64,
}

impl HybridGdnQsaShape {
    /// Validate hybrid GDN+QSA dimensions against `model`.
    pub fn validate(&self, model: &ModelParams) -> Result<(), String> {
        let total = self
            .num_gdn_layers
            .checked_add(self.num_qsa_layers)
            .ok_or_else(|| "hybrid layer count overflowed u64".to_owned())?;
        if total != model.num_layers {
            return Err(format!(
                "hybrid layer counts ({} + {}) must equal model.num_layers ({})",
                self.num_gdn_layers, self.num_qsa_layers, model.num_layers
            ));
        }
        if self.qsa_budget_tokens == 0 || self.qsa_head_dim == 0 {
            return Err("qsa_budget_tokens and qsa_head_dim must be positive".to_owned());
        }
        Ok(())
    }

    /// Decode attention + GDN state bytes read/written for one request at `context_tokens`.
    ///
    /// GDN state traffic is constant in `context_tokens`; QSA main KV reads are
    /// capped at `qsa_budget_tokens` (2048), with optional compressed indexer K reads
    /// beyond the budget.
    pub fn decode_bytes_for_request(
        &self,
        model: &ModelParams,
        context_tokens: u64,
    ) -> Result<f64, String> {
        self.validate(model)?;
        let capped_ctx = context_tokens.min(self.qsa_budget_tokens);
        let qsa_kv_per_tok = checked_mul(
            checked_mul(
                2,
                u128::from(self.num_qsa_layers),
                "hybrid QSA KV tensors",
            )?,
            checked_mul(
                u128::from(model.num_kv_heads),
                u128::from(self.qsa_head_dim),
                "hybrid QSA KV width",
            )?,
            "hybrid QSA KV elements per token",
        )?;
        let qsa_main_bytes =
            count_as_f64(qsa_kv_per_tok, "hybrid QSA KV elements per token")?
                * model.kv_cache_bytes_per_element
                * capped_ctx as f64;
        let indexer_bytes = if context_tokens > self.qsa_budget_tokens
            && self.indexer_compress_ratio > 0
            && self.indexer_kv_heads > 0
            && self.indexer_head_dim > 0
        {
            let groups = context_tokens / self.indexer_compress_ratio;
            let idx_elems = checked_mul(
                checked_mul(
                    u128::from(self.num_qsa_layers),
                    u128::from(groups),
                    "hybrid indexer groups",
                )?,
                checked_mul(
                    u128::from(self.indexer_kv_heads),
                    u128::from(self.indexer_head_dim),
                    "hybrid indexer KV width",
                )?,
                "hybrid indexer KV elements",
            )?;
            count_as_f64(idx_elems, "hybrid indexer KV elements")?
                * model.kv_cache_bytes_per_element
        } else {
            0.0
        };
        let total = self.gdn_state_bytes_per_request as f64 + qsa_main_bytes + indexer_bytes;
        validate_nonnegative(total, "hybrid decode bytes")?;
        Ok(total)
    }

    /// Prefill attention FLOPs for `HybridGdnQsa` (capped-2048 QSA layers).
    pub fn prefill_attention_flops(
        &self,
        model: &ModelParams,
        chunks: &[PrefillChunk],
    ) -> Result<u128, String> {
        self.validate(model)?;
        let qsa_width = checked_mul(
            checked_mul(
                u128::from(model.num_query_heads),
                u128::from(self.qsa_head_dim),
                "hybrid QSA query width",
            )?,
            u128::from(self.num_qsa_layers),
            "hybrid QSA width by layer count",
        )?;
        let mut total = 0u128;
        for chunk in chunks {
            if chunk.chunk_tokens == 0 {
                return Err("each prefill chunk must contain at least one token".to_owned());
            }
            let q = u128::from(chunk.chunk_tokens);
            let eff_w = u128::from(chunk.cached_tokens.min(self.qsa_budget_tokens));
            let eff_q_attn = q.min(u128::from(self.qsa_budget_tokens));
            let tail_q = q.saturating_sub(eff_q_attn);
            let within = checked_mul(
                checked_mul(2, qsa_width, "hybrid QSA prefill FLOPs")?,
                checked_add(
                    checked_mul(eff_q_attn, eff_q_attn, "hybrid QSA causal square")?,
                    checked_mul(
                        2,
                        checked_mul(tail_q, u128::from(self.qsa_budget_tokens), "hybrid QSA capped tail")?,
                        "hybrid QSA capped tail",
                    )?,
                    "hybrid QSA within-chunk",
                )?,
                "hybrid QSA within-chunk FLOPs",
            )?;
            let context_term = checked_mul(
                checked_mul(4, qsa_width, "hybrid QSA context FLOPs")?,
                checked_mul(q, eff_w, "hybrid QSA context pairs")?,
                "hybrid QSA context FLOPs",
            )?;
            total = checked_add(
                total,
                checked_add(context_term, within, "hybrid QSA chunk FLOPs")?,
                "hybrid QSA total prefill FLOPs",
            )?;
        }
        Ok(total)
    }
}

/// ServeCast predictor with explicit model/hardware inputs and fitted timing
/// coefficients. This wrapper does not perform calibration or GPU discovery.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ServeCast {
    /// Target model parameters.
    pub model: ModelParams,
    /// Target GPU parameters, including its operating clock.
    pub hardware: HardwareParams,
    /// Fitted or transferred coefficients.
    pub timing: TimingCoefficients,
    /// Coefficient provenance for advisor/report output.
    pub source: CoefficientSource,
    /// Held-out iteration MAPE, if measured on a target calibration.
    pub fit_mape: Option<f64>,
    /// Optional Qwen4 hybrid GDN+QSA shape for constant-memory GDN + capped-2048 QSA decode.
    #[serde(default)]
    pub hybrid: Option<HybridGdnQsaShape>,
}

impl ServeCast {
    /// Construct a predictor with coefficients calibrated on the target pair.
    pub fn new(
        model: ModelParams,
        hardware: HardwareParams,
        timing: TimingCoefficients,
        fit_mape: Option<f64>,
    ) -> Result<Self, String> {
        model.validate()?;
        hardware.validate()?;
        timing.validate()?;
        if fit_mape.is_some_and(|mape| !mape.is_finite() || mape < 0.0) {
            return Err("fit_mape must be finite and nonnegative".to_owned());
        }
        Ok(Self {
            model,
            hardware,
            timing,
            source: CoefficientSource::Target,
            fit_mape,
            hybrid: None,
        })
    }

    /// Attach validated Qwen4 hybrid GDN+QSA shape to this predictor.
    pub fn with_hybrid(mut self, hybrid: HybridGdnQsaShape) -> Result<Self, String> {
        hybrid.validate(&self.model)?;
        self.hybrid = Some(hybrid);
        Ok(self)
    }

    /// Transfer fitted coefficients to another model on the same GPU.
    pub fn transfer_to(&self, target_model: ModelParams) -> Result<Self, String> {
        target_model.validate()?;
        Ok(Self {
            model: target_model,
            hardware: self.hardware.clone(),
            timing: self.timing,
            source: CoefficientSource::Transferred {
                from_model: format!(
                    "layers={},hidden={},experts={}",
                    self.model.num_layers,
                    self.model.hidden_size,
                    self.model.moe.as_ref().map_or(0, |moe| moe.num_experts)
                ),
            },
            fit_mape: self.fit_mape,
            hybrid: None,
        })
    }

    /// Predict one batch composition.
    pub fn predict(&self, batch: &BatchComposition) -> Result<Prediction, String> {
        predict_iteration_with_hybrid(
            &self.model,
            self.hybrid.as_ref(),
            &self.hardware,
            &self.timing,
            batch,
        )
    }

    /// Generate a graph-batch decode timing curve for MTP scheduling.
    pub fn decode_perf_curve(
        &self,
        graph_sizes: &[u64],
        mean_context_tokens: u64,
    ) -> Result<Vec<(i32, f32)>, String> {
        if mean_context_tokens == 0 {
            return Err("mean_context_tokens must be positive".to_owned());
        }
        let mut curve = Vec::with_capacity(graph_sizes.len());
        for &size in graph_sizes {
            if size == 0 || size > i32::MAX as u64 {
                return Err("graph size must fit a positive i32".to_owned());
            }
            let reqs = vec![DecodeRequest {
                context_tokens: mean_context_tokens,
                count: size,
            }];
            let seconds = predict_iteration_with_hybrid(
                &self.model,
                self.hybrid.as_ref(),
                &self.hardware,
                &self.timing,
                &BatchComposition {
                    decode_requests: reqs,
                    ..BatchComposition::default()
                },
            )?
            .duration_seconds;
            let millis = (seconds * 1000.0) as f32;
            if !millis.is_finite() || millis <= 0.0 {
                return Err("predicted decode curve contains invalid duration".to_owned());
            }
            curve.push((size as i32, millis));
        }
        curve.sort_by_key(|entry| entry.0);
        Ok(curve)
    }

    /// TPOT adjusted for MTP/speculative decoding: one iteration emits
    /// `1 + accepted_draft_tokens` output tokens per request on average.
    pub fn predict_tpot_with_acceptance(
        &self,
        requests: &[DecodeRequest],
        accepted_draft_tokens: f64,
    ) -> Result<f64, String> {
        if !accepted_draft_tokens.is_finite() || accepted_draft_tokens < 0.0 {
            return Err("accepted_draft_tokens must be finite and nonnegative".into());
        }
        let seconds = self
            .predict(&BatchComposition {
                decode_requests: requests.to_vec(),
                ..BatchComposition::default()
            })?
            .duration_seconds;
        Ok(seconds / (1.0 + accepted_draft_tokens))
    }
}

/// Explicit override for gamma in a mixed prefill/decode iteration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MixedBatchConfig {
    /// Effective multiplier on decode KV reads. Set to `h_q / h_KV` for Eq. 4.
    pub kv_read_multiplier: f64,
}

impl MixedBatchConfig {
    fn validate(&self) -> Result<(), String> {
        validate_positive(self.kv_read_multiplier, "mixed-batch KV-read multiplier")
    }
}

/// A scheduled prefill request/chunk: cached prefix `w` and new tokens `q`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillChunk {
    /// Tokens cached before this iteration, `w_i` in equation 4.
    pub cached_tokens: u64,
    /// Tokens processed in this iteration, `q_i` in equations 2 and 4.
    pub chunk_tokens: u64,
}

/// A homogeneous group of decode requests sharing the same cached context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeRequest {
    /// Cached context length before the next output token is produced.
    pub context_tokens: u64,
    /// Number of identical-context requests represented by this entry.
    pub count: u64,
}

/// Work selected for one GPU iteration. Decode entries may aggregate peers.
/// Build a bounded composition for the actual scheduled sequences.
pub fn batch_from_sequences(
    sequences: &[crate::engine::scheduler::SequencePtr],
    prompt_run: bool,
) -> Option<BatchComposition> {
    batch_from_sequences_with_seqlens(sequences, prompt_run, None)
}

/// Build a bounded [`BatchComposition`] from [`SchedulerOutputs`] using the
/// scheduler's exact `seqlens_q` chunk sizes and cached decode contexts.
pub fn batch_from_scheduler_outputs(
    outputs: &crate::engine::scheduler::SchedulerOutputs,
) -> Option<BatchComposition> {
    batch_from_sequences_with_seqlens(
        &outputs.scheduled_seqs,
        outputs.prompt_run,
        Some(&outputs.seqlens_q),
    )
}

fn batch_from_sequences_with_seqlens(
    sequences: &[crate::engine::scheduler::SequencePtr],
    prompt_run: bool,
    seqlens_q: Option<&[i32]>,
) -> Option<BatchComposition> {
    if sequences.is_empty() {
        return None;
    }
    const MAX_REQUESTS: usize = 4096;
    if sequences.len() > MAX_REQUESTS {
        return None;
    }
    let mut batch = BatchComposition::default();
    for (idx, sequence) in sequences.iter().enumerate() {
        let sequence = sequence.borrow();
        let total = sequence.get_len().max(1) as u64;
        let cached = (sequence.cache.num_tokens.max(0) as u64).min(total);
        if prompt_run {
            let chunk = seqlens_q
                .and_then(|lens| lens.get(idx))
                .copied()
                .filter(|&len| len > 0)
                .map(|len| len as u64)
                .unwrap_or_else(|| total.saturating_sub(cached).max(1));
            batch.prefill_chunks.push(PrefillChunk {
                cached_tokens: cached,
                chunk_tokens: chunk,
            });
        } else {
            let context_tokens = if sequence.cache.num_tokens > 0 {
                sequence.cache.num_tokens as u64
            } else {
                total
            };
            batch.decode_requests.push(DecodeRequest {
                context_tokens,
                count: 1,
            });
        }
    }
    Some(batch)
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BatchComposition {
    /// Scheduled prefill chunks; each element represents one prefill request.
    pub prefill_chunks: Vec<PrefillChunk>,
    /// Decode requests, optionally grouped by equal context length.
    pub decode_requests: Vec<DecodeRequest>,
    /// If absent, mixed batches use gamma = 1 as requested by the core default.
    #[serde(default)]
    pub mixed_batch: Option<MixedBatchConfig>,
}

impl BatchComposition {
    /// Validate work entries and any explicit mixed-batch configuration.
    pub fn validate(&self) -> Result<(), String> {
        self.summarize()?;
        if let Some(config) = self.mixed_batch {
            config.validate()?;
        }
        Ok(())
    }

    fn summarize(&self) -> Result<BatchSummary, String> {
        let mut prefill_tokens = 0u64;
        for chunk in &self.prefill_chunks {
            if chunk.chunk_tokens == 0 {
                return Err("each prefill chunk must contain at least one token".to_owned());
            }
            prefill_tokens = prefill_tokens
                .checked_add(chunk.chunk_tokens)
                .ok_or_else(|| "scheduled prefill-token count overflowed u64".to_owned())?;
        }

        let prefill_requests = u64::try_from(self.prefill_chunks.len())
            .map_err(|_| "prefill request count does not fit u64".to_owned())?;
        let mut decode_requests = 0u64;
        let mut decode_context_tokens = 0u128;
        for request in &self.decode_requests {
            if request.context_tokens == 0 {
                return Err("decode context_tokens must be positive".to_owned());
            }
            if request.count == 0 {
                return Err("decode request group count must be positive".to_owned());
            }
            decode_requests = decode_requests
                .checked_add(request.count)
                .ok_or_else(|| "decode request count overflowed u64".to_owned())?;
            let group_context = checked_mul(
                u128::from(request.context_tokens),
                u128::from(request.count),
                "decode KV context",
            )?;
            decode_context_tokens = checked_add(
                decode_context_tokens,
                group_context,
                "total decode KV context",
            )?;
        }

        Ok(BatchSummary {
            prefill_tokens,
            prefill_requests,
            decode_requests,
            decode_context_tokens,
        })
    }
}

/// Components and workload counts for one predicted iteration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    /// Total mean iteration time, in seconds.
    pub duration_seconds: f64,
    /// Dense attention/FFN roofline term (equation 2), in seconds.
    pub dense_layer_seconds: f64,
    /// Vocabulary projection roofline term (equation 3), in seconds.
    pub vocabulary_seconds: f64,
    /// Attention roofline term (equation 4), in seconds.
    pub attention_seconds: f64,
    /// Clock-scaled residual term (equation 5), in seconds.
    pub residual_seconds: f64,
    /// Scheduled prefill tokens before graph padding.
    pub prefill_tokens: u64,
    /// Effective dense token count after CUDA-graph padding.
    pub dense_effective_tokens: u64,
    /// Number of scheduled prefill chunks.
    pub prefill_requests: u64,
    /// Number of decode requests represented by all groups.
    pub decode_requests: u64,
    /// Sum of decode context lengths, including grouped multiplicities.
    pub decode_context_tokens: u128,
    /// KV-read multiplier actually used by equation 4.
    pub kv_read_multiplier: f64,
    /// Compute-side time each component would take without the roofline max.
    pub dense_compute_seconds: f64,
    /// Compute-side vocabulary-projection duration at the supplied efficiency.
    pub vocabulary_compute_seconds: f64,
    /// Compute-side attention duration at the supplied efficiency.
    pub attention_compute_seconds: f64,
    /// Whether dense layers are compute-bound.
    pub dense_compute_bound: bool,
    /// Whether vocabulary projection is compute-bound.
    pub vocabulary_compute_bound: bool,
    /// Whether attention is compute-bound.
    pub attention_compute_bound: bool,
}

#[derive(Clone, Copy, Debug)]
struct BatchSummary {
    prefill_tokens: u64,
    prefill_requests: u64,
    decode_requests: u64,
    decode_context_tokens: u128,
}

/// Round token positions up to the smallest configured graph size that fits.
/// Beyond the largest graph size, the unpadded count is retained per the paper.
pub fn graph_pad_tokens(token_positions: u64, graph_batch_sizes: &[u64]) -> Result<u64, String> {
    if graph_batch_sizes.iter().any(|&size| size == 0) {
        return Err("graph batch sizes must all be positive".to_owned());
    }
    if token_positions == 0 {
        return Ok(0);
    }
    Ok(graph_batch_sizes
        .iter()
        .copied()
        .filter(|&size| size >= token_positions)
        .min()
        .unwrap_or(token_positions))
}

/// Equation 17 parameter count using active (not total resident) MoE FFN width.
pub fn model_parameter_count(model: &ModelParams) -> Result<u128, String> {
    model.validate()?;
    let d = u128::from(model.hidden_size);
    let head_dim = model.hidden_size / model.num_query_heads;
    let d_kv = checked_mul(
        u128::from(model.num_kv_heads),
        u128::from(head_dim),
        "aggregate KV width",
    )?;
    let d_plus_two_d_kv = checked_add(
        d,
        checked_mul(2, d_kv, "twice aggregate KV width")?,
        "attention projection width",
    )?;
    let query_key_value = checked_mul(d, d_plus_two_d_kv, "Q/K/V parameter count")?;
    let output_projection = checked_mul(d, d, "attention output parameter count")?;
    let ffn_width = model.active_ffn_width_unchecked()?;
    let ffn_per_layer = checked_mul(
        checked_mul(3, d, "three hidden widths")?,
        ffn_width,
        "FFN parameter count",
    )?;
    let parameters_per_layer = checked_add(
        checked_add(
            query_key_value,
            output_projection,
            "attention parameter count",
        )?,
        ffn_per_layer,
        "per-layer parameter count",
    )?;
    checked_mul(
        u128::from(model.num_layers),
        parameters_per_layer,
        "model parameter count",
    )
}

/// Equation 2's model-weight traffic, in bytes.
pub fn model_weight_bytes(model: &ModelParams) -> Result<f64, String> {
    let bytes = count_as_f64(model_parameter_count(model)?, "model parameter count")?
        * model.weight_bytes_per_parameter;
    validate_positive(bytes, "model weight bytes")?;
    Ok(bytes)
}

/// Equation 3's vocabulary-projection weight traffic, in bytes.
pub fn model_vocabulary_projection_bytes(model: &ModelParams) -> Result<f64, String> {
    model.validate()?;
    let elements = checked_mul(
        u128::from(model.hidden_size),
        u128::from(model.vocab_size),
        "vocabulary projection parameter count",
    )?;
    let bytes = count_as_f64(elements, "vocabulary projection parameter count")?
        * model.weight_bytes_per_parameter;
    validate_positive(bytes, "vocabulary projection bytes")?;
    Ok(bytes)
}

/// Equation 4's KV-cache bytes read for one cached context token.
pub fn model_kv_cache_bytes_per_token(model: &ModelParams) -> Result<f64, String> {
    model.validate()?;
    let head_dim = model.hidden_size / model.num_query_heads;
    let kv_width = checked_mul(
        u128::from(model.num_kv_heads),
        u128::from(head_dim),
        "aggregate KV width",
    )?;
    let elements = checked_mul(
        checked_mul(
            2,
            u128::from(model.num_layers),
            "two KV tensors by layer count",
        )?,
        kv_width,
        "KV-cache elements per token",
    )?;
    let bytes =
        count_as_f64(elements, "KV-cache elements per token")? * model.kv_cache_bytes_per_element;
    validate_positive(bytes, "KV-cache bytes per token")?;
    Ok(bytes)
}

/// Equation 2's arithmetic count for a graph-effective dense token count `M`.
pub fn dense_layer_flops(model: &ModelParams, effective_tokens: u64) -> Result<u128, String> {
    let parameters = model_parameter_count(model)?;
    checked_mul(
        2,
        checked_mul(
            parameters,
            u128::from(effective_tokens),
            "dense-layer FLOPs",
        )?,
        "multiply-add FLOPs",
    )
}

/// Equation 3's vocabulary projection FLOPs for `rows` selected requests.
pub fn vocabulary_projection_flops(model: &ModelParams, rows: u64) -> Result<u128, String> {
    model.validate()?;
    checked_mul(
        checked_mul(
            checked_mul(
                2,
                u128::from(model.hidden_size),
                "vocabulary projection FLOPs",
            )?,
            u128::from(model.vocab_size),
            "vocabulary projection FLOPs",
        )?,
        u128::from(rows),
        "vocabulary projection FLOPs",
    )
}

/// Equation 4's prefill attention FLOPs for a set of chunks.
pub fn prefill_attention_flops(
    model: &ModelParams,
    chunks: &[PrefillChunk],
) -> Result<u128, String> {
    model.validate()?;
    let d_layers = checked_mul(
        u128::from(model.hidden_size),
        u128::from(model.num_layers),
        "attention width by layer count",
    )?;
    let mut total = 0u128;
    for chunk in chunks {
        if chunk.chunk_tokens == 0 {
            return Err("each prefill chunk must contain at least one token".to_owned());
        }
        let q = u128::from(chunk.chunk_tokens);
        let w = u128::from(chunk.cached_tokens);
        let q_times_w = checked_mul(q, w, "prefill attention context work")?;
        let context_term = checked_mul(
            checked_mul(4, d_layers, "prefill attention FLOPs")?,
            q_times_w,
            "prefill attention FLOPs",
        )?;
        let within_chunk_term = checked_mul(
            checked_mul(2, d_layers, "prefill attention FLOPs")?,
            checked_mul(q, q, "prefill chunk square")?,
            "prefill attention FLOPs",
        )?;
        total = checked_add(
            total,
            checked_add(context_term, within_chunk_term, "prefill attention FLOPs")?,
            "total prefill attention FLOPs",
        )?;
    }
    Ok(total)
}

/// Predict equation 2–5's mean duration for one selected batch composition.
pub fn predict_iteration(
    model: &ModelParams,
    hardware: &HardwareParams,
    timing: &TimingCoefficients,
    batch: &BatchComposition,
) -> Result<Prediction, String> {
    predict_iteration_with_hybrid(model, None, hardware, timing, batch)
}

/// Predict equation 2–5's mean duration, optionally modeling Qwen4
/// [`HybridGdnQsaShape`] (constant-memory GDN decode + capped-2048 QSA decode).
pub fn predict_iteration_with_hybrid(
    model: &ModelParams,
    hybrid: Option<&HybridGdnQsaShape>,
    hardware: &HardwareParams,
    timing: &TimingCoefficients,
    batch: &BatchComposition,
) -> Result<Prediction, String> {
    model.validate()?;
    if let Some(h) = hybrid {
        h.validate(model)?;
    }
    hardware.validate()?;
    timing.validate()?;
    batch.validate()?;
    let summary = batch.summarize()?;
    if summary.prefill_tokens == 0 && summary.decode_requests == 0 {
        return Err("cannot predict an empty iteration".to_owned());
    }

    let scheduled_tokens = summary
        .prefill_tokens
        .checked_add(summary.decode_requests)
        .ok_or_else(|| "scheduled token count overflowed u64".to_owned())?;
    let dense_effective_tokens = graph_pad_tokens(scheduled_tokens, &hardware.graph_batch_sizes)?;
    let rows = summary
        .prefill_requests
        .checked_add(summary.decode_requests)
        .ok_or_else(|| "vocabulary projection row count overflowed u64".to_owned())?;
    let effective_peak = hardware.effective_peak_flops()?;
    let effective_compute = timing.eta_c * effective_peak;
    validate_positive(effective_compute, "efficiency-adjusted peak FLOPs")?;

    let dense_bytes = model_weight_bytes(model)?;
    let dense_flops = dense_layer_flops(model, dense_effective_tokens)?;
    let dense_compute_seconds = count_as_f64(dense_flops, "dense-layer FLOPs")? / effective_compute;
    let dense_memory_seconds = dense_bytes / hardware.memory_bandwidth_bytes_per_sec;
    let dense_time = dense_memory_seconds.max(dense_compute_seconds);
    let vocabulary_bytes = model_vocabulary_projection_bytes(model)?;
    let vocabulary_flops = vocabulary_projection_flops(model, rows)?;
    let vocabulary_compute_seconds =
        count_as_f64(vocabulary_flops, "vocabulary projection FLOPs")? / effective_compute;
    let vocabulary_memory_seconds = vocabulary_bytes / hardware.memory_bandwidth_bytes_per_sec;
    let vocabulary_time = vocabulary_memory_seconds.max(vocabulary_compute_seconds);

    let mixed = summary.prefill_tokens > 0 && summary.decode_requests > 0;
    let kv_read_multiplier = if mixed {
        batch
            .mixed_batch
            .map_or(1.0, |config| config.kv_read_multiplier)
    } else {
        1.0
    };
    let (kv_read_bytes, attention_flops) = if let Some(h) = hybrid {
        let mut decode_bytes = 0.0f64;
        for req in &batch.decode_requests {
            let per_req = h.decode_bytes_for_request(model, req.context_tokens)?;
            decode_bytes += per_req * req.count as f64;
        }
        (
            kv_read_multiplier * decode_bytes,
            h.prefill_attention_flops(model, &batch.prefill_chunks)?,
        )
    } else {
        let kv_context = count_as_f64(summary.decode_context_tokens, "decode KV context")?;
        (
            kv_read_multiplier * model_kv_cache_bytes_per_token(model)? * kv_context,
            prefill_attention_flops(model, &batch.prefill_chunks)?,
        )
    };
    validate_nonnegative(kv_read_bytes, "decode KV-read bytes")?;
    let attention_compute_seconds =
        count_as_f64(attention_flops, "attention FLOPs")? / effective_compute;
    let attention_memory_seconds = kv_read_bytes / hardware.memory_bandwidth_bytes_per_sec;
    let attention_time = attention_memory_seconds.max(attention_compute_seconds);

    let residual_cycles =
        timing.c0_cycles + timing.cd_cycles_per_decode * summary.decode_requests as f64;
    validate_nonnegative(residual_cycles, "residual cycles")?;
    let residual_time = residual_cycles / hardware.core_clock_hz;
    validate_nonnegative(residual_time, "residual time")?;
    let duration = dense_time + vocabulary_time + attention_time + residual_time;
    validate_positive(duration, "predicted iteration duration")?;

    Ok(Prediction {
        duration_seconds: duration,
        dense_layer_seconds: dense_time,
        vocabulary_seconds: vocabulary_time,
        attention_seconds: attention_time,
        residual_seconds: residual_time,
        prefill_tokens: summary.prefill_tokens,
        dense_effective_tokens,
        prefill_requests: summary.prefill_requests,
        decode_requests: summary.decode_requests,
        decode_context_tokens: summary.decode_context_tokens,
        kv_read_multiplier,
        dense_compute_seconds,
        vocabulary_compute_seconds,
        attention_compute_seconds,
        dense_compute_bound: dense_compute_seconds >= dense_memory_seconds,
        vocabulary_compute_bound: vocabulary_compute_seconds >= vocabulary_memory_seconds,
        attention_compute_bound: attention_compute_seconds >= attention_memory_seconds,
    })
}

/// Predict a prefill-only iteration. Each slice element represents one request.
pub fn predict_prefill_step(
    model: &ModelParams,
    hardware: &HardwareParams,
    timing: &TimingCoefficients,
    chunks: &[PrefillChunk],
) -> Result<Prediction, String> {
    predict_iteration(
        model,
        hardware,
        timing,
        &BatchComposition {
            prefill_chunks: chunks.to_vec(),
            ..BatchComposition::default()
        },
    )
}

/// Predict a decode-only iteration; each request/group emits one output token.
pub fn predict_decode_step(
    model: &ModelParams,
    hardware: &HardwareParams,
    timing: &TimingCoefficients,
    requests: &[DecodeRequest],
) -> Result<Prediction, String> {
    predict_iteration(
        model,
        hardware,
        timing,
        &BatchComposition {
            decode_requests: requests.to_vec(),
            ..BatchComposition::default()
        },
    )
}

/// Return pure-decode per-output-token time (one decode iteration's duration).
/// Request-averaged TPOT across changing contexts requires averaging the
/// corresponding per-iteration predictions over the workload.
pub fn predict_tpot(
    model: &ModelParams,
    hardware: &HardwareParams,
    timing: &TimingCoefficients,
    requests: &[DecodeRequest],
) -> Result<f64, String> {
    Ok(predict_decode_step(model, hardware, timing, requests)?.duration_seconds)
}

/// Find the largest pure-decode concurrency up to `upper_bound` whose
/// per-iteration duration does not exceed `max_tpot_seconds`.
///
/// Every request is assumed to have `context_tokens`. This is a timing bound,
/// not a scheduler/KV-capacity estimate; callers supply the finite search bound.
pub fn max_concurrency_under(
    model: &ModelParams,
    hardware: &HardwareParams,
    timing: &TimingCoefficients,
    context_tokens: u64,
    max_tpot_seconds: f64,
    upper_bound: u64,
) -> Result<u64, String> {
    model.validate()?;
    hardware.validate()?;
    timing.validate()?;
    if context_tokens == 0 {
        return Err("context_tokens must be positive".to_owned());
    }
    validate_nonnegative(max_tpot_seconds, "max_tpot_seconds")?;
    if upper_bound == 0 {
        return Ok(0);
    }

    let mut low = 0u64;
    let mut high = upper_bound;
    while low < high {
        let midpoint = low + (high - low) / 2 + 1;
        let batch = BatchComposition {
            decode_requests: vec![DecodeRequest {
                context_tokens,
                count: midpoint,
            }],
            ..BatchComposition::default()
        };
        let duration = predict_iteration(model, hardware, timing, &batch)?.duration_seconds;
        if duration <= max_tpot_seconds {
            low = midpoint;
        } else {
            high = midpoint - 1;
        }
    }
    Ok(low)
}

fn checked_add(left: u128, right: u128, description: &str) -> Result<u128, String> {
    left.checked_add(right)
        .ok_or_else(|| format!("{description} overflowed u128"))
}

fn checked_mul(left: u128, right: u128, description: &str) -> Result<u128, String> {
    left.checked_mul(right)
        .ok_or_else(|| format!("{description} overflowed u128"))
}

fn count_as_f64(value: u128, description: &str) -> Result<f64, String> {
    let converted = value as f64;
    if converted.is_finite() {
        Ok(converted)
    } else {
        Err(format!(
            "{description} cannot be represented as a finite f64"
        ))
    }
}

fn validate_positive(value: f64, description: &str) -> Result<(), String> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(format!("{description} must be finite and positive"))
    }
}

fn validate_nonnegative(value: f64, description: &str) -> Result<(), String> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(format!("{description} must be finite and nonnegative"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen4_sample_model_and_hybrid() -> (ModelParams, HybridGdnQsaShape) {
        let model = ModelParams {
            hidden_size: 2048,
            num_layers: 40,
            num_query_heads: 16,
            num_kv_heads: 2,
            vocab_size: 248320,
            ffn_intermediate_size: 0,
            weight_bytes_per_parameter: 1.0,
            kv_cache_bytes_per_element: 2.0,
            moe: Some(MoeShape {
                num_experts: 256,
                top_k: 8,
                expert_intermediate_size: 512,
                num_shared_experts: 1,
                shared_expert_intermediate_size: 512,
            }),
        };
        let hybrid = HybridGdnQsaShape {
            num_gdn_layers: 30,
            num_qsa_layers: 10,
            // 30 layers * 2 * (32*128*128*4 + 8192*3*2)
            gdn_state_bytes_per_request: 30 * 2 * (32 * 128 * 128 * 4 + 8192 * 3 * 2),
            qsa_budget_tokens: 2048,
            qsa_head_dim: 256,
            indexer_compress_ratio: 0,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
        };
        (model, hybrid)
    }

    #[test]
    fn hybrid_gdn_qsa_decode_is_constant_gdn_and_capped_2048_qsa() {
        let (model, hybrid) = qwen4_sample_model_and_hybrid();
        let b512 = hybrid.decode_bytes_for_request(&model, 512).unwrap();
        let b2048 = hybrid.decode_bytes_for_request(&model, 2048).unwrap();
        let b16384 = hybrid.decode_bytes_for_request(&model, 16384).unwrap();

        assert!(b2048 > b512);
        // Without indexer growth term, QSA KV reads cap strictly at 2048 tokens and GDN is constant.
        assert_eq!(b2048, b16384);

        let hardware = HardwareParams {
            memory_bandwidth_bytes_per_sec: 3.0e12,
            peak_flops_per_sec: 989.0e12,
            reference_clock_hz: 1.83e9,
            core_clock_hz: 1.83e9,
            graph_batch_sizes: vec![1, 8, 16],
        };
        let pred = ServeCast::new(model, hardware, TimingCoefficients::default(), None)
            .unwrap()
            .with_hybrid(hybrid)
            .unwrap();
        let p2k = pred
            .predict(&BatchComposition {
                decode_requests: vec![DecodeRequest {
                    context_tokens: 2048,
                    count: 8,
                }],
                ..Default::default()
            })
            .unwrap();
        let p32k = pred
            .predict(&BatchComposition {
                decode_requests: vec![DecodeRequest {
                    context_tokens: 32768,
                    count: 8,
                }],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(p2k.attention_seconds, p32k.attention_seconds);
    }
}
