//! Deterministic bounded replay of a finite, closed ServeCast workload.
//!
//! Every request arrives at time zero. Up to `max_concurrency` requests are
//! admitted in input order, their chunked prefill iterations run as one batch,
//! and prefilled requests then run synchronized pure-decode iterations. New
//! requests are admitted only when a slot is free and no decode request is
//! pending. No queueing distribution, CTMC, KV allocator, scheduler overhead or
//! wall-clock execution is implied; all durations come from the predictor.

use serde::{Deserialize, Serialize};

use super::{BatchComposition, DecodeRequest, Prediction, PrefillChunk, ServeCast};

/// One finite request trace. Output includes the token produced at prefill.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimRequest {
    /// Stable caller-provided request identifier.
    pub id: String,
    /// New prompt tokens to process (not already cached).
    pub input_tokens: u64,
    /// Prefix already cached before the first prefill chunk.
    #[serde(default)]
    pub cached_tokens: u64,
    /// Required output tokens, including the prefilling token.
    pub output_tokens: u64,
}

impl SimRequest {
    /// Construct a request with no cached prefix and a generated identifier.
    pub fn new(index: usize, input_tokens: u64, output_tokens: u64) -> Self {
        Self {
            id: format!("request-{index}"),
            input_tokens,
            cached_tokens: 0,
            output_tokens,
        }
    }

    fn validate(&self) -> Result<(), String> {
        if self.input_tokens == 0 || self.output_tokens == 0 {
            return Err(format!(
                "request {:?} input_tokens and output_tokens must be positive",
                self.id
            ));
        }
        self.cached_tokens
            .checked_add(self.input_tokens)
            .and_then(|value| value.checked_add(self.output_tokens - 1))
            .ok_or_else(|| format!("request {:?} token counts overflow u64", self.id))?;
        Ok(())
    }
}

/// Hard scheduling and execution bounds. There are no implicit infinite loops.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimulationConfig {
    /// Maximum admitted requests; also caps prefill and decode batch sizes.
    pub max_concurrency: u64,
    /// Maximum new tokens in each request's prefill chunk.
    pub prefill_chunk_tokens: u64,
    /// Maximum number of predictor iterations before replay returns an error.
    pub max_iterations: u64,
}

impl SimulationConfig {
    fn validate(&self) -> Result<(), String> {
        if self.max_concurrency == 0 || self.prefill_chunk_tokens == 0 || self.max_iterations == 0 {
            Err("max_concurrency, prefill_chunk_tokens, and max_iterations must be positive".into())
        } else {
            Ok(())
        }
    }
}

/// Request limits checked before replay begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimulationBounds {
    /// Maximum number of requests accepted by the workload.
    pub max_requests: usize,
}

/// Completed request accounting, based on predicted rather than observed time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RequestEstimate {
    /// Input request identifier.
    pub id: String,
    /// Total predicted time from zero to output completion.
    pub latency_seconds: f64,
    /// Predicted completion of the first output token.
    pub ttft_seconds: f64,
    /// Mean predicted decode interval after the first output token.
    pub decode_tpot_seconds: f64,
    /// Input/output lengths for this request.
    pub input_tokens: u64,
    /// Number of predicted output tokens.
    pub output_tokens: u64,
}

/// One predicted GPU iteration in a replay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IterationEstimate {
    /// Zero-based predictor iteration index.
    pub index: u64,
    /// Start time obtained by summing earlier predicted iterations.
    pub start_seconds: f64,
    /// Detailed predictor components.
    pub prediction: Prediction,
}

/// Aggregate predicted metrics. These are not measured serving results.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimulationSummary {
    /// Requests completed by bounded replay.
    pub requests: usize,
    /// Total new prompt tokens.
    pub input_tokens: u128,
    /// Total output tokens including prefill-emitted tokens.
    pub output_tokens: u128,
    /// Total predicted service seconds.
    pub elapsed_seconds: f64,
    /// Generated output tokens per predicted second.
    pub output_tokens_per_sec: f64,
    /// Completed requests per predicted second.
    pub requests_per_sec: f64,
    /// Arithmetic mean over completed requests.
    pub mean_ttft_seconds: f64,
    /// Mean request decode interval, averaged over output-token opportunities.
    pub mean_decode_tpot_seconds: f64,
    /// Arithmetic mean request latency.
    pub mean_request_latency_seconds: f64,
    /// Executed predictor iterations.
    pub iterations: u64,
}

/// Complete predicted closed-workload replay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimulationReport {
    /// Provenance is explicit for direct JSON/API consumers.
    pub prediction_only: bool,
    /// Bounds and scheduler shape.
    pub config: SimulationConfig,
    /// Aggregate predicted metrics.
    pub summary: SimulationSummary,
    /// Per-request predicted service metrics.
    pub requests: Vec<RequestEstimate>,
    /// Per-iteration prediction trace.
    pub iterations: Vec<IterationEstimate>,
}

#[derive(Clone)]
struct ActiveRequest {
    index: usize,
    prefilled_tokens: u64,
    emitted_tokens: u64,
    first_token_seconds: Option<f64>,
    decode_seconds: f64,
}

/// Run an explicitly bounded finite closed workload using `ServeCast::predict`.
///
/// All supplied requests are simulated or the function returns an error; it
/// never silently drops requests or extrapolates an unfinished workload.
pub fn simulate_closed_workload(
    predictor: &ServeCast,
    requests: &[SimRequest],
    config: &SimulationConfig,
    bounds: SimulationBounds,
) -> Result<SimulationReport, String> {
    config.validate()?;
    if requests.is_empty() {
        return Err("closed workload requires at least one request".into());
    }
    if requests.len() > bounds.max_requests {
        return Err(format!(
            "workload has {} requests, exceeding max_requests={}; replay was not truncated",
            requests.len(),
            bounds.max_requests
        ));
    }
    for request in requests {
        request.validate()?;
    }

    let mut active: Vec<ActiveRequest> = Vec::new();
    let max_concurrency = usize::try_from(config.max_concurrency)
        .map_err(|_| "max_concurrency does not fit this platform's address space".to_owned())?;
    let mut completed: Vec<Option<RequestEstimate>> = vec![None; requests.len()];
    let mut next_request = 0usize;
    let mut iterations = Vec::new();
    let mut elapsed = 0.0f64;

    while next_request < requests.len() || !active.is_empty() {
        if iterations.len() as u64 >= config.max_iterations {
            return Err(format!(
                "closed workload exceeded max_iterations={}; increase the bound or reduce work",
                config.max_iterations
            ));
        }
        while next_request < requests.len()
            && active.len() < max_concurrency
            && active
                .iter()
                .all(|request| request.prefilled_tokens < requests[request.index].input_tokens)
        {
            let index = next_request;
            next_request += 1;
            active.push(ActiveRequest {
                index,
                prefilled_tokens: 0,
                emitted_tokens: 0,
                first_token_seconds: None,
                decode_seconds: 0.0,
            });
        }

        let prefill_ready = active
            .iter()
            .any(|request| request.prefilled_tokens < requests[request.index].input_tokens);
        let batch = if prefill_ready {
            BatchComposition {
                prefill_chunks: active
                    .iter()
                    .filter_map(|request| {
                        let trace = &requests[request.index];
                        let remaining = trace.input_tokens - request.prefilled_tokens;
                        (remaining > 0).then_some(PrefillChunk {
                            cached_tokens: trace.cached_tokens + request.prefilled_tokens,
                            chunk_tokens: remaining.min(config.prefill_chunk_tokens),
                        })
                    })
                    .collect(),
                ..BatchComposition::default()
            }
        } else {
            BatchComposition {
                decode_requests: active
                    .iter()
                    .map(|request| {
                        let trace = &requests[request.index];
                        DecodeRequest {
                            context_tokens: trace.cached_tokens
                                + trace.input_tokens
                                + request.emitted_tokens.saturating_sub(1),
                            count: 1,
                        }
                    })
                    .collect(),
                ..BatchComposition::default()
            }
        };
        let prediction = predictor.predict(&batch)?;
        let start = elapsed;
        elapsed += prediction.duration_seconds;
        if !elapsed.is_finite() || elapsed < start {
            return Err("predicted replay time is non-finite".into());
        }
        let iteration_index = iterations.len() as u64;

        if prefill_ready {
            for (chunk, request) in
                batch
                    .prefill_chunks
                    .iter()
                    .zip(active.iter_mut().filter(|request| {
                        request.prefilled_tokens < requests[request.index].input_tokens
                    }))
            {
                request.prefilled_tokens += chunk.chunk_tokens;
                if request.prefilled_tokens == requests[request.index].input_tokens {
                    request.emitted_tokens = 1;
                    request.first_token_seconds = Some(elapsed);
                }
            }
        } else {
            for request in &mut active {
                request.emitted_tokens += 1;
                request.decode_seconds += prediction.duration_seconds;
            }
        }
        iterations.push(IterationEstimate {
            index: iteration_index,
            start_seconds: start,
            prediction,
        });

        let mut finished = Vec::new();
        active.retain(|request| {
            if request.emitted_tokens == requests[request.index].output_tokens {
                finished.push(request.clone());
                false
            } else {
                true
            }
        });
        for request in finished {
            let trace = &requests[request.index];
            let decode_tokens = trace.output_tokens - 1;
            completed[request.index] = Some(RequestEstimate {
                id: trace.id.clone(),
                latency_seconds: elapsed,
                ttft_seconds: request
                    .first_token_seconds
                    .ok_or_else(|| "request completed without first-token timing".to_owned())?,
                decode_tpot_seconds: if decode_tokens == 0 {
                    0.0
                } else {
                    request.decode_seconds / decode_tokens as f64
                },
                input_tokens: trace.input_tokens,
                output_tokens: trace.output_tokens,
            });
        }
    }

    let requests_out = completed
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "internal replay did not complete every request".to_owned())?;
    if !elapsed.is_finite() || elapsed <= 0.0 {
        return Err("predicted replay elapsed time must be finite and positive".into());
    }
    let input_tokens = requests
        .iter()
        .map(|request| u128::from(request.input_tokens))
        .sum::<u128>();
    let output_tokens = requests
        .iter()
        .map(|request| u128::from(request.output_tokens))
        .sum::<u128>();
    let decode_opportunities = requests.iter().try_fold(0u128, |total, request| {
        total
            .checked_add(u128::from(request.output_tokens - 1))
            .ok_or_else(|| "decode-token opportunity count overflowed u128".to_owned())
    })?;
    let mean_ttft = requests_out
        .iter()
        .map(|request| request.ttft_seconds)
        .sum::<f64>()
        / requests_out.len() as f64;
    let mean_latency = requests_out
        .iter()
        .map(|request| request.latency_seconds)
        .sum::<f64>()
        / requests_out.len() as f64;
    let weighted_decode = requests_out
        .iter()
        .map(|request| request.decode_tpot_seconds * (request.output_tokens - 1) as f64)
        .sum::<f64>()
        / decode_opportunities.max(1) as f64;
    let summary = SimulationSummary {
        requests: requests_out.len(),
        input_tokens,
        output_tokens,
        elapsed_seconds: elapsed,
        output_tokens_per_sec: finite_rate(output_tokens as f64 / elapsed, "output throughput")?,
        requests_per_sec: finite_rate(requests_out.len() as f64 / elapsed, "request throughput")?,
        mean_ttft_seconds: mean_ttft,
        mean_decode_tpot_seconds: weighted_decode,
        mean_request_latency_seconds: mean_latency,
        iterations: iterations.len() as u64,
    };
    Ok(SimulationReport {
        prediction_only: true,
        config: config.clone(),
        summary,
        requests: requests_out,
        iterations,
    })
}

/// Conservative upper bound for scheduling-loop termination. It includes one
/// prefill iteration per chunk, even when another active request is beyond its
/// first token. Run this explicit check before replay when rejecting oversized
/// workloads early is useful; replay still enforces the actual bound itself.
pub fn required_iteration_bound(requests: &[SimRequest], config: &SimulationConfig) -> u64 {
    if config.prefill_chunk_tokens == 0 {
        return u64::MAX;
    }
    requests
        .iter()
        .map(|request| {
            let prefill = request.input_tokens / config.prefill_chunk_tokens
                + u64::from(request.input_tokens % config.prefill_chunk_tokens != 0);
            prefill.saturating_add(request.output_tokens.saturating_sub(1))
        })
        .fold(0u64, u64::saturating_add)
}

fn finite_rate(value: f64, description: &str) -> Result<f64, String> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("{description} is non-finite or zero"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::servecast::{HardwareParams, ModelParams, TimingCoefficients};

    fn test_predictor() -> ServeCast {
        let model = ModelParams {
            hidden_size: 16,
            num_layers: 2,
            num_query_heads: 4,
            num_kv_heads: 2,
            vocab_size: 32,
            ffn_intermediate_size: 32,
            weight_bytes_per_parameter: 2.0,
            kv_cache_bytes_per_element: 2.0,
            moe: None,
        };
        let hardware = HardwareParams {
            memory_bandwidth_bytes_per_sec: 1e12,
            peak_flops_per_sec: 1e12,
            reference_clock_hz: 1e9,
            core_clock_hz: 1e9,
            graph_batch_sizes: vec![1, 2, 4],
        };
        ServeCast::new(model, hardware, TimingCoefficients::default(), Some(0.05)).unwrap()
    }

    #[test]
    fn closed_workload_admits_full_concurrency_wave_per_prefill_step() {
        let predictor = test_predictor();
        let requests = (0..4)
            .map(|i| SimRequest::new(i, 2048, 4))
            .collect::<Vec<_>>();
        let config = SimulationConfig {
            max_concurrency: 4,
            prefill_chunk_tokens: 1024,
            max_iterations: 64,
        };
        let report = simulate_closed_workload(
            &predictor,
            &requests,
            &config,
            SimulationBounds { max_requests: 4 },
        )
        .unwrap();
        // 2 batched prefill chunks (all 4 admitted at iter 0) + 3 synchronized decode steps.
        assert_eq!(report.summary.iterations, 5);
        assert_eq!(report.iterations[0].prediction.prefill_requests, 4);
        assert_eq!(report.iterations[0].prediction.prefill_tokens, 4096);
        assert_eq!(report.iterations[1].prediction.prefill_requests, 4);
        assert_eq!(report.iterations[2].prediction.decode_requests, 4);
        assert_eq!(report.iterations[4].prediction.decode_requests, 4);
    }
}
