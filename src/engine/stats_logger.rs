//! Ported from Python: `dragha_engine/engine/stats_logger.py`.
//!
//! Adaptations for a CPU-only, std-only crate:
//!
//! * `numpy.ndarray` -> `Vec<f64>`; `torch.distributed.get_rank()` -> a rank
//!   supplied by the [`StatsEngine`] trait; `LLMEngine` -> that trait, so the
//!   logger can be exercised with a mock engine in tests.
//! * `time.perf_counter()` -> [`perf_counter`], an `Instant`-based monotonic
//!   clock with a process-wide origin. Engine `step_start` / `last_step_time`
//!   values must use the same origin (call [`perf_counter`]).
//! * The global `cpu_timer` becomes an owned [`crate::timer::CPUTimer`]
//!   (`f64` seconds); `get_timers()` clearing maps to clearing that timer.
//!   CUDA timers and `NCCLMemoryStatsLogger` are not available:
//!   [`StatsLogger::_merge_cuda_timers`] returns empty maps and
//!   [`StatsLogger::log_nccl_memory`] is a no-op.
//! * `queue.SimpleQueue` + daemon thread -> `std::sync::mpsc` channel and a
//!   named worker thread; [`StatsLogger::close`] sends the `None` sentinel and
//!   joins it (and is called from `Drop`, unlike Python's explicit `close`).
//! * `Callable` payload keys become typed closures over generic [`Window`]s.

use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::OnceLock;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::engine::arg_utils::{CacheConfig, ModelConfig, ParallelConfig};
use crate::engine::engine_type::EngineType;
use crate::environ::Envs;
use crate::logger::{init_logger, Logger};
use crate::timer::CPUTimer;
use crate::utils::safe_divide;

/// Python's `time.perf_counter()`: seconds since a process-wide `Instant`.
pub fn perf_counter() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn logger() -> &'static Logger {
    static LOGGER: OnceLock<Logger> = OnceLock::new();
    LOGGER.get_or_init(|| init_logger("dragha_engine.engine.stats_logger"))
}

/// `StepStats`: per-step statistics fed into [`StatsLogger::log_step`].
#[derive(Clone, Debug, Default)]
pub struct StepStats {
    pub prompt_run: bool,
    pub num_seqs: i64,
    pub num_batched_tokens: i64,
    pub sum_seqlen_qxk: i64,
    pub max_seqlen_k: i64,
    pub min_seqlen_k: i64,
    pub attn_tflops: f64,
    /// Includes `attn_tflops`; feeds the MFU window directly.
    pub total_tflops: f64,
    pub first_token_latencies: Vec<f64>,
    pub num_cached_tokens_gpu: i64,
    pub num_generated_tokens: Option<Vec<i64>>,
    pub num_verified_tokens: Option<Vec<i64>>,
    pub predicted_accept_rates: Option<Vec<f32>>,
    pub moe_load_balance_ratio: Option<(f64, f64)>,
}

/// `Aggregates`: computed per-window / per-step values.
#[allow(non_snake_case)] // Python names `max_TTFT`, `mean_TTFT` are kept.
#[derive(Clone, Debug, Default)]
pub struct Aggregates {
    pub batch_pct: f64,
    pub cur_sps: f64,
    pub avg_sps: f64,
    pub cur_tps: f64,
    pub prompt_tps: f64,
    pub gen_tps: f64,
    pub total_prompt: i64,
    pub total_gen: i64,
    pub mfu: f64,
    pub nextn_rate: f64,
    pub nextn_rates: Vec<f64>,
    pub avg_predicted_accept_rate: f64,
    pub predicted_accept_rates: Vec<f64>,
    pub sum_accepted: Vec<i64>,
    pub sum_batched: i64,
    pub sum_total: i64,
    pub avg_vlen: f64,
    pub moe_lb: f64,
    pub gpu_cache_usage: f64,
    pub gpu_state_usage: f64,
    pub num_runnings: i64,
    pub num_pendings: i64,
    pub num_chunked: i64,
    pub num_preempted: i64,
    pub num_aborted: i64,
    pub max_TTFT: f64,
    pub mean_TTFT: f64,
    pub avg_prompt_len: f64,
    pub avg_completion_len: f64,
    pub payload_len: f64,
}

/// `(timestamp, payload, step)` as used by [`Window`].
pub type WindowEntry<T> = (f64, T, i64);
/// `engine.finished_payload` entry: `(num_finished, output_len, prompt_len,
/// payload_len)`.
pub type FinishedPayloadEntry = (f64, (i64, i64, i64, i64), i64);
/// `queue.SimpleQueue[list[str] | None]` replacement; `None` stops the worker.
pub type LogMessage = Option<Vec<String>>;

/// Python `Window`: sliding window of `(timestamp, payload, step)` tuples.
#[derive(Debug)]
pub struct Window<T> {
    pub entries: Vec<WindowEntry<T>>,
}

impl<T> Window<T> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    /// Python `__bool__`.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn append(&mut self, now: f64, payload: T, step: i64) {
        self.entries.push((now, payload, step));
    }
    pub fn trim(&mut self, step: i64, max_age: i64) {
        self.entries.retain(|e| step - e.2 <= max_age);
    }
    pub fn sum(&self, key: impl Fn(&T) -> f64) -> f64 {
        self.entries.iter().map(|(_, p, _)| key(p)).sum()
    }
}

/// Read-only/mutable surface of `LLMEngine` used by [`StatsLogger`].
///
/// The Python logger holds a back-reference to the engine; here the engine is
/// passed in as a `&mut dyn StatsEngine` so a test double can supply the same
/// data. Time fields are in [`perf_counter`] units.
pub trait StatsEngine {
    fn rank(&self) -> i64;
    fn driver_gpu_id(&self) -> i32;
    fn generate_step(&self) -> i64;
    fn step_start(&self) -> f64;
    fn last_step_interval(&self) -> f64;
    fn last_step_time(&self) -> f64;
    fn set_last_step_time(&mut self, t: f64);
    fn finished_payload(&self) -> &[FinishedPayloadEntry];
    fn set_finished_payload(&mut self, payload: Vec<FinishedPayloadEntry>);
    fn num_finished_completion(&self) -> i64;
    fn get_num_pendings(&self) -> i64;
    fn scheduler_num_free_gpu_blocks(&self) -> i64;
    /// `(count, sum_prompt_len)` for running sequences.
    fn scheduler_sum_prompt_len_running(&self) -> (i64, i64);
    /// `(count, sum_prompt_len)` for chunked sequences.
    fn scheduler_sum_prompt_len_chunked(&self) -> (i64, i64);
    fn scheduler_num_preempted_seqs(&self) -> i64;
    fn scheduler_num_aborted_seqs(&self) -> i64;
    /// `None` when there is no state manager.
    fn state_manager_num_free_blocks(&self) -> Option<i64>;
    fn build_extra_metrics_log(&self) -> Option<String>;
}

/// Python `_log_worker(q)`. `rank` replaces `dist.get_rank()`.
fn _log_worker(rx: Receiver<LogMessage>, rank: i64) {
    let log = logger();
    let mut need_sleep = true;
    while let Some(msgs) = rx.recv().ok().flatten() {
        if need_sleep {
            std::thread::sleep(Duration::from_millis(((rank % 8).max(0) * 5) as u64));
        }
        for m in &msgs {
            log.info(file!(), line!(), m);
        }
        // `Receiver` has no non-destructive emptiness check; keep the stagger.
        // FIXME(gpu): use a crossbeam receiver with `is_empty()` if available.
        need_sleep = true;
    }
}

/// Aggregated `(times, called, max_time, latest_times)` maps for CUDA timers.
pub type TimerMaps = (
    HashMap<String, f64>,
    HashMap<String, u64>,
    HashMap<String, f64>,
    HashMap<String, f64>,
);

/// `_fmt` from `_build_log_messages`: render one timer section, if non-empty.
fn _fmt(
    label: &str,
    times: &HashMap<String, f64>,
    called: &HashMap<String, u64>,
    max_t: &HashMap<String, f64>,
    lat: &HashMap<String, f64>,
    rank: i64,
    gpu_id: i32,
    step: i64,
    engine_t: f64,
) -> Option<String> {
    let mut entries: Vec<(&String, &f64)> = times.iter().collect();
    entries.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(Ordering::Equal));
    let mut items = Vec::new();
    for (n, t) in entries {
        if n == "engine_step" {
            continue;
        }
        let calls = called.get(n).copied().unwrap_or(0);
        let max_time = max_t.get(n).copied().unwrap_or(0.0);
        let latest = lat.get(n).copied().unwrap_or(0.0);
        items.push(format!(
            "{n} cur{:.1}ms/mean{:.1}ms/max{:.1}ms/{}calls/{:.1}%",
            1000.0 * latest,
            1000.0 * t / calls as f64,
            1000.0 * max_time,
            calls,
            100.0 * t / engine_t
        ));
    }
    if items.is_empty() {
        None
    } else {
        Some(format!(
            "RANK {rank}, GPU {gpu_id}, step {step}, [{label}] ({})",
            items.join(" | ")
        ))
    }
}

/// `StatsLogger`: owns all sliding-window data, timing accumulators and
/// logging state. Config values are copied from the Python config objects.
pub struct StatsLogger<'a> {
    engine: &'a mut dyn StatsEngine,
    max_num_batched_tokens: i64,
    max_num_seqs: i64,
    model_parallel_size: i64,
    num_gpu_blocks: i64,
    num_state_seqs: i64,
    engine_type: EngineType,
    tflops_limit: f64,

    prompt_tokens: Window<i64>,
    generation_tokens: Window<(Vec<i64>, i64, i64)>,
    verified_tokens: Window<(Option<Vec<i64>>, Option<Vec<f32>>)>,
    moe_lb: Window<(f64, f64)>,
    tflops: Window<f64>,

    last_logging_time: f64,
    last_logging_step: i64,
    cpu_timer: CPUTimer,
    log_tx: Option<Sender<LogMessage>>,
    log_thread: Option<JoinHandle<()>>,
    prefill_cached_tokens: VecDeque<(i64, i64)>,
}

impl<'a> StatsLogger<'a> {
    /// Python `StatsLogger.__init__`.
    pub fn new(
        engine: &'a mut dyn StatsEngine,
        model_config: &ModelConfig,
        parallel_config: &ParallelConfig,
        cache_config: &CacheConfig,
        engine_type: EngineType,
        tflops_limit: f64,
    ) -> Self {
        let (tx, rx) = mpsc::channel();
        let rank = engine.rank();
        let handle = std::thread::Builder::new()
            .name("stats_log_worker".to_string())
            .spawn(move || _log_worker(rx, rank))
            .expect("failed to spawn stats_log_worker");
        Self {
            engine,
            max_num_batched_tokens: model_config.max_num_batched_tokens,
            max_num_seqs: model_config.max_num_seqs,
            model_parallel_size: parallel_config.model_parallel_size,
            num_gpu_blocks: cache_config.num_gpu_blocks.unwrap_or(0),
            num_state_seqs: cache_config.num_state_seqs.unwrap_or(0),
            engine_type,
            tflops_limit,
            prompt_tokens: Window::new(),
            generation_tokens: Window::new(),
            verified_tokens: Window::new(),
            moe_lb: Window::new(),
            tflops: Window::new(),
            last_logging_time: 0.0,
            last_logging_step: -1,
            cpu_timer: CPUTimer::new(),
            log_tx: Some(tx),
            log_thread: Some(handle),
            prefill_cached_tokens: VecDeque::with_capacity(50),
        }
    }

    /// `_throughput(window, now, key)`: `(tokens/s, total_tokens)`, ignoring
    /// the first sample (which only marks the window start).
    fn _throughput<T>(window: &Window<T>, now: f64, key: impl Fn(&T) -> f64) -> (f64, i64) {
        if window.len() <= 1 {
            return (0.0, 0);
        }
        let total: f64 = window.entries[1..].iter().map(|(_, p, _)| key(p)).sum();
        (total / (now - window.entries[0].0), total as i64)
    }

    /// `_mfu(now)`: TFLOPs/s normalized by model parallel size and limit.
    fn _mfu(&self, _now: f64) -> f64 {
        let entries = &self.tflops.entries;
        if entries.len() <= 1 {
            return 0.0;
        }
        let total: f64 = entries.iter().map(|(_, v, _)| *v).sum();
        let tflops_per_s = (total - entries[0].1) / (entries.last().unwrap().0 - entries[0].0);
        tflops_per_s / self.model_parallel_size as f64 / self.tflops_limit
    }

    /// `_nextn_stats(agg)`: fill nextn accept rates and verified length.
    fn _nextn_stats(&self, agg: &mut Aggregates) {
        let n = Envs::dragha_engine_use_nextn_decode().max(0) as usize + 1;
        let mut accepted = vec![0i64; n];
        for (_, (gen, _, _), _) in &self.generation_tokens.entries {
            for (i, v) in gen.iter().enumerate() {
                if i < n {
                    accepted[i] += *v;
                }
            }
        }
        let mut verified = vec![0i64; n];
        let mut predicted_sum = vec![0.0_f64; n.saturating_sub(1)];
        let mut predicted_count = vec![0i64; n.saturating_sub(1)];
        let mut has_confidence = false;
        for (_, (vt, predicted_rates), _) in &self.verified_tokens.entries {
            if let Some(vt) = vt {
                for (i, v) in vt.iter().enumerate() {
                    if i < n {
                        verified[i] += *v;
                    }
                }
                if let Some(predicted_rates) = predicted_rates {
                    has_confidence = true;
                    // Include all verification tokens, including rejected ones.
                    // Initial placeholder drafts use slot 0's default confidence of 100% if verified.
                    for (i, value) in predicted_rates.iter().enumerate() {
                        if i < predicted_sum.len() && i + 1 < vt.len() {
                            predicted_sum[i] += *value as f64 * vt[i + 1] as f64;
                            predicted_count[i] += vt[i + 1];
                        }
                    }
                }
            }
        }
        agg.sum_accepted = accepted.clone();
        agg.sum_batched = self.generation_tokens.sum(|p| p.1 as f64) as i64;
        agg.sum_total = self.generation_tokens.sum(|p| p.2 as f64) as i64;
        if agg.sum_batched == 0 || n < 2 {
            return;
        }
        agg.nextn_rates = (1..n)
            .map(|i| {
                if verified[i] > 0 {
                    accepted[i] as f64 / verified[i] as f64
                } else {
                    0.0
                }
            })
            .collect();
        agg.nextn_rate = accepted[1..].iter().sum::<i64>() as f64
            / ((agg.sum_total - agg.sum_batched) as f64 + 1e-15);
        agg.avg_vlen = verified[1..].iter().sum::<i64>() as f64 / agg.sum_batched as f64;

        if has_confidence {
            let total_pred_sum: f64 = predicted_sum.iter().sum();
            let total_pred_count: i64 = predicted_count.iter().sum::<i64>().max(1);
            agg.avg_predicted_accept_rate = total_pred_sum / total_pred_count as f64;
            agg.predicted_accept_rates = predicted_sum
                .iter()
                .zip(predicted_count.iter())
                .map(|(&value, &count)| value / count.max(1) as f64)
                .collect();
        }
    }

    /// `_moe_lb_ratio()`: 1.0 when there is no data (perfect balance).
    fn _moe_lb_ratio(&self) -> f64 {
        if self.moe_lb.is_empty() {
            return 1.0;
        }
        let max_sum = self.moe_lb.sum(|p| p.1);
        let avg_sum = self.moe_lb.sum(|p| p.0);
        max_sum / avg_sum.max(1.0)
    }

    /// `(avg_prompt_len, avg_completion_len, payload_len)`.
    fn _finished_payload_stats(&self) -> (f64, f64, f64) {
        let fp = self.engine.finished_payload();
        let num_finished: i64 = fp.iter().map(|(_, p, _)| p.0).sum();
        if num_finished == 0 {
            return (0.0, 0.0, 0.0);
        }
        let completion: i64 = fp.iter().map(|(_, p, _)| p.1).sum();
        let prompt: i64 = fp.iter().map(|(_, p, _)| p.2).sum();
        let payload: i64 = fp.iter().map(|(_, p, _)| p.3).sum();
        (
            prompt as f64 / num_finished as f64,
            completion as f64 / num_finished as f64,
            if completion > 0 {
                payload as f64 / completion as f64
            } else {
                0.0
            },
        )
    }

    /// `_merge_cuda_timers()`: no CUDA timers exist in this port; returns four
    /// empty maps so `_fmt` simply emits no CUDA section.
    fn _merge_cuda_timers(&self) -> TimerMaps {
        (
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
        )
    }

    /// `_build_log_messages(s, a)`: `[stats]` line first, then timer lines.
    fn _build_log_messages(&self, s: &StepStats, a: &Aggregates) -> Vec<String> {
        let rank = self.engine.rank();
        let gpu_id = self.engine.driver_gpu_id();
        let step = self.engine.generate_step();
        let engine_t = *self.cpu_timer.base.times.get("engine_step").unwrap_or(&1e9);
        let mut lines: Vec<String> = Vec::new();

        if let Some(line) = _fmt(
            "cpu",
            &self.cpu_timer.base.times,
            &self.cpu_timer.base.called,
            &self.cpu_timer.base.max_time,
            &self.cpu_timer.base.latest_times,
            rank,
            gpu_id,
            step,
            engine_t,
        ) {
            lines.push(line);
        }
        let (cuda_times, cuda_called, cuda_max, cuda_latest) = self._merge_cuda_timers();
        if let Some(line) = _fmt(
            "cuda",
            &cuda_times,
            &cuda_called,
            &cuda_max,
            &cuda_latest,
            rank,
            gpu_id,
            step,
            engine_t,
        ) {
            lines.push(line);
        }

        let total_calc: i64 = self.prefill_cached_tokens.iter().map(|(c, _)| *c).sum();
        let gpu_cached: i64 = self.prefill_cached_tokens.iter().map(|(_, g)| *g).sum();
        let gpu_pct = gpu_cached as f64 / total_calc.max(1) as f64;

        let mut items = vec![
            format!("is_prompt {}", s.prompt_run),
            format!("cur_SPS {:.3}", a.cur_sps),
            format!("avg_SPS {:.3}", a.avg_sps),
            format!("cur_TPS {:.1}", a.cur_tps),
            format!("prompt_TPS {:.1}", a.prompt_tps),
            format!("completion_TPS {:.1}", a.gen_tps),
            format!("avg_accept_rate {:.2}%", a.nextn_rate * 100.0),
        ];
        if !a.predicted_accept_rates.is_empty() {
            items.push(format!(
                "avg_predicted_accept_rate {:.2}%",
                a.avg_predicted_accept_rate * 100.0
            ));
        }
        items.push(format!(
            "accept_rates [{}]",
            a.nextn_rates
                .iter()
                .map(|r| format!("{:.2}%", r * 100.0))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        if !a.predicted_accept_rates.is_empty() {
            items.push(format!(
                "predicted_accept_rates [{}]",
                a.predicted_accept_rates
                    .iter()
                    .map(|value| format!("{:.2}%", value * 100.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        items.extend([
            format!(
                "accepted_tokens [{}]",
                if a.sum_accepted.len() > 1 {
                    a.sum_accepted[1..]
                        .iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                } else {
                    String::new()
                }
            ),
            format!("verified_tokens {}", a.sum_total - a.sum_batched),
            format!("avg_verified_len {:.2}", a.avg_vlen),
            format!("moe_lb {:.4}", a.moe_lb),
        ]);
        items.extend([
            format!("running {}", a.num_runnings),
            format!("pending {}", a.num_pendings),
            format!("scheduled {}", s.num_seqs),
            format!("chunked {}", a.num_chunked),
            format!(
                "num_batched_tokens {}[{:.2}%]",
                s.num_batched_tokens,
                a.batch_pct * 100.0
            ),
            format!("KV_cache_usage {:.2}%", a.gpu_cache_usage * 100.0),
        ]);
        if self.engine.state_manager_num_free_blocks().is_some() {
            items.push(format!(
                "state_cache_usage {:.2}%",
                a.gpu_state_usage * 100.0
            ));
        }
        if self.engine_type == EngineType::Normal {
            let prefill_t = self
                .cpu_timer
                .base
                .times
                .get("engine_step:prefill")
                .copied()
                .unwrap_or(0.0);
            let decode_t = self
                .cpu_timer
                .base
                .times
                .get("engine_step:decode")
                .copied()
                .unwrap_or(0.0);
            let total_t = prefill_t + decode_t;
            items.push(format!(
                "prefill/decode {:.2}%/{:.2}%",
                100.0 * safe_divide(prefill_t, total_t),
                100.0 * safe_divide(decode_t, total_t)
            ));
        }
        items.extend([
            format!("prefill_caching_rate (GPU {:.2}%)", gpu_pct * 100.0),
            format!(
                "TTFT (max {:.1} ms, mean {:.1} ms)",
                a.max_TTFT, a.mean_TTFT
            ),
            format!(
                "avg_length (input {:.1}, output {:.1})",
                a.avg_prompt_len, a.avg_completion_len
            ),
            format!("finished {}", self.engine.num_finished_completion()),
            format!("preempted {}", a.num_preempted),
            format!("aborted {}", a.num_aborted),
            format!("sum_seqlen_qxk {}", s.sum_seqlen_qxk),
            format!("max_seqlen_k {}", s.max_seqlen_k),
            format!("min_seqlen_k {}", s.min_seqlen_k),
            format!("attn_TFLOPs {:.1}", s.attn_tflops),
            format!("MFU {:.3}", a.mfu),
        ]);
        let msg = format!(
            "RANK {rank}, GPU {gpu_id}, step {step}, [stats] ({})",
            items.join(" | ")
        );
        let mut out = vec![msg];
        out.extend(lines);
        out
    }

    /// `_emit_logs(msgs)`: hand messages to the fixed worker thread.
    fn _emit_logs(&self, msgs: Vec<String>) {
        if let Some(tx) = &self.log_tx {
            let _ = tx.send(Some(msgs));
        }
    }

    /// `close()`: flush queued logs and stop the worker thread. Idempotent.
    pub fn close(&mut self) {
        if let Some(tx) = self.log_tx.take() {
            let _ = tx.send(None);
        }
        if let Some(handle) = self.log_thread.take() {
            let _ = handle.join();
        }
    }

    /// `_record(s, now, gen_tokens)`: append per-step records, return batch
    /// utilization.
    fn _record(&mut self, s: &StepStats, now: f64, gen_tokens: &[i64]) -> f64 {
        let step = self.engine.generate_step();
        let batch_pct = if s.prompt_run {
            self.prompt_tokens.append(now, s.num_batched_tokens, step);
            let batch_pct = s.num_batched_tokens as f64 / self.max_num_batched_tokens as f64;
            let calc_tokens = s.num_batched_tokens + s.num_cached_tokens_gpu;
            if calc_tokens > 0 {
                let dt = now - self.engine.last_step_time();
                self.cpu_timer.base.add_time("engine_step:prefill", dt);
                if self.prefill_cached_tokens.len() == 50 {
                    self.prefill_cached_tokens.pop_front();
                }
                self.prefill_cached_tokens
                    .push_back((calc_tokens, s.num_cached_tokens_gpu));
            }
            batch_pct
        } else {
            self.generation_tokens.append(
                now,
                (gen_tokens.to_vec(), s.num_seqs, s.num_batched_tokens),
                step,
            );
            self.verified_tokens.append(
                now,
                (
                    s.num_verified_tokens.clone(),
                    s.predicted_accept_rates.clone(),
                ),
                step,
            );
            let batch_pct = s.num_batched_tokens as f64
                / (self.max_num_seqs as f64 * (1.0 + Envs::dragha_engine_use_nextn_decode() as f64));
            if s.num_seqs > 0 {
                let dt = now - self.engine.last_step_time();
                self.cpu_timer.base.add_time("engine_step:decode", dt);
            }
            batch_pct
        };
        self.tflops.append(now, s.total_tflops, step);
        if let Some((avg, max)) = s.moe_load_balance_ratio {
            if avg > 0.0 {
                self.moe_lb.append(now, (avg, max), step);
            }
        }
        batch_pct
    }

    /// `_should_log(s)`: `(should_log, logging_interval)`.
    fn _should_log(&self, _s: &StepStats) -> (bool, i64) {
        let step = self.engine.generate_step();
        let mut interval = Envs::dragha_engine_logging_interval_step();
        if interval <= 0 {
            return (false, interval);
        }
        if self.engine_type == EngineType::Prompt {
            interval = (interval / 5).max(1);
        }
        (
            step == 0 || step - self.last_logging_step >= interval,
            interval,
        )
    }

    /// `_collect(...)`: fill window + per-step aggregates into `a`;
    /// scheduler / TTFT / payload stats only on logging steps.
    fn _collect(
        &mut self,
        s: &StepStats,
        now: f64,
        gen_tokens: &[i64],
        should_log: bool,
        a: &mut Aggregates,
    ) {
        let step = self.engine.generate_step();
        if should_log {
            let (prompt_tps, total_prompt) =
                Self::_throughput(&self.prompt_tokens, now, |p| *p as f64);
            let (gen_tps, total_gen) = Self::_throughput(&self.generation_tokens, now, |p| {
                p.0.iter().sum::<i64>() as f64
            });
            a.prompt_tps = prompt_tps;
            a.total_prompt = total_prompt;
            a.gen_tps = gen_tps;
            a.total_gen = total_gen;
            a.mfu = self._mfu(now);
            self._nextn_stats(a);
            a.moe_lb = self._moe_lb_ratio();
        }

        let step_dur = if Envs::dragha_engine_zero_overhead_scheduling() && step > 0 {
            self.engine.last_step_interval()
        } else {
            now - self.engine.step_start()
        };
        a.cur_sps = 1.0 / step_dur;
        a.avg_sps = if self.last_logging_time == 0.0 {
            0.0
        } else {
            (step - self.last_logging_step) as f64 / (now - self.last_logging_time)
        };
        a.cur_tps = gen_tokens.iter().sum::<i64>() as f64 / step_dur;

        let total_gpu = self.num_gpu_blocks - 1;
        a.gpu_cache_usage =
            (total_gpu - self.engine.scheduler_num_free_gpu_blocks()) as f64 / total_gpu as f64;
        if let Some(free) = self.engine.state_manager_num_free_blocks() {
            let total_states = self.num_state_seqs - 1;
            a.gpu_state_usage = (total_states - free) as f64 / total_states as f64;
        }
        a.num_pendings = self.engine.get_num_pendings();
        a.num_runnings = self.engine.scheduler_sum_prompt_len_running().0;
        a.num_chunked = self.engine.scheduler_sum_prompt_len_chunked().0;

        if should_log {
            a.num_preempted = self.engine.scheduler_num_preempted_seqs();
            a.num_aborted = self.engine.scheduler_num_aborted_seqs();
            a.max_TTFT = s
                .first_token_latencies
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            if a.max_TTFT == f64::NEG_INFINITY {
                a.max_TTFT = 0.0;
            }
            a.mean_TTFT = if s.first_token_latencies.is_empty() {
                0.0
            } else {
                s.first_token_latencies.iter().sum::<f64>() / s.first_token_latencies.len() as f64
            };
            let (prompt, completion, payload) = self._finished_payload_stats();
            a.avg_prompt_len = prompt;
            a.avg_completion_len = completion;
            a.payload_len = payload;
        }
    }

    /// `log_nccl_memory()`: no-op; no NCCL memory stats logger in this crate.
    pub fn log_nccl_memory(&mut self) {}

    /// `log_step(s)`, decorated in Python with
    /// `cpu_timer.record("log_stats")`.
    pub fn log_step(&mut self, s: &StepStats) {
        let t0 = Instant::now();
        self._log_step_impl(s);
        self.cpu_timer
            .base
            .add_time("log_stats", t0.elapsed().as_secs_f64());
    }

    fn _log_step_impl(&mut self, s: &StepStats) {
        let now = perf_counter();
        let step = self.engine.generate_step();
        let gen_tokens = s
            .num_generated_tokens
            .clone()
            .unwrap_or_else(|| vec![s.num_batched_tokens]);

        let mut a = Aggregates::default();
        a.batch_pct = self._record(s, now, &gen_tokens);

        let (should_log, interval) = self._should_log(s);
        if should_log || interval <= 0 {
            let base_age = interval.max(0);
            let moe_age = base_age.max(Envs::dragha_engine_moe_lb_stat_interval());
            self.prompt_tokens.trim(step, base_age);
            self.generation_tokens.trim(step, base_age);
            self.verified_tokens.trim(step, base_age);
            self.tflops.trim(step, base_age);
            self.moe_lb.trim(step, moe_age);
            let kept: Vec<FinishedPayloadEntry> = {
                let fp = self.engine.finished_payload();
                fp.iter()
                    .filter(|e| step - e.2 <= base_age)
                    .cloned()
                    .collect()
            };
            self.engine.set_finished_payload(kept);
        }
        self._collect(s, now, &gen_tokens, should_log, &mut a);

        if should_log {
            let mut msgs = self._build_log_messages(s, &a);
            if let Some(extra) = self.engine.build_extra_metrics_log() {
                msgs.push(extra);
            }
            self._emit_logs(msgs);
        }

        if should_log || interval <= 0 {
            self.cpu_timer.base.clear();
            self.last_logging_time = now;
            self.last_logging_step = step;
        }
        self.engine.set_last_step_time(now);
        self.cpu_timer.base.clear_latest();
    }
}

impl<'a> Drop for StatsLogger<'a> {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct Restore(Vec<(&'static str, Option<String>)>);
    impl Restore {
        fn capture(keys: &[&'static str]) -> Self {
            Self(keys.iter().map(|k| (*k, std::env::var(k).ok())).collect())
        }
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            for (key, value) in &self.0 {
                match value {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
            crate::environ::Envs::refresh_cache();
        }
    }

    #[derive(Default)]
    struct MockEngine {
        rank: i64,
        driver_gpu_id: i32,
        generate_step: i64,
        step_start: f64,
        last_step_interval: f64,
        last_step_time: f64,
        finished_payload: Vec<FinishedPayloadEntry>,
        num_finished_completion: i64,
        pendings: i64,
        free_gpu_blocks: i64,
        state_free: Option<i64>,
        running: i64,
        chunked: i64,
        preempted: i64,
        aborted: i64,
        extra: Option<String>,
    }
    impl StatsEngine for MockEngine {
        fn rank(&self) -> i64 {
            self.rank
        }
        fn driver_gpu_id(&self) -> i32 {
            self.driver_gpu_id
        }
        fn generate_step(&self) -> i64 {
            self.generate_step
        }
        fn step_start(&self) -> f64 {
            self.step_start
        }
        fn last_step_interval(&self) -> f64 {
            self.last_step_interval
        }
        fn last_step_time(&self) -> f64 {
            self.last_step_time
        }
        fn set_last_step_time(&mut self, t: f64) {
            self.last_step_time = t;
        }
        fn finished_payload(&self) -> &[FinishedPayloadEntry] {
            &self.finished_payload
        }
        fn set_finished_payload(&mut self, payload: Vec<FinishedPayloadEntry>) {
            self.finished_payload = payload;
        }
        fn num_finished_completion(&self) -> i64 {
            self.num_finished_completion
        }
        fn get_num_pendings(&self) -> i64 {
            self.pendings
        }
        fn scheduler_num_free_gpu_blocks(&self) -> i64 {
            self.free_gpu_blocks
        }
        fn scheduler_sum_prompt_len_running(&self) -> (i64, i64) {
            (self.running, 0)
        }
        fn scheduler_sum_prompt_len_chunked(&self) -> (i64, i64) {
            (self.chunked, 0)
        }
        fn scheduler_num_preempted_seqs(&self) -> i64 {
            self.preempted
        }
        fn scheduler_num_aborted_seqs(&self) -> i64 {
            self.aborted
        }
        fn state_manager_num_free_blocks(&self) -> Option<i64> {
            self.state_free
        }
        fn build_extra_metrics_log(&self) -> Option<String> {
            self.extra.clone()
        }
    }

    fn configs() -> (ModelConfig, ParallelConfig, CacheConfig) {
        let model = ModelConfig::new(
            "m",
            "m",
            false,
            "auto",
            0,
            256,
            None,
            None,
            None,
            None,
            -1,
            "dragha_engine-model",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(0, 1, 1, 0, 0, 0, EngineType::Normal).unwrap();
        let mut cache = CacheConfig::new(128, 0.9, 0).unwrap();
        cache.num_gpu_blocks = Some(11);
        cache.num_state_seqs = Some(5);
        (model, parallel, cache)
    }

    #[test]
    fn window_trim_sum_and_bool() {
        let mut w = Window::new();
        assert!(w.is_empty());
        w.append(1.0, 10i64, 1);
        w.append(2.0, 20i64, 3);
        assert_eq!(w.len(), 2);
        assert_eq!(w.sum(|p| *p as f64), 30.0);
        w.trim(4, 1);
        assert_eq!(w.len(), 1);
        assert_eq!(w.sum(|p| *p as f64), 20.0);
    }

    #[test]
    fn throughput_and_mfu_use_first_sample_as_origin() {
        let (model, parallel, cache) = configs();
        let mut engine = MockEngine::default();
        let mut logger = StatsLogger::new(
            &mut engine,
            &model,
            &parallel,
            &cache,
            EngineType::Normal,
            10.0,
        );
        for (t, n) in [(0.0, 10), (1.0, 20), (2.0, 30)] {
            logger.prompt_tokens.append(t, n, 0);
        }
        let (sps, total) = StatsLogger::_throughput(&logger.prompt_tokens, 3.0, |p| *p as f64);
        assert_eq!(total, 50);
        assert!((sps - 50.0 / 3.0).abs() < 1e-12);
        for (t, v) in [(0.0, 1.0), (1.0, 3.0), (2.0, 5.0)] {
            logger.tflops.append(t, v, 0);
        }
        assert!((logger._mfu(3.0) - 0.4).abs() < 1e-12);
    }

    #[test]
    fn nextn_stats_and_moe_ratio() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = Restore::capture(&["DRAGHAENGINE_USE_NEXTN_DECODE"]);
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "2");
        crate::environ::Envs::refresh_cache();
        let (model, parallel, cache) = configs();
        let mut engine = MockEngine::default();
        let mut logger = StatsLogger::new(
            &mut engine,
            &model,
            &parallel,
            &cache,
            EngineType::Normal,
            10.0,
        );
        logger
            .generation_tokens
            .append(0.0, (vec![2, 3, 4], 5, 12), 0);
        logger
            .verified_tokens
            .append(0.0, (Some(vec![5, 5, 5]), Some(vec![0.7, 0.5])), 0);
        let mut agg = Aggregates::default();
        logger._nextn_stats(&mut agg);
        assert_eq!(agg.sum_accepted, vec![2, 3, 4]);
        assert_eq!(agg.sum_batched, 5);
        assert_eq!(agg.sum_total, 12);
        assert!((agg.nextn_rates[0] - 0.6).abs() < 1e-12);
        assert!((agg.nextn_rates[1] - 0.8).abs() < 1e-12);
        assert!((agg.avg_predicted_accept_rate - 0.6).abs() < 1e-6);
        assert!((agg.predicted_accept_rates[0] - 0.7).abs() < 1e-6);
        assert!((agg.predicted_accept_rates[1] - 0.5).abs() < 1e-6);
        assert_eq!(logger._moe_lb_ratio(), 1.0);
        logger.moe_lb.append(0.0, (2.0, 6.0), 0);
        assert!((logger._moe_lb_ratio() - 3.0).abs() < 1e-12);
    }

    #[test]
    fn mfu_uses_1x_tflops_limit_directly() {
        let (model, parallel, cache) = configs();
        let mut engine = MockEngine::default();
        let limit = crate::deep_cluster::hardware::get_bf16_tflops_limit()
            .unwrap_or(100)
            .max(1) as f64;
        let mut logger = StatsLogger::new(
            &mut engine,
            &model,
            &parallel,
            &cache,
            EngineType::Normal,
            limit,
        );
        assert_eq!(logger.tflops_limit, limit);
        logger.tflops.append(0.0, 0.0, 0);
        logger.tflops.append(1.0, limit, 1);
        assert!((logger._mfu(1.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn log_step_records_logs_and_resets() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = Restore::capture(&["DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING"]);
        std::env::set_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "0");
        crate::environ::Envs::refresh_cache();
        let (model, parallel, cache) = configs();
        let mut engine = MockEngine {
            driver_gpu_id: 3,
            step_start: 0.0,
            free_gpu_blocks: 5,
            state_free: Some(2),
            running: 4,
            extra: Some("extra!".to_string()),
            ..MockEngine::default()
        };
        let s = StepStats {
            prompt_run: false,
            num_seqs: 2,
            num_batched_tokens: 4,
            sum_seqlen_qxk: 42,
            max_seqlen_k: 9,
            min_seqlen_k: 1,
            attn_tflops: 1.0,
            total_tflops: 2.0,
            first_token_latencies: vec![10.0, 20.0],
            num_cached_tokens_gpu: 0,
            num_generated_tokens: Some(vec![2, 3]),
            num_verified_tokens: Some(vec![3, 3, 3]),
            predicted_accept_rates: Some(vec![0.8, 0.4]),
            moe_load_balance_ratio: Some((1.0, 2.0)),
        };
        {
            let mut logger = StatsLogger::new(
                &mut engine,
                &model,
                &parallel,
                &cache,
                EngineType::Normal,
                100.0,
            );
            logger.log_step(&s);
            assert_eq!(logger.generation_tokens.len(), 1);
            assert_eq!(logger.last_logging_step, 0);
            assert!(logger.cpu_timer.base.times.contains_key("log_stats"));
            let mut agg = Aggregates::default();
            agg.predicted_accept_rates = vec![0.8, 0.4];
            agg.avg_predicted_accept_rate = 0.6;
            agg.sum_accepted = vec![2, 2, 1];
            let msgs = logger._build_log_messages(&s, &agg);
            assert!(msgs[0].contains("[stats]"));
            assert!(msgs[0].contains("avg_accept_rate"));
            assert!(msgs[0].contains("avg_predicted_accept_rate 60.00%"));
            assert!(msgs[0].contains("predicted_accept_rates [80.00%, 40.00%]"));
            assert!(msgs[0].contains("accepted_tokens [2, 1]"));
            assert!(msgs[0].contains("scheduled 2"));
            assert!(msgs[0].contains("MFU"));
            assert!(msgs[0].contains("num_batched_tokens 4"));
            logger.close();
            logger.close(); // idempotent
        }
        assert!(engine.last_step_time > 0.0);
    }

    #[test]
    fn prompt_step_records_prefill_timer() {
        let (model, parallel, cache) = configs();
        let mut engine = MockEngine::default();
        let mut logger = StatsLogger::new(
            &mut engine,
            &model,
            &parallel,
            &cache,
            EngineType::Normal,
            100.0,
        );
        let s = StepStats {
            prompt_run: true,
            num_batched_tokens: 16,
            num_cached_tokens_gpu: 8,
            ..StepStats::default()
        };
        // `_record` records the prefill timer on every prompt step; Python's
        // `log_step` then clears all timers at the end of a logging step
        // (step == 0 here), so assert on `_record` before `log_step`.
        let now = perf_counter();
        logger._record(&s, now, &[s.num_batched_tokens]);
        assert_eq!(logger.prompt_tokens.len(), 1);
        assert_eq!(logger.prefill_cached_tokens.len(), 1);
        assert!(logger
            .cpu_timer
            .base
            .times
            .contains_key("engine_step:prefill"));
        logger.log_step(&s);
        assert!(!logger
            .cpu_timer
            .base
            .times
            .contains_key("engine_step:prefill"));
    }
}
