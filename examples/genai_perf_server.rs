//! OpenAI-compatible HTTP front end for the Rust engine, used by NVIDIA
//! GenAI-Perf.
//!
//! GenAI-Perf is a *client*: it measures TTFT / ITL / throughput by talking to
//! an OpenAI-style `/v1/completions` or `/v1/chat/completions` endpoint. This
//! example exposes the CPU-portable Qwen4-V4 topology from `LLMEngine`
//! over such an endpoint so the Rust engine can be profiled end-to-end with
//! the same tool NVIDIA uses for TensorRT-LLM / Triton:
//!
//! ```text
//! cargo run --offline --release --example genai_perf_server -- --port 8000
//! python scripts/genai_perf_qwen4.py --preset smoke
//! ```
//!
//! Design notes
//! - `std` only: the HTTP/1.1 server is a small `TcpListener` loop (the crate
//!   deliberately depends on `serde`/`serde_json` alone).
//! - One engine thread owns `LLMEngine` (sequences are `Rc<RefCell<_>>`, so the
//!   engine is not `Send`); connection threads talk to it through channels.
//! - Streaming responses emit one SSE chunk per sampled token, which is what
//!   GenAI-Perf times for ITL. Chunk text is a printable stand-in for the
//!   sampled id: this server runs the *topology*, not trained weights, so the
//!   content is irrelevant and exactly one character keeps `usage` and chunk
//!   counts aligned.
//! - `usage.prompt_tokens` counts tokens from the byte-level tokenizer, not the
//!   model's real tokenizer. Point GenAI-Perf at a production endpoint (vLLM /
//!   SGLang / TRT-LLM serving real Qwen4 weights) with
//!   `scripts/genai_perf_qwen4.py --url <host:port>` for tokenizer-accurate
//!   accounting.

use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use dragha_engine::attrdict::AttrDict;
use dragha_engine::engine::arg_utils::{CacheConfig, ModelConfig, ParallelConfig};
use dragha_engine::engine::engine_type::EngineType;
use dragha_engine::engine::llm_engine::{AddRequest, LLMEngine};
use dragha_engine::engine::profile_server::{Reply, ServeCastHttpState};
use dragha_engine::engine::scheduler::SchedulerConfig;
use dragha_engine::environ::rearm_all;
use dragha_engine::model_executor::model_loader::{ByteTokenizer, Tokenizer};
use dragha_engine::sampling_params::SamplingParams;
use serde_json::{json, Value};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ServerConfig {
    host: String,
    port: u16,
    model: String,
    served_name: String,
    vocab_size: usize,
    num_layers: usize,
    max_model_len: i64,
    max_num_seqs: i64,
    num_gpu_blocks: usize,
    explicit_num_gpu_blocks: bool,
    gpu_memory_utilization: f64,
    chunked_prefill: Option<bool>,
    max_num_batched_tokens: Option<i32>,
    disable_prefix_cache: bool,
    default_max_tokens: i32,
    max_reasoning_tokens: i32,
    max_response_tokens: i32,
    default_reasoning_effort: String,
    /// Thinking budget guard mode: `auto`, `off`, or explicit token count `N`.
    answer_room: String,
    log_stats: bool,
    /// Serve the read-only dashboard at GET / and GET /dashboard.
    dashboard_enabled: bool,
    /// Local model directory (HF `config.json` + tokenizer files).
    model_path: Option<String>,
    /// Optional local DFlash 2 drafter directory (`config.json` + `model.safetensors`).
    drafter_path: Option<String>,
    /// Optional explicit override for native Qwen4 MTP speculative steps (`0..=4`).
    mtp_spec_steps: Option<i64>,
    /// Optional explicit override for adaptive native MTP speculation depth (`DRAGHAENGINE_MTP_ADAPTIVE_K`).
    mtp_adaptive_k: Option<bool>,
    /// Optional path to frequency-calibrated hot-vocab `d2t.bin`/`d2t.json` (`DRAGHAENGINE_DRAFT_VOCAB_PATH`).
    draft_vocab_path: Option<String>,
    /// `auto` (real checkpoint) or `dummy` (synthetic weights).
    load_format: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8000,
            model: "qwen4-v4-flash-rust".to_string(),
            served_name: "qwen4-v4-flash-rust".to_string(),
            vocab_size: 1024,
            num_layers: 2,
            // GenAI-Perf's synthetic prompts are tokenized bytes here, so a
            // token prompt expands several-fold. 128K bytes covers an 8K-token
            // Qwen4 sweep with headroom.
            max_model_len: 131072,
            max_num_seqs: 256,
            num_gpu_blocks: 32768,
            explicit_num_gpu_blocks: false,
            gpu_memory_utilization: 0.9,
            chunked_prefill: None,
            max_num_batched_tokens: None,
            disable_prefix_cache: false,
            default_max_tokens: 512,
            max_reasoning_tokens: 262144,
            max_response_tokens: 262144,
            default_reasoning_effort: "off".to_string(),
            answer_room: "auto".to_string(),
            log_stats: false,
            dashboard_enabled: true,
            model_path: None,
            drafter_path: None,
            mtp_spec_steps: None,
            mtp_adaptive_k: None,
            draft_vocab_path: None,
            load_format: "dummy".to_string(),
        }
    }
}

fn env_or<T: std::str::FromStr>(name: &str, fallback: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<T>().ok())
        .unwrap_or(fallback)
}

impl ServerConfig {
    fn from_args(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut cfg = ServerConfig {
            host: std::env::var("DRAGHAENGINE_GENAI_PERF_HOST").unwrap_or(cfg_default_host()),
            port: env_or("DRAGHAENGINE_GENAI_PERF_PORT", 8000u16),
            model: std::env::var("DRAGHAENGINE_GENAI_PERF_MODEL")
                .unwrap_or_else(|_| "qwen4-v4-flash-rust".to_string()),
            num_layers: env_or("DRAGHAENGINE_GENAI_PERF_LAYERS", 2usize),
            vocab_size: env_or("DRAGHAENGINE_GENAI_PERF_VOCAB", 1024usize),
            max_model_len: env_or("DRAGHAENGINE_GENAI_PERF_MAX_MODEL_LEN", 131072i64),
            max_num_seqs: env_or("DRAGHAENGINE_GENAI_PERF_MAX_SEQS", 256i64),
            num_gpu_blocks: env_or("DRAGHAENGINE_GENAI_PERF_BLOCKS", 32768usize),
            default_max_tokens: env_or("DRAGHAENGINE_GENAI_PERF_MAX_TOKENS", 512i32),
            max_reasoning_tokens: env_or("DRAGHAENGINE_GENAI_PERF_MAX_REASONING_TOKENS", 262144i32),
            max_response_tokens: env_or("DRAGHAENGINE_GENAI_PERF_MAX_RESPONSE_TOKENS", 262144i32),
            default_reasoning_effort: std::env::var("DRAGHAENGINE_GENAI_PERF_REASONING_EFFORT")
                .unwrap_or_else(|_| "off".to_string()),
            answer_room: std::env::var("DRAGHAENGINE_ANSWER_ROOM")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| "auto".to_string()),
            log_stats: std::env::var("DRAGHAENGINE_GENAI_PERF_LOG_STATS")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
            dashboard_enabled: std::env::var("DRAGHAENGINE_GENAI_PERF_DASHBOARD")
                .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")))
                .unwrap_or(true),
            ..ServerConfig::default()
        };
        cfg.served_name = cfg.model.clone();

        let mut explicit_load_format = false;
        let mut explicit_max_model_len = std::env::var("DRAGHAENGINE_GENAI_PERF_MAX_MODEL_LEN")
            .map(|v| v.trim().parse::<i64>().is_ok())
            .unwrap_or(false);
        let mut iter = args;
        while let Some(arg) = iter.next() {
            let mut take = |name: &str| -> Result<String, String> {
                iter.next()
                    .ok_or_else(|| format!("{name} requires a value"))
            };
            match arg.as_str() {
                "--host" => cfg.host = take("--host")?,
                "--port" => {
                    cfg.port = take("--port")?
                        .parse()
                        .map_err(|_| "--port must be a u16".to_string())?
                }
                "--model" => {
                    cfg.model = take("--model")?;
                    cfg.served_name = cfg.model.clone();
                }
                "--vocab-size" => {
                    cfg.vocab_size = take("--vocab-size")?
                        .parse()
                        .map_err(|_| "--vocab-size must be a positive integer".to_string())?
                }
                "--num-layers" => {
                    cfg.num_layers = take("--num-layers")?
                        .parse()
                        .map_err(|_| "--num-layers must be a positive integer".to_string())?
                }
                "--max-model-len" => {
                    cfg.max_model_len = take("--max-model-len")?
                        .parse()
                        .map_err(|_| "--max-model-len must be an integer".to_string())?;
                    explicit_max_model_len = true;
                }
                "--max-num-seqs" => {
                    cfg.max_num_seqs = take("--max-num-seqs")?
                        .parse()
                        .map_err(|_| "--max-num-seqs must be an integer".to_string())?
                }
                "--num-gpu-blocks" => {
                    cfg.num_gpu_blocks = take("--num-gpu-blocks")?
                        .parse()
                        .map_err(|_| "--num-gpu-blocks must be an integer".to_string())?;
                    cfg.explicit_num_gpu_blocks = true;
                }
                "--gpu-memory-utilization" => {
                    cfg.gpu_memory_utilization = take("--gpu-memory-utilization")?
                        .parse()
                        .map_err(|_| "--gpu-memory-utilization must be a float".to_string())?;
                    if !(cfg.gpu_memory_utilization > 0.0 && cfg.gpu_memory_utilization < 1.0) {
                        return Err(
                            "--gpu-memory-utilization must be strictly between 0.0 and 1.0"
                                .to_string(),
                        );
                    }
                }
                "--chunked-prefill" => cfg.chunked_prefill = Some(true),
                "--no-chunked-prefill" => cfg.chunked_prefill = Some(false),
                "--max-num-batched-tokens" => {
                    let v: i32 = take("--max-num-batched-tokens")?
                        .parse()
                        .map_err(|_| "--max-num-batched-tokens must be an integer".to_string())?;
                    if v < 1 {
                        return Err("--max-num-batched-tokens must be >= 1".to_string());
                    }
                    cfg.max_num_batched_tokens = Some(v);
                }
                "--disable-prefix-cache" => cfg.disable_prefix_cache = true,
                "--default-max-tokens" => {
                    cfg.default_max_tokens = take("--default-max-tokens")?
                        .parse()
                        .map_err(|_| "--default-max-tokens must be an integer".to_string())?
                }
                "--max-reasoning-tokens" => {
                    cfg.max_reasoning_tokens = take("--max-reasoning-tokens")?
                        .parse()
                        .map_err(|_| "--max-reasoning-tokens must be an integer".to_string())?;
                    if cfg.max_reasoning_tokens < 1 {
                        return Err("--max-reasoning-tokens must be >= 1".to_string());
                    }
                }
                "--max-response-tokens" => {
                    cfg.max_response_tokens = take("--max-response-tokens")?
                        .parse()
                        .map_err(|_| "--max-response-tokens must be an integer".to_string())?;
                    if cfg.max_response_tokens < 1 {
                        return Err("--max-response-tokens must be >= 1".to_string());
                    }
                }
                "--default-reasoning-effort" => {
                    let eff = take("--default-reasoning-effort")?.trim().to_ascii_lowercase();
                    if !matches!(eff.as_str(), "off" | "low" | "high" | "xhigh") {
                        return Err("--default-reasoning-effort must be one of: off, low, high, xhigh".to_string());
                    }
                    cfg.default_reasoning_effort = eff;
                }
                "--answer-room" => {
                    let mode = take("--answer-room")?.trim().to_ascii_lowercase();
                    validate_answer_room(&mode)?;
                    cfg.answer_room = mode;
                }
                "--log-stats" => cfg.log_stats = true,
                "--disable-dashboard" => cfg.dashboard_enabled = false,
                "--model-path" | "--model-dir" => {
                    let path = take("--model-path")?;
                    if !std::path::Path::new(&path).join("config.json").is_file() {
                        return Err(format!("--model-path {path} does not contain config.json"));
                    }
                    cfg.model_path = Some(path);
                    if !explicit_load_format {
                        cfg.load_format = "auto".to_string();
                    }
                }
                "--drafter-path" => {
                    let path = take("--drafter-path")?;
                    if !std::path::Path::new(&path).join("config.json").is_file() {
                        return Err(format!("--drafter-path {path} does not contain config.json"));
                    }
                    cfg.drafter_path = Some(path);
                }
                "--mtp-spec-steps" => {
                    let raw = take("--mtp-spec-steps")?;
                    let steps = raw
                        .trim()
                        .parse::<i64>()
                        .map_err(|_| format!("--mtp-spec-steps must be an integer in 0..=4 (got '{raw}')"))?;
                    if !(0..=4).contains(&steps) {
                        return Err(format!("--mtp-spec-steps must be in 0..=4 (got {steps})"));
                    }
                    cfg.mtp_spec_steps = Some(steps);
                }
                "--mtp-adaptive-k" => {
                    cfg.mtp_adaptive_k = Some(true);
                }
                "--no-mtp-adaptive-k" => {
                    cfg.mtp_adaptive_k = Some(false);
                }
                "--draft-vocab-path" => {
                    let path = take("--draft-vocab-path")?;
                    if path.trim().is_empty() {
                        return Err("--draft-vocab-path must be a non-empty path".to_string());
                    }
                    cfg.draft_vocab_path = Some(path);
                }
                "--load-format" => {
                    let format = take("--load-format")?;
                    if !matches!(format.as_str(), "auto" | "dummy" | "cuda") {
                        return Err(format!(
                            "--load-format must be auto, dummy or cuda (got {format})"
                        ));
                    }
                    cfg.load_format = format;
                    explicit_load_format = true;
                }
                "-h" | "--help" => {
                    print_help();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown argument: {other} (try --help)")),
            }
        }
        if cfg.num_layers == 0 || cfg.vocab_size < 2 {
            return Err("--num-layers must be >= 1 and --vocab-size >= 2".to_string());
        }
        if cfg.max_num_seqs < 1 {
            return Err("--max-num-seqs must be >= 1".to_string());
        }
        validate_answer_room(&cfg.answer_room)?;
        // perf profile defaults to the model's full 1M context window unless
        // --max-model-len / DRAGHAENGINE_GENAI_PERF_MAX_MODEL_LEN explicitly set it.
        if !explicit_max_model_len
            && std::env::var("DRAGHAENGINE_PROFILE")
                .map(|v| v.trim().to_ascii_lowercase() == "perf")
                .unwrap_or(false)
        {
            cfg.max_model_len = 1_048_576;
        }
        if cfg.model_path.is_some() && cfg.load_format == "dummy" {
            return Err(
                "--model-path requires real weights; pass --load-format auto (default) or cuda"
                    .into(),
            );
        }
        if let Some(dir) = cfg.model_path.as_ref() {
            let cfg_path = std::path::Path::new(dir).join("config.json");
            if let Ok(model_cfg) =
                dragha_engine::hugging_face::model_config_loader::load_hf_model_config(&cfg_path)
            {
                let gpt = dragha_engine::model_executor::model_loader::gpt_cfg(&model_cfg);
                if let Some(layers) = gpt.get_i64("num_hidden_layers").filter(|&v| v > 0) {
                    cfg.num_layers = layers as usize;
                }
                if let Some(vocab) = gpt.get_i64("vocab_size").filter(|&v| v >= 2) {
                    cfg.vocab_size = vocab as usize;
                }
            }
        }
        Ok(cfg)
    }

    fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

fn cfg_default_host() -> String {
    "127.0.0.1".to_string()
}

fn validate_answer_room(mode: &str) -> Result<(), String> {
    let m = mode.trim().to_ascii_lowercase();
    if matches!(m.as_str(), "auto" | "off") {
        return Ok(());
    }
    match m.parse::<i32>() {
        Ok(n) if n >= 0 => Ok(()),
        _ => Err(format!(
            "--answer-room must be 'auto', 'off', or a non-negative integer (got '{mode}')"
        )),
    }
}

/// Compute reserved answer-room tokens before forcing `</think>`.
/// - `"off"` / `"0"` -> `None`
/// - `"auto"` -> if `max_tokens >= 256`, `Some((max_tokens / 3).min(512))`
/// - explicit `N` -> if `N > 0 && max_tokens > N`, `Some(N)`
fn compute_answer_room(mode: &str, max_tokens: i32) -> Option<i32> {
    let m = mode.trim().to_ascii_lowercase();
    match m.as_str() {
        "off" | "0" => None,
        "auto" => {
            if max_tokens >= 256 {
                Some((max_tokens / 3).min(512))
            } else {
                None
            }
        }
        other => match other.parse::<i32>() {
            Ok(n) if n > 0 && max_tokens > n => Some(n),
            _ => None,
        },
    }
}

fn resolve_close_think_token_id(tokenizer: Option<&Mutex<Box<dyn Tokenizer>>>) -> Option<i32> {
    let tok = tokenizer?;
    let ids = tok.lock().unwrap().encode("</think>");
    if ids.len() == 1 {
        Some(ids[0])
    } else {
        None
    }
}

fn print_help() {
    println!(
        "DraghaEngine OpenAI-compatible server (GenAI-Perf target)\n\
         \n\
         Usage: cargo run --offline --release --example genai_perf_server -- [options]\n\
         \n\
         Options:\n\
           --host <HOST>                 Bind host (default 127.0.0.1)\n\
           --port <PORT>                 Bind port (default 8000)\n\
           --model <NAME>                served model name (default qwen4-v4-flash-rust)\n\
           --model-path <DIR>            serve the checkpoint + tokenizer in DIR\n\
           --drafter-path <DIR>          enable DFlash 2 speculative decoding from DIR\n\
           --mtp-spec-steps <N>          native Qwen4 MTP speculative steps (0..=4; 0 disables)\n\
           --mtp-adaptive-k              enable EMA acceptance-gated adaptive MTP depth\n\
           --draft-vocab-path <FILE>     hot-vocab d2t.bin/d2t.json map for draft lm_head\n\
           --load-format <FMT>           auto | dummy | cuda (default dummy; auto with --model-path)\n\
           --vocab-size <N>              Synthetic vocab size (default 1024)\n\
           --num-layers <N>              V4 decoder layers (default 2)\n\
           --max-model-len <N>           Context limit (default 131072; 1048576 under perf profile)\n\
           --max-num-seqs <N>            Scheduler batch cap (default 256)\n\
           --num-gpu-blocks <N>          KV block budget (overrides VRAM auto-profile)\n\
           --gpu-memory-utilization <F>  Fraction of VRAM for weights + KV (default 0.9)\n\
           --chunked-prefill             Enable chunked prefill (default on with --max-num-batched-tokens)\n\
           --no-chunked-prefill          Disable chunked prefill\n\
           --max-num-batched-tokens <N>  Token budget per scheduler step\n\
           --disable-prefix-cache        Disable multi-turn hybrid prefix cache\n\
           --default-max-tokens <N>      max_tokens when the request omits it (default 512)\n\
           --max-reasoning-tokens <N>    Max CoT reasoning tokens per turn (default 262144)\n\
           --max-response-tokens <N>     Max final response tokens per turn (default 262144)\n\
           --default-reasoning-effort E  Default effort: off | low | high | xhigh (default off)\n\
           --answer-room <MODE>          Reserve answer tokens before </think>: auto | off | N (default auto)\n\
           --log-stats                   Enable engine step stats logging\n\
           --disable-dashboard           Disable the GET /dashboard web UI (metrics stay on)\n\
         \n\
         Environment equivalents: DRAGHAENGINE_GENAI_PERF_HOST/PORT/MODEL/VOCAB/LAYERS/\n\
         MAX_MODEL_LEN/MAX_SEQS/BLOCKS/MAX_TOKENS/LOG_STATS.\n\
         \n\
         Endpoints: GET /, GET /dashboard, GET /metrics, GET /health,\n\
         GET /v1/models, POST /v1/completions, POST /v1/chat/completions\n\
         (stream=true uses SSE), POST /predict.\n\
         \n\
         Drive it with: python scripts/genai_perf_qwen4.py --preset smoke"
    );
}

// ---------------------------------------------------------------------------
// Host load (CPU / memory / GPU), sampled for GET /metrics
// ---------------------------------------------------------------------------

/// One GPU as reported by `nvidia-smi`.
struct GpuSample {
    name: String,
    /// GPU core utilization, percent.
    util_pct: Option<f64>,
    /// Memory used / total, MiB.
    mem_used_mib: Option<f64>,
    mem_total_mib: Option<f64>,
    temperature_c: Option<f64>,
    power_draw_w: Option<f64>,
    power_limit_w: Option<f64>,
}

/// Host CPU / memory / GPU load for the dashboard. CPU and memory come from
/// procfs (Linux only; `None` elsewhere). GPU utilization comes from
/// `nvidia-smi` when the binary is on PATH; without it the GPU entry is
/// omitted and the dashboard falls back to the engine's KV-cache occupancy.
struct SystemLoad {
    cpu_pct: Option<f64>,
    load1: Option<f64>,
    load5: Option<f64>,
    load15: Option<f64>,
    cpu_count: usize,
    mem_total_mib: Option<f64>,
    mem_used_mib: Option<f64>,
    gpus: Vec<GpuSample>,
}

impl SystemLoad {
    fn sample() -> Self {
        let mut load = Self {
            cpu_pct: None,
            load1: None,
            load5: None,
            load15: None,
            cpu_count: 0,
            mem_total_mib: None,
            mem_used_mib: None,
            gpus: Vec::new(),
        };
        load.sample_cpu();
        load.sample_memory();
        load.sample_gpus();
        load
    }

    fn sample_cpu(&mut self) {
        // Load averages: cheap, always available on Linux.
        if let Ok(text) = std::fs::read_to_string("/proc/loadavg") {
            let mut parts = text.split_whitespace();
            self.load1 = parts.next().and_then(|v| v.parse().ok());
            self.load5 = parts.next().and_then(|v| v.parse().ok());
            self.load15 = parts.next().and_then(|v| v.parse().ok());
        }
        self.cpu_count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0);
        // Busy percentage from two /proc/stat snapshots ~120 ms apart. Only
        // the /metrics handler samples, and its result is cached for
        // SYSTEM_LOAD_INTERVAL, so the brief sleep is acceptable.
        if let Some(busy) = cpu_busy_pct_sampled() {
            self.cpu_pct = Some(busy);
        }
    }

    fn sample_memory(&mut self) {
        let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
            return;
        };
        let mut fields: HashMap<&str, f64> = HashMap::new();
        for line in text.lines() {
            if let Some((key, value)) = line.split_once(':') {
                if let Some(kib) = value
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                {
                    fields.insert(key.trim(), kib);
                }
            }
        }
        let Some(total) = fields.get("MemTotal").copied() else {
            return;
        };
        self.mem_total_mib = Some(total / 1024.0);
        // "used" = total - available, falling back to the `free(1)` accounting
        // (total - free - buffers - cache - reclaimable) when MemAvailable is
        // missing.
        let fallback = fields.get("MemFree").copied().unwrap_or(0.0)
            + fields.get("Buffers").copied().unwrap_or(0.0)
            + fields.get("Cached").copied().unwrap_or(0.0)
            + fields.get("SReclaimable").copied().unwrap_or(0.0);
        let avail = fields.get("MemAvailable").copied().unwrap_or(fallback);
        self.mem_used_mib = Some((total - avail).max(0.0) / 1024.0);
    }

    fn sample_gpus(&mut self) {
        // One query for all GPUs; `nvidia-smi` exits non-zero when no driver
        // or no GPU is present, which simply leaves `gpus` empty.
        let Ok(output) = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ])
            .output()
        else {
            return;
        };
        if !output.status.success() {
            return;
        }
        let Ok(text) = String::from_utf8(output.stdout) else {
            return;
        };
        let num = |s: &str| -> Option<f64> {
            let s = s.trim();
            if s.is_empty() || s.starts_with('[') || s.eq_ignore_ascii_case("N/A") {
                return None;
            }
            s.parse().ok()
        };
        for line in text.lines() {
            let cols: Vec<&str> = line.split(',').collect();
            let (Some(name), Some(rest)) = (cols.first(), cols.get(1..)) else {
                continue;
            };
            self.gpus.push(GpuSample {
                name: name.trim().to_string(),
                util_pct: rest.first().and_then(|v| num(v)),
                mem_used_mib: rest.get(1).and_then(|v| num(v)),
                mem_total_mib: rest.get(2).and_then(|v| num(v)),
                temperature_c: rest.get(3).and_then(|v| num(v)),
                power_draw_w: rest.get(4).and_then(|v| num(v)),
                power_limit_w: rest.get(5).and_then(|v| num(v)),
            });
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "cpu_pct": self.cpu_pct,
            "load1": self.load1,
            "load5": self.load5,
            "load15": self.load15,
            "cpu_count": self.cpu_count,
            "mem_total_mib": self.mem_total_mib,
            "mem_used_mib": self.mem_used_mib,
            "gpus": self.gpus.iter().map(|g| json!({
                "name": g.name,
                "util_pct": g.util_pct,
                "mem_used_mib": g.mem_used_mib,
                "mem_total_mib": g.mem_total_mib,
                "temperature_c": g.temperature_c,
                "power_draw_w": g.power_draw_w,
                "power_limit_w": g.power_limit_w,
            })).collect::<Vec<_>>(),
        })
    }
}

/// Busy CPU percentage from two `/proc/stat` snapshots ~120 ms apart.
fn cpu_busy_pct_sampled() -> Option<f64> {
    let read = || -> Option<(f64, f64)> {
        let line = std::fs::read_to_string("/proc/stat").ok()?.lines().next()?.to_string();
        let mut cols = line.split_whitespace();
        cols.next()?; // "cpu"
        let mut vals = Vec::new();
        for c in cols {
            vals.push(c.parse::<f64>().ok()?);
        }
        // user nice system idle iowait irq softirq steal ...
        let get = |i: usize| vals.get(i).copied().unwrap_or(0.0);
        let idle = get(3) + get(4);
        let total: f64 = vals.iter().sum();
        Some((idle, total))
    };
    let (idle0, total0) = read()?;
    std::thread::sleep(Duration::from_millis(120));
    let (idle1, total1) = read()?;
    let d_total = total1 - total0;
    let d_idle = idle1 - idle0;
    if d_total <= 0.0 {
        return None;
    }
    Some(((1.0 - d_idle / d_total) * 100.0).clamp(0.0, 100.0))
}

// ---------------------------------------------------------------------------
// Engine thread protocol
// ---------------------------------------------------------------------------

struct EngineJob {
    request_id: String,
    prompt: Vec<i32>,
    max_tokens: i32,
    min_tokens: Option<i32>,
    temperature: f64,
    top_p: f64,
    top_k: Option<i32>,
    presence_penalty: f64,
    frequency_penalty: f64,
    repetition_penalty: f64,
    ignore_eos: bool,
    seed: Option<i64>,
    think_budget_tokens: Option<i32>,
    close_think_token_id: Option<i32>,
    prompt_logprobs: bool,
    tx: Sender<EngineChunk>,
}

struct EngineChunk {
    token_id: i32,
    finished: bool,
    finish_reason: Option<String>,
    cached_tokens: usize,
    prompt_logprobs: Option<Vec<f32>>,
}

enum EngineMsg {
    Submit(EngineJob),
}

/// Scheduler snapshot published by the engine thread for GET /metrics. The
/// engine owns `LLMEngine` behind the `EngineMsg` channel, so the loop copies
/// these atomics out after every step; the HTTP side only ever reads them.
#[derive(Default)]
struct EngineLiveStats {
    /// Sequences whose prompt is not fully prefilled yet (queued or mid
    /// chunked prefill).
    prefill: AtomicUsize,
    /// Sequences actively decoding.
    running: AtomicUsize,
    /// Unfinished sequences in the engine (prefill + running + prompted).
    active: AtomicUsize,
    /// Cumulative prompt tokens processed by prefill steps; the dashboard
    /// differentiates it between polls for live prefill tok/s.
    prefilled_tokens: AtomicU64,
    /// KV-cache blocks in use / total.
    kv_used_blocks: AtomicUsize,
    kv_total_blocks: AtomicUsize,
}

fn publish_engine_live(engine: &LLMEngine, live: &EngineLiveStats) {
    let sched = &engine.scheduler;
    // A sequence is "in prefill" until its prompt is fully in the KV cache:
    // queued in `waiting`, mid chunked prefill in `prefill_inflight`, or
    // finished prefilling but not yet decoding (`prompted`).
    let prefill = sched
        .waiting
        .iter()
        .chain(sched.prefill_inflight.iter())
        .chain(sched.prompted.iter().map(|(s, _)| s))
        .filter(|seq| {
            let seq = seq.borrow();
            seq.cache.num_tokens < seq.get_len()
        })
        .count();
    live.prefill.store(prefill, Ordering::Relaxed);
    live.running.store(sched.running.len(), Ordering::Relaxed);
    live.active.store(sched.get_num_unfinished_seqs(), Ordering::Relaxed);
    live.prefilled_tokens.store(
        sched.total_prefill_tokens.max(0) as u64,
        Ordering::Relaxed,
    );
    let bm = engine.block_manager.lock().unwrap();
    live.kv_used_blocks
        .store(bm.num_blocks.saturating_sub(bm.get_num_free_blocks()), Ordering::Relaxed);
    live.kv_total_blocks.store(bm.num_blocks, Ordering::Relaxed);
}

fn build_v4_cfg(vocab_size: usize, n_layer: usize) -> AttrDict {
    let mut attn_module_list: Vec<Value> = (0..n_layer)
        .map(|_| {
            json!({
                "cfg": {
                    "kv_compress_ratio": 0,
                    "sink_mode": "swa",
                    "index_topk": 0
                }
            })
        })
        .collect();
    attn_module_list.push(json!({}));

    AttrDict::from_value(json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "vocab_size": vocab_size,
        "num_hidden_layers": n_layer,
        "num_attention_heads": 4,
        "head_dim": 16,
        "hidden_size": 64,
        "q_lora_rank": 32,
        "o_lora_rank": 16,
        "o_groups": 1,
        "kv_lora_rank": 504,
        "qk_rope_head_dim": 8,
        "window_size": [32, 32],
        "use_fp4_sparse_kv": false,
        "attn_module_list": attn_module_list,
        "moe": {
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_shared_experts": 1,
            "moe_intermediate_size": 32
        }
    }))
}

fn has_hf_tokenizer_files(dir: &str) -> bool {
    let path = std::path::Path::new(dir);
    (path.join("tiktoken.model").is_file() || path.join("tokenizer.json").is_file())
        && path.join("tokenizer_config.json").is_file()
}

fn create_engine(cfg: &ServerConfig) -> Result<(LLMEngine, Option<Box<dyn Tokenizer>>), String> {
    if std::env::var_os("DRAGHAENGINE_USE_NEXTN_DECODE").is_none() {
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
    }
    if cfg.load_format == "dummy" && std::env::var_os("DRAGHAENGINE_ENFORCE_EAGER").is_none() {
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
    }
    if std::env::var_os("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS").is_none() {
        std::env::set_var(
            "DRAGHAENGINE_CPU_NUM_GPU_BLOCKS",
            cfg.num_gpu_blocks.to_string(),
        );
    }
    if let Some(drafter_dir) = cfg.drafter_path.as_deref() {
        std::env::set_var("DRAGHAENGINE_DFLASH2_PATH", drafter_dir);
    }
    if let Some(steps) = cfg.mtp_spec_steps {
        std::env::set_var("DRAGHAENGINE_MTP_SPEC_STEPS", steps.to_string());
    }
    if let Some(adaptive) = cfg.mtp_adaptive_k {
        std::env::set_var("DRAGHAENGINE_MTP_ADAPTIVE_K", if adaptive { "1" } else { "0" });
    }
    if let Some(d2t_path) = cfg.draft_vocab_path.as_deref() {
        std::env::set_var("DRAGHAENGINE_DRAFT_VOCAB_PATH", d2t_path);
    }
    rearm_all();

    let (model_cfg, model_dir, vocab_size) = match cfg.model_path.as_ref() {
        Some(dir) => {
            let cfg_path = std::path::Path::new(dir).join("config.json");
            let model_cfg =
                dragha_engine::hugging_face::model_config_loader::load_hf_model_config(&cfg_path)
                    .map_err(|e| format!("failed to load {}: {e}", cfg_path.display()))?;
            let gpt = dragha_engine::model_executor::model_loader::gpt_cfg(&model_cfg);
            let vocab = gpt.get_i64("vocab_size").unwrap_or(0).max(2) as usize;
            (model_cfg, dir.clone(), vocab)
        }
        None => (
            build_v4_cfg(cfg.vocab_size, cfg.num_layers),
            cfg.model.clone(),
            cfg.vocab_size,
        ),
    };

    let model_config = ModelConfig::new(
        &model_dir,
        &model_dir,
        false,
        &cfg.load_format,
        0,
        cfg.max_num_seqs,
        None,
        None,
        Some(cfg.max_model_len),
        cfg.max_num_batched_tokens
            .map(|v| v as i64)
            .or(Some(cfg.max_model_len)),
        0,
        &cfg.served_name,
        EngineType::Normal,
    )?;
    // A real model directory carries its own tokenizer files.
    let hf_tok = cfg
        .model_path
        .as_ref()
        .filter(|dir| has_hf_tokenizer_files(dir));
    let tokenizer: Option<Box<dyn Tokenizer>> = hf_tok.map(|dir| {
        dragha_engine::model_executor::model_loader::get_hf_tokenizer(dir, false, None, None)
    });
    let engine_tokenizer: Option<Box<dyn Tokenizer>> = match hf_tok {
        Some(dir) => Some(dragha_engine::model_executor::model_loader::get_hf_tokenizer(
            dir, false, None, None,
        )),
        None => Some(Box::new(ByteTokenizer::new(
            vocab_size as i32 - 1,
            vocab_size,
        ))),
    };
    let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal)?;
    let max_model_len_i32 = cfg.max_model_len as i32;
    let max_num_seqs_i32 = cfg.max_num_seqs as i32;
    let chunked_prefill = cfg
        .chunked_prefill
        .unwrap_or(cfg.max_num_batched_tokens.is_some());
    let max_num_batched_tokens = cfg
        .max_num_batched_tokens
        .unwrap_or_else(|| max_model_len_i32.saturating_mul(max_num_seqs_i32).min(65536));
    let scheduler = SchedulerConfig {
        max_model_len: max_model_len_i32,
        runtime_max_model_len: model_config.runtime_max_model_len as i32,
        max_num_batched_tokens,
        max_num_seqs: max_num_seqs_i32,
        stop_preempted_request: false,
        chunked_prefill,
        engine_type: EngineType::Normal,
        prefill_attempt_interval: 1,
        prefill_any_attempt_interval: 1,
        mtp_dp_sync_algorithm: "auto".to_string(),
    };
    let mut cache = CacheConfig::new(16, cfg.gpu_memory_utilization, 0)?;
    cache.enable_prefix_caching = cfg.model_path.is_some() && !cfg.disable_prefix_cache;
    if cfg.explicit_num_gpu_blocks || cfg.model_path.is_none() {
        cache.num_gpu_blocks = Some(cfg.num_gpu_blocks as i64);
    }
    let mut engine = LLMEngine::new(
        model_config,
        model_cfg,
        cache,
        parallel,
        scheduler,
        cfg.log_stats,
        EngineType::Normal,
        true,
        engine_tokenizer,
    )?;
    if cfg.model_path.is_some() && !cfg.disable_prefix_cache {
        engine.enable_hybrid_prefix_cache(256);
    }
    Ok((engine, tokenizer))
}

/// Owns the engine for the lifetime of the process. New requests are queued
/// until the engine finishes loading; the loop keeps stepping while any
/// sequence is unfinished.
fn run_engine_loop(
    rx: Receiver<EngineMsg>,
    cfg: ServerConfig,
    servecast_slot: Arc<OnceLock<Arc<RwLock<ServeCastHttpState>>>>,
    engine_ready: Arc<AtomicBool>,
    live: Arc<EngineLiveStats>,
) {
    let mut engine = match create_engine(&cfg).map(|(engine, _)| engine) {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("[genai-perf-server] engine init failed: {error}");
            std::process::exit(1);
        }
    };
    let _ = servecast_slot.set(engine.servecast_http_state.clone());
    engine_ready.store(true, Ordering::Release);
    let servecast_status = engine
        .servecast_runtime
        .as_ref()
        .map(|rt| format!("{:?}", rt.scheduling))
        .unwrap_or_else(|| "disabled".to_string());
    println!(
        "[genai-perf-server] engine ready (layers={}, vocab={}, max_model_len={}, blocks={}, mtp_spec_steps={}, servecast={})",
        engine.model_metadata.n_layer,
        engine.model_metadata.vocab_size,
        cfg.max_model_len,
        engine.cache_config.num_gpu_blocks.unwrap_or(cfg.num_gpu_blocks as i64),
        dragha_engine::environ::Envs::dragha_engine_mtp_spec_steps(),
        servecast_status
    );

    let mut pending: HashMap<String, Sender<EngineChunk>> = HashMap::new();
    let mut consecutive_empty_steps = 0usize;

    loop {
        // Safety net: never leave a connection waiting if the scheduler drained
        // without emitting a terminal output for its sequence.
        if !engine.has_unfinished_requests() {
            for (_, tx) in pending.drain() {
                let _ = tx.send(EngineChunk {
                    token_id: -1,
                    finished: true,
                    finish_reason: Some("stop".to_string()),
                    cached_tokens: 0,
                    prompt_logprobs: None,
                });
            }
        }

        // Publish scheduler/KV state for GET /metrics before blocking on the
        // channel, so an idle engine reads as zeros.
        publish_engine_live(&engine, &live);

        // When the engine is busy, drain queued submissions without sleeping so
        // consecutive decode steps run back-to-back. When idle, block without
        // burning CPU.
        let mut next_msg = if engine.has_unfinished_requests() {
            match rx.try_recv() {
                Ok(msg) => Some(msg),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(msg) => Some(msg),
                Err(_) => break,
            }
        };

        let mut disconnected = false;
        while let Some(msg) = next_msg {
            let EngineMsg::Submit(job) = msg;
            let params = build_job_sampling_params(&job);
            let params = match params {
                Ok(params) => params,
                Err(error) => {
                    let _ = job.tx.send(EngineChunk {
                        token_id: -1,
                        finished: true,
                        finish_reason: Some(format!("invalid_sampling_params: {error}")),
                        cached_tokens: 0,
                        prompt_logprobs: None,
                    });
                    next_msg = match rx.try_recv() {
                        Ok(msg) => Some(msg),
                        Err(mpsc::TryRecvError::Empty) => None,
                        Err(mpsc::TryRecvError::Disconnected) => {
                            disconnected = true;
                            None
                        }
                    };
                    continue;
                }
            };
            pending.insert(job.request_id.clone(), job.tx);
            let add = engine.add_request(AddRequest {
                request_id: job.request_id.clone(),
                sampling_params: Some(params),
                prompt_token_ids: job.prompt,
                enqueue: true,
                ..Default::default()
            });
            // `Ok(None)` means the engine rejected the prompt (invalid token
            // id); `Err` is a hard failure. Either way the client must not
            // wait forever for a sequence that was never scheduled.
            let rejection = match add {
                Ok(Some(_)) => None,
                Ok(None) => Some("request_rejected".to_string()),
                Err(error) => Some(format!("engine_error: {error}")),
            };
            if let Some(reason) = rejection {
                if let Some(tx) = pending.remove(&job.request_id) {
                    let _ = tx.send(EngineChunk {
                        token_id: -1,
                        finished: true,
                        finish_reason: Some(reason),
                        cached_tokens: 0,
                        prompt_logprobs: None,
                    });
                }
            }
            next_msg = match rx.try_recv() {
                Ok(msg) => Some(msg),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    None
                }
            };
        }
        if disconnected {
            break;
        }

        if !engine.has_unfinished_requests() {
            continue;
        }

        match engine.step() {
            Ok(mut outputs) => {
                if outputs.is_empty() {
                    // Mirror entrypoints::llm: a deferred decode may leave a
                    // step empty; flush before declaring no progress.
                    if let Ok(flushed) = engine.flush_inflight_reqs() {
                        if !flushed.is_empty() {
                            outputs = flushed;
                        }
                    }
                }
                if outputs.is_empty() {
                    consecutive_empty_steps += 1;
                    if consecutive_empty_steps >= 10_000 {
                        eprintln!(
                            "[genai-perf-server] engine made no progress for {consecutive_empty_steps} consecutive steps; failing {} pending request(s)",
                            pending.len()
                        );
                        let ids: Vec<String> = pending.keys().cloned().collect();
                        for (_, tx) in pending.drain() {
                            let _ = tx.send(EngineChunk {
                                token_id: -1,
                                finished: true,
                                finish_reason: Some(
                                    "engine_no_progress: scheduler made no progress".to_string(),
                                ),
                                cached_tokens: 0,
                                prompt_logprobs: None,
                            });
                        }
                        if !ids.is_empty() {
                            engine.abort_request(&ids);
                        }
                        consecutive_empty_steps = 0;
                    }
                } else {
                    consecutive_empty_steps = 0;
                }
                let mut disconnected: Vec<String> = Vec::new();
                for output in outputs {
                    let cached_tokens = if output.finished {
                        engine.take_request_cached_tokens(&output.request_id)
                    } else {
                        0
                    };
                    if let Some(tx) = pending.get(&output.request_id) {
                        if tx
                            .send(EngineChunk {
                                token_id: output.token_id,
                                finished: output.finished,
                                finish_reason: output.finish_reason.clone(),
                                cached_tokens,
                                prompt_logprobs: output.prompt_logprobs.clone(),
                            })
                            .is_err()
                        {
                            disconnected.push(output.request_id.clone());
                        }
                    }
                    if output.finished {
                        if cfg.log_stats {
                            if let Some(st) = engine.hybrid_prefix_cache_stats() {
                                println!(
                                    "[genai-perf-server] finished={} cached_tokens={} prefix_cache(hits={}, misses={}, evictions={}, entries={}, pinned_blocks={}, reused_tokens={})",
                                    output.request_id,
                                    cached_tokens,
                                    st.hits,
                                    st.misses,
                                    st.evictions,
                                    st.entries,
                                    st.pinned_blocks,
                                    st.cached_tokens_reused
                                );
                            }
                        }
                        pending.remove(&output.request_id);
                    }
                }
                if !disconnected.is_empty() {
                    // The HTTP side hung up (GenAI-Perf cancels stragglers);
                    // reclaim its KV blocks instead of generating into a void.
                    for id in &disconnected {
                        pending.remove(id);
                    }
                    let (aborted, _tokens) = engine.abort_request(&disconnected);
                    if aborted > 0 && cfg.log_stats {
                        println!("[genai-perf-server] aborted {aborted} disconnected request(s)");
                    }
                }
            }
            Err(error) => {
                eprintln!("[genai-perf-server] engine step failed: {error}");
                for (_, tx) in pending.drain() {
                    let _ = tx.send(EngineChunk {
                        token_id: -1,
                        finished: true,
                        finish_reason: Some(format!("engine_error: {error}")),
                        cached_tokens: 0,
                        prompt_logprobs: None,
                    });
                }
            }
        }
    }

    for (_, tx) in pending.drain() {
        let _ = tx.send(EngineChunk {
            token_id: -1,
            finished: true,
            finish_reason: Some("server_shutdown".to_string()),
            cached_tokens: 0,
            prompt_logprobs: None,
        });
    }
}

// ---------------------------------------------------------------------------
// HTTP plumbing
// ---------------------------------------------------------------------------

struct HttpRequest {
    method: String,
    target: String,
    body: Vec<u8>,
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn decode_chunked_body(raw: &[u8], max_bytes: usize) -> io::Result<Option<Vec<u8>>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let Some(rel_end) = find_subslice(&raw[pos..], b"\r\n") else {
            return Ok(None);
        };
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_end])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad chunk size"))?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk hex"))?;
        pos += rel_end + 2;
        if chunk_len == 0 {
            if pos + 2 <= raw.len() && &raw[pos..pos + 2] == b"\r\n" {
                return Ok(Some(out));
            }
            if let Some(tr_end) = find_subslice(&raw[pos..], b"\r\n\r\n") {
                let _ = pos + tr_end + 4;
                return Ok(Some(out));
            }
            return Ok(None);
        }
        if out.len().saturating_add(chunk_len) > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "chunked request body too large",
            ));
        }
        if pos + chunk_len + 2 > raw.len() {
            return Ok(None);
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len + 2;
    }
}

fn read_request(stream: &mut TcpStream) -> io::Result<Option<HttpRequest>> {
    let mut buffer = Vec::with_capacity(8192);
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        let read = stream.read(&mut chunk)?;
        if read == 0 {
            return Ok(None);
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(pos) = find_subslice(&buffer, b"\r\n\r\n") {
            break pos + 4;
        }
        if buffer.len() > MAX_HEADER_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "request headers too large",
            ));
        }
    };

    let head = String::from_utf8_lossy(&buffer[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let target = parts.next().unwrap_or("/").to_string();
    if method.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "malformed request line",
        ));
    }

    let mut content_length = 0usize;
    let mut is_chunked = false;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let hdr = name.trim();
            if hdr.eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "bad Content-Length")
                })?;
            } else if hdr.eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }
    if content_length > MAX_BODY_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "request body too large",
        ));
    }

    let body = if is_chunked {
        let mut raw_body = buffer[header_end..].to_vec();
        loop {
            if let Some(decoded) = decode_chunked_body(&raw_body, MAX_BODY_BYTES)? {
                break decoded;
            }
            let read = stream.read(&mut chunk)?;
            if read == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "incomplete chunked body",
                ));
            }
            raw_body.extend_from_slice(&chunk[..read]);
        }
    } else {
        let mut body = buffer[header_end..].to_vec();
        while body.len() < content_length {
            let read = stream.read(&mut chunk)?;
            if read == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..read]);
        }
        body.truncate(content_length);
        body
    };

    Ok(Some(HttpRequest {
        method,
        target,
        body,
    }))
}

fn write_options_preflight(stream: &mut TcpStream) -> io::Result<()> {
    let head = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

fn write_json(stream: &mut TcpStream, status: u16, body: &Value) -> io::Result<()> {
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    write_response(stream, status, "application/json", &payload)
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    payload: &[u8],
) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        payload.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(payload)?;
    stream.flush()
}

fn write_error(stream: &mut TcpStream, status: u16, message: &str) -> io::Result<()> {
    write_json(
        stream,
        status,
        &json!({"error": {"message": message, "type": "invalid_request_error"}}),
    )
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// One printable character per sampled token.
fn token_text(token_id: i32) -> String {
    let byte = token_id.rem_euclid(95) as u8 + 32;
    (byte as char).to_string()
}

fn openai_finish_reason(raw: Option<&str>) -> String {
    match raw {
        Some("length") => "length".to_string(),
        Some("abort") => "stop".to_string(),
        Some("prompt_length_exceeded") => "length".to_string(),
        Some(other) if !other.is_empty() && !other.contains(' ') => "stop".to_string(),
        _ => "stop".to_string(),
    }
}

// ---------------------------------------------------------------------------
// Request parsing
// ---------------------------------------------------------------------------

struct PromptSpec {
    prompt_ids: Vec<i32>,
    max_tokens: i32,
    min_tokens: Option<i32>,
    max_reasoning_tokens: usize,
    max_response_tokens: usize,
    temperature: f64,
    top_p: f64,
    top_k: Option<i32>,
    presence_penalty: f64,
    frequency_penalty: f64,
    repetition_penalty: f64,
    ignore_eos: bool,
    seed: Option<i64>,
    think_budget_tokens: Option<i32>,
    close_think_token_id: Option<i32>,
    stream: bool,
    prompt_logprobs: bool,
    prepend_think_tag: bool,
    stop_sequences: Vec<String>,
    tool_defs: Vec<Value>,
}

/// Extract the optional OpenAI-compatible `seed` (`integer | null`).
fn extract_seed(body: &Value) -> Result<Option<i64>, String> {
    match body.get("seed") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_i64()
            .map(Some)
            .ok_or_else(|| "seed must be an integer or null".to_string()),
    }
}

fn extract_stop_sequences(body: &Value) -> Vec<String> {
    let mut out = Vec::new();
    match body.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => out.push(s.clone()),
        Some(Value::Array(items)) => {
            for item in items.iter().take(16) {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        out.push(s.to_string());
                    }
                }
            }
        }
        _ => {}
    }
    out
}

fn extract_chat_prompt(body: &Value) -> Result<String, String> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "messages must be an array".to_string())?;
    if messages.is_empty() {
        return Err("messages must not be empty".to_string());
    }
    let mut text = String::new();
    for (index, message) in messages.iter().enumerate() {
        if index > 0 {
            text.push('\n');
        }
        match message.get("content") {
            None | Some(Value::Null) => {}
            Some(Value::String(value)) => text.push_str(value),
            Some(Value::Array(parts)) => {
                for part in parts {
                    if let Some(value) = part.get("text").and_then(Value::as_str) {
                        text.push_str(value);
                    }
                }
            }
            Some(_) => return Err("message content must be a string, array, or null".to_string()),
        }
        if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&call.to_string());
            }
        }
    }
    Ok(text)
}

fn extract_completion_prompt(body: &Value) -> Result<Option<Vec<i32>>, String> {
    let prompt = body
        .get("prompt")
        .ok_or_else(|| "prompt is required".to_string())?;
    match prompt {
        Value::String(_) => Ok(None),
        Value::Array(values) => {
            if values.iter().all(|v| v.as_i64().is_some()) {
                let ids: Vec<i32> = values
                    .iter()
                    .map(|v| v.as_i64().unwrap_or(-1) as i32)
                    .collect();
                if ids.iter().any(|&id| id < 0) {
                    return Err("prompt token ids must be non-negative".to_string());
                }
                Ok(Some(ids))
            } else if let Some(first) = values.first() {
                match first {
                    Value::String(_) => Ok(None),
                    _ => Err("prompt arrays must contain strings or token ids".to_string()),
                }
            } else {
                Err("prompt must not be empty".to_string())
            }
        }
        _ => Err("prompt must be a string or an array".to_string()),
    }
}

fn prompt_text(body: &Value, chat: bool) -> Result<String, String> {
    if chat {
        return extract_chat_prompt(body);
    }
    match body.get("prompt") {
        Some(Value::String(value)) => Ok(value.clone()),
        Some(_) => {
            // Arrays are handled as token ids by the caller; for string
            // arrays take the first element (GenAI-Perf sends one prompt).
            let prompt = body.get("prompt").and_then(Value::as_array);
            match prompt.and_then(|values| values.first()) {
                Some(Value::String(value)) => Ok(value.clone()),
                _ => Ok(String::new()),
            }
        }
        None => Err("prompt is required".to_string()),
    }
}

fn number_field(body: &Value, keys: &[&str]) -> Option<f64> {
    for key in keys {
        if let Some(value) = body.get(*key) {
            if let Some(number) = value.as_f64() {
                return Some(number);
            }
            if let Some(text) = value.as_str() {
                if let Ok(number) = text.parse::<f64>() {
                    return Some(number);
                }
            }
        }
    }
    None
}

fn build_prompt_spec(body: &Value, chat: bool, ctx: &ServerCtx) -> Result<PromptSpec, String> {
    let cfg = &ctx.cfg;
    let enable_thinking =
        chat && ctx.tokenizer.is_some() && chat_enable_thinking_with_default(body, &cfg.default_reasoning_effort);
    let prompt_ids = if !chat {
        if let Some(ids) = extract_completion_prompt(body)? {
            ids
        } else if let Some(tokenizer) = ctx.tokenizer.as_ref() {
            let text = prompt_text(body, false)?;
            let ids = tokenizer.lock().unwrap().encode(&text);
            if ids.is_empty() {
                return Err("prompt must not be empty".to_string());
            }
            ids
        } else {
            let text = prompt_text(body, false)?;
            ByteTokenizer::new(cfg.vocab_size as i32 - 1, cfg.vocab_size).encode(&text)
        }
    } else if let Some(tokenizer) = ctx.tokenizer.as_ref() {
        let text = apply_chat_template_with_default(body, &cfg.default_reasoning_effort)?;
        let ids = tokenizer.lock().unwrap().encode(&text);
        if ids.is_empty() {
            return Err("prompt must not be empty".to_string());
        }
        ids
    } else {
        let text = prompt_text(body, true)?;
        ByteTokenizer::new(cfg.vocab_size as i32 - 1, cfg.vocab_size).encode(&text)
    };
    if prompt_ids.is_empty() {
        return Err("prompt must not be empty".to_string());
    }
    if prompt_ids.len() as i64 >= cfg.max_model_len {
        return Err(format!(
            "prompt has {} tokens, but --max-model-len is {}",
            prompt_ids.len(),
            cfg.max_model_len
        ));
    }

    let req_max_reasoning = number_field(
        body,
        &["max_reasoning_tokens", "thinking_budget", "reasoning_budget"],
    )
    .map(|v| (v.max(1.0) as i64).min(cfg.max_reasoning_tokens.max(1) as i64))
    .unwrap_or(cfg.max_reasoning_tokens.max(1) as i64);
    let req_explicit_resp = number_field(body, &["max_response_tokens"])
        .map(|v| (v.max(1.0) as i64).min(cfg.max_response_tokens.max(1) as i64));
    let req_max_response = req_explicit_resp.unwrap_or(cfg.max_response_tokens.max(1) as i64);

    let explicit_total = number_field(body, &["max_tokens", "max_completion_tokens"])
        .map(|v| v.max(1.0) as i64);
    let requested = match explicit_total {
        Some(v) => v,
        None => {
            if enable_thinking {
                req_max_reasoning.saturating_add(req_max_response)
            } else if let Some(resp) = req_explicit_resp {
                resp
            } else {
                (cfg.default_max_tokens as i64).min(req_max_response)
            }
        }
    };
    let room = cfg.max_model_len - prompt_ids.len() as i64;
    let max_tokens = requested.min(room).max(1) as i32;
    let min_tokens = match body.get("min_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let m = v
                .as_i64()
                .ok_or_else(|| "min_tokens must be a non-negative integer".to_string())?;
            if m < 0 || m > i32::MAX as i64 {
                return Err(format!("min_tokens must be >= 0, got {m}"));
            }
            if m > requested {
                return Err(format!(
                    "min_tokens ({m}) cannot exceed max_tokens ({requested})"
                ));
            }
            Some((m as i32).min(max_tokens))
        }
    };

    let default_temp = if chat && enable_thinking { 0.6 } else { 0.0 };
    let default_top_p = if chat && enable_thinking { 0.95 } else { 1.0 };
    let temperature = number_field(body, &["temperature"]).unwrap_or(default_temp);
    let top_p = number_field(body, &["top_p"]).unwrap_or(default_top_p);
    let top_k = match body.get("top_k") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let k = v
                .as_i64()
                .ok_or_else(|| "top_k must be an integer (-1 or >= 1)".to_string())?;
            if k < -1 || k == 0 || k > i32::MAX as i64 {
                return Err(format!("top_k must be -1 or >= 1, got {k}"));
            }
            Some(k as i32)
        }
    };
    let presence_penalty = match body.get("presence_penalty") {
        None | Some(Value::Null) => 0.0,
        Some(v) => {
            let p = v
                .as_f64()
                .ok_or_else(|| "presence_penalty must be a number in [-2.0, 2.0]".to_string())?;
            if !p.is_finite() || !(-2.0..=2.0).contains(&p) {
                return Err(format!("presence_penalty must be in [-2.0, 2.0], got {p}"));
            }
            p
        }
    };
    let frequency_penalty = match body.get("frequency_penalty") {
        None | Some(Value::Null) => 0.0,
        Some(v) => {
            let p = v
                .as_f64()
                .ok_or_else(|| "frequency_penalty must be a number in [-2.0, 2.0]".to_string())?;
            if !p.is_finite() || !(-2.0..=2.0).contains(&p) {
                return Err(format!("frequency_penalty must be in [-2.0, 2.0], got {p}"));
            }
            p
        }
    };
    let repetition_penalty = match body.get("repetition_penalty") {
        None | Some(Value::Null) => 1.0,
        Some(v) => {
            let p = v
                .as_f64()
                .ok_or_else(|| "repetition_penalty must be a finite number > 0.0".to_string())?;
            if !p.is_finite() || p <= 0.0 {
                return Err(format!("repetition_penalty must be > 0.0, got {p}"));
            }
            p
        }
    };
    let ignore_eos = body
        .get("ignore_eos")
        .and_then(Value::as_bool)
        .unwrap_or(cfg.model_path.is_none());
    let seed = extract_seed(body)?;
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let prompt_logprobs = match body.get("prompt_logprobs") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(v)) => *v,
        Some(_) => return Err("prompt_logprobs must be a boolean".to_string()),
    };
    if prompt_logprobs && chat {
        return Err(
            "prompt_logprobs is only supported on POST /v1/completions, not chat completions"
                .to_string(),
        );
    }
    if prompt_logprobs && stream {
        return Err(
            "prompt_logprobs is not supported with stream=true; use stream=false".to_string(),
        );
    }
    if prompt_logprobs {
        // Mirror the scheduler prefill limit: without chunked prefill a prompt
        // longer than the batched-token budget can never be scored in one
        // prefill, so fail here instead of returning incomplete scores.
        let effective_chunked_prefill =
            cfg.chunked_prefill.unwrap_or(cfg.max_num_batched_tokens.is_some());
        let effective_max_num_batched_tokens = cfg
            .max_num_batched_tokens
            .map(|v| v as i64)
            .unwrap_or_else(|| cfg.max_model_len.saturating_mul(cfg.max_num_seqs).min(65536));
        if !effective_chunked_prefill
            && prompt_ids.len() as i64 > effective_max_num_batched_tokens
        {
            return Err(format!(
                "prompt has {} tokens, exceeding the single-prefill budget of {} with chunked prefill disabled; enable --chunked-prefill or raise --max-num-batched-tokens",
                prompt_ids.len(),
                effective_max_num_batched_tokens
            ));
        }
    }
    let stop_sequences = extract_stop_sequences(body);
    let tool_defs = body
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let think_budget_tokens = if enable_thinking {
        compute_answer_room(&cfg.answer_room, max_tokens).map(|r| (max_tokens - r).max(1))
    } else {
        None
    };
    let close_think_token_id = if think_budget_tokens.is_some() {
        ctx.close_think_token_id
    } else {
        None
    };

    Ok(PromptSpec {
        prompt_ids,
        max_tokens,
        min_tokens,
        max_reasoning_tokens: req_max_reasoning.max(1) as usize,
        max_response_tokens: req_max_response.max(1) as usize,
        temperature,
        top_p,
        top_k,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        ignore_eos,
        seed,
        think_budget_tokens,
        close_think_token_id,
        stream,
        prompt_logprobs,
        prepend_think_tag: enable_thinking,
        stop_sequences,
        tool_defs,
    })
}

// ---------------------------------------------------------------------------
// Endpoint handlers
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Dashboard stats (GET /metrics + recent-request feed for GET /dashboard)
// ---------------------------------------------------------------------------

/// Dashboard HTML, embedded so the server is a single binary (std-only, no
/// static-file plumbing). Source: examples/dashboard.html.
const DASHBOARD_HTML: &str = include_str!("dashboard.html");

const MAX_LATENCY_SAMPLES: usize = 512;
const MAX_RECENT_REQUESTS: usize = 50;

#[derive(Clone, Debug)]
struct RecentRequest {
    id: String,
    ts: u64,
    chat: bool,
    stream: bool,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    ttft_ms: Option<f64>,
    duration_ms: f64,
    status: String,
}

impl RecentRequest {
    fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "ts": self.ts,
            "chat": self.chat,
            "stream": self.stream,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "ttft_ms": self.ttft_ms,
            "duration_ms": self.duration_ms,
            "status": self.status,
        })
    }
}

/// HTTP-layer counters for the dashboard. Updated on the HTTP threads in
/// `handle_completion`. Engine scheduler state (prefill/active/KV) is not
/// reachable from here directly — the engine thread publishes it into
/// `engine_live` after every step — and host CPU/memory/GPU load is sampled
/// on demand by `snapshot`.
struct DashboardStats {
    started_unix: u64,
    started_at: Instant,
    requests_started: AtomicU64,
    requests_completed: AtomicU64,
    requests_failed: AtomicU64,
    active_requests: AtomicI64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    ttft_samples_ms: Mutex<VecDeque<f64>>,
    latency_samples_ms: Mutex<VecDeque<f64>>,
    recent: Mutex<VecDeque<RecentRequest>>,
    /// Scheduler/KV snapshot published by the engine thread.
    engine_live: Arc<EngineLiveStats>,
    /// Last host-load sample, refreshed at most every `SYSTEM_LOAD_INTERVAL`.
    system_load: Mutex<Option<(Instant, SystemLoad)>>,
}

/// Minimum gap between host-load samples (CPU% needs two /proc/stat reads).
const SYSTEM_LOAD_INTERVAL: Duration = Duration::from_secs(2);

impl DashboardStats {
    #[cfg(test)]
    fn new() -> Self {
        Self::with_engine_live(Arc::new(EngineLiveStats::default()))
    }

    fn with_engine_live(engine_live: Arc<EngineLiveStats>) -> Self {
        Self {
            started_unix: now_unix(),
            started_at: Instant::now(),
            requests_started: AtomicU64::new(0),
            requests_completed: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
            active_requests: AtomicI64::new(0),
            prompt_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            ttft_samples_ms: Mutex::new(VecDeque::new()),
            latency_samples_ms: Mutex::new(VecDeque::new()),
            recent: Mutex::new(VecDeque::new()),
            engine_live,
            system_load: Mutex::new(None),
        }
    }

    /// Host CPU/memory/GPU load as JSON, cached for `SYSTEM_LOAD_INTERVAL`.
    fn system_load_json(&self) -> Value {
        let mut cache = match self.system_load.lock() {
            Ok(guard) => guard,
            Err(_) => return SystemLoad::sample().to_json(),
        };
        let fresh = cache
            .as_ref()
            .is_some_and(|(at, _)| at.elapsed() < SYSTEM_LOAD_INTERVAL);
        if !fresh {
            *cache = Some((Instant::now(), SystemLoad::sample()));
        }
        cache
            .as_ref()
            .map(|(_, load)| load.to_json())
            .unwrap_or_else(|| SystemLoad::sample().to_json())
    }

    fn uptime_s(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64()
    }

    fn begin(&self) {
        self.requests_started.fetch_add(1, Ordering::Relaxed);
        self.active_requests.fetch_add(1, Ordering::Relaxed);
    }

    fn push_recent(&self, req: RecentRequest) {
        if let Ok(mut recent) = self.recent.lock() {
            recent.push_back(req);
            while recent.len() > MAX_RECENT_REQUESTS {
                recent.pop_front();
            }
        }
    }

    /// Record a request that never reached the engine (submit failure).
    fn record_rejected(&self, chat: bool, stream: bool, prompt_tokens: usize, started: Instant) {
        self.requests_started.fetch_add(1, Ordering::Relaxed);
        self.requests_failed.fetch_add(1, Ordering::Relaxed);
        self.push_recent(RecentRequest {
            id: "rejected".to_string(),
            ts: now_unix(),
            chat,
            stream,
            prompt_tokens,
            completion_tokens: 0,
            cached_tokens: 0,
            ttft_ms: None,
            duration_ms: started.elapsed().as_secs_f64() * 1000.0,
            status: "error".to_string(),
        });
    }

    /// Finish a request previously counted by `begin`. `status` is "ok",
    /// "error" (engine/channel failure) or "aborted" (client went away);
    /// anything other than "ok" counts as failed.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        id: &str,
        chat: bool,
        stream: bool,
        status: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        ttft_ms: Option<f64>,
        started: Instant,
    ) {
        self.active_requests.fetch_sub(1, Ordering::Relaxed);
        if status == "ok" {
            self.requests_completed.fetch_add(1, Ordering::Relaxed);
        } else {
            self.requests_failed.fetch_add(1, Ordering::Relaxed);
        }
        self.prompt_tokens.fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        self.completion_tokens
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        self.cached_tokens
            .fetch_add(cached_tokens as u64, Ordering::Relaxed);
        let duration_ms = started.elapsed().as_secs_f64() * 1000.0;
        if status == "ok" {
            if let Some(ttft) = ttft_ms {
                if let Ok(mut samples) = self.ttft_samples_ms.lock() {
                    samples.push_back(ttft);
                    while samples.len() > MAX_LATENCY_SAMPLES {
                        samples.pop_front();
                    }
                }
            }
            if let Ok(mut samples) = self.latency_samples_ms.lock() {
                samples.push_back(duration_ms);
                while samples.len() > MAX_LATENCY_SAMPLES {
                    samples.pop_front();
                }
            }
        }
        self.push_recent(RecentRequest {
            id: id.to_string(),
            ts: now_unix(),
            chat,
            stream,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            ttft_ms,
            duration_ms,
            status: status.to_string(),
        });
    }

    fn snapshot(&self, cfg: &ServerConfig, engine_ready: bool) -> Value {
        let (ttft_avg, ttft_p50, ttft_p95) = latency_summary(&self.ttft_samples_ms);
        let (lat_avg, lat_p50, lat_p95) = latency_summary(&self.latency_samples_ms);
        let ttft_n = self.ttft_samples_ms.lock().map(|s| s.len()).unwrap_or(0);
        let lat_n = self.latency_samples_ms.lock().map(|s| s.len()).unwrap_or(0);
        let recent: Vec<Value> = self
            .recent
            .lock()
            .map(|r| r.iter().rev().map(RecentRequest::to_json).collect())
            .unwrap_or_default();
        json!({
            "model": cfg.served_name,
            "engine_ready": engine_ready,
            "started_unix": self.started_unix,
            "uptime_s": self.uptime_s(),
            "totals": {
                "requests_started": self.requests_started.load(Ordering::Relaxed),
                "requests_completed": self.requests_completed.load(Ordering::Relaxed),
                "requests_failed": self.requests_failed.load(Ordering::Relaxed),
                "active_requests": self.active_requests.load(Ordering::Relaxed).max(0),
                "prompt_tokens": self.prompt_tokens.load(Ordering::Relaxed),
                "completion_tokens": self.completion_tokens.load(Ordering::Relaxed),
                "cached_tokens": self.cached_tokens.load(Ordering::Relaxed),
            },
            "latency": {
                "ttft_samples": ttft_n,
                "ttft_avg_ms": ttft_avg,
                "ttft_p50_ms": ttft_p50,
                "ttft_p95_ms": ttft_p95,
                "request_samples": lat_n,
                "request_avg_ms": lat_avg,
                "request_p50_ms": lat_p50,
                "request_p95_ms": lat_p95,
            },
            "engine": {
                "prefill_requests": self.engine_live.prefill.load(Ordering::Relaxed),
                "running_requests": self.engine_live.running.load(Ordering::Relaxed),
                "active_requests": self.engine_live.active.load(Ordering::Relaxed),
                "prefilled_tokens": self.engine_live.prefilled_tokens.load(Ordering::Relaxed),
                "kv_used_blocks": self.engine_live.kv_used_blocks.load(Ordering::Relaxed),
                "kv_total_blocks": self.engine_live.kv_total_blocks.load(Ordering::Relaxed),
            },
            "system": self.system_load_json(),
            "recent": recent,
            "config": {
                "model": cfg.model,
                "served_name": cfg.served_name,
                "load_format": cfg.load_format,
                "model_path": cfg.model_path,
                "drafter_path": cfg.drafter_path,
                "mtp_spec_steps": cfg.mtp_spec_steps,
                "effective_mtp_spec_steps": dragha_engine::environ::Envs::dragha_engine_mtp_spec_steps(),
                "effective_mtp_adaptive_k": dragha_engine::environ::Envs::dragha_engine_mtp_adaptive_k(),
                "effective_draft_vocab_path": dragha_engine::environ::Envs::dragha_engine_draft_vocab_path(),
                "effective_ssm_dtype": dragha_engine::environ::Envs::dragha_engine_ssm_dtype(),
                "effective_kv_cache_dtype": dragha_engine::environ::Envs::dragha_engine_kv_cache_dtype(),
                "effective_kv_fp4_rotate": dragha_engine::environ::Envs::dragha_engine_kv_fp4_rotate(),
                "num_layers": cfg.num_layers,
                "vocab_size": cfg.vocab_size,
                "max_model_len": cfg.max_model_len,
                "max_num_seqs": cfg.max_num_seqs,
                "num_gpu_blocks": cfg.num_gpu_blocks,
                "gpu_memory_utilization": cfg.gpu_memory_utilization,
                "chunked_prefill": cfg.chunked_prefill,
                "max_num_batched_tokens": cfg.max_num_batched_tokens,
                "disable_prefix_cache": cfg.disable_prefix_cache,
                "default_max_tokens": cfg.default_max_tokens,
                "max_reasoning_tokens": cfg.max_reasoning_tokens,
                "max_response_tokens": cfg.max_response_tokens,
                "default_reasoning_effort": cfg.default_reasoning_effort,
                "dashboard_enabled": cfg.dashboard_enabled,
            },
        })
    }
}

fn latency_summary(samples: &Mutex<VecDeque<f64>>) -> (Option<f64>, Option<f64>, Option<f64>) {
    let guard = match samples.lock() {
        Ok(g) => g,
        Err(_) => return (None, None, None),
    };
    if guard.is_empty() {
        return (None, None, None);
    }
    let mut sorted: Vec<f64> = guard.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return (None, None, None);
    }
    let avg = sorted.iter().sum::<f64>() / sorted.len() as f64;
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f64| {
        let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    (Some(avg), Some(pct(0.50)), Some(pct(0.95)))
}

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);
static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Generate a fresh non-zero per-request 64-bit seed so unseeded requests
/// draw independent RNG streams across multi-turn agentic calls.
fn next_request_seed() -> u64 {
    loop {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let seq = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mixed = splitmix64(nanos ^ splitmix64(seq));
        if mixed != 0 {
            return mixed;
        }
    }
}

fn build_job_sampling_params(job: &EngineJob) -> Result<SamplingParams, String> {
    let random_bits = if job.seed.is_none() {
        next_request_seed()
    } else {
        0
    };
    SamplingParams::builder()
        .temperature(job.temperature)
        .top_p(job.top_p)
        .top_k(job.top_k.unwrap_or(-1))
        .presence_penalty(job.presence_penalty)
        .frequency_penalty(job.frequency_penalty)
        .repetition_penalty(job.repetition_penalty)
        .max_tokens(job.max_tokens)
        .min_tokens(job.min_tokens.unwrap_or(0))
        .ignore_eos(job.ignore_eos)
        .seq_seed(job.seed.map(|s| s as u64))
        .think_budget_tokens(job.think_budget_tokens)
        .close_think_token_id(job.close_think_token_id)
        .prompt_logprobs(job.prompt_logprobs)
        .build_with_seed_randomness(random_bits)
}

struct ServerCtx {
    cfg: ServerConfig,
    engine_tx: Sender<EngineMsg>,
    /// Real HF tokenizer used for prompts and incremental detokenization.
    tokenizer: Option<Mutex<Box<dyn Tokenizer>>>,
    /// Resolved token ID for `</think>` when the tokenizer encodes it as 1 token.
    close_think_token_id: Option<i32>,
    /// Shared ServeCast HTTP state published once the engine initializes.
    servecast_state: Arc<OnceLock<Arc<RwLock<ServeCastHttpState>>>>,
    /// Becomes true once `create_engine` completes.
    engine_ready: Arc<AtomicBool>,
    /// Counters backing GET /metrics and the dashboard (includes the
    /// engine-thread scheduler snapshot).
    stats: Arc<DashboardStats>,
}

/// Incremental detokenization: re-decode the accumulated ids and commit only the
/// valid UTF-8 prefix beyond `self.text`, holding back incomplete trailing `\u{FFFD}`
/// sequences until remaining bytes arrive so multi-byte characters never duplicate.
#[derive(Default)]
struct StreamDecoder {
    ids: Vec<i32>,
    text: String,
}

impl StreamDecoder {
    fn push(&mut self, tokenizer: &Mutex<Box<dyn Tokenizer>>, token_id: i32) -> String {
        self.ids.push(token_id);
        let full = tokenizer.lock().unwrap().decode(&self.ids);
        if !full.ends_with('\u{FFFD}') {
            let delta = if let Some(delta) = full.strip_prefix(self.text.as_str()) {
                delta.to_string()
            } else {
                let common = self
                    .text
                    .char_indices()
                    .zip(full.chars())
                    .take_while(|((_, a), b)| a == b)
                    .map(|((idx, ch), _)| idx + ch.len_utf8())
                    .last()
                    .unwrap_or(0);
                full[common..].to_string()
            };
            self.ids.clear();
            self.text.clear();
            return delta;
        }
        let valid_prefix = full.trim_end_matches('\u{FFFD}');
        let delta = if let Some(delta) = valid_prefix.strip_prefix(self.text.as_str()) {
            let delta = delta.to_string();
            self.text.push_str(&delta);
            delta
        } else {
            let common = self
                .text
                .char_indices()
                .zip(valid_prefix.chars())
                .take_while(|((_, a), b)| a == b)
                .map(|((idx, ch), _)| idx + ch.len_utf8())
                .last()
                .unwrap_or(0);
            let delta = valid_prefix[common..].to_string();
            self.text = valid_prefix.to_string();
            delta
        };
        if self.ids.len() >= 16 {
            let rem = full[self.text.len()..].to_string();
            self.ids.clear();
            self.text.clear();
            return format!("{delta}{rem}");
        }
        delta
    }
}

fn chat_reasoning_effort_with_default<'a>(body: &Value, default_effort: &'a str) -> &'a str {
    let explicit_enable = body
        .get("chat_template_kwargs")
        .and_then(|v| v.get("enable_thinking"))
        .and_then(Value::as_bool);
    let raw_effort = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .or_else(|| {
            body.get("chat_template_kwargs")
                .and_then(|v| v.get("reasoning_effort"))
                .and_then(Value::as_str)
        });
    let norm = |s: &str| match s.trim().to_ascii_lowercase().as_str() {
        "xhigh" | "max" => Some("xhigh"),
        "high" | "medium" => Some("high"),
        "low" => Some("low"),
        "off" | "none" => Some("off"),
        _ => None,
    };
    let fallback = norm(default_effort).unwrap_or("off");
    match explicit_enable {
        Some(false) => "off",
        Some(true) => raw_effort.and_then(norm).filter(|&e| e != "off").unwrap_or("high"),
        None => raw_effort.and_then(norm).unwrap_or(fallback),
    }
}

fn chat_enable_thinking_with_default(body: &Value, default_effort: &str) -> bool {
    chat_reasoning_effort_with_default(body, default_effort) != "off"
}

fn extract_message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| {
                if part.is_string() {
                    part.as_str()
                } else {
                    part.get("text").and_then(Value::as_str)
                }
            })
            .collect::<Vec<_>>()
            .join(""),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn normalize_tool_spec(tool: &Value) -> Value {
    if tool.get("type").and_then(Value::as_str) == Some("function") && tool.get("function").is_some()
    {
        tool.clone()
    } else if let Some(func) = tool.get("function") {
        json!({"type": "function", "function": func})
    } else {
        json!({"type": "function", "function": tool})
    }
}

fn render_tools_block(tools: &[Value], tool_choice: Option<&Value>) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    if tool_choice.and_then(Value::as_str) == Some("none") {
        return None;
    }
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let normalized = normalize_tool_spec(tool);
        if let Ok(serialized) = serde_json::to_string(&normalized) {
            out.push_str(&serialized);
            out.push('\n');
        }
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    match tool_choice {
        Some(Value::String(mode)) if mode == "required" => {
            out.push_str("\n\nYou MUST call at least one function using the <tool_call> format.");
        }
        Some(Value::Object(map)) => {
            if let Some(name) = map
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
            {
                out.push_str(&format!(
                    "\n\nYou MUST call the function `{name}` using the <tool_call> format."
                ));
            }
        }
        _ => {}
    }
    Some(out)
}

fn render_tool_calls_xml(calls: &[Value]) -> String {
    let mut out = String::new();
    for call in calls {
        let func = call.get("function").unwrap_or(call);
        let name = func.get("name").and_then(Value::as_str).unwrap_or("").trim();
        let raw_args = func.get("arguments");
        out.push_str("<tool_call>\n<function=");
        out.push_str(name);
        out.push_str(">\n");
        let parsed_map: Option<serde_json::Map<String, Value>> = match raw_args {
            Some(Value::Object(m)) => Some(m.clone()),
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    serde_json::from_str::<Value>(trimmed)
                        .ok()
                        .and_then(|v| v.as_object().cloned())
                }
            }
            _ => None,
        };
        if let Some(args) = parsed_map {
            for (k, v) in args {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                if let Some(s) = v.as_str() {
                    out.push_str(s);
                } else {
                    out.push_str(&serde_json::to_string(&v).unwrap_or_default());
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

fn flush_pending_tools<'a>(
    ordered: &mut Vec<&'a Value>,
    pending: &mut Vec<(Option<usize>, &'a Value)>,
    unresolved: &mut bool,
) {
    if !pending.is_empty() {
        if !*unresolved {
            pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
        }
        for (_, msg) in pending.drain(..) {
            ordered.push(msg);
        }
    }
    *unresolved = false;
}

fn reorder_tool_messages(messages: &[Value]) -> Vec<&Value> {
    let mut ordered: Vec<&Value> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, &Value)> = Vec::new();
    let mut unresolved = false;

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        if role != "tool" {
            flush_pending_tools(&mut ordered, &mut pending, &mut unresolved);
            if role == "assistant" {
                call_ids.clear();
                if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        if let Some(cid) = call.get("id").and_then(Value::as_str) {
                            call_ids.push(cid.to_string());
                        }
                    }
                }
            }
            ordered.push(msg);
        } else {
            let cid = msg.get("tool_call_id").and_then(Value::as_str);
            let pos = cid.and_then(|c| call_ids.iter().position(|id| id == c));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, msg));
        }
    }
    flush_pending_tools(&mut ordered, &mut pending, &mut unresolved);
    ordered
}

/// Official Qwen4 ChatML template (`<|im_start|>` / `<|im_end|>`, `<think>`, `<tools>`, `<tool_call>`).
#[cfg(test)]
fn apply_chat_template(body: &Value) -> Result<String, String> {
    apply_chat_template_with_default(body, "off")
}

fn apply_chat_template_with_default(body: &Value, default_effort: &str) -> Result<String, String> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "chat/completions requires a messages array".to_string())?;
    let effort = chat_reasoning_effort_with_default(body, default_effort);
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        if let Some(tools_block) = render_tools_block(tools, body.get("tool_choice")) {
            out.push_str("\n\n");
            out.push_str(&tools_block);
        }
    }
    out.push_str("<|im_end|>\n");

    let ordered = reorder_tool_messages(messages);
    for message in ordered {
        let raw_role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user");
        let role = if raw_role == "developer" {
            "system"
        } else {
            raw_role
        };
        let content = extract_message_text(message.get("content"));
        match role {
            "system" | "user" => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = message
                    .get("reasoning_content")
                    .or_else(|| message.get("reasoning"))
                    .map(|v| extract_message_text(Some(v)))
                    .unwrap_or_default();
                let tool_calls = message
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map(|v| v.as_slice())
                    .unwrap_or(&[]);
                out.push_str("<|im_start|>assistant\n");
                if !reasoning.trim().is_empty() {
                    out.push_str("<think>");
                    out.push_str(reasoning.trim());
                    out.push_str("</think>");
                }
                out.push_str(content.trim());
                if !tool_calls.is_empty() {
                    out.push_str(&render_tool_calls_xml(tool_calls));
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&content);
                out.push_str("\n<|im_end|>\n");
            }
            other => {
                out.push_str("<|im_start|>");
                out.push_str(other);
                out.push('\n');
                out.push_str(&content);
                out.push_str("<|im_end|>\n");
            }
        }
    }
    if effort == "off" {
        out.push_str("<|im_start|>assistant\n<think></think>");
    } else {
        out.push_str("<|im_start|>assistant\n<think>");
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
struct ParsedToolCall {
    name: String,
    arguments_json: String,
}

fn infer_schema_type(schema: Option<&Value>) -> Option<String> {
    let obj = schema?.as_object()?;
    if let Some(t) = obj.get("type") {
        if let Some(s) = t.as_str() {
            return Some(s.to_ascii_lowercase());
        }
        if let Some(arr) = t.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if s != "null" {
                        return Some(s.to_ascii_lowercase());
                    }
                }
            }
            return Some("null".to_string());
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(choices) = obj.get(key).and_then(Value::as_array) {
            for choice in choices {
                if let Some(kind) = infer_schema_type(Some(choice)) {
                    if kind != "null" {
                        return Some(kind);
                    }
                }
            }
        }
    }
    if obj.contains_key("properties") {
        return Some("object".to_string());
    }
    if obj.contains_key("items") {
        return Some("array".to_string());
    }
    if let Some(vals) = obj.get("enum").and_then(Value::as_array) {
        let non_null: Vec<&Value> = vals.iter().filter(|v| !v.is_null()).collect();
        if non_null.is_empty() {
            return Some("null".to_string());
        }
        if non_null.iter().all(|v| v.is_string()) {
            return Some("string".to_string());
        }
        if non_null.iter().all(|v| v.is_boolean()) {
            return Some("boolean".to_string());
        }
        if non_null.iter().all(|v| v.as_i64().is_some()) {
            return Some("integer".to_string());
        }
        if non_null.iter().all(|v| v.is_number()) {
            return Some("number".to_string());
        }
    }
    None
}

fn tool_param_schemas<'a>(
    function_name: &str,
    tools: &'a [Value],
) -> Option<&'a serde_json::Map<String, Value>> {
    for tool in tools {
        let norm = tool.get("function").unwrap_or(tool);
        if norm.get("name").and_then(Value::as_str) == Some(function_name) {
            return norm
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(Value::as_object);
        }
    }
    None
}

fn decode_param_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = infer_schema_type(schema);
    if kind.as_deref() == Some("string") {
        return Value::String(raw.to_string());
    }
    let parsed: Value = match serde_json::from_str(raw.trim()) {
        Ok(v) => v,
        Err(_) => return Value::String(raw.to_string()),
    };
    match kind.as_deref() {
        Some("integer") => {
            if parsed.as_i64().is_some() || parsed.as_u64().is_some() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("number") => {
            if parsed.is_number() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => {
            if parsed.is_boolean() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("object") => {
            if parsed.is_object() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("array") => {
            if parsed.is_array() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("null") => {
            if parsed.is_null() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        _ => parsed,
    }
}

/// Parses the body inside `<tool_call> ... </tool_call>` using Qwen4 XML
/// (`<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>`) with
/// JSON fallback (`{"name": ..., "arguments": ...}`).
fn parse_qwen4_tool_call_body(raw_inner: &str, tools: &[Value]) -> Option<ParsedToolCall> {
    let norm = raw_inner.replace("\r\n", "\n");
    let trimmed = norm.trim();
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let name_end = after_eq.find('>')?;
        let name = after_eq[..name_end].trim();
        if name.is_empty() {
            return None;
        }
        let body_start = fn_start + "<function=".len() + name_end + 1;
        let body_end = trimmed.rfind("</function>").unwrap_or(trimmed.len());
        let body = if body_start <= body_end {
            &trimmed[body_start..body_end]
        } else {
            ""
        };
        let schemas = tool_param_schemas(name, tools);
        let mut args = serde_json::Map::new();
        let mut cursor = 0usize;
        while let Some(rel_p) = body[cursor..].find("<parameter=") {
            let key_start = cursor + rel_p + "<parameter=".len();
            let Some(rel_gt) = body[key_start..].find('>') else {
                break;
            };
            let key = body[key_start..key_start + rel_gt].trim();
            let mut val_start = key_start + rel_gt + 1;
            if body[val_start..].starts_with('\n') {
                val_start += 1;
            }
            let Some(rel_close) = body[val_start..].find("</parameter>") else {
                break;
            };
            let mut val_end = val_start + rel_close;
            if val_end > val_start && body.as_bytes()[val_end - 1] == b'\n' {
                val_end -= 1;
            }
            let raw_val = &body[val_start..val_end];
            let schema = schemas.and_then(|m| m.get(key));
            args.insert(key.to_string(), decode_param_value(raw_val, schema));
            cursor = val_start + rel_close + "</parameter>".len();
        }
        let arguments_json = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string());
        return Some(ParsedToolCall {
            name: name.to_string(),
            arguments_json,
        });
    }

    if let Ok(obj) = serde_json::from_str::<Value>(trimmed) {
        if let Some(name) = obj.get("name").and_then(Value::as_str) {
            let args_json = match obj.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()),
                None => "{}".to_string(),
            };
            return Some(ParsedToolCall {
                name: name.to_string(),
                arguments_json: args_json,
            });
        }
    }
    None
}

fn partial_tag_suffix_len(text: &str, tag: &str) -> usize {
    let max_len = text.len().min(tag.len().saturating_sub(1));
    for size in (1..=max_len).rev() {
        let start = text.len() - size;
        if text.is_char_boundary(start) && tag.starts_with(&text[start..]) {
            return size;
        }
    }
    0
}

fn partial_suffix_for_tags(text: &str, tags: &[&str]) -> usize {
    tags.iter()
        .map(|t| partial_tag_suffix_len(text, t))
        .max()
        .unwrap_or(0)
}

fn json_escape_str_inner(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    quoted[1..quoted.len() - 1].to_string()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StreamToolCallDelta {
    index: usize,
    name: Option<String>,
    arguments_delta: String,
}

fn push_tool_call_delta(
    out: &mut StreamChatEvents,
    index: usize,
    name: Option<String>,
    arguments_delta: &str,
) {
    if name.is_none() && arguments_delta.is_empty() {
        return;
    }
    if name.is_none() {
        if let Some(last) = out.tool_call_deltas.last_mut() {
            if last.index == index {
                last.arguments_delta.push_str(arguments_delta);
                return;
            }
        }
    }
    out.tool_call_deltas.push(StreamToolCallDelta {
        index,
        name,
        arguments_delta: arguments_delta.to_string(),
    });
}

#[derive(Default)]
struct StreamChatEvents {
    reasoning_delta: String,
    content_delta: String,
    tool_call_deltas: Vec<StreamToolCallDelta>,
    tool_calls: Vec<ParsedToolCall>,
    hit_stop: bool,
}

#[derive(Clone, Debug)]
enum ToolCallState {
    AwaitHeader,
    InFunctionBody {
        tool_idx: usize,
        name: String,
        param_count: usize,
        accumulated_args: String,
    },
    AwaitStringParamStart {
        tool_idx: usize,
        name: String,
        param_count: usize,
        accumulated_args: String,
    },
    InStringParam {
        tool_idx: usize,
        name: String,
        param_count: usize,
        accumulated_args: String,
    },
    InBufferedParam {
        tool_idx: usize,
        name: String,
        param_count: usize,
        accumulated_args: String,
        param_key: String,
    },
    AwaitToolCallClose,
}

#[derive(Clone, Debug)]
enum ChatParseState {
    Reasoning,
    Normal,
    InToolCall(ToolCallState),
}

struct StreamChatParser {
    state: ChatParseState,
    buffer: String,
    tool_defs: Vec<Value>,
    stop_sequences: Vec<String>,
    emitted_tool_calls: usize,
}

impl StreamChatParser {
    fn new(enable_thinking: bool, tool_defs: Vec<Value>, stop_sequences: Vec<String>) -> Self {
        Self {
            state: if enable_thinking {
                ChatParseState::Reasoning
            } else {
                ChatParseState::Normal
            },
            buffer: String::new(),
            tool_defs,
            stop_sequences,
            emitted_tool_calls: 0,
        }
    }

    fn is_reasoning(&self) -> bool {
        matches!(self.state, ChatParseState::Reasoning)
    }

    fn earliest_stop(&self, hay: &str) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for s in &self.stop_sequences {
            if let Some(pos) = hay.find(s.as_str()) {
                if best.is_none_or(|(bpos, _)| pos < bpos) {
                    best = Some((pos, s.len()));
                }
            }
        }
        best
    }

    fn stop_holdback_len(&self, text: &str) -> usize {
        self.stop_sequences
            .iter()
            .map(|s| partial_tag_suffix_len(text, s))
            .max()
            .unwrap_or(0)
    }

    fn push(&mut self, chunk: &str, out: &mut StreamChatEvents) {
        if out.hit_stop {
            return;
        }
        if !chunk.is_empty() {
            self.buffer.push_str(chunk);
        }
        loop {
            let state = std::mem::replace(&mut self.state, ChatParseState::Normal);
            match state {
                ChatParseState::Reasoning => {
                    let stop_match = self.earliest_stop(&self.buffer);
                    let close_pos = self.buffer.find("</think>");
                    let tc_pos = self.buffer.find("<tool_call>");
                    if let Some((s_pos, _)) = stop_match {
                        if close_pos.is_none_or(|cp| s_pos <= cp)
                            && tc_pos.is_none_or(|tp| s_pos <= tp)
                        {
                            out.reasoning_delta.push_str(&self.buffer[..s_pos]);
                            self.buffer.clear();
                            out.hit_stop = true;
                            self.state = ChatParseState::Reasoning;
                            break;
                        }
                    }
                    match (close_pos, tc_pos) {
                        (Some(cp), Some(tp)) if cp <= tp => {
                            out.reasoning_delta.push_str(&self.buffer[..cp]);
                            self.buffer.drain(..cp + "</think>".len());
                            self.state = ChatParseState::Normal;
                            continue;
                        }
                        (Some(cp), None) => {
                            out.reasoning_delta.push_str(&self.buffer[..cp]);
                            self.buffer.drain(..cp + "</think>".len());
                            self.state = ChatParseState::Normal;
                            continue;
                        }
                        (_, Some(tp)) => {
                            out.reasoning_delta.push_str(&self.buffer[..tp]);
                            self.buffer.drain(..tp + "<tool_call>".len());
                            self.state = ChatParseState::InToolCall(ToolCallState::AwaitHeader);
                            continue;
                        }
                        (None, None) => {}
                    }
                    let hold = partial_suffix_for_tags(&self.buffer, &["</think>", "<tool_call>"])
                        .max(self.stop_holdback_len(&self.buffer));
                    let safe_end = self.buffer.len().saturating_sub(hold);
                    if safe_end > 0 {
                        out.reasoning_delta.push_str(&self.buffer[..safe_end]);
                        self.buffer.drain(..safe_end);
                    }
                    self.state = ChatParseState::Reasoning;
                    break;
                }
                ChatParseState::Normal => {
                    let stop_match = self.earliest_stop(&self.buffer);
                    let tc_pos = self.buffer.find("<tool_call>");
                    if let Some((s_pos, _)) = stop_match {
                        if tc_pos.is_none_or(|tp| s_pos <= tp) {
                            out.content_delta.push_str(&self.buffer[..s_pos]);
                            self.buffer.clear();
                            out.hit_stop = true;
                            self.state = ChatParseState::Normal;
                            break;
                        }
                    }
                    if let Some(open_pos) = tc_pos {
                        out.content_delta.push_str(&self.buffer[..open_pos]);
                        self.buffer.drain(..open_pos + "<tool_call>".len());
                        self.state = ChatParseState::InToolCall(ToolCallState::AwaitHeader);
                        continue;
                    }
                    let hold = partial_suffix_for_tags(&self.buffer, &["<tool_call>"])
                        .max(self.stop_holdback_len(&self.buffer));
                    let safe_end = self.buffer.len().saturating_sub(hold);
                    if safe_end > 0 {
                        out.content_delta.push_str(&self.buffer[..safe_end]);
                        self.buffer.drain(..safe_end);
                    }
                    self.state = ChatParseState::Normal;
                    break;
                }
                ChatParseState::InToolCall(ToolCallState::AwaitHeader) => {
                    let fn_pos = self.buffer.find("<function=");
                    let close_pos = self.buffer.find("</tool_call>");
                    if let Some(fp) = fn_pos {
                        if close_pos.is_none_or(|cp| fp < cp) {
                            let name_start = fp + "<function=".len();
                            let search_end = close_pos.unwrap_or(self.buffer.len());
                            if let Some(rel_gt) = self.buffer[name_start..search_end].find('>') {
                                let name =
                                    self.buffer[name_start..name_start + rel_gt].trim().to_string();
                                if !name.is_empty() {
                                    let tool_idx = self.emitted_tool_calls;
                                    self.emitted_tool_calls += 1;
                                    self.buffer.drain(..name_start + rel_gt + 1);
                                    push_tool_call_delta(out, tool_idx, Some(name.clone()), "{");
                                    self.state = ChatParseState::InToolCall(
                                        ToolCallState::InFunctionBody {
                                            tool_idx,
                                            name,
                                            param_count: 0,
                                            accumulated_args: "{".to_string(),
                                        },
                                    );
                                    continue;
                                } else if close_pos.is_none() {
                                    self.state =
                                        ChatParseState::InToolCall(ToolCallState::AwaitHeader);
                                    break;
                                }
                            } else if close_pos.is_none() {
                                self.state =
                                    ChatParseState::InToolCall(ToolCallState::AwaitHeader);
                                break;
                            }
                        }
                    }
                    if let Some(cp) = close_pos {
                        let inner = self.buffer[..cp].to_string();
                        self.buffer.drain(..cp + "</tool_call>".len());
                        if let Some(call) = parse_qwen4_tool_call_body(&inner, &self.tool_defs) {
                            let tool_idx = self.emitted_tool_calls;
                            self.emitted_tool_calls += 1;
                            push_tool_call_delta(
                                out,
                                tool_idx,
                                Some(call.name.clone()),
                                &call.arguments_json,
                            );
                            out.tool_calls.push(call);
                        } else {
                            out.content_delta.push_str("<tool_call>");
                            out.content_delta.push_str(&inner);
                            out.content_delta.push_str("</tool_call>");
                        }
                        self.state = ChatParseState::Normal;
                        continue;
                    }
                    self.state = ChatParseState::InToolCall(ToolCallState::AwaitHeader);
                    break;
                }
                ChatParseState::InToolCall(ToolCallState::InFunctionBody {
                    tool_idx,
                    name,
                    param_count,
                    mut accumulated_args,
                }) => {
                    let param_pos = self.buffer.find("<parameter=");
                    let fn_close = self.buffer.find("</function>");
                    let tc_close = self.buffer.find("</tool_call>");
                    let earliest_close = match (fn_close, tc_close) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                    if let Some(pp) = param_pos {
                        if earliest_close.is_none_or(|c| pp < c) {
                            let key_start = pp + "<parameter=".len();
                            let search_end = earliest_close.unwrap_or(self.buffer.len());
                            if let Some(rel_gt) = self.buffer[key_start..search_end].find('>') {
                                let key =
                                    self.buffer[key_start..key_start + rel_gt].trim().to_string();
                                self.buffer.drain(..key_start + rel_gt + 1);
                                let is_string_param = tool_param_schemas(&name, &self.tool_defs)
                                    .and_then(|m| m.get(key.as_str()))
                                    .and_then(|s| infer_schema_type(Some(s)))
                                    .as_deref()
                                    == Some("string");
                                if is_string_param {
                                    let key_json = serde_json::to_string(&key)
                                        .unwrap_or_else(|_| "\"\"".to_string());
                                    let prefix = if param_count > 0 {
                                        format!(",{key_json}:\"")
                                    } else {
                                        format!("{key_json}:\"")
                                    };
                                    push_tool_call_delta(out, tool_idx, None, &prefix);
                                    accumulated_args.push_str(&prefix);
                                    self.state = ChatParseState::InToolCall(
                                        ToolCallState::AwaitStringParamStart {
                                            tool_idx,
                                            name,
                                            param_count: param_count + 1,
                                            accumulated_args,
                                        },
                                    );
                                } else {
                                    self.state = ChatParseState::InToolCall(
                                        ToolCallState::InBufferedParam {
                                            tool_idx,
                                            name,
                                            param_count,
                                            accumulated_args,
                                            param_key: key,
                                        },
                                    );
                                }
                                continue;
                            } else if earliest_close.is_none() {
                                self.state = ChatParseState::InToolCall(
                                    ToolCallState::InFunctionBody {
                                        tool_idx,
                                        name,
                                        param_count,
                                        accumulated_args,
                                    },
                                );
                                break;
                            }
                        }
                    }
                    if let Some(fc) = fn_close {
                        if tc_close.is_none_or(|tc| fc <= tc) {
                            self.buffer.drain(..fc + "</function>".len());
                            push_tool_call_delta(out, tool_idx, None, "}");
                            accumulated_args.push('}');
                            out.tool_calls.push(ParsedToolCall {
                                name,
                                arguments_json: accumulated_args,
                            });
                            self.state =
                                ChatParseState::InToolCall(ToolCallState::AwaitToolCallClose);
                            continue;
                        }
                    }
                    if let Some(tc) = tc_close {
                        self.buffer.drain(..tc + "</tool_call>".len());
                        push_tool_call_delta(out, tool_idx, None, "}");
                        accumulated_args.push('}');
                        out.tool_calls.push(ParsedToolCall {
                            name,
                            arguments_json: accumulated_args,
                        });
                        self.state = ChatParseState::Normal;
                        continue;
                    }
                    let hold = partial_suffix_for_tags(
                        &self.buffer,
                        &["<parameter=", "</function>", "</tool_call>"],
                    );
                    let drop_len = self.buffer.len().saturating_sub(hold);
                    if drop_len > 0 {
                        self.buffer.drain(..drop_len);
                    }
                    self.state = ChatParseState::InToolCall(ToolCallState::InFunctionBody {
                        tool_idx,
                        name,
                        param_count,
                        accumulated_args,
                    });
                    break;
                }
                ChatParseState::InToolCall(ToolCallState::AwaitStringParamStart {
                    tool_idx,
                    name,
                    param_count,
                    accumulated_args,
                }) => {
                    if self.buffer.is_empty() || self.buffer == "\r" {
                        self.state = ChatParseState::InToolCall(
                            ToolCallState::AwaitStringParamStart {
                                tool_idx,
                                name,
                                param_count,
                                accumulated_args,
                            },
                        );
                        break;
                    }
                    if self.buffer.starts_with("\r\n") {
                        self.buffer.drain(..2);
                    } else if self.buffer.starts_with('\n') {
                        self.buffer.drain(..1);
                    }
                    self.state = ChatParseState::InToolCall(ToolCallState::InStringParam {
                        tool_idx,
                        name,
                        param_count,
                        accumulated_args,
                    });
                    continue;
                }
                ChatParseState::InToolCall(ToolCallState::InStringParam {
                    tool_idx,
                    name,
                    param_count,
                    mut accumulated_args,
                }) => {
                    if let Some(close_pos) = self.buffer.find("</parameter>") {
                        let raw = self.buffer[..close_pos].replace("\r\n", "\n");
                        self.buffer.drain(..close_pos + "</parameter>".len());
                        let trimmed = raw.strip_suffix('\n').unwrap_or(&raw);
                        let mut delta = json_escape_str_inner(trimmed);
                        delta.push('"');
                        push_tool_call_delta(out, tool_idx, None, &delta);
                        accumulated_args.push_str(&delta);
                        self.state = ChatParseState::InToolCall(ToolCallState::InFunctionBody {
                            tool_idx,
                            name,
                            param_count,
                            accumulated_args,
                        });
                        continue;
                    }
                    let hold = partial_suffix_for_tags(
                        &self.buffer,
                        &["\r\n</parameter>", "\n</parameter>", "</parameter>"],
                    );
                    let safe_end = self.buffer.len().saturating_sub(hold);
                    if safe_end > 0 {
                        let raw = self.buffer[..safe_end].replace("\r\n", "\n");
                        self.buffer.drain(..safe_end);
                        let delta = json_escape_str_inner(&raw);
                        push_tool_call_delta(out, tool_idx, None, &delta);
                        accumulated_args.push_str(&delta);
                    }
                    self.state = ChatParseState::InToolCall(ToolCallState::InStringParam {
                        tool_idx,
                        name,
                        param_count,
                        accumulated_args,
                    });
                    break;
                }
                ChatParseState::InToolCall(ToolCallState::InBufferedParam {
                    tool_idx,
                    name,
                    param_count,
                    mut accumulated_args,
                    param_key,
                }) => {
                    let close_pos = self.buffer.find("</parameter>");
                    let fn_close = self.buffer.find("</function>");
                    let tc_close = self.buffer.find("</tool_call>");
                    let earliest_outer = match (fn_close, tc_close) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                    if let Some(cp) = close_pos {
                        if earliest_outer.is_none_or(|o| cp < o) {
                            let raw = self.buffer[..cp].replace("\r\n", "\n");
                            self.buffer.drain(..cp + "</parameter>".len());
                            let s = raw.strip_prefix('\n').unwrap_or(&raw);
                            let s = s.strip_suffix('\n').unwrap_or(s);
                            let schema = tool_param_schemas(&name, &self.tool_defs)
                                .and_then(|m| m.get(param_key.as_str()));
                            let val = decode_param_value(s, schema);
                            let val_json = serde_json::to_string(&val)
                                .unwrap_or_else(|_| "null".to_string());
                            let key_json = serde_json::to_string(&param_key)
                                .unwrap_or_else(|_| "\"\"".to_string());
                            let delta = if param_count > 0 {
                                format!(",{key_json}:{val_json}")
                            } else {
                                format!("{key_json}:{val_json}")
                            };
                            push_tool_call_delta(out, tool_idx, None, &delta);
                            accumulated_args.push_str(&delta);
                            self.state =
                                ChatParseState::InToolCall(ToolCallState::InFunctionBody {
                                    tool_idx,
                                    name,
                                    param_count: param_count + 1,
                                    accumulated_args,
                                });
                            continue;
                        }
                    }
                    if earliest_outer.is_some() {
                        self.state = ChatParseState::InToolCall(ToolCallState::InFunctionBody {
                            tool_idx,
                            name,
                            param_count,
                            accumulated_args,
                        });
                        continue;
                    }
                    self.state = ChatParseState::InToolCall(ToolCallState::InBufferedParam {
                        tool_idx,
                        name,
                        param_count,
                        accumulated_args,
                        param_key,
                    });
                    break;
                }
                ChatParseState::InToolCall(ToolCallState::AwaitToolCallClose) => {
                    if let Some(tc) = self.buffer.find("</tool_call>") {
                        self.buffer.drain(..tc + "</tool_call>".len());
                        self.state = ChatParseState::Normal;
                        continue;
                    }
                    if let Some(open) = self.buffer.find("<tool_call>") {
                        self.buffer.drain(..open + "<tool_call>".len());
                        self.state = ChatParseState::InToolCall(ToolCallState::AwaitHeader);
                        continue;
                    }
                    let hold =
                        partial_suffix_for_tags(&self.buffer, &["</tool_call>", "<tool_call>"]);
                    let drop_len = self.buffer.len().saturating_sub(hold);
                    if drop_len > 0 {
                        self.buffer.drain(..drop_len);
                    }
                    self.state = ChatParseState::InToolCall(ToolCallState::AwaitToolCallClose);
                    break;
                }
            }
        }
    }

    fn finish(&mut self, out: &mut StreamChatEvents) {
        if out.hit_stop {
            return;
        }
        let rem = std::mem::take(&mut self.buffer);
        let state = std::mem::replace(&mut self.state, ChatParseState::Normal);
        match state {
            ChatParseState::Reasoning => {
                if !rem.is_empty() {
                    if let Some((pos, _)) = self.earliest_stop(&rem) {
                        out.reasoning_delta.push_str(&rem[..pos]);
                        out.hit_stop = true;
                    } else {
                        out.reasoning_delta.push_str(&rem);
                    }
                }
            }
            ChatParseState::Normal => {
                if !rem.is_empty() {
                    if let Some((pos, _)) = self.earliest_stop(&rem) {
                        out.content_delta.push_str(&rem[..pos]);
                        out.hit_stop = true;
                    } else {
                        out.content_delta.push_str(&rem);
                    }
                }
            }
            ChatParseState::InToolCall(ToolCallState::AwaitHeader) => {
                if !rem.is_empty() {
                    if let Some(call) = parse_qwen4_tool_call_body(&rem, &self.tool_defs) {
                        let tool_idx = self.emitted_tool_calls;
                        self.emitted_tool_calls += 1;
                        push_tool_call_delta(
                            out,
                            tool_idx,
                            Some(call.name.clone()),
                            &call.arguments_json,
                        );
                        out.tool_calls.push(call);
                    } else {
                        out.content_delta.push_str("<tool_call>");
                        out.content_delta.push_str(&rem);
                    }
                }
            }
            ChatParseState::InToolCall(ToolCallState::InFunctionBody {
                tool_idx,
                name,
                mut accumulated_args,
                ..
            })
            | ChatParseState::InToolCall(ToolCallState::InBufferedParam {
                tool_idx,
                name,
                mut accumulated_args,
                ..
            }) => {
                push_tool_call_delta(out, tool_idx, None, "}");
                accumulated_args.push('}');
                out.tool_calls.push(ParsedToolCall {
                    name,
                    arguments_json: accumulated_args,
                });
            }
            ChatParseState::InToolCall(ToolCallState::AwaitStringParamStart {
                tool_idx,
                name,
                mut accumulated_args,
                ..
            }) => {
                let norm = rem.replace("\r\n", "\n");
                let s = norm.strip_prefix('\n').unwrap_or(&norm);
                let mut delta = json_escape_str_inner(s);
                delta.push_str("\"}");
                push_tool_call_delta(out, tool_idx, None, &delta);
                accumulated_args.push_str(&delta);
                out.tool_calls.push(ParsedToolCall {
                    name,
                    arguments_json: accumulated_args,
                });
            }
            ChatParseState::InToolCall(ToolCallState::InStringParam {
                tool_idx,
                name,
                mut accumulated_args,
                ..
            }) => {
                let norm = rem.replace("\r\n", "\n");
                let mut delta = json_escape_str_inner(&norm);
                delta.push_str("\"}");
                push_tool_call_delta(out, tool_idx, None, &delta);
                accumulated_args.push_str(&delta);
                out.tool_calls.push(ParsedToolCall {
                    name,
                    arguments_json: accumulated_args,
                });
            }
            ChatParseState::InToolCall(ToolCallState::AwaitToolCallClose) => {}
        }
    }
}

fn tool_call_id_for(request_id: &str, idx: usize) -> String {
    let suffix = request_id.strip_prefix("cmpl-").unwrap_or(request_id);
    format!("call_{suffix}_{idx}")
}

fn build_openai_tool_calls_json(request_id: &str, calls: &[ParsedToolCall]) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(idx, call)| {
            json!({
                "id": tool_call_id_for(request_id, idx),
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.arguments_json,
                }
            })
        })
        .collect()
}

fn submit(ctx: &ServerCtx, spec: PromptSpec) -> Result<(String, Receiver<EngineChunk>), String> {
    let request_id = format!(
        "cmpl-{}-{}",
        now_unix(),
        REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let (tx, rx) = mpsc::channel();
    ctx.engine_tx
        .send(EngineMsg::Submit(EngineJob {
            request_id: request_id.clone(),
            prompt: spec.prompt_ids,
            max_tokens: spec.max_tokens,
            min_tokens: spec.min_tokens,
            temperature: spec.temperature,
            top_p: spec.top_p,
            top_k: spec.top_k,
            presence_penalty: spec.presence_penalty,
            frequency_penalty: spec.frequency_penalty,
            repetition_penalty: spec.repetition_penalty,
            ignore_eos: spec.ignore_eos,
            seed: spec.seed,
            think_budget_tokens: spec.think_budget_tokens,
            close_think_token_id: spec.close_think_token_id,
            prompt_logprobs: spec.prompt_logprobs,
            tx,
        }))
        .map_err(|_| "engine thread is not running".to_string())?;
    Ok((request_id, rx))
}

fn handle_completion(
    stream: &mut TcpStream,
    req: &HttpRequest,
    ctx: &ServerCtx,
    chat: bool,
) -> io::Result<()> {
    let started = Instant::now();
    let body: Value = match serde_json::from_slice(&req.body) {
        Ok(value) => value,
        Err(error) => return write_error(stream, 400, &format!("invalid JSON body: {error}")),
    };
    let spec = match build_prompt_spec(&body, chat, ctx) {
        Ok(spec) => spec,
        Err(error) => return write_error(stream, 400, &error),
    };
    if std::env::var("DRAGHAENGINE_PHASE_TIMING").is_ok() {
        eprintln!("[phase] build_prompt_spec done at {}ms unix_ms={} prompt_tokens={}", started.elapsed().as_millis(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0), spec.prompt_ids.len());
    }
    let prompt_tokens = spec.prompt_ids.len();
    let ignore_eos = spec.ignore_eos;
    let min_tokens = spec.min_tokens.unwrap_or(0).max(0) as usize;
    let stream_response = spec.stream;
    let prompt_logprobs_requested = spec.prompt_logprobs;
    let prompt_ids_for_response = if prompt_logprobs_requested {
        spec.prompt_ids.clone()
    } else {
        Vec::new()
    };
    let prepend_think_tag = spec.prepend_think_tag;
    let max_reasoning_tokens = spec.max_reasoning_tokens;
    let max_response_tokens = spec.max_response_tokens;
    let stop_sequences = spec.stop_sequences.clone();
    let tool_defs = spec.tool_defs.clone();
    let is_terminal_eos = |tok_id: i32, finished_flag: bool, cur_completion_tokens: usize| -> bool {
        if ignore_eos || !finished_flag || cur_completion_tokens < min_tokens {
            return false;
        }
        ctx.tokenizer.as_ref().is_some_and(|tok| {
            let g = tok.lock().unwrap();
            tok_id == g.eos_token_id()
                || matches!(g.decode(&[tok_id]).as_str(), "<|im_end|>" | "<|endoftext|>")
        })
    };

    let (request_id, rx) = match submit(ctx, spec) {
        Ok(pair) => pair,
        Err(error) => {
            ctx.stats
                .record_rejected(chat, stream_response, prompt_tokens, started);
            return write_error(stream, 503, &error);
        }
    };
    if std::env::var("DRAGHAENGINE_PHASE_TIMING").is_ok() {
        eprintln!("[phase] submit done at {}ms", started.elapsed().as_millis());
    }
    ctx.stats.begin();
    let mut ttft_ms: Option<f64> = None;

    if stream_response {
        stream.set_nodelay(true).ok();
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        stream.write_all(header.as_bytes())?;
        let mut completion_tokens = 0usize;
        let mut reasoning_tokens = 0usize;
        let mut response_tokens = 0usize;
        let mut final_cached_tokens = 0usize;
        let mut stream_error = false;
        let mut role_sent = false;
        let mut finished = false;
        let mut hit_budget_cap = false;
        let mut decoder = StreamDecoder::default();
        let mut chat_parser = StreamChatParser::new(prepend_think_tag, tool_defs, stop_sequences);
        let mut last_sse_write = Instant::now();

        let write_sse = |stream: &mut TcpStream, payload: &Value| -> bool {
            let line = format!(
                "data: {}\n\n",
                serde_json::to_string(payload).unwrap_or_default()
            );
            stream.write_all(line.as_bytes()).is_ok()
        };

        loop {
            let chunk = match rx.recv_timeout(Duration::from_secs(15)) {
                Ok(chunk) => chunk,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if stream.write_all(b": keep-alive\n\n").is_err() || stream.flush().is_err() {
                        break;
                    }
                    last_sse_write = Instant::now();
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            if chunk.token_id < 0 {
                stream_error = true;
                // Engine-side failure: surface it as an SSE error object.
                let payload = json!({
                    "id": request_id,
                    "object": if chat { "chat.completion.chunk" } else { "text_completion" },
                    "created": now_unix(),
                    "model": ctx.cfg.served_name,
                    "choices": [],
                    "error": {"message": chunk.finish_reason.clone().unwrap_or_else(|| "engine_error".to_string())}
                });
                let _ = write_sse(stream, &payload);
                break;
            }

            if ttft_ms.is_none() && chunk.token_id >= 0 {
                ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            let skip_eos_text = is_terminal_eos(chunk.token_id, chunk.finished, completion_tokens + 1);
            let piece = if skip_eos_text {
                String::new()
            } else {
                match ctx.tokenizer.as_ref() {
                    Some(tokenizer) => decoder.push(tokenizer, chunk.token_id),
                    None => token_text(chunk.token_id),
                }
            };
            completion_tokens += 1;

            if chat {
                let was_reasoning = chat_parser.is_reasoning();
                let mut ev = StreamChatEvents::default();
                chat_parser.push(&piece, &mut ev);
                if was_reasoning {
                    reasoning_tokens += 1;
                } else {
                    response_tokens += 1;
                }
                let hit_stop = ev.hit_stop && completion_tokens >= min_tokens;
                if !chunk.finished
                    && !hit_stop
                    && ((chat_parser.is_reasoning()
                        && reasoning_tokens >= max_reasoning_tokens)
                        || (response_tokens >= max_response_tokens))
                {
                    hit_budget_cap = true;
                }
                if chunk.finished || hit_stop || hit_budget_cap {
                    finished = true;
                    final_cached_tokens = chunk.cached_tokens;
                    chat_parser.finish(&mut ev);
                }

                if !ev.reasoning_delta.is_empty()
                    || !ev.content_delta.is_empty()
                    || !ev.tool_call_deltas.is_empty()
                    || !role_sent
                {
                    let mut delta = json!({});
                    if !role_sent {
                        delta["role"] = json!("assistant");
                        role_sent = true;
                    }
                    if !ev.reasoning_delta.is_empty() {
                        delta["reasoning_content"] = json!(ev.reasoning_delta);
                    }
                    if !ev.content_delta.is_empty() {
                        delta["content"] = json!(ev.content_delta);
                    }
                    if !ev.tool_call_deltas.is_empty() {
                        let tc_deltas: Vec<Value> = ev
                            .tool_call_deltas
                            .iter()
                            .map(|d| {
                                if let Some(ref name) = d.name {
                                    json!({
                                        "index": d.index,
                                        "id": tool_call_id_for(&request_id, d.index),
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": d.arguments_delta,
                                        }
                                    })
                                } else {
                                    json!({
                                        "index": d.index,
                                        "function": {
                                            "arguments": d.arguments_delta,
                                        }
                                    })
                                }
                            })
                            .collect();
                        delta["tool_calls"] = Value::Array(tc_deltas);
                    }
                    let chunk_payload = json!({
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": now_unix(),
                        "model": ctx.cfg.served_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": Value::Null}]
                    });
                    if !write_sse(stream, &chunk_payload) {
                        ctx.stats.finish(
                            &request_id,
                            chat,
                            true,
                            "aborted",
                            prompt_tokens,
                            completion_tokens,
                            final_cached_tokens,
                            ttft_ms,
                            started,
                        );
                        return Ok(());
                    }
                    last_sse_write = Instant::now();
                } else if !finished && last_sse_write.elapsed() >= Duration::from_secs(15) {
                    if stream.write_all(b": keep-alive\n\n").is_err() || stream.flush().is_err() {
                        ctx.stats.finish(
                            &request_id,
                            chat,
                            true,
                            "aborted",
                            prompt_tokens,
                            completion_tokens,
                            final_cached_tokens,
                            ttft_ms,
                            started,
                        );
                        return Ok(());
                    }
                    last_sse_write = Instant::now();
                }

                if finished {
                    let finish_reason = if chat_parser.emitted_tool_calls > 0 {
                        "tool_calls".to_string()
                    } else if hit_budget_cap {
                        "length".to_string()
                    } else if ev.hit_stop && completion_tokens >= min_tokens {
                        "stop".to_string()
                    } else {
                        openai_finish_reason(chunk.finish_reason.as_deref())
                    };
                    let term_payload = json!({
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": now_unix(),
                        "model": ctx.cfg.served_name,
                        "choices": [{"index": 0, "delta": json!({}), "finish_reason": finish_reason}],
                        "usage": usage_with_reasoning(prompt_tokens, completion_tokens, reasoning_tokens, final_cached_tokens)
                    });
                    if !write_sse(stream, &term_payload) {
                        ctx.stats.finish(
                            &request_id,
                            chat,
                            true,
                            "aborted",
                            prompt_tokens,
                            completion_tokens,
                            final_cached_tokens,
                            ttft_ms,
                            started,
                        );
                        return Ok(());
                    }
                    break;
                }
            } else {
                response_tokens += 1;
                let mut ev = StreamChatEvents::default();
                chat_parser.push(&piece, &mut ev);
                let hit_stop = ev.hit_stop && completion_tokens >= min_tokens;
                if !chunk.finished && !hit_stop && response_tokens >= max_response_tokens {
                    hit_budget_cap = true;
                }
                if chunk.finished || hit_stop || hit_budget_cap {
                    finished = true;
                    final_cached_tokens = chunk.cached_tokens;
                    chat_parser.finish(&mut ev);
                }
                let finish_reason = if finished {
                    Some(if hit_budget_cap {
                        "length".to_string()
                    } else if hit_stop {
                        "stop".to_string()
                    } else {
                        openai_finish_reason(chunk.finish_reason.as_deref())
                    })
                } else {
                    None
                };
                let mut value = json!({
                    "id": request_id,
                    "object": "text_completion",
                    "created": now_unix(),
                    "model": ctx.cfg.served_name,
                    "choices": [{"index": 0, "text": ev.content_delta, "logprobs": Value::Null, "finish_reason": finish_reason}]
                });
                if finished {
                    value["usage"] = usage_with_reasoning(prompt_tokens, completion_tokens, 0, chunk.cached_tokens);
                }
                if !write_sse(stream, &value) {
                    ctx.stats.finish(
                        &request_id,
                        chat,
                        true,
                        "aborted",
                        prompt_tokens,
                        completion_tokens,
                        final_cached_tokens,
                        ttft_ms,
                        started,
                    );
                    return Ok(());
                }
                last_sse_write = Instant::now();
                if finished {
                    break;
                }
            }
        }
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
        if !finished {
            // RX closed without a terminal chunk; still close the SSE cleanly.
            ctx.stats.finish(
                &request_id,
                chat,
                true,
                if stream_error { "error" } else { "aborted" },
                prompt_tokens,
                completion_tokens,
                final_cached_tokens,
                ttft_ms,
                started,
            );
            return Ok(());
        }
        ctx.stats.finish(
            &request_id,
            chat,
            true,
            "ok",
            prompt_tokens,
            completion_tokens,
            final_cached_tokens,
            ttft_ms,
            started,
        );
        return Ok(());
    }

    // Non-streaming: drain the request and return one document.
    // Explicitly opt in only on an isolated test server: token IDs reveal text.
    let trace_parity = std::env::var("DRAGHAENGINE_TRACE_PARITY_TOKENS").as_deref() == Ok("1");
    let mut completion_tokens = 0usize;
    let mut reasoning_tokens = 0usize;
    let mut response_tokens = 0usize;
    let mut saw_finish = false;
    let mut raw_text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut cached_tokens = 0usize;
    let mut captured_prompt_logprobs: Option<Vec<f32>> = None;
    let mut decoder = StreamDecoder::default();
    let mut non_stream_parser = StreamChatParser::new(prepend_think_tag, tool_defs, stop_sequences);
    let mut acc_events = StreamChatEvents::default();
    loop {
        match rx.recv() {
            Ok(chunk) => {
                if captured_prompt_logprobs.is_none() {
                    captured_prompt_logprobs = chunk.prompt_logprobs.clone();
                }
                let mut hit_budget_cap = false;
                if chunk.token_id >= 0 {
                    if trace_parity {
                        eprintln!("[parity-token] {}", chunk.token_id);
                    }
                    if ttft_ms.is_none() {
                        ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                    }
                    completion_tokens += 1;
                    if !is_terminal_eos(chunk.token_id, chunk.finished, completion_tokens) {
                        let piece = match ctx.tokenizer.as_ref() {
                            Some(tokenizer) => decoder.push(tokenizer, chunk.token_id),
                            None => token_text(chunk.token_id),
                        };
                        let was_reasoning = non_stream_parser.is_reasoning();
                        if !chat {
                            raw_text.push_str(&piece);
                        }
                        non_stream_parser.push(&piece, &mut acc_events);
                        if completion_tokens < min_tokens {
                            acc_events.hit_stop = false;
                        }
                        if chat && was_reasoning {
                            reasoning_tokens += 1;
                        } else {
                            response_tokens += 1;
                        }
                        if !chunk.finished
                            && !acc_events.hit_stop
                            && ((chat
                                && non_stream_parser.is_reasoning()
                                && reasoning_tokens >= max_reasoning_tokens)
                                || (response_tokens >= max_response_tokens))
                        {
                            hit_budget_cap = true;
                        }
                    }
                }
                if chunk.finished || acc_events.hit_stop || hit_budget_cap {
                    saw_finish = true;
                    cached_tokens = chunk.cached_tokens;
                    non_stream_parser.finish(&mut acc_events);
                    finish_reason = if chat && !acc_events.tool_calls.is_empty() {
                        "tool_calls".to_string()
                    } else if hit_budget_cap {
                        "length".to_string()
                    } else if acc_events.hit_stop {
                        "stop".to_string()
                    } else {
                        openai_finish_reason(chunk.finish_reason.as_deref())
                    };
                    break;
                }
            }
            Err(_) => break,
        }
    }
    if !saw_finish {
        non_stream_parser.finish(&mut acc_events);
    }

    if prompt_logprobs_requested {
        // Never return a partial or invalid scoring response: the engine must
        // have delivered exactly one finite score per prompt token after the
        // first (the first token has no predecessor and is reported null).
        let expected = prompt_tokens.saturating_sub(1);
        let valid = saw_finish
            && captured_prompt_logprobs
                .as_ref()
                .is_some_and(|scores| scores.len() == expected && scores.iter().all(|v| v.is_finite()));
        if !valid {
            ctx.stats.finish(
                &request_id,
                chat,
                false,
                "error",
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                ttft_ms,
                started,
            );
            return write_error(
                stream,
                500,
                &format!(
                    "prompt_logprobs unavailable: engine did not return complete prompt scores ({} of {} expected, finish_reason={})",
                    captured_prompt_logprobs.as_ref().map_or(0, Vec::len),
                    expected,
                    finish_reason
                ),
            );
        }
    }

    ctx.stats.finish(
        &request_id,
        chat,
        false,
        if saw_finish { "ok" } else { "error" },
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        ttft_ms,
        started,
    );

    let value = if chat {
        let content_val = if acc_events.content_delta.is_empty() && !acc_events.tool_calls.is_empty()
        {
            Value::Null
        } else {
            Value::String(acc_events.content_delta)
        };
        let mut msg = json!({
            "role": "assistant",
            "content": content_val,
        });
        if !acc_events.reasoning_delta.is_empty() {
            msg["reasoning_content"] = Value::String(acc_events.reasoning_delta);
        }
        if !acc_events.tool_calls.is_empty() {
            msg["tool_calls"] = Value::Array(build_openai_tool_calls_json(
                &request_id,
                &acc_events.tool_calls,
            ));
        }
        json!({
            "id": request_id,
            "object": "chat.completion",
            "created": now_unix(),
            "model": ctx.cfg.served_name,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason
            }],
            "usage": usage_with_reasoning(prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens)
        })
    } else {
        let out_text = if acc_events.content_delta.is_empty() && raw_text.is_empty() {
            String::new()
        } else {
            acc_events.content_delta
        };
        let mut choice = json!({
                "index": 0,
                "text": out_text,
                "logprobs": Value::Null,
                "finish_reason": finish_reason
            });
        if prompt_logprobs_requested {
            let scores = captured_prompt_logprobs
                .as_ref()
                .expect("prompt scores validated above");
            choice["prompt_token_ids"] = json!(prompt_ids_for_response);
            choice["prompt_logprobs"] = prompt_logprobs_json(scores);
        }
        json!({
            "id": request_id,
            "object": "text_completion",
            "created": now_unix(),
            "model": ctx.cfg.served_name,
            "choices": [choice],
            "usage": usage_with_reasoning(prompt_tokens, completion_tokens, 0, cached_tokens)
        })
    };
    write_json(stream, 200, &value)
}

/// `[null, score(token_1), score(token_2), ...]`: one entry per prompt
/// token, with the first token null (it has no predecessor to score it).
/// Callers must validate length and finiteness before calling.
fn prompt_logprobs_json(scores: &[f32]) -> Value {
    let mut out = Vec::with_capacity(scores.len() + 1);
    out.push(Value::Null);
    out.extend(scores.iter().map(|&s| json!(s)));
    Value::Array(out)
}

fn usage_with_reasoning(
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
    cached_tokens: usize,
) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens
        },
        "completion_tokens_details": {
            "reasoning_tokens": reasoning_tokens
        }
    })
}

fn handle_predict(stream: &mut TcpStream, req: &HttpRequest, ctx: &ServerCtx) -> io::Result<()> {
    let reply = match ctx.servecast_state.get() {
        None => Reply::error(503, "engine is still initializing"),
        Some(state_lock) => match state_lock.read() {
            Ok(state) => state.route_predict(&req.method, &req.target, &req.body),
            Err(_) => Reply::error(500, "ServeCast prediction state is unavailable"),
        },
    };
    write_json(stream, reply.status, &reply.body)
}

fn handle_connection(mut stream: TcpStream, ctx: Arc<ServerCtx>) {
    stream.set_read_timeout(Some(Duration::from_secs(600))).ok();
    stream
        .set_write_timeout(Some(Duration::from_secs(600)))
        .ok();

    let request = match read_request(&mut stream) {
        Ok(Some(request)) => request,
        Ok(None) => return,
        Err(error) => {
            let _ = write_error(&mut stream, 400, &format!("bad request: {error}"));
            return;
        }
    };

    let path = request.target.split('?').next().unwrap_or("/").to_string();

    let result = match (request.method.as_str(), path.as_str()) {
        ("OPTIONS", _) => write_options_preflight(&mut stream),
        ("GET", "/health") => {
            if ctx.engine_ready.load(Ordering::Acquire) {
                write_json(
                    &mut stream,
                    200,
                    &json!({"status": "ok", "model": ctx.cfg.served_name, "engine_ready": true, "uptime_s": ctx.stats.uptime_s()}),
                )
            } else {
                write_json(
                    &mut stream,
                    503,
                    &json!({"status": "loading", "model": ctx.cfg.served_name, "engine_ready": false, "uptime_s": ctx.stats.uptime_s()}),
                )
            }
        }
        ("GET", "/v1/models") => write_json(
            &mut stream,
            200,
            &json!({
                "object": "list",
                "data": [{
                    "id": ctx.cfg.served_name,
                    "object": "model",
                    "created": now_unix(),
                    "owned_by": "dragha_engine-rust",
                    "context_length": ctx.cfg.max_model_len,
                    "max_model_len": ctx.cfg.max_model_len,
                    "max_reasoning_tokens": ctx.cfg.max_reasoning_tokens,
                    "max_response_tokens": ctx.cfg.max_response_tokens,
                    "default_reasoning_effort": ctx.cfg.default_reasoning_effort
                }]
            }),
        ),
        ("GET", "/") | ("GET", "/dashboard") => {
            if ctx.cfg.dashboard_enabled {
                write_response(
                    &mut stream,
                    200,
                    "text/html; charset=utf-8",
                    DASHBOARD_HTML.as_bytes(),
                )
            } else {
                write_error(&mut stream, 404, "dashboard disabled (--disable-dashboard)")
            }
        }
        ("GET", "/metrics") => write_json(
            &mut stream,
            200,
            &ctx.stats
                .snapshot(&ctx.cfg, ctx.engine_ready.load(Ordering::Acquire)),
        ),
        ("POST", "/v1/completions") => handle_completion(&mut stream, &request, &ctx, false),
        ("POST", "/v1/chat/completions") => handle_completion(&mut stream, &request, &ctx, true),
        (_, "/predict") => handle_predict(&mut stream, &request, &ctx),
        ("GET", _) | ("POST", _) => write_error(&mut stream, 404, &format!("unknown path: {path}")),
        _ => write_error(&mut stream, 405, "method not allowed"),
    };

    if let Err(error) = result {
        if error.kind() != io::ErrorKind::BrokenPipe
            && error.kind() != io::ErrorKind::ConnectionReset
        {
            eprintln!("[genai-perf-server] connection error: {error}");
        }
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() -> Result<(), String> {
    let cfg = ServerConfig::from_args(std::env::args().skip(1))?;

    let tokenizer = cfg
        .model_path
        .as_ref()
        .filter(|dir| has_hf_tokenizer_files(dir))
        .map(|dir| {
            Mutex::new(dragha_engine::model_executor::model_loader::get_hf_tokenizer(
                dir, false, None, None,
            ))
        });

    let servecast_state = Arc::new(OnceLock::new());
    let engine_ready = Arc::new(AtomicBool::new(false));
    let engine_live = Arc::new(EngineLiveStats::default());
    let (engine_tx, engine_rx) = mpsc::channel();
    let engine_cfg = cfg.clone();
    let engine_servecast = servecast_state.clone();
    let engine_ready_flag = engine_ready.clone();
    let engine_live_flag = engine_live.clone();
    thread::Builder::new()
        .name("dragha_engine-engine".to_string())
        .spawn(move || {
            run_engine_loop(
                engine_rx,
                engine_cfg,
                engine_servecast,
                engine_ready_flag,
                engine_live_flag,
            )
        })
        .map_err(|error| format!("failed to spawn engine thread: {error}"))?;

    let close_think_token_id = resolve_close_think_token_id(tokenizer.as_ref());
    let ctx = Arc::new(ServerCtx {
        cfg: cfg.clone(),
        engine_tx,
        tokenizer,
        close_think_token_id,
        servecast_state,
        engine_ready,
        stats: Arc::new(DashboardStats::with_engine_live(engine_live)),
    });

    let listener = TcpListener::bind(cfg.bind_addr())
        .map_err(|error| format!("failed to bind {}: {error}", cfg.bind_addr()))?;
    println!(
        "[genai-perf-server] listening on http://{} (model={})",
        cfg.bind_addr(),
        cfg.served_name
    );
    println!(
        "[genai-perf-server] dashboard: http://{}/dashboard  endpoints: GET /health, GET /metrics, GET /v1/models, POST /v1/completions, POST /v1/chat/completions, POST /predict",
        cfg.bind_addr()
    );
    println!("[genai-perf-server] press Ctrl+C to stop");

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let ctx = ctx.clone();
                thread::Builder::new()
                    .name("genai-perf-http".to_string())
                    .spawn(move || handle_connection(stream, ctx))
                    .ok();
            }
            Err(error) => eprintln!("[genai-perf-server] accept failed: {error}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_template_follows_the_qwen4_layout() {
        let body = json!({
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "again"}
            ]
        });
        let text = apply_chat_template(&body).unwrap();
        assert_eq!(
            text,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nhi<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        let think_body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": true}
        });
        assert_eq!(
            apply_chat_template(&think_body).unwrap(),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        assert!(apply_chat_template(&json!({})).is_err());
    }

    #[test]
    fn stream_decoder_emits_only_the_new_suffix() {
        let dir = std::env::temp_dir().join("dragha_engine_genai_tokenizer");
        std::fs::create_dir_all(&dir).unwrap();
        let vocab = serde_json::json!({
            "model": {"vocab": {"he": 10, "llo": 11, "!": 12}, "merges": []},
            "added_tokens": [
                {"id": 0, "content": "<s>", "special": true},
                {"id": 1, "content": "</s>", "special": true},
                {"id": 2, "content": "<pad>", "special": true}
            ]
        });
        let cfg = serde_json::json!({
            "bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>",
            "add_bos_token": false, "add_eos_token": false
        });
        std::fs::write(dir.join("tokenizer.json"), vocab.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), cfg.to_string()).unwrap();

        let tokenizer = Mutex::new(dragha_engine::model_executor::model_loader::get_hf_tokenizer(
            dir.to_str().unwrap(),
            false,
            None,
            None,
        ));
        let expected = tokenizer.lock().unwrap().decode(&[10, 11, 12]);
        let mut decoder = StreamDecoder::default();
        let mut out = String::new();
        for id in [10, 11, 12] {
            out.push_str(&decoder.push(&tokenizer, id));
        }
        // Incremental deltas must reconstruct the full decode exactly.
        assert_eq!(out, expected);
    }

    #[test]
    fn model_path_requires_real_weights() {
        let dir = std::env::temp_dir().join("dragha_engine_genai_model_path");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        let args = vec![
            "--model-path".to_string(),
            dir.to_string_lossy().to_string(),
            "--load-format".to_string(),
            "dummy".to_string(),
        ];
        let err = ServerConfig::from_args(args.into_iter()).unwrap_err();
        assert!(err.contains("requires real weights"), "{err}");
    }

    #[test]
    fn explicit_load_format_survives_model_path_in_either_order() {
        let dir = std::env::temp_dir().join("dragha_engine_genai_load_format_order");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        let dir_str = dir.to_string_lossy().to_string();

        let cfg_before = ServerConfig::from_args(
            [
                "--load-format",
                "cuda",
                "--model-path",
                dir_str.as_str(),
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap();
        assert_eq!(cfg_before.load_format, "cuda");
        assert_eq!(cfg_before.model_path.as_deref(), Some(dir_str.as_str()));

        let cfg_after = ServerConfig::from_args(
            [
                "--model-dir",
                dir_str.as_str(),
                "--load-format",
                "cuda",
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap();
        assert_eq!(cfg_after.load_format, "cuda");

        let cfg_default = ServerConfig::from_args(
            ["--model-path", dir_str.as_str()]
                .into_iter()
                .map(String::from),
        )
        .unwrap();
        assert_eq!(cfg_default.load_format, "auto");
        assert_eq!(cfg_default.drafter_path, None);

        let cfg_draft = ServerConfig::from_args(
            [
                "--model-path",
                dir_str.as_str(),
                "--drafter-path",
                dir_str.as_str(),
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap();
        assert_eq!(cfg_draft.drafter_path.as_deref(), Some(dir_str.as_str()));
    }

    #[test]
    fn predict_endpoint_handles_lifecycle_and_shared_predictor() {
        use dragha_engine::engine::profile_server::KvCapacity;
        use dragha_engine::engine::servecast::advisor::{
            estimate_workload, hardware_from_sku, StoragePrecision, WorkloadShape,
        };
        use dragha_engine::engine::servecast::runtime::ServeCastRuntime;
        use dragha_engine::engine::servecast::{ModelParams, ServeCast, TimingCoefficients};

        let ctx_slot: Arc<OnceLock<Arc<RwLock<ServeCastHttpState>>>> = Arc::new(OnceLock::new());
        let engine_ready = Arc::new(AtomicBool::new(false));
        let (engine_tx, _engine_rx) = mpsc::channel();
        let ctx = Arc::new(ServerCtx {
            cfg: ServerConfig::default(),
            engine_tx,
            tokenizer: None,
            close_think_token_id: None,
            servecast_state: ctx_slot.clone(),
            engine_ready: engine_ready.clone(),
            stats: Arc::new(DashboardStats::new()),
        });

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_ctx = ctx.clone();
        let _server = thread::spawn(move || {
            for stream in listener.incoming().take(7) {
                if let Ok(stream) = stream {
                    handle_connection(stream, server_ctx.clone());
                }
            }
        });

        let post = |method: &str, target: &str, body: &[u8]| -> (u16, Value) {
            let mut stream = TcpStream::connect(addr).unwrap();
            let req = format!(
                "{method} {target} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(req.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
            let mut raw = String::new();
            stream.read_to_string(&mut raw).unwrap();
            let (head, json_body) = raw.split_once("\r\n\r\n").unwrap();
            let status: u16 = head
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            (status, serde_json::from_str(json_body).unwrap())
        };

        // 1. Before engine initializes -> 503 on /health and /predict.
        let (status, health_loading) = post("GET", "/health", b"");
        assert_eq!(status, 503);
        assert_eq!(health_loading["status"], json!("loading"));
        let (status, _) = post("POST", "/predict", b"{}");
        assert_eq!(status, 503);

        // 2. Engine ready, ServeCast not configured -> 200 on /health, 404 on /predict.
        engine_ready.store(true, Ordering::Release);
        let (status, health_ok) = post("GET", "/health", b"");
        assert_eq!(status, 200);
        assert_eq!(health_ok["status"], json!("ok"));
        let state = Arc::new(RwLock::new(ServeCastHttpState::default()));
        let _ = ctx_slot.set(state.clone());
        let (status, _) = post("POST", "/predict", b"{}");
        assert_eq!(status, 404);

        // 3. Method not allowed -> 405.
        let (status, _) = post("GET", "/predict", b"");
        assert_eq!(status, 405);

        // 4. Configured predictor -> 400 on invalid input, 200 matching advisor::estimate_workload.
        let model = ModelParams {
            hidden_size: 16,
            num_layers: 3,
            num_query_heads: 4,
            num_kv_heads: 2,
            vocab_size: 32,
            ffn_intermediate_size: 32,
            weight_bytes_per_parameter: 2.0,
            kv_cache_bytes_per_element: 2.0,
            moe: None,
        };
        let hardware =
            hardware_from_sku("rtx-5070-ti", StoragePrecision::Bf16, None, vec![1, 2]).unwrap();
        let predictor =
            ServeCast::new(model, hardware, TimingCoefficients::default(), Some(0.1)).unwrap();
        let kv_capacity = Some(KvCapacity {
            configured_blocks: 16,
            tokens_per_block: 16,
            configured_token_capacity: 256,
            full_attention_bytes: 65536,
        });
        *state.write().unwrap() = ServeCastHttpState {
            runtime: Some(ServeCastRuntime::for_prediction(predictor.clone())),
            kv_capacity,
        };
        let (status, _) = post("POST", "/predict", br#"{"requests":0}"#);
        assert_eq!(status, 400);

        let body = br#"{"requests":2,"input_tokens":4,"output_tokens":2,"prefill_chunk_tokens":3}"#;
        let (status, resp) = post("POST", "/predict", body);
        assert_eq!(status, 200);
        let expected = estimate_workload(
            &predictor,
            &serde_json::from_slice::<WorkloadShape>(body).unwrap(),
        )
        .unwrap();
        let expected_json: Value =
            serde_json::from_str(&serde_json::to_string(&expected.estimate).unwrap()).unwrap();
        assert_eq!(resp["prediction"]["prediction"]["estimate"], expected_json);
        assert_eq!(
            resp["prediction"]["kv_capacity"]["configured_blocks"],
            json!(16)
        );
    }

    #[test]
    fn dashboard_serves_html_and_metrics_reports_recorded_requests() {
        use std::io::Read as _;

        let (engine_tx, _engine_rx) = mpsc::channel();
        let ctx = Arc::new(ServerCtx {
            cfg: ServerConfig::default(),
            engine_tx,
            tokenizer: None,
            close_think_token_id: None,
            servecast_state: Arc::new(OnceLock::new()),
            engine_ready: Arc::new(AtomicBool::new(true)),
            stats: Arc::new(DashboardStats::new()),
        });

        // Record one completed request directly: no engine thread is running
        // in this test, so completion traffic itself is covered by the
        // end-to-end smoke test against the real server binary.
        let started = Instant::now();
        ctx.stats.begin();
        ctx.stats.finish("cmpl-test-1", true, false, "ok", 7, 5, 3, Some(12.5), started);
        ctx.stats.begin();
        ctx.stats.finish("cmpl-test-2", false, true, "aborted", 4, 2, 0, None, started);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_ctx = ctx.clone();
        let _server = thread::spawn(move || {
            for stream in listener.incoming().take(3) {
                if let Ok(stream) = stream {
                    handle_connection(stream, server_ctx.clone());
                }
            }
        });

        let get = |target: &str| -> (u16, String, String) {
            let mut stream = TcpStream::connect(addr).unwrap();
            let req = format!(
                "GET {target} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(req.as_bytes()).unwrap();
            let mut raw = String::new();
            stream.read_to_string(&mut raw).unwrap();
            let (head, body) = raw.split_once("\r\n\r\n").unwrap();
            let status: u16 = head
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            let content_type = head
                .lines()
                .find(|l| l.to_ascii_lowercase().starts_with("content-type:"))
                .unwrap_or("")
                .to_string();
            (status, content_type, body.to_string())
        };

        // Dashboard HTML at /dashboard and at /.
        for target in ["/dashboard", "/"] {
            let (status, content_type, body) = get(target);
            assert_eq!(status, 200, "{target}");
            assert!(content_type.contains("text/html"), "{content_type}");
            assert!(body.contains("DraghaEngine Engine"), "{target} body");
            assert!(body.contains("/metrics"), "{target} body references metrics");
        }

        // Metrics snapshot reflects the recorded requests.
        let (status, _, body) = get("/metrics");
        assert_eq!(status, 200);
        let metrics: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(metrics["engine_ready"], json!(true));
        assert_eq!(metrics["totals"]["requests_started"], json!(2));
        assert_eq!(metrics["totals"]["requests_completed"], json!(1));
        assert_eq!(metrics["totals"]["requests_failed"], json!(1));
        assert_eq!(metrics["totals"]["active_requests"], json!(0));
        assert_eq!(metrics["totals"]["prompt_tokens"], json!(11));
        assert_eq!(metrics["totals"]["completion_tokens"], json!(7));
        assert_eq!(metrics["totals"]["cached_tokens"], json!(3));
        assert_eq!(metrics["latency"]["ttft_p50_ms"], json!(12.5));
        // Engine scheduler snapshot (no engine thread in this test: zeros).
        assert_eq!(metrics["engine"]["prefill_requests"], json!(0));
        assert_eq!(metrics["engine"]["running_requests"], json!(0));
        assert_eq!(metrics["engine"]["active_requests"], json!(0));
        assert_eq!(metrics["engine"]["prefilled_tokens"], json!(0));
        assert_eq!(metrics["engine"]["kv_total_blocks"], json!(0));
        // Host load section is always present (values may be null off-Linux).
        assert!(metrics["system"].is_object());
        assert!(metrics["system"].get("cpu_pct").is_some());
        assert!(metrics["system"]["gpus"].is_array());
        assert_eq!(metrics["config"]["served_name"], json!(ctx.cfg.served_name));
        assert_eq!(metrics["recent"][0]["id"], json!("cmpl-test-2"));
        assert_eq!(metrics["recent"][0]["status"], json!("aborted"));
        assert_eq!(metrics["recent"][1]["status"], json!("ok"));
    }

    #[test]
    fn engine_live_stats_track_prefill_and_active_requests() {
        let cfg = ServerConfig {
            num_layers: 2,
            vocab_size: 128,
            num_gpu_blocks: 256,
            max_model_len: 1024,
            ..Default::default()
        };
        let (mut engine, _tokenizer) = create_engine(&cfg).expect("engine creates");
        let live = EngineLiveStats::default();

        // Idle engine: scheduler counters zero, KV pool sized.
        publish_engine_live(&engine, &live);
        assert_eq!(live.prefill.load(Ordering::Relaxed), 0);
        assert_eq!(live.running.load(Ordering::Relaxed), 0);
        assert_eq!(live.active.load(Ordering::Relaxed), 0);
        assert!(live.kv_total_blocks.load(Ordering::Relaxed) > 0);
        // Block 0 is reserved by the block manager, so it reads as used.
        assert!(live.kv_used_blocks.load(Ordering::Relaxed) <= 1);

        // Queued request: in prefill (and active) before its first step.
        let params = SamplingParams::builder()
            .temperature(0.0)
            .max_tokens(4)
            .build()
            .expect("sampling params");
        let added = engine.add_request(AddRequest {
            request_id: "live-1".to_string(),
            sampling_params: Some(params),
            prompt_token_ids: vec![1, 2, 3, 4],
            enqueue: true,
            ..Default::default()
        });
        assert!(added.expect("add_request").is_some());
        publish_engine_live(&engine, &live);
        assert_eq!(live.prefill.load(Ordering::Relaxed), 1);
        assert_eq!(live.active.load(Ordering::Relaxed), 1);
        assert_eq!(live.running.load(Ordering::Relaxed), 0);
        assert_eq!(live.prefilled_tokens.load(Ordering::Relaxed), 0);

        // Drain the engine: request counts return to zero, but the cumulative
        // prefill counter holds the 4 prompt tokens the engine processed.
        for _ in 0..128 {
            if !engine.has_unfinished_requests() {
                break;
            }
            engine.step().expect("engine step");
        }
        publish_engine_live(&engine, &live);
        assert_eq!(live.prefill.load(Ordering::Relaxed), 0);
        assert_eq!(live.running.load(Ordering::Relaxed), 0);
        assert_eq!(live.active.load(Ordering::Relaxed), 0);
        assert_eq!(live.prefilled_tokens.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn chat_template_supports_tools_and_multi_turn_tool_responses() {
        let body = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "limit": {"type": "integer"}
                        },
                        "required": ["path"]
                    }
                }
            }],
            "messages": [
                {"role": "user", "content": "Read Cargo.toml"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\",\"limit\":50}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "[package]\nname = \"dragha_engine\""}
            ]
        });
        let rendered = apply_chat_template(&body).unwrap();
        assert!(rendered.contains("<tools>"), "missing tools header: {rendered}");
        assert!(rendered.contains("\"name\":\"read_file\""));
        assert!(rendered.contains("<tool_call>\n<function=read_file>\n<parameter=limit>\n50\n</parameter>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>")
            || rendered.contains("<parameter=path>\nCargo.toml\n</parameter>"));
        assert!(rendered.contains("<|im_start|>tool\n[package]\nname = \"dragha_engine\"\n<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn qwen4_tool_call_parser_extracts_xml_and_schema_types() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "line": {"type": "integer"},
                        "dry_run": {"type": "boolean"},
                        "content": {"type": "string"}
                    }
                }
            }
        })];
        let inner = "\n<function=edit_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=line>\n42\n</parameter>\n<parameter=dry_run>\nfalse\n</parameter>\n<parameter=content>\nfn a() {\n  println!(\"hi\");\n}\n</parameter>\n</function>\n";
        let parsed = parse_qwen4_tool_call_body(inner, &tools).unwrap();
        assert_eq!(parsed.name, "edit_file");
        let args: Value = serde_json::from_str(&parsed.arguments_json).unwrap();
        assert_eq!(args["path"], json!("src/main.rs"));
        assert_eq!(args["line"], json!(42));
        assert_eq!(args["dry_run"], json!(false));
        assert_eq!(args["content"], json!("fn a() {\n  println!(\"hi\");\n}"));
    }

    #[test]
    fn stream_chat_parser_handles_split_tags_thinking_and_stop() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "run_cmd",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
            }
        })];
        let mut p = StreamChatParser::new(true, tools, vec!["DONE".to_string()]);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        let pieces = [
            "Need ", "to run.<", "/th", "ink>Running ", "now.<tool_", "call>\n<function=run_cmd>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_", "call>All DONE extra",
        ];
        for piece in pieces {
            let mut ev = StreamChatEvents::default();
            p.push(piece, &mut ev);
            reasoning.push_str(&ev.reasoning_delta);
            content.push_str(&ev.content_delta);
            calls.extend(ev.tool_calls);
        }
        let mut tail = StreamChatEvents::default();
        p.finish(&mut tail);
        reasoning.push_str(&tail.reasoning_delta);
        content.push_str(&tail.content_delta);
        calls.extend(tail.tool_calls);

        assert_eq!(reasoning, "Need to run.");
        assert_eq!(content, "Running now.All ");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "run_cmd");
        assert_eq!(serde_json::from_str::<Value>(&calls[0].arguments_json).unwrap(), json!({"cmd": "ls"}));
    }

    #[test]
    fn decode_chunked_body_parses_valid_chunks() {
        let raw = b"5\r\n{\"a\":\r\n3\r\n123\r\n1\r\n}\r\n0\r\n\r\n";
        let decoded = decode_chunked_body(raw, 1024).unwrap().unwrap();
        assert_eq!(decoded, b"{\"a\":123}");
    }

    #[test]
    fn reasoning_and_response_budgets_respect_1m_and_caps() {
        let cfg = ServerConfig::from_args(
            [
                "--max-model-len", "1048576",
                "--max-reasoning-tokens", "262144",
                "--max-response-tokens", "131072",
                "--default-max-tokens", "131072",
                "--default-reasoning-effort", "high",
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap();
        assert_eq!(cfg.max_model_len, 1_048_576);
        assert_eq!(cfg.max_reasoning_tokens, 262_144);
        assert_eq!(cfg.max_response_tokens, 131_072);
        assert_eq!(cfg.default_reasoning_effort, "high");

        let rendered = apply_chat_template_with_default(
            &json!({"messages": [{"role": "user", "content": "hi"}]}),
            &cfg.default_reasoning_effort,
        )
        .unwrap();
        assert!(rendered.starts_with("<|im_start|>system\nReasoning effort is set to high."));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));
    }

    #[test]
    fn stream_chat_parser_extracts_tool_call_without_closing_think_tag() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        })];
        let mut p = StreamChatParser::new(true, tools, Vec::new());
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        let pieces = [
            "Checking ",
            "file directly.<tool_",
            "call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>",
        ];
        for piece in pieces {
            let mut ev = StreamChatEvents::default();
            p.push(piece, &mut ev);
            reasoning.push_str(&ev.reasoning_delta);
            content.push_str(&ev.content_delta);
            calls.extend(ev.tool_calls);
        }
        let mut tail = StreamChatEvents::default();
        p.finish(&mut tail);
        reasoning.push_str(&tail.reasoning_delta);
        content.push_str(&tail.content_delta);
        calls.extend(tail.tool_calls);

        assert_eq!(reasoning, "Checking file directly.");
        assert_eq!(content, "");
        assert_eq!(p.emitted_tool_calls, 1);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].arguments_json).unwrap(),
            json!({"path": "Cargo.toml"})
        );
    }

    #[test]
    fn stream_decoder_clears_buffer_on_complete_utf8() {
        let dir = std::env::temp_dir().join("dragha_engine_genai_stream_o1");
        std::fs::create_dir_all(&dir).unwrap();
        let vocab = serde_json::json!({
            "model": {"vocab": {"a": 10, "b": 11, "c": 12}, "merges": []},
            "added_tokens": [
                {"id": 0, "content": "<s>", "special": true},
                {"id": 1, "content": "</s>", "special": true},
                {"id": 2, "content": "<pad>", "special": true}
            ]
        });
        let cfg = serde_json::json!({
            "bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>",
            "add_bos_token": false, "add_eos_token": false
        });
        std::fs::write(dir.join("tokenizer.json"), vocab.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), cfg.to_string()).unwrap();

        let tokenizer = Mutex::new(dragha_engine::model_executor::model_loader::get_hf_tokenizer(
            dir.to_str().unwrap(),
            false,
            None,
            None,
        ));
        let expected = tokenizer.lock().unwrap().decode(&[10, 11, 12]);
        let mut decoder = StreamDecoder::default();
        let mut out = String::new();
        for id in [10, 11, 12] {
            out.push_str(&decoder.push(&tokenizer, id));
            assert!(decoder.ids.is_empty(), "complete UTF-8 token should clear buffer");
            assert!(decoder.text.is_empty());
        }
        assert_eq!(out, expected);
    }

    #[test]
    fn reasoning_effort_max_maps_to_xhigh() {
        let body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "max"
        });
        assert_eq!(chat_reasoning_effort_with_default(&body, "high"), "xhigh");
        let rendered = apply_chat_template_with_default(&body, "high").unwrap();
        assert!(rendered.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."));
    }

    #[test]
    fn explicit_seed_is_deterministic_and_omitted_seed_is_fresh_nonzero() {
        use std::collections::HashSet;

        let (engine_tx, engine_rx) = mpsc::channel();
        let ctx = ServerCtx {
            cfg: ServerConfig::default(),
            engine_tx,
            tokenizer: None,
            close_think_token_id: None,
            servecast_state: Arc::new(OnceLock::new()),
            engine_ready: Arc::new(AtomicBool::new(false)),
            stats: Arc::new(DashboardStats::new()),
        };

        // Explicit seed on chat and completion requests produces deterministic seq_seed.
        for (chat, body) in [
            (
                true,
                json!({
                    "messages": [{"role": "user", "content": "hello"}],
                    "temperature": 0.6,
                    "seed": 42
                }),
            ),
            (
                false,
                json!({
                    "prompt": "hello",
                    "temperature": 0.6,
                    "seed": 42
                }),
            ),
        ] {
            let spec = build_prompt_spec(&body, chat, &ctx).expect("explicit seed spec");
            assert_eq!(spec.seed, Some(42));
            submit(&ctx, spec).expect("submit");
            let EngineMsg::Submit(job) = engine_rx.try_recv().expect("queued job");
            let params = build_job_sampling_params(&job).expect("sampling params");
            assert_eq!(params.seq_seed, 42);
        }

        // Explicit seed=0 stays deterministic 0; negative i64 maps deterministically.
        for (seed_val, expected_u64) in [(0_i64, 0_u64), (-7_i64, (-7_i64) as u64)] {
            let body = json!({
                "messages": [{"role": "user", "content": "hello"}],
                "seed": seed_val
            });
            let spec = build_prompt_spec(&body, true, &ctx).expect("seed spec");
            assert_eq!(spec.seed, Some(seed_val));
            submit(&ctx, spec).expect("submit");
            let EngineMsg::Submit(job) = engine_rx.try_recv().expect("queued job");
            let params = build_job_sampling_params(&job).expect("sampling params");
            assert_eq!(params.seq_seed, expected_u64);
        }

        // Non-integer seed is rejected.
        let invalid_body = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "seed": "not-an-integer"
        });
        assert!(build_prompt_spec(&invalid_body, true, &ctx).is_err());

        // Omitted seed (and explicit null) generate distinct non-zero per-request seeds.
        let mut seen = HashSet::new();
        for i in 0..16 {
            let body = if i % 2 == 0 {
                json!({
                    "messages": [{"role": "user", "content": "hello"}],
                    "temperature": 0.6
                })
            } else {
                json!({
                    "prompt": "hello",
                    "temperature": 0.6,
                    "seed": Value::Null
                })
            };
            let spec = build_prompt_spec(&body, i % 2 == 0, &ctx).expect("unseeded spec");
            assert_eq!(spec.seed, None);
            submit(&ctx, spec).expect("submit");
            let EngineMsg::Submit(job) = engine_rx.try_recv().expect("queued job");
            let params = build_job_sampling_params(&job).expect("sampling params");
            assert_ne!(params.seq_seed, 0, "unseeded seq_seed must be non-zero");
            assert!(
                seen.insert(params.seq_seed),
                "unseeded seq_seed {} collided across consecutive requests",
                params.seq_seed
            );
        }
    }

    #[test]
    fn prompt_logprobs_spec_parsing_and_sampling_params() {
        fn ctx_with_cfg(cfg: ServerConfig) -> (ServerCtx, Receiver<EngineMsg>) {
            let (engine_tx, engine_rx) = mpsc::channel();
            (ServerCtx {
                cfg,
                engine_tx,
                tokenizer: None,
                close_think_token_id: None,
                servecast_state: Arc::new(OnceLock::new()),
                engine_ready: Arc::new(AtomicBool::new(false)),
                stats: Arc::new(DashboardStats::new()),
            }, engine_rx)
        }

        let (ctx, _engine_rx) = ctx_with_cfg(ServerConfig::default());

        // Enabled on completions: flag reaches the job and sampling params,
        // while plain generation sampling stays as requested.
        let body = json!({
            "prompt": "hello",
            "prompt_logprobs": true,
            "max_tokens": 1,
            "stream": false,
            "temperature": 0.0
        });
        let spec = build_prompt_spec(&body, false, &ctx).expect("scoring spec");
        assert!(spec.prompt_logprobs);
        submit(&ctx, spec).expect("submit scoring job");

        // Absent flag: unchanged normal serving behaviour.
        let body = json!({"prompt": "hello", "max_tokens": 1});
        let spec = build_prompt_spec(&body, false, &ctx).expect("plain spec");
        assert!(!spec.prompt_logprobs);
        submit(&ctx, spec).expect("submit plain job");

        // Non-boolean prompt_logprobs is rejected.
        let body = json!({"prompt": "hello", "prompt_logprobs": 1, "max_tokens": 1});
        let err = build_prompt_spec(&body, false, &ctx).err().expect("must reject");
        assert!(err.contains("must be a boolean"), "{err}");

        // Streaming scoring is rejected (contract is stream=false).
        let body = json!({
            "prompt": "hello",
            "prompt_logprobs": true,
            "max_tokens": 1,
            "stream": true
        });
        let err = build_prompt_spec(&body, false, &ctx).err().expect("must reject");
        assert!(err.contains("stream=false"), "{err}");

        // Chat completions cannot request prompt logprobs.
        let body = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "prompt_logprobs": true,
            "max_tokens": 1
        });
        let err = build_prompt_spec(&body, true, &ctx).err().expect("must reject");
        assert!(err.contains("/v1/completions"), "{err}");

        // Without chunked prefill, a prompt beyond the single-prefill budget
        // fails clearly instead of scoring partially.
        let mut cfg = ServerConfig::default();
        cfg.chunked_prefill = Some(false);
        cfg.max_num_batched_tokens = Some(4);
        let (ctx_small, _rx_small) = ctx_with_cfg(cfg);
        let body = json!({
            "prompt": "hello world this is long",
            "prompt_logprobs": true,
            "max_tokens": 1
        });
        let err = build_prompt_spec(&body, false, &ctx_small).err().expect("must reject");
        assert!(err.contains("single-prefill"), "{err}");
    }

    #[test]
    fn prompt_logprobs_job_reaches_sampling_params() {
        let (engine_tx, engine_rx) = mpsc::channel();
        let ctx = ServerCtx {
            cfg: ServerConfig::default(),
            engine_tx,
            tokenizer: None,
            close_think_token_id: None,
            servecast_state: Arc::new(OnceLock::new()),
            engine_ready: Arc::new(AtomicBool::new(false)),
            stats: Arc::new(DashboardStats::new()),
        };
        for (requested, expected) in [(true, true), (false, false)] {
            let body = json!({
                "prompt": "hello",
                "prompt_logprobs": requested,
                "max_tokens": 1,
                "temperature": 0.0
            });
            let spec = build_prompt_spec(&body, false, &ctx).expect("spec");
            submit(&ctx, spec).expect("submit");
            let EngineMsg::Submit(job) = engine_rx.recv().expect("queued job");
            assert_eq!(job.prompt_logprobs, expected);
            let params = build_job_sampling_params(&job).expect("sampling params");
            assert_eq!(params.prompt_logprobs, expected);
            assert_eq!(params.max_tokens, 1);
        }
    }

    #[test]
    fn prompt_logprobs_json_starts_null_and_matches_prompt_len() {
        assert_eq!(prompt_logprobs_json(&[]), json!([null]));
        assert_eq!(
            prompt_logprobs_json(&[-0.5, -2.0]),
            json!([null, -0.5, -2.0])
        );
    }

    #[test]
    fn stream_chat_parser_streams_tool_call_deltas_char_by_char_before_close() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "powershell",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"}
                    }
                }
            }
        })];
        let payload = "<tool_call><function=powershell><parameter=command>\nls -la\n</parameter></function></tool_call>";
        let close_tag_start = payload.find("</tool_call>").unwrap();

        let mut p = StreamChatParser::new(false, tools.clone(), Vec::new());
        let mut deltas_before_close = 0usize;
        let mut all_deltas: Vec<StreamToolCallDelta> = Vec::new();
        let mut calls: Vec<ParsedToolCall> = Vec::new();

        for (byte_idx, ch) in payload.char_indices() {
            let mut ev = StreamChatEvents::default();
            let mut s = [0u8; 4];
            p.push(ch.encode_utf8(&mut s), &mut ev);
            if byte_idx < close_tag_start {
                deltas_before_close += ev.tool_call_deltas.len();
            }
            all_deltas.extend(ev.tool_call_deltas);
            calls.extend(ev.tool_calls);
        }
        let mut tail = StreamChatEvents::default();
        p.finish(&mut tail);
        all_deltas.extend(tail.tool_call_deltas);
        calls.extend(tail.tool_calls);

        assert!(
            deltas_before_close >= 5,
            "expected multiple incremental tool_call_deltas before </tool_call>, got {deltas_before_close}"
        );
        assert_eq!(all_deltas[0].index, 0);
        assert_eq!(all_deltas[0].name.as_deref(), Some("powershell"));
        assert!(all_deltas[1..].iter().all(|d| d.index == 0 && d.name.is_none()));

        let concat_args: String = all_deltas
            .iter()
            .map(|d| d.arguments_delta.as_str())
            .collect();
        let parsed_streamed: Value =
            serde_json::from_str(&concat_args).expect("concatenated arguments_delta must be valid JSON");
        assert_eq!(parsed_streamed, json!({"command": "ls -la"}));

        let inner = payload
            .strip_prefix("<tool_call>")
            .unwrap()
            .strip_suffix("</tool_call>")
            .unwrap();
        let expected = parse_qwen4_tool_call_body(inner, &tools).unwrap();
        assert_eq!(
            parsed_streamed,
            serde_json::from_str::<Value>(&expected.arguments_json).unwrap()
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "powershell");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].arguments_json).unwrap(),
            json!({"command": "ls -la"})
        );
    }

    #[test]
    fn stream_chat_parser_handles_mixed_param_types_multi_call_json_fallback_and_eof() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "line": {"type": "integer"},
                        "dry_run": {"type": "boolean"},
                        "tags": {"type": "array"},
                        "content": {"type": "string"}
                    }
                }
            }
        })];
        let payload = concat!(
            "<tool_call>\n<function=edit_file>\n",
            "<parameter=path>\r\nsrc/main.rs\r\n</parameter>\n",
            "<parameter=line>\n42\n</parameter>\n",
            "<parameter=dry_run>\nfalse\n</parameter>\n",
            "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n",
            "<parameter=content>\nfn a() {\r\n  println!(\"hi \u{1F980}\");\n}\n</parameter>\n",
            "</function>\n</tool_call>",
            "<tool_call>\n{\"name\": \"ping\", \"arguments\": {\"n\": 2}}\n</tool_call>"
        );
        let mut p = StreamChatParser::new(false, tools.clone(), Vec::new());
        let mut by_idx: std::collections::BTreeMap<usize, (String, String)> =
            std::collections::BTreeMap::new();
        let mut calls: Vec<ParsedToolCall> = Vec::new();
        for ch in payload.chars() {
            let mut ev = StreamChatEvents::default();
            let mut buf = [0u8; 4];
            p.push(ch.encode_utf8(&mut buf), &mut ev);
            for d in ev.tool_call_deltas {
                let entry = by_idx.entry(d.index).or_default();
                if let Some(name) = d.name {
                    entry.0 = name;
                }
                entry.1.push_str(&d.arguments_delta);
            }
            calls.extend(ev.tool_calls);
        }
        let mut tail = StreamChatEvents::default();
        p.finish(&mut tail);
        calls.extend(tail.tool_calls);

        assert_eq!(by_idx.len(), 2);
        assert_eq!(by_idx[&0].0, "edit_file");
        let args0: Value = serde_json::from_str(&by_idx[&0].1).unwrap();
        assert_eq!(args0["path"], json!("src/main.rs"));
        assert_eq!(args0["line"], json!(42));
        assert_eq!(args0["dry_run"], json!(false));
        assert_eq!(args0["tags"], json!(["a", "b"]));
        assert_eq!(args0["content"], json!("fn a() {\n  println!(\"hi \u{1F980}\");\n}"));

        assert_eq!(by_idx[&1].0, "ping");
        assert_eq!(
            serde_json::from_str::<Value>(&by_idx[&1].1).unwrap(),
            json!({"n": 2})
        );
        assert_eq!(calls.len(), 2);

        // Truncated EOF mid-string-parameter closes into valid JSON.
        let mut p_eof = StreamChatParser::new(false, tools, Vec::new());
        let mut ev = StreamChatEvents::default();
        p_eof.push(
            "<tool_call><function=edit_file><parameter=path>\nsrc/lib",
            &mut ev,
        );
        p_eof.finish(&mut ev);
        let concat_eof: String = ev
            .tool_call_deltas
            .iter()
            .map(|d| d.arguments_delta.as_str())
            .collect();
        let parsed_eof: Value =
            serde_json::from_str(&concat_eof).expect("EOF-closed JSON must be valid");
        assert_eq!(parsed_eof, json!({"path": "src/lib"}));
    }

    #[test]
    fn answer_room_flag_and_think_budget_propagation() {
        assert_eq!(compute_answer_room("auto", 1536), Some(512));
        assert_eq!(compute_answer_room("auto", 300), Some(100));
        assert_eq!(compute_answer_room("auto", 255), None);
        assert_eq!(compute_answer_room("auto", 131072), Some(512));
        assert_eq!(compute_answer_room("off", 1536), None);
        assert_eq!(compute_answer_room("0", 1536), None);
        assert_eq!(compute_answer_room("200", 1536), Some(200));
        assert_eq!(compute_answer_room("200", 200), None);

        let cfg_auto = ServerConfig::from_args(std::iter::empty()).unwrap();
        assert_eq!(cfg_auto.answer_room, "auto");
        let cfg_num = ServerConfig::from_args(
            ["--answer-room", "384"].into_iter().map(String::from),
        )
        .unwrap();
        assert_eq!(cfg_num.answer_room, "384");
        assert!(ServerConfig::from_args(
            ["--answer-room", "invalid"].into_iter().map(String::from),
        )
        .is_err());

        // Resolve </think> token ID from a tokenizer and verify propagation into SamplingParams.
        struct ThinkTok;
        impl Tokenizer for ThinkTok {
            fn encode(&self, text: &str) -> Vec<i32> {
                if text == "</think>" {
                    vec![151668]
                } else {
                    text.bytes().map(|b| b as i32).collect()
                }
            }
            fn decode(&self, ids: &[i32]) -> String {
                if ids == [151668] {
                    "</think>".to_string()
                } else {
                    ids.iter().filter_map(|&b| u8::try_from(b).ok()).map(char::from).collect()
                }
            }
            fn eos_token_id(&self) -> i32 {
                151645
            }
            fn vocab_size(&self) -> usize {
                248320
            }
        }
        let tokenizer: Mutex<Box<dyn Tokenizer>> = Mutex::new(Box::new(ThinkTok));
        let close_id = resolve_close_think_token_id(Some(&tokenizer));
        assert_eq!(close_id, Some(151668));

        let (engine_tx, engine_rx) = mpsc::channel();
        let ctx = ServerCtx {
            cfg: ServerConfig::default(),
            engine_tx,
            tokenizer: Some(tokenizer),
            close_think_token_id: close_id,
            servecast_state: Arc::new(OnceLock::new()),
            engine_ready: Arc::new(AtomicBool::new(false)),
            stats: Arc::new(DashboardStats::new()),
        };

        // Thinking enabled with max_tokens=1536 -> answer_room=512 -> think_budget=1024
        let body_think = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1536,
            "reasoning_effort": "high"
        });
        let spec = build_prompt_spec(&body_think, true, &ctx).unwrap();
        assert!(spec.prepend_think_tag);
        assert_eq!(spec.think_budget_tokens, Some(1024));
        assert_eq!(spec.close_think_token_id, Some(151668));
        submit(&ctx, spec).unwrap();
        let EngineMsg::Submit(job) = engine_rx.try_recv().unwrap();
        let params = build_job_sampling_params(&job).unwrap();
        assert_eq!(params.think_budget_tokens, Some(1024));
        assert_eq!(params.close_think_token_id, Some(151668));

        // Thinking disabled -> think_budget_tokens is None
        let body_no_think = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1536,
            "reasoning_effort": "off"
        });
        let spec_off = build_prompt_spec(&body_no_think, true, &ctx).unwrap();
        assert!(!spec_off.prepend_think_tag);
        assert_eq!(spec_off.think_budget_tokens, None);
        assert_eq!(spec_off.close_think_token_id, None);
    }

    #[test]
    fn min_tokens_and_top_k_parsing_and_propagation() {
        struct DummyTok;
        impl Tokenizer for DummyTok {
            fn encode(&self, text: &str) -> Vec<i32> {
                text.bytes().map(|b| b as i32).collect()
            }
            fn decode(&self, ids: &[i32]) -> String {
                ids.iter().filter_map(|&b| u8::try_from(b).ok()).map(char::from).collect()
            }
            fn eos_token_id(&self) -> i32 {
                151645
            }
            fn vocab_size(&self) -> usize {
                248320
            }
        }
        let (engine_tx, engine_rx) = mpsc::channel();
        let ctx = ServerCtx {
            cfg: ServerConfig::default(),
            engine_tx,
            tokenizer: Some(Mutex::new(Box::new(DummyTok))),
            close_think_token_id: None,
            servecast_state: Arc::new(OnceLock::new()),
            engine_ready: Arc::new(AtomicBool::new(false)),
            stats: Arc::new(DashboardStats::new()),
        };

        // Valid arXiv:2612.17856 chat sampling & fixed-length completion parameters.
        let spec_chat = build_prompt_spec(
            &json!({
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "max_tokens": 256,
                "min_tokens": 64
            }),
            true,
            &ctx,
        )
        .unwrap();
        assert_eq!(spec_chat.top_k, Some(20));
        assert_eq!(spec_chat.min_tokens, Some(64));
        submit(&ctx, spec_chat).unwrap();
        let EngineMsg::Submit(job) = engine_rx.try_recv().unwrap();
        let params = build_job_sampling_params(&job).unwrap();
        assert_eq!(params.top_k, 20);
        assert_eq!(params.min_tokens, 64);

        // Invalid top_k values -> 400 error.
        for bad_k in [json!(0), json!(-2), json!("twenty")] {
            let err = build_prompt_spec(
                &json!({"prompt": "hi", "top_k": bad_k}),
                false,
                &ctx,
            )
            .err()
            .expect("invalid top_k must error");
            assert!(err.contains("top_k"), "unexpected error: {err}");
        }

        // Invalid min_tokens values -> 400 error.
        for bad_m in [json!(-1), json!("eight"), json!(300)] {
            let err = build_prompt_spec(
                &json!({"prompt": "hi", "max_tokens": 128, "min_tokens": bad_m}),
                false,
                &ctx,
            )
            .err()
            .expect("invalid min_tokens must error");
            assert!(err.contains("min_tokens"), "unexpected error: {err}");
        }
    }

    #[test]
    fn mtp_spec_steps_cli_flag_and_profile_interaction() {
        struct LocalEnvRestore(Vec<(&'static str, Option<String>)>);
        impl LocalEnvRestore {
            fn capture(keys: &[&'static str]) -> Self {
                Self(keys.iter().map(|&k| (k, std::env::var(k).ok())).collect())
            }
        }
        impl Drop for LocalEnvRestore {
            fn drop(&mut self) {
                for (k, v) in &self.0 {
                    match v {
                        Some(val) => std::env::set_var(k, val),
                        None => std::env::remove_var(k),
                    }
                }
                rearm_all();
            }
        }
        let _restore = LocalEnvRestore::capture(&[
            "DRAGHAENGINE_MTP_SPEC_STEPS",
            "DRAGHAENGINE_PROFILE",
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_CPU_NUM_GPU_BLOCKS",
        ]);
        for k in [
            "DRAGHAENGINE_MTP_SPEC_STEPS",
            "DRAGHAENGINE_PROFILE",
            "DRAGHAENGINE_USE_NEXTN_DECODE",
        ] {
            std::env::remove_var(k);
        }

        let default_cfg = ServerConfig::from_args(std::iter::empty()).unwrap();
        assert_eq!(default_cfg.mtp_spec_steps, None);

        for valid in 0..=4 {
            let cfg = ServerConfig::from_args(
                ["--mtp-spec-steps", &valid.to_string()]
                    .into_iter()
                    .map(String::from),
            )
            .unwrap();
            assert_eq!(cfg.mtp_spec_steps, Some(valid));
        }

        for bad in ["-1", "5", "two"] {
            let err = ServerConfig::from_args(
                ["--mtp-spec-steps", bad].into_iter().map(String::from),
            )
            .err()
            .expect("invalid --mtp-spec-steps must error");
            assert!(err.contains("--mtp-spec-steps"), "unexpected error: {err}");
        }

        // DRAGHAENGINE_PROFILE=perf enables mtp_spec_steps=2 while dummy engine still starts cleanly.
        std::env::set_var("DRAGHAENGINE_PROFILE", "perf");
        let mut dummy_cfg = ServerConfig::default();
        dummy_cfg.num_gpu_blocks = 64;
        dummy_cfg.max_model_len = 256;
        dummy_cfg.max_num_seqs = 4;
        let (_engine, _tok) = create_engine(&dummy_cfg).unwrap();
        assert_eq!(dragha_engine::environ::Envs::dragha_engine_mtp_spec_steps(), 2);
        assert_eq!(dragha_engine::environ::Envs::dragha_engine_use_nextn_decode(), 0);

        // Explicit --mtp-spec-steps 0 overrides perf profile.
        dummy_cfg.mtp_spec_steps = Some(0);
        let (_engine2, _tok2) = create_engine(&dummy_cfg).unwrap();
        assert_eq!(dragha_engine::environ::Envs::dragha_engine_mtp_spec_steps(), 0);
    }

    #[test]
    fn penalties_and_modelopt_cli_flags_parse_and_propagate() {
        struct LocalEnvRestore(Vec<(&'static str, Option<String>)>);
        impl LocalEnvRestore {
            fn capture(keys: &[&'static str]) -> Self {
                Self(keys.iter().map(|&k| (k, std::env::var(k).ok())).collect())
            }
        }
        impl Drop for LocalEnvRestore {
            fn drop(&mut self) {
                for (k, v) in &self.0 {
                    match v {
                        Some(val) => std::env::set_var(k, val),
                        None => std::env::remove_var(k),
                    }
                }
                dragha_engine::environ::rearm_all();
            }
        }

        let _restore = LocalEnvRestore::capture(&[
            "DRAGHAENGINE_MTP_ADAPTIVE_K",
            "DRAGHAENGINE_DRAFT_VOCAB_PATH",
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_CPU_NUM_GPU_BLOCKS",
        ]);
        std::env::remove_var("DRAGHAENGINE_MTP_ADAPTIVE_K");
        std::env::remove_var("DRAGHAENGINE_DRAFT_VOCAB_PATH");

        let cli_cfg = ServerConfig::from_args(
            [
                "--mtp-adaptive-k",
                "--draft-vocab-path",
                "/tmp/qwen4_d2t.bin",
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap();
        assert_eq!(cli_cfg.mtp_adaptive_k, Some(true));
        assert_eq!(
            cli_cfg.draft_vocab_path.as_deref(),
            Some("/tmp/qwen4_d2t.bin")
        );

        let (engine_tx, engine_rx) = mpsc::channel();
        let ctx = ServerCtx {
            cfg: ServerConfig::default(),
            engine_tx,
            tokenizer: None,
            close_think_token_id: None,
            servecast_state: Arc::new(OnceLock::new()),
            engine_ready: Arc::new(AtomicBool::new(false)),
            stats: Arc::new(DashboardStats::new()),
        };

        let spec = build_prompt_spec(
            &json!({
                "prompt": "solve scicode",
                "temperature": 0.6,
                "presence_penalty": 1.5,
                "frequency_penalty": 0.25,
                "repetition_penalty": 1.15
            }),
            false,
            &ctx,
        )
        .unwrap();
        assert_eq!(spec.presence_penalty, 1.5);
        assert_eq!(spec.frequency_penalty, 0.25);
        assert_eq!(spec.repetition_penalty, 1.15);

        submit(&ctx, spec).unwrap();
        let EngineMsg::Submit(job) = engine_rx.try_recv().unwrap();
        let params = build_job_sampling_params(&job).unwrap();
        assert_eq!(params.presence_penalty, 1.5);
        assert_eq!(params.frequency_penalty, 0.25);
        assert_eq!(params.repetition_penalty, 1.15);
        assert!(params.has_penalties());

        // Invalid penalty values -> clean 400 validation errors.
        for (field, bad) in [
            ("presence_penalty", json!(2.5)),
            ("presence_penalty", json!(-2.5)),
            ("frequency_penalty", json!("high")),
            ("repetition_penalty", json!(0.0)),
            ("repetition_penalty", json!(-1.0)),
        ] {
            let err = build_prompt_spec(
                &json!({"prompt": "hi", field: bad}),
                false,
                &ctx,
            )
            .err()
            .expect("invalid penalty must error");
            assert!(err.contains(field), "unexpected error: {err}");
        }
    }
}
