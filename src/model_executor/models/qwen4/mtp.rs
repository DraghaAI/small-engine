//! Native checkpoint-bundled Qwen4 Multi-Token Prediction (`mtp.layers.0.*`) drafter.
//!
//! Implements the exact `Qwen4ExpMTP` 1-layer QSA+MoE+HC architecture directly from
//! unmodified `Qwen/Qwen4-35B-A3B-FP8` checkpoints (1,565 `mtp.*` tensors; zero duplicate
//! VRAM for shared target `embed_tokens` and `lm_head`):
//! - Pool A 11th QSA layer (`layer_id = 40`, `qsa_idx = 10`) stores MTP KV + INT8 indexer
//!   keys so `HybridPrefixCache` snapshots/restores MTP KV automatically.
//! - KV-only prefill & post-verify catch-up runs only the 1,664-row tail slice of
//!   `qkv_idx_proj` (`k + v + index_qk`, skipping 8,192-row `q_proj`, attention, `o_proj`,
//!   MoE, mixer, and `lm_head`) for `< 0.3%` prefill overhead.
//! - Single CUDA Graph captures all `K` draft steps (`step 0` + `step 1..K-1` with
//!   `index_share_for_mtp_iteration`, zero inter-step host sync) across `B = 1..=64`
//!   bucketed to `MTP_GRAPH_BUCKETS`.

use std::collections::HashSet;
use std::path::Path;

use crate::environ::Envs;
use crate::sampling_params::SamplingParams;

/// Bucketed batch sizes for native MTP Draft Graphs and Target Verify Graphs (`B = 1..=128`).
/// Matches powers-of-two plus `{24, 48, 96}` (omitting `3` avoids a ~60 ms lazy capture pause
/// during `C=4` burst ramp-up/drain since `total_q=9` and `12` share the same low-M MoE regime).
pub const MTP_GRAPH_BUCKETS: &[usize] = &[1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128];

/// Maximum concurrent request batch size supported by native MTP speculative decoding.
pub const MTP_MAX_BATCH: usize = 128;

/// Maximum sparse candidate set size (`top_k` / `top_p`) passed between draft and verify kernels.
pub const MTP_MAX_CANDS: usize = 512;

/// Select the smallest bucket in [`MTP_GRAPH_BUCKETS`] that fits `batch`, or `None` if `batch`
/// is `0` or exceeds [`MTP_MAX_BATCH`].
#[inline]
pub fn mtp_graph_bucket(batch: usize) -> Option<usize> {
    if batch == 0 || batch > MTP_MAX_BATCH {
        return None;
    }
    MTP_GRAPH_BUCKETS.iter().copied().find(|&b| b >= batch)
}

/// Monotonic tiered workspace pre-allocation batch size in `{4, 16, 64}` (capped by
/// `max_num_seqs` while always `>= batch`) so agentic workloads (`c <= 4` at 425K) avoid
/// allocating 64-way verify checkpoint slabs while high-concurrency runs (`C=16, 64`)
/// amortize allocations without pointer thrash.
///
/// When `DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH=true` (implied by `perf`/`multi-gpu`),
/// pre-sizes directly to `cap` (`max_num_seqs.clamp(1, MTP_MAX_BATCH)` rounded up to a
/// graph bucket) on first capture so concurrency ramps (`C=1 -> 64`) never reallocate
/// workspaces or evict captured target-verify CUDA graphs mid-traffic.
#[inline]
pub fn mtp_alloc_tier_batch(batch: usize, max_num_seqs: usize) -> usize {
    let cap = max_num_seqs.clamp(1, MTP_MAX_BATCH);
    let bucket = mtp_graph_bucket(batch).unwrap_or(batch.clamp(1, MTP_MAX_BATCH));
    if Envs::dragha_engine_mtp_prealloc_max_batch() {
        let cap_bucket = mtp_graph_bucket(cap).unwrap_or(cap);
        return cap_bucket.max(bucket);
    }
    let tier = if bucket <= 4 {
        4
    } else if bucket <= 16 {
        16
    } else if bucket <= 64 {
        64
    } else {
        128
    };
    tier.min(cap).max(bucket)
}

/// Sparse token-index stride for MTP draft steps (`indexer_budget + compress_ratio - 1 + pad`),
/// rounded up to a multiple of 8 (`32 B` aligned) so Step `1..K-1` self-index appends never
/// overflow the shared buffer.
#[inline]
pub fn mtp_sparse_stride(indexer_budget: usize, compress_ratio: usize, spec_steps: usize) -> usize {
    let raw = indexer_budget
        .saturating_add(compress_ratio.saturating_sub(1))
        .saturating_add(spec_steps.max(4));
    (raw + 7) & !7
}

/// Identity of the pinned block-table metadata region staged for one MTP draft step.
/// A layout change (batch bucket, max blocks, or reallocated host/device staging buffer)
/// forces a full block-table upload because the previous device copy is no longer valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpBlockTableLayout {
    pub rows: usize,
    pub max_blocks: usize,
    pub dev_base: u64,
    pub host_base: u64,
}

/// Result of synchronizing host block-table rows with the cached device copy.
/// updates holds changed (row, start_col, end_col) spans for incremental H2D copies.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MtpBlockTableDelta {
    pub invalidated: bool,
    pub updates: Vec<(usize, usize, usize)>,
}

/// Incremental staged block-table cache for the MTP draft metadata H2D upload.
///
/// At long context (1M tokens, C=64) the padded block table is multiple MiB while
/// only a handful of entries change when a decode step crosses a KV block boundary
/// (or one row changes after a prefix-cache restore). Tracking the last uploaded
/// contents lets the hot path upload only changed spans instead of memset+copy+upload
/// the entire padded table every step.
#[derive(Clone, Debug, Default)]
pub struct MtpBlockTableCache {
    layout: Option<MtpBlockTableLayout>,
    table: Vec<usize>,
    prev_lens: Vec<usize>,
}

#[inline]
fn write_block_id_le(host_region: &mut [u8], elem: usize, id: usize) {
    let off = elem * 4;
    host_region[off..off + 4].copy_from_slice(&(id as i32).to_le_bytes());
}

impl MtpBlockTableCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Synchronize host_region (row-major [rows, max_blocks] little-endian i32 bytes)
    /// with active block tables (rows >= active.len() are zero-padded).
    pub fn sync(
        &mut self,
        layout: MtpBlockTableLayout,
        active: &[&[usize]],
        host_region: &mut [u8],
    ) -> MtpBlockTableDelta {
        let rows = layout.rows;
        let cols = layout.max_blocks;
        let elems = rows.saturating_mul(cols);
        let host_bytes = elems.saturating_mul(4);
        assert!(
            host_region.len() >= host_bytes,
            "MTP block-table host region too small: {} < {host_bytes}",
            host_region.len()
        );
        let active_rows = active.len().min(rows);
        if self.layout != Some(layout)
            || self.table.len() != elems
            || self.prev_lens.len() != rows
        {
            self.layout = Some(layout);
            self.table.clear();
            self.table.resize(elems, 0);
            host_region[..host_bytes].fill(0);
            self.prev_lens.clear();
            self.prev_lens.resize(rows, 0);
            for (r, bt) in active[..active_rows].iter().enumerate() {
                let n = bt.len().min(cols);
                if n == 0 {
                    continue;
                }
                let base = r * cols;
                self.table[base..base + n].copy_from_slice(&bt[..n]);
                for (c, &id) in bt[..n].iter().enumerate() {
                    write_block_id_le(host_region, base + c, id);
                }
                self.prev_lens[r] = n;
            }
            return MtpBlockTableDelta {
                invalidated: true,
                updates: Vec::new(),
            };
        }

        let mut updates = Vec::new();
        for r in 0..rows {
            let base = r * cols;
            if r < active_rows {
                let bt = active[r];
                let n = bt.len().min(cols);
                let prev = self.prev_lens[r];
                let cache_row = &mut self.table[base..base + cols];
                let prefix_same = cache_row[..n] == bt[..n];
                if !prefix_same {
                    let mut lo = 0usize;
                    while lo < n && cache_row[lo] == bt[lo] {
                        lo += 1;
                    }
                    let mut hi = n;
                    while hi > lo && cache_row[hi - 1] == bt[hi - 1] {
                        hi -= 1;
                    }
                    let update_end = hi.max(prev.min(cols));
                    for c in lo..update_end {
                        let v = if c < n { bt[c] } else { 0 };
                        cache_row[c] = v;
                        write_block_id_le(host_region, base + c, v);
                    }
                    if lo < update_end {
                        updates.push((r, lo, update_end));
                    }
                } else if prev > n {
                    let end = prev.min(cols);
                    cache_row[n..end].fill(0);
                    for c in n..end {
                        write_block_id_le(host_region, base + c, 0);
                    }
                    if n < end {
                        updates.push((r, n, end));
                    }
                }
                self.prev_lens[r] = n;
            } else {
                let prev = self.prev_lens[r];
                if prev > 0 {
                    let end = prev.min(cols);
                    let cache_row = &mut self.table[base..base + cols];
                    cache_row[..end].fill(0);
                    for c in 0..end {
                        write_block_id_le(host_region, base + c, 0);
                    }
                    updates.push((r, 0, end));
                    self.prev_lens[r] = 0;
                }
            }
        }
        MtpBlockTableDelta {
            invalidated: false,
            updates,
        }
    }
}

/// Outcome of best-effort draft-vocabulary attachment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DraftVocabLoadOutcome {
    Ready(DraftVocabMap),
    Fallback(String),
}

/// Load DRAGHAENGINE_DRAFT_VOCAB_PATH for MTP/DFlash2 attachment. Missing, unreadable
/// or malformed files are reported as DraftVocabLoadOutcome::Fallback so serving
/// starts full-vocab instead of failing at startup. Verification always runs on the
/// full target vocabulary either way, so the fallback is lossless.
pub fn load_draft_vocab_for_attach(
    path: &Path,
    expected_target_vocab: usize,
) -> DraftVocabLoadOutcome {
    match DraftVocabMap::load_from_path(path, expected_target_vocab) {
        Ok(outcome_map) => DraftVocabLoadOutcome::Ready(outcome_map),
        Err(err) => DraftVocabLoadOutcome::Fallback(err),
    }
}

/// Only true allocation failures are fatal during hot-vocab attachment; format,
/// shape, or missing-operator errors fall back to the full-vocab head.
#[inline]
pub fn draft_vocab_attach_error_is_fatal(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("out of memory") || lower.contains("outofmemory")
}

/// Returns `true` iff the checkpoint tensor name set contains the native Qwen4 MTP head.
pub fn has_native_mtp_tensors(actual: &HashSet<String>) -> bool {
    const PROBES: &[&str] = &[
        "mtp.layers.0.self_attn.q_proj.weight",
        "model.language_model.mtp.layers.0.self_attn.q_proj.weight",
        "model.mtp.layers.0.self_attn.q_proj.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "model.language_model.mtp.pre_fc_norm_embedding.weight",
        "model.mtp.pre_fc_norm_embedding.weight",
    ];
    PROBES.iter().any(|name| actual.contains(*name))
}

/// Read `text_config.mtp.rope_theta` (or top-level `mtp.rope_theta`) from `config.json`,
/// falling back to `fallback` (typically the backbone's `rope_theta = 10_000_000.0`).
pub fn read_mtp_rope_theta(dir: &Path, fallback: f32) -> f32 {
    let path = dir.join("config.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return fallback;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return fallback;
    };
    v.get("text_config")
        .and_then(|tc| tc.get("mtp"))
        .or_else(|| v.get("mtp"))
        .and_then(|m| m.get("rope_theta"))
        .and_then(serde_json::Value::as_f64)
        .filter(|&theta| theta.is_finite() && theta > 0.0)
        .map(|theta| theta as f32)
        .unwrap_or(fallback)
}

fn mtp_env_bool(name: &str, default_val: bool) -> bool {
    match std::env::var(name) {
        Ok(val) => {
            let t = val.trim();
            if t == "1"
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case("yes")
                || t.eq_ignore_ascii_case("on")
            {
                true
            } else if t == "0"
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("no")
                || t.eq_ignore_ascii_case("off")
            {
                false
            } else {
                default_val
            }
        }
        Err(_) => default_val,
    }
}

fn mtp_env_i32(name: &str, default_val: i32) -> i32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
        .unwrap_or(default_val)
}

/// Runtime configuration for the native Qwen4 MTP drafter (`mtp.layers.0.*`).
#[derive(Clone, Debug, PartialEq)]
pub struct MtpConfig {
    /// Number of speculative draft tokens per step (`K`, typically `2`, range `1..=4`).
    pub spec_steps: usize,
    /// RoPE theta for `mtp.layers.0` (`10_000_000.0` in `Qwen4-35B-A3B-FP8`).
    pub rope_theta: f32,
    /// Pool A layer index assigned to MTP (`num_hidden_layers = 40`, `qsa_layer_idx = 10`).
    pub kv_layer_idx: usize,
    /// RoPE position offset (`DRAGHAENGINE_MTP_POS_OFFSET`, default `0`, matching vLLM 0.35.0).
    pub pos_offset: i32,
    /// Whether draft steps `>= 1` skip the QSA indexer and reuse Step 0's top-k indices
    /// (`DRAGHAENGINE_MTP_INDEX_SHARE`, default `true`).
    pub index_share: bool,
    /// Whether `T > 0` draft steps sample stochastically and export sparse `q` candidates
    /// (`DRAGHAENGINE_MTP_STOCHASTIC_DRAFT`, default `true`).
    pub stochastic_draft: bool,
    /// Whether MTP draft steps capture/replay a single CUDA Graph
    /// (`DRAGHAENGINE_MTP_DRAFT_CUDA_GRAPH`, default `true`, respects `DRAGHAENGINE_ENFORCE_EAGER`).
    pub draft_cuda_graph: bool,
    /// Periodic acceptance-rate telemetry logging (`DRAGHAENGINE_MTP_LOG_STATS`, default `false`).
    pub log_stats: bool,
    /// EMA acceptance-adaptive `K_eff` controller (`DRAGHAENGINE_MTP_ADAPTIVE_K`, default `false`, ModelOpt C3).
    pub adaptive_k: bool,
}

impl MtpConfig {
    /// Construct [`MtpConfig`] from explicit structural parameters and runtime env knobs.
    pub fn from_env(spec_steps: usize, rope_theta: f32, kv_layer_idx: usize) -> Self {
        let enforce_eager = Envs::dragha_engine_enforce_eager();
        Self {
            spec_steps: spec_steps.clamp(1, 4),
            rope_theta,
            kv_layer_idx,
            pos_offset: mtp_env_i32("DRAGHAENGINE_MTP_POS_OFFSET", 0),
            index_share: mtp_env_bool("DRAGHAENGINE_MTP_INDEX_SHARE", true),
            stochastic_draft: mtp_env_bool("DRAGHAENGINE_MTP_STOCHASTIC_DRAFT", true),
            draft_cuda_graph: !enforce_eager && mtp_env_bool("DRAGHAENGINE_MTP_DRAFT_CUDA_GRAPH", true),
            log_stats: mtp_env_bool("DRAGHAENGINE_MTP_LOG_STATS", false),
            adaptive_k: Envs::dragha_engine_mtp_adaptive_k(),
        }
    }
}

/// ModelOpt C3: Confidence / EMA acceptance-adaptive speculative step controller (`K_eff in 0..=K_max`).
///
/// Tracks an exponential moving average (`alpha = 0.2`, initial `0.75`) of `accepted / K_eff`:
/// - `ema_acc < 0.20` and `K_eff > 1` -> step down `K_eff -= 1`.
/// - `ema_acc < 0.10` for 4 consecutive steps -> bypass to `K_eff = 0` (1-token decode) with a
///   single `K = 1` probe every 16 steps to re-engage cleanly when acceptance recovers.
/// - `ema_acc > 0.65` and `K_eff < K_max` -> step up `K_eff += 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MtpAdaptiveKController {
    pub enabled: bool,
    pub k_max: usize,
    pub k_eff: usize,
    pub ema_acc: f32,
    pub alpha: f32,
    pub low_streak: usize,
    pub bypass_steps: usize,
}

impl MtpAdaptiveKController {
    pub fn new(k_max: usize, enabled: bool) -> Self {
        let k_max = k_max.clamp(1, 4);
        Self {
            enabled,
            k_max,
            k_eff: k_max,
            ema_acc: 0.75,
            alpha: 0.20,
            low_streak: 0,
            bypass_steps: 0,
        }
    }

    /// Number of speculative draft tokens (`0..=k_max`) to run on the upcoming decode step.
    pub fn current_k(&self) -> usize {
        if !self.enabled || self.k_max < 2 {
            return self.k_max;
        }
        if self.k_eff == 0 {
            if self.bypass_steps >= 16 {
                1
            } else {
                0
            }
        } else {
            self.k_eff.min(self.k_max)
        }
    }

    /// Update EMA acceptance and adapt `k_eff` after a verified step.
    pub fn record_step(&mut self, k_used: usize, total_accepted: usize, batch: usize) {
        if !self.enabled || self.k_max < 2 || batch == 0 {
            return;
        }
        if k_used == 0 {
            self.bypass_steps += 1;
            return;
        }
        let step_rate = (total_accepted as f32 / (k_used * batch) as f32).clamp(0.0, 1.0);
        self.ema_acc = self.alpha * step_rate + (1.0 - self.alpha) * self.ema_acc;
        if self.k_eff == 0 {
            self.bypass_steps = 0;
            if self.ema_acc >= 0.20 || step_rate >= 0.50 {
                self.k_eff = 1;
                self.low_streak = 0;
            }
            return;
        }
        if self.ema_acc < 0.10 {
            self.low_streak += 1;
        } else {
            self.low_streak = 0;
        }
        if self.low_streak >= 4 {
            self.k_eff = 0;
            self.bypass_steps = 0;
        } else if self.ema_acc < 0.20 && self.k_eff > 1 {
            self.k_eff -= 1;
        } else if self.ema_acc > 0.65 && self.k_eff < self.k_max {
            self.k_eff += 1;
        }
    }
}

/// Magic header for ModelOpt C4 binary hot-vocab draft mapping (`d2t.bin`).
pub const DRAFT_VOCAB_MAGIC: &[u8; 4] = b"QD2T";
pub const DRAFT_VOCAB_FORMAT_VERSION: u32 = 1;

/// ModelOpt C4: Frequency-calibrated hot-vocab `draft -> target` token ID map (`d2t`).
///
/// Supports both the 16-byte `QD2T` v1 binary format emitted by `scripts/calibrate_draft_vocab.py`
/// and JSON (`[...]` or `{"d2t": [...]}` / `{"bin_path": "..."}`). Target verification always runs
/// on the full target vocabulary so speculative acceptance remains 100% lossless.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftVocabMap {
    pub draft_vocab_size: usize,
    pub target_vocab_size: usize,
    /// Strictly increasing target token IDs in `[0, target_vocab_size)` of length `draft_vocab_size`.
    pub d2t: Vec<i32>,
}

impl DraftVocabMap {
    /// Construct and validate a `DraftVocabMap`.
    pub fn new(d2t: Vec<i32>, target_vocab_size: usize) -> Result<Self, String> {
        let draft_vocab_size = d2t.len();
        if draft_vocab_size == 0 || draft_vocab_size > target_vocab_size {
            return Err(format!(
                "invalid draft_vocab_size={draft_vocab_size} for target_vocab_size={target_vocab_size}"
            ));
        }
        let target_i32 = i32::try_from(target_vocab_size)
            .map_err(|_| format!("target_vocab_size {target_vocab_size} overflows i32"))?;
        let mut prev = -1i32;
        for &tid in &d2t {
            if tid <= prev || tid >= target_i32 {
                return Err(format!(
                    "d2t IDs must be strictly increasing in [0, {target_vocab_size}), saw {tid} after {prev}"
                ));
            }
            prev = tid;
        }
        Ok(Self {
            draft_vocab_size,
            target_vocab_size,
            d2t,
        })
    }

    /// Parse binary `QD2T` v1 payload (`16B` little-endian header + `draft_V` `i32`s).
    pub fn from_bin_bytes(raw: &[u8], expected_target_vocab: usize) -> Result<Self, String> {
        if raw.len() < 16 {
            return Err(format!(
                "d2t binary too short ({} bytes, need >= 16)",
                raw.len()
            ));
        }
        if &raw[0..4] != DRAFT_VOCAB_MAGIC {
            return Err(format!(
                "invalid d2t binary magic {:?}, expected {:?}",
                &raw[0..4],
                DRAFT_VOCAB_MAGIC
            ));
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        if version != DRAFT_VOCAB_FORMAT_VERSION {
            return Err(format!(
                "unsupported d2t binary version {version}, expected {DRAFT_VOCAB_FORMAT_VERSION}"
            ));
        }
        let draft_v = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let target_v = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        if expected_target_vocab > 0 && target_v != expected_target_vocab {
            return Err(format!(
                "d2t target_vocab_size mismatch: file has {target_v}, model has {expected_target_vocab}"
            ));
        }
        let expected_len = 16usize
            .checked_add(draft_v.checked_mul(4).ok_or("d2t payload size overflow")?)
            .ok_or("d2t file size overflow")?;
        if raw.len() != expected_len {
            return Err(format!(
                "d2t binary length mismatch: got {} bytes, expected {expected_len} for draft_vocab_size={draft_v}",
                raw.len()
            ));
        }
        let mut d2t = Vec::with_capacity(draft_v);
        for chunk in raw[16..].chunks_exact(4) {
            d2t.push(i32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Self::new(d2t, target_v)
    }

    /// Encode this map into the exact `QD2T` v1 binary format.
    pub fn to_bin_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.draft_vocab_size * 4);
        out.extend_from_slice(DRAFT_VOCAB_MAGIC);
        out.extend_from_slice(&DRAFT_VOCAB_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.draft_vocab_size as u32).to_le_bytes());
        out.extend_from_slice(&(self.target_vocab_size as u32).to_le_bytes());
        for &id in &self.d2t {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out
    }

    /// Parse `d2t.bin` or `d2t.json` from disk.
    pub fn load_from_path(path: &Path, expected_target_vocab: usize) -> Result<Self, String> {
        let raw = std::fs::read(path)
            .map_err(|e| format!("failed to read draft vocab map {}: {e}", path.display()))?;
        if raw.len() >= 4 && &raw[0..4] == DRAFT_VOCAB_MAGIC {
            return Self::from_bin_bytes(&raw, expected_target_vocab);
        }
        let text = std::str::from_utf8(&raw).map_err(|e| {
            format!(
                "{} is neither QD2T binary nor UTF-8 JSON: {e}",
                path.display()
            )
        })?;
        let val: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
        if let Some(arr) = val
            .as_array()
            .or_else(|| val.get("d2t").and_then(serde_json::Value::as_array))
        {
            let target_v = val
                .get("target_vocab_size")
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(expected_target_vocab);
            if expected_target_vocab > 0 && target_v != expected_target_vocab {
                return Err(format!(
                    "d2t JSON target_vocab_size mismatch: file has {target_v}, model has {expected_target_vocab}"
                ));
            }
            let mut d2t = Vec::with_capacity(arr.len());
            for item in arr {
                let id = item
                    .as_i64()
                    .and_then(|v| i32::try_from(v).ok())
                    .ok_or_else(|| format!("non-integer token id in {}", path.display()))?;
                d2t.push(id);
            }
            return Self::new(d2t, target_v);
        }
        if let Some(bin_rel) = val.get("bin_path").and_then(serde_json::Value::as_str) {
            let bin_path = Path::new(bin_rel);
            let resolved = if bin_path.is_absolute() {
                bin_path.to_path_buf()
            } else {
                path.parent()
                    .map(|p| p.join(bin_path))
                    .unwrap_or_else(|| bin_path.to_path_buf())
            };
            let bin_raw = std::fs::read(&resolved).map_err(|e| {
                format!(
                    "failed to read bin_path {} referenced by {}: {e}",
                    resolved.display(),
                    path.display()
                )
            })?;
            return Self::from_bin_bytes(&bin_raw, expected_target_vocab);
        }
        Err(format!(
            "{}: expected QD2T binary, JSON array, {{\"d2t\": [...]}} or {{\"bin_path\": \"...\"}}",
            path.display()
        ))
    }

    /// Map a target token ID (e.g. `eos_id`) into local draft vocabulary space `[0, draft_V)`,
    /// returning `-1` if absent. Uses binary search on the sorted `d2t` table.
    #[inline]
    pub fn map_target_to_draft(&self, target_id: i32) -> i32 {
        if target_id < 0 {
            return -1;
        }
        self.d2t
            .binary_search(&target_id)
            .map(|idx| idx as i32)
            .unwrap_or(-1)
    }
}

/// Sampling / verification epilogue mode baked into a target-verify CUDA graph key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VerifySampleMode {
    /// DFlash 2 legacy verify epilogue (returns all `batch * block_size` greedy target IDs).
    DFlash2Greedy,
    /// Native MTP greedy verify with fused `lm_head + argmax` (`all_greedy && total_q <= 16`).
    GreedyFused,
    /// Native MTP greedy verify with cuBLASLt `linear_nt` + `greedy_argmax` (`all_greedy && total_q > 16`).
    GreedyGemm,
    /// Native MTP exact lossless speculative rejection sampling (`any T > 0` or `min_toks_rem > 0`).
    RejectionSampling,
}

/// Returns `true` when opt-in per-phase MTP timing (`DRAGHAENGINE_MTP_TIMING=1`) is enabled.
/// Cached via `OnceLock` so the hot path incurs zero overhead when unset.
#[inline]
pub fn mtp_timing_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DRAGHAENGINE_MTP_TIMING")
            .ok()
            .is_some_and(|v| {
                let s = v.trim();
                !s.is_empty() && s != "0" && !s.eq_ignore_ascii_case("false")
            })
    })
}

/// Cumulative acceptance & opt-in phase-timing telemetry for native MTP speculative decoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MtpStats {
    pub steps: u64,
    pub seq_steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub emitted: u64,
    pub per_pos_accepted: [u64; 4],
    pub timing_steps: u64,
    pub overflow_steps: u64,
    pub draft_us: u64,
    pub snap_us: u64,
    pub verify_us: u64,
    pub rollback_us: u64,
    pub catchup_us: u64,
    pub total_us: u64,
}

impl MtpStats {
    pub fn record_step(&mut self, accepted_counts: &[usize], spec_steps: usize) {
        let batch = accepted_counts.len() as u64;
        if batch == 0 || spec_steps == 0 {
            return;
        }
        let mut step_acc = 0u64;
        for &a in accepted_counts {
            let clamped = a.min(spec_steps);
            step_acc += clamped as u64;
            for pos in 0..clamped.min(4) {
                self.per_pos_accepted[pos] += 1;
            }
        }
        self.steps += 1;
        self.seq_steps += batch;
        self.drafted += batch * spec_steps as u64;
        self.accepted += step_acc;
        self.emitted += step_acc + batch;
    }

    pub fn record_timing(
        &mut self,
        draft_us: u64,
        snap_us: u64,
        verify_us: u64,
        rollback_us: u64,
        catchup_us: u64,
        total_us: u64,
        overflowed: bool,
    ) {
        self.timing_steps += 1;
        if overflowed {
            self.overflow_steps += 1;
        }
        self.draft_us += draft_us;
        self.snap_us += snap_us;
        self.verify_us += verify_us;
        self.rollback_us += rollback_us;
        self.catchup_us += catchup_us;
        self.total_us += total_us;
    }

    pub fn format_timing(
        &self,
        batch: usize,
        spec_steps: usize,
        sparse: bool,
        sample_mode: VerifySampleMode,
    ) -> String {
        let n = self.timing_steps.max(1) as f64;
        let seq_steps = self.seq_steps.max(1) as f64;
        let mean_acc = self.accepted as f64 / seq_steps;
        let mean_emit = self.emitted as f64 / seq_steps;
        format!(
            "[qwen4-mtp-timing] steps={} batch={batch} K={spec_steps} mode={} sample={sample_mode:?} \
             mean_acc={mean_acc:.3}/{spec_steps} mean_emit={mean_emit:.3}/{} ov={} | \
             draft={:.3}ms snap={:.3}ms verify={:.3}ms rollback={:.3}ms catchup={:.3}ms total={:.3}ms",
            self.timing_steps,
            if sparse { "sparse" } else { "dense" },
            spec_steps + 1,
            self.overflow_steps,
            (self.draft_us as f64) / (1000.0 * n),
            (self.snap_us as f64) / (1000.0 * n),
            (self.verify_us as f64) / (1000.0 * n),
            (self.rollback_us as f64) / (1000.0 * n),
            (self.catchup_us as f64) / (1000.0 * n),
            (self.total_us as f64) / (1000.0 * n),
        )
    }

    pub fn format_summary(&self, spec_steps: usize) -> String {
        let seq_steps = self.seq_steps.max(1) as f64;
        let mean_accept = self.accepted as f64 / seq_steps;
        let mean_emit = self.emitted as f64 / seq_steps;
        let acc_rate = 100.0 * self.accepted as f64 / self.drafted.max(1) as f64;
        let mut pos_parts = Vec::with_capacity(spec_steps.min(4));
        for p in 0..spec_steps.min(4) {
            let pct = 100.0 * self.per_pos_accepted[p] as f64 / seq_steps;
            pos_parts.push(format!("pos{p}={pct:.1}%"));
        }
        format!(
            "[qwen4-mtp] steps={} seq_steps={} mean_accept={mean_accept:.3}/{spec_steps} \
             mean_emit={mean_emit:.3}/{} accept_rate={acc_rate:.1}% {}",
            self.steps,
            self.seq_steps,
            spec_steps + 1,
            pos_parts.join(" "),
        )
    }
}

/// Clamp raw GPU-verified `(raw_a, raw_bonus)` for one sequence against host stop guards:
/// `think_budget_tokens` + `close_think_token_id`, `eos_token_id` (respecting `ignore_eos`
/// and `min_tokens`), `max_tokens`, and `max_model_len`.
///
/// Returns `(final_accepted_count, final_bonus_token)` where `0 <= final_accepted_count <= raw_a`.
#[allow(clippy::too_many_arguments)]
pub fn clamp_mtp_accepted_and_bonus(
    raw_a: usize,
    raw_bonus: i32,
    draft_row: &[i32],
    sp: &SamplingParams,
    existing_out_ids: &[i32],
    total_len_0: usize,
    eos_token_id: i32,
    max_model_len: i32,
) -> (usize, i32) {
    let raw_a = raw_a.min(draft_row.len());
    let out_len_0 = existing_out_ids.len();
    let think_budget = sp.think_budget_tokens.unwrap_or(0);
    let close_id = sp.close_think_token_id;
    let mut seen_close = close_id.is_some_and(|cid| existing_out_ids.contains(&cid));
    let sp_eos = if sp.eos_id > 0 {
        Some(sp.eos_id as i32)
    } else {
        None
    };

    let mut final_a = raw_a;
    let mut final_bonus = raw_bonus;

    for k in 0..=raw_a {
        let cand = if k < raw_a { draft_row[k] } else { raw_bonus };
        let mut emitted = cand;

        if let Some(cid) = close_id {
            if think_budget > 0 && !seen_close && ((out_len_0 + k) as i32) >= think_budget {
                emitted = cid;
                seen_close = true;
                if cand != cid || k == raw_a {
                    final_a = k;
                    final_bonus = cid;
                    break;
                }
            } else if emitted == cid {
                seen_close = true;
            }
        }

        let out_idx_before = (out_len_0 + k) as i32;
        let new_out_len = out_idx_before + 1;
        let new_total_len = (total_len_0 + k + 1) as i32;
        let past_min_tokens = sp.min_tokens <= 0 || out_idx_before >= sp.min_tokens;
        let matches_eos = emitted == eos_token_id || sp_eos.is_some_and(|eid| emitted == eid);
        let is_eos = !sp.ignore_eos && past_min_tokens && matches_eos;
        let hit_max_tokens = sp.max_tokens > 0 && new_out_len >= sp.max_tokens;
        let hit_max_model_len = max_model_len > 0 && new_total_len >= max_model_len;
        if is_eos || hit_max_tokens || hit_max_model_len {
            final_a = k;
            final_bonus = emitted;
            break;
        }
    }

    (final_a, final_bonus)
}

/// Exact FP32 CPU filtered top-k / top-p probability distribution over one logits row.
/// Ties break in favor of smaller token ID. Returns sorted `(token_id, prob)` summing to `1.0`.
fn cpu_filtered_probs(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: i32,
    suppress_eos: i32,
) -> Vec<(i32, f32)> {
    let vocab = logits.len();
    if vocab == 0 {
        return Vec::new();
    }
    let eps = crate::sampling_params::SAMPLING_EPS as f32;
    let inv_t = if temperature > eps {
        1.0f32 / temperature
    } else {
        1.0f32
    };
    let mut pairs: Vec<(i32, f32)> = Vec::with_capacity(vocab);
    for (idx, &val) in logits.iter().enumerate() {
        let id = idx as i32;
        if suppress_eos >= 0 && id == suppress_eos {
            continue;
        }
        let s = if val.is_finite() {
            val * inv_t
        } else {
            f32::NEG_INFINITY
        };
        pairs.push((id, s));
    }
    if pairs.is_empty() {
        return vec![(0, 1.0)];
    }

    // Greedy path (`temperature <= SAMPLING_EPS || top_k == 1`).
    if temperature <= eps || top_k == 1 {
        let mut best_id = pairs[0].0;
        let mut best_val = pairs[0].1;
        for &(id, val) in &pairs[1..] {
            if val > best_val || (val == best_val && id < best_id) {
                best_id = id;
                best_val = val;
            }
        }
        return vec![(best_id, 1.0)];
    }

    // Sort descending by scaled logit, ties broken by smaller token ID.
    let cmp_desc = |a: &(i32, f32), b: &(i32, f32)| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    if top_k > 0 && (top_k as usize) < pairs.len() {
        let k = top_k as usize;
        pairs.select_nth_unstable_by(k - 1, cmp_desc);
        pairs.truncate(k);
    }
    pairs.sort_unstable_by(cmp_desc);

    let max_l = pairs[0].1;
    let mut sum_exp = 0.0f64;
    let mut exps: Vec<f64> = Vec::with_capacity(pairs.len());
    for &(_, l) in &pairs {
        let e = if max_l.is_finite() && l.is_finite() {
            ((l - max_l) as f64).exp()
        } else {
            0.0
        };
        exps.push(e);
        sum_exp += e;
    }
    if !(sum_exp > 0.0) {
        return vec![(pairs[0].0, 1.0)];
    }

    let p_thresh = top_p.clamp(0.0, 1.0) as f64;
    let mut keep = pairs.len();
    if p_thresh < 1.0 {
        let mut cum = 0.0f64;
        keep = 0;
        for &e in &exps {
            cum += e / sum_exp;
            keep += 1;
            if cum >= p_thresh {
                break;
            }
        }
        keep = keep.max(1);
    }

    let kept_sum: f64 = exps[..keep].iter().sum();
    let inv_kept = if kept_sum > 0.0 { 1.0 / kept_sum } else { 0.0 };
    pairs[..keep]
        .iter()
        .zip(&exps[..keep])
        .map(|(&(id, _), &e)| (id, (e * inv_kept) as f32))
        .collect()
}

fn cpu_sample_from_dist(dist: &[(i32, f32)], u: f32) -> i32 {
    if dist.is_empty() {
        return 0;
    }
    let u = (u as f64).clamp(0.0, 1.0 - f64::EPSILON);
    let mut cum = 0.0f64;
    for &(id, p) in dist {
        cum += (p.max(0.0)) as f64;
        if u < cum {
            return id;
        }
    }
    dist.last().map_or(0, |&(id, _)| id)
}

/// Exact CPU lossless speculative rejection verifier for a single sequence (used ONLY when
/// `qwen_mtp_verify_sample_top_k_top_p` reports `*out_overflow != 0`, and for unit tests).
///
/// Matches the GPU kernel contract in `#11` / `#15`:
/// - `logits_seq`: `[(num_spec + 1) * vocab_size]` FP32 target logits for positions `0..=num_spec`.
/// - `draft_ids`: `[num_spec]` draft tokens `d_0..d_{K-1}`.
/// - `draft_cands`: optional per-step sparse draft distribution `q_j` (`None` or empty slice =>
///   Case A Dirac; non-empty => Case B stochastic `alpha = min(1, p(d)/q(d))`, residual
///   `norm(max(0, p - q))`).
/// - `u_accept`: `[num_spec]`, `u_bonus`: `[num_spec + 1]`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_rejection_verify_seq(
    logits_seq: &[f32],
    vocab_size: usize,
    draft_ids: &[i32],
    draft_cands: Option<&[Vec<(i32, f32)>]>,
    temperature: f32,
    top_p: f32,
    top_k: i32,
    eos_id: i32,
    min_toks_rem: i32,
    u_accept: &[f32],
    u_bonus: &[f32],
) -> (usize, i32) {
    let num_spec = draft_ids.len();
    let is_greedy = temperature <= 1e-6 || top_k == 1;

    for j in 0..num_spec {
        let row = &logits_seq[j * vocab_size..(j + 1) * vocab_size];
        let suppress = if (j as i32) < min_toks_rem {
            eos_id
        } else {
            -1
        };
        let p_dist = cpu_filtered_probs(row, temperature, top_p, top_k, suppress);
        let d = draft_ids[j];
        if is_greedy {
            let best = p_dist.first().map_or(0, |&(id, _)| id);
            if best != d {
                return (j, best);
            }
            continue;
        }

        let p_d = p_dist
            .iter()
            .find(|&&(id, _)| id == d)
            .map_or(0.0f32, |&(_, p)| p);
        let q_slice = draft_cands
            .and_then(|c| c.get(j))
            .map(Vec::as_slice)
            .filter(|s| !s.is_empty());

        if let Some(q_dist) = q_slice {
            // Case B: stochastic draft distribution q_j.
            let q_d = q_dist
                .iter()
                .find(|&&(id, _)| id == d)
                .map_or(0.0f32, |&(_, q)| q);
            let alpha = if q_d > 0.0 {
                (p_d / q_d).min(1.0)
            } else {
                0.0
            };
            if u_accept[j] < alpha {
                continue;
            }
            // Residual r(v) = norm(max(0, p(v) - q(v))) over v in supp(p).
            let mut residual: Vec<(i32, f32)> = Vec::with_capacity(p_dist.len());
            let mut sum_r = 0.0f64;
            for &(id, pv) in &p_dist {
                let qv = q_dist
                    .iter()
                    .find(|&&(qid, _)| qid == id)
                    .map_or(0.0f32, |&(_, q)| q);
                let diff = (pv - qv).max(0.0);
                if diff > 0.0 {
                    residual.push((id, diff));
                    sum_r += diff as f64;
                }
            }
            if sum_r > 0.0 {
                let inv = 1.0 / sum_r;
                for (_, r) in &mut residual {
                    *r = (*r as f64 * inv) as f32;
                }
                return (j, cpu_sample_from_dist(&residual, u_bonus[j]));
            }
            return (j, cpu_sample_from_dist(&p_dist, u_bonus[j]));
        } else {
            // Case A: Dirac draft at d.
            if u_accept[j] < p_d {
                continue;
            }
            let mut residual: Vec<(i32, f32)> = Vec::with_capacity(p_dist.len());
            let mut sum_r = 0.0f64;
            for &(id, pv) in &p_dist {
                if id != d && pv > 0.0 {
                    residual.push((id, pv));
                    sum_r += pv as f64;
                }
            }
            if sum_r > 0.0 {
                let inv = 1.0 / sum_r;
                for (_, r) in &mut residual {
                    *r = (*r as f64 * inv) as f32;
                }
                return (j, cpu_sample_from_dist(&residual, u_bonus[j]));
            }
            return (j, d);
        }
    }

    // All `num_spec` draft tokens accepted: sample bonus token from position `num_spec`.
    let row = &logits_seq[num_spec * vocab_size..(num_spec + 1) * vocab_size];
    let suppress = if (num_spec as i32) < min_toks_rem {
        eos_id
    } else {
        -1
    };
    let p_bonus = cpu_filtered_probs(row, temperature, top_p, top_k, suppress);
    let bonus = if is_greedy {
        p_bonus.first().map_or(0, |&(id, _)| id)
    } else {
        cpu_sample_from_dist(&p_bonus, u_bonus[num_spec])
    };
    (num_spec, bonus)
}

// ============================================================================
// Native CUDA Execution (`#[cfg(feature = "cuda")]`)
// ============================================================================

#[cfg(feature = "cuda")]
pub(in crate::model_executor::models::qwen4) mod cuda_impl {
    use super::*;
    use std::collections::{HashMap, HashSet};
    use std::os::raw::c_void;
    use std::sync::OnceLock;

    use crate::device::cuda::ffi::{
        CudaGraphExecT, CudaGraphT, CudaRuntimeApi, CudaStreamT, CUDA_MEMCPY_DEVICE_TO_HOST,
        CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_STREAM_CAPTURE_MODE_RELAXED,
    };
    use crate::device::cuda::vendor::qwen_shims::{attn_qsa, ops};
    use crate::device::cuda::{CudaBuffer, CudaEvent, PinnedHostBuffer, SafetensorsCheckpoint};
    use crate::hugging_face::weights::TensorReader;
    use crate::model_executor::models::qwen4::config::Qwen4TextConfig;
    use crate::model_executor::models::qwen4::cuda_backend::cuda_impl::{
        align_up_256_usize, d2d_copy_async, ensure_cuda_buf, ensure_pinned_buf, h2d_pinned_async,
        load_fp8_expert_stack, load_nvfp4_expert_stack, quantize_fp8_experts_to_nvfp4,
        resolve_bf16_buffer, upload_concat_bf16, BumpCursor, DeviceHcWeights, DeviceLinearWeight,
        DeviceMoeExpertWeights, DeviceMoeWeights, DeviceQsaWeights, MtpBackendCtx,
        Qwen4CudaShimFns,
    };
    use crate::model_executor::models::qwen4::cuda_backend::{
        compute_verify_graph_bucket, verify_graph_prealloc_ctx, verify_graph_shared_stream_enabled,
        VerifyGraphBucket,
    };
    use crate::model_executor::models::qwen4::dflash2::DFlash2ShimFns;
    use crate::model_executor::models::qwen4::kv_cache::{IndexKeyStorage, KvCacheStorage};
    use crate::worker::cache_engine::{GPUCacheInterface, QsaCudaLayerPtrs};

    /// Async H2D copy of a sub-range of a pinned host staging buffer.
    fn h2d_pinned_range(
        rt: &CudaRuntimeApi,
        dev_ptr: u64,
        src: &PinnedHostBuffer,
        src_off: usize,
        len: usize,
        stream: CudaStreamT,
        label: &str,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let host = src.as_slice();
        if src_off.checked_add(len).is_none_or(|end| end > host.len()) {
            return Err(format!(
                "{label}: pinned staging range {src_off}+{len} exceeds buffer {}",
                host.len()
            ));
        }
        let rc = unsafe {
            (rt.cuda_memcpy_async)(
                dev_ptr as *mut c_void,
                host.as_ptr().add(src_off) as *const c_void,
                len,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream,
            )
        };
        rt.check(rc, label)
    }

    /// Maximum tokens per chunk during KV-only prefill population so scratch VRAM stays bounded.
    /// Sized at `8192` to process a full `max_num_batched_tokens=8192` prefill chunk in a single
    /// batched launch while aliased 4-buffer `MtpKvPopulateScratch` keeps peak scratch VRAM ~450 MiB.
    const KV_POPULATE_CHUNK_TOKENS: usize = 8192;

    // ------------------------------------------------------------------------
    // Dynamic C-ABI Function Pointer Types (`#11` & `#15` Contract)
    // ------------------------------------------------------------------------

    pub type MtpPreFcNormsSplitBf16Fn = unsafe extern "C" fn(
        *const u16, // e_in
        *const u16, // h_in
        *const u16, // w_emb
        *const u16, // w_hid
        *mut u16,   // e_out
        *mut u16,   // h_out
        i32,        // rows
        i32,        // emb_dim
        i32,        // hc_dim
        f32,        // epsilon
        CudaStreamT,
    ) -> i32;

    pub type ExpandRowsI32Fn = unsafe extern "C" fn(
        *const i32, // src
        *mut i32,   // dst
        i32,        // batch
        i32,        // repeat
        i32,        // cols
        CudaStreamT,
    ) -> i32;

    pub type MtpDraftSampleTopKTopPFn = unsafe extern "C" fn(
        *const f32, // logits [batch, vocab]
        *const f32, // temperatures [batch]
        *const f32, // top_ps [batch]
        *const i32, // top_ks [batch]
        *const i32, // suppress_eos [batch]
        *const f32, // uniforms [batch]
        *mut i32,   // out_token_ids [batch]
        *mut i32,   // out_cand_ids [batch, max_cands]
        *mut f32,   // out_cand_probs [batch, max_cands]
        *mut i32,   // out_cand_lens [batch]
        i32,        // batch
        i32,        // vocab_size
        i32,        // max_cands
        CudaStreamT,
    ) -> i32;

    pub type MtpVerifyGreedyFn = unsafe extern "C" fn(
        *const i32, // target_argmax_ids [batch, num_spec + 1]
        *const i32, // draft_ids [num_spec, batch] (step-major)
        *mut i32,   // out_accepted_cnt [batch]
        *mut i32,   // out_bonus_token [batch]
        i32,        // batch
        i32,        // num_spec
        CudaStreamT,
    ) -> i32;

    pub type MtpVerifySampleTopKTopPFn = unsafe extern "C" fn(
        *const f32,  // logits [batch, num_spec + 1, vocab_size]
        *const i32,  // draft_ids [num_spec, batch] (step-major)
        *const i32,  // draft_cand_ids [num_spec, batch, max_cands] (nullable, step-major)
        *const f32,  // draft_cand_probs [num_spec, batch, max_cands] (nullable, step-major)
        *const i32,  // draft_cand_lens [num_spec, batch] (nullable, step-major)
        *const f32,  // temperatures [batch]
        *const f32,  // top_ps [batch]
        *const i32,  // top_ks [batch]
        *const i32,  // eos_ids [batch]
        *const i32,  // min_toks_rem [batch]
        *const f32,  // u_accept [batch, num_spec]
        *const f32,  // u_bonus [batch, num_spec + 1]
        *mut i32,    // out_accepted_cnt [batch]
        *mut i32,    // out_bonus_token [batch]
        *mut i32,    // out_overflow [1]
        i32,         // batch
        i32,         // num_spec
        i32,         // vocab_size
        i32,         // max_cands
        *mut c_void, // workspace (nullable)
        usize,       // workspace_bytes
        CudaStreamT,
    ) -> i32;

    pub type QsaMtpAppendSelfIndexFn = unsafe extern "C" fn(
        *const i32, // src_token_indices [batch, sparse_stride]
        *const i32, // src_num_selected [batch]
        *const i32, // new_positions [batch]
        *const i32, // context_lens [batch]
        *mut i32,   // dst_token_indices [batch, sparse_stride]
        *mut i32,   // dst_num_selected [batch]
        i32,        // batch
        i32,        // sparse_stride
        i32,        // dense_bypass_len
        CudaStreamT,
    ) -> i32;

    /// ModelOpt C4: in-place `ids[i] = d2t[ids[i]]` (skipping `< 0` entries) on GPU.
    pub type RemapIdsI32Fn = unsafe extern "C" fn(
        *mut i32,   // ids [count]
        *const i32, // d2t [draft_vocab_size]
        i32,        // count
        CudaStreamT,
    ) -> i32;

    /// ModelOpt A3: mixed `FP8-K / NVFP4-V` QSA KV prep+store with INT8 indexer keys.
    pub type QsaPrepKvStoreFp8kFp4vInt8IdxFn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const f32,
        *const f32,
        *const i32,
        *const i32,
        *const i32,
        *mut u16,
        *mut u16,
        *mut u8,
        *mut u8,
        *mut u16,
        *mut f32,
        *mut i32,
        *mut u16,
        *const i32,
        *mut i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        CudaStreamT,
    ) -> i32;

    /// ModelOpt A3: mixed `FP8-K / NVFP4-V` QSA split-KV decode attention.
    pub type QsaSplitKvDecodeFp8kFp4vFn = unsafe extern "C" fn(
        *const u16,
        *const u8,
        *const u8,
        *const u16,
        *mut u16,
        *const i32,
        *const i32,
        i32,
        i32,
        *const i32,
        *const i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        i32,
        *mut c_void,
        usize,
        CudaStreamT,
    ) -> i32;

    /// Dynamically resolved C-ABI function pointers for native Qwen4 MTP kernels.
    #[derive(Clone, Copy)]
    pub struct MtpKernelFns {
        pub pre_fc_norms_split_bf16: MtpPreFcNormsSplitBf16Fn,
        pub expand_rows_i32: ExpandRowsI32Fn,
        pub draft_sample_top_k_top_p: MtpDraftSampleTopKTopPFn,
        pub verify_greedy: MtpVerifyGreedyFn,
        pub verify_sample_top_k_top_p: MtpVerifySampleTopKTopPFn,
        pub qsa_mtp_append_self_index: QsaMtpAppendSelfIndexFn,
        pub remap_ids_i32: Option<RemapIdsI32Fn>,
        pub qsa_prep_kv_store_fp8k_fp4v: Option<QsaPrepKvStoreFp8kFp4vInt8IdxFn>,
        pub qsa_prep_kv_store_fp8k_fp4v_int8idx: Option<QsaPrepKvStoreFp8kFp4vInt8IdxFn>,
        pub qsa_split_kv_decode_fp8k_fp4v: Option<QsaSplitKvDecodeFp8kFp4vFn>,
    }

    impl MtpKernelFns {
        /// Resolve all native MTP CUDA symbols once via `qwen_shims::{ops, attn_qsa}::optional_fn`.
        pub fn load() -> Result<Self, String> {
            static CACHED: OnceLock<Result<MtpKernelFns, String>> = OnceLock::new();
            CACHED
                .get_or_init(|| unsafe {
                    Ok(Self {
                        pre_fc_norms_split_bf16: ops::optional_fn(
                            "qwen_mtp_pre_fc_norms_split_bf16",
                        )
                        .map_err(|e| {
                            format!(
                                "qwen_mtp_pre_fc_norms_split_bf16 missing from libdragha_engine_ops ({e}); rebuild CUDA shims"
                            )
                        })?,
                        expand_rows_i32: ops::optional_fn("qwen_expand_rows_i32").map_err(|e| {
                            format!(
                                "qwen_expand_rows_i32 missing from libdragha_engine_ops ({e}); rebuild CUDA shims"
                            )
                        })?,
                        draft_sample_top_k_top_p: ops::optional_fn(
                            "qwen_mtp_draft_sample_top_k_top_p",
                        )
                        .map_err(|e| {
                            format!(
                                "qwen_mtp_draft_sample_top_k_top_p missing from libdragha_engine_ops ({e}); rebuild CUDA shims"
                            )
                        })?,
                        verify_greedy: ops::optional_fn("qwen_mtp_verify_greedy").map_err(|e| {
                            format!(
                                "qwen_mtp_verify_greedy missing from libdragha_engine_ops ({e}); rebuild CUDA shims"
                            )
                        })?,
                        verify_sample_top_k_top_p: ops::optional_fn(
                            "qwen_mtp_verify_sample_top_k_top_p",
                        )
                        .map_err(|e| {
                            format!(
                                "qwen_mtp_verify_sample_top_k_top_p missing from libdragha_engine_ops ({e}); rebuild CUDA shims"
                            )
                        })?,
                        qsa_mtp_append_self_index: attn_qsa::optional_fn(
                            "qwen_qsa_mtp_append_self_index",
                        )
                        .map_err(|e| {
                            format!(
                                "qwen_qsa_mtp_append_self_index missing from libdragha_engine_attn_qsa ({e}); rebuild CUDA shims"
                            )
                        })?,
                        remap_ids_i32: ops::optional_fn("qwen_remap_ids_i32").ok(),
                        qsa_prep_kv_store_fp8k_fp4v: attn_qsa::optional_fn(
                            "qwen_qsa_prep_kv_store_fp8k_fp4v",
                        )
                        .ok(),
                        qsa_prep_kv_store_fp8k_fp4v_int8idx: attn_qsa::optional_fn(
                            "qwen_qsa_prep_kv_store_fp8k_fp4v_int8idx",
                        )
                        .ok(),
                        qsa_split_kv_decode_fp8k_fp4v: attn_qsa::optional_fn(
                            "qwen_qsa_split_kv_decode_fp8k_fp4v",
                        )
                        .ok(),
                    })
                })
                .clone()
        }
    }

    /// ModelOpt C4: Compact GPU-resident hot-vocab draft `lm_head` `[draft_V, H]` + `d2t` table.
    pub struct MtpHotVocabHead {
        pub map: DraftVocabMap,
        pub d2t_dev: CudaBuffer,
        pub lm_head: DeviceLinearWeight,
    }

    impl MtpHotVocabHead {
        /// Gather `[draft_V, hidden_size]` rows from `target_lm_head` directly on GPU (or BF16
        /// checkpoint fallback for block-128 packed heads) and upload `d2t` `[draft_V]` i32.
        pub fn build_from_target(
            map: DraftVocabMap,
            target_lm_head: &DeviceLinearWeight,
            hidden_size: usize,
            ckpt: &SafetensorsCheckpoint,
            shims: &Qwen4CudaShimFns,
            stream: CudaStreamT,
        ) -> Result<Self, String> {
            let rt = CudaRuntimeApi::load()?;
            let draft_v = map.draft_vocab_size;
            let target_v = map.target_vocab_size;

            let d2t_bytes: Vec<u8> = map.d2t.iter().flat_map(|v| v.to_le_bytes()).collect();
            let d2t_dev = CudaBuffer::from_host_bytes(&d2t_bytes)?;

            let idx_i64_bytes: Vec<u8> =
                map.d2t.iter().flat_map(|&v| (v as i64).to_le_bytes()).collect();
            let idx_i64_dev = CudaBuffer::from_host_bytes(&idx_i64_bytes)?;

            let gather_u16_rows = |src_ptr: u64,
                                   cols_u16: usize,
                                   dst_bytes: usize,
                                   label: &'static str|
             -> Result<CudaBuffer, String> {
                let dst = CudaBuffer::alloc_bytes(dst_bytes)?;
                let gather_fn = shims.gather_rows_bf16;
                ops::run_with_oom_retry(label, || unsafe {
                    gather_fn(
                        src_ptr as *const u16,
                        idx_i64_dev.ptr as *const i64,
                        dst.ptr as *mut u16,
                        draft_v as i32,
                        cols_u16 as i32,
                        target_v as i32,
                        stream,
                    )
                })?;
                Ok(dst)
            };

            let lm_head = match target_lm_head {
                DeviceLinearWeight::Bf16 { weight } => DeviceLinearWeight::Bf16 {
                    weight: gather_u16_rows(
                        weight.ptr,
                        hidden_size,
                        draft_v * hidden_size * 2,
                        "gather_rows_bf16(d2t_lm_head_bf16)",
                    )?,
                },
                DeviceLinearWeight::Fp8Row {
                    weight_fp8,
                    row_scales,
                } if hidden_size % 2 == 0 => {
                    let w_sub = gather_u16_rows(
                        weight_fp8.ptr,
                        hidden_size / 2,
                        draft_v * hidden_size,
                        "gather_rows_bf16(d2t_lm_head_fp8)",
                    )?;
                    let sc_sub = gather_u16_rows(
                        row_scales.ptr,
                        2,
                        draft_v * 4,
                        "gather_rows_bf16(d2t_lm_head_fp8_scales)",
                    )?;
                    DeviceLinearWeight::Fp8Row {
                        weight_fp8: w_sub,
                        row_scales: sc_sub,
                    }
                }
                DeviceLinearWeight::Nvfp4Dense {
                    weight_fp4,
                    block_scales,
                    row_gs,
                } if hidden_size % 32 == 0 => {
                    let w_sub = gather_u16_rows(
                        weight_fp4.ptr,
                        hidden_size / 4,
                        draft_v * (hidden_size / 2),
                        "gather_rows_bf16(d2t_lm_head_nvfp4)",
                    )?;
                    let bs_sub = gather_u16_rows(
                        block_scales.ptr,
                        hidden_size / 32,
                        draft_v * (hidden_size / 16),
                        "gather_rows_bf16(d2t_lm_head_nvfp4_bs)",
                    )?;
                    let gs_sub = gather_u16_rows(
                        row_gs.ptr,
                        2,
                        draft_v * 4,
                        "gather_rows_bf16(d2t_lm_head_nvfp4_gs)",
                    )?;
                    DeviceLinearWeight::Nvfp4Dense {
                        weight_fp4: w_sub,
                        block_scales: bs_sub,
                        row_gs: gs_sub,
                    }
                }
                _ => {
                    // Fallback (e.g. Fp8Block128 packed head): load BF16 lm_head rows on host
                    // and upload only the compact `[draft_V, H]` BF16 subset.
                    let (_, _, raw) = ckpt
                        .read_raw("lm_head.weight")
                        .or_else(|_| ckpt.read_raw("model.language_model.lm_head.weight"))?;
                    let row_bytes = hidden_size * 2;
                    let mut packed = vec![0u8; draft_v * row_bytes];
                    for (dst_r, &src_id) in map.d2t.iter().enumerate() {
                        let s0 = (src_id as usize) * row_bytes;
                        let d0 = dst_r * row_bytes;
                        if s0 + row_bytes > raw.len() {
                            return Err(format!(
                                "d2t lm_head row {src_id} out of bounds for raw lm_head ({} bytes)",
                                raw.len()
                            ));
                        }
                        packed[d0..d0 + row_bytes].copy_from_slice(&raw[s0..s0 + row_bytes]);
                    }
                    DeviceLinearWeight::Bf16 {
                        weight: CudaBuffer::from_host_bytes(&packed)?,
                    }
                }
            };
            let rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
            rt.check(rc, "sync after d2t compact draft_lm_head gather")?;
            drop(idx_i64_dev);

            Ok(Self {
                map,
                d2t_dev,
                lm_head,
            })
        }
    }

    fn mtp_names_for(prefix: &str, suffix: &str) -> Vec<String> {
        let rel = if prefix.is_empty() {
            suffix.to_string()
        } else {
            format!("{prefix}.{suffix}")
        };
        vec![
            format!("model.language_model.{rel}"),
            format!("model.{rel}"),
            rel,
        ]
    }

    fn load_hc_weights_mtp(
        ckpt: &SafetensorsCheckpoint,
        prefix: &str,
        has_inject: bool,
        hc_dim: usize,
        hc_lowrank: usize,
        dense_fp8: bool,
        hc_shared_nvfp4: bool,
        shims: &Qwen4CudaShimFns,
        stream: CudaStreamT,
    ) -> Result<DeviceHcWeights, String> {
        let hc_shared_nvfp4 = hc_shared_nvfp4 && (hc_dim & 15) == 0 && (hc_lowrank & 15) == 0;
        let down_bf16 =
            resolve_bf16_buffer(ckpt, &mtp_names_for(prefix, "input_mix_weight_down.weight"))?;
        let up_bf16 =
            resolve_bf16_buffer(ckpt, &mtp_names_for(prefix, "input_mix_weight_up.weight"))?;
        Ok(DeviceHcWeights {
            hc_norm: resolve_bf16_buffer(ckpt, &mtp_names_for(prefix, "hc_norm.weight"))?,
            down_and_inj: None,
            down: DeviceLinearWeight::from_bf16_dense(
                down_bf16,
                hc_dim,
                dense_fp8,
                hc_shared_nvfp4,
                shims,
                stream,
            )?,
            up: DeviceLinearWeight::from_bf16_dense(
                up_bf16,
                hc_lowrank,
                dense_fp8,
                hc_shared_nvfp4,
                shims,
                stream,
            )?,
            inject: if has_inject {
                Some(resolve_bf16_buffer(
                    ckpt,
                    &mtp_names_for(prefix, "block_inject_weight.weight"),
                )?)
            } else {
                None
            },
        })
    }

    /// Device-resident weights for the 1-layer native Qwen4 MTP head (`mtp.*`, 1,565 tensors).
    /// Shares target `embed_tokens` and `lm_head` pointers (zero duplicate VRAM).
    pub struct MtpWeights {
        pub pre_fc_norm_embedding: CudaBuffer,
        pub pre_fc_norm_hidden: CudaBuffer,
        pub fc_embedding: DeviceLinearWeight,
        pub fc_hidden: DeviceLinearWeight,
        pub attn_hc: DeviceHcWeights,
        pub qsa: DeviceQsaWeights,
        pub mlp_hc: DeviceHcWeights,
        pub moe: DeviceMoeWeights,
        pub mixer: DeviceHcWeights,
        pub resident_bytes: usize,
    }

    impl MtpWeights {
        /// Load all 1,565 `mtp.*` tensors directly from the unmodified target checkpoint.
        #[allow(clippy::too_many_arguments)]
        pub fn load(
            ckpt: &SafetensorsCheckpoint,
            reader: &mut TensorReader,
            cfg: &Qwen4TextConfig,
            dense_fp8: bool,
            dense_nvfp4: bool,
            hc_shared_nvfp4: bool,
            quantize_moe_nvfp4: bool,
            native_nvfp4_experts: bool,
            shims: &Qwen4CudaShimFns,
            stream: CudaStreamT,
        ) -> Result<Self, String> {
            let h = cfg.hidden_size;
            let hc_dim = cfg.hc_count * h;

            let pre_fc_norm_embedding =
                resolve_bf16_buffer(ckpt, &mtp_names_for("mtp", "pre_fc_norm_embedding.weight"))?;
            let pre_fc_norm_hidden =
                resolve_bf16_buffer(ckpt, &mtp_names_for("mtp", "pre_fc_norm_hidden.weight"))?;

            let fc_emb_bf16 =
                resolve_bf16_buffer(ckpt, &mtp_names_for("mtp", "fc_embedding.weight"))?;
            let fc_embedding = DeviceLinearWeight::from_bf16_dense(
                fc_emb_bf16,
                h,
                dense_fp8,
                dense_nvfp4,
                shims,
                stream,
            )?;

            let fc_hid_bf16 =
                resolve_bf16_buffer(ckpt, &mtp_names_for("mtp", "fc_hidden.weight"))?;
            let fc_hidden = DeviceLinearWeight::from_bf16_dense(
                fc_hid_bf16,
                h,
                dense_fp8,
                dense_nvfp4,
                shims,
                stream,
            )?;

            let mixer = load_hc_weights_mtp(
                ckpt,
                "mtp.hyper_connection_mixer",
                false,
                hc_dim,
                cfg.hc_lowrank,
                dense_fp8,
                hc_shared_nvfp4,
                shims,
                stream,
            )?;

            let layer_prefix = "mtp.layers.0";
            let attn_hc = load_hc_weights_mtp(
                ckpt,
                &format!("{layer_prefix}.attn_hyper_connection"),
                true,
                hc_dim,
                cfg.hc_lowrank,
                dense_fp8,
                hc_shared_nvfp4,
                shims,
                stream,
            )?;
            let mlp_hc = load_hc_weights_mtp(
                ckpt,
                &format!("{layer_prefix}.mlp_hyper_connection"),
                true,
                hc_dim,
                cfg.hc_lowrank,
                dense_fp8,
                hc_shared_nvfp4,
                shims,
                stream,
            )?;

            // QSA weights: fused `qkv_idx_proj [9856, 2048]` ordered `[q(8192), k(512), v(512), idx(640)]`
            // so head `N=9216` is indexer-free Step 1+ and tail offset `+8192` `N=1664` is KV-only!
            let ap = format!("{layer_prefix}.self_attn");
            let qkv_idx_bf16 = upload_concat_bf16(
                ckpt,
                &[
                    (&ap, "q_proj.weight"),
                    (&ap, "k_proj.weight"),
                    (&ap, "v_proj.weight"),
                    (&ap, "indexer.index_qk_proj.weight"),
                ],
            )?;
            let qkv_idx_proj = DeviceLinearWeight::from_bf16_dense(
                qkv_idx_bf16,
                h,
                dense_fp8,
                dense_nvfp4,
                shims,
                stream,
            )?;
            let o_proj_bf16 = resolve_bf16_buffer(ckpt, &mtp_names_for(&ap, "o_proj.weight"))?;
            let o_proj = DeviceLinearWeight::from_bf16_dense(
                o_proj_bf16,
                cfg.num_attention_heads * cfg.head_dim,
                dense_fp8,
                dense_nvfp4,
                shims,
                stream,
            )?;
            let qsa = DeviceQsaWeights {
                qkv_idx_proj,
                q_norm: resolve_bf16_buffer(ckpt, &mtp_names_for(&ap, "q_norm.weight"))?,
                k_norm: resolve_bf16_buffer(ckpt, &mtp_names_for(&ap, "k_norm.weight"))?,
                idx_q_norm: resolve_bf16_buffer(
                    ckpt,
                    &mtp_names_for(&ap, "indexer.q_layernorm.weight"),
                )?,
                idx_k_norm: resolve_bf16_buffer(
                    ckpt,
                    &mtp_names_for(&ap, "indexer.k_layernorm.weight"),
                )?,
                o_proj,
            };

            // MoE + shared expert weights (`mtp.layers.0.mlp`, PLE OFF).
            let mp = format!("{layer_prefix}.mlp");
            let shared_gate_up_bf16 = upload_concat_bf16(
                ckpt,
                &[
                    (&mp, "shared_expert.gate_proj.weight"),
                    (&mp, "shared_expert.up_proj.weight"),
                ],
            )?;
            let shared_gate_up = DeviceLinearWeight::from_bf16_dense(
                shared_gate_up_bf16,
                h,
                dense_fp8,
                hc_shared_nvfp4,
                shims,
                stream,
            )?;
            let shared_down_bf16 =
                resolve_bf16_buffer(ckpt, &mtp_names_for(&mp, "shared_expert.down_proj.weight"))?;
            let shared_down = DeviceLinearWeight::from_bf16_dense(
                shared_down_bf16,
                cfg.shared_expert_intermediate_size,
                dense_fp8,
                hc_shared_nvfp4,
                shims,
                stream,
            )?;
            let router = resolve_bf16_buffer(ckpt, &mtp_names_for(&mp, "gate.weight"))?;
            let shared_gate =
                resolve_bf16_buffer(ckpt, &mtp_names_for(&mp, "shared_expert_gate.weight"))?;

            let experts = if native_nvfp4_experts {
                load_nvfp4_expert_stack(reader, layer_prefix, cfg.num_experts)?
            } else {
                let (w13_fp8, w13_scale_inv, w2_fp8, w2_scale_inv) =
                    load_fp8_expert_stack(reader, layer_prefix, cfg.num_experts)?;
                if quantize_moe_nvfp4 {
                    quantize_fp8_experts_to_nvfp4(
                        w13_fp8,
                        w13_scale_inv,
                        w2_fp8,
                        w2_scale_inv,
                        cfg.num_experts,
                        cfg.hidden_size,
                        cfg.moe_intermediate_size,
                        shims,
                        stream,
                    )?
                } else {
                    DeviceMoeExpertWeights::Fp8 {
                        w13_fp8,
                        w13_scale_inv,
                        w2_fp8,
                        w2_scale_inv,
                    }
                }
            };
            let moe_expert_bytes = experts.byte_len();
            let moe = DeviceMoeWeights {
                router,
                experts,
                shared_gate_up,
                shared_down,
                shared_gate,
            };

            let resident_bytes = pre_fc_norm_embedding.byte_len
                + pre_fc_norm_hidden.byte_len
                + fc_embedding.byte_len()
                + fc_hidden.byte_len()
                + mixer.hc_norm.byte_len
                + mixer.down.byte_len()
                + mixer.up.byte_len()
                + attn_hc.hc_norm.byte_len
                + attn_hc.down.byte_len()
                + attn_hc.up.byte_len()
                + attn_hc.inject.as_ref().map_or(0, |b| b.byte_len)
                + mlp_hc.hc_norm.byte_len
                + mlp_hc.down.byte_len()
                + mlp_hc.up.byte_len()
                + mlp_hc.inject.as_ref().map_or(0, |b| b.byte_len)
                + qsa.qkv_idx_proj.byte_len()
                + qsa.o_proj.byte_len()
                + qsa.q_norm.byte_len
                + qsa.k_norm.byte_len
                + qsa.idx_q_norm.byte_len
                + qsa.idx_k_norm.byte_len
                + moe.router.byte_len
                + moe.shared_gate_up.byte_len()
                + moe.shared_down.byte_len()
                + moe.shared_gate.byte_len
                + moe_expert_bytes;

            Ok(Self {
                pre_fc_norm_embedding,
                pre_fc_norm_hidden,
                fc_embedding,
                fc_hidden,
                attn_hc,
                qsa,
                mlp_hc,
                moe,
                mixer,
                resident_bytes,
            })
        }
    }

    // ------------------------------------------------------------------------
    // KV-Only Population Scratch (Prefill chunks, 1-token fallback, Catch-up)
    // ------------------------------------------------------------------------

    /// Aliased 4-buffer ping-pong scratch (`e_a`/`e_b` `[T, 2048]` + `hc_a`/`hc_b` `[T, 8192]`)
    /// so `KV_POPULATE_CHUNK_TOKENS = 8192` runs a full 8K prefill chunk in one launch at ~450 MiB.
    struct MtpKvPopulateScratch {
        e_a: CudaBuffer,
        e_b: CudaBuffer,
        hc_a: CudaBuffer,
        hc_b: CudaBuffer,
        inj_buf: CudaBuffer,
        phase_arena: CudaBuffer,
        rope_cos: CudaBuffer,
        rope_sin: CudaBuffer,
        meta_host: PinnedHostBuffer,
        meta_dev: CudaBuffer,
        meta_h2d_done: CudaEvent,
        meta_h2d_pending: bool,
        work_done: CudaEvent,
        work_pending: bool,
        last_stream_raw: usize,
    }

    impl MtpKvPopulateScratch {
        fn new() -> Result<Self, String> {
            Ok(Self {
                e_a: CudaBuffer::alloc_bytes(0)?,
                e_b: CudaBuffer::alloc_bytes(0)?,
                hc_a: CudaBuffer::alloc_bytes(0)?,
                hc_b: CudaBuffer::alloc_bytes(0)?,
                inj_buf: CudaBuffer::alloc_bytes(0)?,
                phase_arena: CudaBuffer::alloc_bytes(0)?,
                rope_cos: CudaBuffer::alloc_bytes(0)?,
                rope_sin: CudaBuffer::alloc_bytes(0)?,
                meta_host: PinnedHostBuffer::new_zeroed(4096)?,
                meta_dev: CudaBuffer::alloc_bytes(4096)?,
                meta_h2d_done: CudaEvent::new()?,
                meta_h2d_pending: false,
                work_done: CudaEvent::new()?,
                work_pending: false,
                last_stream_raw: 0,
            })
        }
    }

    // ------------------------------------------------------------------------
    // MTP Draft CUDA Graph Workspace & Cache (Step 0 + Step 1..K-1 in 1 Graph)
    // ------------------------------------------------------------------------

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    struct MtpDraftGraphKey {
        bucket_batch: usize,
        bucket: VerifyGraphBucket,
        spec_steps: usize,
        stochastic_draft: bool,
        use_shared_stream: bool,
    }

    struct MtpDraftWorkspace {
        e_buf: CudaBuffer,
        h_in: CudaBuffer,
        e_norm: CudaBuffer,
        h_norm: CudaBuffer,
        e_proj: CudaBuffer,
        h_proj: CudaBuffer,
        hidden_hc: CudaBuffer,
        x_norm: CudaBuffer,
        sub_in: CudaBuffer,
        sub_out: CudaBuffer,
        shared_out: CudaBuffer,
        inj_buf: CudaBuffer,
        sample_hidden: CudaBuffer,
        phase_arena: CudaBuffer,
        rope_cos: CudaBuffer,
        rope_sin: CudaBuffer,
        shared_token_indices: CudaBuffer,
        shared_num_selected: CudaBuffer,
        meta_dev_staging: CudaBuffer,
        meta_host_staging: PinnedHostBuffer,
        /// Step-major `[spec_steps, bucket]` i32 draft token IDs (shared with Verify Graph!).
        draft_ids: CudaBuffer,
        draft_ids_host: PinnedHostBuffer,
        /// Step-major `[spec_steps, bucket, MTP_MAX_CANDS]` i32 sparse draft candidate IDs.
        draft_cand_ids: CudaBuffer,
        /// Step-major `[spec_steps, bucket, MTP_MAX_CANDS]` f32 sparse draft candidate probs.
        draft_cand_probs: CudaBuffer,
        /// Step-major `[spec_steps, bucket]` i32 sparse draft candidate counts.
        draft_cand_lens: CudaBuffer,
        lm_head_argmax_ws: CudaBuffer,
        lm_head_logits: CudaBuffer,
        alloc_batch: usize,
        /// Incremental block-table staging cache for metadata H2D uploads.
        block_table_cache: MtpBlockTableCache,
    }

    impl MtpDraftWorkspace {
        fn new() -> Result<Self, String> {
            Ok(Self {
                e_buf: CudaBuffer::alloc_bytes(0)?,
                h_in: CudaBuffer::alloc_bytes(0)?,
                e_norm: CudaBuffer::alloc_bytes(0)?,
                h_norm: CudaBuffer::alloc_bytes(0)?,
                e_proj: CudaBuffer::alloc_bytes(0)?,
                h_proj: CudaBuffer::alloc_bytes(0)?,
                hidden_hc: CudaBuffer::alloc_bytes(0)?,
                x_norm: CudaBuffer::alloc_bytes(0)?,
                sub_in: CudaBuffer::alloc_bytes(0)?,
                sub_out: CudaBuffer::alloc_bytes(0)?,
                shared_out: CudaBuffer::alloc_bytes(0)?,
                inj_buf: CudaBuffer::alloc_bytes(0)?,
                sample_hidden: CudaBuffer::alloc_bytes(0)?,
                phase_arena: CudaBuffer::alloc_bytes(0)?,
                rope_cos: CudaBuffer::alloc_bytes(0)?,
                rope_sin: CudaBuffer::alloc_bytes(0)?,
                shared_token_indices: CudaBuffer::alloc_bytes(0)?,
                shared_num_selected: CudaBuffer::alloc_bytes(0)?,
                meta_dev_staging: CudaBuffer::alloc_bytes(0)?,
                meta_host_staging: PinnedHostBuffer::new_zeroed(4096)?,
                draft_ids: CudaBuffer::alloc_bytes(0)?,
                draft_ids_host: PinnedHostBuffer::new_zeroed(1024)?,
                draft_cand_ids: CudaBuffer::alloc_bytes(0)?,
                draft_cand_probs: CudaBuffer::alloc_bytes(0)?,
                draft_cand_lens: CudaBuffer::alloc_bytes(0)?,
                lm_head_argmax_ws: CudaBuffer::alloc_bytes(65536)?,
                lm_head_logits: CudaBuffer::alloc_bytes(0)?,
                alloc_batch: 0,
                block_table_cache: MtpBlockTableCache::new(),
            })
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct MtpDraftPtrSnapshot {
        slot_last_hidden: u64,
        qsa_k: u64,
        qsa_v: u64,
        qsa_idx_k: u64,
        qsa_tail: u64,
        qsa_tail_len: u64,
        kv_total_blocks: usize,
        ws_core: u64,
        ws_phase_arena: u64,
        ws_meta: u64,
        ws_draft: u64,
        ws_lm_head: u64,
        fp8_dequant_scratch: u64,
    }

    struct MtpDraftGraphCache {
        execs: HashMap<MtpDraftGraphKey, u64>,
        warmed: HashSet<MtpDraftGraphKey>,
        ptr_snapshot: Option<MtpDraftPtrSnapshot>,
        disabled: bool,
        ws: MtpDraftWorkspace,
        captures: u64,
        replays: u64,
    }

    impl MtpDraftGraphCache {
        fn new() -> Result<Self, String> {
            Ok(Self {
                execs: HashMap::new(),
                warmed: HashSet::new(),
                ptr_snapshot: None,
                disabled: false,
                ws: MtpDraftWorkspace::new()?,
                captures: 0,
                replays: 0,
            })
        }

        fn destroy_execs(&mut self, stream: Option<CudaStreamT>) {
            if self.execs.is_empty() {
                self.warmed.clear();
                self.ptr_snapshot = None;
                return;
            }
            if let Ok(rt) = CudaRuntimeApi::load() {
                if let Some(s) = stream {
                    let _ = unsafe { (rt.cuda_stream_synchronize)(s) };
                }
                for (_, exec) in self.execs.drain() {
                    if exec != 0 {
                        let _ = unsafe { (rt.cuda_graph_exec_destroy)(exec as CudaGraphExecT) };
                    }
                }
            } else {
                self.execs.clear();
            }
            self.warmed.clear();
            self.ptr_snapshot = None;
        }
    }

    impl Drop for MtpDraftGraphCache {
        fn drop(&mut self) {
            self.destroy_execs(None);
        }
    }

    struct MtpDraftLaunchArgs {
        bucket_batch: usize,
        spec_steps: usize,
        bucket: VerifyGraphBucket,
        sparse_stride: usize,
        stochastic_draft: bool,
        use_shared_stream: bool,
        qsa_ptrs: QsaCudaLayerPtrs,
        kv_total_blocks: usize,
        tail_state_ptr: u64,
        tail_len_ptr: u64,
        qsa_decode_ws_bytes: usize,
        moe_ws_bytes: usize,
        phase_cap: usize,
        // Workspace pointers
        e_buf_ptr: u64,
        h_in_ptr: u64,
        e_norm_ptr: u64,
        h_norm_ptr: u64,
        e_proj_ptr: u64,
        h_proj_ptr: u64,
        hidden_hc_ptr: u64,
        x_norm_ptr: u64,
        sub_in_ptr: u64,
        sub_out_ptr: u64,
        shared_out_ptr: u64,
        inj_buf_ptr: u64,
        sample_hidden_ptr: u64,
        phase_ptr: u64,
        rope_cos_ptr: u64,
        rope_sin_ptr: u64,
        shared_token_indices_ptr: u64,
        shared_num_selected_ptr: u64,
        // Metadata pointers (inside meta_dev_staging)
        anchor_ids_ptr: u64,
        state_ids_i64_ptr: u64,
        state_ids_i32_ptr: u64,
        cu_seqlens_ptr: u64,
        req_indices_ptr: u64,
        step_positions_ptr: u64,
        step_slots_ptr: u64,
        step_ctx_lens_ptr: u64,
        step_new_positions_ptr: u64,
        block_tables_ptr: u64,
        temps_ptr: u64,
        top_ps_ptr: u64,
        top_ks_ptr: u64,
        step_suppress_eos_ptr: u64,
        step_uniforms_ptr: u64,
        // Output pointers (shared with Verify Graph!)
        draft_ids_ptr: u64,
        draft_cand_ids_ptr: u64,
        draft_cand_probs_ptr: u64,
        draft_cand_lens_ptr: u64,
        lm_head_argmax_ws_ptr: u64,
        lm_head_argmax_ws_bytes: usize,
        lm_head_logits_ptr: u64,
    }

    /// Output of [`MtpCudaDrafter::draft_k_steps`]: host draft IDs plus device pointers to
    /// step-major `draft_ids [K, stride]` and optional sparse `q` candidate buffers for Verify.
    #[derive(Clone, Debug)]
    pub struct MtpDraftOutput {
        /// Host per-request draft tokens `[batch][spec_steps]`.
        pub drafts: Vec<Vec<i32>>,
        /// Device pointer to step-major `draft_ids [spec_steps, batch_stride]` i32.
        pub draft_ids_ptr: u64,
        /// Device pointer to step-major `draft_cand_ids [spec_steps, batch_stride, MTP_MAX_CANDS]` i32 (0 when greedy).
        pub draft_cand_ids_ptr: u64,
        /// Device pointer to step-major `draft_cand_probs [spec_steps, batch_stride, MTP_MAX_CANDS]` f32 (0 when greedy).
        pub draft_cand_probs_ptr: u64,
        /// Device pointer to step-major `draft_cand_lens [spec_steps, batch_stride]` i32 (0 when greedy).
        pub draft_cand_lens_ptr: u64,
        /// Batch stride used for all step-major device buffers (`bucket_batch`).
        pub batch_stride: usize,
        /// Whether stochastic draft (`Case B`) populated `draft_cand_*`.
        pub used_stochastic_draft: bool,
    }

    /// Per-sequence sampling inputs passed into [`MtpCudaDrafter::draft_k_steps`].
    pub struct MtpDraftSampleInputs<'a> {
        pub stochastic: bool,
        pub temperatures: &'a [f32],
        pub top_ps: &'a [f32],
        pub top_ks: &'a [i32],
        /// Step-major `[spec_steps][batch]` EOS suppression IDs (`>= 0` => suppress, `< 0` => none).
        pub step_suppress_eos: &'a [Vec<i32>],
        /// Step-major `[spec_steps][batch]` independent RNG uniforms in `[0, 1)`.
        pub step_uniforms: &'a [Vec<f32>],
    }

    /// One contiguous pair-span descriptor for KV-only population (`populate_kv_only`).
    pub struct MtpKvPairSpan {
        pub state_id: i32,
        /// Source device pointer (`u64`) for each pair's 8192-element BF16 `multi_hidden` row.
        /// Either points into `slot_last_hidden[sid]` (boundary pair) or into target `hidden_hc`.
        pub hidden_ptrs: Vec<u64>,
        pub next_token_ids: Vec<i32>,
        pub positions: Vec<i32>,
        pub slots: Vec<i32>,
        /// Target `hidden_hc` pointer of the final token in this chunk/step to save into
        /// `slot_last_hidden[state_id]` after KV population (`0` => do not overwrite).
        pub save_last_hidden_ptr: u64,
    }

    /// Native Qwen4 MTP CUDA Drafter (`mtp.layers.0.*`).
    pub struct MtpCudaDrafter {
        pub config: MtpConfig,
        pub weights: MtpWeights,
        pub kernels: MtpKernelFns,
        /// Dynamically bound `libdragha_engine_dflash2.so` GDN verify/commit & add shims.
        pub verify_gdn_shims: DFlash2ShimFns,
        /// Per-slot target pre-final-mixer 4-stream `H_{N-1}` `[num_state_slots, 8192]` BF16.
        pub slot_last_hidden: CudaBuffer,
        /// Per-slot validity flags (`true` once populated by prefill or restored from prefix cache).
        pub slot_valid: Vec<bool>,
        pub num_state_slots: usize,
        pub max_num_seqs: usize,
        snapshot_host_buf: std::cell::RefCell<PinnedHostBuffer>,
        draft_graphs: std::cell::RefCell<MtpDraftGraphCache>,
        kv_scratch: std::cell::RefCell<MtpKvPopulateScratch>,
        pub stats: MtpStats,
        /// ModelOpt C3: EMA acceptance-adaptive `K_eff` controller.
        pub adaptive_k: MtpAdaptiveKController,
        /// ModelOpt C4: Optional frequency-calibrated compact draft `lm_head` + `d2t` remap table.
        pub hot_vocab: Option<MtpHotVocabHead>,
        /// Optional private full-vocab NVFP4 copy of `lm_head` for drafting only
        /// (`DRAGHAENGINE_MTP_DRAFT_LM_HEAD_NVFP4=1`). Target verification still uses
        /// the exact BF16/FP8 `ctx.lm_head`, so the output distribution is unchanged.
        pub draft_nvfp4_lm_head: Option<DeviceLinearWeight>,
        /// GPU-resident prefix-cache snapshots of `slot_last_hidden` (`[cap, 8192]` BF16,
        /// 16 KiB/slot -> 4 MiB for 256 slots) so MTP prefix-cache capture/restore runs
        /// as async D2D on `compute_stream` with zero host sync.
        gpu_snapshot_hidden: Option<CudaBuffer>,
        gpu_snapshot_valid: Vec<bool>,
    }

    impl MtpCudaDrafter {
        /// Load the native MTP drafter from the unmodified target checkpoint.
        #[allow(clippy::too_many_arguments)]
        pub fn load(
            dir: &Path,
            ckpt: &SafetensorsCheckpoint,
            reader: &mut TensorReader,
            cfg: &Qwen4TextConfig,
            spec_steps: usize,
            dense_fp8: bool,
            dense_nvfp4: bool,
            hc_shared_nvfp4: bool,
            quantize_moe_nvfp4: bool,
            native_nvfp4_experts: bool,
            shims: &Qwen4CudaShimFns,
            stream: CudaStreamT,
            device_id: i32,
            num_state_slots: usize,
            max_num_seqs: usize,
        ) -> Result<Self, String> {
            let kernels = MtpKernelFns::load()?;
            let verify_gdn_shims = DFlash2ShimFns::load().map_err(|e| {
                format!(
                    "libdragha_engine_dflash2 required for GDN verify/commit shims in native MTP ({e}); rebuild CUDA shims"
                )
            })?;
            let init_st = unsafe { (verify_gdn_shims.init)(device_id) };
            verify_gdn_shims.check("qwen_dflash2_init(native_mtp)", init_st)?;

            let rope_theta = read_mtp_rope_theta(dir, cfg.rope_theta as f32);
            let config = MtpConfig::from_env(spec_steps, rope_theta, cfg.num_hidden_layers);
            let adaptive_k = MtpAdaptiveKController::new(config.spec_steps, config.adaptive_k);
            let weights = MtpWeights::load(
                ckpt,
                reader,
                cfg,
                dense_fp8,
                dense_nvfp4,
                hc_shared_nvfp4,
                quantize_moe_nvfp4,
                native_nvfp4_experts,
                shims,
                stream,
            )?;

            let slots = num_state_slots.max(65);
            let hc_row_bytes = cfg.hc_count * cfg.hidden_size * 2;
            let slot_last_hidden = CudaBuffer::alloc_bytes(slots * hc_row_bytes)?;
            let snapshot_host_buf = PinnedHostBuffer::new_zeroed(hc_row_bytes)?;

            Ok(Self {
                config,
                weights,
                kernels,
                verify_gdn_shims,
                slot_last_hidden,
                slot_valid: vec![false; slots],
                num_state_slots: slots,
                max_num_seqs: max_num_seqs.max(1),
                snapshot_host_buf: std::cell::RefCell::new(snapshot_host_buf),
                draft_graphs: std::cell::RefCell::new(MtpDraftGraphCache::new()?),
                kv_scratch: std::cell::RefCell::new(MtpKvPopulateScratch::new()?),
                stats: MtpStats::default(),
                adaptive_k,
                hot_vocab: None,
                draft_nvfp4_lm_head: None,
                gpu_snapshot_hidden: None,
                gpu_snapshot_valid: Vec::new(),
            })
        }

        /// Attach a ModelOpt C4 frequency-calibrated compact draft `lm_head` (`d2t.bin` / `d2t.json`).
        pub fn attach_hot_vocab(
            &mut self,
            path: &Path,
            target_lm_head: &DeviceLinearWeight,
            cfg: &Qwen4TextConfig,
            ckpt: &SafetensorsCheckpoint,
            shims: &Qwen4CudaShimFns,
            stream: CudaStreamT,
        ) -> Result<(), String> {
            let map = match load_draft_vocab_for_attach(path, cfg.vocab_size) {
                DraftVocabLoadOutcome::Ready(map) => map,
                DraftVocabLoadOutcome::Fallback(reason) => {
                    eprintln!(
                        "[qwen4-mtp] WARN draft vocab unavailable at {} ({reason}); falling back to full-vocab draft lm_head/verify",
                        path.display()
                    );
                    return Ok(());
                }
            };
            if self.kernels.remap_ids_i32.is_none() {
                eprintln!(
                    "[qwen4-mtp] WARN qwen_remap_ids_i32 missing from libdragha_engine_ops; draft vocab {} disabled, falling back to full-vocab draft lm_head/verify",
                    path.display()
                );
                return Ok(());
            }
            let draft_v = map.draft_vocab_size;
            let head = match MtpHotVocabHead::build_from_target(
                map,
                target_lm_head,
                cfg.hidden_size,
                ckpt,
                shims,
                stream,
            ) {
                Ok(head) => head,
                Err(err) if !draft_vocab_attach_error_is_fatal(&err) => {
                    eprintln!(
                        "[qwen4-mtp] WARN draft vocab {} could not be attached ({err}); falling back to full-vocab draft lm_head/verify",
                        path.display()
                    );
                    return Ok(());
                }
                Err(err) => return Err(err),
            };
            let head_mib = head.lm_head.byte_len() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[qwen4-mtp] C4 hot-vocab draft lm_head active: path={} draft_V={}/{} ({head_mib:.1} MiB)",
                path.display(),
                draft_v,
                cfg.vocab_size,
            );
            self.hot_vocab = Some(head);
            self.draft_graphs.borrow_mut().destroy_execs(Some(stream));
            Ok(())
        }

        /// Attach a private full-vocab NVFP4 draft-only copy of a BF16 target `lm_head`.
        ///
        /// Keeps the target `lm_head` untouched so verification remains exact and lossless.
        /// Opt-in via `DRAGHAENGINE_MTP_DRAFT_LM_HEAD_NVFP4=1`.
        pub fn attach_nvfp4_draft_lm_head(
            &mut self,
            target_lm_head: &DeviceLinearWeight,
            cfg: &Qwen4TextConfig,
            shims: &Qwen4CudaShimFns,
            stream: CudaStreamT,
        ) -> Result<(), String> {
            let v = cfg.vocab_size;
            let h = cfg.hidden_size;
            if v == 0 || h == 0 || (h & 15) != 0 {
                eprintln!(
                    "[qwen4-mtp] WARN NVFP4 draft lm_head skipped: invalid dims vocab={v} hidden={h} (hidden must be multiple of 16)"
                );
                return Ok(());
            }
            let bf16_buf = match target_lm_head {
                DeviceLinearWeight::Bf16 { weight } => weight,
                DeviceLinearWeight::Nvfp4Dense { .. } => {
                    // Target lm_head is already NVFP4; reuse it with zero extra VRAM.
                    return Ok(());
                }
                _ => {
                    eprintln!(
                        "[qwen4-mtp] WARN NVFP4 draft lm_head requires a BF16 target lm_head; falling back to shared head"
                    );
                    return Ok(());
                }
            };
            let expected_bytes = v
                .checked_mul(h)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| "NVFP4 draft lm_head byte size overflow".to_string())?;
            if bf16_buf.byte_len != expected_bytes {
                return Err(format!(
                    "NVFP4 draft lm_head expected BF16 byte_len={expected_bytes}, got {}",
                    bf16_buf.byte_len
                ));
            }
            let weight_fp4 = CudaBuffer::alloc_bytes_uncached(v * (h / 2))?;
            let block_scales = CudaBuffer::alloc_bytes_uncached(v * (h / 16))?;
            let row_gs = CudaBuffer::alloc_bytes_uncached(v * std::mem::size_of::<f32>())?;
            let qfn = shims.quantize_bf16_to_nvfp4_dense;
            crate::device::cuda::vendor::qwen_shims::gemm_moe::run_with_oom_retry("qwen_quantize_bf16_to_nvfp4_dense(mtp_draft_lm_head)", || unsafe {
                qfn(
                    bf16_buf.ptr as *const u16,
                    weight_fp4.ptr as *mut u8,
                    block_scales.ptr as *mut u8,
                    row_gs.ptr as *mut f32,
                    v as i32,
                    h as i32,
                    stream,
                )
            })?;
            let rt = CudaRuntimeApi::load()?;
            let rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
            rt.check(rc, "cudaStreamSynchronize(attach_nvfp4_draft_lm_head)")?;
            let head = DeviceLinearWeight::Nvfp4Dense {
                weight_fp4,
                block_scales,
                row_gs,
            };
            let mib = head.byte_len() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[qwen4-mtp] private NVFP4 draft lm_head active: vocab={v} hidden={h} ({mib:.1} MiB, target lm_head stays BF16)"
            );
            self.draft_nvfp4_lm_head = Some(head);
            self.draft_graphs.borrow_mut().destroy_execs(Some(stream));
            Ok(())
        }

        /// Attach an already-quantized NVFP4 draft lm_head (e.g. quantized from BF16
        /// before target lm_head was converted to FP8-row).
        pub fn set_nvfp4_draft_lm_head(
            &mut self,
            head: DeviceLinearWeight,
            stream: CudaStreamT,
        ) {
            let mib = head.byte_len() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[qwen4-mtp] private NVFP4 draft lm_head active: pre-quantized ({mib:.1} MiB, paired with non-BF16 target lm_head)"
            );
            self.draft_nvfp4_lm_head = Some(head);
            self.draft_graphs.borrow_mut().destroy_execs(Some(stream));
        }

        /// Ensure `slot_last_hidden` covers `needed_slots` (if `CacheEngine` has more slots).
        pub fn ensure_state_slots(
            &mut self,
            needed_slots: usize,
            hc_dim: usize,
            stream: CudaStreamT,
        ) -> Result<(), String> {
            if needed_slots <= self.num_state_slots {
                return Ok(());
            }
            let rt = CudaRuntimeApi::load()?;
            let row_bytes = hc_dim * 2;
            let new_buf = CudaBuffer::alloc_bytes(needed_slots * row_bytes)?;
            if self.num_state_slots > 0 {
                d2d_copy_async(
                    rt,
                    new_buf.ptr,
                    self.slot_last_hidden.ptr,
                    self.num_state_slots * row_bytes,
                    stream,
                    "grow mtp slot_last_hidden",
                )?;
                let rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
                rt.check(rc, "sync after grow mtp slot_last_hidden")?;
            }
            self.slot_last_hidden = new_buf;
            self.slot_valid.resize(needed_slots, false);
            self.num_state_slots = needed_slots;
            self.draft_graphs.borrow_mut().destroy_execs(Some(stream));
            Ok(())
        }

        #[inline]
        pub fn slot_hidden_ptr(&self, sid: usize, hc_dim: usize) -> u64 {
            self.slot_last_hidden.ptr + (sid * hc_dim * 2) as u64
        }

        pub fn reset_slot(&mut self, sid: usize) {
            if sid < self.slot_valid.len() {
                self.slot_valid[sid] = false;
            }
        }

        /// Async GPU-to-GPU snapshot of `slot_last_hidden[sid]` into GPU prefix-cache
        /// snapshot slot `snap_slot` on `stream` (no host sync).
        pub fn snapshot_slot_to_gpu(
            &mut self,
            sid: usize,
            snap_slot: usize,
            hc_dim: usize,
            stream: CudaStreamT,
        ) -> Result<bool, String> {
            if sid >= self.num_state_slots || !self.slot_valid[sid] {
                return Ok(false);
            }
            let row_bytes = hc_dim * 2;
            let needed = snap_slot + 1;
            let rt = CudaRuntimeApi::load()?;
            if self.gpu_snapshot_valid.len() < needed {
                let new_cap = needed.max(256).next_power_of_two();
                let new_buf = CudaBuffer::alloc_bytes(new_cap * row_bytes)?;
                if let Some(prev) = &self.gpu_snapshot_hidden {
                    let old_bytes = self.gpu_snapshot_valid.len() * row_bytes;
                    if old_bytes > 0 {
                        d2d_copy_async(
                            rt,
                            new_buf.ptr,
                            prev.ptr,
                            old_bytes,
                            stream,
                            "grow mtp gpu_snapshot_hidden",
                        )?;
                        let rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
                        rt.check(rc, "sync after grow mtp gpu_snapshot_hidden")?;
                    }
                }
                self.gpu_snapshot_hidden = Some(new_buf);
                self.gpu_snapshot_valid.resize(new_cap, false);
            }
            let dst_base = self
                .gpu_snapshot_hidden
                .as_ref()
                .ok_or("mtp gpu_snapshot_hidden not allocated")?
                .ptr;
            let dst_ptr = dst_base + (snap_slot * row_bytes) as u64;
            let src_ptr = self.slot_hidden_ptr(sid, hc_dim);
            d2d_copy_async(
                rt,
                dst_ptr,
                src_ptr,
                row_bytes,
                stream,
                "mtp snapshot_slot_to_gpu D2D",
            )?;
            self.gpu_snapshot_valid[snap_slot] = true;
            Ok(true)
        }

        /// Async GPU-to-GPU restore of `slot_last_hidden[sid]` from GPU prefix-cache
        /// snapshot slot `snap_slot` on `stream` (no host sync).
        pub fn restore_slot_from_gpu(
            &mut self,
            sid: usize,
            snap_slot: usize,
            hc_dim: usize,
            stream: CudaStreamT,
        ) -> Result<bool, String> {
            if snap_slot >= self.gpu_snapshot_valid.len() || !self.gpu_snapshot_valid[snap_slot] {
                return Ok(false);
            }
            if sid >= self.num_state_slots {
                self.ensure_state_slots(sid + 1, hc_dim, stream)?;
            }
            let row_bytes = hc_dim * 2;
            let rt = CudaRuntimeApi::load()?;
            let src_base = self
                .gpu_snapshot_hidden
                .as_ref()
                .ok_or("mtp gpu_snapshot_hidden not allocated")?
                .ptr;
            let src_ptr = src_base + (snap_slot * row_bytes) as u64;
            let dst_ptr = self.slot_hidden_ptr(sid, hc_dim);
            d2d_copy_async(
                rt,
                dst_ptr,
                src_ptr,
                row_bytes,
                stream,
                "mtp restore_slot_from_gpu D2D",
            )?;
            self.slot_valid[sid] = true;
            Ok(true)
        }

        /// Snapshot `slot_last_hidden[sid]` (`[8192]` BF16 = 16 KiB) to host bytes for prefix caching.
        pub fn snapshot_slot(
            &self,
            sid: usize,
            hc_dim: usize,
            stream: CudaStreamT,
        ) -> Result<Option<Vec<u8>>, String> {
            if sid >= self.num_state_slots || !self.slot_valid[sid] {
                return Ok(None);
            }
            let row_bytes = hc_dim * 2;
            let rt = CudaRuntimeApi::load()?;
            let mut host = self.snapshot_host_buf.borrow_mut();
            ensure_pinned_buf(&mut host, row_bytes)?;
            let src_ptr = self.slot_hidden_ptr(sid, hc_dim);
            let rc = unsafe {
                (rt.cuda_memcpy_async)(
                    host.as_mut_slice().as_mut_ptr() as *mut c_void,
                    src_ptr as *const c_void,
                    row_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                )
            };
            rt.check(rc, "cudaMemcpyAsync(mtp snapshot_slot D2H)")?;
            let sync_rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
            rt.check(sync_rc, "cudaStreamSynchronize(mtp snapshot_slot)")?;
            Ok(Some(host.as_slice()[..row_bytes].to_vec()))
        }

        /// Restore a previously snapshotted `[8192]` BF16 `slot_last_hidden[sid]` from host bytes.
        pub fn restore_slot(
            &mut self,
            sid: usize,
            hc_dim: usize,
            hidden_bytes: &[u8],
            stream: CudaStreamT,
        ) -> Result<(), String> {
            let row_bytes = hc_dim * 2;
            if hidden_bytes.len() != row_bytes {
                return Err(format!(
                    "native_mtp_restore_slot: expected {row_bytes} bytes, got {}",
                    hidden_bytes.len()
                ));
            }
            if sid >= self.num_state_slots {
                self.ensure_state_slots(sid + 1, hc_dim, stream)?;
            }
            let rt = CudaRuntimeApi::load()?;
            let mut host = self.snapshot_host_buf.borrow_mut();
            ensure_pinned_buf(&mut host, row_bytes)?;
            host.as_mut_slice()[..row_bytes].copy_from_slice(hidden_bytes);
            let dst_ptr = self.slot_hidden_ptr(sid, hc_dim);
            h2d_pinned_async(
                rt,
                dst_ptr,
                &host,
                row_bytes,
                stream,
                "cudaMemcpyAsync(mtp restore_slot H2D)",
            )?;
            // Synchronize before returning so subsequent restore_slot calls cannot race on `snapshot_host_buf`.
            let sync_rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
            rt.check(sync_rc, "cudaStreamSynchronize(mtp restore_slot)")?;
            self.slot_valid[sid] = true;
            Ok(())
        }

        /// Helper: dispatch `qwen_qsa_prep_kv_store{,_fp8,_fp4}{,_int8idx}` with exact storage mode.
        #[allow(clippy::too_many_arguments)]
        fn launch_qsa_prep_kv_store(
            &self,
            ctx: &MtpBackendCtx<'_>,
            qsa_ptrs: &QsaCudaLayerPtrs,
            q_proj_ptr: u64,
            k_proj_ptr: u64,
            v_proj_ptr: u64,
            idx_proj_ptr: u64,
            rope_cos_ptr: u64,
            rope_sin_ptr: u64,
            slot_map_ptr: u64,
            cu_seqlens_ptr: u64,
            state_ids_ptr: u64,
            q_out_ptr: u64,
            gate_out_ptr: u64,
            q_idx_out_ptr: u64,
            tail_state_ptr: u64,
            tail_len_ptr: u64,
            output_counts_ptr: u64,
            sequences: i32,
            tokens: i32,
            total_idx_k_groups: i32,
            stream: CudaStreamT,
        ) -> Result<(), String> {
            let cfg = ctx.config;
            let qsa_w = &self.weights.qsa;
            let rotary_dim = cfg.rotary_dim();
            let compress_ratio = cfg.indexer_compress_ratio;
            let eps = cfg.rms_norm_eps as f32;
            let q_norm_ptr = if q_proj_ptr != 0 {
                qsa_w.q_norm.ptr as *const u16
            } else {
                std::ptr::null()
            };
            let idx_q_norm_ptr = if idx_proj_ptr != 0 && q_idx_out_ptr != 0 {
                qsa_w.idx_q_norm.ptr as *const u16
            } else {
                std::ptr::null()
            };
            let idx_k_norm_ptr = if idx_proj_ptr != 0 {
                qsa_w.idx_k_norm.ptr as *const u16
            } else {
                std::ptr::null()
            };
            let idx_k_cache_ptr = if idx_proj_ptr != 0 {
                qsa_ptrs.idx_k_ptr as *mut u16
            } else {
                std::ptr::null_mut()
            };

            let is_fp8k_fp4v_kv = qsa_ptrs.kv_storage == KvCacheStorage::Fp8K_Fp4V;
            let is_fp8_kv = qsa_ptrs.kv_storage == KvCacheStorage::Fp8;
            let is_fp4_kv = qsa_ptrs.kv_storage == KvCacheStorage::Fp4;
            let is_int8_idx = qsa_ptrs.idx_storage == IndexKeyStorage::Int8;

            if is_fp8k_fp4v_kv {
                let (prep_mixed, op_name) = if is_int8_idx {
                    (
                        self.kernels.qsa_prep_kv_store_fp8k_fp4v_int8idx.ok_or_else(|| {
                            "qwen_qsa_prep_kv_store_fp8k_fp4v_int8idx missing from libdragha_engine_attn_qsa; rebuild CUDA shims"
                                .to_string()
                        })?,
                        "qwen_qsa_prep_kv_store_fp8k_fp4v_int8idx(mtp)",
                    )
                } else {
                    (
                        self.kernels.qsa_prep_kv_store_fp8k_fp4v.ok_or_else(|| {
                            "qwen_qsa_prep_kv_store_fp8k_fp4v missing from libdragha_engine_attn_qsa; rebuild CUDA shims"
                                .to_string()
                        })?,
                        "qwen_qsa_prep_kv_store_fp8k_fp4v(mtp)",
                    )
                };
                attn_qsa::run_with_oom_retry(
                    op_name,
                    || unsafe {
                        prep_mixed(
                            q_proj_ptr as *const u16,
                            k_proj_ptr as *const u16,
                            v_proj_ptr as *const u16,
                            idx_proj_ptr as *const u16,
                            q_norm_ptr,
                            qsa_w.k_norm.ptr as *const u16,
                            idx_q_norm_ptr,
                            idx_k_norm_ptr,
                            rope_cos_ptr as *const f32,
                            rope_sin_ptr as *const f32,
                            slot_map_ptr as *const i32,
                            cu_seqlens_ptr as *const i32,
                            state_ids_ptr as *const i32,
                            q_out_ptr as *mut u16,
                            gate_out_ptr as *mut u16,
                            qsa_ptrs.k_ptr as *mut u8,
                            qsa_ptrs.v_ptr as *mut u8,
                            q_idx_out_ptr as *mut u16,
                            tail_state_ptr as *mut f32,
                            tail_len_ptr as *mut i32,
                            idx_k_cache_ptr,
                            std::ptr::null(),
                            output_counts_ptr as *mut i32,
                            sequences,
                            tokens,
                            cfg.num_attention_heads as i32,
                            cfg.num_key_value_heads as i32,
                            cfg.head_dim as i32,
                            cfg.indexer_n_heads as i32,
                            cfg.indexer_head_dim as i32,
                            rotary_dim as i32,
                            (rotary_dim / 2) as i32,
                            compress_ratio as i32,
                            total_idx_k_groups,
                            0,
                            eps,
                            stream,
                        )
                    },
                )
            } else if is_int8_idx && is_fp8_kv {
                unsafe {
                    attn_qsa::prep_kv_store_fp8_int8idx(
                        q_proj_ptr as *const u16,
                        k_proj_ptr as *const u16,
                        v_proj_ptr as *const u16,
                        idx_proj_ptr as *const u16,
                        q_norm_ptr,
                        qsa_w.k_norm.ptr as *const u16,
                        idx_q_norm_ptr,
                        idx_k_norm_ptr,
                        rope_cos_ptr as *const f32,
                        rope_sin_ptr as *const f32,
                        slot_map_ptr as *const i32,
                        cu_seqlens_ptr as *const i32,
                        state_ids_ptr as *const i32,
                        q_out_ptr as *mut u16,
                        gate_out_ptr as *mut u16,
                        qsa_ptrs.k_ptr as *mut u8,
                        qsa_ptrs.v_ptr as *mut u8,
                        q_idx_out_ptr as *mut u16,
                        tail_state_ptr as *mut f32,
                        tail_len_ptr as *mut i32,
                        idx_k_cache_ptr,
                        std::ptr::null(),
                        output_counts_ptr as *mut i32,
                        sequences,
                        tokens,
                        cfg.num_attention_heads as i32,
                        cfg.num_key_value_heads as i32,
                        cfg.head_dim as i32,
                        cfg.indexer_n_heads as i32,
                        cfg.indexer_head_dim as i32,
                        rotary_dim as i32,
                        (rotary_dim / 2) as i32,
                        compress_ratio as i32,
                        total_idx_k_groups,
                        0,
                        eps,
                        stream,
                    )
                }
            } else if is_int8_idx && is_fp4_kv {
                unsafe {
                    attn_qsa::prep_kv_store_fp4_int8idx(
                        q_proj_ptr as *const u16,
                        k_proj_ptr as *const u16,
                        v_proj_ptr as *const u16,
                        idx_proj_ptr as *const u16,
                        q_norm_ptr,
                        qsa_w.k_norm.ptr as *const u16,
                        idx_q_norm_ptr,
                        idx_k_norm_ptr,
                        rope_cos_ptr as *const f32,
                        rope_sin_ptr as *const f32,
                        slot_map_ptr as *const i32,
                        cu_seqlens_ptr as *const i32,
                        state_ids_ptr as *const i32,
                        q_out_ptr as *mut u16,
                        gate_out_ptr as *mut u16,
                        qsa_ptrs.k_ptr as *mut u8,
                        qsa_ptrs.v_ptr as *mut u8,
                        q_idx_out_ptr as *mut u16,
                        tail_state_ptr as *mut f32,
                        tail_len_ptr as *mut i32,
                        idx_k_cache_ptr,
                        std::ptr::null(),
                        output_counts_ptr as *mut i32,
                        sequences,
                        tokens,
                        cfg.num_attention_heads as i32,
                        cfg.num_key_value_heads as i32,
                        cfg.head_dim as i32,
                        cfg.indexer_n_heads as i32,
                        cfg.indexer_head_dim as i32,
                        rotary_dim as i32,
                        (rotary_dim / 2) as i32,
                        compress_ratio as i32,
                        total_idx_k_groups,
                        0,
                        eps,
                        stream,
                    )
                }
            } else if is_int8_idx {
                unsafe {
                    attn_qsa::prep_kv_store_int8idx(
                        q_proj_ptr as *const u16,
                        k_proj_ptr as *const u16,
                        v_proj_ptr as *const u16,
                        idx_proj_ptr as *const u16,
                        q_norm_ptr,
                        qsa_w.k_norm.ptr as *const u16,
                        idx_q_norm_ptr,
                        idx_k_norm_ptr,
                        rope_cos_ptr as *const f32,
                        rope_sin_ptr as *const f32,
                        slot_map_ptr as *const i32,
                        cu_seqlens_ptr as *const i32,
                        state_ids_ptr as *const i32,
                        q_out_ptr as *mut u16,
                        gate_out_ptr as *mut u16,
                        qsa_ptrs.k_ptr as *mut u16,
                        qsa_ptrs.v_ptr as *mut u16,
                        q_idx_out_ptr as *mut u16,
                        tail_state_ptr as *mut f32,
                        tail_len_ptr as *mut i32,
                        idx_k_cache_ptr,
                        std::ptr::null(),
                        output_counts_ptr as *mut i32,
                        sequences,
                        tokens,
                        cfg.num_attention_heads as i32,
                        cfg.num_key_value_heads as i32,
                        cfg.head_dim as i32,
                        cfg.indexer_n_heads as i32,
                        cfg.indexer_head_dim as i32,
                        rotary_dim as i32,
                        (rotary_dim / 2) as i32,
                        compress_ratio as i32,
                        total_idx_k_groups,
                        0,
                        eps,
                        stream,
                    )
                }
            } else if is_fp8_kv {
                unsafe {
                    attn_qsa::prep_kv_store_fp8(
                        q_proj_ptr as *const u16,
                        k_proj_ptr as *const u16,
                        v_proj_ptr as *const u16,
                        idx_proj_ptr as *const u16,
                        q_norm_ptr,
                        qsa_w.k_norm.ptr as *const u16,
                        idx_q_norm_ptr,
                        idx_k_norm_ptr,
                        rope_cos_ptr as *const f32,
                        rope_sin_ptr as *const f32,
                        slot_map_ptr as *const i32,
                        cu_seqlens_ptr as *const i32,
                        state_ids_ptr as *const i32,
                        q_out_ptr as *mut u16,
                        gate_out_ptr as *mut u16,
                        qsa_ptrs.k_ptr as *mut u8,
                        qsa_ptrs.v_ptr as *mut u8,
                        q_idx_out_ptr as *mut u16,
                        tail_state_ptr as *mut f32,
                        tail_len_ptr as *mut i32,
                        idx_k_cache_ptr,
                        std::ptr::null(),
                        output_counts_ptr as *mut i32,
                        sequences,
                        tokens,
                        cfg.num_attention_heads as i32,
                        cfg.num_key_value_heads as i32,
                        cfg.head_dim as i32,
                        cfg.indexer_n_heads as i32,
                        cfg.indexer_head_dim as i32,
                        rotary_dim as i32,
                        (rotary_dim / 2) as i32,
                        compress_ratio as i32,
                        total_idx_k_groups,
                        0,
                        eps,
                        stream,
                    )
                }
            } else if is_fp4_kv {
                unsafe {
                    attn_qsa::prep_kv_store_fp4(
                        q_proj_ptr as *const u16,
                        k_proj_ptr as *const u16,
                        v_proj_ptr as *const u16,
                        idx_proj_ptr as *const u16,
                        q_norm_ptr,
                        qsa_w.k_norm.ptr as *const u16,
                        idx_q_norm_ptr,
                        idx_k_norm_ptr,
                        rope_cos_ptr as *const f32,
                        rope_sin_ptr as *const f32,
                        slot_map_ptr as *const i32,
                        cu_seqlens_ptr as *const i32,
                        state_ids_ptr as *const i32,
                        q_out_ptr as *mut u16,
                        gate_out_ptr as *mut u16,
                        qsa_ptrs.k_ptr as *mut u8,
                        qsa_ptrs.v_ptr as *mut u8,
                        q_idx_out_ptr as *mut u16,
                        tail_state_ptr as *mut f32,
                        tail_len_ptr as *mut i32,
                        idx_k_cache_ptr,
                        std::ptr::null(),
                        output_counts_ptr as *mut i32,
                        sequences,
                        tokens,
                        cfg.num_attention_heads as i32,
                        cfg.num_key_value_heads as i32,
                        cfg.head_dim as i32,
                        cfg.indexer_n_heads as i32,
                        cfg.indexer_head_dim as i32,
                        rotary_dim as i32,
                        (rotary_dim / 2) as i32,
                        compress_ratio as i32,
                        total_idx_k_groups,
                        0,
                        eps,
                        stream,
                    )
                }
            } else {
                let prep = ctx.shims.qsa_prep_kv_store;
                attn_qsa::run_with_oom_retry("qwen_qsa_prep_kv_store(mtp)", || unsafe {
                    prep(
                        q_proj_ptr as *const u16,
                        k_proj_ptr as *const u16,
                        v_proj_ptr as *const u16,
                        idx_proj_ptr as *const u16,
                        q_norm_ptr,
                        qsa_w.k_norm.ptr as *const u16,
                        idx_q_norm_ptr,
                        idx_k_norm_ptr,
                        rope_cos_ptr as *const f32,
                        rope_sin_ptr as *const f32,
                        slot_map_ptr as *const i32,
                        cu_seqlens_ptr as *const i32,
                        state_ids_ptr as *const i32,
                        q_out_ptr as *mut u16,
                        gate_out_ptr as *mut u16,
                        qsa_ptrs.k_ptr as *mut u16,
                        qsa_ptrs.v_ptr as *mut u16,
                        q_idx_out_ptr as *mut u16,
                        tail_state_ptr as *mut f32,
                        tail_len_ptr as *mut i32,
                        idx_k_cache_ptr,
                        std::ptr::null(),
                        output_counts_ptr as *mut i32,
                        sequences,
                        tokens,
                        cfg.num_attention_heads as i32,
                        cfg.num_key_value_heads as i32,
                        cfg.head_dim as i32,
                        cfg.indexer_n_heads as i32,
                        cfg.indexer_head_dim as i32,
                        rotary_dim as i32,
                        (rotary_dim / 2) as i32,
                        compress_ratio as i32,
                        total_idx_k_groups,
                        0,
                        eps,
                        stream,
                    )
                })
            }
        }

        /// KV-only population for prefill chunks, 1-token decode fallback, and post-verify catch-up.
        ///
        /// Runs ONLY `pre_fc_norm_split -> fc_emb/fc_hid -> attn_hc -> tail 1664-row kv_kidx_proj
        /// -> qsa_prep_kv_store(qg_proj=null)` (skipping Q-proj, FA4/Split-KV attention, `o_proj`,
        /// MoE, shared expert, mixer, and `lm_head`), then saves each sequence's final target
        /// `H_{N-1}` into `slot_last_hidden[sid]`.
        pub fn populate_kv_only(
            &mut self,
            ctx: &MtpBackendCtx<'_>,
            kv_caches: &GPUCacheInterface,
            spans: &[MtpKvPairSpan],
            stream: CudaStreamT,
        ) -> Result<(), String> {
            if spans.is_empty() {
                return Ok(());
            }
            let cfg = ctx.config;
            let h = cfg.hidden_size;
            let hc = cfg.hc_count;
            let hc_dim = hc * h;
            let row_bytes = hc_dim * 2;
            let rt = CudaRuntimeApi::load()?;

            let max_sid = spans
                .iter()
                .map(|s| s.state_id.max(0) as usize)
                .max()
                .unwrap_or(0);
            if max_sid >= self.num_state_slots {
                self.ensure_state_slots(max_sid + 1, hc_dim, stream)?;
            }

            let kv_layer = self.config.kv_layer_idx;
            let qsa_ptrs = kv_caches.cuda_qsa_layer_ptrs(kv_layer)?;
            let tail_state_ptr = kv_caches.cuda_qsa_idx_tail_layer_ptr(kv_layer)?;
            let tail_len_ptr = kv_caches.cuda_qsa_tail_len_layer_ptr(kv_layer)?;
            let total_idx_k_groups =
                (kv_caches.num_gpu_blocks.max(qsa_ptrs.max_blocks) * qsa_ptrs.idx_rows_per_block)
                    .max(1) as i32;

            // Process active spans (spans with >= 1 KV pair) in bounded token chunks so long
            // prefills keep scratch VRAM bounded and never alias `slot_last_hidden` writes.
            let active_spans: Vec<&MtpKvPairSpan> = spans
                .iter()
                .filter(|s| !s.next_token_ids.is_empty())
                .collect();

            if !active_spans.is_empty() {
                let total_pairs: usize = active_spans.iter().map(|s| s.next_token_ids.len()).sum();
                if total_pairs <= KV_POPULATE_CHUNK_TOKENS {
                    self.run_kv_only_batch(
                        ctx,
                        &qsa_ptrs,
                        tail_state_ptr,
                        tail_len_ptr,
                        total_idx_k_groups,
                        &active_spans,
                        stream,
                    )?;
                } else {
                    // Long multi-span prefill chunk: greedily bin-pack spans (and slices of spans
                    // > `KV_POPULATE_CHUNK_TOKENS`) up to `KV_POPULATE_CHUNK_TOKENS` tokens per
                    // launch while preserving per-`state_id` causal order for `tail_state` /
                    // `idx_k_cache`. `run_kv_only_batch` synchronizes `meta_h2d_done` before
                    // reusing `meta_host`, so no inter-batch full stream sync is needed.
                    let mut batch: Vec<MtpKvPairSpan> = Vec::with_capacity(active_spans.len());
                    let mut batch_tokens = 0usize;
                    for span in &active_spans {
                        let n = span.next_token_ids.len();
                        let mut off = 0usize;
                        while off < n {
                            let rem = n - off;
                            let same_sid_in_batch = span.state_id >= 0
                                && batch.iter().any(|b| b.state_id == span.state_id);
                            if !batch.is_empty()
                                && (same_sid_in_batch
                                    || batch_tokens + rem > KV_POPULATE_CHUNK_TOKENS)
                            {
                                let refs: Vec<&MtpKvPairSpan> = batch.iter().collect();
                                self.run_kv_only_batch(
                                    ctx,
                                    &qsa_ptrs,
                                    tail_state_ptr,
                                    tail_len_ptr,
                                    total_idx_k_groups,
                                    &refs,
                                    stream,
                                )?;
                                batch.clear();
                                batch_tokens = 0;
                            }
                            let take = rem.min(KV_POPULATE_CHUNK_TOKENS - batch_tokens);
                            let end = off + take;
                            batch.push(MtpKvPairSpan {
                                state_id: span.state_id,
                                hidden_ptrs: span.hidden_ptrs[off..end].to_vec(),
                                next_token_ids: span.next_token_ids[off..end].to_vec(),
                                positions: span.positions[off..end].to_vec(),
                                slots: span.slots[off..end].to_vec(),
                                save_last_hidden_ptr: 0,
                            });
                            batch_tokens += take;
                            off = end;
                        }
                    }
                    if !batch.is_empty() {
                        let refs: Vec<&MtpKvPairSpan> = batch.iter().collect();
                        self.run_kv_only_batch(
                            ctx,
                            &qsa_ptrs,
                            tail_state_ptr,
                            tail_len_ptr,
                            total_idx_k_groups,
                            &refs,
                            stream,
                        )?;
                    }
                }
            }

            // Update `slot_last_hidden[sid]` AFTER reading any boundary `slot_last_hidden[sid]` above.
            let mut updated_slot = false;
            for span in spans {
                if span.save_last_hidden_ptr != 0 && span.state_id >= 0 {
                    let sid = span.state_id as usize;
                    let dst = self.slot_hidden_ptr(sid, hc_dim);
                    d2d_copy_async(
                        rt,
                        dst,
                        span.save_last_hidden_ptr,
                        row_bytes,
                        stream,
                        "save mtp slot_last_hidden",
                    )?;
                    self.slot_valid[sid] = true;
                    updated_slot = true;
                }
            }
            if updated_slot {
                let mut sc = self.kv_scratch.borrow_mut();
                sc.work_done.record(stream)?;
                sc.work_pending = true;
                sc.last_stream_raw = stream as usize;
            }

            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn run_kv_only_batch(
            &self,
            ctx: &MtpBackendCtx<'_>,
            qsa_ptrs: &QsaCudaLayerPtrs,
            tail_state_ptr: u64,
            tail_len_ptr: u64,
            total_idx_k_groups: i32,
            spans: &[&MtpKvPairSpan],
            stream: CudaStreamT,
        ) -> Result<(), String> {
            let cfg = ctx.config;
            let h = cfg.hidden_size;
            let hc = cfg.hc_count;
            let hc_dim = hc * h;
            let row_bytes = hc_dim * 2;
            let rotary_dim = cfg.rotary_dim();
            let qg_elems = 2 * cfg.num_attention_heads * cfg.head_dim;
            let kv_elems = cfg.num_key_value_heads * cfg.head_dim;
            let idx_elems = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
            let kv_idx_rows = 2 * kv_elems + idx_elems; // 1664 rows = [k(512), v(512), idx(640)]
            let num_seqs = spans.len();
            let total_tokens: usize = spans.iter().map(|s| s.next_token_ids.len()).sum();
            if total_tokens == 0 || num_seqs == 0 {
                return Ok(());
            }

            let rt = CudaRuntimeApi::load()?;
            let align16 = |bytes: usize| (bytes.max(16) + 15) & !15;
            let mut cursor = 0usize;
            let mut alloc = |count: usize| -> usize {
                let off = cursor;
                cursor += align16(count * std::mem::size_of::<i32>());
                off
            };
            let ids_off = alloc(total_tokens);
            let pos_off = alloc(total_tokens);
            let slot_off = alloc(total_tokens);
            let cu_off = alloc(num_seqs + 1);
            let state_off = alloc(num_seqs);
            let total_meta_bytes = cursor;

            let a256 = |bytes: usize| align_up_256_usize(bytes.max(16));
            let need_e = total_tokens * h * 2;
            let need_hc = total_tokens * hc_dim * 2;
            // Always cover `hc_mix_decode`'s cuBLASLt fast path (`rows > 4` for BF16 HC weights!)
            // plus `need_hc` so `phase_arena` can safely hold the write-only `hidden_hc` sink of
            // `hc_inject_and_norm` (disjoint from `hc_a`/`hc_b` to respect `__restrict__`) before
            // `hc_mix_decode` and `qsa_prep_kv_store` reuse `phase_arena`.
            let hc_cap = a256(total_tokens * cfg.hc_lowrank * 2) + a256(need_hc);
            let qsa_kv_cap = a256(total_tokens * kv_idx_rows * 2)
                + a256(total_tokens * kv_elems * 2) * 2
                + a256(total_tokens * idx_elems * 2)
                + a256(num_seqs.max(1) * 8);
            let phase_cap = hc_cap.max(qsa_kv_cap).max(a256(need_hc)) + 4096;

            let (
                e_a_ptr,
                e_b_ptr,
                hc_a_ptr,
                hc_b_ptr,
                inj_buf_ptr,
                phase_ptr,
                rope_cos_ptr,
                rope_sin_ptr,
                meta_base,
            ) = {
                let mut sc = self.kv_scratch.borrow_mut();
                let need_inj = total_tokens * hc * 4;
                let need_rope = total_tokens * (rotary_dim / 2) * 4;
                let needs_realloc = sc.e_a.byte_len < need_e
                    || sc.e_b.byte_len < need_e
                    || sc.hc_a.byte_len < need_hc
                    || sc.hc_b.byte_len < need_hc
                    || sc.inj_buf.byte_len < need_inj
                    || sc.phase_arena.byte_len < phase_cap
                    || sc.rope_cos.byte_len < need_rope
                    || sc.rope_sin.byte_len < need_rope
                    || sc.meta_dev.byte_len < total_meta_bytes
                    || sc.meta_host.as_slice().len() < total_meta_bytes;
                if sc.work_pending {
                    if needs_realloc {
                        // Drain prior async KV-only work BEFORE dropping/reallocating live scratch
                        // buffers (prevents async use-after-free CUDA error 700!).
                        sc.work_done.synchronize()?;
                        sc.work_pending = false;
                        sc.meta_h2d_pending = false;
                    } else if sc.last_stream_raw != stream as usize {
                        // Cross-stream reuse (`compute_stream` <-> `prefill_graph_stream`):
                        // order this stream after the prior KV-only kernels on GPU (0 host stall).
                        if !sc.work_done.enqueue_wait(stream)? {
                            sc.work_done.synchronize()?;
                            sc.work_pending = false;
                            sc.meta_h2d_pending = false;
                        }
                    }
                }
                if sc.meta_h2d_pending {
                    // Wait for prior H2D DMA reading `sc.meta_host` BEFORE overwriting it on CPU
                    // (DMA-only event; completes in <2 us without waiting for GPU kernels).
                    sc.meta_h2d_done.synchronize()?;
                    sc.meta_h2d_pending = false;
                }
                ensure_cuda_buf(&mut sc.e_a, need_e)?;
                ensure_cuda_buf(&mut sc.e_b, need_e)?;
                ensure_cuda_buf(&mut sc.hc_a, need_hc)?;
                ensure_cuda_buf(&mut sc.hc_b, need_hc)?;
                ensure_cuda_buf(&mut sc.inj_buf, need_inj)?;
                ensure_cuda_buf(&mut sc.phase_arena, phase_cap)?;
                ensure_cuda_buf(&mut sc.rope_cos, need_rope)?;
                ensure_cuda_buf(&mut sc.rope_sin, need_rope)?;
                ensure_pinned_buf(&mut sc.meta_host, total_meta_bytes)?;
                ensure_cuda_buf(&mut sc.meta_dev, total_meta_bytes)?;

                let host = sc.meta_host.as_mut_slice();
                let mut tok_idx = 0usize;
                host[cu_off..cu_off + 4].copy_from_slice(&0i32.to_le_bytes());
                for (seq_i, span) in spans.iter().enumerate() {
                    let s_off = state_off + seq_i * 4;
                    host[s_off..s_off + 4].copy_from_slice(&span.state_id.to_le_bytes());
                    for k in 0..span.next_token_ids.len() {
                        let id_p = ids_off + tok_idx * 4;
                        let pos_p = pos_off + tok_idx * 4;
                        let sl_p = slot_off + tok_idx * 4;
                        host[id_p..id_p + 4]
                            .copy_from_slice(&span.next_token_ids[k].to_le_bytes());
                        let rope_pos = span.positions[k] + self.config.pos_offset;
                        host[pos_p..pos_p + 4].copy_from_slice(&rope_pos.to_le_bytes());
                        host[sl_p..sl_p + 4].copy_from_slice(&span.slots[k].to_le_bytes());
                        tok_idx += 1;
                    }
                    let c_off = cu_off + (seq_i + 1) * 4;
                    host[c_off..c_off + 4].copy_from_slice(&(tok_idx as i32).to_le_bytes());
                }
                h2d_pinned_async(
                    rt,
                    sc.meta_dev.ptr,
                    &sc.meta_host,
                    total_meta_bytes,
                    stream,
                    "mtp kv-only meta H2D",
                )?;
                sc.meta_h2d_done.record(stream)?;
                sc.meta_h2d_pending = true;
                (
                    sc.e_a.ptr,
                    sc.e_b.ptr,
                    sc.hc_a.ptr,
                    sc.hc_b.ptr,
                    sc.inj_buf.ptr,
                    sc.phase_arena.ptr,
                    sc.rope_cos.ptr,
                    sc.rope_sin.ptr,
                    sc.meta_dev.ptr,
                )
            };

            // Disjoint ping-pong buffer assignments (every kernel's inputs & outputs stay distinct):
            //   embed -> e_a, pack -> hc_a
            //   pre_fc_norms_split(e_a, hc_a) -> (e_b, hc_b)
            //   fc_embedding(e_b) -> e_a, fc_hidden(hc_b) -> hc_a
            //   hc_inject_and_norm(hc_a, e_a) -> (phase_ptr [write-only sink], hc_b)
            //   hc_mix_decode(hc_b, scratch=phase_ptr) -> (e_a, inj_buf)
            //   kv_kidx_proj(e_a) -> phase_ptr -> qsa_prep_kv_store
            let e_buf_ptr = e_a_ptr;
            let h_in_ptr = hc_a_ptr;
            let e_norm_ptr = e_b_ptr;
            let h_norm_ptr = hc_b_ptr;
            let e_proj_ptr = e_a_ptr;
            let h_proj_ptr = hc_a_ptr;
            let hidden_hc_ptr = phase_ptr;
            let x_norm_ptr = hc_b_ptr;
            let sub_in_ptr = e_a_ptr;

            // Pack contiguous runs of source `hidden_hc` pointers into `h_in` via coalesced D2D copies.
            let mut dst_row = 0usize;
            for span in spans {
                let ptrs = &span.hidden_ptrs;
                let mut i = 0usize;
                while i < ptrs.len() {
                    let run_start = ptrs[i];
                    let mut run_len = 1usize;
                    while i + run_len < ptrs.len()
                        && ptrs[i + run_len] == run_start + (run_len * row_bytes) as u64
                    {
                        run_len += 1;
                    }
                    d2d_copy_async(
                        rt,
                        h_in_ptr + (dst_row * row_bytes) as u64,
                        run_start,
                        run_len * row_bytes,
                        stream,
                        "mtp kv-only pack h_in",
                    )?;
                    dst_row += run_len;
                    i += run_len;
                }
            }

            let ids_ptr = meta_base + ids_off as u64;
            let pos_ptr = meta_base + pos_off as u64;
            let slot_ptr = meta_base + slot_off as u64;
            let cu_ptr = meta_base + cu_off as u64;
            let state_ptr = meta_base + state_off as u64;
            let eps = cfg.rms_norm_eps as f32;
            let w = &self.weights;

            // 1. Embedding lookup `[T, 2048]`.
            let embed_fn = ctx.shims.embed_to_hc_streams_i32;
            ops::run_with_oom_retry("qwen_embed_to_hc_streams_i32(mtp_kv)", || unsafe {
                embed_fn(
                    ctx.embedding_ptr as *const u16,
                    ids_ptr as *const i32,
                    e_buf_ptr as *mut u16,
                    total_tokens as i32,
                    1,
                    h as i32,
                    cfg.vocab_size as i32,
                    stream,
                )
            })?;

            // 2. Pre-FC split GemmaRMSNorm (`2048` + single `8192`).
            let pre_fc_fn = self.kernels.pre_fc_norms_split_bf16;
            ops::run_with_oom_retry("qwen_mtp_pre_fc_norms_split_bf16(mtp_kv)", || unsafe {
                pre_fc_fn(
                    e_buf_ptr as *const u16,
                    h_in_ptr as *const u16,
                    w.pre_fc_norm_embedding.ptr as *const u16,
                    w.pre_fc_norm_hidden.ptr as *const u16,
                    e_norm_ptr as *mut u16,
                    h_norm_ptr as *mut u16,
                    total_tokens as i32,
                    h as i32,
                    hc_dim as i32,
                    eps,
                    stream,
                )
            })?;

            // 3. `fc_embedding` `[T, 2048]` & 4-stream shared `fc_hidden` `[T*4, 2048]`.
            ctx.linear_nt(&w.fc_embedding, e_norm_ptr, e_proj_ptr, total_tokens, h, h, false, stream)?;
            ctx.linear_nt(&w.fc_hidden, h_norm_ptr, h_proj_ptr, total_tokens * hc, h, h, false, stream)?;

            // 4. Broadcast-add `e_proj` (`inject == nullptr` => `1.0f`) + Attn HC norm & mix.
            unsafe {
                ops::hc_inject_and_norm(
                    h_proj_ptr as *const u16,
                    e_proj_ptr as *const u16,
                    std::ptr::null(),
                    w.attn_hc.hc_norm.ptr as *const u16,
                    hidden_hc_ptr as *mut u16,
                    x_norm_ptr as *mut u16,
                    total_tokens as i32,
                    hc as i32,
                    h as i32,
                    h as i32,
                    eps,
                    stream,
                )?;
            }
            ctx.hc_mix_decode(
                &w.attn_hc,
                x_norm_ptr,
                sub_in_ptr,
                inj_buf_ptr,
                total_tokens,
                Some((phase_ptr, phase_cap)),
                stream,
            )?;

            // 5. RoPE + tail 1,664-row `kv_kidx_proj` (skips 8,192-row `q_proj`!) + KV-only scatter.
            let rope_fn = ctx.shims.build_leading_rope_i32;
            ops::run_with_oom_retry("qwen_build_leading_rope_i32(mtp_kv)", || unsafe {
                rope_fn(
                    pos_ptr as *const i32,
                    rope_cos_ptr as *mut f32,
                    rope_sin_ptr as *mut f32,
                    total_tokens as i32,
                    rotary_dim as i32,
                    self.config.rope_theta,
                    stream,
                )
            })?;

            let mut bump = BumpCursor::new(phase_ptr, phase_cap);
            let kv_idx_proj_ptr = bump.alloc(total_tokens * kv_idx_rows * 2)?;
            ctx.linear_nt_row_slice(
                &w.qsa.qkv_idx_proj,
                qg_elems,
                kv_idx_rows,
                h,
                sub_in_ptr,
                kv_idx_proj_ptr,
                total_tokens,
                false,
                stream,
            )?;
            let k_proj_ptr = bump.alloc(total_tokens * kv_elems * 2)?;
            let v_proj_ptr = bump.alloc(total_tokens * kv_elems * 2)?;
            let idx_proj_ptr = bump.alloc(total_tokens * idx_elems * 2)?;
            let output_counts_ptr = bump.alloc(num_seqs.max(1) * 8)?;
            unsafe {
                ops::split4_bf16_rows(
                    kv_idx_proj_ptr as *const u16,
                    total_tokens as i32,
                    kv_idx_rows as i32,
                    k_proj_ptr as *mut u16,
                    kv_elems as i32,
                    v_proj_ptr as *mut u16,
                    kv_elems as i32,
                    idx_proj_ptr as *mut u16,
                    idx_elems as i32,
                    std::ptr::null_mut(),
                    0,
                    stream,
                )?;
            }

            self.launch_qsa_prep_kv_store(
                ctx,
                qsa_ptrs,
                0, // qg_proj == nullptr => KV-only mode!
                k_proj_ptr,
                v_proj_ptr,
                idx_proj_ptr,
                rope_cos_ptr,
                rope_sin_ptr,
                slot_ptr,
                cu_ptr,
                state_ptr,
                0, // q_out == nullptr
                0, // gate_out == nullptr
                0, // q_idx_out == nullptr (skips q_idx norm+RoPE while compressing k_idx!)
                tail_state_ptr,
                tail_len_ptr,
                output_counts_ptr,
                num_seqs as i32,
                total_tokens as i32,
                total_idx_k_groups,
                stream,
            )?;

            {
                let mut sc = self.kv_scratch.borrow_mut();
                sc.work_done.record(stream)?;
                sc.work_pending = true;
                sc.last_stream_raw = stream as usize;
            }

            Ok(())
        }

        /// Launch all `K` MTP draft steps (`step 0` full + `step 1..K-1` with `index_share`)
        /// into `stream` (captured inside `MtpDraftGraphCache` or run eagerly).
        fn launch_draft_graph_kernels(
            &self,
            ctx: &MtpBackendCtx<'_>,
            args: &MtpDraftLaunchArgs,
            stream: CudaStreamT,
        ) -> Result<(), String> {
            let cfg = ctx.config;
            let h = cfg.hidden_size;
            let hc = cfg.hc_count;
            let hc_dim = hc * h;
            let v = cfg.vocab_size;
            let eps = cfg.rms_norm_eps as f32;
            let rotary_dim = cfg.rotary_dim();
            let compress_ratio = cfg.indexer_compress_ratio.max(1);
            let dense_bypass_len = cfg.indexer_budget as i32;
            let top_groups = (cfg.indexer_budget / compress_ratio) as i32;
            let qg_elems = 2 * cfg.num_attention_heads * cfg.head_dim;
            let kv_elems = cfg.num_key_value_heads * cfg.head_dim;
            let idx_elems = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
            let full_proj_rows = qg_elems + 2 * kv_elems + idx_elems; // 9856
            let no_idx_proj_rows = qg_elems + 2 * kv_elems; // 9216
            let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
            let total_idx_k_groups =
                (args.kv_total_blocks * args.qsa_ptrs.idx_rows_per_block).max(1) as i32;
            let b = args.bucket_batch;
            let w = &self.weights;

            // Gather H_{N-1} [bucket, 8192] from `slot_last_hidden[state_ids_i64]` in 1 launch.
            let gather_fn = ctx.shims.gather_rows_bf16;
            ops::run_with_oom_retry("qwen_gather_rows_bf16(mtp_h0)", || unsafe {
                gather_fn(
                    self.slot_last_hidden.ptr as *const u16,
                    args.state_ids_i64_ptr as *const i64,
                    args.h_in_ptr as *mut u16,
                    b as i32,
                    hc_dim as i32,
                    self.num_state_slots as i32,
                    stream,
                )
            })?;

            for step_idx in 0..args.spec_steps {
                let step_tok_ids_ptr = if step_idx == 0 {
                    args.anchor_ids_ptr
                } else {
                    args.draft_ids_ptr + ((step_idx - 1) * b * 4) as u64
                };
                let step_h_in_ptr = if step_idx == 0 {
                    args.h_in_ptr
                } else {
                    args.hidden_hc_ptr
                };
                let step_pos_ptr = args.step_positions_ptr + (step_idx * b * 4) as u64;
                let step_slot_ptr = args.step_slots_ptr + (step_idx * b * 4) as u64;
                let step_ctx_ptr = args.step_ctx_lens_ptr + (step_idx * b * 4) as u64;
                let step_new_pos_ptr = args.step_new_positions_ptr + (step_idx * b * 4) as u64;

                // 1. Embedding lookup `[B, 2048]`.
                let embed_fn = ctx.shims.embed_to_hc_streams_i32;
                ops::run_with_oom_retry("qwen_embed_to_hc_streams_i32(mtp_draft)", || unsafe {
                    embed_fn(
                        ctx.embedding_ptr as *const u16,
                        step_tok_ids_ptr as *const i32,
                        args.e_buf_ptr as *mut u16,
                        b as i32,
                        1,
                        h as i32,
                        v as i32,
                        stream,
                    )
                })?;

                // 2. Fused pre-FC split GemmaRMSNorm (`2048` + single `8192`).
                let pre_fc_fn = self.kernels.pre_fc_norms_split_bf16;
                ops::run_with_oom_retry(
                    "qwen_mtp_pre_fc_norms_split_bf16(mtp_draft)",
                    || unsafe {
                        pre_fc_fn(
                            args.e_buf_ptr as *const u16,
                            step_h_in_ptr as *const u16,
                            w.pre_fc_norm_embedding.ptr as *const u16,
                            w.pre_fc_norm_hidden.ptr as *const u16,
                            args.e_norm_ptr as *mut u16,
                            args.h_norm_ptr as *mut u16,
                            b as i32,
                            h as i32,
                            hc_dim as i32,
                            eps,
                            stream,
                        )
                    },
                )?;

                // 3. `fc_embedding` + 4-stream shared `fc_hidden`.
                ctx.linear_nt(&w.fc_embedding, args.e_norm_ptr, args.e_proj_ptr, b, h, h, false, stream)?;
                ctx.linear_nt(&w.fc_hidden, args.h_norm_ptr, args.h_proj_ptr, b * hc, h, h, false, stream)?;

                // 4. Broadcast-add `e_proj` (`inject == nullptr` => `1.0f`) + Attn HC norm & mix.
                unsafe {
                    ops::hc_inject_and_norm(
                        args.h_proj_ptr as *const u16,
                        args.e_proj_ptr as *const u16,
                        std::ptr::null(),
                        w.attn_hc.hc_norm.ptr as *const u16,
                        args.hidden_hc_ptr as *mut u16,
                        args.x_norm_ptr as *mut u16,
                        b as i32,
                        hc as i32,
                        h as i32,
                        h as i32,
                        eps,
                        stream,
                    )?;
                }
                ctx.hc_mix_decode(
                    &w.attn_hc,
                    args.x_norm_ptr,
                    args.sub_in_ptr,
                    args.inj_buf_ptr,
                    b,
                    Some((args.phase_ptr, args.phase_cap)),
                    stream,
                )?;

                // 5. RoPE for this draft step.
                let rope_fn = ctx.shims.build_leading_rope_i32;
                ops::run_with_oom_retry("qwen_build_leading_rope_i32(mtp_draft)", || unsafe {
                    rope_fn(
                        step_pos_ptr as *const i32,
                        args.rope_cos_ptr as *mut f32,
                        args.rope_sin_ptr as *mut f32,
                        b as i32,
                        rotary_dim as i32,
                        self.config.rope_theta,
                        stream,
                    )
                })?;

                // 6. QSA Attention (Step 0: full + indexer; Step 1+: `index_share`, skips indexer!).
                let skip_indexer = step_idx > 0;
                {
                    let mut bump = BumpCursor::new(args.phase_ptr, args.phase_cap);
                    let proj_rows = if skip_indexer {
                        no_idx_proj_rows
                    } else {
                        full_proj_rows
                    };
                    let proj_ptr = bump.alloc(b * proj_rows * 2)?;
                    if skip_indexer {
                        ctx.linear_nt_row_slice(
                            &w.qsa.qkv_idx_proj,
                            0,
                            no_idx_proj_rows,
                            h,
                            args.sub_in_ptr,
                            proj_ptr,
                            b,
                            false,
                            stream,
                        )?;
                    } else {
                        ctx.linear_nt(
                            &w.qsa.qkv_idx_proj,
                            args.sub_in_ptr,
                            proj_ptr,
                            b,
                            full_proj_rows,
                            h,
                            false,
                            stream,
                        )?;
                    }
                    let q_out_ptr =
                        bump.alloc(b * cfg.num_attention_heads * cfg.head_dim * 2)?;
                    let gate_out_ptr =
                        bump.alloc(b * cfg.num_attention_heads * cfg.head_dim * 2)?;
                    let attn_out_ptr =
                        bump.alloc(b * cfg.num_attention_heads * cfg.head_dim * 2)?;
                    let q_proj_ptr = bump.alloc(b * qg_elems * 2)?;
                    let k_proj_ptr = bump.alloc(b * kv_elems * 2)?;
                    let v_proj_ptr = bump.alloc(b * kv_elems * 2)?;
                    let (idx_proj_ptr, q_idx_out_ptr, output_counts_ptr) = if skip_indexer {
                        (0u64, 0u64, 0u64)
                    } else {
                        (
                            bump.alloc(b * idx_elems * 2)?,
                            bump.alloc(b * cfg.indexer_n_heads * cfg.indexer_head_dim * 2)?,
                            bump.alloc(b.max(1) * 8)?,
                        )
                    };
                    unsafe {
                        ops::split4_bf16_rows(
                            proj_ptr as *const u16,
                            b as i32,
                            proj_rows as i32,
                            q_proj_ptr as *mut u16,
                            qg_elems as i32,
                            k_proj_ptr as *mut u16,
                            kv_elems as i32,
                            v_proj_ptr as *mut u16,
                            kv_elems as i32,
                            idx_proj_ptr as *mut u16,
                            if skip_indexer { 0 } else { idx_elems as i32 },
                            stream,
                        )?;
                    }

                    self.launch_qsa_prep_kv_store(
                        ctx,
                        &args.qsa_ptrs,
                        q_proj_ptr,
                        k_proj_ptr,
                        v_proj_ptr,
                        idx_proj_ptr,
                        args.rope_cos_ptr,
                        args.rope_sin_ptr,
                        step_slot_ptr,
                        if skip_indexer { 0 } else { args.cu_seqlens_ptr },
                        if skip_indexer { 0 } else { args.state_ids_i32_ptr },
                        q_out_ptr,
                        gate_out_ptr,
                        q_idx_out_ptr,
                        if skip_indexer { 0 } else { args.tail_state_ptr },
                        if skip_indexer { 0 } else { args.tail_len_ptr },
                        output_counts_ptr,
                        b as i32,
                        b as i32,
                        total_idx_k_groups,
                        stream,
                    )?;

                    let (tok_idx_ptr, num_sel_ptr, s_stride) = if args.bucket.sparse {
                        if !skip_indexer {
                            let scores_ptr = bump.alloc(b * args.bucket.score_stride * 4)?;
                            let selected_groups_ptr =
                                bump.alloc(b * (top_groups as usize) * 4)?;
                            if args.qsa_ptrs.idx_storage == IndexKeyStorage::Int8 {
                                unsafe {
                                    attn_qsa::indexer_topk_paged_int8idx(
                                        q_idx_out_ptr as *const u16,
                                        args.qsa_ptrs.idx_k_ptr as *const u16,
                                        args.block_tables_ptr as *const i32,
                                        args.bucket.bucket_max_blocks as i32,
                                        args.qsa_ptrs.idx_rows_per_block as i32,
                                        args.req_indices_ptr as *const i32,
                                        step_ctx_ptr as *const i32,
                                        scores_ptr as *mut f32,
                                        selected_groups_ptr as *mut i32,
                                        args.shared_token_indices_ptr as *mut i32,
                                        args.shared_num_selected_ptr as *mut i32,
                                        b as i32,
                                        cfg.indexer_n_heads as i32,
                                        cfg.indexer_head_dim as i32,
                                        compress_ratio as i32,
                                        top_groups,
                                        args.sparse_stride as i32,
                                        args.bucket.score_stride as i32,
                                        dense_bypass_len,
                                        stream,
                                    )?;
                                }
                            } else {
                                let idx_topk = ctx.shims.qsa_indexer_topk_paged;
                                attn_qsa::run_with_oom_retry(
                                    "qwen_qsa_indexer_topk_paged(mtp_draft)",
                                    || unsafe {
                                        idx_topk(
                                            q_idx_out_ptr as *const u16,
                                            args.qsa_ptrs.idx_k_ptr as *const u16,
                                            args.block_tables_ptr as *const i32,
                                            args.bucket.bucket_max_blocks as i32,
                                            args.qsa_ptrs.idx_rows_per_block as i32,
                                            args.req_indices_ptr as *const i32,
                                            step_ctx_ptr as *const i32,
                                            scores_ptr as *mut f32,
                                            selected_groups_ptr as *mut i32,
                                            args.shared_token_indices_ptr as *mut i32,
                                            args.shared_num_selected_ptr as *mut i32,
                                            b as i32,
                                            cfg.indexer_n_heads as i32,
                                            cfg.indexer_head_dim as i32,
                                            compress_ratio as i32,
                                            top_groups,
                                            args.sparse_stride as i32,
                                            args.bucket.score_stride as i32,
                                            dense_bypass_len,
                                            stream,
                                        )
                                    },
                                )?;
                            }
                        } else {
                            let append_fn = self.kernels.qsa_mtp_append_self_index;
                            attn_qsa::run_with_oom_retry(
                                "qwen_qsa_mtp_append_self_index(mtp_draft)",
                                || unsafe {
                                    append_fn(
                                        args.shared_token_indices_ptr as *const i32,
                                        args.shared_num_selected_ptr as *const i32,
                                        step_new_pos_ptr as *const i32,
                                        step_ctx_ptr as *const i32,
                                        args.shared_token_indices_ptr as *mut i32,
                                        args.shared_num_selected_ptr as *mut i32,
                                        b as i32,
                                        args.sparse_stride as i32,
                                        dense_bypass_len,
                                        stream,
                                    )
                                },
                            )?;
                        }
                        (
                            args.shared_token_indices_ptr,
                            args.shared_num_selected_ptr,
                            args.sparse_stride as i32,
                        )
                    } else {
                        (0u64, 0u64, 0i32)
                    };

                    let qsa_ws_ptr = bump.alloc(args.qsa_decode_ws_bytes)?;
                    match args.qsa_ptrs.kv_storage {
                        KvCacheStorage::Fp8K_Fp4V => {
                            let split_mixed = self
                                .kernels
                                .qsa_split_kv_decode_fp8k_fp4v
                                .ok_or_else(|| {
                                    "qwen_qsa_split_kv_decode_fp8k_fp4v missing from libdragha_engine_attn_qsa; rebuild CUDA shims"
                                        .to_string()
                                })?;
                            attn_qsa::run_with_oom_retry(
                                "qwen_qsa_split_kv_decode_fp8k_fp4v(mtp_draft)",
                                || unsafe {
                                    split_mixed(
                                        q_out_ptr as *const u16,
                                        args.qsa_ptrs.k_ptr as *const u8,
                                        args.qsa_ptrs.v_ptr as *const u8,
                                        gate_out_ptr as *const u16,
                                        attn_out_ptr as *mut u16,
                                        step_ctx_ptr as *const i32,
                                        args.block_tables_ptr as *const i32,
                                        args.bucket.bucket_max_blocks as i32,
                                        args.qsa_ptrs.block_size as i32,
                                        tok_idx_ptr as *const i32,
                                        num_sel_ptr as *const i32,
                                        s_stride,
                                        b as i32,
                                        cfg.num_attention_heads as i32,
                                        cfg.num_key_value_heads as i32,
                                        cfg.head_dim as i32,
                                        attn_scale,
                                        dense_bypass_len,
                                        qsa_ws_ptr as *mut c_void,
                                        args.qsa_decode_ws_bytes,
                                        stream,
                                    )
                                },
                            )?;
                        }
                        KvCacheStorage::Fp8 => unsafe {
                            attn_qsa::split_kv_decode_fp8(
                                q_out_ptr as *const u16,
                                args.qsa_ptrs.k_ptr as *const u8,
                                args.qsa_ptrs.v_ptr as *const u8,
                                gate_out_ptr as *const u16,
                                attn_out_ptr as *mut u16,
                                step_ctx_ptr as *const i32,
                                args.block_tables_ptr as *const i32,
                                args.bucket.bucket_max_blocks as i32,
                                args.qsa_ptrs.block_size as i32,
                                tok_idx_ptr as *const i32,
                                num_sel_ptr as *const i32,
                                s_stride,
                                b as i32,
                                cfg.num_attention_heads as i32,
                                cfg.num_key_value_heads as i32,
                                cfg.head_dim as i32,
                                attn_scale,
                                dense_bypass_len,
                                qsa_ws_ptr as *mut c_void,
                                args.qsa_decode_ws_bytes,
                                stream,
                            )?;
                        },
                        KvCacheStorage::Fp4 => unsafe {
                            attn_qsa::split_kv_decode_fp4(
                                q_out_ptr as *const u16,
                                args.qsa_ptrs.k_ptr as *const u8,
                                args.qsa_ptrs.v_ptr as *const u8,
                                gate_out_ptr as *const u16,
                                attn_out_ptr as *mut u16,
                                step_ctx_ptr as *const i32,
                                args.block_tables_ptr as *const i32,
                                args.bucket.bucket_max_blocks as i32,
                                args.qsa_ptrs.block_size as i32,
                                tok_idx_ptr as *const i32,
                                num_sel_ptr as *const i32,
                                s_stride,
                                b as i32,
                                cfg.num_attention_heads as i32,
                                cfg.num_key_value_heads as i32,
                                cfg.head_dim as i32,
                                attn_scale,
                                dense_bypass_len,
                                qsa_ws_ptr as *mut c_void,
                                args.qsa_decode_ws_bytes,
                                stream,
                            )?;
                        },
                        KvCacheStorage::Bf16 => {
                            let split_kv = ctx.shims.qsa_split_kv_decode;
                            attn_qsa::run_with_oom_retry(
                                "qwen_qsa_split_kv_decode(mtp_draft)",
                                || unsafe {
                                    split_kv(
                                        q_out_ptr as *const u16,
                                        args.qsa_ptrs.k_ptr as *const u16,
                                        args.qsa_ptrs.v_ptr as *const u16,
                                        gate_out_ptr as *const u16,
                                        attn_out_ptr as *mut u16,
                                        step_ctx_ptr as *const i32,
                                        args.block_tables_ptr as *const i32,
                                        args.bucket.bucket_max_blocks as i32,
                                        args.qsa_ptrs.block_size as i32,
                                        tok_idx_ptr as *const i32,
                                        num_sel_ptr as *const i32,
                                        s_stride,
                                        b as i32,
                                        cfg.num_attention_heads as i32,
                                        cfg.num_key_value_heads as i32,
                                        cfg.head_dim as i32,
                                        attn_scale,
                                        dense_bypass_len,
                                        qsa_ws_ptr as *mut c_void,
                                        args.qsa_decode_ws_bytes,
                                        stream,
                                    )
                                },
                            )?;
                        }
                    }

                    ctx.linear_nt(
                        &w.qsa.o_proj,
                        attn_out_ptr,
                        args.sub_out_ptr,
                        b,
                        h,
                        cfg.num_attention_heads * cfg.head_dim,
                        false,
                        stream,
                    )?;
                }

                // 7. Attn HC post + MLP HC pre-norm & mix.
                unsafe {
                    ops::hc_inject_and_norm(
                        args.hidden_hc_ptr as *const u16,
                        args.sub_out_ptr as *const u16,
                        args.inj_buf_ptr as *const f32,
                        w.mlp_hc.hc_norm.ptr as *const u16,
                        args.hidden_hc_ptr as *mut u16,
                        args.x_norm_ptr as *mut u16,
                        b as i32,
                        hc as i32,
                        h as i32,
                        h as i32,
                        eps,
                        stream,
                    )?;
                }
                ctx.hc_mix_decode(
                    &w.mlp_hc,
                    args.x_norm_ptr,
                    args.sub_in_ptr,
                    args.inj_buf_ptr,
                    b,
                    Some((args.phase_ptr, args.phase_cap)),
                    stream,
                )?;

                // 8. MoE (256 experts top-8) + Shared Expert (overlapped on `shared_expert_stream`).
                {
                    let mut bump = BumpCursor::new(args.phase_ptr, args.phase_cap);
                    let topk_idx_ptr = bump.alloc(b * cfg.num_experts_per_tok * 4)?;
                    let topk_w_ptr = bump.alloc(b * cfg.num_experts_per_tok * 4)?;
                    let router_logits_ptr = if b <= 64
                        && cfg.num_experts <= 256
                        && cfg.num_experts_per_tok <= 32
                        && ctx.shims.moe_router_topk.is_some()
                    {
                        0
                    } else {
                        bump.alloc(b * cfg.num_experts * 4)?
                    };
                    let moe_ws_ptr = bump.alloc(args.moe_ws_bytes)?;

                    if args.use_shared_stream {
                        let shared_stream = ctx.shared_expert_stream.raw();
                        ctx.verify_shared_fork_event.record(stream)?;
                        let _ = ctx.verify_shared_fork_event.enqueue_wait(shared_stream)?;
                        let shared_res = ctx.shared_expert_forward(
                            &w.moe,
                            args.sub_in_ptr,
                            args.shared_out_ptr,
                            b,
                            false,
                            shared_stream,
                            std::ptr::null_mut(),
                        );
                        let routed_res = ctx
                            .dispatch_moe_router_topk(
                                args.sub_in_ptr,
                                w.moe.router.ptr,
                                router_logits_ptr,
                                topk_idx_ptr,
                                topk_w_ptr,
                                b,
                                stream,
                            )
                            .and_then(|()| {
                                ctx.dispatch_moe_routed(
                                    &w.moe,
                                    args.sub_in_ptr,
                                    topk_idx_ptr,
                                    topk_w_ptr,
                                    args.sub_out_ptr,
                                    b,
                                    moe_ws_ptr,
                                    args.moe_ws_bytes,
                                    stream,
                                    "routed_moe(mtp_draft)",
                                )
                            });
                        let join_res = ctx
                            .verify_shared_join_event
                            .record(shared_stream)
                            .and_then(|()| {
                                ctx.verify_shared_join_event
                                    .enqueue_wait(stream)
                                    .map(|_| ())
                            });
                        shared_res?;
                        routed_res?;
                        join_res?;
                        let st = unsafe {
                            (self.verify_gdn_shims.add_rmsnorm_bf16)(
                                args.sub_out_ptr as *const u16,
                                args.shared_out_ptr as *const u16,
                                std::ptr::null(),
                                args.sub_out_ptr as *mut u16,
                                std::ptr::null_mut(),
                                b as i32,
                                h as i32,
                                0.0f32,
                                stream,
                            )
                        };
                        self.verify_gdn_shims
                            .check("qwen_dflash2_add_rmsnorm_bf16(mtp_draft shared)", st)?;
                    } else {
                        ctx.dispatch_moe_router_topk(
                            args.sub_in_ptr,
                            w.moe.router.ptr,
                            router_logits_ptr,
                            topk_idx_ptr,
                            topk_w_ptr,
                            b,
                            stream,
                        )?;
                        ctx.dispatch_moe_routed(
                            &w.moe,
                            args.sub_in_ptr,
                            topk_idx_ptr,
                            topk_w_ptr,
                            args.sub_out_ptr,
                            b,
                            moe_ws_ptr,
                            args.moe_ws_bytes,
                            stream,
                            "routed_moe(mtp_draft)",
                        )?;
                        ctx.shared_expert_forward(
                            &w.moe,
                            args.sub_in_ptr,
                            args.sub_out_ptr,
                            b,
                            true,
                            stream,
                            std::ptr::null_mut(),
                        )?;
                    }
                }

                // 9. MLP HC post + `mtp.mixer`: emits BOTH `H^{(step+1)} [B, 8192]` (in `hidden_hc_ptr`)
                //    AND `sample_hidden [B, 2048]` (in `sample_hidden_ptr`).
                unsafe {
                    ops::hc_inject_and_norm(
                        args.hidden_hc_ptr as *const u16,
                        args.sub_out_ptr as *const u16,
                        args.inj_buf_ptr as *const f32,
                        w.mixer.hc_norm.ptr as *const u16,
                        args.hidden_hc_ptr as *mut u16,
                        args.x_norm_ptr as *mut u16,
                        b as i32,
                        hc as i32,
                        h as i32,
                        h as i32,
                        eps,
                        stream,
                    )?;
                }
                ctx.hc_mix_decode(
                    &w.mixer,
                    args.x_norm_ptr,
                    args.sample_hidden_ptr,
                    0,
                    b,
                    Some((args.phase_ptr, args.phase_cap)),
                    stream,
                )?;

                // 10. Shared (or C4 compact hot-vocab) `lm_head` + draft sampling -> step-major
                //     `draft_ids[step_idx, :]` (remapped via `d2t` into target vocab space).
                let step_draft_ids_ptr = args.draft_ids_ptr + (step_idx * b * 4) as u64;
                let (draft_lm_head, draft_v, d2t_dev_ptr) = match self.hot_vocab.as_ref() {
                    Some(hv) => (&hv.lm_head, hv.map.draft_vocab_size, hv.d2t_dev.ptr),
                    None => match self.draft_nvfp4_lm_head.as_ref() {
                        Some(nv) => (nv, v, 0u64),
                        None => (ctx.lm_head, v, 0u64),
                    },
                };
                if !args.stochastic_draft {
                    let used_fused = b <= 16
                        && ctx.try_fused_lm_head_argmax_for(
                            draft_lm_head,
                            draft_v,
                            args.sample_hidden_ptr,
                            step_draft_ids_ptr,
                            b,
                            (args.lm_head_argmax_ws_ptr, args.lm_head_argmax_ws_bytes),
                            "(mtp_draft)",
                            stream,
                        )?;
                    if !used_fused {
                        ctx.linear_nt(
                            draft_lm_head,
                            args.sample_hidden_ptr,
                            args.lm_head_logits_ptr,
                            b,
                            draft_v,
                            h,
                            true,
                            stream,
                        )?;
                        let argmax_fn = ctx.shims.greedy_argmax;
                        ops::run_with_oom_retry("qwen_greedy_argmax(mtp_draft)", || unsafe {
                            argmax_fn(
                                args.lm_head_logits_ptr as *const f32,
                                step_draft_ids_ptr as *mut i32,
                                b as i32,
                                draft_v as i32,
                                stream,
                            )
                        })?;
                    }
                    if d2t_dev_ptr != 0 {
                        let remap_fn = self.kernels.remap_ids_i32.ok_or_else(|| {
                            "qwen_remap_ids_i32 missing from libdragha_engine_ops".to_string()
                        })?;
                        ops::run_with_oom_retry("qwen_remap_ids_i32(mtp_draft_greedy)", || unsafe {
                            remap_fn(
                                step_draft_ids_ptr as *mut i32,
                                d2t_dev_ptr as *const i32,
                                b as i32,
                                stream,
                            )
                        })?;
                    }
                } else {
                    ctx.linear_nt(
                        draft_lm_head,
                        args.sample_hidden_ptr,
                        args.lm_head_logits_ptr,
                        b,
                        draft_v,
                        h,
                        true,
                        stream,
                    )?;
                    let step_suppress_ptr =
                        args.step_suppress_eos_ptr + (step_idx * b * 4) as u64;
                    let step_uniforms_ptr = args.step_uniforms_ptr + (step_idx * b * 4) as u64;
                    let step_cand_ids_ptr =
                        args.draft_cand_ids_ptr + (step_idx * b * MTP_MAX_CANDS * 4) as u64;
                    let step_cand_probs_ptr =
                        args.draft_cand_probs_ptr + (step_idx * b * MTP_MAX_CANDS * 4) as u64;
                    let step_cand_lens_ptr = args.draft_cand_lens_ptr + (step_idx * b * 4) as u64;
                    if d2t_dev_ptr != 0 {
                        // Fill unused candidate slots with `-1` so `qwen_remap_ids_i32` never
                        // indexes `d2t` with stale target IDs from a prior step.
                        let rt_inner = CudaRuntimeApi::load()?;
                        let rc = unsafe {
                            (rt_inner.cuda_memset_async)(
                                step_cand_ids_ptr as *mut c_void,
                                0xFF,
                                b * MTP_MAX_CANDS * 4,
                                stream,
                            )
                        };
                        rt_inner.check(rc, "memset draft_cand_ids -1 before d2t draft sample")?;
                    }
                    let sample_fn = self.kernels.draft_sample_top_k_top_p;
                    ops::run_with_oom_retry(
                        "qwen_mtp_draft_sample_top_k_top_p(mtp_draft)",
                        || unsafe {
                            sample_fn(
                                args.lm_head_logits_ptr as *const f32,
                                args.temps_ptr as *const f32,
                                args.top_ps_ptr as *const f32,
                                args.top_ks_ptr as *const i32,
                                step_suppress_ptr as *const i32,
                                step_uniforms_ptr as *const f32,
                                step_draft_ids_ptr as *mut i32,
                                step_cand_ids_ptr as *mut i32,
                                step_cand_probs_ptr as *mut f32,
                                step_cand_lens_ptr as *mut i32,
                                b as i32,
                                draft_v as i32,
                                MTP_MAX_CANDS as i32,
                                stream,
                            )
                        },
                    )?;
                    if d2t_dev_ptr != 0 {
                        let remap_fn = self.kernels.remap_ids_i32.ok_or_else(|| {
                            "qwen_remap_ids_i32 missing from libdragha_engine_ops".to_string()
                        })?;
                        ops::run_with_oom_retry("qwen_remap_ids_i32(mtp_draft_ids)", || unsafe {
                            remap_fn(
                                step_draft_ids_ptr as *mut i32,
                                d2t_dev_ptr as *const i32,
                                b as i32,
                                stream,
                            )
                        })?;
                        ops::run_with_oom_retry(
                            "qwen_remap_ids_i32(mtp_draft_cand_ids)",
                            || unsafe {
                                remap_fn(
                                    step_cand_ids_ptr as *mut i32,
                                    d2t_dev_ptr as *const i32,
                                    (b * MTP_MAX_CANDS) as i32,
                                    stream,
                                )
                            },
                        )?;
                    }
                }
            }

            Ok(())
        }

        /// Draft `K = spec_steps` candidate tokens per sequence in a single CUDA Graph (or eager
        /// fallback) with zero inter-step host sync.
        ///
        /// Keeps step-major `draft_ids [K, bucket]` and `draft_cand_*` resident on device so
        /// Target Verify Graph reads them directly with zero re-upload (`#15`).
        #[allow(clippy::too_many_arguments)]
        pub fn draft_k_steps(
            &mut self,
            ctx: &MtpBackendCtx<'_>,
            kv_caches: &GPUCacheInterface,
            anchor_ids: &[i32],
            slot_ids: &[i32],
            start_positions: &[i32],
            block_tables_per_seq: &[&[usize]],
            kv_block_size: usize,
            max_model_len: i32,
            scratch_slot: i32,
            sample_inputs: &MtpDraftSampleInputs<'_>,
            force_bucket_batch: usize,
            spec_steps_override: usize,
            stream: CudaStreamT,
        ) -> Result<MtpDraftOutput, String> {
            let batch = anchor_ids.len();
            let k_max = self.config.spec_steps;
            let spec_steps = spec_steps_override.clamp(1, k_max);
            let cfg = ctx.config;
            let h = cfg.hidden_size;
            let hc = cfg.hc_count;
            let hc_dim = hc * h;
            let rt = CudaRuntimeApi::load()?;
            let bucket_batch = force_bucket_batch.max(batch);
            let stochastic_draft = sample_inputs.stochastic && self.config.stochastic_draft;

            let kv_layer = self.config.kv_layer_idx;
            let qsa_ptrs = kv_caches.cuda_qsa_layer_ptrs(kv_layer)?;
            let tail_state_ptr = kv_caches.cuda_qsa_idx_tail_layer_ptr(kv_layer)?;
            let tail_len_ptr = kv_caches.cuda_qsa_tail_len_layer_ptr(kv_layer)?;
            let kv_total_blocks = kv_caches.num_gpu_blocks.max(qsa_ptrs.max_blocks).max(1);

            let max_num_blocks = block_tables_per_seq
                .iter()
                .map(|bt| bt.len())
                .max()
                .unwrap_or(1)
                .max(1);
            // Per `#15` item 3: compute bucket using `step0_max_ctx + (spec_steps - 1)` so crossing
            // `2048 -> 2049` between Step 0 and Step 1 selects the Sparse bucket where
            // `shared_token_indices` / `shared_num_selected` exist!
            let step0_max_ctx = start_positions
                .iter()
                .map(|&p| p.max(1) as usize)
                .max()
                .unwrap_or(1);
            let max_draft_ctx = step0_max_ctx + spec_steps.saturating_sub(1);
            let bucket = compute_verify_graph_bucket(
                max_draft_ctx,
                max_num_blocks,
                kv_block_size,
                cfg.indexer_budget,
                cfg.indexer_compress_ratio,
            );

            let kv_cap_ctx = kv_caches.num_gpu_blocks.saturating_mul(kv_block_size);
            let max_ctx_cap = match (max_model_len > 0, kv_cap_ctx > 0) {
                (true, true) => (max_model_len as usize).min(kv_cap_ctx),
                (true, false) => max_model_len as usize,
                (false, true) => kv_cap_ctx,
                (false, false) => 0,
            };
            let prealloc_ctx = verify_graph_prealloc_ctx(max_ctx_cap);
            let alloc_bucket = compute_verify_graph_bucket(
                bucket.bucket_max_ctx.max(prealloc_ctx),
                bucket.bucket_max_blocks,
                kv_block_size,
                cfg.indexer_budget,
                cfg.indexer_compress_ratio,
            );

            let prev_alloc_batch = self.draft_graphs.borrow().ws.alloc_batch;
            let alloc_batch = prev_alloc_batch
                .max(mtp_alloc_tier_batch(bucket_batch, self.max_num_seqs))
                .max(bucket_batch);

            let sparse_stride =
                mtp_sparse_stride(cfg.indexer_budget, cfg.indexer_compress_ratio, spec_steps);
            let alloc_sparse_stride =
                mtp_sparse_stride(cfg.indexer_budget, cfg.indexer_compress_ratio, k_max)
                    .max(sparse_stride);
            let compress_ratio = cfg.indexer_compress_ratio.max(1);
            let top_groups = cfg.indexer_budget / compress_ratio;
            let proj_rows = cfg.qsa_fused_input_shape().rows;
            let qg_elems = 2 * cfg.num_attention_heads * cfg.head_dim;
            let kv_elems = cfg.num_key_value_heads * cfg.head_dim;
            let idx_elems = proj_rows - qg_elems - 2 * kv_elems;

            let compute_qsa_ws = |b_rows: usize, max_ctx: usize| -> Result<usize, String> {
                let mut bytes = 0i64;
                let ws_fn = ctx.shims.qsa_split_kv_workspace_bytes;
                attn_qsa::run_with_oom_retry("qwen_qsa_split_kv_workspace_bytes(mtp)", || unsafe {
                    ws_fn(
                        b_rows as i32,
                        cfg.num_attention_heads as i32,
                        cfg.head_dim as i32,
                        max_ctx.max(1) as i32,
                        &mut bytes,
                    )
                })?;
                Ok(bytes.max(0) as usize)
            };
            let compute_moe_ws = |b_rows: usize| -> Result<usize, String> {
                let mut bytes = 0i64;
                let ws_fn = ctx.shims.moe_fp8_workspace_bytes;
                crate::device::cuda::vendor::qwen_shims::gemm_moe::run_with_oom_retry(
                    "qwen_moe_fp8_workspace_bytes(mtp)",
                    || unsafe {
                        ws_fn(
                            b_rows as i32,
                            h as i32,
                            cfg.moe_intermediate_size as i32,
                            cfg.num_experts as i32,
                            cfg.num_experts_per_tok as i32,
                            &mut bytes,
                        )
                    },
                )?;
                Ok(bytes.max(0) as usize)
            };
            let compute_phase_cap = |b_rows: usize,
                                     bkt: VerifyGraphBucket,
                                     qsa_ws: usize,
                                     moe_ws: usize|
             -> usize {
                let a256 = |bytes: usize| align_up_256_usize(bytes.max(16));
                // Always cover `hc_mix_decode`'s cuBLASLt fast path (`rows > 4` for BF16 HC weights!).
                let hc_cap = a256(b_rows * cfg.hc_lowrank * 2) + a256(b_rows * hc_dim * 2);
                let mut qsa_cap = a256(b_rows * proj_rows * 2)
                    + a256(b_rows * cfg.num_attention_heads * cfg.head_dim * 2) * 3
                    + a256(b_rows * cfg.indexer_n_heads * cfg.indexer_head_dim * 2)
                    + a256(b_rows * qg_elems * 2)
                    + a256(b_rows * kv_elems * 2) * 2
                    + a256(b_rows * idx_elems * 2)
                    + a256(b_rows.max(1) * 8);
                if bkt.sparse {
                    qsa_cap += a256(b_rows * bkt.score_stride * 4)
                        + a256(b_rows * top_groups * 4);
                }
                qsa_cap += a256(qsa_ws);
                let moe_cap = a256(b_rows * cfg.num_experts * 4)
                    + a256(b_rows * cfg.num_experts_per_tok * 4) * 2
                    + a256(moe_ws);
                hc_cap.max(qsa_cap).max(moe_cap) + 4096
            };

            let qsa_decode_ws_bytes = compute_qsa_ws(bucket_batch, bucket.bucket_max_ctx)?;
            let moe_ws_bytes = compute_moe_ws(bucket_batch)?;
            let phase_cap = compute_phase_cap(bucket_batch, bucket, qsa_decode_ws_bytes, moe_ws_bytes);

            let alloc_qsa_ws = compute_qsa_ws(alloc_batch, alloc_bucket.bucket_max_ctx)?;
            let alloc_moe_ws = compute_moe_ws(alloc_batch)?;
            let alloc_phase_cap =
                compute_phase_cap(alloc_batch, alloc_bucket, alloc_qsa_ws, alloc_moe_ws)
                    .max(phase_cap);

            // Pack all draft metadata into one contiguous pinned H2D staging buffer.
            let align16 = |bytes: usize| (bytes.max(16) + 15) & !15;
            let mut cursor = 0usize;
            let mut alloc_bytes = |bytes: usize| -> usize {
                let off = cursor;
                cursor += align16(bytes);
                off
            };
            let anchor_off = alloc_bytes(bucket_batch * 4);
            let sid_i64_off = alloc_bytes(bucket_batch * 8);
            let sid_i32_off = alloc_bytes(bucket_batch * 4);
            let cu_off = alloc_bytes((bucket_batch + 1) * 4);
            let req_idx_off = alloc_bytes(bucket_batch * 4);
            // Keep metadata offsets stable across adaptive K (allocate/write stride using k_max)
            // so the block-table cache survives K transitions without a full table re-upload.
            let step_pos_off = alloc_bytes(k_max * bucket_batch * 4);
            let step_slot_off = alloc_bytes(k_max * bucket_batch * 4);
            let step_ctx_off = alloc_bytes(k_max * bucket_batch * 4);
            let step_new_pos_off = alloc_bytes(k_max * bucket_batch * 4);
            let blk_off = alloc_bytes(bucket_batch * bucket.bucket_max_blocks * 4);
            let temps_off = alloc_bytes(bucket_batch * 4);
            let top_ps_off = alloc_bytes(bucket_batch * 4);
            let top_ks_off = alloc_bytes(bucket_batch * 4);
            let step_suppress_off = alloc_bytes(k_max * bucket_batch * 4);
            let step_uniforms_off = alloc_bytes(k_max * bucket_batch * 4);
            let total_meta_bytes = cursor;

            let alloc_meta_bytes = {
                let mut c = 0usize;
                let mut add_bytes = |bytes: usize| c += align16(bytes);
                add_bytes(alloc_batch * 4);
                add_bytes(alloc_batch * 8);
                add_bytes(alloc_batch * 4);
                add_bytes((alloc_batch + 1) * 4);
                add_bytes(alloc_batch * 4);
                add_bytes(k_max * alloc_batch * 4);
                add_bytes(k_max * alloc_batch * 4);
                add_bytes(k_max * alloc_batch * 4);
                add_bytes(k_max * alloc_batch * 4);
                add_bytes(alloc_batch * alloc_bucket.bucket_max_blocks * 4);
                add_bytes(alloc_batch * 4);
                add_bytes(alloc_batch * 4);
                add_bytes(alloc_batch * 4);
                add_bytes(k_max * alloc_batch * 4);
                add_bytes(k_max * alloc_batch * 4);
                c.max(total_meta_bytes)
            };

            let draft_ids_bytes = spec_steps * bucket_batch * 4;
            let alloc_draft_ids_bytes = k_max * alloc_batch * 4;
            let draft_logits_vocab = self
                .hot_vocab
                .as_ref()
                .map_or(cfg.vocab_size, |hv| hv.map.draft_vocab_size);

            let (
                e_buf_ptr,
                h_in_ptr,
                e_norm_ptr,
                h_norm_ptr,
                e_proj_ptr,
                h_proj_ptr,
                hidden_hc_ptr,
                x_norm_ptr,
                sub_in_ptr,
                sub_out_ptr,
                shared_out_ptr,
                inj_buf_ptr,
                sample_hidden_ptr,
                phase_ptr,
                rope_cos_ptr,
                rope_sin_ptr,
                shared_token_indices_ptr,
                shared_num_selected_ptr,
                meta_base,
                draft_ids_ptr,
                draft_cand_ids_ptr,
                draft_cand_probs_ptr,
                draft_cand_lens_ptr,
                lm_head_argmax_ws_ptr,
                lm_head_argmax_ws_bytes,
                lm_head_logits_ptr,
            ) = {
                let mut cache = self.draft_graphs.borrow_mut();
                let ws = &mut cache.ws;
                ws.alloc_batch = alloc_batch;
                ensure_cuda_buf(&mut ws.e_buf, alloc_batch * h * 2)?;
                ensure_cuda_buf(&mut ws.h_in, alloc_batch * hc_dim * 2)?;
                ensure_cuda_buf(&mut ws.e_norm, alloc_batch * h * 2)?;
                ensure_cuda_buf(&mut ws.h_norm, alloc_batch * hc_dim * 2)?;
                ensure_cuda_buf(&mut ws.e_proj, alloc_batch * h * 2)?;
                ensure_cuda_buf(&mut ws.h_proj, alloc_batch * hc_dim * 2)?;
                ensure_cuda_buf(&mut ws.hidden_hc, alloc_batch * hc_dim * 2)?;
                ensure_cuda_buf(&mut ws.x_norm, alloc_batch * hc_dim * 2)?;
                ensure_cuda_buf(&mut ws.sub_in, alloc_batch * h * 2)?;
                ensure_cuda_buf(&mut ws.sub_out, alloc_batch * h * 2)?;
                ensure_cuda_buf(&mut ws.shared_out, alloc_batch * h * 2)?;
                ensure_cuda_buf(&mut ws.inj_buf, alloc_batch * hc * 4)?;
                ensure_cuda_buf(&mut ws.sample_hidden, alloc_batch * h * 2)?;
                ensure_cuda_buf(&mut ws.phase_arena, alloc_phase_cap)?;
                let rope_bytes = alloc_batch * (cfg.rotary_dim() / 2) * 4;
                ensure_cuda_buf(&mut ws.rope_cos, rope_bytes)?;
                ensure_cuda_buf(&mut ws.rope_sin, rope_bytes)?;
                ensure_cuda_buf(&mut ws.shared_token_indices, alloc_batch * alloc_sparse_stride * 4)?;
                ensure_cuda_buf(&mut ws.shared_num_selected, alloc_batch * 4)?;
                ensure_cuda_buf(&mut ws.meta_dev_staging, alloc_meta_bytes)?;
                ensure_pinned_buf(&mut ws.meta_host_staging, alloc_meta_bytes)?;
                let meta_base = ws.meta_dev_staging.ptr;
                let host_base = ws.meta_host_staging.as_slice().as_ptr() as u64;
                let blk_bytes = bucket_batch * bucket.bucket_max_blocks * 4;
                let mut blk_cache = std::mem::take(&mut ws.block_table_cache);
                let block_delta = {
                    let host = ws.meta_host_staging.as_mut_slice();
                    let blk_region = &mut host[blk_off..blk_off + blk_bytes];
                    blk_cache.sync(
                        MtpBlockTableLayout {
                            rows: bucket_batch,
                            max_blocks: bucket.bucket_max_blocks,
                            dev_base: meta_base,
                            host_base,
                        },
                        block_tables_per_seq,
                        blk_region,
                    )
                };
                ws.block_table_cache = blk_cache;
                ensure_cuda_buf(&mut ws.draft_ids, alloc_draft_ids_bytes)?;
                ensure_pinned_buf(&mut ws.draft_ids_host, alloc_draft_ids_bytes)?;
                // Pre-allocate candidate + logits buffers upfront at tier size & `k_max` so
                // switching greedy <-> stochastic or stepping adaptive `K` never evicts graphs.
                let cands_bytes = k_max * alloc_batch * MTP_MAX_CANDS * 4;
                ensure_cuda_buf(&mut ws.draft_cand_ids, cands_bytes)?;
                ensure_cuda_buf(&mut ws.draft_cand_probs, cands_bytes)?;
                ensure_cuda_buf(&mut ws.draft_cand_lens, alloc_draft_ids_bytes)?;
                ensure_cuda_buf(&mut ws.lm_head_argmax_ws, 65536)?;
                ensure_cuda_buf(&mut ws.lm_head_logits, alloc_batch * draft_logits_vocab * 4)?;

                // Populate pinned metadata staging buffer. Every non-block-table field is
                // overwritten below and block-table rows are maintained incrementally by
                // MtpBlockTableCache, so no full-region memset is needed.
                let host = ws.meta_host_staging.as_mut_slice();
                for r in 0..bucket_batch {
                    let is_real = r < batch;
                    let anchor = if is_real { anchor_ids[r] } else { 0 };
                    let sid = if is_real { slot_ids[r] } else { scratch_slot };
                    let sid_i32 = if is_real { slot_ids[r] } else { -1i32 };
                    let a_p = anchor_off + r * 4;
                    host[a_p..a_p + 4].copy_from_slice(&anchor.to_le_bytes());
                    let s64_p = sid_i64_off + r * 8;
                    host[s64_p..s64_p + 8].copy_from_slice(&(sid as i64).to_le_bytes());
                    let s32_p = sid_i32_off + r * 4;
                    host[s32_p..s32_p + 4].copy_from_slice(&sid_i32.to_le_bytes());
                    let req_p = req_idx_off + r * 4;
                    host[req_p..req_p + 4].copy_from_slice(&(r as i32).to_le_bytes());
                    let cu_p = cu_off + r * 4;
                    host[cu_p..cu_p + 4].copy_from_slice(&(r as i32).to_le_bytes());

                    for s in 0..spec_steps {
                        let idx = s * bucket_batch + r;
                        let pos_p = step_pos_off + idx * 4;
                        let sl_p = step_slot_off + idx * 4;
                        let ctx_p = step_ctx_off + idx * 4;
                        let np_p = step_new_pos_off + idx * 4;
                        if is_real {
                            let logical_pos = start_positions[r] - 1 + s as i32;
                            let rope_pos = logical_pos + self.config.pos_offset;
                            let ctx_len = start_positions[r] + s as i32;
                            let lp_u = logical_pos as usize;
                            let blk_idx = lp_u / kv_block_size;
                            let phys_blk =
                                *block_tables_per_seq[r].get(blk_idx).ok_or_else(|| {
                                    format!(
                                        "MTP draft block_table too short for seq {r} pos {lp_u}: blocks={} kv_bs={kv_block_size}",
                                        block_tables_per_seq[r].len()
                                    )
                                })?;
                            let slot = (phys_blk * kv_block_size + (lp_u % kv_block_size)) as i32;
                            host[pos_p..pos_p + 4].copy_from_slice(&rope_pos.to_le_bytes());
                            host[sl_p..sl_p + 4].copy_from_slice(&slot.to_le_bytes());
                            host[ctx_p..ctx_p + 4].copy_from_slice(&ctx_len.to_le_bytes());
                            host[np_p..np_p + 4].copy_from_slice(&logical_pos.to_le_bytes());
                        } else {
                            host[pos_p..pos_p + 4].copy_from_slice(&0i32.to_le_bytes());
                            host[sl_p..sl_p + 4].copy_from_slice(&(-1i32).to_le_bytes());
                            host[ctx_p..ctx_p + 4].copy_from_slice(&1i32.to_le_bytes());
                            host[np_p..np_p + 4].copy_from_slice(&0i32.to_le_bytes());
                        }
                    }

                    let temp = if is_real {
                        sample_inputs.temperatures[r]
                    } else {
                        0.0f32
                    };
                    let tp = if is_real {
                        sample_inputs.top_ps[r]
                    } else {
                        1.0f32
                    };
                    let tk = if is_real {
                        sample_inputs.top_ks[r]
                    } else {
                        -1i32
                    };
                    host[temps_off + r * 4..temps_off + (r + 1) * 4]
                        .copy_from_slice(&temp.to_le_bytes());
                    host[top_ps_off + r * 4..top_ps_off + (r + 1) * 4]
                        .copy_from_slice(&tp.to_le_bytes());
                    host[top_ks_off + r * 4..top_ks_off + (r + 1) * 4]
                        .copy_from_slice(&tk.to_le_bytes());
                    for s in 0..spec_steps {
                        let idx = s * bucket_batch + r;
                        let raw_sup = if is_real {
                            sample_inputs.step_suppress_eos[s][r]
                        } else {
                            -1i32
                        };
                        let sup = match (raw_sup >= 0, self.hot_vocab.as_ref()) {
                            (true, Some(hv)) => hv.map.map_target_to_draft(raw_sup),
                            (true, None) => raw_sup,
                            (false, _) => -1i32,
                        };
                        let u = if is_real {
                            sample_inputs.step_uniforms[s][r]
                        } else {
                            0.5f32
                        };
                        let sp_p = step_suppress_off + idx * 4;
                        let u_p = step_uniforms_off + idx * 4;
                        host[sp_p..sp_p + 4].copy_from_slice(&sup.to_le_bytes());
                        host[u_p..u_p + 4].copy_from_slice(&u.to_le_bytes());
                    }
                }
                let cu_last = cu_off + bucket_batch * 4;
                host[cu_last..cu_last + 4].copy_from_slice(&(bucket_batch as i32).to_le_bytes());

                let host_src = &ws.meta_host_staging;
                h2d_pinned_range(
                    rt,
                    meta_base,
                    host_src,
                    0,
                    blk_off,
                    stream,
                    "mtp draft meta prefix H2D",
                )?;
                if block_delta.invalidated {
                    h2d_pinned_range(
                        rt,
                        meta_base + blk_off as u64,
                        host_src,
                        blk_off,
                        blk_bytes,
                        stream,
                        "mtp draft block_tables full H2D",
                    )?;
                } else {
                    for (row, lo, hi) in block_delta.updates.iter().copied() {
                        if hi <= lo {
                            continue;
                        }
                        let col_off = row * bucket.bucket_max_blocks + lo;
                        let byte_off = blk_off + col_off * 4;
                        let len = (hi - lo) * 4;
                        h2d_pinned_range(
                            rt,
                            meta_base + byte_off as u64,
                            host_src,
                            byte_off,
                            len,
                            stream,
                            "mtp draft block_tables delta H2D",
                        )?;
                    }
                }
                let suffix_off = blk_off + blk_bytes;
                let suffix_len = total_meta_bytes.saturating_sub(suffix_off);
                h2d_pinned_range(
                    rt,
                    meta_base + suffix_off as u64,
                    host_src,
                    suffix_off,
                    suffix_len,
                    stream,
                    "mtp draft meta suffix H2D",
                )?;

                (
                    ws.e_buf.ptr,
                    ws.h_in.ptr,
                    ws.e_norm.ptr,
                    ws.h_norm.ptr,
                    ws.e_proj.ptr,
                    ws.h_proj.ptr,
                    ws.hidden_hc.ptr,
                    ws.x_norm.ptr,
                    ws.sub_in.ptr,
                    ws.sub_out.ptr,
                    ws.shared_out.ptr,
                    ws.inj_buf.ptr,
                    ws.sample_hidden.ptr,
                    ws.phase_arena.ptr,
                    ws.rope_cos.ptr,
                    ws.rope_sin.ptr,
                    ws.shared_token_indices.ptr,
                    ws.shared_num_selected.ptr,
                    ws.meta_dev_staging.ptr,
                    ws.draft_ids.ptr,
                    // Always surface the stable pre-allocated candidate buffers so `VerifyGraphPtrSnapshot`
                    // never invalidates cached target-verify graphs across greedy <-> stochastic switches.
                    ws.draft_cand_ids.ptr,
                    ws.draft_cand_probs.ptr,
                    ws.draft_cand_lens.ptr,
                    ws.lm_head_argmax_ws.ptr,
                    ws.lm_head_argmax_ws.byte_len,
                    ws.lm_head_logits.ptr,
                )
            };

            let use_shared_stream = verify_graph_shared_stream_enabled()
                && !ctx.has_green_ctx
                && rt.cuda_stream_wait_event.is_some();

            let args = MtpDraftLaunchArgs {
                bucket_batch,
                spec_steps,
                bucket,
                sparse_stride,
                stochastic_draft,
                use_shared_stream,
                qsa_ptrs,
                kv_total_blocks,
                tail_state_ptr,
                tail_len_ptr,
                qsa_decode_ws_bytes,
                moe_ws_bytes,
                phase_cap,
                e_buf_ptr,
                h_in_ptr,
                e_norm_ptr,
                h_norm_ptr,
                e_proj_ptr,
                h_proj_ptr,
                hidden_hc_ptr,
                x_norm_ptr,
                sub_in_ptr,
                sub_out_ptr,
                shared_out_ptr,
                inj_buf_ptr,
                sample_hidden_ptr,
                phase_ptr,
                rope_cos_ptr,
                rope_sin_ptr,
                shared_token_indices_ptr,
                shared_num_selected_ptr,
                anchor_ids_ptr: meta_base + anchor_off as u64,
                state_ids_i64_ptr: meta_base + sid_i64_off as u64,
                state_ids_i32_ptr: meta_base + sid_i32_off as u64,
                cu_seqlens_ptr: meta_base + cu_off as u64,
                req_indices_ptr: meta_base + req_idx_off as u64,
                step_positions_ptr: meta_base + step_pos_off as u64,
                step_slots_ptr: meta_base + step_slot_off as u64,
                step_ctx_lens_ptr: meta_base + step_ctx_off as u64,
                step_new_positions_ptr: meta_base + step_new_pos_off as u64,
                block_tables_ptr: meta_base + blk_off as u64,
                temps_ptr: meta_base + temps_off as u64,
                top_ps_ptr: meta_base + top_ps_off as u64,
                top_ks_ptr: meta_base + top_ks_off as u64,
                step_suppress_eos_ptr: meta_base + step_suppress_off as u64,
                step_uniforms_ptr: meta_base + step_uniforms_off as u64,
                draft_ids_ptr,
                draft_cand_ids_ptr,
                draft_cand_probs_ptr,
                draft_cand_lens_ptr,
                lm_head_argmax_ws_ptr,
                lm_head_argmax_ws_bytes,
                lm_head_logits_ptr,
            };

            let allow_graph = self.config.draft_cuda_graph
                && !self.draft_graphs.borrow().disabled
                && !matches!(
                    self.weights.moe.experts,
                    DeviceMoeExpertWeights::HostFp8 { .. } | DeviceMoeExpertWeights::HostNvfp4 { .. }
                );

            if allow_graph {
                use std::hash::{Hash, Hasher};
                let hash_u64s = |vals: &[u64]| -> u64 {
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    vals.hash(&mut h);
                    h.finish()
                };
                let ptr_snapshot = MtpDraftPtrSnapshot {
                    slot_last_hidden: self.slot_last_hidden.ptr,
                    qsa_k: qsa_ptrs.k_ptr,
                    qsa_v: qsa_ptrs.v_ptr,
                    qsa_idx_k: qsa_ptrs.idx_k_ptr,
                    qsa_tail: tail_state_ptr,
                    qsa_tail_len: tail_len_ptr,
                    kv_total_blocks,
                    ws_core: hash_u64s(&[
                        e_buf_ptr,
                        h_in_ptr,
                        e_norm_ptr,
                        h_norm_ptr,
                        e_proj_ptr,
                        h_proj_ptr,
                        hidden_hc_ptr,
                        x_norm_ptr,
                        sub_in_ptr,
                        sub_out_ptr,
                        shared_out_ptr,
                        inj_buf_ptr,
                        sample_hidden_ptr,
                        rope_cos_ptr,
                        rope_sin_ptr,
                        shared_token_indices_ptr,
                        shared_num_selected_ptr,
                    ]),
                    ws_phase_arena: phase_ptr,
                    ws_meta: meta_base,
                    ws_draft: hash_u64s(&[
                        draft_ids_ptr,
                        draft_cand_ids_ptr,
                        draft_cand_probs_ptr,
                        draft_cand_lens_ptr,
                    ]),
                    ws_lm_head: hash_u64s(&[lm_head_argmax_ws_ptr, lm_head_logits_ptr]),
                    fp8_dequant_scratch: if !ctx.fp8_nt_prefill_supported
                        || !ctx.nvfp4_nt_prefill_supported
                    {
                        ctx.fp8_dequant_scratch.borrow().ptr
                    } else {
                        0
                    },
                };

                let key = MtpDraftGraphKey {
                    bucket_batch,
                    bucket,
                    spec_steps,
                    stochastic_draft,
                    use_shared_stream,
                };

                let (cached_exec, is_warmed) = {
                    let mut cache = self.draft_graphs.borrow_mut();
                    if let Some(prev) = cache.ptr_snapshot {
                        if prev != ptr_snapshot {
                            cache.destroy_execs(Some(stream));
                            cache.ptr_snapshot = Some(ptr_snapshot);
                        }
                    } else {
                        cache.ptr_snapshot = Some(ptr_snapshot);
                    }
                    (cache.execs.get(&key).copied(), cache.warmed.contains(&key))
                };

                if let Some(exec_u64) = cached_exec {
                    let rc = unsafe { (rt.cuda_graph_launch)(exec_u64 as CudaGraphExecT, stream) };
                    if let Err(err) = rt.check(rc, "cudaGraphLaunch(mtp draft)") {
                        eprintln!(
                            "[qwen4-mtp] draft CUDA graph replay failed ({err}); falling back to eager"
                        );
                        {
                            let mut cache = self.draft_graphs.borrow_mut();
                            cache.destroy_execs(Some(stream));
                            cache.disabled = true;
                        }
                        self.launch_draft_graph_kernels(ctx, &args, stream)?;
                    } else {
                        self.draft_graphs.borrow_mut().replays += 1;
                    }
                } else if is_warmed {
                    let rc = unsafe {
                        (rt.cuda_stream_begin_capture)(stream, CUDA_STREAM_CAPTURE_MODE_RELAXED)
                    };
                    if let Err(err) = rt.check(rc, "cudaStreamBeginCapture(mtp draft)") {
                        eprintln!(
                            "[qwen4-mtp] draft CUDA graph begin_capture failed ({err}); falling back to eager"
                        );
                        self.draft_graphs.borrow_mut().disabled = true;
                        self.launch_draft_graph_kernels(ctx, &args, stream)?;
                    } else {
                        let kernels_res = self.launch_draft_graph_kernels(ctx, &args, stream);
                        let mut graph: CudaGraphT = std::ptr::null_mut();
                        let end_rc = unsafe { (rt.cuda_stream_end_capture)(stream, &mut graph) };
                        let mut captured_exec: Option<u64> = None;
                        if kernels_res.is_ok()
                            && rt
                                .check(end_rc, "cudaStreamEndCapture(mtp draft)")
                                .is_ok()
                            && !graph.is_null()
                        {
                            let mut exec: CudaGraphExecT = std::ptr::null_mut();
                            let inst_rc =
                                unsafe { (rt.cuda_graph_instantiate)(&mut exec, graph, 0) };
                            if rt
                                .check(inst_rc, "cudaGraphInstantiate(mtp draft)")
                                .is_ok()
                                && !exec.is_null()
                            {
                                let launch_rc = unsafe { (rt.cuda_graph_launch)(exec, stream) };
                                if rt
                                    .check(launch_rc, "cudaGraphLaunch(mtp draft, captured)")
                                    .is_ok()
                                {
                                    captured_exec = Some(exec as u64);
                                } else {
                                    let _ = unsafe { (rt.cuda_graph_exec_destroy)(exec) };
                                }
                            }
                        }
                        if !graph.is_null() {
                            let _ = unsafe { (rt.cuda_graph_destroy)(graph) };
                        }
                        if let Some(exec_u64) = captured_exec {
                            let total_cached = {
                                let mut cache = self.draft_graphs.borrow_mut();
                                cache.execs.insert(key, exec_u64);
                                cache.captures += 1;
                                cache.execs.len()
                            };
                            eprintln!(
                                "[qwen4-mtp] captured draft CUDA graph: bucket={bucket_batch} K={spec_steps} mode={} stochastic={} bucket_ctx={} (cached={total_cached})",
                                if bucket.sparse { "sparse" } else { "dense" },
                                stochastic_draft,
                                bucket.bucket_max_ctx,
                            );
                        } else {
                            eprintln!(
                                "[qwen4-mtp] draft CUDA graph capture failed (kernels={:?}, end_rc={end_rc}); disabling draft graphs and running eager",
                                kernels_res.err()
                            );
                            self.draft_graphs.borrow_mut().disabled = true;
                            self.launch_draft_graph_kernels(ctx, &args, stream)?;
                        }
                    }
                } else {
                    self.launch_draft_graph_kernels(ctx, &args, stream)?;
                    self.draft_graphs.borrow_mut().warmed.insert(key);
                }
            } else {
                self.launch_draft_graph_kernels(ctx, &args, stream)?;
            }

            // Copy ONLY tiny step-major `draft_ids [K, bucket_batch]` (<= 1 KiB) D2H + sync.
            {
                let mut cache = self.draft_graphs.borrow_mut();
                let rc = unsafe {
                    (rt.cuda_memcpy_async)(
                        cache.ws.draft_ids_host.as_mut_slice().as_mut_ptr() as *mut c_void,
                        draft_ids_ptr as *const c_void,
                        draft_ids_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    )
                };
                rt.check(rc, "cudaMemcpyAsync(mtp draft_ids D2H)")?;
            }
            let sync_rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
            rt.check(sync_rc, "cudaStreamSynchronize(mtp draft_ids)")?;

            let drafts: Vec<Vec<i32>> = {
                let cache = self.draft_graphs.borrow();
                let raw = &cache.ws.draft_ids_host.as_slice()[..draft_ids_bytes];
                let mut out = vec![vec![0i32; spec_steps]; batch];
                for s in 0..spec_steps {
                    for r in 0..batch {
                        let off = (s * bucket_batch + r) * 4;
                        out[r][s] = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                    }
                }
                out
            };

            Ok(MtpDraftOutput {
                drafts,
                draft_ids_ptr,
                draft_cand_ids_ptr,
                draft_cand_probs_ptr,
                draft_cand_lens_ptr,
                batch_stride: bucket_batch,
                used_stochastic_draft: stochastic_draft,
            })
        }

        /// Copy step-major draft candidate tensors to host for the rare `*out_overflow != 0` CPU
        /// rejection-sampling fallback.
        pub fn read_draft_cands_to_host(
            &self,
            out: &MtpDraftOutput,
            batch: usize,
            stream: CudaStreamT,
        ) -> Result<Vec<Vec<Vec<(i32, f32)>>>, String> {
            let spec_steps = self.config.spec_steps;
            if !out.used_stochastic_draft
                || out.draft_cand_ids_ptr == 0
                || out.draft_cand_probs_ptr == 0
                || out.draft_cand_lens_ptr == 0
            {
                return Ok(vec![vec![Vec::new(); spec_steps]; batch]);
            }
            let stride = out.batch_stride;
            let total_rows = spec_steps * stride;
            let mut lens = vec![0i32; total_rows];
            let mut ids = vec![0i32; total_rows * MTP_MAX_CANDS];
            let mut probs = vec![0.0f32; total_rows * MTP_MAX_CANDS];
            let rt = CudaRuntimeApi::load()?;
            unsafe {
                rt.check(
                    (rt.cuda_memcpy_async)(
                        lens.as_mut_ptr() as *mut c_void,
                        out.draft_cand_lens_ptr as *const c_void,
                        total_rows * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "mtp overflow D2H draft_cand_lens",
                )?;
                rt.check(
                    (rt.cuda_memcpy_async)(
                        ids.as_mut_ptr() as *mut c_void,
                        out.draft_cand_ids_ptr as *const c_void,
                        ids.len() * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "mtp overflow D2H draft_cand_ids",
                )?;
                rt.check(
                    (rt.cuda_memcpy_async)(
                        probs.as_mut_ptr() as *mut c_void,
                        out.draft_cand_probs_ptr as *const c_void,
                        probs.len() * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "mtp overflow D2H draft_cand_probs",
                )?;
                rt.check(
                    (rt.cuda_stream_synchronize)(stream),
                    "mtp overflow sync draft_cands",
                )?;
            }
            let mut per_seq = vec![vec![Vec::new(); spec_steps]; batch];
            for s in 0..spec_steps {
                for r in 0..batch {
                    let row = s * stride + r;
                    let len = (lens[row].max(0) as usize).min(MTP_MAX_CANDS);
                    let base = row * MTP_MAX_CANDS;
                    let mut v = Vec::with_capacity(len);
                    for c in 0..len {
                        v.push((ids[base + c], probs[base + c]));
                    }
                    per_seq[r][s] = v;
                }
            }
            Ok(per_seq)
        }
    }
}

#[cfg(feature = "cuda")]
pub(in crate::model_executor::models::qwen4) use cuda_impl::{
    MtpCudaDrafter, MtpDraftOutput, MtpDraftSampleInputs, MtpKvPairSpan,
};

// ============================================================================
// Unit Tests (CPU-only & CUDA)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_graph_buckets_and_alloc_tiers_cover_c1_through_c64() {
        assert_eq!(mtp_graph_bucket(0), None);
        assert_eq!(mtp_graph_bucket(1), Some(1));
        assert_eq!(mtp_graph_bucket(2), Some(2));
        assert_eq!(mtp_graph_bucket(3), Some(4));
        assert_eq!(mtp_graph_bucket(4), Some(4));
        assert_eq!(mtp_graph_bucket(5), Some(8));
        assert_eq!(mtp_graph_bucket(8), Some(8));
        assert_eq!(mtp_graph_bucket(9), Some(16));
        assert_eq!(mtp_graph_bucket(16), Some(16));
        assert_eq!(mtp_graph_bucket(17), Some(24));
        assert_eq!(mtp_graph_bucket(25), Some(32));
        assert_eq!(mtp_graph_bucket(33), Some(48));
        assert_eq!(mtp_graph_bucket(49), Some(64));
        assert_eq!(mtp_graph_bucket(64), Some(64));
        assert_eq!(mtp_graph_bucket(65), Some(96));
        assert_eq!(mtp_graph_bucket(96), Some(96));
        assert_eq!(mtp_graph_bucket(97), Some(128));
        assert_eq!(mtp_graph_bucket(128), Some(128));
        assert_eq!(mtp_graph_bucket(129), None);

        // Tiered pre-sizing keeps agentic c<=4 at tier 4 even when max_num_seqs=64.
        assert_eq!(mtp_alloc_tier_batch(1, 64), 4);
        assert_eq!(mtp_alloc_tier_batch(4, 64), 4);
        assert_eq!(mtp_alloc_tier_batch(5, 64), 16);
        assert_eq!(mtp_alloc_tier_batch(16, 64), 16);
        assert_eq!(mtp_alloc_tier_batch(17, 64), 64);
        assert_eq!(mtp_alloc_tier_batch(64, 64), 64);
        assert_eq!(mtp_alloc_tier_batch(2, 2), 2);
    }

    #[test]
    fn mtp_sparse_stride_leaves_headroom_for_self_index_appends() {
        assert_eq!(mtp_sparse_stride(2048, 4, 2), 2056);
        assert!(mtp_sparse_stride(2048, 4, 4) >= 2048 + 3 + 4);
        assert_eq!(mtp_sparse_stride(2048, 4, 4) % 8, 0);
    }

    #[test]
    fn has_native_mtp_tensors_detects_all_prefix_conventions() {
        let mut s = HashSet::new();
        assert!(!has_native_mtp_tensors(&s));
        s.insert("layers.0.self_attn.q_proj.weight".to_string());
        assert!(!has_native_mtp_tensors(&s));
        s.insert("mtp.layers.0.self_attn.q_proj.weight".to_string());
        assert!(has_native_mtp_tensors(&s));

        let mut s2 = HashSet::new();
        s2.insert("model.language_model.mtp.pre_fc_norm_embedding.weight".to_string());
        assert!(has_native_mtp_tensors(&s2));
    }

    #[test]
    fn clamp_mtp_accepted_and_bonus_enforces_max_tokens_eos_min_tokens_and_think_budget() {
        // 1. max_tokens truncation with 2 accepted drafts -> never overshoots.
        let mut sp = SamplingParams::new();
        sp.max_tokens = 10;
        sp.ignore_eos = true;
        let existing = vec![1i32; 8]; // 8 emitted so far; room for 2 more (indices 8, 9).
        let (a, b) = clamp_mtp_accepted_and_bonus(2, 99, &[11, 22], &sp, &existing, 100, 2, 4096);
        assert_eq!((a, b), (1, 22)); // emits [11, 22] => total 10 tokens exact!

        // Room for only 1 more token.
        let existing9 = vec![1i32; 9];
        let (a, b) = clamp_mtp_accepted_and_bonus(2, 99, &[11, 22], &sp, &existing9, 100, 2, 4096);
        assert_eq!((a, b), (0, 11)); // emits [11] => total 10 tokens exact!

        // 2. EOS stops early unless ignore_eos or below min_tokens.
        sp.max_tokens = 64;
        sp.ignore_eos = false;
        sp.min_tokens = 0;
        let (a, b) = clamp_mtp_accepted_and_bonus(2, 99, &[2, 22], &sp, &[], 10, 2, 4096);
        assert_eq!((a, b), (0, 2)); // stops immediately on draft 0 == EOS

        sp.min_tokens = 2;
        let (a, b) = clamp_mtp_accepted_and_bonus(2, 99, &[2, 22], &sp, &[], 10, 2, 4096);
        assert_eq!((a, b), (2, 99)); // below min_tokens: does not stop early

        // 3. think_budget forces close_think_token_id at exact boundary.
        sp.min_tokens = 0;
        sp.think_budget_tokens = Some(5);
        sp.close_think_token_id = Some(777);
        let existing4 = vec![10, 11, 12, 13];
        let (a, b) =
            clamp_mtp_accepted_and_bonus(2, 99, &[14, 15], &sp, &existing4, 20, 2, 4096);
        assert_eq!((a, b), (1, 777)); // k=0 (out_len 4) emits 14; k=1 (out_len 5 == budget) forces 777!
    }

    #[test]
    fn cpu_rejection_verify_exact_greedy_and_lossless_case_a_case_b() {
        // Greedy exact match + mismatch.
        let logits = vec![
            0.1, 5.0, 0.2, 0.3, // pos 0 -> argmax 1
            0.1, 0.2, 9.0, 0.3, // pos 1 -> argmax 2
            0.1, 0.2, 0.3, 7.0, // pos 2 -> argmax 3
        ];
        assert_eq!(
            cpu_rejection_verify_seq(
                &logits,
                4,
                &[1, 2],
                None,
                0.0,
                1.0,
                -1,
                -1,
                0,
                &[0.5, 0.5],
                &[0.5, 0.5, 0.5],
            ),
            (2, 3)
        );
        assert_eq!(
            cpu_rejection_verify_seq(
                &logits,
                4,
                &[1, 0],
                None,
                0.0,
                1.0,
                -1,
                -1,
                0,
                &[0.5, 0.5],
                &[0.5, 0.5, 0.5],
            ),
            (1, 2)
        );

        // Lossless marginal distribution check for Case B stochastic rejection sampling:
        // Given target p = [0.5, 0.3, 0.2] and arbitrary draft q = [0.2, 0.5, 0.3],
        // integrating P(emit v) = sum_d q(d) * [1(d=v)*min(1, p(d)/q(d)) + (1 - min(1, p(d)/q(d))) * r_d(v)]
        // MUST recover exact target p(v) for every token v!
        let p = [0.5f32, 0.3, 0.2];
        let q = [0.2f32, 0.5, 0.3];
        let logits_1: Vec<f32> = p
            .iter()
            .map(|&x| x.ln())
            .chain(p.iter().map(|&x| x.ln()))
            .collect();
        let q_cands = vec![vec![(0, q[0]), (1, q[1]), (2, q[2])]];

        let n_grid = 200usize;
        let mut marginal = [0.0f64; 3];
        for d in 0..3 {
            let weight = (q[d] as f64) / ((n_grid * n_grid) as f64);
            for ia in 0..n_grid {
                let ua = (ia as f32 + 0.5) / n_grid as f32;
                for ib in 0..n_grid {
                    let ub = (ib as f32 + 0.5) / n_grid as f32;
                    let (acc, bonus) = cpu_rejection_verify_seq(
                        &logits_1,
                        3,
                        &[d as i32],
                        Some(&q_cands),
                        1.0,
                        1.0,
                        3,
                        -1,
                        0,
                        &[ua],
                        &[ub, 0.5],
                    );
                    let emitted_first = if acc == 1 { d } else { bonus as usize };
                    marginal[emitted_first] += weight;
                }
            }
        }
        for v in 0..3 {
            assert!(
                (marginal[v] - p[v] as f64).abs() < 0.01,
                "token {v}: marginal={} != target p={}",
                marginal[v],
                p[v]
            );
        }

        // SAMPLING_EPS (1e-5) clamped greedy temperature must behave identically to T=0.0.
        assert_eq!(
            cpu_rejection_verify_seq(
                &logits,
                4,
                &[1, 2],
                None,
                crate::sampling_params::SAMPLING_EPS as f32,
                1.0,
                -1,
                -1,
                0,
                &[0.5, 0.5],
                &[0.5, 0.5, 0.5],
            ),
            (2, 3)
        );
    }

    #[test]
    fn mtp_stats_record_timing_formats_breakdown() {
        let mut st = MtpStats::default();
        st.record_step(&[2, 1], 2);
        st.record_timing(1200, 150, 5100, 100, 200, 6750, false);
        let line = st.format_timing(2, 2, false, VerifySampleMode::GreedyFused);
        assert!(line.contains("[qwen4-mtp-timing]"));
        assert!(line.contains("batch=2 K=2 mode=dense sample=GreedyFused"));
        assert!(line.contains("ov=0"));
        assert!(line.contains("draft=1.200ms"));
        assert!(line.contains("verify=5.100ms"));
        assert!(line.contains("total=6.750ms"));
    }

    #[test]
    fn mtp_adaptive_k_steps_down_bypasses_probes_and_recovers() {
        let mut disabled = MtpAdaptiveKController::new(2, false);
        for _ in 0..10 {
            disabled.record_step(2, 0, 1);
            assert_eq!(disabled.current_k(), 2);
        }

        let mut ctrl = MtpAdaptiveKController::new(2, true);
        assert_eq!(ctrl.current_k(), 2);
        // Sustained 0% acceptance drives EMA < 0.20 -> K drops 2 -> 1.
        for _ in 0..8 {
            let k = ctrl.current_k();
            ctrl.record_step(k, 0, 1);
        }
        assert_eq!(ctrl.current_k(), 1);
        // Continued 0% acceptance drives EMA < 0.10 for 4 steps -> bypass K = 0.
        for _ in 0..10 {
            let k = ctrl.current_k();
            if k == 0 {
                break;
            }
            ctrl.record_step(k, 0, 1);
        }
        assert_eq!(ctrl.current_k(), 0);
        // 16 bypassed steps trigger a K = 1 probe step.
        for _ in 0..16 {
            assert_eq!(ctrl.current_k(), 0);
            ctrl.record_step(0, 0, 1);
        }
        assert_eq!(ctrl.current_k(), 1);
        // Successful probe re-engages K = 1; sustained high acceptance steps back up to K = 2.
        ctrl.record_step(1, 1, 1);
        assert_eq!(ctrl.current_k(), 1);
        for _ in 0..12 {
            let k = ctrl.current_k();
            ctrl.record_step(k, k, 1);
        }
        assert_eq!(ctrl.current_k(), 2);
    }

    #[test]
    fn draft_vocab_map_roundtrips_qd2t_binary_and_json_and_maps_eos() {
        let ids: Vec<i32> = (0..256).map(|i| i * 3 + 1).collect();
        let map = DraftVocabMap::new(ids.clone(), 248_320).unwrap();
        let bytes = map.to_bin_bytes();
        assert_eq!(bytes.len(), 16 + 256 * 4);
        assert_eq!(&bytes[0..4], b"QD2T");
        let parsed = DraftVocabMap::from_bin_bytes(&bytes, 248_320).unwrap();
        assert_eq!(parsed, map);
        assert_eq!(parsed.map_target_to_draft(1), 0);
        assert_eq!(parsed.map_target_to_draft(7), 2);
        assert_eq!(parsed.map_target_to_draft(2), -1);
        assert_eq!(parsed.map_target_to_draft(-1), -1);
        assert!(DraftVocabMap::from_bin_bytes(&bytes, 1000).is_err());
        assert!(DraftVocabMap::new(vec![10, 10], 100).is_err());
        assert!(DraftVocabMap::new(vec![10, 5], 100).is_err());
    }

    #[test]
    fn mtp_block_table_cache_uploads_only_changed_spans_and_resets_on_layout_change() {
        let layout = |dev_base: u64, host_base: u64| MtpBlockTableLayout {
            rows: 4,
            max_blocks: 8,
            dev_base,
            host_base,
        };
        let words = |host: &[u8]| -> Vec<i32> {
            host.chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let mut cache = MtpBlockTableCache::new();
        let mut host = vec![0x5au8; 4 * 8 * 4];
        let mut device = vec![0x1111_i32; 4 * 8];
        let apply = |device: &mut [i32], delta: &MtpBlockTableDelta, host: &[u8]| {
            let host = words(host);
            if delta.invalidated {
                device.copy_from_slice(&host[..device.len()]);
            } else {
                for &(row, lo, hi) in &delta.updates {
                    let base = row * 8;
                    device[base + lo..base + hi].copy_from_slice(&host[base + lo..base + hi]);
                }
            }
        };
        let check = |host: &[u8], device: &[i32], expected: &[i32]| {
            assert_eq!(words(host), expected);
            assert_eq!(device, expected);
        };

        let r0 = vec![10usize, 11, 12];
        let r1 = vec![20usize];
        let active: Vec<&[usize]> = vec![&r0, &r1];
        let d = cache.sync(layout(1000, 2000), &active, &mut host);
        assert!(d.invalidated);
        assert!(d.updates.is_empty());
        apply(&mut device, &d, &host);
        let mut expected = vec![0i32; 32];
        expected[0..3].copy_from_slice(&[10, 11, 12]);
        expected[8] = 20;
        check(&host, &device, &expected);

        // No changes -> zero H2D updates.
        let d = cache.sync(layout(1000, 2000), &active, &mut host);
        assert!(!d.invalidated);
        assert!(d.updates.is_empty());
        apply(&mut device, &d, &host);
        check(&host, &device, &expected);

        // Appending one block only uploads the new column.
        let r0b = vec![10usize, 11, 12, 13];
        let active_b: Vec<&[usize]> = vec![&r0b, &r1];
        let d = cache.sync(layout(1000, 2000), &active_b, &mut host);
        assert!(!d.invalidated);
        assert_eq!(d.updates, vec![(0, 3, 4)]);
        apply(&mut device, &d, &host);
        expected[3] = 13;
        check(&host, &device, &expected);

        // Replacing a block in the middle uploads only the changed span.
        let r1b = vec![20usize, 21, 22];
        let active_c: Vec<&[usize]> = vec![&r0b, &r1b];
        let d = cache.sync(layout(1000, 2000), &active_c, &mut host);
        assert!(!d.invalidated);
        assert_eq!(d.updates, vec![(1, 1, 3)]);
        apply(&mut device, &d, &host);
        expected[9] = 21;
        expected[10] = 22;
        check(&host, &device, &expected);

        // Shrinking a row zeroes its stale tail (used by block reclaim/prefix rollback).
        let r1c = vec![20usize];
        let active_d: Vec<&[usize]> = vec![&r0b, &r1c];
        let d = cache.sync(layout(1000, 2000), &active_d, &mut host);
        assert_eq!(d.updates, vec![(1, 1, 3)]);
        apply(&mut device, &d, &host);
        expected[9] = 0;
        expected[10] = 0;
        check(&host, &device, &expected);

        // Dropping a row from the active batch zeroes its padded row.
        let active_e: Vec<&[usize]> = vec![&r0b];
        let d = cache.sync(layout(1000, 2000), &active_e, &mut host);
        assert_eq!(d.updates, vec![(1, 0, 1)]);
        apply(&mut device, &d, &host);
        expected[8] = 0;
        check(&host, &device, &expected);

        // Reallocated device/host staging buffer invalidates and re-uploads full table.
        host[5 * 4] ^= 0xff;
        let d = cache.sync(layout(1001, 2000), &active_e, &mut host);
        assert!(d.invalidated);
        apply(&mut device, &d, &host);
        check(&host, &device, &expected);

        host[6 * 4] ^= 0xff;
        let d = cache.sync(layout(1001, 2001), &active_e, &mut host);
        assert!(d.invalidated);
        apply(&mut device, &d, &host);
        check(&host, &device, &expected);
    }

    #[test]
    fn draft_vocab_attach_falls_back_on_missing_malformed_or_mismatched_files() {
        let missing = std::env::temp_dir().join(format!(
            "dragha_engine_missing_draft_vocab_{}.bin",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&missing);
        match load_draft_vocab_for_attach(&missing, 1000) {
            DraftVocabLoadOutcome::Fallback(reason) => {
                assert!(reason.contains("failed to read"), "unexpected reason: {reason}")
            }
            other => panic!("missing path must fall back, got {other:?}"),
        }

        let malformed = std::env::temp_dir().join(format!(
            "dragha_engine_malformed_draft_vocab_{}.bin",
            std::process::id()
        ));
        std::fs::write(&malformed, b"not a draft vocab").unwrap();
        match load_draft_vocab_for_attach(&malformed, 1000) {
            DraftVocabLoadOutcome::Fallback(_) => {}
            other => panic!("malformed file must fall back, got {other:?}"),
        }
        let _ = std::fs::remove_file(&malformed);

        let map = DraftVocabMap::new(vec![1, 5, 9, 13], 1000).unwrap();
        let bytes = map.to_bin_bytes();
        let valid = std::env::temp_dir().join(format!(
            "dragha_engine_valid_draft_vocab_{}.bin",
            std::process::id()
        ));
        std::fs::write(&valid, &bytes).unwrap();
        assert_eq!(
            load_draft_vocab_for_attach(&valid, 1000),
            DraftVocabLoadOutcome::Ready(map)
        );
        match load_draft_vocab_for_attach(&valid, 2000) {
            DraftVocabLoadOutcome::Fallback(reason) => {
                assert!(reason.contains("mismatch"), "unexpected reason: {reason}")
            }
            other => panic!("target vocab mismatch must fall back, got {other:?}"),
        }
        let _ = std::fs::remove_file(&valid);

        assert!(draft_vocab_attach_error_is_fatal(
            "cudaMalloc failed: out of memory (code 2)"
        ));
        assert!(!draft_vocab_attach_error_is_fatal(
            "invalid QD2T binary magic"
        ));
    }

    #[test]
    fn mtp_alloc_tier_batch_honors_prealloc_max_batch_env() {
        let _guard = crate::environ::environment_test_lock();
        let prev = std::env::var("DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH").ok();
        std::env::remove_var("DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH");
        crate::environ::Envs::refresh_cache();
        assert_eq!(mtp_alloc_tier_batch(1, 64), 4);
        assert_eq!(mtp_alloc_tier_batch(8, 64), 16);

        std::env::set_var("DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH", "true");
        crate::environ::Envs::refresh_cache();
        assert_eq!(mtp_alloc_tier_batch(1, 64), 64);
        assert_eq!(mtp_alloc_tier_batch(1, 32), 32);

        if let Some(v) = prev {
            std::env::set_var("DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH", v);
        } else {
            std::env::remove_var("DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH");
        }
        crate::environ::Envs::refresh_cache();
    }
}
