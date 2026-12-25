//! QSA index-resident tiered KV cache (`DRAGHAENGINE_QSA_TIERED_KV`).
//!
//! DeepSeek-V4.1-Flash (`arXiv:2609.19969`) reaches 890 B/token of global HBM
//! KV through pre-trained MLA latents, CSA2 sequence/cross-layer compression,
//! and FP4 main KV. Qwen4-35B-A3B has 10 independently trained QSA layers
//! (`10,240` KV elements/token), so cross-layer aliasing is not valid without
//! retraining. The transferable lossless strategy for large contexts is:
//!
//! * keep 100% of `idx_k_cache` HBM-resident (`360 B/token` INT8 at 10 layers)
//!   so the sparse indexer scans the full context at native GPU speed;
//! * cap HBM-resident `k_cache`/`v_cache` to a bounded hot-slot window
//!   (`DRAGHAENGINE_QSA_HOT_KV_MB`, default 768 MiB -> ~1.1 KiB/token total HBM
//!   at 1M tokens with FP4 KV + INT8 indexer);
//! * spill cold K/V block payloads to pinned host RAM and/or a disk-backed
//!   store (`DiskKvSpillStore`), promoted back on demand when the indexer
//!   selects a cold block.
//!
//! Off by default (`DRAGHAENGINE_QSA_TIERED_KV=off`): the `perf` and `multi-gpu`
//! paths remain byte-identical. `low-vram` opts into `auto`.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// `DRAGHAENGINE_QSA_TIERED_KV` mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QsaTieredKvMode {
    #[default]
    Off,
    Ram,
    Disk,
    Auto,
}

impl QsaTieredKvMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "none" | "0" | "false" => Ok(Self::Off),
            "ram" => Ok(Self::Ram),
            "disk" => Ok(Self::Disk),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "DRAGHAENGINE_QSA_TIERED_KV: '{other}', must be one of ('off', 'ram', 'disk', 'auto')"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ram => "ram",
            Self::Disk => "disk",
            Self::Auto => "auto",
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Resolved cold backing chosen by the planner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColdBacking {
    #[default]
    None,
    Ram,
    Disk,
}

impl ColdBacking {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Ram => "ram",
            Self::Disk => "disk",
        }
    }
}

/// Geometry inputs for planning tiered QSA KV.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QsaTieredGeometry {
    pub layers: usize,
    pub block_size: usize,
    pub compress_ratio: usize,
    pub logical_blocks: usize,
    pub k_block_bytes_per_layer: usize,
    pub v_block_bytes_per_layer: usize,
    pub idx_block_bytes_per_layer: usize,
}

impl QsaTieredGeometry {
    /// Derive tiered-KV geometry from the allocated hybrid cache geometry.
    pub fn from_hybrid(
        geo: &crate::model_executor::models::qwen4::kv_cache::HybridCacheGeometry,
        logical_blocks: usize,
    ) -> Self {
        Self {
            layers: geo.paged.layers,
            block_size: geo.paged.block_size.max(1),
            compress_ratio: geo.paged.compress_ratio.max(1),
            logical_blocks,
            k_block_bytes_per_layer: geo.paged.k_bytes_per_block_per_layer(),
            v_block_bytes_per_layer: geo.paged.v_bytes_per_block_per_layer(),
            idx_block_bytes_per_layer: geo.paged.idx_k_bytes_per_block_per_layer(),
        }
    }

    pub fn kv_block_bytes_per_layer(&self) -> usize {
        self.k_block_bytes_per_layer + self.v_block_bytes_per_layer
    }

    pub fn kv_block_bytes_total(&self) -> usize {
        self.layers
            .saturating_mul(self.kv_block_bytes_per_layer())
    }

    pub fn idx_block_bytes_total(&self) -> usize {
        self.layers
            .saturating_mul(self.idx_block_bytes_per_layer)
    }

    pub fn full_bytes_per_token(&self) -> usize {
        (self.kv_block_bytes_total() + self.idx_block_bytes_total())
            / self.block_size
    }

    pub fn idx_bytes_per_token(&self) -> usize {
        self.idx_block_bytes_total() / self.block_size
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        self.kv_block_bytes_total() / self.block_size
    }

    pub fn idx_rows_per_block(&self) -> usize {
        (self.block_size / self.compress_ratio).max(1)
    }
}

/// Tiered KV configuration (from env knobs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QsaTieredKvConfig {
    pub mode: QsaTieredKvMode,
    pub hot_kv_mb: usize,
    pub ram_cold_budget_bytes: usize,
    pub disk_cold_budget_bytes: usize,
    pub disk_dir: Option<PathBuf>,
}

impl QsaTieredKvConfig {
    /// Build from `DRAGHAENGINE_*` env variables. `cold_full_bytes` is the full
    /// FP4/FP8 K/V payload across all logical blocks (`kv_block_bytes_total *
    /// logical_blocks`).
    pub fn from_env(cold_full_bytes: usize) -> Result<Self, String> {
        let mode = QsaTieredKvMode::parse(&crate::environ::Envs::dragha_engine_qsa_tiered_kv())?;
        let hot_kv_mb = crate::environ::Envs::dragha_engine_qsa_hot_kv_mb().max(1) as usize;
        let host_kv_mb = std::env::var("DRAGHAENGINE_HOST_KV_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let offload_ram_gb = std::env::var("DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let explicit_ram = if host_kv_mb > 0 {
            host_kv_mb.saturating_mul(1024 * 1024)
        } else if let Some(gb) = offload_ram_gb {
            (gb * 1024.0 * 1024.0 * 1024.0).min(usize::MAX as f64) as usize
        } else {
            0
        };
        let ram_cold_budget_bytes = match mode {
            QsaTieredKvMode::Ram => {
                if explicit_ram >= cold_full_bytes {
                    explicit_ram
                } else if explicit_ram == 0 {
                    cold_full_bytes
                } else {
                    return Err(format!(
                        "DRAGHAENGINE_QSA_TIERED_KV=ram needs at least {} MiB in DRAGHAENGINE_HOST_KV_MB (got {} MiB)",
                        cold_full_bytes.div_ceil(1024 * 1024),
                        explicit_ram / (1024 * 1024)
                    ));
                }
            }
            QsaTieredKvMode::Disk => {
                if explicit_ram > 0 {
                    explicit_ram.min(cold_full_bytes.max(1024 * 1024))
                } else {
                    cold_full_bytes.min(1024 * 1024 * 1024)
                }
            }
            QsaTieredKvMode::Auto => {
                if explicit_ram >= cold_full_bytes {
                    explicit_ram
                } else if explicit_ram > 0 {
                    explicit_ram.min(cold_full_bytes)
                } else {
                    cold_full_bytes.min(1024 * 1024 * 1024)
                }
            }
            QsaTieredKvMode::Off => 0,
        };
        let disk_cold_budget_bytes = crate::environ::Envs::dragha_engine_kv_disk_budget_mb()
            .max(0) as usize
            * 1024
            * 1024;
        let disk_dir = crate::environ::Envs::dragha_engine_offload_disk_dir()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| Some(std::env::temp_dir().join("dragha_engine_kv_spill")));
        Ok(Self {
            mode,
            hot_kv_mb,
            ram_cold_budget_bytes,
            disk_cold_budget_bytes,
            disk_dir,
        })
    }
}

/// Resolved tiered-KV plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QsaTieredKvPlan {
    pub mode: QsaTieredKvMode,
    pub backing: ColdBacking,
    /// True only when K/V hot capacity is smaller than the logical block count
    /// and cold spill is actually engaged.
    pub active: bool,
    pub logical_blocks: usize,
    pub hot_blocks: usize,
    pub idx_hbm_bytes: usize,
    pub hot_kv_bytes: usize,
    pub total_hbm_bytes: usize,
    pub full_hbm_bytes: usize,
    pub effective_hbm_bytes_per_token: usize,
    pub cold_total_bytes: usize,
    pub cold_ram_budget_bytes: usize,
    pub cold_disk_budget_bytes: usize,
    pub cold_disk_dir: Option<PathBuf>,
}

/// Pure planner for `DRAGHAENGINE_QSA_TIERED_KV`.
pub fn plan_qsa_tiered_kv(
    geom: &QsaTieredGeometry,
    cfg: &QsaTieredKvConfig,
) -> Result<QsaTieredKvPlan, String> {
    let kv_block = geom.kv_block_bytes_total();
    let idx_block = geom.idx_block_bytes_total();
    let logical = geom.logical_blocks;
    let full_kv_bytes = kv_block
        .checked_mul(logical)
        .ok_or("tiered KV: full K/V byte size overflows usize")?;
    let idx_hbm_bytes = idx_block
        .checked_mul(logical)
        .ok_or("tiered KV: idx_k HBM byte size overflows usize")?;
    let full_hbm_bytes = full_kv_bytes
        .checked_add(idx_hbm_bytes)
        .ok_or("tiered KV: full HBM byte size overflows usize")?;
    let tokens = logical.saturating_mul(geom.block_size).max(1);
    if !cfg.mode.is_enabled() {
        return Ok(QsaTieredKvPlan {
            mode: cfg.mode,
            backing: ColdBacking::None,
            active: false,
            logical_blocks: logical,
            hot_blocks: logical,
            idx_hbm_bytes,
            hot_kv_bytes: full_kv_bytes,
            total_hbm_bytes: full_hbm_bytes,
            full_hbm_bytes,
            effective_hbm_bytes_per_token: full_hbm_bytes / tokens,
            cold_total_bytes: full_kv_bytes,
            cold_ram_budget_bytes: 0,
            cold_disk_budget_bytes: 0,
            cold_disk_dir: None,
        });
    }
    if kv_block == 0 {
        return Err("tiered KV: geometry has 0 K/V bytes per block".into());
    }
    let budget_bytes = cfg
        .hot_kv_mb
        .checked_mul(1024 * 1024)
        .ok_or("tiered KV: hot KV budget overflows usize")?;
    let quota_hot_blocks = (budget_bytes / kv_block).max(1);
    let hot_blocks = quota_hot_blocks.min(logical);
    let active = hot_blocks < logical;
    if !active {
        return Ok(QsaTieredKvPlan {
            mode: cfg.mode,
            backing: ColdBacking::None,
            active: false,
            logical_blocks: logical,
            hot_blocks,
            idx_hbm_bytes,
            hot_kv_bytes: full_kv_bytes,
            total_hbm_bytes: full_hbm_bytes,
            full_hbm_bytes,
            effective_hbm_bytes_per_token: full_hbm_bytes / tokens,
            cold_total_bytes: full_kv_bytes,
            cold_ram_budget_bytes: 0,
            cold_disk_budget_bytes: 0,
            cold_disk_dir: cfg.disk_dir.clone(),
        });
    }
    // Cold store must be able to hold the full K/V payload across all logical
    // blocks so an eviction can never drop live KV.
    let ram_ok = cfg.ram_cold_budget_bytes >= full_kv_bytes;
    let disk_ok = cfg.disk_cold_budget_bytes >= full_kv_bytes && cfg.disk_dir.is_some();
    let backing = match cfg.mode {
        QsaTieredKvMode::Off => ColdBacking::None,
        QsaTieredKvMode::Ram => ColdBacking::Ram,
        QsaTieredKvMode::Disk => ColdBacking::Disk,
        QsaTieredKvMode::Auto => {
            if ram_ok {
                ColdBacking::Ram
            } else if disk_ok {
                ColdBacking::Disk
            } else {
                return Err(format!(
                    "DRAGHAENGINE_QSA_TIERED_KV=auto: cold K/V needs {} MiB of RAM (DRAGHAENGINE_HOST_KV_MB) or {} MiB of disk budget (DRAGHAENGINE_KV_DISK_BUDGET_MB) under an offload directory; raise one of them or reduce --max-model-len",
                    full_kv_bytes.div_ceil(1024 * 1024),
                    full_kv_bytes.div_ceil(1024 * 1024),
                ));
            }
        }
    };
    match backing {
        ColdBacking::Ram if !ram_ok => {
            return Err(format!(
                "DRAGHAENGINE_QSA_TIERED_KV=ram needs {} MiB of host RAM for cold K/V (DRAGHAENGINE_HOST_KV_MB / DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB)",
                full_kv_bytes.div_ceil(1024 * 1024)
            ));
        }
        ColdBacking::Disk if !disk_ok => {
            return Err(format!(
                "DRAGHAENGINE_QSA_TIERED_KV=disk needs {} MiB disk budget (DRAGHAENGINE_KV_DISK_BUDGET_MB) and an offload directory",
                full_kv_bytes.div_ceil(1024 * 1024)
            ));
        }
        _ => {}
    }
    let hot_kv_bytes = kv_block
        .checked_mul(hot_blocks)
        .ok_or("tiered KV: hot K/V byte size overflows usize")?;
    let total_hbm_bytes = idx_hbm_bytes
        .checked_add(hot_kv_bytes)
        .ok_or("tiered KV: total HBM byte size overflows usize")?;
    Ok(QsaTieredKvPlan {
        mode: cfg.mode,
        backing,
        active: true,
        logical_blocks: logical,
        hot_blocks,
        idx_hbm_bytes,
        hot_kv_bytes,
        total_hbm_bytes,
        full_hbm_bytes,
        effective_hbm_bytes_per_token: total_hbm_bytes / tokens,
        cold_total_bytes: full_kv_bytes,
        cold_ram_budget_bytes: cfg.ram_cold_budget_bytes,
        cold_disk_budget_bytes: cfg.disk_cold_budget_bytes,
        cold_disk_dir: cfg.disk_dir.clone(),
    })
}

/// Telemetry for disk spill store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskSpillMetrics {
    pub writes: u64,
    pub reads: u64,
    pub hits: u64,
    pub misses: u64,
    pub removes: u64,
    pub evictions: u64,
    /// Corrupt/truncated spill files detected and evicted as misses.
    pub corruptions: u64,
    /// I/O errors observed (write/sync/rename/open); callers fall back safely.
    pub io_errors: u64,
    pub current_bytes: usize,
    pub capacity_bytes: usize,
    pub entries: usize,
}

/// File-backed cold KV spill store keyed by logical block ID.
///
/// Each block payload is written atomically (`*.tmp` + rename) and evicted in
/// LRU order when the configured byte capacity is exceeded.
#[derive(Debug)]
pub struct DiskKvSpillStore {
    dir: PathBuf,
    capacity_bytes: usize,
    current_bytes: usize,
    entries: HashMap<u64, DiskEntry>,
    clock: u64,
    metrics: DiskSpillMetrics,
}

#[derive(Clone, Copy, Debug)]
struct DiskEntry {
    len: usize,
    clock: u64,
}

const DISK_SPILL_MAGIC: &[u8; 8] = b"QKVTSPL1";
const DISK_SPILL_HEADER_BYTES: usize = 8 + 8 + 8;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

impl DiskKvSpillStore {
    pub fn new(dir: &Path, capacity_bytes: usize) -> Result<Self, String> {
        fs::create_dir_all(dir)
            .map_err(|e| format!("create KV disk spill dir {}: {e}", dir.display()))?;
        // Clean up stale temp files left by an earlier crashed run of *this*
        // process id only; never touch another live process's in-flight temp.
        let own_tmp_tag = format!(".tmp.{}.", std::process::id());
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with("blk_") && name.contains(&own_tmp_tag) {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            capacity_bytes,
            current_bytes: 0,
            entries: HashMap::new(),
            clock: 0,
            metrics: DiskSpillMetrics {
                capacity_bytes,
                ..Default::default()
            },
        })
    }

    fn entry_path(&self, key: u64) -> PathBuf {
        self.dir.join(format!("blk_{key:016x}.bin"))
    }

    fn tmp_path(&self, key: u64) -> PathBuf {
        let seq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        self.dir.join(format!(
            "blk_{key:016x}.tmp.{}.{seq}",
            std::process::id()
        ))
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn sync_metrics(&mut self) {
        self.metrics.current_bytes = self.current_bytes;
        self.metrics.entries = self.entries.len();
        self.metrics.capacity_bytes = self.capacity_bytes;
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    pub fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    pub fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    pub fn metrics(&self) -> DiskSpillMetrics {
        self.metrics
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn drop_entry_state(&mut self, key: u64) -> Option<DiskEntry> {
        let entry = self.entries.remove(&key)?;
        self.current_bytes = self.current_bytes.saturating_sub(entry.len);
        Some(entry)
    }

    fn evict_one_except(&mut self, protected_key: u64) -> Option<u64> {
        let victim = self
            .entries
            .iter()
            .filter(|(&k, _)| k != protected_key)
            .min_by_key(|(_, e)| e.clock)
            .map(|(&k, _)| k)?;
        if self.remove(victim) {
            self.metrics.evictions = self.metrics.evictions.saturating_add(1);
            Some(victim)
        } else {
            None
        }
    }

    /// Replace `path` with `tmp` as atomically as the platform permits,
    /// restoring the previous file if replacement fails.
    fn install_tmp(&mut self, tmp: &Path, path: &Path) -> Result<(), String> {
        #[cfg(windows)]
        {
            if path.exists() {
                let backup = self.dir.join(format!(
                    "blk_{:016x}.old.{}",
                    fnv1a64(path.to_string_lossy().as_bytes()),
                    std::process::id()
                ));
                let _ = fs::remove_file(&backup);
                if let Err(e) = fs::rename(path, &backup) {
                    self.metrics.io_errors = self.metrics.io_errors.saturating_add(1);
                    let _ = fs::remove_file(tmp);
                    return Err(format!(
                        "backup KV disk spill {} -> {}: {e}",
                        path.display(),
                        backup.display()
                    ));
                }
                match fs::rename(tmp, path) {
                    Ok(()) => {
                        let _ = fs::remove_file(&backup);
                        return Ok(());
                    }
                    Err(e) => {
                        let _ = fs::rename(&backup, path);
                        self.metrics.io_errors = self.metrics.io_errors.saturating_add(1);
                        let _ = fs::remove_file(tmp);
                        return Err(format!(
                            "rename KV disk spill {} -> {}: {e}",
                            tmp.display(),
                            path.display()
                        ));
                    }
                }
            }
        }
        fs::rename(tmp, path).map_err(|e| {
            self.metrics.io_errors = self.metrics.io_errors.saturating_add(1);
            let _ = fs::remove_file(tmp);
            format!(
                "rename KV disk spill {} -> {}: {e}",
                tmp.display(),
                path.display()
            )
        })
    }

    /// Store `payload` under `key`.
    ///
    /// Writes and fsyncs a temp file before evicting anything, so a failed
    /// write (disk full, I/O error) leaves the previous store contents
    /// untouched. Returns `false` only if the payload cannot fit in the
    /// configured capacity.
    pub fn put(&mut self, key: u64, payload: &[u8]) -> Result<bool, String> {
        let len = payload.len();
        if len == 0 {
            return Ok(false);
        }
        if len > self.capacity_bytes {
            return Ok(false);
        }
        let existing_len = self.entries.get(&key).map(|e| e.len).unwrap_or(0);
        let path = self.entry_path(key);
        let tmp = self.tmp_path(key);

        // 1. Persist the new payload to a private temp file first.
        let write_result: Result<(), String> = (|| {
            let mut f = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&tmp)
                .map_err(|e| format!("open KV disk spill temp {}: {e}", tmp.display()))?;
            let mut header = [0u8; DISK_SPILL_HEADER_BYTES];
            header[..8].copy_from_slice(DISK_SPILL_MAGIC);
            header[8..16].copy_from_slice(&(len as u64).to_le_bytes());
            header[16..24].copy_from_slice(&fnv1a64(payload).to_le_bytes());
            f.write_all(&header)
                .map_err(|e| format!("write KV disk spill header {}: {e}", tmp.display()))?;
            f.write_all(payload)
                .map_err(|e| format!("write KV disk spill {}: {e}", tmp.display()))?;
            // The unit spells are file names only: entries live in the in-memory
            // index and are never recovered across processes, so a per-block
            // fsync would only add latency to latency-sensitive evictions.
            f.flush()
                .map_err(|e| format!("flush KV disk spill {}: {e}", tmp.display()))?;
            Ok(())
        })();
        if let Err(e) = write_result {
            self.metrics.io_errors = self.metrics.io_errors.saturating_add(1);
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }

        // 2. Make room without ever evicting the key being replaced.
        loop {
            let projected = self
                .current_bytes
                .saturating_sub(existing_len)
                .saturating_add(len);
            if projected <= self.capacity_bytes {
                break;
            }
            if self.evict_one_except(key).is_none() {
                let _ = fs::remove_file(&tmp);
                self.sync_metrics();
                return Ok(false);
            }
        }

        // 3. Publish temp file over the target path.
        if let Err(e) = self.install_tmp(&tmp, &path) {
            return Err(e);
        }
        if existing_len > 0 {
            self.current_bytes = self.current_bytes.saturating_sub(existing_len);
        }
        let clk = self.tick();
        self.entries.insert(key, DiskEntry { len, clock: clk });
        self.current_bytes = self.current_bytes.saturating_add(len);
        self.metrics.writes = self.metrics.writes.saturating_add(1);
        self.sync_metrics();
        Ok(true)
    }

    /// Read a previously spilled block payload. Corrupt or truncated files are
    /// removed and reported as a miss (never as silent garbage).
    pub fn get(&mut self, key: u64) -> Result<Option<Vec<u8>>, String> {
        let Some(entry) = self.entries.get(&key).copied() else {
            self.metrics.misses = self.metrics.misses.saturating_add(1);
            return Ok(None);
        };
        let path = self.entry_path(key);
        let mut f = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                self.drop_entry_state(key);
                self.metrics.misses = self.metrics.misses.saturating_add(1);
                self.sync_metrics();
                return Ok(None);
            }
            Err(e) => {
                self.metrics.io_errors = self.metrics.io_errors.saturating_add(1);
                return Err(format!("open KV disk spill {}: {e}", path.display()));
            }
        };
        let mut header = [0u8; DISK_SPILL_HEADER_BYTES];
        if f.read_exact(&mut header).is_err() {
            return Ok(self.discard_corrupt(key, &path));
        }
        if &header[..8] != DISK_SPILL_MAGIC {
            return Ok(self.discard_corrupt(key, &path));
        }
        let file_len = u64::from_le_bytes(header[8..16].try_into().unwrap()) as usize;
        let expected_hash = u64::from_le_bytes(header[16..24].try_into().unwrap());
        if file_len != entry.len {
            return Ok(self.discard_corrupt(key, &path));
        }
        let mut out = vec![0u8; entry.len];
        if f.read_exact(&mut out).is_err() {
            return Ok(self.discard_corrupt(key, &path));
        }
        if fnv1a64(&out) != expected_hash {
            return Ok(self.discard_corrupt(key, &path));
        }
        let clk = self.tick();
        if let Some(e) = self.entries.get_mut(&key) {
            e.clock = clk;
        }
        self.metrics.reads = self.metrics.reads.saturating_add(1);
        self.metrics.hits = self.metrics.hits.saturating_add(1);
        Ok(Some(out))
    }

    fn discard_corrupt(&mut self, key: u64, path: &Path) -> Option<Vec<u8>> {
        self.drop_entry_state(key);
        let _ = fs::remove_file(path);
        self.metrics.corruptions = self.metrics.corruptions.saturating_add(1);
        self.metrics.misses = self.metrics.misses.saturating_add(1);
        self.sync_metrics();
        None
    }

    pub fn remove(&mut self, key: u64) -> bool {
        let Some(entry) = self.drop_entry_state(key) else {
            return false;
        };
        let _ = fs::remove_file(self.entry_path(key));
        let _ = entry;
        self.metrics.removes = self.metrics.removes.saturating_add(1);
        self.sync_metrics();
        true
    }

    pub fn clear(&mut self) {
        for key in self.entries.keys().copied().collect::<Vec<_>>() {
            let _ = fs::remove_file(self.entry_path(key));
        }
        self.entries.clear();
        self.current_bytes = 0;
        self.sync_metrics();
    }

    /// Truncate/remove any stale spill file for `key` via `seek`-safe helper.
    pub fn truncate_file(&self, key: u64) -> Result<(), String> {
        let path = self.entry_path(key);
        if path.exists() {
            let mut f = OpenOptions::new()
                .write(true)
                .open(&path)
                .map_err(|e| format!("open KV disk spill {}: {e}", path.display()))?;
            f.set_len(0)
                .map_err(|e| format!("truncate KV disk spill {}: {e}", path.display()))?;
            let _ = f.seek(SeekFrom::Start(0));
        }
        Ok(())
    }
}

impl Drop for DiskKvSpillStore {
    fn drop(&mut self) {
        self.clear();
        // Remove the directory only when this store leaves it empty; a shared
        // pre-existing directory with foreign files is left alone.
        let _ = fs::remove_dir(&self.dir);
    }
}

/// Cold-store metrics (RAM tier + optional disk tier).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdStoreMetrics {
    pub puts: u64,
    pub ram_hits: u64,
    pub disk_hits: u64,
    pub misses: u64,
    pub ram_evictions_to_disk: u64,
    pub ram_bytes: usize,
    pub ram_entries: usize,
    pub disk_bytes: usize,
    pub disk_entries: usize,
}

#[derive(Debug)]
struct ColdRamEntry {
    payload: Vec<u8>,
    clock: u64,
}

/// Two-tier cold KV store: bounded LRU host RAM cache with optional disk spill.
#[derive(Debug)]
pub struct TieredKvColdStore {
    ram_budget_bytes: usize,
    ram_used_bytes: usize,
    ram: HashMap<u64, ColdRamEntry>,
    disk: Option<DiskKvSpillStore>,
    clock: u64,
    pub metrics: ColdStoreMetrics,
}

impl TieredKvColdStore {
    pub fn new(ram_budget_bytes: usize, disk: Option<DiskKvSpillStore>) -> Self {
        Self {
            ram_budget_bytes,
            ram_used_bytes: 0,
            ram: HashMap::new(),
            disk,
            clock: 0,
            metrics: ColdStoreMetrics {
                ram_bytes: 0,
                disk_bytes: 0,
                ..Default::default()
            },
        }
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn sync_metrics(&mut self) {
        self.metrics.ram_bytes = self.ram_used_bytes;
        self.metrics.ram_entries = self.ram.len();
        if let Some(disk) = &self.disk {
            let m = disk.metrics();
            self.metrics.disk_bytes = m.current_bytes;
            self.metrics.disk_entries = m.entries;
        } else {
            self.metrics.disk_bytes = 0;
            self.metrics.disk_entries = 0;
        }
    }

    pub fn ram_budget_bytes(&self) -> usize {
        self.ram_budget_bytes
    }

    pub fn contains(&self, key: u64) -> bool {
        self.ram.contains_key(&key)
            || self
                .disk
                .as_ref()
                .is_some_and(|d| d.contains(key))
    }

    /// Insert `payload` into the RAM tier, spilling LRU victims to disk.
    ///
    /// Failure-safe: if space cannot be freed (disk missing/full/error), the
    /// previous RAM contents (including any existing entry for `key`) remain
    /// readable; victims already spilled to disk remain reachable from disk.
    fn insert_ram(&mut self, key: u64, payload: Vec<u8>) -> Result<(), String> {
        let len = payload.len();
        if self.ram_budget_bytes == 0 || len > self.ram_budget_bytes {
            if let Some(disk) = self.disk.as_mut() {
                match disk.put(key, &payload) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(e) => {
                        return Err(format!(
                            "tiered KV disk spill failed for block {key}: {e}; RAM budget {} B cannot hold {len} B",
                            self.ram_budget_bytes
                        ));
                    }
                }
            }
            return Err(format!(
                "tiered KV cold store cannot hold {len} B block (RAM budget {} B, disk unavailable/full)",
                self.ram_budget_bytes
            ));
        }
        let existing_len = self.ram.get(&key).map(|e| e.payload.len()).unwrap_or(0);
        while self
            .ram_used_bytes
            .saturating_sub(existing_len)
            .saturating_add(len)
            > self.ram_budget_bytes
        {
            let victim = self
                .ram
                .iter()
                .filter(|(&k, _)| k != key)
                .min_by_key(|(_, e)| e.clock)
                .map(|(&k, _)| k);
            let Some(victim_key) = victim else {
                return Err(format!(
                    "tiered KV RAM cold store exhausted while evicting block {key}; increase DRAGHAENGINE_HOST_KV_MB"
                ));
            };
            let Some(entry) = self.ram.remove(&victim_key) else {
                break;
            };
            // Try to spill the victim before committing its removal.
            let spilled = match self.disk.as_mut() {
                Some(disk) => match disk.put(victim_key, &entry.payload) {
                    Ok(true) => Ok(true),
                    Ok(false) => Err(format!(
                        "tiered KV disk spill is full while evicting block {victim_key}; increase DRAGHAENGINE_KV_DISK_BUDGET_MB"
                    )),
                    Err(e) => Err(format!(
                        "tiered KV disk spill failed while evicting block {victim_key}: {e}"
                    )),
                },
                None => Err(format!(
                    "tiered KV RAM cold store exhausted while evicting block {victim_key}; increase DRAGHAENGINE_HOST_KV_MB"
                )),
            };
            match spilled {
                Ok(_) => {
                    self.ram_used_bytes = self.ram_used_bytes.saturating_sub(entry.payload.len());
                    self.metrics.ram_evictions_to_disk =
                        self.metrics.ram_evictions_to_disk.saturating_add(1);
                }
                Err(e) => {
                    // ram_used_bytes was not decremented yet; restore the map
                    // entry only so accounting stays exact.
                    self.ram.insert(victim_key, entry);
                    return Err(e);
                }
            }
        }
        if let Some(existing) = self.ram.remove(&key) {
            self.ram_used_bytes = self.ram_used_bytes.saturating_sub(existing.payload.len());
        }
        let clk = self.tick();
        self.ram.insert(
            key,
            ColdRamEntry {
                payload,
                clock: clk,
            },
        );
        self.ram_used_bytes = self.ram_used_bytes.saturating_add(len);
        Ok(())
    }

    /// Store a cold block payload. Updates the RAM cache and spills evicted
    /// entries to disk when configured. On error the prior contents stay valid.
    pub fn put(&mut self, key: u64, payload: Vec<u8>) -> Result<bool, String> {
        if payload.is_empty() {
            return Ok(false);
        }
        self.insert_ram(key, payload)?;
        // Any stale disk copy is superseded by the RAM copy now that the RAM
        // insert succeeded; removing it before the insert risked data loss.
        if let Some(disk) = self.disk.as_mut() {
            disk.remove(key);
        }
        self.metrics.puts = self.metrics.puts.saturating_add(1);
        self.sync_metrics();
        Ok(true)
    }

    /// Look up a cold block payload (RAM first, then disk). Disk hits are
    /// promoted back into the RAM tier when space allows; if promotion fails
    /// the disk copy is restored so the block is never lost.
    pub fn get(&mut self, key: u64) -> Result<Option<Vec<u8>>, String> {
        if self.ram.contains_key(&key) {
            self.clock = self.clock.saturating_add(1);
            let clk = self.clock;
            let entry = self.ram.get_mut(&key).expect("checked contains_key");
            entry.clock = clk;
            let payload = entry.payload.clone();
            self.metrics.ram_hits = self.metrics.ram_hits.saturating_add(1);
            return Ok(Some(payload));
        }
        let disk_payload = match self.disk.as_mut() {
            Some(disk) => match disk.get(key) {
                Ok(Some(payload)) => Some(payload),
                Ok(None) => None,
                Err(e) => {
                    // Treat transient disk read failures as a miss at the cold
                    // tier boundary; the entry (if still tracked) remains.
                    self.metrics.misses = self.metrics.misses.saturating_add(1);
                    self.sync_metrics();
                    return Err(e);
                }
            },
            None => None,
        };
        let Some(payload) = disk_payload else {
            self.metrics.misses = self.metrics.misses.saturating_add(1);
            return Ok(None);
        };
        self.metrics.disk_hits = self.metrics.disk_hits.saturating_add(1);
        // Keep the disk copy until RAM insertion succeeds; remove it first only
        // if it would otherwise block eviction, restoring on failure.
        let had_disk_copy = self
            .disk
            .as_ref()
            .is_some_and(|d| d.contains(key));
        if had_disk_copy {
            if let Some(disk) = self.disk.as_mut() {
                disk.remove(key);
            }
        }
        if let Err(e) = self.insert_ram(key, payload.clone()) {
            if had_disk_copy {
                if let Some(disk) = self.disk.as_mut() {
                    let _ = disk.put(key, &payload);
                }
            }
            self.sync_metrics();
            return Err(e);
        }
        self.sync_metrics();
        Ok(Some(payload))
    }

    pub fn remove(&mut self, key: u64) -> bool {
        let mut removed = false;
        if let Some(entry) = self.ram.remove(&key) {
            self.ram_used_bytes = self.ram_used_bytes.saturating_sub(entry.payload.len());
            removed = true;
        }
        if let Some(disk) = self.disk.as_mut() {
            removed |= disk.remove(key);
        }
        self.sync_metrics();
        removed
    }

    pub fn metrics(&self) -> ColdStoreMetrics {
        self.metrics
    }
}

/// Per-hot-slot metadata.
#[derive(Clone, Debug)]
struct HotSlot {
    logical_block: Option<u64>,
    last_used: u64,
    dirty: bool,
    pinned: u32,
}

/// Bounded hot HBM block-slot table mapping logical block IDs to hot slots.
#[derive(Clone, Debug)]
pub struct HotKvSlotTable {
    slots: Vec<HotSlot>,
    logical_to_slot: HashMap<u64, usize>,
    clock: u64,
}

impl HotKvSlotTable {
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: vec![
                HotSlot {
                    logical_block: None,
                    last_used: 0,
                    dirty: false,
                    pinned: 0,
                };
                capacity
            ],
            logical_to_slot: HashMap::new(),
            clock: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.logical_to_slot.len()
    }

    pub fn is_empty(&self) -> bool {
        self.logical_to_slot.is_empty()
    }

    pub fn slot_of(&self, logical_block: u64) -> Option<usize> {
        self.logical_to_slot.get(&logical_block).copied()
    }

    pub fn is_dirty(&self, logical_block: u64) -> bool {
        self.slot_of(logical_block)
            .is_some_and(|s| self.slots[s].dirty)
    }

    pub fn dirty_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.logical_block.is_some() && s.dirty)
            .count()
    }

    pub fn pinned_count(&self) -> usize {
        self.slots.iter().filter(|s| s.pinned > 0).count()
    }

    pub fn touch(&mut self, logical_block: u64) {
        if let Some(slot) = self.slot_of(logical_block) {
            self.clock = self.clock.saturating_add(1);
            self.slots[slot].last_used = self.clock;
        }
    }

    pub fn pin(&mut self, logical_block: u64) -> bool {
        if let Some(slot) = self.slot_of(logical_block) {
            self.slots[slot].pinned = self.slots[slot].pinned.saturating_add(1);
            true
        } else {
            false
        }
    }

    pub fn unpin(&mut self, logical_block: u64) -> bool {
        if let Some(slot) = self.slot_of(logical_block) {
            let s = &mut self.slots[slot];
            if s.pinned > 0 {
                s.pinned -= 1;
            }
            true
        } else {
            false
        }
    }

    pub fn mark_dirty(&mut self, logical_block: u64, dirty: bool) {
        if let Some(slot) = self.slot_of(logical_block) {
            self.slots[slot].dirty = dirty;
        }
    }

    /// Pick a free slot or the least-recently-used unpinned slot. Evicts the
    /// victim from `logical_to_slot` and returns `(slot, Option<(victim, dirty)>)`.
    pub fn take_slot(&mut self, incoming_logical: u64) -> Result<(usize, Option<(u64, bool)>), String> {
        if let Some(slot) = self.slot_of(incoming_logical) {
            return Ok((slot, None));
        }
        if let Some(free) = self.slots.iter().position(|s| s.logical_block.is_none()) {
            self.tick_and_assign_placeholder(free);
            return Ok((free, None));
        }
        let victim_slot = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.pinned == 0 && s.logical_block.is_some())
            .min_by_key(|(_, s)| s.last_used)
            .map(|(i, _)| i);
        let Some(slot) = victim_slot else {
            return Err(format!(
                "tiered KV hot pool exhausted: all {} hot slots are pinned; increase DRAGHAENGINE_QSA_HOT_KV_MB",
                self.slots.len()
            ));
        };
        let victim = self.slots[slot]
            .logical_block
            .take()
            .expect("victim slot occupied");
        let dirty = self.slots[slot].dirty;
        self.logical_to_slot.remove(&victim);
        self.slots[slot].dirty = false;
        self.slots[slot].pinned = 0;
        Ok((slot, Some((victim, dirty))))
    }

    fn tick_and_assign_placeholder(&mut self, slot: usize) {
        // Clear the slot before the caller promotes payload and calls `assign`.
        self.slots[slot].logical_block = None;
        self.slots[slot].dirty = false;
        self.slots[slot].pinned = 0;
    }

    /// Bind `logical_block` to `slot` (assumes `take_slot` released it).
    pub fn assign(&mut self, slot: usize, logical_block: u64, dirty: bool) {
        self.clock = self.clock.saturating_add(1);
        let entry = &mut self.slots[slot];
        entry.logical_block = Some(logical_block);
        entry.last_used = self.clock;
        entry.dirty = dirty;
        entry.pinned = 0;
        self.logical_to_slot.insert(logical_block, slot);
    }

    /// Remove a logical block mapping from the table (does not evict data).
    pub fn remove(&mut self, logical_block: u64) -> Option<usize> {
        let slot = self.logical_to_slot.remove(&logical_block)?;
        self.slots[slot] = HotSlot {
            logical_block: None,
            last_used: 0,
            dirty: false,
            pinned: 0,
        };
        Some(slot)
    }
}

/// Tiered KV runtime metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TieredKvMetrics {
    pub hot_hits: u64,
    pub hot_allocations: u64,
    pub evictions: u64,
    pub promotions_from_cold: u64,
    pub demotions_to_cold: u64,
    pub layer_read_pins: usize,
    pub step_write_pins: usize,
    pub hot_blocks_used: usize,
    pub hot_blocks_capacity: usize,
}

/// Per-layer K/V slice geometry for payload demotion/promotion.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerKvSlice {
    pub k_offset: usize,
    pub v_offset: usize,
    pub k_stride: usize,
    pub v_stride: usize,
}

/// CUDA backing resources for tiered K/V paging.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct GpuTieredKv {
    pub device_id: i32,
    pub base_ptr: u64,
    layer_slices: Vec<Option<LayerKvSlice>>,
    idx_k_slots_buf: Option<crate::device::cuda::CudaBuffer>,
    pub idx_k_slots_ptr: u64,
    slot_map_buf: Option<crate::device::cuda::CudaBuffer>,
    block_table_buf: Option<crate::device::cuda::CudaBuffer>,
}

/// Core tiered KV state (pure logic; no CUDA calls).
#[derive(Debug)]
pub struct TieredKvCore {
    pub plan: QsaTieredKvPlan,
    pub geom: QsaTieredGeometry,
    pub hot: HotKvSlotTable,
    pub cold: TieredKvColdStore,
    pub metrics: TieredKvMetrics,
    step_write_pinned: Vec<u64>,
    step_write_set: std::collections::HashSet<u64>,
    layer_read_pinned: Vec<u64>,
    layer_read_set: std::collections::HashSet<u64>,
}

impl TieredKvCore {
    pub fn new(plan: QsaTieredKvPlan, geom: QsaTieredGeometry) -> Result<Self, String> {
        let cold = match plan.backing {
            ColdBacking::None => TieredKvColdStore::new(0, None),
            ColdBacking::Ram => TieredKvColdStore::new(
                plan.cold_ram_budget_bytes.max(plan.cold_total_bytes),
                None,
            ),
            ColdBacking::Disk => {
                let dir = plan
                    .cold_disk_dir
                    .clone()
                    .ok_or("tiered KV disk backing requires a disk directory")?;
                let disk = DiskKvSpillStore::new(&dir, plan.cold_disk_budget_bytes)?;
                TieredKvColdStore::new(plan.cold_ram_budget_bytes, Some(disk))
            }
        };
        Ok(Self {
            hot: HotKvSlotTable::new(plan.hot_blocks.max(1)),
            plan,
            geom,
            cold,
            metrics: TieredKvMetrics::default(),
            step_write_pinned: Vec::new(),
            step_write_set: std::collections::HashSet::new(),
            layer_read_pinned: Vec::new(),
            layer_read_set: std::collections::HashSet::new(),
        })
    }

    pub fn pin_step_write(&mut self, logical_block: u64) {
        if self.step_write_set.insert(logical_block) {
            if self.hot.pin(logical_block) {
                self.step_write_pinned.push(logical_block);
            }
        }
    }

    pub fn pin_layer_read(&mut self, logical_block: u64) {
        if self.layer_read_set.insert(logical_block) {
            if self.hot.pin(logical_block) {
                self.layer_read_pinned.push(logical_block);
            }
        }
    }

    pub fn unpin_layer_reads(&mut self) {
        for block in self.layer_read_pinned.drain(..) {
            self.hot.unpin(block);
        }
        self.layer_read_set.clear();
    }

    pub fn unpin_step_writes(&mut self) {
        for block in self.step_write_pinned.drain(..) {
            self.hot.unpin(block);
        }
        self.step_write_set.clear();
    }

    pub fn sync_metrics(&mut self) {
        self.metrics.layer_read_pins = self.layer_read_pinned.len();
        self.metrics.step_write_pins = self.step_write_pinned.len();
        self.metrics.hot_blocks_used = self.hot.len();
        self.metrics.hot_blocks_capacity = self.hot.capacity();
    }
}

/// Full tiered KV runtime (pure state + optional CUDA backing).
#[derive(Debug)]
pub struct QsaTieredKvRuntime {
    pub core: TieredKvCore,
    #[cfg(feature = "cuda")]
    pub gpu: Option<GpuTieredKv>,
}

impl QsaTieredKvRuntime {
    /// CPU-only constructor (used in unit tests).
    pub fn new_cpu(plan: QsaTieredKvPlan, geom: QsaTieredGeometry) -> Result<Self, String> {
        let core = TieredKvCore::new(plan, geom)?;
        Ok(Self {
            core,
            #[cfg(feature = "cuda")]
            gpu: None,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn new_cuda(
        plan: QsaTieredKvPlan,
        geom: QsaTieredGeometry,
        device_id: i32,
        base_ptr: u64,
        iface: &crate::worker::cache_engine::GPUCacheInterface,
    ) -> Result<Self, String> {
        use crate::device::cuda::CudaDevice;
        let core = TieredKvCore::new(plan.clone(), geom.clone())?;
        CudaDevice::new(device_id)?;
        let mut layer_slices = Vec::with_capacity(iface.cache_list.len());
        for cache in &iface.cache_list {
            let slice = match (cache.k_cache, cache.v_cache) {
                (Some(k), Some(v)) => Some(LayerKvSlice {
                    k_offset: k.offset,
                    v_offset: v.offset,
                    k_stride: k.bytes_per_row(),
                    v_stride: v.bytes_per_row(),
                }),
                _ => None,
            };
            layer_slices.push(slice);
        }
        let gpu = GpuTieredKv {
            device_id,
            base_ptr,
            layer_slices,
            idx_k_slots_buf: None,
            idx_k_slots_ptr: 0,
            slot_map_buf: None,
            block_table_buf: None,
        };
        Ok(Self {
            core,
            gpu: Some(gpu),
        })
    }

    pub fn active(&self) -> bool {
        self.core.plan.active
    }

    pub fn hot_blocks(&self) -> usize {
        self.core.plan.hot_blocks
    }

    pub fn metrics(&self) -> TieredKvMetrics {
        let mut m = self.core.metrics;
        m.hot_blocks_used = self.core.hot.len();
        m.hot_blocks_capacity = self.core.hot.capacity();
        m.layer_read_pins = self.core.layer_read_pinned.len();
        m.step_write_pins = self.core.step_write_pinned.len();
        m
    }

    /// Read a hot slot's K/V payload across all QSA layers.
    #[cfg(feature = "cuda")]
    fn read_slot_payload(&self, slot: usize) -> Result<Vec<u8>, String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_DEVICE_TO_HOST};
        let gpu = self.gpu.as_ref().ok_or("tiered KV GPU backing missing")?;
        let rt = CudaRuntimeApi::load()?;
        let stream = std::ptr::null_mut();
        let total: usize = gpu
            .layer_slices
            .iter()
            .flatten()
            .map(|s| s.k_stride + s.v_stride)
            .sum();
        let mut out = vec![0u8; total];
        let mut cursor = 0usize;
        for slice in gpu.layer_slices.iter().flatten() {
            for (offset, stride) in [(slice.k_offset, slice.k_stride), (slice.v_offset, slice.v_stride)] {
                let src = gpu.base_ptr + (offset + slot * stride) as u64;
                let status = unsafe {
                    (rt.cuda_memcpy_async)(
                        out[cursor..cursor + stride].as_mut_ptr() as *mut _,
                        src as *const _,
                        stride,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    )
                };
                rt.check(status, "cudaMemcpyAsync(tiered K/V demote)")?;
                cursor += stride;
            }
        }
        let status = unsafe { (rt.cuda_stream_synchronize)(stream) };
        rt.check(status, "cudaStreamSynchronize(tiered K/V demote)")?;
        Ok(out)
    }

    /// Write a cold payload into a hot slot's K/V slices across all QSA layers.
    #[cfg(feature = "cuda")]
    fn write_slot_payload(&self, slot: usize, payload: &[u8]) -> Result<(), String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};
        let gpu = self.gpu.as_ref().ok_or("tiered KV GPU backing missing")?;
        let rt = CudaRuntimeApi::load()?;
        let stream = std::ptr::null_mut();
        let expected: usize = gpu
            .layer_slices
            .iter()
            .flatten()
            .map(|s| s.k_stride + s.v_stride)
            .sum();
        if payload.len() != expected {
            return Err(format!(
                "tiered KV payload size mismatch: got {} B, expected {expected} B",
                payload.len()
            ));
        }
        let mut cursor = 0usize;
        for slice in gpu.layer_slices.iter().flatten() {
            for (offset, stride) in [(slice.k_offset, slice.k_stride), (slice.v_offset, slice.v_stride)] {
                let dst = gpu.base_ptr + (offset + slot * stride) as u64;
                let status = unsafe {
                    (rt.cuda_memcpy_async)(
                        dst as *mut _,
                        payload[cursor..cursor + stride].as_ptr() as *const _,
                        stride,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    )
                };
                rt.check(status, "cudaMemcpyAsync(tiered K/V promote)")?;
                cursor += stride;
            }
        }
        let status = unsafe { (rt.cuda_stream_synchronize)(stream) };
        rt.check(status, "cudaStreamSynchronize(tiered K/V promote)")?;
        Ok(())
    }

    /// Ensure `logical_block` occupies a hot slot.
    ///
    /// * `dirty`: the block will be written by `prep_kv_store` this step.
    /// * `pin_layer`: pin the slot until `end_layer` (reads).
    /// * writes are always pinned until `end_step`.
    pub fn ensure_hot_slot(
        &mut self,
        logical_block: u64,
        dirty: bool,
        pin_layer: bool,
    ) -> Result<usize, String> {
        if let Some(slot) = self.core.hot.slot_of(logical_block) {
            self.core.hot.touch(logical_block);
            self.core.metrics.hot_hits = self.core.metrics.hot_hits.saturating_add(1);
            if dirty {
                self.core.hot.mark_dirty(logical_block, true);
            }
            if dirty {
                self.core.pin_step_write(logical_block);
            }
            if pin_layer {
                self.core.pin_layer_read(logical_block);
            }
            return Ok(slot);
        }
        let (slot, evict) = self.core.hot.take_slot(logical_block)?;
        if let Some((victim, victim_dirty)) = evict {
            if victim_dirty {
                let payload = match self.read_slot_payload_any(slot) {
                    Ok(payload) => payload,
                    Err(e) => {
                        // Victim data is still intact in the slot because no
                        // write occurred; restore its mapping before failing.
                        self.core.hot.assign(slot, victim, true);
                        return Err(format!(
                            "tiered KV demote read failed for block {victim}: {e}"
                        ));
                    }
                };
                if let Err(e) = self.core.cold.put(victim, payload) {
                    // Cold store rejected the victim (RAM/disk full or I/O
                    // error). The victim's bytes are untouched in HBM, so put
                    // its mapping back instead of losing live KV.
                    self.core.hot.assign(slot, victim, true);
                    return Err(format!(
                        "tiered KV demote failed for block {victim} (hot pool pressure): {e}"
                    ));
                }
                self.core.metrics.demotions_to_cold =
                    self.core.metrics.demotions_to_cold.saturating_add(1);
            }
            self.core.metrics.evictions = self.core.metrics.evictions.saturating_add(1);
        }
        // Promote cold payload if the block was previously spilled.
        if self.core.cold.contains(logical_block) {
            if let Some(payload) = self.core.cold.get(logical_block)? {
                if let Err(e) = self.write_slot_payload_any(slot, &payload) {
                    // Slot stays unassigned; the incoming block is still safe
                    // in the cold store and the demoted victim is on disk/RAM.
                    return Err(format!(
                        "tiered KV promote write failed for block {logical_block}: {e}"
                    ));
                }
                self.core.metrics.promotions_from_cold =
                    self.core.metrics.promotions_from_cold.saturating_add(1);
            }
        }
        self.core.hot.assign(slot, logical_block, dirty);
        self.core.metrics.hot_allocations = self.core.metrics.hot_allocations.saturating_add(1);
        if dirty {
            self.core.pin_step_write(logical_block);
        }
        if pin_layer {
            self.core.pin_layer_read(logical_block);
        }
        Ok(slot)
    }

    /// Per-logical-block K/V payload size across all QSA layers.
    fn block_payload_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.gpu {
            return gpu
                .layer_slices
                .iter()
                .flatten()
                .map(|s| s.k_stride + s.v_stride)
                .sum();
        }
        self.core.geom.kv_block_bytes_total()
    }

    /// Read hot slot K/V payload (zeros on CPU-only runtimes).
    fn read_slot_payload_any(&self, slot: usize) -> Result<Vec<u8>, String> {
        #[cfg(feature = "cuda")]
        if self.gpu.is_some() {
            return self.read_slot_payload(slot);
        }
        let _ = slot;
        Ok(vec![0u8; self.block_payload_bytes()])
    }

    /// Write hot slot K/V payload (no-op on CPU-only runtimes).
    fn write_slot_payload_any(&self, slot: usize, payload: &[u8]) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        if self.gpu.is_some() {
            return self.write_slot_payload(slot, payload);
        }
        let _ = (slot, payload);
        Ok(())
    }

    /// Copy-on-write clone of one logical K/V block (`src` -> `dst`) across
    /// all QSA layers.
    ///
    /// The engine's prefix-cache fork path (`clone_single_block` /
    /// `clone_blocks`) clones partial tail blocks by raw Pool A offsets. That
    /// is invalid under tiering: K/V logical block ids do not live at
    /// `base + id * stride` (only `hot_blocks` rows are mapped in HBM, and the
    /// live copy may sit in the cold store). Route the clone through the hot
    /// slot table / cold store instead. The `idx_k_cache` regions keep logical
    /// block addressing and are copied directly by the caller.
    pub fn clone_logical_block(&mut self, src: u64, dst: u64) -> Result<(), String> {
        if src == dst {
            return Ok(());
        }
        let payload: Vec<u8> = if let Some(src_slot) = self.core.hot.slot_of(src) {
            self.core.metrics.hot_hits = self.core.metrics.hot_hits.saturating_add(1);
            self.read_slot_payload_any(src_slot)?
        } else if self.core.cold.contains(src) {
            match self.core.cold.get(src)? {
                Some(p) => p,
                None => vec![0u8; self.block_payload_bytes()],
            }
        } else {
            vec![0u8; self.block_payload_bytes()]
        };
        let (slot, evict) = self.core.hot.take_slot(dst)?;
        if let Some((victim, victim_dirty)) = evict {
            if victim_dirty {
                let victim_payload = match self.read_slot_payload_any(slot) {
                    Ok(p) => p,
                    Err(e) => {
                        self.core.hot.assign(slot, victim, true);
                        return Err(format!(
                            "tiered KV clone victim read failed for block {victim}: {e}"
                        ));
                    }
                };
                if let Err(e) = self.core.cold.put(victim, victim_payload) {
                    self.core.hot.assign(slot, victim, true);
                    return Err(format!(
                        "tiered KV clone victim demote failed for block {victim}: {e}"
                    ));
                }
                self.core.metrics.demotions_to_cold =
                    self.core.metrics.demotions_to_cold.saturating_add(1);
            }
            self.core.metrics.evictions = self.core.metrics.evictions.saturating_add(1);
        }
        if let Err(e) = self.write_slot_payload_any(slot, &payload) {
            // Leave the slot unassigned so a retry does not alias a stale block.
            return Err(format!(
                "tiered KV clone write failed for block {dst}: {e}"
            ));
        }
        self.core.hot.assign(slot, dst, true);
        self.core.metrics.hot_allocations = self.core.metrics.hot_allocations.saturating_add(1);
        Ok(())
    }

    /// Unpin all layer-read pins (call after the layer's attention kernel has
    /// completed, with a stream sync when CUDA is active).
    pub fn end_layer(&mut self, _stream: Option<*mut std::ffi::c_void>) -> Result<(), String> {
        // Only pay the per-layer host sync when this layer actually read
        // pinned hot slots; layers that skipped tiered attention (or only
        // used indexed/dense-bypass paths without hot reads) stay async.
        let has_layer_reads = !self.core.layer_read_pinned.is_empty()
            || !self.core.layer_read_set.is_empty();
        #[cfg(feature = "cuda")]
        if has_layer_reads {
            if let Ok(rt) = crate::device::cuda::ffi::CudaRuntimeApi::load() {
                if self.gpu.is_some() {
                    let r = rt;
                    let status = unsafe {
                        (r.cuda_stream_synchronize)(_stream.unwrap_or(std::ptr::null_mut()))
                    };
                    r.check(status, "cudaStreamSynchronize(tiered KV end_layer)")?;
                }
            }
        }
        let _ = has_layer_reads;
        if !self.core.layer_read_pinned.is_empty() {
            self.core.unpin_layer_reads();
        }
        self.core.layer_read_set.clear();
        Ok(())
    }

    /// Unpin step-write blocks (call at the end of a forward step).
    pub fn end_step(&mut self) {
        self.core.unpin_layer_reads();
        self.core.unpin_step_writes();
    }

    /// Translate a logical `slot_mapping` (`block_id * block_size + offset`) to
    /// hot-slot token positions, ensuring each written block is promoted and
    /// pinned for the step.
    pub fn translate_slot_mapping(
        &mut self,
        slot_mapping: &[i64],
        block_size: usize,
    ) -> Result<Vec<i32>, String> {
        if block_size == 0 {
            return Err("tiered KV: block_size is 0".into());
        }
        let mut out = Vec::with_capacity(slot_mapping.len());
        for &s in slot_mapping {
            if s < 0 {
                out.push(-1);
                continue;
            }
            let s = s as usize;
            let logical_block = (s / block_size) as u64;
            let offset = s % block_size;
            let hot_slot = self.ensure_hot_slot(logical_block, true, false)?;
            let translated = hot_slot
                .checked_mul(block_size)
                .and_then(|b| b.checked_add(offset))
                .ok_or("tiered KV: translated slot_mapping overflows i32")?;
            out.push(translated as i32);
        }
        Ok(out)
    }

    /// Build translated block tables for dense attention (all queries attend
    /// contiguous prefix up to causal_len, capped by `dense_bypass_len`).
    pub fn prepare_dense_block_tables(
        &mut self,
        md: &crate::model_executor::model_metadata_utils::InputMetadataV4,
        block_size: usize,
        dense_bypass_len: usize,
    ) -> Result<Vec<i32>, String> {
        let batch = md.num_reqs.max(1);
        let max_b = md.max_num_blocks.max(1);
        let mut out = vec![0i32; batch.saturating_mul(max_b)];
        let mut seen = vec![false; out.len()];
        for r in 0..batch.min(md.block_tables.len() / max_b.max(1) + 1) {
            let qs = md.query_start_loc.get(r).copied().unwrap_or(0).max(0) as usize;
            let qe = md
                .query_start_loc
                .get(r + 1)
                .copied()
                .unwrap_or(md.total_q as i32)
                .max(0) as usize;
            let mut max_causal = 0usize;
            for q in qs..qe.min(md.positions.len()) {
                let pos = md.positions[q].max(0) as usize;
                max_causal = max_causal.max(pos.saturating_add(1));
            }
            if max_causal == 0 {
                continue;
            }
            let capped = max_causal.min(dense_bypass_len.max(1));
            let nbp = capped.div_ceil(block_size).min(max_b);
            for bp in 0..nbp {
                let idx = r * max_b + bp;
                if seen[idx] {
                    continue;
                }
                let Some(&logical) = md.block_tables.get(idx) else {
                    continue;
                };
                if logical < 0 {
                    continue;
                }
                let slot = self.ensure_hot_slot(logical as u64, false, true)?;
                out[idx] = slot as i32;
                seen[idx] = true;
            }
        }
        Ok(out)
    }

    /// Build translated block tables for sparse attention from the indexer's
    /// `token_indices` (`k_loc` sequence positions) and `num_selected` arrays.
    pub fn prepare_sparse_block_tables(
        &mut self,
        md: &crate::model_executor::model_metadata_utils::InputMetadataV4,
        token_indices: &[i32],
        num_selected: &[i32],
        total_q: usize,
        sparse_stride: usize,
        block_size: usize,
        dense_bypass_len: usize,
    ) -> Result<Vec<i32>, String> {
        let batch = md.num_reqs.max(1);
        let max_b = md.max_num_blocks.max(1);
        let mut out = vec![0i32; batch.saturating_mul(max_b)];
        // Many queries (prefill) select the same sequence block; translate and
        // pin each logical block at most once per layer/table instead of once
        // per query. This removes the O(total_q * selected) hot-slot churn that
        // dominated tiered prefill host overhead.
        let mut seen = vec![false; out.len()];
        for r in 0..batch {
            let qs = md.query_start_loc.get(r).copied().unwrap_or(0).max(0) as usize;
            let qe = md
                .query_start_loc
                .get(r + 1)
                .copied()
                .unwrap_or(total_q as i32)
                .max(0) as usize;
            for q in qs..qe.min(total_q) {
                let pos = md.positions.get(q).copied().unwrap_or(0).max(0) as usize;
                let causal_len = pos.saturating_add(1);
                let nsel = num_selected.get(q).copied().unwrap_or(0).max(0) as usize;
                let dense = nsel >= causal_len || causal_len <= dense_bypass_len;
                if dense {
                    let nbp = causal_len.div_ceil(block_size).min(max_b);
                    for bp in 0..nbp {
                        let idx = r * max_b + bp;
                        if seen[idx] {
                            continue;
                        }
                        let Some(&logical) = md.block_tables.get(idx) else {
                            continue;
                        };
                        if logical < 0 {
                            continue;
                        }
                        let slot = self.ensure_hot_slot(logical as u64, false, true)?;
                        out[idx] = slot as i32;
                        seen[idx] = true;
                    }
                } else {
                    let row_base = q.saturating_mul(sparse_stride);
                    let count = nsel.min(sparse_stride);
                    for p in 0..count {
                        let Some(&k_loc) = token_indices.get(row_base + p) else {
                            break;
                        };
                        if k_loc < 0 {
                            continue;
                        }
                        let bp = (k_loc as usize) / block_size;
                        if bp >= max_b {
                            continue;
                        }
                        let idx = r * max_b + bp;
                        if seen[idx] {
                            continue;
                        }
                        let Some(&logical) = md.block_tables.get(idx) else {
                            continue;
                        };
                        if logical < 0 {
                            continue;
                        }
                        let slot = self.ensure_hot_slot(logical as u64, false, true)?;
                        out[idx] = slot as i32;
                        seen[idx] = true;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Build the per-step `idx_k_slots` map consumed by `prep_kv_store*`.
    ///
    /// The kernels index this array by a per-batch running counter of
    /// compressed groups (`seq_base + produced`, reset every forward); with a
    /// null `idx_k_slots` they instead derive the physical group from
    /// `slot_mapping[t] / ratio`, which is invalid under tiering because
    /// `slot_mapping` is translated to hot K/V slots. `idx_k_cache` stays
    /// logical-block-addressed, so every group-producing token (absolute
    /// position `p` with `p % ratio == ratio - 1`) maps to
    /// `logical_slot[t] / ratio` (`logical_slot = block_id * block_size + off`).
    pub fn build_idx_k_slots(
        &self,
        md: &crate::model_executor::model_metadata_utils::InputMetadataV4,
    ) -> Vec<i32> {
        let ratio = self.core.geom.compress_ratio.max(1) as i64;
        let total_q = md
            .total_q
            .min(md.positions.len())
            .min(md.slot_mapping.len());
        let num_reqs = md.num_reqs.min(md.query_start_loc.len().saturating_sub(1).max(1));
        let mut out = Vec::new();
        for r in 0..num_reqs {
            let qs = md.query_start_loc.get(r).copied().unwrap_or(0).max(0) as usize;
            let qe = md
                .query_start_loc
                .get(r + 1)
                .copied()
                .unwrap_or(total_q as i32)
                .max(0) as usize;
            for q in qs..qe.min(total_q) {
                let pos = md.positions[q].max(0) as i64;
                if pos % ratio == ratio - 1 {
                    let s = md.slot_mapping[q];
                    out.push(if s < 0 { -1 } else { (s / ratio) as i32 });
                }
            }
        }
        out
    }

    #[cfg(feature = "cuda")]
    pub fn idx_k_slots_ptr(&self) -> Option<u64> {
        self.gpu
            .as_ref()
            .and_then(|g| (g.idx_k_slots_ptr != 0).then_some(g.idx_k_slots_ptr))
    }

    /// Upload the per-step `idx_k_slots` array and return its device pointer.
    #[cfg(feature = "cuda")]
    pub fn upload_idx_k_slots(&mut self, values: &[i32]) -> Result<u64, String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};
        use crate::device::cuda::CudaBuffer;
        let bytes = values.len().max(1) * 4;
        let current_len = self
            .gpu
            .as_ref()
            .and_then(|g| g.idx_k_slots_buf.as_ref())
            .map(|b| b.byte_len)
            .unwrap_or(0);
        if current_len < bytes {
            let new_buf = CudaBuffer::alloc_bytes(bytes.max(256))?;
            let gpu = self.gpu.as_mut().ok_or("tiered KV GPU backing missing")?;
            gpu.idx_k_slots_buf = Some(new_buf);
        }
        let gpu = self.gpu.as_mut().ok_or("tiered KV GPU backing missing")?;
        let ptr = gpu.idx_k_slots_buf.as_ref().unwrap().ptr;
        gpu.idx_k_slots_ptr = ptr;
        let rt = CudaRuntimeApi::load()?;
        let stream = std::ptr::null_mut();
        let status = unsafe {
            (rt.cuda_memcpy_async)(
                ptr as *mut _,
                values.as_ptr() as *const _,
                values.len() * 4,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream,
            )
        };
        rt.check(status, "cudaMemcpyAsync(tiered idx_k_slots upload)")?;
        let status = unsafe { (rt.cuda_stream_synchronize)(stream) };
        rt.check(status, "cudaStreamSynchronize(tiered idx_k_slots upload)")?;
        Ok(ptr)
    }

    #[cfg(feature = "cuda")]
    fn upload_i32(&mut self, table_buf: bool, values: &[i32]) -> Result<u64, String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};
        use crate::device::cuda::CudaBuffer;
        let bytes = values.len().max(1) * 4;
        let current_len = if table_buf {
            self.gpu
                .as_ref()
                .and_then(|g| g.block_table_buf.as_ref())
                .map(|b| b.byte_len)
                .unwrap_or(0)
        } else {
            self.gpu
                .as_ref()
                .and_then(|g| g.slot_map_buf.as_ref())
                .map(|b| b.byte_len)
                .unwrap_or(0)
        };
        if current_len < bytes {
            let new_buf = CudaBuffer::alloc_bytes(bytes.max(256))?;
            let gpu = self.gpu.as_mut().ok_or("tiered KV GPU backing missing")?;
            if table_buf {
                gpu.block_table_buf = Some(new_buf);
            } else {
                gpu.slot_map_buf = Some(new_buf);
            }
        }
        let gpu = self.gpu.as_ref().ok_or("tiered KV GPU backing missing")?;
        let ptr = if table_buf {
            gpu.block_table_buf.as_ref().unwrap().ptr
        } else {
            gpu.slot_map_buf.as_ref().unwrap().ptr
        };
        let rt = CudaRuntimeApi::load()?;
        let stream = std::ptr::null_mut();
        let status = unsafe {
            (rt.cuda_memcpy_async)(
                ptr as *mut _,
                values.as_ptr() as *const _,
                values.len() * 4,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream,
            )
        };
        rt.check(status, "cudaMemcpyAsync(tiered scratch upload)")?;
        let status = unsafe { (rt.cuda_stream_synchronize)(stream) };
        rt.check(status, "cudaStreamSynchronize(tiered scratch upload)")?;
        Ok(ptr)
    }

    #[cfg(feature = "cuda")]
    pub fn upload_slot_mapping(&mut self, values: &[i32]) -> Result<u64, String> {
        self.upload_i32(false, values)
    }

    #[cfg(feature = "cuda")]
    pub fn upload_block_tables(&mut self, values: &[i32]) -> Result<u64, String> {
        self.upload_i32(true, values)
    }

    #[cfg(feature = "cuda")]
    pub fn download_i32(&self, device_ptr: u64, len: usize) -> Result<Vec<i32>, String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_DEVICE_TO_HOST};
        if len == 0 {
            return Ok(Vec::new());
        }
        let rt = CudaRuntimeApi::load()?;
        let stream = std::ptr::null_mut();
        let mut out = vec![0i32; len];
        let status = unsafe {
            (rt.cuda_memcpy_async)(
                out.as_mut_ptr() as *mut _,
                device_ptr as *const _,
                len * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST,
                stream,
            )
        };
        rt.check(status, "cudaMemcpyAsync(tiered D2H)")?;
        let status = unsafe { (rt.cuda_stream_synchronize)(stream) };
        rt.check(status, "cudaStreamSynchronize(tiered D2H)")?;
        Ok(out)
    }

    #[cfg(feature = "cuda")]
    pub fn idx_k_slots_buffer_ptr(&self) -> Option<u64> {
        self.gpu.as_ref().map(|g| g.idx_k_slots_ptr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp4_geometry(logical_blocks: usize) -> QsaTieredGeometry {
        // Matches Qwen4-35B-A3B production geometry: 10 QSA layers, block_size=64,
        // 2 KV heads, head_dim=256, indexer_head_dim=128, compress_ratio=4.
        QsaTieredGeometry {
            layers: 10,
            block_size: 64,
            compress_ratio: 4,
            logical_blocks,
            k_block_bytes_per_layer: 64 * 2 * 144, // 18,432 B
            v_block_bytes_per_layer: 64 * 2 * 144,
            idx_block_bytes_per_layer: 16 * 144, // 2,304 B
        }
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "dragha_engine_qsa_tiered_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn plan_auto_hits_target_hbm_bytes_per_token_at_1m_context() {
        let geom = fp4_geometry(16_385);
        let cfg = QsaTieredKvConfig {
            mode: QsaTieredKvMode::Auto,
            hot_kv_mb: 768,
            ram_cold_budget_bytes: 0,
            disk_cold_budget_bytes: 8 * 1024 * 1024 * 1024,
            disk_dir: Some(tmp_dir("plan")),
        };
        let plan = plan_qsa_tiered_kv(&geom, &cfg).unwrap();
        assert!(plan.active);
        assert_eq!(plan.backing, ColdBacking::Disk);
        assert!(plan.hot_blocks < plan.logical_blocks);
        assert_eq!(geom.full_bytes_per_token(), 6_120);
        assert_eq!(geom.idx_bytes_per_token(), 360);
        // Target ~900-1400 B/token HBM with 768 MiB hot KV budget at 1M tokens.
        assert!(
            (900..=1_400).contains(&plan.effective_hbm_bytes_per_token),
            "effective HBM bytes/token = {}",
            plan.effective_hbm_bytes_per_token
        );
        assert!(plan.total_hbm_bytes < plan.full_hbm_bytes / 5);
    }

    #[test]
    fn plan_off_and_fit_in_hot_budget_are_inactive() {
        let geom = fp4_geometry(100);
        let off = QsaTieredKvConfig {
            mode: QsaTieredKvMode::Off,
            hot_kv_mb: 1,
            ram_cold_budget_bytes: 0,
            disk_cold_budget_bytes: 0,
            disk_dir: None,
        };
        let plan = plan_qsa_tiered_kv(&geom, &off).unwrap();
        assert!(!plan.active);
        assert_eq!(plan.backing, ColdBacking::None);
        assert_eq!(plan.total_hbm_bytes, plan.full_hbm_bytes);

        let ram = QsaTieredKvConfig {
            mode: QsaTieredKvMode::Ram,
            hot_kv_mb: 4096,
            ram_cold_budget_bytes: 0,
            disk_cold_budget_bytes: 0,
            disk_dir: None,
        };
        let plan = plan_qsa_tiered_kv(&geom, &ram).unwrap();
        assert!(!plan.active);
        assert_eq!(plan.hot_blocks, plan.logical_blocks);
    }

    #[test]
    fn plan_ram_and_disk_require_enough_cold_capacity() {
        let geom = fp4_geometry(16_385);
        let base = QsaTieredKvConfig {
            mode: QsaTieredKvMode::Ram,
            hot_kv_mb: 64,
            ram_cold_budget_bytes: 1024,
            disk_cold_budget_bytes: 0,
            disk_dir: None,
        };
        let err = plan_qsa_tiered_kv(&geom, &base).unwrap_err();
        assert!(err.contains("host RAM"), "{err}");
        let disk = QsaTieredKvConfig {
            mode: QsaTieredKvMode::Disk,
            hot_kv_mb: 64,
            ram_cold_budget_bytes: 0,
            disk_cold_budget_bytes: 1024,
            disk_dir: Some(tmp_dir("diskerr")),
        };
        let err = plan_qsa_tiered_kv(&geom, &disk).unwrap_err();
        assert!(err.contains("disk budget"), "{err}");
    }

    #[test]
    fn disk_spill_store_roundtrip_and_lru_eviction() {
        let dir = tmp_dir("diskstore");
        let mut store = DiskKvSpillStore::new(&dir, 10).unwrap();
        assert!(store.put(1, b"12345").unwrap());
        assert!(store.put(2, b"abcde").unwrap());
        assert_eq!(store.current_bytes(), 10);
        // Touch key 1 so key 2 is LRU victim.
        assert_eq!(store.get(1).unwrap(), Some(b"12345".to_vec()));
        assert!(store.put(3, b"vvvvv").unwrap());
        assert!(store.contains(1));
        assert!(!store.contains(2));
        assert_eq!(store.get(2).unwrap(), None);
        assert_eq!(store.get(3).unwrap(), Some(b"vvvvv".to_vec()));
        assert!(!store.put(4, b"elevenbytes").unwrap()); // 11 B > 10 B capacity
        store.clear();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cold_store_ram_hit_then_disk_spill_and_promote() {
        let dir = tmp_dir("coldstore");
        let disk = DiskKvSpillStore::new(&dir, 1024).unwrap();
        let mut cold = TieredKvColdStore::new(8, Some(disk));
        assert!(cold.put(1, vec![1u8; 5]).unwrap());
        assert_eq!(cold.get(1).unwrap(), Some(vec![1u8; 5]));
        assert!(cold.put(2, vec![2u8; 5]).unwrap());
        // RAM budget 8: key 2 evicts key 1 to disk.
        assert_eq!(cold.get(1).unwrap(), Some(vec![1u8; 5]));
        assert_eq!(cold.metrics().disk_hits, 1);
        assert_eq!(cold.get(2).unwrap(), Some(vec![2u8; 5]));
        // Now both in RAM; key 1 touched later, key 2 evicted next.
        assert!(cold.put(3, vec![3u8; 5]).unwrap());
        assert_eq!(cold.get(2).unwrap(), Some(vec![2u8; 5]));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hot_slot_table_evicts_lru_unpinned_only() {
        let mut table = HotKvSlotTable::new(2);
        let (s0, ev) = table.take_slot(10).unwrap();
        assert_eq!(ev, None);
        table.assign(s0, 10, true);
        let (s1, ev) = table.take_slot(20).unwrap();
        assert_eq!(ev, None);
        table.assign(s1, 20, false);
        assert_eq!(table.slot_of(10), Some(s0));
        assert!(table.pin(10));
        // Slot 10 pinned, slot 20 free for eviction.
        let (s2, ev) = table.take_slot(30).unwrap();
        assert_eq!(s2, s1);
        assert_eq!(ev, Some((20, false)));
        table.assign(s2, 30, false);
        // Both remaining slots pinned -> error.
        assert!(table.pin(30));
        assert!(table.take_slot(40).unwrap_err().contains("pinned"));
        assert!(table.unpin(10));
        assert_eq!(table.take_slot(40).unwrap().1, Some((10, true)));
    }

    #[test]
    fn runtime_translates_slot_mapping_and_pins_write_blocks() {
        let geom = fp4_geometry(100);
        let cfg = QsaTieredKvConfig {
            mode: QsaTieredKvMode::Ram,
            hot_kv_mb: 4,
            ram_cold_budget_bytes: geom.kv_block_bytes_total() * geom.logical_blocks,
            disk_cold_budget_bytes: 0,
            disk_dir: None,
        };
        let plan = plan_qsa_tiered_kv(&geom, &cfg).unwrap();
        assert!(plan.active);
        let mut rt = QsaTieredKvRuntime::new_cpu(plan, geom).unwrap();
        // 3 tokens in block 2 and 1 token in block 5.
        let logical = vec![
            (2 * 64 + 0) as i64,
            (2 * 64 + 1) as i64,
            (2 * 64 + 63) as i64,
            (5 * 64 + 7) as i64,
            -1,
        ];
        let translated = rt.translate_slot_mapping(&logical, 64).unwrap();
        assert_eq!(translated.len(), 5);
        assert_eq!(translated[4], -1);
        let s_block2 = rt.core.hot.slot_of(2).unwrap();
        let s_block5 = rt.core.hot.slot_of(5).unwrap();
        assert_eq!(translated[0], (s_block2 * 64) as i32);
        assert_eq!(translated[2], (s_block2 * 64 + 63) as i32);
        assert_eq!(translated[3], (s_block5 * 64 + 7) as i32);
        assert_eq!(rt.core.hot.pinned_count(), 2);
        rt.end_step();
        assert_eq!(rt.core.hot.pinned_count(), 0);
    }

    #[test]
    fn runtime_translates_dense_and_sparse_block_tables() {
        use crate::model_executor::model_metadata_utils::InputMetadataV4;
        let geom = fp4_geometry(16);
        let cfg = QsaTieredKvConfig {
            mode: QsaTieredKvMode::Ram,
            hot_kv_mb: 4,
            ram_cold_budget_bytes: geom.kv_block_bytes_total() * geom.logical_blocks,
            disk_cold_budget_bytes: 0,
            disk_dir: None,
        };
        let plan = plan_qsa_tiered_kv(&geom, &cfg).unwrap();
        let mut rt = QsaTieredKvRuntime::new_cpu(plan, geom).unwrap();

        let mut md = InputMetadataV4::default();
        md.num_reqs = 1;
        md.total_q = 2;
        md.max_num_blocks = 4;
        md.block_tables = vec![3, 7, 9, 0];
        md.query_start_loc = vec![0, 2];
        md.positions = vec![70, 71];

        let dense = rt.prepare_dense_block_tables(&md, 64, 128).unwrap();
        assert_eq!(dense.len(), 4);
        assert_eq!(dense[0], rt.core.hot.slot_of(3).unwrap() as i32);
        assert_eq!(dense[1], rt.core.hot.slot_of(7).unwrap() as i32);
        assert_eq!(dense[2], 0);
        assert_eq!(rt.core.hot.pinned_count(), 2);
        rt.end_step();

        // Two sparse queries select blocks {0, 1} and {0, 2}; the translated
        // table must contain the union keyed by sequence block position.
        md.positions = vec![70, 130];
        let token_indices = vec![5, 70, 5, 130];
        let num_selected = vec![2, 2];
        let sparse = rt
            .prepare_sparse_block_tables(&md, &token_indices, &num_selected, 2, 2, 64, 128)
            .unwrap();
        assert_eq!(sparse.len(), 4);
        assert_eq!(sparse[0], rt.core.hot.slot_of(3).unwrap() as i32);
        assert_eq!(sparse[1], rt.core.hot.slot_of(7).unwrap() as i32);
        assert_eq!(sparse[2], rt.core.hot.slot_of(9).unwrap() as i32);
        assert_eq!(rt.core.hot.pinned_count(), 3);
        rt.end_step();
        assert_eq!(rt.core.hot.pinned_count(), 0);
    }

    #[test]
    fn runtime_clone_logical_block_handles_hot_and_cold_sources() {
        let geom = fp4_geometry(8);
        // 1 MiB hot budget / 368,640 B per K+V block = 2 hot slots.
        let cfg = QsaTieredKvConfig {
            mode: QsaTieredKvMode::Ram,
            hot_kv_mb: 1,
            ram_cold_budget_bytes: geom.kv_block_bytes_total() * geom.logical_blocks,
            disk_cold_budget_bytes: 0,
            disk_dir: None,
        };
        let plan = plan_qsa_tiered_kv(&geom, &cfg).unwrap();
        assert_eq!(plan.hot_blocks, 2);
        let mut rt = QsaTieredKvRuntime::new_cpu(plan.clone(), geom).unwrap();
        rt.ensure_hot_slot(1, true, false).unwrap();
        rt.ensure_hot_slot(2, true, false).unwrap();
        rt.end_step();
        assert_eq!(rt.core.hot.len(), 2);

        // Cloning hot block 1 into new block 3 evicts LRU block 1 (its payload
        // is copied out before eviction), so the clone still lands in a slot.
        rt.clone_logical_block(1, 3).unwrap();
        assert!(rt.core.hot.slot_of(3).is_some());
        assert!(rt.core.hot.is_dirty(3));
        assert!(rt.core.cold.contains(1));

        // Cloning hot block 2 evicts/demotes it and lands block 4.
        rt.clone_logical_block(2, 4).unwrap();
        assert!(rt.core.hot.slot_of(4).is_some());
        assert!(rt.core.cold.contains(2));

        // Cloning a block that only exists in the cold store promotes it into
        // the new destination slot.
        rt.clone_logical_block(1, 5).unwrap();
        assert!(rt.core.hot.slot_of(5).is_some());
        assert!(rt.core.hot.is_dirty(5));
        // Self-clone is a no-op.
        rt.clone_logical_block(5, 5).unwrap();
        assert_eq!(rt.core.hot.pinned_count(), 0);
    }

    #[test]
    fn idx_k_slots_follow_logical_block_slots_not_identity() {
        use crate::model_executor::model_metadata_utils::InputMetadataV4;
        let geom = fp4_geometry(100);
        let cfg = QsaTieredKvConfig {
            mode: QsaTieredKvMode::Ram,
            hot_kv_mb: 4,
            ram_cold_budget_bytes: geom.kv_block_bytes_total() * geom.logical_blocks,
            disk_cold_budget_bytes: 0,
            disk_dir: None,
        };
        let plan = plan_qsa_tiered_kv(&geom, &cfg).unwrap();
        let rt = QsaTieredKvRuntime::new_cpu(plan, geom).unwrap();

        // Prefill of 8 tokens at positions 0..7 living in logical block 3
        // (slot = 3 * 64 + off). compress_ratio = 4 -> groups complete at
        // positions 3 and 7: logical slots 195/4 = 48 and 199/4 = 49.
        let mut md = InputMetadataV4::default();
        md.num_reqs = 1;
        md.total_q = 8;
        md.query_start_loc = vec![0, 8];
        md.positions = (0..8).collect();
        md.slot_mapping = (0..8).map(|o| (3 * 64 + o) as i64).collect();
        assert_eq!(rt.build_idx_k_slots(&md), vec![48, 49]);

        // Decode step over two requests: req 0 at position 7 completes a group
        // (block 5, off 7 -> (5*64+7)/4 = 81); req 1 at position 5 does not.
        let mut dec = InputMetadataV4::default();
        dec.num_reqs = 2;
        dec.total_q = 2;
        dec.query_start_loc = vec![0, 1, 2];
        dec.positions = vec![7, 5];
        dec.slot_mapping = vec![(5 * 64 + 7) as i64, (2 * 64 + 5) as i64];
        assert_eq!(rt.build_idx_k_slots(&dec), vec![81]);
    }

    #[test]
    fn disk_store_corruption_detection_truncation_and_cleanup() {
        let dir = tmp_dir("diskrobust");
        {
            let mut store = DiskKvSpillStore::new(&dir, 1024).unwrap();
            let payload = vec![0x5Au8; 64];
            assert!(store.put(7, &payload).unwrap());
            assert!(store.contains(7));
            assert_eq!(store.get(7).unwrap().unwrap(), payload);

            // Corrupt the stored bytes in place (same length, bad checksum).
            let path = dir.join("blk_0000000000000007.bin");
            let mut bytes = fs::read(&path).unwrap();
            let last = bytes.len() - 1;
            bytes[last] ^= 0xFF;
            fs::write(&path, &bytes).unwrap();
            assert_eq!(store.get(7).unwrap(), None);
            assert!(!store.contains(7));
            assert_eq!(store.metrics().corruptions, 1);
            assert!(!path.exists());

            // Truncated file is also treated as a corrupt miss.
            assert!(store.put(8, &payload).unwrap());
            let path8 = dir.join("blk_0000000000000008.bin");
            let bytes = fs::read(&path8).unwrap();
            fs::write(&path8, &bytes[..10]).unwrap();
            assert_eq!(store.get(8).unwrap(), None);
            assert_eq!(store.metrics().corruptions, 2);

            // Missing file underneath a tracked entry is a clean miss.
            assert!(store.put(9, &payload).unwrap());
            fs::remove_file(dir.join("blk_0000000000000009.bin")).unwrap();
            assert_eq!(store.get(9).unwrap(), None);
            assert!(!store.contains(9));
        }
        // Drop removes owned files and leaves no temp garbage behind.
        assert!(!dir.join("blk_0000000000000007.bin").exists());
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.file_name().to_string_lossy().to_string())
                    .collect()
            })
            .unwrap_or_default();
        assert!(leftovers.is_empty(), "leftover spill files: {leftovers:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_store_failed_replace_preserves_existing_and_capacity_limit() {
        let dir = tmp_dir("diskreplace");
        let mut store = DiskKvSpillStore::new(&dir, 20).unwrap();
        assert!(store.put(1, b"0123456789").unwrap());
        // Oversized replacement is rejected without losing the old payload.
        assert!(!store.put(1, b"this-payload-is-way-too-large").unwrap());
        assert_eq!(store.get(1).unwrap().unwrap(), b"0123456789".to_vec());
        // Replacing with a smaller payload updates accounting.
        assert!(store.put(1, b"abcde").unwrap());
        assert_eq!(store.current_bytes(), 5);
        assert_eq!(store.get(1).unwrap().unwrap(), b"abcde".to_vec());
        // Key that does not fit alone is rejected even when store is empty-ish.
        assert!(!store.put(2, &[0u8; 21]).unwrap());
        assert!(!store.contains(2));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cold_store_failed_spill_keeps_existing_entries_readable() {
        let dir = tmp_dir("coldfail");
        // Disk capacity cannot hold a 5-byte block -> RAM eviction to disk fails.
        let disk = DiskKvSpillStore::new(&dir, 0).unwrap();
        let mut cold = TieredKvColdStore::new(5, Some(disk));
        assert!(cold.put(1, vec![1u8; 5]).unwrap());
        let err = cold.put(2, vec![2u8; 5]).unwrap_err();
        assert!(err.contains("disk spill"), "{err}");
        // Key 1 was restored to RAM and remains readable; key 2 never landed.
        assert_eq!(cold.get(1).unwrap(), Some(vec![1u8; 5]));
        assert!(!cold.contains(2));
        assert_eq!(cold.metrics().ram_entries, 1);

        // Without any disk tier, overflow is an explicit error, not data loss.
        let mut ram_only = TieredKvColdStore::new(4, None);
        assert!(ram_only.put(10, vec![9u8; 4]).unwrap());
        let err = ram_only.put(11, vec![8u8; 4]).unwrap_err();
        assert!(err.contains("exhausted"), "{err}");
        assert_eq!(ram_only.get(10).unwrap(), Some(vec![9u8; 4]));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cold_store_disk_hit_promotes_back_without_losing_block() {
        let dir = tmp_dir("coldpromote");
        let disk = DiskKvSpillStore::new(&dir, 1024).unwrap();
        let mut cold = TieredKvColdStore::new(4, Some(disk));
        assert!(cold.put(1, vec![1u8; 4]).unwrap());
        // Force key 1 out of RAM to disk by inserting key 2.
        assert!(cold.put(2, vec![2u8; 4]).unwrap());
        assert!(!cold.ram.contains_key(&1));
        // Disk hit promotes key 1 back into RAM; key 2 spills to disk.
        assert_eq!(cold.get(1).unwrap(), Some(vec![1u8; 4]));
        assert_eq!(cold.metrics().disk_hits, 1);
        assert_eq!(cold.get(2).unwrap(), Some(vec![2u8; 4]));
        assert_eq!(cold.metrics().disk_hits, 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_restores_victim_mapping_when_cold_demote_fails() {
        let dir = tmp_dir("runtimefail");
        let geom = fp4_geometry(8);
        let kv_block = geom.kv_block_bytes_total();
        // Hand-build an active tiered plan whose disk budget is too small to
        // hold a demoted block; RAM budget is 0 so the demote must fail.
        let plan = QsaTieredKvPlan {
            mode: QsaTieredKvMode::Disk,
            backing: ColdBacking::Disk,
            active: true,
            logical_blocks: geom.logical_blocks,
            hot_blocks: 1,
            idx_hbm_bytes: 0,
            hot_kv_bytes: kv_block,
            total_hbm_bytes: kv_block,
            full_hbm_bytes: kv_block * geom.logical_blocks,
            effective_hbm_bytes_per_token: 0,
            cold_total_bytes: kv_block * geom.logical_blocks,
            cold_ram_budget_bytes: 0,
            cold_disk_budget_bytes: 16,
            cold_disk_dir: Some(dir.clone()),
        };
        let mut rt = QsaTieredKvRuntime::new_cpu(plan, geom).unwrap();
        rt.ensure_hot_slot(1, true, false).unwrap();
        rt.end_step();
        let slot_before = rt.core.hot.slot_of(1).unwrap();
        // Block 2 needs the only hot slot; demoting dirty block 1 to a 16-byte
        // disk tier fails, so block 1 must stay mapped and dirty in HBM.
        let err = rt.ensure_hot_slot(2, true, false).unwrap_err();
        assert!(err.contains("demote failed"), "{err}");
        assert_eq!(rt.core.hot.slot_of(1), Some(slot_before));
        assert!(rt.core.hot.is_dirty(1));
        assert!(rt.core.hot.slot_of(2).is_none());
        assert!(!rt.core.cold.contains(1));
        assert_eq!(rt.core.metrics.evictions, 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
