//! Pressure-adaptive Host RAM + Disk secondary KV tier.
//!
//! The primary KV pool stays on the GPU and the decode fast path (CUDA graphs,
//! MTP-2, no host syncs) is untouched while the working set fits in HBM. This
//! module owns the *secondary* tier that cold KV block payloads (evicted
//! prefix-cache blocks or explicitly spilled inactive blocks) move into when
//! the GPU needs the space:
//!
//! * a bounded, LRU-K host RAM cache (`DRAGHAENGINE_HOST_KV_MB`, default off;
//!   `auto` in the `perf` profile derives a safe budget from currently
//!   available system RAM and re-derives it under host memory pressure);
//! * an optional file-backed disk tier (`DiskKvSpillStore`, atomic temp file +
//!   checksum header) that catches RAM overflows; failures fall back to
//!   dropping a cache entry, never to corrupting or failing the model step;
//! * error-safe, transactional replacement: a failed disk write, a full disk,
//!   a corrupt spill file or a poisoned lock never loses a block that is still
//!   resident in RAM and never turns into silent garbage on restore.
//!
//! Env knobs (read directly so they work even when unset in the profile
//! snapshot):
//! * `DRAGHAENGINE_HOST_KV_MB`: `off` | `auto` | integer MiB. Absent => `auto` when
//!   `DRAGHAENGINE_PROFILE=perf` (or `DRAGHAENGINE_KV_PRESSURE_ADAPTIVE=1`), else off.
//! * `DRAGHAENGINE_HOST_KV_RAM_FRACTION` (default 0.25), `.RAM_RESERVE_MB`
//!   (default 4096), `.AUTO_MAX_MB` (default 16384): auto RAM budget.
//! * `DRAGHAENGINE_HOST_KV_DISK`: `off` disables the disk tier; `on` forces it on
//!   (auto mode enables it by default).
//! * `DRAGHAENGINE_HOST_KV_DISK_DIR` / `DRAGHAENGINE_OFFLOAD_DISK_DIR` and
//!   `DRAGHAENGINE_KV_DISK_BUDGET_MB` (default 16384): disk directory and budget.
//!   The directory is created lazily on the first disk spill and its own files
//!   are removed on drop.

use crate::worker::qsa_tiered_kv::DiskKvSpillStore;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Environment variable configuring the Host-RAM secondary KV offload pool.
pub const ENV_HOST_KV_MB: &str = "DRAGHAENGINE_HOST_KV_MB";
const ENV_HOST_KV_RAM_FRACTION: &str = "DRAGHAENGINE_HOST_KV_RAM_FRACTION";
const ENV_HOST_KV_RAM_RESERVE_MB: &str = "DRAGHAENGINE_HOST_KV_RAM_RESERVE_MB";
const ENV_HOST_KV_AUTO_MAX_MB: &str = "DRAGHAENGINE_HOST_KV_AUTO_MAX_MB";
const ENV_HOST_KV_DISK: &str = "DRAGHAENGINE_HOST_KV_DISK";
const ENV_HOST_KV_DISK_DIR: &str = "DRAGHAENGINE_HOST_KV_DISK_DIR";
const ENV_OFFLOAD_DISK_DIR: &str = "DRAGHAENGINE_OFFLOAD_DISK_DIR";
const ENV_KV_DISK_BUDGET_MB: &str = "DRAGHAENGINE_KV_DISK_BUDGET_MB";
const ENV_HOST_KV_DISK_MB: &str = "DRAGHAENGINE_HOST_KV_DISK_MB";
const ENV_KV_PRESSURE_ADAPTIVE: &str = "DRAGHAENGINE_KV_PRESSURE_ADAPTIVE";

const DEFAULT_DISK_BUDGET_MB: usize = 16_384;
const DEFAULT_AUTO_MAX_MB: usize = 16_384;
const DEFAULT_RAM_RESERVE_MB: usize = 4_096;
const DEFAULT_RAM_FRACTION: f64 = 0.25;

/// Telemetry for the secondary system-RAM + disk KV offload tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostKvOffloadMetrics {
    pub host_kv_hits: u64,
    pub host_kv_promotions: u64,
    pub host_kv_demotions: u64,
    pub prefix_hit_blocks: u64,
    pub host_evictions: u64,
    pub current_bytes: usize,
    pub capacity_bytes: usize,
    pub cached_blocks: usize,
    /// Payloads spilled from the RAM tier to disk.
    pub disk_spills: u64,
    /// Blocks promoted back into RAM from the disk tier.
    pub disk_promotions: u64,
    /// Disk I/O, capacity or lock errors observed (all handled as miss/drop).
    pub disk_errors: u64,
    /// Corrupt or truncated spill files detected and evicted as misses.
    pub disk_corruptions: u64,
    /// Entries dropped because no RAM/disk capacity was available.
    pub host_kv_dropped: u64,
    pub pinned_blocks: usize,
    pub disk_bytes: usize,
    pub disk_capacity_bytes: usize,
    pub disk_entries: usize,
    pub auto_ram: bool,
    pub disk_enabled: bool,
}

#[derive(Debug, Clone)]
struct HostKvEntry {
    content_hash: u64,
    prefix_depth: usize,
    priority: u8,
    payload: Vec<u8>,
    hit_count: u64,
    recent_accesses: VecDeque<u64>,
    pinned: bool,
}

impl HostKvEntry {
    fn touch(&mut self, clock: u64, k: usize) {
        self.hit_count = self.hit_count.saturating_add(1);
        let cap = k.max(1);
        if self.recent_accesses.len() >= cap {
            self.recent_accesses.pop_front();
        }
        self.recent_accesses.push_back(clock);
    }

    fn score(&self, k: usize) -> (u8, u8, usize, u64, u64) {
        let hit_tier = u8::from(self.hit_count >= k.max(1) as u64);
        let inv_depth = usize::MAX - self.prefix_depth;
        let kth = if self.recent_accesses.len() < k.max(1) {
            0
        } else {
            self.recent_accesses[self.recent_accesses.len() - k.max(1)]
        };
        let last = self.recent_accesses.back().copied().unwrap_or(0);
        (self.priority, hit_tier, inv_depth, kth, last)
    }
}

#[derive(Debug, Clone)]
struct AutoRamBudget {
    fraction: f64,
    max_bytes: usize,
    reserve_bytes: usize,
}

fn compute_auto_capacity(
    available_bytes: u64,
    fraction: f64,
    reserve_bytes: usize,
    max_bytes: usize,
) -> usize {
    let available = available_bytes as f64;
    let reserve = reserve_bytes as f64;
    let usable = (available - reserve).max(0.0);
    let budget = (usable * fraction).min(max_bytes as f64);
    budget.max(0.0).min(usize::MAX as f64) as usize
}

impl AutoRamBudget {
    fn capacity(&self) -> Option<usize> {
        let available = system_available_ram_bytes()?;
        Some(compute_auto_capacity(
            available,
            self.fraction,
            self.reserve_bytes,
            self.max_bytes,
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostKvModeSpec {
    Off,
    Auto,
    Fixed(usize),
}

/// Parse the `DRAGHAENGINE_HOST_KV_MB` value with profile/adaptive fallback.
fn parse_host_kv_mode(raw: Option<&str>, default_auto: bool) -> HostKvModeSpec {
    match raw {
        None => {
            if default_auto {
                HostKvModeSpec::Auto
            } else {
                HostKvModeSpec::Off
            }
        }
        Some(value) => {
            let trimmed = value.trim();
            if let Ok(mb) = trimmed.parse::<usize>() {
                if mb == 0 {
                    HostKvModeSpec::Off
                } else {
                    HostKvModeSpec::Fixed(mb)
                }
            } else {
                match trimmed.to_ascii_lowercase().as_str() {
                    "auto" | "on" | "true" | "yes" | "enabled" => HostKvModeSpec::Auto,
                    "off" | "none" | "false" | "no" | "disabled" | "" => HostKvModeSpec::Off,
                    _ => {
                        if default_auto {
                            HostKvModeSpec::Auto
                        } else {
                            HostKvModeSpec::Off
                        }
                    }
                }
            }
        }
    }
}

/// Bounded Host-RAM + optional disk secondary KV offload pool working strictly
/// in tandem with GPU VRAM (never substituting GPU attention compute).
#[derive(Debug, Clone)]
pub struct HostKvOffloadPool {
    capacity_bytes: usize,
    auto_ram: Option<AutoRamBudget>,
    current_bytes: usize,
    lru_k: usize,
    clock: u64,
    entries: HashMap<u64, HostKvEntry>,
    /// Hashes explicitly pinned by callers (protected from RAM eviction).
    pinned_hashes: HashSet<u64>,
    disk_dir: Option<PathBuf>,
    disk_budget_bytes: usize,
    disk_enabled_config: bool,
    disk: Option<Arc<Mutex<DiskKvSpillStore>>>,
    disk_init_failed: bool,
    disk_last_error: Option<String>,
    last_auto_refresh: Option<std::time::Instant>,
    metrics: HostKvOffloadMetrics,
}

impl Default for HostKvOffloadPool {
    fn default() -> Self {
        Self::new(0)
    }
}

impl HostKvOffloadPool {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            auto_ram: None,
            current_bytes: 0,
            lru_k: 2,
            clock: 0,
            entries: HashMap::new(),
            pinned_hashes: HashSet::new(),
            disk_dir: None,
            disk_budget_bytes: 0,
            disk_enabled_config: false,
            disk: None,
            disk_init_failed: false,
            disk_last_error: None,
            last_auto_refresh: None,
            metrics: HostKvOffloadMetrics {
                capacity_bytes,
                ..Default::default()
            },
        }
    }

    /// Construct from environment (see module docs for knobs/defaults).
    pub fn from_env() -> Self {
        let profile = std::env::var("DRAGHAENGINE_PROFILE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let adaptive = std::env::var(ENV_KV_PRESSURE_ADAPTIVE)
            .ok()
            .and_then(|v| parse_bool(&v));
        let default_auto = adaptive.unwrap_or(profile == "perf");
        let raw = std::env::var(ENV_HOST_KV_MB).ok();
        let mode = parse_host_kv_mode(raw.as_deref(), default_auto);
        let (use_auto, explicit_fixed) = match mode {
            HostKvModeSpec::Off => (false, 0),
            HostKvModeSpec::Auto => (true, 0),
            HostKvModeSpec::Fixed(mb) => (false, mb.saturating_mul(1024 * 1024)),
        };
        let auto_ram = if use_auto {
            Some(AutoRamBudget {
                fraction: std::env::var(ENV_HOST_KV_RAM_FRACTION)
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v > 0.0 && *v <= 0.9)
                    .unwrap_or(DEFAULT_RAM_FRACTION),
                max_bytes: std::env::var(ENV_HOST_KV_AUTO_MAX_MB)
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(DEFAULT_AUTO_MAX_MB)
                    .saturating_mul(1024 * 1024),
                reserve_bytes: std::env::var(ENV_HOST_KV_RAM_RESERVE_MB)
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(DEFAULT_RAM_RESERVE_MB)
                    .saturating_mul(1024 * 1024),
            })
        } else {
            None
        };
        let initial_capacity = if let Some(auto) = &auto_ram {
            auto.capacity().unwrap_or(0)
        } else {
            explicit_fixed
        };

        // Disk tier configuration.
        let disk_flag = std::env::var(ENV_HOST_KV_DISK)
            .ok()
            .and_then(|v| parse_bool(&v));
        let disk_dir_explicit = std::env::var(ENV_HOST_KV_DISK_DIR)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| {
                std::env::var(ENV_OFFLOAD_DISK_DIR)
                    .ok()
                    .filter(|v| !v.trim().is_empty())
            });
        let disk_budget_explicit = std::env::var(ENV_HOST_KV_DISK_MB)
            .ok()
            .or_else(|| std::env::var(ENV_KV_DISK_BUDGET_MB).ok())
            .and_then(|v| v.trim().parse::<usize>().ok());
        let disk_wanted = match disk_flag {
            Some(false) => false,
            Some(true) => true,
            None => auto_ram.is_some() || disk_dir_explicit.is_some() || disk_budget_explicit.is_some(),
        };
        let disk_budget_bytes = disk_budget_explicit
            .unwrap_or(DEFAULT_DISK_BUDGET_MB)
            .saturating_mul(1024 * 1024);
        let disk_dir = if disk_wanted && disk_budget_bytes > 0 {
            disk_dir_explicit
                .map(PathBuf::from)
                .or_else(|| {
                    Some(std::env::temp_dir().join(format!(
                        "dragha_engine_host_kv_spill_{}",
                        std::process::id()
                    )))
                })
        } else {
            None
        };

        let mut pool = Self::new(initial_capacity);
        pool.auto_ram = auto_ram;
        pool.disk_dir = disk_dir;
        pool.disk_budget_bytes = if disk_wanted { disk_budget_bytes } else { 0 };
        pool.disk_enabled_config = disk_wanted && disk_budget_bytes > 0;
        pool.sync_gauge_metrics();
        if pool.metrics.auto_ram || pool.disk_enabled_config {
            log_info(&format!(
                "host KV offload tier: auto_ram={} ram_capacity={} MiB ram_fraction={:?} disk={} dir={:?} disk_budget={} MiB",
                pool.metrics.auto_ram,
                pool.capacity_bytes / (1024 * 1024),
                pool.auto_ram.as_ref().map(|a| a.fraction),
                pool.metrics.disk_enabled,
                pool.disk_dir,
                pool.disk_budget_bytes / (1024 * 1024),
            ));
        }
        pool
    }

    /// Configure an explicit disk tier (used by tests and callers that want
    /// disk offload without environment variables). No directory is created
    /// until the first spill.
    pub fn with_disk(mut self, dir: impl Into<PathBuf>, budget_bytes: usize) -> Self {
        self.disk_dir = Some(dir.into());
        self.disk_budget_bytes = budget_bytes;
        self.disk_enabled_config = budget_bytes > 0;
        self.disk = None;
        self.disk_init_failed = false;
        self.sync_gauge_metrics();
        self
    }

    /// Explicitly configure RAM capacity, disabling auto sizing.
    pub fn set_capacity_bytes(&mut self, capacity_bytes: usize) {
        self.auto_ram = None;
        self.shrink_or_grow_to(capacity_bytes);
    }

    /// Disable all host KV offload storage (RAM and disk).
    pub fn disable(&mut self) {
        self.auto_ram = None;
        self.shrink_or_grow_to(0);
        self.disk_dir = None;
        self.disk_budget_bytes = 0;
        self.disk_enabled_config = false;
        self.disk = None;
        self.disk_init_failed = false;
        self.sync_gauge_metrics();
    }

    fn shrink_or_grow_to(&mut self, new_capacity: usize) {
        self.capacity_bytes = new_capacity;
        self.metrics.capacity_bytes = new_capacity;
        while self.current_bytes > self.capacity_bytes {
            if !self.evict_victim(None) {
                break;
            }
        }
        self.sync_gauge_metrics();
    }

    /// Recompute the auto RAM budget from current system memory. Shrinks by
    /// evicting LRU entries (spilling to disk when enabled).
    pub fn refresh_auto_capacity(&mut self) {
        self.last_auto_refresh = Some(std::time::Instant::now());
        self.refresh_auto_capacity_inner();
    }

    fn refresh_auto_capacity_throttled(&mut self) {
        if self.auto_ram.is_none() {
            return;
        }
        let due = self
            .last_auto_refresh
            .map(|t| t.elapsed() >= std::time::Duration::from_millis(250))
            .unwrap_or(true);
        if due {
            self.last_auto_refresh = Some(std::time::Instant::now());
            self.refresh_auto_capacity_inner();
        }
    }

    fn refresh_auto_capacity_inner(&mut self) {
        if let Some(auto) = &self.auto_ram {
            if let Some(new_cap) = auto.capacity() {
                if new_cap != self.capacity_bytes {
                    let old = self.capacity_bytes;
                    let cap = new_cap;
                    self.shrink_or_grow_to(cap);
                    if old != cap {
                        log_info(&format!(
                            "host KV auto RAM budget adjusted: {} MiB -> {} MiB",
                            old / (1024 * 1024),
                            cap / (1024 * 1024)
                        ));
                    }
                }
            }
        }
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// True when the pool can store blocks (RAM capacity or disk tier).
    pub fn is_enabled(&self) -> bool {
        self.capacity_bytes > 0 || (self.disk_enabled_config && self.disk_budget_bytes > 0)
    }

    pub fn contains(&self, content_hash: u64) -> bool {
        if self.entries.contains_key(&content_hash) {
            return true;
        }
        self.disk.as_ref().is_some_and(|disk| {
            disk.lock()
                .map(|d| d.contains(content_hash))
                .unwrap_or(false)
        })
    }

    pub fn pin(&mut self, content_hash: u64) {
        self.pinned_hashes.insert(content_hash);
        if let Some(entry) = self.entries.get_mut(&content_hash) {
            entry.pinned = true;
        }
        self.sync_gauge_metrics();
    }

    pub fn unpin(&mut self, content_hash: u64) {
        self.pinned_hashes.remove(&content_hash);
        if let Some(entry) = self.entries.get_mut(&content_hash) {
            entry.pinned = false;
        }
        self.sync_gauge_metrics();
    }

    pub fn record_vram_prefix_hit_blocks(&mut self, count: u64) {
        self.metrics.prefix_hit_blocks = self.metrics.prefix_hit_blocks.saturating_add(count);
    }

    pub fn metrics(&self) -> HostKvOffloadMetrics {
        let mut m = self.metrics;
        m.current_bytes = self.current_bytes;
        m.capacity_bytes = self.capacity_bytes;
        m.auto_ram = self.auto_ram.is_some();
        m.disk_enabled = self.disk_enabled_config && self.disk_budget_bytes > 0;
        m.disk_capacity_bytes = if m.disk_enabled { self.disk_budget_bytes } else { 0 };
        let disk_entries = if let Some(disk) = &self.disk {
            if let Ok(d) = disk.lock() {
                let dm = d.metrics();
                m.disk_bytes = dm.current_bytes;
                m.disk_entries = dm.entries;
                m.disk_corruptions = m.disk_corruptions.max(dm.corruptions);
                dm.entries
            } else {
                0
            }
        } else {
            m.disk_bytes = 0;
            m.disk_entries = 0;
            0
        };
        m.cached_blocks = self.entries.len() + disk_entries;
        m.pinned_blocks = self.entries.values().filter(|e| e.pinned).count();
        m
    }

    fn sync_gauge_metrics(&mut self) {
        let disk_entries = if let Some(disk) = &self.disk {
            disk.lock().map(|d| d.metrics()).unwrap_or_default()
        } else {
            Default::default()
        };
        self.metrics.current_bytes = self.current_bytes;
        self.metrics.capacity_bytes = self.capacity_bytes;
        self.metrics.disk_bytes = disk_entries.current_bytes;
        self.metrics.disk_entries = disk_entries.entries;
        self.metrics.disk_corruptions = self.metrics.disk_corruptions.max(disk_entries.corruptions);
        self.metrics.disk_capacity_bytes = if self.disk_enabled_config {
            self.disk_budget_bytes
        } else {
            0
        };
        self.metrics.cached_blocks = self.entries.len() + disk_entries.entries;
        self.metrics.pinned_blocks = self.entries.values().filter(|e| e.pinned).count();
        self.metrics.auto_ram = self.auto_ram.is_some();
        self.metrics.disk_enabled = self.disk_enabled_config && self.disk_budget_bytes > 0;
    }

    fn next_clock(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn ensure_disk(&mut self) -> bool {
        if self.disk.is_some() {
            return true;
        }
        if !self.disk_enabled_config || self.disk_budget_bytes == 0 || self.disk_init_failed {
            return false;
        }
        let Some(dir) = self.disk_dir.clone() else {
            return false;
        };
        match DiskKvSpillStore::new(&dir, self.disk_budget_bytes) {
            Ok(store) => {
                self.disk = Some(Arc::new(Mutex::new(store)));
                true
            }
            Err(e) => {
                self.disk_init_failed = true;
                self.disk_last_error = Some(e.clone());
                self.metrics.disk_errors = self.metrics.disk_errors.saturating_add(1);
                log_warn(&format!("host KV disk tier disabled: {e}"));
                false
            }
        }
    }

    fn disk_put(&mut self, key: u64, payload: &[u8]) -> Result<bool, String> {
        if !self.ensure_disk() {
            return Ok(false);
        }
        let disk = self.disk.as_ref().expect("ensure_disk").clone();
        let mut guard = disk
            .lock()
            .map_err(|_| "KV disk spill store lock poisoned".to_string())?;
        let result = guard.put(key, payload);
        drop(guard);
        if let Err(e) = &result {
            self.metrics.disk_errors = self.metrics.disk_errors.saturating_add(1);
            self.disk_last_error = Some(e.clone());
            log_warn(&format!("host KV disk spill failed: {e}"));
        }
        result
    }

    fn disk_get(&mut self, key: u64) -> Result<Option<Vec<u8>>, String> {
        if self.disk.is_none() {
            return Ok(None);
        }
        let disk = self.disk.as_ref().expect("checked").clone();
        let mut guard = disk
            .lock()
            .map_err(|_| "KV disk spill store lock poisoned".to_string())?;
        let result = guard.get(key);
        drop(guard);
        match &result {
            Err(e) => {
                self.metrics.disk_errors = self.metrics.disk_errors.saturating_add(1);
                self.disk_last_error = Some(e.clone());
                log_warn(&format!("host KV disk read failed: {e}"));
            }
            Ok(None) => {
                if self.metrics.disk_entries > 0 {
                    // A corrupt/missing file was evicted inside the disk store.
                    self.metrics.disk_corruptions =
                        self.metrics.disk_corruptions.saturating_add(1);
                }
            }
            Ok(Some(_)) => {}
        }
        result
    }

    fn disk_remove(&mut self, key: u64) -> bool {
        let Some(disk) = self.disk.as_ref().cloned() else {
            return false;
        };
        let removed = match disk.lock() {
            Ok(mut d) => d.remove(key),
            Err(_) => {
                self.metrics.disk_errors = self.metrics.disk_errors.saturating_add(1);
                false
            }
        };
        removed
    }

    fn disk_contains(&self, key: u64) -> bool {
        self.disk.as_ref().is_some_and(|disk| {
            disk.lock().map(|d| d.contains(key)).unwrap_or(false)
        })
    }

    /// Evict one unpinned RAM victim (lowest LRU-K score), spilling it to disk
    /// when a disk tier is available; otherwise the entry is dropped.
    fn evict_victim(&mut self, protected: Option<u64>) -> bool {
        let k = self.lru_k;
        let victim = self
            .entries
            .values()
            .filter(|e| !e.pinned && Some(e.content_hash) != protected)
            .min_by_key(|e| e.score(k))
            .map(|e| e.content_hash);
        let Some(hash) = victim else {
            return false;
        };
        let Some(removed) = self.entries.remove(&hash) else {
            return false;
        };
        self.current_bytes = self.current_bytes.saturating_sub(removed.payload.len());
        self.metrics.host_evictions = self.metrics.host_evictions.saturating_add(1);
        let disk_available = self.disk_enabled_config && self.disk_budget_bytes > 0;
        let spilled = if disk_available {
            match self.disk_put(hash, &removed.payload) {
                Ok(true) => {
                    self.metrics.disk_spills = self.metrics.disk_spills.saturating_add(1);
                    true
                }
                Ok(false) | Err(_) => false,
            }
        } else {
            false
        };
        if !spilled {
            self.metrics.host_kv_dropped = self.metrics.host_kv_dropped.saturating_add(1);
        }
        self.sync_gauge_metrics();
        true
    }

    /// Store a payload directly on disk (when RAM cannot hold it, e.g. all
    /// entries pinned or the block exceeds the RAM budget).
    fn store_direct_on_disk(
        &mut self,
        content_hash: u64,
        payload: &[u8],
        _prefix_depth: usize,
        _priority: u8,
    ) -> bool {
        if !self.disk_enabled_config || self.disk_budget_bytes == 0 {
            return false;
        }
        match self.disk_put(content_hash, payload) {
            Ok(true) => {
                // Drop any stale RAM copy of the same block.
                if let Some(old) = self.entries.remove(&content_hash) {
                    self.current_bytes = self.current_bytes.saturating_sub(old.payload.len());
                }
                self.metrics.disk_spills = self.metrics.disk_spills.saturating_add(1);
                self.metrics.host_kv_demotions = self.metrics.host_kv_demotions.saturating_add(1);
                self.sync_gauge_metrics();
                true
            }
            Ok(false) | Err(_) => false,
        }
    }

    /// Demote a VRAM KV block payload into the secondary RAM (then disk) tier.
    ///
    /// Returns `true` when stored in RAM or on disk; `false` (without corrupting
    /// existing entries) when disabled or no capacity can be freed.
    pub fn demote_block(
        &mut self,
        content_hash: u64,
        payload: Vec<u8>,
        prefix_depth: usize,
        priority: u8,
    ) -> bool {
        let len = payload.len();
        if len == 0 {
            return false;
        }
        self.refresh_auto_capacity_throttled();
        let ram_cap = self.capacity_bytes;
        let disk_available = self.disk_enabled_config && self.disk_budget_bytes > 0;
        if ram_cap == 0 {
            return self.store_direct_on_disk(content_hash, &payload, prefix_depth, priority);
        }
        if len > ram_cap {
            if disk_available {
                return self.store_direct_on_disk(content_hash, &payload, prefix_depth, priority);
            }
            return false;
        }
        let existing_ram_len = self
            .entries
            .get(&content_hash)
            .map(|e| e.payload.len())
            .unwrap_or(0);
        // Pre-check that enough unpinned bytes exist before evicting anything,
        // so a rejected demotion never shrinks the cache.
        let projected = self
            .current_bytes
            .saturating_sub(existing_ram_len)
            .saturating_add(len);
        if projected > ram_cap {
            let evictable: usize = self
                .entries
                .values()
                .filter(|e| !e.pinned && e.content_hash != content_hash)
                .map(|e| e.payload.len())
                .sum();
            if projected.saturating_sub(evictable) > ram_cap {
                return self.store_direct_on_disk(content_hash, &payload, prefix_depth, priority);
            }
        }
        // Make room while keeping any previous copy of this key intact until
        // the new payload is known to fit.
        while self
            .current_bytes
            .saturating_sub(existing_ram_len)
            .saturating_add(len)
            > ram_cap
        {
            if !self.evict_victim(Some(content_hash)) {
                break;
            }
        }
        if self
            .current_bytes
            .saturating_sub(existing_ram_len)
            .saturating_add(len)
            > ram_cap
        {
            // All resident RAM entries are pinned (or only this key remains):
            // fall back to the disk tier if available, else reject cleanly.
            return self.store_direct_on_disk(content_hash, &payload, prefix_depth, priority);
        }
        if let Some(old) = self.entries.remove(&content_hash) {
            self.current_bytes = self.current_bytes.saturating_sub(old.payload.len());
        }
        let clk = self.next_clock();
        let mut recent = VecDeque::with_capacity(self.lru_k);
        recent.push_back(clk);
        let pinned = self.pinned_hashes.contains(&content_hash);
        self.entries.insert(
            content_hash,
            HostKvEntry {
                content_hash,
                prefix_depth,
                priority,
                payload,
                hit_count: 1,
                recent_accesses: recent,
                pinned,
            },
        );
        self.current_bytes = self.current_bytes.saturating_add(len);
        // RAM now holds the newest copy; remove any stale disk copy.
        if self.disk_contains(content_hash) {
            self.disk_remove(content_hash);
        }
        self.metrics.host_kv_demotions = self.metrics.host_kv_demotions.saturating_add(1);
        self.sync_gauge_metrics();
        true
    }

    /// Look up and return a clone of a cached secondary KV payload for
    /// promotion back to GPU VRAM. RAM entries stay cached; a disk hit is
    /// moved into RAM when space permits (still returned if RAM is full).
    pub fn promote_block(&mut self, content_hash: u64) -> Option<Vec<u8>> {
        self.refresh_auto_capacity_throttled();
        if self.entries.contains_key(&content_hash) {
            let clk = self.next_clock();
            let k = self.lru_k;
            let entry = self.entries.get_mut(&content_hash).expect("checked contains_key");
            entry.touch(clk, k);
            let payload = entry.payload.clone();
            self.metrics.host_kv_hits = self.metrics.host_kv_hits.saturating_add(1);
            self.metrics.host_kv_promotions = self.metrics.host_kv_promotions.saturating_add(1);
            self.metrics.prefix_hit_blocks = self.metrics.prefix_hit_blocks.saturating_add(1);
            self.sync_gauge_metrics();
            return Some(payload);
        }
        let payload = match self.disk_get(content_hash) {
            Ok(Some(p)) => p,
            Ok(None) => return None,
            Err(_) => return None,
        };
        self.metrics.host_kv_hits = self.metrics.host_kv_hits.saturating_add(1);
        self.metrics.host_kv_promotions = self.metrics.host_kv_promotions.saturating_add(1);
        self.metrics.prefix_hit_blocks = self.metrics.prefix_hit_blocks.saturating_add(1);
        self.metrics.disk_promotions = self.metrics.disk_promotions.saturating_add(1);
        // Best-effort cache into RAM. Keep the disk copy until the RAM insert
        // succeeds; if it fails, the block is still returned to the caller and
        // remains on disk.
        let len = payload.len();
        let ram_cap = self.capacity_bytes;
        let had_disk_copy = self.disk_contains(content_hash);
        if ram_cap > 0 && len <= ram_cap {
            let existing_len = self
                .entries
                .get(&content_hash)
                .map(|e| e.payload.len())
                .unwrap_or(0);
            let projected = self
                .current_bytes
                .saturating_sub(existing_len)
                .saturating_add(len);
            let mut can_fit = true;
            if projected > ram_cap {
                let evictable: usize = self
                    .entries
                    .values()
                    .filter(|e| !e.pinned && e.content_hash != content_hash)
                    .map(|e| e.payload.len())
                    .sum();
                if projected.saturating_sub(evictable) > ram_cap {
                    can_fit = false;
                }
            }
            while can_fit
                && self
                    .current_bytes
                    .saturating_sub(existing_len)
                    .saturating_add(len)
                    > ram_cap
            {
                if !self.evict_victim(Some(content_hash)) {
                    can_fit = false;
                    break;
                }
            }
            if can_fit && self.current_bytes.saturating_add(len) <= ram_cap {
                if let Some(old) = self.entries.remove(&content_hash) {
                    self.current_bytes = self.current_bytes.saturating_sub(old.payload.len());
                }
                let clk = self.next_clock();
                let mut recent = VecDeque::with_capacity(self.lru_k);
                recent.push_back(clk);
                let pinned = self.pinned_hashes.contains(&content_hash);
                self.entries.insert(
                    content_hash,
                    HostKvEntry {
                        content_hash,
                        prefix_depth: 0,
                        priority: 0,
                        payload: payload.clone(),
                        hit_count: 2,
                        recent_accesses: recent,
                        pinned,
                    },
                );
                self.current_bytes = self.current_bytes.saturating_add(len);
                if had_disk_copy {
                    self.disk_remove(content_hash);
                }
            }
        }
        self.sync_gauge_metrics();
        Some(payload)
    }

    /// Remove a cached block from both tiers.
    pub fn remove(&mut self, content_hash: u64) -> bool {
        let mut removed = false;
        if let Some(entry) = self.entries.remove(&content_hash) {
            self.current_bytes = self.current_bytes.saturating_sub(entry.payload.len());
            removed = true;
        }
        removed |= self.disk_remove(content_hash);
        self.sync_gauge_metrics();
        removed
    }

    /// Remove every cached block (used on shutdown/tests).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.pinned_hashes.clear();
        self.current_bytes = 0;
        if let Some(disk) = self.disk.as_ref().cloned() {
            if let Ok(mut d) = disk.lock() {
                d.clear();
            }
        }
        self.sync_gauge_metrics();
    }
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "auto" | "enabled" => Some(true),
        "0" | "false" | "off" | "no" | "none" | "disabled" => Some(false),
        _ => None,
    }
}

fn log_info(msg: &str) {
    crate::logger::init_logger("dragha_engine.worker.host_kv").info(file!(), line!(), msg);
}

fn log_warn(msg: &str) {
    crate::logger::init_logger("dragha_engine.worker.host_kv").warning(file!(), line!(), msg);
}

/// Currently available system RAM in bytes, when the platform exposes it.
pub fn system_available_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_meminfo_kb(&content, "MemAvailable:")
            .or_else(|| parse_meminfo_kb(&content, "MemFree:"))
            .map(|kb| kb.saturating_mul(1024))
    }
    #[cfg(windows)]
    {
        windows_mem_status().map(|(_, avail)| avail)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

/// Total physical system RAM in bytes, when the platform exposes it.
pub fn system_total_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_meminfo_kb(&content, "MemTotal:").map(|kb| kb.saturating_mul(1024))
    }
    #[cfg(windows)]
    {
        windows_mem_status().map(|(total, _)| total)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

#[cfg_attr(not(any(test, target_os = "linux")), allow(dead_code))]
fn parse_meminfo_kb(content: &str, key: &str) -> Option<u64> {
    let line = content.lines().find(|l| l.starts_with(key))?;
    let mut parts = line.split_whitespace();
    let _key = parts.next()?;
    parts.next()?.parse::<u64>().ok()
}

#[cfg(windows)]
fn windows_mem_status() -> Option<(u64, u64)> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0).then_some((status.ull_total_phys, status.ull_avail_phys))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn tmp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "dragha_engine_host_kv_{tag}_{}_{}",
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
    fn lru_k_eviction_matches_existing_priority_depth_policy() {
        let mut pool = HostKvOffloadPool::new(20);
        assert!(pool.demote_block(0xAAAA, vec![10u8; 10], 0, 2));
        assert!(pool.demote_block(0xBBBB, vec![11u8; 10], 4, 1));
        // Third block forces eviction: highest priority stays, lower priority
        // evicted first, then deeper prefix (smaller inv_depth score...).
        assert!(pool.demote_block(0xCCCC, vec![12u8; 10], 5, 1));
        assert!(pool.contains(0xAAAA));
        assert!(!pool.contains(0xBBBB));
        assert!(pool.contains(0xCCCC));
        let m = pool.metrics();
        assert_eq!(m.host_kv_demotions, 3);
        assert_eq!(m.host_evictions, 1);
        assert_eq!(m.host_kv_dropped, 1);
        assert_eq!(m.cached_blocks, 2);
        assert_eq!(m.current_bytes, 20);
        assert_eq!(pool.promote_block(0xAAAA).unwrap(), vec![10u8; 10]);
        let m = pool.metrics();
        assert_eq!(m.host_kv_hits, 1);
        assert_eq!(m.host_kv_promotions, 1);
        assert_eq!(m.prefix_hit_blocks, 1);
    }

    #[test]
    fn pinned_entries_are_not_evicted_and_fall_back_to_disk() {
        let dir = tmp_dir("pinned");
        let mut pool = HostKvOffloadPool::new(10).with_disk(&dir, 1024);
        assert!(pool.demote_block(1, vec![1u8; 10], 0, 1));
        pool.pin(1);
        // RAM is full of a pinned block; new block goes directly to disk.
        assert!(pool.demote_block(2, vec![2u8; 10], 0, 1));
        assert!(pool.contains(1));
        assert!(pool.contains(2));
        assert_eq!(pool.metrics().pinned_blocks, 1);
        assert_eq!(pool.metrics().disk_entries, 1);
        assert_eq!(pool.promote_block(1).unwrap(), vec![1u8; 10]);
        assert_eq!(pool.promote_block(2).unwrap(), vec![2u8; 10]);
        // Promoting block 2 from disk into RAM: RAM holds pinned block 1 and now
        // also block 2 (capacity 10 -> block 2 is larger than free RAM, so it
        // stays available on disk and is still returned).
        assert!(pool.contains(1));
        pool.unpin(1);
        pool.pin(2);
        pool.unpin(2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ram_overflow_spills_to_disk_and_promotes_back() {
        let dir = tmp_dir("spill");
        let mut pool = HostKvOffloadPool::new(10).with_disk(&dir, 10 * 1024);
        assert!(pool.demote_block(1, vec![1u8; 10], 0, 1));
        assert!(pool.demote_block(2, vec![2u8; 10], 0, 1));
        let m = pool.metrics();
        assert_eq!(m.disk_spills, 1);
        assert_eq!(m.disk_entries, 1);
        assert_eq!(m.disk_bytes, 10);
        assert_eq!(m.current_bytes, 10);
        assert_eq!(m.cached_blocks, 2);
        // Promote disk-resident block 1; it replaces block 2 in RAM (spilling 2).
        assert_eq!(pool.promote_block(1).unwrap(), vec![1u8; 10]);
        let m = pool.metrics();
        assert_eq!(m.disk_promotions, 1);
        assert_eq!(m.host_kv_promotions, 1);
        assert!(pool.contains(1));
        assert!(pool.contains(2));
        // Directory is created lazily and only owned files are removed on drop.
        drop(pool);
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .map(|rd| rd.flatten().map(|e| e.file_name()).collect())
            .unwrap_or_default();
        assert!(leftovers.is_empty(), "leftover spill files: {leftovers:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_full_spill_degrades_to_drop_and_ram_still_serves() {
        let dir = tmp_dir("full");
        // Disk budget (5 B) is smaller than a 10 B block: spills must fail
        // cleanly, dropping the cache victim while the new block still lands.
        let mut pool = HostKvOffloadPool::new(10).with_disk(&dir, 5);
        assert!(pool.demote_block(1, vec![1u8; 10], 0, 1));
        assert!(pool.demote_block(2, vec![2u8; 10], 0, 1));
        let m = pool.metrics();
        assert_eq!(m.disk_spills, 0);
        assert_eq!(m.host_kv_dropped, 1);
        assert!(pool.contains(2));
        assert!(!pool.contains(1));
        assert!(pool.demote_block(3, vec![3u8; 10], 0, 1));
        assert!(pool.contains(3));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_disk_spill_reads_as_miss_not_garbage() {
        let dir = tmp_dir("corrupt");
        let mut pool = HostKvOffloadPool::new(10).with_disk(&dir, 1024);
        assert!(pool.demote_block(1, vec![1u8; 10], 0, 1));
        assert!(pool.demote_block(2, vec![2u8; 10], 0, 1));
        assert_eq!(pool.metrics().disk_entries, 1);
        // Corrupt the single disk-resident spill file (flip one payload byte).
        let mut corrupted = false;
        if let Ok(rd) = fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let path = entry.path();
                if let Ok(mut bytes) = fs::read(&path) {
                    if !bytes.is_empty() {
                        let last = bytes.len() - 1;
                        bytes[last] ^= 0xFF;
                        let _ = fs::write(&path, &bytes);
                        corrupted = true;
                    }
                }
            }
        }
        assert!(corrupted, "expected a disk spill file");
        // Block 1 was spilled to disk, block 2 is in RAM.
        assert_eq!(pool.promote_block(2).unwrap(), vec![2u8; 10]);
        assert!(pool.promote_block(1).is_none());
        let m = pool.metrics();
        assert!(m.disk_corruptions >= 1, "metrics: {m:?}");
        assert_eq!(m.disk_entries, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shrink_capacity_spills_to_disk_then_reclaims() {
        let dir = tmp_dir("shrink");
        let mut pool = HostKvOffloadPool::new(30).with_disk(&dir, 1024);
        for k in 1..=3 {
            assert!(pool.demote_block(k, vec![k as u8; 10], 0, 1));
        }
        assert_eq!(pool.metrics().current_bytes, 30);
        pool.set_capacity_bytes(10);
        let m = pool.metrics();
        assert_eq!(m.capacity_bytes, 10);
        assert_eq!(m.current_bytes, 10);
        assert_eq!(m.disk_entries, 2);
        assert!(pool.contains(1) && pool.contains(2) && pool.contains(3));
        // All three payloads remain intact across tiers.
        for k in 1..=3u8 {
            assert_eq!(pool.promote_block(k as u64).unwrap(), vec![k; 10]);
        }
        pool.set_capacity_bytes(0);
        assert_eq!(pool.metrics().current_bytes, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn disabled_or_zero_capacity_pool_rejects_cleanly() {
        let mut pool = HostKvOffloadPool::new(0);
        assert!(!pool.is_enabled());
        assert!(!pool.demote_block(1, vec![1u8; 4], 0, 0));
        assert!(pool.promote_block(1).is_none());
        assert!(!pool.contains(1));
        // A payload larger than RAM and no disk is rejected.
        let mut small = HostKvOffloadPool::new(4);
        assert!(!small.demote_block(1, vec![1u8; 5], 0, 0));
        assert!(small.demote_block(1, vec![1u8; 4], 0, 0));
        assert_eq!(small.promote_block(1).unwrap(), vec![1u8; 4]);
    }

    #[test]
    fn host_kv_mode_parsing_precedence_and_fallbacks() {
        assert_eq!(parse_host_kv_mode(None, false), HostKvModeSpec::Off);
        assert_eq!(parse_host_kv_mode(None, true), HostKvModeSpec::Auto);
        assert_eq!(parse_host_kv_mode(Some("0"), true), HostKvModeSpec::Off);
        assert_eq!(parse_host_kv_mode(Some("off"), true), HostKvModeSpec::Off);
        assert_eq!(parse_host_kv_mode(Some("4096"), false), HostKvModeSpec::Fixed(4096));
        assert_eq!(parse_host_kv_mode(Some(" auto "), false), HostKvModeSpec::Auto);
        assert_eq!(parse_host_kv_mode(Some("ON"), false), HostKvModeSpec::Auto);
        assert_eq!(parse_host_kv_mode(Some("bogus"), false), HostKvModeSpec::Off);
        assert_eq!(parse_host_kv_mode(Some("bogus"), true), HostKvModeSpec::Auto);
    }

    #[test]
    fn auto_ram_budget_respects_fraction_reserve_and_cap() {
        let gib = 1024u64 * 1024 * 1024;
        // 24 GiB available, 4 GiB reserve, 25% => 5 GiB, under 16 GiB cap.
        assert_eq!(
            compute_auto_capacity(24 * gib, 0.25, 4 * 1_073_741_824, 16 * 1_073_741_824),
            5 * 1_073_741_824
        );
        // Tiny available memory below reserve clamps to zero (disk tier then).
        assert_eq!(compute_auto_capacity(1 * gib, 0.25, 4 * 1_073_741_824, 16 * 1_073_741_824), 0);
        // Large host is capped by max.
        assert_eq!(
            compute_auto_capacity(512 * gib, 0.25, 4 * 1_073_741_824, 16 * 1_073_741_824),
            16 * 1_073_741_824
        );
    }

    #[test]
    fn meminfo_parser_reads_kib_fields() {
        let sample = "MemTotal:       65712345 kB\nMemFree:         1000 kB\nMemAvailable:    2500000 kB\n";
        assert_eq!(parse_meminfo_kb(sample, "MemTotal:"), Some(65_712_345));
        assert_eq!(parse_meminfo_kb(sample, "MemAvailable:"), Some(2_500_000));
        assert_eq!(parse_meminfo_kb(sample, "Missing:"), None);
    }
}
