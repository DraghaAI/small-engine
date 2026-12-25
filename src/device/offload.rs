//! Tiered GPU-first model placement and VRAM-scarcity CPU/RAM/disk tandem offload.
//!
//! GPU execution is never substituted with CPU-only inference: every valid plan
//! keeps GPU VRAM active (`gpu_vram_bytes > 0`, `gpu_usable_bytes > 0`) and
//! retains the hottest and most latency-sensitive layers on GPU first. When a
//! model exceeds usable GPU VRAM (for example, a 500 GB model on 380 GB VRAM),
//! opt-in offload (`DRAGHAENGINE_ENABLE_VRAM_OFFLOAD=1`) spills only the overflow
//! shards to pinned host RAM and, if needed, disk-backed shards while running
//! CPU+RAM/disk work in tandem with the GPU.

use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Storage tier holding a weight shard at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StorageTier {
    GpuVram,
    PinnedHostRam,
    DiskShard,
}

/// Functional category of a model shard, used for GPU residency priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShardKind {
    Embedding,
    LmHead,
    Attention,
    SharedExpert,
    DenseFfn,
    RoutedExpert,
}

impl ShardKind {
    /// Lower rank stays hotter on GPU first.
    #[inline]
    pub const fn gpu_priority_rank(self) -> u8 {
        match self {
            Self::Embedding | Self::LmHead => 0,
            Self::Attention => 1,
            Self::SharedExpert => 2,
            Self::DenseFfn => 3,
            Self::RoutedExpert => 4,
        }
    }
}

/// Logical weight shard considered by the tiered placement planner.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelWeightShard {
    pub name: String,
    pub layer: usize,
    pub shard_id: usize,
    pub kind: ShardKind,
    pub bytes: u64,
    pub hotness_score: f64,
}

/// Operator configuration and hardware budgets for VRAM-scarcity offload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramOffloadConfig {
    pub enabled: bool,
    pub gpu_vram_bytes: u64,
    pub gpu_usable_bytes: u64,
    pub host_ram_budget_bytes: u64,
    pub disk_budget_bytes: u64,
    pub disk_offload_dir: Option<PathBuf>,
}

impl VramOffloadConfig {
    /// Build a config from live environment variables (`DRAGHAENGINE_ENABLE_VRAM_OFFLOAD`,
    /// `DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB`, `DRAGHAENGINE_OFFLOAD_DISK_DIR`) and detected
    /// hardware capacities.
    pub fn from_env(
        gpu_vram_bytes: u64,
        gpu_usable_bytes: u64,
        detected_host_ram_bytes: u64,
        disk_budget_bytes: u64,
    ) -> Self {
        let enabled = crate::environ::Envs::dragha_engine_enable_vram_offload();
        let host_ram_budget_bytes = match crate::environ::Envs::dragha_engine_offload_ram_budget_gb() {
            Some(gb) if gb.is_finite() && gb >= 0.0 => {
                let requested = (gb * (1024.0 * 1024.0 * 1024.0)).round();
                let capped = if requested >= u64::MAX as f64 {
                    u64::MAX
                } else {
                    requested as u64
                };
                capped.min(detected_host_ram_bytes)
            }
            _ => detected_host_ram_bytes,
        };
        let disk_offload_dir = crate::environ::Envs::dragha_engine_offload_disk_dir()
            .map(|dir| dir.trim().to_string())
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from);
        Self {
            enabled,
            gpu_vram_bytes,
            gpu_usable_bytes,
            host_ram_budget_bytes,
            disk_budget_bytes,
            disk_offload_dir,
        }
    }
}

/// Assignment of a single weight shard to its runtime storage tier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShardPlacement {
    pub shard: ModelWeightShard,
    pub tier: StorageTier,
    pub disk_path: Option<PathBuf>,
}

/// Deterministic placement summary across GPU VRAM, pinned host RAM, and disk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TieredPlacementPlan {
    pub placements: Vec<ShardPlacement>,
    pub gpu_bytes: u64,
    pub ram_bytes: u64,
    pub disk_bytes: u64,
    pub total_model_bytes: u64,
    pub gpu_usable_bytes: u64,
}

impl TieredPlacementPlan {
    /// Returns `true` when overflow shards live in pinned RAM or disk and
    /// require CPU+GPU tandem execution.
    pub fn uses_cpu_tandem(&self) -> bool {
        self.ram_bytes > 0 || self.disk_bytes > 0
    }

    /// Fraction of total model bytes resident on GPU VRAM in `[0.0, 1.0]`.
    pub fn gpu_fraction(&self) -> f64 {
        if self.total_model_bytes == 0 {
            1.0
        } else {
            self.gpu_bytes as f64 / self.total_model_bytes as f64
        }
    }
}

/// Runtime execution policy emitted from [`plan_tiered_placement`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TandemExecutionPolicy {
    pub plan: TieredPlacementPlan,
    /// Always `true`: GPU compute is never disabled or substituted with CPU.
    pub gpu_resident_compute_enabled: bool,
    /// Enabled only when overflow shards spilled to pinned RAM or disk.
    pub cpu_compute_in_tandem: bool,
}

impl TandemExecutionPolicy {
    /// Bridge the placement plan into CUDA HeteroMoE `ExpertStoreLimits`.
    ///
    /// Guarantees non-zero GPU slots and non-zero host pinned budget whenever
    /// routed experts exist so GPU+CPU tandem execution remains enabled without
    /// substituting GPU compute.
    #[cfg(feature = "cuda")]
    pub fn to_expert_store_limits(
        &self,
        geometry: crate::device::cuda::ExpertByteGeometry,
        routed_expert_count: usize,
        gpu_expert_budget_bytes: usize,
        host_expert_budget_bytes: usize,
    ) -> Result<crate::device::cuda::ExpertStoreLimits, String> {
        let per_packed = geometry.packed_bytes().max(1);
        let plan_gpu_experts = self
            .plan
            .placements
            .iter()
            .filter(|p| p.tier == StorageTier::GpuVram && p.shard.kind == ShardKind::RoutedExpert)
            .count();
        let plan_gpu_bytes = self
            .plan
            .placements
            .iter()
            .filter(|p| p.tier == StorageTier::GpuVram && p.shard.kind == ShardKind::RoutedExpert)
            .fold(0usize, |acc, p| acc.saturating_add(p.shard.bytes as usize));
        let overflow_bytes = self
            .plan
            .placements
            .iter()
            .filter(|p| p.tier != StorageTier::GpuVram && p.shard.kind == ShardKind::RoutedExpert)
            .fold(0usize, |acc, p| acc.saturating_add(p.shard.bytes as usize));

        let max_device_bytes = if plan_gpu_bytes > 0 {
            plan_gpu_bytes.min(gpu_expert_budget_bytes.max(per_packed))
        } else {
            gpu_expert_budget_bytes.max(per_packed)
        };
        let max_slots = if plan_gpu_experts > 0 {
            plan_gpu_experts.min(routed_expert_count.max(1))
        } else {
            (max_device_bytes / per_packed).clamp(1, routed_expert_count.max(1))
        };
        let max_pinned_host_bytes = overflow_bytes
            .max(host_expert_budget_bytes)
            .max(per_packed);

        Ok(crate::device::cuda::ExpertStoreLimits {
            max_slots: max_slots.max(1),
            max_device_bytes: max_device_bytes.max(per_packed * 2),
            max_pinned_host_bytes,
        })
    }
}

/// File-backed shard store used when overflow exceeds both GPU VRAM and pinned host RAM.
#[derive(Clone, Debug)]
pub struct DiskShardStore {
    root: PathBuf,
}

impl DiskShardStore {
    /// Open or create the disk offload directory.
    pub fn new(root: impl AsRef<Path>) -> Result<Self, String> {
        let root_path = root.as_ref().to_path_buf();
        fs::create_dir_all(&root_path)
            .map_err(|err| format!("failed to create disk offload dir {}: {err}", root_path.display()))?;
        Ok(Self { root: root_path })
    }

    /// Root directory backing spilled shards.
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn shard_path(&self, name: &str) -> Result<PathBuf, String> {
        if name.is_empty() {
            return Err("disk offload shard name must not be empty".to_string());
        }
        let sanitized: String = name
            .chars()
            .map(|ch| {
                if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
                    ch
                } else {
                    '_'
                }
            })
            .collect();
        if sanitized == "." || sanitized == ".." || sanitized.contains("..") {
            return Err(format!("invalid disk offload shard name {name:?}"));
        }
        Ok(self.root.join(format!("{sanitized}.shard")))
    }

    /// Persist a shard payload to disk and return its path.
    pub fn write_shard(&self, name: &str, data: &[u8]) -> Result<PathBuf, String> {
        let path = self.shard_path(name)?;
        let mut file = File::create(&path)
            .map_err(|err| format!("failed to create shard {}: {err}", path.display()))?;
        file.write_all(data)
            .map_err(|err| format!("failed to write shard {}: {err}", path.display()))?;
        file.sync_all()
            .map_err(|err| format!("failed to sync shard {}: {err}", path.display()))?;
        Ok(path)
    }

    /// Read back a previously spilled shard and verify its byte length.
    pub fn read_shard(&self, name: &str, expected_len: usize) -> Result<Vec<u8>, String> {
        let path = self.shard_path(name)?;
        let mut file = File::open(&path)
            .map_err(|err| format!("failed to open shard {}: {err}", path.display()))?;
        let mut buf = Vec::with_capacity(expected_len);
        file.read_to_end(&mut buf)
            .map_err(|err| format!("failed to read shard {}: {err}", path.display()))?;
        if buf.len() != expected_len {
            return Err(format!(
                "shard {} size mismatch: expected {} bytes, read {} bytes",
                path.display(),
                expected_len,
                buf.len()
            ));
        }
        Ok(buf)
    }

    /// Delete a spilled shard file if present.
    pub fn remove_shard(&self, name: &str) -> Result<(), String> {
        let path = self.shard_path(name)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(format!("failed to remove shard {}: {err}", path.display())),
        }
    }
}

/// Compute a deterministic GPU-first placement across VRAM, pinned host RAM, and disk.
///
/// Fails closed if `gpu_vram_bytes == 0 || gpu_usable_bytes == 0` (CPU cannot
/// substitute for GPU), if the model exceeds usable VRAM when `config.enabled`
/// is `false`, or if RAM + disk budgets cannot hold the overflow.
pub fn plan_tiered_placement(
    shards: &[ModelWeightShard],
    config: &VramOffloadConfig,
) -> Result<TandemExecutionPolicy, String> {
    if config.gpu_vram_bytes == 0 || config.gpu_usable_bytes == 0 {
        return Err(
            "GPU VRAM must be > 0 (usable GPU VRAM must be > 0); CPU execution cannot substitute for GPU"
                .to_string(),
        );
    }
    if config.gpu_usable_bytes > config.gpu_vram_bytes {
        return Err(format!(
            "usable GPU VRAM ({}) cannot exceed physical GPU VRAM ({})",
            config.gpu_usable_bytes, config.gpu_vram_bytes
        ));
    }

    let mut total_model_bytes = 0u64;
    for (idx, shard) in shards.iter().enumerate() {
        if shard.name.trim().is_empty() {
            return Err(format!("weight shard at index {idx} has an empty name"));
        }
        if shard.bytes == 0 {
            return Err(format!("weight shard {} must have bytes > 0", shard.name));
        }
        if !shard.hotness_score.is_finite() {
            return Err(format!(
                "weight shard {} has non-finite hotness_score",
                shard.name
            ));
        }
        total_model_bytes = total_model_bytes
            .checked_add(shard.bytes)
            .ok_or_else(|| "total model byte size overflows u64".to_string())?;
    }

    if total_model_bytes <= config.gpu_usable_bytes {
        let placements = shards
            .iter()
            .cloned()
            .map(|shard| ShardPlacement {
                shard,
                tier: StorageTier::GpuVram,
                disk_path: None,
            })
            .collect();
        return Ok(TandemExecutionPolicy {
            plan: TieredPlacementPlan {
                placements,
                gpu_bytes: total_model_bytes,
                ram_bytes: 0,
                disk_bytes: 0,
                total_model_bytes,
                gpu_usable_bytes: config.gpu_usable_bytes,
            },
            gpu_resident_compute_enabled: true,
            cpu_compute_in_tandem: false,
        });
    }

    if !config.enabled {
        let deficit = total_model_bytes - config.gpu_usable_bytes;
        return Err(format!(
            "model requires {total_model_bytes} bytes ({:.2} GiB) which exceeds usable GPU VRAM {} bytes ({:.2} GiB) by {deficit} bytes ({:.2} GiB); set DRAGHAENGINE_ENABLE_VRAM_OFFLOAD=1 to run GPU+CPU/RAM/disk tandem offload",
            total_model_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            config.gpu_usable_bytes,
            config.gpu_usable_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            deficit as f64 / (1024.0 * 1024.0 * 1024.0),
        ));
    }

    let mut order: Vec<usize> = (0..shards.len()).collect();
    order.sort_by(|&a, &b| {
        let sa = &shards[a];
        let sb = &shards[b];
        sa.kind
            .gpu_priority_rank()
            .cmp(&sb.kind.gpu_priority_rank())
            .then_with(|| sb.hotness_score.total_cmp(&sa.hotness_score))
            .then_with(|| sa.layer.cmp(&sb.layer))
            .then_with(|| sa.shard_id.cmp(&sb.shard_id))
            .then_with(|| sa.name.cmp(&sb.name))
    });

    let mut placed_by_index: Vec<Option<ShardPlacement>> = vec![None; shards.len()];
    let mut gpu_used = 0u64;
    let mut ram_used = 0u64;
    let mut disk_used = 0u64;
    let store = config
        .disk_offload_dir
        .as_ref()
        .map(DiskShardStore::new)
        .transpose()?;

    for idx in order {
        let shard = shards[idx].clone();
        if gpu_used.saturating_add(shard.bytes) <= config.gpu_usable_bytes {
            gpu_used += shard.bytes;
            placed_by_index[idx] = Some(ShardPlacement {
                shard,
                tier: StorageTier::GpuVram,
                disk_path: None,
            });
        } else if ram_used.saturating_add(shard.bytes) <= config.host_ram_budget_bytes {
            ram_used += shard.bytes;
            placed_by_index[idx] = Some(ShardPlacement {
                shard,
                tier: StorageTier::PinnedHostRam,
                disk_path: None,
            });
        } else if let Some(ref disk_store) = store {
            if disk_used.saturating_add(shard.bytes) > config.disk_budget_bytes {
                return Err(format!(
                    "VRAM-scarcity offload overflow: shard {} ({} bytes) exceeds remaining disk budget (used {disk_used} / {} bytes)",
                    shard.name, shard.bytes, config.disk_budget_bytes
                ));
            }
            disk_used += shard.bytes;
            let disk_path = disk_store.shard_path(&shard.name)?;
            placed_by_index[idx] = Some(ShardPlacement {
                shard,
                tier: StorageTier::DiskShard,
                disk_path: Some(disk_path),
            });
        } else {
            return Err(format!(
                "VRAM-scarcity offload exhausted pinned host RAM ({ram_used} / {} bytes) and no DRAGHAENGINE_OFFLOAD_DISK_DIR is configured for shard {} ({} bytes)",
                config.host_ram_budget_bytes, shard.name, shard.bytes
            ));
        }
    }

    let any_shard_fits_gpu = shards.iter().any(|s| s.bytes <= config.gpu_usable_bytes);
    if any_shard_fits_gpu && gpu_used == 0 {
        return Err(
            "tiered placement invariant violated: GPU VRAM must hold at least one fitting shard"
                .to_string(),
        );
    }

    let placements = placed_by_index
        .into_iter()
        .map(|entry| entry.expect("every shard must be assigned a tier"))
        .collect();
    let cpu_compute_in_tandem = ram_used > 0 || disk_used > 0;
    Ok(TandemExecutionPolicy {
        plan: TieredPlacementPlan {
            placements,
            gpu_bytes: gpu_used,
            ram_bytes: ram_used,
            disk_bytes: disk_used,
            total_model_bytes,
            gpu_usable_bytes: config.gpu_usable_bytes,
        },
        gpu_resident_compute_enabled: true,
        cpu_compute_in_tandem,
    })
}

/// WS5 low-VRAM deployment profile mode (`DRAGHAENGINE_LOW_VRAM_PROFILE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LowVramProfileMode {
    /// Baseline behaviour, byte-for-byte (default).
    Off,
    /// Log the plan loudly when VRAM is scarce; never clamp, never cap.
    Advisory,
    /// Log, cap expert residency at load, and clamp `runtime_max_model_len`
    /// to the KV-derived recommendation instead of failing startup.
    Auto,
}

impl LowVramProfileMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Advisory => "advisory",
            Self::Auto => "auto",
        }
    }
}

/// Parse `DRAGHAENGINE_LOW_VRAM_PROFILE`: `off` | `advisory` | `auto` (mirrors
/// `device::multi_gpu_plan::parse_mode`).
pub fn parse_low_vram_profile_mode(raw: &str) -> Result<LowVramProfileMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "off" => Ok(LowVramProfileMode::Off),
        "advisory" => Ok(LowVramProfileMode::Advisory),
        "auto" => Ok(LowVramProfileMode::Auto),
        other => Err(format!(
            "DRAGHAENGINE_LOW_VRAM_PROFILE: '{other}', must be one of ('off', 'advisory', 'auto')"
        )),
    }
}

/// Smallest context the planner will serve at reduced residency. Below this
/// the honest verdict is `DoesNotFit`, never a silent clamp to ~0.
pub const LOW_VRAM_MIN_VIABLE_CONTEXT: usize = 4096;

/// Round a token budget down to a sane admission step (block-aligned below
/// 4096, 1024-step to 16k, 4096-step above). `0` in -> `0` out.
pub fn round_down_context_step(tokens: usize, block_size: usize) -> usize {
    if tokens == 0 || block_size == 0 {
        return 0;
    }
    let step = if tokens >= 16_384 {
        4096
    } else if tokens >= 4096 {
        1024
    } else {
        block_size
    };
    tokens - (tokens % step)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LowVramVerdict {
    /// All weights GPU-resident AND requested context afforded.
    Fits,
    /// Serves with expert spill to host RAM/disk and/or reduced context.
    FitsWithSpill,
    /// Dense weights (or spill budgets, or minimum viable KV) do not fit.
    DoesNotFit,
}

impl LowVramVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fits => "fits",
            Self::FitsWithSpill => "fits-with-spill",
            Self::DoesNotFit => "does-not-fit",
        }
    }
}

/// Caller-supplied tier bytes for [`plan_low_vram_profile`] (pure, CPU-only).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowVramProfileInput {
    pub total_vram_bytes: u64,
    pub gpu_memory_utilization: f64,
    /// Non-routed-expert weights that must stay on GPU.
    pub dense_weight_bytes: u64,
    pub routed_expert_bytes: u64,
    /// Spill budgets. `u64::MAX` = unknown/unbounded (advisory probes).
    pub host_ram_budget_bytes: u64,
    pub disk_budget_bytes: u64,
    /// Runtime/activation reserve (`auto_vram_headroom_bytes`).
    pub headroom_bytes: u64,
    /// From `HybridCacheGeometry::paged.bytes_per_token()` (21,120 prod = 20.64 KiB).
    pub kv_bytes_per_token: u64,
    /// From `HybridStateGeometry::bytes_per_seq()` (~61.6 MB prod).
    pub state_bytes_per_seq: u64,
    pub target_concurrent_seqs: usize,
    pub requested_max_model_len: usize,
    pub block_size: usize,
    /// Residency floor preference in `[0.0, 1.0]` (`DRAGHAENGINE_EXPERT_RESIDENCY`).
    pub requested_expert_residency: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowVramProfilePlan {
    pub verdict: LowVramVerdict,
    pub gpu_weight_bytes: u64,
    pub ram_weight_bytes: u64,
    pub disk_weight_bytes: u64,
    pub resident_expert_bytes: u64,
    pub resident_expert_fraction: f64,
    /// `0` iff `verdict == DoesNotFit` (never a silent clamp).
    pub recommended_max_model_len: usize,
    pub recommended_kv_bytes: u64,
    pub state_reserve_bytes: u64,
    pub usable_gpu_bytes: u64,
    pub elastic_kv_recommended: bool,
    pub reason: String,
}

/// Plan a tiered low-VRAM deployment. Tradeoff is deterministic: first keep
/// `requested_expert_residency` and shrink context; only if even
/// [`LOW_VRAM_MIN_VIABLE_CONTEXT`] is unaffordable at that residency, lower
/// residency to afford the viable floor. Errors (never panics) on invalid input.
pub fn plan_low_vram_profile(
    input: &LowVramProfileInput,
) -> Result<LowVramProfilePlan, String> {
    let gib = |b: u64| b as f64 / 1_073_741_824.0;
    if input.total_vram_bytes == 0 {
        return Err("low-VRAM plan: total_vram_bytes is 0".into());
    }
    if !input.gpu_memory_utilization.is_finite()
        || input.gpu_memory_utilization <= 0.0
        || input.gpu_memory_utilization > 1.0
    {
        return Err(format!(
            "low-VRAM plan: gpu_memory_utilization {} outside (0, 1]",
            input.gpu_memory_utilization
        ));
    }
    if input.kv_bytes_per_token == 0 {
        return Err("low-VRAM plan: kv_bytes_per_token is 0".into());
    }
    if input.block_size == 0 {
        return Err("low-VRAM plan: block_size is 0".into());
    }
    if input.block_size > LOW_VRAM_MIN_VIABLE_CONTEXT {
        return Err(format!(
            "low-VRAM plan: block_size {} exceeds minimum viable context {LOW_VRAM_MIN_VIABLE_CONTEXT}",
            input.block_size
        ));
    }
    if input.target_concurrent_seqs == 0 {
        return Err("low-VRAM plan: target_concurrent_seqs is 0".into());
    }
    if input.requested_max_model_len < input.block_size {
        return Err(format!(
            "low-VRAM plan: requested_max_model_len {} < one block ({})",
            input.requested_max_model_len, input.block_size
        ));
    }
    if !input.requested_expert_residency.is_finite()
        || !(0.0..=1.0).contains(&input.requested_expert_residency)
    {
        return Err(format!(
            "low-VRAM plan: requested_expert_residency {} outside [0.0, 1.0]",
            input.requested_expert_residency
        ));
    }
    // Mirror plan_device_vram's budget cast (worker.rs).
    let usable = (input.total_vram_bytes as f64 * input.gpu_memory_utilization) as u64;
    let state_reserve = input
        .state_bytes_per_seq
        .checked_mul(input.target_concurrent_seqs as u64)
        .ok_or("low-VRAM plan: state reserve overflows u64")?;
    let kv_for = |tokens: usize| -> Result<u64, String> {
        input
            .kv_bytes_per_token
            .checked_mul(tokens as u64)
            .ok_or_else(|| format!("low-VRAM plan: KV bytes for {tokens} tokens overflows u64"))
    };
    let min_kv = kv_for(input.block_size)?;
    let frac = |resident: u64| {
        if input.routed_expert_bytes == 0 {
            1.0
        } else {
            resident as f64 / input.routed_expert_bytes as f64
        }
    };
    // Split spill resident->RAM->disk; ok=false when RAM+disk budgets exceeded.
    let split = |resident: u64| -> (u64, u64, bool) {
        let spill = input.routed_expert_bytes.saturating_sub(resident);
        let ram = spill.min(input.host_ram_budget_bytes);
        let disk = spill.saturating_sub(ram).min(input.disk_budget_bytes);
        (ram, disk, ram.saturating_add(disk) >= spill)
    };
    let finish = |verdict: LowVramVerdict,
                  resident: u64,
                  recommended: usize,
                  reason: String| {
        let (ram, disk, _) = split(resident);
        Ok(LowVramProfilePlan {
            verdict,
            gpu_weight_bytes: input.dense_weight_bytes.saturating_add(resident),
            ram_weight_bytes: ram,
            disk_weight_bytes: disk,
            resident_expert_bytes: resident,
            resident_expert_fraction: frac(resident),
            recommended_max_model_len: recommended,
            recommended_kv_bytes: kv_for(recommended).unwrap_or(u64::MAX),
            state_reserve_bytes: state_reserve,
            usable_gpu_bytes: usable,
            elastic_kv_recommended: verdict == LowVramVerdict::FitsWithSpill,
            reason,
        })
    };
    // Dense (non-expert) weights + fixed reserves must fit before any KV design.
    let fixed = input
        .headroom_bytes
        .checked_add(state_reserve)
        .and_then(|v| v.checked_add(min_kv));
    let dense_fits = fixed.is_some_and(|f| input.dense_weight_bytes.saturating_add(f) <= usable);
    if !dense_fits {
        return finish(
            LowVramVerdict::DoesNotFit,
            0,
            0,
            format!(
                "does not fit on this card: dense weights {:.2} GiB + headroom {:.2} GiB + state reserve {:.2} GiB ({} seqs) + one KV block {:.2} GiB exceed usable VRAM {:.2} GiB of {:.2} GiB at util {:.2}; reduce --max-model-len does not help — use a larger card or multi-GPU",
                gib(input.dense_weight_bytes),
                gib(input.headroom_bytes),
                gib(state_reserve),
                input.target_concurrent_seqs,
                gib(min_kv),
                gib(usable),
                gib(input.total_vram_bytes),
                input.gpu_memory_utilization
            ),
        );
    }
    let desired =
        ((input.routed_expert_bytes as f64 * input.requested_expert_residency).ceil() as u64)
            .min(input.routed_expert_bytes);
    let after_desired = usable
        .saturating_sub(input.headroom_bytes)
        .saturating_sub(input.dense_weight_bytes)
        .saturating_sub(state_reserve)
        .saturating_sub(desired);
    let kv_requested = kv_for(input.requested_max_model_len)?;
    let (resident, recommended, verdict) = if after_desired >= kv_requested {
        (
            desired,
            input.requested_max_model_len,
            if desired >= input.routed_expert_bytes {
                LowVramVerdict::Fits
            } else {
                LowVramVerdict::FitsWithSpill
            },
        )
    } else if after_desired >= kv_for(LOW_VRAM_MIN_VIABLE_CONTEXT)? {
        let tokens = (after_desired / input.kv_bytes_per_token) as usize;
        (
            desired,
            round_down_context_step(tokens, input.block_size),
            LowVramVerdict::FitsWithSpill,
        )
    } else {
        let kv_min = kv_for(LOW_VRAM_MIN_VIABLE_CONTEXT)?;
        let resident = usable
            .saturating_sub(input.headroom_bytes)
            .saturating_sub(input.dense_weight_bytes)
            .saturating_sub(state_reserve)
            .saturating_sub(kv_min)
            .min(input.routed_expert_bytes);
        let rec = (LOW_VRAM_MIN_VIABLE_CONTEXT / input.block_size).max(1) * input.block_size;
        (resident, rec, LowVramVerdict::FitsWithSpill)
    };
    let (ram, disk, spill_fits) = split(resident);
    if !spill_fits {
        let spill = input.routed_expert_bytes.saturating_sub(resident);
        return finish(
            LowVramVerdict::DoesNotFit,
            resident,
            0,
            format!(
                "does not fit: expert spill {:.2} GiB exceeds host RAM budget {:.2} GiB + disk budget {:.2} GiB (caps {:.2} GiB resident); raise DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB / DRAGHAENGINE_OFFLOAD_DISK_DIR or use a larger card",
                gib(spill),
                gib(input.host_ram_budget_bytes),
                gib(input.disk_budget_bytes),
                gib(resident)
            ),
        );
    }
    let reason = format!(
        "verdict={} resident_expert_fraction={:.2} gpu_weights={:.2} GiB ram_spill={:.2} GiB disk_spill={:.2} GiB recommended_context={} requested_context={} (kv {:.0} B/tok, state {:.2} GiB for {} seqs, usable {:.2} GiB)",
        verdict.as_str(),
        frac(resident),
        gib(input.dense_weight_bytes.saturating_add(resident)),
        gib(ram),
        gib(disk),
        recommended,
        input.requested_max_model_len,
        input.kv_bytes_per_token as f64,
        gib(state_reserve),
        input.target_concurrent_seqs,
        gib(usable)
    );
    finish(verdict, resident, recommended, reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn sample_500gib_shards() -> Vec<ModelWeightShard> {
        let mut shards = Vec::new();
        // 20 GiB embed + lm_head
        shards.push(ModelWeightShard {
            name: "embed_tokens".into(),
            layer: 0,
            shard_id: 0,
            kind: ShardKind::Embedding,
            bytes: 10 * GIB,
            hotness_score: 1.0,
        });
        shards.push(ModelWeightShard {
            name: "lm_head".into(),
            layer: 61,
            shard_id: 0,
            kind: ShardKind::LmHead,
            bytes: 10 * GIB,
            hotness_score: 1.0,
        });
        // 160 GiB attention (4 x 40 GiB? Wait: 16 x 10 GiB keeps packing exact)
        for i in 0..16 {
            shards.push(ModelWeightShard {
                name: format!("attn_l{i}"),
                layer: i,
                shard_id: 0,
                kind: ShardKind::Attention,
                bytes: 10 * GIB,
                hotness_score: 1.0,
            });
        }
        // 40 GiB shared experts (4 x 10 GiB)
        for i in 0..4 {
            shards.push(ModelWeightShard {
                name: format!("shared_expert_l{i}"),
                layer: i,
                shard_id: 1,
                kind: ShardKind::SharedExpert,
                bytes: 10 * GIB,
                hotness_score: 0.9,
            });
        }
        // 280 GiB routed experts (28 x 10 GiB) with varying hotness
        for i in 0..28 {
            shards.push(ModelWeightShard {
                name: format!("routed_expert_{i}"),
                layer: i / 4,
                shard_id: i,
                kind: ShardKind::RoutedExpert,
                bytes: 10 * GIB,
                hotness_score: (28 - i) as f64,
            });
        }
        shards
    }

    #[test]
    fn model_fitting_in_vram_stays_100_percent_gpu_without_cpu_tandem() {
        let shards = vec![
            ModelWeightShard {
                name: "embed".into(),
                layer: 0,
                shard_id: 0,
                kind: ShardKind::Embedding,
                bytes: 8 * GIB,
                hotness_score: 1.0,
            },
            ModelWeightShard {
                name: "attn".into(),
                layer: 0,
                shard_id: 1,
                kind: ShardKind::Attention,
                bytes: 16 * GIB,
                hotness_score: 1.0,
            },
        ];
        let cfg = VramOffloadConfig {
            enabled: true,
            gpu_vram_bytes: 40 * GIB,
            gpu_usable_bytes: 36 * GIB,
            host_ram_budget_bytes: 128 * GIB,
            disk_budget_bytes: 0,
            disk_offload_dir: None,
        };
        let policy = plan_tiered_placement(&shards, &cfg).unwrap();
        assert!(policy.gpu_resident_compute_enabled);
        assert!(!policy.cpu_compute_in_tandem);
        assert!(!policy.plan.uses_cpu_tandem());
        assert_eq!(policy.plan.gpu_bytes, 24 * GIB);
        assert_eq!(policy.plan.ram_bytes, 0);
        assert_eq!(policy.plan.disk_bytes, 0);
        assert_eq!(policy.plan.gpu_fraction(), 1.0);
    }

    #[test]
    fn rejects_zero_gpu_vram_without_substituting_cpu() {
        let shards = sample_500gib_shards();
        let cfg = VramOffloadConfig {
            enabled: true,
            gpu_vram_bytes: 0,
            gpu_usable_bytes: 0,
            host_ram_budget_bytes: 512 * GIB,
            disk_budget_bytes: 0,
            disk_offload_dir: None,
        };
        let err = plan_tiered_placement(&shards, &cfg).unwrap_err();
        assert!(err.contains("cannot substitute"));
    }

    #[test]
    fn overflow_fails_closed_when_vram_offload_disabled() {
        let shards = sample_500gib_shards();
        let cfg = VramOffloadConfig {
            enabled: false,
            gpu_vram_bytes: 400 * GIB,
            gpu_usable_bytes: 380 * GIB,
            host_ram_budget_bytes: 256 * GIB,
            disk_budget_bytes: 0,
            disk_offload_dir: None,
        };
        let err = plan_tiered_placement(&shards, &cfg).unwrap_err();
        assert!(err.contains("DRAGHAENGINE_ENABLE_VRAM_OFFLOAD=1"));
    }

    #[test]
    fn spills_500gb_model_on_380gb_vram_into_pinned_ram_tandem() {
        let shards = sample_500gib_shards();
        let cfg = VramOffloadConfig {
            enabled: true,
            gpu_vram_bytes: 400 * GIB,
            gpu_usable_bytes: 380 * GIB,
            host_ram_budget_bytes: 256 * GIB,
            disk_budget_bytes: 0,
            disk_offload_dir: None,
        };
        let policy = plan_tiered_placement(&shards, &cfg).unwrap();
        assert!(policy.gpu_resident_compute_enabled);
        assert!(policy.cpu_compute_in_tandem);
        assert_eq!(policy.plan.total_model_bytes, 500 * GIB);
        assert_eq!(policy.plan.gpu_bytes, 380 * GIB);
        assert_eq!(policy.plan.ram_bytes, 120 * GIB);
        assert_eq!(policy.plan.disk_bytes, 0);

        // Critical non-routed shards remain 100% GPU resident; coldest routed experts spill.
        for p in &policy.plan.placements {
            if p.shard.kind != ShardKind::RoutedExpert {
                assert_eq!(p.tier, StorageTier::GpuVram, "{}", p.shard.name);
            }
        }
        let ram_expert_ids: Vec<usize> = policy
            .plan
            .placements
            .iter()
            .filter(|p| p.tier == StorageTier::PinnedHostRam)
            .map(|p| p.shard.shard_id)
            .collect();
        assert_eq!(ram_expert_ids.len(), 12);
        // Coldest routed experts (ids 16..28) were spilled.
        assert!(ram_expert_ids.iter().all(|&id| id >= 16));
    }

    #[test]
    fn spills_past_ram_to_disk_and_roundtrips_disk_shard_store() {
        let shards = sample_500gib_shards();
        let temp_dir = std::env::temp_dir().join(format!(
            "dragha_engine_offload_test_{}_{}",
            std::process::id(),
            shards.len()
        ));
        let _ = fs::remove_dir_all(&temp_dir);
        let cfg = VramOffloadConfig {
            enabled: true,
            gpu_vram_bytes: 400 * GIB,
            gpu_usable_bytes: 380 * GIB,
            host_ram_budget_bytes: 64 * GIB,
            disk_budget_bytes: 128 * GIB,
            disk_offload_dir: Some(temp_dir.clone()),
        };
        let policy = plan_tiered_placement(&shards, &cfg).unwrap();
        assert_eq!(policy.plan.gpu_bytes, 380 * GIB);
        assert_eq!(policy.plan.ram_bytes, 60 * GIB);
        assert_eq!(policy.plan.disk_bytes, 60 * GIB);

        let store = DiskShardStore::new(&temp_dir).unwrap();
        let payload = vec![0xA5u8; 4096];
        let written = store.write_shard("routed_expert_27", &payload).unwrap();
        assert!(written.exists());
        let read_back = store.read_shard("routed_expert_27", payload.len()).unwrap();
        assert_eq!(read_back, payload);
        store.remove_shard("routed_expert_27").unwrap();
        assert!(store.write_shard("layer0/expert1", &payload).is_ok());
        store.remove_shard("layer0/expert1").unwrap();
        assert!(store.shard_path("..").is_err());
        assert!(store.shard_path("../escape").is_err());

        let _ = fs::remove_dir_all(&temp_dir);
    }

    fn low_vram_input() -> LowVramProfileInput {
        LowVramProfileInput {
            total_vram_bytes: 16 * GIB,
            gpu_memory_utilization: 0.9,
            dense_weight_bytes: 5 * GIB,
            routed_expert_bytes: 10 * GIB,
            host_ram_budget_bytes: u64::MAX,
            disk_budget_bytes: 0,
            headroom_bytes: 2 * GIB,
            kv_bytes_per_token: 21_120,
            state_bytes_per_seq: 65_000_000,
            target_concurrent_seqs: 4,
            requested_max_model_len: 16_384,
            block_size: 64,
            requested_expert_residency: 0.5,
        }
    }

    #[test]
    fn low_vram_fits_at_requested_when_residency_context_afforded() {
        let p = plan_low_vram_profile(&low_vram_input()).unwrap();
        assert_eq!(p.verdict, LowVramVerdict::FitsWithSpill);
        assert_eq!(p.recommended_max_model_len, 16_384);
        assert!((p.resident_expert_fraction - 0.5).abs() < 1e-9);
        assert_eq!(p.gpu_weight_bytes, 10 * GIB);
    }

    #[test]
    fn low_vram_reduces_context_before_residency() {
        let mut i = low_vram_input();
        i.routed_expert_bytes = 6 * GIB;
        i.requested_expert_residency = 1.0;
        i.requested_max_model_len = 262_144;
        let p = plan_low_vram_profile(&i).unwrap();
        assert_eq!(p.verdict, LowVramVerdict::FitsWithSpill);
        assert_eq!(p.resident_expert_fraction, 1.0);
        assert!(
            p.recommended_max_model_len < 262_144 && p.recommended_max_model_len >= 4096,
            "recommended={}",
            p.recommended_max_model_len
        );
    }

    #[test]
    fn low_vram_lowers_residency_to_viable_floor_16gib() {
        let mut i = low_vram_input();
        i.routed_expert_bytes = 18 * GIB;
        i.requested_expert_residency = 1.0;
        i.headroom_bytes = 3 * GIB;
        let p = plan_low_vram_profile(&i).unwrap();
        assert_eq!(p.verdict, LowVramVerdict::FitsWithSpill);
        assert_eq!(p.recommended_max_model_len, 4096);
        let f = p.resident_expert_fraction;
        assert!((0.15..0.40).contains(&f), "fraction {f}");
        assert_eq!(
            p.gpu_weight_bytes + p.ram_weight_bytes + p.disk_weight_bytes,
            5 * GIB + 18 * GIB
        );
        assert!(p.elastic_kv_recommended);
    }

    #[test]
    fn low_vram_dense_alone_does_not_fit_is_loud() {
        let mut i = low_vram_input();
        i.dense_weight_bytes = 20 * GIB;
        let p = plan_low_vram_profile(&i).unwrap();
        assert_eq!(p.verdict, LowVramVerdict::DoesNotFit);
        assert_eq!(p.recommended_max_model_len, 0);
        assert!(p.reason.contains("does not fit on this card"), "{}", p.reason);
    }

    #[test]
    fn low_vram_spill_exceeding_budgets_does_not_fit() {
        let mut i = low_vram_input();
        i.total_vram_bytes = 32 * GIB;
        i.routed_expert_bytes = 24 * GIB;
        i.requested_expert_residency = 1.0;
        i.host_ram_budget_bytes = 1 * GIB;
        let p = plan_low_vram_profile(&i).unwrap();
        assert_eq!(p.verdict, LowVramVerdict::DoesNotFit);
        assert!(p.reason.contains("expert spill"), "{}", p.reason);
    }

    #[test]
    fn low_vram_rounding_mode_and_input_guards() {
        assert_eq!(round_down_context_step(0, 64), 0);
        assert_eq!(round_down_context_step(9_000, 64), 8192);
        assert_eq!(round_down_context_step(100_000, 64), 98_304);
        assert_eq!(round_down_context_step(100, 64), 64);
        assert_eq!(
            parse_low_vram_profile_mode("").unwrap(),
            LowVramProfileMode::Off
        );
        assert_eq!(
            parse_low_vram_profile_mode("AUTO").unwrap(),
            LowVramProfileMode::Auto
        );
        assert!(parse_low_vram_profile_mode("sometimes").is_err());
        let mut i = low_vram_input();
        i.gpu_memory_utilization = 1.5;
        assert!(plan_low_vram_profile(&i).unwrap_err().contains("utilization"));
        let mut i = low_vram_input();
        i.requested_expert_residency = 1.5;
        assert!(plan_low_vram_profile(&i).unwrap_err().contains("residency"));
        let mut i = low_vram_input();
        i.kv_bytes_per_token = 0;
        assert!(plan_low_vram_profile(&i).is_err());
    }
}
