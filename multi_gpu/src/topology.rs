//! GPU topology: device descriptors, link bandwidth and performance facts.
//!
//! A [`GpuTopology`] is an immutable snapshot of every NVIDIA device the
//! planner may use — Turing SM 7.5 (T4), Ampere SM 8.0/8.6 (A100/A6000/
//! A10G), Ada SM 8.9 (L40S/4090), Hopper SM 9.0 (H100/H200), Blackwell
//! SM 10.x/12.x, or a mixed fleet. Supported architectures are **sm_75
//! onwards** (the oldest compute capability CUDA 13 still compiles); Volta
//! SM 7.0 (V100) is not supported. It is built either from a live CUDA probe
//! ([`probe`], behind the `cuda` feature) or from explicit descriptors
//! ([`GpuTopology::new`], [`homogeneous`], [`presets`]) — the tests and the
//! `plan_2x5060ti` example use the latter so planning is fully reproducible
//! on CPU-only hosts.

use crate::error::{MultiGpuError, Result};
use crate::model::WeightPrecision;

/// Efficiency factor applied when a block-quantized checkpoint (FP8/FP4)
/// must be dequantized in software because the device has no native Tensor
/// Core path for that format (e.g. FP8 weights on Turing SM 7.5 or Ampere
/// SM 8.0/8.6, FP4 on Ada/Hopper). The GEMM itself then runs at the
/// device's FP16/BF16 Tensor Core rate; this derates it slightly to keep
/// compute-bound estimates conservative.
pub const NON_NATIVE_DEQUANT_EFFICIENCY: f64 = 0.90;

/// One physical GPU.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuDevice {
    /// CUDA ordinal (0-based). Stable across runs on one machine.
    pub ordinal: usize,
    /// Marketing/driver name, e.g. `NVIDIA GeForce RTX 5060 Ti`.
    pub name: String,
    /// Compute-capability major (7 for T4, 8 for A100/Ada, 9 for H100,
    /// 12 for SM_120 Blackwell).
    pub major: u32,
    /// Compute-capability minor (0 for SM_120).
    pub minor: u32,
    /// Streaming Multiprocessor count.
    pub sm_count: u32,
    /// Total global memory in bytes.
    pub total_vram_bytes: u64,
    /// Free global memory in bytes at probe time (live probe only; the
    /// planner re-reads it via [`GpuDevice::usable_vram_bytes`] inputs).
    pub free_vram_bytes: u64,
    /// Sustained HBM/GDDR bandwidth in GB/s used by the cost model.
    pub memory_bandwidth_gbps: f64,
    /// Sustained dense tensor TFLOP/s the planner charges on this device's
    /// *native* fast path for the profile: the FP8 Tensor Core rate on
    /// SM 8.9+ (Ada/Hopper/Blackwell) and the FP16/BF16 Tensor Core rate on
    /// older parts (Turing SM 7.5, Ampere SM 8.0/8.6) where FP8 weights must
    /// be dequantized. Use [`GpuDevice::effective_tensor_tflops`] to price a
    /// specific [`WeightPrecision`].
    pub tensor_tflops: f64,
    /// PCIe / NVLink generation this device attaches with.
    pub link: LinkKind,
}

impl GpuDevice {
    /// SM number: `major * 10 + minor` (120 for SM_120, 121 for SM_121).
    pub fn sm(&self) -> u32 {
        self.major * 10 + self.minor
    }

    /// True for Blackwell consumer/workstation parts in the SM_120 family
    /// (SM 12.0 / SM 12.1). Datacenter Blackwell (SM 10.0 / 10.3) and older
    /// architectures return false; use [`GpuDevice::supports_fp8_native`]
    /// for capability checks that span architectures.
    pub fn is_sm120_family(&self) -> bool {
        self.major == 12
    }

    /// True when the device has native FP8 Tensor Cores (Ada SM 8.9,
    /// Hopper SM 9.0, Blackwell SM 10.x/12.x). Turing SM 7.5 and Ampere
    /// SM 8.0/8.6 have no FP8 path; an FP8 checkpoint must be
    /// dequantized to FP16/BF16 for compute there.
    pub fn supports_fp8_native(&self) -> bool {
        self.sm() >= 89
    }

    /// True when the device has native BF16 Tensor Cores (Ampere SM 8.0+).
    /// Turing has FP16 Tensor Cores only.
    pub fn supports_bf16_tensor(&self) -> bool {
        self.major >= 8
    }

    /// True when the device has Tensor Cores of any precision.
    pub fn has_tensor_cores(&self) -> bool {
        self.major >= 7
    }

    /// Sustained FP16/BF16 Tensor Core TFLOP/s for this device. Presets on
    /// SM 8.9+ store the native FP8 rate in `tensor_tflops`, so their
    /// FP16/BF16 rate is half of it (FP8 = 2x FP16/BF16 on Ada, Hopper and
    /// Blackwell). Presets on Turing/Ampere SM 8.0/8.6 store the FP16/BF16
    /// rate directly because they have no FP8 path.
    pub fn bf16_fp16_tensor_tflops(&self) -> f64 {
        if self.supports_fp8_native() {
            self.tensor_tflops * 0.5
        } else {
            self.tensor_tflops
        }
    }

    /// Sustained effective tensor TFLOP/s the planner should charge for
    /// `precision` on this device.
    ///
    /// * Native format (`Fp8Block` on SM 8.9+, `Fp4Block` on SM 10.0+):
    ///   full `tensor_tflops`.
    /// * Non-native block-quantized format: weights are dequantized in
    ///   software and the GEMM runs at the FP16/BF16 rate
    ///   ([`Self::bf16_fp16_tensor_tflops`]), derated by
    ///   [`NON_NATIVE_DEQUANT_EFFICIENCY`]. This is what keeps SM 7.5/8.0
    ///   fleets from being priced as if they had FP8 Tensor Cores.
    /// * `Fp16` / `Bf16` models: the FP16/BF16 rate, no dequant penalty.
    pub fn effective_tensor_tflops(&self, precision: WeightPrecision) -> f64 {
        match precision.native_min_sm() {
            Some(min_sm) if self.sm() >= min_sm => self.tensor_tflops,
            Some(_) => self.bf16_fp16_tensor_tflops() * NON_NATIVE_DEQUANT_EFFICIENCY,
            None => self.bf16_fp16_tensor_tflops(),
        }
    }

    /// Opt-in shared memory per block + usable VRAM are *not* modelled here;
    /// see the planner. This helper only reports the raw numbers.
    pub fn total_vram_gib(&self) -> f64 {
        self.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }
}

/// Intra-node interconnect between two GPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkKind {
    /// PCIe Gen5 x16 (~55 GB/s effective per direction after protocol overhead).
    Pcie5,
    /// PCIe Gen4 x16 (~26 GB/s effective).
    Pcie4,
    /// PCIe Gen3 x16 (~13 GB/s effective).
    Pcie3,
    /// NVLink 4.0 (Hopper H100/H200 SXM: 900 GB/s bidirectional, ~450 GB/s
    /// per direction sustained).
    Nvlink,
    /// NVLink 3.0 (Ampere A100 SXM4: 600 GB/s bidirectional, ~300 GB/s per
    /// direction sustained).
    Nvlink3,
    /// NVLink 2.0 (300 GB/s bidirectional, ~150 GB/s per direction
    /// sustained). No supported production part uses it exclusively today
    /// (V100 is unsupported); kept for topology completeness.
    Nvlink2,
    /// No direct link; traffic goes through host RAM / other hops.
    ViaHost,
}

impl LinkKind {
    /// Sustained unidirectional bandwidth in GB/s.
    pub fn bandwidth_gbps(&self) -> f64 {
        match self {
            Self::Pcie5 => 55.0,
            Self::Pcie4 => 26.0,
            Self::Pcie3 => 13.0,
            Self::Nvlink => 450.0,
            Self::Nvlink3 => 300.0,
            Self::Nvlink2 => 150.0,
            Self::ViaHost => 20.0,
        }
    }

    /// Fixed per-collective latency in microseconds.
    pub fn latency_us(&self) -> f64 {
        match self {
            Self::Pcie5 | Self::Pcie4 | Self::Pcie3 => 8.0,
            Self::Nvlink | Self::Nvlink3 | Self::Nvlink2 => 3.0,
            Self::ViaHost => 25.0,
        }
    }
}

/// Why two devices were paired (diagnostics for the planner's cost model).
#[derive(Clone, Debug, PartialEq)]
pub struct DevicePairLink {
    pub a: usize,
    pub b: usize,
    pub kind: LinkKind,
    pub bandwidth_gbps: f64,
    pub latency_us: f64,
}

/// Immutable snapshot of all candidate devices plus pair links.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuTopology {
    pub devices: Vec<GpuDevice>,
    pub links: Vec<DevicePairLink>,
}

impl GpuTopology {
    /// Build and validate a topology from explicit descriptors.
    ///
    /// # Errors
    ///
    /// Returns [`MultiGpuError::InvalidInput`] if the list is empty, ordinals
    /// collide, any device reports zero VRAM / bandwidth, or any device is an
    /// unsupported architecture (Volta sm_70; supported set is sm_75 onwards).
    pub fn new(devices: Vec<GpuDevice>, links: Vec<DevicePairLink>) -> Result<Self> {
        if devices.is_empty() {
            return Err(MultiGpuError::InvalidInput(
                "topology must contain at least one GPU".into(),
            ));
        }
        let mut seen = Vec::with_capacity(devices.len());
        for d in &devices {
            if seen.contains(&d.ordinal) {
                return Err(MultiGpuError::InvalidInput(format!(
                    "duplicate GPU ordinal {}",
                    d.ordinal
                )));
            }
            seen.push(d.ordinal);
            if !is_supported_arch(d.major, d.minor) {
                return Err(MultiGpuError::InvalidInput(format!(
                    "GPU {} ({}) is compute capability {}.{}, below the supported sm_75 \
                     (Turing) minimum; Volta sm_70 is not supported",
                    d.ordinal, d.name, d.major, d.minor
                )));
            }
            if d.total_vram_bytes == 0 {
                return Err(MultiGpuError::InvalidInput(format!(
                    "GPU {} reports zero VRAM",
                    d.ordinal
                )));
            }
            if !(d.memory_bandwidth_gbps > 0.0) || !(d.tensor_tflops > 0.0) {
                return Err(MultiGpuError::InvalidInput(format!(
                    "GPU {} must report positive bandwidth/FLOPS",
                    d.ordinal
                )));
            }
        }
        Ok(Self { devices, links })
    }

    /// Pairwise link between two ordinals; falls back to the weaker device
    /// link / host hop when no explicit pair was recorded.
    pub fn link_between(&self, a: usize, b: usize) -> DevicePairLink {
        if a == b {
            return DevicePairLink {
                a,
                b,
                kind: LinkKind::Nvlink,
                bandwidth_gbps: f64::INFINITY,
                latency_us: 0.0,
            };
        }
        if let Some(link) = self
            .links
            .iter()
            .find(|l| (l.a == a && l.b == b) || (l.a == b && l.b == a))
        {
            return link.clone();
        }
        let weaker = [self.device(a), self.device(b)]
            .into_iter()
            .flatten()
            .map(|d| d.link)
            .min_by_key(|l| l.bandwidth_gbps() as i64)
            .unwrap_or(LinkKind::ViaHost);
        DevicePairLink {
            a,
            b,
            kind: weaker,
            bandwidth_gbps: weaker.bandwidth_gbps(),
            latency_us: weaker.latency_us(),
        }
    }

    /// Look up a device by ordinal.
    pub fn device(&self, ordinal: usize) -> Option<&GpuDevice> {
        self.devices.iter().find(|d| d.ordinal == ordinal)
    }

    /// Ordinals of the devices, in topology order.
    pub fn ordinals(&self) -> Vec<usize> {
        self.devices.iter().map(|d| d.ordinal).collect()
    }

    /// Sum of total VRAM across all devices.
    pub fn total_vram_bytes(&self) -> u64 {
        self.devices.iter().map(|d| d.total_vram_bytes).sum()
    }

    /// Effective bandwidth of a ring/group: the weakest member link.
    pub fn group_bandwidth_gbps(&self, group: &[usize]) -> f64 {
        let mut bw = f64::INFINITY;
        for pair in group.windows(2) {
            bw = bw.min(self.link_between(pair[0], pair[1]).bandwidth_gbps);
        }
        if bw.is_infinite() {
            bw = group
                .first()
                .and_then(|o| self.device(*o))
                .map(|d| d.link.bandwidth_gbps())
                .unwrap_or(LinkKind::ViaHost.bandwidth_gbps());
        }
        bw
    }

    /// Effective group latency (sum of hop latencies in a ring).
    pub fn group_latency_us(&self, group: &[usize]) -> f64 {
        if group.len() <= 1 {
            return 0.0;
        }
        group
            .windows(2)
            .map(|p| self.link_between(p[0], p[1]).latency_us)
            .sum()
    }

    /// True when every device in the topology has native FP8 Tensor Cores.
    pub fn all_support_fp8_native(&self) -> bool {
        self.devices.iter().all(|d| d.supports_fp8_native())
    }

    /// Aggregate sustained tensor TFLOP/s the fleet contributes when the
    /// model's weights use `precision` (per-device effective rates summed;
    /// see [`GpuDevice::effective_tensor_tflops`]).
    pub fn effective_compute_tflops(&self, precision: WeightPrecision) -> f64 {
        self.devices
            .iter()
            .map(|d| d.effective_tensor_tflops(precision))
            .sum()
    }

    /// Restrict the topology to `ordinals` (keeps relative order, drops links
    /// to excluded devices).
    pub fn select(&self, ordinals: &[usize]) -> Result<Self> {
        if ordinals.is_empty() {
            return Err(MultiGpuError::InvalidInput(
                "selected device set is empty".into(),
            ));
        }
        let devices: Vec<GpuDevice> = ordinals
            .iter()
            .filter_map(|o| self.device(*o).cloned())
            .collect();
        if devices.len() != ordinals.len() {
            return Err(MultiGpuError::InvalidInput(format!(
                "selection {ordinals:?} references an unknown ordinal"
            )));
        }
        let keep: std::collections::HashSet<usize> = ordinals.iter().copied().collect();
        let links = self
            .links
            .iter()
            .filter(|l| keep.contains(&l.a) && keep.contains(&l.b))
            .cloned()
            .collect();
        Self::new(devices, links)
    }
}

/// Generic constructor for a homogeneous fleet of `count` identical NVIDIA
/// GPUs with compute capability `major.minor` on one link kind.
///
/// `vram_bytes`, `bandwidth_gbps` and `tflops` describe the sustained rates
/// the planner's roofline should use, not marketing peaks. `tflops` follows
/// the [`GpuDevice::tensor_tflops`] convention: native FP8 sustained TFLOP/s
/// on SM 8.9+, and sustained FP16/BF16 Tensor Core TFLOP/s on older parts
/// (Turing SM 7.5, Ampere SM 8.0/8.6) where FP8 checkpoints are dequantized.
pub fn homogeneous(
    count: usize,
    major: u32,
    minor: u32,
    vram_bytes: u64,
    bandwidth_gbps: f64,
    tflops: f64,
    sm_count: u32,
    link: LinkKind,
) -> Result<GpuTopology> {
    if count == 0 {
        return Err(MultiGpuError::InvalidInput(
            "homogeneous fleet needs at least one GPU".into(),
        ));
    }
    let devices = (0..count)
        .map(|i| GpuDevice {
            ordinal: i,
            name: format!("SM{}{} GPU {i}", major, minor),
            major,
            minor,
            sm_count,
            total_vram_bytes: vram_bytes,
            free_vram_bytes: vram_bytes,
            memory_bandwidth_gbps: bandwidth_gbps,
            tensor_tflops: tflops,
            link,
        })
        .collect();
    let mut links = Vec::new();
    for a in 0..count {
        for b in (a + 1)..count {
            links.push(DevicePairLink {
                a,
                b,
                kind: link,
                bandwidth_gbps: link.bandwidth_gbps(),
                latency_us: link.latency_us(),
            });
        }
    }
    GpuTopology::new(devices, links)
}

/// Convenience constructor for a homogeneous SM_120 fleet (the common case:
/// N identical 5060 Ti / 5070 Ti / RTX PRO 6000 cards on PCIe Gen5).
///
/// `vram_bytes`, `bandwidth_gbps` and `tflops` describe the sustained rates
/// the planner's roofline should use, not marketing peaks.
pub fn homogeneous_sm120(
    count: usize,
    vram_bytes: u64,
    bandwidth_gbps: f64,
    tflops: f64,
    sm_count: u32,
    link: LinkKind,
) -> Result<GpuTopology> {
    homogeneous(
        count,
        12,
        0,
        vram_bytes,
        bandwidth_gbps,
        tflops,
        sm_count,
        link,
    )
}

/// Known NVIDIA device presets across architectures (sustained, realistic
/// planning rates — roughly 85-90% of vendor dense Tensor Core peaks — not
/// marketing numbers), with vendor-quoted peaks cited in each comment.
///
/// `tensor_tflops` follows the [`GpuDevice::tensor_tflops`] convention:
/// native FP8 sustained TFLOP/s on SM 8.9+, FP16/BF16 sustained TFLOP/s on
/// SM 7.5/SM 8.0/SM 8.6. For FP8 checkpoints on the latter cards the planner
/// charges [`GpuDevice::effective_tensor_tflops`] (FP16/BF16 rate, derated
/// by [`NON_NATIVE_DEQUANT_EFFICIENCY`] for software dequantization).
pub mod presets {
    use super::*;

    fn gib(n: u64) -> u64 {
        n << 30
    }

    /// NVIDIA Tesla T4 — Turing TU104, SM 7.5, 40 SMs, 320 GB/s GDDR6,
    /// PCIe Gen3. FP16 Tensor Core peak 65 TFLOP/s dense (NVIDIA T4
    /// datasheet); ~58 TFLOP/s sustained is used for FP16 dequantized
    /// compute of FP8 checkpoints (no BF16/FP8 Tensor Cores on Turing).
    pub fn t4_16gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA Tesla T4".into(),
            major: 7,
            minor: 5,
            sm_count: 40,
            total_vram_bytes: gib(16),
            free_vram_bytes: gib(16),
            memory_bandwidth_gbps: 320.0,
            tensor_tflops: 58.0,
            link: LinkKind::Pcie3,
        }
    }

    /// NVIDIA A100 SXM 40 GB — Ampere GA100, SM 8.0, 108 SMs, 1555 GB/s
    /// HBM2, NVLink 3.0 (600 GB/s bidirectional). BF16/FP16 Tensor Core
    /// peak 312 TFLOP/s dense (NVIDIA A100 datasheet); no FP8 Tensor Cores.
    /// 280 TFLOP/s sustained (~90%) is used for BF16 dequantized compute.
    pub fn a100_sxm_40gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA A100 SXM 40GB".into(),
            major: 8,
            minor: 0,
            sm_count: 108,
            total_vram_bytes: gib(40),
            free_vram_bytes: gib(40),
            memory_bandwidth_gbps: 1555.0,
            tensor_tflops: 280.0,
            link: LinkKind::Nvlink3,
        }
    }

    /// NVIDIA A100 SXM 80 GB — Ampere GA100, SM 8.0, 108 SMs, 2039 GB/s
    /// HBM2e, NVLink 3.0. BF16/FP16 Tensor Core peak 312 TFLOP/s dense; no
    /// FP8 Tensor Cores. 280 TFLOP/s sustained is used for BF16 compute.
    pub fn a100_sxm_80gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA A100 SXM 80GB".into(),
            major: 8,
            minor: 0,
            sm_count: 108,
            total_vram_bytes: gib(80),
            free_vram_bytes: gib(80),
            memory_bandwidth_gbps: 2039.0,
            tensor_tflops: 280.0,
            link: LinkKind::Nvlink3,
        }
    }

    /// NVIDIA A100 PCIe 40 GB — Ampere GA100, SM 8.0, 108 SMs, 1555 GB/s
    /// HBM2, PCIe Gen4 (no NVLink). BF16 peak 312 TFLOP/s dense, 280
    /// sustained (same compute as SXM; only the link differs).
    pub fn a100_pcie_40gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA A100 PCIe 40GB".into(),
            major: 8,
            minor: 0,
            sm_count: 108,
            total_vram_bytes: gib(40),
            free_vram_bytes: gib(40),
            memory_bandwidth_gbps: 1555.0,
            tensor_tflops: 280.0,
            link: LinkKind::Pcie4,
        }
    }

    /// NVIDIA RTX 4090 24 GB — Ada AD102, SM 8.9, 128 SMs, 1008 GB/s GDDR6X,
    /// PCIe Gen4. Ada Tensor Core peak 165 TFLOP/s BF16 / 331 TFLOP/s FP8
    /// dense (NVIDIA Ada whitepaper). 300 TFLOP/s sustained FP8 (~90%) used.
    pub fn rtx_4090_24gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA GeForce RTX 4090".into(),
            major: 8,
            minor: 9,
            sm_count: 128,
            total_vram_bytes: gib(24),
            free_vram_bytes: gib(24),
            memory_bandwidth_gbps: 1008.0,
            tensor_tflops: 300.0,
            link: LinkKind::Pcie4,
        }
    }

    /// NVIDIA L40S 48 GB — Ada AD102, SM 8.9, 142 SMs, 864 GB/s GDDR6,
    /// PCIe Gen4. Ada Tensor Core peak 362 TFLOP/s BF16 / 733 TFLOP/s FP8
    /// dense (NVIDIA L40S datasheet). 660 TFLOP/s sustained FP8 (~90%) used.
    pub fn l40s_48gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA L40S".into(),
            major: 8,
            minor: 9,
            sm_count: 142,
            total_vram_bytes: gib(48),
            free_vram_bytes: gib(48),
            memory_bandwidth_gbps: 864.0,
            tensor_tflops: 660.0,
            link: LinkKind::Pcie4,
        }
    }

    /// NVIDIA H100 SXM 80 GB — Hopper GH100, SM 9.0, 132 SMs, 3350 GB/s
    /// HBM3, NVLink 4.0 (900 GB/s bidirectional). Tensor Core peak 989
    /// TFLOP/s BF16 dense / 1979 TFLOP/s FP8 dense (NVIDIA H100 datasheet).
    /// 1780 TFLOP/s sustained FP8 (~90%) is the planning number.
    pub fn h100_sxm_80gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA H100 SXM 80GB".into(),
            major: 9,
            minor: 0,
            sm_count: 132,
            total_vram_bytes: gib(80),
            free_vram_bytes: gib(80),
            memory_bandwidth_gbps: 3350.0,
            tensor_tflops: 1780.0,
            link: LinkKind::Nvlink,
        }
    }

    /// NVIDIA H200 SXM 141 GB — Hopper GH100, SM 9.0, 132 SMs, 4800 GB/s
    /// HBM3e, NVLink 4.0. Same compute as H100 (989 TFLOP/s BF16 / 1979
    /// TFLOP/s FP8 dense peak; 1780 TFLOP/s sustained FP8), larger/faster
    /// HBM3e.
    pub fn h200_sxm_141gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA H200 SXM 141GB".into(),
            major: 9,
            minor: 0,
            sm_count: 132,
            total_vram_bytes: gib(141),
            free_vram_bytes: gib(141),
            memory_bandwidth_gbps: 4800.0,
            tensor_tflops: 1780.0,
            link: LinkKind::Nvlink,
        }
    }

    /// NVIDIA RTX A6000 48 GB — Ampere GA102, SM 8.6, 84 SMs, 768 GB/s
    /// GDDR6, PCIe Gen4. Ampere Tensor Core peak 155 TFLOP/s BF16/FP16
    /// dense (NVIDIA A6000 datasheet); no FP8 path, 140 TFLOP/s sustained
    /// BF16/FP16 used.
    pub fn rtx_a6000_48gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA RTX A6000".into(),
            major: 8,
            minor: 6,
            sm_count: 84,
            total_vram_bytes: gib(48),
            free_vram_bytes: gib(48),
            memory_bandwidth_gbps: 768.0,
            tensor_tflops: 140.0,
            link: LinkKind::Pcie4,
        }
    }

    /// NVIDIA A10G 24 GB (AWS) — Ampere GA102, SM 8.6, 80 SMs, 600 GB/s
    /// GDDR6, PCIe Gen4. Ampere Tensor Core peak 125 TFLOP/s BF16/FP16
    /// dense; no FP8 path, 112 TFLOP/s sustained BF16/FP16 used.
    pub fn a10g_24gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA A10G".into(),
            major: 8,
            minor: 6,
            sm_count: 80,
            total_vram_bytes: gib(24),
            free_vram_bytes: gib(24),
            memory_bandwidth_gbps: 600.0,
            tensor_tflops: 112.0,
            link: LinkKind::Pcie4,
        }
    }

    /// RTX 5060 Ti 16 GB — 36 SMs, ~448 GB/s GDDR7, NVFP4 tensor peak is
    /// vendor-quoted far above sustained GEMM; 120 TFLOP/s FP8-class is a
    /// conservative sustained planning number.
    pub fn rtx5060ti_16gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA GeForce RTX 5060 Ti".into(),
            major: 12,
            minor: 0,
            sm_count: 36,
            total_vram_bytes: 16 * 1024 * 1024 * 1024,
            free_vram_bytes: 16 * 1024 * 1024 * 1024,
            memory_bandwidth_gbps: 448.0,
            tensor_tflops: 120.0,
            link: LinkKind::Pcie5,
        }
    }

    /// RTX 5070 Ti 16 GB — 70 SMs, ~896 GB/s GDDR7.
    pub fn rtx5070ti_16gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA GeForce RTX 5070 Ti".into(),
            major: 12,
            minor: 0,
            sm_count: 70,
            total_vram_bytes: 16 * 1024 * 1024 * 1024,
            free_vram_bytes: 16 * 1024 * 1024 * 1024,
            memory_bandwidth_gbps: 896.0,
            tensor_tflops: 230.0,
            link: LinkKind::Pcie5,
        }
    }

    /// RTX PRO 6000 Blackwell 96 GB — the engine's reference SM_120a part.
    pub fn rtx_pro_6000_96gb(ordinal: usize) -> GpuDevice {
        GpuDevice {
            ordinal,
            name: "NVIDIA RTX PRO 6000 Blackwell".into(),
            major: 12,
            minor: 0,
            sm_count: 188,
            total_vram_bytes: 96 * 1024 * 1024 * 1024,
            free_vram_bytes: 96 * 1024 * 1024 * 1024,
            memory_bandwidth_gbps: 1592.0,
            tensor_tflops: 900.0,
            link: LinkKind::Pcie5,
        }
    }

    /// Homogeneous fleet of preset devices on one link kind.
    pub fn fleet(devices: Vec<GpuDevice>, link: LinkKind) -> Result<GpuTopology> {
        let mut links = Vec::new();
        for i in 0..devices.len() {
            for j in (i + 1)..devices.len() {
                links.push(DevicePairLink {
                    a: devices[i].ordinal,
                    b: devices[j].ordinal,
                    kind: link,
                    bandwidth_gbps: link.bandwidth_gbps(),
                    latency_us: link.latency_us(),
                });
            }
        }
        GpuTopology::new(devices, links)
    }
}

/// Live CUDA probe (requires the `cuda` feature; uses the same driver/runtime
/// libraries as `dragha_engine::device::cuda::ffi`, but is self-contained so this
/// crate never depends on the engine crate).
#[cfg(feature = "cuda")]
pub mod probe {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int, c_void};
    use std::sync::OnceLock;

    type CuResult = c_int;
    const CUDA_SUCCESS: c_int = 0;
    const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
    /// CU_DEVICE_ATTRIBUTE_PCI_BUS_ID (33): (bus << 8) | (device << 3) | function.
    /// Used to recognise GPUs that sit behind the same PCIe switch (their peer
    /// link is likely an NVLink bridge or at least same-NUMA PCIe, not host RAM).
    /// NVLink topology itself needs `cuDeviceGetNvLinkState` / `nvmlDeviceGetTopologyCommonAncestor`,
    /// which the driver-only FFI here does not bind yet (see probe_link TODO).
    const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: c_int = 33;
    /// CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID (34).
    #[allow(dead_code)]
    const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: c_int = 34;

    #[cfg(unix)]
    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }
    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_module: *mut c_void) -> c_int;
    }

    struct Lib(*mut c_void);
    unsafe impl Send for Lib {}
    unsafe impl Sync for Lib {}

    impl Lib {
        fn open(candidates: &[&str]) -> Result<Self> {
            let mut last = String::new();
            for name in candidates {
                let cstr = CString::new(*name).map_err(|e| {
                    MultiGpuError::Probe(format!("invalid library name {name}: {e}"))
                })?;
                #[cfg(unix)]
                let handle = unsafe { dlopen(cstr.as_ptr(), 1) };
                #[cfg(windows)]
                let handle = unsafe { LoadLibraryA(cstr.as_ptr() as *const u8) };
                if !handle.is_null() {
                    return Ok(Self(handle));
                }
                last = format!("could not load {name}");
            }
            Err(MultiGpuError::Probe(last))
        }

        unsafe fn symbol<T: Copy>(&self, name: &str) -> Result<T> {
            let cstr = CString::new(name)
                .map_err(|e| MultiGpuError::Probe(format!("invalid symbol name {name}: {e}")))?;
            #[cfg(unix)]
            let ptr = unsafe { dlsym(self.0, cstr.as_ptr()) };
            #[cfg(windows)]
            let ptr = unsafe { GetProcAddress(self.0, cstr.as_ptr()) };
            if ptr.is_null() {
                return Err(MultiGpuError::Probe(format!("missing symbol '{name}'")));
            }
            Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
        }
    }

    impl Drop for Lib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                #[cfg(unix)]
                unsafe {
                    dlclose(self.0);
                }
                #[cfg(windows)]
                unsafe {
                    FreeLibrary(self.0);
                }
            }
        }
    }

    type CuInit = unsafe extern "C" fn(u32) -> CuResult;
    type CuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CuResult;
    type CuDeviceGet = unsafe extern "C" fn(*mut c_int, c_int) -> CuResult;
    type CuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> CuResult;
    type CuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> CuResult;
    type CuDeviceTotalMemV2 = unsafe extern "C" fn(*mut usize, c_int) -> CuResult;
    type CuMemGetInfoV2 = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;

    struct DriverApi {
        _lib: Lib,
        cu_init: CuInit,
        cu_device_get_count: CuDeviceGetCount,
        cu_device_get: CuDeviceGet,
        cu_device_get_name: CuDeviceGetName,
        cu_device_get_attribute: CuDeviceGetAttribute,
        cu_device_total_mem: CuDeviceTotalMemV2,
        cu_mem_get_info: Option<CuMemGetInfoV2>,
    }

    fn driver() -> Result<&'static DriverApi> {
        static API: OnceLock<std::result::Result<DriverApi, String>> = OnceLock::new();
        let res = API.get_or_init(|| {
            let libname = if cfg!(windows) {
                &["nvcuda.dll"][..]
            } else {
                &["libcuda.so.1", "libcuda.so"][..]
            };
            let lib = Lib::open(libname).map_err(|e| e.to_string())?;
            unsafe {
                let api = DriverApi {
                    cu_init: lib.symbol("cuInit").map_err(|e| e.to_string())?,
                    cu_device_get_count: lib
                        .symbol("cuDeviceGetCount")
                        .map_err(|e| e.to_string())?,
                    cu_device_get: lib.symbol("cuDeviceGet").map_err(|e| e.to_string())?,
                    cu_device_get_name: lib.symbol("cuDeviceGetName").map_err(|e| e.to_string())?,
                    cu_device_get_attribute: lib
                        .symbol("cuDeviceGetAttribute")
                        .map_err(|e| e.to_string())?,
                    cu_device_total_mem: lib
                        .symbol("cuDeviceTotalMem_v2")
                        .map_err(|e| e.to_string())?,
                    cu_mem_get_info: lib.symbol("cuMemGetInfo_v2").ok(),
                    _lib: lib,
                };
                Ok(api)
            }
        });
        res.as_ref().map_err(|e| MultiGpuError::Probe(e.clone()))
    }

    /// Name/arch based preset lookup (kept in `probe` for callers that used
    /// the old path; delegates to [`super::preset_for_device`]).
    pub fn preset_for(name: &str, major: u32, minor: u32, vram: u64) -> (f64, f64) {
        super::preset_for_device(name, major, minor, vram)
    }

    /// Probe every visible CUDA device. Bandwidth/FLOPS rates are filled from
    /// [`presets`] by name match (see [`super::preset_for_device`]), falling
    /// back to an architecture-aware default so the planner still works for
    /// unlisted cards on SM 7.5/8.0/8.6/8.9/9.0/10.x/12.x (sm_70/Volta is
    /// rejected by the probe).
    ///
    /// # Errors
    ///
    /// Returns [`MultiGpuError::Probe`] when the driver library is missing or
    /// reports zero devices.
    pub fn probe_all() -> Result<GpuTopology> {
        let api = driver()?;
        let rc = unsafe { (api.cu_init)(0) };
        if rc != CUDA_SUCCESS {
            return Err(MultiGpuError::Probe(format!("cuInit failed ({rc})")));
        }
        let mut count: c_int = 0;
        let rc = unsafe { (api.cu_device_get_count)(&mut count) };
        if rc != CUDA_SUCCESS || count <= 0 {
            return Err(MultiGpuError::Probe(format!(
                "cuDeviceGetCount failed ({rc}) or reported {count} devices"
            )));
        }
        let mut devices = Vec::with_capacity(count as usize);
        for ordinal in 0..count {
            let mut dev: c_int = 0;
            let rc = unsafe { (api.cu_device_get)(&mut dev, ordinal) };
            if rc != CUDA_SUCCESS {
                return Err(MultiGpuError::Probe(format!(
                    "cuDeviceGet({ordinal}) failed ({rc})"
                )));
            }
            let mut name_buf = [0 as c_char; 256];
            let rc = unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev) };
            if rc != CUDA_SUCCESS {
                return Err(MultiGpuError::Probe(format!(
                    "cuDeviceGetName({ordinal}) failed ({rc})"
                )));
            }
            let name = unsafe {
                CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };
            let get_attr = |attr: c_int| -> Result<i32> {
                let mut val: c_int = 0;
                let rc = unsafe { (api.cu_device_get_attribute)(&mut val, attr, dev) };
                if rc != CUDA_SUCCESS {
                    return Err(MultiGpuError::Probe(format!(
                        "cuDeviceGetAttribute({attr}) failed ({rc})"
                    )));
                }
                Ok(val)
            };
            let sm_count = get_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?.max(0) as u32;
            let major = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?.max(0) as u32;
            let minor = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?.max(0) as u32;
            if !super::is_supported_arch(major, minor) {
                return Err(MultiGpuError::Probe(format!(
                    "CUDA device {ordinal} (\"{name}\") is compute capability {major}.{minor}; \
                     supported architectures are sm_75 (Turing) onwards — Volta sm_70 is not \
                     supported by the multi-gpu profile"
                )));
            }
            // Link kind: the driver attribute set exposes only the PCI bus id,
            // not NVLink state. Derive a sensible per-architecture default:
            // datacenter SXM parts (A100/H100/H200) normally run NVLink;
            // everything else gets the PCIe generation that matches the card's
            // architecture. TODO: query NVLink via `cuDeviceGetNvLinkState`
            // or NVML `nvmlDeviceGetTopologyCommonAncestor` to confirm per-pair
            // links (and downgrade SXM cards running PCIe) once those FFI
            // bindings are available.
            let _pci_bus_id = get_attr(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID).ok();
            let link = super::probe_link_for(&name, major, minor);
            let mut total: usize = 0;
            let rc = unsafe { (api.cu_device_total_mem)(&mut total, dev) };
            if rc != CUDA_SUCCESS {
                return Err(MultiGpuError::Probe(format!(
                    "cuDeviceTotalMem({ordinal}) failed ({rc})"
                )));
            }
            let mut free = total;
            if let Some(get_info) = api.cu_mem_get_info {
                let mut f: usize = 0;
                let mut t: usize = 0;
                if unsafe { get_info(&mut f, &mut t) } == CUDA_SUCCESS && t > 0 {
                    free = f;
                    total = t;
                }
            }
            let preset = super::preset_for_device(&name, major, minor, total as u64);
            devices.push(GpuDevice {
                ordinal: ordinal as usize,
                name,
                major,
                minor,
                sm_count,
                total_vram_bytes: total as u64,
                free_vram_bytes: free as u64,
                memory_bandwidth_gbps: preset.0,
                tensor_tflops: preset.1,
                link,
            });
        }
        // Pair links default to the weaker device link in the pair; explicit
        // per-pair NVLink/PCIe probing is a TODO (see probe_link_for).
        let mut links = Vec::new();
        for i in 0..devices.len() {
            for j in (i + 1)..devices.len() {
                let a = devices[i].link;
                let b = devices[j].link;
                let link = if a.bandwidth_gbps() <= b.bandwidth_gbps() {
                    a
                } else {
                    b
                };
                links.push(DevicePairLink {
                    a: devices[i].ordinal,
                    b: devices[j].ordinal,
                    kind: link,
                    bandwidth_gbps: link.bandwidth_gbps(),
                    latency_us: link.latency_us(),
                });
            }
        }
        GpuTopology::new(devices, links)
    }
}

/// Whether a compute capability is supported by the multi-GPU stack.
/// Supported architectures are **sm_75 (Turing) onwards** — the oldest
/// compute capability CUDA 13 still compiles. Volta sm_70 (V100) is not
/// supported (no cubins from CUDA 13 nvcc and no runtime paths).
pub fn is_supported_arch(major: u32, minor: u32) -> bool {
    major > 7 || (major == 7 && minor >= 5)
}

/// Arch-aware default (bandwidth GB/s, `tensor_tflops` per the
/// [`GpuDevice::tensor_tflops`] convention) for a card not matched by name.
/// Keyed on compute capability so e.g. an unlisted Ampere SM 8.0 part is
/// priced as Ampere rather than as an SM_120 Blackwell part.
fn arch_default(major: u32, minor: u32) -> (f64, f64) {
    match (major, minor) {
        (7, 5) => (600.0, 65.0),          // Turing: FP16 TC, no BF16/FP8
        (8, 0) => (1555.0, 280.0),        // Ampere GA100: BF16 sustained
        (8, 6) => (900.0, 140.0),         // Ampere GA102/GA10x: BF16 sustained
        (8, 7) => (700.0, 100.0),         // Ampere Orin-class
        (8, 9) => (864.0, 660.0),         // Ada AD102: FP8 sustained
        (9, 0) => (2000.0, 1000.0),       // Hopper: FP8 sustained (conservative BW)
        (10, 0) | (10, 3) | (10, 7) => (3000.0, 1500.0), // datacenter Blackwell
        (12, 0) | (12, 1) => (896.0, 230.0), // consumer/workstation Blackwell
        _ if major >= 12 => (896.0, 230.0),
        _ if major >= 9 => (1500.0, 700.0),
        _ if major >= 8 => (1000.0, 200.0),
        _ => (600.0, 100.0),
    }
}

/// Match a device name (case-insensitive substring) to sustained
/// (bandwidth GB/s, `tensor_tflops`) rates, falling back to
/// [`arch_default`] on compute capability when the name is unknown. Pure
/// function so probe logic is testable without CUDA.
///
/// Recognised families: RTX 50xx (5060/5070 Ti/5090), RTX PRO 6000,
/// RTX 40xx (4090/4080/4070), RTX 30xx, L40S/L4, T4, A100, A6000, A10G/A10,
/// H100/H200. ARCH NOTE: supported cards are sm_75 (Turing) onwards; a
/// probed Volta SM 7.0 (V100) card falls into the final arch-default arm and
/// should be rejected by callers (see [`arch_supported`]).
pub fn preset_for_device(name: &str, major: u32, minor: u32, vram: u64) -> (f64, f64) {
    let lower = name.to_ascii_lowercase();
    // Order matters: check longer/more specific substrings first (e.g.
    // "5070 ti" before "5070", "l40s" before "l4", "a10g" before "a10").
    if lower.contains("b200") {
        (8000.0, 4000.0) // Blackwell B200 HBM3e ~8 TB/s, FP8 sustained ~4 PFLOPS
    } else if lower.contains("h200") {
        (4800.0, 1780.0) // H200 SXM: 4.8 TB/s HBM3e, 1979 FP8 peak
    } else if lower.contains("h100") {
        (3350.0, 1780.0) // H100 SXM: 3.35 TB/s HBM3, 1979 FP8 peak
    } else if lower.contains("l40s") {
        (864.0, 660.0) // L40S: 733 FP8 peak
    } else if lower.contains(" l4") || lower.contains("l4 ") || lower.contains("l4-") {
        (300.0, 220.0) // L4 24 GB: 300 GB/s, 242 FP8 peak
    } else if lower.contains("t4") {
        (320.0, 58.0) // T4: 65 FP16 peak, no FP8
    } else if lower.contains("a100") {
        if lower.contains("80") || vram >= 60u64 << 30 {
            (2039.0, 280.0) // A100 80GB SXM: 312 BF16 peak, no FP8
        } else {
            (1555.0, 280.0) // A100 40GB SXM/PCIe
        }
    } else if lower.contains("a6000") {
        (768.0, 140.0) // RTX A6000 48GB: 155 BF16 peak, no FP8
    } else if lower.contains("a10g") || lower.contains(" a10") {
        (600.0, 112.0) // A10G/A10 24GB: 125 BF16 peak, no FP8
    } else if lower.contains("4090") {
        (1008.0, 300.0) // RTX 4090: 331 FP8 peak
    } else if lower.contains("4080") {
        (717.0, 210.0) // RTX 4080 16GB: ~233 FP8 peak
    } else if lower.contains("4070") {
        (504.0, 140.0) // RTX 4070 12GB: ~155 FP8 peak
    } else if lower.contains("3090") {
        (936.0, 130.0) // RTX 3090: 142 BF16 peak, no FP8
    } else if lower.contains("3080") {
        (760.0, 105.0) // RTX 3080: 119 BF16 peak
    } else if lower.contains("5060 ti") {
        (448.0, 120.0)
    } else if lower.contains("5070 ti") {
        (896.0, 230.0)
    } else if lower.contains("5090") {
        (1792.0, 700.0)
    } else if lower.contains("pro 6000") {
        (1592.0, 900.0)
    } else if lower.contains("5060") {
        (448.0, 110.0)
    } else if lower.contains("5070") {
        (896.0, 200.0)
    } else {
        arch_default(major, minor)
    }
}

/// Architecture-aware default link for a probed device. Datacenter SXM parts
/// (A100/H100/H200) are assumed to be NVLinked; everything else gets the
/// PCIe generation typical for its architecture (Gen4 for Ampere/Ada and
/// pre-Blackwell datacenter parts, Gen5 for Blackwell sm120+, Gen3 for
/// Turing).
///
/// TODO: replace the heuristic with a real NVLink query
/// (`cuDeviceGetNvLinkState` per pair or NVML topology) once bound.
pub fn probe_link_for(name: &str, major: u32, _minor: u32) -> LinkKind {
    let lower = name.to_ascii_lowercase();
    if lower.contains("a100") && lower.contains("sxm") {
        LinkKind::Nvlink3
    } else if (lower.contains("h100") || lower.contains("h200")) && lower.contains("sxm") {
        LinkKind::Nvlink
    } else if lower.contains("h100") || lower.contains("h200") {
        LinkKind::Pcie5
    } else if lower.contains("a100") || lower.contains("a6000") || lower.contains("a10")
        || lower.contains("l40") || lower.contains("l4")
        || lower.contains("4090") || lower.contains("4080") || lower.contains("4070")
        || lower.contains("3090") || lower.contains("3080")
    {
        LinkKind::Pcie4
    } else if major == 12 || major >= 10 {
        LinkKind::Pcie5
    } else if major >= 8 {
        LinkKind::Pcie4
    } else {
        LinkKind::Pcie3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn homogeneous_fleet_links_and_totals() {
        let topo = homogeneous_sm120(2, 16 << 30, 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        assert_eq!(topo.devices.len(), 2);
        assert_eq!(topo.total_vram_bytes(), 32u64 << 30);
        assert_eq!(topo.link_between(0, 1).bandwidth_gbps, 55.0);
        assert!(topo.devices.iter().all(|d| d.is_sm120_family()));
        assert_eq!(topo.devices[0].total_vram_gib(), 16.0);
    }

    #[test]
    fn topology_rejects_empty_and_duplicates() {
        assert!(GpuTopology::new(vec![], vec![]).is_err());
        let a = presets::rtx5060ti_16gb(0);
        let mut b = a.clone();
        b.ordinal = 0;
        assert!(GpuTopology::new(vec![a, b], vec![]).is_err());
    }

    #[test]
    fn select_restricts_devices() {
        let topo = homogeneous_sm120(4, 16 << 30, 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        let sel = topo.select(&[1, 3]).unwrap();
        assert_eq!(sel.ordinals(), vec![1, 3]);
        assert!(topo.select(&[]).is_err());
        assert!(topo.select(&[9]).is_err());
    }

    #[test]
    fn presets_cover_5060ti() {
        let d = presets::rtx5060ti_16gb(0);
        assert_eq!(d.sm(), 120);
        assert_eq!(d.total_vram_bytes, 16u64 << 30);
        assert!(d.memory_bandwidth_gbps > 0.0);
    }

    #[test]
    fn older_nvidia_presets_have_sane_values() {
        let t4 = presets::t4_16gb(0);
        assert_eq!(t4.sm(), 75);
        assert_eq!(t4.sm_count, 40);
        assert_eq!(t4.total_vram_bytes, 16u64 << 30);
        assert_eq!(t4.memory_bandwidth_gbps, 320.0);
        assert!(t4.tensor_tflops >= 55.0 && t4.tensor_tflops <= 65.0);
        assert!(!t4.supports_fp8_native());
        assert!(!t4.supports_bf16_tensor());
        assert!(t4.has_tensor_cores());
        assert_eq!(t4.link, LinkKind::Pcie3);

        let a100_40 = presets::a100_sxm_40gb(0);
        assert_eq!(a100_40.sm(), 80);
        assert_eq!(a100_40.sm_count, 108);
        assert_eq!(a100_40.total_vram_bytes, 40u64 << 30);
        assert_eq!(a100_40.memory_bandwidth_gbps, 1555.0);
        assert!(a100_40.supports_bf16_tensor());
        assert!(!a100_40.supports_fp8_native());
        assert_eq!(a100_40.link, LinkKind::Nvlink3);

        let a100_80 = presets::a100_sxm_80gb(0);
        assert_eq!(a100_80.sm(), 80);
        assert_eq!(a100_80.total_vram_bytes, 80u64 << 30);
        assert_eq!(a100_80.memory_bandwidth_gbps, 2039.0);
        assert!(a100_80.tensor_tflops >= 280.0 && a100_80.tensor_tflops <= 312.0);

        let a100_pcie = presets::a100_pcie_40gb(0);
        assert_eq!(a100_pcie.link, LinkKind::Pcie4);
        assert_eq!(a100_pcie.link.bandwidth_gbps(), 26.0);

        let l40s = presets::l40s_48gb(0);
        assert_eq!(l40s.sm(), 89);
        assert_eq!(l40s.sm_count, 142);
        assert_eq!(l40s.total_vram_bytes, 48u64 << 30);
        assert_eq!(l40s.memory_bandwidth_gbps, 864.0);
        assert!(l40s.tensor_tflops > 600.0 && l40s.tensor_tflops <= 733.0);
        assert!(l40s.supports_fp8_native());
        assert!(!l40s.is_sm120_family());
        assert_eq!(l40s.link, LinkKind::Pcie4);

        let rtx4090 = presets::rtx_4090_24gb(0);
        assert_eq!(rtx4090.sm(), 89);
        assert_eq!(rtx4090.sm_count, 128);
        assert_eq!(rtx4090.total_vram_bytes, 24u64 << 30);
        assert_eq!(rtx4090.memory_bandwidth_gbps, 1008.0);
        assert!(rtx4090.supports_fp8_native());

        let h100 = presets::h100_sxm_80gb(0);
        assert_eq!(h100.sm(), 90);
        assert_eq!(h100.sm_count, 132);
        assert_eq!(h100.total_vram_bytes, 80u64 << 30);
        assert_eq!(h100.memory_bandwidth_gbps, 3350.0);
        assert!(h100.tensor_tflops > 1700.0 && h100.tensor_tflops <= 1979.0);
        assert!(h100.supports_fp8_native());
        assert_eq!(h100.link, LinkKind::Nvlink);
        assert_eq!(h100.link.bandwidth_gbps(), 450.0);

        let h200 = presets::h200_sxm_141gb(0);
        assert_eq!(h200.sm(), 90);
        assert_eq!(h200.total_vram_bytes, 141u64 << 30);
        assert_eq!(h200.memory_bandwidth_gbps, 4800.0);

        let a6000 = presets::rtx_a6000_48gb(0);
        assert_eq!(a6000.sm(), 86);
        assert!(!a6000.supports_fp8_native());
        assert_eq!(a6000.memory_bandwidth_gbps, 768.0);

        let a10g = presets::a10g_24gb(0);
        assert_eq!(a10g.sm(), 86);
        assert_eq!(a10g.memory_bandwidth_gbps, 600.0);
        assert!(!a10g.supports_fp8_native());

        // Existing SM_120 presets unchanged.
        assert!(presets::rtx5060ti_16gb(0).supports_fp8_native());
        assert!(presets::rtx5060ti_16gb(0).is_sm120_family());
    }

    #[test]
    fn probe_preset_for_device_matches_names_and_arch_fallback() {
        let gib = 1u64 << 30;
        assert_eq!(
            preset_for_device("NVIDIA Tesla T4", 7, 5, 16 * gib),
            (320.0, 58.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA A100-SXM4-40GB", 8, 0, 40 * gib),
            (1555.0, 280.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA A100-SXM4-80GB", 8, 0, 80 * gib),
            (2039.0, 280.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA A100-PCIE-40GB", 8, 0, 40 * gib),
            (1555.0, 280.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA L40S", 8, 9, 48 * gib),
            (864.0, 660.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA H100 80GB HBM3", 9, 0, 80 * gib),
            (3350.0, 1780.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA H200", 9, 0, 141 * gib),
            (4800.0, 1780.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA GeForce RTX 4090", 8, 9, 24 * gib),
            (1008.0, 300.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA RTX A6000", 8, 6, 48 * gib),
            (768.0, 140.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA A10G", 8, 6, 24 * gib),
            (600.0, 112.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA A10", 8, 6, 24 * gib),
            (600.0, 112.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA L4", 8, 9, 24 * gib),
            (300.0, 220.0)
        );
        // Existing Blackwell name matches preserved.
        assert_eq!(
            preset_for_device("NVIDIA GeForce RTX 5060 Ti", 12, 0, 16 * gib),
            (448.0, 120.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA GeForce RTX 5070 Ti", 12, 0, 16 * gib),
            (896.0, 230.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA RTX PRO 6000 Blackwell", 12, 0, 96 * gib),
            (1592.0, 900.0)
        );
        // Unknown names fall back to the arch-aware default, not always sm120.
        assert_eq!(
            preset_for_device("NVIDIA Unlisted Ampere Part", 8, 0, 40 * gib),
            (1555.0, 280.0)
        );
        assert_eq!(
            preset_for_device("NVIDIA Unlisted Blackwell Part", 12, 0, 24 * gib),
            (896.0, 230.0)
        );
    }

    #[test]
    fn probe_links_follow_architecture_and_sxm_name() {
        assert_eq!(probe_link_for("NVIDIA Tesla T4", 7, 5), LinkKind::Pcie3);
        assert_eq!(
            probe_link_for("NVIDIA A100-SXM4-80GB", 8, 0),
            LinkKind::Nvlink3
        );
        assert_eq!(
            probe_link_for("NVIDIA A100-PCIE-40GB", 8, 0),
            LinkKind::Pcie4
        );
        assert_eq!(probe_link_for("NVIDIA H100 SXM", 9, 0), LinkKind::Nvlink);
        assert_eq!(probe_link_for("NVIDIA H100 PCIe", 9, 0), LinkKind::Pcie5);
        assert_eq!(probe_link_for("NVIDIA L40S", 8, 9), LinkKind::Pcie4);
        assert_eq!(probe_link_for("NVIDIA GeForce RTX 4090", 8, 9), LinkKind::Pcie4);
        assert_eq!(probe_link_for("Unknown SM120", 12, 0), LinkKind::Pcie5);
        assert_eq!(probe_link_for("Unknown SM80", 8, 0), LinkKind::Pcie4);
        assert_eq!(probe_link_for("Unknown SM75", 7, 5), LinkKind::Pcie3);
    }

    #[test]
    fn supported_architectures_start_at_sm75() {
        assert!(!is_supported_arch(7, 0)); // Volta V100: dropped (CUDA 13 minimum)
        assert!(is_supported_arch(7, 5)); // Turing T4
        assert!(is_supported_arch(8, 0));
        assert!(is_supported_arch(8, 6));
        assert!(is_supported_arch(8, 9));
        assert!(is_supported_arch(9, 0));
        assert!(is_supported_arch(10, 0));
        assert!(is_supported_arch(12, 0));
        assert!(is_supported_arch(12, 1));
        assert!(is_supported_arch(13, 0));
    }

    #[test]
    fn homogeneous_generic_constructor_covers_all_presets() {
        // (major, minor, vram GiB, bw, tflops, sms, link, native fp8)
        let cases = [
            (7, 5, 16, 320.0, 58.0, 40, LinkKind::Pcie3, false),
            (8, 0, 80, 2039.0, 280.0, 108, LinkKind::Nvlink3, false),
            (8, 9, 48, 864.0, 660.0, 142, LinkKind::Pcie4, true),
            (9, 0, 80, 3350.0, 1780.0, 132, LinkKind::Nvlink, true),
            (12, 0, 16, 448.0, 120.0, 36, LinkKind::Pcie5, true),
        ];
        for (major, minor, vram_gib, bw, tf, sms, link, fp8) in cases {
            let topo = homogeneous(
                2,
                major,
                minor,
                vram_gib << 30,
                bw,
                tf,
                sms,
                link,
            )
            .unwrap();
            assert_eq!(topo.devices.len(), 2);
            assert_eq!(topo.total_vram_bytes(), 2 * (vram_gib << 30));
            for d in &topo.devices {
                assert_eq!(d.major, major);
                assert_eq!(d.minor, minor);
                assert_eq!(d.sm(), major * 10 + minor);
                assert_eq!(d.sm_count, sms);
                assert_eq!(d.total_vram_bytes, vram_gib << 30);
                assert_eq!(d.free_vram_bytes, vram_gib << 30);
                assert_eq!(d.memory_bandwidth_gbps, bw);
                assert_eq!(d.tensor_tflops, tf);
                assert_eq!(d.link, link);
                assert_eq!(d.supports_fp8_native(), fp8);
            }
            assert_eq!(topo.all_support_fp8_native(), fp8);
            assert_eq!(topo.link_between(0, 1).kind, link);
            assert_eq!(topo.link_between(0, 1).bandwidth_gbps, link.bandwidth_gbps());
        }
        assert!(homogeneous(0, 7, 5, 16 << 30, 320.0, 58.0, 40, LinkKind::Pcie3).is_err());
    }

    #[test]
    fn effective_tflops_follow_precision_and_architecture() {
        let t4 = presets::t4_16gb(0);
        // Turing has no FP8/BF16: dequantize to FP16 at 58 TFLOP/s, derated 10%.
        assert!((t4.effective_tensor_tflops(WeightPrecision::Fp8Block) - 58.0 * 0.9).abs() < 1e-9);
        assert_eq!(t4.effective_tensor_tflops(WeightPrecision::Fp16), 58.0);
        assert_eq!(t4.effective_tensor_tflops(WeightPrecision::Bf16), 58.0);

        let a100 = presets::a100_sxm_80gb(0);
        assert!((a100.effective_tensor_tflops(WeightPrecision::Fp8Block) - 280.0 * 0.9).abs() < 1e-9);
        assert_eq!(a100.effective_tensor_tflops(WeightPrecision::Bf16), 280.0);

        let l40s = presets::l40s_48gb(0);
        // Ada has native FP8 (stored as tensor_tflops), BF16 is half, FP4
        // falls back to BF16 with the dequant derate.
        assert_eq!(l40s.effective_tensor_tflops(WeightPrecision::Fp8Block), 660.0);
        assert_eq!(l40s.effective_tensor_tflops(WeightPrecision::Bf16), 330.0);
        assert!((l40s.effective_tensor_tflops(WeightPrecision::Fp4Block) - 330.0 * 0.9).abs() < 1e-9);

        let h100 = presets::h100_sxm_80gb(0);
        assert_eq!(h100.effective_tensor_tflops(WeightPrecision::Fp8Block), 1780.0);
        assert_eq!(h100.effective_tensor_tflops(WeightPrecision::Bf16), 890.0);

        // SM_120 Blackwell: FP8 and FP4 native, BF16 half. Unchanged from
        // the old behavior, which charged `tensor_tflops` directly.
        let b200 = presets::rtx_pro_6000_96gb(0);
        assert_eq!(b200.effective_tensor_tflops(WeightPrecision::Fp8Block), 900.0);
        assert_eq!(b200.effective_tensor_tflops(WeightPrecision::Fp4Block), 900.0);
        assert_eq!(b200.effective_tensor_tflops(WeightPrecision::Bf16), 450.0);

        // Aggregate helper sums per-device effective rates.
        let mut a100_second = a100.clone();
        a100_second.ordinal = 1;
        let fleet = presets::fleet(vec![t4.clone(), a100_second], LinkKind::Nvlink3).unwrap();
        let expected = t4.effective_tensor_tflops(WeightPrecision::Fp8Block)
            + a100.effective_tensor_tflops(WeightPrecision::Fp8Block);
        assert!((fleet.effective_compute_tflops(WeightPrecision::Fp8Block) - expected).abs() < 1e-9);
        assert!(!fleet.all_support_fp8_native());
    }
}
