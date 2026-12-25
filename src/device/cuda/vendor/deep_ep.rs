//! Ported from C++/Python: `vendor/DeepEP` @
//! `f6aa38fe06cd4a0489e7730365d4e0114970a2f3`
//! (`csrc/buffers/{base,ep,engram,bucket,pp}.hpp`, `csrc/comm/api.hpp`,
//! `csrc/python_api.cpp`, `deep_ep/__init__.py`).
//!
//! NVIDIA/CUDA-only typed ABI layer for DeepEP expert-parallel communication:
//! `EPBuffer` dispatch/combine, `EngramBuffer` remote table fetch, `BucketBuffer`
//! (reduce-scatter / all-reduce / all-gather), `PPBuffer` ring send/recv, plus
//! NCCL communicator and event helpers. Buffers are opaque handles owned by the
//! C-ABI shim (`csrc/cuda_shims/deep_ep_shim.hpp`).

use std::os::raw::c_void;

use crate::device::cuda::ffi::{cached_library, CudaStreamT, DynLib, NcclCommT};
use crate::device::{DeviceBackendError, DeviceKind};

/// `deep_ep.get_num_tma_alignment()`.
pub const TMA_ALIGNMENT_BYTES: usize = 32;
/// `deep_ep.get_num_rdma_alignment()` (shim value; upstream asserts a 128B multiple).
pub const RDMA_ALIGNMENT_BYTES: usize = 64;
/// `deep_ep.get_num_allocation_alignment()` (2 MiB).
pub const ALLOCATION_ALIGNMENT_BYTES: usize = 2 * 1024 * 1024;
/// Low-latency buffer alignment.
pub const LOW_LATENCY_ALIGNMENT_BYTES: usize = 128;
/// `layout::EngramWorkspace::kNumMaxLayers`.
pub const MAX_ENGRAM_LAYERS: usize = 128;
/// `comm::kNumMaxContexts`.
pub const MAX_CONTEXTS: usize = 8;
/// `comm::kNumMaxBuckets`.
pub const MAX_BUCKETS: usize = 64;
/// `kDefaultQPDepth`.
pub const DEFAULT_QP_DEPTH: usize = 1024;
/// Flush depth reserve inside `EngramBuffer::kFlushDepthReserve`.
pub const ENGRAM_FLUSH_DEPTH_RESERVE: usize = 256;

/// `topk_idx_t` width switch (`EP_NUM_TOPK_IDX_BITS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TopkIdxType {
    #[default]
    I64,
    I32,
}

impl TopkIdxType {
    pub const fn itemsize(self) -> usize {
        match self {
            TopkIdxType::I64 => 8,
            TopkIdxType::I32 => 4,
        }
    }
}

/// `(num_rdma_ranks, num_nvl_ranks)` from `comm::get_physical_domain_size`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DomainSize {
    pub first: i32,
    pub second: i32,
}

/// `(num_rdma_peers, gin_min_stride)` from `comm::get_gin_min_stride`.
pub use DomainSize as GinMinStride;

/// `symmetric::shared_handle_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedHandle {
    pub pid: i32,
    pub fd: i32,
}

/// One bucket `(offset, num_bytes)` in a `BucketBuffer` region.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BucketDesc {
    pub offset: i64,
    pub num_bytes: i64,
}

/// `(num_gpu_bytes, num_rdma_storage_bytes)` from `EngramBuffer::calculate_storage_size`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngramStorageSize {
    pub num_gpu_bytes: i64,
    pub num_rdma_storage_bytes: i64,
}

/// `(num_qps, qp_depth, restrict_rd_atomic)` from `EngramBuffer::get_theoretical_config`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngramTheoryConfig {
    pub num_qps: i32,
    pub qp_depth: i32,
    pub restrict_rd_atomic: i32,
}

/// `EventOverlap` / `EventHandle` stream-event state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventHandle {
    /// Opaque shim handle; `None` before `event_capture`.
    pub raw: Option<usize>,
}

impl EventHandle {
    pub fn is_captured(&self) -> bool {
        self.raw.is_some()
    }
}

/// `EventOverlap`: an event plus its per-stream wait bookkeeping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventOverlap {
    pub event: EventHandle,
    /// Streams that already waited on this event (Python `set`).
    pub waited: usize,
}

/// Load the DeepEP C-ABI shim (`libdragha_engine_deep_ep`).
pub fn shim_library() -> Result<&'static DynLib, String> {
    cached_library(
        "dragha_engine_deep_ep",
        &[
            "libdragha_engine_deep_ep.so",
            "libdragha_engine_deep_ep.dylib",
            "dragha_engine_deep_ep.dll",
        ],
    )
}

fn last_error() -> String {
    shim_library()
        .ok()
        .and_then(|lib| unsafe {
            lib.symbol::<unsafe extern "C" fn() -> *const std::os::raw::c_char>(
                "deep_ep_last_error",
            )
            .ok()
        })
        .map(|f| unsafe {
            let ptr = f();
            if ptr.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        })
        .unwrap_or_default()
}

fn check(op: &str, code: i32) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    let detail = last_error();
    let kind = match code {
        -1 => "invalid argument",
        -2 => "CUDA error",
        -3 => "NCCL error",
        -4 => "unsupported",
        _ => "internal error",
    };
    if detail.is_empty() {
        Err(format!("{op} failed: {kind} ({code})"))
    } else {
        Err(format!("{op} failed: {kind} ({code}): {detail}"))
    }
}

macro_rules! c_fn {
    ($lib:expr, $name:literal, $ty:ty) => {{
        let f: $ty = unsafe { $lib.symbol($name)? };
        f
    }};
}

// ---------------------------------------------------------------------------
// Process-global constants and domain queries
// ---------------------------------------------------------------------------

pub fn get_num_allocation_alignment() -> Result<usize, String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_get_num_allocation_alignment",
        unsafe extern "C" fn() -> i32
    );
    Ok(unsafe { f() }.max(0) as usize)
}

pub fn get_num_rdma_alignment() -> Result<usize, String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_get_num_rdma_alignment",
        unsafe extern "C" fn() -> i32
    );
    Ok(unsafe { f() }.max(0) as usize)
}

pub fn get_num_tma_alignment() -> Result<usize, String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_get_num_tma_alignment",
        unsafe extern "C" fn() -> i32
    );
    Ok(unsafe { f() }.max(0) as usize)
}

pub fn get_topk_idx_type() -> Result<TopkIdxType, String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_get_topk_idx_bits",
        unsafe extern "C" fn() -> i32
    );
    match unsafe { f() } {
        32 => Ok(TopkIdxType::I32),
        64 => Ok(TopkIdxType::I64),
        other => Err(format!("unexpected topk_idx bit width {other}")),
    }
}

/// One rank's NCCL unique id (`ncclGetUniqueId`).
pub fn get_local_nccl_unique_id() -> Result<[u8; 128], String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_get_local_nccl_unique_id",
        unsafe extern "C" fn(*mut u8) -> i32
    );
    let mut id = [0u8; 128];
    check("deep_ep_get_local_nccl_unique_id", unsafe {
        f(id.as_mut_ptr())
    })?;
    Ok(id)
}

/// `deep_ep.get_physical_domain_size(comm)`.
pub fn get_physical_domain_size(comm: NcclCommT) -> Result<DomainSize, String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_get_physical_domain_size",
        unsafe extern "C" fn(NcclCommT, *mut DomainSize) -> i32
    );
    let mut out = DomainSize::default();
    check("deep_ep_get_physical_domain_size", unsafe {
        f(comm, &mut out)
    })?;
    Ok(out)
}

/// `deep_ep.get_logical_domain_size(comm)` (`allow_hybrid_mode = false`).
pub fn get_logical_domain_size(comm: NcclCommT) -> Result<DomainSize, String> {
    get_logical_domain_size_with_hybrid(comm, false)
}

/// `deep_ep.get_logical_domain_size(comm, allow_hybrid_mode)`.
pub fn get_logical_domain_size_with_hybrid(
    comm: NcclCommT,
    allow_hybrid_mode: bool,
) -> Result<DomainSize, String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_get_logical_domain_size",
        unsafe extern "C" fn(NcclCommT, i32, *mut DomainSize) -> i32
    );
    let mut out = DomainSize::default();
    check("deep_ep_get_logical_domain_size", unsafe {
        f(comm, i32::from(allow_hybrid_mode), &mut out)
    })?;
    Ok(out)
}

/// `deep_ep.get_gin_min_stride(comm)`.
pub fn get_gin_min_stride(comm: NcclCommT) -> Result<GinMinStride, String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_get_gin_min_stride",
        unsafe extern "C" fn(NcclCommT, *mut GinMinStride) -> i32
    );
    let mut out = GinMinStride::default();
    check("deep_ep_get_gin_min_stride", unsafe { f(comm, &mut out) })?;
    Ok(out)
}

pub fn destroy_all_managed_nccl_comm() -> Result<(), String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_destroy_all_managed_nccl_comm",
        unsafe extern "C" fn() -> i32
    );
    check("deep_ep_destroy_all_managed_nccl_comm", unsafe { f() })
}

/// `comm::get_comm_stream()`.
pub fn get_comm_stream() -> Result<CudaStreamT, String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_get_comm_stream",
        unsafe extern "C" fn(*mut CudaStreamT) -> i32
    );
    let mut stream: CudaStreamT = std::ptr::null_mut();
    check("deep_ep_get_comm_stream", unsafe { f(&mut stream) })?;
    Ok(stream)
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

pub fn event_capture(stream: CudaStreamT) -> Result<EventHandle, String> {
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_event_capture",
        unsafe extern "C" fn(CudaStreamT, *mut *mut c_void) -> i32
    );
    let mut raw: *mut c_void = std::ptr::null_mut();
    check("deep_ep_event_capture", unsafe { f(stream, &mut raw) })?;
    Ok(EventHandle {
        raw: Some(raw as usize),
    })
}

pub fn event_current_stream_wait(event: &EventHandle, stream: CudaStreamT) -> Result<(), String> {
    let raw = event
        .raw
        .ok_or_else(|| "event_current_stream_wait: event was not captured".to_string())?;
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_event_current_stream_wait",
        unsafe extern "C" fn(*mut c_void, CudaStreamT) -> i32
    );
    check("deep_ep_event_current_stream_wait", unsafe {
        f(raw as *mut c_void, stream)
    })
}

pub fn event_record_ptr(event: &EventHandle, ptr: u64, num_bytes: i64) -> Result<(), String> {
    let raw = event
        .raw
        .ok_or_else(|| "event_record_ptr: event was not captured".to_string())?;
    if ptr == 0 {
        return Err("event_record_ptr: null pointer".to_string());
    }
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_event_record_ptr",
        unsafe extern "C" fn(*mut c_void, *const c_void, i64) -> i32
    );
    check("deep_ep_event_record_ptr", unsafe {
        f(raw as *mut c_void, ptr as *const c_void, num_bytes)
    })
}

pub fn event_destroy(event: EventHandle) -> Result<(), String> {
    let Some(raw) = event.raw else {
        return Ok(());
    };
    let lib = shim_library()?;
    let f = c_fn!(
        lib,
        "deep_ep_event_destroy",
        unsafe extern "C" fn(*mut c_void) -> i32
    );
    check("deep_ep_event_destroy", unsafe { f(raw as *mut c_void) })
}

// ---------------------------------------------------------------------------
// Buffer sizing (host-only, mirrors the C++ assertions)
// ---------------------------------------------------------------------------

/// `EPBuffer::get_rdma_and_nvl_bytes` host-side sizing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RdmaAndNvlBytes {
    pub rdma_bytes: i64,
    pub nvl_bytes: i64,
}

/// `low_latency_rdma_size_hint` / `calculate_ep_buffer_size` validation.
pub fn validate_ep_buffer_sizing(
    num_max_dispatch_tokens_per_rank: usize,
    hidden: usize,
    num_ranks: usize,
    num_experts: usize,
) -> Result<(), String> {
    if num_max_dispatch_tokens_per_rank == 0 || hidden == 0 || num_ranks == 0 || num_experts == 0 {
        return Err(
            "EP buffer sizing requires positive tokens, hidden, ranks and experts".to_string(),
        );
    }
    if num_ranks > 1024 {
        return Err(format!(
            "num_ranks {num_ranks} exceeds DeepEP's 1024-rank limit"
        ));
    }
    Ok(())
}

/// `EngramBuffer::calculate_storage_size` pure host math (matches the C++ body).
pub fn engram_calculate_storage_size(
    num_entries_per_layer: &[i32],
    hidden: usize,
    elem_size: usize,
    num_max_tokens: usize,
    num_entries_per_token: usize,
    num_sf_packs: usize,
    num_rdma_ranks: usize,
) -> Result<EngramStorageSize, String> {
    if num_entries_per_layer.is_empty() {
        return Err("engram: num_entries_per_layer must not be empty".to_string());
    }
    if num_max_tokens == 0 || num_entries_per_token == 0 || elem_size == 0 || hidden == 0 {
        return Err("engram: sizes must be positive".to_string());
    }
    if num_entries_per_layer.len() > MAX_ENGRAM_LAYERS {
        return Err(format!(
            "engram: {} layers exceed the workspace limit of {MAX_ENGRAM_LAYERS}",
            num_entries_per_layer.len()
        ));
    }
    let num_bytes_per_entry = hidden * elem_size;
    if num_bytes_per_entry % RDMA_ALIGNMENT_BYTES != 0 {
        return Err(format!(
            "engram: hidden*elem_size ({num_bytes_per_entry}) must be a multiple of {RDMA_ALIGNMENT_BYTES}"
        ));
    }
    let align = |v: i64| {
        let step = ALLOCATION_ALIGNMENT_BYTES as i64;
        ((v + step - 1) / step) * step
    };
    let num_recv = align(
        (num_entries_per_layer.len() * num_max_tokens * num_entries_per_token * num_bytes_per_entry)
            as i64,
    );
    let num_total_entries: i64 = num_entries_per_layer.iter().map(|&n| n.max(0) as i64).sum();
    let num_rdma_storage = align(num_total_entries * num_bytes_per_entry as i64);
    // `sf_pack_t` is one u32 word.
    let num_sf_bytes = if num_sf_packs == 0 {
        0
    } else {
        align(num_total_entries * num_rdma_ranks as i64 * num_sf_packs as i64 * 4)
    };
    Ok(EngramStorageSize {
        num_gpu_bytes: num_recv + num_sf_bytes,
        num_rdma_storage_bytes: num_rdma_storage,
    })
}

/// `EngramBuffer::get_theoretical_config` pure host math.
pub fn engram_theoretical_config(
    num_layers: usize,
    num_max_tokens: usize,
    num_entries_per_token: usize,
    nic_read_mpps: f32,
    num_max_read_requests_per_qp: usize,
    num_rdma_peers: usize,
) -> Result<EngramTheoryConfig, String> {
    if num_layers == 0
        || num_max_tokens == 0
        || num_entries_per_token == 0
        || nic_read_mpps <= 0.0
        || num_max_read_requests_per_qp == 0
        || num_rdma_peers == 0
    {
        return Err("engram theoretical config: all inputs must be positive".to_string());
    }
    const READ_RTT_SECONDS: f32 = 10e-6;
    let num_qps = ((nic_read_mpps * 1e6 * READ_RTT_SECONDS
        / num_max_read_requests_per_qp as f32
        / num_rdma_peers as f32)
        .ceil() as i64)
        .max(1) as usize;
    let num_requests = num_layers * num_max_tokens * num_entries_per_token;
    let num_required_slots = num_requests.div_ceil(num_qps * num_rdma_peers);
    if num_required_slots > 32768 {
        let num_min_qps =
            ((num_requests as f32 / (32768.0 * num_rdma_peers as f32)).ceil() as usize).max(1);
        let num_min_qps = ((num_min_qps as f32) * 1.05).ceil() as usize;
        return Ok(EngramTheoryConfig {
            num_qps: num_min_qps as i32,
            qp_depth: 32768,
            restrict_rd_atomic: 1,
        });
    }
    let mut qp_depth = DEFAULT_QP_DEPTH;
    while qp_depth < num_required_slots && qp_depth < 32768 {
        qp_depth *= 2;
    }
    Ok(EngramTheoryConfig {
        num_qps: num_qps as i32,
        qp_depth: qp_depth as i32,
        restrict_rd_atomic: 0,
    })
}

// ---------------------------------------------------------------------------
// Opaque buffer handles
// ---------------------------------------------------------------------------

/// Opaque `EPBuffer` handle owned by the shim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpBuffer {
    raw: *mut c_void,
}

unsafe impl Send for EpBuffer {}
unsafe impl Sync for EpBuffer {}

impl EpBuffer {
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    /// `buffer.get_rdma_and_nvl_bytes()`.
    pub fn rdma_and_nvl_bytes(&self) -> Result<RdmaAndNvlBytes, String> {
        let lib = shim_library()?;
        let f = c_fn!(
            lib,
            "deep_ep_get_rdma_and_nvl_bytes",
            unsafe extern "C" fn(*mut c_void, *mut RdmaAndNvlBytes) -> i32
        );
        let mut out = RdmaAndNvlBytes::default();
        check("deep_ep_get_rdma_and_nvl_bytes", unsafe {
            f(self.raw, &mut out)
        })?;
        Ok(out)
    }

    /// `buffer.destroy()`.
    pub fn destroy(&self, stream: CudaStreamT) -> Result<(), String> {
        let lib = shim_library()?;
        let f = c_fn!(
            lib,
            "deep_ep_ep_buffer_destroy",
            unsafe extern "C" fn(*mut c_void, CudaStreamT) -> i32
        );
        check("deep_ep_ep_buffer_destroy", unsafe { f(self.raw, stream) })
    }
}

/// Opaque `EngramBuffer` handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramBuffer {
    raw: *mut c_void,
}

unsafe impl Send for EngramBuffer {}
unsafe impl Sync for EngramBuffer {}

impl EngramBuffer {
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn destroy(&self, stream: CudaStreamT) -> Result<(), String> {
        let lib = shim_library()?;
        let f = c_fn!(
            lib,
            "deep_ep_engram_buffer_destroy",
            unsafe extern "C" fn(*mut c_void, CudaStreamT) -> i32
        );
        check("deep_ep_engram_buffer_destroy", unsafe {
            f(self.raw, stream)
        })
    }
}

/// Opaque `BucketBuffer` handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketBuffer {
    raw: *mut c_void,
}

unsafe impl Send for BucketBuffer {}
unsafe impl Sync for BucketBuffer {}

impl BucketBuffer {
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    /// `buffer.storage` pointer and byte length.
    pub fn storage(&self) -> Result<(u64, i64), String> {
        let lib = shim_library()?;
        let f = c_fn!(
            lib,
            "deep_ep_bucket_buffer_storage",
            unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut i64) -> i32
        );
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut bytes: i64 = 0;
        check("deep_ep_bucket_buffer_storage", unsafe {
            f(self.raw, &mut ptr, &mut bytes)
        })?;
        Ok((ptr as u64, bytes))
    }

    pub fn destroy(&self, stream: CudaStreamT) -> Result<(), String> {
        let lib = shim_library()?;
        let f = c_fn!(
            lib,
            "deep_ep_bucket_buffer_destroy",
            unsafe extern "C" fn(*mut c_void, CudaStreamT) -> i32
        );
        check("deep_ep_bucket_buffer_destroy", unsafe {
            f(self.raw, stream)
        })
    }
}

/// Opaque `PPBuffer` handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PpBuffer {
    raw: *mut c_void,
}

unsafe impl Send for PpBuffer {}
unsafe impl Sync for PpBuffer {}

impl PpBuffer {
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn destroy(&self, stream: CudaStreamT) -> Result<(), String> {
        let lib = shim_library()?;
        let f = c_fn!(
            lib,
            "deep_ep_pp_buffer_destroy",
            unsafe extern "C" fn(*mut c_void, CudaStreamT) -> i32
        );
        check("deep_ep_pp_buffer_destroy", unsafe { f(self.raw, stream) })
    }
}

/// `BucketSession`: an in-flight bucket operation on one context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BucketSession {
    pub num_buckets: usize,
    pub num_sms: usize,
}

impl BucketSession {
    pub fn new(num_buckets: usize, num_sms: usize) -> Result<Self, String> {
        if num_buckets == 0 || num_buckets > MAX_BUCKETS {
            return Err(format!(
                "bucket count {num_buckets} outside (0, {MAX_BUCKETS}]"
            ));
        }
        if num_sms == 0 {
            return Err("0-SM collectives are not implemented".to_string());
        }
        Ok(Self {
            num_buckets,
            num_sms,
        })
    }
}

/// `EPHandle`: a dispatch/combine pair produced by `EPBuffer::dispatch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EpHandle {
    pub num_recv_tokens: usize,
    pub event: EventHandle,
}

/// Errors surfaced by buffer construction before touching the shim.
pub fn buffer_unavailable_error() -> String {
    DeviceBackendError(DeviceKind::Cuda).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_constants_match_deep_ep() {
        assert_eq!(TMA_ALIGNMENT_BYTES, 32);
        assert_eq!(ALLOCATION_ALIGNMENT_BYTES, 2 << 20);
        assert_eq!(MAX_BUCKETS, 64);
        assert_eq!(TopkIdxType::I64.itemsize(), 8);
        assert_eq!(TopkIdxType::I32.itemsize(), 4);
    }

    #[test]
    fn engram_storage_size_matches_cpp_formula() {
        // hidden=512, elem_size=2 -> 1024 B per entry, a multiple of 64.
        let size = engram_calculate_storage_size(&[4, 8], 512, 2, 16, 3, 0, 2).unwrap();
        // RDMA storage = align((4 + 8) * 1024, 2 MiB) = 2 MiB
        assert_eq!(size.num_rdma_storage_bytes, 2 * 1024 * 1024);
        // GPU bytes = align(2 layers * 16 tokens * 3 entries * 1024 B) = 98304 -> align -> 2 MiB
        assert_eq!(size.num_gpu_bytes, 2 * 1024 * 1024);
        assert!(engram_calculate_storage_size(&[], 512, 2, 16, 3, 0, 2).is_err());
        assert!(engram_calculate_storage_size(&[1], 512, 4, 16, 3, 0, 2).is_ok());
        assert!(engram_calculate_storage_size(&[1], 100, 1, 16, 3, 0, 2).is_err());
    }

    #[test]
    fn engram_theoretical_config_scales_qps_with_depth() {
        let cfg = engram_theoretical_config(2, 16, 3, 10.0, 64, 2).unwrap();
        assert_eq!(cfg.num_qps, 1);
        assert_eq!(cfg.qp_depth, DEFAULT_QP_DEPTH as i32);
        assert_eq!(cfg.restrict_rd_atomic, 0);
        let big = engram_theoretical_config(128, 4096, 8, 100.0, 32, 1).unwrap();
        assert_eq!(big.qp_depth, 32768);
        assert_eq!(big.restrict_rd_atomic, 1);
        assert!(engram_theoretical_config(0, 16, 3, 10.0, 64, 2).is_err());
    }

    #[test]
    fn bucket_session_and_sizing_validation() {
        assert!(BucketSession::new(4, 8).is_ok());
        assert!(BucketSession::new(0, 8).is_err());
        assert!(BucketSession::new(65, 8).is_err());
        assert!(BucketSession::new(4, 0).is_err());
        assert!(validate_ep_buffer_sizing(64, 512, 8, 256).is_ok());
        assert!(validate_ep_buffer_sizing(0, 512, 8, 256).is_err());
        assert!(validate_ep_buffer_sizing(64, 512, 2048, 256).is_err());
    }

    #[test]
    fn missing_shim_reports_typed_backend_error() {
        if crate::device::cuda::ffi::cuda_available() {
            return;
        }
        let err = get_num_tma_alignment().unwrap_err();
        assert!(err.contains("Cuda backend requires"), "{err}");
        assert!(buffer_unavailable_error().contains("Cuda backend requires"));
    }
}
