//! Ported from Python: `dragha_engine/platform.py` (`PlatformGPU`),
//! `dragha_engine/hugging_face/weights.py`, and C++ `csrc/cuda_utils.cpp`.
//!
//! CUDA device backend module:
//! - [`CudaDevice`]: physical NVIDIA CUDA device handle and SM100/SM103 queries.
//! - [`CudaBuffer`]: owned device-memory allocation with H2D/D2H transfers.
//! - [`PinnedHostBuffer`]: owned, zeroed page-locked staging memory.
//! - [`expert_store`]: bounded expert-slot storage and asynchronous CUDA copies.
//! - [`SafetensorsCheckpoint`]: real multi-shard safetensors reader implementing
//!   [`CheckpointBackend`] with BF16 / F16 / F8_E4M3 / F8_E8M0 / F32 decoding
//!   and optional device staging.
//! - Submodules: [`ffi`], [`graph`], [`comm`], [`vendor`], and [`compute`].

pub mod comm;
pub mod compute;
pub mod expert_store;
pub mod fastmm;
pub mod ffi;
pub mod graph;
pub mod vendor;

pub use expert_store::{
    ExpertByteGeometry, ExpertSlot, ExpertSlotPool, ExpertStoreLimits, ExpertTransport,
};

use crate::model_executor::layers::tilelang_ops::cuda::TlArg;

/// Marshal a device pointer for a TileLang launch.
pub fn tilelang_arg_ptr(ptr: u64) -> TlArg {
    TlArg::ptr(ptr)
}

/// Marshal an `i32` scalar for a TileLang launch.
pub fn tilelang_arg_i32(value: i32) -> TlArg {
    TlArg::i32(value)
}

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::raw::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::device::cuda::ffi::{
    cuda_available, cuda_is_13_or_newer, query_device_properties,
    query_max_persisting_l2_cache_bytes, CUdevResourceDesc, CUgreenCtx, CuDevResource,
    CudaAccessPolicyWindow, CudaDeviceProperties, CudaDriverApi, CudaEventT, CudaRuntimeApi,
    CudaStreamAttrValue, CudaStreamT, CUDA_ACCESS_PROPERTY_NORMAL, CUDA_ACCESS_PROPERTY_PERSISTING,
    CUDA_ERROR_NOT_READY, CUDA_EVENT_DISABLE_TIMING, CUDA_EVENT_RECORD_DEFAULT,
    CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE, CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
    CUDA_MEM_POOL_ATTR_RELEASE_THRESHOLD, CUDA_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, CUDA_SUCCESS,
    CU_DEV_RESOURCE_TYPE_SM, CU_GREEN_CTX_DEFAULT_STREAM,
};
use crate::device::{CheckpointBackend, Device, DeviceKind, DeviceTensor};
use crate::hugging_face::names::scale_name;
use crate::hugging_face::weights::{ue8m0_to_fp32, ShardHeader, INDEX_FILE};

/// Physical CUDA device handle (`Device` trait implementation).
#[derive(Clone, Copy, Debug)]
pub struct CudaDevice {
    pub device_id: i32,
}

impl Default for CudaDevice {
    fn default() -> Self {
        Self { device_id: 0 }
    }
}

impl CudaDevice {
    pub fn new(device_id: i32) -> Result<Self, String> {
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe { (rt.cuda_set_device)(device_id) };
        rt.check(rc, "cudaSetDevice")?;
        Ok(Self { device_id })
    }

    pub fn properties(&self) -> Result<CudaDeviceProperties, String> {
        query_device_properties(self.device_id)
    }

    /// `(free_bytes, total_bytes)` of the device's global memory.
    ///
    /// This is the measurement the worker uses to size the KV cache, so it must
    /// come from the driver and not from a heuristic.
    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        CudaBuffer::empty_global_cache();
        let driver = CudaDriverApi::load()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        let rc = unsafe { (driver.cu_mem_get_info)(&mut free, &mut total) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemGetInfo failed with status {rc}"));
        }
        #[cfg(target_os = "linux")]
        {
            // On unified-memory Linux GPUs (e.g. Grace Blackwell GB10),
            // cuMemGetInfo reports MemFree and excludes clean reclaimable page
            // cache, causing false OOMs after reading large safetensors shards.
            // Detect unified memory when device total matches /proc/meminfo
            // MemTotal within 5% and cu_free tracks MemFree, then use
            // MemAvailable (capped by total) as the effective free memory.
            if let Some((mem_total, mem_free, mem_avail)) = read_linux_proc_meminfo() {
                let total_diff = total.abs_diff(mem_total);
                let free_diff = free.abs_diff(mem_free);
                if mem_total > 0
                    && total_diff <= mem_total / 20
                    && free_diff <= mem_total / 10
                    && mem_avail > free
                {
                    free = mem_avail.min(total);
                }
            }
        }
        Ok((free, total))
    }

    /// Retain freed stream-ordered allocations in the device's default memory pool.
    /// Returns the release threshold read back from CUDA.
    pub fn configure_default_mem_pool_for_inference(
        &self,
        release_threshold: u64,
    ) -> Result<u64, String> {
        let rt = CudaRuntimeApi::load()?;
        rt.check(
            unsafe { (rt.cuda_set_device)(self.device_id) },
            "cudaSetDevice(default memory pool)",
        )?;
        let get_default_pool = rt.cuda_device_get_default_mem_pool.ok_or_else(|| {
            "CUDA runtime does not provide cudaDeviceGetDefaultMemPool".to_string()
        })?;
        let set_attribute = rt
            .cuda_mem_pool_set_attribute
            .ok_or_else(|| "CUDA runtime does not provide cudaMemPoolSetAttribute".to_string())?;
        let get_attribute = rt
            .cuda_mem_pool_get_attribute
            .ok_or_else(|| "CUDA runtime does not provide cudaMemPoolGetAttribute".to_string())?;
        let mut pool = std::ptr::null_mut();
        let rc = unsafe { get_default_pool(&mut pool, self.device_id) };
        rt.check(rc, "cudaDeviceGetDefaultMemPool")?;
        if pool.is_null() {
            return Err("cudaDeviceGetDefaultMemPool returned a null pool".to_string());
        }
        let mut value = release_threshold;
        let rc = unsafe {
            set_attribute(
                pool,
                CUDA_MEM_POOL_ATTR_RELEASE_THRESHOLD,
                (&mut value as *mut u64).cast::<c_void>(),
            )
        };
        rt.check(rc, "cudaMemPoolSetAttribute(release threshold)")?;
        let mut configured = 0u64;
        let rc = unsafe {
            get_attribute(
                pool,
                CUDA_MEM_POOL_ATTR_RELEASE_THRESHOLD,
                (&mut configured as *mut u64).cast::<c_void>(),
            )
        };
        rt.check(rc, "cudaMemPoolGetAttribute(release threshold)")?;
        Ok(configured)
    }

    /// Reserve up to the device maximum for persisting L2 cache lines.
    pub fn configure_persisting_l2_cache(&self, requested_bytes: usize) -> Result<usize, String> {
        let rt = CudaRuntimeApi::load()?;
        rt.check(
            unsafe { (rt.cuda_set_device)(self.device_id) },
            "cudaSetDevice(persisting L2)",
        )?;
        let set_limit = rt
            .cuda_device_set_limit
            .ok_or_else(|| "CUDA runtime does not provide cudaDeviceSetLimit".to_string())?;
        let maximum = query_max_persisting_l2_cache_bytes(self.device_id)?;
        let configured = requested_bytes.min(maximum);
        let rc = unsafe { set_limit(CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE, configured) };
        rt.check(rc, "cudaDeviceSetLimit(persisting L2 cache)")?;
        Ok(configured)
    }

    /// Mark every persisting L2 line on the selected device as normal.
    pub fn reset_persisting_l2_cache(&self) -> Result<(), String> {
        let rt = CudaRuntimeApi::load()?;
        rt.check(
            unsafe { (rt.cuda_set_device)(self.device_id) },
            "cudaSetDevice(reset persisting L2)",
        )?;
        let reset = rt.cuda_ctx_reset_persisting_l2_cache.ok_or_else(|| {
            "CUDA runtime does not provide cudaCtxResetPersistingL2Cache".to_string()
        })?;
        rt.check(unsafe { reset() }, "cudaCtxResetPersistingL2Cache")
    }

    pub fn is_hardware_available() -> bool {
        cuda_available()
    }
}

#[cfg(target_os = "linux")]
fn read_linux_proc_meminfo() -> Option<(usize, usize, usize)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb: Option<usize> = None;
    let mut free_kb: Option<usize> = None;
    let mut avail_kb: Option<usize> = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let key = parts.next()?;
        let val = parts.next().and_then(|v| v.parse::<usize>().ok());
        match key {
            "MemTotal:" => total_kb = val,
            "MemFree:" => free_kb = val,
            "MemAvailable:" => avail_kb = val,
            _ => {}
        }
        if total_kb.is_some() && free_kb.is_some() && avail_kb.is_some() {
            break;
        }
    }
    Some((
        total_kb?.saturating_mul(1024),
        free_kb?.saturating_mul(1024),
        avail_kb?.saturating_mul(1024),
    ))
}

impl Device for CudaDevice {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cuda
    }

    fn synchronize(&self) {
        if let Ok(rt) = CudaRuntimeApi::load() {
            unsafe {
                let _ = (rt.cuda_set_device)(self.device_id);
                let _ = (rt.cuda_device_synchronize)();
            }
        }
    }
}

const MAX_POOLED_ALLOC_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAX_GLOBAL_POOL_BYTES_PER_DEVICE: usize = 3 * 1024 * 1024 * 1024;

#[derive(Default)]
struct DevicePool {
    buckets: HashMap<usize, Vec<u64>>,
    cached_bytes: usize,
}

#[derive(Default)]
struct GlobalCudaPool {
    devices: HashMap<i32, DevicePool>,
}

fn global_cuda_pool() -> &'static Mutex<GlobalCudaPool> {
    static POOL: OnceLock<Mutex<GlobalCudaPool>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(GlobalCudaPool::default()))
}

fn current_device_id(rt: &CudaRuntimeApi) -> i32 {
    let mut dev: std::os::raw::c_int = 0;
    let rc = unsafe { (rt.cuda_get_device)(&mut dev) };
    if rc == CUDA_SUCCESS {
        dev
    } else {
        0
    }
}

fn free_raw_ptrs(ptrs: Vec<u64>) {
    if ptrs.is_empty() {
        return;
    }
    if let Ok(rt) = CudaRuntimeApi::load() {
        for ptr in ptrs {
            unsafe {
                let _ = (rt.cuda_free)(ptr as *mut c_void);
            }
        }
    }
}

fn cuda_malloc_with_oom_retry(
    rt: &CudaRuntimeApi,
    device_id: i32,
    alloc_size: usize,
) -> Result<u64, String> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { (rt.cuda_malloc)(&mut ptr, alloc_size) };
    if rc == CUDA_SUCCESS {
        return Ok(ptr as u64);
    }
    unsafe {
        let _ = (rt.cuda_get_last_error)();
    }
    let freed = CudaBuffer::empty_global_cache_for_device(device_id);
    let freed_any = if freed > 0 {
        freed
    } else {
        CudaBuffer::empty_global_cache_returning_bytes()
    };
    if freed_any > 0 {
        ptr = std::ptr::null_mut();
        let rc_retry = unsafe { (rt.cuda_malloc)(&mut ptr, alloc_size) };
        if rc_retry == CUDA_SUCCESS {
            return Ok(ptr as u64);
        }
        rt.check(rc_retry, "cudaMalloc")?;
    }
    rt.check(rc, "cudaMalloc")?;
    unreachable!()
}

/// Owned CUDA global-memory allocation (`cudaMalloc` / `cudaFree`, or stream-ordered).
#[derive(Debug)]
pub struct CudaBuffer {
    pub ptr: u64,
    pub byte_len: usize,
    owned: bool,
    pool_class: usize,
    device_id: i32,
    free_async_stream: Option<CudaStreamT>,
}

unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

// CUDA stream/event operations are runtime-thread-safe. Resource ownership and
// ordered reuse are enforced by their wrappers or their containing executor.
unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}
unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.owned && self.ptr != 0 {
            let ptr = self.ptr;
            self.ptr = 0;
            if let Some(stream) = self.free_async_stream.take() {
                if let Ok(rt) = CudaRuntimeApi::load() {
                    unsafe {
                        if let Some(free_async) = rt.cuda_free_async {
                            let _ = (rt.cuda_stream_synchronize)(stream);
                            let _ = free_async(ptr as *mut c_void, stream);
                        } else {
                            let _ = (rt.cuda_free)(ptr as *mut c_void);
                        }
                    }
                }
                return;
            }
            if self.pool_class > 0 {
                if let Ok(mut pool) = global_cuda_pool().lock() {
                    let dev_pool = pool.devices.entry(self.device_id).or_default();
                    if dev_pool
                        .cached_bytes
                        .checked_add(self.pool_class)
                        .is_some_and(|next| next <= MAX_GLOBAL_POOL_BYTES_PER_DEVICE)
                    {
                        dev_pool.cached_bytes += self.pool_class;
                        dev_pool
                            .buckets
                            .entry(self.pool_class)
                            .or_default()
                            .push(ptr);
                        return;
                    }
                }
            }
            if let Ok(rt) = CudaRuntimeApi::load() {
                unsafe {
                    let _ = (rt.cuda_free)(ptr as *mut c_void);
                }
            }
        }
    }
}

impl CudaBuffer {
    /// Non-owning CPU placeholder used only when registering graph tensors on a
    /// CPU-only host without CUDA runtime libraries.
    pub(crate) fn unallocated_placeholder(byte_len: usize) -> Self {
        Self {
            ptr: 0,
            byte_len,
            owned: false,
            pool_class: 0,
            device_id: 0,
            free_async_stream: None,
        }
    }

    /// Non-owning view over a VMM VA range owned by `CudaVmmBuffer`
    /// elsewhere; never freed by this handle's `Drop`.
    pub(crate) fn non_owning(ptr: u64, byte_len: usize, device_id: i32) -> Self {
        Self {
            ptr,
            byte_len,
            owned: false,
            pool_class: 0,
            device_id,
            free_async_stream: None,
        }
    }

    /// Borrow a validated subrange of another live device allocation.
    pub fn view_bytes(&self, offset: usize, byte_len: usize) -> Result<Self, String> {
        let end = offset
            .checked_add(byte_len)
            .ok_or("CUDA buffer view overflow")?;
        if end > self.byte_len {
            return Err("CUDA buffer view exceeds its parent allocation".into());
        }
        Ok(Self {
            ptr: self
                .ptr
                .checked_add(offset as u64)
                .ok_or("CUDA pointer overflow")?,
            byte_len,
            owned: false,
            pool_class: 0,
            device_id: self.device_id,
            free_async_stream: None,
        })
    }

    /// Drain all cached device allocations from the global pool for `device_id`,
    /// returning the number of freed bytes.
    fn empty_global_cache_for_device(device_id: i32) -> usize {
        let mut ptrs = Vec::new();
        let mut freed = 0usize;
        if let Ok(mut pool) = global_cuda_pool().lock() {
            if let Some(dev_pool) = pool.devices.remove(&device_id) {
                freed = dev_pool.cached_bytes;
                for (_, bucket) in dev_pool.buckets {
                    ptrs.extend(bucket);
                }
            }
        }
        free_raw_ptrs(ptrs);
        freed
    }

    fn empty_global_cache_returning_bytes() -> usize {
        let mut ptrs = Vec::new();
        let mut freed = 0usize;
        if let Ok(mut pool) = global_cuda_pool().lock() {
            for (_, dev_pool) in pool.devices.drain() {
                freed += dev_pool.cached_bytes;
                for (_, bucket) in dev_pool.buckets {
                    ptrs.extend(bucket);
                }
            }
        }
        free_raw_ptrs(ptrs);
        freed
    }

    /// Release all cached allocations held in the process-wide global pool.
    pub fn empty_global_cache() {
        let _ = Self::empty_global_cache_returning_bytes();
    }

    /// Allocate device memory directly via `cudaMalloc` without returning it to
    /// the global pool on `Drop`. Used by `CudaCachingAllocator`.
    pub fn alloc_bytes_uncached(byte_len: usize) -> Result<Self, String> {
        let rt = CudaRuntimeApi::load()?;
        let device_id = current_device_id(rt);
        let alloc_size = byte_len.max(1);
        let ptr = cuda_malloc_with_oom_retry(rt, device_id, alloc_size)?;
        Ok(Self {
            ptr,
            byte_len,
            owned: true,
            pool_class: 0,
            device_id,
            free_async_stream: None,
        })
    }

    pub fn alloc_bytes(byte_len: usize) -> Result<Self, String> {
        let class = crate::device::cuda::ffi::allocation_size_class(byte_len);
        if class > MAX_POOLED_ALLOC_BYTES {
            return Self::alloc_bytes_uncached(byte_len);
        }
        let rt = CudaRuntimeApi::load()?;
        let device_id = current_device_id(rt);
        if let Ok(mut pool) = global_cuda_pool().lock() {
            if let Some(dev_pool) = pool.devices.get_mut(&device_id) {
                if let Some(ptr) = dev_pool.buckets.get_mut(&class).and_then(Vec::pop) {
                    dev_pool.cached_bytes = dev_pool.cached_bytes.saturating_sub(class);
                    return Ok(Self {
                        ptr,
                        byte_len,
                        owned: true,
                        pool_class: class,
                        device_id,
                        free_async_stream: None,
                    });
                }
            }
        }
        let ptr = cuda_malloc_with_oom_retry(rt, device_id, class)?;
        Ok(Self {
            ptr,
            byte_len,
            owned: true,
            pool_class: class,
            device_id,
            free_async_stream: None,
        })
    }

    /// Allocate immediately on `stream` using the stream-ordered allocator.
    ///
    /// The allocation and all accesses must precede the returned buffer's drop
    /// in stream order. Destruction synchronizes `stream` before freeing, so
    /// general-purpose callers can release the buffer safely. Keep the stream
    /// alive at least until all uses have been enqueued. On runtimes
    /// without `cudaMallocAsync`/`cudaFreeAsync`, falls back to synchronous
    /// stream-ordered `cudaMalloc`.
    pub fn alloc_bytes_async(byte_len: usize, stream: CudaStreamT) -> Result<Self, String> {
        let rt = CudaRuntimeApi::load()?;
        let device_id = current_device_id(rt);
        let alloc_size = byte_len.max(1);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut free_async_stream = None;
        if let (Some(malloc_async), Some(_)) = (rt.cuda_malloc_async, rt.cuda_free_async) {
            let mut rc = unsafe { malloc_async(&mut ptr, alloc_size, stream) };
            if rc != CUDA_SUCCESS {
                unsafe {
                    let _ = (rt.cuda_get_last_error)();
                }
                if Self::empty_global_cache_returning_bytes() > 0 {
                    ptr = std::ptr::null_mut();
                    rc = unsafe { malloc_async(&mut ptr, alloc_size, stream) };
                }
            }
            rt.check(rc, "cudaMallocAsync")?;
            free_async_stream = Some(stream);
        } else {
            let ptr_u64 = cuda_malloc_with_oom_retry(rt, device_id, alloc_size)?;
            ptr = ptr_u64 as *mut c_void;
        }
        if ptr.is_null() {
            return Err("CUDA allocation returned a null pointer".to_string());
        }
        Ok(Self {
            ptr: ptr as u64,
            byte_len,
            owned: true,
            pool_class: 0,
            device_id,
            free_async_stream,
        })
    }

    pub fn alloc_f32(numel: usize) -> Result<Self, String> {
        Self::alloc_bytes(numel * std::mem::size_of::<f32>())
    }

    pub fn from_host_bytes(bytes: &[u8]) -> Result<Self, String> {
        let buf = Self::alloc_bytes(bytes.len())?;
        if !bytes.is_empty() {
            let rt = CudaRuntimeApi::load()?;
            if bytes.len() <= 65_536 {
                if let Some(cuda_memcpy) = rt.cuda_memcpy {
                    let rc = unsafe {
                        cuda_memcpy(
                            buf.ptr as *mut c_void,
                            bytes.as_ptr() as *const c_void,
                            bytes.len(),
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                        )
                    };
                    rt.check(rc, "cudaMemcpy(H2D bytes)")?;
                    return Ok(buf);
                }
            }
            let rc = unsafe {
                (rt.cuda_memcpy_async)(
                    buf.ptr as *mut c_void,
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    std::ptr::null_mut(),
                )
            };
            rt.check(rc, "cudaMemcpyAsync(H2D bytes)")?;
            let rc = unsafe { (rt.cuda_device_synchronize)() };
            rt.check(rc, "cudaDeviceSynchronize")?;
        }
        Ok(buf)
    }

    pub fn from_host_f32(data: &[f32]) -> Result<Self, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        Self::from_host_bytes(bytes)
    }

    pub fn to_host_bytes(&self) -> Result<Vec<u8>, String> {
        if self.byte_len == 0 {
            return Ok(Vec::new());
        }
        if self.ptr == 0 {
            return Err("CudaBuffer has null device pointer".to_string());
        }
        let rt = CudaRuntimeApi::load()?;
        let mut out = vec![0u8; self.byte_len];
        let rc = unsafe {
            (rt.cuda_memcpy_async)(
                out.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                self.byte_len,
                CUDA_MEMCPY_DEVICE_TO_HOST,
                std::ptr::null_mut(),
            )
        };
        rt.check(rc, "cudaMemcpyAsync(D2H bytes)")?;
        let rc = unsafe { (rt.cuda_device_synchronize)() };
        rt.check(rc, "cudaDeviceSynchronize")?;
        Ok(out)
    }

    pub fn to_host_f32(&self) -> Result<Vec<f32>, String> {
        let bytes = self.to_host_bytes()?;
        if bytes.len() % 4 != 0 {
            return Err(format!(
                "CudaBuffer byte_len {} not divisible by 4",
                bytes.len()
            ));
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

/// Owned, zero-initialized CUDA page-locked host allocation.
#[derive(Debug)]
pub struct PinnedHostBuffer {
    ptr: *mut c_void,
    byte_len: usize,
    owns_allocation: bool,
}

impl PinnedHostBuffer {
    pub fn new_zeroed(byte_len: usize) -> Result<Self, String> {
        let rt = CudaRuntimeApi::load()?;
        let malloc_host = rt
            .cuda_malloc_host
            .ok_or_else(|| "CUDA runtime does not provide cudaMallocHost".to_string())?;
        let free_host = rt
            .cuda_free_host
            .ok_or_else(|| "CUDA runtime does not provide cudaFreeHost".to_string())?;
        let alloc_len = byte_len.max(1);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { malloc_host(&mut ptr, alloc_len) };
        if rc != CUDA_SUCCESS {
            if !ptr.is_null() {
                unsafe {
                    let _ = free_host(ptr);
                }
            }
            return match rt.check(rc, "cudaMallocHost") {
                Err(error) => Err(error),
                Ok(()) => Err("cudaMallocHost unexpectedly returned an error".to_string()),
            };
        }
        if ptr.is_null() {
            return Err("cudaMallocHost returned a null pointer".to_string());
        }
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, alloc_len) };
        Ok(Self {
            ptr,
            byte_len,
            owns_allocation: true,
        })
    }

    pub fn len(&self) -> usize {
        self.byte_len
    }

    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.byte_len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<u8>(), self.byte_len) }
    }

    pub(crate) fn leak(&mut self) {
        self.owns_allocation = false;
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if self.owns_allocation && !self.ptr.is_null() {
            if let Ok(rt) = CudaRuntimeApi::load() {
                if let Some(free_host) = rt.cuda_free_host {
                    unsafe {
                        let _ = free_host(self.ptr);
                    }
                }
            }
            self.ptr = std::ptr::null_mut();
            self.owns_allocation = false;
        }
    }
}

/// Owned CUDA stream, including streams created by a [`CudaGreenContext`].
#[derive(Debug)]
pub struct CudaStream {
    raw: CudaStreamT,
}

impl CudaStream {
    pub fn new() -> Result<Self, String> {
        let rt = CudaRuntimeApi::load()?;
        let mut raw = std::ptr::null_mut();
        let rc = unsafe { (rt.cuda_stream_create)(&mut raw) };
        if rc != CUDA_SUCCESS {
            if !raw.is_null() {
                unsafe {
                    let _ = (rt.cuda_stream_destroy)(raw);
                }
            }
            return match rt.check(rc, "cudaStreamCreate(expert transport)") {
                Err(error) => Err(error),
                Ok(()) => Err("cudaStreamCreate unexpectedly returned an error".to_string()),
            };
        }
        if raw.is_null() {
            return Err("cudaStreamCreate returned a null stream".to_string());
        }
        Ok(Self { raw })
    }

    pub fn raw(&self) -> CudaStreamT {
        self.raw
    }

    pub fn synchronize(&self) -> Result<(), String> {
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe { (rt.cuda_stream_synchronize)(self.raw) };
        rt.check(rc, "cudaStreamSynchronize")
    }

    /// Pin accesses to a device-memory window in the persisting L2 set-aside.
    pub fn set_l2_persistence_window(
        &self,
        base_ptr: u64,
        num_bytes: usize,
        hit_ratio: f32,
    ) -> Result<(), String> {
        if !hit_ratio.is_finite() || !(0.0..=1.0).contains(&hit_ratio) {
            return Err(format!(
                "L2 persistence hit ratio must be finite and in [0, 1], got {hit_ratio}"
            ));
        }
        if num_bytes > 0 && base_ptr == 0 {
            return Err("L2 persistence window has a null base pointer".to_string());
        }
        let window = CudaAccessPolicyWindow {
            base_ptr: base_ptr as usize as *mut c_void,
            num_bytes,
            hit_ratio,
            hit_prop: CUDA_ACCESS_PROPERTY_PERSISTING,
            miss_prop: CUDA_ACCESS_PROPERTY_NORMAL,
        };
        self.set_access_policy_window(window, "cudaStreamSetAttribute(L2 persistence)")
    }

    /// Remove this stream's L2 access-policy window; cached lines remain until reset.
    pub fn clear_l2_persistence_window(&self) -> Result<(), String> {
        let window = CudaAccessPolicyWindow {
            base_ptr: std::ptr::null_mut(),
            num_bytes: 0,
            hit_ratio: 0.0,
            hit_prop: CUDA_ACCESS_PROPERTY_NORMAL,
            miss_prop: CUDA_ACCESS_PROPERTY_NORMAL,
        };
        self.set_access_policy_window(window, "cudaStreamSetAttribute(clear L2 persistence)")
    }

    fn set_access_policy_window(
        &self,
        window: CudaAccessPolicyWindow,
        operation: &str,
    ) -> Result<(), String> {
        let rt = CudaRuntimeApi::load()?;
        let set_attribute = rt
            .cuda_stream_set_attribute
            .ok_or_else(|| "CUDA runtime does not provide cudaStreamSetAttribute".to_string())?;
        let value = CudaStreamAttrValue::access_policy_window(window);
        let rc =
            unsafe { set_attribute(self.raw, CUDA_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &value) };
        rt.check(rc, operation)
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Ok(rt) = CudaRuntimeApi::load() {
                unsafe {
                    let _ = (rt.cuda_stream_destroy)(self.raw);
                }
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// A CUDA 13 green context owning a disjoint SM resource partition.
///
/// Drop all child streams and synchronize their work before dropping this
/// context. This type is intentionally neither `Clone` nor `Copy`.
#[derive(Debug)]
pub struct CudaGreenContext {
    raw: CUgreenCtx,
    assigned_sms: u32,
}

impl CudaGreenContext {
    /// Split off one SM partition and return it with the remaining SM count.
    pub fn split_sm_partition(
        device_id: i32,
        min_sm_count: u32,
    ) -> Result<(Self, u32, u32), String> {
        if min_sm_count == 0 {
            return Err("green-context SM partition must request at least one SM".to_string());
        }
        if !cuda_is_13_or_newer() {
            return Err("green-context partitioning requires CUDA 13+ driver and runtime".into());
        }
        let device = CudaDevice::new(device_id)?;
        let props = device.properties()?;
        if !props.supports_cuda13_green_contexts() {
            return Err(format!(
                "green contexts require compute capability 8.0+, found {}.{}",
                props.major, props.minor
            ));
        }
        if min_sm_count as usize > props.multi_processor_count.max(0) as usize {
            return Err(format!(
                "requested {min_sm_count} SMs, but device {device_id} has {}",
                props.multi_processor_count
            ));
        }
        let driver = CudaDriverApi::load()?;
        let get_dev_resource = driver
            .cu_device_get_dev_resource
            .ok_or_else(|| "CUDA driver does not provide cuDeviceGetDevResource".to_string())?;
        let split_by_count = driver.cu_dev_sm_resource_split_by_count.ok_or_else(|| {
            "CUDA driver does not provide cuDevSmResourceSplitByCount".to_string()
        })?;
        let generate_desc = driver
            .cu_dev_resource_generate_desc
            .ok_or_else(|| "CUDA driver does not provide cuDevResourceGenerateDesc".to_string())?;
        let create_ctx = driver
            .cu_green_ctx_create
            .ok_or_else(|| "CUDA driver does not provide cuGreenCtxCreate".to_string())?;

        let mut device_handle = 0;
        let rc = unsafe { (driver.cu_device_get)(&mut device_handle, device_id) };
        if rc != CUDA_SUCCESS {
            return Err(format!(
                "cuDeviceGet({device_id}) failed: {}",
                driver.error_string(rc)
            ));
        }
        let mut available = CuDevResource {
            r#type: CU_DEV_RESOURCE_TYPE_SM,
            ..CuDevResource::default()
        };
        let rc =
            unsafe { get_dev_resource(device_handle, &mut available, CU_DEV_RESOURCE_TYPE_SM) };
        if rc != CUDA_SUCCESS {
            return Err(format!(
                "cuDeviceGetDevResource failed: {}",
                driver.error_string(rc)
            ));
        }
        if available.r#type != CU_DEV_RESOURCE_TYPE_SM || available.sm.sm_count == 0 {
            return Err("CUDA driver returned no SM resources for the green context".into());
        }

        let mut partition = CuDevResource::default();
        let mut remainder = CuDevResource::default();
        let mut group_count = 1u32;
        let rc = unsafe {
            split_by_count(
                &mut partition,
                &mut group_count,
                &available,
                &mut remainder,
                0,
                min_sm_count,
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(format!(
                "cuDevSmResourceSplitByCount({min_sm_count}) failed: {}",
                driver.error_string(rc)
            ));
        }
        if group_count != 1 || partition.sm.sm_count < min_sm_count {
            return Err(format!(
                "CUDA driver could not allocate the requested {min_sm_count}-SM partition"
            ));
        }
        let assigned_sms = partition.sm.sm_count;
        let remaining_sms = remainder.sm.sm_count;
        let total = assigned_sms as u64 + remaining_sms as u64;
        if total > props.multi_processor_count.max(0) as u64 {
            return Err(format!(
                "invalid green-context SM accounting: {assigned_sms} assigned + {remaining_sms} remaining exceeds {} device SMs",
                props.multi_processor_count
            ));
        }

        let mut desc: CUdevResourceDesc = std::ptr::null_mut();
        let rc = unsafe { generate_desc(&mut desc, &mut partition, 1) };
        if rc != CUDA_SUCCESS {
            return Err(format!(
                "cuDevResourceGenerateDesc failed: {}",
                driver.error_string(rc)
            ));
        }
        if desc.is_null() {
            return Err("cuDevResourceGenerateDesc returned a null descriptor".into());
        }
        let mut raw: CUgreenCtx = std::ptr::null_mut();
        let rc = unsafe { create_ctx(&mut raw, desc, device_handle, CU_GREEN_CTX_DEFAULT_STREAM) };
        if rc != CUDA_SUCCESS {
            return Err(format!(
                "cuGreenCtxCreate failed: {}",
                driver.error_string(rc)
            ));
        }
        if raw.is_null() {
            return Err("cuGreenCtxCreate returned a null context".into());
        }
        Ok((Self { raw, assigned_sms }, assigned_sms, remaining_sms))
    }

    pub fn assigned_sms(&self) -> u32 {
        self.assigned_sms
    }

    /// Create a non-blocking child stream with the requested CUDA priority.
    pub fn create_stream(&self, priority: i32) -> Result<CudaStream, String> {
        if self.raw.is_null() {
            return Err("cannot create a stream from a destroyed green context".into());
        }
        let driver = CudaDriverApi::load()?;
        let create_stream = driver
            .cu_green_ctx_stream_create
            .ok_or_else(|| "CUDA driver does not provide cuGreenCtxStreamCreate".to_string())?;
        let mut raw = std::ptr::null_mut();
        let rc = unsafe { create_stream(&mut raw, self.raw, 1, priority) };
        if rc != CUDA_SUCCESS {
            return Err(format!(
                "cuGreenCtxStreamCreate failed: {}",
                driver.error_string(rc)
            ));
        }
        if raw.is_null() {
            return Err("cuGreenCtxStreamCreate returned a null stream".into());
        }
        Ok(CudaStream { raw })
    }
}

impl Drop for CudaGreenContext {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Ok(driver) = CudaDriverApi::load() {
                if let Some(destroy) = driver.cu_green_ctx_destroy {
                    unsafe {
                        let _ = destroy(self.raw);
                    }
                }
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

#[derive(Debug)]
pub(crate) struct CudaEvent {
    raw: CudaEventT,
}

impl CudaEvent {
    pub(crate) fn raw(&self) -> CudaEventT {
        self.raw
    }

    pub(crate) fn new() -> Result<Self, String> {
        let rt = CudaRuntimeApi::load()?;
        let mut raw = std::ptr::null_mut();
        let rc = if let Some(create) = rt.cuda_event_create_with_flags {
            unsafe { create(&mut raw, CUDA_EVENT_DISABLE_TIMING) }
        } else {
            unsafe { (rt.cuda_event_create)(&mut raw) }
        };
        rt.check(rc, "cudaEventCreate(expert transport)")?;
        if raw.is_null() {
            return Err("cudaEventCreate returned a null event".to_string());
        }
        Ok(Self { raw })
    }

    pub(crate) fn new_timing() -> Result<Self, String> {
        let rt = CudaRuntimeApi::load()?;
        let mut raw = std::ptr::null_mut();
        let rc = unsafe { (rt.cuda_event_create)(&mut raw) };
        rt.check(rc, "cudaEventCreate(timing)")?;
        if raw.is_null() {
            return Err("cudaEventCreate(timing) returned a null event".to_string());
        }
        Ok(Self { raw })
    }

    pub(crate) fn record(&self, stream: CudaStreamT) -> Result<(), String> {
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe {
            (rt.cuda_event_record_with_flags)(self.raw, stream, CUDA_EVENT_RECORD_DEFAULT)
        };
        rt.check(rc, "cudaEventRecord(expert transport)")
    }

    pub(crate) fn synchronize(&self) -> Result<(), String> {
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe { (rt.cuda_event_synchronize)(self.raw) };
        rt.check(rc, "cudaEventSynchronize(expert transport)")
    }

    pub(crate) fn query(&self) -> Result<bool, String> {
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe { (rt.cuda_event_query)(self.raw) };
        if rc == CUDA_ERROR_NOT_READY {
            unsafe {
                let _ = (rt.cuda_get_last_error)();
            }
            return Ok(false);
        }
        rt.check(rc, "cudaEventQuery(expert transport)")?;
        Ok(true)
    }

    pub(crate) fn enqueue_wait(&self, stream: CudaStreamT) -> Result<bool, String> {
        let rt = CudaRuntimeApi::load()?;
        let Some(wait_event) = rt.cuda_stream_wait_event else {
            return Ok(false);
        };
        let rc = unsafe { wait_event(stream, self.raw, 0) };
        rt.check(rc, "cudaStreamWaitEvent(expert transport)")?;
        Ok(true)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Ok(rt) = CudaRuntimeApi::load() {
                unsafe {
                    let _ = (rt.cuda_event_destroy)(self.raw);
                }
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// Dtype conversion helpers (BF16 / F16 / FP8 E4M3 / UE8M0 / F32)
// ---------------------------------------------------------------------------

#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    if val.is_nan() {
        return 0x7FC0;
    }
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant as u32;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 0x1F {
        let f_mant = if mant != 0 {
            (mant as u32) << 13 | 0x0040_0000
        } else {
            0
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    let f_exp = ((exp as i32 - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | ((mant as u32) << 13))
}

/// Decode IEEE-ish NVIDIA `float8_e4m3fn` (1 sign, 4 exp bias 7, 3 mant, no Inf, NaN = x1111111).
#[inline]
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (byte >> 3) & 0x0F;
    let mant = byte & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        return sign * (mant as f32 / 8.0) * 2.0f32.powi(-6);
    }
    sign * (1.0 + mant as f32 / 8.0) * 2.0f32.powi(exp as i32 - 7)
}

/// Encode `f32` to `float8_e4m3fn` (saturates to +-448.0).
#[inline]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let abs = val.abs().min(448.0);
    if abs == 0.0 {
        return sign;
    }
    if abs < 2.0f32.powi(-6) {
        let m = (abs / 2.0f32.powi(-9)).round().clamp(0.0, 7.0) as u8;
        return sign | m;
    }
    let exp_unbiased = abs.log2().floor() as i32;
    let exp_biased = (exp_unbiased + 7).clamp(1, 15);
    let step = 2.0f32.powi(exp_biased - 7);
    let mant = ((abs / step - 1.0) * 8.0).round();
    let (final_exp, final_mant) = if mant >= 8.0 {
        if exp_biased == 15 {
            (15, 6)
        } else {
            (exp_biased + 1, 0)
        }
    } else {
        (exp_biased, mant.clamp(0.0, 7.0) as u8)
    };
    if final_exp == 15 && final_mant == 7 {
        return sign | (15 << 3) | 6;
    }
    sign | ((final_exp as u8) << 3) | final_mant
}

/// Convert raw safetensors bytes of `dtype` into `f32` values.
pub fn decode_raw_to_f32(dtype: &str, bytes: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" => {
            if bytes.len() % 4 != 0 {
                return Err("F32 byte length not divisible by 4".to_string());
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "BF16" => {
            if bytes.len() % 2 != 0 {
                return Err("BF16 byte length not divisible by 2".to_string());
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        "F16" => {
            if bytes.len() % 2 != 0 {
                return Err("F16 byte length not divisible by 2".to_string());
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        "F8_E4M3" => Ok(bytes.iter().copied().map(fp8_e4m3_to_f32).collect()),
        "F8_E8M0" => Ok(bytes.iter().copied().map(ue8m0_to_fp32).collect()),
        other => Err(format!(
            "unsupported safetensors dtype for f32 conversion: {other}"
        )),
    }
}

/// Real safetensors checkpoint backend supporting single-file (`model.safetensors`)
/// or sharded (`model.safetensors.index.json`) HuggingFace checkpoints with
/// BF16 / F16 / F8_E4M3 / F8_E8M0 / F32 decoding and optional device staging.
pub struct SafetensorsCheckpoint {
    root_dir: PathBuf,
    weight_map: HashMap<String, String>,
    headers: Mutex<HashMap<String, ShardHeader>>,
    apply_fp8_scales: bool,
}

impl SafetensorsCheckpoint {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let index_path = dir.join(INDEX_FILE);
        let weight_map = if index_path.exists() {
            let text = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
            let json: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| format!("invalid {}: {e}", index_path.display()))?;
            let wm = json
                .get("weight_map")
                .and_then(serde_json::Value::as_object)
                .ok_or_else(|| format!("missing weight_map in {}", index_path.display()))?;
            wm.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        } else {
            let single = dir.join("model.safetensors");
            if !single.exists() {
                return Err(format!(
                    "neither {INDEX_FILE} nor model.safetensors found in {}",
                    dir.display()
                ));
            }
            let header = ShardHeader::read(&single)?;
            let mut map = HashMap::new();
            for k in header.entries.keys() {
                if k != "__metadata__" {
                    map.insert(k.clone(), "model.safetensors".to_string());
                }
            }
            let mut headers = HashMap::new();
            headers.insert("model.safetensors".to_string(), header);
            return Ok(Self {
                root_dir: dir.to_path_buf(),
                weight_map: map,
                headers: Mutex::new(headers),
                apply_fp8_scales: true,
            });
        };
        Ok(Self {
            root_dir: dir.to_path_buf(),
            weight_map,
            headers: Mutex::new(HashMap::new()),
            apply_fp8_scales: true,
        })
    }

    pub fn from_single_file(path: &Path) -> Result<Self, String> {
        let header = ShardHeader::read(path)?;
        let shard_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid safetensors path")?
            .to_string();
        let parent = path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let mut weight_map = HashMap::new();
        for k in header.entries.keys() {
            if k != "__metadata__" {
                weight_map.insert(k.clone(), shard_name.clone());
            }
        }
        let mut headers = HashMap::new();
        headers.insert(shard_name, header);
        Ok(Self {
            root_dir: parent,
            weight_map,
            headers: Mutex::new(headers),
            apply_fp8_scales: true,
        })
    }

    pub fn with_apply_fp8_scales(mut self, apply: bool) -> Self {
        self.apply_fp8_scales = apply;
        self
    }

    pub fn tensor_names(&self) -> HashSet<String> {
        self.weight_map.keys().cloned().collect()
    }

    pub fn read_raw(&self, name: &str) -> Result<(String, Vec<usize>, Vec<u8>), String> {
        let shard = self
            .weight_map
            .get(name)
            .ok_or_else(|| format!("tensor {name} not in safetensors index"))?;
        let mut guard = self
            .headers
            .lock()
            .map_err(|e| format!("header cache lock poisoned: {e}"))?;
        if !guard.contains_key(shard) {
            let hdr = ShardHeader::read(&self.root_dir.join(shard))?;
            guard.insert(shard.clone(), hdr);
        }
        let hdr = guard.get(shard).unwrap();
        let entry = hdr.entry(name)?;
        let mut bytes = vec![0u8; entry.end - entry.start];
        if !bytes.is_empty() {
            let mut file = File::open(self.root_dir.join(shard))
                .map_err(|e| format!("failed to open shard {shard}: {e}"))?;
            file.seek(SeekFrom::Start((hdr.data_start + entry.start) as u64))
                .map_err(|e| e.to_string())?;
            file.read_exact(&mut bytes)
                .map_err(|e| format!("failed to read {shard}:{name}: {e}"))?;
        }
        Ok((entry.dtype, entry.shape, bytes))
    }

    /// Stage a tensor onto CUDA device memory as raw bytes or converted BF16/FP32.
    pub fn load_to_device(&self, name: &str) -> Result<(String, Vec<usize>, CudaBuffer), String> {
        let (dtype, shape, bytes) = self.read_raw(name)?;
        let buf = CudaBuffer::from_host_bytes(&bytes)?;
        Ok((dtype, shape, buf))
    }

    /// Convert raw tensor to `f32` and optionally apply companion `.scale` / `.weight_scale_inv`.
    pub fn load_decoded(&self, name: &str) -> Result<DeviceTensor, String> {
        let (dtype, shape, bytes) = self.read_raw(name)?;
        let mut data = decode_raw_to_f32(&dtype, &bytes)?;
        if self.apply_fp8_scales && dtype == "F8_E4M3" {
            let base = name.strip_suffix(".weight").unwrap_or(name);
            let candidates = [
                scale_name(name),
                crate::hugging_face::names::ple_scale_name(name),
                format!("{base}.scale"),
            ];
            if let Some(sname) = candidates
                .into_iter()
                .find(|cand| self.weight_map.contains_key(cand))
            {
                let (sdtype, sshape, sbytes) = self.read_raw(&sname)?;
                let scales = decode_raw_to_f32(&sdtype, &sbytes)?;
                apply_block_or_row_scales(&mut data, &shape, &scales, &sshape);
            }
        }
        DeviceTensor::new(shape, data)
    }
}

fn apply_block_or_row_scales(
    data: &mut [f32],
    shape: &[usize],
    scales: &[f32],
    scale_shape: &[usize],
) {
    if scales.is_empty() || data.is_empty() {
        return;
    }
    if scales.len() == 1 {
        let s = scales[0];
        for v in data.iter_mut() {
            *v *= s;
        }
        return;
    }
    if shape.len() == 2 && scale_shape.len() == 2 && scale_shape[0] > 0 && scale_shape[1] > 0 {
        let (rows, cols) = (shape[0], shape[1]);
        let (sr, sc) = (scale_shape[0], scale_shape[1]);
        let block_r = rows.div_ceil(sr).max(1);
        let block_c = cols.div_ceil(sc).max(1);
        for r in 0..rows {
            let s_row = (r / block_r).min(sr - 1);
            for c in 0..cols {
                let s_col = (c / block_c).min(sc - 1);
                data[r * cols + c] *= scales[s_row * sc + s_col];
            }
        }
        return;
    }
    let chunk = data.len().div_ceil(scales.len()).max(1);
    for (idx, v) in data.iter_mut().enumerate() {
        *v *= scales[(idx / chunk).min(scales.len() - 1)];
    }
}

impl CheckpointBackend for SafetensorsCheckpoint {
    fn load(&self, name: &str) -> Option<DeviceTensor> {
        self.load_decoded(name).ok()
    }

    fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave5_pool_ceilings_match_gb_targets() {
        assert_eq!(MAX_POOLED_ALLOC_BYTES, 2 * 1024 * 1024 * 1024);
        assert_eq!(MAX_GLOBAL_POOL_BYTES_PER_DEVICE, 3 * 1024 * 1024 * 1024);
    }

    #[test]
    fn dtype_conversions_bf16_f16_fp8_roundtrip() {
        let bf_bits = f32_to_bf16_bits(1.5);
        assert!((bf16_bits_to_f32(bf_bits) - 1.5).abs() < 1e-3);
        assert!((f16_bits_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((f16_bits_to_f32(0xC000) - (-2.0)).abs() < 1e-6);
        let e4m3 = f32_to_fp8_e4m3(3.5);
        assert!((fp8_e4m3_to_f32(e4m3) - 3.5).abs() < 1e-2);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
    }

    #[test]
    fn safetensors_checkpoint_reads_bf16_and_scaled_fp8() {
        let dir =
            std::env::temp_dir().join(format!("dragha_engine-cuda-safetensors-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut payload = Vec::new();
        // Tensor 1: "w_bf16" [2] BF16 -> [1.0, -2.0]
        let bf0 = f32_to_bf16_bits(1.0).to_le_bytes();
        let bf1 = f32_to_bf16_bits(-2.0).to_le_bytes();
        let t1_start = payload.len();
        payload.extend_from_slice(&bf0);
        payload.extend_from_slice(&bf1);
        let t1_end = payload.len();

        // Tensor 2: "layer.weight" [2, 2] F8_E4M3 -> [1.0, 2.0, 3.0, 4.0]
        let t2_start = payload.len();
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            payload.push(f32_to_fp8_e4m3(v));
        }
        let t2_end = payload.len();

        // Tensor 3: "layer.scale" [1, 1] F8_E8M0 -> 2^(128 - 127) = 2.0
        let t3_start = payload.len();
        payload.push(128u8);
        let t3_end = payload.len();

        let header = serde_json::json!({
            "w_bf16": { "dtype": "BF16", "shape": [2], "data_offsets": [t1_start, t1_end] },
            "layer.weight": { "dtype": "F8_E4M3", "shape": [2, 2], "data_offsets": [t2_start, t2_end] },
            "layer.scale": { "dtype": "F8_E8M0", "shape": [1, 1], "data_offsets": [t3_start, t3_end] },
        });
        let hdr_bytes = serde_json::to_vec(&header).unwrap();
        let mut st_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        st_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&hdr_bytes);
        st_bytes.extend_from_slice(&payload);
        let shard_path = dir.join("model.safetensors");
        std::fs::write(&shard_path, &st_bytes).unwrap();

        let ckpt = SafetensorsCheckpoint::from_dir(&dir).unwrap();
        assert!(ckpt.contains("w_bf16"));
        assert!(!ckpt.contains("missing"));
        let t1 = ckpt.load("w_bf16").unwrap();
        assert_eq!(t1.shape, vec![2]);
        assert_eq!(t1.data, vec![1.0, -2.0]);

        let t2 = ckpt.load("layer.weight").unwrap();
        assert_eq!(t2.shape, vec![2, 2]);
        assert_eq!(t2.data, vec![2.0, 4.0, 6.0, 8.0]);

        std::fs::remove_dir_all(&dir).ok();
    }
}
