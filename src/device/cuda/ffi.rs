//! Ported from C++: `csrc/cuda_utils.hpp`, `csrc/cuda_utils.cpp`.
//!
//! Cross-platform dynamic library loader and raw `#[repr(C)]` FFI bindings
//! for CUDA 13 Driver (`libcuda`), CUDA Runtime (`libcudart`), NCCL 2.32.3
//! (`libnccl`), and the workspace C-ABI vendor shims under `csrc/cuda_shims/`.
//!
//! Compiles with `--features cuda` on CPU-only build hosts (no compile-time
//! `libcuda`/`libnccl` link requirement); missing runtime libraries return a
//! structured error mentioning [`DeviceBackendError`](crate::device::DeviceBackendError).

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use crate::device::{DeviceBackendError, DeviceKind};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUgreenCtx = *mut c_void;
pub type CUdevResourceDesc = *mut c_void;

/// CUDA 13.0 `CUdevSmResource`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CuDevSmResource {
    pub sm_count: c_uint,
    pub min_sm_partition_size: c_uint,
    pub sm_coscheduled_alignment: c_uint,
}

/// CUDA 13.0 `CUdevResource_v1` (144 bytes, including reserved ABI space).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuDevResource {
    pub r#type: c_int,
    pub _internal_padding: [u8; 92],
    pub sm: CuDevSmResource,
    pub _tail: [u8; 36],
}

impl Default for CuDevResource {
    fn default() -> Self {
        Self {
            r#type: 0,
            _internal_padding: [0; 92],
            sm: CuDevSmResource::default(),
            _tail: [0; 36],
        }
    }
}

pub const CU_DEV_RESOURCE_TYPE_SM: c_int = 1;
pub const CU_GREEN_CTX_DEFAULT_STREAM: c_uint = 1;

pub type CudaErrorT = c_int;
pub type CudaStreamT = *mut c_void;
pub type CudaEventT = *mut c_void;
pub type CudaGraphT = *mut c_void;
pub type CudaGraphExecT = *mut c_void;
pub type CudaGraphNodeT = *mut c_void;
pub type CudaMemPoolT = *mut c_void;

/// CUDA 13.0 `cudaAccessPolicyWindow`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaAccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: c_int,
    pub miss_prop: c_int,
}

/// Storage for the CUDA 13.0 `cudaLaunchAttributeValue` union.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct CudaStreamAttrValue {
    pub raw: [u8; 64],
}

impl CudaStreamAttrValue {
    pub fn access_policy_window(window: CudaAccessPolicyWindow) -> Self {
        let mut value = Self { raw: [0; 64] };
        unsafe {
            std::ptr::write(
                value.raw.as_mut_ptr().cast::<CudaAccessPolicyWindow>(),
                window,
            );
        }
        value
    }
}

pub const CUDA_MEM_POOL_ATTR_RELEASE_THRESHOLD: c_int = 4;
pub const CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 6;
pub const CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
pub const CUDA_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub const CUDA_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub const CUDA_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub const CUDA_ACCESS_PROPERTY_PERSISTING: c_int = 2;

pub const CUDA_SUCCESS: c_int = 0;
pub const CUDA_ERROR_NOT_READY: c_int = 600;

// --- CUDA VMM (driver API, CUDA 11.2+) -----------------------------------
// Optional symbols: elastic KV (`DRAGHAENGINE_KV_ELASTIC_GROWTH`) fails loudly
// if the driver lacks them instead of failing this module at load time.
pub type CuMemGenericAllocationHandle = u64;
pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_int = 1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_uint = 0x3;

/// `CUmemAllocationProp` (32 B matching CUDA driver ABI).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CuMemAllocationProp {
    pub alloc_type: c_int,
    pub requested_handle_types: c_int,
    pub location_type: c_int,
    pub location_id: c_int,
    pub win32_handle_meta: u64,
    pub flags: u64,
}

/// `CUmemAccessDesc` (12 B matching CUDA driver ABI).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CuMemAccessDesc {
    pub location_type: c_int,
    pub location_id: c_int,
    pub flags: c_uint,
}

fn vmm_check(driver: &CudaDriverApi, rc: CUresult, op: &str) -> Result<(), String> {
    if rc == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!(
            "{op} failed: {} (code {rc})",
            driver.error_string(rc)
        ))
    }
}

pub const CUDA_EVENT_RECORD_DEFAULT: c_uint = 0x0;
pub const CUDA_EVENT_RECORD_EXTERNAL: c_uint = 0x1;
pub const CUDA_EVENT_DEFAULT: c_uint = 0x0;
pub const CUDA_EVENT_DISABLE_TIMING: c_uint = 0x2;

pub const CUDA_MEMCPY_HOST_TO_HOST: c_int = 0;
pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const CUDA_MEMCPY_DEFAULT: c_int = 4;

pub const CUDA_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CUDA_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

pub const CUDA_GRAPH_NODE_TYPE_KERNEL: c_int = 0;
pub const CUDA_GRAPH_NODE_TYPE_MEMCPY: c_int = 1;
pub const CUDA_GRAPH_NODE_TYPE_MEMSET: c_int = 2;
pub const CUDA_GRAPH_NODE_TYPE_HOST: c_int = 3;
pub const CUDA_GRAPH_NODE_TYPE_GRAPH: c_int = 4;
pub const CUDA_GRAPH_NODE_TYPE_EMPTY: c_int = 5;
pub const CUDA_GRAPH_NODE_TYPE_WAIT_EVENT: c_int = 6;
pub const CUDA_GRAPH_NODE_TYPE_EVENT_RECORD: c_int = 7;

pub const CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 0x1;

pub const CUDA_HOST_ALLOC_DEFAULT: c_uint = 0x0;
pub const CUDA_HOST_ALLOC_PORTABLE: c_uint = 0x1;
pub const CUDA_HOST_ALLOC_MAPPED: c_uint = 0x2;
pub const CUDA_HOST_ALLOC_WRITE_COMBINED: c_uint = 0x4;

/// `cudaIpcMemHandle_t` (64 opaque bytes per CUDA Runtime API).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaIpcMemHandle {
    pub reserved: [u8; 64],
}

impl Default for CudaIpcMemHandle {
    fn default() -> Self {
        Self {
            reserved: [0u8; 64],
        }
    }
}

/// Ported `ipc_mem_handle_info` from `csrc/cuda_utils.cpp`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaIpcHandleInfo {
    pub handle: CudaIpcMemHandle,
    pub nbytes: isize,
}

/// Minimal prefix/subset of `cudaDeviceProp` queried through `dragha_engine_cuda_shim`
/// or `cuDeviceGetAttribute` / `cuDeviceComputeCapability`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceProperties {
    pub device_id: i32,
    pub name: String,
    pub major: i32,
    pub minor: i32,
    pub multi_processor_count: i32,
    pub total_global_mem: usize,
    pub shared_mem_per_block_optin: usize,
}

impl CudaDeviceProperties {
    /// NVIDIA Hopper architecture (H100 / H200, SM 9.0 / `sm_90a`).
    pub fn is_sm90(&self) -> bool {
        self.major == 9
    }

    /// Alias for [`Self::is_sm90`] (NVIDIA Hopper H100 / H200).
    pub fn is_hopper(&self) -> bool {
        self.is_sm90()
    }

    pub fn is_sm100_family(&self) -> bool {
        self.major == 10
    }

    /// Blackwell Ultra (B300 / GB300, SM 10.3+).
    pub fn is_sm103(&self) -> bool {
        self.major == 10 && self.minor >= 3
    }

    pub fn is_sm120(&self) -> bool {
        self.major == 12
    }

    pub fn is_blackwell(&self) -> bool {
        self.major == 10 || self.major == 12
    }

    /// Hopper Warpgroup Matrix-Multiply-Accumulate (`wgmma.mma_async`, SM 9.0a).
    pub fn supports_wgmma(&self) -> bool {
        self.is_sm90()
    }

    /// Tensor Memory Accelerator (`cp.async.bulk.tensor`, SM 9.0+).
    pub fn supports_tma(&self) -> bool {
        self.major >= 9
    }

    /// Thread Block Clusters & Distributed Shared Memory (DSMEM, SM 9.0 & SM 10.x datacenter).
    /// SM 12.0 (GeForce/workstation Blackwell) lacks CTA cluster launch.
    pub fn supports_cta_cluster(&self) -> bool {
        self.major == 9 || self.major == 10
    }

    /// Programmatic Dependent Launch (`cudaGridDependencySynchronize`, SM 9.0+).
    pub fn supports_pdl(&self) -> bool {
        self.major >= 9
    }

    /// CUDA access-policy windows and persisting L2 cache limits (SM 8.0+).
    pub fn supports_l2_persistence(&self) -> bool {
        self.major >= 8
    }

    /// Green-context SM partitioning (SM 8.0+, with a CUDA 13+ driver).
    pub fn supports_cuda13_green_contexts(&self) -> bool {
        self.major >= 8
    }

    /// Native FP8 E4M3 / E5M2 Tensor Cores (Hopper SM 9.0+ and Blackwell SM 10.x/12.x).
    pub fn supports_native_fp8(&self) -> bool {
        self.major >= 9
    }

    /// Native hardware FP4 E2M1 Tensor Cores (`tcgen05` / Blackwell SM 10.x/12.x).
    /// On Hopper SM 9.0, FP4 weights are losslessly decoded to FP8 E4M3 via LUT on FP8 Tensor Cores.
    pub fn supports_native_fp4(&self) -> bool {
        self.major >= 10
    }

    /// Whether the SM provides >= 128 KB opt-in shared memory per block required by
    /// high-occupancy / cluster kernels (228 KB on H100/H200 & B200/B300).
    pub fn supports_deep_select_full_smem(&self) -> bool {
        if self.shared_mem_per_block_optin > 0 {
            self.shared_mem_per_block_optin >= 128 * 1024
        } else {
            self.major == 9 || self.major == 10
        }
    }

    /// SM 10.3 introduces deep-K (`K=96`) block-scaled `tcgen05.mma.kind::mxf4nvf4`.
    pub fn supports_tcgen05_mxf4_k96(&self) -> bool {
        self.is_sm103()
    }

    /// SM 10.3 removed `.kind::i8` from `tcgen05.mma`; INT8 UMMA is SM 10.0 only.
    pub fn supports_tcgen05_int8(&self) -> bool {
        self.major == 10 && self.minor < 3
    }

    /// PTX 8.8+ 256-bit global loads/stores (`ld.global.v8.f32` / `v4.u64`).
    pub fn supports_256bit_ldg(&self) -> bool {
        self.major >= 10
    }

    /// Relative MUFU SFU (`ex2`/`rcp`/`rsqrt`) throughput multiplier (2x on SM 10.3).
    pub fn sfu_throughput_multiplier(&self) -> u32 {
        if self.is_sm103() {
            2
        } else {
            1
        }
    }

    /// Recommended per-stream cuBLASLt workspace in MiB (128 MiB on SM 10.3, 64 MiB on Hopper SM 9.0 & Blackwell).
    pub fn recommended_cublaslt_workspace_mb(&self) -> usize {
        if self.is_sm103() {
            128
        } else if self.is_hopper() || self.is_blackwell() {
            64
        } else {
            32
        }
    }
}

/// Ported `round_up_page_size(sz)` from `csrc/cuda_utils.cpp` (4096-byte page size).
#[inline]
pub const fn round_up_page_size(sz: usize) -> usize {
    const PAGE_SIZE: usize = 4096;
    (sz + PAGE_SIZE - 1) / PAGE_SIZE * PAGE_SIZE
}

// ---------------------------------------------------------------------------
// Cross-platform dynamic library loader
// ---------------------------------------------------------------------------

#[cfg(unix)]
mod sys {
    use super::*;
    pub const RTLD_LAZY: c_int = 1;
    pub const RTLD_GLOBAL: c_int = 0x100;

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dlerror() -> *const c_char;
    }
}

#[cfg(windows)]
mod sys {
    use super::*;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        pub fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
        pub fn FreeLibrary(h_module: *mut c_void) -> c_int;
    }
}

#[derive(Debug)]
pub struct DynLib {
    handle: *mut c_void,
    name: String,
}

unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            #[cfg(unix)]
            unsafe {
                let _ = sys::dlclose(self.handle);
            }
            #[cfg(windows)]
            unsafe {
                let _ = sys::FreeLibrary(self.handle);
            }
        }
    }
}

impl DynLib {
    pub fn open_any(candidates: &[&str]) -> Result<Self, String> {
        let mut search_dirs: Vec<PathBuf> = Vec::new();
        for env_var in [
            "DRAGHAENGINE_CUDA_SHIM_DIR",
            "CUDA_HOME",
            "CUDA_PATH",
            "NCCL_ROOT",
            "NCCL_ROOT_DIR",
        ] {
            if let Ok(val) = std::env::var(env_var) {
                let p = PathBuf::from(&val);
                search_dirs.push(p.clone());
                search_dirs.push(p.join("lib64"));
                search_dirs.push(p.join("lib"));
                search_dirs.push(p.join("bin"));
                search_dirs.push(p.join("targets").join("x86_64-linux").join("lib"));
            }
        }
        search_dirs.push(PathBuf::from("csrc").join("cuda_shims").join("build"));
        search_dirs.push(PathBuf::from("build").join("cuda_shims"));

        let mut last_err = String::new();
        for &candidate in candidates {
            match Self::open_single(candidate) {
                Ok(lib) => return Ok(lib),
                Err(e) => last_err = e,
            }
            for dir in &search_dirs {
                let joined = dir.join(candidate);
                if joined.exists() {
                    if let Some(s) = joined.to_str() {
                        match Self::open_single(s) {
                            Ok(lib) => return Ok(lib),
                            Err(e) => last_err = e,
                        }
                    }
                }
            }
        }

        Err(format!(
            "{}: could not load any of {:?} ({last_err})",
            DeviceBackendError(DeviceKind::Cuda),
            candidates
        ))
    }

    fn open_single(path: &str) -> Result<Self, String> {
        let cstr = CString::new(path).map_err(|e| format!("invalid library name {path}: {e}"))?;
        #[cfg(unix)]
        let handle = unsafe { sys::dlopen(cstr.as_ptr(), sys::RTLD_LAZY | sys::RTLD_GLOBAL) };
        #[cfg(windows)]
        let handle = unsafe { sys::LoadLibraryA(cstr.as_ptr() as *const u8) };
        if handle.is_null() {
            #[cfg(unix)]
            let detail = unsafe {
                let err = sys::dlerror();
                if err.is_null() {
                    "dlopen returned null".to_string()
                } else {
                    CStr::from_ptr(err).to_string_lossy().into_owned()
                }
            };
            #[cfg(windows)]
            let detail = format!("LoadLibraryA failed for {path}");
            return Err(detail);
        }
        Ok(Self {
            handle,
            name: path.to_string(),
        })
    }

    pub unsafe fn symbol<T: Copy>(&self, name: &str) -> Result<T, String> {
        assert_eq!(
            std::mem::size_of::<T>(),
            std::mem::size_of::<*mut c_void>(),
            "FFI symbol type must be pointer-sized"
        );
        let cstr = CString::new(name).map_err(|e| format!("invalid symbol {name}: {e}"))?;
        #[cfg(unix)]
        let ptr = unsafe { sys::dlsym(self.handle, cstr.as_ptr()) };
        #[cfg(windows)]
        let ptr = unsafe { sys::GetProcAddress(self.handle, cstr.as_ptr() as *const u8) };
        if ptr.is_null() {
            return Err(format!(
                "{}: missing symbol '{name}' in '{}'",
                DeviceBackendError(DeviceKind::Cuda),
                self.name
            ));
        }
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }
}

/// Process-wide cache of loaded dynamic libraries keyed by canonical group name.
pub fn cached_library(key: &str, candidates: &[&str]) -> Result<&'static DynLib, String> {
    if !matches!(key, "libcuda" | "libcudart" | "libnccl") && !cuda_available() {
        return Err(format!(
            "{}: CUDA device unavailable for shim '{key}'",
            DeviceBackendError(DeviceKind::Cuda)
        ));
    }
    static REGISTRY: OnceLock<Mutex<HashMap<String, &'static DynLib>>> = OnceLock::new();
    let mutex = REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = mutex
        .lock()
        .map_err(|e| format!("dynlib lock poisoned: {e}"))?;
    if let Some(&lib) = guard.get(key) {
        return Ok(lib);
    }
    let loaded = Box::leak(Box::new(DynLib::open_any(candidates)?));
    guard.insert(key.to_string(), loaded);
    Ok(loaded)
}

// ---------------------------------------------------------------------------
// CUDA Driver API (`libcuda`)
// ---------------------------------------------------------------------------

pub struct CudaDriverApi {
    pub cu_init: unsafe extern "C" fn(flags: c_uint) -> CUresult,
    pub cu_device_get_count: unsafe extern "C" fn(count: *mut c_int) -> CUresult,
    pub cu_device_get: unsafe extern "C" fn(device: *mut CUdevice, ordinal: c_int) -> CUresult,
    pub cu_device_get_name:
        unsafe extern "C" fn(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult,
    pub cu_device_get_attribute:
        unsafe extern "C" fn(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult,
    pub cu_device_total_mem: unsafe extern "C" fn(bytes: *mut usize, dev: CUdevice) -> CUresult,
    pub cu_mem_get_info: unsafe extern "C" fn(free: *mut usize, total: *mut usize) -> CUresult,
    pub cu_mem_alloc: unsafe extern "C" fn(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult,
    pub cu_mem_free: unsafe extern "C" fn(dptr: CUdeviceptr) -> CUresult,
    pub cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult,
    pub cu_get_error_string:
        unsafe extern "C" fn(error: CUresult, p_str: *mut *const c_char) -> CUresult,
    pub cu_device_get_dev_resource: Option<
        unsafe extern "C" fn(
            device: CUdevice,
            resource: *mut CuDevResource,
            resource_type: c_int,
        ) -> CUresult,
    >,
    pub cu_dev_sm_resource_split_by_count: Option<
        unsafe extern "C" fn(
            result: *mut CuDevResource,
            nb_groups: *mut c_uint,
            input: *const CuDevResource,
            remainder: *mut CuDevResource,
            flags: c_uint,
            min_count: c_uint,
        ) -> CUresult,
    >,
    pub cu_dev_resource_generate_desc: Option<
        unsafe extern "C" fn(
            desc: *mut CUdevResourceDesc,
            resources: *mut CuDevResource,
            nb_resources: c_uint,
        ) -> CUresult,
    >,
    pub cu_green_ctx_create: Option<
        unsafe extern "C" fn(
            ctx: *mut CUgreenCtx,
            desc: CUdevResourceDesc,
            device: CUdevice,
            flags: c_uint,
        ) -> CUresult,
    >,
    pub cu_green_ctx_stream_create: Option<
        unsafe extern "C" fn(
            stream: *mut CudaStreamT,
            ctx: CUgreenCtx,
            flags: c_uint,
            priority: c_int,
        ) -> CUresult,
    >,
    pub cu_green_ctx_destroy: Option<unsafe extern "C" fn(ctx: CUgreenCtx) -> CUresult>,
    // Optional VMM symbols (CUDA 11.2+); elastic KV fails loudly if absent.
    pub cu_mem_get_allocation_granularity: Option<
        unsafe extern "C" fn(
            granularity: *mut usize,
            prop: *const CuMemAllocationProp,
            flags: c_int,
        ) -> CUresult,
    >,
    pub cu_mem_create: Option<
        unsafe extern "C" fn(
            handle: *mut CuMemGenericAllocationHandle,
            size: usize,
            prop: *const CuMemAllocationProp,
            flags: u64,
        ) -> CUresult,
    >,
    pub cu_mem_map: Option<
        unsafe extern "C" fn(
            ptr: CUdeviceptr,
            size: usize,
            offset: usize,
            handle: CuMemGenericAllocationHandle,
            flags: u64,
        ) -> CUresult,
    >,
    pub cu_mem_set_access: Option<
        unsafe extern "C" fn(
            ptr: CUdeviceptr,
            size: usize,
            desc: *const CuMemAccessDesc,
            count: usize,
        ) -> CUresult,
    >,
    pub cu_mem_unmap: Option<
        unsafe extern "C" fn(ptr: CUdeviceptr, size: usize) -> CUresult,
    >,
    pub cu_mem_release: Option<
        unsafe extern "C" fn(handle: CuMemGenericAllocationHandle) -> CUresult,
    >,
    pub cu_mem_address_reserve: Option<
        unsafe extern "C" fn(
            ptr: *mut CUdeviceptr,
            size: usize,
            alignment: usize,
            addr: CUdeviceptr,
            flags: u64,
        ) -> CUresult,
    >,
    pub cu_mem_address_free: Option<
        unsafe extern "C" fn(ptr: CUdeviceptr, size: usize) -> CUresult,
    >,
}

impl CudaDriverApi {
    pub fn load() -> Result<&'static Self, String> {
        static API: OnceLock<Result<CudaDriverApi, String>> = OnceLock::new();
        let res = API.get_or_init(|| {
            let lib = cached_library("libcuda", &["libcuda.so.1", "libcuda.so", "nvcuda.dll"])?;
            unsafe {
                let api = Self {
                    cu_init: lib.symbol("cuInit")?,
                    cu_device_get_count: lib.symbol("cuDeviceGetCount")?,
                    cu_device_get: lib.symbol("cuDeviceGet")?,
                    cu_device_get_name: lib.symbol("cuDeviceGetName")?,
                    cu_device_get_attribute: lib.symbol("cuDeviceGetAttribute")?,
                    cu_device_total_mem: lib.symbol("cuDeviceTotalMem_v2")?,
                    cu_mem_get_info: lib.symbol("cuMemGetInfo_v2")?,
                    cu_mem_alloc: lib.symbol("cuMemAlloc_v2")?,
                    cu_mem_free: lib.symbol("cuMemFree_v2")?,
                    cu_ctx_synchronize: lib.symbol("cuCtxSynchronize")?,
                    cu_get_error_string: lib.symbol("cuGetErrorString")?,
                    cu_device_get_dev_resource: lib.symbol("cuDeviceGetDevResource").ok(),
                    cu_dev_sm_resource_split_by_count: lib
                        .symbol("cuDevSmResourceSplitByCount")
                        .ok(),
                    cu_dev_resource_generate_desc: lib.symbol("cuDevResourceGenerateDesc").ok(),
                    cu_green_ctx_create: lib.symbol("cuGreenCtxCreate").ok(),
                    cu_green_ctx_stream_create: lib.symbol("cuGreenCtxStreamCreate").ok(),
                    cu_green_ctx_destroy: lib.symbol("cuGreenCtxDestroy").ok(),
                    cu_mem_get_allocation_granularity: lib
                        .symbol("cuMemGetAllocationGranularity")
                        .ok(),
                    cu_mem_create: lib.symbol("cuMemCreate").ok(),
                    cu_mem_map: lib.symbol("cuMemMap").ok(),
                    cu_mem_set_access: lib.symbol("cuMemSetAccess").ok(),
                    cu_mem_unmap: lib.symbol("cuMemUnmap").ok(),
                    cu_mem_release: lib.symbol("cuMemRelease").ok(),
                    cu_mem_address_reserve: lib.symbol("cuMemAddressReserve").ok(),
                    cu_mem_address_free: lib.symbol("cuMemAddressFree").ok(),
                };
                let rc = (api.cu_init)(0);
                if rc != CUDA_SUCCESS {
                    return Err(format!("cuInit failed with code {rc}"));
                }
                Ok(api)
            }
        });
        res.as_ref().map_err(Clone::clone)
    }

    pub fn error_string(&self, err: CUresult) -> String {
        let mut ptr: *const c_char = std::ptr::null();
        let rc = unsafe { (self.cu_get_error_string)(err, &mut ptr) };
        if rc == CUDA_SUCCESS && !ptr.is_null() {
            unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
        } else {
            format!("CUDA driver error {err}")
        }
    }
}

// ---------------------------------------------------------------------------
// CUDA Runtime API (`libcudart`)
// ---------------------------------------------------------------------------

pub struct CudaRuntimeApi {
    pub cuda_get_device_count: unsafe extern "C" fn(count: *mut c_int) -> CudaErrorT,
    pub cuda_driver_get_version: unsafe extern "C" fn(version: *mut c_int) -> CudaErrorT,
    pub cuda_runtime_get_version: unsafe extern "C" fn(version: *mut c_int) -> CudaErrorT,
    pub cuda_get_device: unsafe extern "C" fn(device: *mut c_int) -> CudaErrorT,
    pub cuda_set_device: unsafe extern "C" fn(device: c_int) -> CudaErrorT,
    pub cuda_device_synchronize: unsafe extern "C" fn() -> CudaErrorT,
    pub cuda_malloc: unsafe extern "C" fn(dev_ptr: *mut *mut c_void, size: usize) -> CudaErrorT,
    pub cuda_free: unsafe extern "C" fn(dev_ptr: *mut c_void) -> CudaErrorT,
    pub cuda_memcpy_async: unsafe extern "C" fn(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: c_int,
        stream: CudaStreamT,
    ) -> CudaErrorT,
    pub cuda_memset_async: unsafe extern "C" fn(
        dev_ptr: *mut c_void,
        value: c_int,
        count: usize,
        stream: CudaStreamT,
    ) -> CudaErrorT,
    pub cuda_stream_create: unsafe extern "C" fn(p_stream: *mut CudaStreamT) -> CudaErrorT,
    pub cuda_stream_destroy: unsafe extern "C" fn(stream: CudaStreamT) -> CudaErrorT,
    pub cuda_stream_synchronize: unsafe extern "C" fn(stream: CudaStreamT) -> CudaErrorT,
    pub cuda_stream_begin_capture:
        unsafe extern "C" fn(stream: CudaStreamT, mode: c_int) -> CudaErrorT,
    pub cuda_stream_end_capture:
        unsafe extern "C" fn(stream: CudaStreamT, p_graph: *mut CudaGraphT) -> CudaErrorT,
    pub cuda_graph_instantiate: unsafe extern "C" fn(
        p_graph_exec: *mut CudaGraphExecT,
        graph: CudaGraphT,
        flags: u64,
    ) -> CudaErrorT,
    pub cuda_graph_launch:
        unsafe extern "C" fn(graph_exec: CudaGraphExecT, stream: CudaStreamT) -> CudaErrorT,
    pub cuda_graph_destroy: unsafe extern "C" fn(graph: CudaGraphT) -> CudaErrorT,
    pub cuda_graph_exec_destroy: unsafe extern "C" fn(graph_exec: CudaGraphExecT) -> CudaErrorT,
    pub cuda_graph_get_nodes: unsafe extern "C" fn(
        graph: CudaGraphT,
        nodes: *mut CudaGraphNodeT,
        num_nodes: *mut usize,
    ) -> CudaErrorT,
    pub cuda_graph_node_get_type:
        unsafe extern "C" fn(node: CudaGraphNodeT, p_type: *mut c_int) -> CudaErrorT,
    pub cuda_graph_event_record_node_get_event:
        unsafe extern "C" fn(node: CudaGraphNodeT, event_out: *mut CudaEventT) -> CudaErrorT,
    pub cuda_graph_exec_event_record_node_set_event: unsafe extern "C" fn(
        h_graph_exec: CudaGraphExecT,
        h_node: CudaGraphNodeT,
        event: CudaEventT,
    ) -> CudaErrorT,
    pub cuda_event_create: unsafe extern "C" fn(event: *mut CudaEventT) -> CudaErrorT,
    pub cuda_event_destroy: unsafe extern "C" fn(event: CudaEventT) -> CudaErrorT,
    pub cuda_event_record_with_flags:
        unsafe extern "C" fn(event: CudaEventT, stream: CudaStreamT, flags: c_uint) -> CudaErrorT,
    pub cuda_event_synchronize: unsafe extern "C" fn(event: CudaEventT) -> CudaErrorT,
    pub cuda_event_query: unsafe extern "C" fn(event: CudaEventT) -> CudaErrorT,
    pub cuda_event_elapsed_time:
        unsafe extern "C" fn(ms: *mut f32, start: CudaEventT, end: CudaEventT) -> CudaErrorT,
    pub cuda_ipc_get_mem_handle:
        unsafe extern "C" fn(handle: *mut CudaIpcMemHandle, dev_ptr: *mut c_void) -> CudaErrorT,
    pub cuda_ipc_open_mem_handle: unsafe extern "C" fn(
        dev_ptr: *mut *mut c_void,
        handle: CudaIpcMemHandle,
        flags: c_uint,
    ) -> CudaErrorT,
    pub cuda_ipc_close_mem_handle: unsafe extern "C" fn(dev_ptr: *mut c_void) -> CudaErrorT,
    pub cuda_get_last_error: unsafe extern "C" fn() -> CudaErrorT,
    pub cuda_get_error_string: unsafe extern "C" fn(error: CudaErrorT) -> *const c_char,
    // Optional runtime symbols loaded gracefully so older runtimes never fail.
    pub cuda_malloc_host:
        Option<unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize) -> CudaErrorT>,
    pub cuda_host_alloc: Option<
        unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> CudaErrorT,
    >,
    pub cuda_host_get_device_pointer: Option<
        unsafe extern "C" fn(
            p_device: *mut *mut c_void,
            p_host: *mut c_void,
            flags: c_uint,
        ) -> CudaErrorT,
    >,
    pub cuda_free_host: Option<unsafe extern "C" fn(ptr: *mut c_void) -> CudaErrorT>,
    pub cuda_stream_wait_event: Option<
        unsafe extern "C" fn(stream: CudaStreamT, event: CudaEventT, flags: c_uint) -> CudaErrorT,
    >,
    pub cuda_event_create_with_flags:
        Option<unsafe extern "C" fn(event: *mut CudaEventT, flags: c_uint) -> CudaErrorT>,
    pub cuda_malloc_async: Option<
        unsafe extern "C" fn(
            dev_ptr: *mut *mut c_void,
            size: usize,
            h_stream: CudaStreamT,
        ) -> CudaErrorT,
    >,
    pub cuda_free_async:
        Option<unsafe extern "C" fn(dev_ptr: *mut c_void, h_stream: CudaStreamT) -> CudaErrorT>,
    pub cuda_memcpy: Option<
        unsafe extern "C" fn(
            dst: *mut c_void,
            src: *const c_void,
            count: usize,
            kind: c_int,
        ) -> CudaErrorT,
    >,
    pub cuda_device_get_default_mem_pool:
        Option<unsafe extern "C" fn(mem_pool: *mut CudaMemPoolT, device: c_int) -> CudaErrorT>,
    pub cuda_mem_pool_set_attribute: Option<
        unsafe extern "C" fn(mem_pool: CudaMemPoolT, attr: c_int, value: *mut c_void) -> CudaErrorT,
    >,
    pub cuda_mem_pool_get_attribute: Option<
        unsafe extern "C" fn(mem_pool: CudaMemPoolT, attr: c_int, value: *mut c_void) -> CudaErrorT,
    >,
    pub cuda_mem_pool_trim_to: Option<
        unsafe extern "C" fn(mem_pool: CudaMemPoolT, min_bytes_to_keep: usize) -> CudaErrorT,
    >,
    pub cuda_device_get_attribute:
        Option<unsafe extern "C" fn(value: *mut c_int, attr: c_int, device: c_int) -> CudaErrorT>,
    pub cuda_device_set_limit:
        Option<unsafe extern "C" fn(limit: c_int, value: usize) -> CudaErrorT>,
    pub cuda_ctx_reset_persisting_l2_cache: Option<unsafe extern "C" fn() -> CudaErrorT>,
    pub cuda_stream_set_attribute: Option<
        unsafe extern "C" fn(
            stream: CudaStreamT,
            attr: c_int,
            value: *const CudaStreamAttrValue,
        ) -> CudaErrorT,
    >,
    pub cuda_stream_is_capturing: Option<
        unsafe extern "C" fn(stream: CudaStreamT, p_capture_status: *mut c_int) -> CudaErrorT,
    >,
}

impl CudaRuntimeApi {
    pub fn load() -> Result<&'static Self, String> {
        static API: OnceLock<Result<CudaRuntimeApi, String>> = OnceLock::new();
        let res = API.get_or_init(|| {
            let lib = cached_library(
                "libcudart",
                &[
                    "libcudart.so.13",
                    "libcudart.so.12",
                    "libcudart.so",
                    "cudart64_13.dll",
                    "cudart64_12.dll",
                ],
            )?;
            unsafe {
                let api = Self {
                    cuda_get_device_count: lib.symbol("cudaGetDeviceCount")?,
                    cuda_driver_get_version: lib.symbol("cudaDriverGetVersion")?,
                    cuda_runtime_get_version: lib.symbol("cudaRuntimeGetVersion")?,
                    cuda_get_device: lib.symbol("cudaGetDevice")?,
                    cuda_set_device: lib.symbol("cudaSetDevice")?,
                    cuda_device_synchronize: lib.symbol("cudaDeviceSynchronize")?,
                    cuda_malloc: lib.symbol("cudaMalloc")?,
                    cuda_free: lib.symbol("cudaFree")?,
                    cuda_memcpy_async: lib.symbol("cudaMemcpyAsync")?,
                    cuda_memset_async: lib.symbol("cudaMemsetAsync")?,
                    cuda_stream_create: lib.symbol("cudaStreamCreate")?,
                    cuda_stream_destroy: lib.symbol("cudaStreamDestroy")?,
                    cuda_stream_synchronize: lib.symbol("cudaStreamSynchronize")?,
                    cuda_stream_begin_capture: lib.symbol("cudaStreamBeginCapture")?,
                    cuda_stream_end_capture: lib.symbol("cudaStreamEndCapture")?,
                    cuda_graph_instantiate: lib
                        .symbol("cudaGraphInstantiateWithFlags")
                        .or_else(|_| lib.symbol("cudaGraphInstantiate"))?,
                    cuda_graph_launch: lib.symbol("cudaGraphLaunch")?,
                    cuda_graph_destroy: lib.symbol("cudaGraphDestroy")?,
                    cuda_malloc_host: lib.symbol("cudaMallocHost").ok(),
                    cuda_host_alloc: lib.symbol("cudaHostAlloc").ok(),
                    cuda_host_get_device_pointer: lib.symbol("cudaHostGetDevicePointer").ok(),
                    cuda_free_host: lib.symbol("cudaFreeHost").ok(),
                    cuda_stream_wait_event: lib.symbol("cudaStreamWaitEvent").ok(),
                    cuda_event_create_with_flags: lib.symbol("cudaEventCreateWithFlags").ok(),
                    cuda_malloc_async: lib.symbol("cudaMallocAsync").ok(),
                    cuda_free_async: lib.symbol("cudaFreeAsync").ok(),
                    cuda_memcpy: lib.symbol("cudaMemcpy").ok(),
                    cuda_device_get_default_mem_pool: lib
                        .symbol("cudaDeviceGetDefaultMemPool")
                        .ok(),
                    cuda_mem_pool_set_attribute: lib.symbol("cudaMemPoolSetAttribute").ok(),
                    cuda_mem_pool_get_attribute: lib.symbol("cudaMemPoolGetAttribute").ok(),
                    cuda_mem_pool_trim_to: lib.symbol("cudaMemPoolTrimTo").ok(),
                    cuda_device_get_attribute: lib.symbol("cudaDeviceGetAttribute").ok(),
                    cuda_device_set_limit: lib.symbol("cudaDeviceSetLimit").ok(),
                    cuda_ctx_reset_persisting_l2_cache: lib
                        .symbol("cudaCtxResetPersistingL2Cache")
                        .ok(),
                    cuda_stream_set_attribute: lib.symbol("cudaStreamSetAttribute").ok(),
                    cuda_stream_is_capturing: lib.symbol("cudaStreamIsCapturing").ok(),
                    cuda_graph_exec_destroy: lib.symbol("cudaGraphExecDestroy")?,
                    cuda_graph_get_nodes: lib.symbol("cudaGraphGetNodes")?,
                    cuda_graph_node_get_type: lib.symbol("cudaGraphNodeGetType")?,
                    cuda_graph_event_record_node_get_event: lib
                        .symbol("cudaGraphEventRecordNodeGetEvent")?,
                    cuda_graph_exec_event_record_node_set_event: lib
                        .symbol("cudaGraphExecEventRecordNodeSetEvent")?,
                    cuda_event_create: lib.symbol("cudaEventCreate")?,
                    cuda_event_destroy: lib.symbol("cudaEventDestroy")?,
                    cuda_event_record_with_flags: lib.symbol("cudaEventRecordWithFlags")?,
                    cuda_event_synchronize: lib.symbol("cudaEventSynchronize")?,
                    cuda_event_query: lib.symbol("cudaEventQuery")?,
                    cuda_event_elapsed_time: lib.symbol("cudaEventElapsedTime")?,
                    cuda_ipc_get_mem_handle: lib.symbol("cudaIpcGetMemHandle")?,
                    cuda_ipc_open_mem_handle: lib.symbol("cudaIpcOpenMemHandle")?,
                    cuda_ipc_close_mem_handle: lib.symbol("cudaIpcCloseMemHandle")?,
                    cuda_get_last_error: lib.symbol("cudaGetLastError")?,
                    cuda_get_error_string: lib.symbol("cudaGetErrorString")?,
                };
                let mut count: c_int = 0;
                let rc = (api.cuda_get_device_count)(&mut count);
                if rc != CUDA_SUCCESS || count <= 0 {
                    return Err(format!(
                        "{}: no CUDA-capable device detected (cudaGetDeviceCount rc={rc}, count={count})",
                        DeviceBackendError(DeviceKind::Cuda)
                    ));
                }
                Ok(api)
            }
        });
        res.as_ref().map_err(Clone::clone)
    }

    pub fn check(&self, err: CudaErrorT, op: &str) -> Result<(), String> {
        if err == CUDA_SUCCESS {
            return Ok(());
        }
        let msg = unsafe {
            let ptr = (self.cuda_get_error_string)(err);
            if ptr.is_null() {
                format!("error {err}")
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(format!("{op} failed: {msg} (code {err})"))
    }
}

// ---------------------------------------------------------------------------
// NCCL API (`libnccl` >= 2.32.3)
// ---------------------------------------------------------------------------

pub type NcclCommT = *mut c_void;
pub type NcclResultT = c_int;

pub const NCCL_SUCCESS: c_int = 0;

pub const NCCL_INT8: c_int = 0;
pub const NCCL_UINT8: c_int = 1;
pub const NCCL_INT32: c_int = 2;
pub const NCCL_UINT32: c_int = 3;
pub const NCCL_INT64: c_int = 4;
pub const NCCL_UINT64: c_int = 5;
pub const NCCL_FLOAT16: c_int = 6;
pub const NCCL_FLOAT32: c_int = 7;
pub const NCCL_FLOAT64: c_int = 8;
pub const NCCL_BFLOAT16: c_int = 9;

pub const NCCL_SUM: c_int = 0;
pub const NCCL_PROD: c_int = 1;
pub const NCCL_MAX: c_int = 2;
pub const NCCL_MIN: c_int = 3;
pub const NCCL_AVG: c_int = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NcclUniqueId {
    pub internal: [u8; 128],
}

impl Default for NcclUniqueId {
    fn default() -> Self {
        Self {
            internal: [0u8; 128],
        }
    }
}

pub struct NcclApi {
    pub nccl_get_unique_id: unsafe extern "C" fn(unique_id: *mut NcclUniqueId) -> NcclResultT,
    pub nccl_comm_init_rank: unsafe extern "C" fn(
        comm: *mut NcclCommT,
        nranks: c_int,
        comm_id: NcclUniqueId,
        rank: c_int,
    ) -> NcclResultT,
    pub nccl_comm_destroy: unsafe extern "C" fn(comm: NcclCommT) -> NcclResultT,
    pub nccl_comm_user_rank: unsafe extern "C" fn(comm: NcclCommT, rank: *mut c_int) -> NcclResultT,
    pub nccl_comm_count: unsafe extern "C" fn(comm: NcclCommT, count: *mut c_int) -> NcclResultT,
    pub nccl_all_reduce: unsafe extern "C" fn(
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        count: usize,
        datatype: c_int,
        op: c_int,
        comm: NcclCommT,
        stream: CudaStreamT,
    ) -> NcclResultT,
    pub nccl_broadcast: unsafe extern "C" fn(
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        count: usize,
        datatype: c_int,
        root: c_int,
        comm: NcclCommT,
        stream: CudaStreamT,
    ) -> NcclResultT,
    pub nccl_all_gather: unsafe extern "C" fn(
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        sendcount: usize,
        datatype: c_int,
        comm: NcclCommT,
        stream: CudaStreamT,
    ) -> NcclResultT,
    pub nccl_send: unsafe extern "C" fn(
        sendbuff: *const c_void,
        count: usize,
        datatype: c_int,
        peer: c_int,
        comm: NcclCommT,
        stream: CudaStreamT,
    ) -> NcclResultT,
    pub nccl_recv: unsafe extern "C" fn(
        recvbuff: *mut c_void,
        count: usize,
        datatype: c_int,
        peer: c_int,
        comm: NcclCommT,
        stream: CudaStreamT,
    ) -> NcclResultT,
    pub nccl_group_start: unsafe extern "C" fn() -> NcclResultT,
    pub nccl_group_end: unsafe extern "C" fn() -> NcclResultT,
    pub nccl_get_error_string: unsafe extern "C" fn(result: NcclResultT) -> *const c_char,
}

impl NcclApi {
    pub fn load() -> Result<&'static Self, String> {
        static API: OnceLock<Result<NcclApi, String>> = OnceLock::new();
        let res = API.get_or_init(|| {
            let lib = cached_library("libnccl", &["libnccl.so.2", "libnccl.so", "nccl.dll"])?;
            unsafe {
                Ok(Self {
                    nccl_get_unique_id: lib.symbol("ncclGetUniqueId")?,
                    nccl_comm_init_rank: lib.symbol("ncclCommInitRank")?,
                    nccl_comm_destroy: lib.symbol("ncclCommDestroy")?,
                    nccl_comm_user_rank: lib.symbol("ncclCommUserRank")?,
                    nccl_comm_count: lib.symbol("ncclCommCount")?,
                    nccl_all_reduce: lib.symbol("ncclAllReduce")?,
                    nccl_broadcast: lib.symbol("ncclBroadcast")?,
                    nccl_all_gather: lib.symbol("ncclAllGather")?,
                    nccl_send: lib.symbol("ncclSend")?,
                    nccl_recv: lib.symbol("ncclRecv")?,
                    nccl_group_start: lib.symbol("ncclGroupStart")?,
                    nccl_group_end: lib.symbol("ncclGroupEnd")?,
                    nccl_get_error_string: lib.symbol("ncclGetErrorString")?,
                })
            }
        });
        res.as_ref().map_err(Clone::clone)
    }

    pub fn check(&self, err: NcclResultT, op: &str) -> Result<(), String> {
        if err == NCCL_SUCCESS {
            return Ok(());
        }
        let msg = unsafe {
            let ptr = (self.nccl_get_error_string)(err);
            if ptr.is_null() {
                format!("error {err}")
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(format!("{op} failed: {msg} (code {err})"))
    }
}

// ---------------------------------------------------------------------------
// Ported `cuda_utils` helpers (`csrc/cuda_utils.cpp`)
// ---------------------------------------------------------------------------

/// Owned `cuMemAlloc` device buffer (`csrc/cuda_utils.cpp::alloc_tensor`).
#[derive(Debug)]
pub struct CudaRawAlloc {
    pub ptr: CUdeviceptr,
    pub requested_bytes: usize,
    pub aligned_bytes: usize,
}

impl CudaRawAlloc {
    pub fn alloc(size: usize) -> Result<Self, String> {
        let driver = CudaDriverApi::load()?;
        let aligned_bytes = round_up_page_size(size.max(1));
        let mut ptr: CUdeviceptr = 0;
        let rc = unsafe { (driver.cu_mem_alloc)(&mut ptr, aligned_bytes) };
        if rc != CUDA_SUCCESS {
            return Err(format!(
                "cuMemAlloc({aligned_bytes}) failed: {}",
                driver.error_string(rc)
            ));
        }
        Ok(Self {
            ptr,
            requested_bytes: size,
            aligned_bytes,
        })
    }
}

impl Drop for CudaRawAlloc {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Ok(driver) = CudaDriverApi::load() {
                unsafe {
                    let _ = (driver.cu_mem_free)(self.ptr);
                }
            }
            self.ptr = 0;
        }
    }
}

/// Contiguous virtual reservation with physical chunks mapped on demand
/// (elastic KV). One VA range backs the whole Pool A SoA layout;
/// [`CudaVmmBuffer::map_range`] fills only the granularity-aligned gaps, so
/// successive grows never remap a live range and kernel addressing
/// (`base + region_offset + block * per_block`) is unchanged. A failed gap
/// rolls back its own mappings; ranges mapped by earlier calls stay.
///
/// UNVERIFIED on hardware: this layer has never been executed (no GPU in the
/// build environment). Failures surface as `Err`, never panics.
#[derive(Debug)]
pub struct CudaVmmBuffer {
    pub ptr: u64,
    pub virtual_bytes: usize,
    pub granularity: usize,
    device_id: i32,
    mapped: Vec<(usize, usize, CuMemGenericAllocationHandle)>, // (offset, len, handle), aligned
}

/// Whether a mapped VMM range `[start, end)` overlaps any live byte range.
/// Pure helper so the reclaim selection can be unit-tested without a GPU.
pub fn vmm_range_overlaps_live(
    start: usize,
    end: usize,
    live_ranges: &[(usize, usize)],
) -> bool {
    live_ranges
        .iter()
        .any(|&(live_start, live_end)| live_start < live_end && start < live_end && live_start < end)
}

impl CudaVmmBuffer {
    /// Total physical device bytes currently mapped in this VA reservation.
    pub fn mapped_bytes(&self) -> usize {
        self.mapped.iter().map(|&(_, len, _)| len).sum()
    }

    /// Unmap every mapped VMM handle that does not overlap any `live_ranges`
    /// byte interval. Handles sharing a granularity page with live data are
    /// kept mapped, so no live block is ever unmapped. Returns bytes unmapped;
    /// already-unmapped gaps stay addressable for a later `map_range` re-grow.
    pub fn unmap_outside_live_ranges(
        &mut self,
        live_ranges: &[(usize, usize)],
    ) -> Result<usize, String> {
        if self.mapped.is_empty() {
            return Ok(0);
        }
        let to_unmap: Vec<(usize, usize, CuMemGenericAllocationHandle)> = self
            .mapped
            .iter()
            .copied()
            .filter(|&(off, len, _)| !vmm_range_overlaps_live(off, off + len, live_ranges))
            .collect();
        if to_unmap.is_empty() {
            return Ok(0);
        }
        let driver = CudaDriverApi::load()?;
        let unmap_fn = driver.cu_mem_unmap.ok_or(
            "CUDA driver lacks cuMemUnmap; elastic KV reclaim unavailable",
        )?;
        let release_fn = driver.cu_mem_release.ok_or(
            "CUDA driver lacks cuMemRelease; elastic KV reclaim unavailable",
        )?;
        let mut unmapped_bytes = 0usize;
        let mut unmapped_handles: Vec<CuMemGenericAllocationHandle> = Vec::new();
        for &(off, len, handle) in &to_unmap {
            vmm_check(
                driver,
                unsafe { unmap_fn(self.ptr + off as u64, len) },
                "cuMemUnmap(reclaim)",
            )?;
            vmm_check(
                driver,
                unsafe { release_fn(handle) },
                "cuMemRelease(reclaim)",
            )?;
            unmapped_handles.push(handle);
            unmapped_bytes = unmapped_bytes.saturating_add(len);
        }
        self.mapped
            .retain(|&(_, _, h)| !unmapped_handles.contains(&h));
        Ok(unmapped_bytes)
    }

    fn prop(device_id: i32) -> CuMemAllocationProp {
        CuMemAllocationProp {
            alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location_type: CU_MEM_LOCATION_TYPE_DEVICE,
            location_id: device_id,
            win32_handle_meta: 0,
            flags: 0,
        }
    }

    pub fn query_granularity(device_id: i32) -> Result<usize, String> {
        let driver = CudaDriverApi::load()?;
        let f = driver.cu_mem_get_allocation_granularity.ok_or(
            "CUDA driver lacks cuMemGetAllocationGranularity; elastic KV (VMM) unavailable",
        )?;
        let prop = Self::prop(device_id);
        let mut g = 0usize;
        vmm_check(
            driver,
            unsafe { f(&mut g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) },
            "cuMemGetAllocationGranularity",
        )?;
        if g == 0 {
            return Err("cuMemGetAllocationGranularity returned 0".into());
        }
        Ok(g)
    }

    pub fn reserve(device_id: i32, virtual_bytes: usize) -> Result<Self, String> {
        if virtual_bytes == 0 {
            return Err("VMM reservation of 0 bytes".into());
        }
        let driver = CudaDriverApi::load()?;
        let f = driver.cu_mem_address_reserve.ok_or(
            "CUDA driver lacks cuMemAddressReserve; elastic KV (VMM) unavailable",
        )?;
        let granularity = Self::query_granularity(device_id)?;
        let aligned_virtual_bytes = virtual_bytes
            .checked_next_multiple_of(granularity)
            .ok_or("VMM reservation size overflow")?;
        let mut addr: CUdeviceptr = 0;
        vmm_check(
            driver,
            unsafe { f(&mut addr, aligned_virtual_bytes, 0, 0, 0) },
            "cuMemAddressReserve",
        )?;
        if addr == 0 {
            return Err("cuMemAddressReserve returned a null address".into());
        }
        Ok(Self {
            ptr: addr,
            virtual_bytes: aligned_virtual_bytes,
            granularity,
            device_id,
            mapped: Vec::new(),
        })
    }

    fn unmap_now(
        &self,
        driver: &CudaDriverApi,
        off: usize,
        len: usize,
        h: CuMemGenericAllocationHandle,
    ) {
        if let Some(f) = driver.cu_mem_unmap {
            unsafe {
                let _ = f(self.ptr + off as u64, len);
            }
        }
        if let Some(f) = driver.cu_mem_release {
            unsafe {
                let _ = f(h);
            }
        }
    }

    fn map_gap(
        &self,
        driver: &CudaDriverApi,
        off: usize,
        len: usize,
    ) -> Result<CuMemGenericAllocationHandle, String> {
        let (create, map, set) = (
            driver.cu_mem_create,
            driver.cu_mem_map,
            driver.cu_mem_set_access,
        );
        let (create, map, set) = match (create, map, set) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => {
                return Err(
                    "CUDA driver lacks cuMemCreate/cuMemMap/cuMemSetAccess; elastic KV unavailable"
                        .into(),
                )
            }
        };
        let prop = Self::prop(self.device_id);
        let mut handle: CuMemGenericAllocationHandle = 0;
        vmm_check(
            driver,
            unsafe { create(&mut handle, len, &prop, 0) },
            "cuMemCreate",
        )?;
        let addr = self.ptr + off as u64;
        if let Err(e) = vmm_check(
            driver,
            unsafe { map(addr, len, 0, handle, 0) },
            "cuMemMap",
        ) {
            self.unmap_now(driver, off, 0, handle);
            return Err(e);
        }
        let desc = CuMemAccessDesc {
            location_type: CU_MEM_LOCATION_TYPE_DEVICE,
            location_id: self.device_id,
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        if let Err(e) = vmm_check(
            driver,
            unsafe { set(addr, len, &desc, 1) },
            "cuMemSetAccess",
        ) {
            self.unmap_now(driver, off, len, handle);
            return Err(e);
        }
        Ok(handle)
    }

    pub fn map_range(&mut self, offset: usize, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let driver = CudaDriverApi::load()?;
        let end = offset
            .checked_add(len)
            .ok_or("VMM map_range offset overflow")?;
        if end > self.virtual_bytes {
            return Err(format!(
                "VMM map_range [{offset}, {end}) exceeds reservation {}",
                self.virtual_bytes
            ));
        }
        let gran = self.granularity;
        let start = offset - offset % gran;
        let end_a = end.checked_add(gran - 1).ok_or("VMM map_range overflow")? / gran * gran;
        let mut existing: Vec<(usize, usize)> =
            self.mapped.iter().map(|&(o, l, _)| (o, o + l)).collect();
        existing.sort_unstable();
        let (mut gaps, mut cursor) = (Vec::new(), start);
        for (s, e) in existing {
            if e <= start || s >= end_a {
                continue;
            }
            if s > cursor {
                gaps.push((cursor, s.min(end_a)));
            }
            cursor = cursor.max(e.min(end_a));
            if cursor >= end_a {
                break;
            }
        }
        if cursor < end_a {
            gaps.push((cursor, end_a));
        }
        let mut added: Vec<(usize, usize, CuMemGenericAllocationHandle)> = Vec::new();
        for (goff, gend) in gaps {
            match self.map_gap(driver, goff, gend - goff) {
                Ok(h) => {
                    self.mapped.push((goff, gend - goff, h));
                    added.push((goff, gend - goff, h));
                }
                Err(e) => {
                    for &(o, l, h) in added.iter().rev() {
                        self.unmap_now(driver, o, l, h);
                    }
                    self.mapped.retain(|r| !added.contains(r));
                    return Err(e);
                }
            }
        }
        Ok(())
    }
}

impl Drop for CudaVmmBuffer {
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        if let Ok(driver) = CudaDriverApi::load() {
            for &(off, len, h) in self.mapped.iter().rev() {
                self.unmap_now(driver, off, len, h);
            }
            if let Some(f) = driver.cu_mem_address_free {
                unsafe {
                    let _ = f(self.ptr, self.virtual_bytes);
                }
            }
        }
        self.ptr = 0;
    }
}

/// Owned imported CUDA IPC memory mapping (`csrc/cuda_utils.cpp::import_ipc_tensor`).
#[derive(Debug)]
pub struct CudaIpcMapping {
    pub ptr: *mut c_void,
    pub nbytes: isize,
}

unsafe impl Send for CudaIpcMapping {}
unsafe impl Sync for CudaIpcMapping {}

impl Drop for CudaIpcMapping {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Ok(rt) = CudaRuntimeApi::load() {
                unsafe {
                    let _ = (rt.cuda_ipc_close_mem_handle)(self.ptr);
                }
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub fn export_ipc_handle(ptr: u64, nbytes: isize) -> Result<CudaIpcHandleInfo, String> {
    let rt = CudaRuntimeApi::load()?;
    let mut handle = CudaIpcMemHandle::default();
    let rc = unsafe { (rt.cuda_ipc_get_mem_handle)(&mut handle, ptr as *mut c_void) };
    rt.check(rc, "cudaIpcGetMemHandle")?;
    Ok(CudaIpcHandleInfo { handle, nbytes })
}

pub fn import_ipc_handle(info: &CudaIpcHandleInfo) -> Result<CudaIpcMapping, String> {
    let rt = CudaRuntimeApi::load()?;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe {
        (rt.cuda_ipc_open_mem_handle)(&mut ptr, info.handle, CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
    };
    rt.check(rc, "cudaIpcOpenMemHandle")?;
    Ok(CudaIpcMapping {
        ptr,
        nbytes: info.nbytes,
    })
}

pub fn cuda_copy_async(
    dst: *mut c_void,
    src: *const c_void,
    size: usize,
    stream: CudaStreamT,
) -> Result<(), String> {
    let rt = CudaRuntimeApi::load()?;
    let rc = unsafe { (rt.cuda_memcpy_async)(dst, src, size, CUDA_MEMCPY_DEFAULT, stream) };
    rt.check(rc, "cudaMemcpyAsync")
}

/// Whether physical CUDA Driver & Runtime libraries load and report >= 1 GPU.
/// Query the active CUDA driver and runtime versions for calibration identity.
pub fn cuda_driver_runtime_versions() -> Result<(i32, i32), String> {
    let rt = CudaRuntimeApi::load()?;
    let mut driver = 0;
    let mut runtime = 0;
    rt.check(
        unsafe { (rt.cuda_driver_get_version)(&mut driver) },
        "cudaDriverGetVersion",
    )?;
    rt.check(
        unsafe { (rt.cuda_runtime_get_version)(&mut runtime) },
        "cudaRuntimeGetVersion",
    )?;
    Ok((driver, runtime))
}

/// Both the loaded CUDA driver and runtime must support CUDA 13 APIs.
pub fn cuda_is_13_or_newer() -> bool {
    cuda_driver_runtime_versions()
        .is_ok_and(|(driver, runtime)| driver >= 13000 && runtime >= 13000)
}

/// Maximum number of bytes that can be protected as persisting L2 cache.
pub fn query_max_persisting_l2_cache_bytes(device_id: i32) -> Result<usize, String> {
    let rt = CudaRuntimeApi::load()?;
    let get_attribute = rt
        .cuda_device_get_attribute
        .ok_or_else(|| "CUDA runtime does not provide cudaDeviceGetAttribute".to_string())?;
    let mut value = 0;
    let rc = unsafe {
        get_attribute(
            &mut value,
            CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE,
            device_id,
        )
    };
    rt.check(rc, "cudaDeviceGetAttribute(MaxPersistingL2CacheSize)")?;
    if value < 0 {
        return Err(format!(
            "cudaDeviceGetAttribute returned a negative persisting L2 limit: {value}"
        ));
    }
    Ok(value as usize)
}

/// Whether physical CUDA Driver & Runtime libraries load and report >= 1 GPU.
pub fn cuda_available() -> bool {
    let Ok(rt) = CudaRuntimeApi::load() else {
        return false;
    };
    let mut count: c_int = 0;
    let rc = unsafe { (rt.cuda_get_device_count)(&mut count) };
    rc == CUDA_SUCCESS && count > 0
}

/// Number of visible CUDA-capable devices, or `None` when the CUDA runtime
/// library cannot be loaded. Used to let `DRAGHAENGINE_MULTI_GPU=auto` degenerate
/// to the single-device path on one-GPU hosts even without the `multi-gpu`
/// cargo feature.
pub fn visible_cuda_device_count() -> Option<usize> {
    let rt = CudaRuntimeApi::load().ok()?;
    let mut count: c_int = 0;
    let rc = unsafe { (rt.cuda_get_device_count)(&mut count) };
    (rc == CUDA_SUCCESS).then_some(count.max(0) as usize)
}

pub fn query_device_properties(device_id: i32) -> Result<CudaDeviceProperties, String> {
    let driver = CudaDriverApi::load()?;
    let mut count: c_int = 0;
    let rc = unsafe { (driver.cu_device_get_count)(&mut count) };
    if rc != CUDA_SUCCESS {
        return Err(driver.error_string(rc));
    }
    if device_id < 0 || device_id >= count {
        return Err(format!(
            "CUDA device ordinal {device_id} out of range (count={count})"
        ));
    }
    let mut dev: CUdevice = 0;
    let rc = unsafe { (driver.cu_device_get)(&mut dev, device_id) };
    if rc != CUDA_SUCCESS {
        return Err(driver.error_string(rc));
    }
    let mut name_buf = [0 as c_char; 256];
    let rc = unsafe { (driver.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev) };
    if rc != CUDA_SUCCESS {
        return Err(driver.error_string(rc));
    }
    let name = unsafe {
        CStr::from_ptr(name_buf.as_ptr())
            .to_string_lossy()
            .into_owned()
    };

    let get_attr = |attr: c_int| -> Result<i32, String> {
        let mut val: c_int = 0;
        let rc = unsafe { (driver.cu_device_get_attribute)(&mut val, attr, dev) };
        if rc != CUDA_SUCCESS {
            return Err(driver.error_string(rc));
        }
        Ok(val)
    };
    // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
    // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
    // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
    // CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97
    let multi_processor_count = get_attr(16)?;
    let major = get_attr(75)?;
    let minor = get_attr(76)?;
    let shared_mem_per_block_optin = get_attr(97).unwrap_or(0).max(0) as usize;

    let mut total_global_mem: usize = 0;
    let rc = unsafe { (driver.cu_device_total_mem)(&mut total_global_mem, dev) };
    if rc != CUDA_SUCCESS {
        return Err(driver.error_string(rc));
    }
    Ok(CudaDeviceProperties {
        device_id,
        name,
        major,
        minor,
        multi_processor_count,
        total_global_mem,
        shared_mem_per_block_optin,
    })
}

// ---------------------------------------------------------------------------
// Stream-ordered caching allocator (Recipe 5)
// ---------------------------------------------------------------------------
//
// `CudaBuffer::alloc_bytes` calls cudaMalloc/cudaFree for every activation of
// every layer. On a 48-layer model that is hundreds of driver round-trips per
// decode step. `CudaCachingAllocator` keeps a free-list per power-of-two /
// page-aligned size class so temporary buffers are reused in O(1) without ever
// hitting the driver in the steady state.

/// Round a byte count to the allocator's bucket size: power-of-two, with a
/// 4096-byte floor so every bucket is page-aligned.
#[inline]
pub const fn allocation_size_class(byte_len: usize) -> usize {
    let floor = if byte_len == 0 { 1 } else { byte_len };
    let page = 4096usize;
    let aligned = ((floor + page - 1) / page) * page;
    if aligned.is_power_of_two() {
        aligned
    } else {
        // Next power of two strictly greater than `aligned`.
        1usize << (usize::BITS - (aligned - 1).leading_zeros())
    }
}

/// A cached allocation. The buffer is returned to the pool on `Drop` instead
/// of calling `cudaFree`.
#[derive(Debug)]
pub struct CachedAlloc {
    buf: Option<crate::device::cuda::CudaBuffer>,
    pool: std::sync::Arc<
        std::sync::Mutex<std::collections::HashMap<usize, Vec<crate::device::cuda::CudaBuffer>>>,
    >,
    class: usize,
    byte_len: usize,
}

impl CachedAlloc {
    pub fn ptr(&self) -> u64 {
        self.buf.as_ref().map_or(0, |b| b.ptr)
    }
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }
    pub fn buffer(&self) -> &crate::device::cuda::CudaBuffer {
        self.buf
            .as_ref()
            .expect("cached allocation was already returned")
    }
}

impl Drop for CachedAlloc {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            if let Ok(mut pool) = self.pool.lock() {
                pool.entry(self.class).or_default().push(buf);
            }
        }
    }
}

/// Per-device free-list pool keyed by [`allocation_size_class`].
#[derive(Clone, Debug, Default)]
pub struct CudaCachingAllocator {
    device_id: i32,
    buckets: std::sync::Arc<
        std::sync::Mutex<std::collections::HashMap<usize, Vec<crate::device::cuda::CudaBuffer>>>,
    >,
}

impl CudaCachingAllocator {
    pub fn new(device_id: i32) -> Self {
        Self {
            device_id,
            buckets: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        }
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Borrow a buffer of at least `byte_len` bytes, reusing a cached
    /// allocation when one is available.
    pub fn alloc(&self, byte_len: usize) -> Result<CachedAlloc, String> {
        let class = allocation_size_class(byte_len);
        let mut buckets = self.buckets.lock().map_err(|e| e.to_string())?;
        let buf = match buckets.get_mut(&class).and_then(|v| v.pop()) {
            Some(buf) => buf,
            None => crate::device::cuda::CudaBuffer::alloc_bytes_uncached(class)?,
        };
        drop(buckets);
        Ok(CachedAlloc {
            buf: Some(buf),
            pool: self.buckets.clone(),
            class,
            byte_len,
        })
    }

    /// Number of reusable buffers currently held for a size class.
    pub fn cached_count(&self, byte_len: usize) -> usize {
        let class = allocation_size_class(byte_len);
        self.buckets
            .lock()
            .map(|b| b.get(&class).map_or(0, Vec::len))
            .unwrap_or(0)
    }

    /// Release all cached buffers (returns memory to the driver).
    pub fn empty_cache(&self) {
        if let Ok(mut buckets) = self.buckets.lock() {
            buckets.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_size_classes_are_power_of_two_and_page_aligned() {
        assert_eq!(allocation_size_class(0), 4096);
        assert_eq!(allocation_size_class(1), 4096);
        assert_eq!(allocation_size_class(4096), 4096);
        assert_eq!(allocation_size_class(4097), 8192);
        assert_eq!(allocation_size_class(100_000), 131_072);
        for n in [1usize, 7, 4095, 4097, 123_456] {
            let c = allocation_size_class(n);
            assert!(c.is_power_of_two() && c >= n && c % 4096 == 0);
        }
    }

    #[test]
    fn caching_allocator_reuses_buffers() {
        let alloc = CudaCachingAllocator::new(0);
        if cuda_available() {
            let ptr1 = {
                let a = alloc.alloc(1024).expect("cudaMalloc on live GPU");
                a.ptr()
            };
            assert_eq!(alloc.cached_count(1024), 1);
            {
                let b = alloc.alloc(1024).expect("cached reuse");
                assert_eq!(b.ptr(), ptr1);
                assert_eq!(alloc.cached_count(1024), 0);
            }
            assert_eq!(alloc.cached_count(1024), 1);
            alloc.empty_cache();
            assert_eq!(alloc.cached_count(1024), 0);
        } else {
            {
                let _a = alloc.alloc(1024);
            }
            assert_eq!(alloc.cached_count(1024), 0);
            alloc.empty_cache();
        }
    }

    #[test]
    fn page_size_rounding_matches_cpp() {
        assert_eq!(round_up_page_size(0), 0);
        assert_eq!(round_up_page_size(1), 4096);
        assert_eq!(round_up_page_size(4096), 4096);
        assert_eq!(round_up_page_size(4097), 8192);
    }

    #[test]
    fn ipc_handle_and_unique_id_sizes_match_abi() {
        assert_eq!(std::mem::size_of::<CudaIpcMemHandle>(), 64);
        assert_eq!(std::mem::size_of::<NcclUniqueId>(), 128);
        assert!(std::mem::size_of::<CudaIpcHandleInfo>() >= 64 + std::mem::size_of::<isize>());
    }

    #[test]
    fn cuda13_struct_layouts_match_verified_abi() {
        assert_eq!(std::mem::size_of::<CuDevResource>(), 144);
        assert_eq!(std::mem::align_of::<CuDevResource>(), 4);
        assert_eq!(std::mem::offset_of!(CuDevResource, r#type), 0);
        assert_eq!(std::mem::offset_of!(CuDevResource, sm), 96);
        assert_eq!(std::mem::size_of::<CuDevSmResource>(), 12);
        assert_eq!(std::mem::offset_of!(CuDevSmResource, sm_count), 0);
        assert_eq!(
            std::mem::offset_of!(CuDevSmResource, min_sm_partition_size),
            4
        );
        assert_eq!(
            std::mem::offset_of!(CuDevSmResource, sm_coscheduled_alignment),
            8
        );
        assert_eq!(std::mem::size_of::<CudaAccessPolicyWindow>(), 32);
        assert_eq!(std::mem::offset_of!(CudaAccessPolicyWindow, base_ptr), 0);
        assert_eq!(std::mem::offset_of!(CudaAccessPolicyWindow, num_bytes), 8);
        assert_eq!(std::mem::offset_of!(CudaAccessPolicyWindow, hit_ratio), 16);
        assert_eq!(std::mem::offset_of!(CudaAccessPolicyWindow, hit_prop), 20);
        assert_eq!(std::mem::offset_of!(CudaAccessPolicyWindow, miss_prop), 24);
        assert_eq!(std::mem::size_of::<CudaStreamAttrValue>(), 64);
        assert_eq!(std::mem::align_of::<CudaStreamAttrValue>(), 8);
        // Elastic-KV VMM ABI subsets (`CUmemAllocationProp` is 32 B,
        // `CUmemAccessDesc` is 12 B in the driver headers).
        assert_eq!(std::mem::size_of::<CuMemAllocationProp>(), 32);
        assert_eq!(std::mem::size_of::<CuMemAccessDesc>(), 12);
        assert_eq!(CU_MEM_ACCESS_FLAGS_PROT_READWRITE, 3);
    }

    #[test]
    fn cuda13_stream_attribute_initializes_access_policy_union() {
        let attr = CudaStreamAttrValue::access_policy_window(CudaAccessPolicyWindow {
            base_ptr: 0x1000usize as *mut c_void,
            num_bytes: 4096,
            hit_ratio: 0.75,
            hit_prop: CUDA_ACCESS_PROPERTY_PERSISTING,
            miss_prop: CUDA_ACCESS_PROPERTY_NORMAL,
        });
        let window = unsafe { attr.raw.as_ptr().cast::<CudaAccessPolicyWindow>().read() };
        assert_eq!(window.base_ptr as usize, 0x1000);
        assert_eq!(window.num_bytes, 4096);
        assert_eq!(window.hit_ratio, 0.75);
        assert_eq!(window.hit_prop, CUDA_ACCESS_PROPERTY_PERSISTING);
        assert_eq!(window.miss_prop, CUDA_ACCESS_PROPERTY_NORMAL);
        assert!(attr.raw[32..].iter().all(|&byte| byte == 0));
        assert_eq!(CU_DEV_RESOURCE_TYPE_SM, 1);
        assert_eq!(CU_GREEN_CTX_DEFAULT_STREAM, 1);
        assert_eq!(CUDA_MEM_POOL_ATTR_RELEASE_THRESHOLD, 4);
        assert_eq!(CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE, 6);
        assert_eq!(CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE, 108);
        assert_eq!(CUDA_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, 1);
    }

    #[test]
    fn cuda13_capability_predicates() {
        let props = |major| CudaDeviceProperties {
            device_id: 0,
            name: String::new(),
            major,
            minor: 0,
            multi_processor_count: 132,
            total_global_mem: 0,
            shared_mem_per_block_optin: 0,
        };
        assert!(!props(7).supports_l2_persistence());
        assert!(props(8).supports_l2_persistence());
        assert!(props(9).supports_cuda13_green_contexts());
        assert!(!cuda_available() || cuda_driver_runtime_versions().is_ok());
    }

    #[test]
    fn blackwell_compute_capability_predicates() {
        let mk = |major, minor| CudaDeviceProperties {
            device_id: 0,
            name: String::new(),
            major,
            minor,
            multi_processor_count: 160,
            total_global_mem: 0,
            shared_mem_per_block_optin: 0,
        };
        let b200 = mk(10, 0);
        assert!(b200.is_sm100_family());
        assert!(!b200.is_sm120());
        assert!(b200.is_blackwell());

        let b300 = mk(10, 3);
        assert!(b300.is_sm100_family());
        assert!(!b300.is_sm120());
        assert!(b300.is_blackwell());

        let rtx5090 = mk(12, 0);
        assert!(!rtx5090.is_sm100_family());
        assert!(rtx5090.is_sm120());
        assert!(rtx5090.is_blackwell());

        let h100 = mk(9, 0);
        assert!(h100.is_sm90());
        assert!(h100.is_hopper());
        assert!(!h100.is_sm100_family());
        assert!(!h100.is_sm120());
        assert!(!h100.is_blackwell());
        assert!(h100.supports_wgmma());
        assert!(h100.supports_tma());
        assert!(h100.supports_cta_cluster());
        assert!(h100.supports_pdl());
        assert!(h100.supports_native_fp8());
        assert!(!h100.supports_native_fp4());
        assert!(!h100.supports_256bit_ldg());
        assert!(h100.supports_deep_select_full_smem());
        assert_eq!(h100.recommended_cublaslt_workspace_mb(), 64);

        let mut h200 = mk(9, 0);
        h200.name = "NVIDIA H200".to_string();
        h200.multi_processor_count = 132;
        h200.shared_mem_per_block_optin = 232_448;
        assert!(h200.is_sm90());
        assert!(h200.supports_deep_select_full_smem());
        assert_eq!(h200.recommended_cublaslt_workspace_mb(), 64);

        let mut rtx5070ti = mk(12, 0);
        rtx5070ti.shared_mem_per_block_optin = 101_376;
        assert!(!rtx5070ti.supports_cta_cluster());
        assert!(!rtx5070ti.supports_deep_select_full_smem());
    }

    #[test]
    fn missing_cuda_library_reports_device_backend_error() {
        if !cuda_available() {
            let err = DynLib::open_any(&["nonexistent_dragha_engine_cuda_lib.so"]).unwrap_err();
            assert!(err.contains("Cuda backend requires"), "{err}");
        }
    }
}
