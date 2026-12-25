//! Calibrated FastMM execution over strict-FP32 CUDA transforms and cuBLASLt.
//!
//! All temporary device allocations remain owned until every product stream has
//! joined. There is no host-side FastMM fallback: a missing shim, calibration,
//! or plan leaves the caller's original GEMM implementation untouched.

use std::collections::HashMap;
use std::ffi::CStr;
use std::os::raw::{c_char, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::device::cuda::ffi::{
    cuda_driver_runtime_versions, CudaCachingAllocator, CudaRuntimeApi, CUDA_MEMCPY_DEVICE_TO_HOST,
    CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::device::cuda::vendor::deep_gemm::{
    fp32_gemm_nt, DgDtype, GemmRecipe, GemmType, MajorType,
};
use crate::device::cuda::{CudaBuffer, CudaStream};
use crate::perf::fastmm::calib::{CalibrationKey, FastmmCalibration};
use crate::perf::fastmm::exec::VendorGemm;
use crate::perf::fastmm::plan::{FastmmPlan, PlanCaps};
use crate::perf::fastmm::planner::FastmmPlanner;
use crate::perf::fastmm::prescale::{compute_outer_factors, should_apply, PrescaleFactors};
use crate::perf::fastmm::scheme::{
    dense_transform_coefficients, scheme_fingerprint, try_scheme, SchemeId,
};
use crate::perf::fastmm::slp::StraightLineProgram;

/// CUDA kernel implementation revision used in calibration invalidation.
pub const FASTMM_KERNEL_REVISION: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct FastmmTransformDesc {
    coefficients_ptr: u64,
    input_ptr: u64,
    products_ptr: u64,
    output_ptr: u64,
    pass: i32,
    rank: i32,
    g1: i32,
    g2: i32,
    g3: i32,
    mb: i32,
    kb: i32,
    nb: i32,
    m: i32,
    k: i32,
    n: i32,
    _pad0: i32,
    row_scale_ptr: u64,
    col_scale_ptr: u64,
    inner_scale_ptr: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct PrescalePtrs {
    row: u64,
    col: u64,
    inner: u64,
}

struct GpuSchemePrograms {
    left: CudaBuffer,
    right: CudaBuffer,
    output: CudaBuffer,
}

fn shim() -> Result<&'static crate::device::cuda::ffi::DynLib, String> {
    crate::device::cuda::vendor::deep_gemm::shim_library()
}

fn gpu_programs(device_id: i32, id: SchemeId) -> Result<Arc<GpuSchemePrograms>, String> {
    static PROGRAMS: OnceLock<Mutex<HashMap<(i32, u8), Arc<GpuSchemePrograms>>>> = OnceLock::new();
    let cache = PROGRAMS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(programs) = cache
        .lock()
        .map_err(|e| e.to_string())?
        .get(&(device_id, id as u8))
    {
        return Ok(programs.clone());
    }
    let rt = CudaRuntimeApi::load()?;
    rt.check(
        unsafe { (rt.cuda_set_device)(device_id) },
        "cudaSetDevice(FastMM scheme coefficients)",
    )?;
    let descriptor = try_scheme(id).ok_or_else(|| format!("FastMM {id:?} is unavailable"))?;
    let upload = |program: &StraightLineProgram| -> Result<CudaBuffer, String> {
        let coefficients = dense_transform_coefficients(program)?;
        let bytes = unsafe {
            std::slice::from_raw_parts(
                coefficients.as_ptr().cast::<u8>(),
                std::mem::size_of_val(coefficients.as_slice()),
            )
        };
        CudaBuffer::from_host_bytes(bytes)
    };
    let programs = Arc::new(GpuSchemePrograms {
        left: upload(&descriptor.l)?,
        right: upload(&descriptor.r)?,
        output: upload(&descriptor.p)?,
    });
    cache
        .lock()
        .map_err(|e| e.to_string())?
        .insert((device_id, id as u8), programs.clone());
    Ok(programs)
}

fn dims_i32(dims: (usize, usize, usize)) -> Result<(i32, i32, i32), String> {
    Ok((
        i32::try_from(dims.0).map_err(|_| "FastMM m exceeds i32")?,
        i32::try_from(dims.1).map_err(|_| "FastMM k exceeds i32")?,
        i32::try_from(dims.2).map_err(|_| "FastMM n exceeds i32")?,
    ))
}

#[derive(Clone, Copy)]
enum DeviceOutput {
    Buffer(usize),
}

#[derive(Default)]
struct ExecutionState {
    buffers: Vec<crate::device::cuda::ffi::CachedAlloc>,
    temporary_elements: usize,
    active: bool,
}

/// Calibration identity from the active physical GPU and CUDA libraries.
pub fn current_calibration_key(device_id: i32) -> Result<CalibrationKey, String> {
    let props = crate::device::cuda::query_device_properties(device_id)?;
    let (driver, runtime) = cuda_driver_runtime_versions()?;
    Ok(CalibrationKey {
        machine: format!("{}:sm{}{}", props.name, props.major, props.minor),
        driver: format!("{driver}/{runtime}"),
        rustc: format!(
            "Rustc {}",
            option_env!("RUSTC_VERSION").unwrap_or(env!("CARGO_PKG_VERSION"))
        ),
        padding_elements: 260,
        scheme_crc: scheme_fingerprint()?,
        kernel_revision: FASTMM_KERNEL_REVISION,
    })
}

/// Load and strictly validate a GPU-generated calibration artifact.
pub fn load_calibration(
    device_id: i32,
    path: impl AsRef<std::path::Path>,
) -> Result<FastmmCalibration, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("FastMM calibration read: {error}"))?;
    let calibration =
        FastmmCalibration::from_json(&String::from_utf8(bytes).map_err(|e| e.to_string())?)?;
    calibration.validate_for(&current_calibration_key(device_id)?, true)?;
    for time in calibration
        .plan
        .pass_seconds
        .values()
        .chain(calibration.plan.leaf_seconds.values())
    {
        if !time.is_finite() || *time <= 0.0 {
            return Err("FastMM calibration contains non-positive timing".into());
        }
    }
    Ok(calibration)
}

#[derive(Clone, Copy, Debug)]
struct RuntimeConfig {
    enabled: bool,
    max_error_growth: f64,
    max_workspace_bytes: usize,
    prescale: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_error_growth: 1.0,
            max_workspace_bytes: 512 << 20,
            prescale: false,
        }
    }
}

impl RuntimeConfig {
    fn from_environment() -> Result<Self, String> {
        let enabled = crate::environ::Envs::dragha_engine_fastmm_enabled();
        if !enabled {
            return Ok(Self::default());
        }
        let max_error_growth = std::env::var("DRAGHAENGINE_FASTMM_MAX_GROWTH")
            .ok()
            .map(|value| value.parse::<f64>())
            .transpose()
            .map_err(|error| format!("DRAGHAENGINE_FASTMM_MAX_GROWTH: {error}"))?
            .unwrap_or(1.0);
        if !max_error_growth.is_finite() || max_error_growth <= 0.0 {
            return Err("DRAGHAENGINE_FASTMM_MAX_GROWTH must be positive and finite".into());
        }
        let max_workspace_bytes = std::env::var("DRAGHAENGINE_FASTMM_WORKSPACE_MB")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()
            .map_err(|error| format!("DRAGHAENGINE_FASTMM_WORKSPACE_MB: {error}"))?
            .unwrap_or(512)
            .checked_mul(1 << 20)
            .ok_or("FastMM workspace capacity overflow")?;
        let prescale = std::env::var("DRAGHAENGINE_FASTMM_PRESCALE")
            .ok()
            .map(|value| {
                matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false);
        Ok(Self {
            enabled,
            max_error_growth,
            max_workspace_bytes,
            prescale,
        })
    }
}

struct CachedDispatcher {
    planner: Mutex<FastmmPlanner>,
    backend: CudaVendorGemm,
}

fn dispatcher(device_id: i32) -> Option<&'static CachedDispatcher> {
    static CACHE: OnceLock<Mutex<HashMap<i32, &'static CachedDispatcher>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(instance) = map.lock().ok()?.get(&device_id) {
        return Some(instance);
    }
    let calibration_path = std::env::var_os("DRAGHAENGINE_FASTMM_CALIB_PATH")?;
    crate::device::cuda::query_device_properties(device_id).ok()?;
    let calibration = load_calibration(device_id, calibration_path).ok()?;
    let allocator = CudaCachingAllocator::new(device_id);
    let backend = CudaVendorGemm::new(device_id, allocator, 7).ok()?;
    let mut plan_calibration = calibration.plan.clone();
    for err in &calibration.prefix_errors {
        let key = crate::perf::fastmm::planner::PlanCalibration::prefix_error_key(
            &err.levels,
            err.shape.0,
            err.shape.1,
            err.shape.2,
        );
        plan_calibration.prefix_errors.insert(key, err.clone());
    }
    let instance = Box::leak(Box::new(CachedDispatcher {
        backend,
        planner: Mutex::new(FastmmPlanner::new(plan_calibration)),
    }));
    map.lock().ok()?.insert(device_id, instance);
    Some(instance)
}

/// Try a calibrated native FP32 FastMM call. Returns `None` without launching
/// work unless the feature is explicitly enabled and all identity checks pass.
pub fn try_execute(
    device_id: i32,
    a: &[f32],
    b_nt: &[f32],
    d: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<bool, String> {
    let config = RuntimeConfig::from_environment()?;
    if !config.enabled {
        return Ok(false);
    }
    if m == 0 || k == 0 || n == 0 {
        return Ok(false);
    }
    if a.len() != m.checked_mul(k).ok_or("FastMM m*k overflow")?
        || b_nt.len() != n.checked_mul(k).ok_or("FastMM n*k overflow")?
        || d.len() != m.checked_mul(n).ok_or("FastMM m*n overflow")?
    {
        return Err("FastMM NT shape or input length mismatch".into());
    }
    let Some(instance) = dispatcher(device_id) else {
        return Ok(false);
    };
    instance
        .backend
        .set_max_workspace_bytes(config.max_workspace_bytes);
    let plan = instance
        .planner
        .lock()
        .map_err(|error| error.to_string())?
        .plan(
            m,
            k,
            n,
            PlanCaps {
                max_error_growth: config.max_error_growth,
                max_workspace_bytes: config.max_workspace_bytes,
                ..PlanCaps::default()
            },
        );
    if plan.levels.is_empty() {
        return Ok(false);
    }
    if config.prescale {
        let (row, col) = compute_outer_factors(a, b_nt, m, k, n)?;
        let factors = PrescaleFactors {
            row,
            col,
            inner: Vec::new(),
        };
        if should_apply(&factors) {
            instance.backend.execute_native_plan_with_prescale(
                &plan,
                a,
                b_nt,
                d,
                Some(&factors),
            )?;
            return Ok(true);
        }
    }
    crate::perf::fastmm::exec::execute(&plan, a, b_nt, d, m, k, n, &instance.backend)?;
    Ok(true)
}

/// Strict-FP32 vendor leaf and reusable CUDA transform/stream resources.
pub struct CudaVendorGemm {
    device_id: i32,
    allocator: CudaCachingAllocator,
    streams: Vec<CudaStream>,
    state: Mutex<ExecutionState>,
    execution_gate: Mutex<()>,
    max_temporary_elements: AtomicUsize,
}

impl CudaVendorGemm {
    pub fn new(
        device_id: i32,
        allocator: CudaCachingAllocator,
        num_streams: usize,
    ) -> Result<Self, String> {
        if !(1..=7).contains(&num_streams) {
            return Err("FastMM uses one primary stream and up to six product streams".into());
        }
        let rt = CudaRuntimeApi::load()?;
        rt.check(
            unsafe { (rt.cuda_set_device)(device_id) },
            "cudaSetDevice(FastMM)",
        )?;
        let streams = (0..num_streams)
            .map(|_| CudaStream::new())
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            device_id,
            allocator,
            streams,
            state: Mutex::new(ExecutionState::default()),
            execution_gate: Mutex::new(()),
            max_temporary_elements: AtomicUsize::new(usize::MAX / std::mem::size_of::<f32>()),
        })
    }

    /// Queue a single unscaled FP32 NT product without synchronizing its stream.
    pub fn queue_leaf(
        &self,
        a: u64,
        b_nt: u64,
        d: u64,
        m: usize,
        k: usize,
        n: usize,
        stream: usize,
    ) -> Result<(), String> {
        let (m_i, k_i, n_i) = dims_i32((m, k, n))?;
        let selected = stream % self.streams.len();
        let desc = crate::device::cuda::vendor::deep_gemm::GemmDesc {
            gemm_type: GemmType::Normal.as_abi(),
            m: m_i,
            n: n_i,
            k: k_i,
            num_groups: 1,
            a_dtype: DgDtype::Fp32.as_abi(),
            b_dtype: DgDtype::Fp32.as_abi(),
            cd_dtype: DgDtype::Fp32.as_abi(),
            major_a: MajorType::K.as_abi(),
            major_b: MajorType::K.as_abi(),
            a_stride0: k_i as i64,
            b_stride0: k_i as i64,
            d_stride0: n_i as i64,
            a_ptr: a,
            b_ptr: b_nt,
            d_ptr: d,
            recipe: GemmRecipe::identity(),
            ..Default::default()
        };
        fp32_gemm_nt(&desc, self.streams[selected].raw())
    }

    fn allocate_f32(&self, data: &[f32], stream: usize) -> Result<usize, String> {
        let mut state = self.state.lock().map_err(|e| e.to_string())?;
        let index = state.buffers.len();
        let buffer = self
            .allocator
            .alloc(std::mem::size_of_val(data))
            .map_err(|e| format!("FastMM allocation {index}: {e}"))?;
        let ptr = buffer.ptr();
        state.buffers.push(buffer);
        drop(state);
        if !data.is_empty() {
            let rt = CudaRuntimeApi::load()?;
            let status = unsafe {
                (rt.cuda_memcpy_async)(
                    ptr as *mut c_void,
                    data.as_ptr().cast(),
                    std::mem::size_of_val(data),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    self.streams[stream % self.streams.len()].raw(),
                )
            };
            rt.check(status, "FastMM factor H2D")?;
        }
        Ok(index)
    }

    fn allocate_i32(&self, data: &[i32], stream: usize) -> Result<u64, String> {
        if data.is_empty() {
            return Ok(0);
        }
        let mut state = self.state.lock().map_err(|e| e.to_string())?;
        let index = state.buffers.len();
        let buffer = self
            .allocator
            .alloc(std::mem::size_of_val(data))
            .map_err(|e| format!("FastMM prescale allocation {index}: {e}"))?;
        let ptr = buffer.ptr();
        state.buffers.push(buffer);
        drop(state);
        let rt = CudaRuntimeApi::load()?;
        let status = unsafe {
            (rt.cuda_memcpy_async)(
                ptr as *mut c_void,
                data.as_ptr().cast(),
                std::mem::size_of_val(data),
                CUDA_MEMCPY_HOST_TO_DEVICE,
                self.streams[stream % self.streams.len()].raw(),
            )
        };
        rt.check(status, "FastMM prescale H2D")?;
        Ok(ptr)
    }

    fn allocate_temporary(&self, elements: usize) -> Result<(usize, u64), String> {
        let bytes = elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or("FastMM workspace overflow")?;
        let mut state = self.state.lock().map_err(|e| e.to_string())?;
        let retained = state
            .temporary_elements
            .checked_add(elements)
            .ok_or("FastMM retained workspace overflow")?;
        let cap = self.max_temporary_elements.load(Ordering::Acquire);
        if retained > cap {
            return Err(format!(
                "FastMM native workspace exceeds its {} byte cap",
                cap * std::mem::size_of::<f32>()
            ));
        }
        let index = state.buffers.len();
        let buffer = self.allocator.alloc(bytes).map_err(|error| {
            format!("FastMM temporary allocation {index} ({bytes} bytes): {error}")
        })?;
        let ptr = buffer.ptr();
        state.buffers.push(buffer);
        state.temporary_elements = retained;
        Ok((index, ptr))
    }

    fn output(&self, target: DeviceOutput) -> Result<(u64, usize), String> {
        match target {
            DeviceOutput::Buffer(index) => {
                let ptr = self
                    .state
                    .lock()
                    .map_err(|e| e.to_string())?
                    .buffers
                    .get(index)
                    .ok_or("FastMM output buffer is not retained")?
                    .ptr();
                Ok((ptr, index))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_direct(
        &self,
        id: SchemeId,
        pass: u8,
        input_ptr: u64,
        products_ptr: u64,
        output_ptr: u64,
        shape: (usize, usize, usize),
        subshape: (usize, usize, usize),
        prescale: PrescalePtrs,
        stream: usize,
    ) -> Result<(), String> {
        let programs = gpu_programs(self.device_id, id)?;
        let coefficients = match pass {
            0 => &programs.left,
            1 => &programs.right,
            2 => &programs.output,
            _ => return Err("invalid native FastMM transform".into()),
        };
        let (m, k, n) = dims_i32(shape)?;
        let (mb, kb, nb) = dims_i32(subshape)?;
        let scheme_descriptor = try_scheme(id).ok_or("FastMM scheme has no verified artifact")?;
        let desc = FastmmTransformDesc {
            coefficients_ptr: coefficients.ptr,
            input_ptr,
            products_ptr,
            output_ptr,
            pass: pass as i32,
            rank: scheme_descriptor.rank as i32,
            g1: scheme_descriptor.grid.0 as i32,
            g2: scheme_descriptor.grid.1 as i32,
            g3: scheme_descriptor.grid.2 as i32,
            mb,
            kb,
            nb,
            m,
            k,
            n,
            _pad0: 0,
            row_scale_ptr: prescale.row,
            col_scale_ptr: prescale.col,
            inner_scale_ptr: prescale.inner,
        };
        self.launch_transform_descriptor(&desc, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn recursive_level(
        &self,
        levels: &[crate::perf::fastmm::FastmmPlanLevel],
        index: usize,
        a: u64,
        b_nt: u64,
        output_ptr: u64,
        shape: (usize, usize, usize),
        prescale: PrescalePtrs,
        stream: usize,
    ) -> Result<u64, String> {
        let stream = stream % self.streams.len();
        let (m, k, n) = shape;
        if index == levels.len() {
            self.queue_leaf(a, b_nt, output_ptr, m, k, n, stream)?;
            return Ok(output_ptr);
        }
        let id = levels[index].scheme;
        let descriptor = try_scheme(id).ok_or("FastMM scheme has no verified artifact")?;
        let (g1, g2, g3) = descriptor.grid;
        if m % g1 != 0 || k % g2 != 0 || n % g3 != 0 {
            return Err(format!("FastMM {id:?} does not divide {shape:?}"));
        }
        let subshape = (m / g1, k / g2, n / g3);
        let rank = descriptor.rank;
        let left_elements = rank
            .checked_mul(subshape.0)
            .and_then(|value| value.checked_mul(subshape.1))
            .ok_or("FastMM left workspace overflow")?;
        let right_elements = rank
            .checked_mul(subshape.1)
            .and_then(|value| value.checked_mul(subshape.2))
            .ok_or("FastMM right workspace overflow")?;
        let product_elements = rank
            .checked_mul(subshape.0)
            .and_then(|value| value.checked_mul(subshape.2))
            .ok_or("FastMM product workspace overflow")?;
        let (_, left) = self.allocate_temporary(left_elements)?;
        let (_, right) = self.allocate_temporary(right_elements)?;
        let (_, products) = self.allocate_temporary(product_elements)?;
        let top_prescale = if index == 0 {
            prescale
        } else {
            PrescalePtrs::default()
        };
        self.transform_direct(id, 0, a, 0, left, shape, subshape, top_prescale, stream)?;
        self.transform_direct(id, 1, b_nt, 0, right, shape, subshape, top_prescale, stream)?;
        let fan_out = index == 0 && self.streams.len() > 1;
        for product in 0..rank {
            let product_stream = if fan_out {
                let alternatives = self.streams.len() - 1;
                let s = 1 + product % alternatives;
                self.wait_on(s, stream)?;
                s
            } else {
                stream
            };
            self.recursive_level(
                levels,
                index + 1,
                left + (product * subshape.0 * subshape.1 * 4) as u64,
                right + (product * subshape.1 * subshape.2 * 4) as u64,
                products + (product * subshape.0 * subshape.2 * 4) as u64,
                subshape,
                PrescalePtrs::default(),
                product_stream,
            )?;
        }
        if fan_out {
            for product_stream in 1..self.streams.len() {
                self.wait_on(stream, product_stream)?;
            }
        }
        self.transform_direct(
            id,
            2,
            0,
            products,
            output_ptr,
            shape,
            subshape,
            top_prescale,
            stream,
        )?;
        Ok(output_ptr)
    }

    fn launch_transform_descriptor(
        &self,
        desc: &FastmmTransformDesc,
        stream: usize,
    ) -> Result<(), String> {
        launch_descriptor(desc, self.streams[stream % self.streams.len()].raw())
    }

    fn wait_on(&self, consumer: usize, producer: usize) -> Result<(), String> {
        if consumer == producer || self.streams.len() == 1 {
            return Ok(());
        }
        let event = crate::device::cuda::CudaEvent::new_timing()?;
        event.record(self.streams[producer].raw())?;
        if event.enqueue_wait(self.streams[consumer].raw())? {
            return Ok(());
        }
        event.synchronize()
    }
}

fn launch_descriptor(
    desc: &FastmmTransformDesc,
    stream: crate::device::cuda::ffi::CudaStreamT,
) -> Result<(), String> {
    let lib = shim()?;
    let function: unsafe extern "C" fn(
        *const FastmmTransformDesc,
        crate::device::cuda::ffi::CudaStreamT,
    ) -> i32 = unsafe { lib.symbol("dg_shim_fastmm_transform")? };
    let status = unsafe { function(desc, stream) };
    if status == 0 {
        Ok(())
    } else {
        let error: unsafe extern "C" fn() -> *const c_char =
            unsafe { lib.symbol("dg_shim_last_error")? };
        let message = unsafe { CStr::from_ptr(error()).to_string_lossy().into_owned() };
        Err(format!("dg_shim_fastmm_transform failed: {message}"))
    }
}

impl CudaVendorGemm {
    /// Measure one actual strict-FP32 leaf with CUDA timing events.
    pub fn time_fp32_leaf_ms(
        &self,
        a: &[f32],
        b_nt: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<f64, String> {
        if a.len() != m * k || b_nt.len() != n * k || m == 0 || k == 0 || n == 0 {
            return Err("invalid leaf timing inputs".into());
        }
        let a_buf = crate::device::cuda::CudaBuffer::from_host_f32(a)?;
        let b_buf = crate::device::cuda::CudaBuffer::from_host_f32(b_nt)?;
        let d_buf = crate::device::cuda::CudaBuffer::alloc_f32(m * n)?;
        let start = crate::device::cuda::CudaEvent::new_timing()?;
        let end = crate::device::cuda::CudaEvent::new_timing()?;
        start.record(self.streams[0].raw())?;
        self.queue_leaf(a_buf.ptr, b_buf.ptr, d_buf.ptr, m, k, n, 0)?;
        end.record(self.streams[0].raw())?;
        end.synchronize()?;
        let runtime = CudaRuntimeApi::load()?;
        let mut elapsed = 0.0f32;
        runtime.check(
            unsafe { (runtime.cuda_event_elapsed_time)(&mut elapsed, start.raw(), end.raw()) },
            "cudaEventElapsedTime(FastMM leaf)",
        )?;
        Ok(elapsed.max(0.0) as f64)
    }

    /// Measure concurrent strict-FP32 leaves, including their cross-stream joins.
    /// Input preparation and allocation are outside the CUDA event interval.
    pub fn time_fp32_leaf_batch_ms(
        &self,
        a: &[f32],
        b_nt: &[f32],
        m: usize,
        k: usize,
        n: usize,
        products: usize,
        streams: u8,
    ) -> Result<f64, String> {
        if a.len() != m.checked_mul(k).ok_or("leaf timing m*k overflow")?
            || b_nt.len() != n.checked_mul(k).ok_or("leaf timing n*k overflow")?
            || m == 0
            || k == 0
            || n == 0
            || products == 0
            || !(1..=6).contains(&streams)
        {
            return Err("invalid FP32 batch timing shape/product/stream count".into());
        }
        self.join_products()?;
        let operands = (0..products)
            .map(|_| {
                Ok((
                    CudaBuffer::from_host_f32(a)?,
                    CudaBuffer::from_host_f32(b_nt)?,
                    CudaBuffer::alloc_f32(m * n)?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let start = crate::device::cuda::CudaEvent::new_timing()?;
        let end = crate::device::cuda::CudaEvent::new_timing()?;
        start.record(self.streams[0].raw())?;
        for (product, (a, b, d)) in operands.iter().enumerate() {
            let stream = 1 + product % usize::from(streams);
            self.wait_on(stream, 0)?;
            self.queue_leaf(a.ptr, b.ptr, d.ptr, m, k, n, stream)?;
        }
        for stream in 1..=usize::from(streams) {
            self.wait_on(0, stream)?;
        }
        end.record(self.streams[0].raw())?;
        end.synchronize()?;
        let runtime = CudaRuntimeApi::load()?;
        let mut elapsed = 0.0f32;
        runtime.check(
            unsafe { (runtime.cuda_event_elapsed_time)(&mut elapsed, start.raw(), end.raw()) },
            "cudaEventElapsedTime(FastMM leaf batch)",
        )?;
        Ok(elapsed.max(0.0) as f64)
    }

    /// Execute one complete, explicitly bounded plan for calibration or parity.
    /// This entry is device-native throughout; it never fabricates device
    /// pointers from the host vectors used by the generic reference executor.
    pub fn execute_native_plan(
        &self,
        plan: &FastmmPlan,
        a: &[f32],
        b_nt: &[f32],
        d: &mut [f32],
    ) -> Result<(), String> {
        self.execute_native_plan_timed(plan, a, b_nt, d, None, None)
    }

    /// Execute one native plan with optional exact power-of-two prescaling
    /// folded into the top-level fused L/R/P passes.
    pub fn execute_native_plan_with_prescale(
        &self,
        plan: &FastmmPlan,
        a: &[f32],
        b_nt: &[f32],
        d: &mut [f32],
        prescale: Option<&PrescaleFactors>,
    ) -> Result<(), String> {
        self.execute_native_plan_timed(plan, a, b_nt, d, prescale, None)
    }

    /// Measure the recursive GPU path; upload/allocation/download are excluded.
    pub fn time_native_plan_ms(
        &self,
        plan: &FastmmPlan,
        a: &[f32],
        b_nt: &[f32],
        d: &mut [f32],
    ) -> Result<f64, String> {
        let mut elapsed = 0.0f64;
        self.execute_native_plan_timed(plan, a, b_nt, d, None, Some(&mut elapsed))?;
        if elapsed.is_finite() && elapsed >= 0.0 {
            Ok(elapsed)
        } else {
            Err("FastMM timing event did not produce a finite measurement".into())
        }
    }

    fn execute_native_plan_timed(
        &self,
        plan: &FastmmPlan,
        a: &[f32],
        b_nt: &[f32],
        d: &mut [f32],
        prescale: Option<&PrescaleFactors>,
        elapsed_ms: Option<&mut f64>,
    ) -> Result<(), String> {
        let _gate = self.execution_gate.lock().map_err(|e| e.to_string())?;
        if plan.levels.is_empty()
            || plan.levels.len() > 3
            || plan.padded_shape.is_some()
            || plan
                .levels
                .iter()
                .any(|level| try_scheme(level.scheme).is_none())
        {
            return Err(
                "native FastMM requires one to three verified, unpadded scheme levels".into(),
            );
        }
        let shape = plan.shape;
        if a.len() != shape.0.checked_mul(shape.1).ok_or("FastMM m*k overflow")?
            || b_nt.len() != shape.2.checked_mul(shape.1).ok_or("FastMM n*k overflow")?
            || d.len() != shape.0.checked_mul(shape.2).ok_or("FastMM m*n overflow")?
        {
            return Err("FastMM native plan/input shape mismatch".into());
        }
        if let Some(factors) = prescale {
            if (!factors.row.is_empty() && factors.row.len() != shape.0)
                || (!factors.col.is_empty() && factors.col.len() != shape.2)
                || (!factors.inner.is_empty() && factors.inner.len() != shape.1)
            {
                return Err("FastMM prescale factor shape mismatch".into());
            }
        }
        self.begin_execution()?;
        let result = (|| {
            let a_index = self.allocate_f32(a, 0)?;
            let b_index = self.allocate_f32(b_nt, 0)?;
            let a_ptr = self.output(DeviceOutput::Buffer(a_index))?.0;
            let b_ptr = self.output(DeviceOutput::Buffer(b_index))?.0;
            let prescale_ptrs = if let Some(factors) = prescale.filter(|f| should_apply(f)) {
                PrescalePtrs {
                    row: self.allocate_i32(&factors.row, 0)?,
                    col: self.allocate_i32(&factors.col, 0)?,
                    inner: self.allocate_i32(&factors.inner, 0)?,
                }
            } else {
                PrescalePtrs::default()
            };
            let (_, output_ptr) = self.allocate_temporary(
                shape
                    .0
                    .checked_mul(shape.2)
                    .ok_or("FastMM result size overflow")?,
            )?;
            let start = elapsed_ms
                .is_some()
                .then(crate::device::cuda::CudaEvent::new_timing)
                .transpose()?;
            let end = elapsed_ms
                .is_some()
                .then(crate::device::cuda::CudaEvent::new_timing)
                .transpose()?;
            if let Some(start) = &start {
                self.join_products()?;
                start.record(self.streams[0].raw())?;
            }
            self.recursive_level(
                &plan.levels,
                0,
                a_ptr,
                b_ptr,
                output_ptr,
                shape,
                prescale_ptrs,
                0,
            )?;
            if let (Some(end), Some(_)) = (&end, &elapsed_ms) {
                for stream in 1..self.streams.len() {
                    self.wait_on(0, stream)?;
                }
                end.record(self.streams[0].raw())?;
                end.synchronize()?;
            }
            self.join_products()?;
            if let Some(cell) = elapsed_ms {
                let rt = CudaRuntimeApi::load()?;
                let mut elapsed = 0.0f32;
                rt.check(
                    unsafe {
                        (rt.cuda_event_elapsed_time)(
                            &mut elapsed,
                            start.as_ref().expect("timed start").raw(),
                            end.as_ref().expect("timed end").raw(),
                        )
                    },
                    "FastMM recursive event timing",
                )?;
                *cell = f64::from(elapsed.max(0.0));
            }
            let rt = CudaRuntimeApi::load()?;
            let status = unsafe {
                (rt.cuda_memcpy_async)(
                    d.as_mut_ptr().cast(),
                    output_ptr as *const c_void,
                    std::mem::size_of_val(d),
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.streams[0].raw(),
                )
            };
            rt.check(status, "FastMM result D2H")?;
            self.streams[0].synchronize()
        })();
        let cleanup = self.end_execution();
        match (result, cleanup) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) => Err(error),
            (Ok(()), Err(error)) => Err(error),
            (Err(error), Err(cleanup)) => Err(format!("{error}; FastMM cleanup: {cleanup}")),
        }
    }

    /// Apply a hard cap to retained device products, factors and the result.
    pub fn set_max_workspace_bytes(&self, bytes: usize) {
        self.max_temporary_elements
            .store(bytes / std::mem::size_of::<f32>(), Ordering::Release);
    }
    /// Time one CUDA L/R/P transform with events on the launch stream.
    pub fn time_transform_ms(
        &self,
        id: SchemeId,
        pass: u8,
        shape: (usize, usize, usize),
    ) -> Result<f64, String> {
        let descriptor = try_scheme(id).ok_or("FastMM scheme has no verified artifact")?;
        let (g1, g2, g3) = descriptor.grid;
        if shape.0 == 0
            || shape.1 == 0
            || shape.2 == 0
            || shape.0 % g1 != 0
            || shape.1 % g2 != 0
            || shape.2 % g3 != 0
            || pass > 2
        {
            return Err("invalid FastMM transform calibration shape".into());
        }
        let subshape = (shape.0 / g1, shape.1 / g2, shape.2 / g3);
        let rank = descriptor.rank;
        let a_nelem = match pass {
            1 => shape.2 * shape.1,
            _ => shape.0 * shape.1,
        };
        let products_nelem = rank * subshape.0 * subshape.2;
        let out_nelem = match pass {
            0 => rank * subshape.0 * subshape.1,
            1 => rank * subshape.1 * subshape.2,
            _ => shape.0 * shape.2,
        };
        let _gate = self.execution_gate.lock().map_err(|e| e.to_string())?;
        self.begin_execution()?;
        let result = (|| {
            let a_ptr = if pass < 2 {
                self.allocate_f32(&vec![0.0f32; a_nelem], 0)
                    .and_then(|index| self.output(DeviceOutput::Buffer(index)))?
                    .0
            } else {
                0
            };
            let products_ptr = if pass == 2 {
                self.allocate_f32(&vec![0.0f32; products_nelem], 0)
                    .and_then(|index| self.output(DeviceOutput::Buffer(index)))?
                    .0
            } else {
                0
            };
            let (_, out_ptr) = self.allocate_temporary(out_nelem)?;
            let events = crate::device::cuda::CudaEvent::new_timing()?;
            let end = crate::device::cuda::CudaEvent::new_timing()?;
            events.record(self.streams[0].raw())?;
            self.transform_direct(
                id,
                pass,
                a_ptr,
                products_ptr,
                out_ptr,
                shape,
                subshape,
                PrescalePtrs::default(),
                0,
            )?;
            end.record(self.streams[0].raw())?;
            end.synchronize()?;
            let rt = CudaRuntimeApi::load()?;
            let mut milliseconds = 0.0f32;
            rt.check(
                unsafe { (rt.cuda_event_elapsed_time)(&mut milliseconds, events.raw(), end.raw()) },
                "FastMM transform event timing",
            )?;
            Ok(f64::from(milliseconds.max(0.0)))
        })();
        let cleanup = self.end_execution();
        match (result, cleanup) {
            (Ok(time), Ok(())) => Ok(time),
            (Err(error), _) => Err(error),
            (_, Err(error)) => Err(error),
        }
    }

    /// Execute one transform for numerical validation, synchronized on stream 0.
    pub fn debug_transform(
        &self,
        id: SchemeId,
        pass: u8,
        shape: (usize, usize, usize),
        input: &[f32],
        products: &[f32],
    ) -> Result<Vec<f32>, String> {
        let descriptor = try_scheme(id).ok_or("FastMM scheme is unavailable")?;
        if pass > 2
            || shape.0 % descriptor.grid.0 != 0
            || shape.1 % descriptor.grid.1 != 0
            || shape.2 % descriptor.grid.2 != 0
        {
            return Err("invalid debug transform shape".into());
        }
        let subshape = (
            shape.0 / descriptor.grid.0,
            shape.1 / descriptor.grid.1,
            shape.2 / descriptor.grid.2,
        );
        let _gate = self.execution_gate.lock().map_err(|e| e.to_string())?;
        self.begin_execution()?;
        let result = (|| {
            let input_ptr = if pass < 2 {
                self.allocate_f32(input, 0)
                    .and_then(|index| self.output(DeviceOutput::Buffer(index)))?
                    .0
            } else {
                0
            };
            let products_ptr = if pass == 2 {
                self.allocate_f32(products, 0)
                    .and_then(|index| self.output(DeviceOutput::Buffer(index)))?
                    .0
            } else {
                0
            };
            let out_elements = match pass {
                0 => descriptor.rank * subshape.0 * subshape.1,
                1 => descriptor.rank * subshape.1 * subshape.2,
                _ => shape.0 * shape.2,
            };
            let (_, output_ptr) = self.allocate_temporary(out_elements)?;
            self.transform_direct(
                id,
                pass,
                input_ptr,
                products_ptr,
                output_ptr,
                shape,
                subshape,
                PrescalePtrs::default(),
                0,
            )?;
            let rt = CudaRuntimeApi::load()?;
            let mut output = vec![0.0f32; out_elements];
            rt.check(
                unsafe {
                    (rt.cuda_memcpy_async)(
                        output.as_mut_ptr().cast(),
                        output_ptr as *const c_void,
                        out_elements * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.streams[0].raw(),
                    )
                },
                "FastMM transform debug D2H",
            )?;
            self.streams[0].synchronize()?;
            Ok(output)
        })();
        let cleanup = self.end_execution();
        match (result, cleanup) {
            (Ok(output), Ok(())) => Ok(output),
            (Err(error), _) => Err(error),
            (_, Err(error)) => Err(error),
        }
    }

    /// Synchronize one selected stream without joining unrelated work.
    pub fn synchronize_stream(&self, stream: usize) -> Result<(), String> {
        self.streams[stream % self.streams.len()].synchronize()
    }

    /// Run a leaf using owned caller-provided device allocations. Intended for
    /// CUDA-only parity checks and leaf calibration before planning is enabled.
    pub fn execute_fp32_leaf(
        &self,
        a: &[f32],
        b_nt: &[f32],
        d: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        if a.len() != m.checked_mul(k).ok_or("FP32 leaf m*k overflow")?
            || b_nt.len() != n.checked_mul(k).ok_or("FP32 leaf n*k overflow")?
            || d.len() != m.checked_mul(n).ok_or("FP32 leaf m*n overflow")?
            || m == 0
            || k == 0
            || n == 0
        {
            return Err("invalid strict-FP32 NT leaf shape".into());
        }
        let a_buf = crate::device::cuda::CudaBuffer::from_host_f32(a)?;
        let b_buf = crate::device::cuda::CudaBuffer::from_host_f32(b_nt)?;
        let d_buf = crate::device::cuda::CudaBuffer::alloc_f32(d.len())?;
        self.queue_leaf(a_buf.ptr, b_buf.ptr, d_buf.ptr, m, k, n, 0)?;
        self.synchronize_stream(0)?;
        let host = d_buf.to_host_f32()?;
        d.copy_from_slice(&host);
        Ok(())
    }
}

impl CudaVendorGemm {
    fn begin_execution(&self) -> Result<(), String> {
        let rt = CudaRuntimeApi::load()?;
        rt.check(
            unsafe { (rt.cuda_set_device)(self.device_id) },
            "cudaSetDevice(FastMM)",
        )?;
        self.join_products()?;
        let mut state = self.state.lock().map_err(|e| e.to_string())?;
        if state.active {
            return Err("FastMM execution is already active on this backend".into());
        }
        state.buffers.clear();
        state.temporary_elements = 0;
        state.active = true;
        Ok(())
    }

    fn join_products(&self) -> Result<(), String> {
        for stream in &self.streams {
            stream.synchronize()?;
        }
        Ok(())
    }

    fn end_execution(&self) -> Result<(), String> {
        self.join_products()?;
        let mut state = self.state.lock().map_err(|e| e.to_string())?;
        state.buffers.clear();
        state.temporary_elements = 0;
        state.active = false;
        Ok(())
    }
}

impl VendorGemm for CudaVendorGemm {
    fn execute_device(
        &self,
        plan: &FastmmPlan,
        a: &[f32],
        b_nt: &[f32],
        d: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<bool, String> {
        if plan.levels.is_empty() {
            return Ok(false);
        }
        if plan.shape != (m, k, n) {
            return Err("FastMM native plan shape mismatch".into());
        }
        self.execute_native_plan(plan, a, b_nt, d)?;
        Ok(true)
    }

    fn gemm_nt(
        &self,
        a: &[f32],
        b_nt: &[f32],
        d: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        _stream: usize,
    ) -> Result<(), String> {
        self.execute_fp32_leaf(a, b_nt, d, m, k, n)
    }
}

/// CuBLAS/DeepGEMM descriptors remain HeapFree outside the GPU host used for
/// this feature calibration. GPU validation must rebuild the shim with the
/// strict-FP32 and transform symbols before enabling dispatch.
pub fn availability_error() -> &'static str {
    "FastMM requires a calibrated GPU, strict-FP32 shim, and measured transform timings"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::fastmm::error_model::{ErrorModel, MeasuredPrefixError};
    use crate::perf::fastmm::plan::{FastmmPlanLevel, LeafPlan};
    use crate::perf::fastmm::planner::PlanCalibration;
    use crate::perf::fastmm::scheme::{all_schemes, verify_all_scheme_tensor_identities};

    fn shims_ready() -> bool {
        crate::device::cuda::ffi::cuda_available()
            && std::env::var("DRAGHAENGINE_CUDA_SHIM_DIR").is_ok()
            && shim().is_ok()
    }

    fn rel_l2(actual: &[f32], reference: &[f32]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&a, &r) in actual.iter().zip(reference) {
            num += (f64::from(a) - f64::from(r)).powi(2);
            den += f64::from(r).powi(2);
        }
        (num / den.max(1e-30)).sqrt()
    }

    fn deterministic_inputs(count: usize, mut seed: u64) -> Vec<f32> {
        (0..count)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 32) as i32 % 201 - 100) as f32 / 100.0
            })
            .collect()
    }

    #[test]
    fn fastmm_scheme_identities_and_d48_exclusion() {
        verify_all_scheme_tensor_identities().expect("bundled scheme tensor identities");
        assert!(try_scheme(SchemeId::D48).is_none());
        assert_eq!(
            all_schemes(),
            &[SchemeId::Sw, SchemeId::R336, SchemeId::R363, SchemeId::R633]
        );
    }

    #[test]
    fn gpu_fastmm_scheme_identities_and_fp32_parity() {
        if !shims_ready() {
            return;
        }
        verify_all_scheme_tensor_identities().expect("scheme tensor identities");
        let backend =
            CudaVendorGemm::new(0, CudaCachingAllocator::new(0), 7).expect("create CudaVendorGemm");
        backend.set_max_workspace_bytes(256 << 20);

        let shape = (36, 36, 36);
        let a = deterministic_inputs(shape.0 * shape.1, 0x1234_5678);
        let b_nt = deterministic_inputs(shape.2 * shape.1, 0x8765_4321);
        let mut leaf = vec![0.0f32; shape.0 * shape.2];
        backend
            .execute_fp32_leaf(&a, &b_nt, &mut leaf, shape.0, shape.1, shape.2)
            .expect("execute_fp32_leaf");

        let mut f64_ref = vec![0.0f32; shape.0 * shape.2];
        for i in 0..shape.0 {
            for j in 0..shape.2 {
                let acc: f64 = (0..shape.1)
                    .map(|p| f64::from(a[i * shape.1 + p]) * f64::from(b_nt[j * shape.1 + p]))
                    .sum();
                f64_ref[i * shape.2 + j] = acc as f32;
            }
        }
        assert!(rel_l2(&leaf, &f64_ref) < 1e-5, "true-FP32 leaf parity");

        let prefixes: Vec<Vec<SchemeId>> = vec![
            vec![SchemeId::Sw],
            vec![SchemeId::R336],
            vec![SchemeId::R363],
            vec![SchemeId::R633],
            vec![SchemeId::Sw, SchemeId::Sw],
        ];
        for levels in prefixes {
            let plan = FastmmPlan {
                levels: levels
                    .iter()
                    .map(|&scheme| FastmmPlanLevel {
                        scheme,
                        pass_threads: 1,
                    })
                    .collect(),
                leaf: Some(LeafPlan::Vendor { streams: 6 }),
                shape,
                workspace_bytes: 256 << 20,
                ..Default::default()
            };
            let mut out = vec![0.0f32; shape.0 * shape.2];
            backend
                .execute_native_plan(&plan, &a, &b_nt, &mut out)
                .unwrap_or_else(|e| panic!("native plan {levels:?} failed: {e}"));
            let err = rel_l2(&out, &leaf);
            assert!(
                err < 5e-5,
                "FastMM {levels:?} vs FP32 cuBLASLt rel_l2={err} exceeded 5e-5"
            );
        }
    }

    #[test]
    fn gpu_fastmm_odd_shapes_fallback_and_default_path() {
        if !shims_ready() {
            return;
        }
        let backend =
            CudaVendorGemm::new(0, CudaCachingAllocator::new(0), 7).expect("create CudaVendorGemm");
        let odd_shape = (7, 13, 11);
        let a = deterministic_inputs(odd_shape.0 * odd_shape.1, 0xaaaa_1111);
        let b_nt = deterministic_inputs(odd_shape.2 * odd_shape.1, 0xbbbb_2222);

        // Native FastMM rejects non-divisible shapes instead of silently padding.
        let bad_plan = FastmmPlan {
            levels: vec![FastmmPlanLevel {
                scheme: SchemeId::Sw,
                pass_threads: 1,
            }],
            leaf: Some(LeafPlan::Vendor { streams: 6 }),
            shape: odd_shape,
            ..Default::default()
        };
        let mut out = vec![0.0f32; odd_shape.0 * odd_shape.2];
        assert!(backend
            .execute_native_plan(&bad_plan, &a, &b_nt, &mut out)
            .is_err());

        // Planner falls back to leaf-only on odd shapes.
        let mut calib = PlanCalibration {
            id: 42,
            fp32_leaf: true,
            memory_bandwidth_bytes_s: 500e9,
            classical_c: 0.5,
            error_model: ErrorModel {
                c: 0.5,
                beta: 0.1,
                pi: [0.1; 5],
            },
            ..Default::default()
        };
        calib
            .leaf_seconds
            .insert(PlanCalibration::leaf_key(7, 13, 11, 1), 1e-4);
        let mut planner = FastmmPlanner::new(calib);
        let planned = planner.plan(7, 13, 11, PlanCaps::default());
        assert!(planned.is_leaf_only());

        // True-FP32 leaf executes odd shapes accurately.
        backend
            .execute_fp32_leaf(&a, &b_nt, &mut out, odd_shape.0, odd_shape.1, odd_shape.2)
            .expect("odd-shape FP32 leaf");
        let mut expected = vec![0.0f32; odd_shape.0 * odd_shape.2];
        for i in 0..odd_shape.0 {
            for j in 0..odd_shape.2 {
                expected[i * odd_shape.2 + j] = (0..odd_shape.1)
                    .map(|p| a[i * odd_shape.1 + p] * b_nt[j * odd_shape.1 + p])
                    .sum();
            }
        }
        assert!(rel_l2(&out, &expected) < 1e-5);

        // Default BF16 CudaCompute path remains intact when FastMM is not active.
        use crate::device::{ComputeBackend, DeviceTensor};
        let gpu = crate::device::cuda::compute::CudaCompute::new(0);
        let t_a = DeviceTensor::new(vec![odd_shape.0, odd_shape.1], a).unwrap();
        let t_b = DeviceTensor::new(vec![odd_shape.2, odd_shape.1], b_nt).unwrap();
        let t_out = gpu
            .matmul_nt(&t_a, &t_b)
            .expect("default BF16 matmul_nt on odd shape");
        assert!(rel_l2(&t_out.data, &expected) < 2e-2);
    }

    #[test]
    fn gpu_fastmm_stale_calibration_rejected() {
        if !shims_ready() {
            return;
        }
        let valid_key = current_calibration_key(0).expect("query GPU calibration key");
        let schemes = all_schemes().to_vec();
        let mut calib = FastmmCalibration {
            schema_version: FastmmCalibration::SCHEMA_VERSION,
            key: valid_key.clone(),
            plan: PlanCalibration {
                id: valid_key.scheme_crc,
                fp32_leaf: true,
                memory_bandwidth_bytes_s: 500e9,
                classical_c: 0.5,
                error_model: ErrorModel {
                    c: 0.5,
                    beta: 0.1,
                    pi: [0.1; 5],
                },
                ..Default::default()
            },
            error: ErrorModel {
                c: 0.5,
                beta: 0.1,
                pi: [0.1; 5],
            },
            prefix_errors: vec![MeasuredPrefixError {
                levels: vec![SchemeId::Sw],
                shape: (12, 12, 12),
                growth: 1.0,
                classical_c: 0.5,
            }],
            gpu_verified_schemes: schemes,
            created_by: "test".into(),
        };
        calib
            .plan
            .leaf_seconds
            .insert(PlanCalibration::leaf_key(12, 12, 12, 1), 1e-4);

        let dir = std::env::temp_dir();
        let write_and_load =
            |name: &str, c: &FastmmCalibration| -> Result<FastmmCalibration, String> {
                let p = dir.join(format!(
                    "dragha_engine_fastmm_test_{name}_{}.json",
                    std::process::id()
                ));
                std::fs::write(&p, c.to_json().unwrap()).unwrap();
                let res = load_calibration(0, &p);
                let _ = std::fs::remove_file(&p);
                res
            };

        assert!(write_and_load("valid", &calib).is_ok());

        let mut bad_crc = calib.clone();
        bad_crc.key.scheme_crc ^= 1;
        assert!(write_and_load("bad_crc", &bad_crc).is_err());

        let mut bad_rev = calib.clone();
        bad_rev.key.kernel_revision += 1;
        assert!(write_and_load("bad_rev", &bad_rev).is_err());

        let mut bad_machine = calib.clone();
        bad_machine.key.machine = "stale-gpu:sm00".into();
        assert!(write_and_load("bad_machine", &bad_machine).is_err());

        let mut non_fp32 = calib.clone();
        non_fp32.plan.fp32_leaf = false;
        assert!(write_and_load("non_fp32", &non_fp32).is_err());

        let mut zero_time = calib.clone();
        zero_time
            .plan
            .leaf_seconds
            .insert(PlanCalibration::leaf_key(12, 12, 12, 1), 0.0);
        assert!(write_and_load("zero_time", &zero_time).is_err());
    }

    #[test]
    fn gpu_fastmm_workspace_limits_enforced() {
        if !shims_ready() {
            return;
        }
        let backend =
            CudaVendorGemm::new(0, CudaCachingAllocator::new(0), 7).expect("create CudaVendorGemm");
        let shape = (24, 24, 24);
        let a = deterministic_inputs(shape.0 * shape.1, 0x9999);
        let b_nt = deterministic_inputs(shape.2 * shape.1, 0x8888);
        let plan = FastmmPlan {
            levels: vec![FastmmPlanLevel {
                scheme: SchemeId::Sw,
                pass_threads: 1,
            }],
            leaf: Some(LeafPlan::Vendor { streams: 6 }),
            shape,
            ..Default::default()
        };
        let mut out = vec![0.0f32; shape.0 * shape.2];

        // Cap below required retained workspace (result + 7*12*12*3 = 3024 + 576 floats = 14400 bytes).
        backend.set_max_workspace_bytes(4096);
        let err = backend
            .execute_native_plan(&plan, &a, &b_nt, &mut out)
            .expect_err("workspace cap must reject oversized native plan");
        assert!(err.contains("cap"), "unexpected workspace error: {err}");

        // Raising workspace cap above required bytes succeeds cleanly.
        backend.set_max_workspace_bytes(1 << 20);
        backend
            .execute_native_plan(&plan, &a, &b_nt, &mut out)
            .expect("native plan within workspace cap");

        // Planner also respects max_workspace_bytes.
        let mut calib = PlanCalibration {
            id: 7,
            fp32_leaf: true,
            memory_bandwidth_bytes_s: 500e9,
            classical_c: 0.5,
            error_model: ErrorModel {
                c: 0.5,
                beta: 0.0,
                pi: [0.0; 5],
            },
            ..Default::default()
        };
        calib
            .leaf_seconds
            .insert(PlanCalibration::leaf_key(24, 24, 24, 1), 1.0);
        calib
            .pass_seconds
            .insert(PlanCalibration::pass_key(SchemeId::Sw, 24, 24, 24, 1), 0.1);
        calib.product_seconds.insert(
            PlanCalibration::product_key(SchemeId::Sw, 12, 12, 12, 1),
            0.05,
        );
        let mut planner = FastmmPlanner::new(calib);
        let tight = planner.plan(
            24,
            24,
            24,
            PlanCaps {
                max_workspace_bytes: 4096,
                max_error_growth: 2.0,
                ..PlanCaps::default()
            },
        );
        assert!(tight.is_leaf_only());
        let ample = planner.plan(
            24,
            24,
            24,
            PlanCaps {
                max_workspace_bytes: 1 << 20,
                max_error_growth: 2.0,
                ..PlanCaps::default()
            },
        );
        assert!(!ample.is_leaf_only());
    }

    #[test]
    fn gpu_fastmm_prescaling_hostile_and_uniform() {
        if !shims_ready() {
            return;
        }
        let backend =
            CudaVendorGemm::new(0, CudaCachingAllocator::new(0), 7).expect("create CudaVendorGemm");
        backend.set_max_workspace_bytes(64 << 20);

        let shape = (12, 12, 12);
        let (m, k, n) = shape;
        // 1. Uniform inputs must skip prescaling.
        let u_a = vec![1.25f32; m * k];
        let u_b = vec![0.75f32; n * k];
        let (u_row, u_col) = compute_outer_factors(&u_a, &u_b, m, k, n).unwrap();
        assert!(!should_apply(&PrescaleFactors {
            row: u_row,
            col: u_col,
            inner: Vec::new(),
        }));

        // 2. Badly scaled inputs: row 0..6 of A and col 0..6 of B are huge (2^20) while
        //    remaining blocks are tiny (2^-20), causing severe cancellation in unprescaled Strassen
        //    when computing small output blocks.
        let mut h_a = deterministic_inputs(m * k, 0x5555_aaaa);
        let mut h_b = deterministic_inputs(n * k, 0xaaaa_5555);
        for i in 0..m {
            let scale = if i < m / 2 {
                2.0f32.powi(20)
            } else {
                2.0f32.powi(-20)
            };
            for p in 0..k {
                h_a[i * k + p] *= scale;
            }
        }
        for j in 0..n {
            let scale = if j < n / 2 {
                2.0f32.powi(20)
            } else {
                2.0f32.powi(-20)
            };
            for p in 0..k {
                h_b[j * k + p] *= scale;
            }
        }
        let (row, col) = compute_outer_factors(&h_a, &h_b, m, k, n).unwrap();
        let factors = PrescaleFactors {
            row,
            col,
            inner: Vec::new(),
        };
        assert!(should_apply(&factors));

        let mut leaf = vec![0.0f32; m * n];
        backend
            .execute_fp32_leaf(&h_a, &h_b, &mut leaf, m, k, n)
            .expect("hostile FP32 leaf");

        let plan = FastmmPlan {
            levels: vec![FastmmPlanLevel {
                scheme: SchemeId::Sw,
                pass_threads: 1,
            }],
            leaf: Some(LeafPlan::Vendor { streams: 6 }),
            shape,
            ..Default::default()
        };
        let mut unprescaled = vec![0.0f32; m * n];
        backend
            .execute_native_plan(&plan, &h_a, &h_b, &mut unprescaled)
            .expect("unprescaled FastMM");
        let mut prescaled = vec![0.0f32; m * n];
        backend
            .execute_native_plan_with_prescale(&plan, &h_a, &h_b, &mut prescaled, Some(&factors))
            .expect("prescaled FastMM");

        // Compare per-element relative error in the tiny bottom-right quadrant (rows m/2..m, cols n/2..n).
        let mut max_unprescaled_err = 0.0f64;
        let mut max_prescaled_err = 0.0f64;
        for i in (m / 2)..m {
            for j in (n / 2)..n {
                let r = f64::from(leaf[i * n + j]).abs().max(1e-30);
                max_unprescaled_err = max_unprescaled_err.max(
                    (f64::from(unprescaled[i * n + j]) - f64::from(leaf[i * n + j])).abs() / r,
                );
                max_prescaled_err = max_prescaled_err
                    .max((f64::from(prescaled[i * n + j]) - f64::from(leaf[i * n + j])).abs() / r);
            }
        }
        assert!(
            max_prescaled_err < 1e-4,
            "prescaled bottom-right quadrant error {max_prescaled_err} too high (unprescaled={max_unprescaled_err})"
        );
        assert!(
            max_prescaled_err < max_unprescaled_err * 0.01,
            "prescaling did not dramatically improve hostile small quadrant: prescaled={max_prescaled_err}, unprescaled={max_unprescaled_err}"
        );
    }
}
