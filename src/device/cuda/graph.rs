//! Ported from C++: `csrc/graph_timer/graph_timer_cuda.cpp`, `csrc/graph_timer/graph_timer.hpp`.
//!
//! Real CUDA stream-capture `CudaGraph` implementing [`GraphBackend`] plus
//! [`CudaEventHandle`], [`CudaEventRecordNodeHandle`], and [`CudaGraphHandle`]
//! backed by `libcudart`. When no CUDA runtime is loaded on a CPU-only host,
//! operations surface a descriptive error rather than panicking.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use crate::device::cuda::ffi::{
    cuda_available, CudaErrorT, CudaEventT, CudaGraphExecT, CudaGraphNodeT, CudaGraphT,
    CudaRuntimeApi, CudaStreamT, CUDA_ERROR_NOT_READY, CUDA_EVENT_RECORD_DEFAULT,
    CUDA_EVENT_RECORD_EXTERNAL, CUDA_GRAPH_NODE_TYPE_EVENT_RECORD, CUDA_MEMCPY_DEVICE_TO_HOST,
    CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_STREAM_CAPTURE_MODE_RELAXED, CUDA_SUCCESS,
};
use crate::device::cuda::CudaBuffer;
use crate::device::{DeviceKind, DeviceTensor, GraphBackend, GraphHandle};

/// `dragha_engine::graph_timer::EventHandle` (`csrc/graph_timer/graph_timer_cuda.cpp`).
#[derive(Clone, Debug)]
pub struct CudaEventHandle {
    raw_event: CudaEventT,
    owned: bool,
}

unsafe impl Send for CudaEventHandle {}
unsafe impl Sync for CudaEventHandle {}

impl PartialEq for CudaEventHandle {
    fn eq(&self, other: &Self) -> bool {
        self.raw_event == other.raw_event
    }
}
impl Eq for CudaEventHandle {}

impl Hash for CudaEventHandle {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.raw_event as usize).hash(state);
    }
}

impl Drop for CudaEventHandle {
    fn drop(&mut self) {
        if self.owned && !self.raw_event.is_null() {
            if let Ok(rt) = CudaRuntimeApi::load() {
                unsafe {
                    let _ = (rt.cuda_event_destroy)(self.raw_event);
                }
            }
            self.raw_event = std::ptr::null_mut();
        }
    }
}

impl CudaEventHandle {
    pub fn new() -> Result<Self, String> {
        let rt = CudaRuntimeApi::load()?;
        let mut event: CudaEventT = std::ptr::null_mut();
        let rc = unsafe { (rt.cuda_event_create)(&mut event) };
        rt.check(rc, "cudaEventCreate")?;
        Ok(Self {
            raw_event: event,
            owned: true,
        })
    }

    /// Wrap an existing non-owning CUDA event handle (e.g. from a graph node).
    pub fn from_raw(raw_event: CudaEventT) -> Self {
        Self {
            raw_event,
            owned: false,
        }
    }

    pub fn raw(&self) -> CudaEventT {
        self.raw_event
    }

    pub fn record(&self, stream: CudaStreamT, capture_external: bool) -> Result<(), String> {
        let rt = CudaRuntimeApi::load()?;
        let flags = if capture_external {
            CUDA_EVENT_RECORD_EXTERNAL
        } else {
            CUDA_EVENT_RECORD_DEFAULT
        };
        let rc = unsafe { (rt.cuda_event_record_with_flags)(self.raw_event, stream, flags) };
        rt.check(rc, "cudaEventRecordWithFlags")
    }

    pub fn synchronize(&self) -> Result<(), String> {
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe { (rt.cuda_event_synchronize)(self.raw_event) };
        rt.check(rc, "cudaEventSynchronize")
    }

    pub fn query(&self) -> Result<bool, String> {
        let rt = CudaRuntimeApi::load()?;
        let rc: CudaErrorT = unsafe { (rt.cuda_event_query)(self.raw_event) };
        if rc == CUDA_ERROR_NOT_READY {
            unsafe {
                let _ = (rt.cuda_get_last_error)();
            }
            return Ok(false);
        }
        rt.check(rc, "cudaEventQuery")?;
        Ok(true)
    }

    pub fn elapsed_time(&self, end_event: &CudaEventHandle) -> Result<f32, String> {
        let rt = CudaRuntimeApi::load()?;
        let mut ms = 0.0f32;
        let rc =
            unsafe { (rt.cuda_event_elapsed_time)(&mut ms, self.raw_event, end_event.raw_event) };
        rt.check(rc, "cudaEventElapsedTime")?;
        Ok(ms)
    }
}

/// `dragha_engine::graph_timer::EventRecordNodeHandle`.
#[derive(Clone, Copy, Debug)]
pub struct CudaEventRecordNodeHandle {
    raw_node: CudaGraphNodeT,
    raw_graph_exec: CudaGraphExecT,
}

unsafe impl Send for CudaEventRecordNodeHandle {}
unsafe impl Sync for CudaEventRecordNodeHandle {}

impl CudaEventRecordNodeHandle {
    pub fn get_event(&self) -> Result<CudaEventHandle, String> {
        let rt = CudaRuntimeApi::load()?;
        let mut event: CudaEventT = std::ptr::null_mut();
        let rc = unsafe { (rt.cuda_graph_event_record_node_get_event)(self.raw_node, &mut event) };
        rt.check(rc, "cudaGraphEventRecordNodeGetEvent")?;
        Ok(CudaEventHandle::from_raw(event))
    }

    pub fn set_event(&self, event: &CudaEventHandle) -> Result<(), String> {
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe {
            (rt.cuda_graph_exec_event_record_node_set_event)(
                self.raw_graph_exec,
                self.raw_node,
                event.raw(),
            )
        };
        rt.check(rc, "cudaGraphExecEventRecordNodeSetEvent")
    }
}

/// `dragha_engine::graph_timer::GraphHandle`.
#[derive(Clone, Copy, Debug)]
pub struct CudaGraphHandle {
    raw_graph: CudaGraphT,
    raw_graph_exec: CudaGraphExecT,
}

unsafe impl Send for CudaGraphHandle {}
unsafe impl Sync for CudaGraphHandle {}

impl PartialEq for CudaGraphHandle {
    fn eq(&self, other: &Self) -> bool {
        self.raw_graph_exec == other.raw_graph_exec
    }
}
impl Eq for CudaGraphHandle {}

impl Hash for CudaGraphHandle {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.raw_graph_exec as usize).hash(state);
    }
}

impl CudaGraphHandle {
    pub fn new(raw_graph: CudaGraphT, raw_graph_exec: CudaGraphExecT) -> Self {
        Self {
            raw_graph,
            raw_graph_exec,
        }
    }

    pub fn get_event_record_nodes(&self) -> Result<Vec<CudaEventRecordNodeHandle>, String> {
        let rt = CudaRuntimeApi::load()?;
        let mut num: usize = 0;
        let rc =
            unsafe { (rt.cuda_graph_get_nodes)(self.raw_graph, std::ptr::null_mut(), &mut num) };
        rt.check(rc, "cudaGraphGetNodes(count)")?;
        let mut raw_nodes = vec![std::ptr::null_mut(); num];
        if num > 0 {
            let rc = unsafe {
                (rt.cuda_graph_get_nodes)(self.raw_graph, raw_nodes.as_mut_ptr(), &mut num)
            };
            rt.check(rc, "cudaGraphGetNodes(list)")?;
        }
        let mut out = Vec::new();
        for raw_node in raw_nodes {
            let mut node_type: i32 = 0;
            let rc = unsafe { (rt.cuda_graph_node_get_type)(raw_node, &mut node_type) };
            rt.check(rc, "cudaGraphNodeGetType")?;
            if node_type == CUDA_GRAPH_NODE_TYPE_EVENT_RECORD {
                out.push(CudaEventRecordNodeHandle {
                    raw_node,
                    raw_graph_exec: self.raw_graph_exec,
                });
            }
        }
        Ok(out)
    }
}

#[derive(Debug)]
struct CapturedGraphEntry {
    name: String,
    graph: CudaGraphT,
    exec: CudaGraphExecT,
}

unsafe impl Send for CapturedGraphEntry {}
unsafe impl Sync for CapturedGraphEntry {}

/// Real CUDA Graph backend implementing [`GraphBackend`].
#[derive(Debug)]
pub struct CudaGraph {
    stream: CudaStreamT,
    owns_stream: bool,
    capturing: bool,
    last_error: Option<String>,
    graphs: HashMap<usize, CapturedGraphEntry>,
    tensors: HashMap<usize, (Vec<usize>, CudaBuffer)>,
    next_graph: usize,
    next_tensor: usize,
}

unsafe impl Send for CudaGraph {}
unsafe impl Sync for CudaGraph {}

impl Default for CudaGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if let Ok(rt) = CudaRuntimeApi::load() {
            for (_, entry) in self.graphs.drain() {
                unsafe {
                    if !entry.exec.is_null() {
                        let _ = (rt.cuda_graph_exec_destroy)(entry.exec);
                    }
                    if !entry.graph.is_null() {
                        let _ = (rt.cuda_graph_destroy)(entry.graph);
                    }
                }
            }
            if self.owns_stream && !self.stream.is_null() {
                unsafe {
                    let _ = (rt.cuda_stream_destroy)(self.stream);
                }
            }
        }
    }
}

impl CudaGraph {
    pub fn new() -> Self {
        Self {
            stream: std::ptr::null_mut(),
            owns_stream: false,
            capturing: false,
            last_error: None,
            graphs: HashMap::new(),
            tensors: HashMap::new(),
            next_graph: 0,
            next_tensor: 0,
        }
    }

    pub fn ensure_stream(&mut self) -> Result<CudaStreamT, String> {
        if !self.stream.is_null() {
            return Ok(self.stream);
        }
        let rt = CudaRuntimeApi::load()?;
        let mut stream: CudaStreamT = std::ptr::null_mut();
        let rc = unsafe { (rt.cuda_stream_create)(&mut stream) };
        rt.check(rc, "cudaStreamCreate")?;
        self.stream = stream;
        self.owns_stream = true;
        Ok(stream)
    }

    pub fn stream(&self) -> CudaStreamT {
        self.stream
    }

    pub fn graph_handle(&self, handle: GraphHandle) -> Option<CudaGraphHandle> {
        self.graphs
            .get(&handle.0)
            .map(|e| CudaGraphHandle::new(e.graph, e.exec))
    }

    pub fn graph_name(&self, handle: GraphHandle) -> Option<&str> {
        self.graphs.get(&handle.0).map(|e| e.name.as_str())
    }

    pub fn tensor_device_ptr(&self, id: usize) -> Option<u64> {
        self.tensors.get(&id).map(|(_, b)| b.ptr)
    }

    pub fn read_tensor(&self, id: usize) -> Result<DeviceTensor, String> {
        let (shape, buf) = self.tensors.get(&id).ok_or("unknown tensor")?;
        let data = buf.to_host_f32()?;
        DeviceTensor::new(shape.clone(), data)
    }

    /// Record a synchronous-equivalent `cudaMemsetAsync` or host-fill inside capture.
    pub fn record_zero_fill(&mut self, tensor: usize) -> Result<(), String> {
        if !self.capturing {
            return Err("not capturing".to_string());
        }
        let rt = CudaRuntimeApi::load()?;
        let (_, buf) = self.tensors.get(&tensor).ok_or("unknown tensor")?;
        let rc = unsafe {
            (rt.cuda_memset_async)(
                buf.ptr as *mut std::os::raw::c_void,
                0,
                buf.byte_len,
                self.stream,
            )
        };
        rt.check(rc, "cudaMemsetAsync")
    }

    pub fn is_hardware_available() -> bool {
        cuda_available()
    }
}

impl GraphBackend for CudaGraph {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cuda
    }

    fn begin_capture(&mut self) {
        self.last_error = None;
        match self.ensure_stream().and_then(|stream| {
            let rt = CudaRuntimeApi::load()?;
            let rc =
                unsafe { (rt.cuda_stream_begin_capture)(stream, CUDA_STREAM_CAPTURE_MODE_RELAXED) };
            rt.check(rc, "cudaStreamBeginCapture")
        }) {
            Ok(()) => {
                self.capturing = true;
            }
            Err(e) => {
                self.capturing = false;
                self.last_error = Some(e);
            }
        }
    }

    fn end_capture(&mut self, name: &str) -> Result<GraphHandle, String> {
        if let Some(err) = self.last_error.take() {
            self.capturing = false;
            return Err(err);
        }
        if !self.capturing {
            return Err("not capturing".to_string());
        }
        self.capturing = false;
        let rt = CudaRuntimeApi::load()?;
        let mut graph: CudaGraphT = std::ptr::null_mut();
        let rc = unsafe { (rt.cuda_stream_end_capture)(self.stream, &mut graph) };
        rt.check(rc, "cudaStreamEndCapture")?;

        let mut exec: CudaGraphExecT = std::ptr::null_mut();
        let rc = unsafe { (rt.cuda_graph_instantiate)(&mut exec, graph, 0) };
        if rc != CUDA_SUCCESS {
            unsafe {
                let _ = (rt.cuda_graph_destroy)(graph);
            }
            rt.check(rc, "cudaGraphInstantiate")?;
        }
        let id = self.next_graph;
        self.next_graph += 1;
        self.graphs.insert(
            id,
            CapturedGraphEntry {
                name: name.to_string(),
                graph,
                exec,
            },
        );
        Ok(GraphHandle(id))
    }

    fn is_capturing(&self) -> bool {
        self.capturing
    }

    fn register_tensor(&mut self, tensor: DeviceTensor) -> usize {
        let id = self.next_tensor;
        self.next_tensor += 1;
        if let Ok(buf) = CudaBuffer::from_host_f32(&tensor.data) {
            self.tensors.insert(id, (tensor.shape, buf));
        } else {
            // Host fallback buffer record on CPU-only test environments without a driver.
            self.tensors.insert(
                id,
                (
                    tensor.shape,
                    CudaBuffer::unallocated_placeholder(tensor.data.len() * 4),
                ),
            );
        }
        id
    }

    fn replay(&mut self, handle: GraphHandle) -> Result<(), String> {
        let entry = self.graphs.get(&handle.0).ok_or("unknown graph")?;
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe { (rt.cuda_graph_launch)(entry.exec, self.stream) };
        rt.check(rc, "cudaGraphLaunch")
    }

    fn destroy(&mut self, handle: GraphHandle) {
        if let Some(entry) = self.graphs.remove(&handle.0) {
            if let Ok(rt) = CudaRuntimeApi::load() {
                unsafe {
                    if !entry.exec.is_null() {
                        let _ = (rt.cuda_graph_exec_destroy)(entry.exec);
                    }
                    if !entry.graph.is_null() {
                        let _ = (rt.cuda_graph_destroy)(entry.graph);
                    }
                }
            }
        }
    }
}

/// Helper for H2D/D2H staging on a stream (used by CUDA graph capture/replay).
pub fn copy_host_to_device_async(
    dst_ptr: u64,
    src: &[f32],
    stream: CudaStreamT,
) -> Result<(), String> {
    let rt = CudaRuntimeApi::load()?;
    let bytes = std::mem::size_of_val(src);
    let rc = unsafe {
        (rt.cuda_memcpy_async)(
            dst_ptr as *mut std::os::raw::c_void,
            src.as_ptr() as *const std::os::raw::c_void,
            bytes,
            CUDA_MEMCPY_HOST_TO_DEVICE,
            stream,
        )
    };
    rt.check(rc, "cudaMemcpyAsync(H2D)")
}

pub fn copy_device_to_host_async(
    dst: &mut [f32],
    src_ptr: u64,
    stream: CudaStreamT,
) -> Result<(), String> {
    let rt = CudaRuntimeApi::load()?;
    let bytes = std::mem::size_of_val(dst);
    let rc = unsafe {
        (rt.cuda_memcpy_async)(
            dst.as_mut_ptr() as *mut std::os::raw::c_void,
            src_ptr as *const std::os::raw::c_void,
            bytes,
            CUDA_MEMCPY_DEVICE_TO_HOST,
            stream,
        )
    };
    rt.check(rc, "cudaMemcpyAsync(D2H)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_graph_reports_clean_error_without_hardware() {
        let mut g = CudaGraph::new();
        assert_eq!(g.kind(), DeviceKind::Cuda);
        assert!(!g.is_capturing());
        if !CudaGraph::is_hardware_available() {
            g.begin_capture();
            let err = g.end_capture("test").unwrap_err();
            assert!(err.contains("Cuda backend requires"), "{err}");
            assert!(g.replay(GraphHandle(0)).is_err());
        }
    }
}
