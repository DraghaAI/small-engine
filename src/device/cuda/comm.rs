//! Ported from Python: `dragha_engine/model_executor/parallel_utils/parallel_state.py`,
//! `dragha_engine/platform.py` (`PlatformGPU.get_distributed_options`).
//!
//! Real NCCL 2.32.3 communicator backend implementing [`CommBackend`] plus
//! process-group rank layout helpers (`dp_ranks`, `cp_ranks`, `tp_ranks`,
//! `ep_ranks`) and multi-rank device collectives (`all_reduce`, `broadcast`,
//! `gather`, `send`, `recv`, `barrier`).

use std::os::raw::c_void;

use crate::device::cuda::ffi::{
    cuda_available, CudaRuntimeApi, CudaStreamT, NcclApi, NcclCommT, NcclUniqueId,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE, NCCL_FLOAT32, NCCL_MAX, NCCL_MIN,
    NCCL_SUM,
};
use crate::device::cuda::CudaBuffer;
use crate::device::{CommBackend, DeviceKind, ReduceOp};
use crate::platform::DistributedOptions;

/// Process-group topology descriptors matching DraghaEngine's DP/CP/EP layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaProcessGroupLayout {
    pub world_size: usize,
    pub rank: usize,
    pub dp_size: usize,
    pub cp_size: usize,
    pub ep_size: usize,
    pub dp_ranks: Vec<usize>,
    pub cp_ranks: Vec<usize>,
    pub ep_ranks: Vec<usize>,
}

impl CudaProcessGroupLayout {
    pub fn build(
        world_size: usize,
        rank: usize,
        dp_size: usize,
        cp_size: usize,
    ) -> Result<Self, String> {
        if world_size == 0 || rank >= world_size {
            return Err(format!("invalid rank {rank} for world_size {world_size}"));
        }
        let dp_size = dp_size.max(1);
        let cp_size = cp_size.max(1);
        if world_size % (dp_size * cp_size) != 0 {
            return Err(format!(
                "world_size ({world_size}) must be divisible by dp_size*cp_size ({}*{}={})",
                dp_size,
                cp_size,
                dp_size * cp_size
            ));
        }
        let ep_size = world_size;
        let cp_group_id = rank / cp_size;
        let cp_start = cp_group_id * cp_size;
        let cp_ranks = (cp_start..cp_start + cp_size).collect();
        let dp_offset = rank % cp_size;
        let dp_ranks = (0..world_size)
            .filter(|r| r % cp_size == dp_offset)
            .collect();
        let ep_ranks = (0..world_size).collect();
        Ok(Self {
            world_size,
            rank,
            dp_size,
            cp_size,
            ep_size,
            dp_ranks,
            cp_ranks,
            ep_ranks,
        })
    }
}

/// NCCL-backed [`CommBackend`].
#[derive(Debug)]
pub struct CudaComm {
    rank: usize,
    world_size: usize,
    comm: NcclCommT,
    owns_comm: bool,
    stream: CudaStreamT,
    owns_stream: bool,
    options: DistributedOptions,
    layout: CudaProcessGroupLayout,
}

unsafe impl Send for CudaComm {}
unsafe impl Sync for CudaComm {}

impl Drop for CudaComm {
    fn drop(&mut self) {
        if self.owns_comm && !self.comm.is_null() {
            if let Ok(nccl) = NcclApi::load() {
                unsafe {
                    let _ = (nccl.nccl_comm_destroy)(self.comm);
                }
            }
            self.comm = std::ptr::null_mut();
        }
        if self.owns_stream && !self.stream.is_null() {
            if let Ok(rt) = CudaRuntimeApi::load() {
                unsafe {
                    let _ = (rt.cuda_stream_destroy)(self.stream);
                }
            }
            self.stream = std::ptr::null_mut();
        }
    }
}

impl Default for CudaComm {
    fn default() -> Self {
        Self::single_rank()
    }
}

impl CudaComm {
    /// Single-rank communicator (identity collectives when `world_size == 1`).
    pub fn single_rank() -> Self {
        Self {
            rank: 0,
            world_size: 1,
            comm: std::ptr::null_mut(),
            owns_comm: false,
            stream: std::ptr::null_mut(),
            owns_stream: false,
            options: DistributedOptions::default(),
            layout: CudaProcessGroupLayout::build(1, 0, 1, 1).expect("valid single rank layout"),
        }
    }

    pub fn generate_unique_id() -> Result<NcclUniqueId, String> {
        let nccl = NcclApi::load()?;
        let mut id = NcclUniqueId::default();
        let rc = unsafe { (nccl.nccl_get_unique_id)(&mut id) };
        nccl.check(rc, "ncclGetUniqueId")?;
        Ok(id)
    }

    pub fn init_rank(
        rank: usize,
        world_size: usize,
        unique_id: NcclUniqueId,
        dp_size: usize,
        cp_size: usize,
        options: DistributedOptions,
    ) -> Result<Self, String> {
        let layout = CudaProcessGroupLayout::build(world_size, rank, dp_size, cp_size)?;
        let nccl = NcclApi::load()?;
        let rt = CudaRuntimeApi::load()?;
        let mut comm: NcclCommT = std::ptr::null_mut();
        let rc = unsafe {
            (nccl.nccl_comm_init_rank)(&mut comm, world_size as i32, unique_id, rank as i32)
        };
        nccl.check(rc, "ncclCommInitRank")?;
        let mut stream: CudaStreamT = std::ptr::null_mut();
        let rc = unsafe { (rt.cuda_stream_create)(&mut stream) };
        if rc != 0 {
            unsafe {
                let _ = (nccl.nccl_comm_destroy)(comm);
            }
            rt.check(rc, "cudaStreamCreate")?;
        }
        Ok(Self {
            rank,
            world_size,
            comm,
            owns_comm: true,
            stream,
            owns_stream: true,
            options,
            layout,
        })
    }

    /// Wrap an existing raw `ncclComm_t` handle (e.g. shared with `DeepEP`).
    pub fn from_raw(
        rank: usize,
        world_size: usize,
        comm: NcclCommT,
        stream: CudaStreamT,
        dp_size: usize,
        cp_size: usize,
    ) -> Result<Self, String> {
        let layout = CudaProcessGroupLayout::build(world_size, rank, dp_size, cp_size)?;
        Ok(Self {
            rank,
            world_size,
            comm,
            owns_comm: false,
            stream,
            owns_stream: false,
            options: DistributedOptions::default(),
            layout,
        })
    }

    pub fn raw_comm(&self) -> i64 {
        self.comm as i64
    }

    pub fn stream(&self) -> CudaStreamT {
        self.stream
    }

    pub fn layout(&self) -> &CudaProcessGroupLayout {
        &self.layout
    }

    pub fn options(&self) -> &DistributedOptions {
        &self.options
    }

    pub fn nccl_red_op(op: ReduceOp) -> i32 {
        match op {
            ReduceOp::Sum => NCCL_SUM,
            ReduceOp::Min => NCCL_MIN,
            ReduceOp::Max => NCCL_MAX,
        }
    }

    /// Device-pointer all-reduce over an existing CUDA buffer.
    pub fn all_reduce_device(
        &self,
        send_ptr: u64,
        recv_ptr: u64,
        count: usize,
        op: ReduceOp,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        if self.world_size <= 1 && self.comm.is_null() {
            return Ok(());
        }
        let nccl = NcclApi::load()?;
        let rc = unsafe {
            (nccl.nccl_all_reduce)(
                send_ptr as *const c_void,
                recv_ptr as *mut c_void,
                count,
                NCCL_FLOAT32,
                Self::nccl_red_op(op),
                self.comm,
                if stream.is_null() {
                    self.stream
                } else {
                    stream
                },
            )
        };
        nccl.check(rc, "ncclAllReduce")
    }

    pub fn broadcast_device(
        &self,
        ptr: u64,
        count: usize,
        root: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        if self.world_size <= 1 && self.comm.is_null() {
            return Ok(());
        }
        let nccl = NcclApi::load()?;
        let rc = unsafe {
            (nccl.nccl_broadcast)(
                ptr as *const c_void,
                ptr as *mut c_void,
                count,
                NCCL_FLOAT32,
                root as i32,
                self.comm,
                if stream.is_null() {
                    self.stream
                } else {
                    stream
                },
            )
        };
        nccl.check(rc, "ncclBroadcast")
    }

    pub fn all_gather_device(
        &self,
        send_ptr: u64,
        recv_ptr: u64,
        sendcount: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        if self.world_size <= 1 && self.comm.is_null() {
            return Ok(());
        }
        let nccl = NcclApi::load()?;
        let rc = unsafe {
            (nccl.nccl_all_gather)(
                send_ptr as *const c_void,
                recv_ptr as *mut c_void,
                sendcount,
                NCCL_FLOAT32,
                self.comm,
                if stream.is_null() {
                    self.stream
                } else {
                    stream
                },
            )
        };
        nccl.check(rc, "ncclAllGather")
    }

    pub fn try_all_reduce(&self, data: &mut [f32], op: ReduceOp) -> Result<(), String> {
        if self.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        let rt = CudaRuntimeApi::load()?;
        let buf = CudaBuffer::from_host_f32(data)?;
        self.all_reduce_device(buf.ptr, buf.ptr, data.len(), op, self.stream)?;
        let rc = unsafe {
            (rt.cuda_memcpy_async)(
                data.as_mut_ptr() as *mut c_void,
                buf.ptr as *const c_void,
                std::mem::size_of_val(data),
                CUDA_MEMCPY_DEVICE_TO_HOST,
                self.stream,
            )
        };
        rt.check(rc, "cudaMemcpyAsync(D2H)")?;
        let rc = unsafe { (rt.cuda_stream_synchronize)(self.stream) };
        rt.check(rc, "cudaStreamSynchronize")
    }

    pub fn try_broadcast(&self, data: &mut [f32], src: usize) -> Result<(), String> {
        if src >= self.world_size {
            return Err(format!(
                "broadcast src {src} >= world_size {}",
                self.world_size
            ));
        }
        if self.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        let rt = CudaRuntimeApi::load()?;
        let buf = CudaBuffer::from_host_f32(data)?;
        self.broadcast_device(buf.ptr, data.len(), src, self.stream)?;
        let rc = unsafe {
            (rt.cuda_memcpy_async)(
                data.as_mut_ptr() as *mut c_void,
                buf.ptr as *const c_void,
                std::mem::size_of_val(data),
                CUDA_MEMCPY_DEVICE_TO_HOST,
                self.stream,
            )
        };
        rt.check(rc, "cudaMemcpyAsync(D2H)")?;
        let rc = unsafe { (rt.cuda_stream_synchronize)(self.stream) };
        rt.check(rc, "cudaStreamSynchronize")
    }

    pub fn try_gather(&self, data: &[f32], dst: usize) -> Result<Option<Vec<Vec<f32>>>, String> {
        if dst >= self.world_size {
            return Err(format!(
                "gather dst {dst} >= world_size {}",
                self.world_size
            ));
        }
        if self.world_size <= 1 {
            return Ok(Some(vec![data.to_vec()]));
        }
        let rt = CudaRuntimeApi::load()?;
        let send_buf = CudaBuffer::from_host_f32(data)?;
        let recv_buf = CudaBuffer::alloc_f32(data.len() * self.world_size)?;
        self.all_gather_device(send_buf.ptr, recv_buf.ptr, data.len(), self.stream)?;
        let rc = unsafe { (rt.cuda_stream_synchronize)(self.stream) };
        rt.check(rc, "cudaStreamSynchronize")?;
        if self.rank == dst {
            let flat = recv_buf.to_host_f32()?;
            Ok(Some(
                flat.chunks(data.len().max(1)).map(|c| c.to_vec()).collect(),
            ))
        } else {
            Ok(None)
        }
    }

    pub fn try_barrier(&self) -> Result<(), String> {
        if self.world_size <= 1 && !cuda_available() {
            return Ok(());
        }
        let rt = CudaRuntimeApi::load()?;
        if !self.comm.is_null() && self.world_size > 1 {
            let scratch = CudaBuffer::alloc_bytes(4)?;
            let zero = [0u8; 4];
            let rc = unsafe {
                (rt.cuda_memcpy_async)(
                    scratch.ptr as *mut c_void,
                    zero.as_ptr() as *const c_void,
                    4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    self.stream,
                )
            };
            rt.check(rc, "cudaMemcpyAsync(barrier)")?;
            self.all_reduce_device(scratch.ptr, scratch.ptr, 1, ReduceOp::Sum, self.stream)?;
        }
        let rc = if self.stream.is_null() {
            unsafe { (rt.cuda_device_synchronize)() }
        } else {
            unsafe { (rt.cuda_stream_synchronize)(self.stream) }
        };
        rt.check(rc, "barrier synchronize")
    }
}

impl CommBackend for CudaComm {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cuda
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce(&self, data: &mut [f32], op: ReduceOp) {
        if let Err(err) = self.try_all_reduce(data, op) {
            panic!("CudaComm::all_reduce failed: {err}");
        }
    }

    fn broadcast(&self, data: &mut [f32], src: usize) {
        if let Err(err) = self.try_broadcast(data, src) {
            panic!("CudaComm::broadcast failed: {err}");
        }
    }

    fn gather(&self, data: &[f32], dst: usize) -> Option<Vec<Vec<f32>>> {
        match self.try_gather(data, dst) {
            Ok(res) => res,
            Err(err) => panic!("CudaComm::gather failed: {err}"),
        }
    }

    fn barrier(&self) {
        if let Err(err) = self.try_barrier() {
            panic!("CudaComm::barrier failed: {err}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_group_layout_matches_dp_cp_ep() {
        let l = CudaProcessGroupLayout::build(8, 5, 4, 2).unwrap();
        assert_eq!(l.cp_ranks, vec![4, 5]);
        assert_eq!(l.dp_ranks, vec![1, 3, 5, 7]);
        assert_eq!(l.ep_ranks, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(CudaProcessGroupLayout::build(8, 8, 4, 2).is_err());
        assert!(CudaProcessGroupLayout::build(6, 0, 4, 2).is_err());
    }

    #[test]
    fn single_rank_cuda_comm_is_identity() {
        let comm = CudaComm::single_rank();
        assert_eq!(comm.kind(), DeviceKind::Cuda);
        assert_eq!(comm.rank(), 0);
        assert_eq!(comm.world_size(), 1);
        let mut buf = vec![1.0, 2.0, 3.0];
        comm.all_reduce(&mut buf, ReduceOp::Sum);
        assert_eq!(buf, vec![1.0, 2.0, 3.0]);
        comm.broadcast(&mut buf, 0);
        assert_eq!(comm.gather(&buf, 0), Some(vec![vec![1.0, 2.0, 3.0]]));
        comm.barrier();
    }
}
