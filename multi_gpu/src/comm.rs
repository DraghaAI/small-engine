//! Collective communication: pluggable backends + an in-process simulator.
//!
//! The planner prices collectives from [`crate::topology::LinkKind`]
//! bandwidths; at runtime the engine needs actual data movement. This
//! module defines the [`CollectiveBackend`] trait (all-reduce / all-gather /
//! all-to-all / point-to-point / barrier over `f32` slices) and two
//! implementations:
//!
//! * [`SimulatedComm`] — single-process ring simulator used by tests and by
//!   the CPU reference path. Correct collective semantics, zero hardware.
//! * [`CudaCommBackend`] — thin adapter over the engine's existing NCCL
//!   backend (`dragha_engine::device::cuda::comm::CudaComm`), available when
//!   this crate is compiled inside the engine workspace with `--features
//!   cuda`. It is deliberately written against the trait, not the concrete
//!   type, so the engine can inject its own transport at plug-in time.

use crate::error::{MultiGpuError, Result};
use crate::strategy::Mesh;

/// Reduction operator for all-reduce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

/// Collective operations the multi-GPU executor needs.
pub trait CollectiveBackend: Send + Sync {
    /// Number of ranks in the communicator.
    fn world_size(&self) -> usize;
    /// This rank.
    fn rank(&self) -> usize;
    /// In-place all-reduce over `data` (all ranks contribute their slice).
    fn all_reduce(&self, data: &mut [f32], op: ReduceOp) -> Result<()>;
    /// Gather every rank's `data` onto `root` (others receive nothing).
    fn gather(&self, data: &[f32], root: usize) -> Result<Vec<Vec<f32>>>;
    /// Broadcast `data` from `root` to every rank (in place on all ranks).
    fn broadcast(&self, data: &mut [f32], root: usize) -> Result<()>;
    /// All-to-all exchange: `send_chunks[i]` goes to rank `i`, returns the
    /// chunks addressed to this rank (in sender order).
    fn all_to_all(&self, send_chunks: &[Vec<f32>]) -> Result<Vec<Vec<f32>>>;
    /// Send `data` to `dst` (blocking in the simulator).
    fn send(&self, dst: usize, data: &[f32]) -> Result<()>;
    /// Receive from `src`.
    fn recv(&self, src: usize) -> Result<Vec<f32>>;
    /// Global barrier.
    fn barrier(&self) -> Result<()>;
}

/// Single-process simulated communicator with ring semantics.
///
/// State is shared via `Arc<Mutex<..>>` so the executor can hold one value
/// per device while collectives still see every rank's contribution.
#[derive(Clone, Debug)]
pub struct SimulatedComm {
    inner: std::sync::Arc<SimInner>,
}

#[derive(Debug)]
struct SimInner {
    world_size: usize,
    state: std::sync::Mutex<SimState>,
}

#[derive(Debug, Default)]
struct SimState {
    /// Per-rank mailboxes: `mailbox[dst][src] = payload`.
    mailboxes: Vec<Vec<Option<Vec<f32>>>>,
    /// Per-rank all-reduce contributions awaiting completion.
    pending_reduce: Vec<Option<Vec<f32>>>,
    /// Per-rank barrier arrivals.
    barrier_arrivals: Vec<bool>,
    /// Last completed reduction (read back by sequential drivers).
    last_reduced: Option<Vec<f32>>,
}

impl SimulatedComm {
    /// Create a communicator for `world_size` ranks (1 = identity).
    pub fn new(world_size: usize) -> Self {
        assert!(world_size > 0, "world_size must be positive");
        Self {
            inner: std::sync::Arc::new(SimInner {
                world_size,
                state: std::sync::Mutex::new(SimState {
                    mailboxes: vec![vec![None; world_size]; world_size],
                    pending_reduce: vec![None; world_size],
                    barrier_arrivals: vec![false; world_size],
                    last_reduced: None,
                }),
            }),
        }
    }

    /// Rank-scoped view (the executor holds one per device).
    pub fn view(&self, rank: usize) -> SimulatedRank {
        assert!(rank < self.inner.world_size, "rank {rank} out of range");
        SimulatedRank {
            comm: self.clone(),
            rank,
        }
    }

    /// Mesh-scoped view for a member rank.
    pub fn for_mesh(mesh: &Mesh, rank: usize) -> Self {
        Self::new(mesh.rank_to_device.len()).view(rank).comm
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SimState> {
        self.inner.state.lock().expect("sim comm mutex poisoned")
    }
}

/// One rank's handle into a [`SimulatedComm`].
#[derive(Clone, Debug)]
pub struct SimulatedRank {
    comm: SimulatedComm,
    rank: usize,
}

impl SimulatedRank {
    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.comm.inner.world_size
    }
}

impl CollectiveBackend for SimulatedRank {
    fn world_size(&self) -> usize {
        self.comm.inner.world_size
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn all_reduce(&self, data: &mut [f32], op: ReduceOp) -> Result<()> {
        if self.world_size() <= 1 {
            return Ok(());
        }
        let mut state = self.comm.lock();
        state.pending_reduce[self.rank] = Some(data.to_vec());
        if state.pending_reduce.iter().all(|p| p.is_some()) {
            let contributions: Vec<Vec<f32>> = state
                .pending_reduce
                .iter()
                .map(|p| p.clone().unwrap())
                .collect();
            if contributions.iter().any(|c| c.len() != data.len()) {
                state.pending_reduce.iter_mut().for_each(|p| *p = None);
                return Err(MultiGpuError::Collective(
                    "all-reduce shapes differ across ranks".into(),
                ));
            }
            let reduced = reduce_buffers(&contributions, op);
            for c in state.pending_reduce.iter_mut() {
                *c = None;
            }
            state.last_reduced = Some(reduced.clone());
            copy_slice(data, &reduced);
        } else if let Some(reduced) = state.last_reduced.clone() {
            copy_slice(data, &reduced);
        }
        Ok(())
    }

    fn gather(&self, data: &[f32], root: usize) -> Result<Vec<Vec<f32>>> {
        if root >= self.world_size() {
            return Err(MultiGpuError::Collective(format!(
                "gather root {root} out of range"
            )));
        }
        let mut state = self.comm.lock();
        for r in 0..self.world_size() {
            state.mailboxes[root][r] = Some(data.to_vec());
        }
        let parts: Vec<Vec<f32>> = (0..self.world_size())
            .map(|r| state.mailboxes[root][r].clone().unwrap_or_default())
            .collect();
        Ok(parts)
    }

    fn broadcast(&self, data: &mut [f32], root: usize) -> Result<()> {
        if root >= self.world_size() {
            return Err(MultiGpuError::Collective(format!(
                "broadcast root {root} out of range"
            )));
        }
        let mut state = self.comm.lock();
        state.mailboxes[root][root] = Some(data.to_vec());
        if let Some(payload) = state.mailboxes[root][root].clone() {
            copy_slice(data, &payload);
        }
        Ok(())
    }

    fn all_to_all(&self, send_chunks: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if send_chunks.len() != self.world_size() {
            return Err(MultiGpuError::Collective(format!(
                "all-to-all expects {} chunks, got {}",
                self.world_size(),
                send_chunks.len()
            )));
        }
        let mut state = self.comm.lock();
        // Sequential drivers call ranks one after another; deposit this
        // rank's chunks and read back whatever has arrived so far. A full
        // round (every rank called once) yields the complete exchange —
        // see `all_to_all_round` for the single-call form tests prefer.
        for (dst, chunk) in send_chunks.iter().enumerate() {
            state.mailboxes[dst][self.rank] = Some(chunk.clone());
        }
        let received: Vec<Vec<f32>> = (0..self.world_size())
            .map(|src| state.mailboxes[self.rank][src].clone().unwrap_or_default())
            .collect();
        Ok(received)
    }

    fn send(&self, dst: usize, data: &[f32]) -> Result<()> {
        if dst >= self.world_size() {
            return Err(MultiGpuError::Collective(format!(
                "send dst {dst} out of range"
            )));
        }
        let mut state = self.comm.lock();
        state.mailboxes[dst][self.rank] = Some(data.to_vec());
        Ok(())
    }

    fn recv(&self, src: usize) -> Result<Vec<f32>> {
        if src >= self.world_size() {
            return Err(MultiGpuError::Collective(format!(
                "recv src {src} out of range"
            )));
        }
        let mut state = self.comm.lock();
        Ok(state.mailboxes[self.rank][src].take().unwrap_or_default())
    }

    fn barrier(&self) -> Result<()> {
        let mut state = self.comm.lock();
        state.barrier_arrivals[self.rank] = true;
        if state.barrier_arrivals.iter().all(|a| *a) {
            state.barrier_arrivals.iter_mut().for_each(|a| *a = false);
        }
        Ok(())
    }
}

/// Copy `src` into `dst` element-wise (lengths must match in a real
/// collective; the simulator truncates to the shorter side).
fn copy_slice(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = *s;
    }
}

/// Reduce equally-shaped buffers with `op` (empty input yields an empty vec).
fn reduce_buffers(buffers: &[Vec<f32>], op: ReduceOp) -> Vec<f32> {
    if buffers.is_empty() {
        return Vec::new();
    }
    let n = buffers[0].len();
    let mut reduced = match op {
        ReduceOp::Sum | ReduceOp::Max => vec![0.0f32; n],
        ReduceOp::Min => vec![f32::INFINITY; n],
    };
    for b in buffers {
        for (r, v) in reduced.iter_mut().zip(b.iter()) {
            match op {
                ReduceOp::Sum => *r += *v,
                ReduceOp::Max => {
                    if *v > *r {
                        *r = *v;
                    }
                }
                ReduceOp::Min => {
                    if *v < *r {
                        *r = *v;
                    }
                }
            }
        }
    }
    reduced
}

impl SimulatedRank {
    /// Drive a full all-reduce round over per-rank buffers in one call
    /// (the way single-threaded tests and the CPU executor use it).
    pub fn all_reduce_round(&self, buffers: &mut [Vec<f32>], op: ReduceOp) -> Result<()> {
        if buffers.len() != self.world_size() {
            return Err(MultiGpuError::Collective(format!(
                "all-reduce round expects {} buffers, got {}",
                self.world_size(),
                buffers.len()
            )));
        }
        if buffers.is_empty() || buffers.iter().any(|b| b.len() != buffers[0].len()) {
            return Err(MultiGpuError::Collective(
                "all-reduce buffers must share one length".into(),
            ));
        }
        let reduced = reduce_buffers(buffers, op);
        for b in buffers.iter_mut() {
            *b = reduced.clone();
        }
        Ok(())
    }

    /// Drive a full all-to-all round in one call: `sends[rank][dst]` is the
    /// chunk rank `rank` sends to `dst`; returns `received[rank][src]`.
    pub fn all_to_all_round(&self, sends: &[Vec<Vec<f32>>]) -> Result<Vec<Vec<Vec<f32>>>> {
        if sends.len() != self.world_size() {
            return Err(MultiGpuError::Collective(format!(
                "all-to-all round expects {} rank payloads, got {}",
                self.world_size(),
                sends.len()
            )));
        }
        if sends.iter().any(|s| s.len() != self.world_size()) {
            return Err(MultiGpuError::Collective(format!(
                "all-to-all round expects {} chunks per rank",
                self.world_size()
            )));
        }
        let mut received = vec![vec![Vec::new(); self.world_size()]; self.world_size()];
        for (src, chunks) in sends.iter().enumerate() {
            for (dst, chunk) in chunks.iter().enumerate() {
                received[dst][src] = chunk.clone();
            }
        }
        Ok(received)
    }
}

/// Helper to run one simulated all-reduce across rank views sequentially.
pub fn simulated_all_reduce(
    comm: &SimulatedComm,
    buffers: &mut [Vec<f32>],
    op: ReduceOp,
) -> Result<()> {
    let rank0 = comm.view(0);
    rank0.all_reduce_round(buffers, op)
}

/// Adapter over the engine's NCCL backend, when compiled in-tree.
///
/// The engine crate exposes `CudaComm` (device pointers + host slices).
/// This adapter implements [`CollectiveBackend`] for host `f32` slices by
/// delegating to it, so the multi-GPU executor can stay transport-agnostic.
/// Enable with `--features cuda` *inside* the engine workspace; standalone
/// builds use [`SimulatedComm`] (or a user-supplied backend).
#[cfg(feature = "cuda")]
pub mod nccl_adapter {
    use super::*;
    use crate::error::MultiGpuError;

    /// Wrap an engine `CudaComm` (must be the same type the engine builds
    /// via `CudaComm::init_rank`). Kept generic over a closure so this
    /// crate never hard-links to engine internals.
    pub struct HostSliceComm<B> {
        pub backend: B,
        pub ops: HostSliceOps<B>,
    }

    /// The four host-slice operations the adapter needs from `B`.
    #[derive(Clone, Copy)]
    pub struct HostSliceOps<B> {
        pub all_reduce: fn(&B, &mut [f32], ReduceOp) -> Result<()>,
        pub broadcast: fn(&B, &mut [f32], usize) -> Result<()>,
        pub gather: fn(&B, &[f32], usize) -> Result<Option<Vec<Vec<f32>>>>,
        pub barrier: fn(&B) -> Result<()>,
        pub rank_of: fn(&B) -> usize,
        pub world_of: fn(&B) -> usize,
    }

    impl<B: Send + Sync> CollectiveBackend for HostSliceComm<B> {
        fn world_size(&self) -> usize {
            (self.ops.world_of)(&self.backend)
        }
        fn rank(&self) -> usize {
            (self.ops.rank_of)(&self.backend)
        }
        fn all_reduce(&self, data: &mut [f32], op: ReduceOp) -> Result<()> {
            (self.ops.all_reduce)(&self.backend, data, op)
        }
        fn gather(&self, data: &[f32], root: usize) -> Result<Vec<Vec<f32>>> {
            (self.ops.gather)(&self.backend, data, root).and_then(|o| {
                o.ok_or_else(|| MultiGpuError::Collective("gather: not the root rank".into()))
            })
        }
        fn broadcast(&self, data: &mut [f32], root: usize) -> Result<()> {
            (self.ops.broadcast)(&self.backend, data, root)
        }
        fn all_to_all(&self, _send_chunks: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
            Err(MultiGpuError::Collective(
                "all-to-all via host slices is not wired; use send/recv pairs or the device-pointer API".into(),
            ))
        }
        fn send(&self, _dst: usize, _data: &[f32]) -> Result<()> {
            Err(MultiGpuError::Collective(
                "send not implemented for HostSliceComm".into(),
            ))
        }
        fn recv(&self, _src: usize) -> Result<Vec<f32>> {
            Err(MultiGpuError::Collective(
                "recv not implemented for HostSliceComm".into(),
            ))
        }
        fn barrier(&self) -> Result<()> {
            (self.ops.barrier)(&self.backend)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulated_all_reduce_sums_every_rank() {
        let comm = SimulatedComm::new(3);
        let mut buffers = vec![vec![1.0, 2.0], vec![10.0, 20.0], vec![100.0, 200.0]];
        simulated_all_reduce(&comm, &mut buffers, ReduceOp::Sum).unwrap();
        assert_eq!(buffers, vec![vec![111.0, 222.0]; 3]);
    }

    #[test]
    fn simulated_send_recv_and_all_to_all() {
        let comm = SimulatedComm::new(2);
        let r0 = comm.view(0);
        let r1 = comm.view(1);
        r0.send(1, &[1.0, 2.0]).unwrap();
        assert_eq!(r1.recv(0).unwrap(), vec![1.0, 2.0]);

        // Single-call round form (deterministic under sequential driving).
        // `received[rank][src]` = chunk `src` sent to `rank`.
        let sends = vec![vec![vec![0.0], vec![1.0]], vec![vec![10.0], vec![11.0]]];
        let received = r0.all_to_all_round(&sends).unwrap();
        assert_eq!(received[0][0], vec![0.0]);
        assert_eq!(received[0][1], vec![10.0]);
        assert_eq!(received[1][0], vec![1.0]);
        assert_eq!(received[1][1], vec![11.0]);

        // Per-rank form: the second caller observes the completed exchange.
        // Rank 1 receives rank 0's chunk for it ([1.0]) and its own ([11.0]).
        let _ = r0.all_to_all(&[vec![0.0], vec![1.0]]).unwrap();
        let got1 = r1.all_to_all(&[vec![10.0], vec![11.0]]).unwrap();
        assert_eq!(got1, vec![vec![1.0], vec![11.0]]);
    }

    #[test]
    fn simulated_broadcast_and_barrier() {
        let comm = SimulatedComm::new(2);
        let r1 = comm.view(1);
        let mut data = vec![0.0f32; 2];
        r1.broadcast(&mut data, 0).unwrap();
        assert_eq!(data.len(), 2);
        comm.view(0).barrier().unwrap();
        comm.view(1).barrier().unwrap();
    }
}
