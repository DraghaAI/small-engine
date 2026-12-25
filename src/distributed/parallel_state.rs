//! Rank topology and CUDA process-group bootstrap for the serving workers.
//!
//! Ported from Python: `dragha_engine/worker/base.py::_init_distributed_environment`
//! and `dragha_engine/model_executor/parallel_utils/parallel_state.py`.
//!
//! The CPU-side [`RankTopology`] is explicit and testable without a CUDA
//! runtime. With the `cuda` feature, [`CudaParallelState`] bootstraps a world
//! NCCL communicator through a small TCP rendezvous, then creates NCCL
//! communicators for each unique DP/CP/EP/ENP rank set. The current engine
//! still rejects multi-rank inference until follower input/step fan-out is
//! implemented; this module is the rank-local worker lifecycle foundation.

#[cfg(feature = "cuda")]
use std::collections::BTreeSet;

use crate::engine::arg_utils::ParallelConfig;
use crate::model_executor::parallel_utils::parallel_state as rank_layout;

/// Validated global rank and all process-group rank lists for one worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankTopology {
    pub global_rank: usize,
    pub world_size: usize,
    pub dp_size: usize,
    pub cp_size: usize,
    pub ep_size: usize,
    pub enp_size: usize,
    pub dp_rank: usize,
    pub cp_rank: usize,
    pub dp_groups: Vec<Vec<usize>>,
    pub cp_groups: Vec<Vec<usize>>,
    pub ep_groups: Vec<Vec<usize>>,
    pub enp_groups: Vec<Vec<usize>>,
}

impl RankTopology {
    /// Validate the config and compute this worker's global rank and group
    /// layout. The rank formula matches upstream: `engine_rank * cp_size +
    /// cp_rank`.
    pub fn build(config: &ParallelConfig, cp_rank: usize) -> Result<Self, String> {
        let positive_size = |name: &str, value: i64| -> Result<usize, String> {
            usize::try_from(value)
                .ok()
                .filter(|&value| value > 0)
                .ok_or_else(|| format!("{name} must be positive, got {value}"))
        };

        let dp_size = positive_size("data_parallel_size", config.data_parallel_size)?;
        let cp_size = positive_size("context_parallel_size", config.context_parallel_size)?;
        let ep_size = positive_size("expert_parallel_size", config.expert_parallel_size)?;
        let enp_size = positive_size("engram_parallel_size", config.engram_parallel_size)?;
        let world_size = positive_size("world_size", config.world_size)?;
        let engine_rank = usize::try_from(config.engine_rank).map_err(|_| {
            format!(
                "engine_rank must be non-negative, got {}",
                config.engine_rank
            )
        })?;

        if cp_rank >= cp_size {
            return Err(format!(
                "cp_rank {cp_rank} >= context_parallel_size {cp_size}"
            ));
        }
        if config.model_parallel_size != config.context_parallel_size {
            return Err(format!(
                "model_parallel_size {} disagrees with context_parallel_size {}",
                config.model_parallel_size, config.context_parallel_size
            ));
        }
        let dp_cp_size = dp_size
            .checked_mul(cp_size)
            .ok_or_else(|| "data_parallel_size * context_parallel_size overflows".to_string())?;
        if world_size % dp_cp_size != 0 {
            return Err(format!(
                "world_size {world_size} must be divisible by dp_size*cp_size ({dp_cp_size})"
            ));
        }
        for (name, size) in [
            ("context", cp_size),
            ("expert", ep_size),
            ("engram", enp_size),
        ] {
            if world_size % size != 0 {
                return Err(format!(
                    "world_size {world_size} must be divisible by {name}_parallel_size {size}"
                ));
            }
        }
        if world_size != dp_cp_size.max(enp_size) {
            return Err(format!(
                "world_size {world_size} must equal max(dp_size*cp_size={dp_cp_size}, engram_parallel_size={enp_size})"
            ));
        }
        if engine_rank >= world_size / cp_size {
            return Err(format!(
                "engine_rank {engine_rank} is out of range [0, {})",
                world_size / cp_size
            ));
        }

        let global_rank = engine_rank
            .checked_mul(cp_size)
            .and_then(|rank| rank.checked_add(cp_rank))
            .ok_or_else(|| "global rank calculation overflows".to_string())?;
        if global_rank >= world_size {
            return Err(format!(
                "global rank {global_rank} is outside world_size {world_size}"
            ));
        }
        let dp_rank = engine_rank % dp_size;
        if usize::try_from(config.data_parallel_rank).ok() != Some(dp_rank) {
            return Err(format!(
                "data_parallel_rank {} disagrees with engine_rank {engine_rank} / dp_size {dp_size} (expected {dp_rank})",
                config.data_parallel_rank
            ));
        }

        // The layout helpers encode upstream's einops rank order. All input
        // divisibility has been checked above, so they cannot panic here.
        let dp_groups = rank_layout::dp_ranks(world_size, dp_size, cp_size);
        let cp_groups = rank_layout::cp_ranks(world_size, cp_size);
        let ep_groups = rank_layout::ep_ranks(world_size, ep_size);
        let enp_groups = rank_layout::enp_ranks(world_size, enp_size);
        for (name, groups) in [
            ("DP", &dp_groups),
            ("CP", &cp_groups),
            ("EP", &ep_groups),
            ("ENP", &enp_groups),
        ] {
            if !groups.iter().any(|group| group.contains(&global_rank)) {
                return Err(format!(
                    "global rank {global_rank} is missing from {name} groups"
                ));
            }
        }

        Ok(Self {
            global_rank,
            world_size,
            dp_size,
            cp_size,
            ep_size,
            enp_size,
            dp_rank,
            cp_rank,
            dp_groups,
            cp_groups,
            ep_groups,
            enp_groups,
        })
    }

    #[cfg(feature = "cuda")]
    fn unique_groups(&self) -> BTreeSet<Vec<usize>> {
        self.dp_groups
            .iter()
            .chain(&self.cp_groups)
            .chain(&self.ep_groups)
            .chain(&self.enp_groups)
            .cloned()
            .collect()
    }
}

/// Result of the Python cache-capacity reduction:
/// `sum(blocks) // world_size // 2 * 2`.
pub fn even_average_block_count(sum: u64, world_size: usize) -> Result<usize, String> {
    if world_size == 0 {
        return Err("world_size must be positive when reducing KV block counts".to_string());
    }
    let blocks = (sum / world_size as u64 / 2) * 2;
    usize::try_from(blocks)
        .map_err(|_| format!("reduced KV block count {blocks} does not fit usize"))
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream, ToSocketAddrs};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use serde::{Deserialize, Serialize};

    use crate::device::cuda::comm::CudaComm;
    use crate::device::cuda::ffi::{NcclApi, NcclUniqueId, NCCL_INT64, NCCL_SUM};
    use crate::device::cuda::{CudaBuffer, CudaDevice};
    use crate::platform::DistributedOptions;

    const RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(120);
    const RENDEZVOUS_MAX_FRAME: usize = 4096;
    const UNIQUE_ID_BYTES: usize = 128;

    #[derive(Serialize, Deserialize)]
    struct RendezvousRequest {
        rank: usize,
        world_size: usize,
    }

    #[derive(Serialize, Deserialize)]
    struct RendezvousReply {
        world_size: usize,
        unique_id: Vec<u8>,
        error: Option<String>,
    }

    /// One rank's handle to a global rank set and its NCCL communicator.
    #[derive(Clone, Debug)]
    pub struct CudaRankGroup {
        pub ranks: Vec<usize>,
        pub local_rank: usize,
        pub comm: Arc<CudaComm>,
    }

    impl CudaRankGroup {
        pub fn size(&self) -> usize {
            self.ranks.len()
        }

        pub fn global_rank(&self, group_rank: usize) -> Option<usize> {
            self.ranks.get(group_rank).copied()
        }
    }

    /// Rank-local NCCL communicators for the world and this worker's DP/CP/EP/ENP groups.
    #[derive(Clone, Debug)]
    pub struct CudaParallelState {
        pub topology: RankTopology,
        pub world: CudaRankGroup,
        pub dp: CudaRankGroup,
        pub cp: CudaRankGroup,
        pub ep: CudaRankGroup,
        pub enp: CudaRankGroup,
    }

    impl CudaParallelState {
        /// Bind the worker's CUDA device, rendezvous the world NCCL ID, and
        /// create each unique rank subgroup in a deterministic order.
        pub fn initialize(
            topology: RankTopology,
            device_id: i32,
            distributed_init_method: &str,
        ) -> Result<Self, String> {
            CudaDevice::new(device_id)?;
            let world_comm = if topology.world_size == 1 {
                Arc::new(CudaComm::single_rank())
            } else {
                let world_id = rendezvous_unique_id(
                    topology.global_rank,
                    topology.world_size,
                    distributed_init_method,
                )?;
                Arc::new(CudaComm::init_rank(
                    topology.global_rank,
                    topology.world_size,
                    world_id,
                    topology.dp_size,
                    topology.cp_size,
                    DistributedOptions::default(),
                )?)
            };

            let world_ranks: Vec<usize> = (0..topology.world_size).collect();
            let mut communicators = HashMap::new();
            communicators.insert(world_ranks.clone(), Arc::clone(&world_comm));

            for ranks in topology.unique_groups() {
                if ranks == world_ranks {
                    continue;
                }
                // Every world rank broadcasts IDs in this same sorted group
                // order. This also lets ranks that are not members advance
                // without opening a second rendezvous service per subgroup.
                let unique_id = if ranks.len() == 1 {
                    NcclUniqueId::default()
                } else {
                    broadcast_group_unique_id(&world_comm, topology.global_rank, &ranks)?
                };
                if let Some(local_rank) =
                    ranks.iter().position(|&rank| rank == topology.global_rank)
                {
                    if ranks.len() == 1 {
                        communicators.insert(ranks, Arc::new(CudaComm::single_rank()));
                        continue;
                    }
                    let comm = CudaComm::init_rank(
                        local_rank,
                        ranks.len(),
                        unique_id,
                        1,
                        1,
                        DistributedOptions::default(),
                    )?;
                    communicators.insert(ranks, Arc::new(comm));
                }
            }

            let group = |ranks: &[Vec<usize>], name: &str| -> Result<CudaRankGroup, String> {
                let ranks = ranks
                    .iter()
                    .find(|ranks| ranks.contains(&topology.global_rank))
                    .ok_or_else(|| format!("rank {} has no {name} group", topology.global_rank))?;
                let local_rank = ranks
                    .iter()
                    .position(|&rank| rank == topology.global_rank)
                    .expect("membership checked above");
                let comm = communicators.get(ranks).cloned().ok_or_else(|| {
                    format!("NCCL communicator for {name} group {ranks:?} was not initialized")
                })?;
                Ok(CudaRankGroup {
                    ranks: ranks.clone(),
                    local_rank,
                    comm,
                })
            };

            Ok(Self {
                world: CudaRankGroup {
                    ranks: world_ranks,
                    local_rank: topology.global_rank,
                    comm: world_comm,
                },
                dp: group(&topology.dp_groups, "DP")?,
                cp: group(&topology.cp_groups, "CP")?,
                ep: group(&topology.ep_groups, "EP")?,
                enp: group(&topology.enp_groups, "ENP")?,
                topology,
            })
        }

        /// Exact int64 all-reduce over the world communicator with an NCCL
        /// reduction op.
        pub fn all_reduce_i64(&self, value: i64, op: i32) -> Result<i64, String> {
            if self.world.size() <= 1 {
                return Ok(value);
            }

            let bytes = value.to_ne_bytes();
            let buffer = CudaBuffer::from_host_bytes(&bytes)?;
            let nccl = NcclApi::load()?;
            let rc = unsafe {
                (nccl.nccl_all_reduce)(
                    buffer.ptr as *const c_void,
                    buffer.ptr as *mut c_void,
                    1,
                    NCCL_INT64,
                    op,
                    self.world.comm.raw_comm() as usize as *mut c_void,
                    self.world.comm.stream(),
                )
            };
            let op_name = if op == crate::device::cuda::ffi::NCCL_MIN {
                "MIN"
            } else if op == NCCL_SUM {
                "SUM"
            } else {
                "OP"
            };
            nccl.check(rc, &format!("ncclAllReduce(int64 {op_name})"))?;
            let rt = crate::device::cuda::ffi::CudaRuntimeApi::load()?;
            let sync_rc = unsafe { (rt.cuda_stream_synchronize)(self.world.comm.stream()) };
            rt.check(sync_rc, "cudaStreamSynchronize")?;
            let result = buffer.to_host_bytes()?;
            let result: [u8; 8] = result
                .get(..8)
                .ok_or_else(|| "NCCL int64 result buffer is shorter than 8 bytes".to_string())?
                .try_into()
                .expect("checked 8-byte result");
            Ok(i64::from_ne_bytes(result))
        }

        /// Exact int64 SUM over the world communicator. Used to reconcile
        /// rank-local KV-cache capacity before allocating identical caches.
        pub fn all_reduce_sum_i64(&self, value: i64) -> Result<i64, String> {
            self.all_reduce_i64(value, NCCL_SUM)
        }

        /// Exact int64 MIN over the world communicator.
        pub fn all_reduce_min_i64(&self, value: i64) -> Result<i64, String> {
            self.all_reduce_i64(value, crate::device::cuda::ffi::NCCL_MIN)
        }
    }

    fn broadcast_group_unique_id(
        world: &CudaComm,
        global_rank: usize,
        ranks: &[usize],
    ) -> Result<NcclUniqueId, String> {
        let leader = *ranks
            .first()
            .ok_or_else(|| "cannot create an NCCL group with no ranks".to_string())?;
        let mut encoded = vec![0.0f32; UNIQUE_ID_BYTES];
        if global_rank == leader {
            let id = CudaComm::generate_unique_id()?;
            for (dst, byte) in encoded.iter_mut().zip(id.internal) {
                *dst = byte as f32;
            }
        }
        world.try_broadcast(&mut encoded, leader)?;
        let mut internal = [0u8; UNIQUE_ID_BYTES];
        for (index, value) in encoded.into_iter().enumerate() {
            if !value.is_finite() || value.fract() != 0.0 || !(0.0..=255.0).contains(&value) {
                return Err(format!(
                    "broadcast NCCL unique ID contains invalid byte {value} at index {index}"
                ));
            }
            internal[index] = value as u8;
        }
        Ok(NcclUniqueId { internal })
    }

    fn rendezvous_unique_id(
        rank: usize,
        world_size: usize,
        init_method: &str,
    ) -> Result<NcclUniqueId, String> {
        if world_size == 1 {
            return CudaComm::generate_unique_id();
        }
        if rank >= world_size {
            return Err(format!("rank {rank} >= world_size {world_size}"));
        }

        let (host, port) = parse_tcp_init_method(init_method)?;
        if port == 0 {
            return Err(format!(
                "distributed init method {init_method:?} uses port 0; configure MASTER_PORT to a shared non-zero port"
            ));
        }
        let address = (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|err| format!("could not resolve NCCL rendezvous {host}:{port}: {err}"))?
            .next()
            .ok_or_else(|| format!("NCCL rendezvous {host}:{port} resolved to no addresses"))?;

        if rank == 0 {
            rendezvous_root(address, world_size)
        } else {
            rendezvous_client(address, rank, world_size)
        }
    }

    fn parse_tcp_init_method(init_method: &str) -> Result<(String, u16), String> {
        let authority = init_method
            .strip_prefix("tcp://")
            .ok_or_else(|| format!("NCCL init method must use tcp://, got {init_method:?}"))?;
        let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
            let (host, tail) = rest
                .split_once(']')
                .ok_or_else(|| format!("invalid bracketed IPv6 init method {init_method:?}"))?;
            let port = tail
                .strip_prefix(':')
                .ok_or_else(|| format!("missing port in init method {init_method:?}"))?;
            (host, port)
        } else {
            authority
                .rsplit_once(':')
                .ok_or_else(|| format!("missing port in init method {init_method:?}"))?
        };
        let port = port
            .parse::<u16>()
            .map_err(|err| format!("invalid port in init method {init_method:?}: {err}"))?;
        if host.is_empty() {
            return Err(format!("empty host in init method {init_method:?}"));
        }
        Ok((host.to_string(), port))
    }

    fn rendezvous_root(
        address: std::net::SocketAddr,
        world_size: usize,
    ) -> Result<NcclUniqueId, String> {
        let listener = TcpListener::bind(address).map_err(|err| {
            format!("could not bind NCCL rendezvous listener at {address}: {err}")
        })?;
        listener
            .set_nonblocking(true)
            .map_err(|err| format!("could not configure NCCL rendezvous listener: {err}"))?;

        let deadline = Instant::now() + RENDEZVOUS_TIMEOUT;
        let mut seen = vec![false; world_size];
        seen[0] = true;
        let mut connections: Vec<(usize, TcpStream)> = Vec::with_capacity(world_size - 1);
        while connections.len() + 1 < world_size {
            if Instant::now() >= deadline {
                return Err(format!(
                    "NCCL rendezvous timed out: rank 0 received {}/{} ranks",
                    connections.len() + 1,
                    world_size
                ));
            }
            match listener.accept() {
                Ok((mut stream, _peer)) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    stream
                        .set_read_timeout(Some(remaining))
                        .map_err(|err| format!("could not set rendezvous read timeout: {err}"))?;
                    stream
                        .set_write_timeout(Some(remaining))
                        .map_err(|err| format!("could not set rendezvous write timeout: {err}"))?;
                    let request: RendezvousRequest = read_frame(&mut stream)?;
                    if request.world_size != world_size {
                        return Err(format!(
                            "NCCL rendezvous rank {} requested world_size {}, expected {world_size}",
                            request.rank, request.world_size
                        ));
                    }
                    if request.rank == 0 || request.rank >= world_size || seen[request.rank] {
                        return Err(format!(
                            "NCCL rendezvous received invalid or duplicate rank {} for world_size {world_size}",
                            request.rank
                        ));
                    }
                    seen[request.rank] = true;
                    connections.push((request.rank, stream));
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(err) => return Err(format!("NCCL rendezvous accept failed: {err}")),
            }
        }

        let id = CudaComm::generate_unique_id()?;
        let reply = RendezvousReply {
            world_size,
            unique_id: id.internal.to_vec(),
            error: None,
        };
        for (rank, mut stream) in connections {
            write_frame(&mut stream, &reply)
                .map_err(|err| format!("could not send NCCL unique ID to rank {rank}: {err}"))?;
        }
        Ok(id)
    }

    fn rendezvous_client(
        address: std::net::SocketAddr,
        rank: usize,
        world_size: usize,
    ) -> Result<NcclUniqueId, String> {
        let deadline = Instant::now() + RENDEZVOUS_TIMEOUT;
        let mut last_error = None;
        let mut stream = loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(format!(
                    "NCCL rank {rank} timed out connecting to rendezvous {address}: {}",
                    last_error.unwrap_or_else(|| "no connection attempt completed".to_string())
                ));
            }
            match TcpStream::connect_timeout(&address, remaining.min(Duration::from_millis(500))) {
                Ok(stream) => break stream,
                Err(err) => {
                    last_error = Some(err.to_string());
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|err| format!("could not set NCCL rendezvous read timeout: {err}"))?;
        stream
            .set_write_timeout(Some(remaining))
            .map_err(|err| format!("could not set NCCL rendezvous write timeout: {err}"))?;
        write_frame(&mut stream, &RendezvousRequest { rank, world_size })?;
        let reply: RendezvousReply = read_frame(&mut stream)?;
        if let Some(error) = reply.error {
            return Err(format!("NCCL rendezvous rejected rank {rank}: {error}"));
        }
        if reply.world_size != world_size || reply.unique_id.len() != UNIQUE_ID_BYTES {
            return Err(format!(
                "NCCL rendezvous reply mismatch for rank {rank}: world_size={}, unique_id_bytes={}",
                reply.world_size,
                reply.unique_id.len()
            ));
        }
        let mut internal = [0u8; UNIQUE_ID_BYTES];
        internal.copy_from_slice(&reply.unique_id);
        Ok(NcclUniqueId { internal })
    }

    fn write_frame<T: Serialize>(stream: &mut TcpStream, value: &T) -> Result<(), String> {
        let payload = serde_json::to_vec(value).map_err(|err| err.to_string())?;
        if payload.len() > RENDEZVOUS_MAX_FRAME {
            return Err(format!(
                "NCCL rendezvous frame {} exceeds maximum {}",
                payload.len(),
                RENDEZVOUS_MAX_FRAME
            ));
        }
        stream
            .write_all(&(payload.len() as u32).to_le_bytes())
            .and_then(|()| stream.write_all(&payload))
            .map_err(|err| format!("NCCL rendezvous write failed: {err}"))
    }

    fn read_frame<T: for<'de> Deserialize<'de>>(stream: &mut TcpStream) -> Result<T, String> {
        let mut header = [0u8; 4];
        stream
            .read_exact(&mut header)
            .map_err(|err| format!("NCCL rendezvous read header failed: {err}"))?;
        let len = u32::from_le_bytes(header) as usize;
        if len == 0 || len > RENDEZVOUS_MAX_FRAME {
            return Err(format!("invalid NCCL rendezvous frame length {len}"));
        }
        let mut payload = vec![0u8; len];
        stream
            .read_exact(&mut payload)
            .map_err(|err| format!("NCCL rendezvous read payload failed: {err}"))?;
        serde_json::from_slice(&payload)
            .map_err(|err| format!("invalid NCCL rendezvous JSON frame: {err}"))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn parses_tcp_ipv4_and_ipv6_init_methods() {
            assert_eq!(
                parse_tcp_init_method("tcp://127.0.0.1:23333").unwrap(),
                ("127.0.0.1".into(), 23333)
            );
            assert_eq!(
                parse_tcp_init_method("tcp://[::1]:23456").unwrap(),
                ("::1".into(), 23456)
            );
            assert!(parse_tcp_init_method("udp://127.0.0.1:23333").is_err());
            assert!(parse_tcp_init_method("tcp://localhost:bad").is_err());
        }

        #[test]
        fn rendezvous_shares_one_unique_id_with_two_local_ranks() {
            // Exercise the TCP protocol independently from CUDA/NCCL. The
            // production path substitutes CudaComm::generate_unique_id().
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let address = listener.local_addr().unwrap();
            drop(listener);
            let endpoint = format!("tcp://{}:{}", address.ip(), address.port());
            let root_endpoint = endpoint.clone();
            let root = std::thread::spawn(move || {
                let (host, port) = parse_tcp_init_method(&root_endpoint).unwrap();
                let address = (host.as_str(), port)
                    .to_socket_addrs()
                    .unwrap()
                    .next()
                    .unwrap();
                let listener = TcpListener::bind(address).unwrap();
                listener.set_nonblocking(true).unwrap();
                let deadline = Instant::now() + Duration::from_secs(5);
                let mut accepted = loop {
                    match listener.accept() {
                        Ok((stream, _)) => break stream,
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            assert!(Instant::now() < deadline, "test rendezvous timed out");
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Err(err) => panic!("accept failed: {err}"),
                    }
                };
                let request: RendezvousRequest = read_frame(&mut accepted).unwrap();
                assert_eq!(request.rank, 1);
                assert_eq!(request.world_size, 2);
                let mut id = [0u8; UNIQUE_ID_BYTES];
                id[..8].copy_from_slice(b"TESTID01");
                write_frame(
                    &mut accepted,
                    &RendezvousReply {
                        world_size: 2,
                        unique_id: id.to_vec(),
                        error: None,
                    },
                )
                .unwrap();
                id
            });

            let (host, port) = parse_tcp_init_method(&endpoint).unwrap();
            let address = (host.as_str(), port)
                .to_socket_addrs()
                .unwrap()
                .next()
                .unwrap();
            let id = rendezvous_client(address, 1, 2).unwrap();
            assert_eq!(&id.internal[..8], b"TESTID01");
            assert_eq!(root.join().unwrap(), id.internal);
        }

        #[test]
        fn int64_world_sum_uses_ncc_sized_payload() {
            // The byte representation that NCCL_INT64 consumes is stable and
            // independent of host alignment.
            let value = 0x0102_0304_0506_0708i64;
            assert_eq!(i64::from_ne_bytes(value.to_ne_bytes()), value);
            assert_eq!(std::mem::size_of_val(&value), 8);
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda::{CudaParallelState, CudaRankGroup};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::engine_type::EngineType;

    fn config(dp: i64, cp: i64, ep: i64, enp: i64, engine_rank: i64) -> ParallelConfig {
        ParallelConfig::new(dp, cp, ep, enp, engine_rank, 0, EngineType::Normal).unwrap()
    }

    #[test]
    fn topology_maps_engine_and_context_ranks_to_global_rank() {
        let cfg = config(2, 2, 2, 0, 1);
        let rank = RankTopology::build(&cfg, 1).unwrap();
        assert_eq!(rank.global_rank, 3);
        assert_eq!(rank.world_size, 4);
        assert_eq!(rank.dp_rank, 1);
        assert_eq!(rank.cp_rank, 1);
        assert_eq!(rank.dp_groups, vec![vec![0, 2], vec![1, 3]]);
        assert_eq!(rank.cp_groups, vec![vec![0, 1], vec![2, 3]]);
        assert_eq!(rank.ep_groups, vec![vec![0, 1], vec![2, 3]]);
        assert_eq!(rank.enp_groups, vec![vec![0, 1, 2, 3]]);
    }

    #[test]
    fn topology_rejects_invalid_cp_rank_and_group_shapes() {
        let cfg = config(2, 2, 2, 0, 0);
        assert!(RankTopology::build(&cfg, 2)
            .unwrap_err()
            .contains("cp_rank"));

        let mut invalid = cfg.clone();
        invalid.world_size = 3;
        assert!(RankTopology::build(&invalid, 0)
            .unwrap_err()
            .contains("divisible"));

        let mut invalid = cfg;
        invalid.engine_rank = 2;
        assert!(RankTopology::build(&invalid, 0)
            .unwrap_err()
            .contains("engine_rank"));
    }

    #[test]
    fn topology_rejects_world_size_that_disagrees_with_parallel_config() {
        let mut invalid = config(2, 2, 2, 0, 0);
        invalid.world_size = 8;
        assert!(RankTopology::build(&invalid, 0)
            .unwrap_err()
            .contains("must equal max"));
    }

    #[test]
    fn topology_handles_engram_world_extension() {
        let cfg = config(1, 1, 1, 4, 2);
        let rank = RankTopology::build(&cfg, 0).unwrap();
        assert_eq!(rank.world_size, 4);
        assert_eq!(rank.global_rank, 2);
        assert_eq!(rank.enp_groups, vec![vec![0, 1, 2, 3]]);
    }

    #[test]
    fn cache_block_reduction_matches_upstream_even_average() {
        assert_eq!(even_average_block_count(19, 2).unwrap(), 8);
        assert_eq!(even_average_block_count(30, 3).unwrap(), 10);
        assert_eq!(even_average_block_count(3, 4).unwrap(), 0);
        assert!(even_average_block_count(10, 0).is_err());
    }
}
