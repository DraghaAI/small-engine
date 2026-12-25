//! Ported from Python: `dragha_engine/shared_memory.py`.
//!
//! ## CPU `SharedMemory`
//!
//! Provides [`SharedMemory`] backed by an in-memory `Vec<u8>` inside a
//! process-global registry (`name -> Arc<Mutex<Vec<u8>>>`) with POSIX
//! `create`/`attach`/`buf`/`close`/`unlink` semantics within a single process.
//!
//! ## `SharedMemoryPool`
//!
//! Thread-safe byte-oriented block allocator over a contiguous `Vec<u8>` buffer
//! with `O(1)` segregated size-class free lists and `O(1)` boundary-tag
//! physical-neighbor coalescing under a minimal `Mutex` scope (zero heap
//! allocations under lock).

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::environ::Envs;

// ============================================================================
// SharedMemory
// ============================================================================

/// Errors for [`SharedMemory`]. Python raises `posix_ipc.ExistentialError`,
/// `ValueError`, etc.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SharedMemoryError {
    /// Segment name not found in the registry (attach to nonexistent shm).
    NotFound(String),
    /// `create=true` but the name already exists (`posix_ipc.O_CREX`).
    AlreadyExists(String),
    /// Empty name (POSIX shm requires a non-empty name).
    InvalidName,
    /// Operation on a closed segment.
    Closed,
    /// Host memory allocation failed while creating the segment.
    OutOfMemory,
}

impl fmt::Display for SharedMemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SharedMemoryError::NotFound(name) => {
                write!(f, "shared memory segment not found: {name:?}")
            }
            SharedMemoryError::AlreadyExists(name) => {
                write!(f, "shared memory segment already exists: {name:?}")
            }
            SharedMemoryError::InvalidName => write!(f, "shared memory name must not be empty"),
            SharedMemoryError::Closed => write!(f, "shared memory segment is closed"),
            SharedMemoryError::OutOfMemory => {
                write!(f, "out of memory allocating shared memory segment")
            }
        }
    }
}

impl std::error::Error for SharedMemoryError {}

type SharedBuf = Arc<Mutex<Vec<u8>>>;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn registry() -> &'static Mutex<HashMap<String, SharedBuf>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, SharedBuf>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `SharedMemory`. See module docs. CPU, in-memory `Vec<u8>`, named.
#[derive(Debug)]
pub struct SharedMemory {
    /// Segment name.
    pub name: String,
    inner: Option<SharedBuf>,
    /// Segment size in bytes (`Vec::len`).
    pub size: usize,
    /// Whether this handle has been closed.
    pub closed: bool,
    /// Whether this handle created the segment (`create=true`).
    pub created: bool,
}

impl SharedMemory {
    /// `SharedMemory(name, create=create, size=size)`.
    ///
    /// `create=true` creates a zero-filled segment of `size` bytes;
    /// `create=false` attaches to an existing named segment.
    pub fn new(name: &str, create: bool, size: usize) -> Result<Self, SharedMemoryError> {
        if create {
            Self::create(name, size)
        } else {
            Self::attach(name)
        }
    }

    /// Create a new named zero-filled segment of `size` bytes.
    pub fn create(name: &str, size: usize) -> Result<Self, SharedMemoryError> {
        if name.is_empty() {
            return Err(SharedMemoryError::InvalidName);
        }
        let mut reg = lock(registry());
        if reg.contains_key(name) {
            return Err(SharedMemoryError::AlreadyExists(name.to_string()));
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(size)
            .map_err(|_| SharedMemoryError::OutOfMemory)?;
        buf.resize(size, 0);
        let inner: SharedBuf = Arc::new(Mutex::new(buf));
        reg.insert(name.to_string(), Arc::clone(&inner));
        Ok(Self {
            name: name.to_string(),
            inner: Some(inner),
            size,
            closed: false,
            created: true,
        })
    }

    /// Attach to an existing named segment (`create=false`). `size` is read
    /// back from the segment.
    pub fn attach(name: &str) -> Result<Self, SharedMemoryError> {
        if name.is_empty() {
            return Err(SharedMemoryError::InvalidName);
        }
        let reg = lock(registry());
        let inner = Arc::clone(
            reg.get(name)
                .ok_or_else(|| SharedMemoryError::NotFound(name.to_string()))?,
        );
        let size = lock(&inner).len();
        Ok(Self {
            name: name.to_string(),
            inner: Some(inner),
            size,
            closed: false,
            created: false,
        })
    }

    /// `buf`. `None` if `closed`. The guard derefs to `&Vec<u8>`/`&mut Vec<u8>`
    /// over the full `size`; callers must not resize it.
    pub fn buf(&self) -> Option<MutexGuard<'_, Vec<u8>>> {
        if self.closed {
            return None;
        }
        self.inner.as_ref().map(|inner| lock(inner))
    }

    /// `close()`. Mark closed and drop this handle's reference. Does **not**
    /// unlink the name. `buf()` returns `None` afterwards.
    pub fn close(&mut self) {
        self.closed = true;
        self.inner = None;
    }

    /// `unlink()`. Remove `name` from the registry so it can no longer be
    /// attached and the backing `Vec` can be freed. Idempotent.
    pub fn unlink(&self) {
        lock(registry()).remove(&self.name);
    }
}

// ============================================================================
// SharedMemoryPool (SharedTorchMemoryPool, CPU-only, O(1) alloc/free)
// ============================================================================

/// Allocation handle returned by [`SharedMemoryPool::alloc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockHandle {
    /// Internal metadata block slot index.
    pub block_id: usize,
    /// Byte offset inside the pool buffer.
    pub offset: usize,
    /// Aligned allocation size in bytes.
    pub nbytes: usize,
}

/// Pool errors. Python raises `ValueError` / `MemoryError`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PoolError {
    /// Invalid constructor or allocation argument.
    InvalidArgument(String),
    /// `MemoryError`: no free block of at least `need` bytes is available.
    OutOfMemory { need: usize },
    /// `MemoryError("No free metadata nodes left; increase max_blocks")`.
    NoFreeMetadata,
    /// `ValueError("invalid block_id" / "invalid handle.block_id")`.
    InvalidHandle(String),
    /// `ValueError("block N is not allocated or already freed")`.
    NotAllocated(usize),
    /// `ValueError("handle is not currently allocated")`.
    NotAllocatedCurrently,
    /// `ValueError("stale handle: offset mismatch")`.
    StaleOffset { got: usize, want: usize },
    /// `ValueError("stale handle: size mismatch")`.
    StaleSize { got: usize, want: usize },
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PoolError::InvalidArgument(m) => write!(f, "{m}"),
            PoolError::OutOfMemory { need } => {
                write!(f, "out of memory: no free block of {need} bytes")
            }
            PoolError::NoFreeMetadata => {
                write!(f, "No free metadata nodes left; increase max_blocks")
            }
            PoolError::InvalidHandle(m) => write!(f, "{m}"),
            PoolError::NotAllocated(idx) => {
                write!(f, "block {idx} is not allocated or already freed")
            }
            PoolError::NotAllocatedCurrently => write!(f, "handle is not currently allocated"),
            PoolError::StaleOffset { got, want } => {
                write!(f, "stale handle: offset mismatch (got {got}, want {want})")
            }
            PoolError::StaleSize { got, want } => {
                write!(f, "stale handle: size mismatch (got {got}, want {want})")
            }
        }
    }
}

impl std::error::Error for PoolError {}

/// Segregated size-class free lists + boundary-tag physical block list.
#[derive(Clone, Debug)]
struct PoolMeta {
    starts: Vec<i64>,
    sizes: Vec<i64>,
    states: Vec<i8>,
    /// Physical address-ordered doubly-linked list across all active blocks.
    phys_prev: Vec<i64>,
    phys_next: Vec<i64>,
    phys_head: i64,
    /// Segregated free-list doubly-linked links per node.
    free_prev: Vec<i64>,
    free_next: Vec<i64>,
    free_heads: [i64; 64],
    free_bitmap: u64,
    /// Metadata node freelist links (`STATE_UNUSED` nodes).
    meta_next: Vec<i64>,
    meta_head: i64,
}

/// CPU block memory pool with `O(1)` segregated-list allocation and `O(1)` coalescing.
pub struct SharedMemoryPool {
    /// Total pool capacity in bytes.
    pub total_bytes: usize,
    /// Maximum number of concurrent block metadata slots.
    pub max_blocks: usize,
    /// Allocation alignment in bytes (power of two).
    pub align: usize,
    buffer: Vec<u8>,
    meta: Mutex<PoolMeta>,
}

impl fmt::Debug for SharedMemoryPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedMemoryPool")
            .field("total_bytes", &self.total_bytes)
            .field("max_blocks", &self.max_blocks)
            .field("align", &self.align)
            .finish_non_exhaustive()
    }
}

impl SharedMemoryPool {
    /// Unused metadata slot state.
    pub const STATE_UNUSED: i8 = 0;
    /// Free block state.
    pub const STATE_FREE: i8 = 1;
    /// Allocated block state.
    pub const STATE_ALLOC: i8 = 2;
    /// Linked-list null sentinel.
    pub const NULL: i64 = -1;
    /// Default metadata slot capacity.
    pub const DEFAULT_MAX_BLOCKS: usize = 4096;
    /// Default byte alignment.
    pub const DEFAULT_ALIGN: usize = 64;

    /// Construct a new memory pool (`total_bytes > 0`, `max_blocks >= 2`, power-of-2 `align`).
    pub fn new(total_bytes: usize, max_blocks: usize, align: usize) -> Result<Self, PoolError> {
        if total_bytes == 0 {
            return Err(PoolError::InvalidArgument(
                "total_bytes must be > 0".to_string(),
            ));
        }
        if total_bytes > isize::MAX as usize {
            return Err(PoolError::InvalidArgument(
                "total_bytes exceeds isize::MAX".to_string(),
            ));
        }
        if max_blocks < 2 {
            return Err(PoolError::InvalidArgument(
                "max_blocks must be >= 2".to_string(),
            ));
        }
        if align == 0 || !align.is_power_of_two() {
            return Err(PoolError::InvalidArgument(
                "align must be power of 2, e.g. 8/16/32/64".to_string(),
            ));
        }

        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(total_bytes)
            .map_err(|_| PoolError::OutOfMemory { need: total_bytes })?;
        buffer.resize(total_bytes, 0);

        let mut starts = vec![0i64; max_blocks];
        let mut sizes = vec![0i64; max_blocks];
        let mut states = vec![Self::STATE_UNUSED; max_blocks];
        let phys_prev = vec![Self::NULL; max_blocks];
        let phys_next = vec![Self::NULL; max_blocks];
        let free_prev = vec![Self::NULL; max_blocks];
        let free_next = vec![Self::NULL; max_blocks];
        let mut meta_next = vec![Self::NULL; max_blocks];
        let mut free_heads = [Self::NULL; 64];

        starts[0] = 0;
        sizes[0] = total_bytes as i64;
        states[0] = Self::STATE_FREE;

        let init_bucket = Self::bucket_of(total_bytes);
        free_heads[init_bucket] = 0;
        let free_bitmap = 1u64 << init_bucket;

        // 1..N-1 chained into metadata freelist; last element remains NULL.
        for (i, slot) in meta_next
            .iter_mut()
            .enumerate()
            .take(max_blocks.saturating_sub(1))
            .skip(1)
        {
            *slot = (i + 1) as i64;
        }

        let meta = PoolMeta {
            starts,
            sizes,
            states,
            phys_prev,
            phys_next,
            phys_head: 0,
            free_prev,
            free_next,
            free_heads,
            free_bitmap,
            meta_next,
            meta_head: 1,
        };

        Ok(Self {
            total_bytes,
            max_blocks,
            align,
            buffer,
            meta: Mutex::new(meta),
        })
    }

    #[inline]
    fn bucket_of(size: usize) -> usize {
        debug_assert!(size > 0);
        (usize::BITS - 1 - size.leading_zeros()) as usize
    }

    /// Checked alignment helper returning `None` on `usize` overflow.
    #[inline]
    pub fn checked_align_up(&self, n: usize) -> Option<usize> {
        n.checked_add(self.align - 1).map(|v| v & !(self.align - 1))
    }

    /// Round `n` up to the pool's alignment (`self.align`), saturating on overflow.
    #[inline]
    pub fn align_up(&self, n: usize) -> usize {
        self.checked_align_up(n)
            .unwrap_or(usize::MAX & !(self.align - 1))
    }

    #[inline]
    fn pop_meta_node(meta: &mut PoolMeta) -> Result<usize, PoolError> {
        let head = meta.meta_head;
        if head == Self::NULL {
            return Err(PoolError::NoFreeMetadata);
        }
        let idx = head as usize;
        meta.meta_head = meta.meta_next[idx];
        meta.meta_next[idx] = Self::NULL;
        Ok(idx)
    }

    #[inline]
    fn push_meta_node(meta: &mut PoolMeta, idx: usize) {
        meta.states[idx] = Self::STATE_UNUSED;
        meta.starts[idx] = 0;
        meta.sizes[idx] = 0;
        meta.phys_prev[idx] = Self::NULL;
        meta.phys_next[idx] = Self::NULL;
        meta.free_prev[idx] = Self::NULL;
        meta.free_next[idx] = Self::NULL;
        meta.meta_next[idx] = meta.meta_head;
        meta.meta_head = idx as i64;
    }

    #[inline]
    fn link_free(meta: &mut PoolMeta, idx: usize) {
        let b = Self::bucket_of(meta.sizes[idx] as usize);
        let old_head = meta.free_heads[b];
        meta.free_prev[idx] = Self::NULL;
        meta.free_next[idx] = old_head;
        if old_head != Self::NULL {
            meta.free_prev[old_head as usize] = idx as i64;
        }
        meta.free_heads[b] = idx as i64;
        meta.free_bitmap |= 1u64 << b;
    }

    #[inline]
    fn unlink_free(meta: &mut PoolMeta, idx: usize) {
        let b = Self::bucket_of(meta.sizes[idx] as usize);
        let prev = meta.free_prev[idx];
        let next = meta.free_next[idx];
        if prev != Self::NULL {
            meta.free_next[prev as usize] = next;
        } else {
            meta.free_heads[b] = next;
            if next == Self::NULL {
                meta.free_bitmap &= !(1u64 << b);
            }
        }
        if next != Self::NULL {
            meta.free_prev[next as usize] = prev;
        }
        meta.free_prev[idx] = Self::NULL;
        meta.free_next[idx] = Self::NULL;
    }

    fn find_free_block(meta: &PoolMeta, need_i64: i64) -> Option<usize> {
        let b0 = Self::bucket_of(need_i64 as usize);
        // Probe up to 8 entries in the same size-class bucket first to keep `alloc` O(1).
        let mut cur = if (meta.free_bitmap & (1u64 << b0)) != 0 {
            meta.free_heads[b0]
        } else {
            Self::NULL
        };
        let mut probes = 0usize;
        while cur != Self::NULL && probes < 8 {
            let idx = cur as usize;
            if meta.sizes[idx] >= need_i64 {
                return Some(idx);
            }
            cur = meta.free_next[idx];
            probes += 1;
        }

        // O(1) lookup in strictly larger buckets (every block here is guaranteed >= need).
        let higher_mask = if b0 + 1 < 64 {
            meta.free_bitmap & (!0u64 << (b0 + 1))
        } else {
            0
        };
        if higher_mask != 0 {
            let b = higher_mask.trailing_zeros() as usize;
            let idx = meta.free_heads[b];
            if idx != Self::NULL {
                return Some(idx as usize);
            }
        }

        // Fallback: finish scanning remaining entries in `b0` if no larger bucket exists.
        while cur != Self::NULL {
            let idx = cur as usize;
            if meta.sizes[idx] >= need_i64 {
                return Some(idx);
            }
            cur = meta.free_next[idx];
        }
        None
    }

    /// `alloc(nbytes) -> BlockHandle`. `nbytes > 0`; aligns up to `self.align`.
    pub fn alloc(&self, nbytes: usize) -> Result<BlockHandle, PoolError> {
        if nbytes == 0 {
            return Err(PoolError::InvalidArgument("nbytes must be > 0".to_string()));
        }
        let need = self
            .checked_align_up(nbytes)
            .ok_or(PoolError::OutOfMemory { need: nbytes })?;
        if need > self.total_bytes {
            return Err(PoolError::OutOfMemory { need });
        }
        let need_i64 = need as i64;
        let mut meta = lock(&self.meta);

        let cur_idx =
            Self::find_free_block(&meta, need_i64).ok_or(PoolError::OutOfMemory { need })?;
        let cur_start = meta.starts[cur_idx];
        let cur_size = meta.sizes[cur_idx];

        if cur_size == need_i64 {
            Self::unlink_free(&mut meta, cur_idx);
            meta.states[cur_idx] = Self::STATE_ALLOC;
            return Ok(BlockHandle {
                block_id: cur_idx,
                offset: cur_start as usize,
                nbytes: need,
            });
        }

        // Split: allocate a metadata slot for the front allocated prefix and keep `cur_idx`
        // as the trailing remainder free block.
        let alloc_id = Self::pop_meta_node(&mut meta)?;
        Self::unlink_free(&mut meta, cur_idx);

        meta.starts[alloc_id] = cur_start;
        meta.sizes[alloc_id] = need_i64;
        meta.states[alloc_id] = Self::STATE_ALLOC;

        let prev_phys = meta.phys_prev[cur_idx];
        meta.phys_prev[alloc_id] = prev_phys;
        meta.phys_next[alloc_id] = cur_idx as i64;
        meta.phys_prev[cur_idx] = alloc_id as i64;
        if prev_phys != Self::NULL {
            meta.phys_next[prev_phys as usize] = alloc_id as i64;
        } else {
            meta.phys_head = alloc_id as i64;
        }

        meta.starts[cur_idx] = cur_start + need_i64;
        meta.sizes[cur_idx] = cur_size - need_i64;
        meta.states[cur_idx] = Self::STATE_FREE;
        Self::link_free(&mut meta, cur_idx);

        Ok(BlockHandle {
            block_id: alloc_id,
            offset: cur_start as usize,
            nbytes: need,
        })
    }

    /// `free(handle)`. `O(1)` coalescing with physical left/right neighbors.
    pub fn free(&self, handle: BlockHandle) -> Result<(), PoolError> {
        let idx = handle.block_id;
        if idx >= self.max_blocks {
            return Err(PoolError::InvalidHandle(
                "invalid handle.block_id".to_string(),
            ));
        }
        let mut meta = lock(&self.meta);
        if meta.states[idx] != Self::STATE_ALLOC {
            return Err(PoolError::NotAllocated(idx));
        }
        self.validate_handle(&meta, &handle)?;

        meta.states[idx] = Self::STATE_FREE;

        // Merge with physical right neighbor if free.
        let next_p = meta.phys_next[idx];
        if next_p != Self::NULL && meta.states[next_p as usize] == Self::STATE_FREE {
            let next_idx = next_p as usize;
            Self::unlink_free(&mut meta, next_idx);
            meta.sizes[idx] += meta.sizes[next_idx];
            let nn = meta.phys_next[next_idx];
            meta.phys_next[idx] = nn;
            if nn != Self::NULL {
                meta.phys_prev[nn as usize] = idx as i64;
            }
            Self::push_meta_node(&mut meta, next_idx);
        }

        // Merge with physical left neighbor if free.
        let prev_p = meta.phys_prev[idx];
        if prev_p != Self::NULL && meta.states[prev_p as usize] == Self::STATE_FREE {
            let prev_idx = prev_p as usize;
            Self::unlink_free(&mut meta, prev_idx);
            meta.sizes[prev_idx] += meta.sizes[idx];
            let pn = meta.phys_next[idx];
            meta.phys_next[prev_idx] = pn;
            if pn != Self::NULL {
                meta.phys_prev[pn as usize] = prev_idx as i64;
            }
            Self::push_meta_node(&mut meta, idx);
            Self::link_free(&mut meta, prev_idx);
        } else {
            Self::link_free(&mut meta, idx);
        }

        Ok(())
    }

    /// `get_buffer_slice(handle) -> uint8 view`, no copy. Shared `&[u8]`.
    pub fn get_buffer_slice(&self, handle: BlockHandle) -> Result<&[u8], PoolError> {
        {
            let meta = lock(&self.meta);
            self.validate_handle(&meta, &handle)?;
        }
        Ok(&self.buffer[handle.offset..handle.offset + handle.nbytes])
    }

    /// Mutable counterpart of [`SharedMemoryPool::get_buffer_slice`].
    pub fn get_buffer_slice_mut(&mut self, handle: BlockHandle) -> Result<&mut [u8], PoolError> {
        {
            let meta = lock(&self.meta);
            self.validate_handle(&meta, &handle)?;
        }
        Ok(&mut self.buffer[handle.offset..handle.offset + handle.nbytes])
    }

    fn validate_handle(&self, meta: &PoolMeta, handle: &BlockHandle) -> Result<(), PoolError> {
        let idx = handle.block_id;
        if idx >= self.max_blocks {
            return Err(PoolError::InvalidHandle("invalid block_id".to_string()));
        }
        if meta.states[idx] != Self::STATE_ALLOC {
            return Err(PoolError::NotAllocatedCurrently);
        }
        if meta.starts[idx] != handle.offset as i64 {
            return Err(PoolError::StaleOffset {
                got: handle.offset,
                want: meta.starts[idx] as usize,
            });
        }
        if meta.sizes[idx] != handle.nbytes as i64 {
            return Err(PoolError::StaleSize {
                got: handle.nbytes,
                want: meta.sizes[idx] as usize,
            });
        }
        Ok(())
    }

    /// `dump_free_list() -> list[(block_id, start, size)]` sorted by start offset.
    pub fn dump_free_list(&self) -> Vec<(i64, i64, i64)> {
        let meta = lock(&self.meta);
        let mut out = Vec::new();
        let mut cur = meta.phys_head;
        while cur != Self::NULL {
            let idx = cur as usize;
            if meta.states[idx] == Self::STATE_FREE {
                out.push((cur, meta.starts[idx], meta.sizes[idx]));
            }
            cur = meta.phys_next[idx];
        }
        out
    }

    /// `close()`. Drops the private pool buffer.
    pub fn close(self) {}

    /// Access the raw backing buffer (read-only).
    #[inline]
    pub fn buffer(&self) -> &[u8] {
        &self.buffer
    }
}

static MM_POOL_CACHE: Mutex<Option<(i64, Option<Arc<SharedMemoryPool>>)>> = Mutex::new(None);

/// Fallible version of [`get_multi_modal_pool`].
///
/// Returns `Ok(None)` when disabled (`DRAGHAENGINE_USE_MULTIMODAL_POOL=0`) or
/// `DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB <= 0`, and `Err` on size overflow or OOM.
pub fn try_get_multi_modal_pool() -> Result<Option<Arc<SharedMemoryPool>>, PoolError> {
    if !Envs::dragha_engine_use_multimodal_pool() {
        return Ok(None);
    }
    let gb_i64 = Envs::dragha_engine_multimodal_pool_size_gb();
    if gb_i64 <= 0 {
        return Ok(None);
    }
    let mut cache = lock(&MM_POOL_CACHE);
    if let Some((cached_gb, cached_pool)) = cache.as_ref() {
        if *cached_gb == gb_i64 {
            return Ok(cached_pool.clone());
        }
    }
    let total_bytes = (gb_i64 as usize).checked_mul(1usize << 30).ok_or_else(|| {
        PoolError::InvalidArgument(format!(
            "DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB={gb_i64} overflows byte count"
        ))
    })?;
    let pool = SharedMemoryPool::new(
        total_bytes,
        SharedMemoryPool::DEFAULT_MAX_BLOCKS,
        SharedMemoryPool::DEFAULT_ALIGN,
    )?;
    let arc = Arc::new(pool);
    *cache = Some((gb_i64, Some(Arc::clone(&arc))));
    Ok(Some(arc))
}

/// `get_multi_modal_pool() -> SharedTorchMemoryPool | None`.
///
/// Returns `None` gracefully (without panicking or aborting) when disabled,
/// when `DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB <= 0`, on byte-size overflow, or
/// if host memory allocation fails (logging the error).
pub fn get_multi_modal_pool() -> Option<Arc<SharedMemoryPool>> {
    match try_get_multi_modal_pool() {
        Ok(opt) => opt,
        Err(err) => {
            crate::logger::print_error_line(&format!("get_multi_modal_pool: {err}"));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique(tag: &str) -> String {
        format!("dragha_engine-test-{}-{}", tag, std::process::id())
    }

    #[test]
    fn shared_memory_create_buf_close_unlink() {
        let name = unique("basic");
        let mut shm = SharedMemory::create(&name, 16).unwrap();
        assert_eq!(shm.name, name);
        assert_eq!(shm.size, 16);
        assert!(!shm.closed);
        assert!(shm.created);

        {
            let mut buf = shm.buf().unwrap();
            assert_eq!(buf.len(), 16);
            assert!(buf.iter().all(|&b| b == 0));
            buf[0] = 0xAB;
            buf[15] = 0xCD;
        }
        assert_eq!(shm.buf().unwrap()[0], 0xAB);
        assert_eq!(shm.buf().unwrap()[15], 0xCD);

        let shm2 = SharedMemory::new(&unique("new"), true, 8).unwrap();
        assert_eq!(shm2.size, 8);

        shm.close();
        assert!(shm.closed);
        assert!(shm.buf().is_none());

        shm.unlink();
        shm.unlink();
    }

    #[test]
    fn shared_memory_named_attach_shares_bytes() {
        let name = unique("attach");
        let owner = SharedMemory::create(&name, 4).unwrap();
        owner.buf().unwrap()[0] = 42;

        let other = SharedMemory::attach(&name).unwrap();
        assert_eq!(other.size, 4);
        assert!(!other.created);
        assert_eq!(other.buf().unwrap()[0], 42);

        other.buf().unwrap()[0] = 99;
        assert_eq!(owner.buf().unwrap()[0], 99);

        other.unlink();
    }

    #[test]
    fn shared_memory_errors() {
        assert_eq!(
            SharedMemory::create("", 1).unwrap_err(),
            SharedMemoryError::InvalidName
        );
        assert_eq!(
            SharedMemory::attach("").unwrap_err(),
            SharedMemoryError::InvalidName
        );

        let name = unique("err");
        let _h = SharedMemory::create(&name, 1).unwrap();
        assert_eq!(
            SharedMemory::create(&name, 1).unwrap_err(),
            SharedMemoryError::AlreadyExists(name.clone())
        );
        let _ = SharedMemory::attach(&unique("missing")).unwrap_err();

        _h.unlink();
        assert!(matches!(
            SharedMemory::attach(&name).unwrap_err(),
            SharedMemoryError::NotFound(_)
        ));
    }

    #[test]
    fn shared_memory_new_dispatches() {
        let name = unique("dispatch");
        let _c = SharedMemory::new(&name, true, 3).unwrap();
        let a = SharedMemory::new(&name, false, 999).unwrap();
        assert_eq!(a.size, 3);
        let mut tmp = _c;
        tmp.close();
    }

    #[test]
    fn pool_construct_validation() {
        assert!(SharedMemoryPool::new(0, 2, 64).is_err());
        assert!(SharedMemoryPool::new(1024, 1, 64).is_err());
        assert!(SharedMemoryPool::new(1024, 2, 0).is_err());
        assert!(SharedMemoryPool::new(1024, 2, 3).is_err());
        assert!(SharedMemoryPool::new(1024, 2, 64).is_ok());
        assert!(SharedMemoryPool::new(
            1024,
            SharedMemoryPool::DEFAULT_MAX_BLOCKS,
            SharedMemoryPool::DEFAULT_ALIGN
        )
        .is_ok());
    }

    #[test]
    fn pool_align_up_and_checked() {
        let p = SharedMemoryPool::new(1024, 8, 64).unwrap();
        assert_eq!(p.align_up(0), 0);
        assert_eq!(p.align_up(1), 64);
        assert_eq!(p.align_up(63), 64);
        assert_eq!(p.align_up(64), 64);
        assert_eq!(p.align_up(65), 128);
        assert_eq!(p.checked_align_up(usize::MAX), None);
    }

    #[test]
    fn pool_alloc_split_and_free_merge() {
        let p = SharedMemoryPool::new(1024, 64, 64).unwrap();
        assert_eq!(p.dump_free_list(), vec![(0, 0, 1024)]);

        let a = p.alloc(64).unwrap();
        let b = p.alloc(64).unwrap();
        assert_eq!(a.offset, 0);
        assert_eq!(a.nbytes, 64);
        assert_eq!(b.offset, 64);
        assert_eq!(
            p.dump_free_list().iter().map(|t| t.2).sum::<i64>(),
            1024 - 128
        );

        assert_eq!(p.get_buffer_slice(a).unwrap().len(), 64);

        p.free(a).unwrap();
        p.free(b).unwrap();
        let free_list = p.dump_free_list();
        assert_eq!(free_list.len(), 1);
        assert_eq!((free_list[0].1, free_list[0].2), (0, 1024));
    }

    #[test]
    fn pool_o1_three_way_coalescing_and_segregated_buckets() {
        let p = SharedMemoryPool::new(4096, 64, 64).unwrap();
        let h1 = p.alloc(64).unwrap();
        let h2 = p.alloc(256).unwrap();
        let h3 = p.alloc(512).unwrap();
        let h4 = p.alloc(1024).unwrap();

        // Free h1 and h3 first (non-adjacent), keeping h2 allocated in between.
        p.free(h1).unwrap();
        p.free(h3).unwrap();
        let list = p.dump_free_list();
        assert_eq!(list.len(), 3);
        assert_eq!((list[0].1, list[0].2), (0, 64));
        assert_eq!((list[1].1, list[1].2), (320, 512));

        // Freeing h2 must coalesce both left (h1) and right (h3) in O(1).
        p.free(h2).unwrap();
        let list = p.dump_free_list();
        assert_eq!(list.len(), 2);
        assert_eq!((list[0].1, list[0].2), (0, 832));

        // Freeing h4 coalesces everything back to a single 4096-byte free block.
        p.free(h4).unwrap();
        let list = p.dump_free_list();
        assert_eq!(list.len(), 1);
        assert_eq!((list[0].1, list[0].2), (0, 4096));
    }

    #[test]
    fn pool_alloc_rounds_up_and_exact_match() {
        let p = SharedMemoryPool::new(256, 64, 64).unwrap();
        let h = p.alloc(1).unwrap();
        assert_eq!(h.nbytes, 64);
        p.free(h).unwrap();
        let h = p.alloc(256).unwrap();
        assert_eq!(h.offset, 0);
        assert_eq!(h.nbytes, 256);
        assert!(p.dump_free_list().is_empty());
        p.free(h).unwrap();
        let free_list = p.dump_free_list();
        assert_eq!(free_list.len(), 1);
        assert_eq!((free_list[0].1, free_list[0].2), (0, 256));
    }

    #[test]
    fn pool_out_of_memory_and_double_free() {
        let p = SharedMemoryPool::new(128, 64, 64).unwrap();
        let h = p.alloc(64).unwrap();
        let h2 = p.alloc(64).unwrap();
        assert!(matches!(
            p.alloc(1).unwrap_err(),
            PoolError::OutOfMemory { .. }
        ));
        p.free(h).unwrap();
        p.free(h2).unwrap();
        assert!(matches!(
            p.free(h2).unwrap_err(),
            PoolError::NotAllocated(_)
        ));
        assert!(p.alloc(0).is_err());
    }

    #[test]
    fn pool_get_buffer_slice_shares_and_validates() {
        let mut p = SharedMemoryPool::new(256, 64, 64).unwrap();
        let h = p.alloc(64).unwrap();
        p.get_buffer_slice_mut(h).unwrap().fill(0xFF);
        assert!(p.get_buffer_slice(h).unwrap().iter().all(|&b| b == 0xFF));
        assert_eq!(
            &p.buffer()[h.offset..h.offset + 4],
            [0xFF, 0xFF, 0xFF, 0xFF].as_slice()
        );

        let mut stale = h;
        stale.offset += 1;
        assert!(matches!(
            p.get_buffer_slice(stale).unwrap_err(),
            PoolError::StaleOffset { .. }
        ));
        let bad = BlockHandle {
            block_id: p.max_blocks + 5,
            offset: 0,
            nbytes: 1,
        };
        assert!(matches!(
            p.get_buffer_slice(bad).unwrap_err(),
            PoolError::InvalidHandle(_)
        ));
    }

    #[test]
    fn multi_modal_pool_handles_zero_disabled_and_overflow_without_panic() {
        let prev_use = std::env::var("DRAGHAENGINE_USE_MULTIMODAL_POOL").ok();
        let prev_gb = std::env::var("DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB").ok();

        std::env::set_var("DRAGHAENGINE_USE_MULTIMODAL_POOL", "0");
        Envs::refresh_cache();
        assert!(get_multi_modal_pool().is_none());

        std::env::set_var("DRAGHAENGINE_USE_MULTIMODAL_POOL", "1");
        std::env::set_var("DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB", "0");
        Envs::refresh_cache();
        assert!(get_multi_modal_pool().is_none());

        std::env::set_var("DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB", "999999999999");
        Envs::refresh_cache();
        assert!(try_get_multi_modal_pool().is_err());
        assert!(get_multi_modal_pool().is_none());

        match prev_use {
            Some(v) => std::env::set_var("DRAGHAENGINE_USE_MULTIMODAL_POOL", v),
            None => std::env::remove_var("DRAGHAENGINE_USE_MULTIMODAL_POOL"),
        }
        match prev_gb {
            Some(v) => std::env::set_var("DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB", v),
            None => std::env::remove_var("DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB"),
        }
        Envs::refresh_cache();
    }

    #[test]
    fn shared_memory_create_oom_returns_out_of_memory() {
        let name = unique("oom");
        assert_eq!(
            SharedMemory::create(&name, usize::MAX).unwrap_err(),
            SharedMemoryError::OutOfMemory
        );
    }

    #[test]
    fn pool_free_rejects_stale_handle_after_coalesce_and_reuse() {
        let p = SharedMemoryPool::new(1024, 64, 64).unwrap();
        let a = p.alloc(64).unwrap();
        let b = p.alloc(64).unwrap();
        let c = p.alloc(64).unwrap();

        // Free b, then free a so blocks 1+2 coalesce and b's metadata block_id is recycled.
        p.free(b).unwrap();
        p.free(a).unwrap();

        let d = p.alloc(128).unwrap();
        p.free(d).unwrap();

        let e = p.alloc(64).unwrap();
        assert_eq!(e.block_id, b.block_id);
        assert_ne!(e.offset, b.offset);

        // Passing stale handle `b` must return StaleOffset and leave live allocation `e` intact.
        assert!(matches!(
            p.free(b).unwrap_err(),
            PoolError::StaleOffset { .. }
        ));
        assert_eq!(p.get_buffer_slice(e).unwrap().len(), 64);

        // Stale size with matching block_id and offset must return StaleSize and keep `e` valid.
        let mut wrong_size = e;
        wrong_size.nbytes += 64;
        assert!(matches!(
            p.free(wrong_size).unwrap_err(),
            PoolError::StaleSize { .. }
        ));
        assert_eq!(p.get_buffer_slice(e).unwrap().len(), 64);

        p.free(e).unwrap();
        p.free(c).unwrap();
    }
}
