//! KV-cache block manager and pluggable free-block allocators.
//! Port of `csrc/engine/block_allocator.{hpp,cpp}` and `csrc/engine/block_manager.hpp`.
//!
//! GPU block 0 is reserved/unused, so id 0 means "empty".
//! [`FreeBlockAllocator`] provides `"freelist"` ([`FifoBlockAllocator`]) and
//! `"buddy"` ([`BuddyBlockAllocator`]) allocation strategies. [`BlockManager`]
//! tracks per-block reference counts and `AllocStatus` checks; the C++
//! `Lockable` is modeled with `std::sync::Mutex` via [`BlockManagerMutexAcquire`].

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use super::sequence::Sequence;
use super::sequence::SequenceStatus;
use crate::model_executor::models::qwen4::kv_cache::{
    HybridStateGeometry, HybridStateSnapshot, PrefixCachePolicy,
};

/// Retention priority assigned to KV blocks and segment cache entries.
/// Shallow shared prefixes (system prompts, tool schemas) receive higher
/// priority than ephemeral tool outputs so deep 1-off leaf turns evict first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum RetentionPriority {
    Ephemeral = 0,
    Normal = 1,
    High = 2,
    SystemPinned = 3,
}

impl Default for RetentionPriority {
    fn default() -> Self {
        Self::Normal
    }
}

/// Victim selection policy for [`KvSegmentCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Strict FIFO eviction order.
    Fifo,
    /// Prefix-depth, retention-priority, and LRU-K frequency/recency eviction.
    LruKPrefixDepth { k: usize },
}

impl Default for EvictionPolicy {
    fn default() -> Self {
        Self::LruKPrefixDepth { k: 2 }
    }
}

/// Metadata emitted when a KV block is evicted from VRAM cache, enabling
/// secondary Host-RAM KV offload demotion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvictedKvBlock {
    pub key: u64,
    pub is_suffix: bool,
    pub block_id: usize,
    pub prefix_depth: usize,
    pub priority: RetentionPriority,
    pub hit_count: u64,
}

/// `AllocStatus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocStatus {
    Ok,
    Later,
    Never,
}

/// Strategy trait for physical KV block ID allocation.
///
/// Block 0 is reserved/unused; `last` in `allocate_next` is `0` (no
/// predecessor) or an already-allocated block ID.
pub trait FreeBlockAllocator: Send {
    fn allocate_batch(&mut self, count: usize) -> Vec<usize>;
    fn allocate_next(&mut self, last: usize) -> usize;
    fn free_batch(&mut self, block_ids: &[usize]);
    fn free(&mut self, block_id: usize) {
        self.free_batch(&[block_id]);
    }
}

/// FIFO free-list allocator (`"freelist"`).
#[derive(Debug)]
pub struct FifoBlockAllocator {
    next: Vec<usize>,
    head: usize,
    tail: usize,
}

impl FifoBlockAllocator {
    pub fn new(n: usize) -> Self {
        assert!(n > 1, "GPU blocks too few: {n}");
        let mut next = vec![0usize; n];
        for (i, slot) in next.iter_mut().enumerate().take(n - 1).skip(1) {
            *slot = i + 1;
        }
        Self {
            next,
            head: 1,
            tail: n - 1,
        }
    }
}

impl FreeBlockAllocator for FifoBlockAllocator {
    fn allocate_batch(&mut self, count: usize) -> Vec<usize> {
        let mut result = Vec::with_capacity(count);
        for _ in 0..count {
            assert!(self.head != 0, "no free blocks");
            let block_id = self.head;
            self.head = self.next[block_id];
            if self.head == 0 {
                self.tail = 0;
            }
            self.next[block_id] = 0;
            result.push(block_id);
        }
        result
    }

    fn allocate_next(&mut self, _last: usize) -> usize {
        self.allocate_batch(1)[0]
    }

    fn free_batch(&mut self, block_ids: &[usize]) {
        let mut count = block_ids.len();
        while count > 0 {
            count -= 1;
            let block_id = block_ids[count];
            if self.tail != 0 {
                self.next[self.tail] = block_id;
            } else {
                self.head = block_id;
            }
            self.tail = block_id;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BuddyBlock {
    next: usize,
    prev: usize,
    order: i32,
}

impl Default for BuddyBlock {
    fn default() -> Self {
        Self {
            next: 0,
            prev: 0,
            order: -1,
        }
    }
}

#[inline]
fn ilog2(x: usize) -> usize {
    debug_assert!(x > 0);
    (usize::BITS - 1 - x.leading_zeros()) as usize
}

/// Buddy allocator (`"buddy"`) that maximizes contiguous runs and coalesces
/// buddy pairs on free.
#[derive(Debug)]
pub struct BuddyBlockAllocator {
    num_blocks: usize,
    num_orders: usize,
    /// `[0..num_blocks)` are block nodes; `[num_blocks..num_blocks + num_orders)`
    /// are circular doubly-linked sentinel heads per order `2^order`.
    blocks: Vec<BuddyBlock>,
}

impl BuddyBlockAllocator {
    pub fn new(n: usize) -> Self {
        assert!(n > 1, "GPU blocks too few: {n}");
        assert!(n <= i32::MAX as usize / 2, "too many blocks: {n}");
        let num_orders = (usize::BITS - (n - 1).leading_zeros()) as usize;
        let mut blocks = vec![BuddyBlock::default(); n + num_orders];
        for order in 0..num_orders {
            let head = n + order;
            blocks[head].next = head;
            blocks[head].prev = head;
        }
        let mut alloc = Self {
            num_blocks: n,
            num_orders,
            blocks,
        };
        alloc.insert_range(1, n);
        alloc
    }

    fn list_add(&mut self, i: usize, order: usize) {
        assert!(
            self.blocks[i].order == -1 && self.blocks[i].next == 0 && self.blocks[i].prev == 0
        );
        let head = self.num_blocks + order;
        self.blocks[i].order = order as i32;
        let prev = self.blocks[head].prev;
        self.blocks[i].prev = prev;
        self.blocks[i].next = head;
        self.blocks[prev].next = i;
        self.blocks[head].prev = i;
    }

    fn list_del(&mut self, i: usize) {
        assert!(self.blocks[i].order >= 0, "not a free block head");
        let next = self.blocks[i].next;
        let prev = self.blocks[i].prev;
        self.blocks[next].prev = prev;
        self.blocks[prev].next = next;
        self.blocks[i].prev = 0;
        self.blocks[i].next = 0;
        self.blocks[i].order = -1;
    }

    fn insert_range(&mut self, mut start: usize, end: usize) {
        while start < end {
            let order = (start.trailing_zeros() as usize).min(ilog2(end - start));
            self.list_add(start, order);
            start += 1usize << order;
        }
    }

    fn largest_free_block(&self) -> usize {
        for order in (0..self.num_orders).rev() {
            let head = self.num_blocks + order;
            if self.blocks[head].next != head {
                return self.blocks[head].next;
            }
        }
        panic!("no free blocks");
    }

    fn take_prefix(&mut self, start: usize, count: usize) {
        let order = self.blocks[start].order;
        assert!(order >= 0 && count > 0 && count <= (1usize << order));
        let end = start + (1usize << order);
        self.list_del(start);
        self.insert_range(start + count, end);
    }

    fn free_order(&mut self, mut block_id: usize, mut order: usize) {
        while order < self.num_orders {
            let buddy = block_id ^ (1usize << order);
            if buddy == 0 || buddy >= self.num_blocks || self.blocks[buddy].order != order as i32 {
                break;
            }
            self.list_del(buddy);
            block_id = block_id.min(buddy);
            order += 1;
        }
        self.list_add(block_id, order);
    }
}

impl FreeBlockAllocator for BuddyBlockAllocator {
    fn allocate_batch(&mut self, mut count: usize) -> Vec<usize> {
        let mut result = Vec::with_capacity(count);
        let mut start = 0usize;
        while count > 0 {
            if start >= self.num_blocks || self.blocks[start].order < 0 {
                start = self.largest_free_block();
            }
            let order = self.blocks[start].order as usize;
            let taken = count.min(1usize << order);
            self.take_prefix(start, taken);
            for i in 0..taken {
                result.push(start + i);
            }
            start += taken;
            count -= taken;
        }
        result
    }

    fn allocate_next(&mut self, last: usize) -> usize {
        let start = if last > 0 && last < self.num_blocks - 1 && self.blocks[last + 1].order >= 0 {
            last + 1
        } else {
            self.largest_free_block()
        };
        self.take_prefix(start, 1);
        start
    }

    fn free_batch(&mut self, block_ids: &[usize]) {
        let count = block_ids.len();
        let mut i = 0;
        while i < count {
            let mut start = block_ids[i];
            while i + 1 < count && block_ids[i + 1] == block_ids[i] + 1 {
                i += 1;
            }
            let end = block_ids[i] + 1;
            while start < end {
                let order = (start.trailing_zeros() as usize).min(ilog2(end - start));
                self.free_order(start, order);
                start += 1usize << order;
            }
            i += 1;
        }
    }
}

/// Lowest-ID-first free-block allocator (`"min_id"`).
///
/// Keeps allocated physical block IDs tightly packed near the low end of
/// `[1, n)` by recycling freed IDs via a min-heap before bumping `next_fresh`.
/// Prevents elastic KV (`DRAGHAENGINE_KV_ELASTIC_GROWTH=1`) from leaking physical
/// VRAM across repeated request waves when only a bounded working set is live.
#[derive(Debug)]
pub struct MinIdBlockAllocator {
    num_blocks: usize,
    next_fresh: usize,
    recycled: BinaryHeap<Reverse<usize>>,
}

impl MinIdBlockAllocator {
    pub fn new(n: usize) -> Self {
        assert!(n > 1, "GPU blocks too few: {n}");
        Self {
            num_blocks: n,
            next_fresh: 1,
            recycled: BinaryHeap::new(),
        }
    }

    #[inline]
    fn allocate_one(&mut self) -> usize {
        if let Some(Reverse(id)) = self.recycled.pop() {
            return id;
        }
        assert!(self.next_fresh < self.num_blocks, "no free blocks");
        let id = self.next_fresh;
        self.next_fresh += 1;
        id
    }
}

impl FreeBlockAllocator for MinIdBlockAllocator {
    fn allocate_batch(&mut self, count: usize) -> Vec<usize> {
        let mut result = Vec::with_capacity(count);
        for _ in 0..count {
            result.push(self.allocate_one());
        }
        result
    }

    fn allocate_next(&mut self, _last: usize) -> usize {
        self.allocate_one()
    }

    fn free_batch(&mut self, block_ids: &[usize]) {
        for &block_id in block_ids {
            debug_assert!(block_id > 0 && block_id < self.next_fresh);
            self.recycled.push(Reverse(block_id));
        }
    }
}

/// Construct a [`FreeBlockAllocator`] for `"freelist"`, `"buddy"`, or `"min_id"`.
pub fn make_block_allocator(n: usize, allocator: &str) -> Box<dyn FreeBlockAllocator> {
    assert!(n > 1, "GPU blocks too few: {n}");
    match allocator {
        "freelist" => Box::new(FifoBlockAllocator::new(n)),
        "buddy" => Box::new(BuddyBlockAllocator::new(n)),
        "min_id" => Box::new(MinIdBlockAllocator::new(n)),
        _ => panic!("unknown block allocator: {allocator}"),
    }
}

/// `BlockManager`.
pub struct BlockManager {
    pub num_blocks: usize,
    allocator: Box<dyn FreeBlockAllocator>,
    ref_counts: Vec<i32>,
    num_free_blocks: usize,
    block_priorities: Vec<RetentionPriority>,
    cached_prefix_hashes: HashMap<u64, usize>,
    host_offload_hashes: HashSet<u64>,
}

impl BlockManager {
    pub fn new(num_blocks: usize) -> BlockManager {
        Self::with_allocator(num_blocks, "freelist")
    }

    pub fn with_allocator(num_blocks: usize, allocator: &str) -> BlockManager {
        let alloc = make_block_allocator(num_blocks, allocator);
        BlockManager {
            num_blocks,
            allocator: alloc,
            ref_counts: vec![0; num_blocks],
            num_free_blocks: num_blocks - 1,
            block_priorities: vec![RetentionPriority::Normal; num_blocks],
            cached_prefix_hashes: HashMap::new(),
            host_offload_hashes: HashSet::new(),
        }
    }

    pub fn reset(&mut self) {
        assert_eq!(
            self.num_free_blocks,
            self.num_blocks - 1,
            "still some blocks in use when reset"
        );
    }

    /// Number of physical blocks currently referenced (in-use or prefix-pinned),
    /// excluding the reserved block 0.
    pub fn num_in_use_blocks(&self) -> usize {
        self.num_blocks
            .saturating_sub(1)
            .saturating_sub(self.num_free_blocks)
    }

    /// Highest physical block ID with a live reference (0 when none).
    pub fn max_in_use_block_id(&self) -> usize {
        self.ref_counts
            .iter()
            .enumerate()
            .rev()
            .find(|&(id, &rc)| id > 0 && rc > 0)
            .map(|(id, _)| id)
            .unwrap_or(0)
    }

    pub fn can_allocate_nolock(&self, to_allocate_blocks: usize) -> AllocStatus {
        if to_allocate_blocks >= self.num_blocks {
            return AllocStatus::Never;
        }
        if self.num_free_blocks >= to_allocate_blocks {
            AllocStatus::Ok
        } else {
            AllocStatus::Later
        }
    }

    pub fn allocate_batch_nolock(&mut self, count: usize) -> Vec<usize> {
        self.check_count(count);
        let blocks = self.allocator.allocate_batch(count);
        self.claim_blocks(&blocks);
        blocks
    }

    pub fn allocate_nolock(&mut self, to_allocate_blocks: usize) -> Vec<usize> {
        self.allocate_batch_nolock(to_allocate_blocks)
    }

    /// `free_blocks_nolock`: batched decrement with contiguous `free_batch` for runs reaching 0.
    pub fn free_blocks_nolock(&mut self, block_ids: &[usize]) {
        let mut end = block_ids.len();
        while end > 0 {
            let mut start = end;
            while start > 0 {
                let block_id = block_ids[start - 1];
                self.check_live(block_id);
                self.ref_counts[block_id] -= 1;
                if self.ref_counts[block_id] != 0 {
                    break;
                }
                start -= 1;
            }
            if start < end {
                for &bid in &block_ids[start..end] {
                    self.block_priorities[bid] = RetentionPriority::Normal;
                }
                self.allocator.free_batch(&block_ids[start..end]);
                self.num_free_blocks += end - start;
            }
            if start == 0 {
                break;
            }
            end = start - 1; // Skip the shared block already decremented above.
        }
    }

    pub fn pin_blocks_nolock(&mut self, block_ids: &[usize]) {
        for &block_id in block_ids {
            self.pin_single_nolock(block_id);
        }
    }

    pub fn pin_block(&mut self, block_id: usize) {
        self.pin_single_nolock(block_id);
    }

    pub fn can_allocate_single_nolock(&self) -> bool {
        self.num_free_blocks >= 1
    }

    pub fn allocate_single_nolock(&mut self) -> usize {
        self.allocate_next_nolock(0)
    }

    pub fn allocate_next_nolock(&mut self, last: usize) -> usize {
        self.check_count(1);
        if last > 0 {
            self.check_live(last);
        }
        let result = self.allocator.allocate_next(last);
        self.claim_blocks(&[result]);
        result
    }

    pub fn free_single_nolock(&mut self, block_id: usize) {
        self.check_live(block_id);
        self.ref_counts[block_id] -= 1;
        if self.ref_counts[block_id] == 0 {
            self.block_priorities[block_id] = RetentionPriority::Normal;
            self.allocator.free_batch(&[block_id]);
            self.num_free_blocks += 1;
        }
    }

    pub fn pin_single_nolock(&mut self, block_id: usize) {
        self.check_live(block_id);
        self.ref_counts[block_id] += 1;
    }

    pub fn is_shared_nolock(&self, block_id: usize) -> bool {
        self.check_live(block_id);
        self.ref_counts[block_id] > 1
    }

    pub fn is_live_nolock(&self, block_id: usize) -> bool {
        block_id > 0 && block_id < self.num_blocks && self.ref_counts[block_id] > 0
    }

    pub fn get_num_free_blocks(&self) -> usize {
        self.num_free_blocks
    }

    /// Assign a [`RetentionPriority`] hint to a physical KV block.
    pub fn set_block_priority(&mut self, block_id: usize, priority: RetentionPriority) {
        if block_id > 0 && block_id < self.num_blocks {
            self.block_priorities[block_id] = priority;
        }
    }

    /// Return the current [`RetentionPriority`] hint for `block_id`.
    pub fn block_priority(&self, block_id: usize) -> RetentionPriority {
        self.block_priorities
            .get(block_id)
            .copied()
            .unwrap_or(RetentionPriority::Normal)
    }

    /// Register a rolling prefix-chain hash as resident in VRAM at `block_id`.
    pub fn register_prefix_hash(&mut self, prefix_hash: u64, block_id: usize) {
        self.cached_prefix_hashes.insert(prefix_hash, block_id);
    }

    /// Remove a rolling prefix-chain hash from the VRAM index.
    pub fn unregister_prefix_hash(&mut self, prefix_hash: u64) {
        self.cached_prefix_hashes.remove(&prefix_hash);
    }

    /// Record a prefix-chain hash as resident in the Host-RAM secondary tier.
    pub fn register_host_prefix_hash(&mut self, prefix_hash: u64) {
        self.host_offload_hashes.insert(prefix_hash);
    }

    /// Remove a prefix-chain hash from the Host-RAM secondary tier index.
    pub fn unregister_host_prefix_hash(&mut self, prefix_hash: u64) {
        self.host_offload_hashes.remove(&prefix_hash);
    }

    /// True if `prefix_hash` is cached in VRAM or Host-RAM secondary tier.
    pub fn has_cached_prefix_hash(&self, prefix_hash: u64) -> bool {
        self.cached_prefix_hashes.contains_key(&prefix_hash)
            || self.host_offload_hashes.contains(&prefix_hash)
    }

    /// True if `prefix_hash` is currently resident in VRAM.
    pub fn has_vram_prefix_hash(&self, prefix_hash: u64) -> bool {
        self.cached_prefix_hashes.contains_key(&prefix_hash)
    }

    /// Count leading full blocks of `token_ids` matching cached prefix hashes
    /// across VRAM and Host-RAM tiers (used by LPM scheduling).
    pub fn longest_cached_prefix_blocks(&self, token_ids: &[i32], block_size: usize) -> usize {
        let bs = block_size.max(1);
        let full_blocks = token_ids.len() / bs;
        let mut rolling = KvSegmentCache::PREFIX_ROLE_TAG;
        let mut matched = 0usize;
        for idx in 0..full_blocks {
            let slice = &token_ids[idx * bs..(idx + 1) * bs];
            rolling = hash_token_block(slice, rolling);
            if self.has_cached_prefix_hash(rolling) {
                matched += 1;
            } else {
                break;
            }
        }
        matched
    }

    /// Count leading full blocks of `token_ids` currently resident in VRAM.
    pub fn longest_vram_prefix_blocks(&self, token_ids: &[i32], block_size: usize) -> usize {
        let bs = block_size.max(1);
        let full_blocks = token_ids.len() / bs;
        let mut rolling = KvSegmentCache::PREFIX_ROLE_TAG;
        let mut matched = 0usize;
        for idx in 0..full_blocks {
            let slice = &token_ids[idx * bs..(idx + 1) * bs];
            rolling = hash_token_block(slice, rolling);
            if self.has_vram_prefix_hash(rolling) {
                matched += 1;
            } else {
                break;
            }
        }
        matched
    }

    fn check_live(&self, block_id: usize) {
        assert!(block_id > 0 && block_id < self.num_blocks);
        assert!(self.ref_counts[block_id] > 0, "block is not allocated");
    }

    fn check_count(&self, count: usize) {
        assert!(count <= self.num_free_blocks, "insufficient free blocks");
    }

    fn claim_blocks(&mut self, blocks: &[usize]) {
        for &block_id in blocks {
            assert!(
                block_id > 0 && block_id < self.num_blocks && self.ref_counts[block_id] == 0,
                "allocator returned an unavailable block"
            );
            self.ref_counts[block_id] = 1;
        }
        self.num_free_blocks -= blocks.len();
    }
}

/// `BlockManagerMutexAcquire`. Locks `block_manager` then `state_manager`.
pub struct BlockManagerMutexAcquire {
    pub block_manager: Arc<Mutex<BlockManager>>,
    pub state_manager: Option<Arc<Mutex<BlockManager>>>,
    // Keep lock guards alive for the lifetime; ordering enforced at construction.
}

impl BlockManagerMutexAcquire {
    pub fn new(
        block_manager: Arc<Mutex<BlockManager>>,
        state_manager: Option<Arc<Mutex<BlockManager>>>,
    ) -> Self {
        BlockManagerMutexAcquire {
            block_manager,
            state_manager,
        }
    }

    /// `allocate_seq`: allocate blocks (+ state) assuming sufficient resources.
    pub fn allocate_seq(&self, seq: &mut Sequence) {
        let num_blocks = seq.get_num_blocks();
        let block_table = self
            .block_manager
            .lock()
            .unwrap()
            .allocate_nolock(num_blocks);
        seq.cache.block_table = block_table;
        if let Some(state_manager) = &self.state_manager {
            let state_id = state_manager.lock().unwrap().allocate_single_nolock();
            seq.cache.state_id = state_id as i64;
        }
    }

    /// `try_allocate_seq`.
    pub fn try_allocate_seq(&self, seq: &mut Sequence) -> bool {
        assert_eq!(
            seq.schedule.status,
            SequenceStatus::Waiting,
            "status {:?}",
            seq.schedule.status
        );
        assert!(seq.cache.block_table.is_empty(), "Block table not empty");
        if self.state_manager.is_some() {
            assert_eq!(seq.cache.state_id, -1, "state already allocated");
        }
        let num_blocks = seq.get_num_blocks();
        let state_alloc_status = match &self.state_manager {
            Some(sm) => sm.lock().unwrap().can_allocate_single_nolock(),
            None => true,
        };
        let block_alloc_status = self
            .block_manager
            .lock()
            .unwrap()
            .can_allocate_nolock(num_blocks);
        if block_alloc_status != AllocStatus::Ok || !state_alloc_status {
            assert!(
                block_alloc_status != AllocStatus::Never,
                "can never allocate {num_blocks} blocks"
            );
            return false;
        }
        self.allocate_seq(seq);
        true
    }
}

/// Statistics returned by [`BlockManager::compact_middle_blocks`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompactionStats {
    /// Physical KV blocks freed from the evicted middle segment.
    pub freed_middle_blocks: usize,
    /// Newly allocated KV blocks holding collapsed summary tokens.
    pub allocated_summary_blocks: usize,
    /// Suffix KV blocks preserved in-place without prefill recomputation.
    pub reused_suffix_blocks: usize,
    /// Number of suffix tokens saved from prefill recomputation.
    pub saved_prefill_tokens: usize,
    /// Net position offset applied to retained suffix tokens (`summary_len - dropped_len`).
    pub suffix_pos_delta: isize,
}

/// Prefix + suffix block match result from [`KvSegmentCache::match_prefix_and_suffix`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SegmentMatch {
    /// Number of contiguous leading full blocks matched from cache.
    pub prefix_blocks: usize,
    /// Number of contiguous trailing full blocks matched from cache (disjoint from prefix).
    pub suffix_blocks: usize,
    /// Block IDs (pinned by the caller on match) for matched prefix then suffix blocks.
    pub matched_prefix_ids: Vec<usize>,
    pub matched_suffix_ids: Vec<usize>,
    /// Total tokens covered by cached prefix + suffix blocks.
    pub saved_tokens: usize,
}

/// Telemetry counters for [`KvSegmentCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvSegmentCacheStats {
    pub prefix_hits: usize,
    pub suffix_hits: usize,
    pub saved_prefill_tokens: usize,
    pub cached_entries: usize,
}

/// 64-bit SplitMix-seeded FNV-1a hash of a token-ID slice for segment block lookup.
#[inline]
pub fn hash_token_block(tokens: &[i32], role_tag: u64) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325 ^ role_tag;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h ^= tokens.len() as u64;
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Compute rolling prefix-chain hashes for each complete block in `token_ids`.
pub fn compute_prefix_hashes(token_ids: &[i32], block_size: usize) -> Vec<u64> {
    let bs = block_size.max(1);
    let full_blocks = token_ids.len() / bs;
    let mut hashes = Vec::with_capacity(full_blocks);
    let mut rolling_prefix = KvSegmentCache::PREFIX_ROLE_TAG;
    for idx in 0..full_blocks {
        let slice = &token_ids[idx * bs..(idx + 1) * bs];
        rolling_prefix = hash_token_block(slice, rolling_prefix);
        hashes.push(rolling_prefix);
    }
    hashes
}

#[derive(Clone, Debug)]
struct SegmentEntry {
    block_id: usize,
    prefix_depth: usize,
    priority: RetentionPriority,
    hit_count: u64,
    recent_accesses: VecDeque<u64>,
    insert_seq: u64,
}

impl SegmentEntry {
    fn touch(&mut self, access_seq: u64, k: usize) {
        self.hit_count = self.hit_count.saturating_add(1);
        let cap = k.max(1);
        if self.recent_accesses.len() >= cap {
            self.recent_accesses.pop_front();
        }
        self.recent_accesses.push_back(access_seq);
    }

    fn kth_access(&self, k: usize) -> u64 {
        let k = k.max(1);
        if self.recent_accesses.len() < k {
            0
        } else {
            self.recent_accesses[self.recent_accesses.len() - k]
        }
    }

    fn last_access(&self) -> u64 {
        self.recent_accesses.back().copied().unwrap_or(0)
    }

    /// Lower score = evicted sooner. Preserves higher RetentionPriority,
    /// multi-hit (LRU-K) blocks, and shallower prefix blocks.
    fn retention_score(&self, k: usize) -> (u8, u8, usize, u64, u64, u64) {
        let hit_tier = u8::from(self.hit_count >= k.max(1) as u64);
        let inv_depth = usize::MAX - self.prefix_depth;
        (
            self.priority as u8,
            hit_tier,
            inv_depth,
            self.kth_access(k),
            self.last_access(),
            self.insert_seq,
        )
    }
}

/// Content-addressed prefix KV block cache with prefix-depth & LRU-K retention
/// priority eviction.
///
/// Middle compaction and suffix reuse are disabled for Qwen4's hybrid GDN+QSA
/// cache because mutating or reusing non-prefix segments invalidates causal GDN
/// recurrent state. Prefix hits remain fail-closed (`allow_prefix_hit() == false`)
/// until [`HybridStateSnapshot`] checkpoints are wired.
#[derive(Debug)]
pub struct KvSegmentCache {
    max_entries: usize,
    policy: EvictionPolicy,
    cache_policy: PrefixCachePolicy,
    /// Prefix chain hash -> pinned physical block ID.
    prefix_map: HashMap<u64, usize>,
    /// Prefix chain hash -> Pool B recurrent state snapshot checkpoint.
    state_snapshots: HashMap<u64, HybridStateSnapshot>,
    /// Per-entry metadata for LRU-K / priority / prefix-depth eviction.
    entries: HashMap<u64, SegmentEntry>,
    /// FIFO insertion order `(key, block_id)`.
    fifo: VecDeque<(u64, usize)>,
    access_clock: u64,
    insert_clock: u64,
    evictions: usize,
    evicted_blocks: Vec<EvictedKvBlock>,
    /// When true, evicted blocks stay pinned until the engine demotes them to
    /// the host KV tier and explicitly frees them (prevents allocator reuse
    /// racing the D2H copy). Default false preserves immediate-free semantics.
    defer_evicted_free: bool,
    pub prefix_hits: usize,
    pub suffix_hits: usize,
    pub saved_prefill_tokens: usize,
}

impl Default for KvSegmentCache {
    fn default() -> Self {
        Self::new(4096)
    }
}

impl KvSegmentCache {
    pub const PREFIX_ROLE_TAG: u64 = 0x5052_4546_4958_3031;
    pub const SUFFIX_ROLE_TAG: u64 = 0x5355_4646_4958_3032;

    pub fn new(max_entries: usize) -> Self {
        Self::with_policy(max_entries, EvictionPolicy::default())
    }

    pub fn with_policy(max_entries: usize, policy: EvictionPolicy) -> Self {
        Self {
            max_entries: max_entries.max(1),
            policy,
            cache_policy: PrefixCachePolicy::default(),
            prefix_map: HashMap::new(),
            state_snapshots: HashMap::new(),
            entries: HashMap::new(),
            fifo: VecDeque::new(),
            access_clock: 0,
            insert_clock: 0,
            evictions: 0,
            evicted_blocks: Vec::new(),
            defer_evicted_free: false,
            prefix_hits: 0,
            suffix_hits: 0,
            saved_prefill_tokens: 0,
        }
    }

    pub fn policy(&self) -> EvictionPolicy {
        self.policy
    }

    /// Defer freeing evicted blocks until the caller drains them via
    /// `drain_evicted_blocks`, demotes the payload to host RAM/disk, and
    /// frees each `EvictedKvBlock::block_id` itself. Must be set before any
    /// eviction occurs.
    pub fn set_defer_evicted_free(&mut self, defer: bool) {
        self.defer_evicted_free = defer;
    }

    /// True when evicted blocks are retained pinned for host offload.
    pub fn defers_evicted_free(&self) -> bool {
        self.defer_evicted_free
    }

    pub fn cache_policy(&self) -> PrefixCachePolicy {
        self.cache_policy
    }

    /// Returns `true` only when hybrid state checkpointing is enabled and all
    /// state-invalidating modes (`compact_middle_blocks`, `suffix_map`) are off.
    pub fn allow_prefix_hit(&self) -> bool {
        self.cache_policy.allow_prefix_hit()
    }

    /// Update the hybrid prefix cache admission policy (rejects enabling
    /// `compact_middle_blocks` or `suffix_map`).
    pub fn set_cache_policy(&mut self, policy: PrefixCachePolicy) -> Result<(), String> {
        policy.validate()?;
        self.cache_policy = policy;
        Ok(())
    }

    /// Attach a [`HybridStateSnapshot`] checkpoint for `prefix_hash`.
    pub fn register_state_snapshot(&mut self, prefix_hash: u64, snapshot: HybridStateSnapshot) {
        self.state_snapshots.insert(prefix_hash, snapshot);
    }

    pub fn state_snapshot(&self, prefix_hash: u64) -> Option<&HybridStateSnapshot> {
        self.state_snapshots.get(&prefix_hash)
    }

    pub fn has_complete_state_snapshot(
        &self,
        prefix_hash: u64,
        geometry: &HybridStateGeometry,
    ) -> bool {
        self.state_snapshots
            .get(&prefix_hash)
            .is_some_and(|snap| snap.is_complete(geometry))
    }

    pub fn evictions(&self) -> usize {
        self.evictions
    }

    /// Drain evicted block metadata (for Host-RAM secondary offload demotion).
    pub fn drain_evicted_blocks(&mut self) -> Vec<EvictedKvBlock> {
        std::mem::take(&mut self.evicted_blocks)
    }

    pub fn stats(&self) -> KvSegmentCacheStats {
        KvSegmentCacheStats {
            prefix_hits: self.prefix_hits,
            suffix_hits: self.suffix_hits,
            saved_prefill_tokens: self.saved_prefill_tokens,
            cached_entries: self.prefix_map.len(),
        }
    }

    fn next_access(&mut self) -> u64 {
        self.access_clock = self.access_clock.saturating_add(1);
        self.access_clock
    }

    fn lru_k(&self) -> usize {
        match self.policy {
            EvictionPolicy::Fifo => 1,
            EvictionPolicy::LruKPrefixDepth { k } => k.max(1),
        }
    }

    fn touch_entry(&mut self, key: u64) {
        let clk = self.next_access();
        let k = self.lru_k();
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.touch(clk, k);
        }
    }

    fn remove_entry(&mut self, bm: &mut BlockManager, key: u64) -> Option<EvictedKvBlock> {
        let entry = self.entries.remove(&key)?;
        self.state_snapshots.remove(&key);
        let removed_blk = if self.prefix_map.get(&key).copied() == Some(entry.block_id) {
            self.prefix_map.remove(&key);
            bm.unregister_prefix_hash(key);
            Some(entry.block_id)
        } else {
            None
        };
        if let Some(blk) = removed_blk {
            if !self.defer_evicted_free {
                bm.free_single_nolock(blk);
            }
            self.evictions += 1;
            let ev = EvictedKvBlock {
                key,
                is_suffix: false,
                block_id: blk,
                prefix_depth: entry.prefix_depth,
                priority: entry.priority,
                hit_count: entry.hit_count,
            };
            self.evicted_blocks.push(ev.clone());
            return Some(ev);
        }
        None
    }

    fn evict_one(&mut self, bm: &mut BlockManager) -> Option<EvictedKvBlock> {
        match self.policy {
            EvictionPolicy::Fifo => {
                while let Some((key, blk)) = self.fifo.pop_front() {
                    let active = self.prefix_map.get(&key).copied() == Some(blk);
                    if active {
                        return self.remove_entry(bm, key);
                    }
                }
                None
            }
            EvictionPolicy::LruKPrefixDepth { k } => {
                let k = k.max(1);
                let victim = self
                    .entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.retention_score(k))
                    .map(|(&key, _)| key);
                let key = victim?;
                self.remove_entry(bm, key)
            }
        }
    }

    fn evict_if_full(&mut self, bm: &mut BlockManager) {
        while self.entries.len() >= self.max_entries {
            if self.evict_one(bm).is_none() {
                break;
            }
        }
    }

    /// Evict lowest-retention cache entries until `bm.get_num_free_blocks() >= target_free_blocks`
    /// or the cache is empty. Returns the evicted block descriptors (for Host-RAM offload).
    pub fn evict_under_pressure(
        &mut self,
        bm: &mut BlockManager,
        target_free_blocks: usize,
    ) -> Vec<EvictedKvBlock> {
        let mut evicted = Vec::new();
        while bm.get_num_free_blocks() < target_free_blocks && !self.entries.is_empty() {
            match self.evict_one(bm) {
                Some(ev) => evicted.push(ev),
                None => break,
            }
        }
        evicted
    }

    fn insert_entry(
        &mut self,
        bm: &mut BlockManager,
        key: u64,
        block_id: usize,
        prefix_depth: usize,
        priority: RetentionPriority,
    ) {
        self.evict_if_full(bm);
        bm.pin_block(block_id);
        let clk = self.next_access();
        self.insert_clock = self.insert_clock.saturating_add(1);
        let k = self.lru_k();
        let mut recent = VecDeque::with_capacity(k);
        recent.push_back(clk);
        self.prefix_map.insert(key, block_id);
        bm.register_prefix_hash(key, block_id);
        self.entries.insert(
            key,
            SegmentEntry {
                block_id,
                prefix_depth,
                priority,
                hit_count: 1,
                recent_accesses: recent,
                insert_seq: self.insert_clock,
            },
        );
        self.fifo.push_back((key, block_id));
    }

    /// Register a block promoted back from Host-RAM secondary KV storage.
    ///
    /// Fails closed unless `allow_prefix_hit()` is true and a [`HybridStateSnapshot`]
    /// checkpoint is already registered for `prefix_hash`.
    pub fn promote_prefix_block(
        &mut self,
        bm: &mut BlockManager,
        prefix_hash: u64,
        block_id: usize,
        prefix_depth: usize,
        priority: RetentionPriority,
    ) {
        if !self.allow_prefix_hit() || !self.state_snapshots.contains_key(&prefix_hash) {
            return;
        }
        if !bm.is_live_nolock(block_id) {
            return;
        }
        if self.prefix_map.contains_key(&prefix_hash) {
            self.touch_entry(prefix_hash);
            return;
        }
        bm.unregister_host_prefix_hash(prefix_hash);
        self.insert_entry(bm, prefix_hash, block_id, prefix_depth, priority);
    }

    /// Promote a Host-RAM KV block into VRAM together with a verified complete
    /// [`HybridStateSnapshot`]. Returns `false` (fail closed) if prefix hits are
    /// disabled or the snapshot is incomplete.
    pub fn promote_prefix_block_with_snapshot(
        &mut self,
        bm: &mut BlockManager,
        prefix_hash: u64,
        block_id: usize,
        prefix_depth: usize,
        priority: RetentionPriority,
        snapshot: HybridStateSnapshot,
        geometry: &HybridStateGeometry,
    ) -> bool {
        if !self.allow_prefix_hit()
            || !snapshot.is_complete(geometry)
            || !bm.is_live_nolock(block_id)
        {
            return false;
        }
        self.state_snapshots.insert(prefix_hash, snapshot);
        if self.prefix_map.contains_key(&prefix_hash) {
            self.touch_entry(prefix_hash);
            return true;
        }
        bm.unregister_host_prefix_hash(prefix_hash);
        self.insert_entry(bm, prefix_hash, block_id, prefix_depth, priority);
        true
    }

    /// Pin and index all complete blocks of `token_ids` as prefix-chain keys.
    /// Suffix-block indexing is disabled for Qwen4 hybrid state safety.
    pub fn register_sequence_blocks(
        &mut self,
        bm: &mut BlockManager,
        token_ids: &[i32],
        block_table: &[usize],
        block_size: usize,
    ) {
        self.register_sequence_blocks_with_priority(
            bm,
            token_ids,
            block_table,
            block_size,
            0,
            RetentionPriority::Normal,
        );
    }

    /// Pin and index all complete blocks of `token_ids`, elevating the first
    /// `system_prefix_blocks` blocks to `system_priority` (and respecting any
    /// per-block priority already stored on `bm`).
    pub fn register_sequence_blocks_with_priority(
        &mut self,
        bm: &mut BlockManager,
        token_ids: &[i32],
        block_table: &[usize],
        block_size: usize,
        system_prefix_blocks: usize,
        system_priority: RetentionPriority,
    ) {
        let bs = block_size.max(1);
        let full_blocks = (token_ids.len() / bs).min(block_table.len());
        let mut rolling_prefix = Self::PREFIX_ROLE_TAG;
        for idx in 0..full_blocks {
            let blk_id = block_table[idx];
            if !bm.is_live_nolock(blk_id) {
                continue;
            }
            let base_prio = bm.block_priority(blk_id);
            let prio = if idx < system_prefix_blocks {
                base_prio.max(system_priority)
            } else {
                base_prio
            };
            let slice = &token_ids[idx * bs..(idx + 1) * bs];
            rolling_prefix = hash_token_block(slice, rolling_prefix);
            if !self.prefix_map.contains_key(&rolling_prefix) {
                self.insert_entry(bm, rolling_prefix, blk_id, idx, prio);
            } else {
                self.touch_entry(rolling_prefix);
            }
        }
    }

    /// Match the longest cached prefix block run backed by [`HybridStateSnapshot`]
    /// checkpoints, pinning matched blocks in `bm` for immediate reuse.
    ///
    /// Fails closed (returns an empty [`SegmentMatch`]) while
    /// `allow_prefix_hit()` is `false` or when a prefix block lacks a snapshot.
    /// Suffix matching is permanently disabled (`suffix_blocks == 0`).
    pub fn match_prefix_and_suffix(
        &mut self,
        bm: &mut BlockManager,
        token_ids: &[i32],
        block_size: usize,
    ) -> SegmentMatch {
        if !self.allow_prefix_hit() {
            return SegmentMatch::default();
        }
        let bs = block_size.max(1);
        let full_blocks = token_ids.len() / bs;
        let mut m = SegmentMatch::default();
        if full_blocks == 0 {
            return m;
        }

        let mut rolling_prefix = Self::PREFIX_ROLE_TAG;
        for idx in 0..full_blocks {
            let slice = &token_ids[idx * bs..(idx + 1) * bs];
            rolling_prefix = hash_token_block(slice, rolling_prefix);
            let has_snapshot = self.state_snapshots.contains_key(&rolling_prefix);
            if !has_snapshot {
                break;
            }
            if let Some(&blk_id) = self.prefix_map.get(&rolling_prefix) {
                self.touch_entry(rolling_prefix);
                bm.pin_block(blk_id);
                m.matched_prefix_ids.push(blk_id);
                m.prefix_blocks += 1;
            } else {
                break;
            }
        }

        m.saved_tokens = m.prefix_blocks * bs;

        if m.prefix_blocks > 0 {
            self.prefix_hits += 1;
        }
        self.saved_prefill_tokens += m.saved_tokens;
        m
    }

    /// Match the longest cached prefix run whose final block has a complete
    /// [`HybridStateSnapshot`] matching `geometry`, returning both the pinned
    /// [`SegmentMatch`] and the snapshot needed to restore Pool B.
    pub fn match_prefix_with_snapshot(
        &mut self,
        bm: &mut BlockManager,
        token_ids: &[i32],
        block_size: usize,
        geometry: &HybridStateGeometry,
    ) -> Option<(SegmentMatch, HybridStateSnapshot)> {
        if !self.allow_prefix_hit() {
            return None;
        }
        let bs = block_size.max(1);
        let full_blocks = token_ids.len() / bs;
        if full_blocks == 0 {
            return None;
        }

        let mut rolling_prefix = Self::PREFIX_ROLE_TAG;
        let mut matched_keys = Vec::new();
        let mut matched_ids = Vec::new();
        for idx in 0..full_blocks {
            let slice = &token_ids[idx * bs..(idx + 1) * bs];
            rolling_prefix = hash_token_block(slice, rolling_prefix);
            let Some(&blk_id) = self.prefix_map.get(&rolling_prefix) else {
                break;
            };
            if !self.has_complete_state_snapshot(rolling_prefix, geometry) {
                break;
            }
            matched_keys.push(rolling_prefix);
            matched_ids.push(blk_id);
        }

        let last_key = *matched_keys.last()?;
        let snapshot = self.state_snapshots.get(&last_key)?.clone();
        for &key in &matched_keys {
            self.touch_entry(key);
        }
        for &blk_id in &matched_ids {
            bm.pin_block(blk_id);
        }
        let prefix_blocks = matched_ids.len();
        let saved_tokens = prefix_blocks * bs;
        self.prefix_hits += 1;
        self.saved_prefill_tokens += saved_tokens;
        Some((
            SegmentMatch {
                prefix_blocks,
                suffix_blocks: 0,
                matched_prefix_ids: matched_ids,
                matched_suffix_ids: Vec::new(),
                saved_tokens,
            },
            snapshot,
        ))
    }

    /// Release all cached pins back to `bm`.
    pub fn clear(&mut self, bm: &mut BlockManager) {
        let keys: Vec<u64> = self.entries.keys().copied().collect();
        for key in keys {
            if let Some(entry) = self.entries.remove(&key) {
                let active = self.prefix_map.get(&key).copied() == Some(entry.block_id);
                if active {
                    self.prefix_map.remove(&key);
                    bm.unregister_prefix_hash(key);
                    bm.free_single_nolock(entry.block_id);
                }
            }
        }
        self.fifo.clear();
        self.prefix_map.clear();
        self.state_snapshots.clear();
        self.entries.clear();
        if self.defer_evicted_free {
            let pending: Vec<EvictedKvBlock> = self.evicted_blocks.drain(..).collect();
            for ev in pending {
                if ev.block_id > 0 {
                    bm.free_single_nolock(ev.block_id);
                }
            }
        } else {
            self.evicted_blocks.clear();
        }
    }
}

impl BlockManager {
    /// Middle-block compaction is disabled for Qwen4's hybrid GDN+QSA cache
    /// because dropping/replacing middle tokens invalidates causal GDN
    /// recurrent state; callers must fail closed and re-prefill safely.
    pub fn compact_middle_blocks(
        &mut self,
        _block_table: &mut Vec<usize>,
        _block_size: usize,
        _total_tokens: usize,
        _drop_token_start: usize,
        _drop_token_end: usize,
        _summary_tokens_len: usize,
    ) -> Result<CompactionStats, String> {
        Err("compact_middle_blocks is disabled: middle compaction invalidates causal GDN recurrent state; re-prefill safely instead".to_string())
    }
}

#[cfg(test)]
mod segment_cache_tests {
    use super::*;
    use crate::model_executor::models::qwen4::config::Qwen4TextConfig;
    use crate::model_executor::models::qwen4::kv_cache::HybridCacheGeometry;

    fn complete_test_snapshot(geo: &HybridStateGeometry) -> HybridStateSnapshot {
        HybridStateSnapshot {
            gdn_ssm_state: Some(vec![1u8; geo.ssm_bytes()]),
            gdn_conv_state: Some(vec![2u8; geo.gdn_conv_bytes()]),
            ple_conv_state: Some(vec![3u8; geo.ple_conv_bytes()]),
            ple_token_ctx: Some(vec![4u8; geo.ple_token_ctx_bytes()]),
            qsa_idx_tail: Some(vec![5u8; geo.qsa_tail_bytes()]),
            qsa_tail_len: Some(vec![6u8; geo.qsa_tail_len_bytes()]),
        }
    }

    #[test]
    fn segment_cache_disables_suffix_reuse_and_fails_closed_without_snapshot() {
        let mut bm = BlockManager::new(32);
        let mut cache = KvSegmentCache::new(64);
        let bs = 4usize;

        assert!(!cache.allow_prefix_hit());
        // Enabling suffix_map or compact_middle_blocks is rejected.
        assert!(cache
            .set_cache_policy(PrefixCachePolicy {
                hybrid_state_checkpointing: true,
                compact_middle_blocks: true,
                suffix_map: false,
            })
            .is_err());
        assert!(cache
            .set_cache_policy(PrefixCachePolicy {
                hybrid_state_checkpointing: true,
                compact_middle_blocks: false,
                suffix_map: true,
            })
            .is_err());

        // 4 full blocks: [prefix(4), middle(4), suffixA(4), suffixB(4)]
        let orig_tokens: Vec<i32> = (0..16).collect();
        let orig_blocks = bm.allocate_nolock(4);
        cache.register_sequence_blocks(&mut bm, &orig_tokens, &orig_blocks, bs);

        // Fail closed by default (allow_prefix_hit() == false).
        let edited_tokens = vec![0, 1, 2, 3, 99, 98, 97, 96, 8, 9, 10, 11, 12, 13, 14, 15];
        let hit_closed = cache.match_prefix_and_suffix(&mut bm, &edited_tokens, bs);
        assert_eq!(hit_closed.prefix_blocks, 0);
        assert_eq!(hit_closed.suffix_blocks, 0);
        assert_eq!(hit_closed.saved_tokens, 0);

        // Even with checkpointing enabled, prefix blocks without snapshots fail closed.
        cache
            .set_cache_policy(PrefixCachePolicy {
                hybrid_state_checkpointing: true,
                compact_middle_blocks: false,
                suffix_map: false,
            })
            .unwrap();
        let hit_no_snap = cache.match_prefix_and_suffix(&mut bm, &edited_tokens, bs);
        assert_eq!(hit_no_snap.prefix_blocks, 0);
        assert_eq!(hit_no_snap.suffix_blocks, 0);

        // Register a complete HybridStateSnapshot for block 0 only -> prefix hits, suffix stays 0.
        let mut cfg = Qwen4TextConfig::default();
        cfg.num_hidden_layers = 4;
        cfg.layer_types = vec![
            "linear_attention".into(),
            "linear_attention".into(),
            "linear_attention".into(),
            "full_attention".into(),
        ];
        cfg.hidden_size = 64;
        cfg.linear_num_key_heads = 2;
        cfg.linear_num_value_heads = 2;
        cfg.linear_key_head_dim = 8;
        cfg.linear_value_head_dim = 8;
        cfg.num_attention_heads = 2;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 16;
        cfg.indexer_head_dim = 8;
        let geo = HybridCacheGeometry::new(&cfg, 16, 2).unwrap();
        let hashes = compute_prefix_hashes(&orig_tokens, bs);
        cache.register_state_snapshot(hashes[0], complete_test_snapshot(&geo.state));

        let (hit_snap, snap) = cache
            .match_prefix_with_snapshot(&mut bm, &edited_tokens, bs, &geo.state)
            .expect("prefix block 0 with complete snapshot should match");
        assert_eq!(hit_snap.prefix_blocks, 1);
        assert_eq!(hit_snap.suffix_blocks, 0);
        assert_eq!(hit_snap.saved_tokens, 4);
        assert_eq!(hit_snap.matched_prefix_ids, vec![orig_blocks[0]]);
        assert!(hit_snap.matched_suffix_ids.is_empty());
        assert!(snap.is_complete(&geo.state));

        bm.free_blocks_nolock(&hit_snap.matched_prefix_ids);
        bm.free_blocks_nolock(&orig_blocks);
        cache.clear(&mut bm);
        assert_eq!(bm.get_num_free_blocks(), 31);
    }

    #[test]
    fn compact_middle_blocks_is_disabled_and_fails_closed() {
        let mut bm = BlockManager::new(32);
        let mut bt = bm.allocate_nolock(5); // 20 tokens across 5 blocks of 4
        let orig_bt = bt.clone();
        let err = bm
            .compact_middle_blocks(&mut bt, 4, 20, 4, 12, 4)
            .unwrap_err();
        assert!(err.contains("disabled"), "{err}");
        assert_eq!(bt, orig_bt);
        bm.free_blocks_nolock(&bt);
        assert_eq!(bm.get_num_free_blocks(), 31);
    }
}

#[cfg(test)]
mod allocator_tests {
    use super::*;

    #[test]
    fn fifo_allocator_preserves_reverse_free_order() {
        let mut alloc = FifoBlockAllocator::new(6); // 1..=5
        let b = alloc.allocate_batch(3);
        assert_eq!(b, vec![1, 2, 3]);
        assert_eq!(alloc.allocate_next(3), 4);
        assert_eq!(alloc.allocate_next(4), 5);
        // Free [1, 2, 3] -> reversed: 3, 2, 1 appended to FIFO.
        alloc.free_batch(&[1, 2, 3]);
        assert_eq!(alloc.allocate_batch(3), vec![3, 2, 1]);
    }

    #[test]
    fn buddy_allocator_maximizes_contiguity_and_coalesces() {
        let mut alloc = BuddyBlockAllocator::new(16); // free: 1..=15
        let b1 = alloc.allocate_batch(5);
        assert_eq!(b1.len(), 5);
        // Largest free block in 1..16 is [8..16), so 5 blocks are contiguous 8..=12.
        assert_eq!(b1, vec![8, 9, 10, 11, 12]);
        // Next contiguous after 12 is 13.
        assert_eq!(alloc.allocate_next(12), 13);
        assert_eq!(alloc.allocate_next(13), 14);
        assert_eq!(alloc.allocate_next(14), 15);
        // Free 8..=15 in ascending order -> coalesces back to [8..16).
        alloc.free_batch(&[8, 9, 10, 11, 12, 13, 14, 15]);
        let b2 = alloc.allocate_batch(8);
        assert_eq!(b2, vec![8, 9, 10, 11, 12, 13, 14, 15]);
    }

    #[test]
    fn block_manager_with_buddy_handles_shared_refcounts() {
        let mut bm = BlockManager::with_allocator(16, "buddy");
        assert_eq!(bm.get_num_free_blocks(), 15);
        let b = bm.allocate_batch_nolock(4);
        assert_eq!(b, vec![8, 9, 10, 11]);
        assert_eq!(bm.get_num_free_blocks(), 11);

        // Pin block 9 so it stays live when freeing [8, 9, 10, 11].
        bm.pin_single_nolock(9);
        assert!(bm.is_shared_nolock(9));
        assert!(!bm.is_shared_nolock(8));
        bm.free_blocks_nolock(&b);
        assert!(!bm.is_live_nolock(8));
        assert!(bm.is_live_nolock(9));
        assert!(!bm.is_shared_nolock(9));
        assert!(!bm.is_live_nolock(10));
        assert!(!bm.is_live_nolock(11));
        assert_eq!(bm.get_num_free_blocks(), 14);

        let next = bm.allocate_next_nolock(9);
        assert_eq!(next, 10);
        bm.free_single_nolock(9);
        bm.free_single_nolock(next);
        bm.reset();
        assert_eq!(bm.get_num_free_blocks(), 15);
    }

    #[test]
    fn block_manager_reports_in_use_and_max_live_block_id_for_reclaim() {
        let mut bm = BlockManager::new(16);
        assert_eq!(bm.num_in_use_blocks(), 0);
        assert_eq!(bm.max_in_use_block_id(), 0);

        let blocks = bm.allocate_nolock(4);
        assert_eq!(blocks, vec![1, 2, 3, 4]);
        assert_eq!(bm.num_in_use_blocks(), 4);
        assert_eq!(bm.max_in_use_block_id(), 4);

        bm.free_blocks_nolock(&[1, 2]);
        assert_eq!(bm.num_in_use_blocks(), 2);
        assert_eq!(bm.max_in_use_block_id(), 4);

        bm.free_blocks_nolock(&[3, 4]);
        assert_eq!(bm.num_in_use_blocks(), 0);
        assert_eq!(bm.max_in_use_block_id(), 0);
    }

    #[test]
    fn lruk_prefix_depth_retains_shared_system_prefix_under_vram_pressure() {
        let mut bm = BlockManager::new(16); // usable: 15 blocks
        let mut cache = KvSegmentCache::with_policy(
            64,
            EvictionPolicy::LruKPrefixDepth { k: 2 },
        );
        let bs = 4usize;

        // Turn 1: shared system+tool prefix (blocks 0, 1) + leaf turn A (blocks 2, 3)
        let seq_a_tokens: Vec<i32> = (0..16).collect();
        let seq_a_blocks = bm.allocate_nolock(4);
        cache.register_sequence_blocks_with_priority(
            &mut bm,
            &seq_a_tokens,
            &seq_a_blocks,
            bs,
            2,
            RetentionPriority::High,
        );
        bm.free_blocks_nolock(&seq_a_blocks); // only cache holds pins now

        // Turn 2: opt in to checkpoint-gated prefix hits and attach snapshots for [0..8].
        cache
            .set_cache_policy(PrefixCachePolicy {
                hybrid_state_checkpointing: true,
                compact_middle_blocks: false,
                suffix_map: false,
            })
            .unwrap();
        let hashes_a = compute_prefix_hashes(&seq_a_tokens, bs);
        cache.register_state_snapshot(hashes_a[0], HybridStateSnapshot::default());
        cache.register_state_snapshot(hashes_a[1], HybridStateSnapshot::default());
        let m = cache.match_prefix_and_suffix(&mut bm, &seq_a_tokens[..8], bs);
        assert_eq!(m.prefix_blocks, 2);
        bm.free_blocks_nolock(&m.matched_prefix_ids);

        let mut seq_b_tokens = seq_a_tokens[..8].to_vec();
        seq_b_tokens.extend_from_slice(&[100, 101, 102, 103, 104, 105, 106, 107]);
        let leaf_b_blocks = bm.allocate_nolock(2);
        let mut full_b_blocks = m.matched_prefix_ids.clone();
        full_b_blocks.extend_from_slice(&leaf_b_blocks);
        // Pin prefix blocks briefly while registering seq B, then release seq B.
        bm.pin_blocks_nolock(&m.matched_prefix_ids);
        cache.register_sequence_blocks_with_priority(
            &mut bm,
            &seq_b_tokens,
            &full_b_blocks,
            bs,
            2,
            RetentionPriority::High,
        );
        bm.free_blocks_nolock(&full_b_blocks);

        // Currently 6 unique physical blocks are pinned by cache (free = 15 - 6 = 9).
        assert_eq!(bm.get_num_free_blocks(), 9);

        // Apply VRAM pressure requiring at least 13 free blocks (evict >= 4 physical blocks).
        let evicted = cache.evict_under_pressure(&mut bm, 13);
        assert!(!evicted.is_empty());
        assert!(bm.get_num_free_blocks() >= 13);

        // The 2 shallow shared system/tool prefix blocks MUST remain resident!
        assert_eq!(bm.longest_vram_prefix_blocks(&seq_a_tokens[..8], bs), 2);
        let rehit = cache.match_prefix_and_suffix(&mut bm, &seq_a_tokens[..8], bs);
        assert_eq!(rehit.prefix_blocks, 2);
        bm.free_blocks_nolock(&rehit.matched_prefix_ids);

        // Deep 1-off leaf turns were evicted first.
        assert!(evicted.iter().any(|e| e.prefix_depth >= 2));

        cache.clear(&mut bm);
        assert_eq!(bm.get_num_free_blocks(), 15);
    }

    #[test]
    fn min_id_allocator_recycles_lowest_ids_and_prevents_elastic_high_water_leak() {
        // Large logical pool (like 368k elastic KV blocks), small live working set (64 blocks).
        let mut bm = BlockManager::with_allocator(10_000, "min_id");

        // Pin a prefix block at ID 1..=8.
        let pinned = bm.allocate_nolock(8);
        assert_eq!(pinned, vec![1, 2, 3, 4, 5, 6, 7, 8]);

        // Run 50 sequential request waves of 64 blocks each; max block ID must never drift
        // past 8 + 64 = 72 (whereas FifoBlockAllocator would drift to 8 + 50*64 = 3208!).
        for _wave in 0..50 {
            let wave_blocks = bm.allocate_nolock(64);
            assert_eq!(wave_blocks.first().copied(), Some(9));
            assert_eq!(wave_blocks.last().copied(), Some(72));
            assert_eq!(bm.max_in_use_block_id(), 72);
            // Free in scrambled order to verify min-heap always returns lowest IDs first.
            let mut scrambled = wave_blocks;
            scrambled.reverse();
            bm.free_blocks_nolock(&scrambled);
            assert_eq!(bm.max_in_use_block_id(), 8);
        }

        // Free the middle hole (3, 5) and ensure allocate_single_nolock reuses 3 then 5 before 9.
        bm.free_blocks_nolock(&[5, 3]);
        assert_eq!(bm.allocate_single_nolock(), 3);
        assert_eq!(bm.allocate_single_nolock(), 5);
        assert_eq!(bm.allocate_single_nolock(), 9);

        bm.free_blocks_nolock(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(bm.get_num_free_blocks(), 9_999);
        assert_eq!(bm.max_in_use_block_id(), 0);
    }
}
