//! Pure-`std` persistent deadlock-free worker thread pool for CPU kernels.
//!
//! Keeps `available_parallelism() - 1` persistent OS worker threads parked
//! between dispatches (the calling thread participates as worker `0`), avoiding
//! per-call `std::thread::scope` spawn/join overhead.
//!
//! Nested calls from inside a pool worker or from the active dispatch caller
//! detect `POOL_DEPTH > 0` via thread-local storage and execute inline
//! immediately with zero locks or waits, making pool deadlocks impossible.

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::{self, Thread};

thread_local! {
    /// Re-entrancy depth on the current OS thread (> 0 inside active pool work).
    static POOL_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// RAII guard incrementing `POOL_DEPTH` while a thread executes pool work.
struct DepthGuard;

impl DepthGuard {
    #[inline]
    fn enter() -> Self {
        POOL_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self
    }
}

impl Drop for DepthGuard {
    #[inline]
    fn drop(&mut self) {
        POOL_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Cache-line-padded per-worker wakeup epoch slot.
#[repr(align(64))]
struct WorkerEpoch {
    epoch: AtomicU64,
}

impl WorkerEpoch {
    fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
        }
    }
}

#[derive(Clone, Copy)]
struct JobDesc {
    run: unsafe fn(*const (), usize),
    data: *const (),
}

impl Default for JobDesc {
    fn default() -> Self {
        /// # Safety
        ///
        /// Placeholder no-op job callback; never dereferences `_data`.
        unsafe fn noop(_data: *const (), _worker_id: usize) {}
        Self {
            run: noop,
            data: std::ptr::null(),
        }
    }
}

// SAFETY: `JobDesc` is only populated while `dispatch_lock` is held, pointing
// to a `Sync` closure `F` that outlives `JobGuard::drop` (which waits for
// `remaining == 0` before returning).
unsafe impl Send for JobDesc {}
// SAFETY: Shared across workers only for read-only invocation of `F: Sync`.
unsafe impl Sync for JobDesc {}

/// Number of `spin_loop()` iterations a worker spins before parking, and the
/// calling thread spins before blocking on the completion condvar.
///
/// A few hundred spin iterations (~2–5 µs) absorbs back-to-back transformer
/// layer dispatches without paying OS futex/park wakeup latency.
const WORKER_SPIN_ITERS: u32 = 320;
const CALLER_SPIN_ITERS: u32 = 256;

struct PoolState {
    worker_epochs: Vec<WorkerEpoch>,
    active_job: UnsafeCell<JobDesc>,
    remaining: AtomicUsize,
    has_panic: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn Any + Send>>>,
    done_mutex: Mutex<()>,
    done_cv: Condvar,
}

// SAFETY: Access to `active_job` is strictly ordered by `dispatch_lock`,
// `worker_epochs` Release/Acquire pairs, and `remaining` AcqRel/Acquire pairs.
unsafe impl Send for PoolState {}
// SAFETY: All other fields use atomic or mutex synchronization.
unsafe impl Sync for PoolState {}

struct WorkerPool {
    state: Arc<PoolState>,
    worker_threads: Vec<Thread>,
    dispatch_lock: Mutex<()>,
    next_epoch: AtomicU64,
}

impl WorkerPool {
    fn new() -> Self {
        let total_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let num_workers = total_threads.saturating_sub(1);
        let mut worker_epochs = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            worker_epochs.push(WorkerEpoch::new());
        }

        let state = Arc::new(PoolState {
            worker_epochs,
            active_job: UnsafeCell::new(JobDesc::default()),
            remaining: AtomicUsize::new(0),
            has_panic: AtomicBool::new(false),
            panic_payload: Mutex::new(None),
            done_mutex: Mutex::new(()),
            done_cv: Condvar::new(),
        });

        let mut worker_threads = Vec::with_capacity(num_workers);
        for slot_idx in 0..num_workers {
            let st = Arc::clone(&state);
            let builder = thread::Builder::new().name(format!("dragha_engine-pool-{slot_idx}"));
            let spawn_res = builder.spawn(move || worker_loop(st, slot_idx));
            match spawn_res {
                Ok(handle) => worker_threads.push(handle.thread().clone()),
                Err(_) => {
                    // Fall back gracefully if OS thread creation fails; fewer
                    // workers will exist, and `effective_threads()` reflects it.
                    break;
                }
            }
        }

        Self {
            state,
            worker_threads,
            dispatch_lock: Mutex::new(()),
            next_epoch: AtomicU64::new(0),
        }
    }

    #[inline]
    fn effective_threads(&self) -> usize {
        self.worker_threads.len() + 1
    }
}

fn worker_loop(state: Arc<PoolState>, slot_idx: usize) {
    let mut seen_epoch = 0u64;
    let worker_id = slot_idx + 1;
    loop {
        let mut spins = 0u32;
        while state.worker_epochs[slot_idx].epoch.load(Ordering::Acquire) == seen_epoch {
            if spins < WORKER_SPIN_ITERS {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::park();
                spins = 0;
            }
        }
        seen_epoch = state.worker_epochs[slot_idx].epoch.load(Ordering::Acquire);

        // SAFETY: The caller wrote `active_job` before publishing `seen_epoch`
        // with `Ordering::Release`, and will not overwrite it until `remaining`
        // reaches 0 after we finish executing.
        let job = unsafe { *state.active_job.get() };

        let res = catch_unwind(AssertUnwindSafe(|| {
            let _depth = DepthGuard::enter();
            // SAFETY: Caller's `JobGuard` keeps `&F` alive until `remaining == 0`.
            unsafe { (job.run)(job.data, worker_id) };
        }));

        if let Err(payload) = res {
            {
                let mut slot = state
                    .panic_payload
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if slot.is_none() {
                    *slot = Some(payload);
                }
            }
            state.has_panic.store(true, Ordering::Release);
        }

        if state.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = state
                .done_mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.done_cv.notify_all();
        }
    }
}

/// Ensures all dispatched workers finish before `&F` is dropped, even on unwind.
struct JobGuard<'a> {
    state: &'a PoolState,
    waited: bool,
}

impl<'a> JobGuard<'a> {
    fn new(state: &'a PoolState) -> Self {
        Self {
            state,
            waited: false,
        }
    }

    fn wait(&mut self) {
        if self.waited {
            return;
        }
        let mut spins = 0u32;
        while self.state.remaining.load(Ordering::Acquire) != 0 {
            if spins < CALLER_SPIN_ITERS {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let mut guard = self
                    .state
                    .done_mutex
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                while self.state.remaining.load(Ordering::Acquire) != 0 {
                    guard = self
                        .state
                        .done_cv
                        .wait(guard)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                break;
            }
        }
        self.waited = true;
    }
}

impl Drop for JobGuard<'_> {
    fn drop(&mut self) {
        self.wait();
    }
}

static GLOBAL_POOL: OnceLock<WorkerPool> = OnceLock::new();

#[inline]
fn global_pool() -> &'static WorkerPool {
    GLOBAL_POOL.get_or_init(WorkerPool::new)
}

/// Returns the total number of threads in the persistent worker pool
/// (including the calling thread).
#[inline]
pub fn pool_threads() -> usize {
    global_pool().effective_threads()
}

/// Returns `true` if the current thread is already inside a pool dispatch.
#[inline]
pub(crate) fn in_pool() -> bool {
    POOL_DEPTH.with(|d| d.get() > 0)
}

/// Dispatches `f(worker_id)` across up to `workers` threads (including caller `0`).
///
/// If nested inside an active pool dispatch (`POOL_DEPTH > 0`) or `workers <= 1`,
/// runs `f(0)` inline without acquiring pool locks. Every caller of `parallel_workers`
/// must drain a shared work source (e.g., an `AtomicUsize` cursor) so that running
/// with only `worker_id == 0` still completes all work.
pub(crate) fn parallel_workers<F>(workers: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    let pool = global_pool();
    let max_avail = pool.effective_threads();
    let active = workers.min(max_avail);

    if active <= 1 || in_pool() {
        let _depth = DepthGuard::enter();
        f(0);
        return;
    }

    /// # Safety
    ///
    /// `data` must point to a valid `F: Sync` value that outlives `JobGuard::wait`.
    unsafe fn call<F: Fn(usize) + Sync>(data: *const (), worker_id: usize) {
        // SAFETY: `data` points to `f: &F` which remains valid until `JobGuard::wait`.
        let f_ref = unsafe { &*(data as *const F) };
        f_ref(worker_id);
    }

    let _dispatch_guard = pool
        .dispatch_lock
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    let num_bg = active - 1;
    let state = &pool.state;
    // Fast-path check: avoid locking `panic_payload` on every dispatch unless a
    // previous dispatch left a stored panic (e.g., caller unwound while a worker
    // also panicked).
    if state.has_panic.load(Ordering::Acquire) {
        state.has_panic.store(false, Ordering::Relaxed);
        let mut slot = state
            .panic_payload
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *slot = None;
    }

    // SAFETY: `dispatch_lock` guarantees exclusive access and `remaining == 0`
    // from any prior job.
    unsafe {
        *state.active_job.get() = JobDesc {
            run: call::<F>,
            data: (&f as *const F) as *const (),
        };
    }
    state.remaining.store(num_bg, Ordering::Release);

    let epoch = pool.next_epoch.fetch_add(1, Ordering::Relaxed) + 1;
    for w in 0..num_bg {
        state.worker_epochs[w].epoch.store(epoch, Ordering::Release);
        pool.worker_threads[w].unpark();
    }

    let mut job_guard = JobGuard::new(state);
    {
        let _depth = DepthGuard::enter();
        f(0);
    }
    job_guard.wait();
    drop(job_guard);

    if state.has_panic.load(Ordering::Acquire) && state.has_panic.swap(false, Ordering::AcqRel) {
        let payload = state
            .panic_payload
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(p) = payload {
            resume_unwind(p);
        }
        panic!("worker pool thread panicked");
    }
}

/// Executes `f(idx)` for every `idx in 0..len` using chunked dynamic work-stealing
/// across up to `max_threads` pool threads (`0` uses all [`pool_threads`]).
///
/// Nested calls inside an active pool worker execute inline immediately without
/// blocking or deadlocking.
pub fn parallel_for<F>(len: usize, max_threads: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if len == 0 {
        return;
    }
    let avail = pool_threads();
    let requested = if max_threads == 0 {
        avail
    } else {
        max_threads.min(avail)
    };
    let threads = requested.min(len);
    if threads <= 1 || len <= 1 || in_pool() {
        let _depth = DepthGuard::enter();
        for i in 0..len {
            f(i);
        }
        return;
    }

    let chunk = if len >= threads * 4 {
        (len / (threads * 4)).clamp(1, 64)
    } else {
        1
    };
    let cursor = AtomicUsize::new(0);
    parallel_workers(threads, |_| loop {
        let start = cursor.fetch_add(chunk, Ordering::Relaxed);
        if start >= len {
            break;
        }
        let end = (start + chunk).min(len);
        for idx in start..end {
            f(idx);
        }
    });
}

/// Executes `f(range)` over contiguous chunks partitioning `0..len`, with each
/// chunk at least `min_grain` elements (except possibly the final tail chunk),
/// across up to `max_threads` pool threads (`0` uses all [`pool_threads`]).
///
/// Nested calls inside an active pool worker execute inline immediately without
/// blocking or deadlocking.
pub fn parallel_for_range<F>(len: usize, min_grain: usize, max_threads: usize, f: F)
where
    F: Fn(std::ops::Range<usize>) + Sync,
{
    if len == 0 {
        return;
    }
    let grain = min_grain.max(1);
    let max_chunks = len.div_ceil(grain);
    let avail = pool_threads();
    let requested = if max_threads == 0 {
        avail
    } else {
        max_threads.min(avail)
    };
    let threads = requested.min(max_chunks);
    if threads <= 1 || max_chunks <= 1 || in_pool() {
        let _depth = DepthGuard::enter();
        f(0..len);
        return;
    }

    let chunk_size = (len / (threads * 4)).max(grain).min(len);
    let num_chunks = len.div_ceil(chunk_size);
    let cursor = AtomicUsize::new(0);
    parallel_workers(threads, |_| loop {
        let c = cursor.fetch_add(1, Ordering::Relaxed);
        if c >= num_chunks {
            break;
        }
        let start = c * chunk_size;
        let end = (start + chunk_size).min(len);
        f(start..end);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn parallel_for_covers_all_indices() {
        let n = 1024;
        let out: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        parallel_for(n, 0, |i| {
            out[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(out.iter().all(|c| c.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn parallel_for_range_partitions_cleanly() {
        let n = 1000;
        let out: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        parallel_for_range(n, 17, 0, |r| {
            for i in r {
                out[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        assert!(out.iter().all(|c| c.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn nested_parallel_for_does_not_deadlock() {
        let rows = 32;
        let cols = 64;
        let out: Vec<AtomicUsize> = (0..rows * cols).map(|_| AtomicUsize::new(0)).collect();
        parallel_for(rows, 0, |r| {
            parallel_for_range(cols, 8, 0, |c_range| {
                for c in c_range {
                    parallel_for(2, 2, |k| {
                        let _ = k;
                        out[r * cols + c].fetch_add(1, Ordering::Relaxed);
                    });
                }
            });
        });
        assert!(out.iter().all(|c| c.load(Ordering::Relaxed) == 2));
    }

    #[test]
    fn concurrent_external_callers_do_not_deadlock() {
        std::thread::scope(|s| {
            for t in 0..4 {
                s.spawn(move || {
                    let sum = AtomicUsize::new(0);
                    parallel_for(256, 4, |i| {
                        sum.fetch_add(i + t, Ordering::Relaxed);
                    });
                    let expected: usize = (0..256).map(|i| i + t).sum();
                    assert_eq!(sum.load(Ordering::Relaxed), expected);
                });
            }
        });
    }

    #[test]
    fn worker_panic_propagates_and_pool_recovers() {
        let res = catch_unwind(|| {
            parallel_for(128, 4, |i| {
                if i == 77 {
                    panic!("intentional pool test panic");
                }
            });
        });
        assert!(res.is_err());

        // Pool must still be healthy after a panic.
        let sum = AtomicUsize::new(0);
        parallel_for(64, 4, |i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (0..64).sum::<usize>());
    }
}
