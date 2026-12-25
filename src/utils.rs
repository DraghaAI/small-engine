//! Ported from Python: `dragha_engine/utils.py`.
//!
//! This port keeps every helper that is independent of `torch`, `psutil` and
//! `deep_cluster`. The following pieces of the Python original have **no CPU
//! equivalent in this crate** and are intentionally not ported (they are pure
//! wrappers around CUDA / host-pinned memory / distributed `torch`, and no
//! tensor or `deep_cluster` dependency exists in this crate):
//!
//! * `CudaIPCWrapper` — CUDA IPC tensor export/import (`dragha_engine._C.cuda_utils`).
//! * `_SyncDebugArbiter`, `forbid_cuda_sync`, `allow_cuda_sync` — drive
//!   `torch.cuda.set_sync_debug_mode`; meaningless without CUDA.
//! * `bind_cpu`, `get_idle_cpus` — need `psutil.cpu_count(logical=False)`
//!   (physical core count), `deep_cluster.topology.set_cpu_affinity`, and
//!   `deep_cluster.hardware.get_actual_num_gpus`.
//! * `try_concat`, `batch_tensor_dict_list` — operate on `torch.Tensor`
//!   (pinned memory, H2D transfer, `torch.cat`); no tensor type in this crate.
//! * `get_occupied_gpu_memory`, `get_cpu_memory_usage_info`,
//!   `show_gpu_memory_stats` — read CUDA memory stats and `psutil`.
//!
//! [`get_distributed_init_method`] takes `engine_group_rank` directly instead
//! of a `ParallelConfig`, because no `ParallelConfig` type exists in this crate.

use std::io;
use std::net::{Ipv4Addr, Ipv6Addr, TcpListener, UdpSocket};

/// `Counter`: an infinite `Iterator` yielding consecutive integers.
///
/// `counter` is public, mirroring Python's `.counter` attribute. Python's
/// `__next__` becomes [`Iterator::next`], which always returns `Some`.
#[derive(Clone, Copy, Debug)]
pub struct Counter {
    /// Current counter value yielded on the next `next()` call.
    pub counter: i64,
}

impl Counter {
    /// `Counter(start)`.
    pub fn new(start: i64) -> Self {
        Self { counter: start }
    }
}

impl Default for Counter {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Iterator for Counter {
    type Item = i64;

    #[inline]
    fn next(&mut self) -> Option<i64> {
        let i = self.counter;
        self.counter = self.counter.wrapping_add(1);
        Some(i)
    }
}

/// `get_ip() -> str`.
///
/// Returns the local IPv4 address used to reach the outside, discovered by
/// `connect()`ing a UDP socket to `8.8.8.8:80`. No packets are sent; the peer
/// need not be reachable. Errors (e.g. no route) are returned, mirroring
/// Python's propagation of `OSError`.
pub fn get_ip() -> io::Result<String> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
    socket.connect((Ipv4Addr::new(8, 8, 8, 8), 80))?; // does not need to be reachable
    Ok(socket.local_addr()?.ip().to_string())
}

/// `get_open_port() -> int`.
///
/// Binds a TCP socket to port `0`, reads back the kernel-assigned port, and
/// releases it. The port is a best-effort free choice (not reserved).
pub fn get_open_port() -> io::Result<u16> {
    let listener = TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0))?;
    Ok(listener.local_addr()?.port())
}

/// Fallible version of [`get_distributed_init_method`].
///
/// Returns `Err` if `MASTER_PORT` is non-numeric or overflows `i64`.
pub fn try_get_distributed_init_method(engine_group_rank: i64) -> Result<String, String> {
    let ip = std::env::var("MASTER_ADDR").unwrap_or_else(|_| "localhost".to_string());
    let port_raw = std::env::var("MASTER_PORT").unwrap_or_else(|_| "23333".to_string());
    let base_port: i64 = port_raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid MASTER_PORT: {port_raw:?}"))?;
    let port = base_port
        .checked_sub(50)
        .and_then(|p| p.checked_add(engine_group_rank))
        .ok_or_else(|| format!("MASTER_PORT arithmetic overflow for rank {engine_group_rank}"))?;
    Ok(format!("tcp://{ip}:{port}"))
}

/// `get_distributed_init_method(parallel_config) -> str`.
///
/// `MASTER_ADDR` defaults to `"localhost"`; `MASTER_PORT` (int) defaults to
/// `23333`. Returns `tcp://<ip>:<port - 50 + engine_group_rank>`. Ranks in one
/// world share an offset; independent worlds get distinct ports via
/// `engine_group_rank`. Other concurrent jobs must use distinct `MASTER_PORT`
/// values. A non-integer `MASTER_PORT` panics (Python raises `ValueError`);
/// prefer [`try_get_distributed_init_method`] in fallible contexts.
pub fn get_distributed_init_method(engine_group_rank: i64) -> String {
    try_get_distributed_init_method(engine_group_rank).unwrap_or_else(|e| panic!("{e}"))
}

/// `is_valid_ipv6_address(address) -> bool`.
///
/// `true` iff `address` parses as an IPv6 address. Like Python's
/// `ipaddress.IPv6Address`, a trailing `%<scope>` zone id (e.g. `fe80::1%eth0`
/// or `fe80::1%0`) is accepted; the scope text is not validated. An empty
/// scope (`"::1%"`) is rejected. `std::net::Ipv6Addr` enforces the same
/// grammar as Python otherwise.
pub fn is_valid_ipv6_address(address: &str) -> bool {
    let (base, scope_ok) = match address.split_once('%') {
        Some((ip, scope)) => (ip, !scope.is_empty()),
        None => (address, true),
    };
    scope_ok && base.parse::<Ipv6Addr>().is_ok()
}

/// `safe_divide(a, b) -> float`.
///
/// Python wraps `a / b` in `try/except ZeroDivisionError`. Note CPython raises
/// on `b == 0` (including `-0.0`) even when `a` is NaN, and returns
/// `nan`/`inf`/`-inf` accordingly; Rust floats never trap, so we reproduce the
/// Python `except` branch explicitly. With `b != 0` this is plain `a / b`
/// (`NaN` propagates). `0/0 -> NaN`, `a>0/0 -> +inf`, `a<0/0 -> -inf`, and
/// `a==NaN, b==0 -> -inf`, matching the original.
#[inline]
pub fn safe_divide(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        if a == 0.0 {
            f64::NAN
        } else if a > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        a / b
    }
}

// ---------------------------------------------------------------------------
// Zero-copy read-only memory-mapped file view
// ---------------------------------------------------------------------------

/// A read-only memory-mapped view of a file. Dropping it unmaps the view.
pub struct MmapView {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping_handle: *mut std::ffi::c_void,
}

// SAFETY: The mapping is strictly read-only (`PAGE_READONLY` / `PROT_READ`, `MAP_PRIVATE`),
// the view never mutates the underlying bytes, and the OS mapping remains valid until `Drop`.
unsafe impl Send for MmapView {}
// SAFETY: Shared immutable access (`&[u8]`) across threads is safe for a read-only OS mapping.
unsafe impl Sync for MmapView {}

impl MmapView {
    /// Map `path` read-only. Empty files yield a valid zero-length view.
    pub fn open(path: &std::path::Path) -> io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let len_u64 = file.metadata()?.len();
        let len = usize::try_from(len_u64)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "file too large to map"))?;
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null(),
                len: 0,
                #[cfg(windows)]
                mapping_handle: std::ptr::null_mut(),
            });
        }

        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            let raw_handle = file.as_raw_handle();
            // SAFETY: `raw_handle` is a valid open read-only file handle owned by `file` for the
            // duration of `CreateFileMappingW`; null security/name creates an anonymous mapping.
            let mapping = unsafe {
                CreateFileMappingW(
                    raw_handle,
                    std::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `mapping` is a valid non-null file-mapping object opened with `PAGE_READONLY`.
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
            if view.is_null() {
                let err = io::Error::last_os_error();
                // SAFETY: `mapping` is non-null and not yet owned by `Self`.
                unsafe {
                    CloseHandle(mapping);
                }
                return Err(err);
            }
            Ok(Self {
                ptr: view as *const u8,
                len,
                mapping_handle: mapping,
            })
        }

        #[cfg(not(windows))]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: `file.as_raw_fd()` is valid for the duration of `mmap`; `len > 0` and
            // `PROT_READ | MAP_PRIVATE` yields a private read-only mapping independent of `file`.
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == MAP_FAILED || ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
            })
        }
    }

    /// Borrow the mapped bytes as a slice. No copy, no allocation.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: When `self.len > 0`, `self.ptr` was successfully mapped for `self.len`
            // readable bytes and stays valid and immutable until `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Borrow the mapped bytes. Alias of [`MmapView::as_slice`].
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.as_slice()
    }

    /// Length of the mapped file in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the mapped file has zero bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl AsRef<[u8]> for MmapView {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::fmt::Debug for MmapView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapView")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl Drop for MmapView {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            if self.len > 0 && !self.ptr.is_null() {
                // SAFETY: `self.ptr` was returned by `MapViewOfFile` for a non-empty view and is
                // unmapped exactly once here.
                unsafe {
                    UnmapViewOfFile(self.ptr as *const std::ffi::c_void);
                }
            }
            if !self.mapping_handle.is_null() {
                // SAFETY: `self.mapping_handle` was returned by `CreateFileMappingW` and is closed
                // once here after unmapping the view.
                unsafe {
                    CloseHandle(self.mapping_handle);
                }
            }
        }
        #[cfg(not(windows))]
        {
            if self.len > 0 && !self.ptr.is_null() {
                // SAFETY: `self.ptr` was returned by `mmap` with length `self.len` and is unmapped
                // exactly once here.
                unsafe {
                    munmap(self.ptr as *mut std::ffi::c_void, self.len);
                }
            }
        }
    }
}

#[cfg(windows)]
extern "system" {
    fn CreateFileMappingW(
        h_file: *mut std::ffi::c_void,
        lp_attributes: *mut std::ffi::c_void,
        fl_protect: u32,
        dw_maximum_size_high: u32,
        dw_maximum_size_low: u32,
        lp_name: *const u16,
    ) -> *mut std::ffi::c_void;
    fn MapViewOfFile(
        h_file_mapping_object: *mut std::ffi::c_void,
        dw_desired_access: u32,
        dw_file_offset_high: u32,
        dw_file_offset_low: u32,
        dw_number_of_bytes_to_map: usize,
    ) -> *const std::ffi::c_void;
    fn UnmapViewOfFile(lp_base_address: *const std::ffi::c_void) -> i32;
    fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
}

#[cfg(windows)]
const PAGE_READONLY: u32 = 0x02;
#[cfg(windows)]
const FILE_MAP_READ: u32 = 0x04;

#[cfg(not(windows))]
extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

#[cfg(not(windows))]
const PROT_READ: i32 = 1;
#[cfg(not(windows))]
const MAP_PRIVATE: i32 = 2;
#[cfg(not(windows))]
const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_is_infinite_and_starts_anywhere() {
        let mut c = Counter::new(5);
        assert_eq!(c.next(), Some(5));
        assert_eq!(c.next(), Some(6));
        assert_eq!(c.next(), Some(7));
        assert_eq!(c.counter, 8);
        let mut d = Counter::default();
        assert_eq!(d.next(), Some(0));
        assert_eq!(
            Counter::new(-3).take(3).collect::<Vec<_>>(),
            vec![-3, -2, -1]
        );
    }

    #[test]
    fn open_port_is_nonzero_and_bindable() {
        let port = get_open_port().unwrap();
        assert!(port > 0);
        // It was released; we can bind it again.
        let _listener = TcpListener::bind((Ipv4Addr::UNSPECIFIED, port)).unwrap();
    }

    #[test]
    fn mmap_view_reads_file_bytes() {
        let dir =
            std::env::temp_dir().join(format!("dragha_engine_mmap_view_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard.bin");
        std::fs::write(&path, b"hello safetensors").unwrap();
        {
            let view = MmapView::open(&path).unwrap();
            assert_eq!(view.as_bytes(), b"hello safetensors");
            assert_eq!(view.as_slice(), b"hello safetensors");
            assert_eq!(view.len(), 17);
            assert!(!view.is_empty());
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn mmap_view_empty_file_drops_safely() {
        let dir =
            std::env::temp_dir().join(format!("dragha_engine_mmap_empty_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("empty.bin");
        std::fs::write(&path, b"").unwrap();
        {
            let view = MmapView::open(&path).unwrap();
            assert!(view.is_empty());
            assert_eq!(view.len(), 0);
            assert_eq!(view.as_slice(), b"");
            assert_eq!(view.as_bytes(), b"");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn distributed_init_method() {
        // Do not rely on ambient environment in this test.
        std::env::remove_var("MASTER_ADDR");
        std::env::remove_var("MASTER_PORT");
        // 23333 - 50 + rank
        assert_eq!(get_distributed_init_method(0), "tcp://localhost:23283");
        assert_eq!(get_distributed_init_method(3), "tcp://localhost:23286");

        std::env::set_var("MASTER_PORT", "not_a_port");
        assert!(try_get_distributed_init_method(0).is_err());
        std::env::remove_var("MASTER_PORT");
    }

    #[test]
    fn ipv6_validation() {
        assert!(is_valid_ipv6_address("::1"));
        assert!(is_valid_ipv6_address("fe80::1"));
        assert!(is_valid_ipv6_address("2001:db8::ff00:42:8329"));
        assert!(is_valid_ipv6_address("::ffff:192.0.2.1")); // embedded IPv4
        assert!(is_valid_ipv6_address("0:0:0:0:0:0:0:1"));
        assert!(is_valid_ipv6_address("fe80::1%eth0")); // scope id
        assert!(is_valid_ipv6_address("fe80::1%0"));
        assert!(!is_valid_ipv6_address("::1%")); // empty scope
        assert!(!is_valid_ipv6_address("192.168.1.1")); // IPv4, not IPv6
        assert!(!is_valid_ipv6_address("not-an-ip"));
        assert!(!is_valid_ipv6_address(""));
        assert!(!is_valid_ipv6_address("1::2::3")); // two "::"
        assert!(!is_valid_ipv6_address("12345::")); // group too long
        assert!(!is_valid_ipv6_address("::ffff:192.0.02.1")); // leading-zero IPv4
    }

    #[test]
    fn safe_divide_semantics() {
        assert_eq!(safe_divide(1.0, 2.0), 0.5);
        assert_eq!(safe_divide(-4.0, 2.0), -2.0);
        assert!(safe_divide(0.0, 0.0).is_nan()); // 0/0 -> nan
        assert_eq!(safe_divide(1.0, 0.0), f64::INFINITY); // pos/0 -> inf
        assert_eq!(safe_divide(-1.0, 0.0), f64::NEG_INFINITY); // neg/0 -> -inf
        assert_eq!(safe_divide(1.0, -0.0), f64::INFINITY); // sign of zero ignored
        assert!(safe_divide(f64::NAN, 2.0).is_nan()); // NaN propagates when b != 0
        assert_eq!(safe_divide(f64::NAN, 0.0), f64::NEG_INFINITY); // CPython order
    }
}
