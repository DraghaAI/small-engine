//! Ported from Python: `dragha_engine/worker/decode_perf_cache.py`.
//!
//! Adaptations for a CPU-only, std-based crate (no `torch.distributed`,
//! `hashlib`, `uuid` or `dragha_engine.envs` object):
//!
//! * `torch.distributed.ProcessGroup` is replaced by a plain `rank: i64`
//!   passed to [`DecodePerfCache::new`]. All ranks other than 0 skip I/O;
//!   `broadcast_object_list` is a no-op because this is a single process, so
//!   the rank-0 result is returned directly.
//! * `hashlib.sha256(...).hexdigest()` is replaced by a local, dependency-free
//!   [`sha256_hex`] implementation; the hashed JSON is built in the exact
//!   byte layout of `json.dumps(..., sort_keys=True, separators=(",", ":"))`
//!   (including `ensure_ascii=True` escaping) so cache keys match Python.
//! * `uuid.uuid4().hex` is replaced by [`uuid4_hex`]: a pseudo-random 32-hex
//!   token with RFC-4122 version/variant nibbles. It is unique enough for
//!   filenames within a process but is **not** cryptographically random.
//! * `time.time()` uses `SystemTime`; timings/TTLs remain integer seconds.
//! * Logging uses [`crate::logger`] and `write`/`rename` use `std::fs`
//!   (`os.replace` maps to `rename`, with a remove-and-retry fallback on
//!   Windows, where `rename` does not overwrite an existing file).

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::environ::Envs;
use crate::logger::{init_logger, Logger};

fn logger() -> &'static Logger {
    static LOGGER: OnceLock<Logger> = OnceLock::new();
    LOGGER.get_or_init(|| init_logger("dragha_engine.worker.decode_perf_cache"))
}

/// `_is_hex(s, length)`: lowercase hex digits only, exact length (Python's
/// cache filenames always use `hexdigest()` / `uuid4().hex`).
pub fn _is_hex(s: &str, length: usize) -> bool {
    s.len() == length
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Minimal stand-in for `ParallelConfig`: only the three fields used by the
/// Python `_get_hash_key` are needed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParallelConfig {
    pub data_parallel_size: i64,
    pub context_parallel_size: i64,
    pub expert_parallel_size: i64,
}

/// `DecodePerfCache`. The `group` argument of the Python constructor is
/// replaced by `rank` (rank 0 performs cache I/O, as in the original).
pub struct DecodePerfCache {
    pub cache_dir: Option<String>,
    pub ttl_s: i64,
    pub batch_sizes: Vec<i64>,
    pub rank: i64,
    pub hash_key: String,
}

impl DecodePerfCache {
    /// `DecodePerfCache.__init__`.
    pub fn new(
        model: &str,
        parallel_config: &ParallelConfig,
        batch_sizes: Vec<i64>,
        rank: i64,
    ) -> Self {
        let cache_dir = Envs::dragha_engine_decode_perf_cache_dir();
        let ttl_s = Envs::dragha_engine_decode_perf_cache_ttl_sec();
        let hash_key = Self::_get_hash_key(model, parallel_config, &batch_sizes);
        Self {
            cache_dir,
            ttl_s,
            batch_sizes,
            rank,
            hash_key,
        }
    }

    /// `_get_hash_key(model, parallel_config)`.
    ///
    /// Python builds `json.dumps(hash_inputs, sort_keys=True,
    /// separators=(",", ":"))`. The fields below are in sorted-key order:
    /// `batch_sizes`, `model`, `parallel_config` (with its own keys sorted),
    /// `time_unit`.
    fn _get_hash_key(model: &str, parallel_config: &ParallelConfig, batch_sizes: &[i64]) -> String {
        let sizes = batch_sizes
            .iter()
            .map(|b| b.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let payload = format!(
            "{{\"batch_sizes\":[{sizes}],\"model\":\"{}\",\"parallel_config\":{{\"context_parallel_size\":{},\"data_parallel_size\":{},\"expert_parallel_size\":{}}},\"time_unit\":\"ms\"}}",
            py_json_escape(model),
            parallel_config.context_parallel_size,
            parallel_config.data_parallel_size,
            parallel_config.expert_parallel_size,
        );
        sha256_hex(payload.as_bytes())
    }

    /// `_parse_filename(filename)` -> `(hash_key, timestamp_s, is_tmp)`.
    /// Filename format: `<sha256>.<uuid4 hex>.<unix seconds>[.tmp]`.
    fn _parse_filename(filename: &str) -> Option<(String, i64, bool)> {
        let mut parts: Vec<&str> = filename.split('.').collect();
        let is_tmp = parts.len() == 4 && parts[3] == "tmp";
        if is_tmp {
            parts.pop();
        }
        if parts.len() != 3 {
            return None;
        }
        let (hash_key, file_uuid, timestamp_s) = (parts[0], parts[1], parts[2]);
        if !_is_hex(hash_key, 64) || !_is_hex(file_uuid, 32) {
            return None;
        }
        let timestamp = timestamp_s.trim().parse::<i64>().ok()?;
        Some((hash_key.to_string(), timestamp, is_tmp))
    }

    /// `_cleanup(now_s, ttl_s)`: delete expired and malformed files.
    fn _cleanup(&self, now_s: i64, ttl_s: i64) {
        let cache_dir = match &self.cache_dir {
            Some(d) => d,
            None => return,
        };
        let filenames = match list_filenames(cache_dir) {
            Ok(v) => v,
            Err(e) => {
                logger().warning(
                    file!(),
                    line!(),
                    &format!("Failed to list decode perf cache dir {cache_dir}: {e}"),
                );
                return;
            }
        };

        for filename in filenames {
            let parsed = Self::_parse_filename(&filename);
            if let Some((_, timestamp, _)) = &parsed {
                if now_s - *timestamp <= ttl_s {
                    continue;
                }
            }
            let path = Path::new(cache_dir).join(&filename);
            if let Err(e) = fs::remove_file(&path) {
                let kind = if parsed.is_some() { "stale" } else { "dirty" };
                logger().warning(
                    file!(),
                    line!(),
                    &format!(
                        "Failed to remove {kind} decode perf cache file {}: {e}",
                        path.display()
                    ),
                );
            }
        }
    }

    /// `_read(now_s)`: newest valid cached curve, or `None`.
    fn _read(&self, now_s: i64) -> Option<Vec<(i64, f64)>> {
        let cache_dir = self.cache_dir.as_ref()?;
        let filenames = match list_filenames(cache_dir) {
            Ok(v) => v,
            Err(e) => {
                logger().warning(
                    file!(),
                    line!(),
                    &format!("Failed to list decode perf cache dir {cache_dir}: {e}"),
                );
                return None;
            }
        };

        let mut candidates: Vec<(i64, String)> = Vec::new();
        for filename in filenames {
            if let Some((file_hash_key, timestamp, is_tmp)) = Self::_parse_filename(&filename) {
                if is_tmp || file_hash_key != self.hash_key || now_s - timestamp > self.ttl_s {
                    continue;
                }
                candidates.push((timestamp, filename));
            }
        }

        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (_, filename) in candidates {
            let path = Path::new(cache_dir).join(&filename);
            let results = match read_results(&path) {
                Ok(v) => v,
                Err(e) => {
                    logger().warning(
                        file!(),
                        line!(),
                        &format!(
                            "Failed to read decode perf cache file {}: {e}",
                            path.display()
                        ),
                    );
                    continue;
                }
            };
            let batch_sizes: Vec<i64> = results.iter().map(|(b, _)| *b).collect();
            if batch_sizes != self.batch_sizes {
                logger().warning(
                    file!(),
                    line!(),
                    &format!(
                        "Decode perf cache file {} has mismatched batch sizes {batch_sizes:?}, expected {:?}",
                        path.display(),
                        self.batch_sizes
                    ),
                );
                continue;
            }
            logger().info(
                file!(),
                line!(),
                &format!(
                    "Loaded decode performance curve from cache {}",
                    path.display()
                ),
            );
            return Some(results);
        }
        None
    }

    /// `load_decode_perf_cache()`: rank 0 reads; in this single-process port
    /// the broadcast simply yields the same result to every caller.
    pub fn load_decode_perf_cache(&self) -> Option<Vec<(i64, f64)>> {
        let cache_dir = self.cache_dir.as_ref()?;
        let mut cached_results: Option<Vec<(i64, f64)>> = None;
        if self.rank == 0 {
            let now_s = now_unix_secs();
            match fs::create_dir_all(cache_dir) {
                Ok(()) => {
                    // Cleanup threshold is 2h wider than the read TTL: files
                    // expire for reads first, avoiding concurrent readers
                    // seeing a half-deleted file (Python comment).
                    self._cleanup(now_s, self.ttl_s + 2 * 60 * 60);
                    cached_results = self._read(now_s);
                }
                Err(e) => {
                    logger().warning(
                        file!(),
                        line!(),
                        &format!("Failed to create decode perf cache dir {cache_dir}: {e}"),
                    );
                }
            }
        }
        // `dist.broadcast_object_list(...)`: no-op in a single process.
        cached_results
    }

    /// `write_decode_perf_cache(results)`: rank 0 writes atomically via a
    /// `.tmp` file followed by `os.replace` (Rust `rename`).
    pub fn write_decode_perf_cache(&self, results: &[(i64, f64)]) {
        let cache_dir = match (&self.cache_dir, self.rank) {
            (Some(d), 0) => d,
            _ => return,
        };
        let timestamp = now_unix_secs();
        let filename = format!("{}.{}.{}", self.hash_key, uuid4_hex(), timestamp);
        let tmp_path = Path::new(cache_dir).join(format!("{filename}.tmp"));
        let final_path = Path::new(cache_dir).join(&filename);

        let result = (|| -> io::Result<()> {
            fs::create_dir_all(cache_dir)?;
            let mut f = File::create(&tmp_path)?;
            let json = serde_json::to_string(results)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            f.write_all(json.as_bytes())?;
            f.flush()?;
            f.sync_all()?;
            drop(f);
            match fs::rename(&tmp_path, &final_path) {
                Ok(()) => Ok(()),
                // Windows `rename` fails when the destination exists;
                // Python's `os.replace` overwrites it.
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    fs::remove_file(&final_path)?;
                    fs::rename(&tmp_path, &final_path)
                }
                Err(e) => Err(e),
            }
        })();

        match result {
            Ok(()) => logger().info(
                file!(),
                line!(),
                &format!(
                    "Wrote decode performance curve to cache {}",
                    final_path.display()
                ),
            ),
            Err(e) => {
                logger().warning(
                    file!(),
                    line!(),
                    &format!(
                        "Failed to write decode perf cache file {}: {e}",
                        final_path.display()
                    ),
                );
                let _ = fs::remove_file(&tmp_path); // `contextlib.suppress(Exception)`
            }
        }
    }
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

fn list_filenames(dir: &str) -> io::Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        names.push(entry.file_name().to_string_lossy().into_owned());
    }
    Ok(names)
}

/// Read `[ [batch_size, ms], ... ]`, accepting numbers or numeric strings
/// as Python's `int(...)` / `float(...)` do.
fn read_results(path: &Path) -> Result<Vec<(i64, f64)>, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let array = value
        .as_array()
        .ok_or_else(|| "expected a list".to_string())?;
    let mut out = Vec::with_capacity(array.len());
    for pair in array {
        let pair = pair
            .as_array()
            .ok_or_else(|| "expected a [batch_size, ms] pair".to_string())?;
        if pair.len() != 2 {
            return Err("expected a [batch_size, ms] pair".to_string());
        }
        let batch = json_i64(&pair[0]).ok_or_else(|| format!("invalid batch size: {}", pair[0]))?;
        let ms = json_f64(&pair[1]).ok_or_else(|| format!("invalid duration: {}", pair[1]))?;
        out.push((batch, ms));
    }
    Ok(out)
}

fn json_i64(v: &serde_json::Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()))
        .or_else(|| v.as_f64().map(|f| f as i64))
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
}

fn json_f64(v: &serde_json::Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
}

/// Python `json.dumps` string escaping with the default `ensure_ascii=True`.
fn py_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if (c as u32) <= 0x7f => out.push(c),
            c => {
                let cp = c as u32;
                if cp <= 0xffff {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    let x = cp - 0x10000;
                    let hi = 0xd800 + (x >> 10);
                    let lo = 0xdc00 + (x & 0x3ff);
                    out.push_str(&format!("\\u{hi:04x}\\u{lo:04x}"));
                }
            }
        }
    }
    out
}

/// Dependency-free SHA-256 (`hashlib.sha256(data).hexdigest()`), used to keep
/// cache filenames compatible with the Python implementation.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let j = 4 * i;
            w[i] = u32::from_be_bytes([chunk[j], chunk[j + 1], chunk[j + 2], chunk[j + 3]]);
        }
        for i in 16..64 {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for v in h {
        out.push_str(&format!("{v:08x}"));
    }
    out
}

/// `uuid.uuid4().hex` stand-in: 16 pseudo-random bytes seeded from the
/// monotonic clock, PID and an atomic counter, with version 4 / variant 1
/// nibbles. No OS randomness is used (std-only); uniqueness relies on the
/// counter within a process.
fn uuid4_hex() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let pid = std::process::id() as u64;
    let mut seed = nanos
        ^ (pid << 32)
        ^ COUNTER
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9e3779b97f4a7c15);
    let mut bytes = [0u8; 16];
    for b in &mut bytes {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *b = seed as u8;
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let mut out = String::with_capacity(32);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "dragha_engine_decode_perf_cache_{tag}_{}_{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn is_hex_and_parse_filename() {
        assert!(_is_hex("0123456789abcdef", 16));
        assert!(!_is_hex("0123456789ABCDEF", 16));
        assert!(!_is_hex("0123456789abcde", 16));
        let h = "a".repeat(64);
        let u = "b".repeat(32);
        assert_eq!(
            DecodePerfCache::_parse_filename(&format!("{h}.{u}.1700000000")),
            Some((h.clone(), 1700000000, false))
        );
        assert_eq!(
            DecodePerfCache::_parse_filename(&format!("{h}.{u}.1700000000.tmp")),
            Some((h.clone(), 1700000000, true))
        );
        assert_eq!(
            DecodePerfCache::_parse_filename(&format!("{h}.{u}.x")),
            None
        );
        assert_eq!(DecodePerfCache::_parse_filename("junk"), None);
    }

    #[test]
    fn hash_key_matches_sorted_json_layout() {
        let pc = ParallelConfig {
            data_parallel_size: 2,
            context_parallel_size: 1,
            expert_parallel_size: 4,
        };
        // SHA-256 of the Python-generated JSON with the same fields.
        let expected = sha256_hex(
            b"{\"batch_sizes\":[1,8],\"model\":\"m\",\"parallel_config\":{\"context_parallel_size\":1,\"data_parallel_size\":2,\"expert_parallel_size\":4},\"time_unit\":\"ms\"}",
        );
        assert_eq!(DecodePerfCache::_get_hash_key("m", &pc, &[1, 8]), expected);
        assert_eq!(py_json_escape("a\n\"é😀"), "a\\n\\\"\\u00e9\\ud83d\\ude00");
    }

    #[test]
    fn roundtrip_write_load_cleanup() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = TempDir::new("roundtrip");
        let dir = tmp.0.to_string_lossy().into_owned();
        std::env::set_var("DRAGHAENGINE_DECODE_PERF_CACHE_DIR", &dir);
        std::env::set_var("DRAGHAENGINE_DECODE_PERF_CACHE_TTL_SEC", "3600");
        crate::environ::Envs::refresh_cache();

        let pc = ParallelConfig {
            data_parallel_size: 1,
            context_parallel_size: 1,
            expert_parallel_size: 1,
        };
        let cache = DecodePerfCache::new("model", &pc, vec![1, 2], 0);
        assert!(cache.load_decode_perf_cache().is_none());
        cache.write_decode_perf_cache(&[(1, 12.5), (2, 20.0)]);

        let loaded = cache.load_decode_perf_cache().unwrap();
        assert_eq!(loaded, vec![(1, 12.5), (2, 20.0)]);

        // A stale file (<epoch 1) is removed by cleanup on the next load.
        let stale = format!("{}.{}.1", "a".repeat(64), "c".repeat(32));
        fs::write(tmp.0.join(&stale), "[]").unwrap();
        assert!(tmp.0.join(&stale).exists());
        cache.load_decode_perf_cache();
        assert!(!tmp.0.join(&stale).exists());

        // Non-rank-0 never reads or writes.
        let follower = DecodePerfCache::new("model", &pc, vec![1, 2], 1);
        assert!(follower.load_decode_perf_cache().is_none());
        follower.write_decode_perf_cache(&[(1, 1.0), (2, 2.0)]);

        std::env::remove_var("DRAGHAENGINE_DECODE_PERF_CACHE_DIR");
        std::env::remove_var("DRAGHAENGINE_DECODE_PERF_CACHE_TTL_SEC");
        crate::environ::Envs::refresh_cache();
    }

    #[test]
    fn uuid_token_shape_and_uniqueness() {
        let a = uuid4_hex();
        let b = uuid4_hex();
        assert_eq!(a.len(), 32);
        assert!(_is_hex(&a, 32));
        assert_eq!(a.as_bytes()[12], b'4');
        assert!(matches!(a.as_bytes()[16], b'8' | b'9' | b'a' | b'b'));
        assert_ne!(a, b);
    }
}
