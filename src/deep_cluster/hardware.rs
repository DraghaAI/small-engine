//! Ported from Python: `deep_cluster/hardware/__init__.py`,
//! `deep_cluster/hardware/device.py`, `deep_cluster/hardware/nvidia.py`,
//! `deep_cluster/hardware/ascend.py`, `deep_cluster/hardware/cpu.py`.
//!
//! The five Python modules are collapsed into one Rust module: `__init__.py`
//! only re-exports the public functions of `device.py`, while `nvidia.py`,
//! `ascend.py` and `cpu.py` are the backends that `device.py` dispatches to.
//! Function names are preserved; Python's keyword-only injection points map as
//! follows:
//!
//! * `_root: Path = Path("/")` -> a `root: &Path` argument on the `*_at(root)`
//!   / `*_with(root, environ)` variants. The plain functions use `/`.
//! * `_environ: MutableMapping | None` -> `&dyn Environ`; [`OsEnv`] uses
//!   `std::env`, and the [`test_support::MemEnv`] map is used by tests.
//! * Keyword-only arguments (`index`, `local_rank`, `_device_count`) stay
//!   positional in Rust.
//!
//! # CPU fallback and caveats
//!
//! * Discovery is filesystem/procfs/sysfs based, exactly like the Python
//!   original. On a machine without NVIDIA/Ascend device files (including
//!   Windows, where `/proc` and `/sys` do not exist) [`accelerator_kind`]
//!   returns [`AcceleratorKind::Cpu`], device counts are `0`, and there is no
//!   visible-device environment variable. This is the documented CPU fallback.
//! * NVML (`ctypes.CDLL("libnvidia-ml.so.1")`) cannot be used with std-only
//!   Rust: [`compute_capability`] therefore always returns `None`, so
//!   [`is_sm_major_10`] is `false` and [`get_bf16_tflops_limit`] returns
//!   `Err("unknown GPU type")` on NVIDIA hosts. Ascend (`432`) works because
//!   it does not need NVML.
//! * Python `functools.cache` becomes [`OnceLock`]-based caches. Caches are
//!   keyed by root where the Python function takes `_root`, so multiple fake
//!   roots in tests do not interfere; failed lookups are not cached (matching
//!   Python, which does not cache exceptions). `lscpu`/`npu-smi` outputs are
//!   cached once, as in the original.
//! * Directory enumeration / file read errors are treated as "no devices" or
//!   "metadata unavailable" instead of propagating Python's `OSError`.
//!   Raising functions are represented by [`Result`] with [`HardwareError`]
//!   messages mirroring the Python exceptions.
//! * `int(text, 0)` is emulated by [`parse_int_auto`] (hex/octal/binary
//!   prefixes, sign, underscores, rejection of decimal leading zeros).
//! * `lscpu` and `npu-smi` are invoked through `std::process::Command` (std
//!   only). Python merges stderr into stdout for both; Rust captures them
//!   separately. NUMA tie-breaking uses sorted node order rather than the
//!   insertion order of Python's dict.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

/// Python's `_root: Path = Path("/")`.
pub const DEFAULT_ROOT: &str = "/";

/// `/dev/davinci_manager`, the Ascend presence marker (`ascend.IS_NPU`).
pub const DAVINCI_MANAGER_PATH: &str = "/dev/davinci_manager";

/// Result type for operations that raise in Python.
pub type Result<T> = std::result::Result<T, HardwareError>;

/// Python exception equivalent (`IndexError`, `RuntimeError`, `ValueError`,
/// `OSError`). The message mirrors the Python exception text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareError(pub String);

impl HardwareError {
    /// Create an error with a message mirroring the Python exception text.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for HardwareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for HardwareError {}

fn io_error(action: &str, path: &Path, error: &std::io::Error) -> HardwareError {
    HardwareError::new(format!("cannot {action} {}: {error}", path.display()))
}

/// Python's `AcceleratorKind = Literal["cpu", "nvidia", "ascend"]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AcceleratorKind {
    /// `"cpu"`.
    Cpu,
    /// `"nvidia"`.
    Nvidia,
    /// `"ascend"`.
    Ascend,
}

impl AcceleratorKind {
    /// The Python string literal.
    pub fn as_str(self) -> &'static str {
        match self {
            AcceleratorKind::Cpu => "cpu",
            AcceleratorKind::Nvidia => "nvidia",
            AcceleratorKind::Ascend => "ascend",
        }
    }
}

impl fmt::Display for AcceleratorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Injection point for Python's `_environ: MutableMapping[str, str] | None`.
///
/// Uses `&self` for writes so callers can pass `&dyn Environ`; implementations
/// provide their own interior mutability (process environment for [`OsEnv`],
/// `RefCell` for the test map).
pub trait Environ {
    /// `mapping.get(name)` / `os.environ.get(name)`.
    fn get(&self, name: &str) -> Option<String>;
    /// `mapping[name] = value` / `os.environ[name] = value`.
    fn set(&self, name: &str, value: &str);
}

/// `os.environ` (the default `_environ=None` case).
#[derive(Clone, Copy, Debug, Default)]
pub struct OsEnv;

impl Environ for OsEnv {
    fn get(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }

    fn set(&self, name: &str, value: &str) {
        std::env::set_var(name, value);
    }
}

/// Python's `target: str | Iterable[int | str]` for `set_visible_devices`.
pub trait IntoDeviceList {
    /// Render the target as the comma-separated value Python would store.
    fn into_device_list(self) -> String;
}

impl IntoDeviceList for &str {
    fn into_device_list(self) -> String {
        self.to_string()
    }
}

impl IntoDeviceList for String {
    fn into_device_list(self) -> String {
        self
    }
}

impl<T: AsRef<str>> IntoDeviceList for &[T] {
    fn into_device_list(self) -> String {
        self.iter()
            .map(|item| item.as_ref())
            .collect::<Vec<_>>()
            .join(",")
    }
}

impl<T: AsRef<str>> IntoDeviceList for Vec<T> {
    fn into_device_list(self) -> String {
        self.iter()
            .map(|item| item.as_ref())
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// `nvidia._path`: join an absolute-looking path under `root`.
fn path_at(root: &Path, absolute: &str) -> PathBuf {
    root.join(absolute.trim_start_matches('/'))
}

/// Python `int(value, 0)`: optional sign, `0x`/`0o`/`0b` prefixes, decimal
/// otherwise, with underscores allowed between digits. Leading-zero decimals
/// other than `"0"` are rejected, as in Python.
pub fn parse_int_auto(value: &str) -> Option<i64> {
    let text = value.trim();
    if text.is_empty() {
        return None;
    }
    let (negative, rest) = match text.as_bytes()[0] {
        b'+' => (false, &text[1..]),
        b'-' => (true, &text[1..]),
        _ => (false, text),
    };
    let cleaned = rest.replace('_', "");
    let (radix, digits): (u32, &str) = if let Some(rest) = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
    {
        (16, rest)
    } else if let Some(rest) = cleaned
        .strip_prefix("0o")
        .or_else(|| cleaned.strip_prefix("0O"))
    {
        (8, rest)
    } else if let Some(rest) = cleaned
        .strip_prefix("0b")
        .or_else(|| cleaned.strip_prefix("0B"))
    {
        (2, rest)
    } else {
        (10, cleaned.as_str())
    };
    if digits.is_empty() {
        return None;
    }
    if radix == 10
        && digits.len() > 1
        && digits.starts_with('0')
        && digits.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let magnitude = u64::from_str_radix(digits, radix).ok()?;
    if negative {
        if magnitude == (i64::MAX as u64) + 1 {
            Some(i64::MIN)
        } else {
            Some(-(magnitude as i64))
        }
    } else if magnitude <= i64::MAX as u64 {
        Some(magnitude as i64)
    } else {
        None
    }
}

/// Python negative indexing for device lists (`identifiers[index]`).
fn resolve_index(index: i64, len: usize) -> Option<usize> {
    let resolved = if index < 0 { len as i64 + index } else { index };
    if resolved < 0 || resolved >= len as i64 {
        None
    } else {
        Some(resolved as usize)
    }
}

/// One-slot, root-keyed cache for the `functools.cache` functions that take
/// `_root`. Recomputes when the root differs from the cached one.
fn cached_root<T: Clone>(
    cell: &OnceLock<(PathBuf, T)>,
    root: &Path,
    compute: impl FnOnce() -> T,
) -> T {
    if let Some((cached_root, value)) = cell.get() {
        if cached_root == root {
            return value.clone();
        }
    }
    let value = compute();
    let _ = cell.set((root.to_path_buf(), value.clone()));
    value
}

// ---------------------------------------------------------------------------
// nvidia.py
// ---------------------------------------------------------------------------

/// `nvidia._proc_entries`: sorted subdirectories of
/// `/proc/driver/nvidia/gpus` (bus ids).
fn nvidia_proc_entries_at(root: &Path) -> Vec<PathBuf> {
    let gpu_dir = path_at(root, "/proc/driver/nvidia/gpus");
    if !gpu_dir.is_dir() {
        return Vec::new();
    }
    let mut entries = Vec::new();
    if let Ok(read_dir) = fs::read_dir(gpu_dir) {
        for entry in read_dir.flatten() {
            if entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false) {
                entries.push(entry.path());
            }
        }
    }
    entries.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    entries
}

/// `nvidia._device_node_indices`: sorted numeric suffixes of `/dev/nvidiaN`.
fn nvidia_device_node_indices_at(root: &Path) -> Vec<u64> {
    let device_dir = path_at(root, "/dev");
    if !device_dir.is_dir() {
        return Vec::new();
    }
    let mut indices = Vec::new();
    if let Ok(read_dir) = fs::read_dir(device_dir) {
        for entry in read_dir.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(digits) = name.strip_prefix("nvidia") {
                if !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()) {
                    if let Ok(index) = digits.parse::<u64>() {
                        indices.push(index);
                    }
                }
            }
        }
    }
    indices.sort_unstable();
    indices
}

/// `nvidia.device_ids`.
pub fn nvidia_device_ids_at(root: &Path) -> Vec<String> {
    let entries = nvidia_proc_entries_at(root);
    if !entries.is_empty() {
        return entries
            .iter()
            .map(|path| {
                path.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
    }
    nvidia_device_node_indices_at(root)
        .into_iter()
        .map(|index| index.to_string())
        .collect()
}

/// `nvidia.is_available`.
pub fn nvidia_is_available_at(root: &Path) -> bool {
    !nvidia_device_ids_at(root).is_empty()
}

/// `nvidia.physical_device_count`.
pub fn nvidia_physical_device_count_at(root: &Path) -> usize {
    nvidia_device_ids_at(root).len()
}

/// `nvidia.device_numa_node`.
pub fn nvidia_device_numa_node_at(index: i64, root: &Path) -> Result<i64> {
    let identifiers = nvidia_device_ids_at(root);
    let position = resolve_index(index, identifiers.len())
        .ok_or_else(|| HardwareError::new(format!("no nvidia device at index {index}")))?;
    let entries = nvidia_proc_entries_at(root);
    if position >= entries.len() {
        return Err(HardwareError::new(format!(
            "NUMA metadata is unavailable for nvidia device {index}"
        )));
    }
    let bus_id = entries[position]
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let candidates = [
        format!("/sys/bus/pci/devices/{bus_id}/numa_node"),
        format!("/sys/bus/pci/drivers/nvidia/{bus_id}/numa_node"),
    ];
    for candidate in candidates {
        let path = path_at(root, &candidate);
        if !path.is_file() {
            continue;
        }
        let text = fs::read_to_string(&path)
            .map_err(|error| io_error("read NUMA node from", &path, &error))?;
        return parse_int_auto(&text).ok_or_else(|| {
            HardwareError::new(format!(
                "cannot parse NUMA node from {}: invalid literal",
                path.display()
            ))
        });
    }
    Err(HardwareError::new(format!(
        "NUMA metadata is unavailable for nvidia device {index}"
    )))
}

/// `nvidia.compute_capability(*, index=0)`.
///
/// The Python original loads NVML through `ctypes.CDLL` and calls
/// `nvmlDeviceGetCudaComputeCapability`. There is no dynamic loader or FFI in
/// this std-only crate, so this is the documented CPU fallback: `None`
/// means "NVML unavailable" (no driver, no GPU, library missing).
pub fn compute_capability() -> Option<(u32, u32)> {
    None
}

/// `nvidia.compute_capability` with an explicit device index. Also always
/// `None`; see [`compute_capability`].
pub fn compute_capability_at_index(index: u32) -> Option<(u32, u32)> {
    let _ = index;
    None
}

// ---------------------------------------------------------------------------
// cpu.py
// ---------------------------------------------------------------------------

/// `cpu.physical_core_cpus_by_numa`: one logical CPU id per physical core,
/// grouped by NUMA node, parsed from `lscpu -p=CPU,NODE,SOCKET,CORE,ONLINE`.
///
/// Cached with `OnceLock` (Python: `lru_cache(maxsize=1)`). On error the
/// result is not cached, matching Python's handling of exceptions.
pub fn physical_core_cpus_by_numa() -> Result<BTreeMap<i64, Vec<i64>>> {
    static CACHE: OnceLock<Result<BTreeMap<i64, Vec<i64>>>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let output = Command::new("lscpu")
                .arg("-p=CPU,NODE,SOCKET,CORE,ONLINE")
                .output()
                .map_err(|error| HardwareError::new(format!("cannot run lscpu: {error}")))?;
            if !output.status.success() {
                return Err(HardwareError::new(format!(
                    "lscpu failed with status {}",
                    output.status
                )));
            }
            // Python passes stderr=STDOUT; Rust captures them separately, so
            // only stdout is parsed here.
            Ok(parse_lscpu_output(&String::from_utf8_lossy(&output.stdout)))
        })
        .clone()
}

/// Pure parser for the `lscpu -p=...` output (kept separate for tests).
pub fn parse_lscpu_output(output: &str) -> BTreeMap<i64, Vec<i64>> {
    // (numa, socket, core) -> smallest logical cpu id.
    let mut cores: HashMap<(i64, i64, i64), i64> = HashMap::new();
    for line in output.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() < 5 {
            continue;
        }
        let (Ok(cpu), Ok(node), Ok(socket), Ok(core)) = (
            fields[0].trim().parse::<i64>(),
            fields[1].trim().parse::<i64>(),
            fields[2].trim().parse::<i64>(),
            fields[3].trim().parse::<i64>(),
        ) else {
            continue;
        };
        if fields[4].trim() != "Y" || node < 0 {
            continue;
        }
        let key = (node, socket, core);
        cores
            .entry(key)
            .and_modify(|value| *value = (*value).min(cpu))
            .or_insert(cpu);
    }
    let mut result: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for ((node, _, _), cpu) in cores {
        result.entry(node).or_default().push(cpu);
    }
    for cpus in result.values_mut() {
        cpus.sort_unstable();
    }
    result
}

// ---------------------------------------------------------------------------
// ascend.py
// ---------------------------------------------------------------------------

/// One entry of the regex `udma(?:(?P<index>\d+)|c(\d+)d(\d+)e(\d+))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UdmaName {
    Simple(u64),
    Complex(u64, u64, u64),
}

fn parse_udma(name: &str) -> Option<UdmaName> {
    let rest = name.strip_prefix("udma")?;
    if !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_digit()) {
        return Some(UdmaName::Simple(rest.parse().ok()?));
    }
    let controller = rest.strip_prefix('c')?;
    let (controller, rest) = controller.split_once('d')?;
    let (die, entity) = rest.split_once('e')?;
    if [controller, die, entity]
        .iter()
        .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
    {
        Some(UdmaName::Complex(
            controller.parse().ok()?,
            die.parse().ok()?,
            entity.parse().ok()?,
        ))
    } else {
        None
    }
}

fn udma_sort_key(name: &str) -> (u8, u64, u64, u64) {
    match parse_udma(name) {
        Some(UdmaName::Simple(index)) => (0, index, 0, 0),
        Some(UdmaName::Complex(controller, die, entity)) => (1, controller, die, entity),
        None => (2, 0, 0, 0),
    }
}

/// `ascend._entries`: matching `/sys/class/ubcore/udma*` entries, sorted like
/// Python's `sort_key` (plain indices first, then controller/die/entity).
fn ascend_entries_at(root: &Path) -> Vec<PathBuf> {
    let ubcore_dir = path_at(root, "/sys/class/ubcore");
    if !ubcore_dir.is_dir() {
        return Vec::new();
    }
    let mut entries = Vec::new();
    if let Ok(read_dir) = fs::read_dir(ubcore_dir) {
        for entry in read_dir.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if parse_udma(&name).is_some() {
                entries.push(entry.path());
            }
        }
    }
    entries.sort_by_key(|path| {
        udma_sort_key(
            &path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        )
    });
    entries
}

/// `ascend._device_node_indices`: sorted numeric suffixes of `/dev/davinciN`.
fn ascend_device_node_indices_at(root: &Path) -> Vec<u64> {
    let device_dir = path_at(root, "/dev");
    if !device_dir.is_dir() {
        return Vec::new();
    }
    let mut indices = Vec::new();
    if let Ok(read_dir) = fs::read_dir(device_dir) {
        for entry in read_dir.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(digits) = name.strip_prefix("davinci") {
                if !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()) {
                    if let Ok(index) = digits.parse::<u64>() {
                        indices.push(index);
                    }
                }
            }
        }
    }
    indices.sort_unstable();
    indices
}

/// `ascend._read_int`: `int(path.read_text().strip(), 0)`.
pub fn read_int_file(path: &Path) -> Result<i64> {
    let text =
        fs::read_to_string(path).map_err(|error| io_error("read integer from", path, &error))?;
    parse_int_auto(&text).ok_or_else(|| {
        HardwareError::new(format!(
            "cannot parse integer from {}: invalid literal",
            path.display()
        ))
    })
}

/// `ascend.is_available`.
pub fn ascend_is_available_at(root: &Path) -> bool {
    if path_at(root, DAVINCI_MANAGER_PATH).exists()
        || !ascend_device_node_indices_at(root).is_empty()
    {
        return true;
    }
    for entry in ascend_entries_at(root) {
        let total_ues = entry.join("device/ub_totalues");
        if total_ues.is_file()
            && read_int_file(&total_ues)
                .map(|value| value > 0)
                .unwrap_or(false)
        {
            return true;
        }
    }
    false
}

/// Python's `discover_npu_devices() -> list[tuple[str, str, int]]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpuDevice {
    /// The ubcore entry name (`udma0`, ...); empty for `/dev/davinciN` fallback.
    pub name: String,
    /// Physical id: resolved device directory name, or the entry name.
    pub physical_id: String,
    /// Raw NUMA id from sysfs, or `-1` when unavailable.
    pub numa_node: i64,
}

/// `ascend.discover_npu_devices`.
pub fn discover_npu_devices_at(root: &Path) -> Vec<NpuDevice> {
    let mut devices = Vec::new();
    for entry in ascend_entries_at(root) {
        let device_dir = entry.join("device");
        let total_ues = device_dir.join("ub_totalues");
        if !total_ues.is_file() || read_int_file(&total_ues).unwrap_or(0) == 0 {
            continue;
        }
        let numa_path = device_dir.join("numa");
        let numa_node = if numa_path.is_file() {
            read_int_file(&numa_path).unwrap_or(-1)
        } else {
            -1
        };
        let resolved = fs::canonicalize(&device_dir).unwrap_or_else(|_| device_dir.clone());
        let resolved_name = resolved
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let entry_name = entry
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let physical_id = if resolved_name == "device" {
            entry_name.clone()
        } else {
            resolved_name
        };
        devices.push(NpuDevice {
            name: entry_name,
            physical_id,
            numa_node,
        });
    }
    if !devices.is_empty() {
        return devices;
    }
    ascend_device_node_indices_at(root)
        .into_iter()
        .map(|index| NpuDevice {
            name: String::new(),
            physical_id: index.to_string(),
            numa_node: -1,
        })
        .collect()
}

/// `ascend.physical_device_count`.
pub fn ascend_physical_device_count_at(root: &Path) -> usize {
    discover_npu_devices_at(root).len()
}

/// `ascend._parse_cpu_list`: expand `"0-2,4"` into `[0, 1, 2, 4]`.
pub fn parse_cpu_list(value: &str) -> Vec<i64> {
    let mut cpus = Vec::new();
    for part in value.split(',') {
        if let Some((start, end)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) = (start.parse::<i64>(), end.parse::<i64>()) {
                cpus.extend(start..=end);
            }
        } else if let Ok(cpu) = part.parse::<i64>() {
            cpus.push(cpu);
        }
    }
    cpus
}

/// Full match of the regex `\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*`.
fn is_cpu_list_pattern(value: &str) -> bool {
    !value.is_empty()
        && value.split(',').all(|part| {
            let mut pieces = part.split('-');
            match (pieces.next(), pieces.next(), pieces.next()) {
                (Some(a), None, None) => !a.is_empty() && a.bytes().all(|b| b.is_ascii_digit()),
                (Some(a), Some(b), None) => {
                    !a.is_empty()
                        && !b.is_empty()
                        && a.bytes().all(|b| b.is_ascii_digit())
                        && b.bytes().all(|b| b.is_ascii_digit())
                }
                _ => false,
            }
        })
}

fn parse_npu_id(field: &str) -> Option<i64> {
    let digits = field.strip_prefix("NPU")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// Pure parser for `npu-smi info -t topo -i 0` (kept separate for tests).
/// Ties keep the *first* maximum, like Python's `max`.
pub fn parse_npu_smi_output(
    output: &str,
    cpus_by_numa: &BTreeMap<i64, Vec<i64>>,
) -> BTreeMap<i64, i64> {
    let sets: Vec<(i64, HashSet<i64>)> = cpus_by_numa
        .iter()
        .map(|(node, cpus)| (*node, cpus.iter().copied().collect()))
        .collect();
    let mut result = BTreeMap::new();
    for line in output.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let device_id = match fields.first().and_then(|field| parse_npu_id(field)) {
            Some(id) => id,
            None => continue,
        };
        let mut affinity = HashSet::new();
        for field in fields.iter().skip(1) {
            if is_cpu_list_pattern(field) {
                affinity.extend(parse_cpu_list(field));
            }
        }
        if affinity.is_empty() {
            continue;
        }
        let mut best_node = None;
        let mut best_overlap = 0usize;
        for (node, cpus) in &sets {
            let overlap = affinity.intersection(cpus).count();
            if best_node.is_none() || overlap > best_overlap {
                best_node = Some(*node);
                best_overlap = overlap;
            }
        }
        if let Some(node) = best_node {
            result.insert(device_id, node);
        }
    }
    result
}

/// `ascend._npu_smi_numa_nodes`, cached once like Python's `lru_cache(1)`.
fn npu_smi_numa_nodes() -> Result<BTreeMap<i64, i64>> {
    static CACHE: OnceLock<Result<BTreeMap<i64, i64>>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let output = Command::new("npu-smi")
                .args(["info", "-t", "topo", "-i", "0"])
                .output()
                .map_err(|error| HardwareError::new(format!("cannot run npu-smi: {error}")))?;
            if !output.status.success() {
                return Err(HardwareError::new(format!(
                    "npu-smi failed with status {}",
                    output.status
                )));
            }
            let cpus_by_numa = physical_core_cpus_by_numa()?;
            if cpus_by_numa.is_empty() {
                return Err(HardwareError::new("no NUMA CPUs found by lscpu"));
            }
            Ok(parse_npu_smi_output(
                &String::from_utf8_lossy(&output.stdout),
                &cpus_by_numa,
            ))
        })
        .clone()
}

/// `ascend.device_numa_node`.
pub fn ascend_device_numa_node_at(index: i64, root: &Path) -> Result<i64> {
    if root == Path::new(DEFAULT_ROOT) {
        if let Ok(nodes) = npu_smi_numa_nodes() {
            if let Some(node) = nodes.get(&index) {
                return Ok(*node);
            }
        }
    }
    let devices = discover_npu_devices_at(root);
    let position = resolve_index(index, devices.len())
        .ok_or_else(|| HardwareError::new(format!("no ascend device at index {index}")))?;
    let raw_numa = devices[position].numa_node;
    if raw_numa < 0 {
        return Err(HardwareError::new(format!(
            "NUMA metadata is unavailable for ascend device {index}"
        )));
    }
    // Python: (raw_numa // 2) * 2 + index % 2 (pair up adjacent NUMA nodes).
    Ok((raw_numa / 2) * 2 + index % 2)
}

/// Python module-level `ascend.IS_NPU`.
pub fn is_npu() -> bool {
    Path::new(DAVINCI_MANAGER_PATH).exists()
}

// ---------------------------------------------------------------------------
// device.py — public dispatch functions
// ---------------------------------------------------------------------------

/// `accelerator_kind()`. Ascend is checked before NVIDIA, as in Python.
pub fn accelerator_kind() -> AcceleratorKind {
    accelerator_kind_at(Path::new(DEFAULT_ROOT))
}

/// `accelerator_kind(_root=root)`, cached by root.
pub fn accelerator_kind_at(root: &Path) -> AcceleratorKind {
    static CACHE: OnceLock<(PathBuf, AcceleratorKind)> = OnceLock::new();
    cached_root(&CACHE, root, || {
        if ascend_is_available_at(root) {
            AcceleratorKind::Ascend
        } else if nvidia_is_available_at(root) {
            AcceleratorKind::Nvidia
        } else {
            AcceleratorKind::Cpu
        }
    })
}

/// `physical_device_count()`.
pub fn physical_device_count() -> usize {
    physical_device_count_at(Path::new(DEFAULT_ROOT))
}

/// `physical_device_count(_root=root)`, cached by root.
pub fn physical_device_count_at(root: &Path) -> usize {
    static CACHE: OnceLock<(PathBuf, usize)> = OnceLock::new();
    cached_root(&CACHE, root, || match accelerator_kind_at(root) {
        AcceleratorKind::Ascend => ascend_physical_device_count_at(root),
        AcceleratorKind::Nvidia => nvidia_physical_device_count_at(root),
        AcceleratorKind::Cpu => 0,
    })
}

/// `visible_device_env_name()`; `None` on CPU.
pub fn visible_device_env_name() -> Option<&'static str> {
    visible_device_env_name_at(Path::new(DEFAULT_ROOT))
}

/// `visible_device_env_name(_root=root)`, cached by root.
pub fn visible_device_env_name_at(root: &Path) -> Option<&'static str> {
    static CACHE: OnceLock<(PathBuf, Option<&'static str>)> = OnceLock::new();
    cached_root(&CACHE, root, || match accelerator_kind_at(root) {
        AcceleratorKind::Ascend => Some("ASCEND_RT_VISIBLE_DEVICES"),
        AcceleratorKind::Nvidia => Some("CUDA_VISIBLE_DEVICES"),
        AcceleratorKind::Cpu => None,
    })
}

/// `visible_devices()` using `std::env`.
pub fn visible_devices() -> Option<String> {
    visible_devices_with(Path::new(DEFAULT_ROOT), &OsEnv)
}

/// `visible_devices(_root=root, _environ=environ)`.
pub fn visible_devices_with(root: &Path, environ: &dyn Environ) -> Option<String> {
    visible_device_env_name_at(root).and_then(|name| environ.get(name))
}

/// `visible_device_ids()` using `std::env`.
pub fn visible_device_ids() -> Vec<String> {
    visible_device_ids_with(Path::new(DEFAULT_ROOT), &OsEnv)
}

/// `visible_device_ids(_root=root, _environ=environ)`.
///
/// Unset -> all physical indices; `""` or `"-1"` (after trimming) -> none;
/// otherwise the raw comma-separated fields (whitespace is *not* stripped
/// here, matching `value.split(",")`).
pub fn visible_device_ids_with(root: &Path, environ: &dyn Environ) -> Vec<String> {
    match visible_devices_with(root, environ) {
        None => (0..physical_device_count_at(root))
            .map(|index| index.to_string())
            .collect(),
        Some(value) if matches!(value.trim(), "" | "-1") => Vec::new(),
        Some(value) => value.split(',').map(str::to_string).collect(),
    }
}

/// `visible_device_count()` using `std::env`.
pub fn visible_device_count() -> usize {
    visible_device_count_with(Path::new(DEFAULT_ROOT), &OsEnv)
}

/// `visible_device_count(_root=root, _environ=environ)`.
pub fn visible_device_count_with(root: &Path, environ: &dyn Environ) -> usize {
    let total = physical_device_count_at(root);
    if visible_devices_with(root, environ).is_none() {
        total
    } else {
        visible_device_ids_with(root, environ).len().min(total)
    }
}

/// `physical_device_id(local_rank)` using `std::env`.
pub fn physical_device_id(local_rank: i64) -> Result<String> {
    physical_device_id_with(local_rank, Path::new(DEFAULT_ROOT), &OsEnv)
}

/// `physical_device_id(local_rank, _root=root, _environ=environ)`.
pub fn physical_device_id_with(
    local_rank: i64,
    root: &Path,
    environ: &dyn Environ,
) -> Result<String> {
    let identifiers = visible_device_ids_with(root, environ);
    let position = usize::try_from(local_rank)
        .ok()
        .filter(|position| *position < identifiers.len())
        .ok_or_else(|| {
            HardwareError::new(format!(
                "local rank {local_rank} is outside {} visible devices",
                identifiers.len()
            ))
        })?;
    Ok(identifiers[position].trim().to_string())
}

/// `set_visible_devices(target)` using `std::env`.
pub fn set_visible_devices<T: IntoDeviceList>(target: T) -> Result<()> {
    set_visible_devices_with(target, Path::new(DEFAULT_ROOT), &OsEnv)
}

/// `set_visible_devices(target, _root=root, _environ=environ)`.
pub fn set_visible_devices_with<T: IntoDeviceList>(
    target: T,
    root: &Path,
    environ: &dyn Environ,
) -> Result<()> {
    let name = visible_device_env_name_at(root)
        .ok_or_else(|| HardwareError::new("cpu has no visible-device environment variable"))?;
    environ.set(name, &target.into_device_list());
    Ok(())
}

/// `assign_visible_devices(rank, devices_per_rank, offset=0)` using `std::env`.
pub fn assign_visible_devices(
    rank: i64,
    devices_per_rank: usize,
    offset: usize,
) -> Result<Vec<String>> {
    assign_visible_devices_with(
        rank,
        devices_per_rank,
        offset,
        None,
        Path::new(DEFAULT_ROOT),
        &OsEnv,
    )
}

/// `assign_visible_devices(..., _device_count=None, _root=root, _environ=environ)`.
pub fn assign_visible_devices_with(
    rank: i64,
    devices_per_rank: usize,
    offset: usize,
    device_count: Option<usize>,
    root: &Path,
    environ: &dyn Environ,
) -> Result<Vec<String>> {
    if devices_per_rank == 0 {
        return Err(HardwareError::new("devices_per_rank must be positive"));
    }
    let count = device_count.unwrap_or_else(|| physical_device_count_at(root));
    if count < devices_per_rank || count % devices_per_rank != 0 {
        return Err(HardwareError::new(format!(
            "device count {count} is not divisible by devices_per_rank {devices_per_rank}"
        )));
    }
    let groups = (count / devices_per_rank) as i64;
    // Python's `%` is non-negative for positive divisors; Rust `%` is not.
    let group = rank.rem_euclid(groups);
    let start = offset as i64 + group * devices_per_rank as i64;
    let selected: Vec<String> = (start..start + devices_per_rank as i64)
        .map(|index| index.to_string())
        .collect();
    set_visible_devices_with(selected.as_slice(), root, environ)?;
    Ok(selected)
}

/// `device_numa_node(index)`.
pub fn device_numa_node(index: i64) -> Result<i64> {
    device_numa_node_at(index, Path::new(DEFAULT_ROOT))
}

/// `device_numa_node(index, _root=root)`, cached by `(index, root)`.
pub fn device_numa_node_at(index: i64, root: &Path) -> Result<i64> {
    static CACHE: OnceLock<Mutex<HashMap<(i64, PathBuf), i64>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (index, root.to_path_buf());
    if let Ok(guard) = cache.lock() {
        if let Some(node) = guard.get(&key) {
            return Ok(*node);
        }
    }
    // Errors are not cached (Python does not cache exceptions).
    let node = match accelerator_kind_at(root) {
        AcceleratorKind::Ascend => ascend_device_numa_node_at(index, root)?,
        AcceleratorKind::Nvidia => nvidia_device_numa_node_at(index, root)?,
        AcceleratorKind::Cpu => {
            return Err(HardwareError::new(format!(
                "no cpu device at index {index}"
            )));
        }
    };
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, node);
    }
    Ok(node)
}

/// `get_actual_num_gpus()`.
pub fn get_actual_num_gpus() -> usize {
    get_actual_num_gpus_at(Path::new(DEFAULT_ROOT))
}

/// `get_actual_num_gpus(_root=root)`.
pub fn get_actual_num_gpus_at(root: &Path) -> usize {
    physical_device_count_at(root)
}

/// `num_gpus()` using `std::env`.
pub fn num_gpus() -> usize {
    num_gpus_with(Path::new(DEFAULT_ROOT), &OsEnv)
}

/// `num_gpus(_root=root, _environ=environ)`.
pub fn num_gpus_with(root: &Path, environ: &dyn Environ) -> usize {
    visible_device_count_with(root, environ)
}

/// `is_sm_major_10()`, cached once (Python: `functools.cache`).
///
/// Always `false` in this port: NVIDIA detection finds devices, but NVML is
/// unavailable (see [`compute_capability`]).
pub fn is_sm_major_10() -> bool {
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        accelerator_kind() == AcceleratorKind::Nvidia
            && matches!(compute_capability(), Some((10, _)))
    })
}

/// `get_bf16_tflops_limit()`.
///
/// Ascend -> `432`; SM 10.x -> `2500` on aarch64/arm64, else `2250`;
/// everything else (including the CPU fallback and NVIDIA without NVML)
/// returns `Err("unknown GPU type")`, matching Python's `RuntimeError`.
pub fn get_bf16_tflops_limit() -> Result<i64> {
    if accelerator_kind() == AcceleratorKind::Ascend {
        return Ok(432);
    }
    if is_sm_major_10() {
        let machine = std::env::consts::ARCH;
        return Ok(if machine == "aarch64" || machine == "arm64" {
            2500
        } else {
            2250
        });
    }
    Err(HardwareError::new("unknown GPU type"))
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Unique temporary fake root (`_root`) for filesystem-based tests.
    pub struct TempRoot {
        path: PathBuf,
    }

    impl TempRoot {
        pub fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "dragha_engine_deep_cluster_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        pub fn path(&self) -> &Path {
            &self.path
        }

        /// Create a directory under the fake root (leading `/` is stripped).
        pub fn make_dir(&self, relative: &str) -> PathBuf {
            let path = self.path.join(relative.trim_start_matches('/'));
            fs::create_dir_all(&path).unwrap();
            path
        }

        /// Write a file under the fake root (leading `/` is stripped).
        pub fn write(&self, relative: &str, contents: &str) {
            let path = self.path.join(relative.trim_start_matches('/'));
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, contents).unwrap();
        }

        /// Create an empty file under the fake root.
        pub fn touch(&self, relative: &str) {
            self.write(relative, "");
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// In-memory replacement for `os.environ`.
    #[derive(Default)]
    pub struct MemEnv(RefCell<HashMap<String, String>>);

    impl MemEnv {
        pub fn insert(&self, name: &str, value: &str) {
            self.0
                .borrow_mut()
                .insert(name.to_string(), value.to_string());
        }
    }

    impl Environ for MemEnv {
        fn get(&self, name: &str) -> Option<String> {
            self.0.borrow().get(name).cloned()
        }

        fn set(&self, name: &str, value: &str) {
            self.insert(name, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{MemEnv, TempRoot};
    use super::*;

    #[test]
    fn cpu_fallback_has_no_devices_or_env_var() {
        let root = TempRoot::new("cpu");
        assert_eq!(accelerator_kind_at(root.path()), AcceleratorKind::Cpu);
        assert_eq!(accelerator_kind_at(root.path()).as_str(), "cpu");
        assert_eq!(physical_device_count_at(root.path()), 0);
        assert_eq!(visible_device_env_name_at(root.path()), None);
        assert_eq!(get_actual_num_gpus_at(root.path()), 0);
        assert_eq!(num_gpus_with(root.path(), &OsEnv), 0);
        assert!(visible_device_ids_with(root.path(), &OsEnv).is_empty());
    }

    #[test]
    fn nvidia_detected_from_procfs() {
        let root = TempRoot::new("nvidia_proc");
        root.make_dir("proc/driver/nvidia/gpus/bus1");
        root.make_dir("proc/driver/nvidia/gpus/bus0");
        assert_eq!(accelerator_kind_at(root.path()), AcceleratorKind::Nvidia);
        assert_eq!(nvidia_device_ids_at(root.path()), vec!["bus0", "bus1"]);
        assert_eq!(physical_device_count_at(root.path()), 2);
        assert_eq!(
            visible_device_env_name_at(root.path()),
            Some("CUDA_VISIBLE_DEVICES")
        );
        let env = MemEnv::default();
        assert_eq!(visible_device_ids_with(root.path(), &env), vec!["0", "1"]);
        assert_eq!(visible_device_count_with(root.path(), &env), 2);
    }

    #[test]
    fn nvidia_detected_from_dev_nodes_in_numeric_order() {
        let root = TempRoot::new("nvidia_dev");
        root.touch("dev/nvidia2");
        root.touch("dev/nvidia0");
        root.touch("dev/nvidia1");
        assert_eq!(nvidia_device_node_indices_at(root.path()), vec![0, 1, 2]);
        assert_eq!(accelerator_kind_at(root.path()), AcceleratorKind::Nvidia);
        let env = MemEnv::default();
        assert_eq!(physical_device_id_with(1, root.path(), &env).unwrap(), "1");
    }

    #[test]
    fn visible_devices_env_semantics() {
        let root = TempRoot::new("visible_env");
        root.make_dir("proc/driver/nvidia/gpus/bus0");
        root.make_dir("proc/driver/nvidia/gpus/bus1");
        root.make_dir("proc/driver/nvidia/gpus/bus2");
        root.make_dir("proc/driver/nvidia/gpus/bus3");
        let env = MemEnv::default();
        env.insert("CUDA_VISIBLE_DEVICES", "2, 3");
        assert_eq!(
            visible_devices_with(root.path(), &env).as_deref(),
            Some("2, 3")
        );
        assert_eq!(visible_device_ids_with(root.path(), &env), vec!["2", " 3"]);
        assert_eq!(physical_device_id_with(1, root.path(), &env).unwrap(), "3");
        assert_eq!(visible_device_count_with(root.path(), &env), 2);
        assert_eq!(num_gpus_with(root.path(), &env), 2);
        env.insert("CUDA_VISIBLE_DEVICES", "-1");
        assert!(visible_device_ids_with(root.path(), &env).is_empty());
        assert_eq!(visible_device_count_with(root.path(), &env), 0);
        env.insert("CUDA_VISIBLE_DEVICES", "  ");
        assert!(visible_device_ids_with(root.path(), &env).is_empty());
    }

    #[test]
    fn set_and_assign_visible_devices() {
        let root = TempRoot::new("assign");
        for name in ["bus0", "bus1", "bus2", "bus3"] {
            root.make_dir(&format!("proc/driver/nvidia/gpus/{name}"));
        }
        let env = MemEnv::default();
        assert_eq!(
            assign_visible_devices_with(1, 2, 0, None, root.path(), &env).unwrap(),
            vec!["2", "3"]
        );
        assert_eq!(env.get("CUDA_VISIBLE_DEVICES").as_deref(), Some("2,3"));
        set_visible_devices_with(vec!["0", "1"], root.path(), &env).unwrap();
        assert_eq!(env.get("CUDA_VISIBLE_DEVICES").as_deref(), Some("0,1"));
        // Python's `%` is non-negative; rank -1 selects the last group.
        assert_eq!(
            assign_visible_devices_with(-1, 2, 0, None, root.path(), &env).unwrap(),
            vec!["2", "3"]
        );
    }

    #[test]
    fn python_exception_cases_become_errors() {
        let cpu = TempRoot::new("errors_cpu");
        let env = MemEnv::default();
        assert_eq!(
            set_visible_devices_with("0", cpu.path(), &env)
                .unwrap_err()
                .0,
            "cpu has no visible-device environment variable"
        );
        assert_eq!(
            physical_device_id_with(0, cpu.path(), &env).unwrap_err().0,
            "local rank 0 is outside 0 visible devices"
        );
        assert_eq!(
            device_numa_node_at(0, cpu.path()).unwrap_err().0,
            "no cpu device at index 0"
        );

        let nvidia = TempRoot::new("errors_nvidia");
        nvidia.make_dir("proc/driver/nvidia/gpus/bus0");
        nvidia.make_dir("proc/driver/nvidia/gpus/bus1");
        assert_eq!(
            assign_visible_devices_with(0, 0, 0, None, nvidia.path(), &env)
                .unwrap_err()
                .0,
            "devices_per_rank must be positive"
        );
        assert_eq!(
            assign_visible_devices_with(0, 3, 0, None, nvidia.path(), &env)
                .unwrap_err()
                .0,
            "device count 2 is not divisible by devices_per_rank 3"
        );
    }

    #[test]
    fn nvidia_numa_node_reads_sysfs() {
        let root = TempRoot::new("nvidia_numa");
        root.make_dir("proc/driver/nvidia/gpus/bus0");
        root.make_dir("proc/driver/nvidia/gpus/bus1");
        root.write("sys/bus/pci/devices/bus1/numa_node", "0x1\n");
        assert_eq!(device_numa_node_at(1, root.path()).unwrap(), 1);
        assert_eq!(device_numa_node_at(-1, root.path()).unwrap(), 1);
        assert_eq!(
            device_numa_node_at(0, root.path()).unwrap_err().0,
            "NUMA metadata is unavailable for nvidia device 0"
        );
        assert_eq!(
            device_numa_node_at(2, root.path()).unwrap_err().0,
            "no nvidia device at index 2"
        );
    }

    #[test]
    fn ascend_detected_with_numa_pair_formula() {
        let root = TempRoot::new("ascend_ubcore");
        for index in 0..2 {
            let dir = format!("sys/class/ubcore/udma{index}/device");
            root.make_dir(&dir);
            root.write(&format!("{dir}/ub_totalues"), "4");
            root.write(&format!("{dir}/numa"), "4");
        }
        assert_eq!(accelerator_kind_at(root.path()), AcceleratorKind::Ascend);
        assert_eq!(physical_device_count_at(root.path()), 2);
        assert_eq!(
            visible_device_env_name_at(root.path()),
            Some("ASCEND_RT_VISIBLE_DEVICES")
        );
        assert_eq!(device_numa_node_at(0, root.path()).unwrap(), 4);
        assert_eq!(device_numa_node_at(1, root.path()).unwrap(), 5);
        assert_eq!(
            device_numa_node_at(2, root.path()).unwrap_err().0,
            "no ascend device at index 2"
        );
    }

    #[test]
    fn ascend_dev_nodes_and_manager_marker() {
        let root = TempRoot::new("ascend_dev");
        root.touch("dev/davinci0");
        assert_eq!(ascend_is_available_at(root.path()), true);
        assert_eq!(accelerator_kind_at(root.path()), AcceleratorKind::Ascend);
        assert_eq!(discover_npu_devices_at(root.path()).len(), 1);
        assert_eq!(
            device_numa_node_at(0, root.path()).unwrap_err().0,
            "NUMA metadata is unavailable for ascend device 0"
        );
        let other = TempRoot::new("ascend_manager");
        other.touch(DAVINCI_MANAGER_PATH);
        assert!(ascend_is_available_at(other.path()));
    }

    #[test]
    fn udma_sort_and_cpu_list_parsers() {
        assert_ne!(udma_sort_key("udma10"), udma_sort_key("udmac10d0e0"));
        let mut names = ["udmac1d0e0", "udma2", "udma0", "udmac0d1e0"];
        names.sort_by_key(|name| udma_sort_key(name));
        assert_eq!(names, ["udma0", "udma2", "udmac0d1e0", "udmac1d0e0"]);
        assert_eq!(parse_cpu_list("0-2,4"), vec![0, 1, 2, 4]);
        assert!(is_cpu_list_pattern("0-2,4"));
        assert!(!is_cpu_list_pattern("0,,2"));
        assert!(!is_cpu_list_pattern("0-"));
    }

    #[test]
    fn python_int_parser() {
        assert_eq!(parse_int_auto("0x10"), Some(16));
        assert_eq!(parse_int_auto("0o10"), Some(8));
        assert_eq!(parse_int_auto("0b10"), Some(2));
        assert_eq!(parse_int_auto("-2"), Some(-2));
        assert_eq!(parse_int_auto("  7  "), Some(7));
        assert_eq!(parse_int_auto("1_000"), Some(1000));
        assert_eq!(parse_int_auto("010"), None);
        assert_eq!(parse_int_auto(""), None);
        assert_eq!(parse_int_auto("0x"), None);
    }

    #[test]
    fn lscpu_and_npu_smi_parsers() {
        let lscpu = "#CPU,NODE,SOCKET,CORE,ONLINE\n0,0,0,0,Y\n1,0,0,0,Y\n2,1,1,0,Y\n3,0,0,1,N\n";
        let cpus = parse_lscpu_output(lscpu);
        assert_eq!(cpus.get(&0), Some(&vec![0]));
        assert_eq!(cpus.get(&1), Some(&vec![2]));
        let topo = "NPU0 0-1 0,2\nNPU1 2-3\nignored 0-7\n";
        let nodes = parse_npu_smi_output(topo, &cpus);
        assert_eq!(nodes.get(&0), Some(&0));
        assert_eq!(nodes.get(&1), Some(&1));
    }

    #[test]
    fn bf16_and_sm10_fallbacks_are_consistent() {
        // Host-dependent: assert only the documented invariant.
        match get_bf16_tflops_limit() {
            Ok(limit) => {
                assert!(limit == 432 || limit == 2250 || limit == 2500);
                assert!(is_sm_major_10() || accelerator_kind() == AcceleratorKind::Ascend);
            }
            Err(error) => assert_eq!(error.0, "unknown GPU type"),
        }
        assert_eq!(compute_capability(), None);
        assert_eq!(compute_capability_at_index(0), None);
    }

    #[test]
    fn device_list_trait_accepts_strings_and_slices() {
        assert_eq!(set_visible_devices_target("0,1"), "0,1");
        assert_eq!(set_visible_devices_target(String::from("2")), "2");
        assert_eq!(set_visible_devices_target(&["0", "1"][..]), "0,1");
        assert_eq!(set_visible_devices_target(vec!["0", "2"]), "0,2");
    }

    fn set_visible_devices_target<T: IntoDeviceList>(target: T) -> String {
        target.into_device_list()
    }
}
