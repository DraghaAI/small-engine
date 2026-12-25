//! Ported from Python: `deep_cluster/topology/__init__.py`,
//! `deep_cluster/topology/bind.py`.
//!
//! `__init__.py` only re-exports the three functions of `bind.py`. Names and
//! behaviour are kept:
//!
//! * [`which_numa`] maps a visible accelerator ordinal (NVIDIA or Ascend) or
//!   an InfiniBand device to its NUMA node. `_root`/`_environ` injection is
//!   available as [`which_numa_with`]; the plain function uses `/` and
//!   [`OsEnv`](crate::deep_cluster::hardware::OsEnv).
//! * [`bind_numa`] used `ctypes.CDLL("libnuma.so.1")` for CPU affinity and
//!   `set_mempolicy(MPOL_BIND, ...)`. There is no FFI/dynamic loader in this
//!   std-only crate, so it is a documented CPU fallback: it always returns
//!   `-1`, the Python error return code. [`MPOL_BIND`] is kept as a constant.
//! * [`set_cpu_affinity`] used `psutil`; no process-affinity API exists in
//!   std, so it is a documented no-op that accepts any iterable of CPU ids.
//!
//! Python's `assert i_gpu is not None or i_ib is not None` and the conversion
//! of `IndexError` to `AssertionError("no such GPU found")` become
//! [`HardwareError`] results. `_perror` (printing `errno` to stderr) has no
//! counterpart because `bind_numa` never reaches libnuma.

use std::fs;
use std::path::Path;

use crate::deep_cluster::hardware::{self, AcceleratorKind, Environ, HardwareError, OsEnv, Result};

/// Python `MPOL_BIND = 2`.
pub const MPOL_BIND: i32 = 2;

/// `which_numa(i_gpu=None, i_ib=None)` using `/` and the process environment.
pub fn which_numa(i_gpu: Option<i64>, i_ib: Option<i64>) -> Result<i64> {
    which_numa_with(i_gpu, i_ib, Path::new(hardware::DEFAULT_ROOT), &OsEnv)
}

/// `which_numa(i_gpu=None, i_ib=None, _root=root, _environ=environ)`.
///
/// When both indices are supplied the GPU index wins, as in Python.
pub fn which_numa_with(
    i_gpu: Option<i64>,
    i_ib: Option<i64>,
    root: &Path,
    environ: &dyn Environ,
) -> Result<i64> {
    match (i_gpu, i_ib) {
        (None, None) => Err(HardwareError::new(
            "specify either a GPU index or an IB index",
        )),
        (Some(gpu), _) => which_numa_gpu(gpu, root, environ),
        (None, Some(ib)) => which_numa_ib(ib, root),
    }
}

/// Trailing digits, equivalent to `re.search(r"(\d+)$", identifier)`.
fn trailing_digits(identifier: &str) -> Option<i64> {
    let count = identifier
        .bytes()
        .rev()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    if count == 0 {
        return None;
    }
    identifier[identifier.len() - count..].parse().ok()
}

/// GPU branch of `which_numa`: visible ordinal -> physical id -> NUMA node.
fn which_numa_gpu(i_gpu: i64, root: &Path, environ: &dyn Environ) -> Result<i64> {
    let identifier = hardware::physical_device_id_with(i_gpu, root, environ)
        .map_err(|_| HardwareError::new("no such GPU found"))?;
    // Python treats a leading "-" (e.g. visible devices "-1,0") as no GPU.
    if identifier.starts_with('-') {
        return Err(HardwareError::new("no such GPU found"));
    }
    let physical_index = if hardware::accelerator_kind_at(root) == AcceleratorKind::Ascend {
        // Ascend physical ids may be names ending in digits ("udma0").
        trailing_digits(&identifier)
            .or_else(|| identifier.parse().ok())
            .ok_or_else(|| {
                HardwareError::new(format!("invalid device identifier {identifier:?}"))
            })?
    } else {
        identifier
            .parse::<i64>()
            .map_err(|_| HardwareError::new(format!("invalid device identifier {identifier:?}")))?
    };
    hardware::device_numa_node_at(physical_index, root)
}

/// InfiniBand branch of `which_numa`.
fn which_numa_ib(i_ib: i64, root: &Path) -> Result<i64> {
    let path = root.join(format!("sys/class/infiniband/mlx5_{i_ib}/device/numa_node"));
    let text = fs::read_to_string(&path).map_err(|_| {
        HardwareError::new(format!(
            "cannot read InfiniBand NUMA node from {}",
            path.display()
        ))
    })?;
    hardware::parse_int_auto(&text).ok_or_else(|| {
        HardwareError::new(format!(
            "cannot parse InfiniBand NUMA node from {}",
            path.display()
        ))
    })
}

/// `bind_numa(node) -> int` CPU fallback.
///
/// Python allocates NUMA cpu/node masks with libnuma, sets the process CPU
/// affinity and `set_mempolicy(MPOL_BIND, ...)`, returning `0` on success and
/// `-1` on failure. Without libnuma FFI this port always returns `-1` (the
/// Python failure code); it does not change affinity or memory policy.
pub fn bind_numa(_node: i64) -> i32 {
    -1
}

/// `set_cpu_affinity(cpus)` CPU fallback (Python used `psutil`).
///
/// Accepts any iterable of CPU ids and consumes it, but does not change the
/// process affinity: std exposes no affinity API.
pub fn set_cpu_affinity<I>(cpus: I)
where
    I: IntoIterator<Item = usize>,
{
    let _ = cpus.into_iter().count();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deep_cluster::hardware::test_support::{MemEnv, TempRoot};

    #[test]
    fn which_numa_requires_an_index() {
        assert_eq!(
            which_numa(None, None).unwrap_err().0,
            "specify either a GPU index or an IB index"
        );
    }

    #[test]
    fn which_numa_maps_visible_gpu_to_physical_numa() {
        let root = TempRoot::new("topo_gpu");
        for (index, node) in [("bus0", "0"), ("bus1", "0"), ("bus2", "1"), ("bus3", "1")] {
            root.make_dir(&format!("proc/driver/nvidia/gpus/{index}"));
            root.write(&format!("sys/bus/pci/devices/{index}/numa_node"), node);
        }
        let env = MemEnv::default();
        env.insert("CUDA_VISIBLE_DEVICES", "2,3");
        assert_eq!(
            which_numa_with(Some(0), None, root.path(), &env).unwrap(),
            1
        );
        assert_eq!(
            which_numa_with(Some(1), None, root.path(), &env).unwrap(),
            1
        );
        assert_eq!(
            which_numa_with(Some(2), None, root.path(), &env)
                .unwrap_err()
                .0,
            "no such GPU found"
        );
        // A GPU index wins over an IB index when both are given.
        assert_eq!(
            which_numa_with(Some(0), Some(9), root.path(), &env).unwrap(),
            1
        );
        env.insert("CUDA_VISIBLE_DEVICES", "-1");
        assert_eq!(
            which_numa_with(Some(0), None, root.path(), &env)
                .unwrap_err()
                .0,
            "no such GPU found"
        );
    }

    #[test]
    fn which_numa_ascend_identifier_uses_trailing_digits() {
        let root = TempRoot::new("topo_ascend");
        for index in 0..2 {
            let dir = format!("sys/class/ubcore/udma{index}/device");
            root.make_dir(&dir);
            root.write(&format!("{dir}/ub_totalues"), "4");
            root.write(&format!("{dir}/numa"), "4");
        }
        let env = MemEnv::default();
        assert_eq!(
            which_numa_with(Some(1), None, root.path(), &env).unwrap(),
            5
        );
    }

    #[test]
    fn which_numa_infiniband() {
        let root = TempRoot::new("topo_ib");
        root.write("sys/class/infiniband/mlx5_0/device/numa_node", "0x1\n");
        assert_eq!(
            which_numa_with(None, Some(0), root.path(), &OsEnv).unwrap(),
            1
        );
        let error = which_numa_with(None, Some(1), root.path(), &OsEnv)
            .unwrap_err()
            .0;
        assert!(error.starts_with("cannot read InfiniBand NUMA node from"));
        root.write("sys/class/infiniband/mlx5_2/device/numa_node", "garbage");
        let error = which_numa_with(None, Some(2), root.path(), &OsEnv)
            .unwrap_err()
            .0;
        assert!(error.starts_with("cannot parse InfiniBand NUMA node from"));
    }

    #[test]
    fn trailing_digits_matches_python_regex() {
        assert_eq!(trailing_digits("udma12"), Some(12));
        assert_eq!(trailing_digits("7"), Some(7));
        assert_eq!(trailing_digits("npu"), None);
        assert_eq!(trailing_digits("a1b2"), Some(2));
    }

    #[test]
    fn binding_helpers_are_documented_fallbacks() {
        assert_eq!(MPOL_BIND, 2);
        assert_eq!(bind_numa(0), -1);
        assert_eq!(bind_numa(3), -1);
        set_cpu_affinity([] as [usize; 0]);
        set_cpu_affinity([0usize, 1, 2]);
        set_cpu_affinity(vec![4usize, 5]);
    }
}
