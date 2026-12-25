//! Ported from Python: dragha_engine/model_executor/utils.py
//!
//! Ported host-side helpers: set_random_seed, reconstruct_param, parse_values
//! and the move-only Movable wrapper.
//!
//! Caveats / CPU stand-ins:
//! * Python seeds three independent global RNGs (random, numpy, torch) plus all
//!   CUDA generators. Here a single host seed is recorded in an AtomicU64 and a
//!   deterministic std-only SplitMix64 (CpuRng) reproduces a seed stream.
//!   FIXME(gpu): torch.manual_seed / cuda.manual_seed_all have no Rust backend.
//! * reconstruct_param rebuilds a torch.nn.Parameter sharing .data and copying
//!   the custom .sf attribute. Rust uses Rc<RefCell<Vec<T>>> for shared storage;
//!   requires_grad is forced to false. FIXME(gpu): bf16/fp8 dtype, CUDA storage
//!   and autograd are not modelled.
//! * parse_values returns Err(String) with the original Chinese ValueError text
//!   instead of raising; i64 replaces Python's arbitrary-precision int.
//! * The Python move() method is a Rust keyword, so it is exposed as r#move (with
//!   take() as an alias). This is a different type from models::qwen4::Movable:
//!   it models strict single ownership, not deferred CPU materialisation.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

static ACTIVE_SEED: AtomicU64 = AtomicU64::new(0);

/// set_random_seed(seed). Records the seed and makes CpuRng::seeded()
/// deterministic. FIXME(gpu): CUDA/CANN generator seeding is not available.
pub fn set_random_seed(seed: u64) {
    ACTIVE_SEED.store(seed, Ordering::Relaxed);
}

/// The seed most recently passed to set_random_seed (0 initially).
pub fn current_seed() -> u64 {
    ACTIVE_SEED.load(Ordering::Relaxed)
}

/// Host-side deterministic RNG (SplitMix64). std-only replacement for the
/// random/numpy/torch generators seeded by set_random_seed.
#[derive(Clone, Debug)]
pub struct CpuRng {
    state: u64,
}

impl CpuRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Seed from the value recorded by set_random_seed.
    pub fn seeded() -> Self {
        Self::new(current_seed())
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1), matching torch.rand / random.random closely enough
    /// for host-side parity tests (not bit-identical to either).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Typed stand-in for torch.nn.Parameter. data is shared between the original
/// and its reconstructed copy; sf is the FP8 scale-factor attribute carried
/// by DraghaEngine parameters.
#[derive(Debug)]
pub struct Param<T> {
    data: Rc<RefCell<Vec<T>>>,
    pub shape: Vec<usize>,
    pub requires_grad: bool,
    pub sf: Option<Vec<i32>>,
}

impl<T: Clone> Param<T> {
    /// Construct a trainable parameter (Python default requires_grad=True).
    pub fn new(data: Vec<T>, shape: Vec<usize>) -> Self {
        let expected: usize = if shape.is_empty() {
            data.len()
        } else {
            shape.iter().product()
        };
        assert_eq!(data.len(), expected, "data length must match shape");
        Self {
            data: Rc::new(RefCell::new(data)),
            shape,
            requires_grad: true,
            sf: None,
        }
    }

    pub fn with_sf(mut self, sf: Vec<i32>) -> Self {
        self.sf = Some(sf);
        self
    }

    /// Snapshot of the current values (like param.data.clone()).
    pub fn read(&self) -> Vec<T> {
        self.data.borrow().clone()
    }

    /// Shared-storage write, visible through every reconstructed parameter.
    pub fn write(&self, values: &[T]) {
        let mut data = self.data.borrow_mut();
        assert_eq!(values.len(), data.len(), "write length mismatch");
        data.clone_from_slice(values);
    }

    /// Identity of the shared storage, for parity assertions.
    pub fn storage_id(&self) -> usize {
        Rc::as_ptr(&self.data) as usize
    }
}

/// reconstruct_param(param): new Parameter(param.data, requires_grad=False),
/// carrying over the custom sf attribute. FIXME(gpu): no CUDA storage/dtype.
pub fn reconstruct_param<T: Clone>(param: &Param<T>) -> Param<T> {
    Param {
        data: Rc::clone(&param.data),
        shape: param.shape.clone(),
        requires_grad: false,
        sf: param.sf.clone(),
    }
}

/// parse_values: parse '0..3,7,10..12' style integer sets. Returns Err with the
/// original ValueError message instead of raising. Segments must be strictly
/// increasing and lie in [min_val, max_val].
pub fn parse_values(
    s: &str,
    min_val: i64,
    max_val: i64,
    env_key: &str,
) -> Result<Vec<i64>, String> {
    let fail = |msg: String| -> String {
        format!(
            "解析环境变量 {env_key} 失败：{msg}，输入为 '{s}'，格式应为 '0..3,7,10..12'，允许范围为 [{min_val}, {max_val}]"
        )
    };

    let mut result: Vec<i64> = Vec::new();
    let mut prev_max: Option<i64> = None;
    for raw_part in s.split(',') {
        let part = raw_part.trim();
        if part.is_empty() {
            return Err(fail("空的分段，请检查是否有多余的逗号".to_string()));
        }
        let (start, end) = match part.split_once("..") {
            Some((a, b)) => {
                let start = a
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| fail(format!("无法解析分段 '{part}'")))?;
                let end = b
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| fail(format!("无法解析分段 '{part}'")))?;
                (start, end)
            }
            None => {
                let v = part
                    .parse::<i64>()
                    .map_err(|_| fail(format!("无法解析分段 '{part}'")))?;
                (v, v)
            }
        };
        if start > end {
            return Err(fail(format!(
                "范围 '{part}' 中 start({start}) > end({end})"
            )));
        }
        if let Some(prev) = prev_max {
            if start <= prev {
                return Err(fail(format!(
                    "分段 '{part}' 的起始值({start}) 不大于前一个分段的最大值({prev})"
                )));
            }
        }
        let count = (end as i128 - start as i128 + 1) as i128;
        let count_usize =
            usize::try_from(count).map_err(|_| fail(format!("范围 '{part}' 过大")))?;
        // Guard against an accidental huge allocation (Python would exhaust RAM).
        result
            .try_reserve(count_usize)
            .map_err(|_| fail(format!("范围 '{part}' 过大")))?;
        result.extend(start..=end);
        prev_max = Some(end);
    }
    let lo = *result.iter().min().expect("at least one segment parsed");
    let hi = *result.iter().max().expect("at least one segment parsed");
    if lo < min_val {
        return Err(fail(format!("最小值 {lo} 小于允许的下限 {min_val}")));
    }
    if hi > max_val {
        return Err(fail(format!("最大值 {hi} 大于允许的上限 {max_val}")));
    }
    Ok(result)
}

/// Move-only wrapper simulating C++ std::move semantics. Calling r#move()/take()
/// twice returns an Err (Python raises RuntimeError).
#[derive(Clone, Debug)]
pub struct Movable<T>(Option<T>);

impl<T> Movable<T> {
    pub fn new(value: T) -> Self {
        Self(Some(value))
    }

    /// Python move(). The Rust keyword is avoided with a raw identifier.
    pub fn r#move(&mut self) -> Result<T, String> {
        self.take()
    }

    pub fn take(&mut self) -> Result<T, String> {
        self.0
            .take()
            .ok_or_else(|| "Attempt to take from an already moved Movable instance".to_string())
    }

    pub fn is_moved(&self) -> bool {
        self.0.is_none()
    }

    pub fn as_ref(&self) -> Option<&T> {
        self.0.as_ref()
    }

    /// Python __bool__: true until moved.
    pub fn is_valid(&self) -> bool {
        self.0.is_some()
    }
}

impl<T> From<T> for Movable<T> {
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: fmt::Debug> fmt::Display for Movable<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(v) => write!(f, "Movable({v:?})"),
            None => write!(f, "Movable(moved)"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_rng_is_deterministic() {
        set_random_seed(42);
        let mut a = CpuRng::seeded();
        let v1: Vec<u64> = (0..4).map(|_| a.next_u64()).collect();
        set_random_seed(9);
        let mut b = CpuRng::seeded();
        let v_other: Vec<u64> = (0..4).map(|_| b.next_u64()).collect();
        set_random_seed(42);
        let mut c = CpuRng::seeded();
        let v2: Vec<u64> = (0..4).map(|_| c.next_u64()).collect();
        assert_eq!(v1, v2);
        assert_ne!(v1, v_other);
        assert_eq!(current_seed(), 42);
        let mut r = CpuRng::new(0);
        for _ in 0..100 {
            let x = r.next_f64();
            assert!((0.0..1.0).contains(&x));
        }
    }

    #[test]
    fn reconstruct_param_shares_data_and_copies_sf() {
        let p: Param<f32> = Param::new(vec![1.0, 2.0], vec![2]).with_sf(vec![7, 8]);
        let q = reconstruct_param(&p);
        assert_eq!(p.storage_id(), q.storage_id());
        assert_eq!(q.shape, vec![2]);
        assert_eq!(q.sf, Some(vec![7, 8]));
        assert!(p.requires_grad);
        assert!(!q.requires_grad);
        p.write(&[3.0, 4.0]);
        assert_eq!(q.read(), vec![3.0, 4.0]);
    }

    #[test]
    fn parse_values_ranges_and_singletons() {
        assert_eq!(
            parse_values("0..3,7,10..12", 0, 20, "K").unwrap(),
            vec![0, 1, 2, 3, 7, 10, 11, 12]
        );
        assert_eq!(parse_values(" 5 , 8 ", 0, 10, "K").unwrap(), vec![5, 8]);
        assert_eq!(parse_values("-2..-1", -5, 0, "K").unwrap(), vec![-2, -1]);
        assert_eq!(parse_values("4", 4, 4, "K").unwrap(), vec![4]);
    }

    #[test]
    fn parse_values_rejects_bad_segments_with_original_message() {
        let cases = [
            ("", "空的分段"),
            ("1,,2", "空的分段"),
            ("x", "无法解析分段"),
            ("3..x", "无法解析分段"),
            ("3..1", "start(3) > end(1)"),
            ("0..3,3..5", "起始值(3) 不大于前一个分段的最大值(3)"),
            ("0..3,2", "起始值(2) 不大于前一个分段的最大值(3)"),
            ("-1", "最小值 -1 小于允许的下限 0"),
            ("11", "最大值 11 大于允许的上限 10"),
        ];
        for (input, expected) in cases {
            let err = parse_values(input, 0, 10, "DRAGHAENGINE_TEST").unwrap_err();
            assert!(err.contains(expected), "{input}: {err}");
            assert!(
                err.starts_with("解析环境变量 DRAGHAENGINE_TEST 失败："),
                "{err}"
            );
            assert!(err.ends_with("允许范围为 [0, 10]"), "{err}");
        }
    }

    #[test]
    fn movable_allows_exactly_one_take() {
        let mut m = Movable::new(vec![1, 2, 3]);
        assert!(m.is_valid());
        assert_eq!(format!("{m}"), "Movable([1, 2, 3])");
        assert_eq!(m.r#move().unwrap(), vec![1, 2, 3]);
        assert!(m.is_moved());
        assert_eq!(
            m.take().unwrap_err(),
            "Attempt to take from an already moved Movable instance"
        );
        assert_eq!(format!("{m}"), "Movable(moved)");
    }
}
