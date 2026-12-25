//! Three-pass recursive execution over a caller-supplied vendor GEMM.
//!
//! The production CUDA backend supplies a device-native `execute_device`
//! implementation. Host-backed vendors can execute a validated leaf plan; a
//! recursive host executor is deliberately absent rather than masquerading as
//! a device implementation. The input/output representation is row-major NT
//! (`A[m,k]`, `B[n,k]`).

use super::plan::{FastmmPlan, LeafPlan};
use super::scheme::SchemeId;

/// Caller-provided vendor GEMM leaf. A distinct stream id lets the backend run
/// independent products concurrently on independent CUDA streams.
pub trait VendorGemm {
    fn gemm_nt(
        &self,
        a: &[f32],
        b_nt: &[f32],
        d: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        stream: usize,
    ) -> Result<(), String>;

    /// Optional fully device-native execution for backends that cannot expose
    /// device temporaries through host slices. `false` selects the generic path.
    fn execute_device(
        &self,
        _plan: &FastmmPlan,
        _a: &[f32],
        _b_nt: &[f32],
        _d: &mut [f32],
        _m: usize,
        _k: usize,
        _n: usize,
    ) -> Result<bool, String> {
        Ok(false)
    }
}

/// Fused FastMM epilogue for the assembled output blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FastmmEpilogue {
    /// Scale applied to the matrix product.
    pub alpha: f32,
    /// Optional residual scale (residual data is supplied in `c`).
    pub beta: f32,
}

impl FastmmEpilogue {
    /// Identity epilogue used by the current FastMM planner.
    pub fn identity() -> Self {
        Self {
            alpha: 1.0,
            beta: 0.0,
        }
    }
}

/// Run a plan into `d` using the supplied vendor leaf.
///
/// The function expects input sizes `m*k`, `n*k`, `m*n`; the dimensions must be
/// divisible by every selected scheme level. Plan execution is deliberately
/// explicit and is not wired to production dispatch until the CUDA validation
/// gate is satisfied.
pub fn execute<V: VendorGemm>(
    plan: &FastmmPlan,
    a: &[f32],
    b_nt: &[f32],
    d: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    backend: &V,
) -> Result<(), String> {
    validate_shapes(a, b_nt, d, m, k, n)?;
    if plan.shape != (m, k, n) {
        return Err(format!(
            "FastMM plan shape {:?} does not match requested ({m},{k},{n})",
            plan.shape
        ));
    }
    if plan.padded_shape.is_some() {
        return Err("FastMM dispatch does not pad silently; replan the true shape".into());
    }
    if plan.levels.len() > 3 {
        return Err("FastMM recursion depth exceeds three".into());
    }
    let (mut leaf_m, mut leaf_k, mut leaf_n) = (m, k, n);
    for level in &plan.levels {
        let descriptor = super::scheme::try_scheme(level.scheme)
            .ok_or_else(|| format!("FastMM {:?} has no verified artifact", level.scheme))?;
        if leaf_m % descriptor.grid.0 != 0
            || leaf_k % descriptor.grid.1 != 0
            || leaf_n % descriptor.grid.2 != 0
        {
            return Err(format!(
                "FastMM {:?} does not divide the shape",
                level.scheme
            ));
        }
        leaf_m /= descriptor.grid.0;
        leaf_k /= descriptor.grid.1;
        leaf_n /= descriptor.grid.2;
    }
    if backend.execute_device(plan, a, b_nt, d, m, k, n)? {
        return Ok(());
    }
    if plan.levels.is_empty() {
        let streams = match plan.leaf.unwrap_or(LeafPlan::Vendor { streams: 1 }) {
            LeafPlan::Vendor { streams } => streams.max(1) as usize,
        };
        return backend.gemm_nt(a, b_nt, d, m, k, n, streams);
    }
    Err("FastMM recursive execution requires a device-native backend".into())
}

fn validate_shapes(
    a: &[f32],
    b: &[f32],
    d: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), String> {
    let mk = m.checked_mul(k).ok_or("FastMM m*k overflow")?;
    let nk = n.checked_mul(k).ok_or("FastMM n*k overflow")?;
    let mn = m.checked_mul(n).ok_or("FastMM m*n overflow")?;
    if a.len() != mk || b.len() != nk || d.len() != mn {
        return Err(format!("FastMM shape mismatch for ({m},{k},{n})"));
    }
    Ok(())
}

/// Active scheme ids in a plan, top-to-bottom.
pub fn scheme_ids(plan: &FastmmPlan) -> Vec<SchemeId> {
    plan.levels.iter().map(|l| l.scheme).collect()
}
