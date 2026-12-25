//! Error model for mixed Strassen-like plans (arXiv:2611.38484, Eq. 5).

use super::scheme::{scheme, try_scheme, SchemeId};
use serde::{Deserialize, Serialize};

/// Fitted coefficients of the plan error model. Values are in units of the
/// unit roundoff of the selected precision.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ErrorModel {
    /// Leaf vendor-GEMM coefficient.
    pub c: f64,
    /// Product-averaging tail coefficient.
    pub beta: f64,
    /// Level-local rounding coefficients indexed by [`SchemeId`].
    pub pi: [f64; 5],
}

impl Default for ErrorModel {
    fn default() -> Self {
        Self {
            c: 0.0,
            beta: 0.0,
            pi: [0.0; 5],
        }
    }
}

impl ErrorModel {
    /// Predicted error norm in units of machine epsilon (paper Eq. 5).
    pub fn predicted_error_units(&self, levels: &[SchemeId], k: usize) -> f64 {
        if levels.is_empty() {
            return self.c * (k as f64).sqrt();
        }
        let mut amplification = 1.0f64;
        let mut participation = 1.0f64;
        let mut level_error = 0.0f64;
        let mut inner_split = 1.0f64;
        for &id in levels {
            let s = scheme(id);
            let idx = id.index();
            level_error += (self.pi[idx] * amplification).powi(2);
            amplification *= s.amp;
            participation *= s.participation;
            inner_split *= s.grid.1 as f64;
        }
        let leaf_k = k as f64 / inner_split;
        let leaf_error = self.c.powi(2)
            * (1.0 + self.beta / participation.powf(0.75))
            * leaf_k
            * amplification.powi(2);
        (leaf_error + level_error).max(0.0).sqrt()
    }

    /// Predicted error growth against a classical GEMM reference with
    /// `classical_c * sqrt(k)` error.
    pub fn predicted_growth(&self, levels: &[SchemeId], k: usize, classical_c: f64) -> f64 {
        let baseline = classical_c * (k as f64).sqrt();
        if baseline <= 0.0 || !baseline.is_finite() {
            return f64::INFINITY;
        }
        self.predicted_error_units(levels, k) / baseline
    }
}

/// One measured numerical-error observation. Its errors must be measured in
/// the same units as the artifact's classical FP32 reference.
#[derive(Clone, Debug)]
pub struct ErrorObservation {
    pub levels: Vec<SchemeId>,
    pub k: usize,
    pub classical_c: f64,
    pub measured_growth: f64,
}

/// Measured error for an exact recursive prefix at a particular root shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeasuredPrefixError {
    pub levels: Vec<SchemeId>,
    pub shape: (usize, usize, usize),
    pub growth: f64,
    pub classical_c: f64,
}
impl MeasuredPrefixError {
    pub fn budget_allowed(&self, cap: f64) -> bool {
        self.growth.is_finite() && self.growth >= 0.0 && (cap < 0.0 || self.growth <= cap)
    }
}

/// Fit the non-negative coefficients in `c²`, `c²β`, and `π²`. Schemes absent
/// from the calibration artifact get no invented coefficient.
pub fn fit_error_model(
    observations: &[ErrorObservation],
    schemes: &[SchemeId],
) -> Result<ErrorModel, String> {
    if observations.len() < 2 + schemes.len() {
        return Err("FastMM error fit needs a leaf and at least three scheme observations".into());
    }
    let columns = 2 + schemes.len();
    let mut a = vec![vec![0.0f64; columns]; observations.len()];
    let mut y = vec![0.0f64; observations.len()];
    for (row, observation) in observations.iter().enumerate() {
        let baseline = observation.classical_c * (observation.k as f64).sqrt();
        if (observation
            .levels
            .iter()
            .any(|id| try_scheme(*id).is_none())
            && !observation.levels.is_empty())
            || !baseline.is_finite()
            || baseline <= 0.0
            || !observation.measured_growth.is_finite()
            || observation.measured_growth < 0.0
        {
            return Err("invalid or unsupported FastMM error observation".into());
        }
        let mut amplification = 1.0f64;
        let mut participation = 1.0f64;
        let mut inner_split = 1.0f64;
        for &id in &observation.levels {
            let descriptor = scheme(id);
            let Some(column) = schemes.iter().position(|candidate| *candidate == id) else {
                return Err("cannot fit an unavailable FastMM scheme".into());
            };
            a[row][2 + column] += amplification.powi(2) / baseline.powi(2);
            amplification *= descriptor.amp;
            participation *= descriptor.participation;
            inner_split *= descriptor.grid.1 as f64;
        }
        let leaf = (observation.k as f64 / inner_split) * amplification.powi(2) / baseline.powi(2);
        a[row][0] = leaf;
        a[row][1] = if observation.levels.is_empty() {
            0.0
        } else {
            leaf / participation.powf(0.75)
        };
        y[row] = observation.measured_growth.powi(2);
    }
    for column in 0..columns {
        if !a.iter().any(|row| row[column].abs() > f64::EPSILON) {
            a.push(vec![0.0; columns]);
            y.push(0.0);
            a.last_mut().expect("constraint row")[column] = 1.0;
        }
    }
    let mut normal = vec![vec![0.0f64; columns + 1]; columns];
    for row in 0..a.len() {
        let weight = 1.0 / y[row].abs().max(1e-20);
        for i in 0..columns {
            for j in 0..=columns {
                let rhs = if j == columns { y[row] } else { a[row][j] };
                normal[i][j] += weight * a[row][i] * rhs;
            }
        }
    }
    let normal_orig = normal.clone();
    let mut solved_exact = true;
    for pivot in 0..columns {
        let largest = (pivot..columns)
            .max_by(|&left, &right| {
                normal[left][pivot]
                    .abs()
                    .total_cmp(&normal[right][pivot].abs())
            })
            .ok_or("FastMM error-fit pivot search failed")?;
        normal.swap(pivot, largest);
        if normal[pivot][pivot].abs() < 1e-30 {
            solved_exact = false;
            break;
        }
        let divisor = normal[pivot][pivot];
        for j in pivot..=columns {
            normal[pivot][j] /= divisor;
        }
        for row in 0..columns {
            if row == pivot {
                continue;
            }
            let factor = normal[row][pivot];
            for j in pivot..=columns {
                normal[row][j] -= factor * normal[pivot][j];
            }
        }
    }
    let mut solutions: Vec<f64> = if solved_exact {
        (0..columns)
            .map(|index| normal[index][columns].max(0.0))
            .collect()
    } else {
        vec![0.0; columns]
    };
    if !solved_exact || solutions.iter().any(|value| !value.is_finite()) || solutions[0] <= 0.0 {
        // Projected Gauss-Seidel NNLS fallback (x >= 0, c^2 > 0) for
        // ill-conditioned or noisy finite-precision observations.
        let mut x = vec![0.0f64; columns];
        x[0] = 1.0;
        for _ in 0..2000 {
            for i in 0..columns {
                let diag = normal_orig[i][i];
                if diag <= 1e-30 {
                    x[i] = 0.0;
                    continue;
                }
                let mut rhs = normal_orig[i][columns];
                for j in 0..columns {
                    if j != i {
                        rhs -= normal_orig[i][j] * x[j];
                    }
                }
                x[i] = (rhs / diag).max(0.0);
            }
        }
        solutions = x;
    }
    if solutions.iter().any(|value| !value.is_finite()) || solutions[0] <= 0.0 {
        return Err("FastMM error-model fit needs more diverse finite measurements".into());
    }
    let mut result = ErrorModel {
        c: solutions[0].sqrt(),
        beta: solutions[1] / solutions[0],
        pi: [0.0; 5],
    };
    for (index, &id) in schemes.iter().enumerate() {
        result.pi[id.index()] = solutions[2 + index].sqrt();
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::fastmm::scheme::all_schemes;

    #[test]
    fn fit_error_model_handles_realistic_fp32_scales() {
        let schemes = all_schemes().to_vec();
        let k = 360;
        let classical_c = 200.0;
        let observations = vec![
            ErrorObservation {
                levels: vec![],
                k,
                classical_c,
                measured_growth: 1.0,
            },
            ErrorObservation {
                levels: vec![SchemeId::Sw],
                k,
                classical_c,
                measured_growth: 1.09,
            },
            ErrorObservation {
                levels: vec![SchemeId::Sw, SchemeId::Sw],
                k,
                classical_c,
                measured_growth: 1.25,
            },
            ErrorObservation {
                levels: vec![SchemeId::R633],
                k,
                classical_c,
                measured_growth: 1.64,
            },
            ErrorObservation {
                levels: vec![SchemeId::R336],
                k,
                classical_c,
                measured_growth: 1.61,
            },
            ErrorObservation {
                levels: vec![SchemeId::R363],
                k,
                classical_c,
                measured_growth: 1.81,
            },
        ];
        let model = fit_error_model(&observations, &schemes).expect("fit_error_model succeeds");
        assert!(model.c.is_finite() && model.c > 0.0);
        assert!(model.beta.is_finite() && model.beta >= 0.0);
        assert!(model.pi.iter().all(|v| v.is_finite() && *v >= 0.0));
    }
}
