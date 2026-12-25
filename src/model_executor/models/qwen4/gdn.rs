//! Gated DeltaNet single-step reference (plan §2.2 item 4).
//!
//! Per-token FP32 recurrence on `S: [V, Kd, Vd]`:
//! `S *= decay (=exp(g_t))`; `kv_mem = sum_k(S * k)`; `delta = (v - kv_mem) *
//! beta`; `S += outer(k, delta)`; `o = sum_k(S * q)`.
//! `q/k` are L2-normalized in FP32, then `q /= sqrt(128)`.

/// Recurrent state: `s` is `[V, Kd, Vd]` row-major
/// (`((h * Kd) + k) * Vd + j`); `conv` is depthwise-conv carry.
#[derive(Clone, Debug)]
pub struct GdnState {
    pub s: Vec<f32>,
    pub conv: Vec<f32>,
}

impl GdnState {
    /// Zero-initialised state for `v_heads × kd × vd` plus conv carry.
    pub fn new(v_heads: usize, kd: usize, vd: usize, conv_len: usize) -> Self {
        Self {
            s: vec![0.0; v_heads * kd * vd],
            conv: vec![0.0; conv_len],
        }
    }
}

/// Logistic sigmoid (local copy so `gdn` stays dependency-free).
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Softplus: `ln(1 + exp(x))`, stable for large `x`.
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// L2-normalize: `x * rsqrt(sum(x^2) + 1e-6)`.
pub fn gdn_l2norm(x: &[f32]) -> Vec<f32> {
    assert!(!x.is_empty());
    let mut sum = 0.0f32;
    for v in x {
        sum += *v * *v;
    }
    let rsqrt = 1.0 / (sum + 1e-6).sqrt();
    x.iter().map(|v| v * rsqrt).collect()
}

/// L2-normalize per-`key_dim` head (`eps = 1e-6`) + `q /= sqrt(key_dim)` (applied to `q` only).
pub fn gdn_l2norm_scale(q: &[f32], key_dim: usize) -> Vec<f32> {
    assert!(key_dim > 0, "key_dim must be positive");
    assert_eq!(q.len() % key_dim, 0);
    let scale = 1.0 / (key_dim as f32).sqrt();
    let mut out = Vec::with_capacity(q.len());
    for head in q.chunks_exact(key_dim) {
        out.extend(gdn_l2norm(head).into_iter().map(|v| v * scale));
    }
    out
}

/// Single recurrent step over all `v_heads`.
///
/// `q/k: [V * Kd]`, `v: [V * Vd]`, `beta = sigmoid(b)`, `decay = exp(g_t)`.
/// Returns `o: [V * Vd]`. Arithmetic is `f32` per the plan.
pub fn gdn_recurrent_step(
    state: &mut GdnState,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: f32,
    decay: f32,
    v_heads: usize,
    kd: usize,
    vd: usize,
) -> Vec<f32> {
    assert_eq!(q.len(), v_heads * kd);
    assert_eq!(k.len(), v_heads * kd);
    assert_eq!(v.len(), v_heads * vd);
    assert_eq!(state.s.len(), v_heads * kd * vd);
    let mut o = vec![0.0f32; v_heads * vd];
    for h in 0..v_heads {
        let qh = &q[h * kd..(h + 1) * kd];
        let kh = &k[h * kd..(h + 1) * kd];
        let vh = &v[h * vd..(h + 1) * vd];
        let base = h * kd * vd;
        for val in &mut state.s[base..base + kd * vd] {
            *val *= decay;
        }
        let mut kv = vec![0.0f32; vd];
        for kk in 0..kd {
            for j in 0..vd {
                kv[j] += state.s[base + kk * vd + j] * kh[kk];
            }
        }
        let mut delta = vec![0.0f32; vd];
        for j in 0..vd {
            delta[j] = (vh[j] - kv[j]) * beta;
        }
        for kk in 0..kd {
            for j in 0..vd {
                state.s[base + kk * vd + j] += kh[kk] * delta[j];
            }
        }
        for j in 0..vd {
            let mut acc = 0.0f32;
            for kk in 0..kd {
                acc += state.s[base + kk * vd + j] * qh[kk];
            }
            o[h * vd + j] = acc;
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decay_one_beta_one_copies_v_when_q_equals_k() {
        // 1 head, 2x2, S=0, decay=1, beta=1, k=q=[1,0], v=[3,4]:
        // kv=0, delta=v, S=outer(k,v)=[[3,4],[0,0]], o=[3,4].
        let mut st = GdnState::new(1, 2, 2, 0);
        let o = gdn_recurrent_step(&mut st, &[1.0, 0.0], &[1.0, 0.0], &[3.0, 4.0], 1.0, 1.0, 1, 2, 2);
        assert!((o[0] - 3.0).abs() < 1e-5);
        assert!((o[1] - 4.0).abs() < 1e-5);
        assert_eq!(st.s, vec![3.0, 4.0, 0.0, 0.0]);
    }

    #[test]
    fn state_update_matches_manual_outer_product() {
        // Second step from S=[[3,4],[0,0]], decay=0.5 → [[1.5,2],[0,0]].
        // k=[0,1], v=[1,1], beta=1: kv=row1=[0,0], delta=[1,1],
        // S += outer([0,1],[1,1]) → [[1.5,2],[1,1]].
        let mut st = GdnState {
            s: vec![3.0, 4.0, 0.0, 0.0],
            conv: vec![],
        };
        let o = gdn_recurrent_step(&mut st, &[0.0, 1.0], &[0.0, 1.0], &[1.0, 1.0], 1.0, 0.5, 1, 2, 2);
        assert_eq!(st.s, vec![1.5, 2.0, 1.0, 1.0]);
        // o = S^T q with q=[0,1] → second row = [1,1].
        assert!((o[0] - 1.0).abs() < 1e-5);
        assert!((o[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn l2norm_scale_divides_by_sqrt_128() {
        let q = vec![3.0f32, 4.0];
        let n = gdn_l2norm(&q);
        assert!((n[0] - 0.6).abs() < 1e-4);
        let s = gdn_l2norm_scale(&q, q.len());
        let expected = 0.6 / (q.len() as f32).sqrt();
        assert!((s[0] - expected).abs() < 1e-6);

        // Multi-head key_dim=128: each head is L2-normalized independently and scaled by 1/sqrt(128).
        let mut two_heads = vec![0.0f32; 256];
        two_heads[0] = 3.0;
        two_heads[1] = 4.0;
        two_heads[128] = 6.0;
        two_heads[129] = 8.0;
        let scaled = gdn_l2norm_scale(&two_heads, 128);
        let expected_128 = 0.6 / 128.0f32.sqrt();
        assert!((scaled[0] - expected_128).abs() < 1e-6);
        assert!((scaled[128] - expected_128).abs() < 1e-6);
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!((softplus(0.0) - 0.6931472).abs() < 1e-5);
    }
}
