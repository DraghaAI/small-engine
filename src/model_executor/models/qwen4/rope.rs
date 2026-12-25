//! Leading partial MRoPE (plan §2.2 item 5).
//!
//! `rotary_dim = 64`, `rope_theta = 1e7`. NeoX `rotate_half` applies to dims
//! `0..64` only; dims `64..head_dim (=256)` are untouched. For text-only
//! tokens MRoPE reduces to standard NeoX RoPE on the leading dims.
//!
//! `inv_freq[i] = theta^(-2i / dim_rot)` computed in `f64`.

/// `(cos, sin)` tables of length `dim_rot / 2` for position `pos`.
pub fn mrope_leading_cos_sin(pos: i64, dim_rot: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    assert!(dim_rot >= 2 && dim_rot % 2 == 0);
    let half = dim_rot / 2;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let inv_freq = theta.powf(-((2 * i) as f64) / dim_rot as f64);
        let angle = pos as f64 * inv_freq;
        cos.push(angle.cos() as f32);
        sin.push(angle.sin() as f32);
    }
    (cos, sin)
}

/// NeoX `rotate_half` on dims `0..dim_rot`, identity elsewhere.
///
/// `x: [heads * dim]` row-major with `dim = 256`; `cos/sin: [dim_rot/2]`.
pub fn apply_leading_rope(
    x: &mut [f32],
    heads: usize,
    dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    assert!(dim >= 2);
    let dim_rot = cos.len() * 2;
    assert!(dim_rot <= dim && dim_rot % 2 == 0);
    assert_eq!(sin.len(), cos.len());
    assert_eq!(x.len(), heads * dim);
    let half = dim_rot / 2;
    for h in 0..heads {
        let base = h * dim;
        for i in 0..half {
            let a = x[base + i];
            let b = x[base + half + i];
            x[base + i] = a * cos[i] - b * sin[i];
            x[base + half + i] = a * sin[i] + b * cos[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pos_zero_is_identity() {
        let mut x = vec![0.0f32; 256];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i as f32 + 1.0) * 0.01;
        }
        let before = x.clone();
        let (cos, sin) = mrope_leading_cos_sin(0, 64, 1e7);
        apply_leading_rope(&mut x, 1, 256, &cos, &sin);
        for (a, b) in x.iter().zip(before.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn tail_dims_untouched_and_norm_preserved() {
        let mut x = vec![0.0f32; 2 * 256];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 7 + 3) % 97) as f32 * 0.013 - 0.5;
        }
        let before = x.clone();
        let norm_before: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let (cos, sin) = mrope_leading_cos_sin(5, 64, 1e7);
        apply_leading_rope(&mut x, 2, 256, &cos, &sin);
        let norm_after: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_before - norm_after).abs() / norm_before < 1e-5);
        for h in 0..2 {
            for d in 64..256 {
                assert_eq!(x[h * 256 + d], before[h * 256 + d]);
            }
        }
    }

    #[test]
    fn ninety_degree_rotation_swaps_halves() {
        // Hand-built (cos, sin) = (0, 1): x[0] = -x[1], x[1] = x[0].
        let mut x = vec![0.0f32; 256];
        x[0] = 1.0;
        x[1] = 2.0;
        apply_leading_rope(&mut x, 1, 256, &[0.0], &[1.0]);
        assert!((x[0] + 2.0).abs() < 1e-6, "{}", x[0]);
        assert!((x[1] - 1.0).abs() < 1e-6, "{}", x[1]);
        assert_eq!(x[64], 0.0);
    }
}
