use dragha_engine::perf::fastmm::scheme::{scheme, verify_all_scheme_tensor_identities, SchemeId};

fn main() {
    verify_all_scheme_tensor_identities().expect("bundled scheme tensor");
    let l = &scheme(SchemeId::Sw).l;
    let r = &scheme(SchemeId::Sw).r;
    let p = &scheme(SchemeId::Sw).p;
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [5.0f32, 6.0, 7.0, 8.0];
    let mut left = vec![0.0f32; 7];
    let mut right = vec![0.0f32; 7];
    l.evaluate(&a, &mut left).unwrap();
    r.evaluate(&b, &mut right).unwrap();
    let products = left
        .iter()
        .zip(&right)
        .map(|(a, b)| a * b)
        .collect::<Vec<_>>();
    let mut out = vec![0.0f32; 4];
    p.evaluate(&products, &mut out).unwrap();
    println!("out={out:?}; expected=[[19.0,22.0],[43.0,50.0]]");
    println!("left={left:?}; right={right:?}");
    let mut seed = 0x51a7_c31bu64;
    for hostile in [false, true] {
        let count = 6 * 6;
        let a: Vec<f32> = (0..count)
            .map(|i| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let center = ((seed >> 32) as i32 % 201 - 100) as f32 / 100.0;
                if hostile && i % 37 == 0 {
                    center * 2.0f32.powi(((seed >> 24) & 15) as i32 - 8)
                } else {
                    center
                }
            })
            .collect();
        let b: Vec<f32> = (0..count)
            .map(|i| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let center = ((seed >> 32) as i32 % 201 - 100) as f32 / 100.0;
                if hostile && i % 37 == 0 {
                    center * 2.0f32.powi(((seed >> 24) & 15) as i32 - 8)
                } else {
                    center
                }
            })
            .collect();
        let (g1, g2, g3) = (2, 2, 2);
        let (m, k, n) = (6, 6, 6);
        let (mb, kb, nb) = (3, 3, 3);
        let factor = |program: &dragha_engine::perf::fastmm::slp::StraightLineProgram, left: bool| {
            let coeff =
                dragha_engine::perf::fastmm::scheme::dense_transform_coefficients(program).unwrap();
            let (outer, inner) = if left { (mb, kb) } else { (kb, nb) };
            let mut result = vec![0.0; 7 * outer * inner];
            for i in 0..outer {
                for j in 0..inner {
                    for r in 0..7 {
                        let mut sum = 0.0f32;
                        for bi in 0..if left { g1 } else { g2 } {
                            for bj in 0..if left { g2 } else { g3 } {
                                let input = if left {
                                    a[(i + bi * mb) * k + j + bj * kb]
                                } else {
                                    b[(j + bj * nb) * k + i + bi * kb]
                                };
                                let stride = coeff.len() / 7;
                                sum += coeff[r * stride + bi * (if left { g2 } else { g3 }) + bj]
                                    * input;
                            }
                        }
                        result[r * outer * inner + i * inner + j] = sum;
                    }
                }
            }
            result
        };
        let left = factor(l, true);
        let right = factor(r, false);
        let mut products = vec![0.0; 7 * mb * nb];
        for rank in 0..7 {
            for i in 0..mb {
                for j in 0..nb {
                    products[rank * mb * nb + i * nb + j] = (0..kb)
                        .map(|p| {
                            left[rank * mb * kb + i * kb + p] * right[rank * kb * nb + p * nb + j]
                        })
                        .sum::<f32>();
                }
            }
        }
        let pc = dragha_engine::perf::fastmm::scheme::dense_transform_coefficients(p).unwrap();
        let mut result = vec![0.0; m * n];
        for i in 0..mb {
            for j in 0..nb {
                for bi in 0..g1 {
                    for bj in 0..g3 {
                        result[(i + bi * mb) * n + j + bj * nb] = (0..7)
                            .map(|rank| {
                                pc[(bi * g3 + bj) * 7 + rank]
                                    * products[rank * mb * nb + i * nb + j]
                            })
                            .sum();
                    }
                }
            }
        }
        let mut leaf = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                leaf[i * n + j] = (0..k).map(|p| a[i * k + p] * b[j * k + p]).sum::<f32>();
            }
        }
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&x, &y) in result.iter().zip(&leaf) {
            num += (f64::from(x) - f64::from(y)).powi(2);
            den += f64::from(y).powi(2);
        }
        println!("hostile={hostile} relative L2={}", (num / den).sqrt());
        if hostile {
            for i in 0..6 {
                if (result[i] - leaf[i]).abs() > 1e-6 {
                    println!(
                        "first product: idx={i}, fast={} leaf={}, a={} b={}",
                        result[i], leaf[i], a[i], b[i]
                    );
                    break;
                }
            }
        }
    }
}
