use rayon::prelude::*;

/// Write A·x into `out`, where A = DᵀWD + lambda_data * I and D is the forward-difference
/// gradient (zero at the last column/row). Strictly positive definite when lambda_data > 0.
/// Fused 5-point stencil, rows in parallel: no temporaries per call.
pub(crate) fn apply_a(
    x: &[f32],
    weights: &[f32],
    width: usize,
    height: usize,
    lambda_data: f32,
    out: &mut [f32],
) {
    out.par_chunks_mut(width).enumerate().for_each(|(row, out_row)| {
        for (col, o) in out_row.iter_mut().enumerate() {
            let i = row * width + col;
            let f = x[i];
            let mut v = lambda_data * f;
            // (Dᵀ w Dx)[i] = w[i-1](f[i]-f[i-1]) - w[i](f[i+1]-f[i]), terms dropped at borders
            if col > 0 {
                v += weights[i - 1] * (f - x[i - 1]);
            }
            if col + 1 < width {
                v -= weights[i] * (x[i + 1] - f);
            }
            if row > 0 {
                v += weights[i - width] * (f - x[i - width]);
            }
            if row + 1 < height {
                v -= weights[i] * (x[i + width] - f);
            }
            *o = v;
        }
    });
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.par_iter().zip(b.par_iter()).map(|(x, y)| (*x as f64) * (*y as f64)).sum()
}

/// Diagonal of A = DᵀWD + lambda_data * I: each pixel's incident edge weights plus lambda_data.
fn diagonal(weights: &[f32], width: usize, height: usize, lambda_data: f32) -> Vec<f32> {
    (0..weights.len())
        .into_par_iter()
        .map(|i| {
            let (row, col) = (i / width, i % width);
            let mut d = lambda_data;
            if col > 0 {
                d += weights[i - 1];
            }
            if col + 1 < width {
                d += weights[i];
            }
            if row > 0 {
                d += weights[i - width];
            }
            if row + 1 < height {
                d += weights[i];
            }
            d
        })
        .collect()
}

/// Jacobi-preconditioned conjugate gradient for Ax = b, A = DᵀWD + lambda_data * I
/// (positive definite). Preconditioning matters because weights span orders of
/// magnitude (IRLS weights and edge labels), which plain f32 CG cannot handle.
pub fn cg_solve(
    rhs: &[f32],
    weights: &[f32],
    width: usize,
    height: usize,
    init: &[f32],
    max_iters: usize,
    lambda_data: f32,
) -> Vec<f32> {
    let n = rhs.len();
    let mut x = init.to_vec();
    let inv_diag: Vec<f32> = diagonal(weights, width, height, lambda_data)
        .into_iter()
        .map(|d| 1.0 / d)
        .collect();
    let precondition = |r: &[f32], z: &mut [f32]| {
        z.par_iter_mut()
            .zip(r.par_iter().zip(inv_diag.par_iter()))
            .for_each(|(zi, (ri, di))| *zi = ri * di);
    };

    let mut ap = vec![0.0f32; n];
    apply_a(&x, weights, width, height, lambda_data, &mut ap);
    let mut r: Vec<f32> = rhs.iter().zip(ap.iter()).map(|(b, a)| b - a).collect();
    let mut z = vec![0.0f32; n];
    precondition(&r, &mut z);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);

    let b_norm_sq = dot(rhs, rhs);
    if b_norm_sq < 1e-30 || dot(&r, &r).sqrt() < 1e-10 {
        return x;
    }

    // Stop when the preconditioned residual norm drops to 1e-3 of its initial value.
    // Relative to the warm start (not ||b||), so a good warm start does not end early.
    let tol = 1e-6 * rz;

    for _ in 0..max_iters {
        apply_a(&p, weights, width, height, lambda_data, &mut ap);
        let p_dot_ap = dot(&p, &ap);

        if p_dot_ap.abs() < 1e-30 {
            break;
        }

        let alpha = (rz / p_dot_ap) as f32;

        x.par_iter_mut()
            .zip(r.par_iter_mut())
            .zip(p.par_iter().zip(ap.par_iter()))
            .for_each(|((xi, ri), (pi, api))| {
                *xi += alpha * pi;
                *ri -= alpha * api;
            });

        precondition(&r, &mut z);
        let rz_new = dot(&r, &z);

        if rz_new < tol {
            break;
        }

        let beta = (rz_new / rz) as f32;
        p.par_iter_mut()
            .zip(z.par_iter())
            .for_each(|(pi, zi)| *pi = zi + beta * *pi);

        rz = rz_new;
    }

    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{grad_x, grad_y};

    fn a(x: &[f32], w: &[f32], width: usize, height: usize, lambda: f32) -> Vec<f32> {
        let mut out = vec![0.0; x.len()];
        apply_a(x, w, width, height, lambda, &mut out);
        out
    }

    fn dot32(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn apply_a_is_symmetric_dtwd() {
        // A symmetric operator is fixed by its quadratic form, so symmetry plus
        // xᵀAx == Σ w(gx² + gy²) + λ|x|² pins A to exactly DᵀWD + λI in both axes.
        let (width, height, lambda) = (5, 4, 0.3);
        let n = width * height;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let y: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11 + 1.0).cos()).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + (i % 3) as f32).collect();

        let lhs = dot32(&a(&x, &w, width, height, lambda), &y);
        let rhs = dot32(&x, &a(&y, &w, width, height, lambda));
        assert!((lhs - rhs).abs() < 1e-4, "not symmetric: {lhs} vs {rhs}");

        let (gx, gy) = (grad_x(&x, width, height), grad_y(&x, width, height));
        let energy: f32 = (0..n).map(|i| w[i] * (gx[i] * gx[i] + gy[i] * gy[i])).sum::<f32>()
            + lambda * dot32(&x, &x);
        let quad = dot32(&a(&x, &w, width, height, lambda), &x);
        assert!((quad - energy).abs() < 1e-4, "quadratic form {quad} vs energy {energy}");
    }

    #[test]
    fn cg_recovers_known_solution() {
        // With lambda_data > 0 the system is strictly PD: straightforward convergence test.
        let width = 6;
        let height = 5;
        let n = width * height;
        let weights = vec![1.0f32; n];
        let lambda_data = 0.5f32;

        let x_true: Vec<f32> = (0..n).map(|i| (i as f32 * 0.4).sin()).collect();
        let b = a(&x_true, &weights, width, height, lambda_data);
        let b_norm: f32 = b.iter().map(|v| v * v).sum::<f32>().sqrt();

        let init = vec![0.0f32; n];
        let x = cg_solve(&b, &weights, width, height, &init, 500, lambda_data);

        let ax = a(&x, &weights, width, height, lambda_data);
        let residual: f32 = ax
            .iter()
            .zip(b.iter())
            .map(|(a, bi)| (a - bi).powi(2))
            .sum::<f32>()
            .sqrt();

        let rel = residual / (b_norm + 1e-12);
        assert!(rel < 0.01, "relative residual {rel:.4} (residual={residual:.4}, ||b||={b_norm:.4})");
    }
}
