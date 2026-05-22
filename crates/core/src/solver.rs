use crate::image::{div_x, div_y, grad_x, grad_y};

/// Apply A = DᵀWD + lambda_data * I to vector `x` (strictly positive definite when lambda_data > 0).
/// lambda_data is the data fidelity weight from the ||T - I||² term.
fn apply_a(
    x: &[f32],
    weights: &[f32],
    width: usize,
    height: usize,
    lambda_data: f32,
) -> Vec<f32> {
    let gx = grad_x(x, width, height);
    let gy = grad_y(x, width, height);
    let wgx: Vec<f32> = gx.iter().zip(weights.iter()).map(|(g, w)| g * w).collect();
    let wgy: Vec<f32> = gy.iter().zip(weights.iter()).map(|(g, w)| g * w).collect();
    let dx = div_x(&wgx, width, height);
    let dy = div_y(&wgy, width, height);
    dx.iter()
        .zip(dy.iter())
        .zip(x.iter())
        .map(|((a, b), xi)| a + b + lambda_data * xi)
        .collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (*x as f64) * (*y as f64)).sum()
}

/// Conjugate gradient solver for Ax = b where A = DᵀWD + lambda_data * I (positive definite).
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

    let ax = apply_a(&x, weights, width, height, lambda_data);
    let mut r: Vec<f32> = rhs.iter().zip(ax.iter()).map(|(b, a)| b - a).collect();
    let mut p = r.clone();
    let mut r_dot = dot(&r, &r);

    let b_norm_sq = dot(rhs, rhs);
    if b_norm_sq < 1e-30 || r_dot.sqrt() < 1e-10 {
        return x;
    }

    // Stop when residual drops to 1e-3 of its initial value.
    // Using initial r_dot (not ||b||²) prevents early exit when the warm-start
    // happens to be close to b/||b|| (which inflates ||b|| while the actual
    // correction is small).
    let tol_sq = 1e-6 * r_dot;

    for _ in 0..max_iters {
        let ap = apply_a(&p, weights, width, height, lambda_data);
        let p_dot_ap = dot(&p, &ap);

        if p_dot_ap.abs() < 1e-30 {
            break;
        }

        let alpha = (r_dot / p_dot_ap) as f32;

        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }

        let r_dot_new = dot(&r, &r);

        if r_dot_new < tol_sq {
            break;
        }

        let beta = (r_dot_new / r_dot) as f32;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }

        r_dot = r_dot_new;
    }

    x
}

/// Compute b = DᵀWR D i + lambda_data * i (right-hand side of normal equations for T).
pub fn compute_rhs(
    image_ch: &[f32],
    wr: &[f32],
    width: usize,
    height: usize,
    lambda_data: f32,
) -> Vec<f32> {
    let gx = grad_x(image_ch, width, height);
    let gy = grad_y(image_ch, width, height);
    let wgx: Vec<f32> = gx.iter().zip(wr.iter()).map(|(g, w)| g * w).collect();
    let wgy: Vec<f32> = gy.iter().zip(wr.iter()).map(|(g, w)| g * w).collect();
    let dx = div_x(&wgx, width, height);
    let dy = div_y(&wgy, width, height);
    dx.iter()
        .zip(dy.iter())
        .zip(image_ch.iter())
        .map(|((a, b), ii)| a + b + lambda_data * ii)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cg_recovers_known_solution() {
        // With lambda_data > 0 the system is strictly PD: straightforward convergence test.
        let width = 6;
        let height = 5;
        let n = width * height;
        let weights = vec![1.0f32; n];
        let lambda_data = 0.5f32;

        let x_true: Vec<f32> = (0..n).map(|i| (i as f32 * 0.4).sin()).collect();
        let b = apply_a(&x_true, &weights, width, height, lambda_data);
        let b_norm: f32 = b.iter().map(|v| v * v).sum::<f32>().sqrt();

        let init = vec![0.0f32; n];
        let x = cg_solve(&b, &weights, width, height, &init, 500, lambda_data);

        let ax = apply_a(&x, &weights, width, height, lambda_data);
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
