/// IRLS weights: w[i] = lambda / (sqrt(mag_sq[i]) + epsilon).
/// `mag_sq` is the squared gradient magnitude per pixel.
pub fn irls_weights(mag_sq: &[f32], lambda: f32, epsilon: f32) -> Vec<f32> {
    mag_sq.iter().map(|&m| lambda / (m.sqrt() + epsilon)).collect()
}

/// Exclusion cross-inhibition in place.
/// wt[i] *= 1 + lambda_excl * |∇R|[i]
/// wr[i] *= 1 + lambda_excl * |∇T|[i]
/// Raising a layer's weight where the other layer has an edge makes that edge
/// costlier to share, so each edge settles in one layer. Linear (not exp) growth
/// keeps the CG system well-conditioned.
pub fn apply_exclusion(
    wt: &mut [f32],
    wr: &mut [f32],
    mag_sq_t: &[f32],
    mag_sq_r: &[f32],
    lambda_excl: f32,
) {
    for i in 0..wt.len() {
        wt[i] *= 1.0 + lambda_excl * mag_sq_r[i].sqrt();
        wr[i] *= 1.0 + lambda_excl * mag_sq_t[i].sqrt();
    }
}

/// Smoothness prior for R: inflate wr where R has strong gradients, pushing
/// those gradients toward zero unless strongly supported by I.
/// wr[i] *= 1 + lambda_smooth * sqrt(mag_sq_r[i])
pub fn apply_smoothness(wr: &mut [f32], mag_sq_r: &[f32], lambda_smooth: f32) {
    for i in 0..wr.len() {
        wr[i] *= 1.0 + lambda_smooth * mag_sq_r[i].sqrt();
    }
}
