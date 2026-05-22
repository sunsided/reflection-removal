/// IRLS weights: w[i] = 1 / (sqrt(mag_sq[i]) + epsilon).
/// `mag_sq` is the squared gradient magnitude per pixel.
pub fn irls_weights(mag_sq: &[f32], epsilon: f32) -> Vec<f32> {
    mag_sq.iter().map(|&m| 1.0 / (m.sqrt() + epsilon)).collect()
}

/// Exclusion cross-inhibition in place.
/// wt[i] *= exp(-lambda_excl * |∇R|[i])
/// wr[i] *= exp(-lambda_excl * |∇T|[i])
/// Uses gradient magnitude (not squared) so lambda_excl has intuitive scale:
/// lambda_excl ≈ 2 suppresses ~50% at edges with |∇| ≈ 0.3.
pub fn apply_exclusion(
    wt: &mut [f32],
    wr: &mut [f32],
    mag_sq_t: &[f32],
    mag_sq_r: &[f32],
    lambda_excl: f32,
) {
    for i in 0..wt.len() {
        wt[i] *= (-lambda_excl * mag_sq_r[i].sqrt()).exp();
        wr[i] *= (-lambda_excl * mag_sq_t[i].sqrt()).exp();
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

/// Element-wise sum of two equal-length slices into a new Vec.
pub fn add_weights(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}
