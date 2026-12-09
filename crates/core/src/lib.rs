mod image;
mod labels;
mod optimize;
mod solver;
mod weights;

pub use image::{linear_to_srgb, srgb_to_linear, ImageF32};
pub use labels::EdgeLabels;

#[derive(Clone, Debug)]
pub struct SeparationParams {
    pub lambda_t: f32,
    pub lambda_r: f32,
    pub lambda_excl: f32,
    pub lambda_smooth: f32,
    /// Data fidelity weight for ||T - I||². Must be > 0 so the system is positive definite.
    /// It charges for every pixel of R, so values above ~0.05 keep T close to I.
    pub lambda_data: f32,
    /// Box-blur radius for initializing T (T_init = blur(I), R_init = I - blur(I)).
    /// Gives R nonzero gradients from the start so IRLS weights are well-conditioned.
    pub init_blur_radius: usize,
    pub iterations: usize,
    pub inner_iters: usize,
    pub epsilon: f32,
    /// Weight of edge labels (see [`EdgeLabels`]). A label adds this much cost to the
    /// gradient of the layer the edge does *not* belong to.
    pub lambda_label: f32,
    /// Weight of ||T - T̂||² for a prior transmission T̂ (see [`Guide`]). Carries the
    /// low-frequency part, such as haze, that edge labels cannot reach.
    pub lambda_prior: f32,
    pub verbose: bool,
}

impl Default for SeparationParams {
    fn default() -> Self {
        Self {
            lambda_t: 0.5,    // T is dominant layer — cheap gradients let it hold scene content
            lambda_r: 2.0,    // R is sparse layer — expensive gradients push it toward zero
            lambda_excl: 1.0,
            lambda_smooth: 0.3,
            lambda_data: 0.01, // small: keeps A positive definite; larger values pin T to I
            init_blur_radius: 4, // T_init = blur(I,r=4); R_init = I - T_init
            iterations: 8,
            inner_iters: 200,
            epsilon: 0.05, // caps wR_max = lambda_r/epsilon = 40; keeps CG well-conditioned
            lambda_label: 1000.0, // far above the IRLS weights (<= ~50), so labels win
            lambda_prior: 2.0,
            verbose: false,
        }
    }
}

pub struct SeparationResult {
    pub transmission: ImageF32,
    pub reflection: ImageF32,
}

/// Optional outside knowledge about the separation, e.g. from a user or a neural network.
#[derive(Clone, Copy, Default)]
pub struct Guide<'a> {
    /// Which layer some edges belong to (Levin & Weiss 2007).
    pub labels: Option<&'a EdgeLabels>,
    /// A rough transmission (linear RGB, same size as the input) the result is pulled
    /// toward with weight `lambda_prior`.
    pub transmission: Option<&'a ImageF32>,
}

/// Separate `image` (linear RGB, f32) into transmission and reflection layers.
pub fn separate(image: &ImageF32, params: &SeparationParams, guide: Guide) -> SeparationResult {
    let (transmission, reflection) = optimize::separate_channels(image, params, guide);
    SeparationResult { transmission, reflection }
}
