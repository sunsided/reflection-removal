mod image;
mod optimize;
mod solver;
mod weights;

pub use image::{linear_to_srgb, srgb_to_linear, ImageF32};

#[derive(Clone, Debug)]
pub struct SeparationParams {
    pub lambda_t: f32,
    pub lambda_r: f32,
    pub lambda_excl: f32,
    pub lambda_smooth: f32,
    /// Data fidelity weight for ||T - I||². Prevents degenerate T=I fixed point.
    /// Must be > 0. Higher values keep T closer to I (less separation aggressiveness).
    pub lambda_data: f32,
    /// Box-blur radius for initializing T (T_init = blur(I), R_init = I - blur(I)).
    /// Gives R nonzero gradients from the start so IRLS weights are well-conditioned.
    pub init_blur_radius: usize,
    pub iterations: usize,
    pub inner_iters: usize,
    pub epsilon: f32,
    pub verbose: bool,
}

impl Default for SeparationParams {
    fn default() -> Self {
        Self {
            lambda_t: 0.5,    // T is dominant layer — cheap gradients let it hold scene content
            lambda_r: 2.0,    // R is sparse layer — expensive gradients push it toward zero
            lambda_excl: 1.0,
            lambda_smooth: 0.3,
            lambda_data: 0.5, // data fidelity: keeps T anchored to I
            init_blur_radius: 4, // T_init = blur(I,r=4); R_init = I - T_init
            iterations: 8,
            inner_iters: 200,
            epsilon: 0.05, // caps wR_max = lambda_r/epsilon = 40; keeps CG well-conditioned
            verbose: false,
        }
    }
}

pub struct SeparationResult {
    pub transmission: ImageF32,
    pub reflection: ImageF32,
}

/// Separate `image` (linear RGB, f32) into transmission and reflection layers.
pub fn separate(image: &ImageF32, params: &SeparationParams) -> SeparationResult {
    let (transmission, reflection) = optimize::separate_channels(image, params);
    SeparationResult { transmission, reflection }
}
