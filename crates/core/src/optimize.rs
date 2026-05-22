use rayon::prelude::*;

use crate::image::{box_blur, grad_magnitude_sq, ImageF32};
use crate::solver::{cg_solve, compute_rhs};
use crate::weights::{add_weights, apply_exclusion, apply_smoothness, irls_weights};
use crate::SeparationParams;

pub fn separate_channels(image: &ImageF32, params: &SeparationParams) -> (ImageF32, ImageF32) {
    let w = image.width;
    let h = image.height;
    let n = w * h;

    // Process each channel independently, in parallel.
    let results: Vec<(Vec<f32>, Vec<f32>)> = (0..3usize)
        .into_par_iter()
        .map(|c| {
            let img_ch = image.channel(c);
            // Initialize T as blurred I, R as high-frequency residual.
            // This gives R nonzero gradients so IRLS weights start balanced.
            let mut t = if params.init_blur_radius > 0 {
                box_blur(&img_ch, w, h, params.init_blur_radius)
            } else {
                img_ch.clone()
            };
            let mut r: Vec<f32> = img_ch.iter().zip(t.iter()).map(|(i, ti)| i - ti).collect();

            for iter in 0..params.iterations {
                let mag_t = grad_magnitude_sq(&t, w, h);
                let mag_r = grad_magnitude_sq(&r, w, h);

                let mut wt = irls_weights(&mag_t, params.epsilon);
                let mut wr = irls_weights(&mag_r, params.epsilon);

                // Scale by user lambdas
                for v in wt.iter_mut() {
                    *v *= params.lambda_t;
                }
                for v in wr.iter_mut() {
                    *v *= params.lambda_r;
                }

                apply_exclusion(&mut wt, &mut wr, &mag_t, &mag_r, params.lambda_excl);
                apply_smoothness(&mut wr, &mag_r, params.lambda_smooth);

                let w_total = add_weights(&wt, &wr);
                let rhs = compute_rhs(&img_ch, &wr, w, h, params.lambda_data);

                t = cg_solve(&rhs, &w_total, w, h, &t, params.inner_iters, params.lambda_data);

                // Clamp T to [0, 1] to prevent runaway
                for v in t.iter_mut() {
                    *v = v.clamp(0.0, 1.0);
                }

                // R = I - T
                for i in 0..n {
                    r[i] = img_ch[i] - t[i];
                }

                if params.verbose {
                    let residual: f32 = r.iter().map(|&v| v * v).sum::<f32>().sqrt() / n as f32;
                    eprintln!("  channel {c} iter {iter}: |R|/N = {residual:.6}");
                }
            }

            (t, r)
        })
        .collect();

    let mut transmission = ImageF32::new(w, h);
    let mut reflection = ImageF32::new(w, h);

    for (c, (t_ch, r_ch)) in results.into_iter().enumerate() {
        transmission.set_channel(c, &t_ch);
        reflection.set_channel(c, &r_ch);
    }

    (transmission, reflection)
}
