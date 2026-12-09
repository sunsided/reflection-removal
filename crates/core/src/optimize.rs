use rayon::prelude::*;

use crate::image::{box_blur, grad_magnitude_sq, ImageF32};
use crate::solver::{apply_a, cg_solve};
use crate::weights::{apply_exclusion, apply_smoothness, irls_weights};
use crate::{Guide, SeparationParams};

pub fn separate_channels(
    image: &ImageF32,
    params: &SeparationParams,
    guide: Guide,
) -> (ImageF32, ImageF32) {
    let w = image.width;
    let h = image.height;
    let n = w * h;
    let labels = guide.labels;
    if let Some(l) = labels {
        assert!(l.t.len() == n && l.r.len() == n, "labels must have one value per pixel");
    }
    if let Some(p) = guide.transmission {
        assert_eq!((p.width, p.height), (w, h), "prior transmission must match the image");
    }
    // The prior adds lambda_prior * I to the system matrix next to lambda_data * I.
    let lambda_prior = if guide.transmission.is_some() { params.lambda_prior } else { 0.0 };
    let lambda_diag = params.lambda_data + lambda_prior;

    // Process each channel independently, in parallel.
    let results: Vec<(Vec<f32>, Vec<f32>)> = (0..3usize)
        .into_par_iter()
        .map(|c| {
            let img_ch = image.channel(c);
            let prior_ch = guide.transmission.map(|p| p.channel(c));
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

                let mut wt = irls_weights(&mag_t, params.lambda_t, params.epsilon);
                let mut wr = irls_weights(&mag_r, params.lambda_r, params.epsilon);

                apply_exclusion(&mut wt, &mut wr, &mag_t, &mag_r, params.lambda_excl);
                apply_smoothness(&mut wr, &mag_r, params.lambda_smooth);
                if let Some(l) = labels {
                    // An R-labelled edge makes T's gradient costly there, and vice versa.
                    for i in 0..n {
                        wt[i] += params.lambda_label * l.r[i];
                        wr[i] += params.lambda_label * l.t[i];
                    }
                }

                let w_total: Vec<f32> = wt.iter().zip(&wr).map(|(a, b)| a + b).collect();
                // b = Dᵀ WR D I + λdata I (the operator applied to the input) + λprior T̂.
                let mut rhs = vec![0.0f32; n];
                apply_a(&img_ch, &wr, w, h, params.lambda_data, &mut rhs);
                if let Some(p) = &prior_ch {
                    for (b, v) in rhs.iter_mut().zip(p) {
                        *b += lambda_prior * v;
                    }
                }

                t = cg_solve(&rhs, &w_total, w, h, &t, params.inner_iters, lambda_diag);

                // Reflection only adds light, so 0 <= T <= I keeps R = I - T non-negative.
                for (v, &i) in t.iter_mut().zip(&img_ch) {
                    *v = v.clamp(0.0, i);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EdgeLabels;

    /// Checkerboard scene plus a weak sine texture as reflection, same in all channels.
    fn synthetic(size: usize) -> ImageF32 {
        let mut data = Vec::with_capacity(size * size * 3);
        for y in 0..size {
            for x in 0..size {
                let t = if (x / 8 + y / 8) % 2 == 0 { 0.6 } else { 0.2 };
                let r = 0.08 * (0.5 + 0.5 * ((x as f32 * 0.9).sin() * (y as f32 * 0.7).cos()));
                data.extend([t + r; 3]);
            }
        }
        ImageF32::from_data(size, size, data)
    }

    /// Σ |∇T||∇R| over channel 0: how much edge content both layers share.
    fn overlap(t: &ImageF32, r: &ImageF32) -> f32 {
        let (w, h) = (t.width, t.height);
        let mt = grad_magnitude_sq(&t.channel(0), w, h);
        let mr = grad_magnitude_sq(&r.channel(0), w, h);
        mt.iter().zip(&mr).map(|(a, b)| (a * b).sqrt()).sum()
    }

    #[test]
    fn exclusion_reduces_shared_edges_and_layers_stay_valid() {
        let img = synthetic(32);
        let run = |lambda_excl| {
            let params = SeparationParams { lambda_excl, iterations: 4, ..Default::default() };
            separate_channels(&img, &params, Guide::default())
        };
        let (t0, r0) = run(0.0);
        let (t4, r4) = run(4.0);
        assert!(
            overlap(&t4, &r4) < overlap(&t0, &r0),
            "exclusion must lower shared edges: {} vs {}",
            overlap(&t4, &r4),
            overlap(&t0, &r0)
        );
        for ((&t, &r), &i) in t4.data.iter().zip(&r4.data).zip(&img.data) {
            assert!(t.is_finite() && r >= 0.0 && t <= i, "t={t} r={r} i={i}");
        }
    }

    #[test]
    fn labels_move_an_edge_into_the_labelled_layer() {
        // Scene: vertical edge at x=7. Reflection: weaker horizontal edge at y=7, labelled R.
        let size = 16;
        let mut data = Vec::new();
        for y in 0..size {
            for x in 0..size {
                let v = if x > 7 { 0.6 } else { 0.2 } + if y > 7 { 0.15 } else { 0.0 };
                data.extend([v; 3]);
            }
        }
        let img = ImageF32::from_data(size, size, data);
        let n = size * size;
        let mut labels = EdgeLabels { t: vec![0.0; n], r: vec![0.0; n] };
        // A pixel label covers both gradient directions, so leave the crossing unlabelled.
        for i in (0..size).filter(|i| !(6..=8).contains(i)) {
            labels.r[7 * size + i] = 1.0;
            labels.t[i * size + 7] = 1.0;
        }
        let params = SeparationParams::default();
        // Height of the horizontal step in R, measured away from the vertical edge.
        let r_step = |r: &ImageF32| r.data[(10 * size + 2) * 3] - r.data[(4 * size + 2) * 3];
        let (_, r_free) = separate_channels(&img, &params, Guide::default());
        let guide = Guide { labels: Some(&labels), ..Guide::default() };
        let (t, r) = separate_channels(&img, &params, guide);
        assert!(r_step(&r) > 0.8 * 0.15, "R holds {} of the 0.15 step", r_step(&r));
        assert!(r_step(&r) > r_step(&r_free), "labels must move the step into R");
        // The labelled scene edge stays in T.
        let t_step = t.data[(2 * size + 10) * 3] - t.data[(2 * size + 4) * 3];
        assert!(t_step > 0.9 * 0.4, "T holds {t_step} of the 0.4 step");
    }

    #[test]
    fn prior_moves_flat_haze_into_r() {
        // A flat image has no edges for labels to act on; only the prior can say that
        // 0.2 of its brightness is reflection.
        let img = ImageF32::from_data(8, 8, vec![0.5; 8 * 8 * 3]);
        let prior = ImageF32::from_data(8, 8, vec![0.3; 8 * 8 * 3]);
        let guide = Guide { transmission: Some(&prior), ..Guide::default() };
        let (t, r) = separate_channels(&img, &SeparationParams::default(), guide);
        assert!(t.data.iter().all(|v| (v - 0.3).abs() < 0.01), "T = {:?}", &t.data[..3]);
        assert!(r.data.iter().all(|v| (v - 0.2).abs() < 0.01), "R = {:?}", &r.data[..3]);
    }
}
