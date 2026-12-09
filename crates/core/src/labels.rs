use crate::image::{grad_magnitude_sq, ImageF32};

/// Per-pixel edge labels in [0, 1], one value per pixel for each layer
/// (Levin & Weiss 2007). `t[i] = 1` says the gradient at pixel `i` belongs to the
/// transmission, `r[i] = 1` that it belongs to the reflection, 0 leaves it to the priors.
#[derive(Clone, Debug)]
pub struct EdgeLabels {
    pub t: Vec<f32>,
    pub r: Vec<f32>,
}

impl EdgeLabels {
    /// Labels painted by a user: green (G > 0.5, R <= 0.5) marks scene edges, red
    /// (R > 0.5, G <= 0.5) marks reflection edges, anything else is unlabelled.
    pub fn from_mask(mask: &ImageF32) -> Self {
        let (t, r) = mask
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|px| {
                let (red, green) = (px[0] > 0.5, px[1] > 0.5);
                (f32::from(green && !red), f32::from(red && !green))
            })
            .unzip();
        Self { t, r }
    }

    /// Labels from a rough separation (e.g. a neural network's output): an edge goes to
    /// the layer that holds most of its gradient, only where that layer clearly dominates.
    pub fn from_layers(t: &ImageF32, r: &ImageF32) -> Self {
        assert_eq!((t.width, t.height), (r.width, r.height), "layers differ in size");
        let gt = mean_grad_magnitude(t);
        let gr = mean_grad_magnitude(r);
        let (t, r) = gt
            .iter()
            .zip(&gr)
            .map(|(&a, &b)| {
                let sum = a + b;
                // Ignore flat areas; fully trust edges above ~0.05 in linear units.
                let strength = ((sum - 0.01) / 0.04).clamp(0.0, 1.0);
                if strength == 0.0 {
                    return (0.0, 0.0);
                }
                // Label only where one layer holds clearly more than 60% of the edge.
                let dominance = |share: f32| ((share - 0.6) / 0.3).clamp(0.0, 1.0);
                (strength * dominance(a / sum), strength * dominance(b / sum))
            })
            .unzip();
        Self { t, r }
    }

    /// Lay `top` over these labels: wherever `top` labels a pixel, its label replaces
    /// ours, so painted strokes override a network's guess.
    pub fn overlay(&mut self, top: &EdgeLabels) {
        for i in 0..self.t.len() {
            if top.t[i] > 0.0 || top.r[i] > 0.0 {
                self.t[i] = top.t[i];
                self.r[i] = top.r[i];
            }
        }
    }
}

/// Gradient magnitude per pixel, averaged over the three channels.
fn mean_grad_magnitude(img: &ImageF32) -> Vec<f32> {
    let mut out = vec![0.0f32; img.pixel_count()];
    for c in 0..3 {
        let mag = grad_magnitude_sq(&img.channel(c), img.width, img.height);
        for (o, m) in out.iter_mut().zip(mag) {
            *o += m.sqrt() / 3.0;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gray(width: usize, height: usize, f: impl Fn(usize, usize) -> f32) -> ImageF32 {
        let data = (0..width * height).flat_map(|i| [f(i % width, i / width); 3]).collect();
        ImageF32::from_data(width, height, data)
    }

    #[test]
    fn mask_colors_map_to_layers() {
        let mask = ImageF32::from_data(4, 1, vec![
            0.0, 1.0, 0.0, // green: T
            1.0, 0.0, 0.0, // red: R
            1.0, 1.0, 1.0, // white: unlabelled
            0.0, 0.0, 0.0, // black: unlabelled
        ]);
        let l = EdgeLabels::from_mask(&mask);
        assert_eq!(l.t, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(l.r, [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn overlay_replaces_only_labelled_pixels() {
        let mut base = EdgeLabels { t: vec![0.0, 0.0, 0.7], r: vec![0.8, 0.5, 0.0] };
        let top = EdgeLabels { t: vec![1.0, 0.0, 0.0], r: vec![0.0, 0.0, 0.0] };
        base.overlay(&top);
        assert_eq!(base.t, [1.0, 0.0, 0.7]);
        assert_eq!(base.r, [0.0, 0.5, 0.0]);
    }

    #[test]
    fn edges_go_to_the_layer_that_holds_them() {
        // T has a vertical edge at x=3, R a horizontal edge at y=5, both 0.3 high.
        let t = gray(10, 10, |x, _| if x > 3 { 0.5 } else { 0.2 });
        let r = gray(10, 10, |_, y| if y > 5 { 0.3 } else { 0.0 });
        let l = EdgeLabels::from_layers(&t, &r);
        let at = |x: usize, y: usize| y * 10 + x;
        assert_eq!((l.t[at(3, 1)], l.r[at(3, 1)]), (1.0, 0.0), "T edge");
        assert_eq!((l.t[at(1, 5)], l.r[at(1, 5)]), (0.0, 1.0), "R edge");
        assert_eq!((l.t[at(1, 1)], l.r[at(1, 1)]), (0.0, 0.0), "flat");
    }
}
