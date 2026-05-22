/// Row-major, channel-last interleaved RGB image in linear f32 [0,1].
/// Layout: index(x, y, c) = (y * width + x) * 3 + c
#[derive(Clone)]
pub struct ImageF32 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl ImageF32 {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height * 3],
        }
    }

    pub fn from_data(width: usize, height: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), width * height * 3);
        Self { width, height, data }
    }

    #[inline]
    pub fn pixel_count(&self) -> usize {
        self.width * self.height
    }

    /// Extract a single channel as a contiguous f32 slice (copy).
    pub fn channel(&self, c: usize) -> Vec<f32> {
        let n = self.pixel_count();
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            out[i] = self.data[i * 3 + c];
        }
        out
    }

    /// Write a channel back into the image.
    pub fn set_channel(&mut self, c: usize, src: &[f32]) {
        let n = self.pixel_count();
        debug_assert_eq!(src.len(), n);
        for i in 0..n {
            self.data[i * 3 + c] = src[i];
        }
    }
}

// ── Gradient operators ────────────────────────────────────────────────────────

/// Forward-difference horizontal gradient. dx[y*W + x] = f[(y*W + x+1)] - f[y*W + x], 0 at x=W-1.
pub fn grad_x(f: &[f32], width: usize, height: usize) -> Vec<f32> {
    let n = width * height;
    let mut out = vec![0.0f32; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width - 1 {
            out[row + x] = f[row + x + 1] - f[row + x];
        }
    }
    out
}

/// Forward-difference vertical gradient. dy[y*W + x] = f[(y+1)*W + x] - f[y*W + x], 0 at y=H-1.
pub fn grad_y(f: &[f32], width: usize, height: usize) -> Vec<f32> {
    let n = width * height;
    let mut out = vec![0.0f32; n];
    for y in 0..height - 1 {
        for x in 0..width {
            let i = y * width + x;
            out[i] = f[i + width] - f[i];
        }
    }
    out
}

/// True adjoint of grad_x: (Dxᵀ g)[x] = g[x-1] - g[x], with g[-1]=0 and g[W-1] excluded.
/// The forward-diff operator has a zero row at x=W-1, so its adjoint must not read g[W-1].
pub fn div_x(gx: &[f32], width: usize, height: usize) -> Vec<f32> {
    let n = width * height;
    let mut out = vec![0.0f32; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let prev = if x > 0 { gx[row + x - 1] } else { 0.0 };
            let curr = if x < width - 1 { gx[row + x] } else { 0.0 };
            out[row + x] = prev - curr;
        }
    }
    out
}

/// True adjoint of grad_y: (Dyᵀ g)[y] = g[y-1] - g[y], with g[-1]=0 and g[H-1] excluded.
pub fn div_y(gy: &[f32], width: usize, height: usize) -> Vec<f32> {
    let n = width * height;
    let mut out = vec![0.0f32; n];
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let prev = if y > 0 { gy[i - width] } else { 0.0 };
            let curr = if y < height - 1 { gy[i] } else { 0.0 };
            out[i] = prev - curr;
        }
    }
    out
}

/// Separable box blur (clamp boundary). Three passes approximates a Gaussian.
pub fn box_blur(f: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    let n = (2 * radius + 1) as f32;
    let r = radius as isize;

    // Horizontal pass
    let mut h = vec![0.0f32; width * height];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut sum = 0.0f32;
            for dx in -r..=r {
                let xi = (x as isize + dx).clamp(0, width as isize - 1) as usize;
                sum += f[row + xi];
            }
            h[row + x] = sum / n;
        }
    }

    // Vertical pass
    let mut v = vec![0.0f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0.0f32;
            for dy in -r..=r {
                let yi = (y as isize + dy).clamp(0, height as isize - 1) as usize;
                sum += h[yi * width + x];
            }
            v[y * width + x] = sum / n;
        }
    }
    v
}

/// Per-pixel squared gradient magnitude: |∇f|² = dx² + dy².
/// Returns N floats (one per pixel), representing the squared magnitude of the
/// gradient at each pixel position.
pub fn grad_magnitude_sq(f: &[f32], width: usize, height: usize) -> Vec<f32> {
    let gx = grad_x(f, width, height);
    let gy = grad_y(f, width, height);
    gx.iter()
        .zip(gy.iter())
        .map(|(x, y)| x * x + y * y)
        .collect()
}

// ── sRGB conversion ───────────────────────────────────────────────────────────

/// IEC 61966-2-1 sRGB -> linear.
#[inline]
pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// IEC 61966-2-1 linear -> sRGB.
#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grad_of_constant_is_zero() {
        let f = vec![0.5f32; 4 * 4];
        let gx = grad_x(&f, 4, 4);
        let gy = grad_y(&f, 4, 4);
        assert!(gx.iter().all(|&v| v == 0.0));
        assert!(gy.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn adjoint_consistency() {
        // <Dx f, g> == <f, Dxᵀ g> for random-ish data
        let w = 5;
        let h = 4;
        let f: Vec<f32> = (0..w * h).map(|i| i as f32 * 0.1).collect();
        let g: Vec<f32> = (0..w * h).map(|i| (i as f32 * 0.07 + 1.0).sin()).collect();
        let df = grad_x(&f, w, h);
        let dtg = div_x(&g, w, h);
        let lhs: f32 = df.iter().zip(g.iter()).map(|(a, b)| a * b).sum();
        let rhs: f32 = f.iter().zip(dtg.iter()).map(|(a, b)| a * b).sum();
        // div_x is the true adjoint: <Dx f, g> == <f, Dxᵀ g>
        assert!((lhs - rhs).abs() < 1e-4, "lhs={lhs} rhs={rhs}");
    }

    #[test]
    fn srgb_roundtrip() {
        for i in 0..=100 {
            let v = i as f32 / 100.0;
            let rt = linear_to_srgb(srgb_to_linear(v));
            assert!((rt - v).abs() < 1e-5, "roundtrip failed at {v}: got {rt}");
        }
    }
}
