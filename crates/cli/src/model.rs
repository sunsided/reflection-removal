//! Rough separation by an ONNX network, used to label edges for the full-resolution solver.
//!
//! Model contract (as written by `tools/export_dexnet_onnx.py`): input `image`, 1x3xHxW sRGB
//! in [0, 1] with H and W multiples of 32; outputs 0 and 1 are transmission and reflection
//! in the same layout.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use image::imageops::{resize, FilterType};
use image::Rgb32FImage;
use ort::session::Session;
use ort::value::Tensor;
use reflection_removal_core::{srgb_to_linear, ImageF32};

/// Run the network on `srgb` scaled so its long side is about `max_side`, and return its
/// transmission and reflection scaled back to full size, in linear RGB.
pub fn separate_rough(model: &Path, srgb: &Rgb32FImage, max_side: u32) -> Result<(ImageF32, ImageF32)> {
    let (full_w, full_h) = srgb.dimensions();
    let scale = (max_side as f32 / full_w.max(full_h) as f32).min(1.0);
    // The network halves the image three times and was trained on multiples of 32.
    let to_32 = |v: u32| ((v as f32 * scale / 32.0).round() as u32).max(1) * 32;
    let (w, h) = (to_32(full_w), to_32(full_h));
    let small = resize(srgb, w, h, FilterType::CatmullRom);

    // Interleaved HWC -> planar NCHW.
    let plane = (w * h) as usize;
    let mut nchw = vec![0.0f32; 3 * plane];
    for (i, px) in small.pixels().enumerate() {
        for c in 0..3 {
            nchw[c * plane + i] = px[c];
        }
    }

    let env = ort::init().build()?;
    let mut session = Session::builder(&env)?
        .commit_from_file(model)
        .with_context(|| format!("failed to load model {}", model.display()))?;
    let input = Tensor::from_array(([1usize, 3, h as usize, w as usize], nchw))?;
    let outputs = session.run(ort::inputs![input])?;
    ensure!(outputs.len() >= 2, "model must output transmission and reflection");

    let layer = |k: usize| -> Result<ImageF32> {
        let (shape, data) = outputs[k].try_extract_tensor::<f32>()?;
        ensure!(
            shape.iter().copied().eq([1, 3, h as i64, w as i64]),
            "model output {k} has shape {shape:?}, expected [1, 3, {h}, {w}]"
        );
        let small = Rgb32FImage::from_fn(w, h, |x, y| {
            let i = (y * w + x) as usize;
            image::Rgb([data[i], data[plane + i], data[2 * plane + i]])
        });
        let full = resize(&small, full_w, full_h, FilterType::Triangle);
        let linear = full.into_raw().into_iter().map(|v| srgb_to_linear(v.clamp(0.0, 1.0))).collect();
        Ok(ImageF32::from_data(full_w as usize, full_h as usize, linear))
    };
    Ok((layer(0)?, layer(1)?))
}
