use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Parser;
use image::{DynamicImage, ImageBuffer, Rgb};
use reflection_removal_core::{
    linear_to_srgb, separate, srgb_to_linear, ImageF32, SeparationParams,
};

#[derive(Parser)]
#[command(name = "reflection-removal", about = "Remove reflections from images via gradient-domain separation")]
struct Args {
    /// Input image (PNG or JPEG)
    input: PathBuf,

    /// Transmission output path [default: <stem>_T.png]
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Reflection layer output path (optional)
    #[arg(short, long)]
    reflection: Option<PathBuf>,

    /// Transmission gradient sparsity weight (keep low — T is the dominant scene layer)
    #[arg(long, default_value_t = 0.5)]
    lambda_t: f32,

    /// Reflection gradient sparsity weight (keep high — R must earn its gradients)
    #[arg(long, default_value_t = 2.0)]
    lambda_r: f32,

    /// Edge exclusion penalty (scale: ~1 suppresses ~30% at |∇|=0.3)
    #[arg(long, default_value_t = 1.0)]
    lambda_excl: f32,

    /// Reflection smoothness prior
    #[arg(long, default_value_t = 0.3)]
    lambda_smooth: f32,

    /// Data fidelity weight ||T-I||². Keeps T anchored to input. Increase to preserve scene, decrease for more aggressive separation.
    #[arg(long, default_value_t = 0.5)]
    lambda_data: f32,

    /// Outer IRLS iterations
    #[arg(short = 'n', long, default_value_t = 8)]
    iterations: usize,

    /// Conjugate gradient steps per outer iteration
    #[arg(long, default_value_t = 200)]
    inner_iters: usize,

    /// IRLS denominator floor; caps max weight = lambda_r/epsilon. Lower = sharper sparsity but worse CG conditioning.
    #[arg(long, default_value_t = 0.05)]
    epsilon: f32,

    /// Box-blur radius for initialization (T=blur(I), R=I-blur(I)). 0 to disable.
    #[arg(long, default_value_t = 4)]
    init_blur_radius: usize,

    /// Print per-iteration diagnostics
    #[arg(short, long)]
    verbose: bool,
}

fn load_linear(path: &Path) -> Result<ImageF32> {
    let img = image::open(path)
        .with_context(|| format!("failed to open {}", path.display()))?
        .into_rgb32f();

    let width = img.width() as usize;
    let height = img.height() as usize;
    let raw = img.into_raw(); // f32 sRGB, layout [r,g,b, r,g,b, ...]

    // The `image` crate's into_rgb32f() returns values in [0,1] but in sRGB
    // gamma space (it does NOT linearize). Linearize now.
    let linear: Vec<f32> = raw.iter().map(|&v| srgb_to_linear(v)).collect();

    Ok(ImageF32::from_data(width, height, linear))
}

fn save_linear_as_srgb(img: &ImageF32, path: &Path) -> Result<()> {
    let width = img.width as u32;
    let height = img.height as u32;

    let buf: Vec<u8> = img
        .data
        .iter()
        .map(|&v| (linear_to_srgb(v) * 255.0 + 0.5) as u8)
        .collect();

    let rgb_img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(width, height, buf)
            .context("failed to create output image buffer")?;

    DynamicImage::ImageRgb8(rgb_img)
        .save(path)
        .with_context(|| format!("failed to save {}", path.display()))?;

    Ok(())
}

fn default_output(input: &Path, suffix: &str) -> PathBuf {
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let mut out = input.to_path_buf();
    out.set_file_name(format!("{stem}{suffix}.png"));
    out
}

fn main() -> Result<()> {
    let args = Args::parse();

    if !args.input.exists() {
        bail!("input file not found: {}", args.input.display());
    }

    if args.verbose {
        eprintln!("loading {}", args.input.display());
    }

    let image = load_linear(&args.input)?;

    if args.verbose {
        eprintln!("image: {}x{}", image.width, image.height);
    }

    let params = SeparationParams {
        lambda_t: args.lambda_t,
        lambda_r: args.lambda_r,
        lambda_excl: args.lambda_excl,
        lambda_smooth: args.lambda_smooth,
        lambda_data: args.lambda_data,
        init_blur_radius: args.init_blur_radius,
        iterations: args.iterations,
        inner_iters: args.inner_iters,
        epsilon: args.epsilon,
        verbose: args.verbose,
    };

    if args.verbose {
        eprintln!("separating...");
    }

    let result = separate(&image, &params);

    let out_path = args
        .output
        .unwrap_or_else(|| default_output(&args.input, "_T"));

    save_linear_as_srgb(&result.transmission, &out_path)?;
    eprintln!("transmission -> {}", out_path.display());

    if let Some(ref_path) = args.reflection {
        save_linear_as_srgb(&result.reflection, &ref_path)?;
        eprintln!("reflection   -> {}", ref_path.display());
    }

    Ok(())
}
