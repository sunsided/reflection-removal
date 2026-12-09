mod model;

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use clap::Parser;
use image::{DynamicImage, ImageBuffer, ImageDecoder, ImageReader, Rgb, Rgb32FImage};
use reflection_removal_core::{
    linear_to_srgb, separate, srgb_to_linear, EdgeLabels, Guide, ImageF32, SeparationParams,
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

    /// Edge exclusion penalty (scale: 1 makes a T edge 30% costlier where R has |∇|=0.3)
    #[arg(long, default_value_t = 1.0)]
    lambda_excl: f32,

    /// Reflection smoothness prior
    #[arg(long, default_value_t = 0.3)]
    lambda_smooth: f32,

    /// Data fidelity weight ||T-I||². Above ~0.05 it keeps T close to the input and overrides labels.
    #[arg(long, default_value_t = 0.01)]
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

    /// Edge label mask, same size as the input: paint scene edges green and reflection
    /// edges red on a black background.
    #[arg(long)]
    labels: Option<PathBuf>,

    /// ONNX separation network (see tools/export_dexnet_onnx.py). Its result labels the edges
    /// for the full-resolution solve; --labels strokes override it where given.
    #[arg(long)]
    model: Option<PathBuf>,

    /// Long side, in pixels, the network runs at. Memory grows with its square.
    #[arg(long, default_value_t = 512)]
    model_size: u32,

    /// Weight of edge labels from --labels and --model
    #[arg(long, default_value_t = 1000.0)]
    lambda_label: f32,

    /// Pull toward the --model transmission; carries haze and other flat-area reflection
    #[arg(long, default_value_t = 2.0)]
    lambda_prior: f32,

    /// Print per-iteration diagnostics
    #[arg(short, long)]
    verbose: bool,
}

/// Load an image as sRGB f32 in [0, 1], upright (EXIF orientation applied).
fn load_srgb(path: &Path) -> Result<Rgb32FImage> {
    let open = || -> image::ImageResult<DynamicImage> {
        let mut decoder = ImageReader::open(path)?.with_guessed_format()?.into_decoder()?;
        // Phones store rotation in EXIF instead of rotating pixels; apply it here.
        let orientation = decoder.orientation()?;
        let mut img = DynamicImage::from_decoder(decoder)?;
        img.apply_orientation(orientation);
        Ok(img)
    };
    Ok(open()
        .with_context(|| format!("failed to open {}", path.display()))?
        .into_rgb32f())
}

fn to_image_f32(img: Rgb32FImage, map: impl Fn(f32) -> f32) -> ImageF32 {
    let (width, height) = (img.width() as usize, img.height() as usize);
    ImageF32::from_data(width, height, img.into_raw().into_iter().map(map).collect())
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

    // Zero epsilon divides by zero in flat regions; lambda_data <= 0 makes the system singular.
    ensure!(args.epsilon > 0.0, "--epsilon must be > 0");
    ensure!(args.lambda_data > 0.0, "--lambda-data must be > 0");
    ensure!(args.lambda_prior >= 0.0 && args.lambda_label >= 0.0, "lambdas must be >= 0");

    if args.verbose {
        eprintln!("loading {}", args.input.display());
    }

    let srgb = load_srgb(&args.input)?;
    let image = to_image_f32(srgb.clone(), srgb_to_linear);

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
        lambda_label: args.lambda_label,
        lambda_prior: args.lambda_prior,
        verbose: args.verbose,
    };

    let mut labels = None;
    let mut prior = None;
    if let Some(path) = &args.model {
        if args.verbose {
            eprintln!("running model {} at {} px...", path.display(), args.model_size);
        }
        let (t, r) = model::separate_rough(path, &srgb, args.model_size)?;
        labels = Some(EdgeLabels::from_layers(&t, &r));
        prior = Some(t);
    }
    if let Some(path) = &args.labels {
        let mask = load_srgb(path)?;
        ensure!(
            mask.dimensions() == srgb.dimensions(),
            "label mask {} is {:?}, input is {:?}",
            path.display(),
            mask.dimensions(),
            srgb.dimensions()
        );
        let painted = EdgeLabels::from_mask(&to_image_f32(mask, |v| v));
        match &mut labels {
            Some(l) => l.overlay(&painted),
            None => labels = Some(painted),
        }
    }

    if args.verbose {
        eprintln!("separating...");
    }

    let guide = Guide { labels: labels.as_ref(), transmission: prior.as_ref() };
    let result = separate(&image, &params, guide);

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
