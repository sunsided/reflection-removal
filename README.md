# reflection-removal

Single-image reflection separation: a gradient-domain solver, guided by your own edge labels
and/or a neural network.

Separates a photo taken through glass into two layers:

- **T** (transmission): the scene behind the glass
- **R** (reflection): the reflected scene

On its own, the classical solver only separates reflections that are blurrier or weaker than
the scene (see [Known Limitations](#known-limitations)). For the common case of sharp
reflections, give it guidance:

- **Edge labels** (`--labels`): paint some scene edges green and some reflection edges red
  (Levin & Weiss, TPAMI 2007). The solver spreads that information to the rest of the image.
- **A network** (`--model`): DExNet (Huang et al., TPAMI 2025) runs at low resolution, its
  result labels the edges and supplies the low-frequency part (haze, colour cast), and the
  solver produces the full-resolution layers. Bring your own weights, see [Network](#network).

## Model

```
I = T + R

minimize E(T) = Σ wT |∇T|² + Σ wR |∇R|²          gradient priors, with labels
              + λdata ||T - I||²                 keeps the system positive definite
              + λprior ||T - T̂||²               only with --model: T̂ = network's T
```

Weights `wT`, `wR` are updated each outer IRLS step to enforce gradient sparsity.
Edge exclusion raises a layer's cost where the other layer already has an edge.
An edge label adds `λlabel` to the cost of the layer the edge does *not* belong to.

Solved per-channel via Jacobi-preconditioned conjugate gradient (matrix-free, O(N) per step).

## Build

```bash
cargo build --release
```

Binary: `target/release/reflection-removal`

Requires Rust edition 2024. Dependencies: `rayon`, `clap`, `image`, `anyhow`, and `ort`
(ONNX Runtime). The `ort` build downloads a prebuilt ONNX Runtime library and links it in.

## Usage

```
reflection-removal [OPTIONS] <INPUT>

Arguments:
  <INPUT>    Input image (PNG or JPEG)

Options:
  -o, --output <PATH>       Transmission output [default: <stem>_T.png]
  -r, --reflection <PATH>   Reflection layer output (optional)
      --labels <PATH>       Edge label mask (green = scene, red = reflection)
      --model <PATH>        ONNX separation network
  -v, --verbose             Print per-iteration diagnostics
  -h, --help                Print help
```

### Edge labels

Make a mask the same size as the photo with a black background. Paint short strokes **green**
along edges that belong to the scene and **red** along edges that belong to the reflection.
Any paint program with layers works: paint on a layer over the photo, then export that layer
alone. A stroke only needs to cover the edge, a few pixels wide.

```bash
reflection-removal photo.jpg --labels photo_labels.png -o photo_T.png -r photo_R.png
```

### Network

```bash
reflection-removal photo.jpg --model dexnet.onnx -o photo_T.png -r photo_R.png
```

Make `dexnet.onnx` once with [`tools/export_dexnet_onnx.py`](tools/export_dexnet_onnx.py);
its docstring lists the steps. The DExNet code is Apache-2.0, but its weights are published on
Google Drive with no stated licence, so this repo does not ship or download them.

The network runs at `--model-size` (default 512 px on the long side) and needs about
2.3-3.2 GB of memory and 35-80 s on a 16-core CPU at that size. `--labels` and `--model` can be
combined: your strokes override the network where they disagree.

DSRNet (Hu & Guo, ICCV 2023) works too: export it with
[`tools/export_dsrnet_onnx.py`](tools/export_dsrnet_onnx.py), same licence situation. Compared on
three shop- and car-window photos (no ground truth, so only indicative):

| | DExNet | DSRNet-L |
|---|---|---|
| ONNX size | 87 MB | 518 MB |
| `--model` run, 512 px, 16 cores | 38-61 s, 2.3-3.2 GB | 28-32 s, 2.8-2.9 GB |
| Portrait behind a window | removes the reflected bars | the same |
| Shop window with reflected street | labels and removes the reflected edges | finds almost no reflection edges; its R is a blotchy colour cast |
| Strong, sharp shop-window reflection | no separation | no separation |

DExNet is the default recommendation. DSRNet-L "nature" separated less than DSRNet-L, and
DSRNet-S (38 MB, about 2x faster) showed the same blotchy R.

## Parameters

| Flag | Default | Meaning |
|------|---------|---------|
| `--lambda-t` | 0.5 | T gradient sparsity weight. Keep low - T is the dominant scene layer with many gradients. |
| `--lambda-r` | 2.0 | R gradient sparsity weight. Keep high - R must earn its gradients. |
| `--lambda-excl` | 1.0 | Edge exclusion. Makes a layer's gradient costlier where the other layer has an edge. |
| `--lambda-smooth` | 0.3 | R smoothness prior. Inflates R's gradient cost where R has strong gradients. |
| `--lambda-data` | 0.01 | Data fidelity `||T-I||²`. Must be > 0. It charges for every pixel of R, so above ~0.05 it pins T to the input and overrides labels. |
| `--lambda-label` | 1000 | Weight of edge labels. Far above the IRLS weights (up to ~50), so labels win. |
| `--lambda-prior` | 2.0 | Pull toward the network's T (`--model` only). Higher follows the network more closely in flat areas. |
| `--model-size` | 512 | Long side in pixels the network runs at. Memory grows with its square. |
| `--init-blur-radius` | 4 | Box-blur radius for initialization. `T_init = blur(I)`, `R_init = I - T_init`. 0 to disable. |
| `-n, --iterations` | 8 | Outer IRLS steps. |
| `--inner-iters` | 200 | Maximum conjugate gradient steps per outer iteration. |
| `--epsilon` | 0.05 | IRLS denominator floor. Must be > 0. Caps max weight at `lambda / epsilon`. |

## Tuning Guide

| Scenario | Suggestion |
|----------|------------|
| Result looks identical to the input | The reflection is as sharp as the scene: add `--labels` or `--model` |
| Some reflection edges stay in T | Paint them red in a `--labels` mask (works together with `--model`) |
| Scene detail ends up in R | Paint it green |
| `--model` result too close to the blurry network output | Lower `--lambda-prior` to 0.5 |
| Haze or colour cast of the reflection stays in T | Raise `--lambda-prior` to 4-8 |
| Network runs out of memory | Lower `--model-size` to 384 |

## Algorithm

### Gradient-domain IRLS

Each outer iteration fixes per-pixel weights and solves a linear system for T:

```
(Dᵀ WT D + Dᵀ WR D + (λdata + λprior) I) T = Dᵀ WR D I + λdata I + λprior T̂
```

where D is the forward-difference gradient operator and Dᵀ is its adjoint (backward divergence with boundary zeros). The system is solved via conjugate gradient with a Jacobi (diagonal) preconditioner, which IRLS weights and labels need because they span orders of magnitude. It is matrix-free, computing `Ax` as `div(W * grad(x)) + λ * x` in one fused 5-point stencil, O(N) per step.

### Edge labels

A label at pixel `i` adds `λlabel` to `wT[i]` (reflection label) or `wR[i]` (scene label), so the edge there costs far more in the wrong layer. A pixel label covers both gradient directions; where a scene edge crosses a reflection edge, leave the crossing unlabelled.

With `--model`, labels come from the network's layers: an edge is labelled where one layer holds more than 60% of its gradient, faded out for weak edges. The network's T also becomes `T̂`, because labels act only on edges and cannot move flat-area haze.

### IRLS weights

```
wT[i] = λT / (|∇T[i]| + ε)     <- L1 sparsity, favors piecewise-constant T
wR[i] = λR / (|∇R[i]| + ε)     <- L1 sparsity on R
```

The parameter `epsilon` is the key conditioning parameter: it caps the maximum weight at `lambda / epsilon`, preventing the CG system from becoming ill-conditioned.

### Exclusion

After base IRLS weights:

```
wT[i] *= 1 + λexcl * |∇R[i]|    <- suppress T gradient where R is strong
wR[i] *= 1 + λexcl * |∇T[i]|    <- suppress R gradient where T is strong
```

### Initialization

To avoid the degenerate T=I fixed point, T is initialized as a box-blurred version of I and R as the high-frequency residual:

```
T_init = box_blur(I, radius)
R_init = I - T_init
```

This gives R non-zero starting gradients so IRLS weights begin in a balanced regime.

### Processing

RGB channels are processed independently and in parallel (rayon); the CG inner loop is also row-parallel. After each solve T is clamped to `[0, I]`, so R is never negative. EXIF orientation is applied on load. Input is converted from sRGB to linear before optimization; output is converted back to sRGB.

## Known Limitations

**Single-image reflection removal is an ill-posed problem.** For every observed pixel you want two values but have one. Every algorithm adds assumptions; when those assumptions are violated, quality degrades.

### What works well

- Reflection is clearly **blurrier** than the scene (depth-of-field difference)
- Reflection is **weaker** than the scene (low-reflectance glass)
- Scene has **dominant structure** (large-scale edges, silhouettes) with reflection as texture

### What does not work well

- **Sharp reflection, sharp scene** - gradient statistics are indistinguishable; the optimizer has no evidence for layer assignment. Use `--labels` or `--model`.
- **Strong reflection** - the T-dominant prior breaks down; the scene might actually be the weaker layer
- **Large flat regions** - gradient-domain methods only separate texture; color cast from reflection in flat areas is invisible to the optimizer

### The fundamental constraint

The classical single-image objective always has `T = I, R = 0` as a valid solution (scene = everything, reflection = nothing). The sparsity and smoothness priors push toward a better solution when there is genuine statistical contrast between the layers - but without that contrast, no parameter tuning overcomes the ambiguity.

**When you need reliable separation:**

| Situation | Recommended approach |
|-----------|---------------------|
| You can take multiple photos | Multi-image motion-based separation (different viewpoints give different parallax per layer) |
| Controlled capture setup | Polarizing filter at multiple angles |
| Focus difference between layers | Focus-bracketing separation |
| Sharp reflections, one photo | `--model` (DExNet) and/or `--labels` |

## Crate Structure

```
reflection-removal/
├── Cargo.toml                 # workspace
├── crates/
│   ├── core/                  # reflection-removal-core (lib)
│   │   └── src/
│   │       ├── lib.rs         # public API: separate, SeparationParams, Guide
│   │       ├── image.rs       # ImageF32, gradient ops, sRGB conversion, box blur
│   │       ├── labels.rs      # EdgeLabels from a painted mask or from rough layers
│   │       ├── weights.rs     # IRLS weights, exclusion, smoothness
│   │       ├── solver.rs      # preconditioned conjugate gradient
│   │       └── optimize.rs    # IRLS outer loop
│   └── cli/                   # reflection-removal (bin)
│       └── src/
│           ├── main.rs        # CLI, image I/O
│           └── model.rs       # ONNX network inference (ort)
└── tools/
    ├── export_dexnet_onnx.py  # DExNet + VGG-19 hypercolumn -> one ONNX file
    └── export_dsrnet_onnx.py  # DSRNet + VGG-19 features -> one ONNX file
```

## Tests

```bash
cargo test
```

Tests cover: the CG operator equals `DᵀWD + λI` (symmetry and energy), CG convergence on a known PD system, constant-image gradients, sRGB roundtrip, mask colours and layer-derived labels, and end-to-end runs where exclusion lowers shared edges with `0 ≤ T ≤ I`, labels move an edge into the labelled layer, and the prior moves flat haze into R. The ONNX path has no automated test; it needs the exported model.

## License

MIT
