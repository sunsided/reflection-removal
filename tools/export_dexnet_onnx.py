"""Export DExNet (Huang et al., TPAMI 2025) plus its VGG-19 hypercolumn input as one ONNX file
for `reflection-removal --model`.

The weights have no stated licence, so they are not shipped with this repo; fetch them yourself:

    git clone --depth 1 https://github.com/jjhuangcs/DExNet          # code: Apache-2.0
    pip install torch torchvision PyWavelets onnx onnxruntime gdown
    gdown 1jkhCvyrQAQZtLaxdDWDkkSOF0NZ12aJp -O DExNet.pt             # weights from the DExNet README
    python export_dexnet_onnx.py DExNet DExNet.pt dexnet.onnx

VGG-19 ImageNet weights are downloaded by torchvision on first use.

Model contract (see crates/cli/src/model.rs): input `image`, 1x3xHxW sRGB in [0, 1], H and W
multiples of 32; outputs `transmission` and `reflection` in the same layout.
"""
import argparse
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("repo", help="path to a clone of github.com/jjhuangcs/DExNet")
ap.add_argument("weights", help="DExNet.pt checkpoint")
ap.add_argument("output", help="ONNX file to write")
args = ap.parse_args()

sys.path.insert(0, args.repo)
from models.arch.DexNet import DExNet_expand, LayerNorm2d  # noqa: E402  (the released checkpoint is the expanded variant)
from models.vgg import Vgg19  # noqa: E402


def layer_norm(self, x):
    """Same math as DExNet's LayerNormFunction.forward, without the autograd.Function ONNX cannot export."""
    mu = x.mean(1, keepdim=True)
    var = (x - mu).pow(2).mean(1, keepdim=True)
    y = (x - mu) / (var + self.eps).sqrt()
    return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


LayerNorm2d.forward = layer_norm


class Full(nn.Module):
    """VGG hypercolumn + DExNet, as in DExNet_model_sirs.forward with --hyper."""

    def __init__(self):
        super().__init__()
        self.vgg = Vgg19(requires_grad=False)
        self.net = DExNet_expand(3 + 1472, 3)

    def forward(self, x):
        h, w = x.shape[2], x.shape[3]
        feats = [F.interpolate(f, size=(h, w), mode="bilinear", align_corners=False) for f in self.vgg(x)]
        t, r, _, _ = self.net(x, torch.cat([x] + feats, 1))
        return t[-1], r[-1]


model = Full().eval()
# weights_only: checkpoints come from Google Drive; never unpickle arbitrary objects.
model.net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True)["weight"])

axes = {2: "h", 3: "w"}
with torch.no_grad():
    torch.onnx.export(
        model, (torch.rand(1, 3, 256, 320),), args.output,
        input_names=["image"], output_names=["transmission", "reflection"],
        dynamic_axes={"image": axes, "transmission": axes, "reflection": axes},
        opset_version=17, dynamo=False,
    )

    # Check the export at a different size than it was traced with.
    import onnxruntime

    x = torch.rand(1, 3, 192, 288)
    got = onnxruntime.InferenceSession(args.output).run(None, {"image": x.numpy()})
    want = [v.numpy() for v in model(x)]
    diff = max(np.abs(g - w).max() for g, w in zip(got, want))
    assert diff < 1e-3, f"ONNX output differs from PyTorch by {diff}"
    print(f"wrote {args.output} (max difference to PyTorch {diff:.1e})")
