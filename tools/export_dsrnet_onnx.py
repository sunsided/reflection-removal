"""Export DSRNet (Hu & Guo, ICCV 2023) plus its VGG-19 feature input as one ONNX file
for `reflection-removal --model`.

The weights have no stated licence, so they are not shipped with this repo; fetch them yourself:

    git clone --depth 1 https://github.com/mingcv/DSRNet             # code: Apache-2.0
    pip install torch torchvision onnx onnxruntime gdown
    gdown --folder 1AIS9-EgBN3_q-TCq7W0j5OeWMgLO_de0 -O weights      # folder from the DSRNet README
    python export_dsrnet_onnx.py DSRNet weights/dsrnet_l_epoch18.pt dsrnet_l.onnx --variant l

Variants and their checkpoints: `l` (dsrnet_l_epoch18.pt), `l_nature` (dsrnet_l_4000_epoch33.pt),
`s` (dsrnet_s_epoch14.pt). VGG-19 ImageNet weights are downloaded by torchvision on first use.

Model contract (see crates/cli/src/model.rs): input `image`, 1x3xHxW sRGB in [0, 1], H and W
multiples of 32; outputs `transmission` and `reflection` in the same layout.
"""
import argparse
import sys

import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("repo", help="path to a clone of github.com/mingcv/DSRNet")
ap.add_argument("weights", help="checkpoint matching --variant")
ap.add_argument("output", help="ONNX file to write")
ap.add_argument("--variant", choices=["l", "l_nature", "s"], default="l")
args = ap.parse_args()

sys.path.insert(0, args.repo)
import models.arch.dsrnet as dsrnet  # noqa: E402
import models.arch.lrm as lrm  # noqa: E402
from models.arch import dsrnet_l, dsrnet_l_nature  # noqa: E402
from models.vgg import Vgg19  # noqa: E402


def layer_norm(self, x):
    """Same math as DSRNet's LayerNormFunction.forward, without the autograd.Function ONNX cannot export."""
    mu = x.mean(1, keepdim=True)
    var = (x - mu).pow(2).mean(1, keepdim=True)
    y = (x - mu) / (var + self.eps).sqrt()
    return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


dsrnet.LayerNorm2d.forward = layer_norm
lrm.LayerNorm2d.forward = layer_norm


def dsrnet_s(in_channels, out_channels):
    """The repo's dsrnet_s omits lrm_blk_nums and crashes; [2, 4] matches the released checkpoint."""
    return dsrnet.DSRNet(in_channels, out_channels, width=32, middle_blk_num=4, enc_blk_nums=[2, 2, 2],
                         dec_blk_nums=[2, 2, 2], lrm_blk_nums=[2, 4], shared_b=False)


class Full(nn.Module):
    """VGG features + DSRNet, as in dsrnet_model_sirs.forward."""

    def __init__(self, arch):
        super().__init__()
        self.vgg = Vgg19(requires_grad=False)
        self.net = arch(3, 3)

    def forward(self, x):
        t, r, _ = self.net(x, self.vgg(x))
        return t, r


arch = {"l": dsrnet_l, "l_nature": dsrnet_l_nature, "s": dsrnet_s}[args.variant]
model = Full(arch).eval()
# Strict: the repo loads with strict=False, which would hide a variant/checkpoint mismatch.
# weights_only: checkpoints come from Google Drive; never unpickle arbitrary objects.
model.net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))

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
