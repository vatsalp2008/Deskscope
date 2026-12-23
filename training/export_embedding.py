"""Exports the image embedding to models/resnet18_embedding.onnx.

The embedding is torchvision's ResNet18 with its ImageNet weights
(BSD-3-Clause), with the final classification layer removed. What is left
ends in the global average pool, so each image becomes the 512 values that
layer produces: a description of what the image looks like that was learned
on ImageNet and never sees your objects. The embedding recogniser compares
those vectors between objects; nothing is trained here.

Usage: uv run export_embedding.py [--out PATH]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision

from onnx_export import OPSET, export, max_difference
from preprocess import INPUT_SIZE

REPO = Path(__file__).resolve().parent.parent


def build_embedding() -> torch.nn.Module:
    """ResNet18 with ImageNet weights, ending at the 512-value average pool."""
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=REPO / "models" / "resnet18_embedding.onnx",
                        help="where to write the ONNX file (default: %(default)s)")
    args = parser.parse_args()

    model = build_embedding()
    export(model, args.out, input_name="image", output_name="embedding")

    # Random inputs on the scale preprocessing produces, from a fixed seed.
    rng = np.random.default_rng(0)
    inputs = [rng.standard_normal((1, 3, INPUT_SIZE[1], INPUT_SIZE[0]), dtype=np.float32)
              for _ in range(4)]
    worst = max_difference(model, args.out, inputs)
    print(f"wrote {args.out} (opset {OPSET}, input 1x3x{INPUT_SIZE[1]}x{INPUT_SIZE[0]}, output 1x512)")
    print(f"ONNX Runtime against PyTorch on {len(inputs)} inputs: max abs difference {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("the exported network does not match PyTorch")


if __name__ == "__main__":
    main()
