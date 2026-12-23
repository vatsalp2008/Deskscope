"""Writes the test fixture that checks C++ and Python run the embedding alike.

The fixture is a small synthetic image, drawn here from fixed values, and the
embedding PyTorch computes for it after preprocess.to_tensor. The C++ test
(tests/test_onnx_model.cpp) runs the exported ONNX file on the same image
through OnnxImageModel and compares. Agreement means the two sides resize,
order channels and normalise the same way, and the export is faithful.

The image is larger than the network input, so it exercises the shrinking
resize, the usual case for a crop from a 1280x720 camera frame.

Usage: uv run make_parity_fixture.py [--out DIR] [--model PATH]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from export_embedding import build_embedding
from preprocess import read_bgr, to_tensor

REPO = Path(__file__).resolve().parent.parent


def draw_scene() -> np.ndarray:
    """A 300x260 BGR image: a shaded background and a few coloured objects."""
    height, width = 260, 300
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.stack([200 - 0.3 * ys, 180 + 0.2 * xs - 0.1 * ys, 150 + 0.25 * xs], axis=-1)
    image = np.clip(image, 0, 255).astype(np.uint8)
    cv2.circle(image, (90, 100), 55, (40, 60, 200), -1)
    cv2.rectangle(image, (170, 40), (270, 150), (180, 120, 30), -1)
    cv2.fillPoly(image, [np.array([[60, 240], [150, 170], [210, 245]], np.int32)], (30, 170, 60))
    cv2.ellipse(image, (230, 210), (50, 22), 30, 0, 360, (20, 20, 20), -1)
    for i in range(0, width, 24):
        cv2.line(image, (i, 0), (i + 40, 30), (255, 255, 255), 1)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=REPO / "tests" / "fixtures",
                        help="directory for the fixture files (default: %(default)s)")
    parser.add_argument("--model", type=Path, default=REPO / "models" / "resnet18_embedding.onnx",
                        help="exported embedding, to report its difference from PyTorch")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    image_path = args.out / "embedding_input.png"
    cv2.imwrite(str(image_path), draw_scene())

    # Read back, so the values come from exactly the pixels C++ will read.
    x = to_tensor(read_bgr(image_path))
    with torch.no_grad():
        expected = build_embedding()(torch.from_numpy(x)).numpy().ravel()

    values_path = args.out / "embedding_expected.txt"
    with open(values_path, "w") as f:
        f.write("# ResNet18 ImageNet embedding of embedding_input.png, computed by PyTorch.\n")
        f.write("# Written by training/make_parity_fixture.py; one value per line.\n")
        for v in expected:
            f.write(f"{v:.9g}\n")
    print(f"wrote {image_path} and {values_path} ({expected.size} values)")

    if args.model.exists():
        session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
        got = session.run(None, {session.get_inputs()[0].name: x})[0].ravel()
        print(f"ONNX Runtime (Python) against PyTorch: max abs difference "
              f"{np.abs(got - expected).max():.2e}")


if __name__ == "__main__":
    main()
