"""The preprocessing every exported network expects.

This mirrors imageToTensor in core/include/deskscope/onnx_model.h step for
step, because the C++ side feeds the networks exactly this way:

1. resize to the input size, stretching if the aspect ratio differs, with
   area averaging (INTER_AREA) when the image shrinks in both directions and
   bilinear interpolation (INTER_LINEAR) otherwise;
2. reorder BGR to RGB;
3. per channel, x = (v / 255 - mean) / std, in float32, in that order, so the
   two sides agree to the last bit;
4. lay the result out as a 1x3xHxW (NCHW) tensor.

A network fed differently from how it was trained still returns numbers, only
worse ones, so any change here has to be made in C++ too.
"""

import cv2
import numpy as np

INPUT_SIZE = (224, 224)  # width, height
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet, RGB order
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resize(image: np.ndarray, size: tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    """Resizes an 8-bit image to size (width, height) the way the C++ side does."""
    height, width = image.shape[:2]
    if (width, height) == tuple(size):
        return image
    shrinks = size[0] <= width and size[1] <= height
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR)


def normalise(bgr: np.ndarray) -> np.ndarray:
    """An 8-bit BGR image at the input size to a 3xHxW float32 array, RGB planes."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    x = (rgb.astype(np.float32) / np.float32(255.0) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def to_tensor(bgr: np.ndarray, size: tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    """An 8-bit BGR (or grey) image of any size to a 1x3xHxW float32 network input."""
    return normalise(resize(bgr, size))[np.newaxis]


def read_bgr(path) -> np.ndarray:
    """Reads an image file as 8-bit BGR, as OpenCV's imread does in C++."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return image
