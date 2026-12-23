"""OpenCV preprocessing: raw image bytes -> normalized float32 array for the model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt

InvertMode = Literal["auto", "always", "never"]

# Mean/std of the Fashion-MNIST training set on the [0, 1] scale.
FASHION_MNIST_MEAN = 0.2860
FASHION_MNIST_STD = 0.3530


class InvalidImageError(ValueError):
    """Raised when bytes cannot be decoded as an image."""


@dataclass(frozen=True)
class PreprocessConfig:
    size: int = 28
    center_crop: bool = True
    invert: InvertMode = "auto"
    mean: float = FASHION_MNIST_MEAN
    std: float = FASHION_MNIST_STD


def decode_image(data: bytes) -> npt.NDArray[np.uint8]:
    """Decode encoded image bytes (PNG/JPEG/WebP/BMP) into a uint8 array."""
    if not data:
        raise InvalidImageError("empty image payload")
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise InvalidImageError("could not decode image")
    if img.dtype == np.uint16:  # 16-bit PNG
        img = (img // 257).astype(np.uint8)
    elif img.dtype != np.uint8:
        raise InvalidImageError(f"unsupported pixel type {img.dtype}")
    return np.asarray(img, dtype=np.uint8)


def to_grayscale(img: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Convert 1/3/4-channel images to a single channel. Alpha is composited on white."""
    if img.ndim == 2:
        return img
    channels = img.shape[2]
    if channels == 1:
        return img[:, :, 0]
    if channels == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        img = bgr.astype(np.uint8)
    gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    return np.asarray(gray, dtype=np.uint8)


def center_crop_square(img: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Crop the largest centered square."""
    h, w = img.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    return img[top : top + side, left : left + side]


def resize(img: npt.NDArray[np.uint8], size: int) -> npt.NDArray[np.uint8]:
    """Resize to size x size; INTER_AREA when shrinking, INTER_LINEAR when enlarging."""
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if h >= size and w >= size else cv2.INTER_LINEAR
    out = cv2.resize(img, (size, size), interpolation=interp)
    return np.asarray(out, dtype=np.uint8)


def should_invert(img: npt.NDArray[np.uint8], mode: InvertMode) -> bool:
    """Fashion-MNIST items are light on a black background.

    In "auto" mode, invert when the image border is mostly bright (a typical
    product photo on a white background).
    """
    if mode == "always":
        return True
    if mode == "never":
        return False
    border = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]])
    return float(border.mean()) > 127.0


def normalize(img: npt.NDArray[np.uint8], mean: float, std: float) -> npt.NDArray[np.float32]:
    scaled = img.astype(np.float32) / 255.0
    return ((scaled - mean) / std).astype(np.float32)


def preprocess(
    data: bytes, config: PreprocessConfig | None = None, max_side: int | None = None
) -> npt.NDArray[np.float32]:
    """Full pipeline. Returns a (1, size, size) float32 array (channel-first).

    `max_side` rejects images whose width or height exceeds it.
    """
    cfg = config or PreprocessConfig()
    img = decode_image(data)
    if max_side is not None and max(img.shape[:2]) > max_side:
        h, w = img.shape[:2]
        raise InvalidImageError(f"image is {w}x{h}; the maximum side is {max_side}px")
    gray = to_grayscale(img)
    if cfg.center_crop:
        gray = center_crop_square(gray)
    small = resize(gray, cfg.size)
    if should_invert(small, cfg.invert):
        small = np.asarray(255 - small, dtype=np.uint8)
    return normalize(small, cfg.mean, cfg.std)[np.newaxis, :, :]
