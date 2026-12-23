from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
import pytest

from tests.conftest import encode
from vision_api.preprocessing import (
    FASHION_MNIST_MEAN,
    FASHION_MNIST_STD,
    InvalidImageError,
    PreprocessConfig,
    center_crop_square,
    decode_image,
    normalize,
    preprocess,
    resize,
    should_invert,
    to_grayscale,
)


@pytest.mark.parametrize("ext", [".png", ".jpg", ".bmp", ".webp"])
def test_decode_supported_formats(make_image: Callable[..., bytes], ext: str) -> None:
    img = decode_image(make_image(width=40, height=30, ext=ext))
    assert img.shape[:2] == (30, 40)
    assert img.dtype == np.uint8


def test_decode_16bit_png_is_downscaled_to_uint8() -> None:
    img16 = np.full((10, 10), 65535, dtype=np.uint16)
    img = decode_image(encode(img16))
    assert img.dtype == np.uint8
    assert img.max() == 255


@pytest.mark.parametrize("payload", [b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20])
def test_decode_rejects_garbage(payload: bytes) -> None:
    with pytest.raises(InvalidImageError):
        decode_image(payload)


def test_grayscale_bgr_uses_luma_weights() -> None:
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    img[..., 2] = 255  # pure red in BGR
    gray = to_grayscale(img)
    assert gray.shape == (2, 2)
    assert int(gray[0, 0]) == 76  # 0.299 * 255


def test_grayscale_alpha_is_composited_on_white() -> None:
    img = np.zeros((2, 2, 4), dtype=np.uint8)  # black, fully transparent
    assert np.all(to_grayscale(img) == 255)


def test_grayscale_passthrough_for_2d() -> None:
    img = np.arange(9, dtype=np.uint8).reshape(3, 3)
    assert to_grayscale(img) is img


@pytest.mark.parametrize(("h", "w"), [(30, 50), (50, 30), (40, 40)])
def test_center_crop_square(h: int, w: int) -> None:
    img = np.zeros((h, w), dtype=np.uint8)
    out = center_crop_square(img)
    assert out.shape == (min(h, w), min(h, w))


def test_center_crop_keeps_the_middle() -> None:
    img = np.zeros((10, 30), dtype=np.uint8)
    img[:, 10:20] = 255
    assert np.all(center_crop_square(img) == 255)


@pytest.mark.parametrize("side", [5, 28, 300])
def test_resize_to_target(side: int) -> None:
    img = np.zeros((side, side * 2), dtype=np.uint8)
    assert resize(img, 28).shape == (28, 28)


def test_should_invert_modes() -> None:
    white_bg = np.full((28, 28), 250, dtype=np.uint8)
    black_bg = np.zeros((28, 28), dtype=np.uint8)
    assert should_invert(white_bg, "auto")
    assert not should_invert(black_bg, "auto")
    assert should_invert(black_bg, "always")
    assert not should_invert(white_bg, "never")


def test_normalize_matches_training_statistics() -> None:
    img = np.array([[0, 255]], dtype=np.uint8)
    out = normalize(img, FASHION_MNIST_MEAN, FASHION_MNIST_STD)
    assert out.dtype == np.float32
    np.testing.assert_allclose(
        out,
        [[-FASHION_MNIST_MEAN / FASHION_MNIST_STD, (1 - FASHION_MNIST_MEAN) / FASHION_MNIST_STD]],
        rtol=1e-6,
    )


def test_preprocess_output_shape_and_dtype(make_image: Callable[..., bytes]) -> None:
    out = preprocess(make_image(width=120, height=80))
    assert out.shape == (1, 28, 28)
    assert out.dtype == np.float32


def test_preprocess_inverts_white_background_product_shot() -> None:
    # Dark square on white: after auto-inversion the background must be "black"
    # (the Fashion-MNIST convention), i.e. the minimum normalized value.
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (70, 70), (0, 0, 0), thickness=-1)
    out = preprocess(encode(img))[0]
    black = -FASHION_MNIST_MEAN / FASHION_MNIST_STD
    assert out[0, 0] == pytest.approx(black)
    assert out[14, 14] > 2.0  # object is now bright


def test_preprocess_without_center_crop_squashes() -> None:
    img = np.zeros((20, 80), dtype=np.uint8)
    img[:, :10] = 255  # bright stripe at the far left, cut off by center crop
    cropped = preprocess(encode(img), PreprocessConfig(invert="never"))
    squashed = preprocess(encode(img), PreprocessConfig(center_crop=False, invert="never"))
    assert cropped[0, :, 0].max() < squashed[0, :, 0].max()


def test_preprocess_rejects_oversized_dimensions(make_image: Callable[..., bytes]) -> None:
    with pytest.raises(InvalidImageError, match="maximum side"):
        preprocess(make_image(width=200, height=10), max_side=100)
