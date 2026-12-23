from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
import pytest


def encode(img: np.ndarray, ext: str = ".png") -> bytes:
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return bytes(buf.tobytes())


@pytest.fixture
def make_image() -> Callable[..., bytes]:
    """Return a factory producing encoded synthetic images."""

    def _make(
        width: int = 64, height: int = 48, channels: int = 3, ext: str = ".png", seed: int = 0
    ) -> bytes:
        rng = np.random.default_rng(seed)
        shape = (height, width) if channels == 1 else (height, width, channels)
        return encode(rng.integers(0, 256, size=shape, dtype=np.uint8), ext)

    return _make
