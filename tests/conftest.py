from __future__ import annotations

from collections.abc import Callable, Iterator

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from vision_api.config import Settings
from vision_api.inference import Classifier
from vision_api.main import create_app
from vision_api.model import FASHION_MNIST_CLASSES, SmallCNN

FAKE_METRICS = {"val_accuracy": 0.5, "test_accuracy": 0.49, "dataset": "Fashion-MNIST"}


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


@pytest.fixture
def tiny_classifier() -> Classifier:
    """A randomly initialised model: the API tests never need trained weights."""
    torch.manual_seed(0)
    return Classifier(
        model=SmallCNN(num_classes=len(FASHION_MNIST_CLASSES)),
        classes=FASHION_MNIST_CLASSES,
        version="test",
        metrics=dict(FAKE_METRICS),
    )


@pytest.fixture
def settings() -> Settings:
    return Settings(
        max_upload_bytes=50_000,
        max_batch_size=4,
        max_image_side=1024,
        log_json=False,
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
def client(settings: Settings, tiny_classifier: Classifier) -> Iterator[TestClient]:
    app = create_app(settings, loader=lambda _: tiny_classifier)
    with TestClient(app) as c:
        yield c
