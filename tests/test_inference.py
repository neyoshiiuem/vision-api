from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from vision_api.inference import Classifier, ModelLoadError, load_classifier
from vision_api.model import FASHION_MNIST_CLASSES, SmallCNN


def test_model_output_shape() -> None:
    model = SmallCNN().eval()
    with torch.inference_mode():
        out = model(torch.zeros(4, 1, 28, 28))
    assert out.shape == (4, 10)


def test_classifier_predict_top_k(tiny_classifier: Classifier) -> None:
    batch = np.zeros((2, 1, 28, 28), dtype=np.float32)
    results, ms = tiny_classifier.predict(batch, top_k=4)
    assert len(results) == 2
    assert all(len(r) == 4 for r in results)
    assert ms >= 0


def test_top_k_is_capped_at_number_of_classes(tiny_classifier: Classifier) -> None:
    results, _ = tiny_classifier.predict(np.zeros((1, 1, 28, 28), dtype=np.float32), top_k=50)
    assert len(results[0]) == len(FASHION_MNIST_CLASSES)


def test_load_classifier_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = SmallCNN()
    weights = tmp_path / "model.pt"
    metrics = tmp_path / "metrics.json"
    torch.save(
        {
            "arch": "SmallCNN",
            "version": "9.9.9",
            "classes": list(FASHION_MNIST_CLASSES),
            "state_dict": model.state_dict(),
        },
        weights,
    )
    metrics.write_text(json.dumps({"val_accuracy": 0.9123}))
    clf = load_classifier(weights, metrics)
    assert clf.version == "9.9.9"
    assert clf.val_accuracy == pytest.approx(0.9123)
    assert clf.test_accuracy is None
    assert not clf.model.training


def test_load_classifier_missing_weights(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="not found"):
        load_classifier(tmp_path / "nope.pt", tmp_path / "metrics.json")


def test_load_classifier_bad_format(tmp_path: Path) -> None:
    weights = tmp_path / "model.pt"
    torch.save({"something": torch.zeros(1)}, weights)
    with pytest.raises(ModelLoadError, match="unexpected checkpoint"):
        load_classifier(weights, tmp_path / "metrics.json")
