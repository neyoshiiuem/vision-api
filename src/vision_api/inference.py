"""Model loading and inference."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from vision_api.model import FASHION_MNIST_CLASSES, SmallCNN


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Prediction:
    label: str
    class_id: int
    probability: float


@dataclass
class Classifier:
    model: nn.Module
    classes: tuple[str, ...]
    name: str = "SmallCNN"
    version: str = "unknown"
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.model.to(self.device).eval()

    @property
    def val_accuracy(self) -> float | None:
        value = self.metrics.get("val_accuracy")
        return float(value) if value is not None else None

    @property
    def test_accuracy(self) -> float | None:
        value = self.metrics.get("test_accuracy")
        return float(value) if value is not None else None

    def predict(
        self, batch: npt.NDArray[np.float32], top_k: int
    ) -> tuple[list[list[Prediction]], float]:
        """Run the model on a (N, 1, H, W) batch. Returns top-k per image and elapsed ms."""
        k = min(top_k, len(self.classes))
        started = time.perf_counter()
        with torch.inference_mode():
            x = torch.from_numpy(batch).to(self.device)
            probs = torch.softmax(self.model(x), dim=1)
            values, indices = probs.topk(k, dim=1)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        results = [
            [
                Prediction(label=self.classes[i], class_id=i, probability=float(p))
                for p, i in zip(row_v.tolist(), row_i.tolist(), strict=True)
            ]
            for row_v, row_i in zip(values.cpu(), indices.cpu(), strict=True)
        ]
        return results, elapsed_ms


def load_metrics(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    return data if isinstance(data, dict) else {}


def load_classifier(model_path: Path, metrics_path: Path, device: str = "cpu") -> Classifier:
    if not model_path.is_file():
        raise ModelLoadError(
            f"model weights not found at {model_path}; run `make train` or set VISION_MODEL_PATH"
        )
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ModelLoadError(f"unexpected checkpoint format in {model_path}")
    classes = tuple(checkpoint.get("classes", FASHION_MNIST_CLASSES))
    model = SmallCNN(num_classes=len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    return Classifier(
        model=model,
        classes=classes,
        name=str(checkpoint.get("arch", "SmallCNN")),
        version=str(checkpoint.get("version", "unknown")),
        device=torch.device(device),
        metrics=load_metrics(metrics_path),
    )
