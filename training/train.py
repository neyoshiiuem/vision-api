"""Train SmallCNN on Fashion-MNIST.

Usage:
    python training/train.py --epochs 8 --seed 42

Writes to --out (default: artifacts/):
    model.pt              state_dict + metadata (classes, arch, version)
    metrics.json          real metrics from this run (val + official test split)
    confusion_matrix.png  confusion matrix on the official 10k test split
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

from vision_api.model import FASHION_MNIST_CLASSES, SmallCNN, count_parameters
from vision_api.preprocessing import FASHION_MNIST_MEAN, FASHION_MNIST_STD

MODEL_VERSION = "1.0.0"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(root: Path, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a split fully into memory as normalized float tensors (N, 1, 28, 28)."""
    ds = datasets.FashionMNIST(root=str(root), train=train, download=True)
    x = ds.data.float().div(255.0).sub(FASHION_MNIST_MEAN).div(FASHION_MNIST_STD).unsqueeze(1)
    return x, ds.targets.clone()


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random horizontal flip + random shift of up to 2 px (pad + crop)."""
    flip = torch.rand(x.size(0), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    pad_value = -FASHION_MNIST_MEAN / FASHION_MNIST_STD  # a black pixel after normalization
    padded = F.pad(x, (2, 2, 2, 2), value=pad_value)
    dx, dy = (int(v) for v in torch.randint(0, 5, (2,)))
    return padded[:, :, dy : dy + 28, dx : dx + 28]


@torch.inference_mode()
def evaluate(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device, batch_size: int = 1024
) -> tuple[float, float, torch.Tensor]:
    model.eval()
    total_loss = 0.0
    preds = []
    for i in range(0, x.size(0), batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        logits = model(xb)
        total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
        preds.append(logits.argmax(1).cpu())
    pred = torch.cat(preds)
    acc = (pred == y).float().mean().item()
    return total_loss / x.size(0), acc, pred


def confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true.numpy(), y_pred.numpy()), 1)
    return cm


def plot_confusion_matrix(cm: np.ndarray, classes: tuple[str, ...], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 7), dpi=110)
    row_norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), labels=classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), labels=classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if row_norm[i, j] > 0.5 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--val-size", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    x_all, y_all = load_split(args.data_dir, train=True)
    x_test, y_test = load_split(args.data_dir, train=False)

    # Seeded train/val split of the official 60k training set.
    perm = torch.randperm(x_all.size(0), generator=torch.Generator().manual_seed(args.seed))
    val_idx, train_idx = perm[: args.val_size], perm[args.val_size :]
    x_train, y_train = x_all[train_idx], y_all[train_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]
    print(f"device={device} train={len(x_train)} val={len(x_val)} test={len(x_test)}")

    model = SmallCNN(num_classes=len(FASHION_MNIST_CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = (len(x_train) + args.batch_size - 1) // args.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_epoch
    )

    history = []
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] = {}
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(x_train))
        running_loss = 0.0
        for i in range(0, len(x_train), args.batch_size):
            idx = order[i : i + args.batch_size]
            xb = augment(x_train[idx]).to(device)
            yb = y_train[idx].to(device)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * len(idx)
        train_loss = running_loss / len(x_train)
        val_loss, val_acc, _ = evaluate(model, x_val, y_val, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(val_acc, 4),
            }
        )
        print(
            f"epoch {epoch:2d}  train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_seconds = time.perf_counter() - started

    # Evaluate the best-on-validation checkpoint on the untouched test split.
    model.load_state_dict(best_state)
    _, test_acc, test_pred = evaluate(model, x_test, y_test, device)
    cm = confusion_matrix(y_test, test_pred, len(FASHION_MNIST_CLASSES))
    per_class = {
        c: round(float(cm[i, i] / cm[i].sum()), 4) for i, c in enumerate(FASHION_MNIST_CLASSES)
    }
    print(f"best val_acc={best_val_acc:.4f}  test_acc={test_acc:.4f}  ({train_seconds:.0f}s)")

    torch.save(
        {
            "arch": "SmallCNN",
            "version": MODEL_VERSION,
            "classes": list(FASHION_MNIST_CLASSES),
            "state_dict": best_state,
        },
        args.out / "model.pt",
    )
    metrics = {
        "model": "SmallCNN",
        "version": MODEL_VERSION,
        "dataset": "Fashion-MNIST",
        "parameters": count_parameters(model),
        "val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "per_class_test_accuracy": per_class,
        "split": {"train": len(x_train), "val": len(x_val), "test": len(x_test)},
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "optimizer": "AdamW(weight_decay=1e-4)",
            "scheduler": "OneCycleLR",
            "label_smoothing": 0.05,
            "augmentation": "hflip + random shift <= 2px",
            "seed": args.seed,
        },
        "history": history,
        "training_seconds": round(train_seconds, 1),
        "device": str(device),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_confusion_matrix(
        cm,
        FASHION_MNIST_CLASSES,
        args.out / "confusion_matrix.png",
        f"Fashion-MNIST test set (n={len(x_test)}), accuracy {test_acc:.2%}",
    )
    print(f"saved {args.out / 'model.pt'}, metrics.json, confusion_matrix.png")


if __name__ == "__main__":
    main()
