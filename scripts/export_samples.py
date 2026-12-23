"""Export a few Fashion-MNIST *test-split* images as PNGs for trying the API.

Usage:
    python scripts/export_samples.py --out examples --per-class 1
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
from torchvision import datasets

from vision_api.model import FASHION_MNIST_CLASSES


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("examples"))
    parser.add_argument("--per-class", type=int, default=1)
    args = parser.parse_args()

    ds = datasets.FashionMNIST(root=str(args.data_dir), train=False, download=True)
    args.out.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(range(len(FASHION_MNIST_CLASSES)), 0)
    for idx in range(len(ds)):
        label = int(ds.targets[idx])
        if counts[label] >= args.per_class:
            continue
        name = f"{slug(FASHION_MNIST_CLASSES[label])}_test{idx}.png"
        cv2.imwrite(str(args.out / name), ds.data[idx].numpy())
        counts[label] += 1
        if all(c >= args.per_class for c in counts.values()):
            break
    print(f"wrote {sum(counts.values())} images to {args.out}/")


if __name__ == "__main__":
    main()
