#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter


def compact_labels(labels: np.ndarray) -> np.ndarray:
    output = np.zeros(labels.shape, dtype=np.uint16)
    for new_id, old_id in enumerate(np.unique(labels[labels > 0]), start=1):
        output[labels == old_id] = new_id
    return output


def make_sample(
    size: int,
    rng: np.random.Generator,
    droplet_range: tuple[int, int] = (5, 80),
    radius_range: tuple[float, float] = (3.0, 25.0),
) -> tuple[np.ndarray, np.ndarray]:
    image = np.full((size, size), 0.05, dtype=np.float32)
    labels = np.zeros((size, size), dtype=np.uint16)
    rows, columns = np.ogrid[:size, :size]
    count = int(rng.integers(droplet_range[0], droplet_range[1] + 1))
    for label_id in range(1, count + 1):
        radius = float(rng.uniform(*radius_range))
        margin = int(radius) + 2
        center_y = float(rng.uniform(margin, size - margin))
        center_x = float(rng.uniform(margin, size - margin))
        peak = float(rng.uniform(0.5, 1.0))
        sigma = radius / 2.355
        image += peak * np.exp(
            -(
                (rows - center_y) ** 2
                + (columns - center_x) ** 2
            )
            / (2 * sigma**2)
        )
        disk = (rows - center_y) ** 2 + (columns - center_x) ** 2 <= radius**2
        labels[disk] = label_id
    image = gaussian_filter(image, sigma=1.0)
    image += rng.normal(0, 0.03, image.shape).astype(np.float32)
    return np.clip(image, 0, 1), compact_labels(labels)


def generate_split(output: Path, split: str, count: int, size: int, seed: int) -> None:
    image_dir = output / split / "images"
    mask_dir = output / split / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for index in range(count):
        image, labels = make_sample(size, rng)
        filename = f"synth_{index:04d}.tif"
        tifffile.imwrite(image_dir / filename, image.astype(np.float32))
        tifffile.imwrite(mask_dir / filename, labels.astype(np.uint16))
        if (index + 1) % 100 == 0:
            print(f"{split}: {index + 1}/{count}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic LD training data.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--n-val", type=int, default=80)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()
    output = Path(args.output)
    generate_split(output, "train", args.n_train, args.size, seed=0)
    generate_split(output, "val", args.n_val, args.size, seed=9999)
    print(f"Synthetic dataset written to {output}")


if __name__ == "__main__":
    main()
