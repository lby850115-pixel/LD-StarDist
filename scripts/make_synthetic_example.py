#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter


def make_example(size: int = 256, seed: int = 20260728) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((size, size), 8.0, dtype=np.float32)
    rows, columns = np.ogrid[:size, :size]
    for _ in range(70):
        center_y = rng.uniform(18, size - 18)
        center_x = rng.uniform(18, size - 18)
        radius_y = rng.uniform(2.5, 8.0)
        radius_x = rng.uniform(2.5, 8.0)
        amplitude = rng.uniform(90, 240)
        droplet = (
            (rows - center_y) ** 2 / radius_y**2
            + (columns - center_x) ** 2 / radius_x**2
        ) <= 1
        image[droplet] += amplitude
    image = gaussian_filter(image, sigma=1.0)
    image += rng.normal(0, 4.0, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(destination, make_example())
    print(destination)


if __name__ == "__main__":
    main()
