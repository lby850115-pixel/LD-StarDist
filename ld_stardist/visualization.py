from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import find_boundaries


def save_boundary_overlay(
    image: np.ndarray,
    labels: np.ndarray,
    path: str | Path,
    title: str = "",
    color: tuple[float, float, float, float] = (0.0, 1.0, 0.8, 1.0),
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 6), dpi=180)
    axis.imshow(image, cmap="gray", vmin=0, vmax=1)
    boundaries = find_boundaries(labels, mode="outer")
    overlay = np.zeros((*labels.shape, 4), dtype=np.float32)
    overlay[boundaries] = color
    axis.imshow(overlay)
    axis.set_title(title, fontsize=9)
    axis.axis("off")
    figure.tight_layout(pad=0)
    figure.savefig(destination, bbox_inches="tight", pad_inches=0)
    plt.close(figure)
