#!/usr/bin/env python
"""Package one real image, GT, and prediction as a lightweight public example."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage.segmentation import find_boundaries

from ld_stardist.io import read_fluorescence_image, write_csv
from ld_stardist.metrics import evaluate_instance_labels
from ld_stardist.preprocessing import normalize_percentile


def read_labels(path: str | Path) -> np.ndarray:
    labels = np.asarray(tifffile.imread(str(path)))
    while labels.ndim > 2:
        labels = labels[0]
    return labels.astype(np.uint16)


def save_comparison(
    image: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    output: Path,
) -> None:
    normalized = normalize_percentile(image, 1.0, 99.8)
    gt_boundary = find_boundaries(ground_truth, mode="outer")
    pred_boundary = find_boundaries(prediction, mode="outer")

    overlay = np.zeros((*image.shape, 4), dtype=np.float32)
    overlay[gt_boundary] = (0.2, 1.0, 0.2, 1.0)
    overlay[pred_boundary] = (1.0, 0.0, 1.0, 1.0)
    overlay[gt_boundary & pred_boundary] = (1.0, 1.0, 1.0, 1.0)

    figure, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=180)
    axes[0].imshow(normalized, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("LD fluorescence channel")
    axes[1].imshow(normalized, cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(overlay)
    axes[1].set_title("GT (green) vs LD-StarDist (magenta)")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--channel", type=int, default=1)
    parser.add_argument("--reference-prediction", default="")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    image = read_fluorescence_image(args.image, channel=args.channel)
    ground_truth = read_labels(args.ground_truth)
    prediction = read_labels(args.prediction)
    if image.shape != ground_truth.shape or prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: image={image.shape}, GT={ground_truth.shape}, "
            f"prediction={prediction.shape}"
        )

    tifffile.imwrite(
        output / "input_ld_channel.tif",
        image.astype(np.uint8),
        compression="deflate",
    )
    tifffile.imwrite(
        output / "ground_truth_labels.tif",
        ground_truth,
        compression="deflate",
    )
    tifffile.imwrite(
        output / "ld_stardist_labels.tif",
        prediction,
        compression="deflate",
    )
    metrics = evaluate_instance_labels(
        prediction,
        ground_truth,
        image_name="BxPC-3_019_z0_ch00",
    )
    write_csv(output / "metrics.csv", [metrics])
    save_comparison(
        image,
        ground_truth,
        prediction,
        output / "gt_vs_ld_stardist.png",
    )

    print(
        f"GT={metrics['n_gt']}, prediction={metrics['n_pred']}, "
        f"Dice={metrics['binary_dice']:.6f}, "
        f"F1@0.5={metrics['f1_iou_0.5']:.6f}, "
        f"centroid F1={metrics['centroid_f1_5px']:.6f}"
    )
    if args.reference_prediction:
        reference = read_labels(args.reference_prediction)
        equal = np.array_equal(prediction, reference)
        mismatch = int(np.count_nonzero(prediction != reference))
        print(f"Historical prediction identical: {equal}; mismatch pixels={mismatch}")


if __name__ == "__main__":
    main()
