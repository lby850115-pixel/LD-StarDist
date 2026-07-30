#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile

from ld_stardist.io import find_tiff_files, write_csv
from ld_stardist.metrics import evaluate_instance_labels


def load_labels(path: Path) -> np.ndarray:
    labels = np.asarray(tifffile.imread(str(path)))
    while labels.ndim > 2:
        labels = labels[0]
    return labels.astype(np.uint32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate instance-label TIFFs against GT.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--prediction-suffix",
        default="_labels.tif",
        help="Suffix removed before matching a GT filename",
    )
    parser.add_argument(
        "--gt-suffix",
        default="_labels.tif",
        help="GT suffix appended to the matched image stem",
    )
    args = parser.parse_args()

    prediction_source = Path(args.predictions)
    gt_source = Path(args.ground_truth)
    rows: list[dict] = []
    if prediction_source.is_file() and gt_source.is_file():
        pairs = [(prediction_source.stem, prediction_source, gt_source)]
    elif prediction_source.is_dir() and gt_source.is_dir():
        pairs = []
        for prediction_path in find_tiff_files(prediction_source):
            if not prediction_path.name.endswith(args.prediction_suffix):
                continue
            stem = prediction_path.name[: -len(args.prediction_suffix)]
            gt_path = gt_source / f"{stem}{args.gt_suffix}"
            if not gt_path.exists():
                print(f"Skipping {prediction_path.name}: missing {gt_path.name}")
                continue
            pairs.append((stem, prediction_path, gt_path))
    else:
        raise SystemExit(
            "--predictions and --ground-truth must both be files or both be directories."
        )

    for stem, prediction_path, gt_path in pairs:
        row = evaluate_instance_labels(
            load_labels(prediction_path),
            load_labels(gt_path),
            image_name=stem,
        )
        rows.append(row)
        print(
            f"{stem}: Dice={row['binary_dice']:.3f}, "
            f"F1@0.5={row['f1_iou_0.5']:.3f}, "
            f"centroid F1={row['centroid_f1_5px']:.3f}"
        )
    if not rows:
        raise SystemExit("No prediction/GT pairs were found.")
    write_csv(args.output, rows)
    print(f"Metrics written to {args.output}")


if __name__ == "__main__":
    main()
