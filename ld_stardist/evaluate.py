"""Recalculate centroid detection scores from the deposited benchmark predictions."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from skimage.measure import regionprops
import tifffile

from .scoring import score


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def evaluate(root):
    annotations = root / "data/BODIPY/annotations"
    predictions = root / "results/benchmark/predictions"
    rows = read_tsv(root / "results/benchmark/comparison_per_image.tsv")
    centers = {}
    for record in read_tsv(annotations / "centers.tsv"):
        if record["category"] in ("A", "B"):
            centers.setdefault(record["image"], []).append(
                (float(record["x_px"]), float(record["y_px"])))
    for row in rows:
        image, method = row["image"], row["method"]
        ignored_area = tifffile.imread(annotations / "masks" / f"{image}_U_ignore.tif") > 0
        if method == "LoG":
            predicted = np.load(predictions / f"{image}_LoG_centers.npy", allow_pickle=False)
        else:
            label_method = "LD_StarDist" if method == "LD-StarDist" else method
            suffix = "closed_instances" if method == "LD-StarDist" else "labels"
            raster = tifffile.imread(predictions / f"{image}_{label_method}_{suffix}.tif")
            predicted = [(float(region.centroid[1]), float(region.centroid[0]))
                         for region in regionprops(raster)]
            if method == "LD-StarDist":
                predicted.extend(
                    (float(record["x_px"]), float(record["y_px"]))
                    for record in read_tsv(predictions / f"{image}_LD_StarDist_centers_only.tsv"))
        result = score(centers[image], predicted, ignored_area, tol_um=float(row["tolerance_um"]))
        metrics = {key:result[key] for key in ("TP","FP","FN","ignored","precision","recall","F1")}
        for key,val in metrics.items():
            if not math.isclose(val, float(row[key]), rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"{method} {image} {key}: calculated {val}, deposited {row[key]}")
        yield dict(image=image, method=method, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(evaluate(args.repository))
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} image–method comparisons.")


if __name__ == "__main__":
    main()
