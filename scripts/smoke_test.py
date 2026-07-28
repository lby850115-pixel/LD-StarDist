#!/usr/bin/env python
"""Dependency-light checks for core preprocessing, metrics, and morphology."""

from __future__ import annotations

import numpy as np

from ld_stardist.metrics import evaluate_instance_labels
from ld_stardist.morphology import measure_instances, summarize_image
from ld_stardist.postprocessing import refine_intensity_cores
from ld_stardist.preprocessing import normalize_percentile


def main() -> None:
    image = np.arange(400, dtype=np.float32).reshape(20, 20)
    normalized = normalize_percentile(image, 1, 99)
    assert normalized.dtype == np.float32
    assert 0 <= normalized.min() <= normalized.max() <= 1

    labels = np.zeros((20, 20), dtype=np.uint16)
    labels[2:10, 2:10] = 1
    labels[10:18, 10:18] = 2
    intensity = np.zeros((20, 20), dtype=np.float32)
    intensity[4:8, 4:8] = 1
    intensity[12:16, 12:16] = 1
    refined = refine_intensity_cores(labels, intensity, percentile=80, min_area=4)
    assert int(refined.max()) == 2

    metrics = evaluate_instance_labels(refined, refined, "perfect")
    assert metrics["binary_dice"] == 1.0
    assert metrics["f1_iou_0.5"] == 1.0
    assert metrics["centroid_f1_5px"] == 1.0

    objects = measure_instances(refined, intensity, image_name="synthetic.tif")
    summary = summarize_image(objects, "synthetic.tif", cell_count=2)
    assert summary["n_ld"] == 2
    assert summary["ld_per_cell"] == 1.0
    print("LD-StarDist core smoke test: PASS")


if __name__ == "__main__":
    main()
