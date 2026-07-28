import numpy as np

from ld_stardist.metrics import binary_dice, evaluate_instance_labels
from ld_stardist.morphology import measure_instances, summarize_image
from ld_stardist.postprocessing import refine_intensity_cores
from ld_stardist.preprocessing import normalize_percentile


def test_normalize_percentile_is_bounded():
    image = np.arange(100, dtype=np.float32).reshape(10, 10)
    normalized = normalize_percentile(image, 1, 99)
    assert normalized.dtype == np.float32
    assert normalized.min() >= 0
    assert normalized.max() <= 1


def test_intensity_core_refinement_preserves_instances():
    labels = np.zeros((20, 20), dtype=np.uint16)
    labels[2:10, 2:10] = 1
    labels[10:18, 10:18] = 2
    image = np.zeros((20, 20), dtype=np.float32)
    image[4:8, 4:8] = 1
    image[12:16, 12:16] = 1
    refined = refine_intensity_cores(labels, image, percentile=80, min_area=4)
    assert int(refined.max()) == 2


def test_metrics_and_morphology_for_perfect_prediction():
    labels = np.zeros((16, 16), dtype=np.uint16)
    labels[2:6, 2:6] = 1
    labels[9:14, 9:14] = 2
    image = (labels > 0).astype(np.float32)
    assert binary_dice(labels, labels) == 1.0
    metrics = evaluate_instance_labels(labels, labels, "perfect")
    assert metrics["f1_iou_0.5"] == 1.0
    assert metrics["centroid_f1_5px"] == 1.0
    objects = measure_instances(labels, image)
    summary = summarize_image(objects, "perfect.tif", cell_count=2)
    assert summary["n_ld"] == 2
    assert summary["ld_per_cell"] == 1.0
