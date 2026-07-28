from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops


def relabel_sequential(labels: np.ndarray) -> np.ndarray:
    output = np.zeros(labels.shape, dtype=np.uint32)
    next_id = 1
    for old_id in np.unique(labels):
        if old_id == 0:
            continue
        output[labels == old_id] = next_id
        next_id += 1
    return output


def filter_instances(
    labels: np.ndarray,
    intensity_image: np.ndarray,
    min_area: int = 1,
    max_area: int = 2000,
    min_mean_intensity: float = 0.15,
) -> np.ndarray:
    output = np.zeros(labels.shape, dtype=np.uint32)
    next_id = 1
    for region in regionprops(labels, intensity_image=intensity_image):
        if not min_area <= region.area <= max_area:
            continue
        if region.intensity_mean < min_mean_intensity:
            continue
        output[labels == region.label] = next_id
        next_id += 1
    return output


def _largest_component(mask: np.ndarray) -> np.ndarray:
    components, count = ndi.label(mask)
    if count <= 1:
        return mask
    areas = np.bincount(components.ravel())
    areas[0] = 0
    return components == int(np.argmax(areas))


def refine_intensity_cores(
    labels: np.ndarray,
    raw_normalized: np.ndarray,
    percentile: float = 80.0,
    min_area: int = 15,
) -> np.ndarray:
    """Contract each candidate instance toward its bright fluorescence core."""
    output = np.zeros(labels.shape, dtype=np.uint32)
    next_id = 1
    for region in regionprops(labels, intensity_image=raw_normalized):
        candidate = labels == region.label
        values = raw_normalized[candidate]
        if values.size == 0:
            continue
        threshold = float(np.percentile(values, percentile))
        core = candidate & (raw_normalized >= threshold)
        core = _largest_component(core)
        # Reproduce the scikit-image 0.26 behavior used for the paper outputs:
        # components at or below the configured cutoff are removed.
        if int(core.sum()) <= min_area:
            continue
        output[core] = next_id
        next_id += 1
    return output
