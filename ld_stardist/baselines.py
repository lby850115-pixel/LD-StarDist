from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import gaussian
from skimage.measure import label, regionprops
from skimage.morphology import disk, white_tophat
from skimage.segmentation import watershed

from .postprocessing import filter_instances, relabel_sequential
from .preprocessing import normalize_percentile, preprocess_cellpose


def _remove_small_binary_objects(mask: np.ndarray, min_area: int) -> np.ndarray:
    components, count = ndi.label(mask)
    if count == 0:
        return np.zeros(mask.shape, dtype=bool)
    areas = np.bincount(components.ravel())
    # Match remove_small_objects(..., min_size=...) in scikit-image 0.26.
    keep = areas >= min_area
    keep[0] = False
    return keep[components]


def _remove_small_labeled_objects(labels: np.ndarray, min_area: int) -> np.ndarray:
    """Filter labeled instances by area without merging adjacent labels."""
    output = np.zeros(labels.shape, dtype=np.uint32)
    for region in regionprops(labels):
        if int(region.area) < min_area:
            continue
        output[labels == region.label] = int(region.label)
    return relabel_sequential(output)


def watershed_ld(
    image: np.ndarray,
    tophat_radius: int = 3,
    foreground_percentile: float = 94.0,
    dog_sigma_small: float = 0.7,
    dog_sigma_large: float = 1.6,
    peak_min_distance: int = 3,
    peak_relative_threshold: float = 0.005,
    min_area: int = 5,
) -> np.ndarray:
    positive = image[image > 0]
    if positive.size == 0:
        return np.zeros(image.shape, dtype=np.uint32)
    low, high = np.percentile(positive, [1, 99.8])
    normalized = np.clip((image - low) / max(1e-6, high - low), 0, 1)
    enhanced = white_tophat(normalized, disk(tophat_radius))
    enhanced = enhanced / (enhanced.max() + 1e-8)
    dog = np.clip(
        gaussian(enhanced, dog_sigma_small) - gaussian(enhanced, dog_sigma_large),
        0,
        None,
    )
    response = np.maximum(enhanced, dog / (dog.max() + 1e-8))
    threshold = (
        float(np.percentile(response[response > 0], foreground_percentile))
        if np.any(response > 0)
        else 1.0
    )
    foreground = _remove_small_binary_objects(response >= threshold, min_area)
    if not np.any(foreground):
        return np.zeros(image.shape, dtype=np.uint32)
    coordinates = peak_local_max(
        response,
        min_distance=peak_min_distance,
        threshold_abs=float(response.max() * peak_relative_threshold),
        labels=foreground.astype(np.uint8),
        exclude_border=False,
    )
    markers = np.zeros(image.shape, dtype=np.int32)
    for marker_id, (row, column) in enumerate(coordinates, start=1):
        markers[row, column] = marker_id
    if int(markers.max()) == 0:
        markers = label(foreground).astype(np.int32)
    distance = ndi.distance_transform_edt(foreground)
    segmented = watershed(-distance, markers, mask=foreground)
    return _remove_small_labeled_objects(segmented, min_area)


class CellposeLDBaseline:
    def __init__(
        self,
        model_type: str = "bact_fluor_cp3",
        gpu: bool = True,
        preprocess_mode: str = "dog",
        diameter: float = 5.0,
        cellprob_threshold: float = -3.0,
        flow_threshold: float = 0.0,
        min_area: int = 3,
        max_area: int = 2000,
    ) -> None:
        from cellpose import models

        self.model = models.CellposeModel(gpu=gpu, model_type=model_type)
        self.preprocess_mode = preprocess_mode
        self.diameter = diameter
        self.cellprob_threshold = cellprob_threshold
        self.flow_threshold = flow_threshold
        self.min_area = min_area
        self.max_area = max_area

    def predict(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        processed = preprocess_cellpose(image, self.preprocess_mode)
        result = self.model.eval(
            processed,
            diameter=self.diameter,
            flow_threshold=self.flow_threshold,
            cellprob_threshold=self.cellprob_threshold,
            channels=[0, 0],
        )
        masks = result[0]
        labels = filter_instances(
            masks.astype(np.uint32),
            processed,
            min_area=self.min_area,
            max_area=self.max_area,
            min_mean_intensity=0.0,
        )
        return labels, processed
