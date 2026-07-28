from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.exposure import equalize_adapthist
from skimage.morphology import disk, white_tophat


def normalize_percentile(
    image: np.ndarray,
    pmin: float = 1.0,
    pmax: float = 99.8,
) -> np.ndarray:
    finite = np.asarray(image)[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros_like(image, dtype=np.float32)
    low, high = np.percentile(finite, [pmin, pmax])
    if high <= low:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - low) / (high - low), 0, 1).astype(np.float32)


def subtract_gaussian_background(image: np.ndarray, sigma: float = 50.0) -> np.ndarray:
    background = ndi.gaussian_filter(image.astype(np.float32), sigma=sigma)
    return np.clip(image.astype(np.float32) - background, 0, None)


def preprocess_ld_stardist(
    image: np.ndarray,
    background_sigma: float = 50.0,
    residual_floor: float = 10.0,
    pmin: float = 1.0,
    pmax: float = 99.8,
) -> np.ndarray:
    processed = subtract_gaussian_background(image, sigma=background_sigma)
    processed[processed < residual_floor] = 0
    return normalize_percentile(processed, pmin=pmin, pmax=pmax)


def preprocess_cellpose(image: np.ndarray, mode: str = "dog") -> np.ndarray:
    normalized = normalize_percentile(image, 0.0, 99.9)
    if mode == "percentile":
        return normalized
    if mode == "clahe":
        return equalize_adapthist(normalized, clip_limit=0.01).astype(np.float32)
    if mode == "tophat":
        enhanced = white_tophat(normalized, footprint=disk(5))
        return normalize_percentile(enhanced, 0.0, 99.9)
    if mode == "dog":
        small = ndi.gaussian_filter(normalized, sigma=0.7)
        large = ndi.gaussian_filter(normalized, sigma=3.0)
        return normalize_percentile(np.maximum(small - large, 0), 0.0, 99.9)
    raise ValueError(f"Unknown Cellpose preprocessing mode: {mode}")
