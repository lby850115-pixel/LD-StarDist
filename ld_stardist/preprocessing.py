import numpy as np
from scipy import ndimage as ndi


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
