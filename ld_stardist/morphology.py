from __future__ import annotations

import math

import numpy as np
from skimage.measure import perimeter_crofton, regionprops


def measure_instances(
    labels: np.ndarray,
    intensity_image: np.ndarray,
    image_name: str = "",
    group: str = "",
    pixel_size_um: float | None = None,
) -> list[dict]:
    """Measure every labeled LD independently."""
    rows: list[dict] = []
    for region in regionprops(labels, intensity_image=intensity_image):
        perimeter_px = float(perimeter_crofton(region.image, directions=4))
        equivalent_diameter = float(
            region.equivalent_diameter_area
            if hasattr(region, "equivalent_diameter_area")
            else region.equivalent_diameter
        )
        circularity = (
            float(4.0 * math.pi * region.area / perimeter_px**2)
            if perimeter_px > 0
            else 0.0
        )
        row = {
            "group": group,
            "filename": image_name,
            "label_id": int(region.label),
            "area_px": int(region.area),
            "equivalent_diameter_px": equivalent_diameter,
            "perimeter_px": perimeter_px,
            "circularity": min(circularity, 1.0),
            "eccentricity": float(region.eccentricity),
            "centroid_y_px": float(region.centroid[0]),
            "centroid_x_px": float(region.centroid[1]),
            "mean_intensity": float(region.intensity_mean),
            "max_intensity": float(region.intensity_max),
        }
        if pixel_size_um is not None:
            row.update(
                {
                    "area_um2": float(region.area * pixel_size_um**2),
                    "equivalent_diameter_um": equivalent_diameter * pixel_size_um,
                    "perimeter_um": perimeter_px * pixel_size_um,
                    "centroid_y_um": float(region.centroid[0] * pixel_size_um),
                    "centroid_x_um": float(region.centroid[1] * pixel_size_um),
                }
            )
        rows.append(row)
    return rows


def summarize_image(
    object_rows: list[dict],
    image_name: str,
    group: str = "",
    cell_count: float | None = None,
) -> dict:
    def values(key: str) -> list[float]:
        return [float(row[key]) for row in object_rows if key in row]

    def mean(key: str) -> float:
        data = values(key)
        return float(np.mean(data)) if data else 0.0

    def median(key: str) -> float:
        data = values(key)
        return float(np.median(data)) if data else 0.0

    count = len(object_rows)
    total_area_px = float(sum(values("area_px")))
    summary = {
        "group": group,
        "filename": image_name,
        "n_ld": count,
        "mean_area_px": mean("area_px"),
        "median_area_px": median("area_px"),
        "total_area_px": total_area_px,
        "mean_equivalent_diameter_px": mean("equivalent_diameter_px"),
        "median_equivalent_diameter_px": median("equivalent_diameter_px"),
        "mean_circularity": mean("circularity"),
        "median_circularity": median("circularity"),
        "mean_eccentricity": mean("eccentricity"),
        "mean_intensity": mean("mean_intensity"),
    }
    if object_rows and "area_um2" in object_rows[0]:
        summary.update(
            {
                "mean_area_um2": mean("area_um2"),
                "total_area_um2": float(sum(values("area_um2"))),
                "mean_equivalent_diameter_um": mean("equivalent_diameter_um"),
            }
        )
    if cell_count is not None:
        if cell_count <= 0:
            raise ValueError("cell_count must be positive")
        summary.update(
            {
                "cell_count": cell_count,
                "ld_per_cell": count / cell_count,
                "ld_area_per_cell_px": total_area_px / cell_count,
            }
        )
        if "total_area_um2" in summary:
            summary["ld_area_per_cell_um2"] = summary["total_area_um2"] / cell_count
    return summary
