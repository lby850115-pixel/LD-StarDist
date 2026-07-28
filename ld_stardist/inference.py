from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .postprocessing import filter_instances, refine_intensity_cores
from .preprocessing import normalize_percentile, preprocess_ld_stardist


@dataclass(frozen=True)
class LDStarDistConfig:
    norm_pmin: float = 1.0
    norm_pmax: float = 99.8
    background_sigma: float = 50.0
    residual_floor: float = 10.0
    probability_threshold: float = 0.570153172800403
    nms_threshold: float = 0.5
    scale: float = 1.0
    candidate_max_area: int = 2000
    candidate_min_mean_intensity: float = 0.15
    intensity_core_percentile: float = 80.0
    final_min_area: int = 15

    @classmethod
    def from_mapping(cls, mapping: dict) -> "LDStarDistConfig":
        section = mapping.get("ld_stardist", mapping)
        return cls(**{key: value for key, value in section.items() if key in cls.__dataclass_fields__})


class LDStarDistPredictor:
    """Load the StarDist model and apply the paper's LD-specific refinement."""

    def __init__(
        self,
        model_dir: str | Path,
        config: LDStarDistConfig | None = None,
    ) -> None:
        from stardist.models import StarDist2D

        directory = Path(model_dir).resolve()
        if not (directory / "config.json").exists():
            raise FileNotFoundError(f"StarDist config.json not found in {directory}")
        self.config = config or LDStarDistConfig()
        self.model = StarDist2D(None, name=directory.name, basedir=str(directory.parent))

    def predict(self, raw_image: np.ndarray) -> tuple[np.ndarray, dict]:
        cfg = self.config
        raw_normalized = normalize_percentile(raw_image, cfg.norm_pmin, cfg.norm_pmax)
        model_input = preprocess_ld_stardist(
            raw_image,
            background_sigma=cfg.background_sigma,
            residual_floor=cfg.residual_floor,
            pmin=cfg.norm_pmin,
            pmax=cfg.norm_pmax,
        )
        candidates, details = self.model.predict_instances(
            model_input,
            prob_thresh=cfg.probability_threshold,
            nms_thresh=cfg.nms_threshold,
            scale=cfg.scale,
        )
        filtered = filter_instances(
            candidates,
            model_input,
            min_area=1,
            max_area=cfg.candidate_max_area,
            min_mean_intensity=cfg.candidate_min_mean_intensity,
        )
        refined = refine_intensity_cores(
            filtered,
            raw_normalized,
            percentile=cfg.intensity_core_percentile,
            min_area=cfg.final_min_area,
        )
        metadata = {
            "candidate_count": int(np.max(candidates)),
            "filtered_count": int(np.max(filtered)),
            "final_count": int(np.max(refined)),
            "stardist_details": details,
        }
        return refined, metadata
