#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from ld_stardist.inference import LDStarDistConfig, LDStarDistPredictor
from ld_stardist.io import (
    find_tiff_files,
    read_cell_counts,
    read_fluorescence_image,
    write_csv,
    write_label_image,
)
from ld_stardist.morphology import measure_instances, summarize_image
from ld_stardist.preprocessing import normalize_percentile
from ld_stardist.visualization import save_boundary_overlay


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LD-StarDist inference and morphology analysis."
    )
    parser.add_argument("--input", required=True, help="TIFF image or directory")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--model-dir",
        default=str(ROOT / "models" / "ld_stardist"),
        help="Directory containing StarDist config.json and weights_best.h5",
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "default_inference.yaml"),
    )
    parser.add_argument("--cell-counts", default="", help="Optional cell-count CSV")
    parser.add_argument("--channel", type=int, default=1, help="Channel for RGB/RGBA TIFF")
    parser.add_argument("--z-index", type=int, default=0)
    parser.add_argument("--pixel-size-um", type=float, default=None)
    parser.add_argument("--no-overlay", action="store_true")
    args = parser.parse_args()

    with Path(args.config).open(encoding="utf-8") as handle:
        config_mapping = yaml.safe_load(handle) or {}
    config = LDStarDistConfig.from_mapping(config_mapping)
    predictor = LDStarDistPredictor(args.model_dir, config)

    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    files = find_tiff_files(source)
    counts = read_cell_counts(args.cell_counts or None)
    object_rows: list[dict] = []
    image_rows: list[dict] = []

    for index, image_path in enumerate(files, start=1):
        relative = image_path.relative_to(source) if source.is_dir() else Path(image_path.name)
        group = relative.parts[0] if len(relative.parts) > 1 else ""
        raw = read_fluorescence_image(image_path, channel=args.channel, z_index=args.z_index)
        labels, metadata = predictor.predict(raw)
        normalized = normalize_percentile(raw, config.norm_pmin, config.norm_pmax)
        rows = measure_instances(
            labels,
            normalized,
            image_name=image_path.name,
            group=group,
            pixel_size_um=args.pixel_size_um,
        )
        object_rows.extend(rows)
        cell_count = counts.get((group, image_path.name), counts.get(("", image_path.name)))
        summary = summarize_image(rows, image_path.name, group=group, cell_count=cell_count)
        summary.update(
            {
                "relative_path": str(relative),
                "candidate_count": metadata["candidate_count"],
                "filtered_count": metadata["filtered_count"],
            }
        )
        image_rows.append(summary)

        destination = output / group if group else output
        write_label_image(destination / f"{image_path.stem}_labels.tif", labels)
        if not args.no_overlay:
            save_boundary_overlay(
                normalized,
                labels,
                destination / f"{image_path.stem}_overlay.png",
                title=f"LD-StarDist | {image_path.name} | n={int(np.max(labels))}",
            )
        print(f"[{index}/{len(files)}] {relative}: {int(np.max(labels))} LDs", flush=True)

    write_csv(output / "image_summary.csv", image_rows)
    write_csv(output / "object_measurements.csv", object_rows)
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
