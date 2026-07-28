#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ld_stardist.baselines import CellposeLDBaseline, watershed_ld
from ld_stardist.io import find_tiff_files, read_fluorescence_image, write_label_image
from ld_stardist.preprocessing import normalize_percentile
from ld_stardist.visualization import save_boundary_overlay


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline segmentation methods.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=["watershed", "cellpose"], required=True)
    parser.add_argument("--channel", type=int, default=1)
    parser.add_argument("--z-index", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="Disable Cellpose GPU use")
    parser.add_argument("--no-overlay", action="store_true")
    args = parser.parse_args()

    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    model = CellposeLDBaseline(gpu=not args.cpu) if args.method == "cellpose" else None
    for index, image_path in enumerate(find_tiff_files(source), start=1):
        relative = image_path.relative_to(source) if source.is_dir() else Path(image_path.name)
        destination = output / relative.parent
        raw = read_fluorescence_image(image_path, args.channel, args.z_index)
        if args.method == "watershed":
            labels = watershed_ld(raw)
            display = normalize_percentile(raw, 1.0, 99.8)
        else:
            labels, display = model.predict(raw)
        write_label_image(destination / f"{image_path.stem}_labels.tif", labels)
        if not args.no_overlay:
            save_boundary_overlay(
                display,
                labels,
                destination / f"{image_path.stem}_overlay.png",
                title=f"{args.method.title()} | {image_path.name} | n={int(np.max(labels))}",
            )
        print(f"[{index}] {relative}: {int(np.max(labels))} objects", flush=True)


if __name__ == "__main__":
    main()
