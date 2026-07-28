#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import roifile
from skimage.draw import polygon

from ld_stardist.io import read_fluorescence_image, write_label_image


def roi_zip_to_labels(roi_zip: Path, shape: tuple[int, int]) -> np.ndarray:
    rois = roifile.roiread(roi_zip)
    if not isinstance(rois, list):
        rois = [rois]
    labels = np.zeros(shape, dtype=np.uint32)
    next_id = 1
    for roi in rois:
        coordinates = np.asarray(roi.coordinates(), dtype=np.float32)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            continue
        rows, columns = polygon(
            coordinates[:, 1],
            coordinates[:, 0],
            shape=shape,
        )
        # Overlapping ROIs are resolved in favor of the later ROI.
        labels[rows, columns] = next_id
        next_id += 1
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Rasterize an ImageJ ROI zip as instance GT.")
    parser.add_argument("--image", required=True, help="Reference image for output shape")
    parser.add_argument("--roi-zip", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--channel", type=int, default=1)
    args = parser.parse_args()

    image = read_fluorescence_image(args.image, channel=args.channel)
    labels = roi_zip_to_labels(Path(args.roi_zip), image.shape)
    write_label_image(args.output, labels)
    print(f"Wrote {int(labels.max())} GT instances to {args.output}")


if __name__ == "__main__":
    main()
