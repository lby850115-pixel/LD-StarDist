#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile

from ld_stardist.preprocessing import normalize_percentile


def load_split(root: Path, split: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    image_dir = root / split / "images"
    mask_dir = root / split / "masks"
    images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for image_path in sorted(image_dir.glob("*.tif")):
        mask_path = mask_dir / image_path.name
        if not mask_path.exists():
            raise FileNotFoundError(mask_path)
        image = np.asarray(tifffile.imread(image_path), dtype=np.float32)
        mask = np.asarray(tifffile.imread(mask_path), dtype=np.uint16)
        images.append(normalize_percentile(image, 1.0, 99.8))
        masks.append(mask)
    if not images:
        raise FileNotFoundError(f"No TIFF images found in {image_dir}")
    return images, masks


def augmenter(
    image: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if np.random.random() > 0.5:
        image, labels = image[::-1], labels[::-1]
    if np.random.random() > 0.5:
        image, labels = image[:, ::-1], labels[:, ::-1]
    if np.random.random() > 0.5:
        image, labels = image.T, labels.T
    scale = np.random.uniform(0.8, 1.2)
    offset = np.random.uniform(-0.05, 0.05)
    return np.clip(image * scale + offset, 0, 1), labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a StarDist 2D LD model.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-model", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--no-augmentation", action="store_true")
    args = parser.parse_args()

    from stardist.models import Config2D, StarDist2D

    data_root = Path(args.data)
    output_model = Path(args.output_model).resolve()
    train_images, train_masks = load_split(data_root, "train")
    val_images, val_masks = load_split(data_root, "val")
    configuration = Config2D(
        n_rays=32,
        grid=(2, 2),
        backbone="unet",
        unet_n_depth=3,
        unet_kernel_size=(3, 3),
        unet_n_filter_base=32,
        train_patch_size=(256, 256),
        train_batch_size=args.batch_size,
        train_learning_rate=args.learning_rate,
        train_reduce_lr={"factor": 0.5, "patience": 20, "min_delta": 0},
    )
    model = StarDist2D(
        configuration,
        name=output_model.name,
        basedir=str(output_model.parent),
    )
    model.train(
        train_images,
        train_masks,
        validation_data=(val_images, val_masks),
        augmenter=None if args.no_augmentation else augmenter,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
    )
    model.optimize_thresholds(val_images, val_masks)
    print(f"Model written to {output_model}")


if __name__ == "__main__":
    main()
