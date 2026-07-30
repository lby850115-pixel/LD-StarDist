#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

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


def augment_pair(
    image: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the geometric and intensity perturbations used for weight training."""
    if rng.random() > 0.5:
        image, labels = image[::-1], labels[::-1]
    if rng.random() > 0.5:
        image, labels = image[:, ::-1], labels[:, ::-1]
    if rng.random() > 0.5:
        rotations = int(rng.integers(0, 4))
        image = np.rot90(image, rotations)
        labels = np.rot90(labels, rotations)
    if rng.random() > 0.7:
        image, labels = image.T, labels.T
    if rng.random() > 0.5:
        scale = rng.uniform(0.8, 1.2)
        offset = rng.uniform(-0.2, 0.2)
        image = np.clip(image * scale + offset, 0, 1)
    if rng.random() > 0.6:
        image = np.clip(image + rng.normal(0, rng.uniform(0, 0.071), image.shape), 0, 1)
    if rng.random() > 0.7:
        image = ndi.gaussian_filter(image, sigma=float(rng.uniform(0.5, 1.0)))
    if rng.random() > 0.7:
        displacement_y = ndi.gaussian_filter(
            rng.uniform(-1, 1, image.shape), sigma=5, mode="reflect"
        ) * 30
        displacement_x = ndi.gaussian_filter(
            rng.uniform(-1, 1, image.shape), sigma=5, mode="reflect"
        ) * 30
        rows, columns = np.meshgrid(
            np.arange(image.shape[0]),
            np.arange(image.shape[1]),
            indexing="ij",
        )
        coordinates = (rows + displacement_y, columns + displacement_x)
        image = ndi.map_coordinates(image, coordinates, order=1, mode="reflect")
        labels = ndi.map_coordinates(labels, coordinates, order=0, mode="reflect")
    return (
        np.ascontiguousarray(image, dtype=np.float32),
        np.ascontiguousarray(labels, dtype=np.uint16),
    )


def expand_training_data(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    seed: int,
    augmentations_per_image: int = 3,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    expanded_images: list[np.ndarray] = []
    expanded_masks: list[np.ndarray] = []
    for image, mask in zip(images, masks):
        expanded_images.append(image)
        expanded_masks.append(mask)
        for _ in range(augmentations_per_image):
            augmented_image, augmented_mask = augment_pair(image, mask, rng)
            expanded_images.append(augmented_image)
            expanded_masks.append(augmented_mask)
    return expanded_images, expanded_masks


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a StarDist 2D LD model.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-model", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augmentation", action="store_true")
    args = parser.parse_args()

    from stardist.models import Config2D, StarDist2D

    data_root = Path(args.data)
    output_model = Path(args.output_model).resolve()
    train_images, train_masks = load_split(data_root, "train")
    val_images, val_masks = load_split(data_root, "val")
    if not args.no_augmentation:
        train_images, train_masks = expand_training_data(
            train_images,
            train_masks,
            seed=args.seed,
        )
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
        augmenter=None,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
    )
    model.optimize_thresholds(val_images, val_masks)
    print(f"Model written to {output_model}")


if __name__ == "__main__":
    main()
