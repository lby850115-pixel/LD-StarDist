from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import tifffile


TIFF_SUFFIXES = {".tif", ".tiff"}


def find_tiff_files(path: str | Path) -> list[Path]:
    """Return TIFF files from one file or a directory tree."""
    source = Path(path)
    if source.is_file():
        if source.suffix.lower() not in TIFF_SUFFIXES:
            raise ValueError(f"Expected a TIFF file, received: {source}")
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(source)
    return sorted(p for p in source.rglob("*") if p.suffix.lower() in TIFF_SUFFIXES)


def read_fluorescence_image(
    path: str | Path,
    channel: int = 1,
    z_index: int = 0,
) -> np.ndarray:
    """Read a 2-D LD channel from a TIFF image.

    Two-dimensional images are returned directly. RGB/RGBA images are treated
    as channel-last. Other arrays with more than two dimensions are reduced by
    selecting ``z_index`` along leading axes until a 2-D plane remains.
    """
    image = np.asarray(tifffile.imread(str(path)))
    if image.ndim == 2:
        return image.astype(np.float32)
    if image.ndim == 3 and image.shape[-1] in (3, 4):
        if not 0 <= channel < image.shape[-1]:
            raise ValueError(f"Channel {channel} is invalid for shape {image.shape}")
        return image[..., channel].astype(np.float32)
    while image.ndim > 2:
        index = min(max(z_index, 0), image.shape[0] - 1)
        image = image[index]
    return image.astype(np.float32)


def write_label_image(path: str | Path, labels: np.ndarray) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    max_label = int(np.max(labels)) if labels.size else 0
    dtype = np.uint16 if max_label <= np.iinfo(np.uint16).max else np.uint32
    tifffile.imwrite(str(destination), labels.astype(dtype))


def write_csv(path: str | Path, rows: list[dict]) -> None:
    if not rows:
        return
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_cell_counts(path: str | Path | None) -> dict[tuple[str, str], float]:
    """Read optional field-level manual cell counts.

    Accepted column aliases are documented in ``docs/DATA_FORMAT.md``.
    """
    if path is None:
        return {}
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    counts: dict[tuple[str, str], float] = {}
    with source.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            group = row.get("group") or row.get("cell_line") or row.get("CellLine") or ""
            filename = row.get("filename") or row.get("file") or row.get("image") or row.get("Image") or ""
            value = row.get("cell_count") or row.get("cells") or row.get("n_cells") or row.get("CellCount")
            if not filename or value in (None, ""):
                continue
            cell_count = float(value)
            if cell_count <= 0:
                raise ValueError(f"Cell count must be positive for {filename}")
            counts[(group, filename)] = cell_count
            counts[("", filename)] = cell_count
    return counts
