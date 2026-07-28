# Data format

## Images

- TIFF (`.tif` or `.tiff`).
- A 2-D grayscale image is preferred.
- RGB/RGBA TIFF files are supported with `--channel`; the default is channel 1.
- For other multidimensional arrays, `--z-index` selects a plane along leading
  axes until a 2-D image remains.

A grouped directory can be used:

```text
images/
├── BxPC-3/
│   ├── image_01.tif
│   └── image_02.tif
└── HeLa/
    ├── image_03.tif
    └── image_04.tif
```

The first directory below the input root is written to the `group` column.

## Ground truth

GT images are integer label TIFFs:

- `0`: background.
- `1..N`: one positive integer per LD instance.

Each LD should be a separate closed ROI. Neighboring LDs should be annotated as
separate instances when distinguishable cores or boundaries are visible.
Uncertain background puncta and diffuse fluorescence should be excluded.

## Manual cell-count CSV

Required columns:

```csv
group,filename,cell_count
BxPC-3,image_01.tif,4
HeLa,image_03.tif,5
```

Accepted aliases include `cell_line`, `file`, `image`, `cells`, and `n_cells`.
Counts are used only to normalize each image field. No per-cell spatial
assignment is performed.
