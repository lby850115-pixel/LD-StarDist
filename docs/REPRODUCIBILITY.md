# Reproducibility notes

## Canonical model

Use `models/ld_stardist/weights_best.h5`, `config.json`, and
`thresholds.json`. These files define the released model used by the public
inference workflow.

## LD-StarDist parameters

Common settings:

| Parameter | Value |
|---|---:|
| Normalization | 1st to 99.8th percentile |
| Gaussian background sigma | 50 px |
| Residual floor | 10 raw intensity units |
| StarDist probability threshold | 0.570153172800403 |
| StarDist NMS threshold | 0.5 |
| Maximum candidate area | 2000 px |
| Minimum normalized candidate mean intensity | 0.15 |
| Intensity-core percentile | 80 |

The manuscript workflow and the included real-image example remove final
objects of 8 pixels or smaller. The same locked cutoff is used by the default
inference configuration.

## Baselines

Cellpose:

- Version 3.1.1.
- Model `bact_fluor_cp3`.
- Percentile normalization: 0 to 99.9.
- Difference-of-Gaussians sigma: 0.7 and 3.0 pixels.
- Diameter: 5 pixels.
- Cell probability threshold: -3.
- Flow threshold: 0.
- Retained area: 3 to 2000 pixels.

Watershed:

- White top-hat radius: 3 pixels.
- Foreground response percentile: 94.
- Difference-of-Gaussians sigma: 0.7 and 1.6 pixels.
- Local-peak minimum distance: 3 pixels.
- Relative peak threshold: 0.005.
- Minimum retained area: 5 pixels.

The watershed implementation preserves the marker-controlled instance labels
after area filtering; adjacent watershed instances are not converted back to a
single binary connected component.

One fixed setting was applied to all images; no image-specific adjustment was
used.

## Software environment

The final scripts were run in the `LBY_CELL` environment:

| Package | Version |
|---|---:|
| Python | 3.11.0 |
| TensorFlow | 2.15.1 |
| StarDist | 0.9.2 |
| CSBDeep | 0.8.2 |
| NumPy | 1.26.4 |
| SciPy | 1.17.1 |
| scikit-image | 0.26.0 |
| tifffile | 2026.3.3 |
| Cellpose | 3.1.1 |

GPU availability affects speed but should not change the configured inference
logic. Small numerical differences may occur across TensorFlow/CUDA builds.
