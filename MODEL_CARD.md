# Model Card: LD-StarDist v0.1.0

## Intended use

LD-StarDist segments bright, compact lipid-droplet instances in two-dimensional
fluorescence CLSM images and produces morphology tables. The released workflow
was developed using live-cell BODIPY 493/503 images from BxPC-3 and HeLa fields.

## Model and inference design

- Base model: StarDist 2D with a three-depth U-Net backbone.
- Star-convex representation: 32 radial directions.
- Training patch size: 256 x 256 pixels.
- Grid: 2 x 2.
- Candidate probability threshold: 0.570153172800403.
- NMS threshold: 0.5.
- LD-specific postprocessing: candidate area/intensity filtering followed by
  per-instance 80th-percentile intensity-core refinement.

The released weights were trained with 500 synthetic LD-like images and 80
synthetic validation images. The synthetic images represent compact,
PSF-blurred fluorescent structures with variable size, brightness, overlap, and
noise. Thresholds were optimized on the synthetic validation data; LD-specific
postprocessing parameters were adjusted against the manually curated ROI set.

## Internal evaluation

Five ROI images contained a mean of 194.6 manually annotated LD instances per
image. LD-StarDist achieved mean binary Dice 0.726, instance F1 0.525 at IoU
0.5, and centroid F1 0.770 within 5 pixels.

The same five images contributed to parameter adjustment and evaluation.
Therefore, these values quantify internal agreement and must not be interpreted
as independent external generalization performance.

## Limitations

- Tested on one 2-D CLSM acquisition protocol and two cell lines.
- The default residual floor of 10 intensity units reflects the original
  image scale; inspect or adjust it for other bit depths.
- Small, dim LDs may be removed by intensity-core refinement.
- Irregular or hollow objects may not satisfy the star-convex assumption.
- Field-level cell-count normalization is not single-cell LD assignment.
- Morphology values in pixels require a calibrated pixel size for physical
  units.
- Biological group comparisons require independent experimental replicates;
  multiple image fields from one dish are not independent biological samples.

## Out-of-scope use

The model is not validated for clinical diagnosis, 3-D stacks, transmitted
light images, non-LD organelles, or automated treatment decisions.
