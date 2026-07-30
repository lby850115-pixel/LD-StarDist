# Model Card: LD-StarDist v0.1.0

## Intended use

LD-StarDist segments bright, compact lipid-droplet instances in two-dimensional
fluorescence CLSM images and produces object- and image-level morphology tables.

## Model and inference design

- Base model: StarDist 2D with a three-depth U-Net backbone.
- Star-convex representation: 32 radial directions.
- Training patch size: 256 x 256 pixels.
- Grid: 2 x 2.
- Training schedule: 200 epochs, 100 steps per epoch, batch size 8.
- Initial learning rate: 3 x 10^-4.
- Candidate probability threshold: 0.570153172800403.
- NMS threshold: 0.5.
- LD-specific postprocessing: candidate area/intensity filtering followed by
  per-instance 80th-percentile intensity-core refinement.
- Final minimum-area cutoff: objects of 8 pixels or smaller are removed.

The released weights were trained with 500 synthetic LD-like images and 80
synthetic validation images. Each 256 x 256 image contained 5-80 compact
instances with radii of 3-25 pixels and peak intensities of 0.5-1.0. Fluorescent
appearance was simulated using Gaussian intensity profiles, Gaussian blur
(sigma = 1 pixel), a background level of 0.05, and Gaussian noise
(standard deviation = 0.03). Training augmentation included flips, right-angle
rotations, transposition, brightness/contrast perturbation, noise, blur, and
elastic deformation. Thresholds were optimized on the synthetic validation
data; LD-specific postprocessing parameters were adjusted for real
BODIPY-stained CLSM images.

## Included real-image example

The lightweight example contains 38 manually annotated and 42 predicted LD
instances. Its input, GT, prediction, single-image segmentation metrics, and
morphology tables are included under `example_data/real_gt_bxpc3_019`. This
example demonstrates the software outputs and is not an external validation
set.

## Limitations

- Tested on a limited set of 2-D BODIPY-stained CLSM images.
- The default residual floor of 10 intensity units reflects the original
  image scale; inspect or adjust it for other bit depths.
- Small, dim LDs may be removed by intensity-core refinement.
- Irregular or hollow objects may not satisfy the star-convex assumption.
- Field-level cell-count normalization is not single-cell LD assignment.
- Morphology values in pixels require a calibrated pixel size for physical
  units.

## Out-of-scope use

The model is not validated for clinical diagnosis, 3-D stacks, transmitted
light images, non-LD organelles, or automated treatment decisions.
