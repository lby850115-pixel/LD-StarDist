# Real GT example: BxPC-3 019

This lightweight example contains one BODIPY LD-channel CLSM image, its
manually curated instance ground truth, and the corresponding LD-StarDist
prediction produced with `configs/real_example.yaml`.

Files:

- `input_ld_channel.tif`: compressed 8-bit LD fluorescence channel.
- `ground_truth_labels.tif`: compressed 16-bit instance GT; 0 is background.
- `ld_stardist_labels.tif`: compressed 16-bit LD-StarDist instance prediction.
- `gt_vs_ld_stardist.png`: GT boundaries in green, prediction boundaries in
  magenta, and coincident boundaries in white.
- `metrics.csv`: single-image validation metrics.
- `object_morphology.csv`: one row per predicted LD instance.
- `image_morphology_summary.csv`: whole-image morphology summary.

The example contains 38 manually annotated LDs and 42 predicted LDs. It is
provided to demonstrate the data format, instance-segmentation workflow, and
morphology output. As a single representative image, it must not be interpreted
as an independent external validation set.

Single-image morphology summary for the 42 predicted LDs:

| Measurement | Value |
|---|---:|
| Total segmented area | 1588 px |
| Mean LD area | 37.810 px |
| Median LD area | 32.500 px |
| Mean equivalent diameter | 6.653 px |
| Median equivalent diameter | 6.433 px |
| Mean circularity | 0.483 |
| Mean eccentricity | 0.655 |
