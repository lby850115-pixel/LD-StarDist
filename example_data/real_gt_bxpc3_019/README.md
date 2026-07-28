# Real GT example: BxPC-3 019

This lightweight example contains one BODIPY LD-channel CLSM image, its
manually curated instance ground truth, and the corresponding LD-StarDist
prediction produced with `configs/gt_evaluation.yaml`.

Files:

- `input_ld_channel.tif`: compressed 8-bit LD fluorescence channel.
- `ground_truth_labels.tif`: compressed 16-bit instance GT; 0 is background.
- `ld_stardist_labels.tif`: compressed 16-bit LD-StarDist instance prediction.
- `gt_vs_ld_stardist.png`: GT boundaries in green, prediction boundaries in
  magenta, and coincident boundaries in white.
- `metrics.csv`: single-image validation metrics.

The example contains 38 manually annotated LDs and 42 predicted LDs. It is
provided to demonstrate the data format and evaluation workflow. It is one
image from the five-image internal GT set and must not be interpreted as an
independent external test sample.
