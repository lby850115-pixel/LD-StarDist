# LD-StarDist

LD-StarDist is a research workflow for lipid-droplet (LD) instance segmentation
and morphology analysis in fluorescence confocal laser scanning microscopy
(CLSM) images.

The workflow uses a StarDist 2D model to localize candidate instances and then
applies LD-oriented preprocessing, candidate filtering, and intensity-core mask
refinement. Each retained LD receives a unique integer label, enabling
object-level measurements of area, equivalent diameter, circularity,
eccentricity, position, and fluorescence intensity.

> **Scope.** This repository implements an LD-specific workflow built on
> StarDist. It does not introduce a new neural-network architecture. One
> manually curated real-image example is included for transparent inspection of
> the input, labels, segmentation metrics, and morphology outputs.

## Workflow

```text
Fluorescence TIFF
    |
    +-- percentile normalization
    +-- large-scale background subtraction
    +-- weak residual suppression
    |
StarDist candidate instances
    |
    +-- probability and NMS thresholds
    +-- area and intensity filtering
    +-- intensity-core refinement
    |
Instance-label TIFF + boundary overlay
    |
Object-level and image-level morphology tables
```

![Real GT and LD-StarDist prediction](example_data/real_gt_bxpc3_019/gt_vs_ld_stardist.png)

## Repository contents

```text
LD-StarDist/
|-- configs/                 # Default and real-example inference parameters
|-- example_data/
|   `-- real_gt_bxpc3_019/   # One real image, GT, prediction, metrics, morphology
|-- ld_stardist/             # Reusable Python implementation
|-- models/ld_stardist/      # Released StarDist model and thresholds
|-- scripts/                 # Inference, evaluation, training, and utilities
|-- tests/
|-- MODEL_CARD.md
`-- docs/
```

## Installation

The code was tested with Python 3.11, TensorFlow 2.15.1, StarDist 0.9.2,
NumPy 1.26.4, and scikit-image 0.26.0.

```bash
git clone https://github.com/lby850115-pixel/LD-StarDist.git
cd LD-StarDist
conda env create -f environment.yml
conda activate ld-stardist
pip install -e .
```

For the optional Cellpose baseline:

```bash
pip install "cellpose==3.1.1"
```

## Quick start

Run the released model on the included real LD-channel image:

```bash
python scripts/infer.py \
  --input example_data/real_gt_bxpc3_019/input_ld_channel.tif \
  --output outputs/real_example \
  --config configs/real_example.yaml \
  --channel 0
```

For a directory of TIFF images:

```bash
python scripts/infer.py \
  --input /path/to/tiff_directory \
  --output outputs/my_experiment \
  --config configs/default_inference.yaml \
  --cell-counts /path/to/manual_cell_counts.csv \
  --pixel-size-um 0.12025
```

Outputs include:

- `*_labels.tif`: integer instance-label image; 0 is background.
- `*_overlay.png`: fluorescence image with LD boundaries.
- `object_measurements.csv`: one row per segmented LD.
- `image_summary.csv`: one row per image.

The optional cell-count CSV provides field-level normalization:
`LDs per cell = LD count in the field / manually recorded cells in the field`.
It does not assign individual LDs to specific cells.

## Training

The canonical inference weights are included. To generate LD-like synthetic
training data and train a new StarDist model:

```bash
python scripts/generate_synthetic_training_data.py \
  --output data/synthetic \
  --n-train 500 \
  --n-val 80

python scripts/train.py \
  --data data/synthetic \
  --output-model models/my_ld_stardist \
  --epochs 200 \
  --steps-per-epoch 100
```

Training a new model does not automatically reproduce the bundled weights
because hardware, TensorFlow kernels, and stochastic augmentation can differ.
Use the bundled model for direct reproduction of the released workflow.

## GT evaluation

Rasterize a Fiji/ImageJ ROI zip:

```bash
python scripts/rois_to_labels.py \
  --image image_01.tif \
  --roi-zip image_01.zip \
  --output gt/image_01_labels.tif
```

Run inference and evaluation:

```bash
python scripts/infer.py \
  --input images \
  --output predictions \
  --config configs/real_example.yaml \
  --no-overlay

python scripts/evaluate_gt.py \
  --predictions outputs/real_example/input_ld_channel_labels.tif \
  --ground-truth example_data/real_gt_bxpc3_019/ground_truth_labels.tif \
  --output outputs/gt_metrics.csv
```

Evaluation includes binary Dice, instance precision/recall/F1 at IoU 0.3 and
0.5, centroid F1 within 5 pixels, object counts, and median object area. For
batch evaluation, pass prediction and GT directories whose files share a common
stem and the configured suffixes.

## Baselines

```bash
python scripts/run_baselines.py \
  --method watershed \
  --input images \
  --output outputs/watershed

python scripts/run_baselines.py \
  --method cellpose \
  --input images \
  --output outputs/cellpose
```

Fixed model and baseline settings are documented in
[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). Parameters may require
revalidation for different probes, microscopes, bit depths, or pixel sizes.

## Data availability

One real LD-channel image, its manually curated GT, the corresponding
LD-StarDist prediction, single-image metrics, and morphology tables are
included as a minimal reproducibility example. Additional biological images,
aggregate experimental results, manuscript files, and publication figures are
intentionally excluded. See [DATA_FORMAT.md](docs/DATA_FORMAT.md) for the
expected input structure.

## Citation

Use `CITATION.cff` to cite this software. The citation record can be updated
after the associated study is published.

## License and third-party software

Original code in this repository is released under the MIT License. StarDist,
TensorFlow, Cellpose, and their pretrained resources remain subject to their
respective licenses. The bundled model weights were produced for this project
and are released under the repository license for research use.
