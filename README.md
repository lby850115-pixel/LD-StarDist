# LD-StarDist

LD-StarDist is a research workflow for lipid-droplet (LD) instance segmentation
and morphology analysis in fluorescence confocal laser scanning microscopy
(CLSM) images.

The workflow uses a StarDist 2D model to localize candidate instances and then
applies LD-oriented preprocessing, candidate filtering, and intensity-core mask
refinement. Each retained LD receives a unique integer label, allowing
object-level measurements of area, equivalent diameter, circularity,
eccentricity, position, and fluorescence intensity.

> **Scope.** This repository implements an LD-specific workflow built on
> StarDist. It does not introduce a new neural-network architecture. The current
> validation is internal and based on five manually curated ROI images acquired
> under one CLSM protocol.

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
    +-- 80th-percentile intensity-core refinement
    |
Instance-label TIFF + boundary overlay
    |
Object-level and image-field-level morphology tables
```

![Synthetic LD-StarDist example](docs/assets/synthetic_ld_example_overlay.png)

## Repository contents

```text
LD-StarDist/
├── configs/                 # Paper inference and GT-evaluation parameters
├── example_data/
│   ├── real_gt_bxpc3_019/   # One real image, GT, prediction, and metrics
│   └── synthetic/           # Dependency-free installation test
├── ld_stardist/             # Reusable Python implementation
├── models/ld_stardist/      # Released StarDist model and thresholds
├── scripts/
│   ├── infer.py             # LD-StarDist inference and morphology
│   ├── evaluate_gt.py       # GT-based instance evaluation
│   ├── run_baselines.py     # Tuned Cellpose or watershed baseline
│   ├── rois_to_labels.py    # ImageJ ROI zip to instance-label TIFF
│   ├── generate_synthetic_training_data.py
│   └── train.py
├── tests/
├── MODEL_CARD.md
└── docs/
```

## Installation

The code was tested in the project environment with Python 3.11, TensorFlow
2.15.1, StarDist 0.9.2, NumPy 1.26.4, and scikit-image 0.26.0.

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
  --config configs/gt_evaluation.yaml \
  --channel 0
```

For a directory of TIFF images:

```bash
python scripts/infer.py \
  --input /path/to/tiff_directory \
  --output outputs/my_experiment \
  --config configs/paper_inference.yaml \
  --cell-counts /path/to/manual_cell_counts.csv \
  --pixel-size-um 0.12025
```

Outputs include:

- `*_labels.tif`: integer instance-label image; 0 is background.
- `*_overlay.png`: fluorescence image with LD boundaries.
- `object_measurements.csv`: one row per segmented LD.
- `image_summary.csv`: one row per image field.

The optional cell-count CSV provides **field-level normalization**:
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
  --epochs 20 \
  --steps-per-epoch 100
```

Training a new model does not automatically reproduce the bundled weights
because hardware, TensorFlow kernels, and stochastic augmentation can differ.
Use the bundled model for direct reproduction of the released inference
workflow.

## GT evaluation

Rasterize a Fiji/ImageJ ROI zip:

```bash
python scripts/rois_to_labels.py \
  --image image_01.tif \
  --roi-zip image_01.zip \
  --output gt/image_01_labels.tif
```

Run LD-StarDist with the ROI-evaluation setting:

```bash
python scripts/infer.py \
  --input images \
  --output predictions \
  --config configs/gt_evaluation.yaml \
  --no-overlay

python scripts/evaluate_gt.py \
  --predictions predictions \
  --ground-truth gt \
  --output outputs/gt_metrics.csv
```

The evaluation reports binary Dice, instance precision/recall/F1 at IoU 0.3
and 0.5, centroid F1 within 5 pixels, object counts, and median object area.
The greedy IoU matching is retained to reproduce the study's reported metrics.

## Baselines

```bash
# Traditional threshold/watershed
python scripts/run_baselines.py \
  --method watershed \
  --input images \
  --output outputs/watershed

# Tuned Cellpose baseline
python scripts/run_baselines.py \
  --method cellpose \
  --input images \
  --output outputs/cellpose
```

The fixed paper settings are documented in
[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). They were selected for the
reported BODIPY-stained CLSM dataset and may require revalidation for different
probes, microscopes, bit depths, or pixel sizes.

## Reported internal results

On five manually curated ROI-based GT images, the fixed LD-StarDist workflow
achieved:

| Metric | Mean |
|---|---:|
| Binary Dice | 0.726 |
| Instance F1 at IoU 0.5 | 0.525 |
| Centroid F1 within 5 px | 0.770 |

These values are internal estimates: the same five images informed parameter
selection and evaluation. They are not an independent external test result.

## Data availability

One real LD-channel image, its manually curated GT, and the corresponding
LD-StarDist prediction are included as a minimal reproducibility example. The
remaining biological images and GT files are not included because they are part
of an unpublished dataset. A synthetic example is retained only for
installation testing. See [DATA_FORMAT.md](docs/DATA_FORMAT.md) for the expected
input structure.

## Citation

The associated manuscript is in preparation. Until bibliographic details are
available, cite this repository using `CITATION.cff`. The citation record will
be updated after publication.

## License and third-party software

Original code in this repository is released under the MIT License. StarDist,
TensorFlow, Cellpose, and their pretrained resources remain subject to their
respective licenses. The bundled model weights were produced for this project
and are released under the repository license for research use.
