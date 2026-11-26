# LD-StarDist

LD-StarDist combines StarDist 2D and lipid-droplet-specific processing to detect localizable droplets and quantify projected lipid signal in fluorescence CLSM images.

## Run

Use Linux with an NVIDIA CUDA GPU. The environment file lists the package versions used to test this distribution.

~~~sh
conda env create -f environment.yml
conda activate ld-stardist
python -m ld_stardist.infer --input data/BODIPY/images/HeLa_016.tif --output outputs/example --preset bodipy --pixel-size-um 0.12025
~~~

For batch processing, give an input directory. To reproduce the OA study, use data/OA/images with the oa-ld540 preset and the --oa-study-artifact-mask option. The latter is specific to an artifact present in these study images. See the [guide](docs/GUIDE.md) and [model card](MODEL_CARD.md).

## Data and results

- [BODIPY](data/BODIPY) contains 41 exported TIFFs and nine independently double-annotated fields.
- [OA](data/OA) contains nine LD540 TIFFs, three independently double-annotated fields, and brightfield-derived cell-body masks.
- [Results](results) contains final model outputs, per-field and per-object measurements, annotator agreement, and the four-field benchmark with predictions and metrics.
- [Baseline settings](docs/baseline_settings.json) records the benchmark configurations.

The TIFFs are the exported analysis inputs. Code is distributed under the [MIT License](LICENSE). Bundled checkpoint files are for research use. Third-party models retain their own terms. Cite LD-StarDist using [CITATION.cff](CITATION.cff).
