# Reproduce and inspect the analysis

Prepare native 1024 × 1024 8-bit TIFFs at 0.12025 µm/px. The BODIPY preset uses green for RGB files and the LD540 preset uses red. A single grayscale plane is accepted. Export one signal plane per file from stacks or multi-channel containers. For other microscopy settings, validate exported scale, sampling, staining, detector clipping and background against newly annotated examples before use.

Open an input and its overlay in Fiji. Inspect dim small objects and dense, bright clusters at native scale, then check labels against the original image. Cyan contours mark instance predictions, orange highlights unresolved signal and magenta crosses indicate center-only detections. Check the label TIFF itself for mask boundaries and object identities.

Area class codes are 0 background, 1 retained closed instance, 2 edge-separated closed instance, and 3 unresolved signal. Localizable counts combine closed masks and center-only locations. Per-instance morphometry uses closed masks and raw exported intensities. Total projected signal area uses the pixel union of closed masks and unresolved signal. The OA cell-body fraction is based on the supplied brightfield masks. Field totals divided by cell counts do not assign droplets to individual cells.

Open ROI ZIPs in Fiji ROI Manager. A objects have reliable contours, B objects are localizable with uncertain boundaries, and U marks unresolved clusters. Match A+B centers within 0.36075 µm, then ignore unmatched predictions in U. LoG is a centroid-only comparator; its masks and morphology metrics are inapplicable. The benchmark reports field-wise results and their equally weighted average. The dataset manifest identifies five development and four retrospective evaluation fields.

The OA analysis includes three fields at each time point. The 0 h group is the OA-free baseline, with 200 µM OA at 24 and 48 h. The supplied data and outputs describe these fields. Compare deposited files against SHA256SUMS.

To check the 20 deposited field–method detection comparisons:

~~~sh
python -m ld_stardist.evaluate --output reproduced_centroid_scores.tsv
~~~

The StarDist config.json includes library training defaults retained in a model serialization. These defaults are not a record of the completed training epochs.
