# LD-StarDist model card

The fixed StarDist 2D checkpoint was initialized from synthetic LD-like images and fine-tuned on five BODIPY development fields. Fine-tuning ran for 10 epochs of 20 steps using 128 × 128 patches, batch size 4 and a learning rate of 0.00005. A-class annotations supplied contour supervision. Model-file hashes in model_config.json identify the inference checkpoint.

Inference applies Gaussian background subtraction, percentile normalization and 1.75-fold digital rescaling. The LD-specific processing refines boundaries, recovers candidates supported by raw fluorescence and handles unresolved clusters. It reports projected two-dimensional signal and morphology. The validated scope is the tested 8-bit 2D CLSM exports at 0.12025 µm/px. Shape metrics are exploratory. The four additional BODIPY GT fields are a retrospective comparison. The OA data demonstrate use with a second dye in the same sampling setup.
