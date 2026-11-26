"""Run the manuscript's fixed LD-StarDist model."""
import argparse
import csv
import hashlib
import json
from math import ceil, pi
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from skimage.measure import perimeter_crofton, regionprops
from skimage.segmentation import find_boundaries

from .clusters import cluster_envelope, split_clusters
from .instances import add_supported_instances, growth_context, refine
from .preprocessing import normalize_percentile, subtract_gaussian_background

ROOT = Path(__file__).resolve().parents[1]


def read_plane(path, preset, config):
    with tifffile.TiffFile(path) as tiff:
        if len(tiff.series) != 1:
            raise ValueError(f"Expected one TIFF series in {path}")
        series = tiff.series[0]
        array = series.asarray()
        size = tuple(config["input"]["size_px"])
        if series.axes in ("YXS", "YXC") and array.shape == (*size, 3):
            channel = "BODIPY_RGB_channel" if preset == "bodipy" else "OA_LD540_RGB_channel"
            array = array[..., config["input"][channel]]
        elif series.axes != "YX" or array.shape != size:
            raise ValueError(f"Expected a single 1024 × 1024 YX or RGB image in {path}")
    if array.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit export in {path}")
    return array


def load_model(root, config):
    import tensorflow as tf
    from stardist.models import StarDist2D

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("Use a CUDA GPU and the documented TensorFlow environment.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    model_dir = root / "models" / "ld_stardist"
    for filename, expected in config["weights_sha256"].items():
        if hashlib.file_digest((model_dir / filename).open("rb"), "sha256").hexdigest() != expected:
            raise ValueError(f"Model checksum mismatch: {filename}")
    predictor = StarDist2D(None, name=model_dir.name, basedir=str(model_dir.parent))
    predictor.load_weights("weights_last.h5")
    return predictor


def infer(raw, model, cfg, oa_crop=False):
    signal = raw.astype(np.float32)
    exclude = np.zeros(raw.shape, bool)
    if oa_crop:
        x0, y0, x1, y1 = cfg["input"]["OA_artifact_box_xyxy"]
        exclude[y0:y1, x0:x1] = True
        signal[exclude] = np.median(raw[y0-48:y0, x0:x1])
    pre = cfg["input"]
    prepared = normalize_percentile(
        subtract_gaussian_background(signal, pre["background_sigma_native_px"]),
        *pre["normalize_percentiles"],
    )
    inference = cfg["native_inference"]
    scale = inference["scale"]
    tiles = ceil(raw.shape[0] * scale / 896)
    (proposals, _), (prob, dist) = model.predict_instances(
        prepared, axes="YX", normalizer=None, scale=scale, n_tiles=(tiles, tiles),
        prob_thresh=inference["probability"], nms_thresh=inference["nms"],
        sparse=False, return_predict=True, show_tile_progress=False, verbose=False,
    )
    lower, _ = model._instances_from_prediction(
        raw.shape, prob, dist, prob_thresh=cfg["low_probability"],
        nms_thresh=inference["nms"], scale={"X":scale, "Y":scale},
    )
    boundary = cfg["boundary_refinement"]

    def refine_labels(labels):
        if not np.any(labels):
            return labels
        return refine(labels, growth_context(labels, signal),
                      boundary["maximum_growth_native_px"], boundary["core_percentile_fraction"])

    labels, _ = add_supported_instances(signal, refine_labels(proposals), refine_labels(lower), cfg)
    if oa_crop:
        invalid = np.unique(labels[exclude])
        labels[np.isin(labels, invalid[invalid > 0])] = 0
    cluster = cluster_envelope(signal, labels, cfg["clusters"], cfg["input"]["native_pixel_um"])
    cluster &= ~exclude
    union = (labels > 0) | cluster
    masks, residual, _, edge, _, count_labels, centers = split_clusters(signal, labels, cluster, union)
    classes = np.where(residual, 3, np.where(np.isin(masks, edge), 2, np.where(masks > 0, 1, 0))).astype(np.uint8)
    assert np.array_equal(classes > 0, union)
    return masks, classes, centers, count_labels


def save_outputs(folder, raw, masks, classes, centers, count_labels, pixel_um):
    folder.mkdir(parents=True, exist_ok=False)
    for name, values in (("closed_instances", masks.astype(np.uint16)), ("area_classes", classes)):
        tifffile.imwrite(folder / f"{name}.tif", values, imagej=True, compression="zlib",
                         resolution=(1/pixel_um, 1/pixel_um), metadata={"axes":"YX","unit":"um"})
    with (folder / "center_only.tsv").open("w", newline="") as fp:
        writer = csv.writer(fp, delimiter="\t")
        writer.writerow(["label", "x_px", "y_px"])
        writer.writerows((count_labels[y,x], x, y) for y,x in centers)
    with (folder / "object_measurements.tsv").open("w", newline="") as fp:
        writer = csv.writer(fp, delimiter="\t")
        writer.writerow(["label","x_um","y_um","area_um2","equivalent_diameter_um",
                         "circularity","eccentricity","raw_mean_DN"])
        for region in regionprops(masks, intensity_image=raw):
            y, x = region.centroid
            perimeter = perimeter_crofton(region.image)
            circularity = 4*pi*region.area/perimeter**2 if perimeter else float("nan")
            writer.writerow([region.label,x*pixel_um,y*pixel_um,region.area*pixel_um**2,
                             2*pixel_um*np.sqrt(region.area/pi),circularity,
                             region.eccentricity,region.intensity_mean])
    rgb = np.repeat(raw[...,None],3,axis=-1)
    rgb[find_boundaries(masks, mode="inner")] = (58,230,218)
    rgb[find_boundaries(classes==3, mode="inner")] = (255,154,46)
    for y,x in centers:
        for dy,dx in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
            if 0<=y+dy<raw.shape[0] and 0<=x+dx<raw.shape[1]:
                rgb[y+dy,x+dx]=(248,98,207)
    Image.fromarray(rgb).save(folder/"overlay.png")
    n_closed = np.count_nonzero(np.unique(masks))
    summary = dict(localizable_count=int(n_closed+len(centers)), closed_count=int(n_closed),
                   center_only_count=len(centers), signal_area_um2=float(np.count_nonzero(classes)*pixel_um**2),
                   unresolved_area_um2=float(np.count_nonzero(classes==3)*pixel_um**2))
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preset", choices=("bodipy","oa-ld540"), required=True)
    parser.add_argument("--pixel-size-um", type=float, required=True)
    parser.add_argument("--oa-study-artifact-mask", action="store_true",
                        help="Apply the artifact exclusion established for the nine manuscript OA TIFFs.")
    args=parser.parse_args()
    config=json.loads((ROOT/"model_config.json").read_text())
    pixel_um=config["input"]["native_pixel_um"]
    if not np.isclose(args.pixel_size_um,pixel_um,rtol=0,atol=1e-9):
        parser.error(f"The validated model requires {pixel_um} µm/px.")
    if args.oa_study_artifact_mask and args.preset!="oa-ld540":
        parser.error("The OA study artifact mask requires the oa-ld540 preset.")
    if args.input.is_dir():
        images=sorted(p for p in args.input.iterdir() if p.suffix.lower() in (".tif",".tiff"))
    else:
        images=[args.input] if args.input.is_file() else []
    if not images:
        parser.error("No input TIFFs found.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    model=load_model(ROOT,config)
    for path in images:
        raw=read_plane(path,args.preset,config)
        prediction=infer(raw,model,config,args.oa_study_artifact_mask)
        save_outputs(args.output/path.stem,raw,*prediction,pixel_um)


if __name__=="__main__":
    main()
