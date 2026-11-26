import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import h_maxima
from skimage.segmentation import watershed


def lobes(patch):
    distance=ndi.distance_transform_edt(np.pad(patch,1))[1:-1,1:-1]
    peaks=(distance>=2.6)&(distance==ndi.maximum_filter(distance,size=7))
    seed_count=ndi.label(peaks)[1]
    return int(seed_count),float(distance.max())


def foreground(raw):
    ref=max(1.,float(np.percentile(raw,99.9)))
    sm=ndi.gaussian_filter(raw.astype(np.float32),.65)
    core=sm>=.79*ref
    return ref,sm,core


ANGLES = np.arange(72) * (2 * np.pi / 72)


RADII = np.arange(.5, 28., .25)


EDGE_SETTINGS = {
    "support_sigma_px": .85, "distance_h_max_px": .8, "gray_h_max_8bit": 8.,
    "min_peak_radius_px": 1.9, "association_overlap": .50,
    "maximum_smoothing_for_seed_snap_px": 2.,
    "min_external_arc_fraction_geometry": .46, "min_contiguous_arc_degrees_geometry": 110,
    "min_external_arc_fraction_intensity": .37, "min_contiguous_arc_degrees_intensity": 90,
    "max_neck_ratio_geometry": .76, "max_neck_ratio_intensity": .85,
    "min_intensity_drop_gray_levels": 8., "min_intensity_drop_times_local_noise": 3.,
    "count_only_min_arc_fraction": .63, "count_only_min_contiguous_arc_deg": 175,
    "count_only_strong_arc_fraction": .73, "count_only_strong_arc_deg": 210,
    "count_only_min_drop": 6., "count_only_drop_noise_ratio": 2.,
    "count_only_min_seed_separation_px": 3.,
}


CONN = np.ones((3, 3), bool)


def q(value):
    return float(np.round(value, 5))


def longest_arc(flags):
    run = best = 0
    for flag in np.tile(flags, 2):
        run = run + 1 if flag else 0
        best = max(best, run)
    return min(best, len(flags)) * (360 / len(flags))


def component_peaks(image, tolerance, domain):
    peaks = h_maxima(image, tolerance) & domain
    regions = regionprops(ndi.label(peaks, CONN)[0])
    for region in regions:
        ys, xs = region.coords.T
        i = np.argmax(image[ys, xs])
        yield (int(ys[i]), int(xs[i]))


def ray_arc(signed, y, x, radius):
    yy = y + np.cos(ANGLES)[:, None] * RADII
    xx = x + np.sin(ANGLES)[:, None] * RADII
    samples = ndi.map_coordinates(signed, [yy, xx], order=1, mode="constant", cval=-1.)
    hit = samples <= 0
    ray = np.where(hit.any(axis=1), RADII[hit.argmax(axis=1)], np.inf)
    # The inner radius anchors the physical size. A farther wall can belong to the main mass.
    support = (ray >= radius * .65) & (ray <= radius * 1.46)
    return float(support.mean()), longest_arc(support)


def inspect_candidate(raw, smooth, dt, signed, domain, seed):
    y, x = seed["center"]
    radius = dt[y, x]
    yy, xx = np.ogrid[:domain.shape[0], :domain.shape[1]]
    dy, dx = yy-y, xx-x
    span = np.hypot(dy, dx)
    arc, contiguous = ray_arc(signed, y, x, radius)
    seed.update(radius_px=q(radius), visible_arc_fraction=q(arc), contiguous_arc_deg=q(contiguous))
    if arc < EDGE_SETTINGS["min_external_arc_fraction_intensity"] or contiguous < EDGE_SETTINGS["min_contiguous_arc_degrees_intensity"]:
        return "weak_external_arc", None

    # The second marker represents the connected remainder in a local window.
    window = domain & (span <= 2.4*radius + 1.)
    rest = window & ((span >= 1.65*radius + .65) | ((dt > 1.36*radius) & (span > radius)))
    if rest.sum() < 3:
        return "remainder_marker_missing", None
    markers = np.zeros(domain.shape, np.int32)
    markers[rest] = 2
    markers[y, x] = 1
    local_values = smooth[window]
    gray_span = max(float(np.percentile(local_values, 95)-np.percentile(local_values, 10)), 10.)
    elevation = -dt / radius - .38 * np.clip((smooth - smooth[y, x])/gray_span, -1., 1.)
    piece = watershed(elevation, markers=markers, mask=window) == 1
    area_px = piece.sum()
    area_ratio = area_px/(np.pi*radius**2)
    shared = piece & ndi.binary_dilation(domain & ~piece)
    iy, ix = np.where(shared)
    if len(ix) < 2 or not .45 <= area_ratio <= 1.65:
        return "partition_geometry_out_of_range", None
    endpoints = np.column_stack([iy, ix]).astype(float)
    neck_width = np.sqrt(((endpoints[:, None] - endpoints[None, :])**2).sum(axis=2).max()) + 1.
    neck_ratio = neck_width / (2. * np.sqrt(area_px / np.pi))
    peak = np.percentile(smooth[piece & (span <= max(1., .5*radius))], 90)
    drop = float(peak - np.median(smooth[shared]))
    residual = (raw-smooth)[window]
    noise = float(1.4826*np.median(np.abs(residual-np.median(residual))))
    intensity_pass = drop >= max(EDGE_SETTINGS["min_intensity_drop_gray_levels"],
                                EDGE_SETTINGS["min_intensity_drop_times_local_noise"]*noise)
    outside = piece & ndi.binary_dilation(~domain)
    seed.update(piece_px=int(area_px), neck_ratio=q(neck_ratio), intensity_drop=q(drop),
                local_noise=q(noise), exposed_boundary_pixels=int(outside.sum()))
    if outside.sum() < .8 * radius:
        return "no_exposed_boundary", None
    geometry_pass = (arc >= EDGE_SETTINGS["min_external_arc_fraction_geometry"] and
                     contiguous >= EDGE_SETTINGS["min_contiguous_arc_degrees_geometry"] and
                     neck_ratio <= EDGE_SETTINGS["max_neck_ratio_geometry"])
    if geometry_pass:
        seed["rank"] = 2 + arc + .1*int(intensity_pass) - .2*neck_ratio
        return "geometry_supported", piece
    if intensity_pass and neck_ratio <= EDGE_SETTINGS["max_neck_ratio_intensity"]:
        seed["rank"] = 1 + arc - .2*neck_ratio
        return "intensity_supported", piece
    return "weak_saddle_or_broad_connection", None


def candidate_seeds(dt, smooth, domain, loc, association):
    seeds = []
    minimum = EDGE_SETTINGS["min_peak_radius_px"]
    for region, center in association:
        iy, ix = center
        sy, sx = iy-loc[0].start, ix-loc[1].start
        local = np.s_[max(0, sy-2):sy+3, max(0, sx-2):sx+3]
        candidates = np.argwhere(dt[local] >= minimum)
        if not len(candidates):
            continue
        candidates += (local[0].start, local[1].start)
        distance = np.linalg.norm(candidates - [sy,sx], axis=1)
        close = distance <= EDGE_SETTINGS["maximum_smoothing_for_seed_snap_px"]
        if not close.any():
            continue
        candidates, distance = candidates[close], distance[close]
        best = np.argmax(dt[tuple(candidates.T)] - .30*distance)
        seeds.append({"source":"LD-StarDist", "source_label":int(region.label),
                      "center":tuple(int(i) for i in candidates[best])})
    for source, surface, height in (("distance_maximum", dt, EDGE_SETTINGS["distance_h_max_px"]),
                                    ("gray_maximum", smooth, EDGE_SETTINGS["gray_h_max_8bit"])):
        for y,x in component_peaks(surface, height, domain & (dt >= minimum)):
            if any(np.hypot(y-s["center"][0], x-s["center"][1]) < max(2.5, .65*dt[y,x]) for s in seeds):
                continue
            seeds.append({"source":source,"source_label":0,"center":(y,x)})
    return seeds


def split_clusters(raw, labels, cluster, union):
    groups, _ = ndi.label(cluster, CONN)
    info = regionprops(labels)
    associated = {}
    for p in info:
        iy, ix = (int(v+.5) for v in p.centroid)
        gid = groups[iy, ix]
        if not gid:
            continue
        yy,xx = p.coords.T
        if (groups[yy,xx] == gid).mean() >= EDGE_SETTINGS["association_overlap"]:
            associated.setdefault(gid, []).append((p, (iy,ix)))
    linked = [r.label for assoc in associated.values() for r, _ in assoc]
    result = np.where(np.isin(labels, linked), 0, labels).astype(np.int32)
    next_id = int(labels.max())
    audit, recovered_ids = [], []
    for gid, box in enumerate(ndi.find_objects(groups), 1):
        loc = tuple(slice(max(0, s.start-5), min(raw.shape[i],s.stop+5)) for i, s in enumerate(box))
        occupied = result[loc]
        domain = (groups[loc] == gid) & (occupied == 0)
        if not domain.any():
            continue
        dt = ndi.distance_transform_edt(domain)
        signed = dt - ndi.distance_transform_edt(~domain)
        smooth = ndi.gaussian_filter(raw[loc].astype(np.float32), EDGE_SETTINGS["support_sigma_px"])
        seeds = candidate_seeds(dt, smooth, domain, loc, associated.get(gid, []))
        candidates = []
        for seed in seeds:
            outcome, piece = inspect_candidate(raw[loc], smooth, dt, signed, domain, seed)
            y, x = seed.pop("center")
            seed.update(cluster=gid, seed_y=y + loc[0].start, seed_x=x + loc[1].start,
                        reason=outcome, status="unresolved", output_label=0)
            audit.append(seed)
            if piece is not None:
                candidates.append((seed, piece, (y,x)))
        for seed, piece, center in sorted(candidates,key=lambda c:(-c[0]["rank"], -bool(c[0]["source_label"]))):
            # Competing candidates are rejected as a whole rather than amputating any contour.
            if np.any(occupied[piece] > 0):
                seed["reason"] = "competing_partition"
                continue
            next_id += 1
            occupied[piece] = next_id
            recovered_ids.append(next_id)
            seed.update(status="resolved_edge", output_label=next_id)
    # A long observed arc can support the center while the contact line stays unresolved.
    centers = []
    result_for_counts = result.copy()
    for seed in sorted(audit,key=lambda row: -row.get("visible_arc_fraction",0.)):
        if seed["status"] == "resolved_edge" or not seed["source_label"]:
            continue
        arc, degrees = seed.get("visible_arc_fraction",0.), seed.get("contiguous_arc_deg",0.)
        weak_saddle = seed.get("intensity_drop",0.) >= max(
            EDGE_SETTINGS["count_only_min_drop"], EDGE_SETTINGS["count_only_drop_noise_ratio"]*seed.get("local_noise",0.))
        clear_arc = arc >= EDGE_SETTINGS["count_only_strong_arc_fraction"] and degrees >= EDGE_SETTINGS["count_only_strong_arc_deg"]
        if arc < EDGE_SETTINGS["count_only_min_arc_fraction"] or degrees < EDGE_SETTINGS["count_only_min_contiguous_arc_deg"]:
            continue
        if not (weak_saddle or clear_arc):
            continue
        y,x = seed["seed_y"],seed["seed_x"]
        if result_for_counts[y,x] or any(np.hypot(y-c[0],x-c[1]) < EDGE_SETTINGS["count_only_min_seed_separation_px"] for c in centers):
            continue
        next_id += 1
        result_for_counts[y,x] = next_id
        centers.append((y,x))
        seed.update(status="center_only",reason="visible_arc_supports_center",output_label=next_id)
    residual = union & (result == 0)
    assert np.array_equal((result>0)|residual,union)
    assert not np.any((result>0)&residual)
    assert np.all(result[~np.isin(labels,linked) & (labels>0)] == labels[~np.isin(labels,linked) & (labels>0)])
    return result, residual, audit, recovered_ids, linked, result_for_counts, centers


def cluster_envelope(raw, instances, settings, pixel_um):
    reference, smoothed, core = foreground(raw)
    components, _ = ndi.label(smoothed >= settings["level"] * reference, CONN)
    chosen = []
    pixel_area = pixel_um ** 2
    for obj in regionprops(components):
        if obj.area * pixel_area < settings["min_area_um2"]:
            continue
        y, x = obj.coords.T
        if core[y, x].mean() < settings["min_high_share"]:
            continue
        missing = np.count_nonzero(instances[y, x] == 0)
        if missing * pixel_area < .45 or missing / obj.area < settings["min_missing_fraction"]:
            continue
        y0, x0, y1, x1 = obj.bbox
        peaks, _ = lobes(components[y0:y1, x0:x1] == obj.label)
        shape_ok = (obj.solidity <= settings["max_solidity"] and peaks >= 2) or (
            obj.solidity <= .94 and obj.eccentricity >= .87 and peaks >= 3)
        if not shape_ok:
            continue
        margin = max(8, int(np.ceil(np.sqrt(obj.area / np.pi))))
        window = np.s_[max(y0-margin, 0):y1+margin, max(x0-margin, 0):x1+margin]
        band = smoothed[window][components[window] != obj.label]
        background = float(np.median(band)) if band.size else 0.
        noise = 1.4826 * float(np.median(np.abs(band - background))) if band.size else 0.
        contrast = float(np.median(smoothed[y, x])) - background
        if contrast / reference >= .27 and contrast / max(2., noise) >= 4:
            chosen.append(obj.label)
    return np.isin(components, chosen)
