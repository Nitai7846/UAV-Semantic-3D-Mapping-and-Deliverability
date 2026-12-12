#!/usr/bin/env python3
"""Phase 1: Find semantic, approximately planar surface patches in an existing
SegFormer-B0 + StereoSGBM fusion run. Does NOT run SegFormer or recompute stereo.

Run from Inference_Local/:
    python code/landing_zone_phase1.py --image-id 0101

Dependencies: numpy, opencv-python. Input runs created by semantic_stereo_fusion.py.
Outputs are *candidate planar patches*, NOT validated/flight-safe landing zones.
Stereo XYZ / roughness use provisional baseline units, not verified meters.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = (
    "person", "animal", "vehicle", "structure", "hard_surface",
    "soft_ground", "rough_ground", "tree_shrub", "water", "sky",
    "obstacle_object",
)
SURFACE_CLASSES = (4, 5)  # Keep rough_ground excluded in Phase 1
# Distinct, CloudCompare-friendly region colors; not safety ratings.
REGION_COLORS = np.array([
    [50, 205, 105], [65, 155, 250], [245, 160, 50], [195, 80, 220],
    [0, 205, 215], [255, 95, 120], [235, 215, 75], [115, 200, 80],
    [245, 120, 210], [100, 195, 245], [225, 145, 95], [175, 140, 255],
], dtype=np.uint8)


def find_run(root: Path, image_id: str) -> Path:
    if not root.is_dir():
        raise FileNotFoundError(f"No fusion runs found at {root}")
    matched = []
    for info in root.glob("*/run_info.json"):
        try:
            data = json.loads(info.read_text())
            if Path(data["left_image"]).stem == f"{image_id}_L":
                matched.append(info.parent)
        except (ValueError, KeyError, TypeError, OSError):
            continue
    if not matched:
        raise FileNotFoundError(
            f"No completed fusion run for pair {image_id} in {root}. "
            "Run semantic_stereo_fusion.py for that pair first."
        )
    return max(matched, key=lambda p: (p.stat().st_mtime, p.name))


def recover_points(run: Path, info: dict):
    """Reproduce the EXACT sampling/order and XYZ conventions of fusion script."""
    disparity = np.load(run / "disparity.npy", allow_pickle=False)
    semantic = cv2.imread(str(run / "semantic_ids.png"), cv2.IMREAD_UNCHANGED)
    if semantic is None or semantic.ndim != 2:
        raise ValueError("semantic_ids.png must be a single-channel class-ID image")
    if disparity.ndim != 2 or disparity.shape != semantic.shape:
        raise ValueError("Disparity and semantic dimensions do not match")
    height, width = disparity.shape
    if list(info["input_image_size"]) != [width, height]:
        raise ValueError("run_info.json dimensions differ from saved maps")
    if np.any(semantic > 10):
        raise ValueError("Semantic IDs outside the frozen 0..10 taxonomy")
    stereo = info["stereo_parameters"]
    camera = info["camera_parameters"]
    step = int(stereo["point_sampling_step"])
    min_disp = int(stereo["min_disp"])
    num_disp = int(stereo["num_disp"])
    fx, fy = float(camera["fx_px"]), float(camera["fy_px"])
    cx, cy = float(camera["cx_px"]), float(camera["cy_px"])
    baseline = float(camera["baseline"])
    if step < 1 or fx <= 0 or fy <= 0 or baseline <= 0:
        raise ValueError("Invalid camera parameters or sampling stride")
    # Original code's conservative valid mask and sampled-pixel order.
    disp_s = disparity[::step, ::step]
    sem_s = semantic[::step, ::step]
    rr, cc = np.indices(disp_s.shape)
    yy, xx = rr * step, cc * step
    valid = np.isfinite(disp_s) & (disp_s >= min_disp)
    valid &= xx >= min_disp + num_disp
    vrows, vcols = np.nonzero(valid)  # row-major, same as np.nonzero in fusion
    px, py = xx[valid], yy[valid]
    d = disp_s[valid]
    z = (fx * baseline / d).astype(np.float32)
    xyz = np.column_stack((
        (px - cx) * z / fx,
        -(py - cy) * z / fy,
        z,
    )).astype(np.float32)
    class_ids = sem_s[valid].astype(np.uint8)
    expected = int(info["exported_3d_points"])
    if len(xyz) != expected:
        raise ValueError(
            f"Reconstructed {len(xyz):,} points but fusion exported {expected:,}. "
            "Check that the saved disparity, masks and run_info.json belong to one run."
        )
    xyz_grid = np.zeros((*disp_s.shape, 3), dtype=np.float32)
    xyz_grid[valid] = xyz
    return xyz, class_ids, vrows, vcols, valid, sem_s, xyz_grid, step, (height, width)


def local_pca_roughness(xyz_grid, neighborhood_valid, window: int, min_neighbors: int):
    """Local 3D PCA: sqrt(smallest covariance eigenvalue), in XYZ units.

    Neighborhoods live on the image sampling grid and only use points sharing
    the same semantic surface class. This estimates LOCAL non-planarity, not
    deviation from a single global fitted plane.
    """
    mask = neighborhood_valid.astype(np.float64)
    coords = xyz_grid.astype(np.float64) * mask[..., None]
    x, y, z = [coords[..., k] for k in range(3)]
    # Mean and second moments from valid neighboring points; sums, not averages.
    channels = np.stack([
        mask, x, y, z,
        x*x, x*y, x*z, y*y, y*z, z*z,
    ], axis=2).astype(np.float64)
    sums = cv2.boxFilter(
        channels, ddepth=-1, ksize=(window, window),
        normalize=False, borderType=cv2.BORDER_CONSTANT,
    )
    n = sums[..., 0]
    ok = neighborhood_valid & (n >= min_neighbors)
    out = np.full(mask.shape, np.nan, dtype=np.float32)
    if not np.any(ok):
        return out
    v = sums[ok]
    inv = 1.0 / np.maximum(v[:, 0], 1.0)
    avg = v[:, 1:4] * inv[:, None]
    cov = np.empty((v.shape[0], 3, 3), dtype=np.float64)
    cov[:, 0, 0] = v[:, 4]*inv - avg[:, 0]**2
    cov[:, 0, 1] = v[:, 5]*inv - avg[:, 0]*avg[:, 1]
    cov[:, 0, 2] = v[:, 6]*inv - avg[:, 0]*avg[:, 2]
    cov[:, 1, 1] = v[:, 7]*inv - avg[:, 1]**2
    cov[:, 1, 2] = v[:, 8]*inv - avg[:, 1]*avg[:, 2]
    cov[:, 2, 2] = v[:, 9]*inv - avg[:, 2]**2
    cov[:, 1, 0] = cov[:, 0, 1]
    cov[:, 2, 0] = cov[:, 0, 2]
    cov[:, 2, 1] = cov[:, 1, 2]
    out[ok] = np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[:, 0], 0)).astype(np.float32)
    return out


def fit_plane(points: np.ndarray):
    if len(points) < 3:
        raise ValueError("Need >= 3 points to fit a plane")
    center = points.mean(axis=0, dtype=np.float64)
    centered = points.astype(np.float64) - center
    cov = centered.T @ centered / max(1, len(points))
    _, eigenvectors = np.linalg.eigh(cov)
    normal = eigenvectors[:, 0]
    if normal[2] > 0:  # consistent facing-toward-camera convention
        normal = -normal
    offset = -float(np.dot(normal, center))
    return normal, offset, center


def ransac_plane(points, rng, threshold, iterations, max_samples, min_points):
    """Hypothesize on a bounded sample, then refine/evaluate all points."""
    if len(points) < min_points:
        return None
    n = len(points)
    choice = rng.choice(n, max_samples, replace=False) if n > max_samples else np.arange(n)
    sample = points[choice].astype(np.float64)
    best_mask = None
    best_count = 0
    best_err = np.inf
    for _ in range(iterations):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        magnitude = np.linalg.norm(normal)
        if magnitude < 1e-8:
            continue
        normal /= magnitude
        distances = np.abs((sample - a) @ normal)
        mask = distances <= threshold
        count = int(mask.sum())
        if count < min_points:
            continue
        err = float(np.mean(distances[mask]**2))
        if count > best_count or (count == best_count and err < best_err):
            best_count, best_err, best_mask = count, err, mask
    if best_mask is None:
        return None
    normal, offset, _ = fit_plane(sample[best_mask])
    all_inliers = np.abs(points @ normal + offset) <= threshold
    if int(all_inliers.sum()) < min_points:
        return None
    # One full-data refinement; do not claim the mask must be one connected region.
    normal, offset, _ = fit_plane(points[all_inliers])
    all_inliers = np.abs(points @ normal + offset) <= threshold
    return all_inliers if int(all_inliers.sum()) >= min_points else None


def plane_spans(points, normal):
    """Extents projected onto the fitted plane, not an inscribed safe footprint."""
    reference = np.array([1., 0., 0.]) if abs(normal[0]) < 0.8 else np.array([0., 1., 0.])
    u = np.cross(normal, reference)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    p1, p2 = points @ u, points @ v
    return float(np.ptp(p1)), float(np.ptp(p2))


def write_ply(path: Path, xyz, rgb, class_ids, region_ids, roughness):
    """PLY scalar fields class_id, region_id, local_roughness for CloudCompare."""
    n = xyz.shape[0]
    if not (rgb.shape == (n, 3) and class_ids.shape == (n,)
            and region_ids.shape == (n,) and roughness.shape == (n,)):
        raise ValueError("PLY property lengths differ")
    record = np.empty(n, dtype=np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("class_id", "u1"), ("region_id", "<i4"), ("local_roughness", "<f4"),
    ]))
    for k, field in enumerate(("x", "y", "z")):
        record[field] = xyz[:, k]
    for k, field in enumerate(("red", "green", "blue")):
        record[field] = rgb[:, k]
    record["class_id"] = class_ids
    record["region_id"] = region_ids
    record["local_roughness"] = roughness
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar class_id\nproperty int region_id\n"
        "property float local_roughness\nend_header\n"
    )
    with path.open("wb") as file:
        file.write(header.encode("ascii"))
        record.tofile(file)


def preview_overlay(info, region_map, output, rows):
    image = cv2.imread(str(info["left_image"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        print("Note: original left image unavailable; skipping overlay preview", flush=True)
        return
    h, w = image.shape[:2]
    labels = cv2.resize(region_map, (w, h), interpolation=cv2.INTER_NEAREST)
    bgr = image.copy()
    colors = np.zeros_like(bgr)
    for rec in rows:
        i = int(rec["region_id"])
        color = REGION_COLORS[(i - 1) % len(REGION_COLORS)]
        colors[labels == i] = color[::-1]
    hit = labels > 0
    bgr[hit] = (0.35 * bgr[hit] + 0.65 * colors[hit]).astype(np.uint8)
    max_side = 1400
    scale = min(1.0, max_side / max(w, h))
    size = (max(1, round(w*scale)), max(1, round(h*scale)))
    small = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    for rec in rows:
        center_u = int(float(rec["center_pixel_x"]) * scale)
        center_v = int(float(rec["center_pixel_y"]) * scale)
        color = (255, 255, 255)
        cv2.putText(small, str(rec["region_id"]), (center_u, center_v),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(small, str(rec["region_id"]), (center_u, center_v),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    cv2.imwrite(str(output), small)


def run_phase1(args):
    source = args.run if args.run is not None else find_run(
        ROOT / "outputs" / "semantic_stereo", args.image_id
    )
    source = source.expanduser().resolve()
    info = json.loads((source / "run_info.json").read_text())
    if args.run is not None and args.image_id and Path(info["left_image"]).stem != f"{args.image_id}_L":
        raise ValueError(f"Provided --run does not contain stereo pair {args.image_id}")
    xyz, classes, r, c, valid, semantic, xyz_grid, stride, (h, w) = recover_points(source, info)
    print(f"Input run: {source}", flush=True)
    print(f"Stereo pair: {Path(info['left_image']).stem}, {len(xyz):,} valid sampled 3D points", flush=True)
    print("Geometry units: provisional stereo baseline units (NOT calibrated meters)", flush=True)

    relative_threshold = float(args.ransac_threshold_ratio)
    median_z = float(np.median(xyz[:, 2]))
    threshold = float(args.ransac_threshold) if args.ransac_threshold is not None else median_z * relative_threshold
    if threshold <= 0:
        raise ValueError("RANSAC threshold must be > 0")
    print(f"RANSAC threshold: {threshold:.4f} baseline units "
          f"({100*threshold/median_z:.2f}% of median depth)", flush=True)
    rng = np.random.default_rng(args.seed)
    all_regions = np.zeros(len(xyz), dtype=np.int32)
    all_rough = np.full(len(xyz), np.nan, dtype=np.float32)
    region_grid = np.zeros(valid.shape, dtype=np.int32)
    rows = []
    current_id = 0

    for class_id in SURFACE_CLASSES:
        class_valid = valid & (semantic == class_id)
        print(f"Class {CLASS_NAMES[class_id]}: {int(class_valid.sum()):,} sampled 3D points", flush=True)
        if int(class_valid.sum()) < args.min_region_points:
            continue
        rough = local_pca_roughness(xyz_grid, class_valid, args.roughness_window, args.min_neighbors)
        points_in_class = np.flatnonzero(classes == class_id)
        all_rough[points_in_class] = rough[r[points_in_class], c[points_in_class]]

        # Semantic connected components include missing-depth pixels, preventing
        # disparity holes from falsely splitting one semantic surface.
        count, components, stats, _ = cv2.connectedComponentsWithStats(
            (semantic == class_id).astype(np.uint8), connectivity=8
        )
        # sorted by semantic area, largest first. Ignore background label 0.
        component_ids = sorted(range(1, count), key=lambda x: int(stats[x, cv2.CC_STAT_AREA]), reverse=True)
        idx_by_component = components[r, c]
        for cid in component_ids:
            if current_id >= args.max_regions:
                break
            candidates = np.flatnonzero((classes == class_id) & (idx_by_component == cid))
            if len(candidates) < args.min_region_points:
                continue
            remaining = candidates.copy()
            for _ in range(args.max_planes_per_component):
                if len(remaining) < args.min_region_points or current_id >= args.max_regions:
                    break
                plane_mask = ransac_plane(
                    xyz[remaining], rng, threshold, args.ransac_iterations,
                    args.ransac_max_points, args.min_region_points,
                )
                if plane_mask is None:
                    break
                plane_indices = remaining[plane_mask]
                remaining = remaining[~plane_mask]

                # A fitted plane can span disconnected areas. Keep only contiguous
                # 2D patches: do not merge distant parts of the same plane.
                inlier_image = np.zeros(valid.shape, dtype=np.uint8)
                inlier_image[r[plane_indices], c[plane_indices]] = 1
                patch_count, patch_labels, patch_stats, _ = cv2.connectedComponentsWithStats(
                    inlier_image, connectivity=8
                )
                for patch_id in range(1, patch_count):
                    if current_id >= args.max_regions:
                        break
                    if int(patch_stats[patch_id, cv2.CC_STAT_AREA]) < args.min_region_points:
                        continue
                    these = plane_indices[patch_labels[r[plane_indices], c[plane_indices]] == patch_id]
                    if len(these) < args.min_region_points:
                        continue
                    normal, offset, center = fit_plane(xyz[these])
                    distances = np.abs(xyz[these] @ normal + offset)
                    rms_res = float(np.sqrt(np.mean(distances**2)))
                    span_u, span_v = plane_spans(xyz[these], normal)
                    rv = all_rough[these]
                    rv = rv[np.isfinite(rv)]
                    rough_med = float(np.median(rv)) if len(rv) else math.nan
                    rough_p90 = float(np.percentile(rv, 90)) if len(rv) else math.nan
                    current_id += 1
                    all_regions[these] = current_id
                    region_grid[r[these], c[these]] = current_id
                    pix_x, pix_y = c[these]*stride, r[these]*stride
                    rows.append({
                        "region_id": current_id,
                        "semantic_class": CLASS_NAMES[class_id],
                        "point_count": int(len(these)),
                        "semantic_component_id": int(cid),
                        "component_sampled_points": int(len(candidates)),
                        "plane_inlier_fraction_in_component": round(len(these)/len(candidates), 6),
                        "center_pixel_x": round(float(pix_x.mean()), 2),
                        "center_pixel_y": round(float(pix_y.mean()), 2),
                        "bbox_left_px": int(pix_x.min()),
                        "bbox_top_px": int(pix_y.min()),
                        "bbox_right_px": int(pix_x.max()),
                        "bbox_bottom_px": int(pix_y.max()),
                        "centroid_x_units": round(float(center[0]), 5),
                        "centroid_y_units": round(float(center[1]), 5),
                        "centroid_z_units": round(float(center[2]), 5),
                        "normal_x": round(float(normal[0]), 7),
                        "normal_y": round(float(normal[1]), 7),
                        "normal_z": round(float(normal[2]), 7),
                        "plane_offset_units": round(float(offset), 5),
                        "plane_rms_residual_units": round(rms_res, 5),
                        "local_pca_roughness_median_units": round(rough_med, 5),
                        "local_pca_roughness_p90_units": round(rough_p90, 5),
                        "local_roughness_valid_points": int(len(rv)),
                        "planar_span_u_units": round(span_u, 4),
                        "planar_span_v_units": round(span_v, 4),
                        "ransac_threshold_units": round(threshold, 5),
                    })
                    print(f"  Region {current_id}: {CLASS_NAMES[class_id]}, "
                          f"{len(these):,} pts, plane RMS={rms_res:.3f}, "
                          f"local roughness median={rough_med:.3f}", flush=True)
        if current_id >= args.max_regions:
            print("Region limit reached; remaining patches not processed", flush=True)
            break

    output = args.output if args.output else source / "landing_phase1" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    bg_color = np.array([75, 75, 75], dtype=np.uint8)
    display_colors = np.repeat(bg_color[None], len(xyz), axis=0)
    for record in rows:
        region_id = int(record["region_id"])
        display_colors[all_regions == region_id] = REGION_COLORS[(region_id-1) % len(REGION_COLORS)]
    write_ply(output / "phase1_all_points.ply", xyz, display_colors, classes, all_regions, all_rough)
    selected = all_regions > 0
    write_ply(output / "phase1_planar_patches.ply", xyz[selected], display_colors[selected],
              classes[selected], all_regions[selected], all_rough[selected])
    with (output / "plane_regions.csv").open("w", newline="") as file:
        fields = [
            "region_id", "semantic_class", "point_count", "semantic_component_id",
            "component_sampled_points", "plane_inlier_fraction_in_component",
            "center_pixel_x", "center_pixel_y", "bbox_left_px", "bbox_top_px",
            "bbox_right_px", "bbox_bottom_px", "centroid_x_units", "centroid_y_units",
            "centroid_z_units", "normal_x", "normal_y", "normal_z",
            "plane_offset_units", "plane_rms_residual_units",
            "local_pca_roughness_median_units", "local_pca_roughness_p90_units",
            "local_roughness_valid_points", "planar_span_u_units", "planar_span_v_units",
            "ransac_threshold_units",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    # Semantic mask and geometry assignment share the sampled left-image grid.
    # Save a 16-bit label raster (region 0 = unassigned) for later region/obstacle work.
    image_regions = cv2.resize(region_grid.astype(np.float32), (w, h),
                               interpolation=cv2.INTER_NEAREST).astype(np.uint16)
    cv2.imwrite(str(output / "region_ids.png"), image_regions)
    preview_overlay(info, region_grid, output / "plane_regions_overlay.jpg", rows)
    summary = {
        "source_fusion_run": str(source),
        "left_image": info["left_image"],
        "surface_semantic_classes": [CLASS_NAMES[i] for i in SURFACE_CLASSES],
        "total_points": int(len(xyz)),
        "planar_patch_points": int(selected.sum()),
        "num_planar_patches": int(len(rows)),
        "ransac_threshold_units": threshold,
        "sampling_stride": stride,
        "local_roughness_method": "sqrt(minimum eigenvalue of local 3D covariance), semantic-class-matched neighbors",
        "roughness_window_sampled_pixels": args.roughness_window,
        "camera_units": "same as provisional baseline; do not assume meters",
        "gravity_reference_known": False,
        "physical_landing_clearance_checked": False,
        "safe_to_land_classification": "NOT COMPUTED",
        "notes": [
            "Colored regions are 2D-connected semantic planar patches, not verified landing zones.",
            "Normal directions are in camera/display XYZ; no gravity/slope classification is possible yet.",
            "Planar spans are not obstacle-free inscribed landing footprints.",
            "Local roughness depends on stereo sampling, depth noise and neighborhood/window size.",
        ],
    }
    (output / "phase1_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDetected {len(rows)} contiguous planar patches",
          f"covering {int(selected.sum()):,}/{len(xyz):,} points", flush=True)
    print(f"CloudCompare PLY: {output / 'phase1_planar_patches.ply'}", flush=True)
    print(f"Region report:    {output / 'plane_regions.csv'}", flush=True)
    print(f"Image overlay:    {output / 'plane_regions_overlay.jpg'}", flush=True)
    print("PHASE 1 COMPLETE — candidate planar patches only; not safe landing zones", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--image-id", default="0101", help="Find latest fusion run matching *_L.png")
    parser.add_argument("--run", type=Path, default=None, help="Use specific existing fusion output directory")
    parser.add_argument("--output", type=Path, default=None, help="New output directory (must not exist)")
    parser.add_argument("--min-region-points", type=int, default=120)
    parser.add_argument("--max-regions", type=int, default=40)
    parser.add_argument("--max-planes-per-component", type=int, default=3)
    parser.add_argument("--ransac-iterations", type=int, default=350)
    parser.add_argument("--ransac-max-points", type=int, default=8000)
    parser.add_argument("--ransac-threshold", type=float, default=None,
                        help="Absolute distance in PROVISIONAL baseline units")
    parser.add_argument("--ransac-threshold-ratio", type=float, default=0.01,
                        help="Auto threshold as fraction of median stereo depth")
    parser.add_argument("--roughness-window", type=int, default=7,
                        help="Odd-sized local neighborhood in sampled stereo grid")
    parser.add_argument("--min-neighbors", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.min_region_points < 3 or args.max_regions < 1 or
            args.max_planes_per_component < 1 or args.ransac_iterations < 1 or
            args.ransac_max_points < 3 or args.roughness_window < 3 or
            args.roughness_window % 2 != 1 or args.min_neighbors < 3 or
            args.ransac_threshold_ratio <= 0):
        parser.error("Invalid RANSAC/region parameters or roughness window; use --help")
    run_phase1(args)


if __name__ == "__main__":
    main()
