#!/usr/bin/env python3
"""Fuse local SegFormer-B0 semantics with the existing UAVStereo StereoSGBM pipeline.

Place this file in Inference_Local/code/ beside model.py and preprocessing.py.
Requires: torch, transformers, pillow, numpy, opencv-python (no Open3D).
Uses stereo model's provisional camera values unless calibrated values are supplied.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from model import CLASS_NAMES, load_trained_model, select_device
from preprocessing import INPUT_H, INPUT_W, display_size, preprocess

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STEREO_DIR = Path("/Users/nitaishah/Desktop/UAV_Stereo/Sample_Images")

# Same 11-class visualization palette used in our SegFormer-B0 project.
CLASS_COLORS = np.asarray([
    (235, 70, 70), (246, 158, 66), (65, 155, 237),
    (146, 88, 184), (230, 203, 67), (176, 137, 87),
    (130, 110, 96), (54, 170, 91), (46, 185, 208),
    (118, 191, 242), (245, 96, 170),
], dtype=np.uint8)
assert len(CLASS_NAMES) == len(CLASS_COLORS) == 11


def read_stereo_pair(left_path: Path, right_path: Path):
    # Ignore EXIF orientation: stereo geometry must use the raw matching pixels.
    flag = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    left_bgr = cv2.imread(str(left_path), flag)
    right_bgr = cv2.imread(str(right_path), flag)
    if left_bgr is None:
        raise FileNotFoundError(f"Cannot read left image: {left_path}")
    if right_bgr is None:
        raise FileNotFoundError(f"Cannot read right image: {right_path}")
    if left_bgr.shape != right_bgr.shape:
        raise ValueError(f"Stereo sizes differ: {left_bgr.shape} vs {right_bgr.shape}")
    return left_bgr, right_bgr


def disparity_sgbm(left_bgr, right_bgr, min_disp=64, num_disp=224, block_size=5):
    if num_disp <= 0 or num_disp % 16 != 0:
        raise ValueError("--num-disp must be a positive multiple of 16")
    if block_size < 3 or block_size % 2 != 1:
        raise ValueError("--block-size must be odd and >= 3")
    height, width = left_bgr.shape[:2]
    if width <= min_disp + num_disp:
        raise ValueError("Image too narrow for the chosen disparity range")

    # Preserve the exact parameters from disparity_initial.py / disparity_to_depth.py.
    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * block_size**2,
        P2=32 * block_size**2,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    disparity = sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0

    valid = np.isfinite(disparity) & (disparity >= min_disp)
    # Match the conservative exclusion of the left search border in the existing scripts.
    valid[:, :min_disp + num_disp] = False
    return disparity, valid


@torch.inference_mode()
def semantic_full_image(model, device, rgb, max_side=1600):
    """Use existing SegFormer preprocessing; return class IDs on original left pixel grid."""
    height, width = rgb.shape[:2]
    img = Image.fromarray(rgb)
    tensor, (pad_x, pad_y, scaled_w, scaled_h) = preprocess(img)
    vis_w, vis_h = display_size(img, max_side)
    logits = model(pixel_values=tensor.to(device)).logits
    logits = F.interpolate(
        logits.float(), size=(INPUT_H, INPUT_W),
        mode="bilinear", align_corners=False,
    )
    logits = logits[:, :, pad_y:pad_y + scaled_h, pad_x:pad_x + scaled_w]
    # Cap dense logits for memory on 16-GB Macs; recover source coordinates below.
    logits = F.interpolate(
        logits, size=(vis_h, vis_w), mode="bilinear", align_corners=False
    )
    small_mask = logits.argmax(dim=1)[0].to("cpu", torch.uint8).numpy()
    if (vis_w, vis_h) == (width, height):
        return small_mask
    # Nearest neighbor preserves integer semantic IDs during pixel-grid alignment.
    return cv2.resize(small_mask, (width, height), interpolation=cv2.INTER_NEAREST)


def reproject_xyz(disparity, valid, fx, fy, cx, cy, baseline, step=2):
    """Return pixel locations and XYZ in the same units as the supplied baseline."""
    sampled_valid = valid.copy()
    sampled_valid[:] = False
    sampled_valid[::step, ::step] = valid[::step, ::step]
    y, x = np.nonzero(sampled_valid)
    if x.size == 0:
        raise RuntimeError("No valid stereo points; inspect disparity range/rectification")

    z = (fx * baseline / disparity[y, x]).astype(np.float32)
    X = ((x - cx) * z / fx).astype(np.float32)
    # Preserve original Open3D visualization convention: +Y upward.
    Y = (-(y - cy) * z / fy).astype(np.float32)
    xyz = np.column_stack([X, Y, z]).astype(np.float32)
    return x, y, xyz


def write_ply(path: Path, xyz: np.ndarray, colors: np.ndarray, labels: np.ndarray):
    """Binary PLY with XYZ + RGB + semantic class ID; Open3D is not required."""
    n = xyz.shape[0]
    if colors.shape != (n, 3) or labels.shape != (n,):
        raise ValueError("Point/color/label shapes do not match")
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("class_id", "u1"),
    ])
    records = np.empty(n, dtype=dtype)
    for i, name in enumerate(("x", "y", "z")):
        records[name] = xyz[:, i]
    for i, name in enumerate(("red", "green", "blue")):
        records[name] = colors[:, i]
    records["class_id"] = labels
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar class_id\nend_header\n"
    )
    with path.open("wb") as file:
        file.write(header.encode("ascii"))
        records.tofile(file)


def color_scale(values, valid, reverse=False):
    """Make a diagnostic color image, not a calibrated metric display."""
    finite = valid & np.isfinite(values)
    colored = np.zeros((*values.shape, 3), dtype=np.uint8)
    if np.any(finite):
        low, high = np.percentile(values[finite], (2, 98))
        if high <= low:
            high = low + 1.0
        normalized = np.clip((values - low) / (high - low), 0, 1)
        if reverse:
            normalized = 1.0 - normalized
        colormap = cv2.applyColorMap(
            (np.nan_to_num(normalized) * 255).astype(np.uint8),
            cv2.COLORMAP_TURBO,
        )
        colored[finite] = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)[finite]
    return colored


def save_preview(rgb, semantic, output_dir: Path):
    # Keep visual previews light even if original images are very large.
    height, width = rgb.shape[:2]
    scale = min(1.0, 960 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    view = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))
    ids = cv2.resize(semantic, size, interpolation=cv2.INTER_NEAREST)
    colors = CLASS_COLORS[ids]
    overlay = (0.55 * view + 0.45 * colors).astype(np.uint8)
    w, h = size
    panel = Image.new("RGB", (w * 3, h + 36), (20, 20, 20))
    drawing = ImageDraw.Draw(panel)
    for k, (title, arr) in enumerate(zip(
        ("Left RGB", "Semantic mask", "Overlay"),
        (view, colors, overlay),
    )):
        panel.paste(Image.fromarray(arr), (k * w, 36))
        drawing.text((k * w + 10, 10), title, fill="white")
    panel.save(output_dir / "comparison.jpg", quality=92)

    legend = Image.new("RGB", (850, 160), "white")
    pen = ImageDraw.Draw(legend)
    for i, name in enumerate(CLASS_NAMES):
        x = 15 + (i % 4) * 210
        y = 14 + (i // 4) * 48
        pen.rectangle((x, y, x + 23, y + 23), fill=tuple(map(int, CLASS_COLORS[i])))
        pen.text((x + 29, y + 4), name, fill="black")
    legend.save(output_dir / "legend.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, default=DEFAULT_STEREO_DIR / "0075_L.png")
    parser.add_argument("--right", type=Path, default=DEFAULT_STEREO_DIR / "0075_R.png")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--semantic-max-side", type=int, default=1600)
    parser.add_argument("--min-disp", type=int, default=64)
    parser.add_argument("--num-disp", type=int, default=224)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--step", type=int, default=2, help="3D point sampling stride")
    # These match disparity_to_depth.py exactly; they are NOT verified calibration.
    parser.add_argument("--f-mm", type=float, default=35.0)
    parser.add_argument("--sensor-width-mm", type=float, default=36.0)
    parser.add_argument("--fx", type=float, default=None, help="Override provisional fx in pixels")
    parser.add_argument("--fy", type=float, default=None, help="Override provisional fy in pixels")
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument("--baseline", type=float, default=15.0,
                        help="Provisional value; output XYZ uses these same baseline units")
    args = parser.parse_args()
    if args.step < 1 or args.semantic_max_side < 200 or args.baseline <= 0:
        parser.error("Step >= 1, semantic-max-side >= 200 and baseline > 0 required")

    out_dir = args.output or (
        ROOT / "outputs" / "semantic_stereo" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    left_bgr, right_bgr = read_stereo_pair(args.left, args.right)
    H, W = left_bgr.shape[:2]
    rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
    print(f"Stereo images: {W}x{H}", flush=True)

    device = select_device(args.device)
    model, epoch = load_trained_model(args.weights.expanduser(), device)
    print(f"SegFormer-B0 epoch {epoch}, device: {device}", flush=True)
    semantic = semantic_full_image(model, device, rgb, args.semantic_max_side)
    del model
    if semantic.shape != (H, W):
        raise RuntimeError("Semantic predictions not aligned with left-image pixels")
    print("Semantic prediction completed", flush=True)

    disparity, valid = disparity_sgbm(
        left_bgr, right_bgr, args.min_disp, args.num_disp, args.block_size
    )
    print(f"Valid disparity pixels: {int(valid.sum()):,}/{W*H:,}", flush=True)
    fx = args.fx if args.fx is not None else args.f_mm / args.sensor_width_mm * W
    fy = args.fy if args.fy is not None else fx
    cx = args.cx if args.cx is not None else W / 2
    cy = args.cy if args.cy is not None else H / 2
    if fx <= 0 or fy <= 0:
        raise ValueError("Camera focal lengths must be positive")

    depth = np.full((H, W), np.nan, dtype=np.float32)
    depth[valid] = fx * args.baseline / disparity[valid]
    x, y, xyz = reproject_xyz(
        disparity, valid, fx, fy, cx, cy, args.baseline, args.step
    )
    semantic_labels = semantic[y, x]
    rgb_colors = rgb[y, x]
    semantic_colors = CLASS_COLORS[semantic_labels]

    write_ply(out_dir / "points_rgb.ply", xyz, rgb_colors, semantic_labels)
    write_ply(out_dir / "points_semantic.ply", xyz, semantic_colors, semantic_labels)
    np.save(out_dir / "disparity.npy", disparity)
    np.save(out_dir / "depth_provisional.npy", depth)
    Image.fromarray(semantic).save(out_dir / "semantic_ids.png")
    Image.fromarray(CLASS_COLORS[semantic]).save(out_dir / "semantic_color.png")
    Image.fromarray((valid.astype(np.uint8) * 255)).save(out_dir / "valid_disparity.png")
    Image.fromarray(color_scale(disparity, valid)).save(out_dir / "disparity_vis.png")
    Image.fromarray(color_scale(depth, valid, reverse=True)).save(out_dir / "depth_vis.png")
    save_preview(rgb, semantic, out_dir)

    values, counts = np.unique(semantic_labels, return_counts=True)
    metadata = {
        "left_image": str(args.left), "right_image": str(args.right),
        "trained_checkpoint_epoch": epoch, "device": str(device),
        "input_image_size": [W, H], "valid_disparity_pixels": int(valid.sum()),
        "exported_3d_points": int(len(xyz)),
        "stereo_parameters": {
            "min_disp": args.min_disp, "num_disp": args.num_disp,
            "block_size": args.block_size, "point_sampling_step": args.step,
        },
        "camera_parameters": {
            "fx_px": fx, "fy_px": fy, "cx_px": cx, "cy_px": cy,
            "baseline": args.baseline, "calibration_status": "provisional",
            "xyz_units": "same as baseline (not independently verified as meters)",
        },
        "point_class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in zip(values, counts)},
        "notes": [
            "Stereo pair must already be rectified, as in the original scripts.",
            "Semantic labels are predicted from the left image and aligned to its pixel grid.",
            "No ground-truth disparity is needed for inference.",
        ],
    }
    (out_dir / "run_info.json").write_text(json.dumps(metadata, indent=2))
    print(f"Exported {len(xyz):,} semantic 3D points", flush=True)
    print(f"Outputs: {out_dir}", flush=True)
    print("SEMANTIC STEREO FUSION COMPLETED", flush=True)


if __name__ == "__main__":
    main()
