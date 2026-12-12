#!/usr/bin/env python3
"""EoMT-DINOv3 ViT-B inference on UAVStereo imagery.

Uses the best epoch-15 checkpoint and the existing 11-class taxonomy.

Preprocessing matches EoMT training:
- Preserve aspect ratio
- Center letterbox to 640x640
- RGB padding (124, 116, 104)
- ImageNet normalization

Outputs are separate from SegFormer and Mask2Former.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path("/scratch/user/nitaishah/UAVSemanticSegmentation")
DATA = Path("/scratch/user/nitaishah/UAVStereo/train/Eights")
OUT = ROOT / "outputs/eomt_dinov3_v1/uavstereo_inference"
CHECKPOINT = ROOT / "outputs/eomt_dinov3_v1/best.pt"

sys.path.insert(0, str(ROOT))

from models.eomt_dinov3 import build_eomt_dinov3
from training.mask2former_ops import mask2former_semantic_scores


CLASSES = [
    "person",
    "animal",
    "vehicle",
    "structure",
    "hard_surface",
    "soft_ground",
    "rough_ground",
    "tree_shrub",
    "water",
    "sky",
    "obstacle_object",
]

COLORS = np.array([
    [235, 70, 70],
    [246, 158, 66],
    [65, 155, 237],
    [146, 88, 184],
    [230, 203, 67],
    [176, 137, 87],
    [130, 110, 96],
    [54, 170, 91],
    [46, 185, 208],
    [118, 191, 242],
    [245, 96, 170],
], dtype=np.uint8)

MEAN = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)
STD = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)

INPUT_SIZE = 640
IMAGE_PAD = (124, 116, 104)


def preprocess(image):
    """Match the existing EoMT SegmentationTransform."""

    w, h = image.size

    scale = min(
        INPUT_SIZE / w,
        INPUT_SIZE / h,
    )

    nw = max(1, min(INPUT_SIZE, round(w * scale)))
    nh = max(1, min(INPUT_SIZE, round(h * scale)))

    resized = image.resize(
        (nw, nh),
        Image.Resampling.BILINEAR,
    )

    x0 = (INPUT_SIZE - nw) // 2
    y0 = (INPUT_SIZE - nh) // 2

    canvas = Image.new(
        "RGB",
        (INPUT_SIZE, INPUT_SIZE),
        IMAGE_PAD,
    )

    canvas.paste(resized, (x0, y0))

    x = np.asarray(
        canvas, dtype=np.float32
    ).copy() / 255.0

    x = (x - MEAN) / STD

    x = torch.from_numpy(
        x.transpose(2, 0, 1).copy()
    ).unsqueeze(0)

    return x, (x0, y0, nw, nh)


def load_model(device):
    """Load the exact trained EoMT model with strict weights."""

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["model_name"] == "eomt_dinov3_base"
    assert checkpoint["taxonomy_version"] == "v1"
    assert checkpoint["ignore_index"] == 255

    model = build_eomt_dinov3()

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    model = model.to(device).eval()

    epoch = checkpoint["epoch"] + 1

    print(
        f"Loaded EoMT-DINOv3 checkpoint: epoch {epoch}",
        flush=True,
    )

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )

    return model, epoch


@torch.inference_mode()
def predict(model, image, device):
    """Predict original-resolution 11-class semantic labels."""

    x, (x0, y0, nw, nh) = preprocess(image)

    x = x.to(device)

    use_amp = device.type == "cuda"

    amp_dtype = (
        torch.bfloat16
        if use_amp and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    with torch.autocast(
        device_type="cuda",
        dtype=amp_dtype,
        enabled=use_amp,
    ):
        outputs = model(pixel_values=x)

    if outputs.class_queries_logits.shape[-1] != 12:
        raise RuntimeError(
            "Expected 11 semantic classes + no-object"
        )

    # Reuse the exact semantic query decoder used in evaluation.
    scores = mask2former_semantic_scores(
        outputs,
        size=(INPUT_SIZE, INPUT_SIZE),
    )

    # Remove letterbox padding before resizing to original image.
    scores = scores[
        :,
        :,
        y0:y0 + nh,
        x0:x0 + nw,
    ]

    scores = F.interpolate(
        scores,
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )

    prediction = (
        scores.argmax(dim=1)[0]
        .cpu()
        .numpy()
        .astype(np.uint8)
    )

    return prediction


def save_outputs(image, mask, prefix):
    """Save class IDs, colored mask, overlay and comparison."""

    rgb = np.asarray(image)

    color = COLORS[mask]

    overlay = (
        rgb.astype(np.float32) * 0.55
        + color.astype(np.float32) * 0.45
    ).astype(np.uint8)

    Image.fromarray(mask).save(
        str(prefix) + "_mask_ids.png"
    )

    Image.fromarray(color).save(
        str(prefix) + "_mask_color.png"
    )

    Image.fromarray(overlay).save(
        str(prefix) + "_overlay.png"
    )

    w, h = image.size

    comparison = Image.new(
        "RGB",
        (3 * w, h + 36),
        (20, 20, 20),
    )

    images = [
        rgb,
        color,
        overlay,
    ]

    for i, arr in enumerate(images):
        comparison.paste(
            Image.fromarray(arr),
            (i * w, 36),
        )

    draw = ImageDraw.Draw(comparison)

    titles = [
        "Original RGB",
        "EoMT-DINOv3 Prediction",
        "Prediction Overlay",
    ]

    for i, title in enumerate(titles):
        draw.text(
            (i * w + 12, 11),
            title,
            fill="white",
        )

    comparison.save(
        str(prefix) + "_comparison.png"
    )


def save_legend():
    legend = Image.new(
        "RGB",
        (900, 150),
        "white",
    )

    draw = ImageDraw.Draw(legend)

    for i, name in enumerate(CLASSES):
        col = i % 4
        row = i // 4

        x = 15 + col * 220
        y = 15 + row * 45

        draw.rectangle(
            (x, y, x + 22, y + 22),
            fill=tuple(int(c) for c in COLORS[i]),
        )

        draw.text(
            (x + 30, y + 4),
            name,
            fill="black",
        )

    legend.save(OUT / "legend.png")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
    )

    parser.add_argument(
        "--sequences",
        nargs="+",
        default=[
            "ZM-Baseline-15",
            "ZM-Baseline-30",
        ],
    )

    parser.add_argument(
        "--images-per-sequence",
        type=int,
        default=6,
    )

    args = parser.parse_args()

    if args.images_per_sequence <= 0:
        parser.error(
            "--images-per-sequence must be positive"
        )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable")

    device = torch.device(args.device)

    print("Device:", device, flush=True)

    model, epoch = load_model(device)

    OUT.mkdir(parents=True, exist_ok=True)
    save_legend()

    count = 0

    for sequence in args.sequences:

        image_dir = DATA / sequence / "ImageLeft"

        files = sorted(
            image_dir.glob("*_L.png")
        )

        if not files:
            raise FileNotFoundError(image_dir)

        indices = np.linspace(
            0,
            len(files) - 1,
            num=min(
                args.images_per_sequence,
                len(files),
            ),
            dtype=int,
        )

        seq_out = OUT / sequence
        seq_out.mkdir(parents=True, exist_ok=True)

        for idx in indices:

            path = files[int(idx)]

            with Image.open(path) as img:
                image = img.convert("RGB")

            pred = predict(model, image, device)

            save_outputs(
                image,
                pred,
                seq_out / path.stem,
            )

            count += 1

            print(
                f"[{count}] EoMT-DINOv3 "
                f"{sequence}/{path.name} completed",
                flush=True,
            )

    run_info = {
        "model": "EoMT-DINOv3 ViT-B",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": epoch,
        "sequences": args.sequences,
        "images_per_sequence": args.images_per_sequence,
        "processed_images": count,
        "input_resolution": [640, 640],
        "preprocessing": (
            "Aspect-preserving centered letterbox; "
            "RGB pad (124,116,104); ImageNet normalization"
        ),
        "semantic_decoder": (
            "Class softmax excluding no-object "
            "times sigmoid mask probabilities"
        ),
        "note": (
            "Visual inference only; UAVStereo does not "
            "provide semantic ground-truth labels."
        ),
    }

    with (OUT / "run_info.json").open("w") as f:
        json.dump(run_info, f, indent=2)

    print(
        "EOMT UAVSTEREO INFERENCE COMPLETED",
        flush=True,
    )

    print("Output:", OUT, flush=True)


if __name__ == "__main__":
    main()
