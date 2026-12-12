#!/usr/bin/env python3
"""SegFormer-B0 inference for one image or a directory of RGB images, on Mac MPS or CPU."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from model import CLASS_NAMES, load_trained_model, select_device
from preprocessing import preprocess, display_size
from visualize import save_legend, save_visuals

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def get_images(path: Path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input path not found: {path}")
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)


def predict_one(model, device, source: Image.Image, max_side: int):
    tensor, (left, top, new_w, new_h) = preprocess(source)
    tensor = tensor.to(device)
    vis_w, vis_h = display_size(source, max_side)

    with torch.inference_mode():
        # FP32 on MPS avoids CUDA-only assumptions / mixed-precision incompatibilities.
        logits = model(pixel_values=tensor).logits
        logits = F.interpolate(logits.float(), size=(384, 640), mode="bilinear", align_corners=False)
        logits = logits[:, :, top:top+new_h, left:left+new_w]
        logits = F.interpolate(logits, size=(vis_h, vis_w), mode="bilinear", align_corners=False)
        mask = logits.argmax(dim=1).squeeze(0).to("cpu", dtype=torch.uint8).numpy()
    view = source.resize((vis_w, vis_h), Image.Resampling.BILINEAR)
    return view, mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default=str(ROOT / "inputs"), help="Image file or RGB image directory")
    p.add_argument("--output", default=None, help="Output directory, default outputs/YYYYMMDD_HHMMSS")
    p.add_argument("--weights", default=str(ROOT / "weights"), help="Folder with best.pt and config.json")
    p.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    p.add_argument("--max-output-side", type=int, default=1600, help="Limit displayed output dimensions for memory")
    args = p.parse_args()

    if args.max_output_side < 200:
        p.error("--max-output-side must be >= 200")
    inputs = Path(args.input).expanduser().resolve()
    paths = get_images(inputs)
    if not paths:
        p.error(f"No RGB images found in {inputs}. Put PNG/JPG files in inputs/ first")
    outputs = Path(args.output).expanduser().resolve() if args.output else ROOT / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    outputs.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device)
    print(f"PyTorch: {torch.__version__} | Device: {device} | Images: {len(paths)}", flush=True)
    model, epoch = load_trained_model(Path(args.weights).expanduser(), device)
    print(f"Loaded SegFormer-B0 checkpoint (epoch {epoch}, 11 classes)", flush=True)
    save_legend(outputs)

    records = []
    for n, path in enumerate(paths, 1):
        try:
            with Image.open(path) as file:
                src = ImageOps.exif_transpose(file).convert("RGB")
            view, labels = predict_one(model, device, src, args.max_output_side)
            relative = Path(path.name) if inputs.is_file() else path.relative_to(inputs)
            prefix = (outputs / relative.parent / relative.stem)
            prefix.parent.mkdir(parents=True, exist_ok=True)
            save_visuals(view, labels, prefix)
            values, counts = np.unique(labels, return_counts=True)
            proportions = {CLASS_NAMES[int(k)]: round(float(v / labels.size), 4) for k,v in zip(values, counts)}
            records.append({"image": str(path), "prefix": str(prefix), "class_fractions": proportions})
            print(f"[{n}/{len(paths)}] {path.name} -> {prefix.name}_comparison.jpg", flush=True)
        except Exception as exc:
            print(f"ERROR processing {path}: {exc}", flush=True)
            raise
    (outputs / "summary.json").write_text(json.dumps({"checkpoint_epoch": epoch, "device": str(device), "images": records}, indent=2))
    print(f"\nINFERENCE COMPLETED | Results: {outputs}", flush=True)


if __name__ == "__main__":
    main()
