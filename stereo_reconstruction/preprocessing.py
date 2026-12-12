"""Match the existing SegFormer full-image 640x384 ImageNet normalization."""
import numpy as np
import torch
from PIL import Image

INPUT_W, INPUT_H = 640, 384
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


def preprocess(image: Image.Image):
    w, h = image.size
    scale = min(INPUT_W / w, INPUT_H / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    scaled = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left = (INPUT_W - new_w) // 2
    top = (INPUT_H - new_h) // 2
    canvas = Image.new("RGB", (INPUT_W, INPUT_H), (0, 0, 0))
    canvas.paste(scaled, (left, top))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor, (left, top, new_w, new_h)


def display_size(image: Image.Image, max_side: int):
    scale = min(1.0, max_side / max(image.size))
    return tuple(max(1, round(d * scale)) for d in image.size)
