"""Fixed V1 visualization palette shared with FASTER inference."""
import numpy as np
from PIL import Image, ImageDraw
from model import CLASS_NAMES

COLORS = np.asarray([
    (235, 70, 70), (246, 158, 66), (65, 155, 237),
    (146, 88, 184), (230, 203, 67), (176, 137, 87),
    (130, 110, 96), (54, 170, 91), (46, 185, 208),
    (118, 191, 242), (245, 96, 170),
], dtype=np.uint8)


def save_legend(output_dir):
    legend = Image.new("RGB", (880, 160), "white")
    d = ImageDraw.Draw(legend)
    for i, name in enumerate(CLASS_NAMES):
        x, y = 14 + (i % 4) * 218, 14 + (i // 4) * 46
        d.rectangle((x, y, x + 23, y + 23), fill=tuple(int(v) for v in COLORS[i]))
        d.text((x + 31, y + 5), f"{i}: {name}", fill="black")
    legend.save(output_dir / "legend.png")


def save_visuals(image: Image.Image, labels: np.ndarray, prefix):
    rgb = np.asarray(image, dtype=np.uint8)
    colored = COLORS[labels]
    overlay = np.clip(rgb.astype(np.float32) * 0.55 + colored.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)

    Image.fromarray(labels, mode="L").save(str(prefix) + "_mask_ids.png")
    Image.fromarray(colored, mode="RGB").save(str(prefix) + "_mask_color.png")
    Image.fromarray(overlay, mode="RGB").save(str(prefix) + "_overlay.png")

    w, h = image.size
    gap, header = 5, 34
    sheet = Image.new("RGB", (3*w + 2*gap, h + header), (26, 26, 26))
    draw = ImageDraw.Draw(sheet)
    for i, (arr, name) in enumerate(zip((rgb, colored, overlay),
                                          ("Original RGB", "11-class prediction", "Overlay"))):
        x = i * (w + gap)
        sheet.paste(Image.fromarray(arr), (x, header))
        draw.text((x + 8, 10), name, fill="white")
    sheet.save(str(prefix) + "_comparison.jpg", quality=90)
