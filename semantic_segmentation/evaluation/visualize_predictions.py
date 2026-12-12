import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from matplotlib.patches import Patch
from torch.utils.data import DataLoader, Subset

ROOT = Path("/scratch/user/nitaishah/UAVSemanticSegmentation")
sys.path.insert(0, str(ROOT))

from models.registry import build_model
from training.train import make_loader


CLASSES = [
    "person", "animal", "vehicle", "structure",
    "hard_surface", "soft_ground", "rough_ground",
    "tree_shrub", "water", "sky", "obstacle_object"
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
    [245, 96, 170]
], dtype=np.uint8)

LUT = np.zeros((256, 3), dtype=np.uint8)
LUT[:11] = COLORS
LUT[255] = [55, 55, 55]

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

# (description, GT class, predicted class)
# -1: any incorrect prediction
# None: any prediction, prioritize GT class presence

TARGETS = {
    "seeandsay": [
        ("obstacle_to_person", 10, 0),
        ("structure_to_surface", 3, 4),
        ("trees_to_ground", 7, 5),
        ("missed_person", 0, -1),
    ],
    "tugraz": [
        ("missed_person", 0, -1),
        ("missed_obstacle", 10, -1),
        ("water", 8, None),
        ("general_errors", None, None),
    ],
    "messi": [
        ("missed_person", 0, -1),
        ("obstacle_to_surface", 10, 4),
        ("missed_structure", 3, -1),
        ("vegetation", 7, None),
    ],
    "uavidpp": [
        ("missed_person", 0, -1),
        ("missed_vehicle", 2, -1),
        ("vegetation", 7, None),
        ("general_errors", None, None),
    ]
}


def case_score(gt, pred, gt_class, pred_class):

    if gt_class is None:
        return int(((gt != pred) & (gt != 255)).sum())

    gt_mask = gt == gt_class

    if pred_class == -1:
        return int((gt_mask & (pred != gt)).sum())

    if pred_class is None:
        return int(gt_mask.sum())

    return int((gt_mask & (pred == pred_class)).sum())


def save_visualization(sample, dataset, focus, path):

    rgb = sample["rgb"]
    gt = sample["gt"]
    pred = sample["pred"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    images = [rgb, LUT[gt], LUT[pred]]

    titles = [
        "Original RGB",
        "Ground Truth",
        "SegFormer-B0 Prediction"
    ]

    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=14)
        ax.axis("off")

    legend = [
        Patch(facecolor=COLORS[i] / 255.0, label=name)
        for i, name in enumerate(CLASSES)
    ]

    legend.append(
        Patch(facecolor=LUT[255] / 255.0, label="ignore (GT)")
    )

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=6,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.03)
    )

    fig.suptitle(
        f"{dataset.upper()} | {focus} | {sample['id']}",
        fontsize=13
    )

    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        bottom=0.18,
        top=0.89,
        wspace=0.03
    )

    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    output = ROOT / "outputs/segformer_b0_v1/visualizations"
    output.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        ROOT / "outputs/segformer_b0_v1/best.pt",
        map_location="cpu",
        weights_only=False
    )

    model = build_model("segformer_b0")
    model.load_state_dict(checkpoint["model"])
    model = model.cuda().eval()

    print(
        "Loaded checkpoint epoch:",
        checkpoint["epoch"] + 1,
        flush=True
    )

    rng = random.Random(args.seed)
    summary = {}

    for dataset in TARGETS:

        loader_args = argparse.Namespace(
            width=640,
            height=384,
            batch_size=args.batch_size,
            workers=args.workers
        )

        base_loader = make_loader(
            "test", [dataset], loader_args, training=False
        )

        dataset_obj = base_loader.dataset

        indices = rng.sample(
            range(len(dataset_obj)),
            min(args.candidates, len(dataset_obj))
        )

        loader = DataLoader(
            Subset(dataset_obj, indices),
            batch_size=args.batch_size,
            num_workers=args.workers,
            shuffle=False,
            pin_memory=True
        )

        samples = []

        with torch.inference_mode():

            for batch in loader:

                images = batch["image"].cuda(
                    non_blocking=True
                )

                masks = batch["mask"]

                with torch.autocast(
                    "cuda", dtype=torch.bfloat16
                ):
                    logits = model(
                        pixel_values=images
                    ).logits

                predictions = F.interpolate(
                    logits.float(),
                    size=masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                ).argmax(dim=1).cpu()

                for j in range(images.shape[0]):

                    rgb = (
                        batch["image"][j]
                        .permute(1, 2, 0)
                        .numpy()
                    )

                    rgb = (
                        np.clip(rgb * STD + MEAN, 0, 1) * 255
                    ).astype(np.uint8)

                    samples.append({
                        "rgb": rgb,
                        "gt": masks[j].numpy().astype(np.uint8),
                        "pred": predictions[j].numpy().astype(np.uint8),
                        "id": str(batch["sample_id"][j])
                    })

        used = set()
        summary[dataset] = []

        for number, (focus, gt_class, pred_class) in enumerate(
            TARGETS[dataset], start=1
        ):

            ranked = sorted(
                [
                    (
                        case_score(
                            s["gt"], s["pred"],
                            gt_class, pred_class
                        ),
                        index
                    )
                    for index, s in enumerate(samples)
                    if index not in used
                ],
                reverse=True
            )

            if not ranked:
                break

            score, index = ranked[0]
            used.add(index)

            filename = f"{dataset}_{number:02d}.png"

            display_focus = (
                focus if score > 0
                else f"{focus} (no matching errors found)"
            )

            save_visualization(
                samples[index],
                dataset,
                display_focus,
                output / filename
            )

            summary[dataset].append({
                "file": filename,
                "focus": display_focus,
                "matching_pixels": score,
                "sample_id": samples[index]["id"]
            })

            print(
                filename,
                display_focus,
                "matching_pixels=", score,
                flush=True
            )

        print(
            f"{dataset}: processed {len(samples)} candidates",
            flush=True
        )

    (output / "selection.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("VISUALIZATIONS COMPLETED", flush=True)
    print("Output:", output, flush=True)


if __name__ == "__main__":
    main()
