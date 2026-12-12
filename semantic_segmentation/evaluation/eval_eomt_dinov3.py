import argparse
from pathlib import Path

import torch

from models.eomt_dinov3 import build_eomt_dinov3
from training.train import DATASETS, make_loader, save_json
from training.mask2former_ops import mask2former_semantic_scores
from evaluation.metrics import SegmentationMetrics


EXPECTED_TEST_COUNTS = {
    "seeandsay": 2666,
    "tugraz": 40,
    "messi": 350,
    "uavidpp": 150,
}


@torch.inference_mode()
def evaluate(model, loaders, device):
    model.eval()

    per_dataset = {}
    pooled = SegmentationMetrics(
        num_classes=11,
        ignore_index=255,
    )

    amp_dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    for name, loader in loaders.items():

        metrics = SegmentationMetrics(
            num_classes=11,
            ignore_index=255,
        )

        print(
            f"Evaluating {name}: {len(loader.dataset)} images",
            flush=True,
        )

        for batch_idx, batch in enumerate(loader):
            images = batch["image"].to(
                device, non_blocking=True
            )
            masks = batch["mask"]

            with torch.autocast("cuda", dtype=amp_dtype):
                outputs = model(pixel_values=images)

            scores = mask2former_semantic_scores(
                outputs,
                size=masks.shape[-2:],
            )

            metrics.update(scores.cpu(), masks)

            if (batch_idx + 1) % 200 == 0:
                print(
                    f"  {name}: batch {batch_idx + 1}/{len(loader)}",
                    flush=True,
                )

        result = metrics.compute()
        per_dataset[name] = result

        pooled.confusion += metrics.confusion

        print(
            f"{name}: mIoU={result['miou']:.4f}",
            flush=True,
        )

    values = [
        result["miou"]
        for result in per_dataset.values()
        if result["miou"] is not None
    ]

    return {
        "per_dataset": per_dataset,
        "dataset_macro_miou": (
            sum(values) / len(values) if values else None
        ),
        "pooled": pooled.compute(),
    }


def main(args):
    assert torch.cuda.is_available(), "GPU required"
    assert (args.width, args.height) == (640, 640)

    checkpoint_path = Path(args.checkpoint)
    assert checkpoint_path.is_file(), checkpoint_path

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["model_name"] == "eomt_dinov3_base"
    assert checkpoint["taxonomy_version"] == "v1"
    assert checkpoint["ignore_index"] == 255

    print("Checkpoint:", checkpoint_path, flush=True)
    print("Best epoch:", checkpoint["epoch"] + 1, flush=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    model = build_eomt_dinov3()
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.cuda().eval()

    loaders = {
        name: make_loader("test", [name], args)
        for name in DATASETS
    }

    for name, loader in loaders.items():
        expected = EXPECTED_TEST_COUNTS[name]
        actual = len(loader.dataset)

        assert actual == expected, (
            f"{name}: expected {expected}, got {actual}"
        )

    assert sum(
        len(loader.dataset) for loader in loaders.values()
    ) == 3206

    results = evaluate(
        model,
        loaders,
        torch.device("cuda"),
    )

    results["model_name"] = "eomt_dinov3_base"
    results["checkpoint"] = str(checkpoint_path)
    results["checkpoint_epoch"] = checkpoint["epoch"] + 1
    results["test_images"] = 3206
    results["input_resolution"] = [640, 640]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    save_json(results, output)

    print("\n===== FINAL FROZEN TEST RESULTS =====", flush=True)

    for name, result in results["per_dataset"].items():
        print(
            f"{name}: {100 * result['miou']:.2f}%",
            flush=True,
        )

    print(
        f"Dataset macro mIoU: "
        f"{100 * results['dataset_macro_miou']:.2f}%",
        flush=True,
    )

    print("Results saved:", output, flush=True)
    print("EOMT FROZEN TEST EVALUATION COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)

    parser.add_argument(
        "--checkpoint",
        default=(
            "/scratch/user/nitaishah/UAVSemanticSegmentation/"
            "outputs/eomt_dinov3_v1/best.pt"
        ),
    )

    parser.add_argument(
        "--output",
        default=(
            "/scratch/user/nitaishah/UAVSemanticSegmentation/"
            "outputs/eomt_dinov3_v1/test_metrics.json"
        ),
    )

    main(parser.parse_args())
