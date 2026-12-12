import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path("/scratch/user/nitaishah/UAVSemanticSegmentation")
sys.path.insert(0, str(ROOT))

from models.eomt_dinov3 import build_eomt_dinov3
from dataset_pipeline.unified_dataset import UnifiedSegmentationDataset
from dataset_pipeline.transforms import SegmentationTransform
from dataset_pipeline.mask2former_targets import mask2former_collate
from training.eomt_ops import IgnoreAwareEomtLoss
from training.mask2former_ops import mask2former_semantic_scores
from training.train import (
    DATASETS, make_loader, source_fingerprints,
    save_atomic, save_json, set_seed, vars_for_save,
)
from evaluation.metrics import SegmentationMetrics


def make_training_loader(args):
    dataset = UnifiedSegmentationDataset(
        split="train",
        datasets=DATASETS,
        transform=SegmentationTransform(
            size=(args.width, args.height),
            train=True,
        ),
        pre_remap_size=(args.width, args.height),
    )

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        collate_fn=mask2former_collate,
    )


def make_optimizer(model, args):
    backbone, other = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith(("embeddings.", "layers.", "layernorm.")):
            backbone.append(param)
        else:
            other.append(param)

    assert backbone and other, "Optimizer parameter groups are empty"

    return torch.optim.AdamW(
        [
            {"params": backbone, "lr": args.lr * args.backbone_lr_mult},
            {"params": other, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )


@torch.no_grad()
def validate(model, loaders, device, amp_dtype):
    model.eval()

    per_dataset = {}
    pooled = SegmentationMetrics(num_classes=11, ignore_index=255)

    for name, loader in loaders.items():
        metrics = SegmentationMetrics(
            num_classes=11, ignore_index=255
        )

        for batch in loader:
            images = batch["image"].to(
                device, non_blocking=True
            )
            masks = batch["mask"]

            with torch.autocast("cuda", dtype=amp_dtype):
                outputs = model(pixel_values=images)

            scores = mask2former_semantic_scores(
                outputs, size=masks.shape[-2:]
            )

            metrics.update(scores.cpu(), masks)

        result = metrics.compute()
        per_dataset[name] = result
        pooled.confusion += metrics.confusion

    scores = [
        r["miou"] for r in per_dataset.values()
        if r["miou"] is not None
    ]

    return {
        "per_dataset": per_dataset,
        "dataset_macro_miou": (
            sum(scores) / len(scores) if scores else None
        ),
        "pooled": pooled.compute(),
    }


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def run_config(args):
    config = vars_for_save(args)
    config.pop("resume", None)
    return config


def main(args):
    assert torch.cuda.is_available(), "CUDA GPU required"
    assert args.batch_size > 0 and args.accum > 0
    assert 0 <= args.warmup < 1

    set_seed(args.seed)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    amp_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    fingerprints = source_fingerprints()

    train_loader = make_training_loader(args)
    val_loaders = {
        name: make_loader("val", [name], args)
        for name in DATASETS
    }

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Training images:", len(train_loader.dataset), flush=True)
    print(
        "Validation images:",
        {k: len(v.dataset) for k, v in val_loaders.items()},
        flush=True,
    )
    print("Model: EoMT-DINOv3 ViT-B", flush=True)
    print("Precision:", amp_dtype, flush=True)
    print("Natural sampling: enabled", flush=True)

    model = build_eomt_dinov3().to(device)
    criterion = IgnoreAwareEomtLoss(
        model.config
    ).to(device)

    optimizer = make_optimizer(model, args)

    steps_per_epoch = math.ceil(
        len(train_loader) / args.accum
    )
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup)

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps

        progress = (
            (step - warmup_steps)
            / max(1, total_steps - warmup_steps)
        )

        return max(0.0, 1.0 - progress) ** args.poly_power

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda
    )

    scaler = torch.amp.GradScaler(
        "cuda", enabled=(amp_dtype == torch.float16)
    )

    start_epoch = 0
    best_miou = -1.0
    bad_epochs = 0
    history = []

    if args.resume:
        checkpoint = torch.load(
            args.resume,
            map_location="cpu",
            weights_only=False,
        )

        assert checkpoint["model_name"] == "eomt_dinov3_base"
        assert checkpoint["fingerprints"] == fingerprints
        saved_config = dict(checkpoint["config"])
        current_config = run_config(args)
        saved_config.pop("resume", None)
        current_config.pop("resume", None)
        assert saved_config == current_config, "Resume configuration mismatch"

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])

        start_epoch = checkpoint["epoch"] + 1
        best_miou = checkpoint["best_miou"]
        bad_epochs = checkpoint["bad_epochs"]
        history = checkpoint["history"]

        restore_rng(checkpoint["rng_state"])

        print(
            "Resuming from completed epoch:",
            start_epoch,
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        seen = 0
        num_batches = len(train_loader)

        for batch_idx, batch in enumerate(train_loader):
            images = batch["pixel_values"].to(
                device, non_blocking=True
            )

            all_ignored = not batch["valid_masks"].any().item()
            if all_ignored:
                print(
                    f"WARNING: All-ignored batch at epoch {epoch+1}, "
                    f"batch {batch_idx+1}, "
                    f"samples={list(zip(batch['dataset'], batch['sample_id']))}",
                    flush=True,
                )

            group_start = (
                batch_idx // args.accum
            ) * args.accum

            group_size = min(
                args.accum,
                num_batches - group_start,
            )

            model.start_stage_capture()
            with torch.autocast("cuda", dtype=amp_dtype):
                outputs = model(pixel_values=images)
            stages = model.take_stage_predictions()

            # Custom loss computes matching and mask losses
            # in FP32 while respecting ignored pixels.
            with torch.autocast("cuda", enabled=False):
                if all_ignored:
                    raw_loss = outputs.class_queries_logits.float().sum() * 0.0
                else:
                    raw_loss = criterion(outputs, batch, stages=stages)
                loss = raw_loss / group_size

            if not torch.isfinite(raw_loss).item():
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch+1}, "
                    f"batch {batch_idx+1}"
                )

            scaler.scale(loss).backward()

            running_loss += raw_loss.item() * images.size(0)
            seen += images.size(0)

            update = (
                (batch_idx + 1) % args.accum == 0
                or batch_idx + 1 == num_batches
            )

            if update:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                if not torch.isfinite(grad_norm).item():
                    raise FloatingPointError(
                        "Non-finite gradient norm"
                    )

                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if (batch_idx + 1) % 200 == 0:
                print(
                    f"Epoch {epoch+1}/{args.epochs} | "
                    f"Batch {batch_idx+1}/{num_batches} | "
                    f"Loss {running_loss/max(seen, 1):.4f}",
                    flush=True,
                )

        train_loss = running_loss / max(seen, 1)

        validation = validate(
            model, val_loaders, device, amp_dtype
        )

        score = validation["dataset_macro_miou"]

        if score is None:
            raise RuntimeError("No valid validation metric")

        improved = score > best_miou

        if improved:
            best_miou = score
            bad_epochs = 0
        else:
            bad_epochs += 1

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation": validation,
        }
        history.append(record)

        print(
            f"Epoch {epoch+1}/{args.epochs} "
            f"train_loss={train_loss:.4f} "
            f"macro_val_mIoU={score:.4f}",
            flush=True,
        )

        for name, result in validation["per_dataset"].items():
            print(
                f"  {name}: mIoU={result['miou']}",
                flush=True,
            )

        checkpoint = {
            "epoch": epoch,
            "model_name": "eomt_dinov3_base",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_miou": best_miou,
            "bad_epochs": bad_epochs,
            "history": history,
            "fingerprints": fingerprints,
            "config": run_config(args),
            "rng_state": capture_rng(),
            "taxonomy_version": "v1",
            "ignore_index": 255,
            "selection_metric": "dataset_macro_val_miou",
        }

        save_atomic(
            checkpoint, output_dir / "last.pt"
        )

        if improved:
            save_atomic(
                checkpoint, output_dir / "best.pt"
            )

        save_json(
            history, output_dir / "history.json"
        )

        if bad_epochs >= args.patience:
            print("Early stopping triggered", flush=True)
            break

    print("TRAINING PROCESS COMPLETED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--backbone-lr-mult", type=float, default=0.1
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.05
    )

    parser.add_argument(
        "--warmup", type=float, default=0.05
    )
    parser.add_argument(
        "--poly-power", type=float, default=1.0
    )
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--output",
        default=str(
            ROOT / "outputs/eomt_dinov3_v1"
        ),
    )
    parser.add_argument("--resume", default=None)

    main(parser.parse_args())
