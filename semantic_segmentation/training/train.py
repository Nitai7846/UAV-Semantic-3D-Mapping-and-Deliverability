import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path("/scratch/user/nitaishah/UAVSemanticSegmentation")
DATA_ROOT = Path("/scratch/user/nitaishah/SemanticDrone")
sys.path.insert(0, str(PROJECT))

from dataset_pipeline.unified_dataset import UnifiedSegmentationDataset
from dataset_pipeline.transforms import SegmentationTransform
from evaluation.metrics import SegmentationMetrics
from models.registry import build_model

DATASETS = ("seeandsay", "tugraz", "messi", "uavidpp")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def source_fingerprints():
    files = [PROJECT / "configs/taxonomy/v1.json"]
    for name in DATASETS:
        files.append(
            PROJECT / f"configs/taxonomy/mappings/{name}_v1.json"
        )
        files.append(
            DATA_ROOT / f"unified/v1/manifests/{name}.json"
        )
    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }


def save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_json(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def make_loader(split, datasets, args, training=False):
    transform = SegmentationTransform(
        size=(args.width, args.height),
        train=training,
    )
    dataset = UnifiedSegmentationDataset(
        split=split,
        datasets=datasets,
        transform=transform,
        pre_remap_size=(args.width, args.height),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    return loader


def make_optimizer(model, args):
    classifier = []
    remaining = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("decode_head.classifier."):
            classifier.append(param)
        else:
            remaining.append(param)

    assert classifier, "SegFormer classifier parameters not found"

    return torch.optim.AdamW(
        [
            {"params": remaining, "lr": args.lr},
            {
                "params": classifier,
                "lr": args.lr * args.classifier_lr_mult,
            },
        ],
        weight_decay=args.weight_decay,
    )


@torch.no_grad()
def evaluate(model, loaders, device, amp_dtype, args):
    model.eval()
    per_dataset = {}
    pooled = SegmentationMetrics(num_classes=11, ignore_index=255)

    for name, loader in loaders.items():
        metrics = SegmentationMetrics(
            num_classes=11, ignore_index=255
        )
        loss_sum = 0.0
        sample_count = 0

        for batch_idx, batch in enumerate(loader):
            if args.smoke and batch_idx >= 1:
                break

            images = batch["image"].to(
                device, non_blocking=True
            )
            masks = batch["mask"].to(
                device, non_blocking=True
            )

            with torch.autocast(
                device_type="cuda", dtype=amp_dtype
            ):
                output = model(
                    pixel_values=images, labels=masks
                )

            if torch.isfinite(output.loss):
                loss_sum += output.loss.item() * images.size(0)
                sample_count += images.size(0)

            metrics.update(output.logits, masks)

        result = metrics.compute()
        result["loss"] = (
            loss_sum / sample_count if sample_count else None
        )

        per_dataset[name] = result
        pooled.confusion += metrics.confusion

    valid_mious = [
        result["miou"]
        for result in per_dataset.values()
        if result["miou"] is not None
    ]

    return {
        "per_dataset": per_dataset,
        "dataset_macro_miou": (
            sum(valid_mious) / len(valid_mious)
            if valid_mious else None
        ),
        "pooled": pooled.compute(),
    }


def main(args):
    assert torch.cuda.is_available(), "GPU required"
    assert args.batch_size > 0 and args.accum > 0
    assert 0 <= args.warmup < 1

    args.output = Path(args.output)
    if args.smoke:
        args.output = args.output / "smoke"
        args.epochs = 1

    args.output.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cuda")
    amp_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    fingerprints = source_fingerprints()

    train_loader = make_loader(
        "train", DATASETS, args, training=True
    )
    val_loaders = {
        name: make_loader("val", [name], args)
        for name in DATASETS
    }

    print("GPU:", torch.cuda.get_device_name(0))
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", {
        name: len(loader.dataset)
        for name, loader in val_loaders.items()
    })
    print("Model:", args.model)
    print("Mixed precision:", amp_dtype)
    print("Natural sampling: enabled", flush=True)

    model = build_model(args.model).to(device)
    optimizer = make_optimizer(model, args)

    steps_per_epoch = math.ceil(
        len(train_loader) / args.accum
    )
    if args.smoke:
        steps_per_epoch = 1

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
            args.resume, map_location="cpu",
            weights_only=False
        )
        assert checkpoint["model_name"] == args.model
        assert checkpoint["fingerprints"] == fingerprints
        assert checkpoint["config"] == vars_for_save(args)

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])

        start_epoch = checkpoint["epoch"] + 1
        best_miou = checkpoint["best_miou"]
        bad_epochs = checkpoint["bad_epochs"]
        history = checkpoint["history"]

        print("Resumed from epoch:", start_epoch, flush=True)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        seen = 0
        num_batches = len(train_loader)

        if args.smoke:
            num_batches = min(2, num_batches)

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= num_batches:
                break

            images = batch["image"].to(
                device, non_blocking=True
            )
            masks = batch["mask"].to(
                device, non_blocking=True
            )

            if not (masks != 255).any().item():
                raise ValueError("Training batch entirely ignored")

            group_start = (
                batch_idx // args.accum
            ) * args.accum
            group_size = min(
                args.accum, num_batches - group_start
            )

            with torch.autocast(
                device_type="cuda", dtype=amp_dtype
            ):
                output = model(
                    pixel_values=images,
                    labels=masks,
                )
                raw_loss = output.loss
                loss = raw_loss / group_size

            if not torch.isfinite(raw_loss).item():
                raise FloatingPointError(
                    "Non-finite training loss"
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
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss = running_loss / max(seen, 1)

        validation = evaluate(
            model, val_loaders, device, amp_dtype, args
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
            flush=True
        )
        for name, result in validation["per_dataset"].items():
            print(
                f"  {name}: mIoU={result['miou']}",
                flush=True
            )

        checkpoint = {
            "epoch": epoch,
            "model_name": args.model,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_miou": best_miou,
            "bad_epochs": bad_epochs,
            "history": history,
            "fingerprints": fingerprints,
            "config": vars_for_save(args),
            "taxonomy_version": "v1",
            "ignore_index": 255,
            "selection_metric": "dataset_macro_val_miou",
        }

        save_atomic(
            checkpoint, args.output / "last.pt"
        )
        if improved:
            save_atomic(
                checkpoint, args.output / "best.pt"
            )

        save_json(
            history, args.output / "history.json"
        )

        if bad_epochs >= args.patience:
            print("Early stopping triggered", flush=True)
            break

    print("TRAINING PROCESS COMPLETED", flush=True)


def vars_for_save(args):
    return {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "resume"
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", default="segformer_b0"
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument(
        "--classifier-lr-mult", type=float, default=10.0
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.01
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
        default=str(PROJECT / "outputs/segformer_b0_v1")
    )
    parser.add_argument("--resume", default=None)
    parser.add_argument("--smoke", action="store_true")

    main(parser.parse_args())
