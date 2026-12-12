"""Restore the trained 11-class SegFormer-B0 from a local FASTER checkpoint.

No remote Hugging Face lookup, NVIDIA libraries, or original ADE20K weights needed.
"""
from pathlib import Path

import torch
from transformers import SegformerConfig, SegformerForSemanticSegmentation

CLASS_NAMES = (
    "person", "animal", "vehicle", "structure", "hard_surface",
    "soft_ground", "rough_ground", "tree_shrub", "water", "sky",
    "obstacle_object",
)


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable: try --device cpu; check Apple Silicon and PyTorch installation")
    return torch.device(requested)


def load_trained_model(weights_dir: Path, device: torch.device):
    checkpoint_path = weights_dir / "best.pt"
    config_path = weights_dir / "config.json"
    for p in (checkpoint_path, config_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}. First run: bash scripts/pull_weights.sh")

    # The ADE20K architecture config is needed to reconstruct the exact B0 network.
    # Replace its 150-class head with our frozen 11-class head, then restore ALL
    # parameters (including the trained classification head) from best.pt.
    config = SegformerConfig.from_json_file(str(config_path))
    config.id2label = dict(enumerate(CLASS_NAMES))
    config.label2id = {name: i for i, name in enumerate(CLASS_NAMES)}
    config.num_labels = len(CLASS_NAMES)
    config.semantic_loss_ignore_index = 255
    model = SegformerForSemanticSegmentation(config)

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {checkpoint_path} safely: {exc}. "
            "Make sure this is the trusted FASTER training checkpoint."
        ) from exc
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("Expected the full training checkpoint with a 'model' state dict")
    if checkpoint.get("model_name") != "segformer_b0":
        raise ValueError(f"Unexpected checkpoint model: {checkpoint.get('model_name')!r}")
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(device, dtype=torch.float32).eval()
    return model, int(checkpoint.get("epoch", -1)) + 1
