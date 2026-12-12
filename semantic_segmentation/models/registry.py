import json
from pathlib import Path

from transformers import SegformerForSemanticSegmentation

PROJECT_ROOT = Path("/scratch/user/nitaishah/UAVSemanticSegmentation")

MODEL_REGISTRY = {
    "segformer_b0": {
        "checkpoint": "/scratch/user/nitaishah/UAVSemanticSegmentation/pretrained/segformer_b0",
        "architecture": "segformer",
    },
    "segformer_b2": {
        "checkpoint": "nvidia/segformer-b2-finetuned-ade-512-512",
        "architecture": "segformer",
    },
}


def build_model(
    model_name="segformer_b0",
    pretrained=True,
):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: {list(MODEL_REGISTRY)}"
        )

    taxonomy_path = PROJECT_ROOT / "configs/taxonomy/v1.json"

    with taxonomy_path.open() as f:
        taxonomy = json.load(f)

    classes = taxonomy["classes"]
    num_classes = taxonomy["num_classes"]

    assert num_classes == 11
    assert [c["id"] for c in classes] == list(range(num_classes))

    id2label = {c["id"]: c["name"] for c in classes}
    label2id = {c["name"]: c["id"] for c in classes}

    config = MODEL_REGISTRY[model_name]

    if config["architecture"] == "segformer":
        model = SegformerForSemanticSegmentation.from_pretrained(
            config["checkpoint"],
            num_labels=num_classes,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )

        model.config.semantic_loss_ignore_index = taxonomy["ignore_index"]

    else:
        raise NotImplementedError(
            f"Architecture not implemented: {config['architecture']}"
        )

    return model
