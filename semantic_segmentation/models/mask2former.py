import json
from pathlib import Path

from transformers import Mask2FormerForUniversalSegmentation

PROJECT = Path("/scratch/user/nitaishah/UAVSemanticSegmentation")
PRETRAINED = PROJECT / "pretrained/mask2former_swin_s"


def build_mask2former():
    taxonomy = json.loads(
        (PROJECT / "configs/taxonomy/v1.json").read_text()
    )

    classes = taxonomy["classes"]

    id2label = {
        int(c["id"]): c["name"]
        for c in classes
    }

    label2id = {
        name: idx
        for idx, name in id2label.items()
    }

    assert sorted(id2label) == list(range(11))
    assert taxonomy["ignore_index"] == 255

    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        str(PRETRAINED),
        num_labels=11,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
        local_files_only=True,
    )

    return model
