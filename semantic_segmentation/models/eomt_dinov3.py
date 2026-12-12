import json
from pathlib import Path

from transformers import EomtDinov3ForUniversalSegmentation

PROJECT = Path("/scratch/user/nitaishah/UAVSemanticSegmentation")
PRETRAINED = PROJECT / "pretrained/eomt_dinov3_base"



class EomtDinov3WithStages(EomtDinov3ForUniversalSegmentation):
    """Expose EoMT intermediate predictions for ignore-aware loss."""

    def start_stage_capture(self):
        if getattr(self, "_capture_stages", False):
            raise RuntimeError("Stage capture already active")
        self._stage_predictions = []
        self._capture_stages = True

    def predict(self, logits):
        mask_logits, class_logits = super().predict(logits)

        if getattr(self, "_capture_stages", False):
            self._stage_predictions.append(
                (class_logits, mask_logits)
            )

        return mask_logits, class_logits

    def take_stage_predictions(self):
        if not getattr(self, "_capture_stages", False):
            raise RuntimeError("Stage capture not active")

        stages = self._stage_predictions
        self._stage_predictions = []
        self._capture_stages = False

        expected = self.config.num_blocks + 1
        if len(stages) != expected:
            raise RuntimeError(
                f"Expected {expected} stages, got {len(stages)}"
            )

        return stages


def build_eomt_dinov3():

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

    model = EomtDinov3WithStages.from_pretrained(
        str(PRETRAINED),
        num_labels=11,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
        local_files_only=True,
    )

    assert model.config.num_labels == 11
    assert model.class_predictor.out_features == 12

    return model
