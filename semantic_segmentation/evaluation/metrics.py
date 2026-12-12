import torch
import torch.nn.functional as F


class SegmentationMetrics:
    def __init__(self, num_classes=11, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.confusion = torch.zeros(
            (self.num_classes, self.num_classes),
            dtype=torch.int64
        )

    @torch.no_grad()
    def update(self, predictions, targets):
        # Accept either model logits [B,C,h,w]
        # or predicted class IDs [B,H,W].
        if predictions.ndim == 4:
            predictions = F.interpolate(
                predictions.float(),
                size=targets.shape[-2:],
                mode="bilinear",
                align_corners=False
            ).argmax(dim=1)

        if predictions.shape != targets.shape:
            raise ValueError("Prediction/target shape mismatch")

        predictions = predictions.reshape(-1).long()
        targets = targets.reshape(-1).long()

        valid = targets != self.ignore_index

        predictions = predictions[valid]
        targets = targets[valid]

        if targets.numel() == 0:
            return

        if (
            targets.min() < 0
            or targets.max() >= self.num_classes
            or predictions.min() < 0
            or predictions.max() >= self.num_classes
        ):
            raise ValueError("Class ID outside valid range")

        indices = targets * self.num_classes + predictions

        counts = torch.bincount(
            indices,
            minlength=self.num_classes ** 2
        )

        self.confusion += counts.reshape(
            self.num_classes, self.num_classes
        ).cpu()

    def compute(self):
        cm = self.confusion.double()

        tp = cm.diag()
        support = cm.sum(dim=1)
        predicted = cm.sum(dim=0)
        union = support + predicted - tp

        # Explicit policy:
        # mIoU averages classes with GT support > 0.
        present = support > 0

        iou = torch.full(
            (self.num_classes,),
            float("nan"),
            dtype=torch.float64
        )

        iou[present] = tp[present] / union[present]

        total = cm.sum()

        return {
            "pixel_accuracy": (
                (tp.sum() / total).item()
                if total > 0 else None
            ),
            "miou": (
                iou[present].mean().item()
                if present.any() else None
            ),
            "per_class_iou": [
                x if x == x else None
                for x in iou.tolist()
            ],
            "class_support": support.long().tolist(),
            "confusion_matrix": self.confusion.tolist(),
            "evaluated_pixels": int(total.item()),
            "evaluated_classes": int(present.sum().item())
        }
