import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.optimize import linear_sum_assignment


class IgnoreAwareMask2FormerLoss(nn.Module):
    """
    Hungarian matching + classification, BCE and Dice losses.

    Supports:
      - 11 semantic classes, including class 0 = person
      - ignore index 255
      - auxiliary decoder supervision

    Ignored pixels are excluded from matching and mask losses.
    """

    def __init__(self, config):
        super().__init__()

        self.num_classes = config.num_labels
        assert self.num_classes == 11

        self.class_weight = float(config.class_weight)
        self.mask_weight = float(config.mask_weight)
        self.dice_weight = float(config.dice_weight)

        weights = torch.ones(self.num_classes + 1)
        weights[-1] = float(config.no_object_weight)

        self.register_buffer("class_weights", weights)

    def _stage_loss(self, class_logits, mask_logits, batch):
        class_logits = class_logits.float()
        mask_logits = mask_logits.float()

        batch_size, num_queries, h, w = mask_logits.shape

        total_loss = class_logits.sum() * 0.0
        valid_images = 0

        for b in range(batch_size):
            labels = batch["class_labels"][b].to(
                class_logits.device
            )

            if labels.numel() == 0:
                continue

            if labels.min() < 0 or labels.max() >= self.num_classes:
                raise ValueError("Invalid class ID")

            valid = batch["valid_masks"][b].to(
                class_logits.device
            )

            # Fraction of valid pixels in each output cell.
            weight = F.interpolate(
                valid[None, None].float(),
                size=(h, w),
                mode="area"
            )[0, 0].flatten()

            if not weight.any():
                continue

            weight_sum = weight.sum().clamp_min(1.0)

            # Preserve small classes through area downsampling.
            gt = batch["mask_labels"][b].to(
                class_logits.device
            )

            gt = F.interpolate(
                gt[None].float(),
                size=(h, w),
                mode="area"
            )[0].flatten(1)

            gt = (
                gt / weight.clamp_min(1e-6)[None, :]
            ).clamp(0.0, 1.0)

            cls = class_logits[b]
            pred = mask_logits[b].flatten(1)

            # Hungarian matching, excluding ignored regions.
            with torch.no_grad():
                class_cost = -cls.softmax(-1)[:, labels]

                positive_cost = (
                    F.softplus(pred) * weight
                ).sum(-1, keepdim=True)

                overlap = (pred * weight) @ gt.T

                bce_cost = (
                    positive_cost - overlap
                ) / weight_sum

                probs = pred.sigmoid() * weight

                intersection = probs @ gt.T

                denominator = (
                    probs.sum(-1, keepdim=True)
                    + (gt * weight).sum(-1)[None, :]
                )

                dice_cost = 1.0 - (
                    (2.0 * intersection + 1.0)
                    / (denominator + 1.0)
                )

                cost = (
                    class_cost
                    + self.mask_weight * bce_cost
                    + self.dice_weight * dice_cost
                )

                cost = torch.nan_to_num(
                    cost,
                    nan=1e6,
                    posinf=1e6,
                    neginf=-1e6
                )

                src_idx, tgt_idx = linear_sum_assignment(
                    cost.cpu().numpy()
                )

            src_idx = torch.as_tensor(
                src_idx, dtype=torch.long, device=cls.device
            )

            tgt_idx = torch.as_tensor(
                tgt_idx, dtype=torch.long, device=cls.device
            )

            # Unmatched queries become the no-object class.
            class_targets = torch.full(
                (num_queries,),
                self.num_classes,
                dtype=torch.long,
                device=cls.device
            )

            class_targets[src_idx] = labels[tgt_idx]

            loss_cls = F.cross_entropy(
                cls,
                class_targets,
                weight=self.class_weights
            )

            matched_pred = pred[src_idx]
            matched_gt = gt[tgt_idx]

            loss_bce = F.binary_cross_entropy_with_logits(
                matched_pred,
                matched_gt,
                reduction="none"
            )

            loss_bce = (
                (loss_bce * weight).sum(-1) / weight_sum
            ).mean()

            probabilities = matched_pred.sigmoid()

            numerator = (
                2.0
                * (probabilities * matched_gt * weight).sum(-1)
                + 1.0
            )

            denominator = (
                ((probabilities + matched_gt) * weight).sum(-1)
                + 1.0
            )

            loss_dice = (
                1.0 - numerator / denominator
            ).mean()

            total_loss = total_loss + (
                self.class_weight * loss_cls
                + self.mask_weight * loss_bce
                + self.dice_weight * loss_dice
            )

            valid_images += 1

        return total_loss / max(1, valid_images)

    def forward(self, outputs, batch):
        loss = self._stage_loss(
            outputs.class_queries_logits,
            outputs.masks_queries_logits,
            batch
        )

        for aux in (outputs.auxiliary_logits or []):
            loss = loss + self._stage_loss(
                aux["class_queries_logits"],
                aux["masks_queries_logits"],
                batch
            )

        return loss


@torch.no_grad()
def mask2former_semantic_scores(outputs, size):
    """
    Convert Mask2Former query outputs into semantic scores.

    Returns [B, 11, H, W].
    """

    class_probs = (
        outputs.class_queries_logits
        .float()
        .softmax(-1)[..., :-1]
    )

    mask_probs = (
        outputs.masks_queries_logits
        .float()
        .sigmoid()
    )

    scores = torch.einsum(
        "bqc,bqhw->bchw",
        class_probs,
        mask_probs
    )

    return F.interpolate(
        scores,
        size=size,
        mode="bilinear",
        align_corners=False
    )
