import torch

from training.mask2former_ops import IgnoreAwareMask2FormerLoss


class IgnoreAwareEomtLoss(IgnoreAwareMask2FormerLoss):
    """
    Reuse existing Hungarian matching, BCE, Dice,
    classification, and ignore-aware mask weighting.

    Supports EoMT's intermediate and final predictions.
    """

    def __init__(self, config):
        super().__init__(config)
        self.num_stages = config.num_blocks + 1

    def forward(self, outputs, batch, stages=None):
        if stages is None:
            # Retain support for our original final-only tests.
            return self._stage_loss(
                outputs.class_queries_logits,
                outputs.masks_queries_logits,
                batch,
            )

        if len(stages) != self.num_stages:
            raise ValueError(
                f"Expected {self.num_stages} prediction stages, "
                f"received {len(stages)}"
            )

        losses = [
            self._stage_loss(class_logits, mask_logits, batch)
            for class_logits, mask_logits in stages
        ]

        return torch.stack(losses).sum()
