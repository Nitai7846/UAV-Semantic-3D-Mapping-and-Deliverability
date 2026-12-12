import torch


NUM_CLASSES = 11
IGNORE_INDEX = 255


def semantic_to_mask2former(mask):
    """
    Convert a unified semantic mask [H, W] into:
      mask_labels:  [K, H, W], float32
      class_labels: [K], int64
      valid_mask:   [H, W], bool

    K = number of semantic classes present in the image.
    """

    if mask.ndim != 2:
        raise ValueError("Expected semantic mask [H, W]")

    mask = mask.long()
    valid_mask = mask != IGNORE_INDEX

    invalid = valid_mask & (
        (mask < 0) | (mask >= NUM_CLASSES)
    )

    if invalid.any():
        raise ValueError(
            f"Invalid semantic IDs: {torch.unique(mask[invalid]).tolist()}"
        )

    class_labels = torch.unique(mask[valid_mask])

    if class_labels.numel() > 0:
        mask_labels = torch.stack([
            (mask == class_id).float()
            for class_id in class_labels
        ])
    else:
        mask_labels = torch.zeros(
            (0, *mask.shape),
            dtype=torch.float32
        )

    return mask_labels, class_labels, valid_mask


def mask2former_collate(batch):
    """
    Convert batches from our existing UnifiedSegmentationDataset
    into Mask2Former-compatible targets.
    """

    images = torch.stack([
        sample["image"] for sample in batch
    ])

    semantic_masks = torch.stack([
        sample["mask"] for sample in batch
    ])

    mask_labels = []
    class_labels = []
    valid_masks = []

    for mask in semantic_masks:
        binary, labels, valid = semantic_to_mask2former(mask)

        mask_labels.append(binary)
        class_labels.append(labels)
        valid_masks.append(valid)

    return {
        "pixel_values": images,
        "mask_labels": mask_labels,
        "class_labels": class_labels,
        "valid_masks": torch.stack(valid_masks),
        "semantic_masks": semantic_masks,
        "dataset": [sample["dataset"] for sample in batch],
        "sample_id": [sample["sample_id"] for sample in batch],
    }
