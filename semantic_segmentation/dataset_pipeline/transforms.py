import random

import numpy as np
import torch

from PIL import Image, ImageEnhance, ImageOps


RESAMPLING = getattr(Image, "Resampling", Image)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SegmentationTransform:
    """
    Paired RGB-image and semantic-mask transforms.

    Input:
        image: PIL RGB
        mask: PIL L, unified IDs 0-10 or 255

    Output:
        image: torch.float32 [3, H, W]
        mask: torch.int64 [H, W]
    """

    def __init__(
        self,
        size=(640, 384),
        train=False,
        horizontal_flip_prob=0.5,
        brightness=0.1,
        contrast=0.1,
        image_pad=(124, 116, 104),
        ignore_index=255,
    ):
        self.width, self.height = size
        self.train = train
        self.horizontal_flip_prob = horizontal_flip_prob
        self.brightness = brightness
        self.contrast = contrast
        self.image_pad = image_pad
        self.ignore_index = ignore_index

        assert self.width > 0 and self.height > 0

    def __call__(self, image, mask):

        if image.size != mask.size:
            raise ValueError("RGB and mask dimensions differ")

        # Paired horizontal augmentation
        if self.train and random.random() < self.horizontal_flip_prob:
            image = ImageOps.mirror(image)
            mask = ImageOps.mirror(mask)

        # RGB-only photometric augmentation
        if self.train:
            if self.brightness > 0:
                factor = random.uniform(
                    1 - self.brightness,
                    1 + self.brightness
                )
                image = ImageEnhance.Brightness(image).enhance(factor)

            if self.contrast > 0:
                factor = random.uniform(
                    1 - self.contrast,
                    1 + self.contrast
                )
                image = ImageEnhance.Contrast(image).enhance(factor)

        # Preserve aspect ratio
        w, h = image.size

        scale = min(self.width / w, self.height / h)

        new_w = max(1, min(self.width, round(w * scale)))
        new_h = max(1, min(self.height, round(h * scale)))

        image = image.resize(
            (new_w, new_h),
            RESAMPLING.BILINEAR
        )

        mask = mask.resize(
            (new_w, new_h),
            RESAMPLING.NEAREST
        )

        # Center padding
        left = (self.width - new_w) // 2
        top = (self.height - new_h) // 2

        padded_image = Image.new(
            "RGB",
            (self.width, self.height),
            self.image_pad
        )

        padded_mask = Image.new(
            "L",
            (self.width, self.height),
            self.ignore_index
        )

        padded_image.paste(image, (left, top))
        padded_mask.paste(mask, (left, top))

        # Convert to tensors
        image_arr = np.asarray(
            padded_image, dtype=np.float32
        ).copy() / 255.0

        image_arr = image_arr.transpose(2, 0, 1)

        image_tensor = torch.from_numpy(image_arr)

        mean = torch.tensor(
            IMAGENET_MEAN, dtype=torch.float32
        ).view(3, 1, 1)

        std = torch.tensor(
            IMAGENET_STD, dtype=torch.float32
        ).view(3, 1, 1)

        image_tensor = (image_tensor - mean) / std

        mask_tensor = torch.from_numpy(
            np.array(padded_mask, dtype=np.int64)
        )

        return image_tensor, mask_tensor
