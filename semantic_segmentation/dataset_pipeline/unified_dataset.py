import io
import json
import os
import tarfile
from collections import OrderedDict
from pathlib import Path

from PIL import Image

from dataset_pipeline.mappings.remap import remap_mask


DATA_ROOT = Path("/scratch/user/nitaishah/SemanticDrone")
MANIFEST_ROOT = DATA_ROOT / "unified/v1/manifests"

DATASETS = ("seeandsay", "tugraz", "messi", "uavidpp")


class UnifiedSegmentationDataset:
    """
    Architecture-independent dataset loader.

    Without a transform, returns PIL RGB images and
    PIL L-mode unified semantic masks (IDs 0-10, 255).

    A transform must accept (image, mask) and return
    (image, mask). It may produce PyTorch tensors.
    """

    def __init__(
        self,
        split="train",
        datasets=DATASETS,
        transform=None,
        max_open_archives=3,
        pre_remap_size=None,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")

        if isinstance(datasets, str):
            datasets = [datasets]

        self.split = split
        self.transform = transform
        self.samples = []
        self._tar_handles = OrderedDict()
        self._pid = None
        self.max_open_archives = max_open_archives
        self.pre_remap_size = pre_remap_size

        if pre_remap_size is not None:
            assert len(pre_remap_size) == 2
            assert all(x > 0 for x in pre_remap_size)

        if max_open_archives < 1:
            raise ValueError("max_open_archives must be >= 1")

        for dataset in datasets:
            if dataset not in DATASETS:
                raise ValueError(f"Unknown dataset: {dataset}")

            manifest_path = MANIFEST_ROOT / f"{dataset}.json"

            with manifest_path.open() as f:
                manifest = json.load(f)

            for item in manifest[split]:
                self.samples.append((dataset, item))

        if not self.samples:
            raise ValueError("Dataset contains no samples")

    def __len__(self):
        return len(self.samples)

    def _close_archives(self):
        for handle in self._tar_handles.values():
            handle.close()
        self._tar_handles.clear()

    def _get_tar(self, path):
        pid = os.getpid()

        # Avoid sharing inherited TAR handles across workers.
        if self._pid != pid:
            self._close_archives()
            self._pid = pid

        path = str(path)

        if path in self._tar_handles:
            self._tar_handles.move_to_end(path)
            return self._tar_handles[path]

        if len(self._tar_handles) >= self.max_open_archives:
            _, old_handle = self._tar_handles.popitem(last=False)
            old_handle.close()

        handle = tarfile.open(path, "r")
        self._tar_handles[path] = handle
        return handle

    def _load_pair(self, dataset, sample):
        if dataset == "seeandsay":
            tar = self._get_tar(DATA_ROOT / sample["archive"])

            image_member = tar.extractfile(sample["image"])
            mask_member = tar.extractfile(sample["mask"])

            if image_member is None or mask_member is None:
                raise FileNotFoundError("Missing See&Say TAR member")

            with image_member, mask_member:
                image_bytes = image_member.read()
                mask_bytes = mask_member.read()

            with Image.open(io.BytesIO(image_bytes)) as im:
                image = im.convert("RGB")

            with Image.open(io.BytesIO(mask_bytes)) as im:
                mask = im.copy()

        else:
            with Image.open(DATA_ROOT / sample["image"]) as im:
                image = im.convert("RGB")

            with Image.open(DATA_ROOT / sample["mask"]) as im:
                mask = im.copy()

        return image, mask

    def __getitem__(self, index):
        dataset, sample = self.samples[index]

        image, native_mask = self._load_pair(dataset, sample)

        if image.size != native_mask.size:
            raise ValueError(
                f"{dataset}: RGB/mask dimension mismatch: "
                f"{image.size} vs {native_mask.size}"
            )

        # Optional early resize to reduce high-resolution processing.
        # Preserve aspect ratio and discrete native label values.
        if self.pre_remap_size is not None:
            target_w, target_h = self.pre_remap_size
            w, h = image.size

            scale = min(target_w / w, target_h / h)
            new_size = (
                max(1, min(target_w, round(w * scale))),
                max(1, min(target_h, round(h * scale)))
            )

            if new_size != image.size:
                image = image.resize(new_size, Image.BILINEAR)
                native_mask = native_mask.resize(
                    new_size, Image.NEAREST
                )

        unified_ids = remap_mask(native_mask, dataset)
        mask = Image.fromarray(unified_ids)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return {
            "image": image,
            "mask": mask,
            "dataset": dataset,
            "sample_id": sample.get(
                "sample_id", sample["image"]
            ),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_tar_handles"] = OrderedDict()
        state["_pid"] = None
        return state

    def __del__(self):
        if hasattr(self, "_tar_handles"):
            self._close_archives()
