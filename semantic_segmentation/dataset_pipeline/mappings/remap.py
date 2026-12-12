import json
from pathlib import Path
from functools import lru_cache

import numpy as np


PROJECT = Path("/scratch/user/nitaishah/UAVSemanticSegmentation")
MAPPING_DIR = PROJECT / "configs/taxonomy/mappings"

IGNORE = 255
UNKNOWN = 254


@lru_cache(maxsize=4)
def load_mapping(dataset):
    path = MAPPING_DIR / f"{dataset}_v1.json"
    with open(path) as f:
        return json.load(f)


@lru_cache(maxsize=4)
def build_lut(dataset):
    config = load_mapping(dataset)
    encoding = config["encoding"]

    if encoding in ("integer", "indexed"):
        lut = np.full(256, UNKNOWN, dtype=np.uint8)

        for entry in config["entries"]:
            lut[entry["native"]] = entry["unified_id"]

    elif encoding == "rgb":
        lut = np.full(1 << 24, UNKNOWN, dtype=np.uint8)

        for entry in config["entries"]:
            r, g, b = entry["native"]
            key = (r << 16) | (g << 8) | b
            lut[key] = entry["unified_id"]

    else:
        raise ValueError(f"Unsupported encoding: {encoding}")

    return lut


def remap_mask(mask, dataset):
    """
    Convert a PIL semantic mask into unified V1 IDs.

    Returns:
        H x W uint8 NumPy array containing IDs 0-10 or 255.

    Unknown source labels raise an error instead of being
    silently assigned to an incorrect category.
    """

    config = load_mapping(dataset)
    encoding = config["encoding"]
    lut = build_lut(dataset)

    if encoding in ("integer", "indexed"):
        arr = np.asarray(mask)

        if arr.ndim != 2:
            raise ValueError(
                f"{dataset}: expected a 2D integer mask"
            )

        if np.any(arr > 255) or np.any(arr < 0):
            raise ValueError(
                f"{dataset}: source ID outside 0-255"
            )

        result = lut[arr.astype(np.uint8)]

    elif encoding == "rgb":
        arr = np.asarray(mask.convert("RGB"))

        packed = arr[:, :, 0].astype(np.uint32) << 16
        packed |= arr[:, :, 1].astype(np.uint32) << 8
        packed |= arr[:, :, 2].astype(np.uint32)

        result = lut[packed]

    if np.any(result == UNKNOWN):
        raise ValueError(
            f"{dataset}: encountered colors/IDs "
            "not defined in the V1 mapping"
        )

    return result
