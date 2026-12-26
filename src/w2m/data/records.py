"""Read ordered JSONL records and decode original-resolution targets."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask


def resolve_asset(asset, roots):
    if asset["root"] not in roots:
        raise ValueError("Unknown asset root: " + asset["root"])
    rel = Path(asset["path"])
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Asset paths must be relative to configured root")
    return Path(roots[asset["root"]]) / rel


def decode_target(target, size, roots=None):
    width, height = size
    if target["kind"] == "empty":
        return np.zeros((height, width), dtype=np.uint8)
    if target["kind"] == "mask_png":
        if roots is None:
            raise ValueError("PNG mask needs asset roots")
        result = np.asarray(Image.open(resolve_asset(target["asset"], roots)))
    elif target["kind"] == "rle":
        enc = target["value"]
        if isinstance(enc["counts"], list):
            enc = coco_mask.frPyObjects(enc, height, width)
        result = coco_mask.decode(enc)
    elif target["kind"] == "polygons":
        enc = coco_mask.frPyObjects(target["value"], height, width)
        result = coco_mask.decode(enc)
    elif target["kind"] == "union":
        parts = [decode_target(v, size, roots) for v in target["items"]]
        if not parts:
            raise ValueError("Empty union must have explicit empty kind")
        result = np.any(np.stack(parts) == 1, axis=0).astype("uint8")
    else:
        raise ValueError("Unsupported target kind: " + target["kind"])
    if result.ndim == 3:
        result = result.any(2).astype("uint8")
    if result.shape != (height, width) or not np.isin(result, [0, 1, 255]).all():
        raise ValueError("Invalid original-resolution mask")
    return result.astype("uint8")


class JsonlDataset:
    def __init__(self, path):
        self.path = Path(path)
        self.offsets = []
        with self.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                if not stream.readline():
                    break
                self.offsets.append(offset)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())
