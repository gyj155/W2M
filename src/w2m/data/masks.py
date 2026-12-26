"""Resize and cache training masks."""

import numpy as np
from PIL import Image
import torch
import hashlib
import json
from pathlib import Path


def target_key(image_asset, target):
    return hashlib.sha256(
        json.dumps(
            [image_asset, target], sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


class TrainingMaskCache:
    """Cache masks that exceed the training resolution limit."""

    def __init__(self, spec, max_edge):
        path = Path(spec["manifest"])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError("Training mask manifest hash mismatch")
        manifest = json.loads(raw)
        if manifest["max_edge"] != max_edge or manifest["status"] != "complete":
            raise ValueError("Training mask cache protocol mismatch")
        self.root = path.parent
        self.entries = manifest["entries"]

    def get(self, image_asset, target, size):
        entry = self.entries.get(target_key(image_asset, target))
        if entry is None:
            return None
        if list(size) != entry["original_size"]:
            raise ValueError("Cached mask image size mismatch")
        path = self.root / entry["file"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Cached mask hash mismatch")
        with Image.open(path) as im:
            mask = np.array(im)
        if list(mask.shape[::-1]) != entry["size"]:
            raise ValueError("Cached mask shape mismatch")
        return mask


def target_tensor(mask, max_edge=None):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, [0, 1, 255]).all():
        raise ValueError("Expected a 0/1/255 label mask")
    if max_edge is not None:
        if type(max_edge) is not int or max_edge < 1:
            raise ValueError("gt_max_edge must be a positive integer or null")
        h, w = mask.shape
        scale = min(1.0, max_edge / max(h, w))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        if size != (w, h):
            mask = np.asarray(
                Image.fromarray(mask.astype("uint8")).resize(
                    size, Image.Resampling.NEAREST
                )
            )
        if not (mask != 255).any():
            raise ValueError("GT resizing removed all valid pixels")
        return torch.from_numpy(mask.astype("uint8", copy=True))
    return torch.from_numpy(mask.copy()).long()
