"""Group up to three ADE20K class queries per record. Label zero marks ignored pixels."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from w2m.data.masks import target_key, target_tensor

ROOT = None
OUT = None
CLASSES = None


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def semantic_binary(labels, class_id):
    if labels.ndim != 2 or not np.isin(labels, np.arange(151)).all():
        raise ValueError("Expected official ADE labels 0..150")
    if not 1 <= class_id <= 150 or not (labels == class_id).any():
        raise ValueError("Requested absent/invalid class")
    mask = (labels == class_id).astype("uint8")
    mask[labels == 0] = 255
    return mask


def init(root, out, classes):
    global ROOT, OUT, CLASSES
    import torch

    torch.set_num_threads(1)
    ROOT = Path(root)
    OUT = Path(out)
    CLASSES = classes


def convert(image_path):
    image_path = Path(image_path)
    stem = image_path.stem
    label_path = ROOT / "annotations/training" / f"{stem}.png"
    with Image.open(image_path) as im:
        im.convert("RGB").load()
        size = im.size
    with Image.open(label_path) as im:
        labels = np.asarray(im)
    if labels.shape != (size[1], size[0]):
        raise ValueError("Image/annotation dimensions differ")
    if not np.isin(labels, np.arange(151)).all():
        raise ValueError("Unexpected annotation value")
    ids = [int(x) for x in np.unique(labels) if x]
    branches = []
    cached = {}
    pixels = {}
    asset = dict(root="ade20k", path=str(image_path.relative_to(ROOT)))
    for cid in ids:
        mask = semantic_binary(labels, cid)
        rel = f"{stem[-2:]}/{stem}_class{cid:03d}.png"
        path = OUT / "masks" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(path, compress_level=1)
        with Image.open(path) as im:
            if not np.array_equal(mask, np.asarray(im)):
                raise ValueError("Mask roundtrip mismatch")
        target = dict(kind="mask_png", asset=dict(root="ade20k_masks", path=rel))
        pixels[str(cid)] = int((mask == 1).sum())
        content = f'Please segment all regions of category "{CLASSES[cid].split(",")[0].strip()}" in this image.'
        branches.append(
            dict(
                role="user",
                content=content,
                readouts=[
                    dict(
                        id=f"class{cid}",
                        start=0,
                        end=len(content),
                        mode="all_nonimage_tokens",
                        target=target,
                    )
                ],
            )
        )
        if max(size) > 1280:
            resized = target_tensor(mask, 1280).numpy()
            if not (resized == 1).any():
                raise ValueError(f"GT1280 erased class: {stem}/{cid}")
            cache_path = OUT / "cache" / rel
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(resized).save(cache_path, compress_level=1)
            cached[target_key(asset, target)] = dict(
                file="cache/" + rel,
                sha256=digest(cache_path),
                original_size=list(size),
                size=list(resized.shape[::-1]),
            )
    rows = []
    for start in range(0, len(branches), 3):
        rows.append(
            dict(
                schema_version=1,
                uid=f"ade20k/train/{stem}/classes"
                + ("-".join(map(str, ids[start : start + 3]))),
                task="res",
                source="ade20k_150_train",
                source_family="semantic_seg",
                prompt_style="legacy_seg",
                image=asset,
                canonical_image_id="ade20k:" + stem,
                independent_queries=branches[start : start + 3],
                semantic_label_ids=ids[start : start + 3],
                official_split="training",
            )
        )
    audit = dict(
        image=asset["path"],
        annotation=str(label_path.relative_to(ROOT)),
        size=list(size),
        class_ids=ids,
        foreground_pixels=pixels,
        ignore_pixels=int((labels == 0).sum()),
    )
    return rows, audit, cached


def main():
    p = argparse.ArgumentParser()
    for k in ("dataset-root", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    with (a.dataset_root / "objectInfo150.txt").open() as f:
        classes = {int(r["Idx"]): r["Name"] for r in csv.DictReader(f, delimiter="\t")}
    if set(classes) != set(range(1, 151)):
        raise ValueError("Expected official 150 class definitions")
    images = sorted((a.dataset_root / "images/training").glob("*.jpg"))
    labels = sorted((a.dataset_root / "annotations/training").glob("*.png"))
    if len(images) != 20210 or {x.stem for x in images} != {x.stem for x in labels}:
        raise ValueError("Incomplete official training image/label pairs")
    counts = Counter()
    cache = {}
    seen_classes = Counter()
    ignored = 0
    max_edge = 0
    empty = []
    with (
        (a.output / "train.jsonl").open("w") as out,
        (a.output / "images_audit.jsonl").open("w") as audits,
        ProcessPoolExecutor(
            max_workers=a.workers,
            initializer=init,
            initargs=(str(a.dataset_root), str(a.output), classes),
        ) as pool,
    ):
        for i, (rows, audit, entries) in enumerate(
            pool.map(convert, images, chunksize=8), 1
        ):
            for row in rows:
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
            audits.write(json.dumps(audit, separators=(",", ":")) + "\n")
            cache.update(entries)
            seen_classes.update(audit["class_ids"])
            counts["records"] += len(rows)
            counts["class_mask_pairs"] += len(audit["class_ids"])
            ignored += audit["ignore_pixels"]
            max_edge = max(max_edge, max(audit["size"]))
            if not rows:
                empty.append(audit["image"])
            if i % 1000 == 0:
                print(json.dumps(dict(images=i, **counts)), flush=True)
    roots = {
        "ade20k": str(a.dataset_root.resolve()),
        "ade20k_masks": str((a.output / "masks").resolve()),
    }
    (a.output / "roots.json").write_text(json.dumps(roots, indent=2) + "\n")
    (a.output / "cache_entries.json").write_text(json.dumps(cache, indent=2) + "\n")
    result = dict(
        status="complete",
        images=len(images),
        **counts,
        classes=len(seen_classes),
        class_image_counts=dict(seen_classes),
        empty_images=empty,
        max_image_edge=max_edge,
        ignore_pixels=ignored,
        cache_targets=len(cache),
        class_names=classes,
        official_split="training",
        validation_used=False,
        group_max_queries=3,
    )
    (a.output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("class_names", "class_image_counts")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
