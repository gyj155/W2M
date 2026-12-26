"""Build grouped RefCOCO and ReasonSeg training records."""

import argparse
import gzip
import hashlib
import json
import pickle
from pathlib import Path

from PIL import Image
from w2m.data import decode_target
from w2m.data.annotations import reason_mask
from w2m.data.manifests import get_manifest

TEMPLATES = (
    "Can you segment the {} in this image?",
    "Please segment the {} in this image.",
    "What is {} in this image? Please respond with segmentation mask.",
    "What is {} in this image? Please output segmentation mask.",
    "{} Please respond with segmentation mask.",
    "{} Please output segmentation mask.",
)


def load_refer(folder):
    sentences, masks = {}, {}
    for ds in ("refcoco", "refcoco+", "refcocog"):
        split = "umd" if ds == "refcocog" else "unc"
        with (folder / ds / f"refs({split}).p").open("rb") as stream:
            for ref in pickle.load(stream):
                for sentence in ref["sentences"]:
                    sentences[ds, sentence["sent_id"]] = (
                        sentence["sent"].strip().lower(),
                        ref["ann_id"],
                    )
        for ann in json.loads((folder / ds / "instances.json").read_text())[
            "annotations"
        ]:
            masks[ds, ann["id"]] = ann["segmentation"]
    return sentences, masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("refer", "coco-images", "reasonseg-train", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    selection = get_manifest("train/group-selection.jsonl.gz")
    sentences, polygons = load_refer(args.refer)
    args.output.mkdir(parents=True, exist_ok=False)
    masks = args.output / "masks"
    masks.mkdir()
    images = args.output / "images"
    for name, source in (
        ("refer_seg/images/mscoco/images/train2014", args.coco_images),
        ("reason_seg/ReasonSeg/train", args.reasonseg_train),
    ):
        link = images / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(source.resolve(strict=True), target_is_directory=True)
    (args.output / "roots.json").write_text(
        json.dumps(
            {
                "legacy_images": str(images.resolve()),
                "legacy_masks": str(masks.resolve()),
            },
            indent=2,
        )
        + "\n"
    )
    with (
        gzip.open(selection, "rt") as groups,
        (args.output / "train.jsonl").open("x") as out,
    ):
        for line in groups:
            index, dataset, image_id, visit, pairs = json.loads(line)
            reason = dataset == "reason_seg"
            image = (
                f"reason_seg/ReasonSeg/train/{image_id}.jpg"
                if reason
                else f"refer_seg/images/mscoco/images/train2014/COCO_train2014_{image_id:012d}.jpg"
            )
            if reason:
                annotation = (images / image).with_suffix(".json")
                info = json.loads(annotation.read_text())
            branches = []
            for j, (sent_id, template) in enumerate(pairs):
                if reason:
                    text = info["text"][sent_id]
                    target = dict(
                        kind="reason_polygon",
                        annotation_file=str(Path(image).with_suffix(".json")),
                    )
                else:
                    text, ann_id = sentences[dataset, sent_id]
                    target = dict(
                        kind="coco_instance",
                        annotation_file=f"refer_seg/{dataset}/instances.json",
                        ann_id=ann_id,
                    )
                key = (
                    hashlib.sha256(
                        json.dumps([image, target], sort_keys=True).encode()
                    ).hexdigest()
                    + ".png"
                )
                if not (masks / key).exists():
                    with Image.open(images / image) as original:
                        if reason:
                            mask = reason_mask(annotation, original.size)
                        else:
                            value = polygons[dataset, ann_id]
                            mask = decode_target(
                                dict(
                                    kind="rle"
                                    if isinstance(value, dict)
                                    else "polygons",
                                    value=value,
                                ),
                                original.size,
                            )
                    Image.fromarray(mask).save(masks / key)
                question = TEMPLATES[template].format(
                    text if template >= 4 else text.lower()
                )
                branches.append(
                    dict(
                        role="user",
                        content=question,
                        readouts=[
                            dict(
                                id=f"query{j}",
                                start=0,
                                end=len(question),
                                mode="all_nonimage_tokens",
                                target=dict(
                                    kind="mask_png",
                                    asset=dict(root="legacy_masks", path=key),
                                ),
                            )
                        ],
                    )
                )
            row = dict(
                schema_version=1,
                uid=f"128k-v2/{dataset}/{image_id}/{visit:02d}",
                task="reasonseg" if reason else "res",
                source=dataset,
                prompt_style="legacy_seg",
                image=dict(root="legacy_images", path=image),
                independent_queries=branches,
                original_index=index,
            )
            out.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
