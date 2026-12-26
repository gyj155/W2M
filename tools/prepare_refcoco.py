"""Build individual eval expressions or grouped training queries from REFER annotations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import random


def records(folder, dataset, split, sample):
    name = "refs(umd).p" if dataset == "refcocog" else "refs(unc).p"
    with (folder / name).open("rb") as stream:
        refs = pickle.load(stream)
    instances = json.loads((folder / "instances.json").read_text())
    masks = {row["id"]: row["segmentation"] for row in instances["annotations"]}
    images = {row["id"]: row["file_name"] for row in instances["images"]}
    expressions = [
        (r, s)
        for r in sorted(refs, key=lambda r: r["ref_id"])
        if r["split"] == split
        for s in sorted(r["sentences"], key=lambda s: s["sent_id"])
    ]
    if sample:
        expressions = sorted(
            random.Random(42).sample(expressions, sample),
            key=lambda p: (p[0]["ref_id"], p[1]["sent_id"]),
        )
    groups = defaultdict(list)
    for ref, sentence in expressions:
        mask = masks[ref["ann_id"]]
        image_id = ref["image_id"]
        asset = dict(root="coco2014", path=images[image_id])
        target = dict(kind="rle" if isinstance(mask, dict) else "polygons", value=mask)
        question = "Please segment " + sentence["sent"] + " in this image."
        user = dict(
            role="user",
            content=question,
            readouts=[
                dict(
                    id="query",
                    start=0,
                    end=len(question),
                    mode="all_nonimage_tokens",
                    target=target,
                )
            ],
        )
        uid = f"{dataset}/{ref['ref_id']}/{sentence['sent_id']}"
        if split == "train":
            groups[image_id].append(("res_full/" + uid, user, asset))
        else:
            sampled_uid = uid.split("/", 1)[1] if dataset == "refcocog" else uid
            yield dict(
                uid=sampled_uid if sample else "res_full/" + uid,
                task="res",
                dataset=dataset,
                split=split,
                image_id=image_id,
                image=asset,
                prompt_style="legacy_seg",
                quantitative=True,
                messages=[user],
            )
    for image_id, items in sorted(groups.items()):
        random.Random(f"42:{dataset}:{image_id}").shuffle(items)
        for j in range(0, len(items), 3):
            group = items[j : j + 3]
            yield dict(
                schema_version=1,
                uid=f"res_full/{dataset}/image{image_id}/group{j // 3}",
                task="res",
                source=dataset,
                image=group[0][2],
                prompt_style="legacy_seg",
                independent_queries=[x[1] for x in group],
                source_uids=[x[0] for x in group],
                split="train",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument(
        "--dataset", choices=["refcoco", "refcoco+", "refcocog"], action="append"
    )
    p.add_argument("--split", required=True)
    p.add_argument(
        "--sample", type=int, help="Expressions per dataset, sampled with seed 42"
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as stream:
        for ds in a.dataset or ("refcoco", "refcoco+", "refcocog"):
            for row in records(a.annotations / ds, ds, a.split, a.sample):
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
