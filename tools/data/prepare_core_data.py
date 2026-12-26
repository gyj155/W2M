"""Convert GRES, multi-round and grounded-caption annotations to W2M records."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def read(path):
    return json.loads(Path(path).read_text())


def target(seg):
    return dict(kind="rle" if isinstance(seg, dict) else "polygons", value=seg)


def union(items):
    return items[0] if len(items) == 1 else dict(kind="union", items=items)


def image_asset(name):
    return dict(root="coco2014", path=Path(name).name)


class Writer:
    def __init__(self, out, images, val_images=None):
        self.out, self.images, self.val_images = out, images, val_images
        out.mkdir(parents=True, exist_ok=False)
        self.streams = {}
        self.counts = Counter()
        self.rejected = Counter()
        self.missing = set()
        self.image_ids = {}

    def write(self, record, source_split="train"):
        name = record["image"]["path"]
        if not (self.images / name).is_file():
            alt = name.replace("COCO_train2014_", "COCO_val2014_")
            if self.val_images and (self.val_images / alt).is_file():
                record["image"] = dict(root="coco2014val", path=alt)
            else:
                self.missing.add(name)
                self.rejected[record["task"] + "/missing_image"] += 1
                return
        image_id = int(re.search(r"(\d+)\.jpg$", name).group(1))
        # Split by COCO image ID across tasks.
        holdout = (
            int(hashlib.sha256(f"42:coco:{image_id}".encode()).hexdigest()[:8], 16) % 20
            == 0
        )
        split = (
            ("development" if holdout else "train")
            if source_split == "train"
            else "official_" + source_split
        )
        record.update(
            schema_version=1,
            split=split,
            source_split=source_split,
            canonical_image_id=f"coco:{image_id}",
        )
        key = record["task"] + "_" + split
        if key not in self.streams:
            self.streams[key] = (self.out / (key + ".jsonl")).open("w")
        self.streams[key].write(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        self.counts[key + "/records"] += 1
        self.counts[key + "/turns"] += len(record["messages"]) // 2
        self.counts[key + "/masks"] += sum(
            len(m.get("groundings", [])) for m in record["messages"]
        )
        self.image_ids.setdefault(key, set()).add(image_id)

    def finish(self):
        for f in self.streams.values():
            f.close()
        result = dict(
            status="complete_ready_subset",
            counts=dict(self.counts),
            rejected=dict(self.rejected),
            unique_images={k: len(v) for k, v in self.image_ids.items()},
            missing_images=len(self.missing),
            holdout="Fixed 5% image-level holdout shared across tasks",
            note="Missing image paths are listed in missing_images.json.",
        )
        (self.out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
        (self.out / "missing_images.json").write_text(
            json.dumps(sorted(self.missing)) + "\n"
        )
        print(json.dumps(result), flush=True)


def gcg(raw, writer):
    path = raw / "MBZUAI__GranD-f/train/RefCOCOg_GCG_train.json"
    for row in read(path):
        key, item = next(iter(row.items()))
        text = item["caption"]
        regions = []
        for ri, ref in enumerate(item["refs"]):
            phrase = ref["sentence"]
            matches = list(re.finditer(re.escape(phrase), text, re.IGNORECASE))
            if len(matches) != 1:
                break
            match = matches[0]
            regions.append(
                dict(
                    id=f"1.{ri + 1}",
                    start=match.start(),
                    end=match.end(),
                    target=target(ref["segmentation"]),
                )
            )
        else:
            regions.sort(key=lambda x: x["start"])
            if not regions or any(
                a["end"] > b["start"] for a, b in zip(regions, regions[1:])
            ):
                writer.rejected["gcg/overlapping_or_empty"] += 1
                continue
            writer.write(
                dict(
                    uid="grandf/refcocog/" + key,
                    task="gcg",
                    source=str(path.name),
                    image=image_asset(item["img_file_name"]),
                    messages=[
                        dict(
                            role="user",
                            content="Describe this image and mark each grounded object description with phrase boundaries.",
                        ),
                        dict(role="assistant", content=text, groundings=regions),
                    ],
                )
            )
            continue
        writer.rejected["gcg/ambiguous_or_unmatched_phrase"] += 1


def gres(raw, writer, annotations):
    for row in read(raw / "FudanCVL__gRefCOCO/grefs(unc).json"):
        null = bool(row["no_target"])
        mask = (
            dict(kind="empty")
            if null
            else union([target(annotations[i]["segmentation"]) for i in row["ann_id"]])
        )
        for sent in row["sentences"]:
            phrase = sent["sent"]
            prefix = "No matching object for " if null else "Here is "
            writer.write(
                dict(
                    uid=f"grefcoco/{row['ref_id']}/{sent['sent_id']}",
                    task="gres",
                    source="grefcoco",
                    image=image_asset(row["file_name"]),
                    no_target=null,
                    instance_count=0 if null else len(row["ann_id"]),
                    messages=[
                        dict(
                            role="user",
                            content="Segment "
                            + phrase
                            + ". Return all matching objects, or indicate that none exists.",
                        ),
                        dict(
                            role="assistant",
                            content=prefix + phrase + ".",
                            groundings=[
                                dict(
                                    id="1.1",
                                    start=len(prefix),
                                    end=len(prefix) + len(phrase),
                                    target=mask,
                                )
                            ],
                        ),
                    ],
                ),
                row["split"],
            )


def openpsg(raw, writer):
    path = raw / "MBZUAI__GranD-f/train/OpenPsgGCG_train.json"
    if not path.exists():
        matches = list((raw / "MBZUAI__GranD-f/train").glob("*[Pp][Ss][Gg]*json"))
        if len(matches) != 1:
            raise ValueError("Expected one OpenPSG annotation file")
        path = matches[0]
    for index, item in enumerate(read(path)):
        text = item["caption"]
        regions = []
        for phrase, region in item["groundings"].items():
            bounds = region["token_positives"]
            if len(bounds) == 2 and all(isinstance(v, int) for v in bounds):
                bounds = [bounds]
            for a, b in bounds:
                masks = region["rle_masks"]
                masks = masks if isinstance(masks, list) else [masks]
                regions.append(
                    dict(
                        id=f"1.{len(regions) + 1}",
                        start=a,
                        end=b,
                        target=union([target(m) for m in masks]),
                    )
                )
        regions.sort(key=lambda r: r["start"])
        if (
            not regions
            or any(not 0 <= r["start"] < r["end"] <= len(text) for r in regions)
            or any(a["end"] > b["start"] for a, b in zip(regions, regions[1:]))
        ):
            writer.rejected["gcg/openpsg_bad_or_overlapping_bounds"] += 1
            continue
        image_id = int(Path(item["file_name"]).stem)
        writer.write(
            dict(
                uid=f"grandf/openpsg/{index}",
                task="gcg",
                source=path.name,
                image=image_asset(f"COCO_train2014_{image_id:012d}.jpg"),
                messages=[
                    dict(
                        role="user",
                        content="Describe this image and mark each grounded object description with phrase boundaries.",
                    ),
                    dict(role="assistant", content=text, groundings=regions),
                ],
            )
        )


def multi_round(raw, writer, annotation_sets):
    for split, folder in [("train", "all_data_mix_train"), ("val", "all_data_mix_val")]:
        for dataset in ("refcoco", "refcoco+", "refcocog"):
            path = (
                raw
                / f"Marlo-Z__SegLLM_dataset/conversations_folder/{folder}/mr_{dataset}_{split}.json"
            )
            for index, row in enumerate(read(path)):
                messages = []
                ann_to_occurrence = {}
                filename = None
                valid = True
                for turn in range(len(row["conversations"]) // 2):
                    user = row["conversations"][2 * turn]
                    answer = row["conversations"][2 * turn + 1]["value"]
                    match = re.search(
                        r"\[MASK-DECODE:([^:\]]+):([^:\]]+):(\d+):([^:\]]+):([^\]]+)\]",
                        answer,
                    )
                    if not match or len(re.findall(r"\[MASK-DECODE:", answer)) != 1:
                        valid = False
                        break
                    _, prior, ann_id, img, annotation_source = match.groups()
                    ann_id = int(ann_id)
                    annotations = annotation_sets.get(annotation_source, {})
                    if ann_id not in annotations:
                        valid = False
                        break
                    filename = Path(img).name if filename is None else filename
                    if filename != Path(img).name:
                        valid = False
                        break
                    history = []
                    for token in re.findall(r"\[MASK-ENCODE:([^\]]+)\]", user["value"]):
                        previous_id = int(token.split("|")[-1])
                        if previous_id not in ann_to_occurrence:
                            valid = False
                            break
                        candidates = ann_to_occurrence[previous_id]
                        wanted = f"{user.get('ind', 0)}.1"
                        history.append(
                            wanted if wanted in candidates else candidates[-1]
                        )
                    if not valid:
                        break
                    prompt = re.sub(
                        r"\[(?:IMAGE256|MASK-ENCODE|BOX-ENCODE):[^\]]+\]",
                        "",
                        user["value"],
                    ).strip()
                    oid = f"{turn + 1}.1"
                    phrase = "the requested region"
                    new_answer = (
                        answer[: match.start()] + phrase + answer[match.end() :]
                    )
                    messages += [
                        dict(
                            role="user",
                            content=prompt,
                            history=list(dict.fromkeys(history)),
                        ),
                        dict(
                            role="assistant",
                            content=new_answer,
                            groundings=[
                                dict(
                                    id=oid,
                                    start=match.start(),
                                    end=match.start() + len(phrase),
                                    target=target(annotations[ann_id]["segmentation"]),
                                )
                            ],
                        ),
                    ]
                    ann_to_occurrence.setdefault(ann_id, []).append(oid)
                if valid and messages:
                    writer.write(
                        dict(
                            uid=f"mrseg/{dataset}/{split}/{index}",
                            task="multiround",
                            source=path.name,
                            image=image_asset(filename),
                            messages=messages,
                        ),
                        split,
                    )
                else:
                    writer.rejected["multiround/invalid_reference_or_annotation"] += 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--val-images", type=Path)
    p.add_argument("--include-openpsg", action="store_true")
    p.add_argument("--refer-root", type=Path, required=True)
    a = p.parse_args()
    writer = Writer(a.output, a.images, a.val_images)
    annotations = {
        r["id"]: r
        for r in read(a.raw / "FudanCVL__gRefCOCO/instances.json")["annotations"]
    }
    annotation_sets = {
        name: {
            r["id"]: r
            for r in read(a.refer_root / name / "instances.json")["annotations"]
        }
        for name in ("refcoco", "refcoco+", "refcocog")
    }
    for fn in (gcg, gres, multi_round):
        print(json.dumps(dict(event="convert", task=fn.__name__)), flush=True)
        fn(
            a.raw,
            writer,
            *(
                [annotations]
                if fn == gres
                else [annotation_sets]
                if fn == multi_round
                else []
            ),
        )
    if a.include_openpsg:
        openpsg(a.raw, writer)
    writer.finish()


if __name__ == "__main__":
    main()
