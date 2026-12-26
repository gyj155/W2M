"""Convert Flickr30K and GranD-f annotations to grounded captions."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from PIL import Image
from pycocotools import mask as mask_utils

PROMPT = "Describe this image and mark each grounded object description with phrase boundaries."


class Writer:
    def __init__(self, output, roots):
        output.mkdir(parents=True, exist_ok=False)
        self.output, self.roots = output, roots
        self.files = {}
        self.counts = Counter()
        self.rejects = []
        self.sizes = {}

    def write(self, uid, source, name, namespace, caption, regions):
        path = self.roots[namespace] / name
        if not path.exists():
            raise FileNotFoundError(path)
        if path not in self.sizes:
            with Image.open(path) as image:
                self.sizes[path] = image.size
        width, height = self.sizes[path]
        grouped = defaultdict(list)
        for start, end, masks in regions:
            if not 0 <= start < end <= len(caption):
                self.rejects.append(dict(uid=uid, reason="invalid_span"))
                return
            for rle in masks:
                if rle["size"] != [height, width]:
                    raise ValueError("RLE/image dimensions differ: " + uid)
                decoded = mask_utils.decode(rle)
                if decoded.shape != (height, width):
                    raise ValueError("RLE decode dimensions differ: " + uid)
            grouped[(start, end)].extend(masks)
        spans = sorted(grouped)
        if not spans or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            self.rejects.append(dict(uid=uid, reason="overlapping_or_no_grounding"))
            return
        groundings = []
        for index, (start, end) in enumerate(spans):
            items = [dict(kind="rle", value=v) for v in grouped[(start, end)]]
            if not items:
                raise ValueError("Empty mask list for grounded phrase")
            target = items[0] if len(items) == 1 else dict(kind="union", items=items)
            groundings.append(
                dict(id=f"1.{index + 1}", start=start, end=end, target=target)
            )
        image_id = namespace + ":" + Path(name).stem
        split = (
            "development"
            if int(hashlib.sha256(("42:" + image_id).encode()).hexdigest()[:8], 16) % 20
            == 0
            else "train"
        )
        row = dict(
            schema_version=1,
            uid=uid,
            task="gcg",
            source=source,
            split=split,
            source_split="train",
            canonical_image_id=image_id,
            image=dict(root=namespace, path=name),
            messages=[
                dict(role="user", content=PROMPT),
                dict(role="assistant", content=caption, groundings=groundings),
            ],
        )
        key = namespace + "_" + split
        if key not in self.files:
            self.files[key] = (self.output / (key + ".jsonl")).open("w")
        self.files[key].write(json.dumps(row, separators=(",", ":")) + "\n")
        self.counts[key + "/records"] += 1
        self.counts[key + "/masks"] += len(groundings)

    def finish(self):
        for stream in self.files.values():
            stream.close()
        audit = dict(
            counts=dict(self.counts),
            rejected=dict(Counter(r["reason"] for r in self.rejects)),
            asset_roots={k: str(v) for k, v in self.roots.items()},
            unique_images=len(self.sizes),
            all_referenced_rle_decoded=True,
            holdout="Fixed 5% image-level holdout",
        )
        (self.output / "rejected.json").write_text(
            json.dumps(self.rejects, indent=2) + "\n"
        )
        (self.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--flickr-images", type=Path, required=True)
    p.add_argument("--ha-images", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    writer = Writer(a.output, dict(flickr30k=a.flickr_images, grandf_ha=a.ha_images))
    ha = a.annotations / "GranDf_HA_GCG_train.json"
    for index, item in enumerate(json.loads(ha.read_text())):
        regions = []
        for value in item["groundings"].values():
            bounds = value["token_positives"]
            bounds = (
                [bounds] if len(bounds) == 2 and isinstance(bounds[0], int) else bounds
            )
            masks = value["rle_masks"]
            masks = masks if isinstance(masks, list) else [masks]
            regions.extend((start, end, masks) for start, end in bounds)
        writer.write(
            "grandf/ha/" + item["image_id"],
            ha.name,
            item["file_name"],
            "grandf_ha",
            item["caption"],
            regions,
        )
        if index % 100 == 0:
            print(json.dumps(dict(source="ha", done=index)), flush=True)
    flickr = a.annotations / "flickr_mergedGT_GCG_train.json"
    data = json.loads(flickr.read_text())
    annotations = defaultdict(list)
    for ann in data["annotations"]:
        annotations[ann["image_id"]].append(ann)
    for index, item in enumerate(data["images"]):
        regions = []
        for ann in annotations[item["id"]]:
            masks = ann["sam_mask"]
            masks = masks if isinstance(masks, list) else [masks]
            regions.extend((start, end, masks) for start, end in ann["tokens_positive"])
        writer.write(
            "grandf/flickr/" + str(item["id"]),
            flickr.name,
            item["file_name"],
            "flickr30k",
            item["caption"],
            regions,
        )
        if index % 2000 == 0:
            print(
                json.dumps(
                    dict(source="flickr", done=index, total=len(data["images"]))
                ),
                flush=True,
            )
    writer.finish()


if __name__ == "__main__":
    main()
