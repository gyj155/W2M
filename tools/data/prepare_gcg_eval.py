"""Build a GranD-f evaluation manifest."""

import argparse
import json
from pathlib import Path
from PIL import Image

PROMPT = "Describe this image and mark each grounded object description with phrase boundaries."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--coco2014", type=Path, required=True)
    p.add_argument("--ha-images", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = {}
    missing = []
    sources = {}
    prompt = PROMPT
    roots = dict(
        coco2014=str(a.coco2014 / "train2014"),
        coco2014val=str(a.coco2014 / "val2014"),
        gcg_ha=str(a.ha_images),
    )
    for split in ("val", "test"):
        cap = a.annotations / f"{split}_gcg_coco_caption_gt.json"
        mask = a.annotations / f"{split}_gcg_coco_mask_gt.json"
        data = json.loads(cap.read_text())
        masks = json.loads(mask.read_text())
        ids = [x["id"] for x in data["images"]]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate official image ID")
        if set(ids) != {x["id"] for x in masks["images"]}:
            raise ValueError("GT image IDs differ")
        rows[split] = []
        for item in data["images"]:
            name = Path(item["file_name"]).name
            if name.startswith("sa_"):
                asset = dict(root="gcg_ha", path=name)
            else:
                number = int(Path(name).stem.split("_")[-1])
                candidates = [
                    dict(root=key, path=f"COCO_{folder}_{number:012d}.jpg")
                    for key, folder in [
                        ("coco2014", "train2014"),
                        ("coco2014val", "val2014"),
                    ]
                ]
                found = [
                    v
                    for v in candidates
                    if (Path(roots[v["root"]]) / v["path"]).exists()
                ]
                if len(found) != 1:
                    missing.append(
                        dict(
                            split=split,
                            image=item,
                            reason="COCO image missing or ambiguous",
                        )
                    )
                    continue
                asset = found[0]
            path = Path(roots[asset["root"]]) / asset["path"]
            if not path.exists():
                missing.append(dict(split=split, image=item, reason="HA image missing"))
                continue
            with Image.open(path) as image:
                if image.size != (item["width"], item["height"]):
                    raise ValueError("Image/GT dimensions differ: " + str(path))
            rows[split].append(
                dict(
                    uid="grandf/official/" + split + "/" + str(item["id"]),
                    image_id=item["id"],
                    task="gcg",
                    source="GranD-f official GCG " + split,
                    split=split,
                    image=asset,
                    messages=[dict(role="user", content=prompt)],
                )
            )
        sources[split] = dict(records=len(ids))
    if missing:
        print(
            json.dumps(
                dict(
                    status="incomplete",
                    missing_count=len(missing),
                    examples=missing[:8],
                )
            ),
            flush=True,
        )
        raise RuntimeError("Official manifest not written: missing images")
    a.output.mkdir(parents=True, exist_ok=False)
    for split, selected in rows.items():
        path = a.output / (split + ".jsonl")
        path.write_text("".join(json.dumps(row) + "\n" for row in selected))
    audit = dict(
        asset_roots=roots,
        splits=sources,
        prompt=prompt,
        scope="Complete official GranD-f GCG splits",
    )
    (a.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
