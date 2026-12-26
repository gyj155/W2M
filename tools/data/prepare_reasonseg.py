"""Rebuild the fixed ReasonSeg test expressions and original-resolution masks."""

import argparse
import json
from pathlib import Path

from PIL import Image
from w2m.data.annotations import reason_mask
from w2m.data.manifests import get_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(get_manifest("eval/reasonseg_test.json").read_text())
    args.output.mkdir(parents=True)
    masks = args.output / "masks"
    masks.mkdir()
    (args.output / "roots.json").write_text(
        json.dumps(
            dict(reasonseg=str(args.split_dir.resolve()), masks=str(masks.resolve())),
            indent=2,
        )
    )
    with (args.output / "test.jsonl").open("x") as stream:
        for image_id, index in selection.items():
            annotation = args.split_dir / (image_id + ".json")
            try:
                info = json.loads(annotation.read_text())
            except UnicodeDecodeError:
                info = json.loads(annotation.read_text(encoding="cp1252"))
            phrase = info["text"][index].strip()
            question = (
                phrase if info["is_sentence"] else f"What is {phrase} in this image?"
            ) + " Please output segmentation mask."
            with Image.open(args.split_dir / (image_id + ".jpg")) as image:
                mask = reason_mask(annotation, image.size)
            Image.fromarray(mask).save(masks / (image_id + ".png"))
            target = dict(
                kind="mask_png", asset=dict(root="masks", path=image_id + ".png")
            )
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
            result = dict(
                uid=f"reasonseg/test/{image_id}/{index:02d}",
                task="reasonseg",
                dataset="reasonseg",
                image_id=image_id,
                image=dict(root="reasonseg", path=image_id + ".jpg"),
                prompt_style="legacy_seg",
                messages=[user],
            )
            stream.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
