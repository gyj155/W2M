"""Score grounded captions with AP50, METEOR, CIDEr, mIoU and recall."""

import argparse
import copy
import functools
import hashlib
import json
import os
import importlib.metadata
from pathlib import Path
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.cider.cider import Cider


def result_coco(gt, rows):
    gt.dataset.setdefault("info", {})
    if rows:
        return gt.loadRes(rows)
    result = COCO()
    result.dataset = copy.deepcopy(gt.dataset)
    result.dataset["annotations"] = []
    result.createIndex()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--image-ids",
        type=Path,
        help="Image IDs to score (default: full split)",
    )
    return score(p.parse_args())


def score(a):
    torch.set_num_threads(2)
    assets = json.loads((a.assets / "audit.json").read_text())
    bert = a.assets / "bert-base-uncased"
    binaries = list((a.assets / "java").glob("*/bin/java"))
    if not bert.is_dir() or len(binaries) != 1:
        raise FileNotFoundError(
            "Expected pinned BERT and one Java binary beneath --assets"
        )
    for relative, digest in assets["bert_sha256"].items():
        if hashlib.sha256((bert / relative).read_bytes()).hexdigest() != digest:
            raise ValueError("BERT asset changed: " + relative)
    assets["bert"] = str(bert.resolve())
    assets["java"] = str(binaries[0].resolve())
    os.environ["PATH"] = (
        str(Path(assets["java"]).parent) + os.pathsep + os.environ["PATH"]
    )
    source = Path(__file__).resolve().parents[1] / "vendor/glamm/evaluate_original.py"
    blob = source.read_bytes()
    blob_id = hashlib.sha1(
        b"blob " + str(len(blob)).encode() + b"\0" + blob
    ).hexdigest()
    if blob_id != "476953f2479b5a2468ba3b9e94eaded610ed6459":
        raise ValueError("Official scorer source changed")
    # Load the GLaMM scorer with local IoU and BERT dependencies.
    helper = (
        "import torch\nimport numpy as np\n"
        "def compute_iou(mask1, mask2):\n"
        "    intersection = np.logical_and(mask1, mask2)\n"
        "    union = np.logical_or(mask1, mask2)\n"
        "    iou = np.sum(intersection) / np.sum(union)\n"
        "    return iou\n"
    )
    code = (
        blob.decode()
        .replace("from eval.utils import *", helper)
        .replace('"bert-base-uncased"', repr(assets["bert"]))
    )
    upstream = {"__name__": "glamm_verified_scorer"}
    exec(compile(code, str(source), "exec"), upstream)
    original_embedding = upstream["get_bert_embedding"]

    @functools.lru_cache(maxsize=50000)
    def embedding(text):
        with torch.no_grad():
            return original_embedding(text)

    upstream["get_bert_embedding"] = embedding
    gt_mask = a.annotations / f"{a.split}_gcg_coco_mask_gt.json"
    gt_cap = a.annotations / f"{a.split}_gcg_coco_caption_gt.json"
    mask_gt = COCO(str(gt_mask))
    cap_gt = COCO(str(gt_cap))
    ids = cap_gt.getImgIds()
    if set(ids) != set(mask_gt.getImgIds()):
        raise ValueError("Official GT IDs differ")
    if a.image_ids:
        selected = json.loads(a.image_ids.read_text())
        if (
            not selected
            or len(selected) != len(set(selected))
            or not set(selected) <= set(ids)
        ):
            raise ValueError("Invalid fixed GCG subset IDs")
        ids = selected
    det_rows = []
    caption_rows = []
    predictions = {}
    for image_id in ids:
        path = a.predictions / (str(image_id) + ".json")
        row = json.loads(path.read_bytes())
        if str(row["image_id"]) != str(image_id) or len(row["phrases"]) != len(
            row["pred_masks"]
        ):
            raise ValueError("Invalid GCG prediction schema")
        predictions[image_id] = row
        for rle in row["pred_masks"]:
            shape = mask_utils.decode(rle).shape
            image = mask_gt.imgs[image_id]
            if shape != (image["height"], image["width"]):
                raise ValueError("Mask not at original resolution")
            det_rows.append(
                dict(image_id=image_id, category_id=1, segmentation=rle, score=1.0)
            )
        caption_rows.append(
            dict(image_id=image_id, caption=row["caption"], labels=row["phrases"])
        )
    mask_dt = result_coco(mask_gt, det_rows)
    ap = COCOeval(mask_gt, mask_dt, "segm")
    ap.params.catIds = [1]
    ap.params.imgIds = ids
    ap.evaluate()
    ap.accumulate()
    ap.summarize()
    cap_dt = result_coco(cap_gt, caption_rows)
    tokenizer = PTBTokenizer()
    references = tokenizer.tokenize({i: cap_gt.imgToAnns[i] for i in ids})
    hypotheses = tokenizer.tokenize({i: cap_dt.imgToAnns[i] for i in ids})
    scores = {"AP50": float(ap.stats[1])}
    for name, scorer in [("METEOR", Meteor()), ("CIDEr", Cider())]:
        score, _ = scorer.compute_score(references, hypotheses)
        scores[name] = float(score)
        print(json.dumps(dict(metric=name, value=score)), flush=True)
    mious = []
    true_positive = 0
    actual_positive = 0
    for n, image_id in enumerate(ids):
        gt = mask_gt.imgToAnns[image_id]
        dt = mask_dt.imgToAnns.get(image_id, [])
        labels = cap_gt.imgToAnns[image_id][0]["labels"]
        pred = predictions[image_id]
        if len(labels) != len(gt):
            raise ValueError("Ground-truth phrase and mask counts differ")
        gt_masks = [mask_utils.decode(x["segmentation"]) for x in gt]
        pred_masks = [mask_utils.decode(x["segmentation"]) for x in dt]
        mious.append(float(upstream["compute_miou"](pred_masks, gt_masks)))
        actual_positive += len(labels)
        true_positive += len(
            upstream["find_best_matches"](gt, labels, dt, pred["phrases"], 0.5, 0.5)
        )
        if n % 100 == 0:
            print(
                json.dumps(dict(event="joint_score", done=n, total=len(ids))),
                flush=True,
            )
    scores.update(
        mIoU=float(np.mean(mious)),
        Recall=true_positive / actual_positive if actual_positive else 0.0,
    )
    audit = dict(
        metrics=scores,
        images=len(ids),
        gt_phrases=actual_positive,
        matched_phrases=true_positive,
        scope="fixed_subset" if a.image_ids else "complete_split",
        split=a.split,
        bert=assets["manifest"]["bert"]["repo"],
        versions={
            key: importlib.metadata.version(key)
            for key in (
                "torch",
                "transformers",
                "pycocotools",
                "pycocoevalcap",
                "scikit-learn",
            )
        },
        gt_zero_annotation_ids=sum(
            x["id"] == 0 for x in mask_gt.dataset["annotations"]
        ),
        protocol="GLaMM greedy matching with IoU and text similarity thresholds of 0.5",
        notes=[
            "mIoU averages matched pairs with positive IoU.",
            "COCOeval uses annotation ID 0 for unmatched detections.",
        ],
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(dict(event="complete", metrics=scores)), flush=True)
    return audit


if __name__ == "__main__":
    main()
