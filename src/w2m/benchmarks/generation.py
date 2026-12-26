"""Evaluate generated text and grounded masks using task-specific protocols."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from pycocotools import mask as coco_mask

from w2m.data import (
    ConversationCollator,
    JsonlDataset,
    decode_target,
    resolve_asset,
    to_device,
)
from w2m.inference.dialogue import rollout, unpack_answer
from w2m.inference.masks import binary_mask
from w2m.pretrained import load_pretrained

from . import vqa
from .gres_metrics import aggregate, text_no_target
from .mr import mr_summary
from .vqa_batch import batch_for


def multiround(model, tokenizer, collate, record, device, size):
    output = rollout(model, tokenizer, collate, record, device, size[::-1], 192)
    rows = []
    for turn, assistant in enumerate(record["messages"][1::2]):
        item = output["turns"][turn] if turn < len(output["turns"]) else {}
        ok = item.get("status") == "complete"
        for i, region in enumerate(assistant["groundings"]):
            gt = decode_target(region["target"], size, collate.roots)
            prediction = item["predictions"][i] if ok else np.zeros_like(gt)
            foreground = (prediction == 1) & (gt != 255)
            intersection = int((foreground & (gt == 1)).sum())
            union = int((foreground | (gt == 1)).sum())
            rows.append(
                dict(
                    uid=record["uid"],
                    turn=turn,
                    object_id=region["id"],
                    source=record["source"],
                    format_valid=ok,
                    intersection=intersection,
                    union=union,
                    iou=(intersection / union if union else 1.0) if ok else 0.0,
                    answer=item.get("text", ""),
                    failure=None if ok else item.get("status", "prior_turn_failed"),
                )
            )
    return rows


def grounded(model, tokenizer, collate, record, device, task, output):
    with Image.open(resolve_asset(record["image"], collate.roots)) as image:
        size = image.size
    if task == "mr":
        return multiround(model, tokenizer, collate, record, device, size)
    prompt = dict(record, messages=record["messages"][:1])
    batch = to_device(collate([prompt], generation=True), device)
    result = model.generate(batch, tokenizer, 192 if task == "gres" else 512)
    text = result["text"].split(collate.stop, 1)[0]
    if task == "gres":
        target = decode_target(
            record["messages"][1]["groundings"][0]["target"], size, collate.roots
        )
        ok = (
            not result["parse_error"]
            and not result["truncated"]
            and len(result["predictions"]) == 1
        )
        pred = (
            binary_mask(result["predictions"][0], target.shape).astype(bool)
            if ok
            else np.zeros(target.shape, bool)
        )
        pred &= target != 255
        truth = target == 1
        return [
            dict(
                uid=record["uid"],
                gt_null=record["no_target"],
                instance_count=record["instance_count"],
                format_valid=ok,
                intersection=int((truth & pred).sum()),
                union=int((truth | pred).sum()),
                mask_empty=not pred.any().item() if ok else None,
                generated_text=text_no_target(text) if ok else None,
                answer=text,
                truncated=result["truncated"],
                parse_error=result["parse_error"],
            )
        ]
    if result["parse_error"]:
        caption = text.replace(collate.protocol.start, "").replace(
            collate.protocol.end, ""
        )
        masks, phrases = [], []
    else:
        caption, spans = unpack_answer(text, collate.stop, collate.protocol)
        masks, phrases = result["predictions"], result["descriptions"]
        if len(spans) != len(masks) or len(spans) != len(phrases):
            raise ValueError("GCG phrase/mask alignment differs")
    encoded = []
    for mask in masks:
        rle = coco_mask.encode(np.asfortranarray(binary_mask(mask, size[::-1])))
        rle["counts"] = rle["counts"].decode("ascii")
        encoded.append(rle)
    image_id = str(record["image_id"])
    if Path(image_id).name != image_id:
        raise ValueError("Invalid GCG image ID")
    with (output / "predictions" / (image_id + ".json")).open("x") as stream:
        json.dump(
            dict(
                image_id=record["image_id"],
                caption=" ".join(caption.split()).strip("'"),
                phrases=[p.strip() for p in phrases],
                pred_masks=encoded,
            ),
            stream,
        )
    return [
        dict(
            uid=record["uid"],
            answer=text,
            parse_error=result["parse_error"],
            truncated=result["truncated"],
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["gres", "gcg", "mr", "vqa"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--roots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    if rank == 0:
        args.output.mkdir(parents=True)
        if args.task == "gcg":
            (args.output / "predictions").mkdir()
    if world > 1:
        dist.barrier()
    model, tokenizer, cfg = load_pretrained(args.model, device)
    roots = json.loads(args.roots.read_text())
    collate = ConversationCollator(
        tokenizer,
        roots,
        cfg["template"],
        cfg["max_length"],
        cfg["history_mode"],
        normalize_prompts=True,
    )
    records = JsonlDataset(args.records)
    with (
        (args.output / f"rank{rank}.jsonl").open("x", buffering=1) as stream,
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for index in range(rank, len(records), world):
            record = records[index]
            if args.task == "vqa":
                record["images"] = [
                    str(Path(roots.get("images", args.records.parent)) / p)
                    for p in record["images"]
                ]
                result = model.generate(
                    to_device(batch_for(record, collate), device),
                    tokenizer,
                    {"mcq": 32, "yn": 8, "open": 64}[record["kind"]],
                )
                answer = result["text"].split(collate.stop, 1)[0].strip()
                pred, ok, failed = vqa.score(record, answer)
                rows = [
                    dict(
                        record,
                        response=answer,
                        prediction=pred,
                        correct=bool(ok),
                        parse_failure=failed,
                        truncated=result["truncated"],
                    )
                ]
            else:
                rows = grounded(
                    model, tokenizer, collate, record, device, args.task, args.output
                )
            for row in rows:
                stream.write(json.dumps(row) + "\n")
            if index // world % 16 == 0:
                print(
                    f"rank {rank}: {index // world + 1} requests processed", flush=True
                )
    if world > 1:
        dist.barrier()
    if rank == 0:
        rows = [
            json.loads(line)
            for i in range(world)
            for line in (args.output / f"rank{i}.jsonl").read_text().splitlines()
        ]
        expected = [r["uid"] for r in records]
        if len(set(expected)) != len(expected) or {r["uid"] for r in rows} != set(
            expected
        ):
            raise ValueError("UID coverage differs")
        if args.task == "mr":
            metrics = mr_summary(rows)
        elif args.task == "gres":
            metrics = aggregate(rows, "generated_text")
        elif args.task == "vqa":
            metrics = {
                ds: vqa.summarize(
                    [r for r in rows if r["dataset"] == ds], ds, "circular"
                )
                for ds in {r["dataset"] for r in rows}
            }
        else:
            metrics = dict(
                requests=len(rows), truncated=sum(r["truncated"] for r in rows)
            )
        (args.output / "summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
