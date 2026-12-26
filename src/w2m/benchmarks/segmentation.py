"""Evaluate segmentation at the original mask resolution."""

import hashlib
import json

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from w2m.data import ConversationCollator, resolve_asset, to_device
from w2m.inference.masks import binary_mask

from .segmentation_metrics import aggregate, counts
from .visualization import gallery, render_case


def score(
    model, tokenizer, config, records, roots, device, rank, world, stream, *, view=None
):
    collate = ConversationCollator(
        tokenizer,
        roots,
        config["template"],
        config["max_length"],
        config["history_mode"],
        normalize_prompts=True,
    )
    for index in range(rank, len(records), world):
        record = records[index]
        media = view is not None and record.get("media", False)
        if not record.get("quantitative", True) and not media:
            continue
        batch = collate([record])
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
            predictions = model.segment(to_device(batch, device, move_masks=False))
        if len(predictions) != 1 or len(batch["masks"]) != 1:
            raise ValueError(f"Expected exactly one evaluated mask for {record['uid']}")
        target = batch["masks"][0].numpy()
        prediction = binary_mask(predictions[0], target.shape)
        if media:
            folder, previous, step, label = view
            key = hashlib.sha256(record["uid"].encode()).hexdigest() + ".npy"
            previous_mask = np.load(previous / key) if previous else None
            previous_step = (
                int(previous.name.removeprefix("step")) if previous else None
            )
            with Image.open(resolve_asset(record["image"], roots)) as image:
                render_case(
                    image,
                    target,
                    previous_mask,
                    prediction,
                    uid=record["uid"],
                    question=record["messages"][0]["content"],
                    model=label,
                    step=step,
                    previous_step=previous_step,
                    out_dir=folder / "media",
                )
            np.save(folder / key, prediction)
        if not record.get("quantitative", True):
            continue
        row = dict(
            uid=record["uid"],
            dataset=record["dataset"],
            image_id=record["image_id"],
            **counts(prediction, target),
        )
        stream.write(json.dumps(row) + "\n")
        if (index // world) % 50 == 0:
            stream.flush()
            print(f"rank {rank}: {index // world + 1} records visited", flush=True)


def evaluate(
    model, tokenizer, config, records, roots, device, rank, world, output, *, view=None
):
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"rank{rank}.jsonl").open("x") as stream:
        score(
            model,
            tokenizer,
            config,
            records,
            roots,
            device,
            rank,
            world,
            stream,
            view=view,
        )
    if world > 1:
        dist.barrier()
    if rank == 0:
        rows = [
            json.loads(line)
            for i in range(world)
            for line in (output / f"rank{i}.jsonl").read_text().splitlines()
        ]
        expected = [r["uid"] for r in records if r.get("quantitative", True)]
        if len(set(expected)) != len(expected) or sorted(
            r["uid"] for r in rows
        ) != sorted(expected):
            raise ValueError("Evaluated UID coverage differs from the manifest")
        summary = {
            ds: aggregate([r for r in rows if r["dataset"] == ds])
            for ds in sorted({r["dataset"] for r in rows})
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
        if view:
            gallery(
                sorted((output / "media").glob("*_step*.png")), output / "gallery.html"
            )
    if world > 1:
        dist.barrier()
