"""Materialize the ordered 768K mixture or a specialist training stream."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random


def specialist_order(groups, task):
    weights = (
        {"null": 30, "single": 35, "multiple": 35}
        if task == "gres"
        else {
            key: len(values) if task == "gcg" else 1 for key, values in groups.items()
        }
    )
    size = 256000
    quotas = {key: size * weights[key] / sum(weights.values()) for key in groups}
    counts = {k: int(v) for k, v in quotas.items()}
    for key in sorted(groups, key=lambda k: (counts[k] - quotas[k], k))[
        : size - sum(counts.values())
    ]:
        counts[key] += 1
    order = []
    for key in sorted(groups):
        rng = random.Random("42:" + key)
        remaining = counts[key]
        while remaining:
            items = list(groups[key])
            rng.shuffle(items)
            items = items[:remaining]
            order.extend(items)
            remaining -= len(items)
    random.Random(42).shuffle(order)
    return order


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument(
        "--task", choices=["mixed", "res", "gres", "gcg", "multiround"], required=True
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    groups = defaultdict(list)
    offsets = []
    digest = hashlib.sha256()
    with args.source.open("rb") as source:
        while True:
            offset = source.tell()
            line = source.readline()
            if not line:
                break
            digest.update(line)
            r = json.loads(line)
            if r.get("split", "train") != "train":
                raise ValueError("Training stream contains another split")
            if args.task != "mixed" and r["task"] != args.task:
                continue
            key = r["task"] if args.task == "mixed" else r["source"]
            if args.task == "gres":
                key = (
                    "null"
                    if not r["instance_count"]
                    else "single"
                    if r["instance_count"] == 1
                    else "multiple"
                )
            groups[key].append(len(offsets))
            offsets.append(offset)
        if args.task == "mixed":
            if (
                digest.hexdigest()
                != "9dd95f8889580636e11e644b9578dd6c39bdbadf548de3213ccec2f7034503bb"
            ):
                raise ValueError("Input pool checksum mismatch")
            order = []
            for task, items in sorted(groups.items()):
                order.extend(
                    random.Random(42).sample(items, 150368)
                    if task == "vqa"
                    else items * (6 if task == "reasonseg" else 1)
                )
            random.Random(42).shuffle(order)
            assert len(order) == 768000
        else:
            if not groups:
                raise ValueError("No records for the selected task")
            order = specialist_order(groups, args.task)
        occurrences = Counter()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            for i, k in enumerate(order):
                source.seek(offsets[k])
                row = json.loads(source.readline())
                occurrences[k] += 1
                if args.task == "mixed":
                    row["dataset_768k"] = dict(
                        source_row=k,
                        source_uid=row["uid"],
                        source_index=row.get("index"),
                        occurrence=occurrences[k],
                    )
                    row.update(uid=f"768k/{i:06d}", index=i)
                else:
                    row["finetune_source_uid"] = row["uid"]
                    row.update(uid=f"noaux32_ft/{args.task}/{i:06d}", index=i)
                output.write(
                    json.dumps(
                        row, ensure_ascii=args.task != "mixed", separators=(",", ":")
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
