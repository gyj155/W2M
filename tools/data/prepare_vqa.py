"""Build VQA evaluation records from a benchmark manifest."""

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import string
from collections import defaultdict
from pathlib import Path

from w2m.benchmarks.vqa import summarize
from w2m.data.manifests import get_manifest

SOURCES = {
    "mmbench": (
        "MMBench_DEV_EN_V11",
        "https://opencompass.openxlab.space/utils/benchmarks/MMBench/MMBench_DEV_EN_V11.tsv",
    ),
    "mme": ("MME", "https://opencompass.openxlab.space/utils/VLMEval/MME.tsv"),
    "seed": (
        "SEEDBench_IMG",
        "https://opencompass.openxlab.space/utils/benchmarks/SEEDBench/SEEDBench_IMG.tsv",
    ),
    "ai2d": (
        "AI2D_TEST",
        "https://opencompass.openxlab.space/utils/VLMEval/AI2D_TEST.tsv",
    ),
    "mmmu": (
        "MMMU_DEV_VAL",
        "https://opencompass.openxlab.space/utils/VLMEval/MMMU_DEV_VAL.tsv",
    ),
    "mmstar": ("MMStar", "https://opencompass.openxlab.space/utils/VLMEval/MMStar.tsv"),
}


def dump(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def clean(x):
    return "" if x is None or str(x).strip().lower() == "nan" else str(x).strip()


def prepare(a):
    from PIL import Image

    ids = a.ids or get_manifest(f"eval/vqa/{a.dataset}.json")
    selected = set(json.loads(ids.read_text()))
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "images").mkdir()
    csv.field_size_limit(100_000_000)
    raw, lookup, records = [], {}, []
    with a.tsv.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            index = str(row["index"])
            lookup[index] = row
            if index in selected:
                raw.append(row)
    if not raw or {str(row["index"]) for row in raw} != selected:
        raise ValueError("Missing requested source IDs")
    source_groups = defaultdict(list)
    if a.dataset == "mmbench" and a.mmbench_protocol == "circular":
        for index in lookup:
            source_groups[int(index) % 1000000].append(str(index))
        for row in raw:
            expected = set(source_groups[int(row["index"]) % 1000000])
            if selected is not None and not expected <= selected:
                raise ValueError("Missing released MMBench rotation")
    for r in raw:
        content = r["image"]
        seen = set()
        while len(content) < 64:
            if content in seen or content not in lookup:
                raise ValueError("Unresolved image reference " + content)
            seen.add(content)
            content = lookup[content]["image"]
        contents = ast.literal_eval(content) if content.startswith("[") else [content]
        paths = []
        hashes = []
        for i, c in enumerate(contents):
            data = base64.b64decode(c)
            Image.open(io.BytesIO(data)).verify()
            h = hashlib.sha256(data).hexdigest()
            p = out / "images" / f"{h}.img"
            p.write_bytes(data)
            paths.append(str(p.relative_to(out)))
            hashes.append(h)
        options = {k: clean(r[k]) for k in string.ascii_uppercase if clean(r.get(k))}
        answer = clean(r.get("answer"))
        if not answer:
            raise ValueError("Unlabelled evaluation not supported")
        kind = "yn" if a.dataset == "mme" else ("mcq" if options else "open")
        question = clean(r["question"])
        hint = clean(r.get("hint"))
        if hint:
            question = hint + "\n" + question
        if options:
            question += (
                "\n"
                + "\n".join(f"{k}. {v}" for k, v in options.items())
                + "\nAnswer with the option letter only."
            )
        elif kind == "yn":
            question += "\nAnswer yes or no only."
        else:
            question += "\nAnswer with a short answer only."
        records.append(
            dict(
                uid=a.dataset + "/" + str(r["index"]),
                dataset=a.dataset,
                version=SOURCES[a.dataset][0],
                source_id=str(r["index"]),
                split=r.get("split"),
                question=question,
                images=paths,
                image_sha256=hashes,
                options=options,
                answer=answer,
                kind=kind,
                category=clean(r.get("category")) or "unknown",
                group=hashes[0]
                if a.dataset == "mme"
                else str(int(r["index"]) % 1000000)
                if a.dataset == "mmbench"
                else str(r["index"]),
            )
        )
        if source_groups:
            ids = sorted(source_groups[int(r["index"]) % 1000000])
            records[-1].update(circular_group_size=len(ids), circular_source_ids=ids)
    summarize(
        [dict(r, correct=False, parse_failure=False, truncated=False) for r in records],
        a.dataset,
        a.mmbench_protocol,
    )
    p = out / "records.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    dump(
        out / "manifest.json",
        dict(
            schema=1,
            path=str(p),
            dataset=a.dataset,
            records=len(records),
            source_url=SOURCES[a.dataset][1],
            selection="explicit_source_ids",
            mmbench_protocol=a.mmbench_protocol,
        ),
    )
    print(
        json.dumps(dict(event="prepared", dataset=a.dataset, records=len(records))),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SOURCES, required=True)
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument(
        "--ids", type=Path, help="Use a local JSON list of question IDs"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(mmbench_protocol="circular")
    prepare(parser.parse_args())
