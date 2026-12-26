"""Combine segmentation validation splits and qualitative examples."""

import argparse
import json
from collections import Counter
from pathlib import Path

from w2m.data.manifests import get_manifest


def read(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("refcoco", "refcocog-full", "reasonseg", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    selection = get_manifest("eval/qualitative.json")
    media = set(json.loads(selection.read_text()))
    rows = list(read(args.refcoco)) + list(read(args.reasonseg))
    counts = Counter(r["dataset"] for r in rows)
    if counts != dict(refcoco=1000, refcocog=1000, reasonseg=779, **{"refcoco+": 1000}):
        raise ValueError("Expected the fixed 3,779 quantitative records")
    for row in rows:
        row.update(quantitative=True, media=row["uid"] in media)
    missing = media - {r["uid"] for r in rows}
    for row in read(args.refcocog_full):
        uid = row["uid"].removeprefix("res_full/refcocog/")
        if uid in missing:
            row.update(uid=uid, quantitative=False, media=True)
            rows.append(row)
            missing.remove(uid)
    if missing or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Missing qualitative samples or duplicate record UIDs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
