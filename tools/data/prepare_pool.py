"""Rebuild the ordered mixed-training source pool from eight converted manifests."""

import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from w2m.data.manifests import get_manifest

POOL_SHA256 = "9dd95f8889580636e11e644b9578dd6c39bdbadf548de3213ccec2f7034503bb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = (
        "groups",
        "gcg",
        "gres",
        "multiround",
        "flickr",
        "grandf",
        "llava",
        "ade",
    )
    for name in sources:
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    selection = get_manifest("train/pool-selection.jsonl.gz")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    digest = hashlib.sha256()
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context(getattr(args, name).open("rb"))
            for name in sources
        }
        with tempfile.NamedTemporaryFile(
            dir=args.output.parent, delete=False
        ) as result:
            temp = Path(result.name)
            stack.callback(temp.unlink, missing_ok=True)
            with gzip.open(selection, "rt") as selected:
                for spec in selected:
                    source, uid, *layout = json.loads(spec)
                    for line in streams[source]:
                        row = json.loads(line)
                        if row["uid"] == uid:
                            break
                    else:
                        raise ValueError(
                            f"Could not find {uid} in {source} in the expected order"
                        )
                    if layout:
                        lengths, supervised, masks, images = layout
                        row["training_metadata"] = dict(
                            record_count=1,
                            sequence_lengths=lengths,
                            supervised_tokens=supervised,
                            mask_count=masks,
                            image_count=images,
                        )
                        line = (
                            json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                            + "\n"
                        ).encode()
                    digest.update(line)
                    result.write(line)
        if digest.hexdigest() != POOL_SHA256:
            raise ValueError("Training pool checksum mismatch")
        temp.rename(args.output)


if __name__ == "__main__":
    main()
