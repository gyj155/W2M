"""Convert the six LLaVA-1.5 sources and validate sequence lengths."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from w2m.data.llava665k import convert_record, member_index


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    source = Path(cfg["annotation"])
    source_hash = sha256(source)
    rows = json.loads(source.read_text())
    expected = cfg["expected_source_counts"]
    counts = Counter(r.get("image", "text_only").split("/")[0] for r in rows)
    if dict(counts) != expected:
        raise ValueError(
            ("Source counts differ from selected 665K mixture", dict(counts))
        )
    import torch
    from transformers import AutoTokenizer
    from w2m.data import ConversationCollator, resolve_asset
    from w2m.data.phrases import register_tokens

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["weights"], local_files_only=True, trust_remote_code=False
    )
    register_tokens(tokenizer, "legacy_v1")
    collate = ConversationCollator(
        tokenizer, cfg["asset_roots"], cfg["template"], cfg["max_length"], "text"
    )
    members = member_index(cfg["asset_roots"]["llava_images"])
    a.output.mkdir(parents=True, exist_ok=False)
    streams = {
        k: (a.output / (k + ".jsonl")).open("w")
        for k in ("train", "development", "rejected")
    }
    outcomes, checks, lengths = Counter(), Counter(), Counter()
    assets, missing = set(), set()
    try:
        for i, row in enumerate(rows):
            family = row.get("image", "text_only").split("/")[0]
            try:
                record = convert_record(row, i, cfg["asset_roots"], members)
                if record["image"] is not None:
                    asset = resolve_asset(record["image"], cfg["asset_roots"])
                    if asset not in assets:
                        if not asset.is_file():
                            raise FileNotFoundError(str(asset))
                        assets.add(asset)
                meta = collate.inspect_records([record])
                if not sum(meta["supervised_tokens"]):
                    raise ValueError("No answer supervision")
            except (ValueError, FileNotFoundError) as error:
                reason = (
                    "missing_image"
                    if isinstance(error, FileNotFoundError)
                    else "too_long"
                    if "conversation_too_long" in str(error)
                    else "invalid_record"
                )
                outcomes[family + "/rejected/" + reason] += 1
                if reason == "missing_image":
                    missing.add(str(error))
                streams["rejected"].write(
                    json.dumps(
                        dict(
                            source_row=i,
                            source_uid=str(row["id"]),
                            source_family=family,
                            reason=reason,
                            detail=str(error),
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue
            key = record.get("canonical_image_id")
            # Use the same image-level split as the other COCO tasks.
            holdout = (
                key
                and key.startswith("coco:")
                and int(hashlib.sha256(("42:" + key).encode()).hexdigest()[:8], 16) % 20
                == 0
            )
            split = "development" if holdout else "train"
            if checks[family] < 3:
                batch = collate([record])
                actual = dict(
                    sequence_lengths=batch["attention_mask"].sum(1).tolist(),
                    supervised_tokens=(batch["labels"] != -100).sum(1).tolist(),
                    image_count=len(batch["pixels"]),
                    mask_count=len(batch["masks"]),
                )
                if any(meta[k] != v for k, v in actual.items()):
                    raise ValueError("Metadata and real collator disagree")
                checks[family] += 1
            record.update(
                split=split,
                training_metadata={k: v for k, v in meta.items() if k != "spans"},
            )
            streams[split].write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            outcomes[family + "/" + split] += 1
            lengths[family + "/input_tokens"] += sum(meta["sequence_lengths"])
            lengths[family + "/supervised_tokens"] += sum(meta["supervised_tokens"])
            if (i + 1) % 5000 == 0:
                print(
                    json.dumps(
                        dict(event="converted", source_rows=i + 1, total=len(rows))
                    ),
                    flush=True,
                )
    finally:
        for stream in streams.values():
            stream.close()
    if sha256(source) != source_hash:
        raise ValueError("Source annotation changed during preparation")
    audit = dict(
        status="incomplete_missing_images" if missing else "complete",
        source=str(source),
        source_counts=dict(counts),
        outcomes=dict(outcomes),
        token_counts=dict(lengths),
        real_collator_checks=dict(checks),
        unique_checked_images=len(assets),
        missing_images=len(missing),
        exact_tokenization=True,
        max_length=cfg["max_length"],
    )
    (a.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (a.output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(json.dumps(audit), flush=True)
    if missing:
        raise RuntimeError("Missing images listed in rejected.jsonl")


if __name__ == "__main__":
    main()
