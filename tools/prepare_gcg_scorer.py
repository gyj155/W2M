"""Download the Java and BERT dependencies for GCG scoring."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
import requests
from huggingface_hub import snapshot_download


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--destination", type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads(
        (Path(__file__).resolve().with_name("gcg_metric_assets.json")).read_text()
    )
    a.destination.mkdir(parents=True, exist_ok=True)
    spec = manifest["bert"]
    bert = a.destination / "bert-base-uncased"
    snapshot_download(
        spec["repo"],
        revision=spec["revision"],
        local_dir=bert,
        allow_patterns=[
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "vocab.txt",
            "model.safetensors",
            "LICENSE",
        ],
        max_workers=2,
    )
    package = manifest["java"]["package"]
    archive = a.destination / package["name"]
    if not archive.exists():
        partial = archive.with_suffix(".partial")
        with requests.get(package["link"], stream=True, timeout=120) as response:
            response.raise_for_status()
            with partial.open("wb") as stream:
                for block in response.iter_content(8 << 20):
                    stream.write(block)
        partial.replace(archive)
    if (
        archive.stat().st_size != package["size"]
        or hashlib.sha256(archive.read_bytes()).hexdigest() != package["checksum"]
    ):
        raise ValueError("JRE archive checksum differs")
    java = a.destination / "java"
    java.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            path = Path(m.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe JRE archive path")
        tar.extractall(java, filter="data")
    binaries = list(java.glob("*/bin/java"))
    if len(binaries) != 1:
        raise ValueError("Expected one Java binary")
    hashes = {
        str(p.relative_to(bert)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in bert.iterdir()
        if p.is_file()
    }
    audit = dict(
        bert=str(bert), java=str(binaries[0]), manifest=manifest, bert_sha256=hashes
    )
    (a.destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Prepared BERT and Java in {a.destination}", flush=True)


if __name__ == "__main__":
    main()
