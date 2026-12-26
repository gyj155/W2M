"""Score referring and reasoning segmentation at the original mask resolution."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from w2m.benchmarks.segmentation import evaluate
from w2m.data import JsonlDataset

from .pretrained import load_pretrained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--roots", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    records = JsonlDataset(args.records)
    roots = json.loads(args.roots.read_text())
    print(f"rank {rank}: loading {args.model}", flush=True)
    model, tokenizer, config = load_pretrained(args.model, device)
    evaluate(model, tokenizer, config, records, roots, device, rank, world, args.output)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
