"""Train W2M on an ordered JSONL stream with torchrun."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from torch.nn.parallel import DistributedDataParallel

from w2m.data import ConversationCollator, JsonlDataset
from w2m.modeling.model import load_model
from w2m.training.checkpoint import (
    file_hash,
    load_trainable_parameters,
    restore_checkpoint,
    save_checkpoint,
)
from w2m.training.engine import (
    checkpoint_optimizer_state,
    configure_determinism,
    make_optimizer,
    optimizer_update,
)
from w2m.training.finetune import start_finetune


class RecordOrder:
    def __init__(self, archive, records_hash, size):
        self.costs = None
        if archive.is_file():
            with np.load(archive, allow_pickle=False) as saved:
                if str(saved["records_sha256"]) == records_hash:
                    self.costs = saved["costs"]
                    if self.costs.shape != (size,):
                        raise ValueError("Rank costs do not cover the training stream")

    def indices(self, step, batch_size):
        return list(range(step * batch_size, (step + 1) * batch_size))


def load_recipe(source):
    """Load a local JSON recipe, a downloaded model directory, or a Hub model ID."""
    path = Path(source)
    if not path.exists():
        if path.is_absolute() or source.startswith(".") or path.suffix == ".json":
            raise FileNotFoundError(path)
        path = Path(
            snapshot_download(source, allow_patterns=["training_config.json", "rank_costs.npz"])
        )
    if path.is_dir():
        path = path / "training_config.json"
    config = json.loads(path.read_text())
    if path.name == "training_config.json":
        costs = path.with_name("rank_costs.npz")
        if not costs.is_file():
            raise FileNotFoundError(costs)
        label = Path(source).name if Path(source).suffix != ".json" else path.parent.name
    else:
        stream = config["training"].get("cost_stream", "mixed")
        costs = path.parent / "data" / "costs" / f"{stream}.npz"
        label = path.stem
    return config, costs, label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="Hub model ID, model directory or local training JSON"
    )
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument("--backbone", type=Path)
    init.add_argument("--finetune-from", type=Path)
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        help="Continue learned adapters on the original backbone with a fresh optimizer",
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--roots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--validation-records",
        type=Path,
        help="Evaluate the segmentation manifest at checkpoint steps",
    )
    parser.add_argument(
        "--validation-roots", type=Path, help="Defaults to the training roots"
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-step", type=int)
    args = parser.parse_args()
    if args.initial_checkpoint and not args.backbone:
        parser.error("--initial-checkpoint requires the original --backbone")
    cfg, costs_path, model_label = load_recipe(args.config)
    cfg["phrase_protocol"] = "sa2va_v2"
    recipe = cfg["training"]
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    configure_determinism(recipe.get("deterministic_algorithms", True))
    torch.manual_seed(cfg["seed"])
    if args.backbone:
        cfg["weights"] = str(args.backbone.resolve())
        model, tokenizer, _ = load_model(cfg, device)
    else:
        model, tokenizer = start_finetune(args.finetune_from, cfg)
        model.to(device)
    if args.initial_checkpoint:
        parent = torch.load(
            args.initial_checkpoint, map_location="cpu", mmap=True, weights_only=False
        )
        parent_config = parent["contract"]["config"]
        if parent["contract"].get("initialization_kind") == "fused":
            raise ValueError(
                "This training checkpoint requires its fused parent backbone"
            )
        for key in (
            "weight_repo",
            "weight_revision",
            "lora_rank",
            "lora_alpha",
            "template",
        ):
            if cfg[key] != parent_config[key]:
                raise ValueError(f"Initial checkpoint differs in {key}")
        load_trainable_parameters(model, parent["model"])
        del parent
    ds = JsonlDataset(args.records)
    stop = args.stop_after_step or recipe["steps"]
    if not 0 < stop <= recipe["steps"] or len(ds) < stop * recipe["global_batch"]:
        raise ValueError("The record stream must cover every requested update")
    collate = ConversationCollator(
        tokenizer,
        json.loads(args.roots.read_text()),
        cfg["template"],
        cfg["max_length"],
        cfg["history_mode"],
        gt_max_edge=recipe.get("gt_max_edge"),
    )
    records_hash = file_hash(args.records)
    order = RecordOrder(costs_path, records_hash, len(ds))
    recipe["balance_rank_cost"] = order.costs is not None
    contract = dict(
        config=cfg,
        world=world,
        train_sha256=records_hash,
        roots_sha256=file_hash(args.roots),
        initialization_kind="fused" if args.finetune_from else "backbone",
        initialization=str((args.backbone or args.finetune_from).resolve()),
    )
    if args.initial_checkpoint:
        contract["initial_checkpoint_sha256"] = file_hash(args.initial_checkpoint)
    validation = None
    if args.validation_records:
        validation = JsonlDataset(args.validation_records)
        validation_roots = json.loads((args.validation_roots or args.roots).read_text())
        contract["validation_sha256"] = file_hash(args.validation_records)
        contract["validation_roots_sha256"] = file_hash(
            args.validation_roots or args.roots
        )
    elif args.validation_roots:
        parser.error("--validation-roots requires --validation-records")
    optimizer = make_optimizer(model, recipe)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    if world > 1:
        dist.barrier()
    start = (
        restore_checkpoint(args.resume, model, optimizer, contract, rank)
        if args.resume
        else 0
    )
    if start >= stop:
        raise ValueError("Stop step must follow the restored checkpoint")
    ddp = (
        DistributedDataParallel(
            model,
            device_ids=[device.index],
            find_unused_parameters=True,
            gradient_as_bucket_view=recipe.get("optimizer_sharding") == "zero1",
        )
        if world > 1
        else model
    )
    for step in range(start, stop):
        totals, norm = optimizer_update(
            model, ddp, optimizer, ds, order, collate, device, step, recipe, rank, world
        )
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        step=step + 1, loss=totals[0].item(), gradient_norm=norm.item()
                    )
                ),
                flush=True,
            )
        if step + 1 == stop or (step + 1) % recipe.get("save_every", 1000) == 0:
            rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
            states = [rng] * world
            if world > 1:
                dist.all_gather_object(states, rng)
            state = checkpoint_optimizer_state(optimizer)
            if rank == 0:
                save_checkpoint(
                    args.output / f"step{step + 1:06d}.pt",
                    model,
                    optimizer,
                    step + 1,
                    contract,
                    states,
                    optimizer_state=state,
                )
            if world > 1:
                dist.barrier()
            if validation is not None:
                from w2m.benchmarks.segmentation import evaluate

                model.eval()
                folder = args.output / "validation" / f"step{step + 1:06d}"
                completed = sorted(folder.parent.glob("step*/summary.json"))
                previous = completed[-1].parent if completed else None
                evaluate(
                    model,
                    tokenizer,
                    cfg,
                    validation,
                    validation_roots,
                    device,
                    rank,
                    world,
                    folder,
                    view=(folder, previous, step + 1, model_label),
                )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
