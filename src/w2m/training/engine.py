"""Distributed optimizer updates and gradient accumulation."""

import contextlib
import os

import torch
import torch.distributed as dist

from w2m.data import to_device

from .batching import PreparedBatches, balance_indices
from .lr_schedule import learning_rate_scale


def shutdown_distributed():
    """Release cached GPU memory before NCCL shutdown."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier(device_ids=[torch.cuda.current_device()])
        dist.destroy_process_group()


def configure_determinism(enabled):
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def make_optimizer(model, recipe):
    groups = {key: [] for key in ("backbone", "head", "new_vocab")}
    for name, param in model.named_parameters():
        if param.requires_grad:
            key = (
                "head"
                if name.startswith("head.")
                else "new_vocab"
                if name.endswith(".extra")
                else "backbone"
            )
            groups[key].append(param)
    parameters = [
        dict(params=params, lr=recipe["learning_rates"][key], name=key)
        for key, params in groups.items()
    ]
    kwargs = dict(
        weight_decay=recipe.get("weight_decay", 0.01),
        fused=recipe.get("fused_optimizer", False),
    )
    if recipe.get("optimizer_sharding") == "zero1":
        if not dist.is_initialized() or dist.get_world_size() < 2:
            raise ValueError("ZeRO-1 requires initialized distributed training")
        from torch.distributed.optim import ZeroRedundancyOptimizer

        optimizer = ZeroRedundancyOptimizer(
            parameters, optimizer_class=torch.optim.AdamW, **kwargs
        )
        # Transfer optimizer shards on CPU via Gloo.
        optimizer._grounded_checkpoint_group = dist.new_group(backend="gloo")
        return optimizer
    if recipe.get("optimizer_sharding") not in (None, "none"):
        raise ValueError("Unsupported optimizer sharding")
    return torch.optim.AdamW(parameters, **kwargs)


def local_optimizer_state(optimizer):
    return (
        optimizer.optim.state
        if hasattr(optimizer, "_grounded_checkpoint_group")
        else optimizer.state
    )


def checkpoint_optimizer_state(optimizer):
    """Gather ZeRO-1 shards into an AdamW state dict on CPU."""
    if not hasattr(optimizer, "_grounded_checkpoint_group"):
        return None
    global_ids = {
        p: i
        for i, p in enumerate(
            p for group in optimizer.param_groups for p in group["params"]
        )
    }

    def cpu(value):
        if torch.is_tensor(value):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {k: cpu(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cpu(v) for v in value]
        if isinstance(value, tuple):
            return tuple(cpu(v) for v in value)
        return value

    local = {global_ids[p]: cpu(value) for p, value in optimizer.optim.state.items()}
    group = optimizer._grounded_checkpoint_group
    if dist.get_rank() != 0:
        dist.send_object_list([local], dst=0, group=group)
        return None
    for rank in range(1, dist.get_world_size()):
        payload = [None]
        dist.recv_object_list(payload, src=rank, group=group)
        if local.keys() & payload[0].keys():
            raise ValueError("Overlapping optimizer shards")
        local.update(payload[0])
    groups = [
        {k: ([global_ids[p] for p in v] if k == "params" else v) for k, v in g.items()}
        for g in optimizer.param_groups
    ]
    return dict(state=local, param_groups=groups)


def optimizer_update(
    model, ddp, optimizer, dataset, mixture, collate, device, step, recipe, rank, world
):
    global_batch = recipe["global_batch"]
    micro = recipe.get("micro_batch", 1)
    if global_batch % (world * micro):
        raise ValueError("Global batch must be divisible by world * micro batch")
    accumulation = global_batch // (world * micro)
    ddp.train()
    optimizer.zero_grad(set_to_none=True)
    indices = mixture.indices(step, global_batch)
    totals = torch.zeros(3, device=device)
    scale = learning_rate_scale(step, recipe)
    for group in optimizer.param_groups:
        group["lr"] = recipe["learning_rates"][group["name"]] * scale
    if recipe.get("balance_rank_cost", False):
        indices = balance_indices(indices, mixture.costs, world, micro)
    groups = [
        indices[(j * world + rank) * micro : (j * world + rank + 1) * micro]
        for j in range(accumulation)
    ]
    prepare = lambda group: collate([dataset[k] for k in group])
    prefetch = (
        PreparedBatches(prepare, groups, recipe.get("prefetch_depth", 2))
        if recipe.get("prefetch_depth", 0) > 0
        else None
    )
    try:
        for j in range(accumulation):
            batch = to_device(
                next(prefetch) if prefetch else prepare(groups[j]), device
            )
            # Sync the first ZeRO-1 microbatch to establish gradient bucket views.
            first_sync = recipe.get("optimizer_sharding") == "zero1" and j == 0
            sync = (
                ddp.no_sync()
                if world > 1 and j + 1 < accumulation and not first_sync
                else contextlib.nullcontext()
            )
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp(batch)
                    loss = out["loss"] / accumulation
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                if recipe.get("empty_cache_before_backward", False):
                    torch.cuda.empty_cache()
                loss.backward()
            totals += (
                torch.stack((out["loss"].detach(), out["ce"], out["mask_loss"]))
                / accumulation
            )
    finally:
        if prefetch:
            prefetch.close()
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    if world > 1:
        dist.all_reduce(totals)
        totals /= world
    return totals, norm
