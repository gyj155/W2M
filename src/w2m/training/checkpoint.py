"""Save and restore trainable parameters, optimizer state and RNG state."""

import hashlib
import os
from pathlib import Path
import torch


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_checkpoint(
    path, model, optimizer, step, contract, rng_states, *, optimizer_state=None
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    payload = dict(
        format_version=1,
        step=step,
        contract=contract,
        rng_states=rng_states,
        model={
            n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad
        },
        optimizer=optimizer.state_dict()
        if optimizer_state is None
        else optimizer_state,
    )
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_trainable_parameters(model, values):
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if parameters.keys() != values.keys():
        raise ValueError("Checkpoint trainable parameter names differ")
    for name, parameter in parameters.items():
        if parameter.shape != values[name].shape:
            raise ValueError(f"Checkpoint shape differs for {name}")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(values[name])


def restore_checkpoint(path, model, optimizer, contract, rank):
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if state["contract"] != contract:
        raise ValueError(
            "Resume contract changed: use a new run for changed data/config/world size"
        )
    load_trainable_parameters(model, state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if hasattr(optimizer, "_grounded_checkpoint_group"):
        # The local AdamW shard already owns the optimizer state.
        optimizer.state.clear()
        for group in optimizer.optim.param_groups:
            if group.get("fused"):
                for parameter in group["params"]:
                    value = optimizer.optim.state.get(parameter, {})
                    if torch.is_tensor(value.get("step")):
                        value["step"] = value["step"].to(parameter.device)
    rng = state["rng_states"][rank]
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    return state["step"]
