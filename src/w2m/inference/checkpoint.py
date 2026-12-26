"""Restore a model from its backbone and a training checkpoint."""

import copy
from pathlib import Path

import torch

from w2m.data.phrases import assert_same_protocol
from w2m.modeling.head import checkpoint_head_ffn_width, head_ffn_width
from w2m.modeling.model import load_model
from w2m.training.checkpoint import load_trainable_parameters


def load_for_inference(config, checkpoint, device="cuda"):
    """Restore every trainable parameter before folding the adapters."""
    cfg = copy.deepcopy(config)
    cfg["initial_checkpoint"] = None
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    saved = state["contract"]["config"]
    if any(spec.get("text_projection", "linear") != "linear" for spec in (cfg, saved)):
        raise ValueError("Expected the W2M linear text projection")
    assert_same_protocol(cfg, saved)
    for key in (
        "weight_repo",
        "weight_revision",
        "lora_rank",
        "lora_alpha",
        "template",
    ):
        if cfg.get(key) != saved.get(key):
            raise ValueError("Inference architecture contract changed: " + key)
    saved_ffn = checkpoint_head_ffn_width(state["model"])
    if "head_ffn_width" in saved and head_ffn_width(saved) != saved_ffn:
        raise ValueError(
            "Checkpoint head_ffn_width metadata disagrees with its tensors"
        )
    if "head_ffn_width" in cfg and head_ffn_width(cfg) != saved_ffn:
        raise ValueError(
            f"Inference head_ffn_width={cfg['head_ffn_width']} differs from checkpoint {saved_ffn}"
        )
    cfg["head_ffn_width"] = saved_ffn
    if state["contract"].get("initialization_kind") == "fused":
        from w2m.training.finetune import start_finetune

        model, tokenizer = start_finetune(Path(cfg["weights"]), cfg)
        model.to(device)
        audit = {}
    else:
        model, tokenizer, audit = load_model(cfg, device)
    load_trainable_parameters(model, state["model"])
    audit.update(
        adapter=str(checkpoint),
        adapter_step=state["step"],
        warm_start_required_for_inference=False,
        head_ffn_width=saved_ffn,
    )
    return model.eval(), tokenizer, audit
