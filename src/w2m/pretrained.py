"""Load a complete W2M checkpoint from a local directory or the Hugging Face Hub."""

import json
from pathlib import Path

from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer

from w2m.modeling.backbone import Backbone
from w2m.modeling.model import GroundedModel


def load_pretrained(checkpoint, device="cuda"):
    root = Path(checkpoint)
    if not root.is_dir():
        root = Path(snapshot_download(str(checkpoint)))
    config = json.loads((root / "w2m.json").read_text())
    if config.get("format_version") != 1 or config.get("merged_lora") is not True:
        raise ValueError("Expected a fused W2M checkpoint")
    processor = root / "processor"
    family = config.get("backbone_family")
    from w2m.modeling.native_backbones import (
        NativeInternVL,
        QwenGrounded,
        native_tokenizer,
    )

    tokenizer = (
        native_tokenizer(processor, family)
        if family in ("qwen3_vl", "qwen3_5", "internvl3_5")
        else AutoTokenizer.from_pretrained(
            processor, local_files_only=True, trust_remote_code=False
        )
    )
    with init_empty_weights(include_buffers=False):
        if family in ("qwen3_vl", "qwen3_5"):
            from transformers import (
                GenerationConfig,
                Qwen3_5ForConditionalGeneration,
                Qwen3VLForConditionalGeneration,
            )

            cls = (
                Qwen3VLForConditionalGeneration
                if family == "qwen3_vl"
                else Qwen3_5ForConditionalGeneration
            )
            upstream = AutoConfig.from_pretrained(processor, local_files_only=True)
            native = cls._from_config(upstream, attn_implementation="sdpa")
            if (processor / "generation_config.json").is_file():
                native.generation_config = GenerationConfig.from_pretrained(processor)
            model = QwenGrounded(native, config)
        else:
            native = Backbone(json.loads((processor / "config.json").read_text()))
            cls = NativeInternVL if family == "internvl3_5" else GroundedModel
            model = cls(native, config)
        model.add_vocabulary(tokenizer)
    state = {}
    for shard in sorted(root.glob("*.safetensors")):
        values = load_file(str(shard))
        if state.keys() & values.keys():
            raise ValueError(f"Duplicate weights in {shard.name}")
        state.update(values)
    for alias, original in config["aliases"].items():
        state[alias] = state[original]
    model.load_state_dict(state, strict=True, assign=True)
    for alias, original in config["aliases"].items():
        parent, _, name = alias.rpartition(".")
        source_parent, _, source_name = original.rpartition(".")
        setattr(
            model.get_submodule(parent),
            name,
            getattr(model.get_submodule(source_parent), source_name),
        )
    model.requires_grad_(False).eval()
    return model.to(device), tokenizer, config
