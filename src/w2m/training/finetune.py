"""Initialize fine-tuning from a released model."""

from pathlib import Path

import torch
from transformers import AutoTokenizer

from w2m.modeling.native_backbones import native_tokenizer
from w2m.pretrained import load_pretrained


def start_finetune(checkpoint, cfg):
    """Attach fresh adapters to a fused model and preserve both learned phrase rows."""
    previous, _, saved = load_pretrained(checkpoint, "cpu")
    if (cfg["weight_repo"], cfg["weight_revision"]) != (
        saved["weight_repo"],
        saved["weight_revision"],
    ):
        raise ValueError(
            "Fine-tuning configuration does not match the checkpoint backbone"
        )
    upstream = getattr(previous, "vlm", None)
    language = upstream if upstream is not None else previous.native.language_model
    inputs, outputs = language.get_input_embeddings(), language.get_output_embeddings()
    language.set_input_embeddings(inputs.base)
    language.set_output_embeddings(outputs.base)
    processor = Path(checkpoint) / "processor"
    family = cfg.get("backbone_family")
    tokenizer = (
        native_tokenizer(processor, family)
        if family in ("internvl3_5", "qwen3_vl", "qwen3_5")
        else AutoTokenizer.from_pretrained(processor, local_files_only=True)
    )
    torch.manual_seed(cfg["seed"])
    model = type(previous)(upstream if upstream is not None else previous.native, cfg)
    model.add_vocabulary(tokenizer)
    model.head.load_state_dict(previous.head.state_dict())
    with torch.no_grad():
        language.get_input_embeddings().extra.copy_(inputs.extra)
        language.get_output_embeddings().extra.copy_(outputs.extra)
    return model, tokenizer
