"""Export a complete W2M inference checkpoint with both sets of LoRA weights folded."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import save_torch_state_dict
from torch import nn

from w2m.data.phrases import phrase_protocol
from w2m.inference.checkpoint import load_for_inference
from w2m.modeling.head import LoRALinear

TOKENIZER_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
    "tokenizer.model",
    "preprocessor_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "chat_template.json",
    "video_preprocessor_config.json",
)
ARCHITECTURE_FIELDS = (
    "backbone_family",
    "weight_repo",
    "weight_revision",
    "head_ffn_width",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
    "aux32_weight",
    "template",
    "history_mode",
    "max_length",
    "language_loss_chunk_size",
)


@torch.no_grad()
def fold_adapters(model):
    counts = {"language": 0, "vision": 0}
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            base = module.base
            updates = [(module.B, module.A, module.scale)]
        elif hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            if module.disable_adapters or module.merged or module.fan_in_fan_out:
                raise ValueError(f"Unsupported adapter layout in {name}")
            base = module.base_layer
            updates = []
            for key in module.active_adapters:
                a, b = module.lora_A[key], module.lora_B[key]
                if module.use_dora[key] or a.bias is not None or b.bias is not None:
                    raise ValueError(f"Unsupported adapter in {name}")
                updates.append((b.weight, a.weight, module.scaling[key]))
        else:
            continue
        if not isinstance(base, nn.Linear):
            raise TypeError(name)
        weight = base.weight.detach().to(torch.float32, copy=True)
        for b, a, scale in updates:
            weight.add_(b.float() @ a.float(), alpha=float(scale))
        if not weight.isfinite().all():
            raise ValueError(f"Nonfinite merged weight in {name}")
        base.weight.copy_(weight)
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, base)
        side = (
            "vision"
            if name.startswith(("native.vision_model.", "vlm.model.visual."))
            else "language"
        )
        counts[side] += 1
    if min(counts.values()) == 0:
        raise ValueError(f"Missing adapters on one side: {counts}")
    if hasattr(model, "native"):
        model.native.vision_model = model.native.vision_model.get_base_model()
    return counts


def export_checkpoint(base, checkpoint, output, device):
    if output.exists():
        raise FileExistsError(output)
    saved = torch.load(checkpoint, weights_only=False, mmap=True, map_location="cpu")
    cfg = dict(saved["contract"]["config"], weights=str(base), initial_checkpoint=None)
    del saved
    print(f"Loading {cfg['weight_repo']}", flush=True)
    model, _, audit = load_for_inference(cfg, checkpoint, device)
    counts = fold_adapters(model)
    print(f"Folded {counts}", flush=True)
    state = model.state_dict()
    if any("lora_" in key.lower() or key.endswith((".A", ".B")) for key in state):
        raise ValueError("Residual adapter weights in export")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "model"
        tokenizer = stage / "processor"
        tokenizer.mkdir(parents=True)
        processor_source = base / "processor" if (base / "w2m.json").is_file() else base
        for name in TOKENIZER_FILES:
            if (processor_source / name).is_file():
                shutil.copyfile(processor_source / name, tokenizer / name)
        config = {key: cfg[key] for key in ARCHITECTURE_FIELDS if key in cfg}
        config.update(
            phrase_protocol=vars(phrase_protocol(cfg)),
            merged_lora=True,
            format_version=1,
            fold_counts=counts,
            step=audit["adapter_step"],
            head_ffn_width=audit["head_ffn_width"],
        )
        # Store tied weights once and record their aliases.
        seen, aliases, tensors = {}, {}, {}
        for key, tensor in state.items():
            ident = (tensor.data_ptr(), tensor.shape, tensor.stride())
            if ident in seen:
                aliases[key] = seen[ident]
            else:
                seen[ident] = key
                tensors[key] = tensor.detach().cpu().contiguous()
        config["aliases"] = aliases
        save_torch_state_dict(tensors, stage, max_shard_size="2GB")
        (stage / "w2m.json").write_text(json.dumps(config, indent=2) + "\n")
        stage.rename(output)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    export_checkpoint(args.backbone, args.checkpoint, args.output, args.device)


if __name__ == "__main__":
    main()
