"""Load the InternVL vision encoder and Qwen2 language model."""

import hashlib
import inspect
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from w2m.vendor.internvl.configuration_intern_vit import InternVisionConfig
from w2m.vendor.internvl.modeling_intern_vit import InternVisionModel


class Backbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        architecture = config["llm_config"]["architectures"]
        if architecture == ["Qwen3ForCausalLM"]:
            from transformers import Qwen3Config, Qwen3ForCausalLM

            language_config, language_class = Qwen3Config, Qwen3ForCausalLM
        elif architecture == ["Qwen2ForCausalLM"]:
            language_config, language_class = Qwen2Config, Qwen2ForCausalLM
        else:
            raise ValueError(
                "Unsupported InternVL language architecture: " + str(architecture)
            )
        if config["ps_version"] != "v2" or config["downsample_ratio"] != 0.5:
            raise ValueError("Expected original v2 2x2 pixel shuffle")
        vc = InternVisionConfig(**config["vision_config"])
        vc.use_flash_attn = False
        lc = language_config(**config["llm_config"])
        lc._attn_implementation = "sdpa"
        self.vision_model = InternVisionModel(vc)
        self.language_model = language_class(lc)
        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vc.hidden_size * 4),
            nn.Linear(vc.hidden_size * 4, lc.hidden_size),
            nn.GELU(),
            nn.Linear(lc.hidden_size, lc.hidden_size),
        )
        self.select_layer = config.get("select_layer", -1)

    def visual(self, pixels):
        hidden = self.vision_model(
            pixels, output_hidden_states=self.select_layer != -1, return_dict=True
        )
        fine = (
            hidden.last_hidden_state
            if self.select_layer == -1
            else hidden.hidden_states[self.select_layer]
        )[:, 1:]
        n, count, c = fine.shape
        if count != 1024:
            raise ValueError("Current C requires one 448px tile, 32x32 grid per image")
        # InternVL pixel shuffle v2 ordering.
        x = fine.reshape(n, 32, 32, c).view(n, 32, 16, c * 2)
        x = x.permute(0, 2, 1, 3).contiguous().view(n, 16, 16, c * 4)
        x = x.permute(0, 2, 1, 3).contiguous()
        return self.mlp1(x.reshape(n, 256, c * 4)), fine


def load_backbone(weights, dtype=torch.bfloat16):
    weights = Path(weights)
    config = json.loads((weights / "config.json").read_text())
    with init_empty_weights():
        model = Backbone(config)
    expected = set(model.state_dict())
    index = weights / "model.safetensors.index.json"
    files = (
        sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if index.exists()
        else ["model.safetensors"]
    )
    state, excluded = {}, []
    for file in files:
        with safe_open(weights / file, framework="pt", device="cpu") as stream:
            for key in stream.keys():
                if key in expected:
                    state[key] = stream.get_tensor(key).to(dtype)
                elif key.startswith(("grounding_encoder.", "text_hidden_fcs.")):
                    excluded.append(key)
                else:
                    raise ValueError("Unexpected upstream tensor: " + key)
    model.load_state_dict(state, strict=True, assign=True)
    # Rebuild non-persistent rotary buffers after loading meta tensors.
    if config["llm_config"]["architectures"] == ["Qwen3ForCausalLM"]:
        from transformers.models.qwen3.modeling_qwen3 import (
            Qwen3RotaryEmbedding as RotaryEmbedding,
        )
    else:
        from transformers.models.qwen2.modeling_qwen2 import (
            Qwen2RotaryEmbedding as RotaryEmbedding,
        )
    model.language_model.model.rotary_emb = RotaryEmbedding(model.language_model.config)
    for name, buffer in model.named_buffers():
        if buffer.is_meta:
            raise ValueError("Unmaterialized buffer: " + name)
    paths = {
        name: str(Path(inspect.getfile(cls)).resolve())
        for name, cls in [
            ("backbone", Backbone),
            ("vision", InternVisionModel),
            ("language", type(model.language_model)),
        ]
    }
    audit = dict(
        weights=str(weights),
        config_sha256=hashlib.sha256(
            (weights / "config.json").read_bytes()
        ).hexdigest(),
        source_paths=paths,
        source_sha256={
            k: hashlib.sha256(Path(v).read_bytes()).hexdigest()
            for k, v in paths.items()
        },
        loaded_tensors=len(state),
        excluded_sam_tensors=len(excluded),
    )
    return model, audit
