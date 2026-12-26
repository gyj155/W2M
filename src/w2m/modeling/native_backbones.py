"""InternVL3.5, Qwen3-VL and Qwen3.5 backbones for the shared mask decoder."""

import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, AutoTokenizer

from w2m.data.phrases import phrase_protocol, register_tokens

from .backbone import load_backbone
from .head import LoRALinear, SpatialHead, head_ffn_width
from .model import GroundedModel, aux32_weight
from .vocabulary import PhraseEmbedding, PhraseHead


class NativePhraseHead(PhraseHead):
    """Share both pretrained and added rows when the native model ties weights."""

    def __init__(self, base, embedding, token_ids, vocab_size, tied):
        # Tied output weights share the trainable input embeddings.
        nn.Module.__init__(self)
        if base.bias is not None:
            raise ValueError("Expected bias-free vocabulary projection")
        self.base = base
        self.added = vocab_size - base.weight.shape[0]
        self.register_buffer("row_ids", torch.tensor(token_ids), persistent=False)
        if tied:
            if base.weight is not embedding.base.weight:
                raise ValueError("Native vocabulary sharing was lost before adaptation")
            self.extra = embedding.extra
        else:
            from .vocabulary import initial_rows

            self.base.requires_grad_(False)
            self.extra = nn.Parameter(initial_rows(base.weight, token_ids))


def add_native_vocabulary(model, language, tokenizer):
    original = language.get_input_embeddings()
    output = language.get_output_embeddings()
    old_size = original.weight.shape[0]
    tied = original.weight is output.weight
    model.phrase_protocol = phrase_protocol(model.cfg)
    previous_tokens = tokenizer.get_vocab()
    model.token_ids = register_tokens(tokenizer, model.phrase_protocol)
    ids = list(model.token_ids.values())
    # Upstream Qwen vocabulary can contain padding rows beyond tokenizer length.
    vocab_size = max(old_size, len(tokenizer))
    embedding = PhraseEmbedding(original, ids, vocab_size)
    language.set_input_embeddings(embedding)
    language.set_output_embeddings(
        NativePhraseHead(output, embedding, ids, vocab_size, tied)
    )
    # New tokens can occupy padding rows inside the pretrained vocabulary.
    with torch.no_grad():
        for row, token in enumerate(model.token_ids):
            if token not in previous_tokens:
                embedding.extra[row].copy_(original.weight.detach().float().mean(0))
                if not tied:
                    language.get_output_embeddings().extra[row].copy_(
                        output.weight.detach().float().mean(0)
                    )
    model.vocabulary_audit = dict(
        protocol=model.phrase_protocol.__dict__,
        original_vocab_size=old_size,
        vocab_size=vocab_size,
        tokenizer_size=len(tokenizer),
        native_tied_weights=tied,
        other_output_rows_trainable=tied,
        added_rows=max(0, len(tokenizer) - old_size),
        rows=[
            dict(
                token=t,
                id=i,
                input_trainable=True,
                output_trainable=True,
                optimizer_group="new_vocab",
                initialization="pretrained"
                if t in previous_tokens
                else "original_vocab_mean",
            )
            for t, i in model.token_ids.items()
        ],
    )
    return tied


class NativeInternVL(GroundedModel):
    def add_vocabulary(self, tokenizer):
        add_native_vocabulary(self, self.native.language_model, tokenizer)
        self.image_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    def encode(self, batch):
        x = self.native.language_model.get_input_embeddings()(batch["input_ids"])
        positions = batch["image_positions"]
        indices = batch["image_indices"]
        if not len(batch["pixels"]):
            if (
                positions
                or indices
                or batch["spans"]
                or batch["input_ids"].eq(self.image_id).any()
            ):
                raise ValueError("Text-only batch contains image positions")
            return x, None
        visual, fine = self.native.visual(batch["pixels"])
        if len(positions) != len(indices) or set(indices) != set(range(len(visual))):
            raise ValueError("Incomplete InternVL image mapping")
        for image, (sample, start, end) in zip(indices, positions):
            if (
                end - start != 256
                or not batch["input_ids"][sample, start:end].eq(self.image_id).all()
            ):
                raise ValueError("Malformed InternVL image block")
            x[sample, start:end] = visual[image].to(x.dtype)
        return x, fine


class QwenGrounded(GroundedModel):
    def __init__(self, vlm, cfg):
        nn.Module.__init__(self)
        self.vlm = vlm.requires_grad_(False)
        self.cfg = cfg
        self.aux32_weight = aux32_weight(cfg)
        self.family = cfg["backbone_family"]
        rank, alpha, drop = (
            cfg["lora_rank"],
            cfg["lora_alpha"],
            cfg.get("lora_dropout", 0.05),
        )
        for root in (
            ()
            if cfg.get("merged_lora")
            else (vlm.model.language_model, vlm.model.visual.blocks)
        ):
            for name, module in list(root.named_modules()):
                if isinstance(module, nn.Linear):
                    parent, _, leaf = name.rpartition(".")
                    owner = root.get_submodule(parent) if parent else root
                    setattr(owner, leaf, LoRALinear(module, rank, alpha, drop))
        vlm.model.visual.merger.requires_grad_(True)
        if hasattr(vlm.model.visual, "deepstack_merger_list"):
            vlm.model.visual.deepstack_merger_list.requires_grad_(True)
        vlm.get_input_embeddings().requires_grad_(True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.get("seed", 42))
            self.head = SpatialHead(
                ffn=head_ffn_width(cfg),
                image_width=vlm.config.text_config.hidden_size,
                local_width=vlm.config.vision_config.hidden_size,
            )
        for p in self.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        vlm.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        vlm.model.visual.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.image_id = vlm.config.image_token_id

    def add_vocabulary(self, tokenizer):
        add_native_vocabulary(self, self.vlm, tokenizer)

    def language_logits(self, hidden):
        return self.vlm.lm_head(hidden)

    def generation_eos_ids(self, tokenizer):
        ids = self.vlm.generation_config.eos_token_id
        return set(ids if isinstance(ids, (list, tuple)) else [ids]) | {
            tokenizer.eos_token_id
        }

    def language_pass(self, batch, *, use_cache=False):
        ids = batch["input_ids"]
        native = self.vlm.model
        x = self.vlm.get_input_embeddings()(ids)
        fine = None
        kwargs = {}
        grid = None
        if len(batch["pixels"]):
            unique_grid = torch.tensor(
                [[1, 28, 28]] * len(batch["pixels"]), device=ids.device
            )
            visual = native.visual(
                batch["pixels"].flatten(0, 1).to(torch.bfloat16),
                grid_thw=unique_grid,
                return_dict=True,
            )
            n = len(batch["pixels"])
            raw = visual.last_hidden_state
            if raw.shape[0] != n * 784:
                raise ValueError(("unexpected_native_vision_grid", tuple(raw.shape)))
            # Native patch order groups 2x2 patches before the merger.
            raster = (
                raw.reshape(n, 14, 14, 2, 2, -1)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(n, 28, 28, -1)
            )
            fine = (
                F.interpolate(
                    raster.permute(0, 3, 1, 2).float(),
                    size=(32, 32),
                    mode="bilinear",
                    align_corners=False,
                )
                .flatten(2)
                .transpose(1, 2)
                .to(raw.dtype)
            )
            visual_tokens = visual.pooler_output.reshape(n, 196, -1)
            positions = batch["image_positions"]
            image_indices = batch["image_indices"]
            if len(positions) != len(image_indices) or set(image_indices) != set(
                range(n)
            ):
                raise ValueError("Incomplete native image mapping")
            ordered = sorted(zip(positions, image_indices))
            for (sample, start, end), image in ordered:
                if (
                    end - start != 196
                    or not ids[sample, start:end].eq(self.image_id).all()
                ):
                    raise ValueError("Malformed native image token block")
                x[sample, start:end] = visual_tokens[image].to(x.dtype)
            order = torch.tensor([i for _, i in ordered], device=ids.device)
            grid = unique_grid[order]
            if self.family == "qwen3_vl":
                kwargs["visual_pos_masks"] = ids.eq(self.image_id)
                kwargs["deepstack_visual_embeds"] = [
                    v.reshape(n, 196, -1)[order].flatten(0, 1)
                    for v in visual.deepstack_features
                ]
        elif batch["image_positions"] or batch["spans"] or ids.eq(self.image_id).any():
            raise ValueError("Image slots without image features")
        positions, delta = native.get_rope_index(
            ids,
            mm_token_type_ids=ids.eq(self.image_id).long(),
            image_grid_thw=grid,
            attention_mask=batch["attention_mask"],
        )
        if use_cache:
            self._generation_rope_delta = delta
        out = native.language_model(
            inputs_embeds=x,
            attention_mask=batch["attention_mask"],
            position_ids=positions,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return out, fine

    def decode_next(self, token, mask, cache):
        position = (
            (mask.long().sum(-1, keepdim=True) - 1 + self._generation_rope_delta)
            .unsqueeze(0)
            .expand(3, -1, -1)
        )
        return self.vlm.model.language_model(
            inputs_embeds=self.vlm.get_input_embeddings()(token),
            attention_mask=mask,
            position_ids=position,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )


class NativeImageTransform:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        from PIL import Image

        image = image.resize((448, 448), Image.Resampling.BICUBIC)
        result = self.processor(images=image, do_resize=False, return_tensors="pt")
        if result["image_grid_thw"].tolist() != [[1, 28, 28]]:
            raise ValueError("Native processor changed the fixed whole-image grid")
        return result["pixel_values"]


def native_tokenizer(weights, family):
    tokenizer = AutoTokenizer.from_pretrained(
        weights, local_files_only=True, use_fast=True, trust_remote_code=False
    )
    if family != "internvl3_5":
        processor = AutoProcessor.from_pretrained(
            weights, local_files_only=True, trust_remote_code=False
        )
        placeholder = "GROUNDED_INPUT_PLACEHOLDER"
        instruction = tokenizer.apply_chat_template(
            [dict(role="user", content=placeholder)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if instruction.count(placeholder) != 1:
            raise ValueError("Unexpected native chat template")
        instruction = (
            instruction.replace("{", "{{")
            .replace("}", "}}")
            .replace(placeholder, "{input}")
        )
        tokenizer._grounded_native = dict(
            image_token="<|image_pad|>",
            image_count=196,
            image_start="<|vision_start|>",
            image_end="<|vision_end|>",
            instruction=instruction,
            stop="<|im_end|>",
            transform=NativeImageTransform(processor.image_processor),
        )
    return tokenizer


def load_native_model(cfg, device="cpu"):
    if cfg.get("initial_checkpoint"):
        raise ValueError("Backbone expansion must start from original weights")
    if phrase_protocol(cfg).version != "sa2va_v2" or aux32_weight(cfg) != 0:
        raise ValueError(
            "Native backbones require the <p> protocol and zero auxiliary mask loss"
        )
    torch.manual_seed(cfg.get("seed", 42))
    weights = Path(cfg["weights"])
    tokenizer = native_tokenizer(weights, cfg["backbone_family"])
    if cfg["backbone_family"] == "internvl3_5":
        native, audit = load_backbone(weights)
        model = NativeInternVL(native, cfg)
    else:
        from transformers import (
            Qwen3_5ForConditionalGeneration,
            Qwen3VLForConditionalGeneration,
        )

        cls = (
            Qwen3VLForConditionalGeneration
            if cfg["backbone_family"] == "qwen3_vl"
            else Qwen3_5ForConditionalGeneration
        )
        native, loading = cls.from_pretrained(
            weights,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        if (
            loading.get("missing_keys")
            or loading.get("unexpected_keys")
            or loading.get("mismatched_keys")
        ):
            raise ValueError(("native_weight_load_mismatch", loading))
        model = QwenGrounded(native, cfg)
        classes = dict(
            adapter=QwenGrounded,
            visual=type(native.model.visual),
            language=type(native.model.language_model),
        )
        paths = {k: str(Path(inspect.getfile(v)).resolve()) for k, v in classes.items()}
        audit = dict(
            weights=str(weights),
            source_paths=paths,
            source_sha256={
                k: hashlib.sha256(Path(v).read_bytes()).hexdigest()
                for k, v in paths.items()
            },
            native_loading=json.loads(json.dumps(loading, default=list)),
        )
    model.add_vocabulary(tokenizer)
    audit.update(
        backbone_family=cfg["backbone_family"],
        weight_revision=cfg["weight_revision"],
        head_ffn_width=head_ffn_width(cfg),
        head_numel=sum(p.numel() for p in model.head.parameters()),
        token_ids=model.token_ids,
        vocabulary=model.vocabulary_audit,
        spatial_branch_resample="28_to_32_bilinear"
        if cfg["backbone_family"] != "internvl3_5"
        else None,
    )
    audit["package_versions"] = {}
    for package in [
        "torch",
        "transformers",
        "peft",
        "flash-linear-attention",
        "fla-core",
    ]:
        try:
            audit["package_versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            audit["package_versions"][package] = None
    return model.to(device), tokenizer, audit
