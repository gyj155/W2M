"""W2M segmentation from spatial features and language hidden states."""

import math

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer

from w2m.data.phrases import (
    IMAGE_CONTEXT,
    parse_spans,
    phrase_protocol,
    register_tokens,
)

from .backbone import load_backbone
from .head import LoRALinear, SpatialHead, head_ffn_width
from .losses import area_targets, mask_losses, weighted_bce
from .vocabulary import PhraseEmbedding, PhraseHead


def aux32_weight(cfg):
    value = cfg.get("aux32_weight", 0.5)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("aux32_weight must be finite and nonnegative")
    return float(value)


class ExtendedEmbedding(nn.Module):
    def __init__(self, base, count):
        super().__init__()
        self.base = base
        self.old_size, self.embedding_dim = base.weight.shape
        mean = base.weight.detach().float().mean(0)
        self.extra = nn.Parameter(mean.repeat(count, 1).clone())

    def forward(self, ids):
        old = ids < self.old_size
        original = self.base(ids.clamp_max(self.old_size - 1))
        added = F.embedding((ids - self.old_size).clamp_min(0), self.extra).to(
            original.dtype
        )
        return torch.where(old[..., None], original, added)


class ExtendedHead(nn.Module):
    def __init__(self, base, count):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.extra = nn.Parameter(
            base.weight.detach().float().mean(0).repeat(count, 1).clone()
        )

    def forward(self, hidden):
        old = self.base(hidden.to(self.base.weight.dtype))
        new = F.linear(hidden.to(self.extra.dtype), self.extra).to(old.dtype)
        return torch.cat((old, new), -1)


class GroundedModel(nn.Module):
    def __init__(self, native, cfg):
        super().__init__()
        self.native = native.requires_grad_(False)
        self.cfg = cfg
        self.aux32_weight = aux32_weight(cfg)
        rank, alpha, drop = (
            cfg.get("lora_rank", 256),
            cfg.get("lora_alpha", 512),
            cfg.get("lora_dropout", 0.05),
        )
        if not cfg.get("merged_lora"):
            for layer in native.language_model.model.layers:
                for owner, names in (
                    (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                    (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
                ):
                    for name in names:
                        setattr(
                            owner,
                            name,
                            LoRALinear(getattr(owner, name), rank, alpha, drop),
                        )
            native.vision_model = get_peft_model(
                native.vision_model,
                LoraConfig(
                    r=rank,
                    lora_alpha=alpha,
                    lora_dropout=drop,
                    target_modules=["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"],
                ),
            )
        native.mlp1.requires_grad_(True)
        native.language_model.get_input_embeddings().requires_grad_(True)
        self.head = SpatialHead(
            ffn=head_ffn_width(cfg),
            image_width=native.language_model.config.hidden_size,
            local_width=native.config["vision_config"]["hidden_size"],
        )
        for p in self.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        native.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        # Reentrant checkpointing requires a gradient on the ViT input embeddings.
        if not cfg.get("merged_lora"):
            native.vision_model.get_base_model().embeddings.register_forward_hook(
                lambda module, inputs, output: output.requires_grad_(True)
                if module.training
                else output
            )

    def add_vocabulary(self, tokenizer):
        old_size = self.native.language_model.get_input_embeddings().weight.shape[0]
        if len(tokenizer) != old_size:
            raise ValueError(("original_vocab_mismatch", len(tokenizer), old_size))
        self.phrase_protocol = phrase_protocol(self.cfg)
        self.token_ids = register_tokens(tokenizer, self.phrase_protocol)
        count = len(tokenizer) - old_size
        if self.phrase_protocol.version == "legacy_v1":
            self.native.language_model.set_input_embeddings(
                ExtendedEmbedding(
                    self.native.language_model.get_input_embeddings(), count
                )
            )
            self.native.language_model.set_output_embeddings(
                ExtendedHead(self.native.language_model.get_output_embeddings(), count)
            )
        else:
            ids = list(self.token_ids.values())
            self.native.language_model.set_input_embeddings(
                PhraseEmbedding(
                    self.native.language_model.get_input_embeddings(),
                    ids,
                    len(tokenizer),
                )
            )
            self.native.language_model.set_output_embeddings(
                PhraseHead(
                    self.native.language_model.get_output_embeddings(),
                    ids,
                    len(tokenizer),
                )
            )
        self.vocabulary_audit = dict(
            protocol=self.phrase_protocol.__dict__,
            original_vocab_size=old_size,
            vocab_size=len(tokenizer),
            added_rows=count,
            rows=[
                dict(
                    token=token,
                    id=idx,
                    initialization="pretrained"
                    if idx < old_size
                    else "original_vocab_mean",
                    input_trainable=True,
                    output_trainable=True,
                    optimizer_group="new_vocab",
                )
                for token, idx in self.token_ids.items()
            ],
            other_output_rows_trainable=False,
        )
        self.native.language_model.config.vocab_size = len(tokenizer)
        self.image_id = tokenizer.convert_tokens_to_ids(IMAGE_CONTEXT)

    def encode(self, batch):
        x = self.native.language_model.get_input_embeddings()(batch["input_ids"])
        positions = batch["image_positions"]
        image_indices = batch.get("image_indices", list(range(len(positions))))
        if len(batch["pixels"]) == 0:
            if (
                positions
                or image_indices
                or batch["spans"]
                or batch["input_ids"].eq(self.image_id).any()
            ):
                raise ValueError(
                    "Text-only batch cannot contain image slots or mask spans"
                )
            dtype = self.native.language_model.model.layers[
                0
            ].input_layernorm.weight.dtype
            return x.to(dtype), None
        visual, fine = self.native.visual(batch["pixels"])
        x = x.to(visual.dtype).clone()
        if len(positions) != len(image_indices):
            raise ValueError("Image position/index count mismatch")
        if set(image_indices) != set(range(len(visual))):
            raise ValueError("Image slots do not cover encoded images")
        for image_index, (sample, start, end) in zip(image_indices, positions):
            if (
                end - start != 256
                or not batch["input_ids"][sample, start:end].eq(self.image_id).all()
            ):
                raise ValueError("Malformed image token block")
            x[sample, start:end] = visual[image_index].to(x.dtype)
        return x, fine

    def decode_spans(self, hidden, fine, spans):
        if spans and fine is None:
            raise ValueError("Mask decoding requires an image")
        predictions = []
        for span in spans:
            a, b = span["start"], span["end"]
            if a >= b:
                raise ValueError("Empty description cannot condition a mask")
            text = hidden[span["sample"] : span["sample"] + 1, a:b]
            if "indices" in span:
                text = hidden[span["sample"] : span["sample"] + 1, span["indices"]]
            valid = torch.ones(text.shape[:2], dtype=torch.bool, device=text.device)
            grid = fine[span["image"] : span["image"] + 1]
            logits = self.head(text, valid, grid)
            predictions.append(logits[0])
        return predictions

    def language_pass(self, batch, *, use_cache=False):
        x, fine = self.encode(batch)
        output = self.native.language_model.model(
            inputs_embeds=x,
            attention_mask=batch["attention_mask"],
            use_cache=use_cache,
            return_dict=True,
        )
        return output, fine

    def language_logits(self, hidden):
        return self.native.language_model.lm_head(hidden)

    def decode_next(self, token, mask, cache):
        return self.native.language_model.model(
            input_ids=token,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )

    def generation_eos_ids(self, tokenizer):
        return {tokenizer.eos_token_id}

    def forward(self, batch):
        output, fine = self.language_pass(batch)
        hidden = output.last_hidden_state
        # Project supervised positions to avoid allocating full-sequence logits.
        targets = batch["labels"][:, 1:]
        active = targets != -100
        token_losses = hidden.new_zeros(targets.shape, dtype=torch.float32)
        if active.any():
            selected = hidden[:, :-1][active]
            labels = targets[active]
            chunk = self.cfg.get("language_loss_chunk_size", 0)
            if chunk:
                from torch.utils.checkpoint import checkpoint

                def token_ce(states, ids):
                    return F.cross_entropy(
                        self.language_logits(states).float(), ids, reduction="none"
                    )

                token_losses[active] = torch.cat(
                    [
                        checkpoint(
                            token_ce,
                            selected[i : i + chunk],
                            labels[i : i + chunk],
                            use_reentrant=False,
                        )
                        for i in range(0, len(labels), chunk)
                    ]
                )
            else:
                token_losses[active] = F.cross_entropy(
                    self.language_logits(selected).float(), labels, reduction="none"
                )
        ce = token_losses.sum(1) / active.sum(1).clamp_min(1)
        predictions = self.decode_spans(hidden, fine, batch["spans"])
        mask_sums = [
            hidden.new_zeros((), dtype=torch.float32) for _ in range(len(hidden))
        ]
        mask_counts = [0] * len(hidden)
        components = []
        for pred, span, gt in zip(predictions, batch["spans"], batch["masks"]):
            bce, dice = mask_losses(pred[None], gt[None])
            if self.aux32_weight:
                t, w = area_targets(gt[None], 32)
                aux = weighted_bce(pred[None], t, w)
            else:
                aux = bce.new_zeros(1)
            value = 2 * bce[0] + 0.5 * dice[0] + self.aux32_weight * aux[0]
            s = span["sample"]
            mask_sums[s] = mask_sums[s] + value
            mask_counts[s] += 1
            components.append(torch.stack((bce[0], dice[0], aux[0])))
        mask_loss = torch.stack([v / max(1, n) for v, n in zip(mask_sums, mask_counts)])
        weights = batch.get("sample_weights", torch.ones_like(ce))
        total = (
            (
                self.cfg.get("ce_weight", 1.0) * ce
                + self.cfg.get("mask_weight", 1.0) * mask_loss
            )
            * weights
        ).mean()
        return dict(
            loss=total,
            ce=ce.mean().detach(),
            mask_loss=mask_loss.mean().detach(),
            predictions=predictions,
            mask_components=torch.stack(components).mean(0).detach()
            if components
            else None,
        )

    @torch.no_grad()
    def segment(self, batch):
        """Predict masks from question spans in a single forward pass."""
        self.eval()
        output, fine = self.language_pass(batch)
        hidden = output.last_hidden_state
        return self.decode_spans(hidden, fine, batch["spans"])

    @torch.no_grad()
    def generate(self, batch, tokenizer, max_new_tokens=256):
        if len(batch["input_ids"]) != 1:
            raise ValueError(
                "Initial generation implementation supports one conversation at a time"
            )
        self.eval()
        mask = batch["attention_mask"]
        out, fine = self.language_pass(batch, use_cache=True)
        cache = out.past_key_values
        last = out.last_hidden_state[:, -1]
        generated, states = [], []
        terminated = False
        stop = tokenizer.encode(batch["stop_text"], add_special_tokens=False)
        eos_ids = self.generation_eos_ids(tokenizer)
        for _ in range(max_new_tokens):
            token = int(self.language_logits(last).argmax(-1).item())
            generated.append(token)
            mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
            # Read each generated token state after its own decoding step.
            out = self.decode_next(
                torch.tensor([[token]], device=batch["input_ids"].device), mask, cache
            )
            cache, last = out.past_key_values, out.last_hidden_state[:, -1]
            states.append(last)
            # Adjacent punctuation can change how the stop string is tokenized.
            decoded = tokenizer.decode(generated, skip_special_tokens=False)
            if (
                (stop and generated[-len(stop) :] == stop)
                or batch["stop_text"] in decoded
                or token in eos_ids
            ):
                terminated = True
                break
        parse_error = None
        try:
            protocol = phrase_protocol(self.cfg)
            spans = (
                parse_spans(
                    generated,
                    self.token_ids[protocol.start],
                    self.token_ids[protocol.end],
                )
                if batch.get("grounding_enabled", [True])[0]
                else []
            )
            if protocol.version == "sa2va_v2" and any(
                not tokenizer.decode(
                    generated[s.start : s.end], skip_special_tokens=False
                ).strip()
                for s in spans
            ):
                raise ValueError("Whitespace-only generated phrase")
        except ValueError as e:
            spans, parse_error = [], str(e)
        descriptions = []
        predictions = []
        if spans and fine is None:
            spans, parse_error = [], "Grounded description generated without an image"
        if states:
            hidden = torch.stack(states, 1)
            spec = [
                dict(
                    sample=0,
                    start=s.start,
                    end=s.end,
                    image=batch["original_image_indices"][0],
                )
                for s in spans
            ]
            predictions = self.decode_spans(hidden, fine, spec)
            descriptions = [
                tokenizer.decode(generated[s.start : s.end], skip_special_tokens=False)
                for s in spans
            ]
        return dict(
            text=tokenizer.decode(generated, skip_special_tokens=False),
            token_ids=generated,
            descriptions=descriptions,
            predictions=predictions,
            parse_error=parse_error,
            terminated=terminated,
            truncated=not terminated,
        )


def load_model(cfg, device="cpu"):
    if cfg.get("backbone_family") in ("internvl3_5", "qwen3_vl", "qwen3_5"):
        from .native_backbones import load_native_model

        return load_native_model(cfg, device)
    torch.manual_seed(cfg.get("seed", 42))
    native, audit = load_backbone(cfg["weights"])
    model = GroundedModel(native, cfg)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["weights"], local_files_only=True, use_fast=True, trust_remote_code=False
    )
    model.add_vocabulary(tokenizer)
    return model.to(device), tokenizer, audit
