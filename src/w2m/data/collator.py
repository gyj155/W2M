"""Batch conversations and align token spans with masks."""

import torch
from PIL import Image
from torchvision import transforms as T

from .masks import TrainingMaskCache, target_tensor
from .phrases import (
    IMAGE_CONTEXT,
    mark_phrases,
    normalize_prompt,
    parse_spans,
    phrase_protocol,
    tokenizer_protocol,
)
from .records import decode_target, resolve_asset

TEMPLATES = {
    "phi3_chat": ("<|user|>\n{input}<|end|>\n<|assistant|>\n", "<|end|>"),
    "internvl2_5": (
        "<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n",
        "<|im_end|>",
    ),
    "qwen2_chat": (
        "<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n",
        "<|im_end|>",
    ),
}


class ConversationCollator:
    def __init__(
        self,
        tokenizer,
        roots,
        template="phi3_chat",
        max_length=4096,
        history_mode="text",
        *,
        gt_max_edge=None,
        mask_cache=None,
        normalize_prompts=False,
        protocol=None,
    ):
        self.tokenizer, self.roots = tokenizer, roots
        self.instruction, self.stop = TEMPLATES[template]
        self.normalize_prompts = normalize_prompts
        self.max_length = max_length
        if history_mode != "text":
            raise ValueError("W2M uses text history")
        if gt_max_edge is not None and (
            type(gt_max_edge) is not int or gt_max_edge < 1
        ):
            raise ValueError("gt_max_edge must be a positive integer or null")
        self.gt_max_edge = gt_max_edge
        if mask_cache and (gt_max_edge is None or history_mode != "text"):
            raise ValueError(
                "Resized mask cache requires explicit training limit and text history"
            )
        self.mask_cache = (
            TrainingMaskCache(mask_cache, gt_max_edge) if mask_cache else None
        )
        self.protocol = (
            tokenizer_protocol(tokenizer)
            if protocol is None
            else phrase_protocol(protocol)
        )
        if self.protocol != tokenizer_protocol(tokenizer):
            raise ValueError("Collator/tokenizer phrase protocol mismatch")
        self.start_id = tokenizer.convert_tokens_to_ids(self.protocol.start)
        self.end_id = tokenizer.convert_tokens_to_ids(self.protocol.end)
        self.image_id = tokenizer.convert_tokens_to_ids(IMAGE_CONTEXT)
        self.transform = T.Compose(
            [
                T.Resize((448, 448), interpolation=T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )
        native = getattr(tokenizer, "_grounded_native", {})
        self.image_count = native.get("image_count", 256)
        self.image_token = native.get("image_token", IMAGE_CONTEXT)
        self.image_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.image_token_string = (
            native.get("image_start", "<img>")
            + self.image_token * self.image_count
            + native.get("image_end", "</img>")
        )
        self.instruction = native.get("instruction", self.instruction)
        self.stop = native.get("stop", self.stop)
        self.transform = native.get("transform", self.transform)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def training_target(self, target, image_asset, size):
        cached = (
            self.mask_cache.get(image_asset, target, size) if self.mask_cache else None
        )
        return decode_target(target, size, self.roots) if cached is None else cached

    def inspect_records(self, records):
        """Compute training sequence lengths and span counts from record metadata."""
        return self(records, _metadata_only=True)

    def __call__(
        self, records, *, generation=False, predicted_history=None, _metadata_only=False
    ):
        if _metadata_only and generation:
            raise ValueError("Metadata inspection is training-only")
        if any("independent_queries" in record for record in records):
            if generation:
                raise ValueError("Generate one independent query at a time")
            expanded = []
            sizes = []
            for record in records:
                branches = record.get("independent_queries", [None])
                if not branches:
                    raise ValueError("Empty independent query group")
                sizes.extend([len(branches)] * len(branches))
                for j, branch in enumerate(branches):
                    if branch is None:
                        expanded.append(record)
                    else:
                        child = {
                            k: v
                            for k, v in record.items()
                            if k != "independent_queries"
                        }
                        child.update(
                            uid=record["uid"] + f"/query{j}", messages=[branch]
                        )
                        expanded.append(child)
            batch = self(expanded, generation=False, _metadata_only=_metadata_only)
            if _metadata_only:
                batch["record_count"] = len(records)
                return batch
            batch["sample_weights"] = torch.tensor(
                [len(expanded) / (len(records) * n) for n in sizes]
            )
            return batch
        images, image_positions, originals, seqs, labs, spans, masks = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        original_by_asset = {}
        decoded_images = {}
        for sample, record in enumerate(records):
            image, original = None, None
            if record.get("image") is not None:
                asset = resolve_asset(record["image"], self.roots)
                image = None
                if not _metadata_only:
                    if str(asset) not in decoded_images:
                        with Image.open(asset) as source:
                            decoded_images[str(asset)] = source.convert("RGB")
                    image = decoded_images[str(asset)]
                if str(asset) not in original_by_asset:
                    original_by_asset[str(asset)] = len(images)
                    images.append(None if _metadata_only else self.transform(image))
                original = original_by_asset[str(asset)]
            elif record.get("task") != "vqa" or any(
                m.get(k)
                for m in record["messages"]
                for k in ("groundings", "readouts", "history")
            ):
                raise ValueError("Only ungrounded VQA/text records may omit the image")
            originals.append(original)
            ids, labels, objects = [], [], {}
            messages = record["messages"]
            if not messages or messages[0]["role"] != "user":
                raise ValueError("Conversation must start with user")
            for mi, message in enumerate(messages):
                if message["role"] != ("user" if mi % 2 == 0 else "assistant"):
                    raise ValueError("Expected alternating user/assistant messages")
                if message["role"] == "user":
                    if (
                        self.normalize_prompts
                        and message.get("task", record.get("task")) != "vqa"
                    ):
                        message = normalize_prompt(message, self.protocol)
                    text = message["content"]
                    visual_ids = []
                    if mi == 0 and original is not None:
                        text = (
                            "<image>\n"
                            if record.get("prompt_style") == "legacy_seg"
                            else "Original image:\n<image>\n"
                        ) + text
                        visual_ids.append(original)
                    history = message.get("history", [])
                    if any(oid not in objects for oid in history):
                        raise ValueError(
                            "History reference points outside prior completed turns"
                        )
                    if history:
                        text += (
                            "\nPrevious region references: " + ", ".join(history) + "."
                        )
                    if text.count("<image>") != len(visual_ids):
                        raise ValueError("Image marker mismatch")
                    token_string = self.image_token_string
                    prompt = self.instruction.format(
                        input=text.replace("<image>", token_string)
                    )
                    part = self.encode(prompt)
                    base = len(ids)
                    readouts = message.get("readouts", [])
                    if readouts:
                        content = message["content"]
                        offset = prompt.find(content)
                        if offset < 0 or prompt.find(content, offset + 1) >= 0:
                            raise ValueError(
                                "Question readout content is absent or ambiguous"
                            )
                        encoded = self.tokenizer(
                            prompt,
                            add_special_tokens=False,
                            return_offsets_mapping=True,
                        )
                        if encoded["input_ids"] != part:
                            raise ValueError("Offset tokenization mismatch")
                        for ri, region in enumerate(readouts):
                            if not 0 <= region["start"] < region["end"] <= len(content):
                                raise ValueError("Invalid question bounds")
                            a, b = offset + region["start"], offset + region["end"]
                            covered = [
                                j
                                for j, (x, y) in enumerate(encoded["offset_mapping"])
                                if y > a and x < b and y > x
                            ]
                            if not covered:
                                raise ValueError("Empty question token readout")
                            spans.append(
                                dict(
                                    sample=sample,
                                    start=base + covered[0],
                                    end=base + covered[-1] + 1,
                                    image=original,
                                    object_id=region["id"],
                                    turn=mi // 2,
                                )
                            )
                            if region.get("mode") == "all_nonimage_tokens":
                                if (
                                    mi
                                    or len(messages) != 1
                                    or record.get("prompt_style") != "legacy_seg"
                                ):
                                    raise ValueError(
                                        "Legacy readout requires one independent question"
                                    )
                                spans[-1]["indices"] = [
                                    base + j
                                    for j, token in enumerate(part)
                                    if token != self.image_id
                                ]
                            if not generation:
                                masks.append(
                                    None
                                    if _metadata_only
                                    else target_tensor(
                                        self.training_target(
                                            region["target"],
                                            record["image"],
                                            image.size,
                                        ),
                                        self.gt_max_edge,
                                    )
                                )
                    slots = [i for i, t in enumerate(part) if t == self.image_id]
                    if len(slots) != self.image_count * len(visual_ids):
                        raise ValueError("Image tokenization mismatch")
                    for k, vi in enumerate(visual_ids):
                        block = slots[k * self.image_count : (k + 1) * self.image_count]
                        if block != list(range(block[0], block[0] + self.image_count)):
                            raise ValueError("Noncontiguous image block")
                        image_positions.append(
                            (vi, sample, base + block[0], base + block[-1] + 1)
                        )
                    ids += part
                    labels += [-100] * len(part)
                else:
                    regions = sorted(
                        message.get("groundings", []), key=lambda r: r["start"]
                    )
                    # In VQA answers, <p> can be literal HTML.
                    plain_vqa = (
                        self.protocol.version == "sa2va_v2"
                        and message.get("task", record.get("task")) == "vqa"
                    )
                    if plain_vqa and regions:
                        raise ValueError("VQA cannot carry phrase-mask annotations")
                    text = (
                        message["content"]
                        if plain_vqa
                        else mark_phrases(message["content"], regions, self.protocol)
                    )
                    part = self.encode(text + self.stop + "\n")
                    base = len(ids)
                    found = (
                        []
                        if plain_vqa
                        else parse_spans(part, self.start_id, self.end_id)
                    )
                    if len(found) != len(regions):
                        raise ValueError("Description-mask count mismatch")
                    for region, span in zip(regions, found):
                        oid = region["id"]
                        if oid in objects:
                            raise ValueError("Object occurrence IDs must be unique")
                        if generation:
                            objects[oid] = None
                        else:
                            target = (
                                None
                                if _metadata_only
                                else self.training_target(
                                    region["target"], record["image"], image.size
                                )
                            )
                            objects[oid] = target
                        if not generation:
                            spans.append(
                                dict(
                                    sample=sample,
                                    start=base + span.start,
                                    end=base + span.end,
                                    image=original,
                                    object_id=oid,
                                    turn=mi // 2,
                                )
                            )
                            masks.append(
                                None
                                if _metadata_only
                                else target_tensor(target, self.gt_max_edge)
                            )
                    ids += part
                    labels += [-100] * len(part) if generation else part
            if generation and messages[-1]["role"] != "user":
                raise ValueError("Generation prompt must end at user turn")
            if len(ids) > self.max_length:
                raise ValueError(
                    ("conversation_too_long", record["uid"], len(ids), self.max_length)
                )
            seqs.append(ids)
            labs.append(labels)
        if _metadata_only:
            return dict(
                record_count=len(records),
                sequence_lengths=list(map(len, seqs)),
                supervised_tokens=[sum(t != -100 for t in row) for row in labs],
                mask_count=len(masks),
                image_count=len(images),
                spans=spans,
            )
        length = max(map(len, seqs))
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        input_ids = torch.full((len(seqs), length), pad, dtype=torch.long)
        labels = torch.full_like(input_ids, -100)
        valid = torch.zeros_like(input_ids, dtype=torch.bool)
        for i, (s, l) in enumerate(zip(seqs, labs)):
            input_ids[i, : len(s)] = torch.tensor(s)
            labels[i, : len(l)] = torch.tensor(l)
            valid[i, : len(s)] = True
        positions = [(s, a, b) for _, s, a, b in sorted(image_positions)]
        image_indices = [x[0] for x in sorted(image_positions)]
        if set(image_indices) != set(range(len(images))):
            raise ValueError("Unused image")
        pixels = torch.stack(images) if images else torch.empty((0, 3, 448, 448))
        return dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=valid,
            pixels=pixels,
            image_positions=positions,
            image_indices=image_indices,
            original_image_indices=originals,
            spans=spans,
            masks=masks,
            stop_text=self.stop,
            records=records,
            grounding_enabled=[
                not (
                    self.protocol.version == "sa2va_v2"
                    and r["messages"][-1].get("task", r.get("task")) == "vqa"
                )
                for r in records
            ],
        )


def to_device(batch, device, *, move_masks=True):
    result = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    result["masks"] = (
        [m.to(device) for m in batch["masks"]] if move_masks else batch["masks"]
    )
    return result
