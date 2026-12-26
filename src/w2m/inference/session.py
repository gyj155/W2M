"""Single-image segmentation and grounded conversations."""

from pathlib import Path

import torch
from PIL import Image

from w2m.benchmarks.gres_metrics import text_no_target
from w2m.data import ConversationCollator, to_device
from w2m.data.phrases import tokenizer_protocol

from .dialogue import unpack_answer
from .masks import binary_mask


class Conversation:
    """Track completed turns and their predicted masks for one image."""

    def __init__(self, model, tokenizer, config, image, device="cuda"):
        self.model, self.tokenizer = model, tokenizer
        self.device = torch.device(device)
        self.image = Path(image).resolve()
        with Image.open(self.image) as opened:
            self.size = (opened.height, opened.width)
        roots = dict(config.get("asset_roots", {}))
        roots["session_image"] = str(self.image.parent)
        self.collate = ConversationCollator(
            tokenizer,
            roots,
            config["template"],
            config["max_length"],
            config["history_mode"],
            normalize_prompts=True,
        )
        self.messages = []
        self.masks = {}

    @torch.no_grad()
    def ask(self, question, history_ids=(), max_new_tokens=512, *, task="dialogue"):
        if task not in ("dialogue", "vqa"):
            raise ValueError("Expected dialogue or vqa task")
        history_ids = list(history_ids)
        if len(history_ids) != len(set(history_ids)) or any(
            key not in self.masks for key in history_ids
        ):
            raise ValueError(
                "History must contain unique IDs returned by previous completed turns"
            )
        user = dict(role="user", content=question, history=history_ids)
        if task == "vqa":
            user["task"] = "vqa"
        record = dict(
            uid="session",
            task="dialogue",
            image=dict(root="session_image", path=self.image.name),
            messages=self.messages + [user],
        )
        batch = to_device(
            self.collate([record], generation=True, predicted_history=self.masks),
            self.device,
        )
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            result = self.model.generate(batch, self.tokenizer, max_new_tokens)
        if result["parse_error"] or result["truncated"]:
            return dict(
                status="invalid_format" if result["parse_error"] else "truncated",
                raw_text=result["text"],
                error=result["parse_error"],
                objects=[],
            )
        if task == "vqa":
            text = result["text"].split(batch["stop_text"], 1)[0]
            self.messages.extend(
                [user, dict(role="assistant", task="vqa", content=text)]
            )
            return dict(
                status="complete",
                text=text,
                raw_text=result["text"],
                objects=[],
                no_target=None,
            )
        text, regions = unpack_answer(
            result["text"], batch["stop_text"], tokenizer_protocol(self.tokenizer)
        )
        if len(regions) != len(result["predictions"]):
            raise ValueError("Phrase/mask alignment differs")
        no_target = text_no_target(text) if len(regions) == 1 else None
        turn = len(self.messages) // 2
        objects = []
        new_masks = {}
        for index, (region, prediction) in enumerate(
            zip(regions, result["predictions"])
        ):
            oid = f"{turn + 1}.{index + 1}"
            region["id"] = oid
            if no_target is True:
                continue
            mask = binary_mask(prediction, self.size)
            new_masks[oid] = mask
            objects.append(
                dict(
                    id=oid, description=text[region["start"] : region["end"]], mask=mask
                )
            )
        self.messages.extend(
            [user, dict(role="assistant", content=text, groundings=regions)]
        )
        self.masks.update(new_masks)
        return dict(
            status="complete",
            text=text,
            raw_text=result["text"],
            objects=objects,
            no_target=no_target,
        )

    @torch.no_grad()
    def segment(self, question):
        """Predict a mask directly from a referring expression or question."""
        record = dict(
            uid="direct_query",
            task="res",
            prompt_style="legacy_seg",
            image=dict(root="session_image", path=self.image.name),
            messages=[
                dict(
                    role="user",
                    content=question,
                    readouts=[
                        dict(
                            id="query",
                            start=0,
                            end=len(question),
                            mode="all_nonimage_tokens",
                        )
                    ],
                )
            ],
        )
        batch = to_device(self.collate([record], generation=True), self.device)
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            predictions = self.model.segment(batch)
        if len(predictions) != 1:
            raise ValueError("Direct query must produce one mask")
        return binary_mask(predictions[0], self.size)
