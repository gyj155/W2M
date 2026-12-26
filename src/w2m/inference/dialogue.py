"""Multi-turn inference with generated answers and predicted masks."""

import re

import torch

from w2m.data import to_device
from w2m.data.phrases import (
    LEGACY_PROTOCOL,
    SA2VA_PROTOCOL,
    phrase_protocol,
    tokenizer_protocol,
)

from .masks import binary_mask


def unpack_answer(text, stop_text, protocol=None):
    text = text.split(stop_text, 1)[0]
    if protocol is None:
        present = [
            spec
            for spec in (SA2VA_PROTOCOL, LEGACY_PROTOCOL)
            if spec.start in text or spec.end in text
        ]
        if len(present) > 1:
            raise ValueError("Mixed phrase delimiters in generated answer")
        protocol = present[0] if present else SA2VA_PROTOCOL
    protocol = phrase_protocol(protocol)
    pattern = re.compile(
        re.escape(protocol.start) + "(.*?)" + re.escape(protocol.end), re.S
    )
    result = ""
    offset = 0
    regions = []
    for match in pattern.finditer(text):
        result += text[offset : match.start()]
        begin = len(result)
        result += match.group(1)
        regions.append(dict(start=begin, end=len(result)))
        offset = match.end()
    result += text[offset:]
    if protocol.start in result or protocol.end in result:
        raise ValueError("Unmatched generated delimiters")
    if protocol.version == "sa2va_v2" and any(
        not result[r["start"] : r["end"]].strip() for r in regions
    ):
        raise ValueError("Empty generated phrase")
    return result, regions


@torch.no_grad()
def rollout(model, tokenizer, collate, record, device, image_size, max_new_tokens=128):
    """Resolve object references across turns using the prediction history."""
    messages = []
    history = {}
    turns = []
    total = len(record["messages"]) // 2
    for turn in range(total):
        user = record["messages"][2 * turn]
        messages.append(
            dict(role="user", content=user["content"], history=user.get("history", []))
        )
        prompt = dict(record, messages=messages)
        try:
            batch = to_device(
                collate([prompt], generation=True, predicted_history=history), device
            )
        except ValueError as error:
            if "conversation_too_long" not in str(error):
                raise
            turns.append(dict(turn=turn, text="", status="context_limit"))
            return dict(
                status="failed",
                turns=turns,
                failed_turns=total - turn,
                total_turns=total,
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model.generate(batch, tokenizer, max_new_tokens)
        expected = record["messages"][2 * turn + 1].get("groundings", [])
        if (
            result.get("truncated")
            or result["parse_error"]
            or len(result["predictions"]) != len(expected)
        ):
            turns.append(
                dict(
                    turn=turn,
                    text=result["text"],
                    status="generation_limit"
                    if result.get("truncated")
                    else "invalid_format_or_count",
                    expected_count=len(expected),
                    actual_count=len(result["predictions"]),
                )
            )
            return dict(
                status="failed",
                turns=turns,
                failed_turns=total - turn,
                total_turns=total,
            )
        content, regions = unpack_answer(
            result["text"], batch["stop_text"], tokenizer_protocol(tokenizer)
        )
        if len(regions) != len(expected):
            raise ValueError("Text/token span parsing disagrees")
        masks = []
        for region, gt_metadata, pred in zip(regions, expected, result["predictions"]):
            oid = gt_metadata["id"]
            region["id"] = oid
            mask = binary_mask(pred, image_size)
            history[oid] = mask
            masks.append(mask)
        messages.append(dict(role="assistant", content=content, groundings=regions))
        turns.append(
            dict(turn=turn, text=result["text"], status="complete", predictions=masks)
        )
    return dict(status="complete", turns=turns, failed_turns=0, total_turns=total)
