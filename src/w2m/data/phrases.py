"""Phrase delimiters and token spans for grounded text."""

import re
from dataclasses import dataclass, asdict

PHRASE_START = "<p_s>"
PHRASE_END = "<p_e>"
IMAGE_CONTEXT = "<IMG_CONTEXT>"


@dataclass(frozen=True)
class PhraseProtocol:
    version: str
    start: str
    end: str


LEGACY_PROTOCOL = PhraseProtocol("legacy_v1", PHRASE_START, PHRASE_END)
SA2VA_PROTOCOL = PhraseProtocol("sa2va_v2", "<p>", "</p>")


def phrase_protocol(value=None):
    """Use legacy_v1 when the checkpoint omits phrase metadata."""
    if isinstance(value, PhraseProtocol):
        return phrase_protocol(asdict(value))
    if isinstance(value, dict):
        if "phrase_protocol" in value:
            spec = value["phrase_protocol"]
            if spec is None or (isinstance(spec, dict) and "version" not in spec):
                raise ValueError("Explicit phrase protocol needs a version")
            return phrase_protocol(spec)
        if ("start" in value or "end" in value) and "version" not in value:
            raise ValueError("Phrase protocol boundaries need a version")
        if "version" not in value:
            return LEGACY_PROTOCOL
        expected = phrase_protocol(value["version"])
        if value != asdict(expected):
            raise ValueError("Phrase protocol fields disagree with version")
        return expected
    if value is None or value == "legacy_v1":
        return LEGACY_PROTOCOL
    if value == "sa2va_v2":
        return SA2VA_PROTOCOL
    raise ValueError("Unknown phrase protocol: " + str(value))


def translate_markup(text, destination):
    """Translate complete phrase markers to the delimiter tokens used by a checkpoint."""
    destination = phrase_protocol(destination)
    present = [
        spec
        for spec in (SA2VA_PROTOCOL, LEGACY_PROTOCOL)
        if spec.start in text or spec.end in text
    ]
    if not present:
        return text
    if len(present) != 1:
        raise ValueError("A prompt must use one phrase markup convention")
    source = present[0]

    markers = [
        match.group()
        for match in re.finditer(
            re.escape(source.start) + "|" + re.escape(source.end), text
        )
    ]
    if markers != [source.start, source.end] * (len(markers) // 2):
        raise ValueError("Unmatched or nested phrase delimiters in prompt")
    return text.replace(source.start, destination.start).replace(
        source.end, destination.end
    )


def normalize_prompt(message, destination):
    """Preserve character-based readouts when converting a marked evaluation prompt."""
    text = message["content"]
    normalized = translate_markup(text, destination)
    if normalized == text:
        return message
    result = dict(message, content=normalized)
    if message.get("readouts"):
        source = LEGACY_PROTOCOL if LEGACY_PROTOCOL.start in text else SA2VA_PROTOCOL
        dest = phrase_protocol(destination)
        replacements = {source.start: dest.start, source.end: dest.end}
        matches = list(re.finditer("|".join(map(re.escape, replacements)), text))

        def position(index):
            if any(m.start() < index < m.end() for m in matches):
                raise ValueError("Question readout splits a phrase delimiter")
            return index + sum(
                len(replacements[m.group()]) - len(m.group())
                for m in matches
                if m.end() <= index
            )

        result["readouts"] = [
            dict(region, start=position(region["start"]), end=position(region["end"]))
            for region in message["readouts"]
        ]
    return result


def tokenizer_protocol(tokenizer):
    return phrase_protocol(getattr(tokenizer, "_grounded_phrase_protocol", None))


def assert_same_protocol(config, saved):
    if phrase_protocol(config) != phrase_protocol(saved):
        raise ValueError("Checkpoint phrase protocol mismatch")


@dataclass(frozen=True)
class Span:
    start: int
    end: int  # Exclusive.


def parse_spans(ids, start_id, end_id, *, allow_incomplete=False):
    spans, opening = [], None
    for i, token in enumerate(ids):
        if token == start_id:
            if opening is not None:
                raise ValueError("Nested phrase boundary")
            opening = i + 1
        elif token == end_id:
            if opening is None or opening == i:
                raise ValueError("Unmatched or empty phrase boundary")
            spans.append(Span(opening, i))
            opening = None
    if opening is not None and not allow_incomplete:
        raise ValueError("Unclosed phrase boundary")
    return spans


def mark_phrases(text, regions, protocol=None):
    """Insert delimiters around half-open character spans."""
    protocol = phrase_protocol(protocol)
    if protocol.start in text or protocol.end in text:
        raise ValueError("Unescaped protocol delimiter in source text")
    out, cursor = [], 0
    for region in sorted(regions, key=lambda r: r["start"]):
        start, end = region["start"], region["end"]
        if not (cursor <= start < end <= len(text)):
            raise ValueError("Overlapping/out-of-range phrase span")
        if not text[start:end].strip():
            raise ValueError("Whitespace-only phrase")
        out += [text[cursor:start], protocol.start, text[start:end], protocol.end]
        cursor = end
    return "".join(out) + text[cursor:]


def register_tokens(tokenizer, protocol=None):
    protocol = phrase_protocol(protocol)
    previous = getattr(tokenizer, "_grounded_phrase_protocol", None)
    if previous is not None and phrase_protocol(previous) != protocol:
        raise ValueError(
            "Cannot change phrase protocol on an already registered tokenizer"
        )
    import inspect

    keyword = (
        "replace_additional_special_tokens"
        if "replace_additional_special_tokens"
        in inspect.signature(tokenizer.add_special_tokens).parameters
        else "replace_extra_special_tokens"
    )
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [protocol.start, protocol.end]},
        **{keyword: False},
    )
    result = {
        s: tokenizer.convert_tokens_to_ids(s) for s in (protocol.start, protocol.end)
    }
    for s, idx in result.items():
        if tokenizer.encode(s, add_special_tokens=False) != [idx]:
            raise ValueError("Phrase delimiter must be exactly one token")
    if len(set(result.values())) != 2:
        raise ValueError("Phrase delimiter IDs must be distinct")
    tokenizer._grounded_phrase_protocol = asdict(protocol)
    return result
