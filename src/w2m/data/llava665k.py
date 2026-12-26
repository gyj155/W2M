"""Convert LLaVA-1.5 conversations to W2M records."""

from pathlib import Path


def convert_record(row, index, roots, image_members):
    """Use the row index as the record ID because source IDs can repeat."""
    name = row.get("image")
    family = name.split("/")[0] if name else "text_only"
    if family not in {"coco", "vg", "gqa", "ocr_vqa", "textvqa", "text_only"}:
        raise ValueError("Unknown LLaVA image source: " + family)
    messages = []
    for i, turn in enumerate(row["conversations"]):
        expected = "human" if i % 2 == 0 else "gpt"
        if turn["from"] != expected or not isinstance(turn["value"], str):
            raise ValueError("Expected alternating human/gpt strings")
        content = turn["value"]
        if name:
            content = content.replace("<image>", "").strip()
        messages.append(
            dict(role="user" if i % 2 == 0 else "assistant", content=content)
        )
    if not messages or len(messages) % 2:
        raise ValueError("Training conversation must end with an assistant answer")
    record = dict(
        schema_version=1,
        uid=f"llava665k/row/{index}",
        task="vqa",
        source="llava665k",
        source_family=family,
        source_uid=str(row["id"]),
        source_row=index,
        source_split="train",
        messages=messages,
        image=None,
    )
    if not name:
        return record
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Unsafe original image path")
    if family == "coco":
        image_id = int(rel.stem)
        candidates = [
            ("coco2014", f"COCO_train2014_{image_id:012d}.jpg"),
            ("coco2014val", f"COCO_val2014_{image_id:012d}.jpg"),
        ]
        match = next(
            (
                (root, path)
                for root, path in candidates
                if (Path(roots[root]) / path).is_file()
            ),
            None,
        )
        if match is None:
            raise FileNotFoundError(name)
        root, path = match
        record["canonical_image_id"] = f"coco:{image_id}"
    else:
        if name not in image_members:
            raise FileNotFoundError(name)
        root, path = "llava_images", image_members[name]
        # GQA and Visual Genome share image IDs.
        key = "vg" if family in {"vg", "gqa"} else family
        record["canonical_image_id"] = key + ":" + rel.stem
    record["image"] = dict(root=root, path=path)
    record["source_image"] = name
    return record


def member_index(extraction_root):
    """Index the extracted GQA, VG, OCR-VQA and TextVQA image trees."""
    root = Path(extraction_root)
    result = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
        }:
            continue
        relative = path.relative_to(root)
        for i, part in enumerate(relative.parts):
            if part in {"vg", "gqa", "ocr_vqa", "textvqa"}:
                key = Path(*relative.parts[i:]).as_posix()
                if key in result:
                    raise ValueError("Ambiguous image path: " + key)
                result[key] = relative.as_posix()
                break
    return result
