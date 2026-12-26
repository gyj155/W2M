"""Image and text batching for visual question answering."""

import re


def batch_for(row, collate):
    """Arrange image tokens in prompt order, including inline MMMU references."""
    import torch
    from PIL import Image

    text = row["question"]
    images = row["images"]
    order = []

    def replace(m):
        i = int(m[1]) - 1
        if i < 0 or i >= len(images):
            raise ValueError("Invalid MMMU image reference")
        order.append(i)
        return collate.image_token_string

    # MMStar can include numbered references to a single image.
    if row.get("dataset", "mmmu") == "mmmu" and re.search(r"<image \d+>", text):
        text = re.sub(r"<image (\d+)>", replace, text)
    else:
        order = list(range(len(images)))
        text = (
            "\n".join(
                "Image " + str(i + 1) + ":\n" + collate.image_token_string
                for i in order
            )
            + "\n"
            + text
        )
    for i in range(len(images)):
        if i not in order:
            text += (
                "\nAdditional image " + str(i + 1) + ":\n" + collate.image_token_string
            )
            order.append(i)
    ids = collate.encode(collate.instruction.format(input=text))
    if len(ids) > collate.max_length:
        raise ValueError("Prompt exceeds max_length")
    slots = [i for i, x in enumerate(ids) if x == collate.image_id]
    positions = []
    for j in range(len(order)):
        block = slots[j * collate.image_count : (j + 1) * collate.image_count]
        if len(block) != collate.image_count or block != list(
            range(block[0], block[0] + collate.image_count)
        ):
            raise ValueError("Image token mismatch")
        positions.append((0, block[0], block[-1] + 1))
    pixels = []
    for path in images:
        with Image.open(path) as im:
            pixels.append(collate.transform(im.convert("RGB")))
    ids = torch.tensor([ids])
    return dict(
        input_ids=ids,
        labels=torch.full_like(ids, -100),
        attention_mask=torch.ones_like(ids, dtype=torch.bool),
        pixels=torch.stack(pixels),
        image_positions=positions,
        image_indices=order,
        original_image_indices=[0],
        spans=[],
        masks=[],
        stop_text=collate.stop,
        records=[],
        grounding_enabled=[
            getattr(getattr(collate, "protocol", None), "version", None) != "sa2va_v2"
        ],
    )
