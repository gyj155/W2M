"""Compare consecutive predictions against the same target and detail crop."""

import hashlib, html, json, textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def iou(pred, gt):
    valid = gt != 255
    p = np.asarray(pred, bool)
    g = gt == 1
    union = ((p | g) & valid).sum()
    if not valid.any():
        return None
    return float(((p & g) & valid).sum() / union) if union else 1.0


def render_case(
    image, gt, previous, current, *, uid, question, model, step, previous_step, out_dir
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(uid.encode()).hexdigest()[:16]
    crop_path = out_dir / (key + "_crop.json")
    if crop_path.exists():
        box = json.loads(crop_path.read_text())
    else:
        ys, xs = np.where(gt == 1)
        w, h = image.size
        if len(xs):
            margin = max(
                12, int(0.12 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
            )
            box = [
                max(0, int(xs.min()) - margin),
                max(0, int(ys.min()) - margin),
                min(w, int(xs.max()) + margin + 1),
                min(h, int(ys.max()) + margin + 1),
            ]
        else:
            box = [
                w // 4,
                h // 4,
                max(w // 4 + 1, 3 * w // 4),
                max(h // 4 + 1, 3 * h // 4),
            ]
        crop_path.write_text(json.dumps(box) + "\n")

    def color(mask):
        a = np.asarray(image.convert("RGB")).copy().astype(float)
        fg = np.asarray(mask) == 1
        a[fg] = a[fg] * 0.55 + np.array([255, 170, 0]) * 0.45
        return Image.fromarray(a.astype("uint8"))

    columns = [
        image.convert("RGB"),
        color(gt),
        None if previous is None else color(previous),
        color(current),
    ]

    def label(pred):
        score = iou(pred, gt)
        return "N/A" if score is None else f"{score:.3f}"

    titles = [
        "Original",
        "GT",
        "Previous N/A"
        if previous is None
        else f"Previous step {previous_step} IoU {label(previous)}",
        f"Current step {step} IoU {label(current)}",
    ]
    tile = 256
    top = 110
    canvas = Image.new("RGB", (4 * tile, top + 2 * (tile + 28)), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    heading = f"{model} | {uid} | whole-image ignore-aware IoU\n" + question
    for j, line in enumerate(textwrap.wrap(heading, 135)[:5]):
        draw.text((8, 8 + 17 * j), line, fill="black")
    for row in range(2):
        for col, pic in enumerate(columns):
            y = top + row * (tile + 28)
            draw.text(
                (col * tile + 4, y),
                titles[col] if row == 0 else "Detail crop",
                fill="black",
            )
            if pic is None:
                draw.text((col * tile + 105, y + 120), "N/A", fill="black")
                continue
            display = pic if row == 0 else pic.crop(box)
            display = display.copy()
            display.thumbnail((tile, tile))
            canvas.paste(
                display,
                (
                    col * tile + (tile - display.width) // 2,
                    y + 28 + (tile - display.height) // 2,
                ),
            )
    path = out_dir / f"{key}_step{step:06d}.png"
    canvas.save(path)
    meta = dict(
        uid=uid,
        model=model,
        step=step,
        previous_step=previous_step,
        crop=box,
        previous_iou=None if previous is None else iou(previous, gt),
        current_iou=iou(current, gt),
        columns=["original", "gt", "previous_prediction", "current_prediction"],
        detail_columns=True,
    )
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return path


def gallery(paths, destination):
    destination = Path(destination)
    body = "\n".join(
        '<img style="max-width:100%" src="'
        + html.escape(str(Path(p).relative_to(destination.parent)))
        + '">'
        for p in paths
    )
    destination.write_text(
        '<!doctype html><meta charset="utf-8"><title>Adjacent predictions</title>'
        + body
    )
