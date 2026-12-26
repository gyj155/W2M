import cv2
import numpy as np

cv2.setNumThreads(1)


def counts(pred, gt):
    pred, gt = np.asarray(pred, bool), np.asarray(gt, np.uint8)
    valid, target = gt != 255, gt == 1
    if not valid.any():
        return dict(
            valid=False,
            intersection=0,
            union=0,
            iou=None,
            boundary_iou=None,
            empty_gt=True,
        )
    inter = int((pred & target & valid).sum())
    union = int(((pred | target) & valid).sum())
    h, w = gt.shape
    radius = max(1, round(0.02 * np.hypot(h, w)))

    def band(mask):
        mask = (mask & valid).astype(np.uint8)
        padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        eroded = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=radius)[
            1:-1, 1:-1
        ]
        return (mask - eroded).astype(bool)

    safe = ~cv2.dilate(
        (~valid).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=radius
    ).astype(bool)
    p, g = band(pred) & safe, band(target) & safe
    bi, bu = int((p & g).sum()), int((p | g).sum())
    return dict(
        valid=True,
        intersection=inter,
        union=union,
        iou=inter / union if union else 1.0,
        boundary_iou=bi / bu if bu else 1.0,
        empty_gt=not bool((target & valid).any()),
        valid_pixels=int(valid.sum()),
        ignored_pixels=int((~valid).sum()),
    )


def aggregate(rows):
    valid = [row for row in rows if row["valid"]]
    union = sum(row["union"] for row in valid)
    return dict(
        requests=len(rows),
        images=len({row["image_id"] for row in rows}),
        valid_requests=len(valid),
        all_ignore_requests=len(rows) - len(valid),
        empty_gt_requests=sum(row["empty_gt"] for row in valid),
        gIoU=100 * float(np.mean([row["iou"] for row in valid])) if valid else None,
        cIoU=100 * sum(row["intersection"] for row in valid) / union
        if union
        else (100.0 if valid else None),
        BoundaryIoU=100 * float(np.mean([row["boundary_iou"] for row in valid]))
        if valid
        else None,
    )
