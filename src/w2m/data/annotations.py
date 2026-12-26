"""Decode original ReasonSeg polygons in the annotated drawing order."""

import json
import cv2
import numpy as np


def reason_mask(path, size):
    try:
        anno = json.loads(path.read_text())
    except UnicodeDecodeError:
        anno = json.loads(path.read_text(encoding="cp1252"))
    w, h = size
    polygons = []
    areas = []
    for region in anno["shapes"]:
        if region["label"].lower() == "flag":
            continue
        points = np.array([region["points"]], dtype=np.int32)
        temp = np.zeros((h, w), dtype="uint8")
        cv2.polylines(temp, points, True, 1, 1)
        cv2.fillPoly(temp, points, 1)
        polygons.append(region)
        areas.append(temp.sum())
    result = np.zeros((h, w), dtype="uint8")
    for index in np.argsort(areas)[::-1].astype(np.int32):
        region = polygons[index]
        value = 255 if "ignore" in region["label"].lower() else 1
        points = np.array([region["points"]], dtype=np.int32)
        cv2.polylines(result, points, True, value, 1)
        cv2.fillPoly(result, points, value)
    return result
