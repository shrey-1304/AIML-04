"""Shared helpers for BDD100K label files (both the 2018 'labels' and 2020 'det_20' JSON formats)."""
from __future__ import annotations

import json
from pathlib import Path

# Classes we train on (BDD 'train' class dropped: ~150 boxes in 70k images).
YOLO_CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "traffic light", "traffic sign"]
ALIASES = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}

# BDD100K 2020 lane categories (lane_train.json); 2018 files use category "lane".
LANE_MARKINGS = {"lane", "single white", "single yellow", "single other", "double white", "double yellow",
                 "double other", "lane/single white", "lane/single yellow", "lane/single other",
                 "lane/double white", "lane/double yellow", "lane/double other"}


def load_frames(path: str | Path) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("frames", data.get("images", []))
    return data


def iter_boxes(frame: dict):
    """Yield (category, x1, y1, x2, y2, attributes) for every 2D box in a frame."""
    for lab in frame.get("labels") or []:
        b = lab.get("box2d")
        if not b:
            continue
        cat = ALIASES.get(lab["category"], lab["category"])
        yield cat, float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"]), lab.get("attributes") or {}


def iter_lane_polylines(frame: dict):
    """Yield lists of (x, y) vertices for lane-marking polylines (crosswalks, curbs, areas excluded)."""
    for lab in frame.get("labels") or []:
        if lab.get("category") not in LANE_MARKINGS:
            continue
        for poly in lab.get("poly2d") or []:
            if poly.get("closed"):
                continue
            verts = poly.get("vertices") or []
            if len(verts) >= 2:
                yield [(float(x), float(y)) for x, y in verts]


def to_yolo(x1: float, y1: float, x2: float, y2: float, w: int, h: int):
    """Pixel corners -> normalised (cx, cy, bw, bh), clipped to the image. None if degenerate."""
    x1, x2 = sorted((max(0.0, min(x1, w)), max(0.0, min(x2, w))))
    y1, y2 = sorted((max(0.0, min(y1, h)), max(0.0, min(y2, h))))
    bw, bh = x2 - x1, y2 - y1
    if bw < 2 or bh < 2:
        return None
    return (x1 + bw / 2) / w, (y1 + bh / 2) / h, bw / w, bh / h
