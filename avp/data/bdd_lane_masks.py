"""Rasterise BDD100K lane polylines into binary masks for training the lane segmentation model.

    python -m avp.data.bdd_lane_masks --labels data/bdd100k/labels/lane/polygons/lane_train.json \
        --out data/lane_masks/train --limit 10000

Masks are written at half resolution (640x360) as 0/255 PNGs named like the image.
BDD stores curves as Bézier control points ('C' in types); we treat vertices as a polyline,
which is accurate enough for 8 px-wide lane masks.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from avp.data.bdd_common import iter_lane_polylines, load_frames


def rasterise(polylines, w: int = 1280, h: int = 720, scale: float = 0.5, thickness: int = 4) -> np.ndarray:
    mask = np.zeros((int(h * scale), int(w * scale)), np.uint8)
    for pl in polylines:
        pts = np.round(np.array(pl) * scale).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_AA)
    return (mask > 127).astype(np.uint8) * 255


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    frames = load_frames(a.labels)[: a.limit]
    n = 0
    for fr in frames:
        polys = list(iter_lane_polylines(fr))
        if not polys:
            continue
        cv2.imwrite(str(a.out / (Path(fr["name"]).stem + ".png")), rasterise(polys))
        n += 1
    print(f"wrote {n} masks to {a.out}")


if __name__ == "__main__":
    main()
