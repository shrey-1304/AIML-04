"""Milestone 4: distance-to-object estimation from a single camera.

Three cues, fused with a median (robust to any one failing):

1. Size prior    Z = f_y * H_class / h_box            (pinhole; H_class = typical real height)
2. Ground plane  Z = f_y * h_cam / (y_bottom - c_y)   (flat road, level camera)
3. MiDaS         Z = s / d_box                         (d_box = median inverse depth inside the box;
                                                       s fitted per frame from cues 1+2, EMA-smoothed)

Cue 3 ignores MiDaS' shift term — an approximation that works best at short/mid range. Evaluate on
KITTI with avp/eval_distance_kitti.py and report the error per distance band.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Assumed typical real-world heights (m) per class — priors, not measured from data.
CLASS_HEIGHT_M = {"pedestrian": 1.70, "rider": 1.70, "person": 1.70, "cyclist": 1.70, "person_sitting": 1.20,
                  "car": 1.50, "van": 2.10, "truck": 3.20, "bus": 3.20, "tram": 3.50,
                  "motorcycle": 1.40, "bicycle": 1.20, "Car": 1.50, "Van": 2.10, "Truck": 3.20,
                  "Pedestrian": 1.70, "Cyclist": 1.70}
VALID_RANGE_M = (0.5, 150.0)


@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float = 1.6

    @classmethod
    def from_fov(cls, width: int, height: int, fov_deg: float = 90.0, height_m: float = 1.6) -> "Camera":
        f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))  # CARLA's convention (horizontal FOV)
        return cls(f, f, width / 2.0, height / 2.0, height_m)


def _valid(z):
    return z is not None and np.isfinite(z) and VALID_RANGE_M[0] <= z <= VALID_RANGE_M[1]


def distance_from_size(box, name: str, cam: Camera) -> float | None:
    H = CLASS_HEIGHT_M.get(name)
    h = box[3] - box[1]
    return cam.fy * H / h if H and h >= 4 else None


def distance_from_ground(box, cam: Camera) -> float | None:
    dy = box[3] - cam.cy
    return cam.fy * cam.height_m / dy if dy > 2 else None


def box_inverse_depth(depth: np.ndarray, box) -> float | None:
    """Median inverse depth in the central 50% of the box (avoids background at the edges)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    xa, xb = int(max(0, x1 + 0.25 * w)), int(min(depth.shape[1], x2 - 0.25 * w))
    ya, yb = int(max(0, y1 + 0.25 * h)), int(min(depth.shape[0], y2 - 0.25 * h))
    if xb <= xa or yb <= ya:
        return None
    v = float(np.median(depth[ya:yb, xa:xb]))
    return v if v > 1e-6 else None


def fuse(values) -> float | None:
    vals = [v for v in values if _valid(v)]
    return float(np.median(vals)) if vals else None


class DistanceEstimator:
    def __init__(self, cam: Camera, scale_smooth: float = 0.8):
        self.cam = cam
        self.scale_smooth = scale_smooth
        self.midas_scale: float | None = None

    def estimate(self, boxes, names, depth: np.ndarray | None = None) -> list[dict]:
        parts = []
        for box, name in zip(boxes, names):
            zs, zg = distance_from_size(box, name, self.cam), distance_from_ground(box, self.cam)
            parts.append({"size": zs, "ground": zg, "geo": fuse([zs, zg]), "inv_depth": None, "midas": None})

        if depth is not None:
            samples = []
            for p, box in zip(parts, boxes):
                p["inv_depth"] = box_inverse_depth(depth, box)
                if p["inv_depth"] and _valid(p["geo"]):
                    samples.append(p["geo"] * p["inv_depth"])
            if samples:
                s = float(np.median(samples))
                self.midas_scale = s if self.midas_scale is None else \
                    self.scale_smooth * self.midas_scale + (1 - self.scale_smooth) * s
            if self.midas_scale:
                for p in parts:
                    if p["inv_depth"]:
                        p["midas"] = self.midas_scale / p["inv_depth"]

        for p in parts:
            p["fused"] = fuse([p["size"], p["ground"], p["midas"]])
        return parts
