"""Hazard logic: which tracked objects are in the ego path, time-to-collision, brake command."""
from __future__ import annotations

from dataclasses import dataclass

from avp.perception.types import LaneResult, Track

OBSTACLE_CLASSES = {"pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "person",
                    "van", "cyclist", "person_sitting", "tram"}


def _x_on_line(line, y: float) -> float:
    x1, y1, x2, y2 = line
    if y2 == y1:
        return float(x1)
    return x1 + (x2 - x1) * (y - y1) / (y2 - y1)


def in_ego_path(box, lanes: LaneResult | None, width: int, corridor_frac: float = 0.4, margin_px: float = 20) -> bool:
    """Bottom-centre of the box between the ego lane lines (or inside a central corridor if no lanes)."""
    x = (box[0] + box[2]) / 2
    y = box[3]
    if lanes is not None and lanes.left and lanes.right:
        return _x_on_line(lanes.left, y) - margin_px <= x <= _x_on_line(lanes.right, y) + margin_px
    half = corridor_frac * width / 2
    return abs(x - width / 2) <= half


class TTCTracker:
    """Per-track closing speed from smoothed distance history -> time to collision."""

    def __init__(self, alpha: float = 0.5, min_closing_mps: float = 0.3, max_age_s: float = 1.0):
        self.alpha, self.min_closing, self.max_age = alpha, min_closing_mps, max_age_s
        self.state: dict[int, tuple[float, float, float]] = {}   # id -> (t, z, v_closing)

    def update(self, track_id: int, z: float | None, t: float) -> float | None:
        if track_id < 0 or z is None:
            return None
        prev = self.state.get(track_id)
        if prev is None or t - prev[0] > self.max_age or t <= prev[0]:
            self.state[track_id] = (t, z, 0.0)
            return None
        t0, z0, v0 = prev
        z_s = self.alpha * z + (1 - self.alpha) * z0
        v = self.alpha * ((z0 - z_s) / (t - t0)) + (1 - self.alpha) * v0
        self.state[track_id] = (t, z_s, v)
        return z_s / v if v > self.min_closing else None

    def prune(self, t: float):
        self.state = {k: v for k, v in self.state.items() if t - v[0] <= self.max_age}


@dataclass
class BrakePolicy:
    min_distance_m: float = 8.0
    ttc_s: float = 2.0

    def decide(self, tracks: list[Track]) -> tuple[float, str]:
        brake, reason = 0.0, ""
        for t in tracks:
            if not t.in_ego_path or t.name not in OBSTACLE_CLASSES or t.distance_m is None:
                continue
            if t.distance_m < self.min_distance_m:
                b, r = 1.0, f"{t.name}#{t.id} at {t.distance_m:.1f} m"
            elif t.ttc_s is not None and t.ttc_s < self.ttc_s:
                b, r = max(0.3, 1.0 - t.ttc_s / self.ttc_s), f"{t.name}#{t.id} TTC {t.ttc_s:.1f} s"
            else:
                continue
            if b > brake:
                brake, reason = b, r
        return brake, reason
