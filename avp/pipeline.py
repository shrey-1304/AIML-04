"""The full perception pipeline: detect+track -> lanes -> depth -> distance -> TTC -> brake decision."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from avp.control import BrakePolicy, TTCTracker, in_ego_path
from avp.perception.distance import Camera, DistanceEstimator
from avp.perception.types import FrameResult, LaneResult


def load_config(path: str | Path = "configs/pipeline.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class Pipeline:
    def __init__(self, cfg: dict, detector=None, lane_detector=None, depth_model=None):
        self.cfg = cfg
        if detector is None:
            from avp.perception.detector import Detector

            detector = Detector(**cfg["detector"])
        self.detector = detector

        lc = cfg.get("lanes", {})
        if lane_detector is None and lc.get("method", "classical") != "none":
            if lc.get("method") == "seg":
                from avp.perception.lanes_seg import SegLaneDetector

                lane_detector = SegLaneDetector(lc["seg_weights"], device=lc.get("device", "cuda"))
            else:
                from avp.perception.lanes_classical import ClassicalLaneDetector

                lane_detector = ClassicalLaneDetector(**lc.get("classical", {}))
        self.lanes = lane_detector

        dc = cfg.get("depth", {})
        if depth_model is None and dc.get("enabled", False):
            from avp.perception.depth import MidasDepth

            depth_model = MidasDepth(dc.get("model", "MiDaS_small"), dc.get("device", "cuda"))
        self.depth_model = depth_model
        self.depth_every = int(dc.get("every_n_frames", 1))

        self.cam: Camera | None = None
        self.distance: DistanceEstimator | None = None
        self.ttc = TTCTracker()
        cc = cfg.get("control", {})
        self.policy = BrakePolicy(cc.get("min_distance_m", 8.0), cc.get("ttc_s", 2.0))
        self.corridor = cc.get("corridor_frac", 0.4)
        self._frame = 0
        self._depth = None

    def set_camera(self, cam: Camera):
        self.cam = cam
        self.distance = DistanceEstimator(cam)

    def _ensure_camera(self, w: int, h: int):
        if self.cam is None:
            c = self.cfg.get("camera", {})
            if c.get("fx"):
                cam = Camera(c["fx"], c.get("fy", c["fx"]), c.get("cx", w / 2), c.get("cy", h / 2), c.get("height_m", 1.6))
            else:
                cam = Camera.from_fov(w, h, c.get("fov_deg", 90.0), c.get("height_m", 1.6))
            self.set_camera(cam)

    def process(self, bgr: np.ndarray, t: float | None = None) -> FrameResult:
        t = time.monotonic() if t is None else t
        h, w = bgr.shape[:2]
        self._ensure_camera(w, h)
        tm = {}

        t0 = time.perf_counter()
        tracks = self.detector.track(bgr)
        tm["detect_track"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        lanes = self.lanes.detect(bgr) if self.lanes else LaneResult()
        tm["lanes"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        if self.depth_model is not None and self._frame % self.depth_every == 0:
            self._depth = self.depth_model(bgr)
        tm["depth"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        parts = self.distance.estimate([tr.box for tr in tracks], [tr.name for tr in tracks], self._depth)
        for tr, p in zip(tracks, parts):
            tr.distance_m = p["fused"]
            tr.distance_parts = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in p.items() if k != "inv_depth"}
            tr.ttc_s = self.ttc.update(tr.id, tr.distance_m, t)
            tr.in_ego_path = in_ego_path(tr.box, lanes, w, self.corridor)
        self.ttc.prune(t)
        brake, reason = self.policy.decide(tracks)
        tm["distance_control"] = (time.perf_counter() - t0) * 1e3
        tm["total"] = sum(tm.values())
        self._frame += 1
        return FrameResult(tracks, lanes, tm, brake, reason, self._depth)


def draw(bgr: np.ndarray, r: FrameResult, fps: float | None = None) -> np.ndarray:
    out = bgr.copy()
    if r.lanes.mask is not None and r.lanes.mask.any():
        green = np.zeros_like(out)
        green[r.lanes.mask > 0] = (0, 255, 0)
        out = cv2.addWeighted(out, 1.0, green, 0.6, 0)
    for side in ("left", "right"):
        ln = getattr(r.lanes, side)
        if ln:
            cv2.line(out, ln[:2], ln[2:], (0, 255, 255), 3)
    for t in r.tracks:
        x1, y1, x2, y2 = map(int, t.box)
        color = (0, 0, 255) if t.in_ego_path and t.distance_m and t.distance_m < 20 else (255, 160, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{t.id} {t.name}"
        if t.distance_m:
            label += f" {t.distance_m:.1f}m"
        if t.ttc_s:
            label += f" TTC{t.ttc_s:.1f}s"
        cv2.putText(out, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    hud = f"{r.timings_ms.get('total', 0):.0f} ms"
    if fps:
        hud = f"{fps:.1f} FPS | " + hud
    cv2.putText(out, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if r.brake > 0:
        cv2.putText(out, f"BRAKE {r.brake:.0%}: {r.reason}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out
