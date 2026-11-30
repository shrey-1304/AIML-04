import json

import numpy as np

from avp.compare_lanes import tolerant_prf
from avp.data.bdd_common import iter_boxes, iter_lane_polylines, load_frames, to_yolo
from avp.data.bdd_lane_masks import rasterise
from avp.perception.lanes_classical import ClassicalLaneDetector
from avp.perception.types import Track
from avp.pipeline import Pipeline, draw

FRAME = {"name": "a.jpg", "attributes": {"timeofday": "night"}, "labels": [
    {"category": "person", "box2d": {"x1": 10, "y1": 20, "x2": 50, "y2": 120}},
    {"category": "car", "box2d": {"x1": -5, "y1": 600, "x2": 300, "y2": 800}},
    {"category": "lane", "poly2d": [{"vertices": [[0, 700], [600, 400]], "types": "LL", "closed": False}]},
    {"category": "drivable area", "poly2d": [{"vertices": [[0, 0], [1, 1], [2, 0]], "closed": True}]},
]}


def test_bdd_parsing_and_yolo_conversion(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps([FRAME]))
    fr = load_frames(p)[0]
    boxes = list(iter_boxes(fr))
    assert [b[0] for b in boxes] == ["pedestrian", "car"]        # alias applied
    cx, cy, w, h = to_yolo(*boxes[1][1:5], 1280, 720)             # clipped to image
    assert 0 <= cx - w / 2 and cy + h / 2 <= 1.0 + 1e-9
    assert to_yolo(5, 5, 6, 6, 1280, 720) is None
    assert len(list(iter_lane_polylines(fr))) == 1                # area polygon excluded
    assert rasterise(list(iter_lane_polylines(fr))).any()


def test_tolerant_metric():
    gt = np.zeros((50, 50), np.uint8)
    gt[:, 25] = 255
    shifted = np.zeros_like(gt)
    shifted[:, 28] = 255
    pp, pt, gg, gtot = tolerant_prf(shifted, gt, tol=5)
    assert pp == pt and gg == gtot
    pp, pt, _, _ = tolerant_prf(shifted, gt, tol=1)
    assert pp == 0


class FakeDetector:
    def __init__(self):
        self.z = 40.0

    def track(self, bgr):
        self.z -= 1.0   # object approaching 1 m per frame
        f, cy, hcam = 640.0, 360.0, 1.6
        y2 = cy + f * hcam / self.z
        h = f * 1.5 / self.z
        return [Track(7, 2, "car", 0.9, (640 - h, y2 - h, 640 + h, y2))]


def test_pipeline_end_to_end_brakes_for_approaching_car():
    cfg = {"lanes": {"method": "classical"}, "depth": {"enabled": False},
           "camera": {"fov_deg": 90, "height_m": 1.6}, "control": {"min_distance_m": 8, "ttc_s": 2.0}}
    pipe = Pipeline(cfg, detector=FakeDetector(), lane_detector=ClassicalLaneDetector())
    frame = np.full((720, 1280, 3), 40, np.uint8)
    braked_at = None
    for i in range(30):
        r = pipe.process(frame, t=i * 0.05)   # 20 FPS -> closing speed 20 m/s
        if r.brake > 0 and braked_at is None:
            braked_at = r.tracks[0].distance_m
    assert braked_at is not None and braked_at > 30   # TTC < 2 s triggers well before 8 m
    assert draw(frame, r).shape == frame.shape
