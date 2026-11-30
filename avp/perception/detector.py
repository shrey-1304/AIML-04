"""Milestone 2: YOLO detection + multi-object tracking (ByteTrack via Ultralytics).

Works with .pt, .onnx and TensorRT .engine weights (Ultralytics AutoBackend), so the
same pipeline runs before and after optimisation.
"""
from __future__ import annotations

import numpy as np

from avp.perception.types import Track


class Detector:
    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.3, iou: float = 0.5,
                 tracker: str = "bytetrack.yaml", device=None, half: bool = False, classes=None, **_):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, device=device, classes=classes, verbose=False)
        if half:
            self.kw["half"] = True
        self.tracker = tracker

    def track(self, bgr: np.ndarray) -> list[Track]:
        r = self.model.track(bgr, persist=True, tracker=self.tracker, **self.kw)[0]
        return self._to_tracks(r)

    def detect(self, bgr: np.ndarray) -> list[Track]:
        return self._to_tracks(self.model.predict(bgr, **self.kw)[0])

    @staticmethod
    def _to_tracks(r) -> list[Track]:
        b = r.boxes
        if b is None or len(b) == 0:
            return []
        ids = b.id.int().tolist() if b.id is not None else [-1] * len(b)
        xyxy = b.xyxy.cpu().numpy()
        cls = b.cls.int().tolist()
        conf = b.conf.cpu().numpy().tolist()
        return [Track(id=i, cls=c, name=r.names[c], conf=s, box=tuple(map(float, xy)))
                for xy, c, s, i in zip(xyxy, cls, conf, ids)]
