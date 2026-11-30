"""Milestone 3a: classical lane detection — colour mask + Canny + ROI + probabilistic Hough + temporal smoothing.

Image y grows downward, so the LEFT ego-lane line has negative slope and the RIGHT one positive.
"""
from __future__ import annotations

import cv2
import numpy as np

from avp.perception.types import LaneResult


class ClassicalLaneDetector:
    def __init__(self, roi_top: float = 0.6, canny: tuple[int, int] = (50, 150), min_abs_slope: float = 0.4,
                 smooth: float = 0.7, max_missing: int = 8, use_color: bool = True, thickness: int = 8):
        self.roi_top, self.canny, self.min_abs_slope = roi_top, canny, min_abs_slope
        self.smooth, self.max_missing, self.use_color, self.thickness = smooth, max_missing, use_color, thickness
        self._state = {"left": None, "right": None}
        self._missing = {"left": 0, "right": 0}

    def roi_polygon(self, h: int, w: int) -> np.ndarray:
        t = int(self.roi_top * h)
        return np.array([[int(0.05 * w), h], [int(0.42 * w), t], [int(0.58 * w), t], [int(0.95 * w), h]], np.int32)

    def edges(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        e = cv2.Canny(gray, *self.canny)
        if self.use_color:
            hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
            white = cv2.inRange(hls, (0, 190, 0), (180, 255, 255))
            yellow = cv2.inRange(hls, (15, 30, 100), (35, 204, 255))
            e = cv2.bitwise_and(e, cv2.dilate(white | yellow, np.ones((5, 5), np.uint8), iterations=2))
        roi = np.zeros((h, w), np.uint8)
        cv2.fillPoly(roi, [self.roi_polygon(h, w)], 255)
        return cv2.bitwise_and(e, roi)

    def _fit(self, segs: list[tuple[float, float, float]]):
        if not segs:
            return None
        s = np.array(segs)
        wts = s[:, 2]
        return float(np.average(s[:, 0], weights=wts)), float(np.average(s[:, 1], weights=wts))

    def _update(self, side: str, fit):
        prev = self._state[side]
        if fit is None:
            self._missing[side] += 1
            if self._missing[side] > self.max_missing:
                self._state[side] = None
            return self._state[side]
        self._missing[side] = 0
        self._state[side] = fit if prev is None else tuple(self.smooth * p + (1 - self.smooth) * f
                                                          for p, f in zip(prev, fit))
        return self._state[side]

    def detect(self, bgr: np.ndarray) -> LaneResult:
        h, w = bgr.shape[:2]
        lines = cv2.HoughLinesP(self.edges(bgr), 2, np.pi / 180, 40, minLineLength=20, maxLineGap=100)
        left, right = [], []
        segs = np.asarray(lines).reshape(-1, 4) if lines is not None else np.empty((0, 4))  # shape varies by OpenCV version
        for x1, y1, x2, y2 in segs.astype(np.float64):
            if x2 == x1:
                continue
            m = (y2 - y1) / (x2 - x1)
            if abs(m) < self.min_abs_slope:
                continue
            b = y1 - m * x1
            length = float(np.hypot(x2 - x1, y2 - y1))
            if m < 0 and max(x1, x2) < 0.55 * w:
                left.append((m, b, length))
            elif m > 0 and min(x1, x2) > 0.45 * w:
                right.append((m, b, length))

        y_bot, y_top = h, int(self.roi_top * h)
        res = LaneResult(mask=np.zeros((h, w), np.uint8), method="classical")
        for side, segs in (("left", left), ("right", right)):
            fit = self._update(side, self._fit(segs))
            if fit is None:
                continue
            m, b = fit
            line = (int((y_bot - b) / m), y_bot, int((y_top - b) / m), y_top)
            setattr(res, side, line)
            cv2.line(res.mask, line[:2], line[2:], 255, self.thickness)
        if res.left and res.right:
            res.center_offset_px = (res.left[0] + res.right[0]) / 2 - w / 2
        return res
