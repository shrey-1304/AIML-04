import cv2
import numpy as np

from avp.perception.lanes_classical import ClassicalLaneDetector


def _road(h=720, w=1280):
    img = np.full((h, w, 3), 40, np.uint8)
    cv2.line(img, (200, 720), (560, 450), (255, 255, 255), 10)    # left marking
    cv2.line(img, (1080, 720), (720, 450), (255, 255, 255), 10)   # right marking
    return img


def test_detects_both_ego_lines_with_correct_slopes():
    r = ClassicalLaneDetector().detect(_road())
    assert r.left and r.right
    lx1, ly1, lx2, ly2 = r.left
    rx1, ry1, rx2, ry2 = r.right
    assert lx2 > lx1 and ly2 < ly1          # left line leans right going up (negative slope)
    assert rx2 < rx1 and ry2 < ry1          # right line leans left going up
    assert abs(lx1 - 200) < 40 and abs(rx1 - 1080) < 40
    assert abs(r.center_offset_px) < 30
    assert r.mask.any()


def test_temporal_memory_survives_dropped_frames():
    det = ClassicalLaneDetector(max_missing=3)
    det.detect(_road())
    blank = np.full((720, 1280, 3), 40, np.uint8)
    assert det.detect(blank).left is not None      # held from previous frame
    for _ in range(3):
        det.detect(blank)
    assert det.detect(blank).left is None          # forgotten after max_missing
