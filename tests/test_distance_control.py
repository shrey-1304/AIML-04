import math

import numpy as np

from avp.control import BrakePolicy, TTCTracker, in_ego_path
from avp.perception.distance import Camera, DistanceEstimator, distance_from_ground, distance_from_size
from avp.perception.types import LaneResult, Track

CAM = Camera.from_fov(1280, 720, 90.0, 1.6)   # f = 640 px


def _car_box_at(z, cx=640.0):
    """Box of a 1.5 m tall car whose bottom touches the road at distance z."""
    y2 = CAM.cy + CAM.fy * CAM.height_m / z
    h = CAM.fy * 1.5 / z
    return (cx - h, y2 - h, cx + h, y2)


def test_pinhole_cues_recover_distance():
    assert math.isclose(CAM.fx, 640.0)
    box = _car_box_at(20.0)
    assert math.isclose(distance_from_size(box, "car", CAM), 20.0, rel_tol=1e-6)
    assert math.isclose(distance_from_ground(box, CAM), 20.0, rel_tol=1e-6)
    assert distance_from_ground((0, 0, 10, CAM.cy - 5), CAM) is None   # above horizon


def test_midas_scale_is_fitted_from_geometry():
    zs = [10.0, 20.0, 40.0]
    boxes = [_car_box_at(z, cx=300 + 300 * i) for i, z in enumerate(zs)]
    depth = np.full((720, 1280), 1e-3, np.float32)
    k = 7.0  # arbitrary MiDaS scale: inverse depth = k / z
    for b, z in zip(boxes, zs):
        x1, y1, x2, y2 = map(int, b)
        depth[y1:y2, x1:x2] = k / z
    parts = DistanceEstimator(CAM).estimate(boxes, ["car"] * 3, depth)
    for p, z in zip(parts, zs):
        assert math.isclose(p["midas"], z, rel_tol=0.05)
        assert math.isclose(p["fused"], z, rel_tol=0.05)


def test_ego_path_with_and_without_lanes():
    lanes = LaneResult(left=(200, 720, 560, 450), right=(1080, 720, 720, 450))
    assert in_ego_path((600, 500, 680, 600), lanes, 1280)
    assert not in_ego_path((1150, 500, 1250, 600), lanes, 1280)
    assert in_ego_path((600, 500, 680, 600), None, 1280)
    assert not in_ego_path((0, 500, 100, 600), None, 1280)


def test_ttc_and_brake_policy():
    ttc = TTCTracker(alpha=1.0)
    assert ttc.update(1, 30.0, 0.0) is None
    t = ttc.update(1, 25.0, 0.5)                      # closing at 10 m/s
    assert math.isclose(t, 2.5, rel_tol=1e-6)
    assert ttc.update(-1, 10.0, 1.0) is None          # untracked boxes have no TTC

    pol = BrakePolicy(min_distance_m=8.0, ttc_s=2.0)
    near = Track(1, 2, "car", 0.9, (0, 0, 1, 1), distance_m=5.0, in_ego_path=True)
    side = Track(2, 2, "car", 0.9, (0, 0, 1, 1), distance_m=3.0, in_ego_path=False)
    fast = Track(3, 0, "pedestrian", 0.9, (0, 0, 1, 1), distance_m=15.0, ttc_s=1.0, in_ego_path=True)
    assert pol.decide([side]) == (0.0, "")
    assert pol.decide([near])[0] == 1.0
    b, why = pol.decide([fast])
    assert 0.3 <= b < 1.0 and "TTC" in why
