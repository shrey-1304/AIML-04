"""Milestone 4: quantify distance-estimation error on KITTI (which has LiDAR-derived 3D ground truth).

Uses GT 2D boxes so the number isolates *distance* error from detection error.

    python -m avp.eval_distance_kitti --kitti data/kitti/training --limit 500 [--midas]

KITTI layout: training/image_2/*.png, training/label_2/*.txt, training/calib/*.txt
label_2 columns: type trunc occ alpha x1 y1 x2 y2 h w l X Y Z ry   (Z = forward distance in metres)
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from avp.perception.distance import Camera, DistanceEstimator

KITTI_TO_OURS = {"Car": "car", "Van": "car", "Truck": "truck", "Pedestrian": "pedestrian", "Cyclist": "rider"}
BANDS = [(0, 10), (10, 20), (20, 40), (40, 80)]


def read_calib(path: Path, cam_height: float) -> Camera:
    for line in path.read_text().splitlines():
        if line.startswith("P2:"):
            P = np.array(line.split()[1:], dtype=float).reshape(3, 4)
            return Camera(P[0, 0], P[1, 1], P[0, 2], P[1, 2], cam_height)
    raise ValueError(f"no P2 in {path}")


def read_labels(path: Path):
    for line in path.read_text().splitlines():
        f = line.split()
        if f[0] not in KITTI_TO_OURS or float(f[1]) > 0.5 or int(f[2]) >= 2:
            continue
        yield KITTI_TO_OURS[f[0]], tuple(map(float, f[4:8])), float(f[13])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitti", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--midas", action="store_true")
    ap.add_argument("--cam-height", type=float, default=1.65)
    ap.add_argument("--out", default="reports/distance_kitti.json")
    a = ap.parse_args()

    depth_model = None
    if a.midas:
        from avp.perception.depth import MidasDepth

        depth_model = MidasDepth()

    errs = defaultdict(lambda: defaultdict(list))  # method -> band -> [(abs err, rel err)]
    files = sorted((a.kitti / "label_2").glob("*.txt"))[: a.limit]
    for lf in files:
        objs = list(read_labels(lf))
        if not objs:
            continue
        cam = read_calib(a.kitti / "calib" / lf.name, a.cam_height)
        depth = None
        if depth_model is not None:
            depth = depth_model(cv2.imread(str(a.kitti / "image_2" / (lf.stem + ".png"))))
        est = DistanceEstimator(cam, scale_smooth=0.0).estimate([o[1] for o in objs], [o[0] for o in objs], depth)
        for (_, _, z_gt), p in zip(objs, est):
            band = next((f"{lo}-{hi}m" for lo, hi in BANDS if lo <= z_gt < hi), None)
            if band is None:
                continue
            for method in ("size", "ground", "midas", "fused"):
                z = p.get(method)
                if z is not None:
                    errs[method][band].append((abs(z - z_gt), abs(z - z_gt) / z_gt))

    report = {}
    for method, bands in errs.items():
        report[method] = {}
        for band, v in sorted(bands.items(), key=lambda kv: int(kv[0].split("-")[0])):
            v = np.array(v)
            report[method][band] = {"n": len(v), "MAE_m": round(float(v[:, 0].mean()), 2),
                                    "AbsRel": round(float(v[:, 1].mean()), 3)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
