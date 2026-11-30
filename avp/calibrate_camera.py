"""Camera intrinsics from chessboard images (OpenCV), used for the dashcam demo video.

    python -m avp.calibrate_camera --images data/udacity/camera_cal --cols 9 --rows 6 --out configs/camera_udacity.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--out", default="configs/camera_udacity.json")
    a = ap.parse_args()
    objp = np.zeros((a.rows * a.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2)
    obj, img, size, used = [], [], None, []
    for f in sorted(a.images.glob("*.jpg")):
        gray = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (a.cols, a.rows), None)
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            obj.append(objp)
            img.append(corners)
            used.append(f.name)
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    out = {"image_size": list(size), "fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]),
           "cy": float(K[1, 2]), "dist": dist.ravel().tolist(), "rms_reprojection_px": float(rms),
           "images_used": len(used), "images_total": len(list(a.images.glob('*.jpg')))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
