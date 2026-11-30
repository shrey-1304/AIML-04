"""`make use-pretrained`: validate the saved detector (no training) and compare with trained_models/yolo_val_metrics.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    from ultralytics import YOLO

    saved = json.loads(Path("trained_models/yolo_val_metrics.json").read_text())
    m = YOLO("trained_models/yolo_kitti.pt").val(data=str(Path("configs/kitti.yaml").resolve()), imgsz=saved["imgsz"],
                                                 batch=16, device="cpu", plots=False, verbose=False)
    got = {"mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4)}
    print(f"KITTI val (1496 images): mAP50 {got['mAP50']} (saved {saved['mAP50']}), "
          f"mAP50-95 {got['mAP50-95']} (saved {saved['mAP50-95']})")
    ok = all(abs(got[k] - saved[k]) < 1e-3 for k in got)
    print("MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
