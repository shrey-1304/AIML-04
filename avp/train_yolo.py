"""Milestone 2/7: fine-tune COCO-pretrained YOLOv8 on KITTI with Weights & Biases logging.

    python -m avp.train_yolo                                  # settings below = the run in trained_models/
    WANDB_MODE=online python -m avp.train_yolo ...            # default is offline; `wandb sync wandb/offline-run-*`

Writes trained_models/yolo_kitti.pt, trained_models/yolo_training_log.json (per-epoch losses + val mAP from
Ultralytics' results.csv), trained_models/yolo_val_metrics.json (final val, per-class).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd

MODEL_DIR = Path("trained_models")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/kitti.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="COCO-pretrained start point")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=0.25, help="fraction of the 5985 train images (CPU budget)")
    ap.add_argument("--project", default="avp-perception")
    ap.add_argument("--name", default="kitti_yolov8n")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()

    os.environ.setdefault("WANDB_MODE", "offline")
    from ultralytics import YOLO, settings

    settings.update({"wandb": not a.no_wandb})
    data = str(Path(a.data).resolve())
    model = YOLO(a.model)
    model.train(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, fraction=a.fraction,
                project=str(Path(a.project).resolve()), name=a.name, device=a.device, workers=a.workers,
                exist_ok=True, seed=a.seed, deterministic=True, cos_lr=True, close_mosaic=2, patience=10,
                plots=True, amp=False)

    run_dir = Path(a.project) / a.name
    MODEL_DIR.mkdir(exist_ok=True)
    shutil.copy2(run_dir / "weights" / "best.pt", MODEL_DIR / "yolo_kitti.pt")

    res = pd.read_csv(run_dir / "results.csv")
    res.columns = [c.strip() for c in res.columns]
    best_row = res.loc[res["metrics/mAP50-95(B)"].idxmax()]
    log = {"base_model": a.model, "data": "KITTI 2D (Ultralytics YOLO format)", "args": vars(a),
           "best_epoch": int(best_row["epoch"]), "epochs": res.round(5).to_dict(orient="records")}
    (MODEL_DIR / "yolo_training_log.json").write_text(json.dumps(log, indent=2))

    best = YOLO(str(MODEL_DIR / "yolo_kitti.pt"))
    m = best.val(data=data, imgsz=a.imgsz, batch=a.batch, device=a.device, plots=True,
                 project=str(Path(a.project).resolve()), name=a.name + "_val", exist_ok=True)
    names = best.names
    summary = {"weights": str(MODEL_DIR / "yolo_kitti.pt"), "val_images": 1496, "imgsz": a.imgsz,
               "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4),
               "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
               "per_class_mAP50": {names[int(c)]: round(float(m.box.ap50[i]), 4) for i, c in enumerate(m.box.ap_class_index)},
               "per_class_mAP50-95": {names[int(c)]: round(float(m.box.ap[i]), 4) for i, c in enumerate(m.box.ap_class_index)},
               "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()}}
    (MODEL_DIR / "yolo_val_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
