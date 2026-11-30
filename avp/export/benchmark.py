"""Milestone 6b: benchmark latency/FPS of the detector before and after optimisation.

    python -m avp.export.benchmark --weights best.pt best.onnx best.engine --source data/bdd100k/images/100k/val \
        --frames 300 [--val datasets/bdd100k_yolo/data.yaml] [--wandb]

Reports per-format mean/p50/p95 end-to-end latency, Ultralytics' pre/infer/post split,
FPS and speed-up vs the first entry; optional mAP check shows accuracy is retained.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def load_frames(source: str | None, n: int, size=(1280, 720)) -> list[np.ndarray]:
    if source:
        p = Path(source)
        if p.is_dir():
            files = sorted(x for x in p.iterdir() if x.suffix.lower() in {".jpg", ".png"})[:n]
            return [cv2.imread(str(f)) for f in files]
        cap, frames = cv2.VideoCapture(source), []
        while len(frames) < n:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        return frames
    print("WARNING: no --source, using random frames (latency only, meaningless detections)")
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8) for _ in range(n)]


def bench(weights: str, frames, imgsz: int, device, half: bool, warmup: int = 20) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights, task="detect")
    kw = dict(imgsz=imgsz, device=device, verbose=False, **({"half": True} if half else {}))
    for fr in frames[:warmup]:
        model.predict(fr, **kw)
    lat, split = [], {"preprocess": [], "inference": [], "postprocess": []}
    for fr in frames:
        t0 = time.perf_counter()
        r = model.predict(fr, **kw)[0]
        lat.append((time.perf_counter() - t0) * 1e3)
        for k in split:
            split[k].append(r.speed[k])
    lat = np.array(lat)
    return {"weights": weights, "half": half, "frames": len(frames), "mean_ms": round(float(lat.mean()), 2),
            "p50_ms": round(float(np.percentile(lat, 50)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2),
            "fps": round(1000.0 / float(lat.mean()), 1),
            **{f"{k}_ms": round(float(np.mean(v)), 2) for k, v in split.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--source", default=None)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=0)
    ap.add_argument("--half-pt", action="store_true", help="also benchmark the .pt in FP16")
    ap.add_argument("--val", default=None, help="data.yaml: also measure mAP for each format")
    ap.add_argument("--out", default="reports/benchmark")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()

    frames = load_frames(a.source, a.frames)
    runs = []
    for w in a.weights:
        if not Path(w).exists():
            print(f"skip missing {w}")
            continue
        runs.append(bench(w, frames, a.imgsz, a.device, half=False))
        if a.half_pt and w.endswith(".pt"):
            runs.append(bench(w, frames, a.imgsz, a.device, half=True))
    if a.val:
        from ultralytics import YOLO

        for r in runs:
            m = YOLO(r["weights"], task="detect").val(data=a.val, imgsz=a.imgsz, batch=1, device=a.device,
                                                       half=r["half"], plots=False, verbose=False)
            r["mAP50"], r["mAP50-95"] = round(float(m.box.map50), 4), round(float(m.box.map), 4)
    base = runs[0]["mean_ms"] if runs else 1
    for r in runs:
        r["speedup"] = round(base / r["mean_ms"], 2)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(runs, indent=2))
    cols = ["weights", "half", "mean_ms", "p50_ms", "p95_ms", "inference_ms", "fps", "speedup", "mAP50-95"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in runs]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    if a.wandb:
        import wandb

        run = wandb.init(project="avp-perception", job_type="benchmark")
        run.log({"benchmark": wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in runs])})
        run.finish()


if __name__ == "__main__":
    main()
