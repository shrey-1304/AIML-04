"""Milestone 3c: compare classical vs learned lane detection on the same BDD100K val images.

Metric: pixel precision / recall / F1 with a tolerance (a predicted pixel counts if a GT pixel
is within `tol` px, and vice versa), restricted to the classical detector's ROI so the
classical method is not penalised for lanes it never looks at. Also reports latency.

    python -m avp.compare_lanes --images data/bdd100k/images/100k/val --masks data/lane_masks/val \
        --seg-weights models/lane_unet.pt --limit 500
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from avp.perception.lanes_classical import ClassicalLaneDetector


def tolerant_prf(pred: np.ndarray, gt: np.ndarray, tol: int = 5) -> tuple[float, float, float, float]:
    """Return (matched_pred, total_pred, matched_gt, total_gt) pixel counts."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    p, g = pred > 0, gt > 0
    p_ok = np.logical_and(p, cv2.dilate(g.astype(np.uint8), k) > 0).sum()
    g_ok = np.logical_and(g, cv2.dilate(p.astype(np.uint8), k) > 0).sum()
    return float(p_ok), float(p.sum()), float(g_ok), float(g.sum())


def summarise(acc, times):
    pp, pt, gg, gt = acc
    prec, rec = pp / max(1, pt), gg / max(1, gt)
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
            "mean_ms": round(float(np.mean(times)), 2), "fps": round(1000 / max(1e-6, float(np.mean(times))), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--masks", required=True, type=Path)
    ap.add_argument("--seg-weights", default=None)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--tol", type=int, default=5)
    ap.add_argument("--out", default="reports/lane_comparison")
    ap.add_argument("--save-examples", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    methods = {"classical": None}
    if a.seg_weights:
        from avp.perception.lanes_seg import SegLaneDetector

        methods["seg"] = SegLaneDetector(a.seg_weights)
    acc = {m: np.zeros(4) for m in methods}
    times = {m: [] for m in methods}

    masks = sorted(a.masks.glob("*.png"))[: a.limit]
    for i, mp in enumerate(masks):
        img = cv2.imread(str(a.images / (mp.stem + ".jpg")))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = cv2.resize(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_NEAREST)
        classical = ClassicalLaneDetector(smooth=0.0)  # fresh per image: still frames, no temporal prior
        roi = np.zeros((h, w), np.uint8)
        cv2.fillPoly(roi, [classical.roi_polygon(h, w)], 255)
        gt_roi = cv2.bitwise_and(gt, roi)
        preds = {}
        for name in methods:
            det = classical if name == "classical" else methods[name]
            t0 = time.perf_counter()
            res = det.detect(img)
            times[name].append((time.perf_counter() - t0) * 1e3)
            preds[name] = cv2.bitwise_and(res.mask, roi)
            acc[name] += tolerant_prf(preds[name], gt_roi, a.tol)
        if i < a.save_examples:
            panels = [img.copy()]
            for name, pm in [("ground truth", gt_roi), *preds.items()]:
                vis = img.copy()
                vis[pm > 0] = (0, 255, 0)
                cv2.putText(vis, name, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                panels.append(vis)
            cv2.imwrite(str(out / f"example_{i}.jpg"), cv2.resize(np.vstack(panels), None, fx=0.5, fy=0.5))

    report = {m: summarise(acc[m], times[m]) for m in methods}
    report["images"] = len(times["classical"])
    report["tolerance_px"] = a.tol
    (out / "results.json").write_text(json.dumps(report, indent=2))
    lines = ["| method | precision | recall | F1 | ms/frame | FPS |", "|---|---|---|---|---|---|"]
    for m in methods:
        r = report[m]
        lines.append(f"| {m} | {r['precision']} | {r['recall']} | {r['f1']} | {r['mean_ms']} | {r['fps']} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
