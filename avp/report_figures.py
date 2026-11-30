"""Figures for the report/slides, generated only from saved artifacts (trained_models/, reports/).

    python -m avp.report_figures     # -> docs/figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

F = Path("docs/figures")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def training_curves():
    log = json.loads(Path("trained_models/yolo_training_log.json").read_text())
    ep = [e["epoch"] for e in log["epochs"]]
    g = lambda k: [e[k] for e in log["epochs"]]  # noqa: E731
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for k, lab in [("train/box_loss", "train box"), ("train/cls_loss", "train cls"), ("train/dfl_loss", "train dfl"),
                   ("val/box_loss", "val box"), ("val/cls_loss", "val cls")]:
        ax[0].plot(ep, g(k), "o-", ms=4, label=lab)
    ax[0].set(title="YOLOv8n on KITTI — losses per epoch", xlabel="epoch")
    ax[0].legend(ncol=2, fontsize=9)
    ax[1].plot(ep, g("metrics/mAP50(B)"), "o-", label="mAP50")
    ax[1].plot(ep, g("metrics/mAP50-95(B)"), "s-", label="mAP50-95")
    ax[1].plot(ep, g("metrics/precision(B)"), ":", label="precision")
    ax[1].plot(ep, g("metrics/recall(B)"), ":", label="recall")
    ax[1].set(title="Validation (1,496 KITTI val images)", xlabel="epoch", ylim=(0, 0.6))
    ax[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(F / "yolo_training_curves.png", dpi=140)


def per_class():
    m = json.loads(Path("trained_models/yolo_val_metrics.json").read_text())
    names = list(m["per_class_mAP50"])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, [m["per_class_mAP50"][n] for n in names], 0.4, label="mAP50", color="#F59E0B")
    ax.bar(x + 0.2, [m["per_class_mAP50-95"][n] for n in names], 0.4, label="mAP50-95", color="#1F2937")
    ax.set_xticks(x, names, rotation=20)
    ax.set(ylim=(0, 1), title=f"Per-class AP on KITTI val — overall mAP50 {m['mAP50']}, mAP50-95 {m['mAP50-95']}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(F / "yolo_per_class.png", dpi=140)


def demo_montage():
    frames = sorted(Path("reports/demo").glob("frame_*.png"))
    ims = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in frames[:4]]
    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    for a, im, f in zip(ax.ravel(), ims, frames):
        a.imshow(im)
        a.set_title(f"dashcam frame {int(f.stem.split('_')[1])}", fontsize=11)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(F / "demo_frames.png", dpi=110)


def main():
    F.mkdir(parents=True, exist_ok=True)
    training_curves()
    per_class()
    demo_montage()
    print("figures written to", F)


if __name__ == "__main__":
    main()
