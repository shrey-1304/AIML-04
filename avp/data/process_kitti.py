"""`make processed`: build data/processed/ from the raw KITTI (YOLO-format) download.

Writes
  data/processed/kitti_boxes.parquet   one row per ground-truth box: split, image, class, pixel x1 y1 x2 y2, image size
  data/processed/class_balance.csv     boxes per class and split
  data/processed/summary.json          image/box counts, imbalance ratio, small-box fractions, image sizes
  data/processed/val_sample/           20 KITTI val images + labels (fixed seed) for quick inference checks
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

RAW = Path("data/kitti")
OUT = Path("data/processed")


def main() -> None:
    names = {int(k): v for k, v in yaml.safe_load(open("configs/kitti.yaml"))["names"].items()}
    rows = []
    for split in ("train", "val"):
        for lf in sorted((RAW / "labels" / split).glob("*.txt")):
            img = next((RAW / "images" / split).glob(lf.stem + ".*"), None)
            if img is None:
                continue
            with Image.open(img) as im:
                w, h = im.size
            for line in lf.read_text().split("\n"):
                if not line.strip():
                    continue
                c, cx, cy, bw, bh = map(float, line.split())
                rows.append({"split": split, "image": img.name, "class": names[int(c)],
                             "x1": round((cx - bw / 2) * w, 1), "y1": round((cy - bh / 2) * h, 1),
                             "x2": round((cx + bw / 2) * w, 1), "y2": round((cy + bh / 2) * h, 1), "img_w": w, "img_h": h})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "kitti_boxes.parquet", index=False)
    bal = pd.crosstab(df["class"], df["split"]).sort_values("train", ascending=False)
    bal.to_csv(OUT / "class_balance.csv")
    h = df["y2"] - df["y1"]
    summary = {
        "source": "KITTI 2D object detection (Ultralytics YOLO conversion), CC BY-NC-SA 3.0",
        "images": df.groupby("split")["image"].nunique().to_dict(),
        "boxes": df["split"].value_counts().to_dict(),
        "class_counts_train": bal["train"].to_dict(),
        "imbalance_ratio_train_max_over_min": round(float(bal["train"].max() / bal["train"].min()), 1),
        "boxes_per_image_mean": round(len(df) / df["image"].nunique(), 2),
        "fraction_boxes_height_lt_25px": round(float((h < 25).mean()), 3),
        "image_sizes": {f"{w}x{hh}": int(n) for (w, hh), n in df.groupby(["img_w", "img_h"])["image"].nunique().items()},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    sample = OUT / "val_sample"
    (sample / "images").mkdir(parents=True, exist_ok=True)
    (sample / "labels").mkdir(parents=True, exist_ok=True)
    vals = sorted((RAW / "images" / "val").glob("*.png"))
    for img in random.Random(0).sample(vals, 20):
        shutil.copy2(img, sample / "images" / img.name)
        shutil.copy2(RAW / "labels" / "val" / (img.stem + ".txt"), sample / "labels" / (img.stem + ".txt"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
