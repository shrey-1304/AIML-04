"""Convert BDD100K detection JSON to the YOLO (Ultralytics) dataset layout.

    python -m avp.data.bdd_to_yolo \
        --images-root data/bdd100k/images/100k \
        --train-labels data/bdd100k/labels/det_20/det_train.json \
        --val-labels   data/bdd100k/labels/det_20/det_val.json \
        --out datasets/bdd100k_yolo --limit-train 20000

Images are symlinked (use --copy on Windows). Writes <out>/data.yaml.
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import yaml
from PIL import Image

from avp.data.bdd_common import YOLO_CLASSES, iter_boxes, load_frames, to_yolo

CLS_ID = {c: i for i, c in enumerate(YOLO_CLASSES)}


def convert_split(frames, img_dir: Path, out: Path, split: str, limit: int | None, copy: bool, seed: int) -> int:
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    if limit and len(frames) > limit:
        frames = random.Random(seed).sample(frames, limit)
    n = 0
    for fr in frames:
        src = img_dir / fr["name"]
        if not src.exists():
            continue
        with Image.open(src) as im:
            w, h = im.size
        lines = []
        for cat, x1, y1, x2, y2, _ in iter_boxes(fr):
            if cat in CLS_ID and (b := to_yolo(x1, y1, x2, y2, w, h)):
                lines.append(f"{CLS_ID[cat]} " + " ".join(f"{v:.6f}" for v in b))
        dst = out / "images" / split / fr["name"]
        if not dst.exists():
            shutil.copy2(src, dst) if copy else dst.symlink_to(src.resolve())
        (out / "labels" / split / (Path(fr["name"]).stem + ".txt")).write_text("\n".join(lines))
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-root", required=True, type=Path, help="folder containing train/ and val/")
    ap.add_argument("--train-labels", required=True)
    ap.add_argument("--val-labels", required=True)
    ap.add_argument("--out", default="datasets/bdd100k_yolo", type=Path)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    for split, lab, lim in [("train", a.train_labels, a.limit_train), ("val", a.val_labels, a.limit_val)]:
        n = convert_split(load_frames(lab), a.images_root / split, a.out, split, lim, a.copy, a.seed)
        print(f"{split}: {n} images")

    cfg = {"path": str(a.out.resolve()), "train": "images/train", "val": "images/val",
           "names": {i: c for i, c in enumerate(YOLO_CLASSES)}}
    (a.out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"wrote {a.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
