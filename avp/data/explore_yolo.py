"""Milestone 1: explore a YOLO-format detection dataset (KITTI from Ultralytics) — class balance, box sizes.

    python -m avp.data.explore_yolo --data configs/kitti.yaml --out reports/kitti_explore
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402


def load_split(root: Path, split: str, names: dict) -> pd.DataFrame:
    rows = []
    for lf in sorted((root / "labels" / split).glob("*.txt")):
        imgs = list((root / "images" / split).glob(lf.stem + ".*"))
        if not imgs:
            continue
        with Image.open(imgs[0]) as im:
            w, h = im.size
        for line in lf.read_text().split("\n"):
            if not line.strip():
                continue
            c, _, _, bw, bh = map(float, line.split())
            rows.append({"split": split, "image": lf.stem, "class": names[int(c)], "w_px": bw * w, "h_px": bh * h,
                         "img_w": w, "img_h": h})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/kitti.yaml")
    ap.add_argument("--out", default="reports/kitti_explore")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.data))
    root = Path(cfg["path"])
    names = {int(k): v for k, v in cfg["names"].items()}
    df = pd.concat([load_split(root, s, names) for s in ("train", "val")], ignore_index=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    counts = pd.crosstab(df["class"], df["split"]).sort_values("train", ascending=False)
    small = (df["h_px"] < 25).groupby(df["class"]).mean()
    imgs = df.groupby("split")["image"].nunique().to_dict()
    summary = {
        "images": imgs, "boxes": df["split"].value_counts().to_dict(),
        "class_counts_train": counts["train"].to_dict(), "class_counts_val": counts["val"].to_dict(),
        "imbalance_ratio_max_min_train": round(counts["train"].max() / max(1, counts["train"].min()), 1),
        "small_box_fraction_h_lt_25px": {k: round(v, 3) for k, v in small.items()},
        "image_sizes": df.groupby(["img_w", "img_h"]).image.nunique().reset_index().values.tolist(),
        "boxes_per_image_mean": round(len(df) / df["image"].nunique(), 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=int))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    counts.plot.bar(ax=ax[0], logy=True, title="KITTI boxes per class (log scale)")
    ax[0].set_xlabel("")
    df[df.split == "train"].boxplot(column="h_px", by="class", ax=ax[1], rot=45, showfliers=False)
    ax[1].set_title("Box height (px) by class — train")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(out / "class_balance.png", dpi=130)

    md = ["| class | train boxes | val boxes | share (train) | height < 25 px |", "|---|---|---|---|---|"]
    tot = counts["train"].sum()
    for c, r in counts.iterrows():
        md.append(f"| {c} | {r['train']} | {r['val']} | {r['train'] / tot:.1%} | {small.get(c, 0):.0%} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(json.dumps({k: summary[k] for k in ("images", "boxes", "imbalance_ratio_max_min_train")}, default=int))


if __name__ == "__main__":
    main()
