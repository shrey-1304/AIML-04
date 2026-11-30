"""Milestone 1: explore BDD100K detection labels — class balance, box sizes, conditions.

    python -m avp.data.explore_bdd --labels data/bdd100k/labels/det_20/det_train.json --out reports/bdd_explore
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from avp.data.bdd_common import iter_boxes, load_frames  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="reports/bdd_explore")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    frames = load_frames(a.labels)
    rows, img_rows = [], []
    for fr in frames:
        attrs = fr.get("attributes") or {}
        n = 0
        for cat, x1, y1, x2, y2, la in iter_boxes(fr):
            n += 1
            rows.append({"image": fr["name"], "category": cat, "w": x2 - x1, "h": y2 - y1,
                         "area": (x2 - x1) * (y2 - y1), "occluded": bool(la.get("occluded")),
                         "truncated": bool(la.get("truncated")), "timeofday": attrs.get("timeofday", "?"),
                         "weather": attrs.get("weather", "?"), "scene": attrs.get("scene", "?")})
        img_rows.append({"image": fr["name"], "boxes": n, **{k: attrs.get(k, "?") for k in ("timeofday", "weather", "scene")}})
    df, im = pd.DataFrame(rows), pd.DataFrame(img_rows)

    counts = df["category"].value_counts()
    small = (df["area"] < 32 * 32).groupby(df["category"]).mean()
    summary = {
        "images": len(im), "boxes": len(df), "boxes_per_image_mean": round(im["boxes"].mean(), 2),
        "class_counts": counts.to_dict(),
        "imbalance_ratio_max_min": round(counts.max() / max(1, counts.min()), 1),
        "small_box_fraction(<32x32)": {k: round(v, 3) for k, v in small.items()},
        "occluded_fraction": round(df["occluded"].mean(), 3),
        "timeofday": im["timeofday"].value_counts().to_dict(),
        "weather": im["weather"].value_counts().to_dict(),
        "scene": im["scene"].value_counts().to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    counts.plot.bar(ax=ax[0], logy=True, title="Boxes per class (log)")
    df["area"].clip(upper=200_000).plot.hist(bins=60, ax=ax[1], logy=True, title="Box area (px²)")
    pd.crosstab(df["category"], df["timeofday"]).plot.bar(ax=ax[2], logy=True, title="Class × time of day")
    fig.tight_layout()
    fig.savefig(out / "class_balance.png", dpi=120)

    md = ["| class | boxes | share | small (<32²) |", "|---|---|---|---|"]
    for c, n in counts.items():
        md.append(f"| {c} | {n} | {n / len(df):.1%} | {small.get(c, 0):.0%} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nimages={len(im)}  boxes={len(df)}  imbalance max/min={summary['imbalance_ratio_max_min']}")


if __name__ == "__main__":
    main()
