# Processed data (`make processed` → `avp/data/process_kitti.py`)

| File | Content |
|---|---|
| `kitti_boxes.parquet` | one row per ground-truth box (40,570 rows): `split, image, class, x1, y1, x2, y2` (pixels), `img_w, img_h` |
| `class_balance.csv` | boxes per class × split |
| `summary.json` | image and box counts, imbalance ratio, fraction of small boxes, image sizes |
| `val_sample/` | 20 KITTI validation images + YOLO labels (fixed seed 0) for quick inference checks |

| | train | val |
|---|---|---|
| images | 5,985 | 1,496 |
| boxes | 32,442 | 8,128 |

Class balance (train boxes): car 23,026 (71.0%) · pedestrian 3,566 · van 2,359 · cyclist 1,275 · truck 871 · misc 765 ·
tram 394 · person_sitting 186 → max/min ratio 123.8. 11.2% of all boxes are under 25 px tall.
Images are 1242×375 (6,057 of 7,481) or slightly smaller variants of it.

KITTI is CC BY-NC-SA 3.0 — the label table and the 20 sample images are redistributed under the same terms.
