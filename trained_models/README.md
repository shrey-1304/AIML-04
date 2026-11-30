# Trained models (load without retraining: `make use-pretrained`)

| File | What |
|---|---|
| `yolo_kitti.pt` | YOLOv8n fine-tuned on KITTI 2D detection (8 classes), Ultralytics checkpoint |
| `yolo_kitti.onnx` | the same model exported to ONNX (opset 17, 416×416, simplified) — `make export` |
| `yolo_training_log.json` | every epoch: train box/cls/dfl loss, val losses, precision, recall, mAP50, mAP50-95, learning rates, cumulative time; `best_epoch` 6 |
| `yolo_val_metrics.json` | final validation on all 1,496 KITTI val images: mAP50 0.4047, mAP50-95 0.2171, precision 0.4804, recall 0.3971, per-class AP |

Training run (`python -m avp.train_yolo`, defaults = this run): start from COCO-pretrained `yolov8n.pt`; 6 epochs;
416 px; batch 16; `fraction 0.25` (1,496 of 5,985 training images); cosine LR; mosaic off for the last 2 epochs;
`seed 0`, `deterministic True`; 2-core CPU, no GPU, 1,490 s in total (~248 s per epoch including validation).
Validation mAP50 rose every epoch (0.238 → 0.406), so the model had **not converged** — more epochs, all training
images and a GPU would raise it substantially.

Full Ultralytics run outputs (curves, confusion matrix, PR curves, validation predictions): `reports/yolo_run/`.
W&B run (offline mode, no network during training): `wandb/offline-run-20261129_125948-kitti_yolov8n_20261129_125948`
— upload with `wandb sync wandb/offline-run-*`.

Loading in code:
```python
from ultralytics import YOLO
model = YOLO("trained_models/yolo_kitti.pt")        # or yolo_kitti.onnx
model.track(frame, persist=True, tracker="bytetrack.yaml")
```
