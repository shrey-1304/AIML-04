# Results

Every number below is copied from a saved artifact: `trained_models/yolo_*.json`, `reports/benchmark/*.json`,
`reports/demo/demo.json`, `data/processed/summary.json`, `configs/camera_udacity.json`, `docs/evidence/*.txt`.
Hardware for everything: 2-core CPU, no GPU.

## 1. Data (KITTI 2D detection)
5,985 training / 1,496 validation images; 32,442 / 8,128 boxes; 8 classes. Cars are 71.0% of training boxes;
max/min class ratio 123.8 (car vs person_sitting); 11.2% of boxes are under 25 px tall.
![](figures/kitti_class_balance.png)

## 2. Detector — YOLOv8n fine-tuned on KITTI
COCO-pretrained YOLOv8n; 6 epochs; 416 px; batch 16; 25% of the training images (1,496); seed 0, deterministic mode;
1,490 s of CPU training. Validation on **all 1,496 KITTI val images**:

| Metric | Value |
|---|---|
| **mAP50** | **0.405** |
| **mAP50-95** | **0.217** |
| Precision | 0.480 |
| Recall | 0.397 |

| Class | mAP50 | mAP50-95 |
|---|---|---|
| car | 0.792 | 0.490 |
| truck | 0.600 | 0.376 |
| pedestrian | 0.448 | 0.188 |
| tram | 0.388 | 0.172 |
| van | 0.357 | 0.230 |
| person_sitting | 0.306 | 0.116 |
| cyclist | 0.191 | 0.081 |
| misc | 0.157 | 0.084 |

Validation mAP50 rose every epoch (0.238 → 0.285 → 0.314 → 0.345 → 0.373 → 0.406 in `results.csv`), so training
stopped before convergence — the limit was CPU time, not the model. Classes with many examples (car, truck) score
well; rare or visually ambiguous ones (cyclist, misc, person_sitting) do not.
![](figures/yolo_training_curves.png)
![](figures/yolo_per_class.png)

`make use-pretrained` reloads `trained_models/yolo_kitti.pt` and re-validates: mAP50 0.4047 / mAP50-95 0.2171 → **MATCH**.

## 3. Optimisation — PyTorch vs ONNX Runtime (CPU)
200 KITTI val frames, 416 px, batch 1, after 20 warm-up frames (`reports/benchmark/results.json`):

| Format | Mean latency | p50 | p95 | Model inference | FPS | Speed vs .pt | Val mAP50 / mAP50-95 |
|---|---|---|---|---|---|---|---|
| PyTorch `.pt` | 15.1 ms | 14.5 ms | 18.9 ms | 14.0 ms | 66.1 | 1.00× | 0.405 / 0.217 (batch 16) |
| ONNX Runtime `.onnx` | 31.5 ms | 31.6 ms | 32.0 ms | 29.9 ms | 31.8 | 0.48× | 0.408 / 0.221 (batch 1) |

On this CPU the ONNX Runtime CPU provider is about **2× slower** than PyTorch. The export itself is correct — accuracy
is retained (the small mAP difference comes from batch-1 vs batch-16 letterbox padding). The speed-up the brief
targets comes from TensorRT on an NVIDIA GPU (`python -m avp.export.export_models --trt`), which was not available,
so no TensorRT number is reported.

## 4. Demo — full pipeline on real dashcam video
Udacity `project_video.mp4` (1,260 frames, 1280×720), camera intrinsics from chessboard calibration
(fx 1156.5, fy 1151.3, cx 671.3, cy 389.2; 17 of 20 boards detected; RMS reprojection error 1.00 px).
Run: `make demo` → `reports/demo/` (annotated `demo.mp4`, per-frame log, stills).

| Measure | Value |
|---|---|
| Frames processed | 1,260 |
| End-to-end throughput | 24.8 FPS |
| Mean latency: detect + track / lanes / distance + control / total | 25.3 / 6.8 / 0.1 / 32.2 ms |
| p95 total latency | 36.5 ms |
| Unique track IDs · mean track length | 20 · 86.9 frames |
| Frames with both ego-lane lines (incl. lines held over from previous frames) | 1,260 |
| Frames with a brake command | 0 (no obstacle entered the ego lane within 8 m / 2 s TTC) |
| Size-prior vs ground-plane distance, median relative disagreement | 0.393 over 1,738 box pairs |

The two distance cues disagree by a median of 39%. There is no ground-truth distance for this video, so this is a
consistency check, not an accuracy measurement; it reflects the assumed class heights and the assumed 1.2 m camera
height (see LIMITATIONS).
![](figures/demo_frames.png)

## 5. Tests
`pytest -v` → **9 passed** (classical lanes on synthetic roads incl. temporal memory, pinhole distance maths,
MiDaS scale fitting, ego-path and TTC logic, brake policy, BDD parsing / YOLO conversion, lane-metric tolerance,
end-to-end pipeline braking for an approaching car). Output: `docs/evidence/pytest_output.txt`.

## 6. Not measured (see LIMITATIONS.md)
CARLA/ROS2 closed loop, TensorRT latency, MiDaS depth, learned lane segmentation, distance error against LiDAR.
