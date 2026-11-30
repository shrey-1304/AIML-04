# Limitations and what was not run

Simulation / research use only. Not a safety-rated system; never use on a real vehicle.

## Not executed for this submission (code present, results absent)
| Component | Status | Why |
|---|---|---|
| CARLA + ROS2 closed loop (`ros2_ws/`, `scripts/spawn_obstacle.py`) | code + launch file; not run | build environment had no GPU, no CARLA server and no ROS2 install; the same `Pipeline` class was run on real dashcam video instead |
| TensorRT engine | export path present (`--trt`); not built | requires an NVIDIA GPU + TensorRT; only CPU PyTorch vs ONNX Runtime was benchmarked |
| MiDaS monocular depth (`avp/perception/depth.py`) | code present; disabled in configs | the MiDaS model code/weights could not be loaded in the build environment; distances use the size and ground-plane cues |
| Learned lane segmentation (`lanes_seg.py`, `train_lane_seg.py`, `compare_lanes.py`) | code present; not trained | no lane annotations (BDD100K / CULane / TuSimple) were reachable; only the classical detector was evaluated, qualitatively |
| Distance accuracy vs LiDAR (`eval_distance_kitti.py`) | code present; not run | the KITTI conversion used has 2D boxes only (no 3D locations) |

## Model and method limitations
* **Short CPU training.** YOLOv8n was fine-tuned for 6 epochs on 25% of the KITTI training images (1,496 images) at
  416 px on a 2-core CPU. mAP is far below what a full GPU run reaches; the numbers show the pipeline works, not a
  tuned detector.
* **Class imbalance**: cars are 71% of boxes; person_sitting (186 train boxes) and tram (394) are learned poorly.
* **Small objects**: 11.2% of boxes are under 25 px tall; at 416 px input many of them are lost.
* **Domain shift**: KITTI (Karlsruhe, 2011) → Udacity highway (US) → CARLA (rendered) are all different domains.
* **Distance** uses assumed class heights and, for the dashcam, an assumed camera height (1.2 m); the ground-plane cue
  assumes a flat road and zero pitch. Without ground truth, only the agreement between the two cues is reported.
* **Lanes**: the classical method models two straight ego-lane lines; it fails on curves, worn paint, shadows and
  glare, and is tuned by hand.
* **Tracking**: ByteTrack is motion/IoU-based; ID switches under occlusion reset the TTC estimate.
* **Brake logic** is a toy AEB: no ego-speed input, no braking-distance model, no prediction for crossing pedestrians.
