# API documentation

The stack exposes three interfaces: ROS2 topics (simulator integration), a Python API, and command-line tools.

## 1. ROS2 interface (`ros2_ws/src/avp_ros`)
| Topic | Type | Publisher → Subscriber | Notes |
|---|---|---|---|
| `/carla/ego/camera/image_raw` | `sensor_msgs/Image` (bgr8) | `carla_camera` → `perception` | sensor-data QoS, newest frame only |
| `/carla/ego/camera/camera_info` | `sensor_msgs/CameraInfo` | `carla_camera` → `perception` | K built from the CARLA FOV |
| `/avp/detections` | `std_msgs/String` (JSON) | `perception` → `control` | schema below |
| `/avp/annotated` | `sensor_msgs/Image` | `perception` → rqt / rviz | boxes, IDs, distance, TTC, lanes |
| `/avp/brake` | `std_msgs/Float32` (0–1) | `control` → `carla_camera` | after a 2-frame debounce |

Node parameters: `carla_camera` (host, port, tm_port, town, width, height, fov, fps, vehicle_filter, sync,
brake_hold_s, seed) · `perception` (config, camera_height_m, publish_annotated) · `control` (trigger_frames, event_log).
Launch: `ros2 launch avp_ros avp.launch.py config:=configs/pipeline.yaml carla_host:=localhost`.

`/avp/detections` message (one frame):
```json
{"stamp": 12.35,
 "tracks": [{"id": 7, "cls": 0, "name": "car", "conf": 0.91, "box": [601.0, 380.0, 690.0, 440.0],
             "distance_m": 18.4, "distance_parts": {"size": 19.1, "ground": 17.9, "midas": null, "geo": 18.5, "fused": 18.5},
             "ttc_s": 1.7, "in_ego_path": true}],
 "lanes": {"left": [210, 720, 560, 432], "right": [1070, 720, 730, 432], "center_offset_px": 0.0},
 "brake": 0.45, "reason": "car#7 TTC 1.7 s",
 "timings_ms": {"detect_track": 41.0, "lanes": 6.0, "depth": 0.0, "distance_control": 0.2, "total": 47.2}, "fps": 21.2}
```
(Field layout from `perception_node.py`; the values above are an illustrative frame, not a measurement.)

## 2. Python API
```python
from avp.pipeline import Pipeline, load_config, draw
pipe = Pipeline(load_config("configs/pipeline_udacity.yaml"))
result = pipe.process(frame_bgr, t=timestamp_s)   # -> FrameResult
result.tracks        # list[Track]: id, name, conf, box, distance_m, distance_parts, ttc_s, in_ego_path
result.lanes         # LaneResult: left, right (x1,y1,x2,y2), mask, center_offset_px
result.brake, result.reason, result.timings_ms
annotated = draw(frame_bgr, result, fps)
```
| Class / function | Module | Purpose |
|---|---|---|
| `Detector(weights, imgsz, conf, iou, tracker, device)` `.track(bgr)` | `avp.perception.detector` | YOLO + ByteTrack; accepts .pt / .onnx / .engine |
| `ClassicalLaneDetector(roi_top, ...)` `.detect(bgr)` | `avp.perception.lanes_classical` | Canny + Hough ego-lane lines with temporal smoothing |
| `SegLaneDetector(weights)` `.detect(bgr)` | `avp.perception.lanes_seg` | U-Net lane mask (torch or ONNX Runtime) |
| `Camera.from_fov(w, h, fov, height_m)` | `avp.perception.distance` | pinhole intrinsics |
| `DistanceEstimator(cam).estimate(boxes, names, depth=None)` | `avp.perception.distance` | size / ground-plane / MiDaS cues, median fusion |
| `in_ego_path`, `TTCTracker`, `BrakePolicy` | `avp.control` | hazard selection and brake decision |

## 3. Command-line tools
| Command | Purpose |
|---|---|
| `make explore` | class balance report (`reports/kitti_explore/`) |
| `make processed` | `data/processed/` |
| `make train` | fine-tune YOLOv8n on KITTI, per-epoch log → `trained_models/` |
| `make use-pretrained` | re-validate the saved model without training (prints MATCH) |
| `make calibrate` | chessboard calibration → `configs/camera_udacity.json` |
| `make demo` | annotated demo video + per-frame stats (`reports/demo/`) |
| `make export` / `make benchmark` | ONNX (and TensorRT with `--trt`) export; latency benchmark |
