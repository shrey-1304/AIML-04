# Architecture

![architecture](figures/architecture.png)  (source: `architecture.html`)

## Per-frame data flow (`avp/pipeline.py`)
1. **Detect + track** — Ultralytics YOLO with `persist=True` ByteTrack: boxes keep IDs across frames, which TTC needs.
2. **Lanes** — classical (HLS colour mask ∧ Canny → trapezoid ROI → HoughLinesP → split by slope sign → length-weighted
   fit → EMA over frames, held up to 8 missed frames) *or* U-Net (ResNet-18 encoder, 640×384, BCE+Dice).
3. **Depth** — optional MiDaS relative inverse depth (implemented; disabled in the shipped configs, see LIMITATIONS).
4. **Distance** — median of three cues: size prior `f·H/h`, ground plane `f·h_cam/(y_b − c_y)`, and MiDaS scaled by a
   per-frame scale fitted to the geometric cues (EMA-smoothed). Median fusion means one bad cue can't dominate.
5. **TTC** — per track ID, EMA-smoothed closing speed; `TTC = Z / v_closing`.
6. **Brake policy** — only obstacle classes whose bottom-centre lies between the ego lane lines (or a central
   corridor if lanes are lost): full brake if `Z < 8 m`, graded brake if `TTC < 2 s`. The control node adds a
   2-frame debounce; the CARLA node holds the brake 1.5 s then hands back to autopilot.

## ROS2 interfaces
| Topic | Type | Publisher → Subscriber |
|---|---|---|
| `/carla/ego/camera/image_raw` | sensor_msgs/Image (bgr8) | carla_camera → perception |
| `/carla/ego/camera/camera_info` | sensor_msgs/CameraInfo (K from FOV) | carla_camera → perception |
| `/avp/detections` | std_msgs/String (JSON) | perception → control |
| `/avp/annotated` | sensor_msgs/Image | perception → rqt/rviz |
| `/avp/brake` | std_msgs/Float32 (0-1) | control → carla_camera |

`/avp/detections` JSON:
```json
{"stamp": 12.35, "tracks": [{"id": 7, "cls": 2, "name": "car", "conf": 0.91, "box": [601, 380, 690, 440],
  "distance_m": 18.4, "distance_parts": {"size": 19.1, "ground": 17.9, "midas": 18.4, "geo": 18.5, "fused": 18.4},
  "ttc_s": 1.7, "in_ego_path": true}],
 "lanes": {"left": [210, 720, 560, 432], "right": [1070, 720, 730, 432], "center_offset_px": 0.0},
 "brake": 0.45, "reason": "car#7 TTC 1.7 s", "timings_ms": {"detect_track": 9.1, "lanes": 3.2, "depth": 11.0,
 "distance_control": 0.2, "total": 23.5}, "fps": 38.2}
```

## Design decisions
* Sensor-data QoS (depth 1) on the image topic → perception always works on the newest frame instead of queueing.
* No `cv_bridge`: images are converted with numpy (`image_utils.py`) to avoid NumPy/OpenCV ABI conflicts between pip and apt.
* Same `Pipeline` class for videos, tests (with a fake detector) and ROS2 → logic is unit-tested without CARLA.
* CARLA camera intrinsics are derived from FOV and published as CameraInfo, so distance maths uses the true focal length.
* Weights format is just a path: `.pt`, `.onnx` or `.engine` load through Ultralytics' AutoBackend — benchmarking
  and deployment use identical code.
