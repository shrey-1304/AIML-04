
# avp — Autonomous Driving Perception Stack

**Nexvia AI/ML track**

> **Research and educational project for simulation use only.** This is not a safety-rated system. Never use it on a real vehicle.

## Overview

A camera-only autonomous driving perception pipeline:

**YOLO** detects vehicles and pedestrians → **ByteTrack** maintains stable object IDs → **Lane detection** identifies the ego lane → **Monocular geometry** estimates object distances → **Time-to-collision (TTC)** estimates collision risk → **Brake decision** determines whether braking is required.

The same `avp.Pipeline` runs on video files, in unit tests and inside ROS2 nodes connected to CARLA.

The detector is exported to ONNX, with a TensorRT export path included. Model training is logged using Weights & Biases.

![System architecture](docs/figures/architecture.png)

## Results

Results from actual training and evaluation runs, saved in `trained_models/` and `reports/`.

| Component | Evaluation data | Result |
|---|---|---|
| YOLOv8n fine-tuned (6 CPU epochs, 416 px) | KITTI 2D, 1,496 validation images | **mAP50: 0.405 · mAP50-95: 0.217** (car mAP50: 0.792) |
| CPU inference latency, batch size 1 | 200 KITTI validation frames | PyTorch: **15.1 ms (66 FPS)** · ONNX Runtime: 31.5 ms (32 FPS) |
| Full perception pipeline on dashcam video | 1,260 real frames | **24.8 FPS**, 32.2 ms mean latency; 20 track IDs; lanes detected in every frame |
| Automated tests | `pytest -v` | **9 passed** |

See [docs/RESULTS.md](docs/RESULTS.md) for detailed evaluation results.

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for components that were not tested end-to-end, including the CARLA/ROS2 loop, TensorRT, MiDaS and learned lane segmentation.

## Dataset

- **KITTI 2D Object Detection** (CVPR 2012, CC BY-NC-SA 3.0), using the Ultralytics YOLO conversion. Contains 5,985 training and 1,496 validation images across 8 classes.
- **Udacity dashcam clip and chessboard images** (MIT): real highway footage for the demonstration and images used for camera calibration.

See [data/README.md](data/README.md) for dataset attribution and details.

BDD100K converters are also included in `avp/data/`.

## Project milestones and implementation

| Milestone | Implementation |
|---|---|
| 1. Dataset, labels and class balance | `avp/data/explore_yolo.py`, `avp/data/process_kitti.py`; BDD100K utilities: `explore_bdd.py`, `bdd_to_yolo.py` |
| 2. YOLO fine-tuning and tracking | `avp/train_yolo.py`, `avp/perception/detector.py` (ByteTrack) |
| 3. Lane detection: classical vs segmentation | `avp/perception/lanes_classical.py` (run); `lanes_seg.py`, `train_lane_seg.py`, `compare_lanes.py` (implementation) |
| 4. Monocular distance estimation | `avp/perception/distance.py`, `avp/calibrate_camera.py`; MiDaS implementation in `depth.py` |
| 5. CARLA and ROS2 integration | `ros2_ws/src/avp_ros/` (three nodes and launch file), `scripts/spawn_obstacle.py` |
| 6. ONNX/TensorRT export and benchmarking | `avp/export/export_models.py`, `avp/export/benchmark.py` |
| 7. Weights & Biases and demonstration video | `wandb/offline-run-*`, `avp/run_video.py`, `reports/demo/demo.mp4` |

## Installation

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows (CMD):**

```cmd
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 2. Install PyTorch

Choose the installation that matches your hardware.

**NVIDIA GPU (CUDA 12.1):**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**CPU-only:**

```bash
pip install torch torchvision
```

### 3. Install project dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

The default requirements install CPU-based ONNX Runtime.

**Optional: NVIDIA GPU ONNX Runtime**

For GPU-accelerated ONNX inference, replace the CPU package:

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu>=1.17
```

GPU execution requires compatible NVIDIA drivers, CUDA and cuDNN libraries.

## Quick start

Run the following commands from the project root:

```bash
make test
make data
make use-pretrained
make demo
```

| Command | Description |
|---|---|
| `make test` | Runs the automated test suite |
| `make data` | Downloads KITTI and the Udacity dashcam clip |
| `make use-pretrained` | Revalidates the pretrained YOLO model |
| `make demo` | Generates an annotated dashcam video in `reports/demo/` |

## Retraining and model export

To regenerate the processed data, train the model and benchmark the exported model:

```bash
make processed
make explore
make calibrate
make train
make export
make benchmark
python -m avp.report_figures
```

Training takes approximately 25 minutes on the documented 2-core CPU setup. Actual time depends on hardware.

### Weights & Biases

The training run is saved locally in offline mode.

To upload it:

```bash
wandb sync wandb/offline-run-*
```

## CARLA and ROS2 integration

The CARLA integration targets:

- Ubuntu 22.04
- ROS2 Humble
- CARLA 0.9.15
- Compatible NVIDIA GPU environment

Start the CARLA server:

```bash
./CarlaUE4.sh -RenderOffScreen -quality-level=Low
```

Build the ROS2 workspace and launch the nodes:

```bash
make ros-build
source ros2_ws/install/setup.bash
make ros-launch
```

Spawn an obstacle:

```bash
python scripts/spawn_obstacle.py --distance 35 --kind car
```

View the annotated camera feed:

```bash
ros2 run rqt_image_view rqt_image_view /avp/annotated
```

**Note:** The CARLA/ROS2 closed-loop integration has not been verified end-to-end in the documented project results. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) before attempting the simulation workflow.

## Repository structure

```text
avp/
    Data tools, perception, control, pipeline, training and export

ros2_ws/
    ROS2 package avp_ros
    CARLA camera, perception and control nodes
    Launch files

configs/
    kitti.yaml
    pipeline.yaml
    pipeline_udacity.yaml
    camera_udacity.json

trained_models/
    YOLO weights, ONNX model, training log and validation metrics
    README inside

data/processed/
    KITTI label table, class balance, summary and validation sample
    README inside

reports/
    kitti_explore/
    yolo_run/
    benchmark/
    demo/

wandb/
    Offline Weights & Biases training run

docs/
    Results, limitations, architecture, API documentation,
    figures, screenshots, presentation and project report

tests/
    Automated test suite
```

## Documentation

- `docs/avp_presentation.pptx` — 10-minute project presentation
- `docs/avp_project_report.docx` — Full project report
- `docs/avp_individual_reflection.docx` — Individual reflection
- [docs/RESULTS.md](docs/RESULTS.md) — Training and evaluation results
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md) — Known limitations and untested components
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture
- [docs/api.md](docs/api.md) — API documentation
- `docs/screenshots/` — Test results, evaluation and benchmark commands, KITTI predictions and demonstration frames

---

**Disclaimer:** This project is intended exclusively for research, education and simulation. It is not safety-rated or validated for real-world autonomous driving.
