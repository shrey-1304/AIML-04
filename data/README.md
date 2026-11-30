# Data

## KITTI 2D object detection (training and evaluation)
Andreas Geiger, Philip Lenz, Raquel Urtasun. *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite.*
CVPR 2012. http://www.cvlibs.net/datasets/kitti — licence **CC BY-NC-SA 3.0** (non-commercial, attribution, share-alike).

Used here in the YOLO-format conversion published by Ultralytics
(`https://github.com/ultralytics/assets/releases/download/v0.0.0/kitti.zip`, 390 MB): 5,985 training and 1,496
validation images from the official KITTI training set, 8 classes (car, van, truck, pedestrian, person_sitting,
cyclist, tram, misc). `make data` downloads it to `data/kitti/`.

## Udacity dashcam clip + chessboard images (demo and camera calibration)
`project_video.mp4` (1280×720, 25 fps, 1,260 frames) and `camera_cal/*.jpg` from
https://github.com/udacity/CarND-Advanced-Lane-Lines — MIT licence, © Udacity. Real highway footage, used for the
tracking / lane / distance demo; the chessboard images are used to calibrate that camera.

## Why these datasets
The brief lists BDD100K, KITTI, Waymo, nuScenes, Cityscapes and CULane/TuSimple. Only GitHub-hosted sources were
reachable from the environment used to build this submission; KITTI (in the Ultralytics conversion) is one of the
brief's own options. The BDD100K converters remain in `avp/data/bdd_to_yolo.py` and `avp/data/bdd_lane_masks.py`.
This conversion contains 2D boxes only (no 3D locations), so distance accuracy against LiDAR ground truth could not
be measured — see `docs/LIMITATIONS.md`.

## Layout
| Path | In repo? | How to (re)create |
|---|---|---|
| `kitti/` | no (390 MB) | `make data` |
| `udacity/` | no (25 MB) | `make data` |
| `processed/` | **yes** (1.7 MB) | `make processed` — see `processed/README.md` |
