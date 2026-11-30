KITTI_URL := https://github.com/ultralytics/assets/releases/download/v0.0.0/kitti.zip

.PHONY: install data processed explore calibrate train use-pretrained demo export benchmark test ros-build ros-launch

install:
	pip install -r requirements.txt && pip install -e .

# Raw data: KITTI 2D detection (YOLO format, 390 MB) + Udacity dashcam clip and chessboard images (MIT)
data:
	mkdir -p data && test -d data/kitti || (curl -L -o data/kitti.zip $(KITTI_URL) && unzip -q data/kitti.zip -d data/kitti && rm data/kitti.zip)
	test -d data/udacity || (git clone --filter=blob:none --no-checkout https://github.com/udacity/CarND-Advanced-Lane-Lines.git data/udacity \
		&& cd data/udacity && git checkout HEAD -- project_video.mp4 camera_cal LICENSE)

processed:
	python -m avp.data.process_kitti

explore:
	python -m avp.data.explore_yolo --data configs/kitti.yaml --out reports/kitti_explore

calibrate:
	python -m avp.calibrate_camera --images data/udacity/camera_cal --out configs/camera_udacity.json

train:
	python -m avp.train_yolo

# Load trained_models/yolo_kitti.pt (no training): re-validate on KITTI val and compare with the saved metrics
use-pretrained:
	python -m avp.evaluate

demo:
	python -m avp.run_video --source data/udacity/project_video.mp4 --config configs/pipeline_udacity.yaml --out reports/demo/demo.mp4

export:
	python -m avp.export.export_models --yolo trained_models/yolo_kitti.pt --imgsz 416

benchmark:
	python -m avp.export.benchmark --weights trained_models/yolo_kitti.pt trained_models/yolo_kitti.onnx \
		--source data/kitti/images/val --frames 200 --imgsz 416 --device cpu --out reports/benchmark

test:
	pytest -q

ros-build:
	cd ros2_ws && colcon build --symlink-install

ros-launch:
	ros2 launch avp_ros avp.launch.py
