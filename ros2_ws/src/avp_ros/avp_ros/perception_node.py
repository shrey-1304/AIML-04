"""Runs the avp Pipeline on every camera frame.

Subscribes /carla/ego/camera/image_raw, /carla/ego/camera/camera_info
Publishes  /avp/detections (std_msgs/String, JSON), /avp/annotated (sensor_msgs/Image)
"""
from __future__ import annotations

import json
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from avp.perception.distance import Camera
from avp.pipeline import Pipeline, draw, load_config
from avp_ros.image_utils import bgr_to_msg, msg_to_bgr


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("avp_perception")
        cfg_path = self.declare_parameter("config", "configs/pipeline.yaml").value
        self.cam_height = self.declare_parameter("camera_height_m", 1.6).value
        self.publish_annotated = self.declare_parameter("publish_annotated", True).value
        self.pipeline = Pipeline(load_config(cfg_path))
        self.have_info = False
        # sensor-data QoS keeps only the newest frame -> we never fall behind the simulator
        self.create_subscription(Image, "/carla/ego/camera/image_raw", self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/carla/ego/camera/camera_info", self.on_info, 2)
        self.pub_det = self.create_publisher(String, "/avp/detections", 10)
        self.pub_vis = self.create_publisher(Image, "/avp/annotated", 2)
        self._last = time.perf_counter()
        self.get_logger().info(f"pipeline ready ({cfg_path})")

    def on_info(self, msg: CameraInfo):
        if not self.have_info:
            k = msg.k
            self.pipeline.set_camera(Camera(k[0], k[4], k[2], k[5], self.cam_height))
            self.have_info = True

    def on_image(self, msg: Image):
        frame = msg_to_bgr(msg)
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        r = self.pipeline.process(frame, t=stamp_s)
        now = time.perf_counter()
        fps = 1.0 / max(1e-6, now - self._last)
        self._last = now
        out = {"stamp": stamp_s, "tracks": [t.to_dict() for t in r.tracks],
               "lanes": {"left": r.lanes.left, "right": r.lanes.right, "center_offset_px": r.lanes.center_offset_px},
               "brake": r.brake, "reason": r.reason, "timings_ms": {k: round(v, 2) for k, v in r.timings_ms.items()},
               "fps": round(fps, 1)}
        self.pub_det.publish(String(data=json.dumps(out)))
        if self.publish_annotated:
            self.pub_vis.publish(bgr_to_msg(draw(frame, r, fps), msg.header.stamp))


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
