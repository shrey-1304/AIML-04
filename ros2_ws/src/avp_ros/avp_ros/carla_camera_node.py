"""Milestone 5: spawn an ego vehicle in CARLA, attach an RGB camera, stream frames over ROS2,
and apply brake commands coming back from the control node.

Publishes  /carla/ego/camera/image_raw  (sensor_msgs/Image, bgr8)
           /carla/ego/camera/camera_info (sensor_msgs/CameraInfo, K from FOV)
Subscribes /avp/brake (std_msgs/Float32, 0..1)
"""
from __future__ import annotations

import math
import random
import time

import carla
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32

from avp_ros.image_utils import bgr_to_msg


class CarlaCameraNode(Node):
    def __init__(self):
        super().__init__("carla_camera")
        p = {k: self.declare_parameter(k, v).value for k, v in {
            "host": "localhost", "port": 2000, "tm_port": 8000, "town": "", "width": 1280, "height": 720,
            "fov": 90.0, "fps": 20.0, "vehicle_filter": "vehicle.tesla.model3", "sync": True,
            "brake_hold_s": 1.5, "seed": 0}.items()}
        self.p = p
        random.seed(p["seed"])

        self.client = carla.Client(p["host"], p["port"])
        self.client.set_timeout(20.0)
        self.world = self.client.load_world(p["town"]) if p["town"] else self.client.get_world()
        self.tm = self.client.get_trafficmanager(p["tm_port"])
        self._orig_settings = self.world.get_settings()
        if p["sync"]:
            s = self.world.get_settings()
            s.synchronous_mode, s.fixed_delta_seconds = True, 1.0 / p["fps"]
            self.world.apply_settings(s)
            self.tm.set_synchronous_mode(True)

        bp_lib = self.world.get_blueprint_library()
        vbp = random.choice(bp_lib.filter(p["vehicle_filter"]))
        vbp.set_attribute("role_name", "hero")
        spawns = self.world.get_map().get_spawn_points()
        random.shuffle(spawns)
        self.vehicle = next(v for v in (self.world.try_spawn_actor(vbp, sp) for sp in spawns) if v is not None)
        self.vehicle.set_autopilot(True, self.tm.get_port())

        cbp = bp_lib.find("sensor.camera.rgb")
        cbp.set_attribute("image_size_x", str(p["width"]))
        cbp.set_attribute("image_size_y", str(p["height"]))
        cbp.set_attribute("fov", str(p["fov"]))
        if not p["sync"]:
            cbp.set_attribute("sensor_tick", str(1.0 / p["fps"]))
        self.camera = self.world.spawn_actor(cbp, carla.Transform(carla.Location(x=1.5, z=1.6)), attach_to=self.vehicle)

        self.pub_img = self.create_publisher(Image, "/carla/ego/camera/image_raw", 2)
        self.pub_info = self.create_publisher(CameraInfo, "/carla/ego/camera/camera_info", 2)
        self.create_subscription(Float32, "/avp/brake", self._on_brake, 10)
        self.camera.listen(self._on_image)
        self._braking_until = 0.0
        self._autopilot = True
        if p["sync"]:
            self.create_timer(1.0 / p["fps"], self.world.tick)
        self.create_timer(0.1, self._release_brake)
        self.get_logger().info(f"ego {self.vehicle.type_id} id={self.vehicle.id}; camera {p['width']}x{p['height']} fov={p['fov']}")

    def _camera_info(self, stamp) -> CameraInfo:
        w, h = self.p["width"], self.p["height"]
        f = w / (2.0 * math.tan(math.radians(self.p["fov"]) / 2.0))
        info = CameraInfo()
        info.header.stamp, info.header.frame_id = stamp, "ego_camera"
        info.width, info.height = w, h
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [f, 0.0, w / 2.0, 0.0, f, h / 2.0, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [f, 0.0, w / 2.0, 0.0, 0.0, f, h / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def _on_image(self, image: "carla.Image"):
        bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
        stamp = self.get_clock().now().to_msg()
        self.pub_img.publish(bgr_to_msg(bgra[:, :, :3], stamp))
        self.pub_info.publish(self._camera_info(stamp))

    def _on_brake(self, msg: Float32):
        b = float(np.clip(msg.data, 0.0, 1.0))
        if b <= 0.05:
            return
        if self._autopilot:
            self.vehicle.set_autopilot(False, self.tm.get_port())
            self._autopilot = False
            self.get_logger().warn(f"AEB: braking {b:.0%}")
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=b, steer=0.0))
        self._braking_until = time.monotonic() + self.p["brake_hold_s"]

    def _release_brake(self):
        if not self._autopilot and time.monotonic() > self._braking_until:
            self.vehicle.set_autopilot(True, self.tm.get_port())
            self._autopilot = True
            self.get_logger().info("AEB released, autopilot resumed")

    def shutdown(self):
        try:
            self.camera.stop()
            self.camera.destroy()
            self.vehicle.destroy()
            self.tm.set_synchronous_mode(False)
            self.world.apply_settings(self._orig_settings)
        except Exception as e:  # pragma: no cover
            self.get_logger().error(f"cleanup failed: {e}")


def main():
    rclpy.init()
    node = CarlaCameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
