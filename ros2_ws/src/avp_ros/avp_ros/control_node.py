"""Turns perception hazards into a brake command with hysteresis, and logs every AEB event.

Subscribes /avp/detections (JSON)   Publishes /avp/brake (std_msgs/Float32)
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String


class ControlNode(Node):
    def __init__(self):
        super().__init__("avp_control")
        self.trigger_frames = self.declare_parameter("trigger_frames", 2).value   # debounce false positives
        self.log_path = Path(self.declare_parameter("event_log", "reports/aeb_events.csv").value)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        self._f = open(self.log_path, "a", newline="")
        self._w = csv.writer(self._f)
        if new:
            self._w.writerow(["wall_time", "stamp", "brake", "reason", "fps"])
        self._hits = 0
        self.pub = self.create_publisher(Float32, "/avp/brake", 10)
        self.create_subscription(String, "/avp/detections", self.on_det, 10)

    def on_det(self, msg: String):
        d = json.loads(msg.data)
        b = float(d.get("brake", 0.0))
        self._hits = self._hits + 1 if b > 0 else 0
        cmd = b if self._hits >= self.trigger_frames else 0.0
        self.pub.publish(Float32(data=cmd))
        if cmd > 0:
            self._w.writerow([time.time(), d["stamp"], round(cmd, 2), d.get("reason", ""), d.get("fps")])
            self._f.flush()
            self.get_logger().warn(f"BRAKE {cmd:.0%} — {d.get('reason')}")

    def destroy_node(self):
        self._f.close()
        super().destroy_node()


def main():
    rclpy.init()
    node = ControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
