"""sensor_msgs/Image <-> numpy without cv_bridge (avoids numpy/OpenCV ABI clashes with ROS packages)."""
import array

import numpy as np
from sensor_msgs.msg import Image


def bgr_to_msg(bgr: np.ndarray, stamp, frame_id: str = "ego_camera") -> Image:
    bgr = np.ascontiguousarray(bgr, dtype=np.uint8)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = int(bgr.shape[0]), int(bgr.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = array.array("B", bgr.tobytes())
    return msg


def msg_to_bgr(msg: Image) -> np.ndarray:
    if msg.encoding not in ("bgr8", "rgb8"):
        raise ValueError(f"unsupported encoding {msg.encoding}")
    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step // 3, 3)[:, : msg.width]
    return img[:, :, ::-1].copy() if msg.encoding == "rgb8" else img.copy()
