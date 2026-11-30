"""Milestone 3b: learned lane segmentation (U-Net, ResNet-18 encoder) — torch or ONNX Runtime backend."""
from __future__ import annotations

import cv2
import numpy as np

from avp.perception.types import LaneResult

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
INPUT_WH = (640, 384)  # divisible by 32 for the U-Net


def build_lane_model(encoder: str = "resnet18", pretrained: bool = True):
    import segmentation_models_pytorch as smp

    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=1)


def preprocess(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(bgr, INPUT_WH, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])  # 1x3xHxW


class SegLaneDetector:
    def __init__(self, weights: str, device: str = "cuda", threshold: float = 0.5, **_):
        self.threshold = threshold
        if weights.endswith(".onnx"):
            import onnxruntime as ort

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device != "cpu" else ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(weights, providers=providers)
            self.input_name = self.sess.get_inputs()[0].name
            self.backend = "onnx"
        else:
            import torch

            ck = torch.load(weights, map_location="cpu", weights_only=False)
            self.model = build_lane_model(ck.get("encoder", "resnet18"), pretrained=False)
            self.model.load_state_dict(ck["state_dict"])
            self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
            self.model.to(self.device).eval()
            self.backend = "torch"

    def logits(self, bgr: np.ndarray) -> np.ndarray:
        x = preprocess(bgr)
        if self.backend == "onnx":
            return self.sess.run(None, {self.input_name: x})[0][0, 0]
        import torch

        with torch.inference_mode():
            return self.model(torch.from_numpy(x).to(self.device))[0, 0].float().cpu().numpy()

    def detect(self, bgr: np.ndarray) -> LaneResult:
        h, w = bgr.shape[:2]
        prob = 1.0 / (1.0 + np.exp(-self.logits(bgr)))
        mask = (cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR) > self.threshold).astype(np.uint8) * 255
        res = LaneResult(mask=mask, method="seg")
        # ego-lane centre from the bottom rows: nearest marking pixels left/right of image centre
        row = mask[int(0.92 * h)]
        xs = np.flatnonzero(row)
        lx, rx = xs[xs < w / 2], xs[xs >= w / 2]
        if len(lx) and len(rx):
            res.center_offset_px = (lx.max() + rx.min()) / 2 - w / 2
        return res
