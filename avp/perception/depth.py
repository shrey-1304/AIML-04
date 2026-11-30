"""Milestone 4: monocular depth with MiDaS (torch.hub: intel-isl/MiDaS).

MiDaS predicts RELATIVE inverse depth (affine-invariant: unknown scale and shift).
It is turned into metres in avp/perception/distance.py by fitting a scale to
geometric distance cues each frame.
"""
from __future__ import annotations

import cv2
import numpy as np


class MidasDepth:
    def __init__(self, model_type: str = "MiDaS_small", device: str = "cuda", **_):
        import torch

        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True).to(self.device).eval()
        tf = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        self.transform = tf.small_transform if model_type == "MiDaS_small" else tf.dpt_transform

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        """Return HxW float32 relative inverse depth (bigger = closer)."""
        torch = self.torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            pred = self.model(self.transform(rgb).to(self.device))
            pred = torch.nn.functional.interpolate(pred.unsqueeze(1), size=rgb.shape[:2], mode="bicubic",
                                                   align_corners=False).squeeze()
        return pred.float().cpu().numpy()
