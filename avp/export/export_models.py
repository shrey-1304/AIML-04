"""Milestone 6a: export to ONNX and build TensorRT engines.

    python -m avp.export.export_models --yolo avp-perception/bdd_yolo/weights/best.pt --lane models/lane_unet.pt --trt

YOLO: Ultralytics handles ONNX (+onnxsim) and TensorRT (FP16) export.
Lane U-Net: torch.onnx.export, then `trtexec` builds an FP16 engine if TensorRT is installed.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def export_yolo(weights: str, imgsz: int, trt: bool, int8_data: str | None):
    from ultralytics import YOLO

    out = {"onnx": YOLO(weights).export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)}
    if trt:
        out["engine_fp16"] = YOLO(weights).export(format="engine", imgsz=imgsz, half=True, device=0)
        if int8_data:  # INT8 needs a calibration set
            out["engine_int8"] = YOLO(weights).export(format="engine", imgsz=imgsz, int8=True, data=int8_data, device=0)
    return out


def export_lane(weights: str, trt: bool):
    import torch

    from avp.perception.lanes_seg import INPUT_WH, build_lane_model

    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model = build_lane_model(ck.get("encoder", "resnet18"), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    onnx_path = str(Path(weights).with_suffix(".onnx"))
    dummy = torch.randn(1, 3, INPUT_WH[1], INPUT_WH[0])
    torch.onnx.export(model, dummy, onnx_path, input_names=["images"], output_names=["logits"], opset_version=17)
    out = {"onnx": onnx_path}
    if trt:
        trtexec = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
        engine = str(Path(weights).with_suffix(".engine"))
        if Path(trtexec).exists():
            subprocess.run([trtexec, f"--onnx={onnx_path}", f"--saveEngine={engine}", "--fp16"], check=True)
            out["engine_fp16"] = engine
        else:
            print(f"trtexec not found; build manually:\n  trtexec --onnx={onnx_path} --saveEngine={engine} --fp16")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default=None)
    ap.add_argument("--lane", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--trt", action="store_true", help="also build TensorRT engines (NVIDIA GPU + TensorRT)")
    ap.add_argument("--int8-data", default=None, help="data.yaml for INT8 calibration")
    a = ap.parse_args()
    if a.yolo:
        print("YOLO:", export_yolo(a.yolo, a.imgsz, a.trt, a.int8_data))
    if a.lane:
        print("Lane:", export_lane(a.lane, a.trt))


if __name__ == "__main__":
    main()
