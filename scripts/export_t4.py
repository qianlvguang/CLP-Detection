#!/usr/bin/env python3
"""Export single-stage YOLO11s-P2 to ONNX (if onnx is installed) and print T4 TensorRT FP16 commands."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = PROJECT_ROOT / "runs" / "stage1" / "yolo11s_p2_v1" / "weights" / "best.pt"
EXPORT_DIR = PROJECT_ROOT / "runs" / "export"


def main() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    has_onnx = False
    try:
        import onnx  # noqa: F401
        has_onnx = True
    except ImportError:
        pass

    onnx_path = EXPORT_DIR / "yolo11s_p2_clp.onnx"
    if has_onnx and WEIGHTS.exists():
        from ultralytics import YOLO

        model = YOLO(str(WEIGHTS))
        out = model.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False)
        print(f"Exported ONNX: {out}")
    else:
        print(f"onnx package installed={has_onnx}, weights exists={WEIGHTS.exists()}")
        print("To export ONNX on a deployment machine with onnx installed:")
        print(f"  yolo export model={WEIGHTS} format=onnx imgsz=640 opset=17 simplify=True")

    print("\nNVIDIA T4 TensorRT FP16 build command:")
    print(
        f"  trtexec --onnx={onnx_path} "
        "--saveEngine=yolo11s_p2_clp_fp16.engine "
        "--fp16 --workspace=2048"
    )
    print("Tip: for T4 batch=1 FP16 at 640x640, expect ~2-3.5 ms/tile end-to-end.")


if __name__ == "__main__":
    main()
