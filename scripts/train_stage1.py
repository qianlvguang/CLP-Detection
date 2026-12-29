#!/usr/bin/env python3
"""Train/fine-tune single-stage YOLO11s-P2 detector for CLP (GHS01-09) red diamonds on Apple MPS / CUDA."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_CFG = PROJECT_ROOT / "configs" / "yolo11s-p2.yaml"
DATA_CFG = PROJECT_ROOT / "configs" / "clp_data.yaml"
PRETRAINED = PROJECT_ROOT / "runs" / "pretrained" / "yolo11s.pt"
OUT_PROJECT = PROJECT_ROOT / "runs" / "stage1"
RUN_NAME = "yolo11s_p2_v1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(PRETRAINED), help="yolo11s.pt (pretrained backbone) or existing P2 .pt checkpoint")
    ap.add_argument("--data", default=str(DATA_CFG))
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=0.35)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--cache", default="ram", choices=["ram", "disk", "false"])
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=None, help="Explicit lr0 (uses AdamW instead of optimizer=auto)")
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--degrees", type=float, default=18.0)
    ap.add_argument("--scale", type=float, default=0.55)
    ap.add_argument("--mosaic", type=float, default=0.75)
    ap.add_argument("--close-mosaic", type=int, default=4)
    ap.add_argument("--erasing", type=float, default=0.18)
    ap.add_argument("--cls", type=float, default=0.5)
    ap.add_argument("--warmup-epochs", type=float, default=1.5)
    ap.add_argument("--warmup-bias-lr", type=float, default=None)
    ap.add_argument("--hsv-h", type=float, default=0.01)
    ap.add_argument("--hsv-s", type=float, default=0.40)
    ap.add_argument("--hsv-v", type=float, default=0.45)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--name", default=RUN_NAME)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    cache_val: bool | str = False if args.cache == "false" else args.cache
    data_cfg = Path(args.data)
    weights_path = Path(args.weights)
    print(
        f"Training YOLO11s-P2 on device={device} imgsz={args.imgsz} batch={args.batch} "
        f"epochs={args.epochs} fraction={args.fraction} cache={cache_val} "
        f"weights={weights_path.name} data={data_cfg.name} lr0={args.lr0} (torch={torch.__version__})"
    )
    assert data_cfg.exists(), f"Missing dataset config: {data_cfg}"
    assert weights_path.exists(), f"Missing weights: {weights_path}"

    # Direct load for existing YOLO11s-P2 checkpoints; YAML+load for stock yolo11s.pt
    is_stock_backbone = weights_path.name == "yolo11s.pt"

    for bs in (args.batch, max(4, args.batch // 2)):
        try:
            model = YOLO(str(MODEL_CFG)).load(str(weights_path)) if is_stock_backbone else YOLO(str(weights_path))
            train_kwargs = dict(
                data=str(data_cfg),
                imgsz=args.imgsz,
                epochs=args.epochs,
                batch=bs,
                fraction=args.fraction,
                cache=cache_val,
                device=device,
                workers=args.workers,
                deterministic=False,
                cos_lr=True,
                project=str(OUT_PROJECT),
                name=args.name,
                exist_ok=True,
                patience=args.patience,
                warmup_epochs=args.warmup_epochs,
                # CLP-specific augmentations: NO flip, tight Hue, moderate occlusion erasing
                fliplr=0.0,
                flipud=0.0,
                hsv_h=args.hsv_h,
                hsv_s=args.hsv_s,
                hsv_v=args.hsv_v,
                degrees=args.degrees,
                scale=args.scale,
                mosaic=args.mosaic,
                close_mosaic=args.close_mosaic,
                erasing=args.erasing,
                cls=args.cls,
                plots=True,
                verbose=True,
            )
            if args.warmup_bias_lr is not None:
                train_kwargs["warmup_bias_lr"] = args.warmup_bias_lr
            elif args.lr0 is not None:
                train_kwargs["warmup_bias_lr"] = args.lr0
            if args.lr0 is not None:
                train_kwargs["optimizer"] = "AdamW"
                train_kwargs["lr0"] = args.lr0
                train_kwargs["lrf"] = args.lrf
            results = model.train(**train_kwargs)
            best_pt = OUT_PROJECT / args.name / "weights" / "best.pt"
            print(f"TRAINING_DONE best_pt={best_pt} exists={best_pt.exists()}")
            if results is not None and hasattr(results, "results_dict"):
                print("Final metrics:", results.results_dict)
            return
        except RuntimeError as exc:
            if bs == args.batch and bs > 4 and ("out of memory" in str(exc).lower() or "mps" in str(exc).lower()):
                print(f"Batch {bs} failed ({exc}); retrying with batch={max(4, bs // 2)}...")
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                continue
            raise


if __name__ == "__main__":
    main()
