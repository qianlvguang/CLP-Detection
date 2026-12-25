#!/usr/bin/env python3
"""Single-stage CLP (GHS01-09) inference engine with automatic SAHI tiling & cross-class NMS."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from ultralytics import YOLO

CLASS_NAMES = [f"GHS0{i}" for i in range(1, 10)]


def nms_boxes(dets: list[dict], iou_thr: float = 0.55, cross_class_iou: float = 0.65) -> list[dict]:
    """Class-aware NMS followed by high-IoU cross-class duplicate suppression."""
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d["conf"], reverse=True)
    kept: list[dict] = []
    for d in dets:
        ax0, ay0, ax1, ay1 = d["bbox_xyxy"]
        aa = max(1.0, (ax1 - ax0) * (ay1 - ay0))
        drop = False
        for k in kept:
            bx0, by0, bx1, by1 = k["bbox_xyxy"]
            ix0, iy0 = max(ax0, bx0), max(ay0, by0)
            ix1, iy1 = min(ax1, bx1), min(ay1, by1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = (ix1 - ix0) * (iy1 - iy0)
            ab = max(1.0, (bx1 - bx0) * (by1 - by0))
            iou = inter / (aa + ab - inter)
            thr = iou_thr if d["class_id"] == k["class_id"] else cross_class_iou
            if iou > thr:
                drop = True
                break
        if not drop:
            kept.append(d)
    return kept


class CLPSingleStageDetector:
    def __init__(
        self,
        weights: str | Path,
        device: str | None = None,
        conf: float = 0.30,
        iou: float = 0.45,
        imgsz: int = 640,
        tile_threshold: int = 1280,
        tile_size: int = 640,
        tile_overlap: float = 0.20,
    ) -> None:
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.tile_threshold = tile_threshold
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.model = YOLO(str(weights))

    def _run_raw(self, img: np.ndarray, offset_x: int = 0, offset_y: int = 0, conf_override: float | None = None) -> list[dict]:
        conf = self.conf if conf_override is None else conf_override
        res = self.model.predict(
            source=img,
            imgsz=self.imgsz,
            conf=conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )[0]
        out: list[dict] = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for box, sc, cid in zip(xyxy, confs, clss):
            x0, y0, x1, y1 = box
            out.append(
                {
                    "class_id": int(cid),
                    "label": CLASS_NAMES[int(cid)],
                    "conf": round(float(sc), 4),
                    "bbox_xyxy": [
                        round(float(x0 + offset_x), 1),
                        round(float(y0 + offset_y), 1),
                        round(float(x1 + offset_x), 1),
                        round(float(y1 + offset_y), 1),
                    ],
                }
            )
        return out

    def predict(self, img: np.ndarray, conf_override: float | None = None) -> tuple[list[dict], bool]:
        """Run detection; auto-enables SAHI tiling on large or tall merchant images."""
        h, w = img.shape[:2]
        use_tiles = max(h, w) > self.tile_threshold or (max(h, w) / max(1.0, float(min(h, w)))) > 1.8
        if not use_tiles:
            dets = self._run_raw(img, conf_override=conf_override)
            return nms_boxes(dets, iou_thr=0.50, cross_class_iou=0.65), False

        tw = min(w, self.tile_size)
        th = min(h, self.tile_size)
        step_x = max(1, int(tw * (1.0 - self.tile_overlap)))
        step_y = max(1, int(th * (1.0 - self.tile_overlap)))

        xs = list(range(0, max(1, w - tw + 1), step_x))
        if xs[-1] + tw < w:
            xs.append(max(0, w - tw))
        ys = list(range(0, max(1, h - th + 1), step_y))
        if ys[-1] + th < h:
            ys.append(max(0, h - th))

        raw: list[dict] = []
        for y0 in ys:
            for x0 in xs:
                tile = img[y0 : y0 + th, x0 : x0 + tw]
                raw.extend(self._run_raw(tile, offset_x=x0, offset_y=y0, conf_override=conf_override))
        return nms_boxes(raw, iou_thr=0.45, cross_class_iou=0.65), True


def draw_detections(img: np.ndarray, dets: list[dict]) -> np.ndarray:
    vis = img.copy()
    for d in dets:
        x0, y0, x1, y1 = [int(round(v)) for v in d["bbox_xyxy"]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 210, 0), 2)
        txt = f"{d['label']} {d['conf']:.2f}"
        cv2.putText(vis, txt, (x0, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 210, 0), 2, cv2.LINE_AA)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="Image path or directory")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--save-vis", default="", help="Optional output directory for visualized images")
    ap.add_argument("--json-out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    det = CLPSingleStageDetector(args.weights, conf=args.conf)
    src = Path(args.source)
    paths = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))

    if args.save_vis:
        Path(args.save_vis).mkdir(parents=True, exist_ok=True)

    results = []
    t0 = time.time()
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        preds, tiled = det.predict(im)
        results.append({"image": str(p), "tiled": tiled, "detections": preds})
        if args.save_vis:
            cv2.imwrite(str(Path(args.save_vis) / p.name), draw_detections(im, preds))
    elapsed = time.time() - t0
    print(f"Processed {len(results)} images in {elapsed:.2f}s ({elapsed / max(1, len(results)) * 1000:.1f} ms/img)")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))
    else:
        print(json.dumps(results[:3], indent=2))


if __name__ == "__main__":
    main()
