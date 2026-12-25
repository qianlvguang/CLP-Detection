#!/usr/bin/env python3
"""Create a 3x4 zoomed-in crop showcase of curved_edge, incomplete, and hard_negative samples."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
META_PATH = PROJECT_ROOT / "data" / "det" / "test_hard_meta.json"
IMG_DIR = PROJECT_ROOT / "data" / "det" / "images" / "test_hard"
OUT_PATH = PROJECT_ROOT / "outputs" / "sample_zoom_showcase.jpg"


def crop_with_context(im: np.ndarray, bbox: list[int], pad_ratio: float = 0.28, cell: int = 220) -> np.ndarray:
    h, w = im.shape[:2]
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    side = int(max(bw, bh) * (1.0 + 2 * pad_ratio))
    side = max(side, 32)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    cx0, cy0 = cx - side // 2, cy - side // 2
    cx1, cy1 = cx0 + side, cy0 + side

    patch = np.full((side, side, 3), 240, dtype=np.uint8)
    sx0, sy0 = max(0, cx0), max(0, cy0)
    sx1, sy1 = min(w, cx1), min(h, cy1)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - cy0 : sy1 - cy0, sx0 - cx0 : sx1 - cx0] = im[sy0:sy1, sx0:sx1]
    return cv2.resize(patch, (cell, cell), interpolation=cv2.INTER_CUBIC)


def main() -> None:
    records = json.loads(META_PATH.read_text())
    curved: list[tuple[np.ndarray, str]] = []
    incomplete: list[tuple[np.ndarray, str]] = []
    negs: dict[str, tuple[np.ndarray, str]] = {}

    for rec in records:
        im = None
        for g in rec["gt"]:
            if g["mode"] == "curved_edge" and len(curved) < 4 and g["size_px"] >= 36:
                if im is None:
                    im = cv2.imread(str(IMG_DIR / rec["image"]))
                curved.append((crop_with_context(im, g["bbox_xyxy"]), f"{g['label']} curved {g['size_px']}px"))
            elif g["mode"] == "incomplete" and len(incomplete) < 4 and g["size_px"] >= 36:
                if im is None:
                    im = cv2.imread(str(IMG_DIR / rec["image"]))
                incomplete.append((crop_with_context(im, g["bbox_xyxy"]), f"{g['label']} vis={g['vis_ratio']} {g['size_px']}px"))
        for d in rec["distractors"]:
            dt = d["type"]
            if dt not in negs:
                x0, y0, x1, y1 = d["bbox_xyxy"]
                if max(x1 - x0, y1 - y0) >= 36:
                    if im is None:
                        im = cv2.imread(str(IMG_DIR / rec["image"]))
                    negs[dt] = (crop_with_context(im, d["bbox_xyxy"]), f"NEG: {dt}")
        if len(curved) >= 4 and len(incomplete) >= 4 and len(negs) >= 4:
            break

    neg_order = ["mono_ghs", "nonred_diamond", "empty_red_diamond", "red_triangle_or_badge"]
    rows = [
        ("Curved bottle-edge (positive)", curved, (0, 140, 255)),
        ("Incomplete / occluded (positive)", incomplete, (190, 0, 190)),
        ("Hard negatives (must reject)", [negs[k] for k in neg_order if k in negs], (200, 70, 0)),
    ]

    cell = 220
    pad = 14
    lbl_h = 26
    hdr_h = 30
    cols = 4
    total_w = cols * cell + (cols + 1) * pad
    total_h = len(rows) * (hdr_h + cell + lbl_h + pad) + pad
    canvas = np.full((total_h, total_w, 3), 248, dtype=np.uint8)

    y = pad
    for title, items, col in rows:
        cv2.putText(canvas, title, (pad, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.68, col, 2, cv2.LINE_AA)
        y += hdr_h
        for ci, (patch, cap) in enumerate(items[:cols]):
            x = pad + ci * (cell + pad)
            canvas[y : y + cell, x : x + cell] = patch
            cv2.rectangle(canvas, (x, y), (x + cell, y + cell), col, 2)
            cv2.putText(canvas, cap, (x + 2, y + cell + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 34, 40), 1, cv2.LINE_AA)
        y += cell + lbl_h + pad

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_PATH), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved {OUT_PATH} ({canvas.shape[1]}x{canvas.shape[0]})")


if __name__ == "__main__":
    main()
