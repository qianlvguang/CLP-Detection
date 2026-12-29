#!/usr/bin/env python3
"""Generate v3 unified dual-domain CLP (GHS01-09) detection dataset.

Mixes two core production domains:
1. ~60% Real-shot / cluttered packaging / merchant scenes (reuses generate_dataset_v2.py)
2. ~40% Synthetic SDS / MSDS / RoHS / REACH / UN38.3 inspection test-report pages:
   - Positive SDS pages (Section 2.2 tightly adjacent GHS01-09 under pink diagonal text
     watermarks, gray circular lab watermarks, and occasional stamp edge overlap)
   - Pure-negative SDS pages packed with 11 report-specific red hard negatives:
       table_red_x, edge_paging_stamp, red_official_stamp, pink_diag_watermark,
       gray_circle_watermark_on_redline, red_layout_accents, red_medical_cross,
       adr_red_transport, nfpa_diamond, red_chart_marker, empty_red_diamond, mono_ghs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import generate_dataset as gd
import generate_dataset_v2 as gd2

GHS_DIR = PROJECT_ROOT / "assets" / "ghs"
DET_V3_DIR = PROJECT_ROOT / "data" / "det_v3"
CONFIG_V3_YAML = PROJECT_ROOT / "configs" / "clp_data_v3.yaml"
PREVIEW_V3_PATH = PROJECT_ROOT / "outputs" / "v3_sds_preview.jpg"
ZOOM_V3_PATH = PROJECT_ROOT / "outputs" / "v3_sds_zoom_showcase.jpg"

CLASS_NAMES = [f"GHS0{i}" for i in range(1, 10)]
NUM_CLASSES = 9

_ICONS: list[np.ndarray] = []
_BG_POOL: list[str] = []


def _init_worker_v3(icon_paths: list[str], bg_pool: list[str]) -> None:
    global _ICONS, _BG_POOL
    _ICONS = [gd.load_canonical_icon(Path(p)) for p in icon_paths]
    _BG_POOL = bg_pool
    # Also initialize gd2 worker globals so we can reuse generate_one_v2 cleanly
    gd2._ICONS = _ICONS
    gd2._BG_POOL = _BG_POOL


def _draw_five_star(canvas: np.ndarray, cx: int, cy: int, r: int, color: tuple[int, int, int]) -> None:
    pts = []
    for k in range(10):
        ang = math.radians(-90 + k * 36)
        rr = r if k % 2 == 0 else r * 0.40
        pts.append([int(cx + rr * math.cos(ang)), int(cy + rr * math.sin(ang))])
    cv2.fillPoly(canvas, [np.array(pts, dtype=np.int32)], color, lineType=cv2.LINE_AA)


def _draw_qr_placeholder(canvas: np.ndarray, x0: int, y0: int, size: int, color: tuple[int, int, int], rng: random.Random) -> None:
    cells = 9
    cw = max(2, size // cells)
    for r in range(cells):
        for c in range(cells):
            is_finder = (r < 3 and c < 3) or (r < 3 and c >= cells - 3) or (r >= cells - 3 and c < 3)
            if is_finder or rng.random() < 0.48:
                cv2.rectangle(canvas, (x0 + c * cw, y0 + r * cw), (x0 + (c + 1) * cw - 1, y0 + (r + 1) * cw - 1), color, -1)


def _draw_pink_diag_watermark(canvas: np.ndarray, rng: random.Random, over_alpha: float | None = None) -> None:
    """Dense diagonal semi-transparent pink/light-red text watermark across entire page."""
    h, w = canvas.shape[:2]
    overlay = canvas.copy()
    txt = rng.choice([
        "CLEAN PRODUCTS CO., LTD  2025  SDS",
        "SAMPLE REPORT  DO NOT COPY",
        "TEST LAB  2026  CONFIDENTIAL",
        "CERTIFIED REPORT  ORIGINAL",
    ])
    red_bgr = (rng.randint(80, 140), rng.randint(80, 140), rng.randint(205, 245))
    fs = max(0.32, w / 1500.0 * rng.uniform(0.85, 1.25))
    thick = max(1, int(round(w / 720.0)))
    # Render rotated text patch and tile diagonally
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
    diag = int(math.hypot(tw, th)) + 16
    stamp = np.full((diag, diag, 3), 255, dtype=np.uint8)
    mask = np.zeros((diag, diag), dtype=np.uint8)
    ox = (diag - tw) // 2
    oy = (diag + th) // 2
    cv2.putText(stamp, txt, (ox, oy), cv2.FONT_HERSHEY_SIMPLEX, fs, red_bgr, thick, cv2.LINE_AA)
    cv2.putText(mask, txt, (ox, oy), cv2.FONT_HERSHEY_SIMPLEX, fs, 255, thick, cv2.LINE_AA)
    ang = rng.uniform(32.0, 48.0)
    M = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), ang, 1.0)
    stamp = cv2.warpAffine(stamp, M, (diag, diag), borderValue=(255, 255, 255))
    mask = cv2.warpAffine(mask, M, (diag, diag), borderValue=0)

    alpha = over_alpha if over_alpha is not None else rng.uniform(0.28, 0.55)
    step_y = max(int(h * 0.22), int(diag * 0.72))
    step_x = max(int(w * 0.34), int(diag * 0.85))
    for y in range(-diag // 4, h, step_y):
        for x in range(-diag // 4, w, step_x):
            y0, x0 = max(0, y), max(0, x)
            y1, x1 = min(h, y + diag), min(w, x + diag)
            if y1 <= y0 or x1 <= x0:
                continue
            m = (mask[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32) / 255.0) * alpha
            st = stamp[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32)
            roi = overlay[y0:y1, x0:x1].astype(np.float32)
            overlay[y0:y1, x0:x1] = np.clip(st * m[:, :, None] + roi * (1.0 - m[:, :, None]), 0, 255).astype(np.uint8)
    canvas[:] = overlay


def _draw_gray_circle_watermarks(canvas: np.ndarray, rng: random.Random) -> None:
    """Tiled light-gray circular lab watermarks (like CTI circles) across page & red divider lines."""
    h, w = canvas.shape[:2]
    overlay = canvas.copy()
    r = max(14, int(w * rng.uniform(0.042, 0.062)))
    gray = rng.randint(155, 200)
    col = (gray, gray, gray)
    txt = rng.choice(["CTI", "LAB", "SGS", "JCT", "OK"])
    step_x = int(r * rng.uniform(3.4, 4.8))
    step_y = int(r * rng.uniform(3.6, 5.2))
    row_idx = 0
    for y in range(int(r * 1.4), h - r // 2, step_y):
        x_off = (step_x // 2) if (row_idx % 2 == 1) else 0
        for x in range(int(r * 1.1) + x_off, w - r // 2, step_x):
            jy = y + rng.randint(-r // 3, r // 3)
            jx = x + rng.randint(-r // 3, r // 3)
            cv2.circle(overlay, (jx, jy), r, col, max(1, r // 11), cv2.LINE_AA)
            cv2.circle(overlay, (jx, jy), int(r * 0.78), col, 1, cv2.LINE_AA)
            fs = max(0.32, r / 42.0)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            cv2.putText(overlay, txt, (jx - tw // 2, jy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)
        row_idx += 1
    alpha = rng.uniform(0.35, 0.65)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)


def _draw_edge_paging_stamp(canvas: np.ndarray, distractors: list[dict], rng: random.Random) -> None:
    """Right-edge or left-edge sliced red circular cross-page seal (骑缝章)."""
    h, w = canvas.shape[:2]
    side = rng.choice(["right", "right", "right", "left"])
    r = max(24, int(w * rng.uniform(0.08, 0.13)))
    slice_w = max(4, int(w * rng.uniform(0.012, 0.045)))
    cy = rng.randint(int(h * 0.25), int(h * 0.78))
    red = (rng.randint(15, 55), rng.randint(15, 55), rng.randint(175, 235))
    thick = max(2, int(r * 0.08))
    cx = (w - slice_w + r) if side == "right" else (slice_w - r)
    overlay = canvas.copy()
    cv2.circle(overlay, (cx, cy), r, red, thick, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), int(r * 0.72), red, max(1, thick // 2), cv2.LINE_AA)
    # Curved tick marks simulating partial Chinese characters
    for k in range(14):
        ang = math.radians(k * 26 + rng.uniform(-6, 6))
        px = int(cx + r * 0.85 * math.cos(ang))
        py = int(cy + r * 0.85 * math.sin(ang))
        cv2.circle(overlay, (px, py), max(1, thick // 2 + 1), red, -1)
    _draw_five_star(overlay, cx, cy, int(r * 0.30), red)
    alpha = rng.uniform(0.60, 0.92)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
    x0 = (w - slice_w) if side == "right" else 0
    x1 = w if side == "right" else slice_w
    y0, y1 = max(0, cy - r), min(h, cy + r)
    distractors.append({"type": "edge_paging_stamp", "bbox_xyxy": [x0, y0, x1, y1]})


def _draw_red_official_stamp(canvas: np.ndarray, distractors: list[dict], rng: random.Random, cx: int | None = None, cy: int | None = None) -> None:
    """Full circular/rectangular red lab approval stamp."""
    h, w = canvas.shape[:2]
    red = (rng.randint(15, 55), rng.randint(15, 55), rng.randint(170, 230))
    overlay = canvas.copy()
    if rng.random() < 0.70:
        r = max(24, int(w * rng.uniform(0.065, 0.11)))
        cx = rng.randint(r + 12, max(r + 12, w - r - 12)) if cx is None else cx
        cy = rng.randint(int(h * 0.18), int(h * 0.86)) if cy is None else cy
        thick = max(2, r // 13)
        cv2.circle(overlay, (cx, cy), r, red, thick, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), int(r * 0.80), red, 1, cv2.LINE_AA)
        _draw_five_star(overlay, cx, cy, int(r * 0.32), red)
        txt = rng.choice(["TEST LAB", "APPROVED", "CERTIFIED", "CMA"])
        fs = max(0.30, r / 68.0)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.putText(overlay, txt, (cx - tw // 2, cy + int(r * 0.62)), cv2.FONT_HERSHEY_SIMPLEX, fs, red, 1, cv2.LINE_AA)
        bbox = [max(0, cx - r), max(0, cy - r), min(w, cx + r), min(h, cy + r)]
    else:
        rw = max(56, int(w * rng.uniform(0.14, 0.24)))
        rh = max(22, int(rw * 0.38))
        x0 = rng.randint(16, max(16, w - rw - 16))
        y0 = rng.randint(int(h * 0.16), int(h * 0.86))
        cv2.rectangle(overlay, (x0, y0), (x0 + rw, y0 + rh), red, max(2, rh // 12))
        txt = rng.choice(["APPROVED", "DRAFT", "PASS", "COPY", "FAIL"])
        fs = max(0.35, rh / 34.0)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.putText(overlay, txt, (x0 + (rw - tw) // 2, y0 + (rh + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, red, max(1, rh // 16), cv2.LINE_AA)
        bbox = [x0, y0, x0 + rw, y0 + rh]
    alpha = rng.uniform(0.42, 0.78)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
    distractors.append({"type": "red_official_stamp", "bbox_xyxy": bbox})


def _draw_table_with_red_x(canvas: np.ndarray, x0: int, y0: int, tw: int, th: int, distractors: list[dict], rng: random.Random) -> None:
    """Compliance inventory table filled with tiny red X / dots / green checkmarks."""
    rows = rng.randint(4, 7)
    cols = rng.randint(4, 8)
    rh = max(14, th // rows)
    cw_name = int(tw * 0.30)
    cw_cell = max(14, (tw - cw_name) // max(1, cols - 1))
    table_x1 = x0 + cw_name + cw_cell * (cols - 1)
    table_y1 = y0 + rh * rows

    cv2.rectangle(canvas, (x0, y0), (table_x1, table_y1), (244, 244, 244), -1)
    cv2.rectangle(canvas, (x0, y0), (table_x1, y0 + rh), (226, 228, 232), -1)
    border_col = (110, 112, 116)
    for r in range(rows + 1):
        yy = y0 + r * rh
        cv2.line(canvas, (x0, yy), (table_x1, yy), border_col, 1)
    cv2.line(canvas, (x0, y0), (x0, table_y1), border_col, 1)
    cv2.line(canvas, (x0 + cw_name, y0), (x0 + cw_name, table_y1), border_col, 1)
    for c in range(1, cols):
        xx = x0 + cw_name + c * cw_cell
        cv2.line(canvas, (xx, y0), (xx, table_y1), border_col, 1)

    red = (rng.randint(25, 65), rng.randint(25, 65), rng.randint(190, 240))
    green = (45, 145, 55)
    # Header labels
    hdr_fs = max(0.24, min(0.45, rh / 34.0))
    cv2.putText(canvas, "Component", (x0 + 4, y0 + int(rh * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, hdr_fs, (35, 35, 38), 1, cv2.LINE_AA)
    for c in range(1, cols):
        xx = x0 + cw_name + (c - 1) * cw_cell + cw_cell // 2 - 4
        cv2.putText(canvas, chr(64 + c), (xx, y0 + int(rh * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, hdr_fs, (35, 35, 38), 1, cv2.LINE_AA)

    for r in range(1, rows):
        yy = y0 + r * rh
        # Simulated component text line
        cv2.line(canvas, (x0 + 6, yy + rh // 2), (x0 + int(cw_name * rng.uniform(0.45, 0.85)), yy + rh // 2), (55, 55, 60), max(1, rh // 14))
        for c in range(1, cols):
            cx = x0 + cw_name + (c - 1) * cw_cell + cw_cell // 2
            cy = yy + rh // 2
            if rng.random() < 0.78:
                arm = max(2, min(cw_cell, rh) // 5)
                cv2.line(canvas, (cx - arm, cy - arm), (cx + arm, cy + arm), red, 1, cv2.LINE_AA)
                cv2.line(canvas, (cx - arm, cy + arm), (cx + arm, cy - arm), red, 1, cv2.LINE_AA)
                distractors.append({"type": "table_red_x", "bbox_xyxy": [cx - arm - 2, cy - arm - 2, cx + arm + 2, cy + arm + 2]})
            else:
                arm = max(2, min(cw_cell, rh) // 5)
                cv2.line(canvas, (cx - arm, cy), (cx - 1, cy + arm), green, 1, cv2.LINE_AA)
                cv2.line(canvas, (cx - 1, cy + arm), (cx + arm, cy - arm), green, 1, cv2.LINE_AA)


def _draw_red_medical_cross_thumb(canvas: np.ndarray, x0: int, y0: int, size: int, distractors: list[dict], rng: random.Random) -> None:
    """Small embedded product thumbnail with red cross +, heart, or 0-3 prohibition circle."""
    cv2.rectangle(canvas, (x0, y0), (x0 + size, y0 + size), (222, 224, 228), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + size, y0 + size), (165, 168, 175), 1)
    # Inner white pouch card
    pad = max(4, size // 8)
    cv2.rectangle(canvas, (x0 + pad, y0 + pad), (x0 + size - pad, y0 + size - pad), (242, 244, 246), -1)
    red = (rng.randint(15, 45), rng.randint(15, 45), rng.randint(185, 235))
    cx = x0 + int(size * 0.36)
    cy = y0 + int(size * 0.36)
    arm = max(4, size // 9)
    thick = max(2, arm // 2 + 1)
    cv2.line(canvas, (cx - arm, cy), (cx + arm, cy), red, thick)
    cv2.line(canvas, (cx, cy - arm), (cx, cy + arm), red, thick)
    cv2.putText(canvas, "Alcohol", (x0 + int(size * 0.50), y0 + int(size * 0.38)), cv2.FONT_HERSHEY_SIMPLEX, max(0.20, size / 240.0), (40, 50, 75), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (x0 + pad + 4, y0 + int(size * 0.62)), (x0 + size - pad - 4, y0 + int(size * 0.72)), (180, 95, 45), -1)
    distractors.append({"type": "red_medical_cross", "bbox_xyxy": [x0, y0, x0 + size, y0 + size]})


def _make_adr_transport_mark(size: int, rng: random.Random) -> np.ndarray:
    """UN/ADR/IATA Section 14 transport diamonds & UN3481 lithium battery mark."""
    mode = rng.choice(["class3_red", "class4_1_stripe", "class4_2_half", "un3481_battery"])
    red = (rng.randint(15, 40), rng.randint(15, 40), rng.randint(195, 245))
    if mode == "un3481_battery":
        w, h = size, int(size * 0.85)
        canvas = np.full((h, w, 4), 255, dtype=np.uint8)
        bw = max(4, size // 12)
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (*red, 255), bw)
        # Hatched diagonal red stripes on border
        for d in range(-h, w + h, max(8, bw * 2)):
            cv2.line(canvas, (d, 0), (d + bw, bw), (255, 255, 255, 255), max(2, bw // 3))
        cv2.putText(canvas, "UN 3481", (int(w * 0.16), int(h * 0.76)), cv2.FONT_HERSHEY_SIMPLEX, max(0.32, w / 210.0), (20, 20, 20, 255), max(1, w // 45), cv2.LINE_AA)
        cv2.rectangle(canvas, (int(w * 0.25), int(h * 0.22)), (int(w * 0.75), int(h * 0.52)), (25, 25, 25, 255), -1)
        return canvas

    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    pad = max(3, size // 20)
    pts = np.array([[cx, pad], [size - pad, cy], [cx, size - pad], [pad, cy]], dtype=np.int32)
    if mode == "class3_red":
        cv2.fillConvexPoly(canvas, pts, (*red, 255), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, (245, 245, 245, 255), max(2, size // 24), lineType=cv2.LINE_AA)
        digit, fg = "3", (245, 245, 245, 255)
    elif mode == "class4_1_stripe":
        cv2.fillConvexPoly(canvas, pts, (248, 248, 248, 255), lineType=cv2.LINE_AA)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillConvexPoly(mask, pts, 255)
        stripe_w = max(4, size // 11)
        for sx in range(0, size, stripe_w * 2):
            band = np.zeros_like(mask)
            band[:, sx : sx + stripe_w] = 255
            sel = (mask > 0) & (band > 0)
            canvas[sel] = (*red, 255)
        cv2.polylines(canvas, [pts], True, (25, 25, 25, 255), max(2, size // 28), lineType=cv2.LINE_AA)
        digit, fg = "4", (20, 20, 20, 255)
    else:
        cv2.fillConvexPoly(canvas, pts, (248, 248, 248, 255), lineType=cv2.LINE_AA)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillConvexPoly(mask, pts, 255)
        bot = np.zeros_like(mask)
        bot[cy:, :] = 255
        canvas[(mask > 0) & (bot > 0)] = (*red, 255)
        cv2.polylines(canvas, [pts], True, (25, 25, 25, 255), max(2, size // 28), lineType=cv2.LINE_AA)
        digit, fg = "4", (245, 245, 245, 255)

    fs = max(0.32, size / 145.0)
    (tw, th), _ = cv2.getTextSize(digit, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    cv2.putText(canvas, digit, (cx - tw // 2, int(size * 0.84)), cv2.FONT_HERSHEY_SIMPLEX, fs, fg, max(1, size // 40), cv2.LINE_AA)
    return canvas


def _make_nfpa_diamond(size: int, rng: random.Random) -> np.ndarray:
    """NFPA 704 4-quadrant red/blue/yellow/white diamond."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    r = size // 2 - max(3, size // 20)
    q = r // 2
    quads = [
        ([(cx, cy - r), (cx + q, cy - q), (cx, cy), (cx - q, cy - q)], (25, 30, 225, 255), str(rng.randint(0, 4))),   # red top
        ([(cx - r, cy), (cx - q, cy - q), (cx, cy), (cx - q, cy + q)], (215, 110, 25, 255), str(rng.randint(0, 4))),  # blue left
        ([(cx + q, cy - q), (cx + r, cy), (cx + q, cy + q), (cx, cy)], (30, 215, 245, 255), str(rng.randint(0, 4))),  # yellow right
        ([(cx - q, cy + q), (cx, cy), (cx + q, cy + q), (cx, cy + r)], (248, 248, 248, 255), rng.choice(["", "OX", "W"])),
    ]
    for pts_l, col, dig in quads:
        pts = np.array(pts_l, dtype=np.int32)
        cv2.fillConvexPoly(canvas, pts, col, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, (25, 25, 25, 255), max(1, size // 45), lineType=cv2.LINE_AA)
        if dig:
            mx = sum(p[0] for p in pts_l) // 4
            my = sum(p[1] for p in pts_l) // 4
            fs = max(0.28, size / 160.0)
            (tw, th), _ = cv2.getTextSize(dig, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            cv2.putText(canvas, dig, (mx - tw // 2, my + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20, 255), 1, cv2.LINE_AA)
    return canvas


def _draw_red_chart_box(canvas: np.ndarray, x0: int, y0: int, cw: int, ch: int, distractors: list[dict], rng: random.Random) -> None:
    """Mini RoHS/FTIR/DSC spectral chart with red curves and small red diamond legend markers."""
    cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + ch), (250, 250, 252), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + ch), (130, 134, 140), 1)
    red = (rng.randint(20, 50), rng.randint(20, 50), rng.randint(190, 240))
    pts = []
    for k in range(12):
        px = x0 + 8 + int((cw - 16) * k / 11.0)
        py = y0 + ch - 10 - int((ch - 22) * rng.uniform(0.15, 0.85))
        pts.append([px, py])
        if k % 3 == 0:
            r = max(3, min(6, ch // 18))
            dpts = np.array([[px, py - r], [px + r, py], [px, py + r], [px - r, py]], dtype=np.int32)
            cv2.fillConvexPoly(canvas, dpts, red, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, red, 1, cv2.LINE_AA)
    distractors.append({"type": "red_chart_marker", "bbox_xyxy": [x0, y0, x0 + cw, y0 + ch]})


def generate_sds_page(idx: int, split: str, seed: int, out_img_dir: str, out_lbl_dir: str, is_positive: bool) -> dict:
    """Synthesize a realistic A4 SDS / inspection report page."""
    rng = random.Random(seed)
    # Mix low-res (like chat/web previews), medium, and high-DPI A4 renders
    if split == "test_sds":
        size_choice = rng.choice([(480, 678), (800, 1130), (1120, 1584)])
    else:
        size_choice = rng.choice([(520, 735), (720, 1018), (960, 1358)])
    cw, ch = size_choice
    paper_base = rng.randint(245, 255)
    canvas = np.full((ch, cw, 3), (paper_base - rng.randint(0, 4), paper_base - rng.randint(0, 2), paper_base), dtype=np.uint8)

    margin = max(14, int(cw * 0.045))
    inner_w = cw - 2 * margin
    gt_boxes: list[dict] = []
    distractors: list[dict] = []

    # 1. Top Lab Header (CTI / JCT / SGS / TUV style)
    hdr_y = margin
    hdr_h = int(ch * 0.068)
    lab_col = rng.choice([(120, 50, 20), (165, 95, 20), (35, 115, 55), (30, 35, 45)])
    lab_name = rng.choice(["CTI LAB", "JCT SDS", "SGS TEST", "TUV CERT", "INTERTEK"])
    cv2.putText(canvas, lab_name, (margin, hdr_y + int(hdr_h * 0.58)), cv2.FONT_HERSHEY_SIMPLEX, max(0.55, cw / 520.0), lab_col, max(2, cw // 280), cv2.LINE_AA)
    cv2.putText(canvas, "Safety Data Sheet", (int(cw * 0.38), hdr_y + int(hdr_h * 0.52)), cv2.FONT_HERSHEY_SIMPLEX, max(0.45, cw / 620.0), (20, 22, 26), max(1, cw // 360), cv2.LINE_AA)
    qr_sz = max(24, int(hdr_h * 0.85))
    _draw_qr_placeholder(canvas, cw - margin - qr_sz, hdr_y, qr_sz, rng.choice([(55, 140, 65), (30, 30, 32)]), rng)
    cur_y = hdr_y + hdr_h + 6

    # Red bold product name line (common false-positive trigger)
    red_hdr = (rng.randint(15, 45), rng.randint(15, 45), rng.randint(175, 225))
    if rng.random() < 0.70:
        cv2.putText(canvas, "PRODUCT NAME:  Chemical Sample", (margin, cur_y + 12), cv2.FONT_HERSHEY_SIMPLEX, max(0.28, cw / 1080.0), red_hdr, max(1, cw // 520), cv2.LINE_AA)
        cur_y += max(16, int(ch * 0.025))

    # 2. Section 1 box (orange/red header bar + optional red-cross product thumbnail)
    sec_h = max(12, int(ch * 0.024))
    bar_col = rng.choice([(70, 145, 225), (35, 55, 200), (210, 212, 216), (40, 140, 215)])
    sec1_y = cur_y
    sec1_box_h = int(ch * rng.uniform(0.18, 0.24))
    cv2.rectangle(canvas, (margin, sec1_y), (cw - margin, sec1_y + sec1_box_h), (255, 255, 255), -1)
    cv2.rectangle(canvas, (margin, sec1_y), (cw - margin, sec1_y + sec_h), bar_col, -1)
    cv2.rectangle(canvas, (margin, sec1_y), (cw - margin, sec1_y + sec1_box_h), (95, 98, 102), 1)
    cv2.putText(canvas, "Section 1: Identification of the substance", (margin + 6, sec1_y + int(sec_h * 0.74)), cv2.FONT_HERSHEY_SIMPLEX, max(0.24, cw / 1350.0), (22, 22, 26), 1, cv2.LINE_AA)
    # Simulated text lines inside Section 1
    for li in range(5):
        ly = sec1_y + sec_h + 12 + li * max(11, int(sec1_box_h * 0.14))
        if ly < sec1_y + sec1_box_h - 8:
            cv2.line(canvas, (margin + 10, ly), (margin + int(inner_w * rng.uniform(0.35, 0.62)), ly), (65, 68, 72), max(1, cw // 580))

    if rng.random() < 0.65:
        th_sz = max(36, int(min(inner_w * 0.22, sec1_box_h - sec_h - 12)))
        _draw_red_medical_cross_thumb(canvas, cw - margin - th_sz - 6, sec1_y + sec_h + 6, th_sz, distractors, rng)

    cur_y = sec1_y + sec1_box_h + max(10, int(ch * 0.02))

    # 3. Red horizontal divider line + red vertical left accent bar (CTI report style)
    if rng.random() < 0.85:
        cv2.line(canvas, (margin, cur_y), (cw - margin, cur_y), red_hdr, max(1, cw // 360))
        cur_y += 6
        cv2.line(canvas, (margin, cur_y + 2), (margin, cur_y + max(10, int(ch * 0.018))), red_hdr, max(2, cw // 280))
        cv2.putText(canvas, "Part 2 / 11: Hazards & Regulatory Information", (margin + 8, cur_y + max(10, int(ch * 0.015))), cv2.FONT_HERSHEY_SIMPLEX, max(0.28, cw / 1100.0), (25, 25, 28), 1, cv2.LINE_AA)
        cur_y += max(18, int(ch * 0.032))

    # 4. Main body: either positive Section 2.2 CLP block + table, OR negative tables/transport/charts
    if is_positive:
        box_h = int(ch * rng.uniform(0.24, 0.31))
        cv2.rectangle(canvas, (margin, cur_y), (cw - margin, cur_y + box_h), (255, 255, 255), -1)
        cv2.rectangle(canvas, (margin, cur_y), (cw - margin, cur_y + sec_h), bar_col, -1)
        cv2.rectangle(canvas, (margin, cur_y), (cw - margin, cur_y + box_h), (95, 98, 102), 1)
        cv2.putText(canvas, "Section 2: Hazards identification  (2.2 Label elements)", (margin + 6, cur_y + int(sec_h * 0.74)), cv2.FONT_HERSHEY_SIMPLEX, max(0.24, cw / 1350.0), (22, 22, 26), 1, cv2.LINE_AA)

        # Place 1-5 tight GHS01-09 icons
        n_icons = rng.choices([1, 2, 3, 4, 5], weights=[0.20, 0.34, 0.24, 0.14, 0.08])[0]
        cls_weights = [1.35, 1.15, 1.0, 1.0, 1.35, 1.0, 1.15, 1.0, 1.35]
        cls_list = rng.choices(list(range(NUM_CLASSES)), weights=cls_weights, k=n_icons)
        if n_icons >= 2 and rng.random() < 0.30:
            cls_list[0], cls_list[1] = rng.choice([(1, 2), (1, 6)])  # GHS02+03 or GHS02+07

        sz = max(24, min(int(inner_w * 0.16), int(box_h * 0.36), rng.randint(28, 92)))
        gap = max(2, int(sz * 0.08))
        ix0 = margin + int(inner_w * rng.uniform(0.16, 0.34))
        iy0 = cur_y + sec_h + max(18, int(box_h * 0.26))
        cols = min(n_icons, 4 if n_icons != 4 else rng.choice([2, 4]))
        for k, cid in enumerate(cls_list):
            rr, cc = divmod(k, cols)
            ix = ix0 + cc * (sz + gap)
            iy = iy0 + rr * (sz + gap)
            if ix + sz >= cw - margin - 4 or iy + sz >= cur_y + box_h - 4:
                continue
            icon = gd.tighten_rgba(_ICONS[cid].copy())
            icon = gd.resize_icon_to_target(icon, sz, rng)
            vis_mask, clip_box = gd.alpha_composite(canvas, icon, ix, iy)
            if clip_box is not None:
                x0, y0, x1, y1 = clip_box
                ys, xs = np.where(vis_mask > 0)
                if len(ys) > 0:
                    bx0, by0 = x0 + int(xs.min()), y0 + int(ys.min())
                    bx1, by1 = x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1
                    gt_boxes.append({
                        "class_id": cid,
                        "label": CLASS_NAMES[cid],
                        "bbox_xyxy": [bx0, by0, bx1, by1],
                        "size_px": max(bx1 - bx0, by1 - by0),
                        "mode": "sds_report",
                        "vis_ratio": 1.0,
                    })
        max_row = (len(cls_list) - 1) // max(1, cols) if cls_list else 0
        text_y = iy0 + (max_row + 1) * (sz + gap) + 14
        if text_y <= cur_y + box_h - 6:
            cv2.putText(canvas, "Signal word:  Danger", (margin + 10, text_y), cv2.FONT_HERSHEY_SIMPLEX, max(0.24, cw / 1320.0), (25, 25, 28), 1, cv2.LINE_AA)
        cur_y += box_h + max(12, int(ch * 0.024))

    # Add compliance table with red X's on all negative pages and ~60% of positive pages
    if (not is_positive or rng.random() < 0.60) and cur_y < ch - 130:
        tab_h = min(int(ch * rng.uniform(0.16, 0.24)), ch - cur_y - 90)
        if tab_h >= 64:
            _draw_table_with_red_x(canvas, margin, cur_y, inner_w, tab_h, distractors, rng)
            cur_y += tab_h + max(12, int(ch * 0.022))

    # Bottom row of Section 14 transport marks / NFPA / empty red diamond / mono GHS / RoHS chart
    if cur_y < ch - 88:
        slot_x = margin + 8
        slot_y = cur_y + 4
        n_bottom = rng.randint(1, 3) if not is_positive else rng.randint(0, 2)
        for _ in range(n_bottom):
            if slot_x + 70 >= cw - margin:
                break
            kind = rng.choice(["adr_red_transport", "nfpa_diamond", "red_chart_marker", "empty_red_diamond", "mono_ghs"])
            msz = max(28, min(72, int(cw * rng.uniform(0.08, 0.13))))
            if kind == "red_chart_marker":
                ch_w = min(int(inner_w * 0.42), cw - margin - slot_x)
                ch_h = max(40, int(msz * 1.1))
                if ch_w >= 64 and slot_y + ch_h < ch - 36:
                    _draw_red_chart_box(canvas, slot_x, slot_y, ch_w, ch_h, distractors, rng)
                    slot_x += ch_w + 16
            else:
                if kind == "adr_red_transport":
                    ov = _make_adr_transport_mark(msz, rng)
                elif kind == "nfpa_diamond":
                    ov = _make_nfpa_diamond(msz, rng)
                elif kind == "empty_red_diamond":
                    ov = gd2.make_empty_red_diamond_v2(msz, rng)
                else:
                    ov = gd.make_mono_ghs(_ICONS[rng.randrange(NUM_CLASSES)], rng)
                ov = gd.resize_icon_to_target(gd.tighten_rgba(ov), msz, rng)
                if slot_y + ov.shape[0] < ch - 36:
                    _, cbox = gd.alpha_composite(canvas, ov, slot_x, slot_y)
                    if cbox is not None:
                        distractors.append({"type": kind, "bbox_xyxy": list(cbox)})
                    slot_x += ov.shape[1] + max(14, msz // 3)

    # 5. Red horizontal footer divider + footer text
    fy = ch - max(28, int(ch * 0.055))
    cv2.line(canvas, (margin, fy), (cw - margin, fy), red_hdr if rng.random() < 0.70 else (110, 110, 115), max(1, cw // 420))
    cv2.putText(canvas, f"SDS CLP EU   Page {rng.randint(1, 15)}/15   Hotline: 400-000-0000", (margin, fy + 16), cv2.FONT_HERSHEY_SIMPLEX, max(0.22, cw / 1550.0), (85, 88, 92), 1, cv2.LINE_AA)

    # 6. Heavy Report-Specific Overlays: Watermarks, Edge Paging Stamp, Official Red Stamp
    if rng.random() < 0.78:
        _draw_pink_diag_watermark(canvas, rng)
    if rng.random() < 0.65:
        _draw_gray_circle_watermarks(canvas, rng)
    if rng.random() < 0.72:
        _draw_edge_paging_stamp(canvas, distractors, rng)
    if rng.random() < 0.55:
        _draw_red_official_stamp(canvas, distractors, rng)

    # 7. Mild scan/photo-of-page noise (~45% of pages)
    if rng.random() < 0.45:
        canvas = gd2.apply_heavy_camera_noise(canvas, "val", rng)

    stem = f"{split}_{idx:05d}"
    img_path = Path(out_img_dir) / f"{stem}.jpg"
    lbl_path = Path(out_lbl_dir) / f"{stem}.txt"
    cv2.imwrite(str(img_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(52, 92)])

    lines = []
    for g in gt_boxes:
        x0, y0, x1, y1 = g["bbox_xyxy"]
        xc = ((x0 + x1) / 2.0) / cw
        yc = ((y0 + y1) / 2.0) / ch
        bw = (x1 - x0) / cw
        bh = (y1 - y0) / ch
        lines.append(f"{g['class_id']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""))

    return {
        "image": img_path.name,
        "width": cw,
        "height": ch,
        "scene": "sds_report_pos" if is_positive else "sds_report_neg",
        "gt": gt_boxes,
        "distractors": distractors,
    }


def generate_one_v3(args: tuple) -> dict:
    idx, split, bg_path, seed, out_img_dir, out_lbl_dir, domain = args
    if domain == "sds_pos":
        return generate_sds_page(idx, split, seed, out_img_dir, out_lbl_dir, is_positive=True)
    if domain == "sds_neg":
        return generate_sds_page(idx, split, seed, out_img_dir, out_lbl_dir, is_positive=False)
    return gd2.generate_one_v2((idx, split, bg_path, seed, out_img_dir, out_lbl_dir))


def save_sds_zoom_showcase(records: list[dict], img_dir: Path, out_path: Path) -> None:
    def crop_ctx(im: np.ndarray, bbox: list[int], pad_ratio: float = 0.28, cell: int = 220) -> np.ndarray:
        h, w = im.shape[:2]
        x0, y0, x1, y1 = bbox
        side = max(36, int(max(x1 - x0, y1 - y0) * (1.0 + 2 * pad_ratio)))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        cx0, cy0 = cx - side // 2, cy - side // 2
        cx1, cy1 = cx0 + side, cy0 + side
        patch = np.full((side, side, 3), 245, dtype=np.uint8)
        sx0, sy0 = max(0, cx0), max(0, cy0)
        sx1, sy1 = min(w, cx1), min(h, cy1)
        if sx1 > sx0 and sy1 > sy0:
            patch[sy0 - cy0 : sy1 - cy0, sx0 - cx0 : sx1 - cx0] = im[sy0:sy1, sx0:sx1]
        return cv2.resize(patch, (cell, cell), interpolation=cv2.INTER_CUBIC)

    pos_crops: list[tuple[np.ndarray, str]] = []
    neg_by_type: dict[str, tuple[np.ndarray, str]] = {}
    want_negs = [
        "edge_paging_stamp", "red_official_stamp", "table_red_x", "red_medical_cross",
        "adr_red_transport", "nfpa_diamond", "red_chart_marker", "empty_red_diamond",
    ]
    for rec in records:
        im = None
        for g in rec["gt"]:
            if len(pos_crops) < 4 and g["size_px"] >= 32:
                if im is None:
                    im = cv2.imread(str(img_dir / rec["image"]))
                pos_crops.append((crop_ctx(im, g["bbox_xyxy"]), f"{g['label']} (SDS pos)"))
        for d in rec["distractors"]:
            dt = d["type"]
            if dt in want_negs and dt not in neg_by_type:
                if im is None:
                    im = cv2.imread(str(img_dir / rec["image"]))
                neg_by_type[dt] = (crop_ctx(im, d["bbox_xyxy"]), f"NEG: {dt}")
        if len(pos_crops) >= 4 and len(neg_by_type) >= 8:
            break

    neg_items = [neg_by_type[k] for k in want_negs if k in neg_by_type]
    rows = [
        ("SDS Positive CLP (under watermarks)", pos_crops, (0, 170, 0)),
        ("SDS Report Hard Negatives (1)", neg_items[:4], (200, 70, 0)),
        ("SDS Report Hard Negatives (2)", neg_items[4:8], (180, 40, 140)),
    ]
    cell, pad, lbl_h, hdr_h, cols = 220, 14, 26, 30, 4
    canvas = np.full((len(rows) * (hdr_h + cell + lbl_h + pad) + pad, cols * cell + (cols + 1) * pad, 3), 248, dtype=np.uint8)
    y = pad
    for title, items, col in rows:
        cv2.putText(canvas, title, (pad, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.66, col, 2, cv2.LINE_AA)
        y += hdr_h
        for ci, (patch, cap) in enumerate(items[:cols]):
            x = pad + ci * (cell + pad)
            canvas[y : y + cell, x : x + cell] = patch
            cv2.rectangle(canvas, (x, y), (x + cell, y + cell), col, 2)
            cv2.putText(canvas, cap, (x + 2, y + cell + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 34, 40), 1, cv2.LINE_AA)
        y += cell + lbl_h + pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bg-dirs", nargs="*", default=None, help="Optional background JPG directories")
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(42)
    bg_dirs = gd.resolve_bg_dirs(args.bg_dirs)
    bgs = []
    for d in bg_dirs:
        if d.exists():
            bgs.extend(sorted(str(p) for p in d.glob("*.jpg")))
    if len(bgs) < 100:
        fallback_dir = DET_V3_DIR / "_procedural_bgs"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        bgs = []
        for k in range(30):
            p = fallback_dir / f"bg_{k:02d}.jpg"
            if not p.exists():
                cv2.imwrite(str(p), gd.generate_procedural_bg(9000 + k))
            bgs.append(str(p))
        splits_bgs = {"train": bgs[:20], "val": bgs[20:25], "test_sds": bgs[25:]}
    else:
        rng.shuffle(bgs)
        splits_bgs = {"train": bgs[:1200], "val": bgs[1200:1350], "test_sds": bgs[1350:]}

    icon_paths = [str(GHS_DIR / f"{c}.png") for c in CLASS_NAMES]
    workers = min(8, os.cpu_count() or 4)
    print(f"Generating v3 dual-domain dataset with {workers} workers...")

    split_specs = [
        ("train", 2000, 0.18, 0.22),      # 18% sds_pos (360) + 22% sds_neg (440) + 60% real-shot/merchant (1200)
        ("val", 500, 0.18, 0.22),         # 90 sds_pos + 110 sds_neg + 300 real-shot/merchant
        ("test_sds", 240, 0.50, 0.50),    # 120 sds_pos + 120 sds_neg
    ]

    for split, n_imgs, p_sds_pos, p_sds_neg in split_specs:
        out_img = DET_V3_DIR / "images" / split
        out_lbl = DET_V3_DIR / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        pool = splits_bgs[split]
        base_seed = 300000 * {"train": 1, "val": 2, "test_sds": 3}[split]
        tasks = []
        srng = random.Random(base_seed + 77)
        for i in range(n_imgs):
            u = srng.random()
            if u < p_sds_pos:
                domain = "sds_pos"
            elif u < p_sds_pos + p_sds_neg:
                domain = "sds_neg"
            else:
                domain = "real"
            tasks.append((i, split, pool[i % len(pool)], base_seed + i, str(out_img), str(out_lbl), domain))

        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker_v3, initargs=(icon_paths, pool)) as ex:
            records = list(ex.map(generate_one_v3, tasks, chunksize=24))

        cls_cnt = [0] * NUM_CLASSES
        dist_cnt: dict[str, int] = {}
        arch_cnt: dict[str, int] = {}
        for r in records:
            arch_cnt[r["scene"]] = arch_cnt.get(r["scene"], 0) + 1
            for g in r["gt"]:
                cls_cnt[g["class_id"]] += 1
            for d in r["distractors"]:
                dist_cnt[d["type"]] = dist_cnt.get(d["type"], 0) + 1
        print(f"[{split}] images={len(records)} total_gt={sum(cls_cnt)} cls={cls_cnt}")
        print(f"   scenes={arch_cnt}")
        print(f"   distractors={dist_cnt}")
        if split == "test_sds":
            meta_path = DET_V3_DIR / "test_sds_meta.json"
            meta_path.write_text(json.dumps(records, indent=2))
            gd.save_preview(records, out_img, PREVIEW_V3_PATH)
            save_sds_zoom_showcase(records, out_img, ZOOM_V3_PATH)
            print(f"Saved {meta_path}, {PREVIEW_V3_PATH}, {ZOOM_V3_PATH}")

    CONFIG_V3_YAML.write_text(
        "path: ../data/det_v3\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test_sds\n\n"
        "names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
        + "\n"
    )
    print(f"Wrote {CONFIG_V3_YAML} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
