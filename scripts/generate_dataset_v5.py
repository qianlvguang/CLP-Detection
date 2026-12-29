#!/usr/bin/env python3
"""Generate unified high-signal v5 dataset for CLP (GHS01-09) red-diamond detection.

Efficiency-tuned unified stratified corpus (train=2,400, val=500, test_v5_stress=240)
fixing verified v1-v4 generator bugs and unifying:
- 35% real_v5: physical real-shot packaging (360-deg roll incl. 45-deg regime,
      non-white substrates, perspective/curvature, scale-coupled blur & 2-3x SAHI
      zoom softness, micro Composition tables >=12px, Two-Zone SAHI border cuts)
- 20% pkg_merchant_v5: 10% v2 curved/incomplete + 10% merchant/GPSR native 640x640 crops
- 30% sds_v5: 14% positive + 16% negative (50% full page / 50% high-DPI 640x640 crops,
      dense CTI circular watermarks, Sec-3 inline micro tables, 30% stamp-over-CLP,
      document capture degradations, Sec-14 transport family, handwritten red pen)
- 15% hard_empty_v5: pure-negative 640x640 SAHI tiles (edge slivers, CTI watermarks/red-X,
      real tabletop cutouts + red clutter, Sec-14 rows, merchant red insets)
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
import generate_dataset_v3 as gd3
import generate_dataset_v4 as gd4

GHS_DIR = PROJECT_ROOT / "assets" / "ghs"
DET_V5_DIR = PROJECT_ROOT / "data" / "det_v5"
CONFIG_V5_YAML = PROJECT_ROOT / "configs" / "clp_data_v5.yaml"
PREVIEW_V5_PATH = PROJECT_ROOT / "outputs" / "v5_preview.jpg"
ZOOM_V5_PATH = PROJECT_ROOT / "outputs" / "v5_zoom_showcase.jpg"

CLASS_NAMES = [f"GHS0{i}" for i in range(1, 10)]
NUM_CLASSES = 9
CONFUSABLE_CLASSES = {0, 1, 2, 4, 8}  # GHS01/02/03/05/09
# Upweight weak recall classes GHS01 / GHS04 / GHS05 / GHS07 (1.35x)
CLS_WEIGHTS = [1.35, 1.05, 1.0, 1.35, 1.35, 1.0, 1.35, 1.05, 1.15]

_ICONS: list[np.ndarray] = []
_GLYPH_MASKS: list[np.ndarray] = []
_BG_POOL: list[str] = []
_CUTOUT_POOL: list[str] = []


def _extract_black_glyph_mask(icon_bgra: np.ndarray) -> np.ndarray:
    """Extract interior black GHS symbol mask (excluding the outer red border)."""
    b = icon_bgra[:, :, 0].astype(np.int16)
    g = icon_bgra[:, :, 1].astype(np.int16)
    r = icon_bgra[:, :, 2].astype(np.int16)
    a = icon_bgra[:, :, 3]
    dark = (a > 60) & (r < 85) & (g < 85) & (b < 85)
    return dark.astype(np.uint8) * 255


def _init_worker_v5(icon_paths: list[str], bg_pool: list[str], cutout_pool: list[str]) -> None:
    global _ICONS, _GLYPH_MASKS, _BG_POOL, _CUTOUT_POOL
    _ICONS = [gd.load_canonical_icon(Path(p)) for p in icon_paths]
    _GLYPH_MASKS = [_extract_black_glyph_mask(ic) for ic in _ICONS]
    _BG_POOL = bg_pool
    _CUTOUT_POOL = cutout_pool
    gd2._ICONS = _ICONS
    gd2._BG_POOL = _BG_POOL
    gd3._ICONS = _ICONS
    gd3._BG_POOL = _BG_POOL
    gd4._ICONS = _ICONS
    gd4._BG_POOL = _BG_POOL
    gd4._CUTOUT_POOL = _CUTOUT_POOL


def make_thin_border_icon_v5(icon_bgra: np.ndarray, rng: random.Random) -> np.ndarray:
    """Erode red border cleanly: outer removed pixels become TRANSPARENT (alpha=0), inner become white."""
    out = icon_bgra.copy()
    h, w = out.shape[:2]
    b = out[:, :, 0].astype(np.int16)
    g = out[:, :, 1].astype(np.int16)
    r = out[:, :, 2].astype(np.int16)
    a = out[:, :, 3]
    red_mask = ((a > 40) & (r > 130) & (r - g > 60) & (r - b > 60)).astype(np.uint8) * 255
    k = rng.choice([5, 7, 9])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(red_mask, kernel, iterations=1)
    removed = (red_mask > 0) & (eroded == 0)

    # Split outer vs inner removed pixels using distance from canvas boundary of alpha mask
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5
    manhattan = np.abs(xx - cx) + np.abs(yy - cy)
    valid_r = manhattan[eroded > 0]
    if valid_r.size > 0:
        r_mid = float(np.median(valid_r))
        outer_removed = removed & (manhattan > r_mid)
        inner_removed = removed & (manhattan <= r_mid)
        out[outer_removed, 3] = 0
        out[inner_removed, 0] = 248
        out[inner_removed, 1] = 248
        out[inner_removed, 2] = 248
    return out


def _border_red_excess(icon_bgra: np.ndarray) -> float:
    b = icon_bgra[:, :, 0].astype(np.float32)
    g = icon_bgra[:, :, 1].astype(np.float32)
    r = icon_bgra[:, :, 2].astype(np.float32)
    a = icon_bgra[:, :, 3]
    mask = (a > 80) & (r - np.maximum(g, b) > 10.0)
    if int(mask.sum()) < 20:
        return 0.0
    return float(np.mean(r[mask] - np.maximum(g[mask], b[mask])))


def degrade_ink_v5(icon_bgra: np.ndarray, mode: str, rng: random.Random) -> np.ndarray:
    """Guarded ink degradation preserving separation from mono_ghs (R==G==B) and DSD orange."""
    out = icon_bgra.copy()
    bgr = out[:, :, :3].astype(np.float32)
    if mode == "dark_maroon":
        hsv = cv2.cvtColor(out[:, :, :3], cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= rng.uniform(0.45, 0.78)
        hsv[:, :, 2] *= rng.uniform(0.36, 0.68)  # hard floor >= 0.36
        bgr = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    elif mode == "faded_pink":
        lift = rng.uniform(28.0, 72.0)
        contrast = rng.uniform(0.48, 0.75)
        bgr = bgr * contrast + lift
        hsv = cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= rng.uniform(0.32, 0.65)
        bgr = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    elif mode == "cool_wb_cast":
        bgr[:, :, 0] *= rng.uniform(1.06, 1.22)
        bgr[:, :, 1] *= rng.uniform(0.95, 1.05)
        bgr[:, :, 2] *= rng.uniform(0.86, 0.96)
    elif mode == "cmyk_dull_red":
        # Hue shift strictly inside red zone H_cv in [0..6] U [172..179] (never into DSD orange [10..22])
        hsv = cv2.cvtColor(out[:, :, :3], cv2.COLOR_BGR2HSV).astype(np.float32)
        a = out[:, :, 3]
        red_px = (a > 60) & (hsv[:, :, 1] > 80)
        hsv[red_px, 0] = rng.choice([0, 2, 4, 6, 174, 177])
        hsv[red_px, 1] *= rng.uniform(0.65, 0.88)
        hsv[red_px, 2] *= rng.uniform(0.75, 0.95)
        bgr = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    out[:, :, :3] = np.clip(bgr, 0, 255).astype(np.uint8)
    # Guard: ensure red-excess remains distinct from achromatic mono_ghs
    if mode in ("dark_maroon", "faded_pink") and _border_red_excess(out) < 22.0:
        return icon_bgra.copy()
    return out


def rotate_rgba_full(icon_bgra: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate RGBA icon by arbitrary angle keeping full canvas bounds (exact polygon-tight later)."""
    h, w = icon_bgra.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    nw = int(math.ceil(h * sin + w * cos))
    nh = int(math.ceil(h * cos + w * sin))
    M[0, 2] += (nw * 0.5) - cx
    M[1, 2] += (nh * 0.5) - cy
    return cv2.warpAffine(icon_bgra, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def apply_scale_coupled_blur(icon_bgra: np.ndarray, target_sz: int, rng: random.Random, soft_zoom: bool = False) -> np.ndarray:
    """Apply scale-coupled Gaussian/motion blur and optional 2-3x SAHI zoom softness."""
    out = icon_bgra
    if soft_zoom:
        # Simulate low-res photo upscaled 2-3x by SAHI
        f = rng.uniform(0.38, 0.58)
        sh = max(12, int(round(out.shape[0] * f)))
        sw = max(12, int(round(out.shape[1] * f)))
        small = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
    elif rng.random() < 0.55:
        sigma = max(0.5, target_sz * rng.uniform(0.015, 0.038))
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    else:
        k = max(3, int(round(target_sz * rng.uniform(0.03, 0.07))) | 1)
        k = min(k, 11)
        kern = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kern[k // 2, :] = 1.0 / k
        else:
            kern[:, k // 2] = 1.0 / k
        out = cv2.filter2D(out, -1, kern)
    return out


# ---------------------------------------------------------------------------
# New Hard Negative Families (v5)
# ---------------------------------------------------------------------------

def make_blacked_out_red_diamond(size: int, rng: random.Random) -> np.ndarray:
    """CLP exemption mark: red diamond border with solid black/charcoal interior."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    pad = max(3, size // 18)
    pts = np.array([[cx, pad], [size - pad, cy], [cx, size - pad], [pad, cy]], dtype=np.int32)
    red = (rng.randint(12, 42), rng.randint(12, 42), rng.randint(185, 238))
    dark = rng.randint(15, 42)
    cv2.fillConvexPoly(canvas, pts, (dark, dark, dark, 255), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, (*red, 255), max(3, size // 12), lineType=cv2.LINE_AA)
    return canvas


def make_red_flame_prohibition(size: int, rng: random.Random) -> np.ndarray:
    """Red circle + diagonal slash + authentic black GHS02 flame glyph."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    r = size // 2 - max(3, size // 18)
    red = (rng.randint(15, 45), rng.randint(15, 45), rng.randint(185, 238))
    cv2.circle(canvas, (cx, cy), r, (248, 248, 248, 255), -1, cv2.LINE_AA)
    glyph = cv2.resize(_GLYPH_MASKS[1], (int(r * 1.15), int(r * 1.15)), interpolation=cv2.INTER_AREA)
    gx = cx - glyph.shape[1] // 2
    gy = cy - glyph.shape[0] // 2
    patch = canvas[gy : gy + glyph.shape[0], gx : gx + glyph.shape[1]]
    m = glyph > 80
    patch[m, :3] = 22
    cv2.circle(canvas, (cx, cy), r, (*red, 255), max(3, size // 12), lineType=cv2.LINE_AA)
    d = int(r * 0.70)
    cv2.line(canvas, (cx - d, cy - d), (cx + d, cy + d), (*red, 255), max(3, size // 13), lineType=cv2.LINE_AA)
    return canvas


def make_red_square_or_inset(size: int, rng: random.Random) -> np.ndarray:
    """Axis-aligned red square badge / merchant promo or zoom inset frame (1:1 counterweight for 45-deg CLP)."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    pad = max(3, size // 18)
    red = (rng.randint(12, 42), rng.randint(12, 42), rng.randint(190, 242))
    thick = max(3, size // 13)
    if rng.random() < 0.55:
        cv2.rectangle(canvas, (pad, pad), (size - pad, size - pad), (246, 246, 246, 255), -1)
        cv2.rectangle(canvas, (pad, pad), (size - pad, size - pad), (*red, 255), thick, cv2.LINE_AA)
        txt = rng.choice(["HOT", "NEW", "SALE", "QC", "100%"])
        fs = max(0.28, size / 115.0)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, size // 34))
        cv2.putText(canvas, txt, ((size - tw) // 2, (size + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (25, 25, 28, 255), max(1, size // 34), cv2.LINE_AA)
    else:
        # Hollow red inset magnification square
        cv2.rectangle(canvas, (pad, pad), (size - pad, size - pad), (235, 232, 228, 180), -1)
        cv2.rectangle(canvas, (pad, pad), (size - pad, size - pad), (*red, 255), thick, cv2.LINE_AA)
    return canvas


def make_eu_dsd_orange_square(size: int, rng: random.Random) -> np.ndarray:
    """Legacy EU DSD/CHIP solid orange square (strictly H_cv in [10..22]) + black border + authentic GHS glyph."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    pad = max(2, size // 22)
    # BGR orange strictly inside H_cv [10..22]
    h_cv = rng.randint(12, 21)
    hsv_col = np.uint8([[[h_cv, rng.randint(215, 252), rng.randint(230, 252)]]])
    bgr_col = tuple(int(v) for v in cv2.cvtColor(hsv_col, cv2.COLOR_HSV2BGR)[0, 0])
    cv2.rectangle(canvas, (pad, pad), (size - pad, size - pad), (*bgr_col, 255), -1)
    cid = rng.choice([0, 1, 2, 4, 5, 6, 8])
    gsz = max(12, int((size - 2 * pad) * 0.72))
    glyph = cv2.resize(_GLYPH_MASKS[cid], (gsz, gsz), interpolation=cv2.INTER_AREA)
    gx = (size - gsz) // 2
    gy = (size - gsz) // 2
    canvas[gy : gy + gsz, gx : gx + gsz][glyph > 80, :3] = 18
    cv2.rectangle(canvas, (pad, pad), (size - pad, size - pad), (18, 18, 18, 255), max(2, size // 18), cv2.LINE_AA)
    return canvas


def make_sec14_transport_v5(size: int, rng: random.Random) -> tuple[np.ndarray, str]:
    """Authentic Section 14 transport diamonds using real black GHS glyphs (Class 5.2, 2.1/3, 6.1, 8, 9A, LQ, UN3480)."""
    kind = rng.choice(["class52_ry", "class21_red", "class61_skull", "class8_bw", "class9a", "lq_diamond", "un3480_rect"])
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    pad = max(3, size // 20)
    pts = np.array([[cx, pad], [size - pad, cy], [cx, size - pad], [pad, cy]], dtype=np.int32)
    red = (rng.randint(15, 42), rng.randint(15, 42), rng.randint(190, 238))
    yellow = (20, 215, 248)

    if kind == "un3480_rect":
        # 4-sided red-bordered UN3480/3481 battery mark (common SDS FP!)
        w0, h0 = pad, max(pad + 6, int(size * 0.14))
        cv2.rectangle(canvas, (w0, h0), (size - w0, size - h0), (248, 248, 248, 255), -1)
        cv2.rectangle(canvas, (w0, h0), (size - w0, size - h0), (*red, 255), max(3, size // 14), cv2.LINE_AA)
        cv2.putText(canvas, rng.choice(["UN 3480", "UN 3481"]), (w0 + 6, size - h0 - 8), cv2.FONT_HERSHEY_SIMPLEX, max(0.24, size / 145.0), (20, 20, 22, 255), max(1, size // 34), cv2.LINE_AA)
        return canvas, kind

    if kind == "class52_ry":
        top_pts = np.array([[cx, pad], [size - pad, cy], [pad, cy]], dtype=np.int32)
        bot_pts = np.array([[pad, cy], [size - pad, cy], [cx, size - pad]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, top_pts, (*red, 255), lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(canvas, bot_pts, (*yellow, 255), lineType=cv2.LINE_AA)
        glyph_id = 1
    elif kind == "class21_red":
        cv2.fillConvexPoly(canvas, pts, (*red, 255), lineType=cv2.LINE_AA)
        glyph_id = 1
    elif kind == "class61_skull":
        cv2.fillConvexPoly(canvas, pts, (246, 246, 246, 255), lineType=cv2.LINE_AA)
        glyph_id = 5
    elif kind == "class8_bw":
        top_pts = np.array([[cx, pad], [size - pad, cy], [pad, cy]], dtype=np.int32)
        bot_pts = np.array([[pad, cy], [size - pad, cy], [cx, size - pad]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, top_pts, (246, 246, 246, 255), lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(canvas, bot_pts, (22, 22, 24, 255), lineType=cv2.LINE_AA)
        glyph_id = 4
    elif kind == "class9a":
        cv2.fillConvexPoly(canvas, pts, (246, 246, 246, 255), lineType=cv2.LINE_AA)
        for s in range(pad + 6, size - pad - 6, max(4, size // 12)):
            cv2.line(canvas, (s, pad + 6), (s, cy), (20, 20, 22, 255), max(1, size // 28))
        glyph_id = -1
    else:  # lq_diamond
        top_pts = np.array([[cx, pad], [size - pad, int(cy * 0.65)], [pad, int(cy * 0.65)]], dtype=np.int32)
        bot_pts = np.array([[pad, int(cy * 1.35)], [size - pad, int(cy * 1.35)], [cx, size - pad]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, pts, (246, 246, 246, 255), lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(canvas, top_pts, (20, 20, 22, 255), lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(canvas, bot_pts, (20, 20, 22, 255), lineType=cv2.LINE_AA)
        glyph_id = -1

    if glyph_id >= 0:
        gsz = max(12, int(size * 0.44))
        g = cv2.resize(_GLYPH_MASKS[glyph_id], (gsz, gsz), interpolation=cv2.INTER_AREA)
        gx, gy = (size - gsz) // 2, int(size * 0.14)
        canvas[gy : gy + gsz, gx : gx + gsz][g > 80, :3] = 20
    cv2.polylines(canvas, [pts], True, (22, 22, 24, 255), max(2, size // 24), lineType=cv2.LINE_AA)
    return canvas, f"sec14_{kind}"


def draw_handwritten_red_pen(canvas: np.ndarray, distractors: list[dict], rng: random.Random) -> None:
    """Draw freehand red pen oval/circle/tick onto SDS or packaging (common real-world FP)."""
    h, w = canvas.shape[:2]
    cx = rng.randint(int(w * 0.18), int(w * 0.82))
    cy = rng.randint(int(h * 0.18), int(h * 0.82))
    rx = rng.randint(18, min(68, max(20, w // 6)))
    ry = rng.randint(14, min(56, max(16, h // 7)))
    red = (rng.randint(10, 45), rng.randint(10, 45), rng.randint(185, 245))
    cv2.ellipse(canvas, (cx, cy), (rx, ry), rng.uniform(-25, 25), 0, rng.randint(290, 360), red, rng.randint(2, 4), cv2.LINE_AA)
    distractors.append({"type": "handwritten_red_pen", "bbox_xyxy": [max(0, cx - rx - 3), max(0, cy - ry - 3), min(w, cx + rx + 3), min(h, cy + ry + 3)]})


def apply_doc_degradation(canvas: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply monitor moire, folded-paper shading, or CDN 4:2:0 chroma subsampling."""
    kind = rng.choice(["none", "moire", "fold", "chroma420"])
    if kind == "none":
        return canvas
    h, w = canvas.shape[:2]
    if kind == "moire":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        wave = np.sin(yy * rng.uniform(0.65, 1.45) + xx * rng.uniform(0.05, 0.25)) * rng.uniform(4.0, 10.0)
        return np.clip(canvas.astype(np.float32) + wave[:, :, None], 0, 255).astype(np.uint8)
    if kind == "fold":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        fy = h * rng.uniform(0.32, 0.68)
        crease = 1.0 - rng.uniform(0.08, 0.18) * np.exp(-((yy - fy) ** 2) / (2.0 * (h * 0.04) ** 2))
        return np.clip(canvas.astype(np.float32) * crease[:, :, None], 0, 255).astype(np.uint8)
    # chroma 4:2:0 subsampling blur
    ycrcb = cv2.cvtColor(canvas, cv2.COLOR_BGR2YCrCb)
    for ch_i in (1, 2):
        sub = cv2.resize(ycrcb[:, :, ch_i], (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        ycrcb[:, :, ch_i] = cv2.resize(sub, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _draw_cti_watermarks(canvas: np.ndarray, rng: random.Random) -> None:
    """Dense tiled grey circular CTI-style watermarks matching real lab SDS reports."""
    h, w = canvas.shape[:2]
    overlay = canvas.copy()
    step = max(86, min(w, h) // 5)
    r = max(14, step // 5)
    col = (rng.randint(175, 205), rng.randint(175, 205), rng.randint(178, 208))
    for y in range(step // 2, h, step):
        off = (step // 2) if ((y // step) % 2 == 1) else 0
        for x in range(off + step // 3, w, step):
            cv2.circle(overlay, (x, y), r, col, 1, cv2.LINE_AA)
            cv2.putText(overlay, rng.choice(["CTI", "SGS", "SDS"]), (x - r // 2 - 2, y + 4), cv2.FONT_HERSHEY_SIMPLEX, max(0.26, r / 38.0), col, 1, cv2.LINE_AA)
    alpha = rng.uniform(0.32, 0.55)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)


def _make_nonwhite_substrate(cw: int, ch: int, rng: random.Random) -> tuple[np.ndarray, str]:
    """Generate tabletop, kraft, metallic foil, glass-tinted, bubble-mailer, or off-white card substrate."""
    kind = rng.choice(["white_card", "wood", "silver_bubble", "white_bubble", "kraft", "foil", "blue_bin"])
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    if kind == "kraft":
        base = np.array([rng.randint(95, 130), rng.randint(135, 170), rng.randint(168, 205)], dtype=np.float32)
        noise = np.random.default_rng(rng.randint(0, 999999)).normal(0, 6.0, (ch, cw, 1)).astype(np.float32)
        return np.clip(base[None, None, :] + noise, 0, 255).astype(np.uint8), kind
    if kind == "foil":
        g = rng.randint(175, 215)
        sheen = np.sin(xx * rng.uniform(0.02, 0.05) + yy * 0.01) * 20.0
        canvas = np.clip(g + sheen[:, :, None], 0, 255).astype(np.uint8)
        return np.repeat(canvas, 3, axis=2), kind
    if kind == "white_card":
        p = rng.randint(222, 246)
        return np.full((ch, cw, 3), (p, p, p - rng.randint(0, 4)), dtype=np.uint8), kind
    return gd4.make_tabletop_carrier_bg(cw, ch, rng)


def extract_sahi_crop_v5(
    hi_canvas: np.ndarray,
    gt_records: list[dict],
    distractors: list[dict],
    crop_sz: int,
    rng: random.Random,
    force_edge_cut: bool = False,
) -> tuple[np.ndarray, list[dict], list[dict]]:
    """Two-Zone SAHI border-cut crop engine:
    - vis_diamond >= 0.55 (>=0.65 for confusable 01/02/03/05/09) and min_side>=12px -> POSITIVE
    - 0.05 <= vis_diamond <= 0.40 -> NEGATIVE SLIVER (unlabeled!)
    - 0.40 < vis_diamond < 0.55 -> DEADBAND (retry offset up to 6x, else mask)
    """
    H, W = hi_canvas.shape[:2]
    cs = min(crop_sz, H, W)
    best_out = None
    for attempt in range(6):
        if gt_records and force_edge_cut:
            g = rng.choice(gt_records)
            x0, y0, x1, y1 = g["bbox_xyxy"]
            side = rng.choice(["left", "right", "top", "bottom"])
            cut = rng.uniform(0.18, 0.36) if attempt < 3 else rng.uniform(0.65, 0.85)
            if side == "left":
                cx0 = int(x0 + (x1 - x0) * cut)
                cy0 = (y0 + y1) // 2 - cs // 2
            elif side == "right":
                cx0 = int(x1 - (x1 - x0) * cut) - cs
                cy0 = (y0 + y1) // 2 - cs // 2
            elif side == "top":
                cx0 = (x0 + x1) // 2 - cs // 2
                cy0 = int(y0 + (y1 - y0) * cut)
            else:
                cx0 = (x0 + x1) // 2 - cs // 2
                cy0 = int(y1 - (y1 - y0) * cut) - cs
        elif gt_records and rng.random() < 0.78:
            g = rng.choice(gt_records)
            x0, y0, x1, y1 = g["bbox_xyxy"]
            cx0 = (x0 + x1) // 2 - cs // 2 + rng.randint(-cs // 4, cs // 4)
            cy0 = (y0 + y1) // 2 - cs // 2 + rng.randint(-cs // 4, cs // 4)
        else:
            cx0 = rng.randint(0, max(0, W - cs))
            cy0 = rng.randint(0, max(0, H - cs))

        cx0 = max(0, min(W - cs, cx0))
        cy0 = max(0, min(H - cs, cy0))
        crop = hi_canvas[cy0 : cy0 + cs, cx0 : cx0 + cs].copy()

        kept_gt = []
        deadband_hit = False
        for g in gt_records:
            gx0, gy0, gx1, gy1 = g["bbox_xyxy"]
            ix0, iy0 = max(gx0, cx0), max(gy0, cy0)
            ix1, iy1 = min(gx1, cx0 + cs), min(gy1, cy0 + cs)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            orig_area = max(1, (gx1 - gx0) * (gy1 - gy0))
            vis_frac = ((ix1 - ix0) * (iy1 - iy0)) / float(orig_area)
            min_vis = 0.65 if g["class_id"] in CONFUSABLE_CLASSES else 0.55
            bw, bh = ix1 - ix0, iy1 - iy0
            if vis_frac >= min_vis and min(bw, bh) >= 12:
                kept_gt.append({
                    **g,
                    "bbox_xyxy": [ix0 - cx0, iy0 - cy0, ix1 - cx0, iy1 - cy0],
                    "size_px": max(bw, bh),
                    "vis_ratio": round(vis_frac, 3),
                })
            elif vis_frac <= 0.40:
                # Negative sliver: intentionally leave UNLABELED!
                continue
            else:
                deadband_hit = True
                break

        if not deadband_hit:
            kept_dist = []
            for d in distractors:
                dx0, dy0, dx1, dy1 = d["bbox_xyxy"]
                ix0, iy0 = max(dx0, cx0), max(dy0, cy0)
                ix1, iy1 = min(dx1, cx0 + cs), min(dy1, cy0 + cs)
                if ix1 > ix0 and iy1 > iy0:
                    kept_dist.append({"type": d["type"], "bbox_xyxy": [ix0 - cx0, iy0 - cy0, ix1 - cx0, iy1 - cy0]})
            return crop, kept_gt, kept_dist
        best_out = (crop, kept_gt, [])

    return best_out if best_out is not None else (hi_canvas[:cs, :cs].copy(), [], [])


def _save_sample(stem: str, canvas: np.ndarray, gt_boxes: list[dict], distractors: list[dict], scene: str, out_img_dir: str, out_lbl_dir: str, rng: random.Random) -> dict:
    ch, cw = canvas.shape[:2]
    img_path = Path(out_img_dir) / f"{stem}.jpg"
    lbl_path = Path(out_lbl_dir) / f"{stem}.txt"
    cv2.imwrite(str(img_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(52, 92)])

    lines = []
    valid_gt = []
    for g in gt_boxes:
        x0, y0, x1, y1 = [int(round(v)) for v in g["bbox_xyxy"]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(cw, x1), min(ch, y1)
        if min(x1 - x0, y1 - y0) < 12:
            continue
        xc = ((x0 + x1) / 2.0) / cw
        yc = ((y0 + y1) / 2.0) / ch
        bw = (x1 - x0) / cw
        bh = (y1 - y0) / ch
        lines.append(f"{g['class_id']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        valid_gt.append({**g, "bbox_xyxy": [x0, y0, x1, y1], "size_px": max(x1 - x0, y1 - y0)})
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""))

    return {
        "image": img_path.name,
        "width": cw,
        "height": ch,
        "scene": scene,
        "gt": valid_gt,
        "distractors": distractors,
    }


def generate_real_v5(idx: int, split: str, seed: int, out_img_dir: str, out_lbl_dir: str) -> dict:
    """Unified physical real-shot packaging scene with 360-deg roll, blur, non-white bg & SAHI zooms."""
    rng = random.Random(seed)
    stem = f"{split}_{idx:05d}"
    is_zoom = rng.random() < 0.34
    is_sahi_cut = (not is_zoom) and rng.random() < 0.20

    if split == "test_v5_stress" and rng.random() < 0.40:
        cw, ch = rng.choice([(1440, 1920), (1920, 1440)])
    else:
        cw, ch = (640, 640) if (is_zoom or is_sahi_cut) else rng.choice([(640, 640), (640, 480), (480, 640)])

    canvas, substrate = _make_nonwhite_substrate(cw, ch, rng)
    gt_boxes: list[dict] = []
    distractors: list[dict] = []

    if is_zoom:
        # Large zoomed SAHI close-up: 140-320px CLP icons (fixes >160px starvation!)
        n_icons = rng.choices([1, 2, 3], weights=[0.42, 0.40, 0.18])[0]
        cls_list = rng.choices(list(range(NUM_CLASSES)), weights=CLS_WEIGHTS, k=n_icons)
        sz = rng.randint(145, 295)
        gap = max(6, int(sz * 0.08))
        is_vert = rng.random() < 0.45
        ix0 = rng.randint(10, max(10, cw - (sz if is_vert else n_icons * (sz + gap)) - 10))
        iy0 = rng.randint(10, max(10, ch - (n_icons * (sz + gap) if is_vert else sz) - 10))
        for k, cid in enumerate(cls_list):
            budget = 0.0
            icon = _ICONS[cid].copy()
            if rng.random() < 0.35 and budget + 0.8 <= 3.5:
                icon = make_thin_border_icon_v5(icon, rng)
                budget += 0.8
            ink = rng.choices(["normal", "dark_maroon", "faded_pink", "cmyk_dull_red", "cool_wb_cast"], weights=[0.35, 0.22, 0.18, 0.15, 0.10])[0]
            if ink != "normal" and budget + 1.2 <= 3.5:
                icon = degrade_ink_v5(icon, ink, rng)
                budget += 1.2
            # Continuous roll (cap 45-deg regime at 13%)
            u_r = rng.random()
            if u_r < 0.45:
                ang = rng.uniform(-12, 12)
            elif u_r < 0.75:
                ang = rng.choice([90, 180, 270]) + rng.uniform(-10, 10)
            elif u_r < 0.88 and budget + 1.0 <= 3.5:
                ang = rng.choice([-1, 1]) * rng.uniform(32, 58)
                budget += 1.0
            else:
                ang = rng.uniform(-180, 180)
            icon = rotate_rgba_full(gd.tighten_rgba(icon), ang)
            icon = gd.tighten_rgba(icon)
            icon = gd.resize_icon_to_target(icon, sz, rng)
            if rng.random() < 0.42 and budget + 1.2 <= 3.5:
                icon = apply_scale_coupled_blur(icon, sz, rng, soft_zoom=(rng.random() < 0.55))
                budget += 1.2
            ix = ix0 if is_vert else ix0 + k * (sz + gap)
            iy = iy0 + k * (sz + gap) if is_vert else iy0
            if ix >= cw - 16 or iy >= ch - 16:
                continue
            vis_mask, cbox = gd.alpha_composite(canvas, icon, ix, iy)
            if cbox is not None:
                x0, y0, x1, y1 = cbox
                ys, xs = np.where(vis_mask > 0)
                if len(ys) > 0:
                    bx0, by0, bx1, by1 = x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1
                    vis_frac = (bx1 - bx0) * (by1 - by0) / float(max(1, icon.shape[0] * icon.shape[1]))
                    if vis_frac >= 0.60 and min(bx1 - bx0, by1 - by0) >= 12:
                        mode = "deg45_zone" if (32 <= abs(ang) <= 58) else ("large_zoomed" if max(bx1 - bx0, by1 - by0) >= 160 else ink)
                        gt_boxes.append({"class_id": cid, "label": CLASS_NAMES[cid], "bbox_xyxy": [bx0, by0, bx1, by1], "size_px": max(bx1 - bx0, by1 - by0), "mode": mode, "vis_ratio": round(vis_frac, 3)})
    else:
        # Build flat/textured label card then composite onto substrate with optional micro-table or standard row
        card_w = int(cw * rng.uniform(0.56, 0.86))
        card_h = int(ch * rng.uniform(0.56, 0.86))
        paper = rng.randint(220, 246)
        card = np.full((card_h, card_w, 3), (paper - rng.randint(0, 6), paper - rng.randint(0, 4), paper), dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (card_w - 1, card_h - 1), (105, 108, 112), 2)
        local_gt: list[dict] = []
        local_dist: list[dict] = []

        is_micro = rng.random() < 0.45
        if is_micro:
            rows = rng.randint(4, 6)
            rh = max(24, (card_h - 80) // rows)
            for r in range(rows):
                ry = 28 + r * rh
                cv2.rectangle(card, (8, ry), (card_w - 8, ry + rh), (112, 114, 118), 1)
                cv2.putText(card, rng.choice(["CAS: 124-68-5", "H318 / H410", "Eye Dam. 1", "Water 38%"]), (14, ry + 14), cv2.FONT_HERSHEY_SIMPLEX, max(0.24, card_w / 1000.0), (45, 45, 48), 1, cv2.LINE_AA)
                if r in (1, 3, rows - 1) or rng.random() < 0.45:
                    cid = rng.choices(list(range(NUM_CLASSES)), weights=CLS_WEIGHTS, k=1)[0]
                    icon = make_thin_border_icon_v5(_ICONS[cid], rng) if rng.random() < 0.38 else _ICONS[cid].copy()
                    ink = rng.choices(["normal", "dark_maroon", "faded_pink", "cmyk_dull_red", "cool_wb_cast"], weights=[0.28, 0.24, 0.24, 0.12, 0.12])[0]
                    if ink != "normal":
                        icon = degrade_ink_v5(icon, ink, rng)
                    icon = gd.tighten_rgba(icon)
                    sz_h = rng.randint(14, min(28, max(15, rh - 5)))
                    aspect = rng.uniform(1.18, 1.62) if rng.random() < 0.55 else rng.uniform(0.86, 1.15)
                    sz_w = max(13, int(round(sz_h * aspect)))
                    icon = cv2.resize(icon, (sz_w, sz_h), interpolation=cv2.INTER_AREA)
                    if rng.random() < 0.35:
                        icon = apply_scale_coupled_blur(icon, sz_h, rng, soft_zoom=True)
                    ix = rng.randint(int(card_w * 0.34), max(int(card_w * 0.34), card_w - sz_w - 14))
                    iy = ry + max(2, (rh - sz_h) // 2)
                    _, cbox = gd.alpha_composite(card, icon, ix, iy)
                    if cbox is not None and min(cbox[2] - cbox[0], cbox[3] - cbox[1]) >= 12:
                        local_gt.append({"class_id": cid, "label": CLASS_NAMES[cid], "bbox_xyxy": list(cbox), "size_px": max(sz_w, sz_h), "mode": "micro_table", "vis_ratio": 1.0})
        else:
            n_icons = rng.choices([1, 2, 3, 4], weights=[0.20, 0.38, 0.28, 0.14])[0]
            cls_list = rng.choices(list(range(NUM_CLASSES)), weights=CLS_WEIGHTS, k=n_icons)
            sz = max(26, min(int(card_w * 0.22), int(card_h * 0.26), rng.randint(28, 72)))
            gap = max(3, int(sz * 0.10))
            ix0 = rng.randint(14, max(14, card_w - n_icons * (sz + gap) - 14))
            iy0 = rng.randint(36, max(36, card_h - sz - 64))
            for k, cid in enumerate(cls_list):
                icon = make_thin_border_icon_v5(_ICONS[cid], rng) if rng.random() < 0.38 else _ICONS[cid].copy()
                ink = rng.choices(["normal", "dark_maroon", "faded_pink", "cmyk_dull_red", "cool_wb_cast"], weights=[0.30, 0.26, 0.18, 0.14, 0.12])[0]
                if ink != "normal":
                    icon = degrade_ink_v5(icon, ink, rng)
                icon = gd.tighten_rgba(icon)
                icon = gd.resize_icon_to_target(icon, sz, rng)
                if rng.random() < 0.35:
                    icon = apply_scale_coupled_blur(icon, sz, rng, soft_zoom=(rng.random() < 0.5))
                ix = ix0 + k * (sz + gap)
                if ix + icon.shape[1] >= card_w - 8:
                    continue
                _, cbox = gd.alpha_composite(card, icon, ix, iy0)
                if cbox is not None and min(cbox[2] - cbox[0], cbox[3] - cbox[1]) >= 12:
                    local_gt.append({"class_id": cid, "label": CLASS_NAMES[cid], "bbox_xyxy": list(cbox), "size_px": sz, "mode": ink, "vis_ratio": 1.0})

        if rng.random() < 0.60:
            gd4.draw_eu_compliance_strip(card, 8, card_h - 46, card_w - 16, 38, local_dist, rng)

        # Rotate whole card 0/90/180/270 (48%)
        rot_k = rng.choices([0, 1, 2, 3], weights=[0.52, 0.18, 0.12, 0.18])[0]
        rh0, rw0 = card.shape[:2]
        if rot_k == 1:
            card = cv2.rotate(card, cv2.ROTATE_90_CLOCKWISE)
        elif rot_k == 2:
            card = cv2.rotate(card, cv2.ROTATE_180)
        elif rot_k == 3:
            card = cv2.rotate(card, cv2.ROTATE_90_COUNTERCLOCKWISE)

        def map_box(b: list[int]) -> list[int]:
            x0, y0, x1, y1 = b
            if rot_k == 0:
                return [x0, y0, x1, y1]
            if rot_k == 1:
                return [rh0 - y1, x0, rh0 - y0, x1]
            if rot_k == 2:
                return [rw0 - x1, rh0 - y1, rw0 - x0, rh0 - y0]
            return [y0, rw0 - x1, y1, rw0 - x0]

        ph, pw = card.shape[:2]
        sc = min(1.0, (cw - 12) / float(pw), (ch - 12) / float(ph))
        if sc < 1.0:
            card = cv2.resize(card, (int(pw * sc), int(ph * sc)), interpolation=cv2.INTER_AREA)
            ph, pw = card.shape[:2]
        ox = rng.randint(4, max(4, cw - pw - 4))
        oy = rng.randint(4, max(4, ch - ph - 4))
        canvas[oy : oy + ph, ox : ox + pw] = card

        for g in local_gt:
            bx0, by0, bx1, by1 = [int(round(v * sc)) for v in map_box(g["bbox_xyxy"])]
            bx0, by0, bx1, by1 = max(0, ox + bx0), max(0, oy + by0), min(cw, ox + bx1), min(ch, oy + by1)
            if min(bx1 - bx0, by1 - by0) >= 12:
                mode = "rot90_270" if rot_k in (1, 3) else g["mode"]
                gt_boxes.append({**g, "bbox_xyxy": [bx0, by0, bx1, by1], "mode": mode})
        for d in local_dist:
            bx0, by0, bx1, by1 = [int(round(v * sc)) for v in map_box(d["bbox_xyxy"])]
            bx0, by0, bx1, by1 = max(0, ox + bx0), max(0, oy + by0), min(cw, ox + bx1), min(ch, oy + by1)
            if bx1 > bx0 and by1 > by0:
                distractors.append({"type": d["type"], "bbox_xyxy": [bx0, by0, bx1, by1]})

    # Co-locate 1-2 hard negatives (40% of positive scenes)
    if rng.random() < 0.42:
        for _ in range(rng.randint(1, 2)):
            kind = rng.choice(["blacked_out_red_diamond", "red_flame_prohibition", "red_square_or_inset", "choking_0_3_circle"])
            msz = rng.randint(28, 74)
            if kind == "blacked_out_red_diamond":
                ov = make_blacked_out_red_diamond(msz, rng)
            elif kind == "red_flame_prohibition":
                ov = make_red_flame_prohibition(msz, rng)
            elif kind == "red_square_or_inset":
                ov = make_red_square_or_inset(msz, rng)
            else:
                ov = gd4.make_choking_0_3_circle(max(44, msz), rng)
            ov = gd.resize_icon_to_target(ov, msz, rng)
            tx = rng.randint(6, max(6, cw - ov.shape[1] - 6))
            ty = rng.randint(6, max(6, ch - ov.shape[0] - 6))
            if all(gd.iou_xyxy((tx, ty, tx + ov.shape[1], ty + ov.shape[0]), tuple(g["bbox_xyxy"])) < 0.05 for g in gt_boxes):
                _, cbox = gd.alpha_composite(canvas, ov, tx, ty)
                if cbox is not None:
                    distractors.append({"type": kind, "bbox_xyxy": list(cbox)})

    if is_sahi_cut and gt_boxes:
        canvas, gt_boxes, distractors = extract_sahi_crop_v5(canvas, gt_boxes, distractors, 640, rng, force_edge_cut=True)

    if rng.random() < 0.50:
        canvas = gd4.apply_opp_plastic_sheen(canvas, rng)
    if rng.random() < 0.55:
        canvas = gd2.apply_heavy_camera_noise(canvas, "val", rng)

    return _save_sample(stem, canvas, gt_boxes, distractors, f"real_v5_{substrate}", out_img_dir, out_lbl_dir, rng)


def generate_sds_v5(idx: int, split: str, seed: int, out_img_dir: str, out_lbl_dir: str, is_positive: bool) -> dict:
    """Upgraded SDS/inspection report page (50% full page / 50% native high-DPI 640x640 SAHI crop)."""
    rng = random.Random(seed)
    stem = f"{split}_{idx:05d}"
    use_crop = rng.random() < 0.50
    rec = gd3.generate_sds_page(idx, split, seed, out_img_dir, out_lbl_dir, is_positive=is_positive)
    img_path = Path(out_img_dir) / rec["image"]
    canvas = cv2.imread(str(img_path))
    if canvas is None:
        return rec
    gt_boxes = rec["gt"]
    distractors = rec["distractors"]
    ch, cw = canvas.shape[:2]

    # Dense CTI circular watermarks (fixes v4's GHS06 sub-threshold leaks on CTI pages!)
    if rng.random() < 0.65:
        _draw_cti_watermarks(canvas, rng)

    # Inject v5 missing SDS hard negatives (Sec-14, EU DSD orange square, handwritten red pen, blacked-out)
    n_extra = rng.randint(1, 3) if not is_positive else rng.randint(1, 2)
    for _ in range(n_extra):
        kind = rng.choice(["sec14", "eu_dsd", "red_pen", "blacked_out"])
        if kind == "red_pen":
            draw_handwritten_red_pen(canvas, distractors, rng)
            continue
        msz = max(26, min(68, int(cw * rng.uniform(0.06, 0.12))))
        if kind == "sec14":
            ov, tag = make_sec14_transport_v5(msz, rng)
        elif kind == "eu_dsd":
            ov, tag = make_eu_dsd_orange_square(msz, rng), "eu_dsd_orange_square"
        else:
            ov, tag = make_blacked_out_red_diamond(msz, rng), "blacked_out_red_diamond"
        tx = rng.randint(10, max(10, cw - ov.shape[1] - 10))
        ty = rng.randint(int(ch * 0.12), max(int(ch * 0.12) + 4, ch - ov.shape[0] - 28))
        if all(gd.iou_xyxy((tx, ty, tx + ov.shape[1], ty + ov.shape[0]), tuple(g["bbox_xyxy"])) < 0.05 for g in gt_boxes):
            _, cbox = gd.alpha_composite(canvas, ov, tx, ty)
            if cbox is not None:
                distractors.append({"type": tag, "bbox_xyxy": list(cbox)})

    # 30% deliberate translucent red stamp overlap over positive CLP (15-45% overlap)
    if is_positive and gt_boxes and rng.random() < 0.30:
        g = rng.choice(gt_boxes)
        gx0, gy0, gx1, gy1 = g["bbox_xyxy"]
        ov = canvas.copy()
        sr = max(18, int(max(gx1 - gx0, gy1 - gy0) * rng.uniform(0.7, 1.2)))
        scx = gx1 + rng.randint(-sr // 2, sr // 3)
        scy = gy0 + rng.randint(-sr // 3, sr // 2)
        cv2.circle(ov, (scx, scy), sr, (25, 25, 210), 2, cv2.LINE_AA)
        cv2.addWeighted(ov, rng.uniform(0.25, 0.45), canvas, 1.0 - rng.uniform(0.25, 0.45), 0, canvas)

    canvas = apply_doc_degradation(canvas, rng)
    if use_crop and max(cw, ch) > 660:
        canvas, gt_boxes, distractors = extract_sahi_crop_v5(canvas, gt_boxes, distractors, 640, rng, force_edge_cut=(rng.random() < 0.25))

    return _save_sample(stem, canvas, gt_boxes, distractors, "sds_v5_pos" if is_positive else "sds_v5_neg", out_img_dir, out_lbl_dir, rng)


def generate_hard_empty_v5(idx: int, split: str, seed: int, out_img_dir: str, out_lbl_dir: str) -> dict:
    """Pure-negative 640x640 SAHI empty tile packed with high-value distractors."""
    rng = random.Random(seed)
    stem = f"{split}_{idx:05d}"
    cw, ch = 640, 640
    sub_kind = rng.choice(["cti_table", "tabletop_clutter", "sec14_row", "merchant_insets"])
    distractors: list[dict] = []

    if sub_kind == "cti_table":
        canvas = np.full((ch, cw, 3), rng.randint(242, 253), dtype=np.uint8)
        gd3._draw_table_with_red_x(canvas, 24, 48, cw - 48, rng.randint(220, 360), distractors, rng)
        _draw_cti_watermarks(canvas, rng)
        if rng.random() < 0.50:
            draw_handwritten_red_pen(canvas, distractors, rng)
    elif sub_kind == "sec14_row":
        canvas = np.full((ch, cw, 3), rng.randint(238, 252), dtype=np.uint8)
        for _ in range(rng.randint(3, 6)):
            msz = rng.randint(48, 125)
            kind = rng.choice(["sec14", "eu_dsd", "blacked_out", "mono_pure"])
            if kind == "sec14":
                ov, tag = make_sec14_transport_v5(msz, rng)
            elif kind == "eu_dsd":
                ov, tag = make_eu_dsd_orange_square(msz, rng), "eu_dsd_orange_square"
            elif kind == "blacked_out":
                ov, tag = make_blacked_out_red_diamond(msz, rng), "blacked_out_red_diamond"
            else:
                ov, tag = gd4.make_mono_ghs_pure(_ICONS[rng.randrange(NUM_CLASSES)], rng), "mono_ghs_pure"
            ov = gd.resize_icon_to_target(ov, msz, rng)
            tx = rng.randint(8, max(8, cw - ov.shape[1] - 8))
            ty = rng.randint(8, max(8, ch - ov.shape[0] - 8))
            _, cbox = gd.alpha_composite(canvas, ov, tx, ty)
            if cbox is not None:
                distractors.append({"type": tag, "bbox_xyxy": list(cbox)})
        _draw_cti_watermarks(canvas, rng)
    elif sub_kind == "merchant_insets":
        canvas, _ = _make_nonwhite_substrate(cw, ch, rng)
        for _ in range(rng.randint(2, 5)):
            msz = rng.randint(52, 160)
            ov = make_red_square_or_inset(msz, rng)
            tx = rng.randint(8, max(8, cw - ov.shape[1] - 8))
            ty = rng.randint(8, max(8, ch - ov.shape[0] - 8))
            _, cbox = gd.alpha_composite(canvas, ov, tx, ty)
            if cbox is not None:
                distractors.append({"type": "red_square_or_inset", "bbox_xyxy": list(cbox)})
        canvas = apply_doc_degradation(canvas, rng)
    else:
        canvas, _ = _make_nonwhite_substrate(cw, ch, rng)
        if _CUTOUT_POOL and rng.random() < 0.80:
            for _ in range(rng.randint(1, 2)):
                gd4._draw_colorful_toy_distractor(canvas, distractors, rng)
        for _ in range(rng.randint(1, 2)):
            msz = rng.randint(36, 92)
            ov = make_red_flame_prohibition(msz, rng) if rng.random() < 0.5 else gd4.make_choking_0_3_circle(max(48, msz), rng)
            tag = "red_flame_prohibition" if ov.shape[0] == msz else "choking_0_3_circle"
            ov = gd.resize_icon_to_target(ov, msz, rng)
            tx = rng.randint(8, max(8, cw - ov.shape[1] - 8))
            ty = rng.randint(8, max(8, ch - ov.shape[0] - 8))
            _, cbox = gd.alpha_composite(canvas, ov, tx, ty)
            if cbox is not None:
                distractors.append({"type": tag, "bbox_xyxy": list(cbox)})
        if rng.random() < 0.45:
            canvas = gd4.apply_opp_plastic_sheen(canvas, rng)

    return _save_sample(stem, canvas, [], distractors, f"hard_empty_{sub_kind}", out_img_dir, out_lbl_dir, rng)


def generate_one_v5(args: tuple) -> dict:
    idx, split, bg_path, seed, out_img_dir, out_lbl_dir, domain = args
    if domain == "real_v5":
        return generate_real_v5(idx, split, seed, out_img_dir, out_lbl_dir)
    if domain == "sds_pos":
        return generate_sds_v5(idx, split, seed, out_img_dir, out_lbl_dir, is_positive=True)
    if domain == "sds_neg":
        return generate_sds_v5(idx, split, seed, out_img_dir, out_lbl_dir, is_positive=False)
    if domain == "hard_empty":
        return generate_hard_empty_v5(idx, split, seed, out_img_dir, out_lbl_dir)
    return gd2.generate_one_v2((idx, split, bg_path, seed, out_img_dir, out_lbl_dir))


def save_zoom_showcase_v5(records: list[dict], img_dir: Path, out_path: Path) -> None:
    def crop_ctx(im: np.ndarray, bbox: list[int], pad_ratio: float = 0.28, cell: int = 220) -> np.ndarray:
        h, w = im.shape[:2]
        x0, y0, x1, y1 = bbox
        side = max(36, int(max(x1 - x0, y1 - y0) * (1.0 + 2 * pad_ratio)))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        cx0, cy0 = cx - side // 2, cy - side // 2
        patch = np.full((side, side, 3), 240, dtype=np.uint8)
        sx0, sy0 = max(0, cx0), max(0, cy0)
        sx1, sy1 = min(w, cx0 + side), min(h, cy0 + side)
        if sx1 > sx0 and sy1 > sy0:
            patch[sy0 - cy0 : sy1 - cy0, sx0 - cx0 : sx1 - cx0] = im[sy0:sy1, sx0:sx1]
        return cv2.resize(patch, (cell, cell), interpolation=cv2.INTER_CUBIC)

    pos_items, neg_items = [], []
    seen_p, seen_n = set(), set()
    for rec in records:
        im = None
        for g in rec["gt"]:
            if g["mode"] not in seen_p and len(pos_items) < 8:
                im = cv2.imread(str(img_dir / rec["image"])) if im is None else im
                pos_items.append((crop_ctx(im, g["bbox_xyxy"]), f"{g['label']} {g['mode']}"))
                seen_p.add(g["mode"])
        for d in rec["distractors"]:
            if d["type"] not in seen_n and len(neg_items) < 8:
                im = cv2.imread(str(img_dir / rec["image"])) if im is None else im
                neg_items.append((crop_ctx(im, d["bbox_xyxy"]), f"NEG:{d['type'][:18]}"))
                seen_n.add(d["type"])
        if len(pos_items) >= 8 and len(neg_items) >= 8:
            break

    cell, pad, cols = 220, 12, 4
    rows_data = [
        ("v5 Positives (zoom/45deg/maroon/micro/rot90)", pos_items[:4], (0, 165, 0)),
        ("v5 Hard Negatives (Sec14/DSD/blacked-out/pen)", neg_items[:4], (200, 60, 0)),
        ("v5 More Hard Negatives", neg_items[4:8], (180, 30, 30)),
    ]
    canvas = np.full((len(rows_data) * (30 + cell + 26 + pad) + pad, cols * cell + (cols + 1) * pad, 3), 248, dtype=np.uint8)
    y = pad
    for title, items, col in rows_data:
        cv2.putText(canvas, title, (pad, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)
        y += 30
        for ci, (patch, cap) in enumerate(items):
            x = pad + ci * (cell + pad)
            canvas[y : y + cell, x : x + cell] = patch
            cv2.rectangle(canvas, (x, y), (x + cell, y + cell), col, 2)
            cv2.putText(canvas, cap, (x + 2, y + cell + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 34, 40), 1, cv2.LINE_AA)
        y += cell + 26 + pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bg-dirs", nargs="*", default=None)
    ap.add_argument("--neg-cutout-dirs", nargs="*", default=None)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(55)
    bg_dirs = gd.resolve_bg_dirs(args.bg_dirs)
    bgs = []
    for d in bg_dirs:
        if d.exists():
            bgs.extend(sorted(str(p) for p in d.rglob("*.jpg")))
    if len(bgs) < 100:
        fdir = DET_V5_DIR / "_procedural_bgs"
        fdir.mkdir(parents=True, exist_ok=True)
        bgs = []
        for k in range(30):
            p = fdir / f"bg_{k:02d}.jpg"
            if not p.exists():
                cv2.imwrite(str(p), gd.generate_procedural_bg(9800 + k))
            bgs.append(str(p))
        splits_bgs = {"train": bgs[:20], "val": bgs[20:25], "test_v5_stress": bgs[25:]}
    else:
        rng.shuffle(bgs)
        splits_bgs = {"train": bgs[:1800], "val": bgs[1800:2100], "test_v5_stress": bgs[2100:2400]}

    cutouts = []
    if args.neg_cutout_dirs:
        for cd in args.neg_cutout_dirs:
            cp = Path(cd)
            if cp.exists():
                cutouts.extend(sorted(str(p) for p in cp.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")))
    rng_c = random.Random(55)
    rng_c.shuffle(cutouts)
    n_c = len(cutouts)
    splits_cutouts = {
        "train": cutouts[: int(n_c * 0.8)],
        "val": cutouts[int(n_c * 0.8) : int(n_c * 0.9)],
        "test_v5_stress": cutouts[int(n_c * 0.9) :],
    }

    icon_paths = [str(GHS_DIR / f"{c}.png") for c in CLASS_NAMES]
    workers = min(8, os.cpu_count() or 4)
    print(f"Generating v5 unified dataset with {workers} workers (bgs={len(bgs)}, cutouts={n_c})...")

    split_specs = [
        # (split, n, p_real, p_v2, p_sds_pos, p_sds_neg, p_hard_empty)
        ("train", 2400, 0.35, 0.20, 0.14, 0.16, 0.15),
        ("val", 500, 0.35, 0.20, 0.14, 0.16, 0.15),
        ("test_v5_stress", 240, 0.40, 0.10, 0.18, 0.17, 0.15),
    ]

    for split, n_imgs, p_r, p_v2, p_sp, p_sn, p_he in split_specs:
        out_img = DET_V5_DIR / "images" / split
        out_lbl = DET_V5_DIR / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        pool = splits_bgs[split]
        cpool = splits_cutouts[split]
        base_seed = 500000 * {"train": 1, "val": 2, "test_v5_stress": 3}[split]
        srng = random.Random(base_seed + 77)
        tasks = []
        for i in range(n_imgs):
            u = srng.random()
            if u < p_r:
                dom = "real_v5"
            elif u < p_r + p_v2:
                dom = "v2_noisy"
            elif u < p_r + p_v2 + p_sp:
                dom = "sds_pos"
            elif u < p_r + p_v2 + p_sp + p_sn:
                dom = "sds_neg"
            else:
                dom = "hard_empty"
            tasks.append((i, split, pool[i % len(pool)], base_seed + i, str(out_img), str(out_lbl), dom))

        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker_v5, initargs=(icon_paths, pool, cpool)) as ex:
            records = list(ex.map(generate_one_v5, tasks, chunksize=24))

        cls_cnt = [0] * NUM_CLASSES
        empty_cnt = 0
        large_gt = 0
        for r in records:
            if not r["gt"]:
                empty_cnt += 1
            for g in r["gt"]:
                cls_cnt[g["class_id"]] += 1
                if g["size_px"] >= 160:
                    large_gt += 1
        tot_gt = sum(cls_cnt)
        print(
            f"[{split}] images={len(records)} empty={empty_cnt} ({empty_cnt / len(records):.1%}) "
            f"total_gt={tot_gt} >=160px={large_gt} ({large_gt / max(1, tot_gt):.1%}) cls={cls_cnt}"
        )
        if split == "test_v5_stress":
            meta_path = DET_V5_DIR / "test_v5_stress_meta.json"
            meta_path.write_text(json.dumps(records, indent=2))
            gd.save_preview(records, out_img, PREVIEW_V5_PATH)
            save_zoom_showcase_v5(records, out_img, ZOOM_V5_PATH)
            print(f"Saved {meta_path}, {PREVIEW_V5_PATH}, {ZOOM_V5_PATH}")

    CONFIG_V5_YAML.write_text(
        "path: data/det_v5\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test_v5_stress\n\n"
        "names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
        + "\n"
    )
    print(f"Wrote {CONFIG_V5_YAML} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
