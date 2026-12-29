#!/usr/bin/env python3
"""Generate v4 tri-domain dataset tuned for single-pass 640x640 @ conf>=0.70 real-shot inference.

Domain mix:
- ~50% NEW real_sticker physical real-shot packaging scenes:
    * Dark maroon / faded-pink / cool-blue white-balance printed red borders
    * Thin-border CLP variants (35% morphologically eroded red border)
    * Horizontally squashed / anisotropic diamonds (w/h in [0.75, 1.72])
    * Micro Composition-table inline pictograms (11-26 px) next to CAS/H-code text
    * Full-label 90/180/270-degree rotation (48% of real_sticker scenes)
    * White/silver bubble-mailer dimple texture & glossy wrinkled OPP plastic bags
    * New hard negatives: EN71 0-3 choking red circle, EU compliance B&W icons,
      colorful toy/character cutouts on tabletops, strict achromatic mono_ghs_pure
- ~25% v2 heavy-noise curved-edge / incomplete / merchant scenes
- ~25% v3 SDS / inspection test-report pages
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

GHS_DIR = PROJECT_ROOT / "assets" / "ghs"
DET_V4_DIR = PROJECT_ROOT / "data" / "det_v4"
CONFIG_V4_YAML = PROJECT_ROOT / "configs" / "clp_data_v4.yaml"
PREVIEW_V4_PATH = PROJECT_ROOT / "outputs" / "v4_real_style_preview.jpg"
ZOOM_V4_PATH = PROJECT_ROOT / "outputs" / "v4_real_style_zoom_showcase.jpg"

CLASS_NAMES = [f"GHS0{i}" for i in range(1, 10)]
NUM_CLASSES = 9

_ICONS: list[np.ndarray] = []
_BG_POOL: list[str] = []
_CUTOUT_POOL: list[str] = []


def _init_worker_v4(icon_paths: list[str], bg_pool: list[str], cutout_pool: list[str]) -> None:
    global _ICONS, _BG_POOL, _CUTOUT_POOL
    _ICONS = [gd.load_canonical_icon(Path(p)) for p in icon_paths]
    _BG_POOL = bg_pool
    _CUTOUT_POOL = cutout_pool
    gd2._ICONS = _ICONS
    gd2._BG_POOL = _BG_POOL
    gd3._ICONS = _ICONS
    gd3._BG_POOL = _BG_POOL


def make_thin_border_icon(icon_bgra: np.ndarray, rng: random.Random) -> np.ndarray:
    """Thin the red diamond border by 35-50% to match third-party printed stickers."""
    out = icon_bgra.copy()
    b = out[:, :, 0].astype(np.int16)
    g = out[:, :, 1].astype(np.int16)
    r = out[:, :, 2].astype(np.int16)
    a = out[:, :, 3]
    red_mask = ((a > 40) & (r > 130) & (r - g > 60) & (r - b > 60)).astype(np.uint8) * 255
    k = rng.choice([5, 7, 9])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(red_mask, kernel, iterations=1)
    removed = (red_mask > 0) & (eroded == 0)
    # Replace removed outer/inner red pixels with white inside diamond or transparent outside
    out[removed, 0] = 250
    out[removed, 1] = 250
    out[removed, 2] = 250
    return out


def make_mono_ghs_pure(icon_bgra: np.ndarray, rng: random.Random) -> np.ndarray:
    """Strict pure-achromatic grayscale GHS icon (R == G == B, ZERO red tint)."""
    out = icon_bgra.copy()
    gray = cv2.cvtColor(out[:, :, :3], cv2.COLOR_BGR2GRAY)
    b, g, r = out[:, :, 0].astype(np.int16), out[:, :, 1].astype(np.int16), out[:, :, 2].astype(np.int16)
    red_mask = (r > 130) & (r - g > 60) & (r - b > 60)
    gray[red_mask] = rng.randint(15, 70)
    out[:, :, 0] = gray
    out[:, :, 1] = gray
    out[:, :, 2] = gray
    return out


def degrade_printed_ink(icon_bgra: np.ndarray, mode: str, rng: random.Random) -> np.ndarray:
    """Simulate real-world dark maroon, faded pink, or cool-blue WB printed CLP ink."""
    out = icon_bgra.copy()
    bgr = out[:, :, :3].astype(np.float32)
    if mode == "dark_maroon":
        # Low brightness + moderate saturation (matches dark-lit bubble mailer stickers)
        hsv = cv2.cvtColor(out[:, :, :3], cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= rng.uniform(0.35, 0.70)
        hsv[:, :, 2] *= rng.uniform(0.38, 0.68)
        bgr = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    elif mode == "faded_pink":
        # Lifted blacks + reduced contrast/saturation (matches pale faded ink under OPP bag)
        lift = rng.uniform(32.0, 82.0)
        contrast = rng.uniform(0.45, 0.72)
        bgr = bgr * contrast + lift
        hsv = cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= rng.uniform(0.28, 0.62)
        bgr = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    elif mode == "cool_wb_cast":
        # Cool indoor blue-cast white balance
        bgr[:, :, 0] *= rng.uniform(1.08, 1.24)
        bgr[:, :, 1] *= rng.uniform(0.96, 1.06)
        bgr[:, :, 2] *= rng.uniform(0.84, 0.96)
        hsv = cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= rng.uniform(0.55, 0.85)
        bgr = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    out[:, :, :3] = np.clip(bgr, 0, 255).astype(np.uint8)
    return out


def make_choking_0_3_circle(size: int, rng: random.Random) -> np.ndarray:
    """EN71 0-3 choking hazard red circle with diagonal slash, baby head silhouette, and '0-3'."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    r = size // 2 - max(4, size // 18)
    red = (rng.randint(15, 50), rng.randint(15, 50), rng.randint(180, 240))
    cv2.circle(canvas, (cx, cy), r, (246, 246, 246, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), r, (*red, 255), max(3, size // 12), cv2.LINE_AA)
    # Stylized baby head silhouette
    hx, hy = cx - int(r * 0.25), cy + int(r * 0.06)
    cv2.circle(canvas, (hx, hy), max(4, int(r * 0.30)), (25, 25, 28, 255), -1, cv2.LINE_AA)
    # '0-3' text
    fs = max(0.32, size / 135.0)
    thick = max(2, size // 26)
    cv2.putText(canvas, "0-3", (cx - int(r * 0.08), cy + int(r * 0.24)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 22, 255), thick, cv2.LINE_AA)
    # Diagonal red slash
    d = int(r * 0.70)
    cv2.line(canvas, (cx - d, cy - d), (cx + d, cy + d), (*red, 255), max(3, size // 13), cv2.LINE_AA)
    if rng.random() < 0.55:
        aspect = rng.uniform(1.20, 1.68)
        nw = max(14, int(round(size * aspect)))
        canvas = cv2.resize(canvas, (nw, size), interpolation=cv2.INTER_AREA)
    return canvas


def draw_eu_compliance_strip(canvas: np.ndarray, x0: int, y0: int, w: int, h: int, distractors: list[dict], rng: random.Random) -> None:
    """Draw B&W EU compliance marks (FR Triman, CE, recycling bin, yellow WARNING triangle) + optional 0-3 circle."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (242, 242, 240), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (160, 160, 164), 1)
    cx = x0 + 8
    cy = y0 + h // 2
    # Triman/CE black text
    cv2.putText(canvas, "FR  CE", (cx, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, max(0.28, h / 82.0), (25, 25, 28), max(1, h // 26), cv2.LINE_AA)
    cx += max(36, int(w * 0.34))
    # 0-3 red circle (~65% of strips)
    if rng.random() < 0.65 and cx + 28 < x0 + w:
        sz = max(18, min(int(h * 0.78), 44))
        ov = make_choking_0_3_circle(max(48, sz * 2), rng)
        ov = gd.resize_icon_to_target(ov, sz, rng)
        _, cbox = gd.alpha_composite(canvas, ov, cx, y0 + (h - ov.shape[0]) // 2)
        if cbox is not None:
            distractors.append({"type": "choking_0_3_circle", "bbox_xyxy": list(cbox)})
        cx += ov.shape[1] + 8
    # Yellow warning triangle
    if cx + 28 < x0 + w:
        ts = max(16, min(int(h * 0.68), 34))
        pts = np.array([[cx + ts // 2, cy - ts // 2], [cx + ts, cy + ts // 2], [cx, cy + ts // 2]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, pts, (30, 215, 245), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, (25, 25, 25), 1, cv2.LINE_AA)


def make_tabletop_carrier_bg(cw: int, ch: int, rng: random.Random) -> tuple[np.ndarray, str]:
    """Create wood-grain desk, gray bench, blue plastic bin, or bubble-mailer packaging background."""
    kind = rng.choice(["wood", "gray_desk", "white_bubble", "silver_bubble", "blue_bin"])
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    if kind == "wood":
        base = np.array([rng.randint(85, 130), rng.randint(120, 165), rng.randint(155, 200)], dtype=np.float32)
        grain = np.sin(yy * rng.uniform(0.06, 0.14) + np.sin(xx * 0.015) * 4.0) * 14.0
        canvas = np.clip(base[None, None, :] + grain[:, :, None], 0, 255).astype(np.uint8)
    elif kind == "gray_desk":
        g = rng.randint(165, 215)
        canvas = np.full((ch, cw, 3), (g, g - 2, g - 4), dtype=np.uint8)
    elif kind == "blue_bin":
        canvas = np.full((ch, cw, 3), (rng.randint(165, 205), rng.randint(110, 145), rng.randint(45, 78)), dtype=np.uint8)
    elif kind == "silver_bubble":
        g = rng.randint(165, 205)
        canvas = np.full((ch, cw, 3), (g, g + 2, g + 3), dtype=np.uint8)
        step = max(16, cw // 28)
        r = max(5, step // 2 - 2)
        for by in range(step // 2, ch, step):
            for bx in range(step // 2, cw, step):
                cv2.circle(canvas, (bx, by), r, (min(255, g + 18), min(255, g + 18), min(255, g + 18)), -1, cv2.LINE_AA)
                cv2.circle(canvas, (bx + 1, by + 1), r, (max(0, g - 22), max(0, g - 22), max(0, g - 22)), 1, cv2.LINE_AA)
    else:
        g = rng.randint(228, 246)
        canvas = np.full((ch, cw, 3), (g, g, g), dtype=np.uint8)
        step = max(18, cw // 26)
        r = max(5, step // 2 - 2)
        for by in range(step // 2, ch, step):
            for bx in range(step // 2, cw, step):
                cv2.circle(canvas, (bx, by), r, (max(0, g - 16), max(0, g - 16), max(0, g - 16)), 1, cv2.LINE_AA)
    return canvas, kind


def apply_opp_plastic_sheen(canvas: np.ndarray, rng: random.Random) -> np.ndarray:
    """Subtle wrinkled glossy OPP plastic bag diagonal highlight streaks."""
    h, w = canvas.shape[:2]
    sheen = np.zeros((h, w), dtype=np.float32)
    for _ in range(rng.randint(2, 5)):
        x0 = rng.randint(0, w - 1)
        y0 = rng.randint(0, h - 1)
        x1 = max(0, min(w - 1, x0 + rng.randint(-w // 2, w // 2)))
        y1 = max(0, min(h - 1, y0 + rng.randint(-h // 2, h // 2)))
        cv2.line(sheen, (x0, y0), (x1, y1), rng.uniform(0.35, 0.90), rng.randint(4, 16))
    sheen = cv2.GaussianBlur(sheen, (0, 0), rng.uniform(3.0, 9.0))
    out = canvas.astype(np.float32) + sheen[:, :, None] * rng.uniform(32.0, 68.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _draw_colorful_toy_distractor(canvas: np.ndarray, distractors: list[dict], rng: random.Random) -> None:
    """Paste a colorful cutout or procedural glossy cartoon-eye toy onto tabletop (pure negative)."""
    h, w = canvas.shape[:2]
    sz = max(72, min(int(min(h, w) * rng.uniform(0.18, 0.34)), 220))
    if _CUTOUT_POOL and rng.random() < 0.72:
        p = rng.choice(_CUTOUT_POOL)
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im is not None:
            if im.shape[2] == 3:
                im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
            im = gd.resize_icon_to_target(im, sz, rng)
            x = rng.randint(8, max(8, w - im.shape[1] - 8))
            y = rng.randint(8, max(8, h - im.shape[0] - 8))
            _, cbox = gd.alpha_composite(canvas, im, x, y)
            if cbox is not None:
                distractors.append({"type": "colorful_toy_cutout", "bbox_xyxy": list(cbox)})
            return
    # Procedural glossy cartoon face/eyes patch
    cx = rng.randint(sz // 2 + 12, max(sz // 2 + 12, w - sz // 2 - 12))
    cy = rng.randint(sz // 2 + 12, max(sz // 2 + 12, h - sz // 2 - 12))
    cv2.circle(canvas, (cx, cy), sz // 2, (205, 222, 245), -1, cv2.LINE_AA)
    for ex in (-sz // 5, sz // 5):
        cv2.circle(canvas, (cx + ex, cy + sz // 10), max(4, sz // 10), (160, 175, 235), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx + ex, cy), max(5, sz // 7), (250, 250, 252), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx + ex, cy), max(3, sz // 10), (195, 95, 35), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx + ex - 1, cy - 2), max(1, sz // 24), (255, 255, 255), -1, cv2.LINE_AA)
    distractors.append({"type": "colorful_toy_cutout", "bbox_xyxy": [cx - sz // 2, cy - sz // 2, cx + sz // 2, cy + sz // 2]})


def generate_real_sticker_scene(idx: int, split: str, seed: int, out_img_dir: str, out_lbl_dir: str) -> dict:
    """Generate a physical real-shot packaging sticker / micro Composition-table / bubble-mailer photo."""
    rng = random.Random(seed)
    if split == "test_real_style" and rng.random() < 0.45:
        cw, ch = rng.choice([(1440, 1920), (1920, 1440)])
    else:
        cw, ch = rng.choice([(640, 640), (640, 480), (480, 640), (720, 540), (540, 720)])
    canvas, carrier = make_tabletop_carrier_bg(cw, ch, rng)

    is_pure_neg = rng.random() < 0.14
    card_w = int(cw * rng.uniform(0.46, 0.78))
    card_h = int(ch * rng.uniform(0.48, 0.80))
    # Build label card in its own local canvas so we can rotate the ENTIRE label 90/180/270 deg cleanly!
    paper = rng.randint(222, 246)
    card = np.full((card_h, card_w, 3), (paper - rng.randint(0, 5), paper - rng.randint(0, 3), paper), dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (card_w - 1, card_h - 1), (110, 112, 116), 2)

    local_gt: list[dict] = []
    local_dist: list[dict] = []

    # Header & compliance text lines
    cv2.putText(card, rng.choice(["Composition:", "Hazards identification:", "Product Name: Cleaner"]), (10, 22), cv2.FONT_HERSHEY_SIMPLEX, max(0.32, card_w / 760.0), (30, 30, 34), 1, cv2.LINE_AA)
    cv2.line(card, (8, 30), (card_w - 8, 30), (95, 95, 100), 1)
    y_cur = 38

    if is_pure_neg:
        for li in range(8):
            ly = y_cur + li * max(12, card_h // 16)
            if ly < card_h - 62:
                cv2.line(card, (10, ly), (card_w - rng.randint(20, 90), ly), (65, 68, 72), 1)
        if rng.random() < 0.50:
            ov = make_mono_ghs_pure(_ICONS[rng.randrange(NUM_CLASSES)], rng)
            ov = gd.resize_icon_to_target(gd.tighten_rgba(ov), rng.randint(22, 42), rng)
            _, cbox = gd.alpha_composite(card, ov, rng.randint(14, max(14, card_w - ov.shape[1] - 14)), rng.randint(36, max(36, card_h - 80)))
            if cbox is not None:
                local_dist.append({"type": "mono_ghs_pure", "bbox_xyxy": list(cbox)})
        draw_eu_compliance_strip(card, 8, card_h - 50, card_w - 16, 42, local_dist, rng)
    else:
        sub_style = rng.choices(
            ["micro_table", "standard_sticker", "dark_maroon_row", "sahi_zoomed_closeup"],
            weights=[0.30, 0.22, 0.18, 0.30],
        )[0]
        if sub_style == "sahi_zoomed_closeup":
            # Zoomed-in SAHI 640x640 tile containing LARGE 75-230px CLP pictograms!
            n_icons = rng.choices([1, 2, 3], weights=[0.32, 0.44, 0.24])[0]
            cls_list = rng.choices(list(range(NUM_CLASSES)), weights=[1.2, 1.1, 1.0, 1.0, 1.5, 1.0, 1.4, 1.1, 1.3], k=n_icons)
            sz = max(76, min(225, int(min(card_w, card_h) * rng.uniform(0.28, 0.56))))
            gap = max(4, int(sz * 0.08))
            is_vert = rng.random() < 0.45
            ix0 = rng.randint(6, max(6, card_w - (sz if is_vert else n_icons * (sz + gap)) - 6))
            iy0 = rng.randint(28, max(28, card_h - (n_icons * (sz + gap) if is_vert else sz) - 6))
            for k, cid in enumerate(cls_list):
                is_thin = rng.random() < 0.40
                icon = make_thin_border_icon(_ICONS[cid], rng) if is_thin else _ICONS[cid].copy()
                ink_mode = rng.choices(["normal", "dark_maroon", "faded_pink", "cool_wb_cast"], weights=[0.38, 0.24, 0.20, 0.18])[0]
                if ink_mode != "normal":
                    icon = degrade_printed_ink(icon, ink_mode, rng)
                icon = gd.tighten_rgba(icon)
                aspect = rng.uniform(0.86, 1.25)
                sz_w = max(56, min(240, int(round(sz * aspect))))
                icon = cv2.resize(icon, (sz_w, sz), interpolation=cv2.INTER_AREA)
                ix = ix0 if is_vert else ix0 + k * (sz_w + gap)
                iy = iy0 + k * (sz + gap) if is_vert else iy0
                if ix >= card_w - 20 or iy >= card_h - 20:
                    continue
                _, cbox = gd.alpha_composite(card, icon, ix, iy)
                if cbox is not None:
                    bw_c, bh_c = cbox[2] - cbox[0], cbox[3] - cbox[1]
                    if bw_c * bh_c >= 0.60 * (sz_w * sz):
                        local_gt.append({"class_id": cid, "bbox_xyxy": list(cbox), "mode": "large_zoomed", "ink": ink_mode, "thin": is_thin, "micro": False})
            if rng.random() < 0.35:
                draw_eu_compliance_strip(card, 8, max(36, card_h - 46), card_w - 16, 38, local_dist, rng)
        elif sub_style == "micro_table":
            # Dense Composition table with 12-26px micro inline CLP icons & horizontal squashing!
            rows = rng.randint(4, 6)
            rh = max(24, (card_h - 94) // rows)
            for r in range(rows):
                ry = y_cur + r * rh
                cv2.rectangle(card, (8, ry), (card_w - 8, ry + rh), (110, 112, 116), 1)
                cv2.putText(card, rng.choice(["CAS: 124-68-5", "H318 / H410", "Eye Dam. 1", "Water 38%"]), (14, ry + 14), cv2.FONT_HERSHEY_SIMPLEX, max(0.24, card_w / 1050.0), (45, 45, 48), 1, cv2.LINE_AA)
                if r in (1, 3, rows - 1) or rng.random() < 0.45:
                    cid = rng.choices(list(range(NUM_CLASSES)), weights=[1.2, 1.0, 1.0, 1.0, 1.4, 1.0, 1.4, 1.2, 1.4], k=1)[0]
                    is_thin = rng.random() < 0.40
                    icon = make_thin_border_icon(_ICONS[cid], rng) if is_thin else _ICONS[cid].copy()
                    ink_mode = rng.choices(["normal", "dark_maroon", "faded_pink", "cool_wb_cast"], weights=[0.28, 0.24, 0.28, 0.20])[0]
                    if ink_mode != "normal":
                        icon = degrade_printed_ink(icon, ink_mode, rng)
                    icon = gd.tighten_rgba(icon)
                    sz_h = rng.randint(13, min(26, max(14, rh - 6)))
                    aspect = rng.uniform(1.18, 1.68) if rng.random() < 0.65 else rng.uniform(0.82, 1.15)
                    sz_w = max(12, int(round(sz_h * aspect)))
                    icon = cv2.resize(icon, (sz_w, sz_h), interpolation=cv2.INTER_AREA)
                    ix = rng.randint(int(card_w * 0.34), max(int(card_w * 0.34), card_w - sz_w - 16))
                    iy = ry + max(2, (rh - sz_h) // 2)
                    vis_mask, cbox = gd.alpha_composite(card, icon, ix, iy)
                    if cbox is not None and min(sz_w, sz_h) >= 11:
                        mode_tag = "squashed_aspect" if aspect >= 1.22 else (ink_mode if ink_mode != "normal" else "micro_table")
                        local_gt.append({"class_id": cid, "bbox_xyxy": list(cbox), "mode": mode_tag, "ink": ink_mode, "thin": is_thin, "micro": True})
            draw_eu_compliance_strip(card, 8, card_h - 48, card_w - 16, 40, local_dist, rng)
        else:
            # Standard or dark-maroon bubble-mailer pictogram row (22-56 px)
            n_icons = rng.choices([1, 2, 3, 4], weights=[0.18, 0.38, 0.30, 0.14])[0]
            cls_list = rng.choices(list(range(NUM_CLASSES)), weights=[1.2, 1.1, 1.0, 1.0, 1.5, 1.0, 1.4, 1.1, 1.3], k=n_icons)
            sz = max(22, min(int(card_w * 0.20), int(card_h * 0.24), rng.randint(24, 56)))
            gap = max(2, int(sz * 0.10))
            ix0 = rng.randint(16, max(16, card_w - n_icons * (sz + gap) - 16))
            iy0 = rng.randint(44, max(44, card_h - sz - 68))
            is_maroon_style = sub_style == "dark_maroon_row"
            for k, cid in enumerate(cls_list):
                is_thin = rng.random() < 0.40
                icon = make_thin_border_icon(_ICONS[cid], rng) if is_thin else _ICONS[cid].copy()
                ink_mode = "dark_maroon" if is_maroon_style else rng.choices(["normal", "faded_pink", "cool_wb_cast", "dark_maroon"], weights=[0.40, 0.22, 0.18, 0.20])[0]
                if ink_mode != "normal":
                    icon = degrade_printed_ink(icon, ink_mode, rng)
                icon = gd.tighten_rgba(icon)
                aspect = rng.uniform(1.20, 1.62) if rng.random() < 0.30 else rng.uniform(0.88, 1.14)
                sz_w = max(14, int(round(sz * aspect)))
                icon = cv2.resize(icon, (sz_w, sz), interpolation=cv2.INTER_AREA)
                ix = ix0 + k * (sz_w + gap)
                if ix + sz_w >= card_w - 8:
                    continue
                _, cbox = gd.alpha_composite(card, icon, ix, iy0)
                if cbox is not None:
                    mode_tag = "dark_maroon" if ink_mode == "dark_maroon" else ("thin_border" if is_thin else ("squashed_aspect" if aspect >= 1.22 else "standard"))
                    local_gt.append({"class_id": cid, "bbox_xyxy": list(cbox), "mode": mode_tag, "ink": ink_mode, "thin": is_thin, "micro": False})
            # Surround with small P/H text lines
            for li in range(3):
                ly = iy0 + sz + 12 + li * 10
                if ly < card_h - 54:
                    cv2.line(card, (12, ly), (card_w - 20, ly), (55, 58, 62), 1)
            if rng.random() < 0.65:
                draw_eu_compliance_strip(card, 8, card_h - 46, card_w - 16, 38, local_dist, rng)

    # Rotate ENTIRE label card by 90 / 180 / 270 on 48% of scenes!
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

    # Paste rotated card onto tabletop carrier
    ph, pw = card.shape[:2]
    if pw > cw - 8 or ph > ch - 8:
        sc = min((cw - 12) / float(pw), (ch - 12) / float(ph))
        card = cv2.resize(card, (int(pw * sc), int(ph * sc)), interpolation=cv2.INTER_AREA)
    else:
        sc = 1.0
    ph, pw = card.shape[:2]
    ox = rng.randint(4, max(4, cw - pw - 4))
    oy = rng.randint(4, max(4, ch - ph - 4))
    canvas[oy : oy + ph, ox : ox + pw] = card

    gt_boxes = []
    for g in local_gt:
        bx0, by0, bx1, by1 = [int(round(v * sc)) for v in map_box(g["bbox_xyxy"])]
        bx0, by0, bx1, by1 = max(0, ox + bx0), max(0, oy + by0), min(cw, ox + bx1), min(ch, oy + by1)
        bw, bh = bx1 - bx0, by1 - by0
        if min(bw, bh) >= 10:
            tag = "rot90_270" if rot_k in (1, 3) else ("micro_table" if g["micro"] else g["mode"])
            gt_boxes.append({
                "class_id": g["class_id"],
                "label": CLASS_NAMES[g["class_id"]],
                "bbox_xyxy": [bx0, by0, bx1, by1],
                "size_px": max(bw, bh),
                "mode": tag,
                "vis_ratio": 1.0,
            })

    distractors = []
    for d in local_dist:
        bx0, by0, bx1, by1 = [int(round(v * sc)) for v in map_box(d["bbox_xyxy"])]
        bx0, by0, bx1, by1 = max(0, ox + bx0), max(0, oy + by0), min(cw, ox + bx1), min(ch, oy + by1)
        if bx1 > bx0 and by1 > by0:
            distractors.append({"type": d["type"], "bbox_xyxy": [bx0, by0, bx1, by1]})

    # On pure negatives (or occasionally next to stickers), add colorful toy cutout!
    if is_pure_neg and rng.random() < 0.72:
        _draw_colorful_toy_distractor(canvas, distractors, rng)

    # Apply glossy OPP plastic sheen & mild real camera noise
    if rng.random() < 0.55:
        canvas = apply_opp_plastic_sheen(canvas, rng)
    if rng.random() < 0.65:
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
        "scene": f"real_sticker_{carrier}",
        "gt": gt_boxes,
        "distractors": distractors,
    }


def generate_one_v4(args: tuple) -> dict:
    idx, split, bg_path, seed, out_img_dir, out_lbl_dir, domain = args
    if domain == "real_sticker":
        return generate_real_sticker_scene(idx, split, seed, out_img_dir, out_lbl_dir)
    if domain == "sds_pos":
        return gd3.generate_sds_page(idx, split, seed, out_img_dir, out_lbl_dir, is_positive=True)
    if domain == "sds_neg":
        return gd3.generate_sds_page(idx, split, seed, out_img_dir, out_lbl_dir, is_positive=False)
    return gd2.generate_one_v2((idx, split, bg_path, seed, out_img_dir, out_lbl_dir))


def save_zoom_showcase_v4(records: list[dict], img_dir: Path, out_path: Path) -> None:
    def crop_ctx(im: np.ndarray, bbox: list[int], pad_ratio: float = 0.30, cell: int = 220) -> np.ndarray:
        h, w = im.shape[:2]
        x0, y0, x1, y1 = bbox
        side = max(34, int(max(x1 - x0, y1 - y0) * (1.0 + 2 * pad_ratio)))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        cx0, cy0 = cx - side // 2, cy - side // 2
        cx1, cy1 = cx0 + side, cy0 + side
        patch = np.full((side, side, 3), 240, dtype=np.uint8)
        sx0, sy0 = max(0, cx0), max(0, cy0)
        sx1, sy1 = min(w, cx1), min(h, cy1)
        if sx1 > sx0 and sy1 > sy0:
            patch[sy0 - cy0 : sy1 - cy0, sx0 - cx0 : sx1 - cx0] = im[sy0:sy1, sx0:sx1]
        return cv2.resize(patch, (cell, cell), interpolation=cv2.INTER_CUBIC)

    pos_tags = ["dark_maroon", "micro_table", "rot90_270", "squashed_aspect"]
    pos_by: dict[str, tuple[np.ndarray, str]] = {}
    neg_tags = ["choking_0_3_circle", "colorful_toy_cutout", "mono_ghs_pure"]
    neg_items: list[tuple[np.ndarray, str]] = []
    more_pos: list[tuple[np.ndarray, str]] = []

    for rec in records:
        im = None
        for g in rec["gt"]:
            m = g["mode"]
            if m in pos_tags and m not in pos_by:
                if im is None:
                    im = cv2.imread(str(img_dir / rec["image"]))
                pos_by[m] = (crop_ctx(im, g["bbox_xyxy"]), f"{g['label']} {m}")
            elif len(more_pos) < 4:
                if im is None:
                    im = cv2.imread(str(img_dir / rec["image"]))
                more_pos.append((crop_ctx(im, g["bbox_xyxy"]), f"{g['label']} {g['size_px']}px"))
        for d in rec["distractors"]:
            if d["type"] in neg_tags and len(neg_items) < 4:
                if im is None:
                    im = cv2.imread(str(img_dir / rec["image"]))
                neg_items.append((crop_ctx(im, d["bbox_xyxy"]), f"NEG: {d['type']}"))
        if len(pos_by) >= 4 and len(more_pos) >= 4 and len(neg_items) >= 4:
            break

    rows = [
        ("v4 Real-Shot Modes (maroon/micro/rot90/squash)", [pos_by[k] for k in pos_tags if k in pos_by], (0, 165, 0)),
        ("v4 Extra Positives (tiny/thin/curved)", more_pos, (0, 140, 255)),
        ("v4 Real-Shot Hard Negatives (0-3/toy/mono)", neg_items, (200, 60, 0)),
    ]
    cell, pad, lbl_h, hdr_h, cols = 220, 14, 26, 30, 4
    canvas = np.full((len(rows) * (hdr_h + cell + lbl_h + pad) + pad, cols * cell + (cols + 1) * pad, 3), 248, dtype=np.uint8)
    y = pad
    for title, items, col in rows:
        cv2.putText(canvas, title, (pad, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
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
    ap.add_argument("--bg-dirs", nargs="*", default=None)
    ap.add_argument("--neg-cutout-dirs", nargs="*", default=None)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(42)
    bg_dirs = gd.resolve_bg_dirs(args.bg_dirs)
    bgs = []
    for d in bg_dirs:
        if d.exists():
            bgs.extend(sorted(str(p) for p in d.glob("*.jpg")))
    if len(bgs) < 100:
        fdir = DET_V4_DIR / "_procedural_bgs"
        fdir.mkdir(parents=True, exist_ok=True)
        bgs = []
        for k in range(30):
            p = fdir / f"bg_{k:02d}.jpg"
            if not p.exists():
                cv2.imwrite(str(p), gd.generate_procedural_bg(9500 + k))
            bgs.append(str(p))
        splits_bgs = {"train": bgs[:20], "val": bgs[20:25], "test_real_style": bgs[25:]}
    else:
        rng.shuffle(bgs)
        splits_bgs = {"train": bgs[:1200], "val": bgs[1200:1350], "test_real_style": bgs[1350:]}

    cutouts = []
    if args.neg_cutout_dirs:
        for cd in args.neg_cutout_dirs:
            cp = Path(cd)
            if cp.exists():
                cutouts.extend(sorted(str(p) for p in cp.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")))
    rng_c = random.Random(42)
    rng_c.shuffle(cutouts)
    n_c = len(cutouts)
    splits_cutouts = {
        "train": cutouts[: int(n_c * 0.8)],
        "val": cutouts[int(n_c * 0.8) : int(n_c * 0.9)],
        "test_real_style": cutouts[int(n_c * 0.9) :],
    }

    icon_paths = [str(GHS_DIR / f"{c}.png") for c in CLASS_NAMES]
    workers = min(8, os.cpu_count() or 4)
    print(f"Generating v4 tri-domain dataset with {workers} workers (cutouts={n_c})...")

    split_specs = [
        ("train", 2200, 0.50, 0.25, 0.12, 0.13),  # 50% real_sticker, 25% v2, 12% sds_pos, 13% sds_neg
        ("val", 500, 0.50, 0.25, 0.12, 0.13),
        ("test_real_style", 240, 1.00, 0.0, 0.0, 0.0),
    ]

    for split, n_imgs, p_rs, p_v2, p_sp, p_sn in split_specs:
        out_img = DET_V4_DIR / "images" / split
        out_lbl = DET_V4_DIR / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        pool = splits_bgs[split]
        cpool = splits_cutouts[split]
        base_seed = 400000 * {"train": 1, "val": 2, "test_real_style": 3}[split]
        srng = random.Random(base_seed + 99)
        tasks = []
        for i in range(n_imgs):
            u = srng.random()
            if u < p_rs:
                dom = "real_sticker"
            elif u < p_rs + p_v2:
                dom = "v2_noisy"
            elif u < p_rs + p_v2 + p_sp:
                dom = "sds_pos"
            else:
                dom = "sds_neg"
            tasks.append((i, split, pool[i % len(pool)], base_seed + i, str(out_img), str(out_lbl), dom))

        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker_v4, initargs=(icon_paths, pool, cpool)) as ex:
            records = list(ex.map(generate_one_v4, tasks, chunksize=24))

        cls_cnt = [0] * NUM_CLASSES
        mode_cnt: dict[str, int] = {}
        dist_cnt: dict[str, int] = {}
        for r in records:
            for g in r["gt"]:
                cls_cnt[g["class_id"]] += 1
                mode_cnt[g["mode"]] = mode_cnt.get(g["mode"], 0) + 1
            for d in r["distractors"]:
                dist_cnt[d["type"]] = dist_cnt.get(d["type"], 0) + 1
        print(f"[{split}] images={len(records)} total_gt={sum(cls_cnt)} cls={cls_cnt}")
        print(f"   modes={mode_cnt}")
        print(f"   distractors={dist_cnt}")
        if split == "test_real_style":
            meta_path = DET_V4_DIR / "test_real_style_meta.json"
            meta_path.write_text(json.dumps(records, indent=2))
            gd.save_preview(records, out_img, PREVIEW_V4_PATH)
            save_zoom_showcase_v4(records, out_img, ZOOM_V4_PATH)
            print(f"Saved {meta_path}, {PREVIEW_V4_PATH}, {ZOOM_V4_PATH}")

    CONFIG_V4_YAML.write_text(
        "path: data/det_v4\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test_real_style\n\n"
        "names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
        + "\n"
    )
    print(f"Wrote {CONFIG_V4_YAML} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
