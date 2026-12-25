#!/usr/bin/env python3
"""Generate single-stage CLP (GHS01-09) red-diamond detection dataset.

Includes:
- Standard & tiny pictograms (18-140 px) on real commodity backgrounds
- Curved bottle-edge 3D cylindrical limb projections (strong foreshortening & arc curvature)
- Incomplete / partially occluded / truncated pictograms (visible_ratio >= 0.55)
- Tall merchant detail-page images (val & test_hard) for SAHI tiling evaluation
- Mandatory red-diamond-only hard negatives (unlabeled in Stage 1):
    1. mono_ghs (black/dark-gray GHS01-09)
    2. nonred_diamond (yellow/green/blue/orange ADR/GHS diamonds)
    3. empty_red_diamond (blank red diamond or non-GHS X/text)
    4. red_triangle_or_badge (red warning triangle, prohibition circle, promo pill/rect)
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GHS_DIR = PROJECT_ROOT / "assets" / "ghs"
DET_DIR = PROJECT_ROOT / "data" / "det"
CONFIG_YAML = PROJECT_ROOT / "configs" / "clp_data.yaml"
PREVIEW_PATH = PROJECT_ROOT / "outputs" / "dataset_preview.jpg"

def resolve_bg_dirs(cli_dirs: list[str] | None = None) -> list[Path]:
    if cli_dirs:
        return [Path(d) for d in cli_dirs]
    env_dirs = os.environ.get("CLP_BG_DIRS", "").strip()
    if env_dirs:
        return [Path(d) for d in env_dirs.split(os.pathsep) if d.strip()]
    return [PROJECT_ROOT / "backgrounds"]


def generate_procedural_bg(seed: int, size: tuple[int, int] = (960, 960)) -> np.ndarray:
    """Create a realistic textured fallback background when no external background pool is provided."""
    rng = np.random.default_rng(seed)
    h, w = size
    base = rng.integers(190, 245, size=(1, 1, 3), dtype=np.int16)
    canvas = np.broadcast_to(base, (h, w, 3)).copy().astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.0 + ((xx / max(1, w) - 0.5) * rng.uniform(-0.22, 0.22) + (yy / max(1, h) - 0.5) * rng.uniform(-0.22, 0.22))
    canvas *= grad[:, :, None]
    canvas += rng.normal(0.0, rng.uniform(3.0, 9.0), (h, w, 3)).astype(np.float32)
    return np.clip(canvas, 0, 255).astype(np.uint8)


BG_DIRS: list[Path] = resolve_bg_dirs()

CLASS_NAMES = [f"GHS0{i}" for i in range(1, 10)]
NUM_CLASSES = 9

# Worker-global icon cache
_ICONS: list[np.ndarray] = []


def load_canonical_icon(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert im is not None and im.shape[2] == 4, f"Invalid RGBA icon: {path}"
    alpha = im[:, :, 3]
    ys, xs = np.where(alpha > 20)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = im[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    side = max(h, w)
    sq = np.zeros((side, side, 4), dtype=np.uint8)
    oy = (side - h) // 2
    ox = (side - w) // 2
    sq[oy : oy + h, ox : ox + w] = crop
    return cv2.resize(sq, (320, 320), interpolation=cv2.INTER_AREA)


def _init_worker(icon_paths: list[str]) -> None:
    global _ICONS
    _ICONS = [load_canonical_icon(Path(p)) for p in icon_paths]


def make_mono_ghs(icon_bgra: np.ndarray, rng: random.Random) -> np.ndarray:
    """Convert official GHS icon to monochrome black/gray border (no red)."""
    out = icon_bgra.copy()
    gray = cv2.cvtColor(out[:, :, :3], cv2.COLOR_BGR2GRAY)
    # Darken red border pixels slightly so it looks printed in black/charcoal ink
    b, g, r = out[:, :, 0].astype(np.int16), out[:, :, 1].astype(np.int16), out[:, :, 2].astype(np.int16)
    red_mask = (r > 130) & (r - g > 60) & (r - b > 60)
    ink = rng.randint(15, 75)
    gray[red_mask] = ink
    tint = rng.randint(-8, 8)
    g16 = gray.astype(np.int16)
    out[:, :, 0] = np.clip(g16 + tint, 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(g16, 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(g16 - tint, 0, 255).astype(np.uint8)
    return out


def make_nonred_diamond(size: int, rng: random.Random) -> np.ndarray:
    """Create yellow/green/blue/orange ADR or non-red GHS diamond."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    pad = max(4, size // 18)
    pts = np.array([[cx, pad], [size - pad, cy], [cx, size - pad], [pad, cy]], dtype=np.int32)
    palette = [
        ((0, 165, 255), (0, 200, 255)),   # orange (BGR)
        ((30, 190, 240), (20, 220, 255)), # yellow
        ((40, 150, 40), (60, 175, 60)),   # green
        ((200, 90, 20), (220, 110, 30)),  # blue
    ]
    border_col, fill_col = rng.choice(palette)
    use_solid = rng.random() < 0.55
    if use_solid:
        cv2.fillConvexPoly(canvas, pts, (*fill_col, 255), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, (20, 20, 20, 255), thickness=max(2, size // 24), lineType=cv2.LINE_AA)
    else:
        cv2.fillConvexPoly(canvas, pts, (245, 245, 245, 255), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, (*border_col, 255), thickness=max(3, size // 12), lineType=cv2.LINE_AA)
    txt = rng.choice(["2", "3", "4", "8", "9", "!", "UP", "OK", "CE"])
    scale = size / 110.0 * (0.9 if len(txt) == 1 else 0.58)
    thick = max(2, int(size / 28))
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.putText(canvas, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20, 255), thick, cv2.LINE_AA)
    return canvas


def make_empty_red_diamond(size: int, rng: random.Random) -> np.ndarray:
    """Create blank red diamond frame or red diamond with simple non-GHS mark."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    pad = max(4, size // 18)
    pts = np.array([[cx, pad], [size - pad, cy], [cx, size - pad], [pad, cy]], dtype=np.int32)
    red_bgr = (rng.randint(10, 45), rng.randint(10, 45), rng.randint(195, 245))
    cv2.fillConvexPoly(canvas, pts, (248, 248, 248, 255), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, (*red_bgr, 255), thickness=max(3, size // 11), lineType=cv2.LINE_AA)
    mode = rng.choice(["empty", "empty", "x", "text"])
    if mode == "x":
        m = size // 4
        cv2.line(canvas, (cx - m, cy - m), (cx + m, cy + m), (25, 25, 25, 255), max(2, size // 28), cv2.LINE_AA)
        cv2.line(canvas, (cx - m, cy + m), (cx + m, cy - m), (25, 25, 25, 255), max(2, size // 28), cv2.LINE_AA)
    elif mode == "text":
        txt = rng.choice(["NEW", "HOT", "NO", "18+"])
        scale = size / 180.0
        thick = max(1, int(size / 42))
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(canvas, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25, 255), thick, cv2.LINE_AA)
    return canvas


def make_red_triangle_or_badge(size: int, rng: random.Random) -> np.ndarray:
    """Create red warning triangle, prohibition circle, or red promo pill/rect."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    red_bgr = (rng.randint(10, 45), rng.randint(10, 45), rng.randint(190, 245))
    mode = rng.choice(["triangle", "circle", "rect"])
    if mode == "triangle":
        pad = max(4, size // 16)
        pts = np.array([[size // 2, pad], [size - pad, size - pad], [pad, size - pad]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, pts, (248, 248, 248, 255), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, (*red_bgr, 255), thickness=max(3, size // 11), lineType=cv2.LINE_AA)
        scale = size / 100.0
        thick = max(2, int(size / 26))
        (tw, th), _ = cv2.getTextSize("!", cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(canvas, "!", (size // 2 - tw // 2, int(size * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20, 255), thick, cv2.LINE_AA)
    elif mode == "circle":
        cx, cy = size // 2, size // 2
        r = size // 2 - max(4, size // 16)
        cv2.circle(canvas, (cx, cy), r, (248, 248, 248, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), r, (*red_bgr, 255), max(3, size // 11), cv2.LINE_AA)
        d = int(r * 0.68)
        cv2.line(canvas, (cx - d, cy - d), (cx + d, cy + d), (*red_bgr, 255), max(3, size // 12), cv2.LINE_AA)
    else:
        y0, y1 = int(size * 0.24), int(size * 0.76)
        x0, x1 = int(size * 0.06), int(size * 0.94)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (*red_bgr, 255), -1)
        txt = rng.choice(["SALE", "NEW", "-50%", "HOT", "TOP"])
        scale = size / 150.0
        thick = max(1, int(size / 36))
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(canvas, txt, (size // 2 - tw // 2, size // 2 + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (250, 250, 250, 255), thick, cv2.LINE_AA)
    return canvas


def apply_cylindrical_limb_warp(icon: np.ndarray, rng: random.Random, strong: bool = True) -> np.ndarray:
    """3D cylindrical surface projection simulating bottle curvature / edge foreshortening."""
    h, w = icon.shape[:2]
    # Add margin so curved edges don't clip prematurely
    pad = int(max(h, w) * 0.18)
    src = cv2.copyMakeBorder(icon, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    sh, sw = src.shape[:2]
    cx, cy = sw / 2.0, sh / 2.0

    # Azimuthal viewing angle on cylinder (radians)
    if strong:
        side = rng.choice([-1.0, 1.0])
        theta0 = side * math.radians(rng.uniform(38.0, 66.0))
        arc_half = math.radians(rng.uniform(22.0, 38.0))
        curve_y = rng.uniform(0.08, 0.20) * rng.choice([-1.0, 1.0])
    else:
        theta0 = math.radians(rng.uniform(-22.0, 22.0))
        arc_half = math.radians(rng.uniform(16.0, 26.0))
        curve_y = rng.uniform(-0.08, 0.08)

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    nx = (xx - cx) / (sw * 0.42)
    ny = (yy - cy) / (sh * 0.42)

    # Project cylinder surface into screen coordinates
    theta_min = max(-1.52, theta0 - arc_half)
    theta_max = min(1.52, theta0 + arc_half)
    u_min, u_max = math.sin(theta_min), math.sin(theta_max)
    u_span = max(0.22, u_max - u_min)

    u = (nx + 1.0) * 0.5 * u_span + u_min
    valid = (u >= -0.995) & (u <= 0.995)
    u_clip = np.clip(u, -0.995, 0.995)
    theta = np.arcsin(u_clip)
    z = np.cos(theta)  # depth toward camera

    # Map back to source icon coordinates
    src_nx = (theta - theta0) / max(0.15, arc_half)
    # Slight vertical arc & perspective scaling near cylinder limb
    src_ny = ny / (0.88 + 0.14 * z) - curve_y * (nx ** 2)

    map_x = (src_nx * (w * 0.48) + cx).astype(np.float32)
    map_y = (src_ny * (h * 0.48) + cy).astype(np.float32)
    warped = cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    warped[~valid, 3] = 0

    # Cylindrical limb darkening + subtle specular rim highlight
    shade = np.clip(0.55 + 0.50 * z, 0.42, 1.05).astype(np.float32)
    rgb = warped[:, :, :3].astype(np.float32) * shade[:, :, None]
    if strong and rng.random() < 0.65:
        glare_pos = rng.uniform(0.2, 0.85)
        glare = np.exp(-((theta - (theta0 + (glare_pos - 0.5) * arc_half * 1.4)) ** 2) / 0.03) * rng.uniform(35, 95)
        rgb += glare[:, :, None]
    warped[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return warped


def apply_perspective_and_rotation(icon: np.ndarray, rng: random.Random, allow_large_rot: bool = True) -> np.ndarray:
    h, w = icon.shape[:2]
    pad = int(max(h, w) * 0.28)
    src = cv2.copyMakeBorder(icon, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    sh, sw = src.shape[:2]
    cx, cy = sw / 2.0, sh / 2.0

    # Rotation
    if allow_large_rot and rng.random() < 0.16:
        angle = rng.choice([90, -90, 180]) + rng.uniform(-18, 18)
    else:
        angle = rng.uniform(-24, 24)
    M_rot = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot = cv2.warpAffine(src, M_rot, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    # Mild perspective tilt
    if rng.random() < 0.7:
        j = min(sw, sh) * rng.uniform(0.02, 0.11)
        src_pts = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
        dst_pts = np.float32(
            [
                [rng.uniform(0, j), rng.uniform(0, j)],
                [sw - rng.uniform(0, j), rng.uniform(0, j)],
                [sw - rng.uniform(0, j), sh - rng.uniform(0, j)],
                [rng.uniform(0, j), sh - rng.uniform(0, j)],
            ]
        )
        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        rot = cv2.warpPerspective(rot, H, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return rot


def tighten_rgba(im: np.ndarray) -> np.ndarray:
    ys, xs = np.where(im[:, :, 3] > 20)
    if len(ys) == 0:
        return im
    return im[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def resize_icon_to_target(im: np.ndarray, target_size: int, rng: random.Random) -> np.ndarray:
    h, w = im.shape[:2]
    scale = target_size / float(max(h, w))
    nw = max(12, int(round(w * scale)))
    nh = max(12, int(round(h * scale)))
    out = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    # Occasional low-res degradation (simulate tiny camera/thumbnail blur)
    if target_size >= 30 and rng.random() < 0.25:
        tiny = max(14, int(max(nw, nh) * rng.uniform(0.45, 0.72)))
        tw = max(10, int(round(nw * tiny / max(nw, nh))))
        th = max(10, int(round(nh * tiny / max(nw, nh))))
        tmp = cv2.resize(out, (tw, th), interpolation=cv2.INTER_AREA)
        out = cv2.resize(tmp, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out


def alpha_composite(canvas: np.ndarray, overlay: np.ndarray, x: int, y: int) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Composite overlay RGBA onto canvas BGR; return visible clipped box (x0, y0, x1, y1)."""
    ch, cw = canvas.shape[:2]
    oh, ow = overlay.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(cw, x + ow), min(ch, y + oh)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0), dtype=np.uint8), None
    ov_crop = overlay[y0 - y : y1 - y, x0 - x : x1 - x]
    a = ov_crop[:, :, 3:4].astype(np.float32) / 255.0
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    blended = ov_crop[:, :, :3].astype(np.float32) * a + roi * (1.0 - a)
    canvas[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    vis_mask = (ov_crop[:, :, 3] > 40).astype(np.uint8)
    return vis_mask, (x0, y0, x1, y1)


def apply_partial_occlusion(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, vis_mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """Draw realistic occluder (sticker/tape/glare/bottle edge) over 15-35% of the icon and update visible mask."""
    h, w = y1 - y0, x1 - x0
    if h < 14 or w < 14:
        return vis_mask
    mode = rng.choice(["strip", "corner", "glare", "sticker"])
    occ = np.zeros((h, w), dtype=np.uint8)
    if mode == "strip":
        if rng.random() < 0.5:
            frac = rng.uniform(0.18, 0.34)
            tw = max(3, int(w * frac))
            sx = 0 if rng.random() < 0.5 else w - tw
            occ[:, sx : sx + tw] = 255
        else:
            frac = rng.uniform(0.18, 0.34)
            th = max(3, int(h * frac))
            sy = 0 if rng.random() < 0.5 else h - th
            occ[sy : sy + th, :] = 255
        col = rng.choice([(242, 240, 236), (225, 225, 228), (60, 62, 68), (185, 195, 210)])
        canvas[y0:y1, x0:x1][occ > 0] = col
    elif mode == "corner":
        cx = int(w * rng.uniform(0.55, 0.72)) if rng.random() < 0.5 else int(w * rng.uniform(0.28, 0.45))
        cy = int(h * rng.uniform(0.55, 0.72)) if rng.random() < 0.5 else int(h * rng.uniform(0.28, 0.45))
        r = max(5, int(min(w, h) * rng.uniform(0.32, 0.46)))
        cv2.circle(occ, (cx, cy), r, 255, -1)
        col = rng.choice([(135, 165, 210), (160, 185, 225), (240, 240, 240), (45, 45, 48)])
        roi = canvas[y0:y1, x0:x1].astype(np.float32)
        m = (occ > 0)[:, :, None]
        canvas[y0:y1, x0:x1] = np.where(m, np.array(col, dtype=np.float32), roi).astype(np.uint8)
    elif mode == "sticker":
        # Small rectangular barcode/price-tag edge overlapping one side
        sw = max(4, int(w * rng.uniform(0.22, 0.36)))
        sh = max(6, int(h * rng.uniform(0.55, 0.90)))
        sx = 0 if rng.random() < 0.5 else w - sw
        sy = rng.randint(0, max(0, h - sh))
        occ[sy : sy + sh, sx : sx + sw] = 255
        roi = canvas[y0:y1, x0:x1]
        col = rng.choice([(245, 243, 238), (220, 242, 250), (235, 235, 235)])
        roi[sy : sy + sh, sx : sx + sw] = col
    else:
        # Specular glare blowout patch
        gx = int(w * rng.uniform(0.2, 0.8))
        gy = int(h * rng.uniform(0.2, 0.8))
        rx = max(4, int(w * rng.uniform(0.25, 0.42)))
        ry = max(4, int(h * rng.uniform(0.20, 0.36)))
        cv2.ellipse(occ, (gx, gy), (rx, ry), rng.uniform(0, 180), 0, 360, 255, -1)
        gblur = cv2.GaussianBlur(occ.astype(np.float32) / 255.0, (0, 0), max(1.5, min(w, h) * 0.08))
        roi = canvas[y0:y1, x0:x1].astype(np.float32)
        roi = roi * (1.0 - 0.88 * gblur[:, :, None]) + 252.0 * (0.88 * gblur[:, :, None])
        canvas[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
        occ = (gblur > 0.55).astype(np.uint8) * 255

    new_mask = vis_mask.copy()
    new_mask[occ > 0] = 0
    return new_mask


def draw_label_panel(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, rng: random.Random) -> None:
    """Draw a synthetic chemical label card with text lines & signal word."""
    base_col = rng.choice([(248, 248, 246), (242, 240, 234), (235, 242, 246), (250, 244, 230)])
    cv2.rectangle(canvas, (x0, y0), (x1, y1), base_col, -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (185, 185, 185), max(1, (x1 - x0) // 220))
    pw, ph = x1 - x0, y1 - y0
    if pw > 120 and ph > 80:
        sig = rng.choice(["DANGER", "WARNING", "CLP / GHS"])
        cv2.putText(canvas, sig, (x0 + 12, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, min(0.75, pw / 340.0), (20, 20, 20), 2, cv2.LINE_AA)
        for i in range(rng.randint(2, 5)):
            ly = y0 + 40 + i * 11
            if ly >= y1 - 12:
                break
            lw = int(pw * rng.uniform(0.35, 0.82))
            cv2.line(canvas, (x0 + 12, ly), (x0 + 12 + lw, ly), (120, 120, 125), 2)


def draw_merchant_decor(canvas: np.ndarray, rng: random.Random) -> None:
    """Add subtle e-commerce banners / price tags (no false red diamonds)."""
    h, w = canvas.shape[:2]
    if rng.random() < 0.7:
        bh = rng.randint(42, 86)
        col = rng.choice([(35, 42, 55), (24, 98, 175), (42, 130, 88), (225, 228, 232)])
        cv2.rectangle(canvas, (0, 0), (w, bh), col, -1)
        fg = (245, 245, 245) if sum(col) < 400 else (30, 34, 40)
        cv2.putText(canvas, rng.choice(["PRODUCT DETAIL", "SAFETY INFO", "SPECIFICATION", "OFFICIAL STORE"]), (18, bh - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.85, fg, 2, cv2.LINE_AA)
    if rng.random() < 0.55:
        pw, ph = rng.randint(120, 220), rng.randint(46, 72)
        px = rng.randint(12, max(12, w - pw - 12))
        py = rng.randint(12, max(12, h - ph - 12))
        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (245, 245, 245), -1)
        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (200, 200, 205), 2)
        cv2.putText(canvas, rng.choice(["EUR 19.90", "500 mL", "250g", "PRO GRADE"]), (px + 14, py + ph - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 30), 2, cv2.LINE_AA)


def make_background(bg_path: str, split: str, rng: random.Random) -> tuple[np.ndarray, str]:
    im = cv2.imread(bg_path)
    if im is None:
        im = np.full((960, 960, 3), 235, dtype=np.uint8)
    h, w = im.shape[:2]

    # Scene type selection
    p = rng.random()
    is_tall = split in ("val", "test_hard") and rng.random() < 0.14
    if is_tall:
        tw = 800
        th = rng.randint(1750, 2200)
        canvas = np.full((th, tw, 3), rng.randint(235, 250), dtype=np.uint8)
        # Paste 2-3 resized real product images vertically like a merchant detail page
        y_cur = 80
        while y_cur < th - 360:
            sub_h = rng.randint(420, 680)
            sub = cv2.resize(im, (tw - 60, min(sub_h, th - y_cur - 60)), interpolation=cv2.INTER_AREA)
            canvas[y_cur : y_cur + sub.shape[0], 30 : 30 + sub.shape[1]] = sub
            y_cur += sub.shape[0] + rng.randint(80, 160)
        draw_merchant_decor(canvas, rng)
        return canvas, "tall_merchant"

    if p < 0.50:
        scene = "real_shot"
        target_long = rng.randint(840, 1340)
    elif p < 0.85:
        scene = "merchant"
        target_long = rng.randint(860, 1280)
    else:
        scene = "pure_neg"
        target_long = rng.randint(820, 1280)

    scale = target_long / float(max(h, w))
    nw, nh = max(640, int(w * scale)), max(640, int(h * scale))
    canvas = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    if scene == "merchant":
        draw_merchant_decor(canvas, rng)
    return canvas, scene


def iou_xyxy(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(max(1, aa + ab - inter))


def generate_one(args: tuple) -> dict:
    idx, split, bg_path, seed, out_img_dir, out_lbl_dir = args
    rng = random.Random(seed)
    canvas, scene = make_background(bg_path, split, rng)
    ch, cw = canvas.shape[:2]

    occupied: list[tuple[int, int, int, int]] = []
    gt_boxes: list[dict] = []
    distractors: list[dict] = []

    def sample_size() -> int:
        r = rng.random()
        if r < 0.35:
            return rng.randint(20, 36)  # tiny
        if r < 0.75:
            return rng.randint(37, 72)  # small
        return rng.randint(73, 136)     # medium

    def place_icon(
        cls_id: int,
        mode: str,
        x_hint: int | None = None,
        y_hint: int | None = None,
        size_hint: int | None = None,
        is_distractor: bool = False,
        dist_type: str = "",
    ) -> bool:
        target_sz = size_hint if size_hint is not None else sample_size()
        if is_distractor:
            if dist_type == "mono_ghs":
                base = make_mono_ghs(_ICONS[rng.randrange(NUM_CLASSES)], rng)
            elif dist_type == "nonred_diamond":
                base = make_nonred_diamond(240, rng)
            elif dist_type == "empty_red_diamond":
                base = make_empty_red_diamond(240, rng)
            else:
                base = make_red_triangle_or_badge(240, rng)
            warped = apply_perspective_and_rotation(base, rng, allow_large_rot=(dist_type == "mono_ghs"))
        else:
            base = _ICONS[cls_id].copy()
            if mode == "curved_edge":
                warped = apply_cylindrical_limb_warp(base, rng, strong=True)
                warped = apply_perspective_and_rotation(warped, rng, allow_large_rot=False)
            else:
                if rng.random() < 0.25:
                    base = apply_cylindrical_limb_warp(base, rng, strong=False)
                warped = apply_perspective_and_rotation(base, rng, allow_large_rot=True)

        warped = tighten_rgba(warped)
        icon = resize_icon_to_target(warped, target_sz, rng)
        oh, ow = icon.shape[:2]
        full_area = int(np.sum(icon[:, :, 3] > 40))
        if full_area < 40:
            return False

        # Choose placement position
        x, y = 0, 0
        placed = False
        if not is_distractor and mode == "incomplete" and x_hint is None and rng.random() < 0.45:
            # Image-border truncation (15-35% cut off)
            edge = rng.choice(["left", "right", "top", "bottom"])
            frac = rng.uniform(0.16, 0.34)
            if edge == "left":
                x = -int(ow * frac)
                y = rng.randint(20, max(20, ch - oh - 20))
            elif edge == "right":
                x = cw - int(ow * (1.0 - frac))
                y = rng.randint(20, max(20, ch - oh - 20))
            elif edge == "top":
                x = rng.randint(20, max(20, cw - ow - 20))
                y = -int(oh * frac)
            else:
                x = rng.randint(20, max(20, cw - ow - 20))
                y = ch - int(oh * (1.0 - frac))
            cand = (max(0, x), max(0, y), min(cw, x + ow), min(ch, y + oh))
            if all(iou_xyxy(cand, o) < 0.05 for o in occupied):
                placed = True
        elif x_hint is not None and y_hint is not None:
            x, y = x_hint, y_hint
            cand = (max(0, x), max(0, y), min(cw, x + ow), min(ch, y + oh))
            if all(iou_xyxy(cand, o) < 0.05 for o in occupied):
                placed = True
        else:
            for _ in range(18):
                tx = rng.randint(8, max(8, cw - ow - 8))
                ty = rng.randint(8, max(8, ch - oh - 8))
                cand = (tx, ty, tx + ow, ty + oh)
                if all(iou_xyxy(cand, o) < 0.05 for o in occupied):
                    x, y = tx, ty
                    placed = True
                    break

        if not placed:
            return False

        # Composite onto a temporary copy first so we can verify visible_ratio >= 0.55
        backup = canvas[max(0, y) : min(ch, y + oh), max(0, x) : min(cw, x + ow)].copy()
        vis_mask, clip_box = alpha_composite(canvas, icon, x, y)
        if clip_box is None:
            return False
        x0, y0, x1, y1 = clip_box

        if not is_distractor and mode == "incomplete" and x >= 0 and y >= 0 and x + ow <= cw and y + oh <= ch:
            vis_mask = apply_partial_occlusion(canvas, x0, y0, x1, y1, vis_mask, rng)

        vis_area = int(np.sum(vis_mask > 0))
        vis_ratio = vis_area / float(max(1, full_area))
        ys, xs = np.where(vis_mask > 0)
        if len(ys) == 0:
            canvas[y0:y1, x0:x1] = backup
            return False
        bx0, by0 = x0 + int(xs.min()), y0 + int(ys.min())
        bx1, by1 = x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1
        bw, bh = bx1 - bx0, by1 - by0

        if not is_distractor:
            # Verify visible red border pixels remain and box meets minimum size
            roi = canvas[by0:by1, bx0:bx1]
            red_px = int(np.sum((roi[:, :, 2] > 140) & (roi[:, :, 2].astype(np.int16) - roi[:, :, 1].astype(np.int16) > 50)))
            if vis_ratio < 0.55 or min(bw, bh) < 14 or red_px < 12:
                canvas[y0:y1, x0:x1] = backup
                return False
            occupied.append((bx0, by0, bx1, by1))
            gt_boxes.append(
                {
                    "class_id": cls_id,
                    "label": CLASS_NAMES[cls_id],
                    "bbox_xyxy": [bx0, by0, bx1, by1],
                    "size_px": max(bw, bh),
                    "mode": mode,
                    "vis_ratio": round(vis_ratio, 3),
                }
            )
            return True
        else:
            occupied.append((bx0, by0, bx1, by1))
            distractors.append({"type": dist_type, "bbox_xyxy": [bx0, by0, bx1, by1]})
            return True

    # Place positive CLP pictograms
    if scene != "pure_neg":
        n_icons = rng.choices([1, 2, 3, 4, 5], weights=[0.22, 0.30, 0.25, 0.15, 0.08])[0]
        # Class-balanced base selection + frequent GHS02+GHS03 confusion pairs
        start_cls = idx % NUM_CLASSES
        cls_list = [(start_cls + k) % NUM_CLASSES for k in range(n_icons)]
        rng.shuffle(cls_list)
        if n_icons >= 2 and rng.random() < 0.26:
            cls_list[0], cls_list[1] = 1, 2  # GHS02 + GHS03 adjacent

        # Optionally draw a label panel with row/2x2 layout
        use_panel = scene in ("real_shot", "tall_merchant") and n_icons >= 2 and rng.random() < 0.45
        if use_panel:
            sz = sample_size()
            gap = max(4, int(sz * 0.12))
            cols = min(n_icons, 3 if n_icons != 4 else 2)
            rows = math.ceil(n_icons / cols)
            pw = cols * (sz + gap) + 40
            ph = rows * (sz + gap) + 84
            if pw < cw - 40 and ph < ch - 40:
                px0 = rng.randint(20, cw - pw - 20)
                py0 = rng.randint(20, ch - ph - 20)
                draw_label_panel(canvas, px0, py0, px0 + pw, py0 + ph, rng)
                for k, cid in enumerate(cls_list):
                    r_i, c_i = divmod(k, cols)
                    ix = px0 + 20 + c_i * (sz + gap)
                    iy = py0 + 62 + r_i * (sz + gap)
                    m_r = rng.random()
                    mode = "curved_edge" if m_r < 0.24 else ("incomplete" if m_r < 0.44 else "standard")
                    place_icon(cid, mode, x_hint=ix, y_hint=iy, size_hint=sz)
            else:
                use_panel = False

        if not use_panel:
            for cid in cls_list:
                m_r = rng.random()
                mode = "curved_edge" if m_r < 0.26 else ("incomplete" if m_r < 0.48 else "standard")
                place_icon(cid, mode)

    # Inject mandatory hard negatives (always for pure_neg, ~55% for positive images)
    dist_types = ["mono_ghs", "nonred_diamond", "empty_red_diamond", "red_triangle_or_badge"]
    if scene == "pure_neg":
        n_dist = rng.randint(2, 5)
    elif rng.random() < 0.55:
        n_dist = rng.randint(1, 3)
    else:
        n_dist = 0
    for k in range(n_dist):
        dt = dist_types[(idx + k) % len(dist_types)] if scene == "pure_neg" else rng.choice(dist_types)
        place_icon(0, "standard", is_distractor=True, dist_type=dt)

    # Subtle global photo degradations (keep red unmistakably red!)
    if rng.random() < 0.35:
        # Slight brightness/contrast shift
        alpha_c = rng.uniform(0.84, 1.16)
        beta_c = rng.uniform(-16, 16)
        canvas = np.clip(canvas.astype(np.float32) * alpha_c + beta_c, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        canvas = cv2.GaussianBlur(canvas, (3, 3), rng.uniform(0.4, 0.9))

    # Save JPEG with realistic compression
    stem = f"{split}_{idx:05d}"
    img_path = Path(out_img_dir) / f"{stem}.jpg"
    lbl_path = Path(out_lbl_dir) / f"{stem}.txt"
    q = rng.randint(55, 95)
    cv2.imwrite(str(img_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, q])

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
        "scene": scene,
        "gt": gt_boxes,
        "distractors": distractors,
    }


def save_preview(records: list[dict], img_dir: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Pick diverse examples: curved_edge, incomplete, tall/standard, pure_neg
    picks = []
    for pred in [
        lambda r: any(g["mode"] == "curved_edge" for g in r["gt"]),
        lambda r: any(g["mode"] == "incomplete" for g in r["gt"]),
        lambda r: len(r["gt"]) >= 3 and len(r["distractors"]) >= 1,
        lambda r: r["scene"] == "pure_neg" and len(r["distractors"]) >= 2,
        lambda r: r["scene"] == "tall_merchant" and len(r["gt"]) >= 1,
    ]:
        for r in records:
            if r not in picks and pred(r):
                picks.append(r)
                if len(picks) >= 9:
                    break
    for r in records:
        if len(picks) >= 9:
            break
        if r not in picks:
            picks.append(r)

    cell = 420
    grid = np.full((3 * cell, 3 * cell, 3), 240, dtype=np.uint8)
    for i, rec in enumerate(picks[:9]):
        im = cv2.imread(str(img_dir / rec["image"]))
        for g in rec["gt"]:
            x0, y0, x1, y1 = g["bbox_xyxy"]
            col = (0, 200, 0) if g["mode"] == "standard" else ((0, 165, 255) if g["mode"] == "curved_edge" else (255, 0, 255))
            cv2.rectangle(im, (x0, y0), (x1, y1), col, 2)
            cv2.putText(im, f"{g['label']}:{g['mode'][0]}", (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        for d in rec["distractors"]:
            x0, y0, x1, y1 = d["bbox_xyxy"]
            cv2.rectangle(im, (x0, y0), (x1, y1), (220, 80, 0), 2)
            cv2.putText(im, f"NEG:{d['type'][:4]}", (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 80, 0), 1, cv2.LINE_AA)
        h, w = im.shape[:2]
        sc = (cell - 8) / float(max(h, w))
        sub = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        r_i, c_i = divmod(i, 3)
        oy = r_i * cell + (cell - sub.shape[0]) // 2
        ox = c_i * cell + (cell - sub.shape[1]) // 2
        grid[oy : oy + sub.shape[0], ox : ox + sub.shape[1]] = sub
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> None:
    t0 = time.time()
    rng = random.Random(42)
    bgs = []
    for d in BG_DIRS:
        if d.exists():
            bgs.extend(sorted(str(p) for p in d.glob("*.jpg")))
    assert len(bgs) >= 1400, f"Expected >= 1400 background JPGs, found {len(bgs)}"
    rng.shuffle(bgs)

    splits_bgs = {
        "train": bgs[:1200],
        "val": bgs[1200:1350],
        "test_hard": bgs[1350:],
    }
    split_counts = {
        "train": 3500,
        "val": 500,
        "test_hard": 360,
    }

    icon_paths = [str(GHS_DIR / f"{c}.png") for c in CLASS_NAMES]
    for p in icon_paths:
        assert Path(p).exists(), f"Missing GHS icon: {p}"

    workers = min(8, os.cpu_count() or 4)
    print(f"Generating single-stage dataset with {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(icon_paths,)) as ex:
        for split, n_imgs in split_counts.items():
            out_img = DET_DIR / "images" / split
            out_lbl = DET_DIR / "labels" / split
            out_img.mkdir(parents=True, exist_ok=True)
            out_lbl.mkdir(parents=True, exist_ok=True)
            pool = splits_bgs[split]
            tasks = [
                (i, split, pool[i % len(pool)], 100000 * {"train": 1, "val": 2, "test_hard": 3}[split] + i, str(out_img), str(out_lbl))
                for i in range(n_imgs)
            ]
            records = list(ex.map(generate_one, tasks, chunksize=32))
            cls_cnt = [0] * NUM_CLASSES
            mode_cnt = {"standard": 0, "curved_edge": 0, "incomplete": 0}
            dist_cnt = {}
            for r in records:
                for g in r["gt"]:
                    cls_cnt[g["class_id"]] += 1
                    mode_cnt[g["mode"]] = mode_cnt.get(g["mode"], 0) + 1
                for d in r["distractors"]:
                    dist_cnt[d["type"]] = dist_cnt.get(d["type"], 0) + 1
            print(f"[{split}] images={len(records)} total_gt={sum(cls_cnt)} cls={cls_cnt} modes={mode_cnt} distractors={dist_cnt}")
            if split == "test_hard":
                meta_path = DET_DIR / "test_hard_meta.json"
                meta_path.write_text(json.dumps(records, indent=2))
                save_preview(records, out_img, PREVIEW_PATH)
                print(f"Saved {meta_path} and {PREVIEW_PATH}")

    yaml_text = (
        f"path: {DET_DIR}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test_hard\n\n"
        "names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
        + "\n"
    )
    CONFIG_YAML.write_text(yaml_text)
    print(f"Wrote {CONFIG_YAML} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
