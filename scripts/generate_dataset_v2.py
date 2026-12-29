#!/usr/bin/env python3
"""Generate v2 heavy-noise cluttered CLP (GHS01-09) red-diamond detection dataset.

Upgrades over v1 (preserving identical background file split so zero leakage across v1/v2):
- 5 environment archetypes:
    1. cluttered_photo: multi-background shelf/table collage + uneven shadows
    2. colored_packaging: matte/glossy colored & red-accented chemical labels with H/P codes & barcodes
    3. real_shot_product: real product photo with natural noise
    4. merchant_clutter: e-commerce banners, promo pills, diagonal semi-transparent watermarks, tall SAHI pages
    5. pure_neg_noisy: pure hard-negative cluttered scenes
- Flexible-pouch 2D sinusoidal wrinkle warp on ~20% of real-shot icons
- Upweighted GHS01 / GHS05 / GHS09 (~1.35x) + frequent GHS02+GHS03 confusion pairs
- Upgraded empty_red_diamond distractors (blank, smudged, X, ?, text, blotch, curved)
- Heavy camera/compression noise suite:
    ISO Gaussian + Poisson noise, YCrCb chroma noise, directional motion blur,
    uneven shadow/flash/vignette lighting, mild WB shift, 1px chromatic aberration,
    dust/speckles, scratches, and low-quality / double JPEG compression (Q=28..80)
"""

from __future__ import annotations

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

GHS_DIR = PROJECT_ROOT / "assets" / "ghs"
DET_V2_DIR = PROJECT_ROOT / "data" / "det_v2"
CONFIG_V2_YAML = PROJECT_ROOT / "configs" / "clp_data_v2.yaml"
PREVIEW_V2_PATH = PROJECT_ROOT / "outputs" / "v2_dataset_preview.jpg"
ZOOM_V2_PATH = PROJECT_ROOT / "outputs" / "v2_sample_zoom_showcase.jpg"

CLASS_NAMES = [f"GHS0{i}" for i in range(1, 10)]
NUM_CLASSES = 9

# Worker globals
_ICONS: list[np.ndarray] = []
_BG_POOL: list[str] = []


def _init_worker_v2(icon_paths: list[str], bg_pool: list[str]) -> None:
    global _ICONS, _BG_POOL
    _ICONS = [gd.load_canonical_icon(Path(p)) for p in icon_paths]
    _BG_POOL = bg_pool


def apply_pouch_wrinkle(icon: np.ndarray, rng: random.Random) -> np.ndarray:
    """Gentle 2D sinusoidal mesh warp simulating flexible pouch / bottle label wrinkles."""
    h, w = icon.shape[:2]
    pad = int(max(h, w) * 0.10)
    src = cv2.copyMakeBorder(icon, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    sh, sw = src.shape[:2]
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    amp_x = rng.uniform(1.8, 5.0) * (sw / 320.0)
    amp_y = rng.uniform(1.5, 4.2) * (sh / 320.0)
    fx = rng.uniform(0.018, 0.042)
    fy = rng.uniform(0.018, 0.042)
    px = rng.uniform(0, 6.28)
    py = rng.uniform(0, 6.28)
    map_x = xx + amp_x * np.sin(yy * fy + py)
    map_y = yy + amp_y * np.cos(xx * fx + px)
    return cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def make_empty_red_diamond_v2(size: int, rng: random.Random) -> np.ndarray:
    """Upgraded hard-negative red diamonds: blank, smudged, X, ?, text, non-GHS blotch, optional curved."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    pad = max(4, size // 18)
    pts = np.array([[cx, pad], [size - pad, cy], [cx, size - pad], [pad, cy]], dtype=np.int32)
    red_bgr = (rng.randint(10, 48), rng.randint(10, 48), rng.randint(190, 245))
    bg_val = rng.randint(232, 252)
    cv2.fillConvexPoly(canvas, pts, (bg_val, bg_val, bg_val, 255), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, (*red_bgr, 255), thickness=max(3, size // rng.randint(9, 13)), lineType=cv2.LINE_AA)

    mode = rng.choices(
        ["empty", "smudge", "x", "qmark", "text", "blotch", "double_border"],
        weights=[0.24, 0.18, 0.14, 0.10, 0.14, 0.12, 0.08],
    )[0]
    if mode == "smudge":
        for _ in range(rng.randint(2, 5)):
            sx = cx + rng.randint(-size // 5, size // 5)
            sy = cy + rng.randint(-size // 5, size // 5)
            r = rng.randint(size // 18, size // 9)
            g = rng.randint(140, 215)
            cv2.circle(canvas, (sx, sy), r, (g, g, g, 255), -1, cv2.LINE_AA)
        # Re-draw crisp red border on top
        cv2.polylines(canvas, [pts], True, (*red_bgr, 255), thickness=max(3, size // 11), lineType=cv2.LINE_AA)
    elif mode == "x":
        m = int(size * rng.uniform(0.18, 0.27))
        cv2.line(canvas, (cx - m, cy - m), (cx + m, cy + m), (25, 25, 25, 255), max(2, size // 28), cv2.LINE_AA)
        cv2.line(canvas, (cx - m, cy + m), (cx + m, cy - m), (25, 25, 25, 255), max(2, size // 28), cv2.LINE_AA)
    elif mode == "qmark":
        scale = size / 105.0
        thick = max(2, int(size / 26))
        (tw, th), _ = cv2.getTextSize("?", cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(canvas, "?", (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (22, 22, 22, 255), thick, cv2.LINE_AA)
    elif mode == "text":
        txt = rng.choice(["NEW", "HOT", "NO", "18+", "CE", "OK", "TIP", "QC", "ISO"])
        scale = size / (165.0 if len(txt) <= 2 else 200.0)
        thick = max(1, int(size / 38))
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(canvas, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (22, 22, 22, 255), thick, cv2.LINE_AA)
    elif mode == "blotch":
        # Non-GHS geometric shape (small square/ring/bars) inside red diamond
        sub = rng.choice(["square", "bars", "ring"])
        if sub == "square":
            r = size // 6
            cv2.rectangle(canvas, (cx - r, cy - r), (cx + r, cy + r), (25, 25, 25, 255), -1)
        elif sub == "bars":
            for k in (-1, 0, 1):
                by = cy + k * (size // 10)
                cv2.line(canvas, (cx - size // 6, by), (cx + size // 6, by), (25, 25, 25, 255), max(2, size // 26))
        else:
            cv2.circle(canvas, (cx, cy), size // 6, (25, 25, 25, 255), max(2, size // 26), cv2.LINE_AA)
    elif mode == "double_border":
        pad2 = max(10, size // 8)
        pts2 = np.array([[cx, pad2], [size - pad2, cy], [cx, size - pad2], [pad2, cy]], dtype=np.int32)
        cv2.polylines(canvas, [pts2], True, (*red_bgr, 255), thickness=max(2, size // 22), lineType=cv2.LINE_AA)

    if rng.random() < 0.25:
        canvas = gd.apply_cylindrical_limb_warp(canvas, rng, strong=True)
    return canvas


def draw_colored_label_panel(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, rng: random.Random) -> None:
    """Realistic chemical/CLP label panel (white, cream, navy, gray, yellow, green, blue, or red-accented)."""
    palettes = [
        ((248, 248, 245), (25, 25, 28), (110, 110, 115)),   # classic white
        ((242, 238, 226), (30, 28, 25), (120, 115, 105)),   # off-white/kraft
        ((232, 242, 248), (20, 35, 55), (90, 110, 130)),    # cool light blue
        ((220, 242, 230), (20, 50, 30), (80, 110, 90)),     # light green
        ((215, 244, 252), (35, 30, 15), (110, 100, 75)),    # pale yellow
        ((55, 60, 68), (242, 242, 245), (165, 170, 178)),   # dark charcoal
        ((248, 246, 244), (25, 25, 28), (105, 105, 110)),   # red-accent white
    ]
    bg, fg, sub = rng.choice(palettes)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), bg, -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (150, 150, 155), max(1, (x1 - x0) // 220))
    pw, ph = x1 - x0, y1 - y0

    # Red header stripe / accent bar on ~45% of labels (teaches model not to fire on red stripes)
    if rng.random() < 0.45 and ph > 50:
        stripe_h = max(10, min(28, int(ph * 0.16)))
        red_col = (rng.randint(12, 42), rng.randint(12, 42), rng.randint(185, 235))
        cv2.rectangle(canvas, (x0, y0), (x1, y0 + stripe_h), red_col, -1)
        if stripe_h >= 16 and pw > 100:
            hdr_txt = rng.choice(["DANGER", "GEFAHR", "ATTENTION", "PELIGRO", "CAUTION"])
            cv2.putText(canvas, hdr_txt, (x0 + 8, y0 + stripe_h - 4), cv2.FONT_HERSHEY_SIMPLEX, min(0.52, pw / 320.0), (248, 248, 248), 1, cv2.LINE_AA)
        y_txt = y0 + stripe_h + 14
    else:
        sig = rng.choice(["DANGER", "WARNING", "CLP / GHS", "GEFAHR", "ATTENTION"])
        cv2.putText(canvas, sig, (x0 + 10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, min(0.66, pw / 340.0), fg, 2, cv2.LINE_AA)
        y_txt = y0 + 36

    if pw > 110 and ph > 75:
        hp_lines = rng.sample(
            ["H225 Highly flammable", "H314 Skin burns", "H318 Eye damage", "H410 Aquatic toxic", "P102 Keep out of reach", "P280 Wear gloves", "500 mL e  LOT 26B"],
            k=min(3, rng.randint(1, 3)),
        )
        for line in hp_lines:
            if y_txt >= y1 - 10:
                break
            cv2.putText(canvas, line, (x0 + 10, y_txt), cv2.FONT_HERSHEY_SIMPLEX, min(0.36, pw / 640.0), sub, 1, cv2.LINE_AA)
            y_txt += 12

        # Mini barcode in corner
        if rng.random() < 0.65 and pw > 150 and ph > 90:
            bc_w = min(64, pw // 3)
            bc_x = x1 - bc_w - 8
            bc_y0 = y1 - 24
            bc_y1 = y1 - 6
            cv2.rectangle(canvas, (bc_x - 2, bc_y0 - 2), (bc_x + bc_w + 2, bc_y1 + 2), (248, 248, 248), -1)
            bx = bc_x
            while bx < bc_x + bc_w - 2:
                bw = rng.randint(1, 3)
                cv2.rectangle(canvas, (bx, bc_y0), (bx + bw, bc_y1), (20, 20, 20), -1)
                bx += bw + rng.randint(1, 3)


def draw_watermark(canvas: np.ndarray, rng: random.Random) -> None:
    """Subtle semi-transparent diagonal watermark text common on merchant images."""
    h, w = canvas.shape[:2]
    overlay = canvas.copy()
    txt = rng.choice(["OFFICIAL STORE", "SAMPLE", "SHOP PHOTO", "DEMO", "ORIGINAL"])
    step_y = rng.randint(210, 340)
    step_x = rng.randint(260, 420)
    col = rng.choice([(245, 245, 245), (120, 120, 128), (220, 200, 200)])
    for y in range(60, h, step_y):
        for x in range(10, w, step_x):
            cv2.putText(overlay, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.7, 1.1), col, 2, cv2.LINE_AA)
    alpha = rng.uniform(0.08, 0.20)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)


def make_background_v2(bg_path: str, split: str, rng: random.Random) -> tuple[np.ndarray, str]:
    im = cv2.imread(bg_path)
    if im is None:
        im = np.full((960, 960, 3), 232, dtype=np.uint8)
    h, w = im.shape[:2]

    is_tall = split in ("val", "test_noisy") and rng.random() < 0.14
    if is_tall:
        tw = 800
        th = rng.randint(1750, 2200)
        canvas = np.full((th, tw, 3), rng.randint(220, 248), dtype=np.uint8)
        y_cur = 80
        while y_cur < th - 360:
            sub_h = rng.randint(420, 680)
            src_im = im if rng.random() < 0.65 else (cv2.imread(rng.choice(_BG_POOL)) if _BG_POOL else im)
            if src_im is None:
                src_im = im
            sub = cv2.resize(src_im, (tw - 60, min(sub_h, th - y_cur - 60)), interpolation=cv2.INTER_AREA)
            canvas[y_cur : y_cur + sub.shape[0], 30 : 30 + sub.shape[1]] = sub
            y_cur += sub.shape[0] + rng.randint(70, 150)
        gd.draw_merchant_decor(canvas, rng)
        if rng.random() < 0.5:
            draw_watermark(canvas, rng)
        return canvas, "tall_merchant"

    p = rng.random()
    if p < 0.30:
        archetype = "cluttered_photo"
    elif p < 0.55:
        archetype = "colored_packaging"
    elif p < 0.75:
        archetype = "real_shot_product"
    elif p < 0.90:
        archetype = "merchant_clutter"
    else:
        archetype = "pure_neg_noisy"

    target_long = rng.randint(840, 1340)
    scale = target_long / float(max(h, w))
    nw, nh = max(640, int(w * scale)), max(640, int(h * scale))
    canvas = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)

    if archetype == "cluttered_photo" and _BG_POOL:
        # Paste 1-2 distractor background patches to simulate busy shelf/table clutter
        for _ in range(rng.randint(1, 2)):
            extra = cv2.imread(rng.choice(_BG_POOL))
            if extra is None:
                continue
            eh, ew = extra.shape[:2]
            pw = rng.randint(nw // 4, nw // 2)
            ph = rng.randint(nh // 4, nh // 2)
            sx = rng.randint(0, max(0, ew - min(ew, pw)))
            sy = rng.randint(0, max(0, eh - min(eh, ph)))
            patch = cv2.resize(extra[sy : sy + min(eh, ph), sx : sx + min(ew, pw)], (pw, ph), interpolation=cv2.INTER_AREA)
            px = rng.randint(0, max(0, nw - pw))
            py = rng.randint(0, max(0, nh - ph))
            alpha_p = rng.uniform(0.65, 1.0)
            roi = canvas[py : py + ph, px : px + pw].astype(np.float32)
            canvas[py : py + ph, px : px + pw] = np.clip(patch.astype(np.float32) * alpha_p + roi * (1.0 - alpha_p), 0, 255).astype(np.uint8)
    elif archetype == "colored_packaging":
        # Add subtle red-accented packaging header/sidebar on ~50% of images
        if rng.random() < 0.55:
            bh = rng.randint(28, 76)
            red_col = (rng.randint(15, 50), rng.randint(15, 50), rng.randint(165, 225))
            if rng.random() < 0.5:
                cv2.rectangle(canvas, (0, 0), (nw, bh), red_col, -1)
            else:
                cv2.rectangle(canvas, (0, nh - bh), (nw, nh), red_col, -1)
    elif archetype == "merchant_clutter":
        gd.draw_merchant_decor(canvas, rng)
        if rng.random() < 0.60:
            draw_watermark(canvas, rng)

    return canvas, archetype


def apply_heavy_camera_noise(canvas: np.ndarray, split: str, rng: random.Random) -> np.ndarray:
    """Apply realistic camera/environment noise while keeping red diamonds recognizable."""
    heavy = split == "test_noisy"
    if rng.random() > (0.90 if heavy else 0.85):
        return canvas

    img = canvas.astype(np.float32)
    h, w = img.shape[:2]

    # 1. Uneven shadow / lighting gradient or vignette
    if rng.random() < (0.65 if heavy else 0.55):
        mode = rng.choice(["linear", "vignette", "flash"])
        if mode == "linear":
            angle = rng.uniform(0, 2 * math.pi)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            proj = (xx / max(1, w) - 0.5) * math.cos(angle) + (yy / max(1, h) - 0.5) * math.sin(angle)
            strength = rng.uniform(0.18, 0.42)
            grad = 1.0 + proj * strength
        elif mode == "vignette":
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            dist = ((xx / max(1, w) - 0.5) ** 2 + (yy / max(1, h) - 0.5) ** 2)
            strength = rng.uniform(0.35, 0.85)
            grad = 1.0 - dist * strength
        else:
            cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            dist2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (float(max(h, w)) ** 2 * rng.uniform(0.06, 0.22))
            grad = 1.0 + np.exp(-dist2) * rng.uniform(0.16, 0.34)
        img *= np.clip(grad, 0.55, 1.38)[:, :, None]

    # 2. Mild white-balance shift (keep red unmistakably red!)
    if rng.random() < 0.50:
        b_mul = rng.uniform(0.88, 1.12)
        g_mul = rng.uniform(0.92, 1.08)
        r_mul = rng.uniform(0.92, 1.10)
        img[:, :, 0] *= b_mul
        img[:, :, 1] *= g_mul
        img[:, :, 2] *= r_mul

    # 3. Brightness/contrast jitter
    if rng.random() < 0.55:
        alpha_c = rng.uniform(0.78, 1.22)
        beta_c = rng.uniform(-22, 22)
        img = img * alpha_c + beta_c

    # 4. ISO Gaussian + slight shot noise
    if rng.random() < (0.72 if heavy else 0.62):
        sigma = rng.uniform(5.0, 17.0 if heavy else 15.0)
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = np_rng.normal(0.0, sigma, img.shape).astype(np.float32)
        img += noise

    out = np.clip(img, 0, 255).astype(np.uint8)

    # 5. Chroma noise in YCrCb
    if rng.random() < 0.42:
        ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb).astype(np.int16)
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        csig = rng.uniform(2.5, 7.5)
        ycrcb[:, :, 1] = np.clip(ycrcb[:, :, 1] + np_rng.normal(0, csig, (h, w)).astype(np.int16), 0, 255)
        ycrcb[:, :, 2] = np.clip(ycrcb[:, :, 2] + np_rng.normal(0, csig, (h, w)).astype(np.int16), 0, 255)
        out = cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR)

    # 6. Directional motion blur or defocus blur
    br = rng.random()
    if br < 0.24:
        ksize = rng.choice([3, 5, 7])
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), rng.uniform(0, 180), 1.0)
        kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
        s = kernel.sum()
        if s > 1e-6:
            kernel /= s
            out = cv2.filter2D(out, -1, kernel)
    elif br < 0.44:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.45, 1.05))

    # 7. Subtle 1px chromatic aberration (R/B shift)
    if rng.random() < 0.25:
        shift = rng.choice([-1, 1])
        out[:, :, 2] = np.roll(out[:, :, 2], shift, axis=1)
        out[:, :, 0] = np.roll(out[:, :, 0], -shift, axis=1)

    # 8. Subtle dust speckles / thin scratches
    if rng.random() < 0.30:
        for _ in range(rng.randint(8, 35)):
            sx = rng.randint(0, w - 1)
            sy = rng.randint(0, h - 1)
            sc = rng.choice([(220, 220, 220), (45, 45, 48)])
            cv2.circle(out, (sx, sy), rng.choice([1, 1, 2]), sc, -1)
        if rng.random() < 0.4:
            x0, y0 = rng.randint(0, w - 1), rng.randint(0, h - 1)
            x1 = max(0, min(w - 1, x0 + rng.randint(-90, 90)))
            y1 = max(0, min(h - 1, y0 + rng.randint(-90, 90)))
            cv2.line(out, (x0, y0), (x1, y1), (205, 205, 205), 1)

    # 9. Occasional double/low-quality JPEG compression (simulates chat/marketplace re-encoding)
    if rng.random() < 0.32:
        q1 = rng.randint(28, 52)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q1])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec

    return out


def generate_one_v2(args: tuple) -> dict:
    idx, split, bg_path, seed, out_img_dir, out_lbl_dir = args
    rng = random.Random(seed)
    canvas, scene = make_background_v2(bg_path, split, rng)
    ch, cw = canvas.shape[:2]

    occupied: list[tuple[int, int, int, int]] = []
    gt_boxes: list[dict] = []
    distractors: list[dict] = []

    def sample_size() -> int:
        r = rng.random()
        if r < 0.35:
            return rng.randint(20, 36)
        if r < 0.75:
            return rng.randint(37, 72)
        return rng.randint(73, 136)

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
                base = gd.make_mono_ghs(_ICONS[rng.randrange(NUM_CLASSES)], rng)
            elif dist_type == "nonred_diamond":
                base = gd.make_nonred_diamond(240, rng)
            elif dist_type == "empty_red_diamond":
                base = make_empty_red_diamond_v2(240, rng)
            else:
                base = gd.make_red_triangle_or_badge(240, rng)
            warped = gd.apply_perspective_and_rotation(base, rng, allow_large_rot=(dist_type == "mono_ghs"))
        else:
            base = _ICONS[cls_id].copy()
            if rng.random() < 0.22:
                base = apply_pouch_wrinkle(base, rng)
            if mode == "curved_edge":
                warped = gd.apply_cylindrical_limb_warp(base, rng, strong=True)
                warped = gd.apply_perspective_and_rotation(warped, rng, allow_large_rot=False)
            else:
                if rng.random() < 0.28:
                    base = gd.apply_cylindrical_limb_warp(base, rng, strong=False)
                warped = gd.apply_perspective_and_rotation(base, rng, allow_large_rot=True)

        warped = gd.tighten_rgba(warped)
        icon = gd.resize_icon_to_target(warped, target_sz, rng)
        oh, ow = icon.shape[:2]
        full_area = int(np.sum(icon[:, :, 3] > 40))
        if full_area < 40:
            return False

        x, y = 0, 0
        placed = False
        if not is_distractor and mode == "incomplete" and x_hint is None and rng.random() < 0.45:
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
            if all(gd.iou_xyxy(cand, o) < 0.05 for o in occupied):
                placed = True
        elif x_hint is not None and y_hint is not None:
            x, y = x_hint, y_hint
            cand = (max(0, x), max(0, y), min(cw, x + ow), min(ch, y + oh))
            if all(gd.iou_xyxy(cand, o) < 0.05 for o in occupied):
                placed = True
        else:
            for _ in range(20):
                tx = rng.randint(8, max(8, cw - ow - 8))
                ty = rng.randint(8, max(8, ch - oh - 8))
                cand = (tx, ty, tx + ow, ty + oh)
                if all(gd.iou_xyxy(cand, o) < 0.05 for o in occupied):
                    x, y = tx, ty
                    placed = True
                    break
        if not placed:
            return False

        backup = canvas[max(0, y) : min(ch, y + oh), max(0, x) : min(cw, x + ow)].copy()
        vis_mask, clip_box = gd.alpha_composite(canvas, icon, x, y)
        if clip_box is None:
            return False
        x0, y0, x1, y1 = clip_box

        if not is_distractor and mode == "incomplete" and x >= 0 and y >= 0 and x + ow <= cw and y + oh <= ch:
            vis_mask = gd.apply_partial_occlusion(canvas, x0, y0, x1, y1, vis_mask, rng)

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
            roi = canvas[by0:by1, bx0:bx1]
            r16 = roi[:, :, 2].astype(np.int16)
            gb_max = np.maximum(roi[:, :, 1], roi[:, :, 0]).astype(np.int16)
            red_px = int(np.sum((r16 >= 55) & (r16 - gb_max >= 20)))
            if vis_ratio < 0.55 or min(bw, bh) < 12 or red_px < 12:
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

    # Place positive CLP pictograms with upweighted GHS01 / GHS05 / GHS09
    cls_weights = [1.35, 1.0, 1.0, 1.0, 1.35, 1.0, 1.0, 1.0, 1.35]
    if scene != "pure_neg_noisy":
        n_icons = rng.choices([1, 2, 3, 4, 5], weights=[0.20, 0.28, 0.27, 0.16, 0.09])[0]
        cls_list = rng.choices(list(range(NUM_CLASSES)), weights=cls_weights, k=n_icons)
        if n_icons >= 2 and rng.random() < 0.26:
            cls_list[0], cls_list[1] = 1, 2  # GHS02 + GHS03 adjacent

        use_panel = scene in ("colored_packaging", "cluttered_photo", "tall_merchant") and n_icons >= 2 and rng.random() < 0.62
        if use_panel:
            sz = sample_size()
            gap = max(4, int(sz * 0.12))
            cols = min(n_icons, 3 if n_icons != 4 else 2)
            rows = math.ceil(n_icons / cols)
            pw = cols * (sz + gap) + 46
            ph = rows * (sz + gap) + 104
            if pw < cw - 40 and ph < ch - 40:
                px0 = rng.randint(20, cw - pw - 20)
                py0 = rng.randint(20, ch - ph - 20)
                draw_colored_label_panel(canvas, px0, py0, px0 + pw, py0 + ph, rng)
                for k, cid in enumerate(cls_list):
                    r_i, c_i = divmod(k, cols)
                    ix = px0 + 23 + c_i * (sz + gap)
                    iy = py0 + 78 + r_i * (sz + gap)
                    m_r = rng.random()
                    mode = "curved_edge" if m_r < 0.26 else ("incomplete" if m_r < 0.50 else "standard")
                    place_icon(cid, mode, x_hint=ix, y_hint=iy, size_hint=sz)
            else:
                use_panel = False

        if not use_panel:
            for cid in cls_list:
                m_r = rng.random()
                mode = "curved_edge" if m_r < 0.26 else ("incomplete" if m_r < 0.50 else "standard")
                place_icon(cid, mode)

    # Inject upgraded hard negatives (higher empty_red_diamond weight!)
    dist_types = ["empty_red_diamond", "mono_ghs", "nonred_diamond", "red_triangle_or_badge"]
    dist_weights = [0.35, 0.22, 0.22, 0.21]
    if scene == "pure_neg_noisy":
        n_dist = rng.randint(3, 6)
    elif rng.random() < 0.65:
        n_dist = rng.randint(1, 3)
    else:
        n_dist = 0
    for k in range(n_dist):
        dt = dist_types[k % len(dist_types)] if scene == "pure_neg_noisy" else rng.choices(dist_types, weights=dist_weights, k=1)[0]
        place_icon(0, "standard", is_distractor=True, dist_type=dt)

    # Apply heavy camera & compression noise suite
    canvas = apply_heavy_camera_noise(canvas, split, rng)

    stem = f"{split}_{idx:05d}"
    img_path = Path(out_img_dir) / f"{stem}.jpg"
    lbl_path = Path(out_lbl_dir) / f"{stem}.txt"
    q = rng.randint(35, 82)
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


def save_zoom_showcase(records: list[dict], img_dir: Path, out_path: Path) -> None:
    def crop_ctx(im: np.ndarray, bbox: list[int], pad_ratio: float = 0.28, cell: int = 220) -> np.ndarray:
        h, w = im.shape[:2]
        x0, y0, x1, y1 = bbox
        side = max(32, int(max(x1 - x0, y1 - y0) * (1.0 + 2 * pad_ratio)))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        cx0, cy0 = cx - side // 2, cy - side // 2
        cx1, cy1 = cx0 + side, cy0 + side
        patch = np.full((side, side, 3), 235, dtype=np.uint8)
        sx0, sy0 = max(0, cx0), max(0, cy0)
        sx1, sy1 = min(w, cx1), min(h, cy1)
        if sx1 > sx0 and sy1 > sy0:
            patch[sy0 - cy0 : sy1 - cy0, sx0 - cx0 : sx1 - cx0] = im[sy0:sy1, sx0:sx1]
        return cv2.resize(patch, (cell, cell), interpolation=cv2.INTER_CUBIC)

    curved, incomplete, empties = [], [], []
    for rec in records:
        im = None
        for g in rec["gt"]:
            if g["mode"] == "curved_edge" and len(curved) < 4 and g["size_px"] >= 34:
                if im is None:
                    im = cv2.imread(str(img_dir / rec["image"]))
                curved.append((crop_ctx(im, g["bbox_xyxy"]), f"{g['label']} curved {g['size_px']}px"))
            elif g["mode"] == "incomplete" and len(incomplete) < 4 and g["size_px"] >= 34:
                if im is None:
                    im = cv2.imread(str(img_dir / rec["image"]))
                incomplete.append((crop_ctx(im, g["bbox_xyxy"]), f"{g['label']} vis={g['vis_ratio']}"))
        for d in rec["distractors"]:
            if d["type"] == "empty_red_diamond" and len(empties) < 4:
                x0, y0, x1, y1 = d["bbox_xyxy"]
                if max(x1 - x0, y1 - y0) >= 34:
                    if im is None:
                        im = cv2.imread(str(img_dir / rec["image"]))
                    empties.append((crop_ctx(im, d["bbox_xyxy"]), "NEG: empty_red_v2"))
        if len(curved) >= 4 and len(incomplete) >= 4 and len(empties) >= 4:
            break

    rows = [
        ("v2 Noisy Curved-Edge (pos)", curved, (0, 140, 255)),
        ("v2 Noisy Incomplete (pos)", incomplete, (190, 0, 190)),
        ("v2 Upgraded Empty-Red Hard Neg", empties, (200, 70, 0)),
    ]
    cell, pad, lbl_h, hdr_h, cols = 220, 14, 26, 30, 4
    canvas = np.full((len(rows) * (hdr_h + cell + lbl_h + pad) + pad, cols * cell + (cols + 1) * pad, 3), 248, dtype=np.uint8)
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    t0 = time.time()
    rng = random.Random(42)
    bgs = []
    for d in gd.BG_DIRS:
        if d.exists():
            bgs.extend(sorted(str(p) for p in d.glob("*.jpg")))
    assert len(bgs) >= 1400, f"Expected >= 1400 background JPGs, found {len(bgs)}"
    rng.shuffle(bgs)

    splits_bgs = {
        "train": bgs[:1200],
        "val": bgs[1200:1350],
        "test_noisy": bgs[1350:],
    }
    split_counts = {
        "train": 1800,
        "val": 500,
        "test_noisy": 360,
    }

    icon_paths = [str(GHS_DIR / f"{c}.png") for c in CLASS_NAMES]
    workers = min(8, os.cpu_count() or 4)
    print(f"Generating v2 heavy-noise dataset with {workers} workers...")

    for split, n_imgs in split_counts.items():
        out_img = DET_V2_DIR / "images" / split
        out_lbl = DET_V2_DIR / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        pool = splits_bgs[split]
        base_seed = 200000 * {"train": 1, "val": 2, "test_noisy": 3}[split]
        tasks = [(i, split, pool[i % len(pool)], base_seed + i, str(out_img), str(out_lbl)) for i in range(n_imgs)]

        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker_v2, initargs=(icon_paths, pool)) as ex:
            records = list(ex.map(generate_one_v2, tasks, chunksize=24))

        cls_cnt = [0] * NUM_CLASSES
        mode_cnt = {"standard": 0, "curved_edge": 0, "incomplete": 0}
        dist_cnt: dict[str, int] = {}
        arch_cnt: dict[str, int] = {}
        for r in records:
            arch_cnt[r["scene"]] = arch_cnt.get(r["scene"], 0) + 1
            for g in r["gt"]:
                cls_cnt[g["class_id"]] += 1
                mode_cnt[g["mode"]] = mode_cnt.get(g["mode"], 0) + 1
            for d in r["distractors"]:
                dist_cnt[d["type"]] = dist_cnt.get(d["type"], 0) + 1
        print(f"[{split}] images={len(records)} total_gt={sum(cls_cnt)} cls={cls_cnt}")
        print(f"   modes={mode_cnt} distractors={dist_cnt} scenes={arch_cnt}")
        if split == "test_noisy":
            meta_path = DET_V2_DIR / "test_noisy_meta.json"
            meta_path.write_text(json.dumps(records, indent=2))
            gd.save_preview(records, out_img, PREVIEW_V2_PATH)
            save_zoom_showcase(records, out_img, ZOOM_V2_PATH)
            print(f"Saved {meta_path}, {PREVIEW_V2_PATH}, {ZOOM_V2_PATH}")

    yaml_text = (
        f"path: {DET_V2_DIR}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test_noisy\n\n"
        "names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
        + "\n"
    )
    CONFIG_V2_YAML.write_text(yaml_text)
    print(f"Wrote {CONFIG_V2_YAML} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
