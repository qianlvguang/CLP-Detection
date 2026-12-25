#!/usr/bin/env python3
"""Download official UNECE/Wikimedia GHS01-09 pictograms and prefetch pretrained weights."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GHS_DIR = PROJECT_ROOT / "assets" / "ghs"
PRETRAINED_DIR = PROJECT_ROOT / "runs" / "pretrained"

USER_AGENT = "CLP-Detector-Proto/1.0 (https://example.local; local research prototype)"

GHS_FILES = {
    "GHS01": "GHS-pictogram-explos.svg",
    "GHS02": "GHS-pictogram-flamme.svg",
    "GHS03": "GHS-pictogram-rondflam.svg",
    "GHS04": "GHS-pictogram-bottle.svg",
    "GHS05": "GHS-pictogram-acid.svg",
    "GHS06": "GHS-pictogram-skull.svg",
    "GHS07": "GHS-pictogram-exclam.svg",
    "GHS08": "GHS-pictogram-silhouette.svg",
    "GHS09": "GHS-pictogram-pollu.svg",
}


def http_get_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_wikimedia_png_url(filename: str, width: int = 512) -> str:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "titles": f"File:{filename}",
            "prop": "imageinfo",
            "iiprop": "url",
            "iiurlwidth": str(width),
            "format": "json",
        }
    )
    api_url = f"https://commons.wikimedia.org/w/api.php?{params}"
    data = json.loads(http_get_bytes(api_url).decode("utf-8"))
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        infos = page.get("imageinfo")
        if infos:
            return infos[0].get("thumburl") or infos[0]["url"]
    raise RuntimeError(f"Could not resolve Wikimedia URL for File:{filename}: {data}")


def validate_pictogram(path: Path) -> dict:
    im = Image.open(path).convert("RGBA")
    arr = np.array(im)
    h, w = arr.shape[:2]
    assert h >= 256 and w >= 256, f"{path.name}: too small ({w}x{h})"
    r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
    opaque = a > 128
    red_pixels = int(np.sum(opaque & (r > 160) & (g < 80) & (b < 80)))
    black_pixels = int(np.sum(opaque & (r < 50) & (g < 50) & (b < 50)))
    corners = [int(a[0, 0]), int(a[0, w - 1]), int(a[h - 1, 0]), int(a[h - 1, w - 1])]
    assert red_pixels > 500, f"{path.name}: insufficient red border pixels ({red_pixels})"
    assert black_pixels > 300, f"{path.name}: insufficient black symbol pixels ({black_pixels})"
    assert all(c < 20 for c in corners), f"{path.name}: corners not transparent ({corners})"
    return {"size": f"{w}x{h}", "red_px": red_pixels, "black_px": black_pixels, "corners_alpha": corners}


def build_contact_sheet(out_path: Path) -> None:
    cell = 220
    pad = 16
    label_h = 30
    cols, rows = 3, 3
    canvas = Image.new(
        "RGB",
        (cols * cell + (cols + 1) * pad, rows * (cell + label_h) + (rows + 1) * pad),
        (240, 242, 245),
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except Exception:
        font = ImageFont.load_default()

    for idx, code in enumerate(sorted(GHS_FILES.keys())):
        r = idx // cols
        c = idx % cols
        x = pad + c * (cell + pad)
        y = pad + r * (cell + label_h + pad)
        draw.rectangle([x, y, x + cell, y + cell], fill=(255, 255, 255), outline=(210, 214, 220))
        icon = Image.open(GHS_DIR / f"{code}.png").convert("RGBA")
        icon.thumbnail((cell - 20, cell - 20), Image.Resampling.LANCZOS)
        ix = x + (cell - icon.width) // 2
        iy = y + (cell - icon.height) // 2
        canvas.paste(icon, (ix, iy), icon)
        draw.text((x + 68, y + cell + 5), code, fill=(20, 24, 30), font=font)

    canvas.save(out_path)


def prefetch_weights() -> None:
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    yolo_dst = PRETRAINED_DIR / "yolo11s.pt"
    if not yolo_dst.exists():
        print("Prefetching yolo11s.pt via Ultralytics...")
        from ultralytics import YOLO

        model = YOLO("yolo11s.pt")
        src = Path(model.ckpt_path) if getattr(model, "ckpt_path", None) else Path("yolo11s.pt")
        if src.exists() and src.resolve() != yolo_dst.resolve():
            shutil.copy2(src, yolo_dst)
            if src.parent == Path.cwd() and src.name == "yolo11s.pt":
                src.unlink(missing_ok=True)
        print(f"  Saved {yolo_dst} ({yolo_dst.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"  Found cached {yolo_dst} ({yolo_dst.stat().st_size / 1e6:.1f} MB)")

    print("Prefetching torchvision efficientnet_b0 ImageNet weights...")
    import torch
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    _ = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    print(f"  torch={torch.__version__}, mps_built={torch.backends.mps.is_built()}, mps_available={torch.backends.mps.is_available()}")


def main() -> None:
    GHS_DIR.mkdir(parents=True, exist_ok=True)
    for code, filename in GHS_FILES.items():
        out_path = GHS_DIR / f"{code}.png"
        if not out_path.exists():
            print(f"Downloading {code} ({filename})...")
            url = fetch_wikimedia_png_url(filename, width=512)
            raw = http_get_bytes(url)
            out_path.write_bytes(raw)
            time.sleep(0.35)
        stats = validate_pictogram(out_path)
        print(f"  OK {code}: {stats}")

    sheet_path = GHS_DIR / "contact_sheet.png"
    build_contact_sheet(sheet_path)
    print(f"Saved contact sheet: {sheet_path}")

    prefetch_weights()
    print("ALL_ASSETS_READY")


if __name__ == "__main__":
    main()
