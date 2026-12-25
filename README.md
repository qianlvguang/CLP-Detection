# CLP-Detection: Single-Stage Red-Diamond GHS01–09 Detector (`YOLO11s-P2`)

Lightweight single-stage object detector for **CLP (GHS01–09) red-bordered diamond pictograms**, built for **NVIDIA T4 FP16** deployment across both real-shot product photos (tiny icons, cylindrical bottle curvature, partial occlusion, heavy noise) and e-commerce/merchant images (tall detail pages via automatic SAHI tiling).

## Highlights
- **Exact 9 classes + boxes**: `GHS01`–`GHS09`.
- **Strict red-diamond-only policy**: rejects monochrome/black GHS diamonds, non-red ADR/GHS diamonds (yellow/green/blue/orange), empty/text red diamonds, red warning triangles, prohibition circles, and promo stickers.
- **Small-object P2 architecture** ([configs/yolo11s-p2.yaml](configs/yolo11s-p2.yaml)): keeps the YOLO11s backbone (`297/493` pretrained items transferred) and replaces `P5/32` with a high-resolution `P2/4` head (strides `[4, 8, 16]`, **7.08M params / 26.7 GFLOPs**). At `640×640`, the `P2` grid is `160×160` (equivalent density to `P3` at `1280×1280`).
- **Curved-edge & incomplete robustness**: 3D cylindrical limb projection (`38°–66°` azimuth), flexible-pouch wrinkle warps, edge truncation, sticker/glare/scratch occlusions with strict visible-mask tight bounding boxes (`visible_ratio >= 0.55`).
- **Sanitized release weight**: `weights/yolo11s_p2_clp_v2.pt` (local paths and git metadata stripped).

## Synthetic Data Construction (`scripts/generate_dataset_v2.py`)
1. **Official UNECE/Wikimedia pictograms**: `scripts/download_assets.py` downloads and validates the 9 standard RGBA pictograms (`assets/ghs/GHS01.png`–`GHS09.png`).
2. **Environment archetypes**: cluttered multi-patch shelf/table collages, colored & red-accented chemical label panels (with H/P codes & barcodes), real product photos, merchant detail pages (with banners, watermarks, and tall aspect ratios), and pure hard-negative scenes.
3. **Heavy camera & compression noise**: ISO Gaussian + Poisson noise, YCrCb chroma noise, directional motion blur, uneven shadow/flash/vignette gradients, mild white-balance shift, 1px chromatic aberration, dust/scratches, and low-quality / double JPEG re-encoding (`Q=28..80`).
4. **CLP-specific training hygiene**: `fliplr=0.0`, `flipud=0.0` (asymmetric symbols), tight hue jitter `hsv_h=0.01` (preserves red-diamond constraint), `erasing=0.18` (partial occlusion robustness).

## Benchmark Results (360 unseen-background images per set)
Evaluated with automatic SAHI tiling (`>1280px` or aspect ratio `>1.8`, `640×640` tiles, 20% overlap) and cross-class high-IoU duplicate suppression. Full sanitized JSON reports are in `benchmarks/`.

| Metric | `v1` on `test_hard` | **`v2` on `test_hard`** | `v1` on `test_noisy` | **`v2` on `test_noisy`** |
| :--- | :---: | :---: | :---: | :---: |
| **Precision / Recall / F1** | 0.862 / 0.817 / 0.839 | **0.964 / 0.915 / 0.939** | 0.814 / 0.732 / 0.771 | **0.930 / 0.896 / 0.912** |
| `curved_edge` Recall | 77.9% | **93.6%** | 73.0% | **90.5%** |
| `incomplete` Recall | 72.9% | **85.4%** | 62.4% | **82.9%** |
| `tiny_<=36px` Recall | 70.7% | **84.2%** | 55.3% | **77.8%** |
| `tall_merchant` (SAHI) Recall | 80.9% | **90.4%** | 64.3% | **82.5%** |
| `GHS02 ↔ GHS03` Confusion | 7 | **0** | 9 | **3** |
| `mono_ghs` FPR | 0.0% | **0.0%** | 0.0% | **0.0%** |
| `nonred_diamond` FPR | 0.0% | **0.0%** | 0.7% | **0.7%** |
| `red_triangle_or_badge` FPR | 0.0% | **0.0%** | 1.6% | **0.0%** |
| `empty_red_diamond` FPR | 9.1% | **2.5%** | 9.1% | **4.3%** |

## Quickstart
```bash
pip install -r requirements.txt

# 1. Inference (single image or folder, auto SAHI tiling for tall images)
python scripts/infer.py --weights weights/yolo11s_p2_clp_v2.pt --source path/to/images --conf 0.45 --save-vis outputs/vis

# 2. Reproduce synthetic v2 dataset (provide your own background JPG folder via CLP_BG_DIRS)
export CLP_BG_DIRS=/path/to/your/background_images
python scripts/generate_dataset_v2.py

# 3. Train / fine-tune on GPU (e.g. NVIDIA T4)
python scripts/train_stage1.py --weights weights/yolo11s_p2_clp_v2.pt --data configs/clp_data_v2.yaml --epochs 40 --batch 32 --imgsz 640

# 4. Export ONNX & build NVIDIA T4 TensorRT FP16 engine
python scripts/export_t4.py
# trtexec --onnx=runs/export/yolo11s_p2_clp.onnx --saveEngine=yolo11s_p2_clp_fp16.engine --fp16 --workspace=2048
```
