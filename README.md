# CLP-Detection: Single-Stage Red-Diamond GHS01–09 Detector (`YOLO11s-P2`)

Lightweight single-stage object detector for **CLP (GHS01–09) red-bordered diamond pictograms**, built for **NVIDIA T4 FP16** deployment across both real-shot product photos (tiny icons, cylindrical bottle curvature, partial occlusion, heavy noise) and e-commerce/merchant images (tall detail pages via automatic SAHI tiling).

## Highlights
- **Exact 9 classes + boxes**: `GHS01`–`GHS09`.
- **Strict red-diamond-only policy**: rejects monochrome/black GHS diamonds, non-red ADR/GHS diamonds (yellow/green/blue/orange), empty/text red diamonds, red warning triangles, prohibition circles, and promo stickers.
- **Small-object P2 architecture** ([configs/yolo11s-p2.yaml](configs/yolo11s-p2.yaml)): keeps the YOLO11s backbone (`297/493` pretrained items transferred) and replaces `P5/32` with a high-resolution `P2/4` head (strides `[4, 8, 16]`, **7.08M params / 26.7 GFLOPs**). At `640×640`, the `P2` grid is `160×160` (equivalent density to `P3` at `1280×1280`).
- **Curved-edge & incomplete robustness**: 3D cylindrical limb projection (`38°–66°` azimuth), flexible-pouch wrinkle warps, edge truncation, sticker/glare/scratch occlusions with strict visible-mask tight bounding boxes (`visible_ratio >= 0.55`).
- **Sanitized release weights**: `weights/yolo11s_p2_clp_v2.pt`, `weights/yolo11s_p2_clp_v3.pt`, `weights/yolo11s_p2_clp_v4.pt`, **`weights/yolo11s_p2_clp_v5.pt`** (local paths and git metadata stripped).

## Synthetic Data Construction (`scripts/generate_dataset_v2.py` – `v5.py`)
1. **Official UNECE/Wikimedia pictograms**: `scripts/download_assets.py` downloads and validates the 9 standard RGBA pictograms (`assets/ghs/GHS01.png`–`GHS09.png`).
2. **Environment archetypes**: cluttered multi-patch shelf/table collages, colored & red-accented chemical label panels (with H/P codes & barcodes), real product photos, merchant detail pages (with banners, watermarks, and tall aspect ratios), and pure hard-negative scenes.
3. **Heavy camera & compression noise**: ISO Gaussian + Poisson noise, YCrCb chroma noise, directional motion blur, uneven shadow/flash/vignette gradients, mild white-balance shift, 1px chromatic aberration, dust/scratches, and low-quality / double JPEG re-encoding (`Q=28..80`).
4. **CLP-specific training hygiene**: `fliplr=0.0`, `flipud=0.0` (asymmetric symbols), tight hue jitter `hsv_h=0.01` (preserves red-diamond constraint), `erasing=0.18` (partial occlusion robustness).

## Benchmark Results (unseen backgrounds & held-out SDS reports)
Evaluated with automatic SAHI tiling (`>1280px` or aspect ratio `>1.8`, `640×640` tiles, 20% overlap) and cross-class high-IoU duplicate suppression. Full sanitized JSON reports are in `benchmarks/`.

### 1. Real-Shot & Heavy-Noise Packaging Benchmarks (360 images each)
| Metric | `v1` on `test_hard` | `v2` on `test_hard` | **`v3` on `test_hard`** | `v1` on `test_noisy` | `v2` on `test_noisy` | **`v3` on `test_noisy`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Precision / Recall / F1** | 0.862 / 0.817 / 0.839 | 0.964 / 0.915 / 0.939 | **0.938 / 0.938 / 0.938** | 0.814 / 0.732 / 0.771 | 0.930 / 0.896 / 0.912 | **0.920 / 0.936 / 0.928** |
| `curved_edge` Recall | 77.9% | 93.6% | **94.6%** | 73.0% | 90.5% | **94.3%** |
| `incomplete` Recall | 72.9% | 85.4% | **88.9%** | 62.4% | 82.9% | **87.1%** |
| `tiny_<=36px` Recall | 70.7% | 84.2% | **87.2%** | 55.3% | 77.8% | **85.2%** |
| `tall_merchant` (SAHI) Recall | 80.9% | 90.4% | **93.0%** | 64.3% | 82.5% | **90.5%** |
| `GHS02 ↔ GHS03` Confusion | 7 | **0** | 1 | 9 | **3** | **3** |

### 2. Synthetic SDS / Test-Report Stress Benchmark (`test_sds`, 240 pages, 1,937 distractors)
| Metric | `v2` (before SDS training) | **`v3` (dual-domain)** |
| :--- | :---: | :---: |
| **Precision / Recall / F1** | 0.444 / 0.964 / 0.608 | **0.942 / 0.979 / 0.960** |
| `table_red_x` FPR (1,157 cells) | 4.7% (54 FP) | **0.0% (0 FP)** |
| `adr_red_transport` FPR (60) | 1.7% (1 FP) | **0.0% (0 FP)** |
| `edge_paging_stamp` FPR (183) | 0.0% | **0.0%** |
| `red_official_stamp` FPR (121) | 0.0% | **0.0%** |
| `red_medical_cross` FPR (160) | 0.0% | **0.0%** |
| `nfpa_diamond` / `red_chart_marker` / `empty_red_diamond` / `mono_ghs` FPR | 0.0% | **0.0%** |
| Other background FP (watermarks/red lines) | 343 FP | **17 FP** |

### 3. `v3` vs `v4` vs `v5` F1–Confidence Curve Vertex Benchmark (SAHI `640×640`, `conf` sweep `0.05..0.95`)
| Benchmark | `v3` Peak F1 @ `conf*` | `v4` Peak F1 @ `conf*` | **`v5` Peak F1 @ `conf*`** | **`v5` `±0.01` Plateau** | `v5` @ `0.70` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `test_real_style` (240) | 0.6289 @ `0.27` | 0.9332 @ `0.57` | **0.9653 @ `0.63`** | `[0.51, 0.77]` | **0.9613** |
| `test_hard` (360) | 0.9404 @ `0.43` | 0.9558 @ `0.47` | **0.9602 @ `0.51`** | `[0.33, 0.77]` | **0.9569** |
| `test_noisy` (360) | 0.9284 @ `0.37` | 0.9430 @ `0.61` | **0.9497 @ `0.53`** | `[0.29, 0.69]` | **0.9401** |
| `test_sds` (240) | 0.9819 @ `0.69` | 0.9774 @ `0.89` | **0.9880 @ `0.89`** | `[0.77, 0.93]` | **0.9609** |
| `test_v5_stress` (240) | — | 0.9333 @ `0.59` | **0.9689 @ `0.67`** | `[0.45, 0.83]` | **0.9663** |
| **4-Domain Macro-F1** | 0.8626 @ `0.47` | 0.9374 @ `0.73` | **0.9560 @ `0.75`** | `[0.51, 0.83]` | — |
| **4-Domain Pooled Micro-F1** | 0.8804 @ `0.49` | 0.9387 @ `0.63` | **0.9540 @ `0.69`** | — | — |

On `test_v5_stress`, `v5` lifted `deg45_zone` recall from `0.0%` to `100.0%`, `large_zoomed` from `65.3%` to `91.8%`, `cmyk_dull_red` from `83.3%` to `100.0%`, `rot90_270` from `85.1%` to `91.0%`, and kept `0.0%` FPR across `sec14_*`, `un3480_rect`, `eu_dsd_orange_square`, `blacked_out_red_diamond`, `red_flame_prohibition`, `red_square_or_inset`, `handwritten_red_pen`, and `table_red_x` (1,195 cells).

## Quickstart
```bash
pip install -r requirements.txt

# 1. Inference (single image or folder, auto SAHI tiling for tall images)
python scripts/infer.py --weights weights/yolo11s_p2_clp_v3.pt --source path/to/images --conf 0.45 --save-vis outputs/vis

# 2. Reproduce unified dual-domain v3 dataset (real-shot + SDS reports)
export CLP_BG_DIRS=/path/to/your/background_images
python scripts/generate_dataset_v3.py

# 3. Train / fine-tune on GPU (e.g. NVIDIA T4)
python scripts/train_stage1.py --weights weights/yolo11s_p2_clp_v3.pt --data configs/clp_data_v3.yaml --epochs 40 --batch 32 --imgsz 640

# 4. Export ONNX & build NVIDIA T4 TensorRT FP16 engine
python scripts/export_t4.py
# trtexec --onnx=runs/export/yolo11s_p2_clp.onnx --saveEngine=yolo11s_p2_clp_fp16.engine --fp16 --workspace=2048
```
