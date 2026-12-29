#!/usr/bin/env python3
"""Evaluate single-stage YOLO11s-P2 on test_hard with slice, confusion, and hard-negative FPR breakdowns."""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from infer import CLASS_NAMES, CLPSingleStageDetector


def iou(a, b) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


def evaluate_threshold(records: list[dict], all_preds: list[list[dict]], conf_thr: float, iou_thr: float = 0.5) -> dict:
    tp = [0] * 9
    fp = [0] * 9
    fn = [0] * 9
    slice_hits = defaultdict(int)
    slice_tot = defaultdict(int)
    dist_fp = defaultdict(int)
    dist_tot = defaultdict(int)
    ghs02_to_03 = 0
    ghs03_to_02 = 0
    other_fp = 0

    for rec, preds_raw in zip(records, all_preds):
        preds = [p for p in preds_raw if p["conf"] >= conf_thr]
        gts = rec["gt"]
        dists = rec["distractors"]
        for d in dists:
            dist_tot[d["type"]] += 1

        matched_gt = set()
        matched_pred = set()
        # Greedy match by confidence
        for pi, p in enumerate(sorted(preds, key=lambda x: x["conf"], reverse=True)):
            best_gi, best_iou = -1, 0.0
            for gi, g in enumerate(gts):
                if gi in matched_gt:
                    continue
                v = iou(p["bbox_xyxy"], g["bbox_xyxy"])
                if v > best_iou:
                    best_iou = v
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_thr:
                g = gts[best_gi]
                if p["class_id"] == g["class_id"]:
                    tp[g["class_id"]] += 1
                    matched_gt.add(best_gi)
                    matched_pred.add(pi)
                    slice_hits[g["mode"]] += 1
                    if g["size_px"] <= 36:
                        slice_hits["tiny_<=36px"] += 1
                    if rec["scene"] == "tall_merchant":
                        slice_hits["tall_merchant"] += 1
                else:
                    fp[p["class_id"]] += 1
                    if g["class_id"] == 1 and p["class_id"] == 2:
                        ghs02_to_03 += 1
                    elif g["class_id"] == 2 and p["class_id"] == 1:
                        ghs03_to_02 += 1
                    matched_pred.add(pi)
            else:
                fp[p["class_id"]] += 1
                hit_dist = False
                for d in dists:
                    if iou(p["bbox_xyxy"], d["bbox_xyxy"]) >= 0.3:
                        dist_fp[d["type"]] += 1
                        hit_dist = True
                        break
                if not hit_dist:
                    other_fp += 1

        for gi, g in enumerate(gts):
            slice_tot[g["mode"]] += 1
            if g["size_px"] <= 36:
                slice_tot["tiny_<=36px"] += 1
            if rec["scene"] == "tall_merchant":
                slice_tot["tall_merchant"] += 1
            if gi not in matched_gt:
                fn[g["class_id"]] += 1

    tot_tp, tot_fp, tot_fn = sum(tp), sum(fp), sum(fn)
    prec = tot_tp / max(1, tot_tp + tot_fp)
    rec_v = tot_tp / max(1, tot_tp + tot_fn)
    f1 = 2 * prec * rec_v / max(1e-9, prec + rec_v)

    per_class = {}
    for c in range(9):
        pc = tp[c] / max(1, tp[c] + fp[c])
        rc = tp[c] / max(1, tp[c] + fn[c])
        f1c = 2 * pc * rc / max(1e-9, pc + rc)
        per_class[CLASS_NAMES[c]] = {
            "tp": tp[c],
            "fp": fp[c],
            "fn": fn[c],
            "precision": round(pc, 4),
            "recall": round(rc, 4),
            "f1": round(f1c, 4),
        }

    slices = {}
    for k, tot in sorted(slice_tot.items()):
        slices[k] = {"hits": slice_hits[k], "total": tot, "recall": round(slice_hits[k] / max(1, tot), 4)}

    dist_fpr = {}
    for k, tot in sorted(dist_tot.items()):
        dist_fpr[k] = {"fp": dist_fp[k], "total": tot, "fpr": round(dist_fp[k] / max(1, tot), 4)}

    return {
        "conf": conf_thr,
        "overall": {"tp": tot_tp, "fp": tot_fp, "fn": tot_fn, "precision": round(prec, 4), "recall": round(rec_v, 4), "f1": round(f1, 4)},
        "per_class": per_class,
        "slices": slices,
        "ghs02_03_confusion": {"ghs02_as_03": ghs02_to_03, "ghs03_as_02": ghs03_to_02},
        "hard_negatives": dist_fpr,
        "other_background_fp": other_fp,
    }


def save_vis_gallery(records: list[dict], all_preds: list[list[dict]], img_dir: Path, conf_thr: float, out_path: Path) -> None:
    picks = []
    for pred in [
        lambda r: any(g["mode"] == "curved_edge" for g in r["gt"]),
        lambda r: any(g["mode"] == "incomplete" for g in r["gt"]),
        lambda r: any(g["size_px"] <= 36 for g in r["gt"]) and len(r["distractors"]) >= 1,
        lambda r: r["scene"] == "pure_neg" and len(r["distractors"]) >= 2,
        lambda r: r["scene"] == "tall_merchant" and len(r["gt"]) >= 1,
    ]:
        for i, r in enumerate(records):
            if i not in picks and pred(r):
                picks.append(i)
                if len(picks) >= 9:
                    break
    for i in range(len(records)):
        if len(picks) >= 9:
            break
        if i not in picks:
            picks.append(i)

    cell = 420
    grid = np.full((3 * cell, 3 * cell, 3), 240, dtype=np.uint8)
    for gi, ri in enumerate(picks[:9]):
        rec = records[ri]
        im = cv2.imread(str(img_dir / rec["image"]))
        # Draw GT thin green
        for g in rec["gt"]:
            x0, y0, x1, y1 = g["bbox_xyxy"]
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 180, 0), 1)
        # Draw predictions thicker blue/orange
        for p in all_preds[ri]:
            if p["conf"] < conf_thr:
                continue
            x0, y0, x1, y1 = [int(round(v)) for v in p["bbox_xyxy"]]
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 140, 255), 2)
            cv2.putText(im, f"{p['label']} {p['conf']:.2f}", (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 100, 255), 1, cv2.LINE_AA)
        h, w = im.shape[:2]
        sc = (cell - 8) / float(max(h, w))
        sub = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        r_i, c_i = divmod(gi, 3)
        oy = r_i * cell + (cell - sub.shape[0]) // 2
        ox = c_i * cell + (cell - sub.shape[1]) // 2
        grid[oy : oy + sub.shape[0], ox : ox + sub.shape[1]] = sub
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _rel_path(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return p.name


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(PROJECT_ROOT / "runs" / "stage1" / "yolo11s_p2_v1" / "weights" / "best.pt"))
    ap.add_argument("--meta", default=str(PROJECT_ROOT / "data" / "det" / "test_hard_meta.json"))
    ap.add_argument("--img-dir", default=str(PROJECT_ROOT / "data" / "det" / "images" / "test_hard"))
    ap.add_argument("--out-json", default=str(PROJECT_ROOT / "outputs" / "eval_stage1_test_hard.json"))
    ap.add_argument("--out-vis", default=str(PROJECT_ROOT / "outputs" / "stage1_test_hard_vis.jpg"))
    ap.add_argument("--no-tile", action="store_true", help="Disable SAHI tiling (exact single-pass 640x640)")
    args = ap.parse_args()

    weights = Path(args.weights)
    meta_path = Path(args.meta)
    img_dir = Path(args.img_dir)
    records = json.loads(meta_path.read_text())

    tile_thr = 999999 if args.no_tile else 1280
    det = CLPSingleStageDetector(weights, conf=0.05, iou=0.45, imgsz=640, tile_threshold=tile_thr, tile_size=640, tile_overlap=0.20)
    # Warmup
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    det.predict(dummy)

    all_preds = []
    t0 = time.time()
    n_tiled = 0
    for rec in records:
        im = cv2.imread(str(img_dir / rec["image"]))
        preds, tiled = det.predict(im, conf_override=0.05)
        if tiled:
            n_tiled += 1
        all_preds.append(preds)
    elapsed = time.time() - t0
    avg_ms = elapsed / max(1, len(records)) * 1000.0

    curve_thrs = [round(0.05 + 0.02 * i, 2) for i in range(46)]
    f1_curve = []
    for t in curve_thrs:
        ov = evaluate_threshold(records, all_preds, t)["overall"]
        f1_curve.append({"conf": t, **ov})

    peak_pt = max(f1_curve, key=lambda x: (x["f1"], x["precision"]))
    plateau_pts = [p for p in f1_curve if p["f1"] >= peak_pt["f1"] - 0.01]
    plateau_min = plateau_pts[0]["conf"]
    plateau_max = plateau_pts[-1]["conf"]
    peak_summary = {
        "conf": peak_pt["conf"],
        "f1": peak_pt["f1"],
        "precision": peak_pt["precision"],
        "recall": peak_pt["recall"],
        "plateau_min_conf": plateau_min,
        "plateau_max_conf": plateau_max,
        "plateau_width": round(plateau_max - plateau_min, 2),
    }

    best = evaluate_threshold(records, all_preds, peak_pt["conf"])
    reports = [evaluate_threshold(records, all_preds, thr) for thr in (0.25, 0.35, 0.45, 0.55, 0.70)]

    summary = {
        "weights": _rel_path(weights),
        "meta": _rel_path(meta_path),
        "test_images": len(records),
        "tiled_images": n_tiled,
        "avg_latency_ms_mps": round(avg_ms, 2),
        "peak_f1": peak_summary,
        "best_conf": best["conf"],
        "best_report": best,
        "all_thresholds": reports,
        "f1_curve": f1_curve,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    out_vis = Path(args.out_vis)
    save_vis_gallery(records, all_preds, img_dir, best["conf"], out_vis)

    print(f"Evaluated {weights.parent.parent.name} on {meta_path.name}: {len(records)} images ({n_tiled} SAHI-tiled), avg latency: {avg_ms:.1f} ms/img (MPS)")
    print(
        f"Peak F1: conf={peak_summary['conf']} F1={peak_summary['f1']} P={peak_summary['precision']} R={peak_summary['recall']} "
        f"| ±0.01 plateau=[{plateau_min}, {plateau_max}] (width={peak_summary['plateau_width']})"
    )
    print("Slices:", json.dumps(best["slices"], indent=2))
    print("GHS02/03 confusion:", json.dumps(best["ghs02_03_confusion"]))
    print("Hard-negative FPR:", json.dumps(best["hard_negatives"], indent=2))
    print("Other background FP:", best["other_background_fp"])
    print(f"Saved {out_json} and {out_vis}")


if __name__ == "__main__":
    main()
