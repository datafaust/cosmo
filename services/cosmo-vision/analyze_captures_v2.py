#!/usr/bin/env python3
"""
analyze_captures_v2.py

Batch-run the V2 navigation analysis on captured photos.

Input (default):
  services/cosmo-vision/captures/<room>/*.jpg

Output (default):
  services/cosmo-vision/analysis_out_v2/<room>/<image_stem>/
    00_original.jpg
    01_roi_zones_patch.jpg
    02_floor_mask.png
    02_floor_overlay.jpg
    03_edges_roi.png
    03_edges_overlay.jpg
    04_fused_overlay.jpg

Also writes:
  services/cosmo-vision/analysis_out_v2/results.csv
  services/cosmo-vision/analysis_out_v2/index.html
"""

import argparse
import csv
import os
import shutil
from pathlib import Path

import cv2
import numpy as np


ROOMS_DEFAULT = ["living_room", "kitchen", "master_bedroom", "kids_bedroom"]


def write_image(path: Path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), img)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def draw_roi_and_zones(img, y0, y1):
    h, w = img.shape[:2]
    out = img.copy()

    cv2.rectangle(out, (0, y0), (w - 1, y1), (0, 255, 255), 2)

    x1 = w // 3
    x2 = (2 * w) // 3
    cv2.line(out, (x1, y0), (x1, y1), (0, 255, 255), 2)
    cv2.line(out, (x2, y0), (x2, y1), (0, 255, 255), 2)

    return out


def highlight_zone(img, y0, h, w, x1, x2, best_i, alpha=0.25):
    overlay = img.copy()

    if best_i == 0:
        xa, xb = 0, x1
    elif best_i == 1:
        xa, xb = x1, x2
    else:
        xa, xb = x2, w

    cv2.rectangle(overlay, (xa, y0), (xb - 1, h - 1), (0, 255, 255), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
    return img


def analyze_one_image(img_bgr, params):
    """
    Run the V2 pipeline on one image and return:
      - outputs: dict[name -> image ndarray]
      - metrics: dict of numeric results + decisions
    """
    h, w = img_bgr.shape[:2]

    roi_frac = max(0.1, min(0.95, float(params["roi_frac"])))
    y0 = int(h * (1.0 - roi_frac))
    y1 = h - 1

    x1 = w // 3
    x2 = (2 * w) // 3

    roi_bgr = img_bgr[y0:h, 0:w]
    roi_h = roi_bgr.shape[0]

    # Floor patch (bottom center)
    patch_w_frac = max(0.08, min(0.6, float(params["patch_w_frac"])))
    patch_h_frac = max(0.08, min(0.6, float(params["patch_h_frac"])))
    patch_w = int(w * patch_w_frac)
    patch_h = int(roi_h * patch_h_frac)

    patch_x0 = (w - patch_w) // 2
    patch_x1 = patch_x0 + patch_w
    patch_y1 = h
    patch_y0 = max(y0, h - patch_h)

    # ---- Step 1 overlay (ROI + zones + patch) ----
    step1 = draw_roi_and_zones(img_bgr, y0, y1)
    cv2.rectangle(step1, (patch_x0, patch_y0), (patch_x1 - 1, patch_y1 - 1), (255, 0, 0), 2)
    cv2.putText(
        step1,
        "FLOOR PATCH",
        (patch_x0, max(y0 + 25, patch_y0 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 0, 0),
        2,
        cv2.LINE_AA,
    )

    # ---- Step 2: Floor-likeness mask (Lab a/b distance to patch mean) ----
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    patch_bgr = img_bgr[patch_y0:patch_y1, patch_x0:patch_x1]
    patch_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)

    patch_ab = patch_lab[:, :, 1:3].reshape(-1, 2).astype(np.float32)
    mean_ab = patch_ab.mean(axis=0)

    roi_ab = roi_lab[:, :, 1:3].astype(np.float32)
    diff = roi_ab - mean_ab
    dist = np.sqrt(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2)

    ab_thresh = max(5.0, float(params["ab_thresh"]))
    floor_mask = (dist <= ab_thresh).astype(np.uint8) * 255

    zone_h = floor_mask.shape[0]
    L_pixels = zone_h * x1
    C_pixels = zone_h * (x2 - x1)
    R_pixels = zone_h * (w - x2)

    L_floor = int(np.count_nonzero(floor_mask[:, 0:x1]))
    C_floor = int(np.count_nonzero(floor_mask[:, x1:x2]))
    R_floor = int(np.count_nonzero(floor_mask[:, x2:w]))

    L_floor_frac = L_floor / L_pixels
    C_floor_frac = C_floor / C_pixels
    R_floor_frac = R_floor / R_pixels

    floor_fracs = [L_floor_frac, C_floor_frac, R_floor_frac]
    labels = ["L", "C", "R"]
    best_floor_i = int(np.argmax(floor_fracs))
    best_floor_label = labels[best_floor_i]

    step2 = draw_roi_and_zones(img_bgr, y0, y1)
    step2 = highlight_zone(step2, y0, h, w, x1, x2, best_floor_i, alpha=0.18)
    y_text = max(25, y0 + 30)
    cv2.putText(
        step2,
        f"FLOOR(frac)  L:{L_floor_frac:.2f}  C:{C_floor_frac:.2f}  R:{R_floor_frac:.2f}  BEST:{best_floor_label}",
        (10, y_text),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    # ---- Step 3: Edge density (penalty) ----
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    edge1 = int(params["edge1"])
    edge2 = int(params["edge2"])
    edges = cv2.Canny(roi_gray, edge1, edge2)

    L_edges = int(np.count_nonzero(edges[:, 0:x1]))
    C_edges = int(np.count_nonzero(edges[:, x1:x2]))
    R_edges = int(np.count_nonzero(edges[:, x2:w]))

    L_edge_frac = L_edges / L_pixels
    C_edge_frac = C_edges / C_pixels
    R_edge_frac = R_edges / R_pixels

    step3 = draw_roi_and_zones(img_bgr, y0, y1)
    cv2.putText(
        step3,
        f"EDGE(frac)   L:{L_edge_frac:.3f}  C:{C_edge_frac:.3f}  R:{R_edge_frac:.3f}",
        (10, y_text),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # ---- Step 4: Fuse decision ----
    k = max(0.0, float(params["k_edge"]))
    open_L = L_floor_frac - k * L_edge_frac
    open_C = C_floor_frac - k * C_edge_frac
    open_R = R_floor_frac - k * R_edge_frac

    open_scores = [open_L, open_C, open_R]
    best_i = int(np.argmax(open_scores))
    best_label = labels[best_i]
    turn_bias = [-1.0, 0.0, 1.0][best_i]

    sorted_scores = sorted(open_scores, reverse=True)
    best = sorted_scores[0]
    second = sorted_scores[1]
    confidence = (best - second) / max(abs(best), 1e-9)
    confidence = max(0.0, min(1.0, confidence))

    step4 = draw_roi_and_zones(img_bgr, y0, y1)
    step4 = highlight_zone(step4, y0, h, w, x1, x2, best_i, alpha=0.25)
    cv2.putText(
        step4,
        f"FUSED open=floor-k*edge (k={k:.2f})  L:{open_L:.2f}  C:{open_C:.2f}  R:{open_R:.2f}  "
        f"BEST:{best_label}  bias:{turn_bias:+.1f}  conf:{confidence:.2f}",
        (10, y_text),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    outputs = {
        "01_roi_zones_patch.jpg": step1,
        "02_floor_mask.png": floor_mask,
        "02_floor_overlay.jpg": step2,
        "03_edges_roi.png": edges,
        "03_edges_overlay.jpg": step3,
        "04_fused_overlay.jpg": step4,
    }

    metrics = {
        "roi_frac": roi_frac,
        "patch_w_frac": patch_w_frac,
        "patch_h_frac": patch_h_frac,
        "ab_thresh": ab_thresh,
        "edge1": edge1,
        "edge2": edge2,
        "k_edge": k,
        "floor_L": L_floor_frac,
        "floor_C": C_floor_frac,
        "floor_R": R_floor_frac,
        "edge_L": L_edge_frac,
        "edge_C": C_edge_frac,
        "edge_R": R_edge_frac,
        "open_L": open_L,
        "open_C": open_C,
        "open_R": open_R,
        "best": best_label,
        "bias": turn_bias,
        "confidence": confidence,
        "patch_x0": patch_x0,
        "patch_y0": patch_y0,
        "patch_w": patch_w,
        "patch_h": patch_h,
        "roi_y0": y0,
    }

    return outputs, metrics


def generate_index_html(out_dir: Path, rooms):
    lines = []
    lines.append("<html><body style='font-family:sans-serif; max-width:1200px; margin:20px auto;'>")
    lines.append("<h2>Cosmo V2 Analysis</h2>")
    lines.append("<p>Click a case to see all step images. Each row shows Original vs Fused.</p>")

    for room in rooms:
        room_dir = out_dir / room
        if not room_dir.exists():
            continue
        cases = sorted([p for p in room_dir.iterdir() if p.is_dir()])
        if not cases:
            continue

        lines.append(f"<h3>{room}</h3>")
        for case_dir in cases:
            original = case_dir / "00_original.jpg"
            fused = case_dir / "04_fused_overlay.jpg"
            if not original.exists() or not fused.exists():
                continue

            rel_case = f"{room}/{case_dir.name}"
            lines.append("<div style='border:1px solid #ddd; border-radius:12px; padding:10px; margin:12px 0;'>")
            lines.append(f"<div style='margin-bottom:8px;'><b>{case_dir.name}</b> "
                         f"(<a href='/{rel_case}/'>open folder</a>)</div>")
            lines.append("<div style='display:flex; gap:12px; flex-wrap:wrap;'>")
            lines.append(f"<div style='flex:1; min-width:320px;'><div>Original</div>"
                         f"<img src='/{rel_case}/00_original.jpg' style='width:100%; height:auto;'/></div>")
            lines.append(f"<div style='flex:1; min-width:320px;'><div>Fused</div>"
                         f"<img src='/{rel_case}/04_fused_overlay.jpg' style='width:100%; height:auto;'/></div>")
            lines.append("</div></div>")

    lines.append("</body></html>")
    (out_dir / "index.html").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Batch analyze captured images with V2 pipeline")
    here = Path(__file__).resolve().parent
    ap.add_argument("--captures-dir", default=str(here / "captures"))
    ap.add_argument("--out-dir", default=str(here / "analysis_out_v2"))
    ap.add_argument("--rooms", default=",".join(ROOMS_DEFAULT), help="comma-separated room folders to process")
    ap.add_argument("--limit", type=int, default=0, help="process at most N images per room (0 = no limit)")
    ap.add_argument("--clean", action="store_true", help="delete out-dir before writing new outputs")

    # V2 params
    ap.add_argument("--roi-frac", type=float, default=0.55)
    ap.add_argument("--patch-w-frac", type=float, default=0.22)
    ap.add_argument("--patch-h-frac", type=float, default=0.22)
    ap.add_argument("--ab-thresh", type=float, default=18.0)
    ap.add_argument("--edge1", type=int, default=80)
    ap.add_argument("--edge2", type=int, default=160)
    ap.add_argument("--k-edge", type=float, default=0.35)

    args = ap.parse_args()

    captures_dir = Path(args.captures_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    rooms = [r.strip() for r in args.rooms.split(",") if r.strip()]

    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    params = {
        "roi_frac": args.roi_frac,
        "patch_w_frac": args.patch_w_frac,
        "patch_h_frac": args.patch_h_frac,
        "ab_thresh": args.ab_thresh,
        "edge1": args.edge1,
        "edge2": args.edge2,
        "k_edge": args.k_edge,
    }

    results_path = out_dir / "results.csv"
    fieldnames = [
        "room", "file",
        "roi_frac", "patch_w_frac", "patch_h_frac", "ab_thresh", "edge1", "edge2", "k_edge",
        "floor_L", "floor_C", "floor_R",
        "edge_L", "edge_C", "edge_R",
        "open_L", "open_C", "open_R",
        "best", "bias", "confidence",
        "roi_y0", "patch_x0", "patch_y0", "patch_w", "patch_h",
    ]

    rows = []

    for room in rooms:
        room_in = captures_dir / room
        if not room_in.exists():
            continue

        images = sorted(room_in.glob("*.jpg"))
        if args.limit > 0:
            images = images[: args.limit]

        for img_path in images:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue

            case_dir = out_dir / room / img_path.stem
            case_dir.mkdir(parents=True, exist_ok=True)

            # Always write/copy original (as JPEG) so viewer is consistent.
            shutil.copy2(img_path, case_dir / "00_original.jpg")

            outputs, metrics = analyze_one_image(img, params)

            for name, out_img in outputs.items():
                write_image(case_dir / name, out_img)

            row = {"room": room, "file": img_path.name}
            row.update(metrics)
            rows.append(row)

            print(f"[analyze] {room}/{img_path.name} -> BEST:{metrics['best']} conf:{metrics['confidence']:.2f}")

    with results_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            # keep only known columns
            w.writerow({k: r.get(k, "") for k in fieldnames})

    generate_index_html(out_dir, rooms)

    print(f"\nWrote results: {results_path}")
    print(f"Wrote index:   {out_dir / 'index.html'}")
    print(f"Outputs under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
