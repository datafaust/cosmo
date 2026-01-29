#!/usr/bin/env python3
"""
frame_analysis_v2.py

Capture ONE frame from rpicam-vid (MJPEG), then write step-by-step images showing a
V1 navigation signal for mixed floors (wood/carpet/mats/tile):

  Step 0: original
  Step 1: ROI + zones + floor patch (the patch is the "what floor looks like" sample)
  Step 2: floor-likeness mask (pixels similar to the floor patch in Lab a/b channels)
          + per-zone floor fractions + best zone from floor signal
  Step 3: edge density (Canny) + per-zone edge fractions
  Step 4: fused decision (open_score = floor_frac - k * edge_frac) + bias/conf/highlight

Then serves the output folder over HTTP so you can view in a browser.
"""

import argparse
import os
import signal
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np


JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


def capture_one_jpeg(width, height, fps, timeout_s):
    cmd = [
        "rpicam-vid",
        "-t", "0",
        "--codec", "mjpeg",
        "--width", str(width),
        "--height", str(height),
        "--framerate", str(fps),
        "-o", "-",
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        bufsize=0,
    )

    try:
        out = proc.stdout
        if out is None:
            raise RuntimeError("Failed to open rpicam-vid stdout.")

        buf = bytearray()
        deadline = time.time() + timeout_s

        while time.time() < deadline:
            chunk = out.read(4096)
            if not chunk:
                break
            buf.extend(chunk)

            start = buf.find(JPEG_SOI)
            if start == -1:
                if len(buf) > 2_000_000:
                    buf.clear()
                continue

            end = buf.find(JPEG_EOI, start + 2)
            if end == -1:
                if start > 0:
                    del buf[:start]
                continue

            return bytes(buf[start:end + 2])

        raise RuntimeError("Timed out waiting for a JPEG frame from rpicam-vid.")

    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def write_image(path, img):
    ok = cv2.imwrite(path, img)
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


def serve_folder(out_dir, host, port, seconds):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                files = sorted([f for f in os.listdir(out_dir) if f.lower().endswith((".jpg", ".png"))])
                items = []
                for f in files:
                    items.append(
                        f"<div style='margin:12px 0;'>"
                        f"<h4>{f}</h4>"
                        f"<img src='/{f}' style='max-width:100%;height:auto;'/>"
                        f"</div>"
                    )
                body = ("<html><body><h3>Frame Analysis V2</h3>" + "".join(items) + "</body></html>").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            rel = self.path.lstrip("/")
            path = os.path.join(out_dir, rel)
            if os.path.isfile(path):
                ctype = "image/jpeg" if path.lower().endswith(".jpg") else "image/png"
                data = open(path, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, fmt, *args):
            return

    httpd = HTTPServer((host, port), Handler)
    httpd.timeout = 0.25

    print(f"[frame_analysis_v2] Open http://{host}:{port}/")
    print(f"[frame_analysis_v2] Serving {out_dir} for {seconds}s (Ctrl+C to stop early).")

    deadline = time.time() + seconds
    try:
        while time.time() < deadline:
            httpd.handle_request()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main():
    ap = argparse.ArgumentParser(description="Frame analysis V2 (floor-likeness + edge penalty)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=3.0)

    ap.add_argument("--roi-frac", type=float, default=0.55, help="ROI is bottom fraction of image")
    ap.add_argument("--out-dir", default="/tmp/nav_steps_v2")

    # Floor patch definition (within ROI)
    ap.add_argument("--patch-w-frac", type=float, default=0.22, help="floor patch width as fraction of frame width")
    ap.add_argument("--patch-h-frac", type=float, default=0.22, help="floor patch height as fraction of ROI height")

    # Floor similarity threshold (Lab a/b distance)
    ap.add_argument("--ab-thresh", type=float, default=18.0, help="max distance in Lab a/b to be 'floor-like'")

    # Edge settings + fusion
    ap.add_argument("--edge1", type=int, default=80)
    ap.add_argument("--edge2", type=int, default=160)
    ap.add_argument("--k-edge", type=float, default=0.35, help="edge penalty weight in open_score")

    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--serve-seconds", type=float, default=300.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Capture 1 frame ----
    jpeg = capture_one_jpeg(args.width, args.height, args.fps, args.timeout)
    with open(os.path.join(args.out_dir, "00_original.jpg"), "wb") as f:
        f.write(jpeg)

    img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("OpenCV failed to decode JPEG.")

    h, w = img.shape[:2]

    # ---- STEP 1: ROI + zones + floor patch ----
    roi_frac = max(0.1, min(0.95, args.roi_frac))
    y0 = int(h * (1.0 - roi_frac))
    y1 = h - 1
    x1 = w // 3
    x2 = (2 * w) // 3

    roi_bgr = img[y0:h, 0:w]
    roi_h = roi_bgr.shape[0]

    patch_w = int(w * max(0.08, min(0.6, args.patch_w_frac)))
    patch_h = int(roi_h * max(0.08, min(0.6, args.patch_h_frac)))

    patch_x0 = (w - patch_w) // 2
    patch_x1 = patch_x0 + patch_w
    patch_y1 = h
    patch_y0 = max(y0, h - patch_h)

    step1 = draw_roi_and_zones(img, y0, y1)
    cv2.rectangle(step1, (patch_x0, patch_y0), (patch_x1 - 1, patch_y1 - 1), (255, 0, 0), 2)  # blue patch box
    cv2.putText(step1, "FLOOR PATCH", (patch_x0, max(y0 + 25, patch_y0 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2, cv2.LINE_AA)
    write_image(os.path.join(args.out_dir, "01_roi_zones_patch.jpg"), step1)

    # ---- STEP 2: Floor-likeness mask (Lab a/b) ----
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    patch_lab = cv2.cvtColor(img[patch_y0:patch_y1, patch_x0:patch_x1], cv2.COLOR_BGR2LAB)

    # Use only a/b channels to reduce sensitivity to brightness changes
    patch_ab = patch_lab[:, :, 1:3].reshape(-1, 2).astype(np.float32)
    mean_ab = patch_ab.mean(axis=0)  # [a_mean, b_mean]

    roi_ab = roi_lab[:, :, 1:3].astype(np.float32)
    diff = roi_ab - mean_ab
    dist = np.sqrt(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2)

    # floor-like if close to patch in a/b space
    ab_thresh = max(5.0, float(args.ab_thresh))
    floor_mask = (dist <= ab_thresh).astype(np.uint8) * 255
    write_image(os.path.join(args.out_dir, "02_floor_mask.png"), floor_mask)

    # per-zone floor fractions (0..1)
    zone_h = floor_mask.shape[0]
    L_pixels = zone_h * x1
    C_pixels = zone_h * (x2 - x1)
    R_pixels = zone_h * (w - x2)

    L_floor = int(np.count_nonzero(floor_mask[:, 0:x1]))
    C_floor = int(np.count_nonzero(floor_mask[:, x1:x2]))
    R_floor = int(np.count_nonzero(floor_mask[:, x2:w]))

    L_floor_frac = (L_floor / 255) / L_pixels
    C_floor_frac = (C_floor / 255) / C_pixels
    R_floor_frac = (R_floor / 255) / R_pixels

    floor_fracs = [L_floor_frac, C_floor_frac, R_floor_frac]
    labels = ["L", "C", "R"]
    best_floor_i = int(np.argmax(floor_fracs))
    best_floor_label = labels[best_floor_i]

    step2 = draw_roi_and_zones(img, y0, y1)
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
        cv2.LINE_AA
    )
    write_image(os.path.join(args.out_dir, "02_floor_overlay.jpg"), step2)

    # ---- STEP 3: Edge density (penalty) ----
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(roi_gray, args.edge1, args.edge2)
    write_image(os.path.join(args.out_dir, "03_edges_roi.png"), edges)

    L_edges = int(np.count_nonzero(edges[:, 0:x1]))
    C_edges = int(np.count_nonzero(edges[:, x1:x2]))
    R_edges = int(np.count_nonzero(edges[:, x2:w]))

    # normalize edge count to fraction (0..1) of zone pixels
    L_edge_frac = L_edges / L_pixels
    C_edge_frac = C_edges / C_pixels
    R_edge_frac = R_edges / R_pixels

    step3 = draw_roi_and_zones(img, y0, y1)
    cv2.putText(
        step3,
        f"EDGE(frac)   L:{L_edge_frac:.3f}  C:{C_edge_frac:.3f}  R:{R_edge_frac:.3f}",
        (10, y_text),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )
    write_image(os.path.join(args.out_dir, "03_edges_overlay.jpg"), step3)

    # ---- STEP 4: Fuse (open_score = floor_frac - k * edge_frac) ----
    k = max(0.0, float(args.k_edge))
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

    step4 = draw_roi_and_zones(img, y0, y1)
    step4 = highlight_zone(step4, y0, h, w, x1, x2, best_i, alpha=0.25)
    cv2.putText(
        step4,
        f"FUSED open=floor-k*edge (k={k:.2f})  "
        f"L:{open_L:.2f}  C:{open_C:.2f}  R:{open_R:.2f}  "
        f"BEST:{best_label}  bias:{turn_bias:+.1f}  conf:{confidence:.2f}",
        (10, y_text),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        2,
        cv2.LINE_AA
    )
    write_image(os.path.join(args.out_dir, "04_fused_overlay.jpg"), step4)

    print("[frame_analysis_v2] Wrote step images to:", args.out_dir)
    serve_folder(args.out_dir, args.host, args.port, args.serve_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
