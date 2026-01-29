#!/usr/bin/env python3
"""
frame_analysis_steps.py

Capture ONE frame from rpicam-vid (MJPEG), then write step-by-step images showing:
  Step 0: original
  Step 1: ROI + left/center/right zones drawn
  Step 2: edge density (Canny) on ROI (visual + per-zone counts)
  Step 3: contours from edges (visual + per-zone contour area sums)
  Step 4: threshold mask occupancy (visual + per-zone occupied pixel counts)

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
        # Stop rpicam-vid deterministically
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
    """Draw ROI box + 3 vertical zones."""
    h, w = img.shape[:2]
    out = img.copy()

    # ROI rectangle
    cv2.rectangle(out, (0, y0), (w - 1, y1), (0, 255, 255), 2)

    # Zone dividers
    x1 = w // 3
    x2 = (2 * w) // 3
    cv2.line(out, (x1, y0), (x1, y1), (0, 255, 255), 2)
    cv2.line(out, (x2, y0), (x2, y1), (0, 255, 255), 2)

    return out


def serve_folder(out_dir, host, port, seconds):
    """Serve an index page listing all images in out_dir."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                files = sorted([f for f in os.listdir(out_dir) if f.lower().endswith((".jpg", ".png"))])
                items = []
                for f in files:
                    items.append(f"<div style='margin:12px 0;'><h4>{f}</h4><img src='/{f}' style='max-width:100%;height:auto;'/></div>")
                body = ("<html><body>"
                        "<h3>Frame Analysis Steps</h3>"
                        + "".join(items) +
                        "</body></html>").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            # serve files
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

    print(f"[frame_analysis] Open http://{host}:{port}/")
    print(f"[frame_analysis] Serving {out_dir} for {seconds}s (Ctrl+C to stop early).")

    deadline = time.time() + seconds
    try:
        while time.time() < deadline:
            httpd.handle_request()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()

def highlight_zone(img, y0, h, w, x1, x2, best_i, alpha=0.25):
    """
    Draw a translucent highlight over the chosen zone in the ROI.
    best_i: 0=L, 1=C, 2=R
    """
    overlay = img.copy()

    if best_i == 0:
        xa, xb = 0, x1
    elif best_i == 1:
        xa, xb = x1, x2
    else:
        xa, xb = x2, w

    # highlight only within ROI (y0..h)
    cv2.rectangle(overlay, (xa, y0), (xb - 1, h - 1), (0, 255, 255), -1)

    # blend overlay onto image
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
    return img



def main():
    ap = argparse.ArgumentParser(description="Step-by-step frame analysis (ROI, edges, contours, threshold)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=3.0)

    ap.add_argument("--roi-frac", type=float, default=0.55, help="ROI is bottom fraction of image")
    ap.add_argument("--out-dir", default="/tmp/nav_steps", help="Where to write step images")

    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--serve-seconds", type=float, default=300.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Capture 1 frame ----
    jpeg = capture_one_jpeg(args.width, args.height, args.fps, args.timeout)
    raw_path = os.path.join(args.out_dir, "00_original.jpg")
    with open(raw_path, "wb") as f:
        f.write(jpeg)

    # Decode JPEG -> BGR image
    img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("OpenCV failed to decode JPEG.")

    h, w = img.shape[:2]

    # ---- STEP 1: Define ROI + zones (no analysis yet; just visualization) ----
    roi_frac = max(0.1, min(0.95, args.roi_frac))
    y0 = int(h * (1.0 - roi_frac))
    y1 = h - 1
    x1 = w // 3
    x2 = (2 * w) // 3

    step1 = draw_roi_and_zones(img, y0, y1)
    write_image(os.path.join(args.out_dir, "01_roi_zones.jpg"), step1)

    # ROI crop we will analyze
    roi_bgr = img[y0:h, 0:w]

    # Convert ROI to gray once (used by multiple methods)
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    # ---- STEP 2: Edge density (Canny) ----
    # (This is the first "clutter measure" example.)
    edges = cv2.Canny(roi_gray, 80, 160)  # 0/255 image

    # Visualize edges as white on black (save just ROI edges)
    write_image(os.path.join(args.out_dir, "02_edges_roi.png"), edges)

    # Measure "clutter" = number of edge pixels per zone
    L_edges = int(np.count_nonzero(edges[:, 0:x1]))
    C_edges = int(np.count_nonzero(edges[:, x1:x2]))
    R_edges = int(np.count_nonzero(edges[:, x2:w]))

    # Draw overlay with those numbers
    step2 = draw_roi_and_zones(img, y0, y1)
    y_text = max(25, y0 + 30)
    cv2.putText(step2, f"EDGE COUNT  L:{L_edges}  C:{C_edges}  R:{R_edges}",
                (10, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    write_image(os.path.join(args.out_dir, "02_edges_overlay.jpg"), step2)

    # ---- STEP 3: Contour area (from edges) ----
    # Find contours in the edges image (contours are in ROI coordinates).
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sum contour areas per zone using contour centroid X
    L_area = 0.0
    C_area = 0.0
    R_area = 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area <= 0:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])  # centroid x in ROI coords

        if cx < x1:
            L_area += area
        elif cx < x2:
            C_area += area
        else:
            R_area += area

    # Visualize contours drawn on the ROI region
    step3 = img.copy()
    cv2.drawContours(step3[y0:h, 0:w], contours, -1, (0, 255, 0), 2)
    step3 = draw_roi_and_zones(step3, y0, y1)
    cv2.putText(step3, f"CONTOUR AREA  L:{L_area:.0f}  C:{C_area:.0f}  R:{R_area:.0f}",
                (10, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    write_image(os.path.join(args.out_dir, "03_contours_overlay.jpg"), step3)

    # ---- STEP 4: Occupied pixels after thresholding ----
    # Use Otsu to auto-pick a threshold for this frame.
    _, mask = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Visualize mask (white = "occupied" by this threshold definition)
    write_image(os.path.join(args.out_dir, "04_threshold_mask.png"), mask)

    # Measure occupied pixels per zone
    L_occ = int(np.count_nonzero(mask[:, 0:x1]))
    C_occ = int(np.count_nonzero(mask[:, x1:x2]))
    R_occ = int(np.count_nonzero(mask[:, x2:w]))

        # --- NEW: normalize to per-zone occupancy fraction (0..1) ---
    roi_h = mask.shape[0]
    L_pixels = roi_h * x1
    C_pixels = roi_h * (x2 - x1)
    R_pixels = roi_h * (w - x2)

    L_frac = L_occ / L_pixels
    C_frac = C_occ / C_pixels
    R_frac = R_occ / R_pixels

    # --- NEW: pick direction based on "most open" (highest white fraction) ---
    fracs = [L_frac, C_frac, R_frac]
    labels = ["L", "C", "R"]
    best_i = int(np.argmax(fracs))
    best_label = labels[best_i]

    # turn_bias contract: -1 left, 0 center, +1 right
    turn_bias = [-1.0, 0.0, 1.0][best_i]

    # --- NEW: confidence based on separation of best vs second-best ---
    sorted_fracs = sorted(fracs, reverse=True)
    best = sorted_fracs[0]
    second = sorted_fracs[1]
    # relative separation; clamp to [0,1]
    confidence = (best - second) / max(best, 1e-9)
    confidence = max(0.0, min(1.0, confidence))


    step4 = draw_roi_and_zones(img, y0, y1)
    step4 = highlight_zone(step4, y0, h, w, x1, x2, best_i, alpha=0.25)

    cv2.putText(
        step4,
        f"THRESH OPEN(frac)  L:{L_frac:.2f}  C:{C_frac:.2f}  R:{R_frac:.2f}  "
        f"BEST:{best_label}  bias:{turn_bias:+.1f}  conf:{confidence:.2f}",
        (10, y_text),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),  # black text reads better on highlight
        2,
        cv2.LINE_AA
    )

    write_image(os.path.join(args.out_dir, "04_threshold_overlay.jpg"), step4)

    print("[frame_analysis] Wrote step images to:", args.out_dir)
    serve_folder(args.out_dir, args.host, args.port, args.serve_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
