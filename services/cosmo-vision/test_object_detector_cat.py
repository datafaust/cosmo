#!/usr/bin/env python3
"""
Live cat-detection preview stream for Cosmo (Pi-side)

- Pulls frames from an existing MJPEG source (your rpicam-vid preview server's /stream.mjpg)
- Runs MediaPipe ObjectDetector (EfficientDet-Lite0 int8)
- Draws boxes + labels (highlights cat)
- Serves a new preview stream:
    http://<PI_IP>:8091/         (simple HTML page)
    http://<PI_IP>:8091/stream.mjpg
    http://<PI_IP>:8091/snapshot.jpg

Usage examples:
  python tools/cat_detector_stream.py
  python tools/cat_detector_stream.py --source http://127.0.0.1:8080/stream.mjpg
  python tools/cat_detector_stream.py --port 8091 --detect-every-n 10 --threshold 0.4

Notes:
- Keep the source preview running (your existing mp_face_detect_identify_rpicamvid.py with --preview).
"""

import argparse
import io
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image, ImageDraw

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_DEFAULT = "models/efficientdet_lite0_int8.tflite"
SOURCE_DEFAULT = "http://127.0.0.1:8080/stream.mjpg"  # existing preview stream


# ---------- MJPEG reader ----------
SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


def mjpeg_frames_from_http(url: str, *, timeout=(3.0, 15.0), chunk_size=8192, max_buf_bytes=2_000_000):
    """
    Generator yielding raw JPG bytes from an HTTP MJPEG stream.
    """
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        buf = bytearray()
        for chunk in r.iter_content(chunk_size=chunk_size):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_buf_bytes:
                del buf[:-1024]

            while True:
                start = buf.find(SOI)
                if start < 0:
                    break
                end = buf.find(EOI, start + 2)
                if end < 0:
                    if start > 0:
                        del buf[:start]
                    break

                jpg = bytes(buf[start:end + 2])
                del buf[:end + 2]
                yield jpg


# ---------- Frame buffer for output preview ----------
class FrameBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.jpg = None
        self.seq = 0

    def update(self, jpg_bytes: bytes):
        with self.cond:
            self.jpg = jpg_bytes
            self.seq += 1
            self.cond.notify_all()

    def wait_for_new(self, last_seq: int, timeout=2.0):
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout=timeout)
            return self.jpg, self.seq


def make_preview_handler(framebuf: FrameBuffer):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlparse(self.path).path

            if path == "/" or path == "/index.html":
                html = ("""
<!doctype html>
<html>
  <head><meta charset="utf-8"><title>Cosmo Cat Detector Preview</title></head>
  <body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
    <div style="padding:10px">Cosmo Cat Detector Preview (annotated)</div>
    <img src="/stream.mjpg" style="max-width:100vw;max-height:90vh;display:block;margin:auto"/>
    <div style="padding:10px;font-size:12px;opacity:0.7">
      <a href="/stream.mjpg" style="color:#8cf">/stream.mjpg</a> |
      <a href="/snapshot.jpg" style="color:#8cf">/snapshot.jpg</a>
    </div>
  </body>
</html>
""").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/snapshot.jpg":
                jpg, _ = framebuf.wait_for_new(-1, timeout=1.0)
                if not jpg:
                    self.send_error(503, "No frame yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                last_seq = -1
                try:
                    while True:
                        jpg, seq = framebuf.wait_for_new(last_seq, timeout=2.0)
                        if not jpg:
                            continue
                        last_seq = seq
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("utf-8"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return

            self.send_error(404, "Not found")

        def log_message(self, fmt, *args):
            return

    return Handler


def start_preview_server(framebuf: FrameBuffer, host: str, port: int):
    server = ThreadingHTTPServer((host, port), make_preview_handler(framebuf))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


# ---------- Drawing ----------
def _bbox_to_xyxy(bbox):
    # mediapipe bbox: origin_x, origin_y, width, height (absolute in pixels)
    x0 = int(bbox.origin_x)
    y0 = int(bbox.origin_y)
    x1 = int(bbox.origin_x + bbox.width)
    y1 = int(bbox.origin_y + bbox.height)
    return x0, y0, x1, y1


def draw_detections(frame_rgb: np.ndarray, detections, *, min_score: float, highlight_label: str = "cat") -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)

    # Draw all detections, highlight cats
    for det in detections:
        if not det.categories:
            continue
        cat0 = det.categories[0]
        label = cat0.category_name or "obj"
        score = float(cat0.score)

        if score < min_score:
            continue

        x0, y0, x1, y1 = _bbox_to_xyxy(det.bounding_box)
        # Keep in bounds (defensive)
        w, h = img.size
        x0 = max(0, min(x0, w - 1))
        y0 = max(0, min(y0, h - 1))
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))

        is_cat = (label.lower() == highlight_label.lower())
        outline = (255, 255, 0) if is_cat else (0, 255, 0)  # yellow for cat, green for others

        draw.rectangle([x0, y0, x1, y1], outline=outline, width=3)

        txt = f"{label} {score:.2f}"
        box = draw.textbbox((0, 0), txt)
        tw = box[2] - box[0]
        th = box[3] - box[1]
        pad = 3
        tx0 = x0
        ty0 = max(0, y0 - (th + 2 * pad))
        tx1 = x0 + tw + 2 * pad
        ty1 = ty0 + th + 2 * pad
        draw.rectangle([tx0, ty0, tx1, ty1], fill=(0, 0, 0))
        draw.text((tx0 + pad, ty0 + pad), txt, fill=(255, 255, 255))

    return np.array(img)


def encode_jpeg(rgb: np.ndarray, quality: int = 75) -> bytes:
    im = Image.fromarray(rgb)
    bio = io.BytesIO()
    im.save(bio, format="JPEG", quality=quality, optimize=True)
    return bio.getvalue()


# ---------- Main loop ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--source", default=SOURCE_DEFAULT, help="Input MJPEG URL (e.g., http://127.0.0.1:8080/stream.mjpg)")
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--max-results", type=int, default=5)
    ap.add_argument("--detect-every-n", type=int, default=10, help="Run detector every N frames (15fps -> N=10 ~ 1.5 Hz)")
    ap.add_argument("--jpeg-quality", type=int, default=75)

    # output preview server
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8091)

    args = ap.parse_args()

    # Create detector once
    base_options = python.BaseOptions(model_asset_path=args.model)
    options = vision.ObjectDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        max_results=args.max_results,
        score_threshold=args.threshold,
    )
    detector = vision.ObjectDetector.create_from_options(options)

    framebuf = FrameBuffer()
    server = start_preview_server(framebuf, args.host, args.port)

    print(f"[CAT] Source: {args.source}")
    print(f"[CAT] Model:  {args.model}")
    print(f"[CAT] Preview: http://<PI_IP>:{args.port}/  (or /stream.mjpg, /snapshot.jpg)")
    print(f"[CAT] detect_every_n={args.detect_every_n} threshold={args.threshold}")

    frame_i = 0
    last_annotated = None
    last_emit = 0.0

    try:
        for jpg in mjpeg_frames_from_http(args.source):
            frame_i += 1

            # Decode JPEG -> RGB
            try:
                img = Image.open(io.BytesIO(jpg)).convert("RGB")
            except Exception:
                continue

            frame_rgb = np.array(img)

            # Run detector only every N frames to keep CPU down
            if args.detect_every_n > 1 and (frame_i % args.detect_every_n) != 0:
                if last_annotated is not None:
                    framebuf.update(last_annotated)
                else:
                    # if we haven't produced an annotated frame yet, just passthrough
                    framebuf.update(jpg)
                continue

            # Detect
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = detector.detect(mp_image)

            # Annotate + emit
            annotated_rgb = draw_detections(frame_rgb, result.detections, min_score=args.threshold, highlight_label="cat")
            annotated_jpg = encode_jpeg(annotated_rgb, quality=args.jpeg_quality)
            last_annotated = annotated_jpg
            framebuf.update(annotated_jpg)

            # Optional: print cat hits (rate-limited)
            now = time.time()
            if (now - last_emit) > 1.0:
                last_emit = now
                cats = []
                for det in result.detections:
                    for c in det.categories:
                        if (c.category_name or "").lower() == "cat":
                            cats.append(float(c.score))
                if cats:
                    print(f"[CAT] detected score={max(cats):.2f}")
                else:
                    print("[CAT] no cat")

    except KeyboardInterrupt:
        print("\nStopping...")

    finally:
        try:
            server.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
