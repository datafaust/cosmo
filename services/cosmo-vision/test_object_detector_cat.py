#!/usr/bin/env python3
"""
CPU-friendlier standalone cat object detection preview (Pi 4)

Key optimizations:
- Parse MJPEG and yield raw JPEG bytes (no RGB decode every frame)
- Only decode JPEG -> RGB when running detector
- Stream raw JPEG between detections for smooth preview at low CPU
- Disable PIL JPEG optimize (optimize=False) for cheaper re-encode
- Optional category_allowlist=['cat'] + max_results=1
"""

import argparse
import io
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


# ---------------- MJPEG parsing (NO decode) ----------------
def mjpeg_jpegs_from_proc(proc, chunk_size=8192, max_buf_bytes=2_000_000):
    """
    Generator yielding raw JPEG bytes from an MJPEG byte stream on proc.stdout.
    """
    buf = bytearray()
    while True:
        chunk = proc.stdout.read(chunk_size)
        if not chunk:
            return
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


def decode_jpeg_to_rgb(jpg_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
    return np.array(img)


def encode_jpeg(rgb: np.ndarray, quality: int = 65, optimize: bool = False) -> bytes:
    im = Image.fromarray(rgb)
    bio = io.BytesIO()
    im.save(bio, format="JPEG", quality=quality, optimize=optimize)
    return bio.getvalue()


# ---------------- Preview server ----------------
class FrameBuffer:
    def __init__(self):
        self.cond = threading.Condition()
        self.jpg: Optional[bytes] = None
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
  <head><meta charset="utf-8"><title>Cosmo Cat Detector</title></head>
  <body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
    <div style="padding:10px">Cosmo Cat Detector (raw stream + periodic annotated frames)</div>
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


# ---------------- Drawing ----------------
def _bbox_to_xyxy(bbox) -> Tuple[int, int, int, int]:
    x0 = int(bbox.origin_x)
    y0 = int(bbox.origin_y)
    x1 = int(bbox.origin_x + bbox.width)
    y1 = int(bbox.origin_y + bbox.height)
    return x0, y0, x1, y1


def draw_cat_boxes(frame_rgb: np.ndarray, detections, min_score: float) -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    W, H = img.size

    for det in detections:
        if not det.categories:
            continue

        top = det.categories[0]
        label = (top.category_name or "").lower()
        score = float(top.score)

        if score < min_score or label != "cat":
            continue

        x0, y0, x1, y1 = _bbox_to_xyxy(det.bounding_box)
        x0 = max(0, min(x0, W - 1))
        y0 = max(0, min(y0, H - 1))
        x1 = max(0, min(x1, W))
        y1 = max(0, min(y1, H))

        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 0), width=3)
        txt = f"cat {score:.2f}"
        box = draw.textbbox((0, 0), txt)
        tw, th = (box[2] - box[0]), (box[3] - box[1])
        pad = 3
        ty0 = max(0, y0 - (th + 2 * pad))
        draw.rectangle([x0, ty0, x0 + tw + 2 * pad, ty0 + th + 2 * pad], fill=(0, 0, 0))
        draw.text((x0 + pad, ty0 + pad), txt, fill=(255, 255, 255))

    return np.array(img)


# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model", default="models/ssd_mobilenet_v2.tflite",
                    help="TFLite model path (recommend: ssd_mobilenet_v2.tflite)")
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--max-results", type=int, default=1)

    # Camera params (lower these first for CPU relief)
    ap.add_argument("--width", type=int, default=426)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--cam-fps", type=int, default=12)
    ap.add_argument("--quality", type=int, default=70)

    # Run detector every N frames
    ap.add_argument("--detect-every-n", type=int, default=12,
                    help="12fps + N=12 => ~1 detection/sec")

    # Preview server
    ap.add_argument("--preview-host", default="0.0.0.0")
    ap.add_argument("--preview-port", type=int, default=8091)
    ap.add_argument("--preview-quality", type=int, default=60)

    # JPEG encode knobs
    ap.add_argument("--jpeg-optimize", action="store_true",
                    help="Enable PIL optimize=True (costs CPU; usually leave off)")

    args = ap.parse_args()

    # Create detector once
    base_options = python.BaseOptions(model_asset_path=args.model)

    # category_allowlist is supported by MediaPipe Tasks Python API :contentReference[oaicite:1]{index=1}
    options = vision.ObjectDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        max_results=args.max_results,
        score_threshold=args.threshold,
        category_allowlist=["cat"],
    )
    detector = vision.ObjectDetector.create_from_options(options)

    framebuf = FrameBuffer()
    server = start_preview_server(framebuf, args.preview_host, args.preview_port)

    print(f"[CAT] Model:   {args.model}")
    print(f"[CAT] Camera:  {args.width}x{args.height} @ {args.cam_fps}fps (mjpeg quality={args.quality})")
    print(f"[CAT] Detect:  every {args.detect_every_n} frames (~{args.cam_fps/max(1,args.detect_every_n):.2f} Hz), threshold={args.threshold}")
    print(f"[CAT] Preview: http://<PI_IP>:{args.preview_port}/")

    cmd = [
        "rpicam-vid",
        "-t", "0",
        "--codec", "mjpeg",
        "--width", str(args.width),
        "--height", str(args.height),
        "--framerate", str(args.cam_fps),
        "--quality", str(args.quality),
        "--nopreview",
        "-o", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    frame_i = 0
    last_log = 0.0

    try:
        for raw_jpg in mjpeg_jpegs_from_proc(proc):
            frame_i += 1

            # Always keep preview updating cheaply (raw JPEG passthrough)
            should_detect = (args.detect_every_n <= 1) or (frame_i % args.detect_every_n == 0)
            if not should_detect:
                framebuf.update(raw_jpg)
                continue

            # Decode only on detection frames
            try:
                frame_rgb = decode_jpeg_to_rgb(raw_jpg)
            except Exception:
                framebuf.update(raw_jpg)
                continue

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = detector.detect(mp_image)

            annotated_rgb = draw_cat_boxes(frame_rgb, result.detections, min_score=args.threshold)
            annotated_jpg = encode_jpeg(
                annotated_rgb,
                quality=args.preview_quality,
                optimize=args.jpeg_optimize,
            )
            framebuf.update(annotated_jpg)

            # Rate-limited log
            now = time.time()
            if now - last_log >= 1.0:
                last_log = now
                found = False
                best = -1.0
                for det in result.detections:
                    if det.categories:
                        c = det.categories[0]
                        if (c.category_name or "").lower() == "cat":
                            found = True
                            best = max(best, float(c.score))
                print(f"[CAT] {'detected' if found else 'no cat'}" + (f" score={best:.2f}" if found else ""))

    except KeyboardInterrupt:
        print("\nStopping...")

    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except Exception:
                proc.kill()
        try:
            server.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
