#!/usr/bin/env python3
"""
Cat detector + tracker preview (Pi 4)

- Captures camera via rpicam-vid (MJPEG to stdout)
- Runs MediaPipe ObjectDetector occasionally (every N frames) to re-acquire cat bbox
- Uses an OpenCV tracker (default MOSSE) to update bbox on every frame (no blinking)
- Serves MJPEG preview:
    http://<PI_IP>:8091/
    http://<PI_IP>:8091/stream.mjpg
    http://<PI_IP>:8091/snapshot.jpg

Notes:
- Tracking requires decoding frames (CPU cost), so keep resolution modest (e.g., 426x240).
- MOSSE is fastest but can drift; periodic re-detect keeps it stable.
"""

import argparse
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from typing import Optional, Tuple

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


# ---------------- MJPEG parsing (NO decode) ----------------
def mjpeg_jpegs_from_proc(proc, chunk_size=8192, max_buf_bytes=2_000_000):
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


def decode_jpeg_to_bgr(jpg_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # BGR
    return img


def encode_bgr_to_jpeg(bgr: np.ndarray, quality: int = 60) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return b""
    return buf.tobytes()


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
  <head><meta charset="utf-8"><title>Cosmo Cat Detector + Tracker</title></head>
  <body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
    <div style="padding:10px">Cosmo Cat Detector + Tracker (smooth bbox)</div>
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


# ---------------- Tracker helpers ----------------
def create_tracker(name: str):
    """
    Returns an OpenCV tracker instance.
    MOSSE is fastest on CPU; KCF is ok; CSRT is heaviest.
    Handles OpenCV versions where trackers moved under cv2.legacy.
    """
    n = (name or "mosse").lower()

    # Newer OpenCV commonly uses cv2.legacy
    legacy = getattr(cv2, "legacy", None)

    def _mk(mod, fname):
        fn = getattr(mod, fname, None)
        return fn() if fn else None

    if n == "mosse":
        tr = _mk(legacy, "TrackerMOSSE_create") if legacy else None
        if tr is None:
            tr = _mk(cv2, "TrackerMOSSE_create")
        return tr

    if n == "kcf":
        tr = _mk(legacy, "TrackerKCF_create") if legacy else None
        if tr is None:
            tr = _mk(cv2, "TrackerKCF_create")
        return tr

    if n == "csrt":
        tr = _mk(legacy, "TrackerCSRT_create") if legacy else None
        if tr is None:
            tr = _mk(cv2, "TrackerCSRT_create")
        return tr

    raise ValueError(f"Unknown tracker type: {name}")


def clip_xywh(x, y, w, h, W, H):
    x = max(0, min(int(x), W - 1))
    y = max(0, min(int(y), H - 1))
    w = max(1, min(int(w), W - x))
    h = max(1, min(int(h), H - y))
    return x, y, w, h


# ---------------- Detection helpers ----------------
def best_cat_bbox_from_result(result, W: int, H: int, min_score: float) -> Optional[Tuple[int, int, int, int, float]]:
    """
    Returns (x, y, w, h, score) for best cat detection, or None.
    """
    best = None
    best_score = -1.0

    for det in result.detections:
        if not det.categories:
            continue
        c = det.categories[0]
        label = (c.category_name or "").lower()
        score = float(c.score)
        if label != "cat" or score < min_score:
            continue

        bb = det.bounding_box  # origin_x, origin_y, width, height (pixels)
        x = int(bb.origin_x)
        y = int(bb.origin_y)
        w = int(bb.width)
        h = int(bb.height)
        x, y, w, h = clip_xywh(x, y, w, h, W, H)

        if score > best_score:
            best_score = score
            best = (x, y, w, h, score)

    return best


def draw_overlay(bgr: np.ndarray, bbox_xywh: Optional[Tuple[int, int, int, int]], label: str):
    if not bbox_xywh:
        return
    x, y, w, h = bbox_xywh
    cv2.rectangle(bgr, (x, y), (x + w, y + h), (0, 255, 255), 2)  # yellow-ish
    cv2.putText(
        bgr,
        label,
        (x, max(20, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model", default="models/ssd_mobilenet_v2.tflite")
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--max-results", type=int, default=1)

    # Camera params
    ap.add_argument("--width", type=int, default=426)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--cam-fps", type=int, default=12)
    ap.add_argument("--quality", type=int, default=70)

    # Detector refresh
    ap.add_argument("--detect-every-n", type=int, default=12, help="12fps + 12 => ~1 detect/sec")

    # Tracker
    ap.add_argument("--tracker", default="mosse", choices=["mosse", "kcf", "csrt"])
    ap.add_argument("--track-fail-max", type=int, default=8, help="Drop tracker after N consecutive update failures")

    # Preview server / encoding
    ap.add_argument("--preview-host", default="0.0.0.0")
    ap.add_argument("--preview-port", type=int, default=8091)
    ap.add_argument("--preview-quality", type=int, default=60)
    ap.add_argument("--preview-every-n", type=int, default=1, help="Only send an encoded preview every N frames")

    args = ap.parse_args()

    # MediaPipe detector
    base_options = python.BaseOptions(model_asset_path=args.model)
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
    print(f"[CAT] Detect:  every {args.detect_every_n} frames (~{args.cam_fps/max(1,args.detect_every_n):.2f} Hz) thr={args.threshold}")
    print(f"[CAT] Track:   {args.tracker} (fail_max={args.track_fail_max})")
    print(f"[CAT] Preview: http://<PI_IP>:{args.preview_port}/")

    # Start camera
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

    tracker = None
    track_bbox: Optional[Tuple[int, int, int, int]] = None  # xywh
    track_fail = 0
    last_score = -1.0
    last_log = 0.0
    frame_i = 0

    try:
        for raw_jpg in mjpeg_jpegs_from_proc(proc):
            frame_i += 1

            bgr = decode_jpeg_to_bgr(raw_jpg)
            if bgr is None:
                continue
            H, W = bgr.shape[:2]

            # 1) Tracker update every frame (cheap-ish)
            if tracker is not None and track_bbox is not None:
                ok, bb = tracker.update(bgr)
                if ok:
                    x, y, w, h = bb
                    x, y, w, h = clip_xywh(x, y, w, h, W, H)
                    track_bbox = (x, y, w, h)
                    track_fail = 0
                else:
                    track_fail += 1
                    if track_fail >= args.track_fail_max:
                        tracker = None
                        track_bbox = None
                        track_fail = 0
                        last_score = -1.0

            # 2) Periodic detection to re-lock (or if no tracker)
            should_detect = (args.detect_every_n <= 1) or (frame_i % args.detect_every_n == 0) or (tracker is None)
            det_hit = False

            if should_detect:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect(mp_image)

                best = best_cat_bbox_from_result(result, W=W, H=H, min_score=args.threshold)
                if best is not None:
                    x, y, w, h, score = best
                    last_score = score
                    det_hit = True

                    # (Re)initialize tracker on new detection
                    tracker_new = create_tracker(args.tracker)
                    if tracker_new is not None and tracker_new.init(bgr, (x, y, w, h)):
                        tracker = tracker_new
                        track_bbox = (x, y, w, h)
                        track_fail = 0
                    else:
                        # If tracker can't init, still show detection bbox
                        tracker = None
                        track_bbox = (x, y, w, h)
                else:
                    # If detector sees no cat and tracker is gone, clear bbox
                    if tracker is None:
                        track_bbox = None
                        last_score = -1.0

            # 3) Draw overlay from tracker bbox if we have one
            label = "cat"
            if last_score >= 0:
                label = f"cat {last_score:.2f}"
            if det_hit:
                label += " (det)"
            elif tracker is not None:
                label += " (trk)"

            if track_bbox is not None:
                draw_overlay(bgr, track_bbox, label)

            # 4) Push preview (optionally decimated)
            if args.preview_every_n <= 1 or (frame_i % args.preview_every_n == 0):
                out_jpg = encode_bgr_to_jpeg(bgr, quality=args.preview_quality)
                if out_jpg:
                    framebuf.update(out_jpg)

            # 5) Rate-limited log
            now = time.time()
            if now - last_log >= 1.0:
                last_log = now
                if track_bbox is not None:
                    src = "trk" if tracker is not None else "box"
                    print(f"[CAT] {src} bbox={track_bbox} score={last_score:.2f}" if last_score >= 0 else f"[CAT] {src} bbox={track_bbox}")
                else:
                    print("[CAT] no cat")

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
