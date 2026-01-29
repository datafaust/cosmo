#!/usr/bin/env python3
"""
Pi → Server Object Detect Client (Pi 4 optimized, rpicam-vid source)

What it does
- Uses rpicam-vid (or libcamera-vid fallback) to capture MJPEG frames efficiently
- Sends JPEG frames to your server /object/detect every N frames
- Serves a lightweight MJPEG preview:
    http://<PI_IP>:8091/        (page with embedded overlay stream)
    http://<PI_IP>:8091/stream.mjpg   (overlay stream)
    http://<PI_IP>:8091/raw.mjpg      (raw camera stream)

Notes
- No mediapipe on the Pi is required (server does detection).
- Overlay stream is "raw" unless there are recent detections (keeps CPU low).
"""

import argparse
import io
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


# ---------------- MJPEG parsing ----------------
def mjpeg_frames(proc: subprocess.Popen, chunk_size: int = 8192, max_buf_bytes: int = 2_000_000):
    """
    Yields raw JPEG bytes from an MJPEG byte stream (stdout from rpicam-vid).
    """
    buf = bytearray()
    while True:
        chunk = proc.stdout.read(chunk_size)  # type: ignore[union-attr]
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

            jpg = bytes(buf[start : end + 2])
            del buf[: end + 2]
            yield jpg


# ---------------- Single-slot queues / state ----------------
class LatestFrameQueue:
    """Single-slot queue: always keeps only the most recent JPEG bytes."""

    def __init__(self):
        self._lock = threading.Lock()
        self._evt = threading.Event()
        self._latest: Optional[bytes] = None

    def put(self, jpg: bytes) -> None:
        with self._lock:
            self._latest = jpg
            self._evt.set()

    def get_latest(self, timeout: float) -> Optional[bytes]:
        if not self._evt.wait(timeout=timeout):
            return None
        with self._lock:
            jpg = self._latest
            self._latest = None
            self._evt.clear()
            return jpg


class DetectionState:
    def __init__(self):
        self._lock = threading.Lock()
        self._dets: List[Dict[str, Any]] = []
        self._ts = 0.0

    def update(self, dets: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._dets = dets
            self._ts = time.time()

    def get(self) -> Tuple[List[Dict[str, Any]], float]:
        with self._lock:
            return list(self._dets), float(self._ts)


class SharedState:
    def __init__(self, preview_fps: float):
        self._lock = threading.Lock()
        self._raw_jpg: Optional[bytes] = None
        self._overlay_jpg: Optional[bytes] = None
        self.preview_sleep_s = 1.0 / max(1.0, float(preview_fps))

    def set_latest(self, raw_jpg: bytes, overlay_jpg: bytes) -> None:
        with self._lock:
            self._raw_jpg = raw_jpg
            self._overlay_jpg = overlay_jpg

    def get_latest(self, raw: bool) -> Optional[bytes]:
        with self._lock:
            return self._raw_jpg if raw else self._overlay_jpg


# ---------------- Preview HTTP server ----------------
BOUNDARY = b"--frame"


class MJPEGHandler(BaseHTTPRequestHandler):
    state: SharedState = None  # type: ignore

    def log_message(self, fmt, *args):
        # silence default logging (keeps console clean)
        return

    def _send_headers(self, code: int, ctype: str):
        self.send_response(code)
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("Content-Type", ctype)
        self.end_headers()

    def do_GET(self):
        if self.path == "/":
            self._send_headers(200, "text/html; charset=utf-8")
            html = """
<!doctype html>
<html>
<head><meta charset="utf-8"><title>Pi Object Detect Preview</title></head>
<body style="font-family:sans-serif;margin:12px;">
  <h3>Pi Object Detect Preview</h3>
  <p>
    <b>Overlay:</b> <a href="/stream.mjpg">/stream.mjpg</a>
    &nbsp; | &nbsp;
    <b>Raw:</b> <a href="/raw.mjpg">/raw.mjpg</a>
  </p>
  <img src="/stream.mjpg" style="max-width:95vw;height:auto;border:1px solid #ccc;"/>
</body>
</html>
"""
            self.wfile.write(html.encode("utf-8"))
            return

        if self.path in ("/stream.mjpg", "/raw.mjpg"):
            is_raw = self.path == "/raw.mjpg"
            self._send_headers(200, "multipart/x-mixed-replace; boundary=frame")
            try:
                while True:
                    jpg = self.state.get_latest(raw=is_raw)
                    if jpg is None:
                        time.sleep(0.05)
                        continue

                    self.wfile.write(BOUNDARY + b"\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    time.sleep(self.state.preview_sleep_s)
            except (BrokenPipeError, ConnectionResetError):
                return

        self._send_headers(404, "text/plain; charset=utf-8")
        self.wfile.write(b"not found")


# ---------------- Drawing ----------------
def decode_bgr(jpg: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(jpg, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return bgr


def encode_jpeg(bgr: np.ndarray, quality: int) -> Optional[bytes]:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


def draw_detections(bgr: np.ndarray, dets: List[Dict[str, Any]]) -> None:
    for d in dets:
        try:
            label = str(d.get("label", "obj"))
            score = float(d.get("score", 0.0))
            x0, y0, x1, y1 = d.get("bbox_xyxy", [0, 0, 0, 0])
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        except Exception:
            continue

        cv2.rectangle(bgr, (x0, y0), (x1, y1), (0, 255, 0), 2)
        txt = f"{label} {score:.2f}"
        cv2.putText(
            bgr,
            txt,
            (x0, max(15, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )


# ---------------- Detector worker ----------------
def detector_worker(
    server_url: str,
    detect_path: str,
    timeout_s: float,
    threshold: float,
    max_results: int,
    detect_every_n: int,
    frame_q: LatestFrameQueue,
    det_state: DetectionState,
    stop_evt: threading.Event,
):
    sess = requests.Session()
    sess.headers.update({"Connection": "keep-alive"})

    n = 0
    detect_path = detect_path if detect_path.startswith("/") else ("/" + detect_path)
    url = server_url.rstrip("/") + detect_path

    while not stop_evt.is_set():
        jpg = frame_q.get_latest(timeout=0.25)
        if jpg is None:
            continue

        n += 1
        if detect_every_n > 1 and (n % detect_every_n) != 0:
            continue

        try:
            files = {"image": ("frame.jpg", jpg, "image/jpeg")}
            data = {"threshold": str(threshold), "max_results": str(max_results)}
            r = sess.post(url, files=files, data=data, timeout=timeout_s)
            if r.status_code != 200:
                det_state.update([])
                continue

            dets = r.json()
            if not isinstance(dets, list):
                dets = []
            det_state.update(dets)
        except Exception:
            det_state.update([])
            continue


# ---------------- rpicam-vid command ----------------
def pick_camera_cmd() -> str:
    for name in ("rpicam-vid", "libcamera-vid"):
        p = shutil.which(name)
        if p:
            return name
    raise SystemExit("Neither rpicam-vid nor libcamera-vid found. Install rpicam-apps/libcamera-apps.")


def start_rpicam_vid(width: int, height: int, fps: int, quality: int) -> subprocess.Popen:
    cam_bin = pick_camera_cmd()
    cmd = [
        cam_bin,
        "-t",
        "0",
        "--codec",
        "mjpeg",
        "--width",
        str(width),
        "--height",
        str(height),
        "--framerate",
        str(fps),
        "--quality",
        str(quality),
        "--nopreview",
        "-o",
        "-",
    ]
    # stderr can be noisy; keep it available for debugging if you want
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)


# ---------------- Main ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True, help="e.g. http://10.2.1.137:8000")
    p.add_argument("--detect-path", default="/object/detect", help="server detect endpoint path")
    p.add_argument("--width", type=int, default=426)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--cam-fps", type=int, default=12)
    p.add_argument("--cam-quality", type=int, default=70, help="rpicam-vid JPEG quality (affects raw stream + uploads)")
    p.add_argument("--preview-fps", type=float, default=8.0, help="MJPEG stream throttle (browser)")
    p.add_argument("--overlay-quality", type=int, default=75, help="JPEG quality for overlay stream (only when boxes exist)")
    p.add_argument("--detect-every-n", type=int, default=12, help="run detection every N frames")
    p.add_argument("--threshold", type=float, default=0.45)
    p.add_argument("--max-results", type=int, default=3)
    p.add_argument("--timeout", type=float, default=2.0)
    p.add_argument("--preview-port", type=int, default=8091)
    args = p.parse_args()

    server_url = args.server.rstrip("/")

    # Shared states
    shared = SharedState(preview_fps=args.preview_fps)
    det_state = DetectionState()
    frame_q = LatestFrameQueue()
    stop_evt = threading.Event()

    # Start preview server
    MJPEGHandler.state = shared
    httpd = ThreadingHTTPServer(("0.0.0.0", args.preview_port), MJPEGHandler)
    t_http = threading.Thread(target=httpd.serve_forever, daemon=True)
    t_http.start()
    print(f"[PREVIEW] http://<PI_IP>:{args.preview_port}/  (overlay=/stream.mjpg raw=/raw.mjpg)")

    # Start detector worker
    t_det = threading.Thread(
        target=detector_worker,
        args=(
            server_url,
            args.detect_path,
            args.timeout,
            args.threshold,
            args.max_results,
            args.detect_every_n,
            frame_q,
            det_state,
            stop_evt,
        ),
        daemon=True,
    )
    t_det.start()

    # Start camera capture (stdout MJPEG)
    proc = start_rpicam_vid(args.width, args.height, args.cam_fps, args.cam_quality)
    print(f"[CAM] {args.width}x{args.height} @ {args.cam_fps}fps | detect-every-n={args.detect_every_n}")
    print(f"[HTTP] POST {server_url}{args.detect_path} | threshold={args.threshold} max_results={args.max_results}")

    last_stat = 0.0
    stale_s = 1.5  # keep last boxes this long if server pauses

    try:
        for raw_jpg in mjpeg_frames(proc):
            # Feed detector (single-slot, cheap)
            frame_q.put(raw_jpg)

            dets, ts = det_state.get()
            now = time.time()

            # Overlay is raw unless we have fresh detections
            if dets and (now - ts) <= stale_s:
                bgr = decode_bgr(raw_jpg)
                if bgr is None:
                    shared.set_latest(raw_jpg, raw_jpg)
                    continue
                draw_detections(bgr, dets)
                overlay_jpg = encode_jpeg(bgr, args.overlay_quality) or raw_jpg
            else:
                overlay_jpg = raw_jpg

            shared.set_latest(raw_jpg, overlay_jpg)

            if now - last_stat > 2.0:
                last_stat = now
                age = (now - ts) if ts else 999.0
                print(f"[STAT] dets={len(dets)} det_age={age:.2f}s")
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()

        try:
            httpd.shutdown()
        except Exception:
            pass

        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

        print("[EXIT]")


if __name__ == "__main__":
    main()
