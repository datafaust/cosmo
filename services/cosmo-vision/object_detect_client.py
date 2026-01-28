#!/usr/bin/env python3
"""
Pi → Server object-detect client (efficient, Pi 4 friendly)

- Captures low-res frames on the Pi
- Sends JPEG to your Windows server /object/detect every N frames
- Draws returned bounding boxes + labels
- Serves an MJPEG preview in your browser:
    http://<PI_IP>:8091/   (overlay stream)
    http://<PI_IP>:8091/raw.mjpg
    http://<PI_IP>:8091/stream.mjpg

Defaults are tuned to be light: 426x240 @ 12fps, detect 1 Hz.
"""

import argparse
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests


# ---------------- MJPEG helpers ----------------
BOUNDARY = b"--frame"


class MJPEGHandler(BaseHTTPRequestHandler):
    # set by main()
    state = None  # type: ignore

    def _send(self, code=200, ctype="text/html; charset=utf-8"):
        self.send_response(code)
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("Content-Type", ctype)
        self.end_headers()

    def do_GET(self):
        if self.path == "/":
            self._send(200, "text/html; charset=utf-8")
            html = f"""
<!doctype html>
<html>
<head><meta charset="utf-8"><title>Pi Object Detect Preview</title></head>
<body style="font-family: sans-serif;">
  <h3>Pi Object Detect Preview</h3>
  <p><b>Overlay:</b> <a href="/stream.mjpg">/stream.mjpg</a> &nbsp; | &nbsp;
     <b>Raw:</b> <a href="/raw.mjpg">/raw.mjpg</a></p>
  <img src="/stream.mjpg" style="max-width: 95vw; height: auto; border: 1px solid #ccc;" />
</body>
</html>
"""
            self.wfile.write(html.encode("utf-8"))
            return

        if self.path in ("/stream.mjpg", "/raw.mjpg"):
            is_raw = self.path == "/raw.mjpg"
            self._send(200, f"multipart/x-mixed-replace; boundary=frame")
            try:
                while True:
                    jpg = self.state.get_latest_jpeg(raw=is_raw)
                    if jpg is None:
                        time.sleep(0.05)
                        continue

                    self.wfile.write(BOUNDARY + b"\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    # throttle stream a bit (browser doesn't need full camera fps)
                    time.sleep(self.state.preview_sleep_s)
            except (BrokenPipeError, ConnectionResetError):
                return

        self._send(404, "text/plain; charset=utf-8")
        self.wfile.write(b"not found")


# ---------------- Camera sources ----------------
class CameraBase:
    def read_bgr(self) -> Optional[np.ndarray]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class CameraPicamera2(CameraBase):
    def __init__(self, width: int, height: int, fps: int):
        from picamera2 import Picamera2  # type: ignore

        self.picam2 = Picamera2()
        cfg = self.picam2.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},
            controls={"FrameRate": fps},
        )
        self.picam2.configure(cfg)
        self.picam2.start()
        # warmup
        time.sleep(0.2)

    def read_bgr(self) -> Optional[np.ndarray]:
        rgb = self.picam2.capture_array()
        if rgb is None:
            return None
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def close(self) -> None:
        try:
            self.picam2.stop()
        except Exception:
            pass


class CameraOpenCV(CameraBase):
    def __init__(self, device: int, width: int, height: int, fps: int):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        # Ask for MJPG if supported (reduces USB/capture overhead)
        try:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        self.cap.set(cv2.CAP_PROP_FPS, float(fps))

    def read_bgr(self) -> Optional[np.ndarray]:
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


def make_camera(width: int, height: int, fps: int, cv_device: int) -> CameraBase:
    # Prefer Picamera2 on Pi Camera Module; fallback to OpenCV /dev/videoX
    try:
        return CameraPicamera2(width, height, fps)
    except Exception:
        return CameraOpenCV(cv_device, width, height, fps)


# ---------------- Shared state ----------------
class SharedState:
    def __init__(self, preview_fps: float):
        self._lock = threading.Lock()
        self._raw_jpeg: Optional[bytes] = None
        self._overlay_jpeg: Optional[bytes] = None
        self.preview_sleep_s = 1.0 / max(1.0, preview_fps)

    def set_latest(self, raw_jpeg: bytes, overlay_jpeg: bytes) -> None:
        with self._lock:
            self._raw_jpeg = raw_jpeg
            self._overlay_jpeg = overlay_jpeg

    def get_latest_jpeg(self, raw: bool) -> Optional[bytes]:
        with self._lock:
            return self._raw_jpeg if raw else self._overlay_jpeg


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
            return list(self._dets), self._ts


# ---------------- Server query worker ----------------
def detector_worker(
    server_url: str,
    timeout_s: float,
    threshold: float,
    max_results: int,
    detect_every_n: int,
    frame_q: "LatestFrameQueue",
    det_state: DetectionState,
    stop_evt: threading.Event,
):
    sess = requests.Session()
    # Keep-alive helps a lot.
    sess.headers.update({"Connection": "keep-alive"})

    frame_i = 0
    while not stop_evt.is_set():
        item = frame_q.get_latest(block=True, timeout=0.25)
        if item is None:
            continue

        frame_i += 1
        # We only run detection every N frames (main loop still previews every frame)
        if detect_every_n > 1 and (frame_i % detect_every_n) != 0:
            continue

        jpg_bytes = item  # already JPEG
        try:
            files = {"image": ("frame.jpg", jpg_bytes, "image/jpeg")}
            data = {"threshold": str(threshold), "max_results": str(max_results)}
            r = sess.post(f"{server_url}/object/detect", files=files, data=data, timeout=timeout_s)
            if r.status_code != 200:
                det_state.update([])
                continue
            dets = r.json()
            # Expected: [{label, score, bbox_xyxy:[x0,y0,x1,y1]}]
            if not isinstance(dets, list):
                dets = []
            det_state.update(dets)
        except Exception:
            det_state.update([])
            continue


class LatestFrameQueue:
    """Single-slot queue: always keeps only the most recent frame (JPEG bytes)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._evt = threading.Event()
        self._latest: Optional[bytes] = None

    def put(self, jpg: bytes) -> None:
        with self._lock:
            self._latest = jpg
            self._evt.set()

    def get_latest(self, block: bool, timeout: float) -> Optional[bytes]:
        if block:
            if not self._evt.wait(timeout=timeout):
                return None
        with self._lock:
            jpg = self._latest
            self._latest = None
            self._evt.clear()
            return jpg


# ---------------- Drawing ----------------
def draw_detections(bgr: np.ndarray, dets: List[Dict[str, Any]]) -> np.ndarray:
    out = bgr  # draw in-place
    for d in dets:
        try:
            label = str(d.get("label", "obj"))
            score = float(d.get("score", 0.0))
            x0, y0, x1, y1 = d.get("bbox_xyxy", [0, 0, 0, 0])
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        except Exception:
            continue

        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0), 2)
        txt = f"{label} {score:.2f}"
        cv2.putText(out, txt, (x0, max(15, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    return out


def encode_jpeg(bgr: np.ndarray, quality: int) -> Optional[bytes]:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


# ---------------- Main ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True, help="e.g. http://192.168.1.50:8000")
    p.add_argument("--width", type=int, default=426)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--cam-fps", type=int, default=12)
    p.add_argument("--preview-fps", type=float, default=8.0, help="MJPEG stream throttle")
    p.add_argument("--quality", type=int, default=70, help="JPEG quality for uploads/preview")
    p.add_argument("--detect-every-n", type=int, default=12, help="run detection every N frames")
    p.add_argument("--threshold", type=float, default=0.45)
    p.add_argument("--max-results", type=int, default=3)
    p.add_argument("--timeout", type=float, default=2.0, help="HTTP timeout seconds")
    p.add_argument("--preview-port", type=int, default=8091)
    p.add_argument("--cv-device", type=int, default=0, help="OpenCV /dev/video index (fallback)")
    args = p.parse_args()

    server_url = args.server.rstrip("/")

    # Shared preview state + det state
    shared = SharedState(preview_fps=args.preview_fps)
    det_state = DetectionState()
    frame_q = LatestFrameQueue()
    stop_evt = threading.Event()

    # Start MJPEG server
    MJPEGHandler.state = shared
    httpd = ThreadingHTTPServer(("0.0.0.0", args.preview_port), MJPEGHandler)
    t_http = threading.Thread(target=httpd.serve_forever, daemon=True)
    t_http.start()
    print(f"[PREVIEW] http://<PI_IP>:{args.preview_port}/  (overlay=/stream.mjpg raw=/raw.mjpg)")

    # Start detector thread
    t_det = threading.Thread(
        target=detector_worker,
        args=(
            server_url,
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

    # Camera
    cam = make_camera(args.width, args.height, args.cam_fps, args.cv_device)
    print(f"[CAM] {args.width}x{args.height} @ {args.cam_fps}fps | detect-every-n={args.detect_every_n}")

    last_print = 0.0
    stale_s = 1.5  # how long we keep old boxes if server pauses

    try:
        while True:
            bgr = cam.read_bgr()
            if bgr is None:
                time.sleep(0.02)
                continue

            raw_jpg = encode_jpeg(bgr, args.quality)
            if raw_jpg is None:
                continue

            # Push latest frame to detector (single-slot, cheap)
            frame_q.put(raw_jpg)

            dets, ts = det_state.get()
            if dets and (time.time() - ts) <= stale_s:
                overlay_bgr = bgr.copy()
                draw_detections(overlay_bgr, dets)
            else:
                overlay_bgr = bgr

            overlay_jpg = encode_jpeg(overlay_bgr, args.quality)
            if overlay_jpg is None:
                continue

            shared.set_latest(raw_jpg, overlay_jpg)

            # Small periodic status
            now = time.time()
            if now - last_print > 2.0:
                last_print = now
                age = now - ts if ts else 999.0
                print(f"[STAT] dets={len(dets)} det_age={age:.2f}s")

            # Do NOT sleep here; camera read is your pacing.
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        try:
            cam.close()
        except Exception:
            pass
        try:
            httpd.shutdown()
        except Exception:
            pass
        print("[EXIT]")


if __name__ == "__main__":
    main()
