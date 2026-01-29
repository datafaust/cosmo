#!/usr/bin/env python3
"""
navigation_prototype.py

Run rpicam-vid (MJPEG to stdout), grab the latest JPEG frame in Python,
draw a simple navigation debug overlay (ROI + L/C/R bars),
and serve it over HTTP.

Endpoints:
  - /             simple HTML page that shows the stream
  - /stream.mjpg  multipart MJPEG stream
  - /snapshot.jpg latest JPEG frame (or 503 if not ready)

Requires: numpy, opencv (already in your env).
"""

import argparse
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2
import numpy as np


JPEG_SOI = b"\xff\xd8"  # Start Of Image marker
JPEG_EOI = b"\xff\xd9"  # End Of Image marker


class LatestFrame:
    """Thread-safe storage for the most recent JPEG frame."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg = None
        self._seq = 0  # increments whenever we store a new frame

    def set(self, jpeg_bytes):
        with self._lock:
            self._jpeg = jpeg_bytes
            self._seq += 1

    def get(self):
        with self._lock:
            return self._jpeg, self._seq


def build_rpicam_cmd(args):
    """Build the rpicam-vid command that outputs MJPEG to stdout."""
    return [
        "rpicam-vid",
        "-t", "0",                 # run forever
        "--codec", "mjpeg",        # MJPEG frames
        "--width", str(args.width),
        "--height", str(args.height),
        "--framerate", str(args.fps),
        "-o", "-",                 # write to stdout
    ]


def overlay_nav_debug(jpeg_bytes, roi_frac, jpeg_quality):
    """
    Decode JPEG -> draw ROI box + L/C/R bars (+ simple zone edge counts) -> re-encode JPEG.
    Returns original JPEG if decode/encode fails.
    """
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jpeg_bytes

    h, w = frame.shape[:2]

    # ROI = bottom roi_frac of the image
    roi_frac = max(0.1, min(0.95, roi_frac))
    y0 = int(h * (1.0 - roi_frac))
    y1 = h - 1

    # Draw ROI rectangle
    cv2.rectangle(frame, (0, y0), (w - 1, y1), (0, 255, 255), 2)

    # Draw L/C/R vertical dividers inside ROI
    x1 = w // 3
    x2 = (2 * w) // 3
    cv2.line(frame, (x1, y0), (x1, y1), (0, 255, 255), 2)
    cv2.line(frame, (x2, y0), (x2, y1), (0, 255, 255), 2)

    # Compute a tiny "what nav sees" metric: edge pixel counts in each zone (within ROI)
    roi = frame[y0:h, 0:w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)

    # Count edge pixels per zone (lower count often means "more open")
    zL = int(np.count_nonzero(edges[:, 0:x1]))
    zC = int(np.count_nonzero(edges[:, x1:x2]))
    zR = int(np.count_nonzero(edges[:, x2:w]))

    # Put labels + counts at top of ROI
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    thick = 2
    y_text = max(25, y0 + 30)

    cv2.putText(frame, f"L:{zL}", (10, y_text), font, scale, (0, 255, 255), thick, cv2.LINE_AA)
    cv2.putText(frame, f"C:{zC}", (x1 + 10, y_text), font, scale, (0, 255, 255), thick, cv2.LINE_AA)
    cv2.putText(frame, f"R:{zR}", (x2 + 10, y_text), font, scale, (0, 255, 255), thick, cv2.LINE_AA)

    # Re-encode to JPEG
    ok, out = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        return jpeg_bytes

    return out.tobytes()


def start_rpicam_and_reader(cmd, latest, stop, roi_frac, jpeg_quality):
    """
    Start rpicam-vid and spawn a background thread that:
      - reads bytes from stdout
      - finds full JPEG frames using SOI/EOI markers
      - overlays ROI + L/C/R bars
      - stores only the most recent frame into `latest`
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # lets us signal the whole process group
        bufsize=0,               # unbuffered stdout
    )

    def reader_loop():
        assert proc.stdout is not None
        buffer = bytearray()

        while not stop.is_set():
            chunk = proc.stdout.read(4096)
            if not chunk:
                break  # process ended or pipe closed
            buffer.extend(chunk)

            # Keep extracting frames while a full JPEG exists in the buffer
            while True:
                start = buffer.find(JPEG_SOI)
                if start == -1:
                    if len(buffer) > 2_000_000:
                        buffer.clear()
                    break

                end = buffer.find(JPEG_EOI, start + 2)
                if end == -1:
                    if start > 0:
                        del buffer[:start]
                    break

                jpeg = bytes(buffer[start:end + 2])
                jpeg = overlay_nav_debug(jpeg, roi_frac=roi_frac, jpeg_quality=jpeg_quality)
                latest.set(jpeg)

                del buffer[:end + 2]

        stop.set()

    t = threading.Thread(target=reader_loop, name="mjpeg_reader", daemon=True)
    t.start()
    return proc


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """One thread per request."""
    daemon_threads = True


def make_handler(latest, stop):
    class Handler(BaseHTTPRequestHandler):
        server_version = "NavPreview/1.0"

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._serve_index()
                return

            if self.path == "/snapshot.jpg":
                self._serve_snapshot()
                return

            if self.path == "/stream.mjpg":
                self._serve_stream()
                return

            self._serve_404()

        def _serve_index(self):
            body = (
                b"<html><body>"
                b"<h3>Nav Preview</h3>"
                b"<p><a href='/stream.mjpg'>/stream.mjpg</a></p>"
                b"<p><a href='/snapshot.jpg'>/snapshot.jpg</a></p>"
                b"<img src='/stream.mjpg' />"
                b"</body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_snapshot(self):
            jpeg, _ = latest.get()
            if not jpeg:
                self.send_response(503)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"Camera not ready\n")
                return

            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.end_headers()
            self.wfile.write(jpeg)

        def _serve_stream(self):
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()

            last_seq = -1

            try:
                while not stop.is_set():
                    jpeg, seq = latest.get()
                    if not jpeg or seq == last_seq:
                        time.sleep(0.01)
                        continue

                    last_seq = seq
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(("Content-Length: %d\r\n\r\n" % len(jpeg)).encode("ascii"))
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")

            except (BrokenPipeError, ConnectionResetError):
                pass

        def _serve_404(self):
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Not found\n")

        def log_message(self, fmt, *args):
            return

    return Handler


def main():
    ap = argparse.ArgumentParser(description="rpicam-vid MJPEG -> HTTP preview (with ROI overlay)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)

    # Overlay controls
    ap.add_argument("--roi-frac", type=float, default=0.50, help="ROI is bottom fraction of frame (0.1..0.95)")
    ap.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality for re-encoded frames (1..100)")

    args = ap.parse_args()

    latest = LatestFrame()
    stop = threading.Event()

    cmd = build_rpicam_cmd(args)
    proc = start_rpicam_and_reader(
        cmd, latest, stop,
        roi_frac=args.roi_frac,
        jpeg_quality=args.jpeg_quality
    )

    def shutdown(*_ignored):
        stop.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(latest, stop))
    server.timeout = 0.25

    try:
        while not stop.is_set():
            server.handle_request()
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        server.server_close()

        # Stop rpicam-vid (process group)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
