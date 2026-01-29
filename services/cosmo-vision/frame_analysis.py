#!/usr/bin/env python3
"""
frame_analysis.py

Capture ONE frame from rpicam-vid (MJPEG to stdout).

If a GUI display is available, preview via OpenCV window.
If headless (no DISPLAY), save the frame and serve it over HTTP briefly so you can view it in a browser.

Requires: numpy, opencv (you already have opencv-contrib-python)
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
        # Stop rpicam-vid cleanly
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


def preview_with_opencv(jpeg_bytes):
    img = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("OpenCV failed to decode JPEG.")
    cv2.imshow("frame_analysis - press any key to close", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def serve_once(jpeg_bytes, host, port, timeout_s):
    # Serve / (html) and /frame.jpg (the image), then exit after one image request or timeout.
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = (
                    b"<html><body>"
                    b"<h3>Captured Frame</h3>"
                    b"<p><a href='/frame.jpg'>/frame.jpg</a></p>"
                    b"<img src='/frame.jpg' />"
                    b"</body></html>"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/frame.jpg":
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg_bytes)))
                self.end_headers()
                self.wfile.write(jpeg_bytes)

                # Mark that the frame was served (so we can exit)
                self.server._served_frame = True
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, fmt, *args):
            return

    httpd = HTTPServer((host, port), Handler)
    httpd.timeout = 0.25
    httpd._served_frame = False

    print(f"[frame_analysis] Headless preview: open http://{host}:{port}/")
    print(f"[frame_analysis] Will exit after you load /frame.jpg once, or after {timeout_s}s.")

    deadline = time.time() + timeout_s
    while time.time() < deadline and not httpd._served_frame:
        httpd.handle_request()

    httpd.server_close()


def main():
    ap = argparse.ArgumentParser(description="Capture and preview one frame from rpicam-vid")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--save", default="/tmp/frame.jpg", help="Where to save the captured JPEG")
    ap.add_argument("--preview-host", default="0.0.0.0", help="Host for headless HTTP preview")
    ap.add_argument("--preview-port", type=int, default=8090, help="Port for headless HTTP preview")
    ap.add_argument("--preview-seconds", type=float, default=60.0, help="How long to keep HTTP preview alive")
    args = ap.parse_args()

    jpeg = capture_one_jpeg(args.width, args.height, args.fps, args.timeout)

    # Save always (useful for analysis steps later)
    with open(args.save, "wb") as f:
        f.write(jpeg)
    print(f"[frame_analysis] Saved: {args.save}")

    # If DISPLAY exists, try OpenCV window. Otherwise do HTTP preview.
    if os.environ.get("DISPLAY"):
        preview_with_opencv(jpeg)
    else:
        serve_once(jpeg, args.preview_host, args.preview_port, args.preview_seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
