#!/usr/bin/env python3
"""
navigation_prototype.py

Minimal rpicam-vid MJPEG -> Python latest-frame buffer -> HTTP preview server.

Endpoints:
  - /stream.mjpg   multipart MJPEG stream
  - /snapshot.jpg  latest JPEG frame (or 503 if not ready)

No third-party deps (standard library only).
"""

import argparse
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn


class LatestFrame:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._seq = 0

    def set(self, jpeg_bytes: bytes) -> None:
        with self._lock:
            self._jpeg = jpeg_bytes
            self._seq += 1

    def get(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self._jpeg, self._seq


def run_rpicam_mjpeg_reader(cmd: list[str], latest: LatestFrame, stop: threading.Event) -> subprocess.Popen:
    """
    Spawn rpicam-vid producing MJPEG on stdout, parse JPEG frames, store only the latest.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # lets us SIGTERM the whole process group
        bufsize=0,
    )

    def reader() -> None:
        assert proc.stdout is not None
        buf = bytearray()
        SOI = b"\xff\xd8"
        EOI = b"\xff\xd9"

        while not stop.is_set():
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            buf.extend(chunk)

            # Extract as many complete JPEGs as are currently in the buffer
            while True:
                start = buf.find(SOI)
                if start == -1:
                    # keep buffer from growing without bound if stream is noisy
                    if len(buf) > 2_000_000:
                        buf.clear()
                    break

                end = buf.find(EOI, start + 2)
                if end == -1:
                    # keep a small tail in case SOI spans chunks
                    if start > 0:
                        del buf[:start]
                    break

                jpeg = bytes(buf[start : end + 2])
                latest.set(jpeg)
                del buf[: end + 2]

        stop.set()

    t = threading.Thread(target=reader, name="mjpeg_reader", daemon=True)
    t.start()
    return proc


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def make_handler(latest: LatestFrame, stop: threading.Event):
    class Handler(BaseHTTPRequestHandler):
        server_version = "NavPreview/1.0"

        def do_GET(self):
            if self.path == "/" or self.path == "/index.html":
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
                return

            if self.path == "/snapshot.jpg":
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
                return

            if self.path == "/stream.mjpg":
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
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Not found\n")

        def log_message(self, fmt, *args):
            # keep console quiet; uncomment if you want request logs
            # super().log_message(fmt, *args)
            return

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="rpicam-vid MJPEG -> HTTP preview")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    latest = LatestFrame()
    stop = threading.Event()

    cmd = [
        "rpicam-vid",
        "-t", "0",
        "--codec", "mjpeg",
        "--width", str(args.width),
        "--height", str(args.height),
        "--framerate", str(args.fps),
        "-o", "-",  # MJPEG to stdout
    ]

    proc = run_rpicam_mjpeg_reader(cmd, latest, stop)

    def shutdown(*_):
        stop.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(latest, stop))
    server.timeout = 0.25  # makes handle_request() return regularly

    try:
        while not stop.is_set():
            server.handle_request()
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        server.server_close()

        # terminate rpicam-vid process group cleanly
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
