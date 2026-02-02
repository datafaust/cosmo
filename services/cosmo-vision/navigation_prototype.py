#!/usr/bin/env python3
"""
navigation_prototype.py

Run rpicam-vid (MJPEG to stdout), grab the latest JPEG frame in Python,
run V2 "floor-likeness - edge penalty" nav decision per frame,
draw overlay telemetry, and serve it over HTTP.

Endpoints:
  - /             simple HTML page that shows the stream
  - /stream.mjpg  multipart MJPEG stream
  - /snapshot.jpg latest JPEG frame (or 503 if not ready)

Requires: numpy, opencv (already in your env).
"""

import argparse
import csv
import os
import select
import signal
import subprocess
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2
import numpy as np

import nav_decision_v2 as navv2


JPEG_SOI = b"\xff\xd8"  # Start Of Image marker
JPEG_EOI = b"\xff\xd9"  # End Of Image marker


class LatestFrame:
    """Thread-safe storage for the most recent JPEG frame."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg = None
        self._seq = 0

    def set(self, jpeg_bytes):
        with self._lock:
            self._jpeg = jpeg_bytes
            self._seq += 1

    def get(self):
        with self._lock:
            return self._jpeg, self._seq


class CSVLogger:
    """Append rows to a CSV file; write header if file doesn't exist."""

    def __init__(self, path, fieldnames, mode="append"):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)

        file_exists = self.path.exists()
        if mode == "overwrite":
            file_exists = False

        self._fh = open(self.path, "a" if mode == "append" else "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=fieldnames)

        if not file_exists:
            self._writer.writeheader()
            self._fh.flush()

        self._lock = threading.Lock()

    def write(self, row):
        with self._lock:
            self._writer.writerow(row)
            self._fh.flush()

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass


def build_rpicam_cmd(args):
    return [
        "rpicam-vid",
        "-t", "0",
        "--codec", "mjpeg",
        "--width", str(args.width),
        "--height", str(args.height),
        "--framerate", str(args.fps),
        "-o", "-",
    ]


def highlight_zone(frame, y0, h, w, x1, x2, best_zone, alpha=0.25):
    if best_zone == "L":
        xa, xb = 0, x1
    elif best_zone == "C":
        xa, xb = x1, x2
    else:
        xa, xb = x2, w

    overlay = frame.copy()
    cv2.rectangle(overlay, (xa, y0), (xb - 1, h - 1), (0, 255, 255), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)
    return frame


def overlay_nav_v2(jpeg_bytes, cfg, state, logger, frame_index, log_every, jpeg_quality):
    """
    Decode JPEG -> run V2 decision -> draw overlay -> log -> re-encode JPEG.
    Returns original JPEG if decode/encode fails.
    """
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jpeg_bytes

    metrics = navv2.compute_metrics(frame, cfg)
    decision = navv2.decide(metrics, cfg, state)

    h = metrics["h"]
    w = metrics["w"]
    y0 = metrics["y0"]
    y1 = metrics["y1"]
    x1 = metrics["x1"]
    x2 = metrics["x2"]

    # ROI + zone lines
    cv2.rectangle(frame, (0, y0), (w - 1, y1), (0, 255, 255), 2)
    cv2.line(frame, (x1, y0), (x1, y1), (0, 255, 255), 2)
    cv2.line(frame, (x2, y0), (x2, y1), (0, 255, 255), 2)

    # Floor patch box
    cv2.rectangle(
        frame,
        (metrics["patch_x0"], metrics["patch_y0"]),
        (metrics["patch_x1"] - 1, metrics["patch_y1"] - 1),
        (255, 0, 0),
        2,
    )

    # Highlight final chosen zone
    frame = highlight_zone(frame, y0, h, w, x1, x2, decision["best_zone"], alpha=0.22)

    # Telemetry (keep it readable / not too cluttered)
    font = cv2.FONT_HERSHEY_SIMPLEX
    y_text = max(25, y0 + 26)

    line1 = (
        f"BEST:{decision['best_zone']}  bias:{decision['turn_bias']:+.1f}  "
        f"conf:{decision['confidence']:.2f}  mode:{decision['mode']}"
    )
    cv2.putText(frame, line1, (10, y_text), font, 0.50, (0, 0, 0), 2, cv2.LINE_AA)

    line2 = (
        f"open L:{decision['open_L']:.2f} C:{decision['open_C']:.2f} R:{decision['open_R']:.2f}  "
        f"raw:{decision['raw_best']}/{decision['raw_conf']:.2f}"
    )
    cv2.putText(frame, line2, (10, y_text + 22), font, 0.48, (0, 0, 0), 2, cv2.LINE_AA)

    # Log row (every N frames)
    if logger and (frame_index % max(1, int(log_every)) == 0):
        row = {
            "ts": time.time(),
            "frame_i": frame_index,

            "best": decision["best_zone"],
            "bias": decision["turn_bias"],
            "confidence": decision["confidence"],
            "mode": decision["mode"],

            "raw_best": decision["raw_best"],
            "raw_conf": decision["raw_conf"],

            "open_L": decision["open_L"],
            "open_C": decision["open_C"],
            "open_R": decision["open_R"],

            "floor_L": metrics["floor_L"],
            "floor_C": metrics["floor_C"],
            "floor_R": metrics["floor_R"],

            "edge_L": metrics["edge_L"],
            "edge_C": metrics["edge_C"],
            "edge_R": metrics["edge_R"],

            "roi_y0": metrics["y0"],
            "patch_x0": metrics["patch_x0"],
            "patch_y0": metrics["patch_y0"],
            "patch_w": metrics["patch_x1"] - metrics["patch_x0"],
            "patch_h": metrics["patch_y1"] - metrics["patch_y0"],

            "mean_a": metrics["mean_a"],
            "mean_b": metrics["mean_b"],

            # config snapshot
            "roi_frac": cfg["roi_frac"],
            "patch_w_frac": cfg["patch_w_frac"],
            "patch_h_frac": cfg["patch_h_frac"],
            "ab_thresh": cfg["ab_thresh"],
            "edge1": cfg["edge1"],
            "edge2": cfg["edge2"],
            "k_edge": cfg["k_edge"],
            "conf_deadband": cfg["conf_deadband"],
            "conf_switch": cfg["conf_switch"],
            "hold_s": cfg["hold_s"],
            "open_min": cfg.get("open_min", 0.0),
        }
        logger.write(row)

    ok, out = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        return jpeg_bytes
    return out.tobytes()


def start_rpicam_and_reader(cmd, latest, stop, cfg, state, logger, log_every, jpeg_quality):
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        bufsize=0,
    )

    def reader_loop():
        assert proc.stdout is not None
        buffer = bytearray()
        frame_index = 0

        while not stop.is_set():
            # make stop responsive even if stdout is quiet
            r, _, _ = select.select([proc.stdout], [], [], 0.2)
            if stop.is_set():
                break
            if not r:
                continue

            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            buffer.extend(chunk)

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

                # Overlay + log
                jpeg = overlay_nav_v2(
                    jpeg,
                    cfg=cfg,
                    state=state,
                    logger=logger,
                    frame_index=frame_index,
                    log_every=log_every,
                    jpeg_quality=jpeg_quality,
                )

                latest.set(jpeg)
                frame_index += 1

                del buffer[:end + 2]

        stop.set()

    t = threading.Thread(target=reader_loop, name="mjpeg_reader", daemon=True)
    t.start()
    return proc


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def make_handler(latest, stop):
    class Handler(BaseHTTPRequestHandler):
        server_version = "NavPreview/2.0"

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
                b"<h3>Nav Preview (V2)</h3>"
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
    ap = argparse.ArgumentParser(description="rpicam-vid MJPEG -> HTTP preview (V2 decision + CSV logging)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)

    # JPEG
    ap.add_argument("--jpeg-quality", type=int, default=80)

    # V2 perception params
    ap.add_argument("--roi-frac", type=float, default=0.55)
    ap.add_argument("--patch-w-frac", type=float, default=0.22)
    ap.add_argument("--patch-h-frac", type=float, default=0.22)
    ap.add_argument("--ab-thresh", type=float, default=18.0)
    ap.add_argument("--edge1", type=int, default=80)
    ap.add_argument("--edge2", type=int, default=160)
    ap.add_argument("--k-edge", type=float, default=0.35)

    # Stability thresholds (recommended starts from your data)
    ap.add_argument("--conf-deadband", type=float, default=0.05)
    ap.add_argument("--conf-switch", type=float, default=0.10)
    ap.add_argument("--hold-s", type=float, default=0.50)

    # Optional "no corridor" gate (default OFF)
    ap.add_argument("--open-min", type=float, default=0.0)

    # CSV logging
    ap.add_argument("--log-csv", default=str(Path(__file__).resolve().parent / "nav_logs" / "nav_frames.csv"))
    ap.add_argument("--log-mode", choices=["append", "overwrite"], default="append")
    ap.add_argument("--log-every", type=int, default=1, help="log every N frames (1 = every frame)")

    args = ap.parse_args()

    cfg = {
        "roi_frac": args.roi_frac,
        "patch_w_frac": args.patch_w_frac,
        "patch_h_frac": args.patch_h_frac,
        "ab_thresh": args.ab_thresh,
        "edge1": args.edge1,
        "edge2": args.edge2,
        "k_edge": args.k_edge,
        "conf_deadband": args.conf_deadband,
        "conf_switch": args.conf_switch,
        "hold_s": args.hold_s,
        "open_min": args.open_min,
    }

    fieldnames = [
        "ts", "frame_i",
        "best", "bias", "confidence", "mode",
        "raw_best", "raw_conf",
        "open_L", "open_C", "open_R",
        "floor_L", "floor_C", "floor_R",
        "edge_L", "edge_C", "edge_R",
        "roi_y0", "patch_x0", "patch_y0", "patch_w", "patch_h",
        "mean_a", "mean_b",
        "roi_frac", "patch_w_frac", "patch_h_frac", "ab_thresh", "edge1", "edge2", "k_edge",
        "conf_deadband", "conf_switch", "hold_s", "open_min",
    ]
    logger = CSVLogger(args.log_csv, fieldnames=fieldnames, mode=args.log_mode)

    latest = LatestFrame()
    stop = threading.Event()
    state = {}  # nav state machine storage

    cmd = build_rpicam_cmd(args)
    proc = start_rpicam_and_reader(
        cmd, latest, stop,
        cfg=cfg,
        state=state,
        logger=logger,
        log_every=args.log_every,
        jpeg_quality=args.jpeg_quality,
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
        logger.close()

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



# #!/usr/bin/env python3
# """
# navigation_prototype.py

# Run rpicam-vid (MJPEG to stdout), grab the latest JPEG frame in Python,
# draw a simple navigation debug overlay (ROI + L/C/R bars),
# and serve it over HTTP.

# Endpoints:
#   - /             simple HTML page that shows the stream
#   - /stream.mjpg  multipart MJPEG stream
#   - /snapshot.jpg latest JPEG frame (or 503 if not ready)

# Requires: numpy, opencv (already in your env).
# """

# import argparse
# import os
# import signal
# import subprocess
# import threading
# import time
# from http.server import BaseHTTPRequestHandler, HTTPServer
# from socketserver import ThreadingMixIn

# import cv2
# import numpy as np


# JPEG_SOI = b"\xff\xd8"  # Start Of Image marker
# JPEG_EOI = b"\xff\xd9"  # End Of Image marker


# class LatestFrame:
#     """Thread-safe storage for the most recent JPEG frame."""

#     def __init__(self):
#         self._lock = threading.Lock()
#         self._jpeg = None
#         self._seq = 0  # increments whenever we store a new frame

#     def set(self, jpeg_bytes):
#         with self._lock:
#             self._jpeg = jpeg_bytes
#             self._seq += 1

#     def get(self):
#         with self._lock:
#             return self._jpeg, self._seq


# def build_rpicam_cmd(args):
#     """Build the rpicam-vid command that outputs MJPEG to stdout."""
#     return [
#         "rpicam-vid",
#         "-t", "0",                 # run forever
#         "--codec", "mjpeg",        # MJPEG frames
#         "--width", str(args.width),
#         "--height", str(args.height),
#         "--framerate", str(args.fps),
#         "-o", "-",                 # write to stdout
#     ]


# def overlay_nav_debug(jpeg_bytes, roi_frac, jpeg_quality):
#     """
#     Decode JPEG -> draw ROI box + L/C/R bars (+ simple zone edge counts) -> re-encode JPEG.
#     Returns original JPEG if decode/encode fails.
#     """
#     arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
#     frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
#     if frame is None:
#         return jpeg_bytes

#     h, w = frame.shape[:2]

#     # ROI = bottom roi_frac of the image
#     roi_frac = max(0.1, min(0.95, roi_frac))
#     y0 = int(h * (1.0 - roi_frac))
#     y1 = h - 1

#     # Draw ROI rectangle
#     cv2.rectangle(frame, (0, y0), (w - 1, y1), (0, 255, 255), 2)

#     # Draw L/C/R vertical dividers inside ROI
#     x1 = w // 3
#     x2 = (2 * w) // 3
#     cv2.line(frame, (x1, y0), (x1, y1), (0, 255, 255), 2)
#     cv2.line(frame, (x2, y0), (x2, y1), (0, 255, 255), 2)

#     # Compute a tiny "what nav sees" metric: edge pixel counts in each zone (within ROI)
#     roi = frame[y0:h, 0:w]
#     gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
#     edges = cv2.Canny(gray, 80, 160)

#     # Count edge pixels per zone (lower count often means "more open")
#     zL = int(np.count_nonzero(edges[:, 0:x1]))
#     zC = int(np.count_nonzero(edges[:, x1:x2]))
#     zR = int(np.count_nonzero(edges[:, x2:w]))

#     # Put labels + counts at top of ROI
#     font = cv2.FONT_HERSHEY_SIMPLEX
#     scale = 0.7
#     thick = 2
#     y_text = max(25, y0 + 30)

#     cv2.putText(frame, f"L:{zL}", (10, y_text), font, scale, (0, 255, 255), thick, cv2.LINE_AA)
#     cv2.putText(frame, f"C:{zC}", (x1 + 10, y_text), font, scale, (0, 255, 255), thick, cv2.LINE_AA)
#     cv2.putText(frame, f"R:{zR}", (x2 + 10, y_text), font, scale, (0, 255, 255), thick, cv2.LINE_AA)

#     # Re-encode to JPEG
#     ok, out = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
#     if not ok:
#         return jpeg_bytes

#     return out.tobytes()


# def start_rpicam_and_reader(cmd, latest, stop, roi_frac, jpeg_quality):
#     """
#     Start rpicam-vid and spawn a background thread that:
#       - reads bytes from stdout
#       - finds full JPEG frames using SOI/EOI markers
#       - overlays ROI + L/C/R bars
#       - stores only the most recent frame into `latest`
#     """
#     proc = subprocess.Popen(
#         cmd,
#         stdout=subprocess.PIPE,
#         stderr=subprocess.DEVNULL,
#         start_new_session=True,  # lets us signal the whole process group
#         bufsize=0,               # unbuffered stdout
#     )

#     def reader_loop():
#         assert proc.stdout is not None
#         buffer = bytearray()

#         while not stop.is_set():
#             chunk = proc.stdout.read(4096)
#             if not chunk:
#                 break  # process ended or pipe closed
#             buffer.extend(chunk)

#             # Keep extracting frames while a full JPEG exists in the buffer
#             while True:
#                 start = buffer.find(JPEG_SOI)
#                 if start == -1:
#                     if len(buffer) > 2_000_000:
#                         buffer.clear()
#                     break

#                 end = buffer.find(JPEG_EOI, start + 2)
#                 if end == -1:
#                     if start > 0:
#                         del buffer[:start]
#                     break

#                 jpeg = bytes(buffer[start:end + 2])
#                 jpeg = overlay_nav_debug(jpeg, roi_frac=roi_frac, jpeg_quality=jpeg_quality)
#                 latest.set(jpeg)

#                 del buffer[:end + 2]

#         stop.set()

#     t = threading.Thread(target=reader_loop, name="mjpeg_reader", daemon=True)
#     t.start()
#     return proc


# class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
#     """One thread per request."""
#     daemon_threads = True


# def make_handler(latest, stop):
#     class Handler(BaseHTTPRequestHandler):
#         server_version = "NavPreview/1.0"

#         def do_GET(self):
#             if self.path in ("/", "/index.html"):
#                 self._serve_index()
#                 return

#             if self.path == "/snapshot.jpg":
#                 self._serve_snapshot()
#                 return

#             if self.path == "/stream.mjpg":
#                 self._serve_stream()
#                 return

#             self._serve_404()

#         def _serve_index(self):
#             body = (
#                 b"<html><body>"
#                 b"<h3>Nav Preview</h3>"
#                 b"<p><a href='/stream.mjpg'>/stream.mjpg</a></p>"
#                 b"<p><a href='/snapshot.jpg'>/snapshot.jpg</a></p>"
#                 b"<img src='/stream.mjpg' />"
#                 b"</body></html>"
#             )
#             self.send_response(200)
#             self.send_header("Content-Type", "text/html; charset=utf-8")
#             self.send_header("Content-Length", str(len(body)))
#             self.end_headers()
#             self.wfile.write(body)

#         def _serve_snapshot(self):
#             jpeg, _ = latest.get()
#             if not jpeg:
#                 self.send_response(503)
#                 self.send_header("Content-Type", "text/plain; charset=utf-8")
#                 self.end_headers()
#                 self.wfile.write(b"Camera not ready\n")
#                 return

#             self.send_response(200)
#             self.send_header("Content-Type", "image/jpeg")
#             self.send_header("Content-Length", str(len(jpeg)))
#             self.end_headers()
#             self.wfile.write(jpeg)

#         def _serve_stream(self):
#             self.send_response(200)
#             self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
#             self.send_header("Pragma", "no-cache")
#             self.send_header("Connection", "close")
#             self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
#             self.end_headers()

#             last_seq = -1

#             try:
#                 while not stop.is_set():
#                     jpeg, seq = latest.get()
#                     if not jpeg or seq == last_seq:
#                         time.sleep(0.01)
#                         continue

#                     last_seq = seq
#                     self.wfile.write(b"--frame\r\n")
#                     self.wfile.write(b"Content-Type: image/jpeg\r\n")
#                     self.wfile.write(("Content-Length: %d\r\n\r\n" % len(jpeg)).encode("ascii"))
#                     self.wfile.write(jpeg)
#                     self.wfile.write(b"\r\n")

#             except (BrokenPipeError, ConnectionResetError):
#                 pass

#         def _serve_404(self):
#             self.send_response(404)
#             self.send_header("Content-Type", "text/plain; charset=utf-8")
#             self.end_headers()
#             self.wfile.write(b"Not found\n")

#         def log_message(self, fmt, *args):
#             return

#     return Handler


# def main():
#     ap = argparse.ArgumentParser(description="rpicam-vid MJPEG -> HTTP preview (with ROI overlay)")
#     ap.add_argument("--host", default="0.0.0.0")
#     ap.add_argument("--port", type=int, default=8080)
#     ap.add_argument("--width", type=int, default=640)
#     ap.add_argument("--height", type=int, default=480)
#     ap.add_argument("--fps", type=int, default=30)

#     # Overlay controls
#     ap.add_argument("--roi-frac", type=float, default=0.50, help="ROI is bottom fraction of frame (0.1..0.95)")
#     ap.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality for re-encoded frames (1..100)")

#     args = ap.parse_args()

#     latest = LatestFrame()
#     stop = threading.Event()

#     cmd = build_rpicam_cmd(args)
#     proc = start_rpicam_and_reader(
#         cmd, latest, stop,
#         roi_frac=args.roi_frac,
#         jpeg_quality=args.jpeg_quality
#     )

#     def shutdown(*_ignored):
#         stop.set()

#     signal.signal(signal.SIGINT, shutdown)
#     signal.signal(signal.SIGTERM, shutdown)

#     server = ThreadingHTTPServer((args.host, args.port), make_handler(latest, stop))
#     server.timeout = 0.25

#     try:
#         while not stop.is_set():
#             server.handle_request()
#     except KeyboardInterrupt:
#         stop.set()
#     finally:
#         stop.set()
#         server.server_close()

#         # Stop rpicam-vid (process group)
#         try:
#             os.killpg(proc.pid, signal.SIGTERM)
#         except ProcessLookupError:
#             pass

#         try:
#             proc.wait(timeout=2.0)
#         except subprocess.TimeoutExpired:
#             try:
#                 os.killpg(proc.pid, signal.SIGKILL)
#             except ProcessLookupError:
#                 pass

#     return 0


# if __name__ == "__main__":
#     raise SystemExit(main())
