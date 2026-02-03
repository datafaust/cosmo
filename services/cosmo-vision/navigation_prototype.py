#!/usr/bin/env python3
"""
navigation_prototype.py (v2)

rpicam-vid MJPEG -> Python:
- Extract latest frame
- Run nav_decision_v2 decision (floor-likeness - k*edge)
- Overlay ROI/zones/patch + telemetry
- Serve MJPEG preview over HTTP
- Log per-decision-frame CSV
- (Optional) Send DRV,<throttle>,<turn> over UART to ESP32 with keepalive

Endpoints:
  - /             simple HTML page
  - /stream.mjpg  multipart MJPEG stream
  - /snapshot.jpg latest JPEG frame
"""

import argparse
import csv
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2
import numpy as np

from nav_decision_v2 import NavDecisionV2, NavHold


JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class LatestFrame:
    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg = None
        self._seq = 0
        self._last_metrics = None

    def set(self, jpeg_bytes, metrics=None):
        with self._lock:
            self._jpeg = jpeg_bytes
            self._seq += 1
            if metrics is not None:
                self._last_metrics = metrics

    def get(self):
        with self._lock:
            return self._jpeg, self._seq, self._last_metrics


class LatestCmd:
    def __init__(self):
        self._lock = threading.Lock()
        self.throttle = 0.0
        self.turn = 0.0

    def set(self, t, r):
        with self._lock:
            self.throttle = float(t)
            self.turn = float(r)

    def get(self):
        with self._lock:
            return float(self.throttle), float(self.turn)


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


def ensure_csv(csv_path, mode, fieldnames):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    if mode == "overwrite" or not os.path.exists(csv_path):
        f = open(csv_path, "w", newline="")
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        f.flush()
        return f, w

    # append
    f = open(csv_path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=fieldnames)
    return f, w


def draw_overlay(frame, metrics, jpeg_quality):
    # If no metrics yet, just return original frame re-encoded
    if not metrics:
        ok, out = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        return out.tobytes() if ok else None

    h, w = frame.shape[:2]
    y0 = metrics["roi_y0"]
    x1 = metrics["x1"]
    x2 = metrics["x2"]

    # ROI + zone dividers
    cv2.rectangle(frame, (0, y0), (w - 1, h - 1), (0, 255, 255), 2)
    cv2.line(frame, (x1, y0), (x1, h - 1), (0, 255, 255), 2)
    cv2.line(frame, (x2, y0), (x2, h - 1), (0, 255, 255), 2)

    # Floor patch box
    px0 = metrics["patch_x0"]
    py0 = metrics["patch_y0"]
    pw = metrics["patch_w"]
    ph = metrics["patch_h"]
    cv2.rectangle(frame, (px0, py0), (px0 + pw - 1, py0 + ph - 1), (255, 0, 0), 2)

    # Highlight chosen zone inside ROI
    best = metrics["best_zone"]
    if best == "L":
        xa, xb = 0, x1
    elif best == "C":
        xa, xb = x1, x2
    else:
        xa, xb = x2, w

    overlay = frame.copy()
    cv2.rectangle(overlay, (xa, y0), (xb - 1, h - 1), (0, 255, 255), -1)
    cv2.addWeighted(overlay, 0.20, frame, 0.80, 0, dst=frame)

    # Telemetry text
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thick = 2
    y_text = max(22, y0 + 24)

    floor = (metrics["floor_L"], metrics["floor_C"], metrics["floor_R"])
    edge = (metrics["edge_L"], metrics["edge_C"], metrics["edge_R"])
    open_ = (metrics["open_L"], metrics["open_C"], metrics["open_R"])

    line1 = f"BEST:{best} bias:{metrics['turn_bias']:+.1f} conf:{metrics['confidence']:.2f} status:{metrics['status']}"
    line2 = f"FLOOR  L:{floor[0]:.2f} C:{floor[1]:.2f} R:{floor[2]:.2f}  (ab<{metrics['ab_thresh']:.0f})"
    line3 = f"EDGE   L:{edge[0]:.3f} C:{edge[1]:.3f} R:{edge[2]:.3f}  (k={metrics['k_edge']:.2f})"
    line4 = f"OPEN   L:{open_[0]:.2f} C:{open_[1]:.2f} R:{open_[2]:.2f}  hold:{metrics['hold_remaining_ms']}ms"

    cv2.putText(frame, line1, (10, y_text), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(frame, line2, (10, y_text + 18), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(frame, line3, (10, y_text + 36), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(frame, line4, (10, y_text + 54), font, scale, (0, 0, 0), thick, cv2.LINE_AA)

    ok, out = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    return out.tobytes() if ok else None


def decision_to_drive(metrics, base_fwd, turn_gain, conf_drive_min):
    # Stop if blocked/low confidence
    if not metrics or metrics["status"] != "ok" or metrics["confidence"] < conf_drive_min:
        return 0.0, 0.0

    t = float(base_fwd)
    r = float(turn_gain) * float(metrics["turn_bias"])
    r = clamp(r, -1.0, 1.0)
    return t, r


def start_uart_threads(args, latest_cmd, stop):
    if not args.uart_enable:
        return None, None

    import serial

    ser = serial.Serial(args.uart_port, args.uart_baud, timeout=0.05, write_timeout=0.2)

    def drain_loop():
        # ESP is currently echoing bytes. If we never read, RX buffers can eventually fill.
        # This just discards anything coming back.
        while not stop.is_set():
            try:
                _ = ser.read(512)
            except Exception:
                break
            time.sleep(0.01)

    def send_loop():
        period = 1.0 / max(1.0, float(args.uart_hz))
        while not stop.is_set():
            t, r = latest_cmd.get()
            try:
                ser.write(f"DRV,{t:.2f},{r:.2f}\n".encode("ascii"))
            except Exception:
                break
            time.sleep(period)

        # try to stop on exit
        try:
            ser.write(b"STOP\n")
        except Exception:
            pass
        try:
            ser.close()
        except Exception:
            pass

    t_drain = threading.Thread(target=drain_loop, name="uart_drain", daemon=True)
    t_send = threading.Thread(target=send_loop, name="uart_send", daemon=True)
    t_drain.start()
    t_send.start()
    return t_drain, t_send


def start_rpicam_and_reader(cmd, latest, latest_cmd, stop, args, decider, csv_writer, csv_file):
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

        last_metrics = None
        frame_count = 0

        while not stop.is_set():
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
                del buffer[:end + 2]

                frame_count += 1

                # Decode for overlay + decision
                arr = np.frombuffer(jpeg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    latest.set(jpeg, last_metrics)
                    continue

                # Run decision only every N frames (reduces CPU + logging rate)
                if args.decimate <= 1 or (frame_count % args.decimate) == 0:
                    metrics = decider.analyze(frame)

                    # Add run-level fields for CSV
                    metrics_row = dict(metrics)
                    metrics_row["ts"] = time.time()
                    metrics_row["frame_count"] = frame_count
                    metrics_row["decimate"] = args.decimate

                    csv_writer.writerow(metrics_row)
                    csv_file.flush()

                    last_metrics = metrics

                    # Update motor command (optional)
                    t, r = decision_to_drive(
                        metrics,
                        base_fwd=args.base_fwd,
                        turn_gain=args.turn_gain,
                        conf_drive_min=args.conf_drive_min,
                    )
                    latest_cmd.set(t, r)

                # Overlay uses latest decision (even on non-decision frames)
                out_jpeg = draw_overlay(frame, last_metrics, jpeg_quality=args.jpeg_quality)
                latest.set(out_jpeg if out_jpeg else jpeg, last_metrics)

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
            self.send_response(404)
            self.end_headers()

        def _serve_index(self):
            body = (
                b"<html><body>"
                b"<h3>Nav Preview (v2)</h3>"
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
            jpeg, _, _ = latest.get()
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
                    jpeg, seq, _ = latest.get()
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

        def log_message(self, fmt, *args):
            return

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Nav preview + decision + CSV + optional UART to ESP32")

    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=15)  # 15 is usually plenty and cheaper than 30

    # Decision params
    ap.add_argument("--roi-frac", type=float, default=0.55)
    ap.add_argument("--patch-w-frac", type=float, default=0.22)
    ap.add_argument("--patch-h-frac", type=float, default=0.22)
    ap.add_argument("--ab-thresh", type=float, default=18.0)
    ap.add_argument("--edge1", type=int, default=80)
    ap.add_argument("--edge2", type=int, default=160)
    ap.add_argument("--k-edge", type=float, default=0.55)
    ap.add_argument("--open-min", type=float, default=0.20)
    ap.add_argument("--bias-mode", default="discrete", choices=["discrete", "continuous"])

    # Anti-thrash
    ap.add_argument("--hold-ms", type=int, default=450)
    ap.add_argument("--switch-margin", type=float, default=0.03)
    ap.add_argument("--conf-switch", type=float, default=0.06)
    ap.add_argument("--conf-drop", type=float, default=0.02)

    # Performance
    ap.add_argument("--decimate", type=int, default=2, help="Run decision every N frames (1=every frame)")

    # Overlay quality
    ap.add_argument("--jpeg-quality", type=int, default=80)

    # CSV logging
    ap.add_argument("--csv", default="/home/cosmo/cosmo/services/cosmo-vision/nav_logs/nav_frames.csv")
    ap.add_argument("--csv-mode", default="append", choices=["append", "overwrite"])

    # UART to ESP32 (optional)
    ap.add_argument("--uart-enable", action="store_true", help="Send DRV commands to ESP32 over UART")
    ap.add_argument("--uart-port", default="/dev/serial0")
    ap.add_argument("--uart-baud", type=int, default=115200)
    ap.add_argument("--uart-hz", type=float, default=10.0)

    # Drive mapping
    ap.add_argument("--base-fwd", type=float, default=0.14, help="Forward throttle when confident")
    ap.add_argument("--turn-gain", type=float, default=0.60, help="Multiply turn_bias by this to get turn command")
    ap.add_argument("--conf-drive-min", type=float, default=0.06, help="Below this confidence, send STOP")
    ap.add_argument("--run-seconds", type=float, default=0.0,
                help="If >0, exit after this many seconds (0 = run until Ctrl+C)")


    args = ap.parse_args()

    deadline = (time.time() + args.run_seconds) if args.run_seconds and args.run_seconds > 0 else None


    latest = LatestFrame()
    latest_cmd = LatestCmd()
    stop = threading.Event()

    # CSV
    fieldnames = [
        "ts", "frame_count", "decimate",
        "frame_id",
        "best_zone", "proposed_zone", "turn_bias", "confidence", "status",
        "floor_L", "floor_C", "floor_R",
        "edge_L", "edge_C", "edge_R",
        "open_L", "open_C", "open_R",
        "roi_y0", "roi_frac", "x1", "x2",
        "patch_x0", "patch_y0", "patch_w", "patch_h",
        "patch_w_frac", "patch_h_frac",
        "ab_thresh", "edge1", "edge2", "k_edge", "open_min",
        "held_zone", "hold_remaining_ms",
    ]
    csv_file, csv_writer = ensure_csv(args.csv, args.csv_mode, fieldnames)

    # Decision engine
    hold = NavHold(
        hold_ms=args.hold_ms,
        switch_margin=args.switch_margin,
        conf_switch=args.conf_switch,
        conf_drop=args.conf_drop,
    )
    decider = NavDecisionV2(
        roi_frac=args.roi_frac,
        patch_w_frac=args.patch_w_frac,
        patch_h_frac=args.patch_h_frac,
        ab_thresh=args.ab_thresh,
        edge1=args.edge1,
        edge2=args.edge2,
        k_edge=args.k_edge,
        open_min=args.open_min,
        bias_mode=args.bias_mode,
        hold=hold,
    )

    # UART threads (optional)
    start_uart_threads(args, latest_cmd, stop)

    # Camera process + reader
    cmd = build_rpicam_cmd(args)
    proc = start_rpicam_and_reader(cmd, latest, latest_cmd, stop, args, decider, csv_writer, csv_file)

    def shutdown(*_ignored):
        stop.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(latest, stop))
    server.timeout = 0.25

    print(f"[nav] Open http://{args.host}:{args.port}/  (or your Pi IP)")
    print(f"[nav] CSV: {args.csv} (mode={args.csv_mode})")
    if args.uart_enable:
        print(f"[nav] UART enabled: {args.uart_port} @ {args.uart_baud} (keepalive {args.uart_hz}Hz)")
        print("[nav] WARNING: motors will move if confidence is high. Keep it lifted or be ready to kill.")

    try:
        while not stop.is_set():
            if deadline and time.time() >= deadline:
                stop.set()
                break
            server.handle_request()

    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        try:
            server.server_close()
        except Exception:
            pass

        # Stop motors if we were controlling them
        if args.uart_enable:
            try:
                import serial
                ser = serial.Serial(args.uart_port, args.uart_baud, timeout=0.05, write_timeout=0.2)
                ser.write(b"STOP\n")
                ser.close()
            except Exception:
                pass

        # Stop rpicam-vid group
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

        try:
            csv_file.close()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
