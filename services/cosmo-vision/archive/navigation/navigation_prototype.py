#!/usr/bin/env python3
"""
navigation_prototype.py (v2.2)

MJPEG -> decision -> overlay -> HTTP stream
+ CSV log on decision frames
+ Optional UART DRV keepalive to ESP32, with a stale-command STOP
+ Optional UART ToF grid reception and forward obstacle gate

Endpoints:
  - /             simple HTML page
  - /stream.mjpg  multipart MJPEG stream
  - /snapshot.jpg latest JPEG frame
"""

import argparse
import csv
import json
import os
import signal
import statistics
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2
import numpy as np

from nav_decision_v2 import NavDecisionV2, NavHold
from nav_controller_v1 import NavControllerV1
from tof_obstacle import LatestTof, TofObstacle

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
        self._last_ctrl = None
        self._last_tof = None

    def set(self, jpeg_bytes, metrics=None, ctrl=None, tof=None):
        with self._lock:
            self._jpeg = jpeg_bytes
            self._seq += 1
            if metrics is not None:
                self._last_metrics = metrics
            if ctrl is not None:
                self._last_ctrl = ctrl
            if tof is not None:
                self._last_tof = tof

    def get(self):
        with self._lock:
            return self._jpeg, self._seq, self._last_metrics, self._last_ctrl, self._last_tof


class LatestCmd:
    def __init__(self):
        self._lock = threading.Lock()
        self.throttle = 0.0
        self.turn = 0.0
        self.updated_at = None

    def set(self, t, r):
        with self._lock:
            self.throttle = float(t)
            self.turn = float(r)
            self.updated_at = time.monotonic()

    def get(self):
        with self._lock:
            return float(self.throttle), float(self.turn), self.updated_at


def uart_command(latest_cmd, stale_ms):
    t, r, updated_at = latest_cmd.get()
    if updated_at is None or (time.monotonic() - updated_at) * 1000 > stale_ms:
        return b"STOP\n"
    return f"DRV,{t:.2f},{r:.2f}\n".encode("ascii")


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

    with open(csv_path, newline="") as existing:
        if next(csv.reader(existing), []) != fieldnames:
            raise ValueError("CSV header differs; use --csv-mode overwrite or a new --csv path")
    f = open(csv_path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=fieldnames)
    return f, w


class TofCoverageDiagnostics:
    """Write center-coverage transitions and optionally bounded frame samples."""

    FIELDS = (
        "event", "observed_unix_ms", "mono_ms", "episode", "stamp", "age_ms",
        "tof_state", "tof_reason", "valid_zones", "center_valid", "center_near",
        "center_missing", "floor_rows_valid", "floor_rows_mask",
        "floor_reference_mask", "center_near_rows_mask", "center_missing_rows_mask",
        "cmd_t", "cmd_r", "mode", "distances_mm", "statuses", "valid",
        "uart_command",
    )

    def __init__(self, writer, csv_file, sample_limit=0, min_floor_mm=250):
        self.writer = writer
        self.csv_file = csv_file
        self.lock = threading.Lock()
        self.previous_frame = None
        self.last_reason = None
        self.awaiting_recovery = False
        self.episode = 0
        self.pending_uart = None
        self.sample_limit = sample_limit
        self.samples_written = 0
        self.last_sample_stamp = None
        self.min_floor_mm = min_floor_mm
        self.enabled = True

    def _record(self, event, snapshot, info, throttle, turn, mode, mono_ms,
                observed_unix_ms):
        frame, age_ms, stamp = snapshot
        distances_json = statuses_json = valid_json = ""
        floor_reference_mask = None
        if frame is not None and len(frame[0]) == len(frame[1]) == 64:
            distances, statuses = frame
            # Keep this predicate identical to TofObstacle.evaluate().
            valid = [int(statuses[i] in (5, 6, 9) and 30 <= distances[i] <= 4000)
                     for i in range(64)]
            distances_json = json.dumps(distances, separators=(",", ":"))
            statuses_json = json.dumps(statuses, separators=(",", ":"))
            valid_json = json.dumps(valid, separators=(",", ":"))
            floor_reference_mask = 0
            for row in range(8):
                sides = [distances[row * 8 + col] for col in (0, 1, 6, 7)
                         if valid[row * 8 + col]]
                if len(sides) >= 2 and statistics.median(sides) >= self.min_floor_mm:
                    floor_reference_mask |= 1 << row
        row = {
            "event": event, "observed_unix_ms": observed_unix_ms,
            "mono_ms": mono_ms, "episode": self.episode,
            "stamp": stamp, "age_ms": age_ms, "tof_state": info.get("state"),
            "tof_reason": info.get("reason"), "valid_zones": info.get("valid_zones"),
            "center_valid": info.get("center_valid"), "cmd_t": throttle,
            "center_near": info.get("center_near"),
            "center_missing": info.get("center_missing"),
            "floor_rows_valid": info.get("floor_rows_valid"),
            "floor_rows_mask": info.get("floor_rows_mask"),
            "floor_reference_mask": floor_reference_mask,
            "center_near_rows_mask": info.get("center_near_rows_mask"),
            "center_missing_rows_mask": info.get("center_missing_rows_mask"),
            "cmd_r": turn, "mode": mode, "distances_mm": distances_json,
            "statuses": statuses_json, "valid": valid_json,
        }
        try:
            self.writer.writerow(row)
            self.csv_file.flush()
        except (OSError, ValueError, csv.Error):
            self.enabled = False
            return None
        return row

    def observe(self, snapshot, info, throttle, turn, mode):
        if not self.enabled:
            return
        reason = info.get("reason")
        frame, _, stamp = snapshot
        mono_ms = int(time.monotonic() * 1000)
        observed_unix_ms = int(time.time() * 1000)
        with self.lock:
            if reason == "insufficient_center_coverage" and self.last_reason != reason:
                self.episode += 1
                if self.previous_frame is not None and self.previous_frame[0][2] != stamp:
                    previous = self.previous_frame
                    self._record("before", *previous)
                row = self._record("coverage_invalid", snapshot, info, throttle, turn,
                                   mode, mono_ms, observed_unix_ms)
                self.pending_uart = row
                self.awaiting_recovery = True
            elif self.awaiting_recovery and info.get("state") == "ready":
                row = self._record("recovered", snapshot, info, throttle, turn,
                                   mode, mono_ms, observed_unix_ms)
                self.pending_uart = row
                self.awaiting_recovery = False
            self.last_reason = reason
            if frame is not None and len(frame[0]) == len(frame[1]) == 64:
                if (self.samples_written < self.sample_limit
                        and stamp != self.last_sample_stamp):
                    if self._record("sample", snapshot, info, throttle, turn, mode,
                                    mono_ms, observed_unix_ms) is not None:
                        self.samples_written += 1
                        self.last_sample_stamp = stamp
                if self.previous_frame is None or self.previous_frame[0][2] != stamp:
                    # Preserve the observed frame even if a caller reuses its lists.
                    saved_frame = (frame[0].copy(), frame[1].copy())
                    self.previous_frame = ((saved_frame, snapshot[1], stamp), info.copy(),
                                           throttle, turn, mode, mono_ms, observed_unix_ms)

    def uart_sent(self, command):
        if not self.enabled:
            return
        with self.lock:
            if self.pending_uart is None:
                return
            row = {key: value for key, value in self.pending_uart.items()
                   if key not in ("distances_mm", "statuses", "valid")}
            row["event"] = "uart_sent"
            row["mono_ms"] = int(time.monotonic() * 1000)
            row["uart_command"] = command.decode("ascii").strip()
            try:
                self.writer.writerow(row)
                self.csv_file.flush()
            except (OSError, ValueError, csv.Error):
                self.enabled = False
            self.pending_uart = None


def draw_overlay(frame, metrics, ctrl_info, tof_info, jpeg_quality):
    h, w = frame.shape[:2]

    if metrics:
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

        # Highlight chosen zone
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

    # Text
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thick = 2

    y_text = 22 if not metrics else max(22, metrics["roi_y0"] + 24)

    mode = ctrl_info["mode"] if ctrl_info else "n/a"
    reason = ctrl_info["reason"] if ctrl_info else "n/a"
    cmd_t = ctrl_info["cmd_t"] if ctrl_info else 0.0
    cmd_r = ctrl_info["cmd_r"] if ctrl_info else 0.0

    tof_info = tof_info or {}
    age = tof_info.get("age_ms")
    tof_txt = (f"TOF {tof_info.get('state', 'disabled')} "
               f"age:{int(age) if age is not None else '-'}ms "
               f"obstacle:{int(bool(tof_info.get('obstacle')))} "
               f"candidate:{int(bool(tof_info.get('candidate')))} "
               f"near:{tof_info.get('nearest_mm') or '-'}mm "
               f"corridor:{tof_info.get('corridor_mm') or '-'}mm "
               f"floor:{tof_info.get('floor_mm') or '-'}mm")

    if metrics:
        line1 = (
            f"MODE:{mode}  cmd t={cmd_t:+.2f} r={cmd_r:+.2f}  "
            f"BEST:{metrics['best_zone']} conf:{metrics['confidence']:.2f} "
            f"best_open:{metrics['best_open']:.2f} status:{metrics['status']} ({reason})"
        )
        line2 = (
            f"OPEN   L:{metrics['open_L']:.2f} C:{metrics['open_C']:.2f} R:{metrics['open_R']:.2f} "
            f"spread:{metrics['open_spread']:.3f}  hold:{metrics['hold_remaining_ms']}ms"
        )
        line3 = (
            f"FLOOR  L:{metrics['floor_L']:.2f} C:{metrics['floor_C']:.2f} R:{metrics['floor_R']:.2f} "
            f"(ab<{metrics['ab_thresh']:.0f})"
        )
        line4 = (
            f"EDGE   L:{metrics['edge_L']:.3f} C:{metrics['edge_C']:.3f} R:{metrics['edge_R']:.3f} "
            f"all:{metrics['edge_all']:.3f} (k={metrics['k_edge']:.2f})"
        )
        line5 = tof_txt
    else:
        line1 = f"MODE:{mode} cmd t={cmd_t:+.2f} r={cmd_r:+.2f} ({reason})"
        line2 = "waiting for first decision..."
        line3 = ""
        line4 = ""
        line5 = tof_txt

    cv2.putText(frame, line1, (10, y_text), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(frame, line2, (10, y_text + 18), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    if line3:
        cv2.putText(frame, line3, (10, y_text + 36), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    if line4:
        cv2.putText(frame, line4, (10, y_text + 54), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    if line5:
        cv2.putText(frame, line5, (10, y_text + 72), font, scale, (0, 0, 0), thick, cv2.LINE_AA)

    ok, out = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    return out.tobytes() if ok else None


def start_uart_threads(args, latest_cmd, latest_tof, stop, tof_diagnostics=None):
    if not args.uart_enable:
        return None, None, None

    import serial
    ser = serial.Serial(args.uart_port, args.uart_baud, timeout=0.05, write_timeout=0.2)

    def rx_loop():
        buf = bytearray()
        while not stop.is_set():
            try:
                chunk = ser.read(256)
            except Exception:
                break
            if chunk:
                buf.extend(chunk)
                if len(buf) > 8192:
                    buf.clear()
                    latest_tof.mark_invalid()
                while b"\n" in buf:
                    line, _, remainder = buf.partition(b"\n")
                    buf = bytearray(remainder)
                    if not line.startswith(b"TOF,"):
                        continue
                    try:
                        latest_tof.update_line(line.decode("ascii"))
                    except UnicodeError:
                        latest_tof.mark_invalid()
                    except ValueError:
                        continue
            time.sleep(0.005)

    def send_loop():
        period = 1.0 / max(1.0, float(args.uart_hz))
        while not stop.is_set():
            try:
                command = uart_command(latest_cmd, args.cmd_stale_ms)
                written = ser.write(command)
            except Exception:
                break
            if tof_diagnostics is not None and written == len(command):
                tof_diagnostics.uart_sent(command)
            time.sleep(period)

        try:
            ser.write(b"STOP\n")
        except Exception:
            pass
        try:
            ser.close()
        except Exception:
            pass

    t_rx = threading.Thread(target=rx_loop, name="uart_rx", daemon=True)
    t_send = threading.Thread(target=send_loop, name="uart_send", daemon=True)
    t_rx.start()
    t_send.start()
    return ser, t_rx, t_send


def start_rpicam_and_reader(cmd, latest, latest_cmd, latest_tof, detector, stop, args, decider, controller, csv_writer, csv_file, tof_diagnostics=None):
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
        last_ctrl = {"mode": "drive", "reason": "init", "cmd_t": 0.0, "cmd_r": 0.0}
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

                arr = np.frombuffer(jpeg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                tof_snapshot = latest_tof.snapshot() if args.tof_enable else None
                tof_info = (detector.evaluate(tof_snapshot) if args.tof_enable
                            else {"state": "disabled", "age_ms": None, "obstacle": False})

                if frame is None:
                    latest.set(jpeg, last_metrics, last_ctrl, tof=tof_info)
                    continue

                new_metrics = None
                if args.decimate <= 1 or (frame_count % args.decimate) == 0:
                    new_metrics = decider.analyze(frame)
                    last_metrics = new_metrics

                # controller runs every frame using latest metrics (escape timing)
                t_cmd, r_cmd, ctrl_info = controller.update(last_metrics, tof=tof_info)
                latest_cmd.set(t_cmd, r_cmd)
                last_ctrl = ctrl_info
                if tof_diagnostics is not None:
                    tof_diagnostics.observe(tof_snapshot, tof_info, t_cmd, r_cmd, ctrl_info["mode"])

                if new_metrics is not None:
                    row = dict(new_metrics)
                    row["ts"] = time.time()
                    row["frame_count"] = frame_count
                    row["decimate"] = args.decimate
                    row["cmd_t"] = float(t_cmd)
                    row["cmd_r"] = float(r_cmd)
                    row["mode"] = ctrl_info["mode"]
                    row["reason"] = ctrl_info["reason"]
                    row["blocked_streak"] = ctrl_info["blocked_streak"]
                    row["escape_dir"] = ctrl_info["escape_dir"]

                    for key in ("state", "reason", "age_ms", "obstacle", "candidate",
                                "nearest_mm", "corridor_mm", "floor_mm", "cluster_zones",
                                "valid_zones", "center_valid", "center_near",
                                "center_missing", "floor_rows_valid", "floor_rows_required",
                                "floor_rows_mask",
                                "center_near_rows_mask", "center_missing_rows_mask"):
                        value = tof_info.get(key)
                        row["tof_" + key] = "" if value is None else value

                    csv_writer.writerow(row)
                    csv_file.flush()

                out_jpeg = draw_overlay(frame, last_metrics, last_ctrl, tof_info, jpeg_quality=args.jpeg_quality)
                latest.set(out_jpeg if out_jpeg else jpeg, last_metrics, last_ctrl, tof=tof_info)

        stop.set()

    t = threading.Thread(target=reader_loop, name="mjpeg_reader", daemon=True)
    t.start()
    return proc


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def make_handler(latest, stop):
    class Handler(BaseHTTPRequestHandler):
        server_version = "NavPreview/2.2"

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
                b"<h3>Nav Preview (v2.2)</h3>"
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
            jpeg, _, _, _, _ = latest.get()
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
                    jpeg, seq, _, _, _ = latest.get()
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
    ap.add_argument("--fps", type=int, default=15)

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
    ap.add_argument("--decimate", type=int, default=2)

    # Overlay quality
    ap.add_argument("--jpeg-quality", type=int, default=80)

    # CSV logging
    ap.add_argument("--csv", default="/home/cosmo/cosmo/services/cosmo-vision/nav_logs/nav_frames.csv")
    ap.add_argument("--csv-mode", default="append", choices=["append", "overwrite"])
    ap.add_argument("--tof-diag-csv", default=None,
                    help="Optional transition-only ToF diagnostic CSV path")
    ap.add_argument("--tof-diag-samples", type=int, default=0,
                    help="Also record at most this many distinct observed ToF frames")

    # UART to ESP32
    ap.add_argument("--uart-enable", action="store_true")
    ap.add_argument("--uart-port", default="/dev/serial0")
    ap.add_argument("--uart-baud", type=int, default=115200)
    ap.add_argument("--uart-hz", type=float, default=10.0)
    ap.add_argument("--cmd-stale-ms", type=int, default=400,
                    help="Send STOP if navigation has not updated the command within this many ms")

    # Controller / drive mapping
    ap.add_argument("--base-fwd", type=float, default=0.14)
    ap.add_argument("--turn-gain", type=float, default=0.60)
    ap.add_argument("--conf-turn-min", type=float, default=0.10)
    ap.add_argument("--forward-open-min", type=float, default=0.20)
    ap.add_argument("--blocked-streak-n", type=int, default=3)

    # Escape (vision + optional ToF)
    ap.add_argument("--escape-enable", action="store_true")
    ap.add_argument("--escape-back-t", type=float, default=-0.16,
                    help="Reverse throttle (negative value)")
    ap.add_argument("--escape-back-s", type=float, default=0.35,
                    help="Backing duration in seconds")
    ap.add_argument("--escape-turn", type=float, default=0.55,
                    help="Turning command magnitude")
    ap.add_argument("--escape-turn-s", type=float, default=0.45,
                    help="Turning duration in seconds")
    ap.add_argument("--escape-turn-dir", default="auto", choices=["auto", "left", "right"])

    # ToF is opt-in while thresholds are validated on the robot.
    ap.add_argument("--tof-enable", action="store_true",
                    help="Gate forward motion on fresh UART ToF frames")
    ap.add_argument("--tof-max-mm", type=int, default=350)
    ap.add_argument("--tof-floor-margin-mm", type=int, default=80)
    ap.add_argument("--tof-bottom-margin-mm", type=int, default=40)
    ap.add_argument("--tof-min-zones", type=int, default=2)
    ap.add_argument("--tof-confirm-frames", type=int, default=2)
    ap.add_argument("--tof-stale-ms", type=int, default=500)
    ap.add_argument("--tof-escape-cooldown-ms", type=int, default=900)

    ap.add_argument("--run-seconds", type=float, default=0.0,
                    help="If >0, exit after this many seconds (0 = run until Ctrl+C)")

    args = ap.parse_args()
    if args.cmd_stale_ms <= 0:
        ap.error("--cmd-stale-ms must be positive")
    if args.escape_enable and not args.escape_back_t < 0:
        ap.error(
            "--escape-back-t must be negative when --escape-enable is set "
            "(reverse throttle)"
        )
    if args.tof_enable and not args.uart_enable:
        ap.error("--tof-enable requires --uart-enable")
    if args.tof_diag_csv and not args.tof_enable:
        ap.error("--tof-diag-csv requires --tof-enable")
    if args.tof_diag_samples < 0 or (args.tof_diag_samples and not args.tof_diag_csv):
        ap.error("--tof-diag-samples requires --tof-diag-csv and a nonnegative count")
    if (args.tof_max_mm <= 0 or args.tof_floor_margin_mm < 0
            or args.tof_bottom_margin_mm < 0 or args.tof_min_zones < 2
            or args.tof_confirm_frames < 1 or args.tof_stale_ms <= 0
            or args.tof_escape_cooldown_ms < 0):
        ap.error("invalid ToF threshold or timing option")
    deadline = (time.time() + args.run_seconds) if args.run_seconds and args.run_seconds > 0 else None

    latest = LatestFrame()
    latest_cmd = LatestCmd()
    latest_tof = LatestTof()
    detector = TofObstacle(
        max_mm=args.tof_max_mm, floor_margin_mm=args.tof_floor_margin_mm,
        bottom_margin_mm=args.tof_bottom_margin_mm, min_zones=args.tof_min_zones,
        confirm_frames=args.tof_confirm_frames, stale_ms=args.tof_stale_ms)
    stop = threading.Event()

    # CSV columns
    fieldnames = [
        "ts", "frame_count", "decimate",
        "frame_id",
        "best_zone", "proposed_zone", "turn_bias", "confidence", "status",
        "best_open", "second_open", "open_spread",
        "floor_L", "floor_C", "floor_R",
        "edge_L", "edge_C", "edge_R", "edge_all",
        "open_L", "open_C", "open_R",
        "roi_y0", "roi_frac", "x1", "x2",
        "patch_x0", "patch_y0", "patch_w", "patch_h",
        "patch_w_frac", "patch_h_frac",
        "ab_thresh", "edge1", "edge2", "k_edge", "open_min",
        "held_zone", "hold_remaining_ms",

        # controller outputs
        "cmd_t", "cmd_r", "mode", "reason", "blocked_streak", "escape_dir",

        "tof_state", "tof_reason", "tof_age_ms", "tof_obstacle", "tof_candidate",
        "tof_nearest_mm", "tof_corridor_mm", "tof_floor_mm", "tof_cluster_zones",
        "tof_valid_zones", "tof_center_valid", "tof_center_near",
        "tof_center_missing", "tof_floor_rows_valid", "tof_floor_rows_required",
        "tof_floor_rows_mask",
        "tof_center_near_rows_mask", "tof_center_missing_rows_mask",
    ]
    csv_file, csv_writer = ensure_csv(args.csv, args.csv_mode, fieldnames)
    tof_diag_file = None
    tof_diagnostics = None
    if args.tof_diag_csv:
        tof_diag_file, tof_diag_writer = ensure_csv(
            args.tof_diag_csv, args.csv_mode, TofCoverageDiagnostics.FIELDS)
        tof_diagnostics = TofCoverageDiagnostics(
            tof_diag_writer, tof_diag_file, sample_limit=args.tof_diag_samples,
            min_floor_mm=detector.min_floor_mm)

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

    controller = NavControllerV1(
        base_fwd=args.base_fwd,
        turn_gain=args.turn_gain,
        conf_turn_min=args.conf_turn_min,
        forward_open_min=args.forward_open_min,
        blocked_streak_n=args.blocked_streak_n,

        escape_enable=args.escape_enable,
        escape_back_t=args.escape_back_t,
        escape_back_s=args.escape_back_s,
        escape_turn=args.escape_turn,
        escape_turn_s=args.escape_turn_s,
        escape_turn_dir=args.escape_turn_dir,

        tof_enable=args.tof_enable,
        tof_escape_cooldown_ms=args.tof_escape_cooldown_ms,
        tof_max_mm=args.tof_max_mm,
    )

    start_uart_threads(args, latest_cmd, latest_tof, stop, tof_diagnostics)

    cmd = build_rpicam_cmd(args)
    proc = start_rpicam_and_reader(cmd, latest, latest_cmd, latest_tof, detector, stop, args, decider, controller, csv_writer, csv_file, tof_diagnostics)

    def shutdown(*_ignored):
        stop.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(latest, stop))
    server.timeout = 0.25

    print(f"[nav] Open http://{args.host}:{args.port}/  (or your Pi IP)")
    print(f"[nav] CSV: {args.csv} (mode={args.csv_mode})")
    if args.tof_diag_csv:
        print(f"[nav] ToF diagnostic CSV: {args.tof_diag_csv}")
    if args.uart_enable:
        print(f"[nav] UART enabled: {args.uart_port} @ {args.uart_baud} (keepalive {args.uart_hz}Hz)")
        print("[nav] WARNING: motors may move. Keep it lifted or be ready to kill.")
    if args.escape_enable:
        print("[nav] Escape enabled: blocked => back + turn (short & gentle)")
        if args.tof_enable:
            print("[nav] ToF escape enabled: confirmed obstacle => back + turn")

    try:
        while not stop.is_set():
            if deadline and time.time() >= deadline:
                stop.set()
                break
            server.handle_request()

    finally:
        stop.set()
        latest_cmd.set(0.0, 0.0)

        if args.uart_enable:
            try:
                import serial
                ser = serial.Serial(args.uart_port, args.uart_baud, timeout=0.05, write_timeout=0.2)
                ser.write(b"STOP\n")
                ser.close()
            except Exception:
                pass

        try:
            server.server_close()
        except Exception:
            pass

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
        if tof_diag_file is not None:
            tof_diag_file.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
