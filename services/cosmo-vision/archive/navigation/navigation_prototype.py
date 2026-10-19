#!/usr/bin/env python3
"""
navigation_prototype.py (v2.2)

MJPEG -> decision -> overlay -> HTTP stream
+ CSV log on decision frames
+ Optional UART DRV keepalive to ESP32, with a stale-command STOP
+ Optional UART STAT parsing (v5 emits STAT, but sonar braking is disabled)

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
from nav_controller_v1 import NavControllerV1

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
        self._last_sonar = None

    def set(self, jpeg_bytes, metrics=None, ctrl=None, sonar=None):
        with self._lock:
            self._jpeg = jpeg_bytes
            self._seq += 1
            if metrics is not None:
                self._last_metrics = metrics
            if ctrl is not None:
                self._last_ctrl = ctrl
            if sonar is not None:
                self._last_sonar = sonar

    def get(self):
        with self._lock:
            return self._jpeg, self._seq, self._last_metrics, self._last_ctrl, self._last_sonar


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


class LatestSonar:
    """
    Updated by UART telemetry lines from ESP32.

    Supported formats:
      1) Old/simple:
         STAT,<brake_int>,<cm_float>
      2) Extended positional (recommended):
         STAT,<brake_int>,<cm_float>,<status>,<miss_int>,<close_int>
      3) Key=val (optional future):
         STAT,brake=1,cm=18.2,status=ok,miss=0,close=2
    """
    def __init__(self):
        self._lock = threading.Lock()
        self.brake = False
        self.cm = None
        self.status = None
        self.miss = None
        self.close = None
        self.ts = 0.0  # monotonic timestamp of last update

    def update(self, brake, cm, status=None, miss=None, close=None):
        with self._lock:
            self.brake = bool(brake)
            self.cm = None if cm is None else float(cm)
            self.status = None if status in (None, "") else str(status)
            self.miss = None if miss is None else int(miss)
            self.close = None if close is None else int(close)
            self.ts = time.monotonic()

    def snapshot(self):
        with self._lock:
            ts = self.ts
            brake = bool(self.brake)
            cm = self.cm
            status = self.status
            miss = self.miss
            close = self.close

        age_s = (time.monotonic() - ts) if ts else 9999.0
        return {
            "brake": brake,
            "cm": cm,
            "status": status,
            "miss": miss,
            "close": close,
            "age_s": float(age_s),
        }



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

    f = open(csv_path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=fieldnames)
    return f, w


def draw_overlay(frame, metrics, ctrl_info, sonar_info, jpeg_quality):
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

    s_brake = False
    s_cm = None
    if isinstance(sonar_info, dict):
        s_brake = bool(sonar_info.get("brake", False))
        s_cm = sonar_info.get("cm", None)

    s_status = sonar_info.get("status", None) if isinstance(sonar_info, dict) else None
    s_miss = sonar_info.get("miss", None) if isinstance(sonar_info, dict) else None
    s_close = sonar_info.get("close", None) if isinstance(sonar_info, dict) else None
    s_age_ms = int(float(sonar_info.get("age_s", 9999.0)) * 1000) if isinstance(sonar_info, dict) else None

    sonar_txt = f"SONAR brake:{1 if s_brake else 0}"
    if s_cm is not None:
        sonar_txt += f" cm:{s_cm:.1f}"
    if s_status:
        sonar_txt += f" st:{s_status}"
    if s_miss is not None:
        sonar_txt += f" miss:{int(s_miss)}"
    if s_close is not None:
        sonar_txt += f" close:{int(s_close)}"
    if s_age_ms is not None:
        sonar_txt += f" age:{s_age_ms}ms"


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
        line5 = sonar_txt
    else:
        line1 = f"MODE:{mode} cmd t={cmd_t:+.2f} r={cmd_r:+.2f} ({reason})"
        line2 = "waiting for first decision..."
        line3 = ""
        line4 = ""
        line5 = sonar_txt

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


def start_uart_threads(args, latest_cmd, latest_sonar, stop):
    if not args.uart_enable:
        return None, None, None

    import serial
    ser = serial.Serial(args.uart_port, args.uart_baud, timeout=0.05, write_timeout=0.2)

    def rx_loop():
        """
        Read from ESP32. It may include:
          - OK/ERR acks
          - READY
          - STAT,<brake>,<cm>  (NEW)
        We only act on STAT lines; everything else is ignored.
        """
        buf = bytearray()
        while not stop.is_set():
            try:
                chunk = ser.read(256)
            except Exception:
                break

            if chunk:
                buf.extend(chunk)
                if len(buf) > 8192:
                    buf = buf[-2048:]

                while True:
                    nl = buf.find(b"\n")
                    if nl == -1:
                        break
                    line = bytes(buf[:nl + 1])
                    del buf[:nl + 1]

                    try:
                        s = line.decode("ascii", errors="ignore").strip()
                    except Exception:
                        continue
                    if not s:
                        continue

                    # Expect: STAT,<brake_int>,<cm_float>
                    if s.startswith("STAT"):
                        parts = [p.strip() for p in s.split(",") if p.strip() != ""]
                        if len(parts) < 2:
                            continue

                        # Format 3: key=val
                        if "=" in parts[1]:
                            kv = {}
                            for p in parts[1:]:
                                if "=" in p:
                                    k, v = p.split("=", 1)
                                    kv[k.strip()] = v.strip()

                            try:
                                brake = bool(int(kv.get("brake", "0")))
                            except Exception:
                                brake = False

                            cm = None
                            try:
                                if "cm" in kv:
                                    cm = float(kv["cm"])
                            except Exception:
                                cm = None

                            status = kv.get("status", None)

                            miss = None
                            close = None
                            try:
                                if "miss" in kv:
                                    miss = int(kv["miss"])
                            except Exception:
                                miss = None
                            try:
                                if "close" in kv:
                                    close = int(kv["close"])
                            except Exception:
                                close = None

                            latest_sonar.update(brake=brake, cm=cm, status=status, miss=miss, close=close)
                            continue

                        # Format 1/2: positional
                        try:
                            brake = bool(int(parts[1]))
                        except Exception:
                            continue

                        cm = None
                        try:
                            if len(parts) >= 3:
                                cm = float(parts[2])
                        except Exception:
                            cm = None

                        status = parts[3] if len(parts) >= 4 else None

                        miss = None
                        close = None
                        try:
                            if len(parts) >= 5:
                                miss = int(parts[4])
                        except Exception:
                            miss = None
                        try:
                            if len(parts) >= 6:
                                close = int(parts[5])
                        except Exception:
                            close = None

                        latest_sonar.update(brake=brake, cm=cm, status=status, miss=miss, close=close)



            time.sleep(0.005)

    def send_loop():
        period = 1.0 / max(1.0, float(args.uart_hz))
        while not stop.is_set():
            try:
                ser.write(uart_command(latest_cmd, args.cmd_stale_ms))
            except Exception:
                break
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


def start_rpicam_and_reader(cmd, latest, latest_cmd, latest_sonar, stop, args, decider, controller, csv_writer, csv_file):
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
                sonar_info = latest_sonar.snapshot()

                if frame is None:
                    latest.set(jpeg, last_metrics, last_ctrl, sonar=sonar_info)
                    continue

                new_metrics = None
                if args.decimate <= 1 or (frame_count % args.decimate) == 0:
                    new_metrics = decider.analyze(frame)
                    last_metrics = new_metrics

                # controller runs every frame using latest metrics (escape timing)
                t_cmd, r_cmd, ctrl_info = controller.update(last_metrics, sonar=sonar_info)
                latest_cmd.set(t_cmd, r_cmd)
                last_ctrl = ctrl_info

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

                    # NEW sonar fields
                    row["sonar_brake"] = int(bool(sonar_info.get("brake", False)))
                    row["sonar_cm"] = "" if sonar_info.get("cm", None) is None else float(sonar_info["cm"])
                    row["sonar_age_ms"] = int(float(sonar_info.get("age_s", 9999.0)) * 1000)

                    csv_writer.writerow(row)
                    csv_file.flush()

                out_jpeg = draw_overlay(frame, last_metrics, last_ctrl, sonar_info, jpeg_quality=args.jpeg_quality)
                latest.set(out_jpeg if out_jpeg else jpeg, last_metrics, last_ctrl, sonar=sonar_info)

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

    # Escape (vision + optional sonar)
    ap.add_argument("--escape-enable", action="store_true")
    ap.add_argument("--escape-back-t", type=float, default=-0.16)
    ap.add_argument("--escape-back-s", type=float, default=0.35)
    ap.add_argument("--escape-turn", type=float, default=0.55)
    ap.add_argument("--escape-turn-s", type=float, default=0.45)
    ap.add_argument("--escape-turn-dir", default="auto", choices=["auto", "left", "right"])

    # NEW: escape trigger based on sonar braking telemetry
    ap.add_argument("--sonar-escape-enable", action="store_true",
                    help="Trigger escape when ESP32 reports sonar braking while we request forward.")
    ap.add_argument("--sonar-escape-debounce-ms", type=int, default=250)
    ap.add_argument("--sonar-escape-cooldown-ms", type=int, default=900)
    ap.add_argument("--sonar-escape-stale-ms", type=int, default=700)

    ap.add_argument("--run-seconds", type=float, default=0.0,
                    help="If >0, exit after this many seconds (0 = run until Ctrl+C)")

    args = ap.parse_args()
    if args.cmd_stale_ms <= 0:
        ap.error("--cmd-stale-ms must be positive")
    deadline = (time.time() + args.run_seconds) if args.run_seconds and args.run_seconds > 0 else None

    latest = LatestFrame()
    latest_cmd = LatestCmd()
    latest_sonar = LatestSonar()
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

        # NEW sonar telemetry
        "sonar_brake", "sonar_cm", "sonar_age_ms",
    ]
    csv_file, csv_writer = ensure_csv(args.csv, args.csv_mode, fieldnames)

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

        sonar_escape_enable=args.sonar_escape_enable,
        sonar_debounce_ms=args.sonar_escape_debounce_ms,
        sonar_cooldown_ms=args.sonar_escape_cooldown_ms,
        sonar_stale_ms=args.sonar_escape_stale_ms,
    )

    start_uart_threads(args, latest_cmd, latest_sonar, stop)

    cmd = build_rpicam_cmd(args)
    proc = start_rpicam_and_reader(cmd, latest, latest_cmd, latest_sonar, stop, args, decider, controller, csv_writer, csv_file)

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
        print("[nav] WARNING: motors may move. Keep it lifted or be ready to kill.")
    if args.escape_enable:
        print("[nav] Escape enabled: blocked => back + turn (short & gentle)")
        if args.sonar_escape_enable:
            print("[nav] Sonar escape enabled: brake while forward => back + turn")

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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
