#!/usr/bin/env python3
"""
capture_server.py

HTTP UI to:
- show a LIVE MJPEG preview from rpicam-vid
- capture a snapshot into room-specific folders

UI:
- 4 room buttons: living room, kitchen, master bedroom, kids bedroom
- 1 capture button: saves the current frame
- page shows live feed (left) and latest saved image (right)

No third-party deps (stdlib only).
"""

import argparse
import html
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, urlparse


JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"

ROOMS = {
    "living_room": "Living room",
    "kitchen": "Kitchen",
    "master_bedroom": "Master bedroom",
    "kids_bedroom": "Kids bedroom",
}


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


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def ensure_room_dirs(base_dir: Path):
    base_dir.mkdir(parents=True, exist_ok=True)
    for key in ROOMS:
        (base_dir / key).mkdir(parents=True, exist_ok=True)


def next_filename(room_dir: Path, prefix: str = "snap") -> Path:
    max_n = 0
    for p in room_dir.glob(f"{prefix}_*.jpg"):
        stem = p.stem  # snap_0007
        parts = stem.split("_")
        if len(parts) == 2 and parts[0] == prefix and parts[1].isdigit():
            max_n = max(max_n, int(parts[1]))
    return room_dir / f"{prefix}_{max_n + 1:04d}.jpg"


def atomic_write(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def build_rpicam_cmd(width, height, fps):
    return [
        "rpicam-vid",
        "-t", "0",
        "--codec", "mjpeg",
        "--width", str(width),
        "--height", str(height),
        "--framerate", str(fps),
        "-o", "-",
    ]


def start_rpicam_reader(cmd, latest: LatestFrame, stop: threading.Event):
    """
    Start rpicam-vid and read MJPEG from stdout in a background thread.
    Extract full JPEG frames by SOI/EOI markers and keep only the latest.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # we can kill the process group
        bufsize=0,
    )

    def reader_loop():
        out = proc.stdout
        if out is None:
            stop.set()
            return

        buf = bytearray()

        while not stop.is_set():
            chunk = out.read(4096)
            if not chunk:
                break
            buf.extend(chunk)

            while True:
                start = buf.find(JPEG_SOI)
                if start == -1:
                    if len(buf) > 2_000_000:
                        buf.clear()
                    break

                end = buf.find(JPEG_EOI, start + 2)
                if end == -1:
                    if start > 0:
                        del buf[:start]
                    break

                jpeg = bytes(buf[start:end + 2])
                latest.set(jpeg)
                del buf[:end + 2]

        stop.set()

    t = threading.Thread(target=reader_loop, name="rpicam_reader", daemon=True)
    t.start()
    return proc


class CaptureState:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.lock = threading.Lock()
        self.last_error = ""
        self.last_saved_by_room = {}  # room -> Path


def find_latest_file(room_dir: Path):
    files = sorted(room_dir.glob("snap_*.jpg"))
    return files[-1] if files else None


def make_handler(state: CaptureState, latest: LatestFrame, stop: threading.Event):
    class Handler(BaseHTTPRequestHandler):
        server_version = "CosmoCapture/2.0"

        def do_GET(self):
            u = urlparse(self.path)
            qs = parse_qs(u.query)

            if u.path == "/":
                room = qs.get("room", ["living_room"])[0]
                if room not in ROOMS:
                    room = "living_room"
                self._serve_index(room)
                return

            if u.path == "/stream.mjpg":
                self._serve_stream()
                return

            if u.path == "/latest.jpg":
                room = qs.get("room", ["living_room"])[0]
                if room not in ROOMS:
                    room = "living_room"
                self._serve_latest(room)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/capture":
                self.send_response(404)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b""
            form = parse_qs(body.decode("utf-8"))

            room = form.get("room", ["living_room"])[0]
            if room not in ROOMS:
                room = "living_room"

            self._do_capture(room)

        def _serve_index(self, selected_room):
            ensure_room_dirs(state.base_dir)

            # room selector buttons
            room_buttons = []
            for key, label in ROOMS.items():
                is_selected = (key == selected_room)
                style = (
                    "padding:10px 14px;margin:6px;border-radius:10px;border:1px solid #888;"
                    + ("background:#ffe066;" if is_selected else "background:#f2f2f2;")
                )
                room_buttons.append(
                    f"<a href='/?room={key}' style='{style};text-decoration:none;color:#000;'>{html.escape(label)}</a>"
                )

            with state.lock:
                err = state.last_error

            err_html = f"<div style='color:#b00020;'><b>Error:</b> {html.escape(err)}</div>" if err else ""

            # cache-bust latest preview
            ts = int(time.time())

            body = f"""
<html>
  <head>
    <meta name="viewport" content="width=device-width, initial-scale=1"/>
  </head>
  <body style="font-family:sans-serif; max-width: 1100px; margin: 20px auto; padding: 0 12px;">
    <h2>Cosmo Capture</h2>

    <h3>1) Select room</h3>
    <div>{" ".join(room_buttons)}</div>

    <h3 style="margin-top:18px;">2) Capture</h3>
    <form method="POST" action="/capture">
      <input type="hidden" name="room" value="{html.escape(selected_room)}" />
      <button type="submit" style="padding:14px 18px;border-radius:12px;border:1px solid #444;">
        Take picture ({html.escape(ROOMS[selected_room])})
      </button>
    </form>

    <div style="margin-top:10px;">{err_html}</div>

    <h3 style="margin-top:18px;">Preview</h3>

    <div style="display:flex; gap:12px; flex-wrap:wrap;">
      <div style="flex:1; min-width: 320px;">
        <div style="margin-bottom:6px;"><b>Live feed</b></div>
        <img src="/stream.mjpg" style="width:100%; height:auto; border:1px solid #ddd; border-radius:12px;" />
      </div>

      <div style="flex:1; min-width: 320px;">
        <div style="margin-bottom:6px;"><b>Latest saved (selected room)</b></div>
        <div style="font-size:12px; color:#555; margin-bottom:6px;">
          After you capture, refresh if needed.
        </div>
        <img src="/latest.jpg?room={html.escape(selected_room)}&t={ts}"
             style="width:100%; height:auto; border:1px solid #ddd; border-radius:12px;" />
      </div>
    </div>

    <div style="margin-top:14px; font-size:12px; color:#555;">
      Tip: open this page on your phone while moving the robot.
    </div>
  </body>
</html>
""".encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_stream(self):
            # Multipart MJPEG stream from LatestFrame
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

        def _serve_latest(self, room):
            room_dir = state.base_dir / room

            with state.lock:
                path = state.last_saved_by_room.get(room)

            if path is None or not path.exists():
                path = find_latest_file(room_dir)

            if path is None or not path.exists():
                self.send_response(404)
                self.end_headers()
                return

            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _do_capture(self, room):
            ensure_room_dirs(state.base_dir)
            room_dir = state.base_dir / room

            # Get current frame
            jpeg, _ = latest.get()
            if not jpeg:
                with state.lock:
                    state.last_error = "Camera not ready yet (no frames received)."
                self._redirect(room)
                return

            try:
                # lock around filename assignment so double-clicks don't collide
                with state.lock:
                    state.last_error = ""
                    out_path = next_filename(room_dir, prefix="snap")

                atomic_write(out_path, jpeg)

                with state.lock:
                    state.last_saved_by_room[room] = out_path

            except Exception as e:
                with state.lock:
                    state.last_error = str(e)

            self._redirect(room)

        def _redirect(self, room):
            self.send_response(303)
            self.send_header("Location", f"/?room={room}")
            self.end_headers()

        def log_message(self, fmt, *args):
            return

    return Handler


def main():
    ap = argparse.ArgumentParser(description="HTTP capture UI with live preview")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8091)

    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)

    default_dir = Path(__file__).resolve().parent / "captures"
    ap.add_argument("--out-dir", default=str(default_dir))
    args = ap.parse_args()

    base_dir = Path(args.out_dir).expanduser().resolve()
    ensure_room_dirs(base_dir)

    stop = threading.Event()
    latest = LatestFrame()
    state = CaptureState(base_dir)

    cmd = build_rpicam_cmd(args.width, args.height, args.fps)
    proc = start_rpicam_reader(cmd, latest, stop)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, latest, stop))
    server.timeout = 0.25

    def shutdown(*_):
        stop.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    print(f"[capture_server] Open http://{args.host}:{args.port}/")
    print(f"[capture_server] Saving under: {base_dir}")
    print(f"[capture_server] Live stream: http://{args.host}:{args.port}/stream.mjpg")

    try:
        while not stop.is_set():
            server.handle_request()
    finally:
        stop.set()
        server.server_close()

        # stop rpicam-vid process group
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
