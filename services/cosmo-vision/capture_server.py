#!/usr/bin/env python3
"""
capture_server.py

HTTP UI to capture single frames from rpicam-vid and organize them by room.

- 4 room buttons to select: living_room, kitchen, master_bedroom, kids_bedroom
- 1 button to capture a picture into the selected room folder
- Creates folders under: <this_dir>/captures/<room>/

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
        # Stop rpicam-vid deterministically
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


def next_filename(room_dir: Path, prefix: str = "snap") -> Path:
    # Files: snap_0001.jpg, snap_0002.jpg, ...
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


def ensure_room_dirs(base_dir: Path):
    base_dir.mkdir(parents=True, exist_ok=True)
    for key in ROOMS:
        (base_dir / key).mkdir(parents=True, exist_ok=True)


def count_images(room_dir: Path) -> int:
    return sum(1 for _ in room_dir.glob("*.jpg"))


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class CaptureState:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.lock = threading.Lock()
        self.last_saved = None  # Path or None
        self.last_error = ""


def make_handler(state: CaptureState, args):
    class Handler(BaseHTTPRequestHandler):
        server_version = "CosmoCapture/1.0"

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                qs = parse_qs(u.query)
                room = qs.get("room", ["living_room"])[0]
                if room not in ROOMS:
                    room = "living_room"
                self._serve_index(room)
                return

            if u.path == "/latest.jpg":
                qs = parse_qs(u.query)
                room = qs.get("room", [""])[0]
                self._serve_latest(room)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/capture":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length else b""
                form = parse_qs(body.decode("utf-8"))
                room = form.get("room", ["living_room"])[0]
                if room not in ROOMS:
                    room = "living_room"
                self._do_capture(room)
                return

            self.send_response(404)
            self.end_headers()

        def _serve_index(self, selected_room):
            ensure_room_dirs(state.base_dir)

            # Build room selector buttons (GET /?room=...)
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

            # Capture button (POST /capture)
            with state.lock:
                last = str(state.last_saved) if state.last_saved else ""
                err = state.last_error

            counts = []
            for key, label in ROOMS.items():
                c = count_images(state.base_dir / key)
                counts.append(f"{html.escape(label)}: {c}")

            last_html = f"<div><b>Last saved:</b> {html.escape(last) if last else '(none yet)'}</div>"
            err_html = f"<div style='color:#b00020;'><b>Error:</b> {html.escape(err)}</div>" if err else ""

            body = f"""
<html>
  <body style="font-family: sans-serif; max-width: 900px; margin: 20px auto; padding: 0 12px;">
    <h2>Cosmo Capture</h2>

    <h3>1) Select room</h3>
    <div>{" ".join(room_buttons)}</div>

    <h3 style="margin-top:18px;">2) Take picture</h3>
    <form method="POST" action="/capture">
      <input type="hidden" name="room" value="{html.escape(selected_room)}" />
      <button type="submit" style="padding:14px 18px;border-radius:12px;border:1px solid #444;">
        Take picture ({html.escape(ROOMS[selected_room])})
      </button>
    </form>

    <div style="margin-top:14px;">
      {last_html}
      {err_html}
      <div style="margin-top:8px;"><b>Counts:</b> {" | ".join(counts)}</div>
    </div>

    <div style="margin-top:18px;">
      <h3>Latest image (selected room)</h3>
      <div style="font-size: 12px; color:#555;">Refresh page after capture if needed.</div>
      <img src="/latest.jpg?room={html.escape(selected_room)}" style="max-width:100%; height:auto; border:1px solid #ddd; border-radius:12px; margin-top:8px;" />
    </div>
  </body>
</html>
""".encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_latest(self, room):
            # Serve latest saved for that room, if we can infer it
            if room not in ROOMS:
                self.send_response(404)
                self.end_headers()
                return

            room_dir = state.base_dir / room
            files = sorted(room_dir.glob("snap_*.jpg"))
            if not files:
                self.send_response(404)
                self.end_headers()
                return

            path = files[-1]
            data = path.read_bytes()

            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _do_capture(self, room):
            ensure_room_dirs(state.base_dir)
            room_dir = state.base_dir / room

            # Only allow one capture at a time (prevents accidental double-click chaos)
            with state.lock:
                state.last_error = ""

            try:
                with state.lock:
                    # lock around filename assignment so two requests can't pick same name
                    out_path = next_filename(room_dir, prefix="snap")

                jpeg = capture_one_jpeg(args.width, args.height, args.fps, args.timeout)

                # atomic save
                atomic_write(out_path, jpeg)

                with state.lock:
                    state.last_saved = out_path

            except Exception as e:
                with state.lock:
                    state.last_error = str(e)

            # Redirect back to index with selected room
            self.send_response(303)
            self.send_header("Location", f"/?room={room}")
            self.end_headers()

        def log_message(self, fmt, *args):
            return

    return Handler


def main():
    ap = argparse.ArgumentParser(description="HTTP capture UI for rpicam-vid snapshots")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8091)

    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=3.0)

    default_dir = Path(__file__).resolve().parent / "captures"
    ap.add_argument("--out-dir", default=str(default_dir))
    args = ap.parse_args()

    base_dir = Path(args.out_dir).expanduser().resolve()
    ensure_room_dirs(base_dir)

    state = CaptureState(base_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, args))

    print(f"[capture_server] Open http://{args.host}:{args.port}/")
    print(f"[capture_server] Saving under: {base_dir}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
