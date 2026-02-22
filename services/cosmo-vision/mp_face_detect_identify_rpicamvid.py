# ORIGINAL CODE mp_face_detect_identify_rpicamvid.py
#!/usr/bin/env python3
import argparse
import io
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Optional, List, Tuple
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw
import mediapipe as mp
import requests
import paho.mqtt.client as mqtt
from dotenv import load_dotenv

# Local module (keep next to this file)
from object_detect_client import ObjectDetectClient, det_signature


# ---------------- MJPEG parsing + decode ----------------
SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def env_bool(key: str, default: bool = False) -> bool:
    v = os.getenv(key, "")
    if v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def env_int(key: str, default: int) -> int:
    v = os.getenv(key, "")
    try:
        return int(v) if v != "" else default
    except Exception:
        return default


def env_float(key: str, default: float) -> float:
    v = os.getenv(key, "")
    try:
        return float(v) if v != "" else default
    except Exception:
        return default


def env_str(key: str, default: str) -> str:
    v = os.getenv(key, "")
    return v if v != "" else default


def mjpeg_frames(proc, chunk_size=8192, max_buf_bytes=2_000_000):
    """
    Generator yielding (frame_rgb, jpg_bytes) from an MJPEG byte stream.
    """
    buf = bytearray()
    while True:
        chunk = proc.stdout.read(chunk_size)
        if not chunk:
            return
        buf.extend(chunk)
        if len(buf) > max_buf_bytes:
            del buf[:-1024]

        while True:
            start = buf.find(SOI)
            if start < 0:
                break
            end = buf.find(EOI, start + 2)
            if end < 0:
                if start > 0:
                    del buf[:start]
                break

            jpg = bytes(buf[start : end + 2])
            del buf[: end + 2]

            try:
                img = Image.open(io.BytesIO(jpg)).convert("RGB")
                yield np.array(img), jpg
            except Exception:
                continue


def encode_jpeg_bytes(rgb: np.ndarray, quality: int = 85) -> bytes:
    im = Image.fromarray(rgb)
    bio = io.BytesIO()
    im.save(bio, format="JPEG", quality=quality, optimize=True)
    return bio.getvalue()


def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    return inter / (area_a + area_b - inter + 1e-9)


# ---------------- HUD poller (cosmo-hud) ----------------
class HudPoller:
    def __init__(self, url: str, hz: float = 5.0, max_lines: int = 12, timeout_s: float = 0.25):
        self.url = url
        self.period = 1.0 / float(hz) if hz > 0 else 0.2
        self.max_lines = max_lines
        self.timeout_s = timeout_s

        self._lines: List[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._sess = requests.Session()

    def start(self):
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=1.0)
        try:
            self._sess.close()
        except Exception:
            pass

    def _run(self):
        while not self._stop.is_set():
            try:
                r = self._sess.get(self.url, timeout=self.timeout_s)
                if r.status_code == 200:
                    data = r.json()
                    lines = data.get("lines") or []
                    with self._lock:
                        self._lines = [str(x) for x in lines][: self.max_lines]
            except Exception:
                pass

            self._stop.wait(self.period)

    def lines(self) -> List[str]:
        with self._lock:
            return list(self._lines)


# ---------------- Track state ----------------
@dataclass
class Track:
    track_id: int
    bbox: Tuple[int, int, int, int]
    last_seen: float
    last_identify: float
    name: str = "unknown"
    score: float = -1.0
    last_good_name_time: float = 0.0
    confirm_hits: int = 0

    # MQTT publish state
    last_published_name: str = "unknown"
    last_published_ts: float = 0.0


# ---------------- Identify client ----------------
class FaceClient:
    def __init__(self, identify_url: str, threshold: float = 0.40, timeout=(0.6, 1.2)):
        self.identify_url = identify_url
        self.threshold = threshold
        self.timeout = timeout
        self.sess = requests.Session()

    def identify(self, track_id: int, jpg_bytes: bytes) -> Dict:
        files = {"image": ("face.jpg", jpg_bytes, "image/jpeg")}
        data = {"track_id": str(track_id), "threshold": str(self.threshold)}
        r = self.sess.post(self.identify_url, files=files, data=data, timeout=self.timeout)
        r.raise_for_status()
        return r.json()


# ---------------- Preview server ----------------
class FrameBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.jpg: Optional[bytes] = None
        self.seq = 0

    def update(self, jpg_bytes: bytes):
        with self.cond:
            self.jpg = jpg_bytes
            self.seq += 1
            self.cond.notify_all()

    def wait_for_new(self, last_seq: int, timeout=2.0):
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout=timeout)
            return self.jpg, self.seq


def make_preview_handler(framebuf: FrameBuffer):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlparse(self.path).path

            if path == "/" or path == "/index.html":
                html = ("""
<!doctype html>
<html>
  <head><meta charset="utf-8"><title>Cosmo Camera Preview</title></head>
  <body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
    <div style="padding:10px">
      Cosmo Camera Preview (faces + objects + HUD)
    </div>
    <img src="/stream.mjpg" style="max-width:100vw;max-height:90vh;display:block;margin:auto"/>
    <div style="padding:10px;font-size:12px;opacity:0.7">
      <a href="/stream.mjpg" style="color:#8cf">/stream.mjpg</a> |
      <a href="/snapshot.jpg" style="color:#8cf">/snapshot.jpg</a>
    </div>
  </body>
</html>
""").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/snapshot.jpg":
                jpg, _ = framebuf.wait_for_new(-1, timeout=1.0)
                if not jpg:
                    self.send_error(503, "No frame yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                last_seq = -1
                try:
                    while True:
                        jpg, seq = framebuf.wait_for_new(last_seq, timeout=2.0)
                        if not jpg:
                            continue
                        last_seq = seq

                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("utf-8"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return

            self.send_error(404, "Not found")

        def log_message(self, fmt, *args):
            return

    return Handler


def start_preview_server(framebuf: FrameBuffer, host: str, port: int):
    server = ThreadingHTTPServer((host, port), make_preview_handler(framebuf))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


# ---------------- Drawing overlays (tracks + HUD + objects) ----------------
def _draw_text_block(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    lines: List[str],
    *,
    pad: int = 4,
    line_gap: int = 2,
    bg=(0, 0, 0),
    fg=(255, 255, 255),
):
    if not lines:
        return

    widths = []
    heights = []
    for ln in lines:
        box = draw.textbbox((0, 0), ln)
        widths.append(box[2] - box[0])
        heights.append(box[3] - box[1])

    w = max(widths) + 2 * pad
    h = sum(heights) + (len(lines) - 1) * line_gap + 2 * pad

    draw.rectangle([x, y, x + w, y + h], fill=bg)

    yy = y + pad
    for ln, hh in zip(lines, heights):
        draw.text((x + pad, yy), ln, fill=fg)
        yy += hh + line_gap


def _draw_object_boxes(draw: ImageDraw.ImageDraw, dets: List[dict]):
    """
    dets format: [{"label":"...", "score":0.9, "bbox_xyxy":[x0,y0,x1,y1]}, ...]
    """
    for d in dets or []:
        try:
            label = str(d.get("label", "obj"))
            score = float(d.get("score", 0.0))
            x0, y0, x1, y1 = d.get("bbox_xyxy", [0, 0, 0, 0])
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        except Exception:
            continue

        draw.rectangle([x0, y0, x1, y1], outline=(0, 200, 255), width=2)
        txt = f"{label} {score:.2f}"
        box = draw.textbbox((0, 0), txt)
        tw, th = (box[2] - box[0]), (box[3] - box[1])
        pad = 3
        ty0 = max(0, y0 - (th + 2 * pad))
        draw.rectangle([x0, ty0, x0 + tw + 2 * pad, ty0 + th + 2 * pad], fill=(0, 0, 0))
        draw.text((x0 + pad, ty0 + pad), txt, fill=(0, 200, 255))


def draw_preview_overlays(
    frame_rgb: np.ndarray,
    tracks: Dict[int, Track],
    *,
    now: float,
    ttl_s: float,
    draw_track_overlay: bool,
    hud_lines: List[str],
    draw_hud_overlay: bool,
    # objects
    obj_dets: Optional[List[dict]] = None,
    obj_enabled: bool = False,
    obj_age_s: Optional[float] = None,
    # telemetry / mode flag
    search_on: bool = False,
) -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)

    # Face track boxes/labels
    if draw_track_overlay:
        for tid, tr in tracks.items():
            if (now - tr.last_seen) > ttl_s:
                continue

            x0, y0, x1, y1 = tr.bbox
            draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=2)

            name = tr.name if tr.name else "unknown"
            score = tr.score
            label = f"{name} ({score:.2f}) id={tid}" if score is not None and score >= 0 else f"{name} id={tid}"

            box = draw.textbbox((0, 0), label)
            text_w = box[2] - box[0]
            text_h = box[3] - box[1]
            pad = 3
            tx0 = x0
            ty0 = max(0, y0 - (text_h + 2 * pad))
            tx1 = x0 + text_w + 2 * pad
            ty1 = ty0 + text_h + 2 * pad

            draw.rectangle([tx0, ty0, tx1, ty1], fill=(0, 0, 0))
            draw.text((tx0 + pad, ty0 + pad), label, fill=(255, 255, 255))

    # Object boxes (draw after faces so they can overlap cleanly)
    if obj_enabled and obj_dets:
        _draw_object_boxes(draw, obj_dets)

    # HUD block (top-left)
    if draw_hud_overlay and hud_lines:
        _draw_text_block(draw, 10, 10, hud_lines[:12], bg=(0, 0, 0), fg=(255, 255, 255))

    # Telemetry mini-line (bottom-left)
    # Keeps it compact: shows search mode + obj state
    telem = f"search={'ON' if search_on else 'OFF'} | obj={'ON' if obj_enabled else 'OFF'}"
    if obj_age_s is not None:
        telem += f" | obj_age={obj_age_s:.2f}s"
    box = draw.textbbox((0, 0), telem)
    tw, th = (box[2] - box[0]), (box[3] - box[1])
    pad = 3
    x0, y0 = 10, max(0, img.size[1] - (th + 2 * pad + 10))
    draw.rectangle([x0, y0, x0 + tw + 2 * pad, y0 + th + 2 * pad], fill=(0, 0, 0))
    draw.text((x0 + pad, y0 + pad), telem, fill=(255, 255, 255))

    return np.array(img)


# ---------------- MQTT helpers ----------------
def mqtt_connect_from_env() -> Tuple[mqtt.Client, dict]:
    host = env_str("MQTT_HOST", "127.0.0.1")
    port = env_int("MQTT_PORT", 1883)
    user = env_str("MQTT_USERNAME", "")
    pw = env_str("MQTT_PASSWORD", "")

    topic_ident = env_str("MQTT_TOPIC_FACE_IDENTIFIED", "cosmo/vision/face_identified")
    topic_lost = env_str("MQTT_TOPIC_FACE_LOST", "cosmo/vision/face_lost")
    publish_interval = env_float("PUBLISH_INTERVAL_SECONDS", 0.0)  # 0 => only transitions

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="cosmo-vision")
    if user:
        client.username_pw_set(user, pw)

    client.connect(host, port, keepalive=30)
    client.loop_start()

    cfg = {"topic_ident": topic_ident, "topic_lost": topic_lost, "publish_interval": publish_interval}
    print(f"[MQTT] connected to {host}:{port} topic_ident={topic_ident} topic_lost={topic_lost}")
    return client, cfg


def mqtt_publish(client: mqtt.Client, topic: str, payload: dict):
    client.publish(topic, json.dumps(payload), qos=0, retain=False)


# ---------------- URL resolution ----------------
def resolve_identify_url(args) -> str:
    if args.faces_server_url:
        base = args.faces_server_url.rstrip("/")
        path = args.identify_path if args.identify_path.startswith("/") else f"/{args.identify_path}"
        return f"{base}{path}"

    if args.win_ip:
        path = args.identify_path if args.identify_path.startswith("/") else f"/{args.identify_path}"
        return f"http://{args.win_ip}:{args.port}{path}"

    raise SystemExit("Set FACES_SERVER_URL in config.env or pass --faces-server-url (or legacy --win-ip).")


def resolve_hud_url(args) -> str:
    if args.hud_url:
        return args.hud_url

    host = env_str("HUD_HTTP_HOST", "127.0.0.1")
    port = env_int("HUD_HTTP_PORT", 8090)
    path = env_str("HUD_LINES_PATH", "/hud/lines")
    if not path.startswith("/"):
        path = "/" + path
    return f"http://{host}:{port}{path}"


def resolve_object_server_base(args) -> str:
    """
    Resolve base URL for object detection endpoint.
    Priority:
      1) OBJECT_SERVER_URL env
      2) FACES_SERVER_URL (same host)
      3) legacy win-ip/port
    """
    base = env_str("OBJECT_SERVER_URL", "").rstrip("/")
    if base:
        return base

    if args.faces_server_url:
        return args.faces_server_url.rstrip("/")

    if args.win_ip:
        return f"http://{args.win_ip}:{args.port}"

    return ""


# ---------------- Main ----------------
def main():
    load_dotenv("config.env", override=False)

    ap = argparse.ArgumentParser()

    # Faces server
    ap.add_argument("--faces-server-url", default=env_str("FACES_SERVER_URL", ""),
                    help="Faces server base URL, e.g. http://10.2.1.50:8008")
    ap.add_argument("--identify-path", default=env_str("FACES_IDENTIFY_PATH", "/identify"),
                    help="Identify endpoint path, default: /identify")

    # Back-compat
    ap.add_argument("--win-ip", default="", help="(legacy) Windows server IP (LAN)")
    ap.add_argument("--port", type=int, default=env_int("FACES_SERVER_PORT", 8008),
                    help="(legacy) Windows server port (default: 8008)")

    ap.add_argument("--threshold", type=float, default=env_float("IDENTIFY_THRESHOLD", 0.40),
                    help="Cosine similarity threshold")

    # Camera params
    ap.add_argument("--width", type=int, default=env_int("WIDTH", 640))
    ap.add_argument("--height", type=int, default=env_int("HEIGHT", 480))
    ap.add_argument("--cam-fps", type=int, default=env_int("FPS", 15))
    ap.add_argument("--quality", type=int, default=env_int("JPEG_QUALITY", 80))

    # Face detection / tracking knobs
    ap.add_argument("--detect-every-n", type=int, default=env_int("DETECT_EVERY_N", 5),
                    help="Run MediaPipe face detection every N frames")
    ap.add_argument("--identify-period", type=float, default=env_float("IDENTIFY_PERIOD", 1.0),
                    help="Max identify calls per track per second")
    ap.add_argument("--track-ttl", type=float, default=env_float("TRACK_TTL", 1.5),
                    help="Drop track if not seen for this many seconds")
    ap.add_argument("--latch-hold", type=float, default=env_float("LATCH_HOLD", 2.5),
                    help="Hold last good name for this many seconds")
    ap.add_argument("--confirm-required", type=int, default=env_int("CONFIRM_REQUIRED", 2),
                    help="Require N known hits before latching name")
    ap.add_argument("--min-face-px", type=int, default=env_int("MIN_FACE_SIZE_PX", 120),
                    help="Ignore tiny faces smaller than this bbox size")
    ap.add_argument("--pad-ratio", type=float, default=env_float("CROP_PAD_RATIO", 0.25),
                    help="Padding around face bbox (0.25 recommended)")

    # Preview
    ap.add_argument("--preview", action="store_true", help="Enable HTTP MJPEG preview server (OFF by default)")
    ap.add_argument("--preview-host", default=env_str("PREVIEW_HOST", "0.0.0.0"))
    ap.add_argument("--preview-port", type=int, default=env_int("PREVIEW_PORT", 8080))
    ap.add_argument("--preview-overlay", action=argparse.BooleanOptionalAction, default=True,
                    help="Draw face boxes/labels in preview (default: on)")
    ap.add_argument("--preview-every-n", type=int, default=env_int("PREVIEW_EVERY_N", 1),
                    help="Update preview every N frames (default: 1)")
    ap.add_argument("--preview-quality", type=int, default=env_int("PREVIEW_QUALITY", 75),
                    help="JPEG quality for preview stream (default: 75)")

    # HUD overlay
    ap.add_argument("--hud-enable", action=argparse.BooleanOptionalAction, default=True,
                    help="Overlay cosmo-hud lines on preview (default: on)")
    ap.add_argument("--hud-url", default=env_str("HUD_URL", ""),
                    help="HUD lines endpoint, e.g. http://127.0.0.1:8090/hud/lines")
    ap.add_argument("--hud-hz", type=float, default=env_float("HUD_HZ", 5.0),
                    help="HUD poll frequency (default 5 Hz)")
    ap.add_argument("--hud-max-lines", type=int, default=env_int("HUD_MAX_LINES", 12),
                    help="Max HUD lines to draw (default 12)")

    args = ap.parse_args()

    identify_url = resolve_identify_url(args)
    face_client = FaceClient(identify_url, threshold=args.threshold)

    mqtt_client, mqtt_cfg = mqtt_connect_from_env()

    # ---------------- Object detection client (server-side) ----------------
    obj_base = resolve_object_server_base(args)
    obj_path = env_str("OBJECT_DETECT_PATH", "/object/detect")
    obj_threshold = env_float("OBJECT_DETECT_THRESHOLD", 0.45)
    obj_max_results = env_int("OBJECT_DETECT_MAX_RESULTS", 3)
    obj_every_n = env_int("OBJECT_DETECT_EVERY_N", 12)
    obj_timeout_s = env_float("OBJECT_DETECT_TIMEOUT_S", 2.0)
    obj_stale_s = env_float("OBJECT_DETECT_STALE_S", 1.5)

    obj_preview_overlay = env_bool("OBJECT_PREVIEW_OVERLAY", True)
    obj_publish_enable = env_bool("OBJECT_PUBLISH_ENABLE", True)
    obj_topic = env_str("MQTT_TOPIC_OBJECT_DETECTIONS", "cosmo/vision/object_detections")
    obj_pub_interval = env_float("OBJECT_PUBLISH_INTERVAL_S", 0.75)

    obj_client = ObjectDetectClient(
        server_url=obj_base,
        detect_path=obj_path,
        threshold=obj_threshold,
        max_results=obj_max_results,
        timeout_s=obj_timeout_s,
        detect_every_n=obj_every_n,
        stale_s=obj_stale_s,
    )
    obj_client.start()
    obj_client.set_enabled(False)  # toggled by search mode

    if obj_base:
        print(f"[OBJ] ready {obj_base}{obj_path} every_n={obj_every_n} thresh={obj_threshold} max={obj_max_results}")
    else:
        print("[OBJ] WARNING: no OBJECT_SERVER_URL/FACES_SERVER_URL/win-ip set; object detection will stay inert")

    # ---------------- Search mode subscription (from brain) ----------------
    topic_mode = env_str("MQTT_TOPIC_VISION_MODE", "cosmo/vision/mode")

    mode_lock = threading.Lock()
    mode_state = {"enabled": False, "mode": "", "request_id": None, "session_id": None, "corr_id": None, "ts": 0}

    def on_mqtt_message(client, userdata, msg):
        if msg.topic != topic_mode:
            return
        try:
            p = json.loads((msg.payload or b"").decode("utf-8"))
        except Exception:
            return

        enabled = bool(p.get("enabled"))
        mode = str(p.get("mode") or "")
        with mode_lock:
            mode_state.update(
                {
                    "enabled": enabled,
                    "mode": mode,
                    "request_id": p.get("request_id"),
                    "session_id": p.get("session_id"),
                    "corr_id": p.get("corr_id"),
                    "ts": int(p.get("ts") or 0),
                }
            )

        # Object detect only ON in search mode
        obj_on = enabled and (mode.lower() == "search")
        obj_client.set_enabled(obj_on)

    mqtt_client.on_message = on_mqtt_message
    mqtt_client.subscribe(topic_mode, qos=0)
    print(f"[MODE] subscribed to {topic_mode}")

    # ---------------- HUD poller ----------------
    hud_poller: Optional[HudPoller] = None
    if args.preview and args.hud_enable:
        hud_url = resolve_hud_url(args)
        hud_poller = HudPoller(url=hud_url, hz=max(0.5, args.hud_hz), max_lines=args.hud_max_lines)
        hud_poller.start()
        print(f"[HUD] enabled url={hud_url} hz={args.hud_hz} max_lines={args.hud_max_lines}")

    # ---------------- Camera + preview ----------------
    cmd = [
        "rpicam-vid",
        "-t", "0",
        "--codec", "mjpeg",
        "--width", str(args.width),
        "--height", str(args.height),
        "--framerate", str(args.cam_fps),
        "--quality", str(args.quality),
        "--nopreview",
        "-o", "-"
    ]

    framebuf = FrameBuffer()
    preview_server = None
    if args.preview:
        preview_server = start_preview_server(framebuf, args.preview_host, args.preview_port)
        print(f"[PREVIEW] http://<PI_IP>:{args.preview_port}/  (or /stream.mjpg, /snapshot.jpg)")

    print(f"[VISION] Identify URL: {identify_url}")
    print("[VISION] Starting rpicam-vid...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    tracks: Dict[int, Track] = {}
    next_id = 1
    frame_i = 0

    # Object publish de-dupe
    obj_last_pub_ts = 0.0
    obj_last_sig = None

    # telemetry printing
    last_stat = 0.0

    # MediaPipe face detector
    mp_face = mp.solutions.face_detection
    with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6) as detector:
        print("now running main loop, press Ctrl+C to stop")
        try:
            for frame_rgb, raw_jpg in mjpeg_frames(proc):
                frame_i += 1
                now = time.time()

                # feed object detect client (it internally decides cadence + enabled)
                obj_client.submit_frame(frame_i, raw_jpg)

                # read mode state once per frame (cheap)
                with mode_lock:
                    search_on = bool(mode_state.get("enabled")) and str(mode_state.get("mode", "")).lower() == "search"
                    req_id = mode_state.get("request_id")
                    sess_id = mode_state.get("session_id")
                    corr_id = mode_state.get("corr_id")

                # Get latest object dets for preview/publish (no blocking)
                obj_dets, obj_ts = obj_client.get_latest()
                obj_age = (now - obj_ts) if obj_ts else None
                obj_fresh = bool(obj_dets) and obj_client.is_fresh(obj_ts, now=now)

                # --- Preview update (faces + HUD + objects) ---
                if args.preview and (frame_i % max(1, args.preview_every_n) == 0):
                    hud_lines = hud_poller.lines() if hud_poller else []
                    need_overlay = args.preview_overlay or (args.hud_enable and hud_lines) or (obj_preview_overlay and obj_fresh)

                    if need_overlay:
                        annotated_rgb = draw_preview_overlays(
                            frame_rgb,
                            tracks,
                            now=now,
                            ttl_s=args.track_ttl,
                            draw_track_overlay=args.preview_overlay,
                            hud_lines=hud_lines,
                            draw_hud_overlay=bool(args.hud_enable),
                            obj_dets=(obj_dets if (obj_preview_overlay and obj_fresh) else None),
                            obj_enabled=bool(obj_client.enabled) if hasattr(obj_client, "enabled") else search_on,
                            obj_age_s=obj_age,
                            search_on=search_on,
                        )
                        preview_jpg = encode_jpeg_bytes(annotated_rgb, quality=args.preview_quality)
                    else:
                        preview_jpg = raw_jpg

                    framebuf.update(preview_jpg)

                # Optional: publish object detections while in search mode (even if preview is off)
                if obj_publish_enable and search_on and obj_fresh:
                    sig = det_signature(obj_dets)
                    if (now - obj_last_pub_ts) >= obj_pub_interval or sig != obj_last_sig:
                        mqtt_publish(
                            mqtt_client,
                            obj_topic,
                            {
                                "ts": int(now),
                                "dets": obj_dets,
                                "request_id": req_id,
                                "session_id": sess_id,
                                "corr_id": corr_id,
                                "search_mode": True,
                            },
                        )
                        obj_last_pub_ts = now
                        obj_last_sig = sig

                # --- Face detection decimation ---
                if args.detect_every_n > 1 and (frame_i % args.detect_every_n) != 0:
                    # still print periodic telemetry
                    if now - last_stat > 2.0:
                        last_stat = now
                        #print(f"[STAT] search={search_on} obj_fresh={obj_fresh} obj_dets={len(obj_dets or [])} obj_age={(obj_age or 999):.2f}s")
                    continue

                h, w, _ = frame_rgb.shape
                results = detector.process(frame_rgb)

                # 1) collect detections
                det_bboxes: List[Tuple[int, int, int, int, float]] = []
                if results.detections:
                    for det in results.detections:
                        bbox = det.location_data.relative_bounding_box
                        x = int(bbox.xmin * w)
                        y = int(bbox.ymin * h)
                        bw = int(bbox.width * w)
                        bh = int(bbox.height * h)
                        det_score = float(det.score[0])

                        if bw < args.min_face_px or bh < args.min_face_px:
                            continue

                        pad = int(args.pad_ratio * max(bw, bh))
                        x0 = clamp(x - pad, 0, w - 1)
                        y0 = clamp(y - pad, 0, h - 1)
                        x1 = clamp(x + bw + pad, 0, w)
                        y1 = clamp(y + bh + pad, 0, h)
                        det_bboxes.append((x0, y0, x1, y1, det_score))

                # 2) match detections to tracks
                assigned = set()
                det_to_track: List[Tuple[int, Tuple[int, int, int, int], float]] = []

                for (x0, y0, x1, y1, det_score) in det_bboxes:
                    bb = (x0, y0, x1, y1)
                    best_tid = None
                    best_i = 0.0

                    for tid, tr in tracks.items():
                        if tid in assigned:
                            continue
                        s = iou(bb, tr.bbox)
                        if s > best_i:
                            best_i = s
                            best_tid = tid

                    if best_tid is not None and best_i >= 0.20:
                        tr = tracks[best_tid]
                        tr.bbox = bb
                        tr.last_seen = now
                        assigned.add(best_tid)
                        det_to_track.append((best_tid, bb, det_score))
                    else:
                        tid = next_id
                        next_id += 1
                        tracks[tid] = Track(track_id=tid, bbox=bb, last_seen=now, last_identify=0.0)
                        assigned.add(tid)
                        det_to_track.append((tid, bb, det_score))

                # 3) drop stale tracks (+ publish face_lost if needed)
                stale = [tid for tid, tr in tracks.items() if (now - tr.last_seen) > args.track_ttl]
                for tid in stale:
                    tr = tracks.get(tid)
                    if tr and tr.last_published_name != "unknown":
                        mqtt_publish(
                            mqtt_client,
                            mqtt_cfg["topic_lost"],
                            {
                                "person_id": tr.last_published_name,
                                "track_id": tid,
                                "last_seen_ts": int(tr.last_seen),
                                "ts": int(now),
                            },
                        )
                    if tid in tracks:
                        del tracks[tid]

                # 4) identify per track periodically
                for (tid, bb, det_score) in det_to_track:
                    tr = tracks.get(tid)
                    if not tr:
                        continue

                    if (now - tr.last_identify) < args.identify_period:
                        continue

                    x0, y0, x1, y1 = bb
                    crop = frame_rgb[y0:y1, x0:x1]
                    tr.last_identify = now

                    try:
                        crop_jpg = encode_jpeg_bytes(crop, quality=85)
                        resp = face_client.identify(tid, crop_jpg)

                        if resp.get("is_known", False):
                            tr.confirm_hits += 1
                            tr.score = float(resp.get("score", -1.0))
                            candidate = resp.get("name", "unknown")

                            if tr.confirm_hits >= args.confirm_required:
                                tr.name = candidate
                                tr.last_good_name_time = now

                                if tr.name != "unknown":
                                    should_publish = (tr.name != tr.last_published_name)
                                    if mqtt_cfg["publish_interval"] > 0:
                                        should_publish = should_publish or (
                                            (now - tr.last_published_ts) >= mqtt_cfg["publish_interval"]
                                        )

                                    if should_publish:
                                        mqtt_publish(
                                            mqtt_client,
                                            mqtt_cfg["topic_ident"],
                                            {
                                                "person_id": tr.name,
                                                "confidence": tr.score,
                                                "track_id": tid,
                                                "bbox": [x0, y0, x1, y1],
                                                "ts": int(now),
                                            },
                                        )
                                        tr.last_published_name = tr.name
                                        tr.last_published_ts = now
                        else:
                            tr.score = float(resp.get("score", -1.0))
                            if (now - tr.last_good_name_time) > args.latch_hold:
                                tr.name = "unknown"
                                tr.confirm_hits = 0

                    except Exception:
                        if (now - tr.last_good_name_time) > args.latch_hold:
                            tr.name = "unknown"
                            tr.confirm_hits = 0

                # 5) console output (faces)
                #if not det_to_track:
                    #print("No face")
                else:
                    parts = []
                    for tid, bb, det_score in det_to_track:
                        tr = tracks.get(tid)
                        label = tr.name if tr else "unknown"
                        parts.append(f"id={tid} {label} (det={det_score:.2f})")
                    #print(" | ".join(parts))

                # periodic telemetry
                if now - last_stat > 2.0:
                    last_stat = now
                    #print(f"[STAT] search={search_on} obj_fresh={obj_fresh} obj_dets={len(obj_dets or [])} obj_age={(obj_age or 999):.2f}s")

        except KeyboardInterrupt:
            print("\nStopping...")

        finally:
            try:
                obj_client.stop()
            except Exception:
                pass

            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    proc.kill()

            if preview_server is not None:
                preview_server.shutdown()

            if hud_poller is not None:
                hud_poller.stop()

            try:
                mqtt_client.loop_stop()
                mqtt_client.disconnect()
            except Exception:
                pass


if __name__ == "__main__":
    main()
