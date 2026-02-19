import argparse
import subprocess
import time
import io
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw
import mediapipe as mp
import requests

import os
import json

try:
    import paho.mqtt.client as mqtt
except Exception:
    mqtt = None

mp_face = mp.solutions.face_detection


# ---------------- MQTT (minimal speech) ----------------
def _mqtt_connect():
    if mqtt is None:
        return None
    host = os.getenv("MQTT_HOST", "127.0.0.1")
    port = int(os.getenv("MQTT_PORT", "1883"))
    user = os.getenv("MQTT_USERNAME", "").strip()
    pw = os.getenv("MQTT_PASSWORD", "")

    try:
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="capture-face-crops")
        if user:
            c.username_pw_set(user, pw)
        c.connect(host, port, keepalive=20)
        return c
    except Exception:
        return None


def _mqtt_say(client, text: str):
    if not client:
        return
    topic = os.getenv("MQTT_TOPIC_SPEECH_SAY", "cosmo/audio/speech_say")
    payload = {"text": text, "ts": int(time.time())}
    try:
        client.publish(topic, json.dumps(payload), qos=0, retain=False)
    except Exception:
        pass


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------- MJPEG frames ----------------
SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


def mjpeg_frames(proc, chunk_size=8192, max_buf_bytes=2_000_000):
    """Yield (RGB_frame, raw_jpeg_bytes) decoded from MJPEG stream on proc.stdout."""
    buf = bytearray()

    while True:
        try:
            chunk = proc.stdout.read(chunk_size)
        except KeyboardInterrupt:
            return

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

            jpg = bytes(buf[start:end + 2])
            del buf[:end + 2]

            try:
                img = Image.open(io.BytesIO(jpg)).convert("RGB")
                yield np.array(img), jpg
            except Exception:
                continue


# ---------------- Quality gates ----------------
def rgb_to_gray_u8(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return gray.astype(np.uint8)


def laplacian_variance(gray_u8: np.ndarray) -> float:
    """Simple sharpness score: variance of a 4-neighbor Laplacian. Higher = sharper."""
    g = gray_u8.astype(np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    center = g[1:-1, 1:-1]
    lap = (
        -4.0 * center
        + g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
    )
    return float(lap.var())


def encode_jpeg_bytes(rgb: np.ndarray, quality: int = 75) -> bytes:
    im = Image.fromarray(rgb)
    bio = io.BytesIO()
    im.save(bio, format="JPEG", quality=quality, optimize=True)
    return bio.getvalue()


# ---------------- Identify helper ----------------
def identify_crop(
    session: requests.Session,
    identify_url: str,
    crop_rgb: np.ndarray,
    threshold: float,
    track_id: int = 0,
    timeout_s: float = 2.0,
    jpeg_quality: int = 85,
) -> dict:
    """
    Calls server /identify with the crop.
    Returns dict with keys at least: is_known(bool), name(str), score(float).
    On any error, returns is_known=False (treat as unknown) + error info.
    """
    try:
        jpg = encode_jpeg_bytes(crop_rgb, quality=jpeg_quality)
        files = {"image": ("crop.jpg", jpg, "image/jpeg")}
        data = {"track_id": str(track_id), "threshold": str(threshold)}
        r = session.post(identify_url, files=files, data=data, timeout=timeout_s)
        if r.status_code != 200:
            return {"is_known": False, "name": "unknown", "score": 0.0, "error": f"HTTP {r.status_code}"}
        j = r.json()
        j.setdefault("is_known", False)
        j.setdefault("name", "unknown")
        j.setdefault("score", 0.0)
        return j
    except Exception as e:
        return {"is_known": False, "name": "unknown", "score": 0.0, "error": str(e)}


# ---------------- Optional Preview Server ----------------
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
  <head><meta charset="utf-8"><title>Cosmo Enrollment Preview</title></head>
  <body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
    <div style="padding:10px">Cosmo Enrollment Preview (MediaPipe boxes)</div>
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


# ---------------- Overlay drawing ----------------
def draw_preview_overlay(
    frame_rgb: np.ndarray,
    status_lines: List[str],
    det_boxes: List[Tuple[int, int, int, int, float]],
    best_box: Optional[Tuple[int, int, int, int]],
) -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)

    for (x0, y0, x1, y1, score) in det_boxes:
        draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=2)
        label = f"{score:.2f}"
        tx0, ty0 = x0, max(0, y0 - 16)
        draw.rectangle([tx0, ty0, tx0 + 42, ty0 + 16], fill=(0, 0, 0))
        draw.text((tx0 + 3, ty0 + 1), label, fill=(255, 255, 255))

    if best_box is not None:
        x0, y0, x1, y1 = best_box
        draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 255), width=3)

    x, y = 8, 8
    for line in status_lines:
        tw = max(220, 8 * len(line))
        draw.rectangle([x - 4, y - 2, x + tw, y + 14], fill=(0, 0, 0))
        draw.text((x, y), line, fill=(255, 255, 255))
        y += 16

    return np.array(img)


# ---------------- Public API: run_capture ----------------
@dataclass
class CaptureResult:
    name: str
    outdir: Path
    person_dir: Path
    saved: int
    count_target: int
    rejects: Dict[str, int]
    last_reason: str
    elapsed_s: float
    ok: bool
    preview_url: Optional[str] = None


def run_capture(
    *,
    name: str,
    outdir: str = "enrollments",
    count: int = 50,
    warmup: int = 10,
    save_fps: float = 2.0,
    detect_every_n: int = 1,
    width: int = 640,
    height: int = 480,
    cam_fps: int = 15,
    quality: int = 80,
    min_score: float = 0.70,
    model_selection: int = 0,
    min_face_px: int = 140,
    pad_ratio: float = 0.25,
    min_brightness: float = 45.0,
    max_brightness: float = 220.0,
    min_sharpness: float = 60.0,
    preview: bool = False,
    preview_host: str = "0.0.0.0",
    preview_port: int = 8081,
    preview_overlay: bool = True,
    preview_every_n: int = 1,
    preview_quality: int = 70,
    identify_url: str = "",
    identify_threshold: float = 0.45,
    identify_timeout: float = 2.0,
    identify_jpeg_quality: int = 85,
    save_known: bool = False,
    quiet: bool = False,
) -> CaptureResult:
    if not name or not name.strip():
        raise ValueError("name must be a non-empty string")

    outdir_p = Path(outdir)
    person_dir = outdir_p / name
    person_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "rpicam-vid",
        "-t", "0",
        "--codec", "mjpeg",
        "--width", str(width),
        "--height", str(height),
        "--framerate", str(cam_fps),
        "--quality", str(quality),
        "--nopreview",
        "-o", "-"
    ]

    if not quiet:
        print(f"Output folder: {person_dir.resolve()}")

    framebuf = FrameBuffer()
    preview_server = None
    preview_url = None
    if preview:
        preview_server = start_preview_server(framebuf, preview_host, preview_port)
        preview_url = f"http://<PI_IP>:{preview_port}/"
        if not quiet:
            print(f"[PREVIEW] {preview_url}")

    if not quiet:
        print("Starting rpicam-vid...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    detector = mp_face.FaceDetection(
        model_selection=model_selection,
        min_detection_confidence=min_score
    )

    session = requests.Session() if identify_url else None

    saved = 0
    frame_i = 0
    start_t = time.time()
    last_save_t = 0.0
    save_interval = 1.0 / max(save_fps, 0.1)

    rejects = {
        "no_face": 0, "small_or_low": 0, "dark": 0, "bright": 0, "blurry": 0,
        "known": 0, "identify_fail": 0
    }
    last_reason = "starting..."
    last_det_boxes: List[Tuple[int, int, int, int, float]] = []
    last_best_box: Optional[Tuple[int, int, int, int]] = None

    # MQTT speech state
    say_client = _mqtt_connect()
    said_start = False
    said_done = False
    bad_streak = 0
    last_move_say_t = 0.0
    MOVE_COOLDOWN_S = 5.0
    MOVE_STREAK_FRAMES = 20

    try:
        for frame_rgb, raw_jpg in mjpeg_frames(proc):
            now = time.time()
            elapsed = now - start_t
            frame_i += 1

            ran_detection = (detect_every_n <= 1) or (frame_i % detect_every_n == 0)
            results = None
            if ran_detection:
                results = detector.process(frame_rgb)

                h, w, _ = frame_rgb.shape
                det_boxes: List[Tuple[int, int, int, int, float]] = []
                if results.detections:
                    for det in results.detections:
                        score = float(det.score[0])
                        bbox = det.location_data.relative_bounding_box
                        x = int(bbox.xmin * w)
                        y = int(bbox.ymin * h)
                        bw = int(bbox.width * w)
                        bh = int(bbox.height * h)

                        x0 = clamp(x, 0, w - 1)
                        y0 = clamp(y, 0, h - 1)
                        x1 = clamp(x + bw, 0, w)
                        y1 = clamp(y + bh, 0, h)
                        det_boxes.append((x0, y0, x1, y1, score))

                last_det_boxes = det_boxes

            # Preview update
            if preview and (frame_i % max(1, preview_every_n) == 0):
                if preview_overlay:
                    if elapsed < warmup:
                        status = [f"WARMUP: {int(warmup - elapsed)}s",
                                  f"Saved: {saved}/{count}",
                                  f"Last: {last_reason}"]
                    else:
                        status = [f"CAPTURE: {saved}/{count}",
                                  f"Last: {last_reason}",
                                  f"Rejects: nf={rejects['no_face']} sl={rejects['small_or_low']} "
                                  f"d={rejects['dark']} b={rejects['bright']} bl={rejects['blurry']} "
                                  f"k={rejects['known']} idf={rejects['identify_fail']}"]
                    annotated = draw_preview_overlay(
                        frame_rgb,
                        status_lines=status,
                        det_boxes=last_det_boxes,
                        best_box=last_best_box,
                    )
                    preview_jpg = encode_jpeg_bytes(annotated, quality=preview_quality)
                else:
                    preview_jpg = raw_jpg

                framebuf.update(preview_jpg)

            # Warmup
            if elapsed < warmup:
                last_reason = "warming up"
                continue

            # Speak start once right after warmup ends
            if not said_start:
                _mqtt_say(say_client, "Okay. Hold still. Capturing photos now.")
                said_start = True

            if saved >= count:
                break

            # Save throttling
            if (now - last_save_t) < save_interval:
                last_reason = "save throttle"
                continue

            if not ran_detection or results is None:
                last_reason = "skipped detection frame"
                continue

            h, w, _ = frame_rgb.shape

            # If we have detections, we’re not in a “nothing works” streak anymore
            if results.detections:
                bad_streak = 0

            if not results.detections:
                rejects["no_face"] += 1
                last_reason = "no face"
                last_best_box = None

                bad_streak += 1
                if bad_streak >= MOVE_STREAK_FRAMES and (now - last_move_say_t) >= MOVE_COOLDOWN_S:
                    _mqtt_say(say_client, "Please move closer.")
                    last_move_say_t = now

                continue

            # Build candidates meeting score/size gates (sort by area desc)
            candidates = []
            for det in results.detections:
                score = float(det.score[0])
                bbox = det.location_data.relative_bounding_box
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)

                if score < min_score or bw < min_face_px or bh < min_face_px:
                    continue

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                pad = int(pad_ratio * max(bw, bh))
                x0 = clamp(x - pad, 0, w - 1)
                y0 = clamp(y - pad, 0, h - 1)
                x1 = clamp(x + bw + pad, 0, w)
                y1 = clamp(y + bh + pad, 0, h)
                area = (x1 - x0) * (y1 - y0)

                candidates.append((area, det, (x0, y0, x1, y1)))

            if not candidates:
                rejects["small_or_low"] += 1
                last_reason = "face too small/low-score"
                last_best_box = None

                bad_streak += 1
                if bad_streak >= MOVE_STREAK_FRAMES and (now - last_move_say_t) >= MOVE_COOLDOWN_S:
                    _mqtt_say(say_client, "Please move closer.")
                    last_move_say_t = now

                continue

            candidates.sort(key=lambda t: t[0], reverse=True)

            saved_this_frame = False

            for _, det, (x0, y0, x1, y1) in candidates:
                crop = frame_rgb[y0:y1, x0:x1]
                last_best_box = (x0, y0, x1, y1)

                gray = rgb_to_gray_u8(crop)
                mean_brightness = float(gray.mean())
                sharpness = laplacian_variance(gray)

                if mean_brightness < min_brightness:
                    rejects["dark"] += 1
                    last_reason = f"reject dark (bright={mean_brightness:.1f})"
                    continue
                if mean_brightness > max_brightness:
                    rejects["bright"] += 1
                    last_reason = f"reject bright (bright={mean_brightness:.1f})"
                    continue
                if sharpness < min_sharpness:
                    rejects["blurry"] += 1
                    last_reason = f"reject blurry (sharp={sharpness:.1f})"
                    continue

                if session is not None and identify_url:
                    ident = identify_crop(
                        session=session,
                        identify_url=identify_url,
                        crop_rgb=crop,
                        threshold=identify_threshold,
                        track_id=0,
                        timeout_s=identify_timeout,
                        jpeg_quality=identify_jpeg_quality,
                    )
                    if "error" in ident:
                        rejects["identify_fail"] += 1
                        last_reason = f"identify fail -> treating unknown ({ident['error']})"
                    else:
                        if ident.get("is_known", False) and not save_known:
                            rejects["known"] += 1
                            last_reason = f"skip known: {ident.get('name','?')} (score={ident.get('score',0):.2f})"
                            continue
                        if ident.get("is_known", False):
                            last_reason = f"KNOWN allowed: {ident.get('name','?')} ({ident.get('score',0):.2f})"
                        else:
                            last_reason = f"UNKNOWN (score={ident.get('score',0):.2f})"

                out_path = person_dir / f"{name}_{saved:04d}.jpg"
                Image.fromarray(crop).save(out_path, quality=92)

                saved += 1
                last_save_t = now
                saved_this_frame = True
                bad_streak = 0  # success resets the streak

                if not quiet:
                    print(
                        f"[{saved:03d}/{count}] {out_path.name} "
                        f"mp_score={float(det.score[0]):.2f} crop={crop.shape} "
                        f"bright={mean_brightness:.1f} sharp={sharpness:.1f} "
                        f"reason={last_reason}"
                    )
                break

            if saved >= count and not said_done:
                _mqtt_say(say_client, "Capture complete.")
                said_done = True
                break

            if not saved_this_frame:
                if session is not None and identify_url and rejects["known"] > 0:
                    last_reason = "no unknown face this frame"

    except KeyboardInterrupt:
        if not quiet:
            print("\nStopped by user.")
    finally:
        # Ensure "done" only if successful
        if say_client and not said_done and saved >= count:
            _mqtt_say(say_client, "Capture complete.")
            said_done = True

        if say_client:
            try:
                say_client.disconnect()
            except Exception:
                pass

        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()

        if preview_server is not None:
            preview_server.shutdown()

    elapsed_s = time.time() - start_t
    ok = (saved >= count) if count >= 0 else True

    if not quiet:
        print(f"\nDone. Saved {saved} crops to {person_dir.resolve()}")
        print("Rejects:", rejects)

    return CaptureResult(
        name=name,
        outdir=outdir_p,
        person_dir=person_dir,
        saved=saved,
        count_target=count,
        rejects=rejects,
        last_reason=last_reason,
        elapsed_s=elapsed_s,
        ok=ok,
        preview_url=preview_url,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Person label (folder name)")
    ap.add_argument("--outdir", default="enrollments", help="Base output directory")
    ap.add_argument("--count", type=int, default=50, help="How many crops to save")
    ap.add_argument("--warmup", type=int, default=10, help="Seconds to wait before saving")

    ap.add_argument("--save_fps", type=float, default=2.0, help="Max crops/sec to save")
    ap.add_argument("--detect_every_n", type=int, default=1, help="Run detector every N frames (1 = every frame)")

    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--cam_fps", type=int, default=15)
    ap.add_argument("--quality", type=int, default=80)

    ap.add_argument("--min_score", type=float, default=0.70, help="Require detection score >= this")
    ap.add_argument("--model_selection", type=int, default=0, choices=[0, 1],
                    help="MediaPipe model: 0=short-range, 1=long-range")
    ap.add_argument("--min_face_px", type=int, default=140, help="Require face bbox width/height >= this")
    ap.add_argument("--pad_ratio", type=float, default=0.25, help="Pad around bbox")

    ap.add_argument("--min_brightness", type=float, default=45.0)
    ap.add_argument("--max_brightness", type=float, default=220.0)
    ap.add_argument("--min_sharpness", type=float, default=60.0)

    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--preview-host", default="0.0.0.0")
    ap.add_argument("--preview-port", type=int, default=8081)
    ap.add_argument("--preview-overlay", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--preview-every-n", type=int, default=1)
    ap.add_argument("--preview-quality", type=int, default=70)

    ap.add_argument("--identify-url", default="", help="e.g. http://<WIN_IP>:8008/identify (optional)")
    ap.add_argument("--identify-threshold", type=float, default=0.45)
    ap.add_argument("--identify-timeout", type=float, default=2.0)
    ap.add_argument("--identify-jpeg-quality", type=int, default=85)
    ap.add_argument("--save-known", action="store_true",
                    help="If set, allow saving even if /identify says KNOWN (default: skip KNOWN)")

    ap.add_argument("--quiet", action="store_true", help="Less stdout logging")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    res = run_capture(
        name=args.name,
        outdir=args.outdir,
        count=args.count,
        warmup=args.warmup,
        save_fps=args.save_fps,
        detect_every_n=args.detect_every_n,
        width=args.width,
        height=args.height,
        cam_fps=args.cam_fps,
        quality=args.quality,
        min_score=args.min_score,
        model_selection=args.model_selection,
        min_face_px=args.min_face_px,
        pad_ratio=args.pad_ratio,
        min_brightness=args.min_brightness,
        max_brightness=args.max_brightness,
        min_sharpness=args.min_sharpness,
        preview=args.preview,
        preview_host=args.preview_host,
        preview_port=args.preview_port,
        preview_overlay=args.preview_overlay,
        preview_every_n=args.preview_every_n,
        preview_quality=args.preview_quality,
        identify_url=args.identify_url,
        identify_threshold=args.identify_threshold,
        identify_timeout=args.identify_timeout,
        identify_jpeg_quality=args.identify_jpeg_quality,
        save_known=args.save_known,
        quiet=args.quiet,
    )
    return 0 if res.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
