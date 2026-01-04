import argparse
import subprocess
import time
import io
import threading
from pathlib import Path
from typing import Optional, List, Tuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw
import mediapipe as mp

mp_face = mp.solutions.face_detection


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
# We keep last detections so preview can still show boxes even when we skip detection on some frames.
def draw_preview_overlay(
    frame_rgb: np.ndarray,
    status_lines: List[str],
    det_boxes: List[Tuple[int, int, int, int, float]],
    best_box: Optional[Tuple[int, int, int, int]],
) -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)

    # Draw all detections (green)
    for (x0, y0, x1, y1, score) in det_boxes:
        draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=2)
        label = f"{score:.2f}"
        # small label background
        tx0, ty0 = x0, max(0, y0 - 16)
        draw.rectangle([tx0, ty0, tx0 + 42, ty0 + 16], fill=(0, 0, 0))
        draw.text((tx0 + 3, ty0 + 1), label, fill=(255, 255, 255))

    # Highlight the "best" (selected) face (cyan)
    if best_box is not None:
        x0, y0, x1, y1 = best_box
        draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 255), width=3)

    # Status text (top-left)
    x, y = 8, 8
    for line in status_lines:
        # background bar for readability
        tw = max(220, 8 * len(line))
        draw.rectangle([x - 4, y - 2, x + tw, y + 14], fill=(0, 0, 0))
        draw.text((x, y), line, fill=(255, 255, 255))
        y += 16

    return np.array(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Person label (folder name)")
    ap.add_argument("--outdir", default="enrollments", help="Base output directory")
    ap.add_argument("--count", type=int, default=50, help="How many crops to save")
    ap.add_argument("--warmup", type=int, default=10, help="Seconds to wait before saving")

    # Capture and save throttles
    ap.add_argument("--save_fps", type=float, default=2.0, help="Max crops/sec to save")
    ap.add_argument("--detect_every_n", type=int, default=1, help="Run detector every N frames (1 = every frame)")

    # Camera settings
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--cam_fps", type=int, default=15)
    ap.add_argument("--quality", type=int, default=80)

    # Face selection / crop parameters
    ap.add_argument("--min_score", type=float, default=0.70, help="Require detection score >= this")
    ap.add_argument("--min_face_px", type=int, default=140, help="Require face bbox width/height >= this")
    ap.add_argument("--pad_ratio", type=float, default=0.25, help="Pad around bbox (0.25 is safer than 0.15)")

    # Quality gates (reject dark/blurry)
    ap.add_argument("--min_brightness", type=float, default=45.0, help="Reject crops darker than this mean gray")
    ap.add_argument("--max_brightness", type=float, default=220.0, help="Reject crops brighter than this mean gray")
    ap.add_argument("--min_sharpness", type=float, default=60.0, help="Reject crops with Laplacian var below this")

    # Preview (headless HTTP MJPEG)
    ap.add_argument("--preview", action="store_true", help="Enable HTTP preview (OFF by default)")
    ap.add_argument("--preview-host", default="0.0.0.0")
    ap.add_argument("--preview-port", type=int, default=8081)
    ap.add_argument("--preview-overlay", action=argparse.BooleanOptionalAction, default=True,
                    help="Draw boxes/status on preview (default: on)")
    ap.add_argument("--preview-every-n", type=int, default=1,
                    help="Update preview every N frames (increase to reduce CPU)")
    ap.add_argument("--preview-quality", type=int, default=70,
                    help="JPEG quality for preview stream (default: 70)")

    args = ap.parse_args()

    person_dir = Path(args.outdir) / args.name
    person_dir.mkdir(parents=True, exist_ok=True)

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

    print(f"Output folder: {person_dir.resolve()}")

    # Preview server
    framebuf = FrameBuffer()
    preview_server = None
    if args.preview:
        preview_server = start_preview_server(framebuf, args.preview_host, args.preview_port)
        print(f"[PREVIEW] http://<PI_IP>:{args.preview_port}/ (or /stream.mjpg, /snapshot.jpg)")

    print("Starting rpicam-vid...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    detector = mp_face.FaceDetection(
        model_selection=0,
        min_detection_confidence=args.min_score
    )

    saved = 0
    frame_i = 0
    start_t = time.time()
    last_save_t = 0.0
    save_interval = 1.0 / max(args.save_fps, 0.1)

    rejects = {"no_face": 0, "small_or_low": 0, "dark": 0, "bright": 0, "blurry": 0}
    last_reason = "starting..."
    last_det_boxes: List[Tuple[int, int, int, int, float]] = []
    last_best_box: Optional[Tuple[int, int, int, int]] = None

    try:
        for frame_rgb, raw_jpg in mjpeg_frames(proc):
            now = time.time()
            elapsed = now - start_t
            frame_i += 1

            # --- Run detection on schedule (for preview boxes + for saving decisions) ---
            ran_detection = (args.detect_every_n <= 1) or (frame_i % args.detect_every_n == 0)
            results = None
            if ran_detection:
                results = detector.process(frame_rgb)

                # Update last_det_boxes for preview (all faces)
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

                        # raw face bbox (no padding) for preview clarity
                        x0 = clamp(x, 0, w - 1)
                        y0 = clamp(y, 0, h - 1)
                        x1 = clamp(x + bw, 0, w)
                        y1 = clamp(y + bh, 0, h)
                        det_boxes.append((x0, y0, x1, y1, score))

                last_det_boxes = det_boxes
                # last_best_box will be set when we pick a "best" for saving below

            # --- Preview update (raw or overlay) ---
            if args.preview and (frame_i % max(1, args.preview_every_n) == 0):
                if args.preview_overlay:
                    # Status lines
                    if elapsed < args.warmup:
                        status = [
                            f"WARMUP: {int(args.warmup - elapsed)}s",
                            f"Saved: {saved}/{args.count}",
                            f"Last: {last_reason}",
                        ]
                    else:
                        status = [
                            f"CAPTURE: {saved}/{args.count}",
                            f"Last: {last_reason}",
                            f"Rejects: nf={rejects['no_face']} sl={rejects['small_or_low']} d={rejects['dark']} b={rejects['bright']} bl={rejects['blurry']}",
                        ]

                    annotated = draw_preview_overlay(
                        frame_rgb,
                        status_lines=status,
                        det_boxes=last_det_boxes,
                        best_box=last_best_box,
                    )
                    preview_jpg = encode_jpeg_bytes(annotated, quality=args.preview_quality)
                else:
                    # cheapest path: just forward camera MJPEG
                    preview_jpg = raw_jpg

                framebuf.update(preview_jpg)

            # --- Warmup: don't save, but keep preview going ---
            if elapsed < args.warmup:
                last_reason = "warming up"
                continue

            if saved >= args.count:
                break

            # Save throttling
            if (now - last_save_t) < save_interval:
                last_reason = "save throttle"
                continue

            # If we did not run detection on this frame, skip saving this frame
            if not ran_detection or results is None:
                last_reason = "skipped detection frame"
                continue

            h, w, _ = frame_rgb.shape

            if not results.detections:
                rejects["no_face"] += 1
                last_reason = "no face"
                last_best_box = None
                continue

            # Choose best face: biggest bbox area, meeting score/size gates
            best_det = None
            best_area = 0
            best_padded_box = None

            for det in results.detections:
                score = float(det.score[0])
                bbox = det.location_data.relative_bounding_box
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)

                if score < args.min_score or bw < args.min_face_px or bh < args.min_face_px:
                    continue

                area = bw * bh
                if area > best_area:
                    best_area = area
                    best_det = det

            if best_det is None:
                rejects["small_or_low"] += 1
                last_reason = "face too small/low-score"
                last_best_box = None
                continue

            bbox = best_det.location_data.relative_bounding_box
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            pad = int(args.pad_ratio * max(bw, bh))
            x0 = clamp(x - pad, 0, w - 1)
            y0 = clamp(y - pad, 0, h - 1)
            x1 = clamp(x + bw + pad, 0, w)
            y1 = clamp(y + bh + pad, 0, h)

            crop = frame_rgb[y0:y1, x0:x1]
            last_best_box = (x0, y0, x1, y1)  # highlight padded crop region in preview

            # Quality gates on crop
            gray = rgb_to_gray_u8(crop)
            mean_brightness = float(gray.mean())
            sharpness = laplacian_variance(gray)

            if mean_brightness < args.min_brightness:
                rejects["dark"] += 1
                last_reason = f"reject dark (bright={mean_brightness:.1f})"
                continue
            if mean_brightness > args.max_brightness:
                rejects["bright"] += 1
                last_reason = f"reject bright (bright={mean_brightness:.1f})"
                continue
            if sharpness < args.min_sharpness:
                rejects["blurry"] += 1
                last_reason = f"reject blurry (sharp={sharpness:.1f})"
                continue

            out_path = person_dir / f"{args.name}_{saved:04d}.jpg"
            Image.fromarray(crop).save(out_path, quality=92)

            saved += 1
            last_save_t = now
            last_reason = f"SAVED {out_path.name}"

            print(
                f"[{saved:03d}/{args.count}] {out_path.name} "
                f"score={float(best_det.score[0]):.2f} crop={crop.shape} "
                f"bright={mean_brightness:.1f} sharp={sharpness:.1f}"
            )

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()

        if preview_server is not None:
            preview_server.shutdown()

    print(f"\nDone. Saved {saved} crops to {person_dir.resolve()}")
    print("Rejects:", rejects)


if __name__ == "__main__":
    main()
