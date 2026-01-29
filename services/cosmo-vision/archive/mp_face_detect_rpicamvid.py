import subprocess
import time
import numpy as np
from PIL import Image
import io

import mediapipe as mp

# --- MediaPipe face detector ---
mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def mjpeg_frames(proc, chunk_size=8192, max_buf_bytes=2_000_000):
    """
    Generator that yields decoded RGB frames from an MJPEG byte stream.
    Parses JPEG SOI (FFD8) and EOI (FFD9) markers from stdout.
    """
    buf = bytearray()
    SOI = b"\xff\xd8"
    EOI = b"\xff\xd9"

    while True:
        try:
            chunk = proc.stdout.read(chunk_size)
        except KeyboardInterrupt:
            return

        if not chunk:
            return

        buf.extend(chunk)

        # Cap buffer to avoid runaway growth if markers are missed
        if len(buf) > max_buf_bytes:
            del buf[:-1024]

        while True:
            start = buf.find(SOI)
            if start < 0:
                break

            end = buf.find(EOI, start + 2)
            if end < 0:
                # Need more data
                # But if start isn't at 0, drop junk before it
                if start > 0:
                    del buf[:start]
                break

            jpg = bytes(buf[start:end + 2])
            del buf[:end + 2]

            try:
                img = Image.open(io.BytesIO(jpg)).convert("RGB")
                yield np.array(img)
            except Exception:
                # Skip corrupt frames
                continue


def main():
    # Keep it modest to save CPU (you can bump later)
    width, height = 640, 480
    framerate = 15

    cmd = [
        "rpicam-vid",
        "-t", "0",
        "--codec", "mjpeg",
        "--width", str(width),
        "--height", str(height),
        "--framerate", str(framerate),
        "--quality", "80",
        "--nopreview",
        "-o", "-"
    ]

    print("Starting rpicam-vid...")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0
    )

    detect_every_n = 8       # CPU saver: detect every N frames
    min_face_px = 120        # ignore tiny detections (helps stability + future recognition)
    pad_ratio = 0.15

    frame_i = 0
    last_no_face_print = 0.0
    no_face_print_every_s = 2.0

    try:
        for frame_rgb in mjpeg_frames(proc):
            frame_i += 1
            if frame_i % detect_every_n != 0:
                continue

            h, w, _ = frame_rgb.shape
            results = detector.process(frame_rgb)

            if not results.detections:
                now = time.time()
                if now - last_no_face_print > no_face_print_every_s:
                    print("No face")
                    last_no_face_print = now
                continue

            # If there are detections, report them
            for idx, det in enumerate(results.detections):
                bbox = det.location_data.relative_bounding_box
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)

                # Skip tiny faces (usually far away / not useful for recognition)
                if bw < min_face_px or bh < min_face_px:
                    continue

                pad = int(pad_ratio * max(bw, bh))
                x0 = clamp(x - pad, 0, w - 1)
                y0 = clamp(y - pad, 0, h - 1)
                x1 = clamp(x + bw + pad, 0, w)
                y1 = clamp(y + bh + pad, 0, h)

                crop = frame_rgb[y0:y1, x0:x1]
                score = float(det.score[0])

                print(f"Face {idx}: score={score:.2f} bbox=({x0},{y0})-({x1},{y1}) crop={crop.shape}")

            time.sleep(0.001)

    except KeyboardInterrupt:
        print("\nStopping...")

    finally:
        # Cleanly stop rpicam-vid
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
