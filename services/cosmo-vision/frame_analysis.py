#!/usr/bin/env python3
"""
frame_analysis.py

Grab ONE frame from rpicam-vid (MJPEG to stdout), preview it with OpenCV,
then exit.

Requires: opencv-python (you have opencv-contrib-python) + numpy
"""

import argparse
import os
import signal
import subprocess
import time

import cv2
import numpy as np


JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


def capture_one_jpeg(width, height, fps, timeout_s):
    cmd = [
        "rpicam-vid",
        "-t", "0",                 # run until we stop it
        "--codec", "mjpeg",
        "--width", str(width),
        "--height", str(height),
        "--framerate", str(fps),
        "-o", "-",                 # MJPEG to stdout
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,    # so we can kill the whole process group
        bufsize=0,
    )

    try:
        assert proc.stdout is not None
        buf = bytearray()
        deadline = time.time() + timeout_s

        while time.time() < deadline:
            chunk = proc.stdout.read(4096)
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
        # Always stop rpicam-vid cleanly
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


def main():
    ap = argparse.ArgumentParser(description="Capture and preview one frame from rpicam-vid")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--save", default="", help="Optional path to save the captured JPEG")
    args = ap.parse_args()

    jpeg = capture_one_jpeg(args.width, args.height, args.fps, args.timeout)

    if args.save:
        with open(args.save, "wb") as f:
            f.write(jpeg)
        print(f"Saved: {args.save}")

    # Decode to image (BGR)
    img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("OpenCV failed to decode JPEG.")

    # Preview (requires a desktop / X server)
    cv2.imshow("frame_analysis - press any key to close", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
