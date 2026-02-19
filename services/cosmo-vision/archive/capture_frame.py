#!/usr/bin/env python3
"""
capture_frame.py

Capture ONE JPEG frame from rpicam-vid (MJPEG to stdout) and save it to disk.

Default output folder: services/cosmo-vision/captures/
Auto-names files as: snap_0001.jpg, snap_0002.jpg, ...

No third-party deps (stdlib only).
"""

import argparse
import os
import signal
import subprocess
import time
from pathlib import Path


JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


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


def next_filename(out_dir: Path, prefix: str) -> Path:
    # Find existing files like prefix_0001.jpg and pick next number
    max_n = 0
    for p in out_dir.glob(f"{prefix}_*.jpg"):
        stem = p.stem  # e.g., snap_0007
        parts = stem.split("_")
        if len(parts) == 2 and parts[0] == prefix and parts[1].isdigit():
            max_n = max(max_n, int(parts[1]))
    return out_dir / f"{prefix}_{max_n + 1:04d}.jpg"


def main():
    ap = argparse.ArgumentParser(description="Capture one frame from rpicam-vid and save to a folder")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=3.0)

    # Default folder: alongside this script in cosmo-vision
    default_dir = Path(__file__).resolve().parent / "captures"
    ap.add_argument("--out-dir", default=str(default_dir))
    ap.add_argument("--prefix", default="snap", help="Filename prefix, e.g. snap -> snap_0001.jpg")
    ap.add_argument("--name", default="", help="Optional exact filename (overrides auto numbering)")

    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    jpeg = capture_one_jpeg(args.width, args.height, args.fps, args.timeout)

    if args.name:
        out_path = out_dir / args.name
        if out_path.suffix.lower() != ".jpg":
            out_path = out_path.with_suffix(".jpg")
    else:
        out_path = next_filename(out_dir, args.prefix)

    out_path.write_bytes(jpeg)
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
