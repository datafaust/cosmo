#!/usr/bin/env python3
"""Bounded, read-only UART ToF capture for stationary sensor measurements."""

import argparse
import time

from navigation_prototype import TofCoverageDiagnostics, ensure_csv
from tof_obstacle import LatestTof, TofObstacle


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--uart-port", default="/dev/serial0")
    ap.add_argument("--uart-baud", type=int, default=115200)
    ap.add_argument("--tof-diag-csv", required=True)
    ap.add_argument("--csv-mode", default="overwrite", choices=["append", "overwrite"])
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--duration-seconds", type=float, default=15.0)
    args = ap.parse_args()
    if args.samples <= 0 or args.duration_seconds <= 0:
        ap.error("--samples and --duration-seconds must be positive")

    import serial

    detector = TofObstacle()
    latest = LatestTof()
    csv_file, writer = ensure_csv(
        args.tof_diag_csv, args.csv_mode, TofCoverageDiagnostics.FIELDS)
    diagnostics = TofCoverageDiagnostics(writer, csv_file, sample_limit=args.samples,
                                         min_floor_mm=detector.min_floor_mm)
    deadline = time.monotonic() + args.duration_seconds
    try:
        # This opens the receive side only. No command or STOP is sent to the ESP32.
        with serial.Serial(args.uart_port, args.uart_baud, timeout=0.2) as port:
            while (time.monotonic() < deadline
                   and diagnostics.samples_written < args.samples):
                line = port.readline()
                if not line.startswith(b"TOF,"):
                    continue
                try:
                    latest.update_line(line.decode("ascii"))
                except (UnicodeError, ValueError):
                    continue
                snapshot = latest.snapshot()
                info = detector.evaluate(snapshot)
                diagnostics.observe(snapshot, info, None, None, "stationary")
    finally:
        csv_file.close()
    print(f"Captured {diagnostics.samples_written} distinct frames to {args.tof_diag_csv}")


if __name__ == "__main__":
    main()
