#!/usr/bin/env python3
"""
motor_test.py — UART motor sequence tester for cosmo_v2

Sends commands like:
  DRV,<throttle>,<turn>\n
  STOP\n

Throttle/turn are floats in [-1.0, +1.0].
Keeps re-sending at KEEPALIVE_S to satisfy the ESP32 failsafe.

Default serial port on Raspberry Pi is /dev/serial0.
"""

import argparse
import sys
import time

import serial


KEEPALIVE_S = 0.12  # resend rate while moving (must be < FAILSAFE_MS/1000)


def clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def send_line(ser: serial.Serial, line: str) -> None:
    if not line.endswith("\n"):
        line += "\n"
    ser.write(line.encode("ascii", errors="ignore"))
    ser.flush()


def drain_rx(ser: serial.Serial, seconds: float = 0.15) -> None:
    """Print any incoming bytes for a short time (you may see echo / READY)."""
    end = time.time() + seconds
    buf = b""
    while time.time() < end:
        chunk = ser.read(256)
        if chunk:
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip(b"\r")
                if line:
                    print(f"RX: {line!r}")
        else:
            time.sleep(0.01)


def drive(ser: serial.Serial, t: float, r: float, duration_s: float) -> None:
    """Drive for duration_s, maintaining keepalives."""
    t = clamp(t)
    r = clamp(r)
    end = time.time() + max(0.0, duration_s)

    while time.time() < end:
        send_line(ser, f"DRV,{t:.2f},{r:.2f}")
        drain_rx(ser, 0.02)
        time.sleep(KEEPALIVE_S)

    # stop at end of each segment (keeps it predictable)
    stop(ser)


def stop(ser: serial.Serial) -> None:
    send_line(ser, "STOP")
    drain_rx(ser, 0.05)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/serial0", help="UART device (Pi default: /dev/serial0)")
    ap.add_argument("--baud", type=int, default=115200, help="Baud rate (must match ESP32 Serial2)")
    ap.add_argument("--fwd", type=float, default=0.45, help="Forward throttle (0..1)")
    ap.add_argument("--back", type=float, default=0.35, help="Reverse throttle magnitude (0..1)")
    ap.add_argument("--turn", type=float, default=0.55, help="Turn magnitude (0..1)")
    ap.add_argument("--fwd_time", type=float, default=0.60, help="Seconds for each forward hop")
    ap.add_argument("--turn_time", type=float, default=0.35, help="Seconds for each turn")
    ap.add_argument("--back_time", type=float, default=0.50, help="Seconds to back up at end")
    args = ap.parse_args()

    try:
        ser = serial.Serial(
            args.port,
            args.baud,
            timeout=0.05,
            write_timeout=0.2,
        )
    except Exception as e:
        print(f"Failed to open {args.port}: {e}", file=sys.stderr)
        return 2

    print(f"Opened {args.port} @ {args.baud}")
    # Let any boot messages / READY line come through
    time.sleep(0.25)
    drain_rx(ser, 0.40)

    try:
        # Safety stop first
        stop(ser)

        # ---- sequence ----
        print("1) forward")
        drive(ser, +args.fwd, 0.0, args.fwd_time)

        print("2) turn right")
        drive(ser, 0.0, +args.turn, args.turn_time)

        print("3) forward")
        drive(ser, +args.fwd, 0.0, args.fwd_time)

        print("4) turn left")
        drive(ser, 0.0, -args.turn, args.turn_time)

        print("5) forward")
        drive(ser, +args.fwd, 0.0, args.fwd_time)

        print("6) back up")
        drive(ser, -args.back, 0.0, args.back_time)

        print("Done.")
        stop(ser)

    except KeyboardInterrupt:
        print("\nCTRL-C: stopping")
        stop(ser)
    finally:
        try:
            stop(ser)
        except Exception:
            pass
        ser.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
