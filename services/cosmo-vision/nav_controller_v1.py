#!/usr/bin/env python3
"""
nav_controller_v1.py

Phase 1 control policy:
- ESP32 owns sonar braking (hard safety).
- Pi uses vision metrics to decide:
  - forward creep (even if confidence is low)
  - turning only when confidence is decent
  - if vision says "blocked" for a short streak => escape: back + turn + resume

This intentionally keeps reverse short & gentle (no rear sensor).
"""

import time


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class NavControllerV1:
    MODE_DRIVE = "drive"
    MODE_ESC_BACK = "escape_back"
    MODE_ESC_TURN = "escape_turn"

    def __init__(
        self,
        base_fwd=0.14,
        turn_gain=0.60,
        conf_turn_min=0.10,     # below this, keep turn=0 (still can move forward)
        forward_open_min=0.20,  # must be >= open_min-ish to allow forward
        blocked_streak_n=3,     # how many decision frames of blocked before escape

        escape_enable=True,
        escape_back_t=-0.16,
        escape_back_s=0.35,
        escape_turn=0.55,       # magnitude
        escape_turn_s=0.45,
        escape_turn_dir="auto", # "auto" or "left"/"right"
    ):
        self.base_fwd = float(base_fwd)
        self.turn_gain = float(turn_gain)
        self.conf_turn_min = float(conf_turn_min)
        self.forward_open_min = float(forward_open_min)
        self.blocked_streak_n = int(blocked_streak_n)

        self.escape_enable = bool(escape_enable)
        self.escape_back_t = float(escape_back_t)
        self.escape_back_s = float(escape_back_s)
        self.escape_turn = float(escape_turn)
        self.escape_turn_s = float(escape_turn_s)
        self.escape_turn_dir = str(escape_turn_dir)

        self.mode = self.MODE_DRIVE
        self._blocked_streak = 0

        self._escape_until = 0.0
        self._escape_dir = +1.0  # +1 right, -1 left

        # last commanded
        self.cmd_t = 0.0
        self.cmd_r = 0.0
        self.reason = ""

    def _now(self):
        return time.monotonic()

    def update(self, metrics):
        """
        Call every frame (or often). metrics can be None (no new decision).
        Returns (t, r, info_dict)
        """
        now = self._now()

        # --- if in escape, continue timed sequence regardless of new metrics ---
        if self.mode == self.MODE_ESC_BACK:
            if now >= self._escape_until:
                # transition to turn
                self.mode = self.MODE_ESC_TURN
                self._escape_until = now + self.escape_turn_s

            self.cmd_t = self.escape_back_t
            self.cmd_r = 0.0
            self.reason = "blocked_escape_back"
            return self.cmd_t, self.cmd_r, self._info(metrics)

        if self.mode == self.MODE_ESC_TURN:
            if now >= self._escape_until:
                self.mode = self.MODE_DRIVE
                self._blocked_streak = 0

            self.cmd_t = 0.0
            self.cmd_r = float(self._escape_dir) * float(self.escape_turn)
            self.reason = "blocked_escape_turn"
            return self.cmd_t, self.cmd_r, self._info(metrics)

        # --- MODE_DRIVE ---
        if metrics is None:
            # no decision yet: safe idle
            self.cmd_t = 0.0
            self.cmd_r = 0.0
            self.reason = "no_metrics"
            return self.cmd_t, self.cmd_r, self._info(metrics)

        status = metrics.get("status", "ok")
        best_open = float(metrics.get("best_open", -1.0))
        conf = float(metrics.get("confidence", 0.0))
        turn_bias = float(metrics.get("turn_bias", 0.0))
        best_zone = metrics.get("best_zone", "C")

        # blocked tracking
        if status != "ok":
            self._blocked_streak += 1
        else:
            self._blocked_streak = 0

        # trigger escape if consistently blocked
        if self.escape_enable and self._blocked_streak >= self.blocked_streak_n:
            self._blocked_streak = 0
            self.mode = self.MODE_ESC_BACK
            self._escape_until = now + self.escape_back_s

            if self.escape_turn_dir in ("left", "right"):
                self._escape_dir = -1.0 if self.escape_turn_dir == "left" else +1.0
            else:
                # auto: turn away from chosen best zone if it exists,
                # else just alternate
                if best_zone == "L":
                    self._escape_dir = +1.0
                elif best_zone == "R":
                    self._escape_dir = -1.0
                else:
                    self._escape_dir = +1.0 if self._escape_dir < 0 else -1.0

            self.cmd_t = self.escape_back_t
            self.cmd_r = 0.0
            self.reason = "enter_escape"
            return self.cmd_t, self.cmd_r, self._info(metrics)

        # forward decision: use absolute openness, not confidence
        if status == "ok" and best_open >= self.forward_open_min:
            t = self.base_fwd
        else:
            t = 0.0

        # turning: only if confidence is decent; otherwise go straight
        if conf >= self.conf_turn_min and t > 0.0:
            r = clamp(self.turn_gain * turn_bias, -1.0, 1.0)
            self.reason = "drive_turn"
        else:
            r = 0.0
            self.reason = "drive_straight" if t > 0 else "stop_low_open_or_blocked"

        self.cmd_t = float(t)
        self.cmd_r = float(r)
        return self.cmd_t, self.cmd_r, self._info(metrics)

    def _info(self, metrics):
        return {
            "mode": self.mode,
            "reason": self.reason,
            "blocked_streak": int(self._blocked_streak),
            "escape_dir": float(self._escape_dir),
            "cmd_t": float(self.cmd_t),
            "cmd_r": float(self.cmd_r),
        }
