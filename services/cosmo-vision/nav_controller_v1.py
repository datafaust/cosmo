#!/usr/bin/env python3
"""
nav_controller_v1.py

Phase 1 control policy:
- ESP32 owns sonar braking (hard safety).
- Pi uses vision metrics to decide:
  - forward creep (even if confidence is low)
  - turning only when confidence is decent
  - if *vision* says "blocked" for a short streak => escape: back + turn + resume
  - if *sonar* indicates we are braking while trying to move forward => escape: back + turn + resume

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
        blocked_streak_n=3,     # how many decision frames of blocked before escape (vision)

        escape_enable=True,
        escape_back_t=-0.16,
        escape_back_s=0.35,
        escape_turn=0.55,       # magnitude
        escape_turn_s=0.45,
        escape_turn_dir="auto", # "auto" or "left"/"right"

        # --- NEW: sonar-triggered escape (minimal) ---
        sonar_escape_enable=False,
        sonar_debounce_ms=250,   # how long sonar brake must persist while we request forward
        sonar_cooldown_ms=900,   # after an escape, ignore sonar triggers briefly
        sonar_stale_ms=700,      # ignore sonar telemetry older than this (UART hiccup)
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

        self.sonar_escape_enable = bool(sonar_escape_enable)
        self.sonar_debounce_s = max(0.0, float(sonar_debounce_ms) / 1000.0)
        self.sonar_cooldown_s = max(0.0, float(sonar_cooldown_ms) / 1000.0)
        self.sonar_stale_s = max(0.0, float(sonar_stale_ms) / 1000.0)

        self.mode = self.MODE_DRIVE
        self._blocked_streak = 0

        self._escape_until = 0.0
        self._escape_dir = +1.0  # +1 right, -1 left

        # --- NEW sonar bookkeeping ---
        self._sonar_block_since = None
        self._sonar_cooldown_until = 0.0

        # last commanded
        self.cmd_t = 0.0
        self.cmd_r = 0.0
        self.reason = ""

    def _now(self):
        return time.monotonic()

    def _enter_escape(self, now, preferred_dir=None):
        """Enter escape sequence (back then turn). preferred_dir: -1.0 or +1.0 or None."""
        self.mode = self.MODE_ESC_BACK
        self._escape_until = now + self.escape_back_s
        if preferred_dir in (-1.0, +1.0):
            self._escape_dir = float(preferred_dir)
        self._sonar_block_since = None
        self._sonar_cooldown_until = now + self.sonar_cooldown_s

    def _pick_escape_dir(self, best_zone):
        """Choose escape turn direction based on config + best_zone (from vision)."""
        if self.escape_turn_dir in ("left", "right"):
            return -1.0 if self.escape_turn_dir == "left" else +1.0

        # auto: turn away from chosen best zone if it exists,
        # else just alternate
        if best_zone == "L":
            return +1.0
        if best_zone == "R":
            return -1.0
        # alternate
        return +1.0 if self._escape_dir < 0 else -1.0

    def update(self, metrics, sonar=None):
        """
        Call every frame (or often). metrics can be None (no new decision).
        sonar: optional dict from UART telemetry, expected keys:
          - "brake": bool
          - "cm": float
          - "age_s": float (optional)
        Returns (t, r, info_dict)
        """
        now = self._now()

        # --- if in escape, continue timed sequence regardless of new metrics ---
        if self.mode == self.MODE_ESC_BACK:
            if now >= self._escape_until:
                self.mode = self.MODE_ESC_TURN
                self._escape_until = now + self.escape_turn_s

            self.cmd_t = self.escape_back_t
            self.cmd_r = 0.0
            self.reason = "escape_back"
            return self.cmd_t, self.cmd_r, self._info(metrics, sonar)

        if self.mode == self.MODE_ESC_TURN:
            if now >= self._escape_until:
                self.mode = self.MODE_DRIVE
                self._blocked_streak = 0

            self.cmd_t = 0.0
            self.cmd_r = float(self._escape_dir) * float(self.escape_turn)
            self.reason = "escape_turn"
            return self.cmd_t, self.cmd_r, self._info(metrics, sonar)

        # --- MODE_DRIVE ---
        if metrics is None:
            self.cmd_t = 0.0
            self.cmd_r = 0.0
            self.reason = "no_metrics"
            return self.cmd_t, self.cmd_r, self._info(metrics, sonar)

        status = metrics.get("status", "ok")
        best_open = float(metrics.get("best_open", -1.0))
        conf = float(metrics.get("confidence", 0.0))
        turn_bias = float(metrics.get("turn_bias", 0.0))
        best_zone = metrics.get("best_zone", "C")

        # vision blocked tracking
        if status != "ok":
            self._blocked_streak += 1
        else:
            self._blocked_streak = 0

        # Decide desired forward/turn first (vision-driven)
        if status == "ok" and best_open >= self.forward_open_min:
            t = self.base_fwd
        else:
            t = 0.0

        if conf >= self.conf_turn_min and t > 0.0:
            r = clamp(self.turn_gain * turn_bias, -1.0, 1.0)
            reason_drive = "drive_turn"
        else:
            r = 0.0
            reason_drive = "drive_straight" if t > 0 else "stop_low_open_or_blocked"

        # Trigger escape: vision (existing behavior)
        if self.escape_enable and self._blocked_streak >= self.blocked_streak_n:
            self._blocked_streak = 0
            self._enter_escape(now, preferred_dir=self._pick_escape_dir(best_zone))
            self.cmd_t = self.escape_back_t
            self.cmd_r = 0.0
            self.reason = "enter_escape_vision"
            return self.cmd_t, self.cmd_r, self._info(metrics, sonar)

        # Trigger escape: sonar brake while we are asking to move forward (NEW)
        if self.escape_enable and self.sonar_escape_enable and t > 0.05 and now >= self._sonar_cooldown_until:
            sonar_brake = False
            sonar_age_s = None
            if isinstance(sonar, dict):
                sonar_brake = bool(sonar.get("brake", False))
                sonar_age_s = sonar.get("age_s", None)

            # Ignore stale telemetry
            if sonar_age_s is not None and float(sonar_age_s) > self.sonar_stale_s:
                sonar_brake = False

            if sonar_brake:
                if self._sonar_block_since is None:
                    self._sonar_block_since = now
                elif (now - self._sonar_block_since) >= self.sonar_debounce_s:
                    self._enter_escape(now, preferred_dir=self._pick_escape_dir(best_zone))
                    self.cmd_t = self.escape_back_t
                    self.cmd_r = 0.0
                    self.reason = "enter_escape_sonar"
                    return self.cmd_t, self.cmd_r, self._info(metrics, sonar)
            else:
                self._sonar_block_since = None

        # Normal drive outputs
        self.cmd_t = float(t)
        self.cmd_r = float(r)
        self.reason = reason_drive
        return self.cmd_t, self.cmd_r, self._info(metrics, sonar)

    def _info(self, metrics, sonar):
        s_brake = False
        s_cm = None
        s_age_ms = None
        if isinstance(sonar, dict):
            s_brake = bool(sonar.get("brake", False))
            s_cm = sonar.get("cm", None)
            age_s = sonar.get("age_s", None)
            if age_s is not None:
                s_age_ms = int(float(age_s) * 1000)

        return {
            "mode": self.mode,
            "reason": self.reason,
            "blocked_streak": int(self._blocked_streak),
            "escape_dir": float(self._escape_dir),
            "cmd_t": float(self.cmd_t),
            "cmd_r": float(self.cmd_r),

            # Optional for overlay/logging
            "sonar_brake": bool(s_brake),
            "sonar_cm": None if s_cm is None else float(s_cm),
            "sonar_age_ms": None if s_age_ms is None else int(s_age_ms),
        }
