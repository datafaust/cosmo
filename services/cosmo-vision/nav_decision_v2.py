#!/usr/bin/env python3
"""
nav_decision_v2.py

V1 vision navigation decision:
- ROI = bottom roi_frac of frame
- Split ROI into L/C/R zones
- Floor-likeness: pixels close to a "floor patch" sample in Lab a/b space
- Edge penalty: Canny edge density in ROI
- Fuse: open_score = floor_frac - k_edge * edge_frac

Adds a tiny hysteresis/hold to reduce thrash.

Exports:
  - NavDecisionV2: analyze(frame_bgr) -> dict with best_zone, turn_bias, confidence, metrics
"""

import time
import cv2
import numpy as np


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class NavHold:
    """Tiny state machine: hold a chosen zone for hold_ms unless switching is clearly better."""
    def __init__(self, hold_ms=450, switch_margin=0.03, conf_switch=0.06, conf_drop=0.02):
        self.hold_ms = int(hold_ms)
        self.switch_margin = float(switch_margin)
        self.conf_switch = float(conf_switch)
        self.conf_drop = float(conf_drop)

        self.held_zone = None
        self.hold_until_ms = 0

    def update(self, now_ms, proposed_zone, scores, confidence):
        # If confidence collapses, allow immediate re-eval (no holding)
        if confidence < self.conf_drop:
            self.held_zone = None
            self.hold_until_ms = 0
            return proposed_zone, False  # not held

        # Initialize hold if none
        if self.held_zone is None:
            self.held_zone = proposed_zone
            self.hold_until_ms = now_ms + self.hold_ms
            return self.held_zone, True

        # Still holding: only switch if it's clearly better
        if now_ms < self.hold_until_ms and proposed_zone != self.held_zone:
            if confidence >= self.conf_switch:
                held_idx = {"L": 0, "C": 1, "R": 2}[self.held_zone]
                prop_idx = {"L": 0, "C": 1, "R": 2}[proposed_zone]
                if scores[prop_idx] >= scores[held_idx] + self.switch_margin:
                    self.held_zone = proposed_zone
                    self.hold_until_ms = now_ms + self.hold_ms
            return self.held_zone, True

        # Hold expired: accept proposed and start a new hold window
        self.held_zone = proposed_zone
        self.hold_until_ms = now_ms + self.hold_ms
        return self.held_zone, True


class NavDecisionV2:
    def __init__(
        self,
        roi_frac=0.55,
        patch_w_frac=0.22,
        patch_h_frac=0.22,
        ab_thresh=18.0,
        edge1=80,
        edge2=160,
        k_edge=0.55,          # bump this up to penalize chair legs / thin edges more
        open_min=0.20,        # if best open_score < this, treat as "blocked/low confidence"
        bias_mode="discrete", # "discrete" or "continuous"
        hold=None
    ):
        self.roi_frac = float(roi_frac)
        self.patch_w_frac = float(patch_w_frac)
        self.patch_h_frac = float(patch_h_frac)
        self.ab_thresh = float(ab_thresh)
        self.edge1 = int(edge1)
        self.edge2 = int(edge2)
        self.k_edge = float(k_edge)
        self.open_min = float(open_min)
        self.bias_mode = bias_mode
        self.hold = hold if hold is not None else NavHold()

        self._frame_id = 0

    def _roi_params(self, h, w):
        roi_frac = clamp(self.roi_frac, 0.10, 0.95)
        y0 = int(h * (1.0 - roi_frac))
        y1 = h - 1
        x1 = w // 3
        x2 = (2 * w) // 3
        return y0, y1, x1, x2

    def _patch_rect(self, h, w, y0):
        roi_h = h - y0
        pw = int(w * clamp(self.patch_w_frac, 0.08, 0.60))
        ph = int(roi_h * clamp(self.patch_h_frac, 0.08, 0.60))

        px0 = (w - pw) // 2
        px1 = px0 + pw
        py1 = h
        py0 = max(y0, h - ph)
        return px0, py0, pw, ph

    def _zone_fracs(self, mask_0_255, x1, x2, w):
        # mask is ROI-sized; pixels are 0/255
        roi_h = mask_0_255.shape[0]
        L_pixels = roi_h * x1
        C_pixels = roi_h * (x2 - x1)
        R_pixels = roi_h * (w - x2)

        L = int(np.count_nonzero(mask_0_255[:, 0:x1])) / max(1, L_pixels)
        C = int(np.count_nonzero(mask_0_255[:, x1:x2])) / max(1, C_pixels)
        R = int(np.count_nonzero(mask_0_255[:, x2:w])) / max(1, R_pixels)
        return L, C, R

    def analyze(self, frame_bgr):
        """
        Returns dict with:
          best_zone, turn_bias, confidence,
          floor_fracs, edge_fracs, open_scores,
          roi/patch geometry, held_zone, hold_remaining_ms, status, frame_id
        """
        now_ms = int(time.time() * 1000)
        self._frame_id += 1

        h, w = frame_bgr.shape[:2]
        y0, y1, x1, x2 = self._roi_params(h, w)
        px0, py0, pw, ph = self._patch_rect(h, w, y0)

        roi_bgr = frame_bgr[y0:h, 0:w]

        # ---- Floor likeness (Lab a/b) ----
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
        patch_bgr = frame_bgr[py0:py0 + ph, px0:px0 + pw]
        patch_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)

        patch_ab = patch_lab[:, :, 1:3].reshape(-1, 2).astype(np.float32)
        mean_ab = patch_ab.mean(axis=0)

        roi_ab = roi_lab[:, :, 1:3].astype(np.float32)
        diff = roi_ab - mean_ab
        dist = np.sqrt(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2)

        ab_thresh = max(5.0, float(self.ab_thresh))
        floor_mask = (dist <= ab_thresh).astype(np.uint8) * 255

        floor_L, floor_C, floor_R = self._zone_fracs(floor_mask, x1, x2, w)

        # ---- Edge penalty ----
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(roi_gray, self.edge1, self.edge2)
        edge_L, edge_C, edge_R = self._zone_fracs(edges, x1, x2, w)

        # ---- Fuse ----
        k = max(0.0, float(self.k_edge))
        open_L = floor_L - k * edge_L
        open_C = floor_C - k * edge_C
        open_R = floor_R - k * edge_R

        open_scores = [open_L, open_C, open_R]
        labels = ["L", "C", "R"]
        best_i = int(np.argmax(open_scores))
        proposed_zone = labels[best_i]

        # Confidence = separation between best and runner-up (clamped)
        s = sorted(open_scores, reverse=True)
        best = s[0]
        second = s[1]
        confidence = (best - second) / max(abs(best), 1e-6)
        confidence = clamp(confidence, 0.0, 1.0)

        status = "ok"
        if best < self.open_min:
            # Usually means: floor-likeness is weak everywhere (camera blocked / weird scene)
            status = "blocked"
            confidence = 0.0

        chosen_zone, held = self.hold.update(now_ms, proposed_zone, open_scores, confidence)

        # Bias
        if self.bias_mode == "continuous":
            # gentle continuous bias using L vs R score difference
            denom = max(1e-6, abs(open_L) + abs(open_R))
            turn_bias = clamp((open_R - open_L) / denom, -1.0, 1.0)
        else:
            turn_bias = {"L": -1.0, "C": 0.0, "R": 1.0}[chosen_zone]

        hold_remaining_ms = max(0, self.hold.hold_until_ms - now_ms) if held else 0

        return {
            "frame_id": self._frame_id,
            "best_zone": chosen_zone,
            "proposed_zone": proposed_zone,
            "turn_bias": float(turn_bias),
            "confidence": float(confidence),
            "status": status,

            "floor_L": float(floor_L),
            "floor_C": float(floor_C),
            "floor_R": float(floor_R),

            "edge_L": float(edge_L),
            "edge_C": float(edge_C),
            "edge_R": float(edge_R),

            "open_L": float(open_L),
            "open_C": float(open_C),
            "open_R": float(open_R),

            "roi_y0": int(y0),
            "roi_frac": float(self.roi_frac),
            "x1": int(x1),
            "x2": int(x2),

            "patch_x0": int(px0),
            "patch_y0": int(py0),
            "patch_w": int(pw),
            "patch_h": int(ph),
            "patch_w_frac": float(self.patch_w_frac),
            "patch_h_frac": float(self.patch_h_frac),

            "ab_thresh": float(self.ab_thresh),
            "edge1": int(self.edge1),
            "edge2": int(self.edge2),
            "k_edge": float(self.k_edge),
            "open_min": float(self.open_min),

            "held_zone": self.hold.held_zone if self.hold.held_zone else "",
            "hold_remaining_ms": int(hold_remaining_ms),
        }
