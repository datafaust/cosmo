#!/usr/bin/env python3
"""
nav_decision_v2.py

V2 navigation decision for a single BGR frame:

- ROI = bottom roi_frac of image
- Split ROI into L/C/R zones
- Floor-likeness: pixels similar to bottom-center "floor patch" in Lab a/b
- Edge penalty: Canny edges in ROI
- open_score = floor_frac - k_edge * edge_frac
- confidence = separation between best and second-best open_score (0..1-ish)

Then apply simple V1 stability rules:
- deadband: if confidence < conf_deadband -> output CENTER (bias 0)
- hysteresis: if switching and confidence < conf_switch -> keep previous
- hold: commit to a choice for hold_s seconds

This module is intentionally stateless except for the small `state` dict you pass in.
"""

import time
import cv2
import numpy as np


LABELS = ["L", "C", "R"]
BIASES = [-1.0, 0.0, 1.0]


def compute_metrics(frame_bgr, cfg):
    """
    Compute raw per-frame metrics (no state machine).
    Returns a dict with everything needed for overlay + logging + decision.
    """
    h, w = frame_bgr.shape[:2]

    roi_frac = float(cfg["roi_frac"])
    roi_frac = max(0.10, min(0.95, roi_frac))
    y0 = int(h * (1.0 - roi_frac))
    y1 = h - 1

    x1 = w // 3
    x2 = (2 * w) // 3

    roi_bgr = frame_bgr[y0:h, 0:w]
    roi_h = roi_bgr.shape[0]

    # Floor patch: bottom-center region (within ROI)
    patch_w_frac = max(0.08, min(0.60, float(cfg["patch_w_frac"])))
    patch_h_frac = max(0.08, min(0.60, float(cfg["patch_h_frac"])))

    patch_w = int(w * patch_w_frac)
    patch_h = int(roi_h * patch_h_frac)

    patch_x0 = (w - patch_w) // 2
    patch_x1 = patch_x0 + patch_w
    patch_y1 = h
    patch_y0 = max(y0, h - patch_h)

    # --- Floor-likeness in Lab a/b space ---
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    patch_bgr = frame_bgr[patch_y0:patch_y1, patch_x0:patch_x1]
    patch_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)

    patch_ab = patch_lab[:, :, 1:3].reshape(-1, 2).astype(np.float32)
    mean_ab = patch_ab.mean(axis=0)  # [a_mean, b_mean]

    roi_ab = roi_lab[:, :, 1:3].astype(np.float32)
    diff = roi_ab - mean_ab

    # avoid sqrt: compare squared distance to thresh^2
    ab_thresh = max(5.0, float(cfg["ab_thresh"]))
    thresh2 = ab_thresh * ab_thresh
    dist2 = diff[:, :, 0] * diff[:, :, 0] + diff[:, :, 1] * diff[:, :, 1]
    floor_mask = (dist2 <= thresh2).astype(np.uint8) * 255

    # --- Edge penalty (Canny) ---
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    edge1 = int(cfg["edge1"])
    edge2 = int(cfg["edge2"])
    edges = cv2.Canny(roi_gray, edge1, edge2)

    # --- Zone fractions ---
    zone_h = roi_h
    L_pixels = zone_h * x1
    C_pixels = zone_h * (x2 - x1)
    R_pixels = zone_h * (w - x2)

    L_floor = int(np.count_nonzero(floor_mask[:, 0:x1]))
    C_floor = int(np.count_nonzero(floor_mask[:, x1:x2]))
    R_floor = int(np.count_nonzero(floor_mask[:, x2:w]))

    L_edges = int(np.count_nonzero(edges[:, 0:x1]))
    C_edges = int(np.count_nonzero(edges[:, x1:x2]))
    R_edges = int(np.count_nonzero(edges[:, x2:w]))

    L_floor_frac = L_floor / max(L_pixels, 1)
    C_floor_frac = C_floor / max(C_pixels, 1)
    R_floor_frac = R_floor / max(R_pixels, 1)

    L_edge_frac = L_edges / max(L_pixels, 1)
    C_edge_frac = C_edges / max(C_pixels, 1)
    R_edge_frac = R_edges / max(R_pixels, 1)

    k_edge = max(0.0, float(cfg["k_edge"]))
    open_L = L_floor_frac - k_edge * L_edge_frac
    open_C = C_floor_frac - k_edge * C_edge_frac
    open_R = R_floor_frac - k_edge * R_edge_frac

    open_scores = [open_L, open_C, open_R]
    raw_best_i = int(np.argmax(open_scores))

    # confidence = normalized separation between best and second-best
    sorted_scores = sorted(open_scores, reverse=True)
    best = sorted_scores[0]
    second = sorted_scores[1]
    raw_conf = (best - second) / max(abs(best), 1e-9)
    raw_conf = max(0.0, min(1.0, raw_conf))

    return {
        # geometry
        "h": h, "w": w, "y0": y0, "y1": y1, "x1": x1, "x2": x2,
        "patch_x0": patch_x0, "patch_x1": patch_x1, "patch_y0": patch_y0, "patch_y1": patch_y1,

        # masks (for optional debug)
        "floor_mask": floor_mask,
        "edges": edges,

        # raw metrics
        "mean_a": float(mean_ab[0]),
        "mean_b": float(mean_ab[1]),
        "floor_L": L_floor_frac, "floor_C": C_floor_frac, "floor_R": R_floor_frac,
        "edge_L": L_edge_frac, "edge_C": C_edge_frac, "edge_R": R_edge_frac,
        "open_L": open_L, "open_C": open_C, "open_R": open_R,
        "raw_best_i": raw_best_i,
        "raw_best": LABELS[raw_best_i],
        "raw_conf": raw_conf,
    }


def decide(metrics, cfg, state, now=None):
    """
    Apply V1 thresholds/deadbands + hold/hysteresis.

    Returns decision dict:
      best_zone, turn_bias, confidence, mode, open_scores...
    Updates `state` in-place.
    """
    if now is None:
        now = time.monotonic()

    conf_deadband = float(cfg["conf_deadband"])   # e.g. 0.05
    conf_switch = float(cfg["conf_switch"])       # e.g. 0.10
    hold_s = float(cfg["hold_s"])                 # e.g. 0.50
    open_min = float(cfg.get("open_min", 0.0))    # optional

    open_scores = [metrics["open_L"], metrics["open_C"], metrics["open_R"]]
    raw_best_i = int(metrics["raw_best_i"])
    raw_conf = float(metrics["raw_conf"])

    # init state defaults
    if "chosen_i" not in state:
        state["chosen_i"] = 1  # center
    if "hold_until" not in state:
        state["hold_until"] = 0.0

    mode = "raw"
    chosen_i = state["chosen_i"]

    # Optional: if everything looks bad, treat as "no corridor"
    if open_min > 0.0 and max(open_scores) < open_min:
        mode = "open_min"
        chosen_i = 1
        out_conf = 0.0
        out_best = "C"
        out_bias = 0.0
        state["chosen_i"] = chosen_i
        state["hold_until"] = 0.0
        return {
            "best_zone": out_best,
            "turn_bias": out_bias,
            "confidence": out_conf,
            "mode": mode,
            "open_L": open_scores[0], "open_C": open_scores[1], "open_R": open_scores[2],
            "raw_best": metrics["raw_best"],
            "raw_conf": raw_conf,
        }

    # Deadband: if confidence is low, don't steer from vision
    if raw_conf < conf_deadband:
        mode = "deadband"
        chosen_i = 1  # center
        state["chosen_i"] = chosen_i
        state["hold_until"] = 0.0
        return {
            "best_zone": "C",
            "turn_bias": 0.0,
            "confidence": raw_conf,
            "mode": mode,
            "open_L": open_scores[0], "open_C": open_scores[1], "open_R": open_scores[2],
            "raw_best": metrics["raw_best"],
            "raw_conf": raw_conf,
        }

    # Hold: commit briefly to reduce thrash
    if now < float(state["hold_until"]):
        mode = "hold"
        out_best = LABELS[chosen_i]
        return {
            "best_zone": out_best,
            "turn_bias": BIASES[chosen_i],
            "confidence": raw_conf,
            "mode": mode,
            "open_L": open_scores[0], "open_C": open_scores[1], "open_R": open_scores[2],
            "raw_best": metrics["raw_best"],
            "raw_conf": raw_conf,
        }

    # Hysteresis: switching directions requires stronger confidence
    if raw_best_i != chosen_i and raw_conf < conf_switch:
        mode = "hysteresis"
        state["hold_until"] = now + hold_s
        out_best = LABELS[chosen_i]
        return {
            "best_zone": out_best,
            "turn_bias": BIASES[chosen_i],
            "confidence": raw_conf,
            "mode": mode,
            "open_L": open_scores[0], "open_C": open_scores[1], "open_R": open_scores[2],
            "raw_best": metrics["raw_best"],
            "raw_conf": raw_conf,
        }

    # Accept raw choice
    mode = "choose"
    chosen_i = raw_best_i
    state["chosen_i"] = chosen_i
    state["hold_until"] = now + hold_s

    return {
        "best_zone": LABELS[chosen_i],
        "turn_bias": BIASES[chosen_i],
        "confidence": raw_conf,
        "mode": mode,
        "open_L": open_scores[0], "open_C": open_scores[1], "open_R": open_scores[2],
        "raw_best": metrics["raw_best"],
        "raw_conf": raw_conf,
    }
