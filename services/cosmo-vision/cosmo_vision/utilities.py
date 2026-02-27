from time import monotonic, sleep
from threading import Lock
import cv2
from typing import Optional, Tuple
import numpy as np
import os

# pacer for detection loop - returns true when it's time to do detection based on the target hz
class Pacer:
    """
    A simple fixed-rate pacer.
    - Maintains internal next_t (persistent across calls)
    - Sleeps until next tick
    - If late, skips missed ticks to stay on cadence
    - Can wake early if stop is set (optional)
    """
    def __init__(self, period_s: float, start_t = None):
        self.period_s = float(period_s)
        self.next_t = monotonic() if start_t is None else float(start_t)

    def wait(self, stop = None) -> bool:
        """
        Blocks until it's time for the next tick.
        Returns True when it's time to run detection.
        Returns False if stop was set while waiting.
        """
        while True:
            now = monotonic()
            dt = self.next_t - now

            # Too early -> wait
            if dt > 0:
                if stop is None:
                    sleep(dt)
                else:
                    # Event.wait(dt) returns True if stop was set during wait
                    if stop.wait(dt):
                        return False
                continue

            # We're at/after next_t. If very late, skip missed periods.
            lag = now - self.next_t
            if lag >= self.period_s:
                missed = int(lag // self.period_s)
                self.next_t += missed * self.period_s

            # Schedule the next tick (one period ahead)
            self.next_t += self.period_s
            return True


def env_str(key: str, default: str) -> str:
    v = os.getenv(key, "")
    return v if v != "" else default


def env_int(key: str, default: int) -> int:
    v = os.getenv(key, "")
    try:
        return int(v) if v != "" else default
    except Exception:
        return default


def env_float(key: str, default: float) -> float:
    v = os.getenv(key, "")
    try:
        return float(v) if v != "" else default
    except Exception:
        return default


def env_bool(key: str, default: bool = False) -> bool:
    v = os.getenv(key, "")
    if v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


class PerfCounters:
    __slots__ = ("_lock", "_counts")

    def __init__(self) -> None:
        self._lock = Lock()
        self._counts = {}

    def inc(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._counts[key] = int(self._counts.get(key, 0)) + int(n)

    def add(self, key: str, value: float) -> None:
        with self._lock:
            self._counts[key] = float(self._counts.get(key, 0.0)) + float(value)

    def snapshot_and_reset(self) -> dict:
        with self._lock:
            snap = dict(self._counts)
            self._counts.clear()
            return snap

BBox = Tuple[float, float, float, float]


def bbox_area(b: BBox) -> float:
    x1, y1, x2, y2 = b
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = bbox_area(a) + bbox_area(b) - inter
    return (inter / union) if union > 0 else 0.0



# encode np array to jpeg for remote payload
def encode_jpeg(frame_bgr: np.ndarray, quality: int = 80) -> Optional[bytes]:
    if frame_bgr is None:
        return None
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return buf.tobytes() if ok else None

# FOR NOW: ADDED add_border, if true to draw_labels to make text more readable on varied backgrounds.
# Trickles to overlay_jpeg, potentially elevate to overlay_jpeg for better control
# for now not needed so set to false, but can enable if we find text is hard to read in some cases
def draw_labels(frame, frame_dets, add_border=False, show_score=False):
    frame_h, frame_w = frame.shape[:2]
    for det in frame_dets:
        x1, y1, x2, y2 = det.box.x1, det.box.y1, det.box.x2, det.box.y2

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Text settings
        text = str(det.label)
        if show_score and det.score is not None:
            try:
                text = "{} {:.2f}".format(text, float(det.score))
            except (TypeError, ValueError):
                pass
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        text_thickness = 2

        # Anchor point for text (right side of bbox, avoid clipping)
        text_size = cv2.getTextSize(text, font, font_scale, text_thickness)[0]
        text_w, text_h = text_size
        pad = 6
        org_x = x2 + pad
        if org_x + text_w > frame_w:
            org_x = max(0, frame_w - text_w - pad)
        org_y = max(y1 + text_h, text_h + pad)
        org = (org_x, org_y)

        if add_border:
            # 1) Border / outline (black, thicker)
            cv2.putText(
                frame,
                text,
                org,
                font,
                font_scale,
                (0, 0, 0),                 # black
                text_thickness + 3,         # thicker for outline
                cv2.LINE_AA,
            )

            # 2) Foreground text (white)
            cv2.putText(
                frame,
                text,
                org,
                font,
                font_scale,
                (255, 255, 255),           # white
                text_thickness,
                cv2.LINE_AA,
            )
        else:
            # No border: draw once
            cv2.putText(
                frame,
                text,
                org,
                font,
                font_scale,
                (255, 255, 255),
                text_thickness,
                cv2.LINE_AA,
            )

    return frame


def overlay_jpeg(jpg_bytes: bytes, frame_dets, *, quality: int) -> Optional[bytes]:
    if not jpg_bytes or not frame_dets:
        return None
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    draw_labels(frame, frame_dets)
    return encode_jpeg(frame, quality=quality)


def overlay_hud_lines(jpg_bytes: bytes, lines, *, quality: int) -> Optional[bytes]:
    if not jpg_bytes or not lines:
        return None
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    pad = 4
    line_gap = 2
    x0, y0 = 10, 10

    sizes = [cv2.getTextSize(str(line), font, font_scale, thickness)[0] for line in lines]
    if not sizes:
        return None

    max_w = max(w for w, _ in sizes)
    total_h = sum(h for _, h in sizes) + line_gap * (len(sizes) - 1)
    box_w = max_w + 2 * pad
    box_h = total_h + 2 * pad

    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)

    y = y0 + pad + sizes[0][1]
    for line, (_, h) in zip(lines, sizes):
        cv2.putText(frame, str(line), (x0 + pad, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += h + line_gap

    return encode_jpeg(frame, quality=quality)
