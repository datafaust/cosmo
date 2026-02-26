from typing import Optional, Tuple

BBoxXYWH = Tuple[float, float, float, float]


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class FollowControl:
    __slots__ = (
        "v_max",
        "w_max",
        "center_deadband",
        "bbox_h_target",
        "ema_alpha",
        "_ema_cx",
        "_ema_h",
    )

    def __init__(
        self,
        *,
        v_max: float,
        w_max: float,
        center_deadband: float,
        bbox_h_target: float,
        ema_alpha: float,
    ) -> None:
        self.v_max = max(0.0, float(v_max))
        self.w_max = max(0.0, float(w_max))
        self.center_deadband = _clamp(float(center_deadband), 0.0, 0.9)
        self.bbox_h_target = max(1.0, float(bbox_h_target))
        self.ema_alpha = _clamp(float(ema_alpha), 0.05, 0.95)
        self._ema_cx: Optional[float] = None
        self._ema_h: Optional[float] = None

    def reset(self) -> None:
        self._ema_cx = None
        self._ema_h = None

    def update(self, bbox_xywh: BBoxXYWH, frame_w: int) -> Optional[Tuple[float, float]]:
        if frame_w <= 0:
            return None
        x, y, w, h = bbox_xywh
        if w <= 0.0 or h <= 0.0:
            return None

        cx = x + (0.5 * w)
        ema_alpha = self.ema_alpha

        if self._ema_cx is None:
            self._ema_cx = float(cx)
        else:
            self._ema_cx = (ema_alpha * float(cx)) + ((1.0 - ema_alpha) * self._ema_cx)

        if self._ema_h is None:
            self._ema_h = float(h)
        else:
            self._ema_h = (ema_alpha * float(h)) + ((1.0 - ema_alpha) * self._ema_h)

        half_w = 0.5 * float(frame_w)
        if half_w <= 1.0:
            return None

        offset = (self._ema_cx - half_w) / half_w
        omega = self._omega_from_offset(offset)
        v = self._v_from_height(self._ema_h)
        return v, omega

    def _omega_from_offset(self, offset: float) -> float:
        off = float(offset)
        if off == 0.0:
            return 0.0

        abs_off = abs(off)
        dead = self.center_deadband
        if abs_off <= dead:
            return 0.0

        span = 1.0 - dead
        if span <= 1e-6:
            return 0.0

        scaled = _clamp((abs_off - dead) / span, 0.0, 1.0)
        # Positive offset means target is to the right -> turn right (negative omega).
        sign = -1.0 if off > 0.0 else 1.0
        return sign * self.w_max * scaled

    def _v_from_height(self, height: float) -> float:
        if self.bbox_h_target <= 0.0:
            return 0.0
        err = (self.bbox_h_target - float(height)) / self.bbox_h_target
        return _clamp(err * self.v_max, -self.v_max, self.v_max)
