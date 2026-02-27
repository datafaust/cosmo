from typing import Optional, Tuple, Dict

BBoxXYWH = Tuple[float, float, float, float]


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _ema(prev: Optional[float], new: float, alpha: float) -> float:
    if prev is None:
        return new
    return (alpha * new) + ((1.0 - alpha) * prev)


class FollowControl:
    def __init__(
        self,
        *,
        w_max: float,
        v_max: float,
        center_deadband: float,
        bbox_h_target: float,
        ema_alpha: float = 0.25,
    ) -> None:
        self._w_max = float(w_max)
        self._v_max = float(v_max)
        self._center_deadband = max(0.0, float(center_deadband))
        self._bbox_h_target = max(0.01, float(bbox_h_target))
        self._ema_alpha = float(ema_alpha)
        self._x_err_f: Optional[float] = None
        self._h_norm_f: Optional[float] = None

    def reset(self) -> None:
        self._x_err_f = None
        self._h_norm_f = None

    def update(
        self,
        bbox_xywh: BBoxXYWH,
        *,
        frame_w: int,
        frame_h: int,
    ) -> Optional[Tuple[float, float, Dict[str, float]]]:
        if frame_w <= 0 or frame_h <= 0:
            return None
        x, y, w, h = bbox_xywh
        if w <= 1.0 or h <= 1.0:
            return None

        cx = x + (w * 0.5)
        x_err = (cx - (0.5 * frame_w)) / (0.5 * frame_w)
        x_err = _clamp(x_err, -1.0, 1.0)
        if abs(x_err) < self._center_deadband:
            x_err = 0.0

        h_norm = h / float(frame_h)
        if h_norm < 0.0:
            h_norm = 0.0

        x_err_f = _ema(self._x_err_f, x_err, self._ema_alpha)
        h_norm_f = _ema(self._h_norm_f, h_norm, self._ema_alpha)
        self._x_err_f = x_err_f
        self._h_norm_f = h_norm_f

        omega = _clamp(-x_err_f * self._w_max, -self._w_max, self._w_max)
        h_err = self._bbox_h_target - h_norm_f
        v = _clamp(h_err * self._v_max, -self._v_max, self._v_max)

        debug = {
            "x_err": float(x_err),
            "x_err_f": float(x_err_f),
            "h_norm": float(h_norm),
            "h_norm_f": float(h_norm_f),
        }
        return float(v), float(omega), debug
