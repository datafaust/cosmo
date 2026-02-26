from __future__ import annotations

from typing import Optional, Tuple

import cv2

BBoxXYWH = Tuple[float, float, float, float]


class OpenCvBboxTracker:
    def __init__(self, kind: str = "KCF") -> None:
        self.kind = (kind or "KCF").upper()
        self._tracker = None

    def init(self, frame, bbox_xywh: BBoxXYWH) -> bool:
        self._tracker = _create_tracker(self.kind)
        return bool(self._tracker.init(frame, bbox_xywh))

    def update(self, frame) -> Tuple[bool, Optional[BBoxXYWH], Optional[float]]:
        if self._tracker is None:
            return False, None, None
        ok, bbox = self._tracker.update(frame)
        quality = _get_tracker_quality(self._tracker)
        return bool(ok), (bbox if ok else None), quality


def _get_tracker_quality(tracker) -> Optional[float]:
    # Some OpenCV builds expose getTrackingScore (CSRT). If unavailable, return None.
    try:
        if hasattr(tracker, "getTrackingScore"):
            return float(tracker.getTrackingScore())
    except Exception:
        return None
    return None


def _create_tracker(kind: str):
    kind = (kind or "KCF").upper()
    legacy = getattr(cv2, "legacy", None)

    def _legacy(name: str):
        return legacy and hasattr(legacy, name)

    def _root(name: str):
        return hasattr(cv2, name)

    if kind == "KCF":
        if _legacy("TrackerKCF_create"):
            return legacy.TrackerKCF_create()
        if _root("TrackerKCF_create"):
            return cv2.TrackerKCF_create()
    elif kind == "CSRT":
        if _legacy("TrackerCSRT_create"):
            return legacy.TrackerCSRT_create()
        if _root("TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
    elif kind == "MOSSE":
        if _legacy("TrackerMOSSE_create"):
            return legacy.TrackerMOSSE_create()
        if _root("TrackerMOSSE_create"):
            return cv2.TrackerMOSSE_create()

    raise ValueError(f"Unsupported tracker kind or unavailable in this OpenCV build: {kind}")
