#OG CODE object_detect_client.py
#!/usr/bin/env python3
"""
object_detect_client.py

Lightweight Pi -> Server object detection client:
- single-slot frame queue (keeps newest only)
- background worker thread that POSTs /object/detect
- enabled/disabled toggle (e.g. driven by MQTT "search mode")
- latest detections state (dets + timestamp)
"""

import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import requests


SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


class LatestFrameQueue:
    """Single-slot queue that keeps only the most recent (frame_i, jpg_bytes)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._evt = threading.Event()
        self._latest: Optional[Tuple[int, bytes]] = None

    def put(self, frame_i: int, jpg: bytes) -> None:
        with self._lock:
            self._latest = (int(frame_i), jpg)
            self._evt.set()

    def get_latest(self, timeout: float) -> Optional[Tuple[int, bytes]]:
        if not self._evt.wait(timeout=timeout):
            return None
        with self._lock:
            item = self._latest
            self._latest = None
            self._evt.clear()
            return item


class DetectionState:
    def __init__(self):
        self._lock = threading.Lock()
        self._dets: List[Dict[str, Any]] = []
        self._ts = 0.0

    def update(self, dets: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._dets = dets
            self._ts = time.time()

    def clear(self) -> None:
        self.update([])

    def get(self) -> Tuple[List[Dict[str, Any]], float]:
        with self._lock:
            return list(self._dets), float(self._ts)


class ObjectDetectClient:
    """
    Background object detection client.

    Call submit_frame(frame_i, jpg) each loop.
    Toggle via set_enabled(True/False).
    Read latest via get_latest().
    """

    def __init__(
        self,
        *,
        server_url: str,
        detect_path: str = "/object/detect",
        threshold: float = 0.45,
        max_results: int = 3,
        timeout_s: float = 2.0,
        detect_every_n: int = 12,
        stale_s: float = 1.5,
    ):
        self.server_url = (server_url or "").rstrip("/")
        self.detect_path = detect_path if detect_path.startswith("/") else ("/" + detect_path)
        self.url = self.server_url + self.detect_path

        self.threshold = float(threshold)
        self.max_results = int(max_results)
        self.timeout_s = float(timeout_s)
        self.detect_every_n = max(1, int(detect_every_n))
        self.stale_s = float(stale_s)

        self._frame_q = LatestFrameQueue()
        self._state = DetectionState()

        self._enabled = threading.Event()
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

        self._sess = requests.Session()
        self._sess.headers.update({"Connection": "keep-alive"})

        # cadence based on actual frame index (stable even when queue drops)
        self._last_sent_frame_i = -10_000_000

    def start(self) -> None:
        if self._t and self._t.is_alive():
            return
        self._stop.clear()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join(timeout=1.0)
        try:
            self._sess.close()
        except Exception:
            pass

    def set_enabled(self, enabled: bool) -> None:
        if enabled:
            self._enabled.set()
        else:
            self._enabled.clear()
            self._state.clear()

    def enabled(self) -> bool:
        return self._enabled.is_set()

    def submit_frame(self, frame_i: int, jpg: bytes) -> None:
        # no decode; just ship bytes to server
        if not jpg:
            return
        self._frame_q.put(frame_i, jpg)

    def get_latest(self) -> Tuple[List[Dict[str, Any]], float]:
        return self._state.get()

    def is_fresh(self, ts: float, now: Optional[float] = None) -> bool:
        if not ts:
            return False
        n = now if now is not None else time.time()
        return (n - ts) <= self.stale_s

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._enabled.is_set():
                self._stop.wait(0.15)
                continue

            item = self._frame_q.get_latest(timeout=0.25)
            if item is None:
                continue

            frame_i, jpg = item

            # cadence gate
            if (frame_i - self._last_sent_frame_i) < self.detect_every_n:
                continue
            self._last_sent_frame_i = frame_i

            try:
                files = {"image": ("frame.jpg", jpg, "image/jpeg")}
                data = {"threshold": str(self.threshold), "max_results": str(self.max_results)}
                r = self._sess.post(self.url, files=files, data=data, timeout=self.timeout_s)
                if r.status_code != 200:
                    self._state.clear()
                    continue

                dets = r.json()
                if not isinstance(dets, list):
                    dets = []
                self._state.update(dets)
            except Exception:
                self._state.clear()
                continue


def det_signature(dets: List[Dict[str, Any]]) -> Tuple:
    """
    Tiny stable signature for "did it change?"
    (label, rounded score, bbox) for each detection.
    """
    out = []
    for d in dets or []:
        try:
            label = str(d.get("label", "")).lower()
            score = round(float(d.get("score", 0.0)), 2)
            bb = d.get("bbox_xyxy", [0, 0, 0, 0])
            bb = tuple(int(x) for x in bb)
            out.append((label, score, bb))
        except Exception:
            continue
    return tuple(out)
