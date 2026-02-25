#/ cosmo-vision/cosmo_vision/framebuffer.py
from dataclasses import dataclass
from threading import Lock, Event, Thread, Condition
from collections import deque
from time import monotonic, sleep
import numpy as np
from typing import List, Tuple, Optional


@dataclass
class Frame:
    framed_id: int = 0
    capture_time: float = 0.0
    capture_pc: float = 0.0   # perf_counter timestamp right after capture
    latest_frame: np.ndarray = None
    jpg_bytes: bytes = None   

class FrameBuffer:
    def __init__(self, max_size=3):
        self._lock = Lock()
        self.cond = Condition(self._lock)
        self.frame_cond = Condition(self._lock)
        self._frames = deque(maxlen=max_size)
        self.frame_seq = 0
        self.max_size = max_size
        # latest JPEG (preview / remote payload)
        self.jpg = None
        self.seq = 0
        self.jpg_src_frame_seq = 0
        self._dets_lock = Lock()
        self._face_dets: List[CosmoDetection] = []
        self._face_dets_ts = 0.0
        self._object_dets: List[CosmoDetection] = []
        self._object_dets_ts = 0.0

        self.watchers = 0
        self.last_access = monotonic()

    def publish_frame(self, frame: Frame):
        with self.frame_cond:
            self._frames.append(frame)
            self.frame_seq += 1
            seq = self.frame_seq
            self.frame_cond.notify_all()
            return seq 

    def read_latest_frame(self):
        with self.frame_cond:
            if self._frames:
                return self._frames[-1]

    def wait_latest_frame(self, last_seq: int, timeout=1.0):
        with self.frame_cond:
            if self.frame_seq == last_seq:
                self.frame_cond.wait(timeout=timeout)
            if self.frame_seq == last_seq:
                return None, last_seq  # no new frame
            return (self._frames[-1] if self._frames else None), self.frame_seq
        
    def read_latest_jpeg(self):
        with self.frame_cond:
            if not self._frames:
                return None, self.frame_seq
            f = self._frames[-1]
            return f.jpg_bytes, self.frame_seq
        
    def update_face_detections(self, dets: List["CosmoDetection"], *, ts: Optional[float] = None) -> None:
        with self._dets_lock:
            self._face_dets = list(dets or [])
            self._face_dets_ts = monotonic() if ts is None else float(ts)

    def get_face_detections(self) -> Tuple[List["CosmoDetection"], float]:
        with self._dets_lock:
            return list(self._face_dets), float(self._face_dets_ts)

    def update_object_detections(self, dets: List["CosmoDetection"], *, ts: Optional[float] = None) -> None:
        with self._dets_lock:
            self._object_dets = list(dets or [])
            self._object_dets_ts = monotonic() if ts is None else float(ts)

    def get_object_detections(self) -> Tuple[List["CosmoDetection"], float]:
        with self._dets_lock:
            return list(self._object_dets), float(self._object_dets_ts)

    # Backward compatibility shim: returns merged detections.
    def update_detections(self, dets: List["CosmoDetection"], *, ts: Optional[float] = None) -> None:
        self.update_face_detections(dets, ts=ts)

    # Backward compatibility shim: returns merged detections.
    def get_detections(self) -> Tuple[List["CosmoDetection"], float]:
        with self._dets_lock:
            merged = list(self._face_dets) + list(self._object_dets)
            ts = max(float(self._face_dets_ts), float(self._object_dets_ts))
            return merged, ts

    # http server related methods ------
    def touch(self):
        with self.cond:
            self.last_access = monotonic()

    def should_encode(self, idle_seconds=2.0):
        now = monotonic()
        with self.cond:
            return (self.watchers > 0) or ((now - self.last_access) < idle_seconds)

    def add_watcher(self, delta):
        with self.cond:
            self.watchers = max(0, self.watchers + delta)
            self.last_access = monotonic()
            self.cond.notify_all()
            return self.watchers

    def update_jpeg(self, jpg_bytes: bytes, *, src_frame_seq: int = 0):
        with self.cond:
            self.jpg = jpg_bytes
            self.seq += 1
            self.jpg_src_frame_seq = int(src_frame_seq)
            self.cond.notify_all()

    def wait_for_new(self, last_seq, timeout=2.0):
        with self.cond:
            while self.seq == last_seq:
                self.cond.wait(timeout=timeout)
            return self.jpg, self.seq


@dataclass(frozen=True, slots=True)
class ObjBBOX:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True, slots=True)
class CosmoDetection:
    label: str
    score: float
    box: ObjBBOX
