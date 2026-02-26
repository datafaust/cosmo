import logging
import threading
from time import monotonic, time
from typing import Optional

from ..framebuffer import FrameBuffer
from ..mqttbus import MqttBus


log = logging.getLogger("vision.track")


class TrackSupervisor:
    def __init__(
        self,
        store: FrameBuffer,
        bus: MqttBus,
        stop: threading.Event,
        face_enable: threading.Event,
        obj_enable: threading.Event,
    ) -> None:
        self._store = store
        self._bus = bus
        self._stop = stop
        self._face_enable = face_enable
        self._obj_enable = obj_enable
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._state = "IDLE"
        self._target: Optional[str] = None
        self._deadline = 0.0

    def start_tracking(self, target_name: str, timeout_s: float) -> None:
        target = (target_name or "").strip().lower()
        if not target:
            log.warning("start_tracking ignored (missing target)")
            return
        with self._lock:
            self._target = target
            self._deadline = monotonic() + max(0.1, float(timeout_s))
            self._set_state("ACQUIRE", reason="start")
        self._wakeup.set()

    def stop_tracking(self) -> None:
        with self._lock:
            if self._state == "IDLE":
                return
            self._target = None
            self._deadline = 0.0
            self._set_state("IDLE", reason="stop")
        self._wakeup.set()

    def run(self) -> None:
        log.info("track supervisor started")
        while not self._stop.is_set():
            state = self._snapshot_state()
            if state == "IDLE":
                self._wakeup.wait(timeout=0.5)
                self._wakeup.clear()
                continue

            if state == "ACQUIRE":
                if self._target_seen():
                    self._set_state("TRACK", reason="acquired")
                    continue
                if monotonic() >= self._deadline:
                    self._set_state("ABORT", reason="timeout")
                    self._set_state("IDLE", reason="abort_complete")
                    continue
                self._wakeup.wait(timeout=0.2)
                self._wakeup.clear()
                continue

            if state == "TRACK":
                self._wakeup.wait(timeout=0.5)
                self._wakeup.clear()
                continue

            if state in ("LOST", "SEARCH", "ABORT"):
                self._set_state("IDLE", reason="reset")
                continue

        log.info("track supervisor stopped")

    def _snapshot_state(self) -> str:
        with self._lock:
            return self._state

    def _target_seen(self) -> bool:
        target = self._target
        if not target:
            return False
        dets, _ = self._store.get_face_detections()
        for det in dets:
            label = (det.label or "").strip().lower()
            if label == target:
                return True
        return False

    def _set_state(self, new_state: str, *, reason: Optional[str] = None) -> None:
        with self._lock:
            if new_state == self._state:
                return
            self._state = new_state
            target = self._target
        payload = {
            "state": new_state,
            "target": target,
            "ts": int(time()),
        }
        if reason:
            payload["reason"] = reason
        self._bus.publish("vision_track_status", payload)
        log.info("track state=%s target=%s reason=%s", new_state, target, reason)
