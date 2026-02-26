import logging
import threading
from time import monotonic, time
from typing import Optional, Tuple, List

from ..framebuffer import FrameBuffer
from ..mqttbus import MqttBus
from ..utilities import Pacer, PerfCounters, bbox_iou
from .association import select_person_bbox_for_face, xyxy_to_xywh
from .follow_control import FollowControl
from .opencv_tracker import OpenCvBboxTracker
from .uart_motion_publisher import UartMotionPublisher


log = logging.getLogger("vision.track")

BBoxXYXY = Tuple[float, float, float, float]
BBoxXYWH = Tuple[float, float, float, float]


class TrackSupervisor:
    def __init__(
        self,
        store: FrameBuffer,
        bus: MqttBus,
        stop: threading.Event,
        face_enable: threading.Event,
        obj_enable: threading.Event,
        tracker_kind: str,
        tracker_reinit_s: float,
        track_status_hz: float,
        search_timeout_s: float,
        track_update_hz: float,
        track_status_debug: bool,
        track_control_hz: float,
        track_v_max: float,
        track_w_max: float,
        track_center_deadband: float,
        track_bbox_h_target: float,
        track_ema_alpha: float,
        track_uart_enable: bool,
        track_uart_port: str,
        track_uart_baud: int,
        track_uart_hz: float,
        track_uart_read_timeout_s: float,
        track_uart_write_timeout_s: float,
        counters: Optional[PerfCounters] = None,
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
        self._tracker_kind = tracker_kind
        self._tracker_reinit_s = float(tracker_reinit_s)
        self._track_status_hz = max(0.1, float(track_status_hz))
        self._search_timeout_s = max(0.1, float(search_timeout_s))
        self._track_update_hz = float(track_update_hz)
        self._track_status_debug = bool(track_status_debug)
        self._counters = counters
        self._tracker: Optional[OpenCvBboxTracker] = None
        self._track_bbox_xywh: Optional[BBoxXYWH] = None
        self._last_status_mono = 0.0
        self._last_reinit_mono = 0.0
        self._last_frame_seq = 0
        self._search_deadline = 0.0
        self._track_pacer: Optional[Pacer] = None
        self._motion = UartMotionPublisher(
            enabled=track_uart_enable,
            port=track_uart_port,
            baud=track_uart_baud,
            hz=track_uart_hz,
            read_timeout_s=track_uart_read_timeout_s,
            write_timeout_s=track_uart_write_timeout_s,
            stop=self._stop,
        )
        self._follow = FollowControl(
            v_max=track_v_max,
            w_max=track_w_max,
            center_deadband=track_center_deadband,
            bbox_h_target=track_bbox_h_target,
            ema_alpha=track_ema_alpha,
        )
        if float(track_control_hz) > 0.0:
            self._control_period_s = 1.0 / max(0.1, float(track_control_hz))
        else:
            self._control_period_s = 0.0
        self._last_control_mono = 0.0
        self._search_omega = max(0.0, float(track_w_max)) * 0.25

    def start_tracking(self, target_name: str, timeout_s: float) -> None:
        target = (target_name or "").strip().lower()
        if not target:
            log.warning("start_tracking ignored (missing target)")
            return
        with self._lock:
            self._target = target
            self._deadline = monotonic() + max(0.1, float(timeout_s))
            self._tracker = None
            self._track_bbox_xywh = None
            self._search_deadline = 0.0
            self._track_pacer = None
            self._last_control_mono = 0.0
            self._follow.reset()
        self._set_state("ACQUIRE", reason="start")
        self._wakeup.set()

    def stop_tracking(self) -> None:
        should_stop = False
        with self._lock:
            if self._state == "IDLE":
                return
            self._target = None
            self._deadline = 0.0
            self._tracker = None
            self._track_bbox_xywh = None
            self._search_deadline = 0.0
            self._track_pacer = None
            self._last_control_mono = 0.0
            self._follow.reset()
            should_stop = True
        if should_stop:
            self._set_state("IDLE", reason="stop")
            self._motion.stop()
        self._wakeup.set()

    def run(self) -> None:
        log.info("track supervisor thread start name=%s tid=%s", threading.current_thread().name, threading.get_native_id())
        log.info("track supervisor started")
        while not self._stop.is_set():
            state = self._snapshot_state()
            if state == "IDLE":
                self._wakeup.wait(timeout=0.5)
                self._wakeup.clear()
                continue

            if state == "ACQUIRE":
                if self._try_acquire():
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
                if not self._run_tracker_step():
                    self._set_state("LOST", reason="tracker_fail")
                    self._set_state("SEARCH", reason="track_lost")
                continue

            if state in ("LOST", "ABORT"):
                self._set_state("SEARCH", reason="reset")
                continue

            if state == "SEARCH":
                self._maybe_publish_search_control()
                if self._try_acquire():
                    self._set_state("TRACK", reason="reacquired")
                    continue
                if self._search_deadline and monotonic() >= self._search_deadline:
                    self._set_state("ABORT", reason="search_timeout")
                    self._set_state("IDLE", reason="search_done")
                    continue
                self._wakeup.wait(timeout=0.2)
                self._wakeup.clear()
                continue

        log.info("track supervisor stopped")

    def _snapshot_state(self) -> str:
        with self._lock:
            return self._state

    def _try_acquire(self) -> bool:
        target = self._target
        if not target:
            return False

        face_bbox = self._get_face_bbox_for_target(target)
        if face_bbox is None:
            return False

        person_bboxes, _ = self._get_person_bboxes()
        person_bbox = select_person_bbox_for_face(face_bbox, person_bboxes)
        if person_bbox is None:
            return False

        frame = self._store.read_latest_frame()
        if frame is None or frame.latest_frame is None:
            return False

        tracker = OpenCvBboxTracker(self._tracker_kind)
        bbox_xywh = xyxy_to_xywh(person_bbox)
        if not tracker.init(frame.latest_frame, bbox_xywh):
            return False

        with self._lock:
            self._tracker = tracker
            self._track_bbox_xywh = bbox_xywh
            self._last_status_mono = 0.0
            self._last_reinit_mono = monotonic()
            self._last_frame_seq = 0
            self._track_pacer = None
            if self._track_update_hz > 0:
                self._track_pacer = Pacer(period_s=1.0 / self._track_update_hz)
        return True

    def _run_tracker_step(self) -> bool:
        if self._track_pacer is not None:
            if not self._track_pacer.wait(self._stop):
                return True
        t_wait0 = monotonic()
        frame, seq = self._store.wait_latest_frame(self._last_frame_seq, timeout=0.2)
        if self._counters is not None:
            self._counters.add("track_wait_s", monotonic() - t_wait0)
        if frame is None or frame.latest_frame is None:
            return True
        self._last_frame_seq = seq

        with self._lock:
            state = self._state
            target = self._target
            tracker = self._tracker
        if state != "TRACK" or not target or tracker is None:
            return True

        t0 = monotonic()
        ok, bbox_xywh, quality = tracker.update(frame.latest_frame)
        if self._counters is not None:
            self._counters.inc("tracker_updates")
            self._counters.add("track_update_s", monotonic() - t0)
        if not ok or bbox_xywh is None:
            return False
        if not self._bbox_valid(bbox_xywh):
            self._motion.stop()
            return False

        with self._lock:
            still_tracking = self._state == "TRACK" and bool(self._target) and (self._tracker is tracker)
        if not still_tracking:
            return True

        self._track_bbox_xywh = bbox_xywh
        self._maybe_publish_track_control(bbox_xywh, frame.latest_frame)
        now = monotonic()
        if (now - self._last_status_mono) >= (1.0 / self._track_status_hz):
            self._publish_status(
                state="TRACK",
                reason=None,
                bbox_xywh=bbox_xywh,
                quality=quality,
            )
            self._last_status_mono = now

        self._maybe_reinit_tracker(now, frame.latest_frame, bbox_xywh)
        return True

    def _maybe_reinit_tracker(self, now: float, frame, bbox_xywh: BBoxXYWH) -> None:
        if self._tracker is None:
            return
        if self._tracker_reinit_s <= 0:
            return
        if (now - self._last_reinit_mono) < self._tracker_reinit_s:
            return

        person_bboxes, person_ts = self._get_person_bboxes()
        if not person_bboxes:
            return
        if person_ts and (now - person_ts) > 1.0:
            return

        track_xyxy = self._xywh_to_xyxy(bbox_xywh)
        best_bbox = self._best_overlap_person_bbox(track_xyxy, person_bboxes, min_iou=0.10)
        if best_bbox is None:
            return

        if self._tracker.init(frame, xyxy_to_xywh(best_bbox)):
            self._last_reinit_mono = now
            log.info("track reinit from detections")

    def _get_face_bbox_for_target(self, target: str) -> Optional[BBoxXYXY]:
        dets, _ = self._store.get_face_detections()
        for det in dets:
            label = (det.label or "").strip().lower()
            if label == target:
                box = det.box
                return (float(box.x1), float(box.y1), float(box.x2), float(box.y2))
        return None

    def _get_person_bboxes(self) -> Tuple[List[BBoxXYXY], float]:
        dets, ts = self._store.get_object_detections()
        out: List[BBoxXYXY] = []
        for det in dets:
            label = (det.label or "").strip().lower()
            if label != "person":
                continue
            box = det.box
            out.append((float(box.x1), float(box.y1), float(box.x2), float(box.y2)))
        return out, float(ts)

    def _best_overlap_person_bbox(
        self,
        track_bbox: BBoxXYXY,
        person_bboxes: List[BBoxXYXY],
        *,
        min_iou: float,
    ) -> Optional[BBoxXYXY]:
        best_bbox = None
        best_iou = 0.0
        for b in person_bboxes:
            s = bbox_iou(track_bbox, b)
            if s > best_iou:
                best_iou = s
                best_bbox = b
        if best_bbox is not None and best_iou >= min_iou:
            return best_bbox
        return None

    def _xywh_to_xyxy(self, b: BBoxXYWH) -> BBoxXYXY:
        x, y, w, h = b
        return (x, y, x + w, y + h)

    def _bbox_valid(self, b: BBoxXYWH) -> bool:
        _x, _y, w, h = b
        return (w > 0.0) and (h > 0.0)

    def _maybe_publish_track_control(self, bbox_xywh: BBoxXYWH, frame) -> None:
        if self._control_period_s <= 0.0:
            return
        now = monotonic()
        if (now - self._last_control_mono) < self._control_period_s:
            return
        h, w = frame.shape[:2]
        result = self._follow.update(bbox_xywh, int(w))
        if result is None:
            self._motion.stop()
            self._last_control_mono = now
            return
        v, omega = result
        self._motion.publish(v=v, omega=omega)
        self._last_control_mono = now

    def _maybe_publish_search_control(self) -> None:
        if self._control_period_s <= 0.0:
            return
        now = monotonic()
        if (now - self._last_control_mono) < self._control_period_s:
            return
        self._motion.publish(v=0.0, omega=self._search_omega)
        self._last_control_mono = now

    def _set_state(self, new_state: str, *, reason: Optional[str] = None) -> None:
        with self._lock:
            if new_state == self._state:
                return
            self._state = new_state
            if new_state == "SEARCH":
                self._search_deadline = monotonic() + self._search_timeout_s
            if new_state == "TRACK":
                self._follow.reset()
                self._last_control_mono = 0.0
            if new_state in ("IDLE", "ABORT", "LOST"):
                self._follow.reset()
                self._last_control_mono = 0.0
                self._motion.stop()
        self._publish_status(state=new_state, reason=reason)

    def _publish_status(
        self,
        *,
        state: str,
        reason: Optional[str],
        bbox_xywh: Optional[BBoxXYWH] = None,
        quality: Optional[float] = None,
    ) -> None:
        with self._lock:
            current_state = self._state
            target = self._target
        if state == "TRACK" and (current_state != "TRACK" or not target):
            return

        payload = {
            "state": state,
            "target": target,
            "ts": int(time()),
        }
        if reason:
            payload["reason"] = reason
        if bbox_xywh is not None:
            payload["bbox_xywh"] = [float(v) for v in bbox_xywh]
            payload["bbox_xyxy"] = [float(v) for v in self._xywh_to_xyxy(bbox_xywh)]
        if quality is not None:
            payload["quality"] = float(quality)
        self._bus.publish("vision_track_status", payload)
        if self._counters is not None:
            self._counters.inc("track_publishes")
        if self._track_status_debug:
            print(f"[track] state={state} target={target} reason={reason} bbox_xywh={payload.get('bbox_xywh')}")
        log.info("track state=%s target=%s reason=%s", state, target, reason)
