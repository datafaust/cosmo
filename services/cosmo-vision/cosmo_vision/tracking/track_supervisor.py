# TrackSupervisor: manages tracking state machine and OpenCV tracker instance
# /cosmo_vision/tracking/track_supervisor.py

import logging
import threading
from time import monotonic, time
from typing import Optional, Tuple, List

from ..framebuffer import FrameBuffer
from ..mqttbus import MqttBus
from ..utilities import Pacer, PerfCounters, bbox_iou
from .association import select_person_bbox_for_face, xyxy_to_xywh
from .follow_control import FollowControl
from .motion_publisher import MotionPublisher
from .opencv_tracker import OpenCvBboxTracker


log = logging.getLogger("vision.track")

BBoxXYXY = Tuple[float, float, float, float]
BBoxXYWH = Tuple[float, float, float, float]
DetectionCandidate = Tuple[BBoxXYXY, float]

TARGET_KIND_PERSON = "person_name"
TARGET_KIND_OBJECT = "object_label"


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
        track_ttl_ms: int,
        track_search_w: float,
        track_ema_alpha: float,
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
        self._target_kind = TARGET_KIND_PERSON
        self._deadline = 0.0
        self._tracker_kind = tracker_kind
        self._tracker_reinit_s = float(tracker_reinit_s)
        self._track_status_hz = max(0.1, float(track_status_hz))
        self._search_timeout_s = max(0.1, float(search_timeout_s))
        self._track_update_hz = float(track_update_hz)
        self._track_status_debug = bool(track_status_debug)
        self._track_control_hz = max(0.0, float(track_control_hz))
        self._track_control_period_s = (1.0 / self._track_control_hz) if self._track_control_hz > 0 else 0.0
        self._track_ttl_ms = int(track_ttl_ms)
        self._track_search_w = float(track_search_w)
        self._track_control_next_mono = 0.0
        self._counters = counters
        self._tracker: Optional[OpenCvBboxTracker] = None
        self._track_bbox_xywh: Optional[BBoxXYWH] = None
        self._last_status_mono = 0.0
        self._last_reinit_mono = 0.0
        self._last_frame_seq = 0
        self._search_deadline = 0.0
        self._track_pacer: Optional[Pacer] = None
        self._motion = MotionPublisher(bus=self._bus, ttl_ms=self._track_ttl_ms)
        self._follow_control = FollowControl(
            w_max=track_w_max,
            v_max=track_v_max,
            center_deadband=track_center_deadband,
            bbox_h_target=track_bbox_h_target,
            ema_alpha=track_ema_alpha,
        )

    def start_tracking(self, target_name: str, timeout_s: float, target_kind: str = TARGET_KIND_PERSON) -> None:
        target = (target_name or "").strip().lower()
        if not target:
            log.warning("start_tracking ignored (missing target)")
            return
        kind = (target_kind or TARGET_KIND_PERSON).strip().lower()
        if kind != TARGET_KIND_OBJECT:
            kind = TARGET_KIND_PERSON
        with self._lock:
            self._target = target
            self._target_kind = kind
            self._deadline = monotonic() + max(0.1, float(timeout_s))
            self._tracker = None
            self._track_bbox_xywh = None
            self._search_deadline = 0.0
            self._track_pacer = None
            self._track_control_next_mono = 0.0
            self._follow_control.reset()
        self._set_state("ACQUIRE", reason="start")
        self._wakeup.set()

    def stop_tracking(self) -> None:
        should_stop = False
        with self._lock:
            if self._state == "IDLE":
                return
            self._target = None
            self._target_kind = TARGET_KIND_PERSON
            self._deadline = 0.0
            self._tracker = None
            self._track_bbox_xywh = None
            self._search_deadline = 0.0
            self._track_pacer = None
            self._track_control_next_mono = 0.0
            self._follow_control.reset()
            should_stop = True
        if should_stop:
            self._set_state("IDLE", reason="stop")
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
                if self._try_acquire():
                    self._set_state("TRACK", reason="reacquired")
                    continue
                self._maybe_publish_search_motion()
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
        target_kind = self._target_kind

        candidate_bbox = self._get_acquire_candidate_bbox(target=target, target_kind=target_kind)
        if candidate_bbox is None:
            return False


        frame = self._store.read_latest_frame()
        if frame is None or frame.latest_frame is None:
            return False

        tracker = OpenCvBboxTracker(self._tracker_kind)
        bbox_xywh = xyxy_to_xywh(candidate_bbox)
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
            self._track_control_next_mono = 0.0
            self._follow_control.reset()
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

        with self._lock:
            still_tracking = self._state == "TRACK" and bool(self._target) and (self._tracker is tracker)
        if not still_tracking:
            return True

        self._track_bbox_xywh = bbox_xywh
        now = monotonic()
        self._maybe_publish_track_motion(frame.latest_frame, bbox_xywh)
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

        target = self._target
        if not target:
            return
        target_kind = self._target_kind

        candidates, dets_ts = self._get_reinit_candidates(target=target, target_kind=target_kind)
        if not candidates:
            return
        if dets_ts and (now - dets_ts) > 1.0:
            return

        track_xyxy = self._xywh_to_xyxy(bbox_xywh)
        best_bbox = self._select_reacquire_candidate(track_xyxy, candidates, min_iou=0.10)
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
        people, ts = self._get_person_candidates()
        return [bbox for bbox, _ in people], ts

    def _get_person_candidates(self) -> Tuple[List[DetectionCandidate], float]:
        dets, ts = self._store.get_object_detections()
        out: List[DetectionCandidate] = []
        for det in dets:
            label = (det.label or "").strip().lower()
            if label != "person":
                continue
            box = det.box
            out.append(((float(box.x1), float(box.y1), float(box.x2), float(box.y2)), float(det.score or 0.0)))
        return out, float(ts)

    def _get_object_candidates_for_target(self, target: str) -> Tuple[List[DetectionCandidate], float]:
        wanted = self._normalize_object_label(target)
        dets, ts = self._store.get_object_detections()
        out: List[DetectionCandidate] = []
        for det in dets:
            label = self._normalize_object_label(det.label or "")
            if label != wanted:
                continue
            box = det.box
            out.append(((float(box.x1), float(box.y1), float(box.x2), float(box.y2)), float(det.score or 0.0)))
        return out, float(ts)

    def _get_acquire_candidate_bbox(self, *, target: str, target_kind: str) -> Optional[BBoxXYXY]:
        if target_kind == TARGET_KIND_OBJECT:
            candidates, _ = self._get_object_candidates_for_target(target)
            return self._select_highest_score_candidate(candidates)

        face_bbox = self._get_face_bbox_for_target(target)
        if face_bbox is None:
            return None
        person_bboxes, _ = self._get_person_bboxes()
        return select_person_bbox_for_face(face_bbox, person_bboxes)

    def _get_reinit_candidates(self, *, target: str, target_kind: str) -> Tuple[List[DetectionCandidate], float]:
        if target_kind == TARGET_KIND_OBJECT:
            return self._get_object_candidates_for_target(target)
        return self._get_person_candidates()

    def _select_highest_score_candidate(self, candidates: List[DetectionCandidate]) -> Optional[BBoxXYXY]:
        if not candidates:
            return None
        best_bbox, _ = max(candidates, key=lambda c: c[1])
        return best_bbox

    def _select_reacquire_candidate(
        self,
        track_bbox: BBoxXYXY,
        candidates: List[DetectionCandidate],
        *,
        min_iou: float,
    ) -> Optional[BBoxXYXY]:
        best_iou_bbox = None
        best_iou = 0.0
        for b, _ in candidates:
            s = bbox_iou(track_bbox, b)
            if s > best_iou:
                best_iou = s
                best_iou_bbox = b
        if best_iou_bbox is not None and best_iou >= min_iou:
            return best_iou_bbox
        return self._select_highest_score_candidate(candidates)

    def _normalize_object_label(self, label: str) -> str:
        alias_map = {
            "ball": "sports ball",
        }
        normalized = (label or "").strip().lower()
        return alias_map.get(normalized, normalized)

    def _xywh_to_xyxy(self, b: BBoxXYWH) -> BBoxXYXY:
        x, y, w, h = b
        return (x, y, x + w, y + h)

    def _set_state(self, new_state: str, *, reason: Optional[str] = None) -> None:
        with self._lock:
            if new_state == self._state:
                return
            self._state = new_state
            if new_state == "SEARCH":
                self._search_deadline = monotonic() + self._search_timeout_s
            self._track_control_next_mono = 0.0
        self._publish_status(state=new_state, reason=reason)
        if new_state in ("IDLE", "ABORT", "LOST", "ACQUIRE"):
            self._publish_motion_stop(force=True)
        if new_state == "SEARCH":
            self._publish_search_motion(force=True)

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
            target_kind = self._target_kind
        if state == "TRACK" and (current_state != "TRACK" or not target):
            return

        payload = {
            "state": state,
            "target": target,
            "target_kind": target_kind,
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

    def _maybe_publish_track_motion(self, frame, bbox_xywh: BBoxXYWH) -> None:
        if self._track_control_period_s <= 0.0:
            return
        if frame is None:
            self._publish_motion_stop()
            return
        shape = getattr(frame, "shape", None)
        if not shape or len(shape) < 2:
            self._publish_motion_stop()
            return
        frame_h, frame_w = int(shape[0]), int(shape[1])
        result = self._follow_control.update(bbox_xywh, frame_w=frame_w, frame_h=frame_h)
        if result is None:
            self._publish_motion_stop()
            return
        v, omega, _ = result
        self._publish_motion(v=v, omega=omega)

    def _publish_motion(self, *, v: float, omega: float, force: bool = False) -> None:
        if self._track_control_period_s <= 0.0:
            return
        now = monotonic()
        if not force and now < self._track_control_next_mono:
            return
        self._track_control_next_mono = now + self._track_control_period_s
        self._motion.publish(v=v, omega=omega, ts_mono_ms=int(now * 1000.0), ttl_ms=self._track_ttl_ms)

    def _publish_motion_stop(self, *, force: bool = False) -> None:
        self._publish_motion(v=0.0, omega=0.0, force=force)

    def _publish_search_motion(self, *, force: bool = False) -> None:
        self._publish_motion(v=0.0, omega=self._track_search_w, force=force)

    def _maybe_publish_search_motion(self) -> None:
        with self._lock:
            if self._state != "SEARCH":
                return
        self._publish_search_motion()
