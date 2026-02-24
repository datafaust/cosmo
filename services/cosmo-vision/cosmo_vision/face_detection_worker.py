# /cosmo-vision/cosmo_vision/face_detection_worker.py

from __future__ import annotations

import requests
import mediapipe as mp
from dataclasses import dataclass
from threading import Event
from time import monotonic, time
from typing import Callable, Dict, List, Optional, Tuple
from typing import Any

from .framebuffer import FrameBuffer
from .utilities import encode_jpeg, Pacer


# ---------------- Track state ----------------
BBox = Tuple[int, int, int, int]


@dataclass
class Track:
    track_id: int
    bbox: BBox

    # monotonic timestamps (for rate limiting / TTL)
    last_seen: float
    last_identify: float
    last_good_name_time: float = 0.0
    last_published_mono: float = 0.0

    # wall-clock epoch seconds (for MQTT payloads)
    last_seen_ts: int = 0

    # identity state
    name: str = "unknown"
    score: float = -1.0
    confirm_hits: int = 0

    # MQTT publish state
    last_published_name: str = "unknown"


# ---------------- Face identify client ----------------
class FaceClient:
    def __init__(self, identify_url: str, threshold: float = 0.40, timeout=(0.6, 1.2)):
        self.identify_url = identify_url
        self.threshold = threshold
        self.timeout = timeout
        self.sess = requests.Session()

    def identify(self, track_id: int, jpg_bytes: bytes) -> Dict:
        files = {"image": ("face.jpg", jpg_bytes, "image/jpeg")}
        data = {"track_id": str(track_id), "threshold": str(self.threshold)}
        r = self.sess.post(self.identify_url, files=files, data=data, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def detect_identify(self, jpg_bytes: bytes, max_results: int = 10) -> List[Dict[str, Any]]:
        detect_identify_url = self.identify_url
        if detect_identify_url.endswith("/identify"):
            detect_identify_url = detect_identify_url[: -len("/identify")] + "/face/detect_identify"
        else:
            detect_identify_url = detect_identify_url.rstrip("/") + "/face/detect_identify"

        files = {"image": ("frame.jpg", jpg_bytes, "image/jpeg")}
        data = {"threshold": str(self.threshold), "max_results": str(int(max_results))}
        r = self.sess.post(detect_identify_url, files=files, data=data, timeout=self.timeout)
        r.raise_for_status()
        payload = r.json()
        if isinstance(payload, list):
            return payload
        return []

    def close(self) -> None:
        try:
            self.sess.close()
        except Exception:
            pass


# ---------------- Tracking helpers ----------------
def _clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else hi if v > hi else v


def _iou(a: BBox, b: BBox) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    iw = ix1 - ix0
    ih = iy1 - iy0
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - inter
    return (inter / union) if union > 0 else 0.0


def _safe_bbox_xyxy(raw_bbox: Any, w: int, h: int) -> Optional[BBox]:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    try:
        x0 = _clamp(int(raw_bbox[0]), 0, max(0, w - 1))
        y0 = _clamp(int(raw_bbox[1]), 0, max(0, h - 1))
        x1 = _clamp(int(raw_bbox[2]), 0, max(0, w))
        y1 = _clamp(int(raw_bbox[3]), 0, max(0, h))
    except Exception:
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def collect_face_bboxes(detections, *, w: int, h: int, min_box_px: int = 2) -> List[BBox]:
    out: List[BBox] = []
    if not detections:
        return out

    for det in detections:
        rb = det.location_data.relative_bounding_box
        x = int(rb.xmin * w)
        y = int(rb.ymin * h)
        bw = int(rb.width * w)
        bh = int(rb.height * h)

        if bw <= min_box_px or bh <= min_box_px:
            continue

        x0 = _clamp(x, 0, w - 1)
        y0 = _clamp(y, 0, h - 1)
        x1 = _clamp(x + bw, 0, w)
        y1 = _clamp(y + bh, 0, h)
        if x1 <= x0 or y1 <= y0:
            continue

        out.append((x0, y0, x1, y1))

    return out


def match_detections_to_tracks(
    *,
    det_bboxes: List[BBox],
    tracks: Dict[int, Track],
    now_mono: float,
    now_ts: int,
    next_track_id: int,
    min_iou: float = 0.20,
) -> Tuple[List[Tuple[int, BBox]], int]:
    assigned = set()
    det_to_track: List[Tuple[int, BBox]] = []

    for bb in det_bboxes:
        best_tid: Optional[int] = None
        best_score = 0.0

        for tid, tr in tracks.items():
            if tid in assigned:
                continue
            s = _iou(bb, tr.bbox)
            if s > best_score:
                best_score = s
                best_tid = tid

        if best_tid is not None and best_score >= min_iou:
            tr = tracks[best_tid]
            tr.bbox = bb
            tr.last_seen = now_mono
            tr.last_seen_ts = now_ts
            assigned.add(best_tid)
            det_to_track.append((best_tid, bb))
        else:
            tid = next_track_id
            next_track_id += 1
            tracks[tid] = Track(
                track_id=tid,
                bbox=bb,
                last_seen=now_mono,
                last_seen_ts=now_ts,
                last_identify=0.0,
            )
            assigned.add(tid)
            det_to_track.append((tid, bb))

    return det_to_track, next_track_id


def prune_stale_tracks(
    *,
    tracks: Dict[int, Track],
    now_mono: float,
    now_ts: int,
    track_ttl: float,
    publish: Callable[[str, dict], None],
) -> None:
    stale_ids = [tid for tid, tr in tracks.items() if (now_mono - tr.last_seen) > track_ttl]
    for tid in stale_ids:
        tr = tracks.get(tid)
        if tr and tr.last_published_name != "unknown":
            publish(
                "face_lost",
                {
                    "person_id": tr.last_published_name,
                    "track_id": tid,
                    "last_seen_ts": int(tr.last_seen_ts),
                    "ts": int(now_ts),
                },
            )
        tracks.pop(tid, None)


# ---------------- Worker loop ----------------
def face_detection_consumer(
    store: FrameBuffer,
    face_client: FaceClient,
    stop: Event,
    publish: Callable[[str, dict], None],
):
    tracks: Dict[int, Track] = {}
    next_track_id = 1

    # knobs
    track_ttl = 1.5
    identify_period = 0.75
    min_iou = 0.20
    confirm_required = 2
    latch_hold = 2.5
    publish_interval_s = 0.0  # 0 => only transitions

    # pace the whole worker at 3 Hz
    pacer = Pacer(period_s=1.0 / 3.0)

    mp_face = mp.solutions.face_detection
    with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_det:
        last_seq = 0
        while not stop.is_set():
            if not pacer.wait(stop):
                break

            # Pacer is the clock; keep this wait short so it doesn't defeat pacing
            frame, seq = store.wait_latest_frame(last_seq, timeout=0.05)
            if frame is None:
                continue
            last_seq = seq

            img = frame.latest_frame
            if img is None:
                continue

            # time bases
            now_mono = monotonic()     # internal timing (TTL, rate limits)
            now_ts = int(time())       # wall clock (MQTT payloads)

            # MediaPipe face detection
            results = face_det.process(img)

            # 1) prune stale tracks (publish face_lost with epoch ts)
            prune_stale_tracks(
                tracks=tracks,
                now_mono=now_mono,
                now_ts=now_ts,
                track_ttl=track_ttl,
                publish=publish,
            )

            # Remote full-frame face detect+identify path (one JPEG upload per tick).
            frame_jpg = frame.jpg_bytes if getattr(frame, "jpg_bytes", None) else encode_jpeg(img, quality=85)
            if not frame_jpg:
                continue
            try:
                remote_dets = face_client.detect_identify(frame_jpg, max_results=10)
            except Exception:
                for tr in tracks.values():
                    if (now_mono - tr.last_good_name_time) > latch_hold:
                        tr.name = "unknown"
                        tr.confirm_hits = 0
                continue

            h, w = img.shape[:2]
            det_bboxes: List[BBox] = []
            det_meta: List[Dict[str, Any]] = []
            for det in remote_dets:
                if not isinstance(det, dict):
                    continue
                bb = _safe_bbox_xyxy(det.get("bbox_xyxy"), w=w, h=h)
                if bb is None:
                    continue
                det_bboxes.append(bb)
                det_meta.append(det)

            if not det_bboxes:
                continue

            # 3) match to tracks
            det_to_track, next_track_id = match_detections_to_tracks(
                det_bboxes=det_bboxes,
                tracks=tracks,
                now_mono=now_mono,
                now_ts=now_ts,
                next_track_id=next_track_id,
                min_iou=min_iou,
            )

            used_det_idx = set()

            # 4) apply identify result per matched track + publish
            for tid, bb in det_to_track:
                tr = tracks.get(tid)
                if tr is None:
                    continue
                tr.last_identify = now_mono

                det_idx: Optional[int] = None
                for idx, candidate_bb in enumerate(det_bboxes):
                    if idx in used_det_idx:
                        continue
                    if candidate_bb == bb:
                        det_idx = idx
                        break
                if det_idx is None:
                    continue
                used_det_idx.add(det_idx)

                resp = det_meta[det_idx]
                tr.score = float(resp.get("score", -1.0))
                x0, y0, x1, y1 = bb

                if bool(resp.get("is_known", False)):
                    tr.confirm_hits += 1
                    candidate = str(resp.get("name", "unknown"))

                    if tr.confirm_hits >= confirm_required:
                        tr.name = candidate
                        tr.last_good_name_time = now_mono

                        if tr.name != "unknown":
                            should_publish = (tr.name != tr.last_published_name)
                            if publish_interval_s > 0:
                                should_publish = should_publish or ((now_mono - tr.last_published_mono) >= publish_interval_s)

                            if should_publish:
                                publish(
                                    "face_ident",
                                    {
                                        "person_id": tr.name,
                                        "confidence": tr.score,
                                        "track_id": tid,
                                        "bbox": [x0, y0, x1, y1],
                                        "ts": int(now_ts),
                                    },
                                )
                                tr.last_published_name = tr.name
                                tr.last_published_mono = now_mono
                else:
                    if (now_mono - tr.last_good_name_time) > latch_hold:
                        tr.name = "unknown"
                        tr.confirm_hits = 0

            continue

            # MediaPipe face detection
            results = face_det.process(img)

            # 2) collect detections -> bboxes
            h, w = img.shape[:2]
            det_bboxes = collect_face_bboxes(getattr(results, "detections", None), w=w, h=h)
            if not det_bboxes:
                continue

            # 3) match to tracks
            det_to_track, next_track_id = match_detections_to_tracks(
                det_bboxes=det_bboxes,
                tracks=tracks,
                now_mono=now_mono,
                now_ts=now_ts,
                next_track_id=next_track_id,
                min_iou=min_iou,
            )

            # 4) identify per-track periodically + publish
            for tid, bb in det_to_track:
                tr = tracks.get(tid)
                if tr is None:
                    continue
                if (now_mono - tr.last_identify) < identify_period:
                    continue

                x0, y0, x1, y1 = bb
                crop = img[y0:y1, x0:x1]
                if crop.size == 0:
                    continue

                crop_jpg = encode_jpeg(crop, quality=85)
                if not crop_jpg:
                    continue

                tr.last_identify = now_mono
                try:
                    resp = face_client.identify(tid, crop_jpg)
                except Exception:
                    if (now_mono - tr.last_good_name_time) > latch_hold:
                        tr.name = "unknown"
                        tr.confirm_hits = 0
                    continue

                tr.score = float(resp.get("score", -1.0))

                if resp.get("is_known", False):
                    tr.confirm_hits += 1
                    candidate = str(resp.get("name", "unknown"))

                    if tr.confirm_hits >= confirm_required:
                        tr.name = candidate
                        tr.last_good_name_time = now_mono

                        if tr.name != "unknown":
                            should_publish = (tr.name != tr.last_published_name)
                            if publish_interval_s > 0:
                                should_publish = should_publish or ((now_mono - tr.last_published_mono) >= publish_interval_s)

                            if should_publish:
                                publish(
                                    "face_ident",
                                    {
                                        "person_id": tr.name,
                                        "confidence": tr.score,
                                        "track_id": tid,
                                        "bbox": [x0, y0, x1, y1],
                                        "ts": int(now_ts),
                                    },
                                )
                                tr.last_published_name = tr.name
                                tr.last_published_mono = now_mono
                else:
                    if (now_mono - tr.last_good_name_time) > latch_hold:
                        tr.name = "unknown"
                        tr.confirm_hits = 0


def run_face_detection_consumer(
    store: FrameBuffer,
    face_client: FaceClient,
    stop: Event,
    publish: Callable[[str, dict], None],
):
    try:
        face_detection_consumer(store, face_client, stop, publish)
    except Exception as e:
        print(f"Face detection consumer error: {e}")
