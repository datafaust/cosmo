# /cosmo-vision/cosmo_vision/face_detection_worker.py

from __future__ import annotations

import requests
from dataclasses import dataclass
from threading import Event
from time import monotonic, time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .framebuffer import FrameBuffer, ObjBBOX, FaceTrackLabel
from .utilities import encode_jpeg, Pacer, draw_labels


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
        self.detect_identify_url = self._resolve_detect_identify_url(identify_url)
        self.threshold = threshold
        self.timeout = timeout
        self.sess = requests.Session()

    @staticmethod
    def _resolve_detect_identify_url(url: str) -> str:
        if url.endswith("/face/detect_identify"):
            return url
        if url.endswith("/identify"):
            return url[: -len("/identify")] + "/face/detect_identify"
        return url.rstrip("/") + "/face/detect_identify"

    def detect_identify(self, jpg_bytes: bytes) -> List[Dict[str, Any]]:
        files = {"image": ("face.jpg", jpg_bytes, "image/jpeg")}
        data = {"threshold": str(self.threshold)}
        r = self.sess.post(self.detect_identify_url, files=files, data=data, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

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


def collect_face_identity(detections, *, w: int, h: int, min_box_px: int = 2) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not detections:
        return out

    for det in detections:
        bb = det.get("bbox_xyxy", [])
        if len(bb) != 4:
            continue
        x0 = _clamp(int(bb[0]), 0, w - 1)
        y0 = _clamp(int(bb[1]), 0, h - 1)
        x1 = _clamp(int(bb[2]), 0, w)
        y1 = _clamp(int(bb[3]), 0, h)
        if x1 <= x0 or y1 <= y0:
            continue
        if (x1 - x0) <= min_box_px or (y1 - y0) <= min_box_px:
            continue

        out.append(
            {
                "bbox": (x0, y0, x1, y1),
                "name": str(det.get("name", "unknown")),
                "is_known": bool(det.get("is_known", False)),
                "score": float(det.get("score", -1.0)),
            }
        )

    return out


def face_tracks_to_labels(tracks: List[Track], *, frame_shape: Tuple[int, int, int]) -> List[FaceTrackLabel]:
    """
    Adapter for preview overlays.
    Expects face tracks with bbox in pixel coords (x0, y0, x1, y1), possibly out of bounds.
    Returns draw_labels-compatible entries with clamped boxes and a name label (or "unknown").
    """
    h, w = frame_shape[:2]
    out: List[FaceTrackLabel] = []
    for tr in tracks:
        x0, y0, x1, y1 = tr.bbox
        x0 = _clamp(int(x0), 0, w - 1)
        y0 = _clamp(int(y0), 0, h - 1)
        x1 = _clamp(int(x1), 0, w)
        y1 = _clamp(int(y1), 0, h)
        if x1 <= x0 or y1 <= y0:
            continue
        label = tr.name if tr.name else "unknown"
        out.append(FaceTrackLabel(label=label, box=ObjBBOX(x0, y0, x1, y1)))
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
    *,
    http_preview: bool = False,
    preview_quality: int = 75,
    preview_overlay: bool = True,
    preview_overlay_in_worker: bool = True,
):
    tracks: Dict[int, Track] = {}
    next_track_id = 1

    # knobs
    track_ttl = 1.5
    min_iou = 0.20
    confirm_required = 2
    latch_hold = 2.5
    publish_interval_s = 0.0  # 0 => only transitions

    # pace the whole worker at 3 Hz
    pacer = Pacer(period_s=1.0 / 3.0)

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

        # 1) prune stale tracks (publish face_lost with epoch ts)
        prune_stale_tracks(
            tracks=tracks,
            now_mono=now_mono,
            now_ts=now_ts,
            track_ttl=track_ttl,
            publish=publish,
        )

        frame_jpg = encode_jpeg(img, quality=80)
        if not frame_jpg:
            continue

        try:
            dets = face_client.detect_identify(frame_jpg)
        except Exception:
            for tr in tracks.values():
                if (now_mono - tr.last_good_name_time) > latch_hold:
                    tr.name = "unknown"
                    tr.confirm_hits = 0
            continue

        # 2) collect detections -> bboxes + identity
        h, w = img.shape[:2]
        det_identity = collect_face_identity(dets, w=w, h=h)
        preview_enabled = http_preview and preview_overlay and preview_overlay_in_worker
        if not det_identity:
            if preview_enabled:
                store.update_face_tracks([], ts=now_mono)
            continue
        det_bboxes = [d["bbox"] for d in det_identity]

        # 3) match to tracks
        det_to_track, next_track_id = match_detections_to_tracks(
            det_bboxes=det_bboxes,
            tracks=tracks,
            now_mono=now_mono,
            now_ts=now_ts,
            next_track_id=next_track_id,
            min_iou=min_iou,
        )

        # 4) apply identity per track + publish
        for i, (tid, bb) in enumerate(det_to_track):
            tr = tracks.get(tid)
            if tr is None:
                continue
            ident = det_identity[i]
            #if ident: print(ident)

            tr.last_identify = now_mono
            tr.score = float(ident.get("score", -1.0))

            if ident.get("is_known", False):
                tr.confirm_hits += 1
                candidate = str(ident.get("name", "unknown"))

                if tr.confirm_hits >= confirm_required:
                    tr.name = candidate
                    tr.last_good_name_time = now_mono

                    if tr.name != "unknown":
                        x0, y0, x1, y1 = bb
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

        if preview_enabled:
            face_labels = face_tracks_to_labels(list(tracks.values()), frame_shape=img.shape)
            store.update_face_tracks(face_labels, ts=now_mono)

            if face_labels and store.should_encode(idle_seconds=2.0):
                annotated = img.copy()
                draw_labels(annotated, face_labels)
                overlay_jpg = encode_jpeg(annotated, quality=preview_quality)
                if overlay_jpg:
                    store.update_jpeg(overlay_jpg, src_frame_seq=seq)


def run_face_detection_consumer(
    store: FrameBuffer,
    face_client: FaceClient,
    stop: Event,
    publish: Callable[[str, dict], None],
    *,
    http_preview: bool = False,
    preview_quality: int = 75,
    preview_overlay: bool = True,
    preview_overlay_in_worker: bool = True,
):
    try:
        face_detection_consumer(
            store,
            face_client,
            stop,
            publish,
            http_preview=http_preview,
            preview_quality=preview_quality,
            preview_overlay=preview_overlay,
            preview_overlay_in_worker=preview_overlay_in_worker,
        )
    except Exception as e:
        print(f"Face detection consumer error: {e}")
