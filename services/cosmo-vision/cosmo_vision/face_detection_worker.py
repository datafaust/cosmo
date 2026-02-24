# /cosmo-vision/cosmo_vision/face_detection_worker.py

from .framebuffer import FrameBuffer
import requests
from typing import Dict, Any
import mediapipe as mp
from threading import Thread, Event
from time import monotonic
import cv2
from .utilities import encode_jpeg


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
    
    def close(self) -> None:
        try:
            self.sess.close()
        except Exception:
            pass


def face_detection_consumer(store: FrameBuffer, face_client: FaceClient, stop: Event):
    def _clamp(v: int, lo: int, hi: int) -> int:
        if v < lo:
            return lo
        if v > hi:
            return hi
        return v

    def _iou(a, b) -> float:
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

    tracks = {}  # track_id -> {"bbox": (x0, y0, x1, y1), "last_seen": t, "last_identify": t}
    next_track_id = 1
    track_ttl = 1.0
    identify_period = 0.5
    min_iou = 0.20

    mp_face = mp.solutions.face_detection
    with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_det:
        last_seq = 0
        while not stop.is_set():
            frame, seq = store.wait_latest_frame(last_seq, timeout=0.5)
            if frame is None:
                continue
            last_seq = seq
            # run local detection (for tracking / preview)
            results = face_det.process(frame.latest_frame)
            now = monotonic()
            stale = [tid for tid, tr in tracks.items() if (now - tr["last_seen"]) > track_ttl]
            for tid in stale:
                del tracks[tid]

            if not results.detections:
                continue

            img = frame.latest_frame
            h, w = img.shape[:2]
            det_bboxes = []
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)
                if bw <= 2 or bh <= 2:
                    continue
                x0 = _clamp(x, 0, w - 1)
                y0 = _clamp(y, 0, h - 1)
                x1 = _clamp(x + bw, 0, w)
                y1 = _clamp(y + bh, 0, h)
                if x1 <= x0 or y1 <= y0:
                    continue
                det_bboxes.append((x0, y0, x1, y1))

            assigned = set()
            det_to_track = []
            for bb in det_bboxes:
                best_tid = None
                best_score = 0.0
                for tid, tr in tracks.items():
                    if tid in assigned:
                        continue
                    s = _iou(bb, tr["bbox"])
                    if s > best_score:
                        best_score = s
                        best_tid = tid

                if best_tid is not None and best_score >= min_iou:
                    tr = tracks[best_tid]
                    tr["bbox"] = bb
                    tr["last_seen"] = now
                    assigned.add(best_tid)
                    det_to_track.append((best_tid, bb))
                else:
                    tid = next_track_id
                    next_track_id += 1
                    tracks[tid] = {"bbox": bb, "last_seen": now, "last_identify": 0.0}
                    assigned.add(tid)
                    det_to_track.append((tid, bb))

            for tid, bb in det_to_track:
                tr = tracks.get(tid)
                if tr is None or (now - tr["last_identify"]) < identify_period:
                    continue

                x0, y0, x1, y1 = bb
                crop = img[y0:y1, x0:x1]
                if crop.size == 0:
                    continue

                ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    continue

                tr["last_identify"] = now
                try:
                    face_client.identify(tid, buf.tobytes())
                except Exception:
                    continue


def run_face_detection_consumer(store, face_client, stop):
    try:
        face_detection_consumer(store, face_client, stop)
    except Exception as e:
        print(f"Face detection consumer error: {e}")