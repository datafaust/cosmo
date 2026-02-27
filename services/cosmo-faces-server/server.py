# CURRENT SERVER CODE (with object detection toggle and cleanup)

import io
import os
import sqlite3
import threading
import argparse
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Response
from pydantic import BaseModel
from insightface.app import FaceAnalysis

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load env before reading toggles (so uvicorn-run respects config.env)
for fn in ("config.env", ".env"):
    fp = os.path.join(BASE_DIR, fn)
    if os.path.exists(fp):
        load_dotenv(fp, override=True)
        break


# ============================================================
# Object detection toggle (OFF by default)
#
# IMPORTANT:
# - If you run via `python server.py --enable-objects`, it will work.
# - If you run via `uvicorn server:app ...`, uvicorn won't pass extra args
#   to this module, so use env var instead:
#     set ENABLE_OBJECT_DETECT=1
#
# ============================================================

def _env_bool(name: str, default: str = "0") -> bool:
    v = os.getenv(name, default).strip().lower()
    return v in ("1", "true", "yes", "y", "on")

# Default enable state for uvicorn imports (env-based)
OBJECT_DETECT_ENABLED = _env_bool("ENABLE_OBJECT_DETECT", "0")

# CLI args (only meaningful when running `python server.py ...`)
ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--enable-objects", action="store_true", default=False)
ap.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
ap.add_argument("--port", type=int, default=int(os.getenv("PORT", "8008")))
_args, _unknown = ap.parse_known_args()

# If user ran `python server.py --enable-objects`, override env setting
if _args.enable_objects:
    OBJECT_DETECT_ENABLED = True

# --------- Object detection config ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OBJECT_MODEL_PATH = os.getenv(
    "OBJECT_MODEL_PATH",
    os.path.join(BASE_DIR, "models", "ssd_mobilenet_v2.tflite"),
)
OBJECT_SCORE_DEFAULT = float(os.getenv("OBJECT_SCORE_DEFAULT", "0.45"))
OBJECT_MAX_RESULTS_DEFAULT = int(os.getenv("OBJECT_MAX_RESULTS_DEFAULT", "10"))
FACE_MAX_RESULTS_DEFAULT = int(os.getenv("FACE_MAX_RESULTS_DEFAULT", "10"))

# Hardcoded allowlist for now (you can expand later)
OBJECT_ALLOWLIST = ["cat", "person", "sports ball", "cell phone", "phone", "cellphone"]

_object_detector = None
_object_lock = threading.Lock()

# Import mediapipe only if object detection is enabled
if OBJECT_DETECT_ENABLED:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

# --------- Face DB / embeddings ----------
DB_PATH = os.getenv("FACES_DB_PATH", os.path.join(BASE_DIR, "faces.db"))
EMB_DIM_DEFAULT = 512  # most InsightFace packs use 512-dim embeddings


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def db_connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


conn = db_connect()


def init_db():
    conn.execute(
        """
    CREATE TABLE IF NOT EXISTS people (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        centroid BLOB,
        dim INTEGER,
        created_at TEXT,
        updated_at TEXT
    );
    """
    )
    conn.execute(
        """
    CREATE TABLE IF NOT EXISTS embeddings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id INTEGER NOT NULL,
        vec BLOB NOT NULL,
        dim INTEGER NOT NULL,
        created_at TEXT,
        FOREIGN KEY(person_id) REFERENCES people(id)
    );
    """
    )
    conn.commit()


def upsert_person(name: str) -> int:
    row = conn.execute("SELECT id FROM people WHERE name=?", (name,)).fetchone()
    if row:
        return int(row[0])
    now = utc_now()
    conn.execute(
        "INSERT INTO people (name, centroid, dim, created_at, updated_at) VALUES (?, NULL, NULL, ?, ?)",
        (name, now, now),
    )
    conn.commit()
    return int(conn.execute("SELECT id FROM people WHERE name=?", (name,)).fetchone()[0])


def insert_embedding(person_id: int, vec: np.ndarray):
    vec = vec.astype(np.float32)
    conn.execute(
        "INSERT INTO embeddings (person_id, vec, dim, created_at) VALUES (?, ?, ?, ?)",
        (person_id, vec.tobytes(), int(vec.shape[0]), utc_now()),
    )
    conn.commit()


def recompute_centroid(person_id: int) -> Optional[np.ndarray]:
    rows = conn.execute("SELECT vec, dim FROM embeddings WHERE person_id=?", (person_id,)).fetchall()
    if not rows:
        return None

    vecs = []
    dim = int(rows[0][1])
    for blob, _dim in rows:
        v = np.frombuffer(blob, dtype=np.float32)
        vecs.append(v)

    M = np.stack(vecs, axis=0)  # (n, dim)
    c = M.mean(axis=0)
    c = c / (np.linalg.norm(c) + 1e-12)

    now = utc_now()
    conn.execute(
        "UPDATE people SET centroid=?, dim=?, updated_at=? WHERE id=?",
        (c.astype(np.float32).tobytes(), dim, now, person_id),
    )
    conn.commit()
    return c


def load_centroids():
    centroids = {}
    rows = conn.execute("SELECT name, centroid, dim FROM people WHERE centroid IS NOT NULL").fetchall()
    for name, blob, dim in rows:
        v = np.frombuffer(blob, dtype=np.float32)
        centroids[name] = v
    return centroids


# ---------- Face model ----------
face_app = FaceAnalysis(providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=-1, det_size=(320, 320))


def best_face_embedding(bgr_img: np.ndarray) -> Optional[np.ndarray]:
    faces = face_app.get(bgr_img)
    if not faces:
        return None

    best = None
    best_area = 0
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area > best_area:
            best_area = area
            best = f

    emb = getattr(best, "normed_embedding", None)
    if emb is None:
        emb = best.embedding
        emb = emb / (np.linalg.norm(emb) + 1e-12)
    return emb.astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


# ---------- API ----------
app = FastAPI(title="Cosmo Vision Server (Face ID + Object Detect)")


class IdentifyResponse(BaseModel):
    track_id: Optional[str] = None
    name: str
    score: float
    threshold: float
    is_known: bool


class ObjectDet(BaseModel):
    label: str
    score: float
    bbox_xyxy: List[int]  # [x0,y0,x1,y1] in pixels


class FaceDetectIdentifyDet(BaseModel):
    label: str
    score: float
    bbox_xyxy: List[int]  # [x0,y0,x1,y1] in pixels
    name: str
    threshold: float
    is_known: bool


def _face_bbox_xyxy(face, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
    fb = getattr(face, "bbox", None)
    if fb is None:
        return None
    x0, y0, x1, y1 = fb.astype(int)
    x0 = max(0, min(int(x0), w - 1))
    y0 = max(0, min(int(y0), h - 1))
    x1 = max(0, min(int(x1), w))
    y1 = max(0, min(int(y1), h))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _face_normed_embedding(face) -> Optional[np.ndarray]:
    emb = getattr(face, "normed_embedding", None)
    if emb is None:
        emb = getattr(face, "embedding", None)
        if emb is None:
            return None
        emb = emb / (np.linalg.norm(emb) + 1e-12)
    return emb.astype(np.float32)


def _identify_embedding(
    q: Optional[np.ndarray],
    *,
    threshold: float,
    centroids: Dict[str, np.ndarray],
) -> Tuple[str, float, bool]:
    best_name = "unknown"
    best_score = -1.0
    if q is not None and centroids:
        for name, c in centroids.items():
            s = cosine_sim(q, c)
            if s > best_score:
                best_score = s
                best_name = name
    is_known = best_score >= float(threshold)
    return (best_name if is_known else "unknown", float(best_score), bool(is_known))


@app.on_event("startup")
def _startup():
    init_db()

    global _object_detector
    if not OBJECT_DETECT_ENABLED:
        print("[OBJ] Disabled. Enable via: python server.py --enable-objects  OR  set ENABLE_OBJECT_DETECT=1")
        return

    if not os.path.exists(OBJECT_MODEL_PATH):
        _object_detector = None
        print(f"[OBJ] Enabled but model not found: {OBJECT_MODEL_PATH} (endpoint will 503)")
        return

    base = mp_python.BaseOptions(model_asset_path=OBJECT_MODEL_PATH)
    opts = mp_vision.ObjectDetectorOptions(
        base_options=base,
        running_mode=mp_vision.RunningMode.IMAGE,
        score_threshold=OBJECT_SCORE_DEFAULT,
        max_results=OBJECT_MAX_RESULTS_DEFAULT,
        category_allowlist=OBJECT_ALLOWLIST,  # start with ["cat"]
    )
    _object_detector = mp_vision.ObjectDetector.create_from_options(opts)
    print(f"[OBJ] Enabled. Model: {OBJECT_MODEL_PATH}")
    print(f"[OBJ] Allowlist: {OBJECT_ALLOWLIST}")


@app.post("/enroll")
async def enroll(
    name: str = Form(...),
    images: List[UploadFile] = File(...),
):
    person_id = upsert_person(name)

    ok = 0
    fail = 0
    for uf in images:
        data = await uf.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            fail += 1
            continue

        emb = best_face_embedding(bgr)
        if emb is None:
            fail += 1
            continue

        insert_embedding(person_id, emb)
        ok += 1

    centroid = recompute_centroid(person_id)
    if centroid is None:
        raise HTTPException(status_code=400, detail="No valid faces found in uploaded images.")

    return {
        "name": name,
        "person_id": person_id,
        "embeddings_added": ok,
        "failed": fail,
        "centroid_dim": int(centroid.shape[0]),
    }


@app.post("/identify", response_model=IdentifyResponse)
async def identify(
    image: UploadFile = File(...),
    track_id: Optional[str] = Form(None),
    threshold: float = Form(0.40),
):
    centroids = load_centroids()
    if not centroids:
        raise HTTPException(status_code=400, detail="No enrolled people. Call /enroll first.")

    data = await image.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if bgr is None:
        return IdentifyResponse(track_id=track_id, name="unknown", score=-1.0, threshold=float(threshold), is_known=False)

    q = best_face_embedding(bgr)
    if q is None:
        return IdentifyResponse(track_id=track_id, name="unknown", score=-1.0, threshold=float(threshold), is_known=False)

    best_name, best_score, is_known = _identify_embedding(q, threshold=float(threshold), centroids=centroids)
    return IdentifyResponse(
        track_id=track_id,
        name=best_name,
        score=float(best_score),
        threshold=float(threshold),
        is_known=is_known,
    )


@app.get("/people")
def people():
    rows = conn.execute("SELECT name, created_at, updated_at FROM people ORDER BY name").fetchall()
    return [{"name": r[0], "created_at": r[1], "updated_at": r[2]} for r in rows]


@app.post("/object/detect", response_model=List[ObjectDet])
async def object_detect(
    image: UploadFile = File(...),
    threshold: float = Form(OBJECT_SCORE_DEFAULT),
    max_results: int = Form(OBJECT_MAX_RESULTS_DEFAULT),
):
    """
    General object detection (currently allowlisted to ["cat"]).
    Returns pixel bboxes + score + label.
    Intended use: Pi sends a frame/crop; server returns detections.
    """
    if not OBJECT_DETECT_ENABLED:
        raise HTTPException(status_code=404, detail="Object detection disabled (enable via CLI/env).")

    if _object_detector is None:
        raise HTTPException(status_code=503, detail="Object detector not loaded (missing model file?).")

    data = await image.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return []

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    with _object_lock:
        result = _object_detector.detect(mp_image)

    out: List[ObjectDet] = []
    H, W = bgr.shape[:2]

    for det in (result.detections or []):
        if not det.categories:
            continue
        top = det.categories[0]
        label = (top.category_name or "").lower()
        score = float(top.score)

        # Defensive filtering (even though category_allowlist exists)
        if OBJECT_ALLOWLIST and label not in [x.lower() for x in OBJECT_ALLOWLIST]:
            continue
        if score < float(threshold):
            continue

        bb = det.bounding_box  # origin_x, origin_y, width, height (pixels)
        x0 = int(bb.origin_x)
        y0 = int(bb.origin_y)
        x1 = int(bb.origin_x + bb.width)
        y1 = int(bb.origin_y + bb.height)

        # clamp
        x0 = max(0, min(x0, W - 1))
        y0 = max(0, min(y0, H - 1))
        x1 = max(0, min(x1, W))
        y1 = max(0, min(y1, H))

        out.append(ObjectDet(label=label, score=score, bbox_xyxy=[x0, y0, x1, y1]))

    out.sort(key=lambda d: d.score, reverse=True)
    return out[: int(max_results)]


@app.post("/face/detect_identify", response_model=List[FaceDetectIdentifyDet])
async def face_detect_identify(
    image: UploadFile = File(...),
    threshold: float = Form(0.40),
    max_results: int = Form(FACE_MAX_RESULTS_DEFAULT),
):
    data = await image.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return []

    faces = face_app.get(bgr)
    if not faces:
        return []

    centroids = load_centroids()
    h, w = bgr.shape[:2]
    out: List[FaceDetectIdentifyDet] = []
    for face in faces:
        bbox = _face_bbox_xyxy(face, w, h)
        if bbox is None:
            continue
        name, score, is_known = _identify_embedding(
            _face_normed_embedding(face),
            threshold=float(threshold),
            centroids=centroids,
        )
        x0, y0, x1, y1 = bbox
        out.append(
            FaceDetectIdentifyDet(
                label=name,
                score=score,
                bbox_xyxy=[x0, y0, x1, y1],
                name=name,
                threshold=float(threshold),
                is_known=is_known,
            )
        )

    out.sort(key=lambda d: d.score, reverse=True)
    return out[: int(max_results)]


@app.get("/health")
def health():
    return Response(content="im healthy", media_type="text/plain")

if __name__ == "__main__":
    # Running as a script allows the CLI flag to work cleanly.
    import uvicorn

    print(f"[BOOT] OBJECT_DETECT_ENABLED={OBJECT_DETECT_ENABLED}")
    uvicorn.run("server:app", host=_args.host, port=_args.port, reload=False)
