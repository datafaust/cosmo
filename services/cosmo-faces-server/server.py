import io
import sqlite3
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import cv2
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from pydantic import BaseModel

from insightface.app import FaceAnalysis


DB_PATH = "faces.db"
EMB_DIM_DEFAULT = 512  # most InsightFace packs use 512-dim embeddings

# ---------- DB ----------
def utc_now():
    return datetime.now(timezone.utc).isoformat()

def db_connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn

conn = db_connect()

def init_db():
    conn.execute("""
    CREATE TABLE IF NOT EXISTS people (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        centroid BLOB,
        dim INTEGER,
        created_at TEXT,
        updated_at TEXT
    );
    """)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS embeddings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id INTEGER NOT NULL,
        vec BLOB NOT NULL,
        dim INTEGER NOT NULL,
        created_at TEXT,
        FOREIGN KEY(person_id) REFERENCES people(id)
    );
    """)
    conn.commit()

def upsert_person(name: str) -> int:
    row = conn.execute("SELECT id FROM people WHERE name=?", (name,)).fetchone()
    if row:
        return int(row[0])
    now = utc_now()
    conn.execute(
        "INSERT INTO people (name, centroid, dim, created_at, updated_at) VALUES (?, NULL, NULL, ?, ?)",
        (name, now, now)
    )
    conn.commit()
    return int(conn.execute("SELECT id FROM people WHERE name=?", (name,)).fetchone()[0])

def insert_embedding(person_id: int, vec: np.ndarray):
    vec = vec.astype(np.float32)
    conn.execute(
        "INSERT INTO embeddings (person_id, vec, dim, created_at) VALUES (?, ?, ?, ?)",
        (person_id, vec.tobytes(), int(vec.shape[0]), utc_now())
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
    # normalize centroid
    c = c / (np.linalg.norm(c) + 1e-12)

    now = utc_now()
    conn.execute(
        "UPDATE people SET centroid=?, dim=?, updated_at=? WHERE id=?",
        (c.astype(np.float32).tobytes(), dim, now, person_id)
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


# ---------- Model ----------
# CPU-only provider (no GPU)
face_app = FaceAnalysis(providers=["CPUExecutionProvider"])
# det_size smaller = faster. This is inside your crop, so 320 is plenty.
face_app.prepare(ctx_id=-1, det_size=(320, 320))

def best_face_embedding(bgr_img: np.ndarray) -> Optional[np.ndarray]:
    faces = face_app.get(bgr_img)
    if not faces:
        return None
    # choose largest face by bbox area
    best = None
    best_area = 0
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area > best_area:
            best_area = area
            best = f

    # InsightFace exposes normed_embedding; if not present, normalize embedding
    emb = getattr(best, "normed_embedding", None)
    if emb is None:
        emb = best.embedding
        emb = emb / (np.linalg.norm(emb) + 1e-12)
    return emb.astype(np.float32)

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    # if both are unit vectors, cosine similarity is dot product
    return float(np.dot(a, b))


# ---------- API ----------
app = FastAPI(title="Cosmo Face Server")

class IdentifyResponse(BaseModel):
    track_id: Optional[str] = None
    name: str
    score: float
    threshold: float
    is_known: bool

@app.on_event("startup")
def _startup():
    init_db()

@app.post("/enroll")
async def enroll(
    name: str = Form(...),
    images: List[UploadFile] = File(...),
):
    """
    Enroll/update a person from multiple cropped face images.
    Stores all embeddings + recomputes centroid template.
    """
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
    """
    Identify a cropped face image against enrolled centroids.
    For robotics: never hard-fail on common misses. Return unknown instead.
    """
    centroids = load_centroids()
    if not centroids:
        # Still a true configuration problem
        raise HTTPException(status_code=400, detail="No enrolled people. Call /enroll first.")

    data = await image.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    # If the image can't be decoded, treat as unknown (not an error)
    if bgr is None:
        return IdentifyResponse(
            track_id=track_id,
            name="unknown",
            score=-1.0,
            threshold=float(threshold),
            is_known=False,
        )

    q = best_face_embedding(bgr)

    # If no face found in the crop, treat as unknown (not an error)
    if q is None:
        return IdentifyResponse(
            track_id=track_id,
            name="unknown",
            score=-1.0,
            threshold=float(threshold),
            is_known=False,
        )

    best_name = "unknown"
    best_score = -1.0
    for name, c in centroids.items():
        s = cosine_sim(q, c)
        if s > best_score:
            best_score = s
            best_name = name

    is_known = best_score >= float(threshold)
    return IdentifyResponse(
        track_id=track_id,
        name=best_name if is_known else "unknown",
        score=float(best_score),
        threshold=float(threshold),
        is_known=is_known,
    )


@app.get("/people")
def people():
    rows = conn.execute("SELECT name, created_at, updated_at FROM people ORDER BY name").fetchall()
    return [{"name": r[0], "created_at": r[1], "updated_at": r[2]} for r in rows]
