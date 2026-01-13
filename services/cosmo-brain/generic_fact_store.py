# services/cosmo-brain/generic_fact_store.py
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

SUPPORTED_PREDICATES = {"likes", "dislikes", "prefers"}
_STRIP_CHARS = " \t\r\n\"'`.,!?;:()[]{}"


@dataclass
class Fact:
    fact_id: int
    subject_id: str
    predicate: str
    object_value: str
    tags: List[str]
    status: str
    source: str
    confidence: str
    created_ts: int
    updated_ts: int


class GenericFactStore:
    """
    Minimal generic fact store for Cosmo "hybrid memory".

    Stores normalized facts like:
      subject_id="fausto", predicate="likes", object_value="potato chips"

    Query helpers:
      - find_subjects(predicate, object_value): who likes X?
      - find_objects(subject_id, predicate): what does fausto like?
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS generic_facts (
                    fact_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject_id   TEXT NOT NULL,
                    predicate    TEXT NOT NULL,
                    object_value TEXT NOT NULL,
                    tags_json    TEXT NOT NULL DEFAULT '[]',
                    status       TEXT NOT NULL DEFAULT 'active',   -- active | retracted
                    source       TEXT NOT NULL DEFAULT 'explicit', -- explicit | inferred
                    confidence   TEXT NOT NULL DEFAULT 'explicit', -- explicit | high | medium | low
                    created_ts   INTEGER NOT NULL,
                    updated_ts   INTEGER NOT NULL
                );
                """
            )

            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_fact
                ON generic_facts(subject_id, predicate, object_value);
                """
            )

            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_subject_predicate_status
                ON generic_facts(subject_id, predicate, status);
                """
            )

            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_predicate_object_status
                ON generic_facts(predicate, object_value, status);
                """
            )

    # ---------- Normalization ----------

    @staticmethod
    def normalize_subject(subject_id: str) -> str:
        return (subject_id or "").strip(_STRIP_CHARS).strip().lower()

    @staticmethod
    def normalize_predicate(predicate: str) -> str:
        return (predicate or "").strip(_STRIP_CHARS).strip().lower()

    @staticmethod
    def normalize_object(object_value: str) -> str:
        return (object_value or "").strip(_STRIP_CHARS).strip().lower()

    # ---------- Writes ----------

    def remember(
        self,
        *,
        subject_id: str,
        predicate: str,
        object_value: str,
        tags: Optional[List[str]] = None,
        source: str = "explicit",
        confidence: str = "explicit",
    ) -> None:
        now = int(time.time())
        tags = tags or []

        subject_id = self.normalize_subject(subject_id)
        predicate = self.normalize_predicate(predicate)
        object_value = self.normalize_object(object_value)

        if predicate not in SUPPORTED_PREDICATES:
            raise ValueError(f"Unsupported predicate: {predicate}")
        if not subject_id or not object_value:
            raise ValueError("subject_id and object_value are required")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO generic_facts
                    (subject_id, predicate, object_value, tags_json, status, source, confidence, created_ts, updated_ts)
                VALUES
                    (?, ?, ?, ?, 'active', ?, ?, ?, ?)
                ON CONFLICT(subject_id, predicate, object_value)
                DO UPDATE SET
                    tags_json  = excluded.tags_json,
                    status     = 'active',
                    source     = excluded.source,
                    confidence = excluded.confidence,
                    updated_ts = excluded.updated_ts
                ;
                """,
                (
                    subject_id,
                    predicate,
                    object_value,
                    json.dumps(tags),
                    source,
                    confidence,
                    now,
                    now,
                ),
            )

    def retract(
        self,
        *,
        subject_id: str,
        predicate: str,
        object_value: str,
        source: str = "explicit",
        confidence: str = "explicit",
    ) -> None:
        now = int(time.time())

        subject_id = self.normalize_subject(subject_id)
        predicate = self.normalize_predicate(predicate)
        object_value = self.normalize_object(object_value)

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE generic_facts
                SET status='retracted', source=?, confidence=?, updated_ts=?
                WHERE subject_id=? AND predicate=? AND object_value=?;
                """,
                (source, confidence, now, subject_id, predicate, object_value),
            )

    # ---------- Reads ----------

    def list_facts(
        self,
        *,
        subject_id: str,
        predicate: Optional[str] = None,
        status: str = "active",
        limit: int = 50,
    ) -> List[Fact]:
        subject_id = self.normalize_subject(subject_id)
        status = (status or "active").strip().lower()
        limit = int(limit)

        params = [subject_id, status]
        where = "subject_id=? AND status=?"

        if predicate:
            where += " AND predicate=?"
            params.append(self.normalize_predicate(predicate))

        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT fact_id, subject_id, predicate, object_value, tags_json, status, source, confidence, created_ts, updated_ts
                FROM generic_facts
                WHERE {where}
                ORDER BY updated_ts DESC
                LIMIT ?;
                """,
                params,
            ).fetchall()

        out: List[Fact] = []
        for r in rows:
            out.append(
                Fact(
                    fact_id=int(r["fact_id"]),
                    subject_id=str(r["subject_id"]),
                    predicate=str(r["predicate"]),
                    object_value=str(r["object_value"]),
                    tags=list(json.loads(r["tags_json"])),
                    status=str(r["status"]),
                    source=str(r["source"]),
                    confidence=str(r["confidence"]),
                    created_ts=int(r["created_ts"]),
                    updated_ts=int(r["updated_ts"]),
                )
            )
        return out

    def find_subjects(
        self,
        *,
        predicate: str,
        object_value: str,
        status: str = "active",
        limit: int = 50,
    ) -> List[str]:
        predicate = self.normalize_predicate(predicate)
        object_value = self.normalize_object(object_value)
        status = (status or "active").strip().lower()
        limit = int(limit)

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT subject_id
                FROM generic_facts
                WHERE predicate=? AND object_value=? AND status=?
                ORDER BY updated_ts DESC
                LIMIT ?;
                """,
                (predicate, object_value, status, limit),
            ).fetchall()

        return [str(r["subject_id"]) for r in rows]

    def find_objects(
        self,
        *,
        subject_id: str,
        predicate: str,
        status: str = "active",
        limit: int = 50,
    ) -> List[str]:
        subject_id = self.normalize_subject(subject_id)
        predicate = self.normalize_predicate(predicate)
        status = (status or "active").strip().lower()
        limit = int(limit)

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT object_value
                FROM generic_facts
                WHERE subject_id=? AND predicate=? AND status=?
                ORDER BY updated_ts DESC
                LIMIT ?;
                """,
                (subject_id, predicate, status, limit),
            ).fetchall()

        return [str(r["object_value"]) for r in rows]
