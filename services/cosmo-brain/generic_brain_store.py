# services/cosmo-brain/generic_fact_store.py
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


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
      subject_id="fausto", predicate="likes", object_value="potato chips", tags=["food","snack"]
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

            # Prevent duplicates: one (subject, predicate, object_value) row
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

        # Normalize lightly (keep v0 simple)
        subject_id = subject_id.strip()
        predicate = predicate.strip().lower()
        object_value = object_value.strip().lower()

        if predicate not in {"likes", "dislikes", "prefers"}:
            raise ValueError(f"Unsupported predicate: {predicate}")

        with self._connect() as conn:
            # Upsert: if it already exists, reactivate it + update metadata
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
        subject_id = subject_id.strip()
        predicate = predicate.strip().lower()
        object_value = object_value.strip().lower()

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE generic_facts
                SET status='retracted', source=?, confidence=?, updated_ts=?
                WHERE subject_id=? AND predicate=? AND object_value=?;
                """,
                (source, confidence, now, subject_id, predicate, object_value),
            )

    # Convenience wrappers for our demo
    def remember_like(self, subject_id: str, thing: str) -> None:
        self.remember(
            subject_id=subject_id,
            predicate="likes",
            object_value=thing,
            tags=["food", "snack"],
            source="explicit",
            confidence="explicit",
        )

    def forget_like(self, subject_id: str, thing: str) -> None:
        self.retract(
            subject_id=subject_id,
            predicate="likes",
            object_value=thing,
            source="explicit",
            confidence="explicit",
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
        subject_id = subject_id.strip()
        params = [subject_id, status]
        where = "subject_id=? AND status=?"

        if predicate:
            where += " AND predicate=?"
            params.append(predicate.strip().lower())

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

        facts: List[Fact] = []
        for r in rows:
            facts.append(
                Fact(
                    fact_id=r["fact_id"],
                    subject_id=r["subject_id"],
                    predicate=r["predicate"],
                    object_value=r["object_value"],
                    tags=json.loads(r["tags_json"]),
                    status=r["status"],
                    source=r["source"],
                    confidence=r["confidence"],
                    created_ts=r["created_ts"],
                    updated_ts=r["updated_ts"],
                )
            )
        return facts

    def list_likes(self, subject_id: str) -> List[str]:
        facts = self.list_facts(subject_id=subject_id, predicate="likes", status="active")
        return [f.object_value for f in facts]
