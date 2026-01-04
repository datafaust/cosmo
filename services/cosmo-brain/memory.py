import sqlite3
from dataclasses import dataclass
from typing import Optional
from datetime import datetime, timezone

@dataclass
class PersonState:
    person_id: str
    last_seen_ts: Optional[int] = None
    last_greeted_ts: Optional[int] = None

def now_ts() -> int:
    return int(datetime.now(timezone.utc).timestamp())

def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn

def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        '''
        CREATE TABLE IF NOT EXISTS persons (
          person_id TEXT PRIMARY KEY,
          last_seen_ts INTEGER,
          last_greeted_ts INTEGER
        );

        CREATE TABLE IF NOT EXISTS task_log (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          task_name TEXT NOT NULL,
          person_id TEXT,
          ts INTEGER NOT NULL,
          meta_json TEXT
        );
        '''
    )
    conn.commit()

def get_person(conn: sqlite3.Connection, person_id: str) -> PersonState:
    row = conn.execute(
        "SELECT person_id, last_seen_ts, last_greeted_ts FROM persons WHERE person_id=?",
        (person_id,)
    ).fetchone()
    if not row:
        return PersonState(person_id=person_id)
    return PersonState(person_id=row[0], last_seen_ts=row[1], last_greeted_ts=row[2])

def upsert_person(conn: sqlite3.Connection, state: PersonState) -> None:
    conn.execute(
        '''
        INSERT INTO persons(person_id, last_seen_ts, last_greeted_ts)
        VALUES (?, ?, ?)
        ON CONFLICT(person_id) DO UPDATE SET
          last_seen_ts=excluded.last_seen_ts,
          last_greeted_ts=excluded.last_greeted_ts
        ''',
        (state.person_id, state.last_seen_ts, state.last_greeted_ts)
    )
    conn.commit()

def log_task(conn: sqlite3.Connection, task_name: str, ts: int, person_id: str | None = None, meta_json: str | None = None) -> None:
    conn.execute(
        "INSERT INTO task_log(task_name, person_id, ts, meta_json) VALUES (?,?,?,?)",
        (task_name, person_id, ts, meta_json)
    )
    conn.commit()
