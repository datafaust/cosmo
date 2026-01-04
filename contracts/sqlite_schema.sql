-- SQLite schema (v1) for cosmo-brain task memory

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
