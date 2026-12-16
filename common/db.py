"""SQLite 資料層（API 與排程器共用，只用標準函式庫）。"""
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

DATA_DIR = Path(os.environ.get("RLAB_DATA", "./data")).resolve()
RUNS_DIR = DATA_DIR / "runs"
DB_PATH = DATA_DIR / "rlab.db"

# queued → running → succeeded / failed / cancelled
# running 中按取消 → cancel_requested → cancelled
ACTIVE = ("queued", "running", "cancel_requested")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user         TEXT NOT NULL,
    env_id       TEXT NOT NULL,
    algo         TEXT NOT NULL,
    timesteps    INTEGER NOT NULL,
    seed         INTEGER NOT NULL,
    parent_id    INTEGER,
    note         TEXT DEFAULT '',
    status       TEXT NOT NULL DEFAULT 'queued',
    device       TEXT,
    runner_ref   TEXT,
    score        REAL,
    solved       INTEGER,
    error        TEXT,
    created_at   REAL NOT NULL,
    started_at   REAL,
    finished_at  REAL
);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_env_score ON runs(env_id, score);
"""


def init():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as c:
        c.executescript(SCHEMA)


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def now():
    return time.time()


def run_dir(run_id):
    return RUNS_DIR / str(run_id)


def row_to_dict(r):
    return dict(r) if r is not None else None
