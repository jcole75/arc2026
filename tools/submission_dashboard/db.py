from __future__ import annotations

import sqlite3
from pathlib import Path


SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS submissions (
    ref INTEGER PRIMARY KEY,
    file_name TEXT NOT NULL,
    submitted_at_utc TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    public_score REAL,
    private_score REAL,
    monitored INTEGER NOT NULL DEFAULT 0,
    first_pending_at_utc TEXT,
    first_terminal_at_utc TEXT,
    runtime_lower_seconds REAL,
    runtime_upper_seconds REAL,
    refreshed_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS monitor_observations (
    id INTEGER PRIMARY KEY,
    submission_ref INTEGER NOT NULL,
    observed_at_utc TEXT NOT NULL,
    status TEXT NOT NULL,
    score REAL,
    elapsed_seconds REAL,
    source_path TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    excerpt TEXT NOT NULL,
    source_mentions INTEGER NOT NULL DEFAULT 1,
    UNIQUE(submission_ref, observed_at_utc, status, score, elapsed_seconds),
    FOREIGN KEY(submission_ref) REFERENCES submissions(ref)
);
CREATE TABLE IF NOT EXISTS monitor_sources (
    path TEXT PRIMARY KEY,
    source_kind TEXT NOT NULL,
    archived INTEGER NOT NULL,
    scanned_at_utc TEXT NOT NULL,
    relevant_records INTEGER NOT NULL DEFAULT 0,
    observations_found INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS monitor_references (
    submission_ref INTEGER NOT NULL,
    source_path TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    archived INTEGER NOT NULL,
    mentions INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY(submission_ref, source_path),
    FOREIGN KEY(submission_ref) REFERENCES submissions(ref)
);
CREATE TABLE IF NOT EXISTS runtime_bound_evidence (
    id INTEGER PRIMARY KEY,
    submission_ref INTEGER NOT NULL,
    observed_at_utc TEXT NOT NULL,
    lower_seconds REAL NOT NULL,
    upper_seconds REAL NOT NULL,
    source_path TEXT NOT NULL,
    excerpt TEXT NOT NULL,
    UNIQUE(submission_ref, observed_at_utc, lower_seconds, upper_seconds),
    FOREIGN KEY(submission_ref) REFERENCES submissions(ref)
);
CREATE INDEX IF NOT EXISTS idx_observations_ref_time
    ON monitor_observations(submission_ref, observed_at_utc);
CREATE INDEX IF NOT EXISTS idx_submissions_score ON submissions(public_score);
CREATE INDEX IF NOT EXISTS idx_submissions_date ON submissions(submitted_at_utc);
"""


def connect(path: str | Path, *, readonly: bool = False) -> sqlite3.Connection:
    path = Path(path).resolve()
    if readonly:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def initialize(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
