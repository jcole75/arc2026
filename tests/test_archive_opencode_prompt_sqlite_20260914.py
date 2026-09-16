"""Regression test for preserving WAL/SHM evidence during integrity checks."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sqlite3
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from archive_opencode_prompt_sqlite_20260914 import integrity_check_disposable


def _hashes(directory: Path) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.glob('opencode.db*')}


def test_integrity_check_leaves_source_wal_sidecars_unchanged(tmp_path: Path) -> None:
    db = tmp_path / 'opencode.db'
    connection = sqlite3.connect(db)
    try:
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('CREATE TABLE trace (message TEXT)')
        connection.execute('INSERT INTO trace VALUES (?)', ('model reasoning',))
        connection.commit()
        before = _hashes(tmp_path)
        assert {'opencode.db', 'opencode.db-wal', 'opencode.db-shm'} <= before.keys()
        assert integrity_check_disposable(db) == 'ok'
        assert _hashes(tmp_path) == before
    finally:
        connection.close()
