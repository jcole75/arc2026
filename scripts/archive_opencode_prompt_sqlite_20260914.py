#!/usr/bin/env python3
"""Hash-seal terminal OpenCode task SQLite traces excluded from scratch archive."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import time

from archive_opencode_prompt_capture_20260913 import (
    ALLOWED, ARCHIVE_BASE, HOST, KEY, REMOTE_BASE,
)
from archive_opencode_prompt_scratch_20260914 import sha, verify_label_free_panel


def integrity_check_disposable(db: Path) -> str:
    """Check a writable copy; SQLite may checkpoint even nominally read-only WALs."""
    with tempfile.TemporaryDirectory(prefix='opencode-sqlite-check-') as temp:
        copy = Path(temp) / 'opencode.db'
        for source in db.parent.glob('opencode.db*'):
            shutil.copy2(source, Path(temp) / source.name)
        with sqlite3.connect(copy) as connection:
            return connection.execute('PRAGMA integrity_check').fetchone()[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id', choices=ALLOWED)
    args = parser.parse_args()
    run_id = args.run_id
    bundle = ARCHIVE_BASE / f'{run_id}_prepared/bundle'
    task_ids, challenges_sha256 = verify_label_free_panel(bundle)
    remote_run = f'{REMOTE_BASE}/{run_id}'
    terminal = subprocess.run(
        ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
         HOST, 'test', '-f', f'{remote_run}/TERMINAL'], timeout=15,
    )
    if terminal.returncode != 0:
        raise RuntimeError('remote run has no terminal marker; do not copy active SQLite')
    archive = ARCHIVE_BASE / f'{run_id}_capture_archive'
    target = archive / 'sqlite_all30'
    manifest = archive / 'SQLITE_SHA256_MANIFEST.json'
    if manifest.exists():
        raise FileExistsError('SQLite archive is already sealed')
    target.mkdir(parents=True, exist_ok=True)
    remote_scratch = f'{remote_run}/text/pilot/scratch'
    include = [
        '--include=scratch_*/',
        '--include=scratch_*/.local/',
        '--include=scratch_*/.local/share/',
        '--include=scratch_*/.local/share/opencode/',
        '--include=scratch_*/.local/share/opencode/opencode.db*',
        '--exclude=*',
    ]
    subprocess.run(
        ['rsync', '-a', '--prune-empty-dirs', '--partial', *include,
         '-e', f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
         f'{HOST}:{remote_scratch}/', f'{target}/'],
        check=True, timeout=1800,
    )
    observed = sorted(path.name.removeprefix('scratch_') for path in target.glob('scratch_*')
                      if (path / '.local/share/opencode/opencode.db').is_file())
    if set(observed) - set(task_ids):
        raise ValueError('unexpected task ID in SQLite archive')
    integrity = {}
    for task_id in observed:
        db = target / f'scratch_{task_id}/.local/share/opencode/opencode.db'
        # Even a read-only SQLite connection can update WAL shared-memory
        # metadata. Verify a disposable copy, never the evidence archive.
        integrity[task_id] = integrity_check_disposable(db)
    if any(result != 'ok' for result in integrity.values()):
        raise ValueError(f'SQLite integrity failed: {integrity}')
    files = []
    for path in sorted(target.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'symlink in SQLite archive: {path}')
        if path.is_file():
            if not path.name.startswith('opencode.db'):
                raise ValueError(f'unexpected file in SQLite archive: {path}')
            files.append({'path': str(path.relative_to(target)),
                          'size': path.stat().st_size, 'sha256': sha(path)})
    receipt = {
        'schema': 'opencode-terminal-sqlite-snapshot-v1',
        'run_id': run_id, 'remote_source': remote_scratch,
        'captured_unix': time.time(), 'challenges_sha256': challenges_sha256,
        'planned_task_ids': task_ids, 'observed_task_ids': observed,
        'missing_task_ids': [task_id for task_id in task_ids if task_id not in set(observed)],
        'integrity_check': integrity, 'file_count': len(files),
        'total_bytes': sum(row['size'] for row in files), 'files': files,
        'note': ('Per-task SQLite DB and WAL/SHM only; no cache or unrelated home files. '
                 'The sealed tree is made filesystem-read-only. Analyze a separate '
                 'writable copy because even SELECT/PRAGMA on a WAL DB can checkpoint '
                 'or remove sidecars when SQLite is opened read-write.'),
    }
    manifest.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    for path in sorted(target.rglob('*'), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    target.chmod(0o555)
    print(json.dumps({key: receipt[key] for key in
                      ('run_id', 'file_count', 'total_bytes', 'missing_task_ids')}, sort_keys=True))


if __name__ == '__main__':
    main()
