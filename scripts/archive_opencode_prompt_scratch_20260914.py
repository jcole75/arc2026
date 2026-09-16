#!/usr/bin/env python3
"""Snapshot terminal GH200 task traces to the 8T volume with hash coverage."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from archive_opencode_prompt_capture_20260913 import (
    ALLOWED, ARCHIVE_BASE, HOST, KEY, REMOTE_BASE,
)


EXCLUDED_DIRS = ('.home', '.cache', '.local', '.config', '.venv', '.git',
                 'node_modules', '__pycache__')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_label_free_panel(bundle: Path) -> tuple[list[str], str]:
    path = bundle / 'challenges.json'
    challenges = json.loads(path.read_text())
    if not isinstance(challenges, dict) or len(challenges) != 30:
        raise ValueError('expected the frozen 30-task challenge mapping')
    for task in challenges.values():
        if not isinstance(task, dict) or not task.get('test'):
            raise ValueError('invalid test-input panel')
        if any(not isinstance(row, dict) or set(row) != {'input'} for row in task['test']):
            raise ValueError('test outputs cannot enter the scratch archive source panel')
    return list(challenges), sha(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id', choices=ALLOWED)
    args = parser.parse_args()
    run_id = args.run_id
    bundle = ARCHIVE_BASE / f'{run_id}_prepared/bundle'
    task_ids, challenges_sha256 = verify_label_free_panel(bundle)
    remote_run = f'{REMOTE_BASE}/{run_id}'
    remote_terminal = f'{remote_run}/TERMINAL'
    terminal = subprocess.run(
        ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
         HOST, 'test', '-f', remote_terminal], timeout=15,
    )
    if terminal.returncode != 0:
        raise RuntimeError('remote run has no terminal marker; do not snapshot active scratch')

    remote_scratch = f'{remote_run}/text/pilot/scratch'
    archive = ARCHIVE_BASE / f'{run_id}_capture_archive'
    snapshot = archive / 'scratch_all30'
    manifest = archive / 'SCRATCH_SHA256_MANIFEST.json'
    if manifest.exists():
        raise FileExistsError('scratch archive is already sealed')
    snapshot.mkdir(parents=True, exist_ok=True)
    exclusions = [f'--exclude={name}/' for name in EXCLUDED_DIRS]
    subprocess.run(
        ['rsync', '-a', '--partial', '--prune-empty-dirs', *exclusions,
         '-e', f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
         f'{HOST}:{remote_scratch}/', f'{snapshot}/'],
        check=True, timeout=1800,
    )
    observed = sorted(path.name.removeprefix('scratch_') for path in snapshot.glob('scratch_*')
                      if path.is_dir())
    unexpected = sorted(set(observed) - set(task_ids))
    if unexpected:
        raise ValueError(f'unexpected task scratch directories: {unexpected}')
    files = []
    for path in sorted(snapshot.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'symlink in scratch snapshot: {path}')
        if path.is_file():
            files.append({'path': str(path.relative_to(snapshot)),
                          'size': path.stat().st_size, 'sha256': sha(path)})
    receipt = {
        'schema': 'opencode-terminal-scratch-snapshot-v1',
        'run_id': run_id,
        'remote_source': remote_scratch,
        'remote_terminal': remote_terminal,
        'captured_unix': time.time(),
        'challenges_sha256': challenges_sha256,
        'planned_task_ids': task_ids,
        'observed_task_ids': observed,
        'missing_task_ids': [task_id for task_id in task_ids if task_id not in set(observed)],
        'excluded_recursive_dirs': EXCLUDED_DIRS,
        'file_count': len(files),
        'total_bytes': sum(row['size'] for row in files),
        'files': files,
        'note': 'Excluded runtime home/cache/config/vendor directories are audit gaps; task event logs and top-level solver artifacts are retained.',
    }
    manifest.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({key: receipt[key] for key in (
        'run_id', 'file_count', 'total_bytes', 'observed_task_ids', 'missing_task_ids')},
        sort_keys=True))


if __name__ == '__main__':
    main()
