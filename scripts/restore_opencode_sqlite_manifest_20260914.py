#!/usr/bin/env python3
"""Restore a terminal SQLite trace tree to its original sealed manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from archive_opencode_prompt_capture_20260913 import (
    ALLOWED, ARCHIVE_BASE, HOST, KEY, REMOTE_BASE,
)
from archive_opencode_prompt_scratch_20260914 import sha


INCLUDE = (
    '--include=scratch_*/',
    '--include=scratch_*/.local/',
    '--include=scratch_*/.local/share/',
    '--include=scratch_*/.local/share/opencode/',
    '--include=scratch_*/.local/share/opencode/opencode.db*',
    '--exclude=*',
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id', choices=ALLOWED)
    args = parser.parse_args()
    run_id = args.run_id
    archive = ARCHIVE_BASE / f'{run_id}_capture_archive'
    manifest = json.loads((archive / 'SQLITE_SHA256_MANIFEST.json').read_text())
    if manifest.get('run_id') != run_id or manifest.get('schema') != 'opencode-terminal-sqlite-snapshot-v1':
        raise ValueError('manifest identity mismatch')
    remote_run = f'{REMOTE_BASE}/{run_id}'
    remote_source = f'{remote_run}/text/pilot/scratch'
    if manifest.get('remote_source') != remote_source:
        raise ValueError('manifest source mismatch')
    terminal = subprocess.run(
        ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
         HOST, 'test', '-f', f'{remote_run}/TERMINAL'], timeout=15,
    )
    if terminal.returncode != 0:
        raise RuntimeError('remote source is not terminal')
    target = archive / 'sqlite_all30'
    # A previous seal can make the directory unwritable; reopen only this
    # dedicated local archive tree while restoring from its pinned source.
    for path in sorted(target.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'symlink in local archive: {path}')
        if path.is_dir():
            path.chmod(0o755)
        elif path.is_file():
            path.chmod(0o644)
    target.chmod(0o755)
    subprocess.run(
        ['rsync', '-a', '--checksum', '--prune-empty-dirs', '--partial', *INCLUDE,
         '-e', f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
         f'{HOST}:{remote_source}/', f'{target}/'],
        check=True, timeout=1800,
    )
    expected = {row['path']: row for row in manifest['files']}
    actual = {str(path.relative_to(target)): path for path in target.rglob('*') if path.is_file()}
    if actual.keys() != expected.keys():
        raise ValueError({'missing': sorted(expected.keys() - actual.keys()),
                          'extra': sorted(actual.keys() - expected.keys())})
    for name, path in actual.items():
        row = expected[name]
        if path.stat().st_size != row['size'] or sha(path) != row['sha256']:
            raise ValueError(f'archive differs from original manifest: {name}')
    for path in sorted(target.rglob('*'), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    target.chmod(0o555)
    print(json.dumps({'run_id': run_id, 'verified_files': len(expected),
                      'restored_to_original_manifest': True, 'read_only': True}, sort_keys=True))


if __name__ == '__main__':
    main()
