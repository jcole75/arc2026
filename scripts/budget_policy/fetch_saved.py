#!/usr/bin/env python3
"""Read-only SSH copy of compact ARC-2 saved artifacts; no remote writes/jobs."""
from __future__ import annotations

import argparse
import io
import subprocess
import tarfile
from pathlib import Path

REMOTE = r'''
from pathlib import Path
import sys, tarfile
root = Path('/lambda/nfs/east-3/arc2026-drm/runs')
allowed = {'records.jsonl', 'submission.json', 'TEMPLATE_USED.txt',
           'SERVER_READY.txt', 'serve_check.txt'}
with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as archive:
    for folder in sorted(root.iterdir()):
        if (folder.is_symlink() or not folder.is_dir()
                or not folder.name.startswith(('direct_xhigh', 'second_guess_alt16k'))):
            continue
        for path in sorted(folder.iterdir()):
            if path.name in allowed and path.is_file() and not path.is_symlink():
                archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if any(part.startswith('arc3-') for part in args.out.parts):
        parser.error('protected destination')
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
         'ubuntu@192.222.56.189', 'python3 -'],
        input=REMOTE.encode(), stdout=subprocess.PIPE, check=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(result.stdout)) as archive:
        for member in archive:
            target = args.out / member.name
            if (not member.isfile() or target.resolve().is_relative_to(args.out.resolve()) is False
                    or any(part.startswith('arc3-') for part in Path(member.name).parts)):
                raise ValueError(f'unsafe archive member: {member.name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
    print(f'Copied {len(result.stdout):,} archive bytes to {args.out}; remote read only.')


if __name__ == '__main__':
    main()
