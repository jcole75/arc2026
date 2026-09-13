#!/usr/bin/python3
"""Bubblewrap launcher with read-only NumPy/SciPy for ARC code scoring.

The ARC harness still supplies the namespace, network isolation, runtime
mounts, and read-only task workspace. This launcher adds only trusted Python
packages that the workstation's system interpreter otherwise finds under the
user site directory, which Bubblewrap intentionally does not bind.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


BWRAP = '/usr/bin/bwrap'
SITE = Path('/home/jcole75/.local/lib/python3.12/site-packages')
PACKAGES = ('numpy', 'numpy.libs', 'scipy', 'scipy.libs')


def main() -> None:
    arguments = sys.argv[1:]
    if not (Path(BWRAP).is_file() and '--unshare-net' in arguments
            and '--die-with-parent' in arguments and '--clearenv' in arguments):
        raise SystemExit('ARC dependency launcher requires an isolated Bubblewrap command')
    for package in PACKAGES:
        if not (SITE / package).is_dir():
            raise SystemExit(f'required ARC sandbox package is missing: {package}')
    try:
        env_index = arguments.index('PYTHONPATH')
        assert arguments[env_index - 1] == '--setenv'
    except (ValueError, AssertionError):
        raise SystemExit('ARC Bubblewrap command lacks the expected PYTHONPATH')
    arguments[env_index + 1] += ':/opt/arc-site'
    additions = ['--dir', '/opt/arc-site']
    for package in PACKAGES:
        additions.extend(('--ro-bind', str(SITE / package), '/opt/arc-site/' + package))
    index = arguments.index('--clearenv')
    arguments[index:index] = additions
    os.execv(BWRAP, [BWRAP, *arguments])


if __name__ == '__main__':
    main()
