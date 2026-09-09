#!/usr/bin/env python3
"""Keep multiprocessing sockets short without moving model/data temporary files."""
from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import runpy
import sys
import tempfile

import multiprocess


def main() -> None:
    runtime = Path('/run/user') / str(os.getuid())
    if not runtime.is_dir() or runtime.stat().st_uid != os.getuid():
        raise RuntimeError(f'User runtime directory unavailable: {runtime}')
    # Only the multiprocessing control socket is relocated. tempfile.gettempdir,
    # datasets caches, checkpoint paths and model offload settings stay unchanged.
    with tempfile.TemporaryDirectory(prefix='arc-nv-', dir=runtime) as ipc:
        for module in (multiprocessing, multiprocess):
            module.current_process()._config['tempdir'] = ipc
        if sys.argv[1:] == ['--self-test']:
            for module in (multiprocessing, multiprocess):
                with module.Manager() as manager:
                    state = manager.dict({'ipc_ok': True})
                    assert state['ipc_ok'] is True
                with module.Pool(2) as pool:
                    assert pool.map(abs, [-1, 2]) == [1, 2]
            print(json.dumps({'status': 'passed', 'ipc_directory': ipc,
                              'data_temp_directory': tempfile.gettempdir(),
                              'model_loaded': False}))
            return
        runner = Path(__file__).resolve().with_name('prepare_nvarc_uno_teacher_export_20260909.py')
        sys.path.insert(0, str(runner.parent))
        sys.argv[0] = str(runner)
        runpy.run_path(str(runner), run_name='__main__')


if __name__ == '__main__':
    main()
