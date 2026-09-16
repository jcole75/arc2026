#!/usr/bin/env python3
"""Finalize the live isolation and queue its frozen replication branch."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
import traceback


ROOT = Path('/home/jcole75/arc2026')
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1'
STATUS = ROOT / 'eval_out/opencode_c15_rescue_only_postprocess_status.json'


def write(status: str, **extra) -> None:
    value = {'status': status, 'updated_unix': time.time(), **extra}
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(STATUS)


def main() -> None:
    try:
        terminal = ROOT / 'eval_out' / RUN_ID / 'OBSERVER_TERMINAL.json'
        write('waiting_for_terminal_observer', run_id=RUN_ID)
        while not terminal.is_file():
            time.sleep(15)
        write('sealing_same_seed_isolation', observer_terminal=str(terminal))
        subprocess.run([
            str(ROOT / '.venv/bin/python'),
            str(ROOT / 'scripts/finalize_opencode_c15_rescue_only_20260915.py'),
        ], cwd=ROOT, check=True)
        result = json.loads((
            ROOT / 'docs/experiments/opencode_c15_rescue_only_result_20260915.json'
        ).read_text())
        branch = result['replication_decision']['branch']
        if branch not in {'rescue_only_vs_on', 'on_vs_off'}:
            write('held_for_review', branch=branch,
                  reason=result['replication_decision']['reason'])
            return
        write('dispatching_preregistered_replication_branch', branch=branch)
        subprocess.run([
            str(ROOT / '.venv/bin/python'),
            str(ROOT / 'scripts/dispatch_opencode_c15_rescue_replications_20260915.py'),
        ], cwd=ROOT, check=True)
        subprocess.run([
            'systemctl', '--user', 'restart',
            'arc-opencode-encoding-dashboard-20260905.service',
        ], check=True)
        write(
            'replication_branch_queued', branch=branch,
            result='docs/experiments/opencode_c15_rescue_only_result_20260915.json',
            dispatch='docs/experiments/opencode_c15_rescue_replication_dispatch_20260915.json',
        )
    except Exception as exc:
        write('failed', error=f'{type(exc).__name__}: {exc}',
              traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
