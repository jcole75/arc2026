#!/usr/bin/env python3
"""Track conditional allocation arms to terminal, audited, host-scored evidence."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
import traceback


ROOT = Path('/home/jcole75/arc2026')
DISPATCH = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_dispatch_20260915.json'
STATUS = ROOT / 'eval_out/opencode_c15_task_allocation_postprocess_status.json'
WIRE = ROOT / 'docs/experiments/opencode_c15_task_allocation_wire_audit_20260915.json'
RESULT = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_result_20260915.json'


def write(status: str, **extra) -> None:
    value = {'schema': 'opencode-c15-task-allocation-postprocess-status-v1',
             'status': status, 'updated_unix': time.time(), **extra}
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(STATUS)


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f'expected JSON object: {path}')
    return value


def main() -> None:
    try:
        write('waiting_for_conditional_dispatch_receipt')
        while not DISPATCH.is_file():
            time.sleep(15)
        dispatch = read(DISPATCH)
        status = dispatch.get('status')
        if status == 'not_dispatched_transfer_gate_failed':
            write('not_run_transfer_gate_failed', dispatch_status=status)
            return
        rows = dispatch.get('runs') or []
        if status != 'four_preregistered_allocation_arms_queued_not_scored' or len(rows) != 4:
            raise RuntimeError('invalid allocation dispatch receipt')
        run_ids = [str(row['run_id']) for row in rows]
        write('waiting_for_all_four_terminal_observers', run_ids=run_ids)
        while not all((ROOT / 'eval_out' / run_id / 'OBSERVER_TERMINAL.json').is_file()
                      for run_id in run_ids):
            time.sleep(15)
        write('all_four_terminal_waiting_for_wire_audit', run_ids=run_ids)
        while True:
            try:
                wire = read(WIRE)
            except (OSError, ValueError, RuntimeError):
                time.sleep(15)
                continue
            if wire.get('status') == 'wire_mismatch':
                raise RuntimeError('paired forwarded-request wire audit failed')
            if wire.get('status') == 'both_pair_shared_task_payloads_match':
                break
            time.sleep(15)
        write('sealing_two_seed_allocation_result', run_ids=run_ids,
              wire_status=wire['status'])
        subprocess.run([
            str(ROOT / '.venv/bin/python'),
            str(ROOT / 'scripts/report_opencode_c15_task_allocation_pair_20260915.py'),
        ], cwd=ROOT, check=True)
        subprocess.run([
            'systemctl', '--user', 'restart',
            'arc-opencode-encoding-dashboard-20260905.service',
        ], check=True)
        result = read(RESULT)
        gate = ((result.get('aggregate') or {}).get('promotion_gate') or {})
        write('sealed_allocation_result_ready_for_decision', run_ids=run_ids,
              result_path=str(RESULT.relative_to(ROOT)),
              allocation_gate_passes=gate.get('passes'),
              selected_next_action=result.get('decision'))
    except Exception as exc:
        write('failed', error=f'{type(exc).__name__}: {exc}',
              traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
