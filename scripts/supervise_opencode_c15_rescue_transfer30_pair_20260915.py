#!/usr/bin/env python3
"""Track the transfer30 pair block to terminal host-scored evidence."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
import traceback

from observe_opencode_prompt_ablation_20260913 import capture_token_summary


ROOT = Path('/home/jcole75/arc2026')
DISPATCH = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_dispatch_20260915.json'
STATUS = ROOT / 'eval_out/opencode_c15_rescue_transfer30_pair_postprocess_status.json'
WIRE = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_wire_audit_20260915.json'


def write(status: str, **extra) -> None:
    value = {'status': status, 'updated_unix': time.time(), **extra}
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(STATUS)


def main() -> None:
    try:
        dispatch = json.loads(DISPATCH.read_text())
        runs = dispatch.get('runs') or []
        if dispatch.get('status') != 'four_preregistered_arms_queued_not_scored' or len(runs) != 4:
            raise RuntimeError('invalid transfer block dispatch receipt')
        run_ids = [str(row['run_id']) for row in runs]
        write('waiting_for_all_four_terminal_observers', run_ids=run_ids)
        while not all((ROOT / 'eval_out' / rid / 'OBSERVER_TERMINAL.json').is_file()
                      for rid in run_ids):
            time.sleep(15)
        write('recovering_per_task_token_usage', run_ids=run_ids)
        for run_id in run_ids:
            capture_token_summary(run_id, ROOT / 'eval_out' / run_id)
        write('all_four_terminal_waiting_for_wire_audit', run_ids=run_ids)
        while True:
            try:
                wire = json.loads(WIRE.read_text())
            except (OSError, ValueError):
                time.sleep(15)
                continue
            if wire.get('status') == 'wire_mismatch':
                raise RuntimeError('paired forwarded-request wire audit failed')
            if wire.get('status') == 'both_pair_first_waves_match':
                break
            time.sleep(15)
        write('sealing_two_seed_transfer_result', run_ids=run_ids,
              wire_status=wire['status'])
        subprocess.run([
            str(ROOT / '.venv/bin/python'),
            str(ROOT / 'scripts/report_opencode_c15_rescue_transfer30_pair_20260915.py'),
        ], cwd=ROOT, check=True)
        subprocess.run([
            'systemctl', '--user', 'restart',
            'arc-opencode-encoding-dashboard-20260905.service',
        ], check=True)
        result_path = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_result_20260915.json'
        result = json.loads(result_path.read_text())
        write('sealed_transfer_result_ready_for_decision', run_ids=run_ids,
              result_path=str(result_path.relative_to(ROOT)),
              transfer_gate_passes=result['aggregate']['promotion_gate']['passes'],
              selected_next_action=result['decision'])
    except Exception as exc:
        write('failed', error=f'{type(exc).__name__}: {exc}',
              traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
