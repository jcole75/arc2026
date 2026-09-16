#!/usr/bin/env python3
"""Wait for the selected fresh pairs and produce the sealed three-seed report."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
import traceback


ROOT = Path('/home/jcole75/arc2026')
DISPATCH = ROOT / 'docs/experiments/opencode_c15_rescue_replication_dispatch_20260915.json'
STATUS = ROOT / 'eval_out/opencode_c15_rescue_replication_postprocess_status.json'


def write(status: str, **extra) -> None:
    value = {'status': status, 'updated_unix': time.time(), **extra}
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(STATUS)


def main() -> None:
    try:
        write('waiting_for_selected_branch_dispatch')
        while not DISPATCH.is_file():
            time.sleep(15)
        dispatch = json.loads(DISPATCH.read_text())
        runs = dispatch.get('runs') or []
        if dispatch.get('status') != 'selected_branch_queued_not_scored' or len(runs) != 4:
            raise RuntimeError('invalid selected-branch dispatch receipt')
        run_ids = [str(row['run_id']) for row in runs]
        write('waiting_for_all_four_terminal_observers', branch=dispatch.get('branch'), run_ids=run_ids)
        while not all((ROOT / 'eval_out' / run_id / 'OBSERVER_TERMINAL.json').is_file()
                      for run_id in run_ids):
            time.sleep(15)
        write('sealing_three_seed_result', branch=dispatch.get('branch'), run_ids=run_ids)
        subprocess.run([
            str(ROOT / '.venv/bin/python'),
            str(ROOT / 'scripts/report_opencode_c15_rescue_replications_20260915.py'),
        ], cwd=ROOT, check=True)
        subprocess.run([
            str(ROOT / '.venv/bin/python'),
            str(ROOT / 'scripts/prepare_opencode_rescue_three_seed_pro_review_20260915.py'),
        ], cwd=ROOT, check=True)
        subprocess.run([
            'systemctl', '--user', 'restart', 'arc-opencode-encoding-dashboard-20260905.service',
        ], check=True)
        write(
            'three_seed_result_ready_for_gpt6_pro',
            branch=dispatch.get('branch'),
            result='docs/experiments/opencode_c15_rescue_three_seed_result_20260915.json',
            pro_packet=('docs/experiments/pro_reviews/'
                        '20260915_rescue_three_seed_adjudication/receipt.json'),
        )
    except Exception as exc:
        write('failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
