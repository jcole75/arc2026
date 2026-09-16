#!/usr/bin/env python3
"""Wait for the prompt observer, report it, and refresh the dashboard."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
import traceback


ROOT = Path('/home/jcole75/arc2026')
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_user_system_prompt_seed20260918_20260915_v1'
STATUS = ROOT / 'eval_out/opencode_user_system_prompt_postprocess_status.json'


def write(status: str, **extra) -> None:
    value = {'schema': 'opencode-user-system-prompt-postprocess-status-v1',
             'status': status, 'updated_unix': time.time(), **extra}
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, STATUS)


def main() -> None:
    try:
        terminal = ROOT / 'eval_out' / RUN_ID / 'OBSERVER_TERMINAL.json'
        write('waiting_for_terminal_observer', run_id=RUN_ID)
        while not terminal.is_file():
            time.sleep(15)
        write('generating_matched_result', run_id=RUN_ID)
        subprocess.run([str(ROOT / '.venv/bin/python'),
                        str(ROOT / 'scripts/report_opencode_user_system_prompt_20260915.py')],
                       cwd=ROOT, check=True)
        subprocess.run(['systemctl', '--user', 'restart',
                        'arc-opencode-encoding-dashboard-20260905.service'], check=True)
        write('terminal_result_published', run_id=RUN_ID,
              result='docs/experiments/opencode_user_system_prompt_result_20260915.json')
    except Exception as exc:
        write('failed', run_id=RUN_ID, error=f'{type(exc).__name__}: {exc}',
              traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
