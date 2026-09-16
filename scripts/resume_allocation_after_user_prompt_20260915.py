#!/usr/bin/env python3
"""Resume the frozen allocation dispatcher after the prompt arm releases GH200."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path('/home/jcole75/arc2026')
PROMPT_UNIT = 'arc-c15-user-system-prompt-s18.service'
DISPATCH_UNIT = 'arc-dispatch-c15-task-allocation-after-transfer-20260915.service'
REMOTE = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
RECEIPT = ROOT / 'eval_out/opencode_c15_task_allocation_resume_after_user_prompt.json'


def remote_state() -> str | None:
    result = subprocess.run(
        ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
         REMOTE, 'systemctl', '--user', 'is-active', PROMPT_UNIT],
        text=True, capture_output=True, timeout=20,
    )
    state = result.stdout.strip()
    return state if state in {'active', 'activating', 'deactivating', 'inactive', 'failed'} else None


def write_receipt(payload: dict) -> None:
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    temporary = RECEIPT.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, RECEIPT)


def main() -> None:
    started = time.time()
    while True:
        state = remote_state()
        write_receipt({
            'schema': 'opencode-allocation-resume-after-user-prompt-v1',
            'status': 'waiting_for_prompt_resource_release',
            'prompt_unit': PROMPT_UNIT,
            'prompt_unit_state': state,
            'allocation_dispatcher_unit': DISPATCH_UNIT,
            'started_unix': started,
            'updated_unix': time.time(),
        })
        if state in {'inactive', 'failed'}:
            break
        time.sleep(20)

    result = subprocess.run(
        ['systemctl', '--user', 'start', DISPATCH_UNIT],
        text=True, capture_output=True,
    )
    active = subprocess.run(
        ['systemctl', '--user', 'is-active', DISPATCH_UNIT],
        text=True, capture_output=True,
    ).stdout.strip()
    write_receipt({
        'schema': 'opencode-allocation-resume-after-user-prompt-v1',
        'status': 'allocation_dispatcher_resumed' if result.returncode == 0 and active == 'active'
                  else 'allocation_dispatcher_resume_failed',
        'prompt_unit': PROMPT_UNIT,
        'prompt_unit_state': state,
        'allocation_dispatcher_unit': DISPATCH_UNIT,
        'allocation_dispatcher_state': active,
        'systemctl_returncode': result.returncode,
        'systemctl_stderr': result.stderr.strip(),
        'started_unix': started,
        'updated_unix': time.time(),
    })
    raise SystemExit(0 if result.returncode == 0 and active == 'active' else 1)


if __name__ == '__main__':
    main()
