#!/usr/bin/env python3
"""Match the frozen feedback arms' first model requests by task, not arrival."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess

from scripts.verify_opencode_c15_tool_visibility_payload_20260914 import EXTRACT, matched_initial_requests


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    'control': 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1',
    'treatment': 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_treatment_20260914_v1',
}
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
OUTPUT = ROOT / 'docs/experiments/opencode_inline_feedback_initial_payload_20260914.json'


def initial_requests(run_id: str) -> list[dict]:
    # The first c15 wave occupies the initial small capture prefix. Reading a
    # bounded prefix avoids an archive scan while treatment inference runs.
    extract = EXTRACT.replace('[:128]', '[:40]')
    remote_command = shlex.join(['python3', '-c', extract,
                                  f'{REMOTE_ROOT}/{run_id}/text/http_capture'])
    raw = subprocess.check_output([
        'ssh', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
        '-o', 'ConnectTimeout=8', 'ubuntu@192.222.56.189', remote_command,
    ], text=True, timeout=40)
    return [json.loads(line) for line in raw.splitlines() if line]


def main() -> None:
    control = initial_requests(RUNS['control'])
    treatment = initial_requests(RUNS['treatment'])
    pairs = matched_initial_requests(control, treatment)
    if len(pairs) < 15:
        raise ValueError(f'first-wave payload coverage incomplete: {len(pairs)}/15')
    differing_tools = [a['first_user_sha256'] for a, b in pairs
                       if a['tool_schema_sha256'] != b['tool_schema_sha256']
                       or a['tools'] != b['tools']]
    if differing_tools:
        raise ValueError(f'first-wave tool schemas differ on {len(differing_tools)} tasks')
    receipt = {
        'schema': 'opencode-inline-feedback-initial-payload-v1',
        'run_ids': RUNS,
        'control_initial_requests_in_prefix': len(control),
        'treatment_initial_requests_in_prefix': len(treatment),
        'matched_initial_task_count': len(pairs),
        'identical_non_tool_payload_and_tool_schemas': True,
        'first_user_sha256': [a['first_user_sha256'] for a, _ in pairs],
        'control_request_sha256': [a['request_sha256'] for a, _ in pairs],
        'treatment_request_sha256': [b['request_sha256'] for _, b in pairs],
        'capture_prefix_limit': 40,
        'limits': 'Initial requests only. Later histories may diverge; no query labels read.',
    }
    OUTPUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
