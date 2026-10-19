#!/usr/bin/env python3
"""Launch matched 9B dev32 only after a verified, terminal R41 update."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from rlvr_core import PYTHON, digest, read_json, write_json
from run_rlvr_harness_continuation_20260920 import gpu_idle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    with (args.output / 'bundle_verification.log').open('w') as log:
        subprocess.run(['sha256sum', '--check', 'SHA256SUMS'], cwd=args.bundle,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    campaign = args.pilot / 'work/campaign'
    update = campaign / 'update_001'
    write_json(args.output / 'STARTED.json', {'observed_unix': time.time(),
                                                'pilot': str(args.pilot),
                                                'bundle': str(args.bundle)})
    while True:
        terminal = read_json(campaign / 'TERMINAL') if (campaign / 'TERMINAL').exists() else {}
        if terminal:
            if terminal.get('phase') != 'completed' or terminal.get('completed_updates') != 1:
                write_json(args.output / 'STATUS.json', {'phase': 'blocked',
                    'reason': 'pilot ended without one verified update', 'pilot_terminal': terminal})
                return 2
            result = read_json(update / 'RESULT.json')
            adapter = update / 'policy_adapter'
            if (result.get('status') != 'PASS' or result.get('optimizer_updates') != 1
                    or result.get('full_gradient_coverage') is not True
                    or result.get('changed_adapter_tensors', 0) <= 0
                    or not (update / 'optimizer.pt').is_file()
                    or not (adapter / 'adapter_model.safetensors').is_file()
                    or digest(adapter / 'adapter_model.safetensors') != result.get('adapter_sha256')):
                write_json(args.output / 'STATUS.json', {'phase': 'blocked',
                    'reason': 'pilot adapter/optimizer/full-gradient receipt mismatch'})
                return 2
            active = subprocess.run(['systemctl', '--user', 'is-active',
                'arc2-rlvr-qwen35-9b-pilot-r41-20260923.service'],
                capture_output=True, text=True).stdout.strip() == 'active'
            if not active and gpu_idle():
                break
        write_json(args.output / 'STATUS.json', {'phase': 'waiting_for_verified_pilot',
            'pilot_phase': read_json(campaign / 'STATUS.json').get('phase'),
            'observed_unix': time.time()})
        time.sleep(10)
    plan = {'pilot_update': str(update), 'pilot_adapter_sha256': result['adapter_sha256'],
            'pilot_optimizer_sha256': result['optimizer_sha256'],
            'evaluation': 'fresh matched base versus trained on frozen disjoint dev32',
            'arm_budget_seconds': 3600, 'concurrency': 15,
            'holdout30_used': False, 'observed_unix': time.time()}
    write_json(args.output / 'PREDECESSOR.json', plan)
    command = [str(PYTHON), str(args.bundle / 'rlvr/run_rlvr_qwen35_matched_dev32_20260923.py'),
               '--bundle', str(args.bundle), '--output', str(args.output / 'dev32'),
               '--adapter', str(adapter), '--seconds', '3600', '--seed', '2026092305']
    write_json(args.output / 'COMMAND.json', command)
    write_json(args.output / 'STATUS.json', {'phase': 'evaluating', 'observed_unix': time.time()})
    with (args.output / 'evaluation.log').open('w') as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
    inner_result = args.output / 'dev32/RESULT.json'
    inner = read_json(inner_result) if inner_result.exists() else {}
    if completed.returncode or inner.get('status') != 'complete':
        inner_status = args.output / 'dev32/STATUS.json'
        write_json(args.output / 'STATUS.json', {'phase': 'failed',
            'returncode': completed.returncode,
            'inner_status': read_json(inner_status) if inner_status.exists() else {},
            'observed_unix': time.time()})
        return 1
    write_json(args.output / 'STATUS.json', {'phase': 'completed',
        'base_top2': inner['arms']['base']['correct_top2'],
        'trained_top2': inner['arms']['trained']['correct_top2'],
        'observed_unix': time.time()})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
