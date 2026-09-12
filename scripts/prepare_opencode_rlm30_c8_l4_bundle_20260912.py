#!/usr/bin/env python3
"""Freeze an L4 transport bundle from the exact running GH200 c8 solver.

The archived GH200 command is copied byte-for-byte into COMMANDS.json.  No
solver source, challenge, prompt, or generation setting is changed here.
Provider dispatch is a separate step with its own budget and hardware checks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

RUN_ID = 'opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912'
RUNS = Path('/media/jcole75/8T/arc2026-runs')
SOURCE = RUNS / 'opencode_rlm30_c8_l4_bundle_copy_20260912'
COMMAND = RUNS / RUN_ID / 'text/command.json'
DEST = RUNS / 'opencode_rlm30_c8_l4_prepared_20260912'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if not SOURCE.is_dir() or not COMMAND.is_file() or DEST.exists():
        raise SystemExit('source/command missing or destination already exists')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    plan = json.loads((SOURCE / 'PLAN.json').read_text())
    challenges = json.loads((SOURCE / 'challenges.json').read_text())
    if (plan.get('run_id') != RUN_ID or plan.get('concurrency') != 8 or
            plan.get('task_count') != 30 or len(challenges) != 30 or
            sum(len(t['test']) for t in challenges.values()) != 40 or
            sha(SOURCE / 'challenges.json') != plan.get('challenge_sha256')):
        raise SystemExit('source is not the frozen c8 30-task/40-output panel')
    if any(any(set(row) != {'input'} for row in task['test'])
           for task in challenges.values()):
        raise SystemExit('test labels appeared in the transport bundle')
    argv = json.loads(COMMAND.read_text())
    if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
        raise SystemExit('archived command is not an argv list')
    sys.path.insert(0, str(SOURCE / 'scripts'))
    import run_rlm_vision_pair as pair
    expected = pair.generation_command(
        plan, plan['arms'][0], Path(plan['remote_output']) / 'text',
        Path(plan['remote_bundle']),
    )
    if argv != expected or argv[argv.index('--concurrency') + 1] != '8':
        raise SystemExit('archived command differs from frozen plan generation')
    bundle = DEST / 'bundle'
    shutil.copytree(SOURCE, bundle)
    (bundle / 'COMMANDS.json').write_text(json.dumps({
        'actual_argv': argv,
        'source_command_sha256': sha(COMMAND),
        'source_command_provenance': str(COMMAND),
    }, indent=2, sort_keys=True) + '\n')
    files = sorted(p for p in bundle.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(bundle)}\n' for p in files
    ))
    from launch_vast_l4_first_candidate_thinking_repair_20260910 import (
        validate_bundle, adapt_runner_argv,
    )
    frozen = validate_bundle(bundle, expected_run_id=RUN_ID)
    remote = '/workspace/arc2026-runs/opencode_rlm30_c8_l4_vast_20260912'
    adapted = adapt_runner_argv(
        frozen, remote_bundle=remote + '/bundle', remote_root=remote,
    )
    receipt = {
        'schema': 'opencode-rlm30-l4-transport-bundle-v1',
        'source_run_id': RUN_ID,
        'source_manifest_sha256': sha(SOURCE / 'SHA256SUMS'),
        'source_command_sha256': sha(COMMAND),
        'prepared_manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'prepared_plan_sha256': sha(bundle / 'PLAN.json'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'adapted_argv': adapted,
        'query_labels_deployed': False,
        'provider_dispatched': False,
    }
    (DEST / 'PREPARATION_RECEIPT.json').write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + '\n'
    )
    print(json.dumps({k: receipt[k] for k in (
        'source_run_id', 'prepared_manifest_sha256', 'challenge_sha256',
        'provider_dispatched',
    )}, sort_keys=True))


if __name__ == '__main__':
    main()
