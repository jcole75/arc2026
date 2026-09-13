#!/usr/bin/env python3
"""Freeze a label-free four-L4 transport bundle from the queued GH200 c16 arm.

This preserves the challenge, solver source, prompt and generation settings.
The L4 server and filesystem transport are adapted separately. The planned
GH200 argv must be compared with its actual command receipt before L4 dispatch.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


RUN_ID = 'opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4'
L4_RUN_ID = 'opencode_rlm30_c16_l4_vast_20260913'
RUNS = Path('/media/jcole75/8T/arc2026-runs')
SOURCE = RUNS / f'{RUN_ID}_prepared/bundle'
DEST = RUNS / 'opencode_rlm30_c16_l4_prepared_20260913'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if DEST.exists():
        raise SystemExit('refusing to overwrite prepared L4 transport bundle')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    plan = json.loads((SOURCE / 'PLAN.json').read_text())
    challenges = json.loads((SOURCE / 'challenges.json').read_text())
    assert plan['run_id'] == RUN_ID and plan['concurrency'] == 16
    assert plan['root_context_size'] == 65536 and plan['server_context_limit'] == 262144
    assert plan['task_count'] == len(challenges) == 30 and plan['query_count'] == 43
    assert plan['external_budget_seconds'] == 3600 and plan['seed'] == 20260910
    assert sha(SOURCE / 'challenges.json') == plan['challenge_sha256']
    assert all(all(set(q) == {'input'} for q in task['test'])
               for task in challenges.values())
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SOURCE / 'scripts'))
    import run_rlm_vision_pair as pair
    pair.validate_public_inputs(plan, SOURCE)
    intended = pair.generation_command(plan, plan['arms'][0],
                                       Path(plan['remote_output']) / 'text',
                                       Path(plan['remote_bundle']))
    assert intended[intended.index('--concurrency') + 1] == '16'
    bundle = DEST / 'bundle'
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    (bundle / 'COMMANDS.json').write_text(json.dumps({
        'argv': intended,
        'status': 'planned_from_frozen_GH200_bundle; not actual GH200 invocation',
        'must_match_actual_GH200_command_before_L4_dispatch': True,
        'source_plan_sha256': sha(SOURCE / 'PLAN.json'),
    }, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').unlink()
    files = sorted(path for path in bundle.rglob('*')
                   if path.is_file() and '__pycache__' not in path.parts
                   and path.suffix not in ('.pyc', '.pyo'))
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n' for path in files))
    from launch_vast_l4_first_candidate_thinking_repair_20260910 import (
        adapt_runner_argv, validate_bundle,
    )
    frozen = validate_bundle(bundle, expected_run_id=RUN_ID)
    remote = f'/workspace/arc2026-runs/{L4_RUN_ID}'
    adapted = adapt_runner_argv(frozen, remote_bundle=remote + '/bundle',
                                remote_root=remote)
    assert adapted[adapted.index('--concurrency') + 1] == '16'
    assert adapted[adapted.index('--context-size') + 1] == '65536'
    receipt = {
        'schema': 'opencode-rlm30-c16-l4-transport-bundle-v1',
        'source_run_id': RUN_ID, 'l4_run_id': L4_RUN_ID,
        'source_manifest_sha256': sha(SOURCE / 'SHA256SUMS'),
        'prepared_manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'prepared_plan_sha256': sha(bundle / 'PLAN.json'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'intended_gh200_argv_sha256': hashlib.sha256(json.dumps(
            intended, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        'actual_gh200_argv_verified': False,
        'adapted_l4_argv': adapted,
        'query_labels_deployed': False, 'provider_dispatched': False,
    }
    (DEST / 'PREPARATION_RECEIPT.json').write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: receipt[k] for k in (
        'source_run_id', 'l4_run_id', 'prepared_manifest_sha256',
        'challenge_sha256', 'actual_gh200_argv_verified',
        'provider_dispatched')}, sort_keys=True))


if __name__ == '__main__':
    main()
