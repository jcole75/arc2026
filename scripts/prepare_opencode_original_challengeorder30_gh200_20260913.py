#!/usr/bin/env python3
"""Queue an original-policy, challenge-order control after the active SJF run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path('/media/jcole75/8T/arc2026-runs')
SOURCE_ID = 'opencode_original_n30_disjoint_seed20260913_20260913'
RUN_ID = 'opencode_original_n30_challengeorder_20260913'
SOURCE = ROOT / f'{SOURCE_ID}_prepared' / 'bundle'
DEST = ROOT / f'{RUN_ID}_prepared'
BUNDLE = DEST / 'bundle'
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs') / RUN_ID


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    assert not DEST.exists(), 'use a fresh immutable run ID'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / 'PLAN.json').read_text())
    assert source_plan['run_id'] == SOURCE_ID
    assert source_plan['arms'] == [{'name': 'original', 'policy': 'original', 'vision': False}]
    assert source_plan['concurrency'] == 15 and source_plan['root_context_size'] == 65536
    assert source_plan['seed'] == 20260910 and source_plan['task_count'] == 30
    assert source_plan['query_count'] == 43
    shutil.copytree(SOURCE, BUNDLE, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    policy = BUNDLE / 'scripts/opencode_matched_eval_policy.py'
    original = policy.read_text()
    needle = '    run.extend(_original_argv() if policy == "original" else _rlm_argv())\n    return run\n'
    replacement = (
        '    run.extend(_original_argv() if policy == "original" else _rlm_argv())\n'
        '    if policy == "original" and plan.get("comparison_job_order") == "challenge":\n'
        '        index = run.index("--job-order")\n'
        '        assert run[index + 1] == "visible-sjf"\n'
        '        del run[index:index + 2]  # native default is frozen challenge order\n'
        '    return run\n'
    )
    assert original.count(needle) == 1
    policy.write_text(original.replace(needle, replacement))
    plan = dict(source_plan)
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(REMOTE), 'remote_bundle': str(REMOTE / 'bundle'),
        'container': 'arc-original-challengeorder30-20260913',
        'predecessor': str(Path(source_plan['remote_output'])),
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_ID, 'source_bundle': str(SOURCE),
        'comparison_job_order': 'challenge',
        'comparison_scope': ('Same public-evaluation challenge bytes/order, seed, model, concurrency, '
                             'context and charged 3600-second budget as the disjoint RLM and SJF original '
                             'runs; original solver and normal stage/rescue limits preserved. Only the '
                             'original scheduler changes from visible-sjf to native challenge order.'),
        'purpose': 'Scheduler-controlled original OpenCode comparison against RLM disjoint30',
        'query_labels_deployed': False, 'query_outputs_on_remote': False,
    })
    (BUNDLE / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (BUNDLE / 'SHA256SUMS').unlink()
    sys.path.insert(0, str(BUNDLE / 'scripts'))
    import run_rlm_vision_pair as pair
    pair.validate_public_inputs(plan, BUNDLE)
    command = pair.generation_command(plan, plan['arms'][0], REMOTE / 'original', REMOTE / 'bundle')
    assert '--job-order' not in command
    assert command[command.index('--concurrency') + 1] == '15'
    assert command[command.index('--context-size') + 1] == '65536'
    files = sorted(path for path in BUNDLE.rglob('*') if path.is_file())
    (BUNDLE / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(BUNDLE)}\n' for path in files))
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(BUNDLE)
    receipt = {
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'challenge_sha256': sha(BUNDLE / 'challenges.json'),
        'policy_sha256': sha(policy), 'plan_sha256': sha(BUNDLE / 'PLAN.json'),
        'manifest_sha256': sha(BUNDLE / 'SHA256SUMS'),
        'generation_argv': command, 'query_labels_deployed': False,
    }
    (DEST / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({key: value for key, value in receipt.items()
                      if key != 'generation_argv'}, indent=2))


if __name__ == '__main__':
    main()
