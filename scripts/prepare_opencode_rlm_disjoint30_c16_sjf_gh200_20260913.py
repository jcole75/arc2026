#!/usr/bin/env python3
"""Freeze an RLM visible-SJF admission arm behind the matched c16 control."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c16_sjf_disjoint_20260913_v1'
SOURCE = ROOT / f'{SOURCE_ID}_prepared/bundle'
DEST = ROOT / f'{RUN_ID}_prepared'
BUNDLE = DEST / 'bundle'
REMOTE = REMOTE_BASE / RUN_ID


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if DEST.exists():
        raise SystemExit('fresh immutable run ID required')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / 'PLAN.json').read_text())
    assert source_plan['run_id'] == SOURCE_ID
    assert source_plan['concurrency'] == 16
    assert source_plan['root_context_size'] == 65536
    assert source_plan['task_count'] == 30 and source_plan['query_count'] == 43
    assert source_plan['external_budget_seconds'] == 3600
    assert source_plan['seed'] == 20260910
    assert sha(SOURCE / 'challenges.json') == source_plan['challenge_sha256']
    challenges = json.loads((SOURCE / 'challenges.json').read_text())
    assert all(all(set(query) == {'input'} for query in task['test'])
               for task in challenges.values())
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SOURCE / 'scripts'))
    import run_rlm_vision_pair as source_pair
    source_command = source_pair.generation_command(
        source_plan, source_plan['arms'][0],
        Path(source_plan['remote_output']) / 'text', Path(source_plan['remote_bundle']))
    assert '--job-order' not in source_command
    shutil.copytree(SOURCE, BUNDLE, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    runner = BUNDLE / 'scripts/run_rlm_vision_pair.py'
    text = runner.read_text()
    needle = "        return run\n    run = [plan['python']"
    assert text.count(needle) == 1
    runner.write_text(text.replace(needle,
        "        if plan.get('comparison_job_order') == 'visible-sjf':\n"
        "            run.extend(['--job-order', 'visible-sjf'])\n"
        "        return run\n    run = [plan['python']"))
    plan = dict(source_plan)
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(REMOTE), 'remote_bundle': str(REMOTE / 'bundle'),
        'container': 'arc-rlm27-ctx65-disjoint30-c16-sjf-v1-20260913',
        'predecessor': str(REMOTE_BASE / SOURCE_ID),
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_ID, 'source_bundle': str(SOURCE),
        'comparison_job_order': 'visible-sjf',
        'comparison_limit': ('Same exposed disjoint30 panel; scheduling-policy calibration, '
                             'not task-disjoint quality confirmation.'),
        'comparison_scope': ('Same Qwen3.8-27B model, RLM solver, 30 tasks/43 outputs, '
                             'seed, prompt, root/output cap, 3600-second budget and c16 '
                             'service as source. Only visible-only job admission order '
                             'changes from challenge order to visible-SJF.'),
        'purpose': 'Test whether visible-SJF improves RLM official top2 points per hour',
        'query_labels_deployed': False, 'query_outputs_on_remote': False,
    })
    (BUNDLE / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    sys.path[0] = str(BUNDLE / 'scripts')
    sys.modules.pop('run_rlm_vision_pair', None)
    import run_rlm_vision_pair as pair
    pair.validate_public_inputs(plan, BUNDLE)
    actual = pair.generation_command(plan, plan['arms'][0], REMOTE / 'text', REMOTE / 'bundle')
    assert actual[-2:] == ['--job-order', 'visible-sjf']
    expected = [arg.replace(str(REMOTE_BASE / SOURCE_ID), str(REMOTE))
                for arg in source_command]
    assert actual[:-2] == expected, 'SJF command changed beyond paths and job order'
    assert actual[actual.index('--concurrency') + 1] == '16'
    (BUNDLE / 'SHA256SUMS').unlink()
    files = sorted(path for path in BUNDLE.rglob('*')
                   if path.is_file() and '__pycache__' not in path.parts
                   and path.suffix not in ('.pyc', '.pyo'))
    (BUNDLE / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(BUNDLE)}\n' for path in files))
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(BUNDLE)
    receipt = {
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(SOURCE / 'SHA256SUMS'),
        'challenge_sha256': sha(BUNDLE / 'challenges.json'),
        'runner_sha256': sha(runner), 'plan_sha256': sha(BUNDLE / 'PLAN.json'),
        'manifest_sha256': sha(BUNDLE / 'SHA256SUMS'),
        'generation_argv': actual,
        'job_order_treatment_only': True, 'query_labels_deployed': False,
    }
    (DEST / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'generation_argv'},
                     indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
