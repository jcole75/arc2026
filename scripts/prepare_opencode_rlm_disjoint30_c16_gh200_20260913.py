#!/usr/bin/env python3
"""Freeze the disjoint30 RLM c16 calibration arm from the c15 source bundle.

The only solver/serving treatment is work-conserving concurrency 15 -> 16.
GH200 dispatch is separate; the resulting bundle waits for the active
challenge-order original control to reach its terminal marker.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_disjoint_seed20260912_20260912'
PREDECESSOR_ID = 'opencode_original_n30_challengeorder_20260913'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4'
SOURCE = ROOT / f'{SOURCE_ID}_prepared' / 'bundle'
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
    assert source_plan['arms'] == [{
        'compaction_policy': 'qwen27_nonthinking_matched', 'name': 'text',
        'native_compaction_continue': False, 'policy': 'rlm', 'vision': False}]
    assert source_plan['concurrency'] == 15 and source_plan['root_context_size'] == 65536
    assert source_plan['seed'] == 20260910 and source_plan['task_count'] == 30
    assert source_plan['query_count'] == 43 and source_plan['external_budget_seconds'] == 3600
    assert sha(SOURCE / 'challenges.json') == source_plan['challenge_sha256']
    challenges = json.loads((SOURCE / 'challenges.json').read_text())
    assert list(challenges) == source_plan['task_ids']
    assert all(all(set(query) == {'input'} for query in task['test'])
               for task in challenges.values())
    shutil.copytree(SOURCE, BUNDLE, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    runner = BUNDLE / 'scripts/run_rlm_vision_pair.py'
    text = runner.read_text()
    old = "'--max-num-seqs': '15'"
    new = "'--max-num-seqs': str(plan['concurrency'])"
    assert text.count(old) == 1
    runner.write_text(text.replace(old, new))
    policy = BUNDLE / 'scripts/opencode_matched_eval_policy.py'
    policy_text = policy.read_text()
    old_concurrency = '_CONCURRENCY = 15'
    assert policy_text.count(old_concurrency) == 1
    policy.write_text(policy_text.replace(old_concurrency, '_CONCURRENCY = 16'))
    plan = dict(source_plan)
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(REMOTE), 'remote_bundle': str(REMOTE / 'bundle'),
        'container': 'arc-rlm27-ctx65-disjoint30-c16-v4-20260913',
        'predecessor': str(REMOTE_BASE / PREDECESSOR_ID),
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_ID, 'source_bundle': str(SOURCE),
        'concurrency': 16,
        'comparison_limit': ('Concurrency-16 end-to-end calibration arm on the same exposed '
                             'disjoint30 panel; not independent quality confirmation.'),
        'comparison_scope': ('Same public-evaluation challenge bytes/order, seed, model, '
                             'root context, output cap, RLM solver policy and 3600-second '
                             'budget as source c15. Raise worker concurrency and vLLM '
                             'max-num-seqs together from 15 to 16.'),
        'purpose': 'End-to-end GH200 c16 arm for later matched physical-L4 calibration',
        'query_labels_deployed': False, 'query_outputs_on_remote': False,
    })
    (BUNDLE / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (BUNDLE / 'SHA256SUMS').unlink()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(BUNDLE / 'scripts'))
    import run_rlm_vision_pair as pair
    pair.validate_public_inputs(plan, BUNDLE)
    command = pair.generation_command(plan, plan['arms'][0], REMOTE / 'text', REMOTE / 'bundle')
    assert command[command.index('--concurrency') + 1] == '16'
    assert command[command.index('--context-size') + 1] == '65536'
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
        'runner_sha256': sha(runner), 'policy_sha256': sha(policy),
        'plan_sha256': sha(BUNDLE / 'PLAN.json'),
        'manifest_sha256': sha(BUNDLE / 'SHA256SUMS'),
        'generation_argv': command, 'query_labels_deployed': False,
    }
    (DEST / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({key: value for key, value in receipt.items()
                      if key != 'generation_argv'}, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
