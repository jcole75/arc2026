#!/usr/bin/env python3
"""Freeze the original 27B OpenCode control on the RLM disjoint public30 panel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
ORIGINAL_ID = 'opencode_original_n30_s2700_r261_20260911'
PANEL_ID = 'opencode_rlm27_ctx65k_n30_c15_disjoint_seed20260912_20260912'
RUN_ID = 'opencode_original_n30_disjoint_seed20260913_20260913'
SOURCE = ROOT / ORIGINAL_ID / 'bundle'
PANEL = ROOT / PANEL_ID / 'bundle'
DEST = ROOT / f'{RUN_ID}_prepared'
BUNDLE = DEST / 'bundle'
REMOTE_DEST = REMOTE_BASE / RUN_ID
REMOTE_BUNDLE = REMOTE_DEST / 'bundle'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    assert not DEST.exists(), 'fresh immutable run ID required'
    for source in (SOURCE, PANEL):
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    original = json.loads((SOURCE / 'PLAN.json').read_text())
    panel_plan = json.loads((PANEL / 'PLAN.json').read_text())
    assert original['run_id'] == ORIGINAL_ID
    assert original['arms'] == [{'name': 'original', 'policy': 'original', 'vision': False}]
    assert original['concurrency'] == panel_plan['concurrency'] == 15
    assert original['root_context_size'] == panel_plan['root_context_size'] == 65536
    assert original['seed'] == panel_plan['seed'] == 20260910
    assert panel_plan['task_count'] == 30 and panel_plan['query_count'] == 43
    assert panel_plan['external_budget_seconds'] == 3600.0
    assert sha(PANEL / 'challenges.json') == panel_plan['challenge_sha256']
    challenges = json.loads((PANEL / 'challenges.json').read_text())
    assert list(challenges) == panel_plan['task_ids']
    assert all(all(set(query) == {'input'} for query in task['test'])
               for task in challenges.values())

    BUNDLE.mkdir(parents=True)
    for directory in ('src', 'scripts'):
        shutil.copytree(SOURCE / directory, BUNDLE / directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    shutil.copy2(Path(__file__).with_name('run_opencode_fixed_run_budget.py'),
                 BUNDLE / 'scripts/run_opencode_fixed_run_budget.py')
    for name in ('challenges.json', 'empty_baseline.json'):
        shutil.copy2(PANEL / name, BUNDLE / name)
    plan = dict(original)
    for stale in ('scheduling_revision', 'local_dispatch_gate', 'predecessor_summary_path',
                  'predecessor_terminal_marker', 'source_panel_manifest_sha256'):
        plan.pop(stale, None)
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(REMOTE_DEST), 'remote_bundle': str(REMOTE_BUNDLE),
        'container': 'arc-original-disjoint30-20260913',
        'predecessor': str(REMOTE_BASE / PANEL_ID),
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'panel': 'disjoint_public_eval30_seed20260912',
        'task_order_seed': 20260912,
        'task_ids': list(challenges), 'task_count': 30, 'query_count': 43,
        'challenge_sha256': sha(BUNDLE / 'challenges.json'),
        'empty_baseline_sha256': sha(BUNDLE / 'empty_baseline.json'),
        'panel_manifest_sha256': None,
        'source_panel_run_id': PANEL_ID,
        'source_run_id': ORIGINAL_ID,
        'source_bundle': str(SOURCE),
        'external_budget_seconds': 3600.0,
        'comparison_scope': ('Same disjoint panel/order/seed, 3600-second clock, Qwen3.8-27B NVFP4, '
                             'c15 and 65k root context as the RLM disjoint run; original solver policy '
                             'and established stage/rescue limits differ by design.'),
        'purpose': 'Matched original OpenCode control for RLM disjoint public-eval30 score-time result',
        'query_labels_deployed': False,
        'query_outputs_on_remote': False,
    })
    (BUNDLE / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    sys.path.insert(0, str(BUNDLE / 'scripts'))
    import run_rlm_vision_pair as pair
    pair.validate_public_inputs(plan, BUNDLE)
    command = pair.generation_command(plan, plan['arms'][0], REMOTE_DEST / 'original', REMOTE_BUNDLE)
    assert command[command.index('--concurrency') + 1] == '15'
    assert command[command.index('--context-size') + 1] == '65536'
    files = sorted(path for path in BUNDLE.rglob('*')
                   if path.is_file() and path.name != 'SHA256SUMS')
    (BUNDLE / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(BUNDLE)}\n' for path in files))
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(BUNDLE)
    receipt = {
        'schema': 'opencode-original-disjoint30-preparation-v1',
        'run_id': RUN_ID, 'source_original_run_id': ORIGINAL_ID,
        'matched_rlm_run_id': PANEL_ID,
        'task_ids': list(challenges), 'task_count': 30, 'query_count': 43,
        'challenge_sha256': sha(BUNDLE / 'challenges.json'),
        'plan_sha256': sha(BUNDLE / 'PLAN.json'),
        'manifest_sha256': sha(BUNDLE / 'SHA256SUMS'),
        'generation_argv': command,
        'query_labels_deployed': False,
    }
    (DEST / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({key: receipt[key] for key in
                      ('run_id', 'task_count', 'query_count', 'challenge_sha256',
                       'plan_sha256', 'manifest_sha256')}, indent=2))


if __name__ == '__main__':
    main()
