#!/usr/bin/env python3
"""Freeze a disjoint public-eval30 RLM replication after the rescue-cap run.

The selection excludes both the seed-1846 public30 tuning panel and the
earlier fixed public random15 panel. It never opens evaluation solutions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
LOCAL_BASE = Path('/media/jcole75/8T/arc2026-runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_seed1846_20260912'
PREDECESSOR_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue50_seed1846_20260912'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_disjoint_seed20260912_20260912'
SOURCE = LOCAL_BASE / SOURCE_ID / 'bundle'
DEST = LOCAL_BASE / f'{RUN_ID}_prepared'
BUNDLE = DEST / 'bundle'
REMOTE_DEST = REMOTE_BASE / RUN_ID
REMOTE_BUNDLE = REMOTE_DEST / 'bundle'
FULL = ROOT / 'data/arc-agi-2_evaluation_challenges.json'
EARLIER_15 = Path(
    '/media/jcole75/8T/arc2026-runs/'
    'opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910_prepared/'
    'bundle/challenges.json')
SELECTION_SEED = 20260912


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if DEST.exists():
        raise SystemExit('destination already exists; frozen runs cannot be reused')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / 'PLAN.json').read_text())
    if (source_plan['run_id'] != SOURCE_ID or source_plan['task_count'] != 30 or
            source_plan['concurrency'] != 15 or source_plan['root_context_size'] != 65536 or
            source_plan['no_write_rescue_max_steps'] != 0 or
            source_plan['external_budget_seconds'] != 3600.0):
        raise SystemExit('source is not the expected unbounded c15/65k policy')
    full = json.loads(FULL.read_text())
    tuning30 = json.loads((SOURCE / 'challenges.json').read_text())
    tuning15 = json.loads(EARLIER_15.read_text())
    excluded = set(tuning30) | set(tuning15)
    if len(full) != 120 or not excluded <= set(full):
        raise SystemExit('unexpected public-evaluation task inventory')
    remaining = sorted(set(full) - excluded)
    random.Random(SELECTION_SEED).shuffle(remaining)
    ids = remaining[:30]
    if len(ids) != 30 or set(ids) & excluded:
        raise SystemExit('disjoint selection failed')
    panel = {task_id: full[task_id] for task_id in ids}
    if any(any(set(q) != {'input'} for q in task['test']) for task in panel.values()):
        raise SystemExit('test-output label present in public challenge input')
    baseline = {task_id: [
        {'attempt_1': [[0]], 'attempt_2': [[0]]} for _ in task['test']]
        for task_id, task in panel.items()}
    BUNDLE.mkdir(parents=True)
    for directory in ('src', 'scripts'):
        shutil.copytree(SOURCE / directory, BUNDLE / directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    (BUNDLE / 'challenges.json').write_text(json.dumps(panel) + '\n')
    (BUNDLE / 'empty_baseline.json').write_text(json.dumps(baseline) + '\n')
    plan = dict(source_plan)
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(REMOTE_DEST), 'remote_bundle': str(REMOTE_BUNDLE),
        'container': 'arc-rlm27-ctx65-disjoint30-20260912',
        'predecessor': str(REMOTE_BASE / PREDECESSOR_ID),
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'panel': 'disjoint_public_eval30_seed20260912',
        'task_order_seed': SELECTION_SEED, 'task_ids': ids,
        'task_count': 30,
        'query_count': sum(len(task['test']) for task in panel.values()),
        'challenge_sha256': sha(BUNDLE / 'challenges.json'),
        'empty_baseline_sha256': sha(BUNDLE / 'empty_baseline.json'),
        'panel_manifest_sha256': None,
        'source_panel_run_id': None,
        'calibration_parent_run_id': None,
        'calibration_one_changed_solver_setting': None,
        'comparison_limit': 'Independent task panel; policy held fixed from seed-1846 c15/65k winner',
        'budget_note': '3600s own STARTED to cutoff including startup; 30 disjoint public-eval tasks',
    })
    (BUNDLE / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    sys.path.insert(0, str(BUNDLE / 'scripts'))
    import run_rlm_vision_pair as pair
    pair.validate_public_inputs(plan, BUNDLE)
    command = pair.generation_command(plan, plan['arms'][0], REMOTE_DEST / 'text', REMOTE_BUNDLE)
    if (command[command.index('--concurrency') + 1] != '15' or
            command[command.index('--context-size') + 1] != '65536' or
            command[command.index('--no-write-rescue-max-steps') + 1] != '0'):
        raise SystemExit('generated RLM command drifted from c15/65k control')
    files = sorted(p for p in BUNDLE.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (BUNDLE / 'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(BUNDLE)}\n' for p in files))
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(BUNDLE)
    receipt = {
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'predecessor_run_id': PREDECESSOR_ID,
        'selection': '30 after Random(20260912).shuffle(sorted(public120 minus tuning30 minus earlier random15))',
        'selection_seed': SELECTION_SEED,
        'excluded_tuning30_count': len(tuning30),
        'excluded_earlier_random15_count': len(tuning15),
        'excluded_union_count': len(excluded),
        'task_ids': ids,
        'task_count': 30, 'query_count': plan['query_count'],
        'challenge_sha256': sha(BUNDLE / 'challenges.json'),
        'baseline_sha256': sha(BUNDLE / 'empty_baseline.json'),
        'plan_sha256': sha(BUNDLE / 'PLAN.json'),
        'manifest_sha256': sha(BUNDLE / 'SHA256SUMS'),
        'generation_argv': command,
        'query_labels_deployed': False,
    }
    (DEST / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({key: receipt[key] for key in (
        'run_id', 'task_count', 'query_count', 'challenge_sha256',
        'manifest_sha256', 'excluded_union_count')}, sort_keys=True))


if __name__ == '__main__':
    main()
