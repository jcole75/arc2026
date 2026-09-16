#!/usr/bin/env python3
"""Freeze the promoted rescue policy on the preselected exposed transfer30.

This prepares one task-transfer run.  It does not upload, queue, execute, score,
or inspect query answers.  Dispatch is a separate step after the Pro
adjudication is complete and preserved.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from prepare_opencode_c15_tool_visibility_pair_20260914 import generation, manifest


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_onoff_on_seed20260916_replication_20260915_v1'
PREDECESSOR = 'opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260916_replication_20260915_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_on_transfer30_seed20260917_20260915_v1'
PANEL_ROOT = ROOT / 'eval_out/opencode_exposed_transfer30_20260915_prepared'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_preparation_20260915.json'
SEED = 20260917


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def empty_baseline(challenges: dict) -> dict:
    blank = {'attempt_1': [[0]], 'attempt_2': [[0]]}
    return {
        task_id: [dict(blank) for _ in task['test']]
        for task_id, task in challenges.items()
    }


def set_sampling_seed(bundle: Path) -> None:
    policy = bundle / 'scripts/opencode_matched_eval_policy.py'
    text = policy.read_text()
    old = '_PUBLIC_SEED = 20260916'
    if text.count(old) != 1:
        raise ValueError(f'{policy}: expected exactly one source seed gate')
    policy.write_text(text.replace(old, f'_PUBLIC_SEED = {SEED}', 1))
    compile(policy.read_text(), str(policy), 'exec')


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    target = RUNS / f'{RUN_ID}_prepared/bundle'
    if target.parent.exists():
        raise FileExistsError(target.parent)
    panel = PANEL_ROOT / 'challenges.json'
    panel_receipt = PANEL_ROOT / 'PANEL_RECEIPT.json'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    panel_meta = json.loads(panel_receipt.read_text())
    if (panel_meta.get('status') != 'prepared_not_dispatched'
            or panel_meta.get('panel_sha256') != sha(panel)
            or panel_meta.get('query_answers_in_bundle') is not False
            or panel_meta.get('selection_uses_scores_or_answers') is not False):
        raise ValueError('transfer panel receipt is not the frozen label-safe preparation')
    challenges = json.loads(panel.read_text())
    if list(challenges) != panel_meta['task_ids']:
        raise ValueError('transfer panel task order differs from its receipt')
    if any(set(row) != {'input'} for task in challenges.values() for row in task['test']):
        raise ValueError('transfer panel contains a test field other than input')

    shutil.copytree(source, target,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    shutil.copy2(panel, target / 'challenges.json')
    (target / 'empty_baseline.json').write_text(
        json.dumps(empty_baseline(challenges), separators=(',', ':')) + '\n'
    )
    set_sampling_seed(target)

    plan_path = target / 'PLAN.json'
    plan = json.loads(plan_path.read_text())
    plan.update({
        'run_id': RUN_ID,
        'experiment': RUN_ID,
        'remote_output': str(REMOTE / RUN_ID),
        'remote_bundle': str(REMOTE / RUN_ID / 'bundle'),
        'container': 'arc-c15-rescue-transfer30-s17',
        'predecessor': str(REMOTE / PREDECESSOR),
        'source_run_id': SOURCE_ID,
        'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'seed': SEED,
        'panel': 'exposed_transfer30_sha256_selection_20260915',
        'challenge_sha256': sha(target / 'challenges.json'),
        'empty_baseline_sha256': sha(target / 'empty_baseline.json'),
        'task_ids': list(challenges),
        'task_count': len(challenges),
        'query_count': sum(len(task['test']) for task in challenges.values()),
        'task_order_seed': None,
        'task_order_rule': panel_meta['selection'],
        'policy_frozen': True,
        'purpose': ('Task-transfer check for the replicated rescue-ON package selected by the '
                    'three-seed development comparison.'),
        'comparison_scope': ('Frozen rescue-ON Qwen3.8-27B NVFP4/vLLM policy, c15 continuous '
                             'admission, 65K root context, default compaction, prompts/tools, '
                             'sampling seed 20260917, and 3600-second startup-through-cleanup '
                             'clock on the preselected exposed transfer30/49 panel.'),
        'comparison_limit': ('Historically exposed public-evaluation task-transfer evidence only. '
                             'This is not independent confirmation, a causal ON/OFF comparison on '
                             'the transfer panel, or a competition deployment result.'),
    })
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=target, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(target)
    sys.modules.pop('opencode_matched_eval_policy', None)
    argv = generation(target, plan)
    required = {
        '--repeated-observation-guard', '--autonomous-artifact-contract',
        '--solver-tool-first', '--no-write-rescue-disable-thinking',
    }
    missing = sorted(required - set(argv))
    if missing:
        raise ValueError(f'promoted rescue command lost required flags: {missing}')
    rescue_index = argv.index('--no-write-rescue-timeout') + 1
    if argv[rescue_index] != 'inf':
        raise ValueError('transfer command does not retain infinite no-write rescue timeout')

    receipt = {
        'schema': 'opencode-c15-rescue-transfer30-preparation-v1',
        'status': 'prepared_not_uploaded_queued_run_or_scored',
        'prepared_unix': time.time(),
        'run_id': RUN_ID,
        'source_run_id': SOURCE_ID,
        'predecessor_run_id': PREDECESSOR,
        'seed': SEED,
        'task_count': len(challenges),
        'query_count': plan['query_count'],
        'concurrency': plan['concurrency'],
        'budget_seconds': plan['external_budget_seconds'],
        'continuous_admission': len(challenges) > plan['concurrency'],
        'panel_receipt_path': str(panel_receipt.relative_to(ROOT)),
        'panel_receipt_sha256': sha(panel_receipt),
        'panel_sha256': sha(target / 'challenges.json'),
        'bundle_manifest_sha256': sha(target / 'SHA256SUMS'),
        'argv': argv,
        'policy_frozen': True,
        'query_labels_deployed': False,
        'selection_uses_scores_or_answers': False,
        'independent_confirmation': False,
        'dispatch_authorized_by_this_receipt': False,
        'primary_endpoint': ('official-equivalent top-2 points over all 30 tasks and correct query '
                             'outputs per actual startup-through-cleanup charged hour; unfinished '
                             'tasks remain zero'),
        'stopping_rule': 'Fixed 3600-second startup-through-cleanup budget; no outcome-based stop.',
        'limit': ('Prepared identity only. Await the preserved GPT-6 Pro adjudication before upload '
                  'or dispatch.'),
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({key: receipt[key] for key in (
        'status', 'run_id', 'task_count', 'query_count', 'concurrency',
        'continuous_admission', 'panel_sha256', 'bundle_manifest_sha256')}, indent=2))


if __name__ == '__main__':
    main()
