#!/usr/bin/env python3
"""Freeze a two-seed, counterbalanced ON/OFF exposed-transfer30 block.

The panel was selected before this script without query answers or scores.  This
script only prepares immutable bundles and a preregistration receipt; it does
not upload, queue, run, score, or inspect query answers.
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
SOURCES = {
    'on': 'opencode_rlm27_ctx65k_n30_c15_onoff_on_seed20260916_replication_20260915_v1',
    'off': 'opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260916_replication_20260915_v1',
}
INITIAL_PREDECESSOR = SOURCES['off']
PANEL_ROOT = ROOT / 'eval_out/opencode_exposed_transfer30_20260915_prepared'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_preregistration_20260915.json'
ORDER = ((20260917, 'on'), (20260917, 'off'),
         (20260918, 'off'), (20260918, 'on'))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_id(seed: int, arm: str) -> str:
    return f'opencode_rlm27_ctx65k_n30_c15_transfer_{arm}_seed{seed}_pair_20260915_v1'


def empty_baseline(challenges: dict) -> dict:
    return {
        task_id: [
            {'attempt_1': [[0]], 'attempt_2': [[0]]}
            for _ in task['test']
        ]
        for task_id, task in challenges.items()
    }


def set_sampling_seed(bundle: Path, source_seed: int, seed: int) -> None:
    policy = bundle / 'scripts/opencode_matched_eval_policy.py'
    text = policy.read_text()
    marker = f'_PUBLIC_SEED = {source_seed}'
    if text.count(marker) != 1:
        raise ValueError(f'{policy}: expected exactly one source seed gate')
    policy.write_text(text.replace(marker, f'_PUBLIC_SEED = {seed}', 1))
    compile(policy.read_text(), str(policy), 'exec')


def normalized(argv: list[str], rid: str, bundle: Path) -> list[str]:
    remote = str(REMOTE / rid)
    return [value.replace(remote, '<RUN>').replace(str(bundle), '<BUNDLE>') for value in argv]


def clone(seed: int, arm: str, predecessor: str, challenges: dict,
          panel_meta: dict, pair_position: int) -> dict:
    source_id = SOURCES[arm]
    source = RUNS / f'{source_id}_prepared/bundle'
    source_plan = json.loads((source / 'PLAN.json').read_text())
    source_seed = source_plan['seed']
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    rid = run_id(seed, arm)
    target = RUNS / f'{rid}_prepared/bundle'
    if target.parent.exists():
        raise FileExistsError(target.parent)
    shutil.copytree(source, target,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    shutil.copy2(PANEL_ROOT / 'challenges.json', target / 'challenges.json')
    (target / 'empty_baseline.json').write_text(
        json.dumps(empty_baseline(challenges), separators=(',', ':')) + '\n'
    )
    set_sampling_seed(target, source_seed, seed)
    plan_path = target / 'PLAN.json'
    plan = json.loads(plan_path.read_text())
    plan.update({
        'run_id': rid,
        'experiment': rid,
        'remote_output': str(REMOTE / rid),
        'remote_bundle': str(REMOTE / rid / 'bundle'),
        'container': f'arc-c15-transfer-{arm}-s{str(seed)[-2:]}',
        'predecessor': str(REMOTE / predecessor),
        'source_run_id': source_id,
        'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'seed': seed,
        'panel': 'exposed_transfer30_sha256_selection_20260915',
        'challenge_sha256': sha(target / 'challenges.json'),
        'empty_baseline_sha256': sha(target / 'empty_baseline.json'),
        'task_ids': list(challenges),
        'task_count': len(challenges),
        'query_count': sum(len(task['test']) for task in challenges.values()),
        'task_order_seed': None,
        'task_order_rule': panel_meta['selection'],
        'policy_frozen': True,
        'transfer_pair_seed': seed,
        'transfer_pair_position': pair_position,
        'transfer_arm': arm,
        'purpose': ('Two-seed matched task-transfer comparison for the replicated rescue package '
                    'on a preselected task-disjoint but historically exposed public30 panel.'),
        'comparison_scope': ('Same fixed exposed transfer30/49 panel and order, Qwen3.8-27B '
                             'NVFP4/vLLM, c15 continuous admission, 65K root context, default '
                             'compaction, prompts/tools, per-pair sampling seed, and 3600-second '
                             'startup-through-cleanup clock. Only full rescue ON versus OFF varies '
                             'within each pair.'),
        'comparison_limit': ('Historically exposed task-transfer development evidence only. This is '
                             'not independent confirmation or a competition deployment result.'),
    })
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=target, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(target)
    sys.modules.pop('opencode_matched_eval_policy', None)
    argv = generation(target, plan)
    return {
        'arm': arm,
        'seed': seed,
        'pair_position': pair_position,
        'run_id': rid,
        'predecessor': predecessor,
        'bundle': str(target),
        'manifest_sha256': sha(target / 'SHA256SUMS'),
        'argv': argv,
    }


def assert_pair(left: dict, right: dict) -> None:
    if left['seed'] != right['seed'] or {left['arm'], right['arm']} != {'on', 'off'}:
        raise ValueError('transfer pair is not one ON and one OFF at the same seed')
    a = normalized(left['argv'], left['run_id'], Path(left['bundle']))
    b = normalized(right['argv'], right['run_id'], Path(right['bundle']))
    marker = '--no-write-rescue-timeout'
    ia, ib = a.index(marker) + 1, b.index(marker) + 1
    if {a[ia], b[ib]} != {'0', 'inf'}:
        raise ValueError('transfer pair lacks the frozen zero/inf rescue contrast')
    a[ia] = b[ib] = '<RESCUE_TIMEOUT>'
    if a != b:
        raise ValueError('transfer pair differs beyond full rescue ON versus OFF')


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    panel_path = PANEL_ROOT / 'challenges.json'
    panel_receipt_path = PANEL_ROOT / 'PANEL_RECEIPT.json'
    panel_meta = json.loads(panel_receipt_path.read_text())
    challenges = json.loads(panel_path.read_text())
    if (panel_meta.get('panel_sha256') != sha(panel_path)
            or panel_meta.get('query_answers_in_bundle') is not False
            or panel_meta.get('selection_uses_scores_or_answers') is not False
            or list(challenges) != panel_meta.get('task_ids')):
        raise ValueError('transfer panel or label-safe receipt changed')
    if any(set(row) != {'input'} for task in challenges.values() for row in task['test']):
        raise ValueError('transfer panel contains a test field other than input')

    rows = []
    predecessor = INITIAL_PREDECESSOR
    positions = {20260917: 0, 20260918: 0}
    for seed, arm in ORDER:
        positions[seed] += 1
        row = clone(seed, arm, predecessor, challenges, panel_meta, positions[seed])
        rows.append(row)
        predecessor = row['run_id']
    assert_pair(rows[0], rows[1])
    assert_pair(rows[2], rows[3])

    receipt = {
        'schema': 'opencode-c15-rescue-transfer30-pair-preregistration-v1',
        'status': 'prepared_not_uploaded_queued_run_or_scored',
        'prepared_unix': time.time(),
        'pro_decision_path': ('docs/experiments/pro_reviews/'
                              '20260915_rescue_three_seed_adjudication/response.md'),
        'pro_decision_sha256': sha(ROOT / 'docs/experiments/pro_reviews/'
                                   '20260915_rescue_three_seed_adjudication/response.md'),
        'initial_predecessor': INITIAL_PREDECESSOR,
        'fresh_pair_seeds': [20260917, 20260918],
        'execution_order': [row['run_id'] for row in rows],
        'pair_orders': {'20260917': ['on', 'off'], '20260918': ['off', 'on']},
        'arm_order_counterbalanced': True,
        'runs': rows,
        'task_count': len(challenges),
        'query_count': sum(len(task['test']) for task in challenges.values()),
        'concurrency': 15,
        'continuous_admission': len(challenges) > 15,
        'budget_seconds_each': 3600,
        'maximum_block_budget_seconds': 4 * 3600,
        'panel_receipt_path': str(panel_receipt_path.relative_to(ROOT)),
        'panel_receipt_sha256': sha(panel_receipt_path),
        'panel_sha256': sha(panel_path),
        'development30_id_overlap': panel_meta['current_panel_id_overlap'],
        'historically_exposed': True,
        'independent_confirmation': False,
        'query_labels_deployed': False,
        'selection_uses_scores_or_answers': False,
        'primary_endpoint': ('pooled correct query-output rate difference per actual charged hour '
                             'over all assigned outputs; unfinished tasks remain zero'),
        'secondary_endpoint': ('aggregate official-equivalent top-2 points over all 60 task-run '
                               'records, with every assigned task retained in the denominator'),
        'promotion_gate': ('pooled ON minus OFF correct-output rate at least +1/hour, both paired '
                           'rate deltas positive, and aggregate ON official-equivalent points '
                           'strictly greater than OFF'),
        'stopping_rule': ('Run all four preregistered arms in order with a fixed 3600-second '
                          'startup-through-cleanup budget each. Do not stop, replace tasks, add '
                          'seeds, or reorder arms based on outcomes.'),
        'deadline_audit_requirement': ('Report prediction cutoff origin, resource-release time, and '
                                       'post_cutoff_scored_prediction_count; required count is zero '
                                       'for a strict deadline-validity claim.'),
        'physical_four_l4_next_if_gate_passes': True,
        'dispatch_authorized_by_this_receipt': False,
        'limit': ('Prepared exposed task-transfer identity only. No unexposed-confirmation, target '
                  'runtime, or competition-performance claim.'),
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({
        'status': receipt['status'],
        'execution_order': receipt['execution_order'],
        'pair_orders': receipt['pair_orders'],
        'panel_sha256': receipt['panel_sha256'],
        'promotion_gate': receipt['promotion_gate'],
    }, indent=2))


if __name__ == '__main__':
    main()
