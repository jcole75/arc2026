#!/usr/bin/env python3
"""Freeze a label-free 30-task RLM diagnostic from the completed 15-task policy.

Run on the GH200 after copying this file and the audited budget supervisor to
the same temporary directory. No model request or GPU action occurs here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910'
PANEL_ID = 'opencode_original_n30_s2700_r261_20260911'
RUN_ID = 'opencode_rlm27_fc_thinking_repair_n30_seed1846_20260912'
DEST = BASE / RUN_ID
BUNDLE = DEST / 'bundle'
SUPERVISOR = Path(__file__).with_name('run_opencode_fixed_run_budget.py')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = BASE / SOURCE_ID
    panel = BASE / PANEL_ID
    if not (source / 'TERMINAL').is_file() or not (panel / 'COMPLETED').is_file():
        raise SystemExit('source policy must be terminal and 30-task panel control complete')
    source_budget = json.loads((source / 'BUDGET_RESULT.json').read_text())
    if source_budget.get('status') != 'budget_censored':
        raise SystemExit('unexpected source policy terminal state')
    src_bundle = source / 'bundle'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=src_bundle, check=True)
    if not SUPERVISOR.is_file() or DEST.exists():
        raise SystemExit('budget supervisor missing or fresh run root already exists')
    source_plan = json.loads((src_bundle / 'PLAN.json').read_text())
    panel_plan = json.loads((panel / 'bundle/PLAN.json').read_text())
    challenges = (panel / 'bundle/challenges.json').read_bytes()
    baseline = (panel / 'bundle/empty_baseline.json').read_bytes()
    tasks, empty = json.loads(challenges), json.loads(baseline)
    if len(tasks) != 30 or set(tasks) != set(empty) or set(tasks) != set(panel_plan['task_ids']):
        raise SystemExit('30-task panel mismatch')
    count = 0
    for key, task in tasks.items():
        tests = task['test']
        if not tests or any(set(test) != {'input'} for test in tests):
            raise SystemExit(f'query output exposed for {key}')
        if empty[key] != [{'attempt_1': [[0]], 'attempt_2': [[0]]} for _ in tests]:
            raise SystemExit(f'nonempty baseline for {key}')
        count += len(tests)
    if count != panel_plan['query_count']:
        raise SystemExit('query count mismatch')
    if source_plan['arms'][0]['policy'] != 'rlm' or source_plan['arms'][0]['name'] != 'text':
        raise SystemExit('source is not the intended RLM policy')

    # Keep only the actual runtime source, avoiding stale 15-task receipts.
    BUNDLE.mkdir(parents=True)
    for name in ('scripts', 'src'):
        shutil.copytree(src_bundle / name, BUNDLE / name)
    (BUNDLE / 'challenges.json').write_bytes(challenges)
    (BUNDLE / 'empty_baseline.json').write_bytes(baseline)
    shutil.copy2(SUPERVISOR, BUNDLE / 'scripts/run_opencode_fixed_run_budget.py')

    copied = (
        'arms', 'autonomous_artifact_contract', 'board_encoding', 'capture_port',
        'compaction_policy', 'concurrency', 'expected_source_command',
        'expected_source_image', 'expected_source_mounts', 'kv_cache_bytes',
        'max_images', 'max_unmodified_solver_steps', 'model', 'model_id',
        'model_port', 'no_write_rescue_disable_thinking',
        'no_write_rescue_max_steps', 'no_write_rescue_timeout',
        'no_write_rescue_variant', 'opencode', 'python', 'root_context_size',
        'root_output_limit', 'server_context_limit', 'solver_tool_first',
        'source_container', 'single_arm_command_reference',
    )
    plan = {key: source_plan[key] for key in copied if key in source_plan}
    plan.update({
        'schema': 'opencode-rlm27-public30-workconserving-v1',
        'budgeted_rlm30': True,
        'external_budget_seconds': 3600.0,
        'run_id': RUN_ID, 'experiment': RUN_ID, 'remote_output': str(DEST),
        'remote_bundle': str(BUNDLE), 'container': 'arc-rlm27-fc-tr-n30-20260912',
        'source': 'ARC-AGI-2 public evaluation', 'panel': 'n30_seed1846_prefix',
        'task_ids': panel_plan['task_ids'], 'task_count': 30, 'query_count': count,
        'task_order_seed': 1846, 'seed': source_plan['seed'],
        'challenge_sha256': digest(BUNDLE / 'challenges.json'),
        'empty_baseline_sha256': digest(BUNDLE / 'empty_baseline.json'),
        'panel_manifest_sha256': panel_plan['panel_manifest_sha256'],
        'public_eval_single_arm': True, 'public_eval_comparison': False,
        'query_outputs_on_remote': False, 'query_labels_deployed': False,
        'predecessor': str(panel), 'predecessor_success_marker': 'COMPLETED',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'run_deadline': None, 'root_task_deadline': None,
        'dispatch_status': 'prepared_not_dispatched',
        'source_policy_run_id': SOURCE_ID,
        'source_policy_terminal_status': source_budget['status'],
        'source_policy_manifest_sha256': digest(src_bundle / 'SHA256SUMS'),
        'source_panel_run_id': PANEL_ID,
        'budget_note': '3600 seconds from controller STARTED, including model startup; no per-task reasoning ceiling',
        'comparison_limit': 'New 30-task RLM diagnostic; prior 15-task result is policy selection, not a matched score',
    })
    (BUNDLE / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    sys.path.insert(0, str(BUNDLE / 'scripts'))
    import run_rlm_vision_pair as pair  # noqa: E402
    pair.validate_public_inputs(plan, BUNDLE)
    command = pair.generation_command(plan, plan['arms'][0], DEST / 'text', BUNDLE)
    expected = json.loads((source / 'text/command.json').read_text())
    for flag in ('--challenges', '--nvarc-submission', '--output', '--records-output', '--scratch-root'):
        command[command.index(flag) + 1] = expected[expected.index(flag) + 1]
    command[2] = expected[2]
    if command != expected:
        raise SystemExit('solver command changed beyond frozen input/output paths')
    from run_opencode_fixed_run_budget import validate_bundle  # noqa: E402
    files = sorted(p for p in BUNDLE.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (BUNDLE / 'SHA256SUMS').write_text(''.join(
        f'{digest(path)}  {path.relative_to(BUNDLE)}\n' for path in files
    ))
    validate_bundle(BUNDLE)
    (DEST / 'PREPARATION_RECEIPT.json').write_text(json.dumps({
        'run_id': RUN_ID, 'plan_sha256': digest(BUNDLE / 'PLAN.json'),
        'manifest_sha256': digest(BUNDLE / 'SHA256SUMS'),
        'source_policy_run_id': SOURCE_ID, 'panel_run_id': PANEL_ID,
        'task_count': 30, 'query_count': count, 'exact_solver_argv_preserved': True,
        'query_labels_deployed': False, 'generation_argv': pair.generation_command(
            plan, plan['arms'][0], DEST / 'text', BUNDLE),
    }, indent=2) + '\n')
    print(json.dumps({'run_id': RUN_ID, 'bundle': str(BUNDLE),
                      'plan_sha256': digest(BUNDLE / 'PLAN.json'),
                      'manifest_sha256': digest(BUNDLE / 'SHA256SUMS'),
                      'tasks': 30, 'queries': count}))


if __name__ == '__main__':
    main()
