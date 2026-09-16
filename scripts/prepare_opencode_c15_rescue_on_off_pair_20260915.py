#!/usr/bin/env python3
"""Freeze a matched public30 no-write-rescue OFF/ON comparison."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from prepare_opencode_c15_tool_visibility_pair_20260914 import generation, manifest


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1'
PREDECESSOR = 'arcgentica_qwen38_nvfp4_80a900e0_nonthinking_r12_20260915_v8'
OFF_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1'
ON_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_preparation_20260915.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(run_id: str, predecessor: str, rescue_timeout: str | int) -> tuple[Path, dict, list[str]]:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    target = RUNS / f'{run_id}_prepared/bundle'
    if target.parent.exists():
        raise FileExistsError(target.parent)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    plan = json.loads((target / 'PLAN.json').read_text())
    plan.update({
        'run_id': run_id,
        'experiment': run_id,
        'remote_output': str(REMOTE / run_id),
        'remote_bundle': str(REMOTE / run_id / 'bundle'),
        'container': run_id.replace('opencode_rlm27_ctx65k_n30_c15_', 'arc-c15-').replace('_20260915_v1', '-20260915'),
        'predecessor': str(REMOTE / predecessor),
        'source_run_id': SOURCE_ID,
        'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'seed': 20260910,
        'no_write_rescue_timeout': rescue_timeout,
        'purpose': 'Isolate whether the existing no-write rescue increases official top-2 correct outputs per charged hour.',
        'comparison_scope': ('Same exposed public30/43, default compaction and continuation, guard-12, c15, '
                             'NVFP4/vLLM, seed, task order and 3600-second startup-inclusive clock; only '
                             'no-write rescue eligibility varies.'),
        'comparison_limit': ('Development comparison on an exposed panel. The shared rescue-disable-thinking '
                             'setting is inert when rescue timeout is zero.'),
    })
    (target / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=target, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(target)
    return target, plan, generation(target, plan)


def normalized(argv: list[str], run_id: str) -> list[str]:
    root = str(REMOTE / run_id)
    return [value.replace(root, '<RUN>') for value in argv]


def main() -> None:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    original = json.loads((source / 'PLAN.json').read_text())
    if (
        original['run_id'] != SOURCE_ID
        or original['task_count'] != 30
        or original['query_count'] != 43
        or original['concurrency'] != 15
        or original['external_budget_seconds'] != 3600
        or original['task_order_seed'] != 20260912
        or original['arms'][0]['compaction_policy'] != 'default'
        or original['arms'][0].get('native_compaction_continue') is not False
        or original.get('no_write_rescue_timeout') != 'inf'
        or original.get('no_write_rescue_disable_thinking') is not True
        or original.get('query_labels_deployed') is not False
    ):
        raise ValueError('source default-compaction reference identity changed')

    off, off_plan, off_argv = make(OFF_ID, PREDECESSOR, 0)
    on, on_plan, on_argv = make(ON_ID, OFF_ID, 'inf')
    expected_on = normalized(off_argv, OFF_ID)
    timeout_pos = expected_on.index('--no-write-rescue-timeout') + 1
    if expected_on[timeout_pos] != '0':
        raise ValueError('rescue-off command does not encode zero timeout')
    expected_on[timeout_pos] = 'inf'
    if normalized(on_argv, ON_ID) != expected_on:
        raise ValueError('pair differs beyond run paths and no-write rescue timeout')

    off_files = {p.relative_to(off).as_posix() for p in off.rglob('*') if p.is_file()}
    on_files = {p.relative_to(on).as_posix() for p in on.rglob('*') if p.is_file()}
    if off_files != on_files:
        raise ValueError('pair inventories differ')
    changed = {name for name in off_files if sha(off / name) != sha(on / name)}
    if changed != {'PLAN.json', 'SHA256SUMS'}:
        raise ValueError(f'pair code/fixture drift: {sorted(changed)}')

    receipt = {
        'schema': 'opencode-c15-rescue-on-off-pair-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'source_run_id': SOURCE_ID,
        'off_run_id': OFF_ID,
        'on_run_id': ON_ID,
        'predecessor_chain': [PREDECESSOR, OFF_ID, ON_ID],
        'run_order': ['rescue_off', 'rescue_on'],
        'order_frozen_before_outcomes': True,
        'sampling_seed_both': 20260910,
        'task_order_seed_both': 20260912,
        'panel_sha256': sha(off / 'challenges.json'),
        'off_manifest_sha256': sha(off / 'SHA256SUMS'),
        'on_manifest_sha256': sha(on / 'SHA256SUMS'),
        'off_argv': off_argv,
        'on_argv': on_argv,
        'only_command_difference': '--no-write-rescue-timeout 0 versus inf (apart from run paths)',
        'code_and_fixtures_identical_between_pair': True,
        'task_count': off_plan['task_count'],
        'query_count': off_plan['query_count'],
        'concurrency': off_plan['concurrency'],
        'budget_seconds_each': off_plan['external_budget_seconds'],
        'query_labels_deployed': False,
        'limit': 'Prepared development identity only; completion, forwarded payload, score and charged time remain unobserved.',
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
