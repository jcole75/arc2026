#!/usr/bin/env python3
"""Freeze a clean repeat of the guard-12 reference for the next comparison.

Preparation is local. Dispatch only after the active tool-pruning run is
terminal, so remote bundle transfer cannot overlap its timed inference.
"""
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
SOURCE = 'opencode_rlm27_ctx65k_n30_c15_tool_visibility_control_20260914_v1'
PREDECESSOR = 'opencode_rlm27_ctx65k_n30_c15_tool_visibility_pruned_20260914_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_clean_control_repeat_20260914_v1'
UNIT = 'arc-c15-clean-control-repeat-20260914'
RECEIPT = ROOT / 'docs/experiments/opencode_clean_control_repeat_preparation_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = RUNS / f'{SOURCE}_prepared/bundle'
    target = RUNS / f'{RUN_ID}_prepared/bundle'
    if target.parent.exists():
        raise FileExistsError(target.parent)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    original = json.loads((source / 'PLAN.json').read_text())
    if (original['run_id'] != SOURCE or original['seed'] != 20260910
            or original['task_order_seed'] != 20260912
            or original['concurrency'] != 15 or original['task_count'] != 30
            or original['query_count'] != 43 or original['external_budget_seconds'] != 3600
            or original.get('repeated_observation_guard') is not True
            or original.get('prune_unused_opencode_tools') is not False
            or original['query_labels_deployed'] is not False):
        raise ValueError('reference identity changed')
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    plan = dict(original)
    plan.update({
        'run_id': RUN_ID,
        'experiment': RUN_ID,
        'container': UNIT,
        'remote_output': str(REMOTE / RUN_ID),
        'remote_bundle': str(REMOTE / RUN_ID / 'bundle'),
        'predecessor': str(REMOTE / PREDECESSOR),
        'dispatch_status': 'prepared_not_dispatched',
        'purpose': 'Clean repeat of the exact guard-12 tool-visibility control; reusable reference for a subsequent isolated solver-interface treatment.',
        'comparison_scope': 'Same exposed public30/43, guard-12, no pruning, c15, NVFP4/vLLM, seed, task order and 3600-second clock as the frozen control; no timed remote archive transfer before this run.',
    })
    (target / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=target, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(target)
    original_files = {p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
    target_files = {p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()}
    if original_files != target_files:
        raise ValueError('bundle inventory differs')
    differing = {name for name in original_files if sha(source / name) != sha(target / name)}
    if differing != {'PLAN.json', 'SHA256SUMS'}:
        raise ValueError(f'code/fixture drift: {sorted(differing)}')
    original_argv = generation(source, original)
    new_argv = generation(target, plan)
    expected_argv = [v.replace(str(REMOTE / SOURCE), str(REMOTE / RUN_ID)) for v in original_argv]
    if new_argv != expected_argv:
        raise ValueError('inference command differs beyond paths')
    RECEIPT.write_text(json.dumps({
        'schema': 'opencode-clean-reference-repeat-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'run_id': RUN_ID,
        'unit': UNIT + '.service',
        'source_run_id': SOURCE,
        'predecessor_run_id': PREDECESSOR,
        'bundle_path': str(target),
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'prepared_manifest_sha256': sha(target / 'SHA256SUMS'),
        'panel_sha256': sha(target / 'challenges.json'),
        'changed_files': sorted(differing),
        'command_diff_only_run_paths': True,
        'query_labels_deployed': False,
        'inference_argv': new_argv,
        'limit': 'Frozen source/command identity only; remote transfer, forwarded payload, I/O isolation and score are not yet observed.',
    }, indent=2, sort_keys=True) + '\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
