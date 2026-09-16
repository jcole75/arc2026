#!/usr/bin/env python3
"""Freeze an isolated full30 default-compaction/reference confirmation pair."""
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
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_clean_control_repeat_20260914_v1'
PREDECESSOR = 'opencode_rlm27_public_shared3_micro12_20260914_v1'
DEFAULT_ID = 'opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1'
REFERENCE_ID = 'opencode_rlm27_ctx65k_n30_c15_matched_compaction_seed20260910_20260914_v1'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_default_compaction_pair_preparation_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(run_id: str, predecessor: str, policy: str) -> tuple[Path, dict, list[str]]:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    target = RUNS / f'{run_id}_prepared/bundle'
    if target.parent.exists():
        raise FileExistsError(target.parent)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    plan = json.loads((target / 'PLAN.json').read_text())
    plan['arms'][0]['compaction_policy'] = policy
    plan.update({
        'run_id': run_id,
        'experiment': run_id,
        'remote_output': str(REMOTE / run_id),
        'remote_bundle': str(REMOTE / run_id / 'bundle'),
        'container': run_id.replace('opencode_rlm27_ctx65k_n30_c15_', 'arc-c15-').replace('_20260914_v1', '-20260914'),
        'predecessor': str(REMOTE / predecessor),
        'source_run_id': SOURCE_ID,
        'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'purpose': 'Isolated full30 confirmation of the default-compaction throughput signal from shared3 micro12.',
        'comparison_scope': ('Same exposed public30/43, guard-12, c15, NVFP4/vLLM, seed, task order and '
                             '3600-second startup-inclusive clock; only the RLM compaction policy varies.'),
    })
    (target / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=target, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(target)
    return target, plan, generation(target, plan)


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
        or original['seed'] != 20260910
        or original['task_order_seed'] != 20260912
        or original['arms'][0]['compaction_policy'] != 'qwen27_nonthinking_matched'
        or original.get('query_labels_deployed') is not False
    ):
        raise ValueError('source reference identity changed')
    default, dplan, dargv = make(DEFAULT_ID, PREDECESSOR, 'default')
    reference, rplan, rargv = make(REFERENCE_ID, DEFAULT_ID, 'qwen27_nonthinking_matched')
    expected_reference = [value.replace(str(REMOTE / SOURCE_ID), str(REMOTE / REFERENCE_ID))
                          for value in generation(source, original)]
    if rargv != expected_reference:
        raise ValueError('reference command differs beyond run paths')
    expected_default = [value.replace(str(REMOTE / REFERENCE_ID), str(REMOTE / DEFAULT_ID))
                        for value in rargv]
    marker = ['--rlm-compaction-policy', 'qwen27_nonthinking_matched']
    position = next((i for i in range(len(expected_default) - 1)
                     if expected_default[i:i + 2] == marker), None)
    if position is None:
        raise ValueError('reference compaction marker missing')
    del expected_default[position:position + 2]
    if dargv != expected_default:
        raise ValueError('default treatment differs beyond paths and compaction flag')
    files_d = {p.relative_to(default).as_posix() for p in default.rglob('*') if p.is_file()}
    files_r = {p.relative_to(reference).as_posix() for p in reference.rglob('*') if p.is_file()}
    if files_d != files_r:
        raise ValueError('pair inventories differ')
    changed = {name for name in files_d if sha(default / name) != sha(reference / name)}
    if changed != {'PLAN.json', 'SHA256SUMS'}:
        raise ValueError(f'pair code/fixture drift: {sorted(changed)}')
    receipt = {
        'schema': 'opencode-c15-default-compaction-pair-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'source_run_id': SOURCE_ID,
        'screen_source_run_id': PREDECESSOR,
        'default_run_id': DEFAULT_ID,
        'reference_run_id': REFERENCE_ID,
        'predecessor_chain': [PREDECESSOR, DEFAULT_ID, REFERENCE_ID],
        'panel_sha256': sha(default / 'challenges.json'),
        'default_manifest_sha256': sha(default / 'SHA256SUMS'),
        'reference_manifest_sha256': sha(reference / 'SHA256SUMS'),
        'default_argv': dargv,
        'reference_argv': rargv,
        'only_command_difference': 'reference adds --rlm-compaction-policy qwen27_nonthinking_matched',
        'code_and_fixtures_identical_between_pair': True,
        'task_count': dplan['task_count'],
        'query_count': dplan['query_count'],
        'concurrency': dplan['concurrency'],
        'budget_seconds_each': dplan['external_budget_seconds'],
        'query_labels_deployed': False,
        'limit': 'Prepared identity only; forwarded payload, completion, score and charged time remain unobserved.',
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
