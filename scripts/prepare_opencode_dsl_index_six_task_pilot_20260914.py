#!/usr/bin/env python3
"""Freeze a six-admission DSL-index discovery run; do not dispatch it."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.run_opencode_fixed_run_budget import validate_bundle


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_RUNS = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_pilot_20260914_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_six_20260914_v1'
PREDECESSOR_ID = 'opencode_rlm27_ctx65k_n30_c15_native_continue_treatment_20260914_v1'
RANK_PREFIX = 'dsl-index-pilot-20260914:'
RECEIPT = ROOT / 'docs/experiments/opencode_dsl_index_six_preparation_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(bundle: Path) -> None:
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*'))
        if path.is_file() and path.name != 'SHA256SUMS'
        and '__pycache__' not in path.parts and path.suffix not in ('.pyc', '.pyo')
    ))


def command(bundle: Path) -> list[str]:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location(
            f'dsl_six_{bundle.parent.name}', bundle / 'scripts/run_rlm_vision_pair.py')
        if spec is None or spec.loader is None:
            raise RuntimeError('could not load policy builder')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        plan = json.loads((bundle / 'PLAN.json').read_text())
        module.validate_public_inputs(plan, bundle)
        return module.generation_command(plan, plan['arms'][0],
                                         Path(plan['remote_output']) / 'text',
                                         Path(plan['remote_bundle']))
    finally:
        sys.path.pop(0)


def main() -> None:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    target = RUNS / f'{RUN_ID}_prepared'
    if target.exists():
        raise FileExistsError(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    plan = json.loads((source / 'PLAN.json').read_text())
    if (plan['run_id'] != SOURCE_ID or plan['task_count'] != 30
            or plan['query_count'] != 43 or plan['concurrency'] != 15
            or plan['external_budget_seconds'] != 3600
            or plan['query_labels_deployed'] is not False):
        raise ValueError('source bundle changed')
    chosen = sorted(plan['task_ids'], key=lambda task_id:
                    hashlib.sha256((RANK_PREFIX + task_id).encode()).hexdigest())[:6]
    expected = ['38007db0', '446ef5d2', 'cbebaa4b', '80a900e0',
                '7b0280bc', '58f5dbd5']
    if chosen != expected:
        raise ValueError('preselected six-task panel changed')
    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    policy = bundle / 'scripts/run_rlm_vision_pair.py'
    old = "        if plan.get('generic_arc_dsl_bundle_subdir') is not None:\n            source = Path(bundle) / plan['generic_arc_dsl_bundle_subdir']\n            run.extend(['--generic-arc-dsl-source', str(source)])\n        return run\n"
    new = old.replace('        return run\n',
                      "        selected = plan.get('pilot_allowed_task_ids')\n"
                      "        if selected is not None:\n"
                      "            if not isinstance(selected, list) or len(selected) != 6:\n"
                      "                raise ValueError('six-task DSL pilot requires six IDs')\n"
                      "            run.extend(['--allowed-task-ids', ','.join(selected)])\n"
                      "        return run\n")
    content = policy.read_text()
    if content.count(old) != 1:
        raise ValueError('expected one reviewed generation injection site')
    policy.write_text(content.replace(old, new, 1))
    compile(policy.read_text(), str(policy), 'exec')
    remote = REMOTE_RUNS / RUN_ID
    frozen = json.loads(json.dumps(plan))
    frozen.update({
        'run_id': RUN_ID,
        'experiment': RUN_ID,
        'remote_output': str(remote),
        'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-c15-generic-dsl-index-six-20260914-v1',
        'predecessor': str(REMOTE_RUNS / PREDECESSOR_ID),
        'source_run_id': SOURCE_ID,
        'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'pilot_allowed_task_ids': chosen,
        'pilot_task_count': 6,
        'pilot_label': 'six-task generic DSL index discovery gate',
        'purpose': 'Check actual prompt exposure, DSL discovery/use and charged cost without claiming a full30 score.',
    })
    (bundle / 'PLAN.json').write_text(json.dumps(frozen, indent=2, sort_keys=True) + '\n')
    manifest(bundle)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    validate_bundle(bundle)
    base_command, pilot_command = command(source), command(bundle)
    expected_command = [word.replace(SOURCE_ID, RUN_ID) for word in base_command]
    expected_command.extend(['--allowed-task-ids', ','.join(chosen)])
    if pilot_command != expected_command:
        raise ValueError('generation argv differs beyond paths and six-task filter')
    receipt = {
        'schema': 'opencode-dsl-index-six-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'run_id': RUN_ID,
        'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'pilot_manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'pilot_allowed_task_ids': chosen,
        'selection': 'six lowest SHA256 ranks of '+RANK_PREFIX+'<task_id>',
        'generation_argv_sha256': hashlib.sha256(json.dumps(pilot_command).encode()).hexdigest(),
        'generation_argv_difference': 'run ID paths plus --allowed-task-ids only',
        'query_labels_deployed': False,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
