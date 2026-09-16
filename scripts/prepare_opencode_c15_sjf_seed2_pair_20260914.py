#!/usr/bin/env python3
"""Prepare, but do not dispatch, a reversed-order second-seed c15/SJF pair."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys


RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_RUNS = Path('/lambda/nfs/east-3/arc2026-drm/runs')
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1'
DSL = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1'
SECOND_SEED = 20260911
PAIRS = (
    ('visible_sjf', TREATMENT,
     'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1', DSL),
    ('challenge', CONTROL,
     'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1',
     'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1'),
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def manifest(bundle: Path) -> None:
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*'))
        if path.is_file() and path.name != 'SHA256SUMS'
    ))


def prepare_one(policy: str, source_id: str, run_id: str, predecessor: str) -> dict:
    source = RUNS / f'{source_id}_prepared/bundle'
    target = RUNS / f'{run_id}_prepared'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    base = json.loads((source / 'PLAN.json').read_text())
    if base['run_id'] != source_id or base['seed'] != 20260910 or base['task_order_seed'] != 20260912:
        raise ValueError('source sampling/order identity changed')
    if base['concurrency'] != 15 or base['external_budget_seconds'] != 3600:
        raise ValueError('source budget/concurrency changed')
    if (base.get('job_order') == 'visible-sjf') != (policy == 'visible_sjf'):
        raise ValueError('source ordering policy changed')
    if base.get('query_labels_deployed') is not False:
        raise ValueError('query labels found in source plan')
    bundle = target / 'bundle'
    if target.exists():
        if not bundle.is_dir():
            raise FileExistsError(target)
    else:
        shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    # The original frozen command builder deliberately pins the first seed.
    # Make the same one-line seed-assertion change in both second-seed arms.
    policy_builder = bundle / 'scripts/opencode_matched_eval_policy.py'
    policy_source = (source / 'scripts/opencode_matched_eval_policy.py').read_text()
    old_seed_line = '_PUBLIC_SEED = 20260910'
    if policy_source.count(old_seed_line) != 1:
        raise ValueError('frozen policy seed assertion changed')
    expected_policy = policy_source.replace(old_seed_line, f'_PUBLIC_SEED = {SECOND_SEED}', 1)
    if target.exists() and policy_builder.exists() and policy_builder.read_text() == expected_policy:
        pass
    else:
        policy_builder.write_text(expected_policy)
    compile(policy_builder.read_text(), str(policy_builder), 'exec')
    remote = REMOTE_RUNS / run_id
    plan = json.loads(json.dumps(base))
    plan.update({
        'run_id': run_id, 'experiment': run_id,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': f'arc-c15-{policy}-seed{SECOND_SEED}-20260914',
        'predecessor': str(REMOTE_RUNS / predecessor),
        'seed': SECOND_SEED,
        'dispatch_status': 'prepared_not_dispatched',
        'source_run_id': source_id, 'source_bundle': str(source),
        'purpose': 'Paired second-seed admission-order replication; reverse arm order.',
        'comparison_scope': ('Same frozen model, prompt, panel, task-order seed, c15 and 3600s clock; '
                             'sampling seed differs from the first pair, while the two second-seed arms '
                             'differ only in visible-SJF versus challenge admission order.'),
    })
    expected_plan = json.dumps(plan, indent=2, sort_keys=True) + '\n'
    if (bundle / 'PLAN.json').read_text() != expected_plan:
        (bundle / 'PLAN.json').write_text(expected_plan)
    manifest(bundle)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    source_files = {str(path.relative_to(source)) for path in source.rglob('*') if path.is_file()
                    and '__pycache__' not in path.parts and path.suffix not in {'.pyc', '.pyo'}}
    target_files = {str(path.relative_to(bundle)) for path in bundle.rglob('*') if path.is_file()
                    and '__pycache__' not in path.parts and path.suffix not in {'.pyc', '.pyo'}}
    if source_files != target_files:
        raise ValueError('seeded bundle file inventory differs from source')
    for relative in source_files - {'PLAN.json', 'SHA256SUMS', 'scripts/opencode_matched_eval_policy.py'}:
        if sha(source / relative) != sha(bundle / relative):
            raise ValueError(f'unintended source change: {relative}')
    return {
        'policy': policy, 'run_id': run_id, 'source_run_id': source_id,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'dispatcher_sha256': sha(bundle / 'scripts/run_rlm_vision_pair.py'),
        'seed_policy_builder_sha256': sha(policy_builder),
        'seed': SECOND_SEED, 'task_order_seed': plan['task_order_seed'],
        'predecessor': plan['predecessor'], 'bundle': str(bundle),
        'query_labels_deployed': False,
    }


def generation_command(bundle: Path, module_name: str) -> list[str]:
    from run_opencode_fixed_run_budget import validate_bundle

    plan, _ = validate_bundle(bundle)
    sys.path.insert(0, str(bundle / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location(module_name, bundle / 'scripts/run_rlm_vision_pair.py')
        if spec is None or spec.loader is None:
            raise RuntimeError('cannot load frozen generation runner')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.validate_public_inputs(plan, bundle)
        return module.generation_command(plan, plan['arms'][0],
                                         Path(plan['remote_output']) / 'text',
                                         Path(plan['remote_bundle']))
    finally:
        sys.path.pop(0)


def main() -> None:
    rows = [prepare_one(*row) for row in PAIRS]
    if rows[0]['challenge_sha256'] != rows[1]['challenge_sha256']:
        raise ValueError('second-seed arms use different challenge bytes')
    if rows[0]['seed'] != rows[1]['seed'] or rows[0]['task_order_seed'] != rows[1]['task_order_seed']:
        raise ValueError('second-seed arms are not seed matched')
    commands = [generation_command(Path(row['bundle']), 'seed2_pair_' + str(index))
                for index, row in enumerate(rows)]
    normalized = [[word.replace(row['run_id'], 'RUN_ID') for word in command]
                  for row, command in zip(rows, commands)]
    if normalized[0][:-2] != normalized[1] or normalized[0][-2:] != ['--job-order', 'visible-sjf']:
        raise ValueError('second-seed generation argv differs beyond job order')
    receipt = {
        'schema': 'opencode-c15-visible-sjf-seed2-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'order': 'visible_sjf_then_challenge',
        'first_pair_order': 'challenge_then_visible_sjf',
        'rows': rows,
        'generation_commands': commands,
        'command_diff_only_job_order': True,
    }
    destination = (Path(__file__).resolve().parents[1] / 'docs/experiments'
                   / 'opencode_c15_visible_sjf_seed2_pair_preparation_20260914.json')
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(destination)


if __name__ == '__main__':
    main()
