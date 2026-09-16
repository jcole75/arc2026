#!/usr/bin/env python3
"""Prepare a one-factor host-training-feedback arm without dispatching it."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_RUNS = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_native_mutation_feedback_20260914_v1'
PREDECESSOR = 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260912_20260914_v1'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def replace_once(path: Path, old: str, new: str) -> None:
    value = path.read_text()
    if value.count(old) != 1:
        raise ValueError(f'{path}: expected exactly one frozen insertion point')
    path.write_text(value.replace(old, new, 1))
    compile(path.read_text(), str(path), 'exec')


def manifest(bundle: Path) -> None:
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*')) if path.is_file() and path.name != 'SHA256SUMS'
    ))


def generation(bundle: Path, plan: dict) -> list[str]:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location('native_feedback_pair', bundle / 'scripts/run_rlm_vision_pair.py')
        if spec is None or spec.loader is None:
            raise RuntimeError('frozen runner unavailable')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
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
    base = json.loads((source / 'PLAN.json').read_text())
    if (base['run_id'] != SOURCE_ID or base['concurrency'] != 15
            or base['task_count'] != 30 or base['query_count'] != 43
            or base['external_budget_seconds'] != 3600
            or base.get('native_mutation_auto_verify') is not None
            or base.get('query_labels_deployed') is not False):
        raise ValueError('source control identity changed')
    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    fallback = bundle / 'scripts/run_nvarc_opencode_fallback.py'
    runner = bundle / 'scripts/run_rlm_vision_pair.py'
    evaluator = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    if '--native-mutation-auto-verify' not in evaluator.read_text():
        raise ValueError('frozen evaluator lacks the opt-in verification implementation')
    replace_once(
        fallback,
        '    parser.add_argument("--code-delivery-reserve-seconds", type=float, default=0,',
        '    parser.add_argument("--native-mutation-auto-verify", action="store_true")\n'
        '    parser.add_argument("--code-delivery-reserve-seconds", type=float, default=0,',
    )
    replace_once(
        runner,
        "        if bool(plan.get('early_runnable_hypothesis', False)):\n"
        "            run.insert(run.index('--detailed-training-feedback'), '--early-runnable-hypothesis')\n"
        "        return run\n"
        "    run = [plan['python'], '-u', str(bundle / 'scripts/run_nvarc_opencode_fallback.py'),",
        "        if bool(plan.get('early_runnable_hypothesis', False)):\n"
        "            run.insert(run.index('--detailed-training-feedback'), '--early-runnable-hypothesis')\n"
        "        if plan.get('native_mutation_auto_verify') is True:\n"
        "            run.append('--native-mutation-auto-verify')\n"
        "        return run\n"
        "    run = [plan['python'], '-u', str(bundle / 'scripts/run_nvarc_opencode_fallback.py'),",
    )
    remote = REMOTE_RUNS / RUN_ID
    plan = json.loads(json.dumps(base))
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-c15-native-mutation-feedback-20260914',
        'predecessor': str(REMOTE_RUNS / PREDECESSOR),
        'source_run_id': SOURCE_ID, 'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'native_mutation_auto_verify': True,
        'purpose': 'Single-factor structured host training feedback after native solver mutations.',
        'comparison_scope': ('Same exposed public30 panel, prompt, model, seed, order, c15 and charged '
                             'hour as the unguarded control; only opt-in automatic mutation feedback added.'),
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(bundle)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(bundle)
    actual = generation(bundle, plan)
    original = generation(source, base)
    expected = [item.replace(str(REMOTE_RUNS / SOURCE_ID), str(remote)) for item in original]
    expected.append('--native-mutation-auto-verify')
    if actual != expected:
        raise ValueError('effective generation argv differs beyond opt-in feedback flag and run paths')
    source_files = {str(path.relative_to(source)) for path in source.rglob('*') if path.is_file()
                    and '__pycache__' not in path.parts and path.suffix not in {'.pyc', '.pyo'}}
    target_files = {str(path.relative_to(bundle)) for path in bundle.rglob('*') if path.is_file()
                    and '__pycache__' not in path.parts and path.suffix not in {'.pyc', '.pyo'}}
    if source_files != target_files:
        raise ValueError('treatment file inventory differs from control')
    changed = sorted(name for name in source_files if sha(source / name) != sha(bundle / name))
    if changed != ['PLAN.json', 'SHA256SUMS', 'scripts/run_nvarc_opencode_fallback.py',
                   'scripts/run_rlm_vision_pair.py']:
        raise ValueError(f'unexpected treatment source differences: {changed}')
    receipt = {
        'schema': 'opencode-c15-native-mutation-feedback-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'source_run_id': SOURCE_ID, 'treatment_run_id': RUN_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'treatment_manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'panel_sha256': sha(bundle / 'challenges.json'),
        'frozen_evaluator_sha256': sha(evaluator),
        'changed_bundle_paths': changed,
        'source_generation_argv': original,
        'treatment_generation_argv': actual,
        'effective_argv_diff_only_native_mutation_flag': True,
        'predecessor': PREDECESSOR,
        'query_labels_deployed': False,
        'limit': 'One matched historical seed is a mechanism diagnostic, not replicated score evidence.',
    }
    (target / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(target / 'PREPARATION_RECEIPT.json')


if __name__ == '__main__':
    main()
