#!/usr/bin/env python3
"""Prepare, but do not dispatch, an isolated compaction-continuation pair."""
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
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
BASE_ID = 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1'
CONTROL_ID = 'opencode_rlm27_ctx65k_n30_c15_native_continue_control_20260914_v1'
TREATMENT_ID = 'opencode_rlm27_ctx65k_n30_c15_native_continue_treatment_20260914_v1'
PREDECESSOR_ID = 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_treatment_20260914_v1'
RECEIPT = ROOT / 'docs/experiments/opencode_native_continue_pair_preparation_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(bundle: Path) -> None:
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*')) if path.is_file() and path.name != 'SHA256SUMS'
    ))


def patch_policy(bundle: Path) -> None:
    path = bundle / 'scripts/opencode_matched_eval_policy.py'
    source = path.read_text()
    old = '    run.extend(_original_argv() if policy == "original" else _rlm_argv())\n    return run\n'
    new = ('    run.extend(_original_argv() if policy == "original" else _rlm_argv())\n'
           '    native_continue = plan.get("native_compaction_continue", False)\n'
           '    if type(native_continue) is not bool:\n'
           '        raise ValueError("native_compaction_continue must be boolean")\n'
           '    if native_continue:\n'
           '        run.append("--native-compaction-continue")\n'
           '    return run\n')
    if source.count(old) != 1:
        raise ValueError('frozen public policy insertion point changed')
    path.write_text(source.replace(old, new, 1))
    compile(path.read_text(), str(path), 'exec')


def generation(bundle: Path) -> list[str]:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location('frozen_native_continuation_pair',
                                                      bundle / 'scripts/run_rlm_vision_pair.py')
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        plan = json.loads((bundle / 'PLAN.json').read_text())
        module.validate_public_inputs(plan, bundle)
        return module.generation_command(plan, plan['arms'][0],
                                         Path(plan['remote_output']) / 'text',
                                         Path(plan['remote_bundle']))
    finally:
        sys.path.pop(0)


def prepare(source: Path, run_id: str, predecessor: str, enabled: bool) -> Path:
    bundle = RUNS / f'{run_id}_prepared/bundle'
    if bundle.parent.exists():
        raise FileExistsError(bundle.parent)
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    patch_policy(bundle)
    plan = json.loads((bundle / 'PLAN.json').read_text())
    remote = REMOTE / run_id
    plan.update({
        'run_id': run_id,
        'experiment': run_id,
        'remote_output': str(remote),
        'remote_bundle': str(remote / 'bundle'),
        'container': f'arc-c15-native-continue-{"treatment" if enabled else "control"}-20260914-v1',
        'predecessor': str(REMOTE / predecessor),
        'source_run_id': BASE_ID,
        'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'inline_training_feedback': False,
        'native_compaction_continue': enabled,
        'purpose': 'Isolated existing native compaction continuation plugin on/off.',
        'comparison_scope': ('Same exposed public30/43 panel, system/user prompt, model, tools, '
                             'seed, order, c15 and charged hour; only continuation plugin activation differs.'),
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(bundle)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    validate_bundle(bundle)
    return bundle


def main() -> None:
    source = RUNS / f'{BASE_ID}_prepared/bundle'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    base = json.loads((source / 'PLAN.json').read_text())
    if (base.get('task_count') != 30 or base.get('query_count') != 43
            or base.get('concurrency') != 15 or base.get('seed') != 20260910
            or base.get('external_budget_seconds') != 3600
            or base.get('query_labels_deployed') is not False
            or base.get('inline_training_feedback') is not False):
        raise ValueError('source panel or baseline changed')
    control = prepare(source, CONTROL_ID, PREDECESSOR_ID, False)
    treatment = prepare(source, TREATMENT_ID, CONTROL_ID, True)
    control_files = {p.relative_to(control).as_posix() for p in control.rglob('*') if p.is_file()}
    treatment_files = {p.relative_to(treatment).as_posix() for p in treatment.rglob('*') if p.is_file()}
    if control_files != treatment_files:
        raise ValueError('pair inventory differs')
    changed = sorted(name for name in control_files if sha(control / name) != sha(treatment / name))
    if changed != ['PLAN.json', 'SHA256SUMS']:
        raise ValueError(f'pair code differs: {changed}')
    control_argv, treatment_argv = generation(control), generation(treatment)
    expected = [item.replace(CONTROL_ID, TREATMENT_ID) for item in control_argv]
    if (treatment_argv.count('--native-compaction-continue') != 1
            or [item for item in treatment_argv if item != '--native-compaction-continue'] != expected):
        raise ValueError('treatment argv differs beyond paths and native continuation flag')
    receipt = {
        'schema': 'opencode-native-continuation-pair-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'source_run_id': BASE_ID,
        'control_run_id': CONTROL_ID,
        'treatment_run_id': TREATMENT_ID,
        'predecessor_run_id': PREDECESSOR_ID,
        'control_manifest_sha256': sha(control / 'SHA256SUMS'),
        'treatment_manifest_sha256': sha(treatment / 'SHA256SUMS'),
        'code_differences_between_arms': changed,
        'only_generation_flag_difference': '--native-compaction-continue',
        'control_generation_argv': control_argv,
        'treatment_generation_argv': treatment_argv,
        'query_labels_deployed': False,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
