#!/usr/bin/env python3
"""Freeze a matched c15 no-pruning/pruning pair without dispatching inference."""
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
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1'
CONTROL_ID = 'opencode_rlm27_ctx65k_n30_c15_tool_visibility_control_20260914_v1'
TREATMENT_ID = 'opencode_rlm27_ctx65k_n30_c15_tool_visibility_pruned_20260914_v1'
PREDECESSOR = 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260912_20260914_v1'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_tool_visibility_pair_preparation_20260914.json'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'{path}: expected exactly one insertion point; got {text.count(old)}')
    path.write_text(text.replace(old, new, 1))
    compile(path.read_text(), str(path), 'exec')


def patch_common_code(bundle: Path) -> None:
    module = bundle / 'src/modules/opencode_arc_efficiency.py'
    replace_once(module,
        'UNUSED_TOOLS = ("task", "todowrite", "todoread", "skill", "glob", "grep", "question", "webfetch", "websearch")\n',
        'UNUSED_TOOLS = ("task", "todowrite", "todoread", "skill", "glob", "grep", "question", "webfetch", "websearch")\n'
        'OBSERVED_UNUSED_TOOLS = ("skill", "todowrite", "todoread", "grep")\n')
    replace_once(module,
        'def enabled(args):\n    return getattr(args, "arc_efficiency_profile", "legacy") == PROFILE\n\n\n',
        'def enabled(args):\n    return getattr(args, "arc_efficiency_profile", "legacy") == PROFILE\n\n\n'
        'def prune_observed_unused_tools(workspace: Path):\n'
        '    """Hide tool schemas with no calls in the sealed recent HTTP census."""\n'
        '    path = workspace / "opencode.json"\n'
        '    config = json.loads(path.read_text())\n'
        '    permissions = config.setdefault("permission", {})\n'
        '    for tool in OBSERVED_UNUSED_TOOLS:\n'
        '        permissions[tool] = "deny"\n'
        '    path.write_text(json.dumps(config, indent=2) + "\\n")\n'
        '    return {"disabled_tools": list(OBSERVED_UNUSED_TOOLS),\n'
        '            "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}\n\n\n')

    evaluator = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    replace_once(evaluator,
        '    atomic_commit_tool = bool(getattr(args, "atomic_commit_tool", False))\n',
        '    if bool(getattr(args, "prune_unused_opencode_tools", False)):\n'
        '        workspace_preflight["pruned_unused_opencode_tools"] = (\n'
        '            efficiency.prune_observed_unused_tools(scratch_dir)\n'
        '        )\n'
        '    atomic_commit_tool = bool(getattr(args, "atomic_commit_tool", False))\n')

    fallback = bundle / 'scripts/run_nvarc_opencode_fallback.py'
    replace_once(fallback,
        '    parser.add_argument("--detailed-training-feedback", action="store_true")\n',
        '    parser.add_argument("--prune-unused-opencode-tools", action="store_true")\n'
        '    parser.add_argument("--detailed-training-feedback", action="store_true")\n')

    runner = bundle / 'scripts/run_rlm_vision_pair.py'
    replace_once(runner,
        '    validate_early_runnable_hypothesis_plan(plan)\n'
        '    if plan.get(\'public_eval_comparison\'):\n',
        '    validate_early_runnable_hypothesis_plan(plan)\n'
        '    if type(plan.get("prune_unused_opencode_tools", False)) is not bool:\n'
        '        raise ValueError("prune_unused_opencode_tools must be a boolean")\n'
        '    if plan.get(\'public_eval_comparison\'):\n')
    replace_once(runner,
        "        if plan.get('repeated_observation_guard') is True:\n"
        "            run.insert(run.index('--detailed-training-feedback'), '--repeated-observation-guard')\n"
        '        return run\n',
        "        if plan.get('repeated_observation_guard') is True:\n"
        "            run.insert(run.index('--detailed-training-feedback'), '--repeated-observation-guard')\n"
        '        if plan.get("prune_unused_opencode_tools") is True:\n'
        '            run.insert(run.index("--detailed-training-feedback"), "--prune-unused-opencode-tools")\n'
        '        return run\n')


def manifest(bundle: Path) -> None:
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*')) if path.is_file() and path.name != 'SHA256SUMS'
    ))


def generation(bundle: Path, plan: dict) -> list[str]:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location('frozen_tool_pair', bundle / 'scripts/run_rlm_vision_pair.py')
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


def make_bundle(source: Path, run_id: str, predecessor: str, prune: bool) -> tuple[Path, dict, list[str]]:
    target = RUNS / f'{run_id}_prepared'
    if target.exists():
        raise FileExistsError(target)
    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    patch_common_code(bundle)
    plan = json.loads((bundle / 'PLAN.json').read_text())
    remote = REMOTE / run_id
    plan.update({
        'run_id': run_id, 'experiment': run_id, 'remote_output': str(remote),
        'remote_bundle': str(remote / 'bundle'), 'container': run_id.replace('opencode_rlm27_ctx65k_n30_c15_', 'arc-c15-').replace('_20260914_v1', '-20260914'),
        'predecessor': str(REMOTE / predecessor), 'source_run_id': SOURCE_ID,
        'source_bundle': str(source), 'dispatch_status': 'prepared_not_dispatched',
        'prune_unused_opencode_tools': prune,
        'purpose': 'Isolate observed-unused OpenCode tool-schema visibility at fixed guard-12 c15 policy.',
        'comparison_scope': ('Same exposed public30 panel, system/task prompt, model, serving, seed, order, '
                             '15 slots and startup-inclusive 3,600-second cutoff; only unused-tool visibility varies.'),
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(bundle)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(bundle)
    argv = generation(bundle, plan)
    return bundle, plan, argv


def main() -> None:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    base = json.loads((source / 'PLAN.json').read_text())
    if (base['run_id'] != SOURCE_ID or base['concurrency'] != 15
            or base['task_count'] != 30 or base['query_count'] != 43
            or base['external_budget_seconds'] != 3600
            or base.get('repeated_observation_guard') is not True
            or base.get('query_labels_deployed') is not False):
        raise ValueError('frozen guard control identity changed')
    control, cplan, cargv = make_bundle(source, CONTROL_ID, PREDECESSOR, False)
    treatment, tplan, targv = make_bundle(source, TREATMENT_ID, CONTROL_ID, True)
    source_argv = generation(source, base)
    expected_control = [v.replace(str(REMOTE / SOURCE_ID), str(REMOTE / CONTROL_ID)) for v in source_argv]
    if cargv != expected_control:
        raise ValueError('new control command differs from historical guard beyond run paths')
    expected_treatment = [v.replace(str(REMOTE / CONTROL_ID), str(REMOTE / TREATMENT_ID)) for v in cargv]
    expected_treatment.insert(expected_treatment.index('--detailed-training-feedback'),
                              '--prune-unused-opencode-tools')
    if targv != expected_treatment:
        raise ValueError('treatment command differs beyond paths and pruning flag')
    all_files = {p.relative_to(control).as_posix() for p in control.rglob('*') if p.is_file()}
    if all_files != {p.relative_to(treatment).as_posix() for p in treatment.rglob('*') if p.is_file()}:
        raise ValueError('bundle inventories differ')
    if {p for p in all_files if sha(control / p) != sha(treatment / p)} != {'PLAN.json', 'SHA256SUMS'}:
        raise ValueError('treatment code differs from control')
    receipt = {
        'schema': 'opencode-c15-tool-visibility-pair-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'source_run_id': SOURCE_ID, 'control_run_id': CONTROL_ID, 'treatment_run_id': TREATMENT_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'control_manifest_sha256': sha(control / 'SHA256SUMS'),
        'treatment_manifest_sha256': sha(treatment / 'SHA256SUMS'),
        'panel_sha256': sha(control / 'challenges.json'),
        'control_argv': cargv, 'treatment_argv': targv,
        'code_identical_between_pair': True,
        'predecessor_chain': [PREDECESSOR, CONTROL_ID, TREATMENT_ID],
        'query_labels_deployed': False,
        'limit': 'Prepared source identity only; GH200 1.18.23 forwarded payload and score-time remain untested.',
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
