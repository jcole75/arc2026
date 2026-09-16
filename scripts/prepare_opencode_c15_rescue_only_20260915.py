#!/usr/bin/env python3
"""Prepare a rescue-enabled arm that skips only conditional thinking repair."""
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
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_rescue_only_preparation_20260915.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'{path}: expected one patch point, found {text.count(old)}')
    path.write_text(text.replace(old, new, 1))
    compile(path.read_text(), str(path), 'exec')


def patch_bundle(bundle: Path) -> None:
    evaluator = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    replace_once(
        evaluator,
        'def evaluate_code_only_task(\n',
        'def should_run_first_candidate_thinking_repair(args, first_candidate):\n'
        '    """Keep candidate capture fixed while gating only conditional repair entry."""\n'
        '    return bool(\n'
        '        first_candidate.get("captured")\n'
        '        and not first_candidate.get("training_passed")\n'
        '        and not getattr(args, "disable_first_candidate_thinking_repair", False)\n'
        '    )\n\n\n'
        'def evaluate_code_only_task(\n',
    )
    replace_once(
        evaluator,
        "        if first_candidate.get('captured') and not first_candidate.get('training_passed'):\n",
        "        first_candidate_thinking_repair_disabled = bool(\n"
        "            getattr(args, 'disable_first_candidate_thinking_repair', False)\n"
        "        )\n"
        "        first_candidate_thinking_repair_eligible = bool(\n"
        "            first_candidate.get('captured') and not first_candidate.get('training_passed')\n"
        "        )\n"
        "        if should_run_first_candidate_thinking_repair(args, first_candidate):\n",
    )
    replace_once(
        evaluator,
        '        "no_write_rescue_ran": no_write_rescue_ran,\n',
        '        "no_write_rescue_ran": no_write_rescue_ran,\n'
        '        "first_candidate_thinking_repair_disabled": bool(\n'
        '            getattr(args, "disable_first_candidate_thinking_repair", False)\n'
        '        ),\n'
        '        "first_candidate_thinking_repair_eligible": bool(\n'
        '            no_write_rescue_ran\n'
        '            and no_write_rescue_stage\n'
        '            and no_write_rescue_stage.get("model_result", {})\n'
        '                .get("first_candidate_stop", {}).get("captured")\n'
        '            and not no_write_rescue_stage.get("model_result", {})\n'
        '                .get("first_candidate_stop", {}).get("training_passed")\n'
        '        ),\n',
    )
    replace_once(
        evaluator,
        '            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n',
        '            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n'
        '            "disable_first_candidate_thinking_repair": bool(\n'
        '                getattr(args, "disable_first_candidate_thinking_repair", False)\n'
        '            ),\n',
    )

    fallback = bundle / 'scripts/run_nvarc_opencode_fallback.py'
    replace_once(
        fallback,
        '    parser.add_argument("--no-write-rescue-disable-thinking", action="store_true")\n',
        '    parser.add_argument("--no-write-rescue-disable-thinking", action="store_true")\n'
        '    parser.add_argument("--disable-first-candidate-thinking-repair", action="store_true")\n',
    )
    replace_once(
        fallback,
        '            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n',
        '            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n'
        '            "disable_first_candidate_thinking_repair": bool(\n'
        '                getattr(args, "disable_first_candidate_thinking_repair", False)\n'
        '            ),\n',
    )
    replace_once(
        fallback,
        '        "no_write_rescue_disable_thinking": bool(args.no_write_rescue_disable_thinking),\n',
        '        "no_write_rescue_disable_thinking": bool(args.no_write_rescue_disable_thinking),\n'
        '        "disable_first_candidate_thinking_repair": bool(\n'
        '            args.disable_first_candidate_thinking_repair\n'
        '        ),\n',
    )

    runner = bundle / 'scripts/run_rlm_vision_pair.py'
    indented_marker = (
        "            if plan.get('no_write_rescue_disable_thinking') is True:\n"
        "                run.append('--no-write-rescue-disable-thinking')\n"
    )
    indented_addition = indented_marker + (
        "            if plan.get('disable_first_candidate_thinking_repair') is True:\n"
        "                run.append('--disable-first-candidate-thinking-repair')\n"
    )
    outer_marker = (
        "        if plan.get('no_write_rescue_disable_thinking') is True:\n"
        "            run.append('--no-write-rescue-disable-thinking')\n"
    )
    outer_addition = outer_marker + (
        "        if plan.get('disable_first_candidate_thinking_repair') is True:\n"
        "            run.append('--disable-first-candidate-thinking-repair')\n"
    )
    text = runner.read_text()
    if text.count(indented_marker) != 1 or text.count(outer_marker) != 1:
        raise ValueError(
            f'{runner}: command patch points changed: '
            f'{text.count(indented_marker)} indented, {text.count(outer_marker)} outer'
        )
    runner.write_text(
        text.replace(indented_marker, indented_addition, 1)
            .replace(outer_marker, outer_addition, 1)
    )
    compile(runner.read_text(), str(runner), 'exec')


def normalized(argv: list[str], run_id: str) -> list[str]:
    root = str(REMOTE / run_id)
    return [value.replace(root, '<RUN>') for value in argv]


def main() -> None:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    source_plan = json.loads((source / 'PLAN.json').read_text())
    if (
        source_plan.get('run_id') != SOURCE_ID
        or source_plan.get('no_write_rescue_timeout') != 'inf'
        or source_plan.get('no_write_rescue_disable_thinking') is not True
        or source_plan.get('task_count') != 30
        or source_plan.get('query_count') != 43
        or source_plan.get('concurrency') != 15
        or source_plan.get('external_budget_seconds') != 3600
        or source_plan.get('query_labels_deployed') is not False
    ):
        raise ValueError('source rescue-ON identity changed')

    target = RUNS / f'{RUN_ID}_prepared/bundle'
    if target.parent.exists():
        raise FileExistsError(target.parent)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    patch_bundle(target)
    plan = json.loads((target / 'PLAN.json').read_text())
    plan.update({
        'run_id': RUN_ID,
        'experiment': RUN_ID,
        'remote_output': str(REMOTE / RUN_ID),
        'remote_bundle': str(REMOTE / RUN_ID / 'bundle'),
        'container': 'arc-c15-rescue-only-seed20260910-20260915',
        'predecessor': str(REMOTE / SOURCE_ID),
        'source_run_id': SOURCE_ID,
        'dispatch_status': 'prepared_not_dispatched',
        'disable_first_candidate_thinking_repair': True,
        'purpose': 'Isolate the incremental full-system value and cost of conditional thinking repair with rescue held enabled.',
        'comparison_scope': ('Compare against the frozen rescue-ON arm. Preserve panel, order, seed, model, '
                             'serving, concurrency, clock, main solver, rescue, capture, verifier, finalization '
                             'and exporter. Skip only entry into first_candidate_thinking_repair.'),
        'comparison_limit': ('Prepared exposed-panel development attribution arm. A training-failing first '
                             'candidate keeps the incumbent exporter behavior; this treatment does not add '
                             'candidate eligibility or selection.'),
    })
    (target / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=target, check=True)

    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(target)
    treatment_argv = generation(target, plan)
    source_argv = generation(source, source_plan)
    expected = normalized(source_argv, SOURCE_ID)
    actual = normalized(treatment_argv, RUN_ID)
    extra = '--disable-first-candidate-thinking-repair'
    if actual.count(extra) != 1:
        raise ValueError('treatment command must carry exactly one repair-disable flag')
    actual_without_flag = [value for value in actual if value != extra]
    if actual_without_flag != expected:
        raise ValueError('treatment command differs beyond repair-disable flag and run paths')

    evaluator = target / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    fallback = target / 'scripts/run_nvarc_opencode_fallback.py'
    if evaluator.read_text().count('disable_first_candidate_thinking_repair') != 5:
        raise ValueError('unexpected evaluator repair-disable surface')
    if fallback.read_text().count('disable_first_candidate_thinking_repair') != 4:
        raise ValueError('unexpected fallback repair-disable surface')

    import argparse
    import importlib.util
    import sys
    sys.path.insert(0, str(target / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location('rescue_only_protocol_fixture', evaluator)
        if spec is None or spec.loader is None:
            raise RuntimeError('patched evaluator unavailable')
        protocol = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(protocol)
    finally:
        sys.path.pop(0)
    captured_failure = {'captured': True, 'training_passed': False, 'source_sha256': 'fixed-candidate'}
    control_args = argparse.Namespace(disable_first_candidate_thinking_repair=False)
    treatment_args = argparse.Namespace(disable_first_candidate_thinking_repair=True)
    if not protocol.should_run_first_candidate_thinking_repair(control_args, captured_failure):
        raise ValueError('control fixture must enter repair')
    if protocol.should_run_first_candidate_thinking_repair(treatment_args, captured_failure):
        raise ValueError('treatment fixture must skip repair')
    if captured_failure != {
        'captured': True, 'training_passed': False, 'source_sha256': 'fixed-candidate'
    }:
        raise ValueError('repair gate mutated the captured candidate fixture')

    receipt = {
        'schema': 'opencode-c15-rescue-only-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'source_run_id': SOURCE_ID,
        'run_id': RUN_ID,
        'comparison_reference': 'current frozen rescue-ON arm',
        'only_generation_command_difference': extra,
        'repair_gate_only': True,
        'deterministic_boundary_fixture': {
            'captured_candidate_sha256': 'fixed-candidate',
            'control_enters_repair': True,
            'treatment_enters_repair': False,
            'candidate_fixture_unchanged': True,
        },
        'candidate_capture_changed': False,
        'export_eligibility_changed': False,
        'query_labels_deployed': False,
        'task_count': plan['task_count'],
        'query_count': plan['query_count'],
        'concurrency': plan['concurrency'],
        'budget_seconds': plan['external_budget_seconds'],
        'panel_sha256': sha(target / 'challenges.json'),
        'manifest_sha256': sha(target / 'SHA256SUMS'),
        'generation_argv': treatment_argv,
        'pro_source_first_audit': str(ROOT / 'docs/experiments/gpt6_pro_rescue_repair_source_first_audit_20260915.md'),
        'dispatch_gate': ('Do not dispatch until rescue-ON is terminal and the package result makes repair '
                          'attribution consequential.'),
        'limit': ('Preparation and command/source checks do not prove identical live first-candidate capture; '
                  'run a deterministic boundary fixture before dispatch.'),
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
