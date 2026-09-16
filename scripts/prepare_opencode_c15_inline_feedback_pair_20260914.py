#!/usr/bin/env python3
"""Freeze a same-code public30 pair for host-relay training feedback; do not dispatch."""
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
BASE_ID = 'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v4'
CONTROL_ID = 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1'
TREATMENT_ID = 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_treatment_20260914_v1'
PREDECESSOR_ID = 'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v5'
RECEIPT = ROOT / 'docs/experiments/opencode_inline_feedback_pair_preparation_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f'frozen insertion point changed: {old[:75]!r} count={source.count(old)}')
    return source.replace(old, new, 1)


def extract(source: str, start: str, end: str) -> str:
    first = source.index(start)
    return source[first:source.index(end, first)]


def patch_runner(bundle: Path) -> None:
    path = bundle / 'src/modules/opencode_arc_runner.py'
    frozen = path.read_text()
    current = (ROOT / 'src/modules/opencode_arc_runner.py').read_text()
    injection = extract(current, 'def inject_training_feedback_http_request(', 'class LocalModelRelay:')
    frozen = replace_once(frozen, 'class LocalModelRelay:', injection + 'class LocalModelRelay:')
    old_class = extract(frozen, 'class LocalModelRelay:', 'def native_bash_timeout_env(')
    new_class = extract(current, 'class LocalModelRelay:', 'def native_bash_timeout_env(')
    frozen = replace_once(frozen, old_class, new_class)
    before, agent = frozen.split('def run_opencode_agent(', 1)
    agent = replace_once(agent,
        '    atomic_commit_handler: Callable[[bytes], dict[str, Any]] | None = None,\n',
        '    atomic_commit_handler: Callable[[bytes], dict[str, Any]] | None = None,\n'
        '    inline_feedback_handler: Callable[[bytes], dict[str, Any]] | None = None,\n'
        '    inline_feedback_source_path: Path | None = None,\n')
    agent = replace_once(agent,
        '    if prompt_image_context and not relay_available:\n',
        '    if inline_feedback_handler is not None and (not sandbox or sandbox_network_mode != "isolated"):\n'
        '        raise ValueError("inline feedback requires the isolated model relay")\n'
        '    if inline_feedback_source_path is not None and inline_feedback_handler is None:\n'
        '        raise ValueError("inline feedback source requires a host verifier callback")\n'
        '    if prompt_image_context and not relay_available:\n')
    agent = replace_once(agent,
        '            atomic_commit_handler=atomic_commit_handler,\n',
        '            atomic_commit_handler=atomic_commit_handler,\n'
        '            inline_feedback_handler=inline_feedback_handler,\n'
        '            inline_feedback_source_path=inline_feedback_source_path,\n')
    agent = replace_once(agent,
        '            "native_compaction_continue_events": native_compaction_events,\n',
        '            "inline_feedback_events": (list(getattr(relay, "inline_feedback_events", []))\n'
        '                                       if relay is not None else []),\n'
        '            "native_compaction_continue_events": native_compaction_events,\n')
    path.write_text(before + 'def run_opencode_agent(' + agent)
    compile(path.read_text(), str(path), 'exec')


def patch_evaluator(bundle: Path) -> None:
    path = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    frozen = path.read_text()
    current = (ROOT / 'scripts/eval_opencode_precommit_reconcile_arc2.py').read_text()
    block = extract(current, '    inline_training_feedback = bool(getattr(args, "inline_training_feedback", False))\n',
                    '    current_prompt = efficiency.stage_prompt(')
    frozen = replace_once(frozen,
        '    stage_budget = float(args.stage_timeout if timeout_s is None else timeout_s)\n',
        '    stage_budget = float(args.stage_timeout if timeout_s is None else timeout_s)\n' + block)
    frozen = replace_once(frozen,
        '            completed_candidate_sink=getattr(args, "_completed_candidate_sink", None),\n',
        '            inline_feedback_handler=inline_feedback_handler,\n'
        '            inline_feedback_source_path=(scratch_dir / "solver.py" if inline_training_feedback else None),\n'
        '            completed_candidate_sink=getattr(args, "_completed_candidate_sink", None),\n')
    frozen = replace_once(frozen,
        '    usage = _sum_stage_usage([result.get("usage") or {} for result in segment_results])\n',
        '    usage = _sum_stage_usage([result.get("usage") or {} for result in segment_results])\n'
        '    inline_feedback_events = [event for result in segment_results\n'
        '                              for event in result.get("inline_feedback_events", [])]\n')
    frozen = replace_once(frozen,
        '            "native_mutation_journal": native_mutation_journal,\n',
        '            "native_mutation_journal": native_mutation_journal,\n'
        '            "inline_training_feedback": inline_training_feedback,\n'
        '            "inline_feedback_events": inline_feedback_events,\n')
    cli = extract(current, '    parser.add_argument(\n        "--inline-training-feedback",',
                  '    parser.add_argument(\n        "--atomic-tool-runtime-node-modules",')
    frozen = replace_once(frozen,
        '    parser.add_argument(\n        "--atomic-tool-runtime-node-modules",',
        cli + '    parser.add_argument(\n        "--atomic-tool-runtime-node-modules",')
    validation = extract(current,
        '    if not math.isfinite(args.inline_training_feedback_timeout)',
        '    if args.native_mutation_auto_verify and (')
    frozen = replace_once(frozen,
        '    if args.no_write_rescue_timeout < 0:\n',
        validation + '    if args.no_write_rescue_timeout < 0:\n')
    path.write_text(frozen)
    compile(frozen, str(path), 'exec')


def patch_fallback(bundle: Path) -> None:
    path = bundle / 'scripts/run_nvarc_opencode_fallback.py'
    source = path.read_text()
    source = replace_once(source,
        '    parser.add_argument("--detailed-training-feedback", action="store_true")\n',
        '    parser.add_argument("--detailed-training-feedback", action="store_true")\n'
        '    parser.add_argument("--inline-training-feedback", action="store_true")\n'
        '    parser.add_argument("--inline-training-feedback-timeout", type=float, default=30.0)\n')
    source = replace_once(source,
        '    if args.code_delivery_reserve_seconds < 0:\n',
        '    if not math.isfinite(args.inline_training_feedback_timeout) or not 0 < args.inline_training_feedback_timeout <= 120:\n'
        '        raise SystemExit("inline training feedback timeout must be between 0 and 120 seconds")\n'
        '    if args.inline_training_feedback and (not args.single_code_only or not args.prompt_only_test_inputs\n'
        '        or not args.detailed_training_feedback or not args.opencode_sandbox\n'
        '        or args.sandbox_network_mode != "isolated" or args.atomic_commit_tool):\n'
        '        raise SystemExit("inline training feedback requires isolated prompt-only code mode")\n'
        '    if args.code_delivery_reserve_seconds < 0:\n')
    source = replace_once(source,
        '            "detailed_training_feedback": bool(getattr(args, "detailed_training_feedback", False)),\n',
        '            "detailed_training_feedback": bool(getattr(args, "detailed_training_feedback", False)),\n'
        '            "inline_training_feedback": bool(getattr(args, "inline_training_feedback", False)),\n'
        '            "inline_training_feedback_timeout": float(getattr(args, "inline_training_feedback_timeout", 30.0)),\n')
    path.write_text(source)
    compile(source, str(path), 'exec')


def patch_controller(bundle: Path) -> None:
    path = bundle / 'scripts/run_rlm_vision_pair.py'
    source = path.read_text()
    current = (ROOT / 'scripts/run_rlm_vision_pair.py').read_text()
    helper = extract(current, 'def _append_inline_training_feedback_flags(', 'def generation_command(')
    source = replace_once(source, 'def generation_command(', helper + 'def generation_command(')
    source = replace_once(source,
        '        return _append_passive_candidate_flags(run, plan)\n',
        '        return _append_inline_training_feedback_flags(_append_passive_candidate_flags(run, plan), plan)\n')
    path.write_text(source)
    compile(source, str(path), 'exec')


def manifest(bundle: Path) -> None:
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*')) if path.is_file() and path.name != 'SHA256SUMS'
    ))


def generation(bundle: Path) -> list[str]:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location('frozen_inline_pair', bundle / 'scripts/run_rlm_vision_pair.py')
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
    patch_runner(bundle)
    patch_evaluator(bundle)
    patch_fallback(bundle)
    patch_controller(bundle)
    shutil.copy2(ROOT / 'scripts/opencode_inline_training_verifier.py',
                 bundle / 'scripts/opencode_inline_training_verifier.py')
    plan = json.loads((bundle / 'PLAN.json').read_text())
    remote = REMOTE / run_id
    plan.update({
        'run_id': run_id, 'experiment': run_id,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': f'arc-c15-inline-feedback-{"treatment" if enabled else "control"}-20260914-v1',
        'predecessor': str(REMOTE / predecessor),
        'source_run_id': BASE_ID, 'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'passive_candidate_prompt': True, 'passive_candidate_capture': None,
        'inline_training_feedback': enabled,
        'inline_training_feedback_timeout': 30.0,
        'purpose': 'One-factor host-relay training feedback after native solver mutation.',
        'comparison_scope': ('Same exposed public30/43 panel, system/user prompt, model, tools, '
                             'seed, order, c15 and charged hour; only inline training feedback differs.'),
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
        or base.get('concurrency') != 15 or base.get('external_budget_seconds') != 3600
        or base.get('query_labels_deployed') is not False):
        raise ValueError('source panel or budget changed')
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
    expected.extend(['--inline-training-feedback', '--inline-training-feedback-timeout', '30.0'])
    if treatment_argv != expected:
        raise ValueError('treatment argv differs beyond run paths and inline-feedback flag')
    receipt = {
        'schema': 'opencode-inline-feedback-pair-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'source_run_id': BASE_ID, 'control_run_id': CONTROL_ID,
        'treatment_run_id': TREATMENT_ID,
        'predecessor_run_id': PREDECESSOR_ID,
        'panel_sha256': sha(control / 'challenges.json'),
        'changed_files_between_pair': changed,
        'control_manifest_sha256': sha(control / 'SHA256SUMS'),
        'treatment_manifest_sha256': sha(treatment / 'SHA256SUMS'),
        'control_argv': control_argv, 'treatment_argv': treatment_argv,
        'query_labels_deployed': False,
        'limit': 'Local preparation only; remote import, actual payloads, GPU score and charged overhead unverified.',
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
