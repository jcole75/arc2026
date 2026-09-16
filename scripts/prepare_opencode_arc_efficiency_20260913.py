#!/usr/bin/env python3
"""Freeze ARC prompt cleanup on the exact Swift control bundle, not a moving checkout."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
OLD = 'qwen38_swift_gh200_opencode_n30_c16_hour_20260913_v1'
NEW = 'qwen38_swift_clean_gh200_opencode_n30_c16_hour_20260913_v1'


def patch(path, old, new, expected=1):
    source = path.read_text()
    if source.count(old) != expected:
        raise RuntimeError(f'Expected one anchor in {path.name}: {old[:90]!r}, got {source.count(old)}')
    path.write_text(source.replace(old, new, 1))


def main():
    source = ARCHIVE / (OLD + '_prepared')
    target = ARCHIVE / (NEW + '_prepared')
    target.mkdir(exist_ok=False)
    bundle = target / 'bundle'
    shutil.copytree(source / 'bundle', bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('src/modules/opencode_arc_efficiency.py', 'scripts/arc_training_repl.py',
                 'scripts/smoke_opencode_arc_efficiency.py'):
        shutil.copy2(ROOT / name, bundle / name)
    runner = bundle / 'src/modules/opencode_arc_runner.py'
    patch(runner, 'from urllib.parse import urlparse\n',
          'from urllib.parse import urlparse\nfrom src.modules.opencode_arc_efficiency import RepeatedObservationGuard\n')
    patch(runner, '    unmodified_watch_sha256: str | None = None,\n',
          '    unmodified_watch_sha256: str | None = None,\n    repeated_observation_guard: bool = False,\n')
    patch(runner, '    stopped_after_unmodified_step_cap = False\n',
          '    stopped_after_unmodified_step_cap = False\n    repetition_guard = RepeatedObservationGuard(scratch_dir) if repeated_observation_guard else None\n    repetition_receipt = None\n')
    patch(runner, '                    if max_steps is not None or max_unmodified_steps is not None:\n',
          '''                    if repetition_guard is not None:
                        repetition_receipt = repetition_guard.poll(raw_stdout)
                        if repetition_receipt:
                            stop_reason = "repeated_observation"
                            os.killpg(process.pid, signal.SIGTERM)
                            break
                    if max_steps is not None or max_unmodified_steps is not None:
''')
    patch(runner, '        stopped_after_artifact or stopped_after_step_cap or stopped_after_unmodified_step_cap\n',
          '        stopped_after_artifact or stopped_after_step_cap or stopped_after_unmodified_step_cap or repetition_receipt\n')
    patch(runner, '            "stopped_after_unmodified_step_cap": stopped_after_unmodified_step_cap,\n',
          '            "stopped_after_unmodified_step_cap": stopped_after_unmodified_step_cap,\n            "repeated_observation": repetition_receipt,\n')
    evaluator = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    patch(evaluator, 'from src.modules import opencode_arc_runner as harness  # noqa: E402\n',
          'from src.modules import opencode_arc_runner as harness  # noqa: E402\nfrom src.modules import opencode_arc_efficiency as efficiency\n')
    patch(evaluator, '    identity = autonomous_artifact_identity(args)\n',
          '    if efficiency.enabled(args):\n        return {"arc_efficiency_profile": efficiency.PROFILE, "autonomous_contract": "integrated_in_system_prompt"}\n    identity = autonomous_artifact_identity(args)\n')
    patch(evaluator, '    raw_replays = 0\n', '    raw_replays = 0\n    observation_recoveries = []\n')
    patch(evaluator, '    current_prompt = prompt\n', '    current_prompt = efficiency.stage_prompt(name, prompt, args)\n')
    patch(evaluator, '        model_result, content, tool_trace = harness.run_opencode_agent(\n',
          '        with efficiency.thinking_recovery(scratch_dir, bool(observation_recoveries)):\n            model_result, content, tool_trace = harness.run_opencode_agent(\n')
    patch(evaluator, '            unmodified_watch_sha256=(initial_solver_sha256 if max_unmodified_solver_steps > 0 else None),\n',
          '            unmodified_watch_sha256=(initial_solver_sha256 if max_unmodified_solver_steps > 0 else None),\n            **({"repeated_observation_guard": True} if efficiency.enabled(args) else {}),\n')
    patch(evaluator, '        stage_steps_used += max(1, segment_steps) if native_mutation_stopped else segment_steps\n',
          '''        stage_steps_used += max(1, segment_steps) if native_mutation_stopped else segment_steps
        if model_result.get("stop_reason") == "repeated_observation":
            receipt = model_result["repeated_observation"]
            if not observation_recoveries and current_session and time.time() - started < stage_budget:
                observation_recoveries.append(receipt)
                current_prompt = efficiency.recovery_prompt(receipt)
                continue
            break
''')
    patch(evaluator, '            "literal_tool_replays": raw_replays,\n',
          '            "literal_tool_replays": raw_replays,\n            "observation_recoveries": observation_recoveries,\n')
    patch(evaluator, '    native_compaction_receipt = stage_native_compaction_continue_plugin(scratch_dir, args)\n',
          '''    if efficiency.enabled(args):
        if not prompt_only_test_inputs:
            raise ValueError("ARC efficiency profile requires prompt-only test inputs")
        workspace_preflight['arc_efficiency'] = efficiency.install(scratch_dir, args)
    native_compaction_receipt = stage_native_compaction_continue_plugin(scratch_dir, args)
''', expected=2)
    patch(evaluator, '    delivery_reserve, solver_timeout = _code_delivery_budget(\n',
          '''    if efficiency.enabled(args):
        solver_prompt_used = efficiency.task_prompt(
            task, scratch_dir, args, harness.format_grid_compact,
            initial_solver=initial_solver, pseudocode_entry=pseudocode_entry,
        )
        if rlm_vision:
            solver_prompt_used += '\\n\\n' + IMAGE_PROMPT
    delivery_reserve, solver_timeout = _code_delivery_budget(
''')
    for path in (evaluator, bundle / 'scripts/run_nvarc_opencode_fallback.py'):
        patch(path, '    parser = argparse.ArgumentParser(description=__doc__)\n',
              "    parser = argparse.ArgumentParser(description=__doc__)\n    parser.add_argument('--arc-efficiency-profile', choices=('legacy', 'arc_v1'), default='legacy')\n")
    fallback = bundle / 'scripts/run_nvarc_opencode_fallback.py'
    # Resume manifests must distinguish this treatment from the control.
    text = fallback.read_text()
    anchor = '**protocol.autonomous_artifact_identity(args),'
    assert text.count(anchor) == 2
    text = text.replace(anchor, anchor + "\n            **({'arc_efficiency_profile': 'arc_v1'} if protocol.efficiency.enabled(args) else {}),")
    fallback.write_text(text)
    for path in (runner, evaluator, fallback):
        compile(path.read_text(), str(path), 'exec')
    controller = (source / 'controller.py').read_text()
    (target / 'controller.py').write_text(controller)
    plan = json.loads((source / 'PLAN.json').read_text())
    plan = json.loads(json.dumps(plan).replace(OLD, NEW).replace('arc-qwen38-swift-gh200-n30', 'arc-qwen38-swift-clean-gh200-n30'))
    plan.update(arm='swift_clean', title='Swift Qwen3.8-27B · ARC prompt cleanup',
                purpose='Matched 30-task rolling-admission test of ARC prompt and repeated-observation recovery',
                source_run_id=OLD, arc_efficiency_profile='arc_v1',
                comparison_scope='Same Swift checkpoint, GGUF server, c16, 65k context, 32k output, xhigh, panel, seed and one-hour clock; only prompt/tool/REPL/loop recovery changes.',
                controller_sha256=hashlib.sha256(controller.encode()).hexdigest())
    plan['generation_arguments'] += ['--arc-efficiency-profile', 'arc_v1']
    for path in (target / 'PLAN.json', bundle / 'PLAN.json'):
        path.write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').write_text('\n'.join(
        f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(bundle)}'
        for p in sorted(bundle.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS') + '\n')
    (target / 'PREPARATION_RECEIPT.json').write_text(json.dumps({
        'status': 'prepared_pending_native_smoke', 'run_id': NEW,
        'source_run_id': OLD, 'query_labels_deployed': False,
        'bundle_manifest_sha256': hashlib.sha256((bundle / 'SHA256SUMS').read_bytes()).hexdigest(),
    }, indent=2) + '\n')
    print(target)


if __name__ == '__main__':
    main()
