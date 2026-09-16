#!/usr/bin/env python3
"""Freeze a single-factor repeated-observation treatment after Swift/vLLM."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_RUNS = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
PREDECESSOR_ID = 'opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def replace_one(path: Path, old: str, new: str) -> None:
    source = path.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f'expected one patch anchor in {path}: {old[:100]!r}; found {source.count(old)}')
    path.write_text(source.replace(old, new, 1))


def main() -> None:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    target = RUNS / f'{RUN_ID}_prepared'
    if target.exists():
        raise FileExistsError(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    base = json.loads((source / 'PLAN.json').read_text())
    assert base['run_id'] == SOURCE_ID
    assert base['concurrency'] == 15 and base['task_count'] == 30 and base['query_count'] == 43
    assert base['max_unmodified_solver_steps'] == 6
    assert base['no_write_rescue_timeout'] == 'inf' and base['no_write_rescue_max_steps'] == 0
    assert base['external_budget_seconds'] == 3600

    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    guard_module = Path('src/modules/opencode_arc_efficiency.py')
    shutil.copy2(ROOT / guard_module, bundle / guard_module)
    runner = bundle / 'src/modules/opencode_arc_runner.py'
    evaluator = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    fallback = bundle / 'scripts/run_nvarc_opencode_fallback.py'
    pair = bundle / 'scripts/run_rlm_vision_pair.py'

    replace_one(runner, 'from urllib.parse import urlparse\n',
                'from urllib.parse import urlparse\nfrom src.modules.opencode_arc_efficiency import RepeatedObservationGuard\n')
    replace_one(runner, '    unmodified_watch_sha256: str | None = None,\n',
                '    unmodified_watch_sha256: str | None = None,\n    repeated_observation_guard: bool = False,\n')
    replace_one(runner, '    stopped_after_unmodified_step_cap = False\n',
                '    stopped_after_unmodified_step_cap = False\n'
                '    repetition_guard = RepeatedObservationGuard(scratch_dir) if repeated_observation_guard else None\n'
                '    repetition_receipt = None\n')
    replace_one(runner, '                    if max_steps is not None or max_unmodified_steps is not None:\n',
                '                    if repetition_guard is not None:\n'
                '                        repetition_receipt = repetition_guard.poll(raw_stdout)\n'
                '                        if repetition_receipt:\n'
                '                            stop_reason = "repeated_observation"\n'
                '                            os.killpg(process.pid, signal.SIGTERM)\n'
                '                            break\n'
                '                    if max_steps is not None or max_unmodified_steps is not None:\n')
    replace_one(runner, '        stopped_after_artifact or stopped_after_step_cap or stopped_after_unmodified_step_cap\n',
                '        stopped_after_artifact or stopped_after_step_cap or stopped_after_unmodified_step_cap or repetition_receipt\n')
    replace_one(runner, '            "stopped_after_unmodified_step_cap": stopped_after_unmodified_step_cap,\n',
                '            "stopped_after_unmodified_step_cap": stopped_after_unmodified_step_cap,\n'
                '            "repeated_observation": repetition_receipt,\n')

    replace_one(evaluator, 'from src.modules import opencode_arc_runner as harness  # noqa: E402\n',
                'from src.modules import opencode_arc_runner as harness  # noqa: E402\n'
                'from src.modules import opencode_arc_efficiency as efficiency\n')
    replace_one(evaluator, '    current_prompt = prompt\n',
                '    current_prompt = prompt\n    observation_recoveries = []\n')
    replace_one(evaluator, '        model_result, content, tool_trace = harness.run_opencode_agent(\n',
                '        with efficiency.thinking_recovery(scratch_dir, bool(observation_recoveries)):\n'
                '            model_result, content, tool_trace = harness.run_opencode_agent(\n')
    replace_one(evaluator,
                '            unmodified_watch_sha256=(initial_solver_sha256 if max_unmodified_solver_steps > 0 else None),\n',
                '            unmodified_watch_sha256=(initial_solver_sha256 if max_unmodified_solver_steps > 0 else None),\n'
                '            **({"repeated_observation_guard": True} if getattr(args, "repeated_observation_guard", False) else {}),\n')
    replace_one(evaluator,
                '        stage_steps_used += max(1, segment_steps) if native_mutation_stopped else segment_steps\n',
                '        stage_steps_used += max(1, segment_steps) if native_mutation_stopped else segment_steps\n'
                '        if model_result.get("stop_reason") == "repeated_observation":\n'
                '            receipt = model_result["repeated_observation"]\n'
                '            if not observation_recoveries and current_session and time.time() - started < stage_budget:\n'
                '                observation_recoveries.append(receipt)\n'
                '                current_prompt = efficiency.recovery_prompt(receipt)\n'
                '                continue\n'
                '            break\n')
    replace_one(evaluator, '            "literal_tool_replays": raw_replays,\n',
                '            "literal_tool_replays": raw_replays,\n'
                '            "observation_recoveries": observation_recoveries,\n')
    for path in (evaluator, fallback):
        replace_one(path, '    parser = argparse.ArgumentParser(description=__doc__)\n',
                    '    parser = argparse.ArgumentParser(description=__doc__)\n'
                    "    parser.add_argument('--repeated-observation-guard', action='store_true')\n")
    replace_one(pair,
                "        if bool(plan.get('early_runnable_hypothesis', False)):\n"
                "            run.insert(run.index('--detailed-training-feedback'), '--early-runnable-hypothesis')\n"
                "        return run\n",
                "        if bool(plan.get('early_runnable_hypothesis', False)):\n"
                "            run.insert(run.index('--detailed-training-feedback'), '--early-runnable-hypothesis')\n"
                "        if plan.get('repeated_observation_guard') is True:\n"
                "            run.insert(run.index('--detailed-training-feedback'), '--repeated-observation-guard')\n"
                "        return run\n")
    for path in (runner, evaluator, fallback, pair, bundle / guard_module):
        compile(path.read_text(), str(path), 'exec')

    remote = REMOTE_RUNS / RUN_ID
    plan = json.loads(json.dumps(base))
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-rlm27-ctx65-disjoint30-c15-repetition-20260914',
        'predecessor': str(REMOTE_RUNS / PREDECESSOR_ID),
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_ID, 'source_bundle': str(source),
        'repeated_observation_guard': True,
        'repeated_observation_guard_policy': 'six identical completed observations in the last 12, reset on solver.py mutation; one same-session reasoning recovery, then return preserved candidate',
        'purpose': 'Single-factor c15 repeated-observation guard versus the frozen base c15 control on the same public30 panel.',
        'comparison_scope': 'Same base weights, vLLM image, system/task prompt, panel/order/seed, c15, 65k context and 3600s clock. Only the opt-in repeated-observation detection and one recovery are active.',
        'query_labels_deployed': False, 'query_outputs_on_remote': False,
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').unlink()
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*')) if path.is_file()
    ))

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    import run_rlm_vision_pair as frozen_pair
    from run_opencode_fixed_run_budget import validate_bundle

    frozen_pair.validate_public_inputs(plan, bundle)
    generation = frozen_pair.generation_command(plan, plan['arms'][0], remote / 'text', remote / 'bundle')
    original_generation = frozen_pair.generation_command(base, base['arms'][0],
                                                         Path(base['remote_output']) / 'text',
                                                         Path(base['remote_bundle']))
    expected = [word.replace(str(REMOTE_RUNS / SOURCE_ID), str(remote)) for word in original_generation]
    expected.insert(expected.index('--detailed-training-feedback'), '--repeated-observation-guard')
    if generation != expected:
        raise RuntimeError('generation command differs beyond run paths and repeated-observation flag')
    validate_bundle(bundle)
    receipt = {
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID, 'predecessor_id': PREDECESSOR_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'generation_argv': generation, 'query_labels_deployed': False,
        'changed_source_files': [str(guard_module), str(runner.relative_to(bundle)),
                                 str(evaluator.relative_to(bundle)), str(fallback.relative_to(bundle)),
                                 str(pair.relative_to(bundle))],
    }
    (target / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RUN_ID, 'prepared', receipt['manifest_sha256'])


if __name__ == '__main__':
    main()
