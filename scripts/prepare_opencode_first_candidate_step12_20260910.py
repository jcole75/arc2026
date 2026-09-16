#!/usr/bin/env python3
"""Freeze the max-unmodified-steps=12 first-candidate control ablation.

This is local preparation only.  It clones the frozen first-candidate/thinking-
repair seed-10 control, changes the provisional-source threshold from six to
twelve completed unchanged-solver steps, updates identity/predecessor metadata,
and validates the actual generated command, fallback parser/worker propagation,
public panel bytes, and manifest.  It does not dispatch or run inference.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
RUNS = Path('/media/jcole75/8T/arc2026-runs')
SOURCE_RUN = 'opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910'
RUN_ID = 'opencode_rlm27_first_candidate_step12_halfbudget_random15_20260910'
SOURCE_ROOT = RUNS / f'{SOURCE_RUN}_prepared'
SOURCE_BUNDLE = SOURCE_ROOT / 'bundle'
OUTPUT_ROOT = RUNS / f'{RUN_ID}_prepared'
BUNDLE = OUTPUT_ROOT / 'bundle'
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
REMOTE_OUTPUT = f'{REMOTE_ROOT}/{RUN_ID}'
REMOTE_BUNDLE = f'{REMOTE_OUTPUT}/bundle'
PREDECESSOR = f'{REMOTE_ROOT}/opencode_rlm27_first_candidate_preload_halfbudget_seed09_random15_20260910'
CONTAINER = 'arc-rlm27-first-candidate-step12-halfbudget-20260910'
SEED = 20260910
SOURCE_MAX = 6
TREATMENT_MAX = 12
PANEL_SHA = 'd4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0'
RUNNER_PATH = 'scripts/run_rlm_vision_pair.py'
FALLBACK_PATH = 'scripts/run_nvarc_opencode_fallback.py'
EVAL_PATH = 'scripts/eval_opencode_precommit_reconcile_arc2.py'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fsha(path: Path) -> str:
    return sha(path.read_bytes())


def canon(value: Any) -> str:
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode())


def readj(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def writej(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot import {path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def verify_manifest(bundle: Path) -> dict[str, str]:
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    entries = {}
    for line in (bundle / 'SHA256SUMS').read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*')
        if Path(name).is_absolute() or '..' in Path(name).parts or name in entries:
            raise RuntimeError(f'unsafe manifest entry: {name}')
        entries[name] = digest
    return entries


def rewrite_manifest(bundle: Path) -> str:
    rows = []
    for path in sorted(bundle.rglob('*')):
        if not path.is_file() or path.name == 'SHA256SUMS':
            continue
        if path.is_symlink() or '__pycache__' in path.parts or path.suffix == '.pyc':
            raise RuntimeError(f'cache/symlink in bundle: {path}')
        rows.append(f'{fsha(path)}  {path.relative_to(bundle).as_posix()}')
    raw = ('\n'.join(rows) + '\n').encode()
    (bundle / 'SHA256SUMS').write_bytes(raw)
    return sha(raw)


def replace_identity(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(SOURCE_RUN, RUN_ID)
    if isinstance(value, list):
        return [replace_identity(v) for v in value]
    if isinstance(value, dict):
        return {k: replace_identity(v) for k, v in value.items()}
    return value


def arg_value(argv: list[str], flag: str) -> str:
    i = argv.index(flag)
    return argv[i + 1]


def main() -> None:
    if not SOURCE_BUNDLE.is_dir() or SOURCE_BUNDLE.is_symlink():
        raise RuntimeError(f'missing source bundle: {SOURCE_BUNDLE}')
    if OUTPUT_ROOT.exists():
        raise RuntimeError(f'refusing to overwrite: {OUTPUT_ROOT}')
    source_entries = verify_manifest(SOURCE_BUNDLE)
    source_manifest_sha = fsha(SOURCE_BUNDLE / 'SHA256SUMS')
    source_plan = readj(SOURCE_BUNDLE / 'PLAN.json')
    if source_plan.get('run_id') != SOURCE_RUN or source_plan.get('seed') != SEED:
        raise RuntimeError('source is not exact first-candidate seed-10 control')
    if source_plan.get('max_unmodified_solver_steps') != SOURCE_MAX:
        raise RuntimeError('source provisional threshold is not six')
    if source_plan.get('challenge_sha256') != PANEL_SHA or source_plan.get('task_count') != 15 or source_plan.get('query_count') != 23:
        raise RuntimeError('source panel/counts mismatch')
    if source_plan.get('concurrency') != 15 or source_plan.get('first_candidate_thinking_repair') is not True:
        raise RuntimeError('source first-candidate control settings mismatch')
    if source_plan.get('no_write_rescue_timeout') != 'inf' or source_plan.get('no_write_rescue_max_steps') != 0:
        raise RuntimeError('source rescue is not unrestricted')
    if source_plan.get('root_context_size') != 262144 or source_plan.get('root_output_limit') != 32768:
        raise RuntimeError('source context/output mismatch')

    OUTPUT_ROOT.mkdir(parents=True)
    shutil.copytree(SOURCE_BUNDLE, BUNDLE, symlinks=False,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if set(verify_manifest(BUNDLE)) != set(source_entries):
        raise RuntimeError('copied bundle membership differs')

    # Identity-only JSON conversion first; then apply the one treatment field
    # and its explicit semantics in each operational receipt.
    for name in ('PLAN.json', 'COMMANDS.json', 'SERVER_COMMAND.json', 'BUDGET_POLICY.json'):
        writej(BUNDLE / name, replace_identity(readj(BUNDLE / name)))
    plan = readj(BUNDLE / 'PLAN.json')
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID, 'container': CONTAINER,
        'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'prepared_artifact_root': str(OUTPUT_ROOT), 'dispatch_status': 'prepared_not_dispatched',
        'status_at_freeze': 'prepared_not_dispatched', 'predecessor': PREDECESSOR,
        'predecessor_summary_path': PREDECESSOR + '/TERMINAL', 'predecessor_terminal_marker': 'TERMINAL',
        'predecessor_success_marker': 'TERMINAL', 'predecessor_failure_policy': 'continue_independent_after_terminal',
        'predecessor_assignment': 'wait for first-candidate preload seed09 TERMINAL marker; admit independently after terminal',
        'predecessor_assignment_note': 'Step12 ablation is independently gated by predecessor terminal state.',
        'max_unmodified_solver_steps': TREATMENT_MAX,
        'max_unmodified_solver_steps_semantics': 'Twelve completed OpenCode step_finish turns while solver.py remains byte-identical to the seeded stub; this is only a provisional-candidate delivery threshold.',
        'provisional_candidate_threshold': {
            'enabled': True, 'unchanged_solver_steps': TREATMENT_MAX,
            'meaning': 'request a provisional nonstub candidate earlier',
            'is_solver_abandonment': False, 'is_total_reasoning_cap': False,
            'later_same_session_thinking_repair': True,
            'full_output_limit_retained': True, 'no_task_timeout': True,
        },
        'single_factor_treatment': {
            'factor': 'max_unmodified_solver_steps', 'control': SOURCE_MAX, 'treatment': TREATMENT_MAX,
            'enabled': True, 'prompt_changed': False, 'model_or_server_settings_changed': False,
            'solver_abandonment': False, 'total_reasoning_cap': False,
            'same_session_thinking_repair_unrestricted': True,
        },
        'comparison_limits': [
            'Only max_unmodified_solver_steps changes from six to twelve.',
            'This threshold requests a provisional code candidate earlier; it does not abandon the task or cap total reasoning.',
            'The existing same-session thinking repair remains enabled with max agent steps 0 and unrestricted rescue wall time.',
            'Seed, fixed random15 panel, model/server, prompts, solver-tool-first, context/output, concurrency, and global cutoff remain unchanged.',
        ],
        'query_labels_deployed': False, 'query_solution_file_read': False, 'official_score_claimed': False,
    })
    if isinstance(plan.get('predecessor_contract'), dict):
        plan['predecessor_contract'].update({
            'path': PREDECESSOR, 'summary_path': PREDECESSOR + '/TERMINAL',
            'success_marker': 'TERMINAL', 'terminal_marker': 'TERMINAL',
            'failure_policy': 'continue_independent_after_terminal', 'operational_gate': 'terminal_only_independent',
            'require_no_failed_marker': False,
        })
    if isinstance(plan.get('no_write_rescue_treatment'), dict):
        plan['no_write_rescue_treatment']['max_unmodified_solver_steps'] = TREATMENT_MAX
        plan['no_write_rescue_treatment']['provisional_candidate_threshold'] = True
        plan['no_write_rescue_treatment']['solver_abandonment'] = False
        plan['no_write_rescue_treatment']['total_reasoning_cap'] = False
    writej(BUNDLE / 'PLAN.json', plan)

    commands = readj(BUNDLE / 'COMMANDS.json')
    commands.update({
        'run_id': RUN_ID, 'predecessor': PREDECESSOR,
        'predecessor_success_marker': 'TERMINAL', 'predecessor_failure_policy': 'continue_independent_after_terminal',
        'predecessor_terminal_marker': 'TERMINAL', 'max_unmodified_solver_steps': TREATMENT_MAX,
        'provisional_candidate_threshold': {'unchanged_solver_steps': TREATMENT_MAX,
                                             'solver_abandonment': False, 'total_reasoning_cap': False,
                                             'same_session_thinking_repair_unrestricted': True},
        'dispatch_status': 'prepared_not_dispatched',
    })
    writej(BUNDLE / 'COMMANDS.json', commands)
    budget = readj(BUNDLE / 'BUDGET_POLICY.json')
    budget.update({'run_id': RUN_ID, 'max_unmodified_solver_steps': TREATMENT_MAX,
                   'provisional_candidate_threshold': {'unchanged_solver_steps': TREATMENT_MAX,
                                                       'solver_abandonment': False, 'total_reasoning_cap': False,
                                                       'same_session_thinking_repair_unrestricted': True},
                   'seed': SEED})
    writej(BUNDLE / 'BUDGET_POLICY.json', budget)
    server = readj(BUNDLE / 'SERVER_COMMAND.json')
    server.update({'run_id': RUN_ID, 'container': CONTAINER, 'remote_bundle': REMOTE_BUNDLE,
                   'remote_output': REMOTE_OUTPUT, 'predecessor': PREDECESSOR,
                   'predecessor_success_marker': 'TERMINAL', 'predecessor_failure_policy': 'continue_independent_after_terminal',
                   'predecessor_terminal_marker': 'TERMINAL', 'max_unmodified_solver_steps': TREATMENT_MAX,
                   'prepared_not_dispatched': True, 'gpu_action': False, 'queue_action': False})
    controller = [str(plan['python']), '-u', f'{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py', '--bundle', REMOTE_BUNDLE]
    server['controller_argv'] = controller + ['--run']
    server['launch_argv'] = controller + ['--run']
    server['validate_argv'] = controller
    writej(BUNDLE / 'SERVER_COMMAND.json', server)

    # Actual argv authority is the copied pair runner, not a hand-written list.
    sys.path[:0] = [str(BUNDLE / 'scripts'), str(BUNDLE)]
    runner = load('step12_pair_runner', BUNDLE / RUNNER_PATH)
    actual = [str(v) for v in runner.generation_command(
        plan, plan['arms'][0], Path(REMOTE_OUTPUT) / 'text', Path(REMOTE_BUNDLE))]
    expected_paths = {
        '--challenges': f'{REMOTE_BUNDLE}/challenges.json',
        '--nvarc-submission': f'{REMOTE_BUNDLE}/empty_baseline.json',
        '--output': f'{REMOTE_OUTPUT}/text/pilot/submission.json',
        '--records-output': f'{REMOTE_OUTPUT}/text/pilot/records.json',
        '--scratch-root': f'{REMOTE_OUTPUT}/text/pilot/scratch',
    }
    for flag, expected in expected_paths.items():
        if arg_value(actual, flag) != expected:
            raise RuntimeError(f'argv path mismatch {flag}')
    if actual[2] != f'{REMOTE_BUNDLE}/{FALLBACK_PATH}' or any(SOURCE_RUN in x for x in actual):
        raise RuntimeError('generated argv has stale identity')
    for flag, expected in {'--context-size': '262144', '--output-limit': '32768', '--concurrency': '15',
                           '--max-unmodified-solver-steps': '12', '--no-write-rescue-timeout': 'inf',
                           '--no-write-rescue-max-steps': '0', '--no-write-rescue-variant': 'xhigh'}.items():
        if arg_value(actual, flag) != expected:
            raise RuntimeError(f'argv value mismatch {flag}')
    required = ('--single-code-only', '--prompt-only-test-inputs', '--rlm-training-context',
                '--no-task-timeout', '--solver-tool-first', '--detailed-training-feedback',
                '--no-write-rescue-disable-thinking')
    if any(flag not in actual for flag in required):
        raise RuntimeError('generated argv lost inherited control')
    argv_sha = canon(actual)
    commands = readj(BUNDLE / 'COMMANDS.json')
    commands.update({'argv': actual, 'argv_sha256': argv_sha,
                     'actual_argv_validation': {'status': 'passed', 'max_unmodified_solver_steps': TREATMENT_MAX,
                                                'old_source_identity_absent': True}})
    writej(BUNDLE / 'COMMANDS.json', commands)

    # Parse the exact command and inspect copied worker arguments.
    old_argv = list(sys.argv)
    try:
        sys.argv = actual[2:]
        fallback = load('step12_fallback', BUNDLE / FALLBACK_PATH)
        parsed = fallback.parse_args()
    finally:
        sys.argv = old_argv
    import math
    if parsed.context_size != 262144 or parsed.output_limit != 32768 or parsed.concurrency != 15:
        raise RuntimeError('fallback context/output/concurrency mismatch')
    if parsed.max_unmodified_solver_steps != 12 or not math.isinf(parsed.no_write_rescue_timeout) or parsed.no_write_rescue_max_steps != 0:
        raise RuntimeError('fallback did not receive step12/unrestricted rescue settings')
    if parsed.solver_tool_first is not True or parsed.no_write_rescue_disable_thinking is not True:
        raise RuntimeError('fallback lost inherited solver/rescue controls')
    parsed.stop_at_unix = time.time() + 120.0
    bounded = fallback._bounded_worker_args(parsed, 'http://127.0.0.1:8043')
    if bounded.base_url != 'http://127.0.0.1:8043' or bounded.max_unmodified_solver_steps != 12:
        raise RuntimeError('bounded worker did not propagate step12')
    parser_receipt = {'status': 'passed', 'context_size': parsed.context_size, 'output_limit': parsed.output_limit,
                      'concurrency': parsed.concurrency, 'max_unmodified_solver_steps': parsed.max_unmodified_solver_steps,
                      'no_write_rescue_timeout_is_inf': math.isinf(parsed.no_write_rescue_timeout),
                      'no_write_rescue_max_steps': parsed.no_write_rescue_max_steps,
                      'no_write_rescue_disable_thinking': parsed.no_write_rescue_disable_thinking,
                      'solver_tool_first': parsed.solver_tool_first,
                      'bounded_worker': {'base_url': bounded.base_url,
                                         'max_unmodified_solver_steps': bounded.max_unmodified_solver_steps,
                                         'stage_timeout': bounded.stage_timeout}}

    runner.validate_public_inputs(plan, BUNDLE)
    if hasattr(runner, 'validate_early_source_capture'):
        runner.validate_early_source_capture(plan)
    inputs = {}
    for name in ('challenges.json', 'empty_baseline.json', 'SOURCE_PANEL_MANIFEST.json', 'INPUT_RECEIPT.json'):
        src, dst = SOURCE_BUNDLE / name, BUNDLE / name
        inputs[name] = {'source_sha256': fsha(src), 'repeat_sha256': fsha(dst), 'identical': src.read_bytes() == dst.read_bytes()}
        if not inputs[name]['identical']:
            raise RuntimeError(f'public input changed: {name}')
    if inputs['challenges.json']['repeat_sha256'] != PANEL_SHA:
        raise RuntimeError('panel SHA mismatch')

    runtime = {}
    for name in (EVAL_PATH, 'scripts/run_nvarc_opencode_fallback.py', RUNNER_PATH):
        src, dst = SOURCE_BUNDLE / name, BUNDLE / name
        runtime[name] = {'source_sha256': fsha(src), 'repeat_sha256': fsha(dst), 'identical': src.read_bytes() == dst.read_bytes()}
        if not runtime[name]['identical']:
            raise RuntimeError(f'unexpected runtime code change: {name}')
    # The plan/commands are the only behavior changes; no prompt or evaluator bytes changed.
    diff = {
        'schema': 'opencode-rlm27-first-candidate-step12-diff-v1', 'status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_RUN, 'run_id': RUN_ID, 'source_bundle': str(SOURCE_BUNDLE), 'bundle': str(BUNDLE),
        'changed_paths': ['PLAN.json', 'COMMANDS.json', 'SERVER_COMMAND.json', 'BUDGET_POLICY.json'],
        'exact_deltas': {
            'max_unmodified_solver_steps': {'source': SOURCE_MAX, 'treatment': TREATMENT_MAX,
                                            'meaning': 'earlier provisional candidate request',
                                            'solver_abandonment': False, 'total_reasoning_cap': False},
            'identity': {'source_run_id': SOURCE_RUN, 'treatment_run_id': RUN_ID, 'container': CONTAINER,
                         'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT},
            'predecessor': {'path': PREDECESSOR, 'terminal_marker': 'TERMINAL',
                            'failure_policy': 'continue_independent_after_terminal'},
            'unchanged': ['seed', 'random15 panel', 'model/server', 'RLM prompt', 'solver-tool-first',
                          'full 262144 context', 'full 32768 output', 'concurrency 15',
                          'no-write-rescue max steps 0', 'unrestricted rescue timeout',
                          'same-session thinking repair', '990-second global cutoff'],
        },
        'input_validation': inputs, 'runtime_source_unchanged': runtime,
        'argv_validation': {'status': 'passed', 'argv_sha256': argv_sha}, 'parser_validation': parser_receipt,
        'source_manifest_sha256': source_manifest_sha, 'query_labels_deployed': False,
        'query_outputs_read': False, 'remote_action': False, 'queue_action': False,
        'gpu_action': False, 'inference_executed': False,
    }
    writej(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json', diff)
    manifest_sha = rewrite_manifest(BUNDLE)
    verify_manifest(BUNDLE)
    if fsha(SOURCE_BUNDLE / 'SHA256SUMS') != source_manifest_sha:
        raise RuntimeError('source manifest changed during preparation')
    writej(OUTPUT_ROOT / 'PREPARED_COMMAND.json', {
        'schema': 'opencode-rlm27-first-candidate-step12-command-v1', 'prepared_only': True,
        'run_id': RUN_ID, 'source_run_id': SOURCE_RUN,
        'validation_argv': [sys.executable, str(BUNDLE / 'scripts/run_rlm_halfbudget_controller.py'), '--bundle', str(BUNDLE)],
        'remote_validation_argv': server['validate_argv'], 'remote_launch_argv': server['launch_argv'],
        'controller_argv_requires_run': server['controller_argv'][-1] == '--run',
        'validate_argv_excludes_run': '--run' not in server['validate_argv'], 'predecessor': PREDECESSOR,
        'seed': SEED, 'panel_sha256': PANEL_SHA, 'max_unmodified_solver_steps': TREATMENT_MAX,
        'solver_abandonment': False, 'total_reasoning_cap': False, 'gpu_action': False, 'queue_action': False,
    })
    receipt = {
        'schema': 'opencode-rlm27-first-candidate-step12-preparation-v1', 'status': 'prepared_not_dispatched',
        'run_id': RUN_ID, 'source_run_id': SOURCE_RUN, 'source_control_bundle': str(SOURCE_BUNDLE),
        'source_control_manifest_sha256': source_manifest_sha, 'bundle': str(BUNDLE),
        'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT, 'predecessor': PREDECESSOR,
        'predecessor_success_marker': 'TERMINAL', 'predecessor_failure_policy': 'continue_independent_after_terminal',
        'seed': SEED, 'panel_sha256': PANEL_SHA, 'task_count': 15, 'query_count': 23, 'concurrency': 15,
        'max_unmodified_solver_steps': TREATMENT_MAX, 'source_max_unmodified_solver_steps': SOURCE_MAX,
        'provisional_candidate_threshold': True, 'solver_abandonment': False, 'total_reasoning_cap': False,
        'same_session_thinking_repair_unrestricted': True, 'root_context_size': 262144, 'root_output_limit': 32768,
        'plan_sha256': fsha(BUNDLE / 'PLAN.json'), 'bundle_manifest_sha256': manifest_sha,
        'bundle_manifest_file_count': len(verify_manifest(BUNDLE)),
        'normalized_diff_receipt': str(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json'),
        'prepared_command': str(OUTPUT_ROOT / 'PREPARED_COMMAND.json'), 'actual_argv': actual,
        'actual_argv_sha256': argv_sha, 'parser_validation': parser_receipt,
        'input_validation': inputs, 'runtime_source_unchanged': runtime,
        'query_labels_deployed': False, 'query_outputs_available': False, 'official_score_claimed': False,
        'remote_action': False, 'queue_action': False, 'gpu_action': False, 'inference_executed': False,
        'prepared_utc': time.time(),
    }
    # Final receipt.  Do not mutate BUNDLE after this point.
    writej(OUTPUT_ROOT / 'PREPARATION_RECEIPT.json', receipt)
    (OUTPUT_ROOT / 'PREPARATION_NOTES.md').write_text(
        'Prepared only; root owns remote validation, deployment, and queueing.\n'
        'Step12 changes only the provisional unchanged-solver threshold from six to twelve.\n'
        'This is not solver abandonment and does not cap total reasoning: same-session thinking repair remains unrestricted.\n'
        'Panel, prompt, model/server, context/output, and runtime source bytes remain unchanged.\n'
        'No remote action, GPU action, service action, or inference occurred.\n', encoding='utf-8')
    print(json.dumps({'run_id': RUN_ID, 'bundle': str(BUNDLE), 'changed_paths': diff['changed_paths'],
                      'plan_sha256': receipt['plan_sha256'], 'bundle_manifest_sha256': manifest_sha,
                      'argv_sha256': argv_sha, 'panel_sha256': PANEL_SHA}, sort_keys=True))


if __name__ == '__main__':
    main()
