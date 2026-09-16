#!/usr/bin/env python3
"""Freeze the seed-09 repeat of the frozen partial-candidate salvage arm.

Local preparation only.  The source bundle is already frozen; this script
changes run identity, sampling/public seed, and the terminal predecessor gate,
then validates the actual pair-runner argv, fallback parser, worker propagation,
public-input bytes, and manifest.  It never contacts the remote host or queues
inference.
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
SOURCE_RUN = 'opencode_rlm27_partial_candidate_salvage_halfbudget_random15_20260910'
RUN_ID = 'opencode_rlm27_partial_candidate_salvage_halfbudget_seed09_random15_20260910'
SOURCE_ROOT = RUNS / f'{SOURCE_RUN}_prepared'
SOURCE_BUNDLE = SOURCE_ROOT / 'bundle'
OUTPUT_ROOT = RUNS / f'{RUN_ID}_prepared'
BUNDLE = OUTPUT_ROOT / 'bundle'
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
REMOTE_OUTPUT = f'{REMOTE_ROOT}/{RUN_ID}'
REMOTE_BUNDLE = f'{REMOTE_OUTPUT}/bundle'
PREDECESSOR = f'{REMOTE_ROOT}/opencode_rlm27_first_candidate_preload_halfbudget_seed09_random15_20260910'
CONTAINER = 'arc-rlm27-partial-candidate-salvage-seed09-halfbudget-20260910'
SOURCE_SEED = 20260910
SEED = 20260909
PANEL_SHA = 'd4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0'
RUNNER_PATH = 'scripts/run_rlm_vision_pair.py'
FALLBACK_PATH = 'scripts/run_nvarc_opencode_fallback.py'
POLICY_PATH = 'scripts/opencode_matched_eval_policy.py'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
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
        rows.append(f'{file_sha(path)}  {path.relative_to(bundle).as_posix()}')
    raw = ('\n'.join(rows) + '\n').encode()
    (bundle / 'SHA256SUMS').write_bytes(raw)
    return sha(raw)


def identity_replace(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(SOURCE_RUN, RUN_ID)
    if isinstance(value, list):
        return [identity_replace(v) for v in value]
    if isinstance(value, dict):
        return {k: identity_replace(v) for k, v in value.items()}
    return value


def seed_replace(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: (SEED if k == 'plan_seed' and v == SOURCE_SEED else seed_replace(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [seed_replace(v) for v in value]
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
    source_manifest_sha = file_sha(SOURCE_BUNDLE / 'SHA256SUMS')
    source_plan = readj(SOURCE_BUNDLE / 'PLAN.json')
    if source_plan.get('run_id') != SOURCE_RUN or source_plan.get('seed') != SOURCE_SEED:
        raise RuntimeError('source is not the frozen salvage seed-10 arm')
    if source_plan.get('challenge_sha256') != PANEL_SHA or source_plan.get('task_count') != 15 or source_plan.get('query_count') != 23:
        raise RuntimeError('source panel identity/counts mismatch')
    if source_plan.get('concurrency') != 15:
        raise RuntimeError('source concurrency mismatch')
    policy_source = (SOURCE_BUNDLE / POLICY_PATH).read_text(encoding='utf-8')
    if policy_source.count('_PUBLIC_SEED = 20260910') != 1:
        raise RuntimeError('source public seed validator mismatch')

    OUTPUT_ROOT.mkdir(parents=True)
    shutil.copytree(SOURCE_BUNDLE, BUNDLE, symlinks=False,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if set(verify_manifest(BUNDLE)) != set(source_entries):
        raise RuntimeError('copied bundle membership mismatch')

    # Only the public seed validator source is changed.  Salvage/runtime code is
    # copied byte-for-byte from the frozen seed-10 bundle.
    policy_path = BUNDLE / POLICY_PATH
    policy_path.write_text(policy_source.replace('_PUBLIC_SEED = 20260910', '_PUBLIC_SEED = 20260909'), encoding='utf-8')

    for name in ('PLAN.json', 'COMMANDS.json', 'SERVER_COMMAND.json', 'BUDGET_POLICY.json'):
        writej(BUNDLE / name, seed_replace(identity_replace(readj(BUNDLE / name))))

    plan = readj(BUNDLE / 'PLAN.json')
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID, 'seed': SEED,
        'seed_repeat_of': SOURCE_RUN, 'seed_repeat_scope': 'same frozen random15 panel; sampling seed only',
        'container': CONTAINER, 'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'prepared_artifact_root': str(OUTPUT_ROOT), 'dispatch_status': 'prepared_not_dispatched',
        'status_at_freeze': 'prepared_not_dispatched', 'predecessor': PREDECESSOR,
        'predecessor_summary_path': PREDECESSOR + '/TERMINAL', 'predecessor_terminal_marker': 'TERMINAL',
        'predecessor_success_marker': 'TERMINAL', 'predecessor_failure_policy': 'continue_independent_after_terminal',
        'predecessor_assignment': 'wait for first-candidate preload seed09 TERMINAL marker; admit independently after terminal',
        'predecessor_assignment_note': 'Seed-09 paired repeat of frozen partial-candidate salvage; terminal-only predecessor gate.',
        'query_labels_deployed': False, 'query_solution_file_read': False, 'official_score_claimed': False,
    })
    if isinstance(plan.get('predecessor_contract'), dict):
        plan['predecessor_contract'].update({
            'path': PREDECESSOR, 'summary_path': PREDECESSOR + '/TERMINAL',
            'success_marker': 'TERMINAL', 'terminal_marker': 'TERMINAL',
            'failure_policy': 'continue_independent_after_terminal', 'operational_gate': 'terminal_only_independent',
            'require_no_failed_marker': False,
        })
    if isinstance(plan.get('sampling_seed_transport'), dict):
        plan['sampling_seed_transport']['plan_seed'] = SEED
    if isinstance(plan.get('source_ancestry'), dict):
        plan['source_ancestry']['seed_repeat_of'] = SOURCE_RUN
        plan['source_ancestry']['seed_repeat_scope'] = 'seed only on current frozen salvage arm'
    if isinstance(plan.get('source_overrides'), dict):
        plan['source_overrides']['seed_repeat_of'] = SOURCE_RUN
        plan['source_overrides']['seed_repeat_scope'] = 'seed only; salvage evaluator/runtime unchanged'
    writej(BUNDLE / 'PLAN.json', plan)

    commands = readj(BUNDLE / 'COMMANDS.json')
    commands.update({
        'run_id': RUN_ID, 'predecessor': PREDECESSOR,
        'predecessor_success_marker': 'TERMINAL', 'predecessor_failure_policy': 'continue_independent_after_terminal',
        'predecessor_terminal_marker': 'TERMINAL', 'seed_repeat_of': SOURCE_RUN,
        'seed_repeat_scope': 'same frozen panel; sampling seed only', 'dispatch_status': 'prepared_not_dispatched',
    })
    if isinstance(commands.get('sampling_seed'), dict):
        commands['sampling_seed']['plan_seed'] = SEED
    writej(BUNDLE / 'COMMANDS.json', commands)
    budget = readj(BUNDLE / 'BUDGET_POLICY.json')
    budget.update({'run_id': RUN_ID, 'seed_repeat_of': SOURCE_RUN,
                   'seed_repeat_scope': 'same frozen panel; sampling seed only'})
    writej(BUNDLE / 'BUDGET_POLICY.json', budget)

    server = readj(BUNDLE / 'SERVER_COMMAND.json')
    server.update({
        'run_id': RUN_ID, 'container': CONTAINER, 'remote_bundle': REMOTE_BUNDLE,
        'remote_output': REMOTE_OUTPUT, 'predecessor': PREDECESSOR,
        'predecessor_success_marker': 'TERMINAL', 'predecessor_failure_policy': 'continue_independent_after_terminal',
        'predecessor_terminal_marker': 'TERMINAL', 'prepared_not_dispatched': True,
        'gpu_action': False, 'queue_action': False,
    })
    controller = [str(plan['python']), '-u', f'{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py', '--bundle', REMOTE_BUNDLE]
    server['controller_argv'] = controller + ['--run']
    server['launch_argv'] = controller + ['--run']
    server['validate_argv'] = controller
    writej(BUNDLE / 'SERVER_COMMAND.json', server)

    # Pair runner owns actual command construction.
    sys.path[:0] = [str(BUNDLE / 'scripts'), str(BUNDLE)]
    runner = load('salvage_seed09_pair', BUNDLE / RUNNER_PATH)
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
            raise RuntimeError(f'argv {flag} mismatch')
    if actual[2] != f'{REMOTE_BUNDLE}/{FALLBACK_PATH}' or any(SOURCE_RUN in x for x in actual):
        raise RuntimeError('actual argv has wrong bundle or old identity')
    for flag, expected in {'--context-size': '262144', '--output-limit': '32768', '--concurrency': '15',
                           '--max-unmodified-solver-steps': '6', '--no-write-rescue-timeout': 'inf',
                           '--no-write-rescue-max-steps': '0'}.items():
        if arg_value(actual, flag) != expected:
            raise RuntimeError(f'argv {flag} mismatch')
    required = ('--single-code-only', '--prompt-only-test-inputs', '--rlm-training-context',
                '--no-task-timeout', '--solver-tool-first', '--detailed-training-feedback')
    if any(flag not in actual for flag in required):
        raise RuntimeError('salvage argv lost required control')
    argv_sha = canon(actual)
    commands = readj(BUNDLE / 'COMMANDS.json')
    commands.update({'argv': actual, 'argv_sha256': argv_sha,
                     'actual_argv_validation': {'status': 'passed', 'seed': SEED,
                                                'old_source_identity_absent': True}})
    writej(BUNDLE / 'COMMANDS.json', commands)

    # Parse the exact generated argv through the copied fallback and verify
    # bounded worker propagation without starting a model or worker.
    old = list(sys.argv)
    try:
        sys.argv = actual[2:]
        fallback = load('salvage_seed09_fallback', BUNDLE / FALLBACK_PATH)
        parsed = fallback.parse_args()
    finally:
        sys.argv = old
    import math
    if parsed.context_size != 262144 or parsed.output_limit != 32768 or parsed.concurrency != 15:
        raise RuntimeError('fallback parser lost context/output/concurrency')
    if parsed.max_unmodified_solver_steps != 6 or not math.isinf(parsed.no_write_rescue_timeout) or parsed.no_write_rescue_max_steps != 0:
        raise RuntimeError('fallback parser lost salvage control')
    if parsed.solver_tool_first is not True:
        raise RuntimeError('fallback parser lost solver-tool-first')
    parsed.stop_at_unix = time.time() + 120.0
    bounded = fallback._bounded_worker_args(parsed, 'http://127.0.0.1:8043')
    if bounded.base_url != 'http://127.0.0.1:8043' or bounded.stage_timeout <= 0:
        raise RuntimeError('bounded worker propagation failed')
    parser_receipt = {'status': 'passed', 'context_size': parsed.context_size,
                      'output_limit': parsed.output_limit, 'concurrency': parsed.concurrency,
                      'max_unmodified_solver_steps': parsed.max_unmodified_solver_steps,
                      'no_write_rescue_timeout_is_inf': math.isinf(parsed.no_write_rescue_timeout),
                      'no_write_rescue_max_steps': parsed.no_write_rescue_max_steps,
                      'solver_tool_first': parsed.solver_tool_first,
                      'bounded_worker': {'base_url': bounded.base_url, 'stage_timeout': bounded.stage_timeout}}

    runner.validate_public_inputs(plan, BUNDLE)
    if hasattr(runner, 'validate_early_source_capture'):
        runner.validate_early_source_capture(plan)
    inputs = {}
    for name in ('challenges.json', 'empty_baseline.json', 'SOURCE_PANEL_MANIFEST.json', 'INPUT_RECEIPT.json'):
        src, dst = SOURCE_BUNDLE / name, BUNDLE / name
        inputs[name] = {'source_sha256': file_sha(src), 'repeat_sha256': file_sha(dst),
                        'identical': src.read_bytes() == dst.read_bytes()}
        if not inputs[name]['identical']:
            raise RuntimeError(f'public input changed: {name}')
    if inputs['challenges.json']['repeat_sha256'] != PANEL_SHA:
        raise RuntimeError('challenge panel hash mismatch')

    runtime = {}
    for name in ('scripts/eval_opencode_precommit_reconcile_arc2.py',
                 'scripts/run_nvarc_opencode_fallback.py', RUNNER_PATH,
                 'scripts/opencode_early_snapshot_queue.py', 'scripts/opencode_early_answer_consumer.py',
                 'scripts/opencode_early_answer_worker.py', 'scripts/opencode_early_submission.py',
                 'scripts/opencode_early_candidate_selection.py'):
        src, dst = SOURCE_BUNDLE / name, BUNDLE / name
        runtime[name] = {'source_sha256': file_sha(src), 'repeat_sha256': file_sha(dst),
                         'identical': src.read_bytes() == dst.read_bytes()}
        if not runtime[name]['identical']:
            raise RuntimeError(f'unexpected salvage runtime change: {name}')

    diff = {
        'schema': 'opencode-rlm27-partial-candidate-salvage-seed-repeat-diff-v1',
        'status': 'prepared_not_dispatched', 'source_run_id': SOURCE_RUN, 'run_id': RUN_ID,
        'source_bundle': str(SOURCE_BUNDLE), 'bundle': str(BUNDLE),
        'changed_paths': ['PLAN.json', 'COMMANDS.json', 'SERVER_COMMAND.json', 'BUDGET_POLICY.json', POLICY_PATH],
        'exact_deltas': {'identity': {'source_run_id': SOURCE_RUN, 'repeat_run_id': RUN_ID, 'container': CONTAINER,
                                      'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT},
                        'sampling_seed': {'source': SOURCE_SEED, 'repeat': SEED,
                                          'transport': 'PLAN.seed, plan sampling transport, public validator'},
                        'predecessor': {'path': PREDECESSOR, 'terminal_marker': 'TERMINAL',
                                        'failure_policy': 'continue_independent_after_terminal'},
                        'panel': {'challenge_sha256': PANEL_SHA, 'task_count': 15, 'query_count': 23,
                                  'bytes_unchanged': True},
                        'runtime_controls_unchanged': True},
        'input_validation': inputs, 'runtime_source_unchanged': runtime,
        'argv_validation': {'status': 'passed', 'argv_sha256': argv_sha},
        'parser_validation': parser_receipt, 'source_manifest_sha256': source_manifest_sha,
        'query_labels_deployed': False, 'query_outputs_read': False,
        'remote_action': False, 'queue_action': False, 'gpu_action': False, 'inference_executed': False,
    }
    writej(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json', diff)
    manifest_sha = rewrite_manifest(BUNDLE)
    verify_manifest(BUNDLE)
    if file_sha(SOURCE_BUNDLE / 'SHA256SUMS') != source_manifest_sha:
        raise RuntimeError('source manifest changed during preparation')
    writej(OUTPUT_ROOT / 'PREPARED_COMMAND.json', {
        'schema': 'opencode-rlm27-partial-candidate-salvage-seed09-command-v1',
        'prepared_only': True, 'run_id': RUN_ID, 'source_run_id': SOURCE_RUN,
        'validation_argv': [sys.executable, str(BUNDLE / 'scripts/run_rlm_halfbudget_controller.py'), '--bundle', str(BUNDLE)],
        'remote_validation_argv': server['validate_argv'], 'remote_launch_argv': server['launch_argv'],
        'controller_argv_requires_run': server['controller_argv'][-1] == '--run',
        'validate_argv_excludes_run': '--run' not in server['validate_argv'],
        'predecessor': PREDECESSOR, 'seed': SEED, 'panel_sha256': PANEL_SHA,
        'query_labels_deployed': False, 'gpu_action': False, 'queue_action': False,
    })
    receipt = {
        'schema': 'opencode-rlm27-partial-candidate-salvage-seed09-preparation-v1',
        'status': 'prepared_not_dispatched', 'run_id': RUN_ID, 'source_run_id': SOURCE_RUN,
        'source_control_bundle': str(SOURCE_BUNDLE), 'source_control_manifest_sha256': source_manifest_sha,
        'bundle': str(BUNDLE), 'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'predecessor': PREDECESSOR, 'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'seed': SEED, 'seed_repeat_of': SOURCE_RUN, 'panel_sha256': PANEL_SHA,
        'task_count': 15, 'query_count': 23, 'concurrency': 15,
        'plan_sha256': file_sha(BUNDLE / 'PLAN.json'), 'bundle_manifest_sha256': manifest_sha,
        'bundle_manifest_file_count': len(verify_manifest(BUNDLE)),
        'normalized_diff_receipt': str(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json'),
        'prepared_command': str(OUTPUT_ROOT / 'PREPARED_COMMAND.json'), 'actual_argv': actual,
        'actual_argv_sha256': argv_sha, 'parser_validation': parser_receipt,
        'input_validation': inputs, 'runtime_source_unchanged': runtime,
        'query_labels_deployed': False, 'query_outputs_available': False,
        'official_score_claimed': False, 'remote_action': False, 'queue_action': False,
        'gpu_action': False, 'inference_executed': False, 'prepared_utc': time.time(),
    }
    # Final receipt; do not mutate the frozen bundle afterward.
    writej(OUTPUT_ROOT / 'PREPARATION_RECEIPT.json', receipt)
    (OUTPUT_ROOT / 'PREPARATION_NOTES.md').write_text(
        'Prepared only; root owns remote validation, deployment, and queueing.\n'
        'Seed-09 paired repeat of the frozen partial-candidate salvage arm.\n'
        'Only identity, sampling/public seed, and predecessor gate differ.\n'
        'Panel bytes and salvage runtime source are unchanged; no labels were read.\n'
        'No remote action, GPU action, service action, or inference occurred.\n', encoding='utf-8')
    print(json.dumps({'run_id': RUN_ID, 'bundle': str(BUNDLE), 'plan_sha256': receipt['plan_sha256'],
                      'bundle_manifest_sha256': manifest_sha, 'argv_sha256': argv_sha,
                      'panel_sha256': PANEL_SHA, 'seed': SEED}, sort_keys=True))


if __name__ == '__main__':
    main()
