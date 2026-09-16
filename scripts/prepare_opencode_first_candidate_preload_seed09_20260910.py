from __future__ import annotations

"""Freeze the seed-09 repeat of the visible-context preload arm.

This preparer is intentionally local-only: it clones the already-frozen seed-10
bundle, changes the generation seed/identity and predecessor gate, validates the
actual runner argv plus fallback parser/worker propagation, and writes a final
manifest/receipt.  It does not contact the remote host, start a server, or queue
an experiment.
"""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

RUNS = Path('/media/jcole75/8T/arc2026-runs')
SOURCE_RUN = 'opencode_rlm27_first_candidate_preload_halfbudget_random15_20260910'
RUN_ID = 'opencode_rlm27_first_candidate_preload_halfbudget_seed09_random15_20260910'
SOURCE_ROOT = RUNS / f'{SOURCE_RUN}_prepared'
SOURCE_BUNDLE = SOURCE_ROOT / 'bundle'
OUTPUT_ROOT = RUNS / f'{RUN_ID}_prepared'
BUNDLE = OUTPUT_ROOT / 'bundle'
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
REMOTE_OUTPUT = f'{REMOTE_ROOT}/{RUN_ID}'
REMOTE_BUNDLE = f'{REMOTE_OUTPUT}/bundle'
PREDECESSOR = f'{REMOTE_ROOT}/opencode_rlm27_partial_candidate_salvage_halfbudget_random15_20260910'
CONTAINER = 'arc-rlm27-first-candidate-preload-seed09-halfbudget-20260910'
SEED = 20260909
SOURCE_SEED = 20260910
PANEL_SHA = 'd4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0'
EVAL_PATH = 'scripts/eval_opencode_precommit_reconcile_arc2.py'
POLICY_PATH = 'scripts/opencode_matched_eval_policy.py'
RUNNER_PATH = 'scripts/run_rlm_vision_pair.py'
FALLBACK_PATH = 'scripts/run_nvarc_opencode_fallback.py'


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def canonical(value: Any) -> str:
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode())


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot import {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_manifest(bundle: Path) -> dict[str, str]:
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    entries: dict[str, str] = {}
    for row in (bundle / 'SHA256SUMS').read_text().splitlines():
        if not row.strip():
            continue
        digest, name = row.split(maxsplit=1)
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
            raise RuntimeError(f'cache/symlink in frozen bundle: {path}')
        rows.append(f'{sha_file(path)}  {path.relative_to(bundle).as_posix()}')
    raw = ('\n'.join(rows) + '\n').encode()
    (bundle / 'SHA256SUMS').write_bytes(raw)
    return sha_bytes(raw)


def replace_identity(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(SOURCE_RUN, RUN_ID)
    if isinstance(value, list):
        return [replace_identity(item) for item in value]
    if isinstance(value, dict):
        return {key: replace_identity(item) for key, item in value.items()}
    return value


def change_sampling_seed(value: Any, key: str = '') -> Any:
    if isinstance(value, dict):
        return {k: (SEED if k == 'plan_seed' and v == SOURCE_SEED else change_sampling_seed(v, k))
                for k, v in value.items()}
    if isinstance(value, list):
        return [change_sampling_seed(v, key) for v in value]
    return value


def arg_value(argv: list[str], flag: str) -> str:
    try:
        idx = argv.index(flag)
        return argv[idx + 1]
    except (ValueError, IndexError) as exc:
        raise RuntimeError(f'missing argv value for {flag}') from exc


def main() -> None:
    if not SOURCE_BUNDLE.is_dir() or SOURCE_BUNDLE.is_symlink():
        raise RuntimeError(f'missing frozen source bundle: {SOURCE_BUNDLE}')
    if OUTPUT_ROOT.exists():
        raise RuntimeError(f'refusing to overwrite existing target: {OUTPUT_ROOT}')

    source_manifest = verify_manifest(SOURCE_BUNDLE)
    source_manifest_sha = sha_file(SOURCE_BUNDLE / 'SHA256SUMS')
    source_plan = read_json(SOURCE_BUNDLE / 'PLAN.json')
    if source_plan.get('run_id') != SOURCE_RUN or source_plan.get('seed') != SOURCE_SEED:
        raise RuntimeError('source is not the exact frozen seed-10 preload arm')
    if source_plan.get('challenge_sha256') != PANEL_SHA or source_plan.get('task_count') != 15 or source_plan.get('query_count') != 23:
        raise RuntimeError('source panel identity/counts do not match the frozen random15 panel')
    if source_plan.get('concurrency') != 15 or source_plan.get('first_candidate_thinking_repair') is not True:
        raise RuntimeError('source control settings do not match first-candidate preload arm')
    if source_plan.get('visible_context_preload', {}).get('version') != 'visible_context_preload_v1':
        raise RuntimeError('source does not contain the frozen visible-context preload treatment')
    source_policy = (SOURCE_BUNDLE / POLICY_PATH).read_text(encoding='utf-8')
    if source_policy.count('_PUBLIC_SEED = 20260910') != 1:
        raise RuntimeError('source public-seed validator is not the expected seed-10 constant')

    OUTPUT_ROOT.mkdir(parents=True)
    shutil.copytree(SOURCE_BUNDLE, BUNDLE, symlinks=False,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if set(verify_manifest(BUNDLE)) != set(source_manifest):
        raise RuntimeError('copied bundle membership differs from frozen source')

    # The seed validator is part of the paired public-panel protocol.  It is the
    # only source code byte change; the evaluator/preload implementation remains
    # byte-identical to the seed-10 arm.
    policy_path = BUNDLE / POLICY_PATH
    policy = policy_path.read_text(encoding='utf-8')
    policy_path.write_text(policy.replace('_PUBLIC_SEED = 20260910', '_PUBLIC_SEED = 20260909'), encoding='utf-8')

    json_names = ('PLAN.json', 'COMMANDS.json', 'SERVER_COMMAND.json', 'BUDGET_POLICY.json')
    json_before = {name: sha_file(SOURCE_BUNDLE / name) for name in json_names}
    for name in json_names:
        data = change_sampling_seed(replace_identity(read_json(BUNDLE / name)))
        write_json(BUNDLE / name, data)

    plan = read_json(BUNDLE / 'PLAN.json')
    plan.update({
        'run_id': RUN_ID,
        'experiment': RUN_ID,
        'seed': SEED,
        'seed_repeat_of': SOURCE_RUN,
        'container': CONTAINER,
        'remote_bundle': REMOTE_BUNDLE,
        'remote_output': REMOTE_OUTPUT,
        'prepared_artifact_root': str(OUTPUT_ROOT),
        'predecessor': PREDECESSOR,
        'predecessor_summary_path': PREDECESSOR + '/TERMINAL',
        'predecessor_terminal_marker': 'TERMINAL',
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'predecessor_assignment': 'wait for partial-candidate salvage TERMINAL marker; admit independently after terminal',
        'predecessor_assignment_note': 'Seed-09 paired repeat of the frozen visible-context preload arm; salvage predecessor is a terminal-only gate.',
        'dispatch_status': 'prepared_not_dispatched',
        'status_at_freeze': 'prepared_not_dispatched',
        'query_labels_deployed': False,
        'query_solution_file_read': False,
        'official_score_claimed': False,
        'seed_repeat_of': SOURCE_RUN,
        'seed_repeat_scope': 'same frozen random15 panel; generation sampling seed only',
    })
    if isinstance(plan.get('predecessor_contract'), dict):
        plan['predecessor_contract'].update({
            'path': PREDECESSOR,
            'summary_path': PREDECESSOR + '/TERMINAL',
            'success_marker': 'TERMINAL',
            'terminal_marker': 'TERMINAL',
            'failure_policy': 'continue_independent_after_terminal',
            'operational_gate': 'terminal_only_independent',
            'require_no_failed_marker': False,
        })
    plan['sampling_seed_transport']['plan_seed'] = SEED
    plan['source_ancestry']['seed_repeat_of'] = SOURCE_RUN
    plan['source_ancestry']['seed_repeat_scope'] = 'seed only on current frozen visible-context preload arm'
    plan['source_overrides']['seed_repeat_of'] = SOURCE_RUN
    plan['source_overrides']['seed_repeat_scope'] = 'seed only; evaluator preload and runtime unchanged'
    write_json(BUNDLE / 'PLAN.json', plan)

    commands = read_json(BUNDLE / 'COMMANDS.json')
    commands.update({
        'run_id': RUN_ID,
        'predecessor': PREDECESSOR,
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'predecessor_terminal_marker': 'TERMINAL',
        'sampling_seed': change_sampling_seed(commands.get('sampling_seed', {})),
        'seed_repeat_of': SOURCE_RUN,
        'seed_repeat_scope': 'same frozen panel; sampling seed only',
        'dispatch_status': 'prepared_not_dispatched',
    })
    write_json(BUNDLE / 'COMMANDS.json', commands)

    budget = read_json(BUNDLE / 'BUDGET_POLICY.json')
    budget.update({'run_id': RUN_ID, 'seed_repeat_of': SOURCE_RUN,
                   'seed_repeat_scope': 'same frozen panel; sampling seed only'})
    write_json(BUNDLE / 'BUDGET_POLICY.json', budget)

    server = read_json(BUNDLE / 'SERVER_COMMAND.json')
    server.update({
        'run_id': RUN_ID,
        'container': CONTAINER,
        'remote_bundle': REMOTE_BUNDLE,
        'remote_output': REMOTE_OUTPUT,
        'predecessor': PREDECESSOR,
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'predecessor_terminal_marker': 'TERMINAL',
        'prepared_not_dispatched': True,
        'gpu_action': False,
        'queue_action': False,
    })
    python = plan['python']
    controller = [str(python), '-u', f'{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py', '--bundle', REMOTE_BUNDLE]
    server['controller_argv'] = controller + ['--run']
    server['launch_argv'] = controller + ['--run']
    server['validate_argv'] = controller
    write_json(BUNDLE / 'SERVER_COMMAND.json', server)

    # Use the copied runner, rather than hand-building a command, as the argv
    # authority for the repeat.  This catches any seed-09/identity drift.
    sys.path.insert(0, str(BUNDLE / 'scripts'))
    sys.path.insert(0, str(BUNDLE))
    runner = load_module('first_candidate_preload_seed09_runner', BUNDLE / RUNNER_PATH)
    actual_argv = [str(v) for v in runner.generation_command(
        plan, plan['arms'][0], Path(REMOTE_OUTPUT) / 'text', Path(REMOTE_BUNDLE))]
    expected = {
        '--challenges': f'{REMOTE_BUNDLE}/challenges.json',
        '--nvarc-submission': f'{REMOTE_BUNDLE}/empty_baseline.json',
        '--output': f'{REMOTE_OUTPUT}/text/pilot/submission.json',
        '--records-output': f'{REMOTE_OUTPUT}/text/pilot/records.json',
        '--scratch-root': f'{REMOTE_OUTPUT}/text/pilot/scratch',
    }
    for flag, val in expected.items():
        if arg_value(actual_argv, flag) != val:
            raise RuntimeError(f'generated {flag} mismatch: {arg_value(actual_argv, flag)!r}')
    if actual_argv[2] != f'{REMOTE_BUNDLE}/{FALLBACK_PATH}':
        raise RuntimeError('generated fallback path does not use new remote bundle')
    if any(SOURCE_RUN in value for value in actual_argv):
        raise RuntimeError('old run identity remains in generated argv')
    for flag, val in {'--context-size': '262144', '--output-limit': '32768', '--concurrency': '15',
                      '--max-unmodified-solver-steps': '6', '--no-write-rescue-timeout': 'inf',
                      '--no-write-rescue-max-steps': '0', '--no-write-rescue-variant': 'xhigh'}.items():
        if arg_value(actual_argv, flag) != val:
            raise RuntimeError(f'generated {flag} mismatch')
    for required in ('--single-code-only', '--prompt-only-test-inputs', '--rlm-training-context',
                     '--no-task-timeout', '--solver-tool-first', '--detailed-training-feedback',
                     '--no-write-rescue-disable-thinking'):
        if required not in actual_argv:
            raise RuntimeError(f'generated argv lost required flag {required}')
    argv_sha = canonical(actual_argv)
    commands = read_json(BUNDLE / 'COMMANDS.json')
    commands['argv'] = actual_argv
    commands['argv_sha256'] = argv_sha
    commands['actual_argv_validation'] = {
        'status': 'passed', 'seed': SEED, 'remote_bundle': REMOTE_BUNDLE,
        'remote_output': REMOTE_OUTPUT, 'old_source_identity_absent': True,
    }
    write_json(BUNDLE / 'COMMANDS.json', commands)

    # Actual fallback parser and per-worker propagation validation.
    old_argv = list(sys.argv)
    try:
        sys.argv = actual_argv[2:]
        fallback = load_module('first_candidate_preload_seed09_fallback', BUNDLE / FALLBACK_PATH)
        parsed = fallback.parse_args()
    finally:
        sys.argv = old_argv
    if parsed.context_size != 262144 or parsed.output_limit != 32768 or parsed.concurrency != 15:
        raise RuntimeError('fallback parser lost context/output/concurrency')
    import math
    if parsed.max_unmodified_solver_steps != 6 or not math.isinf(parsed.no_write_rescue_timeout) or parsed.no_write_rescue_max_steps != 0:
        raise RuntimeError('fallback parser lost no-write control settings')
    if parsed.no_write_rescue_disable_thinking is not True or parsed.solver_tool_first is not True:
        raise RuntimeError('fallback parser lost inherited first-candidate controls')
    parsed.stop_at_unix = time.time() + 120.0
    bounded = fallback._bounded_worker_args(parsed, 'http://127.0.0.1:8043')
    if bounded.base_url != 'http://127.0.0.1:8043' or bounded.no_write_rescue_disable_thinking is not True:
        raise RuntimeError('bounded worker propagation failed')
    parser_receipt = {
        'status': 'passed', 'context_size': parsed.context_size, 'output_limit': parsed.output_limit,
        'concurrency': parsed.concurrency, 'seed': SEED,
        'no_write_rescue_disable_thinking': parsed.no_write_rescue_disable_thinking,
        'bounded_worker': {'base_url': bounded.base_url,
                           'no_write_rescue_disable_thinking': bounded.no_write_rescue_disable_thinking,
                           'stage_timeout': bounded.stage_timeout},
    }

    # The copied runner's own input validation and byte comparisons prove that
    # this is the same public panel, even though the sampling seed is different.
    runner.validate_public_inputs(plan, BUNDLE)
    if hasattr(runner, 'validate_early_source_capture'):
        runner.validate_early_source_capture(plan)
    unchanged = {}
    for name in ('challenges.json', 'empty_baseline.json', 'SOURCE_PANEL_MANIFEST.json', 'INPUT_RECEIPT.json'):
        src = SOURCE_BUNDLE / name
        dst = BUNDLE / name
        unchanged[name] = {'source_sha256': sha_file(src), 'repeat_sha256': sha_file(dst),
                           'identical': src.read_bytes() == dst.read_bytes()}
        if not unchanged[name]['identical']:
            raise RuntimeError(f'public input bytes changed: {name}')
    if unchanged['challenges.json']['repeat_sha256'] != PANEL_SHA:
        raise RuntimeError('panel challenge SHA does not match frozen panel identity')

    # The evaluator and visible-preload treatment are byte-identical to the
    # seed-10 arm; only the public-seed policy source changes.
    code_unchanged = {}
    for name in (EVAL_PATH, 'scripts/run_nvarc_opencode_fallback.py', RUNNER_PATH):
        code_unchanged[name] = {'source_sha256': sha_file(SOURCE_BUNDLE / name),
                                'repeat_sha256': sha_file(BUNDLE / name),
                                'identical': (SOURCE_BUNDLE / name).read_bytes() == (BUNDLE / name).read_bytes()}
        if not code_unchanged[name]['identical']:
            raise RuntimeError(f'unexpected runtime source change: {name}')
    if source_policy.replace('_PUBLIC_SEED = 20260910', '_PUBLIC_SEED = 20260909') != policy_path.read_text(encoding='utf-8'):
        raise RuntimeError('public seed policy patch is not exact')

    diff = {
        'schema': 'opencode-rlm27-first-candidate-preload-seed-repeat-diff-v1',
        'status': 'prepared_not_dispatched', 'source_run_id': SOURCE_RUN, 'run_id': RUN_ID,
        'source_bundle': str(SOURCE_BUNDLE), 'bundle': str(BUNDLE),
        'exact_deltas': {
            'identity': {'source_run_id': SOURCE_RUN, 'repeat_run_id': RUN_ID, 'container': CONTAINER,
                         'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT},
            'sampling_seed': {'source': SOURCE_SEED, 'repeat': SEED,
                              'transport': 'PLAN.seed and sampling_seed_transport.plan_seed plus public validator constant'},
            'predecessor': {'path': PREDECESSOR, 'terminal_marker': 'TERMINAL',
                            'failure_policy': 'continue_independent_after_terminal'},
            'panel': {'challenge_sha256': PANEL_SHA, 'task_count': 15, 'query_count': 23,
                      'bytes_unchanged': True, 'panel_selection_seed_unchanged': True},
            'unchanged_controls': ['visible_context_preload evaluator', 'first-candidate thinking-repair',
                                   'model/server profile', 'context/output limits', 'c15',
                                   'solver-tool-first', 'rescue settings', '990-second cutoff',
                                   'query-label exclusion'],
        },
        'changed_paths': ['PLAN.json', 'COMMANDS.json', 'SERVER_COMMAND.json', 'BUDGET_POLICY.json', POLICY_PATH],
        'runtime_source_unchanged': code_unchanged,
        'input_validation': unchanged, 'argv_validation': {'status': 'passed', 'argv_sha256': argv_sha},
        'parser_validation': parser_receipt,
        'source_manifest_sha256': source_manifest_sha,
        'query_labels_deployed': False, 'query_outputs_read': False,
        'remote_action': False, 'queue_action': False, 'gpu_action': False, 'inference_executed': False,
    }
    write_json(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json', diff)

    manifest_sha = rewrite_manifest(BUNDLE)
    verify_manifest(BUNDLE)
    if sha_file(SOURCE_BUNDLE / 'SHA256SUMS') != source_manifest_sha:
        raise RuntimeError('source frozen manifest changed during preparation')
    write_json(OUTPUT_ROOT / 'PREPARED_COMMAND.json', {
        'schema': 'opencode-rlm27-first-candidate-preload-seed09-command-v1',
        'prepared_only': True, 'run_id': RUN_ID, 'source_run_id': SOURCE_RUN,
        'validation_argv': [sys.executable, str(BUNDLE / 'scripts/run_rlm_halfbudget_controller.py'), '--bundle', str(BUNDLE)],
        'remote_validation_argv': server['validate_argv'], 'remote_launch_argv': server['launch_argv'],
        'controller_argv_requires_run': server['controller_argv'][-1] == '--run',
        'validate_argv_excludes_run': '--run' not in server['validate_argv'],
        'predecessor': PREDECESSOR, 'seed': SEED, 'panel_sha256': PANEL_SHA,
        'query_labels_deployed': False, 'gpu_action': False, 'queue_action': False,
    })
    receipt = {
        'schema': 'opencode-rlm27-first-candidate-preload-seed09-preparation-v1',
        'status': 'prepared_not_dispatched', 'run_id': RUN_ID, 'source_run_id': SOURCE_RUN,
        'source_control_bundle': str(SOURCE_BUNDLE), 'source_control_manifest_sha256': source_manifest_sha,
        'bundle': str(BUNDLE), 'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'predecessor': PREDECESSOR, 'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'seed': SEED, 'seed_repeat_of': SOURCE_RUN, 'panel_sha256': PANEL_SHA,
        'task_count': 15, 'query_count': 23, 'concurrency': 15,
        'plan_sha256': sha_file(BUNDLE / 'PLAN.json'), 'bundle_manifest_sha256': manifest_sha,
        'bundle_manifest_file_count': len(verify_manifest(BUNDLE)),
        'normalized_diff_receipt': str(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json'),
        'prepared_command': str(OUTPUT_ROOT / 'PREPARED_COMMAND.json'),
        'actual_argv': actual_argv, 'actual_argv_sha256': argv_sha,
        'parser_validation': parser_receipt, 'input_validation': unchanged,
        'runtime_source_unchanged': code_unchanged,
        'query_labels_deployed': False, 'query_outputs_available': False,
        'official_score_claimed': False, 'remote_action': False, 'queue_action': False,
        'gpu_action': False, 'inference_executed': False, 'prepared_utc': time.time(),
    }
    # This is the final write.  Do not mutate BUNDLE after this receipt.
    write_json(OUTPUT_ROOT / 'PREPARATION_RECEIPT.json', receipt)
    (OUTPUT_ROOT / 'PREPARATION_NOTES.md').write_text(
        'Prepared only; root owns remote validation, deployment, and queueing.\n'
        'This is a seed-09 paired repeat of the frozen visible-context preload arm.\n'
        'Only identity, sampling seed/public seed validator, and terminal predecessor gate differ.\n'
        'The random15 panel bytes and evaluator/runtime source are unchanged.\n'
        'No remote action, GPU action, service action, or inference occurred during preparation.\n', encoding='utf-8')
    print(json.dumps({'run_id': RUN_ID, 'bundle': str(BUNDLE), 'changed_paths': diff['changed_paths'],
                      'plan_sha256': receipt['plan_sha256'], 'bundle_manifest_sha256': manifest_sha,
                      'argv_sha256': argv_sha, 'panel_sha256': PANEL_SHA, 'seed': SEED}, sort_keys=True))


if __name__ == '__main__':
    main()
