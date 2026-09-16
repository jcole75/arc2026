#!/usr/bin/env python3
"""Freeze the direct 27B RLM early-code/recovery half-budget pilot.

Copies the frozen ordinary-RLM random15 control, adds the existing executable
solver-tool-first and terminal-artifact-recovery flags, and adds an identity
bound external 990-second cutoff. It never launches, queues, or reads labels.
"""
from __future__ import annotations
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

SOURCE_BUNDLE = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_early_hypothesis_control_random15_20260909/bundle')
SOURCE_RUN_ID = 'opencode_rlm_27b_early_hypothesis_control_random15_20260909'
RUN_ID = 'opencode_rlm27_earlycode_recovery_halfbudget_random15_20260910'
RUNS_ROOT = Path('/media/jcole75/8T/arc2026-runs')
OUTPUT_ROOT = RUNS_ROOT / (RUN_ID + '_prepared')
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
REMOTE_OUTPUT = f'{REMOTE_ROOT}/{RUN_ID}'
REMOTE_BUNDLE = f'{REMOTE_ROOT}/{RUN_ID}/bundle'
CONTAINER = 'arc-rlm27-earlycode-recovery-halfbudget-20260910'
PANEL_SHA = 'd4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0'
SEED = 20260910
TASKS = 15
QUERIES = 23
MODEL = 'qwen38-nvfp4'
CONCURRENCY = 15
SOURCE_ROOT_CONTEXT = 65536
ROOT_CONTEXT = 262144
ROOT_OUTPUT = 32768
SERVER_CONTEXT = 262144
SOLVER_CUTOFF = 990.0
BASELINE_SECONDS = 2098.0936963558197
ACCEPTANCE_BUDGET = BASELINE_SECONDS / 2.0
SHUTDOWN_RESERVE = ACCEPTANCE_BUDGET - SOLVER_CUTOFF

class PreparationError(ValueError):
    pass

def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())

def canon(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()

def read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise PreparationError(f'{label} must be a regular file: {path}')
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreparationError(f'invalid {label}: {exc}') from exc

def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

def replace(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [replace(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: replace(v, old, new) for k, v in value.items()}
    return value

def verify_manifest(bundle: Path) -> None:
    if not bundle.is_dir() or bundle.is_symlink():
        raise PreparationError(f'bad source bundle: {bundle}')
    try:
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PreparationError(f'source manifest verification failed: {exc}') from exc

def source_plan(bundle: Path) -> dict[str, Any]:
    verify_manifest(bundle)
    plan = read_json(bundle / 'PLAN.json', 'source PLAN.json')
    if not isinstance(plan, dict) or plan.get('run_id') != SOURCE_RUN_ID:
        raise PreparationError('source is not the frozen ordinary RLM control')
    expected = {
        'challenge_sha256': PANEL_SHA, 'seed': SEED, 'task_count': TASKS,
        'query_count': QUERIES, 'concurrency': CONCURRENCY,
        'root_context_size': SOURCE_ROOT_CONTEXT, 'root_output_limit': ROOT_OUTPUT,
        'terminal_artifact_recovery': False, 'early_runnable_hypothesis': False,
        'query_outputs_on_remote': False, 'query_solution_file_read': False,
    }
    for key, wanted in expected.items():
        if plan.get(key) != wanted:
            raise PreparationError(f'source plan differs for {key}: {plan.get(key)!r} != {wanted!r}')
    if plan.get('model_id') != MODEL:
        raise PreparationError('source server model differs')
    if plan.get('server_context_limit') != SERVER_CONTEXT:
        raise PreparationError('source server context differs')
    arms = plan.get('arms')
    if not isinstance(arms, list) or len(arms) != 1 or arms[0].get('name') != 'text' or arms[0].get('policy') != 'rlm' or arms[0].get('vision') is not False:
        raise PreparationError('source arm is not the frozen text RLM arm')
    for path in bundle.rglob('*'):
        if 'teacher' in path.name.lower() or 'handoff' in path.name.lower():
            raise PreparationError(f'source unexpectedly contains teacher/handoff path: {path}')
    for rel in ('scripts/run_rlm_vision_pair.py', 'scripts/run_nvarc_opencode_fallback.py'):
        if not (bundle / rel).is_file():
            raise PreparationError(f'missing frozen runtime file: {rel}')
    return plan

def patch_runner(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding='utf-8')
    insertion4 = (
        "    if plan.get('solver_tool_first') is True:\n"
        "        run.append('--solver-tool-first')\n"
        "    if plan.get('terminal_artifact_recovery') is True:\n"
        "        run.append('--terminal-artifact-recovery')\n"
    )
    insertion8 = (
        "        if plan.get('solver_tool_first') is True:\n"
        "            run.append('--solver-tool-first')\n"
        "        if plan.get('terminal_artifact_recovery') is True:\n"
        "            run.append('--terminal-artifact-recovery')\n"
    )
    marker4 = "    run.extend(arm_policy_arguments(arm))\n    if bool(arm.get('native_compaction_continue', False)):\n"
    marker8 = "        run.extend(arm_policy_arguments(arm))\n        if bool(arm.get('native_compaction_continue', False)):\n"
    if original.count(marker4) != 1 or original.count(marker8) != 1:
        raise PreparationError('RLM runner command markers were not the expected two')
    patched = original.replace(marker8, insertion8 + marker8, 1)
    patched = patched.replace(marker4, insertion4 + marker4, 1)
    ast.parse(patched, filename=str(path))
    path.write_text(patched, encoding='utf-8')
    return {'path': 'scripts/run_rlm_vision_pair.py', 'baseline_sha256': sha_bytes(original.encode()),
            'treatment_sha256': sha_file(path), 'delta': 'append plan-selected solver-tool-first and terminal-recovery flags'}

def patch_policy_builder(path: Path) -> dict[str, Any]:
    """Make the matched RLM command builder emit the full current root context."""
    original = path.read_text(encoding='utf-8')
    marker = '_ROOT_CONTEXT = 65536'
    if original.count(marker) != 1:
        raise PreparationError('matched RLM policy context marker was not unique')
    patched = original.replace(marker, '_ROOT_CONTEXT = 262144', 1)
    ast.parse(patched, filename=str(path))
    path.write_text(patched, encoding='utf-8')
    return {'path': 'scripts/opencode_matched_eval_policy.py', 'baseline_sha256': sha_bytes(original.encode()),
            'treatment_sha256': sha_file(path), 'delta': 'matched RLM builder accepts and emits root context 262144'}

def make_budget_controller(bundle: Path) -> dict[str, Any]:
    source = Path(__file__).with_name('run_opencode_fixed_run_budget.py')
    if not source.is_file():
        raise PreparationError(f'missing budget controller source: {source}')
    original = source.read_text(encoding='utf-8')
    patched = original.replace('Run a frozen single-original OpenCode arm', 'Run a frozen single text-RLM OpenCode arm', 1)
    for old, new in (
        ('SCHEMA = "opencode-fixed-run-budget-v1"', 'SCHEMA = "opencode-rlm-halfbudget-v1"'),
        ('RESULT_SCHEMA = "opencode-fixed-run-budget-result-v1"', 'RESULT_SCHEMA = "opencode-rlm-halfbudget-result-v1"'),
        ('INTENT_SCHEMA = "opencode-fixed-run-budget-signal-intent-v1"', 'INTENT_SCHEMA = "opencode-rlm-halfbudget-signal-intent-v1"'),
        ('ATTENTION_SCHEMA = "opencode-fixed-run-budget-attention-v1"', 'ATTENTION_SCHEMA = "opencode-rlm-halfbudget-attention-v1"'),
        ('"schema": "opencode-fixed-run-budget-snapshot-v1"', '"schema": "opencode-rlm-halfbudget-snapshot-v1"'),
    ):
        if patched.count(old) != 1:
            raise PreparationError(f'missing budget controller marker: {old}')
        patched = patched.replace(old, new, 1)
    old = '''    if arm.get("name") != "original" or arm.get("policy", "original") != "original":
        raise BudgetError("fixed run budget requires the original arm")
    if arm.get("vision", False) is not False:
        raise BudgetError("fixed run budget requires a non-vision original arm")
'''
    new = '''    if arm.get("name") != "text" or arm.get("policy") != "rlm":
        raise BudgetError("RLM half-budget requires the frozen text RLM arm")
    if arm.get("vision", False) is not False:
        raise BudgetError("RLM half-budget requires a text-only RLM arm")
'''
    if patched.count(old) != 1:
        raise PreparationError('budget controller arm validation marker was not unique')
    patched = patched.replace(old, new, 1)
    ast.parse(patched, filename=str(bundle / 'scripts/run_rlm_halfbudget_controller.py'))
    target = bundle / 'scripts/run_rlm_halfbudget_controller.py'
    target.write_text(patched, encoding='utf-8')
    return {'path': 'scripts/run_rlm_halfbudget_controller.py', 'source': str(source),
            'source_sha256': sha_file(source), 'treatment_sha256': sha_file(target),
            'delta': 'identity-bound wrapper accepts only text policy=rlm and uses the 990s cutoff'}

def build_plan(source: dict[str, Any], source_bundle: Path) -> dict[str, Any]:
    plan = copy.deepcopy(replace(source, SOURCE_RUN_ID, RUN_ID))
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID, 'remote_output': REMOTE_OUTPUT,
        'remote_bundle': REMOTE_BUNDLE, 'prepared_artifact_root': str(OUTPUT_ROOT),
        'container': CONTAINER, 'status_at_freeze': 'prepared_not_dispatched',
        'dispatch_status': 'prepared_not_dispatched',
        'purpose': 'Direct Qwen3.8-27B text RLM on frozen random15 with existing solver-tool-first and terminal artifact recovery; no teacher stage or handoff.',
        'teacher_stage': False,
        'solver_tool_first': True, 'terminal_artifact_recovery': True,
        'terminal_artifact_recovery_status': 'enabled_after_normal_native_stage',
        'predecessor': f'{REMOTE_ROOT}/opencode_teacher_analysis_to_27b_recovery_toolfirst_random15_20260910',
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'external_budget_seconds': SOLVER_CUTOFF,
        'startup_inclusive_budget_seconds': ACCEPTANCE_BUDGET,
        'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF,
        'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE,
        'cutoff_submission_semantics': 'last host-published submission checkpoint at SIGTERM; unfinished solver files retained for training-only audit and never post-cutoff backfilled',
        'budget_reference': {
            'matched_original_run_id': 'opencode_original_current_source_random15_20260909',
            'matched_original_startup_inclusive_seconds': BASELINE_SECONDS,
            'acceptance_budget_seconds': ACCEPTANCE_BUDGET,
            'solver_cutoff_seconds': SOLVER_CUTOFF,
            'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE,
            'late_completion_is_not_a_pass': True,
        },
        'comparison_limits': [
            'Combined treatment, not a single-factor ablation: teacher removal, solver-tool-first, terminal recovery, and external budget supervision differ from the teacher/recovery arm.',
            'Frozen panel, label-safe inputs, model, server profile, seed, concurrency, root context, and output allowance are retained from the ordinary RLM control.',
            'The 990s solver cutoff starts at the runner root STARTED marker after dispatch setup; queue/dispatch setup is excluded from that solver clock. Acceptance uses actual queue-dispatch-to-terminal lifecycle time and the 59.0468481779099s shutdown/records reserve.',
            'No per-task timeout or finite model/tool step ceiling is introduced; the outer cutoff is the only global censor.',
        ],
        'official_score_claimed': False, 'query_labels_deployed': False,
        'query_outputs_available': False, 'query_solution_file_read': False,
        'prior_prediction_artifacts_attached': False,
        'source_control_bundle': str(source_bundle),
        'source_control_plan_sha256': sha_file(source_bundle / 'PLAN.json'),
        'source_control_manifest_sha256': sha_file(source_bundle / 'SHA256SUMS'),
    })
    # This ordinary-RLM plan stores the frozen server settings at top level;
    # keep that shape rather than importing the teacher controller schema.
    plan['container'] = CONTAINER
    plan['root_context_size'] = ROOT_CONTEXT
    return plan

def build_commands(source_commands: dict[str, Any]) -> dict[str, Any]:
    commands = copy.deepcopy(replace(source_commands, SOURCE_RUN_ID, RUN_ID))
    argv = commands.get('argv')
    if not isinstance(argv, list) or '--rlm-training-context' not in argv:
        raise PreparationError('source COMMANDS.json lacks ordinary RLM argv')
    insert_at = argv.index('--rlm-training-context') + 1
    for flag in ('--solver-tool-first', '--terminal-artifact-recovery'):
        if flag not in argv:
            argv.insert(insert_at, flag)
            insert_at += 1
    try:
        context_index = argv.index('--context-size')
        argv[context_index + 1] = str(ROOT_CONTEXT)
    except (ValueError, IndexError) as exc:
        raise PreparationError('source command lacks a valid --context-size') from exc
    commands.update({'run_id': RUN_ID, 'dispatch_status': 'prepared_not_dispatched',
                     'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
                     'predecessor': f'{REMOTE_ROOT}/opencode_teacher_analysis_to_27b_recovery_toolfirst_random15_20260910',
                     'predecessor_success_marker': 'TERMINAL',
                     'predecessor_failure_policy': 'continue_independent_after_terminal',
                     'root_context_size': ROOT_CONTEXT,
                     'solver_tool_first': True, 'terminal_artifact_recovery': True,
                     'external_budget_seconds': SOLVER_CUTOFF,
                     'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF,
                     'startup_inclusive_budget_seconds': ACCEPTANCE_BUDGET,
                     'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE,
                     'teacher_stage': False,
                     'argv': argv, 'argv_sha256': sha_bytes(canon(argv)),
                     'query_labels_deployed': False, 'query_outputs_available': False,
                     'official_score_claimed': False})
    return commands

def rewrite_manifest(bundle: Path) -> str:
    rows = []
    for path in sorted(bundle.rglob('*')):
        if not path.is_file() or path.name == 'SHA256SUMS':
            continue
        if path.is_symlink() or '__pycache__' in path.parts or path.suffix == '.pyc':
            raise PreparationError(f'unsafe/cache file in bundle: {path}')
        rows.append(f'{sha_file(path)}  {path.relative_to(bundle).as_posix()}')
    data = ('\n'.join(rows) + '\n').encode()
    (bundle / 'SHA256SUMS').write_bytes(data)
    return sha_bytes(data)

def changed_paths(source: Path, bundle: Path) -> list[str]:
    before = {p.relative_to(source).as_posix(): p for p in source.rglob('*') if p.is_file()}
    after = {p.relative_to(bundle).as_posix(): p for p in bundle.rglob('*') if p.is_file()}
    return [rel for rel in sorted(set(before) | set(after)) if rel != 'SHA256SUMS' and (rel not in before or rel not in after or before[rel].read_bytes() != after[rel].read_bytes())]

def prepare() -> dict[str, Any]:
    source_bundle = SOURCE_BUNDLE.resolve()
    source = source_plan(source_bundle)
    if OUTPUT_ROOT.exists():
        raise PreparationError(f'refusing to replace existing preparation: {OUTPUT_ROOT}')
    OUTPUT_ROOT.mkdir(parents=True)
    bundle = OUTPUT_ROOT / 'bundle'
    shutil.copytree(source_bundle, bundle, symlinks=False, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if any('teacher' in p.name.lower() or 'handoff' in p.name.lower() for p in bundle.rglob('*')):
        raise PreparationError('copied source contains teacher/handoff artifacts')
    runner_patch = patch_runner(bundle / 'scripts/run_rlm_vision_pair.py')
    policy_patch = patch_policy_builder(bundle / 'scripts/opencode_matched_eval_policy.py')
    controller_patch = make_budget_controller(bundle)
    plan = build_plan(source, source_bundle)
    write_json(bundle / 'PLAN.json', plan)
    write_json(bundle / 'COMMANDS.json', build_commands(read_json(source_bundle / 'COMMANDS.json', 'source COMMANDS.json')))
    write_json(bundle / 'BUDGET_POLICY.json', {
        'schema': 'opencode-rlm27-earlycode-recovery-halfbudget-policy-v1', 'run_id': RUN_ID,
        'baseline_run_id': 'opencode_original_current_source_random15_20260909',
        'baseline_startup_inclusive_seconds': BASELINE_SECONDS,
        'acceptance_budget_seconds': ACCEPTANCE_BUDGET,
        'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF,
        'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE,
        'cutoff_clock': 'runner root STARTED marker after dispatch setup and before model startup; setup is excluded from the 990s solver clock',
        'acceptance_lifecycle_clock': 'queue-dispatch invocation through final TERMINAL marker',
        'full_lifecycle_measured': True, 'late_completion_fails_budget': True,
        'per_task_timeout': None, 'max_agent_steps': 0, 'max_unmodified_solver_steps': 0,
        'cutoff_submission_semantics': 'official score uses the last host-published submission checkpoint at SIGTERM; unfinished solver files are retained for training-only audit and are never post-cutoff backfilled',
        'teacher_stage': False, 'query_labels_deployed': False,
    })
    remote_controller = [str(plan['python']), '-u', f'{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py', '--bundle', REMOTE_BUNDLE]
    write_json(bundle / 'SERVER_COMMAND.json', {
        'schema': 'opencode-rlm27-earlycode-recovery-halfbudget-server-command-v1',
        'run_id': RUN_ID, 'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'controller_argv': remote_controller + ['--run'], 'validate_argv': remote_controller,
        'launch_argv': remote_controller + ['--run'], 'prepared_not_dispatched': True,
        'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF,
        'startup_inclusive_budget_seconds': ACCEPTANCE_BUDGET,
        'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE,
        'predecessor': plan['predecessor'], 'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'no_task_timeout': True, 'teacher_stage': False,
        'query_labels_deployed': False, 'gpu_action': False, 'queue_action': False,
    })
    changed = changed_paths(source_bundle, bundle)
    allowed = {'PLAN.json', 'COMMANDS.json', 'BUDGET_POLICY.json', 'SERVER_COMMAND.json', 'scripts/run_rlm_vision_pair.py', 'scripts/opencode_matched_eval_policy.py', 'scripts/run_rlm_halfbudget_controller.py'}
    if set(changed) != allowed:
        raise PreparationError(f'unexpected changed paths: {changed}')
    diff = {
        'schema': 'opencode-rlm27-earlycode-recovery-halfbudget-diff-v1', 'source_run_id': SOURCE_RUN_ID,
        'run_id': RUN_ID, 'changed_paths': changed,
        'exact_deltas': {
            'teacher_stage': {'source': 'none in source control', 'treatment': False},
            'solver_tool_first': {'source_command': False, 'treatment_command': True},
            'terminal_artifact_recovery': {'source_command': False, 'treatment_command': True},
            'solver_cutoff_seconds': {'source': None, 'treatment': SOLVER_CUTOFF},
            'acceptance_budget_seconds': {'source': None, 'treatment': ACCEPTANCE_BUDGET},
            'shutdown_records_reserve_seconds': {'source': None, 'treatment': SHUTDOWN_RESERVE},
            'concurrency': {'source': CONCURRENCY, 'treatment': CONCURRENCY}, 'seed': {'source': SEED, 'treatment': SEED},
            'panel_sha256': {'source': PANEL_SHA, 'treatment': PANEL_SHA}, 'root_context_size': {'source': SOURCE_ROOT_CONTEXT, 'treatment': ROOT_CONTEXT},
            'root_output_limit': {'source': ROOT_OUTPUT, 'treatment': ROOT_OUTPUT},
        }, 'runner_patch': runner_patch, 'policy_builder_patch': policy_patch, 'budget_controller_patch': controller_patch,
        'no_teacher_or_handoff_paths': True, 'query_labels_deployed': False, 'inference_executed': False,
    }
    write_json(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json', diff)
    manifest_sha = rewrite_manifest(bundle)
    controller_argv = [str(plan['python']), '-u', str(bundle / 'scripts/run_rlm_halfbudget_controller.py'), '--bundle', str(bundle)]
    write_json(OUTPUT_ROOT / 'PREPARED_COMMAND.json', {
        'schema': 'opencode-rlm27-earlycode-recovery-halfbudget-command-v1', 'prepared_only': True,
        'run_id': RUN_ID, 'validation_argv': controller_argv, 'launch_argv': controller_argv + ['--run'],
        'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF, 'startup_inclusive_budget_seconds': ACCEPTANCE_BUDGET,
        'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE, 'no_task_timeout': True,
        'teacher_stage': False, 'query_labels_deployed': False,
    })
    receipt = {
        'schema': 'opencode-rlm27-earlycode-recovery-halfbudget-preparation-v1', 'status': 'prepared_not_dispatched', 'run_id': RUN_ID,
        'source_control_bundle': str(source_bundle), 'source_control_plan_sha256': sha_file(source_bundle / 'PLAN.json'),
        'source_control_manifest_sha256': sha_file(source_bundle / 'SHA256SUMS'), 'bundle': str(bundle),
        'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'plan_sha256': sha_file(bundle / 'PLAN.json'), 'bundle_manifest_sha256': manifest_sha,
        'normalized_diff_receipt': str(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json'), 'prepared_command': str(OUTPUT_ROOT / 'PREPARED_COMMAND.json'),
        'baseline_run_id': 'opencode_original_current_source_random15_20260909',
        'panel_sha256': PANEL_SHA, 'seed': SEED, 'task_count': TASKS, 'query_count': QUERIES, 'model_id': MODEL,
        'concurrency': CONCURRENCY, 'root_context_size': ROOT_CONTEXT, 'root_output_limit': ROOT_OUTPUT, 'server_context_limit': SERVER_CONTEXT,
        'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF, 'startup_inclusive_budget_seconds': ACCEPTANCE_BUDGET,
        'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE, 'no_task_timeout': True, 'max_agent_steps': 0,
        'max_unmodified_solver_steps': 0, 'solver_tool_first': True, 'terminal_artifact_recovery': True, 'teacher_stage': False,
        'cutoff_submission_semantics': 'last host-published submission checkpoint at SIGTERM; no post-cutoff backfill from unfinished solver files',
        'query_labels_deployed': False, 'query_outputs_available': False, 'official_score_claimed': False,
        'remote_action': False, 'queue_action': False, 'gpu_action': False, 'inference_executed': False,
        'prepared_utc': datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUTPUT_ROOT / 'PREPARATION_RECEIPT.json', receipt)
    return receipt

if __name__ == '__main__':
    try:
        print(json.dumps(prepare(), sort_keys=True))
    except (OSError, PreparationError, ValueError) as exc:
        raise SystemExit(f'preparation_error: {exc}')
