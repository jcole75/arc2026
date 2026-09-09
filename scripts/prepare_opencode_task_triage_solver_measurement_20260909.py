#!/usr/bin/env python3
"""Prepare, but never dispatch, ordinary-RLM measurements for triage development.

The shadow screen and the solver measurement are separate artifacts.  This
utility freezes the existing importfix1 text runner against the fixed
public-evaluation-derived development15 panel, creates an empty host baseline,
and records the per-task budget checkpoint contract.  It does not contact a
model, inspect query solutions, or create a queue/dispatch marker.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any


ARCHIVE_ROOT = Path('/media/jcole75/8T')
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_BUNDLE = ARCHIVE_ROOT / (
    'arc2026-runs/opencode_rlm_27b_native_continue_random15_20260909_importfix1_prepared/'
    'control_bundle'
)
DEFAULT_PANEL_ROOT = ARCHIVE_ROOT / 'arc2026-runs/opencode_task_triage_development15_20260909'
DEFAULT_OUTPUT_ROOT = ARCHIVE_ROOT / 'arc2026-runs/opencode_task_triage_solver_development15_20260909_clockfix2_prepared'
SEEDS = (20260909, 20260910)
SOLVER_BUDGET_SECONDS = 1050.2663223743439
CHECKPOINT_FRACTIONS = (0.25, 0.50, 0.75, 1.00)
SCREEN_RUN_ID = 'opencode_task_triage_development15_20260909_shadow_screen_v3'
PANEL_SCHEMA = 'opencode-triage-development-panel-v1'
PLAN_SCHEMA = 'opencode-task-triage-solver-measurement-v1'


class PreparationError(ValueError):
    """Raised when a frozen input or source binding is invalid."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha(value: Any) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise PreparationError(f'{label} must be a regular file: {path}')
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreparationError(f'invalid {label}: {path}: {exc}') from exc


def _under_archive(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(ARCHIVE_ROOT.resolve()):
        raise PreparationError(f'{label} must be under {ARCHIVE_ROOT}: {resolved}')
    return resolved


def _regular(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_symlink() or not resolved.is_file():
        raise PreparationError(f'{label} must be a regular file: {resolved}')
    return resolved


def _copy_tree(source: Path, destination: Path) -> None:
    if destination.exists():
        raise PreparationError(f'refusing to overwrite prepared root: {destination}')
    destination.mkdir(parents=True)
    entries = []
    for line in (source / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise PreparationError(f'malformed source manifest line: {line!r}')
        entries.append(parts[1].lstrip('*'))
    for relative in entries:
        source_path = source / relative
        if source_path.is_symlink() or not source_path.is_file():
            raise PreparationError(f'source manifest entry is not a regular file: {relative}')
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target)


def _empty_baseline(challenges: dict[str, Any]) -> dict[str, list[dict[str, list[list[list[int]]]]]]:
    baseline: dict[str, list[dict[str, list[list[list[int]]]]]] = {}
    for task_id, task in challenges.items():
        tests = task.get('test') if isinstance(task, dict) else None
        if not isinstance(tests, list) or not tests:
            raise PreparationError(f'development task {task_id} has no test list')
        if any(not isinstance(test, dict) or set(test) != {'input'} for test in tests):
            raise PreparationError(f'development task {task_id} contains non-input test data')
        baseline[task_id] = [
            {'attempt_1': [[0]], 'attempt_2': [[0]]}
            for _ in tests
        ]
    return baseline


def _load_source_driver(path: Path):
    spec = importlib.util.spec_from_file_location('triage_frozen_vision_pair', path)
    if spec is None or spec.loader is None:
        raise PreparationError(f'cannot load frozen generation driver: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # pragma: no cover - exact source errors are reported
        raise PreparationError(f'frozen generation driver import failed: {exc}') from exc
    return module


def _recalculate_sums(bundle: Path) -> str:
    rows: list[str] = []
    for path in sorted(bundle.rglob('*')):
        if not path.is_file() or path.is_symlink() or path.name == 'SHA256SUMS':
            continue
        rows.append(f'{sha256_file(path)}  {path.relative_to(bundle).as_posix()}')
    digest = '\n'.join(rows) + '\n'
    (bundle / 'SHA256SUMS').write_text(digest, encoding='utf-8')
    return sha256_file(bundle / 'SHA256SUMS')


def _verify_sums(bundle: Path) -> dict[str, Any]:
    """Verify every listed source byte and reject unlisted regular files."""
    sums_path = bundle / 'SHA256SUMS'
    lines = sums_path.read_text(encoding='utf-8').splitlines()
    expected: dict[str, str] = {}
    for line in lines:
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise PreparationError(f'malformed SHA256SUMS line in {sums_path}: {line!r}')
        rel = parts[1].lstrip('*')
        if rel in expected:
            raise PreparationError(f'duplicate SHA256SUMS entry: {rel}')
        expected[rel] = parts[0]
    actual_files: set[str] = set()
    ignored_unlisted: list[str] = []
    for path in bundle.rglob('*'):
        if path.name == 'SHA256SUMS' or not path.is_file():
            continue
        if path.is_symlink():
            raise PreparationError(f'source bundle contains a symlink: {path}')
        rel = path.relative_to(bundle).as_posix()
        actual_files.add(rel)
        if rel not in expected:
            if '__pycache__' in path.parts:
                ignored_unlisted.append(rel)
                continue
            raise PreparationError(f'unlisted regular source file: {rel}')
        if sha256_file(path) != expected[rel]:
            raise PreparationError(f'source byte hash mismatch: {rel}')
    missing = sorted(set(expected) - actual_files)
    if missing:
        raise PreparationError(f'SHA256SUMS lists missing source files: {missing[:5]}')
    return {
        'file_count': len(expected),
        'sums_sha256': sha256_file(sums_path),
        'ignored_unlisted_cache_files': sorted(ignored_unlisted),
    }


def _inject_task_clock_adapter(bundle: Path) -> dict[str, Any]:
    """Add only durable task-admission/publication telemetry to the copied bundle."""
    path = bundle / 'scripts/run_nvarc_opencode_fallback.py'
    text = path.read_text(encoding='utf-8')
    if 'opencode-task-triage-admission-adapter-v1' in text:
        raise PreparationError(f'task clock adapter already present in {path}')
    old_import = 'import math\nfrom pathlib import Path\n'
    new_import = 'import math\nimport os\nfrom pathlib import Path\n'
    if old_import not in text:
        raise PreparationError('fallback import anchor changed; refusing telemetry patch')
    text = text.replace(old_import, new_import, 1)
    helper_anchor = '\ndef _evaluate_job(\n'
    helper = r'''

def _durable_telemetry_json(path: Path, value: Any) -> None:
    """Publish an immutable telemetry artifact with file and directory sync."""
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError(f"refusing telemetry overwrite: {path}")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".telemetry-", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _write_task_admission_marker(args: argparse.Namespace, task_id: str, endpoint: str) -> None:
    """Persist the first task admission before any model/workspace work."""
    root = Path(args.scratch_root).parent / "host_admissions"
    root.mkdir(parents=True, exist_ok=True)
    marker = root / f"{task_id}.json"
    if marker.exists():
        return
    _durable_telemetry_json(marker, {
        "schema": "opencode-task-triage-admission-adapter-v1",
        "task_id": str(task_id),
        "admitted_unix": time.time(),
        "seed": os.environ.get("ARC_OPENCODE_SAMPLING_SEED"),
        "endpoint": str(endpoint),
        "pid": os.getpid(),
    })


'''
    if helper_anchor not in text:
        raise PreparationError('fallback task evaluator anchor changed; refusing telemetry patch')
    text = text.replace(helper_anchor, helper + 'def _evaluate_job(\n', 1)
    call_anchor = '    task_id = str(job["task_id"])\n'
    if call_anchor not in text:
        raise PreparationError('fallback task ID anchor changed; refusing admission patch')
    text = text.replace(
        call_anchor,
        call_anchor + '    _write_task_admission_marker(args, task_id, endpoint)\n',
        1,
    )
    publish_anchor = '    atomic_write_json(records_path, payload)\n    pending_path.unlink(missing_ok=True)\n'
    publish_replacement = r'''    atomic_write_json(records_path, payload)
    completed = metadata.get("last_completed_task_checkpoint")
    if isinstance(completed, dict) and completed.get("task_id"):
        checkpoint_root = records_path.parent / "host_checkpoints"
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        task_id = str(completed["task_id"])
        admission_path = records_path.parent / "host_admissions" / f"{task_id}.json"
        admission = _load_json(admission_path) if admission_path.is_file() else {}
        snapshot_root = checkpoint_root / f"{task_id}-{metadata['checkpoint_sequence']:08d}"
        task_records = [row for row in records if str(row.get("task_id")) == task_id]
        _durable_telemetry_json(snapshot_root / "submission.json", merged)
        _durable_telemetry_json(snapshot_root / "task_records.json", task_records)
        published_unix = time.time()
        _durable_telemetry_json(
            checkpoint_root / f"{task_id}-{metadata['checkpoint_sequence']:08d}.json",
            {
                "schema": "opencode-task-triage-publication-adapter-v1",
                "task_id": task_id,
                "checkpoint_sequence": metadata["checkpoint_sequence"],
                "published_unix": published_unix,
                "admitted_unix": admission.get("admitted_unix"),
                "submission_sha256": metadata["last_checkpoint_submission_sha256"],
                "records_sha256": _canonical_sha256(task_records),
                "record_count": len(task_records),
                "snapshot_directory": snapshot_root.name,
                "timestamp_basis": "after_immutable_snapshot_file_and_directory_fsync",
            },
        )
    pending_path.unlink(missing_ok=True)
'''
    if publish_anchor not in text:
        raise PreparationError('fallback publication anchor changed; refusing checkpoint patch')
    text = text.replace(publish_anchor, publish_replacement, 1)
    path.write_text(text, encoding='utf-8')
    return {
        'schema': 'opencode-task-triage-admission-publication-adapter-v1',
        'path': 'scripts/run_nvarc_opencode_fallback.py',
        'sha256': sha256_file(path),
        'changes': [
            'atomic first-admission marker under pilot/host_admissions',
            'immutable submission and task-record snapshots with fsync before publication timestamp',
            'seed/pid/endpoint provenance only; no model prompt or solver behavior change',
        ],
    }


def _validate_panel(panel_root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, str]:
    manifest = read_json(panel_root / 'PANEL_MANIFEST.json', 'development panel manifest')
    exposure = read_json(panel_root / 'EXPOSURE_AUDIT.json', 'development exposure audit')
    challenges_path = _regular(panel_root / 'challenges.json', 'development challenges')
    challenges = read_json(challenges_path, 'development challenges')
    if not isinstance(manifest, dict) or manifest.get('schema') != PANEL_SCHEMA:
        raise PreparationError('development panel manifest schema mismatch')
    task_ids = manifest.get('task_ids')
    if not isinstance(task_ids, list) or len(task_ids) != 15 or len(set(task_ids)) != 15:
        raise PreparationError('development panel must contain exactly 15 unique task IDs')
    if set(task_ids) != set(challenges):
        raise PreparationError('development panel IDs differ from challenges')
    if manifest.get('task_count') != 15 or manifest.get('expected_queries') != 20:
        raise PreparationError('development panel task/query counts are not 15/20')
    if manifest.get('query_outputs_in_bundle') is not False:
        raise PreparationError('development panel claims query outputs are present')
    if manifest.get('selection_used_scores_or_solutions') is not False:
        raise PreparationError('development panel selection was score/solution dependent')
    if manifest.get('public_eval_reassigned_to_development') is not True:
        raise PreparationError('development panel is not explicitly reassigned to development')
    challenge_sha = sha256_file(challenges_path)
    if manifest.get('challenge_sha256') != challenge_sha:
        raise PreparationError('development challenge hash differs from panel manifest')
    source_sha = manifest.get('source_sha256')
    if not isinstance(source_sha, str) or len(source_sha) != 64:
        raise PreparationError('development source hash is missing')
    if not isinstance(exposure, dict):
        raise PreparationError('development exposure audit is not an object')
    known = exposure.get('known_learning_or_collection_exposure') or {}
    if not isinstance(known, dict) or known.get('triage_known_exposure_count') != 6:
        raise PreparationError('development exposure audit must retain the known six-task disclosure')
    return manifest, exposure, challenges, challenge_sha, sha256_file(panel_root / 'PANEL_MANIFEST.json')


def _build_plan(
    *,
    source_plan: dict[str, Any],
    source_bundle: Path,
    bundle: Path,
    panel_root: Path,
    panel_manifest: dict[str, Any],
    exposure: dict[str, Any],
    challenges: dict[str, Any],
    seed: int,
    output_root: Path,
    model_port: int,
    capture_port: int,
    adapter_receipt: dict[str, Any],
) -> dict[str, Any]:
    run_id = f'opencode_task_triage_solver_development15_seed{seed}_20260909_clockfix2'
    remote_bundle = f'/lambda/nfs/east-3/arc2026-drm/bundles/{run_id}'
    remote_output = f'/lambda/nfs/east-3/arc2026-drm/runs/{run_id}'
    task_ids = list(panel_manifest['task_ids'])
    query_count = sum(len(challenges[task_id]['test']) for task_id in task_ids)
    arm = {
        'name': 'text',
        'policy': 'rlm',
        'vision': False,
        'compaction_policy': source_plan.get('compaction_policy', 'default'),
        'native_compaction_continue': bool(source_plan.get('native_compaction_continue', False)),
    }
    source_driver = bundle / 'scripts/run_rlm_vision_pair.py'
    plan = dict(source_plan)
    # Do not carry matched-pair, random15, transport-canary, or historical
    # dispatch claims from the source plan into this separate development
    # measurement.  The executable source is reused; experiment identity is
    # rebuilt below.
    for stale_key in (
        'control_generator_argv_sha256', 'dispatch_copy_runtime_runner_sha256',
        'dispatch_source_manifest_sha256', 'driver_patch',
        'frozen_source_manifest_sha256', 'matched_control_run_id',
        'matched_pair_id', 'matched_pair_role', 'matched_treatment_run_id',
        'metadata_revision', 'metadata_revision_of', 'predecessor_assignment',
        'predecessor_assignment_note', 'predecessor_contract',
        'predecessor_gate', 'predecessor_success_marker',
        'predecessor_summary_path', 'predecessor_terminal_marker',
        'preflight_runner_sha256', 'source_overrides', 'source_ancestry',
        'single_factor_treatment', 'treatment_generator_argv_sha256',
        'treatment_runner_sha256', 'transport_canary_evidence',
        'learning_exposure', 'known_training_collection_overlap_ids',
        'supersession', 'source_snapshot_role',
        'single_arm_command_reference', 'single_arm_command_reference_role',
    ):
        plan.pop(stale_key, None)
    plan.update({
        'schema': PLAN_SCHEMA,
        'run_id': run_id,
        'experiment': run_id,
        'status_at_freeze': 'prepared_not_dispatched',
        'dispatch_status': 'prepared_not_dispatched',
        'prepared_on_8t': True,
        'prepared_artifact_root': str(output_root),
        'prepared_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'public_eval_comparison': False,
        'public_eval_single_arm': True,
        'public_eval_reassigned_to_development': True,
        'dataset_split': 'public_evaluation_reassigned_development',
        'source': 'ARC-AGI-2 public evaluation source, explicitly reassigned to development',
        'purpose': 'Scoreless ordinary-RLM solve-by-budget measurement for triage development; no routing or promotion claim.',
        'pair_execution_mode': 'independent_seed_runs; no matched treatment arm',
        'panel': 'development15',
        'panel_manifest_path': str(panel_root / 'PANEL_MANIFEST.json'),
        'panel_manifest_sha256': sha256_file(panel_root / 'PANEL_MANIFEST.json'),
        'panel_selection_seed': panel_manifest.get('selection_seed'),
        'exposure_audit_path': str(panel_root / 'EXPOSURE_AUDIT.json'),
        'exposure_audit_sha256': sha256_file(panel_root / 'EXPOSURE_AUDIT.json'),
        'challenge_sha256': sha256_file(bundle / 'challenges.json'),
        'task_ids': task_ids,
        'task_count': len(task_ids),
        'query_count': query_count,
        'seed': seed,
        'model_port': model_port,
        'capture_port': capture_port,
        'remote_bundle': remote_bundle,
        'remote_output': remote_output,
        'container': f'arc-rlm-triage-development15-{seed}',
        'arms': [arm],
        'compaction_treatment_difference': (
            'No triage treatment is applied. This is one ordinary text RLM '
            'measurement per frozen seed using the importfix1 source policy; '
            'the shadow screen is recorded separately and cannot route, stop, '
            'or provide solver feedback.'
        ),
        'screen_shadow_run_id': SCREEN_RUN_ID,
        'screen_results_ignored_for_solver': True,
        'screen_routing_enabled': False,
        'query_outputs_on_remote': False,
        'query_solution_file_read': False,
        'query_answers_used_for_selection': False,
        'official_score_claimed': False,
        'historical_match_claim': False,
        'historical_match_status': 'not_a_public_promotion_run',
        'historical_reference_checkpoint_seconds': None,
        'historical_checkpoint_is_promotion_gate': False,
        'unseen_claim': False,
        'known_training_or_collection_exposure_count': 6,
        'known_training_collection_overlap_ids': sorted(
            (exposure.get('known_learning_or_collection_exposure') or {}).get(
                'triage_known_exposure_ids', []
            )
        ),
        'learning_exposure': sorted(
            (exposure.get('known_learning_or_collection_exposure') or {}).get(
                'triage_known_exposure_ids', []
            )
        ),
        'prior_full120_reference_exposure': True,
        'official_top2_target_points': None,
        'promotion_target_not_claimed': True,
        'runtime_target_ratio_to_matched_original': None,
        'solver_budget_seconds': SOLVER_BUDGET_SECONDS,
        'budget_checkpoints': [SOLVER_BUDGET_SECONDS * fraction for fraction in CHECKPOINT_FRACTIONS],
        'budget_checkpoint_fractions': list(CHECKPOINT_FRACTIONS),
        'budget_scope': 'per-task active solver seconds after admission; startup remains in CLOCK separately',
        'full_denominator': {'tasks': len(task_ids), 'queries': query_count},
        'checkpoint_contract': {
            'schema': 'opencode-task-terminal-checkpoint-v1',
            'files': [
                'text/pilot/submission.json', 'text/pilot/records.json',
                'text/pilot/records.json.pending', 'text/pilot/host_admissions/<task_id>.json',
                'text/pilot/host_checkpoints/<task_id>-<sequence>.json',
            ],
            'publication': 'output-first atomic task checkpoint after each admitted task, with an explicit publication timestamp',
            'admission': 'atomic marker is written before the task evaluator creates its workspace or sends a model request',
            'as_of_rule': 'include only a publication marker with published_unix <= the wall checkpoint and a matching admission marker; unbanked tasks contribute zero',
            'right_censoring': 'running or unfinished tasks remain in the full denominator and are right-censored for eventual solvability',
            'no_backdating': True,
            'final_duration_is_not_a_timestamp': True,
        },
        'stop_on_training_pass': True,
        'natural_completion_distinct_from_budget_cutoff': True,
        'predecessor': None,
        'predecessor_gate': None,
        'scheduling': 'prepared_only; root-owned future admission; no queue receipt or lifecycle marker created',
        'ports_note': 'Ports are preparation placeholders only; root must revalidate availability at any future dispatch.',
        'selection_policy': 'Fixed development15 panel; no score, solution, or shadow response used for selection or routing.',
        'source_bundle_run_id': source_plan.get('run_id'),
        'source_snapshot_role': 'reused_importfix1_runtime_source_only',
        'timing': (
            'Record startup-inclusive CLOCK separately. For solve-by-budget, use each task\'s '
            'admission-relative durable terminal checkpoint; do not backdate a result from a later poll.'
        ),
        'source_bundle_parent': str(source_bundle),
        'source_bundle_plan_sha256': sha256_file(source_bundle / 'PLAN.json'),
        'source_bundle_sums_sha256': sha256_file(source_bundle / 'SHA256SUMS'),
        'source_driver_sha256': sha256_file(source_driver),
        'task_clock_adapter': adapter_receipt,
        'source_policy_snapshot': {
            'compaction_policy': source_plan.get('compaction_policy'),
            'native_compaction_continue': source_plan.get('native_compaction_continue'),
            'autonomous_artifact_contract': source_plan.get('autonomous_artifact_contract'),
            'root_context_size': source_plan.get('root_context_size'),
            'root_output_limit': source_plan.get('root_output_limit'),
            'concurrency': source_plan.get('concurrency'),
        },
        'comparison_limits': (
            'Development-only measurement. The panel is public-evaluation-derived, had prior full120 '
            'reference exposure, and has six known training/collection exposures; it is not unseen. '
            'Screen responses are not copied into the solver bundle and do not route or stop tasks.'
        ),
        'exposure_limitation': (
            'Task IDs are disjoint from protected random15, confirmation15, and holdout30. '
            'The source is public-evaluation-derived, all 15 had prior public120 reference '
            'exposure, six have known training/collection exposure, and model-weight overlap '
            'remains unknown.'
        ),
    })
    # Keep the runner's operational source identity visible while replacing
    # the stale random15 panel provenance.
    plan['generation_command_owner'] = {
        'module': 'scripts/run_rlm_vision_pair.py',
        'sha256': sha256_file(source_driver),
        'argv_must_match_prepared_bundle': True,
    }
    plan['input_receipt_sha256'] = sha256_file(bundle / 'INPUT_RECEIPT.json')
    plan['empty_baseline_sha256'] = sha256_file(bundle / 'empty_baseline.json')
    return plan


def _build_commands(driver: Any, plan: dict[str, Any], bundle: Path) -> dict[str, Any]:
    remote_bundle = Path(plan['remote_bundle'])
    remote_folder = Path(plan['remote_output']) / 'text'
    argv = driver.generation_command(plan, plan['arms'][0], remote_folder, remote_bundle)
    if '--stop-on-training-pass' not in argv:
        raise PreparationError('prepared ordinary command lost stop-on-training-pass contract')
    if '--rlm-compaction-policy' not in argv:
        raise PreparationError('prepared command lost source compaction policy')
    if '--rlm-vision' in argv:
        raise PreparationError('development solver measurement must be text-only')
    return {
        'schema': 'opencode-task-triage-solver-command-v1',
        'run_id': plan['run_id'],
        'dispatch_status': 'prepared_not_dispatched',
        'matched_pair_role': 'ordinary_rlm_measurement',
        'argv': argv,
        'argv_sha256': canonical_sha(argv),
        'generated_by': 'scripts/prepare_opencode_task_triage_solver_measurement_20260909.py:frozen_driver',
        'seed': plan['seed'],
        'screen_results_ignored_for_solver': True,
        'no_query_outputs': True,
        'solver_budget_seconds': SOLVER_BUDGET_SECONDS,
        'checkpoint_contract': plan['checkpoint_contract'],
        'source_bundle_local': str(bundle),
    }


def prepare(*, source_bundle: Path, panel_root: Path, output_root: Path) -> dict[str, Any]:
    source_bundle = _regular(source_bundle / 'PLAN.json', 'source PLAN').parent
    panel_root = _under_archive(panel_root, 'panel root')
    output_root = _under_archive(output_root, 'output root')
    if output_root.exists():
        raise PreparationError(f'refusing to overwrite prepared root: {output_root}')
    source_plan = read_json(source_bundle / 'PLAN.json', 'source plan')
    if not isinstance(source_plan, dict):
        raise PreparationError('source plan must be an object')
    manifest, exposure, challenges, challenge_sha, panel_sha = _validate_panel(panel_root)
    source_sums = _verify_sums(source_bundle)
    source_sums_sha = source_sums['sums_sha256']
    driver_path = _regular(source_bundle / 'scripts/run_rlm_vision_pair.py', 'source generation driver')
    driver = _load_source_driver(driver_path)
    output_root.mkdir(parents=True)
    arms: list[dict[str, Any]] = []
    for index, seed in enumerate(SEEDS):
        arm_root = output_root / f'seed{seed}'
        bundle = arm_root / 'bundle'
        _copy_tree(source_bundle, bundle)
        # Replace only model-facing input/provenance files and add the
        # telemetry-only admission/publication adapter.  The model prompt,
        # solver policy, and generation driver remain unchanged.
        shutil.copy2(panel_root / 'challenges.json', bundle / 'challenges.json')
        write_json(bundle / 'SOURCE_PANEL_MANIFEST.json', manifest)
        adapter_receipt = _inject_task_clock_adapter(bundle)
        baseline = _empty_baseline(challenges)
        write_json(bundle / 'empty_baseline.json', baseline)
        input_receipt = {
            'schema': 'opencode-task-triage-solver-input-receipt-v1',
            'status': 'prepared_no_solver_dispatch',
            'run_seed': seed,
            'panel': 'development15',
            'dataset_split': 'public_evaluation_reassigned_development',
            'panel_manifest_sha256': panel_sha,
            'exposure_audit_sha256': sha256_file(panel_root / 'EXPOSURE_AUDIT.json'),
            'source_sha256': manifest['source_sha256'],
            'challenge_sha256': challenge_sha,
            'task_ids': list(manifest['task_ids']),
            'task_count': 15,
            'query_count': 20,
            'query_outputs_in_challenges': False,
            'query_solution_file_read': False,
            'query_answers_used_for_selection': False,
            'screen_shadow_run_id': SCREEN_RUN_ID,
            'screen_results_copied_to_solver': False,
            'prior_full120_reference_exposure': True,
            'known_training_or_collection_exposure_count': 6,
            'unseen_claim': False,
            'task_clock_adapter': adapter_receipt,
        }
        write_json(bundle / 'INPUT_RECEIPT.json', input_receipt)
        output_path = output_root / f'seed{seed}'
        plan = _build_plan(
            source_plan=source_plan,
            source_bundle=source_bundle,
            bundle=bundle,
            panel_root=panel_root,
            panel_manifest=manifest,
            exposure=exposure,
            challenges=challenges,
            seed=seed,
            output_root=output_root,
            model_port=8050 + index * 2,
            capture_port=8051 + index * 2,
            adapter_receipt=adapter_receipt,
        )
        commands = _build_commands(driver, plan, bundle)
        plan['generator_argv_sha256'] = commands['argv_sha256']
        plan['input_receipt_sha256'] = sha256_file(bundle / 'INPUT_RECEIPT.json')
        plan['empty_baseline_sha256'] = sha256_file(bundle / 'empty_baseline.json')
        write_json(bundle / 'PLAN.json', plan)
        write_json(bundle / 'COMMANDS.json', commands)
        sums_sha = _recalculate_sums(bundle)
        receipt = {
            'seed': seed,
            'run_id': plan['run_id'],
            'bundle': str(bundle),
            'plan_sha256': sha256_file(bundle / 'PLAN.json'),
            'commands_sha256': sha256_file(bundle / 'COMMANDS.json'),
            'sums_sha256': sums_sha,
            'challenge_sha256': challenge_sha,
            'empty_baseline_sha256': sha256_file(bundle / 'empty_baseline.json'),
            'source_driver_sha256': sha256_file(bundle / 'scripts/run_rlm_vision_pair.py'),
            'task_clock_adapter_sha256': adapter_receipt['sha256'],
            'argv_sha256': commands['argv_sha256'],
            'dispatch_status': 'prepared_not_dispatched',
            'lifecycle_markers_created': [],
            'query_outputs_or_labels_staged': False,
        }
        write_json(arm_root / 'PREPARATION_RECEIPT.json', receipt)
        arms.append(receipt)
    root_receipt = {
        'schema': 'opencode-task-triage-solver-measurement-preparation-v1',
        'status': 'prepared_not_dispatched',
        'execution_dispatched': False,
        'prepared_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'output_root': str(output_root),
        'source_bundle': str(source_bundle),
        'source_bundle_sums_sha256': source_sums_sha,
        'source_bundle_sums_verified': True,
        'source_bundle_file_count': source_sums['file_count'],
        'source_bundle_ignored_unlisted_cache_files': source_sums['ignored_unlisted_cache_files'],
        'panel_root': str(panel_root),
        'panel_manifest_sha256': panel_sha,
        'exposure_audit_sha256': sha256_file(panel_root / 'EXPOSURE_AUDIT.json'),
        'task_count': 15,
        'query_count': 20,
        'seeds': list(SEEDS),
        'solver_budget_seconds': SOLVER_BUDGET_SECONDS,
        'budget_checkpoints': [SOLVER_BUDGET_SECONDS * fraction for fraction in CHECKPOINT_FRACTIONS],
        'screen_shadow_run_id': SCREEN_RUN_ID,
        'screen_results_ignored_for_solver': True,
        'full_denominator_preserved': True,
        'dispatch_ready_for_review': True,
        'runtime_smoke': 'not_run',
        'task_clock_adapter': 'telemetry-only adapter included in each copied bundle; future dispatch must validate its markers before using solve-by-budget curves',
        'natural_completion_distinct_from_budget_cutoff': True,
        'arms': arms,
        'limitation': (
            'This preparation reuses task-terminal output-first checkpoints from the ordinary runner. '
            'A checkpoint at a budget includes only tasks durably published by that task-active horizon; '
            'unfinished tasks remain in the denominator and are right-censored for eventual solvability. '
            'No live solver, model server, queue, or host score was started.'
        ),
    }
    write_json(output_root / 'PREPARATION_RECEIPT.json', root_receipt)
    return root_receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-bundle', type=Path, default=DEFAULT_SOURCE_BUNDLE)
    parser.add_argument('--panel-root', type=Path, default=DEFAULT_PANEL_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    receipt = prepare(
        source_bundle=args.source_bundle,
        panel_root=args.panel_root,
        output_root=args.output_root,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
