#!/usr/bin/env python3
"""Prepare the seed-20260909 paired repeat of the frozen watchdog arm.

This copies the already frozen watchdog bundle and changes only the explicit
sampling policy seed plus run identity/path and predecessor metadata. It never
changes the runtime source files, panel inputs, or dispatch state.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

RUNS = Path('/media/jcole75/8T/arc2026-runs')
SOURCE_RUN = 'opencode_rlm27_rescue_mutation_watchdog_halfbudget_random15_20260910'
SOURCE_ROOT = RUNS / f'{SOURCE_RUN}_prepared'
SOURCE_BUNDLE = SOURCE_ROOT / 'bundle'
RUN_ID = 'opencode_rlm27_rescue_mutation_watchdog_halfbudget_seed09_random15_20260910'
OUTPUT_ROOT = RUNS / f'{RUN_ID}_prepared'
BUNDLE = OUTPUT_ROOT / 'bundle'
CONTAINER = 'arc-rlm27-rescue-mutation-watchdog-seed09-20260910'
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
REMOTE_OUTPUT = f'{REMOTE_ROOT}/{RUN_ID}'
REMOTE_BUNDLE = f'{REMOTE_OUTPUT}/bundle'
SEED = 20260909
PANEL_SHA = 'd4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0'
PREDECESSOR = f'{REMOTE_ROOT}/opencode_rlm27_first_candidate_thinking_repair_halfbudget_seed09_random15_20260910'
CONTROL = 'opencode_rlm27_nowrite6_resume_halfbudget_seed09_random15_20260910'
POLICY_PATH = 'scripts/opencode_matched_eval_policy.py'


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fsha(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def writej(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def readj(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def rewrite_manifest(bundle: Path) -> str:
    rows = []
    for path in sorted(bundle.rglob('*')):
        if not path.is_file() or path.name == 'SHA256SUMS':
            continue
        if path.is_symlink() or '__pycache__' in path.parts or path.suffix == '.pyc':
            raise RuntimeError(f'unsafe copied bundle member: {path}')
        rows.append(f'{fsha(path)}  {path.relative_to(bundle).as_posix()}')
    raw = ('\n'.join(rows) + '\n').encode()
    (bundle / 'SHA256SUMS').write_bytes(raw)
    return sha_bytes(raw)


def verify_manifest(bundle: Path) -> None:
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)


def replace_identity(value: Any) -> Any:
    if isinstance(value, str):
        return (
            value.replace(SOURCE_RUN, RUN_ID)
            .replace('arc-rlm27-rescue-mutation-watchdog-halfbudget-20260910', CONTAINER)
            .replace(str(SOURCE_ROOT), str(OUTPUT_ROOT))
        )
    if isinstance(value, list):
        return [replace_identity(item) for item in value]
    if isinstance(value, dict):
        return {key: replace_identity(item) for key, item in value.items()}
    return value


def patch_policy_seed(path: Path) -> dict[str, str]:
    original = path.read_text(encoding='utf-8')
    anchor = '_PUBLIC_SEED = 20260910'
    if original.count(anchor) != 1:
        raise RuntimeError(f'policy seed anchor count={original.count(anchor)}')
    updated = original.replace(anchor, '_PUBLIC_SEED = 20260909', 1)
    path.write_text(updated, encoding='utf-8')
    return {
        'path': POLICY_PATH,
        'before_sha256': hashlib.sha256(original.encode()).hexdigest(),
        'after_sha256': fsha(path),
        'seed_before': 20260910,
        'seed_after': 20260909,
    }


def main() -> None:
    if not SOURCE_BUNDLE.is_dir() or SOURCE_BUNDLE.is_symlink():
        raise RuntimeError(f'missing frozen watchdog bundle: {SOURCE_BUNDLE}')
    if OUTPUT_ROOT.exists():
        raise RuntimeError(f'refusing to overwrite: {OUTPUT_ROOT}')
    source_manifest = fsha(SOURCE_BUNDLE / 'SHA256SUMS')
    source_inputs = {
        name: fsha(SOURCE_BUNDLE / name)
        for name in ('challenges.json', 'empty_baseline.json', 'SOURCE_PANEL_MANIFEST.json', 'INPUT_RECEIPT.json')
    }
    if source_inputs['challenges.json'] != PANEL_SHA:
        raise RuntimeError('source panel hash mismatch')

    OUTPUT_ROOT.mkdir(parents=True)
    shutil.copytree(SOURCE_BUNDLE, BUNDLE, symlinks=False, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('PLAN.json', 'COMMANDS.json', 'SERVER_COMMAND.json', 'BUDGET_POLICY.json'):
        writej(BUNDLE / name, replace_identity(readj(BUNDLE / name)))

    plan = readj(BUNDLE / 'PLAN.json')
    plan.update({
        'run_id': RUN_ID,
        'experiment': RUN_ID,
        'container': CONTAINER,
        'seed': SEED,
        'remote_output': REMOTE_OUTPUT,
        'remote_bundle': REMOTE_BUNDLE,
        'prepared_artifact_root': str(OUTPUT_ROOT),
        'matched_control_run_id': CONTROL,
        'matched_treatment_run_id': RUN_ID,
        'predecessor': PREDECESSOR,
        'predecessor_summary_path': PREDECESSOR + '/TERMINAL',
        'predecessor_assignment': 'seed09 paired repeat of the frozen mutation-watchdog arm; runtime source and fixed panel are unchanged',
        'predecessor_assignment_note': 'Only the explicit generation sampling seed and run identity/path differ from the frozen watchdog arm.',
        'dispatch_status': 'prepared_not_dispatched',
        'status_at_freeze': 'prepared_not_dispatched',
        'query_labels_deployed': False,
        'query_solution_file_read': False,
        'official_score_claimed': False,
        'source_run_id': plan.get('source_run_id'),
        'seed_policy_change': {
            'source_seed': 20260910,
            'treatment_seed': SEED,
            'scope': 'generation-request sampling seed only',
            'runtime_source_changed': False,
            'panel_inputs_changed': False,
        },
    })
    contract = dict(plan.get('predecessor_contract') or {})
    contract.update({
        'path': PREDECESSOR,
        'summary_path': PREDECESSOR + '/TERMINAL',
        'success_marker': 'TERMINAL',
        'terminal_marker': 'TERMINAL',
    })
    plan['predecessor_contract'] = contract
    sampling = dict(plan.get('sampling_seed_transport') or {})
    sampling['plan_seed'] = SEED
    plan['sampling_seed_transport'] = sampling
    writej(BUNDLE / 'PLAN.json', plan)

    commands = readj(BUNDLE / 'COMMANDS.json')
    commands.update({
        'run_id': RUN_ID,
        'seed': SEED,
        'predecessor': PREDECESSOR,
        'remote_output': REMOTE_OUTPUT,
        'remote_bundle': REMOTE_BUNDLE,
        'dispatch_status': 'prepared_not_dispatched',
        'sampling_seed': SEED,
    })
    writej(BUNDLE / 'COMMANDS.json', commands)

    budget = readj(BUNDLE / 'BUDGET_POLICY.json')
    budget.update({'run_id': RUN_ID, 'seed': SEED})
    writej(BUNDLE / 'BUDGET_POLICY.json', budget)

    server = readj(BUNDLE / 'SERVER_COMMAND.json')
    server.update({
        'run_id': RUN_ID,
        'seed': SEED,
        'container': CONTAINER,
        'predecessor': PREDECESSOR,
        'remote_output': REMOTE_OUTPUT,
        'remote_bundle': REMOTE_BUNDLE,
        'prepared_not_dispatched': True,
        'gpu_action': False,
        'queue_action': False,
    })
    writej(BUNDLE / 'SERVER_COMMAND.json', server)

    for name, expected in source_inputs.items():
        if fsha(BUNDLE / name) != expected:
            raise RuntimeError(f'input changed: {name}')
    runtime_files = sorted(p.relative_to(SOURCE_BUNDLE).as_posix() for p in SOURCE_BUNDLE.rglob('*.py'))
    for rel in runtime_files:
        if fsha(BUNDLE / rel) != fsha(SOURCE_BUNDLE / rel):
            raise RuntimeError(f'runtime source changed: {rel}')
    manifest_sha = rewrite_manifest(BUNDLE)
    verify_manifest(BUNDLE)

    validate = [sys.executable, str(BUNDLE / 'scripts/run_rlm_halfbudget_controller.py'), '--bundle', str(BUNDLE)]
    validation = subprocess.run(validate, check=True, capture_output=True, text=True)
    (OUTPUT_ROOT / 'CONTROLLER_VALIDATION.json').write_text(validation.stdout or '{}\n', encoding='utf-8')
    behavior_source = SOURCE_ROOT / 'MUTATION_WATCHDOG_BEHAVIOR_TEST.jsonl'
    if behavior_source.is_file():
        shutil.copy2(behavior_source, OUTPUT_ROOT / 'MUTATION_WATCHDOG_BEHAVIOR_TEST.jsonl')
    wire_source = SOURCE_ROOT / 'WIRE_PHASE_COUNTS_AND_RATIONALE.json'
    if wire_source.is_file():
        shutil.copy2(wire_source, OUTPUT_ROOT / 'WIRE_PHASE_COUNTS_AND_RATIONALE.json')

    receipt = {
        'schema': 'opencode-rlm27-rescue-mutation-watchdog-seed09-preparation-v1',
        'status': 'prepared_not_dispatched',
        'run_id': RUN_ID,
        'source_run_id': SOURCE_RUN,
        'source_control_manifest_sha256': source_manifest,
        'bundle': str(BUNDLE),
        'remote_bundle': REMOTE_BUNDLE,
        'remote_output': REMOTE_OUTPUT,
        'predecessor': PREDECESSOR,
        'matched_control_run_id': CONTROL,
        'seed': SEED,
        'source_seed': 20260910,
        'panel_sha256': PANEL_SHA,
        'task_count': plan.get('task_count'),
        'query_count': plan.get('query_count'),
        'concurrency': plan.get('concurrency'),
        'initial_max_unmodified_solver_steps': plan.get('max_unmodified_solver_steps'),
        'watchdog_steps': plan.get('no_write_rescue_mutation_watchdog_steps'),
        'watchdog_max_agent_steps': plan.get('no_write_rescue_mutation_watchdog_max_agent_steps'),
        'global_budget_seconds': plan.get('external_budget_seconds'),
        'full_output_limit': plan.get('root_output_limit'),
        'runtime_sources_unchanged': True,
        'panel_inputs_unchanged': True,
        'plan_sha256': fsha(BUNDLE / 'PLAN.json'),
        'bundle_manifest_sha256': manifest_sha,
        'bundle_manifest_file_count': len((BUNDLE / 'SHA256SUMS').read_text().splitlines()),
        'controller_validation': 'passed',
        'query_labels_deployed': False,
        'query_outputs_read': False,
        'inference_executed': False,
        'remote_action': False,
        'queue_action': False,
        'gpu_action': False,
    }
    writej(OUTPUT_ROOT / 'PREPARATION_RECEIPT.json', receipt)
    (OUTPUT_ROOT / 'PREPARATION_NOTES.md').write_text(
        'Prepared only; no remote, GPU, queue, service, or inference action.\\n'
        'This is a seed-20260909 paired repeat copied from the frozen watchdog bundle.\\n'
        'Only the explicit generation-request sampling seed and run identity/path changed; runtime Python sources and panel inputs are byte-identical.\\n'
        'The original six-step trigger, two-step phase-wide watchdog, literal replay boundary, same-session ordinary continuation, full output, and global budget are preserved.\\n',
        encoding='utf-8',
    )
    print(json.dumps(receipt, sort_keys=True))


if __name__ == '__main__':
    main()
