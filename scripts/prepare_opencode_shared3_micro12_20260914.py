#!/usr/bin/env python3
"""Freeze a three-arm shared-server public-evaluation mechanism pilot; no dispatch."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path('/home/jcole75/arc2026')
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
RUN_ID = 'opencode_rlm27_public_shared3_micro12_20260914_v1'
SOURCE = ARCHIVE / (SOURCE_ID + '_prepared/bundle')
DEST = ARCHIVE / (RUN_ID + '_prepared/bundle')
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SALT = 'shared3-micro12-public-eval-20260914'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if DEST.exists():
        raise SystemExit(f'Refusing to overwrite {DEST}')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / 'PLAN.json').read_text())
    if source_plan.get('query_labels_deployed') is not False or source_plan.get('task_count') != 30:
        raise ValueError('Unexpected source panel or label boundary')
    challenges = json.loads((SOURCE / 'challenges.json').read_text())
    baseline = json.loads((SOURCE / 'empty_baseline.json').read_text())
    if set(challenges) != set(baseline) or len(challenges) != 30:
        raise ValueError('Source challenge/baseline mismatch')
    selected = set(sorted(challenges, key=lambda task: hashlib.sha256(
        f'{SALT}:{task}'.encode()).hexdigest())[:12])
    subset = {task: challenges[task] for task in challenges if task in selected}
    empty = {task: baseline[task] for task in subset}
    if any(set(query) != {'input'} for task in subset.values() for query in task['test']):
        raise ValueError('Query label in source challenges')
    source_command_path = ROOT / 'eval_out' / SOURCE_ID / 'text/command.json'
    reference = json.loads(source_command_path.read_text())
    if reference.count('--concurrency') != 1 or reference[reference.index('--concurrency') + 1] != '15':
        raise ValueError('Reference concurrency drift')
    if reference[-2:] != ['--rlm-compaction-policy', 'qwen27_nonthinking_matched']:
        raise ValueError('Reference compaction policy drift')
    if '--solver-tool-first' not in reference or '--autonomous-artifact-contract' not in reference:
        raise ValueError('Reference solver policy drift')
    old_root = str(REMOTE_BASE / SOURCE_ID)
    if old_root not in ' '.join(reference):
        raise ValueError('Reference run root missing')
    shutil.copytree(SOURCE, DEST)
    for name in ('run_rlm_vision_pair.py', 'run_rlm_shared_pair.py'):
        shutil.copy2(ROOT / 'scripts' / name, DEST / 'scripts' / name)
    shutil.copy2(ROOT / 'scripts/validate_arc_image_admission.py',
                 DEST / 'scripts/validate_arc_image_admission.py')
    (DEST / 'challenges.json').write_text(json.dumps(subset, separators=(',', ':')) + '\n')
    (DEST / 'empty_baseline.json').write_text(json.dumps(empty, separators=(',', ':')) + '\n')
    run_root = REMOTE_BASE / RUN_ID
    plan = dict(source_plan)
    plan.update({
        'schema': 'opencode-public-shared3-micro12-v1', 'run_id': RUN_ID,
        'experiment': RUN_ID, 'purpose': 'three simultaneous small public-evaluation interface pilots',
        'source_bundle': str(SOURCE), 'source_run_id': SOURCE_ID,
        'remote_bundle': str(run_root / 'bundle'), 'remote_output': str(run_root),
        'predecessor': str(REMOTE_BASE / 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_six_20260914_v1'),
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'container': 'arc-rlm27-shared3-micro12-20260914-v1',
        'model_port': 8050, 'capture_port': None,
        'shared_capture_ports': {'text_reference': 8051, 'text_default_compaction': 8052,
                                 'vision_reference': 8053},
        'arms': [
            {'name': 'text_reference', 'policy': 'rlm', 'vision': False,
             'compaction_policy': 'qwen27_nonthinking_matched'},
            {'name': 'text_default_compaction', 'policy': 'rlm', 'vision': False,
             'compaction_policy': 'default'},
            {'name': 'vision_reference', 'policy': 'rlm', 'vision': True,
             'compaction_policy': 'qwen27_nonthinking_matched'},
        ],
        'concurrency': 5, 'shared_task_slots': 15,
        'shared_budget_seconds': 3600.0,
        'external_budget_seconds': None,
        'matched_public_shared': True,
        'matched_reference_root': old_root,
        'matched_reference_argv': reference,
        'matched_reference_argv_sha256': hashlib.sha256(json.dumps(
            reference, separators=(',', ':')).encode()).hexdigest(),
        'public_eval_single_arm': False, 'public_eval_comparison': False,
        'public_eval_shared_pilot': True, 'budgeted_rlm30': False,
        'single_arm_command_reference': None,
        'task_ids': list(subset), 'task_count': len(subset),
        'query_count': sum(len(task['test']) for task in subset.values()),
        'challenge_sha256': digest(DEST / 'challenges.json'),
        'empty_baseline_sha256': digest(DEST / 'empty_baseline.json'),
        'query_labels_deployed': False, 'query_outputs_on_remote': False,
        'vision_cell_size': 32,
        'max_images': max(2 * len(task['train']) + len(task['test']) for task in subset.values()),
        'run_deadline': None, 'root_task_deadline': None,
        'pilot_label': 'exposed public-evaluation shared3 micro12; not full30 score',
    })
    (DEST / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    from run_rlm_shared_pair import validate_shared_plan, generation_command
    from run_rlm_vision_pair import validate_public_inputs
    validate_shared_plan(plan)
    validate_public_inputs(plan, DEST)
    # The source text bundle originally had no vision admission validator.
    # Import from the frozen bundle itself; the worktree PYTHONPATH must not
    # mask a missing runtime module as it did on the first pre-inference queue.
    isolated = subprocess.run([sys.executable, '-c',
        'import json,pathlib; from run_rlm_vision_pair import validate_public_inputs; '
        'from run_rlm_shared_pair import validate_shared_plan; '
        'b=pathlib.Path(".").resolve(); p=json.loads((b/"PLAN.json").read_text()); '
        'validate_public_inputs(p,b); validate_shared_plan(p)'],
        cwd=DEST, env={'PYTHONPATH': str(DEST / 'scripts')},
        capture_output=True, text=True)
    if isolated.returncode:
        raise ValueError(f'Frozen bundle isolated import/admission failed: {isolated.stderr}')
    commands = [generation_command(plan, arm, run_root / arm['name'], run_root / 'bundle', 'f' * 64)
                for arm in plan['arms']]
    if any(command[command.index('--concurrency') + 1] != '5' for command in commands):
        raise ValueError('Shared concurrency mismatch')
    if any(command.count('--shared-slot-pool') != 1 for command in commands):
        raise ValueError('Shared pool missing')
    if any('--generic-arc-dsl-source' in command or '--allowed-task-ids' in command for command in commands):
        raise ValueError('Unexpected previous-pilot flags')
    files = sorted(p for p in DEST.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    manifest = ''.join(f'{digest(path)}  {path.relative_to(DEST)}\n' for path in files)
    (DEST / 'SHA256SUMS').write_text(manifest)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=DEST, check=True)
    receipt = {'schema': 'opencode-public-shared3-micro12-preparation-v1', 'run_id': RUN_ID,
               'status': 'prepared_not_dispatched', 'task_ids': list(subset),
               'query_count': plan['query_count'], 'source_run_id': SOURCE_ID,
               'source_manifest_sha256': digest(SOURCE / 'SHA256SUMS'),
               'manifest_sha256': digest(DEST / 'SHA256SUMS'),
               'reference_command_sha256': plan['matched_reference_argv_sha256'],
               'query_labels_deployed': False, 'arms': [a['name'] for a in plan['arms']],
               'per_arm_concurrency': 5, 'global_slots': 15,
               'global_budget_seconds': 3600.0}
    target = ROOT / 'docs/experiments/opencode_public_shared3_micro12_preparation_20260914.json'
    target.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
