#!/usr/bin/env python3
"""Collect the sealed public30 native-continuation comparison and wire check."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs/experiments'
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
RUNS = {
    'control': 'opencode_rlm27_ctx65k_n30_c15_native_continue_control_20260914_v1',
    'treatment': 'opencode_rlm27_ctx65k_n30_c15_native_continue_treatment_20260914_v1',
}
HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
AUDITOR = ROOT / 'scripts/audit_opencode_native_continue_wire_20260914.py'
REMOTE_AUDITOR = '/tmp/audit_opencode_native_continue_wire_20260914.py'
STORAGE_AUDITOR = ROOT / 'scripts/audit_opencode_native_continuation_storage_20260914.py'
REMOTE_STORAGE_AUDITOR = '/tmp/audit_opencode_native_continuation_storage_20260914.py'
OUTPUT = DOCS / 'opencode_native_continue_pair_terminal_20260914.json'


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote(*argv: str, timeout: int = 40) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True,
                                   timeout=timeout).strip()


def remote_file(path: str) -> bool:
    return subprocess.run([*SSH, shlex.join(['test', '-f', path])],
                          capture_output=True, timeout=20).returncode == 0


def check_remote_seal(role: str, run_id: str) -> None:
    unit = f'arc-c15-native-continue-{role}-20260914-v1.service'
    state = remote('systemctl', '--user', 'show', unit, '-p', 'ActiveState', '--value')
    if state != 'inactive':
        raise RuntimeError(f'{role} service not inactive: {state}')
    run = f'{REMOTE_ROOT}/{run_id}'
    if not remote_file(f'{run}/TERMINAL'):
        raise RuntimeError(f'{role} terminal marker missing')
    budget = json.loads(remote('cat', f'{run}/BUDGET_RESULT.json'))
    if (budget.get('run_id') != run_id or not budget.get('terminal_marker_observed')
            or budget.get('status') not in {'budget_censored', 'natural_complete'}):
        raise RuntimeError(f'{role} invalid budget result')


def summarize(role: str, run_id: str, prep: dict) -> tuple[dict, dict]:
    run = ROOT / 'eval_out' / run_id
    bundle = ARCHIVE / f'{run_id}_prepared/bundle'
    plan, budget, score = (load(bundle / 'PLAN.json'),
                           load(run / 'BUDGET_RESULT.json'),
                           load(run / 'HOST_SCORE.json'))
    records_path = run / 'text/pilot/records.json'
    submission_path = run / 'text/pilot/submission.json'
    records, submission = load(records_path), load(submission_path)
    argv = prep[f'{role}_generation_argv']
    if (plan['run_id'] != run_id or plan['challenge_sha256'] != sha(bundle / 'challenges.json')
            or plan['task_count'] != 30 or plan['query_count'] != 43
            or plan['concurrency'] != 15 or plan['seed'] != 20260910
            or plan['task_order_seed'] != 20260912
            or plan['query_labels_deployed'] is not False
            or plan['inline_training_feedback'] is not False
            or plan['native_compaction_continue'] is not (role == 'treatment')
            or argv.count('--native-compaction-continue') != int(role == 'treatment')
            or budget['run_id'] != run_id or not budget['terminal_marker_observed']
            or budget['status'] not in {'budget_censored', 'natural_complete'}
            or score['run_id'] != run_id or score['query_count'] != 43
            or score['task_count'] != 30):
        raise ValueError(f'{role} frozen plan or terminal result changed')
    before = budget['pre_stop_snapshot']['files']
    after = budget['post_stop_snapshot']['files']
    for name, path in [('records.json', records_path), ('submission.json', submission_path)]:
        if (not before[name]['sha256'] or before[name]['sha256'] != after[name]['sha256']
                or sha(path) != after[name]['sha256']):
            raise ValueError(f'{role} unstable terminal {name}')
    canonical = hashlib.sha256(json.dumps(
        submission, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (score['submission_sha256'] != canonical
            or records['metadata']['last_checkpoint_submission_sha256'] != canonical):
        raise ValueError(f'{role} scored different submission')
    compactions = set()
    plugin_enabled = set()
    task_token_usage = {}
    for record in records['records']:
        task_id = record['task_id']
        tokens = {'input_tokens': 0, 'output_tokens': 0,
                  'reasoning_tokens': 0, 'steps': 0,
                  'stage_count': 0, 'stages_with_usage': 0}
        for stage in record.get('stages') or []:
            tokens['stage_count'] += 1
            model = stage.get('model_result') or {}
            usage = model.get('usage') or {}
            if usage:
                if model.get('usage_accounting', {}).get('scope') != 'completed_steps_only':
                    raise ValueError(f'{role} unknown usage scope for {task_id}')
                if usage.get('total_tokens') != (int(usage.get('input_tokens') or 0)
                                                + int(usage.get('output_tokens') or 0)):
                    raise ValueError(f'{role} inconsistent total_tokens for {task_id}')
                tokens['stages_with_usage'] += 1
                for field in ('input_tokens', 'output_tokens', 'reasoning_tokens', 'steps'):
                    tokens[field] += int(usage.get(field) or 0)
            if 'native_compaction_continue_plugin_enabled' in model:
                plugin_enabled.add(bool(model['native_compaction_continue_plugin_enabled']))
            events = model.get('native_compaction_continue_events') or {}
            if not isinstance(events, dict):
                continue
            for part_id in events.get('distinct_part_ids') or []:
                compactions.add((record['task_id'], stage.get('name'), part_id))
        if task_id in task_token_usage and task_token_usage[task_id] != tokens:
            raise ValueError(f'{role} inconsistent duplicate task usage for {task_id}')
        task_token_usage[task_id] = tokens
    if plugin_enabled - {role == 'treatment'}:
        raise ValueError(f'{role} persisted plugin state differs')
    curve_path = run / 'score_curve.jsonl'
    curve = [json.loads(line) for line in curve_path.read_text().splitlines() if line]
    seconds = float(budget['actual_elapsed_seconds'])
    result = {
        'run_id': run_id, 'top1_hits': score['top1_hits'],
        'top2_hits': score['top2_hits'], 'query_count': score['query_count'],
        'returned_tasks': sum(bool(row['complete']) for row in score['task_rows']),
        'fully_solved_top2_tasks': sum(row['complete'] and row['top2_hits'] == row['query_count']
                                      for row in score['task_rows']),
        'charged_seconds': seconds,
        'top2_outputs_per_charged_hour': score['top2_hits'] * 3600 / seconds,
        'recorded_distinct_compaction_part_ids_in_returned_groups': len(compactions),
        'plugin_enabled_values_in_returned_stages': sorted(plugin_enabled),
        'completed_step_token_scope': 'returned_task_groups_only; interrupted turns excluded',
        'completed_step_token_totals': {
            field: sum(row[field] for row in task_token_usage.values())
            for field in ('input_tokens', 'output_tokens', 'reasoning_tokens', 'steps')
        },
        'completed_step_tokens_by_task': task_token_usage,
        'score_curve': curve,
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'budget_sha256': sha(run / 'BUDGET_RESULT.json'),
        'score_sha256': sha(run / 'HOST_SCORE.json'),
        'records_sha256': sha(records_path),
        'submission_sha256': sha(submission_path),
        'score_curve_sha256': sha(curve_path),
    }
    return result, {row['task_id']: row for row in score['task_rows']}


def main() -> None:
    # Check both live units first: no capture archive is inspected during inference.
    for role, run_id in RUNS.items():
        check_remote_seal(role, run_id)
    prep = load(DOCS / 'opencode_native_continue_pair_preparation_20260914.json')
    if (prep['status'] != 'prepared_not_dispatched_or_scored'
            or prep['query_labels_deployed'] is not False
            or prep['only_generation_flag_difference'] != '--native-compaction-continue'):
        raise ValueError('preparation receipt changed')
    if (not remote_file(REMOTE_AUDITOR)
            or remote('sha256sum', REMOTE_AUDITOR).split()[0] != sha(AUDITOR)):
        subprocess.run(['scp', '-q', '-i', KEY, '-o', 'BatchMode=yes',
                        '-o', 'ConnectTimeout=8', str(AUDITOR),
                        f'{HOST}:{REMOTE_AUDITOR}'], check=True, timeout=60)
    if remote('sha256sum', REMOTE_AUDITOR).split()[0] != sha(AUDITOR):
        raise RuntimeError('remote native wire auditor differs from local source')
    wire = {}
    remote_wire_paths = {}
    for role, run_id in RUNS.items():
        remote_output = f'/tmp/opencode_native_continue_wire_{role}_20260914.json'
        capture = f'{REMOTE_ROOT}/{run_id}/text/http_capture'
        bundle = f'{REMOTE_ROOT}/{run_id}/bundle'
        remote('env', f'PYTHONPATH={bundle}',
               '/lambda/nfs/east-3/arc2026-drm/venv/bin/python', REMOTE_AUDITOR,
               capture, '--output', remote_output, timeout=600)
        local_output = DOCS / f'opencode_native_continue_wire_{role}_20260914.json'
        subprocess.run(['scp', '-q', '-i', KEY, '-o', 'BatchMode=yes',
                        '-o', 'ConnectTimeout=8', f'{HOST}:{remote_output}',
                        str(local_output)], check=True, timeout=60)
        wire[role] = load(local_output)
        remote_wire_paths[role] = remote_output
        if wire[role]['schema'] != 'opencode-native-continuation-wire-audit-v1':
            raise ValueError(f'{role} wire audit schema changed')
    if (not remote_file(REMOTE_STORAGE_AUDITOR)
            or remote('sha256sum', REMOTE_STORAGE_AUDITOR).split()[0] != sha(STORAGE_AUDITOR)):
        subprocess.run(['scp', '-q', '-i', KEY, '-o', 'BatchMode=yes',
                        '-o', 'ConnectTimeout=8', str(STORAGE_AUDITOR),
                        f'{HOST}:{REMOTE_STORAGE_AUDITOR}'], check=True, timeout=60)
    if remote('sha256sum', REMOTE_STORAGE_AUDITOR).split()[0] != sha(STORAGE_AUDITOR):
        raise RuntimeError('remote storage/wire auditor differs from local source')
    storage_summary = {}
    try:
        remote_storage_output = '/tmp/opencode_native_continue_storage_treatment_20260914.json'
        remote('env', f'PYTHONPATH={REMOTE_ROOT}/{RUNS["treatment"]}/bundle',
               '/lambda/nfs/east-3/arc2026-drm/venv/bin/python', '-B',
               REMOTE_STORAGE_AUDITOR, f'{REMOTE_ROOT}/{RUNS["treatment"]}',
               remote_wire_paths['treatment'], '--output', remote_storage_output,
               timeout=600)
        local_storage_output = DOCS / 'opencode_native_continue_storage_treatment_20260914.json'
        subprocess.run(['scp', '-q', '-i', KEY, '-o', 'BatchMode=yes',
                        '-o', 'ConnectTimeout=8', f'{HOST}:{remote_storage_output}',
                        str(local_storage_output)], check=True, timeout=60)
        storage_summary = load(local_storage_output)
        if storage_summary.get('schema') != 'opencode-native-continuation-storage-wire-link-v1':
            raise ValueError('storage/wire audit schema changed')
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as exc:
        storage_summary = {'error': f'{type(exc).__name__}: {exc}'}
    control, base_rows = summarize('control', RUNS['control'], prep)
    treatment, treated_rows = summarize('treatment', RUNS['treatment'], prep)
    if wire['control']['first_exposures_by_text'].get('arc_replacement', 0) != 0:
        raise ValueError('control unexpectedly forwarded ARC continuation')
    exact_replacements = wire['treatment']['first_exact_exposures_by_text'].get('arc_replacement', 0)
    exact_defaults_in_treatment = wire['treatment']['first_exact_exposures_by_text'].get('default', 0)
    real_hook_exposure = exact_replacements > 0 and exact_defaults_in_treatment == 0
    persisted_link_seen = (storage_summary.get('unambiguous_link_count', 0) > 0
                           and not storage_summary.get('errors'))
    deltas = []
    for task_id, base in base_rows.items():
        other = treated_rows[task_id]
        if base['top2_hits'] != other['top2_hits'] or base['complete'] != other['complete']:
            deltas.append({
                'task_id': task_id,
                'control_top2_hits': base['top2_hits'],
                'treatment_top2_hits': other['top2_hits'],
                'control_returned': base['complete'],
                'treatment_returned': other['complete'],
            })
    largest = max((row['treatment_top2_hits'] - row['control_top2_hits']
                   for row in deltas), default=0)
    result = {
        'schema': 'opencode-native-continuation-pair-terminal-v1',
        'status': 'single_exposed_diagnostic_pair_not_promotion',
        'panel_sha256': load(ARCHIVE / f'{RUNS["control"]}_prepared/bundle/PLAN.json')['challenge_sha256'],
        'control': control, 'treatment': treatment,
        'wire': {role: {key: value for key, value in audit.items()
                        if key in ('request_count', 'completed_200_by_text',
                                   'completed_200_exact_by_text',
                                   'first_exposures_by_text', 'first_exact_exposures_by_text',
                                   'incomplete_capture_folders')}
                 for role, audit in wire.items()},
        'real_exact_replacement_exposure_seen': real_hook_exposure,
        'unambiguous_persisted_part_to_wire_link_seen': persisted_link_seen,
        'storage_wire_link_summary': {
            key: value for key, value in storage_summary.items()
            if key in ('scratch_dirs_inspected', 'journal_entries_with_persisted_parts',
                       'exact_completed_replacements', 'unambiguous_link_count',
                       'errors', 'error')
        },
        'mechanism_gate_note': (
            'Exact replacement reached a completed 200 model request; compare native part/journal '
            'identity and downstream artifact before mechanism attribution.' if real_hook_exposure else
            'No unambiguous exact replacement exposure in completed 200 requests, or an exact default '
            'also remained in treatment. Score difference cannot be attributed to the hook.'),
        'paired_top2_hit_delta': treatment['top2_hits'] - control['top2_hits'],
        'paired_top2_rate_delta_per_hour': (treatment['top2_outputs_per_charged_hour']
                                           - control['top2_outputs_per_charged_hour']),
        'largest_positive_task_delta': largest,
        'delta_after_removing_largest_positive_task': (
            treatment['top2_hits'] - control['top2_hits'] - largest),
        'task_deltas': deltas,
        'limit': ('One exposed pair is a screen, not replication or unexposed confirmation. '
                  'Wire replacement presence does not prove beneficial post-compaction action. '
                  'Provider token totals require separate verified usage evidence.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
