#!/usr/bin/env python3
"""Compare frozen adapter controls using actual serving and attempt evidence.

Consumes host-scored results; never loads solution grids or modifies a run.
One paired seed is diagnostic, and this report never authorizes training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def attempt_summary(payload, task_ids, started, budget):
    attempts = (payload.get('metadata') or {}).get('outer_airv_attempts') or []
    by_task = {task_id: {'attempts': 0, 'verified_attempts': 0} for task_id in task_ids}
    stages = {}
    late = 0
    for attempt in attempts:
        task_id = attempt['task_id']
        if task_id not in by_task:
            raise ValueError('attempt outside frozen panel')
        by_task[task_id]['attempts'] += 1
        by_task[task_id]['verified_attempts'] += attempt.get('training_verified') is True
        finished = attempt.get('finished_unix')
        late += finished is not None and float(finished) > started + budget
        records = attempt.get('raw_records') or []
        if not records:
            continue
        # A task-level solver and its usage are repeated for multiple query rows.
        # Refuse an ambiguous representation rather than double-counting tokens.
        first = records[0].get('stages') or []
        if any((record.get('stages') or []) != first for record in records[1:]):
            raise ValueError('query rows disagree on task-level stage evidence')
        for stage in first:
            model = stage.get('model_result') or {}
            if not model.get('model_id'):
                continue  # includes the explicitly skipped repair stage
            name = stage['name']
            row = stages.setdefault(name, {'calls': 0, 'reported_tokens': 0,
                                           'usage_known_calls': 0, 'model_ids': set(),
                                           'length_capped_calls': 0})
            row['calls'] += 1
            row['model_ids'].add(model['model_id'])
            row['length_capped_calls'] += model.get('finish_reason') == 'length'
            usage = model.get('usage') or {}
            inp = usage.get('input_tokens', usage.get('prompt_tokens'))
            out = usage.get('output_tokens', usage.get('completion_tokens'))
            if inp is not None and out is not None:
                row['usage_known_calls'] += 1
                row['reported_tokens'] += inp + out
    for row in stages.values():
        row['model_ids'] = sorted(row['model_ids'])
    return {'attempts': len(attempts),
            'distinct_tasks_attempted': sum(row['attempts'] > 0 for row in by_task.values()),
            'verified_attempts': sum(row['verified_attempts'] for row in by_task.values()),
            'distinct_tasks_verified': sum(row['verified_attempts'] > 0 for row in by_task.values()),
            'attempts_finished_after_nominal_budget': late,
            'selected_query_records': len(payload.get('records') or []),
            'stages': stages, 'by_task': by_task}


def server_signature(inspect):
    if len(inspect) != 1:
        raise ValueError('expected one model container')
    container = inspect[0]
    config = container['Config']
    host = container['HostConfig']
    # Ignore container names/labels/timestamps, not the actual image or GPU setup.
    return {'image_id': container['Image'], 'command': config['Cmd'],
            'environment': sorted(config.get('Env') or []),
            'mounts': sorted(host.get('Binds') or []),
            'network': host.get('NetworkMode'), 'ipc': host.get('IpcMode'),
            'devices': host.get('DeviceRequests')}


def load_arm(label, result_path, archive):
    result_path, archive = Path(result_path), Path(archive)
    result = read(result_path)
    if not (archive / 'RESULT.json').is_file() or sha(archive / 'RESULT.json') != sha(result_path):
        raise ValueError('scored result differs from immutable archive copy')
    if result.get('status') != 'frozen_scored' or len(result.get('arms') or []) != 1:
        raise ValueError('expected one frozen, host-scored arm')
    if (result.get('scored_host_side_after_all_arms_frozen') is not True
            or result.get('evaluation_query_answers_used') is not False
            or result.get('original_evaluation_queries_present') is not False):
        raise ValueError('missing support-fold scoring contract')
    arm = result['arms'][0]
    root = archive / arm['name']
    if not (archive / 'ALL_ARMS_FROZEN').is_file():
        raise ValueError('archive is not frozen')
    files = {p.name: p for p in [root / 'GENERATION_FROZEN', root / 'ALL_ARMS_FROZEN',
             root / 'pilot/records.json', root / 'pilot/submission.json',
             root / 'EXECUTION_SETTINGS.json', root / 'MODEL_CONFIG_SHA256SUM',
             root / 'ADAPTER_SHA256SUMS', root / 'TRAINING_COMPLETE.json']}
    for name, path in files.items():
        if not path.is_file() or sha(path) != arm['sha256'].get(name):
            raise ValueError(f'frozen evidence hash mismatch: {name}')
    scores = {row['task_id']: row for row in arm['tasks']}
    if not scores or len(scores) != len(arm['tasks']):
        raise ValueError('duplicate or empty score panel')
    if arm['elapsed_seconds'] <= 0 or any(
            not 0 <= row['top1_points'] <= row['top2_points'] <= 1 for row in scores.values()):
        raise ValueError('invalid score or elapsed time')
    for top in ('top1', 'top2'):
        if abs(sum(row[f'{top}_points'] for row in scores.values())
               - arm[f'official_equivalent_{top}_points']) > 1e-8:
            raise ValueError('task score sum differs from result total')
    settings = read(files['EXECUTION_SETTINGS.json'])
    started = float((root / 'GLOBAL_STARTED_UNIX').read_text())
    summary = attempt_summary(read(files['records.json']), scores, started,
                              settings['startup_inclusive_budget_seconds'])
    expected_routes = {
        'pseudocode_prepass': settings.get('pseudocode_model', settings.get('model')),
        'pseudocode_code_seed': settings.get('pseudocode_code_seed_model', settings.get('model')),
    }
    observed_routes = {}
    for stage, expected in expected_routes.items():
        observed = summary['stages'].get(stage, {}).get('model_ids', [])
        if observed and observed != [expected]:
            raise ValueError(f'actual model routing differs from receipt: {stage}')
        observed_routes[stage] = {'expected_model': expected, 'observed_models': observed,
                                  'verified_on_recorded_calls': bool(observed)}
    inspect_path = root / 'container_inspect.json'
    return {'label': label, 'result_path': str(result_path), 'result_sha256': sha(result_path),
            'panel_sha256': result['panel_manifest_sha256'],
            'solutions_sha256': result['solutions_sha256'],
            'model_config_sha256': sha(files['MODEL_CONFIG_SHA256SUM']),
            'adapter_sha256': sha(files['ADAPTER_SHA256SUMS']),
            'container_inspect_sha256': sha(inspect_path),
            'server': server_signature(read(inspect_path)), 'settings': settings,
            'elapsed_seconds': arm['elapsed_seconds'],
            'top1_points': arm['official_equivalent_top1_points'],
            'top2_points': arm['official_equivalent_top2_points'],
            'task_scores': scores, 'attempt_summary': summary,
            'model_routing': observed_routes}


def compare(control, candidates):
    comparisons = []
    stable_keys = ('decoding_mode', 'concurrency', 'airv_mode', 'policy',
                   'startup_inclusive_budget_seconds', 'sampling_seed_offset',
                   'persistent_vllm_compile_cache', 'query_outputs_available_to_model')
    for candidate in candidates:
        for key in ('panel_sha256', 'solutions_sha256', 'model_config_sha256',
                    'adapter_sha256', 'server'):
            if control[key] != candidate[key]:
                raise ValueError(f'unmatched {key}: {candidate["label"]}')
        if set(control['task_scores']) != set(candidate['task_scores']):
            raise ValueError('different task panels')
        for key in stable_keys:
            if key not in control['settings'] or control['settings'][key] != candidate['settings'].get(key):
                raise ValueError(f'unmatched runtime setting {key}')
        pairs = []
        for task_id, base in control['task_scores'].items():
            other = candidate['task_scores'][task_id]
            pairs.append({'task_id': task_id, 'base_top2_points': base['top2_points'],
                          'candidate_top2_points': other['top2_points'],
                          'top2_delta': other['top2_points'] - base['top2_points'],
                          'base_attempts': control['attempt_summary']['by_task'][task_id],
                          'candidate_attempts': candidate['attempt_summary']['by_task'][task_id]})
        comparisons.append({'candidate': candidate['label'], 'matched_serving_evidence': True,
                            'top2_delta': candidate['top2_points'] - control['top2_points'],
                            'elapsed_ratio': candidate['elapsed_seconds'] / control['elapsed_seconds'],
                            'paired_tasks': pairs})
    return {'schema': 'opencode-stagealigned-matched-control-comparison-v1',
            'status': 'frozen_diagnostic', 'automatic_promotion_authorized': False,
            'interpretation': 'One paired seed on development support folds; requires replication. '
                              'Selected query records are not task-attempt counts. '
                              'Reported tokens exclude unreported cancelled work.',
            'control': control, 'candidates': candidates, 'comparisons': comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-result', type=Path, required=True)
    parser.add_argument('--control-archive', type=Path, required=True)
    parser.add_argument('--candidate', nargs=3, action='append', required=True,
                        metavar=('LABEL', 'RESULT', 'ARCHIVE'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('refusing to overwrite a frozen comparison')
    control = load_arm('base', args.control_result, args.control_archive)
    result = compare(control, [load_arm(*candidate) for candidate in args.candidate])
    with args.output.open('x') as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'output': str(args.output), 'comparisons': [
        {key: row[key] for key in ('candidate', 'top2_delta', 'elapsed_ratio')}
        for row in result['comparisons']]}))


if __name__ == '__main__':
    main()
