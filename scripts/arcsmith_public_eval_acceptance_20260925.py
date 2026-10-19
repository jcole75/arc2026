"""Label-isolated public-evaluation acceptance for the repaired ensemble."""
import json
import os
from pathlib import Path
import time


PUBLIC_TASK_IDS = ['0934a4d8', '36a08778', '981571dc', 'aa4ec2a5']
PUBLIC_PRIMARY_IDS = PUBLIC_TASK_IDS[:3]


def hidden_rerun():
    return os.getenv('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower() not in {
        '', '0', 'false', 'no', 'off'
    }


def prepare_inline_acceptance(kind, working=Path('/kaggle/working'), roots=None):
    started = time.time()
    if hidden_rerun():
        for key in ('ARC_INLINE_PUBLIC_VALIDATION', 'ARC_INLINE_PRIMARY_TASK_IDS',
                    'ARC_INLINE_PRIMARY_STOP', 'ARC_INLINE_CHALLENGES'):
            os.environ.pop(key, None)
        return {'enabled': False, 'started_unix': started}
    if kind != 'ensemble':
        raise ValueError('This acceptance panel is for NVARC + ARCsmith')
    roots = roots or [Path('/kaggle/input/competitions/arc-prize-2026-arc-agi-2'),
                      Path('/kaggle/input/arc-prize-2026-arc-agi-2')]
    source = next((root / 'arc-agi_evaluation_challenges.json' for root in roots
                   if (root / 'arc-agi_evaluation_challenges.json').is_file()), None)
    if source is None:
        raise FileNotFoundError('Public acceptance requires evaluation challenges')
    tasks = json.loads(source.read_text())
    panel = {key: {'train': tasks[key]['train'],
                   'test': [{'input': row['input']} for row in tasks[key]['test']]}
             for key in PUBLIC_TASK_IDS}
    directory = working / 'inline_acceptance'
    directory.mkdir(parents=True, exist_ok=True)
    challenge_path = directory / 'public_evaluation_challenges.json'
    challenge_path.write_text(json.dumps(panel) + '\n')
    info = {'enabled': True, 'kind': kind, 'started_unix': started,
            'max_seconds': 2400, 'primary_seconds': 1200,
            'task_ids': PUBLIC_TASK_IDS, 'primary_task_ids': PUBLIC_PRIMARY_IDS,
            'deferred_task_ids': ['aa4ec2a5'],
            'challenge_path': str(challenge_path), 'source': str(source),
            'solutions_path': str(source.with_name('arc-agi_evaluation_solutions.json')),
            'scope': 'four reused public evaluation tasks; runtime/coverage acceptance, not leaderboard',
            'selection': 'same four-task panel as working NVARC v7; last task deferred only in public mode'}
    os.environ['ARC_INLINE_PUBLIC_VALIDATION'] = '1'
    os.environ['ARC_INLINE_PRIMARY_STOP'] = str(started + info['primary_seconds'])
    os.environ['ARC_INLINE_PRIMARY_TASK_IDS'] = json.dumps(PUBLIC_PRIMARY_IDS)
    os.environ['ARC_INLINE_CHALLENGES'] = str(challenge_path)
    clock = {'format_version': 2, 'start': started,
             'hard_stop': started + info['max_seconds'],
             'total_seconds': info['max_seconds'],
             'deadline_started_in_first_execution_cell': True,
             'deadline_source': 'first-cell-public-evaluation-validation'}
    (working / 'nvarc_opencode_clock.json').write_text(json.dumps(clock) + '\n')
    (directory / 'PLAN.json').write_text(json.dumps(info, indent=2) + '\n')
    print('PUBLIC EVALUATION PLAN:', json.dumps(info, sort_keys=True), flush=True)
    return info


def primary_inference_coverage(info, primary_expected, working):  # noqa: PLR0912
    """Require evidence of every inference view, including completed empty searches."""
    import math
    expected_views = info.get('nvarc_augmentations', {}).get('inference_views')
    completed = {key: set() for key in primary_expected}
    counts = {key: {'beam_count': 0, 'valid_grid_count': 0} for key in primary_expected}
    errors = []
    if not isinstance(expected_views, int) or isinstance(expected_views, bool) or expected_views < 1:
        errors.append('missing or invalid expected inference view count')
    paths = sorted((Path(working) / 'nvarc_inference_health').glob('*.json'))
    for path in paths:
        try:
            row = json.loads(path.read_text())
            if not isinstance(row, dict):
                raise ValueError('inference receipt must be an object')
            if row.get('format_version') != 1 or row.get('status') != 'completed':
                raise ValueError('inference batch is not completed')
            if row.get('error'):
                raise ValueError('inference batch contains an error')
            if row.get('partial') or row.get('dfs_hard_cap_possible'):
                raise ValueError('inference search may have stopped at its time limit')
            started, finished = float(row['started_unix']), float(row['finished_unix'])
            run_started = float(info['started_unix'])
            if not all(math.isfinite(value) for value in (started, finished, run_started)):
                raise ValueError('invalid inference receipt time')
            if not run_started <= started <= finished <= time.time() + 1:
                raise ValueError('inference receipt does not belong to this run')
            subkeys = row['subkeys']
            results = row['query_results']
            if not subkeys or len(subkeys) != len(set(subkeys)):
                raise ValueError('empty or duplicate batch subkeys')
            if row.get('inference_started') is not True or row.get('completed_count') != len(subkeys):
                raise ValueError('inference completion count differs from planned batch')
            if len(results) != len(subkeys) or {q['subkey'] for q in results} != set(subkeys):
                raise ValueError('inference results do not cover the complete batch')
            for query in results:
                key, subkey = query['base_key'], query['subkey']
                if key not in completed or subkey.split('.')[0] != key:
                    raise ValueError('unexpected primary query')
                for field in ('beam_count', 'valid_grid_count'):
                    value = query[field]
                    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                        raise ValueError('invalid inference result count')
                if query['valid_grid_count'] > query['beam_count']:
                    raise ValueError('more valid grids than generated beams')
                if subkey in completed[key]:
                    raise ValueError('duplicate completed inference view')
                completed[key].add(subkey)
                for field in counts[key]:
                    counts[key][field] += query[field]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f'{path.name}: {exc}')
    covered = sorted(key for key, views in completed.items() if len(views) == expected_views)
    return {
        'passed': not errors and set(covered) == set(primary_expected),
        'completed_queries': covered,
        'expected_views_per_query': expected_views,
        'completed_view_counts': {key: len(views) for key, views in completed.items()},
        'candidate_counts': counts,
        'empty_candidate_queries': sorted(key for key in covered if counts[key]['valid_grid_count'] == 0),
        'receipt_count': len(paths), 'errors': errors,
    }


def finish_inline_acceptance(info, state, run_directory, working=Path('/kaggle/working')):
    if hidden_rerun() or not info.get('enabled'):
        return None
    run_directory = Path(run_directory)

    def read(path):
        return json.loads(Path(path).read_text())

    submission = read(working / 'submission.json')
    primary = read(working / 'nvarc_submission.json')
    slots = read(working / 'nvarc_slot_report.json')['slots']
    record_path = run_directory / 'competition/records.json'
    records = read(record_path).get('records', []) if record_path.is_file() else []
    verified = [row for row in records if row.get('training_ok_final') is True
                and row.get('source_written') is True]
    phase = state.get('phases', {}).get('competition', {})
    preserved, filled, primary_covered = [], [], []
    for task_id, rows in slots.items():
        for index, row in enumerate(rows):
            if task_id in info['primary_task_ids'] and row.get('kept'):
                primary_covered.append(f'{task_id}_{index}')
            for attempt in row.get('kept', []):
                preserved.append(submission[task_id][index][attempt] == primary[task_id][index][attempt])
            for attempt in row.get('empty', []):
                if submission[task_id][index][attempt] != primary[task_id][index][attempt]:
                    filled.append(f'{task_id}_{index}:{attempt}')
    panel = read(info['challenge_path'])
    primary_expected = [f'{key}_{i}' for key in info['primary_task_ids']
                        for i in range(len(panel[key]['test']))]
    inference = primary_inference_coverage(info, primary_expected, working)
    health = [read(path) for path in (working / 'nvarc_training_health').glob('*.json')]
    healthy = {key for row in health if row.get('passed') is True for key in row.get('task_ids', [])}
    checks = {
        'runner_succeeded': phase.get('returncode') == 0,
        'model_produced_verified_solver': bool(verified),
        'all_selected_tasks_published': set(info['task_ids']) == set(submission),
        'within_public_clock': time.time() - info['started_unix'] <= info['max_seconds'] + 30,
        'real_nvarc_answers_preserved': bool(preserved) and all(preserved),
        'opencode_filled_a_hole': bool(filled),
        'nvarc_training_health_verified': set(info['primary_task_ids']) <= healthy,
        'nvarc_primary_inference_completed': inference['passed'],
    }
    report = {'scope': info['scope'], 'checks': checks, 'passed': all(checks.values()),
              'verified_solver_rows': len(verified), 'primary_expected': primary_expected,
              'primary_covered': primary_covered, 'arcsmith_filled_slots': filled,
              'primary_inference': inference,
              'diagnostics': {
                  'nvarc_all_primary_queries_have_candidates': set(primary_expected) <= set(primary_covered),
                  'nvarc_primary_candidate_coverage': f'{len(primary_covered)}/{len(primary_expected)}',
              },
              'training_health': health,
              'elapsed_seconds': time.time() - info['started_unix'], 'rows': []}
    # Models/sandboxes have stopped. Labels enter only this host-side scorer.
    solutions_path = Path(info['solutions_path'])
    if solutions_path.is_file():
        solutions = read(solutions_path)
        for key in info['task_ids']:
            for i, truth in enumerate(solutions[key]):
                base, final = primary[key][i], submission[key][i]
                base_two = truth in (base['attempt_1'], base['attempt_2'])
                final_two = truth in (final['attempt_1'], final['attempt_2'])
                report['rows'].append({
                    'task_id': key, 'test_index': i,
                    'nvarc_attempted': f'{key}_{i}' in inference['completed_queries'],
                    'nvarc_has_candidate': f'{key}_{i}' in primary_covered,
                    'nvarc_top1': base['attempt_1'] == truth, 'nvarc_top2': base_two,
                    'top1': final['attempt_1'] == truth, 'top2': final_two,
                    'arcsmith_added_solve': final_two and not base_two,
                    'primary_solve_lost': base_two and not final_two,
                })
        report['test_outputs'] = len(report['rows'])
        for column in ('nvarc_top1', 'nvarc_top2', 'top1', 'top2',
                       'arcsmith_added_solve', 'primary_solve_lost'):
            report[column + '_count'] = sum(row[column] for row in report['rows'])
    (working / 'INLINE_ACCEPTANCE.json').write_text(json.dumps(report, indent=2) + '\n')
    print('PUBLIC EVALUATION RESULT:', json.dumps(report, indent=2), flush=True)
    if not report['passed']:
        raise RuntimeError('Public evaluation acceptance failed; see INLINE_ACCEPTANCE.json')
    return report
