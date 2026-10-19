import json
from pathlib import Path
import sys
import time

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import arcsmith_public_eval_acceptance_20260925 as acceptance


def fixtures(tmp_path):
    data = {key: {'train': [{'input': [[2]], 'output': [[1]]}],
                  'test': [{'input': [[3]], 'output': [[8]]}] * (2 if key == '36a08778' else 1)}
            for key in acceptance.PUBLIC_TASK_IDS}
    (tmp_path / 'arc-agi_evaluation_challenges.json').write_text(json.dumps(data))
    return data


def test_hidden_ignores_all_public_files_and_clears_public_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', 'true')
    for key in ('ARC_INLINE_PUBLIC_VALIDATION', 'ARC_INLINE_PRIMARY_TASK_IDS',
                'ARC_INLINE_PRIMARY_STOP', 'ARC_INLINE_CHALLENGES'):
        monkeypatch.setenv(key, 'stale')

    def reject(*args, **kwargs):
        raise AssertionError('Hidden path attempted to access public files')
    monkeypatch.setattr(Path, 'is_file', reject)
    monkeypatch.setattr(Path, 'read_text', reject)
    result = acceptance.prepare_inline_acceptance('ensemble', tmp_path, [tmp_path])
    assert not result['enabled']
    assert not any(k in acceptance.os.environ for k in (
        'ARC_INLINE_PUBLIC_VALIDATION', 'ARC_INLINE_PRIMARY_TASK_IDS',
        'ARC_INLINE_PRIMARY_STOP', 'ARC_INLINE_CHALLENGES'))
    assert acceptance.finish_inline_acceptance(result, {}, tmp_path) is None


def test_preparation_reads_no_solutions_and_preserves_multiple_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', 'false')
    fixtures(tmp_path)
    original = Path.read_text

    def reject_solutions(path, *args, **kwargs):
        assert 'solutions' not in path.name
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', reject_solutions)
    info = acceptance.prepare_inline_acceptance('ensemble', tmp_path, [tmp_path])
    panel = json.loads(Path(info['challenge_path']).read_text())
    assert len(panel) == 4 and sum(len(t['test']) for t in panel.values()) == 5
    assert all(set(row) == {'input'} for task in panel.values() for row in task['test'])
    assert info['primary_task_ids'] == ['0934a4d8', '36a08778', '981571dc']
    assert info['deferred_task_ids'] == ['aa4ec2a5']
    assert info['primary_seconds'] == 1200 and info['max_seconds'] == 2400


@pytest.mark.parametrize('damage', [None, 'primary_changed', 'missing_health',
                                   'inference_missing', 'inference_error', 'inference_timeout',
                                   'inference_cap_possible', 'partial_batch',
                                   'one_view_missing', 'duplicate_view',
                                   'stale_receipt', 'invalid_receipt_time', 'future_receipt',
                                   'empty_candidate'])
def test_component_scoring_and_real_acceptance_failures(tmp_path, monkeypatch, damage):  # noqa: PLR0912
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', 'false')
    data = fixtures(tmp_path)
    info = acceptance.prepare_inline_acceptance('ensemble', tmp_path, [tmp_path])
    info['nvarc_augmentations'] = {'inference_views': 2}
    truth = {key: [[[1]]] * len(task['test']) for key, task in data.items()}
    truth['aa4ec2a5'] = [[[9]]]
    Path(info['solutions_path']).write_text(json.dumps(truth))
    primary = {key: [{'attempt_1': [[1]], 'attempt_2': [[2]]} for _ in task['test']]
               for key, task in data.items()}
    primary['aa4ec2a5'] = [{'attempt_1': [[0]], 'attempt_2': [[0]]}]
    submission = json.loads(json.dumps(primary))
    submission['aa4ec2a5'][0]['attempt_1'] = [[9]]
    slots = {key: [{'kept': ['attempt_1', 'attempt_2'], 'empty': []} for _ in task['test']]
             for key, task in data.items()}
    slots['aa4ec2a5'] = [{'kept': [], 'empty': ['attempt_1', 'attempt_2']}]
    if damage == 'primary_changed':
        submission['36a08778'][0]['attempt_1'] = [[7]]
    if damage == 'empty_candidate':
        slots['36a08778'][1] = {'kept': [], 'empty': ['attempt_1', 'attempt_2']}
        primary['36a08778'][1] = {'attempt_1': [[0]], 'attempt_2': [[0]]}
        submission['36a08778'][1] = {'attempt_1': [[0]], 'attempt_2': [[0]]}
    (tmp_path / 'submission.json').write_text(json.dumps(submission))
    (tmp_path / 'nvarc_submission.json').write_text(json.dumps(primary))
    (tmp_path / 'nvarc_slot_report.json').write_text(json.dumps({'slots': slots}))
    health = tmp_path / 'nvarc_training_health'
    health.mkdir()
    inference = tmp_path / 'nvarc_inference_health'
    inference.mkdir()
    for key in info['primary_task_ids']:
        if damage == 'missing_health' and key == '36a08778':
            continue
        (health / (key + '.json')).write_text(json.dumps({'task_ids': [key], 'passed': True}))
    for key in info['primary_task_ids']:
        rows = [{'base_key': f'{key}_{index}', 'subkey': f'{key}_{index}.view{view}',
                 'beam_count': 0 if damage == 'empty_candidate' and key == '36a08778' and index == 1 else 1,
                 'valid_grid_count': 0 if damage == 'empty_candidate' and key == '36a08778' and index == 1 else 1}
                for index in range(len(data[key]['test'])) for view in range(2)]
        receipt = {'format_version': 1, 'status': 'completed',
                   'inference_started': True, 'completed_count': len(rows),
                   'started_unix': info['started_unix'], 'finished_unix': time.time(),
                   'subkeys': [row['subkey'] for row in rows], 'query_results': rows}
        if key == '36a08778':
            if damage == 'inference_missing':
                continue
            if damage == 'inference_error':
                receipt['status'] = 'error'
            if damage == 'inference_timeout':
                receipt['status'] = 'timed_out'
            if damage == 'inference_cap_possible':
                receipt['dfs_hard_cap_possible'] = True
            if damage == 'partial_batch':
                receipt['query_results'] = rows[:-1]
            if damage == 'stale_receipt':
                receipt.update(started_unix=info['started_unix'] - 60,
                               finished_unix=info['started_unix'] - 1)
            if damage == 'invalid_receipt_time':
                receipt['started_unix'] = float('nan')
            if damage == 'future_receipt':
                receipt['finished_unix'] = time.time() + 60
            if damage == 'one_view_missing':
                receipt['query_results'] = rows[:-1]
                receipt['subkeys'] = receipt['subkeys'][:-1]
                receipt['completed_count'] = len(rows) - 1
            if damage == 'duplicate_view':
                receipt['query_results'] = rows + rows[:1]
                receipt['subkeys'] = receipt['subkeys'] + receipt['subkeys'][:1]
        (inference / (key + '.json')).write_text(json.dumps(receipt))
    runs = tmp_path / 'run'
    (runs / 'competition').mkdir(parents=True)
    (runs / 'competition/records.json').write_text(json.dumps({'records': [
        {'task_id': 'aa4ec2a5', 'training_ok_final': True, 'source_written': True}]}))
    state = {'phases': {'competition': {'returncode': 0}}}
    if damage and damage != 'empty_candidate':
        with pytest.raises(RuntimeError, match='acceptance failed'):
            acceptance.finish_inline_acceptance(info, state, runs, tmp_path)
        assert not json.loads((tmp_path / 'INLINE_ACCEPTANCE.json').read_text())['passed']
    else:
        report = acceptance.finish_inline_acceptance(info, state, runs, tmp_path)
        assert report['passed']
        assert report['test_outputs'] == 5
        expected_primary = 3 if damage == 'empty_candidate' else 4
        assert report['nvarc_top2_count'] == expected_primary and report['top2_count'] == expected_primary + 1
        assert report['arcsmith_added_solve_count'] == 1
        assert report['primary_solve_lost_count'] == 0
        assert report['checks']['nvarc_primary_inference_completed']
        if damage == 'empty_candidate':
            assert report['diagnostics']['nvarc_primary_candidate_coverage'] == '3/4'
            assert report['primary_inference']['empty_candidate_queries'] == ['36a08778_1']
            row = next(row for row in report['rows'] if row['task_id'] == '36a08778' and row['test_index'] == 1)
            assert row['nvarc_attempted'] and not row['nvarc_has_candidate']
