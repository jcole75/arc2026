import hashlib
import json

from scripts.observe_opencode_eval15_pair import completed_public_tasks, score


def test_query_rows_must_cover_task_without_duplicate_substitution():
    tasks = {'multi': {'test': [{}, {}]}, 'single': {'test': [{}]}}
    rows = [{'task_id': 'multi', 'test_index': 0},
            {'task_id': 'multi', 'test_index': 0}, {'task_id': 'single'}]
    assert completed_public_tasks(rows, tasks) == {'single'}
    rows.append({'task_id': 'multi', 'test_index': 1})
    assert completed_public_tasks(rows, tasks) == {'single', 'multi'}


def test_missing_boolean_and_out_of_range_indices_cannot_complete_multi_query_task():
    tasks = {'t': {'test': [{}, {}]}}
    for bad in ({'task_id': 't'}, {'task_id': 't', 'test_index': True},
                {'task_id': 't', 'test_index': 2}):
        assert completed_public_tasks([{'task_id': 't', 'test_index': 0}, bad], tasks) == set()


def test_partial_bankable_score_is_separate_from_task_terminality(tmp_path):
    control, archive = tmp_path / 'control', tmp_path / 'archive'
    control.mkdir()
    tasks = {'t': {'train': [], 'test': [{'input': [[0]]}, {'input': [[0]]}]}}
    raw = json.dumps(tasks)
    (control / 'challenges.json').write_text(raw)
    (control / 'PLAN.json').write_text(json.dumps({
        'public_eval_single_arm': True, 'arms': [{'name': 'text'}],
        'challenge_sha256': hashlib.sha256(raw.encode()).hexdigest()}))
    labels = tmp_path / 'host_labels.json'
    labels.write_text(json.dumps({'t': [[[1]], [[2]]]}))
    root = archive / 'text' / 'pilot'
    root.mkdir(parents=True)
    submission = {'t': [{'attempt_1': [[1]], 'attempt_2': [[1]]}]}
    digest = hashlib.sha256(json.dumps(submission, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    (root / 'submission.json').write_text(json.dumps(submission))
    records = {'records': [{'task_id': 't', 'test_index': 0}],
               'metadata': {'last_checkpoint_submission_sha256': digest}}
    (root / 'records.json').write_text(json.dumps(records))
    result = score(control, archive, 'remote', solutions_path=labels)['arms']['text']
    assert result['official_top2_points'] == 0.5
    assert result['complete_tasks'] == 0
    assert not result['task_rows'][0]['ready']
    assert result['incomplete_query_record_tasks'] == ['t']
    records['records'].append({'task_id': 't', 'test_index': 1})
    (root / 'records.json').write_text(json.dumps(records))
    result = score(control, archive, 'remote', solutions_path=labels)['arms']['text']
    assert result['complete_tasks'] == 1
    assert result['official_top2_points'] == 0.5
    assert result['task_rows'][0]['ready']
