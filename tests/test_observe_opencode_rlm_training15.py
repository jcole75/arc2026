import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


observer = load('observe_rlm_training15', ROOT / 'scripts/observe_opencode_rlm_training15.py')
dashboard = load('rlm_dashboard', ROOT / 'scripts/serve_opencode_encoding_dashboard.py')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_snapshot_scores_completed_training_task_and_separates_helper_tokens(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_training15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_training15_20260907'
    task_id = 'abc12345'
    write_json(control / 'bundle/PLAN.json', {
        'task_ids': [task_id], 'model': 'Qwen3.8-27B test', 'concurrency': 15,
        'stage_seconds': 1200, 'analysis_seconds': 830,
        'delivery_reserve_seconds': 360,
        'selection': 'salted task-ID hash', 'query_outputs_on_remote': False,
        'rlm': {'max_depth': 1, 'max_helper_calls_per_task': 2,
                'helper_max_tokens': 8192, 'helper_timeout_seconds': 90},
    })
    # Keep the test self-contained without modifying the real data file by
    # replacing the module root with a temporary data directory.
    write_json(tmp_path / 'data/arc-agi-2_training_solutions.json', {task_id: [[[1]]]})
    record = {
        'task_id': task_id, 'test_index': 0, 'attempt_1': [[1]], 'attempt_2': [[2]],
        'training_ok_final': True, 'seconds': 12.5,
        'solver_source_final': 'def transform(grid):\n    return grid',
        'rlm': {'enabled': True, 'helper_calls': 1, 'helper_usage_incomplete': 0},
        'stages': [
            {'name': 'solver', 'usage': {'prompt_tokens': 100, 'completion_tokens': 20}},
            {'name': 'rlm_helper_1', 'depth': 1,
             'usage': {'prompt_tokens': 30, 'completion_tokens': 10},
             'usage_incomplete': False},
        ],
    }
    write_json(archive / 'pilot/records.json', {'records': [record]})
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()

    row = snapshot['rows'][0]
    assert snapshot['status'] == 'running'
    assert snapshot['completed_tasks'] == 1
    assert snapshot['completed_training_top1_points'] == 1.0
    assert snapshot['completed_training_top2_points'] == 1.0
    assert snapshot['training_top2_points'] == 1.0  # complete task is scored immediately
    assert row['root_tokens']['total'] == 120
    assert row['helper_tokens']['total'] == 40
    assert snapshot['tokens']['total'] == 160
    assert snapshot['tokens_per_completed_task'] == 160
    assert row['helper_calls'] == 1
    assert row['source_written'] is True
    assert snapshot['official_top2_points'] is None
    assert snapshot['source']['query_labels_used_only_host_side'] is True


def test_snapshot_uses_explicit_query_indices_and_marks_terminal_incomplete(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_training15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_training15_20260907'
    ids = ['abc12345']
    write_json(control / 'bundle/PLAN.json', {'task_ids': ids, 'concurrency': 15})
    write_json(tmp_path / 'data/arc-agi-2_training_solutions.json', {
        ids[0]: [[[1]], [[2]]],
    })
    # Duplicate index 0 is not two completed queries.
    write_json(archive / 'pilot/records.json', {'records': [
        {'task_id': ids[0], 'test_index': 0, 'attempt_1': [[[1]]]},
        {'task_id': ids[0], 'test_index': 0, 'attempt_1': [[[1]]]},
    ]})
    (archive / 'TERMINAL').write_text('terminal')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()

    assert snapshot['status'] == 'unfinished'
    assert snapshot['completed_tasks'] == 0
    assert snapshot['rows'][0]['status'] == 'unfinished'
    assert snapshot['rows'][0]['completed_queries'] == 1
    assert snapshot['rows'][0]['top2'] is None


def test_unadmitted_tasks_stay_queued_while_run_is_active(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_training15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_training15_20260907'
    task_ids = ['active123', 'queued12']
    write_json(control / 'bundle/PLAN.json', {'task_ids': task_ids, 'concurrency': 1})
    write_json(tmp_path / 'data/arc-agi-2_training_solutions.json', {
        task_id: [[[1]]] for task_id in task_ids
    })
    (archive / 'pilot/scratch' / f'scratch_{task_ids[0]}').mkdir(parents=True)
    (archive / 'STARTED').parent.mkdir(parents=True, exist_ok=True)
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()

    rows = {row['task_id']: row for row in snapshot['rows']}
    assert rows['active123']['status'] == 'running'
    assert rows['active123']['admitted'] is True
    assert 'scratch_dir' in rows['active123']['admission_evidence']
    assert rows['queued12']['status'] == 'queued'
    assert rows['queued12']['admitted'] is False


def test_grid_shape_never_infers_missing_query_indices():
    # A two-row, one-query grid must not be mistaken for two completed query
    # outputs.  Only explicit test_index values establish coverage.
    records = [{
        'task_id': 'abc12345', 'test_index': 0,
        'attempt_1': [[[1]], [[2]]], 'attempt_2': None,
    }]

    assert observer._expected_indices(records, 2) == {0}
    submission = observer._aggregate_submission(records, 2)
    assert len(submission) == 2
    assert submission[0]['attempt_1'] == [[[1]], [[2]]]
    assert submission[1] == {}


def test_active_helper_journal_is_visible_without_parent_record(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_training15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_training15_20260907'
    task_id = 'abc12345'
    write_json(control / 'bundle/PLAN.json', {
        'task_ids': [task_id], 'concurrency': 15,
    })
    write_json(tmp_path / 'data/arc-agi-2_training_solutions.json', {task_id: [[[1]]]})
    journal = archive / 'pilot/scratch' / f'scratch_{task_id}' / 'rlm_calls.jsonl'
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({
        'event': 'started', 'name': 'rlm_helper_1', 'depth': 1,
        'started_unix': 100.0, 'usage': {}, 'usage_incomplete': True,
        'max_tokens': 8192,
    }) + '\n')
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()

    row = snapshot['rows'][0]
    assert snapshot['status'] == 'running'
    assert snapshot['completed_tasks'] == 0
    assert row['helper_calls'] == 1
    assert row['helper_calls_observed'] == 1
    assert row['helper_active_calls'] == 1
    assert row['helper_status'] == 'running'
    assert row['helper_usage_incomplete'] is True
    assert row['helper_tokens_available'] is False
    assert row['helper_tokens']['total'] is None
    assert row['helper_journal']['calls_observed'] == 1


def test_timeout_helper_journal_and_final_record_are_not_double_counted(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_training15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_training15_20260907'
    task_id = 'abc12345'
    write_json(control / 'bundle/PLAN.json', {
        'task_ids': [task_id], 'concurrency': 15,
    })
    write_json(tmp_path / 'data/arc-agi-2_training_solutions.json', {task_id: [[[1]]]})
    record = {
        'task_id': task_id, 'test_index': 0, 'attempt_1': [[1]],
        'training_ok_final': True,
        'rlm': {'enabled': True, 'helper_calls': 1, 'helper_usage_incomplete': 1},
        'stages': [
            {'name': 'solver', 'usage': {'prompt_tokens': 10, 'completion_tokens': 4}},
            {'name': 'rlm_helper_1', 'depth': 1, 'usage': {},
             'usage_incomplete': True},
        ],
    }
    write_json(archive / 'pilot/records.json', {'records': [record]})
    journal = archive / 'pilot/scratch' / f'scratch_{task_id}' / 'rlm_calls.jsonl'
    journal.parent.mkdir(parents=True)
    journal.write_text('\n'.join(json.dumps(event) for event in [
        {'event': 'started', 'name': 'rlm_helper_1', 'depth': 1,
         'started_unix': 100.0, 'usage': {}, 'usage_incomplete': True},
        {'event': 'finished', 'name': 'rlm_helper_1', 'depth': 1,
         'started_unix': 100.0, 'seconds': 90.0, 'usage': {},
         'usage_incomplete': True,
         'error': 'TimeoutError: timed out'},
    ]) + '\n')
    (archive / 'STARTED').parent.mkdir(parents=True, exist_ok=True)
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()

    row = snapshot['rows'][0]
    assert row['helper_calls'] == 1
    assert row['helper_calls_final'] == 1
    assert row['helper_calls_observed'] == 1
    assert row['helper_status'] == 'timed_out'
    assert row['helper_tokens_available'] is False
    assert row['helper_tokens']['total'] is None
    assert row['root_tokens']['total'] == 14
    assert snapshot['tokens']['total'] == 14
    assert snapshot['tokens']['incomplete'] is True
    assert snapshot['tokens']['helper_calls_timed_out'] == 1
    assert snapshot['helper_usage_incomplete'] is True


def test_measured_extra_helper_journal_call_is_added_once(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_training15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_training15_20260907'
    task_id = 'abc12345'
    write_json(control / 'bundle/PLAN.json', {'task_ids': [task_id], 'concurrency': 15})
    write_json(tmp_path / 'data/arc-agi-2_training_solutions.json', {task_id: [[[1]]]})
    write_json(archive / 'pilot/records.json', {'records': [{
        'task_id': task_id, 'test_index': 0, 'attempt_1': [[1]],
        'training_ok_final': True,
        'stages': [
            {'name': 'solver', 'usage': {'prompt_tokens': 10, 'completion_tokens': 4}},
            {'name': 'rlm_helper_1', 'depth': 1,
             'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
             'usage_incomplete': False},
        ],
    }]})
    journal = archive / 'pilot/scratch' / f'scratch_{task_id}' / 'rlm_calls.jsonl'
    journal.parent.mkdir(parents=True)
    journal.write_text('\n'.join(json.dumps(event) for event in [
        {'event': 'started', 'name': 'rlm_helper_1', 'depth': 1,
         'started_unix': 100.0, 'usage': {}, 'usage_incomplete': True},
        {'event': 'finished', 'name': 'rlm_helper_1', 'depth': 1,
         'started_unix': 100.0, 'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
         'usage_incomplete': False},
        {'event': 'started', 'name': 'rlm_helper_2', 'depth': 1,
         'started_unix': 101.0, 'usage': {}, 'usage_incomplete': True},
        {'event': 'finished', 'name': 'rlm_helper_2', 'depth': 1,
         'started_unix': 101.0, 'usage': {'prompt_tokens': 7, 'completion_tokens': 5},
         'usage_incomplete': False},
    ]) + '\n')
    (archive / 'STARTED').parent.mkdir(parents=True, exist_ok=True)
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()

    row = snapshot['rows'][0]
    assert row['helper_calls'] == 2
    assert row['helper_calls_final'] == 1
    assert row['helper_calls_observed'] == 2
    assert row['helper_tokens']['total'] == 17
    assert snapshot['tokens']['total'] == 31


def test_dashboard_rlm_snapshot_preserves_training_identity_and_hides_official_score(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_training15_20260907'
    write_json(control / 'bundle/PLAN.json', {
        'task_ids': ['abc12345'], 'model': 'Qwen3.8-27B test', 'concurrency': 15,
        'selection': 'salted', 'query_outputs_on_remote': False,
        'rlm': {'max_helper_calls_per_task': 2, 'helper_max_tokens': 8192},
    })
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    snapshot = dashboard.rlm_training_snapshot()

    assert snapshot['run'] == 'rlm'
    assert snapshot['scope'] == 'PUBLIC TRAINING'
    assert snapshot['status'] == 'queued'
    assert snapshot['concurrency'] == 15
    assert snapshot['rows'][0]['task_id'] == 'abc12345'
    assert snapshot['official_top1_points'] is None
    assert snapshot['tokens']['available'] is False


def test_rlm_research_detail_keeps_prompt_output_source_and_helper_stages(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_training15_20260907'
    task_id = 'abc12345'
    task = {'train': [{'input': [[0]], 'output': [[1]]}], 'test': [{'input': [[2]]}]}
    write_json(control / 'bundle/challenges.json', {task_id: task})
    write_json(tmp_path / 'data/arc-agi-2_training_solutions.json', {task_id: [[[1]]]})
    archive = tmp_path / 'runs' / 'opencode_rlm_training15_20260907' / 'pilot'
    write_json(archive / 'records.json', {'records': [{
        'task_id': task_id, 'test_index': 0, 'attempt_1': [[1]],
        'attempt_2': [[2]], 'training_ok_final': True,
        'prompt': 'figure out the transformation', 'reasoning': 'inspect train',
        'content': 'I wrote the solver',
        'solver_source_final': 'def transform(grid):\n    return grid',
        'rlm': {'enabled': True, 'helper_calls': 1},
        'stages': [{'name': 'rlm_helper_1', 'depth': 1,
                    'content': 'helper thought', 'reasoning': 'helper reasoning'}],
    }]})
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'RESEARCH_ARCHIVE_ROOT', tmp_path / 'runs')

    detail = dashboard.research_task_detail('rlm', 'rlm', task_id)

    assert detail['provenance'].startswith('Public TRAINING task · RLM')
    assert detail['candidates'] == [[[1]]]
    assert detail['prompts'] == {'solver': 'figure out the transformation'}
    assert detail['rlm']['enabled'] is True
    assert detail['helper_stages'][0]['name'] == 'rlm_helper_1'
    assert detail['source'].startswith('def transform')
    assert detail['gold'] == [[[1]]]


def test_rlm_research_detail_falls_back_when_candidates_is_empty(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_training15_20260907'
    task_id = 'abc12345'
    task = {'train': [{'input': [[0]], 'output': [[1]]}], 'test': [{'input': [[2]]}]}
    write_json(control / 'bundle/challenges.json', {task_id: task})
    archive = tmp_path / 'runs' / 'opencode_rlm_training15_20260907' / 'pilot'
    write_json(archive / 'records.json', {'records': [{
        'task_id': task_id, 'test_index': 0, 'candidates': [],
        'attempt_1': [[1]], 'attempt_2': [[2]],
    }]})
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'RESEARCH_ARCHIVE_ROOT', tmp_path / 'runs')

    detail = dashboard.research_task_detail('rlm', 'rlm', task_id)

    assert detail['candidates'] == [[[1]]]
