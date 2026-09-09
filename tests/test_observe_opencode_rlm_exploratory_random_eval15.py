import importlib.util
import json
from pathlib import Path
import sys
import subprocess


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location(
    'observe_rlm_eval15',
    ROOT / 'scripts/observe_opencode_rlm_exploratory_random_eval15.py',
)
observer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observer)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_public_rlm_scores_completed_multquery_tasks_before_run_finishes(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_exploratory_random_eval15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_exploratory_random_eval15_20260907'
    tasks = {
        'abc12345': {'train': [], 'test': [{'input': [[0]]}, {'input': [[1]]}]},
        'def67890': {'train': [], 'test': [{'input': [[2]]}]},
    }
    write_json(control / 'bundle/PLAN.json', {
        'task_ids': list(tasks), 'query_count': 3, 'concurrency': 15,
        'selection': 'uniform random15', 'public_panel_challenges_sha256': 'panel-sha',
        'model': 'Qwen3.8-27B test',
        'rlm': {'max_helper_calls_per_task': 2, 'helper_max_tokens': 8192},
    })
    write_json(control / 'bundle/challenges.json', tasks)
    write_json(tmp_path / 'data/arc-agi-2_evaluation_solutions.json', {
        'abc12345': [[[1]], [[2]]], 'def67890': [[[9]]],
    })
    write_json(archive / 'pilot/submission.json', {
        'abc12345': [
            {'attempt_1': [[1]], 'attempt_2': [[8]]},
            {'attempt_1': [[0]], 'attempt_2': [[2]]},
        ],
    })
    write_json(archive / 'pilot/records.json', {'records': [
        {'task_id': 'abc12345', 'test_index': 0,
         'attempt_1': [[1]], 'attempt_2': [[8]],
         'stages': [{'name': 'solver', 'usage': {'prompt_tokens': 10, 'completion_tokens': 4}}]},
        {'task_id': 'abc12345', 'test_index': 1,
         'attempt_1': [[0]], 'attempt_2': [[2]],
         'stages': [{'name': 'solver', 'usage': {'prompt_tokens': 20, 'completion_tokens': 8}}]},
    ]})
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()

    assert snapshot['status'] == 'running'
    assert snapshot['completed_tasks'] == 1
    assert snapshot['completed_queries'] == 2
    assert snapshot['completed_official_top1_points'] == 0.5
    assert snapshot['completed_official_top2_points'] == 1.0
    assert snapshot['official_top1_points'] is None
    assert snapshot['official_top2_points'] is None
    assert snapshot['rows'][0]['official_top2_points'] == 1.0
    assert snapshot['rows'][1]['official_top2_points'] is None
    assert snapshot['rows'][1]['completed_queries'] == 0
    assert snapshot['tokens']['total'] == 42
    assert snapshot['tokens']['incomplete'] is True
    assert snapshot['tokens']['exact'] is False
    assert snapshot['source']['query_count'] == 3
    assert snapshot['scope'] == 'PUBLIC EVALUATION'
    assert snapshot['exploratory'] is True
    assert snapshot['promotion_status'] == 'not_promoted'


def test_public_rlm_marks_only_admitted_tasks_running(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_exploratory_random_eval15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_exploratory_random_eval15_20260907'
    task_ids = ['active123', 'queued12']
    tasks = {task_id: {'train': [], 'test': [{'input': [[0]]}]} for task_id in task_ids}
    write_json(control / 'bundle/PLAN.json', {'task_ids': task_ids, 'query_count': 2, 'concurrency': 1})
    write_json(control / 'bundle/challenges.json', tasks)
    write_json(tmp_path / 'data/arc-agi-2_evaluation_solutions.json', {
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
    assert rows['queued12']['status'] == 'queued'
    assert rows['queued12']['admitted'] is False


def test_public_rlm_deduplicates_shared_task_stages_across_query_rows(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_exploratory_random_eval15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_exploratory_random_eval15_20260907'
    task_id = 'abc12345'
    stage = {
        'name': 'solver',
        'model_result': {'usage': {'input_tokens': 10, 'output_tokens': 4, 'total_tokens': 14}},
        'content': 'shared task-level response',
    }
    helper = {
        'name': 'rlm_helper_1', 'depth': 1,
        'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5},
        'content': 'shared helper response',
    }
    write_json(control / 'bundle/PLAN.json', {'task_ids': [task_id], 'query_count': 2})
    write_json(control / 'bundle/challenges.json', {
        task_id: {'train': [], 'test': [{'input': [[0]]}, {'input': [[1]]}]},
    })
    write_json(tmp_path / 'data/arc-agi-2_evaluation_solutions.json', {
        task_id: [[[1]], [[2]]],
    })
    write_json(archive / 'pilot/submission.json', {
        task_id: [
            {'attempt_1': [[1]], 'attempt_2': None},
            {'attempt_1': [[2]], 'attempt_2': None},
        ],
    })
    write_json(archive / 'pilot/records.json', {'records': [
        {'task_id': task_id, 'test_index': 0, 'attempt_1': [[1]], 'attempt_2': None,
         'stages': [stage, helper], 'rlm': {'helper_calls': 1}},
        # The grouped evaluator copies the same task-level stages to query 1.
        {'task_id': task_id, 'test_index': 1, 'attempt_1': [[2]], 'attempt_2': None,
         'stages': [stage, helper], 'rlm': {'helper_calls': 1}},
    ]})
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()

    assert snapshot['completed_tasks'] == 1
    assert snapshot['tokens']['total'] == 19
    assert snapshot['tokens']['root_prompt'] == 10
    assert snapshot['tokens']['root_completion'] == 4
    assert snapshot['rows'][0]['helper_calls'] == 1
    assert snapshot['rows'][0]['helper_tokens']['total'] == 5


def test_public_rlm_releases_final_score_only_after_completed_marker(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_exploratory_random_eval15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_exploratory_random_eval15_20260907'
    task_id = 'abc12345'
    write_json(control / 'bundle/PLAN.json', {'task_ids': [task_id], 'query_count': 1})
    write_json(control / 'bundle/challenges.json', {task_id: {'train': [], 'test': [{'input': [[0]]}]}})
    write_json(tmp_path / 'data/arc-agi-2_evaluation_solutions.json', {task_id: [[[1]]]})
    write_json(archive / 'pilot/submission.json', {task_id: [{'attempt_1': [[1]], 'attempt_2': None}]})
    write_json(archive / 'pilot/records.json', {'records': [
        {'task_id': task_id, 'test_index': 0, 'attempt_1': [[1]], 'attempt_2': None},
    ]})
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    pending = observer.snapshot()
    assert pending['status'] == 'running'
    assert pending['completed_tasks'] == 1
    assert pending['official_top1_points'] is None
    assert pending['official_top2_points'] is None

    (archive / 'COMPLETED').write_text('complete')
    final = observer.snapshot()
    assert final['status'] == 'complete'
    assert final['official_top1_points'] == 1.0
    assert final['official_top2_points'] == 1.0


def test_full120_user_stop_overrides_completed_marker_and_preserves_banked_score(tmp_path):
    control = tmp_path / 'control'
    archive = tmp_path / 'archive'
    task_ids = [f'{index:08x}' for index in range(120)]
    interrupted = task_ids[-3:]
    stop = {
        'schema': 'user-requested-research-stop-v1',
        'run_id': observer.FULL120_USER_STOP_RUN_ID,
        'requested_unix': 100.0,
        'authorized_by': 'user',
        'do_not_treat_as_full_completion': True,
        'signal': 'SIGTERM',
        'interrupted_task_ids': interrupted,
    }
    write_json(archive / 'USER_REQUESTED_STOP.json', stop)
    # A stop receipt without actual terminal evidence must not change a live
    # projection, even if an unrelated status payload says all tasks finished.
    payload = {
        'status': 'complete',
        'state': {'name': 'complete', 'active': False, 'final': True},
        'expected_tasks': 120,
        'completed_tasks': 120,
        'complete': 120,
        'completed_queries': 172,
        'official_top1_points': 60.0,
        'official_top2_points': 60.0,
        'full_denominator_top1_points': 60.0,
        'full_denominator_top2_points': 60.0,
        'rows': [
            {'task_id': task_id, 'status': 'complete', 'complete': True,
             'completed_queries': 1, 'official_top1_points': 1.0,
             'official_top2_points': 1.0, 'prediction_available': True}
            for task_id in task_ids
        ],
        'prediction_checkpoints': {
            'count': 2,
            'curve': [
                {
                    'checkpoint_id': 'before-stop', 'observed_unix': 90.0,
                    'completed_tasks': 117, 'completed_queries': 166,
                    'expected_tasks': 120, 'expected_queries': 172,
                    'full_denominator_top1_points': 55.5,
                    'full_denominator_top2_points': 55.5,
                    'task_scores': [
                        {'task_id': task_id,
                         'status': 'complete' if task_id not in interrupted else 'pending'}
                        for task_id in task_ids
                    ],
                },
                {
                    'checkpoint_id': 'after-stop', 'observed_unix': 110.0,
                    'completed_tasks': 120, 'completed_queries': 172,
                    'expected_tasks': 120, 'expected_queries': 172,
                    'full_denominator_top1_points': 60.0,
                    'full_denominator_top2_points': 60.0,
                    'task_scores': [
                        {'task_id': task_id, 'status': 'complete'}
                        for task_id in task_ids
                    ],
                },
            ],
            'latest': {},
        },
        'observation': {'terminal_marker': True, 'completed_marker': True},
    }

    before_terminal = observer.apply_user_requested_stop(
        payload, control=control, archive=archive,
        run_id=observer.FULL120_USER_STOP_RUN_ID,
    )
    assert before_terminal is payload

    (archive / 'TERMINAL').write_text('terminal')
    (archive / 'GENERATION_EXIT_CODE').write_text('143')
    (archive / 'COMPLETED').write_text('cleanup marker')
    stopped = observer.apply_user_requested_stop(
        payload, control=control, archive=archive,
        run_id=observer.FULL120_USER_STOP_RUN_ID,
    )

    assert stopped['status'] == 'user_stopped_partial'
    assert stopped['state'] == {'name': 'user_stopped_partial', 'active': False, 'final': False}
    assert stopped['completed_tasks'] == 117
    assert stopped['complete'] == 117
    assert stopped['completed_queries'] == 166
    assert stopped['official_top1_points'] is None
    assert stopped['official_top2_points'] is None
    assert stopped['full_denominator_top1_points'] == 55.5
    assert stopped['full_denominator_top2_points'] == 55.5
    assert stopped['banked_official_top2_points'] == 55.5
    assert stopped['generation_exit_code'] == 143
    assert stopped['prediction_checkpoints']['latest']['checkpoint_id'] == 'before-stop'
    rows = {row['task_id']: row for row in stopped['rows']}
    assert all(rows[task_id]['status'] == 'complete' for task_id in task_ids[:117])
    assert all(rows[task_id]['status'] == 'user_stopped_interrupted' for task_id in interrupted)
    assert all(rows[task_id]['complete'] is False for task_id in interrupted)
    assert stopped['observation']['natural_completion'] is False


def test_user_stop_override_is_run_scoped(tmp_path):
    archive = tmp_path / 'archive'
    write_json(archive / 'USER_REQUESTED_STOP.json', {
        'schema': 'user-requested-research-stop-v1',
        'run_id': observer.FULL120_USER_STOP_RUN_ID,
        'requested_unix': 1.0,
        'do_not_treat_as_full_completion': True,
    })
    (archive / 'TERMINAL').write_text('terminal')
    (archive / 'GENERATION_EXIT_CODE').write_text('143')
    payload = {'status': 'complete', 'state': {'final': True}}
    assert observer.apply_user_requested_stop(
        payload, archive=archive, run_id='different-run'
    ) is payload


def test_public_rlm_helper_journal_marks_incomplete_usage(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_exploratory_random_eval15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_exploratory_random_eval15_20260907'
    task_id = 'abc12345'
    write_json(control / 'bundle/PLAN.json', {'task_ids': [task_id]})
    write_json(control / 'bundle/challenges.json', {task_id: {'train': [], 'test': [{'input': [[0]]}]}})
    write_json(tmp_path / 'data/arc-agi-2_evaluation_solutions.json', {task_id: [[[1]]]})
    write_json(archive / 'pilot/records.json', {'records': []})
    journal = archive / 'pilot/scratch' / f'scratch_{task_id}' / 'rlm_calls.jsonl'
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({
        'event': 'started', 'name': 'rlm_helper_1', 'depth': 1,
        'started_unix': 100.0, 'usage': {}, 'usage_incomplete': True,
    }) + '\n')
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()

    row = snapshot['rows'][0]
    assert row['helper_calls'] == 1
    assert row['helper_status'] == 'running'
    assert row['helper_usage_incomplete'] is True
    assert row['helper_tokens']['total'] is None
    assert snapshot['tokens']['available'] is False


def test_interrupted_root_usage_is_lower_bound_even_without_helpers():
    result = {'timed_out': True, 'segments': 2, 'usage_accounting': {
        'scope': 'completed_steps_only', 'interrupted_generation_tokens_included': False}}
    assert observer._root_usage_incomplete([{'stages': [{'name': 'solver', 'model_result': result}]}])
    result['usage_accounting']['interrupted_generation_tokens_included'] = True
    assert not observer._root_usage_incomplete([{'stages': [{'name': 'solver', 'model_result': result}]}])


def _active_tail_fixture(tmp_path, control, archive, *, complete_id='abc12345', active_id='def67890'):
    tasks = {
        complete_id: {'train': [], 'test': [{'input': [[0]]}]},
        active_id: {'train': [], 'test': [{'input': [[1]]}]},
    }
    write_json(control / 'bundle/PLAN.json', {
        'task_ids': list(tasks), 'query_count': 2, 'concurrency': 2,
    })
    write_json(control / 'bundle/challenges.json', tasks)
    write_json(control / 'ACTIVE_TAIL_TOKENS.json', {
        'schema': 'opencode-rlm-active-tail-tokens-v1',
        'status': 'available',
        'observed_unix': 1234.0,
        'synced_unix': 1235.0,
        'deduplication_key': 'sessionID+part.id',
        'usage_definition': 'input+output; cache read/write reported separately',
        'requested_task_ids': [active_id],
        'tasks': [
            {
                'task_id': complete_id, 'status': 'available',
                'unique_step_count': 1,
                'trace_mtime_unix': 1233.0,
                'usage': {'prompt': 100, 'completion': 10, 'total': 110,
                          'reasoning': 0, 'cache_read': 4, 'cache_write': 1},
            },
            {
                'task_id': active_id, 'status': 'available',
                'unique_step_count': 2,
                'trace_mtime_unix': 1234.5,
                'usage': {'prompt': 20, 'completion': 5, 'total': 25,
                          'reasoning': 0, 'cache_read': 7, 'cache_write': 2},
            },
        ],
    })
    write_json(tmp_path / 'data/arc-agi-2_evaluation_solutions.json', {
        complete_id: [[[1]]], active_id: [[[9]]],
    })
    write_json(archive / 'pilot/submission.json', {
        complete_id: [{'attempt_1': [[1]], 'attempt_2': None}],
    })
    write_json(archive / 'pilot/records.json', {'records': [
        {'task_id': complete_id, 'test_index': 0,
         'attempt_1': [[1]], 'attempt_2': None,
         'stages': [{'name': 'solver', 'usage': {
             'prompt_tokens': 10, 'completion_tokens': 4, 'total_tokens': 14,
         }}]},
    ]})
    (archive / 'pilot/scratch' / f'scratch_{complete_id}').mkdir(parents=True)
    (archive / 'pilot/scratch' / f'scratch_{active_id}').mkdir(parents=True)
    (archive / 'STARTED').parent.mkdir(parents=True, exist_ok=True)
    (archive / 'STARTED').write_text('started')
    return tasks


def test_active_tail_native_extractor_deduplicates_session_and_part_without_content(tmp_path):
    root = tmp_path / 'remote'
    trace = root / 'pilot/scratch/scratch_abc12345/.sandbox/opencode.raw.stdout'
    trace.parent.mkdir(parents=True)
    events = [
        {'type': 'step_finish', 'sessionID': 'session-a',
         'part': {'id': 'part-a', 'tokens': {
             'input': 10, 'output': 2, 'reasoning': 1,
             'cache': {'read': 3, 'write': 4},
         }, 'text': 'prompt must never be returned'}},
        # The native stream may repeat a part during flush.  The last metadata
        # record wins, while the duplicate event is not charged twice.
        {'type': 'step_finish', 'sessionID': 'session-a',
         'part': {'id': 'part-a', 'tokens': {
             'input': 11, 'output': 3, 'reasoning': 2,
             'cache': {'read': 5, 'write': 6},
         }, 'text': 'more forbidden content'}},
        {'type': 'step_finish', 'sessionID': 'session-a',
         'part': {'id': 'part-b', 'tokens': {
             'input': 7, 'output': 1, 'reasoning': 0,
             'cache': {'read': 1, 'write': 0},
         }}},
    ]
    trace.write_text('\n'.join(json.dumps(event) for event in events) + '\n')
    result = subprocess.run(
        [sys.executable, '-', str(root), 'abc12345'],
        input=observer._ACTIVE_TAIL_REMOTE_SCRIPT.encode(),
        stdout=subprocess.PIPE, check=True,
    )
    payload = json.loads(result.stdout)
    item = payload['tasks'][0]
    assert item['status'] == 'available'
    assert item['unique_step_count'] == 2
    assert item['duplicate_step_events'] == 1
    assert item['usage']['prompt'] == 18
    assert item['usage']['completion'] == 4
    assert item['usage']['total'] == 22
    assert item['usage']['cache_read'] == 6
    assert item['usage']['cache_write'] == 6
    assert 'forbidden' not in json.dumps(payload)


def test_active_tail_is_lower_bound_and_completed_record_wins(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_exploratory_random_eval15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_exploratory_random_eval15_20260907'
    _active_tail_fixture(tmp_path, control, archive)
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()
    rows = {row['task_id']: row for row in snapshot['rows']}
    # The complete task's native 110-token tail is ignored; its final record
    # remains the sole source of its 14 measured tokens.
    assert rows['abc12345']['root_tokens'] == {'prompt': 10, 'completion': 4, 'total': 14}
    assert rows['abc12345']['root_tokens_source'] == 'completed_record'
    assert rows['def67890']['root_tokens'] == {'prompt': 20, 'completion': 5, 'total': 25}
    assert rows['def67890']['root_tokens_source'] == 'active_step_finish'
    assert snapshot['tokens']['completed_subtotal']['total'] == 14
    assert snapshot['tokens']['active_tail_subtotal']['total'] == 25
    assert snapshot['tokens']['active_tail_subtotal']['cache_read'] == 7
    assert snapshot['tokens']['active_tail_subtotal']['cache_write'] == 2
    assert snapshot['tokens']['total'] == 39
    assert snapshot['tokens_per_completed_task'] == 14
    assert snapshot['tokens_per_admitted_task_lower_bound'] == 19.5
    assert snapshot['tokens']['active_tail']['observed_unix'] == 1234.0
    assert snapshot['tokens']['active_tail']['incomplete'] is True


def test_active_tail_and_partial_record_are_not_added_twice(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_exploratory_random_eval15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_exploratory_random_eval15_20260907'
    task_id = 'abc12345'
    write_json(control / 'bundle/PLAN.json', {'task_ids': [task_id], 'query_count': 2})
    write_json(control / 'bundle/challenges.json', {
        task_id: {'train': [], 'test': [{'input': [[0]]}, {'input': [[1]]}]},
    })
    write_json(tmp_path / 'data/arc-agi-2_evaluation_solutions.json', {task_id: [[[1]], [[2]]]})
    write_json(archive / 'pilot/records.json', {'records': [
        {'task_id': task_id, 'test_index': 0,
         'stages': [{'name': 'solver', 'usage': {
             'prompt_tokens': 50, 'completion_tokens': 10, 'total_tokens': 60,
         }}]},
    ]})
    write_json(control / 'ACTIVE_TAIL_TOKENS.json', {
        'schema': 'opencode-rlm-active-tail-tokens-v1', 'status': 'available',
        'observed_unix': 10.0, 'requested_task_ids': [task_id],
        'tasks': [{'task_id': task_id, 'status': 'available', 'unique_step_count': 2,
                   'usage': {'prompt': 80, 'completion': 20, 'total': 100,
                             'reasoning': 0, 'cache_read': 0, 'cache_write': 0}}],
    })
    (archive / 'STARTED').parent.mkdir(parents=True, exist_ok=True)
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()
    row = snapshot['rows'][0]
    assert row['root_tokens'] == {'prompt': 80, 'completion': 20, 'total': 100}
    assert row['root_tokens_source'] == 'active_step_finish_preferred_overlapping_record'
    assert snapshot['tokens']['active_tail_subtotal']['total'] == 100
    assert snapshot['tokens']['unfinished_record_subtotal']['total'] == 0
    assert snapshot['tokens']['total'] == 100


def test_missing_active_tail_is_unavailable_not_zero(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_exploratory_random_eval15_20260907'
    archive = tmp_path / 'archive' / 'opencode_rlm_exploratory_random_eval15_20260907'
    tasks = {'abc12345': {'train': [], 'test': [{'input': [[0]]}]}}
    write_json(control / 'bundle/PLAN.json', {'task_ids': list(tasks), 'query_count': 1})
    write_json(control / 'bundle/challenges.json', tasks)
    write_json(tmp_path / 'data/arc-agi-2_evaluation_solutions.json', {'abc12345': [[[1]]]})
    write_json(archive / 'pilot/records.json', {'records': []})
    write_json(control / 'ACTIVE_TAIL_TOKENS.json', {
        'schema': 'opencode-rlm-active-tail-tokens-v1',
        'status': 'unavailable', 'observed_unix': 99.0,
        'requested_task_ids': ['abc12345'], 'tasks': [],
    })
    (archive / 'STARTED').parent.mkdir(parents=True, exist_ok=True)
    (archive / 'STARTED').write_text('started')
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'CONTROL', control)
    monkeypatch.setattr(observer, 'ARCHIVE', archive)

    snapshot = observer.snapshot()
    row = snapshot['rows'][0]
    assert row['root_tokens'] == {'prompt': None, 'completion': None, 'total': None}
    assert row['root_tokens_available'] is False
    assert row['root_tokens_source'] == 'unavailable'
    assert snapshot['tokens']['total'] is None
    assert snapshot['tokens']['active_tail']['missing_or_unavailable_tasks'] == ['abc12345']
    assert snapshot['tokens']['active_tail']['incomplete'] is True
