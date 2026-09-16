import json

import pytest

from scripts.summarize_opencode_repetition_recovery import summarize


def write_fixture(tmp_path):
    pilot = tmp_path / 'text/pilot'
    pilot.mkdir(parents=True)
    record = {
        'task_id': 'task', 'solver_source_final': 'def transform(grid): return grid\n',
        'training_ok_final': True, 'seconds': 10,
        'stages': [{'name': 'no_write_rescue', 'seconds': 5,
                    'model_result': {'observation_recoveries': [{'solver_sha256': 'before'}]}}],
    }
    (pilot / 'records.json').write_text(json.dumps({
        'metadata': {'last_checkpoint_submission_sha256': 'submission'},
        'records': [record, dict(record, test_index=1)],
    }))
    (tmp_path / 'HOST_SCORE.json').write_text(json.dumps({
        'run_id': 'run', 'submission_sha256': 'submission',
        'elapsed_seconds_approx': 100, 'complete_tasks': 1, 'top2_hits': 2,
        'task_rows': [{'task_id': 'task', 'query_count': 2, 'complete': True,
                       'top1_hits': 2, 'top2_hits': 2}],
    }))


def test_deduplicates_query_records(tmp_path):
    write_fixture(tmp_path)
    report = summarize(tmp_path)
    row, = report['task_rows']
    assert row['record_rows'] == 2
    assert row['recovery_count'] == 1
    assert row['host_top2_hits'] == 2


def test_rejects_mismatched_checkpoint(tmp_path):
    write_fixture(tmp_path)
    score_path = tmp_path / 'HOST_SCORE.json'
    score = json.loads(score_path.read_text())
    score['submission_sha256'] = 'later'
    score_path.write_text(json.dumps(score))
    with pytest.raises(ValueError, match='different submission checkpoints'):
        summarize(tmp_path)
