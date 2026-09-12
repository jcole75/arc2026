import hashlib
import json
import sys

from scripts import score_opencode_query_weighted as query_score
from scripts.score_opencode_query_weighted import score_checkpoint, score_submission


def test_multi_query_task_uses_output_weighted_denominator():
    challenges = {
        'one': {'test': [{'input': [[0]]}]},
        'two': {'test': [{'input': [[0]]}, {'input': [[0]]}]},
    }
    checkpoint = {
        'task_rows': [
            {'task_id': 'one', 'top1_points': 0, 'top2_points': 0},
            {'task_id': 'two', 'top1_points': 0.5, 'top2_points': 0.5},
        ],
        'official_top1_points': 0.5,
        'official_top2_points': 0.5,
    }
    reconstructed = score_checkpoint(checkpoint, challenges)
    assert reconstructed['top2_task_macro_points'] == 0.5
    assert reconstructed['top2_query_hits'] == 1
    assert reconstructed['top2_query_rate'] == 1 / 3

    solutions = {'one': [[[1]]], 'two': [[[1]], [[2]]]}
    submission = {
        'one': [{'attempt_1': [[0]], 'attempt_2': [[0]]}],
        'two': [
            {'attempt_1': [[0]], 'attempt_2': [[1]]},
            {'attempt_1': [[0]], 'attempt_2': [[0]]},
        ],
    }
    exact = score_submission(submission, challenges, solutions)
    assert exact['top1_query_hits'] == 0
    assert exact['top2_query_hits'] == 1
    assert exact['top2_query_rate'] == reconstructed['top2_query_rate']


def test_budget_censored_curve_ends_at_charged_clock(tmp_path, monkeypatch):
    control, archive = tmp_path / 'control', tmp_path / 'archive'
    checkpoint_dir = control / 'live_score/checkpoints/text'
    checkpoint_dir.mkdir(parents=True)
    pilot = archive / 'text/pilot'
    pilot.mkdir(parents=True)
    challenges = {'one': {'test': [{'input': [[0]]}]}}
    challenge_bytes = json.dumps(challenges).encode()
    (control / 'challenges.json').write_bytes(challenge_bytes)
    (control / 'PLAN.json').write_text(json.dumps({
        'run_id': 'test-run', 'challenge_sha256': hashlib.sha256(challenge_bytes).hexdigest(),
        'arms': ['text'],
    }))
    solutions = tmp_path / 'solutions.json'
    solutions.write_text(json.dumps({'one': [[[1]]]}))
    monkeypatch.setattr(query_score, 'SOLUTIONS', solutions)
    (checkpoint_dir / '0001.json').write_text(json.dumps({
        'checkpoint_unix': 1100, 'checkpoint_startup_inclusive_seconds': 100,
        'complete_tasks': 1, 'official_top1_points': 1, 'official_top2_points': 1,
        'task_rows': [{'task_id': 'one', 'top1_points': 1, 'top2_points': 1}],
    }))
    (control / 'live_score/LIVE_SCORE.json').write_text(json.dumps({
        'run_terminal': True, 'status': 'budget_censored',
        'arms': {'text': {'complete_tasks': 1, 'clock': {
            'startup_inclusive_elapsed_seconds': 3602}}},
    }))
    submission = {'one': [{'attempt_1': [[1]], 'attempt_2': [[0]]}]}
    (pilot / 'submission.json').write_text(json.dumps(submission))
    digest = hashlib.sha256(json.dumps(submission, sort_keys=True,
                                       separators=(',', ':')).encode()).hexdigest()
    (pilot / 'records.json').write_text(json.dumps({
        'metadata': {'last_checkpoint_submission_sha256': digest}}))
    (archive / 'BUDGET_RESULT.json').write_text(json.dumps({
        'run_id': 'test-run', 'status': 'budget_censored',
        'started_unix': 1000, 'actual_elapsed_seconds': 3603,
    }))

    result = query_score.once(control, archive, 'text')
    assert [(p['elapsed_seconds'], p['top2_query_hits']) for p in result['curve']] == [
        (100, 1), (3603, 1)]
    assert result['current']['terminal_status'] == 'budget_censored'
    assert result['terminal_elapsed_seconds'] == 3603


def test_watch_waits_for_queued_run_live_receipt(tmp_path, monkeypatch):
    control = tmp_path / 'control'
    calls = []

    def fake_once(_control, _archive, _arm):
        calls.append(1)
        if len(calls) == 1:
            raise FileNotFoundError(2, 'not admitted yet',
                                    str(control / 'live_score/LIVE_SCORE.json'))
        return {'run_id': 'r', 'current': None, 'run_terminal': True}

    monkeypatch.setattr(query_score, 'once', fake_once)
    monkeypatch.setattr(query_score.time, 'sleep', lambda _: None)
    monkeypatch.setattr(sys, 'argv', ['score', '--control', str(control),
                                    '--archive', str(tmp_path / 'archive'),
                                    '--arm', 'text', '--watch'])
    query_score.main()
    assert len(calls) == 2
