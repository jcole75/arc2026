import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from scripts import observe_opencode_public_vision_current as observer


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n', encoding='utf-8')


def fixture(tmp_path: Path, *, complete=True):
    control = tmp_path / 'control'
    archive = tmp_path / 'archive'
    arm_root = archive / 'vision_public'
    challenges = {
        'task-a': {'train': [], 'test': [{'input': [[0]]}]},
        'task-b': {'train': [], 'test': [{'input': [[1]]}]},
    }
    solutions = {'task-a': [[[7]]], 'task-b': [[[8]]]}
    plan = {
        'run_id': 'vision-run', 'task_ids': list(challenges),
        'challenge_sha256': None,
        'remote_output': '/workspace/vision-run',
    }
    write_json(control / 'challenges.json', challenges)
    plan['challenge_sha256'] = hashlib.sha256(
        (control / 'challenges.json').read_bytes()
    ).hexdigest()
    write_json(control / 'PLAN.json', plan)
    solution_path = tmp_path / 'solutions.json'
    write_json(solution_path, solutions)
    guesses = {
        'task-a': [{'attempt_1': [[7]]}],
        'task-b': [{'attempt_1': [[8]]}],
    }
    if not complete:
        guesses.pop('task-b')
    write_json(arm_root / 'pilot/submission.json', guesses)
    (arm_root / 'STARTED').write_text('100\n')
    (archive / 'STARTED').write_text('100\n')
    (arm_root / 'CLOCK.json').write_text(json.dumps({
        'startup_inclusive_elapsed_seconds': 9820.39,
        'generation_exit_code': 0,
    }) + '\n')
    (arm_root / 'TERMINAL').write_text('200\n')
    (archive / 'TERMINAL').write_text('200\n')
    if complete:
        (arm_root / 'COMPLETED').write_text('200\n')
        (archive / 'COMPLETED').write_text('200\n')
    return control, archive, solution_path


def test_score_submission_only_publishes_complete_without_raw_records(tmp_path):
    control, archive, solutions = fixture(tmp_path, complete=True)
    result = observer.score_submission_only(
        control=control, archive=archive, solutions_path=solutions,
    )
    arm = result['arms']['vision_public']
    assert result['status'] == 'complete'
    assert result['all_arms_frozen'] is True
    assert arm['complete_tasks'] == 2
    assert arm['official_top1_points'] == 2.0
    assert arm['official_top2_points'] == 2.0
    assert result['submission_only_projection'] is True
    raw_submission = archive / 'vision_public/pilot/submission.json'
    assert arm['submission_file_sha256'] == hashlib.sha256(
        raw_submission.read_bytes()
    ).hexdigest()
    assert not (archive / 'vision_public/pilot/records.json').exists()


def test_score_submission_only_keeps_terminal_partial_incomplete(tmp_path):
    control, archive, solutions = fixture(tmp_path, complete=False)
    # A terminal marker without a complete task frontier must never be
    # promoted to a final score just because COMPLETED was absent/present.
    (archive / 'COMPLETED').write_text('200\n')
    result = observer.score_submission_only(
        control=control, archive=archive, solutions_path=solutions,
    )
    assert result['status'] == 'terminal_incomplete'
    assert result['all_arms_frozen'] is False
    assert result['arms']['vision_public']['complete_tasks'] == 1
    assert result['arms']['vision_public']['official_top1_points'] == 1.0


def test_preallocated_submission_rows_are_not_live_task_completion(tmp_path):
    control, archive, solutions = fixture(tmp_path, complete=True)
    (archive / 'TERMINAL').unlink()
    (archive / 'COMPLETED').unlink()
    (archive / 'vision_public/TERMINAL').unlink()
    (archive / 'vision_public/COMPLETED').unlink()
    write_json(archive / 'vision_public/pilot/submission.json', {
        'task-a': [{}], 'task-b': [{}],
    })
    result = observer.score_submission_only(
        control=control, archive=archive, solutions_path=solutions,
    )
    assert result['status'] == 'running'
    assert result['arms']['vision_public']['complete_tasks'] == 0
    assert result['arms']['vision_public']['official_top1_points'] == 0.0


def test_completed_marker_does_not_promote_empty_preallocated_task(tmp_path):
    control, archive, solutions = fixture(tmp_path, complete=True)
    write_json(archive / 'vision_public/pilot/submission.json', {
        'task-a': [{'attempt_1': [[7]]}], 'task-b': [{}],
    })
    result = observer.score_submission_only(
        control=control, archive=archive, solutions_path=solutions,
    )
    assert result['status'] == 'terminal_incomplete'
    assert result['all_arms_frozen'] is False
    assert result['arms']['vision_public']['complete_tasks'] == 1


def test_focused_file_list_excludes_large_records_journal():
    files = observer.focused_file_list()
    assert 'vision_public/pilot/submission.json' in files
    assert 'vision_public/CLOCK.json' in files
    assert 'TERMINAL' in files
    assert 'vision_public/pilot/records.json' not in files


def test_focused_sync_uses_files_from_and_bounded_artifacts(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stderr='')

    monkeypatch.setattr(observer.subprocess, 'run', fake_run)
    result = observer.focused_sync(
        remote_root='/workspace/vision-run', archive=tmp_path / 'archive',
        timeout_seconds=2,
    )
    assert result['status'] == 'ok'
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert '--files-from=-' in command
    assert '--ignore-missing-args' in command
    assert 'vision_public/pilot/records.json' not in kwargs['input']
    assert 'vision_public/pilot/submission.json' in kwargs['input']
    assert kwargs['timeout'] == 2


def test_run_once_writes_score_after_focused_sync(monkeypatch, tmp_path):
    control, archive, solutions = fixture(tmp_path, complete=True)
    monkeypatch.setattr(observer, 'focused_sync', lambda **kwargs: {
        'status': 'ok', 'files': list(observer.focused_file_list()),
    })
    result = observer.run_once(
        control=control, archive=archive, remote_root='/workspace/vision-run',
        solutions_path=solutions,
    )
    saved = json.loads((control / 'live_score/LIVE_SCORE.json').read_text())
    assert result['status'] == 'complete'
    assert saved['arms']['vision_public']['official_top2_points'] == 2.0
    assert saved['focused_sync']['status'] == 'ok'


def test_failed_sync_preserves_existing_frozen_score(monkeypatch, tmp_path):
    control, archive, solutions = fixture(tmp_path, complete=True)
    frozen = {'status': 'complete', 'generated_utc': 'frozen-receipt',
              'arms': {'vision_public': {'official_top2_points': 2.0}}}
    live_path = control / 'live_score/LIVE_SCORE.json'
    write_json(live_path, frozen)
    before = live_path.read_bytes()
    monkeypatch.setattr(observer, 'focused_sync', lambda **kwargs: {
        'status': 'error', 'error': 'remote timeout',
    })
    result = observer.run_once(
        control=control, archive=archive, remote_root='/workspace/vision-run',
        solutions_path=solutions,
    )
    assert result == frozen
    assert live_path.read_bytes() == before
