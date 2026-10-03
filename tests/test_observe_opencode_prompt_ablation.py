import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import observe_opencode_prompt_ablation_20260913 as observer


def test_completed_task_ids_requires_every_query_index():
    challenges = {
        'single': {'test': [{}]},
        'multi': {'test': [{}, {}]},
        'bad': {'test': [{}, {}]},
    }
    records = [
        {'task_id': 'single'},
        {'task_id': 'multi', 'test_index': 0},
        {'task_id': 'bad', 'test_index': 0},
        {'task_id': 'bad', 'test_index': 2},
    ]
    assert observer.completed_task_ids(records, challenges) == {'single'}
    records.append({'task_id': 'multi', 'test_index': 1})
    assert observer.completed_task_ids(records, challenges) == {'single', 'multi'}


def test_observer_recovers_after_long_remote_outage(tmp_path, monkeypatch):
    run_id = 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1'
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'ARCHIVE', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['observe', '--run-id', run_id, '--unit', 'owned.service'])
    calls = []

    def mirror(_run_id, local):
        calls.append(_run_id)
        if len(calls) <= 11:
            raise OSError('temporary connection outage')
        (local / 'TERMINAL').write_text('done')

    monkeypatch.setattr(observer, 'mirror', mirror)
    monkeypatch.setattr(observer, 'capture_system_prompt', lambda *_: None)
    monkeypatch.setattr(observer, 'capture_token_summary', lambda *_: None)
    monkeypatch.setattr(observer, 'score', lambda *_: None)
    monkeypatch.setattr(observer.time, 'sleep', lambda _: None)
    monkeypatch.setattr(observer.subprocess, 'check_output', lambda *_, **__: 'inactive\n')

    observer.main()

    local = tmp_path / 'eval_out' / run_id
    # One final mirror after the inactive terminal observation closes the race
    # between the top-level TERMINAL marker and the wrapper's final receipts.
    assert len(calls) == 13
    assert not (local / 'OBSERVER_WARNING.json').exists()
    terminal = json.loads((local / 'OBSERVER_TERMINAL.json').read_text())
    assert terminal['terminal'] is True
    assert terminal['unit_state'] == 'inactive'
    assert terminal['unix'] > 0


def test_inactive_unit_does_not_end_observer_before_terminal_mirror(tmp_path, monkeypatch):
    run_id = 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1'
    monkeypatch.setattr(observer, 'ROOT', tmp_path)
    monkeypatch.setattr(observer, 'ARCHIVE', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['observe', '--run-id', run_id, '--unit', 'owned.service'])
    calls = []

    def mirror(_run_id, local):
        calls.append(_run_id)
        if len(calls) == 2:
            (local / 'TERMINAL').write_text('done')

    monkeypatch.setattr(observer, 'mirror', mirror)
    monkeypatch.setattr(observer, 'capture_system_prompt', lambda *_: None)
    monkeypatch.setattr(observer, 'capture_token_summary', lambda *_: None)
    monkeypatch.setattr(observer, 'score', lambda *_: None)
    monkeypatch.setattr(observer.time, 'sleep', lambda _: None)
    monkeypatch.setattr(observer.subprocess, 'check_output', lambda *_, **__: 'inactive\n')

    observer.main()

    local = tmp_path / 'eval_out' / run_id
    assert len(calls) == 3
    assert (local / 'OBSERVER_WAITING_FOR_TERMINAL.json').is_file()
    assert json.loads((local / 'OBSERVER_TERMINAL.json').read_text())['terminal'] is True
