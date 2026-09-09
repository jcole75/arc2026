import json
from scripts.dispatch_original_after_shadow_20260909 import shadow_state


def test_waits_for_terminal_even_if_completed_present(tmp_path):
    (tmp_path / 'COMPLETED').touch()
    assert shadow_state(tmp_path) == 'waiting'


def test_requires_successful_bound_result(tmp_path):
    (tmp_path / 'TERMINAL').touch()
    (tmp_path / 'COMPLETED').touch()
    assert shadow_state(tmp_path) == 'unavailable'
    result = {'status': 'complete', 'run_id': 'wrong'}
    (tmp_path / 'RESULT.json').write_text(json.dumps(result))
    assert shadow_state(tmp_path) == 'unavailable'
    result['run_id'] = 'opencode_task_triage_development15_20260909_shadow_screen_v3'
    (tmp_path / 'RESULT.json').write_text(json.dumps(result))
    assert shadow_state(tmp_path) == 'ready'
    (tmp_path / 'FAILED').touch()
    assert shadow_state(tmp_path) == 'failed'
