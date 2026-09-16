import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from replay_opencode_repeated_evidence_20260914 import evidence_fingerprint, replay


def _event(index, output, command='probe', tool='bash'):
    return {'type': 'tool_use', 'part': {'type': 'tool', 'tool': tool,
            'callID': str(index), 'state': {'status': 'completed',
            'input': {'command': command}, 'output': output}}}


def test_substantive_result_ignores_command_but_not_changed_output():
    result = json.dumps({'stdout': 'grid ' * 20, 'error': None})
    first = evidence_fingerprint(_event(0, result, 'probe A'))
    assert first == evidence_fingerprint(_event(1, result, 'probe B'))
    assert first != evidence_fingerprint(_event(2, result + ' changed'))
    assert evidence_fingerprint(_event(3, json.dumps({'stdout': 'short', 'error': None}))) is None
    assert evidence_fingerprint(_event(4, json.dumps({'stdout': 'grid ' * 20, 'error': 'bad'}))) is None


def test_replay_records_late_write_as_unsafe_stop(tmp_path):
    path = tmp_path / 'events.jsonl'
    output = json.dumps({'stdout': 'same substantive observation ' * 5, 'error': None})
    events = [_event(i, output, f'probe {i}') for i in range(6)]
    events.append(_event(6, 'Wrote file successfully', tool='write'))
    path.write_text(''.join(json.dumps(item) + '\n' for item in events))
    receipt = replay(path)
    assert receipt['first_substantive_result_repeat']['completed_tool'] == 6
    assert receipt['writes_after_first_trigger'] == [{'line': 7, 'completed_tool': 7}]
