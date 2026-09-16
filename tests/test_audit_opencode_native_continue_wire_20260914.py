import hashlib
import json

from scripts.arc_opencode_compaction_continue import ARC_CONTINUE, DEFAULT_CONTINUE
from scripts.audit_opencode_native_continue_wire_20260914 import audit


def captured_request(root, sequence, continuation, *, complete=True, quoted=False):
    folder = root / f'{sequence:06d}'
    folder.mkdir()
    body = json.dumps({'messages': [
        {'role': 'system', 'content': 'ARC system'},
        {'role': 'user', 'content': (
            f'Summary and next action. {continuation}' if quoted else continuation)},
    ]}).encode()
    digest = hashlib.sha256(body).hexdigest()
    (folder / 'request.body').write_bytes(body)
    (folder / 'request.json').write_text(json.dumps({
        'body_sha256': digest, 'path': '/v1/chat/completions',
        'sequence': sequence, 'started_unix': float(sequence),
        'headers': [['x-session-id', 'session-1']],
    }))
    (folder / 'result.json').write_text(json.dumps({
        'request_body_sha256': digest, 'complete': complete,
        'upstream_status': 200 if complete else None,
    }))


def test_counts_forwarded_replacement_without_inflating_history_repeats(tmp_path):
    captured_request(tmp_path, 1, ARC_CONTINUE)
    captured_request(tmp_path, 2, ARC_CONTINUE)
    result = audit(tmp_path)
    assert result['request_count'] == 2
    assert result['completed_200_by_text'] == {'arc_replacement': 2}
    assert result['completed_200_exact_by_text'] == {'arc_replacement': 2}
    assert result['first_exposures_by_text'] == {'arc_replacement': 1}
    assert result['first_exact_exposures_by_text'] == {'arc_replacement': 1}
    assert result['first_exact_exposures'][0]['exact_text_part'] is True
    assert result['first_exposures'][0]['session_id'] == 'session-1'


def test_incomplete_upstream_does_not_count_as_model_exposure(tmp_path):
    captured_request(tmp_path, 1, DEFAULT_CONTINUE, complete=False)
    result = audit(tmp_path)
    assert result['completed_200_occurrences'] == 0
    assert result['first_session_position_exposures'] == 0


def test_quoted_marker_is_not_exact_synthetic_instruction(tmp_path):
    captured_request(tmp_path, 1, ARC_CONTINUE, quoted=True)
    result = audit(tmp_path)
    assert result['completed_200_by_text'] == {'arc_replacement': 1}
    assert result['completed_200_exact_by_text'] == {}
    assert result['first_exact_exposures_by_text'] == {}
    assert result['first_exact_exposures'] == []
