import hashlib
import json

import pytest

from scripts.audit_opencode_inline_feedback_wire_20260914 import audit


SOURCE_HASH = 'a' * 64


def _write_request(root, sequence, messages, *, complete=True, forwarded_messages=None):
    folder = root / f'{sequence:06d}_post_test'
    folder.mkdir()
    received = json.dumps({'messages': messages}).encode()
    forwarded = json.dumps({'messages': forwarded_messages or messages}).encode()
    received_hash = hashlib.sha256(received).hexdigest()
    forwarded_hash = hashlib.sha256(forwarded).hexdigest()
    (folder / 'request.body').write_bytes(received)
    if forwarded != received:
        (folder / 'forwarded_request.body').write_bytes(forwarded)
    request_meta = {
        'sequence': sequence, 'path': '/v1/chat/completions',
        'started_unix': float(sequence), 'headers': [['x-session-id', 'session-1']],
        'body_sha256': received_hash,
    }
    result_meta = {
        'request_body_sha256': received_hash,
        'upstream_status': 200, 'complete': complete,
    }
    if forwarded != received:
        request_meta['forwarded_body_sha256'] = forwarded_hash
        result_meta['forwarded_body_sha256'] = forwarded_hash
    (folder / 'request.json').write_text(json.dumps(request_meta))
    (folder / 'result.json').write_text(json.dumps(result_meta))
    return folder


def test_counts_only_model_forwarded_completed_unique_feedback(tmp_path):
    prior = [{'role': 'assistant', 'tool_calls': [
        {'id': 'call-1', 'function': {'name': 'write',
                                   'arguments': '{"filePath":"/workspace/solver.py"}'}}]},
             {'role': 'tool', 'tool_call_id': 'call-1', 'content': 'File written.'}]
    amended = [prior[0], {'role': 'tool', 'tool_call_id': 'call-1',
                          'content': f'File written.\nHOST_TRAIN_VERIFY source_sha256={SOURCE_HASH} status=fail\nTraining mismatch.'}]
    _write_request(tmp_path, 1, prior, forwarded_messages=amended)
    _write_request(tmp_path, 2, amended)  # Retained context, same exposure.
    _write_request(tmp_path, 3, amended, complete=False)
    result = audit(tmp_path)
    assert result['request_count'] == 3
    assert result['diagnostic_occurrences_in_forwarded_requests'] == 3
    assert result['distinct_first_exposures_with_completed_upstream_200'] == 1
    assert result['first_exposure_statuses'] == {'fail': 1}
    assert result['invalid_tool_linkage_count'] == 0
    assert result['first_exposures'][0]['tool_targets_solver_py'] is True
    assert result['first_exposures'][0]['original_tool_output_chars'] == len('File written.\n')
    assert result['diagnostic_occurrences_without_completed_upstream_200'] == 1


def test_rejects_tampered_forwarded_request(tmp_path):
    folder = _write_request(tmp_path, 1, [{'role': 'user', 'content': 'hello'}])
    (folder / 'forwarded_request.body').write_text('{}')
    with pytest.raises(ValueError, match='forwarded request hash mismatch'):
        audit(tmp_path)


def test_accepts_normal_unrewritten_completed_request(tmp_path):
    _write_request(tmp_path, 1, [{'role': 'user', 'content': 'hello'}])
    result = audit(tmp_path)
    assert result['request_count'] == 1
    assert result['distinct_first_exposures_with_completed_upstream_200'] == 0
