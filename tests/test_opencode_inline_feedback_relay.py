"""The optional feedback relay is separate from the commit/escrow path."""
import hashlib
import json
import socket

from src.modules.opencode_arc_runner import LocalModelRelay
from tests.test_opencode_inline_feedback_http import request as http_request


def request(path, payload):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(2)
        client.connect(str(path))
        client.sendall(json.dumps(payload).encode() + b'\n')
        chunks = []
        while chunk := client.recv(4096):
            chunks.append(chunk)
    return json.loads(b''.join(chunks))


def test_feedback_relay_is_optional_source_bound_and_separate(tmp_path):
    seen = []
    def verify(source):
        seen.append(source)
        return {'status': 'pass', 'source_sha256': hashlib.sha256(source).hexdigest(),
                'training_only': True}
    with LocalModelRelay('http://127.0.0.1:1', inline_feedback_handler=verify) as relay:
        assert relay.feedback_socket_path.is_socket()
        assert relay.commit_socket_path is None
        result = request(relay.feedback_socket_path, {'source': 'def transform(grid): return grid'})
        assert result['status'] == 'pass'
        assert result['training_only'] is True
        assert seen == [b'def transform(grid): return grid']


def test_feedback_relay_rejects_unbound_response_and_malformed_requests():
    with LocalModelRelay('http://127.0.0.1:1',
                         inline_feedback_handler=lambda _source: {
                             'status': 'pass', 'source_sha256': 'wrong'}) as relay:
        mismatched = request(relay.feedback_socket_path, {'source': 'source'})
        malformed = request(relay.feedback_socket_path, {'not_source': 'source'})
        assert mismatched['status'] == 'unavailable'
        assert 'hash mismatch' in mismatched['error']
        assert malformed['status'] == 'unavailable'


def test_pure_http_relay_injects_only_after_source_mutation(tmp_path):
    solver = tmp_path/'solver.py'
    solver.write_text('# stub\n')
    def verify(source):
        return {'source_sha256':hashlib.sha256(source).hexdigest(),
                'status':'pass','feedback':'ALL 1 training pairs: PASSED'}
    relay = LocalModelRelay('http://127.0.0.1:1', inline_feedback_handler=verify,
                            inline_feedback_source_path=solver)
    original = http_request()
    assert relay._inject_inline_training_feedback(original) == original
    solver.write_text('def transform(grid): return grid\n')
    amended = relay._inject_inline_training_feedback(original)
    assert amended != original
    assert b'HOST_TRAIN_VERIFY' in amended and b'status=pass' in amended
    assert relay._inject_inline_training_feedback(original) == original
    assert len(relay.inline_feedback_events) == 1
