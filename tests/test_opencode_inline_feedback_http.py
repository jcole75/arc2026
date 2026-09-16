"""Pure request rewriting binds feedback to a native mutation result."""
import json

from src.modules.opencode_arc_runner import inject_training_feedback_http_request


def request(name='write', *, tool_id='call_1', assistant_id=None):
    messages = [
        {'role':'user','content':'Build solver.py'},
        {'role':'assistant','content':None,'tool_calls':[
            {'id':assistant_id or tool_id,'type':'function','function':{'name':name,'arguments':'{}'}}]},
        {'role':'tool','tool_call_id':tool_id,'content':'Wrote file successfully.'},
    ]
    body = json.dumps({'model':'synthetic','messages':messages}).encode()
    return b'POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\n' + \
        f'Content-Length: {len(body)}\r\n\r\n'.encode() + body


def test_mutation_result_gets_feedback_and_valid_http_length():
    original = request()
    amended, changed = inject_training_feedback_http_request(
        original, source_sha256='a'*64,
        feedback='HOST_TRAIN_VERIFY source_sha256='+'a'*64+' status=fail')
    assert changed
    headers, body = amended.split(b'\r\n\r\n', 1)
    assert f'Content-Length: {len(body)}'.encode() in headers
    assert 'status=fail' in json.loads(body)['messages'][-1]['content']
    assert original != amended


def test_nonmutation_and_unknown_call_are_untouched():
    for original in (request('read'), request(assistant_id='different')):
        amended, changed = inject_training_feedback_http_request(
            original, source_sha256='a'*64, feedback='HOST_TRAIN_VERIFY')
        assert not changed and amended == original


def test_malformed_request_is_untouched():
    assert inject_training_feedback_http_request(b'garbage',
        source_sha256='a'*64, feedback='HOST_TRAIN_VERIFY') == (b'garbage', False)


def test_write_followed_by_read_in_same_batch_attaches_to_write():
    original = request()
    headers, body = original.split(b'\r\n\r\n', 1)
    payload = json.loads(body)
    payload['messages'][1]['tool_calls'].append({
        'id':'call_2','type':'function','function':{'name':'read','arguments':'{}'}})
    payload['messages'].append({'role':'tool','tool_call_id':'call_2','content':'Read solver.py'})
    body = json.dumps(payload).encode()
    original = headers.split(b'Content-Length:')[0] + f'Content-Length: {len(body)}'.encode() + b'\r\n\r\n' + body
    amended, changed = inject_training_feedback_http_request(original,
        source_sha256='a'*64, feedback='HOST_TRAIN_VERIFY source_sha256='+'a'*64+' status=pass')
    assert changed
    messages = json.loads(amended.split(b'\r\n\r\n', 1)[1])['messages']
    assert 'status=pass' in messages[-2]['content']
    assert messages[-1]['content'] == 'Read solver.py'
