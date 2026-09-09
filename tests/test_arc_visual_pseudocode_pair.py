import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_arc_visual_pseudocode_pair as runner


def test_matched_requests_and_real_sandbox(tmp_path):
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(payload)
            content = ('Add one to every cell.' if len(requests) % 2 else
                       '```python\ndef transform(grid):\n    return [[v+1 for v in row] for row in grid]\n```')
            body = json.dumps({'choices':[{'message':{'content':content},'finish_reason':'stop'}],
                               'usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20}}).encode()
            self.send_response(200); self.send_header('Content-Length',str(len(body))); self.end_headers()
            self.wfile.write(body)
    server = ThreadingHTTPServer(('127.0.0.1',0), Handler)
    thread = threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    task = {'train':[{'input':[[0,1]],'output':[[1,2]]}], 'test':[{'input':[[2,3]]}]}
    prompt = runner.analysis_prompt(task)
    assert 'Test output' not in prompt
    assert prompt.endswith('express it as pseudocode.')
    try:
        for visual in (False,True):
            output=tmp_path/str(visual);output.mkdir()
            args=SimpleNamespace(output=output,visual=visual,base_url=f'http://127.0.0.1:{server.server_port}',
                model_id='smoke',seed=4,bwrap_bin='/usr/bin/bwrap')
            result=runner.run_task('synthetic',task,args,time.time()+1200)
            assert result['training_ok'], result.get('error')
            assert result['candidates']==[[[3,4]]]
        assert requests[0]['messages'][0]['content']==requests[2]['messages'][0]['content'][0]['text']
        assert len(requests[2]['messages'][0]['content'])==3  # text, train pair, query input
        assert requests[1]==requests[3]  # Same code stage when analysis is identical.
        assert requests[1]['chat_template_kwargs']['enable_thinking'] is False
        assert all(request['min_p'] == 0.0 for request in requests)
    finally:
        server.shutdown();server.server_close();thread.join()


def test_integrated_correction_uses_training_feedback_and_keeps_all_costs(tmp_path, monkeypatch):
    calls = []
    def stage(**kwargs):
        calls.append(kwargs)
        content = ('Add one.' if len(calls) == 1 else
                   'def transform(grid):\n return [row[:] for row in grid]\n' if len(calls) == 2 else
                   'def transform(grid):\n return [[x+1 for x in row] for row in grid]\n')
        return {'name': kwargs['name'], 'content': content, 'reasoning': '',
                'model_result': {'usage': {'total_tokens': 10}}}
    monkeypatch.setattr(runner.protocol, '_direct_chat_stage', stage)
    task = {'train': [{'input': [[0, 1]], 'output': [[1, 2]]}], 'test': [{'input': [[7, 8]]}]}
    args = SimpleNamespace(output=tmp_path, visual=False, base_url='http://unused',
        model_id='smoke', seed=4, bwrap_bin='/usr/bin/bwrap', correction_timeout=180, code_timeout=180)
    result = runner.run_task('synthetic', task, args, time.time()+1200)
    assert result['training_ok'] and result['correction_accepted'], result.get('error')
    assert result['candidates'] == [[[8, 9]]]
    assert len(result['stages']) == 3
    assert sum(s['model_result']['usage']['total_tokens'] for s in result['stages']) == 30
    assert 'training pair 0: MISMATCH' in calls[2]['prompt']
    assert '[[7, 8]]' not in calls[2]['prompt'] and '[[8, 9]]' not in calls[2]['prompt']
