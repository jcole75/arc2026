from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from eval_opencode_precommit_reconcile_arc2 import _direct_chat_stage


def test_timeout_retains_reasoning_for_code_stage():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert payload['stream'] and payload['stream_options']['include_usage']
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
            event = {'choices': [{'delta': {'reasoning_content': 'Count the enclosed objects.'}}]}
            self.wfile.write(('data: ' + json.dumps(event) + '\n\n').encode()); self.wfile.flush()
            time.sleep(.3)
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        result = _direct_chat_stage(name='analysis', prompt='test',
            args=SimpleNamespace(base_url=f'http://127.0.0.1:{server.server_port}', model_id='test', stream_stages=True),
            thinking_budget=24576, max_tokens=32768, timeout_s=.1)
        assert result['reasoning'] == 'Count the enclosed objects.'
        assert result['model_result']['finish_reason'] == 'interrupted'
        assert result['model_result']['usage_incomplete'] is True
        assert result['model_result']['usage'] == {}
        assert result['seconds'] < .25
    finally:
        server.shutdown(); server.server_close(); thread.join()
