#!/usr/bin/env python3
"""Run the RLM isolated-relay smoke with an explicitly staged bwrap path.

The frozen RLM smoke hard-codes ``/usr/bin/bwrap`` because that is the GH200
layout.  The owned Vast host keeps the verified static bwrap binary under
``/workspace/arc-runtime``.  This copy changes only that runtime path; it
leaves the frozen bundle and its protocol tests untouched.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.modules.opencode_arc_runner import LocalModelRelay, build_opencode_sandbox_command


class Model(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert payload['messages'][1]['content'].endswith('[[1, 2]]')
        assert payload['chat_template_kwargs']['enable_thinking'] is True
        body = b'data: {"choices":[{"delta":{"content":"reverse each row"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":4,"total_tokens":16}}\n\ndata: [DONE]\n\n'
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opencode-bin', required=True)
    parser.add_argument('--bwrap-bin', required=True)
    parser.add_argument('--python-bin', default='/usr/bin/python3')
    parser.add_argument('--bundle-scripts', type=Path)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    base_url = f'http://127.0.0.1:{port}'
    with tempfile.TemporaryDirectory(prefix='arc-rlm-smoke-') as tmp:
        workspace = Path(tmp)
        (workspace/'arc_data.json').write_text(json.dumps({'train':[{'input':[[1,2]],'output':[[2,1]]}]}))
        (workspace/'rlm_config.json').write_text(json.dumps({'base_url':base_url,'model_id':'fake','deadline_unix':time.time()+45}))
        bundle_scripts = args.bundle_scripts or (
            Path(__file__).resolve().parents[1] / 'eval_out/opencode_rlm_random_eval15_20260907/bundle/scripts'
        )
        for name in ('arc_training_repl.py','arc_rlm_support.py'):
            shutil.copy2(bundle_scripts/name, workspace/name)
        budget_path = workspace.parent / (workspace.name+'-host-budget')
        with LocalModelRelay(base_url, rlm_budget_path=budget_path, rlm_deadline_unix=time.time()+45) as relay:
            command = build_opencode_sandbox_command(
                scratch_dir=workspace, relay_dir=relay.directory, model='fake', port=port,
                opencode_bin=args.opencode_bin, bwrap_bin=args.bwrap_bin, prompt='unused')
            proxy_end = max(i for i,value in enumerate(command) if value == '--')
            code = "from arc_training_repl import client; import json; print(json.dumps(client(__import__('pathlib').Path.cwd(), 'result = llm_query(\\\"describe\\\", train[0][\\\"input\\\"]); result[\\\"content\\\"]')))"
            command = command[:proxy_end+1] + [args.python_bin,'-c',code]
            result = subprocess.run(command,capture_output=True,text=True,timeout=40)
            if result.returncode:
                raise RuntimeError(result.stderr[-3000:])
            reply = json.loads(result.stdout)
            assert reply['error'] is None, reply
            assert 'reverse each row' in reply['stdout'], reply
            events = [json.loads(line) for line in (workspace/'rlm_calls.jsonl').read_text().splitlines()]
            assert events[-1]['usage']['total_tokens'] == 16
            assert (workspace/'.rlm-call-count').read_text() == '1'
            print(json.dumps({'status':'passed','isolated_bubblewrap':True,'persistent_repl':True,
                              'model_relay':True,'helper_usage_total':16,'gpu_calls':0,
                              'bwrap_bin':args.bwrap_bin}))
        budget_path.unlink(missing_ok=True)
    server.shutdown()


if __name__ == '__main__':
    main()
