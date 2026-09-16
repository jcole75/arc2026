#!/usr/bin/env python3
"""CPU-only OpenCode tool-visibility smoke against a synthetic local model.

It tests whether permission rules change the forwarded tool schema. It does not
run ARC inference, access query labels, or claim a score/time improvement.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modules.opencode_arc_efficiency import prune_observed_unused_tools  # noqa: E402

OUTPUT = ROOT / 'docs/experiments/opencode_local_tool_permission_smoke_20260914.json'
PRUNED = ('skill', 'task', 'todowrite', 'todoread', 'grep', 'glob', 'question')


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get('Content-Length', '0')))
        self.server.requests.append(json.loads(body))  # type: ignore[attr-defined]
        created = int(time.time())
        chunks = [
            {'id': 'chatcmpl-mock', 'object': 'chat.completion.chunk', 'created': created,
             'model': 'mock', 'choices': [{'index': 0,
                 'delta': {'role': 'assistant', 'content': 'Done.'}, 'finish_reason': None}]},
            {'id': 'chatcmpl-mock', 'object': 'chat.completion.chunk', 'created': created,
             'model': 'mock', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]},
        ]
        payload = (''.join('data: ' + json.dumps(item) + '\n\n' for item in chunks)
                   + 'data: [DONE]\n\n').encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        payload = b'{"data":[]}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args) -> None:
        pass


def run_mode(root: Path, mode: str, endpoint: str, requests: list[dict]) -> dict:
    workspace = root / mode
    workspace.mkdir()
    permission = {'*': 'allow', 'webfetch': 'deny', 'websearch': 'deny'}
    if mode == 'pruned':
        permission.update({tool: 'deny' for tool in PRUNED})
    config = {
        'model': 'llama.cpp/mock',
        'provider': {'llama.cpp': {'npm': '@ai-sdk/openai-compatible',
            'name': 'local synthetic model', 'options': {'baseURL': endpoint + '/v1'},
            'models': {'mock': {'name': 'mock',
                'limit': {'context': 65536, 'output': 1024}}}}},
        'permission': permission,
    }
    (workspace / 'opencode.json').write_text(json.dumps(config))
    if mode == 'unused_only':
        prune_observed_unused_tools(workspace)
        permission = json.loads((workspace / 'opencode.json').read_text())['permission']
    env = os.environ.copy()
    env.update({
        'XDG_CONFIG_HOME': str(root / 'config'),
        'XDG_DATA_HOME': str(root / 'data'),
        'XDG_CACHE_HOME': str(root / 'cache'),
        'OPENCODE_DISABLE_AUTOUPDATE': '1',
    })
    before = len(requests)
    process = subprocess.run(
        ['opencode', 'run', '--pure', '--dir', str(workspace), '--model',
         'llama.cpp/mock', '--format', 'json', 'Say done.'],
        cwd=workspace, env=env, text=True, capture_output=True, timeout=35,
    )
    if process.returncode:
        raise RuntimeError(f'{mode}: OpenCode exited {process.returncode}: '
                           f'{process.stdout[-600:]} {process.stderr[-600:]}')
    captured = requests[before:]
    root_requests = [request for request in captured if request.get('tools')]
    if len(root_requests) != 1:
        raise RuntimeError(f'{mode}: expected exactly one root request; got {len(root_requests)}')
    names = [tool.get('function', {}).get('name') for tool in root_requests[0]['tools']]
    return {'captured_post_count': len(captured), 'root_request_count': len(root_requests),
            'forwarded_tool_names': names, 'permission': permission}


def main() -> None:
    version = subprocess.check_output(['opencode', '--version'], text=True).strip()
    with tempfile.TemporaryDirectory(prefix='arc-tool-permission-smoke-') as temp:
        root = Path(temp)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.requests = []  # type: ignore[attr-defined]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f'http://127.0.0.1:{server.server_port}'
            baseline = run_mode(root, 'baseline', endpoint, server.requests)
            unused_only = run_mode(root, 'unused_only', endpoint, server.requests)
            pruned = run_mode(root, 'pruned', endpoint, server.requests)
        finally:
            server.shutdown()
            thread.join(timeout=5)
    if (set(baseline['forwarded_tool_names']) !=
            {'bash', 'edit', 'glob', 'grep', 'read', 'skill', 'task', 'todowrite', 'write'}
            or set(unused_only['forwarded_tool_names']) !=
            {'bash', 'edit', 'glob', 'read', 'task', 'write'}
            or set(pruned['forwarded_tool_names']) != {'bash', 'edit', 'read', 'write'}):
        raise RuntimeError('local OpenCode tool-visibility mechanism differs from expectation')
    OUTPUT.write_text(json.dumps({
        'schema': 'opencode-local-tool-permission-smoke-v2',
        'status': 'synthetic_local_payload_verified_no_arc_inference',
        'opencode_version': version,
        'baseline': baseline, 'unused_only': unused_only, 'pruned': pruned,
        'caveat': ('The GH200 frozen bundles use OpenCode 1.18.23, not this local version. '
                   'Verify the actual forwarded payload in a GH200 treatment before comparing scores.'),
    }, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
