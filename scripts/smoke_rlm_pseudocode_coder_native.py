#!/usr/bin/env python3
"""CPU-only real OpenCode coder smoke against two scripted loopback endpoints.

This checks runtime plumbing, not model capability. The teacher handoff is a
synthetic fixture; a separate native teacher smoke is required before dispatch.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import eval_opencode_precommit_reconcile_arc2 as evaluator
from run_nvarc_opencode_fallback import bind_pseudocode_handoff
from opencode_rlm_pseudocode_handoff import build_handoff, write_handoff

TASK = {'train': [{'input': [[1, 2]], 'output': [[2, 1]]}],
        'test': [{'input': [[3, 4]]}]}
TEXT = 'Reverse every row while preserving its colors and the grid dimensions.'
SOURCE = 'def transform(grid):\n    return [list(reversed(row)) for row in grid]\n'


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        body = json.dumps({'object': 'list', 'data': [{'id': self.server.model}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(payload)
        index = len(self.server.requests)
        (self.server.root / f'request-{index}.json').write_text(json.dumps(payload, indent=2))
        if payload.get('model') != self.server.model:
            self.send_error(400, 'wrong endpoint model')
            return
        calls = getattr(self.server, 'calls', [
            ('read', {'filePath': '/workspace/solver.py'}),
            ('write', {'filePath': '/workspace/solver.py', 'content': SOURCE}),
            ('bash', {'command': 'python3 tests.py', 'description': 'Verify supplied training pairs'}),
        ])
        helper = getattr(self.server, 'allow_helpers', False) and not payload.get('tools')
        if not helper:
            self.server.root_request_count = getattr(self.server, 'root_request_count', 0) + 1
        root_index = getattr(self.server, 'root_request_count', 0)
        if getattr(self.server, 'per_session_script', False):
            # Derive the next scripted action from this session's actual tool
            # results so concurrent native tasks do not share a script cursor.
            root_index = 1 + sum(m.get('role') == 'tool' for m in payload.get('messages', []))
        if helper:
            delta, finish = {'role': 'assistant', 'content': TEXT}, 'stop'
        elif root_index <= len(calls):
            name, arguments = calls[root_index - 1]
            delta = {'role': 'assistant', 'tool_calls': [{
                'index': 0, 'id': f'call_{index}', 'type': 'function',
                'function': {'name': name, 'arguments': json.dumps(arguments)}}]}
            finish = 'tool_calls'
        else:
            delta, finish = {'role': 'assistant', 'content': 'Implementation complete.'}, 'stop'
        chunk = {'id': f'synthetic-{index}', 'object': 'chat.completion.chunk',
                 'created': int(time.time()), 'model': self.server.model,
                 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]}
        terminal = {**chunk, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 10, 'total_tokens': 20}}
        body = (f'data: {json.dumps(chunk)}\n\ndata: {json.dumps(terminal)}\n\ndata: [DONE]\n\n').encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def smoke_args(root, panel, handoff, model, endpoint, opencode, bwrap):
    return SimpleNamespace(challenges=panel, pseudocode_handoff=handoff,
        single_code_only=True, airv_mode='single', scratch_root=root / 'scratch',
        base_url=endpoint, model_id=model, opencode_variant='xhigh',
        context_size=65536, output_limit=32768, stage_timeout=60,
        # This is a scripted CPU plumbing check, not a benchmark timeout policy.
        no_task_timeout=False, opencode_bin=opencode, bwrap_bin=bwrap,
        opencode_sandbox=True, sandbox_network_mode='isolated',
        prompt_only_test_inputs=True, disable_runtime_recovery=True,
        disable_direct_candidates=True, detailed_training_feedback=True,
        code_delivery_reserve_seconds=0, solver_tool_first=False,
        code_only_phase2_prompt=False, post_code_second_candidate=False,
        solver_use_precommit_reasoning=False, stop_on_training_pass=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--opencode-bin', required=True)
    parser.add_argument('--bwrap-bin', default='/usr/bin/bwrap')
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    panel, handoff = root / 'challenges.json', root / 'handoff.json'
    panel.write_text(json.dumps({'abcdef12': TASK}))
    write_handoff(handoff, build_handoff(panel, {'abcdef12': TEXT},
        teacher_model_family='synthetic-fixture', teacher_model_id='synthetic-fixture',
        teacher_endpoint='http://127.0.0.1:1', seed=20260909,
        prompt_sha256=hashlib.sha256(TEXT.encode()).hexdigest(),
        rlm_config_sha256='0' * 64, helper_journal_sha256=[],
        teacher_records_sha256='0' * 64, query_inputs_visible_to_teacher=True))
    results, first_prompts = [], []
    for model in ['synthetic-coder-27', 'synthetic-coder-9']:
        arm = root / model
        arm.mkdir()
        server = ThreadingHTTPServer(('127.0.0.1', 0), Endpoint)
        server.model, server.root, server.requests = model, arm, []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f'http://127.0.0.1:{server.server_address[1]}'
            config = smoke_args(arm, panel, handoff, model, endpoint, args.opencode_bin, args.bwrap_bin)
            bind_pseudocode_handoff(config, {'abcdef12': TASK})
            rows = evaluator.evaluate_code_only_task('abcdef12', TASK,
                [{'test_index': 0, 'empty_slots': ['attempt_1', 'attempt_2']}], args=config)
            (arm / 'records.json').write_text(json.dumps(rows, indent=2))
            row = rows[0]
            first_prompts.append(row['prompt'])
            source = (arm / 'scratch/scratch_abcdef12/solver.py').read_text()
            calls = row['tool_trace']
            result = {'model': model, 'endpoint': endpoint,
                      'requests': len(server.requests),
                      'request_models': sorted({r.get('model') for r in server.requests}),
                      'handoff_sha256': config.pseudocode_handoff_sha256,
                      'source_matches_fixture': source == SOURCE,
                      'tools': [c.get('tool') or c.get('name') for c in calls],
                      'all_tools_completed': all(c.get('status') == 'completed' for c in calls),
                      'native_training_verifier_passed': any(
                          c.get('name') == 'bash' and 'TRAINING_ONLY_VERIFICATION=true' in (c.get('output') or '')
                          for c in calls),
                      'attempt_1': row.get('attempt_1'),
                      'protocol_clean': row['audit'].get('protocol_clean')}
            result['passed'] = (source == SOURCE and row.get('attempt_1') == [[4, 3]]
                and result['protocol_clean'] is True and len(server.requests) == 4
                and result['tools'] == ['read', 'write', 'bash']
                and result['all_tools_completed'] and result['native_training_verifier_passed']
                and result['request_models'] == [model]
                and all(TEXT in json.dumps(r['messages']) for r in server.requests))
            results.append(result)
            print(json.dumps(result), flush=True)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
    receipt = {'schema': 'rlm-pseudocode-native-coder-smoke-v1',
               'passed': all(r['passed'] for r in results) and first_prompts[0] == first_prompts[1],
               'native_teacher_exercised': False, 'synthetic_teacher_fixture': True,
               'gpu_requests': 0, 'official_score_claimed': False,
               'plumbing_timeout_seconds': 60,
               'identical_coder_prompts': first_prompts[0] == first_prompts[1],
               'arms': results, 'opencode_sha256': hashlib.sha256(Path(args.opencode_bin).read_bytes()).hexdigest()}
    (root / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if not receipt['passed']:
        raise SystemExit('Native coder smoke failed; inspect retained artifacts')


if __name__ == '__main__':
    main()
