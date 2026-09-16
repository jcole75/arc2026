#!/usr/bin/env python3
"""Real OpenCode + bubblewrap smoke with a synthetic endpoint (no GPU use)."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from src.modules import opencode_arc_efficiency as efficiency
from src.modules import opencode_arc_runner as harness
import eval_opencode_precommit_reconcile_arc2 as evaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opencode-bin', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exercise-recovery', action='store_true')
    cli = parser.parse_args()
    cli.output.mkdir(parents=True, exist_ok=False)
    requests = []
    recovered_calls = []
    commands = ["python3 arc_training_repl.py <<'PY'\nshow_pair(0)\nPY",
                "cat > solver.py <<'PY'\ndef transform(grid):\n    return [row[::-1] for row in grid]\nPY\npython3 tests.py"]
    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(payload)
            # Hidden title/summary calls may have no tools; return plain text.
            tool_messages = [m for m in payload.get('messages', []) if m.get('role') == 'tool']
            count = len(tool_messages)
            thinking = payload.get('chat_template_kwargs', {}).get('enable_thinking')
            if cli.exercise_recovery and payload.get('tools') and thinking is not True:
                command = "printf 'unchanged observation\\n'"
                index = 1000 + len(requests)
            else:
                if cli.exercise_recovery and payload.get('tools'):
                    count = len(recovered_calls)
                    recovered_calls.append(payload)
                command = commands[count] if count < len(commands) else None
                index = count
            if payload.get('tools') and command is not None:
                delta = {'role': 'assistant', 'tool_calls': [{'index': 0, 'id': f'call_{index}',
                    'type': 'function', 'function': {'name': 'bash', 'arguments': json.dumps(
                        {'command': command, 'description': 'Synthetic training-only smoke'})}}]}
                finish = 'tool_calls'
            else:
                delta = {'role': 'assistant', 'content': 'Training verified; solver saved.'}
                finish = 'stop'
            common = {'id': 'smoke', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': 'synthetic'}
            chunks = [{**common, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                      {**common, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}],
                       'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}]
            body = ''.join('data: ' + json.dumps(c) + '\n\n' for c in chunks) + 'data: [DONE]\n\n'
            data = body.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    server = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    args = SimpleNamespace(scratch_root=cli.output / 'scratch', base_url=f'http://127.0.0.1:{server.server_address[1]}',
        model_id='synthetic', opencode_variant='xhigh', context_size=65536, output_limit=32768,
        stage_timeout=60, opencode_bin=cli.opencode_bin, bwrap_bin='/usr/bin/bwrap', opencode_sandbox=True,
        sandbox_network_mode='isolated', prompt_only_test_inputs=True, rlm_training_context=True,
        disable_runtime_recovery=True, disable_direct_candidates=True, code_delivery_reserve_seconds=0,
        solver_tool_first=False, code_only_phase2_prompt=False, post_code_second_candidate=False,
        solver_use_precommit_reasoning=False, arc_efficiency_profile='arc_v1', stop_on_training_pass=True,
        autonomous_artifact_contract=True)
    task = {'train': [{'input': [[1, 2]], 'output': [[2, 1]]}], 'test': [{'input': [[8, 9]]}]}
    if cli.exercise_recovery:
        install = efficiency.install
        def install_with_nonthinking(workspace, args):
            receipt = install(workspace, args)
            path = workspace / 'opencode.json'
            config = json.loads(path.read_text())
            config['agent']['build'].setdefault('options', {})['chat_template_kwargs'] = {'enable_thinking': False}
            path.write_text(json.dumps(config))
            return receipt
        efficiency.install = install_with_nonthinking
    try:
        result = evaluator.evaluate_code_only_task('abcdef12', task,
            [{'test_index': 0, 'empty_slots': ['attempt_1', 'attempt_2']}], args=args)
    finally:
        server.shutdown()
        server.server_close()
        (cli.output / 'requests.json').write_text(json.dumps(requests, indent=2))
    (cli.output / 'result.json').write_text(json.dumps(result, indent=2))
    roots = [r for r in requests if r.get('tools')]
    assert roots, result
    first = roots[0]
    advertised = {t['function']['name'] for t in first['tools']}
    assert advertised == {'bash', 'read', 'write', 'edit'}, advertised
    system = '\n'.join(str(m['content']) for m in first['messages'] if m['role'] == 'system')
    assert 'You solve ARC grid transformations autonomously.' in system
    assert 'software engineering' not in system.lower(), system
    assert 'show_pair' in system
    scratch = cli.output / 'scratch/scratch_abcdef12'
    journal = (scratch / 'training_repl_journal.jsonl').read_text()
    assert '0 input 1x2' in journal and '12' in journal
    assert 'row[::-1]' in (scratch / 'solver.py').read_text()
    assert result and all(r['training_ok_final'] for r in result), result
    if cli.exercise_recovery:
        assert result[0]['stages'][0]['model_result']['observation_recoveries'], result
        assert recovered_calls
        assert json.loads((scratch / 'opencode.json').read_text())['agent']['build']['options']['chat_template_kwargs']['enable_thinking'] is False
    receipt = {'status': 'passed', 'gpu_calls': 0, 'opencode_bin': cli.opencode_bin,
               'root_requests': len(roots), 'tools': sorted(advertised),
               'system_characters': len(system), 'task_characters': len(str(first['messages'][-1]['content'])),
               'tool_schema_characters': len(json.dumps(first['tools'])),
               'training_verified': True, 'generic_swe_prompt_replaced': True,
               'same_session_thinking_recovery_tested': cli.exercise_recovery}
    (cli.output / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
