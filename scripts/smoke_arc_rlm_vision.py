#!/usr/bin/env python3
"""Exercise native OpenCode, isolated Bubblewrap, root images and host scoring with a fake model."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_opencode_precommit_reconcile_arc2 as evaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--opencode-bin', default=shutil.which('opencode'))
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=False)
    observed = []

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            observed.append(payload)
            command = "python3 - <<'PY'\nimport json\nfrom pathlib import Path\nassert not list(Path('.').rglob('*.png'))\nassert set(json.loads(Path('arc_data.json').read_text())) == {'train'}\nPath('solver.py').write_text('def transform(grid):\\n    return [row[::-1] for row in grid]\\n')\nPY\npython3 tests.py"
            if len(observed) == 1:
                delta = {'role': 'assistant', 'tool_calls': [{'index': 0, 'id': 'call_smoke',
                    'type': 'function', 'function': {'name': 'bash', 'arguments': json.dumps({
                        'command': command, 'description': 'Verify isolated workspace and implement horizontal reflection', 'timeout': 10000})}}]}
                finish = 'tool_calls'
            else:
                delta, finish = {'role': 'assistant', 'content': 'The general transformation passes training.'}, 'stop'
            chunks = [
                {'id': 'smoke', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': 'fake',
                 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                {'id': 'smoke', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': 'fake',
                 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}],
                 'usage': {'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120}},
            ]
            body = ''.join('data: ' + json.dumps(chunk) + '\n\n' for chunk in chunks).encode() + b'data: [DONE]\n\n'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    args = SimpleNamespace(
        scratch_root=options.output / 'scratch', base_url=f'http://127.0.0.1:{server.server_port}',
        model_id='fake', opencode_variant='xhigh', context_size=65536, output_limit=32768,
        stage_timeout=60, opencode_bin=str(Path(options.opencode_bin).resolve()), bwrap_bin='/usr/bin/bwrap',
        opencode_sandbox=True, sandbox_network_mode='isolated', prompt_only_test_inputs=True,
        rlm_training_context=True, rlm_vision=True, rlm_vision_cell_size=32,
        disable_runtime_recovery=True, disable_direct_candidates=True, code_delivery_reserve_seconds=0,
        solver_tool_first=False, code_only_phase2_prompt=False, post_code_second_candidate=False,
        solver_use_precommit_reasoning=False, stop_on_training_pass=True, detailed_training_feedback=True,
    )
    task = {'train': [{'input': [[1, 2]], 'output': [[2, 1]]}], 'test': [{'input': [[3, 4]]}]}
    try:
        rows = evaluator.evaluate_code_only_task('synthetic-reflection', task,
            [{'test_index': 0, 'empty_slots': ['attempt_1', 'attempt_2']}], args=args)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    (options.output / 'records.json').write_text(json.dumps(rows, indent=2) + '\n')
    image_counts = [sum(part.get('type') == 'image_url' for message in payload['messages']
        if isinstance(message.get('content'), list) for part in message['content']) for payload in observed]
    receipt = {'status': 'passed', 'native_opencode': True, 'isolated_bubblewrap': True,
        'root_image_counts': image_counts, 'host_only_query_execution': True, 'gpu_calls': 0,
        'query_pixels_in_workspace': False, 'training_verified': rows[0]['training_ok_final'],
        'host_prediction': rows[0]['attempt_1'], 'protocol_clean': rows[0]['audit']['protocol_clean']}
    assert observed and all(count == 3 for count in image_counts), receipt
    assert receipt['training_verified'] and receipt['protocol_clean'], receipt
    assert receipt['host_prediction'] == [[4, 3]], receipt
    (options.output / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
