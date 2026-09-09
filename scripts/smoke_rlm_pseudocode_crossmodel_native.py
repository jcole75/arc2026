#!/usr/bin/env python3
"""Real native teacher/helper and two coders; scripted CPU endpoints, no GPUs."""
from __future__ import annotations

import argparse
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import signal
import threading

from smoke_rlm_pseudocode_coder_native import Endpoint, SOURCE, TASK, TEXT, evaluator, smoke_args
from opencode_rlm_pseudocode_handoff import build_handoff, write_handoff
from run_nvarc_opencode_fallback import bind_pseudocode_handoff
from run_opencode_rlm_pseudocode_teacher import run_teacher_task


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def start_endpoint(root, model, calls=None, helpers=False):
    root.mkdir()
    server = ThreadingHTTPServer(('127.0.0.1', 0), Endpoint)
    server.root, server.model, server.requests = root, model, []
    server.allow_helpers = helpers
    if calls is not None:
        server.calls = calls
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f'http://127.0.0.1:{server.server_address[1]}'


def stop_endpoint(server, thread):
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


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
    calls = [
        ('bash', {'command': "python3 arc_training_repl.py <<'PY'\nprint(len(train), train[0]['input'])\nPY",
                  'description': 'Inspect supplied training input through persistent REPL'}),
        ('bash', {'command': "python3 arc_training_repl.py <<'PY'\nprint(llm_query('Describe the row transformation', train[0]))\nPY",
                  'description': 'Ask a helper about one supplied training example'}),
        ('write', {'filePath': '/workspace/pseudocode.txt', 'content': TEXT}),
    ]
    teacher_model = 'synthetic-teacher-27'
    server, thread, endpoint = start_endpoint(root / 'teacher-http', teacher_model, calls, True)
    try:
        teacher_args = argparse.Namespace(output=root / 'teacher', base_url=endpoint,
            model_id=teacher_model, seed=20260909, board_encoding='digits', variant='xhigh',
            opencode_bin=args.opencode_bin, bwrap_bin=args.bwrap_bin,
            sandbox_network_mode='isolated', opencode_sandbox=True)
        result = run_teacher_task('abcdef12', TASK, teacher_args, protocol=evaluator)
        if result['status'] != 'complete':
            raise RuntimeError(f'Teacher failed: {result.get("error")}')
        workspace = Path(result['workspace'])
        if json.loads((workspace / 'arc_data.json').read_text()) != {'train': TASK['train']}:
            raise RuntimeError('Teacher workspace is not training-only')
        helper_events = [json.loads(line) for line in (workspace / 'rlm_calls.jsonl').read_text().splitlines()]
        helper = next(x for x in helper_events if x.get('event') == 'finished')
        if not helper.get('complete_answer_delivered') or helper.get('content') != TEXT:
            raise RuntimeError('Native helper did not deliver its scripted response')
        settings_path = root / 'teacher/abcdef12/settings.json'
        settings = json.loads(settings_path.read_text())
        text = Path(result['teacher_artifact']['path']).read_text()
        write_handoff(handoff, build_handoff(panel, {'abcdef12': text},
            teacher_model_family='synthetic-27', teacher_model_id=teacher_model,
            teacher_endpoint=endpoint, seed=20260909,
            prompt_sha256=settings['prompt_sha256'],
            rlm_config_sha256=digest(workspace / 'rlm_config.json'),
            helper_journal_sha256=[digest(workspace / 'rlm_calls.jsonl')],
            teacher_records_sha256=digest(root / 'teacher/abcdef12/result.json'),
            query_inputs_visible_to_teacher=True))
        teacher_receipt = {'requests': len(server.requests),
            'root_requests': server.root_request_count,
            'request_models': sorted({r.get('model') for r in server.requests}),
            'helper_answer_delivered': True, 'pseudocode_matches_fixture': text == TEXT,
            'status': result['status'], 'protected_fixture_mutations': result['protected_fixture_mutations']}
    finally:
        stop_endpoint(server, thread)
    coders, prompts = [], []
    for model in ['synthetic-coder-27', 'synthetic-coder-9']:
        arm = root / model
        server, thread, endpoint = start_endpoint(arm, model)
        try:
            config = smoke_args(arm, panel, handoff, model, endpoint, args.opencode_bin, args.bwrap_bin)
            bind_pseudocode_handoff(config, {'abcdef12': TASK})
            rows = evaluator.evaluate_code_only_task('abcdef12', TASK,
                [{'test_index': 0, 'empty_slots': ['attempt_1', 'attempt_2']}], args=config)
            (arm / 'records.json').write_text(json.dumps(rows, indent=2))
            row = rows[0]
            prompts.append(row['prompt'])
            trace = row['tool_trace']
            coder = {'model': model, 'requests': len(server.requests),
                'request_models': sorted({r.get('model') for r in server.requests}),
                'handoff_sha256': config.pseudocode_handoff_sha256,
                'native_tools': [call.get('name') for call in trace],
                'all_tools_completed': all(call.get('status') == 'completed' for call in trace),
                'native_training_verifier_passed': any(call.get('name') == 'bash'
                    and 'TRAINING_ONLY_VERIFICATION=true' in (call.get('output') or '') for call in trace),
                'source_matches_fixture': (arm / 'scratch/scratch_abcdef12/solver.py').read_text() == SOURCE,
                'protocol_clean': row['audit'].get('protocol_clean'),
                'prediction_matches_synthetic_transform': row.get('attempt_1') == [[4, 3]]}
            coder['passed'] = (coder['requests'] == 4 and coder['request_models'] == [model]
                and coder['native_tools'] == ['read', 'write', 'bash'] and coder['all_tools_completed']
                and coder['native_training_verifier_passed'] and coder['source_matches_fixture']
                and coder['protocol_clean'] is True and coder['prediction_matches_synthetic_transform'])
            coders.append(coder)
        finally:
            stop_endpoint(server, thread)
    passed = (teacher_receipt['requests'] == 5 and teacher_receipt['root_requests'] == 4
        and teacher_receipt['request_models'] == [teacher_model] and teacher_receipt['pseudocode_matches_fixture']
        and teacher_receipt['protected_fixture_mutations'] == []
        and all(c['passed'] for c in coders) and prompts[0] == prompts[1]
        and coders[0]['handoff_sha256'] == coders[1]['handoff_sha256'])
    receipt = {'schema': 'rlm-pseudocode-crossmodel-native-smoke-v1', 'passed': passed,
        'native_teacher_and_helper_exercised': True, 'identical_coder_prompts': prompts[0] == prompts[1],
        'teacher': teacher_receipt, 'coders': coders, 'gpu_requests': 0,
        'official_score_claimed': False, 'synthetic_endpoint_responses': True,
        'outer_cpu_watchdog_seconds': 120, 'opencode_sha256': digest(Path(args.opencode_bin))}
    (root / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    if not passed:
        raise SystemExit('Native cross-model smoke failed')


if __name__ == '__main__':
    def expired(*_args):
        raise TimeoutError('Scripted CPU smoke watchdog expired')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(120)
    try:
        main()
    finally:
        signal.alarm(0)
        evaluator.harness.terminate_active_opencode_process_groups(signal.SIGTERM)
