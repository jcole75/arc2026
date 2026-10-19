#!/usr/bin/env python3
"""Multi-turn parser/telemetry acceptance, followed by a bounded native dev8 run."""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import time
import urllib.request

from pathlib import Path
from rlvr_core import MODEL, PYTHON, SETUP, digest, parse_response, write_json
from rlvr_harness_contract import HARNESS_MODEL_ID
from run_rlvr_harness_continuation_20260920 import environment, start_server, stop_owned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--panel-size', type=int, default=8)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--seconds', type=int, default=1200)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    source = args.bundle / 'harness'
    lock = (SETUP / 'gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    server = runner = None
    started = time.time()
    try:
        write_json(args.output / 'STATUS.json', {'phase': 'starting_server', 'started_unix': started})
        server = start_server(args.output, args.adapter, source, max_num_seqs=args.concurrency)
        messages = [{'role': 'user', 'content': 'Call the echo tool with text ARC. After its reply, call echo again with the returned text followed by -OK. Use tools for both calls.'}]
        tools = [{'type': 'function', 'function': {'name': 'echo', 'description': 'Return the supplied text.',
                  'parameters': {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}}}]
        total = 0
        for turn in range(2):
            payload = {'model': HARNESS_MODEL_ID, 'messages': messages, 'tools': tools,
                       'tool_choice': 'auto', 'stream': False, 'temperature': 1.0, 'top_p': 1.0,
                       'top_k': -1, 'min_p': 0, 'repetition_penalty': 1.0, 'presence_penalty': 0,
                       'frequency_penalty': 0, 'seed': 2026092306 + turn, 'max_tokens': 2048,
                       'chat_template_kwargs': {'enable_thinking': True},
                       'logprobs': True, 'top_logprobs': 0, 'return_token_ids': True,
                       'return_tokens_as_token_ids': True}
            write_json(args.output / f'probe_{turn}.request.json', payload)
            request = urllib.request.Request('http://127.0.0.1:18081/v1/chat/completions',
                        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=180) as response:
                body = response.read().decode()
            (args.output / f'probe_{turn}.response.json').write_text(body)
            parsed = parse_response(body)
            message = json.loads(body)['choices'][0]['message']
            calls = message.get('tool_calls') or []
            if not calls or not parsed['parsed_tool_calls'] or not parsed['reasoning']:
                raise ValueError('native thinking/tool-call/telemetry probe did not pass')
            messages.append(message)
            for call in calls:
                if call['function']['name'] != 'echo':
                    raise ValueError('unexpected tool')
                text = json.loads(call['function']['arguments'])['text']
                messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': text})
                total += 1
            write_json(args.output / f'probe_{turn}.receipt.json', parsed)
        write_json(args.output / 'TOOL_PROBE.json', {'status': 'PASS', 'executed_tools': total,
                   'turns': 2, 'exact_token_logprobs': True, 'model': str(MODEL),
                   'adapter_sha256': digest(args.adapter / 'adapter_model.safetensors')})
        write_json(args.output / 'STATUS.json', {'phase': 'native_baseline', 'observed_unix': time.time()})
        command = [str(PYTHON), str(args.bundle / 'rlvr/run_rlvr_candidate_baseline_20260923.py'),
                   '--bundle', str(args.bundle), '--output', str(args.output / ('dev' + str(args.panel_size))),
                   '--model-id', HARNESS_MODEL_ID, '--seconds', str(args.seconds), '--concurrency', str(args.concurrency),
                   '--panel-size', str(args.panel_size), '--seed', '2026092303']
        with (args.output / 'baseline.log').open('w') as log:
            runner = subprocess.Popen(command, env=environment(source), stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        if runner.wait(timeout=args.seconds + 360):
            raise RuntimeError('native baseline failed; inspect preserved traces')
        runner = None
        write_json(args.output / 'RESULT.json', {'status': 'PASS', 'purpose': 'serving acceptance, not RL efficacy',
                   'elapsed_seconds': time.time() - started})
        write_json(args.output / 'STATUS.json', {'phase': 'completed', 'observed_unix': time.time()})
    except BaseException as error:
        write_json(args.output / 'STATUS.json', {'phase': 'failed', 'error': repr(error)})
        raise
    finally:
        stop_owned(runner)
        stop_owned(server)
        write_json(args.output / 'TERMINAL', {'finished_unix': time.time()})


if __name__ == '__main__':
    main()
