#!/usr/bin/env python3
"""Bounded wire and context checks; solver execution has a separate harness gate."""
import argparse
import json
from pathlib import Path
import re
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:18081')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    model = 'thinkingcap-qwen38-27b'
    def write(name, value):
        (args.output/name).write_text(json.dumps(value, indent=2)+'\n')
    def post(path, payload, timeout=240):
        request = urllib.request.Request(args.url+path, data=json.dumps(payload).encode(),
                                        headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    try:
        ready_until = time.monotonic()+180
        while True:
            try:
                with urllib.request.urlopen(args.url+'/v1/models', timeout=3) as response:
                    models = json.load(response)
                break
            except OSError:
                if time.monotonic() >= ready_until:
                    raise TimeoutError('serving readiness watchdog')
                time.sleep(2)
        write('MODELS.json', models)
        identity = next(row for row in models['data'] if row['id'] == model)
        assert identity['max_model_len'] == 262144
        messages = [{'role': 'user', 'content': 'Call echo exactly once with text ARC.'}]
        tools = [{'type': 'function', 'function': {'name': 'echo', 'description': 'Return the supplied text.',
                 'parameters': {'type': 'object', 'properties': {'text': {'type': 'string'}},
                                'required': ['text'], 'additionalProperties': False}}}]
        rows = []
        template = {'enable_thinking': True, 'reasoning_effort': 'xhigh'}
        for turn, expected in enumerate(('ARC', 'ARC-OK')):
            payload = {'model': model, 'messages': messages, 'tools': tools, 'tool_choice': 'auto',
                       'stream': False, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 20,
                       'min_p': 0.0, 'seed': 2026092306+turn, 'max_tokens': 2048,
                       'chat_template_kwargs': template, 'logprobs': True, 'top_logprobs': 0,
                       'return_token_ids': True, 'return_tokens_as_token_ids': True}
            write(f'tool_{turn}.request.json', payload)
            started = time.time()
            result = post('/v1/chat/completions', payload)
            write(f'tool_{turn}.response.json', result)
            message = result['choices'][0]['message']
            calls = message.get('tool_calls') or []
            assert len(calls) == 1 and calls[0]['function']['name'] == 'echo'
            value = json.loads(calls[0]['function']['arguments'])['text']
            assert value == expected
            for field in ('reasoning', 'reasoning_content', 'content'):
                assert not re.search(r'<tool_call>\s*(?:<function[=>]|\{)', message.get(field) or '')
            rows.append({'turn': turn, 'seconds': time.time()-started, 'executed_tool': 'echo',
                         'tool_result': value, 'usage': result['usage'],
                         'reasoning_characters': len(message.get('reasoning') or message.get('reasoning_content') or '')})
            messages.append(message)
            messages.append({'role': 'tool', 'tool_call_id': calls[0]['id'], 'content': value})
            messages.append({'role': 'user', 'content': 'Call echo exactly once with the previous tool result followed by -OK.'})
        assert any(row['reasoning_characters'] > 0 for row in rows)
        write('TOOLS.json', {'status': 'PASS', 'rows': rows, 'thinking': template})
        long_messages = [{'role': 'user', 'content': 'This is a context capacity test. Ignore the padding.\n'
                         +'pad '*64000+'\nReply with READY.'}]
        tokenization = post('/tokenize', {'model': model, 'messages': long_messages,
                            'add_generation_prompt': True, 'chat_template_kwargs': template})
        count = tokenization['count']
        assert 62000 <= count <= 65000
        long_request = {'model': model, 'messages': long_messages, 'stream': False, 'temperature': 1.0,
                        'top_p': 0.95, 'top_k': 20, 'max_tokens': 256,
                        'chat_template_kwargs': template, 'seed': 2026092309}
        write('context.request.json', long_request)
        started = time.time()
        result = post('/v1/chat/completions', long_request)
        write('context.response.json', result)
        assert result['usage']['prompt_tokens'] == count
        write('RESULT.json', {'status': 'PASS', 'purpose': 'wire/context acceptance; no ARC score claim',
              'server_context_tokens': identity['max_model_len'], 'tested_prompt_tokens': count,
              'context_seconds': time.time()-started, 'context_usage': result['usage'],
              'native_tools_executed': 2, 'solver_harness_acceptance': 'still_required'})
        print((args.output/'RESULT.json').read_text(), flush=True)
    except BaseException as error:
        write('RESULT.json', {'status': 'FAIL', 'error_type': type(error).__name__, 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
