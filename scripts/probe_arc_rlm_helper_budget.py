#!/usr/bin/env python3
"""Replay one training-only helper question under two frozen generation policies.

This diagnoses answer delivery and token cost; it does not measure ARC solves.
Each request has the same 90-second limit and 8192 total output-token allowance.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib import request


def run_one(root, base_url, model, prompt, arm, seed):
    name = f'{arm}-seed{seed}'
    payload = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': 'Help infer a general ARC transformation from the supplied training context. Explain useful hypotheses or code; identify uncertainty. You have no tools or query examples.'},
            {'role': 'user', 'content': prompt},
        ],
        'stream': True, 'stream_options': {'include_usage': True},
        'max_tokens': 8192, 'temperature': 0.6, 'seed': seed,
        'chat_template_kwargs': {'enable_thinking': True},
    }
    if arm == 'medium-budget2048':
        payload['thinking_token_budget'] = 2048
        payload['chat_template_kwargs']['reasoning_effort'] = 'medium'
    (root / f'{name}.request.json').write_text(json.dumps(payload, indent=2) + '\n')
    started = time.time()
    result = {'arm': arm, 'seed': seed, 'started_unix': started,
              'content': '', 'reasoning': '', 'usage': {},
              'usage_incomplete': True, 'finish_reason': None, 'error': None}
    req = request.Request(base_url.rstrip('/') + '/v1/chat/completions',
                          data=json.dumps(payload).encode(),
                          headers={'Content-Type': 'application/json'})
    try:
        with request.urlopen(req, timeout=90) as response, (root / f'{name}.sse').open('wb') as trace:
            while True:
                left = started + 90 - time.time()
                if left <= 0:
                    raise TimeoutError('Absolute 90-second request deadline')
                response.fp.raw._sock.settimeout(left)
                line = response.readline()
                trace.write(line)
                trace.flush()
                if not line:
                    break
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                event = json.loads(data)
                if event.get('error'):
                    raise RuntimeError(str(event['error']))
                if event.get('usage'):
                    result['usage'] = event['usage']
                    result['usage_incomplete'] = False
                for choice in event.get('choices', []):
                    delta = choice.get('delta') or {}
                    result['content'] += delta.get('content') or ''
                    result['reasoning'] += delta.get('reasoning_content') or delta.get('reasoning') or ''
                    if choice.get('finish_reason'):
                        result['finish_reason'] = choice['finish_reason']
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    result['seconds'] = time.time() - started
    result['has_final_content'] = bool(result['content'].strip())
    result['clean_completion'] = result['error'] is None and result['finish_reason'] == 'stop'
    (root / f'{name}.result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('content', 'reasoning')}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-journal', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--model', default='qwen38-nvfp4')
    args = parser.parse_args()
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'PLAN.json').exists():
        raise RuntimeError('Refusing to overwrite a prior probe')
    raw = args.source_journal.read_bytes()
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    prompt = next(event['prompt'] for event in events if event.get('event') == 'started')
    seeds = [20260910, 20260911, 20260912]
    arms = ['default-reasoning', 'medium-budget2048']
    plan = {'purpose': 'training-only helper answer-delivery diagnostic, not an ARC accuracy experiment',
            'source_journal_sha256': hashlib.sha256(raw).hexdigest(),
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'source_task_id': 'd4c90558', 'source_split': 'public training',
            'query_labels_supplied': False, 'arms': arms, 'seeds': seeds,
            'concurrency': 6, 'per_request_seconds': 90, 'max_output_tokens': 8192,
            'bounded_arm_thinking_tokens': 2048, 'reasoning_enabled_in_both_arms': True,
            'primary_measure': 'final content delivered before the shared request deadline',
            'secondary_measures': ['clean stop', 'reported tokens', 'elapsed request seconds'],
            'limitation': 'one training hypothesis question; three paired seeds; no solve-rate claim'}
    (root / 'PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
    (root / 'prompt.txt').write_text(prompt)
    # Both policies share one six-request batch; do not compare these request
    # times directly with the original helper under the 15-task ARC workload.
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(run_one, root, args.base_url, args.model, prompt, arm, seed)
                   for seed in seeds for arm in arms]
        results = [future.result() for future in futures]
    summary = {'plan': plan, 'finished_unix': time.time(), 'results': [
        {k: v for k, v in result.items() if k not in ('content', 'reasoning')}
        for result in results]}
    (root / 'RESULT.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
