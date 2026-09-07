#!/usr/bin/env python3
"""Infer an ARC transformation as pseudocode, then produce the query grids."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.request

SYSTEM = 'Solve the ARC task. Return only the requested JSON object in the final response.'
HYPOTHESES = '''Figure out the transformation demonstrated by the training pairs and express two plausible versions of it as pseudocode. Return {"hypotheses":[{"pseudocode":"..."},{"pseudocode":"..."}]} with the most likely version first.'''


def response_schema(stage, queries):
    if stage == '01_pseudocode':
        item = {'type': 'object', 'properties': {'pseudocode': {'type': 'string', 'minLength': 1}}, 'required': ['pseudocode'], 'additionalProperties': False}
        key, count = 'hypotheses', 2
    else:
        item = {'anyOf': [{'type': 'array', 'minItems': 1, 'maxItems': 30, 'items': {'type': 'array', 'minItems': width, 'maxItems': width, 'items': {'type': 'integer', 'minimum': 0, 'maximum': 9}}} for width in range(1, 31)]}
        key, count = 'outputs', queries
    return {'type': 'json_schema', 'json_schema': {'name': 'arc_response', 'strict': True, 'schema': {
        'type': 'object', 'properties': {key: {'type': 'array', 'minItems': count, 'maxItems': count, 'items': item}},
        'required': [key], 'additionalProperties': False}}}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def parse_object(text):
    # Parse final response only, never reasoning text or executable code.
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('Response is not a JSON object')
    return value


def grid(value):
    return (isinstance(value, list) and 1 <= len(value) <= 30
            and all(isinstance(row, list) and 1 <= len(row) <= 30 for row in value)
            and len({len(row) for row in value}) == 1
            and all(type(c) is int and 0 <= c <= 9 for row in value for c in row))


def transform_grid(value, view):
    if view == 'identity':
        return [list(row) for row in value]
    if view == 'rot90':
        return [list(row) for row in zip(*value[::-1])]
    if view == 'rot180':
        return [list(reversed(row)) for row in reversed(value)]
    if view == 'rot270':
        return [list(row) for row in zip(*value)][::-1]
    if view == 'flip_h':
        return [list(reversed(row)) for row in value]
    if view == 'flip_v':
        return [list(row) for row in reversed(value)]
    if view == 'transpose':
        return [list(row) for row in zip(*value)]
    raise ValueError('Unknown spatial view: ' + view)


def inverse_grid(value, view):
    inverse = {'identity': 'identity', 'rot90': 'rot270', 'rot180': 'rot180',
               'rot270': 'rot90', 'flip_h': 'flip_h', 'flip_v': 'flip_v',
               'transpose': 'transpose'}
    return transform_grid(value, inverse[view])


def transform_task(task, view):
    return {
        'train': [{'input': transform_grid(pair['input'], view),
                   'output': transform_grid(pair['output'], view)} for pair in task['train']],
        'test': [{'input': transform_grid(query['input'], view)} for query in task['test']],
    }


def parse_grids(text, count):
    value = parse_object(text).get('outputs')
    if not isinstance(value, list) or len(value) != count or not all(grid(g) for g in value):
        raise ValueError('Expected one rectangular integer grid per query')
    return value


def visible_prompt(task, encoding='digits'):
    if any(set(q) != {'input'} for q in task['test']):
        raise ValueError('Query labels must not be provided')
    alphabets = {
        'digits': '0123456789',
        'lowercase': 'abcdefghij',
        'punctuation': '.,:;!?@#$%',
    }
    alphabet = alphabets[encoding]
    if encoding == 'digits':
        legend = 'Colors are integers 0-9.'
    else:
        legend = 'Board symbols encode colors 0-9 respectively: ' + ' '.join(
            f'{symbol}={value}' for value, symbol in enumerate(alphabet)) + '.'
    lines = [legend + ' Each displayed character is one cell; newlines separate rows.']
    def board(g):
        return '\n'.join(''.join(alphabet[c] for c in row) for row in g)
    for i, pair in enumerate(task['train']):
        lines.extend([f'Training pair {i}: input', board(pair['input']), 'output', board(pair['output'])])
    for i, query in enumerate(task['test']):
        lines.extend([f'Query {i}: input', board(query['input'])])
    return '\n\n'.join(lines)


def solve(tid, task, args, global_deadline):
    started = time.time()
    deadline = min(global_deadline, started + getattr(args, 'task_budget', 900))
    scratch = args.root / 'pilot/scratch' / ('scratch_' + tid)
    scratch.mkdir(parents=True)
    visible = visible_prompt(task, getattr(args, 'board_encoding', 'digits'))
    single = getattr(args, 'single_answer', False) or getattr(args, 'integrated', False)
    integrated = getattr(args, 'integrated', False)
    portfolio = getattr(args, 'portfolio', False)
    hypothesis_prompt = HYPOTHESES if not single else (
        'Figure out the transformation demonstrated by the training pairs and express it as pseudocode. '
        'Return {"hypotheses":[{"pseudocode":"..."}]}.'
        + (' Then apply it to each query input. Include an outputs field containing one rectangular integer grid per query in query order.'
           if integrated else ''))
    (scratch / 'README.md').write_text(visible + '\n\n' + hypothesis_prompt)
    stages = list(getattr(args, 'screen_stages', {}).get(tid, []))
    failures = []
    outputs = [None, None]
    hypotheses = []

    def call(name, prompt, max_tokens, offset):
        remaining = deadline - time.time()
        if remaining < 5:
            raise TimeoutError('Task or global budget exhausted')
        request = {'model': 'qwen38-nvfp4', 'messages': [{'role': 'system', 'content': SYSTEM},
                   {'role': 'user', 'content': prompt}], 'stream': False,
                   'max_tokens': max_tokens, 'temperature': 1.0, 'top_p': .95,
                   'top_k': 20, 'chat_template_kwargs': {'enable_thinking': True}, 'seed': 20260905 + args.replicate + offset}
        hypothesis_stage = name in ('01_pseudocode', '02_review', '02_alternative', '03_select')
        thinking_budget = getattr(args, 'hypothesis_thinking_tokens', 8192) if hypothesis_stage else getattr(args, 'grid_thinking_tokens', 4096)
        request['thinking_token_budget'] = thinking_budget
        request['max_tokens'] = max_tokens + thinking_budget
        request['include_reasoning'] = True
        grammars = json.loads(Path(__file__).with_name('arc_pseudocode_grammars.json').read_text())
        request['structured_outputs'] = {'grammar': grammars[('integrated_' + str(len(task['test'])) if integrated else 'single_hypotheses' if single else 'hypotheses') if hypothesis_stage else str(len(task['test']))]}
        folder = scratch / name
        write(folder / 'request.json', request)
        response = None
        begin = time.time()
        try:
            req = urllib.request.Request(args.base_url.rstrip('/') + '/v1/chat/completions',
                data=json.dumps(request).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=remaining) as stream:
                response = json.load(stream)
            write(folder / 'response.json', response)
            content = response['choices'][0]['message'].get('content') or ''
            usage = response.get('usage', {})
            normalized = ({'steps': 1, 'input_tokens': usage['prompt_tokens'], 'output_tokens': usage['completion_tokens']}
                          if 'prompt_tokens' in usage and 'completion_tokens' in usage else {})
            stages.append({'stage': name, 'seconds': time.time()-begin, 'content': content,
                'reasoning_content': response['choices'][0]['message'].get('reasoning_content') or response['choices'][0]['message'].get('reasoning'),
                'model_result': {'usage': normalized}, 'api_usage': usage,
                'finish_reason': response['choices'][0].get('finish_reason')})
            write(scratch / 'stages.json', stages)
            if response['choices'][0].get('finish_reason') == 'length':
                raise ValueError('Model response truncated at token limit')
            return content
        except Exception as exc:
            write(folder / 'error.json', {'type': type(exc).__name__, 'message': str(exc), 'seconds': time.time()-begin})
            raise

    try:
        content = call('01_pseudocode', visible + '\n\n' + hypothesis_prompt, getattr(args, 'hypothesis_tokens', 8192), 0)
        hypotheses = parse_object(content)['hypotheses']
        if (not isinstance(hypotheses, list) or len(hypotheses) != (1 if single else 2)
                or not all(isinstance(h, dict) and isinstance(h.get('pseudocode'), str) and h['pseudocode'].strip() for h in hypotheses)
                or (not single and hypotheses[0]['pseudocode'].strip() == hypotheses[1]['pseudocode'].strip())):
            raise ValueError('Required pseudocode hypotheses were not returned')
        if portfolio and single and not integrated:
            alternative_prompt = (visible + '\n\nFigure out the transformation demonstrated by the training pairs '
                'and express it as pseudocode. Develop the solution independently from another candidate. '
                'Return {"hypotheses":[{"pseudocode":"..."}]}.')
            alternative = parse_object(call('02_alternative', alternative_prompt,
                getattr(args, 'hypothesis_tokens', 8192), 1))['hypotheses'][0]['pseudocode']
            selection_prompt = (visible + '\n\nChoose or revise the pseudocode that best explains every training pair. '
                'Return {"hypotheses":[{"pseudocode":"..."}]}.\n\nCandidate A:\n'
                + hypotheses[0]['pseudocode'] + '\n\nCandidate B:\n' + alternative)
            hypotheses = parse_object(call('03_select', selection_prompt,
                getattr(args, 'hypothesis_tokens', 8192), 2))['hypotheses']
            if (not isinstance(hypotheses, list) or len(hypotheses) != 1
                    or not isinstance(hypotheses[0], dict)
                    or not isinstance(hypotheses[0].get('pseudocode'), str)
                    or not hypotheses[0]['pseudocode'].strip()):
                raise ValueError('Selected pseudocode was not returned')
        if getattr(args, 'review_pseudocode', False) and single and not integrated:
            review_prompt = (visible + '\n\nCheck whether this pseudocode explains every training pair. '
                'Revise it if needed, then return {"hypotheses":[{"pseudocode":"..."}]}.\n\n'
                'Pseudocode:\n' + hypotheses[0]['pseudocode'])
            hypotheses = parse_object(call('02_review', review_prompt,
                getattr(args, 'hypothesis_tokens', 8192), 5))['hypotheses']
            if (not isinstance(hypotheses, list) or len(hypotheses) != 1
                    or not isinstance(hypotheses[0], dict)
                    or not isinstance(hypotheses[0].get('pseudocode'), str)
                    or not hypotheses[0]['pseudocode'].strip()):
                raise ValueError('Reviewed pseudocode was not returned')
        write(scratch / 'PSEUDOCODE_COMMITTED.json', {'hypotheses': hypotheses, 'committed_unix': time.time()})
        if integrated:
            outputs[0] = parse_grids(content, len(task['test']))
        for index in (() if integrated else (0,) if single else (0, 1)):
            instruction = ('Apply this pseudocode to each query input. Return '
                '{"outputs":[GRID_FOR_QUERY_0,...]} in query order, using rectangular nested arrays of integers 0-9.\n\n'
                'Pseudocode:\n' + hypotheses[index]['pseudocode'])
            if index == 1 and outputs[0] is not None:
                instruction += '\n\nFirst candidate grids: ' + json.dumps(outputs[0]) + '\nProduce the distinct second candidate under the second hypothesis. Do not make arbitrary cell changes merely to differ.'
            try:
                stage_number = index + (4 if portfolio else 3 if getattr(args, 'review_pseudocode', False) else 2)
                outputs[index] = parse_grids(call(f'0{stage_number}_grids', visible+'\n\n'+instruction, getattr(args, 'grid_tokens', 12288), 10*(index+1)), len(task['test']))
            except Exception as exc:
                failures.append(f'attempt_{index+1}: {type(exc).__name__}: {exc}')
        if not getattr(args, 'no_diversity_retry', False) and outputs[0] is not None and outputs[1] is not None and any(a == b for a, b in zip(*outputs)):
            # One bounded diversity retry with no correctness information.
            instruction = ('Your second candidate duplicated the first on one or more queries. Using the committed second pseudocode, '
                'supply a coherent distinct alternative for each query. Do not randomly perturb cells. No execution or verification is available. '
                'Return {"outputs":[GRID_FOR_QUERY_0,...]} as integer grids.\nSecond pseudocode: '+hypotheses[1]['pseudocode']+
                '\nFirst candidate: '+json.dumps(outputs[0])+'\nPrevious second candidate: '+json.dumps(outputs[1]))
            try:
                outputs[1] = parse_grids(call('04_diversity_retry', visible+'\n\n'+instruction, 12288, 30), len(task['test']))
            except Exception as exc:
                failures.append(f'diversity_retry: {type(exc).__name__}: {exc}')
    except Exception as exc:
        failures.append(f'pseudocode: {type(exc).__name__}: {exc}')
    records = []
    for i in range(len(task['test'])):
        first = outputs[0][i] if outputs[0] is not None else []
        second = outputs[1][i] if outputs[1] is not None else []
        duplicate = bool(first) and first == second
        # Do not pretend duplicate grids are two different answers or manufacture one.
        records.append({'task_id': tid, 'test_index': i, 'attempt_1': first,
            'attempt_2': [] if duplicate else second, 'duplicate_second': duplicate,
            'attempt_1_source': 'pseudocode_1_direct_grid', 'attempt_2_source': 'duplicate_omitted' if duplicate else 'pseudocode_2_direct_grid',
            'seconds': time.time()-started, 'training_ok_final': None,
            'audit': {'protocol_clean': True, 'tools_available': False, 'code_executed': False, 'verification_used': False},
            'prompt': visible+'\n\n'+hypothesis_prompt, 'content': json.dumps({'hypotheses': hypotheses, 'failures': failures}),
            'stages': stages, 'parse_errors': failures})
    write(scratch / 'solver_done.json', {'finished_unix': time.time(), 'verification_used': False})
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--challenges', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--base-url', default='http://127.0.0.1:8000')
    p.add_argument('--replicate', type=int, choices=(0, 1), required=True)
    p.add_argument('--task-budget', type=int, default=900)
    p.add_argument('--global-budget', type=int, default=3600)
    p.add_argument('--hypothesis-tokens', type=int, default=8192)
    p.add_argument('--grid-tokens', type=int, default=12288)
    p.add_argument('--hypothesis-thinking-tokens', type=int, default=8192)
    p.add_argument('--grid-thinking-tokens', type=int, default=4096)
    p.add_argument('--single-answer', action='store_true')
    p.add_argument('--integrated', action='store_true')
    p.add_argument('--review-pseudocode', action='store_true')
    p.add_argument('--portfolio', action='store_true')
    p.add_argument('--board-encoding', choices=('digits', 'lowercase', 'punctuation'), default='digits')
    p.add_argument('--view', choices=('identity', 'rot90', 'rot180', 'rot270', 'flip_h', 'flip_v', 'transpose'), default='identity')
    p.add_argument('--no-diversity-retry', action='store_true')
    p.add_argument('--screen-file', type=Path)
    args = p.parse_args()
    source_tasks = json.loads(args.challenges.read_text())
    tasks = {tid: transform_task(task, args.view) for tid, task in source_tasks.items()}
    for task in tasks.values():
        visible_prompt(task, args.board_encoding)
    started = float((args.root / 'GLOBAL_STARTED_UNIX').read_text())
    deadline = started + args.global_budget
    if args.screen_file:
        screening = json.loads(args.screen_file.read_text())
        assert set(screening['task_order']) == set(tasks) and len(screening['task_order']) == len(tasks)
        args.screen_stages = screening['stages']
    write(args.root / 'EXECUTION_SETTINGS.json', {'concurrency': len(tasks), 'thinking_enabled': True,
        'hypothesis_thinking_tokens': args.hypothesis_thinking_tokens,
        'grid_thinking_tokens': args.grid_thinking_tokens, 'hypothesis_character_limit': None,
        'review_pseudocode': args.review_pseudocode, 'portfolio': args.portfolio,
        'board_encoding': args.board_encoding, 'spatial_view': args.view,
        'predictions_inverse_mapped_before_publication': True})
    records = []
    submission = {tid: [{'attempt_1': [], 'attempt_2': []} for q in t['test']] for tid, t in tasks.items()}
    sequence = 0
    def publish():
        nonlocal sequence
        sequence += 1
        write(args.root / 'pilot/submission.json', submission)
        write(args.root / 'pilot/records.json', {'records': records, 'metadata': {'started_unix': started}})
        raw = (args.root / 'pilot/submission.json').read_bytes()
        prefix = args.root / 'publication_observations' / f'checkpoint_{sequence:06d}'
        prefix.parent.mkdir(exist_ok=True)
        prefix.with_suffix('.submission.json').write_bytes(raw)
        write(prefix.with_suffix('.receipt.json'), {'observed_unix': time.time(),
            'submission_sha256': hashlib.sha256(raw).hexdigest(), 'record_count': len(records),
            'semantics': 'Host publication timestamp after saved model response; no external observer independence claim'})
    publish()
    def cells(t):
        return sum(len(row) for pair in t['train'] for g in (pair['input'], pair['output']) for row in g) + sum(len(row) for q in t['test'] for row in q['input'])
    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        ordered = [(tid, tasks[tid]) for tid in screening['task_order']] if args.screen_file else sorted(tasks.items(), key=lambda x: (cells(x[1]), x[0]))
        futures = {executor.submit(solve, tid, task, args, deadline): tid for tid, task in ordered}
        for future in as_completed(futures):
            rows = future.result()
            if args.view != 'identity':
                for row in rows:
                    for key in ('attempt_1', 'attempt_2'):
                        if row[key]:
                            row[key] = inverse_grid(row[key], args.view)
                    row['audit']['spatial_view'] = args.view
                    row['audit']['prediction_inverse_mapped'] = True
            records.extend(rows)
            submission[futures[future]] = [{'attempt_1': r['attempt_1'], 'attempt_2': r['attempt_2']} for r in rows]
            publish()
    failed_tasks = {r['task_id'] for r in records if r['parse_errors']}
    write(args.root / 'DELIVERY_HEALTH.json', {'failed_tasks': sorted(failed_tasks), 'total_tasks': len(tasks), 'healthy': len(failed_tasks) < 2})
    if len(failed_tasks) >= 2:
        write(args.root / 'FAILED.json', {'reason': 'Repeated output delivery failures; downstream arms must not start', 'tasks': sorted(failed_tasks)})
        raise RuntimeError('Output delivery gate failed')
    (args.root / 'GENERATION_FROZEN').write_text(datetime.now(timezone.utc).isoformat()+'\n')


if __name__ == '__main__':
    main()
