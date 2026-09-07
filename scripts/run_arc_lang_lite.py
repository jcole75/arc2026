#!/usr/bin/env python3
"""Bounded natural-language-program refinement for ARC."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.request

try:
    from run_arc_pseudocode import grid, parse_object, parse_grids, visible_prompt, write
except ModuleNotFoundError:
    from scripts.run_arc_pseudocode import grid, parse_object, parse_grids, visible_prompt, write

SYSTEM = 'Solve the ARC task. Return only the requested JSON object in the final response.'
INFER = ('Figure out the transformation demonstrated by the training pairs and express it as pseudocode. '
         'Return {"hypotheses":[{"pseudocode":"..."}]}.')


def similarity(expected, actual):
    if not grid(expected) or not grid(actual):
        return 0.0
    if len(expected) != len(actual) or len(expected[0]) != len(actual[0]):
        return 0.0
    return sum(a == b for erow, arow in zip(expected, actual)
               for a, b in zip(erow, arow)) / sum(len(row) for row in expected)


def board(value):
    return '\n'.join(''.join(str(cell) for cell in row) for row in value)


def follow_prompt(instructions, demonstrations, query):
    lines = ['Apply the pseudocode to the final input and return {"outputs":[GRID]}, where GRID is a rectangular nested array of integers 0-9.',
             'Pseudocode:', instructions]
    for index, pair in enumerate(demonstrations):
        lines.extend([f'Demonstration {index}: input', board(pair['input']), 'output', board(pair['output'])])
    lines.extend(['Final input', board(query)])
    return '\n\n'.join(lines)


def diff(expected, actual):
    if not grid(actual) or len(expected) != len(actual) or len(expected[0]) != len(actual[0]):
        shape = f'{len(actual)}x{len(actual[0])}' if grid(actual) else 'invalid'
        return f'Output shape was {shape}; expected {len(expected)}x{len(expected[0])}.'
    misses = []
    for r, (erow, arow) in enumerate(zip(expected, actual)):
        for c, (e, a) in enumerate(zip(erow, arow)):
            if e != a:
                misses.append(f'({r},{c}) {a}->{e}')
    return 'Exact.' if not misses else 'Cell corrections: ' + ', '.join(misses[:80])


def solve(tid, task, args, global_deadline):
    started = time.time()
    deadline = min(global_deadline, started + args.task_budget)
    scratch = args.root / 'pilot/scratch' / ('scratch_' + tid)
    scratch.mkdir(parents=True)
    visible = visible_prompt(task)
    (scratch / 'README.md').write_text(visible + '\n\n' + INFER)
    stages, failures = [], []
    stage_lock = threading.Lock()
    grammars = json.loads(Path(__file__).with_name('arc_pseudocode_grammars.json').read_text())

    def call(name, prompt, grammar, reasoning_tokens, answer_tokens, seed_offset):
        remaining = deadline - time.time()
        if remaining < 5:
            raise TimeoutError('Task or global budget exhausted')
        request = {'model': 'qwen38-nvfp4', 'messages': [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': prompt}], 'stream': False,
            'max_tokens': reasoning_tokens + answer_tokens, 'thinking_token_budget': reasoning_tokens,
            'temperature': 1.0, 'top_p': .95, 'top_k': 20,
            'chat_template_kwargs': {'enable_thinking': True}, 'include_reasoning': True,
            'seed': 20260905 + args.replicate + seed_offset,
            'structured_outputs': {'grammar': grammars[grammar]}}
        folder = scratch / name
        write(folder / 'request.json', request)
        begin = time.time()
        try:
            req = urllib.request.Request(args.base_url.rstrip('/') + '/v1/chat/completions',
                data=json.dumps(request).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=remaining) as stream:
                response = json.load(stream)
            write(folder / 'response.json', response)
            choice = response['choices'][0]
            content = choice['message'].get('content') or ''
            usage = response.get('usage', {})
            normalized = ({'steps': 1, 'input_tokens': usage['prompt_tokens'],
                           'output_tokens': usage['completion_tokens']}
                          if 'prompt_tokens' in usage and 'completion_tokens' in usage else {})
            item = {'stage': name, 'seconds': time.time() - begin, 'content': content,
                'reasoning_content': choice['message'].get('reasoning_content') or choice['message'].get('reasoning'),
                'model_result': {'usage': normalized}, 'api_usage': usage,
                'finish_reason': choice.get('finish_reason')}
            with stage_lock:
                stages.append(item)
                write(scratch / 'stages.json', sorted(stages, key=lambda x: x['stage']))
            if choice.get('finish_reason') == 'length':
                raise ValueError('Model response truncated at token limit')
            return content
        except Exception as exc:
            write(folder / 'error.json', {'type': type(exc).__name__, 'message': str(exc),
                'seconds': time.time() - begin})
            raise

    candidates, evaluations = [], []
    output = None
    try:
        for index in range(args.candidates):
            prompt = visible + '\n\n' + INFER
            if index:
                prompt += '\nDevelop this candidate independently from another solver.'
            response = parse_object(call(f'01_candidate_{index+1}', prompt, 'single_hypotheses',
                args.infer_thinking_tokens, args.infer_answer_tokens, index))
            pseudocode = response['hypotheses'][0]['pseudocode']
            if not isinstance(pseudocode, str) or not pseudocode.strip():
                raise ValueError('Empty pseudocode candidate')
            candidates.append(pseudocode)

        def evaluate(programs, prefix, seed_base, candidate_type):
            jobs = []
            with ThreadPoolExecutor(max_workers=max(1, len(programs) * len(task['train']))) as executor:
                for candidate_index, pseudocode in enumerate(programs):
                    for heldout_index, heldout in enumerate(task['train']):
                        demonstrations = task['train'][:heldout_index] + task['train'][heldout_index+1:]
                        prompt = follow_prompt(pseudocode, demonstrations, heldout['input'])
                        future = executor.submit(call, f'{prefix}_c{candidate_index+1}_e{heldout_index+1}',
                            prompt, '1', args.follow_thinking_tokens, args.follow_answer_tokens,
                            seed_base + candidate_index * 10 + heldout_index)
                        jobs.append((future, candidate_index, heldout_index))
                raw = {(candidate_index, heldout_index): parse_grids(future.result(), 1)[0]
                       for future, candidate_index, heldout_index in jobs}
            results = []
            for candidate_index, pseudocode in enumerate(programs):
                attempts = [raw[(candidate_index, i)] for i in range(len(task['train']))]
                scores = [similarity(pair['output'], attempt)
                          for pair, attempt in zip(task['train'], attempts)]
                results.append({'pseudocode': pseudocode, 'candidate_type': candidate_type,
                    'attempts': attempts, 'scores': scores,
                    'mean_score': sum(scores) / len(scores)})
            return results

        evaluations.extend(evaluate(candidates, '02_follow', 10, 'initial'))
        evaluations.sort(key=lambda x: x['mean_score'], reverse=True)
        selected = evaluations[0]['pseudocode']
        if evaluations[0]['mean_score'] < 1:
            feedback = []
            for candidate_index, evaluation in enumerate(evaluations):
                feedback.extend([f'Candidate {candidate_index+1}:', evaluation['pseudocode'],
                    'Mean training reconstruction score: ' + f"{evaluation['mean_score']:.6f}"])
                for pair_index, (pair, attempt, score) in enumerate(zip(task['train'], evaluation['attempts'], evaluation['scores'])):
                    feedback.extend([f'Training pair {pair_index} reconstruction score: {score:.6f}',
                                     diff(pair['output'], attempt)])
            revision_prompt = (visible + '\n\nThe candidate pseudocode was followed on each training input. '
                'Use the reconstruction feedback below to repair the transformation. Return '
                '{"hypotheses":[{"pseudocode":"..."}]}.\n\n' + '\n'.join(feedback))
            revised = parse_object(call('03_revision', revision_prompt, 'single_hypotheses',
                args.infer_thinking_tokens, args.infer_answer_tokens, 40))['hypotheses'][0]['pseudocode']
            if args.validate_revision:
                evaluations.extend(evaluate([revised], '04_refollow', 60, 'revision'))
                evaluations.sort(key=lambda x: x['mean_score'], reverse=True)
                selected = evaluations[0]['pseudocode']
            else:
                selected = revised
        write(scratch / 'PSEUDOCODE_COMMITTED.json', {'hypotheses': [{'pseudocode': selected}],
            'candidate_evaluations': evaluations, 'committed_unix': time.time()})
        final_prompt = follow_prompt(selected, task['train'], task['test'][0]['input'])
        if len(task['test']) > 1:
            final_prompt = (visible + '\n\nApply this pseudocode to each query input. Return '
                '{"outputs":[GRID_FOR_QUERY_0,...]} in query order.\n\nPseudocode:\n' + selected)
        output = parse_grids(call('05_query_grids' if args.validate_revision else '04_query_grids',
            final_prompt, str(len(task['test'])), args.final_thinking_tokens,
            args.final_answer_tokens, 80), len(task['test']))
    except Exception as exc:
        failures.append(f'{type(exc).__name__}: {exc}')

    rows = []
    best_reconstruction = evaluations[0]['mean_score'] if evaluations else None
    exact_reconstructions = (sum(score == 1 for score in evaluations[0]['scores'])
                             if evaluations else 0)
    for index in range(len(task['test'])):
        rows.append({'task_id': tid, 'test_index': index,
            'attempt_1': output[index] if output else [], 'attempt_2': [],
            'attempt_1_source': 'arc_lang_lite_selected_instruction', 'attempt_2_source': 'omitted',
            'seconds': time.time() - started,
            'training_ok_final': bool(evaluations and evaluations[0]['mean_score'] == 1),
            'training_reconstruction_score': best_reconstruction,
            'training_reconstruction_exact_pairs': exact_reconstructions,
            'training_reconstruction_pairs': len(task['train']),
            'revision_applied': bool(evaluations and evaluations[0]['mean_score'] < 1),
            'audit': {'protocol_clean': True, 'tools_available': False, 'code_executed': False,
                'training_output_feedback_used': True, 'query_labels_available': False},
            'prompt': visible + '\n\n' + INFER,
            'content': json.dumps({'candidates': candidates, 'evaluations': evaluations,
                                   'failures': failures}),
            'stages': sorted(stages, key=lambda x: x['stage']), 'parse_errors': failures})
    write(scratch / 'solver_done.json', {'finished_unix': time.time(),
        'query_labels_available': False, 'training_output_feedback_used': True})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--challenges', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--replicate', type=int, choices=(0, 1), required=True)
    parser.add_argument('--candidates', type=int, choices=(1, 2), default=2)
    parser.add_argument('--validate-revision', action='store_true')
    parser.add_argument('--task-budget', type=int, default=900)
    parser.add_argument('--global-budget', type=int, default=1800)
    parser.add_argument('--infer-thinking-tokens', type=int, default=8192)
    parser.add_argument('--infer-answer-tokens', type=int, default=4096)
    parser.add_argument('--follow-thinking-tokens', type=int, default=2048)
    parser.add_argument('--follow-answer-tokens', type=int, default=4096)
    parser.add_argument('--final-thinking-tokens', type=int, default=4096)
    parser.add_argument('--final-answer-tokens', type=int, default=12288)
    args = parser.parse_args()
    tasks = json.loads(args.challenges.read_text())
    for task in tasks.values():
        visible_prompt(task)
    started = float((args.root / 'GLOBAL_STARTED_UNIX').read_text())
    deadline = started + args.global_budget
    write(args.root / 'EXECUTION_SETTINGS.json', {'concurrency': len(tasks),
        'method': f'arc_lang_lite_{args.candidates}_candidate_loo_revision'
                  + ('_revalidated' if args.validate_revision else ''),
        'thinking_enabled': True, 'query_labels_available': False,
        'training_output_feedback_used': True})
    records = []
    submission = {tid: [{'attempt_1': [], 'attempt_2': []} for _ in task['test']]
                  for tid, task in tasks.items()}
    sequence = 0
    def publish():
        nonlocal sequence
        sequence += 1
        write(args.root / 'pilot/submission.json', submission)
        write(args.root / 'pilot/records.json', {'records': records,
            'metadata': {'started_unix': started}})
        raw = (args.root / 'pilot/submission.json').read_bytes()
        prefix = args.root / 'publication_observations' / f'checkpoint_{sequence:06d}'
        prefix.parent.mkdir(exist_ok=True)
        prefix.with_suffix('.submission.json').write_bytes(raw)
        write(prefix.with_suffix('.receipt.json'), {'observed_unix': time.time(),
            'submission_sha256': hashlib.sha256(raw).hexdigest(), 'record_count': len(records)})
    publish()
    def cells(task):
        return sum(len(row) for pair in task['train'] for value in (pair['input'], pair['output']) for row in value)
    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        futures = {executor.submit(solve, tid, task, args, deadline): tid
                   for tid, task in sorted(tasks.items(), key=lambda x: (cells(x[1]), x[0]))}
        for future in as_completed(futures):
            rows = future.result(); records.extend(rows)
            submission[futures[future]] = [{'attempt_1': row['attempt_1'], 'attempt_2': []}
                                           for row in rows]
            publish()
    failed = sorted({row['task_id'] for row in records if row['parse_errors']})
    write(args.root / 'DELIVERY_HEALTH.json', {'failed_tasks': failed,
        'total_tasks': len(tasks), 'healthy': len(failed) < 2})
    if len(failed) >= 2:
        write(args.root / 'FAILED.json', {'reason': 'Repeated output delivery failures', 'tasks': failed})
        raise RuntimeError('Output delivery gate failed')
    (args.root / 'GENERATION_FROZEN').write_text(datetime.now(timezone.utc).isoformat() + '\n')


if __name__ == '__main__':
    main()
