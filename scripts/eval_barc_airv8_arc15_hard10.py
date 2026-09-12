#!/usr/bin/env python3
"""Eight deterministic geometric views of BARC induction on ARC 1.5 hard10."""
import argparse
from collections import defaultdict
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

import eval_barc_arc15_hard10 as barc
import rerank_barc_partial as partial
from src.modules.arc_tools import GEOM_TRANSFORMS

RUN = barc.BASE / 'arc2026-runs/barc/arc15_hard10_airv8_greedy_partial_20260912'
VIEWS = tuple(GEOM_TRANSFORMS)
MAX_NEW_TOKENS = 1536


def transform_task(task, view):
    forward, _ = GEOM_TRANSFORMS[view]
    return {
        'train': [{'input': forward(pair['input']), 'output': forward(pair['output'])}
                  for pair in task['train']],
        'test': [{'input': forward(pair['input'])} for pair in task['test']],
    }


def inverse_prediction(prediction, view):
    if prediction is None:
        return None
    _, inverse = GEOM_TRANSFORMS[view]
    return inverse(prediction)


def rank_views(view_rows):
    """One program per view, grouped in original coordinates; labels never enter."""
    groups = defaultdict(list)
    for order, row in enumerate(view_rows):
        result = row['execution']
        grid = row['canonical_prediction']
        if grid is None or not any(c['valid'] for c in result.get('checks', [])):
            continue
        groups[json.dumps(grid)].append((partial.rank_key(result), order, row['view']))
    ranked = []
    for grid, members in groups.items():
        best_rank = max(rank for rank, _, _ in members)
        supporters = [(order, view) for rank, order, view in members if rank == best_rank]
        ranked.append({'grid': json.loads(grid), 'training_rank': list(best_rank),
                       'votes_at_best_rank': len(supporters),
                       'supporting_views': [view for _, view in supporters],
                       'first_view_index': min(order for order, _ in supporters)})
    ranked.sort(key=lambda row: (tuple(row['training_rank']), row['votes_at_best_rank'],
                                 -row['first_view_index']), reverse=True)
    return ranked[:2]


def protocol():
    return {
        'task_ids': barc.TASKS, 'views': list(VIEWS), 'view_definition_sha256': barc.digest(barc.ROOT / 'src/modules/arc_tools.py'),
        'baseline_protocol_sha256': barc.digest(barc.RUN / 'protocol.json'),
        'model_revision': '12052180d2fe61e7bddf7e945b69fd94ab11b655',
        'source_commit': subprocess.check_output(['git', '-C', str(barc.SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
        'challenge_sha256': barc.digest(barc.CHALLENGES),
        'temperature': 0.0, 'samples_per_view': 1, 'max_new_tokens': MAX_NEW_TOKENS,
        'seed': 20260913, 'dtype': 'bfloat16',
        'ranking': 'Exact training pairs, matching training shapes, sum of per-pair cell accuracy, votes among equal-best ranks, declared view order; top two distinct canonical outputs',
        'program_execution': 'Same BARC Bubblewrap sandbox, helper library, and partial-verification worker as baseline follow-up',
        'test_labels': 'Only opened by score mode after all view selections are complete',
        'script_sha256': barc.digest(__file__),
        'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'vllm', 'numpy')},
    }


def generate(args):
    import fcntl
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    lock = (args.run_root / 'generation.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data = json.loads(barc.CHALLENGES.read_text())
    assert all(set(test) == {'input'} for tid in barc.TASKS for test in data[tid]['test'])
    config = protocol()
    existing = args.run_root / 'protocol.json'
    if existing.exists():
        assert json.loads(existing.read_text()) == config, 'Resume protocol changed'
    barc.save(existing, config)
    tokenizer = AutoTokenizer.from_pretrained(barc.MODEL, local_files_only=True)
    prompts = []
    for tid in barc.TASKS:
        for qi in range(len(data[tid]['test'])):
            for view in VIEWS:
                task = transform_task(data[tid], view)
                messages = barc.messages(task, qi)
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prompts.append({'task_id': tid, 'test_index': qi, 'view': view,
                                'prompt': prompt, 'prompt_tokens': len(tokenizer.encode(prompt, add_special_tokens=False))})
    barc.save(args.run_root / 'prompts.json', prompts)
    print('PREFLIGHT', len(prompts), 'views, max prompt tokens', max(p['prompt_tokens'] for p in prompts), flush=True)
    llm = LLM(model=str(barc.MODEL), dtype='bfloat16',
              max_model_len=max(p['prompt_tokens'] for p in prompts) + MAX_NEW_TOKENS,
              gpu_memory_utilization=0.90, enforce_eager=True, max_num_seqs=16,
              max_num_batched_tokens=4096, enable_prefix_caching=True, seed=20260913)
    barc.WORKER = partial.WORKER
    for tid in barc.TASKS:
        for qi in range(len(data[tid]['test'])):
            selections = args.run_root / f'{tid}_{qi}.json'
            if selections.exists():
                continue
            rows = []
            for view in VIEWS:
                target = args.run_root / f'{tid}_{qi}_{view}.json'
                if target.exists():
                    row = json.loads(target.read_text())
                else:
                    start = time.time()
                    item = next(p for p in prompts if p['task_id'] == tid and p['test_index'] == qi and p['view'] == view)
                    task = transform_task(data[tid], view)
                    output = llm.generate([item['prompt']], SamplingParams(temperature=0.0,
                                          max_tokens=MAX_NEW_TOKENS, seed=20260913), use_tqdm=False)[0].outputs[0]
                    code = barc.parse_code(output.text)
                    execution = barc.execute(code, task, qi, args.run_root)
                    canonical = inverse_prediction(execution.get('prediction'), view)
                    row = {'task_id': tid, 'test_index': qi, 'view': view,
                           'text': output.text, 'tokens': len(output.token_ids),
                           'finish_reason': output.finish_reason, 'code': code,
                           'execution': execution, 'canonical_prediction': canonical,
                           'seconds': time.time() - start}
                    barc.save(target, row)
                    print('VIEW', tid, qi, view, 'train rank', partial.rank_key(execution),
                          'tokens', row['tokens'], 'seconds', round(row['seconds'], 1), flush=True)
                rows.append(row)
            barc.save(selections, {'task_id': tid, 'test_index': qi, 'top2': rank_views(rows),
                                   'views': [r['view'] for r in rows]})
            print('FINISHED', tid, qi, flush=True)
    barc.save(args.run_root / 'generation_complete.json', {'queries': sum(len(data[t]['test']) for t in barc.TASKS),
                                                            'views_per_query': len(VIEWS), 'finished_at': time.time()})


def score(args):
    assert (args.run_root / 'generation_complete.json').exists(), 'Complete every view before opening labels'
    gold = json.loads(barc.SOLUTIONS.read_text())
    records = []
    for tid in barc.TASKS:
        queries = []
        for qi, answer in enumerate(gold[tid]):
            row = json.loads((args.run_root / f'{tid}_{qi}.json').read_text())
            predictions = [item['grid'] for item in row['top2']]
            queries.append({'test_index': qi, 'top1': bool(predictions and predictions[0] == answer),
                            'top2': answer in predictions,
                            'selected_training_ranks': [item['training_rank'] for item in row['top2']]})
        records.append({'task_id': tid, 'queries': queries,
                        'top1': all(q['top1'] for q in queries), 'top2': all(q['top2'] for q in queries)})
    result = {'tasks': len(records), 'tasks_top1': sum(r['top1'] for r in records),
              'tasks_top2': sum(r['top2'] for r in records),
              'solutions_sha256': barc.digest(barc.SOLUTIONS), 'records': records}
    barc.save(args.run_root / 'score.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['generate', 'score'])
    parser.add_argument('--run-root', type=Path, default=RUN)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=True)
    (generate if args.mode == 'generate' else score)(args)
