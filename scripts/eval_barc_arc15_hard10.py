#!/usr/bin/env python3
"""Bounded BARC induction reproduction; generate/verify without test labels, score later."""
import argparse
import ast
import collections
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/media/jcole75/8T')
MODEL = BASE / 'arc2026-models/barc/Llama-3.1-ARC-Potpourri-Induction-8B'
SOURCE = BASE / 'arc2026-models/barc/source'
RUN = BASE / 'arc2026-runs/barc/arc15_hard10_20260912'
TASKS = ['task_11', 'task_20', 'task_21', 'task_24', 'task_34', 'task_37', 'task_40', 'task_82', 'task_87', 'task_94']
CHALLENGES = ROOT / 'data/arc-agi-1-5_eval_set_100_hard_challenges.json'
SOLUTIONS = ROOT / 'data/arc-agi-1-5_eval_set_100_hard_solutions.json'
COLORS = ['Black', 'Blue', 'Red', 'Green', 'Yellow', 'Gray', 'Pink', 'Orange', 'Purple', 'Brown']
SYSTEM = 'You are a world-class puzzle solver with exceptional pattern recognition skills and expertise in Python programming. Your task is to analyze puzzles and provide Python solutions.'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def messages(task, index):
    # Literal format from upstream gen_dataset_both.py, with normal row/column grids.
    def grid(g):
        return '\n'.join(' '.join(COLORS[c] for c in row) for row in g) + '\n'
    q = 'Given input-output grid pairs as reference examples, carefully observe the patterns to predict the output grid for new test input. Each pair follows the same transformation rule. Grids are 2D arrays represented as strings, with cells (colors) separated by spaces and rows by newlines.'
    q += '\nHere are the input and output grids for the reference examples:\n'
    for i, pair in enumerate(task['train']):
        q += f"Example {i+1}\nInput:\n{grid(pair['input'])}\nOutput:\n{grid(pair['output'])}\n\n"
    q += 'Here is the input grid for the test example:\nInput:\n' + grid(task['test'][index]['input'])
    q += '\nWrite a Python function `transform` that can convert any given input grid to its corresponding output grid based on the pattern observed in the reference examples.'
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': q}]


def parse_code(response):
    blocks = re.findall(r'```(?:python|Python|py)?\s*\n(.*?)```', response, re.S)
    for code in ['\n\n'.join(blocks), *reversed(blocks), response]:
        try:
            tree = ast.parse(code)
            if any(isinstance(n, ast.FunctionDef) and n.name == 'transform' for n in tree.body):
                return code
        except SyntaxError:
            pass
    return None


WORKER = r'''
import contextlib, io, json, resource, signal, sys
resource.setrlimit(resource.RLIMIT_AS, (2*1024**3, 2*1024**3))
resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))
signal.alarm(10)
import numpy as np
import random
from common import *
payload = json.load(open('/work/input.json'))
code = open('/work/candidate.py').read()
def run(grid):
    random.seed(0); np.random.seed(0)
    ns = dict(globals())
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(code, ns)
        out = np.asarray(ns['transform'](np.array(grid, dtype=int)))
    if out.ndim != 2 or not all(1 <= d <= 30 for d in out.shape):
        raise ValueError('Invalid output shape')
    if not np.issubdtype(out.dtype, np.number) or not np.all(np.isfinite(out)) or not np.all(out == out.astype(int)) or np.any(out < 0) or np.any(out > 9):
        raise ValueError('Invalid output colors')
    return out.astype(int).tolist()
try:
    matches = [run(p['input']) == p['output'] for p in payload['train']]
    passed = all(matches)
    prediction = run(payload['test_input']) if passed else None
    result = {'train_pass': passed, 'train_matches': matches, 'prediction': prediction}
except Exception as e:
    result = {'train_pass': False, 'prediction': None, 'error': type(e).__name__ + ': ' + str(e)[:500]}
print(json.dumps(result))
'''


def execute(code, task, index, run_root):
    if code is None:
        return {'train_pass': False, 'prediction': None, 'error': 'No complete transform function'}
    with tempfile.TemporaryDirectory(prefix='candidate_', dir=run_root) as temp:
        d = Path(temp)
        (d / 'candidate.py').write_text(code)
        (d / 'input.json').write_text(json.dumps({'train': task['train'], 'test_input': task['test'][index]['input']}))
        (d / 'worker.py').write_text(WORKER)
        cmd = ['bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--cap-drop', 'ALL', '--clearenv',
               '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib', '--ro-bind', '/lib64', '/lib64',
               '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp', '--dir', '/deps',
               '--ro-bind', str(d), '/work', '--ro-bind', str(SOURCE / 'seeds/common.py'), '/deps/common.py']
        # Expose only numerical packages, no home directory, repository, credentials, or labels.
        for name in ['numpy', 'scipy', 'networkx']:
            spec = importlib.util.find_spec(name)
            if spec:
                package = Path(spec.origin).parent
                cmd += ['--ro-bind', str(package), '/deps/' + name]
                libs = package.parent / (name + '.libs')
                if libs.exists():
                    cmd += ['--ro-bind', str(libs), '/deps/' + libs.name]
        cmd += ['--setenv', 'PYTHONPATH', '/deps', '--setenv', 'OPENBLAS_NUM_THREADS', '1',
                '--setenv', 'OMP_NUM_THREADS', '1', '--chdir', '/work', '/usr/bin/python3', '/work/worker.py']
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if p.returncode:
                return {'train_pass': False, 'prediction': None, 'error': f'sandbox exit {p.returncode}: {p.stderr[-500:]}'}
            return json.loads(p.stdout)
        except (subprocess.TimeoutExpired, ValueError) as e:
            return {'train_pass': False, 'prediction': None, 'error': str(e)[:500]}


def top_predictions(results):
    votes = collections.Counter(json.dumps(r['prediction']) for r in results if r['train_pass'] and r['prediction'] is not None)
    return [{'grid': json.loads(grid), 'votes': count} for grid, count in votes.most_common(2)]


def generate(args):
    import importlib.metadata
    import fcntl
    lock = open(args.run_root / 'generation.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    data = json.loads(CHALLENGES.read_text())
    assert all(set(p) == {'input'} for t in TASKS for p in data[t]['test'])
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prompts = []
    for tid in TASKS:
        for i in range(len(data[tid]['test'])):
            msg = messages(data[tid], i)
            prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            prompts.append({'task_id': tid, 'test_index': i, 'messages': msg, 'prompt': prompt,
                            'prompt_tokens': len(tokenizer.encode(prompt, add_special_tokens=False))})
    config = {'task_ids': TASKS, 'samples_per_query': args.samples, 'max_new_tokens': 1536,
              'temperature': 0.8, 'top_p': 1.0, 'seed': 20260912, 'dtype': 'bfloat16',
              'selection': 'Top two output frequencies among programs passing every training example; no fallback',
              'challenge_sha256': digest(CHALLENGES), 'source_commit': subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
              'model_revision': '12052180d2fe61e7bddf7e945b69fd94ab11b655',
              'script_sha256': digest(__file__), 'packages': {x: importlib.metadata.version(x) for x in ['torch', 'transformers', 'vllm', 'numpy']}}
    if (args.run_root / 'protocol.json').exists():
        assert json.loads((args.run_root / 'protocol.json').read_text()) == config, 'Resume protocol changed'
    save(args.run_root / 'protocol.json', config)
    save(args.run_root / 'prompts.json', prompts)
    print('PREFLIGHT', json.dumps({p['task_id'] + ':' + str(p['test_index']): p['prompt_tokens'] for p in prompts}), flush=True)
    max_len = max(p['prompt_tokens'] for p in prompts) + 1536
    llm = LLM(model=str(MODEL), dtype='bfloat16', max_model_len=max_len,
              gpu_memory_utilization=0.90, enforce_eager=True, max_num_seqs=16,
              max_num_batched_tokens=4096, enable_prefix_caching=True, seed=20260912)
    for pi, p in enumerate(prompts):
        tid, qi = p['task_id'], p['test_index']
        target = args.run_root / f'{tid}_{qi}.json'
        if target.exists():
            continue
        start = time.time()
        raw_path = args.run_root / f'{tid}_{qi}.raw.json'
        if raw_path.exists():
            raw = json.loads(raw_path.read_text())
        else:
            out = llm.generate([p['prompt']], SamplingParams(n=args.samples, temperature=0.8, top_p=1.0,
                               max_tokens=1536, seed=20260912 + pi), use_tqdm=False)[0]
            raw = [{'text': o.text, 'tokens': len(o.token_ids), 'finish_reason': o.finish_reason} for o in out.outputs]
            save(raw_path, raw)
        codes = [parse_code(r['text']) for r in raw]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            checks = list(pool.map(lambda code: execute(code, data[tid], qi, args.run_root), codes))
        record = {'task_id': tid, 'test_index': qi, 'seconds': time.time() - start,
                  'samples': [dict(r, code=c, execution=e) for r, c, e in zip(raw, codes, checks)],
                  'top2': top_predictions(checks)}
        save(target, record)
        print('FINISHED', tid, qi, 'train_pass', sum(e['train_pass'] for e in checks),
              'tokens', sum(r['tokens'] for r in raw), 'seconds', round(record['seconds'], 1), flush=True)
    save(args.run_root / 'generation_complete.json', {'queries': len(prompts), 'finished_at': time.time()})


def score(args):
    assert (args.run_root / 'generation_complete.json').exists(), 'Generate all queries before opening labels'
    gold = json.loads(SOLUTIONS.read_text())
    records = []
    for tid in TASKS:
        queries = []
        for qi, output in enumerate(gold[tid]):
            r = json.loads((args.run_root / f'{tid}_{qi}.json').read_text())
            grids = [p['grid'] for p in r['top2']]
            queries.append({'test_index': qi, 'top1': bool(grids and grids[0] == output), 'top2': output in grids,
                            'train_passing_samples': sum(s['execution']['train_pass'] for s in r['samples']),
                            'truncated_samples': sum(s['finish_reason'] == 'length' for s in r['samples'])})
        records.append({'task_id': tid, 'queries': queries, 'top1': all(q['top1'] for q in queries),
                        'top2': all(q['top2'] for q in queries)})
    result = {'tasks': len(records), 'queries': sum(len(r['queries']) for r in records),
              'tasks_top1': sum(r['top1'] for r in records), 'tasks_top2': sum(r['top2'] for r in records),
              'queries_top1': sum(q['top1'] for r in records for q in r['queries']),
              'queries_top2': sum(q['top2'] for r in records for q in r['queries']),
              'solutions_sha256': digest(SOLUTIONS), 'records': records}
    save(args.run_root / 'score.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['generate', 'score'])
    parser.add_argument('--run-root', type=Path, default=RUN)
    parser.add_argument('--samples', type=int, default=64)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=True)
    (generate if args.mode == 'generate' else score)(args)
