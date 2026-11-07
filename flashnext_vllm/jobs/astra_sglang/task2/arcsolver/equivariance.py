"""Optional CPU second guesses from example-verified program symmetries.

Every derived program is checked against the training examples. This module
never reads evaluation solutions or calls a model. Derived variants do not
count as independent model votes and never displace a verified first guess.
"""
import ast
from collections import Counter
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
import time

from .grids import atomic_json, rank_candidates, valid_grid
from .sandbox import Sandbox


class RenameTransform(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if node.name == 'transform':
            node.name = 'equivariance_base_transform'
        return node

    def visit_Name(self, node):
        if node.id == 'transform':
            node.id = 'equivariance_base_transform'
        return node


def variants():
    identity = list(range(10))
    result = [(f'd4-flip{int(flip)}-rot{k}', flip, k, identity)
              for flip in (False, True) for k in range(4) if flip or k]
    rng = random.Random(2026)
    colors = []
    for _ in range(10):
        values = list(range(1, 10))
        rng.shuffle(values)
        colors.append([0] + values)
    colors.append([0] + list(range(9, 0, -1)))
    result.extend((f'color-{i}', False, 0, p) for i, p in enumerate(colors))
    return result


def wrap(code, flip, rotation, permutation):
    tree = ast.fix_missing_locations(RenameTransform().visit(ast.parse(code)))
    inverse = [permutation.index(i) for i in range(10)]
    return ast.unparse(tree) + f'''

def transform(grid):
    a = np.asarray(grid, dtype=int)
    if {flip!r}:
        a = np.fliplr(a)
    a = np.rot90(a, {rotation})
    a = np.asarray({permutation!r}, dtype=int)[a]
    b = np.asarray(equivariance_base_transform(a.tolist()), dtype=int)
    b = np.asarray({inverse!r}, dtype=int)[b]
    b = np.rot90(b, {-rotation})
    if {flip!r}:
        b = np.fliplr(b)
    return b.tolist()
'''


def derive(tid, task, records, workdir, deadline, task_seconds=4.0):
    started = time.time()
    stop = min(deadline, started + task_seconds)
    baseline = rank_candidates(task, records)
    verified = []
    for j in range(len(task['test'])):
        verified.append({json.dumps(c['test'][j], separators=(',', ':'))
                         for r in records for c in r.get('candidates', [])
                         if c.get('n_ok') == len(task['train']) and j < len(c.get('test', []))
                         and valid_grid(c['test'][j])})
    originals = []
    seen = set()
    if any(len(v) == 1 for v in verified):
        for record in records:
            for candidate in record.get('candidates', []):
                code = candidate.get('code')
                if (candidate.get('n_ok') == len(task['train']) and isinstance(code, str)
                        and len(candidate.get('test', [])) == len(task['test'])
                        and all(valid_grid(g) for g in candidate['test'])):
                    digest = hashlib.sha256(code.encode()).hexdigest()
                    if digest not in seen:
                        originals.append((digest, code))
                        seen.add(digest)
    generated = []
    checked = 0
    sandbox = None
    try:
        # Leave room for the bounded worker startup and one final execution.
        if originals and time.time() < deadline - 32:
            sandbox = Sandbox(task, str(workdir), timeout=0.5)
            for digest, source in originals:
                for name, flip, rotation, permutation in variants():
                    if time.time() >= stop:
                        break
                    checked += 1
                    try:
                        candidate, _ = sandbox.verify(wrap(source, flip, rotation, permutation))
                        if (candidate['n_ok'] == len(task['train'])
                                and all(valid_grid(g) for g in candidate['test'])):
                            generated.append({'parent_sha256': digest, 'variant': name,
                                              'test': candidate['test']})
                    except Exception:
                        continue
                if time.time() >= stop:
                    break
    finally:
        if sandbox:
            sandbox.close()
    selected = json.loads(json.dumps(baseline))
    for j, originals_for_output in enumerate(verified):
        if len(originals_for_output) != 1:
            continue
        votes = Counter(json.dumps(c['test'][j], separators=(',', ':')) for c in generated
                        if json.dumps(c['test'][j], separators=(',', ':')) not in originals_for_output)
        if votes:
            key = max(sorted(votes), key=votes.get)
            selected[j]['attempt_2'] = json.loads(key)
    return {'task_id': tid, 'checked': checked, 'accepted': len(generated),
            'derived_predictions': generated, 'baseline': baseline, 'selected': selected,
            'seconds': time.time() - started, 'completed_epoch': time.time()}


def postprocess(tasks, work, deadline, workers=4):
    """Atomically improve second guesses, stopping within a bounded CPU phase."""
    work = Path(work)
    submission = json.loads((work / 'submission.json').read_text())
    # A task-id subset run saves only its own tasks; never index missing ones.
    tasks = {tid: {'train': task['train'], 'test': [{'input': p['input']} for p in task['test']]}
             for tid, task in tasks.items() if tid in submission}
    records = {tid: [] for tid in tasks}
    for path in (work / 'records').glob('*.json'):
        record = json.loads(path.read_text())
        if record.get('task_id') in records:
            records[record['task_id']].append(record)
    submission = json.loads((work / 'submission.json').read_text())
    initial = json.loads(json.dumps(submission))
    directory = work / 'equivariance'
    directory.mkdir(exist_ok=True)
    sandboxes = work / 'equivariance-sandboxes'
    sandboxes.mkdir(exist_ok=True)
    started = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(derive, tid, task, records[tid], sandboxes, deadline)
                   for tid, task in tasks.items()]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            tid = result['task_id']
            # Unexpected stale records must not replace an already saved guess.
            if result['baseline'] == initial[tid]:
                submission[tid] = result['selected']
                atomic_json(work / 'submission.json', submission)
            else:
                result['selected'] = initial[tid]
                result['skipped'] = 'Saved prediction differs from reconstructed source records.'
            atomic_json(directory / f'{tid}.json', result)
            results.append(result)
    summary = {'seconds': time.time() - started, 'tasks': len(tasks),
               'checked': sum(r['checked'] for r in results),
               'accepted': sum(r['accepted'] for r in results),
               'changed_guesses': sum(a != b for tid in tasks for a, b in zip(initial[tid], submission[tid])),
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'deadline_epoch': deadline, 'workers': workers,
               'scope': 'CPU-derived second guesses, each exact-verified on all training examples.'}
    atomic_json(work / 'equivariance-summary.json', summary)
    print('Program symmetry postprocessing: ' + json.dumps(summary), flush=True)
    return summary
