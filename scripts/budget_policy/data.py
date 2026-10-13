"""Load saved responses and compute features without query outputs/labels."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from direct_arm import build_prompt, parse_grid


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def valid_grid(grid):
    return (isinstance(grid, list) and bool(grid) and bool(grid[0])
            and all(isinstance(row, list) and len(row) == len(grid[0])
                    and all(type(x) is int and 0 <= x <= 9 for x in row) for row in grid))


def frozen_grid(grid):
    return tuple(map(tuple, grid)) if valid_grid(grid) else None


@dataclass(frozen=True)
class Response:
    tokens: int | None
    grid: object
    finish: str
    chain_step: int = 0


def load_arm(path, attempt=1, followup=False):
    path = Path(path)
    if any(part.startswith('arc3-') for part in path.parts):
        raise ValueError('protected source')
    submission = json.loads((path / 'submission.json').read_text()) if (path / 'submission.json').exists() else {}
    result = {}
    for line in (path / 'records.jsonl').read_text().splitlines():
        row = json.loads(line)
        if not followup and (row.get('attempt', 1) != attempt or row.get('second_guess')):
            continue
        if type(row.get('test_index')) is not int:
            continue  # joint-output arms require a different observation unit
        key = row['task'], row['test_index']
        if key in result:
            raise ValueError(f'duplicate response: {key}')
        grid = row.get('second' if followup else 'grid')
        if not followup and key[0] in submission:
            grid = submission[key[0]][key[1]].get(f'attempt_{attempt}')
        elif not followup and grid is None:
            trace = path / 'traces' / f'{key[0]}_{key[1]}_a{attempt}.json.gz'
            if trace.exists():
                with gzip.open(trace, 'rt') as handle:
                    grid = parse_grid(json.load(handle).get('content') or '')
        # Placeholder [[0]] is not a response if the parser did not return it.
        if not followup and row.get('parsed') is not True:
            grid = None
        result[key] = Response((row.get('usage') or {}).get('completion_tokens'),
                               frozen_grid(grid), row.get('finish', 'error'), row.get('chain_step', 0))
    return result


FEATURE_NAMES = ['prompt_tokens', 'prompt_chars', 'train_pairs', 'test_inputs',
                 'train_input_cells', 'train_output_cells', 'test_input_cells',
                 'max_grid_cells', 'max_height', 'max_width', 'output_input_area_ratio', 'test_index']


def features(challenges, template, tokenizer):
    keys, values, raw = [], [], {}
    for task in sorted(challenges):
        challenge = challenges[task]
        train_in = [p['input'] for p in challenge['train']]
        train_out = [p['output'] for p in challenge['train']]
        cells = lambda g: len(g) * len(g[0])
        for index, pair in enumerate(challenge['test']):
            # Test output fields, if accidentally present, are never referenced.
            clean = {'train': challenge['train'], 'test': [{'input': p['input']} for p in challenge['test']]}
            prompt = build_prompt(template, clean, index)
            grids = train_in + train_out + [pair['input']]
            vector = [len(tokenizer.encode(prompt).ids) + 52, len(prompt), len(train_in),
                      len(challenge['test']), sum(map(cells, train_in)), sum(map(cells, train_out)),
                      cells(pair['input']), max(map(cells, grids)), max(map(len, grids)),
                      max(len(g[0]) for g in grids),
                      sum(map(cells, train_out)) / max(1, sum(map(cells, train_in))), index]
            key = task, index
            keys.append(key)
            values.append(vector)
            raw[key] = dict(zip(FEATURE_NAMES, vector))
            raw[key]['task_chars'] = len(json.dumps(clean))
    return keys, np.log1p(np.array(values, dtype=float)), raw


def fold_tasks(task_ids, folds=6, seed=20261012):
    tasks = sorted(task_ids)
    np.random.default_rng(seed).shuffle(tasks)
    return [tasks[index::folds] for index in range(folds)]


def ridge_predict(train_x, train_y, test_x, penalty=20.):
    """Strong shrinkage is fixed before analysis; no hyperparameter label search."""
    mean, scale = train_x.mean(axis=0), train_x.std(axis=0)
    scale = np.maximum(scale, .1)
    x = np.c_[np.ones(len(train_x)), (train_x - mean) / scale]
    test = np.c_[np.ones(len(test_x)), (test_x - mean) / scale]
    regularizer = np.eye(x.shape[1]) * penalty
    regularizer[0, 0] = 0
    coefficients = np.linalg.solve(x.T @ x + regularizer, x.T @ train_y)
    return test @ coefficients


def predict(keys, x, arm, solutions, train_tasks, test_tasks, caps, missing_tokens=102400):
    """Every target derives only from training tasks; every output of a task stays together."""
    train = np.array([i for i, (task, _) in enumerate(keys) if task in set(train_tasks)
                      and (task, keys[i][1]) in arm and arm[keys[i]].tokens is not None], dtype=int)
    test = np.array([i for i, (task, _) in enumerate(keys) if task in set(test_tasks)], dtype=int)
    if set(train_tasks) & set(test_tasks):
        raise ValueError('task leakage in predictor')
    responses = [arm[keys[i]] for i in train]
    correct = np.array([response.grid == frozen_grid(solutions[keys[i][0]][keys[i][1]])
                        for i, response in zip(train, responses)])
    natural = np.array([response.tokens for response in responses], dtype=float)
    logcost = ridge_predict(x[train], np.log1p(natural), x[test])
    predictions = {keys[i]: {'cost': float(np.expm1(np.clip(v, 7, 13))), 'p': {}, 'c': {}}
                   for i, v in zip(test, logcost)}
    for cap in caps:
        prob = ridge_predict(x[train], (correct & (natural <= cap)).astype(float), x[test])
        cost = ridge_predict(x[train], np.minimum(natural, cap), x[test])
        for i, p, c in zip(test, prob, cost):
            predictions[keys[i]]['p'][cap] = float(np.clip(p, .01, .99))
            predictions[keys[i]]['c'][cap] = float(np.clip(c, 4096, cap))
    # More budget cannot remove a saved correct terminal answer. Preserve this
    # constraint after separate shrunken regressions, without using heldout labels.
    for prediction in predictions.values():
        for low, high in zip(caps, caps[1:]):
            prediction['p'][high] = max(prediction['p'][low], prediction['p'][high])
            prediction['c'][high] = max(prediction['c'][low], prediction['c'][high])
    return predictions


def crossfit(keys, x, arm, solutions, task_ids, caps, folds=6, seed=20261012):
    groups = fold_tasks(task_ids, folds, seed)
    output = {}
    for heldout in groups:
        output.update(predict(keys, x, arm, solutions, set(task_ids) - set(heldout), heldout, caps))
    return output, groups
