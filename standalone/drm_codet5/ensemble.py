"""Model-independent ARC validation and selection. No solution-file access."""
import hashlib
import json
import math
import os
from pathlib import Path


def valid_grid(grid):
    return (isinstance(grid, list) and 1 <= len(grid) <= 30
            and all(isinstance(row, list) and 1 <= len(row) <= 30 for row in grid)
            and len({len(row) for row in grid}) == 1
            and all(type(x) is int and 0 <= x <= 9 for row in grid for x in row))


def grid_key(grid):
    return tuple(tuple(row) for row in grid)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, separators=(',', ':'), allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def challenge_only(raw):
    """Project visible or hidden challenge JSON to the solver's allowed fields."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError('Expected a nonempty task mapping')
    result = {}
    for task_id, task in raw.items():
        train = [{'input': pair['input'], 'output': pair['output']}
                 for pair in task['train']]
        test = [{'input': pair['input']} for pair in task['test']]
        if not train or not test:
            raise ValueError(f'{task_id}: missing training or test examples')
        for pair in train + test:
            if not all(valid_grid(grid) for grid in pair.values()):
                raise ValueError(f'{task_id}: invalid grid')
        result[task_id] = {'train': train, 'test': test}
    return result


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def ranked_grids(candidates):
    """Engines supply ranks; their raw votes and likelihoods are incomparable."""
    seen = set()
    for candidate in candidates:
        grid = candidate.get('grid')
        if valid_grid(grid) and grid_key(grid) not in seen:
            seen.add(grid_key(grid))
            yield grid


def choose(candidates_by_model, priority, weights, policy='agreement_rank', candidate_limit=2):
    if candidate_limit < 1:
        raise ValueError('candidate_limit must be positive')
    lists = {name: list(ranked_grids(candidates_by_model.get(name, [])))[:candidate_limit]
             for name in priority}
    if policy == 'one_each':
        # Reproduces the saved DRM one-per-model comparison when only DRM is on.
        result = []
        for rank in range(max(map(len, lists.values()), default=0)):
            for name in priority:
                if rank < len(lists[name]) and lists[name][rank] not in result:
                    result.append(lists[name][rank])
                    if len(result) == 2:
                        return result
        return result
    if policy != 'agreement_rank':
        raise ValueError(f'Unknown selection policy {policy}')
    # Equal model influence by default. Agreement accumulates support, and each
    # model's second-ranked grid has half the weight of its first-ranked grid.
    scores, originals, order = {}, {}, {}
    for model_index, name in enumerate(priority):
        weight = float(weights.get(name, 1.0))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError('Model weights must be positive and finite')
        for rank, grid in enumerate(lists[name]):
            key = grid_key(grid)
            scores[key] = scores.get(key, 0.0) + weight / (rank + 1)
            originals[key] = grid
            order.setdefault(key, (rank, model_index))
    keys = sorted(scores, key=lambda key: (-scores[key], order[key], key))
    return [originals[key] for key in keys[:2]]


def make_submission(challenges, predictions, priority, weights, policy, candidate_limit=2):
    submission, coverage = {}, {'queries': 0, 'predicted': 0, 'fallback': 0,
                                'sibling_copies': 0, 'per_model': {}}
    for task_id, task in challenges.items():
        submission[task_id] = []
        for query_index, query in enumerate(task['test']):
            by_model = {}
            for name in priority:
                rows = predictions.get(name, {}).get(task_id, [])
                by_model[name] = rows[query_index] if query_index < len(rows) else []
                if list(ranked_grids(by_model[name])):
                    coverage['per_model'][name] = coverage['per_model'].get(name, 0) + 1
            selected = choose(by_model, priority, weights, policy, candidate_limit)
            coverage['queries'] += 1
            if selected:
                coverage['predicted'] += 1
            else:
                # Format safety only; explicitly counted as no model prediction.
                selected = [query['input']]
                coverage['fallback'] += 1
            if len(selected) == 1:
                selected.append(selected[0])
                coverage['sibling_copies'] += 1
            submission[task_id].append(dict(zip(('attempt_1', 'attempt_2'), selected)))
    return submission, coverage
