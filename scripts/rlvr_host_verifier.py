#!/usr/bin/env python3
"""Recheck frozen solver predictions; calculate every reward pixel in the host."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

try:
    from .rlvr_core import valid_grid
except ImportError:
    from rlvr_core import valid_grid


RUNNER = r'''
import contextlib, io, json
from pathlib import Path
data = json.loads(Path('arc_data.json').read_text())
rows = []
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from solver import transform
except BaseException as error:
    transform = None
for index, pair in enumerate(data['train']):
    supplied = [list(row) for row in pair['input']]
    original = [list(row) for row in supplied]
    actual, failure = None, None
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            actual = transform(supplied)
            actual = actual.tolist() if hasattr(actual, 'tolist') else actual
            # Detach arbitrary Python return objects before the host comparison.
            actual = json.loads(json.dumps(actual))
    except BaseException as error:
        actual, failure = None, type(error).__name__
    rows.append({'index': index, 'prediction': actual, 'input_mutated': supplied != original,
                 'exception': failure})
print('RLVR_TRAINING_PREDICTIONS=' + json.dumps(rows))
'''


def score_training_predictions(task, rows, *, source_written):
    pairs = task['train']
    if not pairs or len(rows) != len(pairs):
        raise ValueError('complete training-pair predictions required')
    if [row.get('index') for row in rows] != list(range(len(pairs))):
        raise ValueError('duplicate or missing training-pair prediction')
    accuracies, evidence = [], []
    for pair, row in zip(pairs, rows, strict=True):
        target, actual = pair['output'], row.get('prediction')
        if not valid_grid(target):
            raise ValueError('invalid host training label')
        total = sum(map(len, target))
        valid = (source_written and row.get('input_mutated') is False and not row.get('exception')
                 and valid_grid(actual) and len(actual) == len(target) and len(actual[0]) == len(target[0]))
        matched = sum(a == b for ar, br in zip(actual, target) for a, b in zip(ar, br)) if valid else 0
        accuracies.append(matched / total)
        evidence.append({'index': row['index'], 'matched': matched, 'total': total,
                         'exact': bool(valid and actual == target)})
    exact = sum(row['exact'] for row in evidence)
    return {'source_written': source_written, 'training_perfect': exact == len(pairs),
            'exact_pairs': exact, 'total_pairs': len(pairs), 'exact_pair_fraction': exact / len(pairs),
            'minimum_pair_accuracy': min(accuracies), 'mean_pair_accuracy': sum(accuracies) / len(pairs),
            'pair_accuracies': accuracies, 'pair_evidence': evidence,
            'reward_receipt_version': 'host_predictions_v1'}


def phase_records(records, task_id, query_count, phase='first'):
    """Select one complete, immutable solver source without crossing phases."""
    if (query_count <= 0 or len(records) != query_count or
            {r.get('test_index') for r in records} != set(range(query_count)) or
            any(r.get('task_id') != task_id for r in records)):
        raise ValueError('incomplete or foreign whole-task records')
    if phase == 'second':
        if not all((r.get('second_answer') or {}).get('attempted') is True for r in records):
            raise ValueError('second host verification requires a complete attempted phase')
        selected = [r.get('second_answer_record') or {} for r in records]
        if any((a.get('task_id'), a.get('test_index')) != (b.get('task_id'), b.get('test_index'))
               for a, b in zip(selected, records, strict=True)):
            raise ValueError('second host verification has crossed output identities')
    elif phase == 'first':
        selected = records
    else:
        raise ValueError('unknown answer phase')
    if (any(r.get('solver_source_final') != selected[0].get('solver_source_final') for r in selected)
            or any(r.get('source_written') != selected[0].get('source_written') for r in selected)):
        raise ValueError('conflicting frozen solver sources')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--phase', choices=['first', 'second'], default='first')
    args = parser.parse_args()
    task = json.loads((args.episode / 'challenges.json').read_text())[args.task_id]
    records = json.loads((args.episode / 'records.json').read_text())['records']
    records = phase_records(records, args.task_id, len(task['test']), args.phase)
    source = records[0].get('solver_source_final') or ''
    written = records[0].get('source_written') is True
    rows = [{'index': i, 'prediction': None, 'input_mutated': False} for i in range(len(task['train']))]
    if written:
        source_root = Path(os.environ['ARC_RLVR_SOURCE'])
        sys.path[:0] = [str(source_root / 'scripts'), str(source_root)]
        import eval_opencode_precommit_reconcile_arc2 as protocol
        fixture = args.episode / ('host_training_recheck' if args.phase == 'first' else 'host_second_training_recheck')
        fixture.mkdir(exist_ok=False)
        (fixture / 'solver.py').write_text(source)
        # Only training data is supplied. The comparison targets remain in this
        # host process, and no query label or test input is executed here.
        (fixture / 'arc_data.json').write_text(json.dumps({'train': task['train'], 'test_inputs': []}))
        (fixture / 'recheck.py').write_text(RUNNER)
        python = protocol._solver_python_bin(sandbox=True, sandbox_network_mode='isolated', sandbox_python_bin=None)
        try:
            result = protocol._run_solver_command(fixture, [python, 'recheck.py'],
                         bwrap_bin='/usr/bin/bwrap', sandbox=True, sandbox_network_mode='isolated', timeout_s=30)
        except subprocess.TimeoutExpired:
            result = None
        if result is not None:
            markers = [line.partition('=')[2] for line in result.stdout.splitlines()
                       if line.startswith('RLVR_TRAINING_PREDICTIONS=')]
            if result.returncode or len(markers) != 1:
                raise ValueError('training recheck failed or returned an ambiguous receipt')
            rows = json.loads(markers[0])
    metrics = score_training_predictions(task, rows, source_written=written)
    receipt = {'metrics': metrics, 'predictions': rows, 'training_only': True,
               'phase': args.phase, 'task_id': args.task_id,
               'source_sha256': hashlib.sha256(source.encode()).hexdigest()}
    name = 'HOST_TRAINING_RECEIPT.json' if args.phase == 'first' else 'HOST_SECOND_TRAINING_RECEIPT.json'
    (args.episode / name).write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
