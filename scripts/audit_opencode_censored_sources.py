#!/usr/bin/env python3
"""Retrospectively test budget-censored ARC code without changing the run.

This host-only audit freezes archived solver.py files before executing them in
the existing networkless early-answer worker. Query labels are read only after
all predictions have been produced. Results are counterfactual: none of these
answers was submitted within the original run's budget.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

try:
    from scripts.opencode_early_answer_worker import WorkerConfig, _execute_query, _is_transform_stub
except ModuleNotFoundError:
    from opencode_early_answer_worker import WorkerConfig, _execute_query, _is_transform_stub


DEFAULT_SOLUTIONS = Path('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json')
DEFAULT_ARCHIVE_BASE = Path('/media/jcole75/8T/arc2026-runs')


def read(path: Path):
    return json.loads(path.read_text())


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def nonstub(source: bytes) -> bool:
    try:
        tree = ast.parse(source.decode('utf-8'))
    except (SyntaxError, UnicodeDecodeError):
        return False
    functions = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == 'transform']
    return len(functions) == 1 and not _is_transform_stub(functions[0])


def publish_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(data)


def run(control: Path, archive: Path, output: Path, solutions_path: Path) -> dict:
    if not archive.resolve().is_relative_to(DEFAULT_ARCHIVE_BASE.resolve()):
        raise ValueError('archive must be under the mounted 8T run store')
    if not output.resolve().is_relative_to(DEFAULT_ARCHIVE_BASE.resolve()):
        raise ValueError('output must be under the mounted 8T run store')
    if output.exists():
        raise FileExistsError(f'refusing to overwrite audit: {output}')
    plan = read(control / 'PLAN.json')
    challenge_path = control / 'challenges.json'
    if sha(challenge_path.read_bytes()) != plan['challenge_sha256']:
        raise ValueError('frozen challenge hash mismatch')
    if plan['run_id'] != archive.name:
        raise ValueError('run ID and archive name differ')
    budget = read(archive / 'BUDGET_RESULT.json')
    if budget['run_id'] != plan['run_id'] or budget['status'] != 'budget_censored':
        raise ValueError('expected a matching terminal budget-censored run')
    if not (archive / 'TERMINAL').is_file():
        raise ValueError('archived root has no terminal marker')
    records_path = archive / 'text/pilot/records.json'
    expected_record_sha = budget['post_stop_snapshot']['files']['records.json']['sha256']
    if sha(records_path.read_bytes()) != expected_record_sha:
        raise ValueError('record journal differs from post-stop snapshot')
    records = read(records_path)
    challenges = read(challenge_path)
    completed = {row['task_id'] for row in records['records']}
    if not completed.issubset(challenges):
        raise ValueError('record journal contains a task outside the panel')
    sources = []
    scratch = archive / 'text/pilot/scratch'
    for task_id in challenges:
        if task_id in completed:
            continue
        source_path = scratch / f'scratch_{task_id}/solver.py'
        if not source_path.is_file():
            continue
        if source_path.stat().st_mtime > budget['cutoff_unix']:
            raise ValueError(f'censored source has post-cutoff mtime: {task_id}')
        source = source_path.read_bytes()
        if not nonstub(source):
            continue
        sources.append((task_id, source, source_path.stat().st_mtime))
    output.mkdir(parents=True)
    snapshot_root = output / 'source_snapshots'
    fixture_parent = output / 'fixtures'
    config = WorkerConfig(timeout_seconds=15.0)
    predictions = []
    try:
        for task_id, source, source_mtime in sources:
            publish_new(snapshot_root / f'{task_id}.py', source)
            task = challenges[task_id]
            row = {'task_id': task_id, 'source_sha256': sha(source),
                   'source_mtime_unix': source_mtime, 'training': [], 'test': []}
            for i, pair in enumerate(task['train']):
                result = _execute_query(source, {'test_index': i, 'input': pair['input']},
                                        fixture_parent, config)
                row['training'].append({'index': i, 'status': result['status'],
                                        'matches_expected': result['status'] == 'ok' and result['grid'] == pair['output'],
                                        'error': result['error']})
            for i, pair in enumerate(task['test']):
                result = _execute_query(source, {'test_index': i, 'input': pair['input']},
                                        fixture_parent, config)
                row['test'].append({'index': i, 'status': result['status'],
                                    'grid': result['grid'], 'error': result['error'],
                                    'elapsed_seconds': result['elapsed_seconds']})
            predictions.append(row)
        publish_new(output / 'PREDICTIONS.json',
                    (json.dumps(predictions, sort_keys=True, indent=2) + '\n').encode())
        solutions = read(solutions_path)
        if not set(challenges).issubset(solutions):
            raise ValueError('host solutions do not cover panel')
        report = {'run_id': plan['run_id'], 'status': 'retrospective_not_submitted',
                  'panel_tasks': len(challenges), 'panel_queries': sum(len(x['test']) for x in challenges.values()),
                  'completed_tasks_at_budget': len(completed),
                  'nonstub_censored_sources': len(sources),
                  'predictions_sha256': sha((output / 'PREDICTIONS.json').read_bytes()),
                  'query_labels_used_only_after_prediction_publication': True,
                  'rows': []}
        for row in predictions:
            targets = solutions[row['task_id']]
            if len(targets) != len(row['test']):
                raise ValueError('solution query count mismatch')
            hits = sum(item['grid'] == target and item['status'] == 'ok'
                       for item, target in zip(row['test'], targets))
            report['rows'].append({'task_id': row['task_id'], 'source_sha256': row['source_sha256'],
                                   'training_passed': all(x['matches_expected'] for x in row['training']),
                                   'test_hits': hits, 'test_queries': len(targets),
                                   'test_statuses': [x['status'] for x in row['test']]})
        report['retrospective_test_hits'] = sum(row['test_hits'] for row in report['rows'])
        publish_new(output / 'REPORT.json',
                    (json.dumps(report, sort_keys=True, indent=2) + '\n').encode())
        return report
    finally:
        shutil.rmtree(fixture_parent, ignore_errors=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--solutions', type=Path, default=DEFAULT_SOLUTIONS)
    args = parser.parse_args()
    print(json.dumps(run(args.control, args.archive, args.output, args.solutions), indent=2))
