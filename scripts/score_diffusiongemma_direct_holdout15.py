#!/usr/bin/env python3
"""Host-only official-query score and generation-time curve for direct grids."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def score(generated_root: Path, challenges_path: Path, solutions_path: Path,
          plan_path: Path) -> dict:
    if not (generated_root / 'COMPLETED').is_file():
        raise ValueError('generation is not terminal')
    records_path = generated_root / 'records.json'
    submission_path = generated_root / 'submission.json'
    records, submission = read(records_path), read(submission_path)
    plan, challenges = read(plan_path), read(challenges_path)
    if digest(challenges_path) != plan['challenge_sha256']:
        raise ValueError('input-only challenge hash differs from frozen plan')
    if set(challenges) != set(plan['panel_ids']) or set(submission) != set(challenges):
        raise ValueError('panel or submission task IDs differ')
    if len(challenges) != plan['task_count']:
        raise ValueError('task count differs from frozen plan')
    if not all(all(set(item) == {'input'} for item in task['test'])
               for task in challenges.values()):
        raise ValueError('remote challenge includes more than test inputs')
    expected = {(task_id, index) for task_id, task in challenges.items()
                for index in range(len(task['test']))}
    keys = [(row['task_id'], row['test_index']) for row in records]
    if len(keys) != len(expected) or set(keys) != expected or len(set(keys)) != len(keys):
        raise ValueError('generation records do not cover the full query panel exactly once')
    if len(expected) != plan['query_count']:
        raise ValueError('query count differs from frozen plan')
    solutions = read(solutions_path)  # Never loaded by the remote generator.
    if not set(challenges).issubset(solutions):
        raise ValueError('host solutions do not cover the frozen panel')
    for task_id, task in challenges.items():
        if len(submission[task_id]) != len(task['test']):
            raise ValueError(f'submission query count differs: {task_id}')
        if len(solutions[task_id]) != len(task['test']):
            raise ValueError(f'host solution query count differs: {task_id}')
    hits1 = hits2 = 0
    curve = []
    outcomes = []
    last_elapsed = 0.0
    for row in records:
        task_id, index = row['task_id'], row['test_index']
        attempts = row['attempts']
        if len(attempts) != 2:
            raise ValueError('expected two generated candidates per query')
        submitted = submission[task_id][index]
        for attempt_index, attempt in enumerate(attempts, 1):
            if submitted[f'attempt_{attempt_index}'] != (attempt['prediction'] or []):
                raise ValueError('saved submission and immutable record differ')
        target = solutions[task_id][index]
        top1 = attempts[0]['prediction'] == target
        top2 = top1 or attempts[1]['prediction'] == target
        hits1 += int(top1)
        hits2 += int(top2)
        elapsed = float(row['elapsed_seconds_since_start'])
        if elapsed < last_elapsed:
            raise ValueError('generation timeline is not monotone')
        last_elapsed = elapsed
        outcomes.append({'task_id': task_id, 'test_index': index,
                         'top1_hit': top1, 'top2_hit': top2,
                         'parseable_candidates': sum(a['prediction'] is not None for a in attempts)})
        curve.append({'elapsed_seconds_since_generator_start': elapsed,
                      'generated_queries': len(curve) + 1,
                      'top1_query_hits': hits1, 'top2_query_hits': hits2,
                      'query_denominator': len(expected)})
    terminal_elapsed = float((generated_root / 'COMPLETED').read_text()) - float(
        (generated_root / 'STARTED').read_text())
    if terminal_elapsed + 1e-3 < last_elapsed:
        raise ValueError('terminal clock precedes last prediction')
    curve.append({'elapsed_seconds_since_generator_start': terminal_elapsed,
                  'generated_queries': len(expected), 'top1_query_hits': hits1,
                  'top2_query_hits': hits2, 'query_denominator': len(expected),
                  'terminal': True})
    return {'schema': 'diffusiongemma-direct-host-score-v1',
            'run_id': plan['run_id'], 'generated_utc': datetime.now(timezone.utc).isoformat(),
            'score_basis': 'exact grid on all fixed ARC-2 evaluation queries',
            'clock_basis': 'generator STARTED to COMPLETED; excludes container launch and host scoring',
            'task_count': len(challenges), 'query_count': len(expected),
            'top1_query_hits': hits1, 'top2_query_hits': hits2,
            'top1_query_rate': hits1 / len(expected),
            'top2_query_rate': hits2 / len(expected),
            'generation_seconds': terminal_elapsed,
            'records_sha256': digest(records_path),
            'submission_sha256': digest(submission_path),
            'challenge_sha256': digest(challenges_path),
            'solutions_sha256_host_only': digest(solutions_path),
            'query_answers_available_to_generation': False,
            'outcomes': outcomes, 'curve': curve}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--generated-root', type=Path, required=True)
    parser.add_argument('--challenges', type=Path, required=True)
    parser.add_argument('--solutions', type=Path,
                        default=ROOT / 'data/arc-agi-2_evaluation_solutions.json')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = score(args.generated_root, args.challenges, args.solutions, args.plan)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in (
        'task_count', 'query_count', 'top1_query_hits', 'top2_query_hits',
        'generation_seconds')}))


if __name__ == '__main__':
    main()
