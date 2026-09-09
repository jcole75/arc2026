#!/usr/bin/env python3
"""Measure source-delivery timing from frozen native training-watch receipts.

No query correctness is read or used. Validation timestamps are not treated
as exact file-write timestamps or as publicly available prediction times.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

SEEDED_STUB_SHA256 = 'aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c'


def summarize(records):
    unique = {}
    for row in records['records']:
        unique.setdefault(row['task_id'], row)
    tasks = []
    for task_id, row in sorted(unique.items()):
        stages = [s for s in row.get('stages', []) if s.get('name') == 'solver']
        if len(stages) != 1:
            raise ValueError('Expected one solver stage per task')
        stage = stages[0]
        result = stage.get('model_result') or {}
        journal = result.get('training_snapshot_journal') or []
        nonstub = [s for s in journal if s.get('solver_sha256') != SEEDED_STUB_SHA256]
        passes = [s for s in nonstub if s.get('passed')]
        first = min((s['elapsed_seconds'] for s in nonstub), default=None)
        passed = min((s['elapsed_seconds'] for s in passes), default=None)
        stage_seconds = stage.get('seconds')
        task_seconds = row.get('seconds')
        # Task time begins before the stage, so this upper-bounds post-pass
        # generation/finalization overhead, including task setup before it.
        tail_bound = task_seconds - passed if passed is not None and task_seconds is not None else None
        if tail_bound is not None and tail_bound < -1:
            raise ValueError('Inconsistent task and verifier clocks')
        tasks.append({'task_id': task_id, 'task_seconds': task_seconds,
                      'solver_stage_seconds': stage_seconds,
                      'first_nonstub_validation_seconds': first,
                      'first_training_pass_seconds': passed,
                      'post_pass_tail_upper_bound_seconds': tail_bound,
                      'nonstub_versions_validated': len(nonstub),
                      'stop_reason': result.get('stop_reason'),
                      'first_candidate_fraction_of_task_time': first / task_seconds
                      if first is not None and task_seconds else None})
    def values(key):
        return [t[key] for t in tasks if t[key] is not None]
    return {'tasks': tasks, 'task_count': len(tasks),
            'training_passes_observed': len(values('first_training_pass_seconds')),
            'median_first_nonstub_validation_seconds': statistics.median(values('first_nonstub_validation_seconds'))
                if values('first_nonstub_validation_seconds') else None,
            'median_first_candidate_fraction_of_task_time': statistics.median(values('first_candidate_fraction_of_task_time'))
                if values('first_candidate_fraction_of_task_time') else None,
            'max_post_pass_tail_upper_bound_seconds': max(values('post_pass_tail_upper_bound_seconds'), default=None),
            'validated_watch_stops': sum(t['stop_reason'] == 'validated_watch' for t in tasks)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    raw = args.records.read_bytes()
    result = {'schema': 'rlm-candidate-timing-v1',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'source_records': str(args.records),
              'source_records_sha256': hashlib.sha256(raw).hexdigest(),
              'query_correctness_used': False, **summarize(json.loads(raw))}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'tasks'}))


if __name__ == '__main__':
    main()
