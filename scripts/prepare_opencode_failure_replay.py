#!/usr/bin/env python3
"""Freeze a training-selected failed-program replay, without query solutions."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys


def build_cohort(records_bytes, challenges, transform_task):
    payload = json.loads(records_bytes)
    attempts = payload['metadata']['outer_airv_attempts']
    verified = {a['task_id'] for a in attempts if a.get('training_verified') is True}
    chosen = {}
    for a in sorted(attempts, key=lambda a: (a['sample_index'], a['attempt_index'])):
        task_id = a['task_id']
        if task_id in verified or task_id in chosen:
            continue
        rows = a.get('raw_records') or []
        if not rows or rows[0].get('training_ok_final') is not False:
            continue
        source = rows[0].get('solver_source_final')
        feedback = rows[0].get('error')
        if not source or not feedback:
            continue
        task = challenges[task_id]
        if any(set(q) != {'input'} for q in task['test']):
            raise ValueError('query labels in source challenges')
        chosen[task_id] = {
            'task_id': task_id, 'task': transform_task(task, a['view']),
            'view': a['view'], 'source_sample_key': a['sample_key'],
            'source': source, 'feedback': feedback,
            'selected_by': 'no_training_verified_candidate',
        }
    items = []
    for i, task_id in enumerate(sorted(chosen)):
        item = chosen[task_id]
        item['seed'] = 20260907 + i
        items.append(item)
    return {
        'source_records_sha256': hashlib.sha256(records_bytes).hexdigest(),
        'selection': ('One lowest-index completed failed attempt for every task without a '
                      'visible-training-verified candidate; no query scores used.'),
        'items': items,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--challenges', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime.resolve()))
    module = importlib.import_module('src.modules.nvarc_opencode_ensemble')
    if not Path(module.__file__).is_relative_to(args.runtime.resolve()):
        raise ValueError('wrong frozen runtime imported')
    cohort = build_cohort(args.records.read_bytes(), json.loads(args.challenges.read_text()),
                          module.transform_task_for_view)
    with args.output.open('x') as handle:
        json.dump(cohort, handle, indent=2)
        handle.write('\n')
    print(json.dumps({'items': len(cohort['items']), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
