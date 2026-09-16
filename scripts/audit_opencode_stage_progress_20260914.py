#!/usr/bin/env python3
"""Inventory label-safe source-delivery progress across all returned stages.

Stage-local journal clocks are offset by preceding reported stage durations.
Inter-stage setup gaps are unknown, so these offsets are diagnostics, not
precise task admission or publication timestamps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


STUB_SHA256 = 'aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c'


def summarize(records: dict) -> dict:
    by_task = {}
    for record in records['records']:
        task_id = record['task_id']
        stages = record.get('stages') or []
        offset = 0.0
        events = []
        for stage in stages:
            name = stage.get('name')
            model = stage.get('model_result') or {}
            for journal_name, elapsed_key, kind in (
                ('source_snapshot_journal', 'elapsed_stage_seconds', 'source_observed'),
                ('training_snapshot_journal', 'elapsed_seconds', 'training_checked'),
            ):
                for item in model.get(journal_name) or []:
                    source_sha = item.get('source_sha256') or item.get('solver_sha256')
                    if not source_sha or source_sha == STUB_SHA256:
                        continue
                    local_time = item.get(elapsed_key)
                    events.append({
                        'stage': name,
                        'kind': kind,
                        'source_sha256': source_sha,
                        'offset_from_first_stage_seconds_approx': (
                            round(offset + float(local_time), 3) if local_time is not None else None),
                        'training_passed': item.get('passed') if kind == 'training_checked' else None,
                    })
            offset += float(stage.get('seconds') or 0)
        events.sort(key=lambda row: (float('inf') if row['offset_from_first_stage_seconds_approx'] is None
                                     else row['offset_from_first_stage_seconds_approx'], row['kind']))
        def first(predicate):
            return next((event for event in events if predicate(event)), None)
        result = {
            'task_id': task_id,
            'reported_task_seconds': record.get('seconds'),
            'reported_stage_seconds_sum': round(offset, 3),
            'stages': [stage.get('name') for stage in stages],
            'first_nonstub_source_observed': first(lambda e: e['kind'] == 'source_observed'),
            'first_nonstub_training_checked': first(lambda e: e['kind'] == 'training_checked'),
            'first_nonstub_training_pass': first(lambda e: e['kind'] == 'training_checked'
                                                and e['training_passed'] is True),
            'nonstub_source_observations': sum(e['kind'] == 'source_observed' for e in events),
            'nonstub_training_checks': sum(e['kind'] == 'training_checked' for e in events),
        }
        if task_id in by_task and by_task[task_id] != result:
            raise ValueError(f'inconsistent repeated test rows for {task_id}')
        by_task[task_id] = result
    return {
        'returned_task_groups': len(by_task),
        'with_nonstub_source_observation': sum(bool(r['first_nonstub_source_observed'])
                                               for r in by_task.values()),
        'with_nonstub_training_check': sum(bool(r['first_nonstub_training_checked'])
                                           for r in by_task.values()),
        'with_nonstub_training_pass': sum(bool(r['first_nonstub_training_pass'])
                                          for r in by_task.values()),
        'first_pass_stage_counts': {
            name: sum(bool(r['first_nonstub_training_pass']) and
                      r['first_nonstub_training_pass']['stage'] == name
                      for r in by_task.values())
            for name in sorted({s for r in by_task.values() for s in r['stages']})
        },
        'tasks': by_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    raw = args.records.read_bytes()
    result = {
        'schema': 'opencode-stage-progress-returned-v1',
        'source_records': str(args.records),
        'source_records_sha256': hashlib.sha256(raw).hexdigest(),
        'query_answers_read': False,
        'limitations': (
            'Returned task groups only; censored and never-admitted work excluded. '
            'Stage-relative offsets omit setup gaps and are not exact commit times. '
            'Training pass is not query correctness.'
        ),
        **summarize(json.loads(raw)),
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'tasks'}, indent=2))


if __name__ == '__main__':
    main()
