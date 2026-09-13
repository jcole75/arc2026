#!/usr/bin/env python3
"""Audit whether a frozen code-search failure is due to duplicate samples."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--verification', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.records.read_text().splitlines()]
    verified = [json.loads(line) for line in args.verification.read_text().splitlines()]
    if len(records) != len(verified):
        raise ValueError('records and verification lengths differ')
    if any((r['task_id'], r['sample_index']) != (v['task_id'], v['sample_index'])
           for r, v in zip(records, verified)):
        raise ValueError('records and verification order differ')
    by_task: dict[str, list[dict]] = {}
    for row in records:
        by_task.setdefault(row['task_id'], []).append(row)
    lengths = [len(row.get('raw_code') or '') for row in records]
    distinct = {task_id: len({row.get('raw_code') or '' for row in rows})
                for task_id, rows in by_task.items()}
    result = {
        'schema': 'diffusiongemma-code-sample-diversity-v1',
        'records_sha256': sha256(args.records),
        'verification_sha256': sha256(args.verification),
        'samples': len(records),
        'tasks': len(by_task),
        'samples_per_task': {task_id: len(rows) for task_id, rows in by_task.items()},
        'distinct_raw_outputs_per_task': distinct,
        'distinct_raw_outputs_total': len({row.get('raw_code') or '' for row in records}),
        'parseable_outputs': sum(bool(row['parseable_code']) for row in verified),
        'training_verified_outputs': sum(bool(row['training_ok']) for row in verified),
        'median_raw_characters': statistics.median(lengths),
        'p90_raw_characters': sorted(lengths)[int(0.9 * (len(lengths) - 1))],
        'max_raw_characters': max(lengths),
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
