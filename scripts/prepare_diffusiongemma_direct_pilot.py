#!/usr/bin/env python3
"""Freeze a task-diverse, holdout30-disjoint NVARC v2 direct-grid SFT pilot."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path
import re

import pyarrow.parquet as pq


SOURCE_ID = re.compile(r'(?<![0-9a-f])([0-9a-f]{8})(?![0-9a-f])')


def stable_rank(value: str) -> str:
    return hashlib.sha256(('diffusiongemma-direct-20260912:' + value).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--parquet-glob', required=True)
    parser.add_argument('--holdout-ids', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-tasks', type=int, default=128)
    parser.add_argument('--variants-per-task', type=int, default=2)
    args = parser.parse_args()
    paths = sorted(glob.glob(args.parquet_glob))
    holdout_payload = json.loads(args.holdout_ids.read_text())
    holdout = set(holdout_payload['task_ids'] if isinstance(holdout_payload, dict) else holdout_payload)
    assert len(paths) == 32 and len(holdout) == 30

    # Scan only the small puzzle_name column to select task families. No
    # evaluation answer or full training-row message is loaded in this pass.
    seen: set[str] = set()
    unmatched = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=65536, columns=['puzzle_name']):
            for name in batch.column(0).to_pylist():
                match = SOURCE_ID.search(name or '')
                if match:
                    seen.add(match.group(1))
                else:
                    unmatched += 1
    assert not seen.intersection(holdout), 'NVARC source-ID holdout contamination'
    chosen = set(sorted(seen, key=stable_rank)[:args.source_tasks])
    assert len(chosen) == args.source_tasks

    # Keep two deterministic augmentations per selected source family. Names
    # that cannot be traced to a source ID are excluded from this pilot.
    retained: dict[str, list[tuple[str, dict]]] = {task_id: [] for task_id in chosen}
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=4096, columns=['puzzle_name', 'messages'],
        ):
            names = batch.column(0).to_pylist()
            messages = batch.column(1)
            for index, name in enumerate(names):
                match = SOURCE_ID.search(name or '')
                if match is None or match.group(1) not in chosen:
                    continue
                task_id = match.group(1)
                rank = stable_rank(name)
                slot = retained[task_id]
                if len(slot) >= args.variants_per_task and rank >= slot[-1][0]:
                    continue
                row = {'source_id': task_id, 'puzzle_name': name,
                       'messages': messages[index].as_py()}
                slot.append((rank, row))
                slot.sort(key=lambda pair: pair[0])
                del slot[args.variants_per_task:]

    rows = [row for task_id in sorted(chosen) for _, row in retained[task_id]]
    assert len(rows) == args.source_tasks * args.variants_per_task
    assert all(row['source_id'] not in holdout for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    receipt = {
        'schema': 'diffusiongemma-direct-pilot-corpus-v1',
        'source': 'NVARC v2 rebuilt balanced parquet',
        'rows': len(rows), 'unique_source_tasks': len(chosen),
        'variants_per_task': args.variants_per_task,
        'holdout30_source_ids_seen': len(seen.intersection(holdout)),
        'unmatched_names_excluded': unmatched,
        'output': str(args.output),
        'output_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
