#!/usr/bin/env python3
"""Count ARC-2 public-eval source IDs in NVARC v2 names, reading no grids."""

from __future__ import annotations

import argparse
from collections import Counter
import glob
import json
from pathlib import Path
import re

import pyarrow.parquet as pq


ID_RE = re.compile(r'(?<![0-9a-f])([0-9a-f]{8})(?![0-9a-f])')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--parquet-glob', required=True)
    parser.add_argument('--eval-ids', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(glob.glob(args.parquet_glob))
    eval_ids = set(json.loads(args.eval_ids.read_text()))
    assert len(paths) == 32 and len(eval_ids) == 120
    source_rows: Counter[str] = Counter()
    eval_rows: Counter[str] = Counter()
    unmatched = 0
    rows = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=65536, columns=['puzzle_name'],
        ):
            for name in batch.column(0).to_pylist():
                rows += 1
                match = ID_RE.search(name or '')
                if match is None:
                    unmatched += 1
                    continue
                source_id = match.group(1)
                source_rows[source_id] += 1
                if source_id in eval_ids:
                    eval_rows[source_id] += 1
    result = {
        'schema': 'nvarc-v2-eval-source-id-audit-v1',
        'parquet_files': len(paths), 'rows': rows,
        'unmatched_source_rows': unmatched,
        'unique_source_ids': len(source_rows),
        'eval_source_ids_present': len(eval_rows),
        'eval_source_rows': sum(eval_rows.values()),
        'eval_rows_by_source_id': dict(sorted(eval_rows.items())),
        'note': 'Descriptive ID audit only. Training policy excludes the fixed holdout30, not all public evaluation IDs; transformed or content-identical task leakage needs a separate content audit.',
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: result[k] for k in (
        'rows', 'unique_source_ids', 'eval_source_ids_present', 'eval_source_rows',
    )}))


if __name__ == '__main__':
    main()
