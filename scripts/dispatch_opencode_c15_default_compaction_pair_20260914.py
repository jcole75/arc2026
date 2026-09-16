#!/usr/bin/env python3
"""Queue the frozen default-compaction treatment and matched reference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dispatch_opencode_c15_sjf_seed2_pair_20260914 import queue_one
from prepare_opencode_c15_default_compaction_pair_20260914 import (
    DEFAULT_ID, PREDECESSOR, RECEIPT, REFERENCE_ID, RUNS,
)


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    receipt = json.loads(RECEIPT.read_text())
    if (
        receipt.get('status') != 'prepared_not_dispatched_or_scored'
        or receipt.get('predecessor_chain') != [PREDECESSOR, DEFAULT_ID, REFERENCE_ID]
        or receipt.get('query_labels_deployed') is not False
    ):
        raise ValueError('preparation receipt changed')
    for key, run_id in (('default_manifest_sha256', DEFAULT_ID),
                        ('reference_manifest_sha256', REFERENCE_ID)):
        manifest = RUNS / f'{run_id}_prepared/bundle/SHA256SUMS'
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != receipt[key]:
            raise ValueError(f'{run_id} manifest changed')
    rows = []
    rows.append(queue_one(
        DEFAULT_ID, 'arc-c15-default-compaction-seed20260910-20260914',
        PREDECESSOR, 'arc-shared3-micro12-20260914-v2.service', None,
        expected_seed=20260910,
    ))
    rows.append(queue_one(
        REFERENCE_ID, 'arc-c15-matched-compaction-seed20260910-20260914',
        DEFAULT_ID, 'arc-c15-default-compaction-seed20260910-20260914.service', None,
        expected_seed=20260910,
    ))
    report = {
        'schema': 'opencode-c15-default-compaction-pair-dispatch-v1',
        'status': 'queued',
        'rows': rows,
    }
    target = ROOT / 'docs/experiments/opencode_c15_default_compaction_pair_dispatch_20260914.json'
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
