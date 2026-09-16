#!/usr/bin/env python3
"""Queue the frozen matched tool-visibility pair behind seed-3 SJF."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dispatch_opencode_c15_sjf_seed2_pair_20260914 import queue_one
from prepare_opencode_c15_tool_visibility_pair_20260914 import (
    CONTROL_ID, PREDECESSOR, RECEIPT, RUNS, TREATMENT_ID,
)


ROWS = (
    (CONTROL_ID, 'arc-c15-tool_visibility_control-20260914', PREDECESSOR,
     'arc-c15-sjf-seed20260912-20260914.service', None),
    (TREATMENT_ID, 'arc-c15-tool_visibility_pruned-20260914', CONTROL_ID,
     'arc-c15-tool_visibility_control-20260914.service', None),
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    receipt = json.loads(RECEIPT.read_text())
    if (receipt.get('status') != 'prepared_not_dispatched_or_scored'
            or receipt.get('code_identical_between_pair') is not True
            or receipt.get('query_labels_deployed') is not False
            or receipt.get('predecessor_chain') != [PREDECESSOR, CONTROL_ID, TREATMENT_ID]):
        raise ValueError('tool-visibility preparation receipt changed')
    for index, row in enumerate(ROWS):
        bundle = RUNS / f'{row[0]}_prepared/bundle'
        plan = json.loads((bundle / 'PLAN.json').read_text())
        expected = receipt['control_manifest_sha256' if index == 0 else 'treatment_manifest_sha256']
        if (sha(bundle / 'SHA256SUMS') != expected
                or plan.get('prune_unused_opencode_tools') is not bool(index)
                or plan.get('container') != row[1]):
            raise ValueError(f'frozen manifest or treatment flag changed: {row[0]}')
        print(json.dumps(queue_one(*row, expected_seed=20260910)), flush=True)


if __name__ == '__main__':
    main()
