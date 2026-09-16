#!/usr/bin/env python3
"""Start the prepared clean control only after pruning inference has sealed."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dispatch_opencode_c15_sjf_seed2_pair_20260914 import queue_one
from prepare_opencode_clean_reference_after_tool_pair_20260914 import (
    PREDECESSOR, RECEIPT, RUN_ID, RUNS, UNIT,
)


def main() -> None:
    receipt = json.loads(RECEIPT.read_text())
    bundle = RUNS / f'{RUN_ID}_prepared/bundle'
    if (receipt['status'] != 'prepared_not_dispatched_or_scored'
            or receipt['run_id'] != RUN_ID
            or receipt['predecessor_run_id'] != PREDECESSOR
            or receipt['prepared_manifest_sha256']
            != hashlib.sha256((bundle / 'SHA256SUMS').read_bytes()).hexdigest()
            or receipt['changed_files'] != ['PLAN.json', 'SHA256SUMS']
            or receipt['command_diff_only_run_paths'] is not True):
        raise ValueError('clean reference preparation receipt changed')
    result = queue_one(
        RUN_ID, UNIT, PREDECESSOR,
        'arc-c15-tool_visibility_pruned-20260914.service', None,
        expected_seed=20260910,
    )
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
