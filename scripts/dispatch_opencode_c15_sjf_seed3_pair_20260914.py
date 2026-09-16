#!/usr/bin/env python3
"""Queue the frozen third-seed challenge/SJF pair after loop recovery."""
from __future__ import annotations

import json
from pathlib import Path

from dispatch_opencode_c15_sjf_seed2_pair_20260914 import queue_one
from prepare_opencode_c15_sjf_seed3_pair_20260914 import CHALLENGE, PREDECESSOR, SEED, SJF


ROOT = Path(__file__).resolve().parents[1]
PAIRS = (
    (CHALLENGE, 'arc-c15-challenge-seed20260912-20260914', PREDECESSOR,
     'arc-c15-identified-loop-after-seed2-20260914.service', None),
    (SJF, 'arc-c15-sjf-seed20260912-20260914', CHALLENGE,
     'arc-c15-challenge-seed20260912-20260914.service', 'visible-sjf'),
)


def main() -> None:
    receipt = json.loads((ROOT / 'docs/experiments/opencode_c15_visible_sjf_seed3_pair_preparation_20260914.json').read_text())
    if (receipt.get('status') != 'prepared_not_dispatched_or_scored'
            or receipt.get('command_diff_only_job_order') is not True
            or receipt.get('sampling_seed') != SEED
            or receipt.get('order') != 'challenge_then_visible_sjf'
            or [row['run_id'] for row in receipt['rows']] != [row[0] for row in PAIRS]):
        raise ValueError('third-seed preparation receipt does not match queue order')
    for row in PAIRS:
        print(json.dumps(queue_one(*row, expected_seed=SEED)), flush=True)


if __name__ == '__main__':
    main()
