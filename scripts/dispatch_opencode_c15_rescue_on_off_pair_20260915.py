#!/usr/bin/env python3
"""Queue the frozen rescue-OFF then rescue-ON public30 comparison."""
from __future__ import annotations

import json
from pathlib import Path

from dispatch_opencode_c15_sjf_seed2_pair_20260914 import queue_one


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_dispatch_20260915.json'
ROWS = (
    (
        'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1',
        'arc-c15-rescue-off-seed20260910-20260915',
        'arcgentica_qwen38_nvfp4_80a900e0_nonthinking_r12_20260915_v8',
        'arcgentica-qwen38-nonthinking-r12-v8.service',
        None,
    ),
    (
        'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1',
        'arc-c15-rescue-on-seed20260910-20260915',
        'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1',
        'arc-c15-rescue-off-seed20260910-20260915.service',
        None,
    ),
)


def main() -> None:
    prepared = json.loads((ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_preparation_20260915.json').read_text())
    if (
        prepared.get('status') != 'prepared_not_dispatched_or_scored'
        or prepared.get('run_order') != ['rescue_off', 'rescue_on']
        or prepared.get('sampling_seed_both') != 20260910
        or prepared.get('only_command_difference') != '--no-write-rescue-timeout 0 versus inf (apart from run paths)'
    ):
        raise ValueError('preparation receipt does not match frozen dispatch')
    results = [queue_one(*row, expected_seed=20260910) for row in ROWS]
    receipt = {
        'schema': 'opencode-c15-rescue-on-off-pair-dispatch-v1',
        'status': 'queued_not_scored',
        'results': results,
        'sampling_seed': 20260910,
        'task_order_seed': 20260912,
        'budget_seconds_each': 3600,
        'query_labels_deployed': False,
        'limit': 'Dispatch proves queue identity only; startup, completion, score, and charged time remain unobserved.',
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
