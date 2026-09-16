#!/usr/bin/env python3
"""Dispatch the prepared rescue-only arm after sealed Pro adjudication."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

from dispatch_opencode_c15_sjf_seed2_pair_20260914 import queue_one


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1'
UNIT = 'arc-c15-rescue-only-seed20260910-20260915'
PREDECESSOR_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1'
PREDECESSOR_UNIT = 'arc-c15-rescue-on-seed20260910-20260915.service'
DECISION = ROOT / 'docs/experiments/pro_reviews/20260915_rescue_pair_results_adjudication/decision.json'
PREPARATION = ROOT / 'docs/experiments/opencode_c15_rescue_only_preparation_20260915.json'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_rescue_only_dispatch_20260915.json'


def read(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    prepared = read(PREPARATION)
    decision = read(DECISION)
    if (
        prepared.get('status') != 'prepared_not_dispatched_or_scored'
        or prepared.get('run_id') != RUN_ID
        or prepared.get('only_generation_command_difference')
            != '--disable-first-candidate-thinking-repair'
        or prepared.get('repair_gate_only') is not True
    ):
        raise ValueError('prepared rescue-only identity changed')
    if (
        decision.get('status') != 'gpt6_pro_results_adjudication_complete'
        or decision.get('decision') != 'dispatch_rescue_only'
        or decision.get('source_first_results_order_preserved') is not True
        or decision.get('single_seed_development_only') is not True
    ):
        raise ValueError('sealed Pro decision does not authorize this attribution dispatch')
    result = queue_one(
        RUN_ID,
        UNIT,
        PREDECESSOR_ID,
        PREDECESSOR_UNIT,
        None,
        expected_seed=20260910,
    )
    observer_unit = 'arc-observe-c15-rescue-only-20260915.service'
    subprocess.run([
        'systemd-run', '--user', f'--unit={observer_unit.removesuffix(".service")}',
        '--property=KillMode=control-group',
        str(ROOT / '.venv/bin/python'), '-u',
        str(ROOT / 'scripts/observe_opencode_prompt_ablation_20260913.py'),
        '--run-id', RUN_ID,
        '--unit', UNIT + '.service',
    ], check=True)
    receipt = {
        'schema': 'opencode-c15-rescue-only-dispatch-v1',
        'status': 'queued_not_scored',
        'run_id': RUN_ID,
        'remote_unit': UNIT + '.service',
        'observer_unit': observer_unit,
        'dispatch': result,
        'decision_path': str(DECISION.relative_to(ROOT)),
        'single_seed_development_only': True,
        'query_labels_deployed': False,
        'limit': 'Queue identity only; startup, terminal score, and replication remain unobserved.',
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
