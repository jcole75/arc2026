#!/usr/bin/env python3
"""Audit matching initial forwarded payloads within each transfer30 seed pair."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

try:
    from .audit_opencode_rescue_replication_wire_20260915 import fetch, indexed
except ImportError:
    from audit_opencode_rescue_replication_wire_20260915 import fetch, indexed


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_wire'
SUMMARY = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_wire_audit_20260915.json'
PAIRS = (
    (20260917,
     'opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260917_pair_20260915_v1',
     'opencode_rlm27_ctx65k_n30_c15_transfer_off_seed20260917_pair_20260915_v1'),
    (20260918,
     'opencode_rlm27_ctx65k_n30_c15_transfer_off_seed20260918_pair_20260915_v1',
     'opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260918_pair_20260915_v1'),
)


def receipt_path(seed: int) -> Path:
    return OUT_DIR / f'seed{seed}.json'


def compare(seed: int, first_id: str, second_id: str,
            first_rows: list[dict], second_rows: list[dict]) -> dict:
    first = indexed(first_rows, first_id)
    second = indexed(second_rows, second_id)
    keys = sorted(set(first) | set(second))
    comparisons = [{
        'user_prompt_sha256': key,
        'first_request_id': first.get(key, {}).get('request_id'),
        'second_request_id': second.get(key, {}).get('request_id'),
        'normalized_body_equal': (
            first.get(key, {}).get('normalized_body_sha256')
            == second.get(key, {}).get('normalized_body_sha256')
        ),
        'first_seed': first.get(key, {}).get('seed'),
        'second_seed': second.get(key, {}).get('seed'),
    } for key in keys]
    matched = (
        len(first) == 15 and len(second) == 15 and set(first) == set(second)
        and all(row['normalized_body_equal'] for row in comparisons)
        and all(row['first_seed'] == seed and row['second_seed'] == seed
                for row in comparisons)
    )
    return {
        'schema': 'opencode-c15-rescue-transfer30-pair-wire-v1',
        'status': 'paired_first_waves_match' if matched else 'paired_wire_mismatch',
        'captured_unix': time.time(),
        'seed': seed,
        'first_run_id': first_id,
        'second_run_id': second_id,
        'first_initial_root_requests': len(first),
        'second_initial_root_requests': len(second),
        'first_prompts_missing_from_second': sorted(set(first) - set(second)),
        'second_prompts_missing_from_first': sorted(set(second) - set(first)),
        'all_normalized_bodies_equal': bool(comparisons) and all(
            row['normalized_body_equal'] for row in comparisons
        ),
        'comparisons': comparisons,
        'query_labels_deployed': False,
        'limit': ('Matches the 15 initial root requests within one seed pair after normalizing '
                  'only the seed field. Later requests, realized batching, and outcomes remain '
                  'outside this audit.'),
    }


def audit_once() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    states = []
    for seed, first_id, second_id in PAIRS:
        path = receipt_path(seed)
        if path.exists():
            states.append(json.loads(path.read_text()))
            continue
        if not all((ROOT / 'eval_out' / rid / 'STARTED').exists()
                   for rid in (first_id, second_id)):
            states.append({'seed': seed, 'first_run_id': first_id,
                           'second_run_id': second_id, 'status': 'waiting_for_both_started'})
            continue
        try:
            first_rows, second_rows = fetch(first_id), fetch(second_id)
        except Exception as exc:
            states.append({'seed': seed, 'first_run_id': first_id,
                           'second_run_id': second_id, 'status': 'waiting_for_capture',
                           'last_error': f'{type(exc).__name__}: {exc}'})
            continue
        if len(first_rows) < 15 or len(second_rows) < 15:
            states.append({'seed': seed, 'first_run_id': first_id,
                           'second_run_id': second_id, 'status': 'waiting_for_first_waves',
                           'first_count': len(first_rows), 'second_count': len(second_rows)})
            continue
        result = compare(seed, first_id, second_id, first_rows, second_rows)
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        states.append(result)
    mismatch = any(row.get('status') == 'paired_wire_mismatch' for row in states)
    complete = len(states) == len(PAIRS) and all(
        row.get('status') == 'paired_first_waves_match' for row in states
    )
    summary = {
        'schema': 'opencode-c15-rescue-transfer30-wire-summary-v1',
        'status': ('wire_mismatch' if mismatch else
                   'both_pair_first_waves_match' if complete else
                   'waiting_for_remaining_pair'),
        'updated_unix': time.time(),
        'pairs': states,
        'query_labels_deployed': False,
        'limit': ('Within-seed initial forwarded-request identity only; later request sequences, '
                  'serving trajectories, and terminal outcomes are outside this audit.'),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    args = parser.parse_args()
    while True:
        result = audit_once()
        print(json.dumps({'status': result['status'],
                          'updated_unix': result['updated_unix']}), flush=True)
        if result['status'] == 'wire_mismatch':
            raise SystemExit(2)
        if result['status'] == 'both_pair_first_waves_match' or not args.wait:
            return
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
