#!/usr/bin/env python3
"""Summarize identity-bound GH200 GPU/vLLM samples without query labels."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics


ROOT = Path('/home/jcole75/arc2026/eval_out')


def summarize(run_id: str) -> dict:
    control = ROOT / run_id
    plan = json.loads((control / 'PLAN.json').read_text())
    if plan['run_id'] != run_id:
        raise ValueError('run identity mismatch')
    path = control / 'RUNTIME_TELEMETRY.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    live = sorted((row for row in rows if row.get('status') == 'live'
                   and row.get('run_id') == run_id
                   and row.get('unit') == plan['container'] + '.service'
                   and row.get('model_port') == plan['model_port']),
                  key=lambda row: row['observed_unix'])
    if len(live) < 2:
        raise ValueError('need at least two identity-bound live samples')
    pids = {row.get('controller_pid') for row in live}
    if len(pids) != 1 or None in pids:
        raise ValueError('controller identity changed during sampling')
    util = [int(row['gpu_utilization_memory_csv'].split(',')[0]) for row in live]
    kv = [row.get('metrics', {}).get('vllm:kv_cache_usage_perc') for row in live]
    running = [row.get('metrics', {}).get('vllm:num_requests_running') for row in live]
    waiting = [row.get('metrics', {}).get('vllm:num_requests_waiting') for row in live]
    preemptions = [row.get('metrics', {}).get('vllm:num_preemptions_total') for row in live]
    def stats(values):
        available = [float(value) for value in values if isinstance(value, (int, float))]
        return {'samples': len(available), 'min': min(available),
                'median': statistics.median(available), 'max': max(available)} if available else None
    intervals = [(a, b, b['observed_unix'] - a['observed_unix'])
                 for a, b in zip(live, live[1:])
                 if 0 < b['observed_unix'] - a['observed_unix'] <= 60]
    sampled_seconds = sum(dt for _, _, dt in intervals)
    busy80_seconds = sum(dt for a, _, dt in intervals
                         if int(a['gpu_utilization_memory_csv'].split(',')[0]) >= 80)
    counters = {}
    for key in ('vllm:prompt_tokens_total', 'vllm:generation_tokens_total',
                'vllm:request_prefill_time_seconds_sum',
                'vllm:request_decode_time_seconds_sum'):
        first = live[0].get('metrics', {}).get(key)
        last = live[-1].get('metrics', {}).get(key)
        if isinstance(first, (int, float)) and isinstance(last, (int, float)) and last >= first:
            counters[key] = last - first
    return {
        'schema': 'opencode-gh200-identity-bound-telemetry-summary-v1',
        'run_id': run_id, 'controller_pid': next(iter(pids)),
        'first_observed_utc': datetime.fromtimestamp(live[0]['observed_unix'], timezone.utc).isoformat(),
        'last_observed_utc': datetime.fromtimestamp(live[-1]['observed_unix'], timezone.utc).isoformat(),
        'live_samples': len(live),
        'observed_span_seconds': live[-1]['observed_unix'] - live[0]['observed_unix'],
        'sampled_interval_seconds_excluding_gaps_over_60': sampled_seconds,
        'sampled_gpu_util_at_least_80_percent_interval_seconds': busy80_seconds,
        'sampled_gpu_util_at_least_80_percent_fraction':
            busy80_seconds / sampled_seconds if sampled_seconds else None,
        'gpu_utilization_percent': stats(util),
        'kv_cache_usage_fraction': stats(kv),
        'vllm_running_requests': stats(running),
        'vllm_waiting_requests': stats(waiting),
        'vllm_preemptions_total_first_last': [
            next((x for x in preemptions if isinstance(x, (int, float))), None),
            next((x for x in reversed(preemptions) if isinstance(x, (int, float))), None),
        ],
        'cumulative_counter_deltas_over_observed_span': counters,
        'limitations': [
            'GPU utilization is sampled, not a continuous occupancy trace.',
            'Counters are server-wide and include preflight and in-flight requests.',
            'Sampling may start after model launch and does not assign usage to tasks.',
            'No query labels are read or used.',
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    args = parser.parse_args()
    result = summarize(args.run_id)
    target = ROOT / args.run_id / 'RUNTIME_TELEMETRY_SUMMARY.json'
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({key: result[key] for key in (
        'run_id', 'live_samples', 'observed_span_seconds',
        'sampled_gpu_util_at_least_80_percent_fraction',
        'gpu_utilization_percent', 'kv_cache_usage_fraction',
        'vllm_running_requests', 'vllm_waiting_requests',
        'vllm_preemptions_total_first_last')}, sort_keys=True))


if __name__ == '__main__':
    main()
