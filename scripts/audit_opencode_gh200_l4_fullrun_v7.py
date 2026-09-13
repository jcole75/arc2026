#!/usr/bin/env python3
"""Host-only service-clock comparison for the matched public30 GH200/L4 runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import tarfile


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sse_usage(body: bytes) -> dict | None:
    for line in reversed(body.splitlines()):
        if line.startswith(b'data: {'):
            try:
                payload = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if isinstance(payload.get('usage'), dict):
                return payload['usage']
    return None


def gh_requests(capture: Path) -> list[tuple[dict, dict | None]]:
    rows = []
    for path in capture.glob('*/result.json'):
        result = read(path)
        body = path.parent / 'response.body'
        rows.append((result, sse_usage(body.read_bytes()) if body.exists() else None))
    return rows


def l4_requests(archive: Path) -> tuple[list[tuple[dict, dict | None]], dict, dict]:
    with tarfile.open(archive, 'r:gz') as tar:
        members = {m.name: m for m in tar.getmembers()}
        def content(name: str) -> bytes:
            stream = tar.extractfile(members[name])
            assert stream is not None
            return stream.read()
        phase = json.loads(content('./COMPETITION_PHASE.json'))
        server = json.loads(content('./SERVER_READY.json'))
        rows = []
        for name in members:
            if name.startswith('./http_capture/') and name.endswith('/result.json'):
                result = json.loads(content(name))
                body_name = name.removesuffix('result.json') + 'response.body'
                rows.append((result, sse_usage(content(body_name))
                             if body_name in members else None))
    return rows, phase, server


def occupancy(rows: list[tuple[dict, dict | None]], begin: float,
              end: float) -> dict:
    events = []
    for result, _usage in rows:
        a = max(begin, float(result['started_unix']))
        b = min(end, float(result['finished_unix']))
        if b > a:
            events.extend(((a, 1), (b, -1)))
    events.sort()
    previous, active, integral, any_seconds, eight_seconds = begin, 0, 0.0, 0.0, 0.0
    for timestamp, delta in [*events, (end, 0)]:
        seconds = timestamp - previous
        assert seconds >= 0
        integral += active * seconds
        any_seconds += seconds * (active >= 1)
        eight_seconds += seconds * (active >= 8)
        active += delta
        assert active >= 0
        previous = timestamp
    assert active == 0
    duration = end - begin
    return {
        'mean_overlapping_http_requests': integral / duration,
        'any_http_request_fraction': any_seconds / duration,
        'eight_or_more_http_requests_fraction': eight_seconds / duration,
        'first_http_seconds_after_phase_start':
            min(float(row['started_unix']) for row, _ in rows) - begin,
    }


def summary(rows: list[tuple[dict, dict | None]], begin: float, end: float) -> dict:
    assert rows and end > begin
    complete = [(r, u) for r, u in rows
                if r.get('complete') and r.get('upstream_status') == 200]
    measured = [(r, u) for r, u in complete if u is not None]
    assert complete and measured
    durations = sorted(float(r['duration_seconds']) for r, _ in complete)
    prompts = sorted(int(u['prompt_tokens']) for _, u in measured)
    completions = sorted(int(u['completion_tokens']) for _, u in measured)
    bins = []
    for lower, upper in ((0, 8000), (8000, 32000), (32000, 100000),
                         (100000, 1000000)):
        bucket = [(r, u) for r, u in measured
                  if lower <= int(u['prompt_tokens']) < upper]
        bins.append({
            'prompt_tokens_lower': lower, 'prompt_tokens_upper': upper,
            'requests': len(bucket),
            'median_duration_seconds': statistics.median(
                float(r['duration_seconds']) for r, _ in bucket) if bucket else None,
            'median_completion_tokens': statistics.median(
                int(u['completion_tokens']) for _, u in bucket) if bucket else None,
            'completion_tokens_per_sum_request_second':
                sum(int(u['completion_tokens']) for _, u in bucket)
                / sum(float(r['duration_seconds']) for r, _ in bucket)
                if bucket else None,
        })
    return {
        'phase_seconds': end - begin,
        'captured_requests': len(rows),
        'successful_complete_requests': len(complete),
        'successful_requests_with_usage': len(measured),
        'other_or_partial_requests': len(rows) - len(complete),
        'prompt_tokens_lower_bound': sum(int(u['prompt_tokens']) for _, u in measured),
        'completion_tokens_lower_bound': sum(int(u['completion_tokens']) for _, u in measured),
        'median_complete_request_seconds': statistics.median(durations),
        'p90_complete_request_seconds': durations[int(0.9 * len(durations))],
        'median_prompt_tokens': statistics.median(prompts),
        'p90_prompt_tokens': prompts[int(0.9 * len(prompts))],
        'median_completion_tokens': statistics.median(completions),
        'p90_completion_tokens': completions[int(0.9 * len(completions))],
        'prompt_token_bins': bins,
        'http_occupancy': occupancy(rows, begin, end),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gh-root', required=True, type=Path)
    parser.add_argument('--gh-plan', required=True, type=Path)
    parser.add_argument('--l4-archive', required=True, type=Path)
    parser.add_argument('--l4-final-receipt', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assert not args.output.exists(), 'immutable audit output already exists'
    gh_plan = read(args.gh_plan)
    l4_receipt = read(args.l4_final_receipt)
    assert gh_plan['task_count'] == len(gh_plan['task_ids']) == 30
    assert gh_plan['task_ids'] == l4_receipt['competition']['selected_task_ids']
    assert gh_plan['concurrency'] == l4_receipt['phases']['competition']['concurrency'] == 8
    assert gh_plan['seed'] == 20260910
    assert l4_receipt['archive']['sha256'] == digest(args.l4_archive)
    gh_start = float((args.gh_root / 'text/GLOBAL_STARTED_UNIX').read_text())
    gh_end = float(read(args.gh_root / 'BUDGET_RESULT.json')['cutoff_unix'])
    gh_ready = float((args.gh_root / 'text/READY').read_text())
    gh = summary(gh_requests(args.gh_root / 'text/http_capture'), gh_start, gh_end)
    l4_rows, phase, server = l4_requests(args.l4_archive)
    assert phase['concurrency'] == 8 and phase['outcome_class'] == 'budget_censored'
    l4 = summary(l4_rows, float(phase['started_unix']), float(phase['finished_unix']))
    receipt = {
        'schema': 'opencode-gh200-l4x4-fullrun-service-audit-v1',
        'gh_run_id': gh_plan['run_id'], 'gh_plan_sha256': digest(args.gh_plan),
        'l4_run_id': l4_receipt['run_id'], 'l4_archive_sha256': digest(args.l4_archive),
        'panel_task_count': 30, 'panel_ids_match_in_order': True,
        'task_concurrency': 8,
        'gh': {'cold_ready_seconds': gh_ready - gh_start, **gh},
        'l4': {
            'cold_server_ready_seconds': float(server['ready_unix'])
            - float(l4_receipt['started_unix']),
            'cold_solver_start_seconds': float(phase['started_unix'])
            - float(l4_receipt['started_unix']),
            'startup_inclusive_seconds': float(l4_receipt['elapsed_seconds']),
            **l4,
        },
        'limitations': [
            'Completed HTTP response usage gives lower-bound token totals; partial requests lack final usage.',
            'Task trajectories diverged, so whole-run request and token ratios are not causal hardware conversion factors.',
            'The L4 server differs in tensor parallelism, max batched tokens, and KV reservation.',
            'HTTP overlap is not a direct measure of GPU utilization or useful solver progress.',
            'Query labels were not read by this service-clock audit.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'gh': receipt['gh'], 'l4': receipt['l4']}, indent=2))


if __name__ == '__main__':
    main()
