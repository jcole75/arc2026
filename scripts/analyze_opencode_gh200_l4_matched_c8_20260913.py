#!/usr/bin/env python3
"""Audit the first matched GH200 versus physical L4x4 OpenCode/RLM c8 run.

This host-only script reads already archived requests and scores. It never
loads query labels and does not make a solver-side score or scheduling choice.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import tarfile


ROOT = Path('/home/jcole75/arc2026')
ARCHIVE_ROOT = Path('/media/jcole75/8T/arc2026-runs')
GH_ID = 'opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912'
GH = ARCHIVE_ROOT / GH_ID
L4_LOCAL = ROOT / 'eval_out/opencode_kaggle_l4x4_matched_c8_eval30_hour_v7_20260912'
L4_RUN = L4_LOCAL / 'opencode_l4x4_matched_c8_eval30_hour_retry7_20260912'
L4_ARCHIVE = ARCHIVE_ROOT / 'opencode-l4-v7-20260912/submission_artifacts.tar.gz'
OUTPUT = ROOT / 'docs/experiments/opencode_gh200_l4_matched_c8_calibration_20260913.json'


def read_json(path: Path):
    return json.loads(path.read_text())


def usage_from_sse(payload: bytes) -> dict | None:
    for line in reversed(payload.splitlines()):
        if not line.startswith(b'data: {'):
            continue
        try:
            item = json.loads(line[6:])
        except json.JSONDecodeError:
            continue
        usage = item.get('usage')
        if isinstance(usage, dict) and 'total_tokens' in usage:
            return usage
    return None


def request_stats(items):
    results: dict[str, dict] = {}
    usage: dict[str, dict] = {}
    for name, content in items:
        if not name.startswith('http_capture/'):
            continue
        parts = name.split('/')
        if len(parts) != 3:
            continue
        key, leaf = parts[1:]
        if leaf == 'result.json':
            results[key] = json.loads(content)
        elif leaf == 'response.body':
            token_usage = usage_from_sse(content)
            if token_usage:
                usage[key] = token_usage
    succeeded = [result for result in results.values()
                 if result.get('complete') and result.get('upstream_status') == 200]
    observed = [usage[key] for key in results if key in usage]
    durations = [float(result['duration_seconds']) for result in succeeded]
    return {
        'requests': len(results),
        'http_200_complete': len(succeeded),
        'requests_with_final_usage': len(observed),
        'prompt_tokens_with_usage': sum(x.get('prompt_tokens', 0) for x in observed),
        'completion_tokens_with_usage': sum(x.get('completion_tokens', 0) for x in observed),
        'total_tokens_with_usage': sum(x['total_tokens'] for x in observed),
        'request_duration_median_seconds': statistics.median(durations) if durations else None,
        'request_duration_p90_seconds': sorted(durations)[int(.9 * (len(durations) - 1))] if durations else None,
    }


def local_capture_items(directory: Path):
    for path in directory.glob('*/result.json'):
        yield str(path.relative_to(directory.parent)), path.read_bytes()
    for path in directory.glob('*/response.body'):
        yield str(path.relative_to(directory.parent)), path.read_bytes()


def archive_capture_items(path: Path):
    with tarfile.open(path, 'r:gz') as archive:
        for item in archive:
            if not item.isfile() or not item.name.startswith('./http_capture/'):
                continue
            if not item.name.endswith(('/result.json', '/response.body')):
                continue
            stream = archive.extractfile(item)
            assert stream is not None
            yield item.name[2:], stream.read()


def task_stats(path: Path):
    rows = read_json(path)['records']
    by_task = {}
    for row in rows:
        by_task.setdefault(row['task_id'], row)
    return {key: {'seconds': float(row['seconds']),
                  'training_verified': bool(row.get('training_verified')),
                  'query_records': sum(x['task_id'] == key for x in rows)}
            for key, row in by_task.items()}


def main():
    gh_plan = read_json(ROOT / f'eval_out/{GH_ID}/PLAN.json')
    l4_receipt = read_json(L4_RUN / 'FINAL_RECEIPT.json')
    l4_curve = read_json(L4_LOCAL / 'score_observations/score_curve.json')
    gh_score = read_json(ROOT / f'eval_out/{GH_ID}/live_score/OFFICIAL_QUERY_SCORE.json')
    gh_tasks = task_stats(GH / 'text/pilot/records.json')
    l4_tasks = task_stats(L4_RUN / 'competition/records.json')
    l4_phase = l4_receipt['phases']['competition']
    l4_argv = l4_phase['argv']
    assert gh_plan['concurrency'] == l4_phase['concurrency'] == 8
    assert gh_plan['root_context_size'] == 262144
    assert l4_argv[l4_argv.index('--context-size') + 1] == '262144'
    assert gh_plan['root_output_limit'] == int(l4_argv[l4_argv.index('--output-limit') + 1])
    assert gh_plan['task_ids'] == l4_receipt['public_task_ids']
    assert gh_score['query_count'] == l4_curve['points'][-1]['expected_queries'] == 40
    assert gh_score['current']['top2_query_hits'] == 7
    assert l4_curve['points'][-1]['official_top2_points'] == 1
    l4_startup = l4_phase['started_unix'] - l4_receipt['started_unix']
    gh_startup = read_json(GH / 'text/STARTUP_STATUS.json')['elapsed_seconds']
    matched = {task_id: {
        'gh200_seconds': gh_tasks[task_id]['seconds'],
        'l4x4_seconds': l4_tasks[task_id]['seconds'],
        'elapsed_ratio_l4_over_gh200': l4_tasks[task_id]['seconds'] / gh_tasks[task_id]['seconds'],
        'gh200_training_verified': gh_tasks[task_id]['training_verified'],
        'l4x4_training_verified': l4_tasks[task_id]['training_verified'],
    } for task_id in sorted(gh_tasks.keys() & l4_tasks.keys())}
    gh_requests = request_stats(local_capture_items(GH / 'text/http_capture'))
    l4_requests = request_stats(archive_capture_items(L4_ARCHIVE))
    payload = {
        'schema': 'opencode-gh200-l4x4-matched-c8-calibration-v1',
        'scope': 'same 30-task panel, order, seed and solver policy; one paired run, different serving and sandbox transports',
        'task_count': 30, 'query_count': 40, 'task_ids': gh_plan['task_ids'],
        'concurrency': 8, 'root_context_size': 262144,
        'gh200': {'startup_seconds': gh_startup,
                  'charged_seconds': read_json(GH / 'text/CLOCK.json')['startup_inclusive_elapsed_seconds'],
                  'completed_tasks': len(gh_tasks), 'top2_query_hits': 7,
                  'capture': gh_requests},
        'l4x4': {'startup_seconds': l4_startup,
                 'charged_seconds': l4_receipt['elapsed_seconds'],
                 'solver_budget_seconds': l4_phase['budget_seconds'],
                 'completed_tasks': len(l4_tasks), 'top2_query_hits': 1,
                 'capture': l4_requests},
        'ratios': {
            'startup_l4_over_gh200': l4_startup / gh_startup,
            'matched_task_elapsed_median_l4_over_gh200': statistics.median(
                x['elapsed_ratio_l4_over_gh200'] for x in matched.values()),
            'matched_task_count': len(matched),
        },
        'matched_tasks': matched,
        'limitations': [
            'Three matched completed tasks are insufficient for a reliable full-run conversion or uncertainty interval.',
            'Task trajectories and training verification can differ at the same seed; score ratios are not hardware multipliers.',
            'L4 uses tensor parallelism, less per-GPU KV cache and smaller max batched tokens; serving configuration is not identical.',
            'The Kaggle scorer labeled task-denominator rate as official; the correct query denominator is 40.',
            'Capture usage covers only requests with a final usage chunk and includes in-flight or preflight work when present.',
        ],
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps({k: payload[k] for k in ('gh200', 'l4x4', 'ratios', 'matched_tasks')}, indent=2))


if __name__ == '__main__':
    main()
