"""Score-change snapshots at fixed times; change age is not polling lag."""
import json
from pathlib import Path

CHECKPOINTS = (600, 1200, 1800, 2400, 3000, 3600)


def at_time(rows: list[dict], seconds: float) -> dict:
    eligible = [r for r in rows if r['elapsed_seconds_approx'] <= seconds]
    if not eligible:
        return {'budget_seconds': seconds, 'available': False}
    row = max(eligible, key=lambda r: r['elapsed_seconds_approx'])
    return {
        'budget_seconds': seconds, 'available': True,
        'observed_elapsed_seconds': row['elapsed_seconds_approx'],
        'last_recorded_change_age_seconds': seconds - row['elapsed_seconds_approx'],
        'top1_hits': row['top1_hits'], 'top2_hits': row['top2_hits'],
        'complete_tasks': row['complete_tasks'],
        'task_count': row['task_count'], 'query_count': row['query_count'],
        'official_top2_points': sum(r['top2_hits'] / r['query_count'] for r in row['task_rows']),
    }


def summarize_curve(root: Path, run_id: str) -> dict:
    path = root / 'eval_out' / run_id / 'score_curve.jsonl'
    if not path.is_file():
        return {'available': False, 'reason': 'curve_missing'}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {
        'available': True, 'path': str(path),
        'checkpoints': [at_time(rows, t) for t in CHECKPOINTS],
        'limit': 'Last recorded submission/completion change at or before each elapsed time; no future results. The observer appends only on changes, so change age is not polling lag. Poll timestamps are not exact commit times and historical polling gaps cannot be excluded from the curve alone. Descriptive, not a new promotion gate.',
    }
