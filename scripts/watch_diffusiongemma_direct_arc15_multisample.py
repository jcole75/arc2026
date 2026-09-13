#!/usr/bin/env python3
"""Score direct-grid candidates on the host as the GH200 publishes them."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time


ROOT = Path('/home/jcole75/arc2026')
LOCAL = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-arc15-multisample256-20260913')
REMOTE = ('/lambda/nfs/east-3/arc2026-drm/runs/'
          'opencode_diffusiongemma_direct_arc15_multisample256_20260913')
PANEL = ROOT / 'eval_out/diffusiongemma_direct_arc15_canvas15_20260913/PANEL.json'
SOLUTIONS = ROOT / 'data/arc-agi-1-5_solutions.json'
SSH = ['ssh', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=8', 'ubuntu@192.222.56.189']


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def remote(cmd: str) -> str:
    result = subprocess.run([*SSH, cmd], text=True, capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f'remote command failed: {result.stderr[-400:]}')
    return result.stdout


def remote_state() -> dict:
    script = (f'if test -f {REMOTE}/QUEUE_TERMINAL; then echo terminal; '
              f'elif test -f {REMOTE}/QUEUE_BLOCKED; then echo blocked; '
              f'elif test -f {REMOTE}/generation/STARTED; then echo running; '
              f'elif test -f {REMOTE}/QUEUED; then echo queued; '
              'else echo prepared; fi')
    status = remote(script).strip()
    assert status in {'terminal', 'blocked', 'running', 'queued', 'prepared'}
    return {'status': status}


def get_new(start_line: int) -> list[dict]:
    output = remote(f'test -f {REMOTE}/generation/records.jsonl && '
                    f'tail -n +{start_line} {REMOTE}/generation/records.jsonl || true')
    return [json.loads(line) for line in output.splitlines() if line]


def choices(rows: list[dict], task_ids: list[str]) -> tuple[dict, dict]:
    by_task = {task_id: [] for task_id in task_ids}
    for row in rows:
        by_task[row['task_id']].append(row)
    selected = {}
    diagnostics = {}
    for task_id in task_ids:
        counts = Counter()
        first = {}
        grids = {}
        for row in by_task[task_id]:
            prediction = row.get('prediction')
            if not isinstance(prediction, list) or not prediction:
                continue
            key = json.dumps(prediction, separators=(',', ':'))
            counts[key] += 1
            first.setdefault(key, row['sample_index'])
            grids[key] = prediction
        ordered = sorted(counts, key=lambda key: (-counts[key], first[key]))
        selected[task_id] = [{'prediction': grids[key], 'votes': counts[key],
                              'first_sample_index': first[key]} for key in ordered[:2]]
        diagnostics[task_id] = {
            'samples_seen': len(by_task[task_id]),
            'parseable_samples': sum(counts.values()),
            'distinct_parseable_predictions': len(counts),
        }
    return selected, diagnostics


def score(selected: dict, rows: list[dict], answers: dict,
          task_ids: list[str]) -> tuple[int, int, int]:
    top1 = top2 = oracle = 0
    for task_id in task_ids:
        target = answers[task_id][0]
        predictions = [row['prediction'] for row in selected[task_id]]
        top1 += bool(predictions and predictions[0] == target)
        top2 += target in predictions[:2]
        oracle += any(row.get('task_id') == task_id and row.get('prediction') == target
                      for row in rows)
    return top1, top2, oracle


def run(interval: float) -> None:
    LOCAL.mkdir(parents=True, exist_ok=True)
    panel = json.loads(PANEL.read_text())
    answers = json.loads(SOLUTIONS.read_text())
    task_ids = panel['task_ids']
    assert len(task_ids) == 15 and set(task_ids).issubset(answers)
    assert panel['query_count'] == 15
    records_path = LOCAL / 'records.jsonl'
    rows = [json.loads(line) for line in records_path.read_text().splitlines()] \
        if records_path.exists() else []
    last_score = json.loads((LOCAL / 'LIVE_SCORE.json').read_text()) \
        if (LOCAL / 'LIVE_SCORE.json').exists() else None
    curve = last_score.get('curve', []) if last_score else []
    if not curve:
        curve = [{'elapsed_seconds_since_generator_start': 0.0,
                  'samples_seen': 0, 'top1_query_hits': 0,
                  'top2_query_hits': 0, 'oracle_query_hits': 0}]
    while True:
        status = remote_state()['status']
        if status == 'blocked':
            atomic_json(LOCAL / 'WATCH_BLOCKED.json', {'remote_status': status})
            raise RuntimeError('remote direct-grid run blocked')
        new = get_new(len(rows) + 1) if status in {'running', 'terminal'} else []
        if new:
            with records_path.open('a') as stream:
                for raw in new:
                    n = len(rows)
                    assert n < 3840
                    assert (raw['task_id'], raw['query_index'], raw['sample_index']) \
                        == (task_ids[n // 256], 0, n % 256)
                    stream.write(json.dumps(raw, separators=(',', ':')) + '\n')
                    rows.append(raw)
                    if len(rows) % 16 == 0 or len(rows) == 3840:
                        selected, diagnostics = choices(rows, task_ids)
                        top1, top2, oracle = score(selected, rows, answers, task_ids)
                        curve.append({
                            'elapsed_seconds_since_generator_start':
                                raw['elapsed_seconds_since_start'],
                            'samples_seen': len(rows),
                            'top1_query_hits': top1,
                            'top2_query_hits': top2,
                            'oracle_query_hits': oracle,
                        })
                        atomic_json(LOCAL / 'LIVE_SCORE.json', {
                            'schema': 'diffusiongemma-direct-arc15-live-score-v1',
                            'run_id': 'opencode_diffusiongemma_direct_arc15_multisample256_20260913',
                            'task_ids': task_ids, 'query_denominator': 15,
                            'samples_seen': len(rows), 'planned_samples': 3840,
                            'top1_query_hits': top1, 'top2_query_hits': top2,
                            'oracle_query_hits_diagnostic': oracle,
                            'selection_policy': 'two most frequent distinct parsed grids; ties by first sample',
                            'selected': selected, 'diagnostics': diagnostics,
                            'curve': curve,
                            'clock_basis': 'generator time; host scoring is separate',
                            'query_labels_used_only_host_side': True,
                        })
                stream.flush()
        if status == 'terminal' and len(rows) == 3840:
            remote_sha = remote(f'sha256sum {REMOTE}/generation/records.jsonl').split()[0]
            local_sha = hashlib.sha256(records_path.read_bytes()).hexdigest()
            assert remote_sha == local_sha
            final = json.loads((LOCAL / 'LIVE_SCORE.json').read_text())
            final['status'] = 'completed'
            final['records_sha256'] = local_sha
            atomic_json(LOCAL / 'HOST_FINAL_SCORE.json', final)
            print(json.dumps({'top2': final['top2_query_hits'],
                              'oracle': final['oracle_query_hits_diagnostic'],
                              'queries': 15}), flush=True)
            return
        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--interval', type=float, default=30.0)
    args = parser.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / 'WATCH.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.interval)


if __name__ == '__main__':
    main()
