#!/usr/bin/env python3
"""Host-only, streaming score for the paired ARC-1.5 TTT mechanism pilot."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time


LOCAL = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-visible-ttt-paired3-20260913')
REMOTE = '/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_visible_ttt_paired3_20260913'
HOST = 'ubuntu@192.222.56.189'
SSH = ['ssh', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=8', HOST]
SCP = ['scp', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=8']
IDS = ('task_93', 'task_72', 'task_14')
ARMS = ('baseline', 'ttt512')


def command(argv: list[str], *, timeout: int = 30) -> str:
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'command failed ({result.returncode}): {result.stderr[-400:]}')
    return result.stdout.strip()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def valid_grid(grid) -> bool:
    return (isinstance(grid, list) and 1 <= len(grid) <= 30
            and all(isinstance(row, list) and 1 <= len(row) <= 30
                    and len(row) == len(grid[0])
                    and all(type(cell) is int and 0 <= cell <= 9 for cell in row)
                    for row in grid))


def score(records: dict[tuple[str, str], list[dict]], labels: dict) -> dict:
    arm_scores = {}
    for arm in ARMS:
        top1 = top2 = oracle = parsed = count = 0
        per_item = []
        for task_id in IDS:
            rows = records.get((task_id, arm), [])
            assert len(rows) <= 256
            seen = set()
            selected = []
            label = labels[task_id][0]
            hit_any = False
            for row in rows:
                assert row['task_id'] == task_id and row['arm'] == arm
                assert row['query_index'] == 0
                grid = row['prediction']
                count += 1
                if not valid_grid(grid):
                    continue
                parsed += 1
                hit_any |= grid == label
                key = json.dumps(grid, separators=(',', ':'))
                if key not in seen:
                    seen.add(key)
                    if len(selected) < 2:
                        selected.append(grid)
            hits = [grid == label for grid in selected]
            top1 += bool(hits and hits[0])
            top2 += any(hits)
            oracle += hit_any
            per_item.append({'task_id': task_id, 'samples': len(rows),
                             'selected_top1_hit': bool(hits and hits[0]),
                             'selected_top2_hit': any(hits),
                             'oracle_hit': hit_any})
        curve = [{'elapsed_seconds': 0.0, 'top1_query_hits': 0,
                  'top2_query_hits': 0, 'oracle_query_hits': 0}]
        observed = {task_id: [] for task_id in IDS}
        unique = {task_id: set() for task_id in IDS}
        oracle_seen = set()
        for row in sorted((row for task_id in IDS for row in records.get((task_id, arm), [])),
                          key=lambda entry: entry['elapsed_seconds_since_start']):
            task_id = row['task_id']
            grid = row['prediction']
            if valid_grid(grid):
                if grid == labels[task_id][0]:
                    oracle_seen.add(task_id)
                key = json.dumps(grid, separators=(',', ':'))
                if key not in unique[task_id]:
                    unique[task_id].add(key)
                    if len(observed[task_id]) < 2:
                        observed[task_id].append(grid)
            hits1 = sum(bool(observed[tid]) and observed[tid][0] == labels[tid][0]
                        for tid in IDS)
            hits2 = sum(any(candidate == labels[tid][0] for candidate in observed[tid])
                        for tid in IDS)
            if (hits1 != curve[-1]['top1_query_hits']
                    or hits2 != curve[-1]['top2_query_hits']
                    or len(oracle_seen) != curve[-1]['oracle_query_hits']):
                curve.append({'elapsed_seconds': row['elapsed_seconds_since_start'],
                              'top1_query_hits': hits1, 'top2_query_hits': hits2,
                              'oracle_query_hits': len(oracle_seen)})
        all_rows = [row for task_id in IDS for row in records.get((task_id, arm), [])]
        if all_rows:
            curve.append({'elapsed_seconds': max(row['elapsed_seconds_since_start']
                                                 for row in all_rows),
                          'top1_query_hits': top1, 'top2_query_hits': top2,
                          'oracle_query_hits': oracle})
        arm_scores[arm] = {'top1_query_hits': top1, 'top2_query_hits': top2,
                           'oracle_at_256_query_hits': oracle,
                           'query_denominator': len(IDS), 'samples': count,
                           'parsed_samples': parsed, 'per_item': per_item,
                           'curve': curve}
    return arm_scores


def fetch_rows(task_id: str, arm: str, *, final: bool) -> list[dict]:
    name = f'{task_id}-{arm}.jsonl'
    destination = LOCAL / 'generation' / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    exists = subprocess.run([*SSH, f'test -f {REMOTE}/output/{name}'],
                            capture_output=True, timeout=15)
    if exists.returncode:
        if final:
            raise RuntimeError(f'completed run lacks {name}')
        return []
    temp = destination.with_suffix('.copying')
    command([*SCP, f'{HOST}:{REMOTE}/output/{name}', str(temp)], timeout=60)
    if final:
        expected = command([*SSH, f'sha256sum {REMOTE}/output/{name}']).split()[0]
        if sha(temp) != expected:
            raise RuntimeError(f'final SHA-256 mismatch: {name}')
        temp.replace(destination)
        raw = destination.read_text()
        assert raw.endswith('\n')
        lines = raw.splitlines()
    else:
        raw = temp.read_text()
        temp.unlink()
        lines = raw.split('\n')[:-1]
    rows = [json.loads(line) for line in lines if line]
    assert len(rows) <= 256
    assert [(row['view_index'], row['sample_index']) for row in rows] == [
        (view, sample) for view in range(16) for sample in range(16)][:len(rows)]
    return rows


def fetch_final_metadata() -> None:
    names = ('STARTED', 'COMPLETED', 'PROGRESS.json',
             *(f'{task_id}-ttt-progress.json' for task_id in IDS))
    for name in names:
        remote_file = f'{REMOTE}/output/{name}'
        expected = command([*SSH, f'sha256sum {remote_file}']).split()[0]
        local_file = LOCAL / 'generation' / name
        temp = local_file.with_suffix('.copying')
        command([*SCP, f'{HOST}:{remote_file}', str(temp)], timeout=60)
        if sha(temp) != expected:
            raise RuntimeError(f'final metadata SHA-256 mismatch: {name}')
        temp.replace(local_file)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--interval', type=float, default=30)
    args = parser.parse_args()
    assert args.interval >= 5
    assert not (LOCAL / 'HOST_FINAL_SCORE.json').exists()
    plan = json.loads((LOCAL / 'PLAN.json').read_text())
    assert plan['schema'] == 'diffusiongemma-visible-ttt-paired-pilot-v1'
    assert plan['task_ids'] == list(IDS) and plan['arms'] == list(ARMS)
    remote_sha = command([*SSH, f'sha256sum {REMOTE}/PLAN.json']).split()[0]
    assert sha(LOCAL / 'PLAN.json') == remote_sha
    labels = json.loads(Path('/home/jcole75/arc2026/data/arc-agi-1-5_solutions.json').read_text())
    assert all(len(labels[task_id]) == 1 for task_id in IDS)
    with (LOCAL / 'WATCH.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            state = command([*SSH, f'if test -f {REMOTE}/QUEUE_TERMINAL; then echo completed; '
                             f'elif test -f {REMOTE}/QUEUE_BLOCKED; then echo blocked; '
                             'else echo running; fi'])
            if state == 'blocked':
                (LOCAL / 'WATCH_BLOCKED').write_text(str(time.time()) + '\n')
                raise RuntimeError('remote paired TTT pilot blocked')
            final = state == 'completed'
            records = {(task_id, arm): fetch_rows(task_id, arm, final=final)
                       for task_id in IDS for arm in ARMS}
            if final:
                assert all(len(rows) == 256 for rows in records.values())
                fetch_final_metadata()
            payload = {'schema': 'diffusiongemma-visible-ttt-paired-host-v1',
                       'run_id': plan['run_id'], 'partial': not final,
                       'source_panel': 'source-disjoint ARC-1.5 clean15, three selected tasks',
                       'not_an_arc2_evaluation_score': True,
                       'plan_sha256': remote_sha, 'observed_at': time.time(),
                       'arms': score(records, labels)}
            atomic_json(LOCAL / ('HOST_FINAL_SCORE.json' if final else 'LIVE_SCORE.json'), payload)
            if final:
                (LOCAL / 'WATCH_TERMINAL').write_text(str(time.time()) + '\n')
                command(['/usr/bin/python3',
                         '/home/jcole75/arc2026/scripts/report_diffusiongemma_visible_ttt_pilot.py'],
                        timeout=120)
                return
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
