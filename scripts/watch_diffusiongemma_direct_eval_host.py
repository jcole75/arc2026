#!/usr/bin/env python3
"""Score arriving DiffusionGemma holdout15 predictions on the local host only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from score_opencode_query_weighted import score_submission


ROOT = Path('/home/jcole75/arc2026')
LOCAL = ROOT / 'eval_out/diffusiongemma_direct_pilot_holdout_dev15'
REMOTE = '/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_direct_eval_holdout15_20260912/eval_run'
HOST = 'ubuntu@192.222.56.189'


def ssh_read(path: str) -> str | None:
    command = subprocess.run(['ssh', HOST, 'cat ' + path], text=True,
                             capture_output=True, timeout=25, check=False)
    return command.stdout if command.returncode == 0 else None


def read_json(path: str):
    text = ssh_read(path)
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def score_partial(partial: dict, challenges: dict, solutions: dict) -> dict:
    full = {
        task_id: [{'attempt_1': [], 'attempt_2': []} for _ in task['test']]
        for task_id, task in challenges.items()
    }
    for task_id, rows in partial.items():
        if task_id not in full or not isinstance(rows, list) or len(rows) > len(full[task_id]):
            raise ValueError('partial submission differs from frozen panel')
        for index, row in enumerate(rows):
            full[task_id][index] = row
    result = score_submission(full, challenges, solutions)
    result['answered_queries'] = sum(len(rows) for rows in partial.values())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=float, default=30.0)
    args = parser.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    panel = json.loads((LOCAL / 'PANEL.json').read_text())
    challenge_bytes = (LOCAL / 'challenges.json').read_bytes()
    assert hashlib.sha256(challenge_bytes).hexdigest() == panel['challenge_sha256']
    challenges = json.loads(challenge_bytes)
    assert set(challenges) == set(panel['task_ids'])
    solutions = json.loads((ROOT / 'data/arc-agi-2_evaluation_solutions.json').read_text())
    assert set(challenges).issubset(solutions)
    curve_path = LOCAL / 'score_curve.json'
    curve = []
    last_hash = None
    while True:
        partial = read_json(REMOTE + '/submission.json')
        records = read_json(REMOTE + '/records.json')
        started = ssh_read(REMOTE + '/STARTED')
        completed = ssh_read(REMOTE + '/COMPLETED')
        if partial is not None:
            digest = hashlib.sha256(json.dumps(partial, sort_keys=True).encode()).hexdigest()
            if digest != last_hash:
                result = score_partial(partial, challenges, solutions)
                elapsed = (records[-1].get('elapsed_seconds_since_start')
                           if isinstance(records, list) and records else None)
                snapshot = {'elapsed_seconds': elapsed,
                            'terminal': False, 'submission_sha256': digest, **result}
                curve.append(snapshot)
                curve_path.write_text(json.dumps(curve, indent=2) + '\n')
                (LOCAL / 'latest_submission.json').write_text(json.dumps(partial, indent=2) + '\n')
                print(json.dumps(snapshot), flush=True)
                last_hash = digest
        if completed is not None:
            if partial is None or len(partial) != len(challenges):
                raise RuntimeError('remote COMPLETE without full-panel submission')
            result = score_partial(partial, challenges, solutions)
            elapsed = float(completed.strip()) - float(started.strip())
            snapshot = {'elapsed_seconds': elapsed, 'terminal': True,
                        'submission_sha256': last_hash, **result}
            curve.append(snapshot)
            curve_path.write_text(json.dumps(curve, indent=2) + '\n')
            print(json.dumps(snapshot), flush=True)
            return
        if not args.watch:
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
