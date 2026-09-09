#!/usr/bin/env python3
"""Archive this exact L4 run and score queries locally without model feedback."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
from observe_opencode_eval15_pair import read
from watch_vast_l4fix4_dashboard import _token_usage

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / 'eval_out/vast_l4_9b_code_replay_20260907'
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/vast_l4_9b_code_replay_20260907')
SSH = ['ssh', '-i', '/home/jcole75/.ssh/vast_ai_ed25519', '-p', '40124',
       '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']


def main():
    assert Path('/media/jcole75/8T').is_mount()
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    tasks = read(CONTROL / 'bundle/challenges.json')
    solutions = read(ROOT / 'data/arc-agi-2_training_solutions.json')
    deadline = time.monotonic() + 10800
    while time.monotonic() < deadline:
        subprocess.run(['rsync', '-az', '--timeout=30', '-e', ' '.join(SSH),
                        '--exclude=bundle/', '--exclude=workspace/',
                        'root@162.210.22.189:/workspace/arc-l4-9b-code-replay/', str(ARCHIVE) + '/'],
                       check=True, timeout=60)
        state = read(ARCHIVE / 'STATUS.json') or {'status': 'queued'}
        previous = read(CONTROL / 'LIVE_STATUS.json')
        previous_arms = previous.get('arms') or [{}]
        startup_seconds = state.get('startup_seconds', previous_arms[0].get('server_startup_seconds'))
        records = {r['task_id']: r for r in read(ARCHIVE / '9b_text/records.json').get('records', [])}
        rows = []
        for tid in tasks:
            r = records.get(tid)
            predictions = (r or {}).get('candidates') or []
            expected = solutions[tid]
            points = sum(i < len(predictions) and predictions[i] == target
                         for i, target in enumerate(expected)) / len(expected) if r else None
            rows.append(dict(arm='9b_text', task_id=tid,
                status='complete' if r else state.get('status', 'queued'),
                training_ok=r.get('training_ok') if r else None,
                top1=points, top2=points, seconds=r.get('seconds') if r else None,
                tokens=_token_usage(r or {}), token_usage_incomplete=any((stage.get('model_result') or {}).get('usage_incomplete') for stage in (r or {}).get('stages', []))))
        points = sum(r['top2'] or 0 for r in rows)
        tokens = {k: sum(r['tokens'][k] for r in rows) for k in ('prompt', 'completion', 'total')}
        clock = read(ARCHIVE / '9b_text/CLOCK.json')
        stages = [s for r in records.values() for s in r.get('stages', [])]
        arm = dict(name='9b_text', status=state.get('status'), complete=len(records), task_count=len(tasks),
                   top1=points, top2=points, clock=clock, tokens=tokens,
                   token_usage_incomplete=sum(bool((stage.get('model_result') or {}).get('usage_incomplete')) for stage in stages),
                   tokens_per_completed_item=tokens['total']/len(records) if records else None,
                   server_startup_seconds=startup_seconds,
                   source_delivered=sum(bool(r.get('source')) for r in records.values()),
                   training_passes=sum(r.get('training_ok') is True for r in records.values()),
                   length_limited_stages=sum((s.get('model_result') or {}).get('finish_reason') == 'length' for s in stages),
                   points_per_startup_inclusive_hour=points*3600/clock['startup_inclusive_seconds'] if clock else None)
        payload = dict(generated_utc=datetime.now(timezone.utc).isoformat(), status=state.get('status'), run='l49breplay',
                       arms=[arm], rows=rows, concurrency=6, error=state.get('error'),
                       provenance='Vast 4xL4 9B code-only replay of six incomplete training-task deliveries. Prior reasoning reused; original reasoning time excluded. Concurrency six differs from original fifteen. Host-only query scoring; not end-to-end performance.')
        target = CONTROL / 'LIVE_STATUS.json'; temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload, indent=2) + '\n'); temporary.replace(target)
        if (ARCHIVE / 'TERMINAL').exists():
            return
        probe = subprocess.run(SSH + ['root@162.210.22.189', 'kill -0 11919'], capture_output=True, timeout=20)
        if probe.returncode == 1:
            raise RuntimeError('Confirmed L4 runner PID missing without terminal receipt; inspect host')
        time.sleep(30)
    raise TimeoutError('Observer expired without proving remote completion')


if __name__ == '__main__':
    main()
