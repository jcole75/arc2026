#!/usr/bin/env python3
"""Finite, read-only GH200 canary archival and host scoring; never sends feedback."""
import json
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
from observe_opencode_eval15_pair import read, task_points
from watch_vast_l4fix4_dashboard import _token_usage
from arc_dashboard_records import source_delivery_state
ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / 'eval_out/opencode_9b_native_training15_20260907'
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode_9b_native_training15_20260907')
REMOTE = 'ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/opencode_9b_native_training15_20260907/'
def snapshot():
    plan = read(CONTROL/'bundle/PLAN.json')
    records = read(ARCHIVE/'pilot/records.json').get('records', [])
    groups = {}
    for r in records: groups.setdefault(r['task_id'], []).append(r)
    sub = read(ARCHIVE/'pilot/submission.json')
    solutions = read(ROOT/'data/arc-agi-2_training_solutions.json')
    rows = []
    terminal = (ARCHIVE/'TERMINAL').exists()
    running = (ARCHIVE/'STARTED').exists() and not terminal
    for tid in plan['task_ids']:
        rs = groups.get(tid, []); r = rs[0] if rs else {}
        complete = len({x.get('test_index') for x in rs}) == len(solutions[tid])
        rows.append(dict(task_id=tid, status='complete' if complete else 'unfinished' if terminal else 'running' if running else 'queued', training_ok=r.get('training_ok_final'),
            top1=task_points(sub.get(tid, []),solutions[tid],1) if complete else None,
            top2=task_points(sub.get(tid, []),solutions[tid],2) if complete else None,
            tokens=_token_usage(r),seconds=r.get('seconds'),delivery=r.get('code_delivery',{}),
            reasoning_characters=len(r.get('reasoning') or ''), **source_delivery_state(r)))
    payload=dict(generated_utc=datetime.now(timezone.utc).isoformat(),status='complete' if (ARCHIVE/'COMPLETED').exists() else 'failed' if terminal else 'running' if running else 'queued',
        provenance='Qwen3.5-9B base, original native OpenCode with reserved code delivery; no pseudocode stage. Matched training panel, seed and policy to original 27B canary. ARC-AGI-2 public TRAINING, 15 tasks selected by salted ID hash; no public-eval tasks or exact shared support pairs. Host-only query scoring; not public-eval evidence.',
        concurrency=15,rows=rows,clock=read(ARCHIVE/'CLOCK.json'),complete=sum(x['status']=='complete' for x in rows))
    dest=CONTROL/'LIVE_STATUS.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2)+'\n');tmp.replace(dest)
    return terminal

def main():
    if not Path('/media/jcole75/8T').is_mount(): raise RuntimeError('8T is not mounted')
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    command=['rsync','-a','--timeout=30','-e','ssh -i /home/jcole75/.ssh/tpu_key -o BatchMode=yes -o ConnectTimeout=10']
    deadline=time.monotonic()+5400
    while time.monotonic()<deadline:
        subprocess.run(command+['--exclude=scratch/','--exclude=http_capture/',REMOTE,str(ARCHIVE)+'/'],check=True,timeout=60)
        if snapshot():
            subprocess.run(command+[REMOTE,str(ARCHIVE)+'/'],check=True,timeout=600)
            snapshot();return
        time.sleep(30)
    raise RuntimeError('Observation window exhausted; do not infer remote termination')
if __name__=='__main__':main()
