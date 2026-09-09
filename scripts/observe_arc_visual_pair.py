#!/usr/bin/env python3
"""Read-only archival and host scoring for the fixed training visual comparison."""
import json
import argparse
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
from observe_opencode_eval15_pair import read
from watch_vast_l4fix4_dashboard import _token_usage
ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT/'eval_out/opencode_visual_pair_20260907'
ARCHIVE=Path('/media/jcole75/8T/arc2026-runs/opencode_visual_pair_20260907')
REMOTE='ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/opencode_visual_pair_20260907/'
SPLIT='training'
def combined_tokens(record):
    total = _token_usage(record)
    # Executable records repeat one task-level generation across query rows.
    executable = record.get('executable_records') or []
    if executable:
        extra = _token_usage(executable[0])
        total = {key: total[key] + extra[key] for key in total}
    return total

def snapshot():
    plan=read(CONTROL/'bundle/PLAN.json');tasks=read(CONTROL/'bundle/challenges.json')
    solutions=read(ROOT/f'data/arc-agi-2_{SPLIT}_solutions.json')
    arms=[];rows=[]
    for arm in plan['arms']:
        folder=ARCHIVE/arm
        records={r['task_id']:r for r in read(folder/'pilot/records.json').get('records',[])}
        done=(folder/'TERMINAL').exists();started=(folder/'STARTED').exists()
        arm_rows=[]
        for tid in tasks:
            r=records.get(tid);points=None
            if r is not None:
                predictions=r.get('candidates') or []
                expected=solutions[tid]
                points=sum(i<len(predictions) and predictions[i]==target for i,target in enumerate(expected))/len(expected)
            arm_rows.append(dict(arm=arm,task_id=tid,status='complete' if r is not None else 'unfinished' if done else 'running' if started else 'queued',
                training_ok=r.get('training_ok') if r else None,top1=points,top2=points,seconds=r.get('seconds') if r else None,tokens=combined_tokens(r or {}),token_usage_incomplete=any((stage.get('model_result') or {}).get('usage_incomplete') for stage in (r or {}).get('stages', []))))
        if arm == 'cascade' and not done:
            for row in arm_rows:
                record = records.get(row['task_id']) or {}
                if record and not record.get('training_ok') and not record.get('executable_records'):
                    row['status'] = 'refining'
        clock=read(folder/'CLOCK.json')
        points=sum(r['top2'] or 0 for r in arm_rows)
        elapsed=clock.get('startup_inclusive_seconds')
        tokens={key:sum(r['tokens'][key] for r in arm_rows) for key in ('prompt','completion','total')}
        stages=[stage for record in records.values() for stage in record.get('stages',[])]
        startup=None
        if (folder/'READY').exists() and (folder/'STARTED').exists():
            startup=float((folder/'READY').read_text())-float((folder/'STARTED').read_text())
        arms.append(dict(name=arm,status='complete' if done and len(records)==len(tasks) else 'stopped' if done else 'running' if started else 'queued',
            complete=sum(row['status']=='complete' for row in arm_rows),task_count=len(tasks),top1=points,top2=points,clock=clock,
            server_startup_seconds=startup,tokens=tokens,token_usage_incomplete=sum(bool((stage.get('model_result') or {}).get('usage_incomplete')) for stage in stages),tokens_per_completed_item=tokens['total']/len(records) if records else None,
            points_per_startup_inclusive_hour=points*3600/elapsed if done and elapsed else None,
            training_passes=sum(r.get('training_ok') is True for r in records.values()),
            source_delivered=sum(bool(r.get('source')) for r in records.values()),
            length_limited_stages=sum((stage.get('model_result') or {}).get('finish_reason')=='length' for stage in stages)))
        rows.extend(arm_rows)
    terminal=(ARCHIVE/'TERMINAL').exists() or (ARCHIVE/'REMOTE_PROCESS_MISSING').exists()
    payload=dict(generated_utc=datetime.now(timezone.utc).isoformat(),status='complete' if (ARCHIVE/'COMPLETED').exists() else 'failed' if terminal else 'running' if (ARCHIVE/'STARTED').exists() else 'queued',arms=arms,rows=rows,concurrency=15,
        provenance=plan.get('provenance') or ('ARC-AGI-2 public EVALUATION: fixed smallest15 outside holdout30, 19 queries; official task-averaged points, one candidate per query. Labels remain local.' if SPLIT=='evaluation' else 'ARC-AGI-2 public TRAINING: same 15 tasks in all four arms. Host-only official-equivalent query scoring; no public-eval claim.'))
    p=CONTROL/'LIVE_STATUS.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2)+'\n');tmp.replace(p)
    return terminal

def main():
    global CONTROL, ARCHIVE, REMOTE, SPLIT
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',default='opencode_visual_pair_20260907')
    parser.add_argument('--runner-pid',type=int,default=3155910)
    parser.add_argument('--solutions-split',choices=['training','evaluation'],default='training')
    args=parser.parse_args()
    SPLIT=args.solutions_split
    if '/' in args.run_name or '..' in args.run_name or args.runner_pid <= 0:
        raise ValueError('Invalid run identity')
    CONTROL=ROOT/'eval_out'/args.run_name
    ARCHIVE=Path('/media/jcole75/8T/arc2026-runs')/args.run_name
    REMOTE='ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/'+args.run_name+'/'
    assert Path('/media/jcole75/8T').is_mount()
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    command=['rsync','-a','--timeout=30','-e','ssh -i /home/jcole75/.ssh/tpu_key -o BatchMode=yes -o ConnectTimeout=10']
    deadline=time.monotonic()+10800
    while time.monotonic()<deadline:
        subprocess.run(command+['--exclude=workspace/','--exclude=*.png',REMOTE,str(ARCHIVE)+'/'],check=True,timeout=60)
        if not (ARCHIVE/'TERMINAL').exists():
            probe=subprocess.run(['ssh','-i','/home/jcole75/.ssh/tpu_key','-o','BatchMode=yes','-o','ConnectTimeout=10',
                'ubuntu@192.222.56.189',f'kill -0 {args.runner_pid}'],capture_output=True,timeout=30)
            if probe.returncode == 1:
                # Confirm final receipts after the process observation, avoiding a
                # normal-completion race. SSH errors are not terminal evidence.
                subprocess.run(command+['--exclude=workspace/','--exclude=*.png',REMOTE,str(ARCHIVE)+'/'],check=True,timeout=60)
                if not (ARCHIVE/'TERMINAL').exists():
                    (ARCHIVE/'REMOTE_PROCESS_MISSING').write_text(f'Verified runner PID {args.runner_pid} disappeared without a terminal receipt.\n')
        if snapshot():
            subprocess.run(command+[REMOTE,str(ARCHIVE)+'/'],check=True,timeout=600)
            snapshot();return
        time.sleep(30)
    raise RuntimeError('Observer expired; remote completion is unproven')
if __name__=='__main__':main()
