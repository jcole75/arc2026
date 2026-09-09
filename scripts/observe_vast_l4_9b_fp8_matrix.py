#!/usr/bin/env python3
"""Finite host-only archival and query scoring for frozen four-replica experiment."""
import json,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
from observe_opencode_eval15_pair import read
from watch_vast_l4fix4_dashboard import _token_usage
ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT/'eval_out/vast_l4_9b_fp8_matrix_20260907'
ARCHIVE=Path('/media/jcole75/8T/arc2026-runs/vast_l4_9b_fp8_matrix_20260907')
SSH=['ssh','-i','/home/jcole75/.ssh/vast_ai_ed25519','-p','40124','-oBatchMode=yes','-oConnectTimeout=10']
def snapshot():
    plan=read(CONTROL/'bundle/PLAN.json');solutions=read(ROOT/'data/arc-agi-2_training_solutions.json')
    arms=[];rows=[]
    for name in plan['arms']:
        base=ARCHIVE/name;state=read(base/'STATUS.json') or {'status':'queued'}
        records=read(base/'pilot/records.json').get('records',[]);by_id={r['task_id']:r for r in records}
        armrows=[]
        for tid in plan['task_ids']:
            r=by_id.get(tid);predictions=(r or {}).get('candidates') or [];gold=solutions[tid]
            points=sum(i<len(predictions) and predictions[i]==g for i,g in enumerate(gold))/len(gold) if r else None
            armrows.append(dict(arm=name,task_id=tid,status='complete' if r else state['status'],training_ok=(r or {}).get('training_ok'),top1=points,top2=points,seconds=(r or {}).get('seconds'),tokens=_token_usage(r or {})))
        tokens={k:sum(r['tokens'][k] for r in armrows) for k in ('prompt','completion','total')}
        clock=read(base/'pilot/CLOCK.json');points=sum(r['top2'] or 0 for r in armrows)
        startup=float((base/'READY').read_text())-float((base/'STARTED').read_text()) if (base/'READY').exists() else None
        stages=[s for r in records for s in r.get('stages',[])]
        arms.append(dict(name=name,status=state['status'],complete=len(records),task_count=15,top1=points,top2=points,clock=clock,tokens=tokens,tokens_per_completed_item=tokens['total']/len(records) if records else None,server_startup_seconds=startup,token_usage_incomplete=sum(bool((s.get('model_result') or {}).get('usage_incomplete')) for s in stages),source_delivered=sum(bool(r.get('source')) for r in records),training_passes=sum(r.get('training_ok') is True for r in records),error=state.get('error'),points_per_startup_inclusive_hour=points*3600/clock['startup_inclusive_seconds'] if clock else None))
        rows.extend(armrows)
    terminal=all((ARCHIVE/n/'TERMINAL').exists() for n in plan['arms'])
    payload=dict(generated_utc=datetime.now(timezone.utc).isoformat(),status=('complete' if all(a['status']=='complete' for a in arms) else 'failed') if terminal else 'running',run='l49matrix',arms=arms,rows=rows,concurrency=60,provenance='Vast four independent single-L4 Qwen3.5-9B FP8 replicas. Image/text crossed with MTP off/on; 15 concurrent requests per replica. Frozen public TRAINING15, seed20260910. Each arm includes its own server startup; queued time excluded. Host-only query scoring. Not public-eval evidence.')
    temp=CONTROL/'LIVE_STATUS.tmp';temp.write_text(json.dumps(payload,indent=2)+'\n');temp.replace(CONTROL/'LIVE_STATUS.json')
    return terminal
if __name__=='__main__':
    assert Path('/media/jcole75/8T').is_mount();ARCHIVE.mkdir(parents=True,exist_ok=True)
    deadline=time.monotonic()+10800
    while time.monotonic()<deadline:
        subprocess.run(['rsync','-az','--timeout=30','-e',' '.join(SSH),'--exclude=bundle/','--exclude=workspace/','root@162.210.22.189:/workspace/arc-l4-9b-fp8-matrix/',str(ARCHIVE)+'/'],check=True,timeout=60)
        if snapshot():break
        time.sleep(30)
    else:raise TimeoutError('Observer expired; inspect exact runner PIDs before acting')
