#!/usr/bin/env python3
"""C14 local evidence collector and terminal cleanup; credentials stay local.

Runs independently as a user service. Pulls verified snapshots every five minutes,
keeps traces outside git, and destroys only the owned contract after a terminal
archive is secured. The independent guard may destroy sooner at its budget gate.
"""
import argparse
from datetime import datetime
import hashlib
import json
import shlex
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from zoneinfo import ZoneInfo

import task_c14_vast_20261013 as guard
import task_c10_vast_20261012 as api
import task_c10b_vast_20261012 as old

BASE=Path(__file__).resolve().parents[1]
ROOT=Path('/media/jcole75/8T/arc2026-runs/task_c14_20261013')
SSH=BASE/'scripts/task_c10b_ssh_20261012.py'


def transfer(action, items, timeout=120):
    argv=[sys.executable,str(SSH),action,'--state-dir',str(ROOT/'state'),
          '--direct','--timeout',str(timeout),*items]
    r=subprocess.run(argv,capture_output=True,text=True,timeout=timeout+15)
    if r.returncode:
        raise RuntimeError(f'{action} failed ({r.returncode}): {r.stderr[-1000:]}')
    return r.stdout


def snapshot():
    # Remote archive excludes weights/caches and is frozen before transfer.
    text=transfer('run',['python3 /root/task_c10/task_c14_remote_20261013.py archive'],300)
    receipt=json.JSONDecoder().raw_decode(text[text.index('{'):])[0]
    target=ROOT/'c14_snapshot.partial.tgz'
    transfer('pull',['/root/task_c10/c14_snapshot.tgz',str(target)],600)
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    if digest!=receipt['sha256'] or target.stat().st_size!=receipt['bytes']:
        raise RuntimeError('snapshot transfer hash mismatch')
    final=ROOT/'c14_snapshot.tgz';target.replace(final)
    evidence=ROOT/'evidence';evidence.mkdir(exist_ok=True)
    with tarfile.open(final,'r:gz') as archive:
        archive.extractall(evidence,filter='data')
    receipt['pulled_unix']=time.time()
    api.save(ROOT/'snapshot_receipt.json',receipt)
    with (ROOT/'snapshot_history.jsonl').open('a') as log:
        log.write(json.dumps(receipt,sort_keys=True)+'\n')
    return receipt


def report_progress():
    evidence=ROOT/'evidence'
    seq=json.loads((evidence/'C14_SEQUENCE.json').read_text())
    configs=[]
    for p in sorted((evidence/'runs').glob('*/status.json')):
        s=json.loads(p.read_text())
        m=p.parent/'latest_metrics.json'
        metrics=json.loads(m.read_text()) if m.exists() else {}
        configs.append({'name':s['name'],'status':s['status'],'ready_unix':s.get('ready_unix'),
                       'generation_deadline_unix':s.get('generation_deadline_unix'),
                       'active_seed':s.get('active_seed'),'outputs':s.get('outputs'),
                       'interval':metrics.get('interval'),
                       'counts':{k:v for k,v in metrics.get('counters_and_counts',{}).items()
                                 if k in ('vllm:generation_tokens_total','vllm:num_requests_running','vllm:num_requests_waiting','vllm:num_preemptions_total')},
                       'kv_per_engine':metrics.get('kv_per_engine'),
                       'fatal_events':s.get('fatal_events'),'error':s.get('error')})
    now=time.time()
    result={'at_ct':datetime.fromtimestamp(now,ZoneInfo('America/Chicago')).isoformat(),
            'unix':now,'sequence_status':seq['status'],'configs':configs}
    api.save(ROOT/'progress.json',result)
    with (ROOT/'progress.jsonl').open('a') as log:log.write(json.dumps(result,sort_keys=True)+'\n')
    print(json.dumps(result,sort_keys=True),flush=True)
    return result


def stop_on_alarm(progress):
    if progress['sequence_status'] in ('finished','failed'):
        return None
    from task_c14_score_20261013 import telemetry
    rental=json.loads((ROOT/'state/attempt1/rental.json').read_text())
    reason=None
    # The backup timer starts immediately before creation; stop 16 minutes
    # before its conservative boundary so the final archive is secured.
    if time.time()>=rental['created_unix']+21.5*3600-960:
        reason='backup destruction deadline approaching; preserve terminal archive'
    a=ROOT/'evidence/runs/A_flashinfer'
    if a.exists() and len(telemetry(a).get('collapse_windows',[]))>=2:
        reason='A active throughput collapse: two half-hour windows below half initial rate'
    b=ROOT/'evidence/runs/B_triton_fp8'
    if b.exists() and len(telemetry(b).get('collapse_windows',[]))>=2:
        reason='B active throughput collapse: two half-hour windows below half initial rate'
    a_status=a/'status.json'
    if a_status.exists():
        terminal=json.loads(a_status.read_text())['status']
        if terminal in ('completed_bounded_window','completed_both_passes') and not (ROOT/'A_GATE.json').exists():
            from task_c14_score_20261013 import analyze
            grading=analyze(ROOT)
            verdict=grading['arms']['A_flashinfer']
            api.save(ROOT/'A_GATE.json',{'unix':time.time(),'verdict':verdict['verdict'],
                      'reasons':verdict['verdict_reasons'],'passes':verdict['passes'],
                      'scope':'host-only gate after A; frozen flags/seeds unchanged'})
            if verdict['verdict']!='SHIP':
                reason='A failed full-length/accuracy gate; stop remaining reproduction for diagnosis'
                api.save(ROOT/'STOP_QUESTION.json',{'unix':time.time(),
                    'question':'Should a separately authorized Triton reproduction continue after A failed its full-length/accuracy gate?',
                    'reason':reason,'cost_decision':'No further GPU-hour decision made; controller stop requested.'})
    if reason and not (ROOT/'ALARM_STOP.json').exists():
        seq=json.loads((ROOT/'evidence/C14_SEQUENCE.json').read_text())
        status_paths=list((ROOT/'evidence/runs').glob('*/status.json'))
        controllers={json.loads(p.read_text())['controller_pid'] for p in status_paths}
        if len(controllers)!=1:
            raise RuntimeError('ambiguous controller identity at alarm')
        controller=next(iter(controllers))
        code=(f"import os,signal; from pathlib import Path; p=Path('/proc/{int(controller)}/cmdline')\n"
              "if p.exists():\n"
              " assert b'task_c14_remote_20261013.py' in p.read_bytes(), 'controller PID identity changed'\n"
              f" try: os.kill({int(controller)},signal.SIGTERM)\n"
              " except ProcessLookupError: pass\n")
        transfer('run',['python3 -c '+shlex.quote(code)])
        api.save(ROOT/'ALARM_STOP.json',{'unix':time.time(),'reason':reason,'controller_pid':controller})
        print('C14 alarm stop: '+reason,flush=True)
    return reason


def settle(token):
    from task_c10b_closeout_20261012 import snapshot as account_snapshot
    result=account_snapshot(token,ROOT/'state')
    api.save(ROOT/'state/final_account_snapshot.json',result)
    return result


def finalize(token, reason):
    guard.configure()
    destruction=[old.destroy_attempt(token,p.parent,reason) for p in old.attempts(ROOT/'state')]
    if any(r.get('label','').startswith(guard.PREFIX) for r in api.list_instances(token)):
        raise RuntimeError('owned contract remains after cleanup')
    api.save(ROOT/'state/finished.json',{'at_utc':api.stamp(),'destruction':destruction})
    subprocess.run(['systemctl','--user','stop','task-c14-vast-deadline-20261013.timer'],check=False,timeout=15)
    # Save a first account receipt immediately; delayed settlement is sampled below.
    settle(token)
    cmd=[sys.executable,str(BASE/'scripts/task_c14_score_20261013.py'),'--root',str(ROOT),
         '--report',str(BASE/'docs/experiments/task_c14_20261013.md')]
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=600)
    (ROOT/'grading.log').write_text(r.stdout+r.stderr)
    if r.returncode:raise RuntimeError(f'host grading failed ({r.returncode})')
    settlement_started=time.time()
    stable_tail=0
    previous_cost=None
    for _ in range(48):
        time.sleep(15)
        observed=settle(token)
        current_cost=(observed['account_credit_after'],observed['parent_charge_total_rounded'])
        stable_tail=stable_tail+1 if current_cost==previous_cost else 0
        previous_cost=current_cost
        if time.time()-settlement_started>=480 and stable_tail>=3:
            break
    api.save(ROOT/'state/billing_settlement_status.json',{
        'at_utc':api.stamp(),'observed_seconds':time.time()-settlement_started,
        'stable_tail_samples':stable_tail,
        'status':'stable_after_at_least_8_minutes' if stable_tail>=3 else 'settlement_not_confirmed_within_bounded_observation'})
    # Refresh cost after provider billing settlement, then commit only C14 report.
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=600)
    (ROOT/'grading_settled.log').write_text(r.stdout+r.stderr)
    if r.returncode:raise RuntimeError('settled report refresh failed')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=BASE,text=True,timeout=15).strip()
    if branch!='dev':
        raise RuntimeError('report is ready but branch changed from dev; do not stage unrelated branch')
    subprocess.run(['git','diff','--check','--','docs/experiments/task_c14_20261013.md'],cwd=BASE,check=True,timeout=30)
    subprocess.run(['git','add','docs/experiments/task_c14_20261013.md'],cwd=BASE,check=True,timeout=30)
    subprocess.run(['git','commit','-m','C14: record full-length L4 evidence, verdicts and verified cleanup'],cwd=BASE,check=True,timeout=60)
    api.save(ROOT/'FINALIZED.json',{'at_utc':api.stamp(),'reason':reason,'grading_returncode':0})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('watch','snapshot','finalize'))
    args=p.parse_args();guard.configure()
    token=api.key(BASE/'.env')
    if args.action=='snapshot':
        snapshot();report_progress();return
    if args.action=='finalize':
        finalize(token,'explicit_terminal_cleanup');return
    errors=0
    while not (ROOT/'FINALIZED.json').exists():
        try:
            attempts=old.attempts(ROOT/'state')
            if attempts and all((p.parent/'destroyed.json').exists() for p in attempts):
                finalize(token,'budget_guard_already_destroyed');return
            snapshot()
            progress=report_progress()
            stop_on_alarm(progress)
            errors=0
            if progress['sequence_status'] in ('finished','failed'):
                if not json.loads((ROOT/'snapshot_receipt.json').read_text())['terminal']:
                    raise RuntimeError('terminal archive not verified')
                finalize(token,'terminal_sequence_archive_verified');return
        except Exception as exc:
            errors+=1
            api.log(ROOT/'state',{'event':'collector_error','type':type(exc).__name__,
                                'message':str(exc)[:1600],'consecutive':errors})
            print(f'collector error {errors}: {type(exc).__name__}: {exc}',flush=True)
            # Keep retrying; the independent budget guard still owns hard stop.
        time.sleep(300 if not errors else 30)


if __name__=='__main__':main()
