#!/usr/bin/env python3
"""Task-only queue: after terminal timing receipts, run bounded frozen dev40.

Uses throughput only to choose a serving recipe; never reads solutions/scores.
An absolute end and STOP marker prevent launching beyond the guarded lease.
"""
import argparse
import json
import math
from pathlib import Path
import re
import os
import signal
import subprocess
import time

ROOT = Path('/root/task_c10')


def rate(path):
    samples=[]
    for line in path.read_text().splitlines():
        row=json.loads(line)
        values=re.findall(r'^vllm:generation_tokens_total(?:\{[^}]*\})?\s+(\S+)',
                          row.get('metrics',''),re.M)
        if values:
            samples.append((row['unix'],sum(float(x) for x in values)))
    if len(samples)<2 or any(b[1]<a[1] for a,b in zip(samples,samples[1:])):
        raise ValueError('missing counters or counter reset')
    duration=samples[-1][0]-samples[0][0]
    if duration<1790:
        raise ValueError('incomplete thirty-minute window')
    return (samples[-1][1]-samples[0][1])/duration


def workload_minutes(end, now):
    # Six minutes for reload/smoke; the caller also reserves export time in end.
    return max(0,math.floor((end-now-360)/60))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-run',required=True)
    parser.add_argument('--end-unix',type=float,required=True)
    args=parser.parse_args()
    decision=ROOT/'dev40_queue_decision.json'
    after=ROOT/'runs'/args.after_run
    baseline=ROOT/'runs/C19c_native_bf16ple_mtp0_off4_retry'
    while not (after/'teardown.json').exists():
        if (ROOT/'STOP').exists() or workload_minutes(args.end_unix,time.time())<10:
            decision.write_text(json.dumps(dict(unix=time.time(),launched=False,reason='stop_or_deadline'))+'\n')
            return
        time.sleep(15)
    base_rate=rate(baseline/'c8/metrics.jsonl')
    mtp_rate=None
    if (after/'sweep_complete.json').exists() and not (after/'failure.json').exists():
        mtp_rate=rate(after/'c8/metrics.jsonl')
    use_mtp=mtp_rate is not None and mtp_rate>base_rate
    mtp,offload,backend=(3,6,'auto') if use_mtp else (0,4,'marlin')
    for _ in range(6):
        used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
                                      '--format=csv,noheader,nounits'],timeout=15,text=True)
        if all(int(x.strip())<500 for x in used.splitlines()):
            break
        time.sleep(10)
    else:
        raise RuntimeError('prior engine did not leave idle GPUs')
    minutes=workload_minutes(args.end_unix,time.time())
    if (ROOT/'STOP').exists() or minutes<10:
        raise RuntimeError('dev40 launch stopped by deadline')
    name=f'C19c_dev40_native_bf16ple_mtp{mtp}_off{offload}'
    if (ROOT/'runs'/name).exists():
        raise RuntimeError('duplicate dev40 launch refused')
    argv=['python3',str(ROOT/'task_c19c_remote_20261014.py'),'serve','--name',name,
          '--streams','8','--context','139264','--cpu-offload',str(offload),'--mtp',str(mtp),
          '--ple-dtype','bfloat16','--moe-backend',backend,'--minutes',str(minutes),
          '--max-tokens','102400','--dev40']
    log=(ROOT/(name+'.manager.log')).open('w')
    proc=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,
                          stdin=subprocess.DEVNULL,start_new_session=True)
    receipt=dict(unix=time.time(),launched=True,pid=proc.pid,name=name,argv=argv,
                 baseline_c8_tok_s=base_rate,mtp_c8_tok_s=mtp_rate,end_unix=args.end_unix,
                 selection='faster complete c8 window; no quality feedback',
                 caveat='offload differs between feasible MTP and no-MTP recipes')
    decision.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
    while proc.poll() is None and time.time()<args.end_unix:
        time.sleep(min(15,max(.01,args.end_unix-time.time())))
    if proc.poll() is None:
        (ROOT/'STOP').touch()
        receipt['absolute_end_stop_unix']=time.time()
        decision.write_text(json.dumps(receipt,indent=2)+'\n')
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            # The owned Python wrapper's finally block tears down its own
            # separately grouped client/server. Never target unrelated PIDs.
            os.killpg(proc.pid,signal.SIGINT)
            proc.wait(timeout=120)
    receipt.update(completed_unix=time.time(),returncode=proc.returncode)
    decision.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    main()
