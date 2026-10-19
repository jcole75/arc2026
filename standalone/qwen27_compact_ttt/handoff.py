#!/usr/bin/env python3
"""Temporarily hand the 3090 to an explicitly authorized smoke, then restore Qwen."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import os
import signal
import time
import urllib.request

UNIT='arc-lab-3090-l4balanced-c2-43008-after-arc2.service'
RESTORE=['/usr/bin/env','GGML_CUDA_DISABLE_GRAPHS=1',
 'QWEN38_MODEL=/tmp/arc-lab-model-cache/Qwen3.8-27B-UD-Q4_K_XL.gguf',
 'QWEN38_PORT=8085','QWEN38_CTX=86016','QWEN38_PARALLEL=2',
 'QWEN38_MTP_N_MAX=2','QWEN38_UBATCH_SIZE=512','QWEN38_FLASH_ATTN=on',
 'QWEN38_CACHE_REUSE=0','QWEN38_REASONING_BUDGET=1024',
 'QWEN38_LOG=/media/jcole75/8T/arc2026-runs/arc-lab-local/l4-cross-stack-screen-20260928T1722Z/model-qwen38-27b-c2-43008-after-arc2.log',
 '/tmp/arc-lab-overnight-next/scripts/serve_local_qwen38_l4.sh']

def get(url):
    with urllib.request.urlopen(url,timeout=5) as response:
        return json.load(response)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--receipt-dir',type=Path,required=True)
    ap.add_argument('--timeout-seconds',type=int,default=1800)
    ap.add_argument('command',nargs=argparse.REMAINDER)
    a=ap.parse_args()
    command=a.command[1:] if a.command and a.command[0]=='--' else a.command
    if not command: raise ValueError('Training command required')
    a.receipt_dir.mkdir(parents=True,exist_ok=False)
    receipt={'unit':UNIT,'command':command,'restore_command':RESTORE,
             'authorization':'User explicitly allowed stopping anything on the3090',
             'started_unix':time.time()}
    unit_info=subprocess.run(['systemctl','--user','cat',UNIT],capture_output=True,text=True)
    (a.receipt_dir/'original-unit.service').write_text(unit_info.stdout+unit_info.stderr)
    receipt['original_slots']=get('http://127.0.0.1:8085/slots')
    # Training runner also refuses admission if any other compute process owns the GPU.
    # Only this documented model unit is stopped, regardless of broader permission.
    try:
        subprocess.run(['systemctl','--user','stop',UNIT],check=True)
        receipt['stopped_unix']=time.time()
        process=subprocess.Popen(command,start_new_session=True)
        try:
            receipt['smoke_exit_code']=process.wait(timeout=a.timeout_seconds)
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL)
                    process.wait()
    except BaseException as exc:
        receipt['error']=repr(exc)
        raise
    finally:
        existing=subprocess.run(['systemctl','--user','start',UNIT],capture_output=True,text=True)
        if existing.returncode:
            restore=subprocess.run(['systemd-run','--user','--unit='+UNIT,
                '--description=ARC Lab balanced 27B c2 43008 context restored after compact TTT smoke',
                *RESTORE],capture_output=True,text=True)
            receipt['restore_launch']={'exit_code':restore.returncode,'stdout':restore.stdout,'stderr':restore.stderr}
        else:
            receipt['restore_launch']={'exit_code':0,'method':'systemctl start'}
        for _ in range(60):
            try:
                health=get('http://127.0.0.1:8085/health')
                if health.get('status')=='ok':
                    receipt['restored_health']=health
                    receipt['restored_models']=get('http://127.0.0.1:8085/v1/models')
                    receipt['restored_slots']=get('http://127.0.0.1:8085/slots')
                    break
            except Exception:
                pass
            time.sleep(1)
        receipt['finished_unix']=time.time()
        (a.receipt_dir/'handoff.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt,indent=2),flush=True)
    if receipt.get('smoke_exit_code')!=0: raise SystemExit(receipt.get('smoke_exit_code',1))
    if 'restored_health' not in receipt: raise SystemExit('Qwen restore health not verified')

if __name__=='__main__': main()
