#!/usr/bin/env python3
"""Archive finite L4 compatibility test and publish its actual process state."""
import json
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT/'eval_out/vast_l4_9b_vllm_20260907'
ARCHIVE=Path('/media/jcole75/8T/arc2026-runs/vast_l4_9b_vllm_20260907')
SSH=['ssh','-i','/home/jcole75/.ssh/vast_ai_ed25519','-p','40124','-o','BatchMode=yes','-o','ConnectTimeout=10']
HOST='root@162.210.22.189'
def read(name):
    p=ARCHIVE/name
    return json.loads(p.read_text()) if p.exists() else None
if not ARCHIVE.parent.parent.is_mount():
    # The mount is /media/jcole75/8T, one level above arc2026-runs.
    raise RuntimeError('8T archive mount unavailable')
ARCHIVE.mkdir(exist_ok=True)
for _ in range(360):
    subprocess.run(['rsync','-a','--timeout=30','-e',' '.join(SSH),HOST+':/workspace/arc-9b-fp8-smoke/',str(ARCHIVE)+'/'],check=True,timeout=60)
    live=subprocess.run(SSH+[HOST,'kill -0 21735'],capture_output=True,timeout=20)
    terminal=(ARCHIVE/'TERMINAL').exists()
    status='complete' if (ARCHIVE/'COMPLETED').exists() else 'failed' if terminal else 'running' if (ARCHIVE/'STARTED').exists() else 'queued'
    if live.returncode==1 and not terminal:status='stopped without terminal receipt'
    payload={'status':status,'generated_utc':datetime.now(timezone.utc).isoformat(),'process_live':live.returncode==0,'process_check_available':live.returncode in (0,1),'provenance':'Vast single L4, official Qwen3.5-9B dynamically quantized FP8 in vLLM; concurrency1/4/15 synthetic test, no ARC score','results':read('RESULTS.json'),'error':read('ERROR.json')}
    tmp=CONTROL/'LIVE_STATUS.tmp';tmp.write_text(json.dumps(payload,indent=2)+'\n');tmp.replace(CONTROL/'LIVE_STATUS.json')
    if terminal:break
    time.sleep(30)
else:raise RuntimeError('Observation expired; remote run not assumed stopped')
