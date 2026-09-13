#!/usr/bin/env python3
"""Read-only, run-identity-bound GH200 telemetry sampling; never dispatches."""
import argparse,json,subprocess,time
from pathlib import Path

REMOTE = r'''
import sys,json,urllib.request,subprocess,time,re
from pathlib import Path
r=Path(sys.argv[1]);p=json.loads((r/'bundle/PLAN.json').read_text())
unit=p['container']+'.service'
state=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True)
fields=dict(line.split('=',1) for line in state.splitlines() if '=' in line)
pid=int(fields.get('MainPID') or 0)
identity=Path('/proc')/str(pid)/'cmdline'
terminal=(r/'TERMINAL').exists()
if not pid or not identity.exists() or str(r).encode() not in identity.read_bytes():
 print(json.dumps({'run_id':r.name,'status':'not_live','terminal':terminal,'unit':unit,'observed_unix':time.time()}));sys.exit(0)
if not (r/'STARTED').exists() or terminal:
 print(json.dumps({'run_id':r.name,'status':'terminal' if terminal else 'queued','terminal':terminal,'controller_pid':pid,'unit':unit,'observed_unix':time.time()}));sys.exit(0)
port=int(p['model_port'])
values={}
wanted={
 'vllm:num_requests_running','vllm:num_requests_waiting',
 'vllm:kv_cache_usage_perc','vllm:num_preemptions_total',
 'vllm:prompt_tokens_total','vllm:generation_tokens_total',
 'vllm:request_prefill_time_seconds_sum','vllm:request_prefill_time_seconds_count',
 'vllm:request_decode_time_seconds_sum','vllm:request_decode_time_seconds_count',
}
try:
 data=urllib.request.urlopen('http://127.0.0.1:%s/metrics'%port,timeout=5).read().decode()
 for line in data.splitlines():
  key=line.split('{')[0]
  if key in wanted:
   values[key]=values.get(key,0)+float(line.rsplit(' ',1)[-1])
except Exception as e: values['metrics_error']=type(e).__name__
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip()
print(json.dumps({'run_id':r.name,'status':'live','controller_pid':pid,'unit':unit,'model_port':port,'observed_unix':time.time(),'gpu_utilization_memory_csv':gpu,'metrics':values}))
'''

def sample(run_id):
    root='/lambda/nfs/east-3/arc2026-drm/runs/'+run_id
    p=subprocess.run(['ssh','-i','/home/jcole75/.ssh/tpu_key','-o','BatchMode=yes','-o','ConnectTimeout=10','ubuntu@192.222.56.189','python3','-',root],input=REMOTE,text=True,capture_output=True,timeout=30,check=True)
    x=json.loads(p.stdout)
    c=Path(__file__).resolve().parents[1]/'eval_out'/run_id;c.mkdir(exist_ok=True)
    history=c/'RUNTIME_TELEMETRY.jsonl'
    old=json.loads(history.read_text().splitlines()[-1]) if history.exists() else None
    if old and old.get('controller_pid')==x.get('controller_pid'):
        dt=x['observed_unix']-old['observed_unix']
        for key,label in [('vllm:generation_tokens_total','interval_generation_tokens_per_second'),('vllm:prompt_tokens_total','interval_prompt_tokens_per_second')]:
            now,prev=x.get('metrics',{}).get(key),old.get('metrics',{}).get(key)
            if dt>0 and now is not None and prev is not None and now>=prev:x[label]=(now-prev)/dt
        x['interval_seconds']=dt
    with history.open('a') as f:f.write(json.dumps(x,sort_keys=True)+'\n')
    (c/'RUNTIME_TELEMETRY.json').write_text(json.dumps(x,indent=2)+'\n')
    return x

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run_id')
    p.add_argument('--watch',action='store_true')
    p.add_argument('--interval',type=float,default=15.0)
    args=p.parse_args()
    if args.interval < 5:
        p.error('interval must be at least five seconds')
    while True:
        result=sample(args.run_id)
        print(json.dumps(result),flush=True)
        if not args.watch or result.get('terminal'):
            break
        time.sleep(args.interval)
