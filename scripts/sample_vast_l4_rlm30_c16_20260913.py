#!/usr/bin/env python3
"""Identity-bound, read-only telemetry for the physical c16 four-L4 run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time


ROOT = Path('/home/jcole75/arc2026')
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
RUN_ID = 'opencode_rlm30_c16_l4_vast_20260913_v2'
KEY = Path('/home/jcole75/.ssh/vast_ai_ed25519')
REMOTE = r'''
import json,subprocess,sys,time,urllib.request
from pathlib import Path
r=Path(sys.argv[1]);run_id=sys.argv[2]
if r.name!=run_id or not (r/'bundle/PLAN.json').is_file():raise SystemExit('wrong remote run')
pid_file=r/'runner.pid';tick_file=r/'runner.pid.start_tick'
live=False;pid=None
if pid_file.is_file() and tick_file.is_file():
 pid=int(pid_file.read_text());proc=Path('/proc')/str(pid)
 if (proc/'stat').is_file() and (proc/'cmdline').is_file():
  fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
  live=(int(fields[19])==int(tick_file.read_text()) and
        run_id.encode() in (proc/'cmdline').read_bytes())
status='live' if live else 'not_live'
values={}
if live:
 wanted={'vllm:num_requests_running','vllm:num_requests_waiting',
 'vllm:kv_cache_usage_perc','vllm:num_preemptions_total',
 'vllm:prompt_tokens_total','vllm:generation_tokens_total',
 'vllm:request_prefill_time_seconds_sum','vllm:request_prefill_time_seconds_count',
 'vllm:request_decode_time_seconds_sum','vllm:request_decode_time_seconds_count'}
 try:
  data=urllib.request.urlopen('http://127.0.0.1:8042/metrics',timeout=5).read().decode()
  for line in data.splitlines():
   key=line.split('{')[0]
   if key in wanted:values[key]=values.get(key,0)+float(line.rsplit(' ',1)[-1])
 except Exception as e:values['metrics_error']=type(e).__name__
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total',
 '--format=csv,noheader,nounits'],text=True).strip()
print(json.dumps({'run_id':run_id,'status':status,'runner_pid':pid if live else None,
 'observed_unix':time.time(),'gpu_utilization_memory_csv':gpu,'metrics':values}))
'''


def sample() -> dict:
    archive = ARCHIVE / RUN_ID
    if (archive / 'FINAL_RECEIPT.json').is_file():
        return {'run_id': RUN_ID, 'status': 'terminal', 'observed_unix': time.time()}
    ready = json.loads((archive / 'INSTANCE_READY.json').read_text())
    if (ready.get('instance_id') != 50192591 or
            ready.get('expected_label') != 'arc-l4-deadline-debug-20260907'):
        raise RuntimeError('Vast instance identity differs from frozen physical run')
    host, port = ready['ssh_host'], int(ready['ssh_port'])
    remote_root = '/workspace/arc2026-runs/' + RUN_ID
    try:
        result = subprocess.run(
            ['ssh', '-i', str(KEY), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
             '-p', str(port), 'root@' + host, 'python3', '-', remote_root, RUN_ID],
            input=REMOTE, text=True, capture_output=True, timeout=22, check=True,
        )
        row = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        row = {'run_id': RUN_ID, 'status': 'observation_error',
               'observed_unix': time.time(), 'error': type(exc).__name__ + ': ' + str(exc)[-300:]}
    control = ROOT / 'eval_out' / RUN_ID
    control.mkdir(parents=True, exist_ok=True)
    history = control / 'RUNTIME_TELEMETRY.jsonl'
    last = json.loads(history.read_text().splitlines()[-1]) if history.exists() else None
    if last and row.get('runner_pid') and row.get('runner_pid') == last.get('runner_pid'):
        dt = row['observed_unix'] - last['observed_unix']
        for key, label in [('vllm:generation_tokens_total', 'interval_generation_tokens_per_second'),
                           ('vllm:prompt_tokens_total', 'interval_prompt_tokens_per_second')]:
            current, previous = row.get('metrics', {}).get(key), last.get('metrics', {}).get(key)
            if dt > 0 and current is not None and previous is not None and current >= previous:
                row[label] = (current - previous) / dt
        row['interval_seconds'] = dt
    with history.open('a') as handle:
        handle.write(json.dumps(row, sort_keys=True) + '\n')
    (control / 'RUNTIME_TELEMETRY.json').write_text(json.dumps(row, indent=2) + '\n')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=float, default=15.0)
    args = parser.parse_args()
    if args.interval < 5:
        parser.error('interval must be at least five seconds')
    while True:
        state = sample()
        print(json.dumps({k: state.get(k) for k in ('status', 'runner_pid', 'observed_unix',
                                                   'interval_generation_tokens_per_second')}), flush=True)
        if not args.watch or state['status'] == 'terminal':
            break
        time.sleep(args.interval)
