#!/usr/bin/env python3
"""Bounded Vast four-L4 serving sweep using archived label-free OpenCode requests.

One cold model start, then equal request batches at c8/c12/c16. Provider stop
has an independent, absolute-time helper. No solver or query scorer is invoked.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from launch_vast_l4_first_candidate_thinking_repair_20260910 import (
    AdapterError, HardStopHelper, RemoteSession, VastClient, atomic_json,
    command, iso, l4_server_command, load_env, start_owned, stop_owned,
    validate_saved_l4_runtime_sources,
)

CAPTURES = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/original/http_capture')
ARCHIVE_BASE = Path('/media/jcole75/8T/arc2026-runs')
INSTANCE_ID = 50192591
EXPECTED_LABEL = 'arc-l4-deadline-debug-20260907'


class PacedVastClient(VastClient):
    """Keep exact-instance requests below Vast's two-per-second threshold."""

    def __init__(self, token: str) -> None:
        super().__init__(token)
        self.next_request = 0.0

    def request(self, method: str = 'GET', payload: dict | None = None) -> dict:
        for attempt in range(6):
            time.sleep(max(0.0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 2.5
            try:
                return super().request(method, payload)
            except AdapterError as exc:
                if 'HTTP 429' not in str(exc) or attempt == 5:
                    raise
                self.next_request = time.monotonic() + 4.0 * (attempt + 1)
        raise AssertionError('unreachable')


def settle_stopped(client: PacedVastClient) -> dict:
    """Cancel even a queued start; require provider desired and actual state."""
    observations = []
    for attempt in range(8):
        client.request('PUT', {'state': 'stopped'})
        time.sleep(4)
        state = client.exact()
        pair = (state.get('actual_status'), state.get('cur_state'))
        observations.append(pair)
        if pair[0] in {'exited', 'stopped', 'offline'} and pair[1] == 'stopped':
            time.sleep(5)
            confirm = client.exact()
            if confirm.get('actual_status') in {'exited', 'stopped', 'offline'} and confirm.get('cur_state') == 'stopped':
                return {'status': 'stopped', 'observations': observations, 'confirmed_utc': iso()}
    raise AdapterError('provider did not settle stopped: '+repr(observations))


def prepare(archive: Path, levels: tuple[int, ...]) -> dict:
    source = sorted(CAPTURES.glob('*/request.body'))[:16]
    if len(source) != 16:
        raise AdapterError('exactly 16 archived request bodies are required')
    payloads = []
    for path in source:
        value = json.loads(path.read_text())
        if value.get('model') != 'qwen38-nvfp4' or not isinstance(value.get('messages'), list):
            raise AdapterError('unexpected model/request schema: ' + str(path))
        if value.get('stream') is not True:
            raise AdapterError('request is not a streaming OpenCode request')
        value['max_tokens'] = 768
        value['seed'] = 20260912
        payloads.append(value)
    archive.mkdir(parents=True, exist_ok=False)
    payload_path = archive / 'requests.json'
    payload_path.write_text(json.dumps(payloads, separators=(',', ':')))
    return {'schema': 'opencode-l4-concurrency-replay-v1',
            'source_capture': str(CAPTURES), 'source_request_paths': [str(p) for p in source],
            'request_count': len(source), 'payload_sha256': hashlib.sha256(payload_path.read_bytes()).hexdigest(),
            'max_tokens_per_request': 768, 'concurrency_levels': list(levels),
            'labels_deployed': False, 'scope': 'serving throughput only; no ARC score'}


REMOTE_BENCH = r'''import concurrent.futures,json,time,urllib.request
from pathlib import Path
base=Path('/workspace/arc2026-runs/l4_concurrency_20260912')
payloads=json.loads((base/'requests.json').read_text())
endpoint='http://127.0.0.1:8042/v1/chat/completions'
def one(pair):
    i,payload=pair
    start=time.monotonic(); usage=None; chunks=0; error=None
    try:
        req=urllib.request.Request(endpoint,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=300) as response:
            for line in response:
                if line.startswith(b'data: ') and line.strip()!=b'data: [DONE]':
                    chunks+=1
                    event=json.loads(line[6:])
                    if event.get('usage'): usage=event['usage']
    except Exception as exc: error=type(exc).__name__+': '+str(exc)[:160]
    return {'index':i,'seconds':round(time.monotonic()-start,3),'usage':usage,'chunks':chunks,'error':error}
results=[]
for concurrency in (8,12,16):
    before=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        records=list(pool.map(one, enumerate(payloads)))
    elapsed=time.monotonic()-before
    out_tokens=sum((r['usage'] or {}).get('completion_tokens',0) for r in records)
    result={'concurrency':concurrency,'elapsed_seconds':round(elapsed,3),
            'completion_tokens':out_tokens,'tokens_per_second':round(out_tokens/elapsed,3),
            'errors':sum(bool(r['error']) for r in records),'records':records}
    results.append(result)
    (base/f'c{concurrency}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)
(base/'RESULTS.json').write_text(json.dumps(results,indent=2))
'''


def run(args: argparse.Namespace) -> None:
    if not args.archive.is_relative_to(ARCHIVE_BASE) or args.archive.exists():
        raise AdapterError('fresh archive must be on the mounted 8T disk')
    if not args.env_file.is_file():
        raise AdapterError('Vast credentials file missing')
    validate_saved_l4_runtime_sources()
    guard = subprocess.run([sys.executable, 'scripts/vast_daily_budget_guard.py',
        '--env-file', str(args.env_file), '--daily-limit', '5',
        '--reserve-dollars', str(args.reserve_dollars), '--timezone', 'America/Chicago',
        '--require-no-active', '--known-instance-id', str(INSTANCE_ID)],
        capture_output=True,text=True,check=False)
    if guard.returncode or not json.loads(guard.stdout).get('allowed'):
        raise AdapterError('daily budget guard rejected one-hour rental: '+guard.stdout[-400:]+guard.stderr[-200:])
    levels=tuple(int(x) for x in args.levels.split(','))
    if sorted(levels)!=[8,12,16]: raise AdapterError('levels must be a permutation of 8,12,16')
    plan=prepare(args.archive,levels)
    atomic_json(args.archive/'PLAN.json',plan)
    (args.archive/'BUDGET.json').write_text(guard.stdout)
    if not args.execute:
        print(json.dumps({'status':'prepared_only','archive':str(args.archive),'plan':plan},indent=2))
        return
    load_env(args.env_file)
    client=PacedVastClient(os.environ.get('VAST_API_KEY',''))
    marker=args.archive/'START_ATTEMPT.json'
    hard_stop=HardStopHelper(time.time()+args.lifecycle_seconds,args.archive/'HARD_STOP.json',args.env_file,marker)
    hard_stop.start()
    remote=None
    try:
        start=start_owned(client,5,time.monotonic()+600,marker,max_compute_rate=args.reserve_dollars*3600/args.lifecycle_seconds)
        atomic_json(args.archive/'START.json',start)
        # Vast may report a docker 22/tcp mapping and a separate SSH proxy port.
        # Probe both instead of trusting the first entry from the port map.
        raw_ports=[start['ssh_port'],start['instance'].get('ssh_port')]
        ports=list(dict.fromkeys(int(p) for p in raw_ports if p))
        remote_base='/workspace/arc2026-runs/'+args.archive.name
        ssh_deadline=time.monotonic()+240
        remote=None
        while time.monotonic()<ssh_deadline and remote is None:
            for port in ports:
                candidate=RemoteSession(start['ssh_host'],port,args.ssh_key,
                    remote_base,args.archive)
                probe=candidate.ssh("printf 'SSH_READY=1\\n'",timeout=10)
                if probe.returncode==0 and 'SSH_READY=1' in probe.output:
                    remote=candidate
                    break
            if remote is None: time.sleep(5)
        if remote is None: raise AdapterError('SSH did not become ready on ports '+repr(ports))
        atomic_json(args.archive/'SSH_READY.json',{'host':remote.host,'port':remote.port,'observed_utc':iso()})
        preflight=remote.preflight(60)
        if preflight.returncode: raise AdapterError('L4 preflight failed: '+preflight.output[-500:])
        made=remote.make_base(30)
        if made.returncode: raise AdapterError('remote base failed: '+made.output[-300:])
        (args.archive/'bench.py').write_text(REMOTE_BENCH.replace(
            '/workspace/arc2026-runs/l4_concurrency_20260912',remote_base).replace(
            'for concurrency in (8,12,16):','for concurrency in '+repr(levels)+':'))
        rsync=command(['rsync','-a','-e',shlex.join(['ssh','-i',str(args.ssh_key),'-p',str(remote.port),'-o','StrictHostKeyChecking=accept-new']),
            str(args.archive/'requests.json'),str(args.archive/'bench.py'),
            'root@'+start['ssh_host']+':'+remote.base+'/'],timeout=90)
        if rsync.returncode: raise AdapterError('benchmark transfer failed: '+rsync.output[-300:])
        server=l4_server_command()
        server[server.index('--max-num-seqs')+1]='16'
        atomic_json(args.archive/'SERVER_COMMAND.json',{'argv':server})
        launch=remote.launch('vllm',server,'vllm_server.log',30)
        if launch.returncode: raise AdapterError('server launch failed: '+launch.output[-300:])
        deadline=time.monotonic()+1200
        while time.monotonic()<deadline:
            is_ready,_=remote.model_ready('qwen38-nvfp4',8042,15)
            if is_ready: break
            state,detail=remote.alive('vllm',15)
            if state=='stopped': raise AdapterError('server stopped: '+detail[-300:])
            time.sleep(10)
        else: raise AdapterError('model readiness timeout')
        atomic_json(args.archive/'READY.json',{'observed_utc':iso()})
        result=remote.ssh('python3 '+shlex.quote(remote.base+'/bench.py'),1800)
        (args.archive/'REMOTE_STDOUT.txt').write_text(result.output)
        if result.returncode: raise AdapterError('remote benchmark failed: '+result.output[-400:])
        pulled=remote.archive(120)
        if pulled.returncode: raise AdapterError('result archive failed: '+pulled.output[-300:])
        atomic_json(args.archive/'TERMINAL.json',{'status':'completed','observed_utc':iso()})
    except Exception as exc:
        atomic_json(args.archive/'ERROR.json',{'type':type(exc).__name__,'message':str(exc),'observed_utc':iso()})
        raise
    finally:
        try:
            if remote: remote.stop_processes(45)
            if marker.exists():
                stopped=settle_stopped(client)
                atomic_json(args.archive/'STOP.json',stopped)
                hard_stop.cancel_after_stopped()
        except Exception as exc:
            atomic_json(args.archive/'STOP_ERROR.json',{'error':str(exc)})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=ARCHIVE_BASE/'opencode_l4_concurrency_replay_20260912')
    parser.add_argument('--env-file',type=Path,default=Path('.env'))
    parser.add_argument('--ssh-key',type=Path,default=Path.home()/'.ssh/vast_ai_ed25519')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--levels',default='8,12,16')
    parser.add_argument('--lifecycle-seconds',type=int,default=3600)
    parser.add_argument('--reserve-dollars',type=float,default=1.6)
    run(parser.parse_args())
