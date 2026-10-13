#!/usr/bin/env python3
"""Credential-free C14 remote sequence. No solutions or scored artifacts enter.

The server argv is frozen directly from the notebook, with no instrumentation.
The independent local budget guard owns rental destruction; this controller owns
only its server/client process groups. Metrics are sampled every five minutes.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

from task_c10_remote_20261012 import parse_metrics, terminate

ROOT = Path('/root/task_c10')
PORT = 8042
MODEL = 'qwen38-l4-tp4-context262144-v2'
STOP = False
FATAL = re.compile(r'CUDA error|CUDA out of memory|illegal memory access|device-side assert|NCCL.*(?:error|unhandled)|ncclSystemError|EngineDeadError|Engine core.*(?:died|failed)|GPU has fallen off|Xid\s*\(', re.I)
ALERT = re.compile(r'ERROR|Traceback|preempt|restart|acceptance.*0\.0%', re.I)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def http(path, timeout=10):
    with urllib.request.urlopen(f'http://127.0.0.1:{PORT}{path}', timeout=timeout) as r:
        return r.read()


def env():
    result = dict(os.environ)
    for key in list(result):
        if any(x in key.upper() for x in ('TOKEN', 'API_KEY', 'KAGGLE', 'CREDENTIAL')):
            result.pop(key, None)
    result.pop('VLLM_FORCE_ATTN_BACKEND', None)
    result.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_OFFLINE='1',
                  HF_HUB_DISABLE_TELEMETRY='1', TRANSFORMERS_OFFLINE='1',
                  HF_HOME=str(ROOT/'cache'), PYTHONNOUSERSITE='1',
                  PYTHONSAFEPATH='1', PYTHONUNBUFFERED='1')
    return result


def rows(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except ValueError:
            pass
    return result


def metadata(directory):
    result = {}
    for p in sorted(directory.glob('pass_*/records.jsonl')):
        records = rows(p)
        result[p.parent.name] = {
            'records': len(records), 'first_answers': sum(r.get('attempt')==1 and not r.get('skipped') for r in records),
            'parsed_first_answers': sum(r.get('attempt')==1 and r.get('parsed') is True for r in records),
            'parse_failures': sum(not r.get('parsed') and not r.get('skipped') and not r.get('error') for r in records),
            'errors': sum(bool(r.get('error')) for r in records),
            'finishes': dict(Counter(str(r.get('finish')) for r in records)),
            'completion_tokens': sum((r.get('usage') or {}).get('completion_tokens',0) or 0 for r in records),
            'max_total_context': max(((r.get('usage') or {}).get('prompt_tokens',0)+(r.get('usage') or {}).get('completion_tokens',0) for r in records), default=0)}
    return result


def sample(directory, start, previous):
    now = time.time()
    try:
        raw = http('/metrics').decode()
        rawdir = directory/'raw_metrics'; rawdir.mkdir(exist_ok=True)
        (rawdir/f'{int(now*1000)}.prom').write_text(raw)
        row = {'unix': now, 'elapsed_seconds': now-start, **parse_metrics(raw)}
        if previous and 'counters_and_counts' in previous:
            a,b = previous['counters_and_counts'],row['counters_and_counts']
            seconds = now-previous['unix']
            delta = {k:b.get(k,0)-a.get(k,0) for k in set(a)|set(b)
                     if k.endswith('_total')}
            draft = delta.get('vllm:spec_decode_num_draft_tokens_total',0)
            accepted = delta.get('vllm:spec_decode_num_accepted_tokens_total',0)
            row['interval'] = {'seconds':seconds, 'generated_tok_s':delta.get('vllm:generation_tokens_total',0)/seconds,
                'acceptance':accepted/draft if draft>0 else None,
                'zero_acceptance_active':draft>0 and accepted==0,
                'counter_resets':[k for k,v in delta.items() if v<0],
                'deltas':delta}
        row['outputs'] = metadata(directory)
    except Exception as exc:
        row = {'unix':now, 'elapsed_seconds':now-start, 'error':type(exc).__name__}
    with (directory/'metrics.jsonl').open('a') as f:
        f.write(json.dumps(row, sort_keys=True)+'\n')
    save(directory/'latest_metrics.json',row)
    return row


def command(cfg, seed, directory, remaining):
    settings = cfg['settings']
    return [sys.executable,'-u',str(ROOT/'direct_arm.py'),
            '--challenges',str(ROOT/'challenges.json'),'--out',str(directory),
            '--base-url',f'http://127.0.0.1:{PORT}','--model',MODEL,
            '--effort','xhigh','--max-tokens','102400','--chain-max-tokens','102400',
            '--attempts','1','--concurrency','24','--template',str(ROOT/'arcprize_system_prompt.txt'),
            '--chain-tests','--context-tokens','262144','--task-order','prompt_tokens',
            '--prompt-tokenizer',str(ROOT/'model/tokenizer.json'),'--seed-base',str(seed),
            '--stream-tokens-per-second','0','--deadline-seconds',str(remaining),
            '--hard-deadline-seconds',str(remaining),'--save-traces',
            *(['--second-guess'] if settings['direct_second_guess'] else [])]


def diagnostics(directory):
    argv = ['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm','--format=csv,noheader']
    result = subprocess.run(argv,capture_output=True,text=True,timeout=20)
    save(directory/'gpu_terminal.json',{'argv':argv,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    result = subprocess.run(['dmesg','--level=err,warn'],capture_output=True,text=True,timeout=15)
    save(directory/'kernel_terminal.json',{'returncode':result.returncode,'stdout':result.stdout[-16000:],'stderr':result.stderr[-1000:]})


def run(cfg, lease):
    directory = ROOT/'runs'/cfg['name']; directory.mkdir(parents=True,exist_ok=False)
    status = {'name':cfg['name'],'status':'starting','controller_pid':os.getpid(),
              'started_unix':time.time(),'passes':[],'alerts':[],'fatal_events':[]}
    save(directory/'status.json',status)
    save(directory/'config.json',cfg)
    argv = list(cfg['server_argv']); argv[0] = sys.executable
    environment = env()
    save(directory/'server_command.json',{'argv':argv,'source':'candidate notebook AST',
            'environment':{k:v for k,v in environment.items() if k.startswith(('HF_','TRANSFORMERS_','VLLM_','PYTHON'))},
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             (ROOT/'direct_arm.py',ROOT/'arcprize_system_prompt.txt',ROOT/'challenges.json')}})
    server = workload = None
    previous = None
    log_offset = 0
    def check_log():
        nonlocal log_offset
        path = directory/'server.log'
        if not path.exists():return
        with path.open() as f:
            f.seek(log_offset)
            lines = f.read().splitlines(); log_offset=f.tell()
        for line in lines:
            if ALERT.search(line):
                event={'unix':time.time(),'line':line[:2000]}
                with (directory/'log_alerts.jsonl').open('a') as stream:
                    stream.write(json.dumps(event)+'\n')
                status['alerts'].append(event)
                del status['alerts'][:-30]
            if FATAL.search(line):
                status['fatal_events'].append({'unix':time.time(),'line':line[:2000]})
    try:
        with (directory/'server.log').open('w') as log:
            server = subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env=environment,start_new_session=True)
        status['server_pid']=server.pid;save(directory/'status.json',status)
        until=min(time.time()+900,lease['remote_stop_by_unix'])
        while time.time()<until and not STOP:
            if server.poll() is not None:
                raise RuntimeError(f'server exited during startup ({server.returncode})')
            try:
                http('/health',timeout=3)
                break
            except Exception:
                time.sleep(5)
        else:
            raise TimeoutError('startup exceeds 900 seconds or remaining lease')
        models=json.loads(http('/v1/models'))
        if [x.get('id') for x in models.get('data',[])]!=[MODEL]:
            raise RuntimeError('unexpected served model identity')
        save(directory/'models.json',models)
        start=time.time();end=min(start+cfg['seconds'],lease['remote_stop_by_unix'])
        status.update(status='running',ready_unix=start,generation_deadline_unix=end)
        previous=sample(directory,start,None)
        sample_by=time.time()+300
        consecutive_zero=metric_errors=0
        for seed in cfg['seeds']:
            if time.time()>=end or STOP:break
            passdir=directory/f'pass_{seed}';passdir.mkdir()
            remaining=max(1,int(end-time.time()))
            workargv=command(cfg,seed,passdir,remaining)
            phase={'seed_base':seed,'argv':workargv,'started_unix':time.time(),'status':'running'}
            save(passdir/'workload_command.json',phase)
            with (passdir/'direct.log').open('w') as log:
                workload=subprocess.Popen(workargv,stdout=log,stderr=subprocess.STDOUT,env=environment,start_new_session=True)
            phase['pid']=workload.pid;status['active_seed']=seed
            status['workload_pid']=workload.pid;save(directory/'status.json',status)
            while time.time()<end and not STOP:
                if server.poll() is not None:
                    raise RuntimeError(f'server exited during generation ({server.returncode})')
                check_log()
                if status['fatal_events']:
                    raise RuntimeError('fatal CUDA/NCCL/engine signature; see log_alerts')
                if time.time()>=sample_by:
                    current=sample(directory,start,previous)
                    metric_errors=metric_errors+1 if 'error' in current else 0
                    interval=current.get('interval',{})
                    consecutive_zero=consecutive_zero+1 if interval.get('zero_acceptance_active') else 0
                    if interval.get('counter_resets'):
                        raise RuntimeError('metrics counter reset on uninterrupted server')
                    if consecutive_zero>=2:
                        raise RuntimeError('active MTP zero acceptance for two successive five-minute intervals')
                    if metric_errors>=3:
                        raise RuntimeError('metrics endpoint failed for three samples')
                    if 'error' not in current:previous=current
                    sample_by=time.time()+300
                    status['outputs']=metadata(directory);save(directory/'status.json',status)
                if workload.poll() is not None:break
                time.sleep(min(5,max(0,end-time.time())))
            bounded=workload.poll() is None
            if bounded:terminate(workload)
            phase.update(status='clock_stopped' if bounded else 'finished',returncode=workload.returncode,
                         finished_unix=time.time(),metadata=metadata(directory).get(passdir.name,{}))
            save(passdir/'pass_receipt.json',phase);status['passes'].append(phase)
            workload=None
            previous=sample(directory,start,previous)
            if phase['metadata'].get('errors'):
                raise RuntimeError('direct-arm request errors; see pass records')
            if not bounded and phase['returncode']!=0:
                raise RuntimeError(f'direct-arm exited ({phase["returncode"]})')
            if not bounded and phase['metadata'].get('first_answers')!=172:
                raise RuntimeError('client finished without 172 first-answer records')
            if bounded:break
        check_log()
        if status['fatal_events']:raise RuntimeError('fatal signature at phase end')
        previous=sample(directory,start,previous)
        status.update(status='completed_both_passes' if len(status['passes'])==len(cfg['seeds']) and all(x['status']=='finished' for x in status['passes']) else 'completed_bounded_window',
                      finished_unix=time.time(),generation_seconds=time.time()-start,
                      outputs=metadata(directory))
        if STOP:status['status']='externally_stopped'
    except BaseException as exc:
        status.update(status='failed',error=f'{type(exc).__name__}: {exc}',finished_unix=time.time(),outputs=metadata(directory))
        if 'ready_unix' in status:
            status['generation_seconds']=time.time()-status['ready_unix']
            try:sample(directory,status['ready_unix'],previous)
            except Exception:pass
    finally:
        if workload is not None:
            terminate(workload)
            status['unfinished_client_returncode']=workload.returncode
        terminate(server)
        status['server_returncode']=server.returncode if server else None
        status['server_stopped_unix']=time.time()
        check_log()
        try:diagnostics(directory)
        except Exception as exc:status['diagnostic_error']=type(exc).__name__
        save(directory/'status.json',status)
    return status


def sequence():
    lease=json.loads((ROOT/'lease.json').read_text())
    receipt={'status':'running','started_unix':time.time(),'arms':[]}
    save(ROOT/'C14_SEQUENCE.json',receipt)
    try:
        for name in ('A_flashinfer','B_triton_fp8'):
            if STOP or time.time()>=lease['remote_stop_by_unix']:
                receipt['skip_reason']='remote lease deadline';break
            cfg=json.loads((ROOT/f'{name}.json').read_text())
            result=run(cfg,lease);receipt['arms'].append(result)
            save(ROOT/'C14_SEQUENCE.json',receipt)
            if result['status'] in ('failed','externally_stopped'):
                receipt['skip_reason']=f'{name} failed; skip remaining arms for diagnosis';break
        receipt['status']='finished'
    except BaseException as exc:
        receipt.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        receipt['finished_unix']=time.time()
        save(ROOT/'C14_SEQUENCE.json',receipt)
        archive()


def archive():
    selected=[p.name for p in ROOT.iterdir() if p.name in
              ('runs','C14_SEQUENCE.json','lease.json','download_receipt.json','download.log','runtime.json',
               'input_manifest.json','notebook_settings.json','auto_notebook_settings.json','A_flashinfer.json',
               'B_triton_fp8.json','direct_arm.py','arcprize_system_prompt.txt','challenges.json',
               'task_c14_remote_20261013.py','task_c10_remote_20261012.py','controller.log')]
    tmp=ROOT/'c14_snapshot.tmp.tgz';dst=ROOT/'c14_snapshot.tgz'
    packed=subprocess.run(['tar','-I','gzip -1','-cf',str(tmp),'-C',str(ROOT),*selected],capture_output=True,text=True,timeout=240)
    if packed.returncode not in (0,1):
        raise RuntimeError(f'archive failed: {packed.stderr[-1000:]}')
    tmp.replace(dst)
    receipt={'unix':time.time(),'bytes':dst.stat().st_size,'sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),
             'tar_returncode':packed.returncode,'tar_stderr':packed.stderr[-2000:],
             'members_root':selected,'terminal':json.loads((ROOT/'C14_SEQUENCE.json').read_text()).get('status') in ('finished','failed')}
    save(ROOT/'c14_snapshot_receipt.json',receipt)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('run','archive'))
    args=p.parse_args()
    def stop(sig,frame):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    if args.action=='run':sequence()
    else:print(json.dumps(archive(),indent=2))


if __name__=='__main__':main()
