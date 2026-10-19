#!/usr/bin/env python3
"""Matched fresh NVFP4 base/checkpoint evaluation on all frozen development32.

Sequential arms each receive c15 and a one-hour rolling task queue. Gold stays
host-side, missing outputs score zero, and scores are published progressively.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from rlvr_core import DATA, SETUP, PYTHON, digest, read_json, valid_grid, write_json, validate_development
from rlvr_harness_contract import validate_scheduler_contract
from rlvr_integrity import audit_capture_tools, completed_coverage
from run_rlvr_harness_continuation_20260920 import environment, episode_command, gpu_idle, stop_owned

MODEL = Path('/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4')
IMAGE = 'sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d'


def score_submission(panel, gold, submission):
    if set(submission) - set(panel):
        raise ValueError('submission contains foreign tasks')
    rows = []
    for task_id, task in panel.items():
        answers = submission.get(task_id, [])
        if not isinstance(answers, list) or len(answers) > len(task['test']):
            raise ValueError('invalid prediction cardinality')
        if len(gold[task_id]) != len(task['test']):
            raise ValueError('gold/challenge cardinality mismatch')
        for index, target in enumerate(gold[task_id]):
            answer = answers[index] if index < len(answers) else {}
            if not isinstance(answer, dict):
                raise ValueError('invalid prediction row')
            hit1 = valid_grid(answer.get('attempt_1')) and answer['attempt_1'] == target
            hit2 = hit1 or (valid_grid(answer.get('attempt_2')) and answer['attempt_2'] == target)
            rows.append({'task_id': task_id, 'test_index': index, 'top1': bool(hit1), 'top2': bool(hit2)})
    return {'correct_top1': sum(r['top1'] for r in rows),
            'correct_top2': sum(r['top2'] for r in rows), 'total_outputs': len(rows),
            'task_count': len(panel), 'rows': rows, 'observed_unix': time.time(),
            'score_basis': 'exact correct outputs / all frozen panel outputs; missing outputs are wrong'}


def set_arg(command, name, value):
    if name in command:
        index = command.index(name)
        command[index + 1] = str(value)
    else:
        command.extend([name, str(value)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--seed', type=int, default=2026092201)
    parser.add_argument('--arm-order', choices=('base-first', 'trained-first'), default='base-first')
    parser.add_argument('--rescue-policy', choices=('thinking', 'historical-first-candidate'),
                        default='thinking', help='Explicit evaluation-only rescue workflow ablation.')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    source, rlvr = args.bundle/'harness', args.bundle/'rlvr'
    validate_scheduler_contract(source)
    # Fail before reserving the GPU if a frozen bundle contains the older
    # capture proxy, which cannot route the trained LoRA model ID.
    proxy_help = subprocess.run(
        [str(PYTHON), str(rlvr/'capture_openai_http_traffic.py'), '--help'],
        capture_output=True, text=True, check=True,
    ).stdout
    if '--client-model-id' not in proxy_help or '--upstream-model-id' not in proxy_help:
        raise RuntimeError('evaluation bundle proxy lacks model-routing flags')
    # The dataset version and source composition are part of run identity.
    manifest, panel, gold = validate_development(DATA)
    # Fixed observable order: multiple-query tasks first, then task ID.
    panel = dict(sorted(panel.items(), key=lambda item: (-len(item[1]['test']), item[0])))
    write_json(args.output/'challenges.json', panel)
    write_json(args.output/'empty.json', {})
    arms = ['base', 'trained'] if args.arm_order == 'base-first' else ['trained', 'base']
    plan = {'panel': manifest.get('development_title', 'Mixed sanity dev32'),
            'dataset_path': str(DATA), 'evaluation_is_holdout30': bool(manifest.get('development_is_reserved_holdout')), 'panel_composition': manifest['splits']['development'],
            'source_by_task': {k: manifest.get('source_by_task', {}).get(k, 'unknown') for k in panel}, 'task_order': list(panel),
            'query_count': sum(len(t['test']) for t in panel.values()),
            'model': str(MODEL), 'adapter': str(args.adapter),
            'adapter_sha256': digest(args.adapter/'adapter_model.safetensors'),
            'dataset_sha256': digest(DATA/'MANIFEST.json'),
            'challenges_sha256': digest(args.output/'challenges.json'),
            'arms': arms, 'concurrency_per_arm': 15,
            'arms_sequential': True, 'arm_budget_seconds': args.seconds,
            'per_task_time_cap': args.seconds,
            'per_task_cap_note': 'equal to the whole-arm deadline, so it cannot shorten a task within this run',
            'context_tokens': 65536,
            'rescue_policy': args.rescue_policy,
            'rescue_thinking': args.rescue_policy == 'thinking',
            'first_candidate_thinking_repair': args.rescue_policy == 'historical-first-candidate',
            'seed': args.seed,
            'prefix_cache': 'reset before each arm; failure prevents the arm from starting',
            'promotion': 'host review required; no automatic holdout consumption or promotion'}
    write_json(args.output/'PLAN.json', plan)
    lock = (SETUP/'gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not gpu_idle():
        raise RuntimeError('unowned GPU workload; refusing to interfere')
    name = 'arc-rlvr-dev32-'+str(os.getpid())
    proxy = runner = None
    started = time.time()
    results = {}
    try:
        write_json(args.output/'STATUS.json', {'phase':'starting_server','started_unix':started})
        command = ['sudo','docker','run','-d','--name',name,'--gpus','all','--ipc=host','--network','host',
            '-e','VLLM_SERVER_DEV_MODE=1',
            '-v','/var/cache/arc-qwen38-vllm:/root/.cache/vllm',
            '-v',str(MODEL)+':/models/base:ro','-v',str(args.adapter)+':/models/adapter:ro',
            IMAGE,'--model','/models/base','--host','127.0.0.1','--port','18081',
            '--served-model-name','qwen38-nvfp4','--max-model-len','262144',
            '--quantization','compressed-tensors','--kv-cache-memory-bytes','42949672960',
            '--enable-prefix-caching','--max-num-batched-tokens','32768','--max-num-seqs','15',
            '--speculative-config','{"method":"mtp","num_speculative_tokens":2}',
            '--enable-lora','--max-lora-rank','32','--max-loras','1',
            '--lora-modules','trained=/models/adapter','--enable-auto-tool-choice',
            '--tool-call-parser','qwen3_coder','--reasoning-parser','qwen3']
        write_json(args.output/'SERVER_COMMAND.json', command)
        subprocess.run(command,check=True,stdout=(args.output/'container_id').open('w'))
        deadline=time.monotonic()+900
        while True:
            state=subprocess.check_output(['sudo','docker','inspect','-f','{{.State.Running}}',name],text=True).strip()
            if state != 'true': raise RuntimeError('evaluation server exited during startup')
            try:
                with urllib.request.urlopen('http://127.0.0.1:18081/v1/models',timeout=2) as response:
                    read=response.read()
                (args.output/'MODELS.json').write_bytes(read)
                break
            except OSError:
                if time.monotonic()>deadline: raise TimeoutError('server readiness watchdog')
                time.sleep(2)
        startup=time.time()-started
        for arm in arms:
            folder=args.output/arm; folder.mkdir()
            # Prior-arm cached prompts must not give the second arm free prefill.
            request=urllib.request.Request('http://127.0.0.1:18081/reset_prefix_cache?reset_running_requests=true',
                                           data=b'', method='POST')
            with urllib.request.urlopen(request, timeout=30) as response:
                write_json(folder/'CACHE_RESET.json', {'status':response.status,
                           'body':response.read().decode(), 'observed_unix':time.time()})
            env=environment(source,args.seed)
            cmd=[str(PYTHON),str(rlvr/'capture_openai_http_traffic.py'),
                '--listen-host','127.0.0.1','--listen-port','18420','--upstream-host','127.0.0.1',
                '--upstream-port','18081','--capture-root',str(folder/'capture'),'--include-usage',
                '--client-model-id','qwen38-nvfp4','--upstream-model-id',('qwen38-nvfp4' if arm=='base' else 'trained')]
            with (folder/'proxy.log').open('w') as log:
                proxy=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            # Use the same solver policy as training, with a rolling c15 queue.
            cmd=episode_command(folder,'',source,18420,args.seconds)
            cmd[2]=str(rlvr/'rlvr_harness_native_entry.py')
            if '--no-write-rescue-disable-thinking' in cmd:
                raise RuntimeError('inherited rescue policy changed; reconcile before evaluation')
            if args.rescue_policy == 'historical-first-candidate':
                # Historical policy: commit without thinking, capture and check
                # the first candidate, then restore thinking for failed fits.
                cmd.append('--no-write-rescue-disable-thinking')
            # The harness accepts --no-task-timeout only with a zero global
            # deadline. Set the per-task allowance to the entire arm budget;
            # the rolling queue's global deadline binds first.
            cmd.remove('--no-task-timeout')
            for key,value in [('--concurrency',15),('--deadline-seconds',args.seconds),
                ('--final-buffer-seconds',60),('--challenges',args.output/'challenges.json'),
                ('--nvarc-submission',args.output/'empty.json')]: set_arg(cmd,key,value)
            write_json(folder/'COMMAND.json',cmd)
            # Confirm proxy startup instead of relying on a fixed sleep.
            for _ in range(30):
                if proxy.poll() is not None: raise RuntimeError('evaluation proxy failed')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:18420/v1/models',timeout=2) as response:response.read()
                    break
                except OSError:time.sleep(1)
            else:raise TimeoutError('proxy readiness')
            arm_started=time.time()
            with (folder/'runner.log').open('w') as log:
                runner=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            while runner.poll() is None:
                submission=read_json(folder/'submission.json') if (folder/'submission.json').exists() else {}
                score=score_submission(panel,gold,submission)
                record_path=folder/'records.json'
                score.update(completed_coverage(panel,read_json(record_path).get('records',[]) if record_path.exists() else []))
                write_json(folder/'TOOL_INTEGRITY.json',audit_capture_tools(folder/'capture'))
                write_json(folder/'SCORE.json',score)
                write_json(args.output/'STATUS.json',{'phase':'evaluating','arm':arm,
                    'elapsed_seconds':time.time()-arm_started,'score':score})
                if time.time()-arm_started>args.seconds+300:
                    raise TimeoutError('runner exceeded its whole-run finalization allowance')
                time.sleep(15)
            if runner.returncode:raise RuntimeError(f'{arm} exited {runner.returncode}')
            runner=None
            score=score_submission(panel,gold,read_json(folder/'submission.json'))
            score.update(completed_coverage(panel,read_json(folder/'records.json')['records']))
            write_json(folder/'TOOL_INTEGRITY.json',audit_capture_tools(folder/'capture'))
            charged=startup+time.time()-arm_started
            score.update(charged_seconds=charged, correct_outputs_per_hour=score['correct_top2']*3600/charged)
            usage=[]
            for path in (folder/'capture').glob('*/usage.json'):
                receipt=read_json(path)
                if receipt.get('usage_observed') and isinstance(receipt.get('usage'),dict):
                    usage.append(receipt['usage'])
            score['tokens']={key:sum(row.get(key,0) or 0 for row in usage)
                             for key in ('prompt_tokens','completion_tokens','total_tokens')}
            score['tokens']['request_count']=len(usage)
            write_json(folder/'SCORE.json',score)
            results[arm]=score
            stop_owned(proxy);proxy=None
        write_json(args.output/'RESULT.json',{'status':'complete','plan':plan,'arms':results,
            'total_gpu_wall_seconds':time.time()-started, 'promotion_claimed':False})
        write_json(args.output/'STATUS.json',{'phase':'completed','observed_unix':time.time()})
    except BaseException as error:
        write_json(args.output/'STATUS.json',{'phase':'failed','error':repr(error),'observed_unix':time.time()})
        raise
    finally:
        stop_owned(runner);stop_owned(proxy)
        with (args.output/'server.log').open('w') as log:
            subprocess.run(['sudo','docker','logs',name],stdout=log,stderr=subprocess.STDOUT)
        subprocess.run(['sudo','docker','rm','-f',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        write_json(args.output/'TERMINAL',{'finished_unix':time.time(),'complete':(args.output/'RESULT.json').exists()})
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
