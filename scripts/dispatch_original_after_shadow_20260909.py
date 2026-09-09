"""Dispatch the prepared original control only after the local screen closes.

This gate never starts a local model. The remote frozen runner retains its
own predecessor, manifest, process lock, and empty-GPU checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/media/jcole75/8T/arc2026-runs/opencode_original_current_source_random15_20260909_prepared')
SHADOW = Path('/media/jcole75/8T/arc2026-runs/opencode_task_triage_shadow_queue_20260909_v3')
SSH = ['ssh', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=10', 'ubuntu@192.222.56.189']


def shadow_state(root):
    if not (root / 'TERMINAL').is_file():
        return 'waiting'
    try:
        result = json.loads((root / 'RESULT.json').read_text())
    except (OSError, ValueError):
        return 'unavailable'
    if (root / 'FAILED').exists() or result.get('status') != 'complete':
        return 'failed'
    if not (root / 'COMPLETED').is_file():
        return 'unavailable'
    if result.get('run_id') != 'opencode_task_triage_development15_20260909_shadow_screen_v3':
        return 'unavailable'
    return 'ready'


def publish(name, payload):
    path = ROOT / name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'state': shadow_state(SHADOW), 'dispatch': False}))
        return
    assignment = json.loads((ROOT / 'QUEUE_ASSIGNMENT.json').read_text())
    plan_path = ROOT / 'bundle/PLAN.json'
    while True:
        state = shadow_state(SHADOW)
        publish('GATE_STATUS.json', {'state': state, 'observed_unix': time.time(),
                                    'gpu_started_by_gate': False})
        if state == 'ready':
            break
        if state == 'failed':
            return
        time.sleep(30)
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != assignment['plan_sha256']:
        raise RuntimeError('Original plan changed while waiting')
    plan = json.loads(plan_path.read_text())
    # Transport program as stdin, never interpolate data into shell syntax.
    remote = '''import fcntl,json,os,subprocess
from pathlib import Path
p=json.loads(%r)
root=Path(p['remote_output']);root.mkdir(parents=True,exist_ok=True)
lock=(root/'dispatch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
receipt=root/'LOCAL_GATE_DISPATCH.json'
if receipt.exists():
 print(receipt.read_text());raise SystemExit(0)
bundle=Path(p['remote_bundle'])
subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=bundle,check=True)
argv=[p['python'],'-u',str(bundle/'scripts/run_rlm_vision_pair.py'),'--bundle',str(bundle)]
with (root/'runner.log').open('ab') as log:
 child=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
r={'pid':child.pid,'argv':argv,'run_id':p['run_id'],'state':'runner_dispatched_not_model_ready'}
receipt.write_text(json.dumps(r,indent=2)+'\\n');print(json.dumps(r))
''' % json.dumps(plan)
    result = subprocess.run(SSH + ['python3', '-'], input=remote, text=True,
                            capture_output=True, timeout=30)
    if result.returncode:
        publish('DISPATCH_ERROR.json', {'returncode': result.returncode,
                                       'error': result.stderr, 'retry_requires_receipt_check': True})
        raise RuntimeError('Remote dispatch failed; inspect receipt before retry')
    receipt = json.loads(result.stdout)
    publish('REMOTE_DISPATCH_RECEIPT.json', receipt)
    publish('GATE_STATUS.json', {'state': 'remote_runner_dispatched',
                                'observed_unix': time.time(), 'remote_pid': receipt['pid']})


if __name__ == '__main__':
    main()
