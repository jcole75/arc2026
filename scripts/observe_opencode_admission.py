#!/usr/bin/env python3
"""Read-only, label-free GH200 task-admission observer for a frozen run.

Workspace README mtime is the start proxy: the solver creates it inside the
worker after executor admission. Completion is first observed in records.json,
so its timestamp has at most one poll interval of observer delay.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
REMOTE_PROBE = r'''
import json, pathlib, sys, time
root=pathlib.Path(sys.argv[1]); arm=sys.argv[2]; ids=set(json.loads(sys.stdin.read()))
if arm not in ('text','original'): raise SystemExit('Unexpected arm')
base=root/arm/'pilot'; scratch=base/'scratch'
starts={}
for p in scratch.glob('scratch_*/README.md'):
    task_id=p.parent.name.removeprefix('scratch_')
    if task_id in ids:
        starts[task_id]=p.stat().st_mtime_ns/1e9
records=base/'records.json'
done={}
if records.is_file():
    payload=json.loads(records.read_text())
    for row in payload.get('records',[]):
        task_id=str(row.get('task_id',''))
        if task_id in ids: done[task_id]=True
print(json.dumps({'observed_unix':time.time(),'starts':starts,'completed_ids':sorted(done),
                  'terminal':(root/'TERMINAL').is_file()},sort_keys=True))
'''


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--remote-root', required=True)
    parser.add_argument('--arm', choices=('text', 'original'), default='text')
    parser.add_argument('--interval', type=float, default=15.0)
    args = parser.parse_args()
    if not args.remote_root.startswith('/lambda/nfs/east-3/arc2026-drm/runs/'):
        raise SystemExit('Unexpected remote run root')
    plan = json.loads((args.control / 'PLAN.json').read_text())
    ids = [str(x) for x in plan['task_ids']]
    if len(ids) != 30 or len(set(ids)) != 30:
        raise SystemExit('Expected frozen 30-task panel')
    out = args.control / 'live_score' / 'ADMISSION_STATE.json'
    state = {'run_id': plan['run_id'], 'task_order': ids, 'concurrency': plan['concurrency'],
             'arm': args.arm,
             'worker_start_proxy': 'scratch README mtime after executor admission',
             'completion_time_basis': 'first observer sighting of task records; <= interval delay',
             'poll_interval_seconds': args.interval, 'starts': {}, 'completed_first_seen': {},
             'observations': [], 'terminal': False}
    while True:
        command = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                   HOST, 'python3 -c ' + shlex.quote(REMOTE_PROBE) + ' ' +
                   shlex.quote(args.remote_root) + ' ' + shlex.quote(args.arm)]
        probe = subprocess.run(command, input=json.dumps(ids), text=True,
                               capture_output=True, timeout=30)
        if probe.returncode == 0:
            data = json.loads(probe.stdout)
            state['starts'].update(data['starts'])
            for task_id in data['completed_ids']:
                state['completed_first_seen'].setdefault(task_id, data['observed_unix'])
            admitted = len(state['starts'])
            complete = len(state['completed_first_seen'])
            state['observations'].append({'observed_unix': data['observed_unix'],
                                          'admitted': admitted, 'completed': complete,
                                          'active': max(0, admitted - complete),
                                          'queued': len(ids) - admitted})
            state['observed_unix'] = data['observed_unix']
            state['terminal'] = bool(data['terminal'])
            atomic_json(out, state)
            if state['terminal']:
                break
        else:
            state['last_probe_error'] = probe.stderr[-500:]
            atomic_json(out, state)
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
