#!/usr/bin/env python3
"""Capture label-free task progress from one owned remote OpenCode run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'

REMOTE_PROGRAM = r'''
import hashlib,json,pathlib,sys,time
root=pathlib.Path(sys.argv[1])
challenge=json.loads((root/'bundle/challenges.json').read_text())
scratch=root/'text/pilot/scratch'
records_path=root/'text/pilot/records.json'
try: records=json.loads(records_path.read_text()).get('records',[])
except (OSError,ValueError): records=[]
seen={task:set() for task in challenge}; invalid=set()
for row in records:
 task=row.get('task_id')
 if task not in challenge: continue
 count=len(challenge[task].get('test',[])); index=row.get('test_index',0 if count==1 else None)
 if type(index) is not int or not 0<=index<count: invalid.add(task)
 else: seen[task].add(index)
complete={task for task,indices in seen.items() if task not in invalid and indices==set(range(len(challenge[task].get('test',[]))))}
rows=[]; hashes={}
for task in challenge:
 directory=scratch/('scratch_'+task); solver=directory/'solver.py'
 try:
  raw=solver.read_bytes(); digest=hashlib.sha256(raw).hexdigest(); size=len(raw); modified=solver.stat().st_mtime
  hashes[digest]=hashes.get(digest,0)+1
 except OSError: digest=None; size=None; modified=None
 events=[]
 if directory.is_dir():
  for path in sorted(directory.rglob('*.events.jsonl')):
   try:
    lines=sum(1 for line in path.open(errors='replace') if line.strip())
    events.append({'path':str(path.relative_to(directory)),'nonblank_lines':lines,'bytes':path.stat().st_size,'modified_unix':path.stat().st_mtime})
   except OSError: pass
  try: admitted=min(path.stat().st_mtime for path in directory.iterdir())
  except (OSError,ValueError): admitted=None
 else: admitted=None
 storage=[]
 for relative in ('.local/share/opencode/opencode.db', '.local/share/opencode/opencode.db-wal',
                  '.local/share/opencode/opencode.db-shm', '.sandbox/opencode.raw.stdout'):
  path=directory/relative
  try: storage.append({'path':relative,'bytes':path.stat().st_size,'modified_unix':path.stat().st_mtime})
  except OSError: pass
 rows.append({'task_id':task,'scratch_present':directory.is_dir(),'admitted_unix_approx':admitted,
              'solver_sha256':digest,'solver_bytes':size,'solver_modified_unix':modified,
              'solver_done_present':(directory/'solver_done.json').is_file(),
              'record_complete':task in complete,'event_files':events,
              'event_nonblank_lines':sum(e['nonblank_lines'] for e in events),
              'storage_files':storage,'storage_bytes':sum(x['bytes'] for x in storage)})
mode=max(hashes,key=hashes.get) if hashes else None
print(json.dumps({'schema':'opencode-label-free-live-progress-snapshot-v1','remote_root':str(root),
 'observed_unix':time.time(),'task_count':len(challenge),'query_count':sum(len(x.get('test',[])) for x in challenge.values()),
 'admitted_tasks':sum(r['scratch_present'] for r in rows),'complete_tasks':len(complete),
 'modal_solver_sha256':mode,'modal_solver_count':hashes.get(mode,0) if mode else 0,
 'nonmodal_solver_tasks':sum(r['solver_sha256'] not in (None,mode) for r in rows),
 'rows':rows,'query_labels_read':False,'host_scores_read':False,'query_outputs_included':False},sort_keys=True))
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', args.run_id):
        raise ValueError('unsafe run id')
    remote = f'{REMOTE_ROOT}/{args.run_id}'
    raw = subprocess.check_output([
        'ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST,
        'python3', '-', remote,
    ], input=REMOTE_PROGRAM, text=True, timeout=60)
    snapshot = json.loads(raw)
    if snapshot.get('query_labels_read') is not False or snapshot.get('host_scores_read') is not False:
        raise ValueError('label-free contract failed')
    snapshot['run_id'] = args.run_id
    snapshot['capture_implementation_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    snapshot['host_received_unix'] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
