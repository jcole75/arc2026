#!/bin/bash
# Launch one ARC-2 code-agent experiment from queue.json, fully detached, so the cycle agent can
# return at once and check on it next cycle. Usage: exp_run.sh <experiment id>
# Writes results/<id>.jsonl (the eval's per-input lines), results/<id>.log, results/<id>.pid.
set -u
A="$(cd "$(dirname "$0")" && pwd)"
ID="${1:?experiment id}"
ARGS=$(/usr/bin/python3 -c "import json,sys;q=json.load(open('$A/queue.json'));print(next(e['args'] for e in q['experiments'] if e['id']=='$ID'))") || { echo "no such experiment"; exit 2; }
if [ -f "$A/results/$ID.pid" ] && kill -0 "$(cat "$A/results/$ID.pid")" 2>/dev/null; then echo "already running"; exit 0; fi
/usr/bin/python3 -c "
import os,sys
if os.fork(): sys.exit(0)
os.setsid()
if os.fork(): os._exit(0)
fd=os.open('$A/results/$ID.log', os.O_WRONLY|os.O_CREAT|os.O_APPEND, 0o644)
os.dup2(fd,1); os.dup2(fd,2)
open('$A/results/$ID.pid','w').write(str(os.getpid()))
os.execv('/usr/bin/python3', ['/usr/bin/python3', '$A/../codeagent/codeagent_eval.py'] + '''$ARGS'''.split() + ['--out', '$A/results/$ID.jsonl'])
" </dev/null >/dev/null 2>&1
sleep 2
echo "started $ID (pid $(cat "$A/results/$ID.pid" 2>/dev/null))"
