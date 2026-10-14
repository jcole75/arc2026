#!/usr/bin/env python3
"""Register/revoke only C19c's new Vast public key; never handle private keys."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

from task_c10_vast_20261012 import save, stamp

HOST = "ubuntu@192.222.56.189"
MODEL_DIR = "/home/ubuntu/arc3-agent-research-20260925/models/flash-next-nvfp4-e1b0da67618c"
MARKER = "c19c-vast-temp"
REMOTE = r'''
import fcntl, hashlib, json, pathlib, sys
data=json.load(sys.stdin)
p=pathlib.Path('/home/ubuntu/.ssh/authorized_keys')
with p.open('r+') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    before=f.read()
    lines=before.splitlines(keepends=True)
    matches=[line for line in lines if line.rstrip().endswith(' c19c-vast-temp')]
    preserved=''.join(line for line in lines if not line.rstrip().endswith(' c19c-vast-temp'))
    if data['action']=='register':
        if matches: raise RuntimeError('temporary marker already exists; do not overwrite')
        after=before+('' if not before or before.endswith('\n') else '\n')+data['line']+'\n'
    elif data['action']=='remove':
        if matches and any(line.strip()!=data['line'] for line in matches):
            raise RuntimeError('marker identity differs from this task public-key intent')
        after=preserved
    else: after=before
    if after!=before:
        f.seek(0);f.write(after);f.truncate();f.flush()
    count=sum(line.rstrip().endswith(' c19c-vast-temp') for line in after.splitlines())
    print(json.dumps(dict(marker_lines=count,changed=after!=before,
        preserved_sha256=hashlib.sha256(preserved.encode()).hexdigest())))
'''


def public_line(text):
    if not re.fullmatch(r"ssh-ed25519 [A-Za-z0-9+/]+={0,2} c19c-vast-temp\s*", text):
        raise RuntimeError("expected a newly generated Ed25519 public key with the exact task comment")
    return f'restrict,command="/usr/bin/rrsync -ro {MODEL_DIR}" ' + text.strip()


def operate(state, action, public_key=None):
    intent = state / "gh200_key_intent.json"
    if action == "register":
        if not public_key or public_key.suffix != ".pub":
            raise RuntimeError("register takes only an explicitly named .pub file")
        line = public_line(public_key.read_text())
        # Durable intent before the append makes an interrupted registration removable.
        save(intent, dict(at_utc=stamp(), line=line, public_key=str(public_key)))
    elif intent.exists():
        line = json.loads(intent.read_text())["line"]
    else:
        line = ""
        if action == "remove":
            action = "status"
    argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ForwardAgent=no",
            HOST, "python3 -c " + shlex.quote(REMOTE)]
    started = time.time()
    result = subprocess.run(argv, input=json.dumps(dict(action=action, line=line)),
                            capture_output=True, text=True, timeout=35)
    event = dict(at_utc=stamp(), action=action, seconds=time.time()-started,
                 returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
    save(state / f"gh200_key_{action}_last.json", event)
    if result.returncode:
        raise RuntimeError(f"GH200 task-key {action} failed: {result.stderr[-500:]}")
    receipt = dict(at_utc=stamp(), **json.loads(result.stdout))
    if action == "register" and receipt["marker_lines"] != 1:
        raise RuntimeError("temporary public key append was not confirmed")
    if action in ("remove", "status") and receipt["marker_lines"] != 0:
        raise RuntimeError("temporary public key remains registered")
    save(state / f"gh200_key_{action}.json", receipt)
    return receipt


def cleanup(state):
    if (state / "gh200_key_intent.json").exists() and not (state / "gh200_key_remove.json").exists():
        return operate(state, "remove")
    return None


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "remove", "status"))
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--public-key", type=Path)
    args=parser.parse_args()
    print(json.dumps(operate(args.state_dir,args.action,args.public_key),indent=2))
