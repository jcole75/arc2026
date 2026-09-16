#!/usr/bin/env python3
"""Guarded one-off reorder for the original random15 comparison.

The default mode is read-only.  ``--run`` is intentionally explicit because
it sends SIGSTOP/SIGTERM to two already-identified, pre-inference waiters and
starts the prepared scheduling revision.  Every signal is bound to an exact
argv and Linux process start-time identity.  The script never touches the
native treatment or the parked early-hypothesis process.

This is a transition script, not a general queue manager.  It archives the
old waiting state, parks the unchanged single-call controller, retires the
old original waiter, uploads and dispatches the new original bundle, and
installs a detached remote watcher that resumes the exact single-call PID
only after the revised original publishes both TERMINAL and COMPLETED.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any


HOST = "ubuntu@192.222.56.189"
SSH_KEY = "/home/jcole75/.ssh/tpu_key"
SSH = [
    "ssh", "-i", SSH_KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST,
]
SCP = [
    "scp", "-i", SSH_KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
]

RUN_ID = "opencode_original_current_source_random15_20260909"
REVISION_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_original_current_source_random15_20260909_schedule_revision_early"
)
REVISION_BUNDLE = REVISION_ROOT / "bundle"
LIVE_EXPECTATIONS = REVISION_ROOT / "LIVE_EXPECTATIONS.json"
SOURCE_PREPARATION = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_original_current_source_random15_20260909_prepared"
)
LOCAL_CURRENT_ARCHIVE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_original_current_source_random15_20260909"
)
LOCAL_SINGLE_ARCHIVE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_single_call_teacher_coders_random15_20260909_importfix2"
)
LOCAL_SINGLE_CONTROL = Path(
    "/home/jcole75/arc2026/eval_out/"
    "opencode_single_call_teacher_coders_random15_20260909_importfix2"
)
LOCAL_ORIGINAL_CONTROL = Path(
    "/home/jcole75/arc2026/eval_out/"
    "opencode_original_current_source_random15_20260909"
)

REMOTE_ORIGINAL_OUTPUT = (
    "/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_original_current_source_random15_20260909"
)
REMOTE_SINGLE_OUTPUT = (
    "/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_single_call_teacher_coders_random15_20260909_importfix2"
)
REMOTE_REVISION_BUNDLE = (
    "/lambda/nfs/east-3/arc2026-drm/bundles/"
    "opencode_original_current_source_random15_20260909_schedule_revision_early"
)
REMOTE_ORIGINAL_BUNDLE = (
    "/lambda/nfs/east-3/arc2026-drm/bundles/"
    "opencode_original_current_source_random15_20260909"
)
REMOTE_SINGLE_BUNDLE = (
    "/lambda/nfs/east-3/arc2026-drm/bundles/"
    "opencode_single_call_teacher_coders_random15_20260909_importfix2"
)
REMOTE_EARLY_OUTPUT = (
    "/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1"
)
REMOTE_ORIGINAL_ARCHIVE = REMOTE_ORIGINAL_OUTPUT + ".pre_reorder_archive_20260909"
REMOTE_SINGLE_ARCHIVE = REMOTE_SINGLE_OUTPUT + ".pre_reorder_archive_20260909"

OLD_ORIGINAL_PID = 982835
OLD_SINGLE_PID = 710016
ORIGINAL_UNIT = "arc-original-after-shadow-20260909.service"
SINGLE_RUN_ID = "opencode_single_call_teacher_coders_random15_20260909_importfix2"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _remote_program(body: str, config: dict[str, Any]) -> str:
    encoded = base64.b64encode(json.dumps(config).encode("utf-8")).decode("ascii")
    return (
        "import base64, json\n"
        f"CONFIG = json.loads(base64.b64decode({encoded!r}))\n"
        + body
    )


def remote_python(
    body: str,
    config: dict[str, Any],
    *,
    timeout: float = 60.0,
    as_root: bool = True,
) -> Any:
    source = _remote_program(body, config)
    command = SSH + (["sudo", "-n"] if as_root else []) + ["python3", "-"]
    result = subprocess.run(
        command, input=source, text=True,
        capture_output=True, timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(
            f"remote python failed ({result.returncode}): {result.stderr.strip()}"
        )
    output = result.stdout.strip()
    if not output:
        return None
    try:
        return json.loads(output.splitlines()[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"remote python did not return JSON: {output[-1000:]}") from exc


def validate_local_revision() -> dict[str, Any]:
    receipt = read_json(REVISION_ROOT / "SCHEDULING_REVISION_RECEIPT.json")
    plan_path = REVISION_BUNDLE / "PLAN.json"
    manifest_path = REVISION_BUNDLE / "SHA256SUMS"
    if not plan_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("prepared scheduling revision bundle is incomplete")
    plan = read_json(plan_path)
    if plan.get("run_id") != RUN_ID or receipt.get("run_id") != RUN_ID:
        raise ValueError("revision run identity mismatch")
    if receipt.get("revision_plan_sha256") != sha256(plan_path):
        raise ValueError("revision receipt does not bind PLAN.json")
    if receipt.get("revision_manifest_sha256") != sha256(manifest_path):
        raise ValueError("revision receipt does not bind SHA256SUMS")
    if plan.get("predecessor") != REMOTE_EARLY_OUTPUT:
        raise ValueError("revision predecessor is not the early-hypothesis output")
    if plan.get("remote_bundle") != REMOTE_REVISION_BUNDLE:
        raise ValueError("revision remote_bundle is not the isolated revision path")
    if plan.get("remote_output") != REMOTE_ORIGINAL_OUTPUT:
        raise ValueError("revision must preserve the original output root")
    if plan.get("scheduling_revision", {}).get("pre_inference_only") is not True:
        raise ValueError("revision is missing pre-inference scheduling metadata")
    check = subprocess.run(
        ["sha256sum", "-c", "--quiet", "SHA256SUMS"],
        cwd=REVISION_BUNDLE, capture_output=True, text=True,
    )
    if check.returncode:
        raise RuntimeError(f"revision manifest check failed: {check.stderr.strip()}")
    expectations = read_json(LIVE_EXPECTATIONS)
    for key in ("original", "single_call", "plan"):
        if key not in expectations:
            raise ValueError(f"live expectation is missing {key}")
    return {"receipt": receipt, "plan": plan, "expectations": expectations}


def _plan_without_revision(plan: dict[str, Any]) -> dict[str, Any]:
    ignored = {"predecessor", "remote_bundle", "dispatch_status", "scheduling_revision"}
    return {key: value for key, value in plan.items() if key not in ignored}


def validate_source_unchanged(data: dict[str, Any]) -> None:
    current = read_json(SOURCE_PREPARATION / "bundle/PLAN.json")
    revision = data["plan"]
    if current.get("run_id") != revision.get("run_id"):
        raise ValueError("source and revision run IDs differ")
    if _plan_without_revision(current) != _plan_without_revision(revision):
        raise ValueError("revision changed a solver/model/panel field")
    old_commands = read_json(SOURCE_PREPARATION / "bundle/COMMANDS.json")
    new_commands = read_json(REVISION_BUNDLE / "COMMANDS.json")
    old_bundle = str(current.get("remote_bundle"))
    rewritten = _replace(old_commands, old_bundle, str(revision.get("remote_bundle")))
    if rewritten != new_commands:
        raise ValueError("COMMANDS.json differs beyond the remote bundle path")


def _replace(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [_replace(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: _replace(item, old, new) for key, item in value.items()}
    return value


def remote_preflight(data: dict[str, Any]) -> dict[str, Any]:
    expectations = data["expectations"]
    config = {
        "original": expectations["original"],
        "single": expectations["single_call"],
        "early": expectations["early_parked_reference"],
        "original_output": REMOTE_ORIGINAL_OUTPUT,
        "single_output": REMOTE_SINGLE_OUTPUT,
        "revision_bundle": REMOTE_REVISION_BUNDLE,
        "old_original_bundle": REMOTE_ORIGINAL_BUNDLE,
        "single_bundle": REMOTE_SINGLE_BUNDLE,
        "original_archive": REMOTE_ORIGINAL_ARCHIVE,
        "single_archive": REMOTE_SINGLE_ARCHIVE,
        "old_plan_sha256": expectations["plan"]["source_plan_sha256"],
        "single_plan_sha256": expectations["plan"]["single_plan_sha256"],
    }
    body = r'''
import fcntl, hashlib, json, os
from pathlib import Path

def proc_info(item):
    pid = int(item['pid'])
    root = Path('/proc') / str(pid)
    if not root.exists():
        raise RuntimeError(f'PID {pid} is missing')
    argv = [x.decode('utf-8', 'replace') for x in (root/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')]
    if argv != item['argv']:
        raise RuntimeError(f'PID {pid} argv mismatch: {argv!r}')
    fields = (root/'stat').read_text().split(') ', 1)[1].split()
    start_ticks = fields[19]
    if str(start_ticks) != str(item['start_ticks']):
        raise RuntimeError(f'PID {pid} start-time mismatch')
    state = fields[0]
    children = (root/'task'/str(pid)/'children').read_text().split()
    if children:
        raise RuntimeError(f'PID {pid} is not childless: {children!r}')
    if state in {'Z', 'X'}:
        raise RuntimeError(f'PID {pid} is terminal: {state}')
    return {'pid': pid, 'argv': argv, 'start_ticks': start_ticks, 'state': state, 'children': []}

def require_markers_absent(root, names):
    root = Path(root)
    present = [name for name in names if (root/name).exists()]
    if present:
        raise RuntimeError(f'pre-inference marker already exists in {root}: {present!r}')

def require_lock_held(root, name):
    path = Path(root)/name
    if not path.is_file():
        raise RuntimeError(f'missing required lock {path}')
    handle = path.open('a')
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {'path': str(path), 'held': True}
        raise RuntimeError(f'expected lock is free: {path}')
    finally:
        handle.close()

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

original = proc_info(CONFIG['original'])
single = proc_info(CONFIG['single'])
early = proc_info(CONFIG['early'])
require_markers_absent(CONFIG['original_output'], CONFIG['original']['required_markers_absent'])
require_markers_absent(CONFIG['single_output'], CONFIG['single']['required_markers_absent'])
original_lock = require_lock_held(CONFIG['original_output'], CONFIG['original']['required_lock'])
single_lock = require_lock_held(CONFIG['single_output'], CONFIG['single']['required_lock'])
if digest(Path(CONFIG['old_original_bundle'])/'PLAN.json') != CONFIG['old_plan_sha256']:
    raise RuntimeError('old original remote PLAN hash mismatch')
if digest(Path(CONFIG['single_bundle'])/'PLAN.json') != CONFIG['single_plan_sha256']:
    raise RuntimeError('single-call remote PLAN hash mismatch')
for path in (CONFIG['original_archive'], CONFIG['single_archive'], CONFIG['revision_bundle']):
    if Path(path).exists():
        raise RuntimeError(f'archive or revision destination already exists: {path}')
print(json.dumps({'status':'preflight_ok','original':original,'single':single,'early':early,
                  'original_lock':original_lock,'single_lock':single_lock,
                  'revision_bundle_absent':True}))
'''
    result = remote_python(body, config)
    if not isinstance(result, dict) or result.get("status") != "preflight_ok":
        raise RuntimeError(f"unexpected remote preflight: {result!r}")
    return result


def archive_local() -> Path:
    target = REVISION_ROOT / "pre_reorder_local_archive"
    if target.exists():
        raise FileExistsError(f"local archive already exists: {target}")
    target.mkdir(parents=True)
    shutil.copytree(SOURCE_PREPARATION, target / SOURCE_PREPARATION.name, symlinks=True)
    shutil.copytree(LOCAL_CURRENT_ARCHIVE, target / LOCAL_CURRENT_ARCHIVE.name, symlinks=True)
    shutil.copytree(LOCAL_SINGLE_ARCHIVE, target / LOCAL_SINGLE_ARCHIVE.name, symlinks=True)
    write_json(target / "ARCHIVE_RECEIPT.json", {
        "schema": "arc2-pre-inference-reorder-local-archive-v1",
        "run_id": RUN_ID,
        "source_preparation": str(SOURCE_PREPARATION),
        "original_archive": str(LOCAL_CURRENT_ARCHIVE),
        "single_archive": str(LOCAL_SINGLE_ARCHIVE),
        "created_unix": time.time(),
        "remote_mutation_performed": False,
    })
    return target


def archive_remote(data: dict[str, Any]) -> dict[str, Any]:
    expectations = data["expectations"]
    config = {
        "original": expectations["original"],
        "single": expectations["single_call"],
        "original_output": REMOTE_ORIGINAL_OUTPUT,
        "single_output": REMOTE_SINGLE_OUTPUT,
        "original_archive": REMOTE_ORIGINAL_ARCHIVE,
        "single_archive": REMOTE_SINGLE_ARCHIVE,
    }
    body = r'''
import json, shutil, time
from pathlib import Path

def copy_one(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise RuntimeError(f'archive destination already exists: {destination}')
    shutil.copytree(source, destination, symlinks=True)
    (destination/'ARCHIVE_RECEIPT.json').write_text(json.dumps({
        'schema':'arc2-pre-inference-reorder-remote-archive-v1',
        'source':str(source), 'destination':str(destination),
        'created_unix':time.time(), 'source_mutated':False,
    }, indent=2)+'\n')

copy_one(CONFIG['original_output'], CONFIG['original_archive'])
copy_one(CONFIG['single_output'], CONFIG['single_archive'])
print(json.dumps({'status':'archived','original_archive':CONFIG['original_archive'],
                  'single_archive':CONFIG['single_archive']}))
'''
    result = remote_python(body, config, timeout=120)
    if not isinstance(result, dict) or result.get("status") != "archived":
        raise RuntimeError(f"unexpected remote archive result: {result!r}")
    return result


def park_and_retire(data: dict[str, Any]) -> dict[str, Any]:
    expectations = data["expectations"]
    config = {
        "original": expectations["original"],
        "single": expectations["single_call"],
        "original_output": REMOTE_ORIGINAL_OUTPUT,
        "single_output": REMOTE_SINGLE_OUTPUT,
        "original_archive": REMOTE_ORIGINAL_ARCHIVE,
        "single_archive": REMOTE_SINGLE_ARCHIVE,
        "run_id": RUN_ID,
        "single_run_id": SINGLE_RUN_ID,
    }
    body = r'''
import fcntl, json, os, signal, time
from pathlib import Path

def identity(item):
    pid = int(item['pid']); root = Path('/proc')/str(pid)
    if not root.exists(): raise RuntimeError(f'PID {pid} disappeared before signal')
    argv = [x.decode('utf-8','replace') for x in (root/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')]
    fields = (root/'stat').read_text().split(') ',1)[1].split()
    children = (root/'task'/str(pid)/'children').read_text().split()
    if argv != item['argv'] or str(fields[19]) != str(item['start_ticks']) or children:
        raise RuntimeError(f'PID {pid} identity/child check failed')
    return {'pid':pid,'argv':argv,'start_ticks':fields[19],'state':fields[0],'children':[]}

def marker_absent(root):
    root=Path(root)
    names=('STARTED','TERMINAL','COMPLETED','FAILED','RESULT.json')
    present=[name for name in names if (root/name).exists()]
    if present: raise RuntimeError(f'marker appeared before transition: {present!r}')

def pidfd_signal(item, signum):
    info=identity(item)
    if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
        raise RuntimeError('pidfd signaling is unavailable')
    fd=os.pidfd_open(info['pid'])
    try: signal.pidfd_send_signal(fd, signum)
    finally: os.close(fd)
    return info

single = identity(CONFIG['single'])
marker_absent(CONFIG['single_output'])
single_fd = Path(CONFIG['single_output'])/'queue.lock'
if not single_fd.is_file(): raise RuntimeError('single-call queue.lock is missing')
handle=single_fd.open('a')
try:
    try: fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: pass
    else: raise RuntimeError('single-call queue.lock is free')
finally: handle.close()
pidfd_signal(CONFIG['single'], signal.SIGSTOP)
deadline=time.time()+5
while time.time()<deadline:
    info=identity(CONFIG['single'])
    if 'T' in info['state']: break
    time.sleep(.1)
else: raise RuntimeError('single-call process did not enter stopped state')
Path(CONFIG['single_output'],'PAUSED_CONTROLLER.json').write_text(json.dumps({
    'schema':'arc2-pre-inference-paused-controller-v1','run_id':CONFIG['single_run_id'],
    'pid':info['pid'],'argv':info['argv'],'start_ticks':info['start_ticks'],
    'state':'stopped','children':[],'reason':'parked before early predecessor resumes',
    'observed_unix':time.time(),'solver_success_markers_fabricated':False,
}, indent=2)+'\n')

original = identity(CONFIG['original'])
marker_absent(CONFIG['original_output'])
runner_lock=Path(CONFIG['original_output'])/'runner.lock'
if not runner_lock.is_file(): raise RuntimeError('original runner.lock is missing')
handle=runner_lock.open('a')
try:
    try: fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: pass
    else: raise RuntimeError('original runner.lock is free')
finally: handle.close()
pidfd_signal(CONFIG['original'], signal.SIGTERM)
deadline=time.time()+15
while time.time()<deadline:
    if not (Path('/proc')/str(CONFIG['original']['pid'])).exists(): break
    time.sleep(.2)
else: raise RuntimeError('original waiter did not exit after SIGTERM; no SIGKILL sent')
Path(CONFIG['original_output'],'SCHEDULING_RETIREMENT.json').write_text(json.dumps({
    'schema':'arc2-pre-inference-retirement-v1','run_id':CONFIG['run_id'],
    'pid':original['pid'],'argv':original['argv'],'start_ticks':original['start_ticks'],
    'status':'retired_before_inference','reason':'replaced by early-predecessor scheduling revision',
    'observed_unix':time.time(),'solver_success_markers_fabricated':False,
}, indent=2)+'\n')
print(json.dumps({'status':'original_retired_single_parked','single':info,'original':original}))
'''
    result = remote_python(body, config, timeout=60)
    if not isinstance(result, dict) or result.get("status") != "original_retired_single_parked":
        raise RuntimeError(f"unexpected park/retire result: {result!r}")
    return result


def upload_revision() -> dict[str, Any]:
    remote_parent = str(Path(REMOTE_REVISION_BUNDLE).parent)
    remote_python(
        """
from pathlib import Path
if Path(CONFIG['destination']).exists():
    raise RuntimeError('remote revision destination already exists')
print(json.dumps({'status':'destination_ready'}))
""",
        {"parent": remote_parent, "destination": REMOTE_REVISION_BUNDLE},
        as_root=False,
    )
    result = subprocess.run(
        SCP + ["-r", str(REVISION_BUNDLE), f"{HOST}:{REMOTE_REVISION_BUNDLE}"],
        capture_output=True, text=True, timeout=180,
    )
    if result.returncode:
        raise RuntimeError(f"revision bundle upload failed: {result.stderr.strip()}")
    verify = remote_python(
        """
import hashlib, subprocess
from pathlib import Path
bundle=Path(CONFIG['bundle'])
subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'], cwd=bundle, check=True)
print(json.dumps({'status':'uploaded_bundle_verified','plan_sha256':hashlib.sha256((bundle/'PLAN.json').read_bytes()).hexdigest(), 'manifest_sha256':hashlib.sha256((bundle/'SHA256SUMS').read_bytes()).hexdigest()}))
""",
        {"bundle": REMOTE_REVISION_BUNDLE},
        as_root=False,
    )
    if not isinstance(verify, dict) or verify.get("status") != "uploaded_bundle_verified":
        raise RuntimeError(f"unexpected upload verification: {verify!r}")
    return verify


def dispatch_revision(data: dict[str, Any]) -> dict[str, Any]:
    expectations = data["expectations"]
    plan_sha = expectations["plan"]["revision_plan_sha256"]
    manifest_sha = expectations["plan"]["revision_manifest_sha256"]
    config = {
        "bundle": REMOTE_REVISION_BUNDLE,
        "output": REMOTE_ORIGINAL_OUTPUT,
        "python": "/lambda/nfs/east-3/arc2026-drm/venv/bin/python",
        "run_id": RUN_ID,
        "plan_sha256": plan_sha,
        "manifest_sha256": manifest_sha,
    }
    body = r'''
import fcntl, hashlib, json, subprocess, time
from pathlib import Path
bundle=Path(CONFIG['bundle']); output=Path(CONFIG['output'])
subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=bundle,check=True)
if hashlib.sha256((bundle/'PLAN.json').read_bytes()).hexdigest()!=CONFIG['plan_sha256']:
    raise RuntimeError('revision PLAN hash changed before dispatch')
for name in ('STARTED','TERMINAL','COMPLETED','FAILED','RESULT.json'):
    if (output/name).exists(): raise RuntimeError(f'output already has {name}')
lock=(output/'runner.lock').open('a')
try:
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError('original runner.lock is still held')
finally: lock.close()
argv=[CONFIG['python'],'-u',str(bundle/'scripts/run_rlm_vision_pair.py'),'--bundle',str(bundle)]
log=(output/'runner.schedule_revision.log').open('ab')
child=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt={'schema':'arc2-pre-inference-schedule-revision-dispatch-v1','run_id':CONFIG['run_id'],
 'pid':child.pid,'argv':argv,'plan_sha256':CONFIG['plan_sha256'],'manifest_sha256':CONFIG['manifest_sha256'],
 'bundle':str(bundle),'output':str(output),'state':'runner_dispatched_waiting_for_early_predecessor',
 'observed_unix':time.time(),'solver_success_markers_fabricated':False}
(output/'SCHEDULING_REVISION_DISPATCH.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''
    result = remote_python(body, config, timeout=60, as_root=False)
    if not isinstance(result, dict) or result.get("state") != "runner_dispatched_waiting_for_early_predecessor":
        raise RuntimeError(f"unexpected revision dispatch: {result!r}")
    return result


RESUME_WRAPPER = r'''#!/usr/bin/env python3
import fcntl, hashlib, json, os, signal, sys, time
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text())
single = Path(cfg['single_output'])
original = Path(cfg['original_output'])

def write(name, value):
    path = single / name
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)

def identity():
    pid = int(cfg['single_pid']); proc = Path('/proc') / str(pid)
    if not proc.exists(): raise RuntimeError('parked single-call PID disappeared')
    argv = [x.decode('utf-8','replace') for x in (proc/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')]
    fields = (proc/'stat').read_text().split(') ',1)[1].split()
    children = (proc/'task'/str(pid)/'children').read_text().split()
    if argv != cfg['single_argv'] or str(fields[19]) != str(cfg['single_start_ticks']) or children:
        raise RuntimeError('single-call PID identity or childless check failed')
    if 'T' not in fields[0]: raise RuntimeError('single-call PID is not stopped')
    return {'pid':pid,'argv':argv,'start_ticks':fields[19],'state':fields[0],'children':[]}

while True:
    if (original/'FAILED').exists():
        write('SINGLE_RESUME_STATUS.json', {'status':'blocked_original_failed','observed_unix':time.time()})
        raise SystemExit(2)
    if (original/'TERMINAL').is_file() and (original/'COMPLETED').is_file():
        break
    write('SINGLE_RESUME_STATUS.json', {'status':'waiting_for_revised_original_terminal_completed','observed_unix':time.time()})
    time.sleep(float(cfg.get('poll_seconds', 15)))

bundle = Path(cfg['revision_bundle'])
if hashlib.sha256((bundle/'PLAN.json').read_bytes()).hexdigest() != cfg['revision_plan_sha256']:
    write('SINGLE_RESUME_STATUS.json', {'status':'blocked_revision_plan_changed','observed_unix':time.time()})
    raise SystemExit(3)
single_plan = Path(cfg['single_bundle'])/'PLAN.json'
if hashlib.sha256(single_plan.read_bytes()).hexdigest() != cfg['single_plan_sha256']:
    write('SINGLE_RESUME_STATUS.json', {'status':'blocked_single_plan_changed','observed_unix':time.time()})
    raise SystemExit(4)
for name in ('STARTED','TERMINAL','COMPLETED','FAILED','RESULT.json'):
    if (single/name).exists():
        write('SINGLE_RESUME_STATUS.json', {'status':'blocked_single_marker_present','marker':name,'observed_unix':time.time()})
        raise SystemExit(5)
info = identity()
fd = os.pidfd_open(info['pid'])
try:
    signal.pidfd_send_signal(fd, signal.SIGCONT)
finally:
    os.close(fd)
write('SINGLE_RESUME_RECEIPT.json', {
    'schema':'arc2-pre-inference-single-resume-v1','status':'resumed_after_original_completed',
    'pid':info['pid'],'argv':info['argv'],'start_ticks':info['start_ticks'],
    'original_terminal':True,'original_completed':True,'revision_plan_sha256':cfg['revision_plan_sha256'],
    'single_plan_sha256':cfg['single_plan_sha256'],'observed_unix':time.time(),
    'solver_success_markers_fabricated':False,
})
'''


def install_resume_wrapper(data: dict[str, Any], dispatch: dict[str, Any]) -> dict[str, Any]:
    expectations = data["expectations"]
    single = expectations["single_call"]
    resume_config = {
        "single_output": REMOTE_SINGLE_OUTPUT,
        "single_bundle": REMOTE_SINGLE_BUNDLE,
        "single_pid": single["pid"],
        "single_start_ticks": single["start_ticks"],
        "single_argv": single["argv"],
        "original_output": REMOTE_ORIGINAL_OUTPUT,
        "revision_bundle": REMOTE_REVISION_BUNDLE,
        "revision_plan_sha256": expectations["plan"]["revision_plan_sha256"],
        "single_plan_sha256": expectations["plan"]["single_plan_sha256"],
        "poll_seconds": 15,
    }
    remote_path = REMOTE_SINGLE_OUTPUT + "/SINGLE_RESUME_WRAPPER.py"
    remote_config = REMOTE_SINGLE_OUTPUT + "/SINGLE_RESUME_CONFIG.json"
    body = r'''
import json, os, subprocess, sys, time
from pathlib import Path
path=Path(CONFIG['wrapper']); config_path=Path(CONFIG['config'])
if path.exists() or config_path.exists(): raise RuntimeError('resume wrapper already exists')
path.write_text(CONFIG['wrapper_source']); path.chmod(0o700)
config_path.write_text(json.dumps(CONFIG['resume_config'],indent=2)+'\n')
log=(path.parent/'SINGLE_RESUME_WRAPPER.log').open('ab')
child=subprocess.Popen(['/usr/bin/python3',str(path),str(config_path)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt={'schema':'arc2-pre-inference-single-resume-watch-v1','status':'watching_for_original_terminal_completed','pid':child.pid,'wrapper':str(path),'config':str(config_path),'observed_unix':time.time()}
(path.parent/'SINGLE_RESUME_WATCH_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''
    cfg = {
        **resume_config,
        "wrapper": remote_path,
        "config": remote_config,
        "wrapper_source": RESUME_WRAPPER,
        "resume_config": resume_config,
        "dispatch_pid": dispatch.get("pid"),
    }
    result = remote_python(body, cfg, timeout=60, as_root=True)
    if not isinstance(result, dict) or result.get("status") != "watching_for_original_terminal_completed":
        raise RuntimeError(f"unexpected resume watcher result: {result!r}")
    return result


def update_local_receipts(data: dict[str, Any], dispatch: dict[str, Any], watcher: dict[str, Any]) -> None:
    receipt = data["receipt"]
    revision_sha = data["expectations"]["plan"]["revision_plan_sha256"]
    write_json(REVISION_ROOT / "LOCAL_QUEUE_RECEIPT.json", {
        "schema": "arc2-pre-inference-schedule-revision-queue-v1",
        "state": "queued_schedule_revision",
        "unit": ORIGINAL_UNIT,
        "run_id": RUN_ID,
        "revision_id": receipt.get("revision_id"),
        "plan_sha256": revision_sha,
        "remote_predecessor": REMOTE_EARLY_OUTPUT,
        "remote_bundle": REMOTE_REVISION_BUNDLE,
        "remote_output": REMOTE_ORIGINAL_OUTPUT,
        "remote_pid": dispatch.get("pid"),
        "resume_watcher_pid": watcher.get("pid"),
        "remote_model_started": False,
        "observed_unix": time.time(),
    })
    write_json(REVISION_ROOT / "GATE_STATUS.json", {
        "schema": "arc2-pre-inference-schedule-revision-v1",
        "state": "remote_runner_dispatched_waiting_for_early_predecessor",
        "run_id": RUN_ID,
        "revision_id": receipt.get("revision_id"),
        "plan_sha256": revision_sha,
        "remote_pid": dispatch.get("pid"),
        "resume_watcher_pid": watcher.get("pid"),
        "remote_model_started": False,
        "observed_unix": time.time(),
    })
    updated = dict(receipt)
    updated.update({
        "status": "remote_dispatched_waiting_for_early_predecessor",
        "dispatch_receipt": dispatch,
        "resume_watcher": watcher,
        "remote_mutation_performed": True,
        "updated_unix": time.time(),
    })
    write_json(REVISION_ROOT / "SCHEDULING_REVISION_RECEIPT.json", updated)
    write_json(LOCAL_SINGLE_CONTROL / "DEFERRED.json", {
        "schema": "arc2-pre-inference-queue-deferral-v1",
        "run_id": SINGLE_RUN_ID,
        "status": "deferred_before_inference",
        "deferred": True,
        "reason": "Parked until the revised original baseline reaches TERMINAL and COMPLETED.",
        "single_pid": OLD_SINGLE_PID,
        "single_plan_sha256": data["expectations"]["plan"]["single_plan_sha256"],
        "observed_unix": time.time(),
    })
    write_json(LOCAL_ORIGINAL_CONTROL / "SCHEDULING_REVISION.json", {
        "schema": "arc2-pre-inference-schedule-revision-v1",
        "run_id": RUN_ID,
        "status": "queued_after_early_predecessor",
        "plan_sha256": revision_sha,
        "predecessor": REMOTE_EARLY_OUTPUT,
        "old_predecessor": data["receipt"].get("old_predecessor"),
        "remote_bundle": REMOTE_REVISION_BUNDLE,
        "remote_output": REMOTE_ORIGINAL_OUTPUT,
        "observed_unix": time.time(),
    })


def run_transition(data: dict[str, Any]) -> dict[str, Any]:
    validate_source_unchanged(data)
    remote_preflight(data)
    local_archive = archive_local()
    remote_archive = archive_remote(data)
    transition = park_and_retire(data)
    upload = upload_revision()
    dispatch = dispatch_revision(data)
    watcher = install_resume_wrapper(data, dispatch)
    update_local_receipts(data, dispatch, watcher)
    return {
        "status": "revision_dispatched_and_single_resume_watcher_installed",
        "local_archive": str(local_archive),
        "remote_archive": remote_archive,
        "transition": transition,
        "upload": upload,
        "dispatch": dispatch,
        "watcher": watcher,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Perform the guarded transition.")
    args = parser.parse_args()
    data = validate_local_revision()
    validate_source_unchanged(data)
    if not args.run:
        result = remote_preflight(data)
        print(json.dumps({"status": "validated_no_mutation", "remote": result}, indent=2))
        return
    print(json.dumps(run_transition(data), indent=2))


if __name__ == "__main__":
    main()
