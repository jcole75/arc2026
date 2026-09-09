#!/usr/bin/env python3
"""Synthetic native compaction hook check through the isolated runner sandbox.

Uses the production sandbox builder and model relay. Inside it, a small HTTP
controller drives native serve/summarize instead of the usual run command.
This proves plugin loading and transformation, not ARC solver performance.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

_SCRIPT_DIR = Path(__file__).resolve().parent
_BUNDLE_ROOT = _SCRIPT_DIR.parent
# ``-I`` is used for remote preflight so the child cannot import an ambient
# checkout.  Add both frozen source directories explicitly; ordinary local
# invocation keeps the same import behavior.
sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_BUNDLE_ROOT))
import smoke_arc_opencode_autonomous_contract_native as native
from arc_opencode_compaction_continue import ARC_CONTINUE, DEFAULT_CONTINUE, seed_compaction_continue_plugin
from src.modules.opencode_arc_runner import LocalModelRelay, build_opencode_sandbox_command

CONTROLLER = r'''
import json, os, subprocess, time, urllib.request
from pathlib import Path
os.environ['OPENCODE_DISABLE_MODELS_FETCH']='1'
port=19872
base=f'http://127.0.0.1:{port}'
def request(path, data=None):
    body=json.dumps(data).encode() if data is not None else None
    req=urllib.request.Request(base+path, data=body, headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=60) as response:
        raw=response.read()
        return json.loads(raw) if raw else None
with open('native.log','w') as log:
    proc=subprocess.Popen(['/opt/opencode','serve','--port',str(port),'--hostname','127.0.0.1','--log-level','WARN'],stdout=log,stderr=subprocess.STDOUT)
    try:
        for attempt in range(100):
            try:
                request('/config'); break
            except Exception: time.sleep(.2)
        else: raise RuntimeError('native server unavailable')
        session=request('/session', {'title':'Synthetic isolated continuation'})['id']
        request(f'/session/{session}/message', {'agent':'build','parts':[{'type':'text','text':'Synthetic task. Reply briefly.'}]})
        request(f'/session/{session}/summarize', {'providerID':'fake','modelID':'synthetic-arc','auto':True})
        Path('CONTROL.json').write_text(json.dumps({'session_id':session,'summarize_returned':True}))
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
'''


DEFAULT_STORAGE_ROOT = Path('/media/jcole75/8T/arc2026-runs')
DEFAULT_OUTPUT_NAME = 'opencode_compaction_continue_sandbox_20260909'


def _resolve_storage_paths(storage_root: Path, output: Path | None) -> tuple[Path, Path]:
    """Resolve an existing non-root storage root and a strictly nested output.

    The smoke can run on a GH200 host whose OpenCode binary and storage mount
    differ from this workstation.  Requiring the root to exist before creating
    the run, comparing its device with ``/``, and resolving both paths before
    checking containment prevents a typo or symlink from silently putting the
    receipt on the host SSD.
    """
    requested_root = Path(storage_root).expanduser()
    if not requested_root.exists() or not requested_root.is_dir():
        raise ValueError(f'storage root must be an existing directory: {requested_root}')
    root = requested_root.resolve()
    if root == Path('/'):
        raise ValueError('refusing the root filesystem as storage root')
    try:
        root_device = os.stat(root).st_dev
        host_root_device = os.stat('/').st_dev
    except OSError as exc:
        raise ValueError(f'cannot inspect storage root device: {root}') from exc
    if root_device == host_root_device:
        raise ValueError(
            f'storage root is on the root SSD; use an existing mounted data path: {root}'
        )

    candidate = Path(DEFAULT_OUTPUT_NAME) if output is None else Path(output).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved_output = candidate.resolve()
    if resolved_output == root or not resolved_output.is_relative_to(root):
        raise ValueError(
            f'output must be strictly beneath storage root {root}: {resolved_output}'
        )
    return root, resolved_output


def _resolve_opencode_bin(path: Path) -> Path:
    """Resolve an executable OpenCode binary before entering bubblewrap."""
    candidate = Path(path).expanduser().resolve()
    if not candidate.is_file():
        raise ValueError(f'OpenCode binary must be an existing file: {candidate}')
    if not os.access(candidate, os.X_OK):
        raise ValueError(f'OpenCode binary is not executable: {candidate}')
    return candidate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=None,help='Run directory, interpreted relative to --storage-root when relative')
    parser.add_argument('--storage-root',type=Path,default=DEFAULT_STORAGE_ROOT,help='Existing mounted directory that must contain the run output')
    parser.add_argument('--opencode-bin',type=Path,default=native.DEFAULT_OPENCODE,help='OpenCode executable used inside the isolated smoke')
    parser.add_argument('--stage-offline-runtime',action='store_true')
    args=parser.parse_args()
    storage_root, output = _resolve_storage_paths(args.storage_root, args.output)
    opencode_bin = _resolve_opencode_bin(args.opencode_bin)
    if storage_root == DEFAULT_STORAGE_ROOT.resolve() and not Path('/media/jcole75/8T').is_mount():
        raise RuntimeError('8T storage is not mounted')
    output.mkdir(parents=True, exist_ok=False)
    project=output/'project'; project.mkdir()
    plugin=seed_compaction_continue_plugin(project)
    # Optional compatibility check with the existing custom-tool dependency
    # layout. The dependency-free JS hook also passed in a fresh sandbox.
    if args.stage_offline_runtime:
        runtime=Path.home()/'.config/opencode'
        shutil.copytree(runtime/'node_modules',project/'.opencode/node_modules')
        xdg=project/'.config/opencode'; xdg.mkdir(parents=True)
        (xdg/'node_modules').symlink_to('../../.opencode/node_modules')
        for name in ('package.json','package-lock.json'):
            shutil.copy2(runtime/name,project/'.opencode'/name)
            shutil.copy2(runtime/name,xdg/name)
    original_flags=native._message_flags
    def flags(messages):
        result=original_flags(messages)
        texts=[native._content_text(m.get('content','')) for m in messages]
        result.update(replacement_seen=any(ARC_CONTINUE in t for t in texts),original_continue_seen=any(DEFAULT_CONTINUE in t for t in texts))
        return result
    native._message_flags=flags
    receipt={'status':'starting','synthetic_only':True,'gpu_calls':False,'plugin':plugin,'opencode_bin':str(opencode_bin),'storage_root':str(storage_root),'output':str(output),'native_version':subprocess.check_output([str(opencode_bin),'--version'],text=True).strip()}
    try:
        with native._FakeServer() as provider, LocalModelRelay(f'http://127.0.0.1:{provider.server_port}/v1') as relay:
            port=19871
            config=native._config(port,'instructions',project)
            (project/'opencode.json').write_text(json.dumps(config))
            controller=CONTROLLER.replace("'synthetic-arc'",repr(native.DEFAULT_MODEL))
            (project/'native_control.py').write_text(controller)
            command=build_opencode_sandbox_command(scratch_dir=project,relay_dir=relay.directory,model=f'fake/{native.DEFAULT_MODEL}',port=port,opencode_bin=str(opencode_bin),bwrap_bin='/usr/bin/bwrap',prompt='synthetic',native_compaction_continue_plugin_sha256=plugin['sha256'])
            index=command.index('--')
            command=command[:index+1]+['/usr/bin/python3','/workspace/native_control.py']
            (output/'COMMAND.json').write_text(json.dumps(command,indent=2))
            result=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
            (output/'sandbox.log').write_text(result.stdout)
            journal=project/'compaction-continuation.jsonl'
            entries=[json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
            passed=result.returncode==0 and bool(entries) and any(r['messages']['replacement_seen'] and not r['messages']['original_continue_seen'] for r in provider.requests)
            receipt.update(status='passed' if passed else 'failed',returncode=result.returncode,hook_journal=entries,provider_requests=provider.requests,native_hook_execution_verified=passed,native_sha256=native._sha256(opencode_bin))
    except Exception as exc:
        receipt.update(status='failed',error=str(exc))
        raise
    finally:
        (output/'RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    if receipt['status']!='passed': raise SystemExit(1)

if __name__=='__main__': main()
