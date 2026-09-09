#!/usr/bin/env python3
"""Finite, frozen two-arm REPL adoption diagnostic; root owns GPU dispatch."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

PAIR = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(root, name, data):
    path = root / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def idle():
    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True
    ).strip()
    with socket.socket() as sock:
        busy_port = sock.connect_ex(('127.0.0.1', 8086)) == 0
    return not gpu and not busy_port


def wait_predecessor(spec):
    root = Path(spec['root'])
    pid = int(spec['controller_pid'])
    while True:
        marker = root / 'TERMINAL.json'
        terminal = json.loads(marker.read_text()) if marker.exists() else None
        if (root / 'KNOWN_INTEGRATION_INVALID.json').exists():
            raise RuntimeError('Predecessor is integration-invalid')
        if terminal and terminal.get('status') != 'complete':
            raise RuntimeError('Predecessor did not complete successfully')
        try:
            stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
            command = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            alive = (stat[0] != 'Z' and stat[19] == spec['process_start_ticks']
                     and str(root / 'controller.py').encode() in command)
        except FileNotFoundError:
            alive = False
        if terminal and not alive:
            return
        if not alive:
            raise RuntimeError('Predecessor controller absent without a terminal receipt')
        write(PAIR, 'STATUS.json', {'status': 'queued', 'waiting_for': str(root), 'unix': time.time()})
        time.sleep(10)


def validate(arm):
    root = Path(arm['root'])
    assert sha(root / 'PLAN.json') == arm['plan_sha256']
    assert sha(root / 'SERVER_PLAN.json') == arm['server_plan_sha256']
    plan = json.loads((root / 'PLAN.json').read_text())
    for name, digest in plan['frozen_sources'].items():
        assert sha(Path(plan['runtime_root']) / name) == digest, name
    assert sha(root / 'challenges.json') == plan['challenge_sha256']
    assert sha(plan['cpu_canary_receipt_path']) == plan['cpu_canary_receipt_sha256']
    challenges = json.loads((root / 'challenges.json').read_text())
    assert all('output' not in q for t in challenges.values() for q in t['test'])
    sys.path.insert(0, str(Path(plan['runtime_root']) / 'scripts'))
    from arc_opencode_repl_runtime import runtime_manifest
    assert runtime_manifest(plan['tool_runtime_path'])['sha256'] == plan['tool_runtime_manifest']['sha256']
    assert not (root / 'STARTED.json').exists(), 'Never overwrite an attempted arm'
    return root, plan, json.loads((root / 'SERVER_PLAN.json').read_text())


def run_arm(arm):
    root, plan, server = validate(arm)
    while not idle():
        write(PAIR, 'STATUS.json', {'status': 'waiting_for_idle_gpu', 'next': plan['run_id'], 'unix': time.time()})
        time.sleep(10)
    unit = server['unit'] + '.service'
    prior = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'LoadState', '--value'], capture_output=True, text=True)
    assert prior.stdout.strip() in ('', 'not-found'), 'Server unit already exists: ' + unit
    started = time.time()
    write(root, 'STARTED.json', {'unix': started, 'controller_pid': os.getpid(), 'server_unit': unit,
                               'clock': 'before cold model process launch', 'pair': str(PAIR)})
    created = False
    try:
        subprocess.run(['systemd-run', '--user', '--unit', server['unit'], '--collect',
                        '--property=KillMode=control-group', '--'] + server['server_arguments'], check=True)
        created = True
        while True:
            state = subprocess.check_output(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '--value'], text=True).strip()
            if state != 'active':
                raise RuntimeError('Owned model server stopped: ' + state)
            try:
                with urllib.request.urlopen('http://127.0.0.1:8086/health', timeout=5) as response:
                    health = json.load(response)
                if health.get('status') == 'ok':
                    break
            except (OSError, ValueError):
                pass
            if time.time() - started > 600:
                raise RuntimeError('Model startup failed to become ready in 600 seconds; no inference timeout')
            time.sleep(3)
        write(root, 'SERVER_READY.json', {'unix': time.time(), 'health': health, 'startup_seconds': time.time() - started})
        env = os.environ.copy()
        env['ARC_OPENCODE_SAMPLING_SEED'] = str(plan['paired_generation_seed'])
        env['OPENCODE_REPL_TOOL_RUNTIME'] = plan['tool_runtime_path']
        write(PAIR, 'STATUS.json', {'status': 'running', 'run_id': plan['run_id'], 'unix': time.time()})
        with (root / 'pilot.log').open('a') as log:
            process = subprocess.Popen(plan['commands'], cwd=plan['runtime_root'], env=env, stdout=log, stderr=subprocess.STDOUT)
            write(root, 'GENERATOR.json', {'pid': process.pid, 'unix': time.time()})
            code = process.wait()
        records = json.loads((root / 'pilot/records.json').read_text())['records']
        invalid = [r.get('task_id') for r in records if
                   'bwrap:' in str(r.get('error', '')) or
                   not any(isinstance(v, (int, float)) and v > 0
                           for stage in r.get('stages', [])
                           for v in stage.get('model_result', {}).get('usage', {}).values())]
        if len(records) != len(plan['task_ids']) or invalid:
            raise RuntimeError('Inference coverage gate failed; incomplete records or sandbox/no-token errors: ' + repr(invalid))
        write(root, 'TERMINAL.json', {'unix': time.time(), 'exit_code': code, 'status': 'complete' if code == 0 else 'failed',
                                     'startup_inclusive_seconds': time.time() - started, 'accuracy_claim': False})
        if code:
            raise RuntimeError('Generator failed: ' + str(code))
    except BaseException as exc:
        if not (root / 'TERMINAL.json').exists():
            write(root, 'TERMINAL.json', {'unix': time.time(), 'status': 'failed', 'error': repr(exc), 'accuracy_claim': False})
        raise
    finally:
        if created:
            subprocess.run(['systemctl', '--user', 'stop', unit], check=True)


def main():
    plan = json.loads((PAIR / 'PAIR_PLAN.json').read_text())
    assert sha(__file__) == plan['controller_sha256']
    profile = Path('/proc/self/attr/current').read_text().strip()
    assert profile == plan['launch_profile'], 'Unexpected AppArmor launch profile: ' + profile
    subprocess.run(['/usr/bin/bwrap', '--ro-bind', '/', '/', '--unshare-net', '/usr/bin/true'], check=True)
    if plan.get('predecessor'):
        wait_predecessor(plan['predecessor'])
    for path, digest in plan['binaries'].items():
        assert sha(path) == digest, path
    assert sha(plan['model_path']) == plan['model_sha256'], 'Model bytes changed'
    for arm in plan['arms']:
        validate(arm)
    write(PAIR, 'CONTROLLER_STARTED.json', {'pid': os.getpid(), 'unix': time.time()})
    for arm in plan['arms']:
        run_arm(arm)
    write(PAIR, 'TERMINAL.json', {'status': 'complete', 'unix': time.time(), 'accuracy_claim': False})


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        write(PAIR, 'TERMINAL.json', {'status': 'failed', 'unix': time.time(), 'error': repr(exc), 'accuracy_claim': False})
        raise
