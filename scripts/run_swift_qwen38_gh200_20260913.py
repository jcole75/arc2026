#!/usr/bin/env python3
"""One-arm, label-free GH200 OpenCode pilot using the pinned Swift GGUF."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def unit_state(name):
    return subprocess.check_output(
        ['systemctl', '--user', 'show', name, '-p', 'ActiveState', '--value'], text=True
    ).strip()


def launch(name, argv, log, seconds):
    state = subprocess.check_output(
        ['systemctl', '--user', 'show', name, '-p', 'LoadState', '--value'], text=True
    ).strip()
    if state not in ('', 'not-found'):
        raise RuntimeError('Refusing to reuse unit ' + name)
    subprocess.run([
        'systemd-run', '--user', '--unit', name, '--collect',
        '--property=KillMode=control-group', f'--property=RuntimeMaxSec={seconds}',
        f'--property=StandardOutput=append:{log}',
        f'--property=StandardError=append:{log}', '--', *argv,
    ], check=True)


def port_open(port):
    with socket.socket() as sock:
        return sock.connect_ex(('127.0.0.1', port)) == 0


def stop_group(proc):
    if proc is None or proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def main():
    root = Path(sys.argv[1]).resolve()
    plan = read(root / 'PLAN.json')
    if sha(__file__) != plan['controller_sha256']:
        raise RuntimeError('Controller changed after preparation')
    model = Path(plan['model_path'])
    receipt = Path(plan['model_verification_receipt'])
    write(root / 'STATUS.json', {'status': 'waiting_for_model', 'unix': time.time()})
    while not receipt.is_file():
        state = unit_state('arc-swift-gh200-fetch-20260913.service')
        if state not in ('active', 'activating'):
            raise RuntimeError('Swift model fetch stopped without a verification receipt: ' + state)
        time.sleep(10)
    verified = read(receipt)
    if (verified.get('status') != 'verified' or
            verified.get('sha256') != plan['model_sha256'] or
            verified.get('size') != model.stat().st_size or
            verified.get('path') != str(model)):
        raise RuntimeError('Model verification receipt does not match the frozen plan')
    if sha(model) != plan['model_sha256']:
        raise RuntimeError('Model SHA-256 changed after download')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'],
                   cwd=root / 'bundle', check=True)
    if sha(plan['server_binary']) != plan['server_binary_sha256']:
        raise RuntimeError('Server binary changed')
    if sha(plan['opencode_binary']) != plan['opencode_binary_sha256']:
        raise RuntimeError('OpenCode binary changed')
    if any(set(query) != {'input'} for task in read(root / 'bundle/challenges.json').values()
           for query in task['test']):
        raise RuntimeError('Query label found in deployed challenge')
    smoke = subprocess.run([
        sys.executable, str(root / 'bundle/scripts/smoke_arc_rlm_sandbox.py'),
        '--opencode-bin', plan['opencode_binary']],
        capture_output=True, text=True, timeout=45)
    write(root / 'SANDBOX_PREFLIGHT.json', {
        'returncode': smoke.returncode, 'stdout': smoke.stdout, 'stderr': smoke.stderr})
    if smoke.returncode:
        raise RuntimeError('Sandbox and relay smoke failed')
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                '--format=csv,noheader'], text=True).strip():
        raise RuntimeError('GH200 has another compute workload')
    if port_open(8086) or port_open(8087):
        raise RuntimeError('Required loopback port is occupied')
    budget = plan['startup_inclusive_budget_seconds']
    started = time.monotonic()
    write(root / 'STARTED.json', {'unix': time.time(), 'budget_seconds': budget,
                                  'clock': 'before server launch'})
    server = 'arc-swift-gh200-server-20260913.service'
    capture = 'arc-swift-gh200-capture-20260913.service'
    created = []
    generator = None
    result = {'status': 'failed', 'unix': time.time()}
    try:
        write(root / 'STATUS.json', {'status': 'starting_server', 'unix': time.time()})
        launch(server, plan['server_arguments'], root / 'server.log', budget + 60)
        created.append(server)
        while True:
            if unit_state(server) != 'active':
                raise RuntimeError('Server exited before ready')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8086/health', timeout=2) as response:
                    if read_response(response).get('status') == 'ok':
                        break
            except (OSError, ValueError):
                pass
            if time.monotonic() - started > min(600, budget):
                raise RuntimeError('Server readiness deadline exceeded')
            time.sleep(2)
        write(root / 'SERVER_READY.json', {'unix': time.time(),
                                            'startup_seconds': time.monotonic() - started})
        with urllib.request.urlopen('http://127.0.0.1:8086/slots', timeout=5) as response:
            slots = read_response(response)
        if len(slots) != plan['concurrency'] or any(s['n_ctx'] < 65536 for s in slots):
            raise RuntimeError('Server slots/context mismatch')
        write(root / 'SLOTS.json', slots)
        launch(capture, [sys.executable, '-u',
                        str(root / 'bundle/scripts/capture_openai_http_traffic.py'),
                        '--listen-port', '8087', '--upstream-port', '8086',
                        '--capture-root', str(root / 'http_capture'), '--include-usage'],
               root / 'capture.log', budget + 60)
        created.append(capture)
        for _ in range(50):
            if port_open(8087):
                break
            time.sleep(.1)
        else:
            raise RuntimeError('Capture proxy did not start')
        env = os.environ.copy()
        env['ARC_OPENCODE_SAMPLING_SEED'] = str(plan['seed'])
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        for name in ('HF_HOME', 'HF_HUB_CACHE', 'HF_DATASETS_CACHE', 'TORCH_HOME',
                     'TRANSFORMERS_CACHE', 'WANDB_DIR', 'KAGGLEHUB_CACHE'):
            env[name] = str(root / 'cache' / name.lower())
        with (root / 'pilot.log').open('a') as log:
            generator = subprocess.Popen(plan['generation_arguments'], cwd=root / 'bundle',
                                         env=env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        write(root / 'GENERATOR.json', {'pid': generator.pid, 'unix': time.time()})
        write(root / 'STATUS.json', {'status': 'running', 'unix': time.time(),
                                    'concurrency': plan['concurrency']})
        while generator.poll() is None and time.monotonic() - started < budget:
            with (root / 'gpu-telemetry.csv').open('a') as out:
                out.write(subprocess.check_output([
                    'nvidia-smi', '--query-gpu=timestamp,memory.used,utilization.gpu',
                    '--format=csv,noheader'], text=True).strip() + '\n')
            time.sleep(min(10, max(.1, budget - (time.monotonic() - started))))
        censored = generator.poll() is None
        if censored:
            stop_group(generator)
        calls = [read(path) for path in (root / 'http_capture').glob('*/result.json')]
        valid = [c for c in calls if c.get('upstream_status') == 200 and
                 (c.get('usage') or {}).get('completion_tokens', 0) > 0]
        write(root / 'INFERENCE_VALIDATION.json', {
            'request_count': len(calls), 'responses_with_generated_tokens': len(valid),
            'prompt_tokens': sum(c['usage'].get('prompt_tokens', 0) for c in valid),
            'completion_tokens': sum(c['usage'].get('completion_tokens', 0) for c in valid)})
        result.update(status='budget_censored' if censored else
                      ('complete' if generator.returncode == 0 else 'failed'),
                      generator_returncode=generator.returncode,
                      inference_end_seconds=time.monotonic() - started,
                      responses_with_generated_tokens=len(valid))
        if not valid:
            result.update(status='failed', error='No successful generated model response')
    except BaseException as exc:
        result.update(status='failed', error=repr(exc))
    finally:
        stop_group(generator)
        for name in reversed(created):
            subprocess.run(['systemctl', '--user', 'stop', name], check=False)
        result.update(unix=time.time(), startup_inclusive_seconds=time.monotonic() - started)
        write(root / 'TERMINAL.json', result)
        write(root / 'STATUS.json', {'status': result['status'], 'unix': time.time()})
    if result['status'] == 'failed':
        raise RuntimeError(json.dumps(result))


def read_response(response):
    return json.load(response)


if __name__ == '__main__':
    main()
