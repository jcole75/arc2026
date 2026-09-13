#!/usr/bin/env python3
"""Run a frozen, finite local Swift/base OpenCode deployment comparison.

The controller owns only the units it creates. Query scoring runs in the host
process and is never written into the solver bundle or task sandboxes.
"""
from __future__ import annotations

import argparse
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


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def inference_receipt(folder):
    calls = [load(path) for path in (folder / 'http_capture').glob('*/result.json')]
    valid = [call for call in calls if call.get('upstream_status') == 200
             and (call.get('usage') or {}).get('completion_tokens', 0) > 0]
    records_path = folder / 'pilot/records.json'
    records = load(records_path).get('records', []) if records_path.exists() else []
    errors = [r.get('error') for r in records if
              'fallback worker failed:' in str(r.get('error', ''))]
    return {'request_count': len(calls), 'responses_with_generated_tokens': len(valid),
            'prompt_tokens': sum((r.get('usage') or {}).get('prompt_tokens', 0) for r in valid),
            'completion_tokens': sum((r.get('usage') or {}).get('completion_tokens', 0) for r in valid),
            'worker_failures': list(dict.fromkeys(errors)),
            'model_score_valid': bool(valid) and not errors}


def port_open(port):
    with socket.socket() as sock:
        return sock.connect_ex(('127.0.0.1', port)) == 0


def stop_unit(unit):
    result = subprocess.run(['systemctl', '--user', 'stop', unit], capture_output=True, text=True)
    if result.returncode:
        state = subprocess.check_output(['systemctl', '--user', 'show', unit,
                                         '-p', 'MainPID', '--value'], text=True).strip()
        if state not in ('', '0'):
            raise RuntimeError('Could not stop owned unit: ' + unit)


def launch_unit(unit, argv, log, seconds):
    state = subprocess.check_output(['systemctl', '--user', 'show', unit,
                                     '-p', 'LoadState', '--value'], text=True).strip()
    if state not in ('', 'not-found'):
        raise RuntimeError('Unit already exists: ' + unit)
    subprocess.run(['systemd-run', '--user', '--unit', unit, '--collect',
                    '--property=KillMode=control-group',
                    f'--property=RuntimeMaxSec={seconds}',
                    f'--property=StandardOutput=append:{log}',
                    f'--property=StandardError=append:{log}', '--', *argv], check=True)


def snapshot(root, arm, started, challenges, solutions):
    """Best saved predictions, including incomplete task groups; host only."""
    folder = root / arm
    submission_path = folder / 'pilot/submission.json'
    records_path = folder / 'pilot/records.json'
    if not submission_path.exists() or not records_path.exists():
        return None
    submission, records = load(submission_path), load(records_path)
    digest = hashlib.sha256(json.dumps(submission, sort_keys=True,
                                      separators=(',', ':')).encode()).hexdigest()
    saved_digest = records.get('metadata', {}).get('last_checkpoint_submission_sha256')
    if digest != saved_digest:
        return None  # Retry after the pair of atomic checkpoints agrees.
    rows = []
    by_id = {r['task_id']: r for r in records.get('records', [])}
    for task_id, task in challenges.items():
        attempts = submission.get(task_id, [])
        targets = solutions[task_id]
        if len(targets) != len(task['test']):
            raise RuntimeError('Host target count differs from frozen queries')
        hits = {n: sum(any(q < len(attempts) and
                          attempts[q].get(f'attempt_{k}') == target
                          for k in range(1, n + 1))
                       for q, target in enumerate(targets)) for n in (1, 2)}
        rec = by_id.get(task_id, {})
        rows.append({'task_id': task_id, 'query_count': len(targets),
                     'complete': task_id in by_id,
                     'top1_hits': hits[1], 'top2_hits': hits[2],
                     'error': rec.get('error'), 'record_status': rec.get('status'),
                     'wall_seconds': rec.get('wall_seconds')})
    total = sum(row['query_count'] for row in rows)
    state = {'arm': arm, 'checkpoint_unix': time.time(),
             'elapsed_seconds': time.monotonic() - started,
             'task_count': len(rows), 'query_count': total,
             'complete_tasks': len(by_id), 'task_rows': rows,
             'top1_hits': sum(row['top1_hits'] for row in rows),
             'top2_hits': sum(row['top2_hits'] for row in rows),
             'submission_sha256': digest,
             'labels_used_only_in_host_scorer': True}
    state['top1_rate'] = state['top1_hits'] / total
    state['top2_rate'] = state['top2_hits'] / total
    with (root / f'{arm}-score-curve.jsonl').open('a') as handle:
        handle.write(json.dumps(state) + '\n')
    write(root / f'{arm}-HOST_SCORE.json', state)
    return state


def run_arm(root, plan, arm, solutions):
    folder = root / arm['name']
    folder.mkdir(exist_ok=True)
    if (folder / 'STARTED.json').exists():
        raise RuntimeError('Never overwrite an attempted arm')
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                '--format=csv,noheader'], text=True).strip():
        raise RuntimeError('GPU has an existing compute workload')
    if any(port_open(port) for port in (8086, 8087)):
        raise RuntimeError('A required loopback port is occupied')
    before = time.monotonic()
    budget = plan['startup_inclusive_budget_seconds']
    write(folder / 'STARTED.json', {'unix': time.time(), 'controller_pid': os.getpid(),
                                   'budget_seconds': budget,
                                   'clock': 'before model process launch'})
    write(root / 'STATUS.json', {'status': 'starting', 'arm': arm['name'], 'unix': time.time()})
    server_unit = f"arc-swift-{arm['name']}-20260913.service"
    capture_unit = f"arc-swift-{arm['name']}-capture-20260913.service"
    created = []
    generator = None
    result = {'status': 'failed', 'arm': arm['name']}
    try:
        launch_unit(server_unit, arm['server_arguments'], folder / 'server.log', budget + 60)
        created.append(server_unit)
        while True:
            state = subprocess.check_output(['systemctl', '--user', 'show', server_unit,
                                             '-p', 'ActiveState', '--value'], text=True).strip()
            if state != 'active':
                raise RuntimeError('Model server stopped before ready: ' + state)
            try:
                with urllib.request.urlopen('http://127.0.0.1:8086/health', timeout=2) as response:
                    if json.load(response).get('status') == 'ok':
                        break
            except (OSError, ValueError):
                pass
            if time.monotonic() - before > min(600, budget):
                raise RuntimeError('Server failed its startup gate')
            time.sleep(2)
        write(folder / 'SERVER_READY.json', {'unix': time.time(),
                                            'startup_seconds': time.monotonic() - before})
        with urllib.request.urlopen('http://127.0.0.1:8086/slots', timeout=5) as response:
            slots = json.load(response)
        if len(slots) != plan['concurrency'] or any(s['n_ctx'] < 65536 for s in slots):
            raise RuntimeError('Server did not allocate the frozen slots/context')
        write(folder / 'SLOTS.json', slots)
        capture = [sys.executable, '-u', str(root / 'bundle/scripts/capture_openai_http_traffic.py'),
                   '--listen-port', '8087', '--upstream-port', '8086',
                   '--capture-root', str(folder / 'http_capture'), '--include-usage']
        launch_unit(capture_unit, capture, folder / 'capture.log', budget + 60)
        created.append(capture_unit)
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
            env[name] = '/media/jcole75/8T/arc2026-cache/swift-local-pilot/' + name.lower()
        with (folder / 'pilot.log').open('a') as log:
            generator = subprocess.Popen(arm['generation_arguments'], cwd=root / 'bundle',
                                         env=env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        write(folder / 'GENERATOR.json', {'pid': generator.pid, 'unix': time.time()})
        write(root / 'STATUS.json', {'status': 'running', 'arm': arm['name'],
                                    'unix': time.time(), 'concurrency': plan['concurrency']})
        challenges = load(root / 'bundle/challenges.json')
        while generator.poll() is None and time.monotonic() - before < budget:
            snapshot(root, arm['name'], before, challenges, solutions)
            memory = subprocess.check_output(['nvidia-smi', '--query-gpu=timestamp,memory.used,utilization.gpu',
                                               '--format=csv,noheader'], text=True).strip()
            with (folder / 'gpu-telemetry.csv').open('a') as handle:
                handle.write(memory + '\n')
            time.sleep(min(10, max(.1, budget - (time.monotonic() - before))))
        censored = generator.poll() is None
        if censored:
            generator.send_signal(signal.SIGTERM)
            try:
                generator.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(generator.pid, signal.SIGKILL)
                generator.wait(timeout=5)
        inference = inference_receipt(folder)
        write(folder / 'INFERENCE_VALIDATION.json', inference)
        if not inference['model_score_valid'] and not censored:
            raise RuntimeError('Invalid inference coverage: ' + json.dumps(inference))
        score = snapshot(root, arm['name'], before, challenges, solutions)
        result.update(status='budget_censored' if censored else
                      ('complete' if generator.returncode == 0 else 'failed'),
                      generator_returncode=generator.returncode,
                      score=score, inference_end_seconds=time.monotonic() - before)
        result['inference'] = inference
        if score and not censored and score['complete_tasks'] != len(challenges):
            result.update(status='failed', error='Incomplete terminal inference coverage')
    except BaseException as exc:
        result.update(status='failed', error=repr(exc))
    finally:
        if generator is not None and generator.poll() is None:
            generator.send_signal(signal.SIGTERM)
            try:
                generator.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(generator.pid, signal.SIGKILL)
                generator.wait(timeout=5)
        for unit in reversed(created):
            stop_unit(unit)
        result.update(unix=time.time(), startup_inclusive_seconds=time.monotonic() - before)
        write(folder / 'TERMINAL.json', result)
    if result['status'] == 'failed':
        raise RuntimeError('Arm failed: ' + json.dumps(result))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = load(root / 'PLAN.json')
    if sha(__file__) != plan['controller_sha256']:
        raise RuntimeError('Controller changed after freeze')
    for path, digest in plan['binary_sha256'].items():
        if sha(path) != digest:
            raise RuntimeError('Binary changed: ' + path)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=root / 'bundle', check=True)
    if plan.get('launch_profile'):
        actual_profile = Path('/proc/self/attr/current').read_text().strip()
        if actual_profile != plan['launch_profile']:
            raise RuntimeError('Unexpected sandbox launch profile: ' + actual_profile)
    # Exercise the actual inherited service context before spending model-load time.
    smoke = subprocess.run([sys.executable, str(root / 'bundle/scripts/smoke_arc_rlm_sandbox.py'),
                            '--opencode-bin', '/home/jcole75/.local/bin/opencode'],
                           capture_output=True, text=True, timeout=45)
    write(root / 'SANDBOX_PREFLIGHT.json', {'returncode': smoke.returncode,
          'stdout': smoke.stdout, 'stderr': smoke.stderr,
          'profile': Path('/proc/self/attr/current').read_text().strip()})
    if smoke.returncode:
        raise RuntimeError('Service sandbox preflight failed: ' + smoke.stderr[-1000:])
    # Do not use an unfinished download or a mutable pathname as model identity.
    cache = None
    if plan.get('model_validation_cache'):
        if sha(plan['model_validation_cache']) != plan['model_validation_cache_sha256']:
            raise RuntimeError('Model verification cache changed')
        cache = load(plan['model_validation_cache'])
        if sha(cache['source_receipt']) != cache['source_receipt_sha256']:
            raise RuntimeError('Prior model hash receipt changed')
    for arm in plan['arms']:
        write(root / 'STATUS.json', {'status': 'validating_weights', 'arm': arm['name'],
                                    'unix': time.time()})
        if cache:
            saved = cache['models'][arm['name']]
            stat = Path(arm['model_path']).stat()
            actual = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                      'inode': stat.st_ino, 'device': stat.st_dev}
            if saved['stat'] != actual or saved['sha256'] != arm['model_sha256']:
                raise RuntimeError('Model changed after byte-level verification')
        elif sha(arm['model_path']) != arm['model_sha256']:
            raise RuntimeError('Model hash differs: ' + arm['name'])
    write(root / 'MODEL_HASHES_VERIFIED.json', {'unix': time.time(),
          'validation_cache': plan.get('model_validation_cache'),
          'models': {a['name']: {'path': a['model_path'], 'sha256': a['model_sha256']}
                     for a in plan['arms']}})
    challenges = load(root / 'bundle/challenges.json')
    assert all(set(q) == {'input'} for task in challenges.values() for q in task['test'])
    # This file is never mounted in OpenCode's isolated sandbox.
    solutions = load(plan['host_solutions'])
    write(root / 'CONTROLLER_STARTED.json', {'pid': os.getpid(), 'unix': time.time()})
    try:
        for arm in plan['arms']:
            run_arm(root, plan, arm, solutions)
        write(root / 'TERMINAL.json', {'status': 'complete', 'unix': time.time()})
        write(root / 'STATUS.json', {'status': 'complete', 'unix': time.time()})
    except BaseException as exc:
        write(root / 'TERMINAL.json', {'status': 'failed', 'unix': time.time(), 'error': repr(exc)})
        write(root / 'STATUS.json', {'status': 'failed', 'unix': time.time(), 'error': repr(exc)})
        raise


if __name__ == '__main__':
    main()
