#!/usr/bin/env python3
"""Frozen four-replica 9B L4 training-panel runtime experiment."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path('/workspace/arc-l4-debug')
BUNDLE = ROOT / 'bundle'
MODEL = Path('/workspace/models/Qwen3.5-9B-UD-Q4_K_XL.gguf')
EXPECTED_SIZE = 5966095584
EXPECTED_SHA = '6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293'
RUNTIME = Path('/workspace/arc-runtime')


def save(name, value):
    path = ROOT / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    servers = []
    logs = []
    started = None
    try:
        save('STATUS.json', {'status': 'waiting_for_model', 'pid': os.getpid()})
        download_deadline = time.time() + 1200
        part = MODEL.with_suffix('.gguf.part')
        while not MODEL.exists():
            if part.exists() and part.stat().st_size == EXPECTED_SIZE:
                with part.open('rb') as handle:
                    digest = hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else None
                if digest is None:
                    h = hashlib.sha256()
                    with part.open('rb') as handle:
                        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                            h.update(chunk)
                    digest = h.hexdigest()
                if digest != EXPECTED_SHA:
                    raise RuntimeError('Model checksum mismatch')
                part.rename(MODEL)
                save('MODEL_VERIFIED.json', {'path': str(MODEL), 'bytes': EXPECTED_SIZE, 'sha256': digest})
                break
            if time.time() > download_deadline:
                raise TimeoutError('Model download did not complete in 20 minutes')
            time.sleep(5)
        started = time.time()
        for gpu in range(4):
            command = [str(RUNTIME / 'llama-server'), '-m', str(MODEL), '--alias', 'qwen35-9b-l4',
                       '--host', '127.0.0.1', '--port', str(8001 + gpu), '-ngl', '999',
                       '-c', '262144', '-np', '4', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0',
                       '-b', '2048', '-ub', '512', '--jinja', '--reasoning-format', 'deepseek',
                       '--reasoning-budget', '24576', '--metrics']
            log = (ROOT / f'server-{gpu}.log').open('w'); logs.append(log)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), LD_LIBRARY_PATH=str(RUNTIME))
            servers.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
            save(f'server-{gpu}.json', {'pid': servers[-1].pid, 'command': command, 'gpu': gpu})
        endpoints = [f'http://127.0.0.1:{8001 + gpu}' for gpu in range(4)]
        pending = set(endpoints)
        while pending:
            if any(p.poll() is not None for p in servers):
                raise RuntimeError('A model server exited during startup; inspect server logs')
            for endpoint in list(pending):
                try:
                    with urllib.request.urlopen(endpoint + '/health', timeout=2) as response:
                        if response.status == 200:
                            pending.remove(endpoint)
                except Exception:
                    pass
            if time.time() - started > 300:
                raise TimeoutError('Server startup exceeded 300 seconds')
            time.sleep(2)
        save('STATUS.json', {'status': 'running', 'pid': os.getpid(), 'started_unix': started,
                            'startup_seconds': time.time() - started, 'replicas': 4,
                            'concurrency': 15, 'slots_per_replica': 4,
                            'provenance': 'Frozen 15 public-training tasks; query labels absent'})
        command = ['python3', '-u', str(BUNDLE / 'scripts/run_arc_visual_pseudocode_pair.py'),
                   '--challenges', str(BUNDLE / 'challenges.json'), '--output', str(ROOT / '9b_text'),
                   '--base-url', endpoints[0], '--base-urls', ','.join(endpoints),
                   '--model-id', 'qwen35-9b-l4', '--concurrency', '15', '--started-unix', str(started),
                   '--budget', '1380', '--sandbox-network-mode', 'proot',
                   '--proot-bin', str(RUNTIME / 'proot'), '--proot-lib-dir', str(RUNTIME),
                   '--sandbox-python-bin', '/usr/bin/python3']
        save('COMMAND.json', command)
        result = subprocess.run(command, cwd=BUNDLE, timeout=max(1, started + 1410 - time.time()))
        if result.returncode:
            raise RuntimeError(f'Pipeline exited {result.returncode}')
        save('STATUS.json', {'status': 'complete', 'seconds': time.time() - started})
    except Exception as exc:
        save('STATUS.json', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                            'seconds': time.time() - started if started else None})
        raise
    finally:
        for server in servers:
            if server.poll() is None:
                server.terminate()
        for server in servers:
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill(); server.wait()
        for log in logs:
            log.close()
        (ROOT / 'TERMINAL').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
