#!/usr/bin/env python3
"""Freeze and stage the same Swift pilot on the GH200, with labels kept local."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

LOCAL = Path('/media/jcole75/8T/arc2026-runs')
SOURCE = LOCAL / 'swift_qwen38_27b_local3090_20260913_retry2'
RUN_ID = 'swift_qwen38_27b_gh200_20260913_v1'
DEST = LOCAL / (RUN_ID + '_prepared')
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs') / RUN_ID
REMOTE_HOST = 'ubuntu@192.222.56.189'
MODEL = Path('/lambda/nfs/east-3/arc2026-drm/models/swift_qwen38_27b_gguf_20260913/Swift-Qwen3.8-27B-Q4_K_M.gguf')
RECEIPT = MODEL.parent / 'VERIFIED.json'
SERVER = Path('/home/ubuntu/llama.cpp-dflash2-0b5be7e4/build-cuda-sm90/bin/llama-server')
OPENCODE = Path('/lambda/nfs/east-3/arc2026-drm/opencode-1.18.23-linux-arm64')
CONTROLLER = Path(__file__).with_name('run_swift_qwen38_gh200_20260913.py')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def remote_sha(path):
    output = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', REMOTE_HOST,
                                      'sha256sum', str(path)], text=True)
    return output.split()[0]


def main():
    if DEST.exists():
        raise RuntimeError('Immutable GH200 run already prepared')
    local_plan = json.loads((SOURCE / 'PLAN.json').read_text())
    swift = next(a for a in local_plan['arms'] if a['name'] == 'swift')
    if local_plan['startup_inclusive_budget_seconds'] != 1200:
        raise RuntimeError('Local comparison budget changed')
    src_bundle = SOURCE / 'bundle'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'],
                   cwd=src_bundle, check=True)
    bundle = DEST / 'bundle'
    shutil.copytree(src_bundle, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (bundle / 'PLAN.json').unlink(missing_ok=True)
    (bundle / 'SHA256SUMS').unlink(missing_ok=True)
    local_prefix = str(SOURCE)
    server_args = list(swift['server_arguments'])
    server_args[0] = str(SERVER)
    server_args[server_args.index('--model') + 1] = str(MODEL)
    generator = []
    for value in swift['generation_arguments']:
        value = value.replace(local_prefix + '/swift/pilot/', str(REMOTE) + '/pilot/')
        value = value.replace(local_prefix + '/bundle/', str(REMOTE) + '/bundle/')
        if value == '/home/jcole75/.local/bin/opencode':
            value = str(OPENCODE)
        generator.append(value)
    if str(SOURCE) in json.dumps(generator) or '--concurrency' not in generator:
        raise RuntimeError('Local path remained in frozen generator command')
    if generator[generator.index('--base-url') + 1] != 'http://127.0.0.1:8087':
        raise RuntimeError('Captured inference route changed')
    if generator[generator.index('--concurrency') + 1] != '2':
        raise RuntimeError('Concurrency changed')
    if generator[generator.index('--model-id') + 1] != 'qwen38-local-test':
        raise RuntimeError('Served-model identity changed')
    tasks = json.loads((bundle / 'challenges.json').read_text())
    if len(tasks) != 4 or sum(len(t['test']) for t in tasks.values()) != 8:
        raise RuntimeError('Pilot panel changed')
    if any(set(q) != {'input'} for task in tasks.values() for q in task['test']):
        raise RuntimeError('Query label found in deployed challenge')
    if any('solution' in str(p).lower() for p in bundle.rglob('*') if p.is_file()):
        raise RuntimeError('Potential solution file in bundle')
    plan = {
        'run_id': RUN_ID, 'source_local_run': SOURCE.name,
        'purpose': 'Same four-task Swift OpenCode pilot with GH200 inference',
        'model_path': str(MODEL), 'model_verification_receipt': str(RECEIPT),
        'model_sha256': swift['model_sha256'],
        'server_binary': str(SERVER), 'server_binary_sha256': remote_sha(SERVER),
        'opencode_binary': str(OPENCODE), 'opencode_binary_sha256': remote_sha(OPENCODE),
        'controller_sha256': sha(CONTROLLER),
        'server_arguments': server_args, 'generation_arguments': generator,
        'startup_inclusive_budget_seconds': 1200,
        'concurrency': 2, 'seed': local_plan['seed'],
        'task_ids': list(tasks), 'task_count': len(tasks), 'query_count': 8,
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'query_labels_deployed': False, 'host_scoring_only': True,
        'caveat': 'Native GH200 GGUF serving and ARM OpenCode; not Kaggle four-L4 or identical local runtime.',
    }
    text = json.dumps(plan, indent=2, sort_keys=True) + '\n'
    (DEST / 'PLAN.json').write_text(text)
    (bundle / 'PLAN.json').write_text(text)
    (DEST / 'controller.py').write_bytes(CONTROLLER.read_bytes())
    files = sorted(p for p in bundle.rglob('*') if p.is_file())
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(bundle)}\n' for p in files))
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'],
                   cwd=bundle, check=True)
    receipt = {
        'run_id': RUN_ID, 'source_plan_sha256': sha(SOURCE / 'PLAN.json'),
        'controller_sha256': sha(CONTROLLER),
        'challenge_sha256': plan['challenge_sha256'],
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'host_labels_deployed': False, 'remote_root': str(REMOTE),
    }
    (DEST / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    subprocess.run(['ssh', '-o', 'BatchMode=yes', REMOTE_HOST, 'mkdir', '-p', str(REMOTE)], check=True)
    subprocess.run(['rsync', '-a', str(DEST / 'PLAN.json'), str(DEST / 'controller.py'),
                    REMOTE_HOST + ':' + str(REMOTE) + '/'], check=True)
    subprocess.run(['rsync', '-a', str(bundle) + '/',
                    REMOTE_HOST + ':' + str(REMOTE / 'bundle') + '/'], check=True)
    subprocess.run(['ssh', '-o', 'BatchMode=yes', REMOTE_HOST,
                    'cd ' + str(REMOTE / 'bundle') + ' && sha256sum -c --quiet SHA256SUMS'],
                   check=True)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
