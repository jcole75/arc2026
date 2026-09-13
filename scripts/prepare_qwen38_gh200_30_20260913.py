#!/usr/bin/env python3
"""Stage immutable, label-free Swift/base 30-task GH200 OpenCode arms."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
SOURCE = ARCHIVE / 'swift_qwen38_27b_gh200_20260913_v1_prepared'
PANEL = ARCHIVE / 'opencode_rlm27_ctx65k_n30_c16_sjf_batch8192_20260913_v1_prepared/bundle'
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
HOST = 'ubuntu@192.222.56.189'
CONTROLLER = Path(__file__).with_name('run_qwen38_gh200_30_20260913.py')
MODELS = {
    'swift': {
        'path': '/lambda/nfs/east-3/arc2026-drm/models/swift_qwen38_27b_gguf_20260913/Swift-Qwen3.8-27B-Q4_K_M.gguf',
        'sha256': 'ad5811e291431bd0de1cec0c4004a5eac98daee9850882edac69a823209e88ab',
        'receipt': '/lambda/nfs/east-3/arc2026-drm/models/swift_qwen38_27b_gguf_20260913/VERIFIED.json',
    },
    'base': {
        'path': '/home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf',
        'sha256': 'bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372',
    },
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def replace_one(argv, flag, value):
    argv = list(argv)
    assert argv.count(flag) == 1, flag
    argv[argv.index(flag) + 1] = str(value)
    return argv


def main(arm: str):
    if arm not in MODELS:
        raise SystemExit('arm must be swift or base')
    run_id = f'qwen38_{arm}_gh200_opencode_n30_c16_hour_20260913_v1'
    remote = REMOTE_BASE / run_id
    dest = ARCHIVE / (run_id + '_prepared')
    if dest.exists():
        raise RuntimeError('Immutable run exists; use a new version')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE / 'bundle', check=True)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=PANEL, check=True)
    old = json.loads((SOURCE / 'PLAN.json').read_text())
    tasks = json.loads((PANEL / 'challenges.json').read_text())
    assert len(tasks) == 30 and sum(len(t['test']) for t in tasks.values()) == 43
    assert all(set(q) == {'input'} for t in tasks.values() for q in t['test'])
    bundle = dest / 'bundle'
    shutil.copytree(SOURCE / 'bundle', bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('challenges.json', 'empty_baseline.json'):
        shutil.copy2(PANEL / name, bundle / name)
    model = MODELS[arm]
    server = replace_one(old['server_arguments'], '--model', model['path'])
    server = replace_one(server, '--parallel', 16)
    server = replace_one(server, '--ctx-size', 16 * 65536)
    server = replace_one(server, '--batch-size', 8192)
    old_root = str(REMOTE_BASE / 'swift_qwen38_27b_gh200_20260913_v1')
    generation = [arg.replace(old_root, str(remote)) for arg in old['generation_arguments']]
    generation = replace_one(generation, '--concurrency', 16)
    assert all(old_root not in item for item in generation)
    assert generation[generation.index('--job-order') + 1] == 'visible-sjf'
    assert generation[generation.index('--context-size') + 1] == '65536'
    assert generation[generation.index('--output-limit') + 1] == '32768'
    assert generation[generation.index('--challenges') + 1] == str(remote / 'bundle/challenges.json')
    assert generation[generation.index('--nvarc-submission') + 1] == str(remote / 'bundle/empty_baseline.json')
    assert generation[generation.index('--base-url') + 1] == 'http://127.0.0.1:8087'
    assert generation[generation.index('--model-id') + 1] == 'qwen38-local-test'
    controller_sha = sha(CONTROLLER)
    plan = dict(old)
    plan.update({
        'run_id': run_id, 'arm': arm, 'purpose': '30-task GH200 Swift/base token and score-time comparison',
        'model_path': model['path'], 'model_sha256': model['sha256'],
        'model_verification_receipt': model.get('receipt', str(remote / 'MODEL_VERIFIED.json')),
        'controller_sha256': controller_sha,
        'server_arguments': server, 'generation_arguments': generation,
        'startup_inclusive_budget_seconds': 3600, 'concurrency': 16,
        'task_count': 30, 'query_count': 43, 'task_ids': list(tasks),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'server_unit': f'arc-qwen38-{arm}-gh200-n30-server-20260913.service',
        'capture_unit': f'arc-qwen38-{arm}-gh200-n30-capture-20260913.service',
        'comparison_scope': 'Matched GH200 GGUF server binary, c16, 65k/slot, one-hour clock, panel, seed, solver and sampling. Different Q4 layouts remain a deployment comparison.',
        'query_labels_deployed': False, 'host_scoring_only': True,
    })
    if arm == 'base':
        remote_hash = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', HOST,
            'sha256sum', model['path']], text=True, timeout=300).split()[0]
        if remote_hash != model['sha256']:
            raise RuntimeError('Base model hash mismatch')
        size = int(subprocess.check_output(['ssh', '-o', 'BatchMode=yes', HOST,
            'stat', '-c', '%s', model['path']], text=True).strip())
        (dest / 'MODEL_VERIFIED.json').write_text(json.dumps({
            'status': 'verified', 'path': model['path'], 'sha256': remote_hash,
            'size': size, 'source': 'pinned existing GH200 model',
        }, indent=2) + '\n')
    (dest / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (dest / 'controller.py').write_bytes(CONTROLLER.read_bytes())
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').unlink()
    files = sorted(p for p in bundle.rglob('*') if p.is_file())
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(bundle)}\n' for p in files))
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, 'mkdir', '-p', str(remote)], check=True)
    upload = [dest / 'PLAN.json', dest / 'controller.py']
    if arm == 'base':
        upload.append(dest / 'MODEL_VERIFIED.json')
    subprocess.run(['rsync', '-a', *(str(p) for p in upload), HOST + ':' + str(remote) + '/'], check=True)
    subprocess.run(['rsync', '-a', str(bundle) + '/', HOST + ':' + str(remote / 'bundle') + '/'], check=True)
    subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST,
        'cd ' + str(remote / 'bundle') + ' && sha256sum -c --quiet SHA256SUMS'], check=True)
    print(json.dumps({'run_id': run_id, 'arm': arm, 'plan_sha256': sha(dest / 'PLAN.json'),
                      'controller_sha256': controller_sha,
                      'bundle_manifest_sha256': sha(bundle / 'SHA256SUMS'),
                      'challenge_sha256': plan['challenge_sha256']}, indent=2))


if __name__ == '__main__':
    main(sys.argv[1])
