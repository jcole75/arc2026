#!/usr/bin/env python3
"""Stage, but do not launch, the frozen native-continuation comparison."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from scripts.run_opencode_fixed_run_budget import validate_bundle


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]
RECEIPT = ROOT / 'docs/experiments/opencode_native_continue_pair_preparation_20260914.json'
STAGE_RECEIPT = ROOT / 'docs/experiments/opencode_native_continue_remote_stage_20260914.json'
ROLES = ('control', 'treatment')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote(*argv: str, timeout: int = 45) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True,
                                   timeout=timeout).strip()


def exists(path: str) -> bool:
    return subprocess.run([*SSH, shlex.join(['test', '-e', path])],
                          capture_output=True, timeout=20).returncode == 0


def preflight_local(receipt: dict) -> list[tuple[str, Path, dict]]:
    if (receipt.get('schema') != 'opencode-native-continuation-pair-preparation-v1'
            or receipt.get('status') != 'prepared_not_dispatched_or_scored'
            or receipt.get('query_labels_deployed') is not False
            or receipt.get('only_generation_flag_difference') != '--native-compaction-continue'):
        raise ValueError('frozen preparation receipt changed')
    result = []
    for role in ROLES:
        run_id = receipt[f'{role}_run_id']
        bundle = ARCHIVE / f'{run_id}_prepared/bundle'
        if sha(bundle / 'SHA256SUMS') != receipt[f'{role}_manifest_sha256']:
            raise ValueError(f'{role} manifest changed')
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'],
                       cwd=bundle, check=True, timeout=30)
        validate_bundle(bundle)
        plan = json.loads((bundle / 'PLAN.json').read_text())
        if (plan.get('run_id') != run_id or plan.get('task_count') != 30
                or plan.get('query_count') != 43 or plan.get('concurrency') != 15
                or plan.get('external_budget_seconds') != 3600
                or plan.get('query_labels_deployed') is not False
                or plan.get('native_compaction_continue') is not (role == 'treatment')
                or plan.get('inline_training_feedback') is not False
                or plan.get('remote_bundle') != f'{REMOTE_ROOT}/{run_id}/bundle'):
            raise ValueError(f'{role} plan contract changed')
        result.append((run_id, bundle, plan))
    return result


def main() -> None:
    receipt = json.loads(RECEIPT.read_text())
    arms = preflight_local(receipt)
    staged = []
    for run_id, bundle, plan in arms:
        destination = f'{REMOTE_ROOT}/{run_id}'
        if exists(f'{destination}/STARTED') or exists(f'{destination}/TERMINAL'):
            raise RuntimeError(f'{run_id}: not an unstarted staging target')
        if not exists(f'{destination}/bundle/SHA256SUMS'):
            remote('mkdir', '-p', destination)
            subprocess.run(['scp', '-q', '-r', '-i', KEY, '-o', 'BatchMode=yes',
                            '-o', 'ConnectTimeout=8', str(bundle),
                            f'{HOST}:{destination}/'], check=True, timeout=120)
        remote_manifest = remote('sha256sum', f'{destination}/bundle/SHA256SUMS').split()[0]
        if remote_manifest != receipt[f'{"control" if run_id == receipt["control_run_id"] else "treatment"}_manifest_sha256']:
            raise RuntimeError(f'{run_id}: remote manifest differs')
        report = json.loads(remote('/lambda/nfs/east-3/arc2026-drm/venv/bin/python',
                                   f'{destination}/bundle/scripts/run_opencode_fixed_run_budget.py',
                                   '--bundle', f'{destination}/bundle'))
        if (report.get('status') != 'ready' or report.get('run_id') != run_id
                or report.get('budget_seconds') != 3600
                or report.get('launch_required') != '--run'):
            raise RuntimeError(f'{run_id}: remote bundle not ready')
        source = json.loads(remote('sudo', '-n', 'docker', 'inspect',
                                   plan['source_container']))[0]
        mounts = sorted((m['Source'], m['Destination'], m['Type'])
                        for m in source['Mounts'])
        if (source['Image'] != plan['expected_source_image']
                or source['Config']['Entrypoint'] != ['vllm', 'serve']
                or source['Config']['Cmd'] != plan['expected_source_command']
                or mounts != [tuple(item) for item in plan['expected_source_mounts']]):
            raise RuntimeError(f'{run_id}: source model container changed')
        staged.append({'run_id': run_id, 'remote_bundle': f'{destination}/bundle',
                       'manifest_sha256': remote_manifest,
                       'native_compaction_continue': plan['native_compaction_continue']})
    STAGE_RECEIPT.write_text(json.dumps({
        'schema': 'opencode-native-continuation-remote-stage-v1',
        'status': 'staged_not_dispatched_or_scored',
        'predecessor_run_id': receipt['predecessor_run_id'],
        'query_labels_deployed': False,
        'arms': staged,
    }, indent=2, sort_keys=True) + '\n')
    print(STAGE_RECEIPT)


if __name__ == '__main__':
    main()
