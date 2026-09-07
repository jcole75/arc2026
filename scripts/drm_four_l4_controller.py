"""Bounded $5 four-L4 experiment. Cleanup verifies exact rental ownership."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from prepare_drm_g3_airv128_replay import sha
from rent_vast_l4x2_bounded import post_json
from vast_daily_budget_guard import load_env, request_json

REPO = Path('/home/jcole75/arc2026')
ROOT = Path('/media/jcole75/8T/arc2026-runs/drm569_four_l4_integration_20260905')
SOURCE = Path('/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904')
LABEL = 'arc-drm569-four-l4-integration-20260905'
API = 'https://console.vast.ai/api'
REMOTE = '/workspace/drm569-integration'


def token():
    load_env(REPO / '.env')
    return os.environ['VAST_API_KEY']


def instances():
    return request_json(API + '/v1/instances/', token()).get('instances') or []


def cleanup():
    receipt = ROOT / 'rental.json'
    if not receipt.exists():
        return
    lease = json.loads(receipt.read_text())
    found = [x for x in instances() if x['id'] == lease['instance_id']]
    if found:
        assert found[0].get('label') == LABEL, 'Ownership changed; refusing destroy'
        result = post_json(API + f"/v0/instances/{lease['instance_id']}/", token(), {}, method='DELETE')
        assert result.get('success'), result
    assert not any(x['id'] == lease['instance_id'] for x in instances()), 'Destroy not yet confirmed'
    (ROOT / 'DESTROYED').write_text(json.dumps({'instance_id': lease['instance_id'], 'time': time.time()}))


def prepare():
    assert not ROOT.exists(), 'Refuse overwrite'
    ROOT.mkdir()
    bundle = ROOT / 'bundle'; bundle.mkdir()
    prior = json.loads((SOURCE / 'plan.json').read_text())
    for name, digest in prior['runtime_sha256'].items():
        src = SOURCE / 'runtime' / name
        assert sha(src) == digest
        dest = bundle / 'runtime' / name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    challenges = json.loads((SOURCE / 'arc-agi_test_challenges.json').read_text())
    panel = {k: challenges[k] for k in sorted(challenges)[:24]}
    assert all('output' not in q for task in panel.values() for q in task['test'])
    (bundle / 'arc-agi_test_challenges.json').write_text(json.dumps(panel))
    for name in ['drm_four_l4_remote.py', 'audit_drm_multigpu_integration.py', 'drm_submission_coverage.py']:
        shutil.copy2(REPO / 'scripts' / name, bundle / name)
    checkpoint = Path('/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_1600000')
    assert sha(checkpoint) == 'd4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00'
    shutil.copy2(checkpoint, bundle / 'step_1600000')
    hashes = {str(p.relative_to(bundle)): sha(p) for p in bundle.rglob('*') if p.is_file()}
    plan = {'settings': prior['original_user_config'], 'input_hashes': hashes,
            'panel': 'First 24 lexicographic task IDs from frozen dev30; no label-based selection',
            'task_ids': list(panel), 'training_settings_changed': False,
            'purpose': 'Four-GPU concurrency, worker failures and saved-output integration; no score',
            'maximum_dollars': 5, 'lease_hard_seconds': 6900,
            'inconclusive_if_any_gpu_gets_fewer_than_two_groups': True}
    (bundle / 'plan.json').write_text(json.dumps(plan, indent=2))
    print(ROOT, sha(bundle / 'plan.json'))


def run():
    lease = json.loads((ROOT / 'rental.json').read_text())
    start = datetime.fromisoformat(lease['created_at']).timestamp()
    target = None
    ssh = None
    def command(args, timeout=60):
        return subprocess.run(args, check=True, timeout=timeout)
    try:
        while time.time() - start < 600:
            rows = [x for x in instances() if x['id'] == lease['instance_id']]
            assert rows and rows[0].get('label') == LABEL
            row = rows[0]
            if row.get('actual_status') == 'running' and row.get('ssh_port'):
                target = 'root@' + row['ssh_host']
                port = row['ssh_port']
                direct = (row.get('ports') or {}).get('22/tcp') or []
                if direct and row.get('public_ipaddr'):
                    target = 'root@' + row['public_ipaddr']
                    port = direct[0]['HostPort']
                ssh = ['ssh', '-o', 'IdentitiesOnly=yes', '-i', '/home/jcole75/.ssh/vast_ai_ed25519', '-p', str(port),
                       '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ConnectTimeout=15']
                if subprocess.run(ssh + [target, 'true'], timeout=20).returncode == 0:
                    break
            time.sleep(15)
        assert ssh and target, 'Instance not ready'
        (ROOT / 'connection.json').write_text(json.dumps({'target': target, 'ssh': ssh}))
        command(ssh + [target, f'mkdir -p {REMOTE}'])
        import shlex
        transport = shlex.join(ssh)
        command(['rsync', '-az', '-e', transport, str(ROOT / 'bundle') + '/', target + ':' + REMOTE + '/'], 900)
        install = 'python -m pip install --disable-pip-version-check "numpy<2.3" "einops>=0.8" "coolname>=2.2" "pydantic>=2.10,<3" "argdantic>=1.3" "wandb>=0.22" "hydra-core>=1.3" "numba>=0.61" "scipy>=1.15" "PyYAML>=6" "tqdm>=4.66"'
        command(ssh + [target, install], 300)
        remaining = int(6900 - (time.time() - start))
        assert remaining > 5900, 'Setup consumed experiment time budget'
        outcome = subprocess.run(ssh + [target, f'cd {REMOTE} && timeout --kill-after=20 5900 python -u drm_four_l4_remote.py'], timeout=remaining)
        (ROOT / 'remote_exit.json').write_text(json.dumps({'returncode': outcome.returncode}))
    finally:
        try:
            if ssh and target:
                import shlex
                command(['rsync', '-az', '-e', shlex.join(ssh), '--exclude=step_1600000',
                    '--exclude=.step_*', '--exclude=training_state*', '--exclude=data/', '--exclude=adapt/', '--exclude=runtime/',
                    target + ':' + REMOTE + '/', str(ROOT / 'collected') + '/'], 240)
        finally:
            cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'run', 'cleanup'])
    parser.add_argument('--retry1', action='store_true')
    args = parser.parse_args()
    if args.retry1:
        ROOT = ROOT.with_name(ROOT.name + '_retry1')
        LABEL += '-retry1'
    {'prepare': prepare, 'run': run, 'cleanup': cleanup}[args.mode]()
