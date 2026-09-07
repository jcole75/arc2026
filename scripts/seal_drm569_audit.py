"""Write a non-overwriting terminal evidence receipt, without GPU use."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from verify_drm569_reproduction_settings import ROOT


def main():
    state = subprocess.check_output(['systemctl', '--user', 'show',
        'arc-drm569-local-reproduction-20260904.service', '-p', 'ActiveState',
        '-p', 'ExecMainStatus'], text=True)
    assert 'ActiveState=inactive' in state and 'ExecMainStatus=0' in state
    audit = json.loads(subprocess.check_output([sys.executable,
        'scripts/audit_drm569_terminal.py'], text=True))
    comparison = json.loads(subprocess.check_output([sys.executable,
        'scripts/compare_drm569_terminal.py'], text=True))
    names = ['COMPLETE', 'GENERATION_COMPLETE', 'OWNER_RESTORED', 'STARTED',
             'plan.json', 'effective_settings.json', 'result.json',
             'submission.json', 'output/run_report.json', 'driver.log',
             'arc-agi_test_challenges.json']
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    receipt = {'status': 'TERMINAL_AUDITED', 'root': str(ROOT),
               'audit': audit, 'comparison': comparison, 'sha256': hashes,
               'scope': 'Hash seal of listed terminal evidence, not every training checkpoint',
               'hidden_score_cause_resolved': False}
    dest = Path('eval_out/drm569_terminal_audit_20260905.json')
    if dest.exists():
        assert json.loads(dest.read_text()) == receipt
    else:
        with dest.open('x') as handle:
            handle.write(json.dumps(receipt, indent=2) + '\n')
    print(dest, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
