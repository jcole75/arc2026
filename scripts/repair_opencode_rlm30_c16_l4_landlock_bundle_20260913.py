#!/usr/bin/env python3
"""Create an immutable L4 transport repair after the PRoot/RLM admission failure."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from launch_vast_l4_first_candidate_thinking_repair_20260910 import (
    adapt_runner_argv, validate_bundle,
)


RUNS = Path('/media/jcole75/8T/arc2026-runs')
SOURCE = RUNS / 'opencode_rlm30_c16_l4_verified_20260913'
FAILED = RUNS / 'opencode_rlm30_c16_l4_vast_20260913'
DEST = RUNS / 'opencode_rlm30_c16_l4_landlock_v2_20260913'
RUN_ID = 'opencode_rlm30_c16_l4_vast_20260913_v2'
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4'
RELAY = Path('/home/jcole75/arc2026/src/modules/landlock_rlm_relay_20260908.py')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if DEST.exists() or (RUNS / RUN_ID).exists():
        raise SystemExit('refusing to overwrite a prepared or started run')
    if not (FAILED / 'TERMINAL').is_file():
        raise SystemExit('previous physical attempt has not terminated')
    failure_log = (FAILED / 'runner.log').read_text()
    if (failure_log.count('RLM training context requires isolated sandbox') != 30
            or '"records_used": 0' not in failure_log
            or '"remaining_empty_slots": 86' not in failure_log):
        raise SystemExit('previous run is not the observed 30-task admission failure')
    source_bundle = SOURCE / 'bundle'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source_bundle, check=True)
    source_receipt = json.loads((SOURCE / 'VERIFICATION_RECEIPT.json').read_text())
    if not source_receipt.get('actual_equals_planned'):
        raise SystemExit('GH200 command was not verified')
    if not RELAY.is_file():
        raise SystemExit('transport relay module is missing')
    bundle = DEST / 'bundle'
    shutil.copytree(source_bundle, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    relay_dest = bundle / 'src/modules/landlock_rlm_relay_20260908.py'
    shutil.copy2(RELAY, relay_dest)
    (bundle / 'SHA256SUMS').unlink()
    files = sorted(p for p in bundle.rglob('*') if p.is_file()
                   and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pyo'))
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(bundle)}\n' for p in files))
    frozen = validate_bundle(bundle, expected_run_id=SOURCE_ID)
    remote = '/workspace/arc2026-runs/' + RUN_ID
    adapted = adapt_runner_argv(frozen, remote_bundle=remote + '/bundle', remote_root=remote)
    if (adapted[adapted.index('--concurrency') + 1] != '16'
            or adapted[adapted.index('--sandbox-network-mode') + 1] != 'landlock'
            or '--landlock-rlm-bridge' not in adapted):
        raise SystemExit('adapted L4 command lost concurrency or relay')
    receipt = {
        'schema': 'opencode-rlm30-c16-l4-landlock-transport-v2',
        'source_run_id': SOURCE_ID,
        'source_verified_manifest_sha256': sha(source_bundle / 'SHA256SUMS'),
        'source_gh200_command_sha256': source_receipt['source_command_sha256'],
        'transport_repair': 'stage Landlock RLM relay and enable opt-in bridge',
        'landlock_relay_sha256': sha(relay_dest),
        'verified_manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'adapted_l4_argv': adapted,
        'query_labels_deployed': False, 'provider_dispatched': False,
    }
    (DEST / 'VERIFICATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: receipt[k] for k in (
        'source_run_id', 'transport_repair', 'verified_manifest_sha256',
        'challenge_sha256', 'provider_dispatched')}, sort_keys=True))


if __name__ == '__main__':
    main()
