#!/usr/bin/env python3
"""Freeze the exact-call recovery arm behind the active seed-2 comparison."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_ROOT = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_20260914_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_20260914_v1'
PREDECESSOR = 'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1'
EXPECTED_SOURCE_MANIFEST = 'c27b78eacc8342a81b74c69a2a55229d5df7faee76be625cc7a6a303c03acdfc'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    target = RUNS / f'{RUN_ID}_prepared'
    if target.exists():
        raise FileExistsError(target)
    if digest(source / 'SHA256SUMS') != EXPECTED_SOURCE_MANIFEST:
        raise ValueError('source loop-recovery manifest changed')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    old = json.loads((source / 'PLAN.json').read_text())
    if not (old['run_id'] == SOURCE_ID and old['seed'] == 20260910
            and old['task_order_seed'] == 20260912 and old['concurrency'] == 15
            and old['external_budget_seconds'] == 3600
            and old['query_labels_deployed'] is False
            and old['repeated_observation_guard'] is True):
        raise ValueError('source comparison contract changed')
    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    remote = REMOTE_ROOT / RUN_ID
    plan = dict(old)
    plan.update({
        'run_id': RUN_ID,
        'experiment': RUN_ID,
        'remote_output': str(remote),
        'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-c15-identified-loop-after-seed2-20260914',
        'predecessor': str(REMOTE_ROOT / PREDECESSOR),
        'dispatch_status': 'prepared_not_dispatched',
        'queue_note': 'Queue wait is outside this arm clock; run only after seed-2 challenge control terminates.',
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').unlink()
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{digest(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*')) if path.is_file()
    ))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    import run_rlm_vision_pair as pair
    from run_opencode_fixed_run_budget import validate_bundle

    pair.validate_public_inputs(plan, bundle)
    command = pair.generation_command(plan, plan['arms'][0], remote / 'text', remote / 'bundle')
    original = pair.generation_command(old, old['arms'][0],
                                       Path(old['remote_output']) / 'text', Path(old['remote_bundle']))
    if command != [word.replace(str(REMOTE_ROOT / SOURCE_ID), str(remote)) for word in original]:
        raise ValueError('inference command changed beyond run identity')
    validate_bundle(bundle)
    receipt = {
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'matched_control_run_id': old['source_run_id'],
        'predecessor_run_id': PREDECESSOR,
        'source_manifest_sha256': EXPECTED_SOURCE_MANIFEST,
        'manifest_sha256': digest(bundle / 'SHA256SUMS'),
        'challenge_sha256': digest(bundle / 'challenges.json'),
        'treatment_module_sha256': digest(bundle / 'src/modules/opencode_arc_efficiency.py'),
        'generation_argv': command, 'query_labels_deployed': False,
        'status': 'prepared_not_dispatched',
    }
    (target / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, sort_keys=True))


if __name__ == '__main__':
    main()
