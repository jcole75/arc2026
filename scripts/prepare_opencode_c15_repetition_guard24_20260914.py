#!/usr/bin/env python3
"""Freeze the audited 24-observation window as a paired guard follow-up."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_RUNS = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_repetition_guard24_20260914_v1'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    target = RUNS / f'{RUN_ID}_prepared'
    if target.exists():
        raise FileExistsError(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    base = json.loads((source / 'PLAN.json').read_text())
    assert base['run_id'] == SOURCE_ID and base['repeated_observation_guard'] is True
    assert base['task_count'] == 30 and base['query_count'] == 43 and base['concurrency'] == 15
    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    module = bundle / 'src/modules/opencode_arc_efficiency.py'
    old = 'def __init__(self, workspace, repeats=6, window=12):'
    new = 'def __init__(self, workspace, repeats=6, window=24):'
    content = module.read_text()
    if content.count(old) != 1:
        raise RuntimeError('guard constructor differs from frozen 12-window source')
    module.write_text(content.replace(old, new, 1))
    compile(module.read_text(), str(module), 'exec')
    remote = REMOTE_RUNS / RUN_ID
    plan = json.loads(json.dumps(base))
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-rlm27-ctx65-disjoint30-c15-repetition24-20260914',
        'predecessor': str(REMOTE_RUNS / SOURCE_ID),
        'source_run_id': SOURCE_ID, 'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'repeated_observation_guard_window': 24,
        'repeated_observation_guard_policy': 'six identical completed observations in the last 24, reset on solver.py mutation; one same-session reasoning recovery, then return preserved candidate',
        'purpose': 'Compare audited 24-observation guard against matched 12-observation guard and frozen no-guard control.',
        'comparison_scope': 'Same base weights, vLLM image, prompt, panel/order/seed, c15, 65k context, 3600s clock and guard recovery; only observation window changes from 12 to 24.',
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').unlink()
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*')) if path.is_file()
    ))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    import run_rlm_vision_pair as pair
    from run_opencode_fixed_run_budget import validate_bundle

    pair.validate_public_inputs(plan, bundle)
    generation = pair.generation_command(plan, plan['arms'][0], remote / 'text', remote / 'bundle')
    original = pair.generation_command(base, base['arms'][0],
                                       Path(base['remote_output']) / 'text',
                                       Path(base['remote_bundle']))
    expected = [word.replace(str(REMOTE_RUNS / SOURCE_ID), str(remote)) for word in original]
    if generation != expected:
        raise RuntimeError('generation command differs beyond run paths')
    validate_bundle(bundle)
    receipt = {
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'guard12_source_sha256': sha(source / 'src/modules/opencode_arc_efficiency.py'),
        'guard24_source_sha256': sha(module),
        'generation_argv': generation, 'query_labels_deployed': False,
    }
    (target / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RUN_ID, 'prepared', receipt['manifest_sha256'])


if __name__ == '__main__':
    main()
