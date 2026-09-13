#!/usr/bin/env python3
"""Freeze a GH200 serving-batch approximation of the measured four-L4 policy."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c16_sjf_disjoint_20260913_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c16_sjf_batch8192_20260913_v1'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = ARCHIVE / f'{SOURCE_ID}_prepared/bundle'
    dest = ARCHIVE / f'{RUN_ID}_prepared'
    bundle = dest / 'bundle'
    remote = REMOTE_BASE / RUN_ID
    if dest.exists():
        raise SystemExit('fresh immutable run ID required')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    previous = json.loads((source / 'PLAN.json').read_text())
    assert previous['run_id'] == SOURCE_ID
    assert previous['concurrency'] == 16
    assert previous['comparison_job_order'] == 'visible-sjf'
    assert previous['root_context_size'] == 65536
    assert previous['external_budget_seconds'] == 3600
    assert previous['task_count'] == 30 and previous['query_count'] == 43
    tasks = json.loads((source / 'challenges.json').read_text())
    assert all(set(query) == {'input'} for task in tasks.values() for query in task['test'])
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    runner = bundle / 'scripts/run_rlm_vision_pair.py'
    text = runner.read_text()
    old = "'--max-num-batched-tokens': '32768'"
    assert text.count(old) == 1
    runner.write_text(text.replace(old, "'--max-num-batched-tokens': '8192'"))
    plan = dict(previous)
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-rlm27-sjf-batch8192-v1-20260913',
        'predecessor': str(REMOTE_BASE / SOURCE_ID),
        'source_run_id': SOURCE_ID, 'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'server_max_num_batched_tokens': 8192,
        'purpose': 'Measure the effect of the L4 serving batch cap on GH200 before physical calibration',
        'comparison_scope': 'Only max-num-batched-tokens changes from 32768 to 8192; same SJF order, panel, seed, model, solver, context/output caps, c16 and charged hour.',
        'comparison_limit': 'A serving-batch approximation, not hardware-equivalent L4x4 or an independent quality confirmation. GH200 retains 40 GiB KV, single-GPU kernels and the existing sandbox.',
        'query_labels_deployed': False, 'query_outputs_on_remote': False,
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    import run_rlm_vision_pair as pair
    pair.validate_public_inputs(plan, bundle)
    actual = pair.generation_command(plan, plan['arms'][0], remote / 'text', remote / 'bundle')
    expected = pair.generation_command(previous, previous['arms'][0],
                                      Path(previous['remote_output']) / 'text',
                                      Path(previous['remote_bundle']))
    assert actual == [arg.replace(str(REMOTE_BASE / SOURCE_ID), str(remote)) for arg in expected]
    (bundle / 'SHA256SUMS').unlink()
    files = sorted(p for p in bundle.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    (bundle / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(bundle)}\n' for p in files))
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(bundle)
    receipt = {'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
               'manifest_sha256': sha(bundle / 'SHA256SUMS'),
               'challenge_sha256': sha(bundle / 'challenges.json'),
               'plan_sha256': sha(bundle / 'PLAN.json'),
               'single_change': 'max-num-batched-tokens 32768 -> 8192',
               'generation_argv_unchanged_except_run_paths': True,
               'query_labels_deployed': False}
    (dest / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
