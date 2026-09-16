#!/usr/bin/env python3
"""Freeze one label-free admission-order arm from the unguarded c15 control."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_RUNS = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1'
ORDER_RECEIPT = RUNS / 'opencode_harness_selection_public30_admission_orders_seed20260914_v1.json'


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
    order = json.loads(ORDER_RECEIPT.read_text())
    assert base['run_id'] == SOURCE_ID and base.get('job_order') is None
    assert base.get('repeated_observation_guard') is not True
    assert base['concurrency'] == 15 and base['external_budget_seconds'] == 3600
    assert base['task_count'] == order['task_count'] == 30
    assert base['query_count'] == order['query_count'] == 43
    assert order['score_or_outcome_read'] is False and order['selector_fitted'] is False
    assert sha(source / 'challenges.json') == order['challenges_sha256']

    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    # The historical frozen dispatcher predates the opt-in job-order flag.
    # Add only that branch; copying today's whole dispatcher would import
    # unrelated serving and predecessor-policy changes into this comparison.
    dispatcher = bundle / 'scripts/run_rlm_vision_pair.py'
    old = "        return run\n    run = [plan['python'], '-u', str(bundle / 'scripts/run_nvarc_opencode_fallback.py'),"
    new = ("        if plan.get('job_order') is not None:\n"
           "            if plan['job_order'] != 'visible-sjf':\n"
           "                raise ValueError('unsupported matched job order')\n"
           "            run.extend(['--job-order', 'visible-sjf'])\n"
           "        return run\n"
           "    run = [plan['python'], '-u', str(bundle / 'scripts/run_nvarc_opencode_fallback.py'),")
    content = dispatcher.read_text()
    if content.count(old) != 1:
        raise RuntimeError('frozen dispatcher does not match the reviewed insertion point')
    dispatcher.write_text(content.replace(old, new, 1))
    compile(dispatcher.read_text(), str(dispatcher), 'exec')
    remote = REMOTE_RUNS / RUN_ID
    plan = json.loads(json.dumps(base))
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-rlm27-ctx65-disjoint30-c15-visible-sjf-20260914',
        'predecessor': str(REMOTE_RUNS / 'opencode_rlm27_ctx65k_n30_c15_repetition_guard24_20260914_v1'),
        'source_run_id': SOURCE_ID, 'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'job_order': 'visible-sjf',
        'job_order_receipt_sha256': sha(ORDER_RECEIPT),
        'job_order_expected_task_ids': order['orders']['visible_cells_ascending'],
        'purpose': 'Single-factor visible-size admission comparison with the frozen unguarded c15 control.',
        'comparison_scope': 'Same weights, vLLM image, prompt, panel, seed, concurrency, context and 3600s clock; only job order changes.',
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
    import run_nvarc_opencode_fallback as fallback
    from run_opencode_fixed_run_budget import validate_bundle

    pair.validate_public_inputs(plan, bundle)
    challenges = json.loads((bundle / 'challenges.json').read_text())
    jobs = [{'task_id': task_id, 'task_order': index}
            for index, task_id in enumerate(order['orders']['challenge_order'])]
    actual_order = [job['task_id'] for job in fallback.order_jobs(jobs, challenges, policy='visible-sjf')]
    if actual_order != order['orders']['visible_cells_ascending']:
        raise RuntimeError('runner order differs from frozen visible-size receipt')
    generation = pair.generation_command(plan, plan['arms'][0], remote / 'text', remote / 'bundle')
    original = pair.generation_command(base, base['arms'][0],
                                       Path(base['remote_output']) / 'text',
                                       Path(base['remote_bundle']))
    expected = [word.replace(str(REMOTE_RUNS / SOURCE_ID), str(remote)) for word in original]
    expected += ['--job-order', 'visible-sjf']
    if generation != expected:
        raise RuntimeError('generation command differs beyond run paths and job order')
    validate_bundle(bundle)
    receipt = {
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'control_dispatcher_sha256': sha(source / 'scripts/run_rlm_vision_pair.py'),
        'treatment_dispatcher_sha256': sha(dispatcher),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'order_receipt_sha256': sha(ORDER_RECEIPT),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'generation_argv': generation, 'query_labels_deployed': False,
    }
    (target / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RUN_ID, 'prepared', receipt['manifest_sha256'])


if __name__ == '__main__':
    main()
