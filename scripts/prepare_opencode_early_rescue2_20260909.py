#!/usr/bin/env python3
"""Freeze a single-change earlier-rescue experiment; never dispatch inference."""
from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import time

ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
SOURCE = ARCHIVE / 'opencode_original_current_source_random15_20260909_schedule_revision_terminal/bundle'
RUN_ID = 'opencode_original_early_rescue2_random15_20260909'
REMOTE = '/lambda/nfs/east-3/arc2026-drm'


def prepare():
    if not Path('/media/jcole75/8T').is_mount():
        raise RuntimeError('Required artifact volume is not mounted')
    root = ARCHIVE / RUN_ID
    bundle = root / 'bundle'
    if root.exists():
        raise RuntimeError('Refusing to replace a prepared experiment')
    entries = []
    for line in (SOURCE / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(None, 1)
        name = name.lstrip('*')
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe source manifest path')
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == digest
        entries.append(name)
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns('__pycache__'))
    plan = json.loads((bundle / 'PLAN.json').read_text())
    old_bundle, old_output = plan['remote_bundle'], plan['remote_output']
    def remap(value):
        if isinstance(value, str):
            return value.replace(old_bundle, f'{REMOTE}/bundles/{RUN_ID}').replace(old_output, f'{REMOTE}/runs/{RUN_ID}')
        if isinstance(value, list):
            return [remap(item) for item in value]
        if isinstance(value, dict):
            return {key: remap(item) for key, item in value.items()}
        return value
    plan = remap(plan)
    for key in ('local_dispatch_gate', 'scheduling_revision'):
        plan.pop(key, None)
    plan.update(run_id=RUN_ID, experiment=RUN_ID,
                container='arc-original-early-rescue2-20260909',
                predecessor=f'{REMOTE}/runs/opencode_original_current_source_random15_seed09_20260909_seedfix1',
                predecessor_success_marker='TERMINAL',
                predecessor_failure_policy='continue_independent_after_terminal',
                external_budget_seconds=2100,
                prepared_unix=time.time(), dispatch_status='prepared_not_dispatched')
    plan['treatment'] = {
        'name': 'earlier_existing_no_write_rescue',
        'only_generation_change': '--max-unmodified-solver-steps 6 to 2',
        'trigger': 'Two completed model steps with solver.py byte-identical to initial stub',
        'preserved': '32768 output, xhigh reasoning,1200s initial stage,600s rescue,8 rescue steps; same-session rescue and same training verifier',
        'baseline_run_id': 'opencode_original_current_source_random15_20260909',
        'target_startup_inclusive_seconds': 1049.0468481779099,
        'full_panel_denominator': 15,
        'seed': 20260910,
        'global_budget_policy': '2100s from STARTED; immutable candidates retained; unfinished tasks censored; stop/drain overhead counted',
        'selection_uses_query_labels': False,
        'interpretation': 'Prespecified pilot; no claim that early no-write predicts eventual failure. Score at half-time and full budget; goal requires independent confirmation.'}
    policy = bundle / 'scripts/opencode_matched_eval_policy.py'
    source = policy.read_text()
    marker = '"--max-unmodified-solver-steps",\n        "6",'
    assert source.count(marker) == 1
    policy.write_text(source.replace(marker, '"--max-unmodified-solver-steps",\n        "2",'))
    spec = importlib.util.spec_from_file_location('early_rescue_policy', policy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    command = module.build_generation_command(plan, plan['arms'][0], Path(plan['remote_output'])/'original', Path(plan['remote_bundle']))
    expected = remap(json.loads((SOURCE / 'COMMANDS.json').read_text())['argv'])
    index = expected.index('--max-unmodified-solver-steps') + 1
    assert expected[index] == '6'
    expected[index] = '2'
    assert command == expected
    (bundle / 'COMMANDS.json').write_text(json.dumps({'argv': command}, indent=2)+'\n')
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2)+'\n')
    (bundle / 'SHA256SUMS').write_text(''.join(f'{hashlib.sha256((bundle/name).read_bytes()).hexdigest()}  {name}\n' for name in entries))
    changed = [name for name in entries if (bundle/name).read_bytes() != (SOURCE/name).read_bytes()]
    assert set(changed) == {'PLAN.json', 'COMMANDS.json', 'scripts/opencode_matched_eval_policy.py'}
    receipt = {'run_id': RUN_ID, 'state': 'prepared_pending_budget_wrapper', 'bundle': str(bundle),
               'changed_files': changed, 'command_validated': True, 'generation_delta_only_max_unmodified_steps': True,
               'plan_sha256': hashlib.sha256((bundle/'PLAN.json').read_bytes()).hexdigest(),
               'manifest_sha256': hashlib.sha256((bundle/'SHA256SUMS').read_bytes()).hexdigest()}
    (root/'PREPARATION.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt

if __name__ == '__main__':
    print(json.dumps(prepare(), indent=2))
