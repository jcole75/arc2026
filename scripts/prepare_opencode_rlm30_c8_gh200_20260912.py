#!/usr/bin/env python3
"""Freeze a matched RLM30 concurrency-8 run behind the live c15 terminal.

The only solver setting changed from the c15 source is concurrency.  This
prepares a new label-free bundle; dispatch is a separate action.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_fc_thinking_repair_n30_seed1846_20260912'
RUN_ID = 'opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912'
SOURCE = BASE / SOURCE_ID
DEST = BASE / RUN_ID
BUNDLE = DEST / 'bundle'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    src = SOURCE / 'bundle'
    if DEST.exists() or not (src / 'SHA256SUMS').is_file():
        raise SystemExit('destination exists or frozen source bundle is missing')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=src, check=True)
    old = json.loads((src / 'PLAN.json').read_text())
    if (old.get('run_id') != SOURCE_ID or old.get('concurrency') != 15 or
            old.get('task_count') != 30 or old.get('budgeted_rlm30') is not True):
        raise SystemExit('source is not the expected frozen c15 public30 run')
    if not (SOURCE / 'STARTED').is_file():
        raise SystemExit('source c15 was never dispatched')
    tasks = json.loads((src / 'challenges.json').read_text())
    if len(tasks) != 30 or any(any(set(q) != {'input'} for q in t['test'])
                               for t in tasks.values()):
        raise SystemExit('challenge panel is not label-free public30')
    BUNDLE.mkdir(parents=True)
    for name in ('src', 'scripts'):
        shutil.copytree(src / name, BUNDLE / name)
    # The frozen command builder validates c15 as a literal.  Change that
    # single guard constant in the cloned bundle so it can emit c8 argv;
    # the command comparison below proves no other solver flag changes.
    policy_path = BUNDLE / 'scripts/opencode_matched_eval_policy.py'
    policy_source = policy_path.read_text()
    if policy_source.count('_CONCURRENCY = 15') != 1:
        raise SystemExit('unexpected command-builder concurrency guard')
    policy_path.write_text(policy_source.replace('_CONCURRENCY = 15', '_CONCURRENCY = 8'))
    for name in ('challenges.json', 'empty_baseline.json'):
        shutil.copy2(src / name, BUNDLE / name)
    plan = dict(old)
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(DEST), 'remote_bundle': str(BUNDLE),
        'container': 'arc-rlm27-fc-tr-n30-c8-20260912',
        'concurrency': 8,
        'predecessor': str(SOURCE), 'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'calibration_parent_run_id': SOURCE_ID,
        'calibration_one_changed_solver_setting': {'concurrency': [15, 8]},
        'budget_note': '3600s from own STARTED, including model startup; same RLM policy and panel as c15',
    })
    if sha(BUNDLE / 'challenges.json') != old['challenge_sha256']:
        raise SystemExit('frozen challenge digest changed')
    (BUNDLE / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    sys.path.insert(0, str(BUNDLE / 'scripts'))
    import run_rlm_vision_pair as pair
    pair.validate_public_inputs(plan, BUNDLE)
    new_command = pair.generation_command(plan, plan['arms'][0], DEST / 'text', BUNDLE)
    old_command = json.loads((SOURCE / 'text/command.json').read_text())
    left, right = list(new_command), list(old_command)
    for flag in ('--challenges', '--nvarc-submission', '--output', '--records-output',
                 '--scratch-root', '--concurrency'):
        left[left.index(flag) + 1] = right[right.index(flag) + 1]
    left[2] = right[2]
    if left != right:
        raise SystemExit('solver command changed beyond paths and concurrency')
    files = sorted(p for p in BUNDLE.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (BUNDLE / 'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(BUNDLE)}\n' for p in files
    ))
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(BUNDLE)
    (DEST / 'PREPARATION_RECEIPT.json').write_text(json.dumps({
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'challenge_sha256': sha(BUNDLE / 'challenges.json'),
        'plan_sha256': sha(BUNDLE / 'PLAN.json'),
        'manifest_sha256': sha(BUNDLE / 'SHA256SUMS'),
        'only_solver_setting_changed': 'concurrency 15 to 8',
        'command_builder_guard_source_sha256': sha(src / 'scripts/opencode_matched_eval_policy.py'),
        'command_builder_guard_clone_sha256': sha(policy_path),
        'query_labels_deployed': False,
        'generation_argv': new_command,
    }, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'run_id': RUN_ID, 'bundle': str(BUNDLE),
                      'plan_sha256': sha(BUNDLE / 'PLAN.json'),
                      'manifest_sha256': sha(BUNDLE / 'SHA256SUMS')}))


if __name__ == '__main__':
    main()
