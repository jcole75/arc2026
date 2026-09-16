#!/usr/bin/env python3
"""One-shot, identity-bound external budget for the already-running early pilot.

This is a documented mid-run intervention, not a preregistered comparison.
The existing controller owns server cleanup. No completion marker is fabricated.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time

ROOT = Path('/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1')
PID = 1259291
START_TICKS = 624084508
PARENT = 854396
BUDGET = 6000
PLAN_SHA = '2c316fdfb6a31329ace885b0d29b54ed0ef1c43ea3d7052c8b89ddf96d543c3a'


def write(name, data):
    target = ROOT / name
    temporary = target.with_suffix(target.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(target)


def identity():
    proc = Path(f'/proc/{PID}')
    fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    argv = (proc / 'cmdline').read_bytes().split(b'\0')
    assert int(fields[19]) == START_TICKS, 'PID reused'
    assert int(fields[1]) == PARENT, 'Unexpected parent'
    assert any(x.endswith(b'/run_nvarc_opencode_fallback.py') for x in argv)
    assert str(ROOT / 'text/pilot/submission.json').encode() in argv
    return {'pid': PID, 'start_ticks': START_TICKS, 'parent': PARENT,
            'argv': [x.decode() for x in argv if x]}


def snapshot(label):
    dest = ROOT / 'external_budget_snapshots' / label
    dest.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in ('submission.json', 'records.json'):
        source = ROOT / 'text/pilot' / name
        if source.exists():
            content = source.read_bytes()
            (dest / name).write_bytes(content)
            hashes[name] = hashlib.sha256(content).hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = ROOT.parent.parent / 'bundles' / ROOT.name / 'PLAN.json'
    assert hashlib.sha256(plan.read_bytes()).hexdigest() == PLAN_SHA
    started = float((ROOT / 'STARTED').read_text())
    receipt = {'schema': 'arc-midrun-external-budget-v1', 'run_id': ROOT.name,
               'decision_unix': time.time(), 'budget_seconds': BUDGET,
               'deadline_unix': started + BUDGET, 'started_unix': started,
               'posthoc_policy': True, 'full_completion_time_available': False,
               'reason': 'Four tasks still had initial empty programs after 80 minutes of solver time; advance independent original baseline.',
               'decision_evidence': 'OBSERVATION_20260909T2150.json',
               'query_scores_used_for_stopping': False,
               'target': identity(), 'plan_sha256': PLAN_SHA}
    if not args.run:
        print(json.dumps(receipt)); return
    assert not (ROOT / 'EXTERNAL_BUDGET_POLICY.json').exists()
    write('EXTERNAL_BUDGET_POLICY.json', receipt)
    while time.time() < receipt['deadline_unix']:
        if (ROOT / 'TERMINAL').exists():
            write('EXTERNAL_BUDGET_RESULT.json', {'status': 'terminal_before_cutoff', 'observed_unix': time.time()})
            return
        time.sleep(min(5, max(0, receipt['deadline_unix'] - time.time())))
    if (ROOT / 'TERMINAL').exists():
        return
    fd = os.pidfd_open(PID)
    try:
        identity()
        intent = {**receipt, 'status': 'budget_stop_requested', 'requested_unix': time.time(),
                  'pre_stop_snapshot_sha256': snapshot('before_stop')}
        write('EXTERNAL_BUDGET_STOP_REQUESTED.json', intent)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
    finally:
        os.close(fd)
    # Existing fallback signal handler stops its owned agent process groups;
    # existing parent writes terminal markers and stops its owned model server.
    while not (ROOT / 'TERMINAL').exists():
        time.sleep(5)
    write('EXTERNAL_BUDGET_RESULT.json', {
        **intent, 'status': 'externally_budget_censored', 'terminal_unix': time.time(),
        'actual_elapsed_seconds': time.time() - started,
        'post_stop_snapshot_sha256': snapshot('after_stop'),
        'natural_completion': (ROOT / 'COMPLETED').exists(),
        'full_panel_denominator': 15, 'unfinished_tasks_are_not_proven_unsolvable': True,
    })


if __name__ == '__main__':
    main()
