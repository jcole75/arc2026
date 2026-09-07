#!/usr/bin/env python3
"""Run the frozen public-evaluation extension after the training-source study."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from coordinate_opencode_board_encodings import SSH, HOST, RUNTIME, remote, run, wait_finished, write_new

PRIOR = Path('/media/jcole75/8T/arc2026-runs/opencode-board-encoding-retry1-v2-20260905')
PRIOR_UNIT = 'arc-opencode-board-encoding-coordinator-retry1-v2-20260905.service'
UNIT = 'arc-opencode-board-encoding-eval15-20260905.service'
REMOTE_BUNDLE = '/home/ubuntu/arc2026-staged/opencode-board-encoding-eval15-20260905'
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs/opencode_board_encoding_eval15_20260905'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    args = p.parse_args()
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=args.bundle, check=True)
    run(['mountpoint', '-q', '/media/jcole75/8T'])
    args.archive.mkdir(exist_ok=False)
    deadline = time.monotonic() + 12 * 3600
    while True:
        raw = run(['systemctl', '--user', 'show', PRIOR_UNIT, '-p', 'ActiveState', '-p', 'Result'])
        state = dict(line.split('=', 1) for line in raw.splitlines())
        if state['ActiveState'] in ('inactive', 'failed'):
            if state != {'Result': 'success', 'ActiveState': 'inactive'} or not (PRIOR / 'COMPLETE.json').is_file():
                raise RuntimeError('Prior study did not finish successfully')
            break
        if time.monotonic() >= deadline:
            raise TimeoutError('Prior study still active')
        time.sleep(60)
    assessment_path = PRIOR / 'development/assessment.json'
    assessment = json.loads(assessment_path.read_text())
    selected = assessment['selected_encoding'] or 'lowercase'
    if selected not in ('lowercase', 'uppercase'):
        raise ValueError('Unknown encoding')
    write_new(args.archive / 'EVAL15_DECISION.json', {
        'selected_encoding': selected,
        'development_qualified': assessment['selected_encoding'] is not None,
        'selection_reason': 'development winner' if assessment['selected_encoding'] else 'predeclared lowercase diagnostic',
        'development_assessment_sha256': hashlib.sha256(assessment_path.read_bytes()).hexdigest(),
        'eval_labels_consumed': False, 'frozen_unix': time.time(),
        'scope': 'public evaluation small-task transfer check; no automatic promotion'})
    remote(['test', '!', '-e', REMOTE_ROOT])
    remote(['sudo', 'systemd-run', '--unit=' + UNIT, '--property=User=ubuntu',
            '--property=RuntimeMaxSec=6h', '--property=TimeoutStopSec=90',
            '--property=StandardOutput=append:' + REMOTE_ROOT + '.service.log',
            '--property=StandardError=append:' + REMOTE_ROOT + '.service.log',
            '/bin/bash', REMOTE_BUNDLE + '/run_opencode_board_encoding_confirmation.sh',
            REMOTE_BUNDLE, RUNTIME, REMOTE_ROOT, UNIT, selected])
    wait_finished(UNIT)
    remote(['test', '-f', REMOTE_ROOT + '/ALL_ARMS_FROZEN'])
    destination = args.archive / 'confirmation'
    destination.mkdir()
    import shlex
    run(['rsync', '-a', '--bwlimit=10240', '-e', shlex.join(SSH),
         HOST + ':' + REMOTE_ROOT + '/', str(destination) + '/'])
    specs = [{'name': f'{enc}-r{rep}', 'kind': 'champion', 'replicate': rep,
              'root': str(destination / f'{enc}-r{rep}')}
             for rep in (0, 1) for enc in ('digits', selected)]
    write_new(destination / 'runs.json', specs)
    commands = [
        [sys.executable, str(args.bundle / 'score_opencode_cutoff_snapshots.py'),
         '--runs', str(destination / 'runs.json'), '--split', str(args.bundle / 'split_manifest.json'),
         '--panel', 'confirmation', '--solutions', '/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json',
         '--output', str(destination / 'scores.json')],
        [sys.executable, str(args.bundle / 'assess_opencode_board_encodings.py'),
         '--scores', str(destination / 'scores.json'), '--runs', str(destination / 'runs.json'),
         '--challenges', str(args.bundle / 'challenges.json'), '--runner', str(args.bundle / 'opencode_arc_runner.py'),
         '--output', str(destination / 'assessment.json')]]
    for command, name in zip(commands, ('scoring.log', 'assessment.log')):
        with (destination / name).open('x') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    result = json.loads((destination / 'assessment.json').read_text())
    write_new(args.archive / 'COMPLETE.json', {
        'status': 'EVAL15_TRANSFER_ASSESSED', 'selected_encoding': selected,
        'paired_gate_passed': result['selected_encoding'] == selected,
        'promoted': False, 'scope': '15 smallest public evaluation tasks outside holdout30; not full evaluation accuracy'})


if __name__ == '__main__':
    main()
