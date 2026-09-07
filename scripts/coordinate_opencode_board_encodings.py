#!/usr/bin/env python3
"""Finish the predeclared GH200 encoding study; query labels stay local."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HOST = 'ubuntu@192.222.56.189'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-i', '/home/jcole75/.ssh/tpu_key']
STAGED = '/home/ubuntu/arc2026-staged/'
REMOTE = '/lambda/nfs/east-3/arc2026-drm/runs/'
RUNTIME = STAGED + 'opencode-board-encoding-runtime-retry1-20260905'


def run(args):
    return subprocess.check_output(args, text=True).strip()


def remote(args):
    return run(SSH + [HOST, shlex.join(args)])


def wait_finished(unit):
    deadline = time.monotonic() + 9 * 3600
    failures = 0
    while time.monotonic() < deadline:
        try:
            state = remote(['systemctl', 'show', unit, '-p', 'ActiveState', '--value'])
            failures = 0
        except subprocess.CalledProcessError:
            failures += 1
            if failures >= 10:
                raise
            time.sleep(60)
            continue
        if state in ('inactive', 'failed'):
            if state != 'inactive' or remote(['systemctl', 'show', unit, '-p', 'Result', '--value']) != 'success':
                raise RuntimeError('generation service failed: ' + unit)
            return
        time.sleep(60)
    raise TimeoutError(unit)


def write_new(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def stage(bundle, archive, panel, encodings, solutions):
    slug = f'opencode_board_encoding_{panel}_retry1_20260905'
    unit = f'arc-opencode-board-encoding-{panel}-retry1-20260905.service'
    wait_finished(unit)
    remote(['test', '-f', REMOTE + slug + '/ALL_ARMS_FROZEN'])
    run(['mountpoint', '-q', '/media/jcole75/8T'])
    destination = archive / panel
    destination.mkdir()
    # Preserve requests and protected fixtures for encoding and label-safety audit.
    run(['rsync', '-a', '--bwlimit=10240', '-e', shlex.join(SSH),
         HOST + ':' + REMOTE + slug + '/', str(destination) + '/'])
    specs = [{'name': f'{enc}-r{rep}', 'kind': 'champion', 'replicate': rep,
              'root': str(destination / f'{enc}-r{rep}')}
             for rep in (0, 1) for enc in encodings]
    write_new(destination / 'runs.json', specs)
    panel_bundle = bundle / panel
    commands = [
        [sys.executable, str(bundle / 'score_opencode_cutoff_snapshots.py'),
         '--runs', str(destination / 'runs.json'), '--split', str(panel_bundle / 'split_manifest.json'),
         '--panel', panel, '--solutions', str(solutions), '--output', str(destination / 'scores.json')],
        [sys.executable, str(bundle / 'assess_opencode_board_encodings.py'),
         '--scores', str(destination / 'scores.json'), '--runs', str(destination / 'runs.json'),
         '--challenges', str(panel_bundle / 'challenges.json'), '--runner', str(bundle / 'opencode_arc_runner.py'),
         '--output', str(destination / 'assessment.json')]]
    for command, log in zip(commands, ('scoring.log', 'assessment.log')):
        with (destination / log).open('x') as out:
            subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
    return json.loads((destination / 'assessment.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bundle', 'archive', 'solutions'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=args.bundle, check=True)
    run(['mountpoint', '-q', '/media/jcole75/8T'])
    args.archive.mkdir()
    dev = stage(args.bundle, args.archive, 'development', ['digits', 'lowercase', 'uppercase'], args.solutions)
    selected = dev['selected_encoding']
    write_new(args.archive / 'DEVELOPMENT_DECISION.json', {
        'selected_encoding': selected,
        'assessment_sha256': hashlib.sha256((args.archive / 'development/assessment.json').read_bytes()).hexdigest(),
        'confirmation_labels_consumed': False})
    if selected is None:
        write_new(args.archive / 'COMPLETE.json', {'status': 'NO_ENCODING_QUALIFIED',
                  'retain': 'digits', 'confirmation_executed': False, 'promoted': False})
        return
    if selected not in ('lowercase', 'uppercase'):
        raise ValueError('invalid selected encoding')
    remote_bundle = STAGED + 'opencode-board-encoding-confirmation-retry1-20260905'
    remote_root = REMOTE + 'opencode_board_encoding_confirmation_retry1_20260905'
    unit = 'arc-opencode-board-encoding-confirmation-retry1-20260905.service'
    remote(['test', '!', '-e', remote_root])
    # Remote confirmation bundle was frozen before any development scores.
    remote(['sudo', 'systemd-run', '--unit=' + unit, '--property=User=ubuntu',
            '--property=RuntimeMaxSec=6h', '--property=TimeoutStopSec=90',
            '--property=StandardOutput=append:' + remote_root + '.service.log',
            '--property=StandardError=append:' + remote_root + '.service.log',
            '/bin/bash', remote_bundle + '/run_opencode_board_encoding_confirmation.sh',
            remote_bundle, RUNTIME, remote_root, unit, selected])
    confirmation = stage(args.bundle, args.archive, 'confirmation', ['digits', selected], args.solutions)
    passed = confirmation['selected_encoding'] == selected
    write_new(args.archive / 'COMPLETE.json', {'status': 'CONFIRMATION_ASSESSED',
              'selected_encoding': selected, 'confirmation_executed': True,
              'paired_gate_passed': passed, 'retain': selected if passed else 'digits',
              'scope': 'GH200 fixed-panel encoding study; no deployment change', 'promoted': False})


if __name__ == '__main__':
    main()
