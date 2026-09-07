#!/usr/bin/env python3
"""Run the frozen border-case/punctuation wave after the prior eval15 queue."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from coordinate_opencode_board_encodings import SSH, HOST, remote, run, wait_finished, write_new

PRIOR = Path('/media/jcole75/8T/arc2026-runs/opencode-board-encoding-eval15-20260905')
PRIOR_UNIT = 'arc-opencode-encoding-eval15-coordinator-20260905.service'
RUNTIME = '/home/ubuntu/arc2026-staged/opencode-board-encoding-wave2-runtime-20260905'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    args = p.parse_args()
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=args.bundle, check=True)
    run(['mountpoint', '-q', '/media/jcole75/8T'])
    args.archive.mkdir(exist_ok=False)
    write_new(args.archive / 'QUEUED.json', {'waiting_for': PRIOR_UNIT, 'queued_unix': time.time(),
        'plan': json.loads((args.bundle / 'PLAN.json').read_text())})
    deadline = time.monotonic() + 20 * 3600
    while True:
        state = dict(line.split('=', 1) for line in run(['systemctl', '--user', 'show', PRIOR_UNIT,
            '-p', 'ActiveState', '-p', 'Result']).splitlines())
        if state['ActiveState'] in ('inactive', 'failed'):
            if state != {'Result': 'success', 'ActiveState': 'inactive'} or not (PRIOR / 'COMPLETE.json').is_file():
                raise RuntimeError('Prior eval15 did not finish successfully; no new GPU job launched')
            break
        if time.monotonic() >= deadline:
            raise TimeoutError('Prior eval15 still active')
        time.sleep(60)
    for phase, panel, source in [('wave2dev', 'development', 'training'), ('wave2eval', 'confirmation', 'evaluation')]:
        unit = f'arc-opencode-board-encoding-{phase}-20260905.service'
        bundle = f'/home/ubuntu/arc2026-staged/opencode-board-encoding-{phase}-20260905'
        root = f'/lambda/nfs/east-3/arc2026-drm/runs/opencode_board_encoding_{phase}_20260905'
        remote(['test', '!', '-e', root])
        remote(['sudo', 'systemd-run', '--unit=' + unit, '--property=User=ubuntu',
            '--property=RuntimeMaxSec=7h', '--property=TimeoutStopSec=90',
            '--property=StandardOutput=append:' + root + '.service.log',
            '--property=StandardError=append:' + root + '.service.log',
            '/bin/bash', bundle + '/run_opencode_encoding_wave2.sh', bundle, RUNTIME, root, unit])
        wait_finished(unit)
        remote(['test', '-f', root + '/ALL_ARMS_FROZEN'])
        destination = args.archive / panel
        destination.mkdir()
        run(['rsync', '-a', '--bwlimit=10240', '-e', shlex.join(SSH), HOST + ':' + root + '/', str(destination) + '/'])
        specs = [{'name': f'{enc}-r{rep}', 'kind': 'champion', 'replicate': rep,
                  'root': str(destination / f'{enc}-r{rep}')}
                 for rep in (0, 1) for enc in ('digits', 'border_case', 'punctuation')]
        write_new(destination / 'runs.json', specs)
        commands = [
            [sys.executable, str(args.bundle / 'score_opencode_cutoff_snapshots.py'), '--runs', str(destination / 'runs.json'),
             '--split', str(args.bundle / panel / 'split_manifest.json'), '--panel', panel,
             '--solutions', f'/home/jcole75/arc2026/data/arc-agi-2_{source}_solutions.json', '--output', str(destination / 'scores.json')],
            [sys.executable, str(args.bundle / 'assess_opencode_board_encodings.py'), '--scores', str(destination / 'scores.json'),
             '--runs', str(destination / 'runs.json'), '--challenges', str(args.bundle / panel / 'challenges.json'),
             '--runner', str(args.bundle / 'opencode_arc_runner.py'), '--output', str(destination / 'assessment.json')]]
        for command, name in zip(commands, ('scoring.log', 'assessment.log')):
            with (destination / name).open('x') as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        # Both candidates were fixed before wave 2. No quality-based edits or
        # filtering between training-source screening and evaluation transfer.
    write_new(args.archive / 'COMPLETE.json', {'status': 'WAVE2_SCREEN_AND_EVAL15_ASSESSED',
        'promoted': False, 'scope': 'exploratory fresh training16 plus reused evaluation15; no independent confirmation claim'})


if __name__ == '__main__':
    main()
