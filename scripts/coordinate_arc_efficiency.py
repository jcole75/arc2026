#!/usr/bin/env python3
"""Queue the short-budget pseudocode and screening comparison; score locally."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
from coordinate_opencode_board_encodings import SSH, HOST, remote, run, wait_finished, write_new


def score(destination, challenges, solutions_path):
    tasks = json.loads(challenges.read_text())
    arms = [destination / f'{mode}-r{rep}' for rep in (0, 1) for mode in ('fast', 'screened')]
    assert all((a / 'GENERATION_FROZEN').exists() for a in arms)
    source_hashes = {}
    def read(path):
        raw = path.read_bytes()
        source_hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    solutions = read(solutions_path)
    results = {}
    for arm in arms:
        submission = read(arm / 'pilot/submission.json')
        assert set(submission) == set(tasks)
        records = read(arm / 'pilot/records.json')['records']
        assert all(r['audit']['verification_used'] is False and r['audit']['code_executed'] is False for r in records)
        for request_path in (arm / 'pilot/scratch').glob('*/*/request.json'):
            request = read(request_path)
            assert 'tools' not in request and 'functions' not in request
        def points(value):
            totals = [0.0, 0.0]
            for tid, task in tasks.items():
                targets = solutions[tid]
                rows = value.get(tid, [{'attempt_1': [], 'attempt_2': []} for q in task['test']])
                assert len(rows) == len(targets) == len(task['test'])
                totals[0] += sum(row['attempt_1'] == target for row, target in zip(rows, targets)) / len(targets)
                totals[1] += sum(any(row[k] == target for k in ('attempt_1', 'attempt_2')) for row, target in zip(rows, targets)) / len(targets)
            return totals
        started = float((arm / 'GLOBAL_STARTED_UNIX').read_text())
        eligible = []
        for path in (arm / 'publication_observations').glob('*.receipt.json'):
            receipt = read(path)
            if receipt['observed_unix'] <= started + 1800:
                eligible.append((receipt['observed_unix'], path, receipt))
        captured = {}
        if eligible:
            _, path, receipt = max(eligible, key=lambda v: v[0])
            path = path.with_name(path.name.replace('.receipt.json', '.submission.json'))
            captured = read(path)
            assert source_hashes[str(path)] == receipt['submission_sha256']
        totals, final_totals = points(captured), points(submission)
        results[arm.name] = [{'top1': totals[0]/len(tasks), 'top2': totals[1]/len(tasks),
            'final_top1': final_totals[0]/len(tasks), 'final_top2': final_totals[1]/len(tasks),
            'top1_points': totals[0], 'top2_points': totals[1], 'tasks': len(tasks),
            'duplicate_queries': sum(r['duplicate_second'] for r in records),
            'parse_failure_tasks': len({r['task_id'] for r in records if r['parse_errors']})}]
    write_new(destination / 'efficiency_scores.json', {'status': 'EFFICIENCY_FROZEN_SCORED', 'results': results,
        'selected_encoding': None, 'candidate_results': {}, 'comparison_only': True,
        'source_sha256': source_hashes, 'verification_used': False, 'labels_sent_to_gh200': False,
        'timing_semantics': 'final submissions; host publication timestamps, not independent external observation'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    args = p.parse_args()
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=args.bundle, check=True)
    run(['mountpoint', '-q', '/media/jcole75/8T'])
    args.archive.mkdir(exist_ok=False)
    unit = 'arc-pseudocode-coordinator-20260905.service'
    prior = Path('/media/jcole75/8T/arc2026-runs/arc-pseudocode-20260905/COMPLETE.json')
    write_new(args.archive / 'QUEUED.json', {'waiting_for': unit, 'queued_unix': time.time()})
    deadline = time.monotonic()+36*3600
    while True:
        state = dict(line.split('=', 1) for line in run(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '-p', 'Result']).splitlines())
        if state['ActiveState'] in ('inactive', 'failed'):
            if state != {'Result': 'success', 'ActiveState': 'inactive'} or not prior.exists():
                raise RuntimeError('Pseudocode baseline did not finish successfully')
            break
        if time.monotonic() >= deadline:
            raise TimeoutError('Prior pseudocode baseline still active')
        time.sleep(60)
    for phase, panel, source in [('fastdev', 'development', 'training'), ('fasteval', 'confirmation', 'evaluation')]:
        bundle = f'/home/ubuntu/arc2026-staged/opencode-board-encoding-{phase}-20260905'
        root = f'/lambda/nfs/east-3/arc2026-drm/runs/opencode_board_encoding_{phase}_20260905'
        unit = f'arc-opencode-board-encoding-{phase}-20260905.service'
        remote(['test', '!', '-e', root])
        remote(['sudo', 'systemd-run', '--unit='+unit, '--property=User=ubuntu', '--property=RuntimeMaxSec=3h',
            '--property=TimeoutStopSec=90', '--property=StandardOutput=append:'+root+'.service.log',
            '--property=StandardError=append:'+root+'.service.log', '/bin/bash', bundle+'/run_arc_efficiency_panel.sh', bundle, root])
        wait_finished(unit)
        remote(['test', '-f', root+'/ALL_ARMS_FROZEN'])
        destination = args.archive / panel
        destination.mkdir()
        run(['rsync', '-a', '--bwlimit=10240', '-e', shlex.join(SSH), HOST+':'+root+'/', str(destination)+'/'])
        score(destination, args.bundle / panel / 'challenges.json', Path(f'/home/jcole75/arc2026/data/arc-agi-2_{source}_solutions.json'))
    write_new(args.archive / 'COMPLETE.json', {'status': 'EFFICIENCY_SCREENING_STUDY_SCORED', 'promoted': False})


if __name__ == '__main__':
    main()
