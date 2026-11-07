#!/usr/bin/env python3
"""Assemble and launch Task 2 box experiments (4x L4 via tools/boxjobs.py).

  make_job.py build  --name e1 --spec experiments/task2/specs/e1.json --hours 2.5
  make_job.py submit --name e1 --hours 2.5          (checks spend_today_usd against the $50/day cap first)
  make_job.py status --name e1
  make_job.py collect --name e1                     (downloads; scores the holdout locally)

Evaluation solutions never travel: the job carries only the challenge file.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
JOBS = ROOT / 'experiments/task2/jobs'
OUT = ROOT / 'experiments/task2/results'
API = 'https://arc2-jobs-api-rjpdrh53ia-uc.a.run.app'
PREFIX = 'astra-t2-'
CAP = 50.0


def build(name, spec_path, hours):
    out = JOBS / name
    if out.exists():
        shutil.rmtree(out)
    (out / 'data').mkdir(parents=True)
    shutil.copytree(ROOT / 'arcsolver', out / 'arcsolver', ignore=shutil.ignore_patterns('__pycache__'))
    for f in ('run.py', 'driver.py'):
        shutil.copy2(ROOT / 'experiments/task2/box' / f, out / f)
    shutil.copy2(ROOT / 'results-20261105/tools/fast_fetch.py', out / 'fast_fetch.py')
    for f in ('model-files.json', 'draft-files.json'):
        shutil.copy2(ROOT / 'experiments/box-full-12' / f, out / f)
    shutil.copy2(ROOT / 'data/arc-agi-2_evaluation_challenges.json', out / 'data/arc-agi-2_evaluation_challenges.json')
    spec = json.loads(Path(spec_path).read_text())
    spec.setdefault('task_ids', json.loads((ROOT / 'results-20261105/holdout28_task_ids.json').read_text()))
    cfg = json.loads((ROOT / spec.get('config', 'configs/flash_task2.json')).read_text())
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    (out / 'spec.json').write_text(json.dumps(spec, indent=2))
    if spec.get('calibrate', {}).get('enabled'):
        (out / 'replay').mkdir()
        shutil.copy2(ROOT / 'experiments/task2/replay/conversations.json', out / 'replay/conversations.json')
    if spec.get('keep_map'):
        shutil.copy2(ROOT / spec['keep_map_source'], out / spec['keep_map'])
    (out / 'box-allocation.json').write_text(json.dumps({'hours': hours, 'machine': 'l4x4'}))
    bad = [p for p in out.rglob('*') if 'solution' in p.name.lower()]
    if bad:
        raise SystemExit(f'solutions must not travel to the box: {bad}')
    print('built', out, sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e6, 'MB')
    return out


def client():
    sys.path.insert(0, str(ROOT / 'tools'))
    os.environ.setdefault('ARC2JOBS_URL', API)
    from boxjobs import Client
    return Client(API)


def score(path):
    sub = json.loads(Path(path).read_text())
    sol = json.loads((ROOT / 'data/arc-agi-2_evaluation_solutions.json').read_text())
    ids = json.loads((ROOT / 'results-20261105/holdout28_task_ids.json').read_text())
    ids = [t for t in ids if t in sub]
    total = sum(len(sol[t]) for t in ids)
    correct = sum(1 for t in ids for j, g in enumerate(sol[t])
                  if g in (sub[t][j].get('attempt_1'), sub[t][j].get('attempt_2')))
    return correct, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['build', 'submit', 'status', 'collect', 'cancel'])
    ap.add_argument('--name', required=True)
    ap.add_argument('--spec')
    ap.add_argument('--hours', type=float, default=2.5)
    ap.add_argument('--on-demand', action='store_true')
    ap.add_argument('--resume', action='store_true', help='after a Spot preemption, resume with the synced working dir')
    a = ap.parse_args()
    key = PREFIX + a.name
    if a.command == 'build':
        build(a.name, a.spec, a.hours)
        return
    c = client()
    if a.command == 'submit':
        me = c.get('/v1/me')
        price = me['machines']['l4x4']['on_demand_price_per_vm_hour_usd' if a.on_demand else 'price_per_vm_hour_usd']
        cost = (a.hours + 0.25) * price
        print(json.dumps({'spend_today_usd': me['spend_today_usd'], 'this_job_max_usd': round(cost, 2)}))
        if me['spend_today_usd'] + cost > CAP:
            raise SystemExit('The $50/day team cap would be exceeded; not submitting')
        out = JOBS / a.name
        alloc = json.loads((out / 'box-allocation.json').read_text())['hours']
        assert abs(alloc - a.hours) < 1e-6, 'rebuild with the same --hours'
        jid = c.submit_box(key, out, 'run.py', hours=a.hours, machine='l4x4', network=True, resume=a.resume,
                           prefer_us=True, on_demand=a.on_demand, note=f'Astra Task 2 {a.name} (holdout28)')
        print(json.dumps({'key': key, 'job': jid}))
        return
    if a.command == 'cancel':
        print(c.cancel(key))
        return
    st = c.job(key)
    state = st['state']
    shard = (state.get('shards') or [{}])[0]
    print(json.dumps({'status': state.get('status'), 'shard': shard.get('status'), 'cost_usd': state.get('cost_usd'),
                      'preemptions': shard.get('preemptions'), 'attempts': len(shard.get('attempts') or []),
                      'launch_errors': len(shard.get('launch_errors') or []), 'finished_at': state.get('finished_at')}))
    if a.command == 'collect':
        dest = OUT / a.name
        c.download(key, dest, partial=True, gunzip=True)
        subs = sorted(dest.rglob('solve/submission.json'), key=lambda p: p.stat().st_mtime)
        if subs:
            print('holdout score', score(subs[-1]))


if __name__ == '__main__':
    main()
