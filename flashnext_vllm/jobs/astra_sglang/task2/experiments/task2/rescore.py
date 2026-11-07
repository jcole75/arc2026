#!/usr/bin/env python3
"""Rebuild a run's submission from its search records with the harness's own selection (rank_candidates), apply
the same CPU symmetry postprocess, and score locally. Used where a subset run's saved submission was replaced by
the fallback (kaggle_main validated it against all 120 tasks; fixed after K1/E1e)."""
import json, sys, shutil, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arcsolver.grids import fallback, rank_candidates, atomic_json
from arcsolver.equivariance import postprocess

run = Path(sys.argv[1])
tasks_all = json.loads((ROOT / 'data/arc-agi-2_evaluation_challenges.json').read_text())
cfg = json.loads((run / 'run-config.json').read_text())
ids = cfg.get('task_ids') or list(tasks_all)
tasks = {t: {'train': tasks_all[t]['train'], 'test': [{'input': p['input']} for p in tasks_all[t]['test']]} for t in ids}
records = {t: [] for t in tasks}
for p in (run / 'records').glob('*.json'):
    r = json.loads(p.read_text())
    if r.get('task_id') in records:
        records[r['task_id']].append(r)
sub = fallback(tasks)
for t in tasks:
    sub[t] = rank_candidates(tasks[t], records[t])
work = Path(tempfile.mkdtemp())
shutil.copytree(run / 'records', work / 'records')
atomic_json(work / 'submission.json', sub)
summary = postprocess(tasks, work, time.time() + 300)
final = json.loads((work / 'submission.json').read_text())
sol = json.loads((ROOT / 'data/arc-agi-2_evaluation_solutions.json').read_text())
def score(s):
    return sum(1 for t in ids for j, g in enumerate(sol[t]) if g in (s[t][j].get('attempt_1'), s[t][j].get('attempt_2'))), sum(len(sol[t]) for t in ids)
out = {'run': str(run), 'selection_only': score(sub), 'with_symmetry_postprocess': score(final),
       'postprocess': {k: summary[k] for k in ('checked', 'accepted', 'changed_guesses')}}
atomic_json(run.parent / (run.name + '-rescored-submission.json'), final)
print(json.dumps(out))
