#!/usr/bin/env python3
"""Pick RL screen candidates (Lattice 10-30, Jack: "start data screening"): one Concept Forge task per family (train
partition of splits.json only; quarantine_eval_derived never) passing ARC-AGI-2-like structural filters, plus 2 siblings per
family for the pool if the family screens into the 1-3/4 band; and the hard tail of the ARC-AGI-2 training set (largest
grids, no eval-task ids). Writes challenges/solutions JSON + a manifest under OUT."""
import collections, json, sys
from pathlib import Path

C = Path('/media/jcole75/8T/arc2026-data/arc-concept-forge')
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else '/media/jcole75/8T/arc2026-data/rl_screen_20261030')
A = '/home/jcole75/arc2026/data'


def cells(task, ti=0):
    s = sum(len(p['input']) * len(p['input'][0]) + len(p['output']) * len(p['output'][0]) for p in task['train'])
    q = task['test'][ti]['input']
    return s + len(q) * len(q[0])


def ok_shape(task):
    return 2 <= len(task['train']) <= 5 and 500 <= cells(task) <= 3000


assign = json.load(open(C / 'splits.json'))['task_assignments']
per_fam = collections.defaultdict(list)
n = 0
with open(C / 'train_safe/tasks.jsonl') as fh:
    for line in fh:
        n += 1
        r = json.loads(line)
        tid = r['task_id']
        if assign.get(tid) != 'train':
            continue
        fam = tid[4:].rsplit('_', 1)[0]
        if len(per_fam[fam]) >= 3 or not ok_shape(r['task']):
            continue
        per_fam[fam].append((tid, r['task']))
print('scanned', n, 'families with a candidate', len(per_fam), file=sys.stderr)
screen_ch, screen_sol, sib_ch, sib_sol = {}, {}, {}, {}
for fam, items in sorted(per_fam.items()):
    for j, (tid, t) in enumerate(items):
        ch = {'train': t['train'], 'test': [{'input': q['input']} for q in t['test']]}
        sol = [q['output'] for q in t['test']]
        (screen_ch, sib_ch)[j > 0][tid] = ch
        (screen_sol, sib_sol)[j > 0][tid] = sol
# ARC-AGI-2 training hard tail: the largest grids, excluding any id that is also an eval task
ev = json.load(open(f'{A}/arc-agi-2_evaluation_challenges.json'))
tr = json.load(open(f'{A}/arc-agi-2_training_challenges.json'))
trs = json.load(open(f'{A}/arc-agi-2_training_solutions.json'))
a1 = set(json.load(open(f'{A}/arc-agi-1_training_challenges.json')))
cand = [(cells(t), k) for k, t in tr.items() if k not in ev and k not in a1 and 2 <= len(t['train']) <= 6]
cand.sort(reverse=True)
hard = [k for _, k in cand[:300]]
OUT.mkdir(parents=True, exist_ok=True)
for name, obj in (('forge_screen_challenges', screen_ch), ('forge_screen_solutions', screen_sol), ('forge_siblings_challenges', sib_ch),
                  ('forge_siblings_solutions', sib_sol), ('arc2train_hard_challenges', {k: tr[k] for k in hard}),
                  ('arc2train_hard_solutions', {k: trs[k] for k in hard})):
    json.dump(obj, open(OUT / f'{name}.json', 'w'))
json.dump(dict(forge_families=len(screen_ch), forge_siblings=len(sib_ch), arc2train_hard=len(hard), arc1_overlap_excluded=True,
               filters='train partition; 2-5 train pairs; 500-3000 cells; arc2 train: not in arc-1 training, not eval ids, top 300 by cells'),
          open(OUT / 'manifest.json', 'w'), indent=1)
print(json.load(open(OUT / 'manifest.json')))
