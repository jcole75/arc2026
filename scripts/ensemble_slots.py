"""Score fixed attempt-slot policies for an FN + NVARC + DRM ensemble from submission.json files (no selection model).
Policies (per test output; "blank" = missing or [[0]]):
  fn        : FN attempt_1, attempt_2
  merge     : the 41.81 rule: attempt_1 FN (NVARC top if blank); attempt_2 NVARC top if it differs, else FN attempt_2
  drm_s2    : attempt_1 FN (DRM top if blank); attempt_2 DRM top if it differs, else NVARC top (else FN attempt_2)
  drm_agree : attempt_1 FN (NVARC top if blank); attempt_2 NVARC top if it differs, else DRM top
  oracle    : any of FN attempt_1/attempt_2, NVARC top, DRM top
Usage: ensemble_slots.py --fn SUB --drm SUB [--nvarc SUB] [--solutions SOL] [--list]
Outputs are restricted to those present in every given submission."""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument('--fn', required=True)
ap.add_argument('--drm', required=True)
ap.add_argument('--nvarc')
ap.add_argument('--solutions', default='/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json')
ap.add_argument('--list', action='store_true', help='print the outputs each policy wins over `merge`')
a = ap.parse_args()
SOL = json.load(open(a.solutions))


def load(path):
    out = {}
    for t, rows in json.load(open(path)).items():
        if t in SOL and isinstance(rows, list):
            for j, o in enumerate(rows):
                if j < len(SOL[t]) and isinstance(o, dict):
                    out[(t, j)] = (o.get('attempt_1'), o.get('attempt_2'))
    return out


FN, DRM = load(a.fn), load(a.drm)
NV = load(a.nvarc) if a.nvarc else {}
keys = sorted(set(FN) & set(DRM) & (set(NV) if NV else set(FN)))
blank = lambda g: g is None or g == [[0]]
ok = lambda g, k: not blank(g) and g == SOL[k[0]][k[1]]
nv_top = lambda k: NV[k][0] if k in NV else None


def policies(k):
    f1, f2 = FN[k]
    d1 = DRM[k][0]
    n1 = nv_top(k)
    s1 = f1 if not blank(f1) else (n1 if not blank(n1) else d1)
    merge_s2 = n1 if (not blank(n1) and n1 != s1) else f2
    drm_s2 = d1 if (not blank(d1) and d1 != s1) else (n1 if not blank(n1) and n1 != s1 else f2)
    s1d = f1 if not blank(f1) else (d1 if not blank(d1) else n1)
    agree_s2 = n1 if (not blank(n1) and n1 != s1) else d1
    return {'fn': (f1, f2), 'merge': (s1, merge_s2), 'drm_s2': (s1d, drm_s2), 'drm_agree': (s1, agree_s2),
            'oracle': (f1, f2, n1, d1)}


wins = {p: set() for p in ('fn', 'merge', 'drm_s2', 'drm_agree', 'oracle')}
for k in keys:
    for p, grids in policies(k).items():
        if any(ok(g, k) for g in grids):
            wins[p].add(k)
print(f'outputs {len(keys)}' + ('' if NV else ' (no NVARC file: merge == fn)'))
for p, s in wins.items():
    print(f'  {p:10s} {len(s):4d}  ({len(s) / len(keys):.1%})')
fn_wrong = [k for k in keys if not ok(FN[k][0], k)]
print(f"FN attempt_1 incorrect/blank on {len(fn_wrong)}: DRM top correct {sum(ok(DRM[k][0], k) for k in fn_wrong)}, "
      f"NVARC top correct {sum(ok(nv_top(k), k) for k in fn_wrong)}, FN attempt_2 correct {sum(ok(FN[k][1], k) for k in fn_wrong)}")
if a.list:
    for p in ('drm_s2', 'drm_agree'):
        print(f'{p} gains over merge:', sorted(f'{t}:{j}' for t, j in wins[p] - wins['merge']),
              '| losses:', sorted(f'{t}:{j}' for t, j in wins['merge'] - wins[p]))
