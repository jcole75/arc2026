"""Score harness round 3 (hv-r3: C0_control vs C1_tail_notx) against its pre-registered gate.
Per variant dir (…/v_<name>/ with records.jsonl + submission.json):
  - first pass: four-way outcome per output (correct / incorrect / no grid / capped);
  - attempt_2 reruns = tail records with attempt == 2 and not resumed: n, distinct-from-attempt_1 share, per-try correct,
    no-grid share (anchoring risk);
  - union: outputs whose submission attempt_1 or attempt_2 is correct.
Gate (fnx_harness_rounds_20261025.md, 10-26 13:45): adopt C1 only if distinct share >= C0 + 20 pts, per-try correct >= 0.07,
and union >= C0 + 4/60.
Usage: r3_score.py DIR_OR_PARENT [...]   (a parent is scanned for v_*/ children)"""
import collections
import glob
import json
import os
import sys

SOL = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))


def outcome(grid, finish, task, j):
    if finish == 'length':
        return 'capped'
    if grid is None:
        return 'nogrid'
    return 'correct' if grid == SOL[task][j] else 'incorrect'


def score(d):
    recs = [json.loads(l) for l in open(os.path.join(d, 'records.jsonl')) if l.strip()]
    first = {}
    for r in recs:
        if r.get('tail') or r.get('attempt', 1) != 1 or isinstance(r['test_index'], list):
            continue
        first[(r['task'], r['test_index'])] = r
    fc = collections.Counter(outcome(r.get('grid'), r.get('finish'), *k) for k, r in first.items())
    reruns = [r for r in recs if r.get('tail') and r.get('attempt') == 2 and not r.get('resumed')]
    n = len(reruns)
    distinct = sum(1 for r in reruns if r.get('grid') is not None
                   and r['grid'] != (first.get((r['task'], r['test_index'])) or {}).get('grid'))
    correct = sum(1 for r in reruns if r.get('grid') is not None and r['grid'] == SOL[r['task']][r['test_index']])
    nogrid = sum(1 for r in reruns if r.get('grid') is None)
    notx = sum(1 for r in reruns if r.get('tail_notx'))
    # tail tries of UNANSWERED outputs: resumes by branch (--resume-branches) vs fresh from-scratch reruns (round 4)
    resumes = collections.defaultdict(list)
    for r in recs:
        if r.get('tail') and r.get('resumed'):
            resumes[r.get('resume_branch', 1)].append(r)
    fresh1 = [r for r in recs if r.get('tail') and r.get('attempt') == 1 and not r.get('resumed') and not r.get('branched')]
    ok = lambda r: r.get('grid') is not None and r['grid'] == SOL[r['task']][r['test_index']]
    rate = lambda rows: (sum(map(ok, rows)) / len(rows)) if rows else None
    branches = {b: (len(v), rate(v)) for b, v in sorted(resumes.items())}
    sub = json.load(open(os.path.join(d, 'submission.json')))
    union = a1 = 0
    for k in first:
        s = sub.get(k[0], [])
        s = s[k[1]] if isinstance(s, list) and len(s) > k[1] else {}
        a1 += s.get('attempt_1') == SOL[k[0]][k[1]]
        union += s.get('attempt_1') == SOL[k[0]][k[1]] or s.get('attempt_2') == SOL[k[0]][k[1]]
    return {'outputs': len(first), 'first': dict(fc), 'reruns': n, 'notx_flagged': notx,
            'distinct': distinct / n if n else None, 'per_try_correct': correct / n if n else None,
            'nogrid_share': nogrid / n if n else None, 'union': union, 'attempt_1_correct': a1,
            'resume_branches': branches, 'fresh_second_tries': (len(fresh1), rate(fresh1))}


def main():
    dirs = []
    for p in sys.argv[1:]:
        kids = sorted(glob.glob(os.path.join(p, '**/v_*/records.jsonl'), recursive=True))
        dirs += [os.path.dirname(k) for k in kids] or [p]
    res = {os.path.basename(d.rstrip('/')): score(d) for d in dirs}
    for name, s in res.items():
        f = s['first']
        print(f"{name}: outputs {s['outputs']} | first pass correct {f.get('correct', 0)} incorrect {f.get('incorrect', 0)} "
              f"nogrid {f.get('nogrid', 0)} capped {f.get('capped', 0)} | attempt_2 reruns {s['reruns']} (notx {s['notx_flagged']}): "
              f"distinct {s['distinct'] if s['distinct'] is None else round(s['distinct'], 2)} per-try correct "
              f"{s['per_try_correct'] if s['per_try_correct'] is None else round(s['per_try_correct'], 3)} no-grid "
              f"{s['nogrid_share'] if s['nogrid_share'] is None else round(s['nogrid_share'], 2)} | union {s['union']} (attempt_1 {s['attempt_1_correct']})")
        rb = ', '.join(f"branch{b} n {n} correct/try {None if r is None else round(r, 3)}" for b, (n, r) in s['resume_branches'].items())
        fn, fr = s['fresh_second_tries']
        print(f"    unanswered-output tries: resumes [{rb}] | fresh reruns n {fn} correct/try {None if fr is None else round(fr, 3)}")
    d0 = next((s for n, s in res.items() if 'D0' in n), None)
    d1 = next((s for n, s in res.items() if 'D1' in n), None)
    if d0 and d1:
        b2 = d1['resume_branches'].get(2, (0, None))
        f0 = d0['fresh_second_tries']
        if b2[1] is not None and f0[1] is not None:
            g1 = b2[1] >= 0.06
            g2 = b2[1] >= f0[1] + 0.03
            g3 = d1['union'] >= d0['union']
            print(f"GATE r4: branch-2 resumes n {b2[0]} correct/try {b2[1]:.3f} ({'pass' if g1 else 'fail'} >= 0.06); vs D0 fresh "
                  f"second tries n {f0[0]} {f0[1]:.3f} ({'pass' if g2 else 'fail'} +0.03); union {d1['union']} vs {d0['union']} "
                  f"({'pass' if g3 else 'fail'}) -> {'ADOPT' if g1 and g2 and g3 else 'NOT ADOPTED'}")
    c0 = next((s for n, s in res.items() if n.startswith('v_C0') or n.endswith('C0_control')), None)
    c1 = next((s for n, s in res.items() if 'C1' in n), None)
    if c0 and c1 and c0['distinct'] is not None and c1['distinct'] is not None:
        g1 = c1['distinct'] >= c0['distinct'] + 0.20
        g2 = c1['per_try_correct'] >= 0.07
        g3 = c1['union'] >= c0['union'] + 4
        print(f"GATE: distinct +{(c1['distinct'] - c0['distinct']) * 100:.0f} pts ({'pass' if g1 else 'fail'}), per-try "
              f"{c1['per_try_correct']:.3f} ({'pass' if g2 else 'fail'}), union {c1['union']} vs {c0['union']} "
              f"({'pass' if g3 else 'fail'}) -> {'ADOPT' if g1 and g2 and g3 else 'NOT ADOPTED'}")


if __name__ == '__main__':
    main()
