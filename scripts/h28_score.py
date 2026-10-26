"""Score holdout28 gate runs: per seed solved/47, cap-out rate, mean tokens; pooled; two-seed union. Usage: h28_score.py DIR [DIR]"""
import json, sys, glob, statistics, itertools
sol = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
for root in sys.argv[1:]:
    seeds = {}
    for f in sorted(glob.glob(f'{root}/**/v_H*/records.jsonl', recursive=True)):
        recs = [json.loads(l) for l in open(f)]
        rows = {}
        for r in recs:
            j = r.get('test_index')
            for jj in (j if isinstance(j, list) else [j]):
                rows[(r['task'], jj)] = r
        seeds[f.split('/v_')[1].split('/')[0]] = rows
    print(f'== {root}')
    S = []
    for name, rows in seeds.items():
        solved = sum(1 for (t, j), r in rows.items() if r.get('grid') == sol[t][j] or (isinstance(r.get('grids'), list) and False))
        cap = sum(r.get('finish') == 'length' for r in rows.values())
        tok = [(r.get('usage') or {}).get('completion_tokens', 0) for r in rows.values()]
        S.append((solved, cap / len(rows), statistics.mean(tok)))
        print(f'  {name}: outputs {len(rows)} solved {solved} cap-out {cap}/{len(rows)} ({cap/len(rows):.2f}) mean tokens {statistics.mean(tok)/1e3:.1f}k')
    if S:
        print(f'  pooled: solved mean {statistics.mean(s[0] for s in S):.2f} (per seed {[s[0] for s in S]}), cap-out {statistics.mean(s[1] for s in S):.3f}, tokens {statistics.mean(s[2] for s in S)/1e3:.1f}k')
