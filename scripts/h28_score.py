"""Score holdout28 gate runs (RL checkpoint vs base): per seed and pooled, a four-way outcome per reply (solved /
wrong-committed / no-grid stop / capped), mean tokens, the entry value EV2 = solved + 0.16*capped + 0.09*wrong (a capped
first pass is worth its first resume, 0.16 solves/try; a committed wrong answer a rerun, 0.09; research dive 10-26 04:50)
and EV2 per M tokens, plus pairwise FN-FN agreement precision across seeds (--confirm-skip relies on it).
Usage: h28_score.py DIR [DIR ...]   (each DIR holds v_H*/records.jsonl, any depth)
With two or more DIRs, also prints paired per-output solve-rate differences of each DIR against the first (rate over its
seeds), so a broad regression can be told from a few unstable outputs."""
import glob
import itertools
import json
import statistics
import sys

sol = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))


def outcome(r, right):
    if r.get('finish') == 'length':
        return 'capped'
    if r.get('grid') is None:
        return 'nogrid'
    return 'solved' if r.get('grid') == right else 'wrong'


rates = {}
for root in sys.argv[1:]:
    seeds = {}
    for f in sorted(glob.glob(f'{root}/**/v_H*/records.jsonl', recursive=True)):
        rows = {}
        for line in open(f):
            r = json.loads(line)
            j = r.get('test_index')
            for jj in (j if isinstance(j, list) else [j]):
                rows[(r['task'], jj)] = r
        seeds[f.split('/v_')[1].split('/')[0]] = rows
    print(f'== {root}')
    pooled = []
    for name, rows in seeds.items():
        oc = {k: outcome(r, sol[k[0]][k[1]]) for k, r in rows.items()}
        n = len(rows)
        c = {o: sum(v == o for v in oc.values()) for o in ('solved', 'wrong', 'nogrid', 'capped')}
        tok = statistics.mean((r.get('usage') or {}).get('completion_tokens', 0) for r in rows.values())
        ev2 = c['solved'] + 0.16 * c['capped'] + 0.09 * c['wrong']
        pooled.append((c, n, tok, ev2))
        print(f"  {name}: n {n} solved {c['solved']} wrong {c['wrong']} nogrid {c['nogrid']} capped {c['capped']} "
              f"({c['capped'] / n:.2f}) tokens {tok / 1e3:.1f}k EV2 {ev2:.2f} EV2/M {ev2 / (n * tok) * 1e6:.2f}")
    if pooled:
        m = lambda key: statistics.mean(p[0][key] / p[1] for p in pooled)
        tok = statistics.mean(p[2] for p in pooled)
        ev2 = statistics.mean(p[3] for p in pooled)
        n = statistics.mean(p[1] for p in pooled)
        print(f"  pooled: solved {statistics.mean(p[0]['solved'] for p in pooled):.2f} | rates solved {m('solved'):.3f} "
              f"wrong {m('wrong'):.3f} nogrid {m('nogrid'):.3f} capped {m('capped'):.3f} | tokens {tok / 1e3:.1f}k | "
              f"EV2 {ev2:.2f} EV2/M {ev2 / (n * tok) * 1e6:.2f}")
    agree = right = 0
    for a, b in itertools.combinations(seeds.values(), 2):
        for k in set(a) & set(b):
            ga, gb = a[k].get('grid'), b[k].get('grid')
            if ga is not None and gb is not None and ga == gb:
                agree += 1
                right += ga == sol[k[0]][k[1]]
    if agree:
        print(f'  agreement precision across seed pairs: {right}/{agree} = {right / agree:.3f}')
    keys = set().union(*seeds.values()) if seeds else set()
    rates[root] = {k: statistics.mean(rows[k].get('grid') == sol[k[0]][k[1]] for rows in seeds.values() if k in rows)
                   for k in keys}

if len(rates) > 1:
    base_root, base = next(iter(rates.items()))
    for root, cand in list(rates.items())[1:]:
        common = sorted(set(base) & set(cand))
        diff = {k: cand[k] - base[k] for k in common}
        moved = [k for k in common if diff[k] != 0]
        print(f'== paired per-output solve rate, {root} minus {base_root} ({len(common)} outputs)')
        print(f"  mean diff {statistics.mean(diff.values()):+.3f} | up {sum(d > 0 for d in diff.values())} "
              f"down {sum(d < 0 for d in diff.values())} same {sum(d == 0 for d in diff.values())}")
        for k in sorted(moved, key=lambda k: diff[k]):
            print(f'  {k[0]}:{k[1]}  {base[k]:.2f} -> {cand[k]:.2f}  ({diff[k]:+.2f})')
