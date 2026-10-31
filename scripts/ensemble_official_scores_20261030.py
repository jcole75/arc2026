import sys, random, statistics, json
sys.path.insert(0, '/home/jcole75/arc2026/scripts')
import ensemble_policy_eval_lattice as E
mains = E.pool()
pols = {'Current entry (A: 3 attempts + follow-ups)': E.POLICIES['A-like: 3 attempts + follow-ups, vote, shortest first'],
        '4 attempts, vote, stop on agree, no follow-ups': E.POLICIES['4 attempts, vote, stop on agree, shortest first'],
        '1 attempt + follow-up': E.POLICIES['1 attempt + follow-up'],
        'Cap 56k, no resume': E.POLICIES['4 att vote agree-stop sf + cap 56k no resume']}
budgets = [45, 60, 85, 100, 120, 150]
out = {}
for name, pol in pols.items():
    row = []
    for b in budgets:
        rng = random.Random(7 + b)
        res = [E.simulate(mains, b * 1000, pol, rng) for _ in range(150)]
        items = sorted(100 * r[0] / 172 for r in res); macro = sorted(r[2] for r in res)
        row.append(dict(b=b, item=statistics.mean(items), macro=statistics.mean(macro),
                        macro_lo=macro[int(.05 * len(macro))], macro_hi=macro[int(.95 * len(macro)) - 1]))
    out[name] = row
    print(name); print('  ' + '  '.join(f"{r['b']}k: {r['macro']:.1f}% [{r['macro_lo']:.0f}-{r['macro_hi']:.0f}] (per-output {r['item']:.1f}%)" for r in row))
json.dump(out, open('/tmp/official_scores.json', 'w'), indent=1)
