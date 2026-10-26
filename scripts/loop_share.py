"""Loop share of FN first-pass traces by outcome (dive 10-26 06:50 P2). A loop = a word n-gram with >= 5 alphabetic words
(grid rows excluded) occurring >= R times; strict 30x20, loose 20x10. Loop start = first occurrence of the earliest such
n-gram, in approximate tokens (char offset / chars * completion tokens)."""
import collections, glob, gzip, json, re, sys
sol = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
ALPHA = re.compile(r'[A-Za-z]{2,}')

def loop(text, n, reps):
    words = [(m.start(), m.group()) for m in re.finditer(r'\S+', text)]
    toks = [w for _, w in words]
    first, cnt = {}, collections.Counter()
    for i in range(len(toks) - n + 1):
        g = tuple(toks[i:i + n])
        cnt[g] += 1
        if g not in first:
            first[g] = i
    hits = [first[g] for g, c in cnt.items() if c >= reps and sum(bool(ALPHA.fullmatch(w.strip('.,:;()*'))) for w in g) >= 5]
    return (words[min(hits)][0] if hits else None)

rows = []
for d in sys.argv[1:]:
    recs = {}
    for l in open(f'{d}/records.jsonl'):
        r = json.loads(l)
        if isinstance(r['test_index'], list) or r.get('attempt', 1) != 1 or r.get('chain_step', 0):
            continue
        recs[(r['task'], r['test_index'])] = r
    for (task, j), r in recs.items():
        p = f"{d}/traces/{task}_{j}_a1.json.gz"
        try:
            text = json.load(gzip.open(p))['reasoning'] or ''
        except FileNotFoundError:
            continue
        o = 'capped' if r.get('finish') == 'length' else ('nogrid' if r.get('grid') is None else ('solved' if r['grid'] == sol[task][j] else 'wrong'))
        ct = (r.get('usage') or {}).get('completion_tokens') or 0
        res = {}
        for name, n, reps in (('strict', 30, 20), ('loose', 20, 10)):
            pos = loop(text, n, reps)
            res[name] = None if pos is None else pos / max(1, len(text)) * ct
        rows.append((d.split('/v_')[-1].split('/')[0], o, res))
by = collections.defaultdict(list)
for v, o, res in rows:
    by[o].append(res)
print(f"{len(rows)} traces from {len(sys.argv) - 1} runs")
for o in ('solved', 'wrong', 'nogrid', 'capped'):
    L = by[o]
    if not L:
        continue
    for name in ('strict', 'loose'):
        starts = sorted(x[name] for x in L if x[name] is not None)
        med = starts[len(starts) // 2] / 1e3 if starts else float('nan')
        early = sum(s < 48000 for s in starts)
        print(f"  {o:7s} n {len(L):3d} {name:6s} loop {len(starts):3d} ({len(starts)/len(L):.0%})  start median {med:.1f}k  before 48k {early}")
