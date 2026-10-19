#!/usr/bin/env python3
"""Compact per-run extract: attempted outputs + their submitted grids, record meta, trace names, model/server hints."""
import json, os, sys, re, glob
root, out = sys.argv[1], sys.argv[2]
runs = []
for rec in sorted(glob.glob(root + '/**/records.jsonl', recursive=True)):
    d = os.path.dirname(rec)
    pass
    sub_p = d + '/submission.json'
    try:
        sub = json.load(open(sub_p)) if os.path.exists(sub_p) else None
    except Exception:
        sub = None
    recs = []
    for line in open(rec, errors='ignore'):
        try: r = json.loads(line)
        except Exception: continue
        if not isinstance(r, dict) or 'task' not in r: continue
        u = r.get('usage') or {}
        ti = r.get('test_index')
        recs.append({'t': r['task'], 'i': ti, 'a': r.get('attempt'), 'sg': bool(r.get('second_guess')),
                     'fin': r.get('finish'), 'tok': (u.get('completion_tokens') if isinstance(u, dict) else None),
                     'err': bool(r.get('error')), 'skip': r.get('skipped'), 'mt': r.get('max_tokens'),
                     'grid': r.get('grid') if isinstance(r.get('grid'), list) else None})
    if not recs: continue
    tasks = sorted({r['t'] for r in recs})
    subpart = {t: sub[t] for t in tasks if isinstance(sub, dict) and t in sub}
    meta = {}
    for name in ('models.json', 'TEMPLATE_USED.txt', 'docker_run.out', 'kv_pool.txt'):
        p = d + '/' + name
        if os.path.exists(p): meta[name] = open(p, errors='ignore').read()[:1500]
    for name in ('server.log', 'direct.log', '../server.log', '../docker_run.out'):
        p = os.path.normpath(d + '/' + name)
        if os.path.exists(p):
            txt = open(p, errors='ignore').read(400000)
            meta[name] = '\n'.join(l[:400] for l in txt.splitlines() if re.search(r"(?i)model=|served.model|--model|quantization|kv_cache_dtype|non-default args|Namespace\(", l))[:3000]
    traces = sorted(os.path.basename(x) for x in glob.glob(d + '/traces/*'))
    runs.append({'run': os.path.relpath(d, root), 'path': d, 'n': len(recs), 'recs': recs, 'sub': subpart,
                 'meta': meta, 'traces': traces, 'has_sub': sub is not None})
json.dump(runs, open(out, 'w'))
print(len(runs), 'runs', sum(r['n'] for r in runs), 'records')
