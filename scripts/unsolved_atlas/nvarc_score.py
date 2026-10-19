"""Score NVARC 4B runs (pure NVARC answer files only) on ARC-AGI-2 eval and ARC-AGI-1.5. Writes nvarc_scored.json."""
import json, hashlib, os
D = '/home/jcole75/arc2026/data/'
KEYS = {'eval': json.load(open(D + 'arc-agi-2_evaluation_solutions.json')),
        'arc15h': json.load(open(D + 'arc-agi-1-5_eval_set_100_hard_solutions.json')),
        'arc15a': json.load(open(D + 'arc-agi-1-5_solutions.json'))}
TAG = {'eval': '', 'arc15h': '@h100', 'arc15a': '@a15'}
def panels(p):
    q = p.lower()
    if 'hard11' in q: return ['arc15a']
    if 'arc15' in q: return ['arc15h']
    return ['eval']
H30 = set(json.load(open(D + 'arc2_holdout30_task_ids.json'))['task_ids'])
ROOT = '/media/jcole75/8T/arc2026-runs/'
def classify(p):
    q = p.lower()
    if any(k in q for k in ('t5gemma', 'uno_nvarc', 'overnight_nvarc', 'gh200-experiment-archives', 'infrastructure_invalid', 'kaggle-opencode-standalone',
                            'qwen38-fp8', 'qwen38_kaggle_v23', 'inline-validation', '/visible_output/', '/sources/', 'nvarc_profile/nvarc93k-5e5')):
        return None
    base = os.path.basename(p)
    pure = base in ('nvarc_submission.json', 'nvarc_primary_submission.json') or (base == 'submission.json' and 'nvarc' in q and '/kernels/' not in q and 'nvarc_opencode' not in q)
    if not pure: return None
    if any(k in q for k in ('nvarc93k', 'nvarc_ttt_local3090', 'nvarc_profile', 'ensemble_selection', 'local3090-nvarc')): return '93k checkpoint'
    return 'original (Sorokin)'
runs, seen, excl = [], {}, []
for l in open('nvarc_local_list.txt'):
    p = l.strip(); p = p if p.startswith('/') else ROOT + p[2:]
    v = classify(p)
    if v is None: continue
    try: sub = json.load(open(p))
    except Exception: continue
    res = {}
    for st in panels(p):
        key = KEYS[st]
        for t, rows in sub.items():
            if t not in key or not isinstance(rows, list): continue
            real = [r for r in rows if isinstance(r, dict) and any(r.get(a) not in (None, [[0]]) for a in ('attempt_1', 'attempt_2'))]
            if not real and not ('holdout30' in p.lower() and t in H30): continue
            for j, sol in enumerate(key[t]):
                r = rows[j] if j < len(rows) and isinstance(rows[j], dict) else {}
                res[f'{t}{TAG[st]}:{j}'] = {'set': st, 'ok': any(r.get(a) == sol for a in ('attempt_1', 'attempt_2'))}
    if not res: continue
    sig = hashlib.sha1(json.dumps({k: sub.get(k.split(':')[0].split('@')[0]) for k in sorted(res)}, sort_keys=True).encode()).hexdigest()
    name = p.replace(ROOT, '').replace('/home/jcole75/arc2026/', 'repo:')
    if sig in seen: excl.append({'run': name, 'host': 'local', 'why': 'duplicate NVARC answers of ' + seen[sig], 'n': len(res)}); continue
    seen[sig] = name
    runs.append({'run': name, 'host': 'local', 'model': 'NVARC 4B', 'quant': v, 'res': res, 'n_cov': len(res)})
json.dump({'runs': runs, 'excluded': excl}, open('nvarc_scored.json', 'w'))
from collections import Counter
print(len(runs), 'NVARC runs kept,', len(excl), 'duplicates')
print(Counter((r['quant'], next(iter(r['res'].values()))['set']) for r in runs))
for r in runs: print(f"  {r['quant'][:10]:10} {r['run'][:90]:90} {sum(v['ok'] for v in r['res'].values())}/{r['n_cov']}")
