import json, re, hashlib, collections
EVS = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
TRS = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_training_solutions.json'))
EXCLUDE = [('dory', 'different model (Dory 4B)'), ('fastmtp', '0.8B rehearsal model'), ('promptopt/27b', 'local copy of a GH200 run'), ('promptopt/', 'Codex prompt-optimisation runs'),
           ('second_guess', 'follow-ups on answers copied from another run'), ('followup_', 'follow-up only, no answers kept'),
           ('feedback_replay', 'privileged answer feedback (oracle)'), ('opsd_feedback', 'privileged answer feedback (oracle)'),
           ('/generation/', 'OPSD generation with privileged feedback'), ('lab_single_item', 'no answers kept'),
           ('kaggle_canary', 'Kaggle visible canary (4 tasks, no-think)'), ('kernels/', 'Kaggle visible canary (4 tasks, no-think)'),
           ('c28-', 'Kaggle LoRA speed canary'), ('nvarc_v2_pool', 'NVARC synthetic pool: no answer key found'),
           ('admission_l4pool', 'in progress'), ('half_panel', 'subset copy of the gate run'), ('_aborted', 'aborted (1 record)'),
           ('/plateau', 'diagnostic fragment'), ('c_true_bf16', 'broken serving config (median 394 tokens, 0/172)')]
def classify(run):
    r = run.lower()
    for k, why in EXCLUDE:
        if k in r: return None, why
    if 'flashnext' in r or 'reference_flashnext' in r or 'c19c_' in r:
        prune = next((f'prune{p}' for p in ('375', '12', '25', '50') if f'prune{p}' in r), 'unpruned')
        prune = {'prune375': 'prune37.5'}.get(prune, prune)
        q = 'NVFP4 (BF16 PLE, vast L4)' if 'c19c' in r else 'NVFP4'
        return 'Flash-Next', f'{q}, {prune}'
    if any(k in r for k in ('rftr32', 'arm_c1f', 'c1d_fp8', 'c1e_fp8', 'gate4')):
        return '27B fine-tuned', 'LoRA (' + next(k for k in ('rftr32', 'c1f', 'c1d', 'c1e', 'gate4') if k in r) + ')' + (' on FP8' if 'fp8' in r and 'c1' in r else ' on BF16' if 'bf16' in r else '')
    if 'w4a16' in r or 'ar_lmh8' in r: q = 'W4A16 AutoRound'
    elif 'splicee' in r: q = 'splice (NVFP4 + AutoRound mix)'
    elif 'int8a16' in r: q = 'W8A16 (3090, sliding-window attention)'
    elif 'eagle' in r: q = 'FP8 (SGLang + EAGLE)'
    elif 'qwen38-fp8' in r: q = 'FP8'
    elif 'qwen38-bf16' in r or 'direct_low_bf16' in r: q = 'BF16'
    else: q = 'NVFP4'
    return '27B', q
def outputs(rec):
    i = rec['i']
    return [(rec['t'], j) for j in (i if isinstance(i, list) else [i]) if isinstance(j, int)]
def key_set(t):
    return 'eval' if t in EVS else 'train' if t in TRS else None
def sol(t, j):
    s = EVS.get(t) or TRS.get(t)
    return s[j] if s and j < len(s) else None
runs = []
for host, f in (('gh200', 'unsolved_gh200.json'), ('local', 'unsolved_local.json')):
    for r in json.load(open(f)):
        model, q = classify(r['run'])
        runs.append((host, r, model, q))
seen = {}; out_runs = []; excluded = []
for host, r, model, q in runs:
    if model is None:
        excluded.append({'run': r['run'], 'host': host, 'why': q, 'n': r['n']}); continue
    cov = {}
    for rec in r['recs']:
        if rec['err'] or rec['skip']: continue
        for o in outputs(rec):
            if key_set(o[0]) is None or sol(*o) is None: continue
            cov.setdefault(o, []).append(rec)
    if not cov: excluded.append({'run': r['run'], 'host': host, 'why': 'no scorable outputs', 'n': r['n']}); continue
    res = {}
    for (t, j), recs in cov.items():
        grids = []
        if r['sub'].get(t) and j < len(r['sub'][t]):
            row = r['sub'][t][j]; grids += [row.get('attempt_1'), row.get('attempt_2')]
        grids += [x['grid'] for x in recs if x['grid']]
        ok = any(g == sol(t, j) for g in grids if g)
        trs = [n for n in r['traces'] if n.startswith(f'{t}_')]
        res[f'{t}:{j}'] = {'ok': ok, 'tok': max((x['tok'] or 0) for x in recs), 'fin': recs[0]['fin'], 'traces': trs}
    h = hashlib.sha1(json.dumps(sorted((k, v['ok']) for k, v in res.items())).encode() + model.encode()).hexdigest()
    sig = hashlib.sha1(json.dumps({k: (r['sub'].get(k.split(':')[0]) ) for k in sorted(res)}, sort_keys=True).encode()).hexdigest()
    if sig in seen and r['has_sub']:
        excluded.append({'run': r['run'], 'host': host, 'why': 'duplicate of ' + seen[sig], 'n': r['n']}); continue
    if r['has_sub']: seen[sig] = r['run']
    out_runs.append({'run': r['run'], 'host': host, 'path': r['path'], 'model': model, 'quant': q, 'res': res, 'n_cov': len(res)})
json.dump({'runs': out_runs, 'excluded': excluded}, open('scored.json', 'w'))
print(len(out_runs), 'runs kept;', len(excluded), 'excluded')
c = collections.Counter((x['model'], x['quant']) for x in out_runs)
for k, v in sorted(c.items()): print(f'  {k[0]:15} {k[1]:45} {v}')
for e in excluded: print('  EXCL', e['host'], e['run'][:80], '|', e['why'][:70])
