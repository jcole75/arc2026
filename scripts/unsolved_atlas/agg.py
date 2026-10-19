import json, collections
EVS = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
TRS = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_training_solutions.json'))
A15H = json.load(open('/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_solutions.json'))
A15A = json.load(open('/home/jcole75/arc2026/data/arc-agi-1-5_solutions.json'))
def setof(t): return 'arc15h' if t.endswith('@h100') else 'arc15a' if t.endswith('@a15') else 'eval' if t in EVS else 'train'
def solof(t): b = t.split('@')[0]; return {'arc15h': A15H, 'arc15a': A15A, 'eval': EVS, 'train': TRS}[setof(t)][b]
NV = json.load(open('nvarc_scored.json'))
S = json.load(open('scored.json'))
items = {}
for run in S['runs'] + NV['runs']:
    for k, v in run['res'].items():
        t, j = k.split(':')
        it = items.setdefault(k, {'task': t, 'idx': int(j), 'set': setof(t), 'runs': []})
        it['runs'].append({'run': run['run'], 'model': run['model'], 'quant': run['quant'], 'ok': v['ok'], 'tok': v.get('tok'), 'fin': v.get('fin')})
def grp(s, n):
    if n == 0: return None
    r = s / n
    return 'never' if s == 0 else 'always' if s == n else 'rare' if r <= .25 else 'usually' if r > .75 else 'sometimes'
for k, it in items.items():
    pm = {}
    for m in ('27B', 'Flash-Next', '27B fine-tuned', 'NVARC 4B'):
        rs = [r for r in it['runs'] if r['model'] == m]
        pm[m] = {'n': len(rs), 's': sum(r['ok'] for r in rs)}
    base = [r for r in it['runs'] if r['model'] in ('27B', 'Flash-Next')]
    it['per_model'] = pm; it['n'] = len(base); it['s'] = sum(r['ok'] for r in base); it['group'] = grp(it['s'], it['n'])
    it['n_outputs'] = len(solof(it['task']))
json.dump(items, open('items.json', 'w'))
for st in ('eval', 'train', 'arc15h', 'arc15a'):
    xs = [it for it in items.values() if it['set'] == st and it['n']]
    c = collections.Counter(it['group'] for it in xs); few = sum(1 for it in xs if it['n'] <= 2)
    print(st, 'outputs covered', len(xs), dict(c), 'few-run(<=2)', few)
    nev = [it for it in xs if it['group'] == 'never']
    print('  never, n>=10:', sum(1 for it in nev if it['n'] >= 10), ' n 3-9:', sum(1 for it in nev if 3 <= it['n'] < 10), ' n<=2:', sum(1 for it in nev if it['n'] <= 2))
    print('  never, fine-tune solved:', sum(1 for it in nev if it['per_model']['27B fine-tuned']['s']))
