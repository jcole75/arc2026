import json, gzip, os, collections, zlib
S = 'site/data/'
D = '/home/jcole75/arc2026/data/'
items = json.load(open('items.json')); sc = json.load(open('scored.json')); picks = json.load(open('picks.json'))
nv = json.load(open('nvarc_scored.json')); sc['runs'] = sc['runs'] + nv['runs']; sc['excluded'] = sc['excluded'] + nv['excluded']
ch = {'eval': json.load(open(D + 'arc-agi-2_evaluation_challenges.json')), 'train': json.load(open(D + 'arc-agi-2_training_challenges.json')), 'arc15h': json.load(open(D + 'arc-agi-1-5_eval_set_100_hard_challenges.json')), 'arc15a': json.load(open(D + 'arc-agi-1-5_challenges.json'))}
so = {'eval': json.load(open(D + 'arc-agi-2_evaluation_solutions.json')), 'train': json.load(open(D + 'arc-agi-2_training_solutions.json')), 'arc15h': json.load(open(D + 'arc-agi-1-5_eval_set_100_hard_solutions.json')), 'arc15a': json.load(open(D + 'arc-agi-1-5_solutions.json'))}
runs = sorted(sc['runs'], key=lambda r: (r['model'], r['quant'], r['run']))
rid = {r['run']: i for i, r in enumerate(runs)}
def fmt_prompt(msgs):
    if not isinstance(msgs, list): return ''
    out = []
    for m in msgs:
        c = m.get('content') if isinstance(m, dict) else None
        if isinstance(c, list): c = ' '.join(x.get('text', '') for x in c if isinstance(x, dict))
        out.append(f"[{m.get('role', '?') if isinstance(m, dict) else '?'}]\n{c or ''}")
    return '\n\n'.join(out)
# traces -> plain JSON shards (<= ~13 MB), packed per set; one shard holds all traces of an output
shard_of = {}; shards = collections.defaultdict(list); load = collections.Counter(); per_key = collections.defaultdict(list)
for p in picks:
    it = items[p['key']]
    f = ('tr' + p['path']) if p['host'] == 'gh200' else p['path']
    d = json.load(gzip.open(f, 'rt'))
    per_key[p['key']].append({'k': p['key'], 'ok': p['ok'], 'r': rid[p['run']], 'tok': p['tok'], 'fin': p['fin'],
                              'reasoning': d.get('reasoning') or '', 'content': d.get('content') or '', 'prompt': fmt_prompt(d.get('messages'))})
LIM = 13_000_000; idx = collections.Counter()
order = sorted(per_key, key=lambda k: (items[k]['set'], items[k]['group'] != 'never', k))
for k in order:
    st = items[k]['set']; size = sum(len(x['reasoning']) + len(x['content']) + len(x['prompt']) + 200 for x in per_key[k])
    name = f"{st}{idx[st]}"
    if load[name] + size > LIM and load[name] > 0:
        idx[st] += 1; name = f"{st}{idx[st]}"
    shards[name] += per_key[k]; load[name] += size; shard_of[k] = name
for name, rows in shards.items():
    json.dump(rows, open(S + f'traces_{name}.json', 'w'), separators=(',', ':'))
# tasks
for st in ('eval', 'train', 'arc15h', 'arc15a'):
    ts = sorted({it['task'] for it in items.values() if it['set'] == st})
    json.dump({t: {'train': ch[st][t.split('@')[0]]['train'], 'test': [{'input': x['input'], 'output': so[st][t.split('@')[0]][i]} for i, x in enumerate(ch[st][t.split('@')[0]]['test'])]} for t in ts},
              open(S + f'tasks_{st}.json', 'w'), separators=(',', ':'))
summary = {
  'runs': [{'run': r['run'], 'host': r['host'], 'model': r['model'], 'quant': r['quant'], 'n': r['n_cov'], 's': sum(v['ok'] for v in r['res'].values())} for r in runs],
  'excluded': sc['excluded'],
  'items': [{'k': k, 't': it['task'], 'i': it['idx'], 'no': it['n_outputs'], 'set': it['set'], 'g': it['group'], 'n': it['n'], 's': it['s'],
             'pm': it['per_model'], 'rr': [[rid[x['run']], int(x['ok'])] for x in it['runs']], 'shard': shard_of.get(k),
             'tr': [int(p['ok']) for p in picks if p['key'] == k]} for k, it in sorted(items.items())],
}
json.dump(summary, open(S + 'summary.json', 'w'), separators=(',', ':'))
for f in sorted(os.listdir(S)): print(f, os.path.getsize(S + f))

# distinct model answers per output (all attempts, all counted runs), for the answer view with wrong cells marked
raw = {r['run']: r for f in ('unsolved_gh200.json', 'unsolved_local.json') for r in json.load(open(f))}
nvpath = {}
for l in open('nvarc_local_list.txt'):
    p = l.strip(); p = p if p.startswith('/') else '/media/jcole75/8T/arc2026-runs/' + p[2:]
    nvpath[p.replace('/media/jcole75/8T/arc2026-runs/', '').replace('/home/jcole75/arc2026/', 'repo:')] = p
answers = collections.defaultdict(dict)
for r in runs:
    i = rid[r['run']]
    if r['model'] == 'NVARC 4B':
        sub = json.load(open(nvpath[r['run']])); recgrids = {}
    else:
        rr = raw[r['run']]; sub = rr['sub']; recgrids = collections.defaultdict(list)
        for x in rr['recs']:
            if x['grid']:
                for j in (x['i'] if isinstance(x['i'], list) else [x['i']]): recgrids[(x['t'], j)].append(x['grid'])
    for k in r['res']:
        t, j = k.split(':'); j = int(j); gs = []
        row = sub.get(t.split('@')[0], [])
        if isinstance(row, list) and j < len(row) and isinstance(row[j], dict): gs += [row[j].get('attempt_1'), row[j].get('attempt_2')]
        gs += recgrids.get((t, j), []) if recgrids else []
        seen_here = set()
        for g in gs:
            if not (isinstance(g, list) and g and isinstance(g[0], list)) or g == [[0]]: continue
            key = json.dumps(g, separators=(',', ':'))
            if key in seen_here: continue
            seen_here.add(key)
            a = answers[k].setdefault(key, {'g': g, 'runs': []}); a['runs'].append(i)
for st in ('eval', 'train', 'arc15h', 'arc15a'):
    out = {}
    for k, d in answers.items():
        if items[k]['set'] != st: continue
        t, j = k.split(':'); sol = so[st][t.split('@')[0]][int(j)]
        rows = [{'g': v['g'], 'ok': v['g'] == sol, 'runs': v['runs']} for v in d.values()]
        out[k] = sorted(rows, key=lambda x: (not x['ok'], -len(x['runs'])))
    json.dump(out, open(S + f'answers_{st}.json', 'w'), separators=(',', ':'))
    print('answers', st, len(out), os.path.getsize(S + f'answers_{st}.json'))
