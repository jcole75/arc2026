import json, gzip, os, collections, zlib
S = 'site/data/'
D = '/home/jcole75/arc2026/data/'
items = json.load(open('items.json')); sc = json.load(open('scored.json')); picks = json.load(open('picks.json'))
ch = {'eval': json.load(open(D + 'arc-agi-2_evaluation_challenges.json')), 'train': json.load(open(D + 'arc-agi-2_training_challenges.json'))}
so = {'eval': json.load(open(D + 'arc-agi-2_evaluation_solutions.json')), 'train': json.load(open(D + 'arc-agi-2_training_solutions.json'))}
runs = sorted(sc['runs'], key=lambda r: (r['model'], r['quant'], r['run']))
rid = {r['run']: i for i, r in enumerate(runs)}
# traces -> plain JSON shards (<= ~13 MB), packed per set; one shard holds all traces of an output
shard_of = {}; shards = collections.defaultdict(list); load = collections.Counter(); per_key = collections.defaultdict(list)
for p in picks:
    it = items[p['key']]
    f = ('tr' + p['path']) if p['host'] == 'gh200' else p['path']
    d = json.load(gzip.open(f, 'rt'))
    per_key[p['key']].append({'k': p['key'], 'ok': p['ok'], 'r': rid[p['run']], 'tok': p['tok'], 'fin': p['fin'],
                              'reasoning': d.get('reasoning') or '', 'content': d.get('content') or ''})
LIM = 13_000_000; idx = collections.Counter()
order = sorted(per_key, key=lambda k: (items[k]['set'], items[k]['group'] != 'never', k))
for k in order:
    st = items[k]['set']; size = sum(len(x['reasoning']) + len(x['content']) + 200 for x in per_key[k])
    name = f"{st}{idx[st]}"
    if load[name] + size > LIM and load[name] > 0:
        idx[st] += 1; name = f"{st}{idx[st]}"
    shards[name] += per_key[k]; load[name] += size; shard_of[k] = name
for name, rows in shards.items():
    json.dump(rows, open(S + f'traces_{name}.json', 'w'), separators=(',', ':'))
# tasks
for st in ('eval', 'train'):
    ts = sorted({it['task'] for it in items.values() if it['set'] == st})
    json.dump({t: {'train': ch[st][t]['train'], 'test': [{'input': x['input'], 'output': so[st][t][i]} for i, x in enumerate(ch[st][t]['test'])]} for t in ts},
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
