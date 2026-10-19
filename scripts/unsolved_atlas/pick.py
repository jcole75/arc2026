import json, re
S = json.load(open('scored.json')); items = json.load(open('items.json'))
runinfo = {r['run']: r for r in S['runs']}
PRI = ['flashnext_nvfp4_eval120_gh200_20261014', 'flashnext_nvfp4_eval120_seed2', 'flashnext_prune25_eval120_seed2', 'kaggle_n24fp8_seed2',
       'vllm030_default_full', 'flashnext_prune12_eval120', 'arm_qwen38-fp8', 'chain3_eval120_modelsampling', 'rft_traces', 'routing_capture']
def pri(run): return next((i for i, p in enumerate(PRI) if p in run), 99)
def trace_for(run, t, j):
    names = runinfo[run]['res'][f'{t}:{j}']['traces']
    cands = [n for n in names if '_sg' not in n and (re.match(rf'{t}_{j}_a\d', n) or re.match(rf'{t}_[\d-]*\b{j}\b[\d-]*_a\d', n) or n == f'{t}_{j}.json.gz')]
    return sorted(cands)[0] if cands else None
picks = []
for k, it in items.items():
    t, j = it['task'], it['idx']
    it['runs'] = [r for r in it['runs'] if r['model'] != 'NVARC 4B']
    rs = sorted([r for r in it['runs'] if r['model'] != '27B fine-tuned'], key=lambda r: pri(r['run'])) + \
         [r for r in it['runs'] if r['model'] == '27B fine-tuned']
    for want in (True, False):
        for r in rs:
            if r['ok'] != want: continue
            n = trace_for(r['run'], t, j)
            if n:
                info = runinfo[r['run']]
                picks.append({'key': k, 'ok': want, 'run': r['run'], 'host': info['host'], 'path': info['path'] + '/traces/' + n,
                              'model': r['model'], 'quant': r['quant'], 'tok': r['tok'], 'fin': r['fin']}); break
json.dump(picks, open('picks.json', 'w'))
from collections import Counter
print(len(picks), Counter((p['host'], p['ok']) for p in picks))
print('eval items with correct+failed:', sum(1 for k,it in items.items() if it['set']=='eval' and sum(1 for p in picks if p['key']==k)==2))
