exec(open('/tmp/claude-1000/-home-jcole75-arc2026/4580f443-d735-47b2-a5e8-f63091c0bef7/scratchpad/ens/ens.py').read().split("print('single passes")[0])
import glob
lowT=['c1 0.6','c2 0.6','s1c 0.6','s1c 0.6tp1']
res=collections.defaultdict(list)
for A,B in itertools.permutations(lowT,2):
    a,b=P[A],P[B]
    ks=[k for k in keys if key(a[k][0]) and key(b[k][0])]
    t=lambda k: truth(k)
    one_a1=sum(a[k][0]==t(k) for k in ks)
    one_fu=sum(a[k][0]==t(k) or a[k][1]==t(k) for k in ks)
    two_a1=sum(a[k][0]==t(k) or b[k][0]==t(k) for k in ks)
    res['n'].append(len(ks)); res['a1'].append(one_a1); res['a1+followup'].append(one_fu); res['a1 + pass2 a1'].append(two_a1)
for k,v in res.items(): print(f'{k:16s} {statistics.mean(v):.1f}')
# follow-up token cost
for run,arm in [('farm_c1_20261028','030'),('farm_c2_20261029','T06')]:
    fu=[];main=[]
    for f in glob.glob(f'{R}/{run}/b*/**/direct/v_{arm}/records.jsonl',recursive=True):
        for l in open(f):
            try: r=json.loads(l)
            except: continue
            c=((r.get('usage') or {}).get('completion_tokens') or 0)
            (fu if r.get('second_guess') else main).append(c)
    print(run, 'follow-up mean tokens %.1fk (n %d), main records mean %.1fk (n %d)'%(statistics.mean(fu)/1e3 if fu else 0,len(fu),statistics.mean(main)/1e3,len(main)))
