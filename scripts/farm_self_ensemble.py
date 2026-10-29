import json, glob, itertools, collections, statistics
R='/media/jcole75/8T/arc2026-runs'
F='/home/jcole75/arc2026/flashnext_vllm/jobs/fnx_acc/farm'
sol=json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
targets=[]
for b in (1,2,3,4):
    targets += [(b,t,j) for t,j in json.load(open(f'{F}/h_farmc1_b{b}_targets.json'))]
def load(run, arm):
    out={}
    for b,t,j in targets:
        p=glob.glob(f'{R}/{run}/b{b}/**/direct/v_{arm}/submission.json',recursive=True)
        if not p: return None
        sub=json.load(open(p[0])) if p[0] not in CACHE else CACHE[p[0]]
        CACHE[p[0]]=sub
        e=(sub.get(t) or [])
        e=e[j] if j<len(e) else {}
        out[(t,j)]=(e.get('attempt_1'),e.get('attempt_2'))
    return out
CACHE={}
passes={
 'c1 0.6':('farm_c1_20261028','030'), 'c2 0.6':('farm_c2_20261029','T06'),
 's1c 0.6':('farm_s1c_20261029','T06'), 's1c 0.6tp1':('farm_s1c_20261029','T06P1'),
 'c2 0.4':('farm_c2_20261029','T04'), 's1c 0.5':('farm_s1c_20261029','T05'), 's1c 0.2':('farm_s1c_20261029','T02'),
 's1c 0.8':('farm_s1c_20261029','T08'),
 'c1 1.0':('farm_c1_20261028','baseline'), 'c2 1.0':('farm_c2_20261029','baseline'), 's1c 1.0':('farm_s1c_20261029','B10')}
P={k:load(*v) for k,v in passes.items()}
P={k:v for k,v in P.items() if v}
keys=[(t,j) for _,t,j in targets]
def truth(k): return sol[k[0]][k[1]]
def key(g): return json.dumps(g) if g is not None and g!=[[0]] else None
def single(p): return sum(1 for k in keys if truth(k) in [g for g in p[k] if g is not None])
def ens(ps, rule='vote'):
    n=0; distinct_pool=0
    for k in keys:
        order=[]; cnt=collections.Counter()
        for slot in (0,1):
            for p in ps:
                g=key(p[k][slot])
                if g is None: continue
                cnt[g]+= 1.0 if slot==0 else 0.9
                if g not in order: order.append(g)
        if rule=='oracle':
            pick=order
        else:
            pick=sorted(order,key=lambda g:(-cnt[g],order.index(g)))[:2]
        if json.dumps(truth(k)) in pick: n+=1
    return n
print('single passes (attempt_1 or attempt_2 correct), /172:')
for k,p in P.items(): print(f'  {k:12s} {single(p)}')
lowT=['c1 0.6','c2 0.6','s1c 0.6','s1c 0.6tp1']
def report(names,label):
    ss=[statistics.mean(single(P[n]) for n in c) for c in itertools.combinations(names,1)]
    for r in (2,3,4):
        if r>len(names): continue
        v=[ens([P[n] for n in c]) for c in itertools.combinations(names,r)]
        o=[ens([P[n] for n in c],'oracle') for c in itertools.combinations(names,r)]
        print(f'  {label} {r} passes: vote top-2 mean {statistics.mean(v):.1f} (range {min(v)}-{max(v)}), any-candidate ceiling {statistics.mean(o):.1f}')
    print(f'  {label} 1 pass: mean {statistics.mean(ss):.1f}')
print('\nensembles of independent temperature-0.6 passes (4 runs):'); report(lowT,'0.6')
allLow=['c1 0.6','c2 0.6','s1c 0.6','s1c 0.6tp1','c2 0.4','s1c 0.5','s1c 0.2','s1c 0.8']
print('\nall 8 low-temperature passes:'); report(allLow,'lowT')
# where does the 3rd pass help: classify by 2-pass state
def pool(ps,k):
    order=[]
    for slot in (0,1):
        for p in ps:
            g=key(p[k][slot])
            if g and g not in order: order.append(g)
    return order
st=collections.Counter()
for c in itertools.combinations(lowT,3):
    A,B,C=[P[n] for n in c]
    for k in keys:
        two=ens.__wrapped__ if False else None
        o2=pool([A,B],k); t=json.dumps(truth(k))
        c2=sorted(o2,key=lambda g:(-sum((1 if key(p[k][0])==g else 0)+(0.9 if key(p[k][1])==g else 0) for p in (A,B)),o2.index(g)))[:2]
        o3=pool([A,B,C],k)
        c3=sorted(o3,key=lambda g:(-sum((1 if key(p[k][0])==g else 0)+(0.9 if key(p[k][1])==g else 0) for p in (A,B,C)),o3.index(g)))[:2]
        a,b_=t in c2,t in c3
        if a!=b_: st[('gain' if b_ else 'loss', len(o2))]+=1
print('\n3rd pass vs 2 passes, by number of distinct grids the 2 passes had (summed over 4 triples):',dict(st))

# adaptive: after 2 passes, stop on items whose top candidate already has >=2 votes (agreement); spend passes 3-4 on the rest
def top2(ps,k):
    order=[];cnt=collections.Counter()
    for slot in (0,1):
        for p in ps:
            g=key(p[k][slot])
            if g is None: continue
            cnt[g]+=1.0 if slot==0 else 0.9
            if g not in order: order.append(g)
    s=sorted(order,key=lambda g:(-cnt[g],order.index(g)))
    return s[:2], (cnt[s[0]] if s else 0)
print('\nadaptive (passes 3-4 only where passes 1-2 have no agreed grid):')
res=[]
for perm in itertools.permutations(lowT,4):
    A,B,C,D=[P[n] for n in perm]
    n=0; extra=0; agree_ok=0; agree_n=0
    for k in keys:
        t2,top=top2([A,B],k); t=json.dumps(truth(k))
        if top>=1.9:
            agree_n+=1; agree_ok+= t==t2[0]
            n+= t in t2
        else:
            extra+=1; n+= t in top2([A,B,C,D],k)[0]
    res.append((n,extra,agree_n,agree_ok))
print('  correct mean %.1f, items needing passes 3-4: %.1f of 172 (%.0f%%), agreed after 2 passes: %.1f with attempt_1 right %.1f (precision %.2f)'%(
  statistics.mean(r[0] for r in res), statistics.mean(r[1] for r in res), 100*statistics.mean(r[1] for r in res)/172,
  statistics.mean(r[2] for r in res), statistics.mean(r[3] for r in res), sum(r[3] for r in res)/sum(r[2] for r in res)))
print('  effective passes per item: %.2f'%(2+2*statistics.mean(r[1] for r in res)/172))
