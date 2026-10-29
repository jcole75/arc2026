exec(open('/tmp/claude-1000/-home-jcole75-arc2026/4580f443-d735-47b2-a5e8-f63091c0bef7/scratchpad/ens/ens.py').read().split("print('single passes")[0])
lowT=['c1 0.6','c2 0.6','s1c 0.6','s1c 0.6tp1']
def answered(p,k): return key(p[k][0]) is not None
# restrict to outputs answered by EVERY one of the 4 passes: ensemble gain without the coverage effect
common=[k for k in keys if all(answered(P[n],k) for n in lowT)]
print('outputs answered by all 4 passes:',len(common))
def sc(ps,ks):
    n=0
    for k in ks:
        order=[];cnt=collections.Counter()
        for slot in (0,1):
            for p in ps:
                g=key(p[k][slot])
                if g is None: continue
                cnt[g]+=1.0 if slot==0 else 0.9
                if g not in order: order.append(g)
        if json.dumps(truth(k)) in sorted(order,key=lambda g:(-cnt[g],order.index(g)))[:2]: n+=1
    return n
for r in (1,2,3,4):
    v=[sc([P[n] for n in c],common) for c in itertools.combinations(lowT,r)]
    print(f'  {r} passes on those {len(common)}: mean {statistics.mean(v):.1f} ({100*statistics.mean(v)/len(common):.0f}%)')
