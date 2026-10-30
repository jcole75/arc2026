import sys
sys.argv=['x','--source','farm']
exec(open('scripts/multipass_strategy_sim.py').read().split("def main():")[0])
passes, keys, truth = load_farm()
K=len(passes)
import itertools, statistics, collections, json
def score(ps, ks, n, fu_mode):
    """fu_mode: 'none' = single answer per pass; 'all' = every pass's follow-up votes 0.5; 'agree' = follow-up only from
    the pass that first agrees with an earlier one (fills attempt_2)."""
    sc=co=0
    for k in ks:
        P=[p[k] for p in ps[:n]]
        firsts=[x['grid'] for x in P]
        cands=[(g,1.0) for g in firsts]; c=sum(x['tok'] for x in P)
        if fu_mode=='all':
            cands+=[(x['fu'],0.5) for x in P]; c+=sum(x['fu_tok'] for x in P)
        elif fu_mode=='agree':
            seen=[]
            for x in P:
                if x['grid'] and x['grid'] in seen:
                    cands.append((x['fu'],0.5)); c+=x['fu_tok']; break
                seen.append(x['grid'])
        sub,_=vote(cands)
        sc+=truth[k] in [s for s in sub if s]; co+=c
    return sc, co
common=[k for k in keys if all(p[k]['grid'] for p in passes)]
for label,ks in (('all 172',keys),(f'{len(common)} answered by every pass',common)):
    print('==',label)
    for n in (1,2,3,4):
        row=[]
        for mode in ('none','agree','all'):
            r=[score([passes[i] for i in perm],ks,n,mode) for perm in itertools.permutations(range(K))]
            s=statistics.mean(x[0] for x in r); c=statistics.mean(x[1] for x in r)/len(ks)/1e3
            row.append(f'{mode:5s} {100*s/len(ks):5.1f}% @{c:5.1f}k')
        print(f'  {n} passes: '+' | '.join(row))
