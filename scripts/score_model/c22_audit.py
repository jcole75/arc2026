"""Independent CPU arithmetic/hash audit and compact C22 derived receipts."""
import hashlib
import json
import math
from pathlib import Path
import random
import statistics as st
import sys

from scripts.score_model import c22
from scripts import order_policy_sim as sim


def main():
    assert not {'torch', 'numpy', 'requests', 'kaggle'} & set(sys.modules)
    root=Path('/media/jcole75/8T/arc2026-runs')
    out=root/'task_c22_20261014'
    manifest=json.loads((out/'manifest.json').read_text())
    for path,digest in manifest['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest, path
    for path,digest in manifest['artifact_sha256'].items():
        assert hashlib.sha256((out/path).read_bytes()).hexdigest()==digest, path
    old=json.loads((root/'task_c6_20261011/curves.json').read_text())['source_sha256']
    current={str(Path(path).resolve()):digest for path,digest in manifest['source_sha256'].items()}
    for path,digest in old.items():
        assert current[str(Path(path).resolve())]==digest, path
    x=json.loads((out/'analysis.json').read_text())
    curves=json.loads((out/'coverage.json').read_text())
    for row in x['profiles']:
        e=c22.curve_for(curves,9.5,proxy=row['assumptions']['proxy'],rate=row['assumptions']['rate'])
        p=row['fit']['parameters']
        # Independent expression, not allocation_score.
        score=(1-e['macro_first']['mean'])*p['n_top2']+e['macro_first']['mean']*(p['p_direct']+(1-p['p_direct'])*p['q_n'])
        assert abs(score-.3708)<1e-12
    for row in x['routes']:
        hours=c22.BUDGETS[row['layout']][1]
        pipeline='first_only' if row['clock']=='drop_sg' else 'sg'
        capacity=c22.curve_for(curves,hours,pipeline)['macro_first']['mean']
        assert row['primary_equivalents']+row['retry_equivalents']<=capacity+1e-12
        assert 0<=row['retry_low']<=row['primary_low']<=1
    par=x['fit']['parameters']
    p,n,n2,q=map(par.get,['p_direct','n_top1','n_top2','q_n'])
    joint=n-(1-p)*q
    a=c22.curve_for(curves,9.5)['macro_first']['mean']
    result={'profile_count':len(x['profiles']),'route_count':len(x['routes']),
            'joint_cells':{'both':joint,'n_only':n-joint,'d_only':p-joint,'neither':1-n-p+joint},
            'fast_score_components':{'direct_first':a*p,'n_only_no_first':(1-a)*n2,'n_rescue_wrong_first':a*(1-p)*q},
            'break_even_n2':{},'profiles':{}}
    for name in ('long','medium'):
        a=c22.curve_for(curves,c22.BUDGETS[name][1])['macro_first']['mean']
        result['break_even_n2'][name]=(.3708-a*p)/(1-a+a*(1-p)*q/n2)
    for name in ('long','medium','direct_only'):
        values=[r['scores'][name] for r in x['profiles']]
        differences=[r['scores'][name]-r['scores']['fast'] for r in x['profiles']]
        result['profiles'][name]={'envelope':[min(values),max(values)],'delta_fast_envelope':[min(differences),max(differences)],
                                  'min_delta_witness':min(x['profiles'],key=lambda r:r['scores'][name]-r['scores']['fast']),
                                  'max_delta_witness':max(x['profiles'],key=lambda r:r['scores'][name]-r['scores']['fast'])}
    # Public NVARC-93k/27B overlap on exactly the clean holdout30, not orig4b.
    rows=json.loads((out/'confidence_features.json').read_text())['gh200_93k_t16']
    challenges=json.loads(Path('data/arc-agi-2_evaluation_challenges.json').read_text())
    solutions=json.loads(Path('data/arc-agi-2_evaluation_solutions.json').read_text())
    base=root/'promptopt/27b'
    samples,_=sim.load_samples(challenges,base/'direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008/records.jsonl',
                              base/'second_guess_alt16k_chain3_eval120_vllm030_gh200_20261008/records.jsonl')
    other,_=sim.load_samples(challenges,base/'direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008/records.jsonl',
                            base/'second_guess_alt16k_seed2000_chain3_eval120_vllm030_gh200_20261009/records.jsonl')
    for t in samples:
        for first,second in zip(samples[t],other[t]):
            assert (first.first_tokens,first.first_grid,first.first_finish,first.imputed)==(second.first_tokens,second.first_grid,second.first_finish,second.imputed)
    per_task={}
    for r in rows:
        t,i=r['task'],r['index'];truth=solutions[t][i];s=samples[t][i]
        d=s.first_grid if s.first_tokens<=102400 else None
        ng=r['top']==truth;dg=d==truth
        per_task.setdefault(t,[]).append({'n':ng,'d':dg,'union':ng or dg})
    data=[v for values in per_task.values() for v in values]
    counts={key:sum(r[key] for r in data) for key in ('n','d','union')}
    counts['both']=counts['n']+counts['d']-counts['union']
    rescued=counts['union']-counts['d']
    counts['n_rescue_given_wrong_d']=rescued/(len(data)-counts['d'])
    counts['n_rescue_wilson_95']=c22.wilson(rescued,len(data)-counts['d'])
    rng=random.Random(c22.SEED)
    tasks=sorted(per_task)
    gains=[]
    for _ in range(10000):
        panel=[per_task[t] for t in rng.choices(tasks,k=len(tasks))]
        gains.append(st.mean(st.mean(r['union']-r['d'] for r in values) for values in panel))
    result['clean_holdout_overlap']={'outputs':len(data),'tasks':len(tasks),'capped_first_counts':counts,
                                     'union_minus_d_task_macro':st.mean(st.mean(r['union']-r['d'] for r in values) for values in per_task.values()),
                                     'task_bootstrap_95':c22.interval(gains)}
    d1,d2,both=61/172,63/172,41/172
    result['two_seed_correctness_correlation']=(both-d1*d2)/math.sqrt(d1*(1-d1)*d2*(1-d2))
    result['ideal_69k_attempt_equivalents']={str(h):h*3600*360/69000 for h in (6.5,8,9.5,11.2)}
    result['synthetic_confidence']=[]
    e=c22.curve_for(curves,9.5);cap=c22.curve_for(curves,9.5,'first_only')['macro_first']['mean']
    for h in (0,.1,.2,.3,.32):
        result['synthetic_confidence'].append(c22.route_score(x['fit'],h,.8,cap,e['macro_first']['mean']))
    evidence=[Path(p) for p in ('docs/experiments/task_c6_20261011.md','docs/experiments/task_c3_20261010.md',
              'docs/experiments/score_limiters_20261004.md','docs/experiments/nvarc_ttt_budget_20260930.md',
              'docs/plans/max_utilization_plan_20261010.md','scripts/build_notebook.py',
              'notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-n16-nvslot2-v030-20261011.ipynb',
              'scripts/score_model/c22_audit.py','scripts/score_model/reproduce_c22.sh','tests/test_score_model_c22.py')]
    result['evidence_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence}
    result['c6_shared_input_hashes_checked']=len(old)
    (out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('C22_STDLIB_HASH_ANCHOR_BUDGET_AUDIT_OK',len(x['profiles']),len(x['routes']))
    print('CLEAN_HOLDOUT_OVERLAP',result['clean_holdout_overlap'])
    print('AUDIT_SHA256',hashlib.sha256((out/'audit.json').read_bytes()).hexdigest())


if __name__=='__main__':
    main()
